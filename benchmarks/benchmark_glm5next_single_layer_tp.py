# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Standalone single-layer Native TP vs MegaKernel TP Decode benchmark for GLM-5.3-Flash.

Runs via ``torchrun`` without starting a vLLM HTTP server or loading all 46 layers:
instantiates only 1 MoE KDA layer (layer 4) and/or 1 Dense KDA layer (layer 1) of
``Glm5NextDecoderLayer`` with W8A8_DYNAMIC weights, verifies single-step numerical
parity (outputs + live KDA states), captures both Native TP and MegaKernel TP in
``torch.npu.NPUGraph`` (and/or eager mode), and prints a clean comparison table
across decode batch sizes (default ``1 8 16 32 64``).

Example (16-card Atlas A3, synthetic weights, ~1-2 min):
    torchrun --standalone --nproc_per_node=16 \\
        benchmarks/benchmark_glm5next_single_layer_tp.py \\
        --opapi-path /path/to/libcust_opapi.so \\
        --generated-header /path/to/aclnnInner_lightning_glm_kda_moe.h \\
        --rows 1 8 16 32 64 --layers moe,dense

Example (loading real weights for only layer 4 and layer 1 from a checkpoint):
    torchrun --standalone --nproc_per_node=16 \\
        benchmarks/benchmark_glm5next_single_layer_tp.py \\
        --model-dir /path/to/GLM-5.3-Flash-w8a8 --load-real-weights \\
        --opapi-path /path/to/libcust_opapi.so \\
        --generated-header /path/to/aclnnInner_lightning_glm_kda_moe.h \\
        --rows 1 8 16 32 64 --layers moe,dense
"""

from __future__ import annotations

import argparse
import atexit
import contextlib
import dataclasses
import gc
import hashlib
import json
import math
import os
import statistics
import sys
import tempfile
import time
import types
from dataclasses import asdict, dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch
import torch.distributed as dist

DEFAULT_MOE_LAYER_IDX = 4
DEFAULT_DENSE_LAYER_IDX = 1
DEFAULT_NUM_LAYERS = 46
DEFAULT_HIDDEN_SIZE = 4096
DEFAULT_MOE_INTERMEDIATE_SIZE = 2048
DEFAULT_DENSE_INTERMEDIATE_SIZE = 12288
DEFAULT_NUM_ROUTED_EXPERTS = 288
DEFAULT_TOP_K = 8
DEFAULT_LINEAR_NUM_HEADS = 64
DEFAULT_LINEAR_HEAD_DIM = 128
DEFAULT_CONV_KERNEL = 4


@dataclass
class RowBenchResult:
    layer_name: str
    layer_idx: int
    mode: str
    rows: int
    native_us_med: float
    native_us_p90: float
    mk_us_med: float
    mk_us_p90: float
    saved_us: float
    speedup_pct: float
    hidden_cosine: float | None = None
    hidden_max_abs: float | None = None
    conv_max_abs: float | None = None
    rec_max_abs: float | None = None
    active_experts_mean: float | None = None
    max_tok_per_exp: int | None = None
    topk_id_overlap: float | None = None
    row_cos_min: float | None = None
    row_cos_median: float | None = None


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the standalone single-layer TP benchmark."""
    parser = argparse.ArgumentParser(
        description="Standalone single-layer Native TP vs MegaKernel TP Decode benchmark (no vLLM server)."
    )
    parser.add_argument(
        "--opapi-path",
        type=str,
        default="",
        help="Absolute path to libcust_opapi.so (auto-detected from ASCEND_CUSTOM_OPP_PATH if omitted).",
    )
    parser.add_argument(
        "--generated-header",
        type=str,
        default="",
        help=(
            "Absolute path to aclnnInner_lightning_glm_kda_moe.h "
            "(or legacy aclnnInner_megakernel_mhc_kda_moe.h; auto-detected next to --opapi-path if omitted)."
        ),
    )
    parser.add_argument(
        "--rows",
        type=int,
        nargs="+",
        default=[1, 8, 16, 32, 64],
        help="Decode batch sizes to benchmark (default: 1 8 16 32 64).",
    )
    parser.add_argument(
        "--layers",
        type=str,
        default="moe,dense",
        help="Comma-separated layer kinds to benchmark: moe, dense, or moe,dense (default: moe,dense).",
    )
    parser.add_argument(
        "--moe-layer-idx",
        type=int,
        default=DEFAULT_MOE_LAYER_IDX,
        help=f"Layer index for MoE KDA layer (default: {DEFAULT_MOE_LAYER_IDX}).",
    )
    parser.add_argument(
        "--dense-layer-idx",
        type=int,
        default=DEFAULT_DENSE_LAYER_IDX,
        help=f"Layer index for Dense KDA layer (default: {DEFAULT_DENSE_LAYER_IDX}; must be > 0 for mHC post_pre).",
    )
    parser.add_argument(
        "--mode",
        choices=("graph", "eager", "both"),
        default="graph",
        help="Execution mode to benchmark: graph (NPUGraph, default), eager, or both.",
    )
    parser.add_argument("--warmup", type=int, default=20, help="Warmup iterations before timing (default: 20).")
    parser.add_argument("--trials", type=int, default=10, help="Number of synchronized timing trials (default: 10).")
    parser.add_argument(
        "--iters-per-trial",
        type=int,
        default=10,
        help="Back-to-back iterations per timing trial (default: 10).",
    )
    parser.add_argument(
        "--graph-unroll",
        type=int,
        default=1,
        help=(
            "Number of consecutive single-layer calls captured inside each NPUGraph identically for both "
            "Native TP and MegaKernel TP (default: 1; e.g. 10 amortizes per-replay NPUGraph overhead)."
        ),
    )
    parser.add_argument(
        "--route-pattern",
        choices=("uniform", "skew", "hot8"),
        default="uniform",
        help="Synthetic router weight/bias distribution when not loading real weights (default: uniform).",
    )
    parser.add_argument(
        "--model-dir",
        type=str,
        default="",
        help="Optional GLM-5.3-Flash-w8a8 checkpoint directory (reads config.json / quant_model_description.json).",
    )
    parser.add_argument(
        "--load-real-weights",
        action="store_true",
        help="Load real weights for ONLY the selected layer(s) from --model-dir safetensors shards.",
    )
    parser.add_argument(
        "--dense-intermediate-size",
        type=int,
        default=0,
        help=(
            "Override Dense MLP total intermediate_size "
            "(0 = 12288 on TP>=8, or auto-capped to 2048*tp_size for synthetic runs on TP<8)."
        ),
    )
    parser.add_argument(
        "--linear-num-heads",
        type=int,
        default=0,
        help=(
            "Override KDA total linear_num_heads for synthetic runs "
            "(0 = checkpoint value or 64; e.g. --linear-num-heads 8 on TP=2 yields local_heads=4 "
            "matching TP16 TILING_KEY=30 geometry)."
        ),
    )
    parser.add_argument(
        "--pack-v6-nz-weights",
        action="store_true",
        help="Enable v6 2D FRACTAL_NZ packing for KDA projections (default: off).",
    )
    parser.add_argument(
        "--tp-algorithm",
        type=str,
        default="AllReduce=level0:fullmesh",
        help="HCCL TP algorithm string passed to MegaKernel session (default: AllReduce=level0:fullmesh).",
    )
    parser.add_argument(
        "--ep-algorithm",
        type=str,
        default="AlltoAll=level0:fullmesh;level1:pairwise",
        help=(
            "HCCL EP algorithm string passed to MegaKernel session (default: AlltoAll=level0:fullmesh;level1:pairwise)."
        ),
    )
    parser.add_argument(
        "--native-only",
        action="store_true",
        help="Benchmark only Native TP (skip MegaKernel loading, session setup, and accuracy diff).",
    )
    parser.add_argument(
        "--skip-accuracy",
        action="store_true",
        help="Skip Native TP vs MegaKernel TP single-step accuracy parity check.",
    )
    parser.add_argument("--seed", type=int, default=2026, help="Base deterministic RNG seed (default: 2026).")
    parser.add_argument("--json-out", type=str, default="", help="Optional output path for JSON benchmark report.")
    return parser.parse_args(argv)


def parse_layer_kinds(raw: str) -> list[str]:
    kinds: list[str] = []
    for part in raw.split(","):
        k = part.strip().lower()
        if not k:
            continue
        if k not in ("moe", "dense"):
            raise ValueError(f"unsupported layer kind {k!r}; expected 'moe' and/or 'dense'")
        if k not in kinds:
            kinds.append(k)
    if not kinds:
        raise ValueError("--layers must include at least one of 'moe' or 'dense'")
    return kinds


def resolve_dense_intermediate_size(
    tp_size: int,
    requested: int,
    *,
    from_checkpoint: bool = False,
    default_width: int = DEFAULT_DENSE_INTERMEDIATE_SIZE,
) -> int:
    if requested > 0:
        if requested % tp_size != 0:
            raise ValueError(f"--dense-intermediate-size={requested} must be divisible by tp_size={tp_size}")
        local_w = requested // tp_size
        if not (128 <= local_w <= 2048 and local_w % 128 == 0):
            raise ValueError(
                f"Dense KDA MegaKernel requires per-rank width in 128..2048 (step 128); "
                f"got {requested} // {tp_size} = {local_w}"
            )
        return requested
    if (
        default_width % tp_size == 0
        and 128 <= (default_width // tp_size) <= 2048
        and (default_width // tp_size) % 128 == 0
    ):
        return default_width
    if from_checkpoint:
        raise ValueError(
            f"Checkpoint dense intermediate_size={default_width} yields per-rank width "
            f"{default_width // tp_size} > 2048 at TP={tp_size}; "
            f"MegaKernel dense TP requires TP >= 8 for {default_width}."
        )
    capped = min(default_width, 2048 * tp_size)
    step = 128 * tp_size
    return max(step, (capped // step) * step)


def resolve_linear_num_heads(
    tp_size: int,
    requested: int,
    *,
    from_checkpoint: bool = False,
    default_heads: int = DEFAULT_LINEAR_NUM_HEADS,
) -> int:
    if requested < 0:
        raise ValueError(f"--linear-num-heads must be >= 0, got {requested}")
    if requested > 0:
        if from_checkpoint and requested != default_heads:
            raise ValueError(
                f"--linear-num-heads={requested} cannot override checkpoint linear_num_heads={default_heads} "
                "when --load-real-weights is set"
            )
        total_heads = requested
    else:
        total_heads = default_heads
    if total_heads % tp_size != 0:
        raise ValueError(f"linear_num_heads={total_heads} must be divisible by tp_size={tp_size}")
    local_heads = total_heads // tp_size
    if not (1 <= local_heads <= 64):
        raise ValueError(f"per-rank local_heads must be in 1..64; got {total_heads} // {tp_size} = {local_heads}")
    return total_heads


def _find_sibling_megakernel_header(opapi: Path) -> Path | None:
    cand_headers = [
        opapi.parent.parent / "include" / "aclnnop" / "aclnnInner_lightning_glm_kda_moe.h",
        opapi.parent.parent / "include" / "aclnn" / "inner" / "aclnnInner_lightning_glm_kda_moe.h",
        opapi.parent.parent / "include" / "aclnnInner_lightning_glm_kda_moe.h",
        opapi.parent.parent / "include" / "aclnnop" / "aclnnInner_megakernel_mhc_kda_moe.h",
        opapi.parent.parent / "include" / "aclnn" / "inner" / "aclnnInner_megakernel_mhc_kda_moe.h",
        opapi.parent.parent / "include" / "aclnnInner_megakernel_mhc_kda_moe.h",
    ]
    for cand in cand_headers:
        if cand.is_file():
            return cand
    return None


def resolve_opapi_and_header(opapi_path: str, generated_header: str) -> tuple[Path, Path]:
    opapi = Path(opapi_path) if opapi_path else None
    header = Path(generated_header) if generated_header else None
    if opapi is None:
        candidates: list[Path] = []
        for env_var in ("ASCEND_CUSTOM_OPP_PATH", "ASCEND_OPP_PATH"):
            raw = os.environ.get(env_var, "")
            for entry in raw.split(":"):
                entry = entry.strip()
                if not entry:
                    continue
                base = Path(entry)
                candidates.append(base / "op_api" / "lib" / "libcust_opapi.so")
                candidates.append(base / "vendors" / "custom_transformer" / "op_api" / "lib" / "libcust_opapi.so")
                candidates.append(base / "vendors" / "customize" / "op_api" / "lib" / "libcust_opapi.so")
        # Prefer the vendor package that actually ships the MegaKernel header;
        # unrelated custom OPP vendors (e.g. fla_npu_transformer) may be prepended
        # to ASCEND_CUSTOM_OPP_PATH on import and also contain a libcust_opapi.so.
        first_existing: Path | None = None
        for cand in candidates:
            if not cand.is_file():
                continue
            resolved = cand.resolve()
            if first_existing is None:
                first_existing = resolved
            if _find_sibling_megakernel_header(resolved) is not None:
                opapi = resolved
                break
        if opapi is None and header is not None:
            opapi = first_existing
    if opapi is None or not opapi.is_file():
        raise FileNotFoundError(
            "Could not find libcust_opapi.so with sibling aclnnInner_lightning_glm_kda_moe.h "
            "(or legacy aclnnInner_megakernel_mhc_kda_moe.h; "
            f"checked --opapi-path={opapi_path!r} and ASCEND_*OPP_PATH)."
        )
    opapi = opapi.resolve()

    if header is None:
        header = _find_sibling_megakernel_header(opapi)
    if header is None or not header.is_file():
        raise FileNotFoundError(
            "Could not find aclnnInner_lightning_glm_kda_moe.h "
            "(or legacy aclnnInner_megakernel_mhc_kda_moe.h; "
            f"checked --generated-header={generated_header!r} and sibling include/ dirs)."
        )
    return opapi, header.resolve()


def build_glm5next_text_config_dict(
    *,
    num_hidden_layers: int = DEFAULT_NUM_LAYERS,
    dense_intermediate_size: int = DEFAULT_DENSE_INTERMEDIATE_SIZE,
    moe_layer_idx: int = DEFAULT_MOE_LAYER_IDX,
    dense_layer_idx: int = DEFAULT_DENSE_LAYER_IDX,
    linear_num_heads: int = DEFAULT_LINEAR_NUM_HEADS,
) -> dict[str, Any]:
    """Build exact GLM-5.3-Flash text config attributes matching production W8A8 checkpoints."""
    total_layers = max(num_hidden_layers, moe_layer_idx + 2, dense_layer_idx + 2)
    layer_types = ["linear_attention"] * total_layers
    mlp_layer_types = ["dense" if i < 3 else "sparse" for i in range(total_layers)]
    mlp_layer_types[dense_layer_idx] = "dense"
    mlp_layer_types[moe_layer_idx] = "sparse"
    return {
        "model_type": "glm5_next_text",
        "architectures": ["Glm5NextForCausalLM"],
        "vocab_size": 154880,
        "hidden_size": DEFAULT_HIDDEN_SIZE,
        "intermediate_size": dense_intermediate_size,
        "moe_intermediate_size": DEFAULT_MOE_INTERMEDIATE_SIZE,
        "num_hidden_layers": total_layers,
        "num_attention_heads": 64,
        "num_key_value_heads": 64,
        "hidden_act": "silu",
        "max_position_embeddings": 131072,
        "rms_norm_eps": 1e-5,
        "n_routed_experts": DEFAULT_NUM_ROUTED_EXPERTS,
        "n_shared_experts": 1,
        "num_experts_per_tok": DEFAULT_TOP_K,
        "n_group": 1,
        "topk_group": 1,
        "scoring_func": "sigmoid",
        "topk_method": "noaux_tc",
        "norm_topk_prob": True,
        "routed_scaling_factor": 2.5,
        "swiglu_limit": 10.0,
        "mhc": True,
        "hc_mult": 4,
        "hc_eps": 1e-6,
        "hc_sinkhorn_iters": 20,
        "linear_num_heads": linear_num_heads,
        "linear_head_dim": DEFAULT_LINEAR_HEAD_DIM,
        "linear_conv_kernel_dim": DEFAULT_CONV_KERNEL,
        "linear_lower_bound": -2.0,
        "layer_types": layer_types,
        "mlp_layer_types": mlp_layer_types,
        "index_topk": None,
        "index_kpool": None,
        "index_kpool_always_select_tail": True,
        "mla_use_nope": True,
        "kv_lora_rank": 512,
        "q_lora_rank": 1536,
        "qk_nope_head_dim": 128,
        "qk_rope_head_dim": 0,
        "v_head_dim": 128,
        "torch_dtype": "bfloat16",
    }


def build_synthetic_quant_description(layer_indices: list[tuple[int, bool]]) -> dict[str, Any]:
    """Build ModelSlim W8A8_DYNAMIC quant_description for selected KDA layers."""
    desc: dict[str, Any] = {
        "version": "1.0.0",
        "model_quant_type": "W8A8_DYNAMIC",
    }
    for idx, is_moe in layer_indices:
        pfx = f"model.layers.{idx}"
        desc[f"{pfx}.self_attn.o_proj.weight"] = "FLOAT"
        if is_moe:
            desc[f"{pfx}.mlp.gate.weight"] = "FLOAT"
            for proj in ("gate_proj", "up_proj", "down_proj"):
                desc[f"{pfx}.mlp.shared_experts.{proj}.weight"] = "W8A8_DYNAMIC"
                desc[f"{pfx}.mlp.experts.0.{proj}.weight"] = "W8A8_DYNAMIC"
        else:
            for proj in ("gate_proj", "up_proj", "down_proj"):
                desc[f"{pfx}.mlp.{proj}.weight"] = "W8A8_DYNAMIC"
    return desc


def compute_parity_metrics(ref: torch.Tensor, actual: torch.Tensor) -> tuple[float, float]:
    """Return (cosine_similarity, max_abs_err) between two tensors in FP32."""
    r = ref.detach().to(device="cpu", dtype=torch.float32).reshape(-1)
    a = actual.detach().to(device="cpu", dtype=torch.float32).reshape(-1)
    max_abs = float((a - r).abs().max().item()) if r.numel() > 0 else 0.0
    rn = float(torch.linalg.vector_norm(r).item())
    an = float(torch.linalg.vector_norm(a).item())
    if rn == 0.0 and an == 0.0:
        cos = 1.0
    elif rn == 0.0 or an == 0.0:
        cos = 0.0
    else:
        cos = float(torch.dot(a, r).item() / (rn * an))
    return cos, max_abs


def compute_row_cosine_stats(ref: torch.Tensor, actual: torch.Tensor) -> tuple[float, float]:
    """Return (row_cos_min, row_cos_median) across batch dimension 0 in FP32."""
    r = ref.detach().to(device="cpu", dtype=torch.float32)
    a = actual.detach().to(device="cpu", dtype=torch.float32)
    if r.shape != a.shape:
        raise ValueError(f"shape mismatch: ref={tuple(r.shape)} vs actual={tuple(a.shape)}")
    if r.ndim == 0 or r.shape[0] == 0:
        return 1.0, 1.0
    if r.ndim == 1:
        cos, _ = compute_parity_metrics(r, a)
        return cos, cos
    rows = int(r.shape[0])
    r2 = r.reshape(rows, -1)
    a2 = a.reshape(rows, -1)
    row_cosines: list[float] = []
    for i in range(rows):
        ri = r2[i]
        ai = a2[i]
        rn = float(torch.linalg.vector_norm(ri).item())
        an = float(torch.linalg.vector_norm(ai).item())
        if rn == 0.0 and an == 0.0:
            row_cosines.append(1.0)
        elif rn == 0.0 or an == 0.0:
            row_cosines.append(0.0)
        else:
            row_cosines.append(float(torch.dot(ai, ri).item() / (rn * an)))
    return float(min(row_cosines)), float(statistics.median(row_cosines))


def compute_routing_diagnostics(
    mk_route_ids: torch.Tensor | None,
    native_route_ids: torch.Tensor | None,
    *,
    rows: int,
) -> tuple[float | None, int | None, float | None]:
    """Return (active_experts_mean, max_tok_per_exp, topk_id_overlap) for one decode batch."""

    def _normalize_ids(t: torch.Tensor | None) -> torch.Tensor | None:
        if not isinstance(t, torch.Tensor) or t.ndim != 2 or int(t.shape[0]) != rows or int(t.shape[1]) <= 0:
            return None
        return t.detach().to(device="cpu", dtype=torch.int64)

    mk_ids = _normalize_ids(mk_route_ids)
    nat_ids = _normalize_ids(native_route_ids)
    stats_ids = mk_ids if mk_ids is not None else nat_ids

    active_experts_mean: float | None = None
    max_tok_per_exp: int | None = None
    if stats_ids is not None:
        valid = stats_ids[stats_ids >= 0]
        if valid.numel() > 0:
            uniq, counts = torch.unique(valid, return_counts=True)
            active_experts_mean = float(uniq.numel())
            max_tok_per_exp = int(counts.max().item())
        else:
            active_experts_mean = 0.0
            max_tok_per_exp = 0

    topk_id_overlap: float | None = None
    if mk_ids is not None and nat_ids is not None and int(mk_ids.shape[1]) == int(nat_ids.shape[1]):
        k = int(mk_ids.shape[1])
        matched = 0
        total = rows * k
        for r_idx in range(rows):
            mk_set = {int(v) for v in mk_ids[r_idx].tolist() if int(v) >= 0}
            nat_set = {int(v) for v in nat_ids[r_idx].tolist() if int(v) >= 0}
            matched += len(mk_set & nat_set)
        topk_id_overlap = float(matched / total) if total > 0 else 1.0

    return active_experts_mean, max_tok_per_exp, topk_id_overlap


@contextlib.contextmanager
def _capture_native_route_ids(layer: torch.nn.Module):
    """Temporarily observe Native MoE Top-K expert IDs only during the non-timed accuracy step."""
    captured: list[torch.Tensor] = []
    route_owner = getattr(getattr(getattr(layer, "mlp", None), "experts", None), "routed_experts", None)
    if route_owner is None or not callable(getattr(route_owner, "_select_experts", None)):
        yield captured
        return
    had_instance_attr = "_select_experts" in route_owner.__dict__
    prior_instance_attr = route_owner.__dict__.get("_select_experts")
    orig_select = route_owner._select_experts

    def _observed(this: Any, *a: Any, **kw: Any):
        del this
        weights, ids = orig_select(*a, **kw)
        captured.append(ids.detach().clone())
        return weights, ids

    route_owner._select_experts = types.MethodType(_observed, route_owner)
    try:
        yield captured
    finally:
        if had_instance_attr:
            route_owner._select_experts = prior_instance_attr
        else:
            delattr(route_owner, "_select_experts")


def _poison_kda_status_slab(binding: Any, rows: int, *, skip_unused_diag: bool = True) -> None:
    """Poison the KDA status slab once outside the captured graph before timed replay."""
    slab = getattr(binding, "status_slab_slice", None)
    if slab is None:
        return
    from vllm_ascend.models.glm5next.mega_kernel_torch_session import reset_kda_status_slab

    reset_kda_status_slab(slab, rows, skip_unused_diag=skip_unused_diag, zero_full=True)


def format_markdown_table(results: list[RowBenchResult], *, title: str) -> str:
    """Format benchmark results into a readable Markdown table."""
    lines = [
        f"### {title}",
        "",
        "| Mode | Rows | Native TP (us) | MegaKernel TP (us) | Saved (us) | Speedup (%) "
        "| CosSim | RowCosMin | MaxAbsErr | ActExp | MaxTok/E | TopKOverlap |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        cos_str = f"{r.hidden_cosine:.6f}" if r.hidden_cosine is not None else "-"
        rcos_str = f"{r.row_cos_min:.6f}" if r.row_cos_min is not None else "-"
        err_str = f"{r.hidden_max_abs:.2e}" if r.hidden_max_abs is not None else "-"
        exp_str = f"{r.active_experts_mean:.1f}" if r.active_experts_mean is not None else "-"
        max_tok_str = str(r.max_tok_per_exp) if r.max_tok_per_exp is not None else "-"
        ov_str = f"{r.topk_id_overlap:.4f}" if r.topk_id_overlap is not None else "-"
        lines.append(
            f"| {r.mode} | {r.rows} | {r.native_us_med:.2f} (p90 {r.native_us_p90:.2f}) "
            f"| {r.mk_us_med:.2f} (p90 {r.mk_us_p90:.2f}) "
            f"| {r.saved_us:+.2f} | {r.speedup_pct:+.1f}% | {cos_str} | {rcos_str} | {err_str} "
            f"| {exp_str} | {max_tok_str} | {ov_str} |"
        )
    return "\n".join(lines)


def _load_checkpoint_config_and_quant(
    model_dir: Path,
) -> tuple[dict[str, Any], dict[str, Any]]:
    cfg_path = model_dir / "config.json"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"config.json not found in {model_dir}")
    raw_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    text_cfg = raw_cfg.get("text_config", raw_cfg)
    quant_path = model_dir / "quant_model_description.json"
    if not quant_path.is_file():
        raise FileNotFoundError(f"quant_model_description.json not found in {model_dir}")
    quant_desc = json.loads(quant_path.read_text(encoding="utf-8"))
    return text_cfg, quant_desc


def _build_hf_text_config(cfg_dict: dict[str, Any]) -> Any:
    try:
        from transformers import Glm5NextTextConfig
    except ImportError:
        from vllm.transformers_utils.configs.glm5_next import Glm5NextTextConfig

    return Glm5NextTextConfig(**cfg_dict)


_TEMP_CONFIG_DIRS: list[tempfile.TemporaryDirectory[str]] = []


def _cleanup_temp_config_dirs() -> None:
    for tmp_dir in _TEMP_CONFIG_DIRS:
        tmp_dir.cleanup()
    _TEMP_CONFIG_DIRS.clear()


atexit.register(_cleanup_temp_config_dirs)


def _filter_dataclass_kwargs(cls: type[Any], candidates: dict[str, Any]) -> dict[str, Any]:
    """Keep ``init=True`` dataclass fields (including ``InitVar``s) supported by installed vLLM."""
    dc_fields = getattr(cls, "__dataclass_fields__", None)
    if dc_fields is not None:
        classvar_sentinel = getattr(dataclasses, "_FIELD_CLASSVAR", None)
        init_fields = {
            name
            for name, f in dc_fields.items()
            if f.init and (classvar_sentinel is None or getattr(f, "_field_type", None) is not classvar_sentinel)
        }
    else:
        init_fields = {f.name for f in dataclasses.fields(cls) if f.init}
    return {k: v for k, v in candidates.items() if k in init_fields}


def _ensure_model_config_dir(model_name: str, hf_text_config: Any, quant_desc: dict[str, Any]) -> str:
    """Return a local model directory containing config.json for real ModelConfig construction."""
    if model_name and Path(model_name).is_dir():
        return str(Path(model_name).resolve())
    tmp_dir = tempfile.TemporaryDirectory(prefix="glm5next_single_layer_cfg_")
    _TEMP_CONFIG_DIRS.append(tmp_dir)
    cfg_dict = hf_text_config.to_dict()
    cfg_dict.setdefault("model_type", "glm5_next_text")
    cfg_dict.setdefault("architectures", ["Glm5NextForCausalLM"])
    tmp_path = Path(tmp_dir.name)
    (tmp_path / "config.json").write_text(json.dumps(cfg_dict), encoding="utf-8")
    (tmp_path / "quant_model_description.json").write_text(json.dumps(quant_desc), encoding="utf-8")
    return tmp_dir.name


def _create_vllm_config(
    hf_text_config: Any,
    quant_desc: dict[str, Any],
    *,
    world_size: int,
    max_rows: int,
    model_name: str,
) -> Any:
    """Construct a real VllmConfig (ModelConfig + SchedulerConfig) without bypassing __init__."""
    from vllm.config import (
        CacheConfig,
        CompilationConfig,
        CUDAGraphMode,
        DeviceConfig,
        LoadConfig,
        ModelConfig,
        ParallelConfig,
        SchedulerConfig,
        VllmConfig,
    )

    from vllm_ascend.ascend_config import init_ascend_config
    from vllm_ascend.models.glm5next.model import Glm5NextForConditionalGeneration
    from vllm_ascend.quantization.configs.modelslim_config import AscendModelSlimConfig

    quant_config = AscendModelSlimConfig(quant_desc)
    quant_config.apply_vllm_mapper(Glm5NextForConditionalGeneration.hf_to_vllm_mapper)
    model_path = _ensure_model_config_dir(model_name, hf_text_config, quant_desc)
    model_cfg = ModelConfig(
        **_filter_dataclass_kwargs(
            ModelConfig,
            {
                "model": model_path,
                "tokenizer": model_path,
                "tokenizer_mode": "auto",
                "trust_remote_code": True,
                "dtype": "bfloat16",
                "seed": 0,
                "max_model_len": 8192,
                "enforce_eager": False,
                "quantization": "ascend",
                "skip_tokenizer_init": True,
            },
        )
    )
    if getattr(model_cfg.hf_text_config, "intermediate_size", None) != hf_text_config.intermediate_size:
        model_cfg.hf_text_config.intermediate_size = hf_text_config.intermediate_size
    if (
        hasattr(hf_text_config, "linear_num_heads")
        and getattr(model_cfg.hf_text_config, "linear_num_heads", None) != hf_text_config.linear_num_heads
    ):
        model_cfg.hf_text_config.linear_num_heads = hf_text_config.linear_num_heads

    parallel_cfg = ParallelConfig(
        **_filter_dataclass_kwargs(
            ParallelConfig,
            {
                "pipeline_parallel_size": 1,
                "tensor_parallel_size": world_size,
                "enable_expert_parallel": False,
            },
        )
    )
    cache_cfg = CacheConfig(
        **_filter_dataclass_kwargs(
            CacheConfig,
            {
                "block_size": 128,
                "gpu_memory_utilization": 0.9,
                "swap_space": 4,
                "cache_dtype": "auto",
            },
        )
    )
    max_tokens = max(256, ((max_rows + world_size - 1) // world_size) * world_size)
    scheduler_cfg = SchedulerConfig(
        **_filter_dataclass_kwargs(
            SchedulerConfig,
            {
                "runner_type": "generate",
                "max_num_batched_tokens": max_tokens,
                "max_num_seqs": max_tokens,
                "max_model_len": 8192,
                "is_encoder_decoder": bool(getattr(model_cfg, "is_encoder_decoder", False)),
                "enable_chunked_prefill": True,
                "long_prefill_token_threshold": 0,
                "disable_chunked_mm_input": False,
                "is_multimodal_model": bool(getattr(model_cfg, "is_multimodal_model", False)),
                "send_delta_data": False,
                "delay_factor": 0.0,
                "policy": "fcfs",
            },
        )
    )
    compilation_cfg = CompilationConfig(
        **_filter_dataclass_kwargs(
            CompilationConfig,
            {
                "cudagraph_mode": CUDAGraphMode.FULL_DECODE_ONLY,
            },
        )
    )
    device_cfg = DeviceConfig(**_filter_dataclass_kwargs(DeviceConfig, {"device": "auto"}))
    load_cfg = LoadConfig(**_filter_dataclass_kwargs(LoadConfig, {"load_format": "dummy"}))
    vllm_cfg = VllmConfig(
        **_filter_dataclass_kwargs(
            VllmConfig,
            {
                "model_config": model_cfg,
                "cache_config": cache_cfg,
                "parallel_config": parallel_cfg,
                "scheduler_config": scheduler_cfg,
                "device_config": device_cfg,
                "load_config": load_cfg,
                "quant_config": quant_config,
                "compilation_config": compilation_cfg,
                "additional_config": {},
            },
        )
    )
    init_ascend_config(vllm_cfg)
    return vllm_cfg


def _init_synthetic_layer_weights(
    layer: torch.nn.Module,
    *,
    seed: int,
    tp_rank: int,
    tp_size: int,
    route_pattern: str,
) -> None:
    """Populate realistic deterministic weights matching TP sharding before post-load processing."""
    # Replicated parameters share the same seed across ranks; TP-sharded params include tp_rank.
    rep_gen = torch.Generator(device="cpu").manual_seed(seed + layer.layer_idx * 1009)
    shard_gen = torch.Generator(device="cpu").manual_seed(seed + layer.layer_idx * 1009 + (tp_rank + 1) * 7919)

    def _fill_bf16(param: torch.Tensor, std: float, *, sharded: bool) -> None:
        g = shard_gen if sharded else rep_gen
        t = torch.randn(param.shape, generator=g, dtype=torch.float32) * std
        param.data.copy_(t.to(device=param.device, dtype=param.dtype))

    def _fill_fp32(param: torch.Tensor, std: float, *, sharded: bool, bias: float = 0.0) -> None:
        g = shard_gen if sharded else rep_gen
        t = torch.randn(param.shape, generator=g, dtype=torch.float32) * std + bias
        param.data.copy_(t.to(device=param.device, dtype=param.dtype))

    def _fill_int8_weight(param: torch.Tensor, *, sharded: bool) -> None:
        g = shard_gen if sharded else rep_gen
        t = torch.randint(-64, 65, param.shape, generator=g, dtype=torch.int8)
        param.data.copy_(t.to(device=param.device))

    def _fill_scale(param: torch.Tensor, val: float, *, sharded: bool) -> None:
        g = shard_gen if sharded else rep_gen
        t = (0.75 + 0.5 * torch.rand(param.shape, generator=g, dtype=torch.float32)) * val
        param.data.copy_(t.to(device=param.device, dtype=param.dtype))

    # Norms
    layer.input_layernorm.weight.data.fill_(1.0)
    layer.post_attention_layernorm.weight.data.fill_(1.0)

    # mHC parameters (replicated across ranks)
    _fill_fp32(layer.hc_attn_fn, 0.01, sharded=False)
    _fill_fp32(layer.hc_attn_base, 0.05, sharded=False)
    layer.hc_attn_scale.data.fill_(0.1)
    _fill_fp32(layer.hc_ffn_fn, 0.01, sharded=False)
    _fill_fp32(layer.hc_ffn_base, 0.05, sharded=False)
    layer.hc_ffn_scale.data.fill_(0.1)

    # KDA attention weights
    attn = layer.self_attn
    # in_proj_qkvbfg_a has sharded [q, k, v, b] + replicated [f_a, g_a] (last 256 rows)
    in_w = attn.in_proj_qkvbfg_a.weight
    qkvb_rows = int(in_w.shape[0]) - 256
    _fill_bf16(in_w[:qkvb_rows], 0.02, sharded=True)
    _fill_bf16(in_w[qkvb_rows:], 0.02, sharded=False)
    _fill_bf16(attn.f_b_proj.weight, 0.02, sharded=True)
    _fill_bf16(attn.g_b_proj.weight, 0.02, sharded=True)
    _fill_fp32(attn.conv1d.weight, 0.05, sharded=True)
    _fill_fp32(attn.A_log, 0.1, sharded=True, bias=-2.0)
    _fill_fp32(attn.dt_bias, 0.1, sharded=True, bias=-1.0)
    attn.o_norm.weight.data.fill_(1.0)

    if attn.o_proj.weight.dtype == torch.int8:
        _fill_int8_weight(attn.o_proj.weight, sharded=True)
        # RowParallelLinear down-projection per-output-channel scale is replicated across TP ranks.
        _fill_scale(attn.o_proj.weight_scale, 2.5e-4, sharded=False)
        attn.o_proj.weight_offset.data.zero_()
    else:
        _fill_bf16(attn.o_proj.weight, 0.02, sharded=True)

    # MLP / MoE weights
    if layer._mlp_is_moe:
        moe = layer.mlp
        _fill_bf16(moe.gate.weight, 0.03, sharded=False)
        if moe.gate.e_score_correction_bias is not None:
            num_routed = int(moe.gate.e_score_correction_bias.numel())
            if route_pattern == "uniform":
                moe.gate.e_score_correction_bias.data.zero_()
            elif route_pattern == "skew":
                ranks_idx = torch.arange(num_routed, dtype=torch.float32)
                bias = 0.8 / (1.0 + ranks_idx / 16.0)
                moe.gate.e_score_correction_bias.data.copy_(bias.to(device=moe.gate.e_score_correction_bias.device))
            elif route_pattern == "hot8":
                bias = torch.zeros(num_routed, dtype=torch.float32)
                bias[: min(8, num_routed)] = 5.0
                moe.gate.e_score_correction_bias.data.copy_(bias.to(device=moe.gate.e_score_correction_bias.device))

        shared = moe.shared_experts
        _fill_int8_weight(shared.gate_up_proj.weight, sharded=True)
        _fill_scale(shared.gate_up_proj.weight_scale, 2.5e-4, sharded=True)
        shared.gate_up_proj.weight_offset.data.zero_()
        _fill_int8_weight(shared.down_proj.weight, sharded=True)
        _fill_scale(shared.down_proj.weight_scale, 2.5e-4, sharded=False)
        shared.down_proj.weight_offset.data.zero_()

        routed = moe.experts.routed_experts
        _fill_int8_weight(routed.w13_weight, sharded=True)
        _fill_scale(routed.w13_weight_scale, 2.5e-4, sharded=True)
        routed.w13_weight_offset.data.zero_()
        _fill_int8_weight(routed.w2_weight, sharded=True)
        _fill_scale(routed.w2_weight_scale, 2.5e-4, sharded=False)
        routed.w2_weight_offset.data.zero_()
    else:
        mlp = layer.mlp
        _fill_int8_weight(mlp.gate_up_proj.weight, sharded=True)
        _fill_scale(mlp.gate_up_proj.weight_scale, 2.5e-4, sharded=True)
        mlp.gate_up_proj.weight_offset.data.zero_()
        _fill_int8_weight(mlp.down_proj.weight, sharded=True)
        _fill_scale(mlp.down_proj.weight_scale, 2.5e-4, sharded=False)
        mlp.down_proj.weight_offset.data.zero_()


def _load_real_single_layer_weights(
    layer: torch.nn.Module,
    model_dir: Path,
    layer_idx: int,
) -> None:
    """Load ONLY the safetensors weights belonging to ``layer_idx`` into a standalone layer."""
    from safetensors.torch import safe_open
    from vllm.model_executor.layers.fused_moe import fused_moe_make_expert_params_mapping
    from vllm.model_executor.model_loader.weight_utils import default_weight_loader

    from vllm_ascend.models.glm5next.model import Glm5NextForConditionalGeneration

    index_path = model_dir / "model.safetensors.index.json"
    if not index_path.is_file():
        alt_index = model_dir / "quant_model_weights.safetensors.index.json"
        if alt_index.is_file():
            index_path = alt_index
    if index_path.is_file():
        weight_map = json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]
    else:
        single_file = model_dir / "model.safetensors"
        if not single_file.is_file():
            raise FileNotFoundError(f"No model.safetensors[.index.json] found in {model_dir}")
        with safe_open(str(single_file), framework="pt", device="cpu") as f:
            weight_map = {k: "model.safetensors" for k in f.keys()}  # noqa: SIM118

    needle = f".layers.{layer_idx}."
    shard_to_keys: dict[str, list[str]] = {}
    for k, shard in weight_map.items():
        if needle in k or k.startswith(f"layers.{layer_idx}."):
            shard_to_keys.setdefault(shard, []).append(k)
    if not shard_to_keys:
        raise RuntimeError(f"No checkpoint weights found for layer {layer_idx} in {model_dir}")

    mapper = Glm5NextForConditionalGeneration.hf_to_vllm_mapper
    params_dict = dict(layer.named_parameters())

    stacked_params_mapping = [
        (".conv1d", ".q_conv1d", 0),
        (".conv1d", ".k_conv1d", 1),
        (".conv1d", ".v_conv1d", 2),
        (".gate_up_proj", ".gate_proj", 0),
        (".gate_up_proj", ".up_proj", 1),
        (".in_proj_qkvbfg_a", ".q_proj", 0),
        (".in_proj_qkvbfg_a", ".k_proj", 1),
        (".in_proj_qkvbfg_a", ".v_proj", 2),
        (".in_proj_qkvbfg_a", ".b_proj", 3),
        (".in_proj_qkvbfg_a", ".f_a_proj", 4),
        (".in_proj_qkvbfg_a", ".g_a_proj", 5),
    ]
    num_routed_experts = int(getattr(layer, "num_experts", None) or DEFAULT_NUM_ROUTED_EXPERTS)
    expert_params_mapping = (
        fused_moe_make_expert_params_mapping(
            layer,
            ckpt_gate_proj_name="gate_proj",
            ckpt_down_proj_name="down_proj",
            ckpt_up_proj_name="up_proj",
            num_experts=num_routed_experts,
        )
        if layer._mlp_is_moe
        else []
    )

    loaded_count = 0
    for shard_file, keys in shard_to_keys.items():
        with safe_open(str(model_dir / shard_file), framework="pt", device="cpu") as f:
            for orig_key in keys:
                mapped = mapper._map_name(orig_key)
                if mapped is None:
                    continue
                marker = f"layers.{layer_idx}."
                pos = mapped.find(marker)
                if pos < 0:
                    continue
                rel_name = mapped[pos + len(marker) :]
                tensor = f.get_tensor(orig_key)

                matched = False
                for param_name, weight_name, shard_id in stacked_params_mapping:
                    if weight_name not in rel_name:
                        continue
                    if "mlp.experts." in rel_name and rel_name not in params_dict:
                        continue
                    cand = rel_name.replace(weight_name, param_name)
                    if cand not in params_dict:
                        continue
                    param = params_dict[cand]
                    param.weight_loader(param, tensor, shard_id)
                    matched = True
                    loaded_count += 1
                    break
                if matched:
                    continue

                for param_name, weight_name, expert_id, expert_shard_id in expert_params_mapping:
                    if weight_name not in rel_name:
                        continue
                    cand = rel_name.replace(weight_name, param_name)
                    if cand not in params_dict:
                        continue
                    param = params_dict[cand]
                    param.weight_loader(param, tensor, cand, expert_id=expert_id, shard_id=expert_shard_id)
                    matched = True
                    loaded_count += 1
                    break
                if matched:
                    continue

                if rel_name in params_dict:
                    param = params_dict[rel_name]
                    loader = getattr(param, "weight_loader", default_weight_loader)
                    loader(param, tensor)
                    loaded_count += 1

    if loaded_count == 0:
        raise RuntimeError(f"Loaded 0 parameters for layer {layer_idx} from {model_dir}")


def _postprocess_layer_weights(
    layer: torch.nn.Module,
    vllm_config: Any,
    device: torch.device,
) -> None:
    """Run vLLM post-load processing (NZ cast, transposes, merged conv weight)."""
    from vllm.model_executor.model_loader.utils import process_weights_after_loading

    process_weights_after_loading(layer, vllm_config.model_config, device)


def _build_decode_attn_metadata(
    layer: torch.nn.Module,
    rows: int,
    device: torch.device,
) -> tuple[dict[str, Any], torch.Tensor]:
    from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata

    from vllm_ascend.attention.gdn_attn_builder import GDNCausalConv1dMetadata, GDNDecodeMetadata

    query_start_loc = torch.arange(rows + 1, dtype=torch.int32, device=device)
    # Reserve slot 0 as NULL_BLOCK_ID (causal_conv1d_update skips cache_index == null_block_id=0).
    state_indices = torch.arange(1, rows + 1, dtype=torch.int32, device=device)
    actual_seq_lengths = torch.empty(rows + 1, dtype=torch.int32, device=device)
    actual_seq_lengths[0] = 0
    actual_seq_lengths[1:] = 1
    conv_out_buf = torch.zeros(
        (rows, 3 * layer.self_attn.local_projection_size),
        dtype=torch.bfloat16,
        device=device,
    )
    meta = GDNAttentionMetadata(
        **_filter_dataclass_kwargs(
            GDNAttentionMetadata,
            {
                "num_prefills": 0,
                "num_prefill_tokens": 0,
                "num_decodes": rows,
                "num_decode_tokens": rows,
                "num_spec_decodes": 0,
                "num_spec_decode_tokens": 0,
                "num_actual_tokens": rows,
                "has_initial_state": None,
                "chunk_indices": None,
                "chunk_offsets": None,
                "prefill_query_start_loc": None,
                "prefill_state_indices": None,
                "prefill_has_initial_state": None,
                "spec_query_start_loc": None,
                "non_spec_query_start_loc": query_start_loc,
                "spec_state_indices_tensor": None,
                "non_spec_state_indices_tensor": state_indices,
                "spec_sequence_masks": None,
                "spec_token_indx": None,
                "non_spec_token_indx": None,
                "num_accepted_tokens": None,
                "checkpoint": None,
            },
        )
    )
    meta.non_spec_prefill_metadata = None
    meta.spec_decode_metadata = None
    meta.pcp_context = None
    meta.non_spec_decode_metadata = GDNDecodeMetadata(
        causal_conv1d=GDNCausalConv1dMetadata(
            query_start_loc=query_start_loc,
            cache_indices=state_indices,
            initial_state_mode=None,
            output_buffer=conv_out_buf,
        ),
        actual_seq_lengths=actual_seq_lengths,
    )
    return {layer.self_attn.prefix: meta}, state_indices


def _build_megakernel_session(
    layer: torch.nn.Module,
    *,
    is_dense: bool,
    opapi_path: Path,
    header_path: Path,
    tp_group: Any,
    ep_group: Any,
    control_group: Any,
    tp_name: str,
    ep_name: str,
    tp_rank: int,
    tp_size: int,
    max_rows: int,
    tp_algorithm: str,
    ep_algorithm: str,
    pack_v6_nz_weights: bool,
    device: torch.device,
    max_cached_geometries: int = 16,
) -> tuple[Any, Any]:
    """Map live layer weights and initialize a repeatable Routed MoE-TP MegaKernel session."""
    from vllm_ascend.models.glm5next.mega_kernel_abi import (
        NATIVE_SHARED_PROTOCOL,
        ReviewedAbi,
        aligned_copy,
        check_abi_tensor,
        shifted_in_proj_rows,
    )
    from vllm_ascend.models.glm5next.mega_kernel_collectives import admission_control
    from vllm_ascend.models.glm5next.mega_kernel_manifest import model_attributes
    from vllm_ascend.models.glm5next.mega_kernel_torch_session import (
        Mc2SessionConfig,
        SharedStepBufferPool,
        create_torch_session,
        load_torch_mc2_extension,
    )
    from vllm_ascend.models.glm5next.mega_kernel_weights import (
        _reuse_or_align_weights,
        map_static_weights,
        pack_kda_v6_nz_weights,
    )

    heads = int(layer.self_attn.local_num_heads)
    model_heads = int(layer.self_attn.num_heads)
    local_range = (tp_rank * heads, (tp_rank + 1) * heads)

    weights = map_static_weights(
        layer,
        ep_rank=0,
        ep_world=1,
        allow_nz=True,
        expert_postprocessed=True,
        expert_interleave=False,
        routed_moe_tp=True,
        tp_size=tp_size,
        tp_rank=tp_rank,
        allow_dense_mlp=is_dense,
    )
    weights = _reuse_or_align_weights(
        weights,
        device,
        check_abi_tensor,
        aligned_copy,
        allow_routed_tp_expert=True,
        dense_tp=is_dense,
    )
    in_proj_shifted_faga = False
    if pack_v6_nz_weights:
        weights = pack_kda_v6_nz_weights(weights, heads=heads, allow_nz=True, dense_tp=is_dense)
        weights = _reuse_or_align_weights(
            weights,
            device,
            check_abi_tensor,
            aligned_copy,
            allow_routed_tp_expert=True,
            allow_2d_nz=True,
            dense_tp=is_dense,
        )
        in_proj_shifted_faga = int(weights["projection_weight"].shape[0]) == shifted_in_proj_rows(heads) and int(
            weights["projection_weight"].shape[0]
        ) != (385 * heads + 256)

    attrs = model_attributes(layer, ep_world=1, tp_size=tp_size, routed_moe_tp=True)
    header_sha256 = hashlib.sha256(header_path.read_bytes()).hexdigest()
    max_cap = max(64, max_rows)
    abi = ReviewedAbi(
        header_sha256,
        NATIVE_SHARED_PROTOCOL,
        max_cap,
        max_cap * tp_size,
        True,
        True,
        50,
    )
    abi.validate()
    prop_rounds = admission_control(
        1,
        tp_size,
        True,
        replicated_shared=False,
        routed_moe_tp=True,
        skip_unused_diag_outputs=True,
        dense_tp=is_dense,
        in_proj_shifted_faga=in_proj_shifted_faga,
    )
    local_shared_width = int(weights["expert_down_weight"].shape[1])
    dummy_digests = ("0" * 64,) * tp_size
    op, prepare_fn = load_torch_mc2_extension()
    geom_cap = max(16, int(max_cached_geometries))
    pool = SharedStepBufferPool(
        device,
        max_cached_geometries=geom_cap,
        control_device=torch.device("cpu"),
        reuse_output_banks_across_buckets=True,
        stub_unused_diag_outputs=True,
    )
    sc = Mc2SessionConfig(
        str(opapi_path),
        str(header_path),
        abi,
        heads,
        model_heads,
        local_range,
        control_group,
        tp_group,
        ep_group,
        torch.device("cpu"),
        tp_algorithm,
        ep_algorithm,
        dummy_digests,
        head_shard_digests=dummy_digests,
        shared_shard_digests=dummy_digests,
        model_shared_intermediate=local_shared_width * tp_size,
        padding_supported=True,
        shared_tp_sharded=True,
        native_shared=True,
        consumer_readback=False,
        repeatable_executor=True,
        sync_per_layer=False,
        defer_state_commit=True,
        max_cached_geometries=geom_cap,
        tp_group_name=tp_name,
        ep_group_name=ep_name,
        ep_rank=0,
        propagation_rounds=prop_rounds,
        generated_header_sha256=header_sha256,
        compute_device=device,
        routed_moe_tp=True,
        skip_unused_diag_outputs=True,
        dense_tp=is_dense,
        in_proj_shifted_faga=in_proj_shifted_faga,
        stub_unused_diag_outputs=True,
        zero_copy_kda_entry=True,
        compact_mhc_boundary=True,
        compact_mhc_exit_static=True,
    )
    session = create_torch_session(
        sc,
        lambda: f"bench_layer_{layer.layer_idx}",
        layer_idx=layer.layer_idx,
        layer_ordinal=0,
        static_weights=weights,
        attrs=attrs,
        buffer_pool=pool,
        op=op,
        prepare_fn=prepare_fn,
    )
    return session, pool


def _measure_callable(
    fn,
    *,
    warmup: int,
    trials: int,
    iters_per_trial: int,
    control_group: Any,
    device: torch.device,
    ops_per_iter: int = 1,
) -> tuple[float, float]:
    """Run synchronized warmup + trials and return (median_us, p90_us) using worst-rank per trial."""
    if ops_per_iter < 1:
        raise ValueError(f"ops_per_iter must be >= 1, got {ops_per_iter}")
    for _ in range(warmup):
        fn()
    torch.npu.synchronize(device)
    dist.barrier(group=control_group)

    trial_us: list[float] = []
    start_ev = torch.npu.Event(enable_timing=True)
    end_ev = torch.npu.Event(enable_timing=True)
    denom = float(iters_per_trial * ops_per_iter)
    for _ in range(trials):
        dist.barrier(group=control_group)
        torch.npu.synchronize(device)
        start_ev.record()
        for _ in range(iters_per_trial):
            fn()
        end_ev.record()
        end_ev.synchronize()
        local_us = float(start_ev.elapsed_time(end_ev)) * 1000.0 / denom
        t = torch.tensor([local_us], dtype=torch.float64, device="cpu")
        dist.all_reduce(t, op=dist.ReduceOp.MAX, group=control_group)
        trial_us.append(float(t.item()))

    trial_us.sort()
    med = float(statistics.median(trial_us))
    p90_idx = min(len(trial_us) - 1, max(0, math.ceil(0.9 * len(trial_us)) - 1))
    p90 = float(trial_us[p90_idx])
    return med, p90


def _benchmark_one_layer(
    *,
    layer: torch.nn.Module,
    layer_name: str,
    is_dense: bool,
    vllm_config: Any,
    session: Any,
    pool: Any,
    args: argparse.Namespace,
    control_group: Any,
    device: torch.device,
    rank: int,
) -> list[RowBenchResult]:
    from vllm.config import CUDAGraphMode

    from vllm_ascend.ascend_forward_context import set_ascend_forward_context

    def _alloc_aligned(shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
        if session is not None:
            from vllm_ascend.models.glm5next.mega_kernel_abi import aligned_empty

            return aligned_empty(shape, dtype, device)
        return torch.empty(shape, dtype=dtype, device=device)

    max_rows = max(args.rows)
    cache_slots = max(128, max_rows + 16)
    local_heads = int(layer.self_attn.local_num_heads)
    conv_state_len = int(getattr(layer.self_attn, "conv_size", DEFAULT_CONV_KERNEL)) - 1
    conv_state = _alloc_aligned(
        (cache_slots, conv_state_len, 3 * local_heads * 128),
        torch.bfloat16,
    )
    rec_state = _alloc_aligned((cache_slots, local_heads, 128, 128), torch.float32)
    layer.self_attn.kv_cache = (conv_state, rec_state)
    # Match production cache layout: dim_first=False -> [slots, conv_size - 1, 3*H*128]
    layer.self_attn._conv_state_dim_first = False

    dummy_model = SimpleNamespace(model=SimpleNamespace(start_layer=layer.layer_idx))
    modes = ("graph", "eager") if args.mode == "both" else (args.mode,)
    graph_unroll = int(getattr(args, "graph_unroll", 1))
    if graph_unroll < 1:
        raise ValueError(f"--graph-unroll must be >= 1, got {graph_unroll}")
    capture_stream = torch.npu.Stream(device=device) if "graph" in modes else None
    results: list[RowBenchResult] = []

    for rows in args.rows:
        gen = torch.Generator(device="cpu").manual_seed(args.seed + layer.layer_idx * 131 + rows * 17)
        hidden = _alloc_aligned((rows, DEFAULT_HIDDEN_SIZE), torch.bfloat16)
        hidden.copy_((torch.randn((rows, DEFAULT_HIDDEN_SIZE), generator=gen) * 0.25).to(torch.bfloat16))
        residual = _alloc_aligned((rows, 4, DEFAULT_HIDDEN_SIZE), torch.bfloat16)
        residual.copy_((torch.randn((rows, 4, DEFAULT_HIDDEN_SIZE), generator=gen) * 0.25).to(torch.bfloat16))
        post = _alloc_aligned((rows, 4, 1), torch.float32)
        post.copy_(torch.rand((rows, 4, 1), generator=gen) * 0.5 + 0.25)
        comb = _alloc_aligned((rows, 4, 4), torch.float32)
        raw_c = torch.rand((rows, 4, 4), generator=gen) + 0.1
        comb.copy_(raw_c / raw_c.sum(dim=-1, keepdim=True))
        positions = torch.arange(rows, dtype=torch.int64, device=device)

        init_conv = (torch.randn(conv_state.shape, generator=gen) * 0.1).to(device=device, dtype=torch.bfloat16)
        init_rec = (torch.randn(rec_state.shape, generator=gen) * 0.05).to(device=device, dtype=torch.float32)
        # Keep reserved NULL_BLOCK_ID slot 0 zeroed.
        init_conv[0].zero_()
        init_rec[0].zero_()

        attn_meta, state_indices_i32 = _build_decode_attn_metadata(layer, rows, device)
        slots_i64 = state_indices_i32.to(torch.int64)
        mk_state_indices_i32 = _alloc_aligned((rows, 2), torch.int32)
        mk_state_indices_i32.copy_(state_indices_i32.unsqueeze(1).expand(rows, 2))

        # ---- Single-step accuracy parity check (non-timed) ----
        hidden_cos: float | None = None
        hidden_max_abs: float | None = None
        row_cos_min: float | None = None
        row_cos_median: float | None = None
        conv_max_abs: float | None = None
        rec_max_abs: float | None = None
        active_experts_mean: float | None = None
        max_tok_per_exp: int | None = None
        topk_id_overlap: float | None = None
        if not args.skip_accuracy and session is not None:
            conv_state.copy_(init_conv)
            rec_state.copy_(init_rec)
            native_route_ctx = _capture_native_route_ids(layer) if not is_dense else contextlib.nullcontext([])
            with (
                torch.inference_mode(),
                native_route_ctx as native_routes,
                set_ascend_forward_context(
                    attn_meta,
                    vllm_config,
                    num_tokens=rows,
                    num_actual_tokens=rows,
                    aclgraph_runtime_mode=CUDAGraphMode.NONE,
                    model_instance=dummy_model,
                ),
            ):
                ref_h, ref_r, ref_p, ref_c = layer(positions, hidden, residual, post, comb)
            torch.npu.synchronize(device)
            ref_h_cpu = ref_h.detach().cpu()
            ref_conv_cpu = conv_state[1 : rows + 1].detach().cpu()
            ref_rec_cpu = rec_state[1 : rows + 1].detach().cpu()
            native_route_ids = native_routes[0].detach().cpu() if (not is_dense and len(native_routes) == 1) else None

            conv_state.copy_(init_conv)
            rec_state.copy_(init_rec)
            with torch.inference_mode():
                mk_h, _mk_r, _mk_p, _mk_c = session.forward_layer(
                    hidden_states=hidden,
                    residual=residual,
                    post=post,
                    comb=comb,
                    conv_state=conv_state,
                    recurrent_state=rec_state,
                    conv_slots_i64=slots_i64,
                    rec_slots_i64=slots_i64,
                    is_first_layer=False,
                    capture_routes=(not is_dense),
                    defer_commit=False,
                )
            torch.npu.synchronize(device)
            hidden_cos, hidden_max_abs = compute_parity_metrics(ref_h_cpu, mk_h)
            row_cos_min, row_cos_median = compute_row_cosine_stats(ref_h_cpu, mk_h)
            _, conv_max_abs = compute_parity_metrics(ref_conv_cpu, conv_state[1 : rows + 1])
            _, rec_max_abs = compute_parity_metrics(ref_rec_cpu, rec_state[1 : rows + 1])
            if not is_dense:
                mk_route_ids = getattr(session, "last_route_ids", None)
                active_experts_mean, max_tok_per_exp, topk_id_overlap = compute_routing_diagnostics(
                    mk_route_ids,
                    native_route_ids,
                    rows=rows,
                )

        # ---- Timed A/B in requested mode(s) ----
        for mode in modes:
            conv_state.copy_(init_conv)
            rec_state.copy_(init_rec)
            if mode == "graph":
                from vllm.forward_context import get_forward_context

                assert capture_stream is not None
                # Arm 1: Native TP ACLGraph capture (symmetric graph_unroll calls inside one NPUGraph)
                native_graph = torch.npu.NPUGraph()
                with torch.inference_mode():
                    # 2 warmups on capture_stream before graph capture (matches vLLM ACLGraph runner)
                    for _ in range(2):
                        with (
                            set_ascend_forward_context(
                                attn_meta,
                                vllm_config,
                                num_tokens=rows,
                                num_actual_tokens=rows,
                                aclgraph_runtime_mode=CUDAGraphMode.FULL,
                                model_instance=dummy_model,
                            ),
                            torch.npu.stream(capture_stream),
                        ):
                            layer(positions, hidden, residual, post, comb)
                    capture_stream.synchronize()
                    dist.barrier(group=control_group)
                    with set_ascend_forward_context(
                        attn_meta,
                        vllm_config,
                        num_tokens=rows,
                        num_actual_tokens=rows,
                        aclgraph_runtime_mode=CUDAGraphMode.FULL,
                        model_instance=dummy_model,
                    ):
                        fwd_ctx = get_forward_context()
                        has_moe_layer_index = hasattr(fwd_ctx, "moe_layer_index")
                        saved_moe_layer_index = getattr(fwd_ctx, "moe_layer_index", None)
                        fwd_ctx.capturing = True
                        try:
                            with torch.npu.graph(native_graph, stream=capture_stream):
                                for _ in range(graph_unroll):
                                    if has_moe_layer_index:
                                        fwd_ctx.moe_layer_index = saved_moe_layer_index
                                    _native_out = layer(positions, hidden, residual, post, comb)
                        finally:
                            fwd_ctx.capturing = False
                            if has_moe_layer_index:
                                fwd_ctx.moe_layer_index = saved_moe_layer_index
                capture_stream.synchronize()
                conv_state.copy_(init_conv)
                rec_state.copy_(init_rec)
                torch.npu.synchronize(device)
                native_med, native_p90 = _measure_callable(
                    native_graph.replay,
                    warmup=args.warmup,
                    trials=args.trials,
                    iters_per_trial=args.iters_per_trial,
                    ops_per_iter=graph_unroll,
                    control_group=control_group,
                    device=device,
                )
                del native_graph
                gc.collect()

                # Arm 2: MegaKernel TP ACLGraph capture (production-parity: direct_live_ssm +
                # zero_copy_kda_entry + compact_mhc_boundary + reset_status=False inside graph)
                if session is not None:
                    conv_state.copy_(init_conv)
                    rec_state.copy_(init_rec)
                    use_compact_exit = rows > 1
                    binding = session.ensure_geometry(
                        rows,
                        capture_stream,
                        live_conv_state=conv_state,
                        live_recurrent_state=rec_state,
                        state_indices=mk_state_indices_i32,
                        compact_mhc_exit=use_compact_exit,
                    )
                    binding.bucket.set_active_rows(rows)
                    mk_graph = torch.npu.NPUGraph()
                    with torch.inference_mode():
                        with torch.npu.stream(capture_stream):
                            for _ in range(2):
                                session.forward_layer_graph(
                                    binding=binding,
                                    hidden_states=hidden,
                                    residual=residual,
                                    post=post,
                                    comb=comb,
                                    conv_state=conv_state,
                                    recurrent_state=rec_state,
                                    conv_slots_i64=slots_i64,
                                    rec_slots_i64=slots_i64,
                                    is_first_layer=False,
                                    reset_status=False,
                                    skip_output_compact=(rows == 1),
                                    compact_mhc_exit=use_compact_exit,
                                )
                        capture_stream.synchronize()
                        dist.barrier(group=control_group)
                        with torch.npu.graph(mk_graph, stream=capture_stream):
                            for _ in range(graph_unroll):
                                _mk_out = session.forward_layer_graph(
                                    binding=binding,
                                    hidden_states=hidden,
                                    residual=residual,
                                    post=post,
                                    comb=comb,
                                    conv_state=conv_state,
                                    recurrent_state=rec_state,
                                    conv_slots_i64=slots_i64,
                                    rec_slots_i64=slots_i64,
                                    is_first_layer=False,
                                    reset_status=False,
                                    skip_output_compact=(rows == 1),
                                    compact_mhc_exit=use_compact_exit,
                                )
                    capture_stream.synchronize()
                    # Reset KDA live states and poison status slab ONCE before timed replay
                    # (matching production status_check_interval=0) so post-replay verification
                    # proves execution cleared all 5 status headers with 0 Fill/ViewCopy inside graph.
                    conv_state.copy_(init_conv)
                    rec_state.copy_(init_rec)
                    _poison_kda_status_slab(
                        binding,
                        rows,
                        skip_unused_diag=bool(getattr(session, "skip_unused_diag_outputs", True)),
                    )
                    torch.npu.synchronize(device)
                    mk_med, mk_p90 = _measure_callable(
                        mk_graph.replay,
                        warmup=args.warmup,
                        trials=args.trials,
                        iters_per_trial=args.iters_per_trial,
                        ops_per_iter=graph_unroll,
                        control_group=control_group,
                        device=device,
                    )
                    if binding.status_slab_slice is not None and bool(torch.any(binding.status_slab_slice != 0).item()):
                        raise RuntimeError(
                            f"MegaKernel graph replay reported non-zero status on "
                            f"{layer_name} L{layer.layer_idx} r={rows}"
                        )
                    del mk_graph
                    gc.collect()
                else:
                    mk_med, mk_p90 = 0.0, 0.0
            else:
                # Eager mode A/B
                def _run_native_eager(
                    _attn_meta=attn_meta,
                    _rows=rows,
                    _positions=positions,
                    _hidden=hidden,
                    _residual=residual,
                    _post=post,
                    _comb=comb,
                ) -> None:
                    with (
                        torch.inference_mode(),
                        set_ascend_forward_context(
                            _attn_meta,
                            vllm_config,
                            num_tokens=_rows,
                            num_actual_tokens=_rows,
                            aclgraph_runtime_mode=CUDAGraphMode.NONE,
                            model_instance=dummy_model,
                        ),
                    ):
                        layer(_positions, _hidden, _residual, _post, _comb)

                native_med, native_p90 = _measure_callable(
                    _run_native_eager,
                    warmup=args.warmup,
                    trials=args.trials,
                    iters_per_trial=args.iters_per_trial,
                    control_group=control_group,
                    device=device,
                )

                if session is not None:
                    conv_state.copy_(init_conv)
                    rec_state.copy_(init_rec)

                    def _run_mk_eager(
                        _hidden=hidden,
                        _residual=residual,
                        _post=post,
                        _comb=comb,
                        _slots_i64=slots_i64,
                    ) -> None:
                        pool.abort_step(mark_failed=False)
                        with torch.inference_mode():
                            session.forward_layer(
                                hidden_states=_hidden,
                                residual=_residual,
                                post=_post,
                                comb=_comb,
                                conv_state=conv_state,
                                recurrent_state=rec_state,
                                conv_slots_i64=_slots_i64,
                                rec_slots_i64=_slots_i64,
                                is_first_layer=False,
                                commit_without_sync=True,
                            )

                    mk_med, mk_p90 = _measure_callable(
                        _run_mk_eager,
                        warmup=args.warmup,
                        trials=args.trials,
                        iters_per_trial=args.iters_per_trial,
                        control_group=control_group,
                        device=device,
                    )
                    pool.check_pending_statuses_local()
                else:
                    mk_med, mk_p90 = 0.0, 0.0

            saved_us = native_med - mk_med
            speedup_pct = (saved_us / native_med * 100.0) if native_med > 0.0 else 0.0
            res = RowBenchResult(
                layer_name=layer_name,
                layer_idx=layer.layer_idx,
                mode=mode,
                rows=rows,
                native_us_med=native_med,
                native_us_p90=native_p90,
                mk_us_med=mk_med,
                mk_us_p90=mk_p90,
                saved_us=saved_us,
                speedup_pct=speedup_pct,
                hidden_cosine=hidden_cos,
                hidden_max_abs=hidden_max_abs,
                conv_max_abs=conv_max_abs,
                rec_max_abs=rec_max_abs,
                active_experts_mean=active_experts_mean,
                max_tok_per_exp=max_tok_per_exp,
                topk_id_overlap=topk_id_overlap,
                row_cos_min=row_cos_min,
                row_cos_median=row_cos_median,
            )
            results.append(res)
            if rank == 0:
                diag_parts: list[str] = []
                if hidden_cos is not None:
                    diag_parts.append(f"cos={hidden_cos:.6f}")
                    if row_cos_min is not None and row_cos_median is not None:
                        diag_parts.append(f"row_cos={row_cos_min:.6f}/{row_cos_median:.6f}")
                    diag_parts.append(f"max_abs={hidden_max_abs:.2e}")
                if active_experts_mean is not None:
                    exp_str = f"exp={active_experts_mean:.0f}"
                    if max_tok_per_exp is not None:
                        exp_str += f"(max={max_tok_per_exp})"
                    diag_parts.append(exp_str)
                if topk_id_overlap is not None:
                    diag_parts.append(f"topk_overlap={topk_id_overlap * 100.0:.1f}%")
                diag_info = (" " + " ".join(diag_parts)) if diag_parts else ""
                print(
                    f"[{layer_name} L{layer.layer_idx}][{mode}][r={rows:2d}] "
                    f"Native={native_med:7.2f}us  MK={mk_med:7.2f}us  "
                    f"Delta={saved_us:+7.2f}us ({speedup_pct:+5.1f}%){diag_info}",
                    flush=True,
                )

    return results


def main(argv: list[str] | None = None) -> int:
    t0 = time.monotonic()
    args = parse_args(argv)
    layer_kinds = parse_layer_kinds(args.layers)
    if not args.rows or any(r <= 0 for r in args.rows):
        raise ValueError("--rows must contain positive integers")
    if args.graph_unroll < 1:
        raise ValueError(f"--graph-unroll must be >= 1, got {args.graph_unroll}")
    if args.dense_layer_idx <= 0:
        raise ValueError("--dense-layer-idx must be > 0 so mHC runs the steady-state hc_post_pre path")
    if args.moe_layer_idx <= 0:
        raise ValueError("--moe-layer-idx must be > 0 so mHC runs the steady-state hc_post_pre path")
    if args.load_real_weights and not args.model_dir:
        raise ValueError("--load-real-weights requires --model-dir")

    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", str(rank)))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size not in (2, 4, 8, 16):
        raise ValueError(f"Routed MoE TP MegaKernel requires WORLD_SIZE in {{2, 4, 8, 16}}, got {world_size}")

    opapi_path: Path | None = None
    header_path: Path | None = None
    if not args.native_only:
        opapi_path, header_path = resolve_opapi_and_header(args.opapi_path, args.generated_header)

    import torch_npu  # noqa: F401
    import transformers
    from vllm.config import set_current_vllm_config
    from vllm.distributed import ensure_model_parallel_initialized, init_distributed_environment
    from vllm.platforms import current_platform
    from vllm.utils.torch_utils import set_default_torch_dtype

    if hasattr(current_platform, "pre_register_and_update"):
        current_platform.pre_register_and_update()
    if not hasattr(transformers, "Glm5NextTextConfig"):
        from vllm.transformers_utils.configs.glm5_next import Glm5NextTextConfig

        transformers.Glm5NextTextConfig = Glm5NextTextConfig

    from vllm_ascend import ops as ascend_ops
    from vllm_ascend.ascend_forward_context import set_mc2_mask, set_mc2_tokens_capacity
    from vllm_ascend.distributed.parallel_state import init_ascend_model_parallel
    from vllm_ascend.models.glm5next.model import Glm5NextDecoderLayer
    from vllm_ascend.utils import adapt_patch, enable_custom_op, register_ascend_customop

    torch.npu.config.allow_internal_format = True
    torch.npu.set_device(local_rank)
    enable_custom_op()
    device = torch.device("npu", local_rank)

    # Resolve model & quant configs
    from_ckpt = bool(args.model_dir)
    if from_ckpt:
        model_dir = Path(args.model_dir).resolve()
        cfg_dict, quant_desc = _load_checkpoint_config_and_quant(model_dir)
        ckpt_linear_heads = int(cfg_dict.get("linear_num_heads", DEFAULT_LINEAR_NUM_HEADS))
        linear_heads = resolve_linear_num_heads(
            world_size,
            args.linear_num_heads,
            from_checkpoint=args.load_real_weights,
            default_heads=ckpt_linear_heads,
        )
        cfg_dict = dict(cfg_dict, linear_num_heads=linear_heads)
        ckpt_dense_inter = int(cfg_dict.get("intermediate_size", DEFAULT_DENSE_INTERMEDIATE_SIZE))
        if "dense" in layer_kinds:
            dense_inter = resolve_dense_intermediate_size(
                world_size,
                args.dense_intermediate_size,
                from_checkpoint=args.load_real_weights,
                default_width=ckpt_dense_inter,
            )
            cfg_dict = dict(cfg_dict, intermediate_size=dense_inter)
        else:
            dense_inter = ckpt_dense_inter
        model_name = str(model_dir)
    else:
        model_dir = None
        linear_heads = resolve_linear_num_heads(world_size, args.linear_num_heads, from_checkpoint=False)
        dense_inter = (
            resolve_dense_intermediate_size(world_size, args.dense_intermediate_size, from_checkpoint=False)
            if "dense" in layer_kinds
            else DEFAULT_DENSE_INTERMEDIATE_SIZE
        )
        cfg_dict = build_glm5next_text_config_dict(
            dense_intermediate_size=dense_inter,
            moe_layer_idx=args.moe_layer_idx,
            dense_layer_idx=args.dense_layer_idx,
            linear_num_heads=linear_heads,
        )
        target_specs = []
        if "moe" in layer_kinds:
            target_specs.append((args.moe_layer_idx, True))
        if "dense" in layer_kinds:
            target_specs.append((args.dense_layer_idx, False))
        quant_desc = build_synthetic_quant_description(target_specs)
        model_name = "synthetic-glm5.3-flash-w8a8"

    hf_text_config = _build_hf_text_config(cfg_dict)
    max_rows = max(args.rows)
    vllm_config = _create_vllm_config(
        hf_text_config,
        quant_desc,
        world_size=world_size,
        max_rows=max_rows,
        model_name=model_name,
    )

    # Mirror worker startup: apply worker-side patches and register Ascend OOT CustomOps
    # (AscendMoERunner, AscendRoutedExperts, AscendRMSNorm, AscendGateLinear, Ascend linears).
    # Keep set_current_vllm_config active across init_distributed_environment because
    # patch_distributed -> create_hccl_pg_options -> calculate_dp_buffer_size reads it.
    adapt_patch()
    ascend_ops.register_dummy_fusion_op()
    with set_current_vllm_config(vllm_config):
        register_ascend_customop(vllm_config)
        init_distributed_environment(
            world_size=world_size,
            rank=rank,
            distributed_init_method="env://",
            local_rank=local_rank,
            backend="hccl",
        )
        ensure_model_parallel_initialized(world_size, 1)
        init_ascend_model_parallel(vllm_config.parallel_config)
        set_mc2_tokens_capacity(vllm_config, max_num_reqs=max(64, max_rows), uniform_decode_query_len=1)
        set_mc2_mask(vllm_config, device)

    members = list(range(world_size))
    control_group = dist.new_group(ranks=members, backend="gloo")
    tp_group = None
    ep_group = None
    tp_name = ""
    ep_name = ""
    if not args.native_only:
        from vllm_ascend.models.glm5next.mega_kernel_collectives import HcclDomainInspector

        tp_group = dist.new_group(ranks=members, backend="hccl")
        ep_groups = [dist.new_group(ranks=[r], backend="hccl") for r in members]
        ep_group = ep_groups[rank]
        tp_name, ep_name = HcclDomainInspector().inspect((tp_group, ep_group), device, rank, world_size)
        # Warm up HCCL domains cleanly before layer construction
        ping = torch.ones(16, dtype=torch.float32, device=device)
        dist.all_reduce(ping, group=tp_group)
        dist.all_reduce(torch.ones(16, dtype=torch.float32, device=device), group=ep_group)
        torch.npu.synchronize(device)

    if rank == 0:
        weight_desc = f"real:{model_dir}" if args.load_real_weights else f"synthetic({args.route_pattern})"
        local_heads = linear_heads // world_size
        dense_desc = (
            f" dense_inter={dense_inter} (local_w={dense_inter // world_size})" if "dense" in layer_kinds else ""
        )
        key30_note = (
            ""
            if args.native_only or local_heads in (4, 8, 16)
            else (
                f"\n  [note] local_heads={local_heads} falls outside TILING_KEY=30 {{4, 8, 16}}; "
                f"pass --linear-num-heads {4 * world_size} for TP16-equivalent key-30 geometry."
            )
        )
        print(
            f"=== GLM-5.3-Flash Single-Layer TP{world_size} Benchmark ===\n"
            f"  layers={layer_kinds} rows={args.rows} mode={args.mode} weights={weight_desc}\n"
            f"  linear_heads={linear_heads} (local_heads={local_heads}){dense_desc}\n"
            f"  opapi={opapi_path}\n"
            f"  header={header_path}\n"
            f"  warmup={args.warmup} trials={args.trials} iters_per_trial={args.iters_per_trial} "
            f"graph_unroll={args.graph_unroll} pack_v6_nz={args.pack_v6_nz_weights}{key30_note}",
            flush=True,
        )

    all_results: dict[str, list[RowBenchResult]] = {}
    for kind in layer_kinds:
        is_dense = kind == "dense"
        layer_idx = args.dense_layer_idx if is_dense else args.moe_layer_idx
        layer_name = "Dense-KDA" if is_dense else "MoE-KDA"

        with set_current_vllm_config(vllm_config), set_default_torch_dtype(vllm_config.model_config.dtype):
            layer = Glm5NextDecoderLayer(
                vllm_config=vllm_config,
                config=hf_text_config,
                layer_idx=layer_idx,
                prefix=f"model.layers.{layer_idx}",
            ).to(device=device)

        if getattr(layer, "layer_kind", None) != "kda":
            raise ValueError(
                f"Layer {layer_idx} has layer_kind={getattr(layer, 'layer_kind', None)!r}; "
                f"{layer_name} benchmark requires a KDA ('linear_attention') layer"
            )
        if bool(getattr(layer, "_mlp_is_moe", False)) == is_dense:
            expected_mlp = "dense" if is_dense else "sparse (MoE)"
            raise ValueError(f"Layer {layer_idx} MLP kind does not match requested {layer_name} ({expected_mlp})")

        if args.load_real_weights:
            assert model_dir is not None
            _load_real_single_layer_weights(layer, model_dir, layer_idx)
        else:
            _init_synthetic_layer_weights(
                layer,
                seed=args.seed,
                tp_rank=rank,
                tp_size=world_size,
                route_pattern=args.route_pattern,
            )

        with set_current_vllm_config(vllm_config):
            _postprocess_layer_weights(layer, vllm_config, device)
        torch.npu.synchronize(device)
        dist.barrier(group=control_group)

        session = None
        pool = None
        if not args.native_only:
            assert opapi_path is not None and header_path is not None
            session, pool = _build_megakernel_session(
                layer,
                is_dense=is_dense,
                opapi_path=opapi_path,
                header_path=header_path,
                tp_group=tp_group,
                ep_group=ep_group,
                control_group=control_group,
                tp_name=tp_name,
                ep_name=ep_name,
                tp_rank=rank,
                tp_size=world_size,
                max_rows=max_rows,
                tp_algorithm=args.tp_algorithm,
                ep_algorithm=args.ep_algorithm,
                pack_v6_nz_weights=args.pack_v6_nz_weights,
                device=device,
                max_cached_geometries=max(16, len(args.rows) * 2),
            )
        try:
            layer_results = _benchmark_one_layer(
                layer=layer,
                layer_name=layer_name,
                is_dense=is_dense,
                vllm_config=vllm_config,
                session=session,
                pool=pool,
                args=args,
                control_group=control_group,
                device=device,
                rank=rank,
            )
            all_results[f"{layer_name} (L{layer_idx})"] = layer_results
        finally:
            vllm_config.compilation_config.static_forward_context.pop(layer.self_attn.prefix, None)
            if session is not None:
                session.close()
            if pool is not None:
                pool.close_all()
            del layer
            gc.collect()
            torch.npu.empty_cache()

    elapsed_s = time.monotonic() - t0
    if rank == 0:
        print(f"\nCompleted in {elapsed_s:.1f}s.\n")
        for title, rows_res in all_results.items():
            print(format_markdown_table(rows_res, title=f"{title} — TP{world_size}"))
            print()
        if args.json_out:
            out_path = Path(args.json_out)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "world_size": world_size,
                "elapsed_sec": round(elapsed_s, 2),
                "graph_unroll": args.graph_unroll,
                "args": vars(args),
                "opapi_path": str(opapi_path),
                "generated_header": str(header_path),
                "results": {k: [asdict(r) for r in v] for k, v in all_results.items()},
            }
            out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
            print(f"Wrote JSON report to {out_path}")

    dist.barrier(group=control_group)
    dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    sys.exit(main())
