# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Experimental GLM5Next MegaKernel startup bootstrap and cold admission."""

from __future__ import annotations

import gc
import hashlib
import json
import logging
import math
import os
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist

from vllm_ascend.models.glm5next.mega_kernel_abi import (
    ATTR_NAMES,
    HEAD_FIELDS,
    MLA_INT_ATTR_NAMES,
    MLA_PROTOCOL,
    MLA_TP_SHARDED_FIELDS,
    MODEL_FIELDS,
    NATIVE_SHARED_PROTOCOL,
    PADDING_PROTOCOL,
    SHARED_FIELDS,
    ReviewedAbi,
    StepIdentity,
    _is_nz,
    aligned_copy,
    check_abi_tensor,
    check_eps_close,
    check_positive_eps,
    expert_bank_digest,
    routed_tp_intermediate_width,
    shifted_in_proj_rows,
    tensor_sha256,
    validate_expert_bank,
    validate_mla_dtype_variant,
    validate_projection_shapes,
)
from vllm_ascend.models.glm5next.mega_kernel_adapter import (
    DecodeLayerAdapter,
    MegaKernelMlaBackend,
    MegaKernelModelBackend,
    MlaDecodeLayerAdapter,
    StepDecodeCoordinator,
    benchmark_consumer_ready,
    coordinate_layer_preflight,
    default_mla_metadata_provider,
    validate_model_path_config,
)
from vllm_ascend.models.glm5next.mega_kernel_collectives import (
    HcclDomainInspector,
    admission_control,
    agree_decode_step_contract,
    agree_dp_step_unified,
    agree_dp_tp_ep_topology,
    agree_or_abort,
    digest_agreement,
    dp_unified_compact_scratch_numel,
    validate_dp_tp_ep_topology,
)
from vllm_ascend.models.glm5next.mega_kernel_manifest import validate_shared_expert_tp_layout
from vllm_ascend.models.glm5next.mega_kernel_mla_session import (
    MlaSessionConfig,
    create_mla_torch_session,
    load_torch_mla_extension,
    mla_extension_capability_declared,
    mla_extension_supports_idx_k_norm_eps,
    mla_extension_supports_tp_world_size,
)
from vllm_ascend.models.glm5next.mega_kernel_scheduler import V2SchedulerEvidence
from vllm_ascend.models.glm5next.mega_kernel_torch_session import (
    Mc2SessionConfig,
    SharedStepBufferPool,
    create_torch_session,
    load_torch_mc2_extension,
)
from vllm_ascend.models.glm5next.mega_kernel_weights import (
    _reuse_or_align_weights,
    free_native_ep_expert_storage,
    install_kda_tp_prefill_moe_fallback,
    map_mla_static_weights,
    map_static_weights,
    pack_kda_v6_nz_weights,
    reshard_kda_ep_to_tp_weights,
)

logger = logging.getLogger(__name__)

_gate = None

_HCCL_FLAG_BASE_BYTES = 65536
_HCCL_FLAG_SLOT_BYTES = 512
_MLA_HIDDEN_BF16_BYTES = 4096 * 2
_MLA_MOE_TOPK = 8
_MLA_MOE_RESULT_BYTES = 8192
_MLA_MOE_INT8_TOKEN_RECORD_BYTES = 5120
_MLA_MOE_BF16_TOKEN_RECORD_BYTES = 512 + 4096 * 2
_MLA_ROUTED_EXPERTS = 288
_MLA_DP_FAST_PATH_MAX_ROWS = 64
_DEFAULT_HCCL_BUFFSIZE_MIB = 200


def _hccl_num_banks(world: int) -> int:
    return 4 if world <= 4 else 2


def _hccl_peer_slot_bytes(win_size_bytes: int, world: int) -> int:
    num_banks = _hccl_num_banks(world)
    bank_bytes = (win_size_bytes // num_banks) & ~511
    return (bank_bytes // world) & ~511


def _hccl_min_exp_bytes(world: int) -> int:
    return _HCCL_FLAG_BASE_BYTES + _hccl_num_banks(world) * world * _HCCL_FLAG_SLOT_BYTES


def resolve_hccl_buffsize_bytes() -> int:
    """Resolve effective HCCL window size in bytes from HCCL_BUFFSIZE env (CANN default 200 MiB)."""
    raw = os.environ.get("HCCL_BUFFSIZE")
    if raw is None or not raw.strip():
        return _DEFAULT_HCCL_BUFFSIZE_MIB * 1024 * 1024
    try:
        mb = int(raw.strip(), 10)
    except ValueError as exc:
        raise ValueError(f"invalid HCCL_BUFFSIZE={raw!r}: expected positive integer MiB") from exc
    if mb < 1:
        raise ValueError(f"invalid HCCL_BUFFSIZE={raw!r}: must be >= 1 MiB")
    return mb * 1024 * 1024


def _infer_mla_expert_dtype(layers: list[Any]) -> torch.dtype | None:
    if not layers:
        return None
    saw_int8 = False
    for layer in layers:
        routed = getattr(getattr(getattr(layer, "mlp", None), "experts", None), "routed_experts", None)
        w13 = getattr(routed, "w13_weight", None)
        w2 = getattr(routed, "w2_weight", None)
        if not isinstance(w13, torch.Tensor) or not isinstance(w2, torch.Tensor):
            return None
        if w13.dtype == torch.bfloat16 or w2.dtype == torch.bfloat16:
            return torch.bfloat16
        if w13.dtype != torch.int8 or w2.dtype != torch.int8:
            return None
        saw_int8 = True
    return torch.int8 if saw_int8 else None


def _is_valid_sha256_hex(value: Any) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(ch in "0123456789abcdef" for ch in value)


def validate_mla_hccl_window_budgets(
    *,
    tp_size: int,
    ep_world: int,
    dp_size: int,
    max_rows_per_source: int,
    max_total_rows: int,
    tp_win_bytes: int | None = None,
    ep_win_bytes: int | None = None,
    tp_exp_bytes: int | None = None,
    ep_exp_bytes: int | None = None,
    expert_dtype: torch.dtype | None = None,
    allow_dp_above_64: bool = False,
    routed_moe_tp: bool = False,
) -> tuple[int, int]:
    """Validate TP/EP HCCL window & expansion budgets and DP2 kMaxRows=64 cap against exact A3 MTE P2P formulas."""
    if (
        type(tp_size) is not int
        or type(ep_world) is not int
        or type(dp_size) is not int
        or tp_size < 1
        or ep_world < 1
        or dp_size < 1
        or dp_size * tp_size != ep_world
    ):
        raise ValueError(f"invalid MLA HCCL topology dp={dp_size} tp={tp_size} ep={ep_world}")
    if (
        type(max_rows_per_source) is not int
        or type(max_total_rows) is not int
        or max_rows_per_source < 1
        or max_total_rows < ep_world
    ):
        raise ValueError(
            f"invalid MLA row capacity max_rows_per_source={max_rows_per_source} max_total_rows={max_total_rows}"
        )
    max_admitted_rows = min(max_rows_per_source, max_total_rows // ep_world)
    if max_admitted_rows < 1:
        raise ValueError("MLA max_admitted_rows must be >= 1")
    if dp_size > 1 and max_admitted_rows > _MLA_DP_FAST_PATH_MAX_ROWS and not allow_dp_above_64:
        raise ValueError(
            f"MLA DP>1 (dp_size={dp_size}) max_rows_per_source={max_admitted_rows} exceeds MegaEpDpDispatch "
            f"kMaxRows={_MLA_DP_FAST_PATH_MAX_ROWS}; cap max_rows_per_source <= 64 or set allow_dp_mla_above_64=true"
        )
    default_win_bytes = resolve_hccl_buffsize_bytes()
    eff_tp_win = default_win_bytes if tp_win_bytes is None else int(tp_win_bytes)
    eff_ep_win = default_win_bytes if ep_win_bytes is None else int(ep_win_bytes)
    if eff_tp_win < 1 or eff_ep_win < 1:
        raise ValueError("HCCL window byte budget must be positive")
    if tp_size > 1:
        if tp_exp_bytes is not None:
            min_tp_exp = _hccl_min_exp_bytes(tp_size)
            if int(tp_exp_bytes) < min_tp_exp:
                raise ValueError(
                    f"MLA TP HCCL expansion window ({tp_exp_bytes} B) < minimum {min_tp_exp} B for tp_size={tp_size}"
                )
        need_tp_slot = ((max_admitted_rows * _MLA_HIDDEN_BF16_BYTES + 511) // 512) * 512
        actual_tp_slot = _hccl_peer_slot_bytes(eff_tp_win, tp_size)
        if actual_tp_slot < need_tp_slot:
            min_tp_mib = math.ceil(_hccl_num_banks(tp_size) * tp_size * need_tp_slot / (1024 * 1024))
            raise ValueError(
                f"MLA TP HCCL window too small for tp_size={tp_size}, max_rows={max_admitted_rows}: "
                f"peerSlotBytes={actual_tp_slot} < required {need_tp_slot} (set HCCL_BUFFSIZE >= {min_tp_mib} MiB)"
            )
    if ep_world > 1 and not routed_moe_tp:
        if ep_exp_bytes is not None:
            min_ep_exp = _hccl_min_exp_bytes(ep_world)
            if int(ep_exp_bytes) < min_ep_exp:
                raise ValueError(
                    f"MLA EP HCCL expansion window ({ep_exp_bytes} B) < minimum {min_ep_exp} B for ep_world={ep_world}"
                )
        max_local_experts = math.ceil(_MLA_ROUTED_EXPERTS / ep_world)
        max_topk_per_peer = min(_MLA_MOE_TOPK, max_local_experts)
        # INT8 dispatch uses 5120 B token records and 8192 B return records; BF16 independent
        # dispatch uses 8704 B (512 + 4096*2) token records. Default conservatively to BF16 when unknown.
        dispatch_record_bytes = (
            _MLA_MOE_INT8_TOKEN_RECORD_BYTES if expert_dtype == torch.int8 else _MLA_MOE_BF16_TOKEN_RECORD_BYTES
        )
        worst_record_bytes = max(dispatch_record_bytes, _MLA_MOE_RESULT_BYTES)
        need_ep_slot = ((max_admitted_rows * max_topk_per_peer * worst_record_bytes + 511) // 512) * 512
        actual_ep_slot = _hccl_peer_slot_bytes(eff_ep_win, ep_world)
        if actual_ep_slot < need_ep_slot:
            min_ep_mib = math.ceil(_hccl_num_banks(ep_world) * ep_world * need_ep_slot / (1024 * 1024))
            raise ValueError(
                f"MLA EP HCCL window too small for ep_world={ep_world}, max_rows={max_admitted_rows}: "
                f"peerSlotBytes={actual_ep_slot} < required {need_ep_slot} (set HCCL_BUFFSIZE >= {min_ep_mib} MiB)"
            )
    return eff_tp_win, eff_ep_win


def install_runner_hooks(runner_cls):
    """Install phase tracking once per worker before model execution."""
    global _gate
    if _gate is not None:
        raise RuntimeError("MC2 runner hook already installed")
    gate = V2SchedulerEvidence(runner_cls)
    gate.install()
    _gate = gate
    return gate


def uninstall_runner_hooks():
    """Remove the phase hook after all trace wrappers and model steps stop."""
    global _gate
    if _gate is None:
        return
    _gate.uninstall()
    _gate = None


def _all_true(local, device, group):
    flag = torch.tensor([int(bool(local))], dtype=torch.int32, device=device)
    dist.all_reduce(flag, op=dist.ReduceOp.MIN, group=group)
    return bool(flag.item())


def _layer_list(model, *, include_dense_kda: bool = False):
    from vllm_ascend.models.glm5next.model import Glm5NextDecoderLayer

    found = [
        m
        for _, m in model.named_modules()
        if isinstance(m, Glm5NextDecoderLayer)
        and getattr(m, "layer_kind", None) == "kda"
        and (getattr(m, "_mlp_is_moe", False) or include_dense_kda)
        and getattr(m, "mhc", False)
        and not getattr(m, "is_mtp_layer", True)
    ]
    by_id = {m.layer_idx: m for m in found}
    if not by_id or len(by_id) != len(found):
        raise ValueError("missing or duplicate KDA+MoE target layers")
    return [by_id[i] for i in sorted(by_id)]


def _mla_layer_list(model):
    from vllm_ascend.models.glm5next.model import Glm5NextDecoderLayer

    found = [
        m
        for _, m in model.named_modules()
        if isinstance(m, Glm5NextDecoderLayer)
        and getattr(m, "layer_kind", None) == "mla"
        and getattr(m, "_mlp_is_moe", False)
        and getattr(m, "mhc", False)
        and not getattr(m, "is_mtp_layer", True)
    ]
    by_id = {m.layer_idx: m for m in found}
    if len(by_id) != len(found):
        raise ValueError("duplicate MLA+MoE target layers")
    return [by_id[i] for i in sorted(by_id)]


def _mtp_block_list(mtp_model):
    from vllm_ascend.models.glm5next.model import Glm5NextDecoderLayer

    if mtp_model is None:
        return []
    found = [
        m
        for _, m in mtp_model.named_modules()
        if isinstance(m, Glm5NextDecoderLayer)
        and getattr(m, "layer_kind", None) == "mla"
        and getattr(m, "_mlp_is_moe", False)
        and getattr(m, "is_mtp_layer", False)
    ]
    by_id = {m.layer_idx: m for m in found}
    if len(by_id) != len(found):
        raise ValueError("duplicate MTP mtp_block layers")
    return [by_id[i] for i in sorted(by_id)]


def _build_mla_session_config(
    layer: Any,
    *,
    tp_name: str,
    ep_name: str,
    tp_alg: str,
    ep_alg: str,
    ep_rank: int,
    ep_world: int,
    device: Any,
    tp_size: int | None = None,
    mla_mode: int = 1,
    kda_heads_for_bank: int = 8,
    routed_moe_tp: bool = False,
) -> MlaSessionConfig:
    attn = layer.self_attn
    indexer = getattr(attn, "indexer", None)
    is_mtp = bool(getattr(layer, "is_mtp_layer", False))
    enable_mhc = bool(getattr(layer, "mhc", False)) and not is_mtp
    eff_tp_size = ep_world if tp_size is None else int(tp_size)
    if routed_moe_tp:
        if ep_world != 1 or ep_rank != 0:
            raise ValueError(
                f"MLA routed_moe_tp requires ep_world=1, ep_rank=0, got ep_world={ep_world}, ep_rank={ep_rank}"
            )
        routed_tp_intermediate_width(eff_tp_size)
    elif eff_tp_size < 1 or eff_tp_size > ep_world or ep_world % eff_tp_size != 0:
        raise ValueError(f"MLA tp_size={eff_tp_size} must evenly divide ep_world={ep_world}")
    idx_kpool = int(getattr(indexer, "index_kpool", 4))
    if idx_kpool != 4:
        raise ValueError(f"MLA MegaKernel requires index_kpool == 4, got {idx_kpool}")
    raw_rms_norm_eps = getattr(layer, "rms_norm_eps", 1e-6)
    rms_norm_eps = check_positive_eps(raw_rms_norm_eps, label="MLA rms_norm_eps")
    k_norm = getattr(indexer, "k_norm", None) if indexer is not None else None
    raw_idx_k_norm_eps = (
        getattr(k_norm, "eps", getattr(k_norm, "variance_epsilon", rms_norm_eps))
        if k_norm is not None
        else rms_norm_eps
    )
    idx_k_norm_eps = check_positive_eps(raw_idx_k_norm_eps, label="MLA indexer.k_norm.eps")
    for norm_name, norm_mod in (
        ("input_layernorm", getattr(layer, "input_layernorm", None)),
        ("post_attention_layernorm", getattr(layer, "post_attention_layernorm", None)),
        ("q_a_layernorm", getattr(attn, "q_a_layernorm", None)),
        ("kv_a_layernorm", getattr(attn, "kv_a_layernorm", None)),
    ):
        if norm_mod is None:
            continue
        norm_eps = getattr(norm_mod, "variance_epsilon", getattr(norm_mod, "eps", None))
        if norm_eps is not None:
            check_eps_close(norm_eps, rms_norm_eps, label=f"MLA {norm_name}")
    return MlaSessionConfig(
        tp_group_name=tp_name,
        ep_group_name=ep_name,
        tp_algorithm=tp_alg,
        ep_algorithm=ep_alg,
        ep_rank=ep_rank,
        ep_world=ep_world,
        compute_device=device,
        tp_world=eff_tp_size,
        mla_mode=int(mla_mode),
        enable_mhc=enable_mhc,
        reduce_attn_tp=(eff_tp_size > 1),
        num_local_heads=int(attn.num_local_heads),
        q_lora_rank=int(attn.q_lora_rank),
        kv_lora_rank=int(attn.kv_lora_rank),
        qk_nope_head_dim=int(attn.qk_nope_head_dim),
        v_head_dim=int(attn.v_head_dim),
        index_n_heads=int(getattr(indexer, "n_head", 32)),
        index_head_dim=int(getattr(indexer, "head_dim", 128)),
        index_kpool=idx_kpool,
        index_topk=int(getattr(indexer, "topk_tokens", 2048)),
        hc_mult=int(getattr(layer, "n", 4)),
        sinkhorn_iters=int(getattr(layer, "mhc_sinkhorn_iterations", 20)),
        rms_norm_eps=rms_norm_eps,
        hc_eps=float(getattr(layer, "hc_eps", 1e-6)),
        mhc_post_mult=float(getattr(layer, "mhc_post_mult_value", 2.0)),
        routed_scaling_factor=float(getattr(getattr(layer, "mlp", None), "routed_scaling_factor", 2.5)),
        softmax_scale=float(getattr(attn, "scaling", 256**-0.5)),
        kda_heads_for_bank=int(kda_heads_for_bank),
        idx_k_norm_eps=idx_k_norm_eps,
        routed_moe_tp=routed_moe_tp,
    )


def _check_attrs(layer, attrs, stage, world):
    if not isinstance(attrs, dict) or set(attrs) != set(ATTR_NAMES):
        raise ValueError("manifest must contain all 18 actual operator attributes")
    expected = {
        "hc_mult": layer.n,
        "hc_sinkhorn_iters": layer.mhc_sinkhorn_iterations,
        "hc_eps": layer.hc_eps,
        "norm_eps": layer.rms_norm_eps,
        "layer_rms_eps": layer.input_layernorm.variance_epsilon,
        "stage_limit": stage,
        "conv_slot": 0,
        "lower_bound": layer.self_attn.kda_lower_bound,
        "ffn_hc_eps": layer.hc_eps,
        "ffn_norm_eps": layer.rms_norm_eps,
        "ffn_layer_rms_eps": layer.post_attention_layernorm.variance_epsilon,
        "mhc_post_mult_value": layer.mhc_post_mult_value,
        "router_mode": 1,
        "expert_id": -1,
        "route_ordinal": 0,
        "down_expert_id": -1,
        "ep_world_size": world,
    }
    for key, value in expected.items():
        if attrs[key] != value:
            raise ValueError(f"model and reviewed manifest disagree on {key}")
    eps = getattr(layer.self_attn.o_norm, "eps", None)
    if eps is None or attrs["output_norm_eps"] != eps:
        raise ValueError("output norm epsilon missing or disagrees with model")


def _opt_bool(cfg: dict[str, Any], key: str, default: bool) -> bool:
    val = cfg.get(key, default)
    if type(val) is not bool:
        raise ValueError(f"{key} must be a boolean")
    return val


def _opt_optional_bool(cfg: dict[str, Any], key: str) -> bool | None:
    val = cfg.get(key)
    if val is not None and type(val) is not bool:
        raise ValueError(f"{key} must be a boolean")
    return val


def _opt_pos_int(cfg: dict[str, Any], key: str, default: int) -> int:
    val = cfg.get(key, default)
    if type(val) is not int or val < 1:
        raise ValueError(f"{key} must be a positive integer")
    return val


def _verify_layer_weights_startup(
    weights: dict[str, Any],
    manifest_item: dict[str, Any],
    *,
    heads: int,
    tp_rank: int,
    ep_rank: int,
    world: int,
    tp_size: int | None = None,
    expert_interleave: bool = False,
    routed_moe_tp: bool = False,
    dense_tp: bool = False,
) -> tuple[str, bytes]:
    eff_tp_size = world if tp_size is None else int(tp_size)
    validate_projection_shapes(weights, heads)
    raw_shared_width = manifest_item.get("model_shared_intermediate")
    if type(raw_shared_width) is not int:
        raise ValueError("model_shared_intermediate in manifest must be an integer")
    shared_width = raw_shared_width
    local_shared_width = int(weights["expert_down_weight"].shape[1])
    if shared_width <= 0 or shared_width > 2048 * eff_tp_size:
        raise ValueError("unsupported model_shared_intermediate in manifest")
    if local_shared_width <= 0 or local_shared_width > 2048:
        raise ValueError("unsupported local shared intermediate width")
    observed_widths = manifest_item.get("observed_local_shared_widths")
    if observed_widths is not None:
        if (
            not isinstance(observed_widths, list)
            or len(observed_widths) != eff_tp_size
            or any(type(w) is not int or w <= 0 or w > 2048 for w in observed_widths)
            or sum(observed_widths) != shared_width
            or observed_widths[tp_rank] != local_shared_width
        ):
            raise ValueError("observed_local_shared_widths disagrees with model_shared_intermediate or local shard")
    elif local_shared_width * eff_tp_size != shared_width:
        raise ValueError("local shared intermediate width * tp_size disagrees with model_shared_intermediate")
    expected_expert_digests = eff_tp_size if routed_moe_tp else world
    if len(manifest_item["expert_shard_digests"]) != expected_expert_digests:
        raise ValueError("expert_shard_digests length disagrees with expert shard world size")
    if len(manifest_item["head_shard_digests"]) != eff_tp_size:
        raise ValueError("head_shard_digests length disagrees with TP size")
    if len(manifest_item["shared_shard_digests"]) != eff_tp_size:
        raise ValueError("shared_shard_digests length disagrees with TP size")
    validate_expert_bank(
        weights,
        ep_rank,
        world,
        "sharded",
        shared_width=local_shared_width,
        expert_interleave=expert_interleave,
        routed_moe_tp=routed_moe_tp,
        tp_size=eff_tp_size,
        dense_tp=dense_tp,
    )
    expert_digest_idx = tp_rank if routed_moe_tp else ep_rank
    if expert_bank_digest(weights) != manifest_item["expert_shard_digests"][expert_digest_idx]:
        raise ValueError("local expert shard disagrees with reviewed manifest")
    head_fields = [
        (name, weights[name]) for name in MODEL_FIELDS if name in HEAD_FIELDS and weights.get(name) is not None
    ]
    if tensor_sha256(head_fields).hex() != manifest_item["head_shard_digests"][tp_rank]:
        raise ValueError("local head weights differ from reviewed shard manifest")
    shared_fields = [
        (name, weights[name]) for name in MODEL_FIELDS if name in SHARED_FIELDS and weights.get(name) is not None
    ]
    if tensor_sha256(shared_fields).hex() != manifest_item["shared_shard_digests"][tp_rank]:
        raise ValueError("local shared-expert weights differ from reviewed shard manifest")
    rep_fields = [
        (name, weights[name])
        for name in MODEL_FIELDS
        if name not in HEAD_FIELDS and name not in SHARED_FIELDS and weights.get(name) is not None
    ]
    rep_hash = tensor_sha256(rep_fields).hex()
    fa_ga_fields = [("f_g_a", weights["projection_weight"][-256:])]
    if weights.get("in_projection_scale") is not None:
        fa_ga_fields.append(("f_g_a_scale", weights["in_projection_scale"][-256:]))
    return rep_hash, tensor_sha256(fa_ga_fields)


def _all_gather_tp_tensor_shards(tensor: torch.Tensor, tp_group: Any, tp_size: int) -> list[torch.Tensor]:
    """All-gather equal-shaped contiguous tensor shards across tp_group (HCCL and CPU Gloo safe)."""
    src = tensor.contiguous()
    if src.device.type == "cpu" and src.dtype == torch.bfloat16:
        src_bytes = src.view(torch.uint8)
        byte_shards = [torch.empty_like(src_bytes) for _ in range(tp_size)]
        dist.all_gather(byte_shards, src_bytes, group=tp_group)
        return [b.view(torch.bfloat16).reshape(src.shape) for b in byte_shards]
    shards = [torch.empty_like(src) for _ in range(tp_size)]
    dist.all_gather(shards, src, group=tp_group)
    return shards


def _replicate_shared_expert_weights_across_tp(
    weights: dict[str, Any],
    *,
    tp_group: Any,
    tp_size: int,
    expected_total_width: int,
    shared_shard_digests: list[str] | tuple[str, ...],
) -> dict[str, Any]:
    """All-gather TP-sharded shared_experts weights across tp_group into full non-TP replicated buffers.

    Preserves SwiGLU [gate; up] channel layout by splitting local [gate_r; up_r] via chunk(2, dim=0)
    before gathering gate and up shards independently, gathers down_proj along dim=1, verifies every
    gathered shard against shared_shard_digests[0..tp_size-1], and checks RowParallelLinear down_proj
    per-output-channel weight_scale equality across TP ranks.
    """
    if (
        type(expected_total_width) is not int
        or not 1 <= expected_total_width <= 2048
        or expected_total_width % 128 != 0
    ):
        raise ValueError(
            f"replicated shared expert total width must be 128-aligned in 1..2048, got {expected_total_width!r}"
        )
    up = weights["expert_weight"]
    down = weights["expert_down_weight"]
    if not isinstance(up, torch.Tensor) or not isinstance(down, torch.Tensor):
        raise ValueError("missing shared expert weight tensors")
    local_w = int(down.shape[1])
    if local_w <= 0 or local_w * tp_size != expected_total_width:
        raise ValueError(
            f"replicate_shared_experts requires uniform TP shards: local_shared_width={local_w} * tp_size={tp_size} "
            f"!= model_shared_intermediate={expected_total_width}"
        )
    if tuple(up.shape) != (2 * local_w, 4096) or tuple(down.shape) != (4096, local_w):
        raise ValueError("unexpected local shared expert weight shapes before TP all-gather")
    if len(shared_shard_digests) != tp_size:
        raise ValueError("shared_shard_digests length disagrees with TP size")

    gate_r, up_r = up.chunk(2, dim=0)
    gate_shards = _all_gather_tp_tensor_shards(gate_r, tp_group, tp_size)
    up_shards = _all_gather_tp_tensor_shards(up_r, tp_group, tp_size)
    down_shards = _all_gather_tp_tensor_shards(down, tp_group, tp_size)

    is_int8 = up.dtype == torch.int8
    if is_int8:
        up_scale = weights.get("expert_channel_scale")
        down_scale = weights.get("expert_down_channel_scale")
        if not isinstance(up_scale, torch.Tensor) or not isinstance(down_scale, torch.Tensor):
            raise ValueError("INT8 shared expert requires expert_channel_scale and expert_down_channel_scale")
        if tuple(up_scale.shape) != (2 * local_w,) or tuple(down_scale.shape) != (4096,):
            raise ValueError("unexpected INT8 shared expert scale shapes before TP all-gather")
        gate_s_r, up_s_r = up_scale.chunk(2, dim=0)
        gate_s_shards = _all_gather_tp_tensor_shards(gate_s_r, tp_group, tp_size)
        up_s_shards = _all_gather_tp_tensor_shards(up_s_r, tp_group, tp_size)
        down_s_shards = _all_gather_tp_tensor_shards(down_scale, tp_group, tp_size)
        if any(not torch.equal(s, down_scale) for s in down_s_shards):
            raise ValueError("shared_experts.down_proj.weight_scale differs across TP ranks")
    else:
        gate_s_shards = None
        up_s_shards = None
        down_s_shards = None
        down_scale = None

    for r in range(tp_size):
        shard_map: dict[str, Any] = {
            "expert_weight": torch.cat([gate_shards[r], up_shards[r]], dim=0),
            "expert_down_weight": down_shards[r],
        }
        if is_int8:
            assert gate_s_shards is not None and up_s_shards is not None and down_s_shards is not None
            shard_map["expert_channel_scale"] = torch.cat([gate_s_shards[r], up_s_shards[r]], dim=0)
            shard_map["expert_down_channel_scale"] = down_s_shards[r]
        shard_fields = [(name, shard_map[name]) for name in MODEL_FIELDS if name in SHARED_FIELDS and name in shard_map]
        if tensor_sha256(shard_fields).hex() != shared_shard_digests[r]:
            raise ValueError(f"gathered shared-expert shard digest mismatch on tp_rank={r}")

    full_gate = torch.cat(gate_shards, dim=0)
    full_up = torch.cat(up_shards, dim=0)
    full_expert_weight = aligned_copy(torch.cat([full_gate, full_up], dim=0).contiguous())
    full_expert_down_weight = aligned_copy(torch.cat(down_shards, dim=1).contiguous())

    updated = dict(weights)
    updated["expert_weight"] = full_expert_weight
    updated["expert_down_weight"] = full_expert_down_weight
    if is_int8:
        assert gate_s_shards is not None and up_s_shards is not None and down_scale is not None
        full_gate_s = torch.cat(gate_s_shards, dim=0)
        full_up_s = torch.cat(up_s_shards, dim=0)
        updated["expert_channel_scale"] = aligned_copy(torch.cat([full_gate_s, full_up_s], dim=0).contiguous())
        updated["expert_down_channel_scale"] = aligned_copy(down_scale.contiguous())
    return updated


def bootstrap(runner: Any, config_path: str):
    """Install all supported target layers with startup-only cold admission and shared pools."""
    from vllm.distributed.parallel_state import get_ep_group, get_pp_group, get_tp_group

    if _gate is None or not dist.is_initialized():
        raise RuntimeError("install runner hooks and initialize distributed first")
    world, rank = dist.get_world_size(), dist.get_rank()
    members = list(range(world))
    device = torch.device("npu", torch.npu.current_device())
    local_error = None
    try:
        cfg_raw = Path(config_path).read_bytes()
        cfg = json.loads(cfg_raw)
        validate_model_path_config(cfg)
        if cfg.get("reviewed_generated_header") is not True or cfg.get("expert_postprocessed") is not True:
            raise ValueError("explicit ABI review and expert post-load attestation required")
        if cfg.get("weights_and_groups_static_for_process") is not True:
            raise ValueError("repeatable MC2 requires explicitly disabling weight refit and group replacement")
        enforce_eager = getattr(runner.vllm_config.model_config, "enforce_eager", None)
        compilation_cfg = getattr(runner.vllm_config, "compilation_config", None)
        cg_mode_obj = getattr(compilation_cfg, "cudagraph_mode", None)
        cg_mode_name = getattr(cg_mode_obj, "name", "NONE")
        if cg_mode_name not in ("NONE", "PIECEWISE", "FULL", "FULL_DECODE_ONLY", "FULL_AND_PIECEWISE"):
            raise ValueError(f"unsupported cudagraph_mode for experimental Decode layer kernel: {cg_mode_name}")
        if enforce_eager is True and cg_mode_name != "NONE":
            raise ValueError("inconsistent enforce_eager=True and cudagraph_mode configuration")
        use_custom_op = (cg_mode_name != "NONE") or (enforce_eager is False)
        has_piecewise_fn = getattr(cg_mode_obj, "has_piecewise_cudagraphs", None)
        needs_output_buffer = (
            bool(has_piecewise_fn())
            if callable(has_piecewise_fn)
            else cg_mode_name in ("PIECEWISE", "FULL_AND_PIECEWISE")
        )
        use_full_graph = (enforce_eager is False) and cg_mode_name in (
            "FULL",
            "FULL_DECODE_ONLY",
            "FULL_AND_PIECEWISE",
        )
        tp_group_wrapper = get_tp_group()
        tp_ranks_local = dist.get_process_group_ranks(tp_group_wrapper.device_group)
        parallel_cfg = getattr(runner.vllm_config, "parallel_config", None)
        raw_enable_ep = getattr(parallel_cfg, "enable_expert_parallel", True)
        if raw_enable_ep is None:
            enable_expert_parallel = True
        elif type(raw_enable_ep) is not bool:
            raise ValueError("parallel_config.enable_expert_parallel must be a boolean")
        else:
            enable_expert_parallel = raw_enable_ep
        routed_moe_tp = _opt_bool(cfg, "routed_moe_tp", False)
        enable_mla = _opt_bool(cfg, "enable_mla", False)
        enable_mtp = _opt_bool(cfg, "enable_mtp", False)
        skip_unused_diag_outputs = _opt_bool(cfg, "skip_unused_diag_outputs", routed_moe_tp)
        zero_copy_kda_exit = _opt_bool(cfg, "zero_copy_kda_exit", True)
        fuse_dense_kda_layers = _opt_bool(cfg, "fuse_dense_kda_layers", False)
        if fuse_dense_kda_layers and not routed_moe_tp:
            raise ValueError("fuse_dense_kda_layers=True requires routed_moe_tp=True")
        pack_v6_nz_weights = _opt_bool(cfg, "pack_v6_nz_weights", False)
        zero_copy_kda_entry = _opt_bool(cfg, "zero_copy_kda_entry", False)
        compact_mhc_boundary = _opt_bool(cfg, "compact_mhc_boundary", False)
        compact_mhc_exit_static = _opt_bool(cfg, "compact_mhc_exit_static", True)
        skip_singleton_ep_groups = _opt_bool(
            cfg,
            "skip_singleton_ep_groups",
            False,
        )
        stub_unused_diag_outputs = _opt_bool(
            cfg,
            "stub_unused_diag_outputs",
            pack_v6_nz_weights and skip_unused_diag_outputs,
        )
        tp_size_local = len(tp_ranks_local)
        hybrid_ep_to_tp = False
        if routed_moe_tp and enable_expert_parallel:
            if enable_mla or enable_mtp:
                raise ValueError(
                    "routed_moe_tp=True with enable_mla/enable_mtp requires --enable-expert-parallel to be OFF "
                    "(enable_expert_parallel=False); hybrid EP->TP resharding is KDA-only"
                )
            raw_ep_ranks = dist.get_process_group_ranks(get_ep_group().device_group)
            if len(raw_ep_ranks) != tp_size_local or list(raw_ep_ranks) != list(tp_ranks_local) or tp_size_local <= 1:
                raise ValueError(
                    f"hybrid EP->TP routed_moe_tp requires ep_size == tp_size > 1 on matching ranks, "
                    f"got tp_ranks={tp_ranks_local}, ep_ranks={raw_ep_ranks}"
                )
            hybrid_ep_to_tp = True
        if not routed_moe_tp and not enable_expert_parallel and tp_size_local > 1:
            raise ValueError("enable_expert_parallel=False with TP > 1 requires routed_moe_tp=True")
        if routed_moe_tp:
            routed_tp_intermediate_width(tp_size_local)
        ep_ranks_local = [rank] if routed_moe_tp else dist.get_process_group_ranks(get_ep_group().device_group)
        pp_world_local = get_pp_group().world_size
        dp_size, tp_size, dp_rank, tp_rank, tp_partition = validate_dp_tp_ep_topology(
            pp_world=pp_world_local,
            tp_ranks=tp_ranks_local,
            ep_ranks=ep_ranks_local,
            rank=rank,
            world=world,
            routed_moe_tp=routed_moe_tp,
        )
        wrapper_tp_rank = getattr(tp_group_wrapper, "rank_in_group", None)
        if wrapper_tp_rank is not None and (type(wrapper_tp_rank) is not int or wrapper_tp_rank != tp_rank):
            raise ValueError("TP group rank_in_group disagrees with contiguous DP-major TP rank")
        ascend_cfg = getattr(runner, "ascend_config", None)
        if ascend_cfg is None:
            try:
                from vllm_ascend.ascend_config import get_ascend_config

                ascend_cfg = get_ascend_config()
            except Exception:
                ascend_cfg = None
        shared_dp_active = tp_size > 1 and getattr(ascend_cfg, "enable_shared_expert_dp", False) is True
        if shared_dp_active and not hybrid_ep_to_tp:
            raise ValueError(
                "MegaKernel with TP > 1 requires TP-sharded shared experts; enable_shared_expert_dp is unsupported"
            )
        fg_tp_cfg = getattr(ascend_cfg, "finegrained_tp_config", None)
        fg_shared_tp = getattr(fg_tp_cfg, "shared_expert_tensor_parallel_size", None)
        if fg_shared_tp is not None:
            if type(fg_shared_tp) is not int or fg_shared_tp < 0:
                raise ValueError(f"invalid shared_expert_tensor_parallel_size: {fg_shared_tp!r}")
            if fg_shared_tp > 1:
                raise ValueError(
                    f"MegaKernel does not support fine-grained shared_expert_tensor_parallel_size={fg_shared_tp}"
                )
        raw_replicate_shared = _opt_optional_bool(cfg, "replicate_shared_experts")
        if routed_moe_tp:
            if raw_replicate_shared is True:
                raise ValueError("routed_moe_tp=True is incompatible with replicate_shared_experts=True")
            replicate_shared = False
        else:
            replicate_shared = (True if raw_replicate_shared is None else raw_replicate_shared) and tp_size > 1
        expected_protocol = PADDING_PROTOCOL if tp_size == 1 else NATIVE_SHARED_PROTOCOL
        expected_stage = 25 if tp_size == 1 else 28
        shared_tp_sharded = tp_size > 1 and not replicate_shared
        native_shared = tp_size > 1
        repeatable_executor = _opt_bool(cfg, "repeatable_executor", True)
        sync_per_layer_cfg = _opt_optional_bool(cfg, "sync_per_layer")
        consumer_readback = _opt_bool(cfg, "consumer_readback", False)
        defer_state_commit = _opt_bool(cfg, "defer_state_commit", True)
        max_cached_geometries = _opt_pos_int(cfg, "max_cached_geometries", 8)
        direct_live_ssm = _opt_bool(cfg, "direct_live_ssm", False)
        fast_full_graph_replay = _opt_bool(cfg, "fast_full_graph_replay", False)
        skip_steady_state_step_agreement = _opt_bool(cfg, "skip_steady_state_step_agreement", fast_full_graph_replay)
        dp_async_status_check = _opt_bool(cfg, "dp_async_status_check", fast_full_graph_replay)
        dp_compact_status = _opt_bool(cfg, "dp_compact_status", False)
        reuse_output_banks_across_buckets = _opt_bool(cfg, "reuse_output_banks_across_buckets", routed_moe_tp)
        share_kda_state_indices = _opt_bool(cfg, "share_kda_state_indices", direct_live_ssm and routed_moe_tp)
        skip_gdn_conv_output_zero = _opt_bool(cfg, "skip_gdn_conv_output_zero", use_full_graph)
        bypass_single_row_megakernel = _opt_bool(cfg, "bypass_single_row_megakernel", False)
        expert_interleave = _opt_bool(cfg, "expert_interleave", False)
        if routed_moe_tp and expert_interleave:
            raise ValueError("routed_moe_tp=True is incompatible with expert_interleave=True")
        if routed_moe_tp and rank == 0:
            logger.info(
                "MegaKernel routed_moe_tp enabled (TP=%d, W_tp=%d, ep_world=1, hybrid_ep_to_tp=%s, "
                "skip_unused_diag_outputs=%s, zero_copy_kda_exit=%s, compact_mhc_exit_static=%s, "
                "replicate_shared_experts=False).",
                tp_size,
                2048 // tp_size,
                hybrid_ep_to_tp,
                skip_unused_diag_outputs,
                zero_copy_kda_exit,
                compact_mhc_exit_static,
            )
        if expert_interleave and rank == 0:
            logger.info(
                "MegaKernel expert_interleave enabled (EP=%d, logical TopK IDs). "
                "Requires MEGAKERNEL_W31_EXPERT_INTERLEAVE=1 in ops-transformer.",
                world,
            )
        status_check_interval = cfg.get("status_check_interval", 0)
        if type(status_check_interval) is not int or status_check_interval < 0:
            raise ValueError("status_check_interval must be a non-negative integer")
        header_path = Path(cfg["generated_header_path"])
        if not header_path.is_absolute() or not header_path.is_file():
            raise ValueError("generated_header_path must be an existing absolute file")
        header_hash = hashlib.sha256(header_path.read_bytes()).hexdigest()
        manifest_path = cfg.get("manifest_path")
        if manifest_path is not None:
            manifest_raw = Path(manifest_path).read_bytes()
            manifest = json.loads(manifest_raw)
        else:
            if cfg.get("accept_loaded_weight_self_consistency") is not True:
                raise ValueError("supply a reviewed manifest or explicitly accept a loaded-weight observation")
            manifest_raw = b""
            manifest = None
        if routed_moe_tp and enable_mtp:
            raise ValueError(
                "routed_moe_tp currently supports KDA + backbone MLA layers; set enable_mtp=false "
                "(MTP stays on native vLLM-Ascend MoE-TP)"
            )
        mla_require_sync_status = False
        require_reviewed_mla_manifest = False
        allow_dp_mla_above_64 = False
        mla_header_hash: str | None = None
        if enable_mla or enable_mtp:
            if "hccl_buffsize_mb" in cfg and cfg["hccl_buffsize_mb"] is not None:
                raise ValueError(
                    "hccl_buffsize_mb config key is unsupported; set the HCCL_BUFFSIZE environment variable "
                    "uniformly across all ranks"
                )
            mla_require_sync_status = _opt_bool(cfg, "mla_require_sync_status", enable_mla)
            require_reviewed_mla_manifest = _opt_bool(cfg, "require_reviewed_mla_manifest", False)
            allow_dp_mla_above_64 = _opt_bool(cfg, "allow_dp_mla_above_64", False)
            mla_mode_raw = cfg.get("mla_mode", 1)
            if type(mla_mode_raw) is not int or mla_mode_raw != 1:
                raise ValueError(f"mla_mode must be integer 1 (FULL_MLA), got {mla_mode_raw!r}")
            mla_mode_cfg = mla_mode_raw
            raw_mla_header = cfg.get("mla_generated_header_path")
            if raw_mla_header is not None:
                if not isinstance(raw_mla_header, str):
                    raise ValueError("mla_generated_header_path must be a string path")
                mla_header_path = Path(raw_mla_header)
                if not mla_header_path.is_absolute() or not mla_header_path.is_file():
                    raise ValueError("mla_generated_header_path must be an existing absolute file")
                mla_header_hash = hashlib.sha256(mla_header_path.read_bytes()).hexdigest()
        else:
            mla_mode_cfg = 1
        layers = _layer_list(runner.model, include_dense_kda=fuse_dense_kda_layers)
        ids = [layer.layer_idx for layer in layers]
        mla_layers = _mla_layer_list(runner.model) if enable_mla else []
        if enable_mla and not mla_layers:
            raise ValueError("enable_mla=True requires at least one target MLA+MoE+mHC layer")
        mla_ids = [layer.layer_idx for layer in mla_layers]
        mtp_model = getattr(getattr(runner, "drafter", None), "model", None) if enable_mtp else None
        mtp_blocks = _mtp_block_list(mtp_model) if enable_mtp else []
        mtp_ids = [layer.layer_idx for layer in mtp_blocks]
        valid_bench_ids = set(ids) | set(mla_ids)
        bench_cfg = cfg.get("single_layer_benchmark")
        if bench_cfg is not None:
            if not isinstance(bench_cfg, dict):
                raise ValueError("single_layer_benchmark must be an object")
            if use_full_graph or cg_mode_name != "NONE":
                raise ValueError(
                    "single_layer_benchmark requires eager mode (cudagraph_mode NONE / enforce_eager=True)"
                )
            if (
                type(bench_cfg.get("layer")) is not int
                or bench_cfg["layer"] not in valid_bench_ids
                or type(bench_cfg.get("rows")) is not int
                or bench_cfg["rows"] <= 0
                or type(bench_cfg.get("warmup")) is not int
                or bench_cfg["warmup"] < 0
                or type(bench_cfg.get("samples")) is not int
                or bench_cfg["samples"] < 1
                or not isinstance(bench_cfg.get("output"), str)
                or not Path(bench_cfg["output"]).is_absolute()
                or bench_cfg.get("event_stream_join_attested") is not True
            ):
                raise ValueError("invalid single-layer benchmark config or missing event-stream attestation")
    except Exception as exc:
        local_error = exc
    agree_or_abort(local_error, device, dist.group.WORLD, "MC2 bootstrap local setup")
    if local_error is not None:
        raise local_error

    # Isolate MC2 control-plane consensus onto CPU Gloo so host coordination
    # never interleaves with device HCCL / AICPU streams during Decode steps.
    control = dist.new_group(ranks=members, backend="gloo")
    control_device = torch.device("cpu")
    dp_size, tp_size, dp_rank, tp_rank, tp_partition = agree_dp_tp_ep_topology(
        pp_world=pp_world_local,
        tp_ranks=tp_ranks_local,
        ep_ranks=ep_ranks_local,
        rank=rank,
        world=world,
        control_group=control,
        local_tp_rank=wrapper_tp_rank,
        routed_moe_tp=routed_moe_tp,
    )
    tp_groups = [dist.new_group(ranks=g, backend="hccl") for g in tp_partition]
    tp = tp_groups[dp_rank]
    if routed_moe_tp:
        ep_world = 1
        ep_rank = 0
        if skip_singleton_ep_groups and not enable_mla and not enable_mtp:
            # Skip dummy singleton 1-rank HCCL ep_groups while keeping tp_groups intact.
            ep = None
        else:
            # Collectively create distinct 1-rank HCCL ep groups (0 peer HCCL buffer HBM).
            ep_groups = [dist.new_group(ranks=[r], backend="hccl") for r in range(world)]
            ep = ep_groups[rank]
    else:
        ep = dist.new_group(ranks=members, backend="hccl")
        ep_world = world
        ep_rank = rank
    digest_agreement(cfg_raw + b"\0" + manifest_raw, control_device, control, "MC2 bootstrap config and manifest")

    def _norm_sizes(val: Any) -> tuple[int, ...] | None:
        return tuple(val) if isinstance(val, (list, tuple)) else None

    scheduler_cfg = getattr(runner.vllm_config, "scheduler_config", None)
    local_cg_sig = (
        enforce_eager,
        cg_mode_name,
        use_full_graph,
        _norm_sizes(getattr(compilation_cfg, "cudagraph_capture_sizes", None)),
        _norm_sizes(getattr(compilation_cfg, "cudagraph_prefill_capture_sizes", None)),
        _norm_sizes(getattr(compilation_cfg, "cudagraph_decode_capture_sizes", None)),
        getattr(compilation_cfg, "max_cudagraph_capture_size", None),
        getattr(scheduler_cfg, "max_num_seqs", None),
    )
    all_cg_sigs: list[Any] = [None] * world
    dist.all_gather_object(all_cg_sigs, local_cg_sig, group=control)
    if any(sig != local_cg_sig for sig in all_cg_sigs):
        raise RuntimeError("graph mode or cudagraph capture configuration disagrees across ranks")
    all_ids = [None] * world
    dist.all_gather_object(all_ids, ids, group=control)
    if any(x != ids for x in all_ids):
        raise RuntimeError("target layer lists disagree across ranks")
    if enable_mla:
        all_mla_ids = [None] * world
        dist.all_gather_object(all_mla_ids, mla_ids, group=control)
        if any(x != mla_ids for x in all_mla_ids):
            raise RuntimeError("target MLA layer lists disagree across ranks")
    if enable_mtp:
        all_mtp_ids = [None] * world
        dist.all_gather_object(all_mtp_ids, mtp_ids, group=control)
        if any(x != mtp_ids for x in all_mtp_ids):
            raise RuntimeError("target MTP layer lists disagree across ranks")
    pre_resharded_kda: dict[int, Any] | None = None
    if hybrid_ep_to_tp:
        pre_resharded_kda = {}
        reshard_error: Exception | None = None
        try:
            for layer in layers:
                if not getattr(layer, "_mlp_is_moe", False):
                    continue
                pre_resharded_kda[layer.layer_idx] = reshard_kda_ep_to_tp_weights(
                    layer,
                    ep_rank=tp_rank,
                    ep_world=tp_size,
                    tp_rank=tp_rank,
                    tp_size=tp_size,
                    tp_group=tp,
                    allow_nz=cfg.get("allow_nz") is True,
                    control_group=control,
                )
        except Exception as exc:
            reshard_error = exc
        agree_or_abort(reshard_error, control_device, control, "MC2 hybrid EP->TP KDA weight reshard")
        if reshard_error is not None:
            raise reshard_error

    if manifest is None:
        from vllm_ascend.models.glm5next.mega_kernel_manifest import build_loaded_manifest

        manifest = build_loaded_manifest(
            layers,
            control_group=control,
            tp_group=tp,
            ep_group=ep,
            generated_header_path=cfg["generated_header_path"],
            max_rows_per_source=cfg["max_rows_per_source"],
            max_total_rows=cfg["max_total_rows"],
            allow_nz=cfg.get("allow_nz") is True,
            expert_postprocessed=True,
            expert_interleave=expert_interleave,
            routed_moe_tp=routed_moe_tp,
            pre_resharded_by_layer=pre_resharded_kda,
            allow_replicated_shared_slice=shared_dp_active,
            allow_dense_mlp=fuse_dense_kda_layers,
        )
    local_error = None
    try:
        if manifest.get("schema") != "megakernel.model_manifest.v1":
            raise ValueError("unsupported checkpoint manifest schema")
        if _opt_bool(manifest, "routed_moe_tp", False) != routed_moe_tp:
            raise ValueError("manifest routed_moe_tp mode disagrees with runtime configuration")
        if manifest.get("protocol") != expected_protocol:
            if tp_size == 1 and manifest.get("protocol") == NATIVE_SHARED_PROTOCOL:
                raise ValueError(
                    "TP=1 (including single-card world=1 and DPxTP1=EP) requires PADDING_PROTOCOL "
                    "(stage_limit=25); regenerate and re-review legacy stage-28 manifest"
                )
            raise ValueError("unsupported checkpoint manifest protocol")
        if header_hash != manifest["generated_header_sha256"]:
            raise ValueError("generated header differs from reviewed manifest")
        if set(map(str, ids)) != set(manifest["layers"]):
            raise ValueError("manifest must cover exactly every target layer")
        abi = ReviewedAbi(
            manifest["generated_header_sha256"],
            expected_protocol,
            manifest["max_rows_per_source"],
            manifest["max_total_rows"],
            True,
            True,
            50,
        )
        abi.validate()
        manifest_mla_layers: dict[str, Any] | None = None
        mla_win_budget: tuple[int, int] | None = None
        if enable_mla or enable_mtp:
            if "mla_protocol" in manifest and manifest["mla_protocol"] != MLA_PROTOCOL:
                raise ValueError(
                    f"unsupported checkpoint manifest mla_protocol {manifest['mla_protocol']!r}; "
                    f"expected {MLA_PROTOCOL!r}"
                )
            if "mla_generated_header_sha256" in manifest:
                if mla_header_hash is None:
                    raise ValueError(
                        "reviewed manifest declares mla_generated_header_sha256; supply mla_generated_header_path"
                    )
                if mla_header_hash != manifest["mla_generated_header_sha256"]:
                    raise ValueError("MLA generated header differs from reviewed manifest")
            elif mla_header_hash is not None and manifest_path is not None:
                raise ValueError("mla_generated_header_path requires mla_generated_header_sha256 in reviewed manifest")
            if enable_mla:
                raw_mla_layers = manifest.get("mla_layers")
                if raw_mla_layers is not None:
                    if not isinstance(raw_mla_layers, dict) or set(map(str, mla_ids)) != set(raw_mla_layers):
                        raise ValueError("manifest mla_layers must cover exactly every target MLA layer")
                    manifest_mla_layers = raw_mla_layers
                if require_reviewed_mla_manifest:
                    if (
                        mla_header_hash is None
                        or manifest.get("mla_protocol") != MLA_PROTOCOL
                        or manifest.get("mla_generated_header_sha256") != mla_header_hash
                        or manifest_mla_layers is None
                    ):
                        raise ValueError(
                            "require_reviewed_mla_manifest=True requires mla_generated_header_path, "
                            "manifest mla_protocol, mla_generated_header_sha256, and mla_layers"
                        )
            mla_expert_dtype = _infer_mla_expert_dtype(list(mla_layers) + list(mtp_blocks))
            mla_win_budget = validate_mla_hccl_window_budgets(
                tp_size=tp_size,
                ep_world=world,
                dp_size=dp_size,
                max_rows_per_source=abi.max_rows_per_source,
                max_total_rows=abi.max_total_rows,
                expert_dtype=mla_expert_dtype,
                allow_dp_above_64=allow_dp_mla_above_64,
                routed_moe_tp=routed_moe_tp,
            )
        if ep is None:
            inspected = HcclDomainInspector().inspect((tp,), device, rank, world)
            tp_name = inspected[0]
            ep_name = f"routed_tp_unused_ep_r{rank}"
        else:
            tp_name, ep_name = HcclDomainInspector().inspect((tp, ep), device, rank, world)
        op, prepare_fn = load_torch_mc2_extension()
    except Exception as exc:
        local_error = exc
    agree_or_abort(local_error, control_device, control, "MC2 manifest and HCCL domain admission")
    if local_error is not None:
        raise local_error
    if mla_win_budget is not None:
        digest_agreement(
            f"{mla_win_budget[0]}:{mla_win_budget[1]}".encode("ascii"),
            control_device,
            control,
            "MC2 MLA HCCL window budget",
        )
    # Globally verify TP/EP HCCL domain names across all EP ranks on CPU Gloo
    # BEFORE any TP/EP device collectives so a single TP subgroup mismatch can
    # never leave peer DP replicas hanging in subsequent EP collectives.
    all_domain_names: list[Any] = [None] * world
    dist.all_gather_object(all_domain_names, (tp_name, ep_name), group=control)
    ep_names = [pair[1] for pair in all_domain_names]
    dp_tp_names = []
    for d in range(dp_size):
        grp_names = [all_domain_names[r][0] for r in tp_partition[d]]
        if len(set(grp_names)) != 1:
            raise RuntimeError(f"MC2 TP domain name disagrees within DP replica {d}")
        dp_tp_names.append(grp_names[0])
    if routed_moe_tp:
        if len(set(ep_names)) != world:
            raise RuntimeError("MC2 1-rank EP HCCL domain names must be distinct across ranks")
        if len(set(dp_tp_names)) != dp_size or bool(set(ep_names) & set(dp_tp_names)):
            raise RuntimeError("MC2 TP/EP HCCL communicator domains must be distinct across DP replicas")
    else:
        if len(set(ep_names)) != 1:
            raise RuntimeError("MC2 EP HCCL domain name disagrees across ranks")
        if len(set(dp_tp_names)) != dp_size or ep_name in dp_tp_names:
            raise RuntimeError("MC2 TP/EP HCCL communicator domains must be distinct across DP replicas")

    # Each device warmup collective is followed immediately by a full-EP CPU Gloo
    # agree_or_abort barrier before any subsequent device collective runs so a
    # local check failure on one rank can never strand peer ranks in a later
    # device collective. Domain name identity was already proved above on control.
    tp_warmup_error: Exception | None = None
    try:
        ping = torch.ones(16, dtype=torch.float32, device=device)
        dist.all_reduce(ping, group=tp)
        if not bool(torch.all(ping == tp_size).item()):
            raise ValueError("HCCL TP domain warmup mismatch")
    except Exception as exc:
        tp_warmup_error = exc
    agree_or_abort(tp_warmup_error, control_device, control, "MC2 TP HCCL warmup")
    if tp_warmup_error is not None:
        raise tp_warmup_error

    if ep is not None:
        ep_warmup_error: Exception | None = None
        try:
            ping = torch.ones(16, dtype=torch.float32, device=device)
            dist.all_reduce(ping, group=ep)
            if not bool(torch.all(ping == ep_world).item()):
                raise ValueError("HCCL EP domain warmup mismatch")
        except Exception as exc:
            ep_warmup_error = exc
        agree_or_abort(ep_warmup_error, control_device, control, "MC2 EP HCCL warmup")
        if ep_warmup_error is not None:
            raise ep_warmup_error
    torch.npu.synchronize(device)

    use_repeatable = repeatable_executor and prepare_fn is not None
    sync_per_layer = (not use_repeatable) if sync_per_layer_cfg is None else sync_per_layer_cfg

    pool = SharedStepBufferPool(
        device,
        max_cached_geometries=max_cached_geometries,
        control_device=control_device,
        reuse_output_banks_across_buckets=reuse_output_banks_across_buckets,
        stub_unused_diag_outputs=stub_unused_diag_outputs,
    )
    step_contract_scratch = (
        pool.get_step_contract_compact_scratch() if hasattr(pool, "get_step_contract_compact_scratch") else None
    )
    sequence = [0]

    if dp_size == 1:

        def agree_step(accepted, step_digest, rows, local_error=None):
            same, _ = agree_decode_step_contract(
                accepted,
                rows,
                step_digest,
                abi.max_rows_per_source,
                abi.max_total_rows,
                world,
                control_device,
                control,
                scratch=step_contract_scratch,
                local_error=local_error,
                compact_bor=True,
            )
            if same:
                if sequence[0] >= 2**31 - 1:
                    raise RuntimeError("MC2 session step counter exhausted; restart the job")
                sequence[0] += 1
            return same

        _gate.set_max_rows_per_source(abi.max_rows_per_source)
        _gate.set_step_agreement(agree_step)

    else:
        dp_unified_scratch = (
            pool.get_dp_unified_compact_scratch(dp_unified_compact_scratch_numel(dp_size, tp_size))
            if hasattr(pool, "get_dp_unified_compact_scratch")
            else None
        )

        def agree_dp_unified(
            *,
            is_dummy,
            accepted,
            execution_mode,
            rows,
            tokens_per_req,
            padded_tokens,
            need_sync_status=True,
            has_full_plan=False,
            tp_fingerprint_words=None,
            actual_rows=None,
            local_error=None,
        ):
            decision = agree_dp_step_unified(
                is_dummy=is_dummy,
                accepted=accepted,
                execution_mode=execution_mode,
                rows=rows,
                tokens_per_req=tokens_per_req,
                padded_tokens=padded_tokens,
                max_rows_per_source=abi.max_rows_per_source,
                max_total_rows=abi.max_total_rows,
                world=world,
                dp_size=dp_size,
                tp_size=tp_size,
                dp_rank=dp_rank,
                device=control_device,
                ep_group=control,
                need_sync_status=need_sync_status,
                has_full_plan=has_full_plan,
                tp_fingerprint_words=tp_fingerprint_words,
                scratch=dp_unified_scratch,
                local_error=local_error,
                compact_bor=True,
                actual_rows=actual_rows,
            )
            if decision.accepted:
                if sequence[0] >= 2**31 - 1:
                    raise RuntimeError("MC2 session step counter exhausted; restart the job")
                sequence[0] += 1
            return decision

        _gate.set_max_rows_per_source(abi.max_rows_per_source)
        _gate.set_dp_unified_agreement(agree_dp_unified, tp_size=tp_size)
        _gate.set_dp_fallback_hooks(
            None,
            lambda err: agree_or_abort(
                err,
                control_device,
                control,
                "DP post-vote input preparation",
                scratch=pool.get_agree_scratch(),
            ),
        )
        _gate.attach_dp_step_hooks(runner, wrap_run_fullgraph=not use_full_graph)

    sessions, layer_backends = [], []

    def build_kda_session(
        layer,
        ordinal,
        item,
        weights,
        heads,
        model_heads,
        local_range,
        *,
        dense_tp: bool = False,
        in_proj_shifted_faga: bool = False,
    ):
        layer_prop_rounds = admission_control(
            1,
            tp_size,
            True,
            replicated_shared=replicate_shared,
            routed_moe_tp=routed_moe_tp,
            skip_unused_diag_outputs=skip_unused_diag_outputs,
            dense_tp=dense_tp,
            in_proj_shifted_faga=in_proj_shifted_faga,
        )
        sc = Mc2SessionConfig(
            cfg["opapi_path"],
            cfg["generated_header_path"],
            abi,
            heads,
            model_heads,
            local_range,
            control,
            tp,
            ep,
            control_device,
            cfg["tp_algorithm"],
            cfg["ep_algorithm"],
            tuple(item["expert_shard_digests"]),
            head_shard_digests=tuple(item["head_shard_digests"]),
            shared_shard_digests=tuple(item["shared_shard_digests"]),
            model_shared_intermediate=item["model_shared_intermediate"],
            padding_supported=True,
            shared_tp_sharded=shared_tp_sharded,
            native_shared=native_shared,
            consumer_readback=consumer_readback,
            repeatable_executor=repeatable_executor,
            sync_per_layer=sync_per_layer,
            defer_state_commit=defer_state_commit,
            max_cached_geometries=max_cached_geometries,
            tp_group_name=tp_name,
            ep_group_name=ep_name,
            ep_rank=ep_rank,
            propagation_rounds=layer_prop_rounds,
            generated_header_sha256=header_hash,
            compute_device=device,
            routed_moe_tp=routed_moe_tp,
            skip_unused_diag_outputs=skip_unused_diag_outputs,
            dense_tp=dense_tp,
            in_proj_shifted_faga=in_proj_shifted_faga,
            stub_unused_diag_outputs=stub_unused_diag_outputs,
            zero_copy_kda_entry=zero_copy_kda_entry,
            compact_mhc_boundary=compact_mhc_boundary,
            compact_mhc_exit_static=compact_mhc_exit_static,
        )
        epoch = manifest["model_digest"] + ":" + str(layer.layer_idx)
        session = create_torch_session(
            sc,
            lambda epoch=epoch: epoch,
            layer_idx=layer.layer_idx,
            layer_ordinal=ordinal,
            static_weights=weights,
            attrs=item["attrs"],
            buffer_pool=pool,
            op=op,
            prepare_fn=prepare_fn,
        )

        def identity_factory(actual_layer, decode, *, model_digest=manifest["model_digest"]):
            del decode
            digest = _gate.current_step_digest()
            if sequence[0] < 1:
                raise RuntimeError("MC2 logical step has not been agreed across ranks")
            return StepIdentity(actual_layer.layer_idx, sequence[0], model_digest, digest)

        backend = MegaKernelModelBackend(session, weights, item["attrs"], identity_factory)
        backend.validate_static_once(layer)
        return session, backend

    for ordinal, layer in enumerate(layers):
        item = manifest["layers"][str(layer.layer_idx)]
        is_dense_kda = bool(fuse_dense_kda_layers and not getattr(layer, "_mlp_is_moe", False))
        layer._megakernel_dense_tp = is_dense_kda
        local_error = None
        try:
            heads = int(layer.self_attn.local_num_heads)
            model_heads = int(layer.self_attn.num_heads)
            head_rank = int(layer.self_attn.tp_rank)
            if head_rank != tp_rank or heads * tp_size != model_heads:
                raise ValueError("KDA layer TP head shard disagrees with DPxTP=EP topology")
            local_range = (head_rank * heads, (head_rank + 1) * heads)
            weights = map_static_weights(
                layer,
                ep_rank=ep_rank,
                ep_world=ep_world,
                allow_nz=cfg.get("allow_nz") is True,
                expert_postprocessed=True,
                expert_interleave=expert_interleave,
                routed_moe_tp=routed_moe_tp,
                tp_size=tp_size,
                tp_rank=tp_rank,
                pre_resharded_routed=(
                    pre_resharded_kda.get(layer.layer_idx) if pre_resharded_kda is not None else None
                ),
                allow_replicated_shared_slice=shared_dp_active,
                allow_dense_mlp=is_dense_kda,
            )
            weights = _reuse_or_align_weights(
                weights,
                device,
                check_abi_tensor,
                aligned_copy,
                allow_routed_tp_expert=routed_moe_tp,
                dense_tp=is_dense_kda,
            )
            local_shared_width = int(weights["expert_down_weight"].shape[1])
            raw_shared_inter = item.get("model_shared_intermediate")
            if type(raw_shared_inter) is not int:
                raise ValueError("model_shared_intermediate in manifest must be an integer")
            if not shared_dp_active or is_dense_kda:
                validate_shared_expert_tp_layout(
                    layer,
                    tp_rank=head_rank,
                    tp_size=tp_size,
                    local_shared_width=local_shared_width,
                    model_shared_intermediate=raw_shared_inter,
                )
            if replicate_shared and (
                raw_shared_inter <= 0
                or raw_shared_inter > 2048
                or raw_shared_inter % 128 != 0
                or local_shared_width * tp_size != raw_shared_inter
            ):
                raise ValueError(
                    f"replicate_shared_experts requires 128-aligned model_shared_intermediate <= 2048 and uniform "
                    f"TP shards, got local_shared_width={local_shared_width}, tp_size={tp_size}, "
                    f"model_shared_intermediate={raw_shared_inter}"
                )
            _check_attrs(layer, item["attrs"], expected_stage, ep_world)
            rep_hash, fa_ga_digest = _verify_layer_weights_startup(
                weights,
                item,
                heads=heads,
                tp_rank=head_rank,
                ep_rank=ep_rank,
                world=ep_world,
                tp_size=tp_size,
                expert_interleave=expert_interleave,
                routed_moe_tp=routed_moe_tp,
                dense_tp=is_dense_kda,
            )
            layer_shifted_faga = False
            if pack_v6_nz_weights and cfg.get("allow_nz") is True and not replicate_shared:
                weights = pack_kda_v6_nz_weights(
                    weights,
                    heads=heads,
                    allow_nz=True,
                    dense_tp=is_dense_kda,
                )
                weights = _reuse_or_align_weights(
                    weights,
                    device,
                    check_abi_tensor,
                    aligned_copy,
                    allow_routed_tp_expert=routed_moe_tp,
                    allow_2d_nz=True,
                    dense_tp=is_dense_kda,
                )
                layer_shifted_faga = int(weights["projection_weight"].shape[0]) == shifted_in_proj_rows(heads) and int(
                    weights["projection_weight"].shape[0]
                ) != (385 * heads + 256)
            if not replicate_shared:
                session, backend = build_kda_session(
                    layer,
                    ordinal,
                    item,
                    weights,
                    heads,
                    model_heads,
                    local_range,
                    dense_tp=is_dense_kda,
                    in_proj_shifted_faga=layer_shifted_faga,
                )
        except Exception as exc:
            local_error = exc
        if not _all_true(local_error is None, control_device, control):
            raise RuntimeError(f"group-wide MC2 model bootstrap failed; local error: {local_error}")
        all_shared_widths: list[Any] = [None] * world
        dist.all_gather_object(all_shared_widths, local_shared_width, group=control)
        tp0_widths = all_shared_widths[:tp_size]
        if sum(tp0_widths) != raw_shared_inter or any(
            all_shared_widths[d * tp_size : (d + 1) * tp_size] != tp0_widths for d in range(dp_size)
        ):
            raise RuntimeError("startup shared-expert widths disagree across TP/DP replicas or manifest")
        if replicate_shared:
            if any(w != local_shared_width for w in tp0_widths):
                raise RuntimeError("replicate_shared_experts requires uniform local_shared_width across TP ranks")
            rep_error: Exception | None = None
            try:
                weights = _replicate_shared_expert_weights_across_tp(
                    weights,
                    tp_group=tp,
                    tp_size=tp_size,
                    expected_total_width=raw_shared_inter,
                    shared_shard_digests=item["shared_shard_digests"],
                )
                weights = _reuse_or_align_weights(weights, device, check_abi_tensor, aligned_copy)
                validate_expert_bank(
                    weights, rank, world, "sharded", shared_width=raw_shared_inter, expert_interleave=expert_interleave
                )
                session, backend = build_kda_session(layer, ordinal, item, weights, heads, model_heads, local_range)
            except Exception as exc:
                rep_error = exc
            if not _all_true(rep_error is None, control_device, control):
                raise RuntimeError(
                    f"group-wide MC2 replicated shared-expert bootstrap failed; local error: {rep_error}"
                )
        digest_agreement(rep_hash.encode("ascii"), control_device, control, "startup replicated weight contract")
        expected_rep = item.get("observed_replicated_digest")
        if isinstance(expected_rep, str) and rep_hash != expected_rep:
            raise ValueError("replicated weights differ from manifest digest")
        digest_agreement(fa_ga_digest, control_device, control, "startup replicated f_a/g_a projection")
        sessions.append(session)
        layer_backends.append((layer, backend))

    if hybrid_ep_to_tp:
        total_freed_bytes = 0
        for layer, backend in layer_backends:
            if not getattr(layer, "_mlp_is_moe", False):
                continue
            w = backend.static_weights
            total_freed_bytes += free_native_ep_expert_storage(
                layer,
                keep_tensors=(w["batch_expert_weight"], w["batch_expert_down_weight"]),
            )
            install_kda_tp_prefill_moe_fallback(
                layer,
                weights=w,
                tp_group=tp,
                tp_size=tp_size,
                shared_replicated=shared_dp_active,
            )
        gc.collect()
        empty_cache = getattr(getattr(torch, "npu", None), "empty_cache", None)
        if callable(empty_cache):
            empty_cache()
        if rank == 0:
            logger.info(
                "MegaKernel hybrid EP%d->TP%d KDA reshard complete on %d KDA layers "
                "(freed %.1f MiB unused KDA EP storages; native MLA layers untouched; shared_dp=%s).",
                tp_size,
                tp_size,
                len(layer_backends),
                total_freed_bytes / (1024 * 1024),
                shared_dp_active,
            )

    coordinator = StepDecodeCoordinator(
        gate=_gate,
        pool=pool,
        control_device=control_device,
        control_group=control,
        layer_entries=layer_backends,
        defer_state_commit=defer_state_commit,
    )
    preflight_scratch = pool.get_preflight_scratch()

    def coordinate(actual_layer, error):
        del actual_layer
        return coordinate_layer_preflight(
            error, _gate.is_pure_decode(), control_device, control, scratch=preflight_scratch
        )

    def execution_mode():
        return _gate.execution_mode()

    def decode_evidence(actual_layer):
        del actual_layer
        return _gate.is_pure_decode()

    def _record_benchmark_report(report: dict[str, Any]) -> bool:
        report["consumer_timing_policy"] = "device_synchronize_only"
        write_error = None
        if rank == 0:
            try:
                with Path(bench_cfg["output"]).open("x", encoding="utf-8") as f:
                    json.dump(report, f, ensure_ascii=False, indent=2)
                    f.write("\n")
            except Exception as exc:
                write_error = exc
        agree_or_abort(
            write_error,
            control_device,
            control,
            "single-layer benchmark report",
            scratch=pool.get_agree_scratch(),
        )
        if write_error is not None:
            raise write_error
        return True

    adapters = []
    for layer, backend in layer_backends:
        benchmark = None
        if bench_cfg is not None and layer.layer_idx == bench_cfg["layer"]:

            def benchmark(actual_layer, positions, hidden_states, residual, post, comb, decode):
                if decode.rows != bench_cfg["rows"]:
                    return False
                from vllm_ascend.models.glm5next.mega_kernel_layer_bench import measure

                def consumer_ready(mode, outputs):
                    del mode
                    benchmark_consumer_ready(outputs)

                report = measure(
                    actual_layer,
                    positions,
                    hidden_states,
                    residual,
                    post,
                    comb,
                    control_group=control,
                    control_device=control_device,
                    consumer_ready=consumer_ready,
                    events_join_required_work=True,
                    logical_step_agreed=True,
                    expected_rows=bench_cfg["rows"],
                    warmup=bench_cfg["warmup"],
                    samples=bench_cfg["samples"],
                )
                return _record_benchmark_report(report)

        adapters.append(
            (
                layer,
                DecodeLayerAdapter(
                    backend,
                    coordinate,
                    execution_mode,
                    decode_evidence,
                    benchmark,
                    coordinator=coordinator,
                ),
            )
        )

    all_layer_backends = list(layer_backends)
    mla_adapters: list[tuple[Any, Any]] = []
    if enable_mla or enable_mtp:

        def _mla_routed_expert_contract(weights: dict[str, Any]) -> tuple[Any, ...]:
            up = weights["routed_gate_up_weight"]
            down = weights["routed_down_weight"]
            up_scale = weights.get("routed_gate_up_scale")
            down_scale = weights.get("routed_down_scale")
            return (
                str(up.dtype),
                "fractal_nz" if _is_nz(up) else "dense",
                str(down.dtype),
                "fractal_nz" if _is_nz(down) else "dense",
                str(up_scale.dtype) if isinstance(up_scale, torch.Tensor) else None,
                str(down_scale.dtype) if isinstance(down_scale, torch.Tensor) else None,
            )

        local_mla_ext_error = None
        mla_op = None
        mla_prepare_fn = None
        try:
            mla_op, mla_prepare_fn = load_torch_mla_extension()
            if mla_prepare_fn is None:
                raise RuntimeError(
                    "MLA/MTP MegaKernel requires a torch extension with repeatable executor support "
                    "(supports_repeatable_executor() == True)"
                )
            if len(MLA_INT_ATTR_NAMES) != 16:
                raise RuntimeError(f"MLA ABI expected 16 int_attrs, found {len(MLA_INT_ATTR_NAMES)}")
            if (dp_size > 1 or routed_moe_tp) and not mla_extension_supports_tp_world_size():
                detail = (
                    "extension declared or Meta-validated < 16 int_attrs"
                    if mla_extension_capability_declared()
                    else "extension neither declared supports_tp_world_size/max_int_attrs nor passed 16-int Meta probe"
                )
                raise RuntimeError(
                    "MLA/MTP MegaKernel under DP > 1 or routed_moe_tp requires a torch extension with 16-int attr ABI "
                    f"(explicit tp_world_size support): {detail}"
                )
        except Exception as exc:
            local_mla_ext_error = exc
        agree_or_abort(
            local_mla_ext_error,
            control_device,
            control,
            "MLA/MTP repeatable executor extension bootstrap",
            scratch=pool.get_agree_scratch(),
        )
        if local_mla_ext_error is not None:
            raise local_mla_ext_error
        kda_heads_bank = int(layers[0].self_attn.local_num_heads) if layers else 8
        _MLA_REPLICATED_FIELDS = (
            "attn_hc_fn",
            "attn_hc_scale",
            "attn_hc_base",
            "input_norm_weight",
            "qkv_a_weight",
            "qkv_a_scale",
            "q_a_norm_weight",
            "kv_a_norm_weight",
            "idx_wq_b_weight",
            "idx_wq_b_scale",
            "idx_wk_weights_proj",
            "idx_k_norm_weight",
            "idx_k_norm_bias",
            "idx_compress_gate",
            "idx_compress_ape",
            "ffn_hc_fn",
            "ffn_hc_scale",
            "ffn_hc_base",
            "ffn_norm_weight",
            "router_weight",
            "router_bias",
        )
        if enable_mla:
            # Reassign layer_ordinal over sorted (KDA + MLA) backbone layers so alternating
            # ping-pong _OutputBank slots enable zero-copy KDA <-> MLA direct_link!
            combined_backbone = sorted(
                [(layer.layer_idx, layer) for layer in layers] + [(layer.layer_idx, layer) for layer in mla_layers],
                key=lambda item: item[0],
            )
            ordinal_by_idx = {idx: ord_i for ord_i, (idx, _) in enumerate(combined_backbone)}
            for layer, backend in layer_backends:
                backend.session.layer_ordinal = ordinal_by_idx[layer.layer_idx]
            for mla_layer in mla_layers:
                local_mla_error = None
                mla_rep_digest = b""
                mla_tp_digest = ""
                mla_variant_bytes = b""
                mla_shared_width = 0
                mla_expert_contract: tuple[Any, ...] = ()
                try:
                    mla_attn = mla_layer.self_attn
                    mla_model_heads = getattr(mla_attn, "num_heads", None)
                    if type(mla_model_heads) is int and int(mla_attn.num_local_heads) * tp_size != mla_model_heads:
                        raise ValueError("MLA layer TP head shard disagrees with DPxTP=EP topology")
                    mla_attn_tp_rank = getattr(mla_attn, "tp_rank", None)
                    if type(mla_attn_tp_rank) is int and mla_attn_tp_rank != tp_rank:
                        raise ValueError("MLA layer tp_rank disagrees with DPxTP=EP topology")
                    m_weights = map_mla_static_weights(
                        mla_layer,
                        ep_rank=ep_rank,
                        ep_world=ep_world,
                        allow_nz=cfg.get("allow_nz") is True,
                        expert_postprocessed=True,
                        expert_interleave=expert_interleave,
                        validate_variant=False,
                        routed_moe_tp=routed_moe_tp,
                        tp_size=tp_size,
                        tp_rank=tp_rank,
                    )
                    m_weights = _reuse_or_align_weights(
                        m_weights,
                        device,
                        check_abi_tensor,
                        aligned_copy,
                        allow_routed_tp_expert=routed_moe_tp,
                    )
                    mla_variant = validate_mla_dtype_variant(m_weights)
                    mla_variant_bytes = repr(mla_variant).encode("ascii")
                    mla_shared_width = int(m_weights["shared_down_weight"].shape[1])
                    mla_expert_contract = _mla_routed_expert_contract(m_weights)
                    mla_item = (
                        manifest_mla_layers.get(str(mla_layer.layer_idx)) if manifest_mla_layers is not None else None
                    )
                    mla_manifest_shared = None
                    if isinstance(mla_item, dict) and "model_shared_intermediate" in mla_item:
                        raw_mla_shared = mla_item["model_shared_intermediate"]
                        if type(raw_mla_shared) is not int:
                            raise ValueError("MLA manifest model_shared_intermediate must be an integer")
                        mla_manifest_shared = raw_mla_shared
                    validate_shared_expert_tp_layout(
                        mla_layer,
                        tp_rank=tp_rank,
                        tp_size=tp_size,
                        local_shared_width=mla_shared_width,
                        model_shared_intermediate=mla_manifest_shared,
                    )
                    mla_rep_fields = [
                        (name, m_weights[name])
                        for name in _MLA_REPLICATED_FIELDS
                        if isinstance(m_weights.get(name), torch.Tensor)
                    ]
                    mla_rep_digest = tensor_sha256(mla_rep_fields)
                    need_mla_tp_digest = dp_size > 1 or (
                        isinstance(mla_item, dict)
                        and (mla_item.get("tp_shard_digests") is not None or require_reviewed_mla_manifest)
                    )
                    if need_mla_tp_digest:
                        mla_tp_fields = [
                            (name, m_weights[name])
                            for name in MLA_TP_SHARDED_FIELDS
                            if isinstance(m_weights.get(name), torch.Tensor)
                        ]
                        mla_tp_digest = tensor_sha256(mla_tp_fields).hex()
                    if isinstance(mla_item, dict):
                        exp_digests = mla_item.get("expert_shard_digests")
                        if exp_digests is not None:
                            expected_mla_exp_digests = tp_size if routed_moe_tp else world
                            mla_exp_digest_idx = tp_rank if routed_moe_tp else rank
                            if (
                                not isinstance(exp_digests, list)
                                or len(exp_digests) != expected_mla_exp_digests
                                or not all(_is_valid_sha256_hex(d) for d in exp_digests)
                            ):
                                raise ValueError(
                                    "MLA manifest expert_shard_digests must be a list of "
                                    f"{expected_mla_exp_digests} SHA-256 hex strings"
                                )
                            if expert_bank_digest(m_weights) != exp_digests[mla_exp_digest_idx]:
                                raise ValueError(
                                    f"MLA layer {mla_layer.layer_idx} local expert shard disagrees with manifest"
                                )
                        elif require_reviewed_mla_manifest:
                            raise ValueError(
                                f"MLA manifest layer {mla_layer.layer_idx} missing required expert_shard_digests"
                            )
                        tp_digests = mla_item.get("tp_shard_digests")
                        if tp_digests is not None:
                            if (
                                not isinstance(tp_digests, list)
                                or len(tp_digests) != tp_size
                                or not all(_is_valid_sha256_hex(d) for d in tp_digests)
                            ):
                                raise ValueError(
                                    "MLA manifest tp_shard_digests must be a list of TP-size SHA-256 hex strings"
                                )
                            if mla_tp_digest != tp_digests[tp_rank]:
                                raise ValueError(
                                    f"MLA layer {mla_layer.layer_idx} local TP shard disagrees with manifest"
                                )
                        elif require_reviewed_mla_manifest:
                            raise ValueError(
                                f"MLA manifest layer {mla_layer.layer_idx} missing required tp_shard_digests"
                            )
                        if (
                            "observed_replicated_digest" in mla_item
                            and mla_item["observed_replicated_digest"] is not None
                        ):
                            exp_rep_hex = mla_item["observed_replicated_digest"]
                            if not _is_valid_sha256_hex(exp_rep_hex):
                                raise ValueError(
                                    f"MLA manifest layer {mla_layer.layer_idx} observed_replicated_digest "
                                    "must be a lowercase SHA-256 hex string"
                                )
                            if mla_rep_digest.hex() != exp_rep_hex:
                                raise ValueError(
                                    f"MLA layer {mla_layer.layer_idx} replicated weights differ from manifest digest"
                                )
                        elif require_reviewed_mla_manifest:
                            raise ValueError(
                                f"MLA manifest layer {mla_layer.layer_idx} missing required observed_replicated_digest"
                            )
                    elif require_reviewed_mla_manifest:
                        raise ValueError(f"MLA manifest entry missing for layer {mla_layer.layer_idx}")
                    m_cfg = _build_mla_session_config(
                        mla_layer,
                        tp_name=tp_name,
                        ep_name=ep_name,
                        tp_alg=cfg["tp_algorithm"],
                        ep_alg=cfg["ep_algorithm"],
                        ep_rank=ep_rank,
                        ep_world=ep_world,
                        device=device,
                        tp_size=tp_size,
                        mla_mode=mla_mode_cfg,
                        kda_heads_for_bank=kda_heads_bank,
                        routed_moe_tp=routed_moe_tp,
                    )
                    if (
                        abs(m_cfg.idx_k_norm_eps - m_cfg.rms_norm_eps) > 1e-12
                        and not mla_extension_supports_idx_k_norm_eps()
                    ):
                        raise RuntimeError(
                            f"MLA layer {mla_layer.layer_idx} has idx_k_norm_eps={m_cfg.idx_k_norm_eps} != "
                            f"rms_norm_eps={m_cfg.rms_norm_eps}, which requires a 7-float MLA Torch extension"
                        )
                    m_session = create_mla_torch_session(
                        m_cfg,
                        layer_idx=mla_layer.layer_idx,
                        layer_ordinal=ordinal_by_idx[mla_layer.layer_idx],
                        static_weights=m_weights,
                        buffer_pool=pool,
                        op=mla_op,
                        prepare_fn=mla_prepare_fn,
                    )
                    int_attrs = m_session._int_attrs()
                    expected_world_pair = [ep_world, tp_size]
                    if len(int_attrs) != 16 or int_attrs[-2:] != expected_world_pair:
                        raise ValueError(
                            f"MLA layer {mla_layer.layer_idx} 16-int attr ABI mismatch: got {int_attrs[-2:]} "
                            f"expected {expected_world_pair}"
                        )
                    m_backend = MegaKernelMlaBackend(m_session, m_weights)
                    m_backend.validate_static_once(mla_layer)
                except Exception as exc:
                    local_mla_error = exc
                agree_or_abort(
                    local_mla_error,
                    control_device,
                    control,
                    f"MLA bootstrap layer {mla_layer.layer_idx}",
                    scratch=pool.get_agree_scratch(),
                )
                if local_mla_error is not None:
                    raise local_mla_error
                all_mla_contracts: list[Any] = [None] * world
                dist.all_gather_object(all_mla_contracts, (mla_shared_width, mla_expert_contract), group=control)
                all_mla_shared_widths = [item[0] for item in all_mla_contracts]
                all_mla_expert_contracts = [item[1] for item in all_mla_contracts]
                mla_tp0_widths = all_mla_shared_widths[:tp_size]
                if any(
                    all_mla_shared_widths[d * tp_size : (d + 1) * tp_size] != mla_tp0_widths for d in range(dp_size)
                ):
                    raise RuntimeError(
                        f"startup MLA shared-expert widths disagree across TP/DP replicas on layer "
                        f"{mla_layer.layer_idx}"
                    )
                if len(set(all_mla_expert_contracts)) != 1:
                    raise RuntimeError(
                        f"startup MLA routed-expert dtype/layout disagrees across EP ranks on layer "
                        f"{mla_layer.layer_idx}: {all_mla_expert_contracts}"
                    )
                digest_agreement(
                    mla_variant_bytes,
                    control_device,
                    control,
                    f"startup MLA dtype/layout variant layer {mla_layer.layer_idx}",
                )
                if dp_size > 1:
                    all_mla_tp_digests: list[Any] = [None] * world
                    dist.all_gather_object(all_mla_tp_digests, mla_tp_digest, group=control)
                    tp0_digests = all_mla_tp_digests[:tp_size]
                    for d in range(1, dp_size):
                        if all_mla_tp_digests[d * tp_size : (d + 1) * tp_size] != tp0_digests:
                            raise RuntimeError(
                                f"startup MLA TP-shard weights disagree across DP replicas on layer "
                                f"{mla_layer.layer_idx} (dp_rank={d})"
                            )
                digest_agreement(
                    mla_rep_digest,
                    control_device,
                    control,
                    f"startup replicated MLA weight contract layer {mla_layer.layer_idx}",
                )
                sessions.append(m_session)
                all_layer_backends.append((mla_layer, m_backend))
                mla_benchmark = None
                if bench_cfg is not None and mla_layer.layer_idx == bench_cfg["layer"]:

                    def mla_benchmark(actual_layer, positions, hidden_states, residual, post, comb, meta):
                        if (
                            int(hidden_states.shape[0]) != bench_cfg["rows"]
                            or int(meta.get("active_rows", -1)) != bench_cfg["rows"]
                        ):
                            return False
                        from vllm_ascend.models.glm5next.mega_kernel_layer_bench import measure_mla

                        def consumer_ready(mode, outputs):
                            del mode
                            benchmark_consumer_ready(outputs)

                        report = measure_mla(
                            actual_layer,
                            positions,
                            hidden_states,
                            residual,
                            post,
                            comb,
                            control_group=control,
                            control_device=control_device,
                            consumer_ready=consumer_ready,
                            events_join_required_work=True,
                            logical_step_agreed=True,
                            expected_rows=bench_cfg["rows"],
                            warmup=bench_cfg["warmup"],
                            samples=bench_cfg["samples"],
                            mla_meta=meta,
                        )
                        return _record_benchmark_report(report)

                mla_adapters.append(
                    (
                        mla_layer,
                        MlaDecodeLayerAdapter(
                            m_backend,
                            decode_evidence,
                            metadata_provider=default_mla_metadata_provider,
                            benchmark=mla_benchmark,
                            coordinate=coordinate,
                            coordinator=coordinator,
                            control_group=control,
                            control_device=control_device,
                            max_rows_per_source=abi.max_rows_per_source,
                            max_total_rows=abi.max_total_rows,
                        ),
                    )
                )
                ids.append(mla_layer.layer_idx)
            all_layer_backends.sort(key=lambda pair: pair[0].layer_idx)
            ids.sort()
        if enable_mtp:
            for mtp_block in mtp_blocks:
                local_mtp_error = None
                mtp_rep_digest = b""
                mtp_tp_digest = ""
                mtp_variant_bytes = b""
                mtp_shared_width = 0
                mtp_expert_contract: tuple[Any, ...] = ()
                try:
                    mtp_attn = mtp_block.self_attn
                    mtp_model_heads = getattr(mtp_attn, "num_heads", None)
                    if type(mtp_model_heads) is int and int(mtp_attn.num_local_heads) * tp_size != mtp_model_heads:
                        raise ValueError("MTP layer TP head shard disagrees with DPxTP=EP topology")
                    mtp_attn_tp_rank = getattr(mtp_attn, "tp_rank", None)
                    if type(mtp_attn_tp_rank) is int and mtp_attn_tp_rank != tp_rank:
                        raise ValueError("MTP layer tp_rank disagrees with DPxTP=EP topology")
                    mtp_weights = map_mla_static_weights(
                        mtp_block,
                        ep_rank=rank,
                        ep_world=world,
                        allow_nz=cfg.get("allow_nz") is True,
                        expert_postprocessed=True,
                        expert_interleave=expert_interleave,
                        validate_variant=False,
                    )
                    mtp_weights = _reuse_or_align_weights(mtp_weights, device, check_abi_tensor, aligned_copy)
                    mtp_variant = validate_mla_dtype_variant(mtp_weights)
                    mtp_variant_bytes = repr(mtp_variant).encode("ascii")
                    mtp_shared_width = int(mtp_weights["shared_down_weight"].shape[1])
                    mtp_expert_contract = _mla_routed_expert_contract(mtp_weights)
                    validate_shared_expert_tp_layout(
                        mtp_block,
                        tp_rank=tp_rank,
                        tp_size=tp_size,
                        local_shared_width=mtp_shared_width,
                    )
                    mtp_rep_fields = [
                        (name, mtp_weights[name])
                        for name in _MLA_REPLICATED_FIELDS
                        if isinstance(mtp_weights.get(name), torch.Tensor)
                    ]
                    mtp_rep_digest = tensor_sha256(mtp_rep_fields)
                    if dp_size > 1:
                        mtp_tp_fields = [
                            (name, mtp_weights[name])
                            for name in MLA_TP_SHARDED_FIELDS
                            if isinstance(mtp_weights.get(name), torch.Tensor)
                        ]
                        mtp_tp_digest = tensor_sha256(mtp_tp_fields).hex()
                    mtp_cfg = _build_mla_session_config(
                        mtp_block,
                        tp_name=tp_name,
                        ep_name=ep_name,
                        tp_alg=cfg["tp_algorithm"],
                        ep_alg=cfg["ep_algorithm"],
                        ep_rank=rank,
                        ep_world=world,
                        device=device,
                        tp_size=tp_size,
                        mla_mode=mla_mode_cfg,
                        kda_heads_for_bank=kda_heads_bank,
                    )
                    mtp_session = create_mla_torch_session(
                        mtp_cfg,
                        layer_idx=mtp_block.layer_idx,
                        layer_ordinal=0,
                        static_weights=mtp_weights,
                        buffer_pool=pool,
                        op=mla_op,
                        prepare_fn=mla_prepare_fn,
                    )
                    mtp_int_attrs = mtp_session._int_attrs()
                    if len(mtp_int_attrs) != 16 or mtp_int_attrs[-2:] != [world, tp_size]:
                        raise ValueError(
                            f"MTP layer {mtp_block.layer_idx} 16-int attr ABI mismatch: got {mtp_int_attrs[-2:]} "
                            f"expected [{world}, {tp_size}]"
                        )
                    mtp_backend = MegaKernelMlaBackend(mtp_session, mtp_weights)
                    mtp_backend.validate_static_once(mtp_block)
                except Exception as exc:
                    local_mtp_error = exc
                agree_or_abort(
                    local_mtp_error,
                    control_device,
                    control,
                    f"MTP bootstrap layer {mtp_block.layer_idx}",
                    scratch=pool.get_agree_scratch(),
                )
                if local_mtp_error is not None:
                    raise local_mtp_error
                all_mtp_contracts: list[Any] = [None] * world
                dist.all_gather_object(all_mtp_contracts, (mtp_shared_width, mtp_expert_contract), group=control)
                all_mtp_shared_widths = [item[0] for item in all_mtp_contracts]
                all_mtp_expert_contracts = [item[1] for item in all_mtp_contracts]
                mtp_tp0_widths = all_mtp_shared_widths[:tp_size]
                if any(
                    all_mtp_shared_widths[d * tp_size : (d + 1) * tp_size] != mtp_tp0_widths for d in range(dp_size)
                ):
                    raise RuntimeError(
                        f"startup MTP shared-expert widths disagree across TP/DP replicas on layer "
                        f"{mtp_block.layer_idx}"
                    )
                if len(set(all_mtp_expert_contracts)) != 1:
                    raise RuntimeError(
                        f"startup MTP routed-expert dtype/layout disagrees across EP ranks on layer "
                        f"{mtp_block.layer_idx}: {all_mtp_expert_contracts}"
                    )
                digest_agreement(
                    mtp_variant_bytes,
                    control_device,
                    control,
                    f"startup MTP dtype/layout variant layer {mtp_block.layer_idx}",
                )
                if dp_size > 1:
                    all_mtp_tp_digests: list[Any] = [None] * world
                    dist.all_gather_object(all_mtp_tp_digests, mtp_tp_digest, group=control)
                    mtp_tp0_digests = all_mtp_tp_digests[:tp_size]
                    for d in range(1, dp_size):
                        if all_mtp_tp_digests[d * tp_size : (d + 1) * tp_size] != mtp_tp0_digests:
                            raise RuntimeError(
                                f"startup MTP TP-shard weights disagree across DP replicas on layer "
                                f"{mtp_block.layer_idx} (dp_rank={d})"
                            )
                digest_agreement(
                    mtp_rep_digest,
                    control_device,
                    control,
                    f"startup replicated MTP weight contract layer {mtp_block.layer_idx}",
                )
                sessions.append(mtp_session)
                mla_adapters.append(
                    (
                        mtp_block,
                        MlaDecodeLayerAdapter(
                            mtp_backend,
                            decode_evidence,
                            metadata_provider=default_mla_metadata_provider,
                            coordinate=coordinate,
                            control_group=control,
                            control_device=control_device,
                            max_rows_per_source=abi.max_rows_per_source,
                            max_total_rows=abi.max_total_rows,
                        ),
                    )
                )

    controller = None
    if use_full_graph:
        from vllm_ascend.models.glm5next.mega_kernel_graph import MegaKernelGraphController

        controller = MegaKernelGraphController(
            runner=runner,
            gate=_gate,
            coordinator=coordinator,
            pool=pool,
            layer_entries=all_layer_backends,
            abi=abi,
            world=world,
            control_device=control_device,
            control_group=control,
            dp_size=dp_size,
            direct_live_ssm=direct_live_ssm,
            fast_full_graph_replay=fast_full_graph_replay,
            status_check_interval=status_check_interval,
            dp_async_status_check=dp_async_status_check,
            dp_compact_status=dp_compact_status,
            bypass_single_row_megakernel=bypass_single_row_megakernel,
            mla_require_sync_status=mla_require_sync_status,
            zero_copy_kda_exit=zero_copy_kda_exit,
            zero_copy_kda_entry=zero_copy_kda_entry,
            compact_mhc_boundary=compact_mhc_boundary,
            compact_mhc_exit_static=compact_mhc_exit_static,
            share_kda_state_indices=share_kda_state_indices,
        )
        controller.install()
        if skip_gdn_conv_output_zero:
            fused_kda_prefixes = {
                getattr(getattr(layer, "self_attn", None), "prefix", None)
                for layer in layers
                if isinstance(getattr(getattr(layer, "self_attn", None), "prefix", None), str)
            }
            attn_groups = getattr(runner, "attn_groups", None)
            if fused_kda_prefixes and attn_groups:
                for groups in attn_groups:
                    for group in groups:
                        g_names = getattr(group, "layer_names", None)
                        get_builder = getattr(group, "get_metadata_builder", None)
                        if g_names and callable(get_builder) and all(n in fused_kda_prefixes for n in g_names):
                            try:
                                builder = get_builder(0)
                                if hasattr(builder, "_conv_output_buffer"):
                                    builder._megakernel_skip_conv_output_zero = True
                            except Exception:
                                pass
        if dp_size > 1:
            _gate.set_dp_preflight_hook(controller.prepare_dp_unified_preflight)
            logger.info(
                "MegaKernel enabled unified single-collective EP agreement under DP=%d TP=%d EP=%d "
                "(dp_async_status_check=%s, status_check_interval=%d)",
                dp_size,
                tp_size,
                world,
                dp_async_status_check,
                status_check_interval,
            )
        elif skip_steady_state_step_agreement:
            _gate.set_steady_state_predicate(controller.is_verified_fast_replay)
            _gate.set_skip_non_decode_predicate(controller.can_skip_non_decode_step_agreement)

    for layer, adapter in adapters:
        adapter.install(
            layer,
            use_custom_op=use_custom_op,
            needs_output_buffer=needs_output_buffer,
            graph_controller=controller,
        )
    for layer, adapter in mla_adapters:
        adapter.install(
            layer,
            use_custom_op=use_custom_op,
            needs_output_buffer=needs_output_buffer,
            graph_controller=controller,
        )
    runner._megakernel_graph_controller = controller
    runner._megakernel_sessions = sessions
    torch.npu.synchronize(device)
    return ids
