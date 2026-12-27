# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Unit tests for v6 Ultimate WT-4 (vllm-ascend adapter, packers, Dense KDA, zero-copy, Scope B).

Covers:
1. T1-9: BF16 Hi+Lo [48, 16384] hcFn/ffnFn lossless packing (max_abs < 1e-6 vs FP32) and ND fallback.
2. T1-5 + T1-11 + T1-4: Shifted in_proj col 1552 (TP16 h=4) / col 3088 (TP8 h=8) layout packing,
   FRACTAL_NZ packing of router/shared/in_proj/f_b/g_b/hc_fn, and clean allow_nz=False ND fallback.
3. T2-2: Dense KDA Layers 0..2 (Glm5NextMLP, w_dense_tp=768 TP16 / 1536 TP8) DENSE_TP_TAG (1<<26)
   weight mapping, admission control, session validation, and static backend validation.
4. T2-3: Zero-copy MLA <-> KDA static graph pointer binding (x, post_h_out, compact post/comb) and
   compact exit bank binding during FULL_DECODE_ONLY capture with eager fallback preserved.
5. T2-4: GDN _conv_output_buffer.zero_() skip, shared state_indices_i32 across GDN groups,
   reuse_output_banks_across_buckets + 1-tile stubbing of 17 unwritten diag outputs, and
   skip_singleton_ep_groups keeping tp_group intact.
6. T2-5: Exact Top-128 nucleus (top_p) short-circuit sampler equivalence vs PyTorch reference across
   short-circuit, fallback, mixed, and top_k+top_p batches + sparse categorical_sample hook + env toggle.
7. T2-6 + T2-1: Untied AscendParallelLMHead maybe_trans_nz (skipping tied embeddings), static
   cu_num_logits/expanded_local_pos buffers, empty-slice is_padding guard, and fair v6_tp_fair harness.
"""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
import types
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
from _glm5next_mega_kernel_helpers import load_megakernel_modules  # noqa: E402

_MODS = load_megakernel_modules()
_ABI = _MODS["mega_kernel_abi"]
_COLLECTIVES = _MODS["mega_kernel_collectives"]
_WEIGHTS = _MODS["mega_kernel_weights"]
_MANIFEST = _MODS["mega_kernel_manifest"]
_SESSION = _MODS["mega_kernel_torch_session"]
_ADAPTER = _MODS["mega_kernel_adapter"]
_GRAPH = _MODS["mega_kernel_graph"]
_BOOTSTRAP = _MODS["mega_kernel_bootstrap"]

_REPO_ROOT = Path(__file__).resolve().parents[3]


def _make_w8a8_linear(
    out_size: int,
    in_size: int,
    *,
    tp_size: int = 16,
    tp_rank: int = 0,
    scale_dtype: torch.dtype = torch.float32,
):
    scheme_type = type(
        "AscendW8A8DynamicLinearMethod",
        (),
        {
            "__module__": "vllm_ascend.quantization.methods.w8a8.w8a8_dynamic",
            "act_quant_type": torch.int8,
        },
    )
    linear = SimpleNamespace(
        weight=torch.randint(-64, 64, (in_size, out_size), dtype=torch.int8),
        bias=None,
        quant_method=SimpleNamespace(quant_method=scheme_type()),
        weight_scale=torch.full((out_size,), 0.03125, dtype=scale_dtype),
        tp_size=tp_size,
        tp_rank=tp_rank,
    )
    return linear


def _make_bf16_linear(out_size: int, in_size: int):
    return SimpleNamespace(
        weight=torch.randn((out_size, in_size), dtype=torch.bfloat16) * 0.02,
        bias=None,
        quant_method=None,
    )


def _make_dense_kda_layer(*, layer_idx: int = 0, tp_size: int = 16, tp_rank: int = 0, swiglu_limit: float = 10.0):
    heads = 64 // tp_size
    w_dense_tp = 12288 // tp_size  # 768 for TP16, 1536 for TP8
    gate_up = _make_w8a8_linear(2 * w_dense_tp, 4096, tp_size=tp_size, tp_rank=tp_rank)
    gate_up.output_sizes = [w_dense_tp * tp_size, w_dense_tp * tp_size]
    down = _make_w8a8_linear(4096, w_dense_tp, tp_size=tp_size, tp_rank=tp_rank)
    down.input_size_per_partition = w_dense_tp
    down.input_size = w_dense_tp * tp_size
    dense_mlp = SimpleNamespace(
        gate_up_proj=gate_up,
        down_proj=down,
        intermediate_size=w_dense_tp * tp_size,
        swiglu_limit=swiglu_limit,
    )
    attn = SimpleNamespace(
        head_dim=128,
        conv_size=4,
        local_num_heads=heads,
        num_heads=64,
        tp_rank=tp_rank,
        kda_lower_bound=1e-5,
        in_proj_qkvbfg_a=_make_bf16_linear(385 * heads + 256, 4096),
        g_b_proj=_make_bf16_linear(heads * 128, 128),
        o_proj=_make_bf16_linear(4096, heads * 128),
        f_b_proj=_make_bf16_linear(heads * 128, 128),
        _merged_conv_weight=torch.zeros((4, heads * 384), dtype=torch.bfloat16),
        A_log=torch.zeros((heads,), dtype=torch.float32),
        dt_bias=torch.zeros((heads, 128), dtype=torch.float32),
        o_norm=SimpleNamespace(weight=torch.ones((128,), dtype=torch.bfloat16), eps=1e-6),
        pcp_size=1,
        use_pcp_head_sharding=False,
        projection_tp=None,
        prefix=f"model.layers.{layer_idx}.self_attn",
    )
    return SimpleNamespace(
        layer_idx=layer_idx,
        num_hidden_layers=45,
        layer_kind="kda",
        _mlp_is_moe=False,
        mhc=True,
        is_mtp_layer=False,
        hidden_size=4096,
        mhc_num_residual_streams=4,
        is_sequence_parallel=False,
        n=4,
        mhc_sinkhorn_iterations=20,
        hc_eps=1e-6,
        rms_norm_eps=1e-6,
        mhc_post_mult_value=2.0,
        hc_attn_fn=torch.randn((24, 16384), dtype=torch.float32) * 0.02,
        hc_attn_scale=torch.ones((3,), dtype=torch.float32),
        hc_attn_base=torch.zeros((24,), dtype=torch.float32),
        hc_ffn_fn=torch.randn((24, 16384), dtype=torch.float32) * 0.02,
        hc_ffn_scale=torch.ones((3,), dtype=torch.float32),
        hc_ffn_base=torch.zeros((24,), dtype=torch.float32),
        input_layernorm=SimpleNamespace(weight=torch.ones((4096,), dtype=torch.bfloat16), variance_epsilon=1e-6),
        post_attention_layernorm=SimpleNamespace(
            weight=torch.ones((4096,), dtype=torch.bfloat16), variance_epsilon=1e-6
        ),
        self_attn=attn,
        mlp=dense_mlp,
    )


def _load_topp_and_categorical():
    """Load categorical_sample and apply_top_k_top_p standalone on CPU with minimal stubs."""
    cat_path = _REPO_ROOT / "vllm_ascend/ops/triton/sample/categorical_sample.py"
    topp_path = _REPO_ROOT / "vllm_ascend/worker/v2/sample/apply_top_k_top_p.py"

    def _ref_apply_top_k_top_p_pytorch(logits: torch.Tensor, k: torch.Tensor | None, p: torch.Tensor | None):
        out = logits.clone()
        if k is not None:
            k_t = k if isinstance(k, torch.Tensor) else torch.full((out.shape[0],), k, device=out.device)
            k_t = k_t.to(device=out.device, dtype=torch.int64)
            if k_t.ndim == 0:
                k_t = k_t.expand(out.shape[0])
            for r in range(out.shape[0]):
                kr = int(k_t[r].item())
                if 0 < kr < out.shape[1]:
                    topv, topi = torch.topk(out[r], kr, largest=True, sorted=True)
                    row = torch.full_like(out[r], float("-inf"))
                    row.scatter_(0, topi, topv)
                    out[r] = row
        if p is not None:
            p_t = p if isinstance(p, torch.Tensor) else torch.full((out.shape[0],), p, device=out.device)
            p_t = p_t.to(device=out.device, dtype=torch.float32)
            if p_t.ndim == 0:
                p_t = p_t.expand(out.shape[0])
            logits_sort, logits_idx = out.sort(dim=-1, descending=False)
            probs_sort = torch.softmax(logits_sort.float(), dim=-1)
            probs_sum = torch.cumsum(probs_sort, dim=-1)
            top_p_mask = probs_sum <= (1.0 - p_t.unsqueeze(1))
            top_p_mask[:, -1] = False
            logits_sort = logits_sort.masked_fill(top_p_mask, float("-inf"))
            out = torch.empty_like(logits_sort).scatter_(dim=-1, index=logits_idx, src=logits_sort)
        return out

    fake_triton = types.SimpleNamespace(
        jit=lambda *a, **k: lambda fn: fn,
        cdiv=lambda a, b: (a + b - 1) // b,
        next_power_of_2=lambda n: 1 << (n - 1).bit_length(),
    )
    fake_tl = types.SimpleNamespace(constexpr=object)
    vllm_triton_mod = types.ModuleType("vllm.triton_utils")
    vllm_triton_mod.tl = fake_tl  # type: ignore[attr-defined]
    vllm_triton_mod.triton = fake_triton  # type: ignore[attr-defined]

    triton_utils_mod = types.ModuleType("vllm_ascend.ops.triton.triton_utils")
    triton_utils_mod.get_vectorcore_num = lambda: 40  # type: ignore[attr-defined]
    triton_utils_mod.init_device_properties_triton = lambda: None  # type: ignore[attr-defined]

    hw_mod = types.ModuleType("vllm_ascend.device.hardware_profile")
    hw_mod.HardwareCapability = SimpleNamespace(NPU_TOP_K_TOP_P="npu_top_k_top_p")  # type: ignore[attr-defined]
    hw_mod.get_current_hardware_profile = lambda: SimpleNamespace(supports=lambda cap: True)  # type: ignore[attr-defined]

    ref_mod = types.ModuleType("vllm.v1.sample.ops.topk_topp_sampler")
    ref_mod.apply_top_k_top_p_pytorch = _ref_apply_top_k_top_p_pytorch  # type: ignore[attr-defined]

    torch_npu_stub = types.ModuleType("torch_npu")
    torch_npu_stub.npu_top_k_top_p = lambda logits, k=None, p=None: _ref_apply_top_k_top_p_pytorch(logits, k, p)  # type: ignore[attr-defined]

    stubs = {
        "vllm.triton_utils": vllm_triton_mod,
        "vllm_ascend.ops.triton.triton_utils": triton_utils_mod,
        "vllm_ascend.device.hardware_profile": hw_mod,
        "vllm.v1.sample.ops.topk_topp_sampler": ref_mod,
        "torch_npu": torch_npu_stub,
    }
    with patch.dict(sys.modules, stubs):
        cat_spec = importlib.util.spec_from_file_location("_test_v6_categorical_sample", cat_path)
        assert cat_spec is not None and cat_spec.loader is not None
        cat_mod = importlib.util.module_from_spec(cat_spec)
        sys.modules["vllm_ascend.ops.triton.sample.categorical_sample"] = cat_mod
        cat_spec.loader.exec_module(cat_mod)

        topp_spec = importlib.util.spec_from_file_location("_test_v6_apply_top_k_top_p", topp_path)
        assert topp_spec is not None and topp_spec.loader is not None
        topp_mod = importlib.util.module_from_spec(topp_spec)
        topp_spec.loader.exec_module(topp_mod)
    return cat_mod, topp_mod, _ref_apply_top_k_top_p_pytorch


# ---------------------------------------------------------------------------
# 1. T1-9: BF16 Hi+Lo [48, 16384] numerical fidelity & layout
# ---------------------------------------------------------------------------


def test_t1_9_bf16_hilo_hc_fn_fidelity_and_layout():
    torch.manual_seed(42)
    w = torch.randn((24, 16384), dtype=torch.float32) * 0.05
    packed = _WEIGHTS.pack_hc_fn_bf16_hilo(w)
    assert packed.dtype == torch.bfloat16
    assert tuple(packed.shape) == (48, 16384)

    # Verify exact 3x16 fractal row order:
    # [0:8]=hi[0:8], [8:16]=lo[0:8], [16:32]=hi[8:24], [32:48]=lo[8:24]
    hi = w.to(torch.bfloat16)
    lo = (w - hi.to(torch.float32)).to(torch.bfloat16)
    assert torch.equal(packed[0:8], hi[0:8])
    assert torch.equal(packed[8:16], lo[0:8])
    assert torch.equal(packed[16:32], hi[8:24])
    assert torch.equal(packed[32:48], lo[8:24])

    recon = _WEIGHTS.unpack_hc_fn_bf16_hilo(packed)
    max_abs = float((recon - w).abs().max().item())
    assert max_abs < 1e-6, f"BF16 Hi+Lo reconstruction error too large: {max_abs}"

    # Verify matrix-vector product matches FP32 tightly (well below HF32 tolerance)
    x = torch.randn((8, 16384), dtype=torch.bfloat16)
    ref = x.float() @ w.T
    out_hilo = x.float() @ recon.T
    assert float((out_hilo - ref).abs().max().item()) < 1e-4


# ---------------------------------------------------------------------------
# 2. T1-5 + T1-11 + T1-4: Shifted in_proj col 1552/3088 & NZ weight packer
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "heads,orig_rows,aligned_rows,pad_start,fa_start,ga_start",
    [
        (4, 1796, 1808, 1540, 1552, 1680),  # TP16 h=4
        (8, 3336, 3344, 3080, 3088, 3216),  # TP8  h=8
        (16, 6416, 6416, 6160, 6160, 6288),  # TP4  h=16 (already 16-aligned)
    ],
)
def test_t1_5_t1_11_in_proj_shifted_layout(heads, orig_rows, aligned_rows, pad_start, fa_start, ga_start):
    assert _ABI.shifted_in_proj_rows(heads) == aligned_rows
    w = torch.arange(orig_rows, dtype=torch.bfloat16).unsqueeze(1).expand(orig_rows, 4096).contiguous()
    s = torch.arange(orig_rows, dtype=torch.bfloat16) + 1.0
    packed_w, packed_s = _WEIGHTS.pack_in_proj_shifted_rows(w, heads, s)
    assert tuple(packed_w.shape) == (aligned_rows, 4096)
    assert packed_s is not None and tuple(packed_s.shape) == (aligned_rows,)
    # QKV + beta untouched at [0 : pad_start)
    assert torch.equal(packed_w[:pad_start], w[:pad_start])
    assert torch.equal(packed_s[:pad_start], s[:pad_start])
    # Zero-pad rows placed right after beta at [pad_start : fa_start)
    if fa_start > pad_start:
        assert torch.all(packed_w[pad_start:fa_start] == 0)
        assert torch.all(packed_s[pad_start:fa_start] == 0)
    # f_a and g_a aligned to exact 16-col Cube fractals
    assert fa_start % 16 == 0 and ga_start % 16 == 0
    assert torch.equal(packed_w[fa_start : fa_start + 128], w[pad_start : pad_start + 128])
    assert torch.equal(packed_w[ga_start : ga_start + 128], w[pad_start + 128 : orig_rows])
    assert torch.equal(packed_s[fa_start : fa_start + 128], s[pad_start : pad_start + 128])
    assert torch.equal(packed_s[ga_start : ga_start + 128], s[pad_start + 128 : orig_rows])


def test_t1_4_t1_5_t1_9_v6_nz_packer_and_nd_fallback():
    heads = 4
    raw = {
        "hc_fn": torch.randn((24, 16384), dtype=torch.float32) * 0.02,
        "ffn_hc_fn": torch.randn((24, 16384), dtype=torch.float32) * 0.02,
        "projection_weight": torch.randn((1796, 4096), dtype=torch.bfloat16),
        "in_projection_scale": None,
        "f_b_weight": torch.randn((512, 128), dtype=torch.bfloat16),
        "g_b_weight": torch.randn((512, 128), dtype=torch.bfloat16),
        "o_weight": torch.randn((4096, 512), dtype=torch.bfloat16),
        "router_weight": torch.randn((288, 4096), dtype=torch.bfloat16),
        "expert_weight": torch.randint(-32, 32, (256, 4096), dtype=torch.int8),
        "expert_down_weight": torch.randint(-32, 32, (4096, 128), dtype=torch.int8),
    }

    # allow_nz=False preserves exact ND shapes and dtypes
    nd_out = _WEIGHTS.pack_kda_v6_nz_weights(raw, heads=heads, allow_nz=False)
    assert nd_out["hc_fn"].dtype == torch.float32 and tuple(nd_out["hc_fn"].shape) == (24, 16384)
    assert tuple(nd_out["projection_weight"].shape) == (1796, 4096)

    # allow_nz=True packs BF16 Hi+Lo hc_fn/ffn_hc_fn + shifted col-1552 in_proj + calls NZ cast
    cast_shapes: list[tuple[tuple[int, ...], torch.dtype]] = []

    def _fake_cast(t: torch.Tensor) -> torch.Tensor:
        cast_shapes.append((tuple(t.shape), t.dtype))
        return t

    with patch.object(_WEIGHTS, "_cast_to_fractal_nz", side_effect=_fake_cast):
        nz_out = _WEIGHTS.pack_kda_v6_nz_weights(raw, heads=heads, allow_nz=True)

    assert nz_out["hc_fn"].dtype == torch.bfloat16 and tuple(nz_out["hc_fn"].shape) == (48, 16384)
    assert nz_out["ffn_hc_fn"].dtype == torch.bfloat16 and tuple(nz_out["ffn_hc_fn"].shape) == (48, 16384)
    assert tuple(nz_out["projection_weight"].shape) == (1808, 4096)
    # All 8 v6 NZ tensors cast: hc_fn, ffn_hc_fn, projection_weight, f_b, g_b, router, shared_up, shared_down
    assert len(cast_shapes) == 8
    assert ((48, 16384), torch.bfloat16) in cast_shapes
    assert ((1808, 4096), torch.bfloat16) in cast_shapes
    assert ((288, 4096), torch.bfloat16) in cast_shapes
    assert ((256, 4096), torch.int8) in cast_shapes
    assert ((4096, 128), torch.int8) in cast_shapes

    # validate_projection_shapes accepts both unshifted and shifted shapes
    assert _ABI.validate_projection_shapes(raw, heads=4) == ("bf16", "bf16", "bf16", "bf16")
    assert _ABI.validate_projection_shapes(nz_out, heads=4) == ("bf16", "bf16", "bf16", "bf16")


# ---------------------------------------------------------------------------
# 3. T2-2: Layers 0..2 Dense KDA DENSE_TP_TAG config, weight mapping & binding
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("tp_size,w_dense_tp", [(16, 768), (8, 1536)])
def test_t2_2_dense_kda_layers_mapping_and_admission_control(
    tp_size: int, w_dense_tp: int, tmp_path: Path, monkeypatch
):
    layer = _make_dense_kda_layer(layer_idx=0, tp_size=tp_size, tp_rank=0)

    # Without allow_dense_mlp=True, dense MLP layer is rejected (backward compatibility)
    with pytest.raises(_WEIGHTS.WeightContractError):
        _WEIGHTS.map_static_weights(
            layer,
            ep_rank=0,
            ep_world=1,
            allow_nz=False,
            expert_postprocessed=True,
            routed_moe_tp=True,
            tp_size=tp_size,
            tp_rank=0,
            allow_dense_mlp=False,
        )

    weights = _WEIGHTS.map_static_weights(
        layer,
        ep_rank=0,
        ep_world=1,
        allow_nz=False,
        expert_postprocessed=True,
        routed_moe_tp=True,
        tp_size=tp_size,
        tp_rank=0,
        allow_dense_mlp=True,
    )
    assert tuple(weights["expert_weight"].shape) == (2 * w_dense_tp, 4096)
    assert tuple(weights["expert_down_weight"].shape) == (4096, w_dense_tp)
    assert weights["expert_weight"].dtype == torch.int8
    assert weights["expert_down_weight"].dtype == torch.int8
    assert tuple(weights["router_weight"].shape) == (16, 16)
    assert tuple(weights["batch_expert_weight"].shape) == (1, 16, 32)

    # validate_expert_bank accepts dense_tp=True with w_dense_tp = 768 / 1536
    _ABI.validate_expert_bank(
        weights,
        0,
        1,
        "sharded",
        shared_width=w_dense_tp,
        routed_moe_tp=True,
        tp_size=tp_size,
        dense_tp=True,
    )

    # DENSE_TP_TAG (1 << 26) encoded in propagation_rounds alongside ROUTED_TP_TAG & SKIP_UNUSED_DIAG_TAG
    ctrl = _COLLECTIVES.admission_control(
        1,
        tp_size,
        True,
        routed_moe_tp=True,
        skip_unused_diag_outputs=True,
        dense_tp=True,
        in_proj_shifted_faga=True,
    )
    assert (ctrl & _COLLECTIVES.DENSE_TP_TAG) == (1 << 26)
    assert (ctrl & _COLLECTIVES.ROUTED_TP_TAG) == (1 << 28)
    assert (ctrl & _COLLECTIVES.SKIP_UNUSED_DIAG_TAG) == (1 << 27)
    assert (ctrl & _COLLECTIVES.IN_PROJ_SHIFTED_FAGA_TAG) == (1 << 23)

    # Session protocol validation accepts dense_tp + DENSE_TP_TAG
    header = tmp_path / "aclnn_header.h"
    header.write_text("// stub\n", encoding="utf-8")
    import hashlib

    header_sha = hashlib.sha256(header.read_bytes()).hexdigest()
    abi = _ABI.ReviewedAbi(header_sha, _ABI.NATIVE_SHARED_PROTOCOL, 64, 1024, True, True, 50)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group: tp_size)
    cfg = _SESSION.Mc2SessionConfig(
        opapi_path="/tmp/fake.so",
        generated_header_path=str(header),
        reviewed_abi=abi,
        heads_per_shard=64 // tp_size,
        model_num_heads=64,
        local_head_range=(0, 64 // tp_size),
        control_group="ctrl",
        tp_group="tp",
        ep_group=None,
        control_device="cpu",
        tp_algorithm="AllReduce=level0:fullmesh",
        ep_algorithm="AlltoAll=level0:fullmesh",
        expert_shard_digests=("a" * 64,) * tp_size,
        padding_supported=True,
        shared_tp_sharded=True,
        native_shared=True,
        tp_group_name="tp_dom",
        ep_group_name="routed_tp_unused_ep_r0",
        ep_rank=0,
        propagation_rounds=ctrl,
        generated_header_sha256=header_sha,
        compute_device="cpu",
        routed_moe_tp=True,
        skip_unused_diag_outputs=True,
        dense_tp=True,
        in_proj_shifted_faga=True,
    )
    proto, stage = _SESSION.MegaKernelTorchSession._resolve_protocol(cfg)
    assert proto == _ABI.NATIVE_SHARED_PROTOCOL and stage == 28

    # MegaKernelModelBackend validates dense KDA layer cleanly
    fake_session = SimpleNamespace(
        forward=lambda *a, **k: None,
        dense_tp=True,
        bridge=SimpleNamespace(stage_limit=28),
    )
    backend = _ADAPTER.MegaKernelModelBackend(fake_session, weights, {"stage_limit": 28}, lambda *a: None)
    backend.validate_static(layer)

    bad_layer = _make_dense_kda_layer(layer_idx=1, tp_size=tp_size, tp_rank=0, swiglu_limit=7.0)
    with pytest.raises(_ADAPTER.UnsupportedDecode, match="limit 10"):
        backend.validate_static(bad_layer)


# ---------------------------------------------------------------------------
# 4. T2-3: Zero-copy MLA <-> KDA static graph pointer binding & compact exit
# ---------------------------------------------------------------------------


def test_t2_3_zero_copy_graph_entry_and_compact_exit(tmp_path: Path, monkeypatch):
    import hashlib

    header = tmp_path / "aclnn_header.h"
    header.write_text("// stub\n", encoding="utf-8")
    header_sha = hashlib.sha256(header.read_bytes()).hexdigest()
    abi = _ABI.ReviewedAbi(header_sha, _ABI.NATIVE_SHARED_PROTOCOL, 64, 1024, True, True, 50)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group: 16)
    ctrl = _COLLECTIVES.admission_control(1, 16, True, routed_moe_tp=True, skip_unused_diag_outputs=True)

    recorded_calls: list[tuple[list[object], list[torch.Tensor]]] = []

    def _fake_op(inputs, outputs, int_attrs, float_attrs, *groups):
        recorded_calls.append((list(inputs), list(outputs)))
        # Kernel writes directly into compact outputs[17] (rows, 4) and outputs[18] (rows, 16)
        outputs[37].fill_(3.0)
        outputs[15].fill_(2.0)
        outputs[17].fill_(0.5)
        outputs[18].fill_(0.25)
        return outputs

    cfg = _SESSION.Mc2SessionConfig(
        opapi_path="/tmp/fake.so",
        generated_header_path=str(header),
        reviewed_abi=abi,
        heads_per_shard=4,
        model_num_heads=64,
        local_head_range=(0, 4),
        control_group="ctrl",
        tp_group="tp",
        ep_group=None,
        control_device="cpu",
        tp_algorithm="AllReduce=level0:fullmesh",
        ep_algorithm="AlltoAll=level0:fullmesh",
        expert_shard_digests=("a" * 64,) * 16,
        padding_supported=True,
        shared_tp_sharded=True,
        native_shared=True,
        repeatable_executor=False,
        tp_group_name="tp_dom",
        ep_group_name="routed_tp_unused_ep_r0",
        ep_rank=0,
        propagation_rounds=ctrl,
        generated_header_sha256=header_sha,
        compute_device="cpu",
        routed_moe_tp=True,
        skip_unused_diag_outputs=True,
        zero_copy_kda_entry=True,
        compact_mhc_boundary=True,
    )
    attrs = {name: (1 if name in _ABI.INT_ATTR_NAMES else 1e-6) for name in _ABI.ATTR_NAMES}
    attrs["stage_limit"] = 28
    static_weights = {name: None for name in _ABI.MODEL_FIELDS}
    pool = _SESSION.SharedStepBufferPool(
        "cpu",
        reuse_output_banks_across_buckets=True,
        stub_unused_diag_outputs=True,
    )
    session = _SESSION.MegaKernelTorchSession(
        cfg,
        lambda: "epoch0",
        op=_fake_op,
        layer_idx=4,
        layer_ordinal=1,
        static_weights=static_weights,
        attrs=attrs,
        buffer_pool=pool,
    )

    rows = 8
    fake_stream = SimpleNamespace(npu_stream=101, synchronize=lambda: None)
    binding = session.ensure_geometry(rows, fake_stream)
    # Mark shared_inputs with sentinel values to prove ZERO staging copies occurred!
    binding.bucket.shared_inputs["x"].fill_(-7.0)
    binding.bucket.shared_inputs["post_h_out"].fill_(-7.0)
    binding.bucket.shared_inputs["post_h_post"].fill_(-7.0)
    binding.bucket.shared_inputs["post_h_res"].fill_(-7.0)

    mla_hidden = _ABI.aligned_empty((rows, 4096), torch.bfloat16, "cpu").fill_(1.5)
    mla_res = _ABI.aligned_empty((rows, 4, 4096), torch.bfloat16, "cpu").fill_(2.5)
    mla_post = _ABI.aligned_empty((rows, 4, 1), torch.float32, "cpu").fill_(0.75)
    mla_comb = _ABI.aligned_empty((rows, 4, 4), torch.float32, "cpu").fill_(0.125)
    conv_state = torch.zeros((16, 3, 4 * 384), dtype=torch.bfloat16)
    rec_state = torch.zeros((16, 4, 128, 128), dtype=torch.float32)
    slots = torch.arange(rows, dtype=torch.int64)

    out_h, out_r, out_p, out_c = session.forward_layer_graph(
        binding=binding,
        hidden_states=mla_hidden,
        residual=mla_res,
        post=mla_post,
        comb=mla_comb,
        conv_state=conv_state,
        recurrent_state=rec_state,
        conv_slots_i64=slots,
        rec_slots_i64=slots,
        is_first_layer=False,
        reset_status=False,
        skip_output_compact=False,
        zero_copy_entry=True,
        compact_mhc_entry=True,
        compact_mhc_exit=True,
    )

    assert len(recorded_calls) == 1
    in_list, out_list = recorded_calls[0]
    # Entry zero-copy: kernel received MLA's immutable static tensors directly!
    assert in_list[_SESSION._MC2_INPUT_INDEX["x"]].data_ptr() == mla_res.data_ptr()
    assert in_list[_SESSION._MC2_INPUT_INDEX["post_h_out"]].data_ptr() == mla_hidden.data_ptr()
    assert in_list[_SESSION._MC2_INPUT_INDEX["post_h_post"]].data_ptr() == mla_post.data_ptr()
    assert tuple(in_list[_SESSION._MC2_INPUT_INDEX["post_h_post"]].shape) == (rows, 4)
    assert in_list[_SESSION._MC2_INPUT_INDEX["post_h_res"]].data_ptr() == mla_comb.data_ptr()
    assert tuple(in_list[_SESSION._MC2_INPUT_INDEX["post_h_res"]].shape) == (rows, 16)
    # Shared staging buffers were NOT touched!
    assert torch.all(binding.bucket.shared_inputs["x"] == -7.0)
    assert torch.all(binding.bucket.shared_inputs["post_h_out"] == -7.0)
    # Compact exit: kernel wrote directly into contiguous bank.compact_post / bank.compact_comb!
    assert out_list[17].data_ptr() == binding.bank.compact_post.data_ptr()
    assert tuple(out_list[17].shape) == (rows, 4)
    assert out_list[18].data_ptr() == binding.bank.compact_comb.data_ptr()
    assert tuple(out_list[18].shape) == (rows, 16)
    assert out_p.data_ptr() == binding.bank.compact_post.data_ptr() and out_p.is_contiguous()
    assert out_c.data_ptr() == binding.bank.compact_comb.data_ptr() and out_c.is_contiguous()
    assert torch.all(out_p == 0.5) and torch.all(out_c == 0.25) and torch.all(out_h == 3.0) and torch.all(out_r == 2.0)


# ---------------------------------------------------------------------------
# 5. T2-4: Bank stubbing + bucket reuse + shared state_indices + GDN skip-zero
# ---------------------------------------------------------------------------


def test_t2_4_output_bank_stubbing_and_reuse_across_buckets():
    pool = _SESSION.SharedStepBufferPool(
        "cpu",
        reuse_output_banks_across_buckets=True,
        stub_unused_diag_outputs=True,
    )
    b64 = pool.get_or_create_bucket(64, 7)
    bank64 = b64.get_bank(4, 0)
    b16 = pool.get_or_create_bucket(16, 7)
    bank16 = b16.get_bank(4, 0)

    # All 17 unwritten diag outputs are distinct 512B-aligned (1, 16) stubs (disjoint spans!)
    spans: list[tuple[int, int]] = []
    for idx in _ABI.KDA_UNWRITTEN_DIAG_OUTPUT_INDICES:
        t = bank64.non_status[idx]
        assert tuple(t.shape) == (1, 16)
        assert t.data_ptr() % 512 == 0
        # Bucket 16 reuses exact backing stub storage
        assert bank16.non_status[idx].data_ptr() == t.data_ptr()
        spans.append((t.data_ptr(), t.data_ptr() + t.numel() * t.element_size()))
    spans.sort()
    for i in range(1, len(spans)):
        assert spans[i - 1][1] <= spans[i][0]

    # Consumed live outputs retain exact (rows, width) shapes and share backing across buckets
    assert tuple(bank64.non_status[15].shape) == (64, 16384)
    assert tuple(bank64.non_status[37].shape) == (64, 4096)
    assert bank16.non_status[37].data_ptr() == bank64.non_status[37].data_ptr()
    assert tuple(bank16.non_status[37].shape) == (16, 4096)

    # Verify memory savings: stubbed bank64 is < 15 MiB (vs ~105 MiB unstubbed)
    total_bytes = sum(t.numel() * t.element_size() for t in bank64.non_status.values())
    assert total_bytes < 15 * 1024 * 1024, f"expected <15 MiB stubbed bank, got {total_bytes / (1024 * 1024):.1f} MiB"


def test_t2_4_shared_state_indices_dedup_and_mismatch_guard():
    shared_buf = _ABI.aligned_empty((8, 2), torch.int32, "cpu").fill_(-1)
    sg0 = _GRAPH.SlotGroupBuffers(
        conv_slots_i64=torch.zeros(8, dtype=torch.int64),
        rec_init_slots_i64=torch.zeros(8, dtype=torch.int64),
        conv_offsets_i64=None,
        spec_rec_slots_i64=None,
        state_indices_i32=shared_buf,
    )
    sg1 = _GRAPH.SlotGroupBuffers(
        conv_slots_i64=torch.zeros(8, dtype=torch.int64),
        rec_init_slots_i64=torch.zeros(8, dtype=torch.int64),
        conv_offsets_i64=None,
        spec_rec_slots_i64=None,
        state_indices_i32=shared_buf,
    )
    plan = SimpleNamespace(
        padded_rows=8,
        tokens_per_req=1,
        direct_live_ssm=True,
        in_graph_ssm_commit=False,
        mla_layers=[],
        mla_status_slab_view=None,
        status_slab_view=None,
        verified_once=True,
        replay_count=1,
        last_active_rows=0,
        requires_sync_mla_status=False,
        layer_slot_groups={0: ("kv_group", 0), 4: ("kv_group", 1)},
        slot_buffers_for=lambda lid: sg0 if lid == 0 else sg1,
        set_inactive_capture_rows=lambda: shared_buf.fill_(-1),
    )
    ctrl = _GRAPH.MegaKernelGraphController.__new__(_GRAPH.MegaKernelGraphController)
    ctrl.dp_size = 1
    ctrl.fast_full_graph_replay = True
    ctrl.dp_async_status_check = False
    ctrl.status_check_interval = 0
    ctrl._kda_skip_unused_diag = True
    ctrl.layer_entries = []

    # Same slot tensor pointer across 2 GDN groups -> staged cleanly once
    common_slots = torch.tensor([5, 9, 12, 0, 0, 0, 0, 0], dtype=torch.int64)
    d0 = SimpleNamespace(
        actual_rows=3,
        rows=8,
        is_mla=False,
        conv_slots_i64=common_slots,
        recurrent_slots_i64=common_slots,
        conv_cap=64,
        rec_cap=64,
    )
    d1 = SimpleNamespace(
        actual_rows=3,
        rows=8,
        is_mla=False,
        conv_slots_i64=common_slots,
        recurrent_slots_i64=common_slots,
        conv_cap=64,
        rec_cap=64,
    )
    ctrl._stage_replay_buffers(plan, [(SimpleNamespace(layer_idx=0), d0), (SimpleNamespace(layer_idx=4), d1)])
    assert shared_buf[:3, 0].tolist() == [5, 9, 12]
    assert shared_buf[:3, 1].tolist() == [5, 9, 12]

    # Distinct slot tensor pointers on shared buffer -> raises UnsupportedDecode cleanly (no silent aliasing!)
    other_slots = torch.tensor([1, 2, 3, 0, 0, 0, 0, 0], dtype=torch.int64)
    d1_diff = SimpleNamespace(
        actual_rows=3,
        rows=8,
        is_mla=False,
        conv_slots_i64=other_slots,
        recurrent_slots_i64=other_slots,
        conv_cap=64,
        rec_cap=64,
    )
    with pytest.raises(_ADAPTER.UnsupportedDecode, match="distinct slot pointers"):
        ctrl._stage_replay_buffers(plan, [(SimpleNamespace(layer_idx=0), d0), (SimpleNamespace(layer_idx=4), d1_diff)])


def test_t2_4_gdn_skip_conv_output_zero_guard():
    src = (_REPO_ROOT / "vllm_ascend/attention/gdn_attn_builder.py").read_text(encoding="utf-8")
    assert "_megakernel_skip_conv_output_zero" in src
    assert "metadata.num_prefills == 0" in src
    assert "metadata.num_spec_decodes == 0" in src


# ---------------------------------------------------------------------------
# 6. T2-5: Exact Top-128 nucleus (top_p) short-circuit sampler equivalence
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_t2_5_fast_topp_128_exact_equivalence_short_circuit_fallback_and_mixed(dtype: torch.dtype):
    cat_mod, topp_mod, ref_fn = _load_topp_and_categorical()
    torch.manual_seed(1234)
    vocab = 4096

    # Build a 4-row batch:
    # row 0: sharp peaked logits (top-128 mass ~ 0.9999 >= 0.95 -> short-circuit hit)
    # row 1: moderately peaked logits (top-128 mass ~ 0.98 >= 0.95 -> short-circuit hit)
    # row 2: flat uniform-like logits (top-128 mass ~ 0.03 < 0.95 -> exact fallback)
    # row 3: very flat logits (top-128 mass < 0.1 -> exact fallback)
    logits = torch.zeros((4, vocab), dtype=dtype)
    logits[0] = (torch.randn(vocab) * 0.5).to(dtype)
    logits[0, :12] = torch.linspace(14.0, 9.0, 12).to(dtype)
    logits[1] = (torch.randn(vocab) * 0.4).to(dtype)
    logits[1, 100:140] = torch.linspace(12.0, 7.5, 40).to(dtype)
    logits[2] = (torch.randn(vocab) * 0.05).to(dtype)
    logits[3] = (torch.randn(vocab) * 0.02).to(dtype)

    p_vec = torch.tensor([0.95, 0.95, 0.95, 0.95], dtype=torch.float32)

    # (a) All-hit batch (rows 0..1): verify exact match AND sparse tag attached AND zero fallback calls!
    fallback_calls = 0

    def _counting_fallback(x, kk, pp):
        nonlocal fallback_calls
        fallback_calls += 1
        return ref_fn(x, kk, pp)

    hit_logits = logits[:2]
    out_hit = topp_mod.apply_top_k_top_p_fast_128(hit_logits, None, p_vec[:2], fallback_fn=_counting_fallback)
    ref_hit = ref_fn(hit_logits, None, p_vec[:2])
    assert fallback_calls == 0
    assert torch.equal(out_hit, ref_hit)
    assert hasattr(out_hit, cat_mod._FAST_TOPP_SPARSE_ATTR)

    # Verify categorical_sample consumes the sparse tag cleanly (both greedy & random rows)
    idx_map = torch.tensor([0, 1], dtype=torch.int32)
    temp = torch.tensor([0.0, 1.0], dtype=torch.float32)
    seed = torch.tensor([7, 11], dtype=torch.int64)
    pos = torch.tensor([3, 5], dtype=torch.int64)
    sampled = cat_mod._categorical_sample(out_hit, idx_map, temp, seed, pos, apply_temperature=True)
    # Row 0 (temp=0) must match exact greedy argmax
    assert int(sampled[0].item()) == int(hit_logits[0].argmax().item())
    # Row 1 (temp=1) must lie strictly inside the exact nucleus support (finite in ref_hit)
    assert torch.isfinite(ref_hit[1, int(sampled[1].item())])

    # (b) All-miss batch (rows 2..3): must delegate to exact fallback and match bit-for-bit
    fallback_calls = 0
    miss_logits = logits[2:]
    out_miss = topp_mod.apply_top_k_top_p_fast_128(miss_logits, None, p_vec[2:], fallback_fn=_counting_fallback)
    ref_miss = ref_fn(miss_logits, None, p_vec[2:])
    assert fallback_calls == 1
    assert torch.equal(out_miss, ref_miss)

    # (c) Mixed batch (rows 0..3): rows 0..1 short-circuit, rows 2..3 delegate to fallback -> exact match!
    fallback_calls = 0
    out_mixed = topp_mod.apply_top_k_top_p_fast_128(logits, None, p_vec, fallback_fn=_counting_fallback)
    ref_mixed = ref_fn(logits, None, p_vec)
    assert fallback_calls == 1
    assert torch.equal(out_mixed, ref_mixed)

    # (d) Combined top_k <= 128 + top_p short-circuits with 0 fallback calls and exact match
    fallback_calls = 0
    k_small = torch.tensor([20, 50, 32, 16], dtype=torch.int32)
    out_kp = topp_mod.apply_top_k_top_p_fast_128(logits, k_small, p_vec, fallback_fn=_counting_fallback)
    ref_kp = ref_fn(logits, k_small, p_vec)
    assert fallback_calls == 0
    assert torch.equal(out_kp, ref_kp)

    # (d2) Pure no-op batch (p >= 1.0 and no active top_k): 0 fallback calls, returns logits unchanged
    fallback_calls = 0
    p_one = torch.ones((4,), dtype=torch.float32)
    k_noop = torch.tensor([-1, 0, vocab, vocab + 16], dtype=torch.int32)
    out_noop = topp_mod.apply_top_k_top_p_fast_128(logits, k_noop, p_one, fallback_fn=_counting_fallback)
    assert fallback_calls == 0
    assert out_noop is logits

    # Scalar p >= 1.0 with k=None also exits with 0 fallback calls
    out_scalar_noop = topp_mod.apply_top_k_top_p_fast_128(logits, None, 1.0, fallback_fn=_counting_fallback)
    assert fallback_calls == 0
    assert out_scalar_noop is logits

    # (d3) Mixed hit + no-op batch: 0 fallback calls, hit rows masked, no-op rows untouched
    fallback_calls = 0
    p_hit_noop = torch.tensor([0.95, 1.0], dtype=torch.float32)
    out_hit_noop = topp_mod.apply_top_k_top_p_fast_128(logits[:2], None, p_hit_noop, fallback_fn=_counting_fallback)
    ref_hit_noop = ref_fn(logits[:2], None, p_hit_noop)
    assert fallback_calls == 0
    assert torch.equal(out_hit_noop, ref_hit_noop)

    # (d4) Mixed miss + no-op batch: fallback only runs on the single miss row
    fallback_rows: list[int] = []

    def _tracking_fallback(x, kk, pp):
        fallback_rows.append(int(x.shape[0]))
        return ref_fn(x, kk, pp)

    p_miss_noop = torch.tensor([0.95, 1.0], dtype=torch.float32)
    out_miss_noop = topp_mod.apply_top_k_top_p_fast_128(logits[2:], None, p_miss_noop, fallback_fn=_tracking_fallback)
    ref_miss_noop = ref_fn(logits[2:], None, p_miss_noop)
    assert fallback_rows == [1]
    assert torch.equal(out_miss_noop, ref_miss_noop)

    # (e) Env gate VLLM_ASCEND_FAST_TOPP_128=0 cleanly bypasses fast path
    with patch.dict(os.environ, {"VLLM_ASCEND_FAST_TOPP_128": "0"}):
        assert not topp_mod.is_fast_topp_128_enabled()
        assert not cat_mod._fast_topp_128_enabled()
    with patch.dict(os.environ, {"VLLM_ASCEND_FAST_TOPP_128": "1"}):
        assert topp_mod.is_fast_topp_128_enabled()
        assert cat_mod._fast_topp_128_enabled()


# ---------------------------------------------------------------------------
# 7. T2-6 + T2-1: LMHead NZ, model_runner static buffers & fair v6 harness
# ---------------------------------------------------------------------------


def test_t2_6_lmhead_nz_and_model_runner_static_buffers_and_harness():
    # Check vocab_parallel_embedding.py untied LMHead NZ conversion guard
    emb_src = (_REPO_ROOT / "vllm_ascend/ops/vocab_parallel_embedding.py").read_text(encoding="utf-8")
    assert "_AscendUnquantizedLMHeadMethod" in emb_src
    assert "maybe_trans_nz(weight.data)" in emb_src
    assert "tie_word_embeddings" in emb_src
    assert "VLLM_ASCEND_LMHEAD_NZ" in emb_src

    # Check model_runner.py static cu_num_logits & torch.index_select replacements
    mr_src = (_REPO_ROOT / "vllm_ascend/worker/v2/model_runner.py").read_text(encoding="utf-8")
    assert "_get_static_no_draft_logit_buffers" in mr_src
    assert "torch.index_select(hidden_states, 0, input_batch.logits_indices)" in mr_src
    assert "torch.index_select(hidden_states, 0, sample_indices)" in mr_src
    assert "if num_tokens < num_tokens_after_padding:" in mr_src

    # Verify bash syntax and fairness symmetry of tools/run_v5_16card_kda_only.sh
    harness = _REPO_ROOT / "tools/run_v5_16card_kda_only.sh"
    res = subprocess.run(["bash", "-n", str(harness)], capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"bash -n failed: {res.stderr}"
    sh_text = harness.read_text(encoding="utf-8")
    assert "v6_tp_fair" in sh_text
    assert "arm_v6_tp16" in sh_text
    assert "arm_v51b_tp16" in sh_text
    assert "HCCL_OP_EXPANSION_MODE=AIV" in sh_text
    assert "--disable-uvicorn-access-log" in sh_text
    assert "--disable-log-stats" in sh_text
    assert "VLLM_ASCEND_FAST_TOPP_128" in sh_text
    assert "VLLM_ASCEND_LMHEAD_NZ" in sh_text
    assert '"pack_v6_nz_weights": true' in sh_text
    assert '"fuse_dense_kda_layers": true' in sh_text
    assert '"reuse_output_banks_across_buckets": true' in sh_text


# ---------------------------------------------------------------------------
# 8. v6.3 Patch L (P5 / 3A): Static compact_mhc_exit in _PreparedCppRunner
# ---------------------------------------------------------------------------


def test_patch_l_static_compact_mhc_exit_graph_plan_and_defaults(tmp_path: Path, monkeypatch):
    """Verify Patch L binds compact_mhc_exit statically only on non-direct, non-final KDA->MLA exits at rows > 1."""
    import hashlib

    header = tmp_path / "aclnn_header.h"
    header.write_text("// stub\n", encoding="utf-8")
    header_sha = hashlib.sha256(header.read_bytes()).hexdigest()
    abi = _ABI.ReviewedAbi(header_sha, _ABI.NATIVE_SHARED_PROTOCOL, 64, 1024, True, True, 50)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group: 16)
    ctrl_rounds = _COLLECTIVES.admission_control(1, 16, True, routed_moe_tp=True, skip_unused_diag_outputs=True)

    class _FakeHandle:
        def __init__(self, outputs):
            self._outputs = outputs
            self.run_calls = 0

        def validate_bindings(self):
            return None

        def run(self):
            self.run_calls += 1
            for sidx in _ABI.STATUS_OUTPUT_INDICES:
                self._outputs[sidx].zero_()
            self._outputs[37].fill_(2.0)
            self._outputs[15].fill_(1.0)
            self._outputs[17].fill_(0.5)
            self._outputs[18].fill_(0.25)
            return self._outputs

        def close(self):
            return None

        def workspace(self):
            return None

    def _forbid_op(*args):
        raise AssertionError("dynamic self._op fallback must not run for static compact_mhc_exit")

    attrs = {
        name: (28 if name == "stage_limit" else 1 if name in _ABI.INT_ATTR_NAMES else 1e-6) for name in _ABI.ATTR_NAMES
    }
    static_weights = {name: None for name in _ABI.MODEL_FIELDS}
    pool = _SESSION.SharedStepBufferPool("cpu", reuse_output_banks_across_buckets=True, stub_unused_diag_outputs=True)

    # KDA layers [0, 1, 2, 4, 5, 44] with num_hidden_layers=45 -> layers 2 and 5 are KDA->Native-MLA exits.
    kda_indices = [0, 1, 2, 4, 5, 44]
    layer_entries = []
    for ordinal, lid in enumerate(kda_indices):
        cfg = _SESSION.Mc2SessionConfig(
            opapi_path="/tmp/fake.so",
            generated_header_path=str(header),
            reviewed_abi=abi,
            heads_per_shard=4,
            model_num_heads=64,
            local_head_range=(0, 4),
            control_group="ctrl",
            tp_group="tp",
            ep_group=None,
            control_device="cpu",
            tp_algorithm="AllReduce=level0:fullmesh",
            ep_algorithm="AlltoAll=level0:fullmesh",
            expert_shard_digests=("a" * 64,) * 16,
            padding_supported=True,
            shared_tp_sharded=True,
            native_shared=True,
            repeatable_executor=True,
            tp_group_name="tp_dom",
            ep_group_name="routed_tp_unused_ep_r0",
            ep_rank=0,
            propagation_rounds=ctrl_rounds,
            generated_header_sha256=header_sha,
            compute_device="cpu",
            routed_moe_tp=True,
            skip_unused_diag_outputs=True,
            compact_mhc_exit_static=True,
        )
        sess = _SESSION.MegaKernelTorchSession(
            cfg,
            lambda lid=lid: f"epoch:{lid}",
            op=_forbid_op,
            prepare_fn=lambda inp, out, *r: _FakeHandle(out),
            layer_idx=lid,
            layer_ordinal=ordinal,
            static_weights=static_weights,
            attrs=attrs,
            buffer_pool=pool,
        )
        kv = (
            _ABI.aligned_empty((16, 3, 4 * 384), torch.bfloat16, "cpu"),
            _ABI.aligned_empty((16, 4, 128, 128), torch.float32, "cpu"),
        )
        attn = SimpleNamespace(
            local_num_heads=4,
            kv_cache=kv,
            _conv_state_dim_first=False,
            pcp_size=1,
            projection_tp=None,
            use_recoverssm=False,
            prefix=f"model.layers.{lid}.self_attn",
        )
        layer = SimpleNamespace(
            layer_idx=lid,
            num_hidden_layers=45,
            layer_kind="kda",
            _mlp_is_moe=True,
            mhc=True,
            is_mtp_layer=False,
            is_sequence_parallel=False,
            self_attn=attn,
            mlp=SimpleNamespace(enable_eplb=False),
        )
        backend = SimpleNamespace(session=sess, validate_static_once=lambda lyr: None)
        layer_entries.append((layer, backend))

    from dataclasses import dataclass

    @dataclass(frozen=True)
    class _Desc:
        cg_mode: object
        num_reqs: int
        uniform_token_count: int
        num_tokens: int

    @dataclass(frozen=True)
    class _Mode:
        name: str

    stream = SimpleNamespace(npu_stream=303, synchronize=lambda: None)
    fake_npu = SimpleNamespace(current_stream=lambda dev: stream, is_current_stream_capturing=lambda: True)
    desc_8 = _Desc(cg_mode=_Mode("FULL"), num_reqs=8, uniform_token_count=1, num_tokens=8)
    desc_1 = _Desc(cg_mode=_Mode("FULL"), num_reqs=1, uniform_token_count=1, num_tokens=1)

    with (
        patch.object(torch, "npu", fake_npu, create=True),
        patch.object(torch.distributed, "all_reduce", side_effect=lambda *a, **k: None),
    ):
        controller = _GRAPH.MegaKernelGraphController(
            runner=SimpleNamespace(vllm_config=None, kv_cache_config=None, model=None),
            gate=SimpleNamespace(),
            coordinator=SimpleNamespace(),
            pool=pool,
            layer_entries=layer_entries,
            abi=abi,
            world=16,
            control_device="cpu",
            control_group="ctrl",
            manager_cls=object,
        )
        assert controller.compact_mhc_exit_static is True
        assert controller.zero_copy_kda_entry is False
        assert controller.compact_mhc_boundary is False

        plan8 = controller.prepare_capture_plan(desc_8, stream)
        assert plan8 is not None
        for lid in kda_indices:
            b = plan8.layer_bindings[lid]
            assert isinstance(b.runner, _SESSION._PreparedCppRunner)
            if lid in (2, 5):
                assert b.compact_mhc_exit is True
                assert tuple(b.outputs[17].shape) == (8, 4)
                assert tuple(b.outputs[18].shape) == (8, 16)
                assert b.outputs[17].data_ptr() == b.bank.compact_post.data_ptr()
                assert b.outputs[18].data_ptr() == b.bank.compact_comb.data_ptr()
            else:
                assert b.compact_mhc_exit is False
                assert tuple(b.outputs[17].shape) == (8, 128)
                assert tuple(b.outputs[18].shape) == (8, 128)

        # Execute layer 2's statically bound compact exit through _PreparedCppRunner (0 self._op calls).
        l2_layer, l2_backend = layer_entries[2]
        b2 = plan8.layer_bindings[2]
        slots = torch.arange(8, dtype=torch.int64)
        out_h, out_r, out_p, out_c = l2_backend.session.forward_layer_graph(
            binding=b2,
            hidden_states=torch.ones((8, 4096), dtype=torch.bfloat16),
            residual=torch.ones((8, 4, 4096), dtype=torch.bfloat16),
            post=torch.ones((8, 4, 1), dtype=torch.float32),
            comb=torch.ones((8, 4, 4), dtype=torch.float32),
            conv_state=l2_layer.self_attn.kv_cache[0],
            recurrent_state=l2_layer.self_attn.kv_cache[1],
            conv_slots_i64=slots,
            rec_slots_i64=slots,
            is_first_layer=False,
            reset_status=False,
            skip_output_compact=False,
        )
        assert b2.runner._handle.run_calls == 1
        assert out_p.data_ptr() == b2.bank.compact_post.data_ptr() and out_p.is_contiguous()
        assert out_c.data_ptr() == b2.bank.compact_comb.data_ptr() and out_c.is_contiguous()
        assert (
            torch.all(out_p == 0.5) and torch.all(out_c == 0.25) and torch.all(out_h == 2.0) and torch.all(out_r == 1.0)
        )

        # Verify rows == 1 keeps all bindings non-compact.
        plan1 = controller.prepare_capture_plan(desc_1, stream)
        assert plan1 is not None
        for lid in kda_indices:
            assert plan1.layer_bindings[lid].compact_mhc_exit is False
            assert tuple(plan1.layer_bindings[lid].outputs[17].shape) == (1, 128)

        # Verify opt-out compact_mhc_exit_static=False keeps all layers non-compact at rows=8.
        controller_off = _GRAPH.MegaKernelGraphController(
            runner=SimpleNamespace(vllm_config=None, kv_cache_config=None, model=None),
            gate=SimpleNamespace(),
            coordinator=SimpleNamespace(),
            pool=pool,
            layer_entries=layer_entries,
            abi=abi,
            world=16,
            control_device="cpu",
            control_group="ctrl",
            manager_cls=object,
            compact_mhc_exit_static=False,
        )
        plan8_off = controller_off.prepare_capture_plan(desc_8, stream)
        assert plan8_off is not None
        for lid in kda_indices:
            assert plan8_off.layer_bindings[lid].compact_mhc_exit is False
            assert tuple(plan8_off.layer_bindings[lid].outputs[17].shape) == (8, 128)
        # Non-compact and compact bindings on layer 2 do not alias!
        assert plan8_off.layer_bindings[2] is not plan8.layer_bindings[2]

    # Verify bootstrap defaults keep zero_copy_kda_entry/compact_mhc_boundary OFF and compact_mhc_exit_static ON.
    boot_src = (_REPO_ROOT / "vllm_ascend/models/glm5next/mega_kernel_bootstrap.py").read_text(encoding="utf-8")
    assert '_opt_bool(cfg, "zero_copy_kda_entry", False)' in boot_src
    assert '_opt_bool(cfg, "compact_mhc_boundary", False)' in boot_src
    assert '_opt_bool(cfg, "compact_mhc_exit_static", True)' in boot_src
