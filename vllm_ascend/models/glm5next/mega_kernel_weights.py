# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""GLM5Next -> MegaKernel static weight mapping (KDA, MLA, and MTP).

Only loaded weights are mapped here; per-step inputs, live states, routes,
communication groups, kernel invocation, graph lifetime and refit invalidation
are the integrator's responsibility.
Call only after vLLM's process_weights_after_loading; routed expert matrices
share the original contiguous ND [E,K,N] or BF16/INT8 FRACTAL_NZ [E,K,N]
storage directly with zero copies.
"""

from __future__ import annotations

import hashlib
from functools import lru_cache
from pathlib import Path

import torch


class WeightContractError(ValueError):
    pass


def _tensor(obj, name):
    value = getattr(obj, name, None)
    if not isinstance(value, torch.Tensor):
        raise WeightContractError(f"missing tensor {type(obj).__name__}.{name}")
    if value.device.type not in ("npu", "cpu"):
        raise WeightContractError(f"unsupported tensor device for {name}: {value.device}")
    return value.detach()


def _nd(value, name, *, allow_nz):
    """Cast a confirmed NPU internal format only when explicitly allowed."""
    if value.device.type == "npu":
        import torch_npu

        fmt = int(torch_npu.get_npu_format(value))
        if fmt not in (0, 2):
            if not allow_nz:
                raise WeightContractError(f"{name}: internal NPU format {fmt}; ND conversion not enabled")
            value = torch_npu.npu_format_cast(value, 2)
            if int(torch_npu.get_npu_format(value)) not in (0, 2):
                raise WeightContractError(f"{name}: conversion to ND failed")
    return value


def _weight(obj, name, shape, dtype, *, allow_nz):
    value = _nd(_tensor(obj, name), name, allow_nz=allow_nz)
    if value.dtype != dtype or tuple(value.shape) != tuple(shape):
        raise WeightContractError(f"{name}: expected {dtype} {tuple(shape)}, got {value.dtype} {tuple(value.shape)}")
    return value.contiguous()


def _expert_format(value):
    if value.device.type != "npu":
        return 2
    import torch_npu

    return int(torch_npu.get_npu_format(value))


def _native_expert_weight(obj, name, native_shape, dtype):
    """Borrow contiguous ND or BF16/INT8 NZ native [E,K,N] storage directly.

    Prefill keeps using the original tensor. Never cast or materialize an
    expert bank: either operation duplicates its entire storage.
    """
    value = _tensor(obj, name)
    fmt = _expert_format(value)
    if value.dtype != dtype or tuple(value.shape) != tuple(native_shape):
        raise WeightContractError(
            f"{name}: expected {dtype} native {tuple(native_shape)}, got {value.dtype} {tuple(value.shape)}"
        )
    if fmt not in (0, 2, 29) or (fmt == 29 and dtype not in (torch.int8, torch.bfloat16)):
        raise WeightContractError(f"{name}: unsupported expert storage format {fmt}")
    if not value.is_contiguous():
        raise WeightContractError(f"{name}: native [E,K,N] expert storage must be contiguous")
    _validate_native_expert(value)
    return value


def _validate_native_expert(value):
    """Validate a contiguous [E,K,N] ND or BF16/INT8 NZ expert bank."""
    if not isinstance(value, torch.Tensor) or value.ndim != 3:
        raise WeightContractError("expert bank must be a three-dimensional tensor")
    fmt = _expert_format(value)
    if fmt == 29:
        if value.dtype not in (torch.int8, torch.bfloat16) or not value.is_contiguous():
            raise WeightContractError("FRACTAL_NZ expert bank must be contiguous BF16 or INT8")
        return value
    if fmt not in (0, 2):
        raise WeightContractError(f"unsupported expert storage format {fmt}")
    if min(value.shape) <= 0 or not value.is_contiguous():
        raise WeightContractError("expert bank must have contiguous native [E,K,N] storage")
    return value


def _expert_weight_pair(expert, up_shape, down_shape, dtype):
    up = _native_expert_weight(expert, "w13_weight", up_shape, dtype)
    down = _native_expert_weight(expert, "w2_weight", down_shape, dtype)
    if (_expert_format(up) == 29) != (_expert_format(down) == 29):
        raise WeightContractError("routed expert banks must both be ND or both be FRACTAL_NZ")
    return up, down


def _reuse_or_align_weights(weights, device, check_tensor, aligned_copy, *, allow_routed_tp_expert: bool = False):
    """Bind compatible weights without ever copying a large expert bank."""
    mapped = {}
    spans = []
    for name, value in weights.items():
        if not isinstance(value, torch.Tensor):
            mapped[name] = value
            continue
        if name in (
            "batch_expert_weight",
            "batch_expert_down_weight",
            "routed_gate_up_weight",
            "routed_down_weight",
        ):
            # Prefill owns this storage. Fail on invalid alignment, padding,
            # layout or aliasing instead of allocating another expert bank.
            _validate_native_expert(value)
            if allow_routed_tp_expert:
                check_tensor(value, device, allow_expert_view=True, allow_routed_tp_expert=True)
            else:
                check_tensor(value, device, allow_expert_view=True)
            start, end = value.data_ptr(), value.data_ptr() + value.numel() * value.element_size()
            if any(start < previous_end and previous_start < end for previous_start, previous_end in spans):
                raise ValueError("expert weight overlaps another ABI input")
            mapped[name] = value
            spans.append((start, end))
            continue
        try:
            check_tensor(value, device)
            start, end = value.data_ptr(), value.data_ptr() + value.numel() * value.element_size()
            if any(start < previous_end and previous_start < end for previous_start, previous_end in spans):
                raise ValueError("static input overlaps another ABI input")
            mapped[name] = value
        except ValueError:
            mapped[name] = aligned_copy(value)
        start = mapped[name].data_ptr()
        spans.append((start, start + mapped[name].numel() * mapped[name].element_size()))
    return mapped


def _scheme(module):
    method = getattr(module, "quant_method", None)
    return getattr(method, "quant_method", None)


@lru_cache(maxsize=1)
def _w8a8_code_is_verified():
    # The inspected ebaaeeec5 W8A8_DYNAMIC forward uses weight and scale,
    # but never reads weight_offset (which may be uninitialized). Refuse other
    # code versions until their actual forward semantics are independently checked.
    path = Path(__file__).resolve().parents[2] / "quantization/methods/w8a8/w8a8_dynamic.py"
    try:
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError:
        return False
    return digest == "f25ce677d8a1149949e5cd2fc82a4d1a9aac8ad6f02fd987663aea6c1f924343"


def _dynamic_scheme(module, expected):
    scheme = _scheme(module)
    cls = type(scheme)
    return (
        cls.__name__ == expected
        and cls.__module__ == "vllm_ascend.quantization.methods.w8a8.w8a8_dynamic"
        and getattr(scheme, "act_quant_type", None) == torch.int8
        and _w8a8_code_is_verified()
    )


def _scale(module, name, shape, *, allow_nz, projection=False, allow_fp32_projection=False):
    value = _nd(_tensor(module, name), name, allow_nz=allow_nz)
    if tuple(value.shape) != tuple(shape) or value.dtype not in (torch.bfloat16, torch.float32):
        raise WeightContractError(f"{name}: unsupported scale shape or dtype")
    if not bool(torch.isfinite(value).all().item()) or bool(torch.any(value < 0).item()):
        raise WeightContractError(f"{name}: non-finite or negative scale")
    if projection:
        if allow_fp32_projection and value.dtype == torch.float32:
            return value.contiguous()
        # MC2 KDA INT8 projection scale ABI is BF16. Refuse lossy conversion.
        converted = value.to(torch.bfloat16)
        if not bool(torch.equal(converted.float(), value.float())):
            raise WeightContractError(f"{name}: FP32 scale cannot be represented exactly in BF16")
        return converted.contiguous()
    # FP32 is accepted for both down scales; up scales are required FP32.
    return value.float().contiguous()


def _projection_pair(module, out_size, in_size, *, allow_nz, projection=False, allow_fp32_projection=False):
    value = _tensor(module, "weight")
    if getattr(module, "bias", None) is not None:
        raise WeightContractError("MC2 projection does not accept a bias")
    if value.dtype == torch.bfloat16:
        if _dynamic_scheme(module, "AscendW8A8DynamicLinearMethod"):
            raise WeightContractError("dynamic-quantized linear has unexpected BF16 weight")
        return _weight(module, "weight", (out_size, in_size), torch.bfloat16, allow_nz=allow_nz), None
    if value.dtype != torch.int8 or not _dynamic_scheme(module, "AscendW8A8DynamicLinearMethod"):
        raise WeightContractError("only BF16 or verified Ascend W8A8_DYNAMIC linear weights are supported")
    # W8A8_DYNAMIC process_weights_after_loading transposes [N,K] -> [K,N].
    value = _weight(module, "weight", (in_size, out_size), torch.int8, allow_nz=allow_nz)
    scale = _scale(
        module,
        "weight_scale",
        (out_size,),
        allow_nz=allow_nz,
        projection=projection,
        allow_fp32_projection=allow_fp32_projection,
    )
    return value.transpose(0, 1).contiguous(), scale


def _projection(module, out_size, in_size, *, allow_nz):
    value, scale = _projection_pair(module, out_size, in_size, allow_nz=allow_nz)
    if scale is not None:
        raise WeightContractError("this MC2 field requires an unquantized BF16 weight")
    return value


def _known_unquantized_expert(layer):
    method = getattr(layer, "quant_method", None)
    return (
        type(method).__name__ == "AscendUnquantizedFusedMoEMethod"
        and type(method).__module__ == "vllm_ascend.ops.fused_moe.routed_experts"
    )


def _interleaved_begin(rank: int, world: int, total: int) -> int:
    width, extra = divmod(total, world)
    return rank * width + min(rank, extra)


def _expert_placement(rank: int, world: int, total: int, *, expert_interleave: bool = False):
    """Physical interval and logical-to-local checkpoint map for this EP rank."""
    if expert_interleave:
        lo = _interleaved_begin(rank, world, total)
        hi = _interleaved_begin(rank + 1, world, total)
        return lo, hi, [e // world if e % world == rank else -1 for e in range(total)]
    lo, hi = rank * total // world, (rank + 1) * total // world
    return lo, hi, [e - lo if lo <= e < hi else -1 for e in range(total)]


def configure_expert_interleave(moe) -> None:
    """Install N01 placement before vLLM loads both routed weights and scales."""
    if moe.enable_eplb or moe.n_redundant_experts:
        raise WeightContractError("expert_interleave requires static EP without redundant experts")
    rank, world, total = moe.ep_rank, moe.ep_size, moe.n_routed_experts
    lo, hi, local_slots = _expert_placement(rank, world, total, expert_interleave=True)
    moe.physical_expert_start, moe.physical_expert_end = lo, hi
    moe.n_local_physical_experts = hi - lo
    expert = moe.experts.routed_experts
    # The registered map aliases ExpertMapManager's weight-loader map. Preserve
    # that alias and give the ordinary Ascend dispatcher its own physical map.
    loader_map = expert.ascend_expert_map
    loader_map.copy_(loader_map.new_tensor(local_slots))
    physical_ids = [_interleaved_begin(e % world, world, total) + e // world for e in range(total)]
    expert.register_buffer("expert_dispatch_ids", loader_map.new_tensor(physical_ids), persistent=False)
    dispatch_map = loader_map.new_full((total,), -1)
    dispatch_map[lo:hi] = torch.arange(hi - lo, dtype=loader_map.dtype, device=loader_map.device)
    expert.register_buffer("dispatch_expert_map", dispatch_map, persistent=False)


def _validate_expert_placement(moe, ep_rank, ep_world, expert_interleave):
    if getattr(moe, "enable_eplb", False) or getattr(moe, "n_redundant_experts", 0) != 0:
        raise WeightContractError("EPLB/redundant experts not mapped")
    if moe.n_routed_experts != 288 or moe.ep_size != ep_world or moe.ep_rank != ep_rank:
        raise WeightContractError("model expert count or EP group mismatch")
    lo, hi, expected = _expert_placement(ep_rank, ep_world, moe.n_routed_experts, expert_interleave=expert_interleave)
    if (moe.physical_expert_start, moe.physical_expert_end) != (lo, hi):
        raise WeightContractError("vLLM physical expert ownership differs from MC2 partition")
    expert = getattr(moe.experts, "routed_experts", None)
    if expert is None:
        raise WeightContractError("missing vLLM routed_experts")
    actual_map = getattr(expert, "ascend_expert_map", None)
    if actual_map is None:
        if ep_world != 1:
            raise WeightContractError("multi-rank EP requires the actual global-to-local expert map")
    else:
        if not isinstance(actual_map, torch.Tensor) or actual_map.ndim != 1 or actual_map.numel() != len(expected):
            raise WeightContractError("invalid vLLM expert placement map")
        if actual_map.detach().cpu().tolist() != expected:
            layout = "interleaved" if expert_interleave else "contiguous"
            raise WeightContractError(f"vLLM expert placement is not the MC2 {layout} expert partition")
    return expert, hi - lo


def map_static_weights(
    layer,
    *,
    ep_rank,
    ep_world,
    allow_nz=False,
    expert_postprocessed=False,
    expert_interleave: bool = False,
    routed_moe_tp: bool = False,
    tp_size: int = 1,
    tp_rank: int | None = None,
):
    """Map one real backbone KDA/MoE/mHC layer's immutable weights (first, middle, or final).

    The caller must explicitly attest vLLM post-load processing is complete.
    Accepts verified BF16 or Ascend W8A8_DYNAMIC INT8 projections and experts
    (W8A8_DYNAMIC INT8 only under routed_moe_tp), contiguous or interleaved
    experts, and no EPLB/PCP/fine-grained projection/sequence parallel. W8A8
    uses the official dynamic weight-and-scale semantics (no asymmetric static
    offset).
    When allow_nz=True, non-expert NZ tensors are cast to ND via
    torch_npu.npu_format_cast while native FRACTAL_NZ routed-expert banks are
    borrowed directly without copying. Checkpoint updates invalidate every
    returned pointer; recreate only at a safe session boundary and re-run group
    admission after any refit.
    """
    if type(ep_world) is not int or type(ep_rank) is not int or not 1 <= ep_world <= 256 or not 0 <= ep_rank < ep_world:
        raise WeightContractError("invalid EP rank/world")
    if type(routed_moe_tp) is not bool:
        raise WeightContractError("routed_moe_tp must be a boolean")
    if routed_moe_tp:
        if ep_world != 1 or ep_rank != 0:
            raise WeightContractError("routed_moe_tp requires ep_world=1 and ep_rank=0")
        if expert_interleave:
            raise WeightContractError("expert_interleave is unsupported in routed_moe_tp mode")
        if type(tp_size) is not int or not 2 <= tp_size <= 16 or 2048 % tp_size != 0 or (2048 // tp_size) % 128 != 0:
            raise WeightContractError(f"routed_moe_tp requires tp_size in {{2, 4, 8, 16}}, got {tp_size!r}")
        if type(tp_rank) is not int or not 0 <= tp_rank < tp_size:
            raise WeightContractError("routed_moe_tp requires a valid tp_rank")
        w_tp = 2048 // tp_size
    else:
        w_tp = 2048
    if not expert_postprocessed:
        raise WeightContractError("explicitly verify vLLM expert post-load transposition before mapping")
    if (
        getattr(layer, "layer_kind", None) != "kda"
        or not getattr(layer, "_mlp_is_moe", False)
        or not getattr(layer, "mhc", False)
        or getattr(layer, "is_mtp_layer", False)
    ):
        raise WeightContractError("expected non-MTP KDA + MoE + mHC")
    if layer.hidden_size != 4096 or layer.mhc_num_residual_streams != 4 or layer.is_sequence_parallel:
        raise WeightContractError("unsupported hidden/mHC/sequence-parallel configuration")
    attn, moe = layer.self_attn, layer.mlp
    if getattr(attn, "use_pcp_head_sharding", False) or getattr(attn, "projection_tp", None) is not None:
        raise WeightContractError("PCP or fine-grained input-projection TP not mapped")
    if attn.head_dim != 128 or attn.conv_size != 4:
        raise WeightContractError("expected head_dim=128 and conv kernel width=4")
    heads = int(attn.local_num_heads)
    if not 1 <= heads <= 64:
        raise WeightContractError("invalid local KDA heads")
    expert, local_count = _validate_expert_placement(moe, ep_rank, ep_world, expert_interleave)
    if routed_moe_tp:
        moe_cfg = getattr(expert, "moe_config", None)
        for field, expected in (
            ("tp_size", tp_size),
            ("tp_rank", tp_rank),
            ("ep_size", ep_world),
            ("ep_rank", ep_rank),
        ):
            actual = getattr(moe_cfg, field, None)
            if type(actual) is not int or actual != expected:
                raise WeightContractError(f"routed_experts.moe_config.{field}={actual!r} disagrees with {expected}")
        part_inter = getattr(moe_cfg, "intermediate_size_per_partition", w_tp)
        if part_inter != w_tp:
            raise WeightContractError(
                f"routed_moe_tp intermediate_size_per_partition={part_inter} disagrees with W_tp={w_tp}"
            )
    if moe.shared_experts is None:
        raise WeightContractError("shared expert absent")
    shared = moe.shared_experts
    gate_up = _tensor(shared.gate_up_proj, "weight")
    if gate_up.ndim != 2:
        raise WeightContractError("shared gate/up shape invalid")
    gate_up_n = gate_up.shape[1] if gate_up.dtype == torch.int8 else gate_up.shape[0]
    if gate_up_n % 2:
        raise WeightContractError("shared gate/up shape invalid")
    width = int(gate_up_n // 2)
    if not 1 <= width <= 2048 or width % 128:
        raise WeightContractError("MC2 compact shared width must be 128-aligned, in 1..2048")
    if routed_moe_tp and width != w_tp:
        raise WeightContractError(
            f"routed_moe_tp requires TP-sharded shared expert width == W_tp ({w_tp}), got {width}"
        )
    expert_weight = _tensor(expert, "w13_weight")
    if expert_weight.dtype == torch.bfloat16:
        if routed_moe_tp:
            raise WeightContractError("routed_moe_tp requires verified W8A8_DYNAMIC INT8 experts (BF16 unsupported)")
        if not _known_unquantized_expert(expert):
            raise WeightContractError("unsupported BF16 expert implementation")
        expert_dtype = torch.bfloat16
        routed_up_scale = routed_down_scale = None
    elif expert_weight.dtype == torch.int8 and _dynamic_scheme(expert, "AscendW8A8DynamicFusedMoEMethod"):
        expert_dtype = torch.int8
        routed_up_scale = _scale(expert, "w13_weight_scale", (local_count, 2 * w_tp), allow_nz=allow_nz)
        routed_down_scale = _scale(expert, "w2_weight_scale", (local_count, 4096), allow_nz=allow_nz)
    else:
        raise WeightContractError("routed expert type is not verified BF16 or W8A8_DYNAMIC")
    # vLLM post-load: checkpoint [E,N,K] -> native [E,K,N], ND or BF16/INT8 NZ.
    # Both layouts are passed in their native shape with contiguous strides.
    # Never convert whole expert banks. Keep original weights for prefill.
    w13, w2 = _expert_weight_pair(expert, (local_count, 4096, 2 * w_tp), (local_count, w_tp, 4096), expert_dtype)
    shared_up, shared_up_scale = _projection_pair(shared.gate_up_proj, width * 2, 4096, allow_nz=allow_nz)
    shared_down, shared_down_scale = _projection_pair(shared.down_proj, 4096, width, allow_nz=allow_nz)
    if shared_up.dtype != expert_dtype or shared_down.dtype != expert_dtype:
        raise WeightContractError("shared and routed expert dtypes must agree")
    p_weight, p_scale = _projection_pair(
        attn.in_proj_qkvbfg_a, 385 * heads + 256, 4096, allow_nz=allow_nz, projection=True
    )
    g_weight, g_scale = _projection_pair(attn.g_b_proj, heads * 128, 128, allow_nz=allow_nz, projection=True)
    o_weight, o_scale = _projection_pair(attn.o_proj, 4096, heads * 128, allow_nz=allow_nz, projection=True)
    f_weight, f_scale = _projection_pair(attn.f_b_proj, heads * 128, 128, allow_nz=allow_nz, projection=True)
    conv = _tensor(attn, "_merged_conv_weight")
    if conv.dtype != torch.bfloat16 or tuple(conv.shape) != (4, heads * 384):
        raise WeightContractError("post-load merged QKV convolution must be BF16 [4,384*local_heads]")
    a_log = _tensor(attn, "A_log")
    dt_bias = _tensor(attn, "dt_bias")
    if (
        a_log.dtype != torch.float32
        or a_log.numel() != heads
        or dt_bias.dtype != torch.float32
        or dt_bias.numel() != heads * 128
    ):
        raise WeightContractError("A_log/dt_bias do not match local KDA heads")
    values = {
        "hc_fn": _weight(layer, "hc_attn_fn", (24, 16384), torch.float32, allow_nz=allow_nz),
        "hc_scale": _weight(layer, "hc_attn_scale", (3,), torch.float32, allow_nz=allow_nz),
        "hc_base": _weight(layer, "hc_attn_base", (24,), torch.float32, allow_nz=allow_nz),
        "norm_weight": _weight(layer.input_layernorm, "weight", (4096,), torch.bfloat16, allow_nz=allow_nz),
        "projection_weight": p_weight,
        "conv_weight": _nd(conv, "conv_weight", allow_nz=allow_nz).contiguous(),
        "a_log": _nd(a_log, "a_log", allow_nz=allow_nz).reshape(heads).contiguous(),
        "dt_bias": _nd(dt_bias, "dt_bias", allow_nz=allow_nz).reshape(heads, 128).contiguous(),
        "g_b_weight": g_weight,
        "o_norm_weight": _weight(attn.o_norm, "weight", (128,), torch.bfloat16, allow_nz=allow_nz),
        "o_weight": o_weight,
        "f_b_weight": f_weight,
        "ffn_hc_fn": _weight(layer, "hc_ffn_fn", (24, 16384), torch.float32, allow_nz=allow_nz),
        "ffn_hc_scale": _weight(layer, "hc_ffn_scale", (3,), torch.float32, allow_nz=allow_nz),
        "ffn_hc_base": _weight(layer, "hc_ffn_base", (24,), torch.float32, allow_nz=allow_nz),
        "ffn_norm_weight": _weight(
            layer.post_attention_layernorm, "weight", (4096,), torch.bfloat16, allow_nz=allow_nz
        ),
        "router_weight": _projection(moe.gate, 288, 4096, allow_nz=allow_nz),
        "router_bias": _weight(moe.gate, "e_score_correction_bias", (288,), torch.float32, allow_nz=allow_nz),
        "expert_weight": shared_up,
        "expert_down_weight": shared_down,
        "batch_expert_weight": w13,
        "batch_expert_down_weight": w2,
        "expert_channel_scale": shared_up_scale,
        "expert_down_channel_scale": shared_down_scale,
        "batch_expert_channel_scale": routed_up_scale,
        "batch_expert_down_channel_scale": routed_down_scale,
        "in_projection_scale": p_scale,
        "g_projection_scale": g_scale,
        "o_projection_scale": o_scale,
        "f_projection_scale": f_scale,
        "o_quant_weight": None,
        "o_quant_channel_scale": None,
    }
    devices = {v.device for v in values.values() if isinstance(v, torch.Tensor)}
    if len(devices) != 1:
        raise WeightContractError("mapped tensors span devices")
    return values


def _extract_absorbed_w_uk_uv(attn, *, allow_nz: bool) -> tuple[torch.Tensor, torch.Tensor]:
    """Extract absorbed W_UK [H, qk_nope_dim, kv_lora_rank] and W_UV [H, kv_lora_rank, v_head_dim].

    Reuses post-processed MLA wrapper matrices (W_UK_T / W_UV) when present so zero
    redundant copies are allocated; otherwise slices kv_b_proj.weight cleanly.
    """
    lh = int(attn.num_local_heads)
    qk_nope = int(attn.qk_nope_head_dim)
    kv_rank = int(attn.kv_lora_rank)
    v_dim = int(attn.v_head_dim)
    inner = getattr(getattr(attn, "mla_attn", None), "mla_attn", None)
    impl = getattr(inner, "impl", None) if inner is not None else None
    w_uk_t = getattr(impl, "W_UK_T", None)
    w_uv = getattr(impl, "W_UV", None)
    if not isinstance(w_uk_t, torch.Tensor) or not isinstance(w_uv, torch.Tensor):
        w_uk_t = getattr(inner, "W_UK_T", None) if inner is not None else None
        w_uv = getattr(inner, "W_UV", None) if inner is not None else None
    if (
        isinstance(w_uk_t, torch.Tensor)
        and isinstance(w_uv, torch.Tensor)
        and w_uk_t.dtype == torch.bfloat16
        and w_uv.dtype == torch.bfloat16
        and tuple(w_uk_t.shape) == (lh, qk_nope, kv_rank)
        and tuple(w_uv.shape) == (lh, kv_rank, v_dim)
    ):
        return (
            _nd(w_uk_t.detach(), "w_uk", allow_nz=allow_nz).contiguous(),
            _nd(w_uv.detach(), "w_uv", allow_nz=allow_nz).contiguous(),
        )
    kv_b = _nd(_tensor(attn.kv_b_proj, "weight"), "kv_b_proj.weight", allow_nz=allow_nz)
    if kv_b.dtype != torch.bfloat16 or tuple(kv_b.shape) != (lh * (qk_nope + v_dim), kv_rank):
        raise WeightContractError(
            f"kv_b_proj.weight: expected BF16 {(lh * (qk_nope + v_dim), kv_rank)}, got {kv_b.dtype} {tuple(kv_b.shape)}"
        )
    kv_b_3d = kv_b.view(lh, qk_nope + v_dim, kv_rank)
    w_uk = kv_b_3d[:, :qk_nope, :].contiguous()
    w_uv_t = kv_b_3d[:, qk_nope:, :].transpose(1, 2).contiguous()
    return w_uk, w_uv_t


def map_mla_static_weights(
    layer,
    *,
    ep_rank: int,
    ep_world: int,
    allow_nz: bool = False,
    expert_postprocessed: bool = False,
    validate_variant: bool = True,
    expert_interleave: bool = False,
):
    """Map one GLM-5.3-Flash NoPE Sparse MLA + MoE layer (backbone mHC OR MTP mtp_block).

    Zero extra expert bank copies: routed experts reuse the original contiguous ND or
    FRACTAL_NZ [E, K, N] storage directly. Supports both enable_mhc=True (11 backbone
    MLA layers) and enable_mhc=False (MTP mtp_block).
    """
    if type(ep_world) is not int or type(ep_rank) is not int or not 1 <= ep_world <= 256 or not 0 <= ep_rank < ep_world:
        raise WeightContractError("invalid EP rank/world")
    if not expert_postprocessed:
        raise WeightContractError("explicitly verify vLLM expert post-load transposition before mapping")
    if getattr(layer, "layer_kind", None) != "mla" or not getattr(layer, "_mlp_is_moe", False):
        raise WeightContractError("expected MLA + MoE layer")
    is_mtp = bool(getattr(layer, "is_mtp_layer", False))
    enable_mhc = bool(getattr(layer, "mhc", False)) and not is_mtp
    if layer.hidden_size != 4096 or getattr(layer, "is_sequence_parallel", False):
        raise WeightContractError("unsupported hidden/sequence-parallel MLA configuration")
    if enable_mhc and getattr(layer, "mhc_num_residual_streams", 0) != 4:
        raise WeightContractError("expected hc_mult=4 for backbone MLA mHC layer")

    attn, moe = layer.self_attn, layer.mlp
    if int(getattr(attn, "qk_rope_head_dim", 0)) != 0:
        raise WeightContractError("MegakernelMhcMlaMoe targets pure NoPE MLA (qk_rope_head_dim == 0)")
    lh = int(attn.num_local_heads)
    q_rank = int(attn.q_lora_rank)
    kv_rank = int(attn.kv_lora_rank)
    qk_nope = int(attn.qk_nope_head_dim)
    v_dim = int(attn.v_head_dim)

    expert, local_count = _validate_expert_placement(moe, ep_rank, ep_world, expert_interleave)
    if moe.shared_experts is None:
        raise WeightContractError("shared expert absent")
    shared = moe.shared_experts
    gate_up = _tensor(shared.gate_up_proj, "weight")
    gate_up_n = gate_up.shape[1] if gate_up.dtype == torch.int8 else gate_up.shape[0]
    width = int(gate_up_n // 2)
    if gate_up.ndim != 2 or gate_up_n % 2 or not 1 <= width <= 2048 or width % 128:
        raise WeightContractError("shared width must be 128-aligned in 1..2048")

    expert_weight = _tensor(expert, "w13_weight")
    if expert_weight.dtype == torch.bfloat16:
        if not _known_unquantized_expert(expert):
            raise WeightContractError("unsupported BF16 expert implementation")
        expert_dtype = torch.bfloat16
        routed_up_scale = routed_down_scale = None
    elif expert_weight.dtype == torch.int8 and _dynamic_scheme(expert, "AscendW8A8DynamicFusedMoEMethod"):
        expert_dtype = torch.int8
        routed_up_scale = _scale(expert, "w13_weight_scale", (local_count, 4096), allow_nz=allow_nz)
        routed_down_scale = _scale(expert, "w2_weight_scale", (local_count, 4096), allow_nz=allow_nz)
    else:
        raise WeightContractError("routed expert type is not verified BF16 or W8A8_DYNAMIC")

    w13, w2 = _expert_weight_pair(expert, (local_count, 4096, 4096), (local_count, 2048, 4096), expert_dtype)
    shared_up, shared_up_scale = _projection_pair(shared.gate_up_proj, width * 2, 4096, allow_nz=allow_nz)
    shared_down, shared_down_scale = _projection_pair(shared.down_proj, 4096, width, allow_nz=allow_nz)
    if shared_up.dtype != expert_dtype or shared_down.dtype != expert_dtype:
        raise WeightContractError("shared and routed expert dtypes must agree")

    values: dict[str, torch.Tensor | None] = {
        "ffn_hc_fn": _weight(layer, "hc_ffn_fn", (24, 16384), torch.float32, allow_nz=allow_nz) if enable_mhc else None,
        "ffn_hc_scale": _weight(layer, "hc_ffn_scale", (3,), torch.float32, allow_nz=allow_nz) if enable_mhc else None,
        "ffn_hc_base": _weight(layer, "hc_ffn_base", (24,), torch.float32, allow_nz=allow_nz) if enable_mhc else None,
        "ffn_norm_weight": _weight(
            layer.post_attention_layernorm, "weight", (4096,), torch.bfloat16, allow_nz=allow_nz
        ),
        "router_weight": _projection(moe.gate, 288, 4096, allow_nz=allow_nz),
        "router_bias": _weight(moe.gate, "e_score_correction_bias", (288,), torch.float32, allow_nz=allow_nz),
        "shared_gate_up_weight": shared_up,
        "shared_gate_up_scale": shared_up_scale,
        "shared_down_weight": shared_down,
        "shared_down_scale": shared_down_scale,
        "routed_gate_up_weight": w13,
        "routed_gate_up_scale": routed_up_scale,
        "routed_down_weight": w2,
        "routed_down_scale": routed_down_scale,
    }

    from vllm_ascend.models.glm5next.mega_kernel_abi import check_eps_close, validate_mla_dtype_variant

    idx = getattr(attn, "indexer", None)
    if idx is None:
        raise WeightContractError("FULL_MLA requires GLM-5.3-Flash KPool-4 Indexer module")
    idx_h = int(idx.n_head)
    idx_d = int(idx.head_dim)
    idx_kpool = int(idx.index_kpool)
    if idx_kpool != 4:
        raise WeightContractError(f"FULL_MLA requires index_kpool == 4, got {idx_kpool}")
    rms_norm_eps = getattr(layer, "rms_norm_eps", 1e-6)
    k_norm = getattr(idx, "k_norm", None)
    idx_k_norm_eps = getattr(k_norm, "eps", getattr(k_norm, "variance_epsilon", 1e-6)) if k_norm is not None else 1e-6
    try:
        check_eps_close(idx_k_norm_eps, rms_norm_eps, label="FULL_MLA indexer.k_norm.eps")
    except ValueError as exc:
        raise WeightContractError(str(exc)) from exc

    qkv_a_w, qkv_a_s = _projection_pair(
        attn.fused_qkv_a_proj,
        q_rank + kv_rank,
        4096,
        allow_nz=allow_nz,
        projection=True,
        allow_fp32_projection=True,
    )
    q_b_w, q_b_s = _projection_pair(
        attn.q_b_proj,
        lh * qk_nope,
        q_rank,
        allow_nz=allow_nz,
        projection=True,
        allow_fp32_projection=True,
    )
    o_w, o_s = _projection_pair(
        attn.o_proj,
        4096,
        lh * v_dim,
        allow_nz=allow_nz,
        projection=True,
        allow_fp32_projection=True,
    )
    idx_wq_b_w, idx_wq_b_s = _projection_pair(
        idx.wq_b,
        idx_h * idx_d,
        q_rank,
        allow_nz=allow_nz,
        projection=True,
        allow_fp32_projection=True,
    )
    w_uk, w_uv = _extract_absorbed_w_uk_uv(attn, allow_nz=allow_nz)

    values.update(
        attn_hc_fn=(
            _weight(layer, "hc_attn_fn", (24, 16384), torch.float32, allow_nz=allow_nz) if enable_mhc else None
        ),
        attn_hc_scale=(_weight(layer, "hc_attn_scale", (3,), torch.float32, allow_nz=allow_nz) if enable_mhc else None),
        attn_hc_base=(_weight(layer, "hc_attn_base", (24,), torch.float32, allow_nz=allow_nz) if enable_mhc else None),
        input_norm_weight=_weight(layer.input_layernorm, "weight", (4096,), torch.bfloat16, allow_nz=allow_nz),
        qkv_a_weight=qkv_a_w,
        qkv_a_scale=qkv_a_s,
        q_a_norm_weight=_weight(attn.q_a_layernorm, "weight", (q_rank,), torch.bfloat16, allow_nz=allow_nz),
        kv_a_norm_weight=_weight(attn.kv_a_layernorm, "weight", (kv_rank,), torch.bfloat16, allow_nz=allow_nz),
        q_b_weight=q_b_w,
        q_b_scale=q_b_s,
        w_uk=w_uk,
        w_uv=w_uv,
        o_weight=o_w,
        o_scale=o_s,
        idx_wq_b_weight=idx_wq_b_w,
        idx_wq_b_scale=idx_wq_b_s,
        idx_wk_weights_proj=_projection(idx.wk_weights_proj, idx_d + idx_h, 4096, allow_nz=allow_nz),
        idx_k_norm_weight=_weight(idx.k_norm, "weight", (idx_d,), torch.float32, allow_nz=allow_nz),
        idx_k_norm_bias=_weight(idx.k_norm, "bias", (idx_d,), torch.float32, allow_nz=allow_nz),
        idx_compress_gate=_weight(idx, "index_kpool_compress_gate", (idx_d, 4096), torch.bfloat16, allow_nz=allow_nz),
        idx_compress_ape=_weight(idx, "index_kpool_compress_ape", (idx_kpool, idx_d), torch.float32, allow_nz=allow_nz),
    )

    devices = {v.device for v in values.values() if isinstance(v, torch.Tensor)}
    if len(devices) != 1:
        raise WeightContractError("mapped MLA tensors span devices")
    if validate_variant:
        try:
            validate_mla_dtype_variant(values)
        except ValueError as exc:
            raise WeightContractError(str(exc)) from exc
    return values
