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

import contextlib
import hashlib
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
import torch.nn.functional as F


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


def _reuse_or_align_weights(
    weights,
    device,
    check_tensor,
    aligned_copy,
    *,
    allow_routed_tp_expert: bool = False,
    allow_2d_nz: bool = False,
    dense_tp: bool = False,
):
    """Bind compatible weights without ever copying a large expert bank."""
    from vllm_ascend.models.glm5next.mega_kernel_abi import V6_2D_NZ_WEIGHT_FIELDS

    mapped = {}
    spans = []
    for name, value in weights.items():
        if not isinstance(value, torch.Tensor):
            mapped[name] = value
            continue
        if not dense_tp and name in (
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
        check_kwargs: dict[str, Any] = {}
        if allow_2d_nz and name in V6_2D_NZ_WEIGHT_FIELDS:
            check_kwargs["allow_2d_nz"] = True
        try:
            check_tensor(value, device, **check_kwargs)
            start, end = value.data_ptr(), value.data_ptr() + value.numel() * value.element_size()
            if any(start < previous_end and previous_start < end for previous_start, previous_end in spans):
                raise ValueError("static input overlaps another ABI input")
            mapped[name] = value
        except ValueError:
            if check_kwargs.get("allow_2d_nz") and _expert_format(value) == 29:
                raise
            mapped[name] = aligned_copy(value)
        start = mapped[name].data_ptr()
        spans.append((start, start + mapped[name].numel() * mapped[name].element_size()))
    return mapped


def pack_hc_fn_bf16_hilo(hc_fn: torch.Tensor) -> torch.Tensor:
    """Losslessly pack FP32 ``[24, 16384]`` mHC projection matrix into BF16 Hi+Lo ``[48, 16384]``.

    Row layout (3 x 16 Cube fractals in CANN FRACTAL_NZ):
      - ``[0:8]``   = ``hi[0:8]``   (pre_hi, post_hi)
      - ``[8:16]``  = ``lo[0:8]``   (pre_lo, post_lo)
      - ``[16:32]`` = ``hi[8:24]``  (comb_hi)
      - ``[32:48]`` = ``lo[8:24]``  (comb_lo)
    where ``hi = bf16(w)`` and ``lo = bf16(w - fp32(hi))``, preserving HF32/FP32 accuracy
    (``max_abs < 1e-7`` relative to FP32).
    """
    if not isinstance(hc_fn, torch.Tensor) or tuple(hc_fn.shape) != (24, 16384) or hc_fn.dtype != torch.float32:
        raise WeightContractError(
            f"pack_hc_fn_bf16_hilo expects FP32 [24, 16384], got {getattr(hc_fn, 'dtype', None)} "
            f"{tuple(hc_fn.shape) if isinstance(hc_fn, torch.Tensor) else None}"
        )
    w = hc_fn.contiguous()
    hi = w.to(torch.bfloat16)
    lo = (w - hi.to(torch.float32)).to(torch.bfloat16)
    packed = torch.empty((48, 16384), dtype=torch.bfloat16, device=w.device)
    packed[0:8].copy_(hi[0:8])
    packed[8:16].copy_(lo[0:8])
    packed[16:32].copy_(hi[8:24])
    packed[32:48].copy_(lo[8:24])
    return packed


def unpack_hc_fn_bf16_hilo(packed: torch.Tensor) -> torch.Tensor:
    """Reconstruct FP32 ``[24, 16384]`` from BF16 Hi+Lo ``[48, 16384]`` layout."""
    if not isinstance(packed, torch.Tensor) or tuple(packed.shape) != (48, 16384) or packed.dtype != torch.bfloat16:
        raise WeightContractError("unpack_hc_fn_bf16_hilo expects BF16 [48, 16384]")
    out = torch.empty((24, 16384), dtype=torch.float32, device=packed.device)
    out[0:8] = packed[0:8].to(torch.float32) + packed[8:16].to(torch.float32)
    out[8:24] = packed[16:32].to(torch.float32) + packed[32:48].to(torch.float32)
    return out


def pack_in_proj_shifted_rows(
    proj_weight: torch.Tensor,
    heads: int,
    proj_scale: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Place fractal-alignment zero-pad rows immediately after beta in ``projection_weight``.

    For TP16 (``heads=4``, ``385*h = 1540``), inserts 12 zero rows at ``[1540..1552)`` so
    ``f_a`` starts at col 1552 and ``g_a`` at col 1680 (shape ``[1808, 4096]``, 113 fractals).
    For TP8 (``heads=8``, ``385*h = 3080``), inserts 8 zero rows at ``[3080..3088)`` so
    ``f_a`` starts at col 3088 and ``g_a`` at col 3216 (shape ``[3344, 4096]``, 209 fractals).
    Adds +0 fractals and +0 B HBM in FRACTAL_NZ while aligning ``f_a``/``g_a`` to 16-col Cube
    fractals with QKV and beta row offsets unchanged.
    """
    if isinstance(heads, bool) or not isinstance(heads, int) or not 1 <= heads <= 64:
        raise WeightContractError(f"invalid local KDA heads: {heads!r}")
    qkv_beta = 385 * heads
    expected_rows = qkv_beta + 256
    if (
        not isinstance(proj_weight, torch.Tensor)
        or proj_weight.ndim != 2
        or tuple(proj_weight.shape) != (expected_rows, 4096)
    ):
        raise WeightContractError(
            f"pack_in_proj_shifted_rows expects [{expected_rows}, 4096], got "
            f"{tuple(proj_weight.shape) if isinstance(proj_weight, torch.Tensor) else None}"
        )
    if proj_scale is not None and (
        not isinstance(proj_scale, torch.Tensor) or tuple(proj_scale.shape) != (expected_rows,)
    ):
        raise WeightContractError(f"in_projection_scale must have shape ({expected_rows},)")
    pad = (16 - (qkv_beta % 16)) % 16
    if pad == 0:
        return proj_weight.contiguous(), (proj_scale.contiguous() if proj_scale is not None else None)
    aligned_qkv_beta = qkv_beta + pad
    total_rows = aligned_qkv_beta + 256
    packed_w = torch.zeros((total_rows, 4096), dtype=proj_weight.dtype, device=proj_weight.device)
    packed_w[:qkv_beta].copy_(proj_weight[:qkv_beta])
    packed_w[aligned_qkv_beta : aligned_qkv_beta + 128].copy_(proj_weight[qkv_beta : qkv_beta + 128])
    packed_w[aligned_qkv_beta + 128 : total_rows].copy_(proj_weight[qkv_beta + 128 : expected_rows])
    packed_s = None
    if proj_scale is not None:
        packed_s = torch.zeros((total_rows,), dtype=proj_scale.dtype, device=proj_scale.device)
        packed_s[:qkv_beta].copy_(proj_scale[:qkv_beta])
        packed_s[aligned_qkv_beta : aligned_qkv_beta + 128].copy_(proj_scale[qkv_beta : qkv_beta + 128])
        packed_s[aligned_qkv_beta + 128 : total_rows].copy_(proj_scale[qkv_beta + 128 : expected_rows])
    return packed_w, packed_s


def _cast_to_fractal_nz(tensor: torch.Tensor) -> torch.Tensor:
    """Cast a 2D contiguous BF16/INT8 NPU tensor to CANN ACL_FORMAT_FRACTAL_NZ (29)."""
    contig = tensor.contiguous()
    if contig.device.type != "npu":
        return contig
    import torch_npu

    if int(torch_npu.get_npu_format(contig)) == 29:
        return contig
    casted = torch_npu.npu_format_cast(contig, 29)
    if int(torch_npu.get_npu_format(casted)) != 29:
        # Views/slices of larger storages silently stay ND on npu_format_cast; clone onto a base storage first.
        casted = torch_npu.npu_format_cast(contig.clone(), 29)
    return casted


def pack_kda_v6_nz_weights(
    weights: dict[str, Any],
    *,
    heads: int,
    allow_nz: bool,
    pack_hc_fn_hilo: bool = True,
    pack_in_proj_shifted: bool = True,
    pack_fg_nz: bool = True,
    pack_router_shared_nz: bool = True,
    dense_tp: bool = False,
) -> dict[str, Any]:
    """Startup v6 weight packer: FRACTAL_NZ router/shared/in_proj/f_b/g_b + BF16 Hi+Lo hcFn/ffnFn.

    Gated cleanly on ``allow_nz``: when ``allow_nz=False``, returns a shallow copy
    preserving ND storage unmodified.
    """
    packed = dict(weights)
    if not allow_nz:
        return packed
    if pack_hc_fn_hilo:
        for fn_key in ("hc_fn", "ffn_hc_fn"):
            fn_tensor = packed.get(fn_key)
            if isinstance(fn_tensor, torch.Tensor) and fn_tensor.dtype == torch.float32:
                packed[fn_key] = _cast_to_fractal_nz(pack_hc_fn_bf16_hilo(fn_tensor))
    if pack_in_proj_shifted:
        proj_w = packed.get("projection_weight")
        proj_s = packed.get("in_projection_scale")
        if isinstance(proj_w, torch.Tensor):
            shifted_w, shifted_s = pack_in_proj_shifted_rows(proj_w, heads, proj_s)
            packed["projection_weight"] = _cast_to_fractal_nz(shifted_w)
            if shifted_s is not None:
                packed["in_projection_scale"] = shifted_s
    elif isinstance(packed.get("projection_weight"), torch.Tensor):
        packed["projection_weight"] = _cast_to_fractal_nz(packed["projection_weight"])
    if pack_fg_nz:
        for fg_key in ("f_b_weight", "g_b_weight"):
            fg_tensor = packed.get(fg_key)
            if isinstance(fg_tensor, torch.Tensor):
                packed[fg_key] = _cast_to_fractal_nz(fg_tensor)
    if pack_router_shared_nz:
        if not dense_tp and isinstance(packed.get("router_weight"), torch.Tensor):
            packed["router_weight"] = _cast_to_fractal_nz(packed["router_weight"])
        for sh_key in ("expert_weight", "expert_down_weight"):
            sh_tensor = packed.get(sh_key)
            if isinstance(sh_tensor, torch.Tensor):
                packed[sh_key] = _cast_to_fractal_nz(sh_tensor)
    return packed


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


@dataclass
class ReshardedRoutedTpBank:
    """TP-sharded [E_full, ...] routed expert tensors resharded from EP at startup."""

    w13_weight: torch.Tensor
    w2_weight: torch.Tensor
    w13_weight_scale: torch.Tensor
    w2_weight_scale: torch.Tensor
    was_nz: bool
    ep_world: int
    tp_size: int
    tp_rank: int


def _all_gather_ep_tensor(tensor: torch.Tensor, group: Any, world_size: int) -> list[torch.Tensor]:
    src = tensor.contiguous()
    if src.device.type == "cpu" and src.dtype == torch.bfloat16:
        src_bytes = src.view(torch.uint8)
        byte_shards = [torch.empty_like(src_bytes) for _ in range(world_size)]
        dist.all_gather(byte_shards, src_bytes, group=group)
        return [b.view(torch.bfloat16).reshape(src.shape) for b in byte_shards]
    shards = [torch.empty_like(src) for _ in range(world_size)]
    dist.all_gather(shards, src, group=group)
    return shards


def _extract_ep_routed_tensors(
    expert: Any, local_count: int, *, allow_nz: bool
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, bool]:
    """Extract EP-sharded [E_local, ...] INT8 routed expert weights and scales (stacked or list)."""
    if not _dynamic_scheme(expert, "AscendW8A8DynamicFusedMoEMethod"):
        raise WeightContractError("EP->TP resharding requires verified W8A8_DYNAMIC INT8 routed experts")
    w13_raw = getattr(expert, "w13_weight", None)
    w2_raw = getattr(expert, "w2_weight", None)
    if isinstance(w13_raw, torch.Tensor) and isinstance(w2_raw, torch.Tensor):
        w13, w2 = _expert_weight_pair(expert, (local_count, 4096, 4096), (local_count, 2048, 4096), torch.int8)
        was_nz = _expert_format(w13) == 29
        if was_nz and not allow_nz:
            raise WeightContractError("w13_weight/w2_weight are FRACTAL_NZ; set allow_nz=true for EP->TP resharding")
        w13_scale = _scale(expert, "w13_weight_scale", (local_count, 4096), allow_nz=allow_nz)
        w2_scale = _scale(expert, "w2_weight_scale", (local_count, 4096), allow_nz=allow_nz)
        return w13, w2, w13_scale, w2_scale, was_nz

    w13_list = getattr(expert, "w13_weight_list", None)
    w2_list = getattr(expert, "w2_weight_list", None)
    if (
        isinstance(w13_list, list)
        and isinstance(w2_list, list)
        and len(w13_list) == local_count
        and len(w2_list) == local_count
    ):
        was_nz = _expert_format(w13_list[0]) == 29
        if was_nz and not allow_nz:
            raise WeightContractError("w13_weight_list/w2_weight_list are FRACTAL_NZ; set allow_nz=true")
        w13_nd = torch.stack([_nd(t.detach(), "w13_weight_list", allow_nz=allow_nz) for t in w13_list], dim=0)
        w2_nd = torch.stack([_nd(t.detach(), "w2_weight_list", allow_nz=allow_nz) for t in w2_list], dim=0)
        if tuple(w13_nd.shape) != (local_count, 4096, 4096) or w13_nd.dtype != torch.int8:
            raise WeightContractError(f"w13_weight_list shape/dtype mismatch: {w13_nd.dtype} {tuple(w13_nd.shape)}")
        if tuple(w2_nd.shape) != (local_count, 2048, 4096) or w2_nd.dtype != torch.int8:
            raise WeightContractError(f"w2_weight_list shape/dtype mismatch: {w2_nd.dtype} {tuple(w2_nd.shape)}")
        s13_list = getattr(expert, "w13_weight_scale_fp32_list", None)
        s2_list = getattr(expert, "w2_weight_scale_list", None)
        if (
            not isinstance(s13_list, list)
            or not isinstance(s2_list, list)
            or len(s13_list) != local_count
            or len(s2_list) != local_count
        ):
            raise WeightContractError("missing w13_weight_scale_fp32_list or w2_weight_scale_list")
        w13_scale = torch.stack([_nd(t.detach(), "w13_scale", allow_nz=allow_nz).float() for t in s13_list], dim=0)
        w2_scale = torch.stack([_nd(t.detach(), "w2_scale", allow_nz=allow_nz).float() for t in s2_list], dim=0)
        if tuple(w13_scale.shape) != (local_count, 4096) or tuple(w2_scale.shape) != (local_count, 4096):
            raise WeightContractError("unexpected list scale shapes for EP->TP resharding")
        return w13_nd.contiguous(), w2_nd.contiguous(), w13_scale.contiguous(), w2_scale.contiguous(), was_nz

    raise WeightContractError("missing EP routed expert weights (w13_weight/w2_weight) for EP->TP resharding")


def reshard_kda_ep_to_tp_weights(
    layer: Any,
    *,
    ep_rank: int,
    ep_world: int,
    tp_rank: int,
    tp_size: int,
    tp_group: Any,
    allow_nz: bool = False,
    control_group: Any = None,
) -> ReshardedRoutedTpBank:
    """One-time startup ``all_to_all_single`` resharding of one KDA layer from EP to TP.

    Exchanges the ``tp_size`` N-slices of ``w13_weight`` (preserving ``[gate; up]``
    SwiGLU layout), K-slices of ``w2_weight``, and their per-channel scales across
    ``tp_group`` so each rank obtains ``[288, 4096, 2*W_tp]`` and ``[288, W_tp, 4096]``.
    Handles both ND and pre-packed ``FRACTAL_NZ`` safely (converts NZ->ND before
    slicing, verifies cross-rank consistency, and repacks to ``FRACTAL_NZ`` if needed).
    Never modifies MLA layers.
    """
    from vllm_ascend.models.glm5next.mega_kernel_abi import aligned_empty, routed_tp_intermediate_width

    if getattr(layer, "layer_kind", None) != "kda" or not getattr(layer, "_mlp_is_moe", False):
        raise WeightContractError("reshard_kda_ep_to_tp_weights only supports KDA+MoE layers")
    if ep_world != tp_size or ep_rank != tp_rank or tp_size < 2:
        raise WeightContractError(
            f"hybrid EP->TP reshard requires ep_world == tp_size > 1 and ep_rank == tp_rank, "
            f"got ep=({ep_rank}/{ep_world}), tp=({tp_rank}/{tp_size})"
        )
    w_tp = routed_tp_intermediate_width(tp_size)
    moe = layer.mlp
    expert, local_count = _validate_expert_placement(moe, ep_rank, ep_world, expert_interleave=False)
    total_experts = moe.n_routed_experts
    if local_count * tp_size != total_experts:
        raise WeightContractError(f"EP->TP reshard requires uniform expert count: {local_count} * {tp_size} != 288")

    w13, w2, w13_scale, w2_scale, was_nz = _extract_ep_routed_tensors(expert, local_count, allow_nz=allow_nz)
    device = w13.device
    w_full = 2048

    # Convert NZ -> ND before slicing along intermediate dimension to preserve exact fractal layout.
    w13_nd = _nd(w13, "w13_weight", allow_nz=True) if _expert_format(w13) == 29 else w13
    # w13_nd: [E_local, 4096, 2*W_full] -> 3D [288, 4096, 2*W_tp] preserving [gate_r; up_r].
    # Allocate recv buffers as 3D (not 4D) so PyTorch-NPU assigns 3D ND base format (never 4D NCHW),
    # guaranteeing npu_format_cast(..., 29) produces 5D [288, N/32, K/16, 16, 32] FRACTAL_NZ!
    gate_w = w13_nd[:, :, :w_full].view(local_count, 4096, tp_size, w_tp)
    up_w = w13_nd[:, :, w_full:].view(local_count, 4096, tp_size, w_tp)
    send_w13 = torch.cat((gate_w, up_w), dim=-1).permute(2, 0, 1, 3).contiguous().view(total_experts, 4096, 2 * w_tp)
    del gate_w, up_w
    if w13_nd is not w13:
        del w13_nd
    recv_w13_buf = (
        torch.empty((total_experts, 4096, 2 * w_tp), dtype=torch.int8, device=device)
        if was_nz and device.type == "npu"
        else aligned_empty((total_experts, 4096, 2 * w_tp), torch.int8, device)
    )
    dist.all_to_all_single(recv_w13_buf, send_w13, group=tp_group)
    del send_w13
    w13_tp = recv_w13_buf

    w2_nd = _nd(w2, "w2_weight", allow_nz=True) if _expert_format(w2) == 29 else w2
    # w2_nd: [E_local, W_full, 4096] -> 3D [288, W_tp, 4096] (3D ND base format for 5D FRACTAL_NZ).
    send_w2 = (
        w2_nd.view(local_count, tp_size, w_tp, 4096).permute(1, 0, 2, 3).contiguous().view(total_experts, w_tp, 4096)
    )
    if w2_nd is not w2:
        del w2_nd
    recv_w2_buf = (
        torch.empty((total_experts, w_tp, 4096), dtype=torch.int8, device=device)
        if was_nz and device.type == "npu"
        else aligned_empty((total_experts, w_tp, 4096), torch.int8, device)
    )
    dist.all_to_all_single(recv_w2_buf, send_w2, group=tp_group)
    del send_w2
    w2_tp = recv_w2_buf

    # w13_scale: [E_local, 2*W_full] FP32 -> 2D [288, 2*W_tp] FP32.
    gate_s = w13_scale[:, :w_full].view(local_count, tp_size, w_tp)
    up_s = w13_scale[:, w_full:].view(local_count, tp_size, w_tp)
    send_s13 = torch.cat((gate_s, up_s), dim=-1).permute(1, 0, 2).contiguous().view(total_experts, 2 * w_tp)
    del gate_s, up_s
    recv_s13 = aligned_empty((total_experts, 2 * w_tp), torch.float32, device)
    dist.all_to_all_single(recv_s13, send_s13, group=tp_group)
    del send_s13
    w13_scale_tp = recv_s13

    # w2_scale: [E_local, 4096] -> all-gather across TP ranks -> [288, 4096].
    w2_scale_shards = _all_gather_ep_tensor(w2_scale, tp_group, tp_size)
    w2_scale_tp = aligned_empty((total_experts, 4096), w2_scale.dtype, device)
    w2_scale_tp.copy_(torch.cat(w2_scale_shards, dim=0))
    del w2_scale_shards

    # Cross-rank shape/dtype/NZ consistency verification before NZ repacking.
    check_group = control_group if control_group is not None else tp_group
    if check_group is not None:
        local_sig = (
            tuple(w13_tp.shape),
            str(w13_tp.dtype),
            tuple(w2_tp.shape),
            str(w2_tp.dtype),
            tuple(w13_scale_tp.shape),
            tuple(w2_scale_tp.shape),
            was_nz,
        )
        all_sigs: list[Any] = [None] * dist.get_world_size(check_group)
        dist.all_gather_object(all_sigs, local_sig, group=check_group)
        if any(sig != local_sig for sig in all_sigs):
            raise WeightContractError(
                f"EP->TP reshard shape/dtype/format mismatch across ranks on layer {layer.layer_idx}"
            )

    if was_nz and device.type == "npu":
        import torch_npu

        w13_tp = torch_npu.npu_format_cast(w13_tp.contiguous(), 29)
        w2_tp = torch_npu.npu_format_cast(w2_tp.contiguous(), 29)

    return ReshardedRoutedTpBank(
        w13_weight=w13_tp,
        w2_weight=w2_tp,
        w13_weight_scale=w13_scale_tp,
        w2_weight_scale=w2_scale_tp,
        was_nz=was_nz,
        ep_world=ep_world,
        tp_size=tp_size,
        tp_rank=tp_rank,
    )


def free_native_ep_expert_storage(layer: Any, *, keep_tensors: tuple[torch.Tensor, ...] = ()) -> int:
    """Free unused native EP routed-expert storages on one KDA layer (0 MB net HBM delta).

    Rebinds each replaced attribute/parameter on ``routed_experts`` to a 0-element
    tensor and clears MegaMoe/EPLB weight lists so ``FRACTAL_NZ`` NPU storages drop
    to refcount 0 without calling ``resize_(0)`` on non-base internal formats.
    Never touches MLA layers or any tensor whose storage aliases ``keep_tensors``.
    Returns total bytes freed.
    """
    if getattr(layer, "layer_kind", None) != "kda":
        raise WeightContractError("free_native_ep_expert_storage may only be called on KDA layers")
    expert = getattr(getattr(getattr(layer, "mlp", None), "experts", None), "routed_experts", None)
    if expert is None:
        return 0
    keep_ptrs = {t.untyped_storage().data_ptr() for t in keep_tensors if isinstance(t, torch.Tensor)}
    freed_ptrs: set[int] = set()
    freed_bytes = 0

    def _account_and_try_resize(t: Any) -> bool:
        nonlocal freed_bytes
        if not isinstance(t, torch.Tensor):
            return False
        storage = t.untyped_storage()
        ptr = storage.data_ptr()
        nbytes = int(storage.nbytes())
        if ptr in keep_ptrs:
            return False
        if nbytes > 0 and ptr not in freed_ptrs:
            freed_ptrs.add(ptr)
            freed_bytes += nbytes
            # FRACTAL_NZ internal-format storages on Ascend NPU forbid resize_(0);
            # dropping all Python references (rebind + list clear + gc/empty_cache) frees them.
            if _expert_format(t) in (0, 2):
                with contextlib.suppress(RuntimeError):
                    storage.resize_(0)
        return True

    # Clear list views first so no secondary references pin the FRACTAL_NZ storage.
    for list_attr in (
        "cann_mega_moe_w13_weight_list",
        "cann_mega_moe_w2_weight_list",
        "cann_mega_moe_fused_w1_scale_list",
        "cann_mega_moe_fused_w2_scale_list",
        "w13_weight_list",
        "w2_weight_list",
        "fused_w1_scale_list",
        "fused_w2_scale_list",
    ):
        tlist = getattr(expert, list_attr, None)
        if isinstance(tlist, list):
            for t in tlist:
                _account_and_try_resize(t)
            setattr(expert, list_attr, [])

    for attr in ("w13_weight", "w2_weight", "fused_w1_scale", "fused_w2_scale"):
        val = getattr(expert, attr, None)
        if not _account_and_try_resize(val):
            continue
        empty = torch.empty((0,), dtype=val.dtype, device=val.device)
        if isinstance(val, torch.nn.Parameter):
            setattr(expert, attr, torch.nn.Parameter(empty, requires_grad=False))
        else:
            setattr(expert, attr, empty)

    return freed_bytes


def _swiglu_with_clamp(gate_up: torch.Tensor, limit: float | None = 10.0) -> torch.Tensor:
    gate, up = gate_up.chunk(2, dim=-1)
    out = F.silu(gate.float()) * up.float()
    if limit is not None:
        out = out.clamp(min=-float(limit), max=float(limit))
    return out.to(gate_up.dtype)


def _tp_prefill_routed_moe(
    hidden_states: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    *,
    w13_tp: torch.Tensor,
    w2_tp: torch.Tensor,
    w13_scale_tp: torch.Tensor,
    w2_scale_tp: torch.Tensor,
    swiglu_limit: float | None = 10.0,
) -> torch.Tensor:
    """Run TP-sharded W8A8 routed MoE for prefill fallback on resharded [288, ...] weights."""
    num_tokens, hidden_dim = int(hidden_states.shape[0]), int(hidden_states.shape[1])
    if num_tokens == 0:
        return torch.empty_like(hidden_states)
    num_experts = int(w13_tp.shape[0])
    out_dtype = hidden_states.dtype

    if hidden_states.device.type == "npu":
        import torch_npu

        expanded_x, expanded_row_idx, expert_tokens, dynamic_quant_scale = torch_npu.npu_moe_init_routing_v2(
            hidden_states,
            topk_ids.to(torch.int32),
            scale=None,
            active_num=int(topk_ids.numel()),
            expert_num=num_experts,
            expert_tokens_num_type=1,
            expert_tokens_num_flag=True,
            active_expert_range=[0, num_experts],
            quant_mode=1,
        )
        if expanded_x.dtype == torch.int8 and dynamic_quant_scale is not None:
            x_q, x_s = expanded_x, dynamic_quant_scale
        else:
            x_q, x_s = torch_npu.npu_dynamic_quant(expanded_x)
        group_list = expert_tokens.to(torch.int64)
        g1 = torch_npu.npu_grouped_matmul(
            x=[x_q],
            weight=[w13_tp],
            scale=[w13_scale_tp.to(out_dtype)],
            bias=None,
            per_token_scale=[x_s],
            split_item=2,
            group_type=0,
            group_list=group_list,
            group_list_type=1,
            output_dtype=out_dtype,
        )[0]
        act = _swiglu_with_clamp(g1, limit=swiglu_limit)
        act_q, act_s = torch_npu.npu_dynamic_quant(act)
        g2 = torch_npu.npu_grouped_matmul(
            x=[act_q],
            weight=[w2_tp],
            scale=[w2_scale_tp.to(out_dtype)],
            bias=None,
            per_token_scale=[act_s],
            split_item=2,
            group_type=0,
            group_list=group_list,
            group_list_type=1,
            output_dtype=out_dtype,
        )[0]
        return torch_npu.npu_moe_token_unpermute(
            permuted_tokens=g2,
            sorted_indices=torch.abs(expanded_row_idx),
            probs=topk_weights.to(out_dtype),
        )

    # Pure-PyTorch CPU reference path (used by unit tests).
    result = torch.zeros((num_tokens, hidden_dim), dtype=torch.float32, device=hidden_states.device)
    x_fp32 = hidden_states.float()
    top_k = int(topk_ids.shape[1])
    for t in range(num_tokens):
        xt = x_fp32[t : t + 1]
        for k in range(top_k):
            eid = int(topk_ids[t, k].item())
            w = float(topk_weights[t, k].item())
            w13_e = w13_tp[eid].float() * w13_scale_tp[eid].float().unsqueeze(0)
            g1 = xt @ w13_e
            act = _swiglu_with_clamp(g1, limit=swiglu_limit).float()
            w2_e = w2_tp[eid].float() * w2_scale_tp[eid].float().unsqueeze(0)
            result[t : t + 1] += w * (act @ w2_e)
    return result.to(out_dtype)


def install_kda_tp_prefill_moe_fallback(
    layer: Any,
    *,
    weights: dict[str, Any],
    tp_group: Any,
    tp_size: int,
    shared_replicated: bool = False,
) -> None:
    """Route prefill/non-decode fallback on a resharded KDA layer through TP16 weights.

    Because the KDA layer's native EP16 storages were freed for 0 MB net HBM delta,
    non-decode (prefill) invocations of ``layer.mlp`` compute local TP16 routed +
    shared MoE using the resident resharded ``[288, ...]`` weights and reduce once
    over ``tp_group``. Never touches MLA layers.
    """
    import types

    if getattr(layer, "layer_kind", None) != "kda":
        raise WeightContractError("install_kda_tp_prefill_moe_fallback may only be called on KDA layers")
    moe = layer.mlp
    expert = moe.experts.routed_experts
    w13_tp = weights["batch_expert_weight"]
    w2_tp = weights["batch_expert_down_weight"]
    w13_scale_tp = weights["batch_expert_channel_scale"]
    w2_scale_tp = weights["batch_expert_down_channel_scale"]
    swiglu_limit = getattr(getattr(expert, "moe_config", None), "swiglu_limit", 10.0)

    def _tp_prefill_moe_forward(this: Any, hidden_states: torch.Tensor, already_sequence_parallel: bool = False):
        del already_sequence_parallel
        if getattr(this, "is_sequence_parallel", False):
            raise RuntimeError("KDA TP prefill MoE fallback does not support sequence_parallel MoE")
        from vllm_ascend.models.glm5next.mega_kernel_adapter import _advance_moe_layer_index

        _advance_moe_layer_index(layer)
        num_tokens, hidden_dim = hidden_states.shape
        if num_tokens == 0:
            return torch.empty_like(hidden_states)
        if getattr(this.experts, "is_internal_router", False) and callable(
            getattr(this.experts, "_compute_router_logits", None)
        ):
            router_logits = this.experts._compute_router_logits(hidden_states, hidden_states)
        else:
            router_logits, _ = this.gate(hidden_states)
        topk_weights, topk_ids = expert._select_experts(
            hidden_states,
            router_logits,
            enable_force_load_balance=False,
        )
        routed_out = _tp_prefill_routed_moe(
            hidden_states,
            topk_weights,
            topk_ids,
            w13_tp=w13_tp,
            w2_tp=w2_tp,
            w13_scale_tp=w13_scale_tp,
            w2_scale_tp=w2_scale_tp,
            swiglu_limit=swiglu_limit,
        )
        if getattr(this.experts, "apply_routed_scale_to_output", False):
            routed_out = routed_out * float(getattr(this, "routed_scaling_factor", 1.0))
        shared_out = this.shared_experts(hidden_states) if this.shared_experts is not None else None
        if shared_replicated:
            if tp_size > 1:
                dist.all_reduce(routed_out, group=tp_group)
            final = routed_out + shared_out if shared_out is not None else routed_out
        else:
            final = routed_out + shared_out if shared_out is not None else routed_out
            if tp_size > 1:
                dist.all_reduce(final, group=tp_group)
        return final.view(num_tokens, hidden_dim)

    moe._megakernel_original_mlp_forward = moe.forward
    moe.forward = types.MethodType(_tp_prefill_moe_forward, moe)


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
    pre_resharded_routed: ReshardedRoutedTpBank | None = None,
    allow_replicated_shared_slice: bool = False,
    allow_dense_mlp: bool = False,
):
    """Map one real backbone KDA/MoE/mHC (or dense KDA/MLP/mHC) layer's immutable weights.

    The caller must explicitly attest vLLM post-load processing is complete.
    Accepts verified BF16 or Ascend W8A8_DYNAMIC INT8 projections and experts
    (W8A8_DYNAMIC INT8 only under routed_moe_tp), contiguous or interleaved
    experts, and no EPLB/PCP/fine-grained projection/sequence parallel. When
    ``allow_dense_mlp=True`` under ``routed_moe_tp=True``, also accepts dense
    ``Glm5NextMLP`` KDA layers (Layers 0..2, ``num_routed_experts == 0``),
    binding the dense MLP into the shared-expert slots with tiny 1-tile dummy
    router/routed placeholders for the unchanged C ABI.
    """
    if type(ep_world) is not int or type(ep_rank) is not int or not 1 <= ep_world <= 256 or not 0 <= ep_rank < ep_world:
        raise WeightContractError("invalid EP rank/world")
    if type(routed_moe_tp) is not bool or type(allow_dense_mlp) is not bool:
        raise WeightContractError("routed_moe_tp and allow_dense_mlp must be booleans")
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
    is_moe_layer = bool(getattr(layer, "_mlp_is_moe", False))
    is_dense_kda = (
        allow_dense_mlp
        and routed_moe_tp
        and getattr(layer, "layer_kind", None) == "kda"
        and not is_moe_layer
        and getattr(layer, "mhc", False)
        and not getattr(layer, "is_mtp_layer", False)
    )
    if (
        getattr(layer, "layer_kind", None) != "kda"
        or (not is_moe_layer and not is_dense_kda)
        or not getattr(layer, "mhc", False)
        or getattr(layer, "is_mtp_layer", False)
    ):
        raise WeightContractError("expected non-MTP KDA + MoE + mHC (or dense KDA + MLP + mHC when allowed)")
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
    if is_dense_kda:
        if pre_resharded_routed is not None:
            raise WeightContractError("dense KDA layer does not accept pre_resharded_routed")
        shared = moe
        if getattr(shared, "gate_up_proj", None) is None or getattr(shared, "down_proj", None) is None:
            raise WeightContractError("dense KDA layer requires Glm5NextMLP with gate_up_proj and down_proj")
        gate_up = _tensor(shared.gate_up_proj, "weight")
        if gate_up.ndim != 2:
            raise WeightContractError("dense MLP gate/up shape invalid")
        gate_up_n = gate_up.shape[1] if gate_up.dtype == torch.int8 else gate_up.shape[0]
        if gate_up_n % 2:
            raise WeightContractError("dense MLP gate/up shape invalid")
        width = int(gate_up_n // 2)
        if not 128 <= width <= 2048 or width % 128:
            raise WeightContractError(f"dense KDA TP width must be 128-aligned in 128..2048, got {width}")
        shared_up, shared_up_scale = _projection_pair(shared.gate_up_proj, width * 2, 4096, allow_nz=allow_nz)
        shared_down, shared_down_scale = _projection_pair(shared.down_proj, 4096, width, allow_nz=allow_nz)
        if shared_up.dtype != torch.int8 or shared_down.dtype != torch.int8:
            raise WeightContractError("dense KDA TP requires W8A8_DYNAMIC INT8 MLP weights")
        assert shared_down_scale is not None
        dev = shared_up.device
        from vllm_ascend.models.glm5next.mega_kernel_abi import aligned_empty

        router_weight = aligned_empty((16, 16), torch.bfloat16, dev).zero_()
        router_bias = aligned_empty((16,), torch.float32, dev).zero_()
        w13 = aligned_empty((1, 16, 32), torch.int8, dev).zero_()
        w2 = aligned_empty((1, 16, 32), torch.int8, dev).zero_()
        routed_up_scale = aligned_empty((1, 16), torch.float32, dev).zero_()
        routed_down_scale = aligned_empty((1, 16), shared_down_scale.dtype, dev).zero_()
    else:
        if pre_resharded_routed is not None:
            if not routed_moe_tp:
                raise WeightContractError("pre_resharded_routed requires routed_moe_tp=True")
            if (
                pre_resharded_routed.tp_size != tp_size
                or pre_resharded_routed.tp_rank != tp_rank
                or pre_resharded_routed.ep_world != tp_size
            ):
                raise WeightContractError("pre_resharded_routed topology disagrees with (tp_rank, tp_size)")
            expert = getattr(moe.experts, "routed_experts", None)
            if expert is None:
                raise WeightContractError("missing vLLM routed_experts")
            local_count = 288
        else:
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
                        raise WeightContractError(
                            f"routed_experts.moe_config.{field}={actual!r} disagrees with {expected}"
                        )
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
        slice_replicated_shared = bool(allow_replicated_shared_slice and routed_moe_tp and width == w_tp * tp_size)
        if routed_moe_tp and not slice_replicated_shared and width != w_tp:
            raise WeightContractError(
                f"routed_moe_tp requires TP-sharded shared expert width == W_tp ({w_tp}), got {width}"
            )
        if pre_resharded_routed is not None:
            expert_dtype = torch.int8
            w13 = _validate_native_expert(pre_resharded_routed.w13_weight)
            w2 = _validate_native_expert(pre_resharded_routed.w2_weight)
            if tuple(w13.shape) != (local_count, 4096, 2 * w_tp) or tuple(w2.shape) != (local_count, w_tp, 4096):
                raise WeightContractError("pre_resharded_routed tensor shapes disagree with W_tp")
            if (
                w13.dtype != torch.int8
                or w2.dtype != torch.int8
                or (_expert_format(w13) == 29) != (_expert_format(w2) == 29)
            ):
                raise WeightContractError("pre_resharded_routed weights must be paired INT8 ND or paired FRACTAL_NZ")
            routed_up_scale = pre_resharded_routed.w13_weight_scale.float().contiguous()
            routed_down_scale = pre_resharded_routed.w2_weight_scale.float().contiguous()
        else:
            expert_weight = _tensor(expert, "w13_weight")
            if expert_weight.dtype == torch.bfloat16:
                if routed_moe_tp:
                    raise WeightContractError(
                        "routed_moe_tp requires verified W8A8_DYNAMIC INT8 experts (BF16 unsupported)"
                    )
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
            w13, w2 = _expert_weight_pair(
                expert, (local_count, 4096, 2 * w_tp), (local_count, w_tp, 4096), expert_dtype
            )
        shared_up, shared_up_scale = _projection_pair(shared.gate_up_proj, width * 2, 4096, allow_nz=allow_nz)
        shared_down, shared_down_scale = _projection_pair(shared.down_proj, 4096, width, allow_nz=allow_nz)
        if slice_replicated_shared:
            assert tp_rank is not None
            lo = tp_rank * w_tp
            hi = lo + w_tp
            shared_up = torch.cat((shared_up[lo:hi], shared_up[width + lo : width + hi]), dim=0).contiguous()
            shared_down = shared_down[:, lo:hi].contiguous()
            if shared_up_scale is not None:
                shared_up_scale = torch.cat(
                    (shared_up_scale[lo:hi], shared_up_scale[width + lo : width + hi]), dim=0
                ).contiguous()
        if shared_up.dtype != expert_dtype or shared_down.dtype != expert_dtype:
            raise WeightContractError("shared and routed expert dtypes must agree")
        router_weight = _projection(moe.gate, 288, 4096, allow_nz=allow_nz)
        router_bias = _weight(moe.gate, "e_score_correction_bias", (288,), torch.float32, allow_nz=allow_nz)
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
        "router_weight": router_weight,
        "router_bias": router_bias,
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
    routed_moe_tp: bool = False,
    tp_size: int = 1,
    tp_rank: int = 0,
):
    """Map one GLM-5.3-Flash NoPE Sparse MLA + MoE layer (backbone mHC OR MTP mtp_block).

    Zero extra expert bank copies: routed experts reuse the original contiguous ND or
    FRACTAL_NZ [E, K, N] storage directly. Supports both enable_mhc=True (11 backbone
    MLA layers) and enable_mhc=False (MTP mtp_block), under EP or Routed MoE-TP.
    """
    if type(routed_moe_tp) is not bool:
        raise WeightContractError("routed_moe_tp must be a boolean")
    if routed_moe_tp:
        if ep_rank != 0 or ep_world != 1 or expert_interleave:
            raise WeightContractError("routed_moe_tp requires ep_rank=0, ep_world=1, and expert_interleave=False")
        from vllm_ascend.models.glm5next.mega_kernel_abi import routed_tp_intermediate_width

        try:
            w_tp = routed_tp_intermediate_width(tp_size)
        except ValueError as exc:
            raise WeightContractError(str(exc)) from exc
        if type(tp_rank) is not int or not 0 <= tp_rank < tp_size:
            raise WeightContractError("invalid tp_rank for routed_moe_tp")
    else:
        w_tp = 2048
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
    gate_up_n = gate_up.shape[1] if gate_up.dtype == torch.int8 else gate_up.shape[0]
    width = int(gate_up_n // 2)
    if gate_up.ndim != 2 or gate_up_n % 2 or not 1 <= width <= 2048 or width % 128:
        raise WeightContractError("shared width must be 128-aligned in 1..2048")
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

    w13, w2 = _expert_weight_pair(expert, (local_count, 4096, 2 * w_tp), (local_count, w_tp, 4096), expert_dtype)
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

    from vllm_ascend.models.glm5next.mega_kernel_abi import check_positive_eps, validate_mla_dtype_variant

    idx = getattr(attn, "indexer", None)
    if idx is None:
        raise WeightContractError("FULL_MLA requires GLM-5.3-Flash KPool-4 Indexer module")
    idx_h = int(idx.n_head)
    idx_d = int(idx.head_dim)
    idx_kpool = int(idx.index_kpool)
    if idx_kpool != 4:
        raise WeightContractError(f"FULL_MLA requires index_kpool == 4, got {idx_kpool}")
    k_norm = getattr(idx, "k_norm", None)
    idx_k_norm_eps = getattr(k_norm, "eps", getattr(k_norm, "variance_epsilon", 1e-6)) if k_norm is not None else 1e-6
    try:
        check_positive_eps(idx_k_norm_eps, label="FULL_MLA indexer.k_norm.eps")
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
