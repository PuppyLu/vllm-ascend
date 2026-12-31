# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Zero-copy W8A8/BF16 weight extraction for WeLM-V4 LightningWelmGqaMoe layers.

Routed expert banks (512 experts in ND or FRACTAL_NZ fmt=29) are strictly
borrowed in place from vLLM's loaded storage and NEVER duplicated or cast.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import torch

from vllm_ascend.models.welm.mega_kernel_abi import (
    WELM_HEAD_DIM,
    WELM_HIDDEN_SIZE,
    WELM_MOE_INTER_SIZE,
    WELM_NUM_KV_HEADS,
    WELM_NUM_Q_HEADS,
    WELM_NUM_ROUTED_EXPERTS,
    WELM_SHARED_INTER_SIZE,
    aligned_copy,
    welm_local_dims,
)

_FORMAT_ND_VALUES = (0, 2)
_FORMAT_FRACTAL_NZ = 29

_ROUTED_EXPERT_WEIGHT_FIELDS = frozenset(("routed_gate_up_weight", "routed_down_weight"))


class WelmWeightContractError(ValueError):
    """Raised when a WeLM layer's weights violate the LightningWelmGqaMoe ABI."""


def _tensor_npu_format(tensor: torch.Tensor) -> int:
    """Return CANN storage format code (2=ND on CPU; torch_npu.get_npu_format on NPU)."""
    if tensor.device.type != "npu":
        override = getattr(tensor, "_welm_npu_format_override", None)
        return int(override) if override is not None else 2
    import torch_npu

    return int(torch_npu.get_npu_format(tensor))


def is_fractal_nz(tensor: torch.Tensor) -> bool:
    """Return True iff tensor is stored in CANN FRACTAL_NZ format (fmt=29)."""
    return isinstance(tensor, torch.Tensor) and _tensor_npu_format(tensor) == _FORMAT_FRACTAL_NZ


def _require_tensor(obj: Any, *attr_names: str, label: str) -> torch.Tensor:
    for name in attr_names:
        val = getattr(obj, name, None)
        if isinstance(val, torch.Tensor):
            if val.device.type not in ("npu", "cpu"):
                raise WelmWeightContractError(f"{label}: unsupported device {val.device}")
            return val.detach() if val.requires_grad else val
    raise WelmWeightContractError(f"missing tensor {label} (tried {attr_names})")


def _optional_tensor(obj: Any, *attr_names: str) -> torch.Tensor | None:
    if obj is None:
        return None
    for name in attr_names:
        val = getattr(obj, name, None)
        if isinstance(val, torch.Tensor):
            return val.detach() if val.requires_grad else val
    return None


def _ensure_nd_dense(tensor: torch.Tensor, name: str, *, allow_nz_to_nd: bool) -> torch.Tensor:
    fmt = _tensor_npu_format(tensor)
    if fmt in _FORMAT_ND_VALUES:
        return tensor
    if tensor.device.type == "npu" and allow_nz_to_nd:
        import torch_npu

        converted = torch_npu.npu_format_cast(tensor, 2)
        if _tensor_npu_format(converted) not in _FORMAT_ND_VALUES:
            raise WelmWeightContractError(f"{name}: failed to cast NPU format {fmt} to ND")
        return converted
    raise WelmWeightContractError(f"{name}: expected ND format, got format {fmt}")


def _extract_linear_weight_and_scale(
    module: Any,
    name: str,
    expected_shape: tuple[int, int],
    *,
    allow_nz_to_nd: bool,
    allowed_scale_dtypes: tuple[torch.dtype, ...] = (torch.float32, torch.bfloat16),
) -> tuple[torch.Tensor, torch.Tensor | None]:
    weight = _ensure_nd_dense(
        _require_tensor(module, "weight", label=f"{name}.weight"), name, allow_nz_to_nd=allow_nz_to_nd
    )
    if tuple(weight.shape) != expected_shape:
        raise WelmWeightContractError(f"{name}.weight: expected shape {expected_shape}, got {tuple(weight.shape)}")
    if weight.dtype not in (torch.int8, torch.bfloat16):
        raise WelmWeightContractError(f"{name}.weight: expected INT8 or BF16, got {weight.dtype}")
    weight = weight.contiguous()
    if weight.dtype == torch.bfloat16:
        return weight, None

    scale = _optional_tensor(module, "weight_scale", "scale", "deq_scale")
    if scale is None:
        raise WelmWeightContractError(f"{name}: INT8 weight requires per-channel weight_scale")
    scale = scale.reshape(-1)
    if scale.numel() != expected_shape[0]:
        raise WelmWeightContractError(
            f"{name}.weight_scale: expected {expected_shape[0]} channels, got {scale.numel()}"
        )
    if scale.dtype not in allowed_scale_dtypes:
        raise WelmWeightContractError(f"{name}.weight_scale: unsupported dtype {scale.dtype}")
    return weight, scale.contiguous()


def _extract_kv_weight_and_scale(
    attn: Any,
    expected_kv_rows: int,
    hidden_size: int,
    *,
    kv_mirror: int,
    allow_nz_to_nd: bool,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Extract fused [W_K; W_V] weight/scale or return (None, None) when kv_mirror == 1."""
    kv_mod = getattr(attn, "kv_proj", None)
    if kv_mod is not None:
        return _extract_linear_weight_and_scale(
            kv_mod,
            "self_attn.kv_proj",
            (expected_kv_rows, hidden_size),
            allow_nz_to_nd=allow_nz_to_nd,
        )

    k_mod = getattr(attn, "k_proj", None)
    v_mod = getattr(attn, "v_proj", None)
    if k_mod is None and v_mod is None:
        if kv_mirror == 1:
            return None, None
        raise WelmWeightContractError("self_attn missing kv_proj (or k_proj + v_proj) for kv_mirror != 1")
    if k_mod is None or v_mod is None:
        raise WelmWeightContractError("self_attn must define both k_proj and v_proj when kv_proj is absent")

    half_rows = expected_kv_rows // 2
    k_w, k_s = _extract_linear_weight_and_scale(
        k_mod, "self_attn.k_proj", (half_rows, hidden_size), allow_nz_to_nd=allow_nz_to_nd
    )
    v_w, v_s = _extract_linear_weight_and_scale(
        v_mod, "self_attn.v_proj", (half_rows, hidden_size), allow_nz_to_nd=allow_nz_to_nd
    )
    if k_w.dtype != v_w.dtype:
        raise WelmWeightContractError(f"k_proj ({k_w.dtype}) and v_proj ({v_w.dtype}) dtypes must match")
    fused_w = torch.cat([k_w, v_w], dim=0).contiguous()
    if k_s is None and v_s is None:
        return fused_w, None
    if k_s is None or v_s is None or k_s.dtype != v_s.dtype:
        raise WelmWeightContractError("k_proj and v_proj scales must both exist with matching dtypes")
    fused_s = torch.cat([k_s, v_s], dim=0).contiguous()
    return fused_w, fused_s


def _extract_shared_expert_weights(
    mlp: Any,
    *,
    shared_inter_local: int,
    hidden_size: int,
    allow_nz_to_nd: bool,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor, torch.Tensor | None]:
    shared = getattr(mlp, "shared_expert", None) or getattr(mlp, "shared_experts", None)
    if shared is None:
        raise WelmWeightContractError("mlp missing shared_expert module")

    gate_up = getattr(shared, "gate_up_proj", None)
    if gate_up is not None:
        up_w, up_s = _extract_linear_weight_and_scale(
            gate_up,
            "mlp.shared_expert.gate_up_proj",
            (2 * shared_inter_local, hidden_size),
            allow_nz_to_nd=allow_nz_to_nd,
            allowed_scale_dtypes=(torch.float32,),
        )
    else:
        gate = getattr(shared, "gate_proj", None)
        up = getattr(shared, "up_proj", None)
        if gate is None or up is None:
            raise WelmWeightContractError("mlp.shared_expert missing gate_up_proj or (gate_proj, up_proj)")
        g_w, g_s = _extract_linear_weight_and_scale(
            gate,
            "mlp.shared_expert.gate_proj",
            (shared_inter_local, hidden_size),
            allow_nz_to_nd=allow_nz_to_nd,
            allowed_scale_dtypes=(torch.float32,),
        )
        u_w, u_s = _extract_linear_weight_and_scale(
            up,
            "mlp.shared_expert.up_proj",
            (shared_inter_local, hidden_size),
            allow_nz_to_nd=allow_nz_to_nd,
            allowed_scale_dtypes=(torch.float32,),
        )
        if g_w.dtype != u_w.dtype:
            raise WelmWeightContractError("shared_expert gate_proj and up_proj dtypes must match")
        up_w = torch.cat([g_w, u_w], dim=0).contiguous()
        if g_s is not None and u_s is not None:
            up_s = torch.cat([g_s, u_s], dim=0).contiguous()
        elif g_s is None and u_s is None:
            up_s = None
        else:
            raise WelmWeightContractError("shared_expert gate_proj and up_proj scales must both exist or both be None")

    down = getattr(shared, "down_proj", None)
    if down is None:
        raise WelmWeightContractError("mlp.shared_expert missing down_proj")
    down_w, down_s = _extract_linear_weight_and_scale(
        down,
        "mlp.shared_expert.down_proj",
        (hidden_size, shared_inter_local),
        allow_nz_to_nd=allow_nz_to_nd,
        allowed_scale_dtypes=(torch.float32, torch.bfloat16),
    )
    if up_w.dtype != down_w.dtype:
        raise WelmWeightContractError(
            f"shared_expert gate_up ({up_w.dtype}) and down ({down_w.dtype}) dtypes must match"
        )
    return up_w, up_s, down_w, down_s


def _validate_native_routed_expert(
    tensor: torch.Tensor,
    name: str,
    expected_shape: tuple[int, int, int],
    expected_dtype: torch.dtype,
) -> tuple[torch.Tensor, int]:
    """Borrow contiguous ND or FRACTAL_NZ (fmt=29) routed expert bank with ZERO copies."""
    if tensor.ndim != 3 or tuple(tensor.shape) != expected_shape:
        raise WelmWeightContractError(f"{name}: expected shape {expected_shape}, got {tuple(tensor.shape)}")
    if tensor.dtype != expected_dtype or expected_dtype not in (torch.int8, torch.bfloat16):
        raise WelmWeightContractError(f"{name}: expected {expected_dtype} (INT8/BF16), got {tensor.dtype}")
    if not tensor.is_contiguous():
        raise WelmWeightContractError(f"{name}: routed expert bank must be contiguous for zero-copy borrow")
    fmt = _tensor_npu_format(tensor)
    if fmt not in (*_FORMAT_ND_VALUES, _FORMAT_FRACTAL_NZ):
        raise WelmWeightContractError(f"{name}: unsupported routed expert NPU format {fmt}")
    return tensor, fmt


def _extract_routed_expert_weights(
    mlp: Any,
    *,
    num_local_experts: int,
    moe_inter_local: int,
    hidden_size: int,
    expected_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor, torch.Tensor | None, bool]:
    experts_container = getattr(mlp, "experts", None)
    routed = getattr(experts_container, "routed_experts", None) or experts_container
    if routed is None:
        raise WelmWeightContractError("mlp missing experts / routed_experts module")

    raw_up = _require_tensor(routed, "w13_weight", "gate_up_weight", label="mlp.experts.w13_weight")
    raw_down = _require_tensor(routed, "w2_weight", "down_weight", label="mlp.experts.w2_weight")

    up_w, up_fmt = _validate_native_routed_expert(
        raw_up,
        "routed_gate_up_weight",
        (num_local_experts, 2 * moe_inter_local, hidden_size),
        expected_dtype,
    )
    down_w, down_fmt = _validate_native_routed_expert(
        raw_down,
        "routed_down_weight",
        (num_local_experts, hidden_size, moe_inter_local),
        expected_dtype,
    )
    if (up_fmt == _FORMAT_FRACTAL_NZ) != (down_fmt == _FORMAT_FRACTAL_NZ):
        raise WelmWeightContractError("routed_gate_up_weight and routed_down_weight must both be ND or both FRACTAL_NZ")

    if expected_dtype == torch.bfloat16:
        return up_w, None, down_w, None, up_fmt == _FORMAT_FRACTAL_NZ

    up_scale = _optional_tensor(routed, "w13_weight_scale", "gate_up_scale")
    down_scale = _optional_tensor(routed, "w2_weight_scale", "down_scale")
    if up_scale is None or down_scale is None:
        raise WelmWeightContractError("INT8 routed experts require w13_weight_scale and w2_weight_scale")
    if tuple(up_scale.shape) != (num_local_experts, 2 * moe_inter_local) or up_scale.dtype != torch.float32:
        raise WelmWeightContractError(
            f"routed_gate_up_scale must be FP32 {(num_local_experts, 2 * moe_inter_local)}, "
            f"got {up_scale.dtype} {tuple(up_scale.shape)}"
        )
    if tuple(down_scale.shape) != (num_local_experts, hidden_size) or down_scale.dtype not in (
        torch.float32,
        torch.bfloat16,
    ):
        raise WelmWeightContractError(
            f"routed_down_scale must be FP32/BF16 {(num_local_experts, hidden_size)}, "
            f"got {down_scale.dtype} {tuple(down_scale.shape)}"
        )
    return up_w, up_scale.contiguous(), down_w, down_scale.contiguous(), up_fmt == _FORMAT_FRACTAL_NZ


@dataclass(frozen=True)
class WelmLayerWeights:
    """Extracted static weights for one WeLM-V4 LightningWelmGqaMoe layer."""

    input_norm_weight: torch.Tensor
    q_weight: torch.Tensor
    q_scale: torch.Tensor | None
    kv_weight: torch.Tensor | None
    kv_scale: torch.Tensor | None
    q_gate_weight: torch.Tensor
    k_norm_weight: torch.Tensor | None
    o_weight: torch.Tensor
    o_scale: torch.Tensor | None
    output_norm_weight: torch.Tensor
    ffn_norm_weight: torch.Tensor
    router_weight: torch.Tensor
    router_bias: torch.Tensor | None
    shared_gate_up_weight: torch.Tensor
    shared_gate_up_scale: torch.Tensor | None
    shared_down_weight: torch.Tensor
    shared_down_scale: torch.Tensor | None
    routed_gate_up_weight: torch.Tensor
    routed_gate_up_scale: torch.Tensor | None
    routed_down_weight: torch.Tensor
    routed_down_scale: torch.Tensor | None
    routed_is_nz: bool = False

    @property
    def exp_is_int8(self) -> bool:
        return self.routed_gate_up_weight.dtype == torch.int8

    @property
    def proj_is_int8(self) -> bool:
        return self.q_weight.dtype == torch.int8

    def as_input_dict(self) -> dict[str, torch.Tensor | None]:
        """Return the 21 static weight entries keyed by exact LightningWelmGqaMoe ABI names."""
        return {
            "input_norm_weight": self.input_norm_weight,
            "q_weight": self.q_weight,
            "q_scale": self.q_scale,
            "kv_weight": self.kv_weight,
            "kv_scale": self.kv_scale,
            "q_gate_weight": self.q_gate_weight,
            "k_norm_weight": self.k_norm_weight,
            "o_weight": self.o_weight,
            "o_scale": self.o_scale,
            "output_norm_weight": self.output_norm_weight,
            "ffn_norm_weight": self.ffn_norm_weight,
            "router_weight": self.router_weight,
            "router_bias": self.router_bias,
            "shared_gate_up_weight": self.shared_gate_up_weight,
            "shared_gate_up_scale": self.shared_gate_up_scale,
            "shared_down_weight": self.shared_down_weight,
            "shared_down_scale": self.shared_down_scale,
            "routed_gate_up_weight": self.routed_gate_up_weight,
            "routed_gate_up_scale": self.routed_gate_up_scale,
            "routed_down_weight": self.routed_down_weight,
            "routed_down_scale": self.routed_down_scale,
        }


def extract_welm_layer_weights(
    layer: Any,
    *,
    tp_world_size: int,
    tp_rank: int = 0,
    ep_world_size: int = 1,
    moe_mode: int = 1,
    kv_mirror: int = 0,
    hidden_size: int = WELM_HIDDEN_SIZE,
    head_dim: int = WELM_HEAD_DIM,
    num_q_heads: int = WELM_NUM_Q_HEADS,
    num_kv_heads: int = WELM_NUM_KV_HEADS,
    num_routed_experts: int = WELM_NUM_ROUTED_EXPERTS,
    shared_inter_size: int = WELM_SHARED_INTER_SIZE,
    moe_inter_size: int = WELM_MOE_INTER_SIZE,
    allow_nz_to_nd_dense: bool = False,
) -> WelmLayerWeights:
    """Bind HF/vLLM WeLM layer weights into LightningWelmGqaMoe ABI tensors with zero routed-expert copies."""
    dims = welm_local_dims(
        tp_world_size,
        tp_rank=tp_rank,
        ep_world_size=ep_world_size,
        moe_mode=moe_mode,
        num_q_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        num_routed_experts=num_routed_experts,
        shared_inter_size=shared_inter_size,
        moe_inter_size=moe_inter_size,
    )
    if kv_mirror not in (0, 1, 2):
        raise WelmWeightContractError(f"kv_mirror must be 0, 1, or 2, got {kv_mirror}")

    attn = getattr(layer, "self_attn", None)
    mlp = getattr(layer, "mlp", None)
    if attn is None or mlp is None:
        raise WelmWeightContractError("WeLM decoder layer must expose self_attn and mlp modules")

    def _norm_weight(mod: Any, label: str, size: int) -> torch.Tensor:
        w = _require_tensor(mod, "weight", label=label)
        if w.dtype != torch.bfloat16 or tuple(w.shape) != (size,):
            raise WelmWeightContractError(f"{label}: expected BF16 {(size,)}, got {w.dtype} {tuple(w.shape)}")
        return w.contiguous()

    input_norm_w = _norm_weight(getattr(layer, "input_layernorm", None), "input_layernorm.weight", hidden_size)
    ffn_norm_w = _norm_weight(
        getattr(layer, "post_attention_layernorm", None), "post_attention_layernorm.weight", hidden_size
    )
    out_norm_mod = getattr(attn, "output_norm", None) or getattr(layer, "attn_output_norm", None)
    output_norm_w = _norm_weight(out_norm_mod, "self_attn.output_norm.weight", hidden_size)

    q_dim = dims.num_local_q_heads * head_dim
    kv_dim = 2 * dims.num_local_kv_heads * head_dim
    q_w, q_s = _extract_linear_weight_and_scale(
        getattr(attn, "q_proj", None),
        "self_attn.q_proj",
        (q_dim, hidden_size),
        allow_nz_to_nd=allow_nz_to_nd_dense,
    )
    kv_w, kv_s = _extract_kv_weight_and_scale(
        attn,
        kv_dim,
        hidden_size,
        kv_mirror=kv_mirror,
        allow_nz_to_nd=allow_nz_to_nd_dense,
    )
    q_gate_w = _ensure_nd_dense(
        _require_tensor(getattr(attn, "q_gate_proj", None), "weight", label="self_attn.q_gate_proj.weight"),
        "self_attn.q_gate_proj",
        allow_nz_to_nd=allow_nz_to_nd_dense,
    )
    if q_gate_w.dtype != torch.bfloat16 or tuple(q_gate_w.shape) != (dims.num_local_q_heads, hidden_size):
        raise WelmWeightContractError(
            f"self_attn.q_gate_proj.weight: expected BF16 {(dims.num_local_q_heads, hidden_size)}, "
            f"got {q_gate_w.dtype} {tuple(q_gate_w.shape)}"
        )
    q_gate_w = q_gate_w.contiguous()

    k_norm_mod = getattr(attn, "k_norm", None)
    if k_norm_mod is not None:
        k_norm_w: torch.Tensor | None = _norm_weight(k_norm_mod, "self_attn.k_norm.weight", head_dim)
    else:
        k_norm_w = None

    o_w, o_s = _extract_linear_weight_and_scale(
        getattr(attn, "o_proj", None),
        "self_attn.o_proj",
        (hidden_size, q_dim),
        allow_nz_to_nd=allow_nz_to_nd_dense,
    )

    gate_mod = getattr(mlp, "gate", None)
    router_w = _ensure_nd_dense(
        _require_tensor(gate_mod, "weight", label="mlp.gate.weight"),
        "mlp.gate",
        allow_nz_to_nd=allow_nz_to_nd_dense,
    )
    if router_w.dtype != torch.bfloat16 or tuple(router_w.shape) != (num_routed_experts, hidden_size):
        raise WelmWeightContractError(
            f"mlp.gate.weight: expected BF16 {(num_routed_experts, hidden_size)}, "
            f"got {router_w.dtype} {tuple(router_w.shape)}"
        )
    router_w = router_w.contiguous()
    router_bias = _optional_tensor(gate_mod, "e_score_correction_bias", "bias")
    if router_bias is not None:
        if router_bias.dtype != torch.float32 or tuple(router_bias.shape) != (num_routed_experts,):
            raise WelmWeightContractError(
                f"mlp.gate.e_score_correction_bias: expected FP32 {(num_routed_experts,)}, "
                f"got {router_bias.dtype} {tuple(router_bias.shape)}"
            )
        router_bias = router_bias.contiguous()

    sh_up_w, sh_up_s, sh_dn_w, sh_dn_s = _extract_shared_expert_weights(
        mlp,
        shared_inter_local=dims.shared_inter_local,
        hidden_size=hidden_size,
        allow_nz_to_nd=allow_nz_to_nd_dense,
    )
    rt_up_w, rt_up_s, rt_dn_w, rt_dn_s, routed_is_nz = _extract_routed_expert_weights(
        mlp,
        num_local_experts=dims.num_local_experts,
        moe_inter_local=dims.moe_inter_local,
        hidden_size=hidden_size,
        expected_dtype=sh_up_w.dtype,
    )
    if sh_dn_s is not None and rt_dn_s is not None and sh_dn_s.dtype != rt_dn_s.dtype:
        raise WelmWeightContractError(
            f"shared_down_scale ({sh_dn_s.dtype}) and routed_down_scale ({rt_dn_s.dtype}) dtypes must match"
        )

    return WelmLayerWeights(
        input_norm_weight=input_norm_w,
        q_weight=q_w,
        q_scale=q_s,
        kv_weight=kv_w,
        kv_scale=kv_s,
        q_gate_weight=q_gate_w,
        k_norm_weight=k_norm_w,
        o_weight=o_w,
        o_scale=o_s,
        output_norm_weight=output_norm_w,
        ffn_norm_weight=ffn_norm_w,
        router_weight=router_w,
        router_bias=router_bias,
        shared_gate_up_weight=sh_up_w,
        shared_gate_up_scale=sh_up_s,
        shared_down_weight=sh_dn_w,
        shared_down_scale=sh_dn_s,
        routed_gate_up_weight=rt_up_w,
        routed_gate_up_scale=rt_up_s,
        routed_down_weight=rt_dn_w,
        routed_down_scale=rt_dn_s,
        routed_is_nz=routed_is_nz,
    )


def reuse_or_align_welm_weights(
    weights: Mapping[str, torch.Tensor | None],
    *,
    copy_fn: Callable[[torch.Tensor], torch.Tensor] = aligned_copy,
) -> dict[str, torch.Tensor | None]:
    """Ensure dense tensors are 512B-aligned and non-overlapping while NEVER copying routed experts."""
    mapped: dict[str, torch.Tensor | None] = {}
    spans: list[tuple[int, int]] = []

    for name, tensor in weights.items():
        if tensor is None:
            mapped[name] = None
            continue
        start = tensor.data_ptr()
        end = start + tensor.numel() * tensor.element_size()
        overlaps = any(start < prev_end and prev_start < end for prev_start, prev_end in spans)

        if name in _ROUTED_EXPERT_WEIGHT_FIELDS:
            if not tensor.is_contiguous():
                raise WelmWeightContractError(f"{name}: routed expert bank must be contiguous")
            if overlaps:
                raise WelmWeightContractError(f"{name}: routed expert bank overlaps another static weight")
            mapped[name] = tensor
            spans.append((start, end))
            continue

        needs_copy = overlaps or (start % 512 != 0) or not tensor.is_contiguous()
        bound = copy_fn(tensor) if needs_copy else tensor
        b_start = bound.data_ptr()
        b_end = b_start + bound.numel() * bound.element_size()
        mapped[name] = bound
        spans.append((b_start, b_end))

    return mapped
