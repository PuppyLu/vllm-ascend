# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Zero-copy W8A8/BF16 weight extraction for DeepSeek-V4 / V4.1-Flash LightningDeepSeekMlaMoe.

Routed expert banks (256 experts in ND or FRACTAL_NZ fmt=29) are strictly
borrowed in place from vLLM's loaded storage and NEVER duplicated or cast.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

from vllm_ascend.models.deepseek_v4.mega_kernel_abi import (
    DSV4_HC_MULT,
    DSV4_HIDDEN_SIZE,
    DSV4_INDEX_HEAD_DIM,
    DSV4_INDEX_N_HEADS,
    DSV4_KV_LORA_RANK,
    DSV4_MOE_INTER_SIZE,
    DSV4_NUM_HEADS,
    DSV4_NUM_ROUTED_EXPERTS,
    DSV4_Q_LORA_RANK,
    DSV4_QK_NOPE_HEAD_DIM,
    DSV4_QK_ROPE_HEAD_DIM,
    DSV4_SHARED_INTER_SIZE,
    DSV4_V_HEAD_DIM,
    aligned_copy,
    dsv4_local_dims,
)

_FORMAT_ND_VALUES = (0, 2)
_FORMAT_FRACTAL_NZ = 29
_ROUTED_EXPERT_WEIGHT_FIELDS = frozenset(("routed_gate_up_weight", "routed_down_weight"))


class DeepSeekV4WeightContractError(ValueError):
    """Raised when a DeepSeek-V4 / V4.1 layer's weights violate the LightningDeepSeekMlaMoe ABI."""


def _tensor_npu_format(tensor: torch.Tensor) -> int:
    """Return CANN storage format code (2=ND on CPU; torch_npu.get_npu_format on NPU)."""
    if tensor.device.type != "npu":
        override = getattr(tensor, "_dsv4_npu_format_override", None)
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
                raise DeepSeekV4WeightContractError(f"{label}: unsupported device {val.device}")
            return val.detach() if val.requires_grad else val
    raise DeepSeekV4WeightContractError(f"missing tensor {label} (tried {attr_names})")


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
            raise DeepSeekV4WeightContractError(f"{name}: failed to cast NPU format {fmt} to ND")
        return converted
    raise DeepSeekV4WeightContractError(f"{name}: expected ND format, got format {fmt}")


def _extract_norm_weight(
    module: Any,
    name: str,
    expected_dim: int,
    *,
    expected_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    if module is None:
        raise DeepSeekV4WeightContractError(f"missing norm module {name}")
    weight = _require_tensor(module, "weight", label=f"{name}.weight").reshape(-1)
    if weight.numel() != expected_dim:
        raise DeepSeekV4WeightContractError(f"{name}.weight: expected length {expected_dim}, got {weight.numel()}")
    if weight.dtype != expected_dtype:
        raise DeepSeekV4WeightContractError(f"{name}.weight: expected {expected_dtype}, got {weight.dtype}")
    return weight.contiguous()


def _extract_linear_weight_and_scale(
    module: Any,
    name: str,
    expected_shape: tuple[int, int],
    *,
    allow_nz_to_nd: bool,
    allowed_dtypes: tuple[torch.dtype, ...] = (torch.int8, torch.bfloat16),
    allowed_scale_dtypes: tuple[torch.dtype, ...] = (torch.float32, torch.bfloat16),
) -> tuple[torch.Tensor, torch.Tensor | None]:
    weight = _ensure_nd_dense(
        _require_tensor(module, "weight", label=f"{name}.weight"),
        name,
        allow_nz_to_nd=allow_nz_to_nd,
    )
    if tuple(weight.shape) != expected_shape:
        raise DeepSeekV4WeightContractError(
            f"{name}.weight: expected shape {expected_shape}, got {tuple(weight.shape)}"
        )
    if weight.dtype not in allowed_dtypes:
        raise DeepSeekV4WeightContractError(f"{name}.weight: expected {allowed_dtypes}, got {weight.dtype}")
    weight = weight.contiguous()
    if weight.dtype == torch.bfloat16:
        return weight, None

    scale = _optional_tensor(module, "weight_scale", "scale", "deq_scale")
    if scale is None:
        raise DeepSeekV4WeightContractError(f"{name}: INT8 weight requires per-channel weight_scale")
    scale = scale.reshape(-1)
    if scale.numel() != expected_shape[0]:
        raise DeepSeekV4WeightContractError(
            f"{name}.weight_scale: expected {expected_shape[0]} channels, got {scale.numel()}"
        )
    if scale.dtype not in allowed_scale_dtypes:
        raise DeepSeekV4WeightContractError(f"{name}.weight_scale: unsupported dtype {scale.dtype}")
    return weight, scale.contiguous()


def _extract_mhc_params(
    layer: Any,
    *,
    enable_mhc: int,
    hc_mult: int,
    hidden_size: int,
) -> tuple[
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
]:
    """Extract FP32 Sinkhorn mHC parameters (or all None when enable_mhc == 0)."""
    if enable_mhc == 0:
        return None, None, None, None, None, None

    mix_hc = (2 + hc_mult) * hc_mult
    hc_dim = hc_mult * hidden_size

    def _get_fp32(attr_primary: str, attr_alt: str, expected_shape: tuple[int, ...]) -> torch.Tensor:
        tensor = _require_tensor(layer, attr_primary, attr_alt, label=attr_primary)
        if tensor.dtype != torch.float32:
            raise DeepSeekV4WeightContractError(f"{attr_primary}: mHC parameter must be FP32, got {tensor.dtype}")
        if tuple(tensor.shape) != expected_shape:
            raise DeepSeekV4WeightContractError(
                f"{attr_primary}: expected shape {expected_shape}, got {tuple(tensor.shape)}"
            )
        return tensor.contiguous()

    return (
        _get_fp32("hc_attn_fn", "attn_hc_fn", (mix_hc, hc_dim)),
        _get_fp32("hc_attn_scale", "attn_hc_scale", (3,)),
        _get_fp32("hc_attn_base", "attn_hc_base", (mix_hc,)),
        _get_fp32("hc_ffn_fn", "ffn_hc_fn", (mix_hc, hc_dim)),
        _get_fp32("hc_ffn_scale", "ffn_hc_scale", (3,)),
        _get_fp32("hc_ffn_base", "ffn_hc_base", (mix_hc,)),
    )


def _extract_qkv_a_weight_and_scale(
    attn: Any,
    *,
    q_lora_rank: int,
    kv_lora_rank: int,
    qk_rope_head_dim: int,
    hidden_size: int,
    allow_nz_to_nd: bool,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Extract fused W_DQ + W_DKV ([q_lora + kv_lora + rope, H]) or fuse separate wq_a/wkv_a."""
    total_rows = q_lora_rank + kv_lora_rank + qk_rope_head_dim
    fused_mod = getattr(attn, "fused_qkv_a_proj", None) or getattr(attn, "qkv_a_proj", None)
    if fused_mod is not None:
        return _extract_linear_weight_and_scale(
            fused_mod,
            "self_attn.qkv_a_proj",
            (total_rows, hidden_size),
            allow_nz_to_nd=allow_nz_to_nd,
        )

    q_a_mod = getattr(attn, "q_a_proj", None) or getattr(attn, "wq_a", None)
    kv_a_mod = getattr(attn, "kv_a_proj_with_mqa", None) or getattr(attn, "wkv_a", None) or getattr(attn, "wkv", None)
    if q_a_mod is None or kv_a_mod is None:
        raise DeepSeekV4WeightContractError("self_attn missing qkv_a_proj or (wq_a + kv_a_proj_with_mqa/wkv_a)")

    q_w, q_s = _extract_linear_weight_and_scale(
        q_a_mod, "self_attn.wq_a", (q_lora_rank, hidden_size), allow_nz_to_nd=allow_nz_to_nd
    )
    kv_w, kv_s = _extract_linear_weight_and_scale(
        kv_a_mod,
        "self_attn.kv_a_proj",
        (kv_lora_rank + qk_rope_head_dim, hidden_size),
        allow_nz_to_nd=allow_nz_to_nd,
    )
    if q_w.dtype != kv_w.dtype:
        raise DeepSeekV4WeightContractError(f"wq_a ({q_w.dtype}) and kv_a_proj ({kv_w.dtype}) dtypes must match")
    fused_w = torch.cat([q_w, kv_w], dim=0).contiguous()
    if q_s is None and kv_s is None:
        return fused_w, None
    if q_s is None or kv_s is None or q_s.dtype != kv_s.dtype:
        raise DeepSeekV4WeightContractError("wq_a and kv_a_proj scales must both exist with matching dtypes")
    return fused_w, torch.cat([q_s, kv_s], dim=0).contiguous()


def _extract_w_uk_and_w_uv(
    attn: Any,
    *,
    num_local_heads: int,
    qk_nope_head_dim: int,
    kv_lora_rank: int,
    v_head_dim: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Extract absorbed MLA W_UK ([N_loc, nope, kv_lora]) and W_UV ([N_loc, kv_lora, v_dim]) BF16."""
    w_uk = _optional_tensor(attn, "w_uk", "W_UK")
    w_uv = _optional_tensor(attn, "w_uv", "W_UV")
    if w_uk is None or w_uv is None:
        mla_inner = getattr(attn, "mla_attn", None)
        if mla_inner is not None:
            if w_uk is None:
                w_uk = _optional_tensor(mla_inner, "w_uk", "W_UK")
                if w_uk is None:
                    w_uk_t = _optional_tensor(mla_inner, "W_UK_T")
                    if w_uk_t is not None and w_uk_t.ndim == 3:
                        w_uk = w_uk_t.transpose(1, 2).contiguous()
            if w_uv is None:
                w_uv = _optional_tensor(mla_inner, "w_uv", "W_UV")

    if w_uk is None or w_uv is None:
        kv_b = getattr(attn, "kv_b_proj", None)
        if kv_b is not None:
            kv_b_w = _require_tensor(kv_b, "weight", label="self_attn.kv_b_proj.weight")
            expected_kv_b = (num_local_heads * (qk_nope_head_dim + v_head_dim), kv_lora_rank)
            if tuple(kv_b_w.shape) != expected_kv_b or kv_b_w.dtype != torch.bfloat16:
                raise DeepSeekV4WeightContractError(
                    f"self_attn.kv_b_proj.weight expected BF16 {expected_kv_b}, "
                    f"got {kv_b_w.dtype} {tuple(kv_b_w.shape)}"
                )
            reshaped = kv_b_w.view(num_local_heads, qk_nope_head_dim + v_head_dim, kv_lora_rank)
            w_uk = reshaped[:, :qk_nope_head_dim, :].contiguous()
            w_uv = reshaped[:, qk_nope_head_dim:, :].transpose(1, 2).contiguous()

    if w_uk is None or w_uv is None:
        raise DeepSeekV4WeightContractError("self_attn missing w_uk/w_uv (or kv_b_proj)")
    expected_uk = (num_local_heads, qk_nope_head_dim, kv_lora_rank)
    expected_uv = (num_local_heads, kv_lora_rank, v_head_dim)
    if tuple(w_uk.shape) != expected_uk or w_uk.dtype != torch.bfloat16:
        raise DeepSeekV4WeightContractError(f"w_uk expected BF16 {expected_uk}, got {w_uk.dtype} {tuple(w_uk.shape)}")
    if tuple(w_uv.shape) != expected_uv or w_uv.dtype != torch.bfloat16:
        raise DeepSeekV4WeightContractError(f"w_uv expected BF16 {expected_uv}, got {w_uv.dtype} {tuple(w_uv.shape)}")
    return w_uk.contiguous(), w_uv.contiguous()


def _extract_indexer_weights(
    attn: Any,
    *,
    enable_indexer: int,
    q_lora_rank: int,
    hidden_size: int,
    index_n_heads: int,
    index_head_dim: int,
    allow_nz_to_nd: bool,
) -> tuple[
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
]:
    """Extract Sparse Lightning Indexer weights (or all None when enable_indexer == 0)."""
    if enable_indexer == 0:
        return None, None, None, None, None

    indexer = getattr(attn, "indexer", None)
    if indexer is None:
        raise DeepSeekV4WeightContractError("self_attn missing indexer module when enable_indexer=1")

    wq_b_mod = getattr(indexer, "wq_b", None)
    if wq_b_mod is None:
        raise DeepSeekV4WeightContractError("self_attn.indexer missing wq_b module")
    idx_wq_b_w, idx_wq_b_s = _extract_linear_weight_and_scale(
        wq_b_mod,
        "self_attn.indexer.wq_b",
        (index_n_heads * index_head_dim, q_lora_rank),
        allow_nz_to_nd=allow_nz_to_nd,
    )

    wk_mod = getattr(indexer, "wk", None) or getattr(indexer, "wkv", None)
    if wk_mod is None:
        comp = getattr(indexer, "compressor", None)
        wk_mod = getattr(comp, "wkv", None) if comp is not None else None
    if wk_mod is None:
        raise DeepSeekV4WeightContractError("self_attn.indexer missing wk/wkv module")
    idx_wk_w, _ = _extract_linear_weight_and_scale(
        wk_mod,
        "self_attn.indexer.wk",
        (index_head_dim, hidden_size),
        allow_nz_to_nd=allow_nz_to_nd,
        allowed_dtypes=(torch.bfloat16,),
    )

    k_norm_mod = getattr(indexer, "k_norm", None) or getattr(indexer, "norm", None)
    if k_norm_mod is None:
        comp = getattr(indexer, "compressor", None)
        k_norm_mod = getattr(comp, "norm", None) if comp is not None else None
    idx_k_norm_w = _extract_norm_weight(
        k_norm_mod,
        "self_attn.indexer.k_norm",
        index_head_dim,
        expected_dtype=torch.float32,
    )

    weights_proj_mod = getattr(indexer, "weights_proj", None)
    if weights_proj_mod is None:
        raise DeepSeekV4WeightContractError("self_attn.indexer missing weights_proj module")
    idx_weights_proj_w, _ = _extract_linear_weight_and_scale(
        weights_proj_mod,
        "self_attn.indexer.weights_proj",
        (index_n_heads, hidden_size),
        allow_nz_to_nd=allow_nz_to_nd,
        allowed_dtypes=(torch.bfloat16,),
    )
    return idx_wq_b_w, idx_wq_b_s, idx_wk_w, idx_k_norm_w, idx_weights_proj_w


def _extract_shared_expert_weights(
    mlp: Any,
    *,
    shared_inter_local: int,
    hidden_size: int,
    allow_nz_to_nd: bool,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor, torch.Tensor | None]:
    shared = getattr(mlp, "shared_experts", None) or getattr(mlp, "shared_expert", None)
    if shared is None:
        raise DeepSeekV4WeightContractError("mlp missing shared_experts module")

    gate_up = getattr(shared, "gate_up_proj", None)
    if gate_up is not None:
        up_w, up_s = _extract_linear_weight_and_scale(
            gate_up,
            "mlp.shared_experts.gate_up_proj",
            (2 * shared_inter_local, hidden_size),
            allow_nz_to_nd=allow_nz_to_nd,
            allowed_scale_dtypes=(torch.float32,),
        )
    else:
        gate = getattr(shared, "gate_proj", None)
        up = getattr(shared, "up_proj", None)
        if gate is None or up is None:
            raise DeepSeekV4WeightContractError("mlp.shared_experts missing gate_up_proj or (gate_proj, up_proj)")
        g_w, g_s = _extract_linear_weight_and_scale(
            gate,
            "mlp.shared_experts.gate_proj",
            (shared_inter_local, hidden_size),
            allow_nz_to_nd=allow_nz_to_nd,
            allowed_scale_dtypes=(torch.float32,),
        )
        u_w, u_s = _extract_linear_weight_and_scale(
            up,
            "mlp.shared_experts.up_proj",
            (shared_inter_local, hidden_size),
            allow_nz_to_nd=allow_nz_to_nd,
            allowed_scale_dtypes=(torch.float32,),
        )
        if g_w.dtype != u_w.dtype:
            raise DeepSeekV4WeightContractError("shared_experts gate_proj and up_proj dtypes must match")
        up_w = torch.cat([g_w, u_w], dim=0).contiguous()
        if g_s is not None and u_s is not None:
            up_s = torch.cat([g_s, u_s], dim=0).contiguous()
        elif g_s is None and u_s is None:
            up_s = None
        else:
            raise DeepSeekV4WeightContractError("shared_experts gate_proj and up_proj scales must match")

    down = getattr(shared, "down_proj", None)
    if down is None:
        raise DeepSeekV4WeightContractError("mlp.shared_experts missing down_proj")
    down_w, down_s = _extract_linear_weight_and_scale(
        down,
        "mlp.shared_experts.down_proj",
        (hidden_size, shared_inter_local),
        allow_nz_to_nd=allow_nz_to_nd,
        allowed_scale_dtypes=(torch.float32, torch.bfloat16),
    )
    if up_w.dtype != down_w.dtype:
        raise DeepSeekV4WeightContractError(
            f"shared_experts gate_up ({up_w.dtype}) and down ({down_w.dtype}) dtypes must match"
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
        raise DeepSeekV4WeightContractError(f"{name}: expected shape {expected_shape}, got {tuple(tensor.shape)}")
    if tensor.dtype != expected_dtype or expected_dtype not in (torch.int8, torch.bfloat16):
        raise DeepSeekV4WeightContractError(f"{name}: expected {expected_dtype} (INT8/BF16), got {tensor.dtype}")
    if not tensor.is_contiguous():
        raise DeepSeekV4WeightContractError(f"{name}: routed expert bank must be contiguous for zero-copy borrow")
    fmt = _tensor_npu_format(tensor)
    if fmt not in (*_FORMAT_ND_VALUES, _FORMAT_FRACTAL_NZ):
        raise DeepSeekV4WeightContractError(f"{name}: unsupported routed expert NPU format {fmt}")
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
        raise DeepSeekV4WeightContractError("mlp missing experts / routed_experts module")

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
        raise DeepSeekV4WeightContractError(
            "routed_gate_up_weight and routed_down_weight must both be ND or both FRACTAL_NZ"
        )

    if expected_dtype == torch.bfloat16:
        return up_w, None, down_w, None, up_fmt == _FORMAT_FRACTAL_NZ

    up_scale = _optional_tensor(routed, "w13_weight_scale", "gate_up_scale")
    down_scale = _optional_tensor(routed, "w2_weight_scale", "down_scale")
    if up_scale is None or down_scale is None:
        raise DeepSeekV4WeightContractError("INT8 routed experts require w13_weight_scale and w2_weight_scale")
    if tuple(up_scale.shape) != (num_local_experts, 2 * moe_inter_local) or up_scale.dtype != torch.float32:
        raise DeepSeekV4WeightContractError(
            f"routed_gate_up_scale must be FP32 {(num_local_experts, 2 * moe_inter_local)}, "
            f"got {up_scale.dtype} {tuple(up_scale.shape)}"
        )
    if tuple(down_scale.shape) != (num_local_experts, hidden_size) or down_scale.dtype not in (
        torch.float32,
        torch.bfloat16,
    ):
        raise DeepSeekV4WeightContractError(
            f"routed_down_scale must be FP32/BF16 {(num_local_experts, hidden_size)}, "
            f"got {down_scale.dtype} {tuple(down_scale.shape)}"
        )
    return up_w, up_scale.contiguous(), down_w, down_scale.contiguous(), up_fmt == _FORMAT_FRACTAL_NZ


@dataclass(frozen=True)
class DeepSeekV4LayerWeights:
    """Extracted static weights for one DeepSeek-V4 / V4.1-Flash LightningDeepSeekMlaMoe layer."""

    attn_hc_fn: torch.Tensor | None
    attn_hc_scale: torch.Tensor | None
    attn_hc_base: torch.Tensor | None
    input_norm_weight: torch.Tensor
    qkv_a_weight: torch.Tensor
    qkv_a_scale: torch.Tensor | None
    q_a_norm_weight: torch.Tensor
    kv_a_norm_weight: torch.Tensor
    q_b_weight: torch.Tensor
    q_b_scale: torch.Tensor | None
    w_uk: torch.Tensor
    w_uv: torch.Tensor
    o_weight: torch.Tensor
    o_scale: torch.Tensor | None
    attn_sink: torch.Tensor | None
    idx_wq_b_weight: torch.Tensor | None
    idx_wq_b_scale: torch.Tensor | None
    idx_wk_weight: torch.Tensor | None
    idx_k_norm_weight: torch.Tensor | None
    idx_weights_proj: torch.Tensor | None
    ffn_hc_fn: torch.Tensor | None
    ffn_hc_scale: torch.Tensor | None
    ffn_hc_base: torch.Tensor | None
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
        return self.qkv_a_weight.dtype == torch.int8

    def as_input_dict(self) -> dict[str, torch.Tensor | None]:
        """Return the 34 static weight entries keyed by exact LightningDeepSeekMlaMoe ABI names."""
        return {
            "attn_hc_fn": self.attn_hc_fn,
            "attn_hc_scale": self.attn_hc_scale,
            "attn_hc_base": self.attn_hc_base,
            "input_norm_weight": self.input_norm_weight,
            "qkv_a_weight": self.qkv_a_weight,
            "qkv_a_scale": self.qkv_a_scale,
            "q_a_norm_weight": self.q_a_norm_weight,
            "kv_a_norm_weight": self.kv_a_norm_weight,
            "q_b_weight": self.q_b_weight,
            "q_b_scale": self.q_b_scale,
            "w_uk": self.w_uk,
            "w_uv": self.w_uv,
            "o_weight": self.o_weight,
            "o_scale": self.o_scale,
            "attn_sink": self.attn_sink,
            "idx_wq_b_weight": self.idx_wq_b_weight,
            "idx_wq_b_scale": self.idx_wq_b_scale,
            "idx_wk_weight": self.idx_wk_weight,
            "idx_k_norm_weight": self.idx_k_norm_weight,
            "idx_weights_proj": self.idx_weights_proj,
            "ffn_hc_fn": self.ffn_hc_fn,
            "ffn_hc_scale": self.ffn_hc_scale,
            "ffn_hc_base": self.ffn_hc_base,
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


def extract_dsv4_layer_weights(
    layer: Any,
    *,
    tp_world_size: int,
    tp_rank: int = 0,
    ep_world_size: int = 1,
    moe_mode: int = 1,
    enable_mhc: int = 1,
    hc_mult: int = DSV4_HC_MULT,
    enable_indexer: int = 1,
    hidden_size: int = DSV4_HIDDEN_SIZE,
    num_heads: int = DSV4_NUM_HEADS,
    q_lora_rank: int = DSV4_Q_LORA_RANK,
    kv_lora_rank: int = DSV4_KV_LORA_RANK,
    qk_nope_head_dim: int = DSV4_QK_NOPE_HEAD_DIM,
    qk_rope_head_dim: int = DSV4_QK_ROPE_HEAD_DIM,
    v_head_dim: int = DSV4_V_HEAD_DIM,
    index_n_heads: int = DSV4_INDEX_N_HEADS,
    index_head_dim: int = DSV4_INDEX_HEAD_DIM,
    num_routed_experts: int = DSV4_NUM_ROUTED_EXPERTS,
    shared_inter_size: int = DSV4_SHARED_INTER_SIZE,
    moe_inter_size: int = DSV4_MOE_INTER_SIZE,
    allow_nz_to_nd_dense: bool = False,
) -> DeepSeekV4LayerWeights:
    """Bind DeepSeek-V4 / V4.1-Flash layer weights into LightningDeepSeekMlaMoe tensors (zero routed-expert copies)."""
    dims = dsv4_local_dims(
        tp_world_size,
        tp_rank=tp_rank,
        ep_world_size=ep_world_size,
        moe_mode=moe_mode,
        num_heads=num_heads,
        q_lora_rank=q_lora_rank,
        kv_lora_rank=kv_lora_rank,
        qk_rope_head_dim=qk_rope_head_dim,
        num_routed_experts=num_routed_experts,
        shared_inter_size=shared_inter_size,
        moe_inter_size=moe_inter_size,
        enable_mhc=enable_mhc,
        hc_mult=hc_mult,
    )
    attn = getattr(layer, "self_attn", None)
    mlp = getattr(layer, "mlp", None)
    if attn is None or mlp is None:
        raise DeepSeekV4WeightContractError("DeepSeek-V4 decoder layer must expose self_attn and mlp modules")

    # 1. mHC Sinkhorn parameters (optional when enable_mhc == 0).
    attn_hc_fn, attn_hc_scale, attn_hc_base, ffn_hc_fn, ffn_hc_scale, ffn_hc_base = _extract_mhc_params(
        layer, enable_mhc=enable_mhc, hc_mult=hc_mult, hidden_size=hidden_size
    )

    # 2. Pre-attention and post-attention RMSNorm weights.
    input_norm_w = _extract_norm_weight(
        getattr(layer, "input_layernorm", None), "input_layernorm", hidden_size, expected_dtype=torch.bfloat16
    )
    ffn_norm_w = _extract_norm_weight(
        getattr(layer, "post_attention_layernorm", None),
        "post_attention_layernorm",
        hidden_size,
        expected_dtype=torch.bfloat16,
    )

    # 3. MLA projections (W_DQ + W_DKV, Q/KV norms, W_UQ, W_UK, W_UV, W_O, optional attn_sink).
    qkv_a_w, qkv_a_s = _extract_qkv_a_weight_and_scale(
        attn,
        q_lora_rank=q_lora_rank,
        kv_lora_rank=kv_lora_rank,
        qk_rope_head_dim=qk_rope_head_dim,
        hidden_size=hidden_size,
        allow_nz_to_nd=allow_nz_to_nd_dense,
    )
    q_a_norm_w = _extract_norm_weight(
        getattr(attn, "q_a_layernorm", None) or getattr(attn, "q_norm", None),
        "self_attn.q_a_layernorm",
        q_lora_rank,
        expected_dtype=torch.bfloat16,
    )
    kv_a_norm_w = _extract_norm_weight(
        getattr(attn, "kv_a_layernorm", None) or getattr(attn, "kv_norm", None),
        "self_attn.kv_a_layernorm",
        kv_lora_rank,
        expected_dtype=torch.bfloat16,
    )
    q_b_mod = getattr(attn, "q_b_proj", None) or getattr(attn, "wq_b", None)
    if q_b_mod is None:
        raise DeepSeekV4WeightContractError("self_attn missing q_b_proj / wq_b module")
    q_b_w, q_b_s = _extract_linear_weight_and_scale(
        q_b_mod,
        "self_attn.q_b_proj",
        (dims.num_local_heads * (qk_nope_head_dim + qk_rope_head_dim), q_lora_rank),
        allow_nz_to_nd=allow_nz_to_nd_dense,
    )
    w_uk, w_uv = _extract_w_uk_and_w_uv(
        attn,
        num_local_heads=dims.num_local_heads,
        qk_nope_head_dim=qk_nope_head_dim,
        kv_lora_rank=kv_lora_rank,
        v_head_dim=v_head_dim,
    )
    o_mod = getattr(attn, "o_proj", None) or getattr(attn, "wo", None)
    if o_mod is None:
        raise DeepSeekV4WeightContractError("self_attn missing o_proj / wo module")
    o_w, o_s = _extract_linear_weight_and_scale(
        o_mod,
        "self_attn.o_proj",
        (hidden_size, dims.num_local_heads * v_head_dim),
        allow_nz_to_nd=allow_nz_to_nd_dense,
    )
    if qkv_a_w.dtype != q_b_w.dtype or qkv_a_w.dtype != o_w.dtype:
        raise DeepSeekV4WeightContractError(
            f"MLA projection dtypes must match across qkv_a ({qkv_a_w.dtype}), q_b ({q_b_w.dtype}), o ({o_w.dtype})"
        )

    attn_sink = _optional_tensor(attn, "attn_sink")
    if attn_sink is not None:
        attn_sink = attn_sink.reshape(-1)
        if attn_sink.numel() != dims.num_local_heads or attn_sink.dtype != torch.float32:
            raise DeepSeekV4WeightContractError(
                f"self_attn.attn_sink must be FP32 ({dims.num_local_heads},), "
                f"got {attn_sink.dtype} {tuple(attn_sink.shape)}"
            )
        attn_sink = attn_sink.contiguous()

    # 4. Sparse Lightning Indexer weights (optional when enable_indexer == 0).
    idx_wq_b_w, idx_wq_b_s, idx_wk_w, idx_k_norm_w, idx_weights_proj_w = _extract_indexer_weights(
        attn,
        enable_indexer=enable_indexer,
        q_lora_rank=q_lora_rank,
        hidden_size=hidden_size,
        index_n_heads=index_n_heads,
        index_head_dim=index_head_dim,
        allow_nz_to_nd=allow_nz_to_nd_dense,
    )

    # 5. Group-limited sigmoid router + optional loss-free bias.
    gate = getattr(mlp, "gate", None)
    if gate is None:
        raise DeepSeekV4WeightContractError("mlp missing gate module")
    router_w, _ = _extract_linear_weight_and_scale(
        gate,
        "mlp.gate",
        (num_routed_experts, hidden_size),
        allow_nz_to_nd=allow_nz_to_nd_dense,
        allowed_dtypes=(torch.bfloat16,),
    )
    router_bias = _optional_tensor(gate, "e_score_correction_bias", "bias")
    if router_bias is not None:
        router_bias = router_bias.reshape(-1)
        if router_bias.numel() != num_routed_experts or router_bias.dtype != torch.float32:
            raise DeepSeekV4WeightContractError(
                f"mlp.gate.e_score_correction_bias must be FP32 ({num_routed_experts},), "
                f"got {router_bias.dtype} {tuple(router_bias.shape)}"
            )
        router_bias = router_bias.contiguous()

    # 6. Shared expert and zero-copy 256E routed expert banks.
    shared_up_w, shared_up_s, shared_down_w, shared_down_s = _extract_shared_expert_weights(
        mlp,
        shared_inter_local=dims.shared_inter_local,
        hidden_size=hidden_size,
        allow_nz_to_nd=allow_nz_to_nd_dense,
    )
    routed_up_w, routed_up_s, routed_down_w, routed_down_s, routed_is_nz = _extract_routed_expert_weights(
        mlp,
        num_local_experts=dims.num_local_experts,
        moe_inter_local=dims.moe_inter_local,
        hidden_size=hidden_size,
        expected_dtype=shared_up_w.dtype,
    )

    return DeepSeekV4LayerWeights(
        attn_hc_fn=attn_hc_fn,
        attn_hc_scale=attn_hc_scale,
        attn_hc_base=attn_hc_base,
        input_norm_weight=input_norm_w,
        qkv_a_weight=qkv_a_w,
        qkv_a_scale=qkv_a_s,
        q_a_norm_weight=q_a_norm_w,
        kv_a_norm_weight=kv_a_norm_w,
        q_b_weight=q_b_w,
        q_b_scale=q_b_s,
        w_uk=w_uk,
        w_uv=w_uv,
        o_weight=o_w,
        o_scale=o_s,
        attn_sink=attn_sink,
        idx_wq_b_weight=idx_wq_b_w,
        idx_wq_b_scale=idx_wq_b_s,
        idx_wk_weight=idx_wk_w,
        idx_k_norm_weight=idx_k_norm_w,
        idx_weights_proj=idx_weights_proj_w,
        ffn_hc_fn=ffn_hc_fn,
        ffn_hc_scale=ffn_hc_scale,
        ffn_hc_base=ffn_hc_base,
        ffn_norm_weight=ffn_norm_w,
        router_weight=router_w,
        router_bias=router_bias,
        shared_gate_up_weight=shared_up_w,
        shared_gate_up_scale=shared_up_s,
        shared_down_weight=shared_down_w,
        shared_down_scale=shared_down_s,
        routed_gate_up_weight=routed_up_w,
        routed_gate_up_scale=routed_up_s,
        routed_down_weight=routed_down_w,
        routed_down_scale=routed_down_s,
        routed_is_nz=routed_is_nz,
    )


def reuse_or_align_dsv4_weights(weights: DeepSeekV4LayerWeights) -> DeepSeekV4LayerWeights:
    """Align unaligned dense weights to 512B while strictly borrowing routed expert banks in place."""
    updated: dict[str, Any] = {}
    for field_name, val in weights.as_input_dict().items():
        if (
            val is None
            or field_name in _ROUTED_EXPERT_WEIGHT_FIELDS
            or (val.is_contiguous() and (val.data_ptr() % 512) == 0)
        ):
            updated[field_name] = val
        else:
            updated[field_name] = aligned_copy(val)
    return DeepSeekV4LayerWeights(**updated, routed_is_nz=weights.routed_is_nz)
