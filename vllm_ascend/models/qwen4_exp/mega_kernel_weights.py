# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Zero-copy W8A8/BF16 weight extraction for Qwen4Exp LightningQwen4QsaMoe layers.

Binds directly to AscendQwen4ExpModel modules (AscendTextGatedResidual,
AscendQwen4ExpQSAAttention, AscendQSAIndexer, and sparse MoE layers).
Routed expert banks (ND or FRACTAL_NZ fmt=29) are strictly borrowed in place
from vLLM's loaded storage and NEVER duplicated or cast.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import torch

from vllm_ascend.models.qwen4_exp.mega_kernel_abi import (
    QWEN4_HC_LOWRANK,
    QWEN4_HC_STREAMS,
    QWEN4_HEAD_DIM,
    QWEN4_HIDDEN_SIZE,
    QWEN4_INDEX_HEAD_DIM,
    QWEN4_INDEX_N_HEADS,
    QWEN4_MOE_INTER_SIZE,
    QWEN4_NUM_KV_HEADS,
    QWEN4_NUM_Q_HEADS,
    QWEN4_NUM_ROUTED_EXPERTS,
    QWEN4_SHARED_INTER_SIZE,
    QWEN4_VALID_HC_STREAMS,
    aligned_copy,
    qwen4_local_dims,
)

_FORMAT_ND_VALUES = (0, 2)
_FORMAT_FRACTAL_NZ = 29

_ROUTED_EXPERT_WEIGHT_FIELDS = frozenset(("routed_gate_up_weight", "routed_down_weight"))


class Qwen4WeightContractError(ValueError):
    """Raised when a Qwen4Exp layer's weights violate the LightningQwen4QsaMoe ABI."""


def _tensor_npu_format(tensor: torch.Tensor) -> int:
    """Return CANN storage format code (2=ND on CPU; torch_npu.get_npu_format on NPU)."""
    if tensor.device.type != "npu":
        override = getattr(tensor, "_qwen4_npu_format_override", None)
        return int(override) if override is not None else 2
    import torch_npu

    return int(torch_npu.get_npu_format(tensor))


def is_fractal_nz(tensor: torch.Tensor) -> bool:
    """Return True iff tensor is stored in CANN FRACTAL_NZ format (fmt=29)."""
    return isinstance(tensor, torch.Tensor) and _tensor_npu_format(tensor) == _FORMAT_FRACTAL_NZ


def _require_tensor(obj: Any, *attr_names: str, label: str) -> torch.Tensor:
    if obj is None:
        raise Qwen4WeightContractError(f"missing module for {label}")
    for name in attr_names:
        val = getattr(obj, name, None)
        if isinstance(val, torch.Tensor):
            if val.device.type not in ("npu", "cpu"):
                raise Qwen4WeightContractError(f"{label}: unsupported device {val.device}")
            return val.detach() if val.requires_grad else val
    raise Qwen4WeightContractError(f"missing tensor {label} (tried {attr_names})")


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
            raise Qwen4WeightContractError(f"{name}: failed to cast NPU format {fmt} to ND")
        return converted
    raise Qwen4WeightContractError(f"{name}: expected ND format, got format {fmt}")


def _extract_linear_weight_and_scale(
    module: Any,
    name: str,
    expected_shape: tuple[int, int],
    *,
    allow_nz_to_nd: bool,
    allowed_scale_dtypes: tuple[torch.dtype, ...] = (torch.float32, torch.bfloat16),
) -> tuple[torch.Tensor, torch.Tensor | None]:
    weight = _ensure_nd_dense(
        _require_tensor(module, "weight", label=f"{name}.weight"),
        name,
        allow_nz_to_nd=allow_nz_to_nd,
    )
    if tuple(weight.shape) != expected_shape:
        raise Qwen4WeightContractError(f"{name}.weight: expected shape {expected_shape}, got {tuple(weight.shape)}")
    if weight.dtype not in (torch.int8, torch.bfloat16):
        raise Qwen4WeightContractError(f"{name}.weight: expected INT8 or BF16, got {weight.dtype}")
    weight = weight.contiguous()
    if weight.dtype == torch.bfloat16:
        return weight, None

    scale = _optional_tensor(module, "weight_scale", "scale", "deq_scale")
    if scale is None:
        raise Qwen4WeightContractError(f"{name}: INT8 weight requires per-channel weight_scale")
    scale = scale.reshape(-1)
    if scale.numel() != expected_shape[0]:
        raise Qwen4WeightContractError(
            f"{name}.weight_scale: expected {expected_shape[0]} channels, got {scale.numel()}"
        )
    if scale.dtype not in allowed_scale_dtypes:
        raise Qwen4WeightContractError(f"{name}.weight_scale: unsupported dtype {scale.dtype}")
    return weight, scale.contiguous()


def _extract_bf16_norm(mod: Any, label: str, valid_sizes: tuple[int, ...]) -> torch.Tensor:
    weight = _require_tensor(mod, "weight", label=label)
    if weight.ndim != 1 or weight.numel() not in valid_sizes:
        raise Qwen4WeightContractError(f"{label}: expected 1D length in {valid_sizes}, got {tuple(weight.shape)}")
    if weight.dtype != torch.bfloat16:
        raise Qwen4WeightContractError(f"{label}: expected BF16, got {weight.dtype}")
    return weight.contiguous()


def _extract_hc_block_weights(
    hc_mod: Any,
    fallback_norm_mod: Any,
    *,
    label: str,
    hc_streams: int,
    hc_lowrank: int,
    hidden_size: int,
    allow_nz_to_nd: bool,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    """Extract HyperConnections (AscendTextGatedResidual) or standard hc_streams=1 norm weights."""
    hyper_hidden = hc_streams * hidden_size
    if hc_streams == 1 and hc_mod is None:
        norm_w = _extract_bf16_norm(fallback_norm_mod, f"{label}_norm.weight", (hidden_size,))
        return norm_w, None, None, None

    if hc_mod is None:
        raise Qwen4WeightContractError(f"missing HyperConnections module for {label} (hc_streams={hc_streams})")

    # Norm weight: prefer hc_norm.weight (BF16), fall back to _textgr_gamma converted if needed.
    hc_norm = getattr(hc_mod, "hc_norm", None)
    if hc_norm is not None:
        norm_w = _extract_bf16_norm(hc_norm, f"{label}.hc_norm.weight", (hyper_hidden, hidden_size))
    else:
        raw_gamma = _optional_tensor(hc_mod, "_textgr_gamma", "weight")
        if raw_gamma is None:
            raise Qwen4WeightContractError(f"{label}: missing hc_norm.weight or _textgr_gamma")
        if raw_gamma.ndim != 1 or raw_gamma.numel() not in (hyper_hidden, hidden_size):
            raise Qwen4WeightContractError(f"{label}: invalid hc_norm shape {tuple(raw_gamma.shape)}")
        norm_w = raw_gamma.to(torch.bfloat16).contiguous()

    if hc_streams == 1:
        return norm_w, None, None, None

    # Prefer prepared AscendTextGatedResidual buffers if present; otherwise extract from upstream linears.
    prep_down = _optional_tensor(hc_mod, "_textgr_down")
    prep_up = _optional_tensor(hc_mod, "_textgr_up")
    prep_gate = _optional_tensor(hc_mod, "_textgr_gate")
    if prep_down is not None and prep_up is not None and prep_gate is not None:
        down_w, up_w, inject_w = prep_down, prep_up, prep_gate
    else:
        merged_mod = getattr(hc_mod, "input_mix_weight_down_block_inject", None)
        if merged_mod is not None:
            merged = _ensure_nd_dense(
                _require_tensor(merged_mod, "weight", label=f"{label}.input_mix_weight_down_block_inject.weight"),
                f"{label}.down_block_inject",
                allow_nz_to_nd=allow_nz_to_nd,
            )
            if merged.shape != (hc_lowrank + hc_streams, hyper_hidden):
                raise Qwen4WeightContractError(
                    f"{label}.input_mix_weight_down_block_inject: expected "
                    f"{(hc_lowrank + hc_streams, hyper_hidden)}, got {tuple(merged.shape)}"
                )
            down_w = merged[:hc_lowrank].contiguous()
            inject_w = merged[hc_lowrank : hc_lowrank + hc_streams].contiguous()
        else:
            down_w = _ensure_nd_dense(
                _require_tensor(
                    getattr(hc_mod, "input_mix_weight_down", None),
                    "weight",
                    label=f"{label}.input_mix_weight_down.weight",
                ),
                f"{label}.down",
                allow_nz_to_nd=allow_nz_to_nd,
            )
            inject_w = _ensure_nd_dense(
                _require_tensor(
                    getattr(hc_mod, "block_inject_weight", None) or getattr(hc_mod, "input_mix_weight_inject", None),
                    "weight",
                    label=f"{label}.inject.weight",
                ),
                f"{label}.inject",
                allow_nz_to_nd=allow_nz_to_nd,
            )
        up_w = _ensure_nd_dense(
            _require_tensor(
                getattr(hc_mod, "input_mix_weight_up", None),
                "weight",
                label=f"{label}.input_mix_weight_up.weight",
            ),
            f"{label}.up",
            allow_nz_to_nd=allow_nz_to_nd,
        )

    for sub_name, tensor, exp_shape in (
        ("down", down_w, (hc_lowrank, hyper_hidden)),
        ("up", up_w, (hyper_hidden, hc_lowrank)),
        ("inject", inject_w, (hc_streams, hyper_hidden)),
    ):
        if tensor.dtype != torch.bfloat16 or tuple(tensor.shape) != exp_shape:
            raise Qwen4WeightContractError(
                f"{label}.{sub_name}: expected BF16 {exp_shape}, got {tensor.dtype} {tuple(tensor.shape)}"
            )
    return norm_w, down_w.contiguous(), up_w.contiguous(), inject_w.contiguous()


def _extract_qsa_qkv_gate_weights(
    attn: Any,
    *,
    q_dim: int,
    kv_dim: int,
    hidden_size: int,
    allow_nz_to_nd: bool,
) -> tuple[
    torch.Tensor,
    torch.Tensor | None,
    torch.Tensor,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
]:
    """Extract Q, fused [K; V], and optional attention output gate weights from QSA."""
    qkv_mod = getattr(attn, "qkv_proj", None)
    if qkv_mod is not None:
        raw_w = _ensure_nd_dense(
            _require_tensor(qkv_mod, "weight", label="self_attn.qkv_proj.weight"),
            "self_attn.qkv_proj",
            allow_nz_to_nd=allow_nz_to_nd,
        )
        raw_s = _optional_tensor(qkv_mod, "weight_scale", "scale", "deq_scale")
        if raw_w.dtype not in (torch.int8, torch.bfloat16):
            raise Qwen4WeightContractError(f"self_attn.qkv_proj.weight: unsupported dtype {raw_w.dtype}")
        if raw_w.dtype == torch.int8:
            if raw_s is None:
                raise Qwen4WeightContractError("self_attn.qkv_proj: INT8 weight requires weight_scale")
            raw_s = raw_s.reshape(-1)
            if raw_s.numel() != raw_w.shape[0] or raw_s.dtype not in (torch.float32, torch.bfloat16):
                raise Qwen4WeightContractError(
                    f"self_attn.qkv_proj.weight_scale invalid: {raw_s.dtype} {tuple(raw_s.shape)}"
                )
        else:
            raw_s = None

        rows = int(raw_w.shape[0])
        if raw_w.ndim != 2 or int(raw_w.shape[1]) != hidden_size:
            raise Qwen4WeightContractError(
                f"self_attn.qkv_proj.weight: expected second dim {hidden_size}, got {tuple(raw_w.shape)}"
            )
        # Support [Q; Gate; K; V] (fused QSA with output gate) or [Q; K; V] (ungated).
        if rows == 2 * q_dim + kv_dim:
            q_w = raw_w[:q_dim].contiguous()
            gate_w: torch.Tensor | None = raw_w[q_dim : 2 * q_dim].contiguous()
            kv_w = raw_w[2 * q_dim : 2 * q_dim + kv_dim].contiguous()
            if raw_s is not None:
                q_s = raw_s[:q_dim].contiguous()
                gate_s: torch.Tensor | None = raw_s[q_dim : 2 * q_dim].contiguous()
                kv_s = raw_s[2 * q_dim : 2 * q_dim + kv_dim].contiguous()
            else:
                q_s = gate_s = kv_s = None
            return q_w, q_s, kv_w, kv_s, gate_w, gate_s
        if rows == q_dim + kv_dim:
            q_w = raw_w[:q_dim].contiguous()
            kv_w = raw_w[q_dim : q_dim + kv_dim].contiguous()
            if raw_s is not None:
                q_s = raw_s[:q_dim].contiguous()
                kv_s = raw_s[q_dim : q_dim + kv_dim].contiguous()
            else:
                q_s = kv_s = None
            gate_mod = getattr(attn, "attn_gate_proj", None) or getattr(attn, "gate_proj", None)
            if gate_mod is not None:
                gate_w, gate_s = _extract_linear_weight_and_scale(
                    gate_mod, "self_attn.attn_gate_proj", (q_dim, hidden_size), allow_nz_to_nd=allow_nz_to_nd
                )
            else:
                gate_w = gate_s = None
            return q_w, q_s, kv_w, kv_s, gate_w, gate_s
        raise Qwen4WeightContractError(
            f"self_attn.qkv_proj.weight rows={rows} must match q+kv={q_dim + kv_dim} or 2*q+kv={2 * q_dim + kv_dim}"
        )

    # Separate projection modules: q_proj + (kv_proj or k_proj/v_proj) + optional attn_gate_proj.
    q_w, q_s = _extract_linear_weight_and_scale(
        getattr(attn, "q_proj", None), "self_attn.q_proj", (q_dim, hidden_size), allow_nz_to_nd=allow_nz_to_nd
    )
    kv_mod = getattr(attn, "kv_proj", None)
    if kv_mod is not None:
        kv_w, kv_s = _extract_linear_weight_and_scale(
            kv_mod, "self_attn.kv_proj", (kv_dim, hidden_size), allow_nz_to_nd=allow_nz_to_nd
        )
    else:
        half_kv = kv_dim // 2
        k_w, k_s = _extract_linear_weight_and_scale(
            getattr(attn, "k_proj", None), "self_attn.k_proj", (half_kv, hidden_size), allow_nz_to_nd=allow_nz_to_nd
        )
        v_w, v_s = _extract_linear_weight_and_scale(
            getattr(attn, "v_proj", None), "self_attn.v_proj", (half_kv, hidden_size), allow_nz_to_nd=allow_nz_to_nd
        )
        if k_w.dtype != v_w.dtype:
            raise Qwen4WeightContractError(f"k_proj ({k_w.dtype}) and v_proj ({v_w.dtype}) dtypes must match")
        kv_w = torch.cat([k_w, v_w], dim=0).contiguous()
        if k_s is None and v_s is None:
            kv_s = None
        elif k_s is not None and v_s is not None and k_s.dtype == v_s.dtype:
            kv_s = torch.cat([k_s, v_s], dim=0).contiguous()
        else:
            raise Qwen4WeightContractError("k_proj and v_proj scales must both exist with matching dtypes")

    gate_mod = getattr(attn, "attn_gate_proj", None) or getattr(attn, "gate_proj", None)
    if gate_mod is not None:
        gate_w, gate_s = _extract_linear_weight_and_scale(
            gate_mod, "self_attn.attn_gate_proj", (q_dim, hidden_size), allow_nz_to_nd=allow_nz_to_nd
        )
    else:
        gate_w = gate_s = None
    return q_w, q_s, kv_w, kv_s, gate_w, gate_s


def _extract_indexer_weights(
    attn: Any,
    *,
    indexer_mode: int,
    index_n_heads: int,
    index_head_dim: int,
    hidden_size: int,
    allow_nz_to_nd: bool,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    """Extract Lightning Indexer V2 projection and Q/K norm weights."""
    indexer = getattr(attn, "indexer", None)
    if indexer is None:
        if indexer_mode == 1:
            raise Qwen4WeightContractError("self_attn missing indexer module required for indexer_mode=1")
        return None, None, None

    qk_mod = getattr(indexer, "index_qk_proj", None) or getattr(indexer, "qk_proj", None)
    qk_w = _ensure_nd_dense(
        _require_tensor(qk_mod, "weight", label="self_attn.indexer.index_qk_proj.weight"),
        "self_attn.indexer.index_qk_proj",
        allow_nz_to_nd=allow_nz_to_nd,
    )
    expected_qk = ((index_n_heads + 1) * index_head_dim, hidden_size)
    if qk_w.dtype != torch.bfloat16 or tuple(qk_w.shape) != expected_qk:
        raise Qwen4WeightContractError(
            f"self_attn.indexer.index_qk_proj.weight: expected BF16 {expected_qk}, got {qk_w.dtype} {tuple(qk_w.shape)}"
        )

    q_norm_mod = getattr(indexer, "q_layernorm", None) or getattr(indexer, "q_norm", None)
    k_norm_mod = getattr(indexer, "k_layernorm", None) or getattr(indexer, "k_norm", None)
    idx_q_norm = _extract_bf16_norm(q_norm_mod, "self_attn.indexer.q_layernorm.weight", (index_head_dim,))
    idx_k_norm = _extract_bf16_norm(k_norm_mod, "self_attn.indexer.k_layernorm.weight", (index_head_dim,))
    return qk_w.contiguous(), idx_q_norm, idx_k_norm


def _extract_optional_shared_expert_weights(
    mlp: Any,
    *,
    shared_inter_local: int,
    hidden_size: int,
    allow_nz_to_nd: bool,
) -> tuple[
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
]:
    shared = getattr(mlp, "shared_expert", None) or getattr(mlp, "shared_experts", None)
    if shared is None or shared_inter_local == 0:
        return None, None, None, None, None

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
            raise Qwen4WeightContractError("mlp.shared_expert missing gate_up_proj or (gate_proj, up_proj)")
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
            raise Qwen4WeightContractError("shared_expert gate_proj and up_proj dtypes must match")
        up_w = torch.cat([g_w, u_w], dim=0).contiguous()
        if g_s is not None and u_s is not None:
            up_s = torch.cat([g_s, u_s], dim=0).contiguous()
        elif g_s is None and u_s is None:
            up_s = None
        else:
            raise Qwen4WeightContractError("shared_expert gate_proj and up_proj scales must both exist or both be None")

    down_w, down_s = _extract_linear_weight_and_scale(
        getattr(shared, "down_proj", None),
        "mlp.shared_expert.down_proj",
        (hidden_size, shared_inter_local),
        allow_nz_to_nd=allow_nz_to_nd,
        allowed_scale_dtypes=(torch.float32, torch.bfloat16),
    )
    if up_w.dtype != down_w.dtype:
        raise Qwen4WeightContractError(
            f"shared_expert gate_up ({up_w.dtype}) and down ({down_w.dtype}) dtypes must match"
        )

    sh_gate_mod = getattr(mlp, "shared_expert_gate", None) or getattr(shared, "gate", None)
    if sh_gate_mod is not None:
        sh_gate_w = _ensure_nd_dense(
            _require_tensor(sh_gate_mod, "weight", label="mlp.shared_expert_gate.weight"),
            "mlp.shared_expert_gate",
            allow_nz_to_nd=allow_nz_to_nd,
        )
        if sh_gate_w.dtype != torch.bfloat16 or tuple(sh_gate_w.shape) != (1, hidden_size):
            raise Qwen4WeightContractError(
                f"mlp.shared_expert_gate.weight: expected BF16 {(1, hidden_size)}, "
                f"got {sh_gate_w.dtype} {tuple(sh_gate_w.shape)}"
            )
        sh_gate_w = sh_gate_w.contiguous()
    else:
        sh_gate_w = None

    return up_w, up_s, down_w, down_s, sh_gate_w


def _validate_native_routed_expert(
    tensor: torch.Tensor,
    name: str,
    expected_shape: tuple[int, int, int],
) -> tuple[torch.Tensor, int]:
    """Borrow contiguous ND or FRACTAL_NZ (fmt=29) routed expert bank with ZERO copies."""
    if tensor.ndim != 3 or tuple(tensor.shape) != expected_shape:
        raise Qwen4WeightContractError(f"{name}: expected shape {expected_shape}, got {tuple(tensor.shape)}")
    if tensor.dtype not in (torch.int8, torch.bfloat16):
        raise Qwen4WeightContractError(f"{name}: expected INT8 or BF16, got {tensor.dtype}")
    if not tensor.is_contiguous():
        raise Qwen4WeightContractError(f"{name}: routed expert bank must be contiguous for zero-copy borrow")
    fmt = _tensor_npu_format(tensor)
    if fmt not in (*_FORMAT_ND_VALUES, _FORMAT_FRACTAL_NZ):
        raise Qwen4WeightContractError(f"{name}: unsupported routed expert NPU format {fmt}")
    return tensor, fmt


def _extract_routed_expert_weights(
    mlp: Any,
    *,
    num_local_experts: int,
    moe_inter_local: int,
    hidden_size: int,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor, torch.Tensor | None, bool]:
    experts_container = getattr(mlp, "experts", None)
    routed = getattr(experts_container, "routed_experts", None) or experts_container
    if routed is None:
        raise Qwen4WeightContractError("mlp missing experts / routed_experts module")

    raw_up = _require_tensor(routed, "w13_weight", "gate_up_weight", label="mlp.experts.w13_weight")
    raw_down = _require_tensor(routed, "w2_weight", "down_weight", label="mlp.experts.w2_weight")
    up_w, up_fmt = _validate_native_routed_expert(
        raw_up, "routed_gate_up_weight", (num_local_experts, 2 * moe_inter_local, hidden_size)
    )
    down_w, down_fmt = _validate_native_routed_expert(
        raw_down, "routed_down_weight", (num_local_experts, hidden_size, moe_inter_local)
    )
    if up_w.dtype != down_w.dtype:
        raise Qwen4WeightContractError(f"routed w13 ({up_w.dtype}) and w2 ({down_w.dtype}) dtypes must match")
    if (up_fmt == _FORMAT_FRACTAL_NZ) != (down_fmt == _FORMAT_FRACTAL_NZ):
        raise Qwen4WeightContractError(
            "routed_gate_up_weight and routed_down_weight must both be ND or both FRACTAL_NZ"
        )

    if up_w.dtype == torch.bfloat16:
        return up_w, None, down_w, None, up_fmt == _FORMAT_FRACTAL_NZ

    up_scale = _optional_tensor(routed, "w13_weight_scale", "gate_up_scale")
    down_scale = _optional_tensor(routed, "w2_weight_scale", "down_scale")
    if up_scale is None or down_scale is None:
        raise Qwen4WeightContractError("INT8 routed experts require w13_weight_scale and w2_weight_scale")
    if tuple(up_scale.shape) != (num_local_experts, 2 * moe_inter_local) or up_scale.dtype != torch.float32:
        raise Qwen4WeightContractError(
            f"routed_gate_up_scale must be FP32 {(num_local_experts, 2 * moe_inter_local)}, "
            f"got {up_scale.dtype} {tuple(up_scale.shape)}"
        )
    if tuple(down_scale.shape) != (num_local_experts, hidden_size) or down_scale.dtype not in (
        torch.float32,
        torch.bfloat16,
    ):
        raise Qwen4WeightContractError(
            f"routed_down_scale must be FP32/BF16 {(num_local_experts, hidden_size)}, "
            f"got {down_scale.dtype} {tuple(down_scale.shape)}"
        )
    return up_w, up_scale.contiguous(), down_w, down_scale.contiguous(), up_fmt == _FORMAT_FRACTAL_NZ


@dataclass(frozen=True)
class Qwen4LayerWeights:
    """Extracted static weights for one Qwen4Exp LightningQwen4QsaMoe layer (34 static keys)."""

    attn_hc_norm_weight: torch.Tensor
    attn_hc_down_weight: torch.Tensor | None
    attn_hc_up_weight: torch.Tensor | None
    attn_hc_inject_weight: torch.Tensor | None
    q_weight: torch.Tensor
    q_scale: torch.Tensor | None
    kv_weight: torch.Tensor
    kv_scale: torch.Tensor | None
    attn_gate_weight: torch.Tensor | None
    attn_gate_scale: torch.Tensor | None
    q_norm_weight: torch.Tensor
    k_norm_weight: torch.Tensor
    o_weight: torch.Tensor
    o_scale: torch.Tensor | None
    idx_qk_weight: torch.Tensor | None
    idx_q_norm_weight: torch.Tensor | None
    idx_k_norm_weight: torch.Tensor | None
    ffn_hc_norm_weight: torch.Tensor
    ffn_hc_down_weight: torch.Tensor | None
    ffn_hc_up_weight: torch.Tensor | None
    ffn_hc_inject_weight: torch.Tensor | None
    router_weight: torch.Tensor
    router_bias: torch.Tensor | None
    shared_gate_up_weight: torch.Tensor | None
    shared_gate_up_scale: torch.Tensor | None
    shared_down_weight: torch.Tensor | None
    shared_down_scale: torch.Tensor | None
    shared_expert_gate_weight: torch.Tensor | None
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

    @property
    def has_shared_expert(self) -> bool:
        return self.shared_gate_up_weight is not None and self.shared_down_weight is not None

    @property
    def has_attn_gate(self) -> bool:
        return self.attn_gate_weight is not None

    def as_input_dict(self) -> dict[str, torch.Tensor | None]:
        """Return static weight entries keyed by exact LightningQwen4QsaMoe ABI names."""
        return {
            "attn_hc_norm_weight": self.attn_hc_norm_weight,
            "attn_hc_down_weight": self.attn_hc_down_weight,
            "attn_hc_up_weight": self.attn_hc_up_weight,
            "attn_hc_inject_weight": self.attn_hc_inject_weight,
            "q_weight": self.q_weight,
            "q_scale": self.q_scale,
            "kv_weight": self.kv_weight,
            "kv_scale": self.kv_scale,
            "attn_gate_weight": self.attn_gate_weight,
            "attn_gate_scale": self.attn_gate_scale,
            "q_norm_weight": self.q_norm_weight,
            "k_norm_weight": self.k_norm_weight,
            "o_weight": self.o_weight,
            "o_scale": self.o_scale,
            "idx_qk_weight": self.idx_qk_weight,
            "idx_q_norm_weight": self.idx_q_norm_weight,
            "idx_k_norm_weight": self.idx_k_norm_weight,
            "ffn_hc_norm_weight": self.ffn_hc_norm_weight,
            "ffn_hc_down_weight": self.ffn_hc_down_weight,
            "ffn_hc_up_weight": self.ffn_hc_up_weight,
            "ffn_hc_inject_weight": self.ffn_hc_inject_weight,
            "router_weight": self.router_weight,
            "router_bias": self.router_bias,
            "shared_gate_up_weight": self.shared_gate_up_weight,
            "shared_gate_up_scale": self.shared_gate_up_scale,
            "shared_down_weight": self.shared_down_weight,
            "shared_down_scale": self.shared_down_scale,
            "shared_expert_gate_weight": self.shared_expert_gate_weight,
            "routed_gate_up_weight": self.routed_gate_up_weight,
            "routed_gate_up_scale": self.routed_gate_up_scale,
            "routed_down_weight": self.routed_down_weight,
            "routed_down_scale": self.routed_down_scale,
        }


def extract_qwen4_layer_weights(
    layer: Any,
    *,
    tp_world_size: int,
    tp_rank: int = 0,
    ep_world_size: int = 1,
    moe_mode: int = 1,
    hc_streams: int = QWEN4_HC_STREAMS,
    hc_lowrank: int = QWEN4_HC_LOWRANK,
    indexer_mode: int = 1,
    hidden_size: int = QWEN4_HIDDEN_SIZE,
    head_dim: int = QWEN4_HEAD_DIM,
    num_q_heads: int = QWEN4_NUM_Q_HEADS,
    num_kv_heads: int = QWEN4_NUM_KV_HEADS,
    index_n_heads: int = QWEN4_INDEX_N_HEADS,
    index_head_dim: int = QWEN4_INDEX_HEAD_DIM,
    num_routed_experts: int = QWEN4_NUM_ROUTED_EXPERTS,
    shared_inter_size: int = QWEN4_SHARED_INTER_SIZE,
    moe_inter_size: int = QWEN4_MOE_INTER_SIZE,
    allow_nz_to_nd_dense: bool = False,
) -> Qwen4LayerWeights:
    """Bind Qwen4Exp decoder layer weights into LightningQwen4QsaMoe tensors with zero routed copies."""
    if hc_streams not in QWEN4_VALID_HC_STREAMS:
        raise Qwen4WeightContractError(f"hc_streams must be one of {QWEN4_VALID_HC_STREAMS}, got {hc_streams}")
    dims = qwen4_local_dims(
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

    attn = getattr(layer, "self_attn", None)
    mlp = getattr(layer, "mlp", None)
    if attn is None or mlp is None:
        raise Qwen4WeightContractError("Qwen4Exp decoder layer must expose self_attn and mlp modules")

    # HyperConnections blocks (AscendTextGatedResidual / GatedResidual) or standard hc_streams=1 norms.
    attn_hc_mod = getattr(layer, "attn_hc", None) or getattr(layer, "input_hc", None)
    ffn_hc_mod = getattr(layer, "ffn_hc", None) or getattr(layer, "mlp_hc", None)
    attn_hc_norm, attn_hc_down, attn_hc_up, attn_hc_inject = _extract_hc_block_weights(
        attn_hc_mod,
        getattr(layer, "input_layernorm", None),
        label="attn_hc",
        hc_streams=hc_streams,
        hc_lowrank=hc_lowrank,
        hidden_size=hidden_size,
        allow_nz_to_nd=allow_nz_to_nd_dense,
    )
    ffn_hc_norm, ffn_hc_down, ffn_hc_up, ffn_hc_inject = _extract_hc_block_weights(
        ffn_hc_mod,
        getattr(layer, "post_attention_layernorm", None),
        label="ffn_hc",
        hc_streams=hc_streams,
        hc_lowrank=hc_lowrank,
        hidden_size=hidden_size,
        allow_nz_to_nd=allow_nz_to_nd_dense,
    )

    q_dim = dims.num_local_q_heads * head_dim
    kv_dim = 2 * dims.num_local_kv_heads * head_dim
    q_w, q_s, kv_w, kv_s, gate_w, gate_s = _extract_qsa_qkv_gate_weights(
        attn, q_dim=q_dim, kv_dim=kv_dim, hidden_size=hidden_size, allow_nz_to_nd=allow_nz_to_nd_dense
    )
    q_norm_w = _extract_bf16_norm(
        getattr(attn, "q_norm", None) or getattr(attn, "q_layernorm", None), "self_attn.q_norm.weight", (head_dim,)
    )
    k_norm_w = _extract_bf16_norm(
        getattr(attn, "k_norm", None) or getattr(attn, "k_layernorm", None), "self_attn.k_norm.weight", (head_dim,)
    )
    o_w, o_s = _extract_linear_weight_and_scale(
        getattr(attn, "o_proj", None), "self_attn.o_proj", (hidden_size, q_dim), allow_nz_to_nd=allow_nz_to_nd_dense
    )

    idx_qk_w, idx_q_norm, idx_k_norm = _extract_indexer_weights(
        attn,
        indexer_mode=indexer_mode,
        index_n_heads=index_n_heads,
        index_head_dim=index_head_dim,
        hidden_size=hidden_size,
        allow_nz_to_nd=allow_nz_to_nd_dense,
    )

    gate_mod = getattr(mlp, "gate", None)
    router_w = _ensure_nd_dense(
        _require_tensor(gate_mod, "weight", label="mlp.gate.weight"), "mlp.gate", allow_nz_to_nd=allow_nz_to_nd_dense
    )
    if router_w.dtype != torch.bfloat16 or tuple(router_w.shape) != (num_routed_experts, hidden_size):
        raise Qwen4WeightContractError(
            f"mlp.gate.weight: expected BF16 {(num_routed_experts, hidden_size)}, "
            f"got {router_w.dtype} {tuple(router_w.shape)}"
        )
    router_w = router_w.contiguous()
    router_bias = _optional_tensor(gate_mod, "e_score_correction_bias", "bias")
    if router_bias is not None:
        if router_bias.dtype != torch.float32 or tuple(router_bias.shape) != (num_routed_experts,):
            raise Qwen4WeightContractError(
                f"mlp.gate.router_bias: expected FP32 {(num_routed_experts,)}, "
                f"got {router_bias.dtype} {tuple(router_bias.shape)}"
            )
        router_bias = router_bias.contiguous()

    sh_up_w, sh_up_s, sh_dn_w, sh_dn_s, sh_gate_w = _extract_optional_shared_expert_weights(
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
    )
    if sh_up_w is not None and sh_up_w.dtype != rt_up_w.dtype:
        raise Qwen4WeightContractError(
            f"shared_expert ({sh_up_w.dtype}) and routed_experts ({rt_up_w.dtype}) dtypes must match"
        )
    if sh_dn_s is not None and rt_dn_s is not None and sh_dn_s.dtype != rt_dn_s.dtype:
        raise Qwen4WeightContractError(
            f"shared_down_scale ({sh_dn_s.dtype}) and routed_down_scale ({rt_dn_s.dtype}) dtypes must match"
        )

    return Qwen4LayerWeights(
        attn_hc_norm_weight=attn_hc_norm,
        attn_hc_down_weight=attn_hc_down,
        attn_hc_up_weight=attn_hc_up,
        attn_hc_inject_weight=attn_hc_inject,
        q_weight=q_w,
        q_scale=q_s,
        kv_weight=kv_w,
        kv_scale=kv_s,
        attn_gate_weight=gate_w,
        attn_gate_scale=gate_s,
        q_norm_weight=q_norm_w,
        k_norm_weight=k_norm_w,
        o_weight=o_w,
        o_scale=o_s,
        idx_qk_weight=idx_qk_w,
        idx_q_norm_weight=idx_q_norm,
        idx_k_norm_weight=idx_k_norm,
        ffn_hc_norm_weight=ffn_hc_norm,
        ffn_hc_down_weight=ffn_hc_down,
        ffn_hc_up_weight=ffn_hc_up,
        ffn_hc_inject_weight=ffn_hc_inject,
        router_weight=router_w,
        router_bias=router_bias,
        shared_gate_up_weight=sh_up_w,
        shared_gate_up_scale=sh_up_s,
        shared_down_weight=sh_dn_w,
        shared_down_scale=sh_dn_s,
        shared_expert_gate_weight=sh_gate_w,
        routed_gate_up_weight=rt_up_w,
        routed_gate_up_scale=rt_up_s,
        routed_down_weight=rt_dn_w,
        routed_down_scale=rt_dn_s,
        routed_is_nz=routed_is_nz,
    )


def reuse_or_align_qwen4_weights(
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
                raise Qwen4WeightContractError(f"{name}: routed expert bank must be contiguous")
            if overlaps:
                raise Qwen4WeightContractError(f"{name}: routed expert bank overlaps another static weight")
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
