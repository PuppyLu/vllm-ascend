# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Experimental vLLM-Ascend GLM5Next Decode dispatch (eager, graph modes, and MTP)."""

from __future__ import annotations

import logging
import threading
import types
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from vllm_ascend.models.glm5next.mega_kernel_abi import (
    MC2_INPUT_NAMES,
    aligned_empty,
    check_eps_close,
)
from vllm_ascend.models.glm5next.mega_kernel_abi import (
    non_overlapping_positive_strides as _non_overlapping_positive_strides,
)
from vllm_ascend.models.glm5next.mega_kernel_collectives import (
    MegaKernelCollectiveError,
    agree_or_abort,
    agree_preflight,
)

logger = logging.getLogger(__name__)

_MEGAKERNEL_LAYER_REGISTRY: dict[str, Callable[..., Any]] = {}
_CUSTOM_OPS_LOCK = threading.Lock()
_CUSTOM_OPS_REGISTERED = False


def _ensure_disjoint_custom_op_outputs(
    inputs: tuple[Any, ...],
    outputs: tuple[Any, ...],
) -> tuple[Any, ...]:
    """Ensure returned tensors neither alias any input nor each other (PyTorch custom_op contract)."""
    seen = {t.untyped_storage().data_ptr() for t in inputs if hasattr(t, "untyped_storage")}
    result: list[Any] = []
    for out in outputs:
        if hasattr(out, "untyped_storage"):
            ptr = out.untyped_storage().data_ptr()
            if ptr in seen:
                out = out.clone()
                ptr = out.untyped_storage().data_ptr()
            seen.add(ptr)
        result.append(out)
    return tuple(result)


def _ensure_custom_ops_registered() -> None:
    """Register opaque splitting and zero-copy returning custom ops once per process."""
    global _CUSTOM_OPS_REGISTERED
    if _CUSTOM_OPS_REGISTERED:
        return
    with _CUSTOM_OPS_LOCK:
        if _CUSTOM_OPS_REGISTERED:
            return
        import torch

        try:
            from vllm.compilation.breakable_cudagraph import eager_break_during_capture
        except ImportError:

            def eager_break_during_capture(fn: Callable[..., Any]) -> Callable[..., Any]:
                return fn

        def glm5next_megakernel_layer_forward_with_output(
            positions: torch.Tensor,
            hidden_states: torch.Tensor,
            residual: torch.Tensor | None,
            post: torch.Tensor | None,
            comb: torch.Tensor | None,
            out_hidden: torch.Tensor,
            out_residual: torch.Tensor,
            out_post: torch.Tensor,
            out_comb: torch.Tensor,
            layer_key: str,
        ) -> None:
            fn = _MEGAKERNEL_LAYER_REGISTRY[layer_key]
            out_h, out_r, out_p, out_c = fn(positions, hidden_states, residual, post, comb)
            if out_h is not None:
                out_hidden.copy_(out_h)
            if out_r is not None:
                out_residual.copy_(out_r)
            if out_p is not None:
                out_post.copy_(out_p)
            if out_c is not None:
                out_comb.copy_(out_c)

        def glm5next_megakernel_layer_forward_with_output_fake(
            positions: torch.Tensor,
            hidden_states: torch.Tensor,
            residual: torch.Tensor | None,
            post: torch.Tensor | None,
            comb: torch.Tensor | None,
            out_hidden: torch.Tensor,
            out_residual: torch.Tensor,
            out_post: torch.Tensor,
            out_comb: torch.Tensor,
            layer_key: str,
        ) -> None:
            del positions, hidden_states, residual, post, comb, out_hidden, out_residual, out_post, out_comb, layer_key
            return None

        def glm5next_megakernel_final_layer_forward_with_output(
            positions: torch.Tensor,
            hidden_states: torch.Tensor,
            residual: torch.Tensor | None,
            post: torch.Tensor | None,
            comb: torch.Tensor | None,
            out_hidden: torch.Tensor,
            layer_key: str,
        ) -> None:
            fn = _MEGAKERNEL_LAYER_REGISTRY[layer_key]
            out_h, _r, _p, _c = fn(positions, hidden_states, residual, post, comb)
            out_hidden.copy_(out_h)

        def glm5next_megakernel_final_layer_forward_with_output_fake(
            positions: torch.Tensor,
            hidden_states: torch.Tensor,
            residual: torch.Tensor | None,
            post: torch.Tensor | None,
            comb: torch.Tensor | None,
            out_hidden: torch.Tensor,
            layer_key: str,
        ) -> None:
            del positions, hidden_states, residual, post, comb, out_hidden, layer_key
            return None

        # Returning variants for unsplit FX graphs (FULL_DECODE_ONLY / FULL):
        # no eager_break_during_capture and no pre-allocated output-buffer copies.
        def glm5next_megakernel_layer_forward(
            positions: torch.Tensor,
            hidden_states: torch.Tensor,
            residual: torch.Tensor | None,
            post: torch.Tensor | None,
            comb: torch.Tensor | None,
            hc_mult: int,
            layer_key: str,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            del hc_mult
            fn = _MEGAKERNEL_LAYER_REGISTRY[layer_key]
            out_h, out_r, out_p, out_c = fn(positions, hidden_states, residual, post, comb)
            return _ensure_disjoint_custom_op_outputs(
                (positions, hidden_states, residual, post, comb),
                (out_h, out_r, out_p, out_c),
            )

        def glm5next_megakernel_layer_forward_fake(
            positions: torch.Tensor,
            hidden_states: torch.Tensor,
            residual: torch.Tensor | None,
            post: torch.Tensor | None,
            comb: torch.Tensor | None,
            hc_mult: int,
            layer_key: str,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            del positions, residual, post, comb, layer_key
            rows = hidden_states.shape[0]
            hidden_dim = hidden_states.shape[-1]
            return (
                torch.empty_like(hidden_states),
                hidden_states.new_empty((rows, hc_mult, hidden_dim)),
                torch.empty((rows, hc_mult, 1), dtype=torch.float32, device=hidden_states.device),
                torch.empty((rows, hc_mult, hc_mult), dtype=torch.float32, device=hidden_states.device),
            )

        def glm5next_megakernel_final_layer_forward(
            positions: torch.Tensor,
            hidden_states: torch.Tensor,
            residual: torch.Tensor | None,
            post: torch.Tensor | None,
            comb: torch.Tensor | None,
            layer_key: str,
        ) -> torch.Tensor:
            fn = _MEGAKERNEL_LAYER_REGISTRY[layer_key]
            out_h, _r, _p, _c = fn(positions, hidden_states, residual, post, comb)
            return _ensure_disjoint_custom_op_outputs(
                (positions, hidden_states, residual, post, comb),
                (out_h,),
            )[0]

        def glm5next_megakernel_final_layer_forward_fake(
            positions: torch.Tensor,
            hidden_states: torch.Tensor,
            residual: torch.Tensor | None,
            post: torch.Tensor | None,
            comb: torch.Tensor | None,
            layer_key: str,
        ) -> torch.Tensor:
            del positions, residual, post, comb, layer_key
            return torch.empty_like(hidden_states)

        def glm5next_megakernel_nomhc_layer_forward(
            positions: torch.Tensor,
            hidden_states: torch.Tensor,
            residual: torch.Tensor | None,
            layer_key: str,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            fn = _MEGAKERNEL_LAYER_REGISTRY[layer_key]
            out_h, out_r, _p, _c = fn(positions, hidden_states, residual, None, None)
            return _ensure_disjoint_custom_op_outputs(
                (positions, hidden_states, residual),
                (out_h, out_r),
            )

        def glm5next_megakernel_nomhc_layer_forward_fake(
            positions: torch.Tensor,
            hidden_states: torch.Tensor,
            residual: torch.Tensor | None,
            layer_key: str,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            del positions, residual, layer_key
            return torch.empty_like(hidden_states), torch.empty_like(hidden_states)

        # Resolve annotations eagerly so torch.library.infer_schema sees concrete types under future annotations.
        layer_ann = {
            "positions": torch.Tensor,
            "hidden_states": torch.Tensor,
            "residual": torch.Tensor | None,
            "post": torch.Tensor | None,
            "comb": torch.Tensor | None,
            "out_hidden": torch.Tensor,
            "out_residual": torch.Tensor,
            "out_post": torch.Tensor,
            "out_comb": torch.Tensor,
            "layer_key": str,
            "return": None,
        }
        final_ann = {
            "positions": torch.Tensor,
            "hidden_states": torch.Tensor,
            "residual": torch.Tensor | None,
            "post": torch.Tensor | None,
            "comb": torch.Tensor | None,
            "out_hidden": torch.Tensor,
            "layer_key": str,
            "return": None,
        }
        layer_ret_ann = {
            "positions": torch.Tensor,
            "hidden_states": torch.Tensor,
            "residual": torch.Tensor | None,
            "post": torch.Tensor | None,
            "comb": torch.Tensor | None,
            "hc_mult": int,
            "layer_key": str,
            "return": tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        }
        final_ret_ann = {
            "positions": torch.Tensor,
            "hidden_states": torch.Tensor,
            "residual": torch.Tensor | None,
            "post": torch.Tensor | None,
            "comb": torch.Tensor | None,
            "layer_key": str,
            "return": torch.Tensor,
        }
        nomhc_ret_ann = {
            "positions": torch.Tensor,
            "hidden_states": torch.Tensor,
            "residual": torch.Tensor | None,
            "layer_key": str,
            "return": tuple[torch.Tensor, torch.Tensor],
        }
        glm5next_megakernel_layer_forward_with_output.__annotations__ = dict(layer_ann)
        glm5next_megakernel_layer_forward_with_output_fake.__annotations__ = dict(layer_ann)
        glm5next_megakernel_final_layer_forward_with_output.__annotations__ = dict(final_ann)
        glm5next_megakernel_final_layer_forward_with_output_fake.__annotations__ = dict(final_ann)
        glm5next_megakernel_layer_forward.__annotations__ = dict(layer_ret_ann)
        glm5next_megakernel_layer_forward_fake.__annotations__ = dict(layer_ret_ann)
        glm5next_megakernel_final_layer_forward.__annotations__ = dict(final_ret_ann)
        glm5next_megakernel_final_layer_forward_fake.__annotations__ = dict(final_ret_ann)
        glm5next_megakernel_nomhc_layer_forward.__annotations__ = dict(nomhc_ret_ann)
        glm5next_megakernel_nomhc_layer_forward_fake.__annotations__ = dict(nomhc_ret_ann)

        op_layer = eager_break_during_capture(glm5next_megakernel_layer_forward_with_output)
        op_layer.__annotations__ = dict(layer_ann)
        op_final = eager_break_during_capture(glm5next_megakernel_final_layer_forward_with_output)
        op_final.__annotations__ = dict(final_ann)

        try:
            from vllm.utils.torch_utils import direct_register_custom_op

            direct_register_custom_op(
                op_name="glm5next_megakernel_layer_forward_with_output",
                op_func=op_layer,
                mutates_args=["out_hidden", "out_residual", "out_post", "out_comb"],
                fake_impl=glm5next_megakernel_layer_forward_with_output_fake,
            )
            direct_register_custom_op(
                op_name="glm5next_megakernel_final_layer_forward_with_output",
                op_func=op_final,
                mutates_args=["out_hidden"],
                fake_impl=glm5next_megakernel_final_layer_forward_with_output_fake,
            )
            direct_register_custom_op(
                op_name="glm5next_megakernel_layer_forward",
                op_func=glm5next_megakernel_layer_forward,
                mutates_args=[],
                fake_impl=glm5next_megakernel_layer_forward_fake,
            )
            direct_register_custom_op(
                op_name="glm5next_megakernel_final_layer_forward",
                op_func=glm5next_megakernel_final_layer_forward,
                mutates_args=[],
                fake_impl=glm5next_megakernel_final_layer_forward_fake,
            )
            direct_register_custom_op(
                op_name="glm5next_megakernel_nomhc_layer_forward",
                op_func=glm5next_megakernel_nomhc_layer_forward,
                mutates_args=[],
                fake_impl=glm5next_megakernel_nomhc_layer_forward_fake,
            )
        except ImportError:
            registered_layer = torch.library.custom_op(
                "vllm::glm5next_megakernel_layer_forward_with_output",
                op_layer,
                mutates_args=("out_hidden", "out_residual", "out_post", "out_comb"),
            )
            registered_layer.register_fake(glm5next_megakernel_layer_forward_with_output_fake)
            registered_final = torch.library.custom_op(
                "vllm::glm5next_megakernel_final_layer_forward_with_output",
                op_final,
                mutates_args=("out_hidden",),
            )
            registered_final.register_fake(glm5next_megakernel_final_layer_forward_with_output_fake)
            registered_layer_ret = torch.library.custom_op(
                "vllm::glm5next_megakernel_layer_forward",
                glm5next_megakernel_layer_forward,
                mutates_args=(),
            )
            registered_layer_ret.register_fake(glm5next_megakernel_layer_forward_fake)
            registered_final_ret = torch.library.custom_op(
                "vllm::glm5next_megakernel_final_layer_forward",
                glm5next_megakernel_final_layer_forward,
                mutates_args=(),
            )
            registered_final_ret.register_fake(glm5next_megakernel_final_layer_forward_fake)
            registered_nomhc_ret = torch.library.custom_op(
                "vllm::glm5next_megakernel_nomhc_layer_forward",
                glm5next_megakernel_nomhc_layer_forward,
                mutates_args=(),
            )
            registered_nomhc_ret.register_fake(glm5next_megakernel_nomhc_layer_forward_fake)

        _CUSTOM_OPS_REGISTERED = True


class UnsupportedDecode(ValueError):
    """Before a collective launch, this layer must use the original path."""


def validate_model_path_config(config: dict[str, Any]) -> None:
    """Reject stale mode keys instead of silently changing their semantics."""
    if "routing_mode" in config or "execution_mode" in config:
        raise ValueError("remove obsolete routing_mode and execution_mode; the model has one MC2 path")
    if "replicate_shared_experts" in config and type(config["replicate_shared_experts"]) is not bool:
        raise ValueError("replicate_shared_experts must be a boolean")
    if "routed_moe_tp" in config and type(config["routed_moe_tp"]) is not bool:
        raise ValueError("routed_moe_tp must be a boolean")
    if config.get("routed_moe_tp") is True and config.get("replicate_shared_experts") is True:
        raise ValueError("routed_moe_tp=True is incompatible with replicate_shared_experts=True")


def benchmark_consumer_ready(outputs: Any) -> None:
    """Use identical timing boundaries on the two replay paths."""
    import torch

    del outputs
    torch.npu.synchronize()


def coordinate_layer_preflight(
    error: Exception | None, pure_decode: bool, device: Any, group: Any, *, scratch: Any = None
) -> bool:
    """Agree on accept, fallback, or abort in one group reduction."""
    return agree_preflight(error, pure_decode, device, group, scratch=scratch, unsupported_exc=UnsupportedDecode)


@dataclass(frozen=True)
class DecodeInputs:
    metadata: Any
    conv_state: Any
    conv_writeback: Any
    recurrent_state: Any
    state_indices: Any
    cu_seqlens: Any
    rows: int
    conv_slots_i64: Any = None
    recurrent_slots_i64: Any = None
    actual_rows: int = 0
    tokens_per_req: int = 1
    conv_offsets_i64: Any = None
    spec_rec_slots_i64: Any = None
    is_spec_decode: bool = False


def _int_attr(obj: Any, name: str) -> int:
    value = getattr(obj, name, None)
    if type(value) is not int or value < 0:
        raise UnsupportedDecode(f"{name} is not a nonnegative Python integer")
    return value


def _one_dim_slots(tensor: Any, count: int, name: str, torch: Any, *, allow_prefix: bool = False) -> Any:
    if not isinstance(tensor, torch.Tensor):
        raise UnsupportedDecode(f"{name} is not a tensor")
    if tensor.ndim == 2 and tensor.shape[1] == 1:
        tensor = tensor[:, 0]
    if tensor.ndim != 1 or tensor.dtype not in (torch.int32, torch.int64):
        raise UnsupportedDecode(f"{name} must be a one-dimensional integer tensor for each request")
    if allow_prefix:
        if tensor.numel() < count:
            raise UnsupportedDecode(f"{name} has fewer entries ({tensor.numel()}) than active requests ({count})")
        return tensor[:count]
    if tensor.numel() != count:
        raise UnsupportedDecode(f"{name} must be a one-dimensional integer tensor for each request")
    return tensor


def _pad_1d_slots(tensor: Any, total: int, torch: Any) -> Any:
    if int(tensor.shape[0]) == total:
        return tensor
    out = torch.zeros(total, dtype=tensor.dtype, device=tensor.device)
    out[: int(tensor.shape[0])].copy_(tensor)
    return out


def _pad_2d_slots(tensor: Any, total: int, torch: Any) -> Any:
    if int(tensor.shape[0]) == total:
        return tensor
    out = torch.zeros((total, int(tensor.shape[1])), dtype=tensor.dtype, device=tensor.device)
    out[: int(tensor.shape[0])].copy_(tensor)
    return out


def _build_padded_state_indices(slot_pairs: Any, physical_rows: int, torch: Any) -> Any:
    actual_rows = int(slot_pairs.shape[0])
    if actual_rows == physical_rows:
        return slot_pairs.to(dtype=torch.int32).contiguous()
    indices = torch.full((physical_rows, 2), -1, dtype=torch.int32, device=slot_pairs.device)
    indices[:actual_rows].copy_(slot_pairs.to(dtype=torch.int32))
    return indices


def _get_cu_seqlens_template(
    layer: Any, device: Any, step_cache: dict[Any, Any] | None, cu_seqlens_buf: Any, torch: Any
) -> Any:
    if cu_seqlens_buf is not None:
        return cu_seqlens_buf
    if step_cache is not None:
        cu_key = ("cu_seqlens", device)
        cu_seqlens = step_cache.get(cu_key)
        if cu_seqlens is None:
            cu_seqlens = torch.tensor([0, 1], dtype=torch.int32, device=device)
            step_cache[cu_key] = cu_seqlens
        return cu_seqlens
    stream = int(torch.npu.current_stream(device).npu_stream) if device.type == "npu" else None
    seq_cache_key = (device, stream)
    template = getattr(layer, "_megakernel_seq_template", None)
    if template is None or template[0] != seq_cache_key:
        template = (seq_cache_key, torch.tensor([0, 1], dtype=torch.int32, device=device))
        layer._megakernel_seq_template = template
    return template[1]


def _tensor_version(tensor: Any) -> int | None:
    try:
        return tensor._version
    except RuntimeError:
        return None


def prepare_decode_inputs(
    layer: Any,
    forward_context: Any,
    hidden_states: Any,
    residual: Any,
    post: Any,
    comb: Any,
    *,
    execution_mode: str,
    scheduler_pure_decode: bool,
    step_cache: dict[Any, Any] | None = None,
    cu_seqlens_buf: Any = None,
    compact_strided_conv: bool = False,
    expected_physical_rows: int | None = None,
    expected_actual_rows: int | None = None,
    expected_tokens_per_req: int | None = None,
    device: Any = None,
    pending_host_checks: list[dict[str, Any]] | None = None,
) -> DecodeInputs:
    """Build and validate MC2 Decode / uniform MTP inputs, sharing host reads within a step."""
    import torch

    if scheduler_pure_decode is not True:
        raise UnsupportedDecode("scheduler did not prove a pure decode or uniform verify batch")
    if execution_mode not in ("eager", "piecewise_graph", "full_graph"):
        raise UnsupportedDecode("only verified eager, piecewise_graph, or full_graph execution is supported")
    is_moe_kda = getattr(layer, "_mlp_is_moe", False) is True
    is_dense_kda = getattr(layer, "_megakernel_dense_tp", False) is True
    if (
        getattr(layer, "layer_kind", None) != "kda"
        or (not is_moe_kda and not is_dense_kda)
        or getattr(layer, "mhc", False) is not True
        or getattr(layer, "is_mtp_layer", True) is not False
        or getattr(layer, "is_sequence_parallel", True) is not False
    ):
        raise UnsupportedDecode("layer is not a supported KDA+MoE+mHC or dense KDA+mHC layer")
    idx = _int_attr(layer, "layer_idx")
    total = _int_attr(layer, "num_hidden_layers")
    if total <= 0 or idx >= total:
        raise UnsupportedDecode("invalid layer index")

    if hidden_states is not None:
        if not isinstance(hidden_states, torch.Tensor) or hidden_states.ndim < 1:
            raise UnsupportedDecode("hidden state tensor missing")
        target_device = hidden_states.device
        input_token_rows = int(hidden_states.shape[0])
        first = idx == 0 and post is None
        if first:
            if residual is not None or comb is not None:
                raise UnsupportedDecode("first layer received inconsistent incoming mHC state")
        elif any(t is None for t in (residual, post, comb)):
            raise UnsupportedDecode("incoming deferred mHC state is incomplete")
    else:
        if (
            execution_mode != "full_graph"
            or expected_physical_rows is None
            or expected_tokens_per_req is None
            or device is None
        ):
            raise UnsupportedDecode("missing hidden states")
        target_device = torch.device(device)
        input_token_rows = int(expected_physical_rows) * int(expected_tokens_per_req)

    if input_token_rows <= 0:
        raise UnsupportedDecode("empty batch")

    attn = layer.self_attn
    if getattr(attn, "pcp_size", None) != 1 or getattr(attn, "projection_tp", None) is not None:
        raise UnsupportedDecode("PCP and separate projection TP are not implemented")
    if getattr(attn, "use_recoverssm", False):
        raise UnsupportedDecode("RecoverSSM is not implemented")
    if getattr(layer.mlp, "enable_eplb", False):
        raise UnsupportedDecode("dynamic EPLB ownership is not implemented")

    metadata = getattr(forward_context, "attn_metadata", None)
    if not isinstance(metadata, dict):
        raise UnsupportedDecode("missing actual attention metadata (profile or warmup)")
    metadata = metadata.get(attn.prefix)
    if metadata is None or getattr(metadata, "pcp_context", None) is not None:
        raise UnsupportedDecode("missing KDA metadata or PCP metadata is active")
    if _int_attr(metadata, "num_prefills") != 0:
        raise UnsupportedDecode("prefill or mixed prefill batch")

    num_spec_decodes = _int_attr(metadata, "num_spec_decodes")
    num_decodes = _int_attr(metadata, "num_decodes")
    allow_prefix = execution_mode != "eager"

    cache = getattr(attn, "kv_cache", None)
    if not isinstance(cache, (tuple, list)) or len(cache) != 2:
        raise UnsupportedDecode("KDA KV state pair is unavailable")
    conv_state, recurrent_state = cache
    if not isinstance(conv_state, torch.Tensor) or not isinstance(recurrent_state, torch.Tensor):
        raise UnsupportedDecode("KDA state must be tensors")
    if getattr(attn, "_conv_state_dim_first", False):
        conv_state = conv_state.transpose(-1, -2)
    heads = _int_attr(attn, "local_num_heads")
    if (
        heads <= 0
        or conv_state.dtype != torch.bfloat16
        or recurrent_state.dtype != torch.float32
        or conv_state.ndim != 3
        or int(conv_state.shape[1]) < 3
        or int(conv_state.shape[2]) != heads * 384
        or recurrent_state.ndim != 4
        or tuple(recurrent_state.shape[1:]) != (heads, 128, 128)
        or conv_state.device != target_device
        or recurrent_state.device != target_device
    ):
        raise UnsupportedDecode("KDA state dtype, shape or device differs from the MC2 ABI")
    conv_writeback = None
    transposed_contiguous = getattr(attn, "_conv_state_dim_first", False) and cache[0].is_contiguous()
    if not conv_state.is_contiguous() and not transposed_contiguous:
        if not (compact_strided_conv and _non_overlapping_positive_strides(conv_state)):
            conv_writeback = conv_state
            conv_state = conv_state.contiguous()
    if not _non_overlapping_positive_strides(recurrent_state):
        raise UnsupportedDecode("recurrent state layout may overlap")

    conv_cap = int(conv_state.shape[0])
    rec_cap = int(recurrent_state.shape[0])
    conv_state_len = int(conv_state.shape[1])

    # ---- Non-speculative pure decode ----
    if num_spec_decodes == 0:
        actual_tokens = _int_attr(metadata, "num_actual_tokens")
        decode_tokens = _int_attr(metadata, "num_decode_tokens")
        if num_decodes <= 0 or actual_tokens != num_decodes or decode_tokens != num_decodes:
            raise UnsupportedDecode("only one real token per request is supported")
        actual_rows = num_decodes
        tokens_per_req = 1
        if expected_actual_rows is not None and actual_rows != expected_actual_rows:
            raise UnsupportedDecode("active decode row count differs from scheduler expectation")
        if expected_tokens_per_req is not None and expected_tokens_per_req != 1:
            raise UnsupportedDecode("non-speculative decode differs from expected tokens_per_req")

        if execution_mode == "eager":
            if input_token_rows != actual_rows:
                raise UnsupportedDecode("only one real token per request without padding is supported")
            physical_rows = actual_rows
        elif execution_mode == "full_graph":
            if input_token_rows < actual_rows:
                raise UnsupportedDecode("FULL graph padded rows smaller than active requests")
            physical_rows = input_token_rows
            if expected_physical_rows is not None and physical_rows != expected_physical_rows:
                raise UnsupportedDecode("FULL graph padded rows differ from descriptor")
        else:  # piecewise_graph
            physical_rows = expected_physical_rows if expected_physical_rows is not None else input_token_rows
            if physical_rows < actual_rows or physical_rows > input_token_rows:
                raise UnsupportedDecode("PIECEWISE graph rows out of bounds")

        decode = getattr(metadata, "non_spec_decode_metadata", None)
        conv_meta = getattr(decode, "causal_conv1d", None)
        query = getattr(metadata, "non_spec_query_start_loc", None)
        if not isinstance(query, torch.Tensor) or query.ndim != 1:
            raise UnsupportedDecode("decode query boundaries are missing")
        if (not allow_prefix and query.numel() != actual_rows + 1) or (
            allow_prefix and query.numel() < actual_rows + 1
        ):
            raise UnsupportedDecode("decode query boundaries are missing or padded")
        query_active = query[: actual_rows + 1]
        conv_slots = _one_dim_slots(
            getattr(conv_meta, "cache_indices", None), actual_rows, "conv slots", torch, allow_prefix=allow_prefix
        )
        recurrent_slots = _one_dim_slots(
            getattr(metadata, "non_spec_state_indices_tensor", None),
            actual_rows,
            "recurrent slots",
            torch,
            allow_prefix=allow_prefix,
        )
        if conv_slots.device != target_device or recurrent_slots.device != target_device:
            raise UnsupportedDecode("state slots are not on the model device")

        defer_host_check = pending_host_checks is not None and execution_mode == "full_graph"
        cache_key = (
            "non_spec",
            execution_mode,
            defer_host_check,
            query_active.data_ptr(),
            _tensor_version(query_active),
            query_active.dtype,
            query_active.stride(0),
            query_active.device,
            conv_slots.data_ptr(),
            _tensor_version(conv_slots),
            conv_slots.dtype,
            conv_slots.stride(0),
            recurrent_slots.data_ptr(),
            _tensor_version(recurrent_slots),
            recurrent_slots.dtype,
            recurrent_slots.stride(0),
            actual_rows,
            physical_rows,
            conv_cap,
            rec_cap,
            target_device,
        )
        if step_cache is not None and cache_key in step_cache:
            cached = step_cache[cache_key]
            return DecodeInputs(
                metadata,
                conv_state,
                conv_writeback,
                recurrent_state,
                cached["state_indices"],
                cached["cu_seqlens"],
                physical_rows,
                cached["conv_slots_i64"],
                cached["recurrent_slots_i64"],
                actual_rows=actual_rows,
                tokens_per_req=1,
            )

        packed_query = query_active.device == target_device and query_active.dtype in (torch.int32, torch.int64)
        if not packed_query:
            boundaries = query_active.detach().cpu().tolist()
            if boundaries != list(range(actual_rows + 1)):
                raise UnsupportedDecode("not exactly one token for each request")

        same_slots = (
            conv_slots.data_ptr() == recurrent_slots.data_ptr()
            and conv_slots.dtype == recurrent_slots.dtype
            and tuple(conv_slots.stride()) == tuple(recurrent_slots.stride())
        )
        if defer_host_check:
            assert pending_host_checks is not None
            rec_slots_raw = conv_slots if same_slots else recurrent_slots
            pending_host_checks.append(
                {
                    "query": query_active if packed_query else None,
                    "conv_slots": conv_slots,
                    "rec_slots": None if same_slots else recurrent_slots,
                    "same_slots": same_slots,
                    "actual_rows": actual_rows,
                    "conv_cap": conv_cap,
                    "rec_cap": rec_cap,
                }
            )
            if step_cache is not None:
                step_cache.setdefault("_refs", []).append((cache[0], cache[1], query, conv_slots, recurrent_slots))
                step_cache[cache_key] = {
                    "state_indices": None,
                    "cu_seqlens": None,
                    "conv_slots_i64": conv_slots,
                    "recurrent_slots_i64": rec_slots_raw,
                }
            return DecodeInputs(
                metadata,
                conv_state,
                conv_writeback,
                recurrent_state,
                None,
                None,
                physical_rows,
                conv_slots,
                rec_slots_raw,
                actual_rows=actual_rows,
                tokens_per_req=1,
            )

        conv_slots_i64_active = conv_slots.to(torch.int64)
        rec_slots_i64_active = conv_slots_i64_active if same_slots else recurrent_slots.to(torch.int64)
        slot_pairs_active = torch.stack((conv_slots_i64_active, rec_slots_i64_active), dim=1)
        if packed_query:
            if same_slots:
                packed = torch.cat((query_active.to(torch.int64), conv_slots_i64_active))
                metadata_values = packed.detach().cpu().tolist()
                if metadata_values[: actual_rows + 1] != list(range(actual_rows + 1)):
                    raise UnsupportedDecode("not exactly one token for each request")
                vals = metadata_values[actual_rows + 1 :]
                if len(set(vals)) != actual_rows or any(v < 0 or v >= min(conv_cap, rec_cap) for v in vals):
                    raise UnsupportedDecode("conv/recurrent slots contain padding, invalid or duplicate state")
            else:
                packed = torch.cat((query_active.to(torch.int64), slot_pairs_active.reshape(-1)))
                metadata_values = packed.detach().cpu().tolist()
                if metadata_values[: actual_rows + 1] != list(range(actual_rows + 1)):
                    raise UnsupportedDecode("not exactly one token for each request")
                flat_pairs = metadata_values[actual_rows + 1 :]
                conv_vals = flat_pairs[::2]
                rec_vals = flat_pairs[1::2]
                for name, capacity, vals in (
                    ("conv", conv_cap, conv_vals),
                    ("recurrent", rec_cap, rec_vals),
                ):
                    if any(v < 0 or v >= capacity for v in vals) or len(set(vals)) != actual_rows:
                        raise UnsupportedDecode(f"{name} slots contain padding, invalid or duplicate state")
        else:
            host_pairs = slot_pairs_active.detach().cpu().tolist()
            for column, name, capacity in ((0, "conv", conv_cap), (1, "recurrent", rec_cap)):
                vals = [pair[column] for pair in host_pairs]
                if any(v < 0 or v >= capacity for v in vals) or len(set(vals)) != actual_rows:
                    raise UnsupportedDecode(f"{name} slots contain padding, invalid or duplicate state")

        conv_slots_i64 = _pad_1d_slots(conv_slots_i64_active, physical_rows, torch)
        rec_slots_i64 = conv_slots_i64 if same_slots else _pad_1d_slots(rec_slots_i64_active, physical_rows, torch)
        indices = _build_padded_state_indices(slot_pairs_active, physical_rows, torch)
        cu_seqlens = _get_cu_seqlens_template(layer, target_device, step_cache, cu_seqlens_buf, torch)

        if step_cache is not None:
            step_cache.setdefault("_refs", []).append((cache[0], cache[1], query, conv_slots, recurrent_slots))
            step_cache[cache_key] = {
                "state_indices": indices,
                "cu_seqlens": cu_seqlens,
                "conv_slots_i64": conv_slots_i64,
                "recurrent_slots_i64": rec_slots_i64,
            }
        return DecodeInputs(
            metadata,
            conv_state,
            conv_writeback,
            recurrent_state,
            indices,
            cu_seqlens,
            physical_rows,
            conv_slots_i64,
            rec_slots_i64,
            actual_rows=actual_rows,
            tokens_per_req=1,
        )

    # ---- Uniform MTP speculative verification ----
    if num_decodes != 0:
        raise UnsupportedDecode("mixed non-spec decode and speculative verification is unsupported")
    actual_rows = num_spec_decodes
    actual_tokens = _int_attr(metadata, "num_actual_tokens")
    spec_decode_tokens = _int_attr(metadata, "num_spec_decode_tokens")
    if actual_rows <= 0 or spec_decode_tokens != actual_tokens or actual_tokens % actual_rows != 0:
        raise UnsupportedDecode("speculative batch must have uniform token count across active requests")
    tokens_per_req = actual_tokens // actual_rows
    if tokens_per_req < 2:
        raise UnsupportedDecode("speculative verify requires tokens_per_req >= 2")
    if expected_actual_rows is not None and actual_rows != expected_actual_rows:
        raise UnsupportedDecode("speculative active rows differ from scheduler expectation")
    if expected_tokens_per_req is not None and tokens_per_req != expected_tokens_per_req:
        raise UnsupportedDecode("speculative tokens_per_req differs from expectation")
    if conv_state_len < 2 + tokens_per_req:
        raise UnsupportedDecode(
            f"conv_state width {conv_state_len} is smaller than required 2 + T ({2 + tokens_per_req})"
        )

    if execution_mode == "eager":
        if input_token_rows != actual_tokens:
            raise UnsupportedDecode("padded speculative tokens in eager mode")
        physical_rows = actual_rows
    elif execution_mode == "full_graph":
        if input_token_rows < actual_tokens or input_token_rows % tokens_per_req != 0:
            raise UnsupportedDecode("FULL graph padded tokens incompatible with speculative tokens_per_req")
        physical_rows = input_token_rows // tokens_per_req
        if expected_physical_rows is not None and physical_rows != expected_physical_rows:
            raise UnsupportedDecode("FULL graph padded rows differ from descriptor")
    else:  # piecewise_graph
        physical_rows = expected_physical_rows if expected_physical_rows is not None else actual_rows
        if physical_rows < actual_rows or physical_rows * tokens_per_req > input_token_rows:
            raise UnsupportedDecode("PIECEWISE graph speculative rows out of bounds")

    spec_meta = getattr(metadata, "spec_decode_metadata", None)
    conv_meta = getattr(spec_meta, "spec_causal_conv1d", None)
    spec_query = getattr(metadata, "spec_query_start_loc", None)
    spec_states = getattr(metadata, "spec_state_indices_tensor", None)
    accepted = getattr(conv_meta, "num_accepted_tokens", None)
    if accepted is None:
        accepted = getattr(metadata, "num_accepted_tokens", None)
    spec_token_indx = getattr(metadata, "spec_token_indx", None)
    non_spec_token_indx = getattr(metadata, "non_spec_token_indx", None)
    if non_spec_token_indx is not None:
        if not isinstance(non_spec_token_indx, torch.Tensor) or non_spec_token_indx.numel() != 0:
            raise UnsupportedDecode("non_spec tokens mixed into speculative verification step")

    if not isinstance(spec_query, torch.Tensor) or spec_query.ndim != 1 or spec_query.device != target_device:
        raise UnsupportedDecode("spec_query_start_loc is missing or on wrong device")
    if (not allow_prefix and spec_query.numel() != actual_rows + 1) or (
        allow_prefix and spec_query.numel() < actual_rows + 1
    ):
        raise UnsupportedDecode("spec_query_start_loc size invalid for speculative requests")
    if (
        not isinstance(spec_states, torch.Tensor)
        or spec_states.ndim != 2
        or spec_states.shape[0] < actual_rows
        or spec_states.shape[1] < tokens_per_req
        or spec_states.dtype not in (torch.int32, torch.int64)
        or spec_states.device != target_device
    ):
        raise UnsupportedDecode("spec_state_indices_tensor shape, dtype or device is invalid")
    if (
        not isinstance(accepted, torch.Tensor)
        or accepted.ndim != 1
        or accepted.numel() < actual_rows
        or accepted.dtype not in (torch.int32, torch.int64)
        or accepted.device != target_device
    ):
        raise UnsupportedDecode("num_accepted_tokens tensor is invalid")
    conv_slots_raw = getattr(conv_meta, "cache_indices", None)
    if not isinstance(conv_slots_raw, torch.Tensor) or conv_slots_raw.device != target_device:
        raise UnsupportedDecode("speculative conv cache_indices is invalid")
    if conv_slots_raw.ndim == 2:
        if conv_slots_raw.shape[1] < 1:
            raise UnsupportedDecode("speculative conv cache_indices has zero columns")
        conv_slots_1d = conv_slots_raw[:, 0]
    elif conv_slots_raw.ndim == 1:
        conv_slots_1d = conv_slots_raw
    else:
        raise UnsupportedDecode("speculative conv cache_indices must be 1D or 2D")
    conv_slots = _one_dim_slots(conv_slots_1d, actual_rows, "spec conv slots", torch, allow_prefix=allow_prefix)
    if spec_token_indx is not None:
        if (
            not isinstance(spec_token_indx, torch.Tensor)
            or spec_token_indx.ndim != 1
            or spec_token_indx.numel() < actual_tokens
            or spec_token_indx.dtype not in (torch.int32, torch.int64)
            or spec_token_indx.device != target_device
        ):
            raise UnsupportedDecode("spec_token_indx is invalid")

    query_active = spec_query[: actual_rows + 1]
    accepted_active = accepted[:actual_rows]
    spec_states_active = spec_states[:actual_rows, :tokens_per_req]
    token_indx_active = spec_token_indx[:actual_tokens] if spec_token_indx is not None else None

    cache_key = (
        "spec",
        execution_mode,
        query_active.data_ptr(),
        _tensor_version(query_active),
        query_active.dtype,
        query_active.stride(0),
        conv_slots.data_ptr(),
        _tensor_version(conv_slots),
        conv_slots.dtype,
        conv_slots.stride(0),
        accepted_active.data_ptr(),
        _tensor_version(accepted_active),
        accepted_active.dtype,
        accepted_active.stride(0),
        spec_states_active.data_ptr(),
        _tensor_version(spec_states_active),
        spec_states_active.dtype,
        tuple(spec_states_active.stride()),
        token_indx_active.data_ptr() if token_indx_active is not None else 0,
        _tensor_version(token_indx_active) if token_indx_active is not None else 0,
        token_indx_active.dtype if token_indx_active is not None else None,
        token_indx_active.stride(0) if token_indx_active is not None else 0,
        actual_rows,
        physical_rows,
        tokens_per_req,
        conv_state_len,
        conv_cap,
        rec_cap,
        target_device,
    )
    if step_cache is not None and cache_key in step_cache:
        cached = step_cache[cache_key]
        return DecodeInputs(
            metadata,
            conv_state,
            conv_writeback,
            recurrent_state,
            cached["state_indices"],
            cached["cu_seqlens"],
            physical_rows,
            cached["conv_slots_i64"],
            cached["recurrent_slots_i64"],
            actual_rows=actual_rows,
            tokens_per_req=tokens_per_req,
            conv_offsets_i64=cached["conv_offsets_i64"],
            spec_rec_slots_i64=cached["spec_rec_slots_i64"],
            is_spec_decode=True,
        )

    conv_slots_i64_active = conv_slots.to(torch.int64)
    accepted_i64_active = accepted_active.to(torch.int64)
    spec_states_i64_active = spec_states_active.to(torch.int64).contiguous()

    pack_parts = [
        query_active.to(torch.int64),
        conv_slots_i64_active,
        accepted_i64_active,
        spec_states_i64_active.reshape(-1),
    ]
    if token_indx_active is not None:
        pack_parts.append(token_indx_active.to(torch.int64))
    host_vals = torch.cat(pack_parts).detach().cpu().tolist()

    off = 0
    query_vals = host_vals[off : off + actual_rows + 1]
    off += actual_rows + 1
    conv_vals = host_vals[off : off + actual_rows]
    off += actual_rows
    accepted_vals = host_vals[off : off + actual_rows]
    off += actual_rows
    state_vals = host_vals[off : off + actual_rows * tokens_per_req]
    off += actual_rows * tokens_per_req
    token_indx_vals = host_vals[off:] if token_indx_active is not None else None

    if query_vals != [i * tokens_per_req for i in range(actual_rows + 1)]:
        raise UnsupportedDecode("speculative query_start_loc is not uniform [0, T, 2T, ...]")
    if token_indx_vals is not None and token_indx_vals != list(range(actual_tokens)):
        raise UnsupportedDecode("spec_token_indx must preserve contiguous request-major token ordering")
    if any(v < 0 or v >= conv_cap for v in conv_vals) or len(set(conv_vals)) != actual_rows:
        raise UnsupportedDecode("speculative conv slots contain invalid, negative or duplicate state")
    max_accepted = min(tokens_per_req, conv_state_len - 2)
    if any(v < 1 or v > max_accepted for v in accepted_vals):
        raise UnsupportedDecode(f"num_accepted_tokens must be within [1, {max_accepted}]")
    if any(v < 0 or v >= rec_cap for v in state_vals):
        raise UnsupportedDecode("spec_state_indices_tensor contains negative or out-of-range state slots")
    for t in range(tokens_per_req):
        col_vals = [state_vals[r * tokens_per_req + t] for r in range(actual_rows)]
        if len(set(col_vals)) != actual_rows:
            raise UnsupportedDecode(f"spec_state_indices_tensor has duplicate slots at step {t}")

    conv_offsets_i64_active = accepted_i64_active - 1
    rec_init_i64_active = spec_states_i64_active.gather(1, conv_offsets_i64_active.unsqueeze(1)).squeeze(1)
    slot_pairs_active = torch.stack((conv_slots_i64_active, rec_init_i64_active), dim=1)

    conv_slots_i64 = _pad_1d_slots(conv_slots_i64_active, physical_rows, torch)
    rec_init_i64 = _pad_1d_slots(rec_init_i64_active, physical_rows, torch)
    conv_offsets_i64 = _pad_1d_slots(conv_offsets_i64_active, physical_rows, torch)
    spec_rec_slots_i64 = _pad_2d_slots(spec_states_i64_active, physical_rows, torch)
    indices = _build_padded_state_indices(slot_pairs_active, physical_rows, torch)
    cu_seqlens = _get_cu_seqlens_template(layer, target_device, step_cache, cu_seqlens_buf, torch)

    if step_cache is not None:
        step_cache.setdefault("_refs", []).append(
            (cache[0], cache[1], spec_query, conv_slots_raw, accepted, spec_states, spec_token_indx)
        )
        step_cache[cache_key] = {
            "state_indices": indices,
            "cu_seqlens": cu_seqlens,
            "conv_slots_i64": conv_slots_i64,
            "recurrent_slots_i64": rec_init_i64,
            "conv_offsets_i64": conv_offsets_i64,
            "spec_rec_slots_i64": spec_rec_slots_i64,
        }
    return DecodeInputs(
        metadata,
        conv_state,
        conv_writeback,
        recurrent_state,
        indices,
        cu_seqlens,
        physical_rows,
        conv_slots_i64,
        rec_init_i64,
        actual_rows=actual_rows,
        tokens_per_req=tokens_per_req,
        conv_offsets_i64=conv_offsets_i64,
        spec_rec_slots_i64=spec_rec_slots_i64,
        is_spec_decode=True,
    )


def _pad_zero_suffix(tensor: Any, total_tokens: int, torch: Any) -> Any:
    if tensor is None or int(tensor.shape[0]) == total_tokens:
        return tensor
    out = tensor.new_zeros((total_tokens, *tensor.shape[1:]))
    out[: int(tensor.shape[0])].copy_(tensor)
    return out


def validate_batched_non_spec_host_checks(pending_host_checks: list[dict[str, Any]]) -> None:
    """Validate accumulated non-spec metadata checks with a single batched D2H read per device."""
    if not pending_host_checks:
        return
    import torch

    by_device: dict[Any, list[dict[str, Any]]] = {}
    for check in pending_host_checks:
        dev = check["conv_slots"].device
        by_device.setdefault(dev, []).append(check)

    for checks in by_device.values():
        chunks: list[Any] = []
        seen: dict[tuple[Any, ...], tuple[int, int]] = {}
        offset = 0
        spans: list[tuple[tuple[int, int] | None, tuple[int, int], tuple[int, int] | None, dict[str, Any]]] = []

        def _add_tensor(
            t: Any,
            *,
            _seen: dict[tuple[Any, ...], tuple[int, int]] = seen,
            _chunks: list[Any] = chunks,
        ) -> tuple[int, int]:
            nonlocal offset
            t_1d = t if t.ndim == 1 else t.reshape(-1)
            key = (t_1d.data_ptr(), _tensor_version(t_1d), t_1d.dtype, int(t_1d.numel()), int(t_1d.stride(0)))
            span = _seen.get(key)
            if span is None:
                n = int(t_1d.numel())
                span = (offset, offset + n)
                _seen[key] = span
                _chunks.append(t_1d)
                offset += n
            return span

        for check in checks:
            q_span = _add_tensor(check["query"]) if check["query"] is not None else None
            c_span = _add_tensor(check["conv_slots"])
            r_span = _add_tensor(check["rec_slots"]) if check["rec_slots"] is not None else None
            spans.append((q_span, c_span, r_span, check))

        if not chunks:
            continue
        first_dtype = chunks[0].dtype
        if any(c.dtype != first_dtype for c in chunks[1:]):
            chunks = [c if c.dtype == torch.int64 else c.to(torch.int64) for c in chunks]
        packed = chunks[0] if len(chunks) == 1 else torch.cat(chunks)
        host_vals = packed.detach().cpu().tolist()

        for q_span, c_span, r_span, check in spans:
            actual_rows = check["actual_rows"]
            if q_span is not None and host_vals[q_span[0] : q_span[1]] != list(range(actual_rows + 1)):
                raise UnsupportedDecode("not exactly one token for each request")
            c_vals = host_vals[c_span[0] : c_span[1]]
            if check["same_slots"]:
                limit = min(check["conv_cap"], check["rec_cap"])
                if len(set(c_vals)) != actual_rows or any(v < 0 or v >= limit for v in c_vals):
                    raise UnsupportedDecode("conv/recurrent slots contain padding, invalid or duplicate state")
            else:
                assert r_span is not None
                r_vals = host_vals[r_span[0] : r_span[1]]
                for name, capacity, vals in (
                    ("conv", check["conv_cap"], c_vals),
                    ("recurrent", check["rec_cap"], r_vals),
                ):
                    if any(v < 0 or v >= capacity for v in vals) or len(set(vals)) != actual_rows:
                        raise UnsupportedDecode(f"{name} slots contain padding, invalid or duplicate state")


def _expected_step_geometry(gate: Any, execution_mode: str) -> tuple[int | None, int | None, int | None]:
    if execution_mode not in ("piecewise_graph", "full_graph"):
        return None, None, None
    rows_fn = getattr(gate, "current_step_rows", None)
    actual_fn = getattr(gate, "current_step_actual_rows", None)
    tpr_fn = getattr(gate, "current_step_tokens_per_req", None)
    if not (callable(rows_fn) and callable(actual_fn) and callable(tpr_fn)):
        return None, None, None
    return int(rows_fn()), int(actual_fn()), int(tpr_fn())


class StepDecodeCoordinator:
    """Coordinate step-level preflight (1 collective) and deferred state commit across target layers."""

    def __init__(
        self,
        *,
        gate: Any,
        pool: Any,
        control_device: Any,
        control_group: Any,
        layer_entries: list[tuple[Any, Any]],
        defer_state_commit: bool = True,
    ):
        self.gate = gate
        self.pool = pool
        self.control_device = control_device
        self.control_group = control_group
        self.layer_entries = list(layer_entries)
        self.first_layer_idx = self.layer_entries[0][0].layer_idx
        self.last_layer_idx = self.layer_entries[-1][0].layer_idx
        self.defer_state_commit = bool(defer_state_commit)

    def on_step_exit(self, failed: bool) -> None:
        if self.pool is not None and self.pool.has_pending():
            self.pool.abort_step(mark_failed=True)
            if not failed:
                raise MegaKernelCollectiveError(
                    "MC2 step exited with uncommitted deferred state; abort distributed job"
                )

    def preflight_all_layers(
        self,
        *,
        first_layer: Any,
        forward_context: Any,
        hidden_states: Any,
        residual: Any,
        post: Any,
        comb: Any,
        execution_mode: str,
        scheduler_pure_decode: bool,
        step_cache: dict[Any, Any] | None,
        expected_physical_rows: int | None = None,
        expected_actual_rows: int | None = None,
        expected_tokens_per_req: int | None = None,
    ) -> tuple[bool, DecodeInputs | None, Exception | None]:
        """Validate all target layers and prepare geometry across ranks before entering HCCL."""
        first_inputs = None
        local_error: Exception | None = None
        try:
            import torch

            rows = int(hidden_states.shape[0]) if hasattr(hidden_states, "shape") else 0
            stream = torch.npu.current_stream(hidden_states.device) if rows > 0 and hasattr(torch, "npu") else None
            for layer, backend in self.layer_entries:
                compact = hasattr(backend.session, "forward_layer")
                if layer is first_layer:
                    decoded = prepare_decode_inputs(
                        layer,
                        forward_context,
                        hidden_states,
                        residual,
                        post,
                        comb,
                        execution_mode=execution_mode,
                        scheduler_pure_decode=scheduler_pure_decode,
                        step_cache=step_cache,
                        compact_strided_conv=compact,
                        expected_physical_rows=expected_physical_rows,
                        expected_actual_rows=expected_actual_rows,
                        expected_tokens_per_req=expected_tokens_per_req,
                    )
                    backend.validate(layer, decoded, hidden_states, residual, post, comb)
                    first_inputs = decoded
                else:
                    # Validate non-first layer metadata & KV cache layout using dummy placeholders
                    # matching first layer's incoming mHC shapes.
                    decoded = prepare_decode_inputs(
                        layer,
                        forward_context,
                        hidden_states,
                        hidden_states,
                        hidden_states,
                        hidden_states,
                        execution_mode=execution_mode,
                        scheduler_pure_decode=scheduler_pure_decode,
                        step_cache=step_cache,
                        compact_strided_conv=compact,
                        expected_physical_rows=expected_physical_rows,
                        expected_actual_rows=expected_actual_rows,
                        expected_tokens_per_req=expected_tokens_per_req,
                    )
                    backend.validate_static_once(layer)
                if hasattr(backend.session, "ensure_geometry"):
                    binding = backend.session.ensure_geometry(decoded.rows, stream)
                    if decoded.tokens_per_req > 1 and hasattr(backend.session, "ensure_spec_buffers"):
                        backend.session.ensure_spec_buffers(binding, decoded.tokens_per_req)
        except Exception as exc:
            local_error = exc
        scratch = self.pool.get_preflight_scratch() if self.pool is not None else None
        accepted = coordinate_layer_preflight(
            local_error,
            scheduler_pure_decode,
            self.control_device,
            self.control_group,
            scratch=scratch,
        )
        if not accepted:
            return False, None, local_error
        if local_error is not None or first_inputs is None:
            raise MegaKernelCollectiveError("coordinator accepted an unsupported step; abort job")
        return True, first_inputs, None

    def finalize_step(self, *, local_error: Exception | None = None, coordinate_error: bool = False) -> None:
        if self.defer_state_commit and self.pool is not None:
            if local_error is None:
                self.pool.finalize_step(self.control_device, self.control_group)
            else:
                self.pool.finalize_step(self.control_device, self.control_group, local_error=local_error)
        elif coordinate_error or local_error is not None:
            agree_or_abort(local_error, self.control_device, self.control_group, "model final layer contraction")
            if local_error is not None:
                raise local_error


def _advance_moe_layer_index(layer: Any, forward_context: Any | None = None) -> None:
    """Keep vLLM's ForwardContext.moe_layer_index aligned when MegaKernel bypasses MoERunner.

    On torch < 2.11 with fast_moe_cold_start enabled, upstream vLLM resolves MoE
    custom ops sequentially via ``forward_context.all_moe_layers[moe_layer_index]``
    and increments ``moe_layer_index`` per MoE call. Bypassing a replaced MoE layer
    without advancing this cursor causes later non-replaced MoE layers (such as
    MLA+MoE layers when only KDA layers use MegaKernel) to execute the wrong layer.
    """
    if forward_context is None:
        try:
            import vllm.forward_context as fc_mod

            is_avail = getattr(fc_mod, "is_forward_context_available", None)
            if callable(is_avail) and not is_avail():
                return
            forward_context = fc_mod.get_forward_context()
        except Exception:
            return
    all_moe_layers = getattr(forward_context, "all_moe_layers", None)
    if not all_moe_layers:
        return
    moe_runner = getattr(getattr(layer, "mlp", None), "experts", None)
    encode_name = getattr(moe_runner, "_encode_layer_name", None)
    if callable(encode_name):
        try:
            if encode_name() != "from_forward_context":
                return
        except Exception:
            return
    layer_name = getattr(moe_runner, "layer_name", None)
    if not isinstance(layer_name, str):
        return
    idx = getattr(forward_context, "moe_layer_index", None)
    if type(idx) is int and 0 <= idx < len(all_moe_layers) and all_moe_layers[idx] == layer_name:
        forward_context.moe_layer_index = idx + 1


class DecodeLayerAdapter:
    """Wrap one existing layer, coordinating the decision before any MC2 launch."""

    def __init__(
        self,
        backend: Callable[..., Any],
        coordinate: Callable[..., bool],
        execution_mode: Callable[[], str],
        decode_evidence: Callable[[Any], bool],
        benchmark: Callable[..., bool] | None = None,
        coordinator: StepDecodeCoordinator | None = None,
    ):
        if not all(callable(f) for f in (backend, coordinate, execution_mode, decode_evidence)):
            raise TypeError("backend, coordinator and execution mode are required")
        self.backend, self.coordinate, self.execution_mode = backend, coordinate, execution_mode
        self.decode_evidence = decode_evidence
        if benchmark is not None and not callable(benchmark):
            raise TypeError("benchmark must be callable")
        self.benchmark = benchmark
        self.coordinator = coordinator
        self._benchmark_active = False
        self._benchmark_done = False

    def install(
        self,
        layer: Any,
        *,
        use_custom_op: bool = False,
        needs_output_buffer: bool = False,
        graph_controller: Any = None,
    ) -> None:
        """Wrap layer.forward with MegaKernel decode dispatch and optional custom-op/FULL-graph routing."""
        if hasattr(layer, "_megakernel_original_forward"):
            raise RuntimeError("already installed")
        import torch

        original = layer.forward
        stats = {"hits": 0, "nondecode": 0, "group_fallback": 0}
        layer._megakernel_stats = stats
        adapter = self
        execution_lock = threading.Lock()

        def forward_impl(
            this: Any, positions: Any, hidden_states: Any, residual: Any = None, post: Any = None, comb: Any = None
        ):
            """Dispatch a decoder layer through FULL graph capture, MegaKernel decode, or original fallback."""
            capture_plan = graph_controller.active_capture_plan() if graph_controller is not None else None
            if capture_plan is not None:
                binding = capture_plan.layer_bindings[this.layer_idx]
                slot_bufs = (
                    capture_plan.slot_buffers_for(this.layer_idx)
                    if hasattr(capture_plan, "slot_buffers_for")
                    else capture_plan
                )
                kv_cache = this.self_attn.kv_cache
                conv_state, recurrent_state = kv_cache
                if getattr(this.self_attn, "_conv_state_dim_first", False):
                    conv_state = conv_state.transpose(-1, -2)
                is_final_layer = this.layer_idx == this.num_hidden_layers - 1
                direct_prev_layers = getattr(capture_plan, "direct_prev_layers", ())
                direct_next_layers = getattr(capture_plan, "direct_next_layers", ())
                consumes_direct_prev = this.layer_idx in direct_prev_layers
                produces_direct_next = (not is_final_layer) and (this.layer_idx in direct_next_layers)
                zero_copy_exit = getattr(graph_controller, "zero_copy_kda_exit", True)
                zero_copy_entry = (
                    capture_plan.tokens_per_req == 1
                    and (not consumes_direct_prev)
                    and not (this.layer_idx == 0 and post is None)
                    and bool(getattr(graph_controller, "zero_copy_kda_entry", False))
                )
                compact_mhc_boundary = bool(getattr(graph_controller, "compact_mhc_boundary", False))
                # At rows > 1, bank.non_status[17][:, :4] and [18][:, :16] have row stride 128
                # (non-contiguous), which aclnnHcPost rejects (EZ1009) at KDA->Native-MLA exits.
                # Keep zero-copy for all direct KDA->KDA links, custom-op output-buffer copies,
                # and rows == 1 (where stride-128 row-0 slices are already contiguous).
                skip_output_compact = (
                    capture_plan.tokens_per_req == 1
                    and (not is_final_layer)
                    and (
                        produces_direct_next
                        or (zero_copy_exit and binding.bucket.rows == 1)
                        or (use_custom_op and needs_output_buffer)
                    )
                )
                compact_mhc_exit = (
                    capture_plan.tokens_per_req == 1
                    and (not is_final_layer)
                    and (not produces_direct_next)
                    and (not skip_output_compact)
                    and zero_copy_exit
                    and compact_mhc_boundary
                )
                graph_kwargs: dict[str, Any] = {
                    "binding": binding,
                    "hidden_states": hidden_states,
                    "residual": residual,
                    "post": post,
                    "comb": comb,
                    "conv_state": conv_state,
                    "recurrent_state": recurrent_state,
                    "conv_slots_i64": slot_bufs.conv_slots_i64,
                    "rec_slots_i64": slot_bufs.rec_init_slots_i64,
                    "is_first_layer": (this.layer_idx == 0 and post is None),
                    "tokens_per_req": capture_plan.tokens_per_req,
                    "conv_offsets_i64": slot_bufs.conv_offsets_i64,
                    "reset_status": (
                        getattr(capture_plan, "status_slab_view", None) is None or capture_plan.tokens_per_req > 1
                    ),
                }
                if skip_output_compact:
                    graph_kwargs["skip_output_compact"] = True
                if zero_copy_entry:
                    graph_kwargs["zero_copy_entry"] = True
                    if compact_mhc_boundary:
                        graph_kwargs["compact_mhc_entry"] = True
                if compact_mhc_exit:
                    graph_kwargs["compact_mhc_exit"] = True
                if getattr(capture_plan, "in_graph_ssm_commit", False) and capture_plan.tokens_per_req == 1:
                    graph_kwargs["in_graph_ssm_commit"] = True
                out = adapter.backend.session.forward_layer_graph(**graph_kwargs)
                if is_final_layer:
                    out = _finish_final_layer(this, out, hidden_states.device, sync_stream=False)
                _advance_moe_layer_index(this)
                if not is_final_layer and use_custom_op and needs_output_buffer and produces_direct_next:
                    return None, None, None, None
                return out

            if not adapter.decode_evidence(this):
                stats["nondecode"] += 1
                return original(positions, hidden_states, residual, post, comb)

            from vllm.forward_context import get_forward_context

            coord = adapter.coordinator
            forward_context = get_forward_context()
            exec_mode = adapter.execution_mode()
            use_step_fast_path = coord is not None and not adapter._benchmark_active
            step_cache = (
                coord.gate.current_step_cache()
                if coord is not None and hasattr(coord.gate, "current_step_cache")
                else None
            )
            use_compact_conv = hasattr(getattr(adapter.backend, "session", None), "forward_layer")

            exp_phys_rows, exp_actual_rows, exp_tpr = (
                _expected_step_geometry(coord.gate, exec_mode) if coord is not None else (None, None, None)
            )
            total_input_tokens = int(hidden_states.shape[0])
            physical_tokens = total_input_tokens
            step_hidden, step_residual, step_post, step_comb = hidden_states, residual, post, comb
            if (
                exec_mode == "piecewise_graph"
                and exp_phys_rows is not None
                and exp_tpr is not None
                and 0 < exp_phys_rows * exp_tpr < total_input_tokens
            ):
                physical_tokens = exp_phys_rows * exp_tpr
                step_hidden = hidden_states[:physical_tokens]
                step_residual = None if residual is None else residual[:physical_tokens]
                step_post = None if post is None else post[:physical_tokens]
                step_comb = None if comb is None else comb[:physical_tokens]

            if use_step_fast_path:
                assert coord is not None
                if hasattr(coord.gate, "register_step_cleanup"):
                    coord.gate.register_step_cleanup(coord.on_step_exit)
                verdict = coord.gate.get_step_preflight()
                if verdict is None:
                    accepted, inputs, local_error = coord.preflight_all_layers(
                        first_layer=this,
                        forward_context=forward_context,
                        hidden_states=step_hidden,
                        residual=step_residual,
                        post=step_post,
                        comb=step_comb,
                        execution_mode=exec_mode,
                        scheduler_pure_decode=adapter.decode_evidence(this),
                        step_cache=step_cache,
                        expected_physical_rows=exp_phys_rows,
                        expected_actual_rows=exp_actual_rows,
                        expected_tokens_per_req=exp_tpr,
                    )
                    coord.gate.set_step_preflight("accepted" if accepted else "fallback")
                    if not accepted:
                        stats["group_fallback"] += 1
                        if stats["group_fallback"] == 1:
                            logger.warning(
                                "MegaKernel step used group fallback at layer %s; local reason: %s",
                                this.layer_idx,
                                local_error,
                            )
                        return original(positions, hidden_states, residual, post, comb)
                elif verdict == "fallback":
                    stats["group_fallback"] += 1
                    return original(positions, hidden_states, residual, post, comb)
                elif verdict == "accepted":
                    try:
                        inputs = prepare_decode_inputs(
                            this,
                            forward_context,
                            step_hidden,
                            step_residual,
                            step_post,
                            step_comb,
                            execution_mode=exec_mode,
                            scheduler_pure_decode=adapter.decode_evidence(this),
                            step_cache=step_cache,
                            compact_strided_conv=use_compact_conv,
                            expected_physical_rows=exp_phys_rows,
                            expected_actual_rows=exp_actual_rows,
                            expected_tokens_per_req=exp_tpr,
                        )
                        adapter.backend.validate(this, inputs, step_hidden, step_residual, step_post, step_comb)
                    except Exception as exc:
                        raise MegaKernelCollectiveError(
                            f"MegaKernel mid-step failure on layer {this.layer_idx} after group accept; abort job"
                        ) from exc
                else:
                    raise RuntimeError(f"unknown step preflight verdict: {verdict}")
            else:
                local_error = None
                inputs = None
                try:
                    inputs = prepare_decode_inputs(
                        this,
                        forward_context,
                        step_hidden,
                        step_residual,
                        step_post,
                        step_comb,
                        execution_mode=exec_mode,
                        scheduler_pure_decode=adapter.decode_evidence(this),
                        step_cache=step_cache,
                        compact_strided_conv=use_compact_conv,
                        expected_physical_rows=exp_phys_rows,
                        expected_actual_rows=exp_actual_rows,
                        expected_tokens_per_req=exp_tpr,
                    )
                except Exception as exc:
                    local_error = exc
                if local_error is None:
                    try:
                        adapter.backend.validate(this, inputs, step_hidden, step_residual, step_post, step_comb)
                    except Exception as exc:
                        local_error = exc
                if adapter._benchmark_active:
                    if local_error is not None or inputs is None:
                        raise (local_error or RuntimeError("benchmark layer preflight failed"))
                else:
                    accepted = adapter.coordinate(this, local_error)
                    if type(accepted) is not bool:
                        raise RuntimeError("coordinator returned no definite decision")
                    if not accepted:
                        stats["group_fallback"] += 1
                        if stats["group_fallback"] == 1:
                            logger.warning(
                                "MegaKernel layer %s used group fallback; local reason: %s",
                                this.layer_idx,
                                local_error,
                            )
                        return original(positions, hidden_states, residual, post, comb)
                    if local_error is not None or inputs is None:
                        raise RuntimeError("coordinator accepted an unsupported local call")

            if adapter.benchmark is not None and not adapter._benchmark_active and not adapter._benchmark_done:
                adapter._benchmark_active = True
                saved_pending = None
                if coord is not None and coord.pool is not None:
                    saved_pending = list(coord.pool._pending)
                    coord.pool._pending = []
                try:
                    completed = adapter.benchmark(
                        this, positions, step_hidden, step_residual, step_post, step_comb, inputs
                    )
                    if type(completed) is not bool:
                        raise RuntimeError("single-layer benchmark must return a completion flag")
                    adapter._benchmark_done = completed
                finally:
                    if saved_pending is not None:
                        coord.pool._pending = saved_pending
                    adapter._benchmark_active = False

            from vllm_ascend.models.glm5next.kda import (
                maybe_save_kv_layer_to_connector,
                record_attention_compute_start,
                wait_for_kv_layer_from_connector,
            )

            wait_for_kv_layer_from_connector(this.self_attn.prefix)
            record_attention_compute_start()
            deferred_final = (
                use_step_fast_path
                and coord is not None
                and this.layer_idx == coord.last_layer_idx
                and this.layer_idx == this.num_hidden_layers - 1
                and isinstance(adapter.backend, MegaKernelModelBackend)
            )
            if adapter._benchmark_active:
                defer_status = bool(getattr(this, "_megakernel_benchmark_defer_status", False)) and isinstance(
                    adapter.backend, MegaKernelModelBackend
                )
                bench_kwargs: dict[str, Any] = {
                    "defer_commit": False,
                    "capture_routes": None,
                    "clone_outputs": False,
                }
                if defer_status:
                    bench_kwargs["commit_without_sync"] = True
                out = adapter.backend(
                    this,
                    positions,
                    step_hidden,
                    step_residual,
                    step_post,
                    step_comb,
                    inputs,
                    **bench_kwargs,
                )
            elif coord is not None:
                backend_kwargs: dict[str, Any] = {
                    "defer_commit": coord.defer_state_commit,
                    "capture_routes": None,
                    "clone_outputs": False,
                }
                if deferred_final:
                    backend_kwargs["defer_final_contract"] = True
                out = adapter.backend(
                    this,
                    positions,
                    step_hidden,
                    step_residual,
                    step_post,
                    step_comb,
                    inputs,
                    **backend_kwargs,
                )
            else:
                out = adapter.backend(this, positions, step_hidden, step_residual, step_post, step_comb, inputs)
            if not isinstance(out, tuple) or len(out) != 4:
                raise RuntimeError("MC2 backend did not return the layer's four values")
            if deferred_final:
                assert coord is not None
                final_error: Exception | None = None
                try:
                    out = _finish_final_layer(this, out, step_hidden.device)
                except Exception as exc:
                    final_error = exc
                coord.finalize_step(local_error=final_error, coordinate_error=True)
                if final_error is not None:
                    raise final_error
                maybe_save_kv_layer_to_connector(this.self_attn.prefix, [])
            else:
                if use_step_fast_path and coord is not None and this.layer_idx == coord.last_layer_idx:
                    coord.finalize_step()
                maybe_save_kv_layer_to_connector(this.self_attn.prefix, [])
            if physical_tokens < total_input_tokens:
                out = tuple(_pad_zero_suffix(part, total_input_tokens, torch) for part in out)
            stats["hits"] += 1
            if not adapter._benchmark_active:
                _advance_moe_layer_index(this, forward_context)
            if stats["hits"] == 1:
                logger.info("MegaKernel layer %s first successful Decode call", this.layer_idx)
            return out

        def forward(
            this: Any, positions: Any, hidden_states: Any, residual: Any = None, post: Any = None, comb: Any = None
        ):
            if not execution_lock.acquire(blocking=False):
                raise RuntimeError("concurrent MegaKernel layer calls are unsupported; abort the distributed job")
            try:
                return forward_impl(this, positions, hidden_states, residual, post, comb)
            finally:
                execution_lock.release()

        layer._megakernel_original_forward = original
        layer._megakernel_session = getattr(adapter.backend, "session", None)
        layer._megakernel_benchmark_forward = types.MethodType(forward_impl, layer)

        if use_custom_op:
            _ensure_custom_ops_registered()
            prefix = getattr(getattr(layer, "self_attn", None), "prefix", None)
            if isinstance(prefix, str) and prefix:
                layer_key = f"megakernel:{prefix}:{layer.layer_idx}"
            else:
                layer_key = f"megakernel:layer_{layer.layer_idx}"
            _MEGAKERNEL_LAYER_REGISTRY[layer_key] = types.MethodType(forward, layer)
            layer._megakernel_layer_key = layer_key
            is_final = layer.layer_idx == layer.num_hidden_layers - 1
            hc_mult = int(getattr(layer, "n", 4))

            if needs_output_buffer:

                def custom_op_forward(
                    this: Any,
                    positions: Any,
                    hidden_states: Any,
                    residual: Any = None,
                    post: Any = None,
                    comb: Any = None,
                ):
                    del this
                    out_hidden = torch.empty_like(hidden_states)
                    if is_final:
                        torch.ops.vllm.glm5next_megakernel_final_layer_forward_with_output(
                            positions,
                            hidden_states,
                            residual,
                            post,
                            comb,
                            out_hidden,
                            layer_key,
                        )
                        return out_hidden, None, None, None
                    out_residual = hidden_states.new_empty((hidden_states.shape[0], hc_mult, hidden_states.shape[1]))
                    out_post = torch.empty(
                        (hidden_states.shape[0], hc_mult, 1), dtype=torch.float32, device=hidden_states.device
                    )
                    out_comb = torch.empty(
                        (hidden_states.shape[0], hc_mult, hc_mult), dtype=torch.float32, device=hidden_states.device
                    )
                    torch.ops.vllm.glm5next_megakernel_layer_forward_with_output(
                        positions,
                        hidden_states,
                        residual,
                        post,
                        comb,
                        out_hidden,
                        out_residual,
                        out_post,
                        out_comb,
                        layer_key,
                    )
                    return out_hidden, out_residual, out_post, out_comb
            else:

                def custom_op_forward(
                    this: Any,
                    positions: Any,
                    hidden_states: Any,
                    residual: Any = None,
                    post: Any = None,
                    comb: Any = None,
                ):
                    del this
                    if is_final:
                        out_hidden = torch.ops.vllm.glm5next_megakernel_final_layer_forward(
                            positions,
                            hidden_states,
                            residual,
                            post,
                            comb,
                            layer_key,
                        )
                        return out_hidden, None, None, None
                    return torch.ops.vllm.glm5next_megakernel_layer_forward(
                        positions,
                        hidden_states,
                        residual,
                        post,
                        comb,
                        hc_mult,
                        layer_key,
                    )

            layer.forward = types.MethodType(custom_op_forward, layer)
        else:
            layer.forward = types.MethodType(forward, layer)


def _copy_live_kda_slots(cache: Any, state_indices: Any) -> tuple[Any, Any]:
    """Build temporary KDA pools containing only this step's live state slots."""
    import torch

    if len(cache) != 2 or state_indices.ndim != 2 or state_indices.shape[1] != 2:
        raise ValueError("invalid KDA cache or state-index mapping")
    result = []
    for column, source in enumerate(cache):
        slots = state_indices[:, column].to(dtype=torch.int64)
        target = torch.empty_like(source)
        target.index_copy_(0, slots, source.index_select(0, slots))
        result.append(target)
    return result[0], result[1]


def _aligned_mhc_buffers(rows: int, dtype: Any, device: Any, aligned_empty: Callable[..., Any]) -> tuple[Any, Any]:
    """Allocate disjoint, independently aligned post and combination buffers."""
    mixing = aligned_empty((2, rows, 128), dtype, device)
    mixing.zero_()
    return mixing[0], mixing[1]


class _MhcBufferCache:
    """Reuse the last layer-local geometry; callers serialize layer execution."""

    def __init__(self):
        self.key = None
        self.buffers = None

    def get(self, rows: int, dtype: Any, device: Any, aligned_empty: Callable[..., Any]) -> tuple[Any, Any]:
        key = (rows, dtype, device)
        if key != self.key:
            self.buffers = _aligned_mhc_buffers(rows, dtype, device, aligned_empty)
            self.key = key
        else:
            for value in self.buffers:
                value.zero_()
        return self.buffers


def _validate_internal_router(layer: Any, router: Any) -> None:
    """Reject model routing features that the MC2 internal router cannot implement."""
    routed = layer.mlp.experts.routed_experts
    if router is None or type(router).__name__ not in ("AscendFusedTopKRouter", "AscendGroupedTopKRouter"):
        raise UnsupportedDecode("MC2 internal routing requires a known Ascend top-k router")
    if type(router).__name__ == "AscendGroupedTopKRouter" and getattr(router, "use_grouped_topk", None) is not True:
        raise UnsupportedDecode("ungrouped native router uses different correction-bias weight semantics")
    if (
        getattr(router, "top_k", None) != 8
        or getattr(router, "scoring_func", None) != "sigmoid"
        or getattr(router, "renormalize", None) is not True
        or getattr(router, "routed_scaling_factor", None) != 2.5
        or getattr(router, "num_expert_group", None) not in (None, 1)
        or getattr(router, "topk_group", None) not in (None, 1)
    ):
        raise UnsupportedDecode("model router configuration differs from MC2 sigmoid top-8 contract")
    if any(
        getattr(router, field, None) is not None
        for field in ("eplb_state", "custom_routing_function", "tid2eid", "bias_vl")
    ):
        raise UnsupportedDecode("MC2 internal routing does not implement custom routing or EPLB")
    if getattr(routed, "log2phy", None) is not None or getattr(routed, "mix_placement", False):
        raise UnsupportedDecode("MC2 internal routing does not implement expert remapping or mixed placement")
    if getattr(router, "num_fused_shared_experts", 0):
        raise UnsupportedDecode("MC2 internal routing does not append shared expert IDs")
    if getattr(router, "e_score_correction_bias", None) is not getattr(layer.mlp.gate, "e_score_correction_bias", None):
        raise UnsupportedDecode("MC2 internal routing requires the model gate correction bias")
    if getattr(layer.mlp.gate, "e_score_correction_bias", None) is None:
        raise UnsupportedDecode("MC2 internal routing requires a correction bias")


def _finish_final_layer(
    layer: Any, result: tuple[Any, Any, Any, Any], device: Any, *, sync_stream: bool = True
) -> tuple[Any, Any, Any, Any]:
    """Apply final-layer mHC post/contract and optionally ensure device stream completion."""
    import torch

    from vllm_ascend.models.glm5next.ops.mhc_ops import hc_contract

    output, ffn_residual, ffn_post, ffn_comb = result
    output = hc_contract(layer.hc_post(output, ffn_residual, ffn_post, ffn_comb), layer.n)
    if sync_stream and hasattr(torch, "npu"):
        stream = torch.npu.current_stream(device)
        sync = getattr(stream, "synchronize", None)
        if callable(sync):
            sync()
    return output, None, None, None


class MegaKernelModelBackend:
    """Assemble real model tensors and invoke a group-bound MC2 session."""

    def __init__(
        self,
        session: Any,
        static_weights: dict[str, Any],
        attrs: dict[str, Any],
        identity_factory: Callable[..., Any],
    ):
        if not callable(getattr(session, "forward", None)) or not callable(identity_factory):
            raise TypeError("MC2 session and model identity factory are required")
        self.session, self.static_weights, self.attrs = session, dict(static_weights), dict(attrs)
        self.identity_factory = identity_factory
        self._mhc_buffer_cache = _MhcBufferCache()
        self._static_validated = False

    def validate_static_once(self, layer: Any) -> None:
        if self._static_validated:
            return
        self.validate_static(layer)
        self._static_validated = True

    def validate_static(self, layer: Any) -> None:
        if not self.static_weights:
            raise UnsupportedDecode("MC2 static weights are unavailable")
        if self.attrs.get("stage_limit") != self.session.bridge.stage_limit:
            raise UnsupportedDecode("MC2 stage limit differs from the configured bridge")
        if getattr(self.session, "dense_tp", False) and not getattr(layer, "_mlp_is_moe", False):
            mlp = getattr(layer, "mlp", None)
            if mlp is None or getattr(mlp, "gate_up_proj", None) is None or getattr(mlp, "down_proj", None) is None:
                raise UnsupportedDecode("dense KDA layer requires Glm5NextMLP with gate_up_proj and down_proj")
            if getattr(mlp, "swiglu_limit", None) != 10.0:
                raise UnsupportedDecode("dense KDA MLP activation clamp differs from MC2 limit 10")
            return
        runner = layer.mlp.experts
        routed = getattr(runner, "routed_experts", None)
        if not callable(getattr(routed, "_select_experts", None)):
            raise UnsupportedDecode("vLLM runner does not expose the verified router path")
        if getattr(runner, "is_internal_router", None) is True and not callable(
            getattr(runner, "_compute_router_logits", None)
        ):
            raise UnsupportedDecode("vLLM runner does not expose its internal gate path")
        if getattr(runner, "is_internal_router", None) is not True and not callable(layer.mlp.gate):
            raise UnsupportedDecode("vLLM model does not expose its gate")
        router = getattr(routed, "router", None)
        if getattr(router, "routed_scaling_factor", None) != getattr(layer.mlp, "routed_scaling_factor", None):
            raise UnsupportedDecode("vLLM router and model routed scales differ")
        from vllm_ascend.ascend_config import get_ascend_config

        if getattr(get_ascend_config(), "enable_force_eplb", False):
            raise UnsupportedDecode("MC2 internal routing does not support forced expert load balancing")
        _validate_internal_router(layer, router)
        routed_cfg = getattr(routed, "moe_config", None)
        if (
            getattr(layer.mlp.shared_experts, "swiglu_limit", None) != 10.0
            or getattr(routed_cfg, "swiglu_limit", None) != 10.0
        ):
            raise UnsupportedDecode("model expert activation clamp differs from MC2 limit 10")

    def validate(
        self, layer: Any, decode: DecodeInputs, hidden_states: Any, residual: Any, post: Any, comb: Any
    ) -> None:
        from vllm.distributed.kv_transfer import has_kv_transfer_group

        rows = decode.rows
        tokens_per_req = getattr(decode, "tokens_per_req", 1)
        if rows < 1 or tokens_per_req < 1:
            raise UnsupportedDecode("MC2 active rows are unavailable")
        expected_tokens = rows * tokens_per_req
        self.validate_static_once(layer)
        if tuple(hidden_states.shape) != (expected_tokens, 4096):
            raise UnsupportedDecode("hidden state does not match the MC2 ABI")
        first = layer.layer_idx == 0 and post is None
        if not first:
            if tuple(residual.shape) != (expected_tokens, 4, 4096):
                raise UnsupportedDecode("mHC residual does not match the MC2 ABI")
            if tuple(post.shape) != (expected_tokens, 4, 1) or tuple(comb.shape) != (expected_tokens, 4, 4):
                raise UnsupportedDecode("incoming mHC mixing tensors do not match the model contract")
        if has_kv_transfer_group():
            raise UnsupportedDecode("MC2 adapter does not support a KV transfer connector")

    def __call__(
        self,
        layer: Any,
        positions: Any,
        hidden_states: Any,
        residual: Any,
        post: Any,
        comb: Any,
        decode: DecodeInputs,
        *,
        defer_commit: bool | None = None,
        capture_routes: bool | None = None,
        clone_outputs: bool = False,
        defer_final_contract: bool = False,
        commit_without_sync: bool = False,
    ) -> tuple[Any, Any, Any, Any]:
        del positions
        import torch

        if hasattr(self.session, "forward_layer"):
            conv_slots_i64 = (
                decode.conv_slots_i64
                if decode.conv_slots_i64 is not None
                else decode.state_indices[:, 0].to(dtype=torch.int64)
            )
            rec_slots_i64 = (
                decode.recurrent_slots_i64
                if decode.recurrent_slots_i64 is not None
                else decode.state_indices[:, 1].to(dtype=torch.int64)
            )
            forward_kwargs: dict[str, Any] = {
                "hidden_states": hidden_states,
                "residual": residual,
                "post": post,
                "comb": comb,
                "conv_state": decode.conv_state,
                "recurrent_state": decode.recurrent_state,
                "conv_slots_i64": conv_slots_i64,
                "rec_slots_i64": rec_slots_i64,
                "is_first_layer": (layer.layer_idx == 0 and post is None),
                "conv_writeback": decode.conv_writeback,
                "capture_routes": capture_routes,
                "defer_commit": defer_commit,
                "clone_outputs": clone_outputs,
            }
            if commit_without_sync:
                forward_kwargs["commit_without_sync"] = True
            actual_rows = getattr(decode, "actual_rows", 0) or decode.rows
            tokens_per_req = getattr(decode, "tokens_per_req", 1)
            if actual_rows != decode.rows or tokens_per_req > 1:
                forward_kwargs["active_rows"] = actual_rows
            if tokens_per_req > 1:
                forward_kwargs["tokens_per_req"] = tokens_per_req
                forward_kwargs["conv_offsets_i64"] = decode.conv_offsets_i64
                forward_kwargs["spec_rec_slots_i64"] = decode.spec_rec_slots_i64
            result = self.session.forward_layer(**forward_kwargs)
            if layer.layer_idx == layer.num_hidden_layers - 1 and not defer_final_contract:
                if commit_without_sync:
                    return _finish_final_layer(layer, result, hidden_states.device, sync_stream=False)
                final_error: Exception | None = None
                try:
                    result = _finish_final_layer(layer, result, hidden_states.device)
                except Exception as exc:
                    final_error = exc
                agree_or_abort(
                    final_error,
                    self.session.config.control_device,
                    self.session.config.control_group,
                    "model final layer contraction",
                )
                if final_error is not None:
                    raise final_error
                return result
            return result

        if getattr(decode, "tokens_per_req", 1) > 1 or getattr(decode, "actual_rows", 0) not in (0, decode.rows):
            raise UnsupportedDecode("legacy forward session does not support padded or speculative steps")

        rows = decode.rows
        error = None
        try:
            padded_post, padded_comb = self._mhc_buffer_cache.get(
                rows, torch.float32, hidden_states.device, aligned_empty
            )
            if layer.layer_idx == 0 and post is None:
                # Layer 0 has no prior deferred hc_post: synthesize identity (x=expand(h,4),
                # post_h_out=0, post_h_post=0, post_h_res=I_4) so fused hc_post_pre equals hc_pre(hc_expand(h)).
                model_residual = hidden_states.unsqueeze(1).expand(-1, 4, -1).contiguous()
                model_post_out = torch.zeros_like(hidden_states)
                identity_eye = torch.eye(4, dtype=torch.float32, device=hidden_states.device)
                padded_comb[:, :16].copy_(identity_eye.reshape(1, 16).expand(rows, -1))
            else:
                model_residual = residual
                model_post_out = hidden_states
                padded_post[:, :4].copy_(post.reshape(rows, 4))
                padded_comb[:, :16].copy_(comb.reshape(rows, 16))
            inputs = {name: None for name in MC2_INPUT_NAMES}
            inputs.update(self.static_weights)
            inputs.update(
                x=model_residual,
                post_h_out=model_post_out,
                post_h_post=padded_post,
                post_h_res=padded_comb,
                conv_state=decode.conv_state,
                recurrent_state=decode.recurrent_state,
                cu_seqlens=decode.cu_seqlens,
                state_indices=decode.state_indices,
            )
            if set(inputs) != set(MC2_INPUT_NAMES):
                raise RuntimeError("mapped inputs differ from MC2 ABI")
            identity = self.identity_factory(layer, decode)
        except Exception as exc:
            error = exc
        agree_or_abort(
            error, self.session.config.control_device, self.session.config.control_group, "model input preparation"
        )
        if error is not None:
            raise error
        result = self.session.forward(inputs, self.attrs, identity, validated_step=True)
        error = None
        try:
            if decode.conv_writeback is not None:
                decode.conv_writeback.copy_(decode.conv_state)
                torch.npu.current_stream(hidden_states.device).synchronize()
        except Exception as exc:
            error = exc
        agree_or_abort(
            error,
            self.session.config.control_device,
            self.session.config.control_group,
            "model convolution state writeback",
        )
        if error is not None:
            raise error
        if layer.layer_idx == layer.num_hidden_layers - 1:
            final_error = None
            try:
                result = _finish_final_layer(layer, result, hidden_states.device)
            except Exception as exc:
                final_error = exc
            agree_or_abort(
                final_error,
                self.session.config.control_device,
                self.session.config.control_group,
                "model final layer contraction",
            )
            if final_error is not None:
                raise final_error
            return result
        return result


def _current_virtual_engine() -> int:
    try:
        from vllm.forward_context import get_forward_context
    except ImportError:
        return 0
    try:
        ctx = get_forward_context()
    except AssertionError:
        return 0
    ve = getattr(ctx, "virtual_engine", 0)
    if ve is None:
        return 0
    if isinstance(ve, bool) or not isinstance(ve, int) or ve < 0:
        raise UnsupportedDecode(f"FULL_MLA invalid virtual_engine index: {ve!r}")
    return ve


def _unwrap_mla_kv_cache(cache: Any) -> Any:
    """Unwrap real vLLM NoPE main MLA cache containers without silently dropping RoPE/offload tensors."""
    import torch

    if cache is None or isinstance(cache, torch.Tensor):
        return cache
    if isinstance(cache, tuple):
        if len(cache) == 1 and isinstance(cache[0], torch.Tensor):
            return cache[0]
        if len(cache) == 2 and isinstance(cache[0], torch.Tensor) and isinstance(cache[1], torch.Tensor):
            if cache[1].numel() == 0:
                return cache[0]
            raise UnsupportedDecode("FULL_MLA pure NoPE does not support non-empty secondary/RoPE kv_cache tensor")
        raise UnsupportedDecode(f"FULL_MLA unsupported kv_cache tuple container (len={len(cache)})")
    if isinstance(cache, list):
        if not cache:
            raise UnsupportedDecode("FULL_MLA kv_cache container is empty")
        ve = _current_virtual_engine()
        if all(isinstance(entry, (list, tuple)) for entry in cache):
            if ve >= len(cache):
                raise UnsupportedDecode(f"FULL_MLA kv_cache virtual_engine {ve} out of range (len={len(cache)})")
            entry = cache[ve]
            if len(entry) == 1 and isinstance(entry[0], torch.Tensor):
                return entry[0]
            if len(entry) == 2 and isinstance(entry[0], torch.Tensor) and isinstance(entry[1], torch.Tensor):
                if entry[1].numel() == 0:
                    return entry[0]
                raise UnsupportedDecode("FULL_MLA pure NoPE does not support non-empty secondary/RoPE kv_cache tensor")
            raise UnsupportedDecode(f"FULL_MLA unsupported kv_cache entry container (len={len(entry)})")
        if all(isinstance(entry, torch.Tensor) for entry in cache):
            if len(cache) == 2 and cache[1].numel() == 0:
                if ve != 0:
                    raise UnsupportedDecode(f"FULL_MLA kv_cache virtual_engine {ve} out of range for single [k, rope]")
                return cache[0]
            if len(cache) == 2 and (cache[0].shape != cache[1].shape or cache[0].dtype != cache[1].dtype):
                raise UnsupportedDecode("FULL_MLA pure NoPE does not support non-empty secondary/RoPE kv_cache tensor")
            if len(cache) > 2 and any(t.shape != cache[0].shape or t.dtype != cache[0].dtype for t in cache[1:]):
                raise UnsupportedDecode(f"FULL_MLA unsupported heterogeneous kv_cache list (len={len(cache)})")
            if ve >= len(cache):
                raise UnsupportedDecode(f"FULL_MLA kv_cache virtual_engine {ve} out of range (len={len(cache)})")
            return cache[ve]
        raise UnsupportedDecode("FULL_MLA unsupported kv_cache list container")
    raise UnsupportedDecode(f"FULL_MLA unsupported kv_cache container type {type(cache).__name__}")


def _unwrap_single_tensor_cache(cache: Any, label: str) -> Any:
    """Unwrap virtual-engine list / 1-element container strictly rejecting 2-tuple quantized key+scale caches."""
    import torch

    if cache is None or isinstance(cache, torch.Tensor):
        return cache
    entry: Any = cache
    if isinstance(cache, list):
        if not cache:
            raise UnsupportedDecode(f"FULL_MLA {label} container is empty")
        ve = _current_virtual_engine()
        if ve >= len(cache):
            raise UnsupportedDecode(f"FULL_MLA {label} virtual_engine {ve} out of range (len={len(cache)})")
        entry = cache[ve]
    if isinstance(entry, torch.Tensor):
        return entry
    if isinstance(entry, (tuple, list)):
        if len(entry) == 1 and isinstance(entry[0], torch.Tensor):
            return entry[0]
        raise UnsupportedDecode(
            f"FULL_MLA {label} requires a single unquantized cache tensor "
            f"(got {len(entry)} tensors; quantized key+scale caches are unsupported)"
        )
    raise UnsupportedDecode(f"FULL_MLA {label} has unsupported cache container type {type(entry).__name__}")


def _normalize_dense_bf16_mla_cache(tensor: Any, expected_width: int, label: str) -> Any:
    """Zero-copy normalize real 4D BF16 [blocks, block_size, 1, W] caches to dense 3D [blocks, block_size, W]."""
    import torch

    if not isinstance(tensor, torch.Tensor) or tensor.numel() == 0 or tensor.ndim != 4:
        return tensor
    if tensor.dtype != torch.bfloat16 or int(tensor.shape[2]) != 1 or int(tensor.shape[3]) != expected_width:
        raise UnsupportedDecode(
            f"FULL_MLA requires dense BF16 {label} [blocks, block_size, 1, {expected_width}], got "
            f"{tensor.dtype} shape={tuple(tensor.shape)}"
        )
    block_size = int(tensor.shape[1])
    expected_strides = (block_size * expected_width, expected_width, expected_width, 1)
    if not tensor.is_contiguous() or tuple(int(s) for s in tensor.stride()) != expected_strides:
        raise UnsupportedDecode(
            f"FULL_MLA requires contiguous dense {label} without page padding, got "
            f"shape={tuple(tensor.shape)} stride={tuple(tensor.stride())}"
        )
    view_3d = tensor.squeeze(2)
    if (
        view_3d.data_ptr() != tensor.data_ptr()
        or view_3d.storage_offset() != tensor.storage_offset()
        or not view_3d.is_contiguous()
    ):
        raise UnsupportedDecode(f"FULL_MLA {label} 4D->3D normalization unexpectedly copied storage")
    return view_3d


def _extract_mla_kv_caches(layer: Any) -> tuple[Any, Any, Any]:
    """Return normalized (kv_cache, idx_k_cache, idx_tail_cache) from a Glm5NextDecoderLayer(layer_kind='mla')."""
    attn = layer.self_attn
    mla_inner = getattr(getattr(attn, "mla_attn", None), "mla_attn", None)
    kv_cache = _unwrap_mla_kv_cache(
        getattr(mla_inner, "kv_cache", None) if mla_inner is not None else getattr(attn, "kv_cache", None)
    )
    indexer = getattr(attn, "indexer", None)
    idx_k_cache = _unwrap_single_tensor_cache(
        getattr(getattr(indexer, "k_cache", None), "kv_cache", None) if indexer is not None else None,
        "idx_k_cache",
    )
    idx_tail_cache = _unwrap_single_tensor_cache(
        getattr(getattr(indexer, "tail_cache", None), "kv_cache", None) if indexer is not None else None,
        "idx_tail_cache",
    )
    kv_rank = int(getattr(attn, "kv_lora_rank", 512))
    idx_d = int(getattr(indexer, "head_dim", 128)) if indexer is not None else 128
    kv_cache = _normalize_dense_bf16_mla_cache(kv_cache, kv_rank, "kv_cache")
    idx_k_cache = _normalize_dense_bf16_mla_cache(idx_k_cache, idx_d, "idx_k_cache")
    return kv_cache, idx_k_cache, idx_tail_cache


def _resolve_mla_metadata_key(attn: Any, mla_inner: Any) -> str | None:
    """Resolve the attn_metadata key matching real vLLM-Ascend MLAForward (layer_name first, prefix fallback)."""
    for candidate in (
        getattr(mla_inner, "layer_name", None),
        getattr(getattr(mla_inner, "impl", None), "layer_name", None),
        getattr(mla_inner, "prefix", None),
        getattr(attn, "prefix", None),
    ):
        if isinstance(candidate, str) and candidate:
            return candidate
    return None


def _validate_mla_cache_layouts(
    layer: Any,
    kv_cache: Any,
    idx_k_cache: Any,
    idx_tail_cache: Any,
    *,
    allow_unbound: bool = False,
) -> None:
    """Verify MLA/Indexer KV cache dtypes, ranks, shapes, and strides against the dense MegaKernel ABI."""
    import torch

    attn = layer.self_attn
    indexer = getattr(attn, "indexer", None)
    kv_rank = int(getattr(attn, "kv_lora_rank", 512))
    idx_d = int(getattr(indexer, "head_dim", 128)) if indexer is not None else 128

    if isinstance(kv_cache, torch.Tensor) and kv_cache.numel() > 0:
        if kv_cache.ndim == 4:
            kv_cache = _normalize_dense_bf16_mla_cache(kv_cache, kv_rank, "kv_cache")
        if kv_cache.dtype != torch.bfloat16 or kv_cache.ndim != 3 or int(kv_cache.shape[2]) != kv_rank:
            raise UnsupportedDecode(
                f"FULL_MLA requires 3D BF16 kv_cache [blocks, block_size, {kv_rank}], got "
                f"{kv_cache.dtype} {tuple(kv_cache.shape)}"
            )
        if not kv_cache.is_contiguous():
            raise UnsupportedDecode(
                "FULL_MLA requires contiguous kv_cache (hybrid page-padded strided kv_cache is unsupported)"
            )
    elif not allow_unbound:
        raise UnsupportedDecode("FULL_MLA requires bound BF16 kv_cache")

    if isinstance(idx_k_cache, torch.Tensor) and idx_k_cache.numel() > 0:
        if idx_k_cache.ndim == 4:
            idx_k_cache = _normalize_dense_bf16_mla_cache(idx_k_cache, idx_d, "idx_k_cache")
        if idx_k_cache.dtype != torch.bfloat16 or idx_k_cache.ndim != 3 or int(idx_k_cache.shape[2]) != idx_d:
            raise UnsupportedDecode(
                f"FULL_MLA requires 3D BF16 idx_k_cache [blocks, block_size, {idx_d}], got "
                f"{idx_k_cache.dtype} {tuple(idx_k_cache.shape)}"
            )
        if not idx_k_cache.is_contiguous():
            raise UnsupportedDecode("FULL_MLA requires contiguous idx_k_cache")
    elif not allow_unbound:
        raise UnsupportedDecode("FULL_MLA requires bound BF16 idx_k_cache")

    if isinstance(idx_tail_cache, torch.Tensor) and idx_tail_cache.numel() > 0:
        tail_d = 2 * idx_d
        min_ring_cap = max(4, int(getattr(indexer, "index_kpool", 4)) if indexer is not None else 4)
        if (
            idx_tail_cache.dtype != torch.float32
            or idx_tail_cache.ndim != 3
            or int(idx_tail_cache.shape[1]) < min_ring_cap
            or int(idx_tail_cache.shape[2]) != tail_d
            or int(idx_tail_cache.stride(2)) != 1
            or int(idx_tail_cache.stride(1)) != tail_d
            or int(idx_tail_cache.stride(0)) < int(idx_tail_cache.shape[1]) * tail_d
            or int(idx_tail_cache.stride(0)) % tail_d != 0
        ):
            raise UnsupportedDecode(
                f"FULL_MLA requires 3D FP32 [blocks, cap>={min_ring_cap}, {tail_d}] idx_tail_cache with "
                f"{tail_d}-aligned stride, got {idx_tail_cache.dtype} shape={tuple(idx_tail_cache.shape)} "
                f"stride={tuple(idx_tail_cache.stride())}"
            )
        num_tail_blocks = int(idx_tail_cache.shape[0])
        if num_tail_blocks > 0 and idx_tail_cache.device.type != "meta":
            s0 = int(idx_tail_cache.stride(0))
            required_bytes = (int(idx_tail_cache.storage_offset()) + num_tail_blocks * s0) * int(
                idx_tail_cache.element_size()
            )
            storage_bytes = int(idx_tail_cache.untyped_storage().nbytes())
            if required_bytes > storage_bytes:
                raise UnsupportedDecode(
                    f"FULL_MLA idx_tail_cache strided page span ({required_bytes} B) exceeds "
                    f"physical storage ({storage_bytes} B)"
                )
    elif not allow_unbound:
        raise UnsupportedDecode("FULL_MLA requires bound 3D FP32 idx_tail_cache")


def extract_mla_step_metadata(
    layer: Any,
    attn_metadata: Any,
    positions: Any,
    *,
    actual_rows: int,
    max_rows: int | None = None,
) -> dict[str, Any]:
    """Extract pure-decode MLA + KPool-4 Indexer step metadata from vLLM forward_context.attn_metadata.

    Raises UnsupportedDecode whenever the step uses prefill, spec decode (T>1), PCP/DCP,
    TP row sharding, skip_topk, missing metadata, or non-contiguous/unsupported cache layouts
    so callers fall back cleanly.
    """
    import torch

    if not isinstance(attn_metadata, dict):
        raise UnsupportedDecode("MLA runtime attention metadata dict is unavailable")
    attn = layer.self_attn
    if getattr(attn, "pcp_size", 1) not in (None, 1) or getattr(attn, "dcp_size", 1) not in (None, 1):
        raise UnsupportedDecode("MLA MegaKernel does not support PCP/DCP")
    mla_inner = getattr(getattr(attn, "mla_attn", None), "mla_attn", None)
    mla_prefix = _resolve_mla_metadata_key(attn, mla_inner)
    mla_meta = attn_metadata.get(mla_prefix) if isinstance(mla_prefix, str) else None
    if mla_meta is None:
        raise UnsupportedDecode(f"missing MLA attention metadata for prefix {mla_prefix!r}")
    if getattr(mla_meta, "num_prefills", 0) not in (0, None):
        raise UnsupportedDecode("MLA MegaKernel requires pure decode (num_prefills == 0)")
    if getattr(mla_meta, "num_spec_decodes", 0) not in (0, None):
        raise UnsupportedDecode("MLA MegaKernel does not support speculative multi-token decode")
    if getattr(mla_meta, "max_query_len", 1) not in (1, None):
        raise UnsupportedDecode("MLA MegaKernel requires single-token decode (max_query_len == 1)")
    # Note: AscendSFAMetadataBuilder unconditionally aliases `pcp_slot_mapping` to
    # `common_attn_metadata.slot_mapping` even when PCP/DCP is disabled (`pcp_size=1`,
    # `dcp_size=1`, `uses_pcp_sharded_layout=False`), so do not treat non-None
    # `pcp_slot_mapping` as an active PCP/DCP signal.
    if (
        getattr(mla_meta, "pcp_context", None) is not None
        or getattr(mla_meta, "dcp_context", None) is not None
        or getattr(mla_meta, "uses_pcp_sharded_layout", False)
        or getattr(mla_meta, "pcp_has_global_prefill", False)
        or getattr(mla_meta, "pcp_hidden_restore_indices", None) is not None
    ):
        raise UnsupportedDecode("MLA MegaKernel does not support PCP/DCP")
    if getattr(mla_meta, "skip_topk", False) or getattr(mla_meta, "index_share_for_mtp_iteration", False):
        raise UnsupportedDecode("MLA MegaKernel does not support skip_topk or MTP index sharing")
    num_actual = getattr(mla_meta, "num_actual_tokens", None)
    if num_actual is not None and int(num_actual) != int(actual_rows):
        raise UnsupportedDecode(
            f"MLA num_actual_tokens={num_actual} disagrees with single-token actual_rows={actual_rows}"
        )
    allowed_decode_counts = {int(actual_rows)}
    if max_rows is not None and int(max_rows) >= int(actual_rows):
        allowed_decode_counts.add(int(max_rows))
    num_decodes = getattr(mla_meta, "num_decodes", None)
    num_decode_tokens = getattr(mla_meta, "num_decode_tokens", None)
    if num_decodes is not None and int(num_decodes) not in allowed_decode_counts:
        raise UnsupportedDecode(
            f"MLA num_decodes={num_decodes} disagrees with actual_rows={actual_rows} / max_rows={max_rows}"
        )
    if num_decode_tokens is not None and int(num_decode_tokens) not in allowed_decode_counts:
        raise UnsupportedDecode(
            f"MLA num_decode_tokens={num_decode_tokens} disagrees with actual_rows={actual_rows} / max_rows={max_rows}"
        )
    if num_decodes is not None and num_decode_tokens is not None and int(num_decodes) != int(num_decode_tokens):
        raise UnsupportedDecode(f"MLA num_decodes={num_decodes} disagrees with num_decode_tokens={num_decode_tokens}")
    decode_meta = getattr(mla_meta, "decode", None) or mla_meta
    block_table = getattr(decode_meta, "block_table", None)
    if block_table is None:
        block_table = getattr(mla_meta, "block_tables", None)
    seq_lens = getattr(decode_meta, "seq_lens", None)
    if seq_lens is None:
        seq_lens = getattr(mla_meta, "seq_lens", None)
    slot_mapping = getattr(mla_meta, "slot_mapping", None)
    if slot_mapping is None:
        slot_mapping = getattr(decode_meta, "slot_mapping", None)
    if (
        not isinstance(block_table, torch.Tensor)
        or not isinstance(seq_lens, torch.Tensor)
        or not isinstance(slot_mapping, torch.Tensor)
    ):
        raise UnsupportedDecode("MLA decode metadata lacks block_table/seq_lens/slot_mapping tensors")

    kv_cache, idx_k_cache, idx_tail_cache = _extract_mla_kv_caches(layer)
    indexer = getattr(attn, "indexer", None)
    if indexer is None:
        raise UnsupportedDecode("MLA MegaKernel requires KPool-4 indexer module")
    _validate_mla_cache_layouts(layer, kv_cache, idx_k_cache, idx_tail_cache, allow_unbound=False)

    k_cache_mod = getattr(indexer, "k_cache", None)
    tail_cache_mod = getattr(indexer, "tail_cache", None)
    idx_prefix = getattr(k_cache_mod, "layer_name", None) or getattr(k_cache_mod, "prefix", None)
    tail_prefix = getattr(tail_cache_mod, "layer_name", None) or getattr(tail_cache_mod, "prefix", None)
    idx_meta = attn_metadata.get(idx_prefix) if isinstance(idx_prefix, str) else None
    tail_meta = attn_metadata.get(tail_prefix) if isinstance(tail_prefix, str) else None
    if idx_meta is None or tail_meta is None:
        raise UnsupportedDecode("missing Indexer KPool / tail metadata for MLA MegaKernel")
    if (
        getattr(idx_meta, "indexer_row_shard", None) is not None
        or getattr(idx_meta, "write_metadata", None) is not None
        or getattr(idx_meta, "skip_topk", False)
        or getattr(idx_meta, "index_share_for_mtp_iteration", False)
    ):
        raise UnsupportedDecode(
            "MLA MegaKernel does not support TP row-sharded, PCP-write, skip_topk, or MTP-shared indexer metadata"
        )

    idx_bt = getattr(idx_meta, "block_table", None)
    idx_slots = getattr(idx_meta, "slot_mapping", None)
    tail_bt = getattr(tail_meta, "block_table", None)
    tail_slots = getattr(tail_meta, "slot_mapping", None)
    if (
        not isinstance(idx_bt, torch.Tensor)
        or not isinstance(idx_slots, torch.Tensor)
        or not isinstance(tail_bt, torch.Tensor)
        or not isinstance(tail_slots, torch.Tensor)
    ):
        raise UnsupportedDecode("Indexer KPool metadata lacks block_table/slot_mapping tensors")

    eff_pos = positions if isinstance(positions, torch.Tensor) else getattr(idx_meta, "positions", None)
    if not isinstance(eff_pos, torch.Tensor):
        raise UnsupportedDecode("MLA MegaKernel requires positions tensor")
    if actual_rows < 1 or (max_rows is not None and actual_rows > max_rows):
        raise UnsupportedDecode("MLA active_rows out of range")
    for vec_name, vec in (
        ("seq_lens", seq_lens),
        ("slot_mapping", slot_mapping),
        ("positions", eff_pos),
        ("idx_slot_mapping", idx_slots),
        ("idx_tail_slot_mapping", tail_slots),
    ):
        if (
            vec.layout != torch.strided
            or vec.dtype not in (torch.int32, torch.int64)
            or vec.device.type not in ("cpu", "npu")
        ):
            raise UnsupportedDecode(
                f"MLA {vec_name} must be dense strided int32/int64 on cpu/npu, got "
                f"layout={vec.layout} dtype={vec.dtype} device={vec.device}"
            )
        if vec.ndim != 1:
            raise UnsupportedDecode(f"MLA {vec_name} must be 1D, got ndim={vec.ndim} shape={tuple(vec.shape)}")
        if int(vec.shape[0]) < actual_rows:
            raise UnsupportedDecode(f"MLA {vec_name} rows ({vec.shape[0]}) smaller than actual_rows ({actual_rows})")
    for tbl_name, tbl in (
        ("block_table", block_table),
        ("idx_block_table", idx_bt),
        ("idx_tail_block_table", tail_bt),
    ):
        if (
            tbl.layout != torch.strided
            or tbl.dtype not in (torch.int32, torch.int64)
            or tbl.device.type not in ("cpu", "npu")
        ):
            raise UnsupportedDecode(
                f"MLA {tbl_name} must be dense strided int32/int64 on cpu/npu, got "
                f"layout={tbl.layout} dtype={tbl.dtype} device={tbl.device}"
            )
        if tbl.ndim != 2 or int(tbl.shape[1]) < 1:
            raise UnsupportedDecode(
                f"MLA {tbl_name} must be 2D with width >= 1, got ndim={tbl.ndim} shape={tuple(tbl.shape)}"
            )
        if int(tbl.shape[0]) < actual_rows:
            raise UnsupportedDecode(f"MLA {tbl_name} rows ({tbl.shape[0]}) smaller than actual_rows ({actual_rows})")

    raw_tail_cap = getattr(tail_meta, "block_size", int(idx_tail_cache.shape[1]))
    if isinstance(raw_tail_cap, bool) or not isinstance(raw_tail_cap, int):
        raise UnsupportedDecode(f"MLA tail_ring_cap must be an integer, got {raw_tail_cap!r}")
    tail_ring_cap = int(raw_tail_cap)
    min_ring_cap = max(4, int(getattr(indexer, "index_kpool", 4)))
    if tail_ring_cap < min_ring_cap or tail_ring_cap > 0x7FFFFFFF:
        raise UnsupportedDecode(
            f"MLA tail_ring_cap={tail_ring_cap} out of supported int32 range [{min_ring_cap}, 2^31-1]"
        )
    if tail_ring_cap != int(idx_tail_cache.shape[1]):
        raise UnsupportedDecode(
            f"MLA tail_ring_cap={tail_ring_cap} disagrees with live idx_tail_cache ring slots "
            f"({idx_tail_cache.shape[1]})"
        )
    return {
        "active_rows": int(actual_rows),
        "kv_cache": kv_cache,
        "idx_k_cache": idx_k_cache,
        "idx_tail_cache": idx_tail_cache,
        "block_table": block_table,
        "slot_mapping": slot_mapping,
        "seq_lens": seq_lens,
        "positions": eff_pos,
        "idx_block_table": idx_bt,
        "idx_slot_mapping": idx_slots,
        "idx_tail_block_table": tail_bt,
        "idx_tail_slot_mapping": tail_slots,
        "tail_ring_cap": tail_ring_cap,
        "max_kv_blocks": max(1024, int(block_table.shape[1])),
        "max_idx_blocks": max(1024, int(idx_bt.shape[1])),
    }


def default_mla_metadata_provider(layer: Any, positions: Any) -> dict[str, Any]:
    """Default vLLM ForwardContext metadata provider for Eager/Piecewise MLA/MTP execution.

    Propagates UnsupportedDecode with its concrete reason so MlaDecodeLayerAdapter logs
    the exact fallback cause instead of collapsing it into a generic message.
    """
    try:
        from vllm.forward_context import get_forward_context

        ctx = get_forward_context()
    except Exception as exc:
        raise UnsupportedDecode(f"vLLM ForwardContext unavailable: {exc}") from exc

    attn_metadata = getattr(ctx, "attn_metadata", None)
    max_rows = int(positions.shape[0]) if hasattr(positions, "shape") else 0
    actual_rows = max_rows
    if isinstance(attn_metadata, dict):
        attn = layer.self_attn
        mla_inner = getattr(getattr(attn, "mla_attn", None), "mla_attn", None)
        mla_prefix = _resolve_mla_metadata_key(attn, mla_inner)
        mla_meta = attn_metadata.get(mla_prefix) if isinstance(mla_prefix, str) else None
        num_actual = getattr(mla_meta, "num_actual_tokens", None)
        if type(num_actual) is int and num_actual > 0:
            actual_rows = num_actual
    return extract_mla_step_metadata(layer, attn_metadata, positions, actual_rows=actual_rows, max_rows=max_rows)


class MegaKernelMlaBackend:
    """Backend wrapping MegaKernelMlaTorchSession for backbone 11 MLA layers and MTP mtp_block."""

    def __init__(self, session: Any, static_weights: dict[str, Any]) -> None:
        self.session = session
        self.static_weights = static_weights
        self._static_validated = False

    def validate_static_once(self, layer: Any) -> None:
        if self._static_validated:
            return
        self.validate_static(layer)
        self._static_validated = True

    def validate_static(self, layer: Any) -> None:
        if getattr(layer, "layer_kind", None) != "mla" or not getattr(layer, "_mlp_is_moe", False):
            raise UnsupportedDecode("MegaKernelMlaBackend requires an MLA + MoE layer")
        if getattr(layer, "is_sequence_parallel", False):
            raise UnsupportedDecode("MegaKernelMlaBackend does not support sequence parallel")
        attn = layer.self_attn
        if getattr(attn, "pcp_size", 1) not in (None, 1) or getattr(attn, "dcp_size", 1) not in (None, 1):
            raise UnsupportedDecode("MegaKernelMlaBackend does not support PCP/DCP")
        if int(getattr(attn, "qk_rope_head_dim", 0)) != 0:
            raise UnsupportedDecode("MegaKernelMlaBackend requires pure NoPE MLA (qk_rope_head_dim == 0)")
        indexer = getattr(attn, "indexer", None)
        if indexer is None:
            raise UnsupportedDecode("FULL_MLA requires GLM-5.3-Flash KPool-4 indexer")
        if int(getattr(indexer, "index_kpool", 0)) != 4 or int(getattr(indexer, "topk_tokens", 0)) != 2048:
            raise UnsupportedDecode("FULL_MLA requires index_kpool=4 and index_topk=2048")
        k_norm = getattr(indexer, "k_norm", None)
        idx_k_norm_eps = (
            getattr(k_norm, "eps", getattr(k_norm, "variance_epsilon", 1e-6)) if k_norm is not None else 1e-6
        )
        try:
            from vllm_ascend.models.glm5next.mega_kernel_abi import check_positive_eps

            eps_val = check_positive_eps(idx_k_norm_eps, label="FULL_MLA indexer.k_norm.eps")
            cfg_idx_eps = getattr(self.session.config, "idx_k_norm_eps", 0.0)
            expected_idx_eps = cfg_idx_eps if cfg_idx_eps > 0.0 else self.session.config.rms_norm_eps
            check_eps_close(eps_val, expected_idx_eps, label="FULL_MLA indexer.k_norm.eps")
        except ValueError as exc:
            raise UnsupportedDecode(str(exc)) from exc
        kv_cache, idx_k_cache, idx_tail_cache = _extract_mla_kv_caches(layer)
        # Bootstrap runs inside load_model() before initialize_kv_cache(), when caches are
        # unbound 0-element placeholders ([torch.tensor([])]). Allow unbound caches here;
        # runtime extract_mla_step_metadata and graph _validate_capture_layers enforce bound layouts.
        _validate_mla_cache_layouts(layer, kv_cache, idx_k_cache, idx_tail_cache, allow_unbound=True)
        moe = layer.mlp
        if getattr(moe, "enable_eplb", False):
            raise UnsupportedDecode("MegaKernelMlaBackend does not support dynamic EPLB")
        if float(getattr(moe, "routed_scaling_factor", 2.5)) != 2.5:
            raise UnsupportedDecode("MegaKernelMlaBackend internal router requires routed_scaling_factor == 2.5")
        routed = getattr(getattr(moe, "experts", None), "routed_experts", None)
        router = getattr(routed, "router", None) if routed is not None else None
        if router is not None:
            _validate_internal_router(layer, router)
        shared_limit = getattr(getattr(moe, "shared_experts", None), "swiglu_limit", None)
        if shared_limit is not None and float(shared_limit) != 10.0:
            raise UnsupportedDecode("MegaKernelMlaBackend requires shared_experts.swiglu_limit == 10.0")
        routed_cfg = getattr(routed, "moe_config", None) if routed is not None else None
        routed_limit = getattr(routed_cfg, "swiglu_limit", None) if routed_cfg is not None else None
        if routed_limit is not None and float(routed_limit) != 10.0:
            raise UnsupportedDecode("MegaKernelMlaBackend requires routed moe_config.swiglu_limit == 10.0")
        try:
            from vllm_ascend.ascend_config import get_ascend_config

            if getattr(get_ascend_config(), "enable_force_eplb", False):
                raise UnsupportedDecode("MegaKernelMlaBackend does not support forced EPLB")
        except (ImportError, RuntimeError):
            pass

    def forward_layer_graph(
        self,
        *,
        binding: Any,
        hidden_states: Any,
        residual: Any,
        post: Any,
        comb: Any,
        produces_direct_next: bool = False,
        reset_status: bool = False,
    ) -> tuple[Any, Any, Any, Any]:
        return self.session.run_binding(
            binding,
            hidden_states=hidden_states,
            residual=residual,
            post=post,
            comb=comb,
            copy_outputs_to_bank_padded=produces_direct_next,
            reset_status=reset_status,
        )


class MlaDecodeLayerAdapter:
    """Install MegakernelMhcMlaMoe onto a backbone MLA layer or MTP mtp_block.

    Supports eager, piecewise_graph (via opaque custom op), and full_graph capture/replay
    with zero-copy KDA <-> MLA direct_link and padding-safe KV/KPool cache writes.
    """

    def __init__(
        self,
        backend: MegaKernelMlaBackend,
        decode_evidence: Callable[[Any], bool],
        *,
        metadata_provider: Callable[[Any, Any], dict[str, Any] | None] | None = None,
        benchmark: Callable[..., bool] | None = None,
        coordinate: Callable[..., bool] | None = None,
        coordinator: StepDecodeCoordinator | None = None,
        control_group: Any = None,
        control_device: Any = None,
        max_rows_per_source: int | None = None,
        max_total_rows: int | None = None,
    ) -> None:
        self.backend = backend
        self.decode_evidence = decode_evidence
        self.metadata_provider = metadata_provider
        self.benchmark = benchmark
        self.coordinate = coordinate
        self.coordinator = coordinator
        self.control_group = control_group
        self.control_device = control_device
        self.max_rows_per_source = int(max_rows_per_source) if max_rows_per_source is not None else None
        self.max_total_rows = int(max_total_rows) if max_total_rows is not None else None
        self._benchmark_active = False
        self._benchmark_done = False

    def install(
        self,
        layer: Any,
        *,
        use_custom_op: bool = False,
        needs_output_buffer: bool = False,
        graph_controller: Any = None,
    ) -> None:
        """Wrap an MLA or MTP layer forward with MegaKernel pure-decode dispatch and graph hooks."""
        if hasattr(layer, "_megakernel_original_forward"):
            raise RuntimeError("already installed")
        import torch
        import torch.distributed as dist

        original = layer.forward
        stats = {"hits": 0, "nondecode": 0, "group_fallback": 0}
        layer._megakernel_stats = stats
        adapter = self

        def forward_impl(
            this: Any,
            positions: Any,
            hidden_states: Any,
            residual: Any = None,
            post: Any = None,
            comb: Any = None,
        ):
            capture_plan = graph_controller.active_capture_plan() if graph_controller is not None else None
            if capture_plan is not None and this.layer_idx in capture_plan.layer_bindings:
                binding = capture_plan.layer_bindings[this.layer_idx]
                is_final_layer = (not getattr(this, "is_mtp_layer", False)) and (
                    this.layer_idx == getattr(this, "num_hidden_layers", -1) - 1
                )
                direct_prev_layers = getattr(capture_plan, "direct_prev_layers", ())
                direct_next_layers = getattr(capture_plan, "direct_next_layers", ())
                produces_direct_next = (not is_final_layer) and (this.layer_idx in direct_next_layers)
                feeds_direct_next = produces_direct_next or (
                    (not is_final_layer) and ((this.layer_idx + 1) in direct_prev_layers)
                )
                out = adapter.backend.forward_layer_graph(
                    binding=binding,
                    hidden_states=hidden_states,
                    residual=residual,
                    post=post,
                    comb=comb,
                    produces_direct_next=feeds_direct_next,
                    reset_status=(getattr(capture_plan, "mla_status_slab_view", None) is None),
                )
                if is_final_layer:
                    out = _finish_final_layer(this, out, hidden_states.device, sync_stream=False)
                _advance_moe_layer_index(this)
                if not is_final_layer and use_custom_op and needs_output_buffer and produces_direct_next:
                    return None, None, None, None
                return out

            if not adapter.decode_evidence(this):
                stats["nondecode"] += 1
                return original(positions, hidden_states, residual, post, comb)

            coord = adapter.coordinator
            if coord is not None and not adapter._benchmark_active:
                verdict = coord.gate.get_step_preflight()
                if verdict == "fallback":
                    stats["group_fallback"] += 1
                    return original(positions, hidden_states, residual, post, comb)

            local_error: Exception | None = None
            meta: dict[str, Any] | None = None
            kv_cache = idx_k_cache = idx_tail_cache = None
            rows = 0
            agreed_rows = 0
            sess_cfg = getattr(getattr(adapter.backend, "session", None), "config", None)
            ep_world = int(getattr(sess_cfg, "ep_world", 1) or 1)
            enable_mhc = bool(getattr(sess_cfg, "enable_mhc", not getattr(this, "is_mtp_layer", False)))
            try:
                meta = adapter.metadata_provider(this, positions) if adapter.metadata_provider is not None else None
                if meta is None:
                    raise UnsupportedDecode("MLA runtime step metadata unavailable")
                kv_cache, idx_k_cache, idx_tail_cache = _extract_mla_kv_caches(this)
                if not isinstance(hidden_states, torch.Tensor) or hidden_states.ndim != 2:
                    raise UnsupportedDecode("MLA hidden_states must be a 2D BF16 tensor [rows, 4096]")
                rows = int(hidden_states.shape[0])
                if int(hidden_states.shape[1]) != 4096 or hidden_states.dtype != torch.bfloat16:
                    raise UnsupportedDecode(
                        f"MLA hidden_states must be BF16 [rows, 4096], got {hidden_states.dtype} "
                        f"{tuple(hidden_states.shape)}"
                    )
                if enable_mhc:
                    if (
                        not isinstance(residual, torch.Tensor)
                        or tuple(residual.shape) != (rows, 4, 4096)
                        or residual.dtype != torch.bfloat16
                        or residual.device != hidden_states.device
                    ):
                        raise UnsupportedDecode("MLA mHC residual must be BF16 [rows, 4, 4096] on hidden_states device")
                    if (
                        not isinstance(post, torch.Tensor)
                        or post.dtype != torch.float32
                        or post.device != hidden_states.device
                        or tuple(post.shape) not in ((rows, 4, 1), (rows, 4))
                    ):
                        raise UnsupportedDecode("MLA mHC post must be FP32 [rows, 4, 1] or [rows, 4]")
                    try:
                        _ = post.view(rows, 4, 1)
                    except RuntimeError as view_exc:
                        raise UnsupportedDecode(f"MLA mHC post is not viewable as ({rows}, 4, 1)") from view_exc
                    if (
                        not isinstance(comb, torch.Tensor)
                        or comb.dtype != torch.float32
                        or comb.device != hidden_states.device
                        or tuple(comb.shape) not in ((rows, 4, 4), (rows, 16))
                    ):
                        raise UnsupportedDecode("MLA mHC comb must be FP32 [rows, 4, 4] or [rows, 16]")
                    try:
                        _ = comb.view(rows, 4, 4)
                    except RuntimeError as view_exc:
                        raise UnsupportedDecode(f"MLA mHC comb is not viewable as ({rows}, 4, 4)") from view_exc
                elif residual is not None:
                    if (
                        not isinstance(residual, torch.Tensor)
                        or tuple(residual.shape) != (rows, 4096)
                        or residual.dtype != torch.bfloat16
                        or residual.device != hidden_states.device
                    ):
                        raise UnsupportedDecode("MLA MTP residual must be BF16 [rows, 4096] on hidden_states device")
            except Exception as exc:
                local_error = exc

            if local_error is None:
                if rows < 1 or rows >= 2**31:
                    local_error = UnsupportedDecode(f"MLA rows={rows} is outside positive int32 range")
                elif adapter.max_rows_per_source is not None and rows > adapter.max_rows_per_source:
                    local_error = UnsupportedDecode(
                        f"MLA rows={rows} exceeds reviewed max_rows_per_source={adapter.max_rows_per_source}"
                    )
                elif adapter.max_total_rows is not None and rows * ep_world > adapter.max_total_rows:
                    local_error = UnsupportedDecode(
                        f"MLA rows*ep_world={rows * ep_world} exceeds reviewed max_total_rows={adapter.max_total_rows}"
                    )
                elif coord is not None and not adapter._benchmark_active:
                    agreed_rows = int(coord.gate.current_step_rows())
                    if agreed_rows > 0 and rows != agreed_rows:
                        local_error = UnsupportedDecode(
                            f"MLA rows={rows} disagrees with agreed step rows={agreed_rows}"
                        )
            binding = None
            if local_error is None:
                assert meta is not None
                try:
                    stream = (
                        torch.npu.current_stream(hidden_states.device)
                        if hasattr(torch, "npu") and hidden_states.device.type == "npu"
                        else None
                    )
                    binding = adapter.backend.session.ensure_geometry(
                        rows,
                        stream,
                        kv_cache=meta.get("kv_cache", kv_cache),
                        idx_k_cache=meta.get("idx_k_cache", idx_k_cache),
                        idx_tail_cache=meta.get("idx_tail_cache", idx_tail_cache),
                        max_kv_blocks=int(meta.get("max_kv_blocks", 1024)),
                        max_idx_blocks=int(meta.get("max_idx_blocks", 1024)),
                        tail_ring_cap=int(meta.get("tail_ring_cap", 4)),
                    )
                    x_buf = getattr(binding, "x_buf", None)
                    if isinstance(x_buf, torch.Tensor) and hidden_states.device != x_buf.device:
                        raise UnsupportedDecode(
                            f"MLA hidden_states device {hidden_states.device} != binding device {x_buf.device}"
                        )
                    adapter.backend.session.stage_step_metadata(
                        binding,
                        active_rows=int(meta.get("active_rows", rows)),
                        block_table=meta.get("block_table"),
                        slot_mapping=meta.get("slot_mapping"),
                        seq_lens=meta.get("seq_lens"),
                        positions=meta.get("positions", positions),
                        idx_block_table=meta.get("idx_block_table"),
                        idx_slot_mapping=meta.get("idx_slot_mapping"),
                        idx_tail_slot_mapping=meta.get("idx_tail_slot_mapping"),
                        idx_tail_block_table=meta.get("idx_tail_block_table"),
                        tail_ring_cap=meta.get("tail_ring_cap"),
                    )
                except ValueError as exc:
                    local_error = exc if isinstance(exc, UnsupportedDecode) else UnsupportedDecode(str(exc))
                    binding = None
                except Exception as exc:
                    local_error = exc
                    binding = None

            if adapter.coordinate is not None and not adapter._benchmark_active:
                accepted = adapter.coordinate(this, local_error)
                if type(accepted) is not bool:
                    raise RuntimeError("MLA coordinator returned no definite decision")
                if not accepted:
                    stats["group_fallback"] += 1
                    if stats["group_fallback"] == 1:
                        logger.warning(
                            "MegaKernel MLA layer %s used group fallback; local reason: %s",
                            this.layer_idx,
                            local_error,
                        )
                    return original(positions, hidden_states, residual, post, comb)
                if local_error is not None or binding is None or meta is None:
                    raise MegaKernelCollectiveError(
                        f"MLA coordinator accepted an unsupported local call on layer {this.layer_idx}"
                    )
            elif local_error is not None or binding is None or meta is None:
                stats["group_fallback"] += 1
                if stats["group_fallback"] == 1:
                    logger.warning(
                        "MegaKernel MLA layer %s used local fallback; reason: %s",
                        this.layer_idx,
                        local_error,
                    )
                return original(positions, hidden_states, residual, post, comb)

            # Enforce lockstep EP row-count agreement before launching HCCL EP AlltoAll strictly
            # when no backbone step coordinator has already proven uniform step rows (e.g. MTP).
            if (
                not adapter._benchmark_active
                and adapter.control_group is not None
                and dist.is_initialized()
                and (coord is None or agreed_rows <= 0)
            ):
                ctrl_dev = (
                    torch.device(adapter.control_device) if adapter.control_device is not None else torch.device("cpu")
                )
                row_bounds = torch.tensor([rows, -rows], dtype=torch.int32, device=ctrl_dev)
                dist.all_reduce(row_bounds, op=dist.ReduceOp.MAX, group=adapter.control_group)
                if int(row_bounds[0].item()) != -int(row_bounds[1].item()):
                    stats["group_fallback"] += 1
                    if stats["group_fallback"] == 1:
                        logger.warning(
                            "MegaKernel MLA layer %s used group fallback; "
                            "EP row count mismatch (local=%s, range=[%s,%s])",
                            this.layer_idx,
                            rows,
                            -int(row_bounds[1].item()),
                            int(row_bounds[0].item()),
                        )
                    return original(positions, hidden_states, residual, post, comb)

            if adapter.benchmark is not None and not adapter._benchmark_active and not adapter._benchmark_done:
                adapter._benchmark_active = True
                pool = (
                    getattr(coord, "pool", None)
                    if coord is not None
                    else getattr(adapter.backend.session, "pool", None)
                )
                saved_pending = None
                if pool is not None and hasattr(pool, "_pending"):
                    saved_pending = list(pool._pending)
                    pool._pending = []
                try:
                    completed = adapter.benchmark(this, positions, hidden_states, residual, post, comb, meta)
                    if type(completed) is not bool:
                        raise RuntimeError("single-layer benchmark must return a completion flag")
                    adapter._benchmark_done = completed
                finally:
                    if saved_pending is not None and pool is not None:
                        pool._pending = saved_pending
                    adapter._benchmark_active = False

            out = adapter.backend.session.run_binding(
                binding,
                hidden_states=hidden_states,
                residual=residual,
                post=post,
                comb=comb,
                reset_status=True,
            )
            if adapter._benchmark_active and getattr(this, "_megakernel_benchmark_defer_status", False):
                adapter.backend.session._pending_benchmark_status = binding.outputs[6]
            else:
                local_bad = int(bool(torch.any(binding.outputs[6] != 0).item()))
                if adapter.control_group is not None and dist.is_initialized():
                    ctrl_dev = (
                        torch.device(adapter.control_device)
                        if adapter.control_device is not None
                        else torch.device("cpu")
                    )
                    flag = torch.tensor([local_bad], dtype=torch.int32, device=ctrl_dev)
                    dist.all_reduce(flag, op=dist.ReduceOp.MAX, group=adapter.control_group)
                    any_bad = bool(flag.item())
                else:
                    any_bad = bool(local_bad)
                if any_bad:
                    pool = getattr(adapter.backend.session, "pool", None)
                    if pool is not None and hasattr(pool, "_mark_sessions_failed"):
                        pool._mark_sessions_failed()
                    raise MegaKernelCollectiveError(f"MLA status check failed on layer {this.layer_idx}; abort job")
            stats["hits"] += 1
            if not adapter._benchmark_active:
                _advance_moe_layer_index(this)
            if (not getattr(this, "is_mtp_layer", False)) and (
                this.layer_idx == getattr(this, "num_hidden_layers", -1) - 1
            ):
                return _finish_final_layer(this, out, hidden_states.device, sync_stream=False)
            return out

        layer._megakernel_original_forward = original
        layer._megakernel_session = getattr(adapter.backend, "session", None)
        layer._megakernel_benchmark_forward = types.MethodType(forward_impl, layer)
        if use_custom_op:
            _ensure_custom_ops_registered()
            is_mtp = bool(getattr(layer, "is_mtp_layer", False))
            enable_mhc = bool(getattr(layer, "mhc", False)) and not is_mtp
            prefix = getattr(getattr(layer, "self_attn", None), "prefix", None)
            if isinstance(prefix, str) and prefix:
                layer_key = f"megakernel:mla:{prefix}:{getattr(layer, 'layer_idx', 0)}"
            else:
                layer_key = f"megakernel:mla:{'mtp_' if is_mtp else ''}layer_{getattr(layer, 'layer_idx', 0)}"
            _MEGAKERNEL_LAYER_REGISTRY[layer_key] = lambda pos, h, r, p, c: forward_impl(layer, pos, h, r, p, c)
            is_final = (not is_mtp) and (getattr(layer, "layer_idx", -1) == getattr(layer, "num_hidden_layers", -1) - 1)
            hc_mult = int(getattr(layer, "n", 4))

            if needs_output_buffer:

                def custom_op_forward(
                    this: Any,
                    positions: Any,
                    hidden_states: Any,
                    residual: Any = None,
                    post: Any = None,
                    comb: Any = None,
                ):
                    del this
                    if is_final:
                        out_h = torch.empty_like(hidden_states)
                        torch.ops.vllm.glm5next_megakernel_final_layer_forward_with_output(
                            positions, hidden_states, residual, post, comb, out_h, layer_key
                        )
                        return out_h, None, None, None
                    if not enable_mhc:
                        out_h = torch.empty_like(hidden_states)
                        out_r = torch.empty_like(hidden_states)
                        out_p = torch.empty((1,), dtype=torch.float32, device=hidden_states.device)
                        out_c = torch.empty((1,), dtype=torch.float32, device=hidden_states.device)
                        torch.ops.vllm.glm5next_megakernel_layer_forward_with_output(
                            positions, hidden_states, residual, post, comb, out_h, out_r, out_p, out_c, layer_key
                        )
                        return out_h, out_r, None, None
                    rows = hidden_states.shape[0]
                    out_h = torch.empty_like(hidden_states)
                    out_r = torch.empty(
                        (rows, hc_mult, hidden_states.shape[-1]),
                        dtype=hidden_states.dtype,
                        device=hidden_states.device,
                    )
                    out_p = torch.empty((rows, hc_mult, 1), dtype=torch.float32, device=hidden_states.device)
                    out_c = torch.empty((rows, hc_mult, hc_mult), dtype=torch.float32, device=hidden_states.device)
                    torch.ops.vllm.glm5next_megakernel_layer_forward_with_output(
                        positions, hidden_states, residual, post, comb, out_h, out_r, out_p, out_c, layer_key
                    )
                    return out_h, out_r, out_p, out_c
            else:

                def custom_op_forward(
                    this: Any,
                    positions: Any,
                    hidden_states: Any,
                    residual: Any = None,
                    post: Any = None,
                    comb: Any = None,
                ):
                    del this
                    if is_final:
                        out_h = torch.ops.vllm.glm5next_megakernel_final_layer_forward(
                            positions, hidden_states, residual, post, comb, layer_key
                        )
                        return out_h, None, None, None
                    if not enable_mhc:
                        out_h, out_r = torch.ops.vllm.glm5next_megakernel_nomhc_layer_forward(
                            positions, hidden_states, residual, layer_key
                        )
                        return out_h, out_r, None, None
                    return torch.ops.vllm.glm5next_megakernel_layer_forward(
                        positions, hidden_states, residual, post, comb, hc_mult, layer_key
                    )

            layer.forward = types.MethodType(custom_op_forward, layer)
            layer._megakernel_layer_key = layer_key
        else:
            layer.forward = types.MethodType(forward_impl, layer)
