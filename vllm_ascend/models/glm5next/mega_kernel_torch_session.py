# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Model-side MC2 buffer pool, repeatable executor lifecycle, and step transactions."""

from __future__ import annotations

import hashlib
import importlib
import logging
import math
import threading
from collections import OrderedDict
from collections.abc import Callable, Mapping
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from vllm_ascend.models.glm5next.mega_kernel_abi import (
    ATTR_NAMES as ATTR_NAMES,
)
from vllm_ascend.models.glm5next.mega_kernel_abi import (
    FLOAT_ATTR_NAMES,
    INT_ATTR_NAMES,
    MC2_INPUT_NAMES,
    MLA_FLOAT_ATTR_NAMES,
    MLA_INPUT_NAMES,
    MLA_INT_ATTR_NAMES,
    MLA_PROTOCOL,
    NATIVE_SHARED_PROTOCOL,
    NON_STATUS_OUTPUT_INDICES,
    PROTOCOL_STAGE_MAP,
    ReviewedAbi,
    StepIdentity,
    aligned_copy,
    aligned_empty,
    integer_attribute,
    mla_output_specs,
    non_overlapping_positive_strides,
    reset_status_outputs,
    stage28_output_specs,
)
from vllm_ascend.models.glm5next.mega_kernel_abi import (
    STATUS_OUTPUT_INDICES as STATUS_OUTPUT_INDICES,
)
from vllm_ascend.models.glm5next.mega_kernel_collectives import (
    REPLICATED_SHARED_TAG,
    ROUTED_TP_TAG,
    MegaKernelCollectiveError,
    admission_control,
    agree_or_abort,
)

_INT_ATTRIBUTES = INT_ATTR_NAMES
_FLOAT_ATTRIBUTES = FLOAT_ATTR_NAMES

logger = logging.getLogger(__name__)

# Failed asynchronous launches may still own device work. Keep their tensors,
# stream, prepared executors, and process groups alive until job termination.
_FAILED_LAUNCHES: list[Any] = []


def _current_npu_stream_ptr(device: torch.device) -> tuple[Any, int | None]:
    npu_mod = getattr(torch, "npu", None)
    cur_stream_fn = getattr(npu_mod, "current_stream", None)
    if not callable(cur_stream_fn):
        return npu_mod, None
    try:
        cur_stream = cur_stream_fn(device)
    except ValueError:
        if getattr(device, "type", None) != "npu":
            return npu_mod, None
        raise
    cur_ptr = int(cur_stream.npu_stream) if cur_stream is not None and hasattr(cur_stream, "npu_stream") else None
    return npu_mod, cur_ptr


def _signature(value: Any):
    if value is None:
        return None
    return (value.data_ptr(), tuple(value.shape), tuple(value.stride()), value.dtype, value.device)


def _integer_attribute(name: str, value: Any) -> int:
    return integer_attribute(name, value)


# Fixed 512-byte-aligned layout of the 5 int32 status outputs per layer in a
# GeometryBucket slab: output 8 is (rows, 2, 128) and outputs 25/29/41/49 are
# (rows, 128), totaling 768 * rows int32 elements (= 3072 * rows bytes).
_STATUS_SLAB_LAYOUT = (
    (8, (2, 128), 256),
    (25, (128,), 128),
    (29, (128,), 128),
    (41, (128,), 128),
    (49, (128,), 128),
)
_STATUS_SLAB_ELEMS_PER_ROW = 768
_MAX_BATCHED_COMMIT_TABLES = 64

_TRITON_STATE_INDEX_OPS: tuple[Any, Any, Any] | None | bool = False
_MC2_EXTENSION_SUPPORTS_STRIDED_LIVE_SSM: bool = False
_MLA_EXTENSION_SUPPORTS_TP_WORLD_SIZE: bool = True
_MLA_EXTENSION_CAPABILITY_DECLARED: bool = False


def _get_triton_state_index_ops() -> tuple[Any, Any, Any] | None:
    global _TRITON_STATE_INDEX_OPS
    if _TRITON_STATE_INDEX_OPS is not False:
        return _TRITON_STATE_INDEX_OPS  # type: ignore[return-value]
    try:
        from vllm_ascend.ops.triton.mamba.state_index import (
            batched_scatter_states_,
            gather_ssm_states_out,
            scatter_ssm_states_,
        )

        _TRITON_STATE_INDEX_OPS = (
            gather_ssm_states_out,
            scatter_ssm_states_,
            batched_scatter_states_,
        )
    except Exception:
        _TRITON_STATE_INDEX_OPS = None
    return _TRITON_STATE_INDEX_OPS


def _resolve_in_graph_ssm_ops(device: torch.device) -> tuple[Any, Any] | None:
    """Return ``(gather_out, scatter_)`` ops usable for in-graph SSM commit on ``device``."""
    ops = _get_triton_state_index_ops()
    if ops is None:
        return None
    # Real Triton state_index kernels require an NPU device; allow custom test stubs on CPU.
    if device.type != "npu" and getattr(ops[0], "__module__", "").startswith("vllm_ascend.ops.triton."):
        return None
    return ops[0], ops[1]


def _validate_in_graph_ssm_views(
    conv_state: torch.Tensor,
    recurrent_state: torch.Tensor,
    prov_conv: torch.Tensor,
    prov_rec: torch.Tensor,
    conv_slots_i64: torch.Tensor,
    rec_slots_i64: torch.Tensor,
) -> tuple[torch.Tensor, Any, Any]:
    if _physical_dim_first_conv(conv_state):
        raise ValueError("in_graph_ssm_commit does not support dim-first conv_state")
    if conv_state.ndim != 3 or int(conv_state.shape[1]) < 3:
        raise ValueError(
            f"in_graph_ssm_commit requires 3D conv_state with shape[1] >= 3, got {tuple(conv_state.shape)}"
        )
    conv_view = conv_state if int(conv_state.shape[1]) == 3 else conv_state[:, :3, :]
    triton_ops = _resolve_in_graph_ssm_ops(prov_conv.device)
    if triton_ops is None:
        raise RuntimeError("in_graph_ssm_commit requires Triton state_index ops")
    for live_state, prov_state, slots, label in (
        (conv_view, prov_conv, conv_slots_i64, "conv_state"),
        (recurrent_state, prov_rec, rec_slots_i64, "recurrent_state"),
    ):
        if (
            live_state.device != prov_state.device
            or slots.device != prov_state.device
            or live_state.dtype != prov_state.dtype
            or slots.dtype not in (torch.int32, torch.int64)
            or not _is_row_contiguous_strided(live_state)
            or not _is_row_contiguous_strided(prov_state)
        ):
            raise ValueError(f"in_graph_ssm_commit requires row-contiguous-strided {label} on matching device/dtype")
    return conv_view, triton_ops[0], triton_ops[1]


def _physical_dim_first_conv(tensor: torch.Tensor) -> bool:
    return tensor.ndim == 3 and tensor.shape[1] >= 3 and tensor.stride(1) == 1 and tensor.stride(2) > 1


def _is_row_contiguous_strided(tensor: torch.Tensor) -> bool:
    """Return True if inner dims 1..N-1 are contiguous and stride(0) >= row_size."""
    if tensor.ndim < 2 or int(tensor.shape[0]) <= 0:
        return False
    expected_stride = 1
    for dim in range(tensor.ndim - 1, 0, -1):
        size = int(tensor.shape[dim])
        if size <= 0:
            return False
        if size > 1 and int(tensor.stride(dim)) != expected_stride:
            return False
        expected_stride *= size
    return int(tensor.stride(0)) >= expected_stride


def _stage_input(dst: torch.Tensor, src: torch.Tensor) -> None:
    """Skip only exact aliases of the aligned, statically bound input view."""
    if (
        dst.data_ptr() != src.data_ptr()
        or dst.shape != src.shape
        or dst.stride() != src.stride()
        or dst.dtype != src.dtype
        or dst.device != src.device
    ):
        dst.copy_(src)


def _slice_status_layer_buffers(layer_slab: torch.Tensor, rows: int) -> dict[int, torch.Tensor]:
    status_buffers: dict[int, torch.Tensor] = {}
    offset = 0
    for idx, tail_shape, elems_per_row in _STATUS_SLAB_LAYOUT:
        count = rows * elems_per_row
        status_buffers[idx] = layer_slab[offset : offset + count].view(rows, *tail_shape)
        offset += count
    return status_buffers


def _contiguous_status_slab_view(
    slices: list[torch.Tensor | None],
    owners: list[torch.Tensor | None],
) -> torch.Tensor | None:
    """Return a single contiguous 1D view if slices tile one shared owner without gaps."""
    if not slices or len(slices) != len(owners):
        return None
    owner = owners[0]
    if (
        not isinstance(owner, torch.Tensor)
        or owner.ndim != 1
        or owner.dtype != torch.int32
        or not owner.is_contiguous()
    ):
        return None
    owner_ptr = owner.untyped_storage().data_ptr()
    owner_offset = int(owner.storage_offset())
    owner_numel = int(owner.numel())
    spans: list[tuple[int, int]] = []
    for slc, slc_owner in zip(slices, owners):
        if (
            not isinstance(slc, torch.Tensor)
            or slc_owner is not owner
            or slc.ndim != 1
            or slc.dtype != torch.int32
            or not slc.is_contiguous()
            or slc.untyped_storage().data_ptr() != owner_ptr
        ):
            return None
        rel_start = int(slc.storage_offset()) - owner_offset
        rel_end = rel_start + int(slc.numel())
        if rel_start < 0 or rel_end <= rel_start or rel_end > owner_numel:
            return None
        spans.append((rel_start, rel_end))
    spans.sort()
    for i in range(1, len(spans)):
        if spans[i - 1][1] != spans[i][0]:
            return None
    return owner[spans[0][0] : spans[-1][1]]


def _entry_matches_status_slab(entry: Any) -> bool:
    slc = getattr(entry, "status_slab_slice", None)
    owner = getattr(entry, "status_slab_owner", None)
    bufs = getattr(entry, "status_buffers", None)
    if (
        not isinstance(slc, torch.Tensor)
        or not isinstance(owner, torch.Tensor)
        or slc.ndim != 1
        or slc.dtype != torch.int32
        or not slc.is_contiguous()
        or bufs is None
        or len(bufs) != len(_STATUS_SLAB_LAYOUT)
    ):
        return False
    slc_ptr = slc.untyped_storage().data_ptr()
    if owner.untyped_storage().data_ptr() != slc_ptr:
        return False
    rows = int(slc.numel()) // _STATUS_SLAB_ELEMS_PER_ROW
    if rows <= 0 or rows * _STATUS_SLAB_ELEMS_PER_ROW != int(slc.numel()):
        return False
    expected_offset = int(slc.storage_offset())
    for buf, (_, _, elems_per_row) in zip(bufs, _STATUS_SLAB_LAYOUT):
        if not isinstance(buf, torch.Tensor) or buf.dtype != torch.int32 or not buf.is_contiguous():
            return False
        expected_count = rows * elems_per_row
        if (
            buf.untyped_storage().data_ptr() != slc_ptr
            or int(buf.storage_offset()) != expected_offset
            or int(buf.numel()) != expected_count
        ):
            return False
        expected_offset += expected_count
    return True


def _gather_compact_slots(dst: torch.Tensor, src: torch.Tensor, slots_i64: torch.Tensor, *, is_conv: bool) -> None:
    if not slots_i64.numel():
        return
    if is_conv:
        if _physical_dim_first_conv(src):
            selected = src.transpose(-1, -2).index_select(0, slots_i64)
            if src.shape[1] > 3:
                selected = selected[:, :, :3]
            dst.copy_(selected.transpose(-1, -2))
            return
        src_view = src if src.shape[1] == 3 else src[:, :3, :]
    else:
        src_view = src
    if (
        dst.device.type == "npu"
        and src_view.device == dst.device
        and slots_i64.device == dst.device
        and dst.dtype == src_view.dtype
        and slots_i64.dtype in (torch.int32, torch.int64)
        and _is_row_contiguous_strided(src_view)
        and _is_row_contiguous_strided(dst)
    ):
        triton_ops = _get_triton_state_index_ops()
        if triton_ops is not None:
            triton_ops[0](src_view, slots_i64, dst)
            return
    torch.index_select(src_view, 0, slots_i64, out=dst)


def _gather_spec_conv_slots(
    dst: torch.Tensor,
    src: torch.Tensor,
    slots_i64: torch.Tensor,
    offsets_i64: torch.Tensor | None,
    arange_rows_stride: torch.Tensor,
    arange_3: torch.Tensor,
) -> None:
    """Gather per-request 3-tap windows [offset : offset + 3] from a (cap, state_len, dim) conv cache."""
    if not slots_i64.numel():
        return
    if offsets_i64 is None:
        _gather_compact_slots(dst, src, slots_i64, is_conv=True)
        return
    rows = int(slots_i64.shape[0])
    state_len = int(src.shape[1])
    dim = int(src.shape[2])
    if _physical_dim_first_conv(src):
        selected = src.transpose(-1, -2).index_select(0, slots_i64).transpose(-1, -2).contiguous()
    else:
        selected = src.index_select(0, slots_i64).contiguous()
    idx3 = offsets_i64.unsqueeze(1) + arange_3
    flat_idx = (arange_rows_stride + idx3).reshape(-1)
    torch.index_select(selected.reshape(rows * state_len, dim), 0, flat_idx, out=dst.reshape(rows * 3, dim))


def _commit_compact_slots(
    dst: torch.Tensor,
    src: torch.Tensor,
    slots_i64: torch.Tensor,
    *,
    is_conv: bool,
    active_rows: int | None = None,
) -> None:
    if active_rows is not None:
        if active_rows <= 0:
            return
        src = src[:active_rows]
        slots_i64 = slots_i64[:active_rows]
    if not slots_i64.numel():
        return
    if is_conv:
        write_len = int(src.shape[1])
        if _physical_dim_first_conv(dst):
            dst_view = dst.transpose(-1, -2)
            if int(dst.shape[1]) != write_len:
                dst_view = dst_view[:, :, :write_len]
            dst_view.index_copy_(0, slots_i64, src.transpose(-1, -2).contiguous())
            return
        dst_view = dst if int(dst.shape[1]) == write_len else dst[:, :write_len, :]
    else:
        dst_view = dst
    if (
        dst_view.device.type == "npu"
        and src.device == dst_view.device
        and slots_i64.device == dst_view.device
        and dst_view.dtype == src.dtype
        and slots_i64.dtype in (torch.int32, torch.int64)
        and _is_row_contiguous_strided(dst_view)
        and _is_row_contiguous_strided(src)
    ):
        triton_ops = _get_triton_state_index_ops()
        if triton_ops is not None:
            triton_ops[1](dst_view, slots_i64, src)
            return
    dst_view.index_copy_(0, slots_i64, src)


@dataclass(frozen=True)
class Mc2SessionConfig:
    opapi_path: str
    generated_header_path: str
    reviewed_abi: ReviewedAbi
    heads_per_shard: int
    model_num_heads: int
    local_head_range: tuple[int, int]
    control_group: Any
    tp_group: Any
    ep_group: Any
    control_device: Any
    tp_algorithm: str
    ep_algorithm: str
    expert_shard_digests: tuple[str, ...]
    head_shard_digests: tuple[str, ...] | None = None
    shared_shard_digests: tuple[str, ...] | None = None
    expert_id_digests: tuple[str, ...] | None = None
    model_shared_intermediate: int | None = None
    shared_shard_ranges: tuple[tuple[int, int], ...] | None = None
    padding_supported: bool = True
    shared_tp_sharded: bool = True
    native_shared: bool = True
    general_topology: bool = False
    allow_overlapping_tp: bool = True
    allow_grid: bool = True
    framework_admission: bool = True
    consumer_readback: bool = False
    repeatable_executor: bool = True
    sync_per_layer: bool = False
    defer_state_commit: bool = True
    max_cached_geometries: int = 8
    tp_group_name: str | None = None
    ep_group_name: str | None = None
    ep_rank: int | None = None
    propagation_rounds: int = 1
    generated_header_sha256: str | None = None
    compute_device: Any = None
    routed_moe_tp: bool = False


class _TorchBoundBuffers:
    """Fallback per-launch Torch operator runner when C++ repeatable preparation is unavailable."""

    def __init__(self, inputs, outputs, attrs, groups, stream, op, *, sync_on_run: bool = True):
        self.inputs, self.outputs, self.attrs = inputs, outputs, attrs
        self.groups, self.stream, self.op = groups, stream, op
        self.sync_on_run = bool(sync_on_run)
        self.int_attrs = [_integer_attribute(name, attrs[name]) for name in _INT_ATTRIBUTES]
        self.float_attrs = [float(attrs[name]) for name in _FLOAT_ATTRIBUTES]
        self.keepalive = ()
        self.closed = False
        self.failed = False
        self.executor_repeatable = False
        self.workspace_tensor = None
        self._input_names = tuple(inputs)
        self._input_list = [inputs[name] for name in MC2_INPUT_NAMES]
        self._bound = (*inputs.values(), *outputs)
        self._signatures = tuple(_signature(value) for value in self._bound)

    def validate_bindings(self):
        current = (*self.inputs.values(), *self.outputs)
        if self.closed or self.failed or tuple(self.inputs) != self._input_names or len(current) != len(self._bound):
            raise RuntimeError("MC2 Torch buffers are closed, failed or changed")
        if any(
            value is not bound or _signature(value) != sig
            for value, bound, sig in zip(current, self._bound, self._signatures)
        ):
            raise RuntimeError("MC2 Torch buffers changed address or metadata")
        if int(torch.npu.current_stream(self.inputs["x"].device).npu_stream) != int(self.stream.npu_stream):
            raise RuntimeError("MC2 Torch stream changed")

    def run(self, sync: bool | None = None):
        self.validate_bindings()
        should_sync = self.sync_on_run if sync is None else bool(sync)
        try:
            result = self.op(
                self._input_list,
                self.outputs,
                self.int_attrs,
                self.float_attrs,
                *self.groups,
            )
            if should_sync:
                self.stream.synchronize()
            if len(result) != len(self.outputs):
                raise RuntimeError("MC2 Torch operator returned an invalid output set")
            return tuple(self.outputs)
        except BaseException:
            self.failed = True
            raise

    def close(self):
        if self.closed:
            return
        self.closed = True
        if self.failed:
            _FAILED_LAUNCHES.append(self)


class _PreparedCppRunner:
    """Wrapper around C++ PreparedMegaKernelMc2 repeatable ACLNN executor."""

    def __init__(self, handle: Any, inputs: dict[str, Any], outputs: list[torch.Tensor], stream: Any):
        self._handle = handle
        self.inputs = inputs
        self.outputs = outputs
        self.stream = stream
        self.closed = False
        self.failed = False
        self.executor_repeatable = True
        self.workspace_tensor = handle.workspace()

    def validate_bindings(self):
        if self.closed or self.failed:
            raise RuntimeError("MC2 prepared executor is closed or failed")
        self._handle.validate_bindings()

    def run(self, sync: bool = False):
        if self.closed or self.failed:
            raise RuntimeError("MC2 prepared executor is closed or failed")
        try:
            self._handle.run()
            if sync:
                self.stream.synchronize()
            return tuple(self.outputs)
        except BaseException:
            self.failed = True
            raise

    def close(self):
        if self.closed:
            return
        self.closed = True
        try:
            self._handle.close()
        except BaseException:
            self.failed = True
            _FAILED_LAUNCHES.append(self)
            raise
        if self.failed or getattr(self._handle, "failed", False):
            _FAILED_LAUNCHES.append(self)


@dataclass
class _SpecOutputBuffers:
    """Reusable (rows, T, ...) ping-pong output buffers for uniform MTP verification."""

    hidden: torch.Tensor
    residual: torch.Tensor
    post: torch.Tensor
    comb: torch.Tensor


class _OutputBank:
    """Reusable non-status outputs and compact incoming mHC views for one ping-pong slot."""

    def __init__(self, heads: int, rows: int, device: Any, *, backing: _OutputBank | None = None):
        self.heads = heads
        self.rows = rows
        self.device = device
        self._spec_outputs: dict[int, _SpecOutputBuffers] = {}
        if backing is not None:
            # All non-status specs are row-major. Prefixes retain the aligned base and DMA tail.
            self.non_status = {idx: tensor[:rows] for idx, tensor in backing.non_status.items()}
        else:
            specs = stage28_output_specs(heads, rows)
            self.non_status = {
                idx: aligned_empty(specs[idx][0], specs[idx][1], device) for idx in NON_STATUS_OUTPUT_INDICES
            }
            # Initialize padding only on the owning bank, never on a captured prefix.
            self.non_status[17].zero_()
            self.non_status[18].zero_()
        if rows == 1:
            # No inter-row padding. Compact MLA and padded KDA views share the same aligned base.
            self.compact_post = self.non_status[17][0, :4].view(1, 4, 1)
            self.compact_comb = self.non_status[18][0, :16].view(1, 4, 4)
        elif backing is not None:
            self.compact_post = backing.compact_post[:rows]
            self.compact_comb = backing.compact_comb[:rows]
        else:
            self.compact_post = aligned_empty((rows, 4, 1), torch.float32, device)
            self.compact_comb = aligned_empty((rows, 4, 4), torch.float32, device)

    def get_spec_outputs(self, tokens_per_req: int) -> _SpecOutputBuffers:
        buf = self._spec_outputs.get(tokens_per_req)
        if buf is None:
            buf = _SpecOutputBuffers(
                hidden=aligned_empty((self.rows, tokens_per_req, 4096), torch.bfloat16, self.device),
                residual=aligned_empty((self.rows, tokens_per_req, 4, 4096), torch.bfloat16, self.device),
                post=torch.empty((self.rows, tokens_per_req, 4, 1), dtype=torch.float32, device=self.device),
                comb=torch.empty((self.rows, tokens_per_req, 4, 4), dtype=torch.float32, device=self.device),
            )
            self._spec_outputs[tokens_per_req] = buf
        return buf

    def build_outputs_list(self, status_buffers: dict[int, torch.Tensor]) -> list[torch.Tensor]:
        outputs: list[torch.Tensor] = []
        for idx in range(50):
            if idx in status_buffers:
                outputs.append(status_buffers[idx])
            else:
                outputs.append(self.non_status[idx])
        return outputs


def _merge_workspace(
    current: torch.Tensor | None,
    extras: list[torch.Tensor],
    workspace: torch.Tensor | None,
) -> torch.Tensor | None:
    """Keep the largest workspace tensor alive while retaining smaller retired buffers."""
    if workspace is None:
        return current
    if current is None:
        return workspace
    if workspace is current:
        return current
    if workspace.numel() > current.numel():
        extras.append(current)
        return workspace
    extras.append(workspace)
    return current


class _GeometryBucket:
    """Shared dynamic inputs, Layer-0 constants, ping-pong output banks, and workspace per (rows, stream)."""

    def __init__(
        self, rows: int, stream_ptr: int, device: Any, *, stream_banks: dict[tuple[int, int], _OutputBank] | None = None
    ):
        self.rows = rows
        self.stream_ptr = stream_ptr
        self.device = device
        self.pinned: bool = False
        self._default_state_indices = (
            torch.arange(rows, dtype=torch.int32, device=device).unsqueeze(1).expand(rows, 2).contiguous()
        )
        self._state_indices_active_rows: int | None = rows
        self.shared_inputs: dict[str, torch.Tensor] = {
            "x": aligned_empty((rows, 4, 4096), torch.bfloat16, device),
            "post_h_out": aligned_empty((rows, 4096), torch.bfloat16, device),
            "post_h_post": aligned_empty((rows, 128), torch.float32, device),
            "post_h_res": aligned_empty((rows, 128), torch.float32, device),
            "cu_seqlens": aligned_copy(torch.tensor([0, 1], dtype=torch.int32, device=device)),
            "state_indices": aligned_copy(self._default_state_indices),
        }
        self.shared_inputs["post_h_post"].zero_()
        self.shared_inputs["post_h_res"].zero_()
        self.eye_flat = torch.eye(4, dtype=torch.float32, device=device).reshape(1, 16).expand(rows, 16).contiguous()
        self.output_banks: dict[tuple[int, int], _OutputBank] = {}
        self._stream_banks = stream_banks
        self.mla_meta_groups: dict[tuple[Any, int, int, int], MlaMetadataGroupBuffers] = {}
        self._conv_gather_indices: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        self.shared_workspace: torch.Tensor | None = None
        self.extra_workspaces: list[torch.Tensor] = []
        self._status_slab: torch.Tensor | None = None
        self._status_slab_cap: int = 0
        self._status_slab_used: int = 0
        self._mla_status_slab: torch.Tensor | None = None
        self._mla_status_slab_cap: int = 0
        self._mla_status_slab_used: int = 0

    def alloc_mla_status_slot(self, total_mla_layers_hint: int = 12) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Allocate an 8-int32 status_out slice for one MLA layer from a compact MLA-only slab.

        Kept separate from KDA's 768*rows _status_slab so FULL ACLGraph status verification checks
        every int32 element written by KDA and MLA layers with zero uninitialized gaps.
        """
        slot_elems = 8
        if self._mla_status_slab is None:
            cap = max(1, int(total_mla_layers_hint))
            with torch.inference_mode(False):
                self._mla_status_slab = aligned_empty((cap * slot_elems,), torch.int32, self.device)
            self._mla_status_slab_cap = cap
            self._mla_status_slab_used = 0
        if self._mla_status_slab_used < self._mla_status_slab_cap:
            slot = self._mla_status_slab_used
            self._mla_status_slab_used += 1
            start = slot * slot_elems
            slc = self._mla_status_slab[start : start + slot_elems]
            return slc, self._mla_status_slab
        with torch.inference_mode(False):
            slc = aligned_empty((slot_elems,), torch.int32, self.device)
        return slc, None

    def alloc_status_buffers(
        self, total_layers_hint: int = 1
    ) -> tuple[dict[int, torch.Tensor], torch.Tensor, torch.Tensor | None]:
        """Allocate per-layer 512B-aligned status buffers, packed from one slab when capacity suffices."""
        layer_stride = _STATUS_SLAB_ELEMS_PER_ROW * self.rows
        if self._status_slab is None:
            cap = max(1, int(total_layers_hint))
            with torch.inference_mode(False):
                self._status_slab = aligned_empty((cap * layer_stride,), torch.int32, self.device)
            self._status_slab_cap = cap
            self._status_slab_used = 0
        if self._status_slab_used < self._status_slab_cap:
            slot = self._status_slab_used
            self._status_slab_used += 1
            start = slot * layer_stride
            layer_slab = self._status_slab[start : start + layer_stride]
            return _slice_status_layer_buffers(layer_slab, self.rows), layer_slab, self._status_slab
        with torch.inference_mode(False):
            layer_slab = aligned_empty((layer_stride,), torch.int32, self.device)
        return _slice_status_layer_buffers(layer_slab, self.rows), layer_slab, None

    def set_active_rows(self, active_rows: int) -> None:
        if active_rows < 0 or active_rows > self.rows:
            raise ValueError(f"active_rows ({active_rows}) out of range [0, {self.rows}]")
        if self._state_indices_active_rows == active_rows:
            return
        state_indices = self.shared_inputs["state_indices"]
        if active_rows > 0:
            state_indices[:active_rows].copy_(self._default_state_indices[:active_rows])
        if active_rows < self.rows:
            state_indices[active_rows:].fill_(-1)
        self._state_indices_active_rows = active_rows

    def get_conv_gather_indices(self, state_len: int) -> tuple[torch.Tensor, torch.Tensor]:
        pair = self._conv_gather_indices.get(state_len)
        if pair is None:
            arange_rows_stride = torch.arange(self.rows, dtype=torch.int64, device=self.device).unsqueeze(1) * int(
                state_len
            )
            arange_3 = torch.arange(3, dtype=torch.int64, device=self.device).unsqueeze(0)
            pair = (arange_rows_stride, arange_3)
            self._conv_gather_indices[state_len] = pair
        return pair

    def get_bank(self, heads: int, bank_index: int) -> _OutputBank:
        """Capture largest first (e.g. 64 down to 1) for maximum reuse on a serial stream."""
        key = (heads, bank_index & 1)
        bank = self.output_banks.get(key)
        if bank is None:
            backing = self._stream_banks.get(key) if self._stream_banks is not None else None
            if backing is not None and backing.rows >= self.rows:
                bank = _OutputBank(heads, self.rows, self.device, backing=backing)
            else:
                # Never resize an existing bank. Earlier captures keep their original tensors.
                bank = _OutputBank(heads, self.rows, self.device)
                if self._stream_banks is not None:
                    self._stream_banks[key] = bank
            self.output_banks[key] = bank
        return bank

    def get_or_create_mla_meta_group(
        self,
        group_key: Any,
        *,
        max_kv_blocks: int,
        max_idx_blocks: int,
        tail_bt_cols: int,
    ) -> MlaMetadataGroupBuffers:
        """Return a bucket-scoped shared MLA metadata buffer set, reused across release+recapture."""
        eff_kv = max(1, int(max_kv_blocks))
        eff_idx = max(1, int(max_idx_blocks))
        eff_tail = max(1, int(tail_bt_cols))
        cache_key = (group_key, eff_kv, eff_idx, eff_tail)
        bufs = self.mla_meta_groups.get(cache_key)
        if bufs is None:
            bufs = MlaMetadataGroupBuffers.allocate(
                self.rows,
                max_kv_blocks=eff_kv,
                max_idx_blocks=eff_idx,
                tail_bt_cols=eff_tail,
                device=self.device,
            )
            self.mla_meta_groups[cache_key] = bufs
        return bufs

    def update_workspace(self, workspace: torch.Tensor | None) -> None:
        self.shared_workspace = _merge_workspace(self.shared_workspace, self.extra_workspaces, workspace)


@dataclass
class _PendingCommit:
    session: Any
    prov_conv: torch.Tensor
    prov_rec: torch.Tensor
    dst_conv: torch.Tensor
    dst_rec: torch.Tensor
    conv_slots: torch.Tensor
    rec_slots: torch.Tensor
    conv_writeback: torch.Tensor | None
    status_buffers: tuple[torch.Tensor, ...]
    active_rows: int | None = None
    spec_rec_snapshots: tuple[torch.Tensor, ...] | None = None
    spec_rec_slots: torch.Tensor | None = None
    status_slab_slice: torch.Tensor | None = None
    status_slab_owner: torch.Tensor | None = None


class SharedStepBufferPool:
    """Worker-wide bounded LRU pool sharing step buffers, ping-pong banks, workspace, and atomic TX state."""

    def __init__(
        self,
        device: Any,
        max_cached_geometries: int = 8,
        *,
        control_device: Any = None,
        reuse_output_banks_across_buckets: bool = False,
    ):
        if type(max_cached_geometries) is not int or max_cached_geometries < 1:
            raise ValueError("max_cached_geometries must be a positive integer")
        self.device = torch.device(device)
        self.control_device = torch.device(self.device if control_device is None else control_device)
        self.max_cached_geometries = max_cached_geometries
        self.reuse_output_banks_across_buckets = reuse_output_banks_across_buckets
        self._stream_banks: dict[int, dict[tuple[int, int], _OutputBank]] = {}
        self._buckets: OrderedDict[tuple[int, int], _GeometryBucket] = OrderedDict()
        self._sessions: list[Any] = []
        self._pending: list[_PendingCommit] = []
        self._tx_failed = False
        self._agree_scratch: torch.Tensor | None = None
        self._preflight_scratch: torch.Tensor | None = None
        self._step_contract_scratch: torch.Tensor | None = None
        self._step_contract_compact_scratch: torch.Tensor | None = None
        self._dp_unified_step_scratch: torch.Tensor | None = None
        self._dp_unified_compact_scratch: torch.Tensor | None = None
        self.shared_workspace: torch.Tensor | None = None
        self.extra_workspaces: list[torch.Tensor] = []
        self._workspaces_by_stream: dict[int, torch.Tensor] = {}
        self._extra_workspaces_by_stream: dict[int, list[torch.Tensor]] = {}
        self._batched_commit_tables: OrderedDict[Any, tuple[torch.Tensor, ...]] = OrderedDict()

    def get_workspace(self, stream_ptr: int) -> torch.Tensor | None:
        """Return the reusable workspace bound exclusively to ``stream_ptr``."""
        return self._workspaces_by_stream.get(int(stream_ptr))

    def _sync_compat_workspaces(self) -> None:
        """Rebuild legacy shared_workspace/extra_workspaces strictly from live stream workspaces."""
        if not self._workspaces_by_stream:
            self.shared_workspace = None
            self.extra_workspaces = []
            return
        if len(self._workspaces_by_stream) == 1:
            sptr, ws = next(iter(self._workspaces_by_stream.items()))
            self.shared_workspace = ws
            self.extra_workspaces = list(self._extra_workspaces_by_stream.get(sptr, ()))
            return
        best = max(self._workspaces_by_stream.values(), key=lambda t: int(t.numel()) * int(t.element_size()))
        self.shared_workspace = best
        extras: list[torch.Tensor] = []
        for sptr, ws in self._workspaces_by_stream.items():
            if ws is not best:
                extras.append(ws)
            extras.extend(self._extra_workspaces_by_stream.get(sptr, ()))
        self.extra_workspaces = extras

    def _retire_stream_workspaces(self, stream_ptr: int) -> None:
        """Drop per-stream workspaces once no geometry bucket remains on ``stream_ptr``."""
        sptr = int(stream_ptr)
        removed_main = self._workspaces_by_stream.pop(sptr, None)
        removed_extras = self._extra_workspaces_by_stream.pop(sptr, None)
        if removed_main is not None or removed_extras is not None:
            self._sync_compat_workspaces()

    def _on_session_closed(self, session: Any) -> None:
        """Release pool buckets and workspaces once all sessions close and no pinned/pending work remains."""
        del session
        if self._pending or any(bucket.pinned for bucket in self._buckets.values()):
            return
        if self._sessions and all(getattr(s, "_closed", False) for s in self._sessions):
            self.close_all()

    def update_workspace(self, workspace: torch.Tensor | None, *, stream_ptr: int | None = None) -> None:
        """Retain the largest workspace per stream so sequential graphs reuse buffers without cross-stream aliasing."""
        if stream_ptr is None:
            self.shared_workspace = _merge_workspace(self.shared_workspace, self.extra_workspaces, workspace)
            return
        sptr = int(stream_ptr)
        extras = self._extra_workspaces_by_stream.setdefault(sptr, [])
        merged = _merge_workspace(self._workspaces_by_stream.get(sptr), extras, workspace)
        if merged is not None:
            self._workspaces_by_stream[sptr] = merged
        self._sync_compat_workspaces()

    def register_session(self, session: Any) -> None:
        if session not in self._sessions:
            self._sessions.append(session)

    def get_agree_scratch(self) -> torch.Tensor:
        if self._agree_scratch is None:
            with torch.inference_mode(False):
                self._agree_scratch = torch.zeros(1, dtype=torch.int32, device=self.control_device)
        return self._agree_scratch

    def get_preflight_scratch(self) -> torch.Tensor:
        if self._preflight_scratch is None:
            with torch.inference_mode(False):
                self._preflight_scratch = torch.zeros(1, dtype=torch.int32, device=self.control_device)
        return self._preflight_scratch

    def get_step_contract_scratch(self) -> torch.Tensor:
        if self._step_contract_scratch is None:
            with torch.inference_mode(False):
                self._step_contract_scratch = torch.zeros(35, dtype=torch.int32, device=self.control_device)
        return self._step_contract_scratch

    def get_step_contract_compact_scratch(self) -> torch.Tensor:
        if self._step_contract_compact_scratch is None:
            with torch.inference_mode(False):
                self._step_contract_compact_scratch = torch.zeros(3, dtype=torch.int64, device=self.control_device)
        return self._step_contract_compact_scratch

    def get_dp_unified_step_scratch(self, numel: int) -> torch.Tensor:
        if type(numel) is not int or numel < 1:
            raise ValueError("numel must be a positive integer")
        if self._dp_unified_step_scratch is None or int(self._dp_unified_step_scratch.numel()) != numel:
            with torch.inference_mode(False):
                self._dp_unified_step_scratch = torch.zeros(numel, dtype=torch.int32, device=self.control_device)
        return self._dp_unified_step_scratch

    def get_dp_unified_compact_scratch(self, numel: int) -> torch.Tensor:
        if type(numel) is not int or numel < 1:
            raise ValueError("numel must be a positive integer")
        if self._dp_unified_compact_scratch is None or int(self._dp_unified_compact_scratch.numel()) != numel:
            with torch.inference_mode(False):
                self._dp_unified_compact_scratch = torch.zeros(numel, dtype=torch.int64, device=self.control_device)
        return self._dp_unified_compact_scratch

    def touch_bucket(self, key: tuple[int, int]) -> None:
        if key in self._buckets:
            self._buckets.move_to_end(key)

    def pin_geometry(self, key: tuple[int, int]) -> None:
        bucket = self._buckets.get(key)
        if bucket is None:
            raise KeyError(f"cannot pin unknown geometry bucket {key}")
        bucket.pinned = True

    def unpin_geometry(self, key: tuple[int, int]) -> None:
        bucket = self._buckets.get(key)
        if bucket is not None:
            bucket.pinned = False

    def unpin_all_geometries(self) -> None:
        for bucket in self._buckets.values():
            bucket.pinned = False

    def _unpinned_count(self) -> int:
        return sum(1 for bucket in self._buckets.values() if not bucket.pinned)

    def get_or_create_bucket(self, rows: int, stream_ptr: int) -> _GeometryBucket:
        key = (rows, stream_ptr)
        bucket = self._buckets.get(key)
        if bucket is not None:
            self._buckets.move_to_end(key)
            return bucket
        if self._pending:
            raise RuntimeError("cannot evict or allocate a new geometry bucket while a step transaction is pending")
        if self._unpinned_count() >= self.max_cached_geometries and self.device.type == "npu" and hasattr(torch, "npu"):
            stream = torch.npu.current_stream(self.device)
            sync = getattr(stream, "synchronize", None)
            if callable(sync):
                sync()
        while self._unpinned_count() >= self.max_cached_geometries:
            evicted_key = None
            for cand_key, cand_bucket in self._buckets.items():
                if not cand_bucket.pinned:
                    evicted_key = cand_key
                    break
            if evicted_key is None:
                break
            del self._buckets[evicted_key]
            self._batched_commit_tables.clear()
            for session in self._sessions:
                session._evict_geometry(evicted_key)
            evicted_stream_ptr = evicted_key[1]
            if not any(cand_key[1] == evicted_stream_ptr for cand_key in self._buckets):
                self._retire_stream_workspaces(evicted_stream_ptr)
                self._stream_banks.pop(evicted_stream_ptr, None)
        banks = self._stream_banks.setdefault(stream_ptr, {}) if self.reuse_output_banks_across_buckets else None
        bucket = _GeometryBucket(rows, stream_ptr, self.device, stream_banks=banks)
        self._buckets[key] = bucket
        return bucket

    def has_pending(self) -> bool:
        return bool(self._pending)

    def record_pending(self, entry: _PendingCommit) -> None:
        if self._tx_failed:
            raise RuntimeError("MC2 step transaction already failed; abort the distributed job")
        self._pending.append(entry)

    def _mark_sessions_failed(self) -> None:
        self._tx_failed = True
        for session in self._sessions:
            session._failed = True
        for entry in self._pending:
            entry.session._failed = True
        self._pending.clear()

    def abort_step(self, *, mark_failed: bool = True) -> None:
        if mark_failed:
            self._mark_sessions_failed()
            return
        self._pending.clear()

    def _dispatch_batched_scatter_group(
        self,
        group_items: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
        active_rows: int,
        row_size: int,
        triton_ops: tuple[Any, Any, Any],
    ) -> None:
        if len(group_items) == 1:
            dst_view, src, slots = group_items[0]
            triton_ops[1](dst_view, slots, src)
            return
        # Guard against synthetic callers passing duplicate dst caches in one batch.
        dst_ptrs_seen: set[int] = set()
        round_items: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
        remainder: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
        for item in group_items:
            dptr = item[0].data_ptr()
            if dptr in dst_ptrs_seen:
                remainder.append(item)
            else:
                dst_ptrs_seen.add(dptr)
                round_items.append(item)
        if remainder:
            self._dispatch_batched_scatter_group(round_items, active_rows, row_size, triton_ops)
            self._dispatch_batched_scatter_group(remainder, active_rows, row_size, triton_ops)
            return
        dst_ref = round_items[0][0]
        device = dst_ref.device
        cache_key = (
            device.type,
            device.index,
            tuple(
                (d.data_ptr(), s.data_ptr(), sl.data_ptr(), int(d.stride(0)), int(s.stride(0)), int(sl.stride(0)))
                for d, s, sl in round_items
            ),
        )
        tables = self._batched_commit_tables.get(cache_key)
        if tables is None:
            host_tbl = torch.tensor(
                [
                    [int(d.data_ptr()) for d, _, _ in round_items],
                    [int(s.data_ptr()) for _, s, _ in round_items],
                    [int(sl.data_ptr()) for _, _, sl in round_items],
                    [int(d.stride(0)) for d, _, _ in round_items],
                    [int(s.stride(0)) for _, s, _ in round_items],
                    [int(sl.stride(0)) for _, _, sl in round_items],
                ],
                dtype=torch.int64,
            )
            with torch.inference_mode(False):
                dev_tbl = host_tbl.to(device=device)
            tables = (dev_tbl[0], dev_tbl[1], dev_tbl[2], dev_tbl[3], dev_tbl[4], dev_tbl[5])
            self._batched_commit_tables[cache_key] = tables
            while len(self._batched_commit_tables) > _MAX_BATCHED_COMMIT_TABLES:
                self._batched_commit_tables.popitem(last=False)
        else:
            self._batched_commit_tables.move_to_end(cache_key)
        dst_addrs, src_addrs, slots_addrs, dst_strides, src_strides, slots_strides = tables
        triton_ops[2](
            dst_ref,
            dst_addrs,
            src_addrs,
            slots_addrs,
            dst_strides,
            src_strides,
            slots_strides,
            active_rows=active_rows,
            row_size=row_size,
        )

    def _commit_entries(self, entries: list[_PendingCommit]) -> None:
        triton_ops = _get_triton_state_index_ops()
        if triton_ops is None:
            for entry in entries:
                _commit_compact_slots(
                    entry.dst_conv,
                    entry.prov_conv,
                    entry.conv_slots,
                    is_conv=True,
                    active_rows=entry.active_rows,
                )
                if entry.spec_rec_snapshots is not None and entry.spec_rec_slots is not None:
                    for step_idx, snap in enumerate(entry.spec_rec_snapshots):
                        _commit_compact_slots(
                            entry.dst_rec,
                            snap,
                            entry.spec_rec_slots[:, step_idx],
                            is_conv=False,
                            active_rows=entry.active_rows,
                        )
                else:
                    _commit_compact_slots(
                        entry.dst_rec,
                        entry.prov_rec,
                        entry.rec_slots,
                        is_conv=False,
                        active_rows=entry.active_rows,
                    )
                if entry.conv_writeback is not None:
                    entry.conv_writeback.copy_(entry.dst_conv)
            return

        conv_groups: dict[tuple[Any, ...], list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]] = {}
        rec_groups: dict[tuple[Any, ...], list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]] = {}
        fallback_conv: list[_PendingCommit] = []
        fallback_rec: list[_PendingCommit] = []
        writebacks: list[_PendingCommit] = []

        for entry in entries:
            if entry.conv_writeback is not None:
                writebacks.append(entry)
            if entry.active_rows is not None and entry.active_rows <= 0:
                continue

            # Conv state commit grouping
            if entry.active_rows is not None:
                eff_conv_rows = entry.active_rows
                src_conv = entry.prov_conv[:eff_conv_rows]
                c_slots = entry.conv_slots[:eff_conv_rows]
                eff_rec_rows = entry.active_rows
                src_rec = entry.prov_rec[:eff_rec_rows]
                r_slots = entry.rec_slots[:eff_rec_rows]
            else:
                eff_conv_rows = int(entry.conv_slots.numel())
                src_conv = entry.prov_conv
                c_slots = entry.conv_slots
                eff_rec_rows = int(entry.rec_slots.numel())
                src_rec = entry.prov_rec
                r_slots = entry.rec_slots

            if eff_conv_rows > 0:
                write_len = int(src_conv.shape[1]) if src_conv.ndim >= 2 else 0
                if not _physical_dim_first_conv(entry.dst_conv) and entry.dst_conv.ndim >= 2 and write_len > 0:
                    dst_conv_view = (
                        entry.dst_conv
                        if int(entry.dst_conv.shape[1]) == write_len
                        else entry.dst_conv[:, :write_len, :]
                    )
                    if (
                        dst_conv_view.device.type == "npu"
                        and src_conv.device == dst_conv_view.device
                        and c_slots.device == dst_conv_view.device
                        and dst_conv_view.dtype == src_conv.dtype
                        and c_slots.dtype == torch.int64
                        and c_slots.ndim == 1
                        and int(c_slots.numel()) == eff_conv_rows
                        and _is_row_contiguous_strided(dst_conv_view)
                        and _is_row_contiguous_strided(src_conv)
                        and tuple(src_conv.shape) == (eff_conv_rows, *dst_conv_view.shape[1:])
                    ):
                        conv_row_size = math.prod(dst_conv_view.shape[1:])
                        conv_key = (
                            dst_conv_view.device.type,
                            dst_conv_view.device.index,
                            dst_conv_view.dtype,
                            conv_row_size,
                            eff_conv_rows,
                        )
                        conv_groups.setdefault(conv_key, []).append((dst_conv_view, src_conv, c_slots))
                    else:
                        fallback_conv.append(entry)
                else:
                    fallback_conv.append(entry)

            # Recurrent state commit grouping
            if entry.spec_rec_snapshots is not None and entry.spec_rec_slots is not None:
                fallback_rec.append(entry)
            elif eff_rec_rows > 0:
                if (
                    entry.dst_rec.device.type == "npu"
                    and src_rec.device == entry.dst_rec.device
                    and r_slots.device == entry.dst_rec.device
                    and entry.dst_rec.dtype == src_rec.dtype
                    and r_slots.dtype == torch.int64
                    and r_slots.ndim == 1
                    and int(r_slots.numel()) == eff_rec_rows
                    and _is_row_contiguous_strided(entry.dst_rec)
                    and _is_row_contiguous_strided(src_rec)
                    and tuple(src_rec.shape) == (eff_rec_rows, *entry.dst_rec.shape[1:])
                ):
                    rec_row_size = math.prod(entry.dst_rec.shape[1:])
                    rec_key = (
                        entry.dst_rec.device.type,
                        entry.dst_rec.device.index,
                        entry.dst_rec.dtype,
                        rec_row_size,
                        eff_rec_rows,
                    )
                    rec_groups.setdefault(rec_key, []).append((entry.dst_rec, src_rec, r_slots))
                else:
                    fallback_rec.append(entry)

        for (_, _, _, row_size, active_rows), group_items in conv_groups.items():
            self._dispatch_batched_scatter_group(group_items, active_rows, row_size, triton_ops)
        for (_, _, _, row_size, active_rows), group_items in rec_groups.items():
            self._dispatch_batched_scatter_group(group_items, active_rows, row_size, triton_ops)
        for entry in fallback_conv:
            _commit_compact_slots(
                entry.dst_conv,
                entry.prov_conv,
                entry.conv_slots,
                is_conv=True,
                active_rows=entry.active_rows,
            )
        for entry in fallback_rec:
            if entry.spec_rec_snapshots is not None and entry.spec_rec_slots is not None:
                for step_idx, snap in enumerate(entry.spec_rec_snapshots):
                    _commit_compact_slots(
                        entry.dst_rec,
                        snap,
                        entry.spec_rec_slots[:, step_idx],
                        is_conv=False,
                        active_rows=entry.active_rows,
                    )
            else:
                _commit_compact_slots(
                    entry.dst_rec,
                    entry.prov_rec,
                    entry.rec_slots,
                    is_conv=False,
                    active_rows=entry.active_rows,
                )
        for entry in writebacks:
            entry.conv_writeback.copy_(entry.dst_conv)

    def _check_entries_status_bad(
        self,
        entries: list[_PendingCommit],
        *,
        status_slab_view: torch.Tensor | None = None,
    ) -> int:
        if not entries:
            return 0
        if status_slab_view is not None:
            return int(bool(torch.any(status_slab_view != 0).item()))
        auto_slab = None
        if all(_entry_matches_status_slab(entry) for entry in entries):
            auto_slab = _contiguous_status_slab_view(
                [entry.status_slab_slice for entry in entries],
                [entry.status_slab_owner for entry in entries],
            )
        if auto_slab is not None:
            return int(bool(torch.any(auto_slab != 0).item()))
        checks = []
        for entry in entries:
            for status_tensor in entry.status_buffers:
                checks.append(torch.any(status_tensor != 0))
        return int(bool(torch.any(torch.stack(checks)).item())) if checks else 0

    def check_pending_statuses_local(self) -> None:
        """Verify all pending entries' device status outputs locally (caller performs collective agreement)."""
        if not self._pending:
            return
        entries = self._pending
        self._pending = []
        try:
            if self._check_entries_status_bad(entries):
                raise MegaKernelCollectiveError("MC2 step status or execution check failed locally; abort job")
        except BaseException:
            self._mark_sessions_failed()
            raise

    def finalize_entries(
        self,
        entries: list[_PendingCommit],
        control_device: Any,
        control_group: Any,
        *,
        local_error: Exception | None = None,
        status_slab_view: torch.Tensor | None = None,
    ) -> None:
        """Validate all entries' status outputs in one reduction and commit active slots atomically."""
        if not entries and local_error is None:
            return
        ctrl_device = torch.device(control_device)
        scratch = self.get_agree_scratch() if ctrl_device == self.control_device else None
        try:
            check_error: Exception | None = None
            local_bad = 1
            if local_error is None and entries:
                try:
                    local_bad = self._check_entries_status_bad(entries, status_slab_view=status_slab_view)
                except Exception as exc:
                    check_error = exc
                    local_bad = 1
            cause = local_error if local_error is not None else check_error
            flag = scratch if scratch is not None else torch.empty(1, dtype=torch.int32, device=ctrl_device)
            flag[0] = local_bad
            torch.distributed.all_reduce(flag, op=torch.distributed.ReduceOp.MAX, group=control_group)
            if bool(flag.item()):
                raise MegaKernelCollectiveError(
                    "MC2 step status or execution check failed on at least one rank; abort job without state commit"
                ) from cause
            commit_error = None
            try:
                self._commit_entries(entries)
            except Exception as exc:
                commit_error = exc
            # All ranks must unconditionally participate in commit agreement so a
            # local commit failure on one rank never deadlocks peers.
            agree_or_abort(
                commit_error,
                ctrl_device,
                control_group,
                "MC2 deferred state commit",
                scratch=scratch,
            )
        except BaseException:
            self._mark_sessions_failed()
            raise

    def finalize_step(self, control_device: Any, control_group: Any, *, local_error: Exception | None = None) -> None:
        """Validate all pending layers' status outputs in one reduction and commit active slots atomically."""
        if not self._pending and local_error is None:
            return
        pending = self._pending
        self.finalize_entries(pending, control_device, control_group, local_error=local_error)
        self._pending = []

    def close_all(self) -> None:
        self._pending.clear()
        self.unpin_all_geometries()
        self._buckets.clear()
        self._stream_banks.clear()
        self._batched_commit_tables.clear()
        self.shared_workspace = None
        self.extra_workspaces.clear()
        self._workspaces_by_stream.clear()
        self._extra_workspaces_by_stream.clear()


@dataclass
class _LayerSpecBuffers:
    """Per-layer provisional state and status snapshots for uniform MTP verification (T > 1)."""

    tokens_per_req: int
    prov_conv_spec: torch.Tensor
    prov_rec_snaps: tuple[torch.Tensor, ...]
    status_snaps: tuple[tuple[torch.Tensor, ...], ...]

    @property
    def all_status_buffers(self) -> tuple[torch.Tensor, ...]:
        return tuple(buf for snap in self.status_snaps for buf in snap)


@dataclass
class _LayerGeometryBinding:
    key: tuple[Any, ...]
    bucket: _GeometryBucket
    bank: _OutputBank
    prov_conv: torch.Tensor
    prov_rec: torch.Tensor
    status_buffers: dict[int, torch.Tensor]
    outputs: list[torch.Tensor]
    runner: _PreparedCppRunner | _TorchBoundBuffers
    input_list: list[Any]
    spec_buffers: dict[int, _LayerSpecBuffers] | None = None
    status_slab_slice: torch.Tensor | None = None
    status_slab_owner: torch.Tensor | None = None
    direct_live_ssm: bool = False
    direct_prev_bank: _OutputBank | None = None

    def close(self) -> None:
        self.runner.close()


class _LegacyBridgeInfo:
    """Expose reviewed protocol metadata expected by existing adapter checks."""

    def __init__(self, protocol: str, stage_limit: int, header_sha256: str, heads_per_shard: int):
        self.independent_ep_protocol = protocol
        self.stage_limit = stage_limit
        self.generated_header_sha256 = header_sha256
        self.heads_per_shard = heads_per_shard


class MegaKernelTorchSession:
    """Layer-bound MC2 execution session using shared step buffers and repeatable C++ executors."""

    def __init__(
        self,
        config: Mc2SessionConfig,
        model_epoch: Callable[[], str],
        *,
        op: Any,
        prepare_fn: Any = None,
        layer_idx: int = 0,
        layer_ordinal: int = 0,
        static_weights: Mapping[str, Any] | None = None,
        attrs: Mapping[str, Any] | None = None,
        buffer_pool: SharedStepBufferPool | None = None,
        bridge: Any = None,
        supports_strided_live_ssm: bool | None = None,
    ):
        if not callable(model_epoch):
            raise TypeError("reliable model_epoch callable is required")
        config.reviewed_abi.validate()
        protocol, stage_limit = self._resolve_protocol(config)
        header_sha = config.generated_header_sha256
        if header_sha is None:
            header = Path(config.generated_header_path)
            if not header.is_absolute() or not header.is_file():
                raise ValueError("supply absolute generated ACLNN header path")
            header_sha = hashlib.sha256(header.read_bytes()).hexdigest()
        if header_sha != config.reviewed_abi.generated_header_sha256 or protocol != config.reviewed_abi.protocol:
            raise ValueError("generated header or protocol disagrees with reviewed ABI")
        self.config = config
        self.model_epoch = model_epoch
        self._op = op
        self._prepare_fn = prepare_fn
        self.supports_strided_live_ssm: bool = (
            bool(supports_strided_live_ssm)
            if supports_strided_live_ssm is not None
            else bool(_MC2_EXTENSION_SUPPORTS_STRIDED_LIVE_SSM)
        )
        self.layer_idx = layer_idx
        self.layer_ordinal = layer_ordinal
        self.heads_per_shard = config.heads_per_shard
        self.stage_limit = stage_limit
        self.protocol = protocol
        compute_dev = config.compute_device if config.compute_device is not None else config.control_device
        self.device = torch.device(compute_dev)
        self.control_device = torch.device(config.control_device)
        self.pool = buffer_pool or SharedStepBufferPool(
            self.device, config.max_cached_geometries, control_device=self.control_device
        )
        self.pool.register_session(self)
        self.bridge = bridge or _LegacyBridgeInfo(protocol, stage_limit, header_sha, config.heads_per_shard)
        self._epoch: str | None = None
        self._static_weights = dict(static_weights) if static_weights is not None else None
        self._attrs = dict(attrs) if attrs is not None else None
        self._int_attrs = (
            [_integer_attribute(name, self._attrs[name]) for name in _INT_ATTRIBUTES]
            if self._attrs is not None
            else None
        )
        self._float_attrs = (
            [float(self._attrs[name]) for name in _FLOAT_ATTRIBUTES] if self._attrs is not None else None
        )
        self._groups = (
            config.tp_group_name,
            config.ep_group_name,
            config.tp_algorithm,
            config.ep_algorithm,
            config.ep_rank,
            config.propagation_rounds,
        )
        self._bindings: OrderedDict[tuple[Any, ...], _LayerGeometryBinding] = OrderedDict()
        self._closed = False
        self._failed = False
        self._lock = threading.Lock()
        self._prov_conv_pool: torch.Tensor | None = None
        self._prov_rec_pool: torch.Tensor | None = None
        self._prov_pool_rows: int = 0
        self._retired_prov_pools: list[torch.Tensor] = []
        self._spec_rec_pool: torch.Tensor | None = None
        self._spec_rec_pool_shape: tuple[int, int] = (0, 0)
        self._retired_spec_pools: list[torch.Tensor] = []
        self.capture_routes: bool = False
        self.last_route_ids: torch.Tensor | None = None
        self.last_route_weights: torch.Tensor | None = None

    @staticmethod
    def _resolve_protocol(config: Mc2SessionConfig) -> tuple[str, int]:
        if config.general_topology and not config.native_shared:
            raise ValueError("general topology requires native shared mode")
        replicated_shared_admitted = (
            type(config.propagation_rounds) is int and (config.propagation_rounds & REPLICATED_SHARED_TAG) != 0
        )
        routed_tp_admitted = type(config.propagation_rounds) is int and (config.propagation_rounds & ROUTED_TP_TAG) != 0
        if config.routed_moe_tp is not routed_tp_admitted:
            raise ValueError("routed_moe_tp must agree with ROUTED_TP_TAG in propagation_rounds")
        if config.routed_moe_tp:
            tp_size = torch.distributed.get_world_size(config.tp_group)
            expected = admission_control(1, tp_size, config.framework_admission, routed_moe_tp=True)
            if config.propagation_rounds != expected:
                raise ValueError("invalid routed_moe_tp admission control for TP group")
            if not config.native_shared or not config.padding_supported or not config.shared_tp_sharded:
                raise ValueError("routed_moe_tp requires native shared, padding, and TP-sharded shared expert")
            if config.ep_rank not in (None, 0):
                raise ValueError("routed_moe_tp requires ep_rank == 0")
        if config.native_shared and (
            not config.padding_supported or (not config.shared_tp_sharded and not replicated_shared_admitted)
        ):
            raise ValueError("native shared mode requires sharded shared and padding support")
        for candidate, flag in (
            ("stage29-irregular-tp-ep-native-shared-v1", config.general_topology),
            (NATIVE_SHARED_PROTOCOL, config.native_shared),
            ("stage27-tp-ep-grid-padded-shared-v1", config.shared_tp_sharded and config.padding_supported),
            ("stage26-overlap-tp-ep-padded-shared-v1", config.shared_tp_sharded),
            ("stage25-tp1-ep-padding-bf16-w8a8-v2", config.padding_supported),
        ):
            if flag:
                return candidate, PROTOCOL_STAGE_MAP[candidate]
        return "stage24-v9-tp1-ep-no-padding-bf16-w8a8-v1", 24

    def _evict_geometry(self, key: tuple[int, int]) -> None:
        for cand_key in [k for k in self._bindings if k[:2] == key]:
            binding = self._bindings.pop(cand_key, None)
            if binding is not None:
                binding.close()

    def _check_epoch_and_groups(self) -> None:
        if self._closed or self._failed:
            raise RuntimeError("MC2 session is closed or failed")
        epoch = self.model_epoch()
        if not isinstance(epoch, str) or not epoch:
            raise ValueError("model/communicator epoch must be a nonempty string")
        if self._epoch is None:
            self._epoch = epoch
        elif epoch != self._epoch:
            raise RuntimeError("model/communicator epoch changed; discard session")

    def _resolve_comm_groups(self) -> tuple[str, str, str, str, int, int]:
        if all(x is not None for x in self._groups):
            return self._groups  # type: ignore[return-value]
        tp_name = self.config.tp_group._get_backend(self.device).get_hccl_comm_name(
            torch.distributed.get_rank(self.config.tp_group)
        )
        ep_name = self.config.ep_group._get_backend(self.device).get_hccl_comm_name(
            torch.distributed.get_rank(self.config.ep_group)
        )
        ep_rank = torch.distributed.get_rank(self.config.ep_group)
        self._groups = (
            tp_name,
            ep_name,
            self.config.tp_algorithm,
            self.config.ep_algorithm,
            ep_rank,
            self.config.propagation_rounds,
        )
        return self._groups

    def _build_binding(
        self,
        rows: int,
        stream: Any,
        *,
        live_conv_state: torch.Tensor | None = None,
        live_recurrent_state: torch.Tensor | None = None,
        state_indices: torch.Tensor | None = None,
        direct_prev_bank: _OutputBank | None = None,
    ) -> _LayerGeometryBinding:
        """Allocate or bind per-layer inputs, outputs, and repeatable runner for a fixed row geometry and stream."""
        if self._static_weights is None or self._attrs is None or self._int_attrs is None or self._float_attrs is None:
            raise RuntimeError("static weights and attrs must be bound before preparing MC2 geometry")
        if rows <= 0 or rows > self.config.reviewed_abi.max_rows_per_source:
            raise ValueError("rows exceeds reviewed ABI max_rows_per_source")
        if live_conv_state is not None or live_recurrent_state is not None or state_indices is not None:
            if live_conv_state is None or live_recurrent_state is None or state_indices is None:
                raise ValueError(
                    "live_conv_state, live_recurrent_state, and state_indices must all be provided together"
                )
            use_direct = True
        else:
            use_direct = False
        stream_ptr = int(stream.npu_stream)
        if not stream_ptr:
            raise ValueError("current NPU stream is unavailable")
        bucket = self.pool.get_or_create_bucket(rows, stream_ptr)
        bank = bucket.get_bank(self.heads_per_shard, self.layer_ordinal & 1)
        if direct_prev_bank is not None:
            if direct_prev_bank is bank:
                raise ValueError("direct_prev_bank must be disjoint from the target layer's output bank")
            if direct_prev_bank.rows != rows or direct_prev_bank.device != self.device:
                raise ValueError("direct_prev_bank geometry or device mismatch")
        direct_prev_ptr = int(direct_prev_bank.non_status[15].data_ptr()) if direct_prev_bank is not None else 0
        if use_direct:
            assert live_conv_state is not None and live_recurrent_state is not None and state_indices is not None
            prov_conv = live_conv_state
            prov_rec = live_recurrent_state
            bound_state_indices = state_indices
            cache_key: tuple[Any, ...] = (
                rows,
                stream_ptr,
                int(live_conv_state.data_ptr()),
                int(live_recurrent_state.data_ptr()),
                int(state_indices.data_ptr()),
                direct_prev_ptr,
            )
        else:
            if self._prov_conv_pool is not None and self._prov_rec_pool is not None and rows <= self._prov_pool_rows:
                prov_conv = self._prov_conv_pool[:rows]
                prov_rec = self._prov_rec_pool[:rows]
            else:
                prov_conv = aligned_empty((rows, 3, self.heads_per_shard * 384), torch.bfloat16, self.device)
                prov_rec = aligned_empty((rows, self.heads_per_shard, 128, 128), torch.float32, self.device)
            bound_state_indices = bucket.shared_inputs["state_indices"]
            cache_key = (rows, stream_ptr, direct_prev_ptr) if direct_prev_ptr else (rows, stream_ptr)
        status_buffers, status_slab_slice, status_slab_owner = bucket.alloc_status_buffers(
            max(1, len(self.pool._sessions))
        )
        outputs = bank.build_outputs_list(status_buffers)
        inputs: dict[str, Any] = {name: None for name in MC2_INPUT_NAMES}
        inputs.update(self._static_weights)
        if direct_prev_bank is not None:
            in_x = direct_prev_bank.non_status[15].view(rows, 4, 4096)
            in_post_h_out = direct_prev_bank.non_status[37]
            in_post_h_post = direct_prev_bank.non_status[17]
            in_post_h_res = direct_prev_bank.non_status[18]
        else:
            in_x = bucket.shared_inputs["x"]
            in_post_h_out = bucket.shared_inputs["post_h_out"]
            in_post_h_post = bucket.shared_inputs["post_h_post"]
            in_post_h_res = bucket.shared_inputs["post_h_res"]
        inputs.update(
            x=in_x,
            post_h_out=in_post_h_out,
            post_h_post=in_post_h_post,
            post_h_res=in_post_h_res,
            cu_seqlens=bucket.shared_inputs["cu_seqlens"],
            state_indices=bound_state_indices,
            conv_state=prov_conv,
            recurrent_state=prov_rec,
        )
        groups = self._resolve_comm_groups()
        input_list = [inputs[name] for name in MC2_INPUT_NAMES]
        if self.config.repeatable_executor and self._prepare_fn is not None:
            stream_ws = self.pool.get_workspace(stream_ptr)
            shared_ws = stream_ws if stream_ws is not None else bucket.shared_workspace
            npu_mod, cur_ptr = _current_npu_stream_ptr(self.device)
            stream_ctx = getattr(npu_mod, "stream", None)
            ctx = (
                stream_ctx(stream)
                if callable(stream_ctx) and cur_ptr is not None and cur_ptr != stream_ptr
                else nullcontext()
            )
            with ctx:
                handle = self._prepare_fn(
                    input_list,
                    outputs,
                    self._int_attrs,
                    self._float_attrs,
                    *groups,
                    shared_ws,
                )
            ws = handle.workspace()
            self.pool.update_workspace(ws, stream_ptr=stream_ptr)
            stream_ws_after = self.pool.get_workspace(stream_ptr)
            bucket.update_workspace(stream_ws_after if stream_ws_after is not None else ws)
            runner: _PreparedCppRunner | _TorchBoundBuffers = _PreparedCppRunner(handle, inputs, outputs, stream)
        else:
            runner = _TorchBoundBuffers(
                inputs,
                outputs,
                self._attrs,
                groups,
                stream,
                self._op,
                sync_on_run=self.config.sync_per_layer,
            )
        binding = _LayerGeometryBinding(
            key=cache_key,
            bucket=bucket,
            bank=bank,
            prov_conv=prov_conv,
            prov_rec=prov_rec,
            status_buffers=status_buffers,
            outputs=outputs,
            runner=runner,
            input_list=input_list,
            status_slab_slice=status_slab_slice,
            status_slab_owner=status_slab_owner,
            direct_live_ssm=use_direct,
            direct_prev_bank=direct_prev_bank,
        )
        self._bindings[cache_key] = binding
        return binding

    def ensure_geometry(
        self,
        rows: int,
        stream: Any | None = None,
        *,
        live_conv_state: torch.Tensor | None = None,
        live_recurrent_state: torch.Tensor | None = None,
        state_indices: torch.Tensor | None = None,
        direct_prev_bank: _OutputBank | None = None,
    ) -> _LayerGeometryBinding:
        self._check_epoch_and_groups()
        if stream is None:
            stream = torch.npu.current_stream(self.device)
        stream_ptr = int(stream.npu_stream)
        bucket_key = (rows, stream_ptr)
        direct_prev_ptr = int(direct_prev_bank.non_status[15].data_ptr()) if direct_prev_bank is not None else 0
        if live_conv_state is not None or live_recurrent_state is not None or state_indices is not None:
            if live_conv_state is None or live_recurrent_state is None or state_indices is None:
                raise ValueError(
                    "live_conv_state, live_recurrent_state, and state_indices must all be provided together"
                )
            key: tuple[Any, ...] = (
                rows,
                stream_ptr,
                int(live_conv_state.data_ptr()),
                int(live_recurrent_state.data_ptr()),
                int(state_indices.data_ptr()),
                direct_prev_ptr,
            )
        else:
            key = (rows, stream_ptr, direct_prev_ptr) if direct_prev_ptr else bucket_key
        binding = self._bindings.get(key)
        if binding is not None:
            self._bindings.move_to_end(key)
            self.pool.touch_bucket(bucket_key)
            return binding
        return self._build_binding(
            rows,
            stream,
            live_conv_state=live_conv_state,
            live_recurrent_state=live_recurrent_state,
            state_indices=state_indices,
            direct_prev_bank=direct_prev_bank,
        )

    def reserve_state_pools(self, max_rows: int) -> None:
        """Pre-allocate one shared per-layer provisional state pair across sequential graph sizes."""
        if max_rows <= 0:
            return
        if self._prov_conv_pool is not None and self._prov_rec_pool is not None and self._prov_pool_rows >= max_rows:
            return
        if self._prov_conv_pool is not None:
            self._retired_prov_pools.append(self._prov_conv_pool)
        if self._prov_rec_pool is not None:
            self._retired_prov_pools.append(self._prov_rec_pool)
        self._prov_conv_pool = aligned_empty((max_rows, 3, self.heads_per_shard * 384), torch.bfloat16, self.device)
        self._prov_rec_pool = aligned_empty((max_rows, self.heads_per_shard, 128, 128), torch.float32, self.device)
        self._prov_pool_rows = max_rows

    def reserve_spec_rec_pool(self, max_rows: int, max_tokens_per_req: int) -> None:
        """Pre-allocate one shared multi-step recurrent snapshot pool across captured graph sizes."""
        if max_tokens_per_req <= 1 or max_rows <= 0:
            return
        cur_rows, cur_tokens = self._spec_rec_pool_shape
        if self._spec_rec_pool is not None and cur_rows >= max_rows and cur_tokens >= max_tokens_per_req:
            return
        if self._spec_rec_pool is not None:
            self._retired_spec_pools.append(self._spec_rec_pool)
        self._spec_rec_pool = aligned_empty(
            (max_tokens_per_req - 1, max_rows, self.heads_per_shard, 128, 128),
            torch.float32,
            self.device,
        )
        self._spec_rec_pool_shape = (max_rows, max_tokens_per_req)

    def ensure_spec_buffers(self, binding: _LayerGeometryBinding, tokens_per_req: int) -> _LayerSpecBuffers:
        """Allocate reusable provisional buffers for uniform MTP verification (T > 1) on a binding."""
        if tokens_per_req < 2:
            raise ValueError(f"spec buffers require tokens_per_req >= 2, got {tokens_per_req}")
        if binding.spec_buffers is None:
            binding.spec_buffers = {}
        existing = binding.spec_buffers.get(tokens_per_req)
        if existing is not None:
            return existing
        rows = binding.bucket.rows
        prov_conv_spec = aligned_empty(
            (rows, 2 + tokens_per_req, self.heads_per_shard * 384), torch.bfloat16, self.device
        )
        if (
            self._spec_rec_pool is not None
            and rows <= self._spec_rec_pool_shape[0]
            and tokens_per_req <= self._spec_rec_pool_shape[1]
        ):
            prov_rec_snaps = tuple(self._spec_rec_pool[t, :rows] for t in range(tokens_per_req - 1))
        else:
            prov_rec_snaps = tuple(
                aligned_empty((rows, self.heads_per_shard, 128, 128), torch.float32, self.device)
                for _ in range(tokens_per_req - 1)
            )
        status_snaps = tuple(
            tuple(torch.empty_like(buf) for buf in binding.status_buffers.values()) for _ in range(tokens_per_req)
        )
        binding.bank.get_spec_outputs(tokens_per_req)
        binding.bucket.get_conv_gather_indices(2 + tokens_per_req)
        spec_buf = _LayerSpecBuffers(
            tokens_per_req=tokens_per_req,
            prov_conv_spec=prov_conv_spec,
            prov_rec_snaps=prov_rec_snaps,
            status_snaps=status_snaps,
        )
        binding.spec_buffers[tokens_per_req] = spec_buf
        return spec_buf

    def _validate_and_bind_fallback(self, inputs: Mapping[str, Any], attrs: Mapping[str, Any]) -> None:
        if self._static_weights is None:
            self._static_weights = {
                name: inputs[name]
                for name in MC2_INPUT_NAMES
                if name
                not in (
                    "x",
                    "post_h_res",
                    "post_h_out",
                    "post_h_post",
                    "conv_state",
                    "recurrent_state",
                    "cu_seqlens",
                    "state_indices",
                )
            }
        if self._attrs is None:
            self._attrs = dict(attrs)
            self._int_attrs = [_integer_attribute(name, self._attrs[name]) for name in _INT_ATTRIBUTES]
            self._float_attrs = [float(self._attrs[name]) for name in _FLOAT_ATTRIBUTES]

    def _invoke_binding_runner(
        self,
        binding: _LayerGeometryBinding,
        *,
        sync: bool,
        allow_dynamic_stream_op: bool,
    ) -> tuple[torch.Tensor, ...]:
        if allow_dynamic_stream_op and callable(self._op):
            _, cur_ptr = _current_npu_stream_ptr(self.device)
            if cur_ptr is not None and cur_ptr != binding.bucket.stream_ptr:
                if not getattr(self, "_logged_dynamic_stream_fallback", False):
                    self._logged_dynamic_stream_fallback = True
                    logger.warning(
                        "MegaKernel layer %s capture/run stream mismatch (bound=%s, current=%s); "
                        "using dynamic op fallback",
                        self.layer_idx,
                        binding.bucket.stream_ptr,
                        cur_ptr,
                    )
                assert self._int_attrs is not None and self._float_attrs is not None
                result = self._op(
                    binding.input_list,
                    binding.outputs,
                    self._int_attrs,
                    self._float_attrs,
                    *self._resolve_comm_groups(),
                )
                if len(result) != len(binding.outputs):
                    raise RuntimeError("MC2 Torch operator returned an invalid output set")
                return tuple(binding.outputs)
        return binding.runner.run(sync=sync)

    def _run_bound_step(
        self,
        *,
        binding: _LayerGeometryBinding,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
        post: torch.Tensor | None,
        comb: torch.Tensor | None,
        conv_state: torch.Tensor,
        recurrent_state: torch.Tensor,
        conv_slots_i64: torch.Tensor,
        rec_slots_i64: torch.Tensor,
        is_first_layer: bool,
        tokens_per_req: int,
        conv_offsets_i64: torch.Tensor | None,
        sync: bool,
        do_capture: bool = False,
        readback: bool = False,
        allow_dynamic_stream_op: bool = False,
        reset_status: bool = True,
        skip_output_compact: bool = False,
        in_graph_ssm_commit: bool = False,
    ) -> tuple[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], _LayerSpecBuffers | None]:
        """Run one bound MC2 decode step (single-token or uniform MTP verify) on pre-allocated geometry buffers."""
        rows = binding.bucket.rows
        shared = binding.bucket.shared_inputs
        bank = binding.bank

        if tokens_per_req == 1:
            if binding.direct_prev_bank is None:
                if is_first_layer:
                    # Layer 0 has no prior deferred hc_post: synthesize identity inputs so fused
                    # hc_post_pre reduces to hc_pre(hc_expand(hidden_states)).
                    shared["x"].copy_(hidden_states.unsqueeze(1).expand(-1, 4, -1))
                    shared["post_h_out"].zero_()
                    shared["post_h_post"][:, :4].zero_()
                    shared["post_h_res"][:, :16].copy_(binding.bucket.eye_flat)
                else:
                    if residual is None or post is None or comb is None:
                        raise ValueError("non-first layer requires residual, post, and comb")
                    _stage_input(shared["x"], residual)
                    _stage_input(shared["post_h_out"], hidden_states)
                    _stage_input(shared["post_h_post"][:, :4], post.reshape(rows, 4))
                    _stage_input(shared["post_h_res"][:, :16], comb.reshape(rows, 16))
            in_graph_conv_view: torch.Tensor | None = None
            in_graph_scatter_op: Any = None
            if not binding.direct_live_ssm:
                if in_graph_ssm_commit:
                    if conv_offsets_i64 is not None:
                        raise ValueError("in_graph_ssm_commit does not support conv_offsets_i64")
                    in_graph_conv_view, gather_op, in_graph_scatter_op = _validate_in_graph_ssm_views(
                        conv_state,
                        recurrent_state,
                        binding.prov_conv,
                        binding.prov_rec,
                        conv_slots_i64,
                        rec_slots_i64,
                    )
                    gather_op(in_graph_conv_view, conv_slots_i64, binding.prov_conv)
                    gather_op(recurrent_state, rec_slots_i64, binding.prov_rec)
                else:
                    if conv_offsets_i64 is not None:
                        arange_rows_stride, arange_3 = binding.bucket.get_conv_gather_indices(int(conv_state.shape[1]))
                        _gather_spec_conv_slots(
                            binding.prov_conv,
                            conv_state,
                            conv_slots_i64,
                            conv_offsets_i64,
                            arange_rows_stride,
                            arange_3,
                        )
                    else:
                        _gather_compact_slots(binding.prov_conv, conv_state, conv_slots_i64, is_conv=True)
                    _gather_compact_slots(binding.prov_rec, recurrent_state, rec_slots_i64, is_conv=False)
            if reset_status:
                if binding.status_slab_slice is not None:
                    binding.status_slab_slice.fill_(-(2**31))
                else:
                    reset_status_outputs(binding.outputs)
            out = self._invoke_binding_runner(binding, sync=sync, allow_dynamic_stream_op=allow_dynamic_stream_op)
            if in_graph_ssm_commit and not binding.direct_live_ssm:
                assert in_graph_conv_view is not None and in_graph_scatter_op is not None
                in_graph_scatter_op(in_graph_conv_view, conv_slots_i64, binding.prov_conv)
                in_graph_scatter_op(recurrent_state, rec_slots_i64, binding.prov_rec)
            if readback:
                _ = out[37].detach().cpu()
            output = out[37]
            ffn_residual = out[15].view(rows, 4, 4096)
            if skip_output_compact:
                out_post = out[17][:, :4].unsqueeze(-1)
                out_comb = out[18][:, :16].unflatten(1, (4, 4))
            else:
                if rows > 1:
                    bank.compact_post.reshape(rows, 4).copy_(out[17][:, :4])
                    bank.compact_comb.reshape(rows, 16).copy_(out[18][:, :16])
                out_post = bank.compact_post
                out_comb = bank.compact_comb
            if do_capture:
                self.last_route_ids = out[22][:, :8].clone()
                self.last_route_weights = out[21][:, :8].clone()
            return (output, ffn_residual, out_post, out_comb), None

        if do_capture:
            raise ValueError("diagnostic route capture requires tokens_per_req == 1")
        spec_buf = self.ensure_spec_buffers(binding, tokens_per_req)
        spec_out = bank.get_spec_outputs(tokens_per_req)
        arange_rows_stride, arange_3 = binding.bucket.get_conv_gather_indices(int(conv_state.shape[1]))
        _gather_spec_conv_slots(
            binding.prov_conv, conv_state, conv_slots_i64, conv_offsets_i64, arange_rows_stride, arange_3
        )
        _gather_compact_slots(binding.prov_rec, recurrent_state, rec_slots_i64, is_conv=False)

        hidden_3d = hidden_states.view(rows, tokens_per_req, 4096)
        res_4d = post_4d = comb_4d = None
        if not is_first_layer:
            if residual is None or post is None or comb is None:
                raise ValueError("non-first layer requires residual, post, and comb")
            res_4d = residual.view(rows, tokens_per_req, 4, 4096)
            post_4d = post.view(rows, tokens_per_req, 4, 1)
            comb_4d = comb.view(rows, tokens_per_req, 4, 4)

        for t in range(tokens_per_req):
            if is_first_layer:
                shared["x"].copy_(hidden_3d[:, t].unsqueeze(1).expand(-1, 4, -1))
                shared["post_h_out"].zero_()
                shared["post_h_post"][:, :4].zero_()
                shared["post_h_res"][:, :16].copy_(binding.bucket.eye_flat)
            else:
                assert res_4d is not None and post_4d is not None and comb_4d is not None
                shared["x"].copy_(res_4d[:, t])
                shared["post_h_out"].copy_(hidden_3d[:, t])
                shared["post_h_post"][:, :4].copy_(post_4d[:, t].squeeze(-1))
                shared["post_h_res"][:, :16].unflatten(1, (4, 4)).copy_(comb_4d[:, t])
            if binding.status_slab_slice is not None:
                binding.status_slab_slice.fill_(-(2**31))
            else:
                reset_status_outputs(binding.outputs)
            out = self._invoke_binding_runner(binding, sync=sync, allow_dynamic_stream_op=allow_dynamic_stream_op)
            if readback:
                _ = out[37].detach().cpu()
            for dst_status, src_status in zip(spec_buf.status_snaps[t], binding.status_buffers.values()):
                dst_status.copy_(src_status)
            spec_out.hidden[:, t].copy_(out[37])
            spec_out.residual[:, t].copy_(out[15].view(rows, 4, 4096))
            spec_out.post[:, t, :, 0].copy_(out[17][:, :4])
            spec_out.comb[:, t].copy_(out[18][:, :16].unflatten(1, (4, 4)))
            if t == 0:
                spec_buf.prov_conv_spec[:, :3, :].copy_(binding.prov_conv)
            else:
                spec_buf.prov_conv_spec[:, 2 + t, :].copy_(binding.prov_conv[:, 2, :])
            if t < tokens_per_req - 1:
                spec_buf.prov_rec_snaps[t].copy_(binding.prov_rec)

        total_tokens = rows * tokens_per_req
        return (
            spec_out.hidden.view(total_tokens, 4096),
            spec_out.residual.view(total_tokens, 4, 4096),
            spec_out.post.view(total_tokens, 4, 1),
            spec_out.comb.view(total_tokens, 4, 4),
        ), spec_buf

    def forward_layer_graph(
        self,
        *,
        binding: _LayerGeometryBinding,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
        post: torch.Tensor | None,
        comb: torch.Tensor | None,
        conv_state: torch.Tensor,
        recurrent_state: torch.Tensor,
        conv_slots_i64: torch.Tensor,
        rec_slots_i64: torch.Tensor,
        is_first_layer: bool,
        tokens_per_req: int = 1,
        conv_offsets_i64: torch.Tensor | None = None,
        reset_status: bool = True,
        skip_output_compact: bool = False,
        in_graph_ssm_commit: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Pure-device layer execution for FULL ACLGraph capture (no locks, sync, or host reads)."""
        outputs, _ = self._run_bound_step(
            binding=binding,
            hidden_states=hidden_states,
            residual=residual,
            post=post,
            comb=comb,
            conv_state=conv_state,
            recurrent_state=recurrent_state,
            conv_slots_i64=conv_slots_i64,
            rec_slots_i64=rec_slots_i64,
            is_first_layer=is_first_layer,
            tokens_per_req=tokens_per_req,
            conv_offsets_i64=conv_offsets_i64,
            sync=False,
            do_capture=False,
            readback=False,
            allow_dynamic_stream_op=True,
            reset_status=reset_status,
            skip_output_compact=skip_output_compact,
            in_graph_ssm_commit=in_graph_ssm_commit,
        )
        return outputs

    def forward_layer(
        self,
        *,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
        post: torch.Tensor | None,
        comb: torch.Tensor | None,
        conv_state: torch.Tensor,
        recurrent_state: torch.Tensor,
        conv_slots_i64: torch.Tensor,
        rec_slots_i64: torch.Tensor,
        is_first_layer: bool,
        conv_writeback: torch.Tensor | None = None,
        capture_routes: bool | None = None,
        defer_commit: bool | None = None,
        clone_outputs: bool = False,
        commit_without_sync: bool = False,
        active_rows: int | None = None,
        tokens_per_req: int = 1,
        conv_offsets_i64: torch.Tensor | None = None,
        spec_rec_slots_i64: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if not self._lock.acquire(blocking=False):
            raise RuntimeError("concurrent MC2 session use is unsupported; abort the distributed job")
        try:
            self.last_route_ids = None
            self.last_route_weights = None
            do_capture = self.capture_routes if capture_routes is None else bool(capture_routes)
            defer = self.config.defer_state_commit if defer_commit is None else bool(defer_commit)
            if tokens_per_req < 1 or int(hidden_states.shape[0]) % tokens_per_req != 0:
                raise ValueError(
                    f"hidden_states rows ({hidden_states.shape[0]}) invalid for tokens_per_req={tokens_per_req}"
                )
            rows = int(hidden_states.shape[0]) // tokens_per_req
            if tokens_per_req > 1 and spec_rec_slots_i64 is None:
                raise ValueError("spec_rec_slots_i64 is required when tokens_per_req > 1")
            stream = torch.npu.current_stream(self.device)
            binding = self.ensure_geometry(rows, stream)
            binding.bucket.set_active_rows(rows if active_rows is None else active_rows)
            (output, ffn_residual, out_post, out_comb), spec_buf = self._run_bound_step(
                binding=binding,
                hidden_states=hidden_states,
                residual=residual,
                post=post,
                comb=comb,
                conv_state=conv_state,
                recurrent_state=recurrent_state,
                conv_slots_i64=conv_slots_i64,
                rec_slots_i64=rec_slots_i64,
                is_first_layer=is_first_layer,
                tokens_per_req=tokens_per_req,
                conv_offsets_i64=conv_offsets_i64,
                sync=self.config.sync_per_layer,
                do_capture=do_capture,
                readback=self.config.consumer_readback,
            )
            if spec_buf is not None:
                entry = _PendingCommit(
                    session=self,
                    prov_conv=spec_buf.prov_conv_spec,
                    prov_rec=binding.prov_rec,
                    dst_conv=conv_state,
                    dst_rec=recurrent_state,
                    conv_slots=conv_slots_i64,
                    rec_slots=rec_slots_i64,
                    conv_writeback=conv_writeback,
                    status_buffers=spec_buf.all_status_buffers,
                    active_rows=active_rows,
                    spec_rec_snapshots=(*spec_buf.prov_rec_snaps, binding.prov_rec),
                    spec_rec_slots=spec_rec_slots_i64,
                )
            else:
                entry = _PendingCommit(
                    session=self,
                    prov_conv=binding.prov_conv,
                    prov_rec=binding.prov_rec,
                    dst_conv=conv_state,
                    dst_rec=recurrent_state,
                    conv_slots=conv_slots_i64,
                    rec_slots=rec_slots_i64,
                    conv_writeback=conv_writeback,
                    status_buffers=tuple(binding.status_buffers.values()),
                    active_rows=active_rows,
                    status_slab_slice=binding.status_slab_slice,
                    status_slab_owner=binding.status_slab_owner,
                )
            if commit_without_sync:
                # Benchmark-only path: enqueue live state scatter on-stream (matching production
                # per-layer device work) and record entry so the harness verifies status across
                # all ranks right after stream synchronization outside the timed window.
                self.pool._commit_entries([entry])
                self.pool.record_pending(entry)
            elif defer:
                self.pool.record_pending(entry)
            else:
                # Diagnostic / isolated mode: verify single layer status & commit immediately.
                single_tx_pending = self.pool._pending
                self.pool._pending = [entry]
                try:
                    self.pool.finalize_step(self.control_device, self.config.control_group)
                finally:
                    self.pool._pending = single_tx_pending
            if clone_outputs:
                return (
                    aligned_copy(output),
                    aligned_copy(ffn_residual),
                    out_post.clone(),
                    out_comb.clone(),
                )
            return output, ffn_residual, out_post, out_comb
        except BaseException:
            self._failed = True
            self.pool.abort_step(mark_failed=True)
            raise
        finally:
            self._lock.release()

    def forward(
        self,
        inputs: Mapping[str, Any],
        attrs: Mapping[str, Any],
        identity: StepIdentity | Any,
        *,
        validated_step: bool = False,
        capture_routes: bool | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Backward-compatible single-call entrypoint accepting a full 45-tensor dict."""
        if validated_step is not True:
            raise ValueError("MC2 requires per-step scheduler and input attestation")
        if hasattr(identity, "validate"):
            identity.validate()
        if not self._lock.acquire(blocking=False):
            raise RuntimeError("concurrent MC2 session use is unsupported; abort the distributed job")
        self.last_route_ids = None
        self.last_route_weights = None
        do_capture = self.capture_routes if capture_routes is None else bool(capture_routes)
        try:
            self._check_epoch_and_groups()
            self._validate_and_bind_fallback(inputs, attrs)
            x = inputs["x"]
            rows = int(x.shape[0])
            slots = inputs["state_indices"].to(dtype=torch.int64)
            conv_slots = slots[:, 0]
            rec_slots = slots[:, 1]
            conv = inputs["conv_state"]
            rec = inputs["recurrent_state"]
            if not non_overlapping_positive_strides(rec):
                raise ValueError("recurrent state view may overlap")
            stream = torch.npu.current_stream(self.device)
            binding = self.ensure_geometry(rows, stream)
            binding.bucket.set_active_rows(rows)
            shared = binding.bucket.shared_inputs
            shared["x"].copy_(x)
            shared["post_h_out"].copy_(inputs["post_h_out"])
            shared["post_h_post"].copy_(inputs["post_h_post"])
            shared["post_h_res"].copy_(inputs["post_h_res"])
            _gather_compact_slots(binding.prov_conv, conv, conv_slots, is_conv=True)
            _gather_compact_slots(binding.prov_rec, rec, rec_slots, is_conv=False)
            if binding.status_slab_slice is not None:
                binding.status_slab_slice.fill_(-(2**31))
            else:
                reset_status_outputs(binding.outputs)
            out = binding.runner.run(sync=True)
            entry = _PendingCommit(
                session=self,
                prov_conv=binding.prov_conv,
                prov_rec=binding.prov_rec,
                dst_conv=conv,
                dst_rec=rec,
                conv_slots=conv_slots,
                rec_slots=rec_slots,
                conv_writeback=None,
                status_buffers=tuple(binding.status_buffers.values()),
                status_slab_slice=binding.status_slab_slice,
                status_slab_owner=binding.status_slab_owner,
            )
            prev_pending = self.pool._pending
            self.pool._pending = [entry]
            try:
                self.pool.finalize_step(self.control_device, self.config.control_group)
            finally:
                self.pool._pending = prev_pending
            output = aligned_copy(out[37])
            ffn_residual = aligned_copy(out[15].view(rows, 4, 4096))
            post_view = out[17][:, :4].reshape(rows, 4, 1).clone(memory_format=torch.contiguous_format)
            comb_view = out[18][:, :16].reshape(rows, 4, 4).clone(memory_format=torch.contiguous_format)
            if do_capture:
                self.last_route_ids = aligned_copy(out[22][:, :8])
                self.last_route_weights = aligned_copy(out[21][:, :8])
            return output, ffn_residual, post_view, comb_view
        except BaseException:
            self._failed = True
            raise
        finally:
            self._lock.release()

    def close(self) -> None:
        if not self._lock.acquire(blocking=False):
            raise RuntimeError("cannot close an MC2 session while a launch is active")
        try:
            self.last_route_ids = None
            self.last_route_weights = None
            if self._closed:
                return
            self._closed = True
            close_error = None
            for binding in self._bindings.values():
                try:
                    binding.close()
                except Exception as exc:
                    if close_error is None:
                        close_error = exc
            self._bindings.clear()
            self._prov_conv_pool = None
            self._prov_rec_pool = None
            self._prov_pool_rows = 0
            self._retired_prov_pools.clear()
            self._spec_rec_pool = None
            self._spec_rec_pool_shape = (0, 0)
            self._retired_spec_pools.clear()
            scratch = self.pool.get_agree_scratch() if self.control_device == self.pool.control_device else None
            agree_or_abort(
                close_error,
                self.control_device,
                self.config.control_group,
                "MC2 session teardown",
                scratch=scratch,
            )
            if close_error is not None:
                raise close_error
            if hasattr(self.pool, "_on_session_closed"):
                self.pool._on_session_closed(self)
        finally:
            self._lock.release()


def load_torch_mc2_extension(*, load_module: bool = True):
    """Load the custom ACLNN-backed Torch NPU extension once per worker."""
    global _MC2_EXTENSION_SUPPORTS_STRIDED_LIVE_SSM
    module = None
    for mod_name in (
        "cann_ops_transformer_custom.ops.megakernel.megakernel_mhc_kda_moe.megakernel_mhc_kda_moe",
        "cann_ops_transformer_custom.ops.attention.megakernel_mhc_kda_moe.megakernel_mhc_kda_moe",
    ):
        try:
            module = importlib.import_module(mod_name)
            break
        except ImportError:
            continue
    if module is not None:
        if load_module:
            module._builder.load()
        op = torch.ops.cann_ops_transformer.megakernel_mhc_kda_moe_out
        prepare_fn = getattr(module, "prepare_megakernel_mhc_kda_moe", None)
    else:
        module = importlib.import_module("cann_ops_transformer_custom.ops.attention.mega_kernel_mc2.mega_kernel_mc2")
        if load_module:
            module._builder.load()
        op = torch.ops.cann_ops_transformer.mega_kernel_mc2_out
        prepare_fn = getattr(module, "prepare_mega_kernel_mc2", None)
    if load_module and module is not None:
        strided_fn = getattr(module, "supports_strided_live_ssm", None)
        _MC2_EXTENSION_SUPPORTS_STRIDED_LIVE_SSM = bool(callable(strided_fn) and strided_fn())
    if load_module and prepare_fn is not None:
        supports_fn = getattr(module, "supports_repeatable_executor", None)
        if callable(supports_fn) and not supports_fn():
            prepare_fn = None
    return op, prepare_fn


def create_torch_session(
    config: Mc2SessionConfig,
    model_epoch: Callable[[], str],
    *,
    layer_idx: int = 0,
    layer_ordinal: int = 0,
    static_weights: Mapping[str, Any] | None = None,
    attrs: Mapping[str, Any] | None = None,
    buffer_pool: SharedStepBufferPool | None = None,
    op: Any = None,
    prepare_fn: Any = None,
) -> MegaKernelTorchSession:
    """Create a production Torch session, loading the extension if not pre-supplied."""
    if op is None:
        op, prepare_fn = load_torch_mc2_extension()
    return MegaKernelTorchSession(
        config,
        model_epoch,
        op=op,
        prepare_fn=prepare_fn,
        layer_idx=layer_idx,
        layer_ordinal=layer_ordinal,
        static_weights=static_weights,
        attrs=attrs,
        buffer_pool=buffer_pool,
    )


def _probe_mla_op_supports_tp_world_size(op: Any) -> tuple[bool, bool]:
    """Probe the registered PyTorch Meta kernel (zero NPU cost) to prove 16-int attr ABI support."""
    if not callable(op):
        return False, False
    num_outputs = len(mla_output_specs(1, enable_mhc=True))
    meta_in = [torch.empty((1,), dtype=torch.bfloat16, device="meta") for _ in range(len(MLA_INPUT_NAMES))]
    meta_out = [torch.empty((1,), dtype=torch.bfloat16, device="meta") for _ in range(num_outputs)]
    floats = [0.0] * len(MLA_FLOAT_ATTR_NAMES)
    try:
        out16 = op(meta_in, meta_out, [0] * len(MLA_INT_ATTR_NAMES), floats, "", "", "", "", 0)
    except (NotImplementedError, TypeError, AttributeError):
        return False, False
    except (RuntimeError, ValueError):
        # Legacy 15-int attr Meta schema raises e.g. "expected 15 integer attributes".
        return False, True
    if not isinstance(out16, (list, tuple)) or len(out16) != num_outputs:
        return False, False
    if not all(isinstance(t, torch.Tensor) and t.device.type == "meta" for t in out16):
        return False, False
    # Confirm the Meta schema genuinely validates int_attrs length (rejects 17 attrs, not a blind passthrough).
    try:
        op(meta_in, meta_out, [0] * (len(MLA_INT_ATTR_NAMES) + 1), floats, "", "", "", "", 0)
    except (RuntimeError, ValueError):
        return True, True
    return False, False


def load_torch_mla_extension(*, load_module: bool = True):
    """Load the custom MegakernelMhcMlaMoe Torch NPU extension once per worker."""
    global _MLA_EXTENSION_SUPPORTS_TP_WORLD_SIZE, _MLA_EXTENSION_CAPABILITY_DECLARED
    try:
        module = importlib.import_module(
            "cann_ops_transformer_custom.ops.megakernel.megakernel_mhc_mla_moe.megakernel_mhc_mla_moe"
        )
    except ImportError:
        module = importlib.import_module(
            "cann_ops_transformer_custom.ops.attention.megakernel_mhc_mla_moe.megakernel_mhc_mla_moe"
        )
    cpp_mod = module._builder.load() if load_module else None
    op = torch.ops.cann_ops_transformer.megakernel_mhc_mla_moe_out
    prepare_fn = getattr(module, "prepare_megakernel_mhc_mla_moe", None)
    supports_tp_fn = getattr(module, "supports_tp_world_size", None)
    if not callable(supports_tp_fn) and cpp_mod is not None:
        supports_tp_fn = getattr(cpp_mod, "supports_tp_world_size", None)
    max_int_attrs = getattr(module, "max_int_attrs", None)
    if type(max_int_attrs) is not int and cpp_mod is not None:
        max_int_attrs = getattr(cpp_mod, "max_int_attrs", None)
    if callable(supports_tp_fn):
        _MLA_EXTENSION_SUPPORTS_TP_WORLD_SIZE = bool(supports_tp_fn())
        _MLA_EXTENSION_CAPABILITY_DECLARED = True
    elif type(max_int_attrs) is int:
        _MLA_EXTENSION_SUPPORTS_TP_WORLD_SIZE = max_int_attrs >= len(MLA_INT_ATTR_NAMES)
        _MLA_EXTENSION_CAPABILITY_DECLARED = True
    else:
        probe_op = getattr(module, "megakernel_mhc_mla_moe_out", op)
        _MLA_EXTENSION_SUPPORTS_TP_WORLD_SIZE, _MLA_EXTENSION_CAPABILITY_DECLARED = (
            _probe_mla_op_supports_tp_world_size(probe_op)
        )
    if load_module and prepare_fn is not None:
        supports_fn = getattr(module, "supports_repeatable_executor", None)
        if callable(supports_fn) and not supports_fn():
            prepare_fn = None
    return op, prepare_fn


def mla_extension_supports_tp_world_size() -> bool:
    """Return True if the loaded MLA Torch extension supports the 16-int attr ABI (tp_world_size)."""
    return bool(_MLA_EXTENSION_SUPPORTS_TP_WORLD_SIZE)


def mla_extension_capability_declared() -> bool:
    """Return True if the loaded MLA Torch extension explicitly declared its int_attrs capability."""
    return bool(_MLA_EXTENSION_CAPABILITY_DECLARED)


@dataclass(frozen=True)
class MlaSessionConfig:
    """Configuration for one MegakernelMhcMlaMoe layer session (backbone MLA or MTP mtp_block)."""

    tp_group_name: str
    ep_group_name: str
    tp_algorithm: str
    ep_algorithm: str
    ep_rank: int
    ep_world: int
    compute_device: Any
    mla_mode: int = 1
    enable_mhc: bool = True
    reduce_attn_tp: bool = True
    num_local_heads: int = 8
    q_lora_rank: int = 1536
    kv_lora_rank: int = 512
    qk_nope_head_dim: int = 256
    v_head_dim: int = 256
    index_n_heads: int = 32
    index_head_dim: int = 128
    index_kpool: int = 4
    index_topk: int = 2048
    hc_mult: int = 4
    sinkhorn_iters: int = 20
    rms_norm_eps: float = 1e-6
    hc_eps: float = 1e-6
    mhc_post_mult: float = 2.0
    swiglu_limit: float = 10.0
    routed_scaling_factor: float = 2.5
    softmax_scale: float = 0.0625
    kda_heads_for_bank: int = 8
    protocol: str = MLA_PROTOCOL
    tp_world: int = 0


@dataclass
class MlaMetadataGroupBuffers:
    """Shared static FULL-graph MLA metadata buffers for all MLA layers in one KV-cache group.

    Layers execute sequentially inside a captured ACLGraph and read these tensors read-only,
    so sharing one buffer set per metadata group reduces per-step staging from N_mla x 16 ops
    down to 1 x ~8 ops while preserving padding safety and incremental reset state.
    """

    rows: int
    row_valid_buf: torch.Tensor
    block_table_buf: torch.Tensor
    slot_mapping_buf: torch.Tensor
    seq_lens_buf: torch.Tensor
    positions_buf: torch.Tensor
    idx_block_table_buf: torch.Tensor
    idx_slot_mapping_buf: torch.Tensor
    idx_tail_slot_mapping_buf: torch.Tensor
    idx_tail_block_table_buf: torch.Tensor
    last_active_rows: int = 0
    last_ring_cap: int = -1
    last_ring_cap_rows: int = 0
    last_kv_bt_cols: int = 0
    last_idx_bt_cols: int = 0
    last_tail_bt_cols: int = 0

    @classmethod
    def allocate(
        cls,
        rows: int,
        *,
        max_kv_blocks: int,
        max_idx_blocks: int,
        tail_bt_cols: int,
        device: Any,
    ) -> MlaMetadataGroupBuffers:
        eff_rows = int(rows)
        eff_kv = max(1, int(max_kv_blocks))
        eff_idx = max(1, int(max_idx_blocks))
        eff_tail = max(1, int(tail_bt_cols))
        with torch.inference_mode(False):
            return cls(
                rows=eff_rows,
                row_valid_buf=aligned_empty((eff_rows,), torch.int32, device).zero_(),
                block_table_buf=aligned_empty((eff_rows, eff_kv), torch.int32, device).fill_(-1),
                slot_mapping_buf=aligned_empty((eff_rows,), torch.int64, device).fill_(-1),
                seq_lens_buf=aligned_empty((eff_rows,), torch.int32, device).zero_(),
                positions_buf=aligned_empty((eff_rows,), torch.int32, device).zero_(),
                idx_block_table_buf=aligned_empty((eff_rows, eff_idx), torch.int32, device).fill_(-1),
                idx_slot_mapping_buf=aligned_empty((eff_rows,), torch.int64, device).fill_(-1),
                idx_tail_slot_mapping_buf=aligned_empty((eff_rows,), torch.int64, device).fill_(-1),
                idx_tail_block_table_buf=aligned_empty((eff_rows, eff_tail), torch.int32, device).fill_(-1),
                last_active_rows=0,
                last_ring_cap=-1,
                last_ring_cap_rows=0,
                last_kv_bt_cols=0,
                last_idx_bt_cols=0,
                last_tail_bt_cols=0,
            )

    def set_inactive_rows(self) -> None:
        self.row_valid_buf.zero_()
        self.slot_mapping_buf.fill_(-1)
        self.idx_slot_mapping_buf.fill_(-1)
        self.idx_tail_slot_mapping_buf.fill_(-1)
        self.seq_lens_buf.zero_()
        self.positions_buf.zero_()
        if self.last_active_rows < 0:
            self.block_table_buf.fill_(-1)
            self.idx_block_table_buf.fill_(-1)
            self.idx_tail_block_table_buf.fill_(-1)
        elif self.last_active_rows > 0:
            if self.last_kv_bt_cols > 0:
                self.block_table_buf[: self.last_active_rows, : self.last_kv_bt_cols].fill_(-1)
            if self.last_idx_bt_cols > 0:
                self.idx_block_table_buf[: self.last_active_rows, : self.last_idx_bt_cols].fill_(-1)
            if self.last_tail_bt_cols > 0:
                self.idx_tail_block_table_buf[: self.last_active_rows, : self.last_tail_bt_cols].fill_(-1)
        self.last_active_rows = 0
        self.last_ring_cap = -1
        self.last_ring_cap_rows = 0
        self.last_kv_bt_cols = 0
        self.last_idx_bt_cols = 0
        self.last_tail_bt_cols = 0


@dataclass
class MlaGeometryBinding:
    """Pinned static NPU tensors and repeatable ACLNN executor for one (rows, stream) geometry."""

    rows: int
    stream_ptr: int
    bucket: _GeometryBucket
    bank: _OutputBank | None
    direct_prev_bank: _OutputBank | None
    x_buf: torch.Tensor
    residual_buf: torch.Tensor
    post_h_res_buf: torch.Tensor | None
    post_h_post_buf: torch.Tensor | None
    row_valid_buf: torch.Tensor
    block_table_buf: torch.Tensor | None
    slot_mapping_buf: torch.Tensor | None
    seq_lens_buf: torch.Tensor | None
    positions_buf: torch.Tensor | None
    idx_block_table_buf: torch.Tensor | None
    idx_slot_mapping_buf: torch.Tensor | None
    idx_tail_slot_mapping_buf: torch.Tensor | None
    idx_tail_block_table_buf: torch.Tensor | None
    outputs: list[torch.Tensor]
    status_slab_slice: torch.Tensor | None
    status_slab_owner: torch.Tensor | None
    prepared_handle: Any
    kv_cache_ptr: int = 0
    idx_k_cache_ptr: int = 0
    idx_tail_cache_ptr: int = 0
    tail_ring_cap: int = 4
    tail_page_rows: int = 4
    shared_meta_bufs: MlaMetadataGroupBuffers | None = None
    last_active_rows: int = 0
    last_kv_bt_cols: int = 0
    last_idx_bt_cols: int = 0
    last_tail_bt_cols: int = 0


class MegaKernelMlaTorchSession:
    """Manages MegakernelMhcMlaMoe execution sharing SharedStepBufferPool with KDA layers.

    Supports both:
      - Backbone 11 MLA+MoE+mHC layers (enable_mhc=True, ping-pong _OutputBank direct_link
        with adjacent KDA layers and shared_workspace, with a separate compact _mla_status_slab).
      - MTP mtp_block (enable_mhc=False, returns unsummed (y, ffn_residual) to shared_head).
    """

    def __init__(
        self,
        config: MlaSessionConfig,
        *,
        layer_idx: int,
        layer_ordinal: int,
        static_weights: Mapping[str, Any],
        buffer_pool: SharedStepBufferPool,
        op: Any,
        prepare_fn: Any,
    ) -> None:
        self.config = config
        if int(config.mla_mode) != 1:
            raise ValueError(f"MegaKernelMlaTorchSession requires mla_mode=1 (FULL_MLA), got {config.mla_mode!r}")
        if type(config.tp_world) is not int or config.tp_world < 0:
            raise ValueError(f"invalid MLA tp_world={config.tp_world!r}")
        if config.tp_world > 0 and (config.tp_world > config.ep_world or config.ep_world % config.tp_world != 0):
            raise ValueError(f"MLA tp_world={config.tp_world} must evenly divide ep_world={config.ep_world}")
        self.layer_idx = int(layer_idx)
        self.layer_ordinal = int(layer_ordinal)
        self.heads_per_shard = int(config.kda_heads_for_bank)
        self.static_weights = dict(static_weights)
        self.pool = buffer_pool
        self.op = op
        self.prepare_fn = prepare_fn
        self._bindings: dict[tuple[Any, ...], MlaGeometryBinding] = {}
        self._closed = False
        self._failed = False
        self._lock = threading.RLock()
        self.capture_routes: bool = False
        self.last_route_ids: torch.Tensor | None = None
        self.last_route_weights: torch.Tensor | None = None
        self.pool.register_session(self)

    def _evict_geometry(self, key: tuple[int, int]) -> None:
        with self._lock:
            for cand_key in [k for k in self._bindings if k[:2] == key]:
                binding = self._bindings.pop(cand_key, None)
                if (
                    binding is not None
                    and binding.prepared_handle is not None
                    and hasattr(binding.prepared_handle, "close")
                ):
                    binding.prepared_handle.close()

    def _int_attrs(self) -> list[int]:
        c = self.config
        eff_tp = int(c.tp_world) if c.tp_world > 0 else int(c.ep_world)
        values = {
            "mla_mode": int(c.mla_mode),
            "enable_mhc": 1 if c.enable_mhc else 0,
            "reduce_attn_tp": 1 if (c.reduce_attn_tp and eff_tp > 1) else 0,
            "hc_mult": int(c.hc_mult),
            "sinkhorn_iters": int(c.sinkhorn_iters),
            "num_local_heads": int(c.num_local_heads),
            "q_lora_rank": int(c.q_lora_rank),
            "kv_lora_rank": int(c.kv_lora_rank),
            "qk_nope_head_dim": int(c.qk_nope_head_dim),
            "v_head_dim": int(c.v_head_dim),
            "index_n_heads": int(c.index_n_heads),
            "index_head_dim": int(c.index_head_dim),
            "index_kpool": int(c.index_kpool),
            "index_topk": int(c.index_topk),
            "ep_world_size": int(c.ep_world),
            "tp_world_size": int(c.tp_world),
        }
        return [values[name] for name in MLA_INT_ATTR_NAMES]

    def _float_attrs(self) -> list[float]:
        c = self.config
        values = {
            "rms_norm_eps": float(c.rms_norm_eps),
            "hc_eps": float(c.hc_eps),
            "mhc_post_mult": float(c.mhc_post_mult),
            "swiglu_limit": float(c.swiglu_limit),
            "routed_scaling_factor": float(c.routed_scaling_factor),
            "softmax_scale": float(c.softmax_scale),
        }
        return [values[name] for name in MLA_FLOAT_ATTR_NAMES]

    def ensure_geometry(
        self,
        rows: int,
        stream: Any,
        *,
        kv_cache: torch.Tensor | None = None,
        idx_k_cache: torch.Tensor | None = None,
        idx_tail_cache: torch.Tensor | None = None,
        max_kv_blocks: int = 1024,
        max_idx_blocks: int = 1024,
        tail_bt_cols: int = 2,
        tail_ring_cap: int | None = None,
        tail_page_rows: int = 4,
        direct_prev_bank: _OutputBank | None = None,
        total_layers_hint: int = 12,
        shared_meta_bufs: MlaMetadataGroupBuffers | None = None,
    ) -> MlaGeometryBinding:
        if self._closed or self._failed:
            raise RuntimeError("MLA MC2 session is closed or failed")
        c = self.config
        min_ring_cap = max(4, int(c.index_kpool))
        stream_ptr = int(stream.npu_stream) if hasattr(stream, "npu_stream") else 0
        # If real vLLM tail_cache has page-padded stride(0) > shape[1] * 256, verify physical
        # storage span first, then expose a zero-copy contiguous [num_blocks, page_rows, 256] view.
        bound_tail_cache = idx_tail_cache
        eff_page_rows = int(tail_page_rows)
        if tail_ring_cap is not None and (isinstance(tail_ring_cap, bool) or not isinstance(tail_ring_cap, int)):
            raise ValueError(f"MLA tail_ring_cap must be an integer, got {tail_ring_cap!r}")
        if bound_tail_cache is not None:
            tail_d = 2 * int(c.index_head_dim)
            if (
                bound_tail_cache.dtype != torch.float32
                or bound_tail_cache.ndim != 3
                or int(bound_tail_cache.shape[2]) != tail_d
                or int(bound_tail_cache.stride(2)) != 1
                or int(bound_tail_cache.stride(1)) != tail_d
            ):
                raise ValueError(
                    f"MLA idx_tail_cache must be 3D FP32 [blocks, cap>={min_ring_cap}, {tail_d}], got "
                    f"{bound_tail_cache.dtype} shape={tuple(bound_tail_cache.shape)} "
                    f"stride={tuple(bound_tail_cache.stride())}"
                )
            live_ring_cap = int(bound_tail_cache.shape[1])
            if live_ring_cap < min_ring_cap:
                raise ValueError(f"MLA idx_tail_cache ring capacity ({live_ring_cap}) must be >= {min_ring_cap}")
            if tail_ring_cap is not None and int(tail_ring_cap) != live_ring_cap:
                raise ValueError(
                    f"MLA tail_ring_cap ({tail_ring_cap}) disagrees with live idx_tail_cache shape[1] ({live_ring_cap})"
                )
            eff_ring_cap = live_ring_cap
            s0 = int(bound_tail_cache.stride(0))
            if s0 % tail_d != 0 or s0 < live_ring_cap * tail_d:
                raise ValueError(
                    f"MLA idx_tail_cache stride(0)={s0} must be {tail_d}-aligned and >= {live_ring_cap * tail_d}"
                )
            num_tail_blocks = int(bound_tail_cache.shape[0])
            if num_tail_blocks > 0 and bound_tail_cache.device.type != "meta":
                required_bytes = (int(bound_tail_cache.storage_offset()) + num_tail_blocks * s0) * int(
                    bound_tail_cache.element_size()
                )
                storage_bytes = int(bound_tail_cache.untyped_storage().nbytes())
                if required_bytes > storage_bytes:
                    raise ValueError(
                        f"MLA idx_tail_cache strided page span ({required_bytes} B) exceeds "
                        f"physical storage ({storage_bytes} B)"
                    )
            if s0 > live_ring_cap * tail_d:
                eff_page_rows = s0 // tail_d
                bound_tail_cache = bound_tail_cache.as_strided(
                    (num_tail_blocks, eff_page_rows, tail_d),
                    (s0, tail_d, 1),
                )
            else:
                eff_page_rows = live_ring_cap
        else:
            eff_ring_cap = min_ring_cap if tail_ring_cap is None else int(tail_ring_cap)
            if eff_ring_cap < min_ring_cap or eff_ring_cap > 0x7FFFFFFF:
                raise ValueError(
                    f"MLA tail_ring_cap={eff_ring_cap} out of supported int32 range [{min_ring_cap}, 2^31-1]"
                )
        eff_kv_blocks = max(1, int(max_kv_blocks))
        eff_idx_blocks = max(1, int(max_idx_blocks))
        eff_tail_cols = int(tail_bt_cols) if int(tail_bt_cols) in (1, 2) else max(4, c.index_kpool)
        if shared_meta_bufs is not None:
            if (
                shared_meta_bufs.rows != int(rows)
                or int(shared_meta_bufs.block_table_buf.shape[1]) < eff_kv_blocks
                or int(shared_meta_bufs.idx_block_table_buf.shape[1]) < eff_idx_blocks
                or int(shared_meta_bufs.idx_tail_block_table_buf.shape[1]) != eff_tail_cols
            ):
                raise ValueError("shared_meta_bufs geometry disagrees with MLA ensure_geometry request")
        kv_ptr = int(kv_cache.data_ptr()) if kv_cache is not None else 0
        ik_ptr = int(idx_k_cache.data_ptr()) if idx_k_cache is not None else 0
        it_ptr = int(bound_tail_cache.data_ptr()) if bound_tail_cache is not None else 0

        def _layout_sig(t: torch.Tensor | None) -> tuple[Any, ...] | None:
            if t is None:
                return None
            return (
                int(t.data_ptr()),
                tuple(int(s) for s in t.shape),
                tuple(int(s) for s in t.stride()),
                str(t.dtype),
                str(t.device),
            )

        prev_id = id(direct_prev_bank) if direct_prev_bank is not None else 0
        shared_meta_id = id(shared_meta_bufs) if shared_meta_bufs is not None else 0
        key = (
            int(rows),
            stream_ptr,
            _layout_sig(kv_cache),
            _layout_sig(idx_k_cache),
            _layout_sig(bound_tail_cache),
            eff_ring_cap,
            eff_page_rows,
            prev_id,
            eff_kv_blocks,
            eff_idx_blocks,
            eff_tail_cols,
            shared_meta_id,
        )
        with self._lock:
            existing = self._bindings.get(key)
            if existing is not None:
                self.pool.touch_bucket((int(rows), stream_ptr))
                return existing

            dev = self.pool.device
            bucket = self.pool.get_or_create_bucket(int(rows), stream_ptr)

            # Share ping-pong _OutputBank with adjacent KDA layers when enable_mhc=True so
            # KDA -> MLA -> KDA exchanges y ([rows, 4096]) and ffn_residual ([rows, 4, 4096]) zero-copy!
            bank: _OutputBank | None = None
            if c.enable_mhc:
                bank = bucket.get_bank(self.heads_per_shard, self.layer_ordinal)

            # Allocate exact 8-int32 status_out from compact MLA status slab (0 uninitialized tail gaps!).
            status_slice, status_owner = bucket.alloc_mla_status_slot(total_mla_layers_hint=total_layers_hint)
            status_out = status_slice
            status_out.zero_()

            specs = mla_output_specs(int(rows), enable_mhc=c.enable_mhc)
            if bank is not None:
                y_out = bank.non_status[37].view(int(rows), 4096)
                res_out = bank.non_status[15].view(int(rows), 4, 4096)
                post_out = bank.compact_post
                comb_out = bank.compact_comb
            else:
                y_out = aligned_empty(specs[0][0], specs[0][1], dev)
                res_out = aligned_empty(specs[1][0], specs[1][1], dev)
                post_out = aligned_empty(specs[2][0], specs[2][1], dev)
                comb_out = aligned_empty(specs[3][0], specs[3][1], dev)
            route_ids_out = aligned_empty(specs[4][0], specs[4][1], dev)
            route_w_out = aligned_empty(specs[5][0], specs[5][1], dev)
            outputs = [y_out, res_out, post_out, comb_out, route_ids_out, route_w_out, status_out]

            # Static input buffers (zero-copy from direct_prev_bank for KDA -> MLA!)
            if direct_prev_bank is not None and c.enable_mhc:
                x_buf = direct_prev_bank.non_status[37].view(int(rows), 4096)
                residual_buf = direct_prev_bank.non_status[15].view(int(rows), 4, 4096)
            else:
                x_buf = aligned_empty((int(rows), 4096), torch.bfloat16, dev)
                residual_buf = aligned_empty(
                    (int(rows), 4, 4096) if c.enable_mhc else (int(rows), 4096), torch.bfloat16, dev
                )
            if direct_prev_bank is not None and c.enable_mhc and rows == 1:
                post_h_post_buf = direct_prev_bank.compact_post
                post_h_res_buf = direct_prev_bank.compact_comb
            else:
                post_h_res_buf = aligned_empty((int(rows), 4, 4), torch.float32, dev) if c.enable_mhc else None
                post_h_post_buf = aligned_empty((int(rows), 4, 1), torch.float32, dev) if c.enable_mhc else None

            # Static FULL_MLA metadata pointers (shared across KV-cache group when shared_meta_bufs is supplied).
            if shared_meta_bufs is not None:
                row_valid_buf = shared_meta_bufs.row_valid_buf
                block_table_buf = shared_meta_bufs.block_table_buf
                slot_mapping_buf = shared_meta_bufs.slot_mapping_buf
                seq_lens_buf = shared_meta_bufs.seq_lens_buf
                positions_buf = shared_meta_bufs.positions_buf
                idx_block_table_buf = shared_meta_bufs.idx_block_table_buf
                idx_slot_mapping_buf = shared_meta_bufs.idx_slot_mapping_buf
                idx_tail_slot_mapping_buf = shared_meta_bufs.idx_tail_slot_mapping_buf
                idx_tail_block_table_buf = shared_meta_bufs.idx_tail_block_table_buf
            else:
                row_valid_buf = aligned_empty((int(rows),), torch.int32, dev)
                row_valid_buf.zero_()
                block_table_buf = aligned_empty((int(rows), eff_kv_blocks), torch.int32, dev).fill_(-1)
                slot_mapping_buf = aligned_empty((int(rows),), torch.int64, dev).fill_(-1)
                seq_lens_buf = aligned_empty((int(rows),), torch.int32, dev).zero_()
                positions_buf = aligned_empty((int(rows),), torch.int32, dev).zero_()
                idx_block_table_buf = aligned_empty((int(rows), eff_idx_blocks), torch.int32, dev).fill_(-1)
                idx_slot_mapping_buf = aligned_empty((int(rows),), torch.int64, dev).fill_(-1)
                idx_tail_slot_mapping_buf = aligned_empty((int(rows),), torch.int64, dev).fill_(-1)
                idx_tail_block_table_buf = aligned_empty((int(rows), eff_tail_cols), torch.int32, dev).fill_(-1)

            dynamic_inputs: dict[str, torch.Tensor | None] = {
                "x": x_buf,
                "residual": residual_buf,
                "post_h_res": post_h_res_buf,
                "post_h_post": post_h_post_buf,
                "row_valid": row_valid_buf,
                "kv_cache": kv_cache,
                "block_table": block_table_buf,
                "slot_mapping": slot_mapping_buf,
                "seq_lens": seq_lens_buf,
                "positions": positions_buf,
                "idx_k_cache": idx_k_cache,
                "idx_tail_cache": bound_tail_cache,
                "idx_block_table": idx_block_table_buf,
                "idx_slot_mapping": idx_slot_mapping_buf,
                "idx_tail_slot_mapping": idx_tail_slot_mapping_buf,
                "idx_tail_block_table": idx_tail_block_table_buf,
            }
            ordered_inputs = [
                dynamic_inputs[name] if name in dynamic_inputs else self.static_weights.get(name)
                for name in MLA_INPUT_NAMES
            ]

            prepared_handle = None
            if self.prepare_fn is not None:
                stream_ws = self.pool.get_workspace(stream_ptr)
                shared_ws = stream_ws if stream_ws is not None else bucket.shared_workspace
                npu_mod, cur_ptr = _current_npu_stream_ptr(dev)
                stream_ctx = getattr(npu_mod, "stream", None)
                ctx = (
                    stream_ctx(stream)
                    if stream is not None and callable(stream_ctx) and cur_ptr is not None and cur_ptr != stream_ptr
                    else nullcontext()
                )
                with ctx:
                    prepared_handle = self.prepare_fn(
                        ordered_inputs,
                        outputs,
                        self._int_attrs(),
                        self._float_attrs(),
                        c.tp_group_name,
                        c.ep_group_name,
                        c.tp_algorithm,
                        c.ep_algorithm,
                        c.ep_rank,
                        shared_ws,
                    )
                ws = prepared_handle.workspace() if hasattr(prepared_handle, "workspace") else None
                self.pool.update_workspace(ws, stream_ptr=stream_ptr)
                stream_ws_after = self.pool.get_workspace(stream_ptr)
                bucket.update_workspace(stream_ws_after if stream_ws_after is not None else ws)

            binding = MlaGeometryBinding(
                rows=int(rows),
                stream_ptr=stream_ptr,
                bucket=bucket,
                bank=bank,
                direct_prev_bank=direct_prev_bank,
                x_buf=x_buf,
                residual_buf=residual_buf,
                post_h_res_buf=post_h_res_buf,
                post_h_post_buf=post_h_post_buf,
                row_valid_buf=row_valid_buf,
                block_table_buf=block_table_buf,
                slot_mapping_buf=slot_mapping_buf,
                seq_lens_buf=seq_lens_buf,
                positions_buf=positions_buf,
                idx_block_table_buf=idx_block_table_buf,
                idx_slot_mapping_buf=idx_slot_mapping_buf,
                idx_tail_slot_mapping_buf=idx_tail_slot_mapping_buf,
                idx_tail_block_table_buf=idx_tail_block_table_buf,
                outputs=outputs,
                status_slab_slice=status_slice,
                status_slab_owner=status_owner,
                prepared_handle=prepared_handle,
                kv_cache_ptr=kv_ptr,
                idx_k_cache_ptr=ik_ptr,
                idx_tail_cache_ptr=it_ptr,
                tail_ring_cap=eff_ring_cap,
                tail_page_rows=eff_page_rows,
                shared_meta_bufs=shared_meta_bufs,
            )
            self._bindings[key] = binding
            return binding

    def stage_step_metadata(
        self,
        binding: MlaGeometryBinding,
        *,
        active_rows: int,
        block_table: torch.Tensor | None = None,
        slot_mapping: torch.Tensor | None = None,
        seq_lens: torch.Tensor | None = None,
        positions: torch.Tensor | None = None,
        idx_block_table: torch.Tensor | None = None,
        idx_slot_mapping: torch.Tensor | None = None,
        idx_tail_slot_mapping: torch.Tensor | None = None,
        idx_tail_block_table: torch.Tensor | None = None,
        tail_ring_cap: int | None = None,
    ) -> None:
        """Stage per-step dynamic metadata into static NPU pointers before FULL_GRAPH replay.

        Guarantees padding safety: rows >= active_rows always have row_valid=0, slot=-1, seq_len=0.
        Refuses silent block_table truncation (raises ValueError if incoming width > static buffer).
        Zero D2H syncs, zero dynamic allocations.
        """
        rows = binding.rows
        if isinstance(active_rows, bool) or not isinstance(active_rows, int) or not 0 <= active_rows <= rows:
            raise ValueError(f"MLA active_rows ({active_rows!r}) out of range [0, {rows}]")
        n = active_rows
        min_ring_cap = max(4, int(self.config.index_kpool))
        if tail_ring_cap is not None:
            if (
                isinstance(tail_ring_cap, bool)
                or not isinstance(tail_ring_cap, int)
                or tail_ring_cap < min_ring_cap
                or tail_ring_cap > 0x7FFFFFFF
            ):
                raise ValueError(
                    f"MLA tail_ring_cap ({tail_ring_cap!r}) out of supported range [{min_ring_cap}, 2^31-1]"
                )
            if tail_ring_cap != int(binding.tail_ring_cap):
                raise ValueError(
                    f"MLA tail_ring_cap ({tail_ring_cap}) disagrees with bound tail_ring_cap ({binding.tail_ring_cap})"
                )
        # Validate all incoming 1D/2D tensor shapes upfront before mutating any static buffer.
        if n > 0:
            for vec_name, vec in (
                ("slot_mapping", slot_mapping),
                ("seq_lens", seq_lens),
                ("positions", positions),
                ("idx_slot_mapping", idx_slot_mapping),
                ("idx_tail_slot_mapping", idx_tail_slot_mapping),
            ):
                if vec is not None and (vec.ndim != 1 or int(vec.shape[0]) < n):
                    raise ValueError(f"MLA {vec_name} must be 1D with at least {n} rows, got shape={tuple(vec.shape)}")
            if binding.block_table_buf is not None and block_table is not None:
                if block_table.ndim != 2 or int(block_table.shape[0]) < n or int(block_table.shape[1]) < 1:
                    raise ValueError(
                        f"MLA block_table must be 2D with >= ({n}, 1), got shape={tuple(block_table.shape)}"
                    )
                src_cols = int(block_table.shape[1])
                buf_cols = int(binding.block_table_buf.shape[1])
                if src_cols > buf_cols:
                    raise ValueError(f"MLA block_table width ({src_cols}) exceeds pinned graph buffer ({buf_cols})")
            if binding.idx_block_table_buf is not None and idx_block_table is not None:
                if idx_block_table.ndim != 2 or int(idx_block_table.shape[0]) < n or int(idx_block_table.shape[1]) < 1:
                    raise ValueError(
                        f"MLA idx_block_table must be 2D with >= ({n}, 1), got shape={tuple(idx_block_table.shape)}"
                    )
                src_cols = int(idx_block_table.shape[1])
                buf_cols = int(binding.idx_block_table_buf.shape[1])
                if src_cols > buf_cols:
                    raise ValueError(f"MLA idx_block_table width ({src_cols}) exceeds pinned graph buffer ({buf_cols})")
            if binding.idx_tail_block_table_buf is not None and idx_tail_block_table is not None:
                if (
                    idx_tail_block_table.ndim != 2
                    or int(idx_tail_block_table.shape[0]) < n
                    or int(idx_tail_block_table.shape[1]) < 1
                ):
                    raise ValueError(
                        f"MLA idx_tail_block_table must be 2D with >= ({n}, 1), "
                        f"got shape={tuple(idx_tail_block_table.shape)}"
                    )
                src_cols = int(idx_tail_block_table.shape[1])
                buf_cols = int(binding.idx_tail_block_table_buf.shape[1])
                if not (buf_cols == 2 and src_cols == 1) and src_cols > buf_cols:
                    raise ValueError(
                        f"MLA idx_tail_block_table width ({src_cols}) exceeds pinned graph buffer ({buf_cols})"
                    )

        def _stage_2d_opt(
            dst: torch.Tensor | None,
            src: torch.Tensor | None,
            prev_n: int,
            prev_cols: int,
        ) -> int:
            if dst is None:
                return 0
            if src is None or n == 0:
                if prev_n < 0:
                    dst.fill_(-1)
                elif prev_n > 0 and prev_cols > 0:
                    dst[:prev_n, :prev_cols].fill_(-1)
                return 0
            src_cols = int(src.shape[1])
            src_view = src[:n, :src_cols]
            dst[:n, :src_cols].copy_(src_view if src_view.dtype == torch.int32 else src_view.to(torch.int32))
            if prev_n < 0:
                if src_cols < int(dst.shape[1]):
                    dst[:n, src_cols:].fill_(-1)
                if n < rows:
                    dst[n:].fill_(-1)
            else:
                if prev_cols > src_cols:
                    clear_rows = min(n, prev_n)
                    if clear_rows > 0:
                        dst[:clear_rows, src_cols:prev_cols].fill_(-1)
                if n < prev_n and prev_cols > 0:
                    dst[n:prev_n, :prev_cols].fill_(-1)
            return src_cols

        shared = getattr(binding, "shared_meta_bufs", None)
        if shared is not None:
            prev_n = shared.last_active_rows
            try:
                if prev_n < 0:
                    binding.row_valid_buf.zero_()
                    if n > 0:
                        binding.row_valid_buf[:n].fill_(1)
                elif n > prev_n:
                    binding.row_valid_buf[prev_n:n].fill_(1)
                elif n < prev_n:
                    binding.row_valid_buf[n:prev_n].zero_()

                def _stage_1d_opt(
                    dst: torch.Tensor | None,
                    src: torch.Tensor | None,
                    target_dtype: torch.dtype,
                    pad_val: int,
                ) -> None:
                    if dst is None:
                        return
                    if src is None:
                        if pad_val == 0:
                            dst.zero_()
                        else:
                            dst.fill_(pad_val)
                        return
                    if n > 0:
                        s_view = src[:n]
                        dst[:n].copy_(s_view if s_view.dtype == target_dtype else s_view.to(target_dtype))
                    if prev_n < 0:
                        if n < rows:
                            if pad_val == 0:
                                dst[n:].zero_()
                            else:
                                dst[n:].fill_(pad_val)
                    elif n < prev_n:
                        if pad_val == 0:
                            dst[n:prev_n].zero_()
                        else:
                            dst[n:prev_n].fill_(pad_val)

                _stage_1d_opt(binding.slot_mapping_buf, slot_mapping, torch.int64, -1)
                _stage_1d_opt(binding.seq_lens_buf, seq_lens, torch.int32, 0)
                _stage_1d_opt(binding.positions_buf, positions, torch.int32, 0)
                shared.last_kv_bt_cols = _stage_2d_opt(
                    binding.block_table_buf, block_table, prev_n, shared.last_kv_bt_cols
                )
                _stage_1d_opt(binding.idx_slot_mapping_buf, idx_slot_mapping, torch.int64, -1)
                _stage_1d_opt(binding.idx_tail_slot_mapping_buf, idx_tail_slot_mapping, torch.int64, -1)
                shared.last_idx_bt_cols = _stage_2d_opt(
                    binding.idx_block_table_buf, idx_block_table, prev_n, shared.last_idx_bt_cols
                )
                if binding.idx_tail_block_table_buf is not None:
                    prev_tail_cols = shared.last_tail_bt_cols
                    if idx_tail_block_table is None or n == 0:
                        if prev_n < 0:
                            binding.idx_tail_block_table_buf.fill_(-1)
                        elif prev_n > 0 and prev_tail_cols > 0:
                            binding.idx_tail_block_table_buf[:prev_n, :prev_tail_cols].fill_(-1)
                        shared.last_tail_bt_cols = 0
                        shared.last_ring_cap = -1
                        shared.last_ring_cap_rows = 0
                    else:
                        src_cols = int(idx_tail_block_table.shape[1])
                        buf_cols = int(binding.idx_tail_block_table_buf.shape[1])
                        if buf_cols == 2 and src_cols in (1, 2):
                            ring_cap = int(tail_ring_cap) if tail_ring_cap is not None else int(binding.tail_ring_cap)
                            tbt_src = idx_tail_block_table[:n, 0]
                            binding.idx_tail_block_table_buf[:n, 0].copy_(
                                tbt_src if tbt_src.dtype == torch.int32 else tbt_src.to(torch.int32)
                            )
                            if ring_cap != shared.last_ring_cap:
                                binding.idx_tail_block_table_buf[:n, 1].fill_(ring_cap)
                                shared.last_ring_cap = ring_cap
                                shared.last_ring_cap_rows = n
                            elif n > shared.last_ring_cap_rows:
                                binding.idx_tail_block_table_buf[shared.last_ring_cap_rows : n, 1].fill_(ring_cap)
                                shared.last_ring_cap_rows = n
                            if prev_n < 0:
                                if n < rows:
                                    binding.idx_tail_block_table_buf[n:].fill_(-1)
                                shared.last_ring_cap_rows = n
                            elif n < prev_n:
                                binding.idx_tail_block_table_buf[n:prev_n, :2].fill_(-1)
                                shared.last_ring_cap_rows = min(shared.last_ring_cap_rows, n)
                            shared.last_tail_bt_cols = 2
                        else:
                            shared.last_tail_bt_cols = _stage_2d_opt(
                                binding.idx_tail_block_table_buf, idx_tail_block_table, prev_n, prev_tail_cols
                            )
                            shared.last_ring_cap = -1
                            shared.last_ring_cap_rows = 0
                if (
                    slot_mapping is None
                    or seq_lens is None
                    or positions is None
                    or idx_slot_mapping is None
                    or idx_tail_slot_mapping is None
                ):
                    shared.last_active_rows = -1
                else:
                    shared.last_active_rows = n
            except BaseException:
                shared.last_active_rows = -1
                shared.last_ring_cap = -1
                shared.last_ring_cap_rows = 0
                shared.last_kv_bt_cols = 0
                shared.last_idx_bt_cols = 0
                shared.last_tail_bt_cols = 0
                raise
            return

        prev_n = binding.last_active_rows
        try:
            binding.row_valid_buf.zero_()
            if n > 0:
                binding.row_valid_buf[:n].fill_(1)
            if binding.slot_mapping_buf is not None:
                binding.slot_mapping_buf.fill_(-1)
                if slot_mapping is not None and n > 0:
                    s_src = slot_mapping[:n]
                    binding.slot_mapping_buf[:n].copy_(s_src if s_src.dtype == torch.int64 else s_src.to(torch.int64))
            if binding.seq_lens_buf is not None:
                binding.seq_lens_buf.zero_()
                if seq_lens is not None and n > 0:
                    sl_src = seq_lens[:n]
                    binding.seq_lens_buf[:n].copy_(sl_src if sl_src.dtype == torch.int32 else sl_src.to(torch.int32))
            if binding.positions_buf is not None:
                binding.positions_buf.zero_()
                if positions is not None and n > 0:
                    p_src = positions[:n]
                    binding.positions_buf[:n].copy_(p_src if p_src.dtype == torch.int32 else p_src.to(torch.int32))
            binding.last_kv_bt_cols = _stage_2d_opt(
                binding.block_table_buf, block_table, prev_n, binding.last_kv_bt_cols
            )
            if binding.idx_slot_mapping_buf is not None:
                binding.idx_slot_mapping_buf.fill_(-1)
                if idx_slot_mapping is not None and n > 0:
                    is_src = idx_slot_mapping[:n]
                    binding.idx_slot_mapping_buf[:n].copy_(
                        is_src if is_src.dtype == torch.int64 else is_src.to(torch.int64)
                    )
            if binding.idx_tail_slot_mapping_buf is not None:
                binding.idx_tail_slot_mapping_buf.fill_(-1)
                if idx_tail_slot_mapping is not None and n > 0:
                    ts_src = idx_tail_slot_mapping[:n]
                    binding.idx_tail_slot_mapping_buf[:n].copy_(
                        ts_src if ts_src.dtype == torch.int64 else ts_src.to(torch.int64)
                    )
            binding.last_idx_bt_cols = _stage_2d_opt(
                binding.idx_block_table_buf, idx_block_table, prev_n, binding.last_idx_bt_cols
            )
            if binding.idx_tail_block_table_buf is not None:
                prev_tail_cols = binding.last_tail_bt_cols
                if idx_tail_block_table is None or n == 0:
                    if prev_n < 0:
                        binding.idx_tail_block_table_buf.fill_(-1)
                    elif prev_n > 0 and prev_tail_cols > 0:
                        binding.idx_tail_block_table_buf[:prev_n, :prev_tail_cols].fill_(-1)
                    binding.last_tail_bt_cols = 0
                else:
                    src_cols = int(idx_tail_block_table.shape[1])
                    buf_cols = int(binding.idx_tail_block_table_buf.shape[1])
                    if buf_cols == 2 and src_cols in (1, 2):
                        ring_cap = int(tail_ring_cap) if tail_ring_cap is not None else int(binding.tail_ring_cap)
                        tbt_src = idx_tail_block_table[:n, 0]
                        binding.idx_tail_block_table_buf[:n, 0].copy_(
                            tbt_src if tbt_src.dtype == torch.int32 else tbt_src.to(torch.int32)
                        )
                        binding.idx_tail_block_table_buf[:n, 1].fill_(ring_cap)
                        if prev_n < 0:
                            if n < rows:
                                binding.idx_tail_block_table_buf[n:].fill_(-1)
                        elif n < prev_n:
                            binding.idx_tail_block_table_buf[n:prev_n, :2].fill_(-1)
                        binding.last_tail_bt_cols = 2
                    else:
                        binding.last_tail_bt_cols = _stage_2d_opt(
                            binding.idx_tail_block_table_buf, idx_tail_block_table, prev_n, prev_tail_cols
                        )
            binding.last_active_rows = n
        except BaseException:
            binding.last_active_rows = -1
            binding.last_kv_bt_cols = 0
            binding.last_idx_bt_cols = 0
            binding.last_tail_bt_cols = 0
            raise

    def run_binding(
        self,
        binding: MlaGeometryBinding,
        *,
        hidden_states: torch.Tensor | None = None,
        residual: torch.Tensor | None = None,
        post: torch.Tensor | None = None,
        comb: torch.Tensor | None = None,
        copy_outputs_to_bank_padded: bool = False,
        reset_status: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        """Launch MegakernelMhcMlaMoe on pinned static buffers (graph-capturable, 0 syncs)."""
        if self._closed or self._failed:
            raise RuntimeError("MLA MC2 session is closed or failed")
        c = self.config
        if binding.direct_prev_bank is not None and c.enable_mhc:
            # Direct link from upstream KDA/MLA _OutputBank: x_buf/residual_buf are already zero-copy
            # aliases of direct_prev_bank[37]/[15], so NEVER overwrite them from custom-op stub args!
            if binding.rows > 1:
                assert binding.post_h_post_buf is not None and binding.post_h_res_buf is not None
                binding.post_h_post_buf.view(binding.rows, 4).copy_(binding.direct_prev_bank.non_status[17][:, :4])
                binding.post_h_res_buf.view(binding.rows, 16).copy_(binding.direct_prev_bank.non_status[18][:, :16])
        else:
            if hidden_states is not None:
                _stage_input(binding.x_buf, hidden_states)
            if not c.enable_mhc and residual is None:
                # Real Glm5NextMultiTokenPredictorLayer calls mtp_block(..., residual=None);
                # Glm5NextDecoderLayer sets residual = hidden_states prior to input_layernorm!
                src_res = hidden_states if hidden_states is not None else binding.x_buf
                _stage_input(binding.residual_buf, src_res)
            elif residual is not None:
                _stage_input(binding.residual_buf, residual)
            if c.enable_mhc:
                if post is not None and binding.post_h_post_buf is not None:
                    _stage_input(binding.post_h_post_buf, post.reshape_as(binding.post_h_post_buf))
                if comb is not None and binding.post_h_res_buf is not None:
                    _stage_input(binding.post_h_res_buf, comb.reshape_as(binding.post_h_res_buf))

        if reset_status:
            binding.outputs[6].fill_(-(2**31))

        if binding.prepared_handle is not None:
            binding.prepared_handle.run()
        else:
            raise RuntimeError("MegaKernelMlaTorchSession requires repeatable prepared executor")

        if self.capture_routes:
            self.last_route_ids = aligned_copy(binding.outputs[4])
            self.last_route_weights = aligned_copy(binding.outputs[5])
        else:
            self.last_route_ids = None
            self.last_route_weights = None

        y_out, res_out, post_out, comb_out = (
            binding.outputs[0],
            binding.outputs[1],
            binding.outputs[2],
            binding.outputs[3],
        )
        if c.enable_mhc and copy_outputs_to_bank_padded and binding.bank is not None and binding.rows > 1:
            # Mirror compact ffn_post/ffn_comb into KDA's 512B-padded bank[17]/[18] for MLA -> KDA direct_link!
            binding.bank.non_status[17][:, :4].copy_(post_out.view(binding.rows, 4))
            binding.bank.non_status[18][:, :16].copy_(comb_out.view(binding.rows, 16))
        if not c.enable_mhc:
            # MTP mtp_block contract: return unsummed (y, ffn_residual, None, None) to shared_head.norm!
            return y_out, res_out, None, None
        return y_out, res_out, post_out, comb_out

    def close(self) -> None:
        with self._lock:
            self._closed = True
            self.last_route_ids = None
            self.last_route_weights = None
            for binding in self._bindings.values():
                if binding.prepared_handle is not None and hasattr(binding.prepared_handle, "close"):
                    binding.prepared_handle.close()
            self._bindings.clear()
        if hasattr(self.pool, "_on_session_closed"):
            self.pool._on_session_closed(self)


def create_mla_torch_session(
    config: MlaSessionConfig,
    *,
    layer_idx: int,
    layer_ordinal: int,
    static_weights: Mapping[str, Any],
    buffer_pool: SharedStepBufferPool,
    op: Any = None,
    prepare_fn: Any = None,
) -> MegaKernelMlaTorchSession:
    """Create a production MegakernelMhcMlaMoe Torch session sharing buffer_pool with KDA."""
    if op is None:
        op, prepare_fn = load_torch_mla_extension()
    return MegaKernelMlaTorchSession(
        config,
        layer_idx=layer_idx,
        layer_ordinal=layer_ordinal,
        static_weights=static_weights,
        buffer_pool=buffer_pool,
        op=op,
        prepare_fn=prepare_fn,
    )
