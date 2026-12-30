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
from typing import TYPE_CHECKING, Any

import torch

if TYPE_CHECKING:
    from vllm_ascend.models.glm5next.mega_kernel_mla_session import MlaMetadataGroupBuffers

from vllm_ascend.models.glm5next.mega_kernel_abi import (
    ATTR_NAMES as ATTR_NAMES,
)
from vllm_ascend.models.glm5next.mega_kernel_abi import (
    FLOAT_ATTR_NAMES,
    INT_ATTR_NAMES,
    KDA_UNWRITTEN_DIAG_OUTPUT_INDICES,
    MC2_INPUT_NAMES,
    MTP_TBATCH_MAX_PACKED_ROWS,
    NATIVE_SHARED_PROTOCOL,
    NON_STATUS_OUTPUT_INDICES,
    PROTOCOL_STAGE_MAP,
    ReviewedAbi,
    StepIdentity,
    aligned_copy,
    aligned_empty,
    can_use_mtp_tbatch_fusion,
    integer_attribute,
    non_overlapping_positive_strides,
    pack_kda_propagation_rounds,
    reset_status_outputs,
    stage28_output_specs,
)
from vllm_ascend.models.glm5next.mega_kernel_abi import (
    STATUS_OUTPUT_INDICES as STATUS_OUTPUT_INDICES,
)
from vllm_ascend.models.glm5next.mega_kernel_collectives import (
    DENSE_TP_TAG,
    IN_PROJ_SHIFTED_FAGA_TAG,
    REPLICATED_SHARED_TAG,
    ROUTED_TP_TAG,
    SKIP_UNUSED_DIAG_TAG,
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
_MC2_EXTENSION_SUPPORTS_TBATCH: bool = False


def mc2_extension_supports_tbatch() -> bool:
    """Return True if the loaded KDA MC2 Torch extension declares Key-31 T>1 batch-fusion support."""
    return bool(_MC2_EXTENSION_SUPPORTS_TBATCH)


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


_MC2_INPUT_INDEX = {name: idx for idx, name in enumerate(MC2_INPUT_NAMES)}
_KDA_UNWRITTEN_DIAG_SET = frozenset(KDA_UNWRITTEN_DIAG_OUTPUT_INDICES)


def _tensor_byte_span(tensor: torch.Tensor) -> tuple[int, int]:
    ptr = int(tensor.data_ptr())
    nbytes = ((int(tensor.numel()) * int(tensor.element_size()) + 31) // 32) * 32
    return ptr, ptr + nbytes


def _can_zero_copy_graph_tensor(
    tensor: Any,
    expected_shape: tuple[int, ...],
    expected_dtype: torch.dtype,
    device: torch.device,
    forbidden_spans: list[tuple[int, int]],
) -> bool:
    """Return True iff ``tensor`` satisfies the C++ MC2 DMA alignment/padding/non-overlap contract."""
    if not isinstance(tensor, torch.Tensor):
        return False
    if (
        tensor.device != device
        or tensor.dtype != expected_dtype
        or tensor.requires_grad
        or tuple(tensor.shape) != expected_shape
        or not tensor.is_contiguous()
    ):
        return False
    ptr = int(tensor.data_ptr())
    if ptr == 0 or (ptr % 512) != 0:
        return False
    elem_size = int(tensor.element_size())
    required = ((int(tensor.numel()) * elem_size + 31) // 32) * 32
    available = int(tensor.untyped_storage().nbytes()) - int(tensor.storage_offset()) * elem_size
    if required <= 0 or available < required:
        return False
    end = ptr + required
    return not any(ptr < f_end and f_start < end for f_start, f_end in forbidden_spans)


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


def reset_kda_status_slab(
    slab: torch.Tensor,
    rows: int,
    *,
    skip_unused_diag: bool = False,
    zero_full: bool = False,
) -> None:
    """Poison KDA status slab words before kernel execution.

    When ``skip_unused_diag=True`` (``SKIP_UNUSED_DIAG_TAG``), the KDA kernel only
    zeroes the row-0 64-byte (16-int32) header of each of the 5 status outputs
    ``(8, 25, 29, 41, 49)`` (and 1024 B of output 8). Poisoning only those 5 header
    slices while keeping the remaining slab zeroed preserves single-op
    ``torch.any(slab)`` verification without false positives on unwritten tails.
    """
    sentinel = -(2**31)
    if not skip_unused_diag:
        slab.fill_(sentinel)
        return
    if zero_full:
        slab.zero_()
    layer_stride = _STATUS_SLAB_ELEMS_PER_ROW * rows
    if layer_stride <= 0 or slab.numel() % layer_stride != 0:
        raise ValueError(f"invalid KDA status slab size {slab.numel()} for rows={rows}")
    num_layers = slab.numel() // layer_stride
    # Layout per layer: 6 equal blocks of (128 * rows) int32s:
    #   block 0..1 -> out[8] (rows, 2, 128), header at block 0 [:16]
    #   block 2..5 -> out[25], out[29], out[41], out[49] (rows, 128), headers at [:16]
    slab_3d = slab.view(num_layers, 6, 128 * rows)
    slab_3d[:, 0, :16].fill_(sentinel)
    slab_3d[:, 2:6, :16].fill_(sentinel)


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


def _prepare_with_stream_workspace(
    prepare_fn: Any,
    args: tuple[Any, ...],
    *,
    pool: SharedStepBufferPool,
    bucket: _GeometryBucket,
    device: Any,
    stream: Any,
    stream_ptr: int,
) -> Any:
    """Invoke repeatable C++ prepare_fn on the bound stream and register its shared workspace."""
    stream_ws = pool.get_workspace(stream_ptr)
    shared_ws = stream_ws if stream_ws is not None else bucket.shared_workspace
    npu_mod, cur_ptr = _current_npu_stream_ptr(device)
    stream_ctx = getattr(npu_mod, "stream", None)
    ctx = (
        stream_ctx(stream)
        if stream is not None and callable(stream_ctx) and cur_ptr is not None and cur_ptr != stream_ptr
        else nullcontext()
    )
    with ctx:
        handle = prepare_fn(*args, shared_ws)
    ws = handle.workspace() if hasattr(handle, "workspace") else None
    pool.update_workspace(ws, stream_ptr=stream_ptr)
    stream_ws_after = pool.get_workspace(stream_ptr)
    bucket.update_workspace(stream_ws_after if stream_ws_after is not None else ws)
    return handle


def _can_batch_triton_scatter(dst: torch.Tensor, src: torch.Tensor, slots: torch.Tensor, eff_rows: int) -> bool:
    return (
        dst.device.type == "npu"
        and src.device == dst.device
        and slots.device == dst.device
        and dst.dtype == src.dtype
        and slots.dtype == torch.int64
        and slots.ndim == 1
        and int(slots.numel()) == eff_rows
        and _is_row_contiguous_strided(dst)
        and _is_row_contiguous_strided(src)
        and tuple(src.shape) == (eff_rows, *dst.shape[1:])
    )


def _commit_rec_fallback(entry: _PendingCommit) -> None:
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


def _gather_compact_slots(dst: torch.Tensor, src: torch.Tensor, slots_i64: torch.Tensor, *, is_conv: bool) -> None:
    if not slots_i64.numel():
        return
    if is_conv:
        if _physical_dim_first_conv(src):
            safe_slots = slots_i64.clamp(min=0)
            selected = src.transpose(-1, -2).index_select(0, safe_slots)
            if src.shape[1] > 3:
                selected = selected[:, :, :3]
            dst.copy_(selected.transpose(-1, -2))
            dst.masked_fill_((slots_i64 < 0).view((-1,) + (1,) * (dst.ndim - 1)), 0)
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
    safe_slots = slots_i64.clamp(min=0)
    if dst.is_contiguous():
        torch.index_select(src_view, 0, safe_slots, out=dst)
    else:
        dst.copy_(src_view.index_select(0, safe_slots))
    dst.masked_fill_((slots_i64 < 0).view((-1,) + (1,) * (dst.ndim - 1)), 0)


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
    safe_slots = slots_i64.clamp(min=0)
    if _physical_dim_first_conv(src):
        selected = src.transpose(-1, -2).index_select(0, safe_slots).transpose(-1, -2).contiguous()
    else:
        selected = src.index_select(0, safe_slots).contiguous()
    idx3 = offsets_i64.clamp(min=0).unsqueeze(1) + arange_3
    flat_idx = (arange_rows_stride + idx3).reshape(-1)
    torch.index_select(selected.reshape(rows * state_len, dim), 0, flat_idx, out=dst.reshape(rows * 3, dim))
    dst.masked_fill_((slots_i64 < 0).view(rows, 1, 1), 0)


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
    skip_unused_diag_outputs: bool = False
    dense_tp: bool = False
    in_proj_shifted_faga: bool = False
    stub_unused_diag_outputs: bool = False
    zero_copy_kda_entry: bool = False
    compact_mhc_boundary: bool = False
    compact_mhc_exit_static: bool = False
    enable_mtp_tbatch_fusion: bool = False
    kda_state_commit_mode: str = "direct_spec_slots"


class _TorchBoundBuffers:
    """Fallback per-launch Torch operator runner when C++ repeatable preparation is unavailable."""

    def __init__(
        self,
        inputs,
        outputs,
        attrs,
        groups,
        stream,
        op,
        *,
        sync_on_run: bool = True,
        input_names: tuple[str, ...] = MC2_INPUT_NAMES,
        extra_int_attrs: list[int] | None = None,
    ):
        self.inputs, self.outputs, self.attrs = inputs, outputs, attrs
        self.groups, self.stream, self.op = groups, stream, op
        self.sync_on_run = bool(sync_on_run)
        self.int_attrs = [_integer_attribute(name, attrs[name]) for name in _INT_ATTRIBUTES]
        if extra_int_attrs:
            self.int_attrs.extend(extra_int_attrs)
        self.float_attrs = [float(attrs[name]) for name in _FLOAT_ATTRIBUTES]
        self.keepalive = ()
        self.closed = False
        self.failed = False
        self.executor_repeatable = False
        self.workspace_tensor = None
        self._input_names = tuple(inputs)
        self._input_list = [inputs[name] for name in input_names]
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

    def __init__(
        self,
        heads: int,
        rows: int,
        device: Any,
        *,
        backing: _OutputBank | None = None,
        stub_unused_diag: bool = False,
    ):
        self.heads = heads
        self.rows = rows
        self.device = device
        self.stub_unused_diag = bool(stub_unused_diag)
        self._spec_outputs: dict[int, _SpecOutputBuffers] = {}
        if backing is not None:
            # All non-status specs are row-major (or 1-tile stubs). Prefixes retain the aligned base and DMA tail.
            self.non_status = {
                idx: (tensor if (self.stub_unused_diag and idx in _KDA_UNWRITTEN_DIAG_SET) else tensor[:rows])
                for idx, tensor in backing.non_status.items()
            }
        else:
            specs = stage28_output_specs(heads, rows)
            self.non_status = {}
            for idx in NON_STATUS_OUTPUT_INDICES:
                shape, dtype = specs[idx]
                if self.stub_unused_diag and idx in _KDA_UNWRITTEN_DIAG_SET:
                    # Distinct 512B-aligned 1-tile stub for never-written diagnostic outputs
                    # (reclaims 82 MiB/bank at rows=64 while preserving disjoint C++ DMA spans).
                    self.non_status[idx] = aligned_empty((1, 16), dtype, device)
                else:
                    self.non_status[idx] = aligned_empty(shape, dtype, device)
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

    def build_outputs_list(
        self,
        status_buffers: dict[int, torch.Tensor],
        *,
        compact_mhc_exit: bool = False,
    ) -> list[torch.Tensor]:
        use_compact = bool(compact_mhc_exit) and self.rows > 1
        outputs: list[torch.Tensor] = []
        for idx in range(50):
            if idx in status_buffers:
                outputs.append(status_buffers[idx])
            elif use_compact and idx == 17:
                outputs.append(self.compact_post.view(self.rows, 4))
            elif use_compact and idx == 18:
                outputs.append(self.compact_comb.view(self.rows, 16))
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
        self,
        rows: int,
        stream_ptr: int,
        device: Any,
        *,
        stream_banks: dict[tuple[int, int], _OutputBank] | None = None,
        stub_unused_diag_outputs: bool = False,
    ):
        self.rows = rows
        self.stream_ptr = stream_ptr
        self.device = device
        self.stub_unused_diag_outputs = bool(stub_unused_diag_outputs)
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
        self._conv_gather_indices: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor]] = {}
        self._conv_init_scratch: dict[tuple[int, int], torch.Tensor] = {}
        self.shared_workspace: torch.Tensor | None = None
        self.extra_workspaces: list[torch.Tensor] = []
        self._status_slab: torch.Tensor | None = None
        self._status_slab_cap: int = 0
        self._status_slab_used: int = 0
        self._mla_status_slab: torch.Tensor | None = None
        self._mla_status_slab_cap: int = 0
        self._mla_status_slab_used: int = 0
        self._mla_spec_status_slabs: dict[int, tuple[torch.Tensor, int, int]] = {}
        self._kda_spec_status_slabs: dict[int, tuple[torch.Tensor, int, int]] = {}

    def alloc_mla_spec_status_slot(
        self, tokens_per_req: int, total_mla_layers_hint: int = 12
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Allocate a contiguous (tokens_per_req * 8)-int32 status slice for unrolled T>1 MLA layers."""
        eff_tpr = max(1, int(tokens_per_req))
        slot_elems = eff_tpr * 8
        entry = self._mla_spec_status_slabs.get(eff_tpr)
        if entry is None:
            cap = max(1, int(total_mla_layers_hint))
            with torch.inference_mode(False):
                slab = aligned_empty((cap * slot_elems,), torch.int32, self.device)
            entry = (slab, cap, 0)
            self._mla_spec_status_slabs[eff_tpr] = entry
        slab, cap, used = entry
        if used < cap:
            self._mla_spec_status_slabs[eff_tpr] = (slab, cap, used + 1)
            start = used * slot_elems
            return slab[start : start + slot_elems], slab
        with torch.inference_mode(False):
            slc = aligned_empty((slot_elems,), torch.int32, self.device)
        return slc, None

    def alloc_kda_spec_status_slot(
        self, tokens_per_req: int, total_layers_hint: int = 1
    ) -> tuple[tuple[tuple[torch.Tensor, ...], ...], torch.Tensor, torch.Tensor | None]:
        """Allocate contiguous per-step KDA status snapshots from a unified T>1 bucket slab."""
        eff_tpr = max(1, int(tokens_per_req))
        step_stride = _STATUS_SLAB_ELEMS_PER_ROW * self.rows
        layer_stride = eff_tpr * step_stride
        entry = self._kda_spec_status_slabs.get(eff_tpr)
        if entry is None:
            cap = max(1, int(total_layers_hint))
            with torch.inference_mode(False):
                slab = aligned_empty((cap * layer_stride,), torch.int32, self.device)
                slab.zero_()
            entry = (slab, cap, 0)
            self._kda_spec_status_slabs[eff_tpr] = entry
        slab, cap, used = entry
        if used < cap:
            self._kda_spec_status_slabs[eff_tpr] = (slab, cap, used + 1)
            start = used * layer_stride
            layer_slab = slab[start : start + layer_stride]
            owner: torch.Tensor | None = slab
        else:
            with torch.inference_mode(False):
                layer_slab = aligned_empty((layer_stride,), torch.int32, self.device)
                layer_slab.zero_()
            owner = None
        snaps = tuple(
            tuple(_slice_status_layer_buffers(layer_slab[t * step_stride : (t + 1) * step_stride], self.rows).values())
            for t in range(eff_tpr)
        )
        return snaps, layer_slab, owner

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
            layer_slab.zero_()
            return _slice_status_layer_buffers(layer_slab, self.rows), layer_slab, self._status_slab
        with torch.inference_mode(False):
            layer_slab = aligned_empty((layer_stride,), torch.int32, self.device)
            layer_slab.zero_()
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

    def get_conv_gather_indices(self, state_len: int, rows: int | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        eff_rows = self.rows if rows is None else int(rows)
        key = (int(state_len), eff_rows)
        pair = self._conv_gather_indices.get(key)
        if pair is None:
            arange_rows_stride = torch.arange(eff_rows, dtype=torch.int64, device=self.device).unsqueeze(1) * int(
                state_len
            )
            arange_3 = torch.arange(3, dtype=torch.int64, device=self.device).unsqueeze(0)
            pair = (arange_rows_stride, arange_3)
            self._conv_gather_indices[key] = pair
        return pair

    def get_conv_init_scratch(self, batch_reqs: int, heads: int) -> torch.Tensor:
        """Shared contiguous [B, 3, 384*H] BF16 scratch for Key-31 pre-kernel conv window gather."""
        key = (int(batch_reqs), int(heads))
        buf = self._conv_init_scratch.get(key)
        if buf is None:
            with torch.inference_mode(False):
                buf = aligned_empty((int(batch_reqs), 3, int(heads) * 384), torch.bfloat16, self.device)
            self._conv_init_scratch[key] = buf
        return buf

    def get_bank(self, heads: int, bank_index: int) -> _OutputBank:
        """Capture largest first (e.g. 64 down to 1) for maximum reuse on a serial stream."""
        key = (heads, bank_index & 1)
        bank = self.output_banks.get(key)
        if bank is None:
            backing = self._stream_banks.get(key) if self._stream_banks is not None else None
            if (
                backing is not None
                and backing.rows >= self.rows
                and backing.stub_unused_diag == self.stub_unused_diag_outputs
            ):
                bank = _OutputBank(
                    heads,
                    self.rows,
                    self.device,
                    backing=backing,
                    stub_unused_diag=self.stub_unused_diag_outputs,
                )
            else:
                # Never resize an existing bank. Earlier captures keep their original tensors.
                bank = _OutputBank(
                    heads,
                    self.rows,
                    self.device,
                    stub_unused_diag=self.stub_unused_diag_outputs,
                )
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
        tokens_per_req: int = 1,
        tbatch_fusion: bool = False,
        batch_reqs: int | None = None,
    ) -> MlaMetadataGroupBuffers:
        """Return a bucket-scoped shared MLA metadata buffer set, reused across release+recapture."""
        eff_kv = max(1, int(max_kv_blocks))
        eff_idx = max(1, int(max_idx_blocks))
        eff_tail = max(1, int(tail_bt_cols))
        eff_tpr = max(1, int(tokens_per_req))
        eff_tbatch = bool(tbatch_fusion) and eff_tpr > 1
        eff_reqs = int(batch_reqs) if batch_reqs is not None else self.rows
        cache_key = (group_key, eff_kv, eff_idx, eff_tail, eff_tpr, eff_tbatch, eff_reqs)
        bufs = self.mla_meta_groups.get(cache_key)
        if bufs is None:
            from vllm_ascend.models.glm5next.mega_kernel_mla_session import MlaMetadataGroupBuffers

            bufs = MlaMetadataGroupBuffers.allocate(
                eff_reqs,
                max_kv_blocks=eff_kv,
                max_idx_blocks=eff_idx,
                tail_bt_cols=eff_tail,
                device=self.device,
                tokens_per_req=eff_tpr,
                tbatch_fusion=eff_tbatch,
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
        stub_unused_diag_outputs: bool = False,
    ):
        if type(max_cached_geometries) is not int or max_cached_geometries < 1:
            raise ValueError("max_cached_geometries must be a positive integer")
        self.device = torch.device(device)
        self.control_device = torch.device(self.device if control_device is None else control_device)
        self.max_cached_geometries = max_cached_geometries
        self.reuse_output_banks_across_buckets = reuse_output_banks_across_buckets
        self.stub_unused_diag_outputs = bool(stub_unused_diag_outputs)
        self._stream_banks: dict[int, dict[tuple[int, int], _OutputBank]] = {}
        self._buckets: OrderedDict[tuple[int, int], _GeometryBucket] = OrderedDict()
        self._sessions: list[Any] = []
        self._pending: list[_PendingCommit] = []
        self._tx_failed = False
        self._agree_scratch: torch.Tensor | None = None
        self._preflight_scratch: torch.Tensor | None = None
        self._step_contract_scratch: torch.Tensor | None = None
        self._step_contract_compact_scratch: torch.Tensor | None = None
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
        bucket = _GeometryBucket(
            rows,
            stream_ptr,
            self.device,
            stream_banks=banks,
            stub_unused_diag_outputs=self.stub_unused_diag_outputs,
        )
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
                    entry.dst_conv, entry.prov_conv, entry.conv_slots, is_conv=True, active_rows=entry.active_rows
                )
                _commit_rec_fallback(entry)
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

            if entry.active_rows is not None:
                eff_conv_rows = eff_rec_rows = entry.active_rows
                src_conv, c_slots = entry.prov_conv[:eff_conv_rows], entry.conv_slots[:eff_conv_rows]
                src_rec, r_slots = entry.prov_rec[:eff_rec_rows], entry.rec_slots[:eff_rec_rows]
            else:
                eff_conv_rows, src_conv, c_slots = int(entry.conv_slots.numel()), entry.prov_conv, entry.conv_slots
                eff_rec_rows, src_rec, r_slots = int(entry.rec_slots.numel()), entry.prov_rec, entry.rec_slots

            if eff_conv_rows > 0:
                write_len = int(src_conv.shape[1]) if src_conv.ndim >= 2 else 0
                dst_conv_view = (
                    (entry.dst_conv if int(entry.dst_conv.shape[1]) == write_len else entry.dst_conv[:, :write_len, :])
                    if (not _physical_dim_first_conv(entry.dst_conv) and entry.dst_conv.ndim >= 2 and write_len > 0)
                    else None
                )
                if dst_conv_view is not None and _can_batch_triton_scatter(
                    dst_conv_view, src_conv, c_slots, eff_conv_rows
                ):
                    conv_key = (
                        dst_conv_view.device.type,
                        dst_conv_view.device.index,
                        dst_conv_view.dtype,
                        math.prod(dst_conv_view.shape[1:]),
                        eff_conv_rows,
                    )
                    conv_groups.setdefault(conv_key, []).append((dst_conv_view, src_conv, c_slots))
                else:
                    fallback_conv.append(entry)

            if entry.spec_rec_snapshots is not None and entry.spec_rec_slots is not None:
                fallback_rec.append(entry)
            elif eff_rec_rows > 0:
                if _can_batch_triton_scatter(entry.dst_rec, src_rec, r_slots, eff_rec_rows):
                    rec_key = (
                        entry.dst_rec.device.type,
                        entry.dst_rec.device.index,
                        entry.dst_rec.dtype,
                        math.prod(entry.dst_rec.shape[1:]),
                        eff_rec_rows,
                    )
                    rec_groups.setdefault(rec_key, []).append((entry.dst_rec, src_rec, r_slots))
                else:
                    fallback_rec.append(entry)

        for groups in (conv_groups, rec_groups):
            for (_, _, _, row_size, active_rows), group_items in groups.items():
                self._dispatch_batched_scatter_group(group_items, active_rows, row_size, triton_ops)
        for entry in fallback_conv:
            _commit_compact_slots(
                entry.dst_conv, entry.prov_conv, entry.conv_slots, is_conv=True, active_rows=entry.active_rows
            )
        for entry in fallback_rec:
            _commit_rec_fallback(entry)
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
    status_slab_slice: torch.Tensor | None = None
    status_slab_owner: torch.Tensor | None = None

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
    compact_mhc_exit: bool = False
    tokens_per_req: int = 1
    tbatch_fusion: bool = False
    batch_reqs: int = 0
    spec_rec_slots: torch.Tensor | None = None
    conv_offsets: torch.Tensor | None = None
    kda_replay_pool: torch.Tensor | None = None
    prov_conv_spec: torch.Tensor | None = None
    groups_override: tuple[str, str, str, str, int, int] | None = None
    int_attrs_override: list[int] | None = None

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
        supports_tbatch_fusion: bool | None = None,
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
        self.supports_tbatch_fusion: bool = (
            bool(supports_tbatch_fusion) if supports_tbatch_fusion is not None else bool(_MC2_EXTENSION_SUPPORTS_TBATCH)
        )
        self.kda_state_commit_mode: str = str(getattr(config, "kda_state_commit_mode", "direct_spec_slots"))
        self.layer_idx = layer_idx
        self.layer_ordinal = layer_ordinal
        self.heads_per_shard = config.heads_per_shard
        self.skip_unused_diag_outputs = bool(getattr(config, "skip_unused_diag_outputs", False))
        self.dense_tp = bool(getattr(config, "dense_tp", False))
        self.zero_copy_kda_entry = bool(getattr(config, "zero_copy_kda_entry", False))
        self.compact_mhc_boundary = bool(getattr(config, "compact_mhc_boundary", False))
        self.compact_mhc_exit_static = bool(getattr(config, "compact_mhc_exit_static", False))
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
        skip_unused_diag_admitted = (
            type(config.propagation_rounds) is int and (config.propagation_rounds & SKIP_UNUSED_DIAG_TAG) != 0
        )
        dense_tp_admitted = type(config.propagation_rounds) is int and (config.propagation_rounds & DENSE_TP_TAG) != 0
        shifted_faga_admitted = (
            type(config.propagation_rounds) is int and (config.propagation_rounds & IN_PROJ_SHIFTED_FAGA_TAG) != 0
        )
        if config.routed_moe_tp is not routed_tp_admitted:
            raise ValueError("routed_moe_tp must agree with ROUTED_TP_TAG in propagation_rounds")
        if config.skip_unused_diag_outputs is not skip_unused_diag_admitted:
            raise ValueError("skip_unused_diag_outputs must agree with SKIP_UNUSED_DIAG_TAG in propagation_rounds")
        if config.dense_tp is not dense_tp_admitted:
            raise ValueError("invalid routed_moe_tp admission control: dense_tp must agree with DENSE_TP_TAG")
        if config.in_proj_shifted_faga is not shifted_faga_admitted:
            raise ValueError(
                "invalid routed_moe_tp admission control: in_proj_shifted_faga must agree with IN_PROJ_SHIFTED_FAGA_TAG"
            )
        if config.dense_tp and not config.routed_moe_tp:
            raise ValueError("dense_tp requires routed_moe_tp=True")
        if config.routed_moe_tp:
            tp_size = torch.distributed.get_world_size(config.tp_group)
            expected = admission_control(
                1,
                tp_size,
                config.framework_admission,
                routed_moe_tp=True,
                skip_unused_diag_outputs=config.skip_unused_diag_outputs,
                dense_tp=config.dense_tp,
                in_proj_shifted_faga=config.in_proj_shifted_faga,
            )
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
        tp_name = (
            self.config.tp_group_name
            if self.config.tp_group_name is not None
            else self.config.tp_group._get_backend(self.device).get_hccl_comm_name(
                torch.distributed.get_rank(self.config.tp_group)
            )
        )
        if self.config.ep_group_name is not None:
            ep_name = self.config.ep_group_name
        elif self.config.ep_group is not None:
            ep_name = self.config.ep_group._get_backend(self.device).get_hccl_comm_name(
                torch.distributed.get_rank(self.config.ep_group)
            )
        else:
            ep_name = f"routed_tp_unused_ep_{tp_name}"
        ep_rank = (
            self.config.ep_rank
            if self.config.ep_rank is not None
            else (0 if self.config.ep_group is None else torch.distributed.get_rank(self.config.ep_group))
        )
        self._groups = (
            tp_name,
            ep_name,
            self.config.tp_algorithm,
            self.config.ep_algorithm,
            ep_rank,
            self.config.propagation_rounds,
        )
        return self._groups

    def _can_use_static_compact_mhc_exit(self, rows: int, compact_mhc_exit: bool) -> bool:
        """Return True iff static compact outputs[17..18] are valid for the C++ kernel contract."""
        return bool(compact_mhc_exit) and rows > 1 and bool(self.config.native_shared)

    @staticmethod
    def _binding_cache_key(
        rows: int,
        stream_ptr: int,
        *,
        live_conv_state: torch.Tensor | None = None,
        live_recurrent_state: torch.Tensor | None = None,
        state_indices: torch.Tensor | None = None,
        direct_prev_ptr: int = 0,
        compact_mhc_exit: bool = False,
        tokens_per_req: int = 1,
        tbatch_fusion: bool = False,
        spec_rec_slots: torch.Tensor | None = None,
        conv_offsets: torch.Tensor | None = None,
        kda_replay_pool: torch.Tensor | None = None,
    ) -> tuple[Any, ...]:
        """Build a binding cache key that separates compact, direct, and Key-31 T-batch layouts."""
        tbatch_suffix: tuple[Any, ...] = (
            (
                "tbatch",
                int(tokens_per_req),
                int(spec_rec_slots.data_ptr()) if spec_rec_slots is not None else 0,
                int(conv_offsets.data_ptr()) if conv_offsets is not None else 0,
                int(kda_replay_pool.data_ptr()) if kda_replay_pool is not None else 0,
            )
            if (tbatch_fusion and tokens_per_req > 1)
            else ()
        )
        if live_conv_state is not None:
            assert live_recurrent_state is not None and state_indices is not None
            base_key: tuple[Any, ...] = (
                rows,
                stream_ptr,
                int(live_conv_state.data_ptr()),
                int(live_recurrent_state.data_ptr()),
                int(state_indices.data_ptr()),
                direct_prev_ptr,
            )
            if compact_mhc_exit:
                base_key = (*base_key, True)
            return (*base_key, *tbatch_suffix)
        if compact_mhc_exit:
            return (rows, stream_ptr, direct_prev_ptr, True, *tbatch_suffix)
        base_plain: tuple[Any, ...] = (rows, stream_ptr, direct_prev_ptr) if direct_prev_ptr else (rows, stream_ptr)
        return (*base_plain, *tbatch_suffix)

    def _build_binding(
        self,
        rows: int,
        stream: Any,
        *,
        live_conv_state: torch.Tensor | None = None,
        live_recurrent_state: torch.Tensor | None = None,
        state_indices: torch.Tensor | None = None,
        direct_prev_bank: _OutputBank | None = None,
        compact_mhc_exit: bool = False,
        tokens_per_req: int = 1,
        tbatch_fusion: bool = False,
        spec_rec_slots: torch.Tensor | None = None,
        conv_offsets: torch.Tensor | None = None,
        kda_replay_pool: torch.Tensor | None = None,
    ) -> _LayerGeometryBinding:
        """Allocate or bind per-layer inputs, outputs, and repeatable runner for a fixed row geometry and stream."""
        if self._static_weights is None or self._attrs is None or self._int_attrs is None or self._float_attrs is None:
            raise RuntimeError("static weights and attrs must be bound before preparing MC2 geometry")
        eff_tpr = int(tokens_per_req)
        eff_tbatch = bool(tbatch_fusion) and eff_tpr > 1
        if rows <= 0 or rows > self.config.reviewed_abi.max_rows_per_source:
            raise ValueError("rows exceeds reviewed ABI max_rows_per_source")
        if eff_tbatch:
            if not self.supports_tbatch_fusion:
                raise ValueError("KDA MC2 extension does not support Key-31 T>1 batch fusion")
            if not can_use_mtp_tbatch_fusion(rows, eff_tpr, max_packed_rows=MTP_TBATCH_MAX_PACKED_ROWS):
                raise ValueError(
                    f"KDA Key-31 T-batch fusion requires T in {{2,3,4}} and B*T <= {MTP_TBATCH_MAX_PACKED_ROWS}, "
                    f"got B={rows}, T={eff_tpr}"
                )
        packed_rows = rows * eff_tpr if eff_tbatch else rows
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
        bucket = self.pool.get_or_create_bucket(packed_rows, stream_ptr)
        bank = bucket.get_bank(self.heads_per_shard, self.layer_ordinal & 1)
        if direct_prev_bank is not None:
            if direct_prev_bank is bank:
                raise ValueError("direct_prev_bank must be disjoint from the target layer's output bank")
            if direct_prev_bank.rows != packed_rows or direct_prev_bank.device != self.device:
                raise ValueError("direct_prev_bank geometry or device mismatch")
        direct_prev_ptr = int(direct_prev_bank.non_status[15].data_ptr()) if direct_prev_bank is not None else 0
        use_compact_exit = self._can_use_static_compact_mhc_exit(packed_rows, compact_mhc_exit)
        if use_direct:
            assert live_conv_state is not None and live_recurrent_state is not None and state_indices is not None
            prov_conv = live_conv_state
            prov_rec = live_recurrent_state
            bound_state_indices = state_indices
        else:
            if (
                self._prov_conv_pool is not None
                and self._prov_rec_pool is not None
                and packed_rows <= self._prov_pool_rows
            ):
                prov_conv = self._prov_conv_pool[:packed_rows]
                prov_rec = self._prov_rec_pool[:packed_rows]
            else:
                prov_conv = aligned_empty((packed_rows, 3, self.heads_per_shard * 384), torch.bfloat16, self.device)
                prov_rec = aligned_empty((packed_rows, self.heads_per_shard, 128, 128), torch.float32, self.device)
            bound_state_indices = bucket.shared_inputs["state_indices"]
        prov_conv_spec: torch.Tensor | None = None
        if eff_tbatch and not use_direct:
            prov_conv_spec = aligned_empty((rows, 2 + eff_tpr, self.heads_per_shard * 384), torch.bfloat16, self.device)
            bucket.get_conv_init_scratch(rows, self.heads_per_shard)
        cache_key = self._binding_cache_key(
            rows,
            stream_ptr,
            live_conv_state=live_conv_state,
            live_recurrent_state=live_recurrent_state,
            state_indices=state_indices,
            direct_prev_ptr=direct_prev_ptr,
            compact_mhc_exit=use_compact_exit,
            tokens_per_req=eff_tpr,
            tbatch_fusion=eff_tbatch,
            spec_rec_slots=spec_rec_slots,
            conv_offsets=conv_offsets,
            kda_replay_pool=kda_replay_pool,
        )
        status_buffers, status_slab_slice, status_slab_owner = bucket.alloc_status_buffers(
            max(1, len(self.pool._sessions))
        )
        outputs = bank.build_outputs_list(status_buffers, compact_mhc_exit=use_compact_exit)
        # KDA Key-31 preserves the exact 45-input / 50-output / 9-int-attr OpDef ABI by
        # packing tBatch (2..4) into propagation_rounds bits [20..22].
        input_names = MC2_INPUT_NAMES
        inputs: dict[str, Any] = {name: None for name in input_names}
        inputs.update(self._static_weights)
        if direct_prev_bank is not None:
            in_x = direct_prev_bank.non_status[15].view(packed_rows, 4, 4096)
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
        base_groups = self._resolve_comm_groups()
        eff_groups = (
            (*base_groups[:5], pack_kda_propagation_rounds(base_groups[5], tokens_per_req=eff_tpr))
            if eff_tbatch
            else base_groups
        )
        input_list = [inputs[name] for name in input_names]
        bound_int_attrs = self._int_attrs
        if self.config.repeatable_executor and self._prepare_fn is not None:
            handle = _prepare_with_stream_workspace(
                self._prepare_fn,
                (input_list, outputs, bound_int_attrs, self._float_attrs, *eff_groups),
                pool=self.pool,
                bucket=bucket,
                device=self.device,
                stream=stream,
                stream_ptr=stream_ptr,
            )
            runner: _PreparedCppRunner | _TorchBoundBuffers = _PreparedCppRunner(handle, inputs, outputs, stream)
        else:
            runner = _TorchBoundBuffers(
                inputs,
                outputs,
                self._attrs,
                eff_groups,
                stream,
                self._op,
                sync_on_run=self.config.sync_per_layer,
                input_names=input_names,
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
            compact_mhc_exit=use_compact_exit,
            tokens_per_req=eff_tpr,
            tbatch_fusion=eff_tbatch,
            batch_reqs=rows,
            spec_rec_slots=spec_rec_slots,
            conv_offsets=conv_offsets,
            kda_replay_pool=kda_replay_pool,
            prov_conv_spec=prov_conv_spec,
            groups_override=eff_groups if eff_tbatch else None,
            int_attrs_override=None,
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
        compact_mhc_exit: bool = False,
        tokens_per_req: int = 1,
        tbatch_fusion: bool = False,
        spec_rec_slots: torch.Tensor | None = None,
        conv_offsets: torch.Tensor | None = None,
        kda_replay_pool: torch.Tensor | None = None,
    ) -> _LayerGeometryBinding:
        self._check_epoch_and_groups()
        if stream is None:
            stream = torch.npu.current_stream(self.device)
        stream_ptr = int(stream.npu_stream)
        eff_tpr = int(tokens_per_req)
        eff_tbatch = bool(tbatch_fusion) and eff_tpr > 1
        packed_rows = rows * eff_tpr if eff_tbatch else rows
        bucket_key = (packed_rows, stream_ptr)
        direct_prev_ptr = int(direct_prev_bank.non_status[15].data_ptr()) if direct_prev_bank is not None else 0
        if live_conv_state is not None or live_recurrent_state is not None or state_indices is not None:
            if live_conv_state is None or live_recurrent_state is None or state_indices is None:
                raise ValueError(
                    "live_conv_state, live_recurrent_state, and state_indices must all be provided together"
                )
        use_compact_exit = self._can_use_static_compact_mhc_exit(packed_rows, compact_mhc_exit)
        key = self._binding_cache_key(
            rows,
            stream_ptr,
            live_conv_state=live_conv_state,
            live_recurrent_state=live_recurrent_state,
            state_indices=state_indices,
            direct_prev_ptr=direct_prev_ptr,
            compact_mhc_exit=use_compact_exit,
            tokens_per_req=eff_tpr,
            tbatch_fusion=eff_tbatch,
            spec_rec_slots=spec_rec_slots,
            conv_offsets=conv_offsets,
            kda_replay_pool=kda_replay_pool,
        )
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
            compact_mhc_exit=use_compact_exit,
            tokens_per_req=eff_tpr,
            tbatch_fusion=eff_tbatch,
            spec_rec_slots=spec_rec_slots,
            conv_offsets=conv_offsets,
            kda_replay_pool=kda_replay_pool,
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
        status_snaps, status_slab_slice, status_slab_owner = binding.bucket.alloc_kda_spec_status_slot(
            tokens_per_req, max(1, len(self.pool._sessions))
        )
        binding.bank.get_spec_outputs(tokens_per_req)
        binding.bucket.get_conv_gather_indices(2 + tokens_per_req)
        spec_buf = _LayerSpecBuffers(
            tokens_per_req=tokens_per_req,
            prov_conv_spec=prov_conv_spec,
            prov_rec_snaps=prov_rec_snaps,
            status_snaps=status_snaps,
            status_slab_slice=status_slab_slice,
            status_slab_owner=status_slab_owner,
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
        override_inputs: list[Any] | None = None,
        override_outputs: list[torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, ...]:
        eff_int_attrs = binding.int_attrs_override if binding.int_attrs_override is not None else self._int_attrs
        eff_groups = binding.groups_override if binding.groups_override is not None else self._resolve_comm_groups()
        if override_inputs is not None or override_outputs is not None:
            eff_inputs = override_inputs if override_inputs is not None else binding.input_list
            eff_outputs = override_outputs if override_outputs is not None else binding.outputs
            if callable(self._op):
                assert eff_int_attrs is not None and self._float_attrs is not None
                result = self._op(
                    eff_inputs,
                    eff_outputs,
                    eff_int_attrs,
                    self._float_attrs,
                    *eff_groups,
                )
                if len(result) != len(eff_outputs):
                    raise RuntimeError("MC2 Torch operator returned an invalid output set")
                return tuple(eff_outputs)
            raise RuntimeError("zero-copy graph boundary binding requires callable MC2 Torch operator")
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
                assert eff_int_attrs is not None and self._float_attrs is not None
                result = self._op(
                    binding.input_list,
                    binding.outputs,
                    eff_int_attrs,
                    self._float_attrs,
                    *eff_groups,
                )
                if len(result) != len(binding.outputs):
                    raise RuntimeError("MC2 Torch operator returned an invalid output set")
                return tuple(binding.outputs)
        return binding.runner.run(sync=sync)

    def _reset_binding_status(self, binding: _LayerGeometryBinding, rows: int) -> None:
        if binding.status_slab_slice is not None:
            reset_kda_status_slab(
                binding.status_slab_slice,
                rows,
                skip_unused_diag=self.skip_unused_diag_outputs,
            )
        else:
            reset_status_outputs(binding.outputs, skip_unused_diag=self.skip_unused_diag_outputs)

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
        zero_copy_entry: bool = False,
        compact_mhc_entry: bool = False,
        compact_mhc_exit: bool = False,
    ) -> tuple[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], _LayerSpecBuffers | None]:
        """Run one bound MC2 decode step (single-token or uniform MTP verify) on pre-allocated geometry buffers."""
        rows = binding.bucket.rows
        shared = binding.bucket.shared_inputs
        bank = binding.bank

        if tokens_per_req == 1 or binding.tbatch_fusion:
            if binding.tbatch_fusion and do_capture:
                raise ValueError("diagnostic route capture requires tokens_per_req == 1")
            override_inputs: list[Any] | None = None
            override_outputs: list[torch.Tensor] | None = None
            compact_exit_active = bool(binding.compact_mhc_exit)
            if not compact_exit_active and compact_mhc_exit and not skip_output_compact and callable(self._op):
                compact_post_2d = bank.compact_post.view(rows, 4)
                compact_comb_2d = bank.compact_comb.view(rows, 16)
                if (
                    compact_post_2d.is_contiguous()
                    and compact_comb_2d.is_contiguous()
                    and (int(compact_post_2d.data_ptr()) % 512) == 0
                    and (int(compact_comb_2d.data_ptr()) % 512) == 0
                ):
                    override_outputs = list(binding.outputs)
                    override_outputs[17] = compact_post_2d
                    override_outputs[18] = compact_comb_2d
                    compact_exit_active = True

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
                    eff_out_list = override_outputs if override_outputs is not None else binding.outputs
                    out_spans = (
                        [_tensor_byte_span(t) for t in eff_out_list] if (zero_copy_entry and callable(self._op)) else []
                    )
                    x_bound = False
                    out_bound = False
                    post_bound = False
                    comb_bound = False
                    if zero_copy_entry and callable(self._op):
                        cand_inputs = list(binding.input_list)
                        if _can_zero_copy_graph_tensor(
                            residual, (rows, 4, 4096), torch.bfloat16, self.device, out_spans
                        ):
                            cand_inputs[_MC2_INPUT_INDEX["x"]] = residual
                            x_bound = True
                        if _can_zero_copy_graph_tensor(
                            hidden_states, (rows, 4096), torch.bfloat16, self.device, out_spans
                        ):
                            cand_inputs[_MC2_INPUT_INDEX["post_h_out"]] = hidden_states
                            out_bound = True
                        if compact_mhc_entry:
                            post_2d = post.reshape(rows, 4)
                            comb_2d = comb.reshape(rows, 16)
                            if (
                                _can_zero_copy_graph_tensor(post_2d, (rows, 4), torch.float32, self.device, out_spans)
                                and _can_zero_copy_graph_tensor(
                                    comb_2d, (rows, 16), torch.float32, self.device, out_spans
                                )
                                and int(post_2d.data_ptr()) != int(comb_2d.data_ptr())
                            ):
                                cand_inputs[_MC2_INPUT_INDEX["post_h_post"]] = post_2d
                                cand_inputs[_MC2_INPUT_INDEX["post_h_res"]] = comb_2d
                                post_bound = True
                                comb_bound = True
                        if x_bound or out_bound or post_bound or comb_bound:
                            override_inputs = cand_inputs
                    if not x_bound:
                        _stage_input(shared["x"], residual)
                    if not out_bound:
                        _stage_input(shared["post_h_out"], hidden_states)
                    if not post_bound:
                        _stage_input(shared["post_h_post"][:, :4], post.reshape(rows, 4))
                    if not comb_bound:
                        _stage_input(shared["post_h_res"][:, :16], comb.reshape(rows, 16))
            in_graph_conv_view: torch.Tensor | None = None
            in_graph_scatter_op: Any = None
            if not binding.direct_live_ssm:
                if binding.tbatch_fusion:
                    batch_reqs = int(binding.batch_reqs or (rows // max(1, binding.tokens_per_req)))
                    tpr_tb = int(binding.tokens_per_req)
                    conv_init_dst = binding.prov_conv.view(batch_reqs, tpr_tb, 3, -1)[:, 0]
                    if conv_offsets_i64 is not None:
                        arange_rows_stride, arange_3 = binding.bucket.get_conv_gather_indices(
                            int(conv_state.shape[1]), rows=batch_reqs
                        )
                        conv_scratch = binding.bucket.get_conv_init_scratch(batch_reqs, self.heads_per_shard)
                        _gather_spec_conv_slots(
                            conv_scratch,
                            conv_state,
                            conv_slots_i64,
                            conv_offsets_i64,
                            arange_rows_stride,
                            arange_3,
                        )
                        conv_init_dst.copy_(conv_scratch)
                    else:
                        _gather_compact_slots(conv_init_dst, conv_state, conv_slots_i64, is_conv=True)
                    rec_init_dst = binding.prov_rec.view(batch_reqs, tpr_tb, self.heads_per_shard, 128, 128)[:, 0]
                    _gather_compact_slots(rec_init_dst, recurrent_state, rec_slots_i64, is_conv=False)
                elif in_graph_ssm_commit:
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
                self._reset_binding_status(binding, rows)
            out = self._invoke_binding_runner(
                binding,
                sync=sync,
                allow_dynamic_stream_op=allow_dynamic_stream_op,
                override_inputs=override_inputs,
                override_outputs=override_outputs,
            )
            if binding.tbatch_fusion and not binding.direct_live_ssm and binding.prov_conv_spec is not None:
                batch_reqs = int(binding.batch_reqs or (rows // max(1, binding.tokens_per_req)))
                tpr_tb = int(binding.tokens_per_req)
                conv_4d = binding.prov_conv.view(batch_reqs, tpr_tb, 3, -1)
                binding.prov_conv_spec[:, :3, :].copy_(conv_4d[:, 0, :, :])
                binding.prov_conv_spec[:, 3:, :].copy_(conv_4d[:, 1:, 2, :])
            if in_graph_ssm_commit and not binding.direct_live_ssm:
                assert in_graph_conv_view is not None and in_graph_scatter_op is not None
                in_graph_scatter_op(in_graph_conv_view, conv_slots_i64, binding.prov_conv)
                in_graph_scatter_op(recurrent_state, rec_slots_i64, binding.prov_rec)
            if readback:
                _ = out[37].detach().cpu()
            output = out[37]
            ffn_residual = out[15].view(rows, 4, 4096)
            if compact_exit_active:
                # Kernel wrote directly to contiguous bank.compact_post / bank.compact_comb.
                out_post = bank.compact_post
                out_comb = bank.compact_comb
            elif skip_output_compact:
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
            self._reset_binding_status(binding, rows)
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
        zero_copy_entry: bool | None = None,
        compact_mhc_entry: bool | None = None,
        compact_mhc_exit: bool | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Pure-device layer execution for FULL ACLGraph capture (no locks, sync, or host reads)."""
        use_zc_entry = self.zero_copy_kda_entry if zero_copy_entry is None else bool(zero_copy_entry)
        use_compact_in = self.compact_mhc_boundary if compact_mhc_entry is None else bool(compact_mhc_entry)
        use_compact_out = self.compact_mhc_boundary if compact_mhc_exit is None else bool(compact_mhc_exit)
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
            zero_copy_entry=use_zc_entry,
            compact_mhc_entry=use_compact_in,
            compact_mhc_exit=use_compact_out,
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
            self._reset_binding_status(binding, rows)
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
    global _MC2_EXTENSION_SUPPORTS_STRIDED_LIVE_SSM, _MC2_EXTENSION_SUPPORTS_TBATCH
    module = None
    loaded_mod_name = ""
    for mod_name in (
        "cann_ops_transformer_custom.ops.glm.lightning_glm_kda_moe.lightning_glm_kda_moe",
        "cann_ops_transformer.ops.glm.lightning_glm_kda_moe.lightning_glm_kda_moe",
        "cann_ops_transformer_custom.ops.megakernel.megakernel_mhc_kda_moe.megakernel_mhc_kda_moe",
        "cann_ops_transformer_custom.ops.attention.megakernel_mhc_kda_moe.megakernel_mhc_kda_moe",
        "cann_ops_transformer.ops.megakernel.megakernel_mhc_kda_moe.megakernel_mhc_kda_moe",
        "cann_ops_transformer.ops.attention.megakernel_mhc_kda_moe.megakernel_mhc_kda_moe",
    ):
        try:
            module = importlib.import_module(mod_name)
            loaded_mod_name = mod_name
            break
        except ImportError:
            continue
    if module is not None:
        if load_module:
            module._builder.load()
        ns = torch.ops.cann_ops_transformer
        if ".lightning_glm_kda_moe" in loaded_mod_name:
            op = getattr(ns, "lightning_glm_kda_moe_out", None) or ns.megakernel_mhc_kda_moe_out
            prepare_fn = getattr(module, "prepare_lightning_glm_kda_moe", None) or getattr(
                module, "prepare_megakernel_mhc_kda_moe", None
            )
        else:
            op = getattr(ns, "megakernel_mhc_kda_moe_out", None) or ns.lightning_glm_kda_moe_out
            prepare_fn = getattr(module, "prepare_megakernel_mhc_kda_moe", None) or getattr(
                module, "prepare_lightning_glm_kda_moe", None
            )
    else:
        module = importlib.import_module("cann_ops_transformer_custom.ops.attention.mega_kernel_mc2.mega_kernel_mc2")
        if load_module:
            module._builder.load()
        op = torch.ops.cann_ops_transformer.mega_kernel_mc2_out
        prepare_fn = getattr(module, "prepare_mega_kernel_mc2", None)
    if load_module and prepare_fn is not None:
        supports_fn = getattr(module, "supports_repeatable_executor", None)
        if callable(supports_fn) and not supports_fn():
            prepare_fn = None
    if module is not None:
        if load_module:
            strided_fn = getattr(module, "supports_strided_live_ssm", None)
            _MC2_EXTENSION_SUPPORTS_STRIDED_LIVE_SSM = bool(callable(strided_fn) and strided_fn())
        tbatch_fn = (
            getattr(module, "supports_tbatch_fusion", None)
            or getattr(module, "supports_mtp_tbatch_fusion", None)
            or getattr(module, "supports_key31", None)
        )
        if callable(tbatch_fn):
            _MC2_EXTENSION_SUPPORTS_TBATCH = bool(tbatch_fn())
        else:
            # LightningGlmKdaMoe Key-31 packs tBatch into propagation_rounds bits [20..22] inside
            # the standard 45-input / 50-output / 9-int-attr ABI, so any repeatable KDA extension
            # supports opt-in Key-31 unless it explicitly declares supports_tbatch_fusion() == False.
            _MC2_EXTENSION_SUPPORTS_TBATCH = bool(prepare_fn is not None)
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


_MLA_REEXPORTS = frozenset(
    {
        "MegaKernelMlaTorchSession",
        "MlaGeometryBinding",
        "MlaMetadataGroupBuffers",
        "MlaSessionConfig",
        "create_mla_torch_session",
        "load_torch_mla_extension",
        "mla_extension_capability_declared",
        "mla_extension_supports_tp_world_size",
    }
)


def __getattr__(name: str) -> Any:
    """Lazily re-export MLA/MTP session symbols for backward import compatibility."""
    if name in _MLA_REEXPORTS:
        from vllm_ascend.models.glm5next import mega_kernel_mla_session

        return getattr(mega_kernel_mla_session, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
