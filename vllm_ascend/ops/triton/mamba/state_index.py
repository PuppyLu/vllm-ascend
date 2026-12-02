# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from __future__ import annotations

import math

import torch
from vllm.triton_utils import tl, triton

STATE_IO_BLOCK_SIZE = 1024
STATE_IO_BLOCK_BYTES = 16384
_MAX_GRID_ROW_TILES = 32768


def _select_block_size(row_size: int, element_size: int) -> int:
    max_elems = max(256, STATE_IO_BLOCK_BYTES // max(1, element_size))
    return min(triton.next_power_of_2(row_size), max_elems)


@triton.jit
def _gather_ssm_states_kernel(
    state_ptr,
    indices_ptr,
    has_initial_state_ptr,
    output_ptr,
    stride_state_batch: tl.int64,
    stride_indices,
    stride_has_initial_state,
    row_size: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    block_idx = tl.program_id(0)
    batch_idx = tl.program_id(1)
    offsets = block_idx * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < row_size

    has_initial_state = tl.load(has_initial_state_ptr + batch_idx * stride_has_initial_state).to(tl.int1)
    state_idx = tl.load(
        indices_ptr + batch_idx * stride_indices,
        mask=has_initial_state,
        other=0,
    ).to(tl.int64)

    values = tl.load(
        state_ptr + state_idx * stride_state_batch + offsets,
        mask=mask & has_initial_state,
        other=0.0,
    )
    tl.store(output_ptr + batch_idx * row_size + offsets, values, mask=mask)


@triton.jit
def _gather_ssm_states_out_kernel(
    state_ptr,
    indices_ptr,
    output_ptr,
    stride_state_batch: tl.int64,
    stride_indices,
    stride_output_batch: tl.int64,
    row_size: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    TILES_PER_ROW: tl.constexpr,
):
    block_idx = tl.program_id(0)
    batch_idx = tl.program_id(1)

    state_idx = tl.load(indices_ptr + batch_idx.to(tl.int64) * stride_indices).to(tl.int64)
    valid = state_idx >= 0
    safe_idx = tl.where(valid, state_idx, 0)
    row_state_ptr = state_ptr + safe_idx * stride_state_batch
    row_out_ptr = output_ptr + batch_idx.to(tl.int64) * stride_output_batch
    total_chunks = tl.cdiv(row_size, BLOCK_SIZE)

    for chunk_idx in range(block_idx, total_chunks, TILES_PER_ROW):
        offsets = chunk_idx * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offsets < row_size
        values = tl.load(row_state_ptr + offsets, mask=mask & valid, other=0.0)
        tl.store(row_out_ptr + offsets, values, mask=mask)


@triton.jit
def _scatter_ssm_states_kernel(
    state_ptr,
    indices_ptr,
    source_ptr,
    stride_state_batch: tl.int64,
    stride_indices,
    stride_source_batch: tl.int64,
    row_size: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    TILES_PER_ROW: tl.constexpr,
):
    block_idx = tl.program_id(0)
    batch_idx = tl.program_id(1)

    state_idx = tl.load(indices_ptr + batch_idx.to(tl.int64) * stride_indices).to(tl.int64)
    if state_idx < 0:
        return
    row_state_ptr = state_ptr + state_idx * stride_state_batch
    row_source_ptr = source_ptr + batch_idx.to(tl.int64) * stride_source_batch
    total_chunks = tl.cdiv(row_size, BLOCK_SIZE)

    for chunk_idx in range(block_idx, total_chunks, TILES_PER_ROW):
        offsets = chunk_idx * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offsets < row_size
        values = tl.load(row_source_ptr + offsets, mask=mask)
        tl.store(row_state_ptr + offsets, values, mask=mask)


@triton.jit
def _batched_scatter_states_kernel(
    dst_ref_ptr,
    dst_addrs_ptr,
    src_addrs_ptr,
    slots_addrs_ptr,
    dst_strides_ptr,
    src_strides_ptr,
    slots_strides_ptr,
    row_size: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    TILES_PER_ROW: tl.constexpr,
):
    """Scatter dense rows into strided per-layer state caches in one multi-layer launch.

    Cast layer base addresses outside loops so triton-ascend AxisInfo does not
    encounter pointer casts on loop induction expressions.
    """
    block_idx = tl.program_id(0)
    batch_idx = tl.program_id(1)
    layer_idx = tl.program_id(2)

    slots_base = tl.load(slots_addrs_ptr + layer_idx)
    slots_stride = tl.load(slots_strides_ptr + layer_idx).to(tl.int64)
    slots_ptr = slots_base.to(tl.pointer_type(tl.int64))
    state_idx = tl.load(slots_ptr + batch_idx.to(tl.int64) * slots_stride).to(tl.int64)
    if state_idx < 0:
        return

    dst_base = tl.load(dst_addrs_ptr + layer_idx)
    src_base = tl.load(src_addrs_ptr + layer_idx)
    dst_stride = tl.load(dst_strides_ptr + layer_idx).to(tl.int64)
    src_stride = tl.load(src_strides_ptr + layer_idx).to(tl.int64)

    elem_ptr_type = tl.pointer_type(dst_ref_ptr.dtype.element_ty)
    dst_ptr = dst_base.to(elem_ptr_type) + state_idx * dst_stride
    src_ptr = src_base.to(elem_ptr_type) + batch_idx.to(tl.int64) * src_stride

    total_chunks = tl.cdiv(row_size, BLOCK_SIZE)
    for chunk_idx in range(block_idx, total_chunks, TILES_PER_ROW):
        offsets = chunk_idx * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offsets < row_size
        values = tl.load(src_ptr + offsets, mask=mask)
        tl.store(dst_ptr + offsets, values, mask=mask)


def _validate_state_and_indices(
    state: torch.Tensor,
    indices: torch.Tensor,
) -> None:
    if state.ndim < 2:
        raise ValueError(f"state must have at least 2 dimensions, got {state.ndim}")
    if state.shape[0] == 0:
        raise ValueError("state must contain at least one row")
    if indices.ndim != 1:
        raise ValueError(f"indices must be 1D, got shape={tuple(indices.shape)}")
    if indices.dtype not in (torch.int32, torch.int64):
        raise TypeError(f"indices must be int32 or int64, got {indices.dtype}")
    if indices.device != state.device:
        raise ValueError("indices and state must be on the same device")
    row_size = math.prod(state.shape[1:])
    if state.stride(0) < row_size:
        raise ValueError("state stride(0) must be at least the flattened row size")
    if not state[0].is_contiguous():
        raise ValueError("each state row must be contiguous")


def _validate_gather_inputs(
    state: torch.Tensor,
    indices: torch.Tensor,
    has_initial_state: torch.Tensor,
) -> None:
    _validate_state_and_indices(state, indices)
    if has_initial_state.ndim != 1 or has_initial_state.shape != indices.shape:
        raise ValueError("has_initial_state must be 1D and match indices")
    if has_initial_state.dtype != torch.bool:
        raise TypeError("has_initial_state must have bool dtype")
    if has_initial_state.device != state.device:
        raise ValueError("has_initial_state and state must be on the same device")


def _validate_gather_out_inputs(
    state: torch.Tensor,
    indices: torch.Tensor,
    output: torch.Tensor,
) -> None:
    _validate_state_and_indices(state, indices)
    expected_shape = (indices.numel(), *state.shape[1:])
    if output.shape != expected_shape:
        raise ValueError(f"output shape must be {expected_shape}, got {tuple(output.shape)}")
    if output.device != state.device:
        raise ValueError("output and state must be on the same device")
    row_size = math.prod(state.shape[1:])
    if output.numel() > 0 and (output.stride(0) < row_size or not output[0].is_contiguous()):
        raise ValueError("each output row must be contiguous and non-overlapping")


def _validate_scatter_inputs(
    state: torch.Tensor,
    indices: torch.Tensor,
    source: torch.Tensor,
) -> None:
    _validate_state_and_indices(state, indices)
    expected_shape = (indices.numel(), *state.shape[1:])
    if source.shape != expected_shape:
        raise ValueError(f"source shape must be {expected_shape}, got {tuple(source.shape)}")
    if source.device != state.device:
        raise ValueError("source and state must be on the same device")
    if source.numel() > 0 and not source[0].is_contiguous():
        raise ValueError("each source row must be contiguous")


def gather_ssm_states(
    state: torch.Tensor,
    indices: torch.Tensor,
    has_initial_state: torch.Tensor,
    *,
    output_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Gather selected rows from a state cache with a padded batch stride.

    Unlike ``state[indices]`` or ``index_select``, this kernel reads only the
    requested rows. ``has_initial_state=False`` produces a zero row without
    reading the state cache.

    ``state`` has shape ``[num_state_rows, *inner_dims]``. The inner
    dimensions must be contiguous; only ``state.stride(0)`` may include
    physical page padding. ``indices`` select physical state rows and may be
    unsorted or non-contiguous. Callers must provide valid row IDs. The
    optional ``output_dtype`` only changes the gathered output dtype.
    """
    _validate_gather_inputs(state, indices, has_initial_state)

    output = torch.empty(
        (indices.numel(), *state.shape[1:]),
        dtype=state.dtype if output_dtype is None else output_dtype,
        device=state.device,
    )
    if indices.numel() == 0:
        return output

    row_size = math.prod(state.shape[1:])
    grid = (triton.cdiv(row_size, STATE_IO_BLOCK_SIZE), indices.numel())
    _gather_ssm_states_kernel[grid](
        state,
        indices,
        has_initial_state,
        output,
        state.stride(0),
        indices.stride(0),
        has_initial_state.stride(0),
        row_size=row_size,
        BLOCK_SIZE=STATE_IO_BLOCK_SIZE,
        num_warps=8,
    )
    return output


def gather_ssm_states_out(
    state: torch.Tensor,
    indices: torch.Tensor,
    output: torch.Tensor,
) -> None:
    """Gather selected rows from a strided state cache into preallocated ``output``.

    Negative entries in ``indices`` are treated as padding and produce zero rows
    in ``output`` without reading ``state``. Inner dimensions of ``state`` and
    ``output`` must be contiguous; only ``stride(0)`` may carry padding.
    """
    _validate_gather_out_inputs(state, indices, output)
    num_rows = indices.numel()
    if num_rows == 0:
        return

    row_size = math.prod(state.shape[1:])
    block_size = _select_block_size(row_size, max(state.element_size(), output.element_size()))
    total_chunks = triton.cdiv(row_size, block_size)
    tiles_per_row = min(total_chunks, max(1, _MAX_GRID_ROW_TILES // num_rows))
    grid = (tiles_per_row, num_rows)
    _gather_ssm_states_out_kernel[grid](
        state,
        indices,
        output,
        state.stride(0),
        indices.stride(0),
        output.stride(0),
        row_size=row_size,
        BLOCK_SIZE=block_size,
        TILES_PER_ROW=tiles_per_row,
        num_warps=8,
    )


def scatter_ssm_states_(
    state: torch.Tensor,
    indices: torch.Tensor,
    source: torch.Tensor,
) -> None:
    """Write dense state rows into selected slots of a padded state cache.

    The state layout follows :func:`gather_ssm_states`: inner dimensions are
    contiguous and padding is represented by ``state.stride(0)``. ``indices``
    select physical rows and may be unsorted or non-contiguous; negative entries
    are skipped cleanly. ``source`` must have the logical state shape and
    contiguous inner dimensions.
    """
    _validate_scatter_inputs(state, indices, source)
    num_rows = indices.numel()
    if num_rows == 0:
        return

    row_size = math.prod(state.shape[1:])
    block_size = _select_block_size(row_size, max(state.element_size(), source.element_size()))
    total_chunks = triton.cdiv(row_size, block_size)
    tiles_per_row = min(total_chunks, max(1, _MAX_GRID_ROW_TILES // num_rows))
    grid = (tiles_per_row, num_rows)
    _scatter_ssm_states_kernel[grid](
        state,
        indices,
        source,
        state.stride(0),
        indices.stride(0),
        source.stride(0),
        row_size=row_size,
        BLOCK_SIZE=block_size,
        TILES_PER_ROW=tiles_per_row,
        num_warps=8,
    )


def batched_scatter_states_(
    dst_ref: torch.Tensor,
    dst_addrs: torch.Tensor,
    src_addrs: torch.Tensor,
    slots_addrs: torch.Tensor,
    dst_strides: torch.Tensor,
    src_strides: torch.Tensor,
    slots_strides: torch.Tensor,
    *,
    active_rows: int,
    row_size: int,
) -> None:
    """Scatter dense rows into strided per-layer caches across multiple uniform layers."""
    if active_rows < 0 or row_size <= 0:
        raise ValueError(f"invalid active_rows={active_rows} or row_size={row_size}")
    if dst_ref.ndim < 2:
        raise ValueError(f"dst_ref must have at least 2 dimensions, got {dst_ref.ndim}")
    num_layers = int(dst_addrs.numel())
    if active_rows == 0 or num_layers == 0:
        return
    for name, vec in (
        ("dst_addrs", dst_addrs),
        ("src_addrs", src_addrs),
        ("slots_addrs", slots_addrs),
        ("dst_strides", dst_strides),
        ("src_strides", src_strides),
        ("slots_strides", slots_strides),
    ):
        if vec.ndim != 1 or vec.dtype != torch.int64 or not vec.is_contiguous():
            raise ValueError(f"{name} must be a contiguous 1D int64 tensor")
        if vec.device != dst_ref.device or vec.numel() != num_layers:
            raise ValueError(f"{name} must match dst_ref device and length {num_layers}")

    block_size = _select_block_size(row_size, dst_ref.element_size())
    total_chunks = triton.cdiv(row_size, block_size)
    tiles_per_row = min(total_chunks, 4) if (total_chunks >= 4 and active_rows * num_layers < 48) else 1
    grid = (tiles_per_row, active_rows, num_layers)
    _batched_scatter_states_kernel[grid](
        dst_ref,
        dst_addrs,
        src_addrs,
        slots_addrs,
        dst_strides,
        src_strides,
        slots_strides,
        row_size=row_size,
        BLOCK_SIZE=block_size,
        TILES_PER_ROW=tiles_per_row,
        num_warps=8,
    )
