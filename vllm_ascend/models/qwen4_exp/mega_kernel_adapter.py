# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Qwen4Exp LightningQwen4QsaMoe layer adapter, step coordinator, and FULL ACLGraph controller.

Provides:
  - HC multi-stream ping-pong buffer management (Qwen4HcStreamPingPongBank) for
    hc_streams in {1, 2, 4} achieving direct_links = num_layers - 1 zero-copy handoffs.
  - 1-pass shared metadata and Lightning Indexer sparse block-table staging
    (Qwen4MetadataGroupBuffers) with pad_partial -1 slot clamping.
  - Zero-Python-unroll FULL ACLGraph plans (Qwen4FullGraphPlan) for Key-30 (T=1)
    and Key-31 (T>1 MTP verify), optional PLE residual binding, and unified
    status_slab [L, 4] obeying G97 async-scheduling rules.
  - vLLM v0.36.0 G99 guardrails: single-arg create_forward_fn(desc) compatibility
    and eager T>1 warmup deferral in Qwen4StepDecodeCoordinator.preflight_all_layers.
"""

from __future__ import annotations

import contextvars
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import torch

from vllm_ascend.models.qwen4_exp.mega_kernel_abi import (
    QWEN4_BLOCK_TOPK,
    QWEN4_HC_STREAMS,
    QWEN4_HIDDEN_SIZE,
    QWEN4_MAX_TBATCH_ROWS,
    QWEN4_STATUS_WORDS,
    QWEN4_VALID_HC_STREAMS,
    Qwen4LayerAttrs,
    Qwen4StatusDiagnostics,
    aligned_empty,
    decode_qwen4_status,
    pack_qwen4_inputs,
    pack_qwen4_outputs,
    stage_qwen4_pad_partial_metadata,
)
from vllm_ascend.models.qwen4_exp.mega_kernel_weights import Qwen4LayerWeights

try:
    from vllm.logger import logger
except ImportError:
    import logging

    logger = logging.getLogger("vllm")


class Qwen4UnsupportedDecode(RuntimeError):
    """Raised when a runtime decode step cannot run through LightningQwen4QsaMoe."""


def _cg_mode_name(cg_mode: Any) -> str | None:
    if isinstance(cg_mode, str):
        return cg_mode
    return getattr(cg_mode, "name", None)


def _resolve_stream_ptr(stream: Any) -> int:
    if stream is None:
        return 0
    if isinstance(stream, int):
        return stream
    ptr = getattr(stream, "npu_stream", None)
    if ptr is not None:
        return int(ptr)
    ptr = getattr(stream, "cuda_stream", None)
    return int(ptr) if ptr is not None else id(stream)


def _desc_cache_key(desc: Any) -> Any:
    try:
        hash(desc)
        return desc
    except TypeError:
        return id(desc)


def _canonicalize_singleton_strides(tensor: torch.Tensor) -> torch.Tensor:
    """Normalize size-1 axis strides without copying storage (mirrors lightning_indexer.py)."""
    shape = tuple(tensor.shape)
    stride = list(tensor.stride())
    changed = False
    running = 1
    for dim in range(len(shape) - 1, -1, -1):
        if shape[dim] == 1:
            if stride[dim] != running:
                stride[dim] = running
                changed = True
        else:
            running = stride[dim] * shape[dim]
    if not changed:
        return tensor
    return tensor.as_strided(shape, tuple(stride), tensor.storage_offset())


@dataclass(frozen=True)
class Qwen4SparseCacheBinding:
    """Per-layer main QSA KV caches and optional Lightning Indexer side caches."""

    k_cache: torch.Tensor
    v_cache: torch.Tensor
    idx_raw_k_cache: torch.Tensor | None = None
    idx_compressed_k_cache: torch.Tensor | None = None

    def canonicalized(self) -> Qwen4SparseCacheBinding:
        """Canonicalize singleton head-dim strides on side caches with zero storage copies."""
        raw_k = _canonicalize_singleton_strides(self.idx_raw_k_cache) if self.idx_raw_k_cache is not None else None
        cmp_k = (
            _canonicalize_singleton_strides(self.idx_compressed_k_cache)
            if self.idx_compressed_k_cache is not None
            else None
        )
        return Qwen4SparseCacheBinding(
            k_cache=self.k_cache,
            v_cache=self.v_cache,
            idx_raw_k_cache=raw_k,
            idx_compressed_k_cache=cmp_k,
        )


class Qwen4HcStreamPingPongBank:
    """2-slot 512B-aligned HC multi-stream ping-pong buffer bank ([M, C*H] BF16).

    Chains consecutive Qwen4Exp decoder layers with zero inter-layer DataCopy
    across hc_streams in {1, 2, 4} (e.g. C=4 -> [M, 10240] BF16).
    """

    def __init__(
        self,
        *,
        padded_tokens: int,
        hidden_size: int = QWEN4_HIDDEN_SIZE,
        hc_streams: int = QWEN4_HC_STREAMS,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        if hc_streams not in QWEN4_VALID_HC_STREAMS:
            raise ValueError(f"hc_streams must be one of {QWEN4_VALID_HC_STREAMS}, got {hc_streams}")
        if not 1 <= padded_tokens <= QWEN4_MAX_TBATCH_ROWS:
            raise ValueError(f"padded_tokens must be in [1, {QWEN4_MAX_TBATCH_ROWS}], got {padded_tokens}")
        self.padded_tokens = padded_tokens
        self.hidden_size = hidden_size
        self.hc_streams = hc_streams
        self.hyper_hidden_size = hc_streams * hidden_size
        self.device = torch.device(device)
        self.dtype = dtype
        self.slots: tuple[torch.Tensor, torch.Tensor] = (
            aligned_empty((padded_tokens, self.hyper_hidden_size), dtype, self.device),
            aligned_empty((padded_tokens, self.hyper_hidden_size), dtype, self.device),
        )
        self.reset()

    def io_for_position(self, pos: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (x_buf, y_buf) ping-pong views for layer sequence position pos."""
        return self.slots[pos % 2], self.slots[(pos + 1) % 2]

    @property
    def input_slot(self) -> torch.Tensor:
        return self.slots[0]

    def output_slot(self, num_layers: int) -> torch.Tensor:
        return self.slots[num_layers % 2]

    def stage_input(self, hidden_states: torch.Tensor, *, active_tokens: int) -> None:
        """Copy active HC hidden states into slot 0 and zero padded tail rows."""
        if active_tokens > self.padded_tokens:
            raise Qwen4UnsupportedDecode(
                f"active_tokens={active_tokens} exceeds ping-pong padded_tokens={self.padded_tokens}"
            )
        if hidden_states.ndim != 2 or int(hidden_states.shape[1]) != self.hyper_hidden_size:
            raise Qwen4UnsupportedDecode(
                f"hidden_states must be [M, {self.hyper_hidden_size}] for hc_streams={self.hc_streams}, "
                f"got {tuple(hidden_states.shape)}"
            )
        self.slots[0].zero_()
        if active_tokens > 0:
            self.slots[0][:active_tokens].copy_(hidden_states[:active_tokens])

    def reset(self) -> None:
        self.slots[0].zero_()
        self.slots[1].zero_()


@dataclass
class Qwen4MetadataGroupBuffers:
    """Fixed-address metadata and Lightning Indexer staging buffers shared across QSA layers."""

    padded_reqs: int
    tokens_per_req: int
    max_blocks_per_req: int
    block_topk: int
    block_table: torch.Tensor
    slot_mapping: torch.Tensor
    seq_lens: torch.Tensor
    positions: torch.Tensor
    row_valid: torch.Tensor
    idx_raw_block_table: torch.Tensor | None = None
    idx_compressed_slot_mapping: torch.Tensor | None = None
    selected_blocks_in: torch.Tensor | None = None
    last_active_reqs: int = 0

    @property
    def padded_tokens(self) -> int:
        return self.padded_reqs * self.tokens_per_req

    @classmethod
    def allocate(
        cls,
        *,
        padded_reqs: int,
        tokens_per_req: int,
        max_blocks_per_req: int,
        block_topk: int = QWEN4_BLOCK_TOPK,
        allocate_indexer_meta: bool = True,
        allocate_selected_in: bool = False,
        device: torch.device | str = "cpu",
    ) -> Qwen4MetadataGroupBuffers:
        padded_tokens = padded_reqs * tokens_per_req
        if padded_tokens > QWEN4_MAX_TBATCH_ROWS:
            raise ValueError(f"padded_tokens={padded_tokens} exceeds QWEN4_MAX_TBATCH_ROWS={QWEN4_MAX_TBATCH_ROWS}")
        idx_raw_bt = aligned_empty((padded_reqs,), torch.int32, device) if allocate_indexer_meta else None
        idx_cmp_sl = aligned_empty((padded_tokens,), torch.int64, device) if allocate_indexer_meta else None
        sel_in = aligned_empty((padded_tokens, block_topk), torch.int32, device) if allocate_selected_in else None
        bufs = cls(
            padded_reqs=padded_reqs,
            tokens_per_req=tokens_per_req,
            max_blocks_per_req=max_blocks_per_req,
            block_topk=block_topk,
            block_table=aligned_empty((padded_reqs, max_blocks_per_req), torch.int32, device),
            slot_mapping=aligned_empty((padded_tokens,), torch.int64, device),
            seq_lens=aligned_empty((padded_reqs,), torch.int32, device),
            positions=aligned_empty((padded_tokens,), torch.int32, device),
            row_valid=aligned_empty((padded_tokens,), torch.int32, device),
            idx_raw_block_table=idx_raw_bt,
            idx_compressed_slot_mapping=idx_cmp_sl,
            selected_blocks_in=sel_in,
        )
        bufs.set_inactive_rows()
        return bufs

    def set_inactive_rows(self) -> None:
        """Mark every slot inactive so warmup/capture causes zero KV/indexer cache mutation."""
        self.block_table.zero_()
        self.slot_mapping.fill_(-1)
        self.seq_lens.fill_(1)
        self.positions.zero_()
        self.row_valid.zero_()
        if self.idx_raw_block_table is not None:
            self.idx_raw_block_table.zero_()
        if self.idx_compressed_slot_mapping is not None:
            self.idx_compressed_slot_mapping.fill_(-1)
        if self.selected_blocks_in is not None:
            self.selected_blocks_in.fill_(-1)
        self.last_active_reqs = 0

    def stage_step(
        self,
        *,
        block_table: torch.Tensor,
        slot_mapping: torch.Tensor,
        seq_lens: torch.Tensor,
        positions: torch.Tensor,
        active_reqs: int,
        idx_raw_block_table: torch.Tensor | None = None,
        idx_compressed_slot_mapping: torch.Tensor | None = None,
        selected_blocks_in: torch.Tensor | None = None,
    ) -> None:
        """Stage one decode/MTP-verify step in-place without changing buffer addresses."""
        stage_qwen4_pad_partial_metadata(
            block_table=block_table,
            slot_mapping=slot_mapping,
            seq_lens=seq_lens,
            positions=positions,
            active_reqs=active_reqs,
            padded_reqs=self.padded_reqs,
            tokens_per_req=self.tokens_per_req,
            max_blocks_per_req=self.max_blocks_per_req,
            idx_raw_block_table=idx_raw_block_table,
            idx_compressed_slot_mapping=idx_compressed_slot_mapping,
            selected_blocks_in=selected_blocks_in,
            block_topk=self.block_topk,
            out_block_table=self.block_table,
            out_slot_mapping=self.slot_mapping,
            out_seq_lens=self.seq_lens,
            out_positions=self.positions,
            out_row_valid=self.row_valid,
            out_idx_raw_block_table=self.idx_raw_block_table,
            out_idx_compressed_slot_mapping=self.idx_compressed_slot_mapping,
            out_selected_blocks_in=self.selected_blocks_in,
        )
        self.last_active_reqs = active_reqs


@dataclass
class Qwen4LayerGraphBinding:
    """Pinned tensor bindings and optional repeatable executor for one QSA layer in a FULL graph."""

    layer_idx: int
    indexer_mode: int
    x_buf: torch.Tensor
    y_buf: torch.Tensor
    ple_residual: torch.Tensor | None
    selected_blocks_out: torch.Tensor
    route_ids: torch.Tensor
    route_weights: torch.Tensor
    status_view: torch.Tensor
    cache_binding: Qwen4SparseCacheBinding
    cos_sin_cache: torch.Tensor
    meta_buffers: Qwen4MetadataGroupBuffers
    prepared_executor: Any = None


@dataclass
class Qwen4FullGraphPlan:
    """Pinned FULL ACLGraph capture/replay plan for a (padded_reqs, tokens_per_req) bucket."""

    desc: Any
    padded_reqs: int
    tokens_per_req: int
    hc_streams: int
    stream_ptr: int
    hc_bank: Qwen4HcStreamPingPongBank
    meta_buffers: Qwen4MetadataGroupBuffers
    shared_selected_blocks_out: torch.Tensor
    status_slab: torch.Tensor
    ple_buffers: dict[int, torch.Tensor]
    layer_bindings: dict[int, Qwen4LayerGraphBinding]
    layer_order: tuple[int, ...]
    direct_prev_layers: frozenset[int] = field(default_factory=frozenset)
    require_sync_status: bool = False
    replay_count: int = 0
    last_active_reqs: int = 0

    @property
    def padded_tokens(self) -> int:
        return self.padded_reqs * self.tokens_per_req

    @property
    def direct_links(self) -> int:
        """Number of zero-copy HC ping-pong layer-to-layer links (num_layers - 1)."""
        return len(self.direct_prev_layers)

    @property
    def is_single_launch_plan(self) -> bool:
        """True for both T=1 (Key-30) and T>1 MTP verify (Key-31, zero Python unroll)."""
        return self.tokens_per_req >= 1 and self.padded_tokens <= QWEN4_MAX_TBATCH_ROWS

    @property
    def input_tensor(self) -> torch.Tensor:
        return self.hc_bank.input_slot

    @property
    def output_tensor(self) -> torch.Tensor:
        return self.hc_bank.output_slot(len(self.layer_order))

    def set_inactive_capture_rows(self) -> None:
        """Sanitize all dynamic buffers prior to graph warmup/capture (pad_leak == 0.0)."""
        self.meta_buffers.set_inactive_rows()
        self.shared_selected_blocks_out.fill_(-1)
        self.status_slab.fill_(-1)
        self.hc_bank.reset()
        for ple_buf in self.ple_buffers.values():
            ple_buf.zero_()
        self.last_active_reqs = 0

    def reset_status_slab(self) -> None:
        """Device-side reset of the unified [L, 4] status slab without host synchronization."""
        self.status_slab.fill_(-1)

    def check_status_slab(self) -> list[Qwen4StatusDiagnostics]:
        """Decode all layer status words and raise on any non-zero kernel status."""
        results: list[Qwen4StatusDiagnostics] = []
        for idx, layer_idx in enumerate(self.layer_order):
            diag = decode_qwen4_status(self.status_slab[idx])
            diag.raise_if_error(layer_idx=layer_idx)
            results.append(diag)
        return results


class Qwen4DecodeLayerAdapter:
    """Per-layer adapter binding Qwen4Exp static weights and ABI attrs to LightningQwen4QsaMoe."""

    def __init__(
        self,
        *,
        layer_idx: int,
        weights: Qwen4LayerWeights,
        attrs: Qwen4LayerAttrs,
        session: Any,
        has_ple: bool = False,
    ) -> None:
        attrs.validate()
        self.layer_idx = layer_idx
        self.weights = weights
        self.attrs = attrs
        self.session = session
        self.has_ple = has_ple
        self._static_inputs = weights.as_input_dict()

    def _attrs_for_step(
        self,
        *,
        tokens_per_req: int,
        indexer_mode: int | None = None,
    ) -> Qwen4LayerAttrs:
        eff_idx_mode = self.attrs.indexer_mode if indexer_mode is None else indexer_mode
        if tokens_per_req == self.attrs.tokens_per_req and eff_idx_mode == self.attrs.indexer_mode:
            return self.attrs
        return Qwen4LayerAttrs(
            hc_streams=self.attrs.hc_streams,
            hc_lowrank=self.attrs.hc_lowrank,
            indexer_mode=eff_idx_mode,
            num_local_q_heads=self.attrs.num_local_q_heads,
            num_local_kv_heads=self.attrs.num_local_kv_heads,
            head_dim=self.attrs.head_dim,
            rotary_dim=self.attrs.rotary_dim,
            index_n_heads=self.attrs.index_n_heads,
            index_head_dim=self.attrs.index_head_dim,
            compress_ratio=self.attrs.compress_ratio,
            block_topk=self.attrs.block_topk,
            num_routed_experts=self.attrs.num_routed_experts,
            top_k=self.attrs.top_k,
            router_mode=self.attrs.router_mode,
            norm_topk_prob=self.attrs.norm_topk_prob,
            moe_mode=self.attrs.moe_mode,
            tokens_per_req=tokens_per_req,
            reduce_attn_tp=self.attrs.reduce_attn_tp,
            tp_world_size=self.attrs.tp_world_size,
            tp_rank=self.attrs.tp_rank,
            ep_world_size=self.attrs.ep_world_size,
            ep_rank=self.attrs.ep_rank,
            rms_norm_eps=self.attrs.rms_norm_eps,
            qk_norm_eps=self.attrs.qk_norm_eps,
            softmax_scale=self.attrs.softmax_scale,
            routed_scaling_factor=self.attrs.routed_scaling_factor,
            swiglu_limit=self.attrs.swiglu_limit,
            tp_group=self.attrs.tp_group,
            ep_group=self.attrs.ep_group,
            tp_algorithm=self.attrs.tp_algorithm,
            ep_algorithm=self.attrs.ep_algorithm,
        )

    def build_packed_call(
        self,
        *,
        x: torch.Tensor,
        cos_sin_cache: torch.Tensor,
        caches: Qwen4SparseCacheBinding,
        block_table: torch.Tensor,
        slot_mapping: torch.Tensor,
        seq_lens: torch.Tensor,
        positions: torch.Tensor,
        row_valid: torch.Tensor | None,
        y_out: torch.Tensor,
        selected_blocks_out: torch.Tensor,
        route_ids: torch.Tensor,
        route_weights: torch.Tensor,
        status_out: torch.Tensor,
        ple_residual: torch.Tensor | None = None,
        idx_raw_block_table: torch.Tensor | None = None,
        idx_compressed_slot_mapping: torch.Tensor | None = None,
        selected_blocks_in: torch.Tensor | None = None,
        tokens_per_req: int = 1,
        indexer_mode: int | None = None,
    ) -> tuple[list[torch.Tensor | None], list[torch.Tensor], Qwen4LayerAttrs]:
        """Assemble exact 47-input, 5-output, and 31-attr arguments for qwen4_ext."""
        rows = int(x.shape[0])
        step_attrs = self._attrs_for_step(tokens_per_req=tokens_per_req, indexer_mode=indexer_mode)
        if int(x.shape[1]) % step_attrs.hc_streams != 0:
            raise ValueError(f"x width {x.shape[1]} not divisible by hc_streams={step_attrs.hc_streams}")
        hidden_size = int(x.shape[1]) // step_attrs.hc_streams

        canon_caches = caches.canonicalized()
        input_map: dict[str, torch.Tensor | None] = {
            **self._static_inputs,
            "x": x,
            "ple_residual": ple_residual,
            "cos_sin_cache": cos_sin_cache,
            "k_cache": canon_caches.k_cache,
            "v_cache": canon_caches.v_cache,
            "block_table": block_table,
            "slot_mapping": slot_mapping,
            "seq_lens": seq_lens,
            "positions": positions,
            "idx_raw_k_cache": canon_caches.idx_raw_k_cache,
            "idx_raw_block_table": idx_raw_block_table,
            "idx_compressed_k_cache": canon_caches.idx_compressed_k_cache,
            "idx_compressed_slot_mapping": idx_compressed_slot_mapping,
            "selected_blocks_in": selected_blocks_in,
            "row_valid": row_valid,
        }
        output_map: dict[str, torch.Tensor | None] = {
            "y": y_out,
            "selected_blocks_out": selected_blocks_out,
            "route_ids": route_ids,
            "route_weights": route_weights,
            "status_out": status_out,
        }
        inputs = pack_qwen4_inputs(
            input_map,
            hc_streams=step_attrs.hc_streams,
            indexer_mode=step_attrs.indexer_mode,
        )
        outputs = pack_qwen4_outputs(
            output_map,
            rows=rows,
            hidden_size=hidden_size,
            hc_streams=step_attrs.hc_streams,
            block_topk=step_attrs.block_topk,
            top_k=step_attrs.top_k,
        )
        return inputs, outputs, step_attrs

    def forward_eager(
        self,
        *,
        x: torch.Tensor,
        cos_sin_cache: torch.Tensor,
        caches: Qwen4SparseCacheBinding,
        block_table: torch.Tensor,
        slot_mapping: torch.Tensor,
        seq_lens: torch.Tensor,
        positions: torch.Tensor,
        row_valid: torch.Tensor | None = None,
        ple_residual: torch.Tensor | None = None,
        idx_raw_block_table: torch.Tensor | None = None,
        idx_compressed_slot_mapping: torch.Tensor | None = None,
        selected_blocks_in: torch.Tensor | None = None,
        selected_blocks_out: torch.Tensor | None = None,
        tokens_per_req: int = 1,
        indexer_mode: int | None = None,
        check_status: bool = False,
    ) -> dict[str, torch.Tensor]:
        """Run one layer eagerly through LightningQwen4QsaMoe."""
        rows, hyper_hidden = int(x.shape[0]), int(x.shape[1])
        y_out = aligned_empty((rows, hyper_hidden), torch.bfloat16, x.device)
        sel_out = (
            selected_blocks_out
            if selected_blocks_out is not None
            else aligned_empty((rows, self.attrs.block_topk), torch.int32, x.device)
        )
        sel_out.fill_(-1)
        route_ids = aligned_empty((rows, self.attrs.top_k), torch.int32, x.device)
        route_weights = aligned_empty((rows, self.attrs.top_k), torch.float32, x.device)
        status_out = aligned_empty((QWEN4_STATUS_WORDS,), torch.int32, x.device)
        status_out.fill_(-1)

        inputs, outputs, step_attrs = self.build_packed_call(
            x=x,
            cos_sin_cache=cos_sin_cache,
            caches=caches,
            block_table=block_table,
            slot_mapping=slot_mapping,
            seq_lens=seq_lens,
            positions=positions,
            row_valid=row_valid,
            ple_residual=ple_residual,
            idx_raw_block_table=idx_raw_block_table,
            idx_compressed_slot_mapping=idx_compressed_slot_mapping,
            selected_blocks_in=selected_blocks_in,
            y_out=y_out,
            selected_blocks_out=sel_out,
            route_ids=route_ids,
            route_weights=route_weights,
            status_out=status_out,
            tokens_per_req=tokens_per_req,
            indexer_mode=indexer_mode,
        )
        self.session.execute_out(inputs, outputs, step_attrs)
        if check_status:
            decode_qwen4_status(status_out).raise_if_error(layer_idx=self.layer_idx)
        return {
            "y": outputs[0],
            "selected_blocks_out": outputs[1],
            "route_ids": outputs[2],
            "route_weights": outputs[3],
            "status_out": outputs[4],
        }

    def execute_bound(self, binding: Qwen4LayerGraphBinding) -> torch.Tensor:
        """Execute a pinned FULL-graph layer binding (repeatable executor or direct out call)."""
        if binding.prepared_executor is not None:
            binding.prepared_executor.run()
            return binding.y_buf
        inputs, outputs, step_attrs = self.build_packed_call(
            x=binding.x_buf,
            cos_sin_cache=binding.cos_sin_cache,
            caches=binding.cache_binding,
            block_table=binding.meta_buffers.block_table,
            slot_mapping=binding.meta_buffers.slot_mapping,
            seq_lens=binding.meta_buffers.seq_lens,
            positions=binding.meta_buffers.positions,
            row_valid=binding.meta_buffers.row_valid,
            ple_residual=binding.ple_residual,
            idx_raw_block_table=binding.meta_buffers.idx_raw_block_table,
            idx_compressed_slot_mapping=binding.meta_buffers.idx_compressed_slot_mapping,
            selected_blocks_in=binding.meta_buffers.selected_blocks_in,
            y_out=binding.y_buf,
            selected_blocks_out=binding.selected_blocks_out,
            route_ids=binding.route_ids,
            route_weights=binding.route_weights,
            status_out=binding.status_view,
            tokens_per_req=binding.meta_buffers.tokens_per_req,
            indexer_mode=binding.indexer_mode,
        )
        self.session.execute_out(inputs, outputs, step_attrs)
        return binding.y_buf


@dataclass(frozen=True)
class Qwen4PreflightDecision:
    """Result of step-level decode admission across all Qwen4 QSA+MoE layers."""

    use_mega_kernel: bool
    reason: str
    tiling_key: int | None = None


class Qwen4StepDecodeCoordinator:
    """Coordinates step preflight (including G99 eager T>1 deferral) and eager multi-layer execution."""

    def __init__(
        self,
        *,
        adapters: Sequence[Qwen4DecodeLayerAdapter],
        enable_mtp_tbatch: bool = True,
        require_sync_status: bool = False,
        share_selected_blocks_buffer: bool = True,
    ) -> None:
        if not adapters:
            raise ValueError("Qwen4StepDecodeCoordinator requires at least one layer adapter")
        self.adapters = tuple(adapters)
        self.adapters_by_idx = {a.layer_idx: a for a in self.adapters}
        self.enable_mtp_tbatch = enable_mtp_tbatch
        self.require_sync_status = require_sync_status
        self.share_selected_blocks_buffer = share_selected_blocks_buffer

    def preflight_all_layers(
        self,
        execution_mode: str,
        *,
        batch_size: int,
        tokens_per_req: int = 1,
        is_pure_decode: bool = True,
        use_pcp: bool = False,
    ) -> Qwen4PreflightDecision:
        """Admit or defer a decode/MTP-verify step before dispatching to LightningQwen4QsaMoe."""
        if not is_pure_decode:
            return Qwen4PreflightDecision(use_mega_kernel=False, reason="non_decode_step")
        if use_pcp:
            return Qwen4PreflightDecision(use_mega_kernel=False, reason="pcp_uses_native_qsa")
        if batch_size < 1 or tokens_per_req < 1:
            return Qwen4PreflightDecision(use_mega_kernel=False, reason="invalid_step_geometry")
        # G99: vLLM v0.36.0 warmup_kernels executes dummy T>1 batches in eager mode.
        # Defer eager T>1 to native eager so dummy warmup never perturbs graph replay state.
        if execution_mode == "eager" and tokens_per_req > 1:
            return Qwen4PreflightDecision(use_mega_kernel=False, reason="defer_eager_tbatch_warmup")
        if tokens_per_req > 1 and not self.enable_mtp_tbatch:
            return Qwen4PreflightDecision(use_mega_kernel=False, reason="mtp_tbatch_disabled")
        padded_tokens = batch_size * tokens_per_req
        if padded_tokens > QWEN4_MAX_TBATCH_ROWS:
            return Qwen4PreflightDecision(use_mega_kernel=False, reason="exceeds_max_tbatch_rows")

        first = self.adapters[0]
        step_attrs = first._attrs_for_step(tokens_per_req=tokens_per_req)
        tiling_key = step_attrs.select_tiling_key(padded_tokens, exp_int8=first.weights.exp_is_int8)
        return Qwen4PreflightDecision(use_mega_kernel=True, reason="admitted", tiling_key=tiling_key)

    def run_layers_eager(
        self,
        hidden_states: torch.Tensor,
        *,
        cos_sin_cache: torch.Tensor,
        cache_bindings: Mapping[int, Qwen4SparseCacheBinding],
        block_table: torch.Tensor,
        slot_mapping: torch.Tensor,
        seq_lens: torch.Tensor,
        positions: torch.Tensor,
        active_reqs: int | None = None,
        tokens_per_req: int = 1,
        idx_raw_block_table: torch.Tensor | None = None,
        idx_compressed_slot_mapping: torch.Tensor | None = None,
        selected_blocks_in: torch.Tensor | None = None,
        ple_residuals: Mapping[int, torch.Tensor] | None = None,
        indexer_mode: int | None = None,
    ) -> tuple[torch.Tensor, list[dict[str, torch.Tensor]]]:
        """Run all registered QSA+MoE layers sequentially with pad_partial staging."""
        padded_tokens = int(hidden_states.shape[0])
        if padded_tokens % tokens_per_req != 0:
            raise ValueError(f"hidden_states rows {padded_tokens} not divisible by tokens_per_req={tokens_per_req}")
        padded_reqs = padded_tokens // tokens_per_req
        eff_active = padded_reqs if active_reqs is None else active_reqs
        block_topk = self.adapters[0].attrs.block_topk
        staged = stage_qwen4_pad_partial_metadata(
            block_table=block_table,
            slot_mapping=slot_mapping,
            seq_lens=seq_lens,
            positions=positions,
            active_reqs=eff_active,
            padded_reqs=padded_reqs,
            tokens_per_req=tokens_per_req,
            idx_raw_block_table=idx_raw_block_table,
            idx_compressed_slot_mapping=idx_compressed_slot_mapping,
            selected_blocks_in=selected_blocks_in,
            block_topk=block_topk,
        )
        shared_sel_out = (
            aligned_empty((padded_tokens, block_topk), torch.int32, hidden_states.device)
            if self.share_selected_blocks_buffer
            else None
        )

        cur = hidden_states.contiguous()
        layer_outputs: list[dict[str, torch.Tensor]] = []
        for adapter in self.adapters:
            idx = adapter.layer_idx
            ple = ple_residuals.get(idx) if ple_residuals is not None else None
            out = adapter.forward_eager(
                x=cur,
                cos_sin_cache=cos_sin_cache,
                caches=cache_bindings[idx],
                block_table=staged["block_table"],  # type: ignore[arg-type]
                slot_mapping=staged["slot_mapping"],  # type: ignore[arg-type]
                seq_lens=staged["seq_lens"],  # type: ignore[arg-type]
                positions=staged["positions"],  # type: ignore[arg-type]
                row_valid=staged["row_valid"],
                ple_residual=ple,
                idx_raw_block_table=staged["idx_raw_block_table"],
                idx_compressed_slot_mapping=staged["idx_compressed_slot_mapping"],
                selected_blocks_in=staged["selected_blocks_in"],
                selected_blocks_out=shared_sel_out,
                tokens_per_req=tokens_per_req,
                indexer_mode=indexer_mode,
                check_status=self.require_sync_status,
            )
            cur = out["y"]
            layer_outputs.append(out)
        return cur, layer_outputs


class Qwen4MegaKernelGraphController:
    """FULL ACLGraph capture/replay controller for Qwen4Exp LightningQwen4QsaMoe.

    Features:
      - Zero-Python-unroll capture for both T=1 (Key-30) and T>1 (Key-31 MTP verify).
      - HC multi-stream 2-slot ping-pong bank (C in {1, 2, 4}) achieving direct_links = L - 1.
      - Single 1-pass Qwen4MetadataGroupBuffers (main QSA + Lightning Indexer sparse staging)
        and shared selected_blocks_out buffer (mirrors topk_buffer.py).
      - Unified status_slab [L, 4] strictly obeying G97 (no implicit dp_size==1 D2H sync).
      - G99 v0.36.0 single-arg create_forward_fn(desc) wrapper compatibility.
    """

    def __init__(
        self,
        *,
        coordinator: Qwen4StepDecodeCoordinator,
        max_rows: int = QWEN4_MAX_TBATCH_ROWS,
        max_blocks_per_req: int = 64,
        hidden_size: int = QWEN4_HIDDEN_SIZE,
        hc_streams: int = QWEN4_HC_STREAMS,
        device: torch.device | str = "cpu",
        require_sync_status: bool = False,
        use_repeatable_executors: bool = True,
    ) -> None:
        if hc_streams not in QWEN4_VALID_HC_STREAMS:
            raise ValueError(f"hc_streams must be one of {QWEN4_VALID_HC_STREAMS}, got {hc_streams}")
        self.coordinator = coordinator
        self.max_rows = max_rows
        self.max_blocks_per_req = max_blocks_per_req
        self.hidden_size = hidden_size
        self.hc_streams = hc_streams
        self.device = torch.device(device)
        self.require_sync_status = require_sync_status
        self.use_repeatable_executors = use_repeatable_executors
        self._plans: dict[Any, Qwen4FullGraphPlan] = {}
        self._active_capture_plan: contextvars.ContextVar[Qwen4FullGraphPlan | None] = contextvars.ContextVar(
            "qwen4_active_capture_plan", default=None
        )
        self._shared_workspace: torch.Tensor | None = None

    @property
    def plans(self) -> Mapping[Any, Qwen4FullGraphPlan]:
        return self._plans

    @property
    def active_capture_plan(self) -> Qwen4FullGraphPlan | None:
        return self._active_capture_plan.get()

    def _resolve_desc_geometry(self, desc: Any) -> tuple[int, int]:
        """Extract (padded_reqs, tokens_per_req) from a vLLM-Ascend graph descriptor."""
        tokens_per_req = int(getattr(desc, "tokens_per_req", 1) or 1)
        num_tokens = getattr(desc, "num_tokens", None)
        if num_tokens is None:
            num_tokens = getattr(desc, "padded_tokens", None)
        if num_tokens is None:
            num_reqs = int(getattr(desc, "num_reqs", getattr(desc, "padded_rows", 1)))
            return num_reqs, tokens_per_req
        num_tokens_int = int(num_tokens)
        if num_tokens_int % tokens_per_req != 0:
            raise Qwen4UnsupportedDecode(
                f"graph descriptor num_tokens={num_tokens_int} not divisible by tokens_per_req={tokens_per_req}"
            )
        return num_tokens_int // tokens_per_req, tokens_per_req

    def prepare_capture_plan(
        self,
        desc: Any,
        stream: Any = None,
        *,
        cache_bindings: Mapping[int, Qwen4SparseCacheBinding],
        cos_sin_cache: torch.Tensor,
        max_blocks_per_req: int | None = None,
        indexer_mode_override: int | None = None,
    ) -> Qwen4FullGraphPlan:
        """Allocate pinned HC ping-pong buffers, shared metadata, and layer bindings for a bucket."""
        padded_reqs, tokens_per_req = self._resolve_desc_geometry(desc)
        padded_tokens = padded_reqs * tokens_per_req
        if padded_tokens > self.max_rows:
            raise Qwen4UnsupportedDecode(f"padded_tokens={padded_tokens} exceeds controller max_rows={self.max_rows}")

        eff_max_blocks = self.max_blocks_per_req if max_blocks_per_req is None else int(max_blocks_per_req)
        stream_ptr = _resolve_stream_ptr(stream)
        adapters = self.coordinator.adapters
        block_topk = adapters[0].attrs.block_topk
        eff_modes = [
            adapter.attrs.indexer_mode if indexer_mode_override is None else indexer_mode_override
            for adapter in adapters
        ]
        needs_indexer_meta = any(mode == 1 for mode in eff_modes)
        needs_selected_in = any(mode == 2 for mode in eff_modes)

        # 2-slot HC multi-stream ping-pong bank chains all L layers with L-1 zero-copy links.
        hc_bank = Qwen4HcStreamPingPongBank(
            padded_tokens=padded_tokens,
            hidden_size=self.hidden_size,
            hc_streams=self.hc_streams,
            device=self.device,
        )
        meta_buffers = Qwen4MetadataGroupBuffers.allocate(
            padded_reqs=padded_reqs,
            tokens_per_req=tokens_per_req,
            max_blocks_per_req=eff_max_blocks,
            block_topk=block_topk,
            allocate_indexer_meta=needs_indexer_meta,
            allocate_selected_in=needs_selected_in,
            device=self.device,
        )
        shared_sel_out = aligned_empty((padded_tokens, block_topk), torch.int32, self.device)
        shared_sel_out.fill_(-1)

        status_slab = aligned_empty((len(adapters), QWEN4_STATUS_WORDS), torch.int32, self.device)
        status_slab.fill_(-1)

        ple_buffers: dict[int, torch.Tensor] = {}
        layer_bindings: dict[int, Qwen4LayerGraphBinding] = {}
        layer_order: list[int] = []
        direct_prev: set[int] = set()

        for pos, adapter in enumerate(adapters):
            layer_idx = adapter.layer_idx
            layer_order.append(layer_idx)
            x_buf, y_buf = hc_bank.io_for_position(pos)
            if pos > 0:
                direct_prev.add(layer_idx)

            ple_buf: torch.Tensor | None = None
            if adapter.has_ple:
                ple_buf = aligned_empty((padded_tokens, self.hidden_size), torch.bfloat16, self.device)
                ple_buf.zero_()
                ple_buffers[layer_idx] = ple_buf

            layer_mode = eff_modes[pos]
            canon_cache = cache_bindings[layer_idx].canonicalized()
            sel_out = (
                shared_sel_out
                if self.coordinator.share_selected_blocks_buffer
                else aligned_empty((padded_tokens, adapter.attrs.block_topk), torch.int32, self.device)
            )
            route_ids = aligned_empty((padded_tokens, adapter.attrs.top_k), torch.int32, self.device)
            route_weights = aligned_empty((padded_tokens, adapter.attrs.top_k), torch.float32, self.device)
            status_view = status_slab[pos]

            prepared_exec = None
            if self.use_repeatable_executors and getattr(adapter.session, "supports_repeatable", False):
                inputs, outputs, step_attrs = adapter.build_packed_call(
                    x=x_buf,
                    cos_sin_cache=cos_sin_cache,
                    caches=canon_cache,
                    block_table=meta_buffers.block_table,
                    slot_mapping=meta_buffers.slot_mapping,
                    seq_lens=meta_buffers.seq_lens,
                    positions=meta_buffers.positions,
                    row_valid=meta_buffers.row_valid,
                    ple_residual=ple_buf,
                    idx_raw_block_table=meta_buffers.idx_raw_block_table,
                    idx_compressed_slot_mapping=meta_buffers.idx_compressed_slot_mapping,
                    selected_blocks_in=meta_buffers.selected_blocks_in,
                    y_out=y_buf,
                    selected_blocks_out=sel_out,
                    route_ids=route_ids,
                    route_weights=route_weights,
                    status_out=status_view,
                    tokens_per_req=tokens_per_req,
                    indexer_mode=layer_mode,
                )
                prepared_exec = adapter.session.prepare(
                    inputs, outputs, step_attrs, shared_workspace=self._shared_workspace
                )
                if self._shared_workspace is None and prepared_exec is not None:
                    ws_fn = getattr(prepared_exec, "workspace", None)
                    if callable(ws_fn):
                        self._shared_workspace = ws_fn()

            layer_bindings[layer_idx] = Qwen4LayerGraphBinding(
                layer_idx=layer_idx,
                indexer_mode=layer_mode,
                x_buf=x_buf,
                y_buf=y_buf,
                ple_residual=ple_buf,
                selected_blocks_out=sel_out,
                route_ids=route_ids,
                route_weights=route_weights,
                status_view=status_view,
                cache_binding=canon_cache,
                cos_sin_cache=cos_sin_cache,
                meta_buffers=meta_buffers,
                prepared_executor=prepared_exec,
            )

        plan = Qwen4FullGraphPlan(
            desc=desc,
            padded_reqs=padded_reqs,
            tokens_per_req=tokens_per_req,
            hc_streams=self.hc_streams,
            stream_ptr=stream_ptr,
            hc_bank=hc_bank,
            meta_buffers=meta_buffers,
            shared_selected_blocks_out=shared_sel_out,
            status_slab=status_slab,
            ple_buffers=ple_buffers,
            layer_bindings=layer_bindings,
            layer_order=tuple(layer_order),
            direct_prev_layers=frozenset(direct_prev),
            require_sync_status=self.require_sync_status,
        )
        plan.set_inactive_capture_rows()
        self._plans[_desc_cache_key(desc)] = plan
        return plan

    def wrap_create_forward_fn(
        self,
        create_forward_fn: Callable[..., Callable[..., Any]],
        *,
        cache_bindings: Mapping[int, Qwen4SparseCacheBinding],
        cos_sin_cache: torch.Tensor,
        stream_provider: Callable[[Any], Any] | None = None,
    ) -> Callable[..., Callable[..., Any]]:
        """Wrap vLLM-Ascend create_forward_fn with G99 v0.36.0 single-arg compatibility.

        Supports both v0.36.0 ``create_forward_fn(desc)`` and legacy
        ``create_forward_fn(desc, warmup)`` signatures without breaking capture.
        """
        controller = self

        def wrapped_factory(desc: Any, *factory_args: Any, **factory_kwargs: Any) -> Callable[..., Any]:
            forward_fn = create_forward_fn(desc, *factory_args, **factory_kwargs)
            desc_key = _desc_cache_key(desc)
            if factory_args:
                warmup = bool(factory_args[0])
            elif "warmup" in factory_kwargs:
                warmup = bool(factory_kwargs["warmup"])
            else:
                # G99: v0.36.0 calls create_forward_fn(desc) without an explicit warmup arg.
                warmup = desc_key not in controller._plans

            plan: Qwen4FullGraphPlan | None = None
            if _cg_mode_name(getattr(desc, "cg_mode", None)) == "FULL":
                if warmup or desc_key not in controller._plans:
                    stream = stream_provider(desc) if stream_provider is not None else None
                    plan = controller.prepare_capture_plan(
                        desc,
                        stream,
                        cache_bindings=cache_bindings,
                        cos_sin_cache=cos_sin_cache,
                    )
                else:
                    plan = controller._plans[desc_key]
                    plan.set_inactive_capture_rows()

            def wrapped_forward_fn(*fn_args: Any, **fn_kwargs: Any) -> Any:
                token = controller._active_capture_plan.set(plan)
                try:
                    return forward_fn(*fn_args, **fn_kwargs)
                finally:
                    controller._active_capture_plan.reset(token)

            return wrapped_forward_fn

        return wrapped_factory

    def stage_replay_step(
        self,
        plan: Qwen4FullGraphPlan,
        hidden_states: torch.Tensor,
        *,
        block_table: torch.Tensor,
        slot_mapping: torch.Tensor,
        seq_lens: torch.Tensor,
        positions: torch.Tensor,
        active_reqs: int,
        idx_raw_block_table: torch.Tensor | None = None,
        idx_compressed_slot_mapping: torch.Tensor | None = None,
        selected_blocks_in: torch.Tensor | None = None,
        ple_residuals: Mapping[int, torch.Tensor] | None = None,
    ) -> None:
        """Stage input HC hidden states, optional PLE residuals, and 1-pass metadata into a plan."""
        active_tokens = active_reqs * plan.tokens_per_req
        plan.hc_bank.stage_input(hidden_states, active_tokens=active_tokens)
        plan.meta_buffers.stage_step(
            block_table=block_table,
            slot_mapping=slot_mapping,
            seq_lens=seq_lens,
            positions=positions,
            active_reqs=active_reqs,
            idx_raw_block_table=idx_raw_block_table,
            idx_compressed_slot_mapping=idx_compressed_slot_mapping,
            selected_blocks_in=selected_blocks_in,
        )
        for layer_idx, ple_buf in plan.ple_buffers.items():
            ple_buf.zero_()
            if ple_residuals is not None and layer_idx in ple_residuals and active_tokens > 0:
                ple_buf[:active_tokens].copy_(ple_residuals[layer_idx][:active_tokens])
        plan.shared_selected_blocks_out.fill_(-1)
        plan.reset_status_slab()
        plan.last_active_reqs = active_reqs

    def replay_plan(self, plan: Qwen4FullGraphPlan) -> torch.Tensor:
        """Execute all bound layers in 1 pass using zero-copy HC ping-pong buffers."""
        for layer_idx in plan.layer_order:
            adapter = self.coordinator.adapters_by_idx[layer_idx]
            binding = plan.layer_bindings[layer_idx]
            adapter.execute_bound(binding)
        plan.replay_count += 1
        # G97: Never force per-step D2H status sync under --async-scheduling unless opted in.
        if plan.require_sync_status:
            plan.check_status_slab()
        return plan.output_tensor

    def close(self) -> None:
        """Release any repeatable executors owned by cached FULL graph plans."""
        for plan in self._plans.values():
            for binding in plan.layer_bindings.values():
                if binding.prepared_executor is not None:
                    close_fn = getattr(binding.prepared_executor, "close", None)
                    if callable(close_fn):
                        close_fn()
                    binding.prepared_executor = None
        self._plans.clear()
        self._shared_workspace = None
