# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""DeepSeek-V4 / V4.1-Flash LightningDeepSeekMlaMoe adapter, coordinator, and FULL ACLGraph controller.

Provides:
  - 1-pass shared metadata staging (DeepSeekV4MetadataGroupBuffers) with pad_partial -1
    slot clamping on both main KV and Indexer K slot mappings.
  - Zero-Python-unroll FULL ACLGraph plans (DeepSeekV4FullGraphPlan) for Key-30 (T=1) and
    Key-31 (T>1 MTP verify) with 2-slot ping-pong act_bank (direct_links = num_layers - 1),
    optional IndexCache topk_indices_out buffer, and unified [L, 4] status_slab (G97).
  - vLLM v0.36.0 G99 guardrails: single-arg create_forward_fn(desc) compatibility and
    eager T>1 warmup deferral in DeepSeekV4StepDecodeCoordinator.preflight_all_layers.
"""

from __future__ import annotations

import contextvars
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import torch

from vllm_ascend.models.deepseek_v4.mega_kernel_abi import (
    DSV4_HC_MULT,
    DSV4_HIDDEN_SIZE,
    DSV4_MAX_TBATCH_ROWS,
    DSV4_STATUS_WORDS,
    DeepSeekV4LayerAttrs,
    DeepSeekV4StatusDiagnostics,
    aligned_empty,
    decode_dsv4_status,
    make_dummy_topk_indices_out,
    pack_dsv4_inputs,
    pack_dsv4_outputs,
    stage_pad_partial_metadata,
)
from vllm_ascend.models.deepseek_v4.mega_kernel_weights import DeepSeekV4LayerWeights

try:
    from vllm.logger import logger
except ImportError:
    import logging

    logger = logging.getLogger("vllm")


class DeepSeekV4UnsupportedDecode(RuntimeError):
    """Raised when a runtime decode step cannot run through LightningDeepSeekMlaMoe."""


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


@dataclass
class DeepSeekV4MetadataGroupBuffers:
    """Fixed-address metadata staging buffers shared across all DeepSeek-V4 layers in a bucket."""

    padded_reqs: int
    tokens_per_req: int
    max_blocks_per_req: int
    block_table: torch.Tensor
    slot_mapping: torch.Tensor
    seq_lens: torch.Tensor
    positions: torch.Tensor
    row_valid: torch.Tensor
    idx_block_table: torch.Tensor | None = None
    idx_slot_mapping: torch.Tensor | None = None
    max_idx_blocks_per_req: int = 0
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
        device: torch.device | str,
        allocate_indexer_metadata: bool = True,
        max_idx_blocks_per_req: int | None = None,
    ) -> DeepSeekV4MetadataGroupBuffers:
        padded_tokens = padded_reqs * tokens_per_req
        if padded_tokens > DSV4_MAX_TBATCH_ROWS:
            raise ValueError(f"padded_tokens={padded_tokens} exceeds DSV4_MAX_TBATCH_ROWS={DSV4_MAX_TBATCH_ROWS}")
        eff_idx_blocks = max_blocks_per_req if max_idx_blocks_per_req is None else int(max_idx_blocks_per_req)
        idx_bt = (
            aligned_empty((padded_reqs, eff_idx_blocks), torch.int32, device) if allocate_indexer_metadata else None
        )
        idx_sl = aligned_empty((padded_tokens,), torch.int64, device) if allocate_indexer_metadata else None
        bufs = cls(
            padded_reqs=padded_reqs,
            tokens_per_req=tokens_per_req,
            max_blocks_per_req=max_blocks_per_req,
            block_table=aligned_empty((padded_reqs, max_blocks_per_req), torch.int32, device),
            slot_mapping=aligned_empty((padded_tokens,), torch.int64, device),
            seq_lens=aligned_empty((padded_reqs,), torch.int32, device),
            positions=aligned_empty((padded_tokens,), torch.int32, device),
            row_valid=aligned_empty((padded_tokens,), torch.int32, device),
            idx_block_table=idx_bt,
            idx_slot_mapping=idx_sl,
            max_idx_blocks_per_req=eff_idx_blocks if allocate_indexer_metadata else 0,
        )
        bufs.set_inactive_rows()
        return bufs

    def set_inactive_rows(self) -> None:
        """Mark every slot inactive so warmup/capture causes zero KV or Indexer cache mutation."""
        self.block_table.zero_()
        self.slot_mapping.fill_(-1)
        self.seq_lens.fill_(1)
        self.positions.zero_()
        self.row_valid.zero_()
        if self.idx_block_table is not None:
            self.idx_block_table.zero_()
        if self.idx_slot_mapping is not None:
            self.idx_slot_mapping.fill_(-1)
        self.last_active_reqs = 0

    def stage_step(
        self,
        *,
        block_table: torch.Tensor,
        slot_mapping: torch.Tensor,
        seq_lens: torch.Tensor,
        positions: torch.Tensor,
        active_reqs: int,
        idx_block_table: torch.Tensor | None = None,
        idx_slot_mapping: torch.Tensor | None = None,
    ) -> None:
        """Stage one decode/MTP-verify step in-place without changing buffer addresses."""
        eff_idx_bt = (
            idx_block_table
            if idx_block_table is not None
            else (block_table if self.idx_block_table is not None else None)
        )
        eff_idx_sl = (
            idx_slot_mapping
            if idx_slot_mapping is not None
            else (slot_mapping if self.idx_slot_mapping is not None else None)
        )
        stage_pad_partial_metadata(
            block_table=block_table,
            slot_mapping=slot_mapping,
            seq_lens=seq_lens,
            positions=positions,
            active_reqs=active_reqs,
            padded_reqs=self.padded_reqs,
            tokens_per_req=self.tokens_per_req,
            max_blocks_per_req=self.max_blocks_per_req,
            idx_block_table=eff_idx_bt,
            idx_slot_mapping=eff_idx_sl,
            max_idx_blocks_per_req=self.max_idx_blocks_per_req if self.idx_block_table is not None else None,
            out_block_table=self.block_table,
            out_slot_mapping=self.slot_mapping,
            out_seq_lens=self.seq_lens,
            out_positions=self.positions,
            out_row_valid=self.row_valid,
            out_idx_block_table=self.idx_block_table,
            out_idx_slot_mapping=self.idx_slot_mapping,
        )
        self.last_active_reqs = active_reqs


@dataclass
class DeepSeekV4LayerGraphBinding:
    """Pinned tensor bindings and optional repeatable executor for one layer in a FULL graph."""

    layer_idx: int
    enable_mhc: int
    enable_indexer: int
    x_buf: torch.Tensor
    y_buf: torch.Tensor
    topk_indices_out: torch.Tensor
    route_ids: torch.Tensor
    route_weights: torch.Tensor
    status_view: torch.Tensor
    kv_cache: torch.Tensor
    idx_k_cache: torch.Tensor | None
    cos_sin_cache: torch.Tensor
    meta_buffers: DeepSeekV4MetadataGroupBuffers
    export_topk_indices: bool
    prepared_executor: Any = None


@dataclass
class DeepSeekV4FullGraphPlan:
    """Pinned FULL ACLGraph capture/replay plan for a (padded_reqs, tokens_per_req) bucket."""

    desc: Any
    padded_reqs: int
    tokens_per_req: int
    stream_ptr: int
    act_bank: tuple[torch.Tensor, torch.Tensor]
    meta_buffers: DeepSeekV4MetadataGroupBuffers
    topk_indices_buf: torch.Tensor | None
    dummy_topk_out: torch.Tensor
    status_slab: torch.Tensor
    layer_bindings: dict[int, DeepSeekV4LayerGraphBinding]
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
        """Number of zero-copy layer-to-layer ping-pong links (num_layers - 1)."""
        return len(self.direct_prev_layers)

    @property
    def is_single_launch_plan(self) -> bool:
        """True for both T=1 (Key-30) and T>1 MTP verify (Key-31, zero Python unroll)."""
        return self.tokens_per_req >= 1 and self.padded_tokens <= DSV4_MAX_TBATCH_ROWS

    @property
    def input_tensor(self) -> torch.Tensor:
        return self.act_bank[0]

    @property
    def output_tensor(self) -> torch.Tensor:
        return self.act_bank[len(self.layer_order) % 2]

    def set_inactive_capture_rows(self) -> None:
        """Sanitize all dynamic buffers prior to graph warmup/capture (pad_leak == 0.0)."""
        self.meta_buffers.set_inactive_rows()
        if self.topk_indices_buf is not None:
            self.topk_indices_buf.fill_(-1)
        self.status_slab.fill_(-1)
        self.act_bank[0].zero_()
        self.act_bank[1].zero_()
        self.last_active_reqs = 0

    def reset_status_slab(self) -> None:
        """Device-side reset of the unified [L, 4] status slab without host synchronization."""
        self.status_slab.fill_(-1)

    def check_status_slab(self) -> list[DeepSeekV4StatusDiagnostics]:
        """Decode all layer status words and raise on any non-zero kernel status."""
        results: list[DeepSeekV4StatusDiagnostics] = []
        for idx, layer_idx in enumerate(self.layer_order):
            diag = decode_dsv4_status(self.status_slab[idx])
            diag.raise_if_error(layer_idx=layer_idx)
            results.append(diag)
        return results


class DeepSeekV4DecodeLayerAdapter:
    """Per-layer adapter binding DeepSeek-V4 / V4.1 static weights and attrs to LightningDeepSeekMlaMoe."""

    def __init__(
        self,
        *,
        layer_idx: int,
        weights: DeepSeekV4LayerWeights,
        attrs: DeepSeekV4LayerAttrs,
        session: Any,
        export_topk_indices: bool = False,
        kv_source_layer: int | None = None,
        index_source_layer: int | None = None,
    ) -> None:
        attrs.validate()
        self.layer_idx = layer_idx
        self.weights = weights
        self.attrs = attrs
        self.session = session
        self.export_topk_indices = export_topk_indices
        self.kv_source_layer = kv_source_layer
        self.index_source_layer = index_source_layer
        self._static_inputs = weights.as_input_dict()

    def _attrs_for_tokens_per_req(self, tokens_per_req: int) -> DeepSeekV4LayerAttrs:
        if tokens_per_req == self.attrs.tokens_per_req:
            return self.attrs
        return DeepSeekV4LayerAttrs(
            enable_mhc=self.attrs.enable_mhc,
            hc_mult=self.attrs.hc_mult,
            sinkhorn_iters=self.attrs.sinkhorn_iters,
            num_local_heads=self.attrs.num_local_heads,
            q_lora_rank=self.attrs.q_lora_rank,
            kv_lora_rank=self.attrs.kv_lora_rank,
            qk_nope_head_dim=self.attrs.qk_nope_head_dim,
            qk_rope_head_dim=self.attrs.qk_rope_head_dim,
            v_head_dim=self.attrs.v_head_dim,
            rope_mode=self.attrs.rope_mode,
            enable_indexer=self.attrs.enable_indexer,
            index_n_heads=self.attrs.index_n_heads,
            index_head_dim=self.attrs.index_head_dim,
            index_kpool=self.attrs.index_kpool,
            index_topk=self.attrs.index_topk,
            window_size=self.attrs.window_size,
            num_routed_experts=self.attrs.num_routed_experts,
            top_k=self.attrs.top_k,
            router_num_groups=self.attrs.router_num_groups,
            router_topk_groups=self.attrs.router_topk_groups,
            norm_topk_prob=self.attrs.norm_topk_prob,
            moe_mode=self.attrs.moe_mode,
            tokens_per_req=tokens_per_req,
            reduce_attn_tp=self.attrs.reduce_attn_tp,
            tp_world_size=self.attrs.tp_world_size,
            tp_rank=self.attrs.tp_rank,
            ep_world_size=self.attrs.ep_world_size,
            ep_rank=self.attrs.ep_rank,
            rms_norm_eps=self.attrs.rms_norm_eps,
            hc_eps=self.attrs.hc_eps,
            mhc_post_mult=self.attrs.mhc_post_mult,
            softmax_scale=self.attrs.softmax_scale,
            routed_scaling_factor=self.attrs.routed_scaling_factor,
            swiglu_limit=self.attrs.swiglu_limit,
            idx_k_norm_eps=self.attrs.idx_k_norm_eps,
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
        kv_cache: torch.Tensor,
        block_table: torch.Tensor,
        slot_mapping: torch.Tensor,
        seq_lens: torch.Tensor,
        positions: torch.Tensor,
        row_valid: torch.Tensor | None,
        idx_k_cache: torch.Tensor | None,
        idx_block_table: torch.Tensor | None,
        idx_slot_mapping: torch.Tensor | None,
        y_out: torch.Tensor,
        topk_indices_out: torch.Tensor | None,
        route_ids: torch.Tensor,
        route_weights: torch.Tensor,
        status_out: torch.Tensor,
        tokens_per_req: int = 1,
    ) -> tuple[list[torch.Tensor | None], list[torch.Tensor], DeepSeekV4LayerAttrs]:
        """Assemble exact 45-input, 5-output, and 39-attr arguments for dsv4_ext."""
        rows = int(x.shape[0])
        hidden_size = int(x.shape[-1])
        input_map: dict[str, torch.Tensor | None] = {
            **self._static_inputs,
            "x": x,
            "row_valid": row_valid,
            "cos_sin_cache": cos_sin_cache,
            "kv_cache": kv_cache,
            "block_table": block_table,
            "slot_mapping": slot_mapping,
            "seq_lens": seq_lens,
            "positions": positions,
            "idx_k_cache": idx_k_cache if self.attrs.enable_indexer == 1 else None,
            "idx_block_table": idx_block_table if self.attrs.enable_indexer == 1 else None,
            "idx_slot_mapping": idx_slot_mapping if self.attrs.enable_indexer == 1 else None,
        }
        output_map: dict[str, torch.Tensor | None] = {
            "y": y_out,
            "topk_indices_out": topk_indices_out,
            "route_ids": route_ids,
            "route_weights": route_weights,
            "status_out": status_out,
        }
        step_attrs = self._attrs_for_tokens_per_req(tokens_per_req)
        inputs = pack_dsv4_inputs(
            input_map,
            enable_mhc=step_attrs.enable_mhc,
            enable_indexer=step_attrs.enable_indexer,
        )
        outputs = pack_dsv4_outputs(
            output_map,
            rows=rows,
            hidden_size=hidden_size,
            enable_mhc=step_attrs.enable_mhc,
            hc_mult=step_attrs.hc_mult,
            index_topk=step_attrs.index_topk,
            top_k=step_attrs.top_k,
            device=x.device,
            export_topk_indices=self.export_topk_indices,
        )
        return inputs, outputs, step_attrs

    def forward_eager(
        self,
        *,
        x: torch.Tensor,
        cos_sin_cache: torch.Tensor,
        kv_cache: torch.Tensor,
        block_table: torch.Tensor,
        slot_mapping: torch.Tensor,
        seq_lens: torch.Tensor,
        positions: torch.Tensor,
        row_valid: torch.Tensor | None = None,
        idx_k_cache: torch.Tensor | None = None,
        idx_block_table: torch.Tensor | None = None,
        idx_slot_mapping: torch.Tensor | None = None,
        topk_indices_out: torch.Tensor | None = None,
        tokens_per_req: int = 1,
        check_status: bool = False,
    ) -> dict[str, torch.Tensor]:
        """Run one layer eagerly through LightningDeepSeekMlaMoe."""
        rows = int(x.shape[0])
        hidden = int(x.shape[-1])
        y_shape = (rows, self.attrs.hc_mult, hidden) if self.attrs.enable_mhc == 1 else (rows, hidden)
        y_out = aligned_empty(y_shape, torch.bfloat16, x.device)
        route_ids = aligned_empty((rows, self.attrs.top_k), torch.int32, x.device)
        route_weights = aligned_empty((rows, self.attrs.top_k), torch.float32, x.device)
        status_out = aligned_empty((DSV4_STATUS_WORDS,), torch.int32, x.device)
        status_out.fill_(-1)

        inputs, outputs, step_attrs = self.build_packed_call(
            x=x,
            cos_sin_cache=cos_sin_cache,
            kv_cache=kv_cache,
            block_table=block_table,
            slot_mapping=slot_mapping,
            seq_lens=seq_lens,
            positions=positions,
            row_valid=row_valid,
            idx_k_cache=idx_k_cache,
            idx_block_table=idx_block_table,
            idx_slot_mapping=idx_slot_mapping,
            y_out=y_out,
            topk_indices_out=topk_indices_out,
            route_ids=route_ids,
            route_weights=route_weights,
            status_out=status_out,
            tokens_per_req=tokens_per_req,
        )
        self.session.execute_out(inputs, outputs, step_attrs)
        if check_status:
            decode_dsv4_status(status_out).raise_if_error(layer_idx=self.layer_idx)
        return {
            "y": outputs[0],
            "topk_indices_out": outputs[1],
            "route_ids": outputs[2],
            "route_weights": outputs[3],
            "status_out": outputs[4],
        }

    def execute_bound(self, binding: DeepSeekV4LayerGraphBinding) -> torch.Tensor:
        """Execute a pinned FULL-graph layer binding (repeatable executor or direct out call)."""
        if binding.prepared_executor is not None:
            binding.prepared_executor.run()
            return binding.y_buf
        inputs, outputs, step_attrs = self.build_packed_call(
            x=binding.x_buf,
            cos_sin_cache=binding.cos_sin_cache,
            kv_cache=binding.kv_cache,
            block_table=binding.meta_buffers.block_table,
            slot_mapping=binding.meta_buffers.slot_mapping,
            seq_lens=binding.meta_buffers.seq_lens,
            positions=binding.meta_buffers.positions,
            row_valid=binding.meta_buffers.row_valid,
            idx_k_cache=binding.idx_k_cache,
            idx_block_table=binding.meta_buffers.idx_block_table,
            idx_slot_mapping=binding.meta_buffers.idx_slot_mapping,
            y_out=binding.y_buf,
            topk_indices_out=binding.topk_indices_out,
            route_ids=binding.route_ids,
            route_weights=binding.route_weights,
            status_out=binding.status_view,
            tokens_per_req=binding.meta_buffers.tokens_per_req,
        )
        self.session.execute_out(inputs, outputs, step_attrs)
        return binding.y_buf


@dataclass(frozen=True)
class DeepSeekV4PreflightDecision:
    """Result of step-level decode admission across all DeepSeek-V4 / V4.1 layers."""

    use_mega_kernel: bool
    reason: str
    tiling_key: int | None = None


class DeepSeekV4StepDecodeCoordinator:
    """Coordinates step preflight (including G99 eager T>1 deferral) and eager multi-layer execution."""

    def __init__(
        self,
        *,
        adapters: Sequence[DeepSeekV4DecodeLayerAdapter],
        enable_mtp_tbatch: bool = True,
        require_sync_status: bool = False,
    ) -> None:
        if not adapters:
            raise ValueError("DeepSeekV4StepDecodeCoordinator requires at least one layer adapter")
        self.adapters = tuple(adapters)
        self.adapters_by_idx = {a.layer_idx: a for a in self.adapters}
        self.enable_mtp_tbatch = enable_mtp_tbatch
        self.require_sync_status = require_sync_status

    def preflight_all_layers(
        self,
        execution_mode: str,
        *,
        batch_size: int,
        tokens_per_req: int = 1,
        is_pure_decode: bool = True,
    ) -> DeepSeekV4PreflightDecision:
        """Admit or defer a decode/MTP-verify step before dispatching to LightningDeepSeekMlaMoe."""
        if not is_pure_decode:
            return DeepSeekV4PreflightDecision(use_mega_kernel=False, reason="non_decode_step")
        if batch_size < 1 or tokens_per_req < 1:
            return DeepSeekV4PreflightDecision(use_mega_kernel=False, reason="invalid_step_geometry")
        # G99: vLLM v0.36.0 warmup_kernels executes dummy T>1 batches in eager mode.
        # Defer eager T>1 to native eager so dummy warmup never perturbs graph replay state.
        if execution_mode == "eager" and tokens_per_req > 1:
            return DeepSeekV4PreflightDecision(use_mega_kernel=False, reason="defer_eager_tbatch_warmup")
        if tokens_per_req > 1 and not self.enable_mtp_tbatch:
            return DeepSeekV4PreflightDecision(use_mega_kernel=False, reason="mtp_tbatch_disabled")
        padded_tokens = batch_size * tokens_per_req
        if padded_tokens > DSV4_MAX_TBATCH_ROWS:
            return DeepSeekV4PreflightDecision(use_mega_kernel=False, reason="exceeds_max_tbatch_rows")

        first = self.adapters[0]
        try:
            step_attrs = first._attrs_for_tokens_per_req(tokens_per_req)
            tiling_key = step_attrs.select_tiling_key(padded_tokens, exp_int8=first.weights.exp_is_int8)
        except ValueError:
            return DeepSeekV4PreflightDecision(use_mega_kernel=False, reason="unsupported_tbatch_geometry")
        return DeepSeekV4PreflightDecision(use_mega_kernel=True, reason="admitted", tiling_key=tiling_key)

    def run_layers_eager(
        self,
        hidden_states: torch.Tensor,
        *,
        cos_sin_cache: torch.Tensor,
        kv_caches: Mapping[int, torch.Tensor],
        block_table: torch.Tensor,
        slot_mapping: torch.Tensor,
        seq_lens: torch.Tensor,
        positions: torch.Tensor,
        idx_k_caches: Mapping[int, torch.Tensor] | None = None,
        idx_block_table: torch.Tensor | None = None,
        idx_slot_mapping: torch.Tensor | None = None,
        active_reqs: int | None = None,
        tokens_per_req: int = 1,
    ) -> tuple[torch.Tensor, list[dict[str, torch.Tensor]]]:
        """Run all registered layers sequentially with 1-pass pad_partial metadata staging."""
        padded_tokens = int(hidden_states.shape[0])
        if padded_tokens % tokens_per_req != 0:
            raise ValueError(f"hidden_states rows {padded_tokens} not divisible by tokens_per_req={tokens_per_req}")
        padded_reqs = padded_tokens // tokens_per_req
        eff_active = padded_reqs if active_reqs is None else active_reqs
        staged = stage_pad_partial_metadata(
            block_table=block_table,
            slot_mapping=slot_mapping,
            seq_lens=seq_lens,
            positions=positions,
            active_reqs=eff_active,
            padded_reqs=padded_reqs,
            tokens_per_req=tokens_per_req,
            idx_block_table=idx_block_table,
            idx_slot_mapping=idx_slot_mapping,
        )

        cur = hidden_states.contiguous()
        layer_outputs: list[dict[str, torch.Tensor]] = []
        for adapter in self.adapters:
            idx = adapter.layer_idx
            kv_idx = adapter.kv_source_layer if (adapter.kv_source_layer in kv_caches) else idx
            idx_cache = None
            if adapter.attrs.enable_indexer == 1 and idx_k_caches is not None:
                src_idx = adapter.index_source_layer if (adapter.index_source_layer in idx_k_caches) else idx
                idx_cache = idx_k_caches.get(src_idx)
            topk_out = (
                aligned_empty((padded_tokens, adapter.attrs.index_topk), torch.int32, cur.device)
                if adapter.export_topk_indices
                else None
            )
            out = adapter.forward_eager(
                x=cur,
                cos_sin_cache=cos_sin_cache,
                kv_cache=kv_caches[kv_idx],
                block_table=staged["block_table"],
                slot_mapping=staged["slot_mapping"],
                seq_lens=staged["seq_lens"],
                positions=staged["positions"],
                row_valid=staged["row_valid"],
                idx_k_cache=idx_cache,
                idx_block_table=staged["idx_block_table"],
                idx_slot_mapping=staged["idx_slot_mapping"],
                topk_indices_out=topk_out,
                tokens_per_req=tokens_per_req,
                check_status=self.require_sync_status,
            )
            cur = out["y"]
            layer_outputs.append(out)
        return cur, layer_outputs


class DeepSeekV4MegaKernelGraphController:
    """FULL ACLGraph capture/replay controller for DeepSeek-V4 / V4.1-Flash LightningDeepSeekMlaMoe.

    Features:
      - Zero-Python-unroll capture for both T=1 (Key-30) and T>1 (Key-31 MTP verify).
      - 2-slot ping-pong act_bank ([M, hc_mult, H] for mHC or [M, H] for non-mHC)
        achieving direct_links = num_layers - 1.
      - Single 1-pass DeepSeekV4MetadataGroupBuffers + unified status_slab [L, 4] (G97).
      - G99 v0.36.0 single-arg create_forward_fn(desc) wrapper compatibility.
    """

    def __init__(
        self,
        *,
        coordinator: DeepSeekV4StepDecodeCoordinator,
        max_rows: int = DSV4_MAX_TBATCH_ROWS,
        max_blocks_per_req: int = 64,
        max_idx_blocks_per_req: int | None = None,
        hidden_size: int = DSV4_HIDDEN_SIZE,
        enable_mhc: int = 1,
        hc_mult: int = DSV4_HC_MULT,
        device: torch.device | str = "cpu",
        require_sync_status: bool = False,
        use_repeatable_executors: bool = True,
    ) -> None:
        self.coordinator = coordinator
        self.max_rows = max_rows
        self.max_blocks_per_req = max_blocks_per_req
        self.max_idx_blocks_per_req = max_idx_blocks_per_req
        self.hidden_size = hidden_size
        self.enable_mhc = enable_mhc
        self.hc_mult = hc_mult if enable_mhc == 1 else 1
        self.device = torch.device(device)
        self.require_sync_status = require_sync_status
        self.use_repeatable_executors = use_repeatable_executors
        self._plans: dict[Any, DeepSeekV4FullGraphPlan] = {}
        self._active_capture_plan: contextvars.ContextVar[DeepSeekV4FullGraphPlan | None] = contextvars.ContextVar(
            "dsv4_active_capture_plan", default=None
        )
        self._shared_workspace: torch.Tensor | None = None

    @property
    def plans(self) -> Mapping[Any, DeepSeekV4FullGraphPlan]:
        return self._plans

    @property
    def active_capture_plan(self) -> DeepSeekV4FullGraphPlan | None:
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
            raise DeepSeekV4UnsupportedDecode(
                f"graph descriptor num_tokens={num_tokens_int} not divisible by tokens_per_req={tokens_per_req}"
            )
        return num_tokens_int // tokens_per_req, tokens_per_req

    def prepare_capture_plan(
        self,
        desc: Any,
        stream: Any = None,
        *,
        kv_caches: Mapping[int, torch.Tensor],
        cos_sin_cache: torch.Tensor,
        idx_k_caches: Mapping[int, torch.Tensor] | None = None,
        max_blocks_per_req: int | None = None,
        max_idx_blocks_per_req: int | None = None,
    ) -> DeepSeekV4FullGraphPlan:
        """Allocate pinned ping-pong buffers, shared metadata, and layer bindings for a bucket."""
        padded_reqs, tokens_per_req = self._resolve_desc_geometry(desc)
        padded_tokens = padded_reqs * tokens_per_req
        if padded_tokens > self.max_rows:
            raise DeepSeekV4UnsupportedDecode(
                f"padded_tokens={padded_tokens} exceeds controller max_rows={self.max_rows}"
            )

        eff_max_blocks = self.max_blocks_per_req if max_blocks_per_req is None else int(max_blocks_per_req)
        eff_max_idx_blocks = (
            self.max_idx_blocks_per_req if max_idx_blocks_per_req is None else int(max_idx_blocks_per_req)
        )
        stream_ptr = _resolve_stream_ptr(stream)

        act_shape = (
            (padded_tokens, self.hc_mult, self.hidden_size)
            if self.enable_mhc == 1
            else (
                padded_tokens,
                self.hidden_size,
            )
        )
        # 2-slot ping-pong activation bank chains all L layers with L-1 zero-copy links.
        act_bank = (
            aligned_empty(act_shape, torch.bfloat16, self.device),
            aligned_empty(act_shape, torch.bfloat16, self.device),
        )
        adapters = self.coordinator.adapters
        any_indexer = any(a.attrs.enable_indexer == 1 for a in adapters)
        meta_buffers = DeepSeekV4MetadataGroupBuffers.allocate(
            padded_reqs=padded_reqs,
            tokens_per_req=tokens_per_req,
            max_blocks_per_req=eff_max_blocks,
            device=self.device,
            allocate_indexer_metadata=any_indexer,
            max_idx_blocks_per_req=eff_max_idx_blocks,
        )

        num_layers = len(adapters)
        status_slab = aligned_empty((num_layers, DSV4_STATUS_WORDS), torch.int32, self.device)
        status_slab.fill_(-1)
        dummy_topk_out = make_dummy_topk_indices_out(self.device)
        topk_export_width = next((a.attrs.index_topk for a in adapters if a.export_topk_indices), 0)
        topk_indices_buf = (
            aligned_empty((padded_tokens, topk_export_width), torch.int32, self.device)
            if topk_export_width > 0
            else None
        )

        layer_bindings: dict[int, DeepSeekV4LayerGraphBinding] = {}
        layer_order: list[int] = []
        direct_prev: set[int] = set()

        for pos, adapter in enumerate(adapters):
            layer_idx = adapter.layer_idx
            layer_order.append(layer_idx)
            x_buf = act_bank[pos % 2]
            y_buf = act_bank[(pos + 1) % 2]
            if pos > 0:
                direct_prev.add(layer_idx)

            kv_idx = adapter.kv_source_layer if (adapter.kv_source_layer in kv_caches) else layer_idx
            kv_cache = kv_caches[kv_idx]
            idx_k_cache = None
            if adapter.attrs.enable_indexer == 1 and idx_k_caches is not None:
                src_idx = adapter.index_source_layer if (adapter.index_source_layer in idx_k_caches) else layer_idx
                idx_k_cache = idx_k_caches.get(src_idx)

            topk_out = (
                topk_indices_buf if (adapter.export_topk_indices and topk_indices_buf is not None) else dummy_topk_out
            )
            route_ids = aligned_empty((padded_tokens, adapter.attrs.top_k), torch.int32, self.device)
            route_weights = aligned_empty((padded_tokens, adapter.attrs.top_k), torch.float32, self.device)
            status_view = status_slab[pos]

            prepared_exec = None
            if self.use_repeatable_executors and getattr(adapter.session, "supports_repeatable", False):
                inputs, outputs, step_attrs = adapter.build_packed_call(
                    x=x_buf,
                    cos_sin_cache=cos_sin_cache,
                    kv_cache=kv_cache,
                    block_table=meta_buffers.block_table,
                    slot_mapping=meta_buffers.slot_mapping,
                    seq_lens=meta_buffers.seq_lens,
                    positions=meta_buffers.positions,
                    row_valid=meta_buffers.row_valid,
                    idx_k_cache=idx_k_cache,
                    idx_block_table=meta_buffers.idx_block_table,
                    idx_slot_mapping=meta_buffers.idx_slot_mapping,
                    y_out=y_buf,
                    topk_indices_out=topk_out,
                    route_ids=route_ids,
                    route_weights=route_weights,
                    status_out=status_view,
                    tokens_per_req=tokens_per_req,
                )
                prepared_exec = adapter.session.prepare(
                    inputs, outputs, step_attrs, shared_workspace=self._shared_workspace
                )
                if self._shared_workspace is None and prepared_exec is not None:
                    ws_fn = getattr(prepared_exec, "workspace", None)
                    if callable(ws_fn):
                        self._shared_workspace = ws_fn()

            layer_bindings[layer_idx] = DeepSeekV4LayerGraphBinding(
                layer_idx=layer_idx,
                enable_mhc=adapter.attrs.enable_mhc,
                enable_indexer=adapter.attrs.enable_indexer,
                x_buf=x_buf,
                y_buf=y_buf,
                topk_indices_out=topk_out,
                route_ids=route_ids,
                route_weights=route_weights,
                status_view=status_view,
                kv_cache=kv_cache,
                idx_k_cache=idx_k_cache,
                cos_sin_cache=cos_sin_cache,
                meta_buffers=meta_buffers,
                export_topk_indices=adapter.export_topk_indices,
                prepared_executor=prepared_exec,
            )

        plan = DeepSeekV4FullGraphPlan(
            desc=desc,
            padded_reqs=padded_reqs,
            tokens_per_req=tokens_per_req,
            stream_ptr=stream_ptr,
            act_bank=act_bank,
            meta_buffers=meta_buffers,
            topk_indices_buf=topk_indices_buf,
            dummy_topk_out=dummy_topk_out,
            status_slab=status_slab,
            layer_bindings=layer_bindings,
            layer_order=tuple(layer_order),
            direct_prev_layers=frozenset(direct_prev),
            require_sync_status=self.require_sync_status,
        )
        plan.set_inactive_capture_rows()
        self._plans[desc] = plan
        return plan

    def wrap_create_forward_fn(
        self,
        create_forward_fn: Callable[..., Callable[..., Any]],
        *,
        kv_caches: Mapping[int, torch.Tensor],
        cos_sin_cache: torch.Tensor,
        idx_k_caches: Mapping[int, torch.Tensor] | None = None,
        stream_provider: Callable[[Any], Any] | None = None,
    ) -> Callable[..., Callable[..., Any]]:
        """Wrap vLLM-Ascend create_forward_fn with G99 v0.36.0 single-arg compatibility.

        Supports both v0.36.0 ``create_forward_fn(desc)`` and legacy
        ``create_forward_fn(desc, warmup)`` signatures without breaking capture.
        """
        controller = self

        def wrapped_factory(desc: Any, *factory_args: Any, **factory_kwargs: Any) -> Callable[..., Any]:
            forward_fn = create_forward_fn(desc, *factory_args, **factory_kwargs)
            if factory_args:
                warmup = bool(factory_args[0])
            elif "warmup" in factory_kwargs:
                warmup = bool(factory_kwargs["warmup"])
            else:
                # G99: v0.36.0 calls create_forward_fn(desc) without an explicit warmup arg.
                warmup = desc not in controller._plans

            plan: DeepSeekV4FullGraphPlan | None = None
            if _cg_mode_name(getattr(desc, "cg_mode", None)) == "FULL":
                if warmup or desc not in controller._plans:
                    stream = stream_provider(desc) if stream_provider is not None else None
                    plan = controller.prepare_capture_plan(
                        desc,
                        stream,
                        kv_caches=kv_caches,
                        cos_sin_cache=cos_sin_cache,
                        idx_k_caches=idx_k_caches,
                    )
                else:
                    plan = controller._plans[desc]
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
        plan: DeepSeekV4FullGraphPlan,
        hidden_states: torch.Tensor,
        *,
        block_table: torch.Tensor,
        slot_mapping: torch.Tensor,
        seq_lens: torch.Tensor,
        positions: torch.Tensor,
        active_reqs: int,
        idx_block_table: torch.Tensor | None = None,
        idx_slot_mapping: torch.Tensor | None = None,
    ) -> None:
        """Stage input hidden states and 1-pass shared metadata into a pinned FULL graph plan."""
        active_tokens = active_reqs * plan.tokens_per_req
        if active_tokens > plan.padded_tokens:
            raise DeepSeekV4UnsupportedDecode(
                f"active_tokens={active_tokens} exceeds plan padded_tokens={plan.padded_tokens}"
            )
        plan.act_bank[0].zero_()
        if active_tokens > 0:
            plan.act_bank[0][:active_tokens].copy_(hidden_states[:active_tokens])
        plan.meta_buffers.stage_step(
            block_table=block_table,
            slot_mapping=slot_mapping,
            seq_lens=seq_lens,
            positions=positions,
            active_reqs=active_reqs,
            idx_block_table=idx_block_table,
            idx_slot_mapping=idx_slot_mapping,
        )
        plan.reset_status_slab()
        plan.last_active_reqs = active_reqs

    def replay_plan(self, plan: DeepSeekV4FullGraphPlan) -> torch.Tensor:
        """Execute all bound layers in 1 pass using zero-copy ping-pong act_bank."""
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
