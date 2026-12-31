# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""WeLM-V4 LightningWelmGqaMoe layer adapter, step coordinator, and FULL ACLGraph controller.

Provides:
  - 1-pass shared metadata staging (WelmMetadataGroupBuffers) with pad_partial clamping.
  - Zero-Python-unroll FULL ACLGraph plans (WelmFullGraphPlan) with 2-slot ping-pong
    direct_prev_bank (direct_links = num_layers - 1), U-shaped WelmMirrorHiddenPool,
    and unified status_slab obeying G97 async-scheduling rules.
  - vLLM v0.36.0 G99 guardrails: single-arg create_forward_fn(desc) compatibility
    and eager T>1 warmup deferral in WelmStepDecodeCoordinator.preflight_all_layers.
"""

from __future__ import annotations

import contextvars
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import torch

from vllm_ascend.models.welm.mega_kernel_abi import (
    WELM_HIDDEN_SIZE,
    WELM_MAX_TBATCH_ROWS,
    WELM_STATUS_WORDS,
    WelmKvMirrorTopology,
    WelmLayerAttrs,
    WelmMirrorHiddenPool,
    WelmStatusDiagnostics,
    aligned_empty,
    decode_welm_status,
    pack_welm_inputs,
    pack_welm_outputs,
    stage_pad_partial_metadata,
)
from vllm_ascend.models.welm.mega_kernel_weights import WelmLayerWeights

try:
    from vllm.logger import logger
except ImportError:
    import logging

    logger = logging.getLogger("vllm")


class WelmUnsupportedDecode(RuntimeError):
    """Raised when a runtime decode step cannot run through LightningWelmGqaMoe."""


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


def _plan_key(desc: Any) -> Any:
    """Return a hashable key for a graph descriptor (falling back to object id)."""
    try:
        hash(desc)
        return desc
    except TypeError:
        return id(desc)


@dataclass
class WelmMetadataGroupBuffers:
    """Fixed-address metadata staging buffers shared across all WeLM layers in a graph bucket."""

    padded_reqs: int
    tokens_per_req: int
    max_blocks_per_req: int
    block_table: torch.Tensor
    slot_mapping: torch.Tensor
    seq_lens: torch.Tensor
    positions: torch.Tensor
    row_valid: torch.Tensor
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
    ) -> WelmMetadataGroupBuffers:
        padded_tokens = padded_reqs * tokens_per_req
        if padded_tokens > WELM_MAX_TBATCH_ROWS:
            raise ValueError(f"padded_tokens={padded_tokens} exceeds WELM_MAX_TBATCH_ROWS={WELM_MAX_TBATCH_ROWS}")
        bufs = cls(
            padded_reqs=padded_reqs,
            tokens_per_req=tokens_per_req,
            max_blocks_per_req=max_blocks_per_req,
            block_table=aligned_empty((padded_reqs, max_blocks_per_req), torch.int32, device),
            slot_mapping=aligned_empty((padded_tokens,), torch.int64, device),
            seq_lens=aligned_empty((padded_reqs,), torch.int32, device),
            positions=aligned_empty((padded_tokens,), torch.int32, device),
            row_valid=aligned_empty((padded_tokens,), torch.int32, device),
        )
        bufs.set_inactive_rows()
        return bufs

    def set_inactive_rows(self) -> None:
        """Mark every slot inactive so warmup/capture causes zero KV-cache mutation."""
        self.block_table.zero_()
        self.slot_mapping.fill_(-1)
        self.seq_lens.fill_(1)
        self.positions.zero_()
        self.row_valid.zero_()
        self.last_active_reqs = 0

    def stage_step(
        self,
        *,
        block_table: torch.Tensor,
        slot_mapping: torch.Tensor,
        seq_lens: torch.Tensor,
        positions: torch.Tensor,
        active_reqs: int,
    ) -> None:
        """Stage one decode/MTP-verify step in-place without changing buffer addresses."""
        stage_pad_partial_metadata(
            block_table=block_table,
            slot_mapping=slot_mapping,
            seq_lens=seq_lens,
            positions=positions,
            active_reqs=active_reqs,
            padded_reqs=self.padded_reqs,
            tokens_per_req=self.tokens_per_req,
            max_blocks_per_req=self.max_blocks_per_req,
            out_block_table=self.block_table,
            out_slot_mapping=self.slot_mapping,
            out_seq_lens=self.seq_lens,
            out_positions=self.positions,
            out_row_valid=self.row_valid,
        )
        self.last_active_reqs = active_reqs


@dataclass
class WelmLayerGraphBinding:
    """Pinned tensor bindings and optional repeatable executor for one layer in a FULL graph."""

    layer_idx: int
    kv_mirror: int
    x_buf: torch.Tensor
    y_buf: torch.Tensor
    kv_mirror_hidden_out: torch.Tensor
    mirror_kv_hidden: torch.Tensor | None
    route_ids: torch.Tensor
    route_weights: torch.Tensor
    status_view: torch.Tensor
    k_cache: torch.Tensor
    v_cache: torch.Tensor
    cos_sin_cache: torch.Tensor
    meta_buffers: WelmMetadataGroupBuffers
    export_mirror_hidden: bool
    prepared_executor: Any = None


@dataclass
class WelmFullGraphPlan:
    """Pinned FULL ACLGraph capture/replay plan for a (padded_reqs, tokens_per_req) bucket."""

    desc: Any
    padded_reqs: int
    tokens_per_req: int
    stream_ptr: int
    act_bank: tuple[torch.Tensor, torch.Tensor]
    meta_buffers: WelmMetadataGroupBuffers
    mirror_pool: WelmMirrorHiddenPool
    status_slab: torch.Tensor
    layer_bindings: dict[int, WelmLayerGraphBinding]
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
        return self.tokens_per_req >= 1 and self.padded_tokens <= WELM_MAX_TBATCH_ROWS

    @property
    def input_tensor(self) -> torch.Tensor:
        return self.act_bank[0]

    @property
    def output_tensor(self) -> torch.Tensor:
        return self.act_bank[len(self.layer_order) % 2]

    def set_inactive_capture_rows(self) -> None:
        """Sanitize all dynamic buffers prior to graph warmup/capture (pad_leak == 0.0)."""
        self.meta_buffers.set_inactive_rows()
        self.mirror_pool.reset()
        self.status_slab.fill_(-1)
        self.act_bank[0].zero_()
        self.act_bank[1].zero_()
        self.last_active_reqs = 0

    def reset_status_slab(self) -> None:
        """Device-side reset of the unified [L, 4] status slab without host synchronization."""
        self.status_slab.fill_(-1)

    def check_status_slab(self) -> list[WelmStatusDiagnostics]:
        """Decode all layer status words and raise on any non-zero kernel status."""
        results: list[WelmStatusDiagnostics] = []
        for idx, layer_idx in enumerate(self.layer_order):
            diag = decode_welm_status(self.status_slab[idx])
            diag.raise_if_error(layer_idx=layer_idx)
            results.append(diag)
        return results


class WelmDecodeLayerAdapter:
    """Per-layer adapter binding WeLM static weights and ABI attrs to LightningWelmGqaMoe."""

    def __init__(
        self,
        *,
        layer_idx: int,
        weights: WelmLayerWeights,
        attrs: WelmLayerAttrs,
        session: Any,
        export_mirror_hidden: bool = False,
        shared_kv_source_layer: int | None = None,
    ) -> None:
        attrs.validate()
        self.layer_idx = layer_idx
        self.weights = weights
        self.attrs = attrs
        self.session = session
        self.export_mirror_hidden = export_mirror_hidden
        self.shared_kv_source_layer = shared_kv_source_layer
        self._static_inputs = weights.as_input_dict()

    @property
    def kv_mirror(self) -> int:
        return self.attrs.kv_mirror

    def _attrs_for_tokens_per_req(self, tokens_per_req: int) -> WelmLayerAttrs:
        if tokens_per_req == self.attrs.tokens_per_req:
            return self.attrs
        return WelmLayerAttrs(
            kv_mirror=self.attrs.kv_mirror,
            num_local_q_heads=self.attrs.num_local_q_heads,
            num_local_kv_heads=self.attrs.num_local_kv_heads,
            head_dim=self.attrs.head_dim,
            rotary_dim=self.attrs.rotary_dim,
            num_routed_experts=self.attrs.num_routed_experts,
            top_k=self.attrs.top_k,
            norm_topk_prob=self.attrs.norm_topk_prob,
            moe_mode=self.attrs.moe_mode,
            tokens_per_req=tokens_per_req,
            reduce_attn_tp=self.attrs.reduce_attn_tp,
            tp_world_size=self.attrs.tp_world_size,
            tp_rank=self.attrs.tp_rank,
            ep_world_size=self.attrs.ep_world_size,
            ep_rank=self.attrs.ep_rank,
            rms_norm_eps=self.attrs.rms_norm_eps,
            k_norm_eps=self.attrs.k_norm_eps,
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
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        block_table: torch.Tensor,
        slot_mapping: torch.Tensor,
        seq_lens: torch.Tensor,
        positions: torch.Tensor,
        row_valid: torch.Tensor | None,
        mirror_kv_hidden: torch.Tensor | None,
        y_out: torch.Tensor,
        kv_mirror_hidden_out: torch.Tensor | None,
        route_ids: torch.Tensor,
        route_weights: torch.Tensor,
        status_out: torch.Tensor,
        tokens_per_req: int = 1,
    ) -> tuple[list[torch.Tensor | None], list[torch.Tensor], WelmLayerAttrs]:
        """Assemble exact 31-input, 5-output, and 24-attr arguments for welm_ext."""
        rows = int(x.shape[0])
        hidden_size = int(x.shape[1])
        input_map: dict[str, torch.Tensor | None] = {
            **self._static_inputs,
            "x": x,
            "cos_sin_cache": cos_sin_cache,
            "k_cache": k_cache,
            "v_cache": v_cache,
            "block_table": block_table,
            "slot_mapping": slot_mapping,
            "seq_lens": seq_lens,
            "positions": positions,
            "row_valid": row_valid,
            "mirror_kv_hidden": mirror_kv_hidden,
        }
        output_map: dict[str, torch.Tensor | None] = {
            "y": y_out,
            "kv_mirror_hidden_out": kv_mirror_hidden_out,
            "route_ids": route_ids,
            "route_weights": route_weights,
            "status_out": status_out,
        }
        step_attrs = self._attrs_for_tokens_per_req(tokens_per_req)
        inputs = pack_welm_inputs(input_map, kv_mirror=step_attrs.kv_mirror)
        outputs = pack_welm_outputs(
            output_map,
            rows=rows,
            hidden_size=hidden_size,
            top_k=step_attrs.top_k,
            device=x.device,
            export_mirror_hidden=self.export_mirror_hidden,
        )
        return inputs, outputs, step_attrs

    def forward_eager(
        self,
        *,
        x: torch.Tensor,
        cos_sin_cache: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        block_table: torch.Tensor,
        slot_mapping: torch.Tensor,
        seq_lens: torch.Tensor,
        positions: torch.Tensor,
        row_valid: torch.Tensor | None = None,
        mirror_kv_hidden: torch.Tensor | None = None,
        kv_mirror_hidden_out: torch.Tensor | None = None,
        tokens_per_req: int = 1,
        check_status: bool = False,
    ) -> dict[str, torch.Tensor]:
        """Run one layer eagerly through LightningWelmGqaMoe."""
        rows, hidden = int(x.shape[0]), int(x.shape[1])
        y_out = aligned_empty((rows, hidden), torch.bfloat16, x.device)
        route_ids = aligned_empty((rows, self.attrs.top_k), torch.int32, x.device)
        route_weights = aligned_empty((rows, self.attrs.top_k), torch.float32, x.device)
        status_out = aligned_empty((WELM_STATUS_WORDS,), torch.int32, x.device)
        status_out.fill_(-1)

        inputs, outputs, step_attrs = self.build_packed_call(
            x=x,
            cos_sin_cache=cos_sin_cache,
            k_cache=k_cache,
            v_cache=v_cache,
            block_table=block_table,
            slot_mapping=slot_mapping,
            seq_lens=seq_lens,
            positions=positions,
            row_valid=row_valid,
            mirror_kv_hidden=mirror_kv_hidden,
            y_out=y_out,
            kv_mirror_hidden_out=kv_mirror_hidden_out,
            route_ids=route_ids,
            route_weights=route_weights,
            status_out=status_out,
            tokens_per_req=tokens_per_req,
        )
        self.session.execute_out(inputs, outputs, step_attrs)
        if check_status:
            decode_welm_status(status_out).raise_if_error(layer_idx=self.layer_idx)
        return {
            "y": outputs[0],
            "kv_mirror_hidden_out": outputs[1],
            "route_ids": outputs[2],
            "route_weights": outputs[3],
            "status_out": outputs[4],
        }

    def execute_bound(self, binding: WelmLayerGraphBinding) -> torch.Tensor:
        """Execute a pinned FULL-graph layer binding (repeatable executor or direct out call)."""
        if binding.prepared_executor is not None:
            binding.prepared_executor.run()
            return binding.y_buf
        inputs, outputs, step_attrs = self.build_packed_call(
            x=binding.x_buf,
            cos_sin_cache=binding.cos_sin_cache,
            k_cache=binding.k_cache,
            v_cache=binding.v_cache,
            block_table=binding.meta_buffers.block_table,
            slot_mapping=binding.meta_buffers.slot_mapping,
            seq_lens=binding.meta_buffers.seq_lens,
            positions=binding.meta_buffers.positions,
            row_valid=binding.meta_buffers.row_valid,
            mirror_kv_hidden=binding.mirror_kv_hidden,
            y_out=binding.y_buf,
            kv_mirror_hidden_out=binding.kv_mirror_hidden_out,
            route_ids=binding.route_ids,
            route_weights=binding.route_weights,
            status_out=binding.status_view,
            tokens_per_req=binding.meta_buffers.tokens_per_req,
        )
        self.session.execute_out(inputs, outputs, step_attrs)
        return binding.y_buf


@dataclass(frozen=True)
class WelmPreflightDecision:
    """Result of step-level decode admission across all WeLM layers."""

    use_mega_kernel: bool
    reason: str
    tiling_key: int | None = None


class WelmStepDecodeCoordinator:
    """Coordinates step preflight (including G99 eager T>1 deferral) and eager multi-layer execution."""

    def __init__(
        self,
        *,
        adapters: Sequence[WelmDecodeLayerAdapter],
        topology: WelmKvMirrorTopology,
        enable_mtp_tbatch: bool = True,
        require_sync_status: bool = False,
    ) -> None:
        if not adapters:
            raise ValueError("WelmStepDecodeCoordinator requires at least one layer adapter")
        self.adapters = tuple(adapters)
        self.adapters_by_idx = {a.layer_idx: a for a in self.adapters}
        self.topology = topology
        self.enable_mtp_tbatch = enable_mtp_tbatch
        self.require_sync_status = require_sync_status

    def preflight_all_layers(
        self,
        execution_mode: str,
        *,
        batch_size: int,
        tokens_per_req: int = 1,
        is_pure_decode: bool = True,
    ) -> WelmPreflightDecision:
        """Admit or defer a decode/MTP-verify step before dispatching to LightningWelmGqaMoe."""
        if not is_pure_decode:
            return WelmPreflightDecision(use_mega_kernel=False, reason="non_decode_step")
        if batch_size < 1 or tokens_per_req < 1:
            return WelmPreflightDecision(use_mega_kernel=False, reason="invalid_step_geometry")
        # G99: vLLM v0.36.0 warmup_kernels executes dummy T>1 batches in eager mode.
        # Defer eager T>1 to native eager so dummy warmup never perturbs graph replay state.
        if execution_mode == "eager" and tokens_per_req > 1:
            return WelmPreflightDecision(use_mega_kernel=False, reason="defer_eager_tbatch_warmup")
        if tokens_per_req > 1 and not self.enable_mtp_tbatch:
            return WelmPreflightDecision(use_mega_kernel=False, reason="mtp_tbatch_disabled")
        padded_tokens = batch_size * tokens_per_req
        if padded_tokens > WELM_MAX_TBATCH_ROWS:
            return WelmPreflightDecision(use_mega_kernel=False, reason="exceeds_max_tbatch_rows")

        first = self.adapters[0]
        step_attrs = first._attrs_for_tokens_per_req(tokens_per_req)
        tiling_key = step_attrs.select_tiling_key(padded_tokens, exp_int8=first.weights.exp_is_int8)
        return WelmPreflightDecision(use_mega_kernel=True, reason="admitted", tiling_key=tiling_key)

    def run_layers_eager(
        self,
        hidden_states: torch.Tensor,
        *,
        cos_sin_cache: torch.Tensor,
        k_caches: Mapping[int, torch.Tensor],
        v_caches: Mapping[int, torch.Tensor],
        block_table: torch.Tensor,
        slot_mapping: torch.Tensor,
        seq_lens: torch.Tensor,
        positions: torch.Tensor,
        active_reqs: int | None = None,
        tokens_per_req: int = 1,
        mirror_pool: WelmMirrorHiddenPool | None = None,
    ) -> tuple[torch.Tensor, list[dict[str, torch.Tensor]]]:
        """Run all registered layers sequentially with KV-Mirror routing and pad_partial staging."""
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
        )
        pool = mirror_pool or WelmMirrorHiddenPool(
            self.topology,
            max_rows=padded_tokens,
            hidden_size=int(hidden_states.shape[1]),
            device=hidden_states.device,
            dtype=hidden_states.dtype,
        )

        cur = hidden_states.contiguous()
        layer_outputs: list[dict[str, torch.Tensor]] = []
        for adapter in self.adapters:
            idx = adapter.layer_idx
            kv_src = pool.shared_kv_source_layer(idx)
            cache_idx = kv_src if (kv_src is not None and kv_src in k_caches) else idx
            out = adapter.forward_eager(
                x=cur,
                cos_sin_cache=cos_sin_cache,
                k_cache=k_caches[cache_idx],
                v_cache=v_caches[cache_idx],
                block_table=staged["block_table"],
                slot_mapping=staged["slot_mapping"],
                seq_lens=staged["seq_lens"],
                positions=staged["positions"],
                row_valid=staged["row_valid"],
                mirror_kv_hidden=pool.mirror_input_for(idx, padded_tokens),
                kv_mirror_hidden_out=pool.export_buffer_for(idx, padded_tokens),
                tokens_per_req=tokens_per_req,
                check_status=self.require_sync_status,
            )
            cur = out["y"]
            layer_outputs.append(out)
        return cur, layer_outputs


class WelmMegaKernelGraphController:
    """FULL ACLGraph capture/replay controller for WeLM-V4 LightningWelmGqaMoe.

    Features:
      - Zero-Python-unroll capture for both T=1 (Key-30) and T>1 (Key-31 MTP verify).
      - 2-slot ping-pong direct_prev_bank achieving direct_links = num_layers - 1.
      - Single shared WelmMirrorHiddenPool max-M backing storage across graph buckets.
      - Single 1-pass WelmMetadataGroupBuffers + unified status_slab [L, 4] (G97).
      - G99 v0.36.0 single-arg create_forward_fn(desc) wrapper compatibility.
    """

    def __init__(
        self,
        *,
        coordinator: WelmStepDecodeCoordinator,
        max_rows: int = WELM_MAX_TBATCH_ROWS,
        max_blocks_per_req: int = 64,
        hidden_size: int = WELM_HIDDEN_SIZE,
        device: torch.device | str = "cpu",
        require_sync_status: bool = False,
        use_repeatable_executors: bool = True,
    ) -> None:
        self.coordinator = coordinator
        self.topology = coordinator.topology
        self.max_rows = max_rows
        self.max_blocks_per_req = max_blocks_per_req
        self.hidden_size = hidden_size
        self.device = torch.device(device)
        self.require_sync_status = require_sync_status
        self.use_repeatable_executors = use_repeatable_executors
        self._mirror_pool = WelmMirrorHiddenPool(
            self.topology,
            max_rows=max_rows,
            hidden_size=hidden_size,
            device=self.device,
        )
        self._plans: dict[Any, WelmFullGraphPlan] = {}
        self._active_capture_plan: contextvars.ContextVar[WelmFullGraphPlan | None] = contextvars.ContextVar(
            "welm_active_capture_plan", default=None
        )
        self._shared_workspace: torch.Tensor | None = None

    @property
    def mirror_pool(self) -> WelmMirrorHiddenPool:
        return self._mirror_pool

    @property
    def plans(self) -> Mapping[Any, WelmFullGraphPlan]:
        return self._plans

    def get_plan(self, desc: Any) -> WelmFullGraphPlan | None:
        return self._plans.get(_plan_key(desc))

    @property
    def active_capture_plan(self) -> WelmFullGraphPlan | None:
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
            raise WelmUnsupportedDecode(
                f"graph descriptor num_tokens={num_tokens_int} not divisible by tokens_per_req={tokens_per_req}"
            )
        return num_tokens_int // tokens_per_req, tokens_per_req

    def prepare_capture_plan(
        self,
        desc: Any,
        stream: Any = None,
        *,
        k_caches: Mapping[int, torch.Tensor],
        v_caches: Mapping[int, torch.Tensor],
        cos_sin_cache: torch.Tensor,
        max_blocks_per_req: int | None = None,
    ) -> WelmFullGraphPlan:
        """Allocate pinned ping-pong buffers, shared metadata, and layer bindings for a bucket."""
        padded_reqs, tokens_per_req = self._resolve_desc_geometry(desc)
        padded_tokens = padded_reqs * tokens_per_req
        if padded_tokens > self.max_rows:
            raise WelmUnsupportedDecode(f"padded_tokens={padded_tokens} exceeds controller max_rows={self.max_rows}")

        eff_max_blocks = self.max_blocks_per_req if max_blocks_per_req is None else int(max_blocks_per_req)
        stream_ptr = _resolve_stream_ptr(stream)

        # 2-slot ping-pong activation bank chains all L layers with L-1 zero-copy links.
        act_bank = (
            aligned_empty((padded_tokens, self.hidden_size), torch.bfloat16, self.device),
            aligned_empty((padded_tokens, self.hidden_size), torch.bfloat16, self.device),
        )
        meta_buffers = WelmMetadataGroupBuffers.allocate(
            padded_reqs=padded_reqs,
            tokens_per_req=tokens_per_req,
            max_blocks_per_req=eff_max_blocks,
            device=self.device,
        )
        adapters = self.coordinator.adapters
        num_layers = len(adapters)
        status_slab = aligned_empty((num_layers, WELM_STATUS_WORDS), torch.int32, self.device)
        status_slab.fill_(-1)

        layer_bindings: dict[int, WelmLayerGraphBinding] = {}
        layer_order: list[int] = []
        direct_prev: set[int] = set()

        for pos, adapter in enumerate(adapters):
            layer_idx = adapter.layer_idx
            layer_order.append(layer_idx)
            x_buf = act_bank[pos % 2]
            y_buf = act_bank[(pos + 1) % 2]
            if pos > 0:
                direct_prev.add(layer_idx)

            kv_src = self._mirror_pool.shared_kv_source_layer(layer_idx)
            cache_idx = kv_src if (kv_src is not None and kv_src in k_caches) else layer_idx
            k_cache = k_caches[cache_idx]
            v_cache = v_caches[cache_idx]
            mirror_in = self._mirror_pool.mirror_input_for(layer_idx, padded_tokens)
            mirror_out = self._mirror_pool.export_buffer_for(layer_idx, padded_tokens)
            route_ids = aligned_empty((padded_tokens, adapter.attrs.top_k), torch.int32, self.device)
            route_weights = aligned_empty((padded_tokens, adapter.attrs.top_k), torch.float32, self.device)
            status_view = status_slab[pos]

            prepared_exec = None
            if self.use_repeatable_executors and getattr(adapter.session, "supports_repeatable", False):
                inputs, outputs, step_attrs = adapter.build_packed_call(
                    x=x_buf,
                    cos_sin_cache=cos_sin_cache,
                    k_cache=k_cache,
                    v_cache=v_cache,
                    block_table=meta_buffers.block_table,
                    slot_mapping=meta_buffers.slot_mapping,
                    seq_lens=meta_buffers.seq_lens,
                    positions=meta_buffers.positions,
                    row_valid=meta_buffers.row_valid,
                    mirror_kv_hidden=mirror_in,
                    y_out=y_buf,
                    kv_mirror_hidden_out=mirror_out,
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

            layer_bindings[layer_idx] = WelmLayerGraphBinding(
                layer_idx=layer_idx,
                kv_mirror=adapter.kv_mirror,
                x_buf=x_buf,
                y_buf=y_buf,
                kv_mirror_hidden_out=mirror_out,
                mirror_kv_hidden=mirror_in,
                route_ids=route_ids,
                route_weights=route_weights,
                status_view=status_view,
                k_cache=k_cache,
                v_cache=v_cache,
                cos_sin_cache=cos_sin_cache,
                meta_buffers=meta_buffers,
                export_mirror_hidden=adapter.export_mirror_hidden,
                prepared_executor=prepared_exec,
            )

        plan = WelmFullGraphPlan(
            desc=desc,
            padded_reqs=padded_reqs,
            tokens_per_req=tokens_per_req,
            stream_ptr=stream_ptr,
            act_bank=act_bank,
            meta_buffers=meta_buffers,
            mirror_pool=self._mirror_pool,
            status_slab=status_slab,
            layer_bindings=layer_bindings,
            layer_order=tuple(layer_order),
            direct_prev_layers=frozenset(direct_prev),
            require_sync_status=self.require_sync_status,
        )
        plan.set_inactive_capture_rows()
        self._plans[_plan_key(desc)] = plan
        return plan

    def wrap_create_forward_fn(
        self,
        create_forward_fn: Callable[..., Callable[..., Any]],
        *,
        k_caches: Mapping[int, torch.Tensor],
        v_caches: Mapping[int, torch.Tensor],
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
            key = _plan_key(desc)
            if factory_args:
                warmup = bool(factory_args[0])
            elif "warmup" in factory_kwargs:
                warmup = bool(factory_kwargs["warmup"])
            else:
                # G99: v0.36.0 calls create_forward_fn(desc) without an explicit warmup arg.
                warmup = key not in controller._plans

            plan: WelmFullGraphPlan | None = None
            if _cg_mode_name(getattr(desc, "cg_mode", None)) == "FULL":
                if warmup or key not in controller._plans:
                    stream = stream_provider(desc) if stream_provider is not None else None
                    plan = controller.prepare_capture_plan(
                        desc,
                        stream,
                        k_caches=k_caches,
                        v_caches=v_caches,
                        cos_sin_cache=cos_sin_cache,
                    )
                else:
                    plan = controller._plans[key]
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
        plan: WelmFullGraphPlan,
        hidden_states: torch.Tensor,
        *,
        block_table: torch.Tensor,
        slot_mapping: torch.Tensor,
        seq_lens: torch.Tensor,
        positions: torch.Tensor,
        active_reqs: int,
    ) -> None:
        """Stage input hidden states and 1-pass shared metadata into a pinned FULL graph plan."""
        active_tokens = active_reqs * plan.tokens_per_req
        if active_tokens > plan.padded_tokens:
            raise WelmUnsupportedDecode(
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
        )
        plan.reset_status_slab()
        plan.last_active_reqs = active_reqs

    def replay_plan(self, plan: WelmFullGraphPlan) -> torch.Tensor:
        """Execute all bound layers in 1 pass using zero-copy ping-pong direct_prev_bank."""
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
