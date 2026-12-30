# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""FULL ACLGraph capture/replay coordination for GLM5Next MegaKernel."""

from __future__ import annotations

import contextvars
import functools
import inspect
import logging
import sys
import threading
from collections.abc import Callable
from contextlib import ExitStack, contextmanager, suppress
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any

import torch
import torch.distributed as dist

from vllm_ascend.models.glm5next.mega_kernel_abi import (
    aligned_empty,
    can_use_mtp_tbatch_fusion,
    decode_status_diag_words,
)
from vllm_ascend.models.glm5next.mega_kernel_adapter import (
    UnsupportedDecode,
    _extract_mla_kv_caches,
    _resolve_mla_metadata_key,
    coordinate_layer_preflight,
    extract_mla_step_metadata,
    prepare_decode_inputs,
    validate_batched_non_spec_host_checks,
)
from vllm_ascend.models.glm5next.mega_kernel_collectives import (
    MegaKernelCollectiveError,
    agree_or_abort,
    agree_preflight,
)
from vllm_ascend.models.glm5next.mega_kernel_torch_session import (
    MlaMetadataGroupBuffers,
    _contiguous_status_slab_view,
    _is_row_contiguous_strided,
    _PendingCommit,
    _resolve_in_graph_ssm_ops,
    reset_kda_status_slab,
)

logger = logging.getLogger(__name__)

_KDA_STATUS_BLOCK_WORDS = 128
_COMPACT_FULL_CHECK_INTERVAL = 64


def _is_self_contained_ssm(plan: Any) -> bool:
    """Return True when SSM state gather/commit is captured inside the FULL ACLGraph."""
    return bool(getattr(plan, "direct_live_ssm", False) or getattr(plan, "in_graph_ssm_commit", False))


def _cg_mode_name(cg_mode: Any) -> str | None:
    return getattr(cg_mode, "name", None)


def _has_kv_transfer_group() -> bool:
    mod = sys.modules.get("vllm.distributed.kv_transfer")
    if mod is not None:
        fn = getattr(mod, "has_kv_transfer_group", None)
        return bool(fn()) if callable(fn) else False
    try:
        from vllm.distributed.kv_transfer import has_kv_transfer_group

        return bool(has_kv_transfer_group())
    except ImportError:
        return False


def _current_stream(device: Any) -> Any:
    if hasattr(torch, "npu") and hasattr(torch.npu, "current_stream"):
        return torch.npu.current_stream(device)
    raise RuntimeError("NPU stream provider is unavailable")


def _default_manager_cls() -> type:
    from vllm_ascend.worker.v2.aclgraph_utils import ModelAclGraphManager

    return ModelAclGraphManager


def _find_base_capture_cls(manager_cls: type) -> type | None:
    """Locate the ancestor class implementing ``capture(self, create_forward_fn, ...)``."""
    for base in manager_cls.__mro__[1:]:
        if "capture" not in base.__dict__:
            continue
        fn = base.__dict__["capture"]
        if not callable(fn):
            continue
        params = list(inspect.signature(fn).parameters)
        if len(params) >= 2 and params[1] == "create_forward_fn":
            return base
    return None


@dataclass
class SlotGroupBuffers:
    """Static staging buffers shared by target layers in one KV cache group."""

    conv_slots_i64: torch.Tensor
    rec_init_slots_i64: torch.Tensor
    conv_offsets_i64: torch.Tensor | None
    spec_rec_slots_i64: torch.Tensor | None
    state_indices_i32: torch.Tensor | None = None
    conv_offsets_i32: torch.Tensor | None = None
    spec_rec_slots_i32: torch.Tensor | None = None


@dataclass
class FullGraphPlan:
    """Pinned geometry bindings and static staging buffers for one captured FULL graph."""

    desc: Any
    padded_rows: int
    tokens_per_req: int
    padded_tokens: int
    stream_ptr: int
    bucket_key: tuple[int, int]
    bucket: Any
    layer_bindings: dict[int, Any]
    conv_slots_i64: torch.Tensor
    rec_init_slots_i64: torch.Tensor
    conv_offsets_i64: torch.Tensor | None
    spec_rec_slots_i64: torch.Tensor | None
    layer_slot_groups: dict[int, Any] = field(default_factory=dict)
    slot_groups: dict[Any, SlotGroupBuffers] = field(default_factory=dict)
    status_slab_view: torch.Tensor | None = None
    mla_status_slab_view: torch.Tensor | None = None
    direct_live_ssm: bool = False
    in_graph_ssm_commit: bool = False
    verified_once: bool = False
    active_preflight_verified_once: bool = False
    replay_count: int = 0
    last_active_rows: int = 0
    group_rep_layers: list[tuple[Any, Any]] = field(default_factory=list)
    mla_layers: list[tuple[Any, Any]] = field(default_factory=list)
    direct_prev_layers: frozenset[int] = frozenset()
    direct_next_layers: frozenset[int] = frozenset()
    rep_live_ptrs: dict[int, tuple[int, int]] = field(default_factory=dict)
    rep_live_layouts: dict[int, tuple[Any, ...]] = field(default_factory=dict)
    mla_live_ptrs: dict[int, tuple[int, int, int]] = field(default_factory=dict)
    mla_live_layouts: dict[int, tuple[Any, ...]] = field(default_factory=dict)
    layer_mla_meta_groups: dict[int, Any] = field(default_factory=dict)
    mla_meta_groups: dict[Any, MlaMetadataGroupBuffers] = field(default_factory=dict)
    requires_sync_mla_status: bool | None = None
    tbatch_fusion: bool = False
    kda_tbatch_fusion: bool = False
    mla_tbatch_fusion: bool = False
    extra_bucket_keys: tuple[tuple[int, int], ...] = ()
    kda_state_commit_mode: str = "direct_spec_slots"
    fast_kda_layers: list[tuple[Any, Any, bool]] | None = field(default=None, init=False)

    @property
    def is_single_launch_plan(self) -> bool:
        """Return True when each layer runs in one kernel launch (T=1 or Key-31 T>1 fusion)."""
        return self.tokens_per_req == 1 or self.tbatch_fusion

    @property
    def is_self_contained_ssm(self) -> bool:
        """Return True when SSM state gather/commit is captured inside the FULL ACLGraph."""
        return self.direct_live_ssm or self.in_graph_ssm_commit

    def set_inactive_capture_rows(self) -> None:
        self.bucket.set_active_rows(0)
        for slot_bufs in self.slot_groups.values():
            if slot_bufs.state_indices_i32 is not None:
                slot_bufs.state_indices_i32.fill_(-1)
            if slot_bufs.conv_offsets_i32 is not None:
                slot_bufs.conv_offsets_i32.zero_()
            if slot_bufs.spec_rec_slots_i32 is not None:
                slot_bufs.spec_rec_slots_i32.fill_(-1)
            slot_bufs.conv_slots_i64.fill_(-1)
            slot_bufs.rec_init_slots_i64.fill_(-1)
            if slot_bufs.spec_rec_slots_i64 is not None:
                slot_bufs.spec_rec_slots_i64.fill_(-1)
            if slot_bufs.conv_offsets_i64 is not None:
                slot_bufs.conv_offsets_i64.zero_()
        reset_shared_ids: set[int] = set()
        for mla_layer, _ in self.mla_layers:
            binding = self.layer_bindings.get(mla_layer.layer_idx)
            if binding is None:
                continue
            shared_bufs = getattr(binding, "shared_meta_bufs", None)
            if shared_bufs is not None:
                sid = id(shared_bufs)
                if sid not in reset_shared_ids:
                    reset_shared_ids.add(sid)
                    shared_bufs.set_inactive_rows()
                continue
            if getattr(binding, "row_valid_buf", None) is not None:
                binding.row_valid_buf.zero_()
            if getattr(binding, "slot_mapping_buf", None) is not None:
                binding.slot_mapping_buf.fill_(-1)
            if getattr(binding, "idx_slot_mapping_buf", None) is not None:
                binding.idx_slot_mapping_buf.fill_(-1)
            if getattr(binding, "idx_tail_slot_mapping_buf", None) is not None:
                binding.idx_tail_slot_mapping_buf.fill_(-1)
            if getattr(binding, "seq_lens_buf", None) is not None:
                binding.seq_lens_buf.zero_()
            if getattr(binding, "positions_buf", None) is not None:
                binding.positions_buf.zero_()
            if getattr(binding, "block_table_buf", None) is not None:
                binding.block_table_buf.fill_(-1)
            if getattr(binding, "idx_block_table_buf", None) is not None:
                binding.idx_block_table_buf.fill_(-1)
            if getattr(binding, "idx_tail_block_table_buf", None) is not None:
                binding.idx_tail_block_table_buf.fill_(-1)
            if getattr(binding, "spec_slot_mapping_buf", None) is not None:
                binding.spec_slot_mapping_buf.fill_(-1)
            if getattr(binding, "spec_idx_slot_mapping_buf", None) is not None:
                binding.spec_idx_slot_mapping_buf.fill_(-1)
            if getattr(binding, "spec_idx_tail_slot_mapping_buf", None) is not None:
                binding.spec_idx_tail_slot_mapping_buf.fill_(-1)
            if getattr(binding, "spec_seq_lens_buf", None) is not None:
                binding.spec_seq_lens_buf.zero_()
            if getattr(binding, "spec_positions_buf", None) is not None:
                binding.spec_positions_buf.zero_()
            if hasattr(binding, "last_active_rows"):
                binding.last_active_rows = 0
                binding.last_kv_bt_cols = 0
                binding.last_idx_bt_cols = 0
                binding.last_tail_bt_cols = 0
        self.last_active_rows = 0

    def slot_buffers_for(self, layer_idx: int) -> SlotGroupBuffers:
        if layer_idx in self.layer_slot_groups:
            return self.slot_groups[self.layer_slot_groups[layer_idx]]
        return SlotGroupBuffers(
            conv_slots_i64=self.conv_slots_i64,
            rec_init_slots_i64=self.rec_init_slots_i64,
            conv_offsets_i64=self.conv_offsets_i64,
            spec_rec_slots_i64=self.spec_rec_slots_i64,
        )


class MegaKernelGraphController:
    """Coordinate FULL ACLGraph capture, static buffer staging, replay validation, and fallback."""

    def __init__(
        self,
        *,
        runner: Any,
        gate: Any,
        coordinator: Any,
        pool: Any,
        layer_entries: list[tuple[Any, Any]],
        abi: Any,
        world: int,
        control_device: Any,
        control_group: Any,
        dp_size: int = 1,
        manager_cls: type | None = None,
        direct_live_ssm: bool = False,
        fast_full_graph_replay: bool = False,
        status_check_interval: int = 0,
        dp_async_status_check: bool = False,
        mla_require_sync_status: bool = False,
        dp_compact_status: bool = False,
        bypass_single_row_megakernel: bool = False,
        zero_copy_kda_exit: bool = True,
        zero_copy_kda_entry: bool = False,
        compact_mhc_boundary: bool = False,
        compact_mhc_exit_static: bool = True,
        share_kda_state_indices: bool = False,
        enable_mtp_tbatch_fusion: bool = False,
        kda_state_commit_mode: str = "direct_spec_slots",
    ) -> None:
        self.runner = runner
        self.gate = gate
        self.coordinator = coordinator
        self.pool = pool
        self.layer_entries = list(layer_entries)
        self._layer_backends: dict[int, Any] = {layer.layer_idx: backend for layer, backend in self.layer_entries}
        self._has_kda_layers: bool = any(getattr(lyr, "layer_kind", None) != "mla" for lyr, _ in self.layer_entries)
        self._kda_skip_unused_diag: bool = any(
            bool(
                getattr(b, "skip_unused_diag_outputs", False)
                or getattr(getattr(b, "session", None), "skip_unused_diag_outputs", False)
                or getattr(getattr(getattr(b, "session", None), "config", None), "skip_unused_diag_outputs", False)
            )
            for lyr, b in self.layer_entries
            if getattr(lyr, "layer_kind", None) != "mla"
        )
        self.abi = abi
        self.world = int(world)
        self.dp_size = max(1, int(dp_size))
        self.control_device = torch.device(control_device)
        self.control_group = control_group
        self.manager_cls = manager_cls if manager_cls is not None else _default_manager_cls()
        self.direct_live_ssm = bool(direct_live_ssm)
        self.fast_full_graph_replay = bool(fast_full_graph_replay)
        self.status_check_interval = int(status_check_interval)
        self.dp_async_status_check = bool(dp_async_status_check)
        self.mla_require_sync_status = bool(mla_require_sync_status)
        self.dp_compact_status = bool(dp_compact_status)
        self.bypass_single_row_megakernel = bool(bypass_single_row_megakernel)
        self.zero_copy_kda_exit = bool(zero_copy_kda_exit)
        self.zero_copy_kda_entry = bool(zero_copy_kda_entry)
        self.compact_mhc_boundary = bool(compact_mhc_boundary)
        self.compact_mhc_exit_static = bool(compact_mhc_exit_static)
        self.share_kda_state_indices = bool(share_kda_state_indices)
        self.enable_mtp_tbatch_fusion = bool(enable_mtp_tbatch_fusion)
        if kda_state_commit_mode not in ("direct_spec_slots", "checkpoint_replay"):
            raise ValueError(f"unsupported kda_state_commit_mode: {kda_state_commit_mode!r}")
        self.kda_state_commit_mode = str(kda_state_commit_mode)
        if self.status_check_interval < 0:
            raise ValueError("status_check_interval must be >= 0")

        if self.dp_compact_status and self.dp_size > 1 and self.dp_async_status_check:
            self.status_check_interval = self.status_check_interval or _COMPACT_FULL_CHECK_INTERVAL
            logger.warning(
                "dp_compact_status samples one word per KDA status block between full checks (interval=%d). "
                "Transient errors in unsampled words may be missed until the kernel provides an error summary.",
                self.status_check_interval,
            )

        self._plans: dict[Any, FullGraphPlan] = {}
        self._captured_mk_descs: set[Any] = set()
        self._verified_fast_descs: dict[Any, int] = {}
        self._active_capture_plan: contextvars.ContextVar[FullGraphPlan | None] = contextvars.ContextVar(
            "megakernel_active_full_capture_plan", default=None
        )
        self._installed = False
        self._closed = False
        self._capture_lock = threading.Lock()
        self._originals: dict[str, Any] = {}
        self._wrappers: dict[str, Any] = {}
        self._async_status_ring_size: int = 4
        self._async_status_hosts: list[torch.Tensor] | None = None
        self._async_status_events: list[Any] = [None] * self._async_status_ring_size
        self._async_status_event_pool: list[Any] | None = None
        self._async_status_event_cls: Any = None
        self._async_status_streams: list[Any] = [None] * self._async_status_ring_size
        self._async_status_pending: list[bool] = [False] * self._async_status_ring_size
        self._async_status_seq: list[int] = [0] * self._async_status_ring_size
        self._async_status_cursor: int = 0
        self._async_status_submit_seq: int = 0
        self._last_status_stream: Any = None
        self._sticky_async_status_error: Exception | None = None
        self._native_release_failed: bool = False

    @property
    def _effective_fast_replay(self) -> bool:
        return bool(self.fast_full_graph_replay and self.dp_size == 1)

    def _plan_requires_sync_mla_status(self, plan: FullGraphPlan) -> bool:
        """Return precomputed MLA sync status flag (fast O(1) False on KDA-only plans)."""
        cached = getattr(plan, "requires_sync_mla_status", None)
        if cached is not None:
            return cached
        if not getattr(plan, "mla_layers", None):
            return False
        return bool(self.mla_require_sync_status)

    @property
    def has_unconfirmed_async_dma(self) -> bool:
        return any(self._async_status_pending)

    @property
    def has_unconfirmed_teardown(self) -> bool:
        return self.has_unconfirmed_async_dma or self._native_release_failed

    def check_captured_plan_intact(self, desc: Any) -> None:
        """Raise MegaKernelCollectiveError when a captured MK descriptor lost its live plan (CR-01)."""
        if desc is None or not self._is_captured_mk_desc(desc):
            return
        try:
            has_plan = desc in self._plans
        except TypeError:
            has_plan = False
        if not has_plan:
            if hasattr(self.pool, "_mark_sessions_failed"):
                self.pool._mark_sessions_failed()
            raise MegaKernelCollectiveError("captured MegaKernel FULL graph descriptor lost its live plan; abort job")

    def _is_verified_fast_desc(self, desc: Any) -> bool:
        if desc is None or not self._verified_fast_descs:
            return False
        try:
            return desc in self._verified_fast_descs
        except TypeError:
            return False

    def active_capture_plan(self) -> FullGraphPlan | None:
        return self._active_capture_plan.get()

    def _can_use_uncoordinated_fast_replay(self, plan: FullGraphPlan) -> bool:
        """Restrict uncoordinated MLA fast replay to world==1; multi-rank MLA plans coordinate every step."""
        return bool(
            self._effective_fast_replay
            and _is_self_contained_ssm(plan)
            and plan.verified_once
            and (plan.tokens_per_req == 1 or bool(getattr(plan, "tbatch_fusion", False)))
            and (self.world <= 1 or not plan.mla_layers)
        )

    def _can_use_kda_tbatch_fusion(self, padded_rows: int, tokens_per_req: int) -> bool:
        """Return True iff KDA layers can run opt-in Key-31 single-launch T>1 fusion."""
        if not self.enable_mtp_tbatch_fusion:
            return False
        if not can_use_mtp_tbatch_fusion(padded_rows, tokens_per_req):
            return False
        kda_sessions = [
            getattr(backend, "session", None)
            for layer, backend in self.layer_entries
            if getattr(layer, "layer_kind", None) != "mla"
        ]
        if not kda_sessions:
            return False
        for session in kda_sessions:
            if not bool(getattr(session, "supports_tbatch_fusion", False)):
                return False
            cfg = getattr(session, "config", None)
            if not bool(getattr(cfg, "routed_moe_tp", False)) or not bool(getattr(cfg, "native_shared", False)):
                return False
        return True

    def _can_use_mla_tbatch_fusion(self, padded_rows: int, tokens_per_req: int) -> bool:
        """Return True iff MLA layers can run opt-in Key-31 single-launch T>1 fusion."""
        if not self.enable_mtp_tbatch_fusion:
            return False
        if not can_use_mtp_tbatch_fusion(padded_rows, tokens_per_req):
            return False
        mla_sessions = [
            getattr(backend, "session", None)
            for layer, backend in self.layer_entries
            if getattr(layer, "layer_kind", None) == "mla"
        ]
        if not mla_sessions:
            return False
        return all(bool(getattr(session, "supports_tbatch_fusion", False)) for session in mla_sessions)

    def _can_use_tbatch_fusion(self, padded_rows: int, tokens_per_req: int) -> bool:
        """Return True iff opt-in Key-31 single-launch T>1 fusion is active and supported by all sessions."""
        if not self.enable_mtp_tbatch_fusion:
            return False
        if not can_use_mtp_tbatch_fusion(padded_rows, tokens_per_req):
            return False
        for _, backend in self.layer_entries:
            session = getattr(backend, "session", None)
            if not bool(getattr(session, "supports_tbatch_fusion", False)):
                return False
        return True

    def is_verified_fast_replay(self, desc: Any) -> bool:
        """Return True when desc is a verified self-contained FULL graph step eligible to skip per-step Gloo."""
        if self.dp_size > 1 or not self.fast_full_graph_replay or desc is None:
            return False
        try:
            plan = self._plans.get(desc)
        except TypeError:
            plan = None
        if plan is None:
            # CR-01: When a captured descriptor loses its live plan on one DP=1 rank,
            # match the peer group's scheduler-agreement skip/enter schedule so this
            # rank never hangs in an unmatched 35-word agreement collective.
            if self._is_captured_mk_desc(desc):
                if self._is_verified_fast_desc(desc):
                    last_cnt = self._verified_fast_descs[desc]
                    if self.status_check_interval > 0 and (last_cnt + 1) % self.status_check_interval == 0:
                        if hasattr(self.pool, "_mark_sessions_failed"):
                            self.pool._mark_sessions_failed()
                        raise MegaKernelCollectiveError(
                            "captured MegaKernel FULL graph descriptor lost its live plan; abort job"
                        )
                    return True
                if hasattr(self.pool, "_mark_sessions_failed"):
                    self.pool._mark_sessions_failed()
                raise MegaKernelCollectiveError(
                    "captured MegaKernel FULL graph descriptor lost its live plan; abort job"
                )
            return False
        if not self._can_use_uncoordinated_fast_replay(plan):
            return False
        with suppress(TypeError):
            self._verified_fast_descs[desc] = plan.replay_count
        return not (self.status_check_interval > 0 and (plan.replay_count + 1) % self.status_check_interval == 0)

    def can_skip_non_decode_step_agreement(self, desc: Any) -> bool:
        """Return True when a non-FULL step (prefill/mixed chunk) may skip per-step Gloo agreement."""
        if self.dp_size > 1 or not self.fast_full_graph_replay or desc is None:
            return False
        return _cg_mode_name(getattr(desc, "cg_mode", None)) != "FULL"

    def _resolve_capture_stream(self, manager: Any, desc: Any) -> Any:
        stream_fn = getattr(manager, "_capture_stream", None)
        if callable(stream_fn):
            return stream_fn(desc)
        capture_stream = getattr(manager, "capture_stream", None)
        if capture_stream is not None and hasattr(capture_stream, "npu_stream"):
            return capture_stream
        return _current_stream(self.pool.device)

    def _is_target_manager(self, manager: Any) -> bool:
        if getattr(manager, "model_runner", None) is not self.runner:
            return False
        runner_mgr = getattr(self.runner, "cudagraph_manager", None)
        return runner_mgr is None or runner_mgr is manager

    def is_desc_eligible(self, desc: Any) -> tuple[bool, int, int, str]:
        if _cg_mode_name(getattr(desc, "cg_mode", None)) != "FULL":
            return False, 0, 0, "descriptor is not FULL mode"
        if getattr(desc, "num_ubatches", 1) not in (None, 1):
            return False, 0, 0, "microbatching is unsupported"
        if getattr(desc, "num_active_loras", 0) not in (None, 0):
            return False, 0, 0, "LoRA graph capture is unsupported"
        tokens_per_req = getattr(desc, "uniform_token_count", None)
        padded_rows = getattr(desc, "num_reqs", None)
        num_tokens = getattr(desc, "num_tokens", None)
        if (
            type(tokens_per_req) is not int
            or tokens_per_req < 1
            or type(padded_rows) is not int
            or padded_rows < 1
            or type(num_tokens) is not int
            or padded_rows * tokens_per_req != num_tokens
        ):
            return False, 0, 0, "descriptor is not a uniform (num_reqs, uniform_token_count) graph"
        # A descriptor owns a single graph. Vote for native capture on all ranks here,
        # never switch graphs at replay based on rank-local active rows (including dummies).
        if self.bypass_single_row_megakernel and padded_rows == tokens_per_req == 1:
            return False, 0, 0, "single-row decode uses native FULL graph"
        if padded_rows > self.abi.max_rows_per_source or padded_rows * self.world > self.abi.max_total_rows:
            return False, 0, 0, "descriptor rows exceed reviewed ABI capacity"
        if _has_kv_transfer_group():
            return False, 0, 0, "KV transfer connector is unsupported"
        if tokens_per_req > 1:
            spec_cfg = getattr(getattr(self.runner, "vllm_config", None), "speculative_config", None)
            if spec_cfg is not None and getattr(spec_cfg, "enable_adaptive_verification", False):
                return False, 0, 0, "adaptive verification is unsupported"
            cache_cfg = getattr(getattr(self.runner, "vllm_config", None), "cache_config", None)
            if getattr(cache_cfg, "use_replayssm", False):
                return False, 0, 0, "RecoverSSM speculative verification is unsupported"
        for layer, backend in self.layer_entries:
            kind = getattr(layer, "layer_kind", None)
            is_moe_layer = getattr(layer, "_mlp_is_moe", False) is True
            is_dense_kda = kind == "kda" and getattr(layer, "_megakernel_dense_tp", False) is True
            if (
                kind not in ("kda", "mla")
                or (not is_moe_layer and not is_dense_kda)
                or getattr(layer, "mhc", False) is not True
                or getattr(layer, "is_mtp_layer", True) is not False
                or getattr(layer, "is_sequence_parallel", True) is not False
            ):
                return False, 0, 0, f"layer {getattr(layer, 'layer_idx', '?')} is unsupported"
            attn = layer.self_attn
            if kind == "kda":
                if getattr(attn, "pcp_size", None) != 1 or getattr(attn, "projection_tp", None) is not None:
                    return False, 0, 0, "PCP and projection TP are unsupported"
                if getattr(attn, "use_recoverssm", False):
                    return False, 0, 0, "RecoverSSM is unsupported"
                if not hasattr(backend.session, "forward_layer_graph"):
                    return False, 0, 0, "session lacks forward_layer_graph"
            else:
                if getattr(attn, "pcp_size", 1) not in (None, 1) or getattr(attn, "dcp_size", 1) not in (None, 1):
                    return False, 0, 0, "MLA FULL graph does not support PCP/DCP"
                if int(getattr(attn, "qk_rope_head_dim", 0)) != 0:
                    return False, 0, 0, "MLA FULL graph requires pure NoPE (qk_rope_head_dim == 0)"
                if not hasattr(backend, "forward_layer_graph"):
                    return False, 0, 0, "MLA backend lacks forward_layer_graph"
            if getattr(layer.mlp, "enable_eplb", False):
                return False, 0, 0, "dynamic EPLB is unsupported"
        return True, padded_rows, tokens_per_req, "eligible"

    def _reserve_capture_pools(self, manager: Any) -> None:
        capture_descs = getattr(manager, "_capture_descs", None)
        if not isinstance(capture_descs, dict):
            return
        max_full_rows = 0
        max_spec_rows = 0
        max_tokens_per_req = 1
        max_tbatch_packed_rows = 0
        max_unrolled_spec_rows = 0
        max_unrolled_tpr = 1
        for mode, descs in capture_descs.items():
            if _cg_mode_name(mode) != "FULL":
                continue
            for desc in descs:
                eligible, padded_rows, tokens_per_req, _ = self.is_desc_eligible(desc)
                if not eligible:
                    continue
                max_full_rows = max(max_full_rows, padded_rows)
                if tokens_per_req > 1:
                    max_spec_rows = max(max_spec_rows, padded_rows)
                    max_tokens_per_req = max(max_tokens_per_req, tokens_per_req)
                    if self._can_use_kda_tbatch_fusion(padded_rows, tokens_per_req):
                        max_tbatch_packed_rows = max(max_tbatch_packed_rows, padded_rows * tokens_per_req)
                    else:
                        max_unrolled_spec_rows = max(max_unrolled_spec_rows, padded_rows)
                        max_unrolled_tpr = max(max_unrolled_tpr, tokens_per_req)
        max_prov_rows = max(max_full_rows, max_tbatch_packed_rows)
        if max_prov_rows > 0:
            skip_prov_reserve = (
                max_tokens_per_req == 1
                and max_tbatch_packed_rows == 0
                and self.direct_live_ssm
                and self._check_local_direct_live_ssm()[0]
            )
            if not skip_prov_reserve:
                for _, backend in self.layer_entries:
                    if hasattr(backend.session, "reserve_state_pools"):
                        backend.session.reserve_state_pools(max_prov_rows)
        if max_unrolled_tpr > 1 and max_unrolled_spec_rows > 0:
            for _, backend in self.layer_entries:
                if hasattr(backend.session, "reserve_spec_rec_pool"):
                    backend.session.reserve_spec_rec_pool(max_unrolled_spec_rows, max_unrolled_tpr)

    def _validate_capture_layers(self, padded_rows: int, tokens_per_req: int) -> None:
        del padded_rows
        for layer, backend in self.layer_entries:
            backend.validate_static_once(layer)
            if getattr(layer, "layer_kind", None) == "mla":
                from vllm_ascend.models.glm5next.mega_kernel_adapter import _validate_mla_cache_layouts

                kv_cache, idx_k_cache, idx_tail_cache = _extract_mla_kv_caches(layer)
                _validate_mla_cache_layouts(layer, kv_cache, idx_k_cache, idx_tail_cache, allow_unbound=False)
                if tokens_per_req > 1:
                    indexer = getattr(getattr(layer, "self_attn", None), "indexer", None)
                    min_ring_cap = max(4, int(getattr(indexer, "index_kpool", 4)) if indexer is not None else 4) + (
                        tokens_per_req - 1
                    )
                    if int(idx_tail_cache.shape[1]) < min_ring_cap:
                        raise UnsupportedDecode(
                            f"MLA idx_tail_cache ring capacity ({idx_tail_cache.shape[1]}) is insufficient for "
                            f"tokens_per_req={tokens_per_req} (requires >= {min_ring_cap})"
                        )
                continue
            cache = getattr(layer.self_attn, "kv_cache", None)
            if not isinstance(cache, (tuple, list)) or len(cache) != 2:
                raise UnsupportedDecode("KDA KV state pair is unavailable during graph capture")
            conv_state, recurrent_state = cache
            if getattr(layer.self_attn, "_conv_state_dim_first", False):
                conv_state = conv_state.transpose(-1, -2)
            heads = int(layer.self_attn.local_num_heads)
            if (
                not isinstance(conv_state, torch.Tensor)
                or not isinstance(recurrent_state, torch.Tensor)
                or conv_state.dtype != torch.bfloat16
                or recurrent_state.dtype != torch.float32
                or conv_state.ndim != 3
                or int(conv_state.shape[1]) < 3
                or int(conv_state.shape[2]) != heads * 384
                or (tokens_per_req > 1 and int(conv_state.shape[1]) < 2 + tokens_per_req)
                or recurrent_state.ndim != 4
                or tuple(recurrent_state.shape[1:]) != (heads, 128, 128)
            ):
                raise UnsupportedDecode("KDA KV state shape or dtype incompatible with MC2 graph capture")

    def _aux_hidden_state_layers(self) -> set[int]:
        layers: set[int] = set()
        model = getattr(self.runner, "model", None)
        for obj in (model, getattr(model, "model", None)):
            aux = getattr(obj, "aux_hidden_state_layers", None)
            if aux is not None:
                with suppress(TypeError):
                    layers.update(int(x) for x in aux)
        return layers

    def _kv_cache_prefix_to_group(self) -> dict[str, int]:
        kv_cache_config = getattr(self.runner, "kv_cache_config", None)
        groups = getattr(kv_cache_config, "kv_cache_groups", None)
        prefix_to_group: dict[str, int] = {}
        if groups is not None:
            try:
                for group_id, group in enumerate(groups):
                    for layer_name in getattr(group, "layer_names", ()) or ():
                        if isinstance(layer_name, str) and layer_name:
                            prefix_to_group[layer_name] = group_id
            except TypeError:
                pass
        return prefix_to_group

    def _resolve_layer_slot_groups(self) -> tuple[dict[int, Any], list[Any]]:
        prefix_to_group = self._kv_cache_prefix_to_group()
        layer_slot_groups: dict[int, Any] = {}
        group_keys: list[Any] = []
        seen_keys: set[Any] = set()
        for layer, _ in self.layer_entries:
            prefix = getattr(getattr(layer, "self_attn", None), "prefix", None)
            if isinstance(prefix, str) and prefix in prefix_to_group:
                group_key: Any = ("kv_group", prefix_to_group[prefix])
            else:
                group_key = ("layer", layer.layer_idx)
            layer_slot_groups[layer.layer_idx] = group_key
            if group_key not in seen_keys:
                seen_keys.add(group_key)
                group_keys.append(group_key)
        return layer_slot_groups, group_keys

    def _resolve_mla_metadata_groups(self) -> tuple[dict[int, Any], list[Any]]:
        """Group MLA layers that share KV, Indexer KPool, and Tail KV-cache groups."""
        prefix_to_group = self._kv_cache_prefix_to_group()
        layer_mla_groups: dict[int, Any] = {}
        group_keys: list[Any] = []
        seen_keys: set[Any] = set()
        for layer, _ in self.layer_entries:
            if getattr(layer, "layer_kind", None) != "mla":
                continue
            attn = getattr(layer, "self_attn", None)
            mla_inner = getattr(getattr(attn, "mla_attn", None), "mla_attn", None)
            mla_key = _resolve_mla_metadata_key(attn, mla_inner) if attn is not None else None
            indexer = getattr(attn, "indexer", None)
            k_mod = getattr(indexer, "k_cache", None)
            t_mod = getattr(indexer, "tail_cache", None)
            idx_key = getattr(k_mod, "layer_name", None) or getattr(k_mod, "prefix", None)
            tail_key = getattr(t_mod, "layer_name", None) or getattr(t_mod, "prefix", None)
            if (
                isinstance(mla_key, str)
                and isinstance(idx_key, str)
                and isinstance(tail_key, str)
                and mla_key in prefix_to_group
                and idx_key in prefix_to_group
                and tail_key in prefix_to_group
            ):
                gkey: Any = (
                    "mla_kv_group",
                    prefix_to_group[mla_key],
                    prefix_to_group[idx_key],
                    prefix_to_group[tail_key],
                )
            else:
                gkey = ("mla_layer", layer.layer_idx)
            layer_mla_groups[layer.layer_idx] = gkey
            if gkey not in seen_keys:
                seen_keys.add(gkey)
                group_keys.append(gkey)
        return layer_mla_groups, group_keys

    def _check_local_direct_live_ssm(
        self,
        *,
        tokens_per_req: int = 1,
        tbatch_fusion: bool = False,
    ) -> tuple[bool, bool, str | None]:
        """Return ``(eligible, uses_strided, reject_reason)`` for local KDA layers' live SSM direct writes."""
        uses_strided = False
        req_conv_width = (2 + int(tokens_per_req)) if (tbatch_fusion and tokens_per_req > 1) else 3
        for layer, backend in self.layer_entries:
            if getattr(layer, "layer_kind", None) == "mla":
                continue
            if getattr(layer.self_attn, "_conv_state_dim_first", False):
                return False, False, f"layer={layer.layer_idx} conv_state_dim_first=True"
            kv = getattr(layer.self_attn, "kv_cache", None)
            if not isinstance(kv, (tuple, list)) or len(kv) != 2:
                return False, False, f"layer={layer.layer_idx} kv_cache={type(kv).__name__}"
            cs, rs = kv
            heads = backend.session.heads_per_shard
            conv_width_ok = (
                int(cs.shape[1]) >= req_conv_width if (tbatch_fusion and tokens_per_req > 1) else int(cs.shape[1]) == 3
            )
            if (
                not isinstance(cs, torch.Tensor)
                or not isinstance(rs, torch.Tensor)
                or cs.dtype != torch.bfloat16
                or cs.ndim != 3
                or not conv_width_ok
                or int(cs.shape[2]) != heads * 384
                or cs.device != self.pool.device
                or rs.dtype != torch.float32
                or rs.ndim != 4
                or tuple(rs.shape[1:]) != (heads, 128, 128)
                or rs.device != self.pool.device
            ):
                return (
                    False,
                    False,
                    f"layer={layer.layer_idx} heads={heads} "
                    f"cs=({getattr(cs, 'shape', None)}, {getattr(cs, 'stride', lambda: None)()}, "
                    f"contig={getattr(cs, 'is_contiguous', lambda: None)()}, dtype={getattr(cs, 'dtype', None)}) "
                    f"rs=({getattr(rs, 'shape', None)}, {getattr(rs, 'stride', lambda: None)()}, "
                    f"contig={getattr(rs, 'is_contiguous', lambda: None)()}, dtype={getattr(rs, 'dtype', None)})",
                )
            if cs.is_contiguous() and rs.is_contiguous():
                continue
            if not (_is_row_contiguous_strided(cs) and _is_row_contiguous_strided(rs)):
                return (
                    False,
                    False,
                    f"layer={layer.layer_idx} non-row-contiguous SSM cache "
                    f"cs_stride={tuple(cs.stride())} rs_stride={tuple(rs.stride())}",
                )
            if not getattr(backend.session, "supports_strided_live_ssm", False):
                return (
                    False,
                    False,
                    f"layer={layer.layer_idx} strided live SSM cache requires updated megakernel_mhc_kda_moe "
                    "extension (supports_strided_live_ssm=False)",
                )
            if (
                int(cs.data_ptr()) % 32 != 0
                or (int(cs.stride(0)) * 2) % 32 != 0
                or int(rs.data_ptr()) % 32 != 0
                or (int(rs.stride(0)) * 4) % 32 != 0
            ):
                return (
                    False,
                    False,
                    f"layer={layer.layer_idx} strided SSM cache lacks 32-byte base or row-stride alignment",
                )
            uses_strided = True
        return True, uses_strided, None

    @staticmethod
    def _will_link_direct_prev(
        prev_layer: Any,
        prev_backend: Any,
        next_layer: Any,
        next_backend: Any,
        tokens_per_req: int,
        *,
        tbatch_fusion: bool = False,
        prev_tbatch: bool | None = None,
        next_tbatch: bool | None = None,
    ) -> bool:
        """Return True iff ``next_layer`` will statically bind ``prev_layer``'s output bank."""
        eff_prev_tb = tbatch_fusion if prev_tbatch is None else bool(prev_tbatch)
        eff_next_tb = tbatch_fusion if next_tbatch is None else bool(next_tbatch)
        return (
            (tokens_per_req == 1 or (eff_prev_tb and eff_next_tb))
            and next_layer.layer_idx > 0
            and next_layer.layer_idx == prev_layer.layer_idx + 1
            and prev_layer.layer_idx != getattr(prev_layer, "num_hidden_layers", -1) - 1
            and getattr(next_backend.session, "heads_per_shard", None)
            == getattr(prev_backend.session, "heads_per_shard", None)
            and (getattr(next_backend.session, "layer_ordinal", 0) & 1)
            != (getattr(prev_backend.session, "layer_ordinal", 0) & 1)
        )

    def prepare_capture_plan(self, desc: Any, stream: Any) -> FullGraphPlan | None:
        """Agree across ranks and prepare/pin geometry before FULL ACLGraph warmup & capture."""
        existing = self._plans.get(desc)
        if existing is not None:
            existing.set_inactive_capture_rows()
            return existing

        eligible, padded_rows, tokens_per_req, reason = self.is_desc_eligible(desc)
        local_error: Exception | None = None
        if eligible:
            try:
                self._validate_capture_layers(padded_rows, tokens_per_req)
            except Exception as exc:
                local_error = exc
        else:
            local_error = UnsupportedDecode(reason)

        scratch = self.pool.get_preflight_scratch()
        accepted = agree_preflight(
            local_error,
            eligible,
            self.control_device,
            self.control_group,
            scratch=scratch,
            unsupported_exc=UnsupportedDecode,
        )
        if not accepted:
            return None
        if local_error is not None:
            raise MegaKernelCollectiveError("group accepted an ineligible FULL graph descriptor")

        # Confirm every rank captures identical (padded_rows, tokens_per_req) before entering HCCL work.
        shape_bounds = torch.tensor(
            [padded_rows, -padded_rows, tokens_per_req, -tokens_per_req],
            dtype=torch.int32,
            device=self.control_device,
        )
        dist.all_reduce(shape_bounds, op=dist.ReduceOp.MAX, group=self.control_group)
        if int(shape_bounds[0].item()) != -int(shape_bounds[1].item()) or int(shape_bounds[2].item()) != -int(
            shape_bounds[3].item()
        ):
            raise MegaKernelCollectiveError("FULL graph capture geometry disagrees across ranks; abort job")

        has_kda = any(getattr(layer, "layer_kind", None) != "mla" for layer, _ in self.layer_entries)
        has_mla = any(getattr(layer, "layer_kind", None) == "mla" for layer, _ in self.layer_entries)
        local_kda_tbatch = self._can_use_kda_tbatch_fusion(padded_rows, tokens_per_req) if has_kda else False
        local_mla_tbatch = self._can_use_mla_tbatch_fusion(padded_rows, tokens_per_req) if has_mla else False
        local_direct = False
        local_direct_strided = False
        direct_reject_reason: str | None = None
        if self.direct_live_ssm and tokens_per_req == 1:
            local_direct, local_direct_strided, direct_reject_reason = self._check_local_direct_live_ssm(
                tokens_per_req=tokens_per_req,
                tbatch_fusion=False,
            )
        local_in_graph_commit = False
        in_graph_reject_reason: str | None = None
        if has_kda and tokens_per_req == 1 and (self.direct_live_ssm or self.fast_full_graph_replay):
            if _resolve_in_graph_ssm_ops(self.pool.device) is None:
                in_graph_reject_reason = "Triton state_index ops unavailable"
            else:
                local_in_graph_commit = True
                for layer, backend in self.layer_entries:
                    if getattr(layer, "layer_kind", None) == "mla":
                        continue
                    if getattr(layer.self_attn, "_conv_state_dim_first", False):
                        local_in_graph_commit = False
                        in_graph_reject_reason = f"layer={layer.layer_idx} conv_state_dim_first=True"
                        break
                    kv = getattr(layer.self_attn, "kv_cache", None)
                    if not isinstance(kv, (tuple, list)) or len(kv) != 2:
                        local_in_graph_commit = False
                        in_graph_reject_reason = f"layer={layer.layer_idx} kv_cache={type(kv).__name__}"
                        break
                    cs, rs = kv
                    heads = backend.session.heads_per_shard
                    cs_view = (
                        cs[:, :3, :] if (isinstance(cs, torch.Tensor) and cs.ndim == 3 and int(cs.shape[1]) > 3) else cs
                    )
                    if (
                        not isinstance(cs, torch.Tensor)
                        or not isinstance(rs, torch.Tensor)
                        or cs.dtype != torch.bfloat16
                        or cs.ndim != 3
                        or int(cs.shape[1]) < 3
                        or int(cs.shape[2]) != heads * 384
                        or not _is_row_contiguous_strided(cs_view)
                        or cs.device != self.pool.device
                        or rs.dtype != torch.float32
                        or rs.ndim != 4
                        or tuple(rs.shape[1:]) != (heads, 128, 128)
                        or not _is_row_contiguous_strided(rs)
                        or rs.device != self.pool.device
                    ):
                        local_in_graph_commit = False
                        cs_row_contig = (
                            _is_row_contiguous_strided(cs_view) if isinstance(cs_view, torch.Tensor) else False
                        )
                        rs_row_contig = _is_row_contiguous_strided(rs) if isinstance(rs, torch.Tensor) else False
                        in_graph_reject_reason = (
                            f"layer={layer.layer_idx} heads={heads} "
                            f"cs=({getattr(cs, 'shape', None)}, {getattr(cs, 'stride', lambda: None)()}, "
                            f"row_contig={cs_row_contig}, dtype={getattr(cs, 'dtype', None)}) "
                            f"rs=({getattr(rs, 'shape', None)}, {getattr(rs, 'stride', lambda: None)()}, "
                            f"row_contig={rs_row_contig}, dtype={getattr(rs, 'dtype', None)})"
                        )
                        break

        ssm_flags = torch.tensor(
            [
                1 if local_direct else 0,
                1 if local_in_graph_commit else 0,
                1 if local_kda_tbatch else 0,
                1 if local_mla_tbatch else 0,
            ],
            dtype=torch.int32,
            device=self.control_device,
        )
        dist.all_reduce(ssm_flags, op=dist.ReduceOp.MIN, group=self.control_group)
        use_kda_tbatch = bool(ssm_flags[2].item())
        use_mla_tbatch = bool(ssm_flags[3].item())
        use_tbatch = (
            (use_kda_tbatch if has_kda else True) and (use_mla_tbatch if has_mla else True) and (has_kda or has_mla)
        )
        use_direct = bool(ssm_flags[0].item()) and (tokens_per_req == 1)
        use_in_graph_commit = (not use_direct) and (tokens_per_req == 1) and bool(ssm_flags[1].item())
        if not use_direct and direct_reject_reason is not None:
            if use_in_graph_commit:
                logger.info(
                    "MegaKernel direct_live_ssm unavailable (%s); using in_graph_ssm_commit "
                    "with Triton strided gather/scatter inside FULL ACLGraph",
                    direct_reject_reason,
                )
            else:
                logger.warning("MegaKernel direct_live_ssm rejected: %s", direct_reject_reason)
        if not use_direct and not use_in_graph_commit and in_graph_reject_reason is not None:
            logger.warning("MegaKernel in_graph_ssm_commit rejected: %s", in_graph_reject_reason)

        prep_error: Exception | None = None
        plan: FullGraphPlan | None = None
        try:
            stream_ptr = int(stream.npu_stream)
            kda_packed_rows = padded_rows * tokens_per_req if use_kda_tbatch else padded_rows
            mla_packed_rows = padded_rows * tokens_per_req if use_mla_tbatch else padded_rows
            kda_bucket_key = (kda_packed_rows, stream_ptr)
            mla_bucket_key = (mla_packed_rows, stream_ptr)
            bucket_key = kda_bucket_key if has_kda else mla_bucket_key
            extra_bucket_keys: tuple[tuple[int, int], ...] = (
                (mla_bucket_key,) if (has_kda and has_mla and mla_bucket_key != kda_bucket_key) else ()
            )
            dev = self.pool.device
            layer_slot_groups, group_keys = self._resolve_layer_slot_groups()
            slot_groups: dict[Any, SlotGroupBuffers] = {}
            shared_state_indices_by_cap: dict[tuple[int, int], torch.Tensor] = {}
            group_caps: dict[Any, tuple[int, int]] = {}
            if use_direct and self.share_kda_state_indices:
                for layer, _ in self.layer_entries:
                    if getattr(layer, "layer_kind", None) == "mla":
                        continue
                    gkey = layer_slot_groups[layer.layer_idx]
                    if gkey not in group_caps:
                        cs, rs = layer.self_attn.kv_cache
                        group_caps[gkey] = (int(cs.shape[0]), int(rs.shape[0]))
            for gkey in group_keys:
                state_idx_buf: torch.Tensor | None = None
                if use_direct:
                    if self.share_kda_state_indices and gkey in group_caps:
                        cap_key = group_caps[gkey]
                        state_idx_buf = shared_state_indices_by_cap.get(cap_key)
                        if state_idx_buf is None:
                            state_idx_buf = aligned_empty((padded_rows, 2), torch.int32, dev).fill_(-1)
                            shared_state_indices_by_cap[cap_key] = state_idx_buf
                    else:
                        state_idx_buf = aligned_empty((padded_rows, 2), torch.int32, dev).fill_(-1)
                conv_off_i32 = (
                    aligned_empty((padded_rows,), torch.int32, dev).zero_() if (use_kda_tbatch and use_direct) else None
                )
                spec_rec_i32 = (
                    aligned_empty((padded_rows, tokens_per_req), torch.int32, dev).fill_(-1)
                    if (use_kda_tbatch and use_direct)
                    else None
                )
                slot_groups[gkey] = SlotGroupBuffers(
                    conv_slots_i64=torch.full((padded_rows,), -1, dtype=torch.int64, device=dev),
                    rec_init_slots_i64=torch.full((padded_rows,), -1, dtype=torch.int64, device=dev),
                    conv_offsets_i64=(
                        torch.zeros(padded_rows, dtype=torch.int64, device=dev) if tokens_per_req > 1 else None
                    ),
                    spec_rec_slots_i64=(
                        torch.full((padded_rows, tokens_per_req), -1, dtype=torch.int64, device=dev)
                        if tokens_per_req > 1
                        else None
                    ),
                    state_indices_i32=state_idx_buf,
                    conv_offsets_i32=conv_off_i32,
                    spec_rec_slots_i32=spec_rec_i32,
                )
            seen_rep_groups: set[Any] = set()
            group_rep_layers: list[tuple[Any, Any]] = []
            mla_layers: list[tuple[Any, Any]] = []
            for layer, backend in self.layer_entries:
                if getattr(layer, "layer_kind", None) == "mla":
                    mla_layers.append((layer, backend))
                    continue
                gkey = layer_slot_groups[layer.layer_idx]
                if gkey not in seen_rep_groups:
                    seen_rep_groups.add(gkey)
                    group_rep_layers.append((layer, backend))

            # Size MLA static block_table buffers from model max_model_len / cache block_size (min 1024 -> 128K).
            # AscendIndexerKPoolSpec can still grow up to mla_max_kv_blocks; match both widths to avoid overflow.
            vllm_cfg = getattr(self.runner, "vllm_config", None)
            max_model_len = int(getattr(getattr(vllm_cfg, "model_config", None), "max_model_len", 131072) or 131072)
            cache_blk = max(1, int(getattr(getattr(vllm_cfg, "cache_config", None), "block_size", 128) or 128))
            mla_max_kv_blocks = max(1024, (max_model_len + cache_blk - 1) // cache_blk)
            mla_max_idx_blocks = mla_max_kv_blocks

            layer_mla_meta_groups, mla_group_keys = self._resolve_mla_metadata_groups()
            mla_meta_groups: dict[Any, MlaMetadataGroupBuffers] = {}
            if mla_layers:
                # Only share buffers across groups whose sessions support shared_meta_bufs.
                can_share_mla_meta = True
                for _, mla_backend in mla_layers:
                    ens_fn = getattr(getattr(mla_backend, "session", None), "ensure_geometry", None)
                    if not callable(ens_fn):
                        can_share_mla_meta = False
                        break
                    try:
                        sig_params = inspect.signature(ens_fn).parameters
                        if "shared_meta_bufs" not in sig_params and not any(
                            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig_params.values()
                        ):
                            can_share_mla_meta = False
                            break
                    except (TypeError, ValueError):
                        can_share_mla_meta = False
                        break
                if can_share_mla_meta:
                    meta_bucket = (
                        self.pool.get_or_create_bucket(mla_packed_rows, stream_ptr)
                        if hasattr(self.pool, "get_or_create_bucket")
                        else None
                    )
                    for mgkey in mla_group_keys:
                        if meta_bucket is not None and hasattr(meta_bucket, "get_or_create_mla_meta_group"):
                            group_kwargs: dict[str, Any] = dict(
                                max_kv_blocks=mla_max_kv_blocks,
                                max_idx_blocks=mla_max_idx_blocks,
                                tail_bt_cols=2,
                            )
                            if tokens_per_req > 1:
                                group_kwargs["tokens_per_req"] = tokens_per_req
                            if use_mla_tbatch:
                                group_kwargs["tbatch_fusion"] = True
                                group_kwargs["batch_reqs"] = padded_rows
                            bufs = meta_bucket.get_or_create_mla_meta_group(
                                (tokens_per_req, use_mla_tbatch, mgkey), **group_kwargs
                            )
                            bufs.set_inactive_rows()
                            mla_meta_groups[mgkey] = bufs
                        else:
                            mla_meta_groups[mgkey] = MlaMetadataGroupBuffers.allocate(
                                padded_rows,
                                max_kv_blocks=mla_max_kv_blocks,
                                max_idx_blocks=mla_max_idx_blocks,
                                tail_bt_cols=2,
                                device=dev,
                                tokens_per_req=tokens_per_req,
                                tbatch_fusion=use_mla_tbatch,
                            )

            layer_bindings: dict[int, Any] = {}
            kda_bucket = None
            mla_bucket = None
            aux_layers = self._aux_hidden_state_layers()
            direct_prev_layers: set[int] = set()
            direct_next_layers: set[int] = set()
            compact_mhc_exit_count = 0
            prev_entry: tuple[Any, Any, Any] | None = None
            mla_live_ptrs: dict[int, tuple[int, int, int]] = {}
            mla_live_layouts: dict[int, tuple[Any, ...]] = {}
            for idx_i, (layer, backend) in enumerate(self.layer_entries):
                is_mla = getattr(layer, "layer_kind", None) == "mla"
                layer_uses_tbatch = use_mla_tbatch if is_mla else use_kda_tbatch
                prev_uses_tbatch = (
                    (use_mla_tbatch if getattr(prev_entry[0], "layer_kind", None) == "mla" else use_kda_tbatch)
                    if prev_entry is not None
                    else False
                )
                direct_prev_bank = None
                if (
                    prev_entry is not None
                    and self._will_link_direct_prev(
                        prev_entry[0],
                        prev_entry[1],
                        layer,
                        backend,
                        tokens_per_req,
                        prev_tbatch=prev_uses_tbatch,
                        next_tbatch=layer_uses_tbatch,
                    )
                    and getattr(prev_entry[2], "bank", None) is not None
                ):
                    direct_prev_bank = prev_entry[2].bank
                ensure_kwargs: dict[str, Any] = {}
                if direct_prev_bank is not None:
                    ensure_kwargs["direct_prev_bank"] = direct_prev_bank
                if is_mla:
                    kv_cache, idx_k_cache, idx_tail_cache = _extract_mla_kv_caches(layer)
                    mgkey = layer_mla_meta_groups.get(layer.layer_idx)
                    if mgkey is not None and mgkey in mla_meta_groups:
                        ensure_kwargs["shared_meta_bufs"] = mla_meta_groups[mgkey]
                    if tokens_per_req > 1:
                        ensure_kwargs["tokens_per_req"] = tokens_per_req
                    if use_mla_tbatch:
                        ensure_kwargs["tbatch_fusion"] = True
                    binding = backend.session.ensure_geometry(
                        padded_rows,
                        stream,
                        kv_cache=kv_cache,
                        idx_k_cache=idx_k_cache,
                        idx_tail_cache=idx_tail_cache,
                        max_kv_blocks=mla_max_kv_blocks,
                        max_idx_blocks=mla_max_idx_blocks,
                        tail_bt_cols=2,
                        total_layers_hint=max(1, len(mla_layers)),
                        **ensure_kwargs,
                    )
                    mla_live_ptrs[layer.layer_idx] = (
                        binding.kv_cache_ptr,
                        binding.idx_k_cache_ptr,
                        binding.idx_tail_cache_ptr,
                    )
                    mla_live_layouts[layer.layer_idx] = self._mla_live_cache_layout(
                        kv_cache, idx_k_cache, idx_tail_cache
                    )
                    mla_bucket = binding.bucket
                else:
                    next_layer_obj = self.layer_entries[idx_i + 1][0] if idx_i + 1 < len(self.layer_entries) else None
                    next_uses_tbatch = (
                        (use_mla_tbatch if getattr(next_layer_obj, "layer_kind", None) == "mla" else use_kda_tbatch)
                        if next_layer_obj is not None
                        else False
                    )
                    next_links_direct = idx_i + 1 < len(self.layer_entries) and self._will_link_direct_prev(
                        layer,
                        backend,
                        self.layer_entries[idx_i + 1][0],
                        self.layer_entries[idx_i + 1][1],
                        tokens_per_req,
                        prev_tbatch=use_kda_tbatch,
                        next_tbatch=next_uses_tbatch,
                    )
                    is_final_layer = layer.layer_idx == getattr(layer, "num_hidden_layers", -1) - 1
                    use_compact_mhc_exit = (
                        self.compact_mhc_exit_static
                        and self.zero_copy_kda_exit
                        and (tokens_per_req == 1 or use_kda_tbatch)
                        and kda_packed_rows > 1
                        and not is_final_layer
                        and not next_links_direct
                        and bool(getattr(getattr(backend.session, "config", None), "native_shared", False))
                    )
                    if use_compact_mhc_exit:
                        ensure_kwargs["compact_mhc_exit"] = True
                    gkey = layer_slot_groups[layer.layer_idx]
                    conv_state = layer.self_attn.kv_cache[0]
                    if getattr(layer.self_attn, "_conv_state_dim_first", False):
                        conv_state = conv_state.transpose(-1, -2)
                    recurrent_state = layer.self_attn.kv_cache[1]
                    if use_kda_tbatch:
                        ensure_kwargs["tokens_per_req"] = tokens_per_req
                        ensure_kwargs["tbatch_fusion"] = True
                        if use_direct:
                            ensure_kwargs["spec_rec_slots"] = slot_groups[gkey].spec_rec_slots_i32
                            ensure_kwargs["conv_offsets"] = slot_groups[gkey].conv_offsets_i32
                    if use_direct:
                        binding = backend.session.ensure_geometry(
                            padded_rows,
                            stream,
                            live_conv_state=conv_state,
                            live_recurrent_state=recurrent_state,
                            state_indices=slot_groups[gkey].state_indices_i32,
                            **ensure_kwargs,
                        )
                    else:
                        binding = backend.session.ensure_geometry(padded_rows, stream, **ensure_kwargs)
                        binding.bucket.get_conv_gather_indices(
                            int(conv_state.shape[1]), rows=(padded_rows if use_kda_tbatch else None)
                        )
                        if use_kda_tbatch:
                            binding.bucket.get_conv_init_scratch(padded_rows, backend.session.heads_per_shard)
                    if getattr(binding, "compact_mhc_exit", False):
                        compact_mhc_exit_count += 1
                    kda_bucket = binding.bucket
                if direct_prev_bank is not None and prev_entry is not None:
                    direct_prev_layers.add(layer.layer_idx)
                    if layer.layer_idx not in aux_layers:
                        direct_next_layers.add(prev_entry[0].layer_idx)
                if tokens_per_req > 1 and not use_kda_tbatch and not is_mla:
                    backend.session.ensure_spec_buffers(binding, tokens_per_req)
                layer_bindings[layer.layer_idx] = binding
                prev_entry = (layer, backend, binding)
            bucket = kda_bucket if kda_bucket is not None else mla_bucket
            assert bucket is not None
            kda_entries = [(lyr, b) for lyr, b in self.layer_entries if getattr(lyr, "layer_kind", None) != "mla"]
            # Always record capture-time live KDA cache pointers for every bound
            # KDA layer (including ordinary direct_live_ssm=False and T>1 plans),
            # because captured forward_layer_graph gathers directly from the live
            # cache addresses pinned at capture time.
            rep_live_ptrs: dict[int, tuple[int, int]] = {}
            rep_live_layouts: dict[int, tuple[Any, ...]] = {}
            for layer, _ in kda_entries:
                cs, rs = layer.self_attn.kv_cache
                rep_live_ptrs[layer.layer_idx] = (int(cs.data_ptr()), int(rs.data_ptr()))
                rep_live_layouts[layer.layer_idx] = self._kda_live_cache_layout(layer, cs, rs)
            self.pool.pin_geometry(bucket_key)
            for ek in extra_bucket_keys:
                self.pool.pin_geometry(ek)
            first_bufs = slot_groups[group_keys[0]]
            if tokens_per_req == 1 or use_kda_tbatch:
                status_slab_view = (
                    _contiguous_status_slab_view(
                        [
                            getattr(layer_bindings[layer.layer_idx], "status_slab_slice", None)
                            for layer, _ in kda_entries
                        ],
                        [
                            getattr(layer_bindings[layer.layer_idx], "status_slab_owner", None)
                            for layer, _ in kda_entries
                        ],
                    )
                    if kda_entries
                    else None
                )
            else:
                kda_spec_slices = []
                kda_spec_owners = []
                for layer, _ in kda_entries:
                    spec_map = getattr(layer_bindings[layer.layer_idx], "spec_buffers", None)
                    sb = spec_map.get(tokens_per_req) if isinstance(spec_map, dict) else None
                    kda_spec_slices.append(getattr(sb, "status_slab_slice", None))
                    kda_spec_owners.append(getattr(sb, "status_slab_owner", None))
                status_slab_view = (
                    _contiguous_status_slab_view(kda_spec_slices, kda_spec_owners) if kda_entries else None
                )
            if tokens_per_req == 1 or use_mla_tbatch:
                mla_status_slab_view = (
                    _contiguous_status_slab_view(
                        [
                            getattr(layer_bindings[layer.layer_idx], "status_slab_slice", None)
                            for layer, _ in mla_layers
                        ],
                        [
                            getattr(layer_bindings[layer.layer_idx], "status_slab_owner", None)
                            for layer, _ in mla_layers
                        ],
                    )
                    if mla_layers
                    else None
                )
            else:
                mla_spec_slices = []
                mla_spec_owners = []
                for layer, _ in mla_layers:
                    slc_map = getattr(layer_bindings[layer.layer_idx], "spec_status_slab_slices", None)
                    own_map = getattr(layer_bindings[layer.layer_idx], "spec_status_slab_owners", None)
                    mla_spec_slices.append(slc_map.get(tokens_per_req) if isinstance(slc_map, dict) else None)
                    mla_spec_owners.append(own_map.get(tokens_per_req) if isinstance(own_map, dict) else None)
                mla_status_slab_view = (
                    _contiguous_status_slab_view(mla_spec_slices, mla_spec_owners) if mla_layers else None
                )
            if status_slab_view is not None:
                reset_kda_status_slab(
                    status_slab_view,
                    kda_packed_rows,
                    skip_unused_diag=self._kda_skip_unused_diag,
                    zero_full=True,
                )
            if mla_status_slab_view is not None:
                mla_status_slab_view.fill_(-(2**31))
            plan = FullGraphPlan(
                desc=desc,
                padded_rows=padded_rows,
                tokens_per_req=tokens_per_req,
                padded_tokens=padded_rows * tokens_per_req,
                stream_ptr=stream_ptr,
                bucket_key=bucket_key,
                bucket=bucket,
                layer_bindings=layer_bindings,
                conv_slots_i64=first_bufs.conv_slots_i64,
                rec_init_slots_i64=first_bufs.rec_init_slots_i64,
                conv_offsets_i64=first_bufs.conv_offsets_i64,
                spec_rec_slots_i64=first_bufs.spec_rec_slots_i64,
                layer_slot_groups=layer_slot_groups,
                slot_groups=slot_groups,
                status_slab_view=status_slab_view,
                mla_status_slab_view=mla_status_slab_view,
                direct_live_ssm=use_direct,
                in_graph_ssm_commit=use_in_graph_commit,
                group_rep_layers=group_rep_layers,
                mla_layers=mla_layers,
                direct_prev_layers=frozenset(direct_prev_layers),
                direct_next_layers=frozenset(direct_next_layers),
                rep_live_ptrs=rep_live_ptrs,
                rep_live_layouts=rep_live_layouts,
                mla_live_ptrs=mla_live_ptrs,
                mla_live_layouts=mla_live_layouts,
                layer_mla_meta_groups=layer_mla_meta_groups,
                mla_meta_groups=mla_meta_groups,
                requires_sync_mla_status=bool(mla_layers) and bool(self.mla_require_sync_status),
                tbatch_fusion=use_tbatch,
                kda_tbatch_fusion=use_kda_tbatch,
                mla_tbatch_fusion=use_mla_tbatch,
                extra_bucket_keys=extra_bucket_keys,
                kda_state_commit_mode=self.kda_state_commit_mode,
            )
            # Warmup and capture run on padding rows (-1, -1) so dummy batches never mutate KV cache.
            plan.set_inactive_capture_rows()
            logger.info(
                "MegaKernel prepared FULL graph plan rows=%s tpr=%s tbatch_fusion=%s (kda=%s, mla=%s) "
                "kda_rows=%s mla_rows=%s direct_live_ssm=%s (strided=%s) in_graph_ssm_commit=%s "
                "fast_replay=%s direct_links=%s compact_mhc_exits=%s",
                padded_rows,
                tokens_per_req,
                use_tbatch,
                use_kda_tbatch,
                use_mla_tbatch,
                kda_packed_rows,
                mla_packed_rows,
                use_direct,
                use_direct and local_direct_strided,
                use_in_graph_commit,
                self.fast_full_graph_replay,
                len(direct_prev_layers),
                compact_mhc_exit_count,
            )
        except Exception as exc:
            prep_error = exc
        agree_or_abort(
            prep_error,
            self.control_device,
            self.control_group,
            "FULL graph geometry preparation",
            scratch=self.pool.get_agree_scratch(),
        )
        assert plan is not None
        self._plans[desc] = plan
        self._captured_mk_descs.add(desc)
        return plan

    @contextmanager
    def _intercept_capture_factory(self, manager: Any):
        base_cls = _find_base_capture_cls(type(manager))
        if base_cls is None:
            yield False
            return
        orig_base_capture = base_cls.capture
        controller = self

        @functools.wraps(orig_base_capture)
        def wrapped_base_capture(mgr_self: Any, create_forward_fn: Callable[..., Any], *args: Any, **kwargs: Any):
            if mgr_self is not manager:
                return orig_base_capture(mgr_self, create_forward_fn, *args, **kwargs)
            wrapped_factory = controller._wrap_create_forward_fn(mgr_self, create_forward_fn)
            return orig_base_capture(mgr_self, wrapped_factory, *args, **kwargs)

        base_cls.capture = wrapped_base_capture
        try:
            yield True
        finally:
            if getattr(base_cls, "capture", None) is wrapped_base_capture:
                base_cls.capture = orig_base_capture

    def _wrap_create_forward_fn(
        self, manager: Any, create_forward_fn: Callable[..., Callable[..., Any]]
    ) -> Callable[..., Callable[..., Any]]:
        controller = self

        def wrapped_factory(desc: Any, *factory_args: Any, **factory_kwargs: Any) -> Callable[..., Any]:
            forward_fn = create_forward_fn(desc, *factory_args, **factory_kwargs)
            if factory_args:
                warmup = bool(factory_args[0])
            elif "warmup" in factory_kwargs:
                warmup = bool(factory_kwargs["warmup"])
            else:
                warmup = desc not in controller._plans
            plan: FullGraphPlan | None = None
            if _cg_mode_name(getattr(desc, "cg_mode", None)) == "FULL":
                if warmup:
                    stream = controller._resolve_capture_stream(manager, desc)
                    plan = controller.prepare_capture_plan(desc, stream)
                else:
                    plan = controller._plans.get(desc)
                    if plan is not None:
                        plan.set_inactive_capture_rows()

            def wrapped_forward_fn(*fn_args: Any, **fn_kwargs: Any) -> Any:
                active_plan = plan if _cg_mode_name(getattr(desc, "cg_mode", None)) == "FULL" else None
                if active_plan is not None:
                    is_cap_fn = getattr(getattr(torch, "npu", None), "is_current_stream_capturing", None)
                    if callable(is_cap_fn) and is_cap_fn():
                        if warmup:
                            active_plan.set_inactive_capture_rows()
                        cur_stream = _current_stream(controller.pool.device)
                        cur_ptr = int(cur_stream.npu_stream)
                        if cur_ptr != active_plan.stream_ptr:
                            logger.warning(
                                "MegaKernel FULL graph capture stream mismatch (prepared=%s, capture=%s, rows=%s); "
                                "falling back to dynamic stream op during capture",
                                active_plan.stream_ptr,
                                cur_ptr,
                                active_plan.padded_rows,
                            )
                token = controller._active_capture_plan.set(active_plan)
                try:
                    return forward_fn(*fn_args, **fn_kwargs)
                finally:
                    controller._active_capture_plan.reset(token)

            return wrapped_forward_fn

        return wrapped_factory

    def _resolve_mla_positions(self, input_batch: Any) -> Any:
        positions = getattr(input_batch, "positions", None)
        if positions is None:
            positions = getattr(getattr(self.runner, "input_buffers", None), "positions", None)
        return positions

    @staticmethod
    def _validate_fast_kda_meta(
        meta: Any,
        actual_rows: int,
        dev: torch.device,
        *,
        require_qsl: bool,
        err_ctx: str,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if (
            meta is None
            or getattr(meta, "pcp_context", None) is not None
            or getattr(meta, "num_prefills", -1) != 0
            or getattr(meta, "num_spec_decodes", -1) != 0
            or getattr(meta, "num_decodes", -1) != actual_rows
            or getattr(meta, "num_actual_tokens", -1) != actual_rows
            or getattr(meta, "num_decode_tokens", -1) != actual_rows
        ):
            raise UnsupportedDecode(f"runtime KDA metadata incompatible with {err_ctx}")
        if require_qsl:
            qsl = getattr(meta, "non_spec_query_start_loc", None)
            if (
                not isinstance(qsl, torch.Tensor)
                or qsl.ndim != 1
                or qsl.numel() < actual_rows + 1
                or qsl.device != dev
                or qsl.dtype not in (torch.int32, torch.int64)
            ):
                raise UnsupportedDecode(f"invalid query_start_loc during {err_ctx}")
        decode = getattr(meta, "non_spec_decode_metadata", None)
        conv_slots = getattr(getattr(decode, "causal_conv1d", None), "cache_indices", None)
        rec_slots = getattr(meta, "non_spec_state_indices_tensor", None)
        if require_qsl:
            if isinstance(conv_slots, torch.Tensor) and conv_slots.ndim == 2 and int(conv_slots.shape[1]) == 1:
                conv_slots = conv_slots.squeeze(1)
            if isinstance(rec_slots, torch.Tensor) and rec_slots.ndim == 2 and int(rec_slots.shape[1]) == 1:
                rec_slots = rec_slots.squeeze(1)
        if (
            not isinstance(conv_slots, torch.Tensor)
            or not isinstance(rec_slots, torch.Tensor)
            or conv_slots.ndim != 1
            or rec_slots.ndim != 1
            or conv_slots.numel() < actual_rows
            or rec_slots.numel() < actual_rows
            or conv_slots.device != dev
            or rec_slots.device != dev
            or (
                require_qsl
                and (
                    conv_slots.dtype not in (torch.int32, torch.int64)
                    or rec_slots.dtype not in (torch.int32, torch.int64)
                )
            )
        ):
            raise UnsupportedDecode(f"invalid state slots during {err_ctx}")
        return conv_slots, rec_slots

    def _fast_preflight_replay(self, plan: FullGraphPlan) -> tuple[bool, Any, list[tuple[Any, Any]], Exception | None]:
        """Minimal-overhead replay preflight for self-contained SSM FULL graphs (direct or in-graph commit)."""
        try:
            if not self.gate.is_pure_decode():
                raise UnsupportedDecode(f"scheduler did not verify FULL replay step: {self.gate.current_step_reason()}")
            if self.gate.execution_mode() != "full_graph":
                raise UnsupportedDecode(f"unexpected execution mode during FULL replay: {self.gate.execution_mode()}")
            actual_rows = int(self.gate.current_step_actual_rows())
            physical_rows = int(self.gate.current_step_rows())
            tokens_per_req = int(self.gate.current_step_tokens_per_req())
            is_tbatch = (
                bool(getattr(plan, "kda_tbatch_fusion", getattr(plan, "tbatch_fusion", False)))
                and plan.tokens_per_req > 1
            )
            if (
                physical_rows != plan.padded_rows
                or tokens_per_req != plan.tokens_per_req
                or (tokens_per_req != 1 and not is_tbatch)
                or not 1 <= actual_rows <= plan.padded_rows
            ):
                raise UnsupportedDecode("step geometry differs from captured FULL graph plan")
            if _has_kv_transfer_group():
                raise UnsupportedDecode("MC2 adapter does not support a KV transfer connector")
            attn_metadata = getattr(getattr(self.runner, "model_state", None), "attn_metadata", None)
            if not isinstance(attn_metadata, dict):
                raise UnsupportedDecode("missing runtime attention metadata for FULL graph replay")
            dev = self.pool.device
            target_layers = (
                plan.group_rep_layers
                if plan.group_rep_layers
                else [entry for entry in self.layer_entries if getattr(entry[0], "layer_kind", None) != "mla"]
            )
            per_layer_decoded: list[tuple[Any, Any]] = []
            for layer, _ in target_layers:
                meta = attn_metadata.get(layer.self_attn.prefix)
                if not self._kda_live_cache_matches(plan, layer):
                    raise UnsupportedDecode(
                        "live SSM cache pointer changed, layout changed, or missing during fast FULL replay"
                    )
                if is_tbatch:
                    if (
                        meta is None
                        or getattr(meta, "pcp_context", None) is not None
                        or getattr(meta, "num_prefills", -1) != 0
                        or getattr(meta, "num_decodes", -1) != 0
                        or getattr(meta, "num_spec_decodes", -1) != actual_rows
                        or getattr(meta, "num_actual_tokens", -1) != actual_rows * tokens_per_req
                    ):
                        raise UnsupportedDecode("runtime KDA spec metadata incompatible with fast Key-31 FULL replay")
                    spec_meta = getattr(meta, "spec_decode_metadata", None)
                    conv_meta = getattr(spec_meta, "spec_causal_conv1d", None)
                    conv_raw = getattr(conv_meta, "cache_indices", None)
                    spec_states = getattr(meta, "spec_state_indices_tensor", None)
                    accepted = getattr(conv_meta, "num_accepted_tokens", None)
                    if accepted is None:
                        accepted = getattr(meta, "num_accepted_tokens", None)
                    if isinstance(conv_raw, torch.Tensor) and conv_raw.ndim == 2 and int(conv_raw.shape[1]) >= 1:
                        conv_raw = conv_raw[:, 0]
                    if (
                        not isinstance(conv_raw, torch.Tensor)
                        or not isinstance(spec_states, torch.Tensor)
                        or not isinstance(accepted, torch.Tensor)
                        or conv_raw.ndim != 1
                        or int(conv_raw.numel()) < actual_rows
                        or spec_states.ndim != 2
                        or int(spec_states.shape[0]) < actual_rows
                        or int(spec_states.shape[1]) < tokens_per_req
                        or accepted.ndim != 1
                        or int(accepted.numel()) < actual_rows
                        or conv_raw.device != dev
                        or spec_states.device != dev
                        or accepted.device != dev
                    ):
                        raise UnsupportedDecode("invalid spec state slots during fast Key-31 FULL replay")
                    conv_offsets = accepted[:actual_rows].to(torch.int64).sub(1).clamp_(min=0, max=tokens_per_req - 1)
                    spec_slice = spec_states[:actual_rows, :tokens_per_req].to(torch.int64)
                    rec_init = spec_slice.gather(1, conv_offsets.unsqueeze(1)).squeeze(1)
                    per_layer_decoded.append(
                        (
                            layer,
                            SimpleNamespace(
                                conv_slots_i64=conv_raw[:actual_rows],
                                recurrent_slots_i64=rec_init,
                                conv_offsets_i64=conv_offsets,
                                spec_rec_slots_i64=spec_slice,
                                actual_rows=actual_rows,
                                rows=plan.padded_rows,
                                tokens_per_req=tokens_per_req,
                            ),
                        )
                    )
                else:
                    conv_slots, rec_slots = self._validate_fast_kda_meta(
                        meta,
                        actual_rows,
                        dev,
                        require_qsl=False,
                        err_ctx="fast FULL replay",
                    )
                    per_layer_decoded.append(
                        (
                            layer,
                            SimpleNamespace(
                                conv_slots_i64=conv_slots,
                                recurrent_slots_i64=rec_slots,
                                actual_rows=actual_rows,
                                rows=plan.padded_rows,
                            ),
                        )
                    )
            for kda_layer, _ in self.layer_entries:
                if getattr(kda_layer, "layer_kind", None) != "mla" and not self._kda_live_cache_matches(
                    plan, kda_layer
                ):
                    raise UnsupportedDecode(
                        "live SSM cache pointer changed, layout changed, or missing during fast FULL replay"
                    )
            if not per_layer_decoded and not plan.mla_layers:
                raise UnsupportedDecode("no target layers for fast FULL replay")
            if plan.mla_layers:
                positions = self._resolve_mla_positions(self.gate.current_step_batch())
                per_layer_decoded.extend(
                    self._preflight_mla_layers(
                        plan, attn_metadata, positions, actual_rows=actual_rows, validate_static=False
                    )
                )
            return True, per_layer_decoded[0][1], per_layer_decoded, None
        except UnsupportedDecode as exc:
            return False, None, [], exc

    def _preflight_replay(self, plan: FullGraphPlan) -> tuple[bool, Any, list[tuple[Any, Any]], Exception | None]:
        if self._can_use_uncoordinated_fast_replay(plan):
            return self._fast_preflight_replay(plan)
        local_error: Exception | None = None
        per_layer_decoded: list[tuple[Any, Any]] = []
        scheduler_pure = bool(self.gate.is_pure_decode())
        try:
            if not scheduler_pure:
                raise UnsupportedDecode(f"scheduler did not verify FULL replay step: {self.gate.current_step_reason()}")
            if self.gate.execution_mode() != "full_graph":
                raise UnsupportedDecode(f"unexpected execution mode during FULL replay: {self.gate.execution_mode()}")
            actual_rows = int(self.gate.current_step_actual_rows())
            physical_rows = int(self.gate.current_step_rows())
            tokens_per_req = int(self.gate.current_step_tokens_per_req())
            if physical_rows != plan.padded_rows or tokens_per_req != plan.tokens_per_req:
                raise UnsupportedDecode("step geometry differs from captured FULL graph plan")
            if not 1 <= actual_rows <= plan.padded_rows:
                raise UnsupportedDecode("invalid active rows for captured FULL graph plan")
            periodic_sync_due = (
                self.status_check_interval > 0 and (plan.replay_count + 1) % self.status_check_interval == 0
            )
            use_fast_local_preflight = (
                self._effective_fast_replay
                and plan.direct_live_ssm
                and plan.verified_once
                and plan.active_preflight_verified_once
                and plan.tokens_per_req == 1
                and tokens_per_req == 1
                and not periodic_sync_due
            )
            if use_fast_local_preflight:
                try:
                    _, per_layer_decoded = self._fast_local_preflight_replay_no_collective(
                        plan,
                        actual_rows=actual_rows,
                        physical_rows=physical_rows,
                        tokens_per_req=tokens_per_req,
                        input_batch=self.gate.current_step_batch(),
                    )
                except self._FastPreflightInconclusive:
                    _, per_layer_decoded = self._local_preflight_replay_no_collective(
                        plan,
                        actual_rows=actual_rows,
                        physical_rows=physical_rows,
                        tokens_per_req=tokens_per_req,
                        step_cache=self.gate.current_step_cache(),
                        input_batch=self.gate.current_step_batch(),
                        check_direct_narrow=False,
                    )
            else:
                _, per_layer_decoded = self._local_preflight_replay_no_collective(
                    plan,
                    actual_rows=actual_rows,
                    physical_rows=physical_rows,
                    tokens_per_req=tokens_per_req,
                    step_cache=self.gate.current_step_cache(),
                    input_batch=self.gate.current_step_batch(),
                    check_direct_narrow=False,
                )
        except Exception as exc:
            local_error = exc

        accepted = coordinate_layer_preflight(
            local_error,
            bool(scheduler_pure and local_error is None),
            self.control_device,
            self.control_group,
            scratch=self.pool.get_preflight_scratch(),
        )
        if not accepted:
            return False, None, [], local_error
        if local_error is not None or not per_layer_decoded:
            raise MegaKernelCollectiveError("coordinator accepted an unsupported FULL graph replay step; abort job")
        return True, per_layer_decoded[0][1], per_layer_decoded, None

    def _ensure_async_status_hosts(self) -> list[torch.Tensor]:
        if self._async_status_hosts is None:
            hosts: list[torch.Tensor] = []
            want_pin = self.pool.device.type != "cpu"
            with torch.inference_mode(False):
                for _ in range(self._async_status_ring_size):
                    if want_pin:
                        try:
                            hosts.append(torch.zeros(1, dtype=torch.int32, pin_memory=True))
                            continue
                        except RuntimeError:
                            want_pin = False
                    hosts.append(torch.zeros(1, dtype=torch.int32))
            self._async_status_hosts = hosts
        return self._async_status_hosts

    def _record_sticky_async_error(self, exc: Exception) -> Exception:
        if hasattr(self.pool, "_mark_sessions_failed"):
            self.pool._mark_sessions_failed()
        if self._sticky_async_status_error is None:
            self._sticky_async_status_error = exc
        return self._sticky_async_status_error

    @staticmethod
    def _mla_live_cache_layout(
        kv_cache: torch.Tensor,
        idx_k_cache: torch.Tensor,
        idx_tail_cache: torch.Tensor,
    ) -> tuple[Any, ...]:
        return (
            (
                int(kv_cache.data_ptr()),
                tuple(kv_cache.shape),
                tuple(kv_cache.stride()),
                kv_cache.dtype,
                kv_cache.device,
            ),
            (
                int(idx_k_cache.data_ptr()),
                tuple(idx_k_cache.shape),
                tuple(idx_k_cache.stride()),
                idx_k_cache.dtype,
                idx_k_cache.device,
            ),
            (
                int(idx_tail_cache.data_ptr()),
                tuple(idx_tail_cache.shape),
                tuple(idx_tail_cache.stride()),
                idx_tail_cache.dtype,
                idx_tail_cache.device,
            ),
        )

    @classmethod
    def _mla_runtime_tensor_sig(cls, mla_meta: dict[str, Any]) -> tuple[Any, ...]:
        return (
            cls._slot_tensor_identity(mla_meta["block_table"]),
            cls._slot_tensor_identity(mla_meta["slot_mapping"]),
            cls._slot_tensor_identity(mla_meta["seq_lens"]),
            cls._slot_tensor_identity(mla_meta["positions"]),
            cls._slot_tensor_identity(mla_meta["idx_block_table"]),
            cls._slot_tensor_identity(mla_meta["idx_slot_mapping"]),
            cls._slot_tensor_identity(mla_meta["idx_tail_slot_mapping"]),
            cls._slot_tensor_identity(mla_meta["idx_tail_block_table"]),
            mla_meta.get("tail_ring_cap"),
        )

    @staticmethod
    def _mla_raw_meta_objs(layer: Any, attn_metadata: dict[str, Any]) -> tuple[Any, Any, Any]:
        attn = layer.self_attn
        mla_inner = getattr(getattr(attn, "mla_attn", None), "mla_attn", None)
        mla_prefix = _resolve_mla_metadata_key(attn, mla_inner)
        mla_obj = attn_metadata.get(mla_prefix) if isinstance(mla_prefix, str) else None
        indexer = getattr(attn, "indexer", None)
        k_mod = getattr(indexer, "k_cache", None) if indexer is not None else None
        t_mod = getattr(indexer, "tail_cache", None) if indexer is not None else None
        idx_prefix = getattr(k_mod, "layer_name", None) or getattr(k_mod, "prefix", None)
        tail_prefix = getattr(t_mod, "layer_name", None) or getattr(t_mod, "prefix", None)
        idx_obj = attn_metadata.get(idx_prefix) if isinstance(idx_prefix, str) else None
        tail_obj = attn_metadata.get(tail_prefix) if isinstance(tail_prefix, str) else None
        return mla_obj, idx_obj, tail_obj

    def _preflight_mla_layers(
        self,
        plan: FullGraphPlan,
        attn_metadata: dict[str, Any],
        mla_positions: Any,
        *,
        actual_rows: int,
        validate_static: bool = False,
    ) -> list[tuple[Any, Any]]:
        """Validate all MLA layers on plan, deduplicating identical group metadata in O(1)."""
        mla_groups = getattr(plan, "layer_mla_meta_groups", None) or {}
        layouts = getattr(plan, "mla_live_layouts", None)
        plan_tpr = int(getattr(plan, "tokens_per_req", 1) or 1)
        group_reps: dict[Any, tuple[Any, Any, Any, dict[str, Any], tuple[Any, ...] | None, Any]] = {}
        out: list[tuple[Any, Any]] = []
        for layer, backend in plan.mla_layers:
            if validate_static:
                backend.validate_static_once(layer)
            gkey = mla_groups.get(layer.layer_idx, ("mla_layer", layer.layer_idx))
            rep = group_reps.get(gkey)
            if rep is None:
                extract_kwargs: dict[str, Any] = dict(actual_rows=actual_rows, max_rows=plan.padded_rows)
                if plan_tpr > 1:
                    extract_kwargs["tokens_per_req"] = plan_tpr
                mla_meta = extract_mla_step_metadata(layer, attn_metadata, mla_positions, **extract_kwargs)
                self._validate_mla_plan_metadata(plan, layer, mla_meta)
                mla_obj, idx_obj, tail_obj = self._mla_raw_meta_objs(layer, attn_metadata)
                group_reps[gkey] = (
                    mla_obj,
                    idx_obj,
                    tail_obj,
                    mla_meta,
                    None,
                    plan.layer_bindings[layer.layer_idx],
                )
                out.append(
                    (
                        layer,
                        SimpleNamespace(
                            is_mla=True,
                            mla_meta=mla_meta,
                            actual_rows=actual_rows,
                            rows=plan.padded_rows,
                            tokens_per_req=plan_tpr,
                        ),
                    )
                )
                continue

            ref_mla_obj, ref_idx_obj, ref_tail_obj, ref_mla_meta, ref_sig, ref_binding = rep
            attn = layer.self_attn
            if getattr(attn, "pcp_size", 1) not in (None, 1) or getattr(attn, "dcp_size", 1) not in (None, 1):
                raise UnsupportedDecode("MLA MegaKernel does not support PCP/DCP")
            mla_obj, idx_obj, tail_obj = self._mla_raw_meta_objs(layer, attn_metadata)
            binding = plan.layer_bindings[layer.layer_idx]
            same_meta_objs = (
                mla_obj is ref_mla_obj
                and idx_obj is ref_idx_obj
                and tail_obj is ref_tail_obj
                and (
                    isinstance(mla_positions, torch.Tensor)
                    or getattr(idx_obj, "positions", None) is ref_mla_meta["positions"]
                )
            )
            if same_meta_objs:
                kv_cache, idx_k_cache, idx_tail_cache = _extract_mla_kv_caches(layer)
                if (
                    not isinstance(kv_cache, torch.Tensor)
                    or not isinstance(idx_k_cache, torch.Tensor)
                    or not isinstance(idx_tail_cache, torch.Tensor)
                ):
                    raise UnsupportedDecode("MLA KV/KPool cache missing during FULL graph replay")
                exp_ptrs = plan.mla_live_ptrs.get(layer.layer_idx)
                cur_layout = self._mla_live_cache_layout(kv_cache, idx_k_cache, idx_tail_cache)
                if exp_ptrs is not None and (cur_layout[0][0], cur_layout[1][0], cur_layout[2][0]) != exp_ptrs:
                    raise UnsupportedDecode("MLA KV/KPool cache pointer changed during FULL graph replay")
                if isinstance(layouts, dict) and layer.layer_idx in layouts:
                    if cur_layout != layouts[layer.layer_idx]:
                        raise UnsupportedDecode("MLA KV/KPool cache layout changed during FULL graph replay")
                elif exp_ptrs is None:
                    # Synthetic plan without capture layout snapshot: fall back to full validation.
                    extract_kwargs = dict(actual_rows=actual_rows, max_rows=plan.padded_rows)
                    if plan_tpr > 1:
                        extract_kwargs["tokens_per_req"] = plan_tpr
                    mla_meta = extract_mla_step_metadata(layer, attn_metadata, mla_positions, **extract_kwargs)
                    self._validate_mla_plan_metadata(plan, layer, mla_meta)
                    out.append(
                        (
                            layer,
                            SimpleNamespace(
                                is_mla=True,
                                mla_meta=mla_meta,
                                actual_rows=actual_rows,
                                rows=plan.padded_rows,
                                tokens_per_req=plan_tpr,
                            ),
                        )
                    )
                    continue
                tail_cap = ref_mla_meta.get("tail_ring_cap")
                if tail_cap is not None:
                    if idx_tail_cache.ndim != 3:
                        raise UnsupportedDecode(f"FULL_MLA requires 3D idx_tail_cache, got ndim={idx_tail_cache.ndim}")
                    indexer = getattr(attn, "indexer", None)
                    min_ring_cap = max(4, int(getattr(indexer, "index_kpool", 4)) if indexer is not None else 4) + (
                        plan_tpr - 1
                    )
                    live_tail_slots = int(idx_tail_cache.shape[1])
                    bound_cap = int(getattr(binding, "tail_ring_cap", live_tail_slots))
                    if tail_cap < min_ring_cap or tail_cap != live_tail_slots or tail_cap != bound_cap:
                        raise UnsupportedDecode(
                            f"MLA tail_ring_cap={tail_cap} disagrees with live/bound tail cache ring slots "
                            f"({live_tail_slots}/{bound_cap})"
                        )
                if getattr(binding, "shared_meta_bufs", None) is None or getattr(
                    binding, "shared_meta_bufs", None
                ) is not getattr(ref_binding, "shared_meta_bufs", None):
                    self._validate_mla_plan_metadata(
                        plan,
                        layer,
                        {
                            **ref_mla_meta,
                            "kv_cache": kv_cache,
                            "idx_k_cache": idx_k_cache,
                            "idx_tail_cache": idx_tail_cache,
                        },
                    )
                out.append(
                    (
                        layer,
                        SimpleNamespace(
                            is_mla=True,
                            mla_meta=ref_mla_meta,
                            actual_rows=actual_rows,
                            rows=plan.padded_rows,
                            tokens_per_req=plan_tpr,
                        ),
                    )
                )
                continue

            # Metadata objects differ from group rep: run full extraction & check exact tensor identity.
            extract_kwargs = dict(actual_rows=actual_rows, max_rows=plan.padded_rows)
            if plan_tpr > 1:
                extract_kwargs["tokens_per_req"] = plan_tpr
            mla_meta = extract_mla_step_metadata(layer, attn_metadata, mla_positions, **extract_kwargs)
            self._validate_mla_plan_metadata(plan, layer, mla_meta)
            if getattr(binding, "shared_meta_bufs", None) is not None and (
                getattr(binding, "shared_meta_bufs", None) is getattr(ref_binding, "shared_meta_bufs", None)
            ):
                if ref_sig is None:
                    ref_sig = self._mla_runtime_tensor_sig(ref_mla_meta)
                    group_reps[gkey] = (ref_mla_obj, ref_idx_obj, ref_tail_obj, ref_mla_meta, ref_sig, ref_binding)
                if self._mla_runtime_tensor_sig(mla_meta) != ref_sig:
                    raise UnsupportedDecode(
                        "MLA layers sharing a KV metadata group have differing runtime metadata "
                        "during FULL graph replay"
                    )
            out.append(
                (
                    layer,
                    SimpleNamespace(
                        is_mla=True,
                        mla_meta=mla_meta,
                        actual_rows=actual_rows,
                        rows=plan.padded_rows,
                        tokens_per_req=plan_tpr,
                    ),
                )
            )
        return out

    def _validate_mla_plan_metadata(self, plan: FullGraphPlan, layer: Any, mla_meta: dict[str, Any]) -> None:
        expected_ptrs = plan.mla_live_ptrs.get(layer.layer_idx)
        binding = plan.layer_bindings[layer.layer_idx]
        if expected_ptrs is not None:
            cur_ptrs = (
                int(mla_meta["kv_cache"].data_ptr()),
                int(mla_meta["idx_k_cache"].data_ptr()),
                int(mla_meta["idx_tail_cache"].data_ptr()),
            )
            if cur_ptrs != expected_ptrs:
                raise UnsupportedDecode("MLA KV/KPool cache pointer changed during FULL graph replay")
        layouts = getattr(plan, "mla_live_layouts", None)
        if isinstance(layouts, dict) and layer.layer_idx in layouts:
            cur_layout = self._mla_live_cache_layout(
                mla_meta["kv_cache"], mla_meta["idx_k_cache"], mla_meta["idx_tail_cache"]
            )
            if cur_layout != layouts[layer.layer_idx]:
                raise UnsupportedDecode("MLA KV/KPool cache layout changed during FULL graph replay")
        if binding.block_table_buf is not None and int(mla_meta["block_table"].shape[1]) > int(
            binding.block_table_buf.shape[1]
        ):
            raise UnsupportedDecode("MLA block_table width exceeds pinned FULL graph buffer")
        if binding.idx_block_table_buf is not None and int(mla_meta["idx_block_table"].shape[1]) > int(
            binding.idx_block_table_buf.shape[1]
        ):
            raise UnsupportedDecode("MLA idx_block_table width exceeds pinned FULL graph buffer")
        if binding.idx_tail_block_table_buf is not None:
            tail_src_cols = int(mla_meta["idx_tail_block_table"].shape[1])
            tail_buf_cols = int(binding.idx_tail_block_table_buf.shape[1])
            if not (tail_buf_cols == 2 and tail_src_cols == 1) and tail_src_cols > tail_buf_cols:
                raise UnsupportedDecode("MLA idx_tail_block_table width exceeds pinned FULL graph buffer")
        tail_cap = mla_meta.get("tail_ring_cap")
        if tail_cap is not None:
            indexer = getattr(getattr(layer, "self_attn", None), "indexer", None)
            plan_tpr = int(getattr(plan, "tokens_per_req", 1) or 1)
            min_ring_cap = max(4, int(getattr(indexer, "index_kpool", 4)) if indexer is not None else 4) + (
                plan_tpr - 1
            )
            if (
                isinstance(tail_cap, bool)
                or not isinstance(tail_cap, int)
                or tail_cap < min_ring_cap
                or tail_cap > 0x7FFFFFFF
            ):
                raise UnsupportedDecode(
                    f"MLA tail_ring_cap={tail_cap!r} out of supported int32 range [{min_ring_cap}, 2^31-1]"
                )
            live_tail_slots = int(mla_meta["idx_tail_cache"].shape[1])
            bound_cap = int(getattr(binding, "tail_ring_cap", live_tail_slots))
            if tail_cap != live_tail_slots or tail_cap != bound_cap:
                raise UnsupportedDecode(
                    f"MLA tail_ring_cap={tail_cap} disagrees with live/bound tail cache ring slots "
                    f"({live_tail_slots}/{bound_cap})"
                )

    @staticmethod
    def _kda_live_cache_layout(layer: Any, cs: torch.Tensor, rs: torch.Tensor) -> tuple[Any, ...]:
        return (
            tuple(cs.shape),
            tuple(cs.stride()),
            cs.dtype,
            cs.device,
            tuple(rs.shape),
            tuple(rs.stride()),
            rs.dtype,
            rs.device,
            bool(getattr(layer.self_attn, "_conv_state_dim_first", False)),
        )

    def _kda_live_cache_matches(self, plan: FullGraphPlan, layer: Any) -> bool:
        """Verify live KDA cache pointers AND capture-time physical shape/stride/dtype/device/layout."""
        exp_ptrs = plan.rep_live_ptrs.get(layer.layer_idx)
        kv = getattr(layer.self_attn, "kv_cache", None)
        if (
            exp_ptrs is None
            or not isinstance(kv, (tuple, list))
            or len(kv) != 2
            or not isinstance(kv[0], torch.Tensor)
            or not isinstance(kv[1], torch.Tensor)
            or int(kv[0].data_ptr()) != exp_ptrs[0]
            or int(kv[1].data_ptr()) != exp_ptrs[1]
        ):
            return False
        layouts = getattr(plan, "rep_live_layouts", None)
        if isinstance(layouts, dict) and layer.layer_idx in layouts:
            if self._kda_live_cache_layout(layer, kv[0], kv[1]) != layouts[layer.layer_idx]:
                return False
        return True

    def _synchronize_slot_fallback(self, slot: int, *, allow_cpu_noop: bool = True) -> bool:
        """Fallback stream/device sync establishing D2H completion when an event is missing or fails.

        Returns True only when a concrete completion barrier succeeded (or pure CPU copy with no stream).
        """
        stream = self._async_status_streams[slot]
        had_sync_failure = False
        if stream is not None and callable(getattr(stream, "synchronize", None)):
            try:
                stream.synchronize()
                return True
            except Exception as exc:
                had_sync_failure = True
                self._record_sticky_async_error(
                    MegaKernelCollectiveError(f"MC2 FULL graph async status stream sync failed: {exc}")
                )
        if self.pool.device.type != "cpu":
            npu_mod = getattr(torch, "npu", None)
            dev_sync = getattr(npu_mod, "synchronize", None)
            if callable(dev_sync):
                try:
                    dev_sync(self.pool.device)
                    return True
                except Exception as exc:
                    had_sync_failure = True
                    self._record_sticky_async_error(
                        MegaKernelCollectiveError(f"MC2 FULL graph async status device sync failed: {exc}")
                    )
            if not had_sync_failure:
                self._record_sticky_async_error(
                    MegaKernelCollectiveError(
                        f"MC2 FULL graph async status completion barrier unavailable for slot {slot}; abort job"
                    )
                )
            return False
        if allow_cpu_noop and not had_sync_failure and stream is None:
            return True
        if not had_sync_failure:
            self._record_sticky_async_error(
                MegaKernelCollectiveError(
                    f"MC2 FULL graph async status completion barrier unavailable for slot {slot}; abort job"
                )
            )
        return False

    def _poll_async_status_ring(self, *, reserve_next: bool, drain_all: bool = False) -> Exception | None:
        """Poll pending pipelined status checks without raising; failures become sticky for the next EP collective."""
        hosts = self._async_status_hosts
        if hosts is None:
            return self._sticky_async_status_error
        is_device = self.pool.device.type != "cpu"
        ring_len = self._async_status_ring_size
        target_cursor = self._async_status_cursor
        for slot in range(ring_len):
            if not self._async_status_pending[slot]:
                continue
            ev = self._async_status_events[slot]
            must_wait = drain_all or (reserve_next and slot == target_cursor)
            done = False
            if must_wait:
                if ev is not None and callable(getattr(ev, "synchronize", None)):
                    try:
                        ev.synchronize()
                        done = True
                    except Exception as exc:
                        self._record_sticky_async_error(
                            MegaKernelCollectiveError(f"MC2 FULL graph async status event failed: {exc}")
                        )
                        done = self._synchronize_slot_fallback(slot, allow_cpu_noop=False)
                elif is_device or self._async_status_streams[slot] is not None:
                    done = self._synchronize_slot_fallback(slot, allow_cpu_noop=False)
                else:
                    done = True
            elif ev is None:
                if not is_device and self._async_status_streams[slot] is None:
                    done = True
            elif callable(getattr(ev, "query", None)):
                try:
                    done = bool(ev.query())
                except Exception as exc:
                    self._async_status_events[slot] = None
                    self._record_sticky_async_error(
                        MegaKernelCollectiveError(f"MC2 FULL graph async status event failed: {exc}")
                    )
                    continue
            if not done:
                continue
            self._async_status_pending[slot] = False
            self._async_status_events[slot] = None
            self._async_status_streams[slot] = None
            try:
                bad_val = int(hosts[slot].item())
            except Exception as exc:
                self._record_sticky_async_error(
                    MegaKernelCollectiveError(f"MC2 FULL graph async status read failed: {exc}")
                )
                continue
            if bad_val != 0:
                self._record_sticky_async_error(
                    MegaKernelCollectiveError(
                        f"MC2 FULL graph async status check failed on replay seq {self._async_status_seq[slot]}; "
                        "abort job"
                    )
                )
        return self._sticky_async_status_error

    def drain_async_status_checks(self) -> Exception | None:
        """Synchronize and check all pending async status slots without issuing an EP collective."""
        return self._poll_async_status_ring(reserve_next=False, drain_all=True)

    def _sync_status_stream_before_reset(self) -> None:
        if self._last_status_stream is None or not any(self._async_status_pending):
            return
        cur_stream = _current_stream(self.pool.device)
        if cur_stream == self._last_status_stream:
            return
        if cur_stream is not None and callable(getattr(cur_stream, "wait_stream", None)):
            cur_stream.wait_stream(self._last_status_stream)
            return
        # CR-04: Streams differ (or current stream is unavailable) and wait_stream is
        # not supported; establish ordering by draining all pending async copies or fail.
        drain_err = self.drain_async_status_checks()
        if drain_err is not None or any(self._async_status_pending):
            raise (
                drain_err
                or MegaKernelCollectiveError(
                    "MC2 FULL graph async status cross-stream dependency could not be established; abort job"
                )
            )

    def _has_unified_async_status_slabs(self, plan: FullGraphPlan) -> bool:
        """Return True iff every bound KDA and MLA layer family on plan has a contiguous status slab."""
        has_kda = self._has_kda_layers
        has_mla = bool(getattr(plan, "mla_layers", ()))
        kda_slab = getattr(plan, "status_slab_view", None)
        mla_slab = getattr(plan, "mla_status_slab_view", None)
        if has_kda and kda_slab is None:
            return False
        if has_mla and mla_slab is None:
            return False
        return (kda_slab is not None) or (mla_slab is not None)

    def _enqueue_async_status_check(self, plan: FullGraphPlan) -> None:
        """Submit non-blocking async slab status reduction (KDA + MLA) and pinned D2H copy on the active stream."""
        has_kda = self._has_kda_layers
        has_mla = bool(getattr(plan, "mla_layers", ()))
        kda_slab = getattr(plan, "status_slab_view", None)
        mla_slab = getattr(plan, "mla_status_slab_view", None)
        if self.dp_compact_status and kda_slab is not None:
            kda_slab = kda_slab[::_KDA_STATUS_BLOCK_WORDS]
        if (has_kda and kda_slab is None) or (has_mla and mla_slab is None):
            self._record_sticky_async_error(
                MegaKernelCollectiveError(
                    "MC2 FULL graph async status check missing contiguous KDA/MLA status slab; abort job"
                )
            )
            return
        if kda_slab is None and mla_slab is None:
            return
        try:
            hosts = self._ensure_async_status_hosts()
            ring_len = self._async_status_ring_size
            slot = self._async_status_cursor
            if self._async_status_pending[slot]:
                self._poll_async_status_ring(reserve_next=True)
            if self._async_status_pending[slot] or self._sticky_async_status_error is not None:
                return
            candidate = None
            cur_stream = None
            if self.pool.device.type != "cpu":
                cur_stream = _current_stream(self.pool.device)
                npu_mod = getattr(torch, "npu", None)
                ev_cls = getattr(npu_mod, "Event", None)
                if not callable(ev_cls):
                    raise RuntimeError("NPU Event class is unavailable for async status tracking")
                if self._async_status_event_cls is not ev_cls or self._async_status_event_pool is None:
                    self._async_status_event_pool = [None] * self._async_status_ring_size
                    self._async_status_event_cls = ev_cls
                cached_ev = self._async_status_event_pool[slot] if slot < len(self._async_status_event_pool) else None
                if cached_ev is not None:
                    candidate = cached_ev
                else:
                    candidate = ev_cls(enable_timing=False)
                    if not all(callable(getattr(candidate, m, None)) for m in ("record", "query", "synchronize")):
                        raise RuntimeError("NPU Event lacks required record/query/synchronize methods")
                    if slot < len(self._async_status_event_pool):
                        self._async_status_event_pool[slot] = candidate
            if kda_slab is not None and mla_slab is not None:
                bad_bool = torch.any(kda_slab) | torch.any(mla_slab)
            elif kda_slab is not None:
                bad_bool = torch.any(kda_slab)
            else:
                assert mla_slab is not None
                bad_bool = torch.any(mla_slab)
            bad_dev = bad_bool.to(dtype=torch.int32).reshape(1)
            # CR-03: Reserve slot and producer-stream ownership BEFORE submitting the
            # non-blocking copy so a post-submission exception still forces sync before unpin.
            self._async_status_submit_seq += 1
            self._async_status_seq[slot] = self._async_status_submit_seq
            self._async_status_events[slot] = None
            self._async_status_streams[slot] = cur_stream
            self._async_status_pending[slot] = True
            self._async_status_cursor = (slot + 1) % ring_len
            self._last_status_stream = cur_stream
            hosts[slot].copy_(bad_dev, non_blocking=True)
            if candidate is not None:
                candidate.record(cur_stream)
                self._async_status_events[slot] = candidate
        except Exception as exc:
            self._record_sticky_async_error(
                MegaKernelCollectiveError(f"MC2 FULL graph async status enqueue failed: {exc}")
            )

    def _local_preflight_replay_no_collective(
        self,
        plan: FullGraphPlan,
        *,
        actual_rows: int,
        physical_rows: int,
        tokens_per_req: int,
        step_cache: dict[Any, Any] | None,
        input_batch: Any = None,
        check_direct_narrow: bool = True,
    ) -> tuple[Any, list[tuple[Any, Any]]]:
        """Run full local replay preflight (KDA + MLA ptrs, metadata, batched slot checks) without Gloo."""
        if physical_rows != plan.padded_rows or tokens_per_req != plan.tokens_per_req:
            raise UnsupportedDecode("step geometry differs from captured FULL graph plan")
        if not 1 <= actual_rows <= plan.padded_rows:
            raise UnsupportedDecode("invalid active rows for captured FULL graph plan")
        if _has_kv_transfer_group():
            raise UnsupportedDecode("MC2 adapter does not support a KV transfer connector")
        attn_metadata = getattr(getattr(self.runner, "model_state", None), "attn_metadata", None)
        if not isinstance(attn_metadata, dict):
            raise UnsupportedDecode("missing runtime attention metadata for FULL graph replay")
        step_ctx = SimpleNamespace(attn_metadata=attn_metadata)
        per_layer_decoded: list[tuple[Any, Any]] = []
        group_refs: dict[Any, Any] = {}
        pending_host_checks: list[dict[str, Any]] | None = [] if tokens_per_req == 1 else None
        mla_positions = self._resolve_mla_positions(input_batch)
        for layer, backend in self.layer_entries:
            if getattr(layer, "layer_kind", None) == "mla":
                continue
            decoded = prepare_decode_inputs(
                layer,
                step_ctx,
                None,
                None,
                None,
                None,
                execution_mode="full_graph",
                scheduler_pure_decode=True,
                step_cache=step_cache,
                compact_strided_conv=True,
                expected_physical_rows=plan.padded_rows,
                expected_actual_rows=actual_rows,
                expected_tokens_per_req=plan.tokens_per_req,
                device=self.pool.device,
                pending_host_checks=pending_host_checks,
            )
            backend.validate_static_once(layer)
            if not self._kda_live_cache_matches(plan, layer):
                raise UnsupportedDecode(
                    "live SSM cache pointer changed, layout changed, or missing during FULL graph replay"
                )
            if check_direct_narrow and plan.direct_live_ssm:
                if (
                    decoded.conv_slots_i64.dtype not in (torch.int32, torch.int64)
                    or decoded.recurrent_slots_i64.dtype not in (torch.int32, torch.int64)
                    or int(decoded.conv_state.shape[0]) > 2**31 - 1
                    or int(decoded.recurrent_state.shape[0]) > 2**31 - 1
                ):
                    raise UnsupportedDecode("direct_live_ssm state indices cannot narrow safely to int32")
            if tokens_per_req > 1 and int(decoded.conv_state.shape[1]) < 2 + tokens_per_req:
                raise UnsupportedDecode("conv_state width is insufficient for MTP WriteBackStateSpec")
            group_key = plan.layer_slot_groups.get(layer.layer_idx, ("layer", layer.layer_idx))
            ref = group_refs.get(group_key)
            if ref is None:
                group_refs[group_key] = decoded
            else:
                slot_pairs = [
                    (decoded.conv_slots_i64, ref.conv_slots_i64),
                    (decoded.recurrent_slots_i64, ref.recurrent_slots_i64),
                ]
                if tokens_per_req > 1:
                    slot_pairs.extend(
                        [
                            (decoded.conv_offsets_i64, ref.conv_offsets_i64),
                            (decoded.spec_rec_slots_i64, ref.spec_rec_slots_i64),
                        ]
                    )
                for cur_t, ref_t in slot_pairs:
                    if cur_t is not ref_t and (
                        cur_t is None
                        or ref_t is None
                        or not torch.equal(cur_t if cur_t.dtype == ref_t.dtype else cur_t.to(ref_t.dtype), ref_t)
                    ):
                        raise UnsupportedDecode(
                            "target layers in the same KV cache group have differing KDA slot mappings "
                            "during FULL graph replay"
                        )
            per_layer_decoded.append((layer, decoded))
        if plan.mla_layers:
            per_layer_decoded.extend(
                self._preflight_mla_layers(
                    plan, attn_metadata, mla_positions, actual_rows=actual_rows, validate_static=True
                )
            )
        if pending_host_checks:
            validate_batched_non_spec_host_checks(pending_host_checks)
        if not per_layer_decoded:
            raise UnsupportedDecode("no target layers available for FULL graph replay")
        return per_layer_decoded[0][1], per_layer_decoded

    def _is_captured_mk_desc(self, desc: Any) -> bool:
        if desc is None or not self._captured_mk_descs:
            return False
        try:
            return desc in self._captured_mk_descs
        except TypeError:
            return False

    def _dummy_live_caches_match(self, plan: FullGraphPlan) -> bool:
        """Verify live KDA & MLA cache pointers/layouts for a dummy DP rank joining FULL T=1 replay."""
        for layer, _ in self.layer_entries:
            if getattr(layer, "layer_kind", None) == "mla":
                try:
                    kv_cache, idx_k_cache, idx_tail_cache = _extract_mla_kv_caches(layer)
                except Exception:
                    return False
                if (
                    not isinstance(kv_cache, torch.Tensor)
                    or not isinstance(idx_k_cache, torch.Tensor)
                    or not isinstance(idx_tail_cache, torch.Tensor)
                ):
                    return False
                expected_ptrs = plan.mla_live_ptrs.get(layer.layer_idx)
                if expected_ptrs is not None:
                    cur_ptrs = (
                        int(kv_cache.data_ptr()),
                        int(idx_k_cache.data_ptr()),
                        int(idx_tail_cache.data_ptr()),
                    )
                    if cur_ptrs != expected_ptrs:
                        return False
                layouts = getattr(plan, "mla_live_layouts", None)
                if isinstance(layouts, dict) and layer.layer_idx in layouts:
                    if self._mla_live_cache_layout(kv_cache, idx_k_cache, idx_tail_cache) != layouts[layer.layer_idx]:
                        return False
            else:
                if not self._kda_live_cache_matches(plan, layer):
                    return False
        return True

    class _FastPreflightInconclusive(Exception):
        """Raised when zero-D2H DP fast preflight cannot prove group-slot identity without full checks."""

    @staticmethod
    def _slot_tensor_identity(tensor: torch.Tensor) -> tuple[Any, ...]:
        return (int(tensor.data_ptr()), tuple(tensor.shape), tuple(tensor.stride()), tensor.dtype, tensor.device)

    def _fast_local_preflight_replay_no_collective(
        self,
        plan: FullGraphPlan,
        *,
        actual_rows: int,
        physical_rows: int,
        tokens_per_req: int,
        input_batch: Any = None,
    ) -> tuple[Any, list[tuple[Any, Any]]]:
        """Zero-D2H local preflight for verified steady-state DP > 1 direct-live FULL T=1 replay."""
        if (
            not plan.direct_live_ssm
            or physical_rows != plan.padded_rows
            or tokens_per_req != 1
            or not 1 <= actual_rows <= plan.padded_rows
        ):
            raise UnsupportedDecode("step geometry differs from captured FULL graph plan")
        if _has_kv_transfer_group():
            raise UnsupportedDecode("MC2 adapter does not support a KV transfer connector")
        attn_metadata = getattr(getattr(self.runner, "model_state", None), "attn_metadata", None)
        if not isinstance(attn_metadata, dict):
            raise UnsupportedDecode("missing runtime attention metadata for FULL graph replay")
        dev = self.pool.device
        if plan.fast_kda_layers is None:
            rep_indices = {layer.layer_idx for layer, _ in plan.group_rep_layers}
            plan.fast_kda_layers = [
                (
                    layer,
                    plan.layer_slot_groups.get(layer.layer_idx, ("layer", layer.layer_idx)),
                    not rep_indices or layer.layer_idx in rep_indices,
                )
                for layer, _ in self.layer_entries
                if getattr(layer, "layer_kind", None) != "mla"
            ]
        group_ref_ids: dict[Any, tuple[tuple[Any, ...], tuple[Any, ...]]] = {}
        validated: dict[int, tuple[torch.Tensor, torch.Tensor, Any]] = {}
        per_layer_decoded: list[tuple[Any, Any]] = []
        for layer, group_key, is_rep in plan.fast_kda_layers:
            if not self._kda_live_cache_matches(plan, layer):
                raise UnsupportedDecode(
                    "live SSM cache pointer changed, layout changed, or missing during fast DP FULL replay"
                )
            attn = layer.self_attn
            meta = attn_metadata.get(attn.prefix)
            cached = validated.get(id(meta))
            if cached is None:
                conv_slots, rec_slots = self._validate_fast_kda_meta(
                    meta, actual_rows, dev, require_qsl=True, err_ctx="fast DP FULL replay"
                )
                cur_ids = (self._slot_tensor_identity(conv_slots), self._slot_tensor_identity(rec_slots))
                validated[id(meta)] = (conv_slots, rec_slots, cur_ids)
            else:
                conv_slots, rec_slots, cur_ids = cached
            ref_ids = group_ref_ids.get(group_key)
            if ref_ids is None:
                group_ref_ids[group_key] = cur_ids
            elif cur_ids != ref_ids:
                raise self._FastPreflightInconclusive()
            if is_rep:
                kv = attn.kv_cache
                per_layer_decoded.append(
                    (
                        layer,
                        SimpleNamespace(
                            conv_slots_i64=conv_slots,
                            recurrent_slots_i64=rec_slots,
                            conv_cap=int(kv[0].shape[0]),
                            rec_cap=int(kv[1].shape[0]),
                            actual_rows=actual_rows,
                            rows=plan.padded_rows,
                        ),
                    )
                )
        if plan.mla_layers:
            per_layer_decoded.extend(
                self._preflight_mla_layers(
                    plan,
                    attn_metadata,
                    self._resolve_mla_positions(input_batch),
                    actual_rows=actual_rows,
                    validate_static=False,
                )
            )
        if not per_layer_decoded:
            raise UnsupportedDecode("no target layers available for fast DP FULL graph replay")
        return per_layer_decoded[0][1], per_layer_decoded

    def prepare_dp_unified_preflight(
        self,
        desc: Any,
        frame: Any,
    ) -> tuple[bool, bool, Any, Exception | None]:
        """Run pre-vote local FULL-graph preflight + async status polling for DP > 1 unified consensus."""
        is_local_dummy = bool(getattr(frame, "local_dummy", True))
        is_active_full = (
            not is_local_dummy
            and bool(getattr(frame, "dp_local_pure", False))
            and getattr(frame, "execution_mode", "unsupported") == "full_graph"
        )
        is_captured = self._is_captured_mk_desc(desc)
        try:
            plan = self._plans.get(desc) if desc is not None else None
        except TypeError:
            plan = None
        is_dummy_full = (
            is_local_dummy
            and plan is not None
            and plan.tokens_per_req == 1
            and _is_self_contained_ssm(plan)
            and not _has_kv_transfer_group()
        )
        sticky_err = self._poll_async_status_ring(reserve_next=(is_active_full or is_dummy_full))
        with suppress(AttributeError):
            frame.dp_has_full_plan = (plan is not None) or is_captured
        if is_dummy_full:
            assert plan is not None
            try:
                self._sync_status_stream_before_reset()
            except Exception as exc:
                sticky_err = self._record_sticky_async_error(
                    MegaKernelCollectiveError(f"MC2 FULL graph async status stream dependency failed: {exc}")
                )
                return False, True, None, sticky_err
            if not self._dummy_live_caches_match(plan):
                return False, True, None, sticky_err
            cached_mla_sync = getattr(plan, "requires_sync_mla_status", None)
            local_need_sync_status = (
                (not plan.verified_once)
                or (not self.fast_full_graph_replay)
                or (not self.dp_async_status_check)
                or (not self._has_unified_async_status_slabs(plan))
                or (cached_mla_sync if cached_mla_sync is not None else self._plan_requires_sync_mla_status(plan))
                or (self.status_check_interval > 0 and (plan.replay_count + 1) % self.status_check_interval == 0)
            )
            dummy_first = SimpleNamespace(actual_rows=0, rows=plan.padded_rows, is_dummy=True)
            return True, local_need_sync_status, (desc, plan, dummy_first, []), sticky_err
        if not is_active_full:
            if is_captured and plan is None:
                return (
                    False,
                    True,
                    None,
                    sticky_err
                    or MegaKernelCollectiveError(
                        "captured MegaKernel FULL graph descriptor lost its live plan; abort job"
                    ),
                )
            return (not is_local_dummy), True, None, sticky_err
        if plan is None:
            if is_captured:
                return (
                    False,
                    True,
                    None,
                    sticky_err
                    or MegaKernelCollectiveError(
                        "captured MegaKernel FULL graph descriptor lost its live plan; abort job"
                    ),
                )
            return False, True, None, sticky_err
        try:
            self._sync_status_stream_before_reset()
        except Exception as exc:
            sticky_err = self._record_sticky_async_error(
                MegaKernelCollectiveError(f"MC2 FULL graph async status stream dependency failed: {exc}")
            )
            return False, True, None, sticky_err
        periodic_sync_due = self.status_check_interval > 0 and (plan.replay_count + 1) % self.status_check_interval == 0
        use_fast_dp_preflight = (
            self.fast_full_graph_replay
            and plan.direct_live_ssm
            and plan.verified_once
            and plan.active_preflight_verified_once
            and plan.tokens_per_req == 1
            and int(frame.tokens_per_req) == 1
            and not periodic_sync_due
        )
        try:
            if use_fast_dp_preflight:
                try:
                    first_decoded, per_layer_decoded = self._fast_local_preflight_replay_no_collective(
                        plan,
                        actual_rows=int(frame.actual_rows),
                        physical_rows=int(frame.rows),
                        tokens_per_req=int(frame.tokens_per_req),
                        input_batch=getattr(frame, "input_batch", None),
                    )
                except self._FastPreflightInconclusive:
                    first_decoded, per_layer_decoded = self._local_preflight_replay_no_collective(
                        plan,
                        actual_rows=int(frame.actual_rows),
                        physical_rows=int(frame.rows),
                        tokens_per_req=int(frame.tokens_per_req),
                        step_cache=frame.step_metadata_cache,
                        input_batch=getattr(frame, "input_batch", None),
                    )
            else:
                first_decoded, per_layer_decoded = self._local_preflight_replay_no_collective(
                    plan,
                    actual_rows=int(frame.actual_rows),
                    physical_rows=int(frame.rows),
                    tokens_per_req=int(frame.tokens_per_req),
                    step_cache=frame.step_metadata_cache,
                    input_batch=getattr(frame, "input_batch", None),
                )
        except UnsupportedDecode:
            return False, True, None, sticky_err
        except Exception as exc:
            return False, True, None, sticky_err or exc
        cached_mla_sync = getattr(plan, "requires_sync_mla_status", None)
        is_single_launch = plan.tokens_per_req == 1 or bool(getattr(plan, "tbatch_fusion", False))
        local_need_sync_status = (
            (not _is_self_contained_ssm(plan))
            or (not plan.verified_once)
            or (not self.fast_full_graph_replay)
            or (not self.dp_async_status_check)
            or (not self._has_unified_async_status_slabs(plan))
            or (cached_mla_sync if cached_mla_sync is not None else self._plan_requires_sync_mla_status(plan))
            or (not is_single_launch)
            or periodic_sync_due
        )
        return True, local_need_sync_status, (desc, plan, first_decoded, per_layer_decoded), sticky_err

    def prepare_dp_eager_fallback_inputs(
        self,
        desc: Any,
        frame: Any,
        *,
        include_non_full: bool = False,
    ) -> tuple[Any, Exception | None]:
        """Prepare non-collective model_state inputs before the CR-11 error-sync barrier."""
        try:
            plan = self._plans.get(desc) if desc is not None else None
        except TypeError:
            plan = None
        if not include_non_full and plan is None and not self._is_captured_mk_desc(desc):
            return None, None
        model_state = getattr(self.runner, "model_state", None)
        if model_state is None:
            return None, None
        is_local_dummy = bool(getattr(frame, "local_dummy", True))
        input_batch = getattr(frame, "input_batch", None)
        prev_in_prep = bool(getattr(frame, "dp_in_fallback_prep", False))
        with suppress(AttributeError):
            frame.dp_in_fallback_prep = True
        try:
            if input_batch is not None and not is_local_dummy:
                if callable(getattr(model_state, "prepare_inputs", None)):
                    extra = model_state.prepare_inputs(input_batch, self.runner.req_states)
                    return ("active", desc, extra), None
                return None, None
            if not callable(getattr(model_state, "prepare_dummy_inputs", None)):
                return None, None
            num_tokens = int(getattr(desc, "num_tokens", 0) or getattr(frame, "dp_dummy_num_tokens", 0) or 0)
            if num_tokens <= 0:
                return None, None
            num_reqs = getattr(desc, "num_reqs", None) or min(
                num_tokens, getattr(self.runner, "max_num_reqs", num_tokens)
            )
            uses_embeds = bool(
                getattr(self.runner, "uses_inputs_embeds", False) and getattr(self.runner, "is_first_pp_rank", True)
            )
            if uses_embeds and callable(getattr(model_state, "dummy_inputs_embeds", None)):
                # CR-11/CR-12: Separate dummy override preparation from embedding
                # collective execution so dummy prepare_dummy_inputs is validated
                # before the shared error barrier without prematurely invoking
                # dummy_inputs_embeds.
                already_prepared = bool(getattr(frame, "dp_dummy_embeds_prepared", False))
                placeholder = object()
                stub_val: Any = placeholder
                if already_prepared:
                    inputs_embeds, _ = self._resolve_eager_fallback_embeds(model_state, num_tokens, is_local_dummy=True)
                    if inputs_embeds is not None:
                        stub_val = inputs_embeds
                had_own_de = hasattr(model_state, "__dict__") and "dummy_inputs_embeds" in model_state.__dict__
                orig_own_de = model_state.__dict__.get("dummy_inputs_embeds") if had_own_de else None
                model_state.dummy_inputs_embeds = lambda *a, **k: stub_val
                try:
                    raw_dummy = model_state.prepare_dummy_inputs(num_reqs, num_tokens)
                finally:
                    if had_own_de:
                        model_state.dummy_inputs_embeds = orig_own_de
                    elif hasattr(model_state, "__dict__") and "dummy_inputs_embeds" in model_state.__dict__:
                        delattr(model_state, "dummy_inputs_embeds")
                if isinstance(raw_dummy, dict):
                    had_placeholder = any(v is placeholder for v in raw_dummy.values())
                    clean_extra = {k: v for k, v in raw_dummy.items() if v is not placeholder}
                    return ("dummy", desc, (clean_extra, had_placeholder)), None
                return ("dummy", desc, raw_dummy), None
            extra_dummy = model_state.prepare_dummy_inputs(num_reqs, num_tokens)
            return ("dummy", desc, extra_dummy), None
        except Exception as exc:
            return None, exc
        finally:
            with suppress(AttributeError):
                frame.dp_in_fallback_prep = prev_in_prep

    def sync_dp_fallback_error(self, local_error: Exception | None) -> None:
        """Coordinate any FULL eager-fallback input preparation error across all EP ranks (CR-11)."""
        agree_or_abort(
            local_error,
            self.control_device,
            self.control_group,
            "FULL graph eager fallback preparation",
            scratch=self.pool.get_agree_scratch(),
        )

    def _stage_replay_buffers(
        self,
        plan: FullGraphPlan,
        per_layer_decoded: list[tuple[Any, Any]] | Any,
        *,
        force_status_reset: bool | None = None,
        skip_stream_sync: bool = False,
        async_status: bool = False,
    ) -> None:
        if isinstance(per_layer_decoded, list):
            if not per_layer_decoded:
                first_decoded = SimpleNamespace(actual_rows=0, rows=plan.padded_rows, is_dummy=True)
                decoded_entries: list[tuple[Any, Any]] = []
            else:
                first_decoded = per_layer_decoded[0][1]
                decoded_entries = per_layer_decoded
        else:
            first_decoded = per_layer_decoded
            decoded_entries = (
                []
                if getattr(first_decoded, "is_dummy", False)
                else [(layer, first_decoded) for layer, _ in self.layer_entries]
            )
        raw_actual = getattr(first_decoded, "actual_rows", None)
        actual_rows = int(first_decoded.rows) if raw_actual is None else int(raw_actual)
        cached_mla_sync = getattr(plan, "requires_sync_mla_status", None)
        need_sync_mla = cached_mla_sync if cached_mla_sync is not None else self._plan_requires_sync_mla_status(plan)
        if force_status_reset is not None:
            need_status_check = bool(force_status_reset) or need_sync_mla
        else:
            need_status_check = (
                (not plan.verified_once)
                or (not self._effective_fast_replay)
                or (self.dp_size > 1 and self.dp_async_status_check)
                or need_sync_mla
                or (self.status_check_interval > 0 and (plan.replay_count + 1) % self.status_check_interval == 0)
            )
        kda_tb = bool(getattr(plan, "kda_tbatch_fusion", getattr(plan, "tbatch_fusion", False)))
        mla_tb = bool(getattr(plan, "mla_tbatch_fusion", getattr(plan, "tbatch_fusion", False)))
        is_kda_single = plan.tokens_per_req == 1 or kda_tb
        is_mla_single = plan.tokens_per_req == 1 or mla_tb
        kda_slab_rows = plan.padded_tokens if kda_tb else plan.padded_rows
        if need_status_check:
            if not skip_stream_sync:
                self._sync_status_stream_before_reset()
            if plan.mla_status_slab_view is not None:
                plan.mla_status_slab_view.fill_(-(2**31))
            elif is_mla_single:
                for mla_layer, _ in plan.mla_layers:
                    plan.layer_bindings[mla_layer.layer_idx].outputs[6].fill_(-(2**31))
            if _is_self_contained_ssm(plan):
                if plan.status_slab_view is not None:
                    # KDA writes six 128-word blocks per row/layer, with no generation or
                    # aggregate error word. Sentinel probes only verify sampled writes.
                    # First, periodic and peer-forced synchronous checks cover every word.
                    if self._kda_skip_unused_diag:
                        reset_kda_status_slab(plan.status_slab_view, kda_slab_rows, skip_unused_diag=True)
                    else:
                        slab = plan.status_slab_view
                        if self.dp_compact_status and async_status:
                            slab = slab[::_KDA_STATUS_BLOCK_WORDS]
                        slab.fill_(-(2**31))
                elif is_kda_single:
                    for kda_layer, _ in self.layer_entries:
                        if getattr(kda_layer, "layer_kind", None) == "mla":
                            continue
                        binding = plan.layer_bindings[kda_layer.layer_idx]
                        for status_tensor in binding.status_buffers.values():
                            if self._kda_skip_unused_diag:
                                status_tensor.reshape(-1)[:16].fill_(-(2**31))
                            else:
                                status_tensor.fill_(-(2**31))
        if actual_rows == 0:
            plan.set_inactive_capture_rows()
            return
        # Stage MLA layers' pinned metadata buffers (deduplicated per shared KV-cache metadata group).
        staged_mla_shared: set[int] = set()
        for layer, decoded in decoded_entries:
            if not getattr(decoded, "is_mla", False):
                continue
            binding = plan.layer_bindings[layer.layer_idx]
            shared_meta = getattr(binding, "shared_meta_bufs", None)
            if shared_meta is not None:
                sid = id(shared_meta)
                if sid in staged_mla_shared:
                    continue
                staged_mla_shared.add(sid)
            mla_meta = decoded.mla_meta
            backend = self._layer_backends[layer.layer_idx]
            stage_kwargs: dict[str, Any] = dict(
                active_rows=actual_rows,
                block_table=mla_meta["block_table"],
                slot_mapping=mla_meta["slot_mapping"],
                seq_lens=mla_meta["seq_lens"],
                positions=mla_meta["positions"],
                idx_block_table=mla_meta["idx_block_table"],
                idx_slot_mapping=mla_meta["idx_slot_mapping"],
                idx_tail_slot_mapping=mla_meta["idx_tail_slot_mapping"],
                idx_tail_block_table=mla_meta["idx_tail_block_table"],
                tail_ring_cap=mla_meta.get("tail_ring_cap"),
            )
            if plan.tokens_per_req > 1:
                stage_kwargs["tokens_per_req"] = plan.tokens_per_req
            backend.session.stage_step_metadata(binding, **stage_kwargs)
        kda_decoded_entries = [(lyr, d) for lyr, d in decoded_entries if not getattr(d, "is_mla", False)]
        if _is_self_contained_ssm(plan):
            if getattr(plan, "in_graph_ssm_commit", False):
                plan.bucket.set_active_rows(actual_rows)
            staged_groups: set[Any] = set()
            staged_state_i32_ptrs: dict[int, tuple[int, int]] = {}
            prev_active = plan.last_active_rows
            for layer, decoded in kda_decoded_entries:
                group_key = plan.layer_slot_groups.get(layer.layer_idx, ("layer", layer.layer_idx))
                if group_key in staged_groups:
                    continue
                staged_groups.add(group_key)
                slot_bufs = plan.slot_buffers_for(layer.layer_idx)
                conv_src = decoded.conv_slots_i64[:actual_rows]
                rec_src = decoded.recurrent_slots_i64[:actual_rows]
                if plan.direct_live_ssm:
                    assert slot_bufs.state_indices_i32 is not None
                    dst_ptr = int(slot_bufs.state_indices_i32.data_ptr())
                    src_ptrs = (int(conv_src.data_ptr()), int(rec_src.data_ptr()))
                    prev_ptrs = staged_state_i32_ptrs.get(dst_ptr)
                    if prev_ptrs is not None:
                        if prev_ptrs != src_ptrs:
                            raise UnsupportedDecode(
                                "shared state_indices_i32 received distinct slot pointers across GDN groups"
                            )
                        continue
                    staged_state_i32_ptrs[dst_ptr] = src_ptrs
                    conv_cap = getattr(decoded, "conv_cap", None)
                    rec_cap = getattr(decoded, "rec_cap", None)
                    same_src = (
                        conv_src.data_ptr() == rec_src.data_ptr()
                        and conv_src.dtype == rec_src.dtype
                        and tuple(conv_src.stride()) == tuple(rec_src.stride())
                    )
                    dst = slot_bufs.state_indices_i32[:actual_rows]
                    src = conv_src.unsqueeze(1) if same_src else torch.stack((conv_src, rec_src), dim=1)
                    # Test the original width so out-of-range int64 slots cannot wrap to valid int32 IDs.
                    if conv_cap is not None and rec_cap is not None:
                        if conv_cap == rec_cap:
                            invalid = (src < 0) | (src >= conv_cap)
                        else:
                            invalid = (src < 0) | torch.stack((conv_src >= conv_cap, rec_src >= rec_cap), dim=1)
                        dst.copy_(src).masked_fill_(invalid, -1)
                    else:
                        dst.copy_(src)
                    if actual_rows < prev_active:
                        slot_bufs.state_indices_i32[actual_rows:prev_active].fill_(-1)
                    if kda_tb and plan.tokens_per_req > 1:
                        if (
                            slot_bufs.conv_offsets_i32 is not None
                            and getattr(decoded, "conv_offsets_i64", None) is not None
                        ):
                            slot_bufs.conv_offsets_i32[:actual_rows].copy_(decoded.conv_offsets_i64[:actual_rows])
                            if actual_rows < prev_active:
                                slot_bufs.conv_offsets_i32[actual_rows:prev_active].zero_()
                        if (
                            slot_bufs.spec_rec_slots_i32 is not None
                            and getattr(decoded, "spec_rec_slots_i64", None) is not None
                        ):
                            slot_bufs.spec_rec_slots_i32[:actual_rows].copy_(decoded.spec_rec_slots_i64[:actual_rows])
                            if actual_rows < prev_active:
                                slot_bufs.spec_rec_slots_i32[actual_rows:prev_active].fill_(-1)
                else:
                    slot_bufs.conv_slots_i64[:actual_rows].copy_(conv_src)
                    slot_bufs.rec_init_slots_i64[:actual_rows].copy_(rec_src)
                    if actual_rows < prev_active:
                        slot_bufs.conv_slots_i64[actual_rows:prev_active].fill_(-1)
                        slot_bufs.rec_init_slots_i64[actual_rows:prev_active].fill_(-1)
            plan.last_active_rows = actual_rows
            return
        plan.bucket.set_active_rows(actual_rows * plan.tokens_per_req if kda_tb else actual_rows)
        if plan.status_slab_view is not None:
            reset_kda_status_slab(
                plan.status_slab_view,
                kda_slab_rows,
                skip_unused_diag=self._kda_skip_unused_diag,
            )
        staged_groups = set()
        for layer, decoded in kda_decoded_entries:
            group_key = plan.layer_slot_groups.get(layer.layer_idx, ("layer", layer.layer_idx))
            if group_key in staged_groups:
                continue
            staged_groups.add(group_key)
            slot_bufs = plan.slot_buffers_for(layer.layer_idx)
            slot_bufs.conv_slots_i64[:actual_rows].copy_(decoded.conv_slots_i64[:actual_rows])
            slot_bufs.rec_init_slots_i64[:actual_rows].copy_(decoded.recurrent_slots_i64[:actual_rows])
            if actual_rows < plan.padded_rows:
                slot_bufs.conv_slots_i64[actual_rows:].fill_(-1)
                slot_bufs.rec_init_slots_i64[actual_rows:].fill_(-1)
            if plan.tokens_per_req > 1:
                assert slot_bufs.conv_offsets_i64 is not None and slot_bufs.spec_rec_slots_i64 is not None
                assert decoded.conv_offsets_i64 is not None and decoded.spec_rec_slots_i64 is not None
                slot_bufs.conv_offsets_i64[:actual_rows].copy_(decoded.conv_offsets_i64[:actual_rows])
                slot_bufs.spec_rec_slots_i64[:actual_rows].copy_(decoded.spec_rec_slots_i64[:actual_rows])
                if actual_rows < plan.padded_rows:
                    slot_bufs.conv_offsets_i64[actual_rows:].zero_()
                    slot_bufs.spec_rec_slots_i64[actual_rows:].fill_(-1)
        plan.last_active_rows = actual_rows

    def _log_full_graph_status_failure(
        self,
        plan: FullGraphPlan,
        kda_entries: list[Any],
        *,
        local_bad: int,
        bad_kda: bool,
        bad_mla: bool,
        eval_err: Exception | None,
        pending_err: Exception | None,
    ) -> None:
        """Emit compact per-layer status diagnostics right before aborting a failed FULL graph step."""
        try:
            rank = dist.get_rank(self.control_group) if self.control_group is not None else -1
        except Exception:
            rank = -1
        if not local_bad:
            return
        kda_details: list[str] = []
        mla_details: list[str] = []
        try:
            if bad_kda:
                plan_tpr = int(getattr(plan, "tokens_per_req", 1) or 1)
                for layer in kda_entries:
                    binding = plan.layer_bindings.get(layer.layer_idx)
                    if binding is None:
                        continue
                    spec_map = getattr(binding, "spec_buffers", None)
                    spec_buf = spec_map.get(plan_tpr) if (plan_tpr > 1 and isinstance(spec_map, dict)) else None
                    if spec_buf is not None:
                        status_items = [
                            (f"t{step_t}.{idx}", buf)
                            for step_t, snap in enumerate(spec_buf.status_snaps)
                            for idx, buf in enumerate(snap)
                        ]
                    else:
                        status_items = list(binding.status_buffers.items())
                    for status_idx, status_tensor in status_items:
                        nz = torch.nonzero(status_tensor, as_tuple=False)
                        if nz.numel() == 0:
                            continue
                        flat_vals = status_tensor[tuple(nz[:4].T)].detach().cpu().tolist()
                        coords = nz[:4].detach().cpu().tolist()
                        diag = decode_status_diag_words(status_tensor.reshape(-1)[:4])
                        kda_details.append(
                            f"L{layer.layer_idx}.out[{status_idx}]"
                            f"(n={int(nz.shape[0])},{diag},vals={flat_vals},idx={coords})"
                        )
                        if len(kda_details) >= 8:
                            break
                    if len(kda_details) >= 8:
                        break
            if bad_mla:
                plan_tpr = int(getattr(plan, "tokens_per_req", 1) or 1)
                for layer, _ in plan.mla_layers:
                    binding = plan.layer_bindings.get(layer.layer_idx)
                    if binding is None:
                        continue
                    spec_bufs = getattr(binding, "spec_status_bufs", None)
                    has_spec = plan_tpr > 1 and isinstance(spec_bufs, dict) and plan_tpr in spec_bufs
                    st = spec_bufs[plan_tpr] if has_spec else binding.outputs[6]
                    nz = torch.nonzero(st, as_tuple=False)
                    if nz.numel() == 0:
                        continue
                    if has_spec and st.ndim == 2:
                        step_diags = []
                        for step_t in range(int(st.shape[0])):
                            if bool(torch.any(st[step_t]).item()):
                                step_diags.append(f"t={step_t}:{decode_status_diag_words(st[step_t])}")
                        mla_details.append(f"MLA_L{layer.layer_idx}(n={int(nz.shape[0])},{';'.join(step_diags[:4])})")
                    else:
                        diag = decode_status_diag_words(st)
                        mla_details.append(f"MLA_L{layer.layer_idx}(n={int(nz.shape[0])},{diag})")
                    if len(mla_details) >= 8:
                        break
        except Exception as diag_exc:
            kda_details.append(f"diag_err={diag_exc!r}")
        logger.error(
            "MC2 FULL graph status failure on rank=%d (padded_rows=%d, active_rows=%d, tpr=%d, replay=%d, "
            "bad_kda=%s, bad_mla=%s, eval_err=%r, pending_err=%r, kda=%s, mla=%s)",
            rank,
            int(getattr(plan, "padded_rows", -1)),
            int(getattr(plan, "last_active_rows", -1)),
            int(getattr(plan, "tokens_per_req", 1) or 1),
            int(getattr(plan, "replay_count", -1)),
            bad_kda,
            bad_mla,
            eval_err,
            pending_err,
            kda_details,
            mla_details,
        )

    @staticmethod
    def _record_replay_hits(entries: list[tuple[Any, Any]]) -> None:
        for layer, _ in entries:
            stats = getattr(layer, "_megakernel_stats", None)
            if isinstance(stats, dict):
                stats["hits"] = stats.get("hits", 0) + 1
                if stats["hits"] == 1:
                    logger.info("MegaKernel layer %s first successful FULL graph replay", layer.layer_idx)

    @staticmethod
    def _check_mla_status_bad(plan: FullGraphPlan) -> bool:
        if plan.mla_status_slab_view is not None:
            return bool(torch.any(plan.mla_status_slab_view).item())
        plan_tpr = int(getattr(plan, "tokens_per_req", 1) or 1)
        checks = []
        for layer, _ in plan.mla_layers:
            binding = plan.layer_bindings[layer.layer_idx]
            spec_bufs = getattr(binding, "spec_status_bufs", None)
            if plan_tpr > 1 and isinstance(spec_bufs, dict) and plan_tpr in spec_bufs:
                checks.append(torch.any(spec_bufs[plan_tpr]))
            else:
                checks.append(torch.any(binding.outputs[6]))
        return bool(torch.any(torch.stack(checks)).item()) if checks else False

    @staticmethod
    @contextmanager
    def _patch_dummy_inputs_embeds(model_state: Any, replacement: Any):
        had_own = hasattr(model_state, "__dict__") and "dummy_inputs_embeds" in model_state.__dict__
        orig_own = model_state.__dict__.get("dummy_inputs_embeds") if had_own else None
        model_state.dummy_inputs_embeds = replacement
        try:
            yield
        finally:
            if had_own:
                model_state.dummy_inputs_embeds = orig_own
            elif hasattr(model_state, "__dict__") and "dummy_inputs_embeds" in model_state.__dict__:
                delattr(model_state, "dummy_inputs_embeds")

    def _clear_plans_and_tombstones(self) -> None:
        self._plans.clear()
        if not self.has_unconfirmed_teardown:
            self._captured_mk_descs.clear()
            self._verified_fast_descs.clear()
            if hasattr(self.pool, "unpin_all_geometries"):
                self.pool.unpin_all_geometries()

    def commit_checkpoint_replay(
        self,
        plan: FullGraphPlan,
        accepted_lens: torch.Tensor,
        *,
        commit_fn: Callable[..., Any] | None = None,
    ) -> int:
        """Apply optional Mode-B post-accept checkpoint_replay commit across KDA layers (no-op in Mode-A)."""
        if getattr(plan, "kda_state_commit_mode", "direct_spec_slots") != "checkpoint_replay":
            return 0
        if (
            not bool(getattr(plan, "kda_tbatch_fusion", getattr(plan, "tbatch_fusion", False)))
            or plan.tokens_per_req <= 1
        ):
            return 0
        if commit_fn is None:
            return 0
        committed = 0
        for layer, _ in self.layer_entries:
            if getattr(layer, "layer_kind", None) == "mla":
                continue
            binding = plan.layer_bindings.get(layer.layer_idx)
            if binding is None:
                continue
            commit_fn(layer, binding, accepted_lens)
            committed += 1
        return committed

    def _commit_replay(
        self,
        plan: FullGraphPlan,
        per_layer_decoded: list[tuple[Any, Any]],
        *,
        force_sync_status: bool | None = None,
    ) -> None:
        """Finalize a replayed FULL graph step via sync/async status checks and state commits."""
        plan.replay_count += 1
        if _is_self_contained_ssm(plan):
            cached_mla_sync = getattr(plan, "requires_sync_mla_status", None)
            need_sync_mla = (
                cached_mla_sync if cached_mla_sync is not None else self._plan_requires_sync_mla_status(plan)
            )
            if force_sync_status is not None:
                need_status_check = bool(force_sync_status) or need_sync_mla
            else:
                need_status_check = (
                    (not plan.verified_once)
                    or need_sync_mla
                    or (
                        not self._effective_fast_replay
                        and not (
                            self.dp_size > 1
                            and self.fast_full_graph_replay
                            and self.dp_async_status_check
                            and self._has_unified_async_status_slabs(plan)
                        )
                    )
                    or (self.status_check_interval > 0 and plan.replay_count % self.status_check_interval == 0)
                )
            if need_status_check:
                pending_err = self._poll_async_status_ring(reserve_next=False, drain_all=True)
                scratch = self.pool.get_agree_scratch()
                kda_entries = [lyr for lyr, _ in self.layer_entries if getattr(lyr, "layer_kind", None) != "mla"]
                eval_err: Exception | None = None
                bad_kda = False
                bad_mla = False
                try:
                    if kda_entries:
                        if plan.status_slab_view is not None:
                            bad_kda = bool(torch.any(plan.status_slab_view).item())
                        else:
                            kda_checks = [
                                torch.any(status_tensor)
                                for layer in kda_entries
                                for status_tensor in plan.layer_bindings[layer.layer_idx].status_buffers.values()
                            ]
                            bad_kda = bool(torch.any(torch.stack(kda_checks)).item()) if kda_checks else False
                    if plan.mla_layers:
                        bad_mla = self._check_mla_status_bad(plan)
                except Exception as exc:
                    eval_err = exc
                    bad_kda = True
                local_bad = int(bad_kda or bad_mla or (pending_err is not None) or (eval_err is not None))
                flag = scratch if scratch is not None else torch.empty(1, dtype=torch.int32, device=self.control_device)
                flag[0] = local_bad
                dist.all_reduce(flag, op=torch.distributed.ReduceOp.MAX, group=self.control_group)
                if bool(flag.item()):
                    self._log_full_graph_status_failure(
                        plan,
                        kda_entries,
                        local_bad=local_bad,
                        bad_kda=bad_kda,
                        bad_mla=bad_mla,
                        eval_err=eval_err,
                        pending_err=pending_err,
                    )
                    self.pool._mark_sessions_failed()
                    raise MegaKernelCollectiveError(
                        "MC2 FULL graph status check failed on at least one rank; abort job"
                    ) from (eval_err or pending_err)
                if not plan.verified_once:
                    plan.verified_once = True
                    logger.info(
                        "MegaKernel FULL graph replay step-1 status check PASSED "
                        "(direct_live_ssm=%s, in_graph_ssm_commit=%s, fast_replay=%s, dp_async_status=%s)",
                        getattr(plan, "direct_live_ssm", False),
                        getattr(plan, "in_graph_ssm_commit", False),
                        self._effective_fast_replay,
                        self.dp_async_status_check,
                    )
            elif (
                self.dp_size > 1
                and self.dp_async_status_check
                and (plan.tokens_per_req == 1 or bool(getattr(plan, "tbatch_fusion", False)))
            ):
                self._enqueue_async_status_check(plan)
            if bool(per_layer_decoded) and not plan.active_preflight_verified_once:
                plan.active_preflight_verified_once = True
            if self._can_use_uncoordinated_fast_replay(plan):
                with suppress(TypeError):
                    self._verified_fast_descs[plan.desc] = plan.replay_count
            self._record_replay_hits(self.layer_entries)
            return
        first_decoded = per_layer_decoded[0][1]
        actual_rows = first_decoded.actual_rows or first_decoded.rows
        entries: list[_PendingCommit] = []
        for layer, decoded in per_layer_decoded:
            if getattr(decoded, "is_mla", False) or getattr(layer, "layer_kind", None) == "mla":
                continue
            backend = self._layer_backends[layer.layer_idx]
            binding = plan.layer_bindings[layer.layer_idx]
            slot_bufs = plan.slot_buffers_for(layer.layer_idx)
            if plan.tokens_per_req > 1:
                assert slot_bufs.spec_rec_slots_i64 is not None
                if getattr(binding, "tbatch_fusion", False):
                    assert binding.prov_conv_spec is not None
                    rows_b = plan.padded_rows
                    tpr = plan.tokens_per_req
                    rec_5d = binding.prov_rec.view(rows_b, tpr, backend.session.heads_per_shard, 128, 128)
                    entries.append(
                        _PendingCommit(
                            session=backend.session,
                            prov_conv=binding.prov_conv_spec,
                            prov_rec=binding.prov_rec,
                            dst_conv=decoded.conv_state,
                            dst_rec=decoded.recurrent_state,
                            conv_slots=slot_bufs.conv_slots_i64,
                            rec_slots=slot_bufs.rec_init_slots_i64,
                            conv_writeback=decoded.conv_writeback,
                            status_buffers=tuple(binding.status_buffers.values()),
                            active_rows=actual_rows,
                            status_slab_slice=getattr(binding, "status_slab_slice", None),
                            status_slab_owner=getattr(binding, "status_slab_owner", None),
                            spec_rec_snapshots=tuple(rec_5d[:, t] for t in range(tpr)),
                            spec_rec_slots=slot_bufs.spec_rec_slots_i64,
                        )
                    )
                else:
                    assert binding.spec_buffers is not None
                    spec_buf = binding.spec_buffers[plan.tokens_per_req]
                    entries.append(
                        _PendingCommit(
                            session=backend.session,
                            prov_conv=spec_buf.prov_conv_spec,
                            prov_rec=binding.prov_rec,
                            dst_conv=decoded.conv_state,
                            dst_rec=decoded.recurrent_state,
                            conv_slots=slot_bufs.conv_slots_i64,
                            rec_slots=slot_bufs.rec_init_slots_i64,
                            conv_writeback=decoded.conv_writeback,
                            status_buffers=spec_buf.all_status_buffers,
                            active_rows=actual_rows,
                            spec_rec_snapshots=(*spec_buf.prov_rec_snaps, binding.prov_rec),
                            spec_rec_slots=slot_bufs.spec_rec_slots_i64,
                        )
                    )
            else:
                entries.append(
                    _PendingCommit(
                        session=backend.session,
                        prov_conv=binding.prov_conv,
                        prov_rec=binding.prov_rec,
                        dst_conv=decoded.conv_state,
                        dst_rec=decoded.recurrent_state,
                        conv_slots=slot_bufs.conv_slots_i64,
                        rec_slots=slot_bufs.rec_init_slots_i64,
                        conv_writeback=decoded.conv_writeback,
                        status_buffers=tuple(binding.status_buffers.values()),
                        active_rows=actual_rows,
                        status_slab_slice=getattr(binding, "status_slab_slice", None),
                        status_slab_owner=getattr(binding, "status_slab_owner", None),
                    )
                )
        if plan.mla_layers:
            cached_mla_sync = getattr(plan, "requires_sync_mla_status", None)
            need_sync_mla = (
                cached_mla_sync if cached_mla_sync is not None else self._plan_requires_sync_mla_status(plan)
            )
            need_mla_status_check = (
                (not getattr(plan, "verified_once", False))
                or need_sync_mla
                or (not self._effective_fast_replay)
                or (self.status_check_interval > 0 and plan.replay_count % self.status_check_interval == 0)
            )
            if need_mla_status_check:
                mla_eval_err: Exception | None = None
                try:
                    mla_bad = int(self._check_mla_status_bad(plan))
                except Exception as exc:
                    mla_eval_err = exc
                    mla_bad = 1
                scratch = self.pool.get_agree_scratch()
                flag = scratch if scratch is not None else torch.empty(1, dtype=torch.int32, device=self.control_device)
                flag[0] = mla_bad
                dist.all_reduce(flag, op=torch.distributed.ReduceOp.MAX, group=self.control_group)
                if bool(flag.item()):
                    self._log_full_graph_status_failure(
                        plan,
                        [],
                        local_bad=mla_bad,
                        bad_kda=False,
                        bad_mla=bool(mla_bad),
                        eval_err=mla_eval_err,
                        pending_err=None,
                    )
                    self.pool._mark_sessions_failed()
                    raise MegaKernelCollectiveError(
                        "MLA FULL graph status check failed on at least one rank; abort job"
                    ) from mla_eval_err
        self.pool.finalize_entries(
            entries,
            self.control_device,
            self.control_group,
            status_slab_view=plan.status_slab_view,
        )
        if not getattr(plan, "verified_once", False):
            plan.verified_once = True
        self._record_replay_hits(per_layer_decoded)

    def _resolve_eager_fallback_embeds(
        self,
        model_state: Any,
        num_tokens: int,
        *,
        is_local_dummy: bool = False,
    ) -> tuple[torch.Tensor | None, bool]:
        if not (getattr(self.runner, "uses_inputs_embeds", False) and getattr(self.runner, "is_first_pp_rank", True)):
            return None, False
        inputs_embeds: torch.Tensor | None = None
        if is_local_dummy:
            if bool(getattr(self.gate, "was_dummy_embeds_prepared", lambda: False)()):
                step_embeds = getattr(self.gate, "current_dummy_embeds", lambda: None)()
                if isinstance(step_embeds, torch.Tensor):
                    inputs_embeds = step_embeds[:num_tokens] if step_embeds.shape[0] > num_tokens else step_embeds
        else:
            step_active = getattr(self.gate, "current_active_embeds", lambda: None)()
            if isinstance(step_active, torch.Tensor):
                inputs_embeds = step_active[:num_tokens] if step_active.shape[0] > num_tokens else step_active
        if inputs_embeds is None:
            embeds_buf = (
                getattr(getattr(model_state, "encoder_runner", None), "inputs_embeds", None)
                if getattr(model_state, "supports_mm_inputs", False)
                else None
            )
            if embeds_buf is None:
                embeds_buf = getattr(model_state, "inputs_embeds", None)
            if embeds_buf is not None:
                inputs_embeds = embeds_buf[:num_tokens]
        try:
            from vllm.model_executor.models.interfaces import requires_raw_input_tokens

            drop_input_ids = not requires_raw_input_tokens(self.runner.model)
        except ImportError:
            drop_input_ids = not getattr(self.runner.model, "requires_raw_input_tokens", False)
        return inputs_embeds, drop_input_ids

    def _zero_skipped_gdn_conv_output_buffers(self) -> None:
        """Restore zeroed GDN _conv_output_buffer before eager fallback when skip-zero is active."""
        attn_groups = getattr(self.runner, "attn_groups", None)
        if not attn_groups:
            return
        for groups in attn_groups:
            for group in groups:
                get_builder = getattr(group, "get_metadata_builder", None)
                if not callable(get_builder):
                    continue
                with suppress(Exception):
                    builder = get_builder(0)
                    if getattr(builder, "_megakernel_skip_conv_output_zero", False):
                        buf = getattr(builder, "_conv_output_buffer", None)
                        if isinstance(buf, torch.Tensor):
                            buf.zero_()

    def _run_eager_fallback(self, manager: Any, desc: Any, *, local_reason: Exception | None = None) -> Any:
        self._zero_skipped_gdn_conv_output_buffers()
        step_reason = self.gate.current_step_reason()
        self.gate.force_step_fallback("full_graph_eager_fallback")
        is_all_dp_dummy = step_reason == "all_dp_ranks_dummy"
        for layer, _ in self.layer_entries:
            stats = getattr(layer, "_megakernel_stats", None)
            if isinstance(stats, dict):
                if is_all_dp_dummy:
                    stats["all_dp_dummy_cleanup"] = stats.get("all_dp_dummy_cleanup", 0) + 1
                    if stats["all_dp_dummy_cleanup"] == 1:
                        logger.debug(
                            "MegaKernel FULL graph skipped on all-DP-dummy cleanup step at layer %s "
                            "(step_reason=%s, local_error=%s)",
                            layer.layer_idx,
                            step_reason,
                            local_reason,
                        )
                else:
                    stats["group_fallback"] = stats.get("group_fallback", 0) + 1
                    if stats["group_fallback"] == 1:
                        logger.warning(
                            "MegaKernel FULL graph fell back to eager path at layer %s "
                            "(step_reason=%s, local_error=%s)",
                            layer.layer_idx,
                            step_reason,
                            local_reason,
                        )

        num_tokens = int(desc.num_tokens)
        num_reqs = getattr(desc, "num_reqs", None) or min(num_tokens, getattr(self.runner, "max_num_reqs", num_tokens))
        model_state = self.runner.model_state
        attn_metadata = getattr(model_state, "attn_metadata", None)
        device_metadata = getattr(model_state, "device_metadata", None)
        input_batch = self.gate.current_step_batch()
        is_local_dummy = bool(getattr(self.gate, "is_local_dummy", lambda: False)())
        dummy_batch = getattr(self.gate, "current_dummy_batch", lambda: None)() if is_local_dummy else None
        padding_batch = input_batch if (input_batch is not None and not is_local_dummy) else dummy_batch
        inputs_embeds, drop_input_ids = self._resolve_eager_fallback_embeds(
            model_state, num_tokens, is_local_dummy=is_local_dummy
        )

        consume_fb = getattr(self.gate, "consume_dp_fallback_prepared_inputs", None)
        cached_fb = consume_fb(desc, is_local_dummy) if callable(consume_fb) else None
        if input_batch is not None and not is_local_dummy:
            extra_active = (
                cached_fb if cached_fb is not None else model_state.prepare_inputs(input_batch, self.runner.req_states)
            )
            model_inputs = {
                "input_ids": None if (inputs_embeds is not None and drop_input_ids) else input_batch.input_ids,
                "positions": input_batch.positions,
                "intermediate_tensors": None,
                "inputs_embeds": inputs_embeds,
                **extra_active,
            }
            if inputs_embeds is not None and isinstance(
                getattr(self.gate, "current_active_embeds", lambda: None)(), torch.Tensor
            ):
                model_inputs["inputs_embeds"] = inputs_embeds
        else:
            input_buffers = self.runner.input_buffers
            uses_embeds = bool(
                getattr(self.runner, "uses_inputs_embeds", False) and getattr(self.runner, "is_first_pp_rank", True)
            )
            already_prepared_dummy_embeds = uses_embeds and bool(
                getattr(self.gate, "was_dummy_embeds_prepared", lambda: False)()
            )
            if cached_fb is not None:
                extra_dummy = cached_fb
                if (
                    uses_embeds
                    and not already_prepared_dummy_embeds
                    and callable(getattr(model_state, "dummy_inputs_embeds", None))
                ):
                    fresh_embeds = model_state.dummy_inputs_embeds(num_tokens)
                    if isinstance(fresh_embeds, torch.Tensor):
                        inputs_embeds = fresh_embeds
                        extra_dummy = dict(extra_dummy)
                        extra_dummy["inputs_embeds"] = fresh_embeds
            elif already_prepared_dummy_embeds:
                if callable(getattr(model_state, "dummy_inputs_embeds", None)):
                    with self._patch_dummy_inputs_embeds(model_state, lambda *a, **k: inputs_embeds):
                        extra_dummy = model_state.prepare_dummy_inputs(num_reqs, num_tokens)
                else:
                    extra_dummy = model_state.prepare_dummy_inputs(num_reqs, num_tokens)
            elif uses_embeds and callable(getattr(model_state, "dummy_inputs_embeds", None)):
                orig_de = model_state.dummy_inputs_embeds
                de_called = [False]
                de_result: list[Any] = [None]

                def _probe_de(*a: Any, **k: Any):
                    de_called[0] = True
                    de_result[0] = orig_de(*a, **k)
                    return de_result[0]

                with self._patch_dummy_inputs_embeds(model_state, _probe_de):
                    extra_dummy = model_state.prepare_dummy_inputs(num_reqs, num_tokens)
                if not de_called[0]:
                    fresh_embeds = orig_de(num_tokens)
                    if isinstance(fresh_embeds, torch.Tensor):
                        inputs_embeds = fresh_embeds
                        extra_dummy = {**extra_dummy, "inputs_embeds": fresh_embeds}
                elif isinstance(de_result[0], torch.Tensor):
                    inputs_embeds = de_result[0]
            else:
                extra_dummy = model_state.prepare_dummy_inputs(num_reqs, num_tokens)
            model_inputs = {
                "input_ids": (
                    None if (inputs_embeds is not None and drop_input_ids) else input_buffers.input_ids[:num_tokens]
                ),
                "positions": input_buffers.positions[:num_tokens],
                "intermediate_tensors": None,
                **extra_dummy,
            }
            if inputs_embeds is not None and (already_prepared_dummy_embeds or "inputs_embeds" not in model_inputs):
                model_inputs["inputs_embeds"] = inputs_embeds

        with ExitStack() as stack:
            try:
                from vllm.config import set_current_vllm_config
                from vllm.config.compilation import CUDAGraphMode
                from vllm.forward_context import set_forward_context

                try:
                    from vllm.forward_context import BatchDescriptor

                    batch_descriptor = BatchDescriptor(
                        num_tokens=num_tokens,
                        num_active_loras=int(getattr(desc, "num_active_loras", 0) or 0),
                    )
                except ImportError:
                    batch_descriptor = None

                dp_size = max(1, int(getattr(self.runner, "dp_size", self.dp_size)))
                stack.enter_context(set_current_vllm_config(self.runner.vllm_config))
                stack.enter_context(
                    set_forward_context(
                        attn_metadata,
                        self.runner.vllm_config,
                        num_tokens=num_tokens,
                        cudagraph_runtime_mode=CUDAGraphMode.NONE,
                        num_tokens_across_dp=torch.full([dp_size], num_tokens),
                        batch_descriptor=batch_descriptor,
                        slot_mapping=None,
                        is_padding=getattr(padding_batch, "is_padding", None),
                    )
                )
            except ImportError:
                pass

            prepare_engram = getattr(model_state, "prepare_engram", None)
            if callable(prepare_engram):
                prepare_engram()
            if device_metadata is not None and callable(getattr(device_metadata, "begin_forward", None)):
                device_metadata.begin_forward()
            try:
                model_output = self.runner.model(**model_inputs)
            finally:
                if device_metadata is not None and callable(getattr(device_metadata, "finish", None)):
                    device_metadata.finish()

        if getattr(manager, "use_aux_hidden_state_outputs", False) and isinstance(model_output, tuple):
            return model_output[0][:num_tokens], [x[:num_tokens] for x in model_output[1]]
        if isinstance(model_output, torch.Tensor):
            return model_output[:num_tokens]
        return model_output

    def _agree_capture_descriptors(self, manager: Any) -> None:
        """Verify ordered PIECEWISE + FULL capture descriptors and plan reuse state match across all EP ranks."""
        if self.dp_size <= 1 or self.control_group is None or not dist.is_initialized():
            return
        capture_descs = getattr(manager, "_capture_descs", None)
        if isinstance(capture_descs, dict):
            # Mirror upstream ModelCudaGraphManager.capture execution order: PIECEWISE first,
            # then FULL, then any remaining mode sorted deterministically by name.
            def _mode_sort_key(item: tuple[Any, Any]) -> tuple[int, str]:
                mname = _cg_mode_name(item[0])
                order = {"PIECEWISE": 0, "FULL": 1}.get(mname, 2)
                return (order, mname)

            mode_sigs = []
            for mode, descs in sorted(capture_descs.items(), key=_mode_sort_key):
                mname = _cg_mode_name(mode)
                desc_list = list(descs)
                mode_sigs.append(
                    (
                        mname,
                        len(desc_list),
                        tuple(
                            (
                                _cg_mode_name(getattr(d, "cg_mode", mode)),
                                getattr(d, "num_tokens", None),
                                getattr(d, "num_reqs", None),
                                getattr(d, "uniform_token_count", None),
                                getattr(d, "max_query_len", None),
                                getattr(d, "num_ubatches", 1),
                                getattr(d, "num_active_loras", 0),
                                d in self._plans,
                            )
                            for d in desc_list
                        ),
                    )
                )
            capture_sig: Any = tuple(mode_sigs)
        else:
            capture_sig = None
        all_sigs: list[Any] = [None] * self.world
        dist.all_gather_object(all_sigs, capture_sig, group=self.control_group)
        if any(sig != capture_sig for sig in all_sigs):
            raise MegaKernelCollectiveError(
                "graph capture descriptor sequence (PIECEWISE/FULL) or plan reuse state disagrees across ranks; "
                "abort job"
            )

    def install(self) -> None:
        if self._installed:
            raise RuntimeError("MegaKernelGraphController is already installed")
        cls = self.manager_cls
        orig_capture = getattr(cls, "capture", None)
        orig_run = getattr(cls, "run_fullgraph", None)
        orig_release = getattr(cls, "release_graphs", None)
        if not callable(orig_capture) or not callable(orig_run):
            raise RuntimeError("graph manager lacks capture / run_fullgraph methods")
        controller = self

        capture_params = list(inspect.signature(orig_capture).parameters)
        direct_factory_capture = len(capture_params) >= 2 and capture_params[1] == "create_forward_fn"

        @functools.wraps(orig_capture)
        def wrapped_capture(mgr_self: Any, *args: Any, **kwargs: Any):
            if not controller._is_target_manager(mgr_self):
                return orig_capture(mgr_self, *args, **kwargs)
            if not controller._capture_lock.acquire(blocking=False):
                raise RuntimeError("concurrent FULL graph capture is unsupported; abort job")
            try:
                controller._agree_capture_descriptors(mgr_self)
                controller._reserve_capture_pools(mgr_self)
                if direct_factory_capture:
                    create_forward_fn = kwargs.pop("create_forward_fn", None)
                    if create_forward_fn is None:
                        create_forward_fn, *rest_args = args
                        args = tuple(rest_args)
                    wrapped_factory = controller._wrap_create_forward_fn(mgr_self, create_forward_fn)
                    return orig_capture(mgr_self, wrapped_factory, *args, **kwargs)
                with controller._intercept_capture_factory(mgr_self):
                    return orig_capture(mgr_self, *args, **kwargs)
            except BaseException:
                # Discard any plan whose capture did not complete cleanly and unpin orphaned buckets.
                graphs = getattr(mgr_self, "graphs", None)
                if isinstance(graphs, dict):
                    for desc in list(controller._plans):
                        if desc not in graphs:
                            removed = controller._plans.pop(desc, None)
                            controller._captured_mk_descs.discard(desc)
                            controller._verified_fast_descs.pop(desc, None)
                            if removed is not None and hasattr(controller.pool, "unpin_geometry"):
                                active_bkeys = {p.bucket_key for p in controller._plans.values()}
                                for p in controller._plans.values():
                                    active_bkeys.update(getattr(p, "extra_bucket_keys", ()))
                                for rem_key in (removed.bucket_key, *getattr(removed, "extra_bucket_keys", ())):
                                    if rem_key not in active_bkeys:
                                        controller.pool.unpin_geometry(rem_key)
                raise
            finally:
                controller._capture_lock.release()

        @functools.wraps(orig_run)
        def wrapped_run_fullgraph(mgr_self: Any, desc: Any, *args: Any, **kwargs: Any):
            if not controller._is_target_manager(mgr_self):
                return orig_run(mgr_self, desc, *args, **kwargs)
            resolve_dp = getattr(controller.gate, "resolve_dp_step_if_needed", None)
            if callable(resolve_dp):
                resolve_dp(desc=desc)
            plan = controller._plans.get(desc)
            if controller.dp_size > 1:
                if not controller.gate.is_pure_decode():
                    # Step rejection (dummy_run, mixed active/dummy, or group
                    # step contract mismatch) was already globally agreed across
                    # all EP ranks; emit zero extra Gloo collectives here so
                    # plan-present, plan-absent, and non-FULL ranks stay lockstep.
                    if plan is None:
                        if controller._is_captured_mk_desc(desc):
                            if hasattr(controller.pool, "_mark_sessions_failed"):
                                controller.pool._mark_sessions_failed()
                            raise MegaKernelCollectiveError(
                                "captured MegaKernel FULL graph descriptor lost its live plan; abort job"
                            )
                        return orig_run(mgr_self, desc, *args, **kwargs)
                    return controller._run_eager_fallback(
                        mgr_self,
                        desc,
                        local_reason=UnsupportedDecode(
                            f"scheduler did not verify FULL replay step: {controller.gate.current_step_reason()}"
                        ),
                    )
                if getattr(controller.gate, "is_dp_unified_mode", lambda: False)():
                    cached = getattr(controller.gate, "current_dp_preflight_cache", lambda: None)()
                    if plan is None or cached is None or len(cached) != 4 or cached[0] != desc or cached[1] is not plan:
                        controller.pool._mark_sessions_failed()
                        raise MegaKernelCollectiveError(
                            "unified DP FULL graph replay missing agreed preflight cache or plan; abort job"
                        )
                    _, _, first_decoded, per_layer_decoded = cached
                    sync_req = bool(getattr(controller.gate, "current_dp_sync_status_required", lambda: True)())
                    controller._stage_replay_buffers(
                        plan,
                        per_layer_decoded if per_layer_decoded else first_decoded,
                        force_status_reset=(sync_req or controller.dp_async_status_check),
                        async_status=not sync_req,
                        skip_stream_sync=True,
                    )
                    ret = orig_run(mgr_self, desc, *args, **kwargs)
                    controller._commit_replay(plan, per_layer_decoded, force_sync_status=sync_req)
                    return ret
                if plan is None:
                    # Step was globally accepted as FULL decode, so match any
                    # peer that has a MegaKernel plan in one preflight collective
                    # and force the entire EP group to fall back cleanly (or abort
                    # if a captured MegaKernel descriptor lost its live plan, CR-01).
                    is_captured = controller._is_captured_mk_desc(desc)
                    missing_err: Exception = (
                        MegaKernelCollectiveError(
                            "captured MegaKernel FULL graph descriptor lost its live plan; abort job"
                        )
                        if is_captured
                        else UnsupportedDecode("no MegaKernel FULL graph plan for descriptor")
                    )
                    if is_captured and hasattr(controller.pool, "_mark_sessions_failed"):
                        controller.pool._mark_sessions_failed()
                    coordinate_layer_preflight(
                        missing_err,
                        False,
                        controller.control_device,
                        controller.control_group,
                        scratch=controller.pool.get_preflight_scratch(),
                    )
                    if is_captured:
                        raise missing_err
                    return orig_run(mgr_self, desc, *args, **kwargs)
            elif plan is None:
                if controller._is_captured_mk_desc(desc):
                    if hasattr(controller.pool, "_mark_sessions_failed"):
                        controller.pool._mark_sessions_failed()
                    missing_err = MegaKernelCollectiveError(
                        "captured MegaKernel FULL graph descriptor lost its live plan; abort job"
                    )
                    peer_skips_preflight = bool(
                        controller._effective_fast_replay and controller._is_verified_fast_desc(desc)
                    )
                    if (
                        not peer_skips_preflight
                        and controller.world > 1
                        and controller.control_group is not None
                        and dist.is_initialized()
                    ):
                        coordinate_layer_preflight(
                            missing_err,
                            False,
                            controller.control_device,
                            controller.control_group,
                            scratch=controller.pool.get_preflight_scratch(),
                        )
                    raise missing_err
                return orig_run(mgr_self, desc, *args, **kwargs)
            was_fast_path = controller._can_use_uncoordinated_fast_replay(plan)
            accepted, first_decoded, per_layer_decoded, local_reason = controller._preflight_replay(plan)
            if not accepted:
                if was_fast_path and controller.world > 1 and controller.gate.is_pure_decode():
                    controller.pool._mark_sessions_failed()
                    raise MegaKernelCollectiveError(
                        "fast FULL graph replay preflight failed locally on multi-rank job without consensus; "
                        f"abort job: {local_reason}"
                    )
                return controller._run_eager_fallback(mgr_self, desc, local_reason=local_reason)
            assert first_decoded is not None
            controller._stage_replay_buffers(plan, per_layer_decoded)
            ret = orig_run(mgr_self, desc, *args, **kwargs)
            controller._commit_replay(plan, per_layer_decoded)
            return ret

        wrapped_run_fullgraph._megakernel_graph_ctrl_wrapped = True  # type: ignore[attr-defined]
        self._originals = {"capture": orig_capture, "run_fullgraph": orig_run}
        self._wrappers = {"capture": wrapped_capture, "run_fullgraph": wrapped_run_fullgraph}
        if callable(orig_release):

            @functools.wraps(orig_release)
            def wrapped_release(mgr_self: Any, *args: Any, **kwargs: Any):
                if not controller._is_target_manager(mgr_self):
                    return orig_release(mgr_self, *args, **kwargs)
                # CR-03 + CR-05: Split draining, native graph invalidation, and resource
                # retirement so captured-descriptor tombstones and pinned geometries are
                # retained whenever DMA completion is unconfirmed or native release fails.
                drain_err = controller.drain_async_status_checks()
                native_err: Exception | None = None
                orig_ret = None
                try:
                    orig_ret = orig_release(mgr_self, *args, **kwargs)
                    controller._native_release_failed = False
                except Exception as exc:
                    native_err = exc
                    controller._native_release_failed = True
                controller._clear_plans_and_tombstones()
                if drain_err is not None and native_err is not None:
                    raise MegaKernelCollectiveError(
                        f"{drain_err}; native release_graphs also failed: {native_err}"
                    ) from drain_err
                if drain_err is not None:
                    raise drain_err
                if native_err is not None:
                    raise native_err
                return orig_ret

            self._originals["release_graphs"] = orig_release
            self._wrappers["release_graphs"] = wrapped_release

        # Ensure an earlier gate instance hook on runner.cudagraph_manager.run_fullgraph
        # never shadows this controller's class-level wrapper (CR-08).
        detach_fn = getattr(self.gate, "detach_instance_hook", None)
        runner_mgr = getattr(self.runner, "cudagraph_manager", None)
        if callable(detach_fn) and runner_mgr is not None:
            detach_fn(runner_mgr, "run_fullgraph")

        for name, wrapper in self._wrappers.items():
            setattr(cls, name, wrapper)
        if self.dp_size == 1:
            set_plan_guard = getattr(self.gate, "set_dp1_plan_guard", None)
            if callable(set_plan_guard):
                set_plan_guard(self.check_captured_plan_intact)
        self._installed = True

    def release_plans(self) -> None:
        drain_err = self.drain_async_status_checks()
        self._clear_plans_and_tombstones()
        if drain_err is not None:
            raise drain_err
        if self._native_release_failed:
            raise MegaKernelCollectiveError(
                "native graph release previously failed; retaining captured tombstones and pinned geometries"
            )

    def uninstall(self) -> None:
        if not self._installed:
            return
        if self.dp_size == 1:
            set_plan_guard = getattr(self.gate, "set_dp1_plan_guard", None)
            if callable(set_plan_guard):
                set_plan_guard(None)
        for name, wrapper in self._wrappers.items():
            if getattr(self.manager_cls, name, None) is wrapper:
                setattr(self.manager_cls, name, self._originals[name])
        self._originals.clear()
        self._wrappers.clear()
        self._installed = False

    def close(self) -> None:
        if self._closed:
            return
        try:
            self.release_plans()
        finally:
            if not self.has_unconfirmed_teardown:
                self.uninstall()
                self._closed = True
