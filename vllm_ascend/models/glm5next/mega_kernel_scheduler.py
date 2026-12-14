# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""vLLM-Ascend V2 scheduler evidence for MegaKernel (eager, graph modes, and MTP).

Usage, after imports and BEFORE worker/model initialization on every worker::

    from vllm_ascend.worker.v2.model_runner import NPUModelRunner

    gate = V2SchedulerEvidence(NPUModelRunner)
    gate.install()
    adapter = DecodeLayerAdapter(backend, coordinate, gate.execution_mode, gate.is_pure_decode)
    # Install adapter on each supported actual layer, before execution.

This Python integration is off by default; it classifies pure non-speculative
decode and uniform MTP verification steps across eager, PIECEWISE, and FULL
graph modes using host metadata only. Hook once in every worker process.
Exact TP/EP admission and job-wide failure handling remain mandatory.
"""

from __future__ import annotations

import contextvars
import functools
import hashlib
import inspect
import json
import struct
import sys
import threading
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np

try:
    from vllm_ascend.models.glm5next.mega_kernel_collectives import (
        DUMMY_DP_TP_FINGERPRINT_WORDS as _DUMMY_DP_TP_FINGERPRINT_WORDS,
    )
    from vllm_ascend.models.glm5next.mega_kernel_collectives import (
        compute_tp_batch_fingerprint_words as _compute_tp_batch_fingerprint_words,
    )
except ImportError:
    _DUMMY_DP_TP_FINGERPRINT_WORDS: tuple[int, ...] = (0x10000,) * 8

    def _compute_tp_batch_fingerprint_words(
        actual_rows: int,
        req_ids: Any,
        computed: np.ndarray,
        counts: np.ndarray,
    ) -> tuple[int, ...]:
        """Standalone fallback identical to ``mega_kernel_collectives.compute_tp_batch_fingerprint_words``."""
        if type(actual_rows) is not int or actual_rows < 1:
            raise ValueError("actual_rows must be a positive integer")
        if len(req_ids) != actual_rows:
            raise ValueError("req_ids length must equal actual_rows")
        h = hashlib.blake2b(digest_size=16)
        h.update(struct.pack("<Q", actual_rows))
        for rid in req_ids:
            if not isinstance(rid, str):
                raise ValueError("request ID must be a string")
            raw = rid.encode("utf-8")
            h.update(struct.pack("<I", len(raw)))
            h.update(raw)
        for name, arr in (("computed", computed), ("counts", counts)):
            if (
                not isinstance(arr, np.ndarray)
                or arr.ndim != 1
                or arr.size != actual_rows
                or arr.dtype.kind not in "iu"
            ):
                raise ValueError(f"{name} must be a 1-D integer NumPy array of length {actual_rows}")
            if arr.dtype.kind == "u" and int(arr.max()) > 2**63 - 1:
                raise ValueError(f"{name} contains unsigned integer exceeding signed int64 range")
            h.update(np.ascontiguousarray(arr, dtype="<i8").tobytes())
        return struct.unpack("<8H", h.digest())


_SUPPORTED_CONFIGURED_CG_MODES = frozenset({"NONE", "PIECEWISE", "FULL", "FULL_DECODE_ONLY", "FULL_AND_PIECEWISE"})
_RUNTIME_CG_TO_EXEC_MODE = {
    "NONE": "eager",
    "PIECEWISE": "piecewise_graph",
    "FULL": "full_graph",
}


class EvidenceUnavailable(ValueError):
    pass


@dataclass(frozen=True)
class _StepClassification:
    logical_step_id: str
    execution_mode: str
    actual_rows: int
    physical_rows: int
    tokens_per_req: int
    padded_tokens: int
    ep_step_id: str = ""
    tp_fingerprint_words: tuple[int, ...] | None = None
    req_snapshot: tuple[Any, ...] | None = None


def _compute_sha256_digests_from_snapshot(snapshot: tuple[Any, ...]) -> tuple[str, str]:
    """Build canonical 64-char SHA-256 step and EP digests lazily from an immutable step snapshot."""
    execution_mode, physical_rows, actual_rows, tokens_per_req, padded_tokens, ids, computed_vals, count_vals = snapshot
    payload = {
        "mode": execution_mode,
        "physical_rows": physical_rows,
        "actual_rows": actual_rows,
        "tokens_per_req": tokens_per_req,
        "padded_tokens": padded_tokens,
        "reqs": [[rid, int(computed_vals[i]), int(count_vals[i])] for i, rid in enumerate(ids)],
    }
    digest = hashlib.sha256(json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")).hexdigest()
    ep_payload = {
        "mode": execution_mode,
        "physical_rows": physical_rows,
        "tokens_per_req": tokens_per_req,
        "padded_tokens": padded_tokens,
    }
    ep_digest = hashlib.sha256(
        json.dumps(ep_payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    ).hexdigest()
    return digest, ep_digest


@dataclass
class _Frame:
    owner: Any
    runner: Any
    scheduler_output: Any
    thread_id: int
    permitted_execute: bool
    local_dummy: bool = False
    needs_mixed_prepare_sync: bool = False
    mixed_prepare_synced: bool = False
    post_dp_sync_entered: bool = False
    dp_unified_mode: bool = False
    dp_dispatch_completed: bool = False
    dp_zero_token_exit: bool = False
    dp_vote_attempted: bool = False
    dp_vote_completed: bool = False
    dp_local_pure: bool = False
    dp_local_error: Exception | None = None
    dp_sync_status_required: bool = True
    dp_has_full_plan: bool = False
    dp_preflight_cache: Any = None
    dp_fallback_prepared_inputs: Any = None
    dp_in_fallback_prep: bool = False
    dp_dummy_input_batch: Any = None
    dp_dummy_num_tokens: int | None = None
    dp_dummy_embeds_prepared: bool = False
    dp_dummy_embeds_result: Any = None
    dp_active_embeds_result: Any = None
    prepare_calls: int = 0
    pure: bool = False
    reason: str = "unprepared"
    execution_mode: str = "unsupported"
    logical_step_id: str | None = None
    ep_step_id: str | None = None
    tp_fingerprint_words: tuple[int, ...] | None = None
    req_snapshot: tuple[Any, ...] | None = None
    rows: int = 0
    actual_rows: int = 0
    tokens_per_req: int = 0
    padded_tokens: int = 0
    batch_desc: Any = None
    input_batch: Any = None
    step_metadata_cache: dict[Any, Any] = field(default_factory=dict)
    step_preflight_verdict: str | None = None
    step_abort_hooks: list[Callable[[bool], None]] = field(default_factory=list)


_frame = contextvars.ContextVar("megakernel_v2_decode_evidence", default=None)


def _cpu_int_array(obj: Any, name: str, n: int) -> np.ndarray:
    v = getattr(obj, name, None)
    if not isinstance(v, np.ndarray) or v.ndim != 1 or v.size != n or v.dtype.kind not in "iu":
        raise EvidenceUnavailable(f"{name} must be an active-request CPU integer array")
    if v.dtype.kind == "u" and n > 0 and int(v.max()) >= 2**63:
        raise EvidenceUnavailable(f"{name} exceeds signed int64 range")
    return v


def _cpu_bool_array(obj: Any, name: str, n: int, *, optional: bool = False) -> np.ndarray:
    v = getattr(obj, name, None)
    if v is None and optional:
        return np.zeros(n, dtype=np.bool_)
    if not isinstance(v, np.ndarray) or v.ndim != 1 or v.size != n or v.dtype.kind != "b":
        raise EvidenceUnavailable(f"{name} must be an active-request CPU boolean array")
    return v


def _int(obj: Any, name: str) -> int:
    x = getattr(obj, name, None)
    if isinstance(x, (bool, np.bool_)) or not isinstance(x, (int, np.integer)):
        raise EvidenceUnavailable(f"{name} is unavailable")
    return int(x)


def _has_scheduled_tokens(scheduler_output: Any) -> bool:
    """Return False when a real V2 SchedulerOutput explicitly schedules 0 tokens."""
    total = getattr(scheduler_output, "total_num_scheduled_tokens", None)
    if type(total) is int:
        return total > 0
    mapping = getattr(scheduler_output, "num_scheduled_tokens", None)
    if isinstance(mapping, Mapping):
        return sum(int(v) for v in mapping.values()) > 0
    return True


def _classify_step(
    runner: Any,
    scheduler_output: Any,
    req_state: Any,
    desc: Any,
    batch: Any,
    *,
    max_rows_per_source: int | None = None,
    compute_digest: bool = True,
    compute_tp_fingerprint: bool = False,
) -> _StepClassification:
    """Classify a real V2 step into eager/graph decode or uniform MTP verification.

    The returned digest permits matching only after confirming TP/EP peers
    receive identical request IDs, mode, padding, and token counters; it is not
    a cross-rank handshake. NumPy fields are host metadata; no NPU tensor reads
    or synchronization.
    """
    runtime_cg_name = getattr(getattr(desc, "cg_mode", None), "name", None)
    if runtime_cg_name not in _RUNTIME_CG_TO_EXEC_MODE:
        raise EvidenceUnavailable(f"unsupported runtime graph mode: {runtime_cg_name}")
    config = getattr(runner, "vllm_config", None)
    model_config = getattr(config, "model_config", None)
    compilation = getattr(config, "compilation_config", None)
    enforce_eager = getattr(model_config, "enforce_eager", None)
    if type(enforce_eager) is not bool:
        raise EvidenceUnavailable("model enforce_eager configuration is unavailable")
    configured_cg_name = getattr(getattr(compilation, "cudagraph_mode", None), "name", None)
    if configured_cg_name not in _SUPPORTED_CONFIGURED_CG_MODES:
        raise EvidenceUnavailable(f"unsupported configured graph mode: {configured_cg_name}")
    if enforce_eager:
        if configured_cg_name != "NONE" or runtime_cg_name != "NONE":
            raise EvidenceUnavailable("graph replay/capture disagrees with enforce_eager configuration")
    else:
        if runtime_cg_name == "PIECEWISE" and configured_cg_name not in ("PIECEWISE", "FULL_AND_PIECEWISE"):
            raise EvidenceUnavailable("PIECEWISE runtime replay disagrees with configured graph mode")
        if runtime_cg_name == "FULL" and configured_cg_name not in ("FULL", "FULL_DECODE_ONLY", "FULL_AND_PIECEWISE"):
            raise EvidenceUnavailable("FULL runtime replay disagrees with configured graph mode")
    if getattr(runner, "pcp_manager", None) is not None:
        raise EvidenceUnavailable("PCP partition is unsupported")
    if getattr(batch, "is_dummy", None) is not False:
        raise EvidenceUnavailable("dummy or unknown batch")
    num_ubatches = getattr(desc, "num_ubatches", 1)
    if num_ubatches is not None and int(num_ubatches) != 1:
        raise EvidenceUnavailable("microbatching is unsupported")
    num_active_loras = getattr(desc, "num_active_loras", 0)
    if num_active_loras is not None and int(num_active_loras) != 0:
        raise EvidenceUnavailable("LoRA execution is unsupported")

    ids = getattr(req_state, "req_ids", None)
    batch_ids = getattr(batch, "req_ids", None)
    if not isinstance(ids, (list, tuple)) or not isinstance(batch_ids, (list, tuple)):
        raise EvidenceUnavailable("request IDs are unavailable")
    n = len(ids)
    if not n or not all(isinstance(s, str) and s for s in ids) or len(set(ids)) != n:
        raise EvidenceUnavailable("empty, invalid or duplicate request IDs")
    if list(batch_ids) != list(ids) or _int(batch, "num_reqs") != n:
        raise EvidenceUnavailable("batch request mapping changed")

    counts = _cpu_int_array(req_state, "num_scheduled_tokens", n)
    tokens_per_req = int(counts[0])
    if tokens_per_req < 1 or not np.all(counts == tokens_per_req):
        raise EvidenceUnavailable("not uniform scheduled token count per active request")
    scheduled = getattr(scheduler_output, "num_scheduled_tokens", None)
    if not isinstance(scheduled, dict) or any(scheduled.get(rid) != tokens_per_req for rid in ids):
        raise EvidenceUnavailable("scheduler request counts disagree")

    actual_tokens = n * tokens_per_req
    if _int(batch, "num_tokens") != actual_tokens:
        raise EvidenceUnavailable("batch token count disagrees with scheduled requests")

    spec = getattr(scheduler_output, "scheduled_spec_decode_tokens", None)
    if not isinstance(spec, dict):
        raise EvidenceUnavailable("speculative scheduled tokens metadata unavailable")
    num_draft_tokens = _int(batch, "num_draft_tokens")
    if tokens_per_req == 1:
        if any(bool(tokens) for tokens in spec.values()) or num_draft_tokens != 0:
            raise EvidenceUnavailable("speculative or unknown scheduled tokens")
    else:
        drafts_per_req = tokens_per_req - 1
        spec_config = getattr(config, "speculative_config", None)
        if spec_config is not None:
            if getattr(spec_config, "enable_adaptive_verification", False):
                raise EvidenceUnavailable("adaptive speculative verification is unsupported")
            max_spec = getattr(spec_config, "num_speculative_tokens", None)
            if max_spec is not None and drafts_per_req > int(max_spec):
                raise EvidenceUnavailable("draft tokens exceed configured num_speculative_tokens")
        cache_config = getattr(config, "cache_config", None)
        if getattr(cache_config, "use_replayssm", False):
            raise EvidenceUnavailable("RecoverSSM speculative verification is unsupported")
        if num_draft_tokens != n * drafts_per_req:
            raise EvidenceUnavailable("non-uniform speculative draft token count")
        id_set = set(ids)
        total_spec_tokens = 0
        for rid, tokens in spec.items():
            if not isinstance(tokens, (list, tuple)):
                raise EvidenceUnavailable("invalid speculative token sequence")
            if rid not in id_set and tokens:
                raise EvidenceUnavailable("unknown request in scheduled_spec_decode_tokens")
            total_spec_tokens += len(tokens)
        if total_spec_tokens != num_draft_tokens:
            raise EvidenceUnavailable("scheduler speculative draft total disagrees")
        for rid in ids:
            if len(spec.get(rid, ())) != drafts_per_req:
                raise EvidenceUnavailable("speculative draft count disagrees per request")

    padded_tokens = _int(batch, "num_tokens_after_padding")
    if runtime_cg_name == "NONE":
        if padded_tokens != actual_tokens:
            raise EvidenceUnavailable("padded token count in eager mode")
        physical_rows = n
    elif runtime_cg_name == "FULL":
        if padded_tokens < actual_tokens or padded_tokens % tokens_per_req != 0:
            raise EvidenceUnavailable("FULL graph padding is incompatible with uniform token count")
        physical_rows = padded_tokens // tokens_per_req
        desc_num_reqs = getattr(desc, "num_reqs", None)
        if desc_num_reqs is not None and int(desc_num_reqs) != physical_rows:
            raise EvidenceUnavailable("FULL graph descriptor request count disagrees with padded tokens")
        desc_utc = getattr(desc, "uniform_token_count", None)
        if desc_utc is not None and int(desc_utc) != tokens_per_req:
            raise EvidenceUnavailable("FULL graph descriptor uniform_token_count disagrees")
        batch_pad_reqs = getattr(batch, "num_reqs_after_padding", None)
        if batch_pad_reqs is not None and int(batch_pad_reqs) != physical_rows:
            raise EvidenceUnavailable("batch num_reqs_after_padding disagrees with FULL graph descriptor")
    else:  # PIECEWISE
        if padded_tokens < actual_tokens:
            raise EvidenceUnavailable("PIECEWISE padded tokens smaller than actual tokens")
        if padded_tokens % tokens_per_req == 0 and (
            max_rows_per_source is None or padded_tokens // tokens_per_req <= max_rows_per_source
        ):
            physical_rows = padded_tokens // tokens_per_req
        else:
            physical_rows = n

    # Do not trust GDN num_prefills: its builder can rewrite a final one-token
    # prefill as decode for scheduling purposes.
    if np.any(_cpu_bool_array(req_state, "is_prefilling_np", n)):
        raise EvidenceUnavailable("a request is still prefilling")
    if np.any(_cpu_bool_array(req_state, "prefill_runs_as_decode_np", n, optional=True)):
        raise EvidenceUnavailable("prefill disguised as decode")
    prefill_len = _cpu_int_array(req_state, "prefill_len_np", n)
    done_prefill = _cpu_int_array(req_state, "num_computed_prefill_tokens_np", n)
    if np.any(prefill_len < 0) or np.any(done_prefill < prefill_len):
        raise EvidenceUnavailable("prompt has not been fully processed")
    computed = _cpu_int_array(batch, "num_computed_tokens_np", n)
    if np.any(computed < 0):
        raise EvidenceUnavailable("invalid computed token count")

    execution_mode = _RUNTIME_CG_TO_EXEC_MODE[runtime_cg_name]
    req_snapshot: tuple[Any, ...] = (
        execution_mode,
        physical_rows,
        n,
        tokens_per_req,
        padded_tokens,
        tuple(ids),
        tuple(int(v) for v in computed),
        tuple(int(v) for v in counts),
    )
    tp_fingerprint_words: tuple[int, ...] | None = None
    if compute_tp_fingerprint:
        tp_fingerprint_words = _compute_tp_batch_fingerprint_words(n, ids, computed, counts)
    if compute_digest:
        digest, ep_digest = _compute_sha256_digests_from_snapshot(req_snapshot)
    else:
        digest = ""
        ep_digest = ""
    return _StepClassification(
        logical_step_id=digest,
        execution_mode=execution_mode,
        actual_rows=n,
        physical_rows=physical_rows,
        tokens_per_req=tokens_per_req,
        padded_tokens=padded_tokens,
        ep_step_id=ep_digest,
        tp_fingerprint_words=tp_fingerprint_words,
        req_snapshot=req_snapshot,
    )


def _classify(runner: Any, scheduler_output: Any, req_state: Any, desc: Any, batch: Any) -> str:
    """Return an opaque deterministic step key, or reject without inference."""
    return _classify_step(runner, scheduler_output, req_state, desc, batch).logical_step_id


def _default_capture_guard() -> bool:
    # True means execution is not tracing and the NPU stream is not captured.
    # Fail closed when either capability is unavailable or raises.
    try:
        import torch

        return (not torch.compiler.is_compiling()) and (not torch.npu.is_current_stream_capturing())
    except (AttributeError, RuntimeError):
        return False


class V2SchedulerEvidence:
    """Scoped evidence of actual vLLM scheduler phases for one model execution."""

    def __init__(self, runner_class: type, *, capture_guard: Callable[[], bool] = _default_capture_guard):
        if not callable(capture_guard):
            raise TypeError("capture_guard must be callable")
        self.runner_class = runner_class
        self.capture_guard = capture_guard
        self._originals: dict[str, Any] = {}
        self._wrappers: dict[str, Any] = {}
        self._instance_hooks: list[tuple[Any, str, bool, Any, Any]] = []
        self._wrapped_attr_map: dict[tuple[int, str], Any] = {}
        self._inherited_cls_descs: dict[tuple[int, str], Any] = {}
        self._dp_dispatch_targets: list[tuple[Any, str]] = []
        self._installed = False
        self._step_agreement = None
        self._step_agreement_arity = 0
        self._step_agreement_third_is_error = False
        self._dp_execute_gate: Callable[[bool], bool | tuple[bool, bool]] | None = None
        self._dp_mixed_prepare_sync: Callable[[Exception | None], None] | None = None
        self._dp_unified_agreement: Callable[..., Any] | None = None
        self._dp_unified_tp_size: int = 1
        self._dp_unified_accepts_full_plan: bool = False
        self._dp_preflight_hook: Callable[[Any, Any], tuple[bool, bool, Any, Exception | None]] | None = None
        self._dp_fallback_prep_hook: Callable[[Any, Any], tuple[Any, Exception | None]] | None = None
        self._dp_fallback_error_sync: Callable[[Exception | None], None] | None = None
        self._steady_state_predicate: Callable[[Any], bool] | None = None
        self._skip_non_decode_predicate: Callable[[Any], bool] | None = None
        self._dp1_plan_guard: Callable[[Any], None] | None = None
        self._max_rows_per_source: int | None = None
        self._execute_lock = threading.Lock()

    def set_dp_execute_gate(self, gate_fn: Callable[[bool], bool | tuple[bool, bool]] | None) -> None:
        if gate_fn is not None and not callable(gate_fn):
            raise TypeError("dp_execute_gate must be callable or None")
        if gate_fn is not None and self._dp_unified_agreement is not None:
            raise RuntimeError("cannot mix legacy dp_execute_gate with unified DP step agreement")
        self._dp_execute_gate = gate_fn

    def set_dp_mixed_prepare_sync(self, sync_fn: Callable[[Exception | None], None] | None) -> None:
        if sync_fn is not None and not callable(sync_fn):
            raise TypeError("dp_mixed_prepare_sync must be callable or None")
        self._dp_mixed_prepare_sync = sync_fn

    def set_dp_unified_agreement(
        self,
        agreement: Callable[..., Any] | None,
        *,
        tp_size: int = 1,
    ) -> None:
        """Register the single post-dispatch pre-forward EP collective for DP > 1."""
        if agreement is not None and not callable(agreement):
            raise TypeError("dp_unified_agreement must be callable or None")
        if type(tp_size) is not int or tp_size < 1:
            raise ValueError("tp_size must be a positive integer")
        if agreement is not None and (self._step_agreement is not None or self._dp_execute_gate is not None):
            raise RuntimeError("cannot mix unified DP agreement with legacy step_agreement or dp_execute_gate")
        self._dp_unified_agreement = agreement
        self._dp_unified_tp_size = tp_size
        if agreement is None:
            self._dp_unified_accepts_full_plan = False
        else:
            params = inspect.signature(agreement).parameters
            self._dp_unified_accepts_full_plan = "has_full_plan" in params or any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
            )

    def set_dp_preflight_hook(
        self,
        hook: Callable[[Any, Any], tuple[bool, bool, Any, Exception | None]] | None,
    ) -> None:
        """Register optional pre-vote local replay preflight & async-status poll hook for DP > 1."""
        if hook is not None and not callable(hook):
            raise TypeError("dp_preflight_hook must be callable or None")
        self._dp_preflight_hook = hook
        owner = getattr(hook, "__self__", None) if hook is not None else None
        prep_fn = getattr(owner, "prepare_dp_eager_fallback_inputs", None) if owner is not None else None
        sync_fn = getattr(owner, "sync_dp_fallback_error", None) if owner is not None else None
        self._dp_fallback_prep_hook = prep_fn if callable(prep_fn) else None
        self._dp_fallback_error_sync = sync_fn if callable(sync_fn) else None

    def set_dp_fallback_hooks(
        self,
        prep_hook: Callable[[Any, Any], tuple[Any, Exception | None]] | None,
        error_sync: Callable[[Exception | None], None] | None,
    ) -> None:
        """Register optional coordinated FULL eager-fallback input preparation hooks."""
        if prep_hook is not None and not callable(prep_hook):
            raise TypeError("prep_hook must be callable or None")
        if error_sync is not None and not callable(error_sync):
            raise TypeError("error_sync must be callable or None")
        self._dp_fallback_prep_hook = prep_hook
        self._dp_fallback_error_sync = error_sync

    def is_dp_unified_mode(self) -> bool:
        """Return True when the active frame (or gate) uses unified single-collective DP agreement."""
        frame = self._active_frame()
        if frame is not None:
            return bool(frame.dp_unified_mode)
        return self._dp_unified_agreement is not None

    def is_local_dummy(self) -> bool:
        frame = self._active_frame()
        return True if frame is None else bool(frame.local_dummy)

    def is_provisional_pure_decode(self) -> bool:
        """Return True when unified DP > 1 locally classified pure decode and awaits pre-forward vote."""
        frame = self._active_frame()
        return bool(
            frame is not None
            and frame.dp_unified_mode
            and not frame.dp_vote_completed
            and frame.dp_local_pure
            and not frame.local_dummy
        )

    def current_dp_sync_status_required(self) -> bool:
        frame = self._active_frame()
        return True if frame is None else bool(frame.dp_sync_status_required)

    def current_dp_preflight_cache(self) -> Any:
        frame = self._active_frame()
        return None if frame is None else frame.dp_preflight_cache

    def current_dummy_batch(self) -> Any:
        frame = self._active_frame()
        return None if frame is None else frame.dp_dummy_input_batch

    def was_dummy_embeds_prepared(self) -> bool:
        frame = self._active_frame()
        return False if frame is None else bool(frame.dp_dummy_embeds_prepared)

    def current_dummy_embeds(self) -> Any:
        frame = self._active_frame()
        return None if frame is None else frame.dp_dummy_embeds_result

    def current_active_embeds(self) -> Any:
        frame = self._active_frame()
        return None if frame is None else frame.dp_active_embeds_result

    def consume_dp_fallback_prepared_inputs(self, desc: Any, is_local_dummy: bool) -> Any:
        """Return and clear pre-validated fallback inputs prepared during the unified DP barrier."""
        frame = self._active_frame()
        if frame is None or frame.dp_fallback_prepared_inputs is None:
            return None
        kind, cached_desc, payload = frame.dp_fallback_prepared_inputs
        expected_kind = "dummy" if is_local_dummy else "active"
        if kind != expected_kind:
            return None
        if desc is not None and cached_desc is not None and not (cached_desc is desc or cached_desc == desc):
            return None
        frame.dp_fallback_prepared_inputs = None
        if expected_kind == "dummy" and isinstance(payload, tuple) and len(payload) == 2:
            clean_extra, had_placeholder = payload
            if (
                isinstance(clean_extra, dict)
                and (had_placeholder or "inputs_embeds" in clean_extra)
                and frame.dp_dummy_embeds_result is not None
            ):
                merged = dict(clean_extra)
                merged["inputs_embeds"] = frame.dp_dummy_embeds_result
                return merged
            return clean_extra
        if (
            expected_kind == "active"
            and isinstance(payload, dict)
            and "inputs_embeds" in payload
            and frame.dp_active_embeds_result is not None
        ):
            merged = dict(payload)
            merged["inputs_embeds"] = frame.dp_active_embeds_result
            return merged
        return payload

    def _default_dp_post_vote_prep(
        self,
        runner: Any,
        desc: Any,
        frame: _Frame,
        *,
        include_non_full: bool = False,
    ) -> tuple[Any, Exception | None]:
        """Prepare non-collective model_state inputs before the CR-11 barrier when no graph controller is attached."""
        if not include_non_full:
            return None, None
        model_state = getattr(runner, "model_state", None)
        if model_state is None:
            return None, None
        prev_in_prep = frame.dp_in_fallback_prep
        frame.dp_in_fallback_prep = True
        try:
            if not frame.local_dummy and frame.input_batch is not None:
                if callable(getattr(model_state, "prepare_inputs", None)):
                    extra = model_state.prepare_inputs(frame.input_batch, runner.req_states)
                    return ("active", desc, extra), None
                return None, None
            if not callable(getattr(model_state, "prepare_dummy_inputs", None)):
                return None, None
            num_tokens = int(getattr(desc, "num_tokens", 0) or frame.dp_dummy_num_tokens or 0)
            if num_tokens <= 0:
                return None, None
            num_reqs = getattr(desc, "num_reqs", None) or min(num_tokens, getattr(runner, "max_num_reqs", num_tokens))
            placeholder = object()
            had_own_de = False
            orig_own_de = None
            stubbed_de = False
            if callable(getattr(model_state, "dummy_inputs_embeds", None)):
                had_own_de = hasattr(model_state, "__dict__") and "dummy_inputs_embeds" in model_state.__dict__
                orig_own_de = model_state.__dict__.get("dummy_inputs_embeds") if had_own_de else None
                model_state.dummy_inputs_embeds = lambda *a, **k: placeholder
                stubbed_de = True
            try:
                raw_dummy = model_state.prepare_dummy_inputs(num_reqs, num_tokens)
            finally:
                if stubbed_de:
                    if had_own_de:
                        model_state.dummy_inputs_embeds = orig_own_de
                    elif hasattr(model_state, "__dict__") and "dummy_inputs_embeds" in model_state.__dict__:
                        delattr(model_state, "dummy_inputs_embeds")
            if isinstance(raw_dummy, dict):
                had_placeholder = any(v is placeholder for v in raw_dummy.values())
                clean_extra = {k: v for k, v in raw_dummy.items() if v is not placeholder}
                return ("dummy", desc, (clean_extra, had_placeholder)), None
            return ("dummy", desc, raw_dummy), None
        except Exception as exc:
            return None, exc
        finally:
            frame.dp_in_fallback_prep = prev_in_prep

    def _wrap_target_attr(self, target: Any, attr: str, wrapper_factory: Callable[[Any], Any]) -> None:
        current = getattr(target, attr, None) if target is not None else None
        if not callable(current):
            return
        key = (id(target), attr)
        if self._wrapped_attr_map.get(key) is current:
            # CR-07: If this wrapper shadows an inherited class method whose class
            # definition was replaced after attachment, detach and re-wrap the new method.
            if key in self._inherited_cls_descs:
                cur_cls_desc = inspect.getattr_static(type(target), attr, None)
                if cur_cls_desc is not self._inherited_cls_descs[key]:
                    self.detach_instance_hook(target, attr)
                    current = getattr(target, attr, None)
                    if not callable(current):
                        return
                else:
                    return
            else:
                return
        if any(t is target and a == attr and current is w for t, a, _, _, w in self._instance_hooks):
            self._wrapped_attr_map[key] = current
            return
        had_own = hasattr(target, "__dict__") and attr in target.__dict__
        orig_own = target.__dict__.get(attr) if had_own else None
        wrapped = wrapper_factory(current)
        setattr(target, attr, wrapped)
        self._instance_hooks.append((target, attr, had_own, orig_own, wrapped))
        self._wrapped_attr_map[key] = wrapped
        if not had_own and not isinstance(target, type):
            self._inherited_cls_descs[key] = inspect.getattr_static(type(target), attr, None)
        else:
            self._inherited_cls_descs.pop(key, None)

    def detach_instance_hook(self, target: Any, attr: str) -> None:
        """Restore and remove our instance hook on ``(target, attr)`` if currently installed."""
        for idx in range(len(self._instance_hooks) - 1, -1, -1):
            t, a, had_own, orig_own, wrapped = self._instance_hooks[idx]
            if t is target and a == attr:
                if getattr(target, attr, None) is wrapped:
                    if had_own:
                        setattr(target, attr, orig_own)
                    else:
                        delattr(target, attr)
                self._instance_hooks.pop(idx)
        self._wrapped_attr_map.pop((id(target), attr), None)
        self._inherited_cls_descs.pop((id(target), attr), None)

    def mark_dp_dispatch_result(self, runner: Any, dispatch_result: Any) -> None:
        """Observe successful native ``dispatch_cg_and_sync_dp`` return for ``runner``."""
        frame = self._active_frame()
        if frame is None or not frame.dp_unified_mode or (runner is not None and frame.runner is not runner):
            return
        desc = None
        if isinstance(dispatch_result, tuple):
            for item in dispatch_result:
                if hasattr(item, "num_tokens"):
                    desc = item
                    break
        elif hasattr(dispatch_result, "num_tokens"):
            desc = dispatch_result
        num_tokens = getattr(desc, "num_tokens", None) if desc is not None else None
        if type(num_tokens) is int and num_tokens == 0:
            frame.dp_zero_token_exit = True
            return
        if desc is not None and frame.batch_desc is None:
            frame.batch_desc = desc
        frame.dp_dispatch_completed = True

    def _refresh_dp_dispatch_hooks(self, runner: Any) -> None:
        """Ensure dispatch_cg_and_sync_dp observers stay bound even after late monkey-patching (CR-07)."""
        gate = self

        def _make_observer(bound_runner: Any) -> Callable[[Any], Any]:
            def _factory(orig: Any) -> Any:
                @functools.wraps(orig)
                def _observed(*args: Any, **kwargs: Any):
                    res = orig(*args, **kwargs)
                    gate.mark_dp_dispatch_result(bound_runner, res)
                    return res

                return _observed

            return _factory

        if callable(getattr(runner, "dispatch_cg_and_sync_dp", None)):
            self._wrap_target_attr(runner, "dispatch_cg_and_sync_dp", _make_observer(runner))
        module_observer = _make_observer(None)
        for target, attr in self._dp_dispatch_targets:
            self._wrap_target_attr(target, attr, module_observer)
        for mod_name in (
            "vllm_ascend.patch.worker.patch_model_runner",
            "vllm.v1.worker.gpu.model_runner",
        ):
            mod = sys.modules.get(mod_name)
            if mod is not None and callable(getattr(mod, "dispatch_cg_and_sync_dp", None)):
                self._wrap_target_attr(mod, "dispatch_cg_and_sync_dp", module_observer)

    def attach_dp_step_hooks(
        self,
        runner: Any,
        *,
        dispatch_targets: tuple[tuple[Any, str], ...] = (),
        wrap_run_fullgraph: bool = True,
    ) -> None:
        """Attach unified post-dispatch pre-embedding hooks for DP x TP = EP on ``runner``."""
        gate = self
        for target, attr in dispatch_targets:
            if not any(t is target and a == attr for t, a in self._dp_dispatch_targets):
                self._dp_dispatch_targets.append((target, attr))
        self._refresh_dp_dispatch_hooks(runner)

        def _make_pre_vote(
            orig: Any,
            *,
            pass_first_desc: bool = False,
            mark_dummy_embeds: bool = False,
            mark_active_embeds: bool = False,
            pre_embeds: bool = False,
        ) -> Any:
            @functools.wraps(orig)
            def _wrapped(*args: Any, **kwargs: Any):
                desc = args[0] if (pass_first_desc and args) else kwargs.get("desc")
                if mark_dummy_embeds:
                    cur_pre = gate._active_frame()
                    if cur_pre is not None and cur_pre.runner is runner:
                        nt_arg = args[0] if (args and type(args[0]) is int) else kwargs.get("num_tokens")
                        if type(nt_arg) is int and nt_arg > 0:
                            cur_pre.dp_dummy_num_tokens = nt_arg
                gate.resolve_dp_step_if_needed(desc=desc, pre_embeds=pre_embeds)
                out = orig(*args, **kwargs)
                if mark_dummy_embeds or mark_active_embeds:
                    cur = gate._active_frame()
                    if cur is not None and cur.runner is runner:
                        if mark_dummy_embeds:
                            cur.dp_dummy_embeds_prepared = True
                            cur.dp_dummy_embeds_result = out
                        if mark_active_embeds:
                            cur.dp_active_embeds_result = out
                return out

            return _wrapped

        def _make_post_vote(orig: Any, *, is_dummy: bool = False) -> Any:
            @functools.wraps(orig)
            def _wrapped(*args: Any, **kwargs: Any):
                cur = gate._active_frame()
                if cur is not None and cur.runner is runner and cur.dp_unified_mode:
                    if not cur.dp_in_fallback_prep:
                        cached = gate.consume_dp_fallback_prepared_inputs(None, is_dummy)
                        if cached is not None:
                            return cached
                    cur.dp_dispatch_completed = True
                out = orig(*args, **kwargs)
                gate.resolve_dp_step_if_needed(desc=None)
                return out

            return _wrapped

        model_state = getattr(runner, "model_state", None)
        if model_state is not None:
            self._wrap_target_attr(
                model_state,
                "prepare_inputs_embeds",
                lambda orig: _make_pre_vote(orig, mark_active_embeds=True, pre_embeds=True),
            )
            self._wrap_target_attr(
                model_state,
                "dummy_inputs_embeds",
                lambda orig: _make_pre_vote(orig, mark_dummy_embeds=True, pre_embeds=True),
            )
            self._wrap_target_attr(
                model_state,
                "prepare_inputs",
                lambda orig: _make_post_vote(orig, is_dummy=False),
            )
            self._wrap_target_attr(
                model_state,
                "prepare_dummy_inputs",
                lambda orig: _make_post_vote(orig, is_dummy=True),
            )
        cg_mgr = getattr(runner, "cudagraph_manager", None)
        if (
            wrap_run_fullgraph
            and cg_mgr is not None
            and not getattr(getattr(type(cg_mgr), "run_fullgraph", None), "_megakernel_graph_ctrl_wrapped", False)
        ):
            self._wrap_target_attr(
                cg_mgr,
                "run_fullgraph",
                lambda orig: _make_pre_vote(orig, pass_first_desc=True),
            )

    def resolve_dp_step_if_needed(
        self,
        desc: Any = None,
        local_error: Exception | None = None,
        *,
        pre_embeds: bool = False,
    ) -> None:
        """Execute the single post-dispatch pre-forward EP consensus vote idempotently."""
        frame = self._active_frame()
        if (
            frame is None
            or not frame.dp_unified_mode
            or frame.dp_zero_token_exit
            or frame.dp_vote_attempted
            or self._dp_unified_agreement is None
        ):
            return
        frame.dp_dispatch_completed = True
        frame.dp_vote_attempted = True
        effective_desc = desc if desc is not None else frame.batch_desc
        preflight_ok = True
        need_sync_status = True
        preflight_cache = None
        hook_err: Exception | None = None
        frame.dp_has_full_plan = False
        if self._dp_preflight_hook is not None:
            try:
                preflight_ok, need_sync_status, preflight_cache, async_err = self._dp_preflight_hook(
                    effective_desc, frame
                )
                if async_err is not None:
                    hook_err = async_err
            except Exception as exc:
                preflight_ok = False
                hook_err = exc
        combined_error = local_error or frame.dp_local_error or hook_err
        dummy_full_plan = None
        local_accepted = False
        vote_mode = frame.execution_mode
        vote_rows = frame.rows
        vote_tpr = frame.tokens_per_req
        vote_padded = frame.padded_tokens
        vote_tp_words = frame.tp_fingerprint_words
        try:
            if (
                frame.local_dummy
                and not bool(pre_embeds)
                and combined_error is None
                and bool(preflight_ok)
                and isinstance(preflight_cache, tuple)
                and len(preflight_cache) == 4
                and getattr(preflight_cache[2], "is_dummy", False)
                and getattr(preflight_cache[1], "tokens_per_req", 0) == 1
            ):
                dummy_full_plan = preflight_cache[1]
                dummy_rows = int(dummy_full_plan.padded_rows)
                local_accepted = True
                vote_mode = "full_graph"
                vote_rows = dummy_rows
                vote_tpr = 1
                vote_padded = dummy_rows
                vote_tp_words = _DUMMY_DP_TP_FINGERPRINT_WORDS if self._dp_unified_tp_size > 1 else None
            else:
                local_accepted = (
                    combined_error is None and not frame.local_dummy and frame.dp_local_pure and bool(preflight_ok)
                )
        except Exception as exc:
            combined_error = combined_error or exc
            dummy_full_plan = None
            local_accepted = False
        need_post_vote_prep = bool(frame.dp_has_full_plan) or bool(pre_embeds)
        agree_kwargs: dict[str, Any] = {
            "is_dummy": frame.local_dummy,
            "accepted": local_accepted,
            "execution_mode": vote_mode,
            "rows": vote_rows,
            "tokens_per_req": vote_tpr,
            "padded_tokens": vote_padded,
            "need_sync_status": bool(need_sync_status),
            "tp_fingerprint_words": vote_tp_words,
            "local_error": combined_error,
        }
        if self._dp_unified_accepts_full_plan:
            agree_kwargs["has_full_plan"] = need_post_vote_prep
        try:
            decision = self._dp_unified_agreement(**agree_kwargs)
        except Exception:
            frame.pure = False
            frame.dp_preflight_cache = None
            raise
        if (
            not all(
                hasattr(decision, attr) for attr in ("accepted", "rows", "any_dummy", "any_active", "need_sync_status")
            )
            or type(decision.accepted) is not bool
        ):
            frame.pure = False
            frame.dp_preflight_cache = None
            raise RuntimeError("DP unified step agreement did not return DpUnifiedStepDecision")
        frame.dp_vote_completed = True
        frame.dp_sync_status_required = bool(decision.need_sync_status)
        accepted_step = bool(decision.accepted and local_accepted)
        if accepted_step:
            frame.pure = True
            if dummy_full_plan is not None:
                dummy_rows = int(dummy_full_plan.padded_rows)
                frame.execution_mode = "full_graph"
                frame.rows = dummy_rows
                frame.actual_rows = 0
                frame.tokens_per_req = 1
                frame.padded_tokens = dummy_rows
                frame.reason = "dp_dummy_full_graph_replay"
            frame.dp_preflight_cache = preflight_cache
        else:
            frame.pure = False
            frame.execution_mode = "unsupported"
            frame.rows = 0
            frame.actual_rows = 0
            frame.tokens_per_req = 0
            frame.padded_tokens = 0
            frame.dp_preflight_cache = None
            if decision.any_dummy:
                frame.reason = "dp_rank_dummy_run"
            elif frame.reason in ("unprepared", "") or frame.reason.startswith(("pure_decode:", "uniform_mtp_verify:")):
                frame.reason = "group_decode_contract_not_met"
        run_post_vote_prep = bool(getattr(decision, "any_full_plan", False)) and (
            (not accepted_step) or frame.execution_mode != "full_graph"
        )
        if run_post_vote_prep:
            # CR-11: When a step has post-vote model_state input preparation (rejected
            # FULL eager fallback, OR accepted/rejected non-FULL voting pre-embeddings),
            # prepare non-collective inputs before entering embeddings/forward and
            # coordinate any unilateral failure across all EP ranks.
            fb_err: Exception | None = None
            fb_cached: Any = None
            if self._dp_fallback_prep_hook is not None:
                try:
                    try:
                        fb_cached, fb_err = self._dp_fallback_prep_hook(
                            effective_desc, frame, include_non_full=pre_embeds
                        )
                    except TypeError:
                        fb_cached, fb_err = self._dp_fallback_prep_hook(effective_desc, frame)
                except Exception as exc:
                    fb_err = exc
            elif pre_embeds:
                fb_cached, fb_err = self._default_dp_post_vote_prep(
                    frame.runner, effective_desc, frame, include_non_full=True
                )
            if self._dp_fallback_error_sync is not None:
                self._dp_fallback_error_sync(fb_err)
            elif fb_err is not None:
                raise fb_err
            frame.dp_fallback_prepared_inputs = fb_cached

    def attach_mixed_dummy_hooks(self, runner: Any) -> None:
        """Attach idempotent post-DP-sync pre-forward hooks on a runner's dummy paths.

        Covers dummy DP ranks when ``skip_attn_for_dummy_run=True`` (skipping
        ``prepare_dummy_attn``) or in trace-only FULL graph mode (without
        ``MegaKernelGraphController``), always AFTER native ``dispatch_cg_and_sync_dp``
        and BEFORE ``VocabParallelEmbedding`` / model forward / graph replay.
        """
        gate = self
        targets: list[tuple[Any, str]] = []
        model_state = getattr(runner, "model_state", None)
        if model_state is not None and callable(getattr(model_state, "prepare_dummy_inputs", None)):
            targets.append((model_state, "prepare_dummy_inputs"))
        cg_mgr = getattr(runner, "cudagraph_manager", None)
        if cg_mgr is not None and callable(getattr(cg_mgr, "run_fullgraph", None)):
            targets.append((cg_mgr, "run_fullgraph"))
        for target, attr in targets:
            if any(t is target and a == attr for t, a, _, _, _ in self._instance_hooks):
                continue
            had_own = hasattr(target, "__dict__") and attr in target.__dict__
            orig_own = target.__dict__.get(attr) if had_own else None
            orig_callable = getattr(target, attr)

            @functools.wraps(orig_callable)
            def _wrapped(*args: Any, _orig: Any = orig_callable, **kwargs: Any):
                gate.sync_mixed_step_if_needed(None)
                return _orig(*args, **kwargs)

            setattr(target, attr, _wrapped)
            self._instance_hooks.append((target, attr, had_own, orig_own, _wrapped))

    def sync_mixed_step_if_needed(self, local_error: Exception | None = None) -> None:
        frame = self._active_frame()
        if (
            frame is None
            or not frame.needs_mixed_prepare_sync
            or frame.mixed_prepare_synced
            or self._dp_mixed_prepare_sync is None
        ):
            return
        frame.post_dp_sync_entered = True
        frame.mixed_prepare_synced = True
        self._dp_mixed_prepare_sync(local_error)

    def set_steady_state_predicate(self, predicate: Callable[[Any], bool] | None) -> None:
        if predicate is not None and not callable(predicate):
            raise TypeError("steady_state_predicate must be callable or None")
        self._steady_state_predicate = predicate

    def set_skip_non_decode_predicate(self, predicate: Callable[[Any], bool] | None) -> None:
        if predicate is not None and not callable(predicate):
            raise TypeError("skip_non_decode_predicate must be callable or None")
        self._skip_non_decode_predicate = predicate

    def set_dp1_plan_guard(self, guard: Callable[[Any], None] | None) -> None:
        if guard is not None and not callable(guard):
            raise TypeError("dp1_plan_guard must be callable or None")
        self._dp1_plan_guard = guard

    def set_max_rows_per_source(self, max_rows: int | None) -> None:
        if max_rows is not None and (type(max_rows) is not int or max_rows < 1):
            raise ValueError("max_rows_per_source must be a positive integer or None")
        self._max_rows_per_source = max_rows

    def set_step_agreement(self, agreement: Callable[..., bool]) -> None:
        if self._step_agreement is not None or self._dp_unified_agreement is not None or not callable(agreement):
            raise RuntimeError("a single group-wide step agreement is required")
        params = [
            p
            for p in inspect.signature(agreement).parameters.values()
            if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        ]
        self._step_agreement = agreement
        self._step_agreement_arity = len(params)
        self._step_agreement_third_is_error = len(params) == 3 and "error" in params[2].name.lower()

    def _active_frame(self) -> _Frame | None:
        frame = _frame.get()
        if not isinstance(frame, _Frame) or frame.owner is not self or frame.thread_id != threading.get_ident():
            return None
        return frame

    def _current(self) -> _Frame | None:
        frame = self._active_frame()
        if frame is None or not frame.pure:
            return None
        if frame.dp_unified_mode and not frame.dp_vote_completed:
            return None
        # Capture status was checked before the group step agreement; do not
        # let an independent per-rank recheck change an agreed decision.
        return frame

    def _ensure_lazy_digests(self, frame: _Frame) -> None:
        if (not frame.logical_step_id or not frame.ep_step_id) and frame.req_snapshot is not None:
            digest, ep_digest = _compute_sha256_digests_from_snapshot(frame.req_snapshot)
            frame.logical_step_id = digest
            frame.ep_step_id = ep_digest

    def is_pure_decode(self, layer: Any = None) -> bool:
        del layer
        return self._current() is not None

    def execution_mode(self) -> str:
        frame = self._current()
        return frame.execution_mode if frame is not None else "unsupported"

    def current_step_digest(self) -> str:
        frame = self._current()
        if frame is None:
            raise EvidenceUnavailable("step digest requested outside a verified Decode execution")
        self._ensure_lazy_digests(frame)
        if not frame.logical_step_id:
            raise EvidenceUnavailable("step digest requested outside a verified Decode execution")
        return frame.logical_step_id

    def current_step_ep_digest(self) -> str:
        frame = self._current()
        if frame is None:
            raise EvidenceUnavailable("EP step digest requested outside a verified Decode execution")
        self._ensure_lazy_digests(frame)
        if not frame.ep_step_id:
            raise EvidenceUnavailable("EP step digest requested outside a verified Decode execution")
        return frame.ep_step_id

    def current_step_rows(self) -> int:
        frame = self._current()
        if frame is None or frame.rows <= 0:
            raise EvidenceUnavailable("step rows requested outside a verified Decode execution")
        return frame.rows

    def current_step_actual_rows(self) -> int:
        frame = self._current()
        if frame is None or frame.actual_rows <= 0:
            raise EvidenceUnavailable("step actual rows requested outside a verified Decode execution")
        return frame.actual_rows

    def current_step_tokens_per_req(self) -> int:
        frame = self._current()
        if frame is None or frame.tokens_per_req <= 0:
            raise EvidenceUnavailable("step tokens_per_req requested outside a verified Decode execution")
        return frame.tokens_per_req

    def current_step_padded_tokens(self) -> int:
        frame = self._current()
        if frame is None or frame.padded_tokens <= 0:
            raise EvidenceUnavailable("step padded_tokens requested outside a verified Decode execution")
        return frame.padded_tokens

    def current_step_batch(self) -> Any:
        frame = self._active_frame()
        return None if frame is None else frame.input_batch

    def current_step_batch_desc(self) -> Any:
        frame = self._active_frame()
        return None if frame is None else frame.batch_desc

    def is_step_permitted(self) -> bool:
        frame = self._active_frame()
        return False if frame is None else bool(frame.permitted_execute)

    def current_step_reason(self) -> str:
        frame = self._active_frame()
        return "outside_execute" if frame is None else frame.reason

    def force_step_fallback(self, reason: str = "forced_fallback") -> None:
        frame = self._active_frame()
        if frame is None:
            return
        frame.pure = False
        frame.execution_mode = "unsupported"
        frame.reason = reason
        frame.step_preflight_verdict = "fallback"

    def current_step_cache(self) -> dict[Any, Any] | None:
        frame = self._current()
        return None if frame is None else frame.step_metadata_cache

    def get_step_preflight(self) -> str | None:
        frame = self._current()
        return None if frame is None else frame.step_preflight_verdict

    def set_step_preflight(self, verdict: str) -> None:
        frame = self._current()
        if frame is None:
            raise EvidenceUnavailable("cannot record preflight verdict outside an active Decode step")
        frame.step_preflight_verdict = verdict

    def register_step_cleanup(self, hook: Callable[[bool], None]) -> None:
        frame = self._active_frame()
        if frame is None:
            raise EvidenceUnavailable("cannot register step cleanup outside execute_model")
        if hook not in frame.step_abort_hooks:
            frame.step_abort_hooks.append(hook)

    def step_id(self, runner: Any, scheduler_output: Any, batch: Any) -> str:
        del batch
        frame = self._current()
        if frame is None or frame.runner is not runner or frame.scheduler_output is not scheduler_output:
            raise EvidenceUnavailable("step key requested outside the matching model execution")
        self._ensure_lazy_digests(frame)
        if not frame.logical_step_id:
            raise EvidenceUnavailable("step key is missing")
        return frame.logical_step_id

    def install(self) -> None:
        if self._installed:
            raise RuntimeError("already installed")
        cls = self.runner_class
        execute = getattr(cls, "execute_model", None)
        prepare = getattr(cls, "prepare_inputs", None)
        if not callable(execute) or not callable(prepare):
            raise RuntimeError("runner lacks the V2 execution interface")
        execute_sig, prepare_sig = inspect.signature(execute), inspect.signature(prepare)
        if not {"scheduler_output", "dummy_run", "is_profile"}.issubset(execute_sig.parameters):
            raise RuntimeError("unsupported execute_model interface")
        if not {"scheduler_output", "batch_req_state", "batch_desc"}.issubset(prepare_sig.parameters):
            raise RuntimeError("unsupported prepare_inputs interface")
        gate = self

        @functools.wraps(execute)
        def execute_model(runner: Any, *args: Any, **kwargs: Any):
            bound = execute_sig.bind(runner, *args, **kwargs)
            bound.apply_defaults()
            if _frame.get() is not None or not gate._execute_lock.acquire(blocking=False):
                raise RuntimeError("concurrent or nested V2 execution is unsupported; abort the job")
            token = None
            frame = None
            failed = True
            exec_error: Exception | None = None
            try:
                is_profile = bound.arguments["is_profile"] is not False
                local_dummy = bound.arguments["dummy_run"] is not False
                local_has_tokens = _has_scheduled_tokens(bound.arguments["scheduler_output"])
                will_run_forward = local_dummy or local_has_tokens
                permitted_execute = (not local_dummy) and (not is_profile) and local_has_tokens
                pre_reason = (
                    "no_scheduled_tokens"
                    if (not is_profile and not local_dummy and not local_has_tokens)
                    else "unprepared"
                )
                needs_mixed_sync = False
                dp_unified_mode = not is_profile and will_run_forward and gate._dp_unified_agreement is not None
                if dp_unified_mode:
                    gate._refresh_dp_dispatch_hooks(runner)
                if not is_profile and will_run_forward and not dp_unified_mode and gate._dp_execute_gate is not None:
                    gate_res = gate._dp_execute_gate(local_dummy)
                    if (
                        isinstance(gate_res, tuple)
                        and len(gate_res) == 2
                        and type(gate_res[0]) is bool
                        and type(gate_res[1]) is bool
                    ):
                        any_dummy, any_active = gate_res
                        all_active = (not any_dummy) and any_active
                        needs_mixed_sync = any_dummy and any_active
                    elif type(gate_res) is bool:
                        all_active = gate_res
                        needs_mixed_sync = not all_active
                    else:
                        raise RuntimeError("DP execute gate did not return a boolean or (any_dummy, any_active) pair")
                    if not all_active:
                        permitted_execute = False
                        pre_reason = "dp_rank_dummy_run"
                frame = _Frame(
                    gate,
                    runner,
                    bound.arguments["scheduler_output"],
                    threading.get_ident(),
                    permitted_execute,
                    local_dummy=local_dummy,
                    needs_mixed_prepare_sync=needs_mixed_sync,
                    dp_unified_mode=dp_unified_mode,
                    reason=pre_reason,
                )
                token = _frame.set(frame)
                result = execute(runner, *args, **kwargs)
                failed = False
                return result
            except Exception as exc:
                exec_error = exc
                raise
            finally:
                mixed_sync_error: Exception | None = None
                if (
                    frame is not None
                    and frame.dp_unified_mode
                    and not frame.dp_zero_token_exit
                    and not frame.dp_vote_attempted
                    and (exec_error is None or frame.dp_dispatch_completed)
                ):
                    try:
                        gate.resolve_dp_step_if_needed(local_error=exec_error)
                    except Exception as exc:
                        mixed_sync_error = exc
                elif (
                    frame is not None
                    and frame.needs_mixed_prepare_sync
                    and not frame.mixed_prepare_synced
                    and gate._dp_mixed_prepare_sync is not None
                    and (exec_error is None or frame.post_dp_sync_entered)
                ):
                    frame.mixed_prepare_synced = True
                    try:
                        gate._dp_mixed_prepare_sync(exec_error)
                    except Exception as exc:
                        mixed_sync_error = exc
                cleanup_error = None
                if frame is not None:
                    for hook in reversed(frame.step_abort_hooks):
                        try:
                            hook(failed)
                        except Exception as exc:
                            if cleanup_error is None:
                                cleanup_error = exc
                    frame.step_abort_hooks.clear()
                    frame.step_preflight_verdict = None
                    frame.step_metadata_cache.clear()
                    frame.input_batch = None
                    frame.batch_desc = None
                    frame.dp_preflight_cache = None
                    frame.dp_fallback_prepared_inputs = None
                    frame.dp_in_fallback_prep = False
                    frame.dp_dummy_input_batch = None
                    frame.dp_dummy_num_tokens = None
                    frame.dp_dummy_embeds_prepared = False
                    frame.dp_dummy_embeds_result = None
                    frame.dp_active_embeds_result = None
                    frame.req_snapshot = None
                if token is not None:
                    _frame.reset(token)
                gate._execute_lock.release()
                if mixed_sync_error is not None:
                    raise mixed_sync_error
                if cleanup_error is not None and not failed:
                    raise cleanup_error

        @functools.wraps(prepare)
        def prepare_inputs(runner: Any, *args: Any, **kwargs: Any):
            frame = _frame.get()
            if (
                not isinstance(frame, _Frame)
                or frame.owner is not gate
                or frame.runner is not runner
                or frame.thread_id != threading.get_ident()
            ):
                return prepare(runner, *args, **kwargs)
            frame.prepare_calls += 1
            frame.pure = False
            frame.dp_local_pure = False
            frame.execution_mode = "unsupported"
            frame.rows = 0
            frame.actual_rows = 0
            frame.tokens_per_req = 0
            frame.padded_tokens = 0
            frame.batch_desc = None
            frame.input_batch = None
            frame.tp_fingerprint_words = None
            frame.req_snapshot = None
            if frame.dp_unified_mode:
                frame.dp_dispatch_completed = True
            if not frame.permitted_execute:
                if frame.reason == "unprepared":
                    frame.reason = "dummy or profile"
                if not frame.local_dummy and not frame.dp_unified_mode:
                    # Preserve real batch_desc / input_batch on active DP ranks when
                    # another DP rank is dummy so FULL graph eager fallback still runs
                    # real model_state.prepare_inputs and retains is_padding masks.
                    # Also synchronize mixed-step prepare completion/failure BEFORE
                    # returning from prepare_inputs (ahead of VocabParallelEmbedding
                    # and all native model collectives across eager/graph/trace-only).
                    frame.post_dp_sync_entered = True
                    prep_err: Exception | None = None
                    batch_real = None
                    try:
                        bound_real = prepare_sig.bind(runner, *args, **kwargs)
                        bound_real.apply_defaults()
                        frame.batch_desc = bound_real.arguments["batch_desc"]
                        batch_real = prepare(runner, *args, **kwargs)
                        frame.input_batch = batch_real
                    except Exception as exc:
                        prep_err = exc
                    if frame.needs_mixed_prepare_sync:
                        gate.sync_mixed_step_if_needed(prep_err)
                    if prep_err is not None:
                        raise prep_err
                    return batch_real
                return prepare(runner, *args, **kwargs)
            local_error: Exception | None = None
            batch = None
            bound = None
            try:
                bound = prepare_sig.bind(runner, *args, **kwargs)
                bound.apply_defaults()
                frame.batch_desc = bound.arguments["batch_desc"]
                batch = prepare(runner, *args, **kwargs)
                frame.input_batch = batch
                if frame.prepare_calls != 1:
                    raise RuntimeError("multiple prepare calls in one execution are unsupported")
            except Exception as exc:
                local_error = exc
                frame.reason = "step_preparation_failed"
            skip_agreement_candidate = False
            skip_non_decode_candidate = False
            if not frame.dp_unified_mode and frame.batch_desc is not None:
                try:
                    if gate._steady_state_predicate is not None:
                        skip_agreement_candidate = bool(gate._steady_state_predicate(frame.batch_desc))
                    if gate._skip_non_decode_predicate is not None:
                        skip_non_decode_candidate = bool(gate._skip_non_decode_predicate(frame.batch_desc))
                except Exception as exc:
                    if local_error is None:
                        local_error = exc
                        frame.reason = "step_preparation_failed"
            if local_error is None:
                try:
                    assert bound is not None
                    if bound.arguments["scheduler_output"] is not frame.scheduler_output:
                        frame.reason = "scheduler object changed"
                    else:
                        req_state = bound.arguments["batch_req_state"]
                        classified = _classify_step(
                            runner,
                            frame.scheduler_output,
                            req_state,
                            bound.arguments["batch_desc"],
                            batch,
                            max_rows_per_source=gate._max_rows_per_source,
                            compute_digest=(not frame.dp_unified_mode) and (not skip_agreement_candidate),
                            compute_tp_fingerprint=frame.dp_unified_mode and gate._dp_unified_tp_size > 1,
                        )
                        frame.logical_step_id = classified.logical_step_id
                        frame.ep_step_id = classified.ep_step_id
                        frame.tp_fingerprint_words = classified.tp_fingerprint_words
                        frame.req_snapshot = classified.req_snapshot
                        frame.execution_mode = classified.execution_mode
                        frame.rows = classified.physical_rows
                        frame.actual_rows = classified.actual_rows
                        frame.tokens_per_req = classified.tokens_per_req
                        frame.padded_tokens = classified.padded_tokens
                        local_pure = gate.capture_guard() is True
                        if not local_pure:
                            frame.execution_mode = "unsupported"
                            frame.reason = "capture_guard_failed"
                        elif classified.tokens_per_req > 1:
                            frame.reason = f"uniform_mtp_verify:{classified.execution_mode}"
                        else:
                            frame.reason = f"pure_decode:{classified.execution_mode}"
                        if frame.dp_unified_mode:
                            frame.dp_local_pure = local_pure
                        else:
                            frame.pure = local_pure
                except EvidenceUnavailable as exc:
                    frame.reason = str(exc)
                except Exception as exc:
                    local_error = exc
                    frame.reason = "step_preparation_failed"
            if frame.dp_unified_mode:
                if local_error is not None:
                    frame.dp_local_error = local_error
                    raise local_error
                return batch
            skip_step_agreement = local_error is None and (
                (
                    skip_agreement_candidate
                    and frame.pure
                    and frame.execution_mode == "full_graph"
                    and (gate._max_rows_per_source is None or 1 <= frame.rows <= gate._max_rows_per_source)
                )
                or (skip_non_decode_candidate and not frame.pure)
            )
            if (skip_agreement_candidate or skip_non_decode_candidate) and local_error is not None:
                raise local_error
            if gate._step_agreement is not None and not skip_step_agreement:
                if local_error is None and gate._dp1_plan_guard is not None and frame.batch_desc is not None:
                    try:
                        gate._dp1_plan_guard(frame.batch_desc)
                    except Exception as exc:
                        local_error = exc
                        frame.reason = "step_preparation_failed"
                # All ranks must execute the same ordinary model step here.
                # Dummy/profile runs never enter this collective. A transport
                # failure must be handled by the distributed job watchdog.
                if gate._step_agreement_arity >= 5:
                    accepted = gate._step_agreement(
                        frame.pure, frame.logical_step_id, frame.ep_step_id, frame.rows, local_error
                    )
                elif gate._step_agreement_arity == 4:
                    accepted = gate._step_agreement(frame.pure, frame.logical_step_id, frame.rows, local_error)
                elif gate._step_agreement_arity == 3:
                    third = local_error if gate._step_agreement_third_is_error else frame.rows
                    accepted = gate._step_agreement(frame.pure, frame.logical_step_id, third)
                else:
                    accepted = gate._step_agreement(frame.pure, frame.logical_step_id)
                if type(accepted) is not bool:
                    raise RuntimeError("step agreement did not return a boolean")
                frame.pure = frame.pure and accepted
                if not accepted:
                    frame.reason = "group_decode_contract_not_met"
                    frame.execution_mode = "unsupported"
                    frame.rows = 0
                    frame.actual_rows = 0
                    frame.tokens_per_req = 0
                    frame.padded_tokens = 0
            if local_error is not None:
                raise local_error
            return batch

        self._originals = {"execute_model": execute, "prepare_inputs": prepare}
        self._wrappers = {"execute_model": execute_model, "prepare_inputs": prepare_inputs}
        orig_dummy_attn = getattr(cls, "prepare_dummy_attn", None)
        if callable(orig_dummy_attn):

            @functools.wraps(orig_dummy_attn)
            def prepare_dummy_attn(runner: Any, *args: Any, **kwargs: Any):
                # Dummy ranks reach prepare_dummy_attn AFTER native
                # dispatch_cg_and_sync_dp and BEFORE VocabParallelEmbedding /
                # model forward / graph replay.
                frame = gate._active_frame()
                if frame is not None and frame.runner is runner and frame.dp_unified_mode:
                    frame.dp_dispatch_completed = True
                    if args:
                        frame.dp_dummy_input_batch = args[0]
                    elif "input_batch" in kwargs:
                        frame.dp_dummy_input_batch = kwargs["input_batch"]
                else:
                    gate.sync_mixed_step_if_needed(None)
                return orig_dummy_attn(runner, *args, **kwargs)

            self._originals["prepare_dummy_attn"] = orig_dummy_attn
            self._wrappers["prepare_dummy_attn"] = prepare_dummy_attn
        for name, wrapper in self._wrappers.items():
            setattr(cls, name, wrapper)
        self._installed = True

    def uninstall(self) -> None:
        if not self._installed:
            raise RuntimeError("not installed")
        if self._execute_lock.locked():
            raise RuntimeError("cannot uninstall the Decode phase hook during a model step")
        for target, attr, had_own, orig_own, wrapped in reversed(self._instance_hooks):
            if getattr(target, attr, None) is wrapped:
                if had_own:
                    setattr(target, attr, orig_own)
                else:
                    delattr(target, attr)
        self._instance_hooks.clear()
        self._wrapped_attr_map.clear()
        self._inherited_cls_descs.clear()
        self._dp_dispatch_targets.clear()
        for name, wrapper in self._wrappers.items():
            if getattr(self.runner_class, name) is not wrapper:
                raise RuntimeError("runner hook changed externally; refusing to overwrite it")
        for name, original in self._originals.items():
            setattr(self.runner_class, name, original)
        self._installed = False
