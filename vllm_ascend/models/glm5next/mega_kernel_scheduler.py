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
import threading
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np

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
    prepare_calls: int = 0
    pure: bool = False
    reason: str = "unprepared"
    execution_mode: str = "unsupported"
    logical_step_id: str | None = None
    ep_step_id: str | None = None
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
    if compute_digest:
        payload = {
            "mode": execution_mode,
            "physical_rows": physical_rows,
            "actual_rows": n,
            "tokens_per_req": tokens_per_req,
            "padded_tokens": padded_tokens,
            "reqs": [[rid, int(computed[i]), int(counts[i])] for i, rid in enumerate(ids)],
        }
        digest = hashlib.sha256(
            json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        ).hexdigest()
        ep_payload = {
            "mode": execution_mode,
            "physical_rows": physical_rows,
            "tokens_per_req": tokens_per_req,
            "padded_tokens": padded_tokens,
        }
        ep_digest = hashlib.sha256(
            json.dumps(ep_payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        ).hexdigest()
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
        self._installed = False
        self._step_agreement = None
        self._step_agreement_arity = 0
        self._step_agreement_third_is_error = False
        self._dp_execute_gate: Callable[[bool], bool | tuple[bool, bool]] | None = None
        self._dp_mixed_prepare_sync: Callable[[Exception | None], None] | None = None
        self._steady_state_predicate: Callable[[Any], bool] | None = None
        self._skip_non_decode_predicate: Callable[[Any], bool] | None = None
        self._max_rows_per_source: int | None = None
        self._execute_lock = threading.Lock()

    def set_dp_execute_gate(self, gate_fn: Callable[[bool], bool | tuple[bool, bool]] | None) -> None:
        if gate_fn is not None and not callable(gate_fn):
            raise TypeError("dp_execute_gate must be callable or None")
        self._dp_execute_gate = gate_fn

    def set_dp_mixed_prepare_sync(self, sync_fn: Callable[[Exception | None], None] | None) -> None:
        if sync_fn is not None and not callable(sync_fn):
            raise TypeError("dp_mixed_prepare_sync must be callable or None")
        self._dp_mixed_prepare_sync = sync_fn

    def is_local_dummy(self) -> bool:
        frame = self._active_frame()
        return True if frame is None else bool(frame.local_dummy)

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

    def set_max_rows_per_source(self, max_rows: int | None) -> None:
        if max_rows is not None and (type(max_rows) is not int or max_rows < 1):
            raise ValueError("max_rows_per_source must be a positive integer or None")
        self._max_rows_per_source = max_rows

    def set_step_agreement(self, agreement: Callable[..., bool]) -> None:
        if self._step_agreement is not None or not callable(agreement):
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
        # Capture status was checked before the group step agreement; do not
        # let an independent per-rank recheck change an agreed decision.
        return frame

    def is_pure_decode(self, layer: Any = None) -> bool:
        del layer
        return self._current() is not None

    def execution_mode(self) -> str:
        frame = self._current()
        return frame.execution_mode if frame is not None else "unsupported"

    def current_step_digest(self) -> str:
        frame = self._current()
        if frame is None or frame.logical_step_id is None:
            raise EvidenceUnavailable("step digest requested outside a verified Decode execution")
        return frame.logical_step_id

    def current_step_ep_digest(self) -> str:
        frame = self._current()
        if frame is None or frame.ep_step_id is None:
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
        if frame.logical_step_id is None:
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
                if not is_profile and will_run_forward and gate._dp_execute_gate is not None:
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
            frame.execution_mode = "unsupported"
            frame.rows = 0
            frame.actual_rows = 0
            frame.tokens_per_req = 0
            frame.padded_tokens = 0
            frame.batch_desc = None
            frame.input_batch = None
            if not frame.permitted_execute:
                if frame.reason == "unprepared":
                    frame.reason = "dummy or profile"
                if not frame.local_dummy:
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
            if frame.batch_desc is not None:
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
                            compute_digest=not skip_agreement_candidate,
                        )
                        frame.logical_step_id = classified.logical_step_id
                        frame.ep_step_id = classified.ep_step_id
                        frame.execution_mode = classified.execution_mode
                        frame.rows = classified.physical_rows
                        frame.actual_rows = classified.actual_rows
                        frame.tokens_per_req = classified.tokens_per_req
                        frame.padded_tokens = classified.padded_tokens
                        frame.pure = gate.capture_guard() is True
                        if not frame.pure:
                            frame.execution_mode = "unsupported"
                            frame.reason = "capture_guard_failed"
                        elif classified.tokens_per_req > 1:
                            frame.reason = f"uniform_mtp_verify:{classified.execution_mode}"
                        else:
                            frame.reason = f"pure_decode:{classified.execution_mode}"
                except EvidenceUnavailable as exc:
                    frame.reason = str(exc)
                except Exception as exc:
                    local_error = exc
                    frame.reason = "step_preparation_failed"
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
        for name, wrapper in self._wrappers.items():
            if getattr(self.runner_class, name) is not wrapper:
                raise RuntimeError("runner hook changed externally; refusing to overwrite it")
        for name, original in self._originals.items():
            setattr(self.runner_class, name, original)
        self._installed = False
