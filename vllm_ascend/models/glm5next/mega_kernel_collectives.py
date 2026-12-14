# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Small fixed-size coordination primitives and cold HCCL helpers for MegaKernel."""

from __future__ import annotations

import ctypes as C
import hashlib
import struct
from collections import namedtuple
from collections.abc import Sequence
from typing import Any

import numpy as np
import torch
import torch.distributed as dist

_DIGEST_WORDS = 16
_SLOT_UNSET = -(2**31)
_DP_UNIFIED_HEADER_WORDS = 13
_DP_TP_DIGEST_WORDS = 8
_EXEC_MODE_TO_CODE = {
    "eager": 1,
    "piecewise_graph": 2,
    "full_graph": 3,
}
_INT64_MIN = -(2**63)
_INT64_MAX = 2**63 - 1
_INT32_MAX = 2**31 - 1

DpUnifiedStepDecision = namedtuple(
    "DpUnifiedStepDecision",
    ("accepted", "rows", "any_dummy", "any_active", "need_sync_status", "any_full_plan"),
    defaults=(False,),
)


def dp_unified_step_scratch_numel(dp_size: int, tp_size: int) -> int:
    """Return required int32 element count for ``agree_dp_step_unified`` scratch."""
    if type(dp_size) is not int or dp_size < 1 or type(tp_size) is not int or tp_size < 1:
        raise ValueError("dp_size and tp_size must be positive integers")
    if tp_size == 1:
        return _DP_UNIFIED_HEADER_WORDS
    return _DP_UNIFIED_HEADER_WORDS + 2 * _DP_TP_DIGEST_WORDS * dp_size


def _canonical_int64_le_bytes(arr: Any, expected_len: int, name: str) -> bytes:
    """Validate a 1-D integer NumPy array fits signed int64 and return canonical ``<i8`` bytes."""
    if not isinstance(arr, np.ndarray) or arr.ndim != 1 or arr.size != expected_len or arr.dtype.kind not in "iu":
        raise ValueError(f"{name} must be a 1-D integer NumPy array of length {expected_len}")
    if arr.dtype.kind == "u" and expected_len > 0:
        max_val = int(arr.max())
        if max_val > _INT64_MAX:
            raise ValueError(f"{name} contains unsigned integer exceeding signed int64 range")
    return np.ascontiguousarray(arr, dtype="<i8").tobytes()


def compute_tp_batch_fingerprint_words(
    actual_rows: int,
    req_ids: Sequence[str],
    computed: np.ndarray,
    counts: np.ndarray,
) -> tuple[int, ...]:
    """Compute a canonical 128-bit BLAKE2b TP-group batch fingerprint as 8 uint16 ints.

    Probabilistic identity agreement (2^-128 collision resistance) avoiding per-step
    JSON serialization and SHA-256 while preserving canonical length-prefixed UTF-8
    encoding and fixed-width little-endian int64 counters.
    """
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
    h.update(_canonical_int64_le_bytes(computed, actual_rows, "computed"))
    h.update(_canonical_int64_le_bytes(counts, actual_rows, "counts"))
    return struct.unpack("<8H", h.digest())


class MegaKernelCollectiveError(RuntimeError):
    """All participants must terminate the job after a failed MC2 phase."""


def enable_diagnostic_route_capture(session):
    """Prepare a local snapshot before the benchmark's all-rank preflight."""
    if session is None:
        raise ValueError("MC2 session does not support diagnostic route capture")
    if not hasattr(session, "capture_routes"):
        # Older 1e591b193d-era runtimes always capture routes when both attributes exist.
        if all(hasattr(session, name) for name in ("last_route_ids", "last_route_weights")):
            return None
        raise ValueError("MC2 session does not support diagnostic route capture")
    previous = session.capture_routes
    session.capture_routes = True
    return previous


def _usable_scratch(scratch):
    """Return True if scratch exists and can be mutated under the active inference mode."""
    return scratch is not None and not (scratch.is_inference() and not torch.is_inference_mode_enabled())


def agree_or_abort(local_error, device, group, phase, *, scratch=None):
    """Complete a rank-consistent phase decision before downstream HCCL work."""
    flag = scratch if _usable_scratch(scratch) else torch.empty(1, dtype=torch.int32, device=device)
    flag[0] = int(local_error is not None)
    dist.all_reduce(flag, op=dist.ReduceOp.MAX, group=group)
    if bool(flag.item()):
        raise MegaKernelCollectiveError(
            f"{phase} failed on at least one rank; abort job and restore state"
        ) from local_error


def agree_preflight(error, pure_decode, device, group, *, scratch=None, unsupported_exc=None):
    """Agree on accept (True), group fallback (False), or abort in one reduction."""
    is_unsupported = unsupported_exc is not None and isinstance(error, unsupported_exc)
    status = 2 if (error is not None and not is_unsupported) else int(error is not None or not pure_decode)
    decision = scratch if _usable_scratch(scratch) else torch.empty(1, dtype=torch.int32, device=device)
    decision[0] = status
    dist.all_reduce(decision, op=dist.ReduceOp.MAX, group=group)
    result = int(decision.item())
    if result == 2:
        cause = error if not is_unsupported else None
        raise MegaKernelCollectiveError("model adapter preflight failed on at least one rank; abort job") from cause
    return result == 0


def _to_int_list(tensor):
    return tensor.tolist() if tensor.device.type == "cpu" else tensor.cpu().tolist()


def agree_decode_step(accepted, digest, device, group, *, scratch=None, local_error=None):
    """Agree eligibility and the complete ordered-step digest with one reduction.

    Hash words are 16-bit values stored in int32, so both signs are safe for
    MAX. Every rank must call, even when locally ineligible or its digest is
    malformed. The one host read is necessary to make a common fallback
    decision before any layer can submit its HCCL work.
    """
    valid = (
        accepted is True
        and isinstance(digest, str)
        and len(digest) == 64
        and all(character in "0123456789abcdef" for character in digest)
    )
    words = (
        [int(digest[i : i + 4], 16) for i in range(0, 64, 4)]
        if (local_error is None and valid)
        else [0] * _DIGEST_WORDS
    )
    # An unexpected local preparation failure must abort the whole group
    # instead of turning into an ordinary fallback on peers.
    status = 2 if local_error is not None else int(not valid)
    payload = [status, *words, *(-word for word in words)]
    if _usable_scratch(scratch):
        values = scratch
        values.copy_(torch.tensor(payload, dtype=torch.int32))
    else:
        values = torch.tensor(payload, dtype=torch.int32, device=device)
    dist.all_reduce(values, op=dist.ReduceOp.MAX, group=group)
    reduced = _to_int_list(values)
    if reduced[0] >= 2:
        raise MegaKernelCollectiveError(
            "model step preparation failed on at least one rank; abort job"
        ) from local_error
    return reduced[0] == 0 and all(reduced[1 + i] == -reduced[1 + _DIGEST_WORDS + i] for i in range(_DIGEST_WORDS))


def agree_decode_step_contract(
    accepted,
    rows,
    digest,
    max_rows_per_source,
    max_total_rows,
    world,
    device,
    group,
    *,
    scratch=None,
    local_error=None,
):
    """Agree step eligibility, ordered SHA-256 digest, and equal row count in one int32 all_reduce."""
    valid_digest = (
        isinstance(digest, str) and len(digest) == 64 and all(character in "0123456789abcdef" for character in digest)
    )
    valid_rows = (
        not isinstance(rows, bool)
        and isinstance(rows, int)
        and 1 <= rows <= max_rows_per_source
        and rows * world <= max_total_rows
        and rows < 2**31
    )
    if local_error is not None:
        status = 2
        row_val = 0
        words = [0] * _DIGEST_WORDS
    elif accepted is True and valid_digest and valid_rows:
        status = 0
        row_val = rows
        words = [int(digest[i : i + 4], 16) for i in range(0, 64, 4)]
    else:
        status = 1
        row_val = 0
        words = [0] * _DIGEST_WORDS
    payload = [status, row_val, -row_val, *words, *(-word for word in words)]
    if _usable_scratch(scratch):
        values = scratch
        values.copy_(torch.tensor(payload, dtype=torch.int32))
    else:
        values = torch.tensor(payload, dtype=torch.int32, device=device)
    dist.all_reduce(values, op=dist.ReduceOp.MAX, group=group)
    reduced = _to_int_list(values)
    if reduced[0] >= 2:
        raise MegaKernelCollectiveError(
            "step contract coordination failed on at least one rank; abort job"
        ) from local_error
    if reduced[0] != 0:
        return False, 0
    max_rows, neg_min_rows = reduced[1], reduced[2]
    digest_ok = all(reduced[3 + i] == -reduced[3 + _DIGEST_WORDS + i] for i in range(_DIGEST_WORDS))
    rows_ok = max_rows == -neg_min_rows and 1 <= max_rows <= max_rows_per_source and max_rows * world <= max_total_rows
    if not (digest_ok and rows_ok):
        return False, 0
    return True, int(max_rows)


def validate_dp_tp_ep_topology(
    *,
    pp_world: int,
    tp_ranks: list[int] | tuple[int, ...],
    ep_ranks: list[int] | tuple[int, ...],
    rank: int,
    world: int,
) -> tuple[int, int, int, int, list[list[int]]]:
    """Validate PP=1, full-world ordered EP, and contiguous DP-major DP x TP = EP.

    Returns ``(dp_size, tp_size, dp_rank, tp_rank, tp_partition)`` matching the
    kernel's ``comm.TpRank() == epRank % admittedTpSize`` contract.
    """
    if (
        isinstance(pp_world, bool)
        or not isinstance(pp_world, int)
        or pp_world != 1
        or isinstance(world, bool)
        or not isinstance(world, int)
        or world < 1
        or isinstance(rank, bool)
        or not isinstance(rank, int)
        or not 0 <= rank < world
    ):
        raise ValueError("requires PP1, full-world ordered EP, and contiguous DP-major DPxTP=EP topology")
    members = list(range(world))
    if list(ep_ranks) != members:
        raise ValueError("requires PP1, full-world ordered EP, and contiguous DP-major DPxTP=EP topology")
    tp_list = list(tp_ranks)
    tp_size = len(tp_list)
    if tp_size < 1 or tp_size > world or world % tp_size != 0:
        raise ValueError("requires PP1, full-world ordered EP, and contiguous DP-major DPxTP=EP topology")
    dp_size = world // tp_size
    dp_rank = rank // tp_size
    tp_rank = rank % tp_size
    expected_tp = list(range(dp_rank * tp_size, (dp_rank + 1) * tp_size))
    if tp_list != expected_tp:
        raise ValueError("requires PP1, full-world ordered EP, and contiguous DP-major DPxTP=EP topology")
    tp_partition = [list(range(d * tp_size, (d + 1) * tp_size)) for d in range(dp_size)]
    return dp_size, tp_size, dp_rank, tp_rank, tp_partition


def agree_dp_tp_ep_topology(
    *,
    pp_world: int,
    tp_ranks: list[int] | tuple[int, ...],
    ep_ranks: list[int] | tuple[int, ...],
    rank: int,
    world: int,
    control_group: Any,
    local_tp_rank: Any = None,
    local_error: Exception | None = None,
) -> tuple[int, int, int, int, list[list[int]]]:
    """Validate and globally agree on DP x TP = EP topology across all EP ranks.

    Must run on the full-world CPU Gloo ``control_group`` BEFORE creating any
    per-DP TP subgroups so asymmetric rank views or local validation errors fail
    together on every rank instead of hanging inside ``dist.new_group``.
    """
    err_msg: str | None = None if local_error is None else f"{type(local_error).__name__}: {local_error}"
    topo = None
    if err_msg is None:
        try:
            dp_size, tp_size, dp_rank, tp_rank, tp_partition = validate_dp_tp_ep_topology(
                pp_world=pp_world,
                tp_ranks=tp_ranks,
                ep_ranks=ep_ranks,
                rank=rank,
                world=world,
            )
            if local_tp_rank is not None:
                if type(local_tp_rank) is not int or local_tp_rank != tp_rank:
                    raise ValueError("TP rank_in_group disagrees with DPxTP=EP partition")
            topo = (dp_size, tp_size, dp_rank, tp_rank, tp_partition)
        except Exception as exc:
            err_msg = f"{type(exc).__name__}: {exc}"
    gathered: list[Any] = [None] * world
    dist.all_gather_object(gathered, {"rank": rank, "error": err_msg, "topo": topo}, group=control_group)
    if any(item is None or item.get("error") is not None for item in gathered):
        if local_error is not None:
            raise local_error
        if err_msg is not None:
            raise ValueError(err_msg)
        errors = [(item.get("rank"), item.get("error")) for item in gathered if item and item.get("error")]
        raise ValueError(f"DP x TP = EP topology validation failed across ranks: {errors}")
    first_topo = gathered[0]["topo"]
    dp_size, tp_size, _, _, tp_partition = first_topo
    expected = [(dp_size, tp_size, r // tp_size, r % tp_size, tp_partition) for r in range(world)]
    if [item["rank"] for item in gathered] != list(range(world)) or [item["topo"] for item in gathered] != expected:
        raise RuntimeError("DP x TP = EP topology disagrees across ranks")
    assert topo is not None
    return topo


def agree_dp_execute_mode(local_dummy, device, group, *, scratch=None):
    """Agree across EP ranks whether any rank is dummy and whether any rank is active.

    Returns ``(any_dummy, any_active)`` using one 2-int32 CPU Gloo MAX all_reduce:
    - ``(False, True)``: all ranks active (normal MegaKernel step agreement follows).
    - ``(True, False)``: all ranks dummy (e.g. lockstep graph capture; no mixed sync).
    - ``(True, True)``: mixed active + dummy DP step (requires pre-forward error sync).
    """
    if _usable_scratch(scratch) and scratch.numel() >= 2:
        flags = scratch[:2]
    else:
        flags = torch.empty(2, dtype=torch.int32, device=device)
    flags[0] = 1 if bool(local_dummy) else 0
    flags[1] = 0 if bool(local_dummy) else 1
    dist.all_reduce(flags, op=dist.ReduceOp.MAX, group=group)
    vals = _to_int_list(flags)
    return bool(vals[0]), bool(vals[1])


def agree_dp_execute_active(local_dummy, device, group, *, scratch=None):
    """Agree across EP ranks that no DP rank is executing a dummy step."""
    flag = (
        scratch[:1]
        if (_usable_scratch(scratch) and scratch.numel() >= 1)
        else torch.empty(1, dtype=torch.int32, device=device)
    )
    flag[0] = int(bool(local_dummy))
    dist.all_reduce(flag, op=dist.ReduceOp.MAX, group=group)
    return not bool(flag.item())


def sync_dp_mixed_prepare_error(local_error, device, group, *, scratch=None):
    """Propagate any active-rank prepare_inputs failure across all EP ranks on a mixed DP step."""
    flag = (
        scratch[:1]
        if (_usable_scratch(scratch) and scratch.numel() >= 1)
        else torch.empty(1, dtype=torch.int32, device=device)
    )
    flag[0] = 1 if local_error is not None else 0
    dist.all_reduce(flag, op=dist.ReduceOp.MAX, group=group)
    if bool(flag.item()):
        raise MegaKernelCollectiveError(
            "mixed DP active/dummy step preparation failed on at least one rank; abort job"
        ) from local_error


def _is_sha256_hex(digest):
    return (
        isinstance(digest, str) and len(digest) == 64 and all(character in "0123456789abcdef" for character in digest)
    )


def _digest_to_words(digest):
    return [int(digest[i : i + 4], 16) for i in range(0, 64, 4)]


def agree_dp_tp_ep_step_contract(
    accepted,
    rows,
    tp_digest,
    ep_digest,
    max_rows_per_source,
    max_total_rows,
    world,
    device,
    ep_group,
    *,
    tp_group=None,
    tp_size=1,
    tp_scratch=None,
    ep_scratch=None,
    local_error=None,
):
    """Agree exact per-TP batch contract and cross-EP padded geometry without deadlock.

    Within each DP replica's TP group (when ``tp_size > 1``), every rank must
    agree on the exact ``tp_digest`` (including ordered request IDs and active
    row count) and ``rows``. Across all EP ranks, every rank must agree on the
    uniform ``ep_digest`` (mode, physical rows, tokens_per_req, padded_tokens)
    and ``rows`` while permitting independent per-DP request IDs and active row
    counts. Any rank-local exception escalates to a job-wide abort across all
    EP ranks so peers never hang waiting on a failed DP replica.
    """
    valid_tp_digest = _is_sha256_hex(tp_digest)
    valid_ep_digest = _is_sha256_hex(ep_digest)
    valid_rows = (
        not isinstance(rows, bool)
        and isinstance(rows, int)
        and 1 <= rows <= max_rows_per_source
        and rows * world <= max_total_rows
        and rows < 2**31
    )
    local_ok = accepted is True and valid_tp_digest and valid_ep_digest and valid_rows

    if tp_group is not None and tp_size > 1:
        if local_error is not None:
            tp_status_in = 2
            tp_row_val = 0
            tp_words = [0] * _DIGEST_WORDS
        elif local_ok:
            tp_status_in = 0
            tp_row_val = rows
            tp_words = _digest_to_words(tp_digest)
        else:
            tp_status_in = 1
            tp_row_val = 0
            tp_words = [0] * _DIGEST_WORDS
        tp_payload = [tp_status_in, tp_row_val, -tp_row_val, *tp_words, *(-w for w in tp_words)]
        if _usable_scratch(tp_scratch):
            tp_values = tp_scratch
            tp_values.copy_(torch.tensor(tp_payload, dtype=torch.int32))
        else:
            tp_values = torch.tensor(tp_payload, dtype=torch.int32, device=device)
        dist.all_reduce(tp_values, op=dist.ReduceOp.MAX, group=tp_group)
        tp_reduced = _to_int_list(tp_values)
        if tp_reduced[0] >= 2:
            tp_status = 2
        elif tp_reduced[0] != 0:
            tp_status = 1
        else:
            tp_max_r, tp_neg_min_r = tp_reduced[1], tp_reduced[2]
            tp_digest_ok = all(tp_reduced[3 + i] == -tp_reduced[3 + _DIGEST_WORDS + i] for i in range(_DIGEST_WORDS))
            tp_rows_ok = (
                tp_max_r == -tp_neg_min_r
                and 1 <= tp_max_r <= max_rows_per_source
                and tp_max_r * world <= max_total_rows
            )
            tp_status = 0 if (tp_digest_ok and tp_rows_ok) else 1
    else:
        tp_status = 2 if local_error is not None else (0 if local_ok else 1)

    if local_error is not None or tp_status >= 2:
        ep_status_in = 2
        ep_row_val = 0
        ep_words = [0] * _DIGEST_WORDS
    elif tp_status == 0 and local_ok:
        ep_status_in = 0
        ep_row_val = rows
        ep_words = _digest_to_words(ep_digest)
    else:
        ep_status_in = 1
        ep_row_val = 0
        ep_words = [0] * _DIGEST_WORDS
    ep_payload = [ep_status_in, ep_row_val, -ep_row_val, *ep_words, *(-w for w in ep_words)]
    if _usable_scratch(ep_scratch):
        ep_values = ep_scratch
        ep_values.copy_(torch.tensor(ep_payload, dtype=torch.int32))
    else:
        ep_values = torch.tensor(ep_payload, dtype=torch.int32, device=device)
    dist.all_reduce(ep_values, op=dist.ReduceOp.MAX, group=ep_group)
    ep_reduced = _to_int_list(ep_values)
    if ep_reduced[0] >= 2:
        raise MegaKernelCollectiveError(
            "step contract coordination failed on at least one rank; abort job"
        ) from local_error
    if ep_reduced[0] != 0:
        return False, 0
    max_rows, neg_min_rows = ep_reduced[1], ep_reduced[2]
    ep_digest_ok = all(ep_reduced[3 + i] == -ep_reduced[3 + _DIGEST_WORDS + i] for i in range(_DIGEST_WORDS))
    rows_ok = max_rows == -neg_min_rows and 1 <= max_rows <= max_rows_per_source and max_rows * world <= max_total_rows
    if not (ep_digest_ok and rows_ok):
        return False, 0
    return True, int(max_rows)


# Disjoint bit-16 role sentinel for dummy DP replicas participating in FULL T=1 graph replay.
# Strictly disjoint from all valid 16-bit active TP fingerprint words (0..0xFFFF).
_DUMMY_TP_ROLE_WORD: int = 0x10000
DUMMY_DP_TP_FINGERPRINT_WORDS: tuple[int, ...] = (_DUMMY_TP_ROLE_WORD,) * _DP_TP_DIGEST_WORDS


def _valid_int32_pos(val: Any) -> bool:
    return not isinstance(val, bool) and isinstance(val, int) and 1 <= val <= _INT32_MAX


def _pack_dp_unified_payload(
    *,
    is_dummy: bool,
    accepted: bool,
    execution_mode: str,
    rows: int,
    tokens_per_req: int,
    padded_tokens: int,
    max_rows_per_source: int,
    max_total_rows: int,
    world: int,
    dp_size: int,
    tp_size: int,
    dp_rank: int,
    need_sync_status: bool,
    has_full_plan: bool,
    tp_fingerprint_words: Sequence[int] | None,
    local_error: Exception | None,
) -> tuple[list[int], Exception | None]:
    """Validate and pack the single EP MAX-all_reduce payload; convert local packing faults into status=2."""
    numel = dp_unified_step_scratch_numel(dp_size, tp_size)
    payload = [0] * _DP_UNIFIED_HEADER_WORDS
    if tp_size > 1:
        payload.extend([_SLOT_UNSET] * (numel - _DP_UNIFIED_HEADER_WORDS))
    payload[1] = 1 if bool(is_dummy) else 0
    payload[2] = 0 if bool(is_dummy) else 1
    payload[3] = 1 if bool(need_sync_status) else 0
    payload[12] = 1 if bool(has_full_plan) else 0
    err = local_error
    if err is not None:
        payload[0] = 2
        return payload, err
    if tp_size > 1:
        base = _DP_UNIFIED_HEADER_WORDS + 2 * _DP_TP_DIGEST_WORDS * dp_rank
        if is_dummy:
            for idx in range(_DP_TP_DIGEST_WORDS):
                payload[base + idx] = _DUMMY_TP_ROLE_WORD
                payload[base + _DP_TP_DIGEST_WORDS + idx] = -_DUMMY_TP_ROLE_WORD
        else:
            payload[base] = 0
            payload[base + _DP_TP_DIGEST_WORDS] = 0
    if accepted is not True or (is_dummy and (execution_mode != "full_graph" or tokens_per_req != 1)):
        payload[0] = 1
        return payload, None
    try:
        mode_code = _EXEC_MODE_TO_CODE.get(execution_mode)
        valid_geom = (
            mode_code is not None
            and _valid_int32_pos(rows)
            and _valid_int32_pos(tokens_per_req)
            and _valid_int32_pos(padded_tokens)
            and rows <= max_rows_per_source
            and rows * world <= max_total_rows
        )
        if not valid_geom:
            payload[0] = 1
            return payload, None
        words_checked: list[int] | None = None
        if tp_size > 1:
            if tp_fingerprint_words is None or len(tp_fingerprint_words) != _DP_TP_DIGEST_WORDS:
                payload[0] = 1
                return payload, None
            words_checked = []
            for w in tp_fingerprint_words:
                if is_dummy:
                    if type(w) is not int or w != _DUMMY_TP_ROLE_WORD:
                        raise ValueError(f"invalid dummy TP role word: {w!r}")
                elif type(w) is not int or not 0 <= w <= 0xFFFF:
                    raise ValueError(f"invalid TP fingerprint word: {w!r}")
                words_checked.append(w)
        assert mode_code is not None
        payload[0] = 0
        payload[4] = mode_code
        payload[5] = -mode_code
        payload[6] = rows
        payload[7] = -rows
        payload[8] = tokens_per_req
        payload[9] = -tokens_per_req
        payload[10] = padded_tokens
        payload[11] = -padded_tokens
        if words_checked is not None:
            base = _DP_UNIFIED_HEADER_WORDS + 2 * _DP_TP_DIGEST_WORDS * dp_rank
            for idx, w in enumerate(words_checked):
                payload[base + idx] = w
                payload[base + _DP_TP_DIGEST_WORDS + idx] = -w
        return payload, None
    except Exception as exc:
        payload[0] = 2
        for i in range(4, _DP_UNIFIED_HEADER_WORDS):
            payload[i] = 0
        if tp_size > 1:
            for i in range(_DP_UNIFIED_HEADER_WORDS, numel):
                payload[i] = _SLOT_UNSET
        return payload, exc


def agree_dp_step_unified(
    *,
    is_dummy: bool,
    accepted: bool,
    execution_mode: str,
    rows: int,
    tokens_per_req: int,
    padded_tokens: int,
    max_rows_per_source: int,
    max_total_rows: int,
    world: int,
    dp_size: int,
    tp_size: int,
    dp_rank: int,
    device,
    ep_group,
    need_sync_status: bool = True,
    has_full_plan: bool = False,
    tp_fingerprint_words: Sequence[int] | None = None,
    scratch=None,
    local_error: Exception | None = None,
) -> DpUnifiedStepDecision:
    """Agree dummy/active status, replay sync policy, cross-EP geometry, and per-DP TP batch equality in ONE EP Gloo."""
    if (
        type(world) is not int
        or type(dp_size) is not int
        or type(tp_size) is not int
        or type(dp_rank) is not int
        or dp_size < 1
        or tp_size < 1
        or dp_size * tp_size != world
        or not 0 <= dp_rank < dp_size
    ):
        raise ValueError("invalid DP x TP = EP topology parameters for agree_dp_step_unified")
    numel = dp_unified_step_scratch_numel(dp_size, tp_size)
    payload, pack_error = _pack_dp_unified_payload(
        is_dummy=is_dummy,
        accepted=accepted,
        execution_mode=execution_mode,
        rows=rows,
        tokens_per_req=tokens_per_req,
        padded_tokens=padded_tokens,
        max_rows_per_source=max_rows_per_source,
        max_total_rows=max_total_rows,
        world=world,
        dp_size=dp_size,
        tp_size=tp_size,
        dp_rank=dp_rank,
        need_sync_status=need_sync_status,
        has_full_plan=has_full_plan,
        tp_fingerprint_words=tp_fingerprint_words,
        local_error=local_error,
    )
    target_dev = torch.device(device)
    if (
        _usable_scratch(scratch)
        and scratch.numel() == numel
        and scratch.dtype == torch.int32
        and scratch.device == target_dev
    ):
        values = scratch
        values.copy_(torch.tensor(payload, dtype=torch.int32))
    else:
        values = torch.tensor(payload, dtype=torch.int32, device=target_dev)
    dist.all_reduce(values, op=dist.ReduceOp.MAX, group=ep_group)
    reduced = _to_int_list(values)
    if reduced[0] >= 2:
        raise MegaKernelCollectiveError(
            "unified DP step coordination failed on at least one rank; abort job"
        ) from pack_error
    if tp_size > 1:
        for d in range(dp_size):
            base = _DP_UNIFIED_HEADER_WORDS + 2 * _DP_TP_DIGEST_WORDS * d
            hi0 = reduced[base]
            neg_lo0 = reduced[base + _DP_TP_DIGEST_WORDS]
            if hi0 == _DUMMY_TP_ROLE_WORD and neg_lo0 != -_DUMMY_TP_ROLE_WORD:
                raise MegaKernelCollectiveError(
                    f"TP ranks within DP replica {d} disagreed on dummy_run role; abort job"
                )
    any_dummy = bool(reduced[1])
    any_active = bool(reduced[2])
    global_need_sync = bool(reduced[3])
    any_full_plan = bool(reduced[12])
    if reduced[0] != 0 or not any_active:
        return DpUnifiedStepDecision(False, 0, any_dummy, any_active, global_need_sync, any_full_plan)
    mode_hi, mode_neg_lo = reduced[4], reduced[5]
    rows_hi, rows_neg_lo = reduced[6], reduced[7]
    tpr_hi, tpr_neg_lo = reduced[8], reduced[9]
    pad_hi, pad_neg_lo = reduced[10], reduced[11]
    geom_ok = (
        mode_hi == -mode_neg_lo
        and mode_hi in (1, 2, 3)
        and (not any_dummy or (mode_hi == _EXEC_MODE_TO_CODE["full_graph"] and tpr_hi == 1))
        and rows_hi == -rows_neg_lo
        and 1 <= rows_hi <= max_rows_per_source
        and rows_hi * world <= max_total_rows
        and tpr_hi == -tpr_neg_lo
        and 1 <= tpr_hi <= _INT32_MAX
        and pad_hi == -pad_neg_lo
        and 1 <= pad_hi <= _INT32_MAX
    )
    if not geom_ok:
        return DpUnifiedStepDecision(False, 0, any_dummy, any_active, global_need_sync, any_full_plan)
    if tp_size > 1:
        for d in range(dp_size):
            base = _DP_UNIFIED_HEADER_WORDS + 2 * _DP_TP_DIGEST_WORDS * d
            for k in range(_DP_TP_DIGEST_WORDS):
                hi = reduced[base + k]
                neg_lo = reduced[base + _DP_TP_DIGEST_WORDS + k]
                if not ((0 <= hi <= 0xFFFF or hi == _DUMMY_TP_ROLE_WORD) and hi == -neg_lo):
                    return DpUnifiedStepDecision(False, 0, any_dummy, any_active, global_need_sync, any_full_plan)
    return DpUnifiedStepDecision(True, int(rows_hi), any_dummy, any_active, global_need_sync, any_full_plan)


def digest_agreement(raw, device, group, phase):
    """Startup agreement verifying byte-identical arbitrary config/manifest payloads."""
    digest = torch.tensor(list(hashlib.sha256(raw).digest()), dtype=torch.int32, device=device)
    bounds = torch.cat((digest, -digest))
    dist.all_reduce(bounds, op=dist.ReduceOp.MAX, group=group)
    hi, neg_lo = bounds.chunk(2)
    if not torch.equal(hi, -neg_lo):
        raise MegaKernelCollectiveError(f"{phase} differs across ranks; abort job")


def admission_control(rounds, tp_size, framework):
    """Encode the agreed session mode in the existing MC2 control attribute."""
    if type(rounds) is not int or not 1 <= rounds <= 27:
        raise ValueError("invalid topology propagation rounds")
    if type(tp_size) is not int or not 1 <= tp_size <= 256 or type(framework) is not bool:
        raise ValueError("invalid framework admission control")
    return (1 << 30) | (tp_size << 8) | rounds if framework else rounds


class HcclDomainInspector:
    """Resolve and verify distinct HCCL communicator names and handles at startup."""

    def __init__(self):
        fwk = C.CDLL("libhccl_fwk.so", mode=C.RTLD_GLOBAL)
        lib = C.CDLL("libhccl.so", mode=C.RTLD_GLOBAL)
        self._get = fwk.HcclCommGetHandleWithName
        self._get.argtypes, self._get.restype = ([C.c_char_p, C.POINTER(C.c_void_p)], C.c_int)
        self._rank = lib.HcclGetRankId
        self._rank.argtypes, self._rank.restype = ([C.c_void_p, C.POINTER(C.c_uint32)], C.c_int)
        self._size = lib.HcclGetRankSize
        self._size.argtypes, self._size.restype = ([C.c_void_p, C.POINTER(C.c_uint32)], C.c_int)
        self._libs = (fwk, lib)

    def inspect(self, groups, device, rank, world):
        if len(groups) < 2:
            raise ValueError("HCCL domain inspection requires at least TP and EP groups")
        names, handles = [], []
        if len(groups) == 3:
            expected_pairs = (
                (rank, world),
                (dist.get_rank(groups[1]), dist.get_world_size(groups[1])),
                (dist.get_rank(groups[2]), dist.get_world_size(groups[2])),
            )
        else:
            expected_pairs = tuple((dist.get_rank(g), dist.get_world_size(g)) for g in groups)
        for group, expected in zip(groups, expected_pairs):
            name = group._get_backend(device).get_hccl_comm_name(dist.get_rank(group))
            if not isinstance(name, str) or not name or "\0" in name:
                raise ValueError("bad actual HCCL communicator name")
            handle = C.c_void_p()
            if self._get(name.encode(), C.byref(handle)) or not handle.value:
                raise ValueError("HCCL communicator cannot be resolved")
            actual_rank, actual_size = C.c_uint32(), C.c_uint32()
            if (
                self._rank(handle, C.byref(actual_rank))
                or self._size(handle, C.byref(actual_size))
                or (actual_rank.value, actual_size.value) != expected
            ):
                raise ValueError("HCCL communicator rank/size mismatch")
            names.append(name)
            handles.append(handle.value)
        if len(set(names)) != len(groups) or len(set(handles)) != len(groups):
            raise ValueError("actual HCCL communicator domains must be distinct")
        return tuple(names)
