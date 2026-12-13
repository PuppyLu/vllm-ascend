# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Small fixed-size coordination primitives and cold HCCL helpers for MegaKernel."""

from __future__ import annotations

import ctypes as C
import hashlib
from typing import Any

import torch
import torch.distributed as dist

_DIGEST_WORDS = 16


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
