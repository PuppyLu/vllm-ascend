# SPDX-License-Identifier: Apache-2.0
"""Live GLM5Next single-layer paired replay (KDA and MLA); experimental and NOT A3-verified.

Call `measure` (KDA) or `measure_mla` (MLA) collectively from every TP/EP rank
inside the SAME real eager, ordinary Decode forward context, before the layer's
normal invocation. The layer must already have DecodeLayerAdapter or
MlaDecodeLayerAdapter installed and the bootstrap must have completed.
Afterwards the caller executes its selected layer path once on the untouched
real cache. This module does not load or start a model.

Every run isolates live cache state (independent clones of KDA caches, or
in-place snapshot/restore of active MLA KV/KPool/tail slots) and never commits
any replay result. It does a separate instrumented route-capture correctness
pair, then alternates the uninstrumented original/installed wrapper paths for
warmups and samples. Outputs and active state slots are compared after each
pair. No route monkeypatch is enabled during timed runs. Both host and NPU
intervals include the full installed wrapper on the fused side; event intervals
can include host-induced stream gaps and are not pure kernel times.

This helper assumes the caller has already agreed the same logical step and
layer across ranks. A stream/event observation cannot establish MC2's output
visibility on its own: the real production consumer readiness policy must be
provided by caller and applied equally. Enclosing job watchdog is mandatory:
a rank exception *inside* an already-entered HCCL collective can hang peers.
"""

from __future__ import annotations

import contextlib
import logging
import math
import os
import statistics
import time
import types
from collections.abc import Callable
from typing import Any

import torch
import torch.distributed as dist
from vllm.forward_context import get_forward_context

from vllm_ascend.models.glm5next.mega_kernel_adapter import _copy_live_kda_slots, prepare_decode_inputs
from vllm_ascend.models.glm5next.mega_kernel_collectives import (
    MegaKernelCollectiveError,
    enable_diagnostic_route_capture,
)
from vllm_ascend.models.glm5next.mega_kernel_collectives import agree_or_abort as _agree

logger = logging.getLogger(__name__)


def _format_close_diagnostics(ref: torch.Tensor, actual: torch.Tensor, *, rtol: float, atol: float) -> str:
    """Summarize cosine, norms, mismatch count, and worst offending element on assertion failure."""
    try:
        ref_f = ref.detach().to(device="cpu", dtype=torch.float32)
        act_f = actual.detach().to(device="cpu", dtype=torch.float32)
        diff = (act_f - ref_f).abs()
        tol = atol + rtol * ref_f.abs()
        excess = diff - tol
        mismatched = int((excess > 0).sum().item())
        total = int(ref_f.numel())
        flat_idx = int(torch.argmax(excess).item()) if total > 0 else 0
        coords = tuple(int(c) for c in torch.unravel_index(torch.tensor(flat_idx), ref_f.shape)) if total > 0 else ()
        ref_v = float(ref_f.reshape(-1)[flat_idx].item()) if total > 0 else 0.0
        act_v = float(act_f.reshape(-1)[flat_idx].item()) if total > 0 else 0.0
        abs_v = float(diff.reshape(-1)[flat_idx].item()) if total > 0 else 0.0
        tol_v = float(tol.reshape(-1)[flat_idx].item()) if total > 0 else 0.0
        rel_v = abs_v / abs(ref_v) if ref_v != 0.0 else (float("inf") if abs_v > 0.0 else 0.0)
        ref_flat = ref_f.reshape(-1)
        act_flat = act_f.reshape(-1)
        ref_norm = float(torch.linalg.vector_norm(ref_flat).item())
        act_norm = float(torch.linalg.vector_norm(act_flat).item())
        cos = (
            float(torch.dot(act_flat, ref_flat).item() / (act_norm * ref_norm))
            if ref_norm > 0 and act_norm > 0
            else 0.0
        )
        return (
            f"[diag mismatched={mismatched}/{total} cos={cos:.6f} "
            f"norm(ref)={ref_norm:.4f} norm(actual)={act_norm:.4f} "
            f"worst_idx={coords} ref={ref_v:.6g} actual={act_v:.6g} "
            f"abs_diff={abs_v:.6g} tol={tol_v:.6g} rel_diff={rel_v:.6g}]"
        )
    except Exception:
        return ""


def _clone(value):
    if value is None:
        return None
    if not isinstance(value, torch.Tensor):
        raise TypeError("output and state must be torch tensors or None")
    return value.detach().to("cpu", copy=True).clone()


def _assert_pair(original, fused, *, rtol=0.03, atol=0.005, hidden_cosine_min: float | None = None):
    if len(original) != 4 or len(fused) != 4:
        raise ValueError("original and fused must both return the actual four layer values")
    for name, ref, actual in zip(("hidden", "residual", "post", "comb"), original, fused):
        if ref is None or actual is None:
            if ref is not actual:
                raise AssertionError(f"{name}: None mismatch")
            continue
        if ref.numel() == 0 or actual.numel() == 0:
            raise AssertionError(f"{name}: empty tensor")
        if ref.shape != actual.shape:
            raise AssertionError(f"{name}: shape mismatch {actual.shape} vs {ref.shape}")
        if torch.is_floating_point(ref) and (
            not bool(torch.isfinite(ref).all()) or not bool(torch.isfinite(actual).all())
        ):
            raise AssertionError(f"{name}: non-finite values")
        if name == "hidden" and hidden_cosine_min is not None:
            ref_f = ref.float().reshape(-1)
            act_f = actual.float().reshape(-1)
            ref_norm = torch.linalg.vector_norm(ref_f)
            act_norm = torch.linalg.vector_norm(act_f)
            if float(ref_norm) == 0.0 and float(act_norm) == 0.0:
                continue
            if float(ref_norm) == 0.0 or float(act_norm) == 0.0:
                raise AssertionError(f"{name}: zero-norm mismatch against unpatched BF16 reference")
            cos = float(torch.dot(act_f, ref_f) / (act_norm * ref_norm))
            if not math.isfinite(cos) or cos < hidden_cosine_min:
                raise AssertionError(f"{name}: cosine similarity {cos:.6f} < {hidden_cosine_min:.6f}")
            continue
        try:
            torch.testing.assert_close(actual, ref, rtol=rtol, atol=atol)
        except AssertionError as exc:
            diag = _format_close_diagnostics(ref, actual, rtol=rtol, atol=atol)
            if diag:
                logger.warning("MegaKernel layer bench %s mismatch: %s", name, diag)
                raise AssertionError(f"{name}: {exc}\n{diag}") from exc
            raise AssertionError(f"{name}: {exc}") from exc


def _assert_state(ref, actual, *, rtol=0.03, atol=0.005):
    for name, r, a in zip(("conv_state", "recurrent_state"), ref, actual):
        if r.numel() == 0 or a.numel() == 0:
            raise AssertionError(f"{name}: empty active-state snapshot")
        if not bool(torch.isfinite(r).all()) or not bool(torch.isfinite(a).all()):
            raise AssertionError(f"{name}: non-finite values")
        try:
            torch.testing.assert_close(a, r, rtol=rtol, atol=atol)
        except AssertionError as exc:
            diag = _format_close_diagnostics(r, a, rtol=rtol, atol=atol)
            if diag:
                logger.warning("MegaKernel layer bench %s mismatch: %s", name, diag)
                raise AssertionError(f"{name}: {exc}\n{diag}") from exc
            raise AssertionError(f"{name}: {exc}") from exc


def _assert_mla_state(ref, actual, *, rtol=0.03, atol=0.005):
    if len(ref) != 3 or len(actual) != 3:
        raise ValueError("MLA state snapshot must contain (kv_cache, idx_k_cache, idx_tail_cache)")
    for name, r, a in zip(("kv_cache", "idx_k_cache", "idx_tail_cache"), ref, actual):
        if r is None or a is None:
            if r is not a:
                raise AssertionError(f"{name}: None mismatch")
            if name == "kv_cache":
                raise AssertionError("kv_cache: missing active-state snapshot")
            continue
        if r.numel() == 0 or a.numel() == 0:
            raise AssertionError(f"{name}: empty active-state snapshot")
        if r.shape != a.shape:
            raise AssertionError(f"{name}: shape mismatch {a.shape} vs {r.shape}")
        if torch.is_floating_point(r) and (not bool(torch.isfinite(r).all()) or not bool(torch.isfinite(a).all())):
            raise AssertionError(f"{name}: non-finite values")
        try:
            torch.testing.assert_close(a, r, rtol=rtol, atol=atol)
        except AssertionError as exc:
            diag = _format_close_diagnostics(r, a, rtol=rtol, atol=atol)
            if diag:
                logger.warning("MegaKernel layer bench %s mismatch: %s", name, diag)
                raise AssertionError(f"{name}: {exc}\n{diag}") from exc
            raise AssertionError(f"{name}: {exc}") from exc


def _unique_valid_slots(slots: Any, rows: int, name: str) -> torch.Tensor:
    if not isinstance(slots, torch.Tensor) or slots.ndim < 1 or int(slots.shape[0]) < rows:
        raise ValueError(f"{name}: slot_mapping tensor missing or shorter than expected_rows")
    vals = slots[:rows].detach().to(dtype=torch.int64, device="cpu").reshape(-1)
    valid = vals[vals >= 0]
    if valid.numel() == 0:
        return valid
    return torch.unique(valid, sorted=True)


def _split_paged_slots(cache: torch.Tensor, valid_slots: torch.Tensor, name: str) -> tuple[torch.Tensor, torch.Tensor]:
    if not isinstance(cache, torch.Tensor) or cache.ndim < 2:
        raise ValueError(f"{name}: expected paged tensor with shape [num_blocks, block_size, ...]")
    num_blocks = int(cache.shape[0])
    block_size = int(cache.shape[1])
    if num_blocks <= 0 or block_size <= 0:
        raise ValueError(f"{name}: empty paged cache shape {tuple(cache.shape)}")
    blocks = torch.div(valid_slots, block_size, rounding_mode="floor")
    offsets = valid_slots - blocks * block_size
    if valid_slots.numel() > 0 and int(blocks.max().item()) >= num_blocks:
        raise ValueError(f"{name}: slot_mapping block index exceeds cache num_blocks={num_blocks}")
    return blocks.to(device=cache.device), offsets.to(device=cache.device)


class _MlaCacheSnapshot:
    """In-place snapshot/restore for active MLA decode slots without cloning full KV caches."""

    def __init__(self, mla_meta: dict[str, Any], expected_rows: int) -> None:
        kv_cache = mla_meta.get("kv_cache")
        idx_k_cache = mla_meta.get("idx_k_cache")
        idx_tail_cache = mla_meta.get("idx_tail_cache")
        if not isinstance(kv_cache, torch.Tensor):
            raise ValueError("model MLA kv_cache not available")
        self.kv_cache = kv_cache
        kv_slots = _unique_valid_slots(mla_meta.get("slot_mapping"), expected_rows, "kv_cache")
        if kv_slots.numel() == 0:
            raise ValueError("MLA decode step has no valid kv_cache slot_mapping entries")
        self.kv_blocks, self.kv_offsets = _split_paged_slots(kv_cache, kv_slots, "kv_cache")
        self.kv_saved = kv_cache[self.kv_blocks, self.kv_offsets].detach().clone()

        self.idx_k_cache = idx_k_cache if isinstance(idx_k_cache, torch.Tensor) else None
        self.idx_blocks: torch.Tensor | None = None
        self.idx_offsets: torch.Tensor | None = None
        self.idx_saved: torch.Tensor | None = None
        if self.idx_k_cache is not None and mla_meta.get("idx_slot_mapping") is not None:
            idx_slots = _unique_valid_slots(mla_meta.get("idx_slot_mapping"), expected_rows, "idx_k_cache")
            if idx_slots.numel() > 0:
                self.idx_blocks, self.idx_offsets = _split_paged_slots(self.idx_k_cache, idx_slots, "idx_k_cache")
                self.idx_saved = self.idx_k_cache[self.idx_blocks, self.idx_offsets].detach().clone()

        self.idx_tail_cache = idx_tail_cache if isinstance(idx_tail_cache, torch.Tensor) else None
        self.tail_blocks: torch.Tensor | None = None
        self.tail_saved: torch.Tensor | None = None
        if self.idx_tail_cache is not None:
            if (
                self.idx_tail_cache.ndim != 3
                or int(self.idx_tail_cache.shape[0]) <= 0
                or int(self.idx_tail_cache.shape[1]) <= 0
            ):
                raise ValueError("idx_tail_cache: expected nonempty 3D [blocks, ring_cap, 2*D] tensor")
            tail_block_parts: list[torch.Tensor] = []
            tail_bt = mla_meta.get("idx_tail_block_table")
            is_ring_bt = (
                isinstance(tail_bt, torch.Tensor)
                and tail_bt.ndim >= 2
                and int(tail_bt.shape[0]) >= expected_rows
                and int(tail_bt.shape[1]) in (1, 2)
            )
            if is_ring_bt:
                # Ring format ([phys_block] or [phys_block, ring_cap]): col 0 is the exact physical block ID.
                # Do NOT divide idx_tail_slot_mapping by tail_ring_cap because AscendIndexerKPoolTailSpec
                # uses compress_ratio (4) as slot stride while tail_ring_cap can be > 4 (e.g. MTP spec).
                bt_vals = tail_bt[:expected_rows, 0].detach().to(dtype=torch.int64, device="cpu").reshape(-1)
                bt_valid = bt_vals[bt_vals >= 0]
                if bt_valid.numel() > 0:
                    tail_block_parts.append(bt_valid)
            else:
                slot_div = int(mla_meta.get("tail_slot_stride", int(self.idx_tail_cache.shape[1])))
                if slot_div <= 0:
                    raise ValueError("idx_tail_cache: tail_slot_stride must be positive")
                if mla_meta.get("idx_tail_slot_mapping") is not None:
                    tail_slots = _unique_valid_slots(
                        mla_meta.get("idx_tail_slot_mapping"), expected_rows, "idx_tail_cache"
                    )
                    if tail_slots.numel() > 0:
                        tail_block_parts.append(torch.div(tail_slots, slot_div, rounding_mode="floor"))
                if (
                    isinstance(tail_bt, torch.Tensor)
                    and tail_bt.ndim >= 2
                    and int(tail_bt.shape[0]) >= expected_rows
                    and int(tail_bt.shape[1]) >= 4
                ):
                    bt_flat = tail_bt[:expected_rows].detach().to(dtype=torch.int64, device="cpu").reshape(-1)
                    bt_valid = bt_flat[bt_flat >= 0]
                    if bt_valid.numel() > 0:
                        tail_block_parts.append(torch.div(bt_valid, slot_div, rounding_mode="floor"))
            if tail_block_parts:
                uniq_blocks = torch.unique(torch.cat(tail_block_parts), sorted=True)
                if int(uniq_blocks.max().item()) >= int(self.idx_tail_cache.shape[0]):
                    raise ValueError(
                        f"idx_tail_cache: block index exceeds cache num_blocks={int(self.idx_tail_cache.shape[0])}"
                    )
                self.tail_blocks = uniq_blocks.to(device=self.idx_tail_cache.device)
                self.tail_saved = self.idx_tail_cache[self.tail_blocks].detach().clone()

    def restore(self) -> None:
        self.kv_cache[self.kv_blocks, self.kv_offsets] = self.kv_saved
        if (
            self.idx_k_cache is not None
            and self.idx_blocks is not None
            and self.idx_offsets is not None
            and self.idx_saved is not None
        ):
            self.idx_k_cache[self.idx_blocks, self.idx_offsets] = self.idx_saved
        if self.idx_tail_cache is not None and self.tail_blocks is not None and self.tail_saved is not None:
            self.idx_tail_cache[self.tail_blocks] = self.tail_saved

    def capture_cpu(self) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        kv_cpu = _clone(self.kv_cache[self.kv_blocks, self.kv_offsets])
        idx_cpu = (
            _clone(self.idx_k_cache[self.idx_blocks, self.idx_offsets])
            if self.idx_k_cache is not None and self.idx_blocks is not None and self.idx_offsets is not None
            else None
        )
        tail_cpu = (
            _clone(self.idx_tail_cache[self.tail_blocks])
            if self.idx_tail_cache is not None and self.tail_blocks is not None
            else None
        )
        return kv_cpu, idx_cpu, tail_cpu


def _resolve_tp_coords(layer: Any, rank: int, world: int) -> tuple[int, int]:
    """Return ``(tp_rank, tp_size)`` for the current worker, defaulting to ``(rank, world)``."""
    try:
        from vllm.distributed.parallel_state import get_tp_group

        tp_group = get_tp_group()
        tp_size = getattr(tp_group, "world_size", None)
        tp_rank = getattr(tp_group, "rank_in_group", None)
        if type(tp_size) is int and type(tp_rank) is int and 1 <= tp_size <= world and 0 <= tp_rank < tp_size:
            return tp_rank, tp_size
    except Exception:
        pass
    attn = getattr(layer, "self_attn", None)
    tp_size = getattr(attn, "tp_size", None)
    tp_rank = getattr(attn, "tp_rank", None)
    if type(tp_size) is int and type(tp_rank) is int and 1 <= tp_size <= world and 0 <= tp_rank < tp_size:
        return tp_rank, tp_size
    return rank, world


def _original_route_indices(rows, captured_rows, rank, world, *, tp_rank=None, tp_size=None):
    """Map the observed original router rows to source rows, or reject.

    MC2/All2All prepare splits contiguous token rows across TP before calling
    the router. Only the verified, unpadded layout is handled here; never infer
    a mapping from matching tensor sizes alone (e.g. ``rows == 1`` padded to
    ``tp_size`` where a pure-padding rank still observes ``captured_rows == 1``).
    """
    eff_tp_rank = rank if tp_rank is None else int(tp_rank)
    eff_tp_size = world if tp_size is None else int(tp_size)
    if eff_tp_size == 1:
        if captured_rows == rows:
            return torch.arange(rows, dtype=torch.int64)
        raise ValueError("cannot establish the original router token partition")

    try:
        from vllm_ascend.ascend_forward_context import _EXTRA_CTX
    except ImportError:
        _EXTRA_CTX = None

    comm = getattr(_EXTRA_CTX, "moe_comm_method", None)
    prepare = getattr(comm, "prepare_finalize", None)
    cls = type(prepare) if prepare is not None else None
    is_tp_sharded_prepare = (
        cls is not None
        and cls.__module__ == "vllm_ascend.ops.fused_moe.prepare_finalize"
        and cls.__name__ in ("PrepareAndFinalizeWithMC2", "PrepareAndFinalizeWithAll2All")
        and getattr(prepare, "replace_allreduce", None) is False
    )
    if not is_tp_sharded_prepare:
        if (
            captured_rows == rows
            and prepare is not None
            and cls is not None
            and cls.__module__ == "vllm_ascend.ops.fused_moe.prepare_finalize"
            and (
                cls.__name__ == "PrepareAndFinalizeWithAllGather" or getattr(prepare, "replace_allreduce", None) is True
            )
        ):
            return torch.arange(rows, dtype=torch.int64)
        raise ValueError("cannot establish the original router token partition")
    if getattr(prepare, "tp_size", None) != eff_tp_size or getattr(prepare, "tp_rank", None) != eff_tp_rank:
        raise ValueError("cannot establish the original router token partition")
    if rows < eff_tp_size:
        raise ValueError("padded original router partitions are not supported by this comparison")
    if cls.__name__ == "PrepareAndFinalizeWithMC2":
        if getattr(_EXTRA_CTX, "padded_num_tokens", None) != rows:
            raise ValueError("padded MC2 router input cannot be mapped without its complete mask")
        mask = getattr(_EXTRA_CTX, "mc2_mask", None)
        if not isinstance(mask, torch.Tensor) or mask.ndim != 1 or mask.numel() != rows:
            raise ValueError("MC2 router validity mask is missing")
        if not bool(torch.all(mask).item()):
            raise ValueError("MC2 router contains invalid rows")
    indices = torch.tensor_split(torch.arange(rows, dtype=torch.int64), eff_tp_size)[eff_tp_rank]
    if indices.numel() != captured_rows:
        raise ValueError("original router partition size does not match TP token splitting")
    return indices


def _assert_routes(ref, actual, rows, original_indices):
    if len(ref) != 1 or len(actual) != 1:
        raise ValueError("original and fused must each perform exactly one observable router selection")
    rw, ri = ref[0]
    aw, ai = actual[0]
    if ai.shape != (rows, 8) or aw.shape != ai.shape or ri.ndim != 2 or ri.shape[1] != 8 or rw.shape != ri.shape:
        raise ValueError("cannot prove the original/fused router rows match this local batch")
    if original_indices.ndim != 1 or original_indices.numel() != ri.shape[0]:
        raise ValueError("original router row mapping is invalid")
    if ri.dtype not in (torch.int32, torch.int64) or ai.dtype not in (torch.int32, torch.int64):
        raise ValueError("expert IDs must be integer tensors")
    ri_sel = ri.to(torch.int64)
    ai_sel = ai[original_indices].to(torch.int64)
    rw_sel = rw.float()
    aw_sel = aw[original_indices].float()
    if torch.equal(ai_sel, ri_sel):
        torch.testing.assert_close(aw_sel, rw_sel, rtol=0.03, atol=0.005)
        return
    # Allow slot-order swaps within a row when two experts tie in routing score,
    # while still requiring the exact same top-8 expert set and per-expert weights.
    ri_sorted, ri_order = torch.sort(ri_sel, dim=-1)
    ai_sorted, ai_order = torch.sort(ai_sel, dim=-1)
    if not bool((ri_sorted[:, 1:] > ri_sorted[:, :-1]).all()):
        raise AssertionError("duplicate expert IDs in reference routing")
    if not bool((ai_sorted[:, 1:] > ai_sorted[:, :-1]).all()):
        raise AssertionError("duplicate expert IDs in fused routing")
    torch.testing.assert_close(ai_sorted, ri_sorted, rtol=0, atol=0)
    rw_aligned = rw_sel.gather(1, ri_order)
    aw_aligned = aw_sel.gather(1, ai_order)
    torch.testing.assert_close(aw_aligned, rw_aligned, rtol=0.03, atol=0.005)


def _resolve_fp32_ref_allreduce(world: int, fp32_reference_allreduce: bool | None) -> bool:
    if fp32_reference_allreduce is not None:
        return bool(fp32_reference_allreduce)
    env = os.environ.get("VLLM_MK_BENCH_FP32_REF_ALLREDUCE")
    if env is not None and env.strip() != "":
        return env.strip().lower() not in ("0", "false", "no", "off")
    # Multi-hop HCCL BF16 all_reduce at TP > 2 accumulates per-hop rounding error
    # (measured up to 0.03125/element at TP=8), whereas MegaKernel accumulates TP
    # in FP32 and rounds once to BF16. Use FP32 reference reduction for untimed
    # accuracy verification at TP > 2 without weakening elementwise tolerances.
    return world > 2


@contextlib.contextmanager
def _fp32_bf16_tp_allreduce(enabled: bool):
    if not enabled:
        yield False
        return
    try:
        from vllm.distributed.parallel_state import get_tp_group

        tp_group = get_tp_group()
    except Exception:
        yield False
        return
    dev_comm = getattr(tp_group, "device_communicator", None)
    if (
        dev_comm is None
        or getattr(tp_group, "world_size", 1) <= 1
        or not callable(getattr(dev_comm, "all_reduce", None))
        or getattr(dev_comm, "quantized_ar", None) is not None
    ):
        yield False
        return
    had_attr = "all_reduce" in dev_comm.__dict__
    prior_attr = dev_comm.__dict__.get("all_reduce")
    orig_all_reduce = dev_comm.all_reduce

    def fp32_all_reduce(this, input_: torch.Tensor, *args, **kwargs):
        if isinstance(input_, torch.Tensor) and input_.dtype == torch.bfloat16 and not args and not kwargs:
            reduced = orig_all_reduce(input_.float()).to(torch.bfloat16)
            input_.copy_(reduced)
            return input_
        return orig_all_reduce(input_, *args, **kwargs)

    dev_comm.all_reduce = types.MethodType(fp32_all_reduce, dev_comm)
    try:
        yield True
    finally:
        if had_attr:
            dev_comm.all_reduce = prior_attr
        else:
            delattr(dev_comm, "all_reduce")


def _clone_device_input(value):
    return value.detach().clone() if isinstance(value, torch.Tensor) else value


def _summary(records, world, samples):
    if len(records) != world or {r["rank"] for r in records} != set(range(world)):
        raise ValueError("incomplete or duplicate rank records")
    result = {}
    for path in ("original", "fused"):
        result[path] = {}
        for kind in ("event_ms", "consumer_ready_ms"):
            if any(len(r[path][kind]) != samples for r in records):
                raise ValueError("missing rank measurements")
            maximum = [max(r[path][kind][i] for r in records) for i in range(samples)]
            if not all(math.isfinite(v) and v > 0 for v in maximum):
                raise ValueError("invalid duration")
            result[path][kind] = {
                "p50": statistics.median(maximum),
                "p95": sorted(maximum)[math.ceil(samples * 0.95) - 1],
            }
    for kind in ("event_ms", "consumer_ready_ms"):
        result["speedup_" + kind] = result["original"][kind]["p50"] / result["fused"][kind]["p50"]
    return result


def measure(
    layer: Any,
    positions: torch.Tensor,
    hidden_states: torch.Tensor,
    residual: torch.Tensor | None,
    post: torch.Tensor | None,
    comb: torch.Tensor | None,
    *,
    control_group: Any,
    control_device: Any,
    consumer_ready: Callable[[str, Any], None],
    events_join_required_work: bool,
    logical_step_agreed: bool,
    expected_rows: int = 64,
    warmup: int = 3,
    samples: int = 50,
    fp32_reference_allreduce: bool | None = None,
) -> dict[str, Any]:
    """Run a single captured layer without mutating the real live KDA states.

    `consumer_ready(mode, four_outputs)` must apply the *actual same* read-side
    policy for both paths and return only when the next layer may consume all
    four outputs. It must not modify model state. Caller must confirm event
    stream dependencies for BOTH paths before `events_join_required_work=True`.
    `logical_step_agreed=True` attests that every group member is measuring the
    same layer/request step. The measured end marker is enqueued after the
    consumer callback, then the entire NPU is synchronized.

    This function never writes report files or advances the real model. Execute
    the selected path exactly once after returning, with the restored live cache.
    It does not account for the layer's invocation by the scheduler itself.
    """
    local_error = None
    snapshot = None
    original_cache = None
    route_owner = None
    original_stats = None
    forward_context = None
    has_moe_layer_index = False
    saved_moe_layer_index = None
    world = dist.get_world_size(group=control_group)
    rank = dist.get_rank(group=control_group)
    try:
        if events_join_required_work is not True or logical_step_agreed is not True:
            raise ValueError("cross-stream completion and logical-step agreement must be proven")
        if not callable(consumer_ready) or type(expected_rows) is not int or expected_rows <= 0:
            raise ValueError("a real consumer policy and positive row count are required")
        if type(warmup) is not int or warmup < 0 or type(samples) is not int or samples < 1:
            raise ValueError("invalid warmup/sample count")
        if int(hidden_states.shape[0]) != expected_rows:
            raise ValueError("wrong valid decode rows")
        if torch.compiler.is_compiling() or torch.npu.is_current_stream_capturing():
            raise ValueError("eager execution only; no graph capture or replay")
        if not callable(getattr(layer, "_megakernel_original_forward", None)) or not isinstance(
            getattr(layer, "_megakernel_stats", None), dict
        ):
            raise ValueError("the real layer has no installed MegaKernel model adapter")
        original_stats = dict(layer._megakernel_stats)
        original_cache = layer.self_attn.kv_cache
        route_owner = layer.mlp.experts.routed_experts
        if not callable(getattr(route_owner, "_select_experts", None)):
            raise ValueError("actual vLLM expert-selection hook unavailable")
        if getattr(route_owner, "enable_npugraph_ex_static_kernel", False):
            raise ValueError("static graph MoE layer-index side effects are unsupported")
        router = getattr(route_owner, "router", None)
        if router is not None and getattr(router, "eplb_state", None) is not None:
            raise ValueError("EPLB load accounting would be changed by replay")
        from vllm_ascend.ascend_config import get_ascend_config

        if getattr(get_ascend_config(), "enable_force_eplb", False):
            raise ValueError("forced expert load balancing makes replay unsafe")
        from vllm.distributed.kv_transfer import has_kv_transfer_group

        if has_kv_transfer_group():
            raise ValueError("KV transfer connector state is not supported in replay")
        if not isinstance(original_cache, (tuple, list)) or len(original_cache) != 2:
            raise ValueError("model KDA cache not available")
        # Verify current metadata and obtain the exact physical active slots.
        forward_context = get_forward_context()
        has_moe_layer_index = hasattr(forward_context, "moe_layer_index")
        saved_moe_layer_index = getattr(forward_context, "moe_layer_index", None)
        all_moe_layers = getattr(forward_context, "all_moe_layers", None)
        moe_runner = getattr(getattr(layer, "mlp", None), "experts", None)
        moe_layer_name = getattr(moe_runner, "layer_name", None)
        encode_name = getattr(moe_runner, "_encode_layer_name", None)
        uses_moe_cursor = all_moe_layers is not None and (
            not callable(encode_name) or encode_name() == "from_forward_context"
        )
        if uses_moe_cursor and isinstance(moe_layer_name, str):
            if (
                type(saved_moe_layer_index) is not int
                or saved_moe_layer_index < 0
                or saved_moe_layer_index >= len(all_moe_layers)
                or all_moe_layers[saved_moe_layer_index] != moe_layer_name
            ):
                raise ValueError(
                    f"ForwardContext.moe_layer_index={saved_moe_layer_index!r} does not match "
                    f"target MoE layer {moe_layer_name!r}"
                )
        decoded = prepare_decode_inputs(
            layer,
            forward_context,
            hidden_states,
            residual,
            post,
            comb,
            execution_mode="eager",
            scheduler_pure_decode=True,
        )
        active_indices = decoded.state_indices.detach().cpu().to(torch.int64)
        snapshot = _copy_live_kda_slots(original_cache, decoded.state_indices)
        torch.npu.synchronize()
    except Exception as exc:
        local_error = exc
    _agree(local_error, control_device, control_group, "live layer benchmark preflight")
    if local_error is not None:
        raise local_error
    stats = {
        "rank": rank,
        "original": {"event_ms": [], "consumer_ready_ms": []},
        "fused": {"event_ms": [], "consumer_ready_ms": []},
    }
    tp_rank, tp_size = _resolve_tp_coords(layer, rank, world)
    use_fp32_ref = _resolve_fp32_ref_allreduce(tp_size, fp32_reference_allreduce)
    fp32_ref_applied = False
    verified_fused_outputs = None
    verified_fused_state = None

    def run_once(mode, *, capture, timed):
        nonlocal fp32_ref_applied
        error, work, saved_route = None, None, None
        session = getattr(layer, "_megakernel_session", None)
        prior_capture_routes = None
        capture_routes_changed = False
        routes = []
        try:
            if has_moe_layer_index:
                forward_context.moe_layer_index = saved_moe_layer_index
            work = _copy_live_kda_slots(snapshot, decoded.state_indices)
            layer.self_attn.kv_cache = work
            if mode == "fused" and capture:
                prior_capture_routes = enable_diagnostic_route_capture(session)
                capture_routes_changed = True
            if capture:
                had_instance_attr = "_select_experts" in route_owner.__dict__
                prior_instance_attr = route_owner.__dict__.get("_select_experts")
                saved_route = route_owner._select_experts

                def observed(this, *a, **kw):
                    weights, ids = saved_route(*a, **kw)
                    routes.append((weights.detach().clone(), ids.detach().clone()))
                    return weights, ids

                route_owner._select_experts = types.MethodType(observed, route_owner)
            pos_in = _clone_device_input(positions)
            hid_in = _clone_device_input(hidden_states)
            res_in = _clone_device_input(residual)
            post_in = _clone_device_input(post)
            comb_in = _clone_device_input(comb)
            torch.npu.synchronize()
        except Exception as exc:
            error = exc
        try:
            _agree(error, control_device, control_group, f"live layer {mode} state preparation")
            if error is not None:
                raise error
            dist.barrier(group=control_group)
            error = None
            try:
                stream = torch.npu.current_stream(hidden_states.device)
                start, end = torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)
                previous_hits = layer._megakernel_stats["hits"]
                fn = layer._megakernel_original_forward if mode == "original" else layer._megakernel_benchmark_forward
                if mode == "fused":
                    layer._megakernel_benchmark_defer_status = True
                try:
                    with _fp32_bf16_tp_allreduce(mode == "original" and capture and use_fp32_ref) as patched:
                        if patched:
                            fp32_ref_applied = True
                        begin = time.perf_counter_ns()
                        start.record(stream)
                        out = fn(pos_in, hid_in, res_in, post_in, comb_in)
                    device_values = None
                    if capture:
                        if not isinstance(out, tuple) or len(out) != 4:
                            raise ValueError("model layer must return four values")
                        # Observe the output through a later device operation
                        # before any diagnostic host read. Not a substitute for
                        # checking the actual next layer and multi-step inference.
                        device_values = tuple(x.detach().clone() if isinstance(x, torch.Tensor) else x for x in out)
                    consumer_ready(mode, out)
                    end.record(stream)
                    torch.npu.synchronize()
                    host_ms = (time.perf_counter_ns() - begin) / 1e6
                    event_ms = float(start.elapsed_time(end))
                finally:
                    if mode == "fused":
                        layer._megakernel_benchmark_defer_status = False
                if mode == "fused":
                    pool = getattr(session, "pool", None)
                    if pool is not None and hasattr(pool, "check_pending_statuses_local"):
                        pool.check_pending_statuses_local()
                hits = layer._megakernel_stats["hits"] - previous_hits
                if hits != (1 if mode == "fused" else 0):
                    raise RuntimeError(f"{mode} model call did not take the expected path: hits={hits}")
                if not isinstance(out, tuple) or len(out) != 4:
                    raise ValueError("model layer must return four values")
                values = tuple(_clone(x) for x in (device_values if device_values is not None else out))
                conv = (
                    work[0].transpose(-1, -2) if getattr(layer.self_attn, "_conv_state_dim_first", False) else work[0]
                )
                state = (
                    _clone(conv.index_select(0, active_indices[:, 0].to(conv.device))),
                    _clone(work[1].index_select(0, active_indices[:, 1].to(work[1].device))),
                )
                if capture and mode == "fused":
                    weights = getattr(session, "last_route_weights", None)
                    ids = getattr(session, "last_route_ids", None)
                    if not isinstance(weights, torch.Tensor) or not isinstance(ids, torch.Tensor):
                        raise ValueError("MC2 did not expose its actual routing outputs")
                    routes = [(weights, ids)]
                routed = [(_clone(w), _clone(i)) for w, i in routes]
                original_indices = None
                if capture and mode == "original" and len(routed) == 1:
                    original_indices = _original_route_indices(
                        expected_rows, routed[0][1].shape[0], rank, world, tp_rank=tp_rank, tp_size=tp_size
                    )
            except Exception as exc:
                error = exc
            _agree(error, control_device, control_group, f"live layer {mode} execution")
            if error is not None:
                raise error
            if timed:
                stats[mode]["event_ms"].append(event_ms)
                stats[mode]["consumer_ready_ms"].append(host_ms)
            return values, state, routed, original_indices
        finally:
            if mode == "fused":
                pool = getattr(session, "pool", None)
                if pool is not None and hasattr(pool, "_pending"):
                    pool._pending = []
            if has_moe_layer_index:
                forward_context.moe_layer_index = saved_moe_layer_index
            if capture_routes_changed and prior_capture_routes is not None:
                session.capture_routes = prior_capture_routes
            if capture and saved_route is not None:
                if had_instance_attr:
                    route_owner._select_experts = prior_instance_attr
                else:
                    delattr(route_owner, "_select_experts")
            layer.self_attn.kv_cache = original_cache

    def pair(index, *, capture, timed):
        nonlocal verified_fused_outputs, verified_fused_state
        order = ("original", "fused") if index % 2 == 0 else ("fused", "original")
        results = {mode: run_once(mode, capture=capture, timed=timed) for mode in order}
        error = None
        try:
            if capture:
                _assert_pair(results["original"][0], results["fused"][0])
                _assert_state(results["original"][1], results["fused"][1])
                _assert_routes(results["original"][2], results["fused"][2], expected_rows, results["original"][3])
                verified_fused_outputs = results["fused"][0]
                verified_fused_state = results["fused"][1]
            elif fp32_ref_applied:
                # Timed replays run unmodified production BF16 HCCL all_reduce on the
                # original path for unbiased latency; strict rtol/atol on hidden was
                # already verified against FP32 reference in pair(0). Verify fused
                # determinism, strict residual/post/comb/state parity, and high hidden
                # cosine similarity against the unpatched original output.
                _assert_pair(verified_fused_outputs, results["fused"][0])
                _assert_state(verified_fused_state, results["fused"][1])
                _assert_pair(results["original"][0], results["fused"][0], hidden_cosine_min=0.995)
                _assert_state(results["original"][1], results["fused"][1])
            else:
                _assert_pair(results["original"][0], results["fused"][0])
                _assert_state(results["original"][1], results["fused"][1])
        except Exception as exc:
            error = exc
        _agree(error, control_device, control_group, "live layer paired output/state/route comparison")
        if error is not None:
            raise error

    try:
        pair(0, capture=True, timed=False)
        for i in range(warmup + samples):
            pair(i, capture=False, timed=i >= warmup)
        records = [None] * world
        dist.all_gather_object(records, stats, group=control_group)
        summary = _summary(records, world, samples)
        return {
            "status": "PAIRED_LIVE_LAYER_PASS",
            "layer": layer.layer_idx,
            "layer_kind": "kda",
            "rows": expected_rows,
            "rank": rank,
            "world_size": world,
            "tp_size": tp_size,
            "dp_size": world // tp_size if world % tp_size == 0 else 1,
            "warmup": warmup,
            "samples": samples,
            "device_consumer_snapshot": True,
            "fp32_reference_allreduce": bool(fp32_ref_applied),
            "summary": summary,
            "rank_records": records,
            "measurement_note": (
                "NPU event stream interval may contain host gaps; max of rank-local times is not cross-rank "
                "global wall; consumer visibility is caller-attested; route IDs checked on separate untimed "
                "real-path pair; inputs and initial live state fixed; real cache not advanced by replay"
            ),
        }
    finally:
        # Benchmark replays must not masquerade as real service layer hits.
        layer._megakernel_stats.clear()
        layer._megakernel_stats.update(original_stats)
        layer.self_attn.kv_cache = original_cache
        if has_moe_layer_index:
            forward_context.moe_layer_index = saved_moe_layer_index


def measure_mla(
    layer: Any,
    positions: torch.Tensor,
    hidden_states: torch.Tensor,
    residual: torch.Tensor | None,
    post: torch.Tensor | None,
    comb: torch.Tensor | None,
    *,
    control_group: Any,
    control_device: Any,
    consumer_ready: Callable[[str, Any], None],
    events_join_required_work: bool,
    logical_step_agreed: bool,
    expected_rows: int = 64,
    warmup: int = 3,
    samples: int = 50,
    fp32_reference_allreduce: bool | None = None,
    mla_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run a single captured MLA+MoE layer without mutating the real live KV/KPool/tail caches.

    Saves only the active decode slots/blocks of (kv_cache, idx_k_cache, idx_tail_cache)
    and restores them in-place before every replay and in `finally`, keeping live KV cache
    pointers stable (zero full-cache cloning and zero MlaGeometryBinding churn).
    """
    local_error = None
    cache_snap: _MlaCacheSnapshot | None = None
    route_owner = None
    original_stats = None
    forward_context = None
    has_moe_layer_index = False
    saved_moe_layer_index = None
    world = dist.get_world_size(group=control_group)
    rank = dist.get_rank(group=control_group)
    try:
        if events_join_required_work is not True or logical_step_agreed is not True:
            raise ValueError("cross-stream completion and logical-step agreement must be proven")
        if not callable(consumer_ready) or type(expected_rows) is not int or expected_rows <= 0:
            raise ValueError("a real consumer policy and positive row count are required")
        if type(warmup) is not int or warmup < 0 or type(samples) is not int or samples < 1:
            raise ValueError("invalid warmup/sample count")
        if int(hidden_states.shape[0]) != expected_rows:
            raise ValueError("wrong valid decode rows")
        if torch.compiler.is_compiling() or torch.npu.is_current_stream_capturing():
            raise ValueError("eager execution only; no graph capture or replay")
        if (
            not callable(getattr(layer, "_megakernel_original_forward", None))
            or not callable(getattr(layer, "_megakernel_benchmark_forward", None))
            or not isinstance(getattr(layer, "_megakernel_stats", None), dict)
        ):
            raise ValueError("the real MLA layer has no installed MegaKernel model adapter")
        original_stats = dict(layer._megakernel_stats)
        route_owner = layer.mlp.experts.routed_experts
        if not callable(getattr(route_owner, "_select_experts", None)):
            raise ValueError("actual vLLM expert-selection hook unavailable")
        if getattr(route_owner, "enable_npugraph_ex_static_kernel", False):
            raise ValueError("static graph MoE layer-index side effects are unsupported")
        router = getattr(route_owner, "router", None)
        if router is not None and getattr(router, "eplb_state", None) is not None:
            raise ValueError("EPLB load accounting would be changed by replay")
        from vllm_ascend.ascend_config import get_ascend_config

        if getattr(get_ascend_config(), "enable_force_eplb", False):
            raise ValueError("forced expert load balancing makes replay unsafe")
        from vllm.distributed.kv_transfer import has_kv_transfer_group

        if has_kv_transfer_group():
            raise ValueError("KV transfer connector state is not supported in replay")
        forward_context = get_forward_context()
        has_moe_layer_index = hasattr(forward_context, "moe_layer_index")
        saved_moe_layer_index = getattr(forward_context, "moe_layer_index", None)
        all_moe_layers = getattr(forward_context, "all_moe_layers", None)
        moe_runner = getattr(getattr(layer, "mlp", None), "experts", None)
        moe_layer_name = getattr(moe_runner, "layer_name", None)
        encode_name = getattr(moe_runner, "_encode_layer_name", None)
        uses_moe_cursor = all_moe_layers is not None and (
            not callable(encode_name) or encode_name() == "from_forward_context"
        )
        if uses_moe_cursor and isinstance(moe_layer_name, str):
            if (
                type(saved_moe_layer_index) is not int
                or saved_moe_layer_index < 0
                or saved_moe_layer_index >= len(all_moe_layers)
                or all_moe_layers[saved_moe_layer_index] != moe_layer_name
            ):
                raise ValueError(
                    f"ForwardContext.moe_layer_index={saved_moe_layer_index!r} does not match "
                    f"target MoE layer {moe_layer_name!r}"
                )
        resolved_meta = mla_meta
        if resolved_meta is None:
            from vllm_ascend.models.glm5next.mega_kernel_adapter import extract_mla_step_metadata

            resolved_meta = extract_mla_step_metadata(
                layer,
                getattr(forward_context, "attn_metadata", None),
                positions,
                actual_rows=expected_rows,
            )
        if int(resolved_meta.get("active_rows", expected_rows)) != expected_rows:
            raise ValueError("MLA active_rows does not match expected_rows")
        cache_snap = _MlaCacheSnapshot(resolved_meta, expected_rows)
        torch.npu.synchronize()
    except Exception as exc:
        local_error = exc
    _agree(local_error, control_device, control_group, "live MLA layer benchmark preflight")
    if local_error is not None:
        raise local_error

    assert cache_snap is not None
    stats = {
        "rank": rank,
        "original": {"event_ms": [], "consumer_ready_ms": []},
        "fused": {"event_ms": [], "consumer_ready_ms": []},
    }
    tp_rank, tp_size = _resolve_tp_coords(layer, rank, world)
    use_fp32_ref = _resolve_fp32_ref_allreduce(tp_size, fp32_reference_allreduce)
    fp32_ref_applied = False
    verified_fused_outputs = None
    verified_fused_state = None

    def run_once(mode, *, capture, timed):
        nonlocal fp32_ref_applied
        error, saved_route = None, None
        had_instance_attr = False
        prior_instance_attr = None
        session = getattr(layer, "_megakernel_session", None)
        prior_capture_routes = None
        capture_routes_changed = False
        routes = []
        try:
            if has_moe_layer_index:
                forward_context.moe_layer_index = saved_moe_layer_index
            cache_snap.restore()
            if mode == "fused" and capture:
                prior_capture_routes = enable_diagnostic_route_capture(session)
                capture_routes_changed = True
            if capture:
                had_instance_attr = "_select_experts" in route_owner.__dict__
                prior_instance_attr = route_owner.__dict__.get("_select_experts")
                saved_route = route_owner._select_experts

                def observed(this, *a, **kw):
                    weights, ids = saved_route(*a, **kw)
                    routes.append((weights.detach().clone(), ids.detach().clone()))
                    return weights, ids

                route_owner._select_experts = types.MethodType(observed, route_owner)
            pos_in = _clone_device_input(positions)
            hid_in = _clone_device_input(hidden_states)
            res_in = _clone_device_input(residual)
            post_in = _clone_device_input(post)
            comb_in = _clone_device_input(comb)
            torch.npu.synchronize()
        except Exception as exc:
            error = exc
        try:
            _agree(error, control_device, control_group, f"live MLA layer {mode} state preparation")
            if error is not None:
                raise error
            dist.barrier(group=control_group)
            error = None
            try:
                stream = torch.npu.current_stream(hidden_states.device)
                start, end = torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)
                previous_hits = layer._megakernel_stats["hits"]
                fn = layer._megakernel_original_forward if mode == "original" else layer._megakernel_benchmark_forward
                if mode == "fused":
                    layer._megakernel_benchmark_defer_status = True
                    if session is not None:
                        session._pending_benchmark_status = None
                try:
                    with _fp32_bf16_tp_allreduce(mode == "original" and capture and use_fp32_ref) as patched:
                        if patched:
                            fp32_ref_applied = True
                        begin = time.perf_counter_ns()
                        start.record(stream)
                        out = fn(pos_in, hid_in, res_in, post_in, comb_in)
                    device_values = None
                    if capture:
                        if not isinstance(out, tuple) or len(out) != 4:
                            raise ValueError("model layer must return four values")
                        device_values = tuple(x.detach().clone() if isinstance(x, torch.Tensor) else x for x in out)
                    consumer_ready(mode, out)
                    end.record(stream)
                    torch.npu.synchronize()
                    host_ms = (time.perf_counter_ns() - begin) / 1e6
                    event_ms = float(start.elapsed_time(end))
                finally:
                    if mode == "fused":
                        layer._megakernel_benchmark_defer_status = False
                if mode == "fused" and session is not None:
                    pending_status = getattr(session, "_pending_benchmark_status", None)
                    session._pending_benchmark_status = None
                    if isinstance(pending_status, torch.Tensor) and bool(torch.any(pending_status != 0).item()):
                        pool = getattr(session, "pool", None)
                        if pool is not None and hasattr(pool, "_mark_sessions_failed"):
                            pool._mark_sessions_failed()
                        raise MegaKernelCollectiveError(
                            f"MLA status check failed on layer {layer.layer_idx}; abort job"
                        )
                hits = layer._megakernel_stats["hits"] - previous_hits
                if hits != (1 if mode == "fused" else 0):
                    raise RuntimeError(f"{mode} model call did not take the expected path: hits={hits}")
                if not isinstance(out, tuple) or len(out) != 4:
                    raise ValueError("model layer must return four values")
                values = tuple(_clone(x) for x in (device_values if device_values is not None else out))
                state = cache_snap.capture_cpu()
                if capture and mode == "fused":
                    weights = getattr(session, "last_route_weights", None)
                    ids = getattr(session, "last_route_ids", None)
                    if not isinstance(weights, torch.Tensor) or not isinstance(ids, torch.Tensor):
                        raise ValueError("MLA MegaKernel did not expose its actual routing outputs")
                    routes = [(weights, ids)]
                routed = [(_clone(w), _clone(i)) for w, i in routes]
                original_indices = None
                if capture and mode == "original" and len(routed) == 1:
                    original_indices = _original_route_indices(
                        expected_rows, routed[0][1].shape[0], rank, world, tp_rank=tp_rank, tp_size=tp_size
                    )
            except Exception as exc:
                error = exc
            _agree(error, control_device, control_group, f"live MLA layer {mode} execution")
            if error is not None:
                raise error
            if timed:
                stats[mode]["event_ms"].append(event_ms)
                stats[mode]["consumer_ready_ms"].append(host_ms)
            return values, state, routed, original_indices
        finally:
            if mode == "fused":
                pool = getattr(session, "pool", None)
                if pool is not None and hasattr(pool, "_pending"):
                    pool._pending = []
            if has_moe_layer_index:
                forward_context.moe_layer_index = saved_moe_layer_index
            if capture_routes_changed and prior_capture_routes is not None:
                session.capture_routes = prior_capture_routes
            if capture and saved_route is not None:
                if had_instance_attr:
                    route_owner._select_experts = prior_instance_attr
                else:
                    delattr(route_owner, "_select_experts")

    def pair(index, *, capture, timed):
        nonlocal verified_fused_outputs, verified_fused_state
        order = ("original", "fused") if index % 2 == 0 else ("fused", "original")
        results = {mode: run_once(mode, capture=capture, timed=timed) for mode in order}
        error = None
        try:
            if capture:
                _assert_pair(results["original"][0], results["fused"][0])
                _assert_mla_state(results["original"][1], results["fused"][1])
                _assert_routes(results["original"][2], results["fused"][2], expected_rows, results["original"][3])
                verified_fused_outputs = results["fused"][0]
                verified_fused_state = results["fused"][1]
            elif fp32_ref_applied:
                _assert_pair(verified_fused_outputs, results["fused"][0])
                _assert_mla_state(verified_fused_state, results["fused"][1])
                _assert_pair(results["original"][0], results["fused"][0], hidden_cosine_min=0.995)
                _assert_mla_state(results["original"][1], results["fused"][1])
            else:
                _assert_pair(results["original"][0], results["fused"][0])
                _assert_mla_state(results["original"][1], results["fused"][1])
        except Exception as exc:
            error = exc
        _agree(error, control_device, control_group, "live MLA layer paired output/state/route comparison")
        if error is not None:
            raise error

    try:
        pair(0, capture=True, timed=False)
        for i in range(warmup + samples):
            pair(i, capture=False, timed=i >= warmup)
        records = [None] * world
        dist.all_gather_object(records, stats, group=control_group)
        summary = _summary(records, world, samples)
        return {
            "status": "PAIRED_LIVE_LAYER_PASS",
            "layer": layer.layer_idx,
            "layer_kind": "mla",
            "rows": expected_rows,
            "rank": rank,
            "world_size": world,
            "tp_size": tp_size,
            "dp_size": world // tp_size if world % tp_size == 0 else 1,
            "warmup": warmup,
            "samples": samples,
            "device_consumer_snapshot": True,
            "fp32_reference_allreduce": bool(fp32_ref_applied),
            "summary": summary,
            "rank_records": records,
            "measurement_note": (
                "NPU event stream interval may contain host gaps; max of rank-local times is not cross-rank "
                "global wall; consumer visibility is caller-attested; route IDs checked on separate untimed "
                "real-path pair; inputs and active MLA KV/KPool/tail slots restored before each replay; "
                "real cache not advanced by replay"
            ),
        }
    finally:
        layer._megakernel_stats.clear()
        layer._megakernel_stats.update(original_stats)
        cache_snap.restore()
        if has_moe_layer_index:
            forward_context.moe_layer_index = saved_moe_layer_index
