# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""0-ULP TP-sharded local argmax fast path for all-greedy decode steps.

Eliminates full-vocab ``ParallelLMHead`` AllGather (e.g., 19.5 MB BF16 at
``bs=64, vocab=152064``) and full-vocab eager sampling when all requests in a
step are pure greedy (``temperature == 0.0``) with no logprobs, penalties,
logit bias, bad words, or structured-output grammar bitmask active.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.distributed as dist

# Maximum vocab size representable losslessly as an exact IEEE-754 FP32 integer.
_MAX_EXACT_FP32_VOCAB = 1 << 24


def can_use_tp_local_greedy_sample(
    *,
    model: Any,
    sampler: Any,
    input_batch: Any,
    grammar_output: Any,
    tp_size: int,
    vocab_size: int,
) -> bool:
    """Return True iff the batch is eligible for bit-exact TP local argmax."""
    if tp_size <= 1 or vocab_size <= 0 or vocab_size > _MAX_EXACT_FP32_VOCAB:
        return False
    if not callable(getattr(model, "compute_logits_local", None)):
        return False
    if grammar_output is not None or sampler is None:
        return False
    if getattr(input_batch, "num_draft_tokens", 0) != 0:
        return False
    num_reqs = int(getattr(input_batch, "num_reqs", 0))
    logits_indices = getattr(input_batch, "logits_indices", None)
    if num_reqs <= 0 or logits_indices is None or int(logits_indices.shape[0]) != num_reqs:
        return False
    if getattr(sampler, "compute_nans", False):
        return False
    if getattr(sampler, "return_sampling_mask", False):
        return False
    if getattr(sampler, "trace_replay_state", None) is not None:
        return False
    idx_mapping_np = getattr(input_batch, "idx_mapping_np", None)
    if idx_mapping_np is None or len(idx_mapping_np) != num_reqs:
        return False
    sampling_states = getattr(sampler, "sampling_states", None)
    if sampling_states is None:
        return False
    temp_np = getattr(getattr(sampling_states, "temperature", None), "np", None)
    if temp_np is None or not bool(np.all(temp_np[idx_mapping_np] == 0.0)):
        return False
    needs_lp = getattr(sampler, "needs_logits_processing", None)
    if needs_lp is None or bool(np.any(needs_lp[idx_mapping_np])):
        return False
    get_lp_dims = getattr(sampler, "get_logprobs_dims", None)
    return callable(get_lp_dims) and get_lp_dims(idx_mapping_np) is None


def _all_gather_pairs(local_pair: torch.Tensor, tp_group: Any, tp_size: int) -> torch.Tensor:
    """All-gather ``[bs, 2]`` FP32 pairs across TP ranks into ``[tp_size, bs, 2]``."""
    bs = int(local_pair.shape[0])
    pg = getattr(tp_group, "device_group", tp_group)
    if isinstance(pg, dist.ProcessGroup):
        gathered = torch.empty((tp_size, bs, 2), dtype=torch.float32, device=local_pair.device)
        dist.all_gather_into_tensor(gathered.view(tp_size * bs, 2), local_pair, group=pg)
        return gathered
    all_gather_fn = getattr(tp_group, "all_gather", None)
    if callable(all_gather_fn):
        return all_gather_fn(local_pair.unsqueeze(0), dim=0)
    raise TypeError(f"unsupported tp_group type for TP local greedy all_gather: {type(tp_group)!r}")


def tp_local_greedy_argmax(
    local_logits: torch.Tensor,
    *,
    tp_rank: int,
    tp_size: int,
    vocab_size: int,
    tp_group: Any,
) -> torch.Tensor:
    """Compute bit-exact 0-ULP global argmax from TP-sharded local logits.

    Each rank computes its local ``(max_val, global_idx)`` over valid vocab
    columns (masking any vocab padding beyond ``vocab_size``), gathers only a
    tiny ``[tp_size, bs, 2]`` FP32 tensor (512 B/rank at ``bs=64``), and breaks
    cross-rank ties deterministically in favor of the lowest global token index.
    """
    if local_logits.ndim != 2:
        raise ValueError(f"expected 2D local_logits [bs, shard_vocab], got {tuple(local_logits.shape)}")
    if tp_size < 1 or not 0 <= tp_rank < tp_size:
        raise ValueError(f"invalid TP coordinates tp_rank={tp_rank}, tp_size={tp_size}")
    if vocab_size <= 0 or vocab_size > _MAX_EXACT_FP32_VOCAB:
        raise ValueError(f"vocab_size={vocab_size} outside lossless FP32 index range 1..{_MAX_EXACT_FP32_VOCAB}")

    bs, shard_size = int(local_logits.shape[0]), int(local_logits.shape[1])
    if bs == 0:
        return torch.empty((0,), dtype=torch.int64, device=local_logits.device)

    start_idx = tp_rank * shard_size
    valid_local = max(0, min(shard_size, vocab_size - start_idx))
    if valid_local == 0:
        local_max = torch.full((bs,), float("-inf"), dtype=torch.float32, device=local_logits.device)
        global_idx = torch.zeros((bs,), dtype=torch.float32, device=local_logits.device)
    else:
        valid_logits = local_logits if valid_local == shard_size else local_logits[:, :valid_local]
        vals_local, idx_local = valid_logits.max(dim=-1)
        local_max = vals_local.to(torch.float32)
        global_idx = (idx_local.to(torch.int64) + start_idx).to(torch.float32)

    local_pair = torch.stack((local_max, global_idx), dim=-1).contiguous()
    gathered = _all_gather_pairs(local_pair, tp_group, tp_size)
    vals = gathered[:, :, 0]
    idxs = gathered[:, :, 1]

    max_vals = vals.max(dim=0, keepdim=True).values
    is_max = vals == max_vals
    rank_ids = torch.arange(tp_size, device=vals.device, dtype=torch.int64).unsqueeze(1)
    # Because global token indices strictly increase with tp_rank, selecting the
    # minimum rank achieving max_vals guarantees exact lowest-global-index ties.
    best_rank = torch.where(is_max, rank_ids, tp_size).min(dim=0).values.clamp(max=tp_size - 1)
    row_ids = torch.arange(bs, device=vals.device, dtype=torch.int64)
    return idxs[best_rank, row_ids].to(torch.int64)
