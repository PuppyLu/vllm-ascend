import os
from collections.abc import Callable

import torch
import torch_npu
from vllm.v1.sample.ops.topk_topp_sampler import apply_top_k_top_p_pytorch

from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.ops.triton.sample.categorical_sample import (
    _FAST_TOPP_SPARSE_ATTR,
    compute_row_softmax_stats,
)

_FAST_TOPP_K_DEFAULT = 128
# Safety margin so boundary rows within FP32 rounding of top_p take the exact full-vocab fallback.
_FAST_TOPP_MASS_EPS = 1e-5


def _safe_tensor_version(tensor: torch.Tensor) -> int:
    if tensor.is_inference():
        return -1
    try:
        return int(tensor._version)
    except RuntimeError:
        return -1


def is_fast_topp_128_enabled() -> bool:
    """Env gate (default 1) for exact Top-128 nucleus short-circuit sampling."""
    return os.environ.get("VLLM_ASCEND_FAST_TOPP_128", "1").strip().lower() not in ("0", "false", "no", "off")


def _as_1d_row_tensor(
    val: torch.Tensor | int | float | None,
    batch_size: int,
    *,
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor | None:
    if val is None:
        return None
    if isinstance(val, torch.Tensor):
        t = val.to(device=device, dtype=dtype)
        if t.ndim == 0:
            return t.expand(batch_size)
        return t.reshape(batch_size)
    return torch.full((batch_size,), val, dtype=dtype, device=device)


def apply_top_k_top_p_fast_128(
    logits: torch.Tensor,
    k: torch.Tensor | int | None,
    p: torch.Tensor | float | None,
    *,
    fallback_fn: Callable[[torch.Tensor, torch.Tensor | None, torch.Tensor | None], torch.Tensor],
    top_k_fast: int = _FAST_TOPP_K_DEFAULT,
    mass_eps: float = _FAST_TOPP_MASS_EPS,
) -> torch.Tensor:
    """Exact Top-128 nucleus (``top_p``) short-circuit with zero distribution approximation.

    Computes exact per-row ``(max, Z_row)`` over the entire vocabulary (40 AIVs on NPU)
    plus exact Top-``top_k_fast`` ``(vals, ids)``. For every row where
    ``sum_{j<=top_k_fast} exp(s_j - m) >= (p + eps) * Z_row`` (or active ``k <= top_k_fast``),
    the exact nucleus support is mathematically guaranteed to lie inside Top-``top_k_fast``;
    any remaining rows fall back cleanly to ``fallback_fn``. When all rows short-circuit,
    attaches the compact ``[B, top_k_fast]`` sparse candidate view onto the returned tensor
    so ``categorical_sample`` skips scanning the full vocabulary.
    """
    if k is None and p is None:
        return logits
    if p is None or logits.ndim != 2:
        return fallback_fn(logits, k, p)  # type: ignore[arg-type]
    batch_size, vocab_size = int(logits.shape[0]), int(logits.shape[1])
    if batch_size == 0 or vocab_size <= top_k_fast:
        return fallback_fn(logits, k, p)  # type: ignore[arg-type]
    if isinstance(p, (int, float)) and p >= 1.0 and (k is None or (isinstance(k, int) and (k <= 0 or k >= vocab_size))):
        return logits

    device = logits.device
    p_row = _as_1d_row_tensor(p, batch_size, dtype=torch.float32, device=device)
    assert p_row is not None
    k_row = _as_1d_row_tensor(k, batch_size, dtype=torch.int64, device=device)

    # Exact full-vocab online-softmax normalizer (40 AIVs on NPU) + exact global Top-K.
    row_max, row_z = compute_row_softmax_stats(logits)
    top_vals, top_ids = torch.topk(logits, k=top_k_fast, dim=-1, largest=True, sorted=True)
    top_vals_f32 = top_vals.to(torch.float32)

    ranks = torch.arange(top_k_fast, device=device, dtype=torch.int64).unsqueeze(0)
    if k_row is not None:
        has_small_k = (k_row > 0) & (k_row <= top_k_fast)
        has_large_k = (k_row > top_k_fast) & (k_row < vocab_size)
        valid_k_mask = (~has_small_k.unsqueeze(1)) | (ranks < k_row.unsqueeze(1))
        eff_top_vals_f32 = torch.where(valid_k_mask, top_vals_f32, torch.full_like(top_vals_f32, float("-inf")))
        # When top_k <= top_k_fast, exact post-top-k softmax normalizer is sum over top_k.
        safe_max = torch.where(row_max > float("-inf"), row_max, torch.zeros_like(row_max)).unsqueeze(1)
        small_k_z = torch.where(
            valid_k_mask & (eff_top_vals_f32 > float("-inf")),
            torch.exp(eff_top_vals_f32 - safe_max),
            torch.zeros_like(eff_top_vals_f32),
        ).sum(dim=-1)
        row_z_eff = torch.where(has_small_k, small_k_z, row_z)
    else:
        has_small_k = torch.zeros(batch_size, dtype=torch.bool, device=device)
        has_large_k = torch.zeros(batch_size, dtype=torch.bool, device=device)
        valid_k_mask = torch.ones((batch_size, top_k_fast), dtype=torch.bool, device=device)
        eff_top_vals_f32 = top_vals_f32
        row_z_eff = row_z

    has_mass = (row_max > float("-inf")) & (row_z_eff > 0.0)
    safe_max_col = torch.where(has_mass, row_max, torch.zeros_like(row_max)).unsqueeze(1)
    safe_z_col = torch.where(has_mass, row_z_eff, torch.ones_like(row_z_eff)).unsqueeze(1)
    top_probs = torch.where(
        valid_k_mask & has_mass.unsqueeze(1) & (eff_top_vals_f32 > float("-inf")),
        torch.exp(eff_top_vals_f32 - safe_max_col) / safe_z_col,
        torch.zeros_like(eff_top_vals_f32),
    )
    top_cum = torch.cumsum(top_probs, dim=-1)
    top_mass = top_cum[:, -1]

    p_active = (p_row > 0.0) & (p_row < 1.0)
    # Rows with p >= 1.0 and no active top_k are mathematical no-ops; skip full-vocab sort fallback.
    row_noop = (p_row >= 1.0) & (~has_small_k) & (~has_large_k)
    # A row short-circuits iff top_k <= 128 OR (no top_k > 128 AND top_p < 1.0 AND top_128 mass covers p).
    hit = (~has_large_k) & has_mass & (has_small_k | (p_active & (top_mass >= (p_row + mass_eps))))
    miss = (~hit) & (~row_noop)

    # Single fused D2H transfer (avoids extra stream syncs vs separate .item() calls).
    all_noop, any_noop, any_hit, all_hit, any_miss = torch.stack(
        [row_noop.all(), row_noop.any(), hit.any(), hit.all(), miss.any()]
    ).tolist()

    if all_noop:
        return logits

    if not any_hit:
        if not any_noop:
            return fallback_fn(logits, k, p)  # type: ignore[arg-type]
        miss_idx = torch.nonzero(miss, as_tuple=False).squeeze(-1)
        miss_logits_in = torch.index_select(logits, 0, miss_idx)
        k_miss = torch.index_select(k, 0, miss_idx) if isinstance(k, torch.Tensor) and k.ndim > 0 else k
        p_miss = torch.index_select(p, 0, miss_idx) if isinstance(p, torch.Tensor) and p.ndim > 0 else p
        miss_logits_out = fallback_fn(miss_logits_in, k_miss, p_miss)  # type: ignore[arg-type]
        out = logits.clone()
        out.index_copy_(0, miss_idx, miss_logits_out.to(out.dtype))
        return out

    # Exact vLLM top_p inclusion rule (matches apply_top_k_top_p_pytorch):
    # keep rank j iff j == 0 or sum_{i < j} prob_i < p (and rank < k if top_k active).
    cum_excl = top_cum - top_probs
    keep_top_p = (ranks == 0) | (~p_active.unsqueeze(1)) | (cum_excl < p_row.unsqueeze(1))
    keep_mask = valid_k_mask & keep_top_p
    top_vals_kept = torch.where(keep_mask, top_vals, torch.full_like(top_vals, float("-inf")))

    if all_hit:
        out = torch.full_like(logits, float("-inf"))
        out.scatter_(1, top_ids, top_vals_kept)
        setattr(
            out,
            _FAST_TOPP_SPARSE_ATTR,
            {
                "ids": top_ids,
                "vals": top_vals_kept,
                "ptr": int(out.data_ptr()),
                "version": _safe_tensor_version(out),
                "shape": tuple(out.shape),
            },
        )
        return out

    # Mixed batch: keep no-op rows untouched, scatter exact hit rows, and delegate only miss rows.
    out = logits.clone()
    hit_idx = torch.nonzero(hit, as_tuple=False).squeeze(-1)
    hit_out = torch.full((int(hit_idx.numel()), vocab_size), float("-inf"), dtype=logits.dtype, device=device)
    hit_out.scatter_(1, torch.index_select(top_ids, 0, hit_idx), torch.index_select(top_vals_kept, 0, hit_idx))
    out.index_copy_(0, hit_idx, hit_out)

    if any_miss:
        miss_idx = torch.nonzero(miss, as_tuple=False).squeeze(-1)
        miss_logits_in = torch.index_select(logits, 0, miss_idx)
        k_miss = torch.index_select(k, 0, miss_idx) if isinstance(k, torch.Tensor) and k.ndim > 0 else k
        p_miss = torch.index_select(p, 0, miss_idx) if isinstance(p, torch.Tensor) and p.ndim > 0 else p
        miss_logits_out = fallback_fn(miss_logits_in, k_miss, p_miss)  # type: ignore[arg-type]
        out.index_copy_(0, miss_idx, miss_logits_out.to(out.dtype))
    return out


def _apply_top_k_top_p_npu(  # type: ignore[misc]
    logits: torch.Tensor,
    k: torch.Tensor | None,
    p: torch.Tensor | None,
    has_topp_only_rows: bool = True,
) -> torch.Tensor:
    # ``has_topp_only_rows`` only selects the split top-p Triton pipeline upstream;
    # the fused operator handles top-p-only rows natively.
    #
    # NOTE: TopKtopPSampleV2 takes ``(logits, p, k)`` with ``p`` whose dtype matches ``logits``;
    # it is absent on 310P.
    if k is None and p is None:
        return logits
    if is_fast_topp_128_enabled():
        return apply_top_k_top_p_fast_128(
            logits,
            k,
            p,
            fallback_fn=lambda x, kk, pp: torch_npu.npu_top_k_top_p(x, k=kk, p=pp),
        )
    return torch_npu.npu_top_k_top_p(logits, k=k, p=p)


def _apply_top_k_top_p_pytorch(
    logits: torch.Tensor,
    k: torch.Tensor | None,
    p: torch.Tensor | None,
    has_topp_only_rows: bool = True,
) -> torch.Tensor:
    """Adapt the upstream reference implementation to the extra top-p flag."""
    return apply_top_k_top_p_pytorch(logits, k=k, p=p)


apply_top_k_top_p = (
    _apply_top_k_top_p_npu
    if get_current_hardware_profile().supports(HardwareCapability.NPU_TOP_K_TOP_P)
    else _apply_top_k_top_p_pytorch
)
