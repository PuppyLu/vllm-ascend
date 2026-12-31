# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""ABI definitions, validation, and staging utilities for LightningQwen4QsaMoe.

The tensor and attribute ordering matches ``lightning_qwen4_qsa_moe_def.cpp``
and ``qwen4_ext.cpp`` verbatim (47 inputs, 5 required outputs, 22 int attrs,
5 float attrs, 4 MC2 string attrs).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import torch

QWEN4_HIDDEN_SIZE = 2560
QWEN4_HC_STREAMS = 4
QWEN4_HC_LOWRANK = 320
QWEN4_NUM_Q_HEADS = 16
QWEN4_NUM_KV_HEADS = 2
QWEN4_HEAD_DIM = 256
QWEN4_ROTARY_DIM = 64
QWEN4_PAGE_SIZE = 128

QWEN4_INDEX_N_HEADS = 4
QWEN4_INDEX_KV_HEADS = 1
QWEN4_INDEX_HEAD_DIM = 128
QWEN4_INDEX_ROTARY_DIM = 64
QWEN4_COMPRESS_RATIO = 4
QWEN4_TOKEN_TOPK = 2048
QWEN4_BLOCK_TOPK = 512

QWEN4_NUM_ROUTED_EXPERTS = 128
QWEN4_TOP_K = 8
QWEN4_MOE_INTER_SIZE = 1024
QWEN4_SHARED_INTER_SIZE = 1024

QWEN4_VALID_TP_SIZES = (1, 2, 4, 8, 16)
QWEN4_VALID_HC_STREAMS = (1, 2, 4)
QWEN4_VALID_INDEXER_MODES = (0, 1, 2)
QWEN4_MAX_T1_ROWS = 64
QWEN4_MAX_TBATCH_ROWS = 256
QWEN4_STATUS_WORDS = 4

QWEN4_TILING_KEY_GENERAL = 20
QWEN4_TILING_KEY_COMPACT_T1 = 30
QWEN4_TILING_KEY_MTP_TBATCH = 31

_ALIGNMENT_BYTES = 512
_TAIL_BYTES = 512

# Exact 47 inputs (0..46) matching LightningQwen4QsaMoe OpDef.
QWEN4_INPUT_NAMES: tuple[str, ...] = (
    "x",  # 0 REQUIRED BF16 [M, C*H]
    "attn_hc_norm_weight",  # 1 REQUIRED BF16 [C*H or H]
    "attn_hc_down_weight",  # 2 OPTIONAL BF16 [r_hc, C*H]
    "attn_hc_up_weight",  # 3 OPTIONAL BF16 [C*H, r_hc]
    "attn_hc_inject_weight",  # 4 OPTIONAL BF16 [C, C*H]
    "ple_residual",  # 5 OPTIONAL BF16 [M, H]
    "q_weight",  # 6 REQUIRED INT8/BF16 [N_Q_loc*D, H]
    "q_scale",  # 7 OPTIONAL FP32/BF16 [N_Q_loc*D]
    "kv_weight",  # 8 REQUIRED INT8/BF16 [2*N_KV_loc*D, H]
    "kv_scale",  # 9 OPTIONAL FP32/BF16 [2*N_KV_loc*D]
    "attn_gate_weight",  # 10 OPTIONAL INT8/BF16 [N_Q_loc*D, H]
    "attn_gate_scale",  # 11 OPTIONAL FP32/BF16 [N_Q_loc*D]
    "q_norm_weight",  # 12 REQUIRED BF16 [D]
    "k_norm_weight",  # 13 REQUIRED BF16 [D]
    "cos_sin_cache",  # 14 REQUIRED FP32 [max_pos, R]
    "k_cache",  # 15 REQUIRED BF16 [num_blk, 128, N_KV_loc, D]
    "v_cache",  # 16 REQUIRED BF16 [num_blk, 128, N_KV_loc, D]
    "block_table",  # 17 REQUIRED INT32 [B, max_blk]
    "slot_mapping",  # 18 REQUIRED INT64 [M]
    "seq_lens",  # 19 REQUIRED INT32 [B]
    "positions",  # 20 REQUIRED INT32 [M]
    "o_weight",  # 21 REQUIRED INT8/BF16 [H, N_Q_loc*D]
    "o_scale",  # 22 OPTIONAL FP32/BF16 [H]
    "idx_qk_weight",  # 23 OPTIONAL BF16 [(N_idx+1)*D_idx, H]
    "idx_q_norm_weight",  # 24 OPTIONAL BF16 [D_idx]
    "idx_k_norm_weight",  # 25 OPTIONAL BF16 [D_idx]
    "idx_raw_k_cache",  # 26 OPTIONAL BF16 [num_raw, ring, 1, D_idx]
    "idx_raw_block_table",  # 27 OPTIONAL INT32 [B]
    "idx_compressed_k_cache",  # 28 OPTIONAL BF16 [num_blk, 32, 1, D_idx]
    "idx_compressed_slot_mapping",  # 29 OPTIONAL INT64 [M]
    "selected_blocks_in",  # 30 OPTIONAL INT32 [M, block_topk]
    "ffn_hc_norm_weight",  # 31 REQUIRED BF16 [C*H or H]
    "ffn_hc_down_weight",  # 32 OPTIONAL BF16 [r_hc, C*H]
    "ffn_hc_up_weight",  # 33 OPTIONAL BF16 [C*H, r_hc]
    "ffn_hc_inject_weight",  # 34 OPTIONAL BF16 [C, C*H]
    "router_weight",  # 35 REQUIRED BF16 [E, H]
    "router_bias",  # 36 OPTIONAL FP32 [E]
    "shared_gate_up_weight",  # 37 OPTIONAL INT8/BF16 [2*d_sh_loc, H]
    "shared_gate_up_scale",  # 38 OPTIONAL FP32 [2*d_sh_loc]
    "shared_down_weight",  # 39 OPTIONAL INT8/BF16 [H, d_sh_loc]
    "shared_down_scale",  # 40 OPTIONAL FP32/BF16 [H]
    "shared_expert_gate_weight",  # 41 OPTIONAL BF16 [1, H]
    "routed_gate_up_weight",  # 42 REQUIRED INT8/BF16 [E_loc, 2*d_ff_loc, H] ND/NZ
    "routed_gate_up_scale",  # 43 OPTIONAL FP32 [E_loc, 2*d_ff_loc]
    "routed_down_weight",  # 44 REQUIRED INT8/BF16 [E_loc, H, d_ff_loc] ND/NZ
    "routed_down_scale",  # 45 OPTIONAL FP32/BF16 [E_loc, H]
    "row_valid",  # 46 OPTIONAL INT32 [M]
)

QWEN4_OPTIONAL_INPUT_NAMES: frozenset[str] = frozenset(
    (
        "attn_hc_down_weight",
        "attn_hc_up_weight",
        "attn_hc_inject_weight",
        "ple_residual",
        "q_scale",
        "kv_scale",
        "attn_gate_weight",
        "attn_gate_scale",
        "o_scale",
        "idx_qk_weight",
        "idx_q_norm_weight",
        "idx_k_norm_weight",
        "idx_raw_k_cache",
        "idx_raw_block_table",
        "idx_compressed_k_cache",
        "idx_compressed_slot_mapping",
        "selected_blocks_in",
        "ffn_hc_down_weight",
        "ffn_hc_up_weight",
        "ffn_hc_inject_weight",
        "router_bias",
        "shared_gate_up_weight",
        "shared_gate_up_scale",
        "shared_down_weight",
        "shared_down_scale",
        "shared_expert_gate_weight",
        "routed_gate_up_scale",
        "routed_down_scale",
        "row_valid",
    )
)

QWEN4_REQUIRED_INPUT_NAMES: frozenset[str] = frozenset(QWEN4_INPUT_NAMES) - QWEN4_OPTIONAL_INPUT_NAMES

_INDEXER_MODE1_REQUIRED: frozenset[str] = frozenset(
    (
        "idx_qk_weight",
        "idx_q_norm_weight",
        "idx_k_norm_weight",
        "idx_raw_k_cache",
        "idx_raw_block_table",
        "idx_compressed_k_cache",
        "idx_compressed_slot_mapping",
    )
)

# Exact 5 REQUIRED outputs (0..4) matching LightningQwen4QsaMoe OpDef.
QWEN4_OUTPUT_NAMES: tuple[str, ...] = (
    "y",  # 0 REQUIRED BF16 [M, C*H]
    "selected_blocks_out",  # 1 REQUIRED INT32 [M, block_topk]
    "route_ids",  # 2 REQUIRED INT32 [M, top_k]
    "route_weights",  # 3 REQUIRED FP32 [M, top_k]
    "status_out",  # 4 REQUIRED INT32 [4]
)

# Exact 22 integer attrs (0..21) matching LightningQwen4QsaMoe OpDef.
QWEN4_INT_ATTR_NAMES: tuple[str, ...] = (
    "hc_streams",
    "hc_lowrank",
    "indexer_mode",
    "num_local_q_heads",
    "num_local_kv_heads",
    "head_dim",
    "rotary_dim",
    "index_n_heads",
    "index_head_dim",
    "compress_ratio",
    "block_topk",
    "num_routed_experts",
    "top_k",
    "router_mode",
    "norm_topk_prob",
    "moe_mode",
    "tokens_per_req",
    "reduce_attn_tp",
    "tp_world_size",
    "tp_rank",
    "ep_world_size",
    "ep_rank",
)

# Exact 5 float attrs (22..26) matching LightningQwen4QsaMoe OpDef.
QWEN4_FLOAT_ATTR_NAMES: tuple[str, ...] = (
    "rms_norm_eps",
    "qk_norm_eps",
    "softmax_scale",
    "routed_scaling_factor",
    "swiglu_limit",
)

# Exact 4 MC2 string attrs (27..30) matching LightningQwen4QsaMoe OpDef.
QWEN4_MC2_STRING_ATTR_NAMES: tuple[str, ...] = (
    "tp_group",
    "ep_group",
    "tp_algorithm",
    "ep_algorithm",
)

STATUS_CODE_NAMES: Mapping[int, str] = {
    0: "OK",
    1: "COMM_ERROR",
    -1: "NOT_WRITTEN",
}


def validate_qwen4_tp_world_size(
    tp_world_size: int,
    *,
    num_q_heads: int = QWEN4_NUM_Q_HEADS,
    moe_inter_size: int = QWEN4_MOE_INTER_SIZE,
    moe_mode: int = 1,
) -> None:
    """Validate Qwen4 TP world size against query-head and Routed-TP MoE divisibility."""
    if isinstance(tp_world_size, bool) or not isinstance(tp_world_size, int):
        raise ValueError(f"tp_world_size must be an int, got {tp_world_size!r}")
    if tp_world_size not in QWEN4_VALID_TP_SIZES:
        raise ValueError(f"Unsupported Qwen4 tp_world_size={tp_world_size}: expected one of {QWEN4_VALID_TP_SIZES}")
    if num_q_heads % tp_world_size != 0:
        raise ValueError(f"num_q_heads={num_q_heads} must be divisible by tp_world_size={tp_world_size}")
    if moe_mode == 1 and moe_inter_size % tp_world_size != 0:
        raise ValueError(
            f"Routed-TP moe_inter_size={moe_inter_size} must be divisible by tp_world_size={tp_world_size}"
        )


@dataclass(frozen=True)
class Qwen4LocalDims:
    """Per-rank attention and MoE dimensions derived from TP/EP topology."""

    num_local_q_heads: int
    num_local_kv_heads: int
    kv_head_start: int
    kv_head_end: int
    shared_inter_local: int
    moe_inter_local: int
    num_local_experts: int


def qwen4_local_dims(
    tp_world_size: int,
    *,
    tp_rank: int = 0,
    ep_world_size: int = 1,
    moe_mode: int = 1,
    num_q_heads: int = QWEN4_NUM_Q_HEADS,
    num_kv_heads: int = QWEN4_NUM_KV_HEADS,
    num_routed_experts: int = QWEN4_NUM_ROUTED_EXPERTS,
    shared_inter_size: int = QWEN4_SHARED_INTER_SIZE,
    moe_inter_size: int = QWEN4_MOE_INTER_SIZE,
) -> Qwen4LocalDims:
    """Compute local Q/KV head counts, KV head slice, and MoE shard widths."""
    if moe_mode not in (0, 1):
        raise ValueError(f"moe_mode must be 0 (EP) or 1 (Routed-TP), got {moe_mode!r}")
    validate_qwen4_tp_world_size(
        tp_world_size,
        num_q_heads=num_q_heads,
        moe_inter_size=moe_inter_size,
        moe_mode=moe_mode,
    )
    if isinstance(tp_rank, bool) or not isinstance(tp_rank, int) or not 0 <= tp_rank < tp_world_size:
        raise ValueError(f"tp_rank must be in [0, {tp_world_size}), got {tp_rank!r}")
    if isinstance(ep_world_size, bool) or not isinstance(ep_world_size, int) or ep_world_size < 1:
        raise ValueError(f"ep_world_size must be >= 1, got {ep_world_size!r}")

    local_q = num_q_heads // tp_world_size
    if tp_world_size <= num_kv_heads:
        local_kv = num_kv_heads // tp_world_size
        kv_start = tp_rank * local_kv
        kv_end = kv_start + local_kv
    else:
        # TP4 / TP8 / TP16 replicate each global KV head across tp_world_size // num_kv_heads ranks.
        local_kv = 1
        ranks_per_kv = tp_world_size // num_kv_heads
        kv_start = tp_rank // ranks_per_kv
        kv_end = kv_start + 1

    if shared_inter_size > 0 and shared_inter_size % tp_world_size != 0:
        raise ValueError(f"shared_inter_size={shared_inter_size} must be divisible by tp_world_size={tp_world_size}")
    shared_inter_local = shared_inter_size // tp_world_size if shared_inter_size > 0 else 0

    if moe_mode == 1:
        moe_inter_local = moe_inter_size // tp_world_size
        num_local_experts = num_routed_experts
    else:
        if num_routed_experts % ep_world_size != 0:
            raise ValueError(
                f"EP mode requires ep_world_size={ep_world_size} to divide num_routed_experts={num_routed_experts}"
            )
        moe_inter_local = moe_inter_size
        num_local_experts = num_routed_experts // ep_world_size

    return Qwen4LocalDims(
        num_local_q_heads=local_q,
        num_local_kv_heads=local_kv,
        kv_head_start=kv_start,
        kv_head_end=kv_end,
        shared_inter_local=shared_inter_local,
        moe_inter_local=moe_inter_local,
        num_local_experts=num_local_experts,
    )


@dataclass(frozen=True)
class Qwen4LayerAttrs:
    """Complete 31-attribute payload for a single LightningQwen4QsaMoe invocation."""

    # 22 int attrs (exact OpDef order)
    hc_streams: int = QWEN4_HC_STREAMS
    hc_lowrank: int = QWEN4_HC_LOWRANK
    indexer_mode: int = 1
    num_local_q_heads: int = 8
    num_local_kv_heads: int = 1
    head_dim: int = QWEN4_HEAD_DIM
    rotary_dim: int = QWEN4_ROTARY_DIM
    index_n_heads: int = QWEN4_INDEX_N_HEADS
    index_head_dim: int = QWEN4_INDEX_HEAD_DIM
    compress_ratio: int = QWEN4_COMPRESS_RATIO
    block_topk: int = QWEN4_BLOCK_TOPK
    num_routed_experts: int = QWEN4_NUM_ROUTED_EXPERTS
    top_k: int = QWEN4_TOP_K
    router_mode: int = 0
    norm_topk_prob: int = 1
    moe_mode: int = 1
    tokens_per_req: int = 1
    reduce_attn_tp: int = 1
    tp_world_size: int = 2
    tp_rank: int = 0
    ep_world_size: int = 2
    ep_rank: int = 0
    # 5 float attrs (exact OpDef order)
    rms_norm_eps: float = 1e-6
    qk_norm_eps: float = 1e-6
    softmax_scale: float = 0.0625
    routed_scaling_factor: float = 1.0
    swiglu_limit: float = 0.0
    # 4 MC2 string attrs (exact OpDef order)
    tp_group: str = ""
    ep_group: str = ""
    tp_algorithm: str = "AlltoAll=level0:fullmesh;level1:pairwise"
    ep_algorithm: str = "AlltoAll=level0:fullmesh;level1:pairwise"

    def validate(self) -> None:
        if self.tp_world_size not in QWEN4_VALID_TP_SIZES:
            raise ValueError(f"invalid tp_world_size={self.tp_world_size}; expected {QWEN4_VALID_TP_SIZES}")
        if not 0 <= self.tp_rank < self.tp_world_size:
            raise ValueError(f"tp_rank={self.tp_rank} out of range [0, {self.tp_world_size})")
        if self.hc_streams not in QWEN4_VALID_HC_STREAMS:
            raise ValueError(f"hc_streams must be one of {QWEN4_VALID_HC_STREAMS}, got {self.hc_streams}")
        if self.hc_streams > 1 and self.hc_lowrank <= 0:
            raise ValueError(f"hc_lowrank must be positive when hc_streams={self.hc_streams}, got {self.hc_lowrank}")
        if self.hc_streams == 1 and self.hc_lowrank < 0:
            raise ValueError(f"hc_lowrank must be >= 0, got {self.hc_lowrank}")
        if self.indexer_mode not in QWEN4_VALID_INDEXER_MODES:
            raise ValueError(f"indexer_mode must be one of {QWEN4_VALID_INDEXER_MODES}, got {self.indexer_mode}")
        if self.num_local_q_heads <= 0 or self.num_local_kv_heads <= 0:
            raise ValueError("num_local_q_heads and num_local_kv_heads must be positive")
        if self.num_local_q_heads % self.num_local_kv_heads != 0:
            raise ValueError(
                f"num_local_q_heads={self.num_local_q_heads} must be divisible by "
                f"num_local_kv_heads={self.num_local_kv_heads}"
            )
        if self.head_dim <= 0 or self.head_dim % 32 != 0 or self.head_dim > 256:
            raise ValueError(f"invalid head_dim={self.head_dim}")
        if self.rotary_dim < 0 or self.rotary_dim > self.head_dim or self.rotary_dim % 16 != 0:
            raise ValueError(f"invalid rotary_dim={self.rotary_dim} for head_dim={self.head_dim}")
        if self.index_n_heads <= 0 or self.index_head_dim <= 0 or self.index_head_dim % 16 != 0:
            raise ValueError(f"invalid indexer dims n_heads={self.index_n_heads}, head_dim={self.index_head_dim}")
        if self.compress_ratio <= 0 or QWEN4_PAGE_SIZE % self.compress_ratio != 0:
            raise ValueError(f"compress_ratio={self.compress_ratio} must divide page_size={QWEN4_PAGE_SIZE}")
        if self.block_topk <= 0:
            raise ValueError(f"block_topk must be positive, got {self.block_topk}")
        if self.num_routed_experts <= 0 or self.num_routed_experts % 16 != 0:
            raise ValueError(f"invalid num_routed_experts={self.num_routed_experts}")
        if not 1 <= self.top_k <= self.num_routed_experts:
            raise ValueError(f"invalid top_k={self.top_k} for num_routed_experts={self.num_routed_experts}")
        if self.router_mode not in (0, 1):
            raise ValueError(f"router_mode must be 0 (softmax) or 1 (sigmoid+bias), got {self.router_mode}")
        if self.norm_topk_prob not in (0, 1):
            raise ValueError(f"norm_topk_prob must be 0 or 1, got {self.norm_topk_prob}")
        if self.moe_mode not in (0, 1):
            raise ValueError(f"moe_mode must be 0 (EP) or 1 (Routed-TP), got {self.moe_mode}")
        if self.tokens_per_req < 1:
            raise ValueError(f"tokens_per_req must be >= 1, got {self.tokens_per_req}")
        if self.reduce_attn_tp not in (0, 1):
            raise ValueError(f"reduce_attn_tp must be 0 or 1, got {self.reduce_attn_tp}")
        if self.ep_world_size < 1 or not 0 <= self.ep_rank < self.ep_world_size:
            raise ValueError(f"invalid ep_rank={self.ep_rank} for ep_world_size={self.ep_world_size}")
        if self.rms_norm_eps <= 0.0 or self.qk_norm_eps <= 0.0 or self.softmax_scale <= 0.0:
            raise ValueError("rms_norm_eps, qk_norm_eps, and softmax_scale must be positive")
        if self.swiglu_limit < 0.0:
            raise ValueError(f"swiglu_limit must be >= 0.0, got {self.swiglu_limit}")

    def to_int_attrs(self) -> list[int]:
        """Serialize the 22 integer attributes in exact OpDef order."""
        self.validate()
        return [int(getattr(self, name)) for name in QWEN4_INT_ATTR_NAMES]

    def to_float_attrs(self) -> list[float]:
        """Serialize the 5 float attributes in exact OpDef order."""
        self.validate()
        return [float(getattr(self, name)) for name in QWEN4_FLOAT_ATTR_NAMES]

    def to_mc2_strings(self) -> tuple[str, str, str, str]:
        """Serialize the 4 MC2 string attributes in exact OpDef order."""
        return (self.tp_group, self.ep_group, self.tp_algorithm, self.ep_algorithm)

    def select_tiling_key(self, rows: int, *, exp_int8: bool = True) -> int:
        """Mirror host tiling key selection from lightning_qwen4_qsa_moe_tiling.cpp."""
        if rows <= 0 or rows > QWEN4_MAX_TBATCH_ROWS or rows % self.tokens_per_req != 0:
            raise ValueError(
                f"rows={rows} must be in [1, {QWEN4_MAX_TBATCH_ROWS}] and divisible by "
                f"tokens_per_req={self.tokens_per_req}"
            )
        if self.tokens_per_req > 1:
            return QWEN4_TILING_KEY_MTP_TBATCH
        if rows <= QWEN4_MAX_T1_ROWS and self.moe_mode == 1 and exp_int8:
            return QWEN4_TILING_KEY_COMPACT_T1
        return QWEN4_TILING_KEY_GENERAL


def aligned_empty(shape: Sequence[int], dtype: torch.dtype, device: torch.device | str) -> torch.Tensor:
    """Allocate a contiguous tensor aligned to 512 bytes with a 512-byte tail guard."""
    dims = tuple(shape)
    if not dims or any(isinstance(d, bool) or not isinstance(d, int) or d <= 0 for d in dims):
        raise ValueError(f"aligned_empty dimensions must be positive ints, got {dims!r}")
    element_bytes = torch.empty((), dtype=dtype).element_size()
    if _ALIGNMENT_BYTES % element_bytes != 0:
        raise ValueError(f"dtype {dtype} element size {element_bytes} incompatible with 512B alignment")
    count = math.prod(dims)
    reserve = (_ALIGNMENT_BYTES + _TAIL_BYTES) // element_bytes
    storage = torch.empty(count + reserve, dtype=dtype, device=device)
    delta = (-storage.data_ptr()) % _ALIGNMENT_BYTES
    if delta % element_bytes != 0:
        raise RuntimeError("allocator returned unaligned base address")
    first = delta // element_bytes
    return storage.narrow(0, first, count).view(dims)


def aligned_copy(tensor: torch.Tensor) -> torch.Tensor:
    """Copy a tensor into an independently owned 512B-aligned contiguous buffer."""
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"aligned_copy expects a torch.Tensor, got {type(tensor).__name__}")
    result = aligned_empty(tuple(tensor.shape), tensor.dtype, tensor.device)
    result.copy_(tensor)
    return result


def pack_qwen4_inputs(
    mapping: Mapping[str, torch.Tensor | None],
    *,
    hc_streams: int = QWEN4_HC_STREAMS,
    indexer_mode: int = 1,
) -> list[torch.Tensor | None]:
    """Validate and order the 47 inputs for LightningQwen4QsaMoe."""
    if hc_streams not in QWEN4_VALID_HC_STREAMS:
        raise ValueError(f"hc_streams must be one of {QWEN4_VALID_HC_STREAMS}, got {hc_streams}")
    if indexer_mode not in QWEN4_VALID_INDEXER_MODES:
        raise ValueError(f"indexer_mode must be one of {QWEN4_VALID_INDEXER_MODES}, got {indexer_mode}")
    unknown = set(mapping.keys()) - set(QWEN4_INPUT_NAMES)
    if unknown:
        raise ValueError(f"unknown LightningQwen4QsaMoe input keys: {sorted(unknown)}")

    # Conditional presence checks for HC multi-stream and Lightning Indexer modes.
    if indexer_mode == 1:
        missing_idx = [k for k in sorted(_INDEXER_MODE1_REQUIRED) if mapping.get(k) is None]
        if missing_idx:
            raise ValueError(f"indexer_mode=1 requires indexer inputs: {missing_idx}")
    elif indexer_mode == 2 and mapping.get("selected_blocks_in") is None:
        raise ValueError("indexer_mode=2 (MTP skip_topk reuse) requires selected_blocks_in")

    if hc_streams > 1:
        for group_prefix in ("attn_hc", "ffn_hc"):
            group_keys = (f"{group_prefix}_down_weight", f"{group_prefix}_up_weight", f"{group_prefix}_inject_weight")
            present = [mapping.get(k) is not None for k in group_keys]
            if any(present) and not all(present):
                raise ValueError(f"{group_prefix} weights must be provided together: {group_keys}")

    # Shared expert gate_up and down must be paired when present.
    has_sh_up = mapping.get("shared_gate_up_weight") is not None
    has_sh_dn = mapping.get("shared_down_weight") is not None
    if has_sh_up != has_sh_dn:
        raise ValueError("shared_gate_up_weight and shared_down_weight must both be provided or both None")

    packed: list[torch.Tensor | None] = []
    for name in QWEN4_INPUT_NAMES:
        tensor = mapping.get(name)
        if tensor is None:
            if name in QWEN4_REQUIRED_INPUT_NAMES:
                raise ValueError(f"missing required LightningQwen4QsaMoe input: {name}")
            packed.append(None)
            continue
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"LightningQwen4QsaMoe input {name} must be a torch.Tensor or None")
        if not tensor.is_contiguous():
            raise ValueError(f"LightningQwen4QsaMoe input {name} must be contiguous")
        packed.append(tensor)

    if len(packed) != len(QWEN4_INPUT_NAMES):
        raise AssertionError("packed input length mismatch")
    return packed


def pack_qwen4_outputs(
    mapping: Mapping[str, torch.Tensor | None],
    *,
    rows: int,
    hidden_size: int = QWEN4_HIDDEN_SIZE,
    hc_streams: int = QWEN4_HC_STREAMS,
    block_topk: int = QWEN4_BLOCK_TOPK,
    top_k: int = QWEN4_TOP_K,
) -> list[torch.Tensor]:
    """Validate and order the 5 REQUIRED outputs for LightningQwen4QsaMoe."""
    unknown = set(mapping.keys()) - set(QWEN4_OUTPUT_NAMES)
    if unknown:
        raise ValueError(f"unknown LightningQwen4QsaMoe output keys: {sorted(unknown)}")

    expected_y_shape = (rows, hc_streams * hidden_size)
    y = mapping.get("y")
    if (
        not isinstance(y, torch.Tensor)
        or tuple(y.shape) != expected_y_shape
        or y.dtype != torch.bfloat16
        or not y.is_contiguous()
    ):
        raise ValueError(f"output y must be contiguous BF16 {expected_y_shape}")

    selected_blocks_out = mapping.get("selected_blocks_out")
    if (
        not isinstance(selected_blocks_out, torch.Tensor)
        or tuple(selected_blocks_out.shape) != (rows, block_topk)
        or selected_blocks_out.dtype != torch.int32
        or not selected_blocks_out.is_contiguous()
    ):
        raise ValueError(f"output selected_blocks_out must be contiguous INT32 {(rows, block_topk)}")

    route_ids = mapping.get("route_ids")
    if (
        not isinstance(route_ids, torch.Tensor)
        or tuple(route_ids.shape) != (rows, top_k)
        or route_ids.dtype != torch.int32
        or not route_ids.is_contiguous()
    ):
        raise ValueError(f"output route_ids must be contiguous INT32 {(rows, top_k)}")

    route_weights = mapping.get("route_weights")
    if (
        not isinstance(route_weights, torch.Tensor)
        or tuple(route_weights.shape) != (rows, top_k)
        or route_weights.dtype != torch.float32
        or not route_weights.is_contiguous()
    ):
        raise ValueError(f"output route_weights must be contiguous FP32 {(rows, top_k)}")

    status_out = mapping.get("status_out")
    if (
        not isinstance(status_out, torch.Tensor)
        or status_out.ndim != 1
        or status_out.numel() < QWEN4_STATUS_WORDS
        or status_out.dtype != torch.int32
        or not status_out.is_contiguous()
    ):
        raise ValueError(f"output status_out must be contiguous 1D INT32 with >= {QWEN4_STATUS_WORDS} elements")

    return [y, selected_blocks_out, route_ids, route_weights, status_out]


@dataclass(frozen=True)
class Qwen4StatusDiagnostics:
    """Decoded 4-word status_out slab emitted by AIV0."""

    code: int
    active_rows: int
    num_groups: int
    tp_rank: int

    @property
    def ok(self) -> bool:
        return self.code == 0

    @property
    def code_name(self) -> str:
        return STATUS_CODE_NAMES.get(self.code, f"ERROR_{self.code}")

    @property
    def summary(self) -> str:
        return (
            f"status={self.code_name}({self.code}) "
            f"active_rows={self.active_rows} num_groups={self.num_groups} tp_rank={self.tp_rank}"
        )

    def raise_if_error(self, *, layer_idx: int | None = None) -> None:
        if self.ok:
            return
        prefix = f"layer={layer_idx} " if layer_idx is not None else ""
        raise RuntimeError(f"LightningQwen4QsaMoe kernel error ({prefix}{self.summary})")


def decode_qwen4_status(status_out: torch.Tensor | Sequence[int]) -> Qwen4StatusDiagnostics:
    """Decode the 4-word INT32 status_out diagnostics tensor."""
    if isinstance(status_out, torch.Tensor):
        if status_out.numel() < QWEN4_STATUS_WORDS:
            raise ValueError(f"status_out must have >= {QWEN4_STATUS_WORDS} elements, got {status_out.numel()}")
        words = [int(v) for v in status_out.detach().reshape(-1)[:QWEN4_STATUS_WORDS].cpu().tolist()]
    else:
        if len(status_out) < QWEN4_STATUS_WORDS:
            raise ValueError(f"status_out sequence must have >= {QWEN4_STATUS_WORDS} ints, got {len(status_out)}")
        words = [int(status_out[i]) for i in range(QWEN4_STATUS_WORDS)]
    return Qwen4StatusDiagnostics(
        code=words[0],
        active_rows=words[1],
        num_groups=words[2],
        tp_rank=words[3],
    )


def _normalize_positions_1d(positions: torch.Tensor) -> torch.Tensor:
    """Normalize 1D [M] or 2D MRoPE [3, M] positions to a 1D [M] tensor."""
    if positions.ndim == 1:
        return positions
    if positions.ndim == 2 and positions.shape[0] == 3:
        return positions[0]
    raise ValueError(f"positions must be 1D [M] or 2D MRoPE [3, M], got shape {tuple(positions.shape)}")


def stage_qwen4_pad_partial_metadata(
    *,
    block_table: torch.Tensor,
    slot_mapping: torch.Tensor,
    seq_lens: torch.Tensor,
    positions: torch.Tensor,
    active_reqs: int,
    padded_reqs: int,
    tokens_per_req: int = 1,
    max_blocks_per_req: int | None = None,
    idx_raw_block_table: torch.Tensor | None = None,
    idx_compressed_slot_mapping: torch.Tensor | None = None,
    selected_blocks_in: torch.Tensor | None = None,
    block_topk: int = QWEN4_BLOCK_TOPK,
    out_block_table: torch.Tensor | None = None,
    out_slot_mapping: torch.Tensor | None = None,
    out_seq_lens: torch.Tensor | None = None,
    out_positions: torch.Tensor | None = None,
    out_row_valid: torch.Tensor | None = None,
    out_idx_raw_block_table: torch.Tensor | None = None,
    out_idx_compressed_slot_mapping: torch.Tensor | None = None,
    out_selected_blocks_in: torch.Tensor | None = None,
) -> dict[str, torch.Tensor | None]:
    """Stage pad_partial metadata for T=1 (Key-30) or T>1 MTP verify (Key-31).

    Guarantees:
      - seq_lens is clamped to >= 1 across all padded request slots.
      - Inactive padded slot_mapping and idx_compressed_slot_mapping entries are -1
        so zero KV / compressed indexer cache slots are mutated.
      - row_valid is 1 for active token rows [0 .. active_reqs*T) and 0 for padded rows.
      - positions are clamped >= 0 on padded slots to keep cos_sin_cache lookup in-bounds.
      - selected_blocks_in padded tail rows are filled with -1.
    """
    if tokens_per_req < 1:
        raise ValueError(f"tokens_per_req must be >= 1, got {tokens_per_req}")
    if padded_reqs < 1 or not 0 <= active_reqs <= padded_reqs:
        raise ValueError(f"invalid active_reqs={active_reqs} for padded_reqs={padded_reqs}")
    padded_tokens = padded_reqs * tokens_per_req
    active_tokens = active_reqs * tokens_per_req
    if padded_tokens > QWEN4_MAX_TBATCH_ROWS:
        raise ValueError(
            f"padded_tokens={padded_tokens} (padded_reqs={padded_reqs} * T={tokens_per_req}) "
            f"exceeds QWEN4_MAX_TBATCH_ROWS={QWEN4_MAX_TBATCH_ROWS}"
        )

    device = block_table.device
    src_cols = int(block_table.shape[1]) if block_table.ndim == 2 else 1
    dst_cols = src_cols if max_blocks_per_req is None else int(max_blocks_per_req)
    if dst_cols < src_cols:
        raise ValueError(f"max_blocks_per_req={dst_cols} < source block_table cols={src_cols}")

    bt_buf = (
        out_block_table if out_block_table is not None else aligned_empty((padded_reqs, dst_cols), torch.int32, device)
    )
    sl_buf = out_slot_mapping if out_slot_mapping is not None else aligned_empty((padded_tokens,), torch.int64, device)
    sq_buf = out_seq_lens if out_seq_lens is not None else aligned_empty((padded_reqs,), torch.int32, device)
    pos_buf = out_positions if out_positions is not None else aligned_empty((padded_tokens,), torch.int32, device)
    rv_buf = out_row_valid if out_row_valid is not None else aligned_empty((padded_tokens,), torch.int32, device)

    raw_bt_buf: torch.Tensor | None = out_idx_raw_block_table
    if raw_bt_buf is None and idx_raw_block_table is not None:
        raw_bt_buf = aligned_empty((padded_reqs,), torch.int32, device)

    cmp_sl_buf: torch.Tensor | None = out_idx_compressed_slot_mapping
    if cmp_sl_buf is None and idx_compressed_slot_mapping is not None:
        cmp_sl_buf = aligned_empty((padded_tokens,), torch.int64, device)

    sel_in_buf: torch.Tensor | None = out_selected_blocks_in
    if sel_in_buf is None and selected_blocks_in is not None:
        sel_in_buf = aligned_empty((padded_tokens, block_topk), torch.int32, device)

    # Safe defaults for padded tail slots before copying active prefix.
    bt_buf.zero_()
    sl_buf.fill_(-1)
    sq_buf.fill_(1)
    pos_buf.zero_()
    rv_buf.zero_()
    if raw_bt_buf is not None:
        raw_bt_buf.zero_()
    if cmp_sl_buf is not None:
        cmp_sl_buf.fill_(-1)
    if sel_in_buf is not None:
        sel_in_buf.fill_(-1)

    if active_reqs > 0:
        pos_1d = _normalize_positions_1d(positions)
        if block_table.shape[0] < active_reqs:
            raise ValueError(f"block_table rows {block_table.shape[0]} < active_reqs {active_reqs}")
        if seq_lens.numel() < active_reqs:
            raise ValueError(f"seq_lens numel {seq_lens.numel()} < active_reqs {active_reqs}")
        if slot_mapping.numel() < active_tokens:
            raise ValueError(f"slot_mapping numel {slot_mapping.numel()} < active_tokens {active_tokens}")
        if pos_1d.numel() < active_tokens:
            raise ValueError(f"positions numel {pos_1d.numel()} < active_tokens {active_tokens}")

        bt_buf[:active_reqs, :src_cols].copy_(block_table[:active_reqs, :src_cols].to(torch.int32))
        sq_buf[:active_reqs].copy_(seq_lens[:active_reqs].to(torch.int32).clamp(min=1))
        sl_buf[:active_tokens].copy_(slot_mapping[:active_tokens].to(torch.int64))
        pos_buf[:active_tokens].copy_(pos_1d[:active_tokens].to(torch.int32).clamp(min=0))
        rv_buf[:active_tokens].fill_(1)

        if raw_bt_buf is not None and idx_raw_block_table is not None:
            raw_1d = idx_raw_block_table.reshape(-1)
            if raw_1d.numel() < active_reqs:
                raise ValueError(f"idx_raw_block_table numel {raw_1d.numel()} < active_reqs {active_reqs}")
            raw_bt_buf[:active_reqs].copy_(raw_1d[:active_reqs].to(torch.int32).clamp(min=0))

        if cmp_sl_buf is not None and idx_compressed_slot_mapping is not None:
            cmp_1d = idx_compressed_slot_mapping.reshape(-1)
            if cmp_1d.numel() < active_tokens:
                raise ValueError(f"idx_compressed_slot_mapping numel {cmp_1d.numel()} < active_tokens {active_tokens}")
            cmp_sl_buf[:active_tokens].copy_(cmp_1d[:active_tokens].to(torch.int64))

        if sel_in_buf is not None and selected_blocks_in is not None:
            if selected_blocks_in.ndim != 2 or selected_blocks_in.shape[0] < active_tokens:
                raise ValueError(
                    f"selected_blocks_in shape {tuple(selected_blocks_in.shape)} invalid for "
                    f"active_tokens={active_tokens}"
                )
            copy_cols = min(int(selected_blocks_in.shape[1]), int(sel_in_buf.shape[1]))
            sel_in_buf[:active_tokens, :copy_cols].copy_(selected_blocks_in[:active_tokens, :copy_cols].to(torch.int32))

    return {
        "block_table": bt_buf,
        "slot_mapping": sl_buf,
        "seq_lens": sq_buf,
        "positions": pos_buf,
        "row_valid": rv_buf,
        "idx_raw_block_table": raw_bt_buf,
        "idx_compressed_slot_mapping": cmp_sl_buf,
        "selected_blocks_in": sel_in_buf,
    }
