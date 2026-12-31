# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""ABI definitions, profile descriptors, and staging utilities for LightningDeepSeekMlaMoe.

The tensor and attribute ordering matches ``lightning_deepseek_mla_moe_def.cpp``
verbatim (45 inputs, 5 REQUIRED outputs, 28 int attrs, 7 float attrs, 4 MC2 string attrs),
supporting both DeepSeek-V4 (H=7168, 128H, 64 idx heads, mHC=4, 256E 8g/4g top-6/8)
and DeepSeek-V4.1-Flash (H=4096, 64H, 32 idx heads, window=4096) as well as compact
2-card TP2 validation shapes.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import torch

# DeepSeek-V4 canonical defaults.
DSV4_HIDDEN_SIZE = 7168
DSV4_NUM_HEADS = 128
DSV4_Q_LORA_RANK = 1536
DSV4_KV_LORA_RANK = 512
DSV4_QK_NOPE_HEAD_DIM = 128
DSV4_QK_ROPE_HEAD_DIM = 64
DSV4_V_HEAD_DIM = 128
DSV4_INDEX_N_HEADS = 64
DSV4_INDEX_HEAD_DIM = 128
DSV4_INDEX_KPOOL = 4
DSV4_INDEX_TOPK = 2048
DSV4_WINDOW_SIZE = 0
DSV4_HC_MULT = 4
DSV4_SINKHORN_ITERS = 20
DSV4_NUM_ROUTED_EXPERTS = 256
DSV4_TOP_K = 6
DSV4_ROUTER_NUM_GROUPS = 8
DSV4_ROUTER_TOPK_GROUPS = 4
DSV4_SHARED_INTER_SIZE = 2048
DSV4_MOE_INTER_SIZE = 2048
DSV4_ROUTED_SCALING_FACTOR = 2.5
DSV4_SWIGLU_LIMIT = 10.0
DSV4_MHC_POST_MULT = 2.0
DSV4_SOFTMAX_SCALE = 1.0 / math.sqrt(DSV4_QK_NOPE_HEAD_DIM + DSV4_QK_ROPE_HEAD_DIM)

# DeepSeek-V4.1-Flash canonical defaults.
DSV41_FLASH_HIDDEN_SIZE = 4096
DSV41_FLASH_NUM_HEADS = 64
DSV41_FLASH_INDEX_N_HEADS = 32
DSV41_FLASH_WINDOW_SIZE = 4096

DSV4_VALID_TP_SIZES = (1, 2, 4, 8, 16)
DSV4_VALID_TOKENS_PER_REQ = (1, 2, 3, 4, 8)
DSV4_MAX_T1_ROWS = 64
DSV4_MAX_TBATCH_ROWS = 256
DSV4_STATUS_WORDS = 4

DSV4_TILING_KEY_GENERAL = 20
DSV4_TILING_KEY_COMPACT_T1 = 30
DSV4_TILING_KEY_MTP_TBATCH = 31

_ALIGNMENT_BYTES = 512
_TAIL_BYTES = 512

# Exact 45 inputs (0..44) matching LightningDeepSeekMlaMoe OpDef.
DSV4_INPUT_NAMES: tuple[str, ...] = (
    "x",  # 0 REQUIRED BF16 [M, hc_mult, H] (mHC) or [M, H] (non-mHC)
    "row_valid",  # 1 OPTIONAL INT32 [M]
    "attn_hc_fn",  # 2 OPTIONAL FP32 [(2+hc)*hc, hc*H]
    "attn_hc_scale",  # 3 OPTIONAL FP32 [3]
    "attn_hc_base",  # 4 OPTIONAL FP32 [(2+hc)*hc]
    "input_norm_weight",  # 5 REQUIRED BF16 [H]
    "qkv_a_weight",  # 6 REQUIRED INT8/BF16 [q_lora+kv_lora+rope, H]
    "qkv_a_scale",  # 7 OPTIONAL FP32/BF16 [q_lora+kv_lora+rope]
    "q_a_norm_weight",  # 8 REQUIRED BF16 [q_lora]
    "kv_a_norm_weight",  # 9 REQUIRED BF16 [kv_lora]
    "q_b_weight",  # 10 REQUIRED INT8/BF16 [N_loc*(nope+rope), q_lora]
    "q_b_scale",  # 11 OPTIONAL FP32/BF16 [N_loc*(nope+rope)]
    "w_uk",  # 12 REQUIRED BF16 [N_loc, nope, kv_lora]
    "w_uv",  # 13 REQUIRED BF16 [N_loc, kv_lora, v_dim]
    "o_weight",  # 14 REQUIRED INT8/BF16 [H, N_loc*v_dim]
    "o_scale",  # 15 OPTIONAL FP32/BF16 [H]
    "cos_sin_cache",  # 16 REQUIRED FP32 [max_pos, rope]
    "attn_sink",  # 17 OPTIONAL FP32 [N_loc]
    "kv_cache",  # 18 REQUIRED BF16 [num_blocks, block_size, kv_lora+rope]
    "block_table",  # 19 REQUIRED INT32 [B, max_blocks_per_req]
    "slot_mapping",  # 20 REQUIRED INT64 [M]
    "seq_lens",  # 21 REQUIRED INT32 [B]
    "positions",  # 22 REQUIRED INT32 [M]
    "idx_wq_b_weight",  # 23 OPTIONAL INT8/BF16 [N_idx*D_idx, q_lora]
    "idx_wq_b_scale",  # 24 OPTIONAL FP32/BF16 [N_idx*D_idx]
    "idx_wk_weight",  # 25 OPTIONAL BF16 [D_idx, H]
    "idx_k_norm_weight",  # 26 OPTIONAL FP32 [D_idx]
    "idx_weights_proj",  # 27 OPTIONAL BF16 [N_idx, H]
    "idx_k_cache",  # 28 OPTIONAL BF16 [num_idx_blocks, idx_block_size, D_idx]
    "idx_block_table",  # 29 OPTIONAL INT32 [B, max_idx_blocks_per_req]
    "idx_slot_mapping",  # 30 OPTIONAL INT64 [M]
    "ffn_hc_fn",  # 31 OPTIONAL FP32 [(2+hc)*hc, hc*H]
    "ffn_hc_scale",  # 32 OPTIONAL FP32 [3]
    "ffn_hc_base",  # 33 OPTIONAL FP32 [(2+hc)*hc]
    "ffn_norm_weight",  # 34 REQUIRED BF16 [H]
    "router_weight",  # 35 REQUIRED BF16 [E, H]
    "router_bias",  # 36 OPTIONAL FP32 [E]
    "shared_gate_up_weight",  # 37 REQUIRED INT8/BF16 [2*d_sh_loc, H]
    "shared_gate_up_scale",  # 38 OPTIONAL FP32 [2*d_sh_loc]
    "shared_down_weight",  # 39 REQUIRED INT8/BF16 [H, d_sh_loc]
    "shared_down_scale",  # 40 OPTIONAL FP32/BF16 [H]
    "routed_gate_up_weight",  # 41 REQUIRED INT8/BF16 [E_loc, 2*d_ff_loc, H] ND/NZ
    "routed_gate_up_scale",  # 42 OPTIONAL FP32 [E_loc, 2*d_ff_loc]
    "routed_down_weight",  # 43 REQUIRED INT8/BF16 [E_loc, H, d_ff_loc] ND/NZ
    "routed_down_scale",  # 44 OPTIONAL FP32/BF16 [E_loc, H]
)

DSV4_OPTIONAL_INPUT_NAMES: frozenset[str] = frozenset(
    (
        "row_valid",
        "attn_hc_fn",
        "attn_hc_scale",
        "attn_hc_base",
        "qkv_a_scale",
        "q_b_scale",
        "o_scale",
        "attn_sink",
        "idx_wq_b_weight",
        "idx_wq_b_scale",
        "idx_wk_weight",
        "idx_k_norm_weight",
        "idx_weights_proj",
        "idx_k_cache",
        "idx_block_table",
        "idx_slot_mapping",
        "ffn_hc_fn",
        "ffn_hc_scale",
        "ffn_hc_base",
        "router_bias",
        "shared_gate_up_scale",
        "shared_down_scale",
        "routed_gate_up_scale",
        "routed_down_scale",
    )
)

DSV4_REQUIRED_INPUT_NAMES: frozenset[str] = frozenset(DSV4_INPUT_NAMES) - DSV4_OPTIONAL_INPUT_NAMES

DSV4_MHC_INPUT_NAMES: tuple[str, ...] = (
    "attn_hc_fn",
    "attn_hc_scale",
    "attn_hc_base",
    "ffn_hc_fn",
    "ffn_hc_scale",
    "ffn_hc_base",
)

DSV4_INDEXER_REQUIRED_INPUT_NAMES: tuple[str, ...] = (
    "idx_wq_b_weight",
    "idx_wk_weight",
    "idx_k_norm_weight",
    "idx_weights_proj",
    "idx_k_cache",
)

# Exact 5 outputs (0..4) matching LightningDeepSeekMlaMoe OpDef (all REQUIRED).
DSV4_OUTPUT_NAMES: tuple[str, ...] = (
    "y",  # 0 REQUIRED BF16 [M, hc_mult, H] or [M, H]
    "topk_indices_out",  # 1 REQUIRED INT32 [M, index_topk] or [1] dummy when unused
    "route_ids",  # 2 REQUIRED INT32 [M, top_k]
    "route_weights",  # 3 REQUIRED FP32 [M, top_k]
    "status_out",  # 4 REQUIRED INT32 [4]
)

# Exact 28 integer attrs (0..27) matching LightningDeepSeekMlaMoe OpDef.
DSV4_INT_ATTR_NAMES: tuple[str, ...] = (
    "enable_mhc",
    "hc_mult",
    "sinkhorn_iters",
    "num_local_heads",
    "q_lora_rank",
    "kv_lora_rank",
    "qk_nope_head_dim",
    "qk_rope_head_dim",
    "v_head_dim",
    "rope_mode",
    "enable_indexer",
    "index_n_heads",
    "index_head_dim",
    "index_kpool",
    "index_topk",
    "window_size",
    "num_routed_experts",
    "top_k",
    "router_num_groups",
    "router_topk_groups",
    "norm_topk_prob",
    "moe_mode",
    "tokens_per_req",
    "reduce_attn_tp",
    "tp_world_size",
    "tp_rank",
    "ep_world_size",
    "ep_rank",
)

# Exact 7 float attrs (28..34) matching LightningDeepSeekMlaMoe OpDef.
DSV4_FLOAT_ATTR_NAMES: tuple[str, ...] = (
    "rms_norm_eps",
    "hc_eps",
    "mhc_post_mult",
    "softmax_scale",
    "routed_scaling_factor",
    "swiglu_limit",
    "idx_k_norm_eps",
)

# Exact 4 MC2 string attrs (35..38) matching LightningDeepSeekMlaMoe OpDef.
DSV4_MC2_STRING_ATTR_NAMES: tuple[str, ...] = (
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


@dataclass(frozen=True)
class DeepSeekV4ModelProfile:
    """Model-family architectural profile for DeepSeek-V4 or DeepSeek-V4.1-Flash."""

    name: str
    hidden_size: int
    num_heads: int
    q_lora_rank: int
    kv_lora_rank: int
    qk_nope_head_dim: int
    qk_rope_head_dim: int
    v_head_dim: int
    index_n_heads: int
    index_head_dim: int
    index_kpool: int
    index_topk: int
    window_size: int
    enable_mhc: int
    hc_mult: int
    sinkhorn_iters: int
    num_routed_experts: int
    top_k: int
    router_num_groups: int
    router_topk_groups: int
    norm_topk_prob: int
    shared_inter_size: int
    moe_inter_size: int
    routed_scaling_factor: float
    swiglu_limit: float
    mhc_post_mult: float
    rms_norm_eps: float
    hc_eps: float
    idx_k_norm_eps: float
    softmax_scale: float


DEEPSEEK_V4_PROFILE = DeepSeekV4ModelProfile(
    name="deepseek_v4",
    hidden_size=DSV4_HIDDEN_SIZE,
    num_heads=DSV4_NUM_HEADS,
    q_lora_rank=DSV4_Q_LORA_RANK,
    kv_lora_rank=DSV4_KV_LORA_RANK,
    qk_nope_head_dim=DSV4_QK_NOPE_HEAD_DIM,
    qk_rope_head_dim=DSV4_QK_ROPE_HEAD_DIM,
    v_head_dim=DSV4_V_HEAD_DIM,
    index_n_heads=DSV4_INDEX_N_HEADS,
    index_head_dim=DSV4_INDEX_HEAD_DIM,
    index_kpool=DSV4_INDEX_KPOOL,
    index_topk=DSV4_INDEX_TOPK,
    window_size=DSV4_WINDOW_SIZE,
    enable_mhc=1,
    hc_mult=DSV4_HC_MULT,
    sinkhorn_iters=DSV4_SINKHORN_ITERS,
    num_routed_experts=DSV4_NUM_ROUTED_EXPERTS,
    top_k=DSV4_TOP_K,
    router_num_groups=DSV4_ROUTER_NUM_GROUPS,
    router_topk_groups=DSV4_ROUTER_TOPK_GROUPS,
    norm_topk_prob=1,
    shared_inter_size=DSV4_SHARED_INTER_SIZE,
    moe_inter_size=DSV4_MOE_INTER_SIZE,
    routed_scaling_factor=DSV4_ROUTED_SCALING_FACTOR,
    swiglu_limit=DSV4_SWIGLU_LIMIT,
    mhc_post_mult=DSV4_MHC_POST_MULT,
    rms_norm_eps=1e-6,
    hc_eps=1e-6,
    idx_k_norm_eps=1e-6,
    softmax_scale=DSV4_SOFTMAX_SCALE,
)

DEEPSEEK_V41_FLASH_PROFILE = DeepSeekV4ModelProfile(
    name="deepseek_v41_flash",
    hidden_size=DSV41_FLASH_HIDDEN_SIZE,
    num_heads=DSV41_FLASH_NUM_HEADS,
    q_lora_rank=DSV4_Q_LORA_RANK,
    kv_lora_rank=DSV4_KV_LORA_RANK,
    qk_nope_head_dim=DSV4_QK_NOPE_HEAD_DIM,
    qk_rope_head_dim=DSV4_QK_ROPE_HEAD_DIM,
    v_head_dim=DSV4_V_HEAD_DIM,
    index_n_heads=DSV41_FLASH_INDEX_N_HEADS,
    index_head_dim=DSV4_INDEX_HEAD_DIM,
    index_kpool=DSV4_INDEX_KPOOL,
    index_topk=DSV4_INDEX_TOPK,
    window_size=DSV41_FLASH_WINDOW_SIZE,
    enable_mhc=1,
    hc_mult=DSV4_HC_MULT,
    sinkhorn_iters=DSV4_SINKHORN_ITERS,
    num_routed_experts=DSV4_NUM_ROUTED_EXPERTS,
    top_k=DSV4_TOP_K,
    router_num_groups=DSV4_ROUTER_NUM_GROUPS,
    router_topk_groups=DSV4_ROUTER_TOPK_GROUPS,
    norm_topk_prob=1,
    shared_inter_size=DSV4_SHARED_INTER_SIZE,
    moe_inter_size=DSV4_MOE_INTER_SIZE,
    routed_scaling_factor=DSV4_ROUTED_SCALING_FACTOR,
    swiglu_limit=DSV4_SWIGLU_LIMIT,
    mhc_post_mult=DSV4_MHC_POST_MULT,
    rms_norm_eps=1e-6,
    hc_eps=1e-6,
    idx_k_norm_eps=1e-6,
    softmax_scale=DSV4_SOFTMAX_SCALE,
)


def resolve_dsv4_profile(variant: str = "deepseek_v4") -> DeepSeekV4ModelProfile:
    """Resolve a canonical DeepSeek-V4 or DeepSeek-V4.1-Flash profile by name."""
    key = variant.strip().lower()
    if key in ("deepseek_v4", "v4", "dsv4"):
        return DEEPSEEK_V4_PROFILE
    if key in ("deepseek_v41_flash", "deepseek_v41", "v41", "v41_flash", "flash"):
        return DEEPSEEK_V41_FLASH_PROFILE
    raise ValueError(f"Unsupported DeepSeek-V4 profile {variant!r}: expected 'deepseek_v4' or 'deepseek_v41_flash'.")


def validate_dsv4_tp_world_size(
    tp_world_size: int,
    *,
    num_heads: int = DSV4_NUM_HEADS,
    shared_inter_size: int = DSV4_SHARED_INTER_SIZE,
    moe_inter_size: int = DSV4_MOE_INTER_SIZE,
    moe_mode: int = 1,
) -> None:
    """Validate TP world size divisibility against heads and MoE intermediate widths."""
    if isinstance(tp_world_size, bool) or not isinstance(tp_world_size, int):
        raise ValueError(f"tp_world_size must be an int, got {tp_world_size!r}")
    if tp_world_size not in DSV4_VALID_TP_SIZES:
        raise ValueError(f"Unsupported DeepSeek-V4 tp_world_size={tp_world_size}: expected {DSV4_VALID_TP_SIZES}")
    if num_heads <= 0 or num_heads % tp_world_size != 0:
        raise ValueError(f"num_heads={num_heads} must be divisible by tp_world_size={tp_world_size}")
    if shared_inter_size <= 0 or shared_inter_size % tp_world_size != 0:
        raise ValueError(f"shared_inter_size={shared_inter_size} must be divisible by tp_world_size={tp_world_size}")
    if moe_mode == 1 and (moe_inter_size <= 0 or moe_inter_size % tp_world_size != 0):
        raise ValueError(
            f"Routed-TP mode requires moe_inter_size={moe_inter_size} divisible by tp_world_size={tp_world_size}"
        )


@dataclass(frozen=True)
class DeepSeekV4LocalDims:
    """Per-rank MLA attention and MoE dimensions derived from TP/EP topology."""

    num_local_heads: int
    shared_inter_local: int
    moe_inter_local: int
    num_local_experts: int
    qkv_a_out_dim: int
    kv_cache_dim: int
    mix_hc_dim: int


def dsv4_local_dims(
    tp_world_size: int,
    *,
    tp_rank: int = 0,
    ep_world_size: int = 1,
    moe_mode: int = 1,
    num_heads: int = DSV4_NUM_HEADS,
    q_lora_rank: int = DSV4_Q_LORA_RANK,
    kv_lora_rank: int = DSV4_KV_LORA_RANK,
    qk_rope_head_dim: int = DSV4_QK_ROPE_HEAD_DIM,
    num_routed_experts: int = DSV4_NUM_ROUTED_EXPERTS,
    shared_inter_size: int = DSV4_SHARED_INTER_SIZE,
    moe_inter_size: int = DSV4_MOE_INTER_SIZE,
    enable_mhc: int = 1,
    hc_mult: int = DSV4_HC_MULT,
) -> DeepSeekV4LocalDims:
    """Compute local MLA heads, fused QKV_A width, KV cache width, and MoE shard dims."""
    validate_dsv4_tp_world_size(
        tp_world_size,
        num_heads=num_heads,
        shared_inter_size=shared_inter_size,
        moe_inter_size=moe_inter_size,
        moe_mode=moe_mode,
    )
    if isinstance(tp_rank, bool) or not isinstance(tp_rank, int) or not 0 <= tp_rank < tp_world_size:
        raise ValueError(f"tp_rank must be in [0, {tp_world_size}), got {tp_rank!r}")
    if moe_mode not in (0, 1):
        raise ValueError(f"moe_mode must be 0 (EP) or 1 (Routed-TP), got {moe_mode!r}")
    if isinstance(ep_world_size, bool) or not isinstance(ep_world_size, int) or ep_world_size < 1:
        raise ValueError(f"ep_world_size must be >= 1, got {ep_world_size!r}")

    num_local_heads = num_heads // tp_world_size
    shared_inter_local = shared_inter_size // tp_world_size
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

    eff_hc = hc_mult if enable_mhc else 1
    return DeepSeekV4LocalDims(
        num_local_heads=num_local_heads,
        shared_inter_local=shared_inter_local,
        moe_inter_local=moe_inter_local,
        num_local_experts=num_local_experts,
        qkv_a_out_dim=q_lora_rank + kv_lora_rank + qk_rope_head_dim,
        kv_cache_dim=kv_lora_rank + qk_rope_head_dim,
        mix_hc_dim=(2 + eff_hc) * eff_hc if enable_mhc else 0,
    )


@dataclass(frozen=True)
class DeepSeekV4LayerAttrs:
    """Complete 39-attribute payload for a single LightningDeepSeekMlaMoe invocation."""

    # 28 int attrs (exact OpDef order 0..27)
    enable_mhc: int = 1
    hc_mult: int = DSV4_HC_MULT
    sinkhorn_iters: int = DSV4_SINKHORN_ITERS
    num_local_heads: int = 64
    q_lora_rank: int = DSV4_Q_LORA_RANK
    kv_lora_rank: int = DSV4_KV_LORA_RANK
    qk_nope_head_dim: int = DSV4_QK_NOPE_HEAD_DIM
    qk_rope_head_dim: int = DSV4_QK_ROPE_HEAD_DIM
    v_head_dim: int = DSV4_V_HEAD_DIM
    rope_mode: int = 0
    enable_indexer: int = 1
    index_n_heads: int = DSV4_INDEX_N_HEADS
    index_head_dim: int = DSV4_INDEX_HEAD_DIM
    index_kpool: int = DSV4_INDEX_KPOOL
    index_topk: int = DSV4_INDEX_TOPK
    window_size: int = DSV4_WINDOW_SIZE
    num_routed_experts: int = DSV4_NUM_ROUTED_EXPERTS
    top_k: int = DSV4_TOP_K
    router_num_groups: int = DSV4_ROUTER_NUM_GROUPS
    router_topk_groups: int = DSV4_ROUTER_TOPK_GROUPS
    norm_topk_prob: int = 1
    moe_mode: int = 1
    tokens_per_req: int = 1
    reduce_attn_tp: int = 1
    tp_world_size: int = 2
    tp_rank: int = 0
    ep_world_size: int = 2
    ep_rank: int = 0
    # 7 float attrs (exact OpDef order 28..34)
    rms_norm_eps: float = 1e-6
    hc_eps: float = 1e-6
    mhc_post_mult: float = DSV4_MHC_POST_MULT
    softmax_scale: float = DSV4_SOFTMAX_SCALE
    routed_scaling_factor: float = DSV4_ROUTED_SCALING_FACTOR
    swiglu_limit: float = DSV4_SWIGLU_LIMIT
    idx_k_norm_eps: float = 1e-6
    # 4 MC2 string attrs (exact OpDef order 35..38)
    tp_group: str = ""
    ep_group: str = ""
    tp_algorithm: str = "AlltoAll=level0:fullmesh;level1:pairwise"
    ep_algorithm: str = "AlltoAll=level0:fullmesh;level1:pairwise"

    def validate(self) -> None:
        if self.tp_world_size not in DSV4_VALID_TP_SIZES:
            raise ValueError(f"tp_world_size must be in {DSV4_VALID_TP_SIZES}, got {self.tp_world_size}")
        if not 0 <= self.tp_rank < self.tp_world_size:
            raise ValueError(f"tp_rank={self.tp_rank} out of range [0, {self.tp_world_size})")
        if self.enable_mhc not in (0, 1):
            raise ValueError(f"enable_mhc must be 0 or 1, got {self.enable_mhc}")
        if self.enable_mhc == 1:
            if self.hc_mult < 2 or self.hc_mult > 8:
                raise ValueError(f"hc_mult must be in [2, 8] when enable_mhc=1, got {self.hc_mult}")
            if self.sinkhorn_iters < 1:
                raise ValueError(f"sinkhorn_iters must be >= 1 when enable_mhc=1, got {self.sinkhorn_iters}")
        elif self.hc_mult != 1:
            raise ValueError(f"hc_mult must be 1 when enable_mhc=0, got {self.hc_mult}")
        if self.num_local_heads <= 0:
            raise ValueError(f"num_local_heads must be positive, got {self.num_local_heads}")
        if self.q_lora_rank <= 0 or self.kv_lora_rank <= 0:
            raise ValueError("q_lora_rank and kv_lora_rank must be positive")
        if self.qk_nope_head_dim <= 0 or self.qk_rope_head_dim <= 0 or self.v_head_dim <= 0:
            raise ValueError("qk_nope_head_dim, qk_rope_head_dim, and v_head_dim must be positive")
        if self.qk_rope_head_dim % 2 != 0:
            raise ValueError(f"qk_rope_head_dim must be even, got {self.qk_rope_head_dim}")
        if self.rope_mode not in (0, 1):
            raise ValueError(f"rope_mode must be 0 (interleaved) or 1 (NeoX), got {self.rope_mode}")
        if self.enable_indexer not in (0, 1):
            raise ValueError(f"enable_indexer must be 0 or 1, got {self.enable_indexer}")
        if self.enable_indexer == 1:
            if self.index_n_heads <= 0 or self.index_head_dim <= 0 or self.index_head_dim < self.qk_rope_head_dim:
                raise ValueError("invalid indexer head geometry")
            if self.index_kpool < 1 or self.index_topk < 1:
                raise ValueError("index_kpool and index_topk must be >= 1")
        if self.window_size < 0:
            raise ValueError(f"window_size must be >= 0, got {self.window_size}")
        if self.num_routed_experts <= 0 or self.num_routed_experts % 16 != 0:
            raise ValueError(f"invalid num_routed_experts={self.num_routed_experts}")
        if not 1 <= self.top_k <= self.num_routed_experts:
            raise ValueError(f"invalid top_k={self.top_k} for num_routed_experts={self.num_routed_experts}")
        if self.router_num_groups < 1 or self.num_routed_experts % self.router_num_groups != 0:
            raise ValueError(
                f"router_num_groups={self.router_num_groups} must divide num_routed_experts={self.num_routed_experts}"
            )
        if not 1 <= self.router_topk_groups <= self.router_num_groups:
            raise ValueError(f"router_topk_groups={self.router_topk_groups} out of range [1, {self.router_num_groups}]")
        if self.norm_topk_prob not in (0, 1):
            raise ValueError(f"norm_topk_prob must be 0 or 1, got {self.norm_topk_prob}")
        if self.moe_mode not in (0, 1):
            raise ValueError(f"moe_mode must be 0 (EP) or 1 (Routed-TP), got {self.moe_mode}")
        if self.tokens_per_req not in DSV4_VALID_TOKENS_PER_REQ:
            raise ValueError(f"tokens_per_req must be in {DSV4_VALID_TOKENS_PER_REQ}, got {self.tokens_per_req}")
        if self.reduce_attn_tp not in (0, 1):
            raise ValueError(f"reduce_attn_tp must be 0 or 1, got {self.reduce_attn_tp}")
        if self.ep_world_size < 1 or not 0 <= self.ep_rank < self.ep_world_size:
            raise ValueError(f"invalid ep_rank={self.ep_rank} for ep_world_size={self.ep_world_size}")
        if self.rms_norm_eps <= 0.0 or self.hc_eps <= 0.0 or self.idx_k_norm_eps <= 0.0:
            raise ValueError("rms_norm_eps, hc_eps, and idx_k_norm_eps must be positive")
        if self.softmax_scale <= 0.0 or self.routed_scaling_factor <= 0.0 or self.mhc_post_mult <= 0.0:
            raise ValueError("softmax_scale, routed_scaling_factor, and mhc_post_mult must be positive")
        if self.swiglu_limit < 0.0:
            raise ValueError(f"swiglu_limit must be >= 0.0, got {self.swiglu_limit}")

    def to_int_attrs(self) -> list[int]:
        """Serialize the 28 integer attributes in exact OpDef order."""
        self.validate()
        return [int(getattr(self, name)) for name in DSV4_INT_ATTR_NAMES]

    def to_float_attrs(self) -> list[float]:
        """Serialize the 7 float attributes in exact OpDef order."""
        self.validate()
        return [float(getattr(self, name)) for name in DSV4_FLOAT_ATTR_NAMES]

    def to_mc2_strings(self) -> tuple[str, str, str, str]:
        """Serialize the 4 MC2 string attributes in exact OpDef order."""
        return (self.tp_group, self.ep_group, self.tp_algorithm, self.ep_algorithm)

    def select_tiling_key(self, rows: int, *, exp_int8: bool = True) -> int:
        """Mirror host tiling key selection from lightning_deepseek_mla_moe_tiling.cpp."""
        if rows <= 0 or rows > DSV4_MAX_TBATCH_ROWS or rows % self.tokens_per_req != 0:
            raise ValueError(
                f"rows={rows} must be in [1, {DSV4_MAX_TBATCH_ROWS}] and divisible by "
                f"tokens_per_req={self.tokens_per_req}"
            )
        if self.tokens_per_req > 1:
            return DSV4_TILING_KEY_MTP_TBATCH
        if rows <= DSV4_MAX_T1_ROWS and self.moe_mode == 1 and exp_int8:
            return DSV4_TILING_KEY_COMPACT_T1
        return DSV4_TILING_KEY_GENERAL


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


def make_dummy_topk_indices_out(device: torch.device | str) -> torch.Tensor:
    """Allocate a 1-element dummy INT32 tensor for REQUIRED topk_indices_out when unused.

    The OpDef marks topk_indices_out REQUIRED for CANN 9.2.1 aclnn_inner safety;
    when numel < rows * index_topk, host tiling disables external topk writes.
    """
    buf = aligned_empty((1,), torch.int32, device)
    buf.zero_()
    return buf


def pack_dsv4_inputs(
    mapping: Mapping[str, torch.Tensor | None],
    *,
    enable_mhc: int = 1,
    enable_indexer: int = 1,
) -> list[torch.Tensor | None]:
    """Validate and order the 45 inputs for LightningDeepSeekMlaMoe."""
    if enable_mhc not in (0, 1):
        raise ValueError(f"enable_mhc must be 0 or 1, got {enable_mhc}")
    if enable_indexer not in (0, 1):
        raise ValueError(f"enable_indexer must be 0 or 1, got {enable_indexer}")
    unknown = set(mapping.keys()) - set(DSV4_INPUT_NAMES)
    if unknown:
        raise ValueError(f"unknown LightningDeepSeekMlaMoe input keys: {sorted(unknown)}")

    packed: list[torch.Tensor | None] = []
    for name in DSV4_INPUT_NAMES:
        tensor = mapping.get(name)
        if tensor is None:
            if name in DSV4_REQUIRED_INPUT_NAMES:
                raise ValueError(f"missing required LightningDeepSeekMlaMoe input: {name}")
            if enable_mhc == 1 and name in DSV4_MHC_INPUT_NAMES:
                raise ValueError(f"{name} is required when enable_mhc=1")
            if enable_indexer == 1 and name in DSV4_INDEXER_REQUIRED_INPUT_NAMES:
                raise ValueError(f"{name} is required when enable_indexer=1")
            packed.append(None)
            continue
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"LightningDeepSeekMlaMoe input {name} must be a torch.Tensor or None")
        if not tensor.is_contiguous():
            raise ValueError(f"LightningDeepSeekMlaMoe input {name} must be contiguous")
        packed.append(tensor)

    if len(packed) != len(DSV4_INPUT_NAMES):
        raise AssertionError("packed input length mismatch")
    return packed


def pack_dsv4_outputs(
    mapping: Mapping[str, torch.Tensor | None],
    *,
    rows: int,
    hidden_size: int = DSV4_HIDDEN_SIZE,
    enable_mhc: int = 1,
    hc_mult: int = DSV4_HC_MULT,
    index_topk: int = DSV4_INDEX_TOPK,
    top_k: int = DSV4_TOP_K,
    device: torch.device | str | None = None,
    export_topk_indices: bool = False,
) -> list[torch.Tensor]:
    """Validate and order the 5 REQUIRED outputs for LightningDeepSeekMlaMoe."""
    unknown = set(mapping.keys()) - set(DSV4_OUTPUT_NAMES)
    if unknown:
        raise ValueError(f"unknown LightningDeepSeekMlaMoe output keys: {sorted(unknown)}")

    expected_y_shape = (rows, hc_mult, hidden_size) if enable_mhc == 1 else (rows, hidden_size)
    y = mapping.get("y")
    if (
        not isinstance(y, torch.Tensor)
        or tuple(y.shape) != expected_y_shape
        or y.dtype != torch.bfloat16
        or not y.is_contiguous()
    ):
        raise ValueError(f"output y must be contiguous BF16 {expected_y_shape}")
    target_device = y.device if device is None else device

    topk_out = mapping.get("topk_indices_out")
    if topk_out is None:
        if export_topk_indices:
            raise ValueError("topk_indices_out must be provided when export_topk_indices=True")
        topk_out = make_dummy_topk_indices_out(target_device)
    else:
        if topk_out.dtype != torch.int32 or not topk_out.is_contiguous():
            raise ValueError("topk_indices_out must be contiguous INT32")
        if export_topk_indices:
            expected_topk = (rows, index_topk)
            if tuple(topk_out.shape) != expected_topk:
                raise ValueError(
                    f"export_topk_indices=True requires topk_indices_out shape {expected_topk}, "
                    f"got {tuple(topk_out.shape)}"
                )
        elif topk_out.numel() >= rows * index_topk:
            raise ValueError(
                "non-exporting layer received full-sized topk_indices_out; pass a [1] dummy tensor "
                "so host tiling disables external topk writes"
            )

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
        or status_out.numel() < DSV4_STATUS_WORDS
        or status_out.dtype != torch.int32
        or not status_out.is_contiguous()
    ):
        raise ValueError(f"output status_out must be contiguous 1D INT32 with >= {DSV4_STATUS_WORDS} elements")

    return [y, topk_out, route_ids, route_weights, status_out]


@dataclass(frozen=True)
class DeepSeekV4StatusDiagnostics:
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
        raise RuntimeError(f"LightningDeepSeekMlaMoe kernel error ({prefix}{self.summary})")


def decode_dsv4_status(status_out: torch.Tensor | Sequence[int]) -> DeepSeekV4StatusDiagnostics:
    """Decode the 4-word INT32 status_out diagnostics tensor."""
    if isinstance(status_out, torch.Tensor):
        if status_out.numel() < DSV4_STATUS_WORDS:
            raise ValueError(f"status_out must have >= {DSV4_STATUS_WORDS} elements, got {status_out.numel()}")
        words = [int(v) for v in status_out.detach().reshape(-1)[:DSV4_STATUS_WORDS].cpu().tolist()]
    else:
        if len(status_out) < DSV4_STATUS_WORDS:
            raise ValueError(f"status_out sequence must have >= {DSV4_STATUS_WORDS} ints, got {len(status_out)}")
        words = [int(status_out[i]) for i in range(DSV4_STATUS_WORDS)]
    return DeepSeekV4StatusDiagnostics(
        code=words[0],
        active_rows=words[1],
        num_groups=words[2],
        tp_rank=words[3],
    )


def stage_pad_partial_metadata(
    *,
    block_table: torch.Tensor,
    slot_mapping: torch.Tensor,
    seq_lens: torch.Tensor,
    positions: torch.Tensor,
    active_reqs: int,
    padded_reqs: int,
    tokens_per_req: int = 1,
    max_blocks_per_req: int | None = None,
    idx_block_table: torch.Tensor | None = None,
    idx_slot_mapping: torch.Tensor | None = None,
    max_idx_blocks_per_req: int | None = None,
    out_block_table: torch.Tensor | None = None,
    out_slot_mapping: torch.Tensor | None = None,
    out_seq_lens: torch.Tensor | None = None,
    out_positions: torch.Tensor | None = None,
    out_row_valid: torch.Tensor | None = None,
    out_idx_block_table: torch.Tensor | None = None,
    out_idx_slot_mapping: torch.Tensor | None = None,
) -> dict[str, torch.Tensor | None]:
    """Stage pad_partial metadata for T=1 (Key-30) or T>1 MTP verify (Key-31).

    Guarantees:
      - seq_lens is clamped to >= 1 across all padded request slots.
      - Inactive padded slot_mapping and idx_slot_mapping entries are set to -1
        (zero KV-cache and zero Indexer K-cache writes).
      - row_valid is 1 for active token rows [0 .. active_reqs*T) and 0 for padded rows.
      - positions are clamped >= 0 on padded slots to keep cos_sin_cache lookup in-bounds.
    """
    if tokens_per_req not in DSV4_VALID_TOKENS_PER_REQ:
        raise ValueError(f"tokens_per_req must be in {DSV4_VALID_TOKENS_PER_REQ}, got {tokens_per_req}")
    if padded_reqs < 1 or not 0 <= active_reqs <= padded_reqs:
        raise ValueError(f"invalid active_reqs={active_reqs} for padded_reqs={padded_reqs}")
    padded_tokens = padded_reqs * tokens_per_req
    active_tokens = active_reqs * tokens_per_req
    if padded_tokens > DSV4_MAX_TBATCH_ROWS:
        raise ValueError(
            f"padded_tokens={padded_tokens} (padded_reqs={padded_reqs} * T={tokens_per_req}) "
            f"exceeds DSV4_MAX_TBATCH_ROWS={DSV4_MAX_TBATCH_ROWS}"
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

    # Safe defaults for padded tail slots before copying active prefix.
    bt_buf.zero_()
    sl_buf.fill_(-1)
    sq_buf.fill_(1)
    pos_buf.zero_()
    rv_buf.zero_()

    idx_bt_buf: torch.Tensor | None = out_idx_block_table
    idx_sl_buf: torch.Tensor | None = out_idx_slot_mapping
    has_idx = (
        idx_block_table is not None or idx_slot_mapping is not None or idx_bt_buf is not None or idx_sl_buf is not None
    )
    idx_src_cols = 0
    if has_idx:
        if idx_block_table is not None:
            idx_src_cols = int(idx_block_table.shape[1]) if idx_block_table.ndim == 2 else 1
            idx_dst_cols = idx_src_cols if max_idx_blocks_per_req is None else int(max_idx_blocks_per_req)
            if idx_dst_cols < idx_src_cols:
                raise ValueError(f"max_idx_blocks_per_req={idx_dst_cols} < idx_block_table cols={idx_src_cols}")
        else:
            idx_dst_cols = dst_cols if max_idx_blocks_per_req is None else int(max_idx_blocks_per_req)
        if idx_bt_buf is None:
            idx_bt_buf = aligned_empty((padded_reqs, idx_dst_cols), torch.int32, device)
        if idx_sl_buf is None:
            idx_sl_buf = aligned_empty((padded_tokens,), torch.int64, device)
        idx_bt_buf.zero_()
        idx_sl_buf.fill_(-1)

    if active_reqs > 0:
        if block_table.shape[0] < active_reqs:
            raise ValueError(f"block_table rows {block_table.shape[0]} < active_reqs {active_reqs}")
        if seq_lens.numel() < active_reqs:
            raise ValueError(f"seq_lens numel {seq_lens.numel()} < active_reqs {active_reqs}")
        if slot_mapping.numel() < active_tokens:
            raise ValueError(f"slot_mapping numel {slot_mapping.numel()} < active_tokens {active_tokens}")
        if positions.numel() < active_tokens:
            raise ValueError(f"positions numel {positions.numel()} < active_tokens {active_tokens}")

        bt_buf[:active_reqs, :src_cols].copy_(block_table[:active_reqs, :src_cols].to(torch.int32))
        sq_buf[:active_reqs].copy_(seq_lens[:active_reqs].to(torch.int32).clamp(min=1))
        sl_buf[:active_tokens].copy_(slot_mapping[:active_tokens].to(torch.int64))
        pos_buf[:active_tokens].copy_(positions[:active_tokens].to(torch.int32).clamp(min=0))
        rv_buf[:active_tokens].fill_(1)

        if idx_bt_buf is not None and idx_block_table is not None:
            if idx_block_table.shape[0] < active_reqs:
                raise ValueError(f"idx_block_table rows {idx_block_table.shape[0]} < active_reqs {active_reqs}")
            idx_bt_buf[:active_reqs, :idx_src_cols].copy_(idx_block_table[:active_reqs, :idx_src_cols].to(torch.int32))
        if idx_sl_buf is not None and idx_slot_mapping is not None:
            if idx_slot_mapping.numel() < active_tokens:
                raise ValueError(f"idx_slot_mapping numel {idx_slot_mapping.numel()} < active_tokens {active_tokens}")
            idx_sl_buf[:active_tokens].copy_(idx_slot_mapping[:active_tokens].to(torch.int64))

    return {
        "block_table": bt_buf,
        "slot_mapping": sl_buf,
        "seq_lens": sq_buf,
        "positions": pos_buf,
        "row_valid": rv_buf,
        "idx_block_table": idx_bt_buf,
        "idx_slot_mapping": idx_sl_buf,
    }
