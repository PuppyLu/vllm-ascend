# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""ABI definitions, validation, and KV-Mirror pool utilities for LightningWelmGqaMoe.

The tensor and attribute ordering matches ``lightning_welm_gqa_moe_def.cpp`` and
``welm_ext.cpp`` verbatim (31 inputs, 5 outputs, 15 int attrs, 5 float attrs,
4 MC2 string attrs).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import torch

WELM_HIDDEN_SIZE = 2048
WELM_NUM_Q_HEADS = 24
WELM_NUM_KV_HEADS = 2
WELM_HEAD_DIM = 256
WELM_ROTARY_DIM = 128
WELM_NUM_ROUTED_EXPERTS = 512
WELM_TOP_K = 10
WELM_SHARED_INTER_SIZE = 512
WELM_MOE_INTER_SIZE = 512

WELM_VALID_TP_SIZES = (1, 2, 4, 8)
WELM_MAX_T1_ROWS = 64
WELM_MAX_TBATCH_ROWS = 256
WELM_STATUS_WORDS = 4

WELM_TILING_KEY_GENERAL = 20
WELM_TILING_KEY_COMPACT_T1 = 30
WELM_TILING_KEY_MTP_TBATCH = 31

_ALIGNMENT_BYTES = 512
_TAIL_BYTES = 512

# Exact 31 inputs (0..30) matching LightningWelmGqaMoe OpDef.
WELM_INPUT_NAMES: tuple[str, ...] = (
    "x",  # 0 REQUIRED BF16 [M, H]
    "input_norm_weight",  # 1 REQUIRED BF16 [H]
    "q_weight",  # 2 REQUIRED INT8/BF16 [lq*D, H]
    "q_scale",  # 3 OPTIONAL FP32/BF16 [lq*D]
    "kv_weight",  # 4 OPTIONAL INT8/BF16 [2*lkv*D, H]
    "kv_scale",  # 5 OPTIONAL FP32/BF16 [2*lkv*D]
    "q_gate_weight",  # 6 REQUIRED BF16 [lq, H]
    "k_norm_weight",  # 7 OPTIONAL BF16 [D]
    "cos_sin_cache",  # 8 REQUIRED FP32 [max_pos, rotary_dim]
    "k_cache",  # 9 REQUIRED BF16 [num_blocks, block_size, lkv, D]
    "v_cache",  # 10 REQUIRED BF16 [num_blocks, block_size, lkv, D]
    "block_table",  # 11 REQUIRED INT32 [B, max_blocks_per_req]
    "slot_mapping",  # 12 REQUIRED INT64 [M]
    "seq_lens",  # 13 REQUIRED INT32 [B]
    "positions",  # 14 REQUIRED INT32 [M]
    "o_weight",  # 15 REQUIRED INT8/BF16 [H, lq*D]
    "o_scale",  # 16 OPTIONAL FP32/BF16 [H]
    "output_norm_weight",  # 17 REQUIRED BF16 [H]
    "ffn_norm_weight",  # 18 REQUIRED BF16 [H]
    "router_weight",  # 19 REQUIRED BF16 [E, H]
    "router_bias",  # 20 OPTIONAL FP32 [E]
    "shared_gate_up_weight",  # 21 REQUIRED INT8/BF16 [2*d_sh_loc, H]
    "shared_gate_up_scale",  # 22 OPTIONAL FP32 [2*d_sh_loc]
    "shared_down_weight",  # 23 REQUIRED INT8/BF16 [H, d_sh_loc]
    "shared_down_scale",  # 24 OPTIONAL FP32/BF16 [H]
    "routed_gate_up_weight",  # 25 REQUIRED INT8/BF16 [E_loc, 2*d_ff_loc, H] ND/NZ
    "routed_gate_up_scale",  # 26 OPTIONAL FP32 [E_loc, 2*d_ff_loc]
    "routed_down_weight",  # 27 REQUIRED INT8/BF16 [E_loc, H, d_ff_loc] ND/NZ
    "routed_down_scale",  # 28 OPTIONAL FP32/BF16 [E_loc, H]
    "row_valid",  # 29 OPTIONAL INT32 [M]
    "mirror_kv_hidden",  # 30 OPTIONAL BF16 [M, H]
)

WELM_OPTIONAL_INPUT_NAMES: frozenset[str] = frozenset(
    (
        "q_scale",
        "kv_weight",
        "kv_scale",
        "k_norm_weight",
        "o_scale",
        "router_bias",
        "shared_gate_up_scale",
        "shared_down_scale",
        "routed_gate_up_scale",
        "routed_down_scale",
        "row_valid",
        "mirror_kv_hidden",
    )
)

WELM_REQUIRED_INPUT_NAMES: frozenset[str] = frozenset(WELM_INPUT_NAMES) - WELM_OPTIONAL_INPUT_NAMES

# Exact 5 outputs (0..4) matching LightningWelmGqaMoe OpDef (all REQUIRED).
WELM_OUTPUT_NAMES: tuple[str, ...] = (
    "y",  # 0 REQUIRED BF16 [M, H]
    "kv_mirror_hidden_out",  # 1 REQUIRED BF16 [M, H] or [1] dummy when unused
    "route_ids",  # 2 REQUIRED INT32 [M, top_k]
    "route_weights",  # 3 REQUIRED FP32 [M, top_k]
    "status_out",  # 4 REQUIRED INT32 [4]
)

# Exact 15 integer attrs (0..14) matching LightningWelmGqaMoe OpDef.
WELM_INT_ATTR_NAMES: tuple[str, ...] = (
    "kv_mirror",
    "num_local_q_heads",
    "num_local_kv_heads",
    "head_dim",
    "rotary_dim",
    "num_routed_experts",
    "top_k",
    "norm_topk_prob",
    "moe_mode",
    "tokens_per_req",
    "reduce_attn_tp",
    "tp_world_size",
    "tp_rank",
    "ep_world_size",
    "ep_rank",
)

# Exact 5 float attrs (15..19) matching LightningWelmGqaMoe OpDef.
WELM_FLOAT_ATTR_NAMES: tuple[str, ...] = (
    "rms_norm_eps",
    "k_norm_eps",
    "softmax_scale",
    "routed_scaling_factor",
    "swiglu_limit",
)

# Exact 4 MC2 string attrs (20..23) matching LightningWelmGqaMoe OpDef.
WELM_MC2_STRING_ATTR_NAMES: tuple[str, ...] = (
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


def validate_welm_tp_world_size(tp_world_size: int) -> None:
    """Enforce WeLM-V4's 24-head TP divisibility constraint (TP in {1, 2, 4, 8}).

    Pure attention TP16 is invalid because 24 % 16 != 0; 16-card deployments
    must use DP2xTP8 (Routed-TP8) or DP8xTP2xEP16.
    """
    if isinstance(tp_world_size, bool) or not isinstance(tp_world_size, int):
        raise ValueError(f"tp_world_size must be an int, got {tp_world_size!r}")
    if tp_world_size == 16:
        raise ValueError(
            "WeLM-V4 has 24 query heads (24 % 16 != 0), so pure TP=16 is unsupported. "
            "For 16-card deployments use DP2xTP8 (tp_world_size=8, moe_mode=1) or "
            "DP8xTP2xEP16 (tp_world_size=2, ep_world_size=16, moe_mode=0)."
        )
    if tp_world_size not in WELM_VALID_TP_SIZES or WELM_NUM_Q_HEADS % tp_world_size != 0:
        raise ValueError(
            f"Unsupported WeLM tp_world_size={tp_world_size}: expected one of {WELM_VALID_TP_SIZES} "
            f"(must divide num_q_heads={WELM_NUM_Q_HEADS} and moe_inter_size={WELM_MOE_INTER_SIZE})."
        )


@dataclass(frozen=True)
class WelmLocalDims:
    """Per-rank attention and MoE dimensions derived from TP/EP topology."""

    num_local_q_heads: int
    num_local_kv_heads: int
    kv_head_start: int
    kv_head_end: int
    shared_inter_local: int
    moe_inter_local: int
    num_local_experts: int


def welm_local_dims(
    tp_world_size: int,
    *,
    tp_rank: int = 0,
    ep_world_size: int = 1,
    moe_mode: int = 1,
    num_q_heads: int = WELM_NUM_Q_HEADS,
    num_kv_heads: int = WELM_NUM_KV_HEADS,
    num_routed_experts: int = WELM_NUM_ROUTED_EXPERTS,
    shared_inter_size: int = WELM_SHARED_INTER_SIZE,
    moe_inter_size: int = WELM_MOE_INTER_SIZE,
) -> WelmLocalDims:
    """Compute local Q/KV head counts, KV head slice, and MoE shard widths."""
    validate_welm_tp_world_size(tp_world_size)
    if isinstance(tp_rank, bool) or not isinstance(tp_rank, int) or not 0 <= tp_rank < tp_world_size:
        raise ValueError(f"tp_rank must be in [0, {tp_world_size}), got {tp_rank!r}")
    if moe_mode not in (0, 1):
        raise ValueError(f"moe_mode must be 0 (EP) or 1 (Routed-TP), got {moe_mode!r}")
    if isinstance(ep_world_size, bool) or not isinstance(ep_world_size, int) or ep_world_size < 1:
        raise ValueError(f"ep_world_size must be >= 1, got {ep_world_size!r}")

    local_q = num_q_heads // tp_world_size
    if tp_world_size <= num_kv_heads:
        local_kv = num_kv_heads // tp_world_size
        kv_start = tp_rank * local_kv
        kv_end = kv_start + local_kv
    else:
        # TP4 / TP8 replicate each global KV head across tp_world_size // num_kv_heads ranks.
        local_kv = 1
        ranks_per_kv = tp_world_size // num_kv_heads
        kv_start = tp_rank // ranks_per_kv
        kv_end = kv_start + 1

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

    return WelmLocalDims(
        num_local_q_heads=local_q,
        num_local_kv_heads=local_kv,
        kv_head_start=kv_start,
        kv_head_end=kv_end,
        shared_inter_local=shared_inter_local,
        moe_inter_local=moe_inter_local,
        num_local_experts=num_local_experts,
    )


@dataclass(frozen=True)
class WelmLayerAttrs:
    """Complete 24-attribute payload for a single LightningWelmGqaMoe invocation."""

    # 15 int attrs (exact OpDef order)
    kv_mirror: int = 0
    num_local_q_heads: int = 12
    num_local_kv_heads: int = 1
    head_dim: int = WELM_HEAD_DIM
    rotary_dim: int = WELM_ROTARY_DIM
    num_routed_experts: int = WELM_NUM_ROUTED_EXPERTS
    top_k: int = WELM_TOP_K
    norm_topk_prob: int = 0
    moe_mode: int = 1
    tokens_per_req: int = 1
    reduce_attn_tp: int = 1
    tp_world_size: int = 2
    tp_rank: int = 0
    ep_world_size: int = 2
    ep_rank: int = 0
    # 5 float attrs (exact OpDef order)
    rms_norm_eps: float = 1e-6
    k_norm_eps: float = 1e-6
    softmax_scale: float = 0.0625
    routed_scaling_factor: float = 1.0
    swiglu_limit: float = 0.0
    # 4 MC2 string attrs (exact OpDef order)
    tp_group: str = ""
    ep_group: str = ""
    tp_algorithm: str = "AlltoAll=level0:fullmesh;level1:pairwise"
    ep_algorithm: str = "AlltoAll=level0:fullmesh;level1:pairwise"

    def validate(self) -> None:
        validate_welm_tp_world_size(self.tp_world_size)
        if not 0 <= self.tp_rank < self.tp_world_size:
            raise ValueError(f"tp_rank={self.tp_rank} out of range [0, {self.tp_world_size})")
        if self.kv_mirror not in (0, 1, 2):
            raise ValueError(f"kv_mirror must be 0, 1, or 2, got {self.kv_mirror}")
        if self.moe_mode not in (0, 1):
            raise ValueError(f"moe_mode must be 0 or 1, got {self.moe_mode}")
        if self.norm_topk_prob not in (0, 1):
            raise ValueError(f"norm_topk_prob must be 0 or 1, got {self.norm_topk_prob}")
        if self.reduce_attn_tp not in (0, 1):
            raise ValueError(f"reduce_attn_tp must be 0 or 1, got {self.reduce_attn_tp}")
        if self.head_dim <= 0 or self.head_dim % 32 != 0 or self.head_dim > 256:
            raise ValueError(f"invalid head_dim={self.head_dim}")
        if self.rotary_dim < 0 or self.rotary_dim > self.head_dim or self.rotary_dim % 16 != 0:
            raise ValueError(f"invalid rotary_dim={self.rotary_dim} for head_dim={self.head_dim}")
        if self.num_local_q_heads <= 0 or self.num_local_kv_heads <= 0:
            raise ValueError("num_local_q_heads and num_local_kv_heads must be positive")
        if self.num_local_q_heads % self.num_local_kv_heads != 0:
            raise ValueError(
                f"num_local_q_heads={self.num_local_q_heads} must be divisible by "
                f"num_local_kv_heads={self.num_local_kv_heads}"
            )
        if self.num_routed_experts <= 0 or self.num_routed_experts % 16 != 0:
            raise ValueError(f"invalid num_routed_experts={self.num_routed_experts}")
        if not 1 <= self.top_k <= self.num_routed_experts:
            raise ValueError(f"invalid top_k={self.top_k}")
        if self.tokens_per_req < 1:
            raise ValueError(f"tokens_per_req must be >= 1, got {self.tokens_per_req}")
        if self.ep_world_size < 1 or not 0 <= self.ep_rank < self.ep_world_size:
            raise ValueError(f"invalid ep_rank={self.ep_rank} for ep_world_size={self.ep_world_size}")
        if self.rms_norm_eps <= 0.0 or self.k_norm_eps <= 0.0 or self.softmax_scale <= 0.0:
            raise ValueError("rms_norm_eps, k_norm_eps, and softmax_scale must be positive")
        if self.swiglu_limit < 0.0:
            raise ValueError(f"swiglu_limit must be >= 0.0, got {self.swiglu_limit}")

    def to_int_attrs(self) -> list[int]:
        """Serialize the 15 integer attributes in exact OpDef order."""
        self.validate()
        return [int(getattr(self, name)) for name in WELM_INT_ATTR_NAMES]

    def to_float_attrs(self) -> list[float]:
        """Serialize the 5 float attributes in exact OpDef order."""
        self.validate()
        return [float(getattr(self, name)) for name in WELM_FLOAT_ATTR_NAMES]

    def to_mc2_strings(self) -> tuple[str, str, str, str]:
        """Serialize the 4 MC2 string attributes in exact OpDef order."""
        return (self.tp_group, self.ep_group, self.tp_algorithm, self.ep_algorithm)

    def select_tiling_key(self, rows: int, *, exp_int8: bool = True) -> int:
        """Mirror host tiling key selection from lightning_welm_gqa_moe_tiling.cpp."""
        if rows <= 0 or rows > WELM_MAX_TBATCH_ROWS or rows % self.tokens_per_req != 0:
            raise ValueError(
                f"rows={rows} must be in [1, {WELM_MAX_TBATCH_ROWS}] and divisible by "
                f"tokens_per_req={self.tokens_per_req}"
            )
        if self.tokens_per_req > 1:
            return WELM_TILING_KEY_MTP_TBATCH
        if rows <= WELM_MAX_T1_ROWS and exp_int8:
            return WELM_TILING_KEY_COMPACT_T1
        return WELM_TILING_KEY_GENERAL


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


def make_dummy_mirror_hidden_out(
    device: torch.device | str,
    *,
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Allocate a 1-element dummy tensor for REQUIRED kv_mirror_hidden_out when unused.

    The OpDef marks kv_mirror_hidden_out REQUIRED for CANN 9.2.1 aclnn_inner safety;
    when numel < rows * hidden, host tiling sets writeMirrorHiddenOut=0 (0 HBM writes).
    """
    buf = aligned_empty((1,), dtype, device)
    buf.zero_()
    return buf


def pack_welm_inputs(
    mapping: Mapping[str, torch.Tensor | None],
    *,
    kv_mirror: int = 0,
) -> list[torch.Tensor | None]:
    """Validate and order the 31 inputs for LightningWelmGqaMoe."""
    if kv_mirror not in (0, 1, 2):
        raise ValueError(f"kv_mirror must be 0, 1, or 2, got {kv_mirror}")
    unknown = set(mapping.keys()) - set(WELM_INPUT_NAMES)
    if unknown:
        raise ValueError(f"unknown LightningWelmGqaMoe input keys: {sorted(unknown)}")

    packed: list[torch.Tensor | None] = []
    for name in WELM_INPUT_NAMES:
        tensor = mapping.get(name)
        if tensor is None:
            if name in WELM_REQUIRED_INPUT_NAMES:
                raise ValueError(f"missing required LightningWelmGqaMoe input: {name}")
            if name == "kv_weight" and kv_mirror != 1:
                raise ValueError(f"kv_weight is required when kv_mirror={kv_mirror}")
            if name == "mirror_kv_hidden" and kv_mirror == 2:
                raise ValueError("mirror_kv_hidden is required when kv_mirror=2")
            packed.append(None)
            continue
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"LightningWelmGqaMoe input {name} must be a torch.Tensor or None")
        if not tensor.is_contiguous():
            raise ValueError(f"LightningWelmGqaMoe input {name} must be contiguous")
        packed.append(tensor)

    if len(packed) != len(WELM_INPUT_NAMES):
        raise AssertionError("packed input length mismatch")
    return packed


def pack_welm_outputs(
    mapping: Mapping[str, torch.Tensor | None],
    *,
    rows: int,
    hidden_size: int = WELM_HIDDEN_SIZE,
    top_k: int = WELM_TOP_K,
    device: torch.device | str | None = None,
    export_mirror_hidden: bool = False,
) -> list[torch.Tensor]:
    """Validate and order the 5 REQUIRED outputs for LightningWelmGqaMoe."""
    unknown = set(mapping.keys()) - set(WELM_OUTPUT_NAMES)
    if unknown:
        raise ValueError(f"unknown LightningWelmGqaMoe output keys: {sorted(unknown)}")

    y = mapping.get("y")
    if not isinstance(y, torch.Tensor):
        raise ValueError("missing required LightningWelmGqaMoe output: y")
    if tuple(y.shape) != (rows, hidden_size) or y.dtype != torch.bfloat16 or not y.is_contiguous():
        raise ValueError(f"output y must be contiguous BF16 {(rows, hidden_size)}, got {y.dtype} {tuple(y.shape)}")
    target_device = y.device if device is None else device

    mirror_out = mapping.get("kv_mirror_hidden_out")
    if mirror_out is None:
        if export_mirror_hidden:
            raise ValueError("kv_mirror_hidden_out must be provided when export_mirror_hidden=True")
        mirror_out = make_dummy_mirror_hidden_out(target_device)
    else:
        expected_mirror = (rows, hidden_size) if export_mirror_hidden else None
        if mirror_out.dtype != torch.bfloat16 or not mirror_out.is_contiguous():
            raise ValueError("kv_mirror_hidden_out must be contiguous BF16")
        if expected_mirror is not None and tuple(mirror_out.shape) != expected_mirror:
            raise ValueError(
                f"export_mirror_hidden=True requires kv_mirror_hidden_out shape {expected_mirror}, "
                f"got {tuple(mirror_out.shape)}"
            )
        if not export_mirror_hidden and mirror_out.numel() >= rows * hidden_size:
            raise ValueError(
                "non-exporting layer received full-sized kv_mirror_hidden_out; pass a [1] dummy tensor "
                "so host tiling disables writeMirrorHiddenOut"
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
        or status_out.numel() < WELM_STATUS_WORDS
        or status_out.dtype != torch.int32
        or not status_out.is_contiguous()
    ):
        raise ValueError(f"output status_out must be contiguous 1D INT32 with >= {WELM_STATUS_WORDS} elements")

    return [y, mirror_out, route_ids, route_weights, status_out]


@dataclass(frozen=True)
class WelmStatusDiagnostics:
    """Decoded 4-word status_out slab emitted by AIV0 (WriteStatusAiv0)."""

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
        raise RuntimeError(f"LightningWelmGqaMoe kernel error ({prefix}{self.summary})")


def decode_welm_status(status_out: torch.Tensor | Sequence[int]) -> WelmStatusDiagnostics:
    """Decode the 4-word INT32 status_out diagnostics tensor."""
    if isinstance(status_out, torch.Tensor):
        if status_out.numel() < WELM_STATUS_WORDS:
            raise ValueError(f"status_out must have >= {WELM_STATUS_WORDS} elements, got {status_out.numel()}")
        words = [int(v) for v in status_out.detach().reshape(-1)[:WELM_STATUS_WORDS].cpu().tolist()]
    else:
        if len(status_out) < WELM_STATUS_WORDS:
            raise ValueError(f"status_out sequence must have >= {WELM_STATUS_WORDS} ints, got {len(status_out)}")
        words = [int(status_out[i]) for i in range(WELM_STATUS_WORDS)]
    return WelmStatusDiagnostics(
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
    out_block_table: torch.Tensor | None = None,
    out_slot_mapping: torch.Tensor | None = None,
    out_seq_lens: torch.Tensor | None = None,
    out_positions: torch.Tensor | None = None,
    out_row_valid: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Stage pad_partial metadata for T=1 (Key-30) or T>1 MTP verify (Key-31).

    Guarantees:
      - seq_lens is clamped to >= 1 across all padded request slots.
      - Inactive padded slot_mapping entries are set to -1 (zero KV cache writes).
      - row_valid is 1 for active token rows [0 .. active_reqs*T) and 0 for padded rows.
      - positions are clamped >= 0 on padded slots to keep cos_sin_cache lookup in-bounds.
    """
    if tokens_per_req < 1:
        raise ValueError(f"tokens_per_req must be >= 1, got {tokens_per_req}")
    if padded_reqs < 1 or not 0 <= active_reqs <= padded_reqs:
        raise ValueError(f"invalid active_reqs={active_reqs} for padded_reqs={padded_reqs}")
    padded_tokens = padded_reqs * tokens_per_req
    active_tokens = active_reqs * tokens_per_req
    if padded_tokens > WELM_MAX_TBATCH_ROWS:
        raise ValueError(
            f"padded_tokens={padded_tokens} (padded_reqs={padded_reqs} * T={tokens_per_req}) "
            f"exceeds WELM_MAX_TBATCH_ROWS={WELM_MAX_TBATCH_ROWS}"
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

    return {
        "block_table": bt_buf,
        "slot_mapping": sl_buf,
        "seq_lens": sq_buf,
        "positions": pos_buf,
        "row_valid": rv_buf,
    }


@dataclass(frozen=True)
class WelmKvMirrorTopology:
    """Exact U-shaped KV-Mirror pairing for 48L (WeLM-80B) and 78L (WeLM-130B) backbones.

    For WeLM-80B-A3B (48 MoE + 1 MTP = 49 layers):
      - Shallow sources: L0..L15 (16 layers, kv_mirror=0, export h_norm when mode=2)
      - Middle unmirrored: L16..L32 (17 layers, kv_mirror=0)
      - Deep mirrored: L33..L47 + MTP L48 (16 layers, kv_mirror=mode), source(i) = 48 - i

    For WeLM-130B-A4.9B (78 MoE + 1 MTP = 79 layers):
      - Shallow sources: L0..L25 (26 layers, kv_mirror=0)
      - Middle unmirrored: L26..L52 (27 layers, kv_mirror=0)
      - Deep mirrored: L53..L77 + MTP L78 (26 layers, kv_mirror=mode), source(i) = 78 - i
    """

    num_decoder_layers: int
    kv_mirror_mode: int = 2
    include_mtp: bool = True

    def __post_init__(self) -> None:
        if self.num_decoder_layers < 3 or self.num_decoder_layers % 3 != 0:
            raise ValueError(
                f"WeLM KV-Mirror requires num_decoder_layers >= 3 and divisible by 3, got {self.num_decoder_layers}"
            )
        if self.kv_mirror_mode not in (0, 1, 2):
            raise ValueError(f"kv_mirror_mode must be 0, 1, or 2, got {self.kv_mirror_mode}")

    @property
    def total_layers(self) -> int:
        return self.num_decoder_layers + (1 if self.include_mtp else 0)

    @property
    def num_mirror_pairs(self) -> int:
        return self.num_decoder_layers // 3

    @property
    def shallow_source_layers(self) -> tuple[int, ...]:
        return tuple(range(0, self.num_mirror_pairs))

    @property
    def deep_mirrored_layers(self) -> tuple[int, ...]:
        start = self.total_layers - self.num_mirror_pairs
        return tuple(range(start, self.total_layers))

    @property
    def middle_unmirrored_layers(self) -> tuple[int, ...]:
        start = self.num_mirror_pairs
        end = self.total_layers - self.num_mirror_pairs
        return tuple(range(start, end))

    def source_layer_for(self, target_layer: int) -> int | None:
        """Return the paired shallow source layer j for deep mirrored layer i, else None."""
        if not 0 <= target_layer < self.total_layers:
            raise ValueError(f"layer_idx={target_layer} out of range [0, {self.total_layers})")
        if self.kv_mirror_mode == 0:
            return None
        deep_start = self.total_layers - self.num_mirror_pairs
        if target_layer < deep_start:
            return None
        return (self.total_layers - 1) - target_layer

    def layer_kv_mirror_mode(self, layer_idx: int) -> int:
        """Return effective kernel kv_mirror attr (0, 1, or 2) for layer_idx."""
        if not 0 <= layer_idx < self.total_layers:
            raise ValueError(f"layer_idx={layer_idx} out of range [0, {self.total_layers})")
        if self.kv_mirror_mode == 0:
            return 0
        return self.kv_mirror_mode if self.source_layer_for(layer_idx) is not None else 0

    def exports_mirror_hidden(self, layer_idx: int) -> bool:
        """Return True iff layer_idx writes h_norm into WelmMirrorHiddenPool."""
        if not 0 <= layer_idx < self.total_layers:
            raise ValueError(f"layer_idx={layer_idx} out of range [0, {self.total_layers})")
        return self.kv_mirror_mode == 2 and layer_idx < self.num_mirror_pairs

    def mirror_slot_for_source(self, source_layer: int) -> int | None:
        """Return pool slot index [0 .. num_mirror_pairs) for a shallow source layer."""
        if 0 <= source_layer < self.num_mirror_pairs:
            return source_layer
        return None


class WelmMirrorHiddenPool:
    """Static max-M backing pool mapping shallow source exports to deep KV-Mirror layers.

    For kv_mirror_mode == 2, allocates a single contiguous [num_pairs, max_rows, H] BF16
    slab (e.g. 16 MiB at M=256 for WeLM-80B, 26 MiB for WeLM-130B) shared across all
    FULL ACLGraph buckets via prefix slices [:rows].
    For kv_mirror_mode in (0, 1), allocates 0 hidden staging slots and returns a [1] dummy
    tensor for kv_mirror_hidden_out.
    """

    def __init__(
        self,
        topology: WelmKvMirrorTopology,
        *,
        max_rows: int,
        hidden_size: int = WELM_HIDDEN_SIZE,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        if max_rows < 1 or max_rows > WELM_MAX_TBATCH_ROWS:
            raise ValueError(f"max_rows must be in [1, {WELM_MAX_TBATCH_ROWS}], got {max_rows}")
        self.topology = topology
        self.max_rows = max_rows
        self.hidden_size = hidden_size
        self.device = torch.device(device)
        self.dtype = dtype
        self.dummy_out = make_dummy_mirror_hidden_out(self.device, dtype=dtype)
        self._slots: list[torch.Tensor] = []
        if topology.kv_mirror_mode == 2:
            for _ in range(topology.num_mirror_pairs):
                slot = aligned_empty((max_rows, hidden_size), dtype, self.device)
                slot.zero_()
                self._slots.append(slot)

    @property
    def num_allocated_slots(self) -> int:
        return len(self._slots)

    def export_buffer_for(self, layer_idx: int, rows: int) -> torch.Tensor:
        """Return kv_mirror_hidden_out binding for layer_idx at packed row count M."""
        if not 1 <= rows <= self.max_rows:
            raise ValueError(f"rows={rows} exceeds pool capacity max_rows={self.max_rows}")
        if self.topology.exports_mirror_hidden(layer_idx):
            slot = self.topology.mirror_slot_for_source(layer_idx)
            assert slot is not None
            return self._slots[slot][:rows]
        return self.dummy_out

    def mirror_input_for(self, layer_idx: int, rows: int) -> torch.Tensor | None:
        """Return mirror_kv_hidden input tensor for layer_idx (only when kv_mirror_mode==2)."""
        if not 1 <= rows <= self.max_rows:
            raise ValueError(f"rows={rows} exceeds pool capacity max_rows={self.max_rows}")
        if self.topology.kv_mirror_mode != 2:
            return None
        source = self.topology.source_layer_for(layer_idx)
        if source is None:
            return None
        slot = self.topology.mirror_slot_for_source(source)
        assert slot is not None
        return self._slots[slot][:rows]

    def shared_kv_source_layer(self, layer_idx: int) -> int | None:
        """Return paired shallow source layer for kv_mirror=1 shared-cache aliasing."""
        if self.topology.kv_mirror_mode != 1:
            return None
        return self.topology.source_layer_for(layer_idx)

    def reset(self) -> None:
        """Zero all allocated mirror hidden slots (e.g. before graph capture)."""
        for slot in self._slots:
            slot.zero_()
