# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Names and storage helpers for the MegaKernelMc2 Torch ABI.

The order must match the generated ACLNN header and the Torch extension.
Aligned allocations include the tail required by the extension's DMA checks.
"""

import hashlib
import json
import math
import operator
from dataclasses import dataclass
from typing import Any

import regex as re
import torch

MC2_INPUT_NAMES = (
    "x",
    "hc_fn",
    "hc_scale",
    "hc_base",
    "post_h_res",
    "post_h_out",
    "post_h_post",
    "norm_weight",
    "projection_weight",
    "conv_weight",
    "conv_state",
    "raw_gate",
    "recurrent_state",
    "cu_seqlens",
    "state_indices",
    "a_log",
    "dt_bias",
    "g_b_weight",
    "o_norm_weight",
    "o_weight",
    "f_b_weight",
    "ffn_c0_diagnostic",
    "ffn_hc_fn",
    "ffn_hc_scale",
    "ffn_hc_base",
    "ffn_norm_weight",
    "router_weight",
    "router_bias",
    "expert_weight",
    "expert_channel_scale",
    "expert_down_weight",
    "expert_down_channel_scale",
    "top8_rows",
    "top8_expert_ids",
    "top8_permutation",
    "batch_expert_weight",
    "batch_expert_channel_scale",
    "batch_expert_down_weight",
    "batch_expert_down_channel_scale",
    "o_quant_weight",
    "o_quant_channel_scale",
    "in_projection_scale",
    "g_projection_scale",
    "o_projection_scale",
    "f_projection_scale",
)

ATTR_NAMES = (
    "hc_mult",
    "hc_sinkhorn_iters",
    "hc_eps",
    "norm_eps",
    "layer_rms_eps",
    "stage_limit",
    "conv_slot",
    "lower_bound",
    "output_norm_eps",
    "ffn_hc_eps",
    "ffn_norm_eps",
    "ffn_layer_rms_eps",
    "mhc_post_mult_value",
    "router_mode",
    "expert_id",
    "route_ordinal",
    "down_expert_id",
    "ep_world_size",
)

_ALIGNMENT_BYTES = 512
_TAIL_BYTES = 512
_MODEL_HIDDEN = 4096
_ROUTED_INTERMEDIATE = 2048
_ROUTED_EXPERTS = 288

# Kernel-side fast-production flags wired over ACLNN propagation_rounds.
MOE_SKIP_UNUSED_DIAG_OUTPUTS_FLAG = 1 << 8
SKIP_UNUSED_DIAG_TAG = 1 << 27
DENSE_TP_TAG = 1 << 26
IN_PROJ_SHIFTED_FAGA_TAG = 1 << 23

# 17 diagnostic outputs never written by the kernel under routed_moe_tp && skip_unused_diag_outputs
# (1.28 MiB/row = 82 MiB/bank at rows=64); safe to stub with distinct 512B-aligned 1-tile tensors.
KDA_UNWRITTEN_DIAG_OUTPUT_INDICES = (28, 30, 31, 32, 33, 34, 36, 38, 39, 40, 42, 43, 44, 45, 46, 47, 48)
V6_2D_NZ_WEIGHT_FIELDS = frozenset(
    (
        "hc_fn",
        "ffn_hc_fn",
        "projection_weight",
        "f_b_weight",
        "g_b_weight",
        "router_weight",
        "expert_weight",
        "expert_down_weight",
    )
)


def shifted_in_proj_rows(heads: int) -> int:
    """Return 16-col fractal-aligned in_proj row count with zero-pad placed right after beta."""
    if isinstance(heads, bool) or not isinstance(heads, int) or not 1 <= heads <= 64:
        raise ValueError("heads must be in 1..64")
    qkv_beta = 385 * heads
    aligned_qkv_beta = ((qkv_beta + 15) // 16) * 16
    return aligned_qkv_beta + 256


def aligned_empty(shape, dtype, device):
    """Allocate positive contiguous storage aligned to the Torch MC2 ABI."""
    if any(not isinstance(dim, int) or isinstance(dim, bool) or dim <= 0 for dim in shape):
        raise ValueError("MC2 buffer dimensions must be positive")
    element_bytes = torch.empty((), dtype=dtype).element_size()
    if _ALIGNMENT_BYTES % element_bytes:
        raise ValueError("dtype element size is incompatible with MC2 alignment")
    count = math.prod(shape)
    reserve = (_ALIGNMENT_BYTES + _TAIL_BYTES) // element_bytes
    storage = torch.empty(count + reserve, dtype=dtype, device=device)
    delta = (-storage.data_ptr()) % _ALIGNMENT_BYTES
    if delta % element_bytes:
        raise RuntimeError("allocator returned an unsupported pointer alignment")
    first = delta // element_bytes
    return storage.narrow(0, first, count).view(shape)


def aligned_copy(tensor):
    """Copy a tensor to an independently owned, padded MC2 buffer."""
    if not isinstance(tensor, torch.Tensor):
        raise TypeError("MC2 buffer must be a tensor")
    result = aligned_empty(tuple(tensor.shape), tensor.dtype, tensor.device)
    result.copy_(tensor)
    return result


def _is_nz(tensor):
    if not isinstance(tensor, torch.Tensor) or tensor.device.type != "npu":
        return False
    import torch_npu

    return int(torch_npu.get_npu_format(tensor)) == 29


def routed_tp_intermediate_width(tp_size: int) -> int:
    """Return local W_tp = 2048 // tp_size for valid Routed MoE-TP sizes (2, 4, 8, 16)."""
    if (
        type(tp_size) is not int
        or not 2 <= tp_size <= 16
        or _ROUTED_INTERMEDIATE % tp_size != 0
        or (_ROUTED_INTERMEDIATE // tp_size) % 128 != 0
    ):
        raise ValueError(f"routed MoE-TP requires tp_size in {{2, 4, 8, 16}}, got {tp_size!r}")
    return _ROUTED_INTERMEDIATE // tp_size


def validate_expert_bank(
    inputs,
    rank,
    world,
    layout,
    *,
    shared_width=2048,
    expert_interleave: bool = False,
    routed_moe_tp: bool = False,
    tp_size: int = 1,
    dense_tp: bool = False,
):
    """Validate the BF16/W8A8 expert partition and layout contract (EP, Routed MoE-TP, or Dense KDA TP)."""
    if (
        isinstance(rank, bool)
        or isinstance(world, bool)
        or not isinstance(rank, int)
        or not isinstance(world, int)
        or not 1 <= world <= 256
        or not 0 <= rank < world
        or layout not in ("replicated", "sharded")
        or type(routed_moe_tp) is not bool
        or type(dense_tp) is not bool
    ):
        raise ValueError("invalid expert partition or layout")
    if dense_tp and not routed_moe_tp:
        raise ValueError("dense_tp requires routed_moe_tp=True")
    if routed_moe_tp:
        if rank != 0 or world != 1 or expert_interleave:
            raise ValueError("routed MoE-TP requires ep_rank=0, ep_world=1, and expert_interleave=False")
        w_tp = routed_tp_intermediate_width(tp_size)
        if dense_tp:
            if not (128 <= shared_width <= 2048 and shared_width % 128 == 0):
                raise ValueError(f"dense KDA TP requires 128-aligned shared_width in 128..2048, got {shared_width!r}")
        elif shared_width != w_tp:
            raise ValueError(f"routed MoE-TP requires shared_width == W_tp ({w_tp}), got {shared_width!r}")
        count = _ROUTED_EXPERTS
    else:
        lo, hi = expert_partition(rank, world, expert_interleave=expert_interleave)
        count = hi - lo if layout == "sharded" else _ROUTED_EXPERTS
    weight_names = ("expert_weight", "expert_down_weight", "batch_expert_weight", "batch_expert_down_weight")
    scale_names = (
        "expert_channel_scale",
        "expert_down_channel_scale",
        "batch_expert_channel_scale",
        "batch_expert_down_channel_scale",
    )
    first = inputs.get(weight_names[0])
    if not isinstance(first, torch.Tensor) or first.dtype not in (torch.bfloat16, torch.int8):
        raise ValueError("expert weights must be BF16 or INT8")
    if routed_moe_tp and first.dtype != torch.int8:
        raise ValueError("routed MoE-TP requires W8A8 INT8 experts (BF16 unsupported)")
    for name in weight_names:
        tensor = inputs.get(name)
        if not isinstance(tensor, torch.Tensor) or tensor.dtype != first.dtype:
            raise ValueError(f"expert weight dtype mismatch: {name}")
    if first.dtype == torch.bfloat16:
        if any(inputs.get(name) is not None for name in scale_names):
            raise ValueError("BF16 experts must not supply channel scales")
    else:
        for name in ("expert_channel_scale", "batch_expert_channel_scale"):
            tensor = inputs.get(name)
            if not isinstance(tensor, torch.Tensor) or tensor.dtype != torch.float32:
                raise ValueError(f"INT8 experts require FP32 scale: {name}")
        shared_down = inputs.get("expert_down_channel_scale")
        routed_down = inputs.get("batch_expert_down_channel_scale")
        if (
            not isinstance(shared_down, torch.Tensor)
            or not isinstance(routed_down, torch.Tensor)
            or shared_down.dtype not in (torch.float32, torch.bfloat16)
            or routed_down.dtype != shared_down.dtype
        ):
            raise ValueError("INT8 shared and routed down scales must have the same BF16 or FP32 dtype")

    up = inputs["batch_expert_weight"]
    down = inputs["batch_expert_down_weight"]
    nz_up, nz_down = _is_nz(up), _is_nz(down)
    if dense_tp:
        shapes = {
            "expert_weight": (2 * shared_width, _MODEL_HIDDEN),
            "expert_down_weight": (_MODEL_HIDDEN, shared_width),
            "expert_channel_scale": (2 * shared_width,),
            "expert_down_channel_scale": (_MODEL_HIDDEN,),
        }
        for dummy_name in (
            "batch_expert_weight",
            "batch_expert_down_weight",
            "batch_expert_channel_scale",
            "batch_expert_down_channel_scale",
        ):
            dummy = inputs[dummy_name]
            if dummy.ndim < 1 or dummy.numel() < 1 or not dummy.is_contiguous():
                raise ValueError(f"invalid dense_tp placeholder tensor: {dummy_name}")
    elif routed_moe_tp:
        if nz_up != nz_down:
            raise ValueError("routed expert weights require paired native [E,K,N] FRACTAL_NZ or paired ND")
        shapes = {
            "expert_weight": (2 * w_tp, _MODEL_HIDDEN),
            "expert_down_weight": (_MODEL_HIDDEN, w_tp),
            "batch_expert_weight": (count, _MODEL_HIDDEN, 2 * w_tp),
            "batch_expert_down_weight": (count, w_tp, _MODEL_HIDDEN),
            "expert_channel_scale": (2 * w_tp,),
            "expert_down_channel_scale": (_MODEL_HIDDEN,),
            "batch_expert_channel_scale": (count, 2 * w_tp),
            "batch_expert_down_channel_scale": (count, _MODEL_HIDDEN),
        }
    else:
        native = tuple(down.shape) == (count, _ROUTED_INTERMEDIATE, _MODEL_HIDDEN)
        if nz_up != nz_down or (nz_up and not native):
            raise ValueError("routed expert weights require paired native [E,K,N] FRACTAL_NZ or paired ND")
        down_shape = (
            (count, _ROUTED_INTERMEDIATE, _MODEL_HIDDEN) if native else (count, _MODEL_HIDDEN, _ROUTED_INTERMEDIATE)
        )
        shapes = {
            "expert_weight": (2 * shared_width, _MODEL_HIDDEN),
            "expert_down_weight": (_MODEL_HIDDEN, shared_width),
            "batch_expert_weight": (count, _MODEL_HIDDEN, _MODEL_HIDDEN),
            "batch_expert_down_weight": down_shape,
        }
        if first.dtype == torch.int8:
            shapes.update(
                expert_channel_scale=(2 * shared_width,),
                expert_down_channel_scale=(_MODEL_HIDDEN,),
                batch_expert_channel_scale=(count, _MODEL_HIDDEN),
                batch_expert_down_channel_scale=(count, _MODEL_HIDDEN),
            )
    for name, shape in shapes.items():
        tensor = inputs[name]
        if tuple(tensor.shape) != shape or not tensor.is_contiguous():
            raise ValueError(f"invalid {layout} expert tensor: {name}")


PROTOCOL = "stage24-v9-tp1-ep-no-padding-bf16-w8a8-v1"
PADDING_PROTOCOL = "stage25-tp1-ep-padding-bf16-w8a8-v2"
SHARDED_SHARED_PROTOCOL = "stage26-overlap-tp-ep-padded-shared-v1"
GRID_PROTOCOL = "stage27-tp-ep-grid-padded-shared-v1"
NATIVE_SHARED_PROTOCOL = "stage28-tp-ep-grid-native-shared-v1"
GENERAL_PROTOCOL = "stage29-irregular-tp-ep-native-shared-v1"

PROTOCOL_STAGE_MAP = {
    PROTOCOL: 24,
    PADDING_PROTOCOL: 25,
    SHARDED_SHARED_PROTOCOL: 26,
    GRID_PROTOCOL: 27,
    NATIVE_SHARED_PROTOCOL: 28,
    GENERAL_PROTOCOL: 29,
}

_HEX256_RE = re.compile(r"^[0-9a-f]{64}$")

PROJECTION_PAIRS = (
    ("projection_weight", "in_projection_scale"),
    ("g_b_weight", "g_projection_scale"),
    ("o_weight", "o_projection_scale"),
    ("f_b_weight", "f_projection_scale"),
)

INT_ATTR_NAMES = (
    "hc_mult",
    "hc_sinkhorn_iters",
    "stage_limit",
    "conv_slot",
    "router_mode",
    "expert_id",
    "route_ordinal",
    "down_expert_id",
    "ep_world_size",
)

FLOAT_ATTR_NAMES = tuple(name for name in ATTR_NAMES if name not in INT_ATTR_NAMES)

STATUS_OUTPUT_INDICES = (8, 25, 29, 41, 49)
NON_STATUS_OUTPUT_INDICES = tuple(idx for idx in range(50) if idx not in STATUS_OUTPUT_INDICES)

MODEL_FIELDS = (
    "hc_fn",
    "hc_scale",
    "hc_base",
    "norm_weight",
    "projection_weight",
    "conv_weight",
    "a_log",
    "dt_bias",
    "g_b_weight",
    "o_norm_weight",
    "o_weight",
    "f_b_weight",
    "ffn_hc_fn",
    "ffn_hc_scale",
    "ffn_hc_base",
    "ffn_norm_weight",
    "router_weight",
    "router_bias",
    "expert_weight",
    "expert_channel_scale",
    "expert_down_weight",
    "expert_down_channel_scale",
    "in_projection_scale",
    "g_projection_scale",
    "o_projection_scale",
    "f_projection_scale",
    "o_quant_weight",
    "o_quant_channel_scale",
)

HEAD_FIELDS = frozenset(
    (
        "projection_weight",
        "conv_weight",
        "a_log",
        "dt_bias",
        "g_b_weight",
        "o_weight",
        "f_b_weight",
        "in_projection_scale",
        "g_projection_scale",
        "o_projection_scale",
        "f_projection_scale",
    )
)

SHARED_FIELDS = frozenset(
    (
        "expert_weight",
        "expert_channel_scale",
        "expert_down_weight",
        "expert_down_channel_scale",
    )
)

_SUPPORTED_DTYPES = frozenset((torch.bfloat16, torch.float32, torch.int32, torch.int8))

_BASE_OUTPUT_DTYPES_0_14 = (
    torch.bfloat16,
    torch.float32,
    torch.float32,
    torch.bfloat16,
    torch.bfloat16,
    torch.bfloat16,
    torch.bfloat16,
    torch.bfloat16,
    torch.int32,
    torch.bfloat16,
    torch.bfloat16,
    torch.bfloat16,
    torch.bfloat16,
    torch.bfloat16,
    torch.bfloat16,
)

_EXTRA_OUTPUT_SPECS_15_49 = (
    (16384, torch.bfloat16),
    (4096, torch.bfloat16),
    (128, torch.float32),
    (128, torch.float32),
    (4096, torch.bfloat16),
    (384, torch.float32),
    (128, torch.float32),
    (128, torch.int32),
    (128, torch.int32),
    (128, torch.int32),
    (128, torch.int32),
    (4096, torch.int8),
    (128, torch.float32),
    (4096, torch.int32),
    (128, torch.int32),
    (4096, torch.float32),
    (2048, torch.float32),
    (2048, torch.int8),
    (128, torch.float32),
    (4096, torch.int32),
    (4096, torch.bfloat16),
    (4096, torch.float32),
    (4096, torch.bfloat16),
    (256, torch.bfloat16),
    (4096, torch.float32),
    (4096, torch.bfloat16),
    (128, torch.int32),
    (32768, torch.int32),
    (32768, torch.float32),
    (16384, torch.float32),
    (16384, torch.int8),
    (1024, torch.float32),
    (32768, torch.int32),
    (32768, torch.bfloat16),
    (128, torch.int32),
)

is_fractal_nz = _is_nz


@dataclass(frozen=True)
class StepIdentity:
    layer: int
    step: int
    model_digest: str
    local_tokens_digest: str

    def validate(self) -> None:
        for val in (self.layer, self.step):
            if isinstance(val, bool) or not isinstance(val, int) or not 0 <= val < 2**31:
                raise ValueError("layer and step must be nonnegative int32")
        for digest in (self.model_digest, self.local_tokens_digest):
            if not isinstance(digest, str) or not _HEX256_RE.fullmatch(digest):
                raise ValueError("identity digests must be lowercase SHA256")


@dataclass(frozen=True)
class ReviewedAbi:
    generated_header_sha256: str
    protocol: str
    max_rows_per_source: int
    max_total_rows: int
    variable_rows: bool
    zero_rows: bool
    output_count: int

    def validate(self) -> None:
        if not isinstance(self.generated_header_sha256, str) or not _HEX256_RE.fullmatch(self.generated_header_sha256):
            raise ValueError("invalid reviewed generated header SHA256")
        if (
            self.protocol not in PROTOCOL_STAGE_MAP
            or type(self.variable_rows) is not bool
            or type(self.zero_rows) is not bool
            or (self.protocol in (PROTOCOL, SHARDED_SHARED_PROTOCOL) and (self.variable_rows or self.zero_rows))
            or self.output_count != 50
        ):
            raise ValueError("unsupported independent EP protocol/ABI or zero-row policy")
        for limit in (self.max_rows_per_source, self.max_total_rows):
            if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
                raise ValueError("invalid verified per-source / aggregate row capacity")

    def supports_tbatch_packed_rows(self, packed_rows: int, world: int) -> bool:
        """Return True iff Key-31 packed M=B*T rows fits the reviewed ABI and 256-row cap."""
        if (
            isinstance(packed_rows, bool)
            or not isinstance(packed_rows, int)
            or isinstance(world, bool)
            or not isinstance(world, int)
            or packed_rows < 1
            or world < 1
        ):
            return False
        effective_max = max(self.max_rows_per_source, MTP_TBATCH_MAX_PACKED_ROWS)
        return (
            packed_rows <= MTP_TBATCH_MAX_PACKED_ROWS
            and packed_rows <= effective_max
            and packed_rows * world <= max(self.max_total_rows, MTP_TBATCH_MAX_PACKED_ROWS * world)
        )


# Key-31 (L3 T>1 MTP Batch-Verification Fusion) additive ABI extensions.
# Base Key-30 (T=1) tuples (MC2_INPUT_NAMES, ATTR_NAMES, INT_ATTR_NAMES, MLA_INPUT_NAMES,
# MLA_OUTPUT_NAMES, MLA_INT_ATTR_NAMES) remain frozen for 100% backward compatibility.
MTP_TBATCH_TILING_KEY = 31
MTP_TBATCH_SUPPORTED_T = (2, 3, 4)
MTP_TBATCH_MAX_PACKED_ROWS = 256

# Exact host propagation_rounds (attr idx 23) bit-packed ABI in lightning_glm_kda_moe_tiling.cpp
# and mega_routed_tp_tiling.h: bits [20..22] carry tBatch (0 or 1 -> Key-30 T=1; 2..4 -> Key-31 T).
# Zero OpDef ABI changes: preserves 45 inputs / 50 outputs / 9 int_attrs / 9 float_attrs.
KDA_PROP_ROUNDS_TBATCH_SHIFT = 20
KDA_PROP_ROUNDS_TBATCH_MASK = 0x7


def pack_kda_propagation_rounds(base_propagation_rounds: int, *, tokens_per_req: int = 1) -> int:
    """Pack Key-31 tBatch (2..4) into propagation_rounds bits [20..22] (T=1 returns base unchanged)."""
    if (
        isinstance(base_propagation_rounds, bool)
        or not isinstance(base_propagation_rounds, int)
        or base_propagation_rounds <= 0
    ):
        raise ValueError(f"KDA base_propagation_rounds must be a positive int, got {base_propagation_rounds!r}")
    if isinstance(tokens_per_req, bool) or not isinstance(tokens_per_req, int) or not 1 <= tokens_per_req <= 4:
        raise ValueError(f"KDA tokens_per_req must be in 1..4, got {tokens_per_req!r}")
    if tokens_per_req <= 1:
        return base_propagation_rounds
    tbatch_bits = (tokens_per_req & KDA_PROP_ROUNDS_TBATCH_MASK) << KDA_PROP_ROUNDS_TBATCH_SHIFT
    cleared = base_propagation_rounds & ~(KDA_PROP_ROUNDS_TBATCH_MASK << KDA_PROP_ROUNDS_TBATCH_SHIFT)
    return cleared | tbatch_bits


KDA_TBATCH_OPTIONAL_INPUT_NAMES = (
    "spec_rec_slots",
    "conv_offsets",
    "kda_replay_pool",
)
KDA_TBATCH_INPUT_NAMES = MC2_INPUT_NAMES + KDA_TBATCH_OPTIONAL_INPUT_NAMES
KDA_TBATCH_INT_ATTR_NAMES = INT_ATTR_NAMES + ("tokens_per_req",)

MLA_TOPK_INDICES_WIDTH = 2051
# Internal device moeModeFlags bits (populated by host tiling from int_attrs[0]).
MLA_MOE_FLAG_SKIP_TOPK = 1 << 6
MLA_MOE_FLAG_EXPORT_TOPK = 1 << 7

# Exact host int_attrs[0] (mla_mode) bit-packed ABI in lightning_glm_mla_moe_tiling.cpp:
#   bits [3:0] : base mla_mode (0 = MOE_TAIL, 1 = FULL_MLA)
#   bits [7:4] : rawTBatch (0 or 1 -> tBatch=1; 2..4 -> tBatch=T, triggering TILING_KEY=31)
#   bit  8     : 0x100 = skipTopkFlag (-> MEGAKERNEL_MLA_MOE_FLAG_SKIP_TOPK)
#   bit  9     : 0x200 = exportTopkFlag (-> MEGAKERNEL_MLA_MOE_FLAG_EXPORT_TOPK)
MLA_MODE_BASE_MASK = 0xF
MLA_MODE_TBATCH_SHIFT = 4
MLA_MODE_TBATCH_MASK = 0xF
MLA_MODE_ATTR_SKIP_TOPK_BIT = 0x100
MLA_MODE_ATTR_EXPORT_TOPK_BIT = 0x200
MLA_MODE_ATTR_VALID_MASK = 0x3FF


def pack_mla_mode_attr(
    mla_mode: int,
    *,
    tokens_per_req: int = 1,
    skip_topk: bool = False,
    export_topk: bool = False,
) -> int:
    """Pack base mla_mode, Key-31 tBatch, and skip/export_topk flags into int_attrs[0]."""
    if isinstance(mla_mode, bool) or not isinstance(mla_mode, int) or mla_mode not in (0, 1):
        raise ValueError(f"MLA mla_mode must be 0 or 1, got {mla_mode!r}")
    if isinstance(tokens_per_req, bool) or not isinstance(tokens_per_req, int) or not 1 <= tokens_per_req <= 4:
        raise ValueError(f"MLA tokens_per_req must be in 1..4, got {tokens_per_req!r}")
    if skip_topk and export_topk:
        raise ValueError("MLA skip_topk and export_topk cannot both be True")
    packed = mla_mode & MLA_MODE_BASE_MASK
    if tokens_per_req > 1:
        packed |= (tokens_per_req & MLA_MODE_TBATCH_MASK) << MLA_MODE_TBATCH_SHIFT
    if skip_topk:
        packed |= MLA_MODE_ATTR_SKIP_TOPK_BIT
    if export_topk:
        packed |= MLA_MODE_ATTR_EXPORT_TOPK_BIT
    if (packed & ~MLA_MODE_ATTR_VALID_MASK) != 0:
        raise ValueError(f"packed MLA mode attribute out of 0x3FF mask: {packed:#x}")
    return packed


def can_use_mtp_tbatch_fusion(
    padded_rows: int,
    tokens_per_req: int,
    *,
    max_packed_rows: int = MTP_TBATCH_MAX_PACKED_ROWS,
) -> bool:
    """Return True iff (B=padded_rows, T=tokens_per_req) is eligible for Key-31 single-launch fusion."""
    if (
        isinstance(padded_rows, bool)
        or not isinstance(padded_rows, int)
        or isinstance(tokens_per_req, bool)
        or not isinstance(tokens_per_req, int)
        or isinstance(max_packed_rows, bool)
        or not isinstance(max_packed_rows, int)
    ):
        return False
    return (
        tokens_per_req in MTP_TBATCH_SUPPORTED_T
        and padded_rows >= 1
        and padded_rows * tokens_per_req <= min(max_packed_rows, MTP_TBATCH_MAX_PACKED_ROWS)
    )


def integer_attribute(name: str, value: Any) -> int:
    """Convert strict Python/NumPy/Torch integer without bool or float coercion."""
    dtype = getattr(value, "dtype", None)
    if isinstance(value, bool) or dtype is torch.bool or dtype is bool or getattr(dtype, "kind", None) == "b":
        raise TypeError(f"MC2 integer attribute {name} cannot be bool")
    try:
        result = operator.index(value)
    except TypeError as exc:
        raise TypeError(f"MC2 integer attribute {name} must be an integer") from exc
    if result < -(2**63) or result >= 2**63:
        raise ValueError(f"MC2 integer attribute {name} is outside the int64 range")
    return result


def _pitch_256(width: int) -> int:
    return ((width + 255) // 256) * 256


def stage28_output_specs(heads: int, rows: int) -> tuple[tuple[tuple[int, ...], torch.dtype], ...]:
    """Physical 50-output tensor shapes and dtypes for batched MC2 execution."""
    if isinstance(heads, bool) or not isinstance(heads, int) or not 1 <= heads <= 64:
        raise ValueError("local head count must be within 1..64")
    if isinstance(rows, bool) or not isinstance(rows, int) or not 1 <= rows <= 2**31 - 1:
        raise ValueError("rows must fit positive int32")
    head_pitch = _pitch_256(128 * heads)
    widths_0_14 = (
        4096,
        128,
        128,
        16384,
        4096,
        _pitch_256(385 * heads + 256),
        _pitch_256(384 * heads),
        head_pitch,
        0,
        256,
        head_pitch,
        head_pitch,
        4096,
        256,
        head_pitch,
    )
    specs: list[tuple[tuple[int, ...], torch.dtype]] = []
    for idx, (width, dtype) in enumerate(zip(widths_0_14, _BASE_OUTPUT_DTYPES_0_14)):
        shape = (rows, 2, 128) if idx == 8 else (rows, width)
        specs.append((shape, dtype))
    for width, dtype in _EXTRA_OUTPUT_SPECS_15_49:
        specs.append(((rows, width), dtype))
    return tuple(specs)


def reset_status_outputs(
    outputs: list[torch.Tensor] | tuple[torch.Tensor, ...],
    *,
    skip_unused_diag: bool = False,
) -> None:
    if len(outputs) != 50:
        raise ValueError("invalid prepared output set")
    sentinel = -(2**31)
    for idx in STATUS_OUTPUT_INDICES:
        if skip_unused_diag:
            outputs[idx].reshape(-1)[:16].fill_(sentinel)
        else:
            outputs[idx].fill_(sentinel)


def non_overlapping_positive_strides(tensor: Any) -> bool:
    """Conservatively verify that a possibly strided tensor has disjoint positive-stride addresses."""
    dimensions = sorted((stride, size) for size, stride in zip(tensor.shape, tensor.stride()) if size > 1)
    span = 1
    for stride, size in dimensions:
        if stride < span:
            return False
        span = stride * size
    return True


def check_abi_tensor(
    value: Any,
    device: Any,
    *,
    allow_expert_view: bool = False,
    allow_routed_tp_expert: bool = False,
    allow_2d_nz: bool = False,
) -> None:
    if not isinstance(value, torch.Tensor) or value.device != device or value.dtype not in _SUPPORTED_DTYPES:
        raise ValueError("tensor device or dtype not supported")
    if value.device.type == "npu":
        import torch_npu

        fmt = int(torch_npu.get_npu_format(value))
        is_ep_nz = (
            fmt == 29
            and allow_expert_view
            and value.dtype in (torch.int8, torch.bfloat16)
            and value.ndim == 3
            and value.shape[1] in (2048, 4096)
            and value.shape[2] == 4096
            and value.is_contiguous()
        )
        is_routed_tp_nz = (
            fmt == 29
            and allow_expert_view
            and allow_routed_tp_expert
            and value.dtype == torch.int8
            and value.ndim == 3
            and value.shape[0] == _ROUTED_EXPERTS
            and value.is_contiguous()
            and (
                (value.shape[1] == _MODEL_HIDDEN and 256 <= value.shape[2] <= 2048 and value.shape[2] % 256 == 0)
                or (128 <= value.shape[1] <= 1024 and value.shape[1] % 128 == 0 and value.shape[2] == _MODEL_HIDDEN)
            )
        )
        is_2d_nz = (
            fmt == 29
            and allow_2d_nz
            and value.dtype in (torch.int8, torch.bfloat16)
            and value.ndim == 2
            and value.is_contiguous()
        )
        if is_routed_tp_nz and value.storage_offset() % (value.shape[1] * value.shape[2]) != 0:
            raise ValueError("routed TP FRACTAL_NZ storage_offset must align to a whole expert")
        if fmt not in (0, 2) and not (is_ep_nz or is_routed_tp_nz or is_2d_nz):
            raise ValueError("unsupported tensor format for MegaKernelMc2")
    if value.requires_grad or not value.is_contiguous() or value.data_ptr() % 512:
        raise ValueError("tensor must be contiguous, detached and 512-byte aligned")
    available = value.untyped_storage().nbytes() - value.storage_offset() * value.element_size()
    required = ((value.numel() * value.element_size() + 31) // 32) * 32
    if value.numel() == 0 or available < required:
        raise ValueError("tensor must have padded accessible storage")


def expert_partition(rank: int, world: int, *, expert_interleave: bool = False) -> tuple[int, int]:
    if (
        isinstance(rank, bool)
        or isinstance(world, bool)
        or not isinstance(rank, int)
        or not isinstance(world, int)
        or not 1 <= world <= 256
        or not 0 <= rank < world
    ):
        raise ValueError("invalid expert partition rank/world")
    if expert_interleave:
        width, extra = divmod(_ROUTED_EXPERTS, world)
        lo = rank * width + min(rank, extra)
        return lo, lo + width + (rank < extra)
    return rank * _ROUTED_EXPERTS // world, (rank + 1) * _ROUTED_EXPERTS // world


def projection_modes(inputs: dict[str, Any]) -> tuple[str, ...]:
    modes: list[str] = []
    for weight_name, scale_name in PROJECTION_PAIRS:
        weight, scale = inputs.get(weight_name), inputs.get(scale_name)
        if not isinstance(weight, torch.Tensor) or weight.dtype not in (torch.bfloat16, torch.int8):
            raise ValueError(f"{weight_name} must be BF16 or INT8")
        if weight.dtype == torch.bfloat16:
            if scale is not None:
                raise ValueError(f"{scale_name} must be absent for BF16 weight")
            modes.append("bf16")
        else:
            if not isinstance(scale, torch.Tensor) or scale.dtype != torch.bfloat16:
                raise ValueError(f"{scale_name} must be BF16 for INT8 weight")
            modes.append("w8a8_dynamic")
    return tuple(modes)


def validate_projection_shapes(inputs: dict[str, Any], heads: int) -> tuple[str, ...]:
    if isinstance(heads, bool) or not isinstance(heads, int) or not 1 <= heads <= 64:
        raise ValueError("heads must be in 1..64")
    modes = projection_modes(inputs)
    in_proj_valid = ((385 * heads + 256, 4096), (shifted_in_proj_rows(heads), 4096))
    shapes: tuple[tuple[tuple[int, int], ...], ...] = (
        in_proj_valid,
        ((heads * 128, 128),),
        ((4096, heads * 128),),
        ((heads * 128, 128),),
    )
    for (weight_name, scale_name), allowed_shapes, mode in zip(PROJECTION_PAIRS, shapes, modes):
        weight = inputs[weight_name]
        if tuple(weight.shape) not in allowed_shapes or not weight.is_contiguous():
            raise ValueError(f"{weight_name} must be contiguous {allowed_shapes}")
        if mode == "w8a8_dynamic":
            scale = inputs[scale_name]
            if tuple(scale.shape) != (weight.shape[0],) or not scale.is_contiguous():
                raise ValueError(f"{scale_name} must be contiguous [{weight.shape[0]}]")
    return modes


def _expert_hash_view(inputs: dict[str, Any], name: str) -> torch.Tensor:
    val = inputs[name]
    down = inputs.get("batch_expert_down_weight")
    if (
        name in ("batch_expert_weight", "batch_expert_down_weight")
        and isinstance(down, torch.Tensor)
        and tuple(down.shape[1:]) == (2048, 4096)
        and not is_fractal_nz(val)
    ):
        return val.transpose(1, 2)
    return val


def tensor_sha256(named_tensors) -> bytes:
    """Hash named tensors in bounded CPU chunks, casting FRACTAL_NZ to ND on device first."""
    digest = hashlib.sha256()

    def iter_chunks(val: torch.Tensor, elem_limit: int):
        if is_fractal_nz(val):
            import torch_npu

            val = torch_npu.npu_format_cast(val, 2)
        if val.numel() <= elem_limit:
            yield val
        elif val.is_contiguous():
            flat = val.view(-1)
            for off in range(0, flat.numel(), elem_limit):
                yield flat[off : off + elem_limit]
        else:
            row_elems = val.numel() // val.shape[0]
            rows_per_chunk = max(1, elem_limit // row_elems)
            for off in range(0, val.shape[0], rows_per_chunk):
                if rows_per_chunk == 1 and row_elems > elem_limit:
                    yield from iter_chunks(val[off], elem_limit)
                else:
                    yield from iter_chunks(val[off : off + rows_per_chunk], elem_limit)

    for name, tensor in named_tensors:
        if not isinstance(tensor, torch.Tensor):
            raise ValueError(f"missing tensor {name}")
        header = json.dumps([name, str(tensor.dtype), list(tensor.shape)], separators=(",", ":"), allow_nan=False)
        digest.update(header.encode("utf-8"))
        chunk_elems = max(1, (8 * 1024 * 1024) // tensor.element_size())
        for piece in iter_chunks(tensor.detach(), chunk_elems):
            flat_cpu = piece.to(device="cpu").contiguous().reshape(-1)
            digest.update(flat_cpu.view(torch.uint8).numpy().tobytes())
    return digest.digest()


def expert_bank_digest(inputs: dict[str, Any]) -> str:
    if "batch_expert_weight" in inputs:
        up_k, up_s, dn_k, dn_s = (
            "batch_expert_weight",
            "batch_expert_channel_scale",
            "batch_expert_down_weight",
            "batch_expert_down_channel_scale",
        )
    else:
        up_k, up_s, dn_k, dn_s = (
            "routed_gate_up_weight",
            "routed_gate_up_scale",
            "routed_down_weight",
            "routed_down_scale",
        )
    val = inputs.get(up_k)
    if not isinstance(val, torch.Tensor) or val.dtype not in (torch.int8, torch.bfloat16):
        raise ValueError("invalid expert bank dtype")
    fields = (up_k, dn_k) if val.dtype == torch.bfloat16 else (up_k, up_s, dn_k, dn_s)
    return tensor_sha256((name, _expert_hash_view(inputs, name)) for name in fields).hex()


# --- MegakernelMhcMlaMoe (11 backbone MLA+MoE+mHC layers & MTP mtp_block) ---
MLA_PROTOCOL = "megakernel-mhc-mla-moe-v1"

MLA_INPUT_NAMES = (
    # Core MoE-tail inputs (0..18). Note: mega_kernel_bootstrap requires mla_mode=1 (FULL_MLA)
    # whenever enable_mla or enable_mtp is true; mla_mode=0 (MOE_TAIL) is rejected at startup.
    "x",
    "residual",
    "post_h_res",
    "post_h_post",
    "row_valid",
    "ffn_hc_fn",
    "ffn_hc_scale",
    "ffn_hc_base",
    "ffn_norm_weight",
    "router_weight",
    "router_bias",
    "shared_gate_up_weight",
    "shared_gate_up_scale",
    "shared_down_weight",
    "shared_down_scale",
    "routed_gate_up_weight",
    "routed_gate_up_scale",
    "routed_down_weight",
    "routed_down_scale",
    # FULL_MLA + KPool-4 Indexer inputs (19..50; required by bootstrap under mla_mode=1)
    "attn_hc_fn",
    "attn_hc_scale",
    "attn_hc_base",
    "input_norm_weight",
    "qkv_a_weight",
    "qkv_a_scale",
    "q_a_norm_weight",
    "kv_a_norm_weight",
    "q_b_weight",
    "q_b_scale",
    "w_uk",
    "w_uv",
    "o_weight",
    "o_scale",
    "kv_cache",
    "block_table",
    "slot_mapping",
    "seq_lens",
    "positions",
    "idx_wq_b_weight",
    "idx_wq_b_scale",
    "idx_wk_weights_proj",
    "idx_k_norm_weight",
    "idx_k_norm_bias",
    "idx_compress_gate",
    "idx_compress_ape",
    "idx_k_cache",
    "idx_tail_cache",
    "idx_block_table",
    "idx_slot_mapping",
    "idx_tail_slot_mapping",
    "idx_tail_block_table",
)

MLA_OUTPUT_NAMES = (
    "y",
    "ffn_residual",
    "ffn_post",
    "ffn_comb",
    "route_ids",
    "route_weights",
    "status_out",
)

MLA_INT_ATTR_NAMES = (
    "mla_mode",
    "enable_mhc",
    "reduce_attn_tp",
    "hc_mult",
    "sinkhorn_iters",
    "num_local_heads",
    "q_lora_rank",
    "kv_lora_rank",
    "qk_nope_head_dim",
    "v_head_dim",
    "index_n_heads",
    "index_head_dim",
    "index_kpool",
    "index_topk",
    "ep_world_size",
    "tp_world_size",
)

MLA_FLOAT_ATTR_NAMES = (
    "rms_norm_eps",
    "hc_eps",
    "mhc_post_mult",
    "swiglu_limit",
    "routed_scaling_factor",
    "softmax_scale",
    "idx_k_norm_eps",
)

MLA_TP_SHARDED_FIELDS = (
    "q_b_weight",
    "q_b_scale",
    "w_uk",
    "w_uv",
    "o_weight",
    "o_scale",
    "shared_gate_up_weight",
    "shared_gate_up_scale",
    "shared_down_weight",
    "shared_down_scale",
)

# Exact 22 registered MegakernelMhcMlaMoe dtype/format variants from gen_megakernel_mhc_mla_moe_def.py:
# (expert_dtype, down_scale_dtype, routed_fmt, qkv_qb_o_dtype, idx_wq_b_dtype, proj_scale_dtype)
MLA_REGISTERED_VARIANTS: frozenset[tuple[torch.dtype, torch.dtype, str, torch.dtype, torch.dtype, torch.dtype]] = (
    frozenset(
        (
            # 8 uniform INT8 MLA projections (BF16 or FP32 proj scales)
            (torch.int8, torch.bfloat16, "dense", torch.int8, torch.int8, torch.bfloat16),
            (torch.int8, torch.float32, "dense", torch.int8, torch.int8, torch.bfloat16),
            (torch.int8, torch.bfloat16, "fractal_nz", torch.int8, torch.int8, torch.bfloat16),
            (torch.int8, torch.float32, "fractal_nz", torch.int8, torch.int8, torch.bfloat16),
            (torch.int8, torch.bfloat16, "dense", torch.int8, torch.int8, torch.float32),
            (torch.int8, torch.float32, "dense", torch.int8, torch.int8, torch.float32),
            (torch.int8, torch.bfloat16, "fractal_nz", torch.int8, torch.int8, torch.float32),
            (torch.int8, torch.float32, "fractal_nz", torch.int8, torch.int8, torch.float32),
            # 8 mixed INT8 MLA (qkv_a/q_b/o_proj) + BF16 idx_wq_b
            (torch.int8, torch.bfloat16, "dense", torch.int8, torch.bfloat16, torch.bfloat16),
            (torch.int8, torch.float32, "dense", torch.int8, torch.bfloat16, torch.bfloat16),
            (torch.int8, torch.bfloat16, "fractal_nz", torch.int8, torch.bfloat16, torch.bfloat16),
            (torch.int8, torch.float32, "fractal_nz", torch.int8, torch.bfloat16, torch.bfloat16),
            (torch.int8, torch.bfloat16, "dense", torch.int8, torch.bfloat16, torch.float32),
            (torch.int8, torch.float32, "dense", torch.int8, torch.bfloat16, torch.float32),
            (torch.int8, torch.bfloat16, "fractal_nz", torch.int8, torch.bfloat16, torch.float32),
            (torch.int8, torch.float32, "fractal_nz", torch.int8, torch.bfloat16, torch.float32),
            # 2 pure BF16 (experts + MLA)
            (torch.bfloat16, torch.bfloat16, "dense", torch.bfloat16, torch.bfloat16, torch.bfloat16),
            (torch.bfloat16, torch.bfloat16, "fractal_nz", torch.bfloat16, torch.bfloat16, torch.bfloat16),
            # 4 INT8 experts + BF16 MLA
            (torch.int8, torch.bfloat16, "dense", torch.bfloat16, torch.bfloat16, torch.bfloat16),
            (torch.int8, torch.float32, "dense", torch.bfloat16, torch.bfloat16, torch.bfloat16),
            (torch.int8, torch.bfloat16, "fractal_nz", torch.bfloat16, torch.bfloat16, torch.bfloat16),
            (torch.int8, torch.float32, "fractal_nz", torch.bfloat16, torch.bfloat16, torch.bfloat16),
        )
    )
)


def check_positive_eps(value: Any, *, label: str) -> float:
    """Validate an epsilon value is a strictly positive finite float (rejects NaN, +/-inf, bool, <=0)."""
    if isinstance(value, bool):
        raise ValueError(f"{label} epsilon must be a positive finite float, got {value!r}")
    eps = float(value)
    if not math.isfinite(eps) or eps <= 0.0:
        raise ValueError(f"{label} epsilon must be a positive finite float, got {eps!r}")
    return eps


def check_eps_close(actual: Any, expected: Any, *, label: str, tol: float = 1e-12) -> None:
    """Validate two epsilon values are finite floats within ``tol`` (rejects NaN, +/-inf, and bools)."""
    if isinstance(actual, bool) or isinstance(expected, bool):
        raise ValueError(f"{label} epsilon must be a finite float, got {actual!r} vs {expected!r}")
    a, b = float(actual), float(expected)
    if not (math.isfinite(a) and math.isfinite(b)) or abs(a - b) > tol:
        raise ValueError(f"{label} epsilon ({a!r}) must be finite and match rms_norm_eps ({b!r})")


def validate_mla_dtype_variant(
    weights: dict[str, Any],
) -> tuple[torch.dtype, torch.dtype, str, torch.dtype, torch.dtype, torch.dtype]:
    """Validate mapped MLA static weights against the 22 registered MegakernelMhcMlaMoe op-def tuples."""
    exp_weights = (
        "shared_gate_up_weight",
        "shared_down_weight",
        "routed_gate_up_weight",
        "routed_down_weight",
    )
    first_exp = weights.get(exp_weights[0])
    if not isinstance(first_exp, torch.Tensor) or first_exp.dtype not in (torch.int8, torch.bfloat16):
        raise ValueError("MLA expert weights must be INT8 or BF16")
    expert_dtype = first_exp.dtype
    for name in exp_weights:
        tensor = weights.get(name)
        if not isinstance(tensor, torch.Tensor) or tensor.dtype != expert_dtype:
            raise ValueError(f"MLA expert weight dtype mismatch on {name}")

    routed_up = weights["routed_gate_up_weight"]
    routed_down = weights["routed_down_weight"]
    nz_up, nz_down = _is_nz(routed_up), _is_nz(routed_down)
    if nz_up != nz_down:
        raise ValueError("MLA routed_gate_up_weight and routed_down_weight must agree on ND vs FRACTAL_NZ")
    routed_fmt = "fractal_nz" if nz_up else "dense"

    if expert_dtype == torch.bfloat16:
        for s_name in ("shared_gate_up_scale", "shared_down_scale", "routed_gate_up_scale", "routed_down_scale"):
            if weights.get(s_name) is not None:
                raise ValueError(f"BF16 MLA experts must not supply {s_name}")
        down_scale_dtype = torch.bfloat16
    else:
        for s_name in ("shared_gate_up_scale", "routed_gate_up_scale"):
            scale = weights.get(s_name)
            if not isinstance(scale, torch.Tensor) or scale.dtype != torch.float32:
                raise ValueError(f"INT8 MLA experts require FP32 {s_name}")
        s_down = weights.get("shared_down_scale")
        r_down = weights.get("routed_down_scale")
        if (
            not isinstance(s_down, torch.Tensor)
            or not isinstance(r_down, torch.Tensor)
            or s_down.dtype not in (torch.bfloat16, torch.float32)
            or r_down.dtype != s_down.dtype
        ):
            raise ValueError("INT8 MLA shared_down_scale and routed_down_scale must share BF16 or FP32 dtype")
        down_scale_dtype = s_down.dtype

    def _check_proj_pair(w_name: str, s_name: str) -> torch.dtype:
        w, s = weights.get(w_name), weights.get(s_name)
        if not isinstance(w, torch.Tensor) or w.dtype not in (torch.int8, torch.bfloat16):
            raise ValueError(f"MLA projection {w_name} must be INT8 or BF16")
        if w.dtype == torch.bfloat16:
            if s is not None:
                raise ValueError(f"BF16 MLA projection {w_name} must not supply {s_name}")
        else:
            if not isinstance(s, torch.Tensor) or s.dtype not in (torch.bfloat16, torch.float32):
                raise ValueError(f"INT8 MLA projection {w_name} requires BF16 or FP32 {s_name}")
            present_scale_dtypes.append((s_name, s.dtype))
        return w.dtype

    present_scale_dtypes: list[tuple[str, torch.dtype]] = []
    proj_dtypes = [
        _check_proj_pair(w, s)
        for w, s in (("qkv_a_weight", "qkv_a_scale"), ("q_b_weight", "q_b_scale"), ("o_weight", "o_scale"))
    ]
    if len(set(proj_dtypes)) != 1:
        raise ValueError(
            f"MLA qkv_a_weight, q_b_weight, and o_weight must share one dtype (got {[str(d) for d in proj_dtypes]})"
        )
    qkv_qb_o_dtype = proj_dtypes[0]
    idx_wq_b_dtype = _check_proj_pair("idx_wq_b_weight", "idx_wq_b_scale")

    if present_scale_dtypes:
        unique_scale_dtypes = {dtype for _, dtype in present_scale_dtypes}
        if len(unique_scale_dtypes) != 1:
            detail = ", ".join(f"{name}={dtype}" for name, dtype in present_scale_dtypes)
            raise ValueError(f"MLA INT8 projection scales must share one BF16 or FP32 dtype (got {detail})")
        proj_scale_dtype = next(iter(unique_scale_dtypes))
    else:
        proj_scale_dtype = torch.bfloat16

    variant = (expert_dtype, down_scale_dtype, routed_fmt, qkv_qb_o_dtype, idx_wq_b_dtype, proj_scale_dtype)
    if variant not in MLA_REGISTERED_VARIANTS:
        raise ValueError(
            f"unsupported MLA dtype/layout combination {variant!r}: not among the "
            f"{len(MLA_REGISTERED_VARIANTS)} registered MegakernelMhcMlaMoe variants"
        )
    return variant


MLA_TBATCH_OPTIONAL_INPUT_NAMES = ("topk_indices_in",)
MLA_TBATCH_OPTIONAL_OUTPUT_NAMES = ("topk_indices_out",)
MLA_TBATCH_INPUT_NAMES = MLA_INPUT_NAMES + MLA_TBATCH_OPTIONAL_INPUT_NAMES
MLA_TBATCH_OUTPUT_NAMES = MLA_OUTPUT_NAMES + MLA_TBATCH_OPTIONAL_OUTPUT_NAMES
MLA_TBATCH_INT_ATTR_NAMES = MLA_INT_ATTR_NAMES + ("tokens_per_req",)


def mla_output_specs(
    rows: int,
    *,
    enable_mhc: bool,
    include_topk_out: bool = False,
) -> tuple[tuple[tuple[int, ...], torch.dtype], ...]:
    """Return output (shape, dtype) specs for MegakernelMhcMlaMoe (7 compact outputs + optional topk_out)."""
    res_shape = (rows, 4, _MODEL_HIDDEN) if enable_mhc else (rows, _MODEL_HIDDEN)
    base: tuple[tuple[tuple[int, ...], torch.dtype], ...] = (
        ((rows, _MODEL_HIDDEN), torch.bfloat16),  # y
        (res_shape, torch.bfloat16),  # ffn_residual
        ((rows, 4, 1) if enable_mhc else (1,), torch.float32),  # ffn_post
        ((rows, 4, 4) if enable_mhc else (1,), torch.float32),  # ffn_comb
        ((rows, 8), torch.int32),  # route_ids
        ((rows, 8), torch.float32),  # route_weights
        ((8,), torch.int32),  # status_out
    )
    if include_topk_out:
        return (*base, ((rows, MLA_TOPK_INDICES_WIDTH), torch.int32))
    return base


# Diagnostic failure-bit positions written into statusOut[1] on error (BUG-3 contract):
#   word[0] = status code (e.g., MLA 13 / KDA 1)
#   word[1] = (started<<0) | (ok<<1) | (sawInvalid<<2) | (rsPubFailed<<3) | (agPubFailed<<4)
#   word[2] = low32(groupCode)
#   word[3] = hdr.invalid
STATUS_DIAG_BIT_STARTED = 1 << 0
STATUS_DIAG_BIT_OK = 1 << 1
STATUS_DIAG_BIT_SAW_INVALID = 1 << 2
STATUS_DIAG_BIT_RS_PUB_FAILED = 1 << 3
STATUS_DIAG_BIT_AG_PUB_FAILED = 1 << 4


def decode_status_diag_words(words: Any) -> str:
    """Format 4-word statusOut[0..3] failure diagnostics with decoded bitmask flags."""
    if isinstance(words, torch.Tensor):
        flat = words.detach().reshape(-1)[:4].cpu().tolist()
    else:
        flat = [int(v) for v in list(words)[:4]]
    if not flat:
        return "empty"
    code = int(flat[0])
    if len(flat) < 4:
        return f"code={code},words={flat}"
    w1, w2, w3 = int(flat[1]), int(flat[2]), int(flat[3])
    if w1 == code and w2 == code and w3 == code:
        return f"code={code}(legacy_fill)"
    u1, u2, u3 = w1 & 0xFFFFFFFF, w2 & 0xFFFFFFFF, w3 & 0xFFFFFFFF
    flags = (
        f"started={int(bool(u1 & STATUS_DIAG_BIT_STARTED))},"
        f"ok={int(bool(u1 & STATUS_DIAG_BIT_OK))},"
        f"sawInvalid={int(bool(u1 & STATUS_DIAG_BIT_SAW_INVALID))},"
        f"rsPubFailed={int(bool(u1 & STATUS_DIAG_BIT_RS_PUB_FAILED))},"
        f"agPubFailed={int(bool(u1 & STATUS_DIAG_BIT_AG_PUB_FAILED))}"
    )
    return f"code={code},diag=[0x{u1:x},0x{u2:x},0x{u3:x}]({flags},groupCode=0x{u2:x},hdrInvalid={w3})"
