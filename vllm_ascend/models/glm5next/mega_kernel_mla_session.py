# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Model-side MLA / MTP MegaKernel session, geometry binding, and metadata staging."""

from __future__ import annotations

import importlib
import threading
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import torch

from vllm_ascend.models.glm5next.mega_kernel_abi import (
    MLA_FLOAT_ATTR_NAMES,
    MLA_INPUT_NAMES,
    MLA_INT_ATTR_NAMES,
    MLA_PROTOCOL,
    MLA_TBATCH_INPUT_NAMES,
    MLA_TOPK_INDICES_WIDTH,
    MTP_TBATCH_MAX_PACKED_ROWS,
    aligned_copy,
    aligned_empty,
    can_use_mtp_tbatch_fusion,
    mla_output_specs,
    pack_mla_mode_attr,
    routed_tp_intermediate_width,
)
from vllm_ascend.models.glm5next.mega_kernel_torch_session import (
    SharedStepBufferPool,
    _GeometryBucket,
    _OutputBank,
    _prepare_with_stream_workspace,
    _stage_input,
)

_MLA_EXTENSION_SUPPORTS_TP_WORLD_SIZE: bool = True
_MLA_EXTENSION_CAPABILITY_DECLARED: bool = False
_MLA_EXTENSION_SUPPORTS_IDX_K_NORM_EPS: bool = True
_MLA_EXTENSION_SUPPORTS_TBATCH: bool = False
_MLA_EXTENSION_SUPPORTS_SKIP_TOPK: bool = False
_MLA_EXTENSION_SUPPORTS_EXTERNAL_TOPK_IO: bool = False


def _probe_mla_op_supports_tp_world_size(op: Any) -> tuple[bool, bool, bool]:
    """Probe the registered PyTorch Meta kernel (zero NPU cost) for 16-int & 7-float ABI support."""
    if not callable(op):
        return False, False, False
    num_outputs = len(mla_output_specs(1, enable_mhc=True))
    meta_in = [torch.empty((1,), dtype=torch.bfloat16, device="meta") for _ in range(len(MLA_INPUT_NAMES))]
    meta_out = [torch.empty((1,), dtype=torch.bfloat16, device="meta") for _ in range(num_outputs)]
    floats6 = [0.0] * 6
    floats7 = [0.0] * len(MLA_FLOAT_ATTR_NAMES)
    try:
        out16 = op(meta_in, meta_out, [0] * len(MLA_INT_ATTR_NAMES), floats6, "", "", "", "", 0)
    except (NotImplementedError, TypeError, AttributeError):
        return False, False, False
    except (RuntimeError, ValueError):
        # Legacy 15-int attr Meta schema raises e.g. "expected 15 integer attributes".
        return False, True, False
    if not isinstance(out16, (list, tuple)) or len(out16) != num_outputs:
        return False, False, False
    if not all(isinstance(t, torch.Tensor) and t.device.type == "meta" for t in out16):
        return False, False, False
    # Confirm the Meta schema genuinely validates int_attrs length (rejects 17 attrs, not a blind passthrough).
    try:
        op(meta_in, meta_out, [0] * (len(MLA_INT_ATTR_NAMES) + 1), floats6, "", "", "", "", 0)
    except (RuntimeError, ValueError):
        supports_idx_eps = False
        try:
            out7 = op(meta_in, meta_out, [0] * len(MLA_INT_ATTR_NAMES), floats7, "", "", "", "", 0)
            if isinstance(out7, (list, tuple)) and len(out7) == num_outputs:
                supports_idx_eps = True
        except (RuntimeError, ValueError, TypeError, NotImplementedError):
            supports_idx_eps = False
        return True, True, supports_idx_eps
    return False, False, False


def load_torch_mla_extension(*, load_module: bool = True):
    """Load the custom LightningGlmMlaMoe (or legacy MegakernelMhcMlaMoe) Torch NPU extension once per worker."""
    global _MLA_EXTENSION_SUPPORTS_TP_WORLD_SIZE, _MLA_EXTENSION_CAPABILITY_DECLARED
    global _MLA_EXTENSION_SUPPORTS_IDX_K_NORM_EPS
    global _MLA_EXTENSION_SUPPORTS_TBATCH, _MLA_EXTENSION_SUPPORTS_SKIP_TOPK
    global _MLA_EXTENSION_SUPPORTS_EXTERNAL_TOPK_IO
    module = None
    loaded_mod_name = ""
    last_exc: ImportError | None = None
    for mod_name in (
        "cann_ops_transformer_custom.ops.glm.lightning_glm_mla_moe.lightning_glm_mla_moe",
        "cann_ops_transformer.ops.glm.lightning_glm_mla_moe.lightning_glm_mla_moe",
        "cann_ops_transformer_custom.ops.megakernel.megakernel_mhc_mla_moe.megakernel_mhc_mla_moe",
        "cann_ops_transformer_custom.ops.attention.megakernel_mhc_mla_moe.megakernel_mhc_mla_moe",
        "cann_ops_transformer.ops.megakernel.megakernel_mhc_mla_moe.megakernel_mhc_mla_moe",
        "cann_ops_transformer.ops.attention.megakernel_mhc_mla_moe.megakernel_mhc_mla_moe",
    ):
        try:
            module = importlib.import_module(mod_name)
            loaded_mod_name = mod_name
            break
        except ImportError as exc:
            last_exc = exc
    if module is None:
        assert last_exc is not None
        raise last_exc
    cpp_mod = module._builder.load() if load_module else None
    ns = torch.ops.cann_ops_transformer
    names = (
        (
            "lightning_glm_mla_moe_out",
            "megakernel_mhc_mla_moe_out",
            "prepare_lightning_glm_mla_moe",
            "prepare_megakernel_mhc_mla_moe",
        )
        if ".lightning_glm_mla_moe" in loaded_mod_name
        else (
            "megakernel_mhc_mla_moe_out",
            "lightning_glm_mla_moe_out",
            "prepare_megakernel_mhc_mla_moe",
            "prepare_lightning_glm_mla_moe",
        )
    )
    op = getattr(ns, names[0], None) or getattr(ns, names[1])
    prepare_fn = getattr(module, names[2], None) or getattr(module, names[3], None)
    probe_op = getattr(module, names[0], None) or getattr(module, names[1], None) or op

    def _ext_attr(attr: str, check) -> Any:
        val = getattr(module, attr, None)
        if not check(val) and cpp_mod is not None:
            val = getattr(cpp_mod, attr, None)
        return val if check(val) else None

    supports_tp_fn = _ext_attr("supports_tp_world_size", callable)
    max_int_attrs = _ext_attr("max_int_attrs", lambda v: type(v) is int)
    supports_idx_eps_fn = _ext_attr("supports_idx_k_norm_eps", callable)
    max_float_attrs = _ext_attr("max_float_attrs", lambda v: type(v) is int)
    supports_tbatch_fn = (
        _ext_attr("supports_tbatch_fusion", callable)
        or _ext_attr("supports_mtp_tbatch_fusion", callable)
        or _ext_attr("supports_key31", callable)
    )
    supports_skip_topk_fn = _ext_attr("supports_skip_topk", callable)
    supports_ext_topk_io_fn = _ext_attr("supports_external_topk_io", callable)
    if supports_tp_fn is not None:
        _MLA_EXTENSION_SUPPORTS_TP_WORLD_SIZE = bool(supports_tp_fn())
        _MLA_EXTENSION_CAPABILITY_DECLARED = True
    elif max_int_attrs is not None:
        _MLA_EXTENSION_SUPPORTS_TP_WORLD_SIZE = max_int_attrs >= len(MLA_INT_ATTR_NAMES)
        _MLA_EXTENSION_CAPABILITY_DECLARED = True
    else:
        (
            _MLA_EXTENSION_SUPPORTS_TP_WORLD_SIZE,
            _MLA_EXTENSION_CAPABILITY_DECLARED,
            _MLA_EXTENSION_SUPPORTS_IDX_K_NORM_EPS,
        ) = _probe_mla_op_supports_tp_world_size(probe_op)
    if supports_idx_eps_fn is not None:
        _MLA_EXTENSION_SUPPORTS_IDX_K_NORM_EPS = bool(supports_idx_eps_fn())
    elif max_float_attrs is not None:
        _MLA_EXTENSION_SUPPORTS_IDX_K_NORM_EPS = max_float_attrs >= len(MLA_FLOAT_ATTR_NAMES)
    elif supports_tp_fn is not None or max_int_attrs is not None:
        _, _, _MLA_EXTENSION_SUPPORTS_IDX_K_NORM_EPS = _probe_mla_op_supports_tp_world_size(probe_op)
    if supports_tbatch_fn is not None:
        _MLA_EXTENSION_SUPPORTS_TBATCH = bool(supports_tbatch_fn())
    else:
        # LightningGlmMlaMoe Key-31 packs tBatch into int_attrs[0] bits [7:4] inside the standard
        # 51-input / 7-output / 16-int-attr ABI, so any 16-int extension supports opt-in Key-31
        # unless it explicitly declares supports_tbatch_fusion() == False.
        _MLA_EXTENSION_SUPPORTS_TBATCH = bool(_MLA_EXTENSION_SUPPORTS_TP_WORLD_SIZE)
    if supports_skip_topk_fn is not None:
        _MLA_EXTENSION_SUPPORTS_SKIP_TOPK = bool(supports_skip_topk_fn())
    else:
        _MLA_EXTENSION_SUPPORTS_SKIP_TOPK = False
    if supports_ext_topk_io_fn is not None:
        _MLA_EXTENSION_SUPPORTS_EXTERNAL_TOPK_IO = bool(supports_ext_topk_io_fn())
    else:
        _MLA_EXTENSION_SUPPORTS_EXTERNAL_TOPK_IO = False
    if load_module and prepare_fn is not None:
        supports_fn = getattr(module, "supports_repeatable_executor", None)
        if callable(supports_fn) and not supports_fn():
            prepare_fn = None
    return op, prepare_fn


def mla_extension_supports_tp_world_size() -> bool:
    """Return True if the loaded MLA Torch extension supports the 16-int attr ABI (tp_world_size)."""
    return bool(_MLA_EXTENSION_SUPPORTS_TP_WORLD_SIZE)


def mla_extension_capability_declared() -> bool:
    """Return True if the loaded MLA Torch extension explicitly declared its int_attrs capability."""
    return bool(_MLA_EXTENSION_CAPABILITY_DECLARED)


def mla_extension_supports_idx_k_norm_eps() -> bool:
    """Return True if the loaded MLA Torch extension supports the 7-float attr ABI (idx_k_norm_eps)."""
    return bool(_MLA_EXTENSION_SUPPORTS_IDX_K_NORM_EPS)


def mla_extension_supports_tbatch() -> bool:
    """Return True if the loaded MLA Torch extension supports Key-31 T>1 batch fusion."""
    return bool(_MLA_EXTENSION_SUPPORTS_TBATCH)


def mla_extension_supports_skip_topk() -> bool:
    """Return True if the loaded MLA Torch extension supports Layer 45 skip_topk/export_topk flags."""
    return bool(_MLA_EXTENSION_SUPPORTS_SKIP_TOPK)


def mla_extension_supports_external_topk_io() -> bool:
    """Return True if the loaded MLA Torch extension accepts external 52nd input / 8th output topk tensors."""
    return bool(_MLA_EXTENSION_SUPPORTS_EXTERNAL_TOPK_IO)


@dataclass(frozen=True)
class MlaSessionConfig:
    """Configuration for one MegakernelMhcMlaMoe layer session (backbone MLA or MTP mtp_block)."""

    tp_group_name: str
    ep_group_name: str
    tp_algorithm: str
    ep_algorithm: str
    ep_rank: int
    ep_world: int
    compute_device: Any
    mla_mode: int = 1
    enable_mhc: bool = True
    reduce_attn_tp: bool = True
    num_local_heads: int = 8
    q_lora_rank: int = 1536
    kv_lora_rank: int = 512
    qk_nope_head_dim: int = 256
    v_head_dim: int = 256
    index_n_heads: int = 32
    index_head_dim: int = 128
    index_kpool: int = 4
    index_topk: int = 2048
    hc_mult: int = 4
    sinkhorn_iters: int = 20
    rms_norm_eps: float = 1e-6
    hc_eps: float = 1e-6
    mhc_post_mult: float = 2.0
    swiglu_limit: float = 10.0
    routed_scaling_factor: float = 2.5
    softmax_scale: float = 0.0625
    kda_heads_for_bank: int = 8
    protocol: str = MLA_PROTOCOL
    tp_world: int = 0
    idx_k_norm_eps: float = 0.0
    routed_moe_tp: bool = False
    enable_mtp_tbatch_fusion: bool = False


@dataclass
class MlaMetadataGroupBuffers:
    """Shared static FULL-graph MLA metadata buffers for all MLA layers in one KV-cache group.

    Layers execute sequentially inside a captured ACLGraph and read these tensors read-only,
    so sharing one buffer set per metadata group reduces per-step staging from N_mla x 16 ops
    down to 1 x ~8 ops while preserving padding safety and incremental reset state.
    """

    rows: int
    row_valid_buf: torch.Tensor
    block_table_buf: torch.Tensor
    slot_mapping_buf: torch.Tensor
    seq_lens_buf: torch.Tensor
    positions_buf: torch.Tensor
    idx_block_table_buf: torch.Tensor
    idx_slot_mapping_buf: torch.Tensor
    idx_tail_slot_mapping_buf: torch.Tensor
    idx_tail_block_table_buf: torch.Tensor
    last_active_rows: int = 0
    last_ring_cap: int = -1
    last_ring_cap_rows: int = 0
    last_kv_bt_cols: int = 0
    last_idx_bt_cols: int = 0
    last_tail_bt_cols: int = 0
    tokens_per_req: int = 1
    tbatch_fusion: bool = False
    packed_rows: int = 0
    _tbatch_deltas: torch.Tensor | None = None
    spec_slot_mapping_buf: torch.Tensor | None = None
    spec_seq_lens_buf: torch.Tensor | None = None
    spec_positions_buf: torch.Tensor | None = None
    spec_idx_slot_mapping_buf: torch.Tensor | None = None
    spec_idx_tail_slot_mapping_buf: torch.Tensor | None = None

    @classmethod
    def allocate(
        cls,
        rows: int,
        *,
        max_kv_blocks: int,
        max_idx_blocks: int,
        tail_bt_cols: int,
        device: Any,
        tokens_per_req: int = 1,
        tbatch_fusion: bool = False,
    ) -> MlaMetadataGroupBuffers:
        eff_rows = int(rows)
        eff_kv = max(1, int(max_kv_blocks))
        eff_idx = max(1, int(max_idx_blocks))
        eff_tail = max(1, int(tail_bt_cols))
        eff_tpr = max(1, int(tokens_per_req))
        eff_tbatch = bool(tbatch_fusion) and eff_tpr > 1
        token_rows = eff_rows * eff_tpr if eff_tbatch else eff_rows
        with torch.inference_mode(False):
            spec_slots = (
                aligned_empty((eff_tpr, eff_rows), torch.int64, device).fill_(-1)
                if (eff_tpr > 1 and not eff_tbatch)
                else None
            )
            spec_seqs = (
                aligned_empty((eff_tpr, eff_rows), torch.int32, device).zero_()
                if (eff_tpr > 1 and not eff_tbatch)
                else None
            )
            spec_pos = (
                aligned_empty((eff_tpr, eff_rows), torch.int32, device).zero_()
                if (eff_tpr > 1 and not eff_tbatch)
                else None
            )
            spec_idx_slots = (
                aligned_empty((eff_tpr, eff_rows), torch.int64, device).fill_(-1)
                if (eff_tpr > 1 and not eff_tbatch)
                else None
            )
            spec_tail_slots = (
                aligned_empty((eff_tpr, eff_rows), torch.int64, device).fill_(-1)
                if (eff_tpr > 1 and not eff_tbatch)
                else None
            )
            tbatch_deltas = torch.arange(eff_tpr - 1, -1, -1, dtype=torch.int32, device=device) if eff_tbatch else None
            return cls(
                rows=eff_rows,
                row_valid_buf=aligned_empty((token_rows,), torch.int32, device).zero_(),
                block_table_buf=aligned_empty((eff_rows, eff_kv), torch.int32, device).fill_(-1),
                slot_mapping_buf=aligned_empty((token_rows,), torch.int64, device).fill_(-1),
                seq_lens_buf=aligned_empty((token_rows,), torch.int32, device).zero_(),
                positions_buf=aligned_empty((token_rows,), torch.int32, device).zero_(),
                idx_block_table_buf=aligned_empty((eff_rows, eff_idx), torch.int32, device).fill_(-1),
                idx_slot_mapping_buf=aligned_empty((token_rows,), torch.int64, device).fill_(-1),
                idx_tail_slot_mapping_buf=aligned_empty((token_rows,), torch.int64, device).fill_(-1),
                idx_tail_block_table_buf=aligned_empty((eff_rows, eff_tail), torch.int32, device).fill_(-1),
                last_active_rows=0,
                last_ring_cap=-1,
                last_ring_cap_rows=0,
                last_kv_bt_cols=0,
                last_idx_bt_cols=0,
                last_tail_bt_cols=0,
                tokens_per_req=eff_tpr,
                tbatch_fusion=eff_tbatch,
                packed_rows=token_rows,
                _tbatch_deltas=tbatch_deltas,
                spec_slot_mapping_buf=spec_slots,
                spec_seq_lens_buf=spec_seqs,
                spec_positions_buf=spec_pos,
                spec_idx_slot_mapping_buf=spec_idx_slots,
                spec_idx_tail_slot_mapping_buf=spec_tail_slots,
            )

    def set_inactive_rows(self) -> None:
        self.row_valid_buf.zero_()
        self.slot_mapping_buf.fill_(-1)
        self.idx_slot_mapping_buf.fill_(-1)
        self.idx_tail_slot_mapping_buf.fill_(-1)
        self.seq_lens_buf.zero_()
        self.positions_buf.zero_()
        if self.spec_slot_mapping_buf is not None:
            self.spec_slot_mapping_buf.fill_(-1)
        if self.spec_idx_slot_mapping_buf is not None:
            self.spec_idx_slot_mapping_buf.fill_(-1)
        if self.spec_idx_tail_slot_mapping_buf is not None:
            self.spec_idx_tail_slot_mapping_buf.fill_(-1)
        if self.spec_seq_lens_buf is not None:
            self.spec_seq_lens_buf.zero_()
        if self.spec_positions_buf is not None:
            self.spec_positions_buf.zero_()
        if self.last_active_rows < 0:
            self.block_table_buf.fill_(-1)
            self.idx_block_table_buf.fill_(-1)
            self.idx_tail_block_table_buf.fill_(-1)
        elif self.last_active_rows > 0:
            if self.last_kv_bt_cols > 0:
                self.block_table_buf[: self.last_active_rows, : self.last_kv_bt_cols].fill_(-1)
            if self.last_idx_bt_cols > 0:
                self.idx_block_table_buf[: self.last_active_rows, : self.last_idx_bt_cols].fill_(-1)
            if self.last_tail_bt_cols > 0:
                self.idx_tail_block_table_buf[: self.last_active_rows, : self.last_tail_bt_cols].fill_(-1)
        self.last_active_rows = 0
        self.last_ring_cap = -1
        self.last_ring_cap_rows = 0
        self.last_kv_bt_cols = 0
        self.last_idx_bt_cols = 0
        self.last_tail_bt_cols = 0


@dataclass
class MlaGeometryBinding:
    """Pinned static NPU tensors and repeatable ACLNN executor for one (rows, stream) geometry."""

    rows: int
    stream_ptr: int
    bucket: _GeometryBucket
    bank: _OutputBank | None
    direct_prev_bank: _OutputBank | None
    x_buf: torch.Tensor
    residual_buf: torch.Tensor
    post_h_res_buf: torch.Tensor | None
    post_h_post_buf: torch.Tensor | None
    row_valid_buf: torch.Tensor
    block_table_buf: torch.Tensor | None
    slot_mapping_buf: torch.Tensor | None
    seq_lens_buf: torch.Tensor | None
    positions_buf: torch.Tensor | None
    idx_block_table_buf: torch.Tensor | None
    idx_slot_mapping_buf: torch.Tensor | None
    idx_tail_slot_mapping_buf: torch.Tensor | None
    idx_tail_block_table_buf: torch.Tensor | None
    outputs: list[torch.Tensor]
    status_slab_slice: torch.Tensor | None
    status_slab_owner: torch.Tensor | None
    prepared_handle: Any
    kv_cache_ptr: int = 0
    idx_k_cache_ptr: int = 0
    idx_tail_cache_ptr: int = 0
    tail_ring_cap: int = 4
    tail_page_rows: int = 4
    shared_meta_bufs: MlaMetadataGroupBuffers | None = None
    last_active_rows: int = 0
    last_kv_bt_cols: int = 0
    last_idx_bt_cols: int = 0
    last_tail_bt_cols: int = 0
    spec_slot_mapping_buf: torch.Tensor | None = None
    spec_seq_lens_buf: torch.Tensor | None = None
    spec_positions_buf: torch.Tensor | None = None
    spec_idx_slot_mapping_buf: torch.Tensor | None = None
    spec_idx_tail_slot_mapping_buf: torch.Tensor | None = None
    spec_status_bufs: dict[int, torch.Tensor] | None = None
    spec_status_slab_slices: dict[int, torch.Tensor] | None = None
    spec_status_slab_owners: dict[int, torch.Tensor | None] | None = None
    tbatch_fusion: bool = False
    tokens_per_req: int = 1
    packed_rows: int = 0
    _tbatch_deltas: torch.Tensor | None = None
    skip_topk: bool = False
    export_topk: bool = False
    topk_indices_buf: torch.Tensor | None = None


class MegaKernelMlaTorchSession:
    """Manages MegakernelMhcMlaMoe execution sharing SharedStepBufferPool with KDA layers.

    Supports both:
      - Backbone 11 MLA+MoE+mHC layers (enable_mhc=True, ping-pong _OutputBank direct_link
        with adjacent KDA layers and shared_workspace, with a separate compact _mla_status_slab).
      - MTP mtp_block (enable_mhc=False, returns unsummed (y, ffn_residual) to shared_head).
    """

    def __init__(
        self,
        config: MlaSessionConfig,
        *,
        layer_idx: int,
        layer_ordinal: int,
        static_weights: Mapping[str, Any],
        buffer_pool: SharedStepBufferPool,
        op: Any,
        prepare_fn: Any,
        supports_tbatch_fusion: bool | None = None,
        supports_skip_topk: bool | None = None,
        supports_external_topk_io: bool | None = None,
    ) -> None:
        self.config = config
        if int(config.mla_mode) != 1:
            raise ValueError(f"MegaKernelMlaTorchSession requires mla_mode=1 (FULL_MLA), got {config.mla_mode!r}")
        if type(config.tp_world) is not int or config.tp_world < 0:
            raise ValueError(f"invalid MLA tp_world={config.tp_world!r}")
        if config.routed_moe_tp:
            if config.ep_world != 1 or config.ep_rank != 0:
                raise ValueError(
                    f"MLA routed_moe_tp requires ep_world=1 and ep_rank=0, "
                    f"got ep_world={config.ep_world}, ep_rank={config.ep_rank}"
                )
            routed_tp_intermediate_width(config.tp_world)
        elif config.tp_world > 0 and (config.tp_world > config.ep_world or config.ep_world % config.tp_world != 0):
            raise ValueError(f"MLA tp_world={config.tp_world} must evenly divide ep_world={config.ep_world}")
        self.layer_idx = int(layer_idx)
        self.layer_ordinal = int(layer_ordinal)
        self.heads_per_shard = int(config.kda_heads_for_bank)
        self.static_weights = dict(static_weights)
        self.pool = buffer_pool
        self.op = op
        self.prepare_fn = prepare_fn
        self.supports_tbatch_fusion: bool = (
            bool(supports_tbatch_fusion) if supports_tbatch_fusion is not None else bool(_MLA_EXTENSION_SUPPORTS_TBATCH)
        )
        self.supports_skip_topk: bool = (
            bool(supports_skip_topk) if supports_skip_topk is not None else bool(_MLA_EXTENSION_SUPPORTS_SKIP_TOPK)
        )
        self.supports_external_topk_io: bool = (
            bool(supports_external_topk_io)
            if supports_external_topk_io is not None
            else bool(_MLA_EXTENSION_SUPPORTS_EXTERNAL_TOPK_IO)
        )
        self._bindings: dict[tuple[Any, ...], MlaGeometryBinding] = {}
        self._closed = False
        self._failed = False
        self._lock = threading.RLock()
        self.capture_routes: bool = False
        self.last_route_ids: torch.Tensor | None = None
        self.last_route_weights: torch.Tensor | None = None
        self.pool.register_session(self)

    def _evict_geometry(self, key: tuple[int, int]) -> None:
        with self._lock:
            for cand_key in [k for k in self._bindings if k[:2] == key]:
                binding = self._bindings.pop(cand_key, None)
                if (
                    binding is not None
                    and binding.prepared_handle is not None
                    and hasattr(binding.prepared_handle, "close")
                ):
                    binding.prepared_handle.close()

    def _int_attrs(
        self,
        *,
        tokens_per_req: int = 1,
        tbatch_fusion: bool = False,
        skip_topk: bool = False,
        export_topk: bool = False,
    ) -> list[int]:
        c = self.config
        eff_tp = int(c.tp_world) if c.tp_world > 0 else int(c.ep_world)
        eff_mla_mode = pack_mla_mode_attr(
            int(c.mla_mode),
            tokens_per_req=int(tokens_per_req) if tbatch_fusion else 1,
            skip_topk=bool(skip_topk),
            export_topk=bool(export_topk),
        )
        values = {
            "mla_mode": eff_mla_mode,
            "enable_mhc": 1 if c.enable_mhc else 0,
            "reduce_attn_tp": 1 if (c.reduce_attn_tp and eff_tp > 1) else 0,
            "hc_mult": int(c.hc_mult),
            "sinkhorn_iters": int(c.sinkhorn_iters),
            "num_local_heads": int(c.num_local_heads),
            "q_lora_rank": int(c.q_lora_rank),
            "kv_lora_rank": int(c.kv_lora_rank),
            "qk_nope_head_dim": int(c.qk_nope_head_dim),
            "v_head_dim": int(c.v_head_dim),
            "index_n_heads": int(c.index_n_heads),
            "index_head_dim": int(c.index_head_dim),
            "index_kpool": int(c.index_kpool),
            "index_topk": int(c.index_topk),
            "ep_world_size": int(c.ep_world),
            "tp_world_size": int(c.tp_world),
        }
        return [values[name] for name in MLA_INT_ATTR_NAMES]

    def _float_attrs(self) -> list[float]:
        c = self.config
        eff_idx_eps = float(c.idx_k_norm_eps) if float(c.idx_k_norm_eps) > 0.0 else float(c.rms_norm_eps)
        values = {
            "rms_norm_eps": float(c.rms_norm_eps),
            "hc_eps": float(c.hc_eps),
            "mhc_post_mult": float(c.mhc_post_mult),
            "swiglu_limit": float(c.swiglu_limit),
            "routed_scaling_factor": float(c.routed_scaling_factor),
            "softmax_scale": float(c.softmax_scale),
            "idx_k_norm_eps": eff_idx_eps,
        }
        if not mla_extension_supports_idx_k_norm_eps():
            if abs(eff_idx_eps - float(c.rms_norm_eps)) > 1e-12:
                raise RuntimeError(
                    f"Loaded MLA Torch extension does not support 7-float ABI (idx_k_norm_eps={eff_idx_eps} "
                    f"!= rms_norm_eps={c.rms_norm_eps}); rebuild cann_ops_transformer_custom"
                )
            return [values[name] for name in MLA_FLOAT_ATTR_NAMES[:6]]
        return [values[name] for name in MLA_FLOAT_ATTR_NAMES]

    def ensure_geometry(
        self,
        rows: int,
        stream: Any,
        *,
        kv_cache: torch.Tensor | None = None,
        idx_k_cache: torch.Tensor | None = None,
        idx_tail_cache: torch.Tensor | None = None,
        max_kv_blocks: int = 1024,
        max_idx_blocks: int = 1024,
        tail_bt_cols: int = 2,
        tail_ring_cap: int | None = None,
        tail_page_rows: int = 4,
        direct_prev_bank: _OutputBank | None = None,
        total_layers_hint: int = 12,
        shared_meta_bufs: MlaMetadataGroupBuffers | None = None,
        tokens_per_req: int = 1,
        tbatch_fusion: bool = False,
        topk_indices_buf: torch.Tensor | None = None,
        skip_topk: bool = False,
        export_topk: bool = False,
    ) -> MlaGeometryBinding:
        if self._closed or self._failed:
            raise RuntimeError("MLA MC2 session is closed or failed")
        if isinstance(tokens_per_req, bool) or not isinstance(tokens_per_req, int) or tokens_per_req < 1:
            raise ValueError(f"MLA tokens_per_req must be a positive integer, got {tokens_per_req!r}")
        eff_tpr = int(tokens_per_req)
        eff_tbatch = bool(tbatch_fusion) and eff_tpr > 1
        eff_skip_topk = bool(skip_topk)
        eff_export_topk = bool(export_topk)
        if eff_skip_topk and eff_export_topk:
            raise ValueError("MLA skip_topk and export_topk cannot both be True")
        if eff_tbatch:
            if not self.supports_tbatch_fusion:
                raise ValueError("MLA extension does not support Key-31 T>1 batch fusion")
            if not can_use_mtp_tbatch_fusion(int(rows), eff_tpr, max_packed_rows=MTP_TBATCH_MAX_PACKED_ROWS):
                raise ValueError(
                    f"MLA Key-31 T-batch fusion requires T in {{2,3,4}} and B*T <= {MTP_TBATCH_MAX_PACKED_ROWS}, "
                    f"got B={rows}, T={eff_tpr}"
                )
        packed_rows = int(rows) * eff_tpr if eff_tbatch else int(rows)
        use_external_topk_io = bool(self.supports_external_topk_io) and (eff_skip_topk or eff_export_topk)
        topk_slice: torch.Tensor | None = None
        if eff_skip_topk or eff_export_topk:
            if not self.supports_skip_topk:
                raise ValueError("MLA extension does not support skip_topk / export_topk")
            if use_external_topk_io and topk_indices_buf is None:
                raise ValueError("MLA external skip_topk / export_topk requires topk_indices_buf")
            if topk_indices_buf is not None:
                if (
                    not isinstance(topk_indices_buf, torch.Tensor)
                    or topk_indices_buf.dtype != torch.int32
                    or topk_indices_buf.ndim != 2
                    or int(topk_indices_buf.shape[0]) < packed_rows
                    or int(topk_indices_buf.shape[1]) < MLA_TOPK_INDICES_WIDTH
                ):
                    raise ValueError(
                        f"MLA topk_indices_buf must be int32 [>={packed_rows}, >={MLA_TOPK_INDICES_WIDTH}], got "
                        f"{getattr(topk_indices_buf, 'dtype', None)} {getattr(topk_indices_buf, 'shape', None)}"
                    )
                topk_slice = topk_indices_buf[:packed_rows]
        c = self.config
        min_ring_cap = max(4, int(c.index_kpool)) + (eff_tpr - 1)
        stream_ptr = int(stream.npu_stream) if hasattr(stream, "npu_stream") else 0
        # If real vLLM tail_cache has page-padded stride(0) > shape[1] * 256, verify physical
        # storage span first, then expose a zero-copy contiguous [num_blocks, page_rows, 256] view.
        bound_tail_cache = idx_tail_cache
        eff_page_rows = int(tail_page_rows)
        if tail_ring_cap is not None and (isinstance(tail_ring_cap, bool) or not isinstance(tail_ring_cap, int)):
            raise ValueError(f"MLA tail_ring_cap must be an integer, got {tail_ring_cap!r}")
        if bound_tail_cache is not None:
            tail_d = 2 * int(c.index_head_dim)
            if (
                bound_tail_cache.dtype != torch.float32
                or bound_tail_cache.ndim != 3
                or int(bound_tail_cache.shape[2]) != tail_d
                or int(bound_tail_cache.stride(2)) != 1
                or int(bound_tail_cache.stride(1)) != tail_d
            ):
                raise ValueError(
                    f"MLA idx_tail_cache must be 3D FP32 [blocks, cap>={min_ring_cap}, {tail_d}], got "
                    f"{bound_tail_cache.dtype} shape={tuple(bound_tail_cache.shape)} "
                    f"stride={tuple(bound_tail_cache.stride())}"
                )
            live_ring_cap = int(bound_tail_cache.shape[1])
            if live_ring_cap < min_ring_cap:
                raise ValueError(f"MLA idx_tail_cache ring capacity ({live_ring_cap}) must be >= {min_ring_cap}")
            if tail_ring_cap is not None and int(tail_ring_cap) != live_ring_cap:
                raise ValueError(
                    f"MLA tail_ring_cap ({tail_ring_cap}) disagrees with live idx_tail_cache shape[1] ({live_ring_cap})"
                )
            eff_ring_cap = live_ring_cap
            s0 = int(bound_tail_cache.stride(0))
            if s0 % tail_d != 0 or s0 < live_ring_cap * tail_d:
                raise ValueError(
                    f"MLA idx_tail_cache stride(0)={s0} must be {tail_d}-aligned and >= {live_ring_cap * tail_d}"
                )
            num_tail_blocks = int(bound_tail_cache.shape[0])
            if num_tail_blocks > 0 and bound_tail_cache.device.type != "meta":
                required_bytes = (int(bound_tail_cache.storage_offset()) + num_tail_blocks * s0) * int(
                    bound_tail_cache.element_size()
                )
                storage_bytes = int(bound_tail_cache.untyped_storage().nbytes())
                if required_bytes > storage_bytes:
                    raise ValueError(
                        f"MLA idx_tail_cache strided page span ({required_bytes} B) exceeds "
                        f"physical storage ({storage_bytes} B)"
                    )
            if s0 > live_ring_cap * tail_d:
                eff_page_rows = s0 // tail_d
                bound_tail_cache = bound_tail_cache.as_strided(
                    (num_tail_blocks, eff_page_rows, tail_d),
                    (s0, tail_d, 1),
                )
            else:
                eff_page_rows = live_ring_cap
        else:
            eff_ring_cap = min_ring_cap if tail_ring_cap is None else int(tail_ring_cap)
            if eff_ring_cap < min_ring_cap or eff_ring_cap > 0x7FFFFFFF:
                raise ValueError(
                    f"MLA tail_ring_cap={eff_ring_cap} out of supported int32 range [{min_ring_cap}, 2^31-1]"
                )
        eff_kv_blocks = max(1, int(max_kv_blocks))
        eff_idx_blocks = max(1, int(max_idx_blocks))
        eff_tail_cols = int(tail_bt_cols) if int(tail_bt_cols) in (1, 2) else max(4, c.index_kpool)
        if shared_meta_bufs is not None:
            if (
                shared_meta_bufs.rows != int(rows)
                or int(shared_meta_bufs.block_table_buf.shape[1]) < eff_kv_blocks
                or int(shared_meta_bufs.idx_block_table_buf.shape[1]) < eff_idx_blocks
                or int(shared_meta_bufs.idx_tail_block_table_buf.shape[1]) != eff_tail_cols
                or int(getattr(shared_meta_bufs, "tokens_per_req", 1)) != eff_tpr
                or bool(getattr(shared_meta_bufs, "tbatch_fusion", False)) != eff_tbatch
            ):
                raise ValueError("shared_meta_bufs geometry disagrees with MLA ensure_geometry request")
        kv_ptr = int(kv_cache.data_ptr()) if kv_cache is not None else 0
        ik_ptr = int(idx_k_cache.data_ptr()) if idx_k_cache is not None else 0
        it_ptr = int(bound_tail_cache.data_ptr()) if bound_tail_cache is not None else 0

        def _layout_sig(t: torch.Tensor | None) -> tuple[Any, ...] | None:
            if t is None:
                return None
            return (
                int(t.data_ptr()),
                tuple(int(s) for s in t.shape),
                tuple(int(s) for s in t.stride()),
                str(t.dtype),
                str(t.device),
            )

        prev_id = id(direct_prev_bank) if direct_prev_bank is not None else 0
        shared_meta_id = id(shared_meta_bufs) if shared_meta_bufs is not None else 0
        key = (
            int(rows),
            stream_ptr,
            _layout_sig(kv_cache),
            _layout_sig(idx_k_cache),
            _layout_sig(bound_tail_cache),
            eff_ring_cap,
            eff_page_rows,
            prev_id,
            eff_kv_blocks,
            eff_idx_blocks,
            eff_tail_cols,
            shared_meta_id,
            eff_tpr,
            eff_tbatch,
            eff_skip_topk,
            eff_export_topk,
            _layout_sig(topk_slice),
        )
        with self._lock:
            existing = self._bindings.get(key)
            if existing is not None:
                self.pool.touch_bucket((packed_rows, stream_ptr))
                return existing

            dev = self.pool.device
            bucket = self.pool.get_or_create_bucket(packed_rows, stream_ptr)

            # Share ping-pong _OutputBank with adjacent KDA layers when enable_mhc=True so
            # KDA -> MLA -> KDA exchanges y ([packed_rows, 4096]) and ffn_residual ([packed_rows, 4, 4096]) zero-copy!
            bank: _OutputBank | None = None
            if c.enable_mhc:
                bank = bucket.get_bank(self.heads_per_shard, self.layer_ordinal)

            # Allocate exact 8-int32 status_out from compact MLA status slab (0 uninitialized tail gaps!).
            status_slice, status_owner = bucket.alloc_mla_status_slot(total_mla_layers_hint=total_layers_hint)
            status_out = status_slice
            status_out.zero_()

            specs = mla_output_specs(packed_rows, enable_mhc=c.enable_mhc)
            if bank is not None:
                y_out = bank.non_status[37].view(packed_rows, 4096)
                res_out = bank.non_status[15].view(packed_rows, 4, 4096)
                post_out = bank.compact_post
                comb_out = bank.compact_comb
            else:
                y_out = aligned_empty(specs[0][0], specs[0][1], dev)
                res_out = aligned_empty(specs[1][0], specs[1][1], dev)
                post_out = aligned_empty(specs[2][0], specs[2][1], dev)
                comb_out = aligned_empty(specs[3][0], specs[3][1], dev)
            route_ids_out = aligned_empty(specs[4][0], specs[4][1], dev)
            route_w_out = aligned_empty(specs[5][0], specs[5][1], dev)
            outputs = [y_out, res_out, post_out, comb_out, route_ids_out, route_w_out, status_out]
            if use_external_topk_io and eff_export_topk and topk_slice is not None:
                outputs.append(topk_slice)

            # Static input buffers (zero-copy from direct_prev_bank for KDA -> MLA!)
            if direct_prev_bank is not None and c.enable_mhc:
                x_buf = direct_prev_bank.non_status[37].view(packed_rows, 4096)
                residual_buf = direct_prev_bank.non_status[15].view(packed_rows, 4, 4096)
            else:
                x_buf = aligned_empty((packed_rows, 4096), torch.bfloat16, dev)
                residual_buf = aligned_empty(
                    (packed_rows, 4, 4096) if c.enable_mhc else (packed_rows, 4096), torch.bfloat16, dev
                )
            if direct_prev_bank is not None and c.enable_mhc and packed_rows == 1:
                post_h_post_buf = direct_prev_bank.compact_post
                post_h_res_buf = direct_prev_bank.compact_comb
            else:
                post_h_res_buf = aligned_empty((packed_rows, 4, 4), torch.float32, dev) if c.enable_mhc else None
                post_h_post_buf = aligned_empty((packed_rows, 4, 1), torch.float32, dev) if c.enable_mhc else None

            # Static FULL_MLA metadata pointers (shared across KV-cache group when shared_meta_bufs is supplied).
            meta_src = (
                shared_meta_bufs
                if shared_meta_bufs is not None
                else MlaMetadataGroupBuffers.allocate(
                    int(rows),
                    max_kv_blocks=eff_kv_blocks,
                    max_idx_blocks=eff_idx_blocks,
                    tail_bt_cols=eff_tail_cols,
                    device=dev,
                    tokens_per_req=eff_tpr,
                    tbatch_fusion=eff_tbatch,
                )
            )
            spec_status_bufs: dict[int, torch.Tensor] | None = None
            spec_status_slab_slices: dict[int, torch.Tensor] | None = None
            spec_status_slab_owners: dict[int, torch.Tensor | None] | None = None
            if eff_tpr > 1 and not eff_tbatch:
                if hasattr(bucket, "alloc_mla_spec_status_slot"):
                    spec_slc, spec_owner = bucket.alloc_mla_spec_status_slot(
                        eff_tpr, total_mla_layers_hint=total_layers_hint
                    )
                    spec_slc.fill_(-(2**31))
                    spec_status_bufs = {eff_tpr: spec_slc.view(eff_tpr, 8)}
                    spec_status_slab_slices = {eff_tpr: spec_slc}
                    spec_status_slab_owners = {eff_tpr: spec_owner}
                else:
                    spec_st = aligned_empty((eff_tpr, 8), torch.int32, dev).fill_(-(2**31))
                    spec_status_bufs = {eff_tpr: spec_st}
            row_valid_buf = meta_src.row_valid_buf
            block_table_buf = meta_src.block_table_buf
            slot_mapping_buf = meta_src.slot_mapping_buf
            seq_lens_buf = meta_src.seq_lens_buf
            positions_buf = meta_src.positions_buf
            idx_block_table_buf = meta_src.idx_block_table_buf
            idx_slot_mapping_buf = meta_src.idx_slot_mapping_buf
            idx_tail_slot_mapping_buf = meta_src.idx_tail_slot_mapping_buf
            idx_tail_block_table_buf = meta_src.idx_tail_block_table_buf

            dynamic_inputs: dict[str, torch.Tensor | None] = {
                "x": x_buf,
                "residual": residual_buf,
                "post_h_res": post_h_res_buf,
                "post_h_post": post_h_post_buf,
                "row_valid": row_valid_buf,
                "kv_cache": kv_cache,
                "block_table": block_table_buf,
                "slot_mapping": slot_mapping_buf,
                "seq_lens": seq_lens_buf,
                "positions": positions_buf,
                "idx_k_cache": idx_k_cache,
                "idx_tail_cache": bound_tail_cache,
                "idx_block_table": idx_block_table_buf,
                "idx_slot_mapping": idx_slot_mapping_buf,
                "idx_tail_slot_mapping": idx_tail_slot_mapping_buf,
                "idx_tail_block_table": idx_tail_block_table_buf,
            }
            if use_external_topk_io:
                dynamic_inputs["topk_indices_in"] = topk_slice if eff_skip_topk else None
                input_names = MLA_TBATCH_INPUT_NAMES
            else:
                input_names = MLA_INPUT_NAMES
            ordered_inputs = [
                dynamic_inputs[name] if name in dynamic_inputs else self.static_weights.get(name)
                for name in input_names
            ]

            prepared_handle = (
                _prepare_with_stream_workspace(
                    self.prepare_fn,
                    (
                        ordered_inputs,
                        outputs,
                        self._int_attrs(
                            tokens_per_req=eff_tpr,
                            tbatch_fusion=eff_tbatch,
                            skip_topk=eff_skip_topk,
                            export_topk=eff_export_topk,
                        ),
                        self._float_attrs(),
                        c.tp_group_name,
                        c.ep_group_name,
                        c.tp_algorithm,
                        c.ep_algorithm,
                        c.ep_rank,
                    ),
                    pool=self.pool,
                    bucket=bucket,
                    device=dev,
                    stream=stream,
                    stream_ptr=stream_ptr,
                )
                if self.prepare_fn is not None
                else None
            )

            binding = MlaGeometryBinding(
                rows=int(rows),
                stream_ptr=stream_ptr,
                bucket=bucket,
                bank=bank,
                direct_prev_bank=direct_prev_bank,
                x_buf=x_buf,
                residual_buf=residual_buf,
                post_h_res_buf=post_h_res_buf,
                post_h_post_buf=post_h_post_buf,
                row_valid_buf=row_valid_buf,
                block_table_buf=block_table_buf,
                slot_mapping_buf=slot_mapping_buf,
                seq_lens_buf=seq_lens_buf,
                positions_buf=positions_buf,
                idx_block_table_buf=idx_block_table_buf,
                idx_slot_mapping_buf=idx_slot_mapping_buf,
                idx_tail_slot_mapping_buf=idx_tail_slot_mapping_buf,
                idx_tail_block_table_buf=idx_tail_block_table_buf,
                outputs=outputs,
                status_slab_slice=status_slice,
                status_slab_owner=status_owner,
                prepared_handle=prepared_handle,
                kv_cache_ptr=kv_ptr,
                idx_k_cache_ptr=ik_ptr,
                idx_tail_cache_ptr=it_ptr,
                tail_ring_cap=eff_ring_cap,
                tail_page_rows=eff_page_rows,
                shared_meta_bufs=shared_meta_bufs,
                spec_slot_mapping_buf=meta_src.spec_slot_mapping_buf,
                spec_seq_lens_buf=meta_src.spec_seq_lens_buf,
                spec_positions_buf=meta_src.spec_positions_buf,
                spec_idx_slot_mapping_buf=meta_src.spec_idx_slot_mapping_buf,
                spec_idx_tail_slot_mapping_buf=meta_src.spec_idx_tail_slot_mapping_buf,
                spec_status_bufs=spec_status_bufs,
                spec_status_slab_slices=spec_status_slab_slices,
                spec_status_slab_owners=spec_status_slab_owners,
                tbatch_fusion=eff_tbatch,
                tokens_per_req=eff_tpr,
                packed_rows=packed_rows,
                _tbatch_deltas=meta_src._tbatch_deltas,
                skip_topk=eff_skip_topk,
                export_topk=eff_export_topk,
                topk_indices_buf=topk_slice,
            )
            self._bindings[key] = binding
            return binding

    def stage_step_metadata(
        self,
        binding: MlaGeometryBinding,
        *,
        active_rows: int,
        block_table: torch.Tensor | None = None,
        slot_mapping: torch.Tensor | None = None,
        seq_lens: torch.Tensor | None = None,
        positions: torch.Tensor | None = None,
        idx_block_table: torch.Tensor | None = None,
        idx_slot_mapping: torch.Tensor | None = None,
        idx_tail_slot_mapping: torch.Tensor | None = None,
        idx_tail_block_table: torch.Tensor | None = None,
        tail_ring_cap: int | None = None,
        tokens_per_req: int = 1,
    ) -> None:
        """Stage per-step dynamic metadata into static NPU pointers before FULL_GRAPH replay.

        Guarantees padding safety: rows >= active_rows always have row_valid=0, slot=-1, seq_len=0.
        Refuses silent block_table truncation (raises ValueError if incoming width > static buffer).
        Zero D2H syncs, zero dynamic allocations.
        """
        rows = binding.rows
        if isinstance(active_rows, bool) or not isinstance(active_rows, int) or not 0 <= active_rows <= rows:
            raise ValueError(f"MLA active_rows ({active_rows!r}) out of range [0, {rows}]")
        if isinstance(tokens_per_req, bool) or not isinstance(tokens_per_req, int) or tokens_per_req < 1:
            raise ValueError(f"MLA tokens_per_req ({tokens_per_req!r}) must be a positive integer")
        n = active_rows
        tpr = int(tokens_per_req)
        min_ring_cap = max(4, int(self.config.index_kpool)) + (tpr - 1)
        if tail_ring_cap is not None:
            if (
                isinstance(tail_ring_cap, bool)
                or not isinstance(tail_ring_cap, int)
                or tail_ring_cap < min_ring_cap
                or tail_ring_cap > 0x7FFFFFFF
            ):
                raise ValueError(
                    f"MLA tail_ring_cap ({tail_ring_cap!r}) out of supported range [{min_ring_cap}, 2^31-1]"
                )
            if tail_ring_cap != int(binding.tail_ring_cap):
                raise ValueError(
                    f"MLA tail_ring_cap ({tail_ring_cap}) disagrees with bound tail_ring_cap ({binding.tail_ring_cap})"
                )
        is_tbatch = bool(getattr(binding, "tbatch_fusion", False)) and tpr > 1
        if tpr > 1 and not is_tbatch:
            spec_bufs = (
                binding.spec_slot_mapping_buf,
                binding.spec_seq_lens_buf,
                binding.spec_positions_buf,
                binding.spec_idx_slot_mapping_buf,
                binding.spec_idx_tail_slot_mapping_buf,
            )
            if any(b is None or tuple(b.shape) != (tpr, rows) for b in spec_bufs):
                raise ValueError(
                    f"MLA binding lacks static ({tpr}, {rows}) speculative metadata buffers for tokens_per_req={tpr}"
                )
        elif is_tbatch:
            packed_m = rows * tpr
            for vec_buf in (
                binding.row_valid_buf,
                binding.slot_mapping_buf,
                binding.seq_lens_buf,
                binding.positions_buf,
                binding.idx_slot_mapping_buf,
                binding.idx_tail_slot_mapping_buf,
            ):
                if vec_buf is None or tuple(vec_buf.shape) != (packed_m,):
                    raise ValueError(
                        f"MLA Key-31 binding requires flat ({packed_m},) metadata buffers for B={rows}, T={tpr}"
                    )
        # Validate all incoming 1D/2D tensor shapes upfront before mutating any static buffer.
        if n > 0:
            req_tokens = n * tpr
            for vec_name, vec, min_len in (
                ("slot_mapping", slot_mapping, req_tokens),
                ("seq_lens", seq_lens, n),
                ("positions", positions, req_tokens),
                ("idx_slot_mapping", idx_slot_mapping, req_tokens),
                ("idx_tail_slot_mapping", idx_tail_slot_mapping, req_tokens),
            ):
                if vec is not None and (vec.ndim != 1 or int(vec.shape[0]) < min_len):
                    raise ValueError(
                        f"MLA {vec_name} must be 1D with at least {min_len} elements, got shape={tuple(vec.shape)}"
                    )
            for tbl_name, dst_tbl, src_tbl, allow_2_1 in (
                ("block_table", binding.block_table_buf, block_table, False),
                ("idx_block_table", binding.idx_block_table_buf, idx_block_table, False),
                ("idx_tail_block_table", binding.idx_tail_block_table_buf, idx_tail_block_table, True),
            ):
                if dst_tbl is None or src_tbl is None:
                    continue
                if src_tbl.ndim != 2 or int(src_tbl.shape[0]) < n or int(src_tbl.shape[1]) < 1:
                    raise ValueError(f"MLA {tbl_name} must be 2D with >= ({n}, 1), got shape={tuple(src_tbl.shape)}")
                src_cols, buf_cols = int(src_tbl.shape[1]), int(dst_tbl.shape[1])
                if not (allow_2_1 and buf_cols == 2 and src_cols == 1) and src_cols > buf_cols:
                    raise ValueError(f"MLA {tbl_name} width ({src_cols}) exceeds pinned graph buffer ({buf_cols})")

        def _stage_2d_opt(dst: torch.Tensor | None, src: torch.Tensor | None, prev_n: int, prev_cols: int) -> int:
            if dst is None:
                return 0
            if src is None or n == 0:
                if prev_n < 0:
                    dst.fill_(-1)
                elif prev_n > 0 and prev_cols > 0:
                    dst[:prev_n, :prev_cols].fill_(-1)
                return 0
            src_cols = int(src.shape[1])
            src_view = src[:n, :src_cols]
            dst[:n, :src_cols].copy_(src_view if src_view.dtype == torch.int32 else src_view.to(torch.int32))
            if prev_n < 0:
                if src_cols < int(dst.shape[1]):
                    dst[:n, src_cols:].fill_(-1)
                if n < rows:
                    dst[n:].fill_(-1)
            else:
                if prev_cols > src_cols:
                    clear_rows = min(n, prev_n)
                    if clear_rows > 0:
                        dst[:clear_rows, src_cols:prev_cols].fill_(-1)
                if n < prev_n and prev_cols > 0:
                    dst[n:prev_n, :prev_cols].fill_(-1)
            return src_cols

        shared = getattr(binding, "shared_meta_bufs", None)
        state = shared if shared is not None else binding
        is_shared = shared is not None
        prev_n = state.last_active_rows
        try:
            active_token_rows = n * tpr if is_tbatch else n
            prev_token_rows = prev_n * tpr if (is_tbatch and prev_n >= 0) else prev_n
            total_token_rows = rows * tpr if is_tbatch else rows
            if is_shared and prev_token_rows >= 0:
                if active_token_rows > prev_token_rows:
                    binding.row_valid_buf[prev_token_rows:active_token_rows].fill_(1)
                elif active_token_rows < prev_token_rows:
                    binding.row_valid_buf[active_token_rows:prev_token_rows].zero_()
            else:
                binding.row_valid_buf.zero_()
                if active_token_rows > 0:
                    binding.row_valid_buf[:active_token_rows].fill_(1)

            def _stage_1d(dst: torch.Tensor | None, src: torch.Tensor | None, dtype: torch.dtype, pad_val: int) -> None:
                if dst is None:
                    return
                if not is_shared or src is None:
                    dst.zero_() if pad_val == 0 else dst.fill_(pad_val)
                    if src is not None and active_token_rows > 0:
                        s_view = src[:active_token_rows]
                        dst[:active_token_rows].copy_(s_view if s_view.dtype == dtype else s_view.to(dtype))
                    return
                if active_token_rows > 0:
                    s_view = src[:active_token_rows]
                    dst[:active_token_rows].copy_(s_view if s_view.dtype == dtype else s_view.to(dtype))
                if prev_token_rows < 0:
                    if active_token_rows < total_token_rows:
                        dst[active_token_rows:].zero_() if pad_val == 0 else dst[active_token_rows:].fill_(pad_val)
                elif active_token_rows < prev_token_rows:
                    (
                        dst[active_token_rows:prev_token_rows].zero_()
                        if pad_val == 0
                        else dst[active_token_rows:prev_token_rows].fill_(pad_val)
                    )

            def _stage_tbatch_seq_lens(dst: torch.Tensor | None, src: torch.Tensor | None) -> None:
                if dst is None:
                    return
                if not is_shared or src is None:
                    dst.zero_()
                if src is not None and n > 0:
                    base = src[:n]
                    base_i32 = base if base.dtype == torch.int32 else base.to(torch.int32)
                    deltas = getattr(binding, "_tbatch_deltas", None)
                    if deltas is None or int(deltas.numel()) != tpr or deltas.device != dst.device:
                        deltas = torch.arange(tpr - 1, -1, -1, dtype=torch.int32, device=dst.device)
                        binding._tbatch_deltas = deltas
                    # Vectorized request-major causal lengths: seq_len(b, t) = max(1, seq_len_b - (T - 1 - t))
                    dst[:active_token_rows].view(n, tpr).copy_(
                        (base_i32.unsqueeze(1) - deltas.unsqueeze(0)).clamp_(min=1)
                    )
                if is_shared and src is not None:
                    if prev_token_rows < 0:
                        if active_token_rows < total_token_rows:
                            dst[active_token_rows:].zero_()
                    elif active_token_rows < prev_token_rows:
                        dst[active_token_rows:prev_token_rows].zero_()

            def _stage_spec_1d(
                dst: torch.Tensor | None, src: torch.Tensor | None, dtype: torch.dtype, pad_val: int
            ) -> None:
                if dst is None:
                    return
                if not is_shared or src is None:
                    dst.zero_() if pad_val == 0 else dst.fill_(pad_val)
                    if src is not None and n > 0:
                        for t in range(tpr):
                            s_t = src[t : n * tpr : tpr]
                            dst[t, :n].copy_(s_t if s_t.dtype == dtype else s_t.to(dtype))
                    return
                if n > 0:
                    for t in range(tpr):
                        s_t = src[t : n * tpr : tpr]
                        dst[t, :n].copy_(s_t if s_t.dtype == dtype else s_t.to(dtype))
                if prev_n < 0:
                    if n < rows:
                        dst[:, n:].zero_() if pad_val == 0 else dst[:, n:].fill_(pad_val)
                elif n < prev_n:
                    dst[:, n:prev_n].zero_() if pad_val == 0 else dst[:, n:prev_n].fill_(pad_val)

            def _stage_spec_seq_lens(dst: torch.Tensor | None, src: torch.Tensor | None) -> None:
                if dst is None:
                    return
                if not is_shared or src is None:
                    dst.zero_()
                    if src is not None and n > 0:
                        base = src[:n]
                        base_i32 = base if base.dtype == torch.int32 else base.to(torch.int32)
                        for t in range(tpr):
                            dst_t = dst[t, :n]
                            dst_t.copy_(base_i32)
                            delta = (tpr - 1) - t
                            if delta > 0:
                                dst_t.sub_(delta)
                            dst_t.clamp_(min=1)
                    return
                if n > 0:
                    base = src[:n]
                    base_i32 = base if base.dtype == torch.int32 else base.to(torch.int32)
                    for t in range(tpr):
                        dst_t = dst[t, :n]
                        dst_t.copy_(base_i32)
                        delta = (tpr - 1) - t
                        if delta > 0:
                            dst_t.sub_(delta)
                        dst_t.clamp_(min=1)
                if prev_n < 0:
                    if n < rows:
                        dst[:, n:].zero_()
                elif n < prev_n:
                    dst[:, n:prev_n].zero_()

            if tpr == 1:
                _stage_1d(binding.slot_mapping_buf, slot_mapping, torch.int64, -1)
                _stage_1d(binding.seq_lens_buf, seq_lens, torch.int32, 0)
                _stage_1d(binding.positions_buf, positions, torch.int32, 0)
                _stage_1d(binding.idx_slot_mapping_buf, idx_slot_mapping, torch.int64, -1)
                _stage_1d(binding.idx_tail_slot_mapping_buf, idx_tail_slot_mapping, torch.int64, -1)
            elif is_tbatch:
                _stage_1d(binding.slot_mapping_buf, slot_mapping, torch.int64, -1)
                _stage_tbatch_seq_lens(binding.seq_lens_buf, seq_lens)
                _stage_1d(binding.positions_buf, positions, torch.int32, 0)
                _stage_1d(binding.idx_slot_mapping_buf, idx_slot_mapping, torch.int64, -1)
                _stage_1d(binding.idx_tail_slot_mapping_buf, idx_tail_slot_mapping, torch.int64, -1)
            else:
                _stage_spec_1d(binding.spec_slot_mapping_buf, slot_mapping, torch.int64, -1)
                _stage_spec_seq_lens(binding.spec_seq_lens_buf, seq_lens)
                _stage_spec_1d(binding.spec_positions_buf, positions, torch.int32, 0)
                _stage_spec_1d(binding.spec_idx_slot_mapping_buf, idx_slot_mapping, torch.int64, -1)
                _stage_spec_1d(binding.spec_idx_tail_slot_mapping_buf, idx_tail_slot_mapping, torch.int64, -1)
            state.last_kv_bt_cols = _stage_2d_opt(binding.block_table_buf, block_table, prev_n, state.last_kv_bt_cols)
            state.last_idx_bt_cols = _stage_2d_opt(
                binding.idx_block_table_buf, idx_block_table, prev_n, state.last_idx_bt_cols
            )
            if binding.idx_tail_block_table_buf is not None:
                prev_tail_cols = state.last_tail_bt_cols
                if idx_tail_block_table is None or n == 0:
                    if prev_n < 0:
                        binding.idx_tail_block_table_buf.fill_(-1)
                    elif prev_n > 0 and prev_tail_cols > 0:
                        binding.idx_tail_block_table_buf[:prev_n, :prev_tail_cols].fill_(-1)
                    state.last_tail_bt_cols = 0
                    if is_shared:
                        shared.last_ring_cap = -1
                        shared.last_ring_cap_rows = 0
                else:
                    src_cols = int(idx_tail_block_table.shape[1])
                    buf_cols = int(binding.idx_tail_block_table_buf.shape[1])
                    if buf_cols == 2 and src_cols in (1, 2):
                        ring_cap = int(tail_ring_cap) if tail_ring_cap is not None else int(binding.tail_ring_cap)
                        tbt_src = idx_tail_block_table[:n, 0]
                        binding.idx_tail_block_table_buf[:n, 0].copy_(
                            tbt_src if tbt_src.dtype == torch.int32 else tbt_src.to(torch.int32)
                        )
                        if is_shared:
                            if ring_cap != shared.last_ring_cap:
                                binding.idx_tail_block_table_buf[:n, 1].fill_(ring_cap)
                                shared.last_ring_cap = ring_cap
                                shared.last_ring_cap_rows = n
                            elif n > shared.last_ring_cap_rows:
                                binding.idx_tail_block_table_buf[shared.last_ring_cap_rows : n, 1].fill_(ring_cap)
                                shared.last_ring_cap_rows = n
                        else:
                            binding.idx_tail_block_table_buf[:n, 1].fill_(ring_cap)
                        if prev_n < 0:
                            if n < rows:
                                binding.idx_tail_block_table_buf[n:].fill_(-1)
                            if is_shared:
                                shared.last_ring_cap_rows = n
                        elif n < prev_n:
                            binding.idx_tail_block_table_buf[n:prev_n, :2].fill_(-1)
                            if is_shared:
                                shared.last_ring_cap_rows = min(shared.last_ring_cap_rows, n)
                        state.last_tail_bt_cols = 2
                    else:
                        state.last_tail_bt_cols = _stage_2d_opt(
                            binding.idx_tail_block_table_buf, idx_tail_block_table, prev_n, prev_tail_cols
                        )
                        if is_shared:
                            shared.last_ring_cap = -1
                            shared.last_ring_cap_rows = 0
            if is_shared and any(
                t is None for t in (slot_mapping, seq_lens, positions, idx_slot_mapping, idx_tail_slot_mapping)
            ):
                state.last_active_rows = -1
            else:
                state.last_active_rows = n
        except BaseException:
            state.last_active_rows = -1
            state.last_kv_bt_cols = 0
            state.last_idx_bt_cols = 0
            state.last_tail_bt_cols = 0
            if is_shared:
                shared.last_ring_cap = -1
                shared.last_ring_cap_rows = 0
            raise

    def run_binding(
        self,
        binding: MlaGeometryBinding,
        *,
        hidden_states: torch.Tensor | None = None,
        residual: torch.Tensor | None = None,
        post: torch.Tensor | None = None,
        comb: torch.Tensor | None = None,
        copy_outputs_to_bank_padded: bool = False,
        reset_status: bool = False,
        tokens_per_req: int = 1,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        """Launch MegakernelMhcMlaMoe on pinned static buffers (graph-capturable, 0 syncs)."""
        if self._closed or self._failed:
            raise RuntimeError("MLA MC2 session is closed or failed")
        if isinstance(tokens_per_req, bool) or not isinstance(tokens_per_req, int) or tokens_per_req < 1:
            raise ValueError(f"MLA tokens_per_req must be a positive integer, got {tokens_per_req!r}")
        c = self.config
        if tokens_per_req > 1 and not bool(getattr(binding, "tbatch_fusion", False)):
            if not c.enable_mhc or binding.bank is None:
                raise ValueError("MLA speculative unrolling requires backbone mHC binding with ping-pong output bank")
            if binding.prepared_handle is None:
                raise RuntimeError("MegaKernelMlaTorchSession requires repeatable prepared executor")
            if self.capture_routes:
                raise ValueError("diagnostic route capture requires tokens_per_req == 1")
            if (
                binding.spec_slot_mapping_buf is None
                or binding.spec_seq_lens_buf is None
                or binding.spec_positions_buf is None
                or binding.spec_idx_slot_mapping_buf is None
                or binding.spec_idx_tail_slot_mapping_buf is None
                or binding.slot_mapping_buf is None
                or binding.seq_lens_buf is None
                or binding.positions_buf is None
                or binding.idx_slot_mapping_buf is None
                or binding.idx_tail_slot_mapping_buf is None
                or binding.post_h_post_buf is None
                or binding.post_h_res_buf is None
            ):
                raise ValueError("MLA speculative unrolling requires pinned spec metadata and mHC buffers")
            if hidden_states is None or residual is None or post is None or comb is None:
                raise ValueError("MLA speculative unrolling requires hidden_states, residual, post, and comb")
            rows = binding.rows
            tpr = int(tokens_per_req)
            total_tokens = rows * tpr
            hidden_3d = hidden_states.reshape(rows, tpr, 4096)
            res_4d = residual.reshape(rows, tpr, 4, 4096)
            post_4d = post.reshape(rows, tpr, 4, 1)
            comb_4d = comb.reshape(rows, tpr, 4, 4)
            spec_out = binding.bank.get_spec_outputs(tpr)
            if binding.spec_status_bufs is None:
                binding.spec_status_bufs = {}
            spec_status = binding.spec_status_bufs.get(tpr)
            if spec_status is None:
                with torch.inference_mode(False):
                    spec_status = aligned_empty((tpr, 8), torch.int32, self.pool.device).fill_(-(2**31))
                binding.spec_status_bufs[tpr] = spec_status
            for t in range(tpr):
                binding.slot_mapping_buf.copy_(binding.spec_slot_mapping_buf[t])
                binding.seq_lens_buf.copy_(binding.spec_seq_lens_buf[t])
                binding.positions_buf.copy_(binding.spec_positions_buf[t])
                binding.idx_slot_mapping_buf.copy_(binding.spec_idx_slot_mapping_buf[t])
                binding.idx_tail_slot_mapping_buf.copy_(binding.spec_idx_tail_slot_mapping_buf[t])
                _stage_input(binding.x_buf, hidden_3d[:, t])
                _stage_input(binding.residual_buf, res_4d[:, t])
                _stage_input(binding.post_h_post_buf, post_4d[:, t])
                _stage_input(binding.post_h_res_buf, comb_4d[:, t])
                binding.outputs[6].fill_(-(2**31))
                binding.prepared_handle.run()
                spec_status[t].copy_(binding.outputs[6])
                spec_out.hidden[:, t].copy_(binding.outputs[0])
                spec_out.residual[:, t].copy_(binding.outputs[1])
                spec_out.post[:, t].copy_(binding.outputs[2])
                spec_out.comb[:, t].copy_(binding.outputs[3])
            self.last_route_ids = None
            self.last_route_weights = None
            return (
                spec_out.hidden.view(total_tokens, 4096),
                spec_out.residual.view(total_tokens, 4, 4096),
                spec_out.post.view(total_tokens, 4, 1),
                spec_out.comb.view(total_tokens, 4, 4),
            )
        eff_rows = int(getattr(binding, "packed_rows", 0) or binding.rows)
        if binding.direct_prev_bank is not None and c.enable_mhc:
            # Direct link from upstream KDA/MLA _OutputBank: x_buf/residual_buf are already zero-copy
            # aliases of direct_prev_bank[37]/[15], so NEVER overwrite them from custom-op stub args!
            if eff_rows > 1:
                assert binding.post_h_post_buf is not None and binding.post_h_res_buf is not None
                binding.post_h_post_buf.view(eff_rows, 4).copy_(binding.direct_prev_bank.non_status[17][:, :4])
                binding.post_h_res_buf.view(eff_rows, 16).copy_(binding.direct_prev_bank.non_status[18][:, :16])
        else:
            if hidden_states is not None:
                _stage_input(binding.x_buf, hidden_states)
            if not c.enable_mhc and residual is None:
                # Real Glm5NextMultiTokenPredictorLayer calls mtp_block(..., residual=None);
                # Glm5NextDecoderLayer sets residual = hidden_states prior to input_layernorm!
                src_res = hidden_states if hidden_states is not None else binding.x_buf
                _stage_input(binding.residual_buf, src_res)
            elif residual is not None:
                _stage_input(binding.residual_buf, residual)
            if c.enable_mhc:
                if post is not None and binding.post_h_post_buf is not None:
                    _stage_input(binding.post_h_post_buf, post.reshape_as(binding.post_h_post_buf))
                if comb is not None and binding.post_h_res_buf is not None:
                    _stage_input(binding.post_h_res_buf, comb.reshape_as(binding.post_h_res_buf))

        if reset_status:
            binding.outputs[6].fill_(-(2**31))

        if binding.prepared_handle is not None:
            binding.prepared_handle.run()
        else:
            raise RuntimeError("MegaKernelMlaTorchSession requires repeatable prepared executor")

        if self.capture_routes:
            self.last_route_ids = aligned_copy(binding.outputs[4])
            self.last_route_weights = aligned_copy(binding.outputs[5])
        else:
            self.last_route_ids = None
            self.last_route_weights = None

        y_out, res_out, post_out, comb_out = (
            binding.outputs[0],
            binding.outputs[1],
            binding.outputs[2],
            binding.outputs[3],
        )
        if c.enable_mhc and copy_outputs_to_bank_padded and binding.bank is not None and eff_rows > 1:
            # Mirror compact ffn_post/ffn_comb into KDA's 512B-padded bank[17]/[18] for MLA -> KDA direct_link!
            binding.bank.non_status[17][:, :4].copy_(post_out.view(eff_rows, 4))
            binding.bank.non_status[18][:, :16].copy_(comb_out.view(eff_rows, 16))
        if not c.enable_mhc:
            # MTP mtp_block contract: return unsummed (y, ffn_residual, None, None) to shared_head.norm!
            return y_out, res_out, None, None
        return y_out, res_out, post_out, comb_out

    def close(self) -> None:
        with self._lock:
            self._closed = True
            self.last_route_ids = None
            self.last_route_weights = None
            for binding in self._bindings.values():
                if binding.prepared_handle is not None and hasattr(binding.prepared_handle, "close"):
                    binding.prepared_handle.close()
            self._bindings.clear()
        if hasattr(self.pool, "_on_session_closed"):
            self.pool._on_session_closed(self)


def create_mla_torch_session(
    config: MlaSessionConfig,
    *,
    layer_idx: int,
    layer_ordinal: int,
    static_weights: Mapping[str, Any],
    buffer_pool: SharedStepBufferPool,
    op: Any = None,
    prepare_fn: Any = None,
) -> MegaKernelMlaTorchSession:
    """Create a production MegakernelMhcMlaMoe Torch session sharing buffer_pool with KDA."""
    if op is None:
        op, prepare_fn = load_torch_mla_extension()
    return MegaKernelMlaTorchSession(
        config,
        layer_idx=layer_idx,
        layer_ordinal=layer_ordinal,
        static_weights=static_weights,
        buffer_pool=buffer_pool,
        op=op,
        prepare_fn=prepare_fn,
    )
