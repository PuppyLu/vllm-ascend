# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""CPU unit tests for Qwen4Exp LightningQwen4QsaMoe adapter, ABI, weights, and FULL ACLGraph."""

from __future__ import annotations

import ast
import importlib
import os
import sys
import types
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Literal, Optional

import pytest
import torch

_REPO_ROOT = Path(__file__).resolve().parents[3]


def _ensure_qwen4_package_importable() -> None:
    """Allow direct CPU unit testing of qwen4_exp mega_kernel modules without full NPU vllm."""
    if "vllm_ascend.models.qwen4_exp.mega_kernel_abi" in sys.modules:
        return
    try:
        importlib.import_module("vllm_ascend.models.qwen4_exp.mega_kernel_abi")
        return
    except Exception:
        # Clean up any partial package import before installing lightweight namespace shims.
        for mod_name in list(sys.modules):
            if mod_name == "vllm_ascend" or mod_name.startswith("vllm_ascend."):
                sys.modules.pop(mod_name, None)

    for pkg, pkg_dir in (
        ("vllm_ascend", _REPO_ROOT / "vllm_ascend"),
        ("vllm_ascend.models", _REPO_ROOT / "vllm_ascend" / "models"),
        ("vllm_ascend.models.qwen4_exp", _REPO_ROOT / "vllm_ascend" / "models" / "qwen4_exp"),
    ):
        mod = types.ModuleType(pkg)
        mod.__path__ = [str(pkg_dir)]  # type: ignore[attr-defined]
        sys.modules[pkg] = mod
    sys.modules["vllm_ascend"].models = sys.modules["vllm_ascend.models"]  # type: ignore[attr-defined]
    sys.modules["vllm_ascend.models"].qwen4_exp = sys.modules["vllm_ascend.models.qwen4_exp"]  # type: ignore[attr-defined]


_ensure_qwen4_package_importable()

from vllm_ascend.models.qwen4_exp.mega_kernel_abi import (  # noqa: E402
    QWEN4_BLOCK_TOPK,
    QWEN4_FLOAT_ATTR_NAMES,
    QWEN4_INPUT_NAMES,
    QWEN4_INT_ATTR_NAMES,
    QWEN4_MC2_STRING_ATTR_NAMES,
    QWEN4_OUTPUT_NAMES,
    QWEN4_REQUIRED_INPUT_NAMES,
    QWEN4_TILING_KEY_COMPACT_T1,
    QWEN4_TILING_KEY_GENERAL,
    QWEN4_TILING_KEY_MTP_TBATCH,
    Qwen4LayerAttrs,
    aligned_empty,
    decode_qwen4_status,
    pack_qwen4_inputs,
    pack_qwen4_outputs,
    qwen4_local_dims,
    stage_qwen4_pad_partial_metadata,
    validate_qwen4_tp_world_size,
)
from vllm_ascend.models.qwen4_exp.mega_kernel_adapter import (  # noqa: E402
    Qwen4HcStreamPingPongBank,
    Qwen4SparseCacheBinding,
    Qwen4UnsupportedDecode,
)
from vllm_ascend.models.qwen4_exp.mega_kernel_bootstrap import (  # noqa: E402
    QWEN4_FALLBACK_SYMBOL_PAIR,
    QWEN4_PRIMARY_SYMBOL_PAIR,
    Qwen4TopologyConfig,
    bootstrap_qwen4_lightning_kernel,
    check_async_scheduling_guard,
    collect_qwen4_qsa_moe_layers,
    probe_qwen4_opapi_library,
    validate_qwen4_topology,
)
from vllm_ascend.models.qwen4_exp.mega_kernel_weights import (  # noqa: E402
    Qwen4WeightContractError,
    extract_qwen4_layer_weights,
    is_fractal_nz,
    reuse_or_align_qwen4_weights,
)

# Compact unit-test geometry keeping CPU tests fast while exercising every ABI contract.
_H = 128
_HC_C = 4
_HC_R = 32
_N_Q = 8
_N_KV = 2
_D = 64
_R = 32
_IDX_H = 4
_IDX_D = 32
_BLK_TOPK = 16
_E = 16
_TOP_K = 4
_D_FF = 64
_D_SH = 64


def _make_linear(
    out_features: int,
    in_features: int,
    *,
    int8: bool = True,
    scale_dtype: torch.dtype = torch.float32,
) -> SimpleNamespace:
    if int8:
        w = torch.randint(-8, 8, (out_features, in_features), dtype=torch.int8)
        s = torch.ones((out_features,), dtype=scale_dtype)
        return SimpleNamespace(weight=w, weight_scale=s)
    return SimpleNamespace(weight=torch.zeros((out_features, in_features), dtype=torch.bfloat16))


def _make_mock_qwen4_layer(
    layer_idx: int,
    *,
    tp_world_size: int = 2,
    ep_world_size: int = 2,
    moe_mode: int = 1,
    hc_streams: int = _HC_C,
    hc_lowrank: int = _HC_R,
    use_prepared_textgr: bool = True,
    fused_qkv_mode: str = "fused_gated",
    proj_int8: bool = True,
    exp_int8: bool = True,
    routed_nz: bool = False,
    with_indexer: bool = True,
    with_shared_expert: bool = True,
    with_shared_gate: bool = True,
    with_router_bias: bool = False,
    has_ple: bool = False,
) -> SimpleNamespace:
    dims = qwen4_local_dims(
        tp_world_size,
        ep_world_size=ep_world_size,
        moe_mode=moe_mode,
        num_q_heads=_N_Q,
        num_kv_heads=_N_KV,
        num_routed_experts=_E,
        shared_inter_size=_D_SH if with_shared_expert else 0,
        moe_inter_size=_D_FF,
    )
    q_dim = dims.num_local_q_heads * _D
    kv_dim = 2 * dims.num_local_kv_heads * _D
    hyper_h = hc_streams * _H

    def _make_hc() -> SimpleNamespace | None:
        if hc_streams == 1:
            return None
        if use_prepared_textgr:
            return SimpleNamespace(
                hc_norm=SimpleNamespace(weight=torch.ones((hyper_h,), dtype=torch.bfloat16)),
                _textgr_down=torch.zeros((hc_lowrank, hyper_h), dtype=torch.bfloat16),
                _textgr_up=torch.zeros((hyper_h, hc_lowrank), dtype=torch.bfloat16),
                _textgr_gate=torch.zeros((hc_streams, hyper_h), dtype=torch.bfloat16),
            )
        return SimpleNamespace(
            hc_norm=SimpleNamespace(weight=torch.ones((hyper_h,), dtype=torch.bfloat16)),
            input_mix_weight_down_block_inject=SimpleNamespace(
                weight=torch.zeros((hc_lowrank + hc_streams, hyper_h), dtype=torch.bfloat16)
            ),
            input_mix_weight_up=SimpleNamespace(weight=torch.zeros((hyper_h, hc_lowrank), dtype=torch.bfloat16)),
        )

    attn_fields: dict[str, Any] = {
        "q_norm": SimpleNamespace(weight=torch.ones((_D,), dtype=torch.bfloat16)),
        "k_norm": SimpleNamespace(weight=torch.ones((_D,), dtype=torch.bfloat16)),
        "o_proj": _make_linear(_H, q_dim, int8=proj_int8),
    }
    if fused_qkv_mode == "fused_gated":
        attn_fields["qkv_proj"] = _make_linear(2 * q_dim + kv_dim, _H, int8=proj_int8)
    elif fused_qkv_mode == "fused_ungated":
        attn_fields["qkv_proj"] = _make_linear(q_dim + kv_dim, _H, int8=proj_int8)
    else:
        attn_fields["q_proj"] = _make_linear(q_dim, _H, int8=proj_int8)
        attn_fields["k_proj"] = _make_linear(kv_dim // 2, _H, int8=proj_int8)
        attn_fields["v_proj"] = _make_linear(kv_dim // 2, _H, int8=proj_int8)
        attn_fields["attn_gate_proj"] = _make_linear(q_dim, _H, int8=proj_int8)

    if with_indexer:
        attn_fields["indexer"] = SimpleNamespace(
            index_qk_proj=SimpleNamespace(weight=torch.zeros(((_IDX_H + 1) * _IDX_D, _H), dtype=torch.bfloat16)),
            q_layernorm=SimpleNamespace(weight=torch.ones((_IDX_D,), dtype=torch.bfloat16)),
            k_layernorm=SimpleNamespace(weight=torch.ones((_IDX_D,), dtype=torch.bfloat16)),
        )

    if exp_int8:
        w13 = torch.randint(-4, 4, (dims.num_local_experts, 2 * dims.moe_inter_local, _H), dtype=torch.int8)
        w2 = torch.randint(-4, 4, (dims.num_local_experts, _H, dims.moe_inter_local), dtype=torch.int8)
        w13_s = torch.ones((dims.num_local_experts, 2 * dims.moe_inter_local), dtype=torch.float32)
        w2_s = torch.ones((dims.num_local_experts, _H), dtype=torch.float32)
    else:
        w13 = torch.zeros((dims.num_local_experts, 2 * dims.moe_inter_local, _H), dtype=torch.bfloat16)
        w2 = torch.zeros((dims.num_local_experts, _H, dims.moe_inter_local), dtype=torch.bfloat16)
        w13_s = w2_s = None
    if routed_nz:
        w13._qwen4_npu_format_override = 29  # type: ignore[attr-defined]
        w2._qwen4_npu_format_override = 29  # type: ignore[attr-defined]

    routed_mod = SimpleNamespace(w13_weight=w13, w13_weight_scale=w13_s, w2_weight=w2, w2_weight_scale=w2_s)
    gate_mod = SimpleNamespace(
        weight=torch.zeros((_E, _H), dtype=torch.bfloat16),
        e_score_correction_bias=torch.zeros((_E,), dtype=torch.float32) if with_router_bias else None,
    )
    mlp_fields: dict[str, Any] = {
        "gate": gate_mod,
        "experts": SimpleNamespace(routed_experts=routed_mod),
    }
    if with_shared_expert:
        mlp_fields["shared_expert"] = SimpleNamespace(
            gate_up_proj=_make_linear(2 * dims.shared_inter_local, _H, int8=exp_int8),
            down_proj=_make_linear(_H, dims.shared_inter_local, int8=exp_int8),
        )
        if with_shared_gate:
            mlp_fields["shared_expert_gate"] = SimpleNamespace(weight=torch.zeros((1, _H), dtype=torch.bfloat16))

    return SimpleNamespace(
        layer_idx=layer_idx,
        attn_hc=_make_hc(),
        ffn_hc=_make_hc(),
        input_layernorm=SimpleNamespace(weight=torch.ones((_H,), dtype=torch.bfloat16)),
        post_attention_layernorm=SimpleNamespace(weight=torch.ones((_H,), dtype=torch.bfloat16)),
        self_attn=SimpleNamespace(**attn_fields),
        mlp=SimpleNamespace(**mlp_fields),
        has_ple=has_ple,
    )


class _MockPreparedExecutor:
    def __init__(self, inputs: list[torch.Tensor | None], outputs: list[torch.Tensor], int_attrs: list[int], ext: Any):
        self.inputs = inputs
        self.outputs = outputs
        self.int_attrs = int_attrs
        self.ext = ext
        self.closed = False
        self._ws = torch.empty((64,), dtype=torch.uint8)

    def run(self) -> None:
        assert not self.closed
        self.ext.run_log.append((len(self.inputs), len(self.outputs), tuple(self.int_attrs)))
        x = self.inputs[0]
        assert x is not None
        self.outputs[0].copy_(x + 1.0)
        if self.ext.write_status_code is not None:
            self.outputs[4][0] = self.ext.write_status_code
            self.outputs[4][1] = int(x.shape[0])
            self.outputs[4][2] = 1
            self.outputs[4][3] = self.int_attrs[19]

    def workspace(self) -> torch.Tensor:
        return self._ws

    def close(self) -> None:
        self.closed = True


class _MockQwen4Ext:
    def __init__(self, *, repeatable: bool = True, write_status_code: int | None = 0) -> None:
        self._repeatable = repeatable
        self.write_status_code = write_status_code
        self.out_calls: list[dict[str, Any]] = []
        self.prepare_calls: list[dict[str, Any]] = []
        self.run_log: list[tuple[int, int, tuple[int, ...]]] = []

    def supports_repeatable_executor(self) -> bool:
        return self._repeatable

    def lightning_qwen4_qsa_moe_out(
        self,
        inputs: list[torch.Tensor | None],
        outputs: list[torch.Tensor],
        int_attrs: list[int],
        float_attrs: list[float],
        tp_group: str,
        ep_group: str,
        tp_algorithm: str,
        ep_algorithm: str,
        opapi_path: str = "",
    ) -> list[torch.Tensor]:
        self.out_calls.append(
            {
                "inputs": inputs,
                "outputs": outputs,
                "int_attrs": list(int_attrs),
                "float_attrs": list(float_attrs),
                "mc2": (tp_group, ep_group, tp_algorithm, ep_algorithm),
                "opapi_path": opapi_path,
            }
        )
        x = inputs[0]
        assert x is not None
        outputs[0].copy_(x + 1.0)
        if self.write_status_code is not None:
            outputs[4][0] = self.write_status_code
            outputs[4][1] = int(x.shape[0])
            outputs[4][2] = 1
            outputs[4][3] = int_attrs[19]
        return outputs

    def prepare_lightning_qwen4_qsa_moe(
        self,
        inputs: list[torch.Tensor | None],
        outputs: list[torch.Tensor],
        int_attrs: list[int],
        float_attrs: list[float],
        tp_group: str,
        ep_group: str,
        tp_algorithm: str,
        ep_algorithm: str,
        workspace: torch.Tensor | None = None,
        opapi_path: str = "",
    ) -> _MockPreparedExecutor:
        self.prepare_calls.append(
            {
                "num_inputs": len(inputs),
                "num_outputs": len(outputs),
                "int_attrs": list(int_attrs),
                "float_attrs": list(float_attrs),
                "mc2": (tp_group, ep_group, tp_algorithm, ep_algorithm),
                "workspace": workspace,
                "opapi_path": opapi_path,
            }
        )
        return _MockPreparedExecutor(inputs, outputs, int_attrs, self)


def _make_caches(
    num_layers: int, *, tp_world_size: int = 2, with_indexer: bool = True
) -> dict[int, Qwen4SparseCacheBinding]:
    dims = qwen4_local_dims(
        tp_world_size,
        num_q_heads=_N_Q,
        num_kv_heads=_N_KV,
        num_routed_experts=_E,
        moe_inter_size=_D_FF,
        shared_inter_size=_D_SH,
    )
    bindings: dict[int, Qwen4SparseCacheBinding] = {}
    for idx in range(num_layers):
        k_cache = torch.zeros((4, 128, dims.num_local_kv_heads, _D), dtype=torch.bfloat16)
        v_cache = torch.zeros((4, 128, dims.num_local_kv_heads, _D), dtype=torch.bfloat16)
        raw_k = torch.zeros((4, 8, 1, _IDX_D), dtype=torch.bfloat16) if with_indexer else None
        cmp_k = torch.zeros((4, 32, 1, _IDX_D), dtype=torch.bfloat16) if with_indexer else None
        bindings[idx] = Qwen4SparseCacheBinding(
            k_cache=k_cache,
            v_cache=v_cache,
            idx_raw_k_cache=raw_k,
            idx_compressed_k_cache=cmp_k,
        )
    return bindings


def test_qwen4_abi_exact_parity() -> None:
    """Verify exact 47-in / 5-out / 22-int / 5-float / 4-MC2-str ABI layout."""
    assert len(QWEN4_INPUT_NAMES) == 47
    assert QWEN4_INPUT_NAMES[0] == "x"
    assert QWEN4_INPUT_NAMES[5] == "ple_residual"
    assert QWEN4_INPUT_NAMES[6] == "q_weight"
    assert QWEN4_INPUT_NAMES[23] == "idx_qk_weight"
    assert QWEN4_INPUT_NAMES[30] == "selected_blocks_in"
    assert QWEN4_INPUT_NAMES[31] == "ffn_hc_norm_weight"
    assert QWEN4_INPUT_NAMES[35] == "router_weight"
    assert QWEN4_INPUT_NAMES[42] == "routed_gate_up_weight"
    assert QWEN4_INPUT_NAMES[46] == "row_valid"

    assert len(QWEN4_OUTPUT_NAMES) == 5
    assert QWEN4_OUTPUT_NAMES == ("y", "selected_blocks_out", "route_ids", "route_weights", "status_out")
    assert len(QWEN4_INT_ATTR_NAMES) == 22
    assert len(QWEN4_FLOAT_ATTR_NAMES) == 5
    assert len(QWEN4_MC2_STRING_ATTR_NAMES) == 4
    assert len(QWEN4_REQUIRED_INPUT_NAMES) == 18

    attrs = Qwen4LayerAttrs()
    assert len(attrs.to_int_attrs()) == 22
    assert len(attrs.to_float_attrs()) == 5
    assert len(attrs.to_mc2_strings()) == 4
    assert attrs.to_int_attrs()[0] == 4  # hc_streams
    assert attrs.to_int_attrs()[1] == 320  # hc_lowrank
    assert attrs.to_int_attrs()[2] == 1  # indexer_mode
    assert attrs.to_int_attrs()[10] == QWEN4_BLOCK_TOPK


def test_qwen4_topology_dims_and_tiling_keys() -> None:
    """Validate TP1/2/4/8/16 head sharding, KV replication, and Key-20/30/31 selection."""
    for tp in (1, 2, 4, 8, 16):
        validate_qwen4_tp_world_size(tp)
        dims = qwen4_local_dims(tp, tp_rank=tp - 1)
        assert dims.num_local_q_heads == 16 // tp
        assert dims.num_local_kv_heads == (2 if tp == 1 else 1)
        assert dims.moe_inter_local == 1024 // tp
        assert dims.shared_inter_local == 1024 // tp

    with pytest.raises(ValueError, match="Unsupported Qwen4 tp_world_size"):
        validate_qwen4_tp_world_size(3)
    with pytest.raises(ValueError, match="Unsupported Qwen4 tp_world_size"):
        validate_qwen4_tp_world_size(32)

    # EP mode shards experts across ep_world_size while preserving full moe_inter_size.
    ep_dims = qwen4_local_dims(2, ep_world_size=16, moe_mode=0)
    assert ep_dims.num_local_experts == 8
    assert ep_dims.moe_inter_local == 1024

    # Tiling key selection mirrors host tiling: Key-30 (T=1 compact), Key-31 (MTP T>1), Key-20 (general).
    attrs_t1 = Qwen4LayerAttrs(tokens_per_req=1, moe_mode=1)
    assert attrs_t1.select_tiling_key(1, exp_int8=True) == QWEN4_TILING_KEY_COMPACT_T1
    assert attrs_t1.select_tiling_key(64, exp_int8=True) == QWEN4_TILING_KEY_COMPACT_T1
    assert attrs_t1.select_tiling_key(65, exp_int8=True) == QWEN4_TILING_KEY_GENERAL
    assert attrs_t1.select_tiling_key(16, exp_int8=False) == QWEN4_TILING_KEY_GENERAL

    attrs_mtp = Qwen4LayerAttrs(tokens_per_req=4, moe_mode=1)
    assert attrs_mtp.select_tiling_key(16, exp_int8=True) == QWEN4_TILING_KEY_MTP_TBATCH
    assert attrs_mtp.select_tiling_key(256, exp_int8=True) == QWEN4_TILING_KEY_MTP_TBATCH
    with pytest.raises(ValueError, match="divisible by tokens_per_req"):
        attrs_mtp.select_tiling_key(6, exp_int8=True)


def test_weight_extraction_zero_copy_nd_and_fractal_nz() -> None:
    """Verify zero-copy routed expert borrow (ND & FRACTAL_NZ) across HC and QKV variants."""
    for fused_mode, prepared_hc, nz in (
        ("fused_gated", True, False),
        ("fused_ungated", False, True),
        ("separate", True, False),
    ):
        layer = _make_mock_qwen4_layer(
            0,
            use_prepared_textgr=prepared_hc,
            fused_qkv_mode=fused_mode,
            routed_nz=nz,
            with_router_bias=True,
        )
        weights = extract_qwen4_layer_weights(
            layer,
            tp_world_size=2,
            hc_streams=_HC_C,
            hc_lowrank=_HC_R,
            indexer_mode=1,
            hidden_size=_H,
            head_dim=_D,
            num_q_heads=_N_Q,
            num_kv_heads=_N_KV,
            index_n_heads=_IDX_H,
            index_head_dim=_IDX_D,
            num_routed_experts=_E,
            shared_inter_size=_D_SH,
            moe_inter_size=_D_FF,
        )
        # Strict zero-copy borrow of routed experts (identical storage pointers).
        routed = layer.mlp.experts.routed_experts
        assert weights.routed_gate_up_weight.data_ptr() == routed.w13_weight.data_ptr()
        assert weights.routed_down_weight.data_ptr() == routed.w2_weight.data_ptr()
        assert weights.routed_is_nz is nz
        assert is_fractal_nz(weights.routed_gate_up_weight) is nz
        assert weights.has_attn_gate is (fused_mode != "fused_ungated")
        assert weights.has_shared_expert is True

        aligned = reuse_or_align_qwen4_weights(weights.as_input_dict())
        assert aligned["routed_gate_up_weight"] is weights.routed_gate_up_weight
        assert aligned["routed_down_weight"] is weights.routed_down_weight
        assert aligned["q_weight"] is not None
        assert aligned["q_weight"].data_ptr() % 512 == 0

    # hc_streams=1 and BF16 without shared expert or indexer.
    layer_c1 = _make_mock_qwen4_layer(
        1,
        hc_streams=1,
        proj_int8=False,
        exp_int8=False,
        with_indexer=False,
        with_shared_expert=False,
    )
    w_c1 = extract_qwen4_layer_weights(
        layer_c1,
        tp_world_size=2,
        hc_streams=1,
        hc_lowrank=0,
        indexer_mode=0,
        hidden_size=_H,
        head_dim=_D,
        num_q_heads=_N_Q,
        num_kv_heads=_N_KV,
        index_n_heads=_IDX_H,
        index_head_dim=_IDX_D,
        num_routed_experts=_E,
        shared_inter_size=0,
        moe_inter_size=_D_FF,
    )
    assert w_c1.attn_hc_down_weight is None
    assert w_c1.ffn_hc_inject_weight is None
    assert w_c1.idx_qk_weight is None
    assert w_c1.shared_gate_up_weight is None
    assert w_c1.exp_is_int8 is False

    # Missing scale on INT8 q_proj must fail loudly.
    bad_layer = _make_mock_qwen4_layer(2, fused_qkv_mode="separate", proj_int8=True)
    bad_layer.self_attn.q_proj.weight_scale = None
    with pytest.raises(Qwen4WeightContractError, match="requires per-channel weight_scale"):
        extract_qwen4_layer_weights(
            bad_layer,
            tp_world_size=2,
            hc_streams=_HC_C,
            hc_lowrank=_HC_R,
            indexer_mode=1,
            hidden_size=_H,
            head_dim=_D,
            num_q_heads=_N_Q,
            num_kv_heads=_N_KV,
            index_n_heads=_IDX_H,
            index_head_dim=_IDX_D,
            num_routed_experts=_E,
            shared_inter_size=_D_SH,
            moe_inter_size=_D_FF,
        )


def test_pad_partial_metadata_and_indexer_staging() -> None:
    """Verify pad_partial -1 slot clamping on main KV, compressed indexer, and selected_blocks_in."""
    bt = torch.tensor([[1, 2], [3, 4]], dtype=torch.int32)
    sl = torch.tensor([10, 11, 12, 13, 20, 21, 22, 23], dtype=torch.int64)
    sq = torch.tensor([0, 25], dtype=torch.int32)  # 0 must clamp to >= 1
    # 2D MRoPE [3, M] positions with a negative entry to verify clamping.
    pos_3d = torch.tensor(
        [[-5, 1, 2, 3, 21, 22, 23, 24], [0, 1, 2, 3, 21, 22, 23, 24], [0, 1, 2, 3, 21, 22, 23, 24]],
        dtype=torch.int32,
    )
    raw_bt = torch.tensor([2, 5], dtype=torch.int32)
    cmp_sl = torch.tensor([0, -1, -1, 1, 2, -1, -1, 3], dtype=torch.int64)
    sel_in = torch.full((8, _BLK_TOPK), 7, dtype=torch.int32)

    staged = stage_qwen4_pad_partial_metadata(
        block_table=bt,
        slot_mapping=sl,
        seq_lens=sq,
        positions=pos_3d,
        active_reqs=2,
        padded_reqs=4,
        tokens_per_req=4,
        max_blocks_per_req=4,
        idx_raw_block_table=raw_bt,
        idx_compressed_slot_mapping=cmp_sl,
        selected_blocks_in=sel_in,
        block_topk=_BLK_TOPK,
    )
    assert staged["block_table"] is not None
    assert staged["slot_mapping"] is not None
    assert staged["seq_lens"] is not None
    assert staged["positions"] is not None
    assert staged["row_valid"] is not None
    assert staged["idx_raw_block_table"] is not None
    assert staged["idx_compressed_slot_mapping"] is not None
    assert staged["selected_blocks_in"] is not None

    assert staged["seq_lens"].tolist() == [1, 25, 1, 1]
    assert staged["row_valid"][:8].tolist() == [1] * 8
    assert staged["row_valid"][8:].tolist() == [0] * 8
    assert staged["slot_mapping"][:8].tolist() == [10, 11, 12, 13, 20, 21, 22, 23]
    assert staged["slot_mapping"][8:].tolist() == [-1] * 8
    assert staged["positions"][0].item() == 0
    assert staged["idx_raw_block_table"].tolist() == [2, 5, 0, 0]
    assert staged["idx_compressed_slot_mapping"][:8].tolist() == [0, -1, -1, 1, 2, -1, -1, 3]
    assert staged["idx_compressed_slot_mapping"][8:].tolist() == [-1] * 8
    assert (staged["selected_blocks_in"][:8] == 7).all()
    assert (staged["selected_blocks_in"][8:] == -1).all()


def test_sparse_cache_canonicalization_zero_copy() -> None:
    """Ensure singleton head-dim stride canonicalization matches lightning_indexer without copying."""
    backing = torch.zeros((4, 32, 1, _IDX_D), dtype=torch.bfloat16)
    non_canon_cmp = backing.as_strided((4, 32, 1, _IDX_D), (32 * _IDX_D, _IDX_D, 9999, 1))
    assert non_canon_cmp.stride(2) == 9999
    binding = Qwen4SparseCacheBinding(
        k_cache=torch.zeros((4, 128, 1, _D), dtype=torch.bfloat16),
        v_cache=torch.zeros((4, 128, 1, _D), dtype=torch.bfloat16),
        idx_compressed_k_cache=non_canon_cmp,
    )
    canon = binding.canonicalized()
    assert canon.idx_compressed_k_cache is not None
    assert canon.idx_compressed_k_cache.data_ptr() == non_canon_cmp.data_ptr()
    assert canon.idx_compressed_k_cache.stride(2) == _IDX_D


def test_hc_ping_pong_bank_and_status_diagnostics() -> None:
    """Verify 512B-aligned HC multi-stream ping-pong bank and status_out[4] decoding."""
    bank = Qwen4HcStreamPingPongBank(padded_tokens=8, hidden_size=_H, hc_streams=_HC_C)
    assert bank.slots[0].data_ptr() % 512 == 0
    assert bank.slots[1].data_ptr() % 512 == 0
    assert bank.slots[0].shape == (8, _HC_C * _H)
    x0, y0 = bank.io_for_position(0)
    x1, y1 = bank.io_for_position(1)
    assert x0 is bank.slots[0] and y0 is bank.slots[1]
    assert x1 is bank.slots[1] and y1 is bank.slots[0]

    src = torch.ones((4, _HC_C * _H), dtype=torch.bfloat16)
    bank.stage_input(src, active_tokens=4)
    assert (bank.slots[0][:4] == 1.0).all()
    assert (bank.slots[0][4:] == 0.0).all()

    with pytest.raises(Qwen4UnsupportedDecode, match="hidden_states must be"):
        bank.stage_input(torch.ones((4, _H), dtype=torch.bfloat16), active_tokens=4)

    ok_diag = decode_qwen4_status(torch.tensor([0, 8, 2, 1], dtype=torch.int32))
    assert ok_diag.ok and ok_diag.code_name == "OK" and ok_diag.tp_rank == 1
    ok_diag.raise_if_error(layer_idx=0)

    err_diag = decode_qwen4_status([1, 8, 2, 0])
    assert not err_diag.ok and err_diag.code_name == "COMM_ERROR"
    with pytest.raises(RuntimeError, match="layer=3.*COMM_ERROR"):
        err_diag.raise_if_error(layer_idx=3)


def test_g98_opapi_probe_and_g97_async_guard() -> None:
    """Verify G98 multi-OPP dlopen shadowing protection and G97 async-scheduling warnings."""
    fla_path = "/opt/opp/fla_npu/op_api/lib/libcust_opapi.so"
    qwen_path = "/opt/opp/qwen4_lk/op_api/lib/libcust_opapi.so"

    def fake_dlopen(path: str) -> Any:
        if path == fla_path:
            # Shadowing OPP missing Qwen4 symbols must be skipped.
            return {"aclnnOtherOp": object()}
        if path == qwen_path:
            return {QWEN4_PRIMARY_SYMBOL_PAIR[0]: object(), QWEN4_PRIMARY_SYMBOL_PAIR[1]: object()}
        raise OSError(f"not found: {path}")

    res = probe_qwen4_opapi_library(
        env={"ASCEND_CUSTOM_OPP_PATH": "/opt/opp/fla_npu:/opt/opp/qwen4_lk"},
        dlopen_fn=fake_dlopen,
    )
    assert res.found
    assert res.library_path == qwen_path
    assert res.symbol_pair == QWEN4_PRIMARY_SYMBOL_PAIR
    assert res.searched_paths == (fla_path, qwen_path)

    # Fallback symbol pair resolution via explicit path.
    res_fb = probe_qwen4_opapi_library(
        explicit_path="/custom/libcust_opapi.so",
        env={},
        dlopen_fn=lambda p: {QWEN4_FALLBACK_SYMBOL_PAIR[0]: 1, QWEN4_FALLBACK_SYMBOL_PAIR[1]: 1},
    )
    assert res_fb.found and res_fb.symbol_pair == QWEN4_FALLBACK_SYMBOL_PAIR

    # Missing symbols everywhere returns found=False cleanly.
    res_miss = probe_qwen4_opapi_library(env={}, dlopen_fn=lambda p: (_ for _ in ()).throw(OSError("missing")))
    assert not res_miss.found and res_miss.library_path is None

    # G97 warnings only trigger under async_scheduling=True.
    assert check_async_scheduling_guard(async_scheduling=False, require_sync_status=True, env={}) == []
    warns = check_async_scheduling_guard(async_scheduling=True, require_sync_status=True, env={})
    assert len(warns) == 2
    assert (
        check_async_scheduling_guard(
            async_scheduling=True,
            require_sync_status=False,
            env={"VLLM_ASCEND_FAST_TOPP_128": "0"},
        )
        == []
    )


def test_full_aclgraph_key30_key31_zero_unroll_and_g97_g99_guards() -> None:
    """Exercise bootstrap, FULL ACLGraph Key-30 & Key-31 replay, PLE, G97, and G99 v0.36.0 wrapper."""
    # Include a non-QSA GDN layer to verify collect_qwen4_qsa_moe_layers filters cleanly.
    qsa_layers = [
        _make_mock_qwen4_layer(0, has_ple=True),
        _make_mock_qwen4_layer(1, has_ple=False),
        _make_mock_qwen4_layer(2, has_ple=False),
    ]
    hybrid_model = SimpleNamespace(
        model=SimpleNamespace(
            start_layer=0,
            end_layer=4,
            layers=[SimpleNamespace(linear_attn=object(), mlp=object()), *qsa_layers],
        )
    )
    assert len(collect_qwen4_qsa_moe_layers(hybrid_model)) == 3

    ext = _MockQwen4Ext(repeatable=True, write_status_code=0)
    topo = Qwen4TopologyConfig(
        tp_world_size=2,
        ep_world_size=2,
        hc_streams=_HC_C,
        hc_lowrank=_HC_R,
        indexer_mode=1,
        max_rows=64,
        hidden_size=_H,
        head_dim=_D,
        rotary_dim=_R,
        num_q_heads=_N_Q,
        num_kv_heads=_N_KV,
        index_n_heads=_IDX_H,
        index_head_dim=_IDX_D,
        block_topk=_BLK_TOPK,
        num_routed_experts=_E,
        top_k=_TOP_K,
        shared_inter_size=_D_SH,
        moe_inter_size=_D_FF,
    )
    validate_qwen4_topology(topo)
    bundle = bootstrap_qwen4_lightning_kernel(
        hybrid_model,
        topology_cfg=topo,
        ext=ext,
        max_blocks_per_req=8,
        async_scheduling=True,
        require_sync_status=False,
        env={"VLLM_ASCEND_FAST_TOPP_128": "0"},
        skip_opapi_probe=True,
    )
    assert bundle.async_warnings == ()
    assert len(bundle.coordinator.adapters) == 3

    # G99: preflight defers eager T>1 warmup and PCP, admits graph T=1 (Key-30) and T=4 (Key-31).
    assert bundle.coordinator.preflight_all_layers("eager", batch_size=2, tokens_per_req=4).reason == (
        "defer_eager_tbatch_warmup"
    )
    assert bundle.coordinator.preflight_all_layers("graph", batch_size=2, tokens_per_req=1, use_pcp=True).reason == (
        "pcp_uses_native_qsa"
    )
    d30 = bundle.coordinator.preflight_all_layers("graph", batch_size=4, tokens_per_req=1)
    assert d30.use_mega_kernel and d30.tiling_key == QWEN4_TILING_KEY_COMPACT_T1
    d31 = bundle.coordinator.preflight_all_layers("graph", batch_size=4, tokens_per_req=4)
    assert d31.use_mega_kernel and d31.tiling_key == QWEN4_TILING_KEY_MTP_TBATCH

    caches = _make_caches(3)
    cos_sin = torch.zeros((64, _R), dtype=torch.float32)

    # G99: wrap_create_forward_fn must work with v0.36.0 single-arg create_forward_fn(desc).
    seen_plans: list[Any] = []

    def v036_create_forward_fn(desc: Any):
        def _fwd():
            seen_plans.append(bundle.graph_controller.active_capture_plan)
            return "ok"

        return _fwd

    wrapped = bundle.graph_controller.wrap_create_forward_fn(
        v036_create_forward_fn,
        cache_bindings=caches,
        cos_sin_cache=cos_sin,
    )
    desc_t1 = SimpleNamespace(cg_mode="FULL", num_tokens=4, tokens_per_req=1)
    desc_t4 = SimpleNamespace(cg_mode="FULL", num_tokens=16, tokens_per_req=4)

    fwd_t1 = wrapped(desc_t1)
    assert fwd_t1() == "ok"
    plan_t1 = seen_plans[-1]
    assert plan_t1 is not None
    assert plan_t1.direct_links == 2  # 3 layers -> 2 zero-copy HC ping-pong links
    assert plan_t1.is_single_launch_plan
    assert 0 in plan_t1.ple_buffers and 1 not in plan_t1.ple_buffers
    assert (plan_t1.meta_buffers.slot_mapping == -1).all()  # capture safety: pad_leak == 0

    # Key-31 (T=4 MTP verify) capture & replay: single launch per layer (3 calls, zero Python unroll).
    fwd_t4 = wrapped(desc_t4)
    assert fwd_t4() == "ok"
    plan_t4 = seen_plans[-1]
    assert plan_t4.padded_reqs == 4 and plan_t4.tokens_per_req == 4 and plan_t4.padded_tokens == 16

    x_in = torch.zeros((8, _HC_C * _H), dtype=torch.bfloat16)
    bundle.graph_controller.stage_replay_step(
        plan_t4,
        x_in,
        block_table=torch.zeros((2, 4), dtype=torch.int32),
        slot_mapping=torch.arange(8, dtype=torch.int64),
        seq_lens=torch.tensor([16, 20], dtype=torch.int32),
        positions=torch.arange(8, dtype=torch.int32),
        active_reqs=2,
        idx_raw_block_table=torch.tensor([0, 1], dtype=torch.int32),
        idx_compressed_slot_mapping=torch.tensor([0, -1, -1, 1, 2, -1, -1, 3], dtype=torch.int64),
        ple_residuals={0: torch.ones((8, _H), dtype=torch.bfloat16)},
    )
    assert (plan_t4.meta_buffers.slot_mapping[8:] == -1).all()
    assert (plan_t4.meta_buffers.idx_compressed_slot_mapping[8:] == -1).all()  # type: ignore[index]
    assert (plan_t4.ple_buffers[0][:8] == 1.0).all()
    assert (plan_t4.ple_buffers[0][8:] == 0.0).all()

    ext.run_log.clear()
    y_out = bundle.graph_controller.replay_plan(plan_t4)
    # 3 layers, each +1.0 -> active rows become 3.0; exactly 3 kernel launches (zero unroll).
    assert len(ext.run_log) == 3
    assert all(n_in == 47 and n_out == 5 for n_in, n_out, _ in ext.run_log)
    assert (y_out[:8] == 3.0).all()
    assert plan_t4.replay_count == 1
    assert all(d.ok for d in plan_t4.check_status_slab())

    # G97: when require_sync_status=False, untouched -1 status_slab does NOT raise during replay.
    ext.write_status_code = None
    bundle.graph_controller.replay_plan(plan_t4)
    assert (plan_t4.status_slab[:, 0] == 0).all()  # previous status untouched without reset

    bundle.graph_controller.stage_replay_step(
        plan_t4,
        x_in,
        block_table=torch.zeros((2, 4), dtype=torch.int32),
        slot_mapping=torch.arange(8, dtype=torch.int64),
        seq_lens=torch.tensor([16, 20], dtype=torch.int32),
        positions=torch.arange(8, dtype=torch.int32),
        active_reqs=2,
        idx_raw_block_table=torch.tensor([0, 1], dtype=torch.int32),
        idx_compressed_slot_mapping=torch.tensor([0, -1, -1, 1, 2, -1, -1, 3], dtype=torch.int64),
    )
    bundle.graph_controller.replay_plan(plan_t4)  # must NOT raise when require_sync_status=False
    plan_t4.require_sync_status = True
    with pytest.raises(RuntimeError, match="NOT_WRITTEN"):
        bundle.graph_controller.replay_plan(plan_t4)

    bundle.graph_controller.close()
    assert len(bundle.graph_controller.plans) == 0


def test_indexer_mode2_mtp_reuse_and_pack_validation() -> None:
    """Verify indexer_mode=2 (MTP skip_topk) requires selected_blocks_in and executes eagerly."""
    layers = [_make_mock_qwen4_layer(0, with_indexer=False)]
    ext = _MockQwen4Ext(repeatable=False, write_status_code=0)
    topo = Qwen4TopologyConfig(
        tp_world_size=2,
        ep_world_size=2,
        hc_streams=_HC_C,
        hc_lowrank=_HC_R,
        indexer_mode=2,
        hidden_size=_H,
        head_dim=_D,
        rotary_dim=_R,
        num_q_heads=_N_Q,
        num_kv_heads=_N_KV,
        index_n_heads=_IDX_H,
        index_head_dim=_IDX_D,
        block_topk=_BLK_TOPK,
        num_routed_experts=_E,
        top_k=_TOP_K,
        shared_inter_size=_D_SH,
        moe_inter_size=_D_FF,
    )
    bundle = bootstrap_qwen4_lightning_kernel(layers, topology_cfg=topo, ext=ext, skip_opapi_probe=True)
    caches = _make_caches(1, with_indexer=False)
    cos_sin = torch.zeros((32, _R), dtype=torch.float32)

    # Missing selected_blocks_in must be rejected under indexer_mode=2.
    with pytest.raises(ValueError, match="requires selected_blocks_in"):
        bundle.coordinator.run_layers_eager(
            torch.zeros((2, _HC_C * _H), dtype=torch.bfloat16),
            cos_sin_cache=cos_sin,
            cache_bindings=caches,
            block_table=torch.zeros((2, 4), dtype=torch.int32),
            slot_mapping=torch.arange(2, dtype=torch.int64),
            seq_lens=torch.tensor([8, 8], dtype=torch.int32),
            positions=torch.tensor([7, 7], dtype=torch.int32),
        )

    y, outs = bundle.coordinator.run_layers_eager(
        torch.zeros((2, _HC_C * _H), dtype=torch.bfloat16),
        cos_sin_cache=cos_sin,
        cache_bindings=caches,
        block_table=torch.zeros((2, 4), dtype=torch.int32),
        slot_mapping=torch.arange(2, dtype=torch.int64),
        seq_lens=torch.tensor([8, 8], dtype=torch.int32),
        positions=torch.tensor([7, 7], dtype=torch.int32),
        selected_blocks_in=torch.zeros((2, _BLK_TOPK), dtype=torch.int32),
    )
    assert y.shape == (2, _HC_C * _H)
    assert len(outs) == 1
    assert len(ext.out_calls) == 1
    assert len(ext.out_calls[0]["inputs"]) == 47
    assert ext.out_calls[0]["inputs"][30] is not None  # selected_blocks_in bound

    # Pack validation rejects unknown keys and partial HC weights.
    with pytest.raises(ValueError, match="unknown LightningQwen4QsaMoe input keys"):
        pack_qwen4_inputs({"bogus_key": torch.zeros(1)})
    with pytest.raises(ValueError, match="must be provided together"):
        pack_qwen4_inputs({"attn_hc_down_weight": torch.zeros(1)}, hc_streams=4, indexer_mode=0)
    with pytest.raises(ValueError, match="output y must be contiguous BF16"):
        pack_qwen4_outputs(
            {
                "y": aligned_empty((2, _H), torch.float32, "cpu"),
                "selected_blocks_out": aligned_empty((2, _BLK_TOPK), torch.int32, "cpu"),
                "route_ids": aligned_empty((2, _TOP_K), torch.int32, "cpu"),
                "route_weights": aligned_empty((2, _TOP_K), torch.float32, "cpu"),
                "status_out": aligned_empty((4,), torch.int32, "cpu"),
            },
            rows=2,
            hidden_size=_H,
            hc_streams=1,
            block_topk=_BLK_TOPK,
            top_k=_TOP_K,
        )


def test_ascend_config_qwen4_lightning_kernel_keys() -> None:
    """Verify minimal opt-in Qwen4LightningKernelConfig keys and path validation."""
    from pydantic import ConfigDict, ValidationError, model_validator
    from pydantic.dataclasses import dataclass as pydantic_dataclass
    from pydantic.dataclasses import rebuild_dataclass

    cfg_path = _REPO_ROOT / "vllm_ascend" / "ascend_config.py"
    source = cfg_path.read_text(encoding="utf-8")
    tree = ast.parse(source)
    cls_node = next(
        (node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "Qwen4LightningKernelConfig"),
        None,
    )
    assert cls_node is not None
    assert "qwen4_lightning_kernel_config: Qwen4LightningKernelConfig" in source

    cls_src = ast.get_source_segment(source, cls_node)
    assert cls_src is not None
    # Normalize PEP 604 union syntax in stringified source so pydantic resolves it on Python 3.9+.
    cls_src = cls_src.replace("str | None", "Optional[str]")
    ns: dict[str, Any] = {
        "os": os,
        "Literal": Literal,
        "Optional": Optional,
        "model_validator": model_validator,
    }
    exec(compile(f"from __future__ import annotations\n{cls_src}", str(cfg_path), "exec"), ns)
    cfg_cls = pydantic_dataclass(config=ConfigDict(extra="forbid"))(ns["Qwen4LightningKernelConfig"])
    rebuild_dataclass(cfg_cls, _types_namespace=ns)

    default_cfg = cfg_cls()
    assert default_cfg.enabled is False
    assert default_cfg.hc_streams == 4
    assert default_cfg.indexer_mode == 1
    assert default_cfg.enable_full_graph is True
    assert default_cfg.enable_mtp_tbatch is True
    assert default_cfg.require_sync_status is False
    assert default_cfg.opapi_path is None
    assert default_cfg.config_path is None

    valid_cfg = cfg_cls(
        enabled=True,
        hc_streams=2,
        indexer_mode=0,
        opapi_path="/opt/qwen4/libcust_opapi.so",
        config_path="/etc/qwen4/lk.json",
    )
    assert valid_cfg.enabled is True and valid_cfg.hc_streams == 2

    with pytest.raises((ValueError, ValidationError), match="absolute path"):
        cfg_cls(opapi_path="relative/libcust_opapi.so")
    with pytest.raises((ValueError, ValidationError), match="absolute path"):
        cfg_cls(config_path="relative/lk.json")
    with pytest.raises((ValueError, ValidationError)):
        cfg_cls(hc_streams=3)
    with pytest.raises((ValueError, ValidationError)):
        cfg_cls(indexer_mode=3)


def test_hc_streams2_dense_fallback_and_legacy_g99_factory() -> None:
    """Verify hc_streams=2, indexer_mode=0 dense fallback, and legacy 2-arg create_forward_fn."""
    layers = [
        _make_mock_qwen4_layer(0, hc_streams=2, with_indexer=False),
        _make_mock_qwen4_layer(1, hc_streams=2, with_indexer=False),
    ]
    ext = _MockQwen4Ext(repeatable=False, write_status_code=0)
    topo = Qwen4TopologyConfig(
        tp_world_size=2,
        ep_world_size=2,
        hc_streams=2,
        hc_lowrank=_HC_R,
        indexer_mode=0,
        hidden_size=_H,
        head_dim=_D,
        rotary_dim=_R,
        num_q_heads=_N_Q,
        num_kv_heads=_N_KV,
        index_n_heads=_IDX_H,
        index_head_dim=_IDX_D,
        block_topk=_BLK_TOPK,
        num_routed_experts=_E,
        top_k=_TOP_K,
        shared_inter_size=_D_SH,
        moe_inter_size=_D_FF,
    )
    bundle = bootstrap_qwen4_lightning_kernel(layers, topology_cfg=topo, ext=ext, skip_opapi_probe=True)
    caches = _make_caches(2, with_indexer=False)
    cos_sin = torch.zeros((32, _R), dtype=torch.float32)

    captured: list[Any] = []

    def legacy_create_forward_fn(desc: Any, warmup: bool = False):
        def _fwd():
            captured.append((warmup, bundle.graph_controller.active_capture_plan))
            return warmup

        return _fwd

    wrapped = bundle.graph_controller.wrap_create_forward_fn(
        legacy_create_forward_fn,
        cache_bindings=caches,
        cos_sin_cache=cos_sin,
    )
    desc = SimpleNamespace(cg_mode="FULL", num_tokens=4, tokens_per_req=1)
    assert wrapped(desc, True)() is True
    assert wrapped(desc, False)() is False
    assert captured[0][1] is captured[1][1]
    plan = captured[0][1]
    assert plan.hc_streams == 2
    assert plan.meta_buffers.idx_raw_block_table is None
    assert plan.meta_buffers.idx_compressed_slot_mapping is None

    bundle.graph_controller.stage_replay_step(
        plan,
        torch.zeros((2, 2 * _H), dtype=torch.bfloat16),
        block_table=torch.zeros((2, 4), dtype=torch.int32),
        slot_mapping=torch.tensor([0, 1], dtype=torch.int64),
        seq_lens=torch.tensor([4, 6], dtype=torch.int32),
        positions=torch.tensor([3, 5], dtype=torch.int32),
        active_reqs=2,
    )
    y = bundle.graph_controller.replay_plan(plan)
    assert y.shape == (4, 2 * _H)
    assert (y[:2] == 2.0).all()
    assert len(ext.out_calls) == 2
    assert ext.out_calls[0]["int_attrs"][0] == 2  # hc_streams
    assert ext.out_calls[0]["int_attrs"][2] == 0  # indexer_mode
