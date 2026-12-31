# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Comprehensive CPU unit tests for WeLM-V4 LightningWelmGqaMoe vLLM-Ascend adapter."""

from __future__ import annotations

import importlib
import importlib.util
import sys
import types
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

_REPO_ROOT = Path(__file__).resolve().parents[3]


def _ensure_welm_package_importable() -> None:
    """Allow direct CPU unit testing of vllm_ascend.models.welm without full vllm installed."""
    vllm_mod = sys.modules.get("vllm")
    has_real_vllm = (
        getattr(vllm_mod, "__file__", None) is not None
        if vllm_mod is not None
        else importlib.util.find_spec("vllm") is not None
    )
    if has_real_vllm:
        return
    for pkg, pkg_dir in (
        ("vllm_ascend", _REPO_ROOT / "vllm_ascend"),
        ("vllm_ascend.models", _REPO_ROOT / "vllm_ascend" / "models"),
    ):
        if pkg not in sys.modules:
            mod = types.ModuleType(pkg)
            mod.__path__ = [str(pkg_dir)]  # type: ignore[attr-defined]
            sys.modules[pkg] = mod
    sys.modules["vllm_ascend"].models = sys.modules["vllm_ascend.models"]  # type: ignore[attr-defined]


_ensure_welm_package_importable()

from vllm_ascend.models.welm import (  # noqa: E402
    WELM_FLOAT_ATTR_NAMES,
    WELM_HEAD_DIM,
    WELM_HIDDEN_SIZE,
    WELM_INPUT_NAMES,
    WELM_INT_ATTR_NAMES,
    WELM_MC2_STRING_ATTR_NAMES,
    WELM_OUTPUT_NAMES,
    WELM_TILING_KEY_COMPACT_T1,
    WELM_TILING_KEY_GENERAL,
    WELM_TILING_KEY_MTP_TBATCH,
    WELM_TOP_K,
    WelmKvMirrorTopology,
    WelmLayerAttrs,
    WelmMirrorHiddenPool,
    WelmTopologyConfig,
    WelmWeightContractError,
    aligned_empty,
    bootstrap_welm_lightning_kernel,
    check_async_scheduling_guard,
    decode_welm_status,
    extract_welm_layer_weights,
    is_fractal_nz,
    make_dummy_mirror_hidden_out,
    pack_welm_inputs,
    pack_welm_outputs,
    probe_welm_opapi_library,
    reuse_or_align_welm_weights,
    stage_pad_partial_metadata,
    validate_welm_topology,
    validate_welm_tp_world_size,
    welm_local_dims,
)


def _make_mock_welm_layer(
    layer_idx: int,
    *,
    tp_world_size: int = 2,
    ep_world_size: int = 1,
    moe_mode: int = 1,
    kv_mirror: int = 0,
    exp_int8: bool = True,
    proj_int8: bool = True,
    fused_kv: bool = False,
    fused_shared: bool = True,
    routed_nz: bool = False,
    hidden_size: int = WELM_HIDDEN_SIZE,
    head_dim: int = WELM_HEAD_DIM,
    num_routed_experts: int = 512,
    shared_inter_size: int = 512,
    moe_inter_size: int = 512,
) -> SimpleNamespace:
    dims = welm_local_dims(
        tp_world_size,
        ep_world_size=ep_world_size,
        moe_mode=moe_mode,
        num_routed_experts=num_routed_experts,
        shared_inter_size=shared_inter_size,
        moe_inter_size=moe_inter_size,
    )
    q_dim = dims.num_local_q_heads * head_dim
    kv_half = dims.num_local_kv_heads * head_dim

    def _linear(out_features: int, in_features: int, is_int8: bool, scale_dtype: torch.dtype = torch.float32):
        if is_int8:
            return SimpleNamespace(
                weight=torch.randint(-4, 5, (out_features, in_features), dtype=torch.int8),
                weight_scale=torch.ones((out_features,), dtype=scale_dtype) * 0.01,
            )
        return SimpleNamespace(weight=torch.randn((out_features, in_features), dtype=torch.bfloat16) * 0.02)

    attn_kwargs: dict[str, Any] = {
        "q_proj": _linear(q_dim, hidden_size, proj_int8),
        "q_gate_proj": SimpleNamespace(
            weight=torch.randn((dims.num_local_q_heads, hidden_size), dtype=torch.bfloat16) * 0.02
        ),
        "o_proj": _linear(hidden_size, q_dim, proj_int8),
        "output_norm": SimpleNamespace(weight=torch.ones((hidden_size,), dtype=torch.bfloat16)),
    }
    if kv_mirror != 1:
        attn_kwargs["k_norm"] = SimpleNamespace(weight=torch.ones((head_dim,), dtype=torch.bfloat16))
        if fused_kv:
            attn_kwargs["kv_proj"] = _linear(2 * kv_half, hidden_size, proj_int8)
        else:
            attn_kwargs["k_proj"] = _linear(kv_half, hidden_size, proj_int8)
            attn_kwargs["v_proj"] = _linear(kv_half, hidden_size, proj_int8)
    else:
        attn_kwargs["k_norm"] = None

    if fused_shared:
        shared = SimpleNamespace(
            gate_up_proj=_linear(2 * dims.shared_inter_local, hidden_size, exp_int8),
            down_proj=_linear(hidden_size, dims.shared_inter_local, exp_int8),
        )
    else:
        shared = SimpleNamespace(
            gate_proj=_linear(dims.shared_inter_local, hidden_size, exp_int8),
            up_proj=_linear(dims.shared_inter_local, hidden_size, exp_int8),
            down_proj=_linear(hidden_size, dims.shared_inter_local, exp_int8),
        )

    if exp_int8:
        w13 = torch.randint(-4, 5, (dims.num_local_experts, 2 * dims.moe_inter_local, hidden_size), dtype=torch.int8)
        w2 = torch.randint(-4, 5, (dims.num_local_experts, hidden_size, dims.moe_inter_local), dtype=torch.int8)
        w13_scale = torch.ones((dims.num_local_experts, 2 * dims.moe_inter_local), dtype=torch.float32) * 0.01
        w2_scale = torch.ones((dims.num_local_experts, hidden_size), dtype=torch.float32) * 0.01
    else:
        w13 = torch.randn((dims.num_local_experts, 2 * dims.moe_inter_local, hidden_size), dtype=torch.bfloat16) * 0.02
        w2 = torch.randn((dims.num_local_experts, hidden_size, dims.moe_inter_local), dtype=torch.bfloat16) * 0.02
        w13_scale = None
        w2_scale = None

    if routed_nz:
        w13._welm_npu_format_override = 29  # type: ignore[attr-defined]
        w2._welm_npu_format_override = 29  # type: ignore[attr-defined]

    routed_mod = SimpleNamespace(
        w13_weight=w13,
        w13_weight_scale=w13_scale,
        w2_weight=w2,
        w2_weight_scale=w2_scale,
    )
    mlp = SimpleNamespace(
        gate=SimpleNamespace(
            weight=torch.randn((num_routed_experts, hidden_size), dtype=torch.bfloat16) * 0.02,
            e_score_correction_bias=torch.zeros((num_routed_experts,), dtype=torch.float32),
        ),
        shared_expert=shared,
        experts=SimpleNamespace(routed_experts=routed_mod),
    )
    return SimpleNamespace(
        layer_idx=layer_idx,
        input_layernorm=SimpleNamespace(weight=torch.ones((hidden_size,), dtype=torch.bfloat16)),
        post_attention_layernorm=SimpleNamespace(weight=torch.ones((hidden_size,), dtype=torch.bfloat16)),
        self_attn=SimpleNamespace(**attn_kwargs),
        mlp=mlp,
    )


class _MockPreparedExecutor:
    def __init__(self, ext: _MockWelmExt, inputs, outputs, int_attrs, float_attrs, groups, workspace):
        self._ext = ext
        self._inputs = inputs
        self._outputs = outputs
        self._int_attrs = int_attrs
        self._float_attrs = float_attrs
        self._groups = groups
        self._workspace = workspace if workspace is not None else aligned_empty((1024,), torch.uint8, inputs[0].device)
        self.run_count = 0
        self.closed = False

    def run(self) -> None:
        assert not self.closed
        self.run_count += 1
        self._ext.lightning_welm_gqa_moe_out(
            self._inputs,
            self._outputs,
            self._int_attrs,
            self._float_attrs,
            *self._groups,
            "",
        )

    def close(self) -> None:
        self.closed = True

    def workspace(self) -> torch.Tensor:
        return self._workspace


class _MockWelmExt:
    """CPU mock matching welm_ext.cpp ABI (31 inputs, 5 outputs, 15 int, 5 float, 4 str)."""

    def __init__(self, *, repeatable: bool = True, inject_status_code: int = 0) -> None:
        self.repeatable = repeatable
        self.inject_status_code = inject_status_code
        self.calls: list[dict[str, Any]] = []
        self.prepared: list[_MockPreparedExecutor] = []

    def supports_repeatable_executor(self) -> bool:
        return self.repeatable

    def lightning_welm_gqa_moe_out(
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
        assert len(inputs) == 31
        assert len(outputs) == 5
        assert len(int_attrs) == 15
        assert len(float_attrs) == 5

        x = inputs[0]
        assert x is not None
        row_valid = inputs[29]
        mirror_in = inputs[30]
        y_out, mirror_out, route_ids, route_weights, status_out = outputs
        kv_mirror = int_attrs[0]
        tp_rank = int_attrs[12]

        # Deterministic synthetic layer transformation preserving mirror propagation & zero-leak pad masking.
        delta = torch.ones_like(x)
        if kv_mirror == 2:
            assert mirror_in is not None
            # Add scaled shallow exported hidden so tests can verify end-to-end mirror propagation.
            next_y = (x.float() + delta.float() + 0.5 * mirror_in.float()).to(torch.bfloat16)
        else:
            next_y = (x.float() + delta.float()).to(torch.bfloat16)

        if row_valid is not None:
            mask = (row_valid != 0).unsqueeze(-1)
            next_y = torch.where(mask, next_y, torch.zeros_like(next_y))
            active_rows = int((row_valid != 0).sum().item())
        else:
            active_rows = int(x.shape[0])

        y_out.copy_(next_y)
        if mirror_out.numel() >= x.numel():
            exported = (x.float() * 2.0).to(torch.bfloat16)
            if row_valid is not None:
                exported = torch.where((row_valid != 0).unsqueeze(-1), exported, torch.zeros_like(exported))
            mirror_out.copy_(exported)

        route_ids.zero_()
        route_weights.fill_(0.1)
        if row_valid is not None:
            route_weights.mul_((row_valid != 0).float().unsqueeze(-1))

        status_out[0] = self.inject_status_code
        status_out[1] = active_rows
        status_out[2] = min(active_rows * int_attrs[6], int_attrs[5])
        status_out[3] = tp_rank

        self.calls.append(
            {
                "kv_mirror": kv_mirror,
                "tokens_per_req": int_attrs[9],
                "x_ptr": x.data_ptr(),
                "y_ptr": y_out.data_ptr(),
                "mirror_in_ptr": mirror_in.data_ptr() if mirror_in is not None else None,
                "mirror_out_numel": mirror_out.numel(),
                "mirror_out_ptr": mirror_out.data_ptr(),
                "opapi_path": opapi_path,
                "int_attrs": list(int_attrs),
                "float_attrs": list(float_attrs),
                "groups": (tp_group, ep_group, tp_algorithm, ep_algorithm),
            }
        )
        return outputs

    def prepare_lightning_welm_gqa_moe(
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
        del opapi_path
        exec_obj = _MockPreparedExecutor(
            self, inputs, outputs, int_attrs, float_attrs, (tp_group, ep_group, tp_algorithm, ep_algorithm), workspace
        )
        self.prepared.append(exec_obj)
        return exec_obj


def test_exact_abi_counts_and_ordering() -> None:
    """Verify exact 31 inputs, 5 outputs, 15 int attrs, 5 float attrs, 4 MC2 strings."""
    assert len(WELM_INPUT_NAMES) == 31
    assert len(WELM_OUTPUT_NAMES) == 5
    assert len(WELM_INT_ATTR_NAMES) == 15
    assert len(WELM_FLOAT_ATTR_NAMES) == 5
    assert len(WELM_MC2_STRING_ATTR_NAMES) == 4

    assert WELM_INPUT_NAMES[0] == "x"
    assert WELM_INPUT_NAMES[6] == "q_gate_weight"
    assert WELM_INPUT_NAMES[7] == "k_norm_weight"
    assert WELM_INPUT_NAMES[17] == "output_norm_weight"
    assert WELM_INPUT_NAMES[29] == "row_valid"
    assert WELM_INPUT_NAMES[30] == "mirror_kv_hidden"

    assert WELM_OUTPUT_NAMES == ("y", "kv_mirror_hidden_out", "route_ids", "route_weights", "status_out")
    assert WELM_INT_ATTR_NAMES == (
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
    assert WELM_FLOAT_ATTR_NAMES == (
        "rms_norm_eps",
        "k_norm_eps",
        "softmax_scale",
        "routed_scaling_factor",
        "swiglu_limit",
    )
    assert WELM_MC2_STRING_ATTR_NAMES == ("tp_group", "ep_group", "tp_algorithm", "ep_algorithm")

    attrs = WelmLayerAttrs()
    assert attrs.to_int_attrs() == [0, 12, 1, 256, 128, 512, 10, 0, 1, 1, 1, 2, 0, 2, 0]
    assert attrs.to_float_attrs() == pytest.approx([1e-6, 1e-6, 0.0625, 1.0, 0.0])
    assert len(attrs.to_mc2_strings()) == 4


def test_tp_validation_accepts_1_2_4_8_and_rejects_16_with_actionable_error() -> None:
    """Enforce 24 % tp_world_size == 0 (TP1/2/4/8) and reject TP16 recommending DP2xTP8 / DP8xTP2xEP16."""
    expected = {
        1: (24, 2, 512, 512),
        2: (12, 1, 256, 256),
        4: (6, 1, 128, 128),
        8: (3, 1, 64, 64),
    }
    for tp, (lq, lkv, d_sh, d_ff) in expected.items():
        validate_welm_tp_world_size(tp)
        dims = welm_local_dims(tp, moe_mode=1)
        assert (dims.num_local_q_heads, dims.num_local_kv_heads) == (lq, lkv)
        assert (dims.shared_inter_local, dims.moe_inter_local, dims.num_local_experts) == (d_sh, d_ff, 512)

    # DP8xTP2xEP16 mode (moe_mode=0)
    ep16_dims = welm_local_dims(2, ep_world_size=16, moe_mode=0)
    assert ep16_dims.num_local_q_heads == 12
    assert ep16_dims.num_local_kv_heads == 1
    assert ep16_dims.num_local_experts == 32
    assert ep16_dims.moe_inter_local == 512

    # TP4 KV head replication check: ranks {0,1} -> KV head 0; ranks {2,3} -> KV head 1
    assert welm_local_dims(4, tp_rank=0).kv_head_start == 0
    assert welm_local_dims(4, tp_rank=1).kv_head_start == 0
    assert welm_local_dims(4, tp_rank=2).kv_head_start == 1
    assert welm_local_dims(4, tp_rank=3).kv_head_start == 1

    # Pure TP=16 MUST fail with clear actionable error mentioning DP2xTP8 and DP8xTP2xEP16
    with pytest.raises(ValueError) as exc_info:
        validate_welm_tp_world_size(16)
    msg = str(exc_info.value)
    assert "24" in msg
    assert "DP2xTP8" in msg
    assert "DP8xTP2xEP16" in msg

    for bad_tp in (0, -2, 3, 6, 12, 32):
        with pytest.raises(ValueError):
            validate_welm_tp_world_size(bad_tp)


def test_u_shaped_kv_mirror_topology_48l_and_78l() -> None:
    """Verify exact U-shaped KV-Mirror pairing for 48L (WeLM-80B) and 78L (WeLM-130B)."""
    topo_80b = WelmKvMirrorTopology(num_decoder_layers=48, kv_mirror_mode=2, include_mtp=True)
    assert topo_80b.total_layers == 49
    assert topo_80b.num_mirror_pairs == 16
    assert topo_80b.shallow_source_layers == tuple(range(0, 16))
    assert topo_80b.middle_unmirrored_layers == tuple(range(16, 33))
    assert topo_80b.deep_mirrored_layers == tuple(range(33, 49))
    assert topo_80b.source_layer_for(48) == 0  # MTP L48 <- L0
    assert topo_80b.source_layer_for(47) == 1  # L47 <- L1
    assert topo_80b.source_layer_for(33) == 15  # L33 <- L15
    assert topo_80b.source_layer_for(32) is None
    assert topo_80b.source_layer_for(0) is None
    assert topo_80b.exports_mirror_hidden(0) is True
    assert topo_80b.exports_mirror_hidden(15) is True
    assert topo_80b.exports_mirror_hidden(16) is False
    assert topo_80b.layer_kv_mirror_mode(0) == 0
    assert topo_80b.layer_kv_mirror_mode(32) == 0
    assert topo_80b.layer_kv_mirror_mode(33) == 2
    assert topo_80b.layer_kv_mirror_mode(48) == 2

    topo_130b = WelmKvMirrorTopology(num_decoder_layers=78, kv_mirror_mode=1, include_mtp=True)
    assert topo_130b.total_layers == 79
    assert topo_130b.num_mirror_pairs == 26
    assert topo_130b.shallow_source_layers == tuple(range(0, 26))
    assert topo_130b.middle_unmirrored_layers == tuple(range(26, 53))
    assert topo_130b.deep_mirrored_layers == tuple(range(53, 79))
    assert topo_130b.source_layer_for(78) == 0
    assert topo_130b.source_layer_for(77) == 1
    assert topo_130b.source_layer_for(53) == 25
    assert topo_130b.source_layer_for(52) is None
    assert topo_130b.exports_mirror_hidden(0) is False  # kv_mirror=1 skips hidden export
    assert topo_130b.layer_kv_mirror_mode(53) == 1

    # Mode 0 disables all mirroring
    topo_off = WelmKvMirrorTopology(num_decoder_layers=48, kv_mirror_mode=0, include_mtp=True)
    assert all(topo_off.layer_kv_mirror_mode(i) == 0 for i in range(49))
    assert all(topo_off.source_layer_for(i) is None for i in range(49))


def test_mirror_hidden_pool_modes_0_1_2() -> None:
    """Verify WelmMirrorHiddenPool slot sharing (mode=2) vs zero-staging dummy (mode=0/1)."""
    topo2 = WelmKvMirrorTopology(num_decoder_layers=48, kv_mirror_mode=2, include_mtp=True)
    pool2 = WelmMirrorHiddenPool(topo2, max_rows=32, hidden_size=64, device="cpu")
    assert pool2.num_allocated_slots == 16

    # Shallow L1 export buffer and deep L47 mirror input share the exact same underlying storage!
    exp_l1 = pool2.export_buffer_for(1, rows=8)
    in_l47 = pool2.mirror_input_for(47, rows=8)
    assert in_l47 is not None
    assert exp_l1.shape == (8, 64)
    assert exp_l1.data_ptr() == in_l47.data_ptr()

    # Middle L20 uses [1] dummy and no mirror input
    mid_out = pool2.export_buffer_for(20, rows=8)
    assert mid_out.shape == (1,)
    assert pool2.mirror_input_for(20, rows=8) is None

    # Mode 1 allocates 0 hidden slots, uses [1] dummy everywhere, and maps shared KV source layer
    topo1 = WelmKvMirrorTopology(num_decoder_layers=48, kv_mirror_mode=1, include_mtp=True)
    pool1 = WelmMirrorHiddenPool(topo1, max_rows=32, hidden_size=64, device="cpu")
    assert pool1.num_allocated_slots == 0
    assert pool1.export_buffer_for(0, rows=8).shape == (1,)
    assert pool1.mirror_input_for(47, rows=8) is None
    assert pool1.shared_kv_source_layer(47) == 1
    assert pool1.shared_kv_source_layer(48) == 0
    assert pool1.shared_kv_source_layer(20) is None


def test_pad_partial_and_tbatch_key31_packing() -> None:
    """Verify pad_partial clamping (seq_len>=1, slot=-1, row_valid) and Key-30/31/20 selection."""
    # T=1 pad_partial (active=3, padded=8) including zero seq_len clamped to 1
    bt = torch.tensor([[0, 1], [2, 3], [4, 5]], dtype=torch.int32)
    sl = torch.tensor([10, 20, 30], dtype=torch.int64)
    sq = torch.tensor([0, 5, 12], dtype=torch.int32)
    pos = torch.tensor([0, 4, 11], dtype=torch.int32)
    staged = stage_pad_partial_metadata(
        block_table=bt,
        slot_mapping=sl,
        seq_lens=sq,
        positions=pos,
        active_reqs=3,
        padded_reqs=8,
        tokens_per_req=1,
        max_blocks_per_req=4,
    )
    assert staged["seq_lens"].tolist() == [1, 5, 12, 1, 1, 1, 1, 1]
    assert staged["slot_mapping"].tolist() == [10, 20, 30, -1, -1, -1, -1, -1]
    assert staged["row_valid"].tolist() == [1, 1, 1, 0, 0, 0, 0, 0]
    assert staged["positions"].tolist() == [0, 4, 11, 0, 0, 0, 0, 0]
    assert staged["block_table"].shape == (8, 4)

    # T=4 MTP verify (active_reqs=2, padded_reqs=4 -> M=16 <= 256)
    bt_mtp = torch.tensor([[0, 1], [2, 3]], dtype=torch.int32)
    sl_mtp = torch.arange(8, dtype=torch.int64) + 100
    sq_mtp = torch.tensor([16, 20], dtype=torch.int32)
    pos_mtp = torch.tensor([12, 13, 14, 15, 16, 17, 18, 19], dtype=torch.int32)
    staged_mtp = stage_pad_partial_metadata(
        block_table=bt_mtp,
        slot_mapping=sl_mtp,
        seq_lens=sq_mtp,
        positions=pos_mtp,
        active_reqs=2,
        padded_reqs=4,
        tokens_per_req=4,
    )
    assert staged_mtp["row_valid"].tolist() == [1] * 8 + [0] * 8
    assert staged_mtp["slot_mapping"][:8].tolist() == list(range(100, 108))
    assert staged_mtp["slot_mapping"][8:].tolist() == [-1] * 8
    assert staged_mtp["seq_lens"].tolist() == [16, 20, 1, 1]

    # Tiling key selection parity with lightning_welm_gqa_moe_tiling.cpp
    assert WelmLayerAttrs(tokens_per_req=1).select_tiling_key(64, exp_int8=True) == WELM_TILING_KEY_COMPACT_T1
    assert WelmLayerAttrs(tokens_per_req=1).select_tiling_key(64, exp_int8=False) == WELM_TILING_KEY_GENERAL
    assert WelmLayerAttrs(tokens_per_req=1).select_tiling_key(128, exp_int8=True) == WELM_TILING_KEY_GENERAL
    assert WelmLayerAttrs(tokens_per_req=4).select_tiling_key(256, exp_int8=True) == WELM_TILING_KEY_MTP_TBATCH

    with pytest.raises(ValueError, match="WELM_MAX_TBATCH_ROWS"):
        stage_pad_partial_metadata(
            block_table=bt_mtp,
            slot_mapping=sl_mtp,
            seq_lens=sq_mtp,
            positions=pos_mtp,
            active_reqs=2,
            padded_reqs=65,
            tokens_per_req=4,
        )


def test_pack_inputs_and_outputs_kv_mirror_rules() -> None:
    """Verify pack_welm_inputs and pack_welm_outputs enforce exact kv_mirror & dummy contracts."""
    layer = _make_mock_welm_layer(
        0,
        tp_world_size=2,
        kv_mirror=0,
        hidden_size=64,
        head_dim=32,
        num_routed_experts=16,
        shared_inter_size=64,
        moe_inter_size=64,
    )
    weights = extract_welm_layer_weights(
        layer,
        tp_world_size=2,
        kv_mirror=0,
        hidden_size=64,
        head_dim=32,
        num_routed_experts=16,
        shared_inter_size=64,
        moe_inter_size=64,
    )
    base = {
        **weights.as_input_dict(),
        "x": aligned_empty((4, 64), torch.bfloat16, "cpu"),
        "cos_sin_cache": aligned_empty((32, 16), torch.float32, "cpu"),
        "k_cache": aligned_empty((2, 16, 1, 32), torch.bfloat16, "cpu"),
        "v_cache": aligned_empty((2, 16, 1, 32), torch.bfloat16, "cpu"),
        "block_table": aligned_empty((4, 2), torch.int32, "cpu"),
        "slot_mapping": aligned_empty((4,), torch.int64, "cpu"),
        "seq_lens": aligned_empty((4,), torch.int32, "cpu"),
        "positions": aligned_empty((4,), torch.int32, "cpu"),
    }
    packed = pack_welm_inputs(base, kv_mirror=0)
    assert len(packed) == 31

    # kv_mirror=2 requires mirror_kv_hidden
    with pytest.raises(ValueError, match="mirror_kv_hidden"):
        pack_welm_inputs(base, kv_mirror=2)
    packed_m2 = pack_welm_inputs(
        {**base, "mirror_kv_hidden": aligned_empty((4, 64), torch.bfloat16, "cpu")}, kv_mirror=2
    )
    assert packed_m2[30] is not None

    # kv_mirror=1 permits kv_weight=None, kv_scale=None, k_norm_weight=None
    base_m1 = {**base, "kv_weight": None, "kv_scale": None, "k_norm_weight": None}
    packed_m1 = pack_welm_inputs(base_m1, kv_mirror=1)
    assert packed_m1[4] is None and packed_m1[7] is None
    with pytest.raises(ValueError, match="kv_weight"):
        pack_welm_inputs(base_m1, kv_mirror=0)

    # pack_welm_outputs inserts [1] dummy when export_mirror_hidden=False
    outs = pack_welm_outputs(
        {
            "y": aligned_empty((4, 64), torch.bfloat16, "cpu"),
            "kv_mirror_hidden_out": None,
            "route_ids": aligned_empty((4, WELM_TOP_K), torch.int32, "cpu"),
            "route_weights": aligned_empty((4, WELM_TOP_K), torch.float32, "cpu"),
            "status_out": aligned_empty((4,), torch.int32, "cpu"),
        },
        rows=4,
        hidden_size=64,
        export_mirror_hidden=False,
    )
    assert len(outs) == 5
    assert outs[1].shape == (1,)
    assert make_dummy_mirror_hidden_out("cpu").shape == (1,)


def test_status_out_4word_diagnostics_decoder() -> None:
    """Verify 4-word status_out decoder for OK, COMM_ERROR, NOT_WRITTEN, and custom codes."""
    ok = decode_welm_status(torch.tensor([0, 16, 128, 1], dtype=torch.int32))
    assert ok.ok is True
    assert ok.code_name == "OK"
    assert (ok.active_rows, ok.num_groups, ok.tp_rank) == (16, 128, 1)
    ok.raise_if_error(layer_idx=3)

    comm_err = decode_welm_status([1, 8, 64, 0])
    assert comm_err.ok is False
    assert comm_err.code_name == "COMM_ERROR"
    with pytest.raises(RuntimeError, match=r"layer=7.*COMM_ERROR"):
        comm_err.raise_if_error(layer_idx=7)

    unwritten = decode_welm_status([-1, 0, 0, 0])
    assert unwritten.code_name == "NOT_WRITTEN"
    with pytest.raises(RuntimeError, match="NOT_WRITTEN"):
        unwritten.raise_if_error()


def test_zero_copy_weight_extraction_w8a8_bf16_and_fractal_nz() -> None:
    """Verify zero-copy routed expert borrowing in W8A8 ND, W8A8 FRACTAL_NZ (fmt=29), and BF16."""
    # W8A8 with separate k_proj+v_proj and simulated FRACTAL_NZ fmt=29 routed experts
    layer_nz = _make_mock_welm_layer(
        0,
        tp_world_size=2,
        exp_int8=True,
        proj_int8=True,
        fused_kv=False,
        fused_shared=False,
        routed_nz=True,
        hidden_size=128,
        head_dim=32,
        num_routed_experts=32,
        shared_inter_size=64,
        moe_inter_size=64,
    )
    w_nz = extract_welm_layer_weights(
        layer_nz,
        tp_world_size=2,
        hidden_size=128,
        head_dim=32,
        num_routed_experts=32,
        shared_inter_size=64,
        moe_inter_size=64,
    )
    src_routed = layer_nz.mlp.experts.routed_experts
    # Strict ZERO-COPY guarantee for routed expert banks!
    assert w_nz.routed_gate_up_weight.data_ptr() == src_routed.w13_weight.data_ptr()
    assert w_nz.routed_down_weight.data_ptr() == src_routed.w2_weight.data_ptr()
    assert w_nz.routed_is_nz is True
    assert is_fractal_nz(w_nz.routed_gate_up_weight) is True
    assert w_nz.exp_is_int8 is True
    assert w_nz.proj_is_int8 is True

    # reuse_or_align_welm_weights also NEVER copies routed experts
    aligned = reuse_or_align_welm_weights(w_nz.as_input_dict())
    assert aligned["routed_gate_up_weight"].data_ptr() == src_routed.w13_weight.data_ptr()
    assert aligned["routed_down_weight"].data_ptr() == src_routed.w2_weight.data_ptr()

    # Pure BF16 extraction
    layer_bf16 = _make_mock_welm_layer(
        1,
        tp_world_size=4,
        exp_int8=False,
        proj_int8=False,
        fused_kv=True,
        hidden_size=128,
        head_dim=32,
        num_routed_experts=32,
        shared_inter_size=64,
        moe_inter_size=64,
    )
    w_bf16 = extract_welm_layer_weights(
        layer_bf16,
        tp_world_size=4,
        hidden_size=128,
        head_dim=32,
        num_routed_experts=32,
        shared_inter_size=64,
        moe_inter_size=64,
    )
    assert w_bf16.exp_is_int8 is False
    assert w_bf16.proj_is_int8 is False
    assert w_bf16.q_scale is None and w_bf16.routed_gate_up_scale is None
    assert w_bf16.routed_gate_up_weight.data_ptr() == layer_bf16.mlp.experts.routed_experts.w13_weight.data_ptr()

    # Mismatched NZ/ND routed pair must raise WelmWeightContractError
    layer_bad = _make_mock_welm_layer(
        2,
        tp_world_size=2,
        routed_nz=False,
        hidden_size=128,
        head_dim=32,
        num_routed_experts=32,
        shared_inter_size=64,
        moe_inter_size=64,
    )
    layer_bad.mlp.experts.routed_experts.w13_weight._welm_npu_format_override = 29
    with pytest.raises(WelmWeightContractError, match="FRACTAL_NZ"):
        extract_welm_layer_weights(
            layer_bad,
            tp_world_size=2,
            hidden_size=128,
            head_dim=32,
            num_routed_experts=32,
            shared_inter_size=64,
            moe_inter_size=64,
        )


def test_g97_g98_g99_guards() -> None:
    """Verify G97 async-scheduling guard, G98 multi-OPP dlopen probe, and G99 v0.36.0 compatibility."""
    # G97: warns when VLLM_ASCEND_FAST_TOPP_128 is unset or != "0" under --async-scheduling
    w_unset = check_async_scheduling_guard(async_scheduling=True, require_sync_status=False, env={})
    assert len(w_unset) == 1
    assert "VLLM_ASCEND_FAST_TOPP_128=0" in w_unset[0]

    w_both = check_async_scheduling_guard(
        async_scheduling=True, require_sync_status=True, env={"VLLM_ASCEND_FAST_TOPP_128": "1"}
    )
    assert len(w_both) == 2

    w_clean = check_async_scheduling_guard(
        async_scheduling=True, require_sync_status=False, env={"VLLM_ASCEND_FAST_TOPP_128": "0"}
    )
    assert w_clean == []
    assert check_async_scheduling_guard(async_scheduling=False, require_sync_status=True, env={}) == []

    # G98: multi-OPP ASCEND_CUSTOM_OPP_PATH scan skipping unrelated OPP and finding WeLM OPP
    opp_libs = {
        "/opt/opp_glm/op_api/lib/libcust_opapi.so": {"aclnnOtherOp": True},
        "/opt/opp_welm/op_api/lib/libcust_opapi.so": {
            "aclnnInnerLightningWelmGqaMoeGetWorkspaceSize": True,
            "aclnnLightningWelmGqaMoeRun": True,
        },
    }

    def _fake_dlopen(path: str) -> Any:
        if path not in opp_libs:
            raise OSError(f"not found: {path}")
        return opp_libs[path]

    res = probe_welm_opapi_library(
        env={"ASCEND_CUSTOM_OPP_PATH": "/opt/opp_glm:/opt/opp_welm"},
        dlopen_fn=_fake_dlopen,
    )
    assert res.found is True
    assert res.library_path == "/opt/opp_welm/op_api/lib/libcust_opapi.so"
    assert res.symbol_pair == ("aclnnInnerLightningWelmGqaMoeGetWorkspaceSize", "aclnnLightningWelmGqaMoeRun")
    assert res.searched_paths == (
        "/opt/opp_glm/op_api/lib/libcust_opapi.so",
        "/opt/opp_welm/op_api/lib/libcust_opapi.so",
    )

    res_miss = probe_welm_opapi_library(env={"ASCEND_CUSTOM_OPP_PATH": "/opt/opp_glm"}, dlopen_fn=_fake_dlopen)
    assert res_miss.found is False


@pytest.mark.parametrize("num_layers,kv_mirror_mode", [(48, 2), (48, 1), (78, 2)])
def test_full_aclgraph_48l_78l_ping_pong_and_g99_wrapper(num_layers: int, kv_mirror_mode: int) -> None:
    """Verify 48L/78L FULL ACLGraph direct_prev_bank ping-pong, shared metadata, and G99 v0.36.0 wrapper."""
    topo_cfg = WelmTopologyConfig(
        tp_world_size=2,
        ep_world_size=2,
        moe_mode=1,
        num_decoder_layers=num_layers,
        include_mtp=True,
        kv_mirror_mode=kv_mirror_mode,
        max_rows=16,
        tokens_per_req=1,
        hidden_size=64,
        head_dim=32,
        rotary_dim=16,
        num_routed_experts=16,
        top_k=4,
        shared_inter_size=32,
        moe_inter_size=32,
    )
    topo = WelmKvMirrorTopology(num_decoder_layers=num_layers, kv_mirror_mode=kv_mirror_mode, include_mtp=True)
    # Build lightweight layers (sharing weight tensors across mock layers keeps 78L CPU test < 0.2s)
    tmpl_normal = _make_mock_welm_layer(
        0,
        tp_world_size=2,
        kv_mirror=0,
        hidden_size=64,
        head_dim=32,
        num_routed_experts=16,
        shared_inter_size=32,
        moe_inter_size=32,
    )
    tmpl_mir1 = _make_mock_welm_layer(
        0,
        tp_world_size=2,
        kv_mirror=1,
        hidden_size=64,
        head_dim=32,
        num_routed_experts=16,
        shared_inter_size=32,
        moe_inter_size=32,
    )
    layers = [
        SimpleNamespace(
            layer_idx=i,
            input_layernorm=(tmpl_mir1 if topo.layer_kv_mirror_mode(i) == 1 else tmpl_normal).input_layernorm,
            post_attention_layernorm=(
                tmpl_mir1 if topo.layer_kv_mirror_mode(i) == 1 else tmpl_normal
            ).post_attention_layernorm,
            self_attn=(tmpl_mir1 if topo.layer_kv_mirror_mode(i) == 1 else tmpl_normal).self_attn,
            mlp=(tmpl_mir1 if topo.layer_kv_mirror_mode(i) == 1 else tmpl_normal).mlp,
        )
        for i in range(num_layers)
    ]

    ext = _MockWelmExt(repeatable=True)
    bundle = bootstrap_welm_lightning_kernel(
        layers,
        topology_cfg=topo_cfg,
        ext=ext,
        device="cpu",
        max_blocks_per_req=4,
        async_scheduling=True,
        require_sync_status=False,
        env={"VLLM_ASCEND_FAST_TOPP_128": "0"},
        skip_opapi_probe=True,
    )
    assert bundle.async_warnings == ()

    # G99: eager T>1 warmup deferral vs full_graph T>1 admission
    defer = bundle.coordinator.preflight_all_layers("eager", batch_size=2, tokens_per_req=4)
    assert defer.use_mega_kernel is False
    assert defer.reason == "defer_eager_tbatch_warmup"

    admit_t4 = bundle.coordinator.preflight_all_layers("full_graph", batch_size=2, tokens_per_req=4)
    assert admit_t4.use_mega_kernel is True
    assert admit_t4.tiling_key == WELM_TILING_KEY_MTP_TBATCH

    # Shared KV caches & cos_sin_cache for FULL graph capture
    k_caches = {i: aligned_empty((4, 16, 1, 32), torch.bfloat16, "cpu") for i in range(num_layers)}
    v_caches = {i: aligned_empty((4, 16, 1, 32), torch.bfloat16, "cpu") for i in range(num_layers)}
    cos_sin = aligned_empty((64, 16), torch.float32, "cpu")

    # G99: test v0.36.0 single-arg create_forward_fn(desc) wrapper
    desc_t1 = SimpleNamespace(cg_mode="FULL", num_tokens=4, tokens_per_req=1)
    seen_capture_plans: list[Any] = []

    def _base_create_forward_fn(desc: Any):
        def _fwd():
            seen_capture_plans.append(bundle.graph_controller.active_capture_plan)
            return desc

        return _fwd

    wrapped = bundle.graph_controller.wrap_create_forward_fn(
        _base_create_forward_fn, k_caches=k_caches, v_caches=v_caches, cos_sin_cache=cos_sin
    )
    # 1st call (v0.36.0 single-arg): prepares plan; 2nd call: reuses plan & resets inactive capture rows
    fn_warmup = wrapped(desc_t1)
    fn_warmup()
    fn_capture = wrapped(desc_t1)
    fn_capture()
    assert len(seen_capture_plans) == 2
    assert seen_capture_plans[0] is seen_capture_plans[1]

    plan = bundle.graph_controller.get_plan(desc_t1)
    assert plan is not None
    assert plan.direct_links == num_layers - 1
    assert plan.is_single_launch_plan is True
    assert plan.meta_buffers.row_valid.tolist() == [0, 0, 0, 0]
    assert plan.meta_buffers.slot_mapping.tolist() == [-1, -1, -1, -1]

    # Verify exact 2-slot ping-pong direct_prev_bank chaining across all L layers
    for i in range(num_layers - 1):
        b_cur = plan.layer_bindings[i]
        b_nxt = plan.layer_bindings[i + 1]
        assert b_cur.y_buf.data_ptr() == b_nxt.x_buf.data_ptr()
        assert b_cur.meta_buffers is plan.meta_buffers

    # Verify KV-Mirror bindings on deep layers
    deep_last = num_layers - 1
    paired_src = topo.source_layer_for(deep_last)
    assert paired_src == 1  # L47 <- L1 (80B) and L77 <- L1 (130B) since MTP is L48/L78
    if kv_mirror_mode == 2:
        assert plan.layer_bindings[deep_last].mirror_kv_hidden is not None
        assert (
            plan.layer_bindings[deep_last].mirror_kv_hidden.data_ptr()
            == plan.layer_bindings[paired_src].kv_mirror_hidden_out.data_ptr()
        )
    else:
        assert plan.layer_bindings[deep_last].mirror_kv_hidden is None
        assert plan.layer_bindings[deep_last].k_cache.data_ptr() == k_caches[paired_src].data_ptr()

    # Stage 1-pass replay step (pad_partial: 2 active reqs out of 4 padded) and replay!
    x_in = torch.full((2, 64), 1.0, dtype=torch.bfloat16)
    bt = torch.tensor([[0, 1], [2, 3]], dtype=torch.int32)
    sl = torch.tensor([5, 6], dtype=torch.int64)
    sq = torch.tensor([8, 9], dtype=torch.int32)
    pos = torch.tensor([7, 8], dtype=torch.int32)
    bundle.graph_controller.stage_replay_step(
        plan,
        x_in,
        block_table=bt,
        slot_mapping=sl,
        seq_lens=sq,
        positions=pos,
        active_reqs=2,
    )
    out = bundle.graph_controller.replay_plan(plan)
    assert plan.replay_count == 1
    assert len(ext.calls) == num_layers
    # Active rows received layer updates; padded rows are strictly 0.0 (pad_leak == 0.0)
    assert out[:2].float().abs().min().item() > 0.0
    assert out[2:].float().abs().max().item() == 0.0
    # Verify status slab recorded all layers cleanly when checked explicitly
    diags = plan.check_status_slab()
    assert len(diags) == num_layers
    assert all(d.ok and d.active_rows == 2 for d in diags)

    bundle.graph_controller.close()
    assert all(p.closed for p in ext.prepared)


def test_mock_multilayer_eager_and_tbatch_kv_mirror_propagation() -> None:
    """Verify eager multi-layer forward with kv_mirror=2 shallow->deep propagation and T=4 MTP."""
    num_layers = 6  # L0,L1 shallow -> L5<-L0, L4<-L1 (include_mtp=False)
    topo_cfg = WelmTopologyConfig(
        tp_world_size=2,
        ep_world_size=2,
        moe_mode=1,
        num_decoder_layers=num_layers,
        include_mtp=False,
        kv_mirror_mode=2,
        max_rows=16,
        tokens_per_req=4,
        hidden_size=64,
        head_dim=32,
        rotary_dim=16,
        num_routed_experts=16,
        top_k=4,
        shared_inter_size=32,
        moe_inter_size=32,
    )
    layers = [
        _make_mock_welm_layer(
            i,
            tp_world_size=2,
            kv_mirror=0,
            hidden_size=64,
            head_dim=32,
            num_routed_experts=16,
            shared_inter_size=32,
            moe_inter_size=32,
        )
        for i in range(num_layers)
    ]
    ext = _MockWelmExt(repeatable=False)
    bundle = bootstrap_welm_lightning_kernel(
        layers,
        topology_cfg=topo_cfg,
        ext=ext,
        device="cpu",
        require_sync_status=True,
        skip_opapi_probe=True,
    )

    k_caches = {i: aligned_empty((4, 16, 1, 32), torch.bfloat16, "cpu") for i in range(num_layers)}
    v_caches = {i: aligned_empty((4, 16, 1, 32), torch.bfloat16, "cpu") for i in range(num_layers)}
    cos_sin = aligned_empty((64, 16), torch.float32, "cpu")

    # 2 padded reqs x T=4 = 8 tokens, only 1 active req (4 active tokens, 4 padded tokens)
    x = torch.full((8, 64), 1.0, dtype=torch.bfloat16)
    bt = torch.tensor([[0, 1]], dtype=torch.int32)
    sl = torch.tensor([10, 11, 12, 13], dtype=torch.int64)
    sq = torch.tensor([14], dtype=torch.int32)
    pos = torch.tensor([10, 11, 12, 13], dtype=torch.int32)

    y_final, layer_outs = bundle.coordinator.run_layers_eager(
        x,
        cos_sin_cache=cos_sin,
        k_caches=k_caches,
        v_caches=v_caches,
        block_table=bt,
        slot_mapping=sl,
        seq_lens=sq,
        positions=pos,
        active_reqs=1,
        tokens_per_req=4,
    )
    assert len(layer_outs) == num_layers
    assert all(c["tokens_per_req"] == 4 for c in ext.calls)
    # Trace exact mock arithmetic on active rows:
    # L0 (x=1): export=2, y=2; L1 (x=2): export=4, y=3; L2: y=4; L3: y=5;
    # L4 (kv_mirror=2, reads L1 export=4): y = 5 + 1 + 0.5*4 = 8;
    # L5 (kv_mirror=2, reads L0 export=2): y = 8 + 1 + 0.5*2 = 10.
    assert torch.allclose(y_final[:4].float(), torch.full((4, 64), 10.0))
    assert y_final[4:].float().abs().max().item() == 0.0
    assert ext.calls[4]["mirror_in_ptr"] == ext.calls[1]["mirror_out_ptr"]
    assert ext.calls[5]["mirror_in_ptr"] == ext.calls[0]["mirror_out_ptr"]
    # Middle layers L2/L3 used [1] dummy for kv_mirror_hidden_out
    assert ext.calls[2]["mirror_out_numel"] == 1
    assert ext.calls[3]["mirror_out_numel"] == 1


def test_validate_topology_rejects_tp16_and_invalid_modes() -> None:
    """Verify validate_welm_topology rejects TP=16 and out-of-range settings."""
    with pytest.raises(ValueError, match="DP2xTP8"):
        validate_welm_topology(WelmTopologyConfig(tp_world_size=16, ep_world_size=16))

    with pytest.raises(ValueError, match="kv_mirror_mode"):
        validate_welm_topology(WelmTopologyConfig(kv_mirror_mode=3))

    with pytest.raises(ValueError, match="tokens_per_req"):
        validate_welm_topology(WelmTopologyConfig(tokens_per_req=5))


def test_welm_ascend_config_definition() -> None:
    """Verify WelmLightningKernelConfig schema, defaults, and path validation in ascend_config.py."""
    import ast
    import os
    from typing import Literal

    from pydantic import ConfigDict, ValidationError, model_validator
    from pydantic.dataclasses import dataclass as pydantic_dataclass

    cfg_path = _REPO_ROOT / "vllm_ascend" / "ascend_config.py"
    source = cfg_path.read_text(encoding="utf-8")
    tree = ast.parse(source)
    cls_node = next(
        (node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "WelmLightningKernelConfig"),
        None,
    )
    assert cls_node is not None
    assert "welm_lightning_kernel_config: WelmLightningKernelConfig" in source

    # Execute the exact WelmLightningKernelConfig class definition against pydantic to test its validator live.
    cls_src = ast.get_source_segment(source, cls_node)
    assert cls_src is not None
    ns: dict[str, Any] = {
        "os": os,
        "Literal": Literal,
        "model_validator": model_validator,
    }
    exec(compile(f"from __future__ import annotations\n{cls_src}", str(cfg_path), "exec"), ns)
    cfg_cls = pydantic_dataclass(config=ConfigDict(extra="forbid"))(ns["WelmLightningKernelConfig"])

    default_cfg = cfg_cls()
    assert default_cfg.enabled is False
    assert default_cfg.kv_mirror_mode == 2
    assert default_cfg.enable_full_graph is True
    assert default_cfg.enable_mtp_tbatch is True
    assert default_cfg.require_sync_status is False

    ok_cfg = cfg_cls(
        enabled=True,
        kv_mirror_mode=1,
        opapi_path="/opt/welm/op_api/lib/libcust_opapi.so",
        config_path="/etc/welm/config.json",
    )
    assert ok_cfg.enabled is True
    assert ok_cfg.kv_mirror_mode == 1

    with pytest.raises((ValueError, ValidationError), match="absolute path"):
        cfg_cls(opapi_path="relative/libcust_opapi.so")
    with pytest.raises((ValueError, ValidationError), match="absolute path"):
        cfg_cls(config_path="relative/config.json")
    with pytest.raises((ValueError, ValidationError)):
        cfg_cls(kv_mirror_mode=3)
