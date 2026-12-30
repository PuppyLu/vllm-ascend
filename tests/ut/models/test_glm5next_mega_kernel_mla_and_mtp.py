# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Unit tests for MegakernelMhcMlaMoe ABI, zero-copy weights, direct_link, readiness, and MTP contract."""

from __future__ import annotations

import contextlib
import gc
import hashlib
import importlib
import importlib.util
import json
import sys
import types
import weakref
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
import torch

if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
from _glm5next_mega_kernel_helpers import (  # noqa: E402
    load_megakernel_modules,
    make_pkg_stubs,
)
from _glm5next_mega_kernel_helpers import (
    make_fake_kda_layer as _make_fake_kda_layer,
)

_MODS = load_megakernel_modules()
_ABI = _MODS["mega_kernel_abi"]
_COLLECTIVES = _MODS["mega_kernel_collectives"]
_MANIFEST = _MODS["mega_kernel_manifest"]
_ADAPTER = _MODS["mega_kernel_adapter"]
_SESSION = _MODS["mega_kernel_torch_session"]
_MLA_SESSION = _MODS["mega_kernel_mla_session"]
_WEIGHTS = _MODS["mega_kernel_weights"]
_GRAPH = _MODS["mega_kernel_graph"]
_BOOTSTRAP = _MODS["mega_kernel_bootstrap"]
_pkg_stubs = make_pkg_stubs


MLA_FLOAT_ATTR_NAMES = _ABI.MLA_FLOAT_ATTR_NAMES
MLA_INPUT_NAMES = _ABI.MLA_INPUT_NAMES
MLA_INT_ATTR_NAMES = _ABI.MLA_INT_ATTR_NAMES
MLA_OUTPUT_NAMES = _ABI.MLA_OUTPUT_NAMES
MLA_PROTOCOL = _ABI.MLA_PROTOCOL
expert_bank_digest = _ABI.expert_bank_digest
mla_output_specs = _ABI.mla_output_specs
MegaKernelMlaBackend = _ADAPTER.MegaKernelMlaBackend
MlaDecodeLayerAdapter = _ADAPTER.MlaDecodeLayerAdapter
MegaKernelMlaTorchSession = _MLA_SESSION.MegaKernelMlaTorchSession
MlaSessionConfig = _MLA_SESSION.MlaSessionConfig
SharedStepBufferPool = _SESSION.SharedStepBufferPool
map_mla_static_weights = _WEIGHTS.map_mla_static_weights


class _FakeUnquantizedMethod:
    pass


_FakeUnquantizedMethod.__name__ = "AscendUnquantizedFusedMoEMethod"
_FakeUnquantizedMethod.__module__ = "vllm_ascend.ops.fused_moe.routed_experts"


def _make_fake_mla_layer(*, layer_idx: int, is_mtp: bool, ep_rank: int = 0, ep_world: int = 2, lh: int = 8):
    """Build a minimal fake GLM-5.3-Flash MLA/MTP layer delegating to _make_readiness_mla_layer."""
    tp_size = 64 // lh
    layer = _make_readiness_mla_layer(
        layer_idx=layer_idx,
        ep_rank=ep_rank,
        ep_world=ep_world,
        tp_rank=0,
        tp_size=tp_size,
    )
    layer.num_hidden_layers = 45
    layer.is_mtp_layer = is_mtp
    layer.mhc = not is_mtp
    if is_mtp:
        for attr in ("hc_attn_fn", "hc_attn_scale", "hc_attn_base", "hc_ffn_fn", "hc_ffn_scale", "hc_ffn_base"):
            delattr(layer, attr)
    idx = layer.self_attn.indexer
    idx.k_cache.kv_cache = torch.zeros((4, 128, 128), dtype=torch.bfloat16)
    idx.tail_cache.kv_cache = torch.zeros((4, 4, 256), dtype=torch.float32)
    delattr(idx.k_norm, "eps")
    mla_inner = layer.self_attn.mla_attn.mla_attn
    mla_inner.kv_cache = torch.zeros((4, 128, 512), dtype=torch.bfloat16)
    layer.self_attn.kv_b_proj = types.SimpleNamespace(
        weight=torch.zeros((lh * 512, 512), dtype=torch.bfloat16), bias=None
    )
    delattr(layer.mlp.gate, "bias")
    layer.mlp.gate.bias = None
    layer.forward = lambda positions, hidden_states, residual=None, post=None, comb=None: (
        hidden_states,
        residual,
        post,
        comb,
    )
    return layer


def test_mla_abi_contract_counts():
    assert MLA_PROTOCOL == "megakernel-mhc-mla-moe-v1"
    assert len(MLA_INPUT_NAMES) == 51
    assert len(MLA_OUTPUT_NAMES) == 7
    assert len(MLA_INT_ATTR_NAMES) == 16
    assert MLA_INT_ATTR_NAMES[-2:] == ("ep_world_size", "tp_world_size")
    assert len(MLA_FLOAT_ATTR_NAMES) == 7
    assert MLA_FLOAT_ATTR_NAMES[-1] == "idx_k_norm_eps"
    specs_mhc = mla_output_specs(32, enable_mhc=True)
    specs_mtp = mla_output_specs(32, enable_mhc=False)
    assert specs_mhc[1] == ((32, 4, 4096), torch.bfloat16)
    assert specs_mtp[1] == ((32, 4096), torch.bfloat16)


def test_mla_tp_world_size_attr_and_reduce_attn_tp_contract():
    import pytest

    dev = torch.device("cpu")
    pool = SharedStepBufferPool(dev, max_cached_geometries=4, control_device=dev)
    for ep_w, tp_w, exp_reduce, exp_tp_attr in (
        (2, 0, 1, 0),  # legacy tp_world=0 -> tp=ep=2
        (2, 1, 0, 1),  # DP2+TP1+EP2 -> reduce_attn_tp forced 0 even if reduce_attn_tp=True
        (8, 4, 1, 4),  # DP2+TP4+EP8
        (16, 8, 1, 8),  # DP2+TP8+EP16
        (16, 4, 1, 4),  # DP4+TP4+EP16
    ):
        cfg = MlaSessionConfig(
            tp_group_name="tp",
            ep_group_name="ep",
            tp_algorithm="a",
            ep_algorithm="b",
            ep_rank=0,
            ep_world=ep_w,
            compute_device=dev,
            tp_world=tp_w,
            reduce_attn_tp=True,
        )
        sess = MegaKernelMlaTorchSession(
            cfg, layer_idx=7, layer_ordinal=0, static_weights={}, buffer_pool=pool, op=None, prepare_fn=None
        )
        iattrs = sess._int_attrs()
        assert len(iattrs) == 16
        assert iattrs[2] == exp_reduce
        assert iattrs[-2] == ep_w
        assert iattrs[-1] == exp_tp_attr

    for bad_tp in (-1, 3, 16):
        bad_cfg = MlaSessionConfig(
            tp_group_name="tp",
            ep_group_name="ep",
            tp_algorithm="a",
            ep_algorithm="b",
            ep_rank=0,
            ep_world=8,
            compute_device=dev,
            tp_world=bad_tp,
        )
        with pytest.raises(ValueError):
            MegaKernelMlaTorchSession(
                bad_cfg, layer_idx=7, layer_ordinal=0, static_weights={}, buffer_pool=pool, op=None, prepare_fn=None
            )


def test_map_mla_static_weights_zero_copy_backbone_and_mtp():
    backbone = _make_fake_mla_layer(layer_idx=7, is_mtp=False)
    w_mhc = map_mla_static_weights(backbone, ep_rank=0, ep_world=2, expert_postprocessed=True)
    # Zero extra expert bank copy: routed weights must share exact data_ptr!
    assert w_mhc["routed_gate_up_weight"].data_ptr() == backbone.mlp.experts.routed_experts.w13_weight.data_ptr()
    assert w_mhc["routed_down_weight"].data_ptr() == backbone.mlp.experts.routed_experts.w2_weight.data_ptr()
    assert w_mhc["attn_hc_fn"] is not None and w_mhc["ffn_hc_fn"] is not None
    assert len(expert_bank_digest(w_mhc)) == 64

    mtp_block = _make_fake_mla_layer(layer_idx=45, is_mtp=True)
    w_mtp = map_mla_static_weights(mtp_block, ep_rank=0, ep_world=2, expert_postprocessed=True)
    assert w_mtp["routed_gate_up_weight"].data_ptr() == mtp_block.mlp.experts.routed_experts.w13_weight.data_ptr()
    assert w_mtp["routed_down_weight"].data_ptr() == mtp_block.mlp.experts.routed_experts.w2_weight.data_ptr()
    assert w_mtp["attn_hc_fn"] is None and w_mtp["ffn_hc_fn"] is None


def test_mla_session_shared_pool_padding_safety_and_mtp_unsummed_return():
    dev = torch.device("cpu")
    pool = SharedStepBufferPool(dev, max_cached_geometries=4, control_device=dev)
    calls = []

    class _FakeHandle:
        def __init__(self, inputs, outputs):
            self.inputs = inputs
            self.outputs = outputs
            self._ws = torch.empty((4096,), dtype=torch.uint8, device=dev)
            self.closed = False

        def workspace(self):
            return self._ws

        def run(self):
            calls.append(len(self.inputs))
            # Echo x -> y and residual -> ffn_residual
            self.outputs[0].copy_(self.inputs[0])
            self.outputs[1].copy_(self.inputs[1])
            self.outputs[6].zero_()

        def close(self):
            self.closed = True

    def fake_prepare(inputs, outputs, iattrs, fattrs, tp_n, ep_n, tp_a, ep_a, ep_rank, shared_ws=None):
        assert len(inputs) == 51
        assert len(outputs) == 7
        assert len(iattrs) == 16
        assert len(fattrs) == 7
        return _FakeHandle(inputs, outputs)

    # 1. Backbone MLA layer sharing bucket & ping-pong bank
    cfg_mhc = MlaSessionConfig(
        tp_group_name="tp",
        ep_group_name="ep",
        tp_algorithm="a",
        ep_algorithm="b",
        ep_rank=0,
        ep_world=2,
        compute_device=dev,
        mla_mode=1,
        enable_mhc=True,
    )
    sess_mhc = MegaKernelMlaTorchSession(
        cfg_mhc, layer_idx=7, layer_ordinal=1, static_weights={}, buffer_pool=pool, op=None, prepare_fn=fake_prepare
    )
    binding = sess_mhc.ensure_geometry(8, stream=None, max_kv_blocks=16, max_idx_blocks=8)
    sess_mhc.stage_step_metadata(
        binding,
        active_rows=5,
        slot_mapping=torch.arange(8, dtype=torch.int64),
        seq_lens=torch.full((8,), 128, dtype=torch.int32),
        positions=torch.full((8,), 127, dtype=torch.int32),
        idx_slot_mapping=torch.arange(8, dtype=torch.int64),
        idx_tail_slot_mapping=torch.arange(8, dtype=torch.int64),
    )
    # Padding rows [5..8) must have row_valid=0, slot=-1, seq_len=0!
    assert binding.row_valid_buf.tolist() == [1, 1, 1, 1, 1, 0, 0, 0]
    assert binding.slot_mapping_buf[5:].tolist() == [-1, -1, -1]
    assert binding.idx_slot_mapping_buf[5:].tolist() == [-1, -1, -1]
    assert binding.idx_tail_slot_mapping_buf[5:].tolist() == [-1, -1, -1]
    assert binding.seq_lens_buf[5:].tolist() == [0, 0, 0]

    # 2. MTP mtp_block returning unsummed (y, ffn_residual, None, None) AND handling residual=None!
    cfg_mtp = MlaSessionConfig(
        tp_group_name="tp",
        ep_group_name="ep",
        tp_algorithm="a",
        ep_algorithm="b",
        ep_rank=0,
        ep_world=2,
        compute_device=dev,
        mla_mode=1,
        enable_mhc=False,
    )
    sess_mtp = MegaKernelMlaTorchSession(
        cfg_mtp, layer_idx=45, layer_ordinal=0, static_weights={}, buffer_pool=pool, op=None, prepare_fn=fake_prepare
    )
    mtp_layer = _make_fake_mla_layer(layer_idx=45, is_mtp=True)
    backend = MegaKernelMlaBackend(sess_mtp, {})
    backend.validate_static_once(mtp_layer)
    adapter = MlaDecodeLayerAdapter(
        backend,
        decode_evidence=lambda _: True,
        metadata_provider=lambda _l, pos: {"active_rows": int(pos.shape[0])},
    )
    adapter.install(mtp_layer, use_custom_op=False)
    x = torch.randn((4, 4096), dtype=torch.bfloat16)
    res = torch.randn((4, 4096), dtype=torch.bfloat16)
    pos = torch.arange(4, dtype=torch.int32)
    out_y, out_res, out_p, out_c = mtp_layer.forward(pos, x, residual=res)
    assert torch.equal(out_y, x) and torch.equal(out_res, res)
    assert out_p is None and out_c is None
    # Real Glm5NextMultiTokenPredictorLayer calls mtp_block(positions, hidden_states, residual=None)!
    out_y2, out_res2, out_p2, out_c2 = mtp_layer.forward(pos, x, residual=None)
    assert torch.equal(out_y2, x) and torch.equal(out_res2, x)
    assert out_p2 is None and out_c2 is None
    assert len(calls) == 2

    # 3. Verify MLA compact status slab isolation, block_table overflow guard, and 2-col padded tail_cache view
    import pytest

    padded_tail_storage = torch.zeros((4, 128, 256), dtype=torch.float32)
    padded_tail = padded_tail_storage[:, :4, :]  # real vLLM stride(0) == 128*256 > 4*256!
    assert not padded_tail.is_contiguous()
    binding_padded = sess_mhc.ensure_geometry(
        4, stream=None, idx_tail_cache=padded_tail, max_kv_blocks=16, max_idx_blocks=8, tail_bt_cols=2
    )
    assert binding_padded.status_slab_slice.numel() == 8
    assert binding_padded.tail_page_rows == 128
    assert binding_padded.tail_ring_cap == 4
    sess_mhc.stage_step_metadata(
        binding_padded,
        active_rows=4,
        idx_tail_block_table=torch.tensor([[0], [1], [2], [3]], dtype=torch.int32),
        tail_ring_cap=4,
    )
    assert binding_padded.idx_tail_block_table_buf[:, 0].tolist() == [0, 1, 2, 3]
    assert binding_padded.idx_tail_block_table_buf[:, 1].tolist() == [4, 4, 4, 4]
    with pytest.raises(ValueError, match="exceeds pinned graph buffer"):
        sess_mhc.stage_step_metadata(binding_padded, active_rows=4, block_table=torch.zeros((4, 32), dtype=torch.int32))

    # 4. Admission guard must reject FP8/INT8 idx_k_cache, 4D tail_cache, and bad routed_scaling_factor
    UnsupportedDecode = _ADAPTER.UnsupportedDecode
    extract_mla_step_metadata = _ADAPTER.extract_mla_step_metadata

    bad_layer = _make_fake_mla_layer(layer_idx=8, is_mtp=False)
    bad_layer.self_attn.indexer.k_cache.kv_cache = torch.zeros((4, 128, 128), dtype=torch.int8)
    with pytest.raises(UnsupportedDecode, match="BF16 idx_k_cache"):
        MegaKernelMlaBackend(sess_mhc, {}).validate_static_once(bad_layer)

    bad_tail = _make_fake_mla_layer(layer_idx=9, is_mtp=False)
    bad_tail.self_attn.indexer.tail_cache.kv_cache = torch.zeros((4, 2, 4, 128), dtype=torch.float32)
    with pytest.raises(UnsupportedDecode, match="3D FP32"):
        MegaKernelMlaBackend(sess_mhc, {}).validate_static_once(bad_tail)

    good_layer = _make_fake_mla_layer(layer_idx=10, is_mtp=False)
    good_layer.self_attn.mla_attn.mla_attn.prefix = "model.layers.10.self_attn"
    good_layer.self_attn.indexer.k_cache.prefix = "model.layers.10.self_attn.indexer.k_cache"
    good_layer.self_attn.indexer.tail_cache.prefix = "model.layers.10.self_attn.indexer.tail_cache"
    attn_md = {
        "model.layers.10.self_attn": types.SimpleNamespace(
            num_prefills=0,
            block_table=torch.zeros((4, 8), dtype=torch.int32),
            seq_lens=torch.full((4,), 64, dtype=torch.int32),
            slot_mapping=torch.arange(4, dtype=torch.int64),
        ),
        "model.layers.10.self_attn.indexer.k_cache": types.SimpleNamespace(
            block_table=torch.zeros((4, 4), dtype=torch.int32),
            slot_mapping=torch.arange(4, dtype=torch.int64),
        ),
        "model.layers.10.self_attn.indexer.tail_cache": types.SimpleNamespace(
            block_table=torch.zeros((4, 1), dtype=torch.int32),
            slot_mapping=torch.arange(4, dtype=torch.int64),
            block_size=4,
        ),
    }
    extracted = extract_mla_step_metadata(good_layer, attn_md, pos, actual_rows=4, max_rows=8)
    assert extracted["active_rows"] == 4 and extracted["tail_ring_cap"] == 4

    sess_mhc.close()
    sess_mtp.close()


def test_mla_session_capture_routes_and_adapter_benchmark_hook():
    from unittest.mock import patch

    dev = torch.device("cpu")
    pool = SharedStepBufferPool(dev, max_cached_geometries=4, control_device=dev)

    class _FakeRouteHandle:
        def __init__(self, inputs, outputs):
            self.inputs = inputs
            self.outputs = outputs
            self._ws = torch.empty((4096,), dtype=torch.uint8, device=dev)

        def workspace(self):
            return self._ws

        def run(self):
            self.outputs[0].copy_(self.inputs[0])
            self.outputs[1].copy_(self.inputs[1])
            self.outputs[2].fill_(0.25)
            self.outputs[3].fill_(0.5)
            self.outputs[4].copy_(torch.arange(8, dtype=torch.int32).repeat(self.outputs[4].shape[0], 1))
            self.outputs[5].fill_(0.125)
            self.outputs[6].zero_()

        def close(self):
            pass

    def fake_prepare(inputs, outputs, iattrs, fattrs, tp_n, ep_n, tp_a, ep_a, ep_rank, shared_ws=None):
        return _FakeRouteHandle(inputs, outputs)

    cfg = MlaSessionConfig(
        tp_group_name="tp",
        ep_group_name="ep",
        tp_algorithm="a",
        ep_algorithm="b",
        ep_rank=0,
        ep_world=2,
        compute_device=dev,
        mla_mode=1,
        enable_mhc=True,
    )
    sess = MegaKernelMlaTorchSession(
        cfg, layer_idx=7, layer_ordinal=1, static_weights={}, buffer_pool=pool, op=None, prepare_fn=fake_prepare
    )
    layer = _make_fake_mla_layer(layer_idx=7, is_mtp=False)
    backend = MegaKernelMlaBackend(sess, {})
    backend.validate_static_once(layer)

    advance_calls = []

    adapter = MlaDecodeLayerAdapter(
        backend,
        decode_evidence=lambda _: True,
        metadata_provider=lambda _l, pos: {"active_rows": int(pos.shape[0])},
    )
    adapter.install(layer, use_custom_op=False)
    assert layer._megakernel_session is sess

    adapter_mod = _ADAPTER

    with patch.object(
        adapter_mod,
        "_advance_moe_layer_index",
        side_effect=lambda layer_obj, *a, **kw: advance_calls.append(layer_obj.layer_idx),
    ):
        x2 = torch.randn((2, 4096), dtype=torch.bfloat16)
        r2 = torch.randn((2, 4, 4096), dtype=torch.bfloat16)
        p2 = torch.ones((2, 4, 1), dtype=torch.float32)
        c2 = torch.ones((2, 4, 4), dtype=torch.float32)
        layer.forward(torch.arange(2, dtype=torch.int32), x2, r2, p2, c2)
        assert sess.last_route_ids is None
        assert advance_calls == [7]

        x4 = torch.randn((4, 4096), dtype=torch.bfloat16)
        r4 = torch.randn((4, 4, 4096), dtype=torch.bfloat16)
        p4 = torch.ones((4, 4, 1), dtype=torch.float32)
        c4 = torch.ones((4, 4, 4), dtype=torch.float32)
        sess.capture_routes = True
        try:
            layer.forward(torch.arange(4, dtype=torch.int32), x4, r4, p4, c4)
        finally:
            sess.capture_routes = False
        assert sess.last_route_ids is not None and sess.last_route_ids.shape == (4, 8)
        assert sess.last_route_weights is not None and sess.last_route_weights.shape == (4, 8)
        assert torch.equal(sess.last_route_ids[0], torch.arange(8, dtype=torch.int32))
        assert advance_calls == [7, 7]

    sess.close()
    assert sess.last_route_ids is None and sess.last_route_weights is None


def test_real_vllm_postload_mla_layout_and_contiguity_guards():
    import pytest

    UnsupportedDecode = _ADAPTER.UnsupportedDecode
    WeightContractError = _WEIGHTS.WeightContractError
    extract_mla_step_metadata = _ADAPTER.extract_mla_step_metadata

    # 1. Real post-load layout: W_UK_T/W_UV live on mla_inner.impl and kv_b_proj is disposed,
    #    and caches are unbound [torch.tensor([])] during load_model() bootstrap!
    layer = _make_fake_mla_layer(layer_idx=7, is_mtp=False)
    impl = types.SimpleNamespace(
        W_UK_T=torch.randn((8, 256, 512), dtype=torch.bfloat16),
        W_UV=torch.randn((8, 512, 256), dtype=torch.bfloat16),
    )
    layer.self_attn.mla_attn.mla_attn = types.SimpleNamespace(
        impl=impl,
        layer_name="model.layers.7.self_attn.mla_attn",
        kv_cache=[torch.tensor([])],
    )
    layer.self_attn.kv_b_proj = None
    layer.self_attn.indexer.k_cache.kv_cache = [torch.tensor([])]
    layer.self_attn.indexer.tail_cache.kv_cache = [torch.tensor([])]

    w = map_mla_static_weights(layer, ep_rank=0, ep_world=2, expert_postprocessed=True)
    assert torch.equal(w["w_uk"], impl.W_UK_T)
    assert torch.equal(w["w_uv"], impl.W_UV)

    # Unbound [torch.tensor([])] placeholders must pass startup validate_static_once
    dev = torch.device("cpu")
    pool = SharedStepBufferPool(dev, max_cached_geometries=4, control_device=dev)
    cfg = MlaSessionConfig("tp", "ep", "a", "b", 0, 2, dev, mla_mode=1, enable_mhc=True)
    sess = MegaKernelMlaTorchSession(
        cfg, layer_idx=7, layer_ordinal=1, static_weights=w, buffer_pool=pool, op=None, prepare_fn=None
    )
    MegaKernelMlaBackend(sess, w).validate_static_once(layer)

    # Bad ascend_expert_map must be rejected by map_mla_static_weights
    bad_map_layer = _make_fake_mla_layer(layer_idx=7, is_mtp=False, ep_world=2)
    bad_map_layer.mlp.experts.routed_experts.ascend_expert_map = None
    with pytest.raises(WeightContractError, match="global-to-local expert map"):
        map_mla_static_weights(bad_map_layer, ep_rank=0, ep_world=2, expert_postprocessed=True)

    # 2. Metadata resolution via mla_inner.layer_name + strict contiguity/spec/PCP/skip_topk guards
    layer.self_attn.mla_attn.mla_attn.kv_cache = [torch.zeros((4, 128, 512), dtype=torch.bfloat16)]
    layer.self_attn.indexer.k_cache.kv_cache = [torch.zeros((4, 128, 128), dtype=torch.bfloat16)]
    layer.self_attn.indexer.tail_cache.kv_cache = [torch.zeros((4, 4, 256), dtype=torch.float32)]
    layer.self_attn.indexer.k_cache.prefix = "model.layers.7.self_attn.indexer.k_cache"
    layer.self_attn.indexer.tail_cache.prefix = "model.layers.7.self_attn.indexer.tail_cache"
    pos = torch.arange(4, dtype=torch.int32)

    def _make_md(**overrides):
        mla_m = types.SimpleNamespace(
            num_prefills=0,
            num_spec_decodes=0,
            max_query_len=1,
            num_decodes=4,
            num_decode_tokens=4,
            num_actual_tokens=4,
            block_table=torch.zeros((4, 8), dtype=torch.int32),
            seq_lens=torch.full((4,), 64, dtype=torch.int32),
            slot_mapping=torch.arange(4, dtype=torch.int64),
        )
        for k, v in overrides.items():
            setattr(mla_m, k, v)
        return {
            "model.layers.7.self_attn.mla_attn": mla_m,
            "model.layers.7.self_attn.indexer.k_cache": types.SimpleNamespace(
                block_table=torch.zeros((4, 4), dtype=torch.int32),
                slot_mapping=torch.arange(4, dtype=torch.int64),
            ),
            "model.layers.7.self_attn.indexer.tail_cache": types.SimpleNamespace(
                block_table=torch.zeros((4, 1), dtype=torch.int32),
                slot_mapping=torch.arange(4, dtype=torch.int64),
                block_size=4,
            ),
        }

    meta_ok = extract_mla_step_metadata(layer, _make_md(), pos, actual_rows=4, max_rows=8)
    assert meta_ok["active_rows"] == 4 and meta_ok["max_idx_blocks"] == 1024

    # Hybrid-padded non-contiguous kv_cache (as_strided with page_size_padded) must be rejected!
    padded_kv_raw = torch.zeros((4, 160, 512), dtype=torch.bfloat16)
    layer.self_attn.mla_attn.mla_attn.kv_cache = [padded_kv_raw[:, :128, :]]
    with pytest.raises(UnsupportedDecode, match="contiguous kv_cache"):
        extract_mla_step_metadata(layer, _make_md(), pos, actual_rows=4, max_rows=8)
    layer.self_attn.mla_attn.mla_attn.kv_cache = [torch.zeros((4, 128, 512), dtype=torch.bfloat16)]

    # PCP sharded layout, spec decode T>1, and skip_topk must all be rejected!
    for bad_kw, match in (
        ({"uses_pcp_sharded_layout": True}, "PCP/DCP"),
        ({"num_spec_decodes": 2}, "speculative"),
        ({"max_query_len": 4}, "single-token"),
        ({"num_decode_tokens": 8}, "disagrees"),
        ({"skip_topk": True}, "skip_topk"),
    ):
        with pytest.raises(UnsupportedDecode, match=match):
            extract_mla_step_metadata(layer, _make_md(**bad_kw), pos, actual_rows=4, max_rows=8)

    sess.close()


def test_mla_full_graph_direct_link_custom_op_eviction_and_status_guard():
    import pytest

    MegaKernelCollectiveError = _MODS["mega_kernel_collectives"].MegaKernelCollectiveError
    _OutputBank = _SESSION._OutputBank

    dev = torch.device("cpu")
    pool = SharedStepBufferPool(dev, max_cached_geometries=2, control_device=dev)
    fail_next = [False]
    prepare_calls = []

    class _EchoHandle:
        def __init__(self, inputs, outputs):
            self.inputs = inputs
            self.outputs = outputs
            self._ws = torch.empty((4096,), dtype=torch.uint8, device=dev)
            self.closed = False

        def workspace(self):
            return self._ws

        def run(self):
            # Echo inputs[0..3] -> outputs[0..3]
            self.outputs[0].copy_(self.inputs[0])
            self.outputs[1].copy_(self.inputs[1])
            if self.inputs[3] is not None:
                self.outputs[2].copy_(self.inputs[3])
            if self.inputs[2] is not None:
                self.outputs[3].copy_(self.inputs[2])
            self.outputs[4].zero_()
            self.outputs[5].zero_()
            self.outputs[6].fill_(1 if fail_next[0] else 0)

        def close(self):
            self.closed = True

    def fake_prepare(inputs, outputs, iattrs, fattrs, tp_n, ep_n, tp_a, ep_a, ep_rank, shared_ws=None):
        bt_idx = MLA_INPUT_NAMES.index("block_table")
        ibt_idx = MLA_INPUT_NAMES.index("idx_block_table")
        prepare_calls.append((inputs[bt_idx].shape[1], inputs[ibt_idx].shape[1]))
        return _EchoHandle(inputs, outputs)

    cfg = MlaSessionConfig("tp", "ep", "a", "b", 0, 2, dev, mla_mode=1, enable_mhc=True, kda_heads_for_bank=8)
    sess = MegaKernelMlaTorchSession(
        cfg, layer_idx=7, layer_ordinal=1, static_weights={}, buffer_pool=pool, op=None, prepare_fn=fake_prepare
    )

    # 1. KDA -> MLA direct_link must ignore garbage custom-op stub inputs and ALWAYS read direct_prev_bank!
    pool.get_or_create_bucket(4, 0)
    prev_bank = _OutputBank(8, 4, dev)
    prev_bank.non_status[37].fill_(3.0)
    prev_bank.non_status[15].fill_(5.0)
    prev_bank.non_status[17][:, :4].fill_(0.25)
    prev_bank.non_status[18][:, :16].fill_(0.5)
    binding = sess.ensure_geometry(4, stream=None, direct_prev_bank=prev_bank, max_kv_blocks=16, max_idx_blocks=16)

    layer = _make_fake_mla_layer(layer_idx=7, is_mtp=False)
    backend = MegaKernelMlaBackend(sess, {})

    # Simulate FULL graph capture with use_custom_op=True:
    # (a) Next layer 8 is in direct_prev_layers AND aux_hidden_state_layers (so 7 NOT in direct_next_layers):
    #     custom_op_forward must return real tensors AND still mirror post/comb into binding.bank[17]/[18]!
    plan_aux = types.SimpleNamespace(
        layer_bindings={7: binding},
        direct_prev_layers=frozenset({7, 8}),
        direct_next_layers=frozenset(),
        mla_status_slab_view=binding.status_slab_slice,
    )
    active_plan = [plan_aux]
    fake_gc = types.SimpleNamespace(active_capture_plan=lambda: active_plan[0])
    adapter = MlaDecodeLayerAdapter(
        backend,
        decode_evidence=lambda _: True,
        metadata_provider=lambda _l, pos: {"active_rows": int(pos.shape[0]), "max_kv_blocks": 16, "max_idx_blocks": 16},
    )
    adapter.install(layer, use_custom_op=True, graph_controller=fake_gc)

    garbage_x = torch.full((4, 4096), -99.0, dtype=torch.bfloat16)
    garbage_r = torch.full((4, 4, 4096), -88.0, dtype=torch.bfloat16)
    garbage_p = torch.full((4, 4, 1), -77.0, dtype=torch.float32)
    garbage_c = torch.full((4, 4, 4), -66.0, dtype=torch.float32)
    out_h, out_r, out_p, out_c = layer.forward(
        torch.arange(4, dtype=torch.int32), garbage_x, garbage_r, garbage_p, garbage_c
    )
    # Must read from prev_bank (3.0 / 5.0 / 0.25 / 0.5), NEVER garbage!
    assert torch.all(out_h == 3.0)
    assert torch.all(out_r == 5.0)
    assert torch.all(out_p == 0.25)
    assert torch.all(out_c == 0.5)
    # And binding.bank[17]/[18] must be mirrored for layer 8!
    assert torch.all(binding.bank.non_status[17][:, :4] == 0.25)
    assert torch.all(binding.bank.non_status[18][:, :16] == 0.5)

    # (b) Next layer 8 is normal direct_next (7 in direct_next_layers): custom_op_forward must STILL return
    #     4 tensors (not None!) while skipping redundant copy_() inside the custom op!
    active_plan[0] = types.SimpleNamespace(
        layer_bindings={7: binding},
        direct_prev_layers=frozenset({7, 8}),
        direct_next_layers=frozenset({7}),
        mla_status_slab_view=binding.status_slab_slice,
    )
    out_h2, out_r2, out_p2, out_c2 = layer.forward(
        torch.arange(4, dtype=torch.int32), garbage_x, garbage_r, garbage_p, garbage_c
    )
    assert all(isinstance(t, torch.Tensor) for t in (out_h2, out_r2, out_p2, out_c2))
    assert torch.all(binding.outputs[0] == 3.0)

    # One row is contiguous in both ABIs. All four inputs and outputs alias their bank.
    single = pool.get_or_create_bucket(1, 0).get_bank(8, 0)
    one = sess.ensure_geometry(1, stream=None, direct_prev_bank=single, max_kv_blocks=16, max_idx_blocks=16)
    for idx, src, dst in zip(
        (37, 15, 17, 18), (one.x_buf, one.residual_buf, one.post_h_post_buf, one.post_h_res_buf), one.outputs
    ):
        assert src.data_ptr() == single.non_status[idx].data_ptr()
        assert dst.data_ptr() == one.bank.non_status[idx].data_ptr()
        assert src.is_contiguous() and dst.is_contiguous()
    single.non_status[17][:, :4].fill_(0.75)
    single.non_status[18][:, :16].fill_(0.125)
    sess.run_binding(one, copy_outputs_to_bank_padded=True)
    assert torch.all(one.bank.non_status[17][:, :4] == 0.75)
    assert torch.all(one.bank.non_status[18][:, :16] == 0.125)
    assert not one.bank.non_status[17][:, 4:].any() and not one.bank.non_status[18][:, 16:].any()

    # 2. Growing max_kv_blocks creates a distinct cached binding; pool eviction closes evicted handles!
    active_plan[0] = None
    b_wide = sess.ensure_geometry(4, stream=None, max_kv_blocks=64, max_idx_blocks=64)
    assert b_wide is not binding and prepare_calls[-1] == (64, 64)
    # Allocate 2 more row geometries -> LRU evicts bucket (4, 0) and closes its prepared handles!
    sess.ensure_geometry(8, stream=None, max_kv_blocks=16, max_idx_blocks=16)
    sess.ensure_geometry(12, stream=None, max_kv_blocks=16, max_idx_blocks=16)
    assert binding.prepared_handle.closed is True

    # 3. Non-zero status_out in eager/custom-op mode raises MegaKernelCollectiveError and marks session failed!
    fail_next[0] = True
    with pytest.raises(MegaKernelCollectiveError, match="MLA status check failed"):
        layer.forward(torch.arange(4, dtype=torch.int32), garbage_x, garbage_r, garbage_p, garbage_c)
    assert sess._failed is True
    with pytest.raises(RuntimeError, match="closed or failed"):
        sess.ensure_geometry(4, stream=None)
    sess.close()


def test_mla_graph_controller_spec_rejection_and_commit_ordering(tmp_path):
    import json
    from unittest.mock import patch

    import pytest

    graph_mod = _MODS["mega_kernel_graph"]
    MegaKernelCollectiveError = _MODS["mega_kernel_collectives"].MegaKernelCollectiveError

    dev = torch.device("cpu")
    pool = SharedStepBufferPool(dev, max_cached_geometries=4, control_device=dev)
    cfg = MlaSessionConfig("tp", "ep", "a", "b", 0, 1, dev, mla_mode=1, enable_mhc=True)
    mla_layer = _make_fake_mla_layer(layer_idx=7, is_mtp=False, ep_world=1)
    sess = MegaKernelMlaTorchSession(
        cfg, layer_idx=7, layer_ordinal=0, static_weights={}, buffer_pool=pool, op=None, prepare_fn=None
    )
    backend = MegaKernelMlaBackend(sess, {})
    abi = types.SimpleNamespace(max_rows_per_source=64, max_total_rows=64)
    runner = types.SimpleNamespace(
        vllm_config=types.SimpleNamespace(
            model_config=types.SimpleNamespace(max_model_len=131072),
            cache_config=types.SimpleNamespace(block_size=128, use_replayssm=False),
            speculative_config=None,
        )
    )
    ctrl = graph_mod.MegaKernelGraphController(
        runner=runner,
        gate=types.SimpleNamespace(),
        coordinator=types.SimpleNamespace(),
        pool=pool,
        layer_entries=[(mla_layer, backend)],
        abi=abi,
        world=1,
        control_device="cpu",
        control_group=None,
        manager_cls=type("_Mgr", (), {}),
    )
    # 1. Speculative FULL graph (tokens_per_req > 1) is eligible when MLA layers are present,
    #    and _validate_capture_layers rejects insufficient tail ring capacity (< 4 + (T - 1))!
    spec_desc = types.SimpleNamespace(
        cg_mode=types.SimpleNamespace(name="FULL"),
        num_ubatches=1,
        num_active_loras=0,
        uniform_token_count=2,
        num_reqs=4,
        num_tokens=8,
    )
    ok_spec, pr_spec, tpr_spec, _ = ctrl.is_desc_eligible(spec_desc)
    assert (ok_spec, pr_spec, tpr_spec) == (True, 4, 2)
    with pytest.raises(_ADAPTER.UnsupportedDecode, match="ring capacity"):
        ctrl._validate_capture_layers(4, 2)

    # 2. _commit_replay on direct_live_ssm=False must check MLA status (even when mla_status_slab_view is None)
    #    BEFORE calling pool.finalize_entries (so KDA states are never committed after an MLA failure)!
    b_mla = sess.ensure_geometry(4, stream=None, max_kv_blocks=16, max_idx_blocks=16)
    b_mla.outputs[6].fill_(1)  # simulate MLA failure
    finalize_called = [False]
    plan = types.SimpleNamespace(
        replay_count=0,
        direct_live_ssm=False,
        tokens_per_req=1,
        mla_layers=[(mla_layer, backend)],
        mla_status_slab_view=None,  # force per-layer fallback check!
        status_slab_view=None,
        layer_bindings={7: b_mla},
    )
    decoded = [(mla_layer, types.SimpleNamespace(is_mla=True, actual_rows=4, rows=4))]
    with (
        patch.object(pool, "finalize_entries", side_effect=lambda *a, **kw: finalize_called.__setitem__(0, True)),
        patch.object(graph_mod.dist, "all_reduce", lambda *a, **kw: None),
        pytest.raises(MegaKernelCollectiveError, match="MLA FULL graph status check failed"),
    ):
        ctrl._commit_replay(plan, decoded)
    assert finalize_called[0] is False
    assert sess._failed is True

    # 3. Bootstrap must reject non-1 mla_mode and single_layer_benchmark under FULL graph mode!
    bootstrap_mod = _BOOTSTRAP

    class _DummyRunner:
        def prepare_inputs(self, scheduler_output, batch_req_state, batch_desc, num_active_loras=0):
            return None

        def execute_model(self, scheduler_output, dummy_run=False, is_profile=False):
            return None

    header_path = tmp_path / "aclnn_dummy2.h"
    header_path.write_text("// stub\n", encoding="utf-8")

    def _run_bad_cfg(cfg_override, *, cg_name="NONE", enforce_eager=True):
        cfg_dict = {
            "reviewed_generated_header": True,
            "expert_postprocessed": True,
            "weights_and_groups_static_for_process": True,
            "generated_header_path": str(header_path),
            "accept_loaded_weight_self_consistency": True,
            "enable_mla": True,
        }
        cfg_dict.update(cfg_override)
        cfg_file = tmp_path / f"bad_{cg_name}_{cfg_dict.get('mla_mode', 1)}.json"
        cfg_file.write_text(json.dumps(cfg_dict), encoding="utf-8")
        r = _DummyRunner()
        r.model = types.SimpleNamespace()
        r.vllm_config = types.SimpleNamespace(
            model_config=types.SimpleNamespace(enforce_eager=enforce_eager),
            compilation_config=types.SimpleNamespace(cudagraph_mode=types.SimpleNamespace(name=cg_name)),
        )
        real_device = torch.device
        fake_group = types.SimpleNamespace(world_size=1, device_group="grp")
        fake_ps = types.ModuleType("vllm.distributed.parallel_state")
        fake_ps.get_pp_group = lambda: fake_group  # type: ignore[attr-defined]
        fake_ps.get_tp_group = lambda: fake_group  # type: ignore[attr-defined]
        fake_ps.get_ep_group = lambda: fake_group  # type: ignore[attr-defined]
        fake_vllm = types.ModuleType("vllm")
        fake_dist = types.ModuleType("vllm.distributed")
        fake_dist.parallel_state = fake_ps  # type: ignore[attr-defined]
        fake_vllm.distributed = fake_dist  # type: ignore[attr-defined]
        bootstrap_mod.install_runner_hooks(_DummyRunner)
        try:
            with (
                patch.dict(
                    sys.modules,
                    {"vllm": fake_vllm, "vllm.distributed": fake_dist, "vllm.distributed.parallel_state": fake_ps},
                ),
                patch.object(torch, "npu", types.SimpleNamespace(current_device=lambda: 0), create=True),
                patch.object(
                    bootstrap_mod.torch,
                    "device",
                    lambda *a, **k: real_device("cpu") if a and a[0] == "npu" else real_device(*a, **k),
                ),
                patch.object(bootstrap_mod.dist, "is_initialized", return_value=True),
                patch.object(bootstrap_mod.dist, "get_world_size", return_value=1),
                patch.object(bootstrap_mod.dist, "get_rank", return_value=0),
                patch.object(bootstrap_mod.dist, "get_process_group_ranks", return_value=[0]),
                patch.object(bootstrap_mod.dist, "new_group", side_effect=RuntimeError("REACHED_NEW_GROUP")),
                patch.object(bootstrap_mod, "agree_or_abort", lambda *a, **k: None),
                patch.object(bootstrap_mod, "_layer_list", return_value=[types.SimpleNamespace(layer_idx=4)]),
                patch.object(bootstrap_mod, "_mla_layer_list", return_value=[types.SimpleNamespace(layer_idx=7)]),
            ):
                bootstrap_mod.bootstrap(r, str(cfg_file))
        finally:
            bootstrap_mod.uninstall_runner_hooks()

    for bad_mla_mode in (0, 2, True, "1"):
        with pytest.raises(ValueError, match="mla_mode must be integer 1"):
            _run_bad_cfg({"mla_mode": bad_mla_mode})
    with pytest.raises(ValueError, match="mla_mode must be integer 1"):
        _run_bad_cfg({"enable_mla": False, "enable_mtp": True, "mla_mode": 0})
    # When both enable_mla and enable_mtp are False, mla_mode is ignored (proceeds past mla_mode validation).
    for ignored_mode in (0, "0"):
        with pytest.raises(RuntimeError, match="REACHED_NEW_GROUP"):
            _run_bad_cfg(
                {"enable_mla": False, "enable_mtp": False, "mla_mode": ignored_mode},
                cg_name="FULL",
                enforce_eager=False,
            )
    sess.close()


def test_default_mla_metadata_provider_propagates_specific_unsupported_reason(caplog):
    """default_mla_metadata_provider must propagate the concrete UnsupportedDecode reason (not collapse to None)."""
    import logging
    import sys
    from unittest.mock import patch

    import pytest

    layer = _make_fake_mla_layer(layer_idx=7, is_mtp=False)
    layer.self_attn.prefix = "model.layers.7.self_attn"
    # Simulate hybrid page-padded non-contiguous kv_cache (stride(0) > block_size * 512)
    padded_kv = torch.zeros(4, 20, 512, dtype=torch.bfloat16)
    layer.self_attn.mla_attn = types.SimpleNamespace(
        mla_attn=types.SimpleNamespace(kv_cache=[padded_kv[:, :16, :]], layer_name="model.layers.7.self_attn")
    )
    layer.self_attn.indexer.k_cache = types.SimpleNamespace(
        kv_cache=[torch.zeros(4, 16, 128, dtype=torch.bfloat16)], layer_name="model.layers.7.self_attn.indexer.k_cache"
    )
    layer.self_attn.indexer.tail_cache = types.SimpleNamespace(
        kv_cache=[torch.zeros(4, 4, 256, dtype=torch.float32)], layer_name="model.layers.7.self_attn.indexer.tail_cache"
    )

    rows = 2
    mla_meta = types.SimpleNamespace(
        num_prefills=0,
        num_spec_decodes=0,
        max_query_len=1,
        num_decodes=rows,
        num_decode_tokens=rows,
        num_actual_tokens=rows,
        block_table=torch.zeros(rows, 4, dtype=torch.int32),
        seq_lens=torch.full((rows,), 8, dtype=torch.int32),
        slot_mapping=torch.arange(rows, dtype=torch.int64),
    )
    fc = types.SimpleNamespace(attn_metadata={layer.self_attn.prefix: mla_meta})
    fake_fc_mod = types.ModuleType("vllm.forward_context")
    fake_fc_mod.get_forward_context = lambda: fc

    positions = torch.zeros(rows, dtype=torch.int32)
    with patch.dict(sys.modules, {"vllm.forward_context": fake_fc_mod}):
        with pytest.raises(_ADAPTER.UnsupportedDecode, match="contiguous kv_cache"):
            _ADAPTER.default_mla_metadata_provider(layer, positions)

        coord_reasons: list[Exception | None] = []

        def fake_coord(_layer, err):
            coord_reasons.append(err)
            return False

        backend = types.SimpleNamespace(session=types.SimpleNamespace())
        mla_adapter = MlaDecodeLayerAdapter(
            backend,
            lambda _l: True,
            metadata_provider=_ADAPTER.default_mla_metadata_provider,
            coordinate=fake_coord,
        )
        mla_adapter.install(layer, use_custom_op=False)
        with caplog.at_level(logging.WARNING, logger=_ADAPTER.logger.name):
            layer.forward(
                positions,
                torch.zeros(rows, 4096, dtype=torch.bfloat16),
                torch.zeros(rows, 4, 4096, dtype=torch.bfloat16),
                torch.zeros(rows, 4, 1, dtype=torch.float32),
                torch.zeros(rows, 4, 4, dtype=torch.float32),
            )
    assert len(coord_reasons) == 1
    assert isinstance(coord_reasons[0], _ADAPTER.UnsupportedDecode)
    assert "contiguous kv_cache" in str(coord_reasons[0])
    assert any("contiguous kv_cache" in rec.message for rec in caplog.records)


def test_pool_check_pending_statuses_local():
    """Verify pool.check_pending_statuses_local clears healthy statuses and fails closed on nonzero status."""
    import pytest

    pool = SharedStepBufferPool(torch.device("cpu"))
    ok_status = torch.zeros(8, dtype=torch.int32)
    bad_status = torch.tensor([0, 7, 0, 0, 0, 0, 0, 0], dtype=torch.int32)
    fake_session = types.SimpleNamespace(_failed=False)
    pool.register_session(fake_session)

    def _entry(st):
        return _SESSION._PendingCommit(
            session=fake_session,
            prov_conv=torch.zeros(1),
            prov_rec=torch.zeros(1),
            dst_conv=torch.zeros(1),
            dst_rec=torch.zeros(1),
            conv_slots=torch.zeros(1, dtype=torch.int64),
            rec_slots=torch.zeros(1, dtype=torch.int64),
            conv_writeback=None,
            status_buffers=(st,),
        )

    pool.record_pending(_entry(ok_status))
    pool.check_pending_statuses_local()
    assert pool._pending == []
    assert fake_session._failed is False

    pool.record_pending(_entry(bad_status))
    with pytest.raises(_ADAPTER.MegaKernelCollectiveError, match="status or execution check failed"):
        pool.check_pending_statuses_local()
    assert pool._pending == []
    assert fake_session._failed is True


def test_extract_mla_step_metadata_allows_unconditional_sfa_pcp_slot_mapping():
    import pytest

    layer = _make_fake_mla_layer(layer_idx=7, is_mtp=False)
    layer.self_attn.pcp_size = 1
    layer.self_attn.dcp_size = 1
    layer.self_attn.mla_attn.mla_attn.prefix = "model.layers.7.self_attn.mla_attn"
    layer.self_attn.indexer.k_cache.prefix = "model.layers.7.self_attn.indexer.k_cache"
    layer.self_attn.indexer.tail_cache.prefix = "model.layers.7.self_attn.indexer.tail_cache"

    slot_mapping = torch.tensor([0, 1], dtype=torch.int32)
    block_table = torch.zeros((2, 4), dtype=torch.int32)
    seq_lens = torch.tensor([16, 24], dtype=torch.int32)
    positions = torch.tensor([15, 23], dtype=torch.int32)
    mla_meta = types.SimpleNamespace(
        num_prefills=0,
        num_spec_decodes=0,
        max_query_len=1,
        num_decodes=2,
        pcp_context=None,
        dcp_context=None,
        uses_pcp_sharded_layout=False,
        pcp_has_global_prefill=False,
        pcp_slot_mapping=slot_mapping,
        pcp_hidden_restore_indices=None,
        skip_topk=False,
        index_share_for_mtp_iteration=False,
        block_table=block_table,
        seq_lens=seq_lens,
        slot_mapping=slot_mapping,
    )
    idx_meta = types.SimpleNamespace(
        indexer_row_shard=None,
        write_metadata=None,
        skip_topk=False,
        index_share_for_mtp_iteration=False,
        block_table=block_table,
        slot_mapping=slot_mapping,
    )
    tail_meta = types.SimpleNamespace(
        block_table=block_table,
        slot_mapping=slot_mapping,
        block_size=4,
    )
    attn_metadata = {
        layer.self_attn.mla_attn.mla_attn.prefix: mla_meta,
        layer.self_attn.indexer.k_cache.prefix: idx_meta,
        layer.self_attn.indexer.tail_cache.prefix: tail_meta,
    }

    extracted = _ADAPTER.extract_mla_step_metadata(layer, attn_metadata, positions, actual_rows=2)
    assert extracted["active_rows"] == 2
    assert extracted["slot_mapping"].data_ptr() == slot_mapping.data_ptr()

    mla_meta.uses_pcp_sharded_layout = True
    with pytest.raises(_ADAPTER.UnsupportedDecode, match="PCP/DCP"):
        _ADAPTER.extract_mla_step_metadata(layer, attn_metadata, positions, actual_rows=2)

    mla_meta.uses_pcp_sharded_layout = False
    mla_meta.pcp_has_global_prefill = True
    with pytest.raises(_ADAPTER.UnsupportedDecode, match="PCP/DCP"):
        _ADAPTER.extract_mla_step_metadata(layer, attn_metadata, positions, actual_rows=2)


# ---------------------------------------------------------------------------
# MLA readiness matrix (merged from test_glm5next_mega_kernel_mla_readiness.py)
# ---------------------------------------------------------------------------


def _row_major_strides(shape: tuple[int, ...]) -> tuple[int, ...]:
    strides = [1] * len(shape)
    for i in range(len(shape) - 2, -1, -1):
        strides[i] = strides[i + 1] * shape[i + 1]
    return tuple(strides)


def _load_real_cache_views() -> types.ModuleType:
    """Load real vllm_ascend/models/glm5next/cache_views.py with minimal spec stubs when vllm is absent."""
    fq = "vllm_ascend.models.glm5next.cache_views"
    if fq in sys.modules:
        return sys.modules[fq]
    if importlib.util.find_spec("vllm") is not None:
        return importlib.import_module(fq)

    class _AttentionBackend:
        pass

    class _KVCacheSpec:
        pass

    class _AttentionSpec(_KVCacheSpec):
        pass

    class _AscendMLAAttentionSpec(_AttentionSpec):
        pass

    class _AscendIndexerKPoolTailSpec(_KVCacheSpec):
        pass

    def _get_dtype_size(dt: torch.dtype) -> int:
        return int(torch.empty((), dtype=dt).element_size())

    def _get_ratio(spec: Any) -> int:
        return int(getattr(spec, "compression_ratio", 1))

    stub_mods: dict[str, types.ModuleType] = {}
    for mod_name in (
        "vllm",
        "vllm.utils",
        "vllm.utils.torch_utils",
        "vllm.v1",
        "vllm.v1.attention",
        "vllm.v1.attention.backend",
        "vllm.v1.kv_cache_interface",
        "vllm_ascend.core",
        "vllm_ascend.core.kv_cache_interface",
    ):
        if mod_name not in sys.modules:
            stub_mods[mod_name] = types.ModuleType(mod_name)
    if "vllm.utils.torch_utils" in stub_mods:
        stub_mods["vllm.utils.torch_utils"].get_dtype_size = _get_dtype_size  # type: ignore[attr-defined]
    if "vllm.v1.attention.backend" in stub_mods:
        stub_mods["vllm.v1.attention.backend"].AttentionBackend = _AttentionBackend  # type: ignore[attr-defined]
    if "vllm.v1.kv_cache_interface" in stub_mods:
        stub_mods["vllm.v1.kv_cache_interface"].AttentionSpec = _AttentionSpec  # type: ignore[attr-defined]
        stub_mods["vllm.v1.kv_cache_interface"].KVCacheSpec = _KVCacheSpec  # type: ignore[attr-defined]
    if "vllm_ascend.core.kv_cache_interface" in stub_mods:
        kvi = stub_mods["vllm_ascend.core.kv_cache_interface"]
        kvi.AscendIndexerKPoolTailSpec = _AscendIndexerKPoolTailSpec  # type: ignore[attr-defined]
        kvi.AscendMLAAttentionSpec = _AscendMLAAttentionSpec  # type: ignore[attr-defined]
        kvi.get_kv_cache_compression_ratio = _get_ratio  # type: ignore[attr-defined]

    cv_path = Path(__file__).resolve().parents[3] / "vllm_ascend/models/glm5next/cache_views.py"
    with patch.dict(sys.modules, stub_mods):
        spec = importlib.util.spec_from_file_location(fq, cv_path)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod


def _make_readiness_mla_layer(
    *,
    layer_idx: int = 3,
    ep_rank: int = 0,
    ep_world: int = 16,
    tp_rank: int = 0,
    tp_size: int = 8,
    index_kpool: int = 4,
    rms_norm_eps: float = 1e-6,
    k_norm_eps: float = 1e-6,
    kv_cache_container: object = None,
    idx_k_cache_container: object = None,
    idx_tail_cache_container: object = None,
    q_b_fill: float = 0.0,
) -> types.SimpleNamespace:
    """Build a synthetic GLM5-Next MLA decoder layer for readiness unit tests."""
    model_heads = 64
    local_heads = model_heads // tp_size
    local_shared = 2048 // tp_size
    e_local = 288 // ep_world
    lo, hi = ep_rank * e_local, (ep_rank + 1) * e_local
    q_rank, kv_rank, qk_nope, v_dim = 1536, 512, 256, 256
    idx_h, idx_d = 32, 128

    def _lin(out_dim: int, in_dim: int, fill: float = 0.0):
        return types.SimpleNamespace(weight=torch.full((out_dim, in_dim), fill, dtype=torch.bfloat16), bias=None)

    class _UnquantMethod:
        pass

    _UnquantMethod.__name__ = "AscendUnquantizedFusedMoEMethod"
    _UnquantMethod.__module__ = "vllm_ascend.ops.fused_moe.routed_experts"

    expert_map = torch.tensor([i - lo if lo <= i < hi else -1 for i in range(288)], dtype=torch.int32)
    routed_experts = types.SimpleNamespace(
        ascend_expert_map=expert_map,
        quant_method=_UnquantMethod(),
        w13_weight=torch.zeros((e_local, 4096, 4096), dtype=torch.bfloat16),
        w2_weight=torch.zeros((e_local, 2048, 4096), dtype=torch.bfloat16),
        router=None,
        moe_config=types.SimpleNamespace(swiglu_limit=10.0),
    )
    gate_up = _lin(local_shared * 2, 4096, 0.1)
    gate_up.tp_rank = tp_rank
    gate_up.tp_size = tp_size
    gate_up.output_sizes = [2048, 2048]
    gate_up.output_size = 4096
    down_proj = _lin(4096, local_shared, 0.2)
    down_proj.tp_rank = tp_rank
    down_proj.tp_size = tp_size
    down_proj.input_size = 2048
    down_proj.input_size_per_partition = local_shared
    shared_experts = types.SimpleNamespace(
        gate_up_proj=gate_up,
        down_proj=down_proj,
        intermediate_size=2048,
        swiglu_limit=10.0,
    )
    gate = _lin(288, 4096, 0.05)
    gate.e_score_correction_bias = torch.zeros(288, dtype=torch.float32)

    indexer = types.SimpleNamespace(
        n_head=idx_h,
        head_dim=idx_d,
        index_kpool=index_kpool,
        topk_tokens=2048,
        wq_b=_lin(idx_h * idx_d, q_rank),
        wk_weights_proj=_lin(idx_d + idx_h, 4096),
        k_norm=types.SimpleNamespace(
            weight=torch.ones((idx_d,), dtype=torch.float32),
            bias=torch.zeros((idx_d,), dtype=torch.float32),
            eps=k_norm_eps,
        ),
        index_kpool_compress_gate=torch.zeros((idx_d, 4096), dtype=torch.bfloat16),
        index_kpool_compress_ape=torch.zeros((index_kpool, idx_d), dtype=torch.float32),
        k_cache=types.SimpleNamespace(
            kv_cache=[torch.tensor([])] if idx_k_cache_container is None else idx_k_cache_container,
            prefix=f"model.layers.{layer_idx}.self_attn.k_cache",
        ),
        tail_cache=types.SimpleNamespace(
            kv_cache=[torch.tensor([])] if idx_tail_cache_container is None else idx_tail_cache_container,
            prefix=f"model.layers.{layer_idx}.self_attn.tail_cache",
        ),
    )
    mla_inner = types.SimpleNamespace(
        W_UK_T=torch.zeros((local_heads, qk_nope, kv_rank), dtype=torch.bfloat16),
        W_UV=torch.zeros((local_heads, kv_rank, v_dim), dtype=torch.bfloat16),
        kv_cache=[torch.tensor([])] if kv_cache_container is None else kv_cache_container,
        prefix=f"model.layers.{layer_idx}.self_attn.mla_attn",
    )
    self_attn = types.SimpleNamespace(
        num_heads=model_heads,
        num_local_heads=local_heads,
        tp_rank=tp_rank,
        tp_size=tp_size,
        q_lora_rank=q_rank,
        kv_lora_rank=kv_rank,
        qk_nope_head_dim=qk_nope,
        qk_rope_head_dim=0,
        v_head_dim=v_dim,
        scaling=qk_nope**-0.5,
        pcp_size=1,
        dcp_size=1,
        prefix=f"model.layers.{layer_idx}.self_attn",
        fused_qkv_a_proj=_lin(q_rank + kv_rank, 4096),
        q_a_layernorm=types.SimpleNamespace(weight=torch.ones((q_rank,), dtype=torch.bfloat16)),
        kv_a_layernorm=types.SimpleNamespace(weight=torch.ones((kv_rank,), dtype=torch.bfloat16)),
        q_b_proj=_lin(local_heads * qk_nope, q_rank, fill=q_b_fill),
        o_proj=_lin(4096, local_heads * v_dim),
        indexer=indexer,
        mla_attn=types.SimpleNamespace(mla_attn=mla_inner),
    )
    return types.SimpleNamespace(
        layer_idx=layer_idx,
        num_hidden_layers=4,
        layer_kind="mla",
        _mlp_is_moe=True,
        mhc=True,
        is_mtp_layer=False,
        is_sequence_parallel=False,
        hidden_size=4096,
        mhc_num_residual_streams=4,
        n=4,
        mhc_sinkhorn_iterations=20,
        hc_eps=1e-6,
        rms_norm_eps=rms_norm_eps,
        mhc_post_mult_value=2.0,
        hc_attn_fn=torch.zeros((24, 16384), dtype=torch.float32),
        hc_attn_scale=torch.ones(3, dtype=torch.float32),
        hc_attn_base=torch.zeros(24, dtype=torch.float32),
        hc_ffn_fn=torch.zeros((24, 16384), dtype=torch.float32),
        hc_ffn_scale=torch.ones(3, dtype=torch.float32),
        hc_ffn_base=torch.zeros(24, dtype=torch.float32),
        input_layernorm=types.SimpleNamespace(
            weight=torch.ones(4096, dtype=torch.bfloat16), variance_epsilon=rms_norm_eps
        ),
        post_attention_layernorm=types.SimpleNamespace(
            weight=torch.ones(4096, dtype=torch.bfloat16), variance_epsilon=rms_norm_eps
        ),
        self_attn=self_attn,
        mlp=types.SimpleNamespace(
            enable_eplb=False,
            n_redundant_experts=0,
            n_routed_experts=288,
            ep_size=ep_world,
            ep_rank=ep_rank,
            physical_expert_start=lo,
            physical_expert_end=hi,
            shared_experts=shared_experts,
            experts=types.SimpleNamespace(routed_experts=routed_experts),
            gate=gate,
            routed_scaling_factor=2.5,
        ),
        forward=lambda *a, **k: None,
    )


def _make_mla_attn_metadata(layer: Any, rows: int = 4, tail_bs: int = 4) -> dict[str, Any]:
    return {
        layer.self_attn.mla_attn.mla_attn.prefix: types.SimpleNamespace(
            num_prefills=0,
            num_spec_decodes=0,
            max_query_len=1,
            num_decodes=rows,
            num_decode_tokens=rows,
            num_actual_tokens=rows,
            block_table=torch.zeros((rows, 4), dtype=torch.int32),
            seq_lens=torch.full((rows,), 32, dtype=torch.int32),
            slot_mapping=torch.arange(rows, dtype=torch.int64),
        ),
        layer.self_attn.indexer.k_cache.prefix: types.SimpleNamespace(
            block_table=torch.zeros((rows, 4), dtype=torch.int32),
            slot_mapping=torch.arange(rows, dtype=torch.int64),
        ),
        layer.self_attn.indexer.tail_cache.prefix: types.SimpleNamespace(
            block_table=torch.zeros((rows, 1), dtype=torch.int32),
            slot_mapping=torch.arange(rows, dtype=torch.int64),
            block_size=tail_bs,
        ),
    }


def test_mla_c01_real_cache_views_4d_normalization_and_write_through():
    """MLA-C01 + R12 + R14: Zero-copy 4D->3D via real cache_views.py; reject padded/quantized/RoPE/bad VE/errors."""
    UnsupportedDecode = _ADAPTER.UnsupportedDecode
    cache_views = _load_real_cache_views()

    # Exercise REAL cache_views.py constructors on pooled raw byte buffers with nonzero storage_offset!
    backend_stub = types.SimpleNamespace(get_kv_cache_shape=lambda nb, bs, nh, hd: (nb, bs, nh, hd))
    main_spec = types.SimpleNamespace(
        dtype=torch.bfloat16,
        page_size_bytes=16 * 512 * 2,
        num_states=16,
        num_kv_heads=1,
        head_size=512,
        compression_ratio=1,
    )
    raw_main_pool = torch.zeros((4 * main_spec.page_size_bytes + 256,), dtype=torch.uint8)
    raw_main_slice = raw_main_pool[128 : 128 + 4 * main_spec.page_size_bytes]
    kv_list = cache_views._view_nope_main_mla_cache(main_spec, raw_main_slice, backend_stub, kernel_block_size=16)
    kv_4d, empty_rope = kv_list
    assert tuple(kv_4d.shape) == (4, 16, 1, 512) and tuple(empty_rope.shape) == (4, 16, 1, 0)
    assert kv_4d.storage_offset() == 64

    idx_spec = types.SimpleNamespace(
        dtype=torch.bfloat16,
        page_size_bytes=16 * 128 * 2,
        num_states=16,
        num_kv_heads=1,
        head_size=128,
        scale_dim=0,
        scale_dtype=torch.float16,
        compression_ratio=4,
    )
    raw_idx_pool = torch.zeros((4 * idx_spec.page_size_bytes + 128,), dtype=torch.uint8)
    raw_idx_slice = raw_idx_pool[64 : 64 + 4 * idx_spec.page_size_bytes]
    idx_tuple = cache_views.view_compressed_indexer_cache(
        "model.layers.3.self_attn.k_cache", idx_spec, raw_idx_slice, backend_stub, kernel_block_size=64
    )
    assert len(idx_tuple) == 1
    idx_4d = idx_tuple[0]
    assert tuple(idx_4d.shape) == (4, 16, 1, 128) and idx_4d.storage_offset() == 32

    tail_spec = types.SimpleNamespace(
        dtype=torch.float32,
        ring_capacity=4,
        head_size=128,
        unpadded_page_size_bytes=4 * 256 * 4,
    )
    # Page-padded raw tail pool: 8 logical rows/page > ring_capacity=4, with nonzero offset
    raw_tail_pool = torch.zeros((4 * 8 * 256 * 4 + 512,), dtype=torch.uint8)
    raw_tail_slice = raw_tail_pool[256 : 256 + 4 * 8 * 256 * 4]
    tail_list = cache_views.view_kpool_tail_cache(
        "model.layers.3.self_attn.tail_cache", tail_spec, raw_tail_slice, num_blocks=4
    )
    tail_3d = tail_list[0]
    assert tuple(tail_3d.shape) == (4, 4, 256) and tuple(tail_3d.stride()) == (8 * 256, 256, 1)
    assert tail_3d.storage_offset() == 64

    # Real bind_kv_cache wraps each layer's container in a virtual-engine list.
    layer = _make_readiness_mla_layer(
        kv_cache_container=[kv_list],
        idx_k_cache_container=[idx_tuple],
        idx_tail_cache_container=[tail_list],
    )
    kv_norm, idx_norm, tail_norm = _ADAPTER._extract_mla_kv_caches(layer)
    assert tuple(kv_norm.shape) == (4, 16, 512) and kv_norm.is_contiguous()
    assert kv_norm.data_ptr() == kv_4d.data_ptr() and kv_norm.storage_offset() == 64
    assert tuple(idx_norm.shape) == (4, 16, 128) and idx_norm.is_contiguous()
    assert idx_norm.data_ptr() == idx_4d.data_ptr() and idx_norm.storage_offset() == 32
    assert tail_norm.data_ptr() == tail_3d.data_ptr() and tail_norm.storage_offset() == 64

    # Write-through visibility: mutating normalized 3D views updates original 4D tensors in-place!
    kv_norm[2, 5, 7] = 3.5
    idx_norm[1, 3, 9] = -2.25
    assert float(kv_4d[2, 5, 0, 7]) == 3.5
    assert float(idx_4d[1, 3, 0, 9]) == -2.25

    meta = _ADAPTER.extract_mla_step_metadata(
        layer, _make_mla_attn_metadata(layer, rows=4), torch.arange(4, dtype=torch.int32), actual_rows=4, max_rows=4
    )
    assert meta["kv_cache"].data_ptr() == kv_4d.data_ptr()
    assert meta["idx_k_cache"].data_ptr() == idx_4d.data_ptr()

    # Bootstrap unbound placeholder torch.tensor([]) passes extraction cleanly (MLA-R12)
    layer_unbound = _make_readiness_mla_layer()
    u_kv, u_ik, u_it = _ADAPTER._extract_mla_kv_caches(layer_unbound)
    assert u_kv.numel() == 0 and u_ik.numel() == 0 and u_it.numel() == 0

    # Multi-VE selection, AssertionError->VE0 fallback, unexpected RuntimeError propagation, out-of-range VE (MLA-R12)
    kv_ve1 = torch.zeros((4, 16, 1, 512), dtype=torch.bfloat16)
    rope_ve1 = torch.zeros((4, 16, 1, 0), dtype=torch.bfloat16)
    idx_ve1 = torch.zeros((4, 16, 1, 128), dtype=torch.bfloat16)
    tail_ve1 = torch.zeros((4, 4, 256), dtype=torch.float32)
    layer_ve = _make_readiness_mla_layer(
        kv_cache_container=[kv_list, [kv_ve1, rope_ve1]],
        idx_k_cache_container=[idx_tuple, (idx_ve1,)],
        idx_tail_cache_container=[tail_list, [tail_ve1]],
    )
    fake_fc = types.ModuleType("vllm.forward_context")
    fake_fc.get_forward_context = lambda: types.SimpleNamespace(virtual_engine=1)  # type: ignore[attr-defined]
    with patch.dict(sys.modules, {"vllm.forward_context": fake_fc}):
        kv1, ik1, it1 = _ADAPTER._extract_mla_kv_caches(layer_ve)
        assert kv1.data_ptr() == kv_ve1.data_ptr()
        assert ik1.data_ptr() == idx_ve1.data_ptr()
        assert it1.data_ptr() == tail_ve1.data_ptr()
    fake_fc.get_forward_context = lambda: (_ for _ in ()).throw(AssertionError("no forward ctx"))  # type: ignore[attr-defined]
    with patch.dict(sys.modules, {"vllm.forward_context": fake_fc}):
        kv0, _, _ = _ADAPTER._extract_mla_kv_caches(layer_ve)
        assert kv0.data_ptr() == kv_4d.data_ptr()
    fake_fc.get_forward_context = lambda: (_ for _ in ()).throw(RuntimeError("unexpected fc failure"))  # type: ignore[attr-defined]
    with (
        patch.dict(sys.modules, {"vllm.forward_context": fake_fc}),
        pytest.raises(RuntimeError, match="unexpected fc failure"),
    ):
        _ADAPTER._extract_mla_kv_caches(layer_ve)
    fake_fc.get_forward_context = lambda: types.SimpleNamespace(virtual_engine=2)  # type: ignore[attr-defined]
    with (
        patch.dict(sys.modules, {"vllm.forward_context": fake_fc}),
        pytest.raises(UnsupportedDecode, match="virtual_engine 2 out of range"),
    ):
        _ADAPTER._extract_mla_kv_caches(layer_ve)

    # Dead compatibility wrapper removed (MLA-R12)
    assert not hasattr(_ADAPTER, "_unwrap_bound_cache")

    # Reject quantized 2-tuple (k_cache, scale_cache) produced by REAL view_compressed_indexer_cache (scale_dim=1)!
    quant_idx_spec = types.SimpleNamespace(
        dtype=torch.int8,
        page_size_bytes=16 * 128 + 16 * 2,
        num_states=16,
        num_kv_heads=1,
        head_size=128,
        scale_dim=1,
        scale_dtype=torch.float16,
        compression_ratio=4,
    )
    raw_q_idx = torch.zeros((4 * quant_idx_spec.page_size_bytes,), dtype=torch.uint8)
    quant_tuple = cache_views.view_compressed_indexer_cache(
        "model.layers.3.self_attn.k_cache", quant_idx_spec, raw_q_idx, backend_stub, kernel_block_size=64
    )
    assert len(quant_tuple) == 2
    layer_quant_idx = _make_readiness_mla_layer(
        kv_cache_container=[kv_list],
        idx_k_cache_container=[quant_tuple],
        idx_tail_cache_container=[tail_list],
    )
    with pytest.raises(UnsupportedDecode, match="single unquantized cache tensor"):
        _ADAPTER._extract_mla_kv_caches(layer_quant_idx)

    # Reject non-empty secondary RoPE tensor on kv_cache
    non_empty_rope = torch.zeros((4, 16, 1, 64), dtype=torch.bfloat16)
    layer_rope = _make_readiness_mla_layer(
        kv_cache_container=[[kv_4d, non_empty_rope]],
        idx_k_cache_container=[idx_tuple],
        idx_tail_cache_container=[tail_list],
    )
    with pytest.raises(UnsupportedDecode, match="non-empty secondary/RoPE"):
        _ADAPTER._extract_mla_kv_caches(layer_rope)

    # Reject sparse KV offload 6-tuple
    layer_offload = _make_readiness_mla_layer(
        kv_cache_container=[(kv_4d, empty_rope, kv_4d, empty_rope, kv_4d, empty_rope)],
        idx_k_cache_container=[idx_tuple],
        idx_tail_cache_container=[tail_list],
    )
    with pytest.raises(UnsupportedDecode, match="unsupported kv_cache"):
        _ADAPTER._extract_mla_kv_caches(layer_offload)

    # Reject 4D num_kv_heads != 1
    layer_h2 = _make_readiness_mla_layer(
        kv_cache_container=[[torch.zeros((4, 16, 2, 512), dtype=torch.bfloat16), empty_rope]],
        idx_k_cache_container=[idx_tuple],
        idx_tail_cache_container=[tail_list],
    )
    with pytest.raises(UnsupportedDecode, match=r"\[blocks, block_size, 1, 512\]"):
        _ADAPTER._extract_mla_kv_caches(layer_h2)

    # Reject multi-block AND single-block page-padded 4D kv_cache AND single-token non-standard strides (MLA-R12)!
    padded_raw = torch.zeros((4 * 20 * 512,), dtype=torch.bfloat16)
    for bad_shape, bad_stride in (
        ((4, 16, 1, 512), (20 * 512, 512, 512, 1)),
        ((1, 16, 1, 512), (20 * 512, 512, 512, 1)),
        ((4, 1, 1, 512), (512, 1024, 512, 1)),
        ((4, 1, 1, 512), (512, 512, 1024, 1)),
    ):
        kv_bad_stride = torch.as_strided(padded_raw, size=bad_shape, stride=bad_stride)
        layer_bad_stride = _make_readiness_mla_layer(
            kv_cache_container=[[kv_bad_stride, empty_rope]],
            idx_k_cache_container=[idx_tuple],
            idx_tail_cache_container=[tail_list],
        )
        with pytest.raises(UnsupportedDecode, match="without page padding"):
            _ADAPTER._extract_mla_kv_caches(layer_bad_stride)

    # Reject non-BF16 4D idx_k_cache (e.g. INT8)
    layer_i8 = _make_readiness_mla_layer(
        kv_cache_container=[kv_list],
        idx_k_cache_container=[(torch.zeros((4, 16, 1, 128), dtype=torch.int8),)],
        idx_tail_cache_container=[tail_list],
    )
    with pytest.raises(UnsupportedDecode, match="dense BF16 idx_k_cache"):
        _ADAPTER._extract_mla_kv_caches(layer_i8)


def test_mla_c07_tail_ring_bounds_storage_span_and_knorm_eps_parity():
    """MLA-C07 + Guardrail #2: Enforce tail_ring_cap>=4, storage span before as_strided, index_kpool==4, k_norm.eps."""
    UnsupportedDecode = _ADAPTER.UnsupportedDecode
    WeightContractError = _WEIGHTS.WeightContractError
    kv = torch.zeros((4, 16, 512), dtype=torch.bfloat16)
    ik = torch.zeros((4, 16, 128), dtype=torch.bfloat16)

    # 1. Reject tail_ring_cap in {1, 2, 3} AND mismatched ring_cap != idx_tail_cache.shape[1]
    for bad_cap in (1, 2, 3):
        bad_tail = torch.zeros((4, bad_cap, 256), dtype=torch.float32)
        layer_bad_cap = _make_readiness_mla_layer(
            kv_cache_container=[kv], idx_k_cache_container=[ik], idx_tail_cache_container=[bad_tail]
        )
        with pytest.raises(UnsupportedDecode, match="cap>=4"):
            _ADAPTER._validate_mla_cache_layouts(layer_bad_cap, kv, ik, bad_tail, allow_unbound=False)

    tail_8 = torch.zeros((4, 8, 256), dtype=torch.float32)
    layer_t8 = _make_readiness_mla_layer(
        kv_cache_container=[kv], idx_k_cache_container=[ik], idx_tail_cache_container=[tail_8]
    )
    with pytest.raises(UnsupportedDecode, match="tail_ring_cap=4 disagrees"):
        _ADAPTER.extract_mla_step_metadata(
            layer_t8,
            _make_mla_attn_metadata(layer_t8, rows=4, tail_bs=4),
            torch.arange(4, dtype=torch.int32),
            actual_rows=4,
        )

    # 2. Reject short backing storage span BEFORE as_strided (prevents OOB view!)
    # 4 blocks with stride(0)=8*256 requires 4*8*256=8192 floats, but backing only has 3*8*256+4*256=7168 floats!
    short_backing = torch.zeros((3 * 8 * 256 + 4 * 256,), dtype=torch.float32)
    oob_tail = torch.as_strided(short_backing, size=(4, 4, 256), stride=(8 * 256, 256, 1))
    with pytest.raises(UnsupportedDecode, match="exceeds physical storage"):
        _ADAPTER._validate_mla_cache_layouts(layer_t8, kv, ik, oob_tail, allow_unbound=False)

    pool = _SESSION.SharedStepBufferPool(torch.device("cpu"))
    cfg = _MLA_SESSION.MlaSessionConfig(
        tp_group_name="tp",
        ep_group_name="ep",
        tp_algorithm="ring",
        ep_algorithm="a2a",
        ep_rank=0,
        ep_world=1,
        compute_device=torch.device("cpu"),
        tp_world=1,
    )
    sess = _MLA_SESSION.MegaKernelMlaTorchSession(
        cfg, layer_idx=3, layer_ordinal=0, static_weights={}, buffer_pool=pool, op=lambda *a: None, prepare_fn=None
    )
    stream = types.SimpleNamespace(npu_stream=101)
    with pytest.raises(ValueError, match="exceeds physical storage"):
        sess.ensure_geometry(4, stream, kv_cache=kv, idx_k_cache=ik, idx_tail_cache=oob_tail)
    with pytest.raises(ValueError, match="ring capacity \\(3\\) must be >= 4"):
        sess.ensure_geometry(
            4, stream, kv_cache=kv, idx_k_cache=ik, idx_tail_cache=torch.zeros((4, 3, 256), dtype=torch.float32)
        )

    # Valid page-padded tail cache with sufficient storage succeeds with eff_page_rows=8, eff_ring_cap=4
    good_backing = torch.zeros((4 * 8 * 256 + 64,), dtype=torch.float32)
    good_tail = torch.as_strided(good_backing, size=(4, 4, 256), stride=(8 * 256, 256, 1), storage_offset=32)
    binding = sess.ensure_geometry(4, stream, kv_cache=kv, idx_k_cache=ik, idx_tail_cache=good_tail)
    assert binding.tail_ring_cap == 4 and binding.tail_page_rows == 8

    # 3. _validate_mla_plan_metadata rejects tail_cap < 4 and mismatched tail_cap
    plan = types.SimpleNamespace(
        mla_live_ptrs={3: (int(kv.data_ptr()), int(ik.data_ptr()), int(good_tail.data_ptr()))},
        mla_live_layouts={},
        layer_bindings={3: binding},
    )
    ctrl = _GRAPH.MegaKernelGraphController(
        runner=types.SimpleNamespace(),
        gate=types.SimpleNamespace(),
        coordinator=None,
        pool=pool,
        layer_entries=[],
        abi=types.SimpleNamespace(max_rows_per_source=64, max_total_rows=64),
        world=1,
        control_device=torch.device("cpu"),
        control_group="ctrl",
        manager_cls=type("_MgrC07", (), {"capture": lambda *a: None, "run_fullgraph": lambda *a: None}),
    )
    meta_ok = {
        "kv_cache": kv,
        "idx_k_cache": ik,
        "idx_tail_cache": good_tail,
        "block_table": torch.zeros((4, 4), dtype=torch.int32),
        "idx_block_table": torch.zeros((4, 4), dtype=torch.int32),
        "idx_tail_block_table": torch.zeros((4, 1), dtype=torch.int32),
        "tail_ring_cap": 4,
    }
    ctrl._validate_mla_plan_metadata(plan, layer_t8, meta_ok)
    with pytest.raises(UnsupportedDecode, match="tail_ring_cap=3"):
        ctrl._validate_mla_plan_metadata(plan, layer_t8, {**meta_ok, "tail_ring_cap": 3})
    with pytest.raises(UnsupportedDecode, match="disagrees with live/bound"):
        ctrl._validate_mla_plan_metadata(plan, layer_t8, {**meta_ok, "tail_ring_cap": 8})

    # 4. Guardrail #2: index_kpool != 4 and non-positive/NaN idx.k_norm.eps fail closed everywhere,
    # while valid distinct idx.k_norm.eps (e.g. GLM-5.3-Flash rms_norm_eps=1e-5, k_norm.eps=1e-6) is forwarded!
    layer_bad_kpool = _make_readiness_mla_layer(index_kpool=2, ep_world=16, tp_size=8)
    with pytest.raises(WeightContractError, match="index_kpool == 4"):
        _WEIGHTS.map_mla_static_weights(layer_bad_kpool, ep_rank=0, ep_world=16, expert_postprocessed=True)
    with pytest.raises(ValueError, match="index_kpool == 4"):
        _BOOTSTRAP._build_mla_session_config(
            layer_bad_kpool, tp_name="tp", ep_name="ep", tp_alg="r", ep_alg="a", ep_rank=0, ep_world=16, device="cpu"
        )

    layer_nonpos_eps = _make_readiness_mla_layer(rms_norm_eps=1e-5, k_norm_eps=0.0, ep_world=16, tp_size=8)
    with pytest.raises(WeightContractError, match=r"indexer\.k_norm\.eps"):
        _WEIGHTS.map_mla_static_weights(layer_nonpos_eps, ep_rank=0, ep_world=16, expert_postprocessed=True)
    with pytest.raises(ValueError, match=r"indexer\.k_norm\.eps"):
        _BOOTSTRAP._build_mla_session_config(
            layer_nonpos_eps, tp_name="tp", ep_name="ep", tp_alg="r", ep_alg="a", ep_rank=0, ep_world=16, device="cpu"
        )
    backend = _ADAPTER.MegaKernelMlaBackend(sess, {})
    with pytest.raises(UnsupportedDecode, match=r"indexer\.k_norm\.eps"):
        backend.validate_static(layer_nonpos_eps)

    # Distinct valid eps (GLM-5.3-Flash: rms_norm_eps=1e-5, k_norm.eps=1e-6) passes and propagates cleanly
    layer_distinct = _make_readiness_mla_layer(rms_norm_eps=1e-5, k_norm_eps=1e-6, ep_world=16, tp_size=8)
    mapped_d = _WEIGHTS.map_mla_static_weights(layer_distinct, ep_rank=0, ep_world=16, expert_postprocessed=True)
    assert mapped_d["idx_compress_ape"].shape == (4, 128)
    mcfg_d = _BOOTSTRAP._build_mla_session_config(
        layer_distinct,
        tp_name="tp",
        ep_name="ep",
        tp_alg="r",
        ep_alg="a",
        ep_rank=0,
        ep_world=16,
        device="cpu",
        tp_size=8,
    )
    assert mcfg_d.index_kpool == 4 and mcfg_d.rms_norm_eps == 1e-5 and mcfg_d.idx_k_norm_eps == 1e-6
    # Backend still rejects if layer's k_norm.eps disagrees with session's configured idx_k_norm_eps
    with pytest.raises(UnsupportedDecode, match=r"indexer\.k_norm\.eps"):
        backend.validate_static(_make_readiness_mla_layer(rms_norm_eps=1e-6, k_norm_eps=1e-5, ep_world=16, tp_size=8))

    # Matching eps=1e-6 passes cleanly
    layer_good = _make_readiness_mla_layer(rms_norm_eps=1e-6, k_norm_eps=1e-6, ep_world=16, tp_size=8)
    mapped = _WEIGHTS.map_mla_static_weights(layer_good, ep_rank=0, ep_world=16, expert_postprocessed=True)
    assert mapped["idx_compress_ape"].shape == (4, 128)
    mcfg = _BOOTSTRAP._build_mla_session_config(
        layer_good, tp_name="tp", ep_name="ep", tp_alg="r", ep_alg="a", ep_rank=0, ep_world=16, device="cpu", tp_size=8
    )
    assert mcfg.index_kpool == 4 and mcfg.rms_norm_eps == 1e-6 and mcfg.idx_k_norm_eps == 1e-6

    # 5. Routed MoE-TP (ep_world=1, tp_size=16) + distinct GLM-5.3-Flash eps (1e-5 vs 1e-6) maps & builds ABI cleanly
    layer_rtp = _make_readiness_mla_layer(rms_norm_eps=1e-5, k_norm_eps=1e-6, ep_world=1, tp_size=16)
    moe_scheme_type = type(
        "AscendW8A8DynamicFusedMoEMethod",
        (),
        {"__module__": "vllm_ascend.quantization.methods.w8a8.w8a8_dynamic", "act_quant_type": torch.int8},
    )
    lin_scheme_type = type(
        "AscendW8A8DynamicLinearMethod",
        (),
        {"__module__": "vllm_ascend.quantization.methods.w8a8.w8a8_dynamic", "act_quant_type": torch.int8},
    )
    exp = layer_rtp.mlp.experts.routed_experts
    exp.quant_method = types.SimpleNamespace(quant_method=moe_scheme_type())
    exp.w13_weight = torch.zeros((288, 4096, 256), dtype=torch.int8)
    exp.w13_weight_scale = torch.ones((288, 256), dtype=torch.float32)
    exp.w2_weight = torch.zeros((288, 128, 4096), dtype=torch.int8)
    exp.w2_weight_scale = torch.ones((288, 4096), dtype=torch.float32)
    exp.moe_config = types.SimpleNamespace(
        tp_size=16, tp_rank=0, ep_size=1, ep_rank=0, intermediate_size_per_partition=128
    )
    layer_rtp.mlp.shared_experts.gate_up_proj.quant_method = types.SimpleNamespace(quant_method=lin_scheme_type())
    layer_rtp.mlp.shared_experts.gate_up_proj.weight = torch.zeros((4096, 256), dtype=torch.int8)
    layer_rtp.mlp.shared_experts.gate_up_proj.weight_scale = torch.ones((256,), dtype=torch.float32)
    layer_rtp.mlp.shared_experts.down_proj.quant_method = types.SimpleNamespace(quant_method=lin_scheme_type())
    layer_rtp.mlp.shared_experts.down_proj.weight = torch.zeros((128, 4096), dtype=torch.int8)
    layer_rtp.mlp.shared_experts.down_proj.weight_scale = torch.ones((4096,), dtype=torch.float32)
    mapped_rtp = _WEIGHTS.map_mla_static_weights(
        layer_rtp,
        ep_rank=0,
        ep_world=1,
        expert_postprocessed=True,
        routed_moe_tp=True,
        tp_size=16,
        tp_rank=0,
    )
    assert mapped_rtp["routed_gate_up_weight"].shape == (288, 4096, 256)
    assert mapped_rtp["routed_down_weight"].shape == (288, 128, 4096)
    mcfg_rtp = _BOOTSTRAP._build_mla_session_config(
        layer_rtp,
        tp_name="tp",
        ep_name="ep0",
        tp_alg="r",
        ep_alg="a",
        ep_rank=0,
        ep_world=1,
        device="cpu",
        tp_size=16,
        routed_moe_tp=True,
    )
    sess_rtp = _MLA_SESSION.MegaKernelMlaTorchSession(
        mcfg_rtp,
        layer_idx=3,
        layer_ordinal=3,
        static_weights=mapped_rtp,
        buffer_pool=pool,
        op=lambda *a: None,
        prepare_fn=None,
    )
    assert sess_rtp._int_attrs()[-2:] == [1, 16]
    fattrs_rtp = sess_rtp._float_attrs()
    assert len(fattrs_rtp) == 7 and fattrs_rtp[0] == 1e-5 and fattrs_rtp[6] == 1e-6


def test_mla_c06_c08_strict_active_rows_and_shrinking_block_table_invalidation():
    """MLA-C06 + C08: Reject out-of-range active_rows; initialize & invalidate 2D block tables to -1."""
    pool = _SESSION.SharedStepBufferPool(torch.device("cpu"))
    cfg = _MLA_SESSION.MlaSessionConfig(
        tp_group_name="tp",
        ep_group_name="ep",
        tp_algorithm="ring",
        ep_algorithm="a2a",
        ep_rank=0,
        ep_world=1,
        compute_device=torch.device("cpu"),
        tp_world=1,
    )
    sess = _MLA_SESSION.MegaKernelMlaTorchSession(
        cfg, layer_idx=3, layer_ordinal=0, static_weights={}, buffer_pool=pool, op=lambda *a: None, prepare_fn=None
    )
    stream = types.SimpleNamespace(npu_stream=202)
    kv = torch.zeros((4, 16, 512), dtype=torch.bfloat16)
    ik = torch.zeros((4, 16, 128), dtype=torch.bfloat16)
    it = torch.zeros((4, 4, 256), dtype=torch.float32)

    for use_shared in (True, False):
        shared_bufs = (
            _MLA_SESSION.MlaMetadataGroupBuffers.allocate(
                8, max_kv_blocks=10, max_idx_blocks=10, tail_bt_cols=2, device=torch.device("cpu")
            )
            if use_shared
            else None
        )
        binding = sess.ensure_geometry(
            8,
            stream,
            kv_cache=kv,
            idx_k_cache=ik,
            idx_tail_cache=it,
            max_kv_blocks=10,
            max_idx_blocks=10,
            tail_bt_cols=2,
            shared_meta_bufs=shared_bufs,
        )
        # Initialized to -1 (never 0!)
        assert torch.all(binding.block_table_buf == -1)
        assert torch.all(binding.idx_block_table_buf == -1)
        assert torch.all(binding.idx_tail_block_table_buf == -1)

        # Reject out-of-range active_rows (no silent clamp!)
        for bad_n in (-1, 9, True):
            with pytest.raises(ValueError, match="active_rows"):
                sess.stage_step_metadata(binding, active_rows=bad_n)  # type: ignore[arg-type]

        def _stage(cur_binding: Any, n: int, cols: int, base_val: int) -> None:
            sess.stage_step_metadata(
                cur_binding,
                active_rows=n,
                block_table=torch.full((max(1, n), cols), base_val, dtype=torch.int32),
                slot_mapping=torch.arange(max(1, n), dtype=torch.int64) + base_val,
                seq_lens=torch.full((max(1, n),), 16 + base_val, dtype=torch.int32),
                positions=torch.full((max(1, n),), 15 + base_val, dtype=torch.int32),
                idx_block_table=torch.full((max(1, n), cols), base_val + 100, dtype=torch.int32),
                idx_slot_mapping=torch.arange(max(1, n), dtype=torch.int64) + base_val + 10,
                idx_tail_slot_mapping=torch.arange(max(1, n), dtype=torch.int64) + base_val + 20,
                idx_tail_block_table=torch.full((max(1, n), 1), base_val + 200, dtype=torch.int32),
                tail_ring_cap=4,
            )

        def _assert_clean(cur_binding: Any, n: int, cols: int, base_val: int) -> None:
            assert cur_binding.row_valid_buf[:n].tolist() == [1] * n
            assert cur_binding.row_valid_buf[n:].tolist() == [0] * (8 - n)
            assert cur_binding.slot_mapping_buf[n:].tolist() == [-1] * (8 - n)
            assert cur_binding.seq_lens_buf[n:].tolist() == [0] * (8 - n)
            assert cur_binding.positions_buf[n:].tolist() == [0] * (8 - n)
            if n > 0:
                assert torch.all(cur_binding.block_table_buf[:n, :cols] == base_val)
                assert torch.all(cur_binding.block_table_buf[:n, cols:] == -1)
                assert torch.all(cur_binding.idx_block_table_buf[:n, :cols] == base_val + 100)
                assert torch.all(cur_binding.idx_block_table_buf[:n, cols:] == -1)
                assert torch.all(cur_binding.idx_tail_block_table_buf[:n, 0] == base_val + 200)
                assert torch.all(cur_binding.idx_tail_block_table_buf[:n, 1] == 4)
            assert torch.all(cur_binding.block_table_buf[n:] == -1)
            assert torch.all(cur_binding.idx_block_table_buf[n:] == -1)
            assert torch.all(cur_binding.idx_tail_block_table_buf[n:] == -1)

        # Exercise growing, shrinking cols, shrinking rows, dummy n=0, and re-growing!
        for n, cols, val in ((5, 6, 10), (2, 3, 20), (4, 2, 30), (0, 1, 40), (6, 4, 50)):
            _stage(binding, n, cols, val)
            _assert_clean(binding, n, cols, val)

        # set_inactive_capture_rows sanitizes all block tables to -1 and positions to 0
        plan = _GRAPH.FullGraphPlan(
            desc="d_inact",
            padded_rows=8,
            tokens_per_req=1,
            padded_tokens=8,
            stream_ptr=202,
            bucket_key=(8, 202),
            bucket=binding.bucket,
            layer_bindings={3: binding},
            conv_slots_i64=torch.zeros(8, dtype=torch.int64),
            rec_init_slots_i64=torch.zeros(8, dtype=torch.int64),
            conv_offsets_i64=None,
            spec_rec_slots_i64=None,
            mla_layers=[(types.SimpleNamespace(layer_idx=3), None)],
        )
        plan.set_inactive_capture_rows()
        _assert_clean(binding, 0, 1, 0)

    # DP2 asymmetric (active_DP0, active_DP1) bucket matrix across buckets 1..128
    for bucket_rows, pairs in (
        (1, ((0, 1), (1, 0), (1, 1))),
        (4, ((0, 3), (2, 0), (1, 4), (4, 4))),
        (16, ((0, 12), (5, 16))),
        (64, ((0, 64), (17, 48), (64, 64))),
        (128, ((0, 64), (33, 128))),
    ):
        for dp_active in pairs:
            for active_n in dp_active:
                b = sess.ensure_geometry(
                    bucket_rows,
                    stream,
                    kv_cache=kv,
                    idx_k_cache=ik,
                    idx_tail_cache=it,
                    max_kv_blocks=8,
                    max_idx_blocks=8,
                )
                sess.stage_step_metadata(
                    b,
                    active_rows=active_n,
                    block_table=torch.ones((max(1, active_n), 4), dtype=torch.int32),
                    slot_mapping=torch.arange(max(1, active_n), dtype=torch.int64),
                    seq_lens=torch.full((max(1, active_n),), 8, dtype=torch.int32),
                    positions=torch.full((max(1, active_n),), 7, dtype=torch.int32),
                    idx_block_table=torch.ones((max(1, active_n), 4), dtype=torch.int32),
                    idx_slot_mapping=torch.arange(max(1, active_n), dtype=torch.int64),
                    idx_tail_slot_mapping=torch.arange(max(1, active_n), dtype=torch.int64),
                    idx_tail_block_table=torch.ones((max(1, active_n), 1), dtype=torch.int32),
                    tail_ring_cap=4,
                )
                assert int(b.row_valid_buf.sum().item()) == active_n
                assert torch.all(b.block_table_buf[active_n:] == -1)


def test_mla_c10_c09_hccl_window_budgets_and_dp2_kmaxrows_cap(monkeypatch):
    """MLA-C10 + C09 + R03 + R05: Exact INT8/BF16 HCCL window budgets, no fake cfg override, DP2 kMaxRows=64 cap."""
    validate = _BOOTSTRAP.validate_mla_hccl_window_budgets
    monkeypatch.delenv("HCCL_BUFFSIZE", raising=False)

    # Valid worker24 production configs pass cleanly under default 200 MiB (rows<=64) for BOTH INT8 and BF16!
    tp_b, ep_b = validate(
        tp_size=16, ep_world=16, dp_size=1, max_rows_per_source=64, max_total_rows=1024, expert_dtype=torch.bfloat16
    )
    assert tp_b == 200 * 1024 * 1024 and ep_b == 200 * 1024 * 1024
    validate(
        tp_size=8, ep_world=16, dp_size=2, max_rows_per_source=64, max_total_rows=1024, expert_dtype=torch.bfloat16
    )
    validate(tp_size=8, ep_world=16, dp_size=2, max_rows_per_source=64, max_total_rows=1024, expert_dtype=torch.int8)

    # MLA-R03 exact BF16 (8704 B dispatch record) vs INT8 (8192 B return record) boundaries @ DP2+TP8+EP16, r=64:
    # BF16 need_ep_slot = align512(64 * 8 * 8704) = 4,456,448 B -> 128 MiB fails (>= 136 MiB), 136 MiB & 200 MiB pass!
    monkeypatch.setenv("HCCL_BUFFSIZE", "128")
    with pytest.raises(ValueError, match="HCCL_BUFFSIZE >= 136 MiB"):
        validate(
            tp_size=8, ep_world=16, dp_size=2, max_rows_per_source=64, max_total_rows=1024, expert_dtype=torch.bfloat16
        )
    # Conservative unknown expert_dtype=None also enforces BF16 8704 B upper bound!
    with pytest.raises(ValueError, match="HCCL_BUFFSIZE >= 136 MiB"):
        validate(tp_size=8, ep_world=16, dp_size=2, max_rows_per_source=64, max_total_rows=1024, expert_dtype=None)
    # INT8 r=64 passes at exact 128 MiB (peer_slot = 4,194,304 B == 64 * 8 * 8192)
    validate(tp_size=8, ep_world=16, dp_size=2, max_rows_per_source=64, max_total_rows=1024, expert_dtype=torch.int8)
    monkeypatch.setenv("HCCL_BUFFSIZE", "136")
    validate(
        tp_size=8, ep_world=16, dp_size=2, max_rows_per_source=64, max_total_rows=1024, expert_dtype=torch.bfloat16
    )

    # r=128 boundaries: INT8 requires >= 256 MiB, BF16 requires >= 272 MiB!
    monkeypatch.delenv("HCCL_BUFFSIZE", raising=False)
    with pytest.raises(ValueError, match="HCCL_BUFFSIZE >= 256 MiB"):
        validate(
            tp_size=16, ep_world=16, dp_size=1, max_rows_per_source=128, max_total_rows=2048, expert_dtype=torch.int8
        )
    with pytest.raises(ValueError, match="HCCL_BUFFSIZE >= 272 MiB"):
        validate(
            tp_size=16,
            ep_world=16,
            dp_size=1,
            max_rows_per_source=128,
            max_total_rows=2048,
            expert_dtype=torch.bfloat16,
        )
    monkeypatch.setenv("HCCL_BUFFSIZE", "256")
    validate(tp_size=16, ep_world=16, dp_size=1, max_rows_per_source=128, max_total_rows=2048, expert_dtype=torch.int8)
    with pytest.raises(ValueError, match="HCCL_BUFFSIZE >= 272 MiB"):
        validate(
            tp_size=16,
            ep_world=16,
            dp_size=1,
            max_rows_per_source=128,
            max_total_rows=2048,
            expert_dtype=torch.bfloat16,
        )
    monkeypatch.setenv("HCCL_BUFFSIZE", "272")
    validate(
        tp_size=16,
        ep_world=16,
        dp_size=1,
        max_rows_per_source=128,
        max_total_rows=2048,
        expert_dtype=torch.bfloat16,
    )

    # DP2+TP8+EP16 max_rows=128 rejected by MegaEpDpDispatch kMaxRows=64 guard unless explicitly opted in
    monkeypatch.delenv("HCCL_BUFFSIZE", raising=False)
    with pytest.raises(ValueError, match="kMaxRows=64"):
        validate(tp_size=8, ep_world=16, dp_size=2, max_rows_per_source=128, max_total_rows=2048)
    with pytest.raises(ValueError, match="HCCL_BUFFSIZE >= 256 MiB"):
        validate(
            tp_size=8,
            ep_world=16,
            dp_size=2,
            max_rows_per_source=128,
            max_total_rows=2048,
            expert_dtype=torch.int8,
            allow_dp_above_64=True,
        )
    monkeypatch.setenv("HCCL_BUFFSIZE", "256")
    validate(
        tp_size=8,
        ep_world=16,
        dp_size=2,
        max_rows_per_source=128,
        max_total_rows=2048,
        expert_dtype=torch.int8,
        allow_dp_above_64=True,
    )
    monkeypatch.delenv("HCCL_BUFFSIZE", raising=False)

    # _infer_mla_expert_dtype returns BF16 if ANY layer is BF16, INT8 only when ALL layers are INT8
    i8_stub = types.SimpleNamespace(
        mlp=types.SimpleNamespace(
            experts=types.SimpleNamespace(
                routed_experts=types.SimpleNamespace(
                    w13_weight=torch.zeros((1, 4, 4), dtype=torch.int8),
                    w2_weight=torch.zeros((1, 4, 4), dtype=torch.int8),
                )
            )
        )
    )
    bf16_stub = types.SimpleNamespace(
        mlp=types.SimpleNamespace(
            experts=types.SimpleNamespace(
                routed_experts=types.SimpleNamespace(
                    w13_weight=torch.zeros((1, 4, 4), dtype=torch.bfloat16),
                    w2_weight=torch.zeros((1, 4, 4), dtype=torch.bfloat16),
                )
            )
        )
    )
    assert _BOOTSTRAP._infer_mla_expert_dtype([i8_stub, i8_stub]) == torch.int8
    assert _BOOTSTRAP._infer_mla_expert_dtype([i8_stub, bf16_stub]) == torch.bfloat16
    assert _BOOTSTRAP._infer_mla_expert_dtype([]) is None

    # TP window too small (4 MiB @ TP8/r64 -> peerSlot=256 KiB < 512 KiB)
    with pytest.raises(ValueError, match="MLA TP HCCL window too small"):
        validate(
            tp_size=8,
            ep_world=16,
            dp_size=2,
            max_rows_per_source=64,
            max_total_rows=1024,
            tp_win_bytes=4 * 1024 * 1024,
        )

    # Expansion window below exact 65536 + numBanks*world*512 threshold
    with pytest.raises(ValueError, match="TP HCCL expansion window"):
        validate(
            tp_size=8,
            ep_world=16,
            dp_size=2,
            max_rows_per_source=64,
            max_total_rows=1024,
            tp_exp_bytes=65536,  # needs 73728
        )
    with pytest.raises(ValueError, match="EP HCCL expansion window"):
        validate(
            tp_size=8,
            ep_world=16,
            dp_size=2,
            max_rows_per_source=64,
            max_total_rows=1024,
            ep_exp_bytes=73728,  # needs 81920
        )

    # Invalid HCCL_BUFFSIZE env var rejected cleanly
    for bad_env in ("abc", "0", "-32"):
        monkeypatch.setenv("HCCL_BUFFSIZE", bad_env)
        with pytest.raises(ValueError, match="invalid HCCL_BUFFSIZE"):
            validate(tp_size=16, ep_world=16, dp_size=1, max_rows_per_source=64, max_total_rows=1024)


def test_mla_c11_per_stream_workspace_isolation_and_close_all():
    """MLA-C11 + Guardrail #4: Concurrent streams get disjoint workspaces; close_all clears all stream caches."""
    pool = _SESSION.SharedStepBufferPool(torch.device("cpu"))
    cfg = _MLA_SESSION.MlaSessionConfig(
        tp_group_name="tp",
        ep_group_name="ep",
        tp_algorithm="ring",
        ep_algorithm="a2a",
        ep_rank=0,
        ep_world=1,
        compute_device=torch.device("cpu"),
        tp_world=1,
    )
    allocated: list[tuple[int, torch.Tensor]] = []
    passed_ws_log: list[tuple[int, torch.Tensor | None]] = []
    cur_stream = [types.SimpleNamespace(npu_stream=901)]

    @contextlib.contextmanager
    def _switch(target):
        prev = cur_stream[0]
        cur_stream[0] = target
        try:
            yield
        finally:
            cur_stream[0] = prev

    fake_npu = types.SimpleNamespace(current_stream=lambda dev: cur_stream[0], stream=_switch)

    def _fake_prepare(inputs, outputs, int_attrs, float_attrs, tp_g, ep_g, tp_a, ep_a, ep_r, shared_ws):
        del inputs, outputs, int_attrs, float_attrs, tp_g, ep_g, tp_a, ep_a, ep_r
        sptr = cur_stream[0].npu_stream
        passed_ws_log.append((sptr, shared_ws))
        ws = shared_ws if shared_ws is not None else torch.empty(1024, dtype=torch.uint8)
        if shared_ws is None:
            allocated.append((sptr, ws))
        return types.SimpleNamespace(workspace=lambda: ws, run=lambda: None, close=lambda: None)

    s0 = _MLA_SESSION.MegaKernelMlaTorchSession(
        cfg,
        layer_idx=3,
        layer_ordinal=0,
        static_weights={},
        buffer_pool=pool,
        op=lambda *a: None,
        prepare_fn=_fake_prepare,
    )
    s1 = _MLA_SESSION.MegaKernelMlaTorchSession(
        cfg,
        layer_idx=7,
        layer_ordinal=1,
        static_weights={},
        buffer_pool=pool,
        op=lambda *a: None,
        prepare_fn=_fake_prepare,
    )
    kv = torch.zeros((4, 16, 512), dtype=torch.bfloat16)
    ik = torch.zeros((4, 16, 128), dtype=torch.bfloat16)
    it = torch.zeros((4, 4, 256), dtype=torch.float32)
    stream_a = types.SimpleNamespace(npu_stream=901)
    stream_b = types.SimpleNamespace(npu_stream=902)

    with patch.object(torch, "npu", fake_npu, create=True):
        s0.ensure_geometry(4, stream_a, kv_cache=kv, idx_k_cache=ik, idx_tail_cache=it)
        s0.ensure_geometry(4, stream_b, kv_cache=kv, idx_k_cache=ik, idx_tail_cache=it)
        s1.ensure_geometry(4, stream_a, kv_cache=kv, idx_k_cache=ik, idx_tail_cache=it)
        s1.ensure_geometry(4, stream_b, kv_cache=kv, idx_k_cache=ik, idx_tail_cache=it)

    # First prepare on each stream got None (allocated independent buffers); second layer reused ONLY its own stream's!
    assert len(allocated) == 2
    ws_a, ws_b = allocated[0][1], allocated[1][1]
    assert ws_a.data_ptr() != ws_b.data_ptr()
    assert passed_ws_log[0] == (901, None)
    assert passed_ws_log[1] == (902, None)
    assert passed_ws_log[2][0] == 901 and passed_ws_log[2][1] is ws_a
    assert passed_ws_log[3][0] == 902 and passed_ws_log[3][1] is ws_b
    assert pool.get_workspace(901) is ws_a and pool.get_workspace(902) is ws_b

    # Guardrail #4: close_all() cleanly clears all per-stream workspace entries
    pool.close_all()
    assert pool.get_workspace(901) is None and pool.get_workspace(902) is None
    assert pool._workspaces_by_stream == {}
    assert pool._extra_workspaces_by_stream == {}
    assert pool.shared_workspace is None and pool.extra_workspaces == []

    # MLA-R06: LRU eviction retires evicted streams' workspaces (verified via weakref!),
    # preserves pinned/shared streams, and session.close() triggers pool cleanup only when unpinned!
    evict_pool = _SESSION.SharedStepBufferPool(torch.device("cpu"), max_cached_geometries=1)
    ws_refs: list[weakref.ref[torch.Tensor]] = []

    def _evict_prepare(inputs, outputs, int_attrs, float_attrs, tp_g, ep_g, tp_a, ep_a, ep_r, shared_ws):
        del inputs, outputs, int_attrs, float_attrs, tp_g, ep_g, tp_a, ep_a, ep_r
        ws = shared_ws if shared_ws is not None else torch.empty(1024, dtype=torch.uint8)
        if shared_ws is None:
            ws_refs.append(weakref.ref(ws))
        return types.SimpleNamespace(workspace=lambda: ws, run=lambda: None, close=lambda: None)

    se = _MLA_SESSION.MegaKernelMlaTorchSession(
        cfg,
        layer_idx=3,
        layer_ordinal=0,
        static_weights={},
        buffer_pool=evict_pool,
        op=lambda *a: None,
        prepare_fn=_evict_prepare,
    )
    with patch.object(torch, "npu", fake_npu, create=True):
        for sptr in range(1001, 1007):
            st = types.SimpleNamespace(npu_stream=sptr)
            cur_stream[0] = st
            se.ensure_geometry(4, st, kv_cache=kv, idx_k_cache=ik, idx_tail_cache=it)
    gc.collect()
    alive = [r() is not None for r in ws_refs]
    assert alive == [False, False, False, False, False, True], f"leaked evicted stream workspaces: {alive}"
    assert list(evict_pool._workspaces_by_stream.keys()) == [1006]
    assert evict_pool.extra_workspaces == []

    # Same-stream multi-bucket: pinning (4, 1006) + creating/evicting (8, 1006) retains stream 1006 workspace!
    evict_pool.pin_geometry((4, 1006))
    with patch.object(torch, "npu", fake_npu, create=True):
        st_1006 = types.SimpleNamespace(npu_stream=1006)
        st_2001 = types.SimpleNamespace(npu_stream=2001)
        cur_stream[0] = st_1006
        se.ensure_geometry(8, st_1006, kv_cache=kv, idx_k_cache=ik, idx_tail_cache=it)
        cur_stream[0] = st_2001
        se.ensure_geometry(4, st_2001, kv_cache=kv, idx_k_cache=ik, idx_tail_cache=it)
    gc.collect()
    assert evict_pool.get_workspace(1006) is not None and ws_refs[5]() is not None

    # Pinned bucket (unconfirmed async DMA) prevents session.close() from prematurely freeing pool workspaces!
    se.close()
    gc.collect()
    assert evict_pool.get_workspace(1006) is not None and ws_refs[5]() is not None

    # Once unpinned, all-sessions-closed triggers automatic pool.close_all() freeing all workspaces!
    evict_pool.unpin_all_geometries()
    se._closed = False
    se.close()
    gc.collect()
    assert evict_pool._workspaces_by_stream == {}
    assert evict_pool.shared_workspace is None and evict_pool.extra_workspaces == []
    assert all(r() is None for r in ws_refs)


def test_mla_c11_sync_status_default_catches_injected_mla_failure_dp1_and_dp2():
    """MLA-C11: mla_require_sync_status=True checks sync on DP1/DP2; False skips steady-state D2H on DP1."""
    dev = torch.device("cpu")
    pool = _SESSION.SharedStepBufferPool(dev)
    cfg = _MLA_SESSION.MlaSessionConfig(
        tp_group_name="tp",
        ep_group_name="ep",
        tp_algorithm="ring",
        ep_algorithm="a2a",
        ep_rank=0,
        ep_world=2,
        compute_device=dev,
        tp_world=1,
    )
    mla_sess = _MLA_SESSION.MegaKernelMlaTorchSession(
        cfg, layer_idx=3, layer_ordinal=0, static_weights={}, buffer_pool=pool, op=lambda *a: None, prepare_fn=None
    )
    mla_layer = _make_readiness_mla_layer(layer_idx=3)
    kv = torch.zeros((4, 16, 512), dtype=torch.bfloat16)
    ik = torch.zeros((4, 16, 128), dtype=torch.bfloat16)
    it = torch.zeros((4, 4, 256), dtype=torch.float32)
    mla_layer.self_attn.mla_attn.mla_attn.kv_cache = [kv]
    mla_layer.self_attn.indexer.k_cache.kv_cache = [ik]
    mla_layer.self_attn.indexer.tail_cache.kv_cache = [it]
    binding = mla_sess.ensure_geometry(
        4, types.SimpleNamespace(npu_stream=301), kv_cache=kv, idx_k_cache=ik, idx_tail_cache=it
    )
    mla_slab = binding.status_slab_slice
    assert mla_slab is not None

    plan = _GRAPH.FullGraphPlan(
        desc="d_mla_sync",
        padded_rows=4,
        tokens_per_req=1,
        padded_tokens=4,
        stream_ptr=301,
        bucket_key=(4, 301),
        bucket=binding.bucket,
        layer_bindings={3: binding},
        conv_slots_i64=torch.zeros(4, dtype=torch.int64),
        rec_init_slots_i64=torch.zeros(4, dtype=torch.int64),
        conv_offsets_i64=None,
        spec_rec_slots_i64=None,
        mla_status_slab_view=mla_slab,
        direct_live_ssm=True,
        verified_once=True,
        active_preflight_verified_once=True,
        mla_layers=[(mla_layer, types.SimpleNamespace(session=mla_sess, validate_static_once=lambda _l: None))],
        mla_live_ptrs={3: (int(kv.data_ptr()), int(ik.data_ptr()), int(it.data_ptr()))},
    )

    # 1. DP2 with mla_require_sync_status=True forces need_sync=True on BOTH active & dummy steady-state steps!
    ctrl_dp2 = _GRAPH.MegaKernelGraphController(
        runner=types.SimpleNamespace(
            model_state=types.SimpleNamespace(attn_metadata=_make_mla_attn_metadata(mla_layer, 4))
        ),
        gate=types.SimpleNamespace(),
        coordinator=None,
        pool=pool,
        layer_entries=[(mla_layer, types.SimpleNamespace(session=mla_sess, validate_static_once=lambda _l: None))],
        abi=types.SimpleNamespace(max_rows_per_source=64, max_total_rows=128),
        world=2,
        control_device=dev,
        control_group="ctrl",
        dp_size=2,
        manager_cls=type("_MgrSync2", (), {"capture": lambda *a: None, "run_fullgraph": lambda *a: None}),
        direct_live_ssm=True,
        fast_full_graph_replay=True,
        dp_async_status_check=True,
        mla_require_sync_status=True,
    )
    ctrl_dp2._plans["d_mla_sync"] = plan
    pos4 = torch.arange(4, dtype=torch.int32)
    with patch.dict(sys.modules, _pkg_stubs(_MODS)):
        ok_d, need_sync_d, _, err_d = ctrl_dp2.prepare_dp_unified_preflight(
            "d_mla_sync", types.SimpleNamespace(local_dummy=True, dp_local_pure=False, execution_mode="full_graph")
        )
        assert ok_d is True and need_sync_d is True and err_d is None
        ok_a, need_sync_a, _, err_a = ctrl_dp2.prepare_dp_unified_preflight(
            "d_mla_sync",
            types.SimpleNamespace(
                local_dummy=False,
                dp_local_pure=True,
                execution_mode="full_graph",
                actual_rows=4,
                rows=4,
                tokens_per_req=1,
                step_metadata_cache={},
                input_batch=types.SimpleNamespace(positions=pos4),
            ),
        )
        assert ok_a is True and need_sync_a is True and err_a is None

    # Inject MLA error -> caught synchronously even if caller passes force_sync_status=False!
    mla_slab.zero_()
    mla_slab[5] = 7
    with (
        patch.object(_GRAPH.dist, "all_reduce", lambda t, op=None, group=None: None),
        pytest.raises(_COLLECTIVES.MegaKernelCollectiveError, match="FULL graph status check failed"),
    ):
        ctrl_dp2._commit_replay(plan, [], force_sync_status=False)
    assert mla_sess._failed is True

    # 2. DP1 MLA with mla_require_sync_status=True (bootstrap default) verifies status synchronously on steady state!
    mla_sess._failed = False
    pool._tx_failed = False
    ctrl_dp1_sync = _GRAPH.MegaKernelGraphController(
        runner=types.SimpleNamespace(),
        gate=types.SimpleNamespace(),
        coordinator=None,
        pool=pool,
        layer_entries=[(mla_layer, types.SimpleNamespace(session=mla_sess, validate_static_once=lambda _l: None))],
        abi=types.SimpleNamespace(max_rows_per_source=64, max_total_rows=64),
        world=1,
        control_device=dev,
        control_group="ctrl",
        dp_size=1,
        manager_cls=type("_MgrSync1", (), {"capture": lambda *a: None, "run_fullgraph": lambda *a: None}),
        direct_live_ssm=True,
        fast_full_graph_replay=True,
        mla_require_sync_status=True,
    )
    assert ctrl_dp1_sync._plan_requires_sync_mla_status(plan) is True
    mla_slab.zero_()
    mla_slab[2] = -3
    with (
        patch.object(_GRAPH.dist, "all_reduce", lambda t, op=None, group=None: None),
        pytest.raises(_COLLECTIVES.MegaKernelCollectiveError, match="FULL graph status check failed"),
    ):
        ctrl_dp1_sync._commit_replay(plan, [])
    assert mla_sess._failed is True

    # 3. DP1 MLA with mla_require_sync_status=False (opt-out / controller default) skips steady-state D2H & Gloo!
    mla_sess._failed = False
    pool._tx_failed = False
    plan_optout = _GRAPH.FullGraphPlan(
        desc="d_mla_optout",
        padded_rows=4,
        tokens_per_req=1,
        padded_tokens=4,
        stream_ptr=301,
        bucket_key=(4, 301),
        bucket=binding.bucket,
        layer_bindings={3: binding},
        conv_slots_i64=torch.zeros(4, dtype=torch.int64),
        rec_init_slots_i64=torch.zeros(4, dtype=torch.int64),
        conv_offsets_i64=None,
        spec_rec_slots_i64=None,
        mla_status_slab_view=mla_slab,
        direct_live_ssm=True,
        verified_once=False,
        active_preflight_verified_once=True,
        mla_layers=[(mla_layer, types.SimpleNamespace(session=mla_sess, validate_static_once=lambda _l: None))],
        mla_live_ptrs={3: (int(kv.data_ptr()), int(ik.data_ptr()), int(it.data_ptr()))},
        requires_sync_mla_status=False,
    )
    ctrl_dp1_fast = _GRAPH.MegaKernelGraphController(
        runner=types.SimpleNamespace(),
        gate=types.SimpleNamespace(),
        coordinator=None,
        pool=pool,
        layer_entries=[(mla_layer, types.SimpleNamespace(session=mla_sess, validate_static_once=lambda _l: None))],
        abi=types.SimpleNamespace(max_rows_per_source=64, max_total_rows=64),
        world=1,
        control_device=dev,
        control_group="ctrl",
        dp_size=1,
        manager_cls=type("_MgrFast1", (), {"capture": lambda *a: None, "run_fullgraph": lambda *a: None}),
        direct_live_ssm=True,
        fast_full_graph_replay=True,
        mla_require_sync_status=False,
    )
    # Uncached _plan_requires_sync_mla_status also respects mla_require_sync_status=False on dp_size=1.
    assert ctrl_dp1_fast._plan_requires_sync_mla_status(plan) is False
    assert ctrl_dp1_fast._plan_requires_sync_mla_status(plan_optout) is False

    # Step 1 (verified_once=False) still verifies synchronously and marks verified_once=True.
    all_reduce_calls = []
    mla_slab.zero_()
    with patch.object(
        _GRAPH.dist, "all_reduce", side_effect=lambda t, op=None, group=None: all_reduce_calls.append(int(t[0].item()))
    ):
        ctrl_dp1_fast._commit_replay(plan_optout, [])
    assert plan_optout.verified_once is True
    assert len(all_reduce_calls) == 1

    # Step 2+ (verified_once=True, status_check_interval=0) skips sync D2H check and Gloo all_reduce completely!
    mla_slab[2] = -3
    with (
        patch.object(
            _GRAPH.dist,
            "all_reduce",
            side_effect=AssertionError("steady-state DP1 MLA opt-out must not call Gloo all_reduce"),
        ),
        patch.object(
            ctrl_dp1_fast,
            "_check_mla_status_bad",
            side_effect=AssertionError("steady-state DP1 MLA opt-out must not run D2H _check_mla_status_bad"),
        ),
    ):
        ctrl_dp1_fast._stage_replay_buffers(plan_optout, [])
        ctrl_dp1_fast._commit_replay(plan_optout, [])
    assert mla_sess._failed is False
    # Status slab was not reset during steady-state _stage_replay_buffers either (still holds -3, not INT32_MIN).
    assert int(mla_slab[2].item()) == -3

    # Periodic status_check_interval still triggers sync verification on schedule when opted out.
    ctrl_dp1_fast.status_check_interval = 3
    with (
        patch.object(_GRAPH.dist, "all_reduce", lambda t, op=None, group=None: None),
        pytest.raises(_COLLECTIVES.MegaKernelCollectiveError, match="FULL graph status check failed"),
    ):
        ctrl_dp1_fast._commit_replay(plan_optout, [])
    assert mla_sess._failed is True

    # fast_full_graph_replay=False still verifies synchronously even when mla_require_sync_status=False.
    mla_sess._failed = False
    pool._tx_failed = False
    ctrl_dp1_nofast = _GRAPH.MegaKernelGraphController(
        runner=types.SimpleNamespace(),
        gate=types.SimpleNamespace(),
        coordinator=None,
        pool=pool,
        layer_entries=[(mla_layer, types.SimpleNamespace(session=mla_sess, validate_static_once=lambda _l: None))],
        abi=types.SimpleNamespace(max_rows_per_source=64, max_total_rows=64),
        world=1,
        control_device=dev,
        control_group="ctrl",
        dp_size=1,
        manager_cls=type("_MgrNoFast1", (), {"capture": lambda *a: None, "run_fullgraph": lambda *a: None}),
        direct_live_ssm=True,
        fast_full_graph_replay=False,
        mla_require_sync_status=False,
    )
    with (
        patch.object(_GRAPH.dist, "all_reduce", lambda t, op=None, group=None: None),
        pytest.raises(_COLLECTIVES.MegaKernelCollectiveError, match="FULL graph status check failed"),
    ):
        ctrl_dp1_nofast._commit_replay(plan_optout, [])
    assert mla_sess._failed is True

    # 4. prepare_capture_plan on DP1 MLA precomputes requires_sync_mla_status strictly from mla_require_sync_status!
    mla_sess._failed = False
    pool._tx_failed = False
    fake_npu = types.SimpleNamespace(current_stream=lambda _d: types.SimpleNamespace(npu_stream=301))

    def _pass_or_raise(err, *a, **k):
        if err is not None:
            raise err

    mla_runner_dp1 = types.SimpleNamespace(
        device=dev,
        model_state=types.SimpleNamespace(attn_metadata={}),
        input_batch=types.SimpleNamespace(
            block_table=types.SimpleNamespace(slot_mappings={}),
            positions=torch.arange(4, dtype=torch.int32),
        ),
    )
    for req_sync in (False, True):
        ctrl_cap = _GRAPH.MegaKernelGraphController(
            runner=mla_runner_dp1,
            gate=types.SimpleNamespace(),
            coordinator=None,
            pool=pool,
            layer_entries=[(mla_layer, types.SimpleNamespace(session=mla_sess, validate_static_once=lambda _l: None))],
            abi=types.SimpleNamespace(max_rows_per_source=64, max_total_rows=1024),
            world=16,
            control_device=dev,
            control_group="ctrl",
            dp_size=1,
            manager_cls=type("_MgrCap", (), {"capture": lambda *a: None, "run_fullgraph": lambda *a: None}),
            direct_live_ssm=True,
            fast_full_graph_replay=True,
            mla_require_sync_status=req_sync,
        )
        with (
            patch.object(torch, "npu", fake_npu, create=True),
            patch.object(ctrl_cap, "is_desc_eligible", return_value=(True, 4, 1, "")),
            patch.object(ctrl_cap, "_validate_capture_layers", lambda *a, **k: None),
            patch.object(_GRAPH, "agree_preflight", return_value=True),
            patch.object(_GRAPH.dist, "all_reduce", lambda *a, **k: None),
            patch.object(_GRAPH, "agree_or_abort", side_effect=_pass_or_raise),
            patch.object(pool, "pin_geometry", lambda _k: None),
        ):
            built_plan = ctrl_cap.prepare_capture_plan(f"d_dp1_cap_{req_sync}", types.SimpleNamespace(npu_stream=301))
        assert built_plan is not None
        assert len(built_plan.mla_layers) == 1
        assert built_plan.requires_sync_mla_status is req_sync


def test_mla_c12_all_22_registered_variants_and_negative_mixed_dtypes():
    """MLA-C12 + R14: Verify independent literal 22-variant op registry matches & unregistered mixes fail closed."""
    bf16, fp32, i8 = torch.bfloat16, torch.float32, torch.int8
    # Independent op-contract mirror of gen_megakernel_mhc_mla_moe_def.py (22 exact tuples, NOT read from _ABI!)
    expected_22 = frozenset(
        {
            (bf16, bf16, "dense", bf16, bf16, bf16),
            (bf16, bf16, "fractal_nz", bf16, bf16, bf16),
            (i8, bf16, "dense", bf16, bf16, bf16),
            (i8, bf16, "fractal_nz", bf16, bf16, bf16),
            (i8, fp32, "dense", bf16, bf16, bf16),
            (i8, fp32, "fractal_nz", bf16, bf16, bf16),
            (i8, bf16, "dense", i8, i8, bf16),
            (i8, bf16, "dense", i8, i8, fp32),
            (i8, bf16, "dense", i8, bf16, bf16),
            (i8, bf16, "dense", i8, bf16, fp32),
            (i8, bf16, "fractal_nz", i8, i8, bf16),
            (i8, bf16, "fractal_nz", i8, i8, fp32),
            (i8, bf16, "fractal_nz", i8, bf16, bf16),
            (i8, bf16, "fractal_nz", i8, bf16, fp32),
            (i8, fp32, "dense", i8, i8, bf16),
            (i8, fp32, "dense", i8, i8, fp32),
            (i8, fp32, "dense", i8, bf16, bf16),
            (i8, fp32, "dense", i8, bf16, fp32),
            (i8, fp32, "fractal_nz", i8, i8, bf16),
            (i8, fp32, "fractal_nz", i8, i8, fp32),
            (i8, fp32, "fractal_nz", i8, bf16, bf16),
            (i8, fp32, "fractal_nz", i8, bf16, fp32),
        }
    )
    assert len(expected_22) == 22
    assert expected_22 == _ABI.MLA_REGISTERED_VARIANTS

    def _build_weights(exp_dt, down_s_dt, proj_dt, idx_dt, proj_s_dt) -> dict[str, torch.Tensor | None]:
        w: dict[str, torch.Tensor | None] = {
            "shared_gate_up_weight": torch.zeros((4, 4), dtype=exp_dt),
            "shared_down_weight": torch.zeros((4, 4), dtype=exp_dt),
            "routed_gate_up_weight": torch.zeros((1, 4, 4), dtype=exp_dt),
            "routed_down_weight": torch.zeros((1, 4, 4), dtype=exp_dt),
            "shared_gate_up_scale": torch.ones((4,), dtype=torch.float32) if exp_dt == torch.int8 else None,
            "routed_gate_up_scale": torch.ones((1, 4), dtype=torch.float32) if exp_dt == torch.int8 else None,
            "shared_down_scale": torch.ones((4,), dtype=down_s_dt) if exp_dt == torch.int8 else None,
            "routed_down_scale": torch.ones((1, 4), dtype=down_s_dt) if exp_dt == torch.int8 else None,
            "qkv_a_weight": torch.zeros((4, 4), dtype=proj_dt),
            "qkv_a_scale": torch.ones((4,), dtype=proj_s_dt) if proj_dt == torch.int8 else None,
            "q_b_weight": torch.zeros((4, 4), dtype=proj_dt),
            "q_b_scale": torch.ones((4,), dtype=proj_s_dt) if proj_dt == torch.int8 else None,
            "o_weight": torch.zeros((4, 4), dtype=proj_dt),
            "o_scale": torch.ones((4,), dtype=proj_s_dt) if proj_dt == torch.int8 else None,
            "idx_wq_b_weight": torch.zeros((4, 4), dtype=idx_dt),
            "idx_wq_b_scale": torch.ones((4,), dtype=proj_s_dt) if idx_dt == torch.int8 else None,
        }
        return w

    # Every one of the independent 22 registered variants passes!
    for variant in sorted(expected_22, key=repr):
        exp_dt, down_s_dt, routed_fmt, proj_dt, idx_dt, proj_s_dt = variant
        weights = _build_weights(exp_dt, down_s_dt, proj_dt, idx_dt, proj_s_dt)
        with patch.object(_ABI, "_is_nz", side_effect=lambda _t, nz=(routed_fmt == "fractal_nz"): nz):
            assert _ABI.validate_mla_dtype_variant(weights) == variant

    # Negative 1: mixed qkv_a / q_b / o projection dtypes
    w_mix_proj = _build_weights(torch.int8, torch.bfloat16, torch.int8, torch.int8, torch.bfloat16)
    w_mix_proj["o_weight"] = torch.zeros((4, 4), dtype=torch.bfloat16)
    w_mix_proj["o_scale"] = None
    with pytest.raises(ValueError, match="must share one dtype"):
        _ABI.validate_mla_dtype_variant(w_mix_proj)

    # Negative 2: mixed INT8 projection scale dtypes (BF16 vs FP32)
    w_mix_scale = _build_weights(torch.int8, torch.bfloat16, torch.int8, torch.int8, torch.bfloat16)
    w_mix_scale["o_scale"] = torch.ones((4,), dtype=torch.float32)
    with pytest.raises(ValueError, match="must share one BF16 or FP32 dtype"):
        _ABI.validate_mla_dtype_variant(w_mix_scale)

    # Negative 3: unregistered combination (BF16 experts + INT8 MLA projections)
    w_unreg_exp = _build_weights(torch.bfloat16, torch.bfloat16, torch.int8, torch.int8, torch.bfloat16)
    with pytest.raises(ValueError, match="not among the 22 registered"):
        _ABI.validate_mla_dtype_variant(w_unreg_exp)

    # Negative 4: unregistered combination (BF16 qkv_a/q_b/o + INT8 idx_wq_b)
    w_unreg_idx = _build_weights(torch.int8, torch.bfloat16, torch.bfloat16, torch.int8, torch.bfloat16)
    with pytest.raises(ValueError, match="not among the 22 registered"):
        _ABI.validate_mla_dtype_variant(w_unreg_idx)

    # Negative 5: mismatched routed ND vs FRACTAL_NZ
    w_ok = _build_weights(torch.int8, torch.bfloat16, torch.int8, torch.int8, torch.bfloat16)
    with (
        patch.object(_ABI, "_is_nz", side_effect=[True, False]),
        pytest.raises(ValueError, match="must agree on ND vs FRACTAL_NZ"),
    ):
        _ABI.validate_mla_dtype_variant(w_ok)

    # Negative 6: mismatched shared_down_scale vs routed_down_scale dtype
    w_bad_down = _build_weights(torch.int8, torch.bfloat16, torch.int8, torch.int8, torch.bfloat16)
    w_bad_down["routed_down_scale"] = torch.ones((1, 4), dtype=torch.float32)
    with pytest.raises(ValueError, match="shared_down_scale and routed_down_scale must share"):
        _ABI.validate_mla_dtype_variant(w_bad_down)


def _gather_identical_shared_shards(out_list, tensor, group):
    """Simulate the TP all-gather used by the default replicated shared expert in EP mode."""
    for shard in out_list:
        shard.copy_(tensor)


def test_mla_c12_bootstrap_empty_layers_manifest_header_tp_shard_and_16attr_gates(tmp_path: Path, monkeypatch):
    """MLA-C12 + Guardrails #1/#4: Empty MLA layers, reviewed manifest/header, TP-shard cross-DP, 16-attr ABI."""
    monkeypatch.delenv("HCCL_BUFFSIZE", raising=False)
    world, tp_size, rank = 16, 8, 11  # dp_size=2, dp_rank=1, tp_rank=3 (exact 16-card worker24 topology)
    dp_size = world // tp_size
    dp_rank = rank // tp_size
    tp_rank = rank % tp_size
    tp_partition = [list(range(d * tp_size, (d + 1) * tp_size)) for d in range(dp_size)]

    kda_header = tmp_path / "kda_hdr.h"
    kda_header.write_text("// kda header\n", encoding="utf-8")
    kda_header_sha = hashlib.sha256(kda_header.read_bytes()).hexdigest()

    mla_header = tmp_path / "mla_hdr.h"
    mla_header.write_text("// mla header v1\n", encoding="utf-8")
    mla_header_sha = hashlib.sha256(mla_header.read_bytes()).hexdigest()

    kda_layer = _make_fake_kda_layer(layer_idx=0, ep_rank=rank, ep_world=world, tp_rank=tp_rank, tp_size=tp_size)
    mla_layer = _make_readiness_mla_layer(
        layer_idx=3, ep_rank=rank, ep_world=world, tp_rank=tp_rank, tp_size=tp_size, q_b_fill=0.25
    )

    kda_w = _WEIGHTS.map_static_weights(
        kda_layer, ep_rank=rank, ep_world=world, allow_nz=False, expert_postprocessed=True
    )
    mla_w = _WEIGHTS.map_mla_static_weights(
        mla_layer, ep_rank=rank, ep_world=world, allow_nz=False, expert_postprocessed=True
    )

    kda_exp = ["0" * 64] * world
    kda_exp[rank] = _ABI.expert_bank_digest(kda_w)
    kda_head = ["1" * 64] * tp_size
    kda_head[tp_rank] = _ABI.tensor_sha256(
        [(n, kda_w[n]) for n in _ABI.MODEL_FIELDS if n in _ABI.HEAD_FIELDS and kda_w.get(n) is not None]
    ).hex()
    shared_digest = _ABI.tensor_sha256(
        [(n, kda_w[n]) for n in _ABI.MODEL_FIELDS if n in _ABI.SHARED_FIELDS and kda_w.get(n) is not None]
    ).hex()
    kda_attrs = _MANIFEST.model_attributes(kda_layer, world, stage_limit=28, tp_size=tp_size)

    mla_exp = ["a" * 64] * world
    mla_exp[rank] = _ABI.expert_bank_digest(mla_w)
    mla_tp_digests = ["b" * 64] * tp_size
    mla_tp_digests[tp_rank] = _ABI.tensor_sha256(
        [(n, mla_w[n]) for n in _ABI.MLA_TP_SHARDED_FIELDS if isinstance(mla_w.get(n), torch.Tensor)]
    ).hex()
    mla_rep_fields = (
        "attn_hc_fn",
        "attn_hc_scale",
        "attn_hc_base",
        "input_norm_weight",
        "qkv_a_weight",
        "qkv_a_scale",
        "q_a_norm_weight",
        "kv_a_norm_weight",
        "idx_wq_b_weight",
        "idx_wq_b_scale",
        "idx_wk_weights_proj",
        "idx_k_norm_weight",
        "idx_k_norm_bias",
        "idx_compress_gate",
        "idx_compress_ape",
        "ffn_hc_fn",
        "ffn_hc_scale",
        "ffn_hc_base",
        "ffn_norm_weight",
        "router_weight",
        "router_bias",
    )
    mla_rep_digest = _ABI.tensor_sha256(
        [(n, mla_w[n]) for n in mla_rep_fields if isinstance(mla_w.get(n), torch.Tensor)]
    ).hex()

    def _run_case(
        *,
        cfg_extra: dict[str, object] | None = None,
        manifest_extra: dict[str, object] | None = None,
        mla_layers_override: list[Any] | None = None,
        corrupt_dp1_tp_digest: bool = False,
        corrupt_budget_digest: bool = False,
        real_mla_loader_module: types.ModuleType | None = None,
    ):
        manifest_dict: dict[str, object] = {
            "schema": "megakernel.model_manifest.v1",
            "protocol": _ABI.NATIVE_SHARED_PROTOCOL,
            "generated_header_sha256": kda_header_sha,
            "max_rows_per_source": 64,
            "max_total_rows": 64 * world,
            "model_digest": "f" * 64,
            "layers": {
                "0": {
                    "attrs": kda_attrs,
                    "expert_shard_digests": kda_exp,
                    "head_shard_digests": kda_head,
                    "shared_shard_digests": [shared_digest] * tp_size,
                    "model_shared_intermediate": 2048,
                }
            },
        }
        if manifest_extra:
            manifest_dict.update(manifest_extra)
        mpath = tmp_path / f"manifest_{abs(hash(json.dumps(manifest_dict, sort_keys=True)))}.json"
        mpath.write_text(json.dumps(manifest_dict), encoding="utf-8")

        cfg_dict: dict[str, object] = {
            "reviewed_generated_header": True,
            "expert_postprocessed": True,
            "weights_and_groups_static_for_process": True,
            "generated_header_path": str(kda_header),
            "manifest_path": str(mpath),
            "opapi_path": str(kda_header),
            "tp_algorithm": "AllReduce=ring",
            "ep_algorithm": "AlltoAll=alltoall",
            "fast_full_graph_replay": True,
            "skip_steady_state_step_agreement": True,
        }
        if cfg_extra:
            cfg_dict.update(cfg_extra)
        cpath = tmp_path / f"cfg_{abs(hash(json.dumps(cfg_dict, sort_keys=True)))}.json"
        cpath.write_text(json.dumps(cfg_dict), encoding="utf-8")

        class _Runner:
            def prepare_inputs(self, scheduler_output, batch_req_state, batch_desc, num_active_loras=0):
                return None

            def execute_model(self, scheduler_output, dummy_run=False, is_profile=False):
                return None

        class _Mgr:
            def capture(self, create_forward_fn, *a, **k):
                return None

            def run_fullgraph(self, desc, *a, **k):
                return None

        runner = _Runner()
        runner.model = types.SimpleNamespace()
        runner.dp_size = dp_size
        runner.vllm_config = types.SimpleNamespace(
            model_config=types.SimpleNamespace(enforce_eager=False),
            compilation_config=types.SimpleNamespace(cudagraph_mode=types.SimpleNamespace(name="FULL_DECODE_ONLY")),
        )
        group_ranks = {"pp_dev": [rank], "tp_dev": tp_partition[dp_rank], "ep_dev": list(range(world))}
        created = []

        def _new_group(ranks=None, backend=None, **kw):
            del kw
            gid = f"g{len(created)}_{backend}"
            created.append(gid)
            group_ranks[gid] = list(ranks)
            return gid

        def _all_gather_object(out_list, obj, group=None):
            del group
            if isinstance(obj, dict) and {"rank", "error", "topo"}.issubset(obj):
                for r in range(world):
                    out_list[r] = {
                        "rank": r,
                        "routed_moe_tp": obj["routed_moe_tp"],
                        "error": None,
                        "topo": (dp_size, tp_size, r // tp_size, r % tp_size, tp_partition),
                    }
            elif isinstance(obj, tuple) and len(obj) == 2 and isinstance(obj[0], str) and obj[0].startswith("hccl_tp_"):
                for r in range(world):
                    out_list[r] = (f"hccl_tp_{r // tp_size}", obj[1])
            elif isinstance(obj, str) and len(obj) == 64 and corrupt_dp1_tp_digest:
                for r in range(world):
                    out_list[r] = ("9" * 64) if r == tp_size + tp_rank else obj
            else:
                for r in range(world):
                    out_list[r] = obj

        digest_calls = [0]

        def _all_reduce(tensor, op=None, group=None):
            if corrupt_budget_digest and tensor.dtype == torch.int32 and tensor.numel() == 64:
                digest_calls[0] += 1
                if digest_calls[0] == 2 and op == _BOOTSTRAP.dist.ReduceOp.MAX:
                    tensor[0] = tensor[0] + 1
                return
            del op
            if group in group_ranks:
                tensor.mul_(len(group_ranks[group]))

        class _FakeInspector:
            def inspect(self, groups, device, r, w):
                del groups, device, r, w
                return (f"hccl_tp_{dp_rank}", "hccl_ep_world")

        fake_ps = types.ModuleType("vllm.distributed.parallel_state")
        fake_ps.get_pp_group = lambda: types.SimpleNamespace(  # type: ignore[attr-defined]
            world_size=1, device_group="pp_dev"
        )
        fake_ps.get_tp_group = lambda: types.SimpleNamespace(
            world_size=tp_size, rank_in_group=tp_rank, device_group="tp_dev"
        )  # type: ignore[attr-defined]
        fake_ps.get_ep_group = lambda: types.SimpleNamespace(
            world_size=world, rank_in_group=rank, device_group="ep_dev"
        )  # type: ignore[attr-defined]
        fake_vllm = types.ModuleType("vllm")
        fake_dist = types.ModuleType("vllm.distributed")
        fake_dist.parallel_state = fake_ps  # type: ignore[attr-defined]
        fake_vllm.distributed = fake_dist  # type: ignore[attr-defined]

        real_device = torch.device
        fake_npu = types.SimpleNamespace(current_device=lambda: 0, synchronize=lambda dev=None: None)
        for lyr in (kda_layer, mla_layer):
            if hasattr(lyr, "_megakernel_original_forward"):
                delattr(lyr, "_megakernel_original_forward")
            if hasattr(lyr, "_megakernel_stats"):
                delattr(lyr, "_megakernel_stats")
            lyr.forward = lambda *a, **k: None
        kda_for_run = kda_layer
        mla_for_run = mla_layers_override if mla_layers_override is not None else [mla_layer]
        fake_ascend_cfg = types.ModuleType("vllm_ascend.ascend_config")
        fake_ascend_cfg.get_ascend_config = lambda: types.SimpleNamespace(  # type: ignore[attr-defined]
            enable_shared_expert_dp=False, finegrained_tp_config=None, enable_force_eplb=False
        )
        _BOOTSTRAP.install_runner_hooks(_Runner)
        prev_supports = _MLA_SESSION._MLA_EXTENSION_SUPPORTS_TP_WORLD_SIZE
        prev_declared = _MLA_SESSION._MLA_EXTENSION_CAPABILITY_DECLARED
        try:
            with contextlib.ExitStack() as stack:
                mod_patches: dict[str, Any] = {
                    **_pkg_stubs(_MODS),
                    "vllm": fake_vllm,
                    "vllm.distributed": fake_dist,
                    "vllm.distributed.parallel_state": fake_ps,
                    "vllm_ascend.ascend_config": fake_ascend_cfg,
                }
                if real_mla_loader_module is not None:
                    mod_patches[
                        "cann_ops_transformer_custom.ops.megakernel.megakernel_mhc_mla_moe.megakernel_mhc_mla_moe"
                    ] = real_mla_loader_module
                stack.enter_context(patch.dict(sys.modules, mod_patches))
                stack.enter_context(patch.object(torch, "npu", fake_npu, create=True))
                stack.enter_context(
                    patch.object(
                        _BOOTSTRAP.torch,
                        "device",
                        lambda *a, **k: real_device("cpu") if a and a[0] == "npu" else real_device(*a, **k),
                    )
                )
                stack.enter_context(patch.object(_BOOTSTRAP.dist, "is_initialized", return_value=True))
                stack.enter_context(patch.object(_BOOTSTRAP.dist, "get_world_size", return_value=world))
                stack.enter_context(patch.object(_BOOTSTRAP.dist, "get_rank", return_value=rank))
                stack.enter_context(
                    patch.object(_BOOTSTRAP.dist, "get_process_group_ranks", side_effect=lambda g: group_ranks[g])
                )
                stack.enter_context(patch.object(_BOOTSTRAP.dist, "new_group", side_effect=_new_group))
                stack.enter_context(patch.object(_BOOTSTRAP.dist, "all_gather_object", side_effect=_all_gather_object))
                stack.enter_context(patch.object(_BOOTSTRAP.dist, "all_gather", _gather_identical_shared_shards))
                stack.enter_context(patch.object(_BOOTSTRAP.dist, "all_reduce", side_effect=_all_reduce))
                stack.enter_context(patch.object(_BOOTSTRAP, "HcclDomainInspector", _FakeInspector))
                stack.enter_context(
                    patch.object(
                        _BOOTSTRAP, "load_torch_mc2_extension", return_value=(lambda *a: None, lambda *a: None)
                    )
                )
                if real_mla_loader_module is not None:
                    fake_ops_ns = types.SimpleNamespace(
                        megakernel_mhc_mla_moe_out=getattr(
                            real_mla_loader_module, "megakernel_mhc_mla_moe_out", lambda *a: None
                        )
                    )
                    stack.enter_context(patch.object(torch.ops, "cann_ops_transformer", fake_ops_ns, create=True))
                    stack.enter_context(
                        patch.object(
                            _BOOTSTRAP,
                            "load_torch_mla_extension",
                            side_effect=lambda: _MLA_SESSION.load_torch_mla_extension(load_module=False),
                        )
                    )
                else:
                    _MLA_SESSION._MLA_EXTENSION_SUPPORTS_TP_WORLD_SIZE = True
                    _MLA_SESSION._MLA_EXTENSION_CAPABILITY_DECLARED = True
                    stack.enter_context(
                        patch.object(
                            _BOOTSTRAP, "load_torch_mla_extension", return_value=(lambda *a: None, lambda *a: None)
                        )
                    )
                stack.enter_context(patch.object(_BOOTSTRAP, "_layer_list", return_value=[kda_for_run]))
                stack.enter_context(patch.object(_BOOTSTRAP, "_mla_layer_list", return_value=mla_for_run))
                stack.enter_context(patch.object(_GRAPH, "_default_manager_cls", return_value=_Mgr))
                stack.enter_context(patch.object(_ADAPTER, "_ensure_custom_ops_registered", lambda: None))
                ids = _BOOTSTRAP.bootstrap(runner, str(cpath))
                return ids, runner
        finally:
            _MLA_SESSION._MLA_EXTENSION_SUPPORTS_TP_WORLD_SIZE = prev_supports
            _MLA_SESSION._MLA_EXTENSION_CAPABILITY_DECLARED = prev_declared
            ctrl = getattr(runner, "_megakernel_graph_controller", None)
            if ctrl is not None:
                ctrl.close()
            _BOOTSTRAP.uninstall_runner_hooks()

    # 1. Default config omits enable_mla -> enable_mla=False, MLA sync flag False, zero MLA sessions (Guardrails #1/#4)
    # Also verifies MLA-R10: pure KDA ignores null/template MLA keys cleanly!
    ids_default, runner_default = _run_case(
        cfg_extra={
            "mla_require_sync_status": None,
            "require_reviewed_mla_manifest": None,
            "allow_dp_mla_above_64": None,
            "hccl_buffsize_mb": None,
        },
        mla_layers_override=[],
    )
    assert ids_default == [0]
    assert runner_default._megakernel_sessions[0].config.routed_moe_tp is False
    assert runner_default._megakernel_graph_controller.mla_require_sync_status is False

    # 2. enable_mla=True with empty MLA layers -> REJECTED!
    with pytest.raises(_COLLECTIVES.MegaKernelCollectiveError) as exc_empty:
        _run_case(cfg_extra={"enable_mla": True}, mla_layers_override=[])
    assert isinstance(exc_empty.value.__cause__, ValueError) and "at least one target MLA" in str(
        exc_empty.value.__cause__
    )

    # 2b. MLA-R05: unapplied hccl_buffsize_mb config key rejected when enable_mla=True!
    with pytest.raises(_COLLECTIVES.MegaKernelCollectiveError) as exc_cfg_mb:
        _run_case(cfg_extra={"enable_mla": True, "hccl_buffsize_mb": 256})
    assert "hccl_buffsize_mb config key is unsupported" in str(exc_cfg_mb.value.__cause__)

    # 3. Full reviewed MLA manifest + header passes and defaults mla_require_sync_status=True!
    good_mla_layer_entry = {
        "model_shared_intermediate": 2048,
        "expert_shard_digests": mla_exp,
        "tp_shard_digests": mla_tp_digests,
        "observed_replicated_digest": mla_rep_digest,
    }
    good_mla_manifest = {
        "mla_protocol": _ABI.MLA_PROTOCOL,
        "mla_generated_header_sha256": mla_header_sha,
        "mla_layers": {"3": good_mla_layer_entry},
    }
    ids_ok, runner_ok = _run_case(
        cfg_extra={
            "enable_mla": True,
            "mla_generated_header_path": str(mla_header),
            "require_reviewed_mla_manifest": True,
        },
        manifest_extra=good_mla_manifest,
    )
    assert ids_ok == [0, 3]
    assert runner_ok._megakernel_graph_controller.mla_require_sync_status is True

    # 3b. MLA-R03 + R05 in bootstrap: BF16 MLA fails under HCCL_BUFFSIZE=128 (>= 136 MiB) and passes under 136 MiB!
    monkeypatch.setenv("HCCL_BUFFSIZE", "128")
    with pytest.raises(_COLLECTIVES.MegaKernelCollectiveError) as exc_bf16_128:
        _run_case(
            cfg_extra={"enable_mla": True, "mla_generated_header_path": str(mla_header)},
            manifest_extra=good_mla_manifest,
        )
    assert "HCCL_BUFFSIZE >= 136 MiB" in str(exc_bf16_128.value.__cause__)
    monkeypatch.setenv("HCCL_BUFFSIZE", "136")
    ids_136, _ = _run_case(
        cfg_extra={"enable_mla": True, "mla_generated_header_path": str(mla_header)},
        manifest_extra=good_mla_manifest,
    )
    assert ids_136 == [0, 3]
    # Cross-rank HCCL_BUFFSIZE divergence caught by digest_agreement!
    with pytest.raises(_COLLECTIVES.MegaKernelCollectiveError, match="MC2 MLA HCCL window budget differs across ranks"):
        _run_case(
            cfg_extra={"enable_mla": True, "mla_generated_header_path": str(mla_header)},
            manifest_extra=good_mla_manifest,
            corrupt_budget_digest=True,
        )
    monkeypatch.delenv("HCCL_BUFFSIZE", raising=False)

    # 4. Explicit opt-out sets mla_require_sync_status=False
    _, runner_optout = _run_case(
        cfg_extra={
            "enable_mla": True,
            "mla_generated_header_path": str(mla_header),
            "mla_require_sync_status": False,
            "require_reviewed_mla_manifest": True,
        },
        manifest_extra=good_mla_manifest,
    )
    assert runner_optout._megakernel_graph_controller.mla_require_sync_status is False

    # 5. Stale MLA header hash rejected
    with pytest.raises(_COLLECTIVES.MegaKernelCollectiveError) as exc_hdr:
        _run_case(
            cfg_extra={"enable_mla": True, "mla_generated_header_path": str(mla_header)},
            manifest_extra={**good_mla_manifest, "mla_generated_header_sha256": "0" * 64},
        )
    assert "MLA generated header differs" in str(exc_hdr.value.__cause__)

    # 6. Wrong mla_protocol rejected
    with pytest.raises(_COLLECTIVES.MegaKernelCollectiveError) as exc_proto:
        _run_case(
            cfg_extra={"enable_mla": True, "mla_generated_header_path": str(mla_header)},
            manifest_extra={**good_mla_manifest, "mla_protocol": "wrong-protocol"},
        )
    assert "mla_protocol" in str(exc_proto.value.__cause__)

    # 7. Missing MLA layer in manifest["mla_layers"] rejected
    with pytest.raises(_COLLECTIVES.MegaKernelCollectiveError) as exc_miss:
        _run_case(
            cfg_extra={"enable_mla": True, "mla_generated_header_path": str(mla_header)},
            manifest_extra={**good_mla_manifest, "mla_layers": {"3": good_mla_layer_entry, "7": {}}},
        )
    assert "mla_layers must cover" in str(exc_miss.value.__cause__)

    # 8. Corrupted local expert_shard_digests rejected
    bad_exp = list(mla_exp)
    bad_exp[rank] = "e" * 64
    with pytest.raises(_COLLECTIVES.MegaKernelCollectiveError) as exc_exp:
        _run_case(
            cfg_extra={"enable_mla": True, "mla_generated_header_path": str(mla_header)},
            manifest_extra={
                **good_mla_manifest,
                "mla_layers": {"3": {**good_mla_layer_entry, "expert_shard_digests": bad_exp}},
            },
        )
    assert "local expert shard disagrees" in str(exc_exp.value.__cause__)

    # 9. Corrupted local tp_shard_digests rejected
    bad_tp = list(mla_tp_digests)
    bad_tp[tp_rank] = "c" * 64
    with pytest.raises(_COLLECTIVES.MegaKernelCollectiveError) as exc_tp:
        _run_case(
            cfg_extra={"enable_mla": True, "mla_generated_header_path": str(mla_header)},
            manifest_extra={
                **good_mla_manifest,
                "mla_layers": {"3": {**good_mla_layer_entry, "tp_shard_digests": bad_tp}},
            },
        )
    assert "local TP shard disagrees" in str(exc_tp.value.__cause__)

    # 9b. MLA-R08: require_reviewed_mla_manifest=True strictly requires tp_shard_digests & observed_replicated_digest,
    # and malformed non-string observed_replicated_digest is ALWAYS rejected!
    entry_no_tp = {k: v for k, v in good_mla_layer_entry.items() if k != "tp_shard_digests"}
    with pytest.raises(_COLLECTIVES.MegaKernelCollectiveError) as exc_no_tp:
        _run_case(
            cfg_extra={
                "enable_mla": True,
                "mla_generated_header_path": str(mla_header),
                "require_reviewed_mla_manifest": True,
            },
            manifest_extra={**good_mla_manifest, "mla_layers": {"3": entry_no_tp}},
        )
    assert "missing required tp_shard_digests" in str(exc_no_tp.value.__cause__)

    entry_no_rep = {k: v for k, v in good_mla_layer_entry.items() if k != "observed_replicated_digest"}
    with pytest.raises(_COLLECTIVES.MegaKernelCollectiveError) as exc_no_rep:
        _run_case(
            cfg_extra={
                "enable_mla": True,
                "mla_generated_header_path": str(mla_header),
                "require_reviewed_mla_manifest": True,
            },
            manifest_extra={**good_mla_manifest, "mla_layers": {"3": entry_no_rep}},
        )
    assert "missing required observed_replicated_digest" in str(exc_no_rep.value.__cause__)

    with pytest.raises(_COLLECTIVES.MegaKernelCollectiveError) as exc_bad_rep_type:
        _run_case(
            cfg_extra={"enable_mla": True, "mla_generated_header_path": str(mla_header)},
            manifest_extra={
                **good_mla_manifest,
                "mla_layers": {"3": {**good_mla_layer_entry, "observed_replicated_digest": 12345}},
            },
        )
    assert "must be a lowercase SHA-256 hex string" in str(exc_bad_rep_type.value.__cause__)

    with pytest.raises(_COLLECTIVES.MegaKernelCollectiveError) as exc_wrong_rep:
        _run_case(
            cfg_extra={
                "enable_mla": True,
                "mla_generated_header_path": str(mla_header),
                "require_reviewed_mla_manifest": True,
            },
            manifest_extra={
                **good_mla_manifest,
                "mla_layers": {"3": {**good_mla_layer_entry, "observed_replicated_digest": "d" * 64}},
            },
        )
    assert "replicated weights differ from manifest digest" in str(exc_wrong_rep.value.__cause__)

    # 10. Swapped / mismatched TP shard across DP replicas rejected!
    with pytest.raises(RuntimeError, match="MLA TP-shard weights disagree across DP replicas"):
        _run_case(
            cfg_extra={"enable_mla": True, "mla_generated_header_path": str(mla_header)},
            manifest_extra=good_mla_manifest,
            corrupt_dp1_tp_digest=True,
        )

    # 11. MLA-R04: Real loader rejects legacy 15-attr Meta extension (with NO supports_tp_world_size / max_int_attrs)
    # under DP > 1, AND accepts real reference 16-attr Meta extension!
    def _legacy_15_meta_op(inputs, outputs, int_attrs, float_attrs, *rest):
        del inputs, float_attrs, rest
        if len(int_attrs) != 15:
            raise RuntimeError("expected 15 integer attributes")
        return outputs

    legacy_mod = types.ModuleType("legacy_mla_ext")
    legacy_mod.prepare_megakernel_mhc_mla_moe = lambda *a, **k: None  # type: ignore[attr-defined]
    legacy_mod.megakernel_mhc_mla_moe_out = _legacy_15_meta_op  # type: ignore[attr-defined]
    with pytest.raises(_COLLECTIVES.MegaKernelCollectiveError) as exc_ext:
        _run_case(
            cfg_extra={"enable_mla": True, "mla_generated_header_path": str(mla_header)},
            manifest_extra=good_mla_manifest,
            real_mla_loader_module=legacy_mod,
        )
    assert "16-int attr ABI" in str(exc_ext.value.__cause__)

    def _ref_16_meta_op(inputs, outputs, int_attrs, float_attrs, *rest):
        del inputs, float_attrs, rest
        if len(int_attrs) not in (15, 16):
            raise RuntimeError("expected 15 or 16 integer attributes")
        return outputs

    ref_mod = types.ModuleType("ref_mla_ext")
    ref_mod.prepare_megakernel_mhc_mla_moe = lambda *a, **k: None  # type: ignore[attr-defined]
    ref_mod.megakernel_mhc_mla_moe_out = _ref_16_meta_op  # type: ignore[attr-defined]
    ids_ref, _ = _run_case(
        cfg_extra={"enable_mla": True, "mla_generated_header_path": str(mla_header)},
        manifest_extra=good_mla_manifest,
        real_mla_loader_module=ref_mod,
    )
    assert ids_ref == [0, 3]


def test_mla_r01_r02_r07_r09_shared_cap_2col_sparse_and_nonfinite_eps():
    """MLA-R01/R02/R07/R09: Shared-group cap parity, 2-col tail col-1 guard, pre-vote sparse, NaN/Inf eps."""
    UnsupportedDecode = _ADAPTER.UnsupportedDecode
    WeightContractError = _WEIGHTS.WeightContractError
    dev = torch.device("cpu")
    pool = _SESSION.SharedStepBufferPool(dev)
    cfg = _MLA_SESSION.MlaSessionConfig(
        tp_group_name="tp",
        ep_group_name="ep",
        tp_algorithm="ring",
        ep_algorithm="a2a",
        ep_rank=0,
        ep_world=2,
        compute_device=dev,
        tp_world=1,
    )
    kv = torch.zeros((4, 16, 512), dtype=torch.bfloat16)
    ik = torch.zeros((4, 16, 128), dtype=torch.bfloat16)
    raw_tail_cap4 = torch.zeros((4 * 8 * 256,), dtype=torch.float32)
    tail_cap4 = torch.as_strided(raw_tail_cap4, size=(4, 4, 256), stride=(8 * 256, 256, 1))
    tail_cap8 = torch.zeros((4, 8, 256), dtype=torch.float32)

    # 1. MLA-R01: Shared metadata group with differing live/bound tail_ring_cap rejected in BOTH directions!
    for cap_a, cap_b in ((4, 8), (8, 4), (4, 4)):
        t_a = tail_cap4 if cap_a == 4 else tail_cap8
        t_b = tail_cap4 if cap_b == 4 else tail_cap8
        l3 = _make_readiness_mla_layer(
            layer_idx=3, kv_cache_container=[kv], idx_k_cache_container=[ik], idx_tail_cache_container=[t_a]
        )
        l7 = _make_readiness_mla_layer(
            layer_idx=7, kv_cache_container=[kv], idx_k_cache_container=[ik], idx_tail_cache_container=[t_b]
        )
        s3 = _MLA_SESSION.MegaKernelMlaTorchSession(
            cfg, layer_idx=3, layer_ordinal=0, static_weights={}, buffer_pool=pool, op=lambda *a: None, prepare_fn=None
        )
        s7 = _MLA_SESSION.MegaKernelMlaTorchSession(
            cfg, layer_idx=7, layer_ordinal=1, static_weights={}, buffer_pool=pool, op=lambda *a: None, prepare_fn=None
        )
        shared_bufs = _MLA_SESSION.MlaMetadataGroupBuffers.allocate(
            4, max_kv_blocks=8, max_idx_blocks=8, tail_bt_cols=2, device=dev
        )
        stream = types.SimpleNamespace(npu_stream=401)
        b3 = s3.ensure_geometry(
            4,
            stream,
            kv_cache=kv,
            idx_k_cache=ik,
            idx_tail_cache=t_a,
            max_kv_blocks=8,
            max_idx_blocks=8,
            shared_meta_bufs=shared_bufs,
        )
        b7 = s7.ensure_geometry(
            4,
            stream,
            kv_cache=kv,
            idx_k_cache=ik,
            idx_tail_cache=t_b,
            max_kv_blocks=8,
            max_idx_blocks=8,
            shared_meta_bufs=shared_bufs,
        )
        # Both layers share IDENTICAL metadata objects (exact vLLM shared-metadata-group pattern)
        base_meta = _make_mla_attn_metadata(l3, rows=4, tail_bs=cap_a)
        shared_attn_meta = {
            **base_meta,
            l7.self_attn.mla_attn.mla_attn.prefix: base_meta[l3.self_attn.mla_attn.mla_attn.prefix],
            l7.self_attn.indexer.k_cache.prefix: base_meta[l3.self_attn.indexer.k_cache.prefix],
            l7.self_attn.indexer.tail_cache.prefix: base_meta[l3.self_attn.indexer.tail_cache.prefix],
        }
        plan = _GRAPH.FullGraphPlan(
            desc=f"d_r01_{cap_a}_{cap_b}",
            padded_rows=4,
            tokens_per_req=1,
            padded_tokens=4,
            stream_ptr=401,
            bucket_key=(4, 401),
            bucket=b3.bucket,
            layer_bindings={3: b3, 7: b7},
            conv_slots_i64=torch.zeros(4, dtype=torch.int64),
            rec_init_slots_i64=torch.zeros(4, dtype=torch.int64),
            conv_offsets_i64=None,
            spec_rec_slots_i64=None,
            mla_layers=[
                (l3, types.SimpleNamespace(session=s3, validate_static_once=lambda _l: None)),
                (l7, types.SimpleNamespace(session=s7, validate_static_once=lambda _l: None)),
            ],
            mla_live_ptrs={
                3: (int(kv.data_ptr()), int(ik.data_ptr()), int(t_a.data_ptr())),
                7: (int(kv.data_ptr()), int(ik.data_ptr()), int(t_b.data_ptr())),
            },
            layer_mla_meta_groups={3: 0, 7: 0},
            mla_meta_groups={0: shared_bufs},
        )
        ctrl = _GRAPH.MegaKernelGraphController(
            runner=types.SimpleNamespace(),
            gate=types.SimpleNamespace(),
            coordinator=None,
            pool=pool,
            layer_entries=[],
            abi=types.SimpleNamespace(max_rows_per_source=64, max_total_rows=64),
            world=1,
            control_device=dev,
            control_group="ctrl",
            manager_cls=type(
                f"_MgrR01_{cap_a}_{cap_b}", (), {"capture": lambda *a: None, "run_fullgraph": lambda *a: None}
            ),
        )
        pos4 = torch.arange(4, dtype=torch.int32)
        if cap_a != cap_b:
            with pytest.raises(UnsupportedDecode, match="disagrees with live/bound"):
                ctrl._preflight_mla_layers(plan, shared_attn_meta, pos4, actual_rows=4)
        else:
            res = ctrl._preflight_mla_layers(plan, shared_attn_meta, pos4, actual_rows=4)
            assert len(res) == 2

    # 2. MLA-R02: 2-col idx_tail_block_table NEVER bypasses logical tail_ring_cap on shared OR non-shared bindings!
    sess_r02 = _MLA_SESSION.MegaKernelMlaTorchSession(
        cfg, layer_idx=3, layer_ordinal=0, static_weights={}, buffer_pool=pool, op=lambda *a: None, prepare_fn=None
    )
    stream_r02 = types.SimpleNamespace(npu_stream=402)
    for use_shared in (True, False):
        sbuf = (
            _MLA_SESSION.MlaMetadataGroupBuffers.allocate(
                4, max_kv_blocks=8, max_idx_blocks=8, tail_bt_cols=2, device=dev
            )
            if use_shared
            else None
        )
        b_r02 = sess_r02.ensure_geometry(
            4,
            stream_r02,
            kv_cache=kv,
            idx_k_cache=ik,
            idx_tail_cache=tail_cap4,
            max_kv_blocks=8,
            max_idx_blocks=8,
            tail_bt_cols=2,
            shared_meta_bufs=sbuf,
        )
        assert b_r02.tail_ring_cap == 4 and b_r02.tail_page_rows == 8
        for forged_col1 in (3, 4, 8):
            two_col = torch.tensor([[10, forged_col1], [11, forged_col1], [12, forged_col1]], dtype=torch.int32)
            sess_r02.stage_step_metadata(
                b_r02,
                active_rows=3,
                block_table=torch.ones((3, 4), dtype=torch.int32),
                slot_mapping=torch.arange(3, dtype=torch.int64),
                seq_lens=torch.full((3,), 16, dtype=torch.int32),
                positions=torch.full((3,), 15, dtype=torch.int32),
                idx_block_table=torch.ones((3, 4), dtype=torch.int32),
                idx_slot_mapping=torch.arange(3, dtype=torch.int64),
                idx_tail_slot_mapping=torch.arange(3, dtype=torch.int64),
                idx_tail_block_table=two_col,
                tail_ring_cap=4,
            )
            assert b_r02.idx_tail_block_table_buf[:3, 0].tolist() == [10, 11, 12]
            assert b_r02.idx_tail_block_table_buf[:3, 1].tolist() == [4, 4, 4]
            assert b_r02.idx_tail_block_table_buf[3].tolist() == [-1, -1]

    # 3. MLA-R07: Sparse coordinate / bad-dtype runtime metadata rejected in preflight BEFORE collective vote,
    # and mid-staging failure marks last_active_rows=-1 so subsequent valid staging cleanly recovers!
    l_r07 = _make_readiness_mla_layer(
        layer_idx=3, kv_cache_container=[kv], idx_k_cache_container=[ik], idx_tail_cache_container=[tail_cap4]
    )
    sparse_meta = _make_mla_attn_metadata(l_r07, rows=4, tail_bs=4)
    sparse_meta[l_r07.self_attn.indexer.k_cache.prefix].block_table = torch.ones((4, 4), dtype=torch.int32).to_sparse()
    with pytest.raises(UnsupportedDecode, match="dense strided int32/int64"):
        _ADAPTER.extract_mla_step_metadata(l_r07, sparse_meta, torch.arange(4, dtype=torch.int32), actual_rows=4)

    float_meta = _make_mla_attn_metadata(l_r07, rows=4, tail_bs=4)
    float_meta[l_r07.self_attn.mla_attn.mla_attn.prefix].seq_lens = torch.full((4,), 32.0, dtype=torch.float32)
    with pytest.raises(UnsupportedDecode, match="dense strided int32/int64"):
        _ADAPTER.extract_mla_step_metadata(l_r07, float_meta, torch.arange(4, dtype=torch.int32), actual_rows=4)

    # Mid-staging fault resets shared.last_active_rows=-1 and next valid staging restores clean inactive tails!
    sbuf_rec = _MLA_SESSION.MlaMetadataGroupBuffers.allocate(
        4, max_kv_blocks=8, max_idx_blocks=8, tail_bt_cols=2, device=dev
    )
    b_rec = sess_r02.ensure_geometry(
        4,
        stream_r02,
        kv_cache=kv,
        idx_k_cache=ik,
        idx_tail_cache=tail_cap4,
        max_kv_blocks=8,
        max_idx_blocks=8,
        tail_bt_cols=2,
        shared_meta_bufs=sbuf_rec,
    )
    with pytest.raises(NotImplementedError):
        sess_r02.stage_step_metadata(
            b_rec,
            active_rows=3,
            block_table=torch.ones((3, 4), dtype=torch.int32),
            slot_mapping=torch.arange(3, dtype=torch.int64),
            seq_lens=torch.full((3,), 16, dtype=torch.int32),
            positions=torch.full((3,), 15, dtype=torch.int32),
            idx_block_table=torch.ones((3, 4), dtype=torch.int32).to_sparse(),
            idx_slot_mapping=torch.arange(3, dtype=torch.int64),
            idx_tail_slot_mapping=torch.arange(3, dtype=torch.int64),
            idx_tail_block_table=torch.ones((3, 1), dtype=torch.int32),
            tail_ring_cap=4,
        )
    assert sbuf_rec.last_active_rows == -1
    sess_r02.stage_step_metadata(
        b_rec,
        active_rows=1,
        block_table=torch.full((1, 2), 7, dtype=torch.int32),
        slot_mapping=torch.tensor([5], dtype=torch.int64),
        seq_lens=torch.tensor([12], dtype=torch.int32),
        positions=torch.tensor([11], dtype=torch.int32),
        idx_block_table=torch.full((1, 2), 9, dtype=torch.int32),
        idx_slot_mapping=torch.tensor([6], dtype=torch.int64),
        idx_tail_slot_mapping=torch.tensor([7], dtype=torch.int64),
        idx_tail_block_table=torch.tensor([[8]], dtype=torch.int32),
        tail_ring_cap=4,
    )
    assert b_rec.row_valid_buf.tolist() == [1, 0, 0, 0]
    assert torch.all(b_rec.block_table_buf[1:] == -1)
    assert torch.all(b_rec.idx_block_table_buf[1:] == -1)
    assert torch.all(b_rec.idx_tail_block_table_buf[1:] == -1)

    # 4. MLA-R09: NaN, +/-Inf (incl. inf vs inf), bool, and > tol rejected across ALL 4 epsilon checks!
    _ABI.check_eps_close(1e-6 + 5e-13, 1e-6, label="ok")
    for bad_a, bad_b in (
        (float("nan"), 1e-6),
        (1e-6, float("nan")),
        (float("nan"), float("nan")),
        (float("inf"), float("inf")),
        (float("-inf"), float("-inf")),
        (float("inf"), 1e-6),
        (True, 1.0),
        (1e-6 + 2e-12, 1e-6),
    ):
        with pytest.raises(ValueError):
            _ABI.check_eps_close(bad_a, bad_b, label="test_eps")

    for bad_eps in (float("nan"), float("inf"), float("-inf")):
        l_bad_eps = _make_readiness_mla_layer(rms_norm_eps=1e-6, k_norm_eps=bad_eps, ep_world=16, tp_size=8)
        with pytest.raises(WeightContractError, match=r"indexer\.k_norm\.eps"):
            _WEIGHTS.map_mla_static_weights(l_bad_eps, ep_rank=0, ep_world=16, expert_postprocessed=True)
        with pytest.raises(ValueError, match=r"indexer\.k_norm\.eps"):
            _BOOTSTRAP._build_mla_session_config(
                l_bad_eps, tp_name="tp", ep_name="ep", tp_alg="r", ep_alg="a", ep_rank=0, ep_world=16, device="cpu"
            )
        backend_r09 = _ADAPTER.MegaKernelMlaBackend(sess_r02, {})
        with pytest.raises(UnsupportedDecode, match=r"indexer\.k_norm\.eps"):
            backend_r09.validate_static(l_bad_eps)


def test_mla_r04_real_loader_abi_probe_r11_plan_flag_and_r13_dp1_dedup(tmp_path: Path, monkeypatch):
    """MLA-R04 + R11 + R13: Real load_torch_mla_extension probe matrix, precomputed plan sync flag, DP1 hash dedup."""
    # 1. MLA-R04: Test REAL load_torch_mla_extension(load_module=False) across all 6 extension variants!
    monkeypatch.setattr(_MLA_SESSION, "_MLA_EXTENSION_SUPPORTS_TP_WORLD_SIZE", True)
    monkeypatch.setattr(_MLA_SESSION, "_MLA_EXTENSION_CAPABILITY_DECLARED", False)
    ext_key = "cann_ops_transformer_custom.ops.megakernel.megakernel_mhc_mla_moe.megakernel_mhc_mla_moe"

    def _run_probe(mod: types.ModuleType) -> tuple[bool, bool]:
        fake_ops_ns = types.SimpleNamespace(
            megakernel_mhc_mla_moe_out=getattr(mod, "megakernel_mhc_mla_moe_out", lambda *a: None)
        )
        with (
            patch.dict(sys.modules, {ext_key: mod}),
            patch.object(torch.ops, "cann_ops_transformer", fake_ops_ns, create=True),
        ):
            _MLA_SESSION.load_torch_mla_extension(load_module=False)
        return _MLA_SESSION.mla_extension_supports_tp_world_size(), _MLA_SESSION.mla_extension_capability_declared()

    m_decl_false = types.ModuleType("m1")
    m_decl_false.supports_tp_world_size = lambda: False  # type: ignore[attr-defined]
    assert _run_probe(m_decl_false) == (False, True)

    m_decl_true = types.ModuleType("m2")
    m_decl_true.supports_tp_world_size = lambda: True  # type: ignore[attr-defined]
    assert _run_probe(m_decl_true) == (True, True)

    m_max15 = types.ModuleType("m3")
    m_max15.max_int_attrs = 15  # type: ignore[attr-defined]
    assert _run_probe(m_max15) == (False, True)

    m_max16 = types.ModuleType("m4")
    m_max16.max_int_attrs = 16  # type: ignore[attr-defined]
    assert _run_probe(m_max16) == (True, True)

    # Current reference extension (NO supports_tp_world_size / max_int_attrs, 15|16 Meta kernel) -> (True, True)!
    m_ref_meta = types.ModuleType("m5")

    def _op_ref(inputs, outputs, int_attrs, float_attrs, *rest):
        del inputs, float_attrs, rest
        if len(int_attrs) not in (15, 16):
            raise RuntimeError("expected 15 or 16 integer attributes")
        return outputs

    m_ref_meta.megakernel_mhc_mla_moe_out = _op_ref  # type: ignore[attr-defined]
    assert _run_probe(m_ref_meta) == (True, True)

    # Legacy 15-attr extension (NO capability attrs, 15-only Meta kernel) -> (False, True)!
    m_old_meta = types.ModuleType("m6")

    def _op_old(inputs, outputs, int_attrs, float_attrs, *rest):
        del inputs, float_attrs, rest
        if len(int_attrs) != 15:
            raise RuntimeError("expected 15 integer attributes")
        return outputs

    m_old_meta.megakernel_mhc_mla_moe_out = _op_old  # type: ignore[attr-defined]
    assert _run_probe(m_old_meta) == (False, True)

    # Unknown extension (no capability attrs, no Meta kernel / blind passthrough) -> FAILS CLOSED (False, False)!
    m_no_meta = types.ModuleType("m7")
    m_no_meta.megakernel_mhc_mla_moe_out = lambda *a: (_ for _ in ()).throw(NotImplementedError("no Meta"))  # type: ignore[attr-defined]
    assert _run_probe(m_no_meta) == (False, False)

    m_blind = types.ModuleType("m8")
    m_blind.megakernel_mhc_mla_moe_out = lambda inputs, outputs, *rest: outputs  # type: ignore[attr-defined]
    assert _run_probe(m_blind) == (False, False)

    # Also verify primary lightning_glm_mla_moe (ops.glm) loading & capability probe path.
    lk_key = "cann_ops_transformer_custom.ops.glm.lightning_glm_mla_moe.lightning_glm_mla_moe"
    m_lk = types.ModuleType("m_lk")
    lk_prepare = lambda *a, **k: None
    m_lk.prepare_lightning_glm_mla_moe = lk_prepare  # type: ignore[attr-defined]
    m_lk.lightning_glm_mla_moe_out = _op_ref  # type: ignore[attr-defined]
    lk_ops_ns = types.SimpleNamespace(lightning_glm_mla_moe_out=_op_ref)
    with (
        patch.dict(sys.modules, {lk_key: m_lk}),
        patch.object(torch.ops, "cann_ops_transformer", lk_ops_ns, create=True),
    ):
        got_op, got_prep = _MLA_SESSION.load_torch_mla_extension(load_module=False)
    assert got_op is _op_ref
    assert got_prep is lk_prepare
    assert (_MLA_SESSION.mla_extension_supports_tp_world_size(), _MLA_SESSION.mla_extension_capability_declared()) == (
        True,
        True,
    )

    # 2. MLA-R11: prepare_capture_plan precomputes requires_sync_mla_status=False on KDA-only plans,
    # and hot-path preflight reads the precomputed boolean without calling _plan_requires_sync_mla_status!
    dev = torch.device("cpu")
    pool = _SESSION.SharedStepBufferPool(dev)
    kda_layer = _make_fake_kda_layer(layer_idx=0, ep_rank=0, ep_world=16, tp_rank=0, tp_size=16)
    kda_layer.self_attn.kv_cache = [
        torch.zeros((4, 3, 384), dtype=torch.bfloat16),
        torch.zeros((4, 1, 128, 128), dtype=torch.float32),
    ]
    real_bucket = pool.get_or_create_bucket(4, 501)
    kda_slab = torch.zeros(4, dtype=torch.int32)
    fake_kda_binding = types.SimpleNamespace(
        bucket=real_bucket,
        outputs=[None] * 38,
        status_slab_slice=kda_slab,
        status_slab_owner=kda_slab,
        direct_live_ssm=False,
        bank=None,
    )
    fake_kda_sess = types.SimpleNamespace(
        ensure_geometry=lambda *a, **k: fake_kda_binding,
        config=types.SimpleNamespace(enable_mhc=True),
        heads_per_shard=1,
    )
    fake_kda_backend = types.SimpleNamespace(session=fake_kda_sess, validate_static_once=lambda _l: None)
    kda_runner = types.SimpleNamespace(
        device=dev,
        model_state=types.SimpleNamespace(attn_metadata={}),
        input_batch=types.SimpleNamespace(
            block_table=types.SimpleNamespace(
                slot_mappings={0: torch.zeros(4, dtype=torch.int64)},
            ),
            positions=torch.arange(4, dtype=torch.int32),
        ),
    )
    ctrl_kda = _GRAPH.MegaKernelGraphController(
        runner=kda_runner,
        gate=types.SimpleNamespace(),
        coordinator=None,
        pool=pool,
        layer_entries=[(kda_layer, fake_kda_backend)],
        abi=types.SimpleNamespace(max_rows_per_source=64, max_total_rows=1024),
        world=16,
        control_device=dev,
        control_group="ctrl",
        dp_size=2,
        manager_cls=type("_MgrR11", (), {"capture": lambda *a: None, "run_fullgraph": lambda *a: None}),
        direct_live_ssm=False,
        fast_full_graph_replay=True,
        dp_async_status_check=True,
        mla_require_sync_status=True,
    )
    fake_npu = types.SimpleNamespace(current_stream=lambda _d: types.SimpleNamespace(npu_stream=501))

    def _pass_or_raise(err, *a, **k):
        if err is not None:
            raise err

    with (
        patch.object(torch, "npu", fake_npu, create=True),
        patch.object(ctrl_kda, "is_desc_eligible", return_value=(True, 4, 1, "")),
        patch.object(ctrl_kda, "_validate_capture_layers", lambda *a, **k: None),
        patch.object(_GRAPH, "agree_preflight", return_value=True),
        patch.object(_GRAPH.dist, "all_reduce", lambda *a, **k: None),
        patch.object(_GRAPH, "agree_or_abort", side_effect=_pass_or_raise),
        patch.object(pool, "pin_geometry", lambda _k: None),
    ):
        kda_plan = ctrl_kda.prepare_capture_plan("d_kda_only", types.SimpleNamespace(npu_stream=501))
    assert kda_plan is not None
    assert kda_plan.requires_sync_mla_status is False
    assert kda_plan.mla_layers == []
    # Steady-state KDA-only preflight reads precomputed False directly (never invokes _plan_requires_sync_mla_status!)
    kda_plan.direct_live_ssm = True
    kda_plan.verified_once = True
    kda_plan.active_preflight_verified_once = True
    ctrl_kda._plans["d_kda_only"] = kda_plan
    with patch.object(
        ctrl_kda,
        "_plan_requires_sync_mla_status",
        side_effect=AssertionError("hot path must read precomputed plan.requires_sync_mla_status"),
    ):
        ok_kda, need_sync_kda, _, err_kda = ctrl_kda.prepare_dp_unified_preflight(
            "d_kda_only", types.SimpleNamespace(local_dummy=True, dp_local_pure=False, execution_mode="full_graph")
        )
    assert ok_kda is True and need_sync_kda is False and err_kda is None

    # 3. MLA-R13: DP1+TP16+EP16 without tp_shard_digests validates variant ONCE/layer & skips MLA TP-shard SHA-256!
    monkeypatch.delenv("HCCL_BUFFSIZE", raising=False)
    world, tp_size = 16, 16
    kda_hdr = tmp_path / "r13_kda.h"
    kda_hdr.write_text("// r13 kda\n", encoding="utf-8")
    kda_hdr_sha = hashlib.sha256(kda_hdr.read_bytes()).hexdigest()
    mla_layer_dp1 = _make_readiness_mla_layer(layer_idx=3, ep_rank=0, ep_world=16, tp_rank=0, tp_size=16)
    kda_w = _WEIGHTS.map_static_weights(kda_layer, ep_rank=0, ep_world=16, allow_nz=False, expert_postprocessed=True)
    kda_exp = ["0" * 64] * world
    kda_exp[0] = _ABI.expert_bank_digest(kda_w)
    kda_head = ["1" * 64] * tp_size
    kda_head[0] = _ABI.tensor_sha256(
        [(n, kda_w[n]) for n in _ABI.MODEL_FIELDS if n in _ABI.HEAD_FIELDS and kda_w.get(n) is not None]
    ).hex()
    shared_digest = _ABI.tensor_sha256(
        [(n, kda_w[n]) for n in _ABI.MODEL_FIELDS if n in _ABI.SHARED_FIELDS and kda_w.get(n) is not None]
    ).hex()
    mpath = tmp_path / "r13_manifest.json"
    mpath.write_text(
        json.dumps(
            {
                "schema": "megakernel.model_manifest.v1",
                "protocol": _ABI.NATIVE_SHARED_PROTOCOL,
                "generated_header_sha256": kda_hdr_sha,
                "max_rows_per_source": 64,
                "max_total_rows": 1024,
                "model_digest": "f" * 64,
                "layers": {
                    "0": {
                        "attrs": _MANIFEST.model_attributes(kda_layer, world, stage_limit=28, tp_size=tp_size),
                        "expert_shard_digests": kda_exp,
                        "head_shard_digests": kda_head,
                        "shared_shard_digests": [shared_digest] * tp_size,
                        "model_shared_intermediate": 2048,
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    cpath = tmp_path / "r13_cfg.json"
    cpath.write_text(
        json.dumps(
            {
                "reviewed_generated_header": True,
                "expert_postprocessed": True,
                "weights_and_groups_static_for_process": True,
                "generated_header_path": str(kda_hdr),
                "manifest_path": str(mpath),
                "opapi_path": str(kda_hdr),
                "tp_algorithm": "AllReduce=ring",
                "ep_algorithm": "AlltoAll=alltoall",
                "enable_mla": True,
            }
        ),
        encoding="utf-8",
    )
    variant_calls = 0
    tp_sha_calls = 0
    real_validate_variant = _ABI.validate_mla_dtype_variant
    real_tensor_sha = _ABI.tensor_sha256

    def _spy_variant(weights):
        nonlocal variant_calls
        variant_calls += 1
        return real_validate_variant(weights)

    def _spy_sha(items):
        nonlocal tp_sha_calls
        names = {n for n, _ in items}
        if names and names.issubset(set(_ABI.MLA_TP_SHARDED_FIELDS)):
            tp_sha_calls += 1
        return real_tensor_sha(items)

    class _R13Runner:
        _megakernel_sessions: list[Any]

        def prepare_inputs(self, scheduler_output, batch_req_state, batch_desc, num_active_loras=0):
            return None

        def execute_model(self, scheduler_output, dummy_run=False, is_profile=False):
            return None

    r13_runner = _R13Runner()
    r13_runner.model = types.SimpleNamespace()
    r13_runner.dp_size = 1
    r13_runner.vllm_config = types.SimpleNamespace(
        model_config=types.SimpleNamespace(enforce_eager=False),
        compilation_config=types.SimpleNamespace(cudagraph_mode=types.SimpleNamespace(name="FULL_DECODE_ONLY")),
    )
    tp_partition = [list(range(world))]
    group_ranks = {"pp_dev": [0], "tp_dev": list(range(world)), "ep_dev": list(range(world))}
    created: list[str] = []

    def _r13_new_group(ranks=None, backend=None, **kw):
        del kw
        gid = f"r13_{len(created)}_{backend}"
        created.append(gid)
        group_ranks[gid] = list(ranks)
        return gid

    def _r13_gather(out_list, obj, group=None):
        del group
        if isinstance(obj, dict) and {"rank", "error", "topo"}.issubset(obj):
            for r in range(world):
                out_list[r] = {**obj, "rank": r, "topo": (1, tp_size, 0, r, tp_partition)}
        else:
            for r in range(world):
                out_list[r] = obj

    def _r13_reduce(tensor, op=None, group=None):
        del op
        if group in group_ranks:
            tensor.mul_(len(group_ranks[group]))

    fake_ps = types.ModuleType("vllm.distributed.parallel_state")
    fake_ps.get_pp_group = lambda: types.SimpleNamespace(world_size=1, device_group="pp_dev")  # type: ignore[attr-defined]
    fake_ps.get_tp_group = lambda: types.SimpleNamespace(world_size=tp_size, rank_in_group=0, device_group="tp_dev")  # type: ignore[attr-defined]
    fake_ps.get_ep_group = lambda: types.SimpleNamespace(world_size=world, rank_in_group=0, device_group="ep_dev")  # type: ignore[attr-defined]
    fake_vllm = types.ModuleType("vllm")
    fake_dist = types.ModuleType("vllm.distributed")
    fake_dist.parallel_state = fake_ps  # type: ignore[attr-defined]
    fake_vllm.distributed = fake_dist  # type: ignore[attr-defined]
    fake_ascend_cfg = types.ModuleType("vllm_ascend.ascend_config")
    fake_ascend_cfg.get_ascend_config = lambda: types.SimpleNamespace(  # type: ignore[attr-defined]
        enable_shared_expert_dp=False, finegrained_tp_config=None, enable_force_eplb=False
    )
    real_device = torch.device
    monkeypatch.setattr(_BOOTSTRAP.dist, "all_gather", _gather_identical_shared_shards)
    _BOOTSTRAP.install_runner_hooks(_R13Runner)
    try:
        with contextlib.ExitStack() as stack:
            stack.enter_context(
                patch.dict(
                    sys.modules,
                    {
                        **_pkg_stubs(_MODS),
                        "vllm": fake_vllm,
                        "vllm.distributed": fake_dist,
                        "vllm.distributed.parallel_state": fake_ps,
                        "vllm_ascend.ascend_config": fake_ascend_cfg,
                    },
                )
            )
            stack.enter_context(
                patch.object(
                    torch,
                    "npu",
                    types.SimpleNamespace(current_device=lambda: 0, synchronize=lambda dev=None: None),
                    create=True,
                )
            )
            stack.enter_context(
                patch.object(
                    _BOOTSTRAP.torch,
                    "device",
                    lambda *a, **k: real_device("cpu") if a and a[0] == "npu" else real_device(*a, **k),
                )
            )
            stack.enter_context(patch.object(_BOOTSTRAP.dist, "is_initialized", return_value=True))
            stack.enter_context(patch.object(_BOOTSTRAP.dist, "get_world_size", return_value=world))
            stack.enter_context(patch.object(_BOOTSTRAP.dist, "get_rank", return_value=0))
            stack.enter_context(
                patch.object(_BOOTSTRAP.dist, "get_process_group_ranks", side_effect=lambda g: group_ranks[g])
            )
            stack.enter_context(patch.object(_BOOTSTRAP.dist, "new_group", side_effect=_r13_new_group))
            stack.enter_context(patch.object(_BOOTSTRAP.dist, "all_gather_object", side_effect=_r13_gather))
            stack.enter_context(patch.object(_BOOTSTRAP.dist, "all_reduce", side_effect=_r13_reduce))
            stack.enter_context(
                patch.object(
                    _BOOTSTRAP,
                    "HcclDomainInspector",
                    type("_InspR13", (), {"inspect": lambda self, g, d, r, w: ("hccl_tp_0", "hccl_ep_w")}),
                )
            )
            stack.enter_context(
                patch.object(_BOOTSTRAP, "load_torch_mc2_extension", return_value=(lambda *a: None, lambda *a: None))
            )
            stack.enter_context(
                patch.object(_BOOTSTRAP, "load_torch_mla_extension", return_value=(lambda *a: None, lambda *a: None))
            )
            stack.enter_context(patch.object(_BOOTSTRAP, "_layer_list", return_value=[kda_layer]))
            stack.enter_context(patch.object(_BOOTSTRAP, "_mla_layer_list", return_value=[mla_layer_dp1]))
            stack.enter_context(
                patch.object(
                    _GRAPH,
                    "_default_manager_cls",
                    return_value=type("_MgrR13", (), {"capture": lambda *a: None, "run_fullgraph": lambda *a: None}),
                )
            )
            stack.enter_context(patch.object(_ADAPTER, "_ensure_custom_ops_registered", lambda: None))
            stack.enter_context(patch.object(_ABI, "validate_mla_dtype_variant", side_effect=_spy_variant))
            stack.enter_context(patch.object(_BOOTSTRAP, "validate_mla_dtype_variant", side_effect=_spy_variant))
            stack.enter_context(patch.object(_BOOTSTRAP, "tensor_sha256", side_effect=_spy_sha))
            ids_r13 = _BOOTSTRAP.bootstrap(r13_runner, str(cpath))
            assert ids_r13 == [0, 3]
            assert r13_runner._megakernel_sessions[0].config.routed_moe_tp is False
    finally:
        ctrl = getattr(r13_runner, "_megakernel_graph_controller", None)
        if ctrl is not None:
            ctrl.close()
        _BOOTSTRAP.uninstall_runner_hooks()

    assert variant_calls == 1, f"expected single authoritative validate_mla_dtype_variant call, got {variant_calls}"
    assert tp_sha_calls == 0, f"DP1 without tp_shard_digests should skip MLA TP SHA-256, got {tp_sha_calls}"


def _make_mla_mtp_attn_metadata(
    layer: Any,
    *,
    actual_rows: int,
    padded_rows: int,
    tokens_per_req: int,
    seq_lens: list[int],
    tail_bs: int,
    padded_meta_counts: bool = False,
) -> tuple[dict[str, Any], torch.Tensor]:
    """Build realistic vLLM-Ascend AscendSFAMetadata + KPool + Tail metadata for uniform T=1+K verify."""
    assert len(seq_lens) == actual_rows
    total_tokens = padded_rows * tokens_per_req
    positions = torch.zeros((total_tokens,), dtype=torch.int32)
    slot_mapping = torch.full((total_tokens,), -1, dtype=torch.int64)
    idx_slot_mapping = torch.full((total_tokens,), -1, dtype=torch.int64)
    tail_slot_mapping = torch.full((total_tokens,), -1, dtype=torch.int64)
    for r in range(actual_rows):
        base_pos = seq_lens[r] - tokens_per_req
        for t in range(tokens_per_req):
            tok = r * tokens_per_req + t
            pos_val = base_pos + t
            positions[tok] = pos_val
            slot_mapping[tok] = 100 + r * 16 + t
            idx_slot_mapping[tok] = (200 + r * 8 + pos_val // 4) if ((pos_val + 1) % 4 == 0) else -1
            tail_slot_mapping[tok] = 300 + r * 16 + t
    seq_t = torch.zeros((padded_rows,), dtype=torch.int32)
    seq_t[:actual_rows] = torch.tensor(seq_lens, dtype=torch.int32)
    bt = torch.full((padded_rows, 4), -1, dtype=torch.int32)
    ibt = torch.full((padded_rows, 4), -1, dtype=torch.int32)
    tbt = torch.full((padded_rows, 1), -1, dtype=torch.int32)
    for r in range(actual_rows):
        bt[r, :2] = torch.tensor([r * 2, r * 2 + 1], dtype=torch.int32)
        ibt[r, :2] = torch.tensor([r, r + 1], dtype=torch.int32)
        tbt[r, 0] = r
    dec_reqs = padded_rows if padded_meta_counts else actual_rows
    dec_toks = dec_reqs * tokens_per_req
    md = {
        layer.self_attn.mla_attn.mla_attn.prefix: types.SimpleNamespace(
            num_prefills=0,
            max_query_len=tokens_per_req,
            num_decodes=dec_reqs,
            num_decode_tokens=dec_toks,
            num_actual_tokens=actual_rows * tokens_per_req,
            block_table=bt,
            seq_lens=seq_t,
            slot_mapping=slot_mapping,
        ),
        layer.self_attn.indexer.k_cache.prefix: types.SimpleNamespace(
            block_table=ibt,
            slot_mapping=idx_slot_mapping,
            positions=positions,
        ),
        layer.self_attn.indexer.tail_cache.prefix: types.SimpleNamespace(
            block_table=tbt,
            slot_mapping=tail_slot_mapping,
            block_size=tail_bs,
        ),
    }
    return md, positions


@pytest.mark.parametrize("tpr", [2, 3, 4])
def test_mla_mtp_causal_unroll_staging_and_execution_t2_t3_t4(tpr: int):
    """Verify causal seq_lens, slot_mapping[:, t], positions[:, t], row_valid, and in-place unroll for T=2/3/4."""
    UnsupportedDecode = _ADAPTER.UnsupportedDecode
    extract_mla_step_metadata = _ADAPTER.extract_mla_step_metadata
    dev = torch.device("cpu")

    if True:
        ring_cap = 4 + (tpr - 1)
        padded_rows = 4
        actual_rows = 3
        seq_lens = [10, 17, 25]
        pool = SharedStepBufferPool(dev, max_cached_geometries=4, control_device=dev)

        layer = _make_fake_mla_layer(layer_idx=7, is_mtp=False)
        layer.self_attn.mla_attn.mla_attn.prefix = "model.layers.7.self_attn"
        layer.self_attn.indexer.k_cache.prefix = "model.layers.7.self_attn.indexer.k_cache"
        layer.self_attn.indexer.tail_cache.prefix = "model.layers.7.self_attn.indexer.tail_cache"
        kv = torch.zeros((16, 128, 512), dtype=torch.bfloat16)
        ik = torch.zeros((16, 128, 128), dtype=torch.bfloat16)
        it = torch.zeros((8, ring_cap, 256), dtype=torch.float32)
        layer.self_attn.mla_attn.mla_attn.kv_cache = [kv]
        layer.self_attn.indexer.k_cache.kv_cache = [ik]
        layer.self_attn.indexer.tail_cache.kv_cache = [it]

        # 1. extract_mla_step_metadata accepts both unpadded & padded decode counts for T=2/3/4
        for padded_counts in (False, True):
            md, pos = _make_mla_mtp_attn_metadata(
                layer,
                actual_rows=actual_rows,
                padded_rows=padded_rows,
                tokens_per_req=tpr,
                seq_lens=seq_lens,
                tail_bs=ring_cap,
                padded_meta_counts=padded_counts,
            )
            extracted = extract_mla_step_metadata(
                layer, md, pos, actual_rows=actual_rows, max_rows=padded_rows, tokens_per_req=tpr
            )
            assert extracted["active_rows"] == actual_rows
            assert extracted["tokens_per_req"] == tpr
            assert extracted["tail_ring_cap"] == ring_cap

        # Negative guards: mismatched max_query_len, num_actual_tokens, too-small tail_ring_cap, short slots, skip_topk
        md_bad_q, pos_ok = _make_mla_mtp_attn_metadata(
            layer,
            actual_rows=actual_rows,
            padded_rows=padded_rows,
            tokens_per_req=tpr,
            seq_lens=seq_lens,
            tail_bs=ring_cap,
        )
        md_bad_q[layer.self_attn.mla_attn.mla_attn.prefix].max_query_len = tpr + 1
        with pytest.raises(UnsupportedDecode, match="max_query_len"):
            extract_mla_step_metadata(
                layer, md_bad_q, pos_ok, actual_rows=actual_rows, max_rows=padded_rows, tokens_per_req=tpr
            )

        md_bad_tok, _ = _make_mla_mtp_attn_metadata(
            layer,
            actual_rows=actual_rows,
            padded_rows=padded_rows,
            tokens_per_req=tpr,
            seq_lens=seq_lens,
            tail_bs=ring_cap,
        )
        md_bad_tok[layer.self_attn.mla_attn.mla_attn.prefix].num_actual_tokens = actual_rows
        with pytest.raises(UnsupportedDecode, match="num_actual_tokens"):
            extract_mla_step_metadata(
                layer, md_bad_tok, pos_ok, actual_rows=actual_rows, max_rows=padded_rows, tokens_per_req=tpr
            )

        md_short_slot, _ = _make_mla_mtp_attn_metadata(
            layer,
            actual_rows=actual_rows,
            padded_rows=padded_rows,
            tokens_per_req=tpr,
            seq_lens=seq_lens,
            tail_bs=ring_cap,
        )
        md_short_slot[layer.self_attn.mla_attn.mla_attn.prefix].slot_mapping = torch.arange(
            actual_rows, dtype=torch.int64
        )
        with pytest.raises(UnsupportedDecode, match="slot_mapping"):
            extract_mla_step_metadata(
                layer, md_short_slot, pos_ok, actual_rows=actual_rows, max_rows=padded_rows, tokens_per_req=tpr
            )

        md_skip, _ = _make_mla_mtp_attn_metadata(
            layer,
            actual_rows=actual_rows,
            padded_rows=padded_rows,
            tokens_per_req=tpr,
            seq_lens=seq_lens,
            tail_bs=ring_cap,
        )
        md_skip[layer.self_attn.mla_attn.mla_attn.prefix].skip_topk = True
        with pytest.raises(UnsupportedDecode, match="skip_topk"):
            extract_mla_step_metadata(
                layer, md_skip, pos_ok, actual_rows=actual_rows, max_rows=padded_rows, tokens_per_req=tpr
            )

        # Insufficient tail_ring_cap (e.g., 4 + tpr - 2) must be rejected for rollback safety
        it_small = torch.zeros((8, ring_cap - 1, 256), dtype=torch.float32)
        layer.self_attn.indexer.tail_cache.kv_cache = [it_small]
        md_small_ring, _ = _make_mla_mtp_attn_metadata(
            layer,
            actual_rows=actual_rows,
            padded_rows=padded_rows,
            tokens_per_req=tpr,
            seq_lens=seq_lens,
            tail_bs=ring_cap - 1,
        )
        with pytest.raises(UnsupportedDecode, match="tail_ring_cap"):
            extract_mla_step_metadata(
                layer, md_small_ring, pos_ok, actual_rows=actual_rows, max_rows=padded_rows, tokens_per_req=tpr
            )
        layer.self_attn.indexer.tail_cache.kv_cache = [it]

        # 2. Prepare session + shared MlaMetadataGroupBuffers + causal handle verifying every step t=0..T-1
        written_kv_slots: list[set[int]] = [set() for _ in range(padded_rows)]
        step_trace: list[dict[str, Any]] = []

        class _CausalMlaHandle:
            def __init__(self, inputs, outputs):
                self.inputs = inputs
                self.outputs = outputs
                self._ws = torch.empty((4096,), dtype=torch.uint8, device=dev)

            def workspace(self):
                return self._ws

            def run(self):
                idx_by_name = {name: i for i, name in enumerate(MLA_INPUT_NAMES)}
                rv = self.inputs[idx_by_name["row_valid"]].clone().tolist()
                sl = self.inputs[idx_by_name["slot_mapping"]].clone().tolist()
                sq = self.inputs[idx_by_name["seq_lens"]].clone().tolist()
                ps = self.inputs[idx_by_name["positions"]].clone().tolist()
                isl = self.inputs[idx_by_name["idx_slot_mapping"]].clone().tolist()
                tsl = self.inputs[idx_by_name["idx_tail_slot_mapping"]].clone().tolist()
                # Status must have been poisoned before kernel launch
                assert int(self.outputs[6][0].item()) == -(2**31)
                # Causal invariant: every active row must satisfy pos == seq_len - 1, and prior steps'
                # KV slots must already be written while future steps' slots must NOT be written yet!
                t_now = len(step_trace)
                for r in range(padded_rows):
                    if rv[r] == 1:
                        assert ps[r] == sq[r] - 1, f"pos={ps[r]} != seq_len-1={sq[r] - 1}"
                        assert sl[r] >= 0 and sl[r] not in written_kv_slots[r]
                        assert len(written_kv_slots[r]) == t_now
                        written_kv_slots[r].add(sl[r])
                    else:
                        assert sl[r] == -1 and sq[r] == 0 and ps[r] == 0 and isl[r] == -1 and tsl[r] == -1
                step_trace.append(
                    {
                        "row_valid": rv,
                        "slot_mapping": sl,
                        "seq_lens": sq,
                        "positions": ps,
                        "idx_slot_mapping": isl,
                        "idx_tail_slot_mapping": tsl,
                    }
                )
                # Produce distinct step-tagged outputs so we can verify exact output interleaving
                self.outputs[0].copy_(self.inputs[idx_by_name["x"]] + float(t_now + 1))
                self.outputs[1].copy_(self.inputs[idx_by_name["residual"]] + float(t_now + 1))
                self.outputs[2].copy_(self.inputs[idx_by_name["post_h_post"]] + float(t_now + 1))
                self.outputs[3].copy_(self.inputs[idx_by_name["post_h_res"]] + float(t_now + 1))
                self.outputs[6].zero_()

            def close(self):
                pass

        def fake_prepare(inputs, outputs, iattrs, fattrs, tp_n, ep_n, tp_a, ep_a, ep_rank, shared_ws=None):
            del iattrs, fattrs, tp_n, ep_n, tp_a, ep_a, ep_rank, shared_ws
            return _CausalMlaHandle(inputs, outputs)

        cfg = MlaSessionConfig(
            tp_group_name="tp",
            ep_group_name="ep",
            tp_algorithm="a",
            ep_algorithm="b",
            ep_rank=0,
            ep_world=1,
            tp_world=16,
            routed_moe_tp=True,
            compute_device=dev,
            mla_mode=1,
            enable_mhc=True,
        )
        sess = MegaKernelMlaTorchSession(
            cfg, layer_idx=7, layer_ordinal=1, static_weights={}, buffer_pool=pool, op=None, prepare_fn=fake_prepare
        )
        bucket = pool.get_or_create_bucket(padded_rows, 0)
        shared_bufs = bucket.get_or_create_mla_meta_group(
            (tpr, "mla_kv_group"),
            max_kv_blocks=16,
            max_idx_blocks=16,
            tail_bt_cols=2,
            tokens_per_req=tpr,
        )
        binding = sess.ensure_geometry(
            padded_rows,
            stream=None,
            kv_cache=kv,
            idx_k_cache=ik,
            idx_tail_cache=it,
            max_kv_blocks=16,
            max_idx_blocks=16,
            tail_bt_cols=2,
            shared_meta_bufs=shared_bufs,
            tokens_per_req=tpr,
        )

        md, pos = _make_mla_mtp_attn_metadata(
            layer,
            actual_rows=actual_rows,
            padded_rows=padded_rows,
            tokens_per_req=tpr,
            seq_lens=seq_lens,
            tail_bs=ring_cap,
        )
        extracted = extract_mla_step_metadata(
            layer, md, pos, actual_rows=actual_rows, max_rows=padded_rows, tokens_per_req=tpr
        )
        sess.stage_step_metadata(
            binding,
            active_rows=actual_rows,
            block_table=extracted["block_table"],
            slot_mapping=extracted["slot_mapping"],
            seq_lens=extracted["seq_lens"],
            positions=extracted["positions"],
            idx_block_table=extracted["idx_block_table"],
            idx_slot_mapping=extracted["idx_slot_mapping"],
            idx_tail_slot_mapping=extracted["idx_tail_slot_mapping"],
            idx_tail_block_table=extracted["idx_tail_block_table"],
            tail_ring_cap=extracted["tail_ring_cap"],
            tokens_per_req=tpr,
        )

        # Verify staged static metadata buffers directly
        assert binding.row_valid_buf.tolist() == [1, 1, 1, 0]
        assert binding.idx_tail_block_table_buf[:, 0].tolist() == [0, 1, 2, -1]
        assert binding.idx_tail_block_table_buf[:, 1].tolist() == [ring_cap, ring_cap, ring_cap, -1]
        assert binding.spec_seq_lens_buf is not None and binding.spec_positions_buf is not None
        assert binding.spec_slot_mapping_buf is not None
        assert binding.spec_idx_slot_mapping_buf is not None and binding.spec_idx_tail_slot_mapping_buf is not None
        for t in range(tpr):
            exp_seq = [s - (tpr - 1 - t) for s in seq_lens] + [0]
            exp_pos = [s - tpr + t for s in seq_lens] + [0]
            exp_slots = [100 + r * 16 + t for r in range(actual_rows)] + [-1]
            exp_islots = [
                (200 + r * 8 + (seq_lens[r] - tpr + t) // 4) if ((seq_lens[r] - tpr + t + 1) % 4 == 0) else -1
                for r in range(actual_rows)
            ] + [-1]
            exp_tslots = [300 + r * 16 + t for r in range(actual_rows)] + [-1]
            assert binding.spec_seq_lens_buf[t].tolist() == exp_seq
            assert binding.spec_positions_buf[t].tolist() == exp_pos
            assert binding.spec_slot_mapping_buf[t].tolist() == exp_slots
            assert binding.spec_idx_slot_mapping_buf[t].tolist() == exp_islots
            assert binding.spec_idx_tail_slot_mapping_buf[t].tolist() == exp_tslots

        # Execute unrolled run_binding(tokens_per_req=tpr)
        total_tokens = padded_rows * tpr
        x_in = torch.arange(total_tokens, dtype=torch.bfloat16).unsqueeze(1).expand(total_tokens, 4096).contiguous()
        res_in = (
            torch.arange(total_tokens, dtype=torch.bfloat16)
            .reshape(total_tokens, 1, 1)
            .expand(total_tokens, 4, 4096)
            .contiguous()
        )
        post_in = torch.arange(total_tokens, dtype=torch.float32).reshape(total_tokens, 1, 1).expand(total_tokens, 4, 1)
        comb_in = torch.arange(total_tokens, dtype=torch.float32).reshape(total_tokens, 1, 1).expand(total_tokens, 4, 4)

        y_out, r_out, p_out, c_out = sess.run_binding(
            binding,
            hidden_states=x_in,
            residual=res_in,
            post=post_in,
            comb=comb_in,
            tokens_per_req=tpr,
        )
        assert len(step_trace) == tpr
        assert tuple(y_out.shape) == (total_tokens, 4096)
        assert tuple(r_out.shape) == (total_tokens, 4, 4096)
        assert p_out is not None and tuple(p_out.shape) == (total_tokens, 4, 1)
        assert c_out is not None and tuple(c_out.shape) == (total_tokens, 4, 4)
        for r in range(padded_rows):
            for t in range(tpr):
                tok = r * tpr + t
                assert torch.equal(y_out[tok], x_in[tok] + float(t + 1))
                assert torch.equal(r_out[tok], res_in[tok] + float(t + 1))
                assert torch.equal(p_out[tok], post_in[tok] + float(t + 1))
                assert torch.equal(c_out[tok], comb_in[tok] + float(t + 1))
        assert binding.spec_status_bufs is not None and tpr in binding.spec_status_bufs
        assert int(torch.count_nonzero(binding.spec_status_bufs[tpr]).item()) == 0

        # 3. Shrink batch 3 -> 2: verify incremental padding cleanup across all t=0..T-1
        md_shrink, pos_shrink = _make_mla_mtp_attn_metadata(
            layer,
            actual_rows=2,
            padded_rows=padded_rows,
            tokens_per_req=tpr,
            seq_lens=[14, 21],
            tail_bs=ring_cap,
        )
        ext_shrink = extract_mla_step_metadata(
            layer, md_shrink, pos_shrink, actual_rows=2, max_rows=padded_rows, tokens_per_req=tpr
        )
        sess.stage_step_metadata(
            binding,
            active_rows=2,
            block_table=ext_shrink["block_table"],
            slot_mapping=ext_shrink["slot_mapping"],
            seq_lens=ext_shrink["seq_lens"],
            positions=ext_shrink["positions"],
            idx_block_table=ext_shrink["idx_block_table"],
            idx_slot_mapping=ext_shrink["idx_slot_mapping"],
            idx_tail_slot_mapping=ext_shrink["idx_tail_slot_mapping"],
            idx_tail_block_table=ext_shrink["idx_tail_block_table"],
            tail_ring_cap=ext_shrink["tail_ring_cap"],
            tokens_per_req=tpr,
        )
        assert binding.row_valid_buf.tolist() == [1, 1, 0, 0]
        for t in range(tpr):
            assert binding.spec_seq_lens_buf[t, 2:].tolist() == [0, 0]
            assert binding.spec_positions_buf[t, 2:].tolist() == [0, 0]
            assert binding.spec_slot_mapping_buf[t, 2:].tolist() == [-1, -1]
            assert binding.spec_idx_slot_mapping_buf[t, 2:].tolist() == [-1, -1]
            assert binding.spec_idx_tail_slot_mapping_buf[t, 2:].tolist() == [-1, -1]

        # 4. set_inactive_rows clears all spec buffers cleanly
        shared_bufs.set_inactive_rows()
        assert binding.row_valid_buf.tolist() == [0, 0, 0, 0]
        assert int(torch.count_nonzero(binding.spec_seq_lens_buf).item()) == 0
        assert int(torch.count_nonzero(binding.spec_positions_buf).item()) == 0
        assert torch.all(binding.spec_slot_mapping_buf == -1)
        assert torch.all(binding.spec_idx_slot_mapping_buf == -1)
        assert torch.all(binding.spec_idx_tail_slot_mapping_buf == -1)
        sess.close()


@pytest.mark.parametrize("tpr", [2, 3, 4])
def test_mla_mtp_full_graph_eligibility_status_and_zero_sync_dp1(tpr: int):
    """Verify T=2/3/4 FULL graph eligibility (KDA+MLA), multi-step status check, and zero DP1 steady-state MLA sync."""
    UnsupportedDecode = _ADAPTER.UnsupportedDecode
    dev = torch.device("cpu")

    def _pass_or_raise(err, *a, **k):
        if err is not None:
            raise err

    class _FakeDesc:
        def __init__(self, *, num_reqs: int, uniform_token_count: int):
            self.cg_mode = types.SimpleNamespace(name="FULL")
            self.num_reqs = num_reqs
            self.uniform_token_count = uniform_token_count
            self.num_tokens = num_reqs * uniform_token_count
            self.num_ubatches = 1
            self.num_active_loras = 0

    if True:
        ring_cap = 4 + (tpr - 1)
        pool = SharedStepBufferPool(dev, max_cached_geometries=8, control_device=dev)
        kda_layer = _make_fake_kda_layer(layer_idx=0, ep_rank=0, ep_world=16, tp_rank=0, tp_size=16)
        kda_layer.self_attn.pcp_size = 1
        kda_layer.self_attn.projection_tp = None
        kda_layer.self_attn.kv_cache = [
            torch.zeros((8, 2 + tpr, 384), dtype=torch.bfloat16),
            torch.zeros((8, 1, 128, 128), dtype=torch.float32),
        ]
        mla_layer = _make_readiness_mla_layer(layer_idx=3, ep_rank=0, ep_world=16, tp_rank=0, tp_size=16)
        mla_layer.num_hidden_layers = 45
        kv = torch.zeros((16, 128, 512), dtype=torch.bfloat16)
        ik = torch.zeros((16, 128, 128), dtype=torch.bfloat16)
        it = torch.zeros((8, ring_cap, 256), dtype=torch.float32)
        mla_layer.self_attn.mla_attn.mla_attn.kv_cache = [kv]
        mla_layer.self_attn.indexer.k_cache.kv_cache = [ik]
        mla_layer.self_attn.indexer.tail_cache.kv_cache = [it]

        class _ZeroHandle:
            def __init__(self, inputs, outputs):
                self.inputs = inputs
                self.outputs = outputs
                self._ws = torch.empty((4096,), dtype=torch.uint8, device=dev)

            def workspace(self):
                return self._ws

            def run(self):
                self.outputs[0].copy_(self.inputs[0])
                self.outputs[1].copy_(self.inputs[1])
                self.outputs[2].copy_(self.inputs[3])
                self.outputs[3].copy_(self.inputs[2])
                self.outputs[6].zero_()

            def close(self):
                pass

        cfg = MlaSessionConfig(
            tp_group_name="tp",
            ep_group_name="ep",
            tp_algorithm="a",
            ep_algorithm="b",
            ep_rank=0,
            ep_world=1,
            tp_world=16,
            routed_moe_tp=True,
            compute_device=dev,
            mla_mode=1,
            enable_mhc=True,
        )
        mla_sess = MegaKernelMlaTorchSession(
            cfg,
            layer_idx=3,
            layer_ordinal=1,
            static_weights={},
            buffer_pool=pool,
            op=None,
            prepare_fn=lambda inp, out, *a: _ZeroHandle(inp, out),
        )
        mla_backend = MegaKernelMlaBackend(mla_sess, {})
        mla_backend.validate_static_once(mla_layer)

        kda_bucket = pool.get_or_create_bucket(4, 701)
        fake_kda_sess = types.SimpleNamespace(
            ensure_geometry=lambda rows, stream, **kw: types.SimpleNamespace(
                bucket=pool.get_or_create_bucket(rows, int(stream.npu_stream)),
                outputs=[None] * 38,
                status_buffers={8: torch.zeros((rows, 2, 128), dtype=torch.int32)},
                status_slab_slice=None,
                status_slab_owner=None,
                direct_live_ssm=False,
                bank=None,
                prov_conv=torch.zeros((rows, 3, 384), dtype=torch.bfloat16),
                prov_rec=torch.zeros((rows, 1, 128, 128), dtype=torch.float32),
                spec_buffers={
                    tpr: types.SimpleNamespace(
                        prov_conv_spec=torch.zeros((rows, 2 + tpr, 384), dtype=torch.bfloat16),
                        prov_rec_snaps=tuple(
                            torch.zeros((rows, 1, 128, 128), dtype=torch.float32) for _ in range(tpr - 1)
                        ),
                        all_status_buffers=(torch.zeros((rows, 128), dtype=torch.int32),),
                    )
                },
            ),
            ensure_spec_buffers=lambda b, t: b.spec_buffers[t],
            forward_layer_graph=lambda **kw: None,
            heads_per_shard=1,
            layer_ordinal=0,
            config=types.SimpleNamespace(enable_mhc=True, native_shared=True),
        )
        fake_kda_backend = types.SimpleNamespace(session=fake_kda_sess, validate_static_once=lambda _l: None)

        md, pos = _make_mla_mtp_attn_metadata(
            mla_layer,
            actual_rows=3,
            padded_rows=4,
            tokens_per_req=tpr,
            seq_lens=[12, 19, 28],
            tail_bs=ring_cap,
        )
        runner = types.SimpleNamespace(
            device=dev,
            vllm_config=types.SimpleNamespace(
                speculative_config=types.SimpleNamespace(enable_adaptive_verification=False),
                cache_config=types.SimpleNamespace(use_replayssm=False, block_size=128),
                model_config=types.SimpleNamespace(max_model_len=4096),
            ),
            model_state=types.SimpleNamespace(attn_metadata=md),
            input_buffers=types.SimpleNamespace(positions=pos),
        )
        ctrl = _GRAPH.MegaKernelGraphController(
            runner=runner,
            gate=types.SimpleNamespace(),
            coordinator=None,
            pool=pool,
            layer_entries=[(kda_layer, fake_kda_backend), (mla_layer, mla_backend)],
            abi=types.SimpleNamespace(max_rows_per_source=64, max_total_rows=1024),
            world=16,
            control_device=dev,
            control_group="ctrl",
            dp_size=1,
            manager_cls=type("_MgrMtp", (), {"capture": lambda *a: None, "run_fullgraph": lambda *a: None}),
            direct_live_ssm=True,
            fast_full_graph_replay=True,
            mla_require_sync_status=False,
        )

        # 1. FULL graph eligibility for c = 1, 8, 16, 32, 64 at T = 2, 3, 4 (and reject c = 65 / adaptive / replayssm)
        for c in (1, 8, 16, 32, 64):
            desc = _FakeDesc(num_reqs=c, uniform_token_count=tpr)
            ok, pr, ut, reason = ctrl.is_desc_eligible(desc)
            assert (ok, pr, ut) == (True, c, tpr), f"c={c} T={tpr} unexpectedly rejected: {reason}"

        desc_over = _FakeDesc(num_reqs=65, uniform_token_count=tpr)
        assert ctrl.is_desc_eligible(desc_over)[0] is False

        runner.vllm_config.speculative_config.enable_adaptive_verification = True
        desc_c4 = _FakeDesc(num_reqs=4, uniform_token_count=tpr)
        assert ctrl.is_desc_eligible(desc_c4)[0] is False
        runner.vllm_config.speculative_config.enable_adaptive_verification = False

        # 2. _validate_capture_layers rejects insufficient tail ring capacity for T=2/3/4
        mla_layer.self_attn.indexer.tail_cache.kv_cache = [torch.zeros((8, ring_cap - 1, 256), dtype=torch.float32)]
        with pytest.raises(UnsupportedDecode, match="ring capacity"):
            ctrl._validate_capture_layers(4, tpr)
        mla_layer.self_attn.indexer.tail_cache.kv_cache = [it]
        ctrl._validate_capture_layers(4, tpr)

        # 3. prepare_capture_plan builds T>1 KDA+MLA plan with requires_sync_mla_status=False and spec_status_bufs
        fake_npu = types.SimpleNamespace(current_stream=lambda _d: types.SimpleNamespace(npu_stream=701))
        with (
            patch.object(torch, "npu", fake_npu, create=True),
            patch.object(_GRAPH, "agree_preflight", return_value=True),
            patch.object(_GRAPH.dist, "all_reduce", lambda *a, **k: None),
            patch.object(_GRAPH, "agree_or_abort", side_effect=_pass_or_raise),
        ):
            plan = ctrl.prepare_capture_plan(desc_c4, types.SimpleNamespace(npu_stream=701))
        assert plan is not None
        assert plan.tokens_per_req == tpr
        assert plan.padded_rows == 4
        assert plan.padded_tokens == 4 * tpr
        assert plan.direct_live_ssm is False
        assert plan.direct_prev_layers == frozenset()
        assert plan.requires_sync_mla_status is False
        mla_binding = plan.layer_bindings[3]
        assert mla_binding.spec_status_bufs is not None and tpr in mla_binding.spec_status_bufs
        assert mla_binding.spec_seq_lens_buf is not None and tuple(mla_binding.spec_seq_lens_buf.shape) == (tpr, 4)

        # 4. Step-0 status failure is NOT masked by step T-1 passing!
        mla_binding.spec_status_bufs[tpr].zero_()
        mla_binding.spec_status_bufs[tpr][0, 3] = 9
        assert ctrl._check_mla_status_bad(plan) is True
        mla_binding.spec_status_bufs[tpr].zero_()
        assert ctrl._check_mla_status_bad(plan) is False

        # 5. MLA-only controller verifies full preflight -> stage -> adapter graph forward -> commit,
        #    and proves ZERO .item() / ZERO dist.all_reduce on steady-state DP1 Step 2+!
        ctrl_mla_only = _GRAPH.MegaKernelGraphController(
            runner=runner,
            gate=types.SimpleNamespace(),
            coordinator=None,
            pool=pool,
            layer_entries=[(mla_layer, mla_backend)],
            abi=types.SimpleNamespace(max_rows_per_source=64, max_total_rows=1024),
            world=16,
            control_device=dev,
            control_group="ctrl",
            dp_size=1,
            manager_cls=type("_MgrMtpMla", (), {"capture": lambda *a: None, "run_fullgraph": lambda *a: None}),
            direct_live_ssm=True,
            fast_full_graph_replay=True,
            mla_require_sync_status=False,
        )
        with (
            patch.object(torch, "npu", fake_npu, create=True),
            patch.object(_GRAPH, "agree_preflight", return_value=True),
            patch.object(_GRAPH.dist, "all_reduce", lambda *a, **k: None),
            patch.object(_GRAPH, "agree_or_abort", side_effect=_pass_or_raise),
        ):
            mla_plan = ctrl_mla_only.prepare_capture_plan(desc_c4, types.SimpleNamespace(npu_stream=701))
        assert mla_plan is not None and mla_plan.verified_once is False

        # Adapter capture-plan forward unrolls T steps cleanly
        mla_adapter = MlaDecodeLayerAdapter(mla_backend, decode_evidence=lambda _l: False)
        mla_adapter.install(mla_layer, use_custom_op=False, graph_controller=ctrl_mla_only)
        with patch.dict(sys.modules, _pkg_stubs(_MODS)):
            _, per_layer_dec = ctrl_mla_only._local_preflight_replay_no_collective(
                mla_plan,
                actual_rows=3,
                physical_rows=4,
                tokens_per_req=tpr,
                step_cache={},
                input_batch=types.SimpleNamespace(positions=pos),
            )
            ctrl_mla_only._stage_replay_buffers(mla_plan, per_layer_dec)
            tok_cap = ctrl_mla_only._active_capture_plan.set(mla_plan)
            try:
                y, r_o, p_o, c_o = mla_layer.forward(
                    pos,
                    torch.zeros((4 * tpr, 4096), dtype=torch.bfloat16),
                    torch.zeros((4 * tpr, 4, 4096), dtype=torch.bfloat16),
                    torch.ones((4 * tpr, 4, 1), dtype=torch.float32),
                    torch.ones((4 * tpr, 4, 4), dtype=torch.float32),
                )
            finally:
                ctrl_mla_only._active_capture_plan.reset(tok_cap)
        assert tuple(y.shape) == (4 * tpr, 4096) and tuple(r_o.shape) == (4 * tpr, 4, 4096)
        assert tuple(p_o.shape) == (4 * tpr, 4, 1) and tuple(c_o.shape) == (4 * tpr, 4, 4)

        # Step 1 (verified_once=False): synchronous check runs ONCE and sets verified_once=True
        ar_calls = []
        with patch.object(
            _GRAPH.dist, "all_reduce", side_effect=lambda t, op=None, group=None: ar_calls.append(int(t[0].item()))
        ):
            ctrl_mla_only._commit_replay(mla_plan, per_layer_dec)
        assert mla_plan.verified_once is True
        assert ar_calls == [0]

        # Step 2+ (verified_once=True, fast_full_graph_replay=True, mla_require_sync_status=False, DP1):
        # ZERO .item() and ZERO Gloo all_reduce in _stage_replay_buffers + _commit_replay!
        with (
            patch.object(
                _GRAPH.dist,
                "all_reduce",
                side_effect=AssertionError("steady-state DP1 T>1 MLA opt-out must not call dist.all_reduce"),
            ),
            patch.object(
                ctrl_mla_only,
                "_check_mla_status_bad",
                side_effect=AssertionError("steady-state DP1 T>1 MLA opt-out must not call _check_mla_status_bad"),
            ),
        ):
            ctrl_mla_only._stage_replay_buffers(mla_plan, per_layer_dec)
            ctrl_mla_only._commit_replay(mla_plan, per_layer_dec)

        # Step 2+ with mla_require_sync_status=True still catches step-0 error synchronously!
        mla_plan.requires_sync_mla_status = True
        mla_plan.layer_bindings[3].spec_status_bufs[tpr][0, 1] = -7
        with (
            patch.object(_GRAPH.dist, "all_reduce", lambda *a, **k: None),
            pytest.raises(_COLLECTIVES.MegaKernelCollectiveError, match="MLA FULL graph status check failed"),
        ):
            ctrl_mla_only._commit_replay(mla_plan, per_layer_dec)

        mla_sess.close()
        del kda_bucket


def test_sprint0_spec_seq_lens_clamp_pad_minus_one_status_slab_and_diag_decode(caplog):
    """Sprint 0 BUG-4/BUG-3: short-prompt seq_len clamp>=1, -1 pad slots, unified T>1 status slabs, 4-word diag."""
    dev = torch.device("cpu")
    pool = SharedStepBufferPool(dev, max_cached_geometries=8, control_device=dev)

    # 1. _stage_spec_seq_lens clamps active seq_lens to >= 1 on short prompts (seq_len < T) while keeping pad rows 0.
    mla_cfg = MlaSessionConfig(
        tp_group_name="tp",
        ep_group_name="ep",
        tp_algorithm="agg",
        ep_algorithm="agg",
        ep_rank=0,
        ep_world=1,
        compute_device=dev,
        tp_world=16,
        routed_moe_tp=True,
    )
    mla_layer = _make_fake_mla_layer(layer_idx=3, is_mtp=False, ep_rank=0, ep_world=1, lh=4)
    mla_weights: dict[str, Any] = {}

    def _zero_prepare(inputs, outputs, int_attrs, float_attrs, *comm_args):
        class _H:
            def run(self):
                outputs[6].zero_()

            def workspace(self):
                return None

            def close(self):
                pass

        return _H()

    mla_sess = MegaKernelMlaTorchSession(
        mla_cfg,
        layer_idx=3,
        layer_ordinal=1,
        static_weights=mla_weights,
        buffer_pool=pool,
        op=None,
        prepare_fn=_zero_prepare,
    )
    for tpr in (2, 3, 4):
        ring_cap = 4 + (tpr - 1)
        kv = torch.zeros((8, 128, 512), dtype=torch.bfloat16)
        ik = torch.zeros((8, 128, 128), dtype=torch.bfloat16)
        it = torch.zeros((8, ring_cap, 256), dtype=torch.float32)
        binding = mla_sess.ensure_geometry(
            4,
            types.SimpleNamespace(npu_stream=901),
            kv_cache=kv,
            idx_k_cache=ik,
            idx_tail_cache=it,
            max_kv_blocks=16,
            max_idx_blocks=16,
            tail_ring_cap=ring_cap,
            tokens_per_req=tpr,
        )
        # Short prompt seq_lens=[1, 2, 3] would underflow to <=0 at t=0 without .clamp_(min=1)!
        short_seqs = torch.tensor([1, 2, 3], dtype=torch.int32)
        mla_sess.stage_step_metadata(
            binding,
            active_rows=3,
            block_table=torch.zeros((3, 4), dtype=torch.int32),
            slot_mapping=torch.arange(3 * tpr, dtype=torch.int64),
            seq_lens=short_seqs,
            positions=torch.arange(3 * tpr, dtype=torch.int32),
            idx_block_table=torch.zeros((3, 4), dtype=torch.int32),
            idx_slot_mapping=torch.arange(3 * tpr, dtype=torch.int64),
            idx_tail_slot_mapping=torch.arange(3 * tpr, dtype=torch.int64),
            idx_tail_block_table=torch.zeros((3, 1), dtype=torch.int32),
            tail_ring_cap=ring_cap,
            tokens_per_req=tpr,
        )
        assert binding.spec_seq_lens_buf is not None
        for t in range(tpr):
            delta = (tpr - 1) - t
            expected = [max(1, v - delta) for v in (1, 2, 3)] + [0]
            assert binding.spec_seq_lens_buf[t].tolist() == expected

    # 2. _gather_compact_slots and _gather_spec_conv_slots handle -1 pad slots safely with zeroed pad rows.
    conv_src = torch.arange(1, 1 + 4 * 5 * 6, dtype=torch.bfloat16).view(4, 5, 6)
    rec_src = torch.arange(1, 1 + 4 * 2 * 2 * 2, dtype=torch.float32).view(4, 2, 2, 2)
    conv_dst = torch.full((4, 3, 6), 99.0, dtype=torch.bfloat16)
    rec_dst = torch.full((4, 2, 2, 2), 99.0, dtype=torch.float32)
    slots_with_pad = torch.tensor([2, 0, -1, -1], dtype=torch.int64)
    _SESSION._gather_compact_slots(conv_dst, conv_src, slots_with_pad, is_conv=True)
    _SESSION._gather_compact_slots(rec_dst, rec_src, slots_with_pad, is_conv=False)
    torch.testing.assert_close(conv_dst[0], conv_src[2, :3])
    torch.testing.assert_close(conv_dst[1], conv_src[0, :3])
    assert torch.all(conv_dst[2:] == 0)
    torch.testing.assert_close(rec_dst[0], rec_src[2])
    torch.testing.assert_close(rec_dst[1], rec_src[0])
    assert torch.all(rec_dst[2:] == 0)

    spec_conv_dst = torch.full((4, 3, 6), 77.0, dtype=torch.bfloat16)
    offsets = torch.tensor([1, 2, 0, 0], dtype=torch.int64)
    ar_rows = torch.arange(4, dtype=torch.int64).unsqueeze(1) * 5
    ar_3 = torch.arange(3, dtype=torch.int64).unsqueeze(0)
    _SESSION._gather_spec_conv_slots(spec_conv_dst, conv_src, slots_with_pad, offsets, ar_rows, ar_3)
    torch.testing.assert_close(spec_conv_dst[0], conv_src[2, 1:4])
    torch.testing.assert_close(spec_conv_dst[1], conv_src[0, 2:5])
    assert torch.all(spec_conv_dst[2:] == 0)

    # 3. Padding slots in FullGraphPlan are -1 (set_inactive_capture_rows & _stage_replay_buffers) + unified slab.
    tpr = 3
    ring_cap = 4 + (tpr - 1)
    kv = torch.zeros((8, 128, 512), dtype=torch.bfloat16)
    ik = torch.zeros((8, 128, 128), dtype=torch.bfloat16)
    it = torch.zeros((8, ring_cap, 256), dtype=torch.float32)
    mla_layer.self_attn.mla_attn.mla_attn.kv_cache = [kv]
    mla_layer.self_attn.indexer.k_cache.kv_cache = [ik]
    mla_layer.self_attn.indexer.tail_cache.kv_cache = [it]
    mla_backend = MegaKernelMlaBackend(mla_sess, mla_weights)
    mla_backend.validate_static_once = lambda _l: None

    kda_layer = _make_fake_kda_layer(layer_idx=0, ep_rank=0, ep_world=16, tp_rank=0, tp_size=16)
    kda_layer.self_attn.pcp_size = 1
    kda_layer.self_attn.projection_tp = None
    kda_heads = int(kda_layer.self_attn.local_num_heads)
    kda_layer.self_attn.kv_cache = (
        torch.zeros((8, 2 + tpr, kda_heads * 384), dtype=torch.bfloat16),
        torch.zeros((8, kda_heads, 128, 128), dtype=torch.float32),
    )
    kda_bucket = pool.get_or_create_bucket(4, 902)
    kda_bank = kda_bucket.get_bank(kda_heads, 0)
    kda_st_bufs, kda_st_slc, kda_st_own = kda_bucket.alloc_status_buffers(1)
    kda_binding = types.SimpleNamespace(
        bucket=kda_bucket,
        bank=kda_bank,
        prov_conv=torch.zeros((4, 3, kda_heads * 384), dtype=torch.bfloat16),
        prov_rec=torch.zeros((4, kda_heads, 128, 128), dtype=torch.float32),
        status_buffers=kda_st_bufs,
        status_slab_slice=kda_st_slc,
        status_slab_owner=kda_st_own,
        spec_buffers={},
    )

    def _ensure_kda_spec(binding, t_cnt):
        snaps, slc, own = binding.bucket.alloc_kda_spec_status_slot(t_cnt, 1)
        sb = _SESSION._LayerSpecBuffers(
            tokens_per_req=t_cnt,
            prov_conv_spec=torch.zeros((4, 2 + t_cnt, kda_heads * 384), dtype=torch.bfloat16),
            prov_rec_snaps=tuple(torch.zeros((4, kda_heads, 128, 128), dtype=torch.float32) for _ in range(t_cnt - 1)),
            status_snaps=snaps,
            status_slab_slice=slc,
            status_slab_owner=own,
        )
        binding.spec_buffers[t_cnt] = sb
        return sb

    kda_sess = types.SimpleNamespace(
        heads_per_shard=kda_heads,
        layer_ordinal=0,
        ensure_geometry=lambda rows, stream, **kw: kda_binding,
        ensure_spec_buffers=_ensure_kda_spec,
        forward_layer_graph=lambda **kw: None,
    )
    kda_backend = types.SimpleNamespace(session=kda_sess, validate_static_once=lambda _l: None)

    runner = types.SimpleNamespace(
        vllm_config=types.SimpleNamespace(
            model_config=types.SimpleNamespace(max_model_len=16384),
            cache_config=types.SimpleNamespace(block_size=128, use_replayssm=False),
            speculative_config=types.SimpleNamespace(enable_adaptive_verification=False),
        ),
        kv_cache_config=None,
        model=None,
        model_state=types.SimpleNamespace(attn_metadata={}),
    )
    ctrl = _GRAPH.MegaKernelGraphController(
        runner=runner,
        gate=types.SimpleNamespace(),
        coordinator=None,
        pool=pool,
        layer_entries=[(kda_layer, kda_backend), (mla_layer, mla_backend)],
        abi=types.SimpleNamespace(max_rows_per_source=64, max_total_rows=1024),
        world=16,
        control_device=dev,
        control_group="ctrl",
        dp_size=1,
        manager_cls=type("_MgrS0", (), {"capture": lambda *a: None, "run_fullgraph": lambda *a: None}),
        direct_live_ssm=False,
        fast_full_graph_replay=True,
        mla_require_sync_status=True,
    )

    class _DescS0:
        cg_mode = types.SimpleNamespace(name="FULL")
        num_ubatches = 1
        num_active_loras = 0
        num_reqs = 4
        uniform_token_count = tpr
        num_tokens = 4 * tpr

    desc = _DescS0()
    fake_npu = types.SimpleNamespace(current_stream=lambda _d: types.SimpleNamespace(npu_stream=902))

    def _pass_or_raise(err, *_a, **_kw):
        if err is not None:
            raise err

    with (
        patch.object(torch, "npu", fake_npu, create=True),
        patch.object(_GRAPH, "agree_preflight", return_value=True),
        patch.object(_GRAPH.dist, "all_reduce", lambda *a, **k: None),
        patch.object(_GRAPH, "agree_or_abort", side_effect=_pass_or_raise),
    ):
        plan = ctrl.prepare_capture_plan(desc, types.SimpleNamespace(npu_stream=902))
    assert plan is not None
    # Unified contiguous status slabs allocated even for T>1!
    assert plan.status_slab_view is not None
    assert plan.mla_status_slab_view is not None
    assert int(plan.mla_status_slab_view.numel()) == tpr * 8
    # set_inactive_capture_rows padded all slot buffers with -1 (not 0)!
    slot_bufs = plan.slot_buffers_for(0)
    assert slot_bufs.conv_slots_i64.tolist() == [-1, -1, -1, -1]
    assert slot_bufs.rec_init_slots_i64.tolist() == [-1, -1, -1, -1]
    assert slot_bufs.spec_rec_slots_i64 is not None
    assert slot_bufs.spec_rec_slots_i64.tolist() == [[-1] * tpr for _ in range(4)]

    # _stage_replay_buffers pads inactive rows [2:] with -1 (not 0)!
    decoded_kda = types.SimpleNamespace(
        is_mla=False,
        actual_rows=2,
        rows=4,
        conv_state=kda_layer.self_attn.kv_cache[0],
        recurrent_state=kda_layer.self_attn.kv_cache[1],
        conv_writeback=None,
        conv_slots_i64=torch.tensor([5, 6, 0, 0], dtype=torch.int64),
        recurrent_slots_i64=torch.tensor([1, 2, 0, 0], dtype=torch.int64),
        conv_offsets_i64=torch.tensor([1, 2, 0, 0], dtype=torch.int64),
        spec_rec_slots_i64=torch.tensor([[1, 3, 4], [2, 5, 6], [0, 0, 0], [0, 0, 0]], dtype=torch.int64),
    )
    ctrl._stage_replay_buffers(plan, [(kda_layer, decoded_kda)])
    assert slot_bufs.conv_slots_i64.tolist() == [5, 6, -1, -1]
    assert slot_bufs.rec_init_slots_i64.tolist() == [1, 2, -1, -1]
    assert slot_bufs.conv_offsets_i64.tolist() == [1, 2, 0, 0]
    assert slot_bufs.spec_rec_slots_i64.tolist() == [[1, 3, 4], [2, 5, 6], [-1, -1, -1], [-1, -1, -1]]

    # 4. 4-word statusOut[0..3] diagnostic decoding outputs exact failure bits in error log!
    diag_str = _ABI.decode_status_diag_words([13, 0b10101, 0xCAFEBABE, 2])
    assert "code=13" in diag_str
    assert "started=1,ok=0,sawInvalid=1,rsPubFailed=0,agPubFailed=1" in diag_str
    assert "groupCode=0xcafebabe" in diag_str
    assert "hdrInvalid=2" in diag_str
    assert _ABI.decode_status_diag_words([13, 13, 13, 13]) == "code=13(legacy_fill)"

    mla_b = plan.layer_bindings[3]
    mla_b.spec_status_bufs[tpr].zero_()
    mla_b.spec_status_bufs[tpr][1, :4].copy_(torch.tensor([13, 0b01101, 0x1234, 7], dtype=torch.int32))
    assert ctrl._check_mla_status_bad(plan) is True
    caplog.clear()
    with (
        caplog.at_level("ERROR"),
        patch.object(_GRAPH.dist, "all_reduce", lambda *a, **k: None),
        pytest.raises(_COLLECTIVES.MegaKernelCollectiveError, match="MLA FULL graph status check failed"),
    ):
        ctrl._commit_replay(plan, [(kda_layer, decoded_kda)])
    assert any(
        "code=13" in rec.message and "rsPubFailed=1" in rec.message and "groupCode=0x1234" in rec.message
        for rec in caplog.records
    )

    mla_sess.close()


def test_sprint1_key31_abi_bootstrap_hccl_budget_and_mtp_routed_tp(monkeypatch):
    """Sprint 1 Key-31: additive ABI constants, RS-AG HCCL budget for M=256/TP16, and config validation."""
    # Base Key-30 ABI tuples remain frozen
    assert len(_ABI.MC2_INPUT_NAMES) == 45
    assert len(_ABI.ATTR_NAMES) == 18
    assert len(_ABI.INT_ATTR_NAMES) == 9
    assert len(MLA_INPUT_NAMES) == 51
    assert len(MLA_OUTPUT_NAMES) == 7
    assert len(MLA_INT_ATTR_NAMES) == 16

    # Key-31 additive ABI tuples
    assert _ABI.MTP_TBATCH_TILING_KEY == 31
    assert _ABI.MTP_TBATCH_MAX_PACKED_ROWS == 256
    assert len(_ABI.KDA_TBATCH_INPUT_NAMES) == 48
    assert _ABI.KDA_TBATCH_INPUT_NAMES[-3:] == ("spec_rec_slots", "conv_offsets", "kda_replay_pool")
    assert len(_ABI.KDA_TBATCH_INT_ATTR_NAMES) == 10
    assert _ABI.KDA_TBATCH_INT_ATTR_NAMES[-1] == "tokens_per_req"
    assert len(_ABI.MLA_TBATCH_INPUT_NAMES) == 52
    assert _ABI.MLA_TBATCH_INPUT_NAMES[-1] == "topk_indices_in"
    assert len(_ABI.MLA_TBATCH_OUTPUT_NAMES) == 8
    assert _ABI.MLA_TBATCH_OUTPUT_NAMES[-1] == "topk_indices_out"
    assert len(_ABI.MLA_TBATCH_INT_ATTR_NAMES) == 17
    assert _ABI.MLA_TBATCH_INT_ATTR_NAMES[-1] == "tokens_per_req"
    assert _ABI.MLA_MOE_FLAG_SKIP_TOPK == (1 << 6)
    assert _ABI.MLA_MOE_FLAG_EXPORT_TOPK == (1 << 7)

    # mla_output_specs default vs opt-in topk_out
    assert len(mla_output_specs(8, enable_mhc=False)) == 7
    specs_exp = mla_output_specs(8, enable_mhc=False, include_topk_out=True)
    assert len(specs_exp) == 8 and specs_exp[-1] == ((8, 2051), torch.int32)

    # can_use_mtp_tbatch_fusion eligibility bounds
    assert _ABI.can_use_mtp_tbatch_fusion(64, 4) is True  # M=256
    assert _ABI.can_use_mtp_tbatch_fusion(64, 3) is True  # M=192
    assert _ABI.can_use_mtp_tbatch_fusion(64, 2) is True  # M=128
    assert _ABI.can_use_mtp_tbatch_fusion(64, 1) is False  # T=1 stays Key-30
    assert _ABI.can_use_mtp_tbatch_fusion(65, 4) is False  # M=260 > 256 -> unrolled fallback
    assert _ABI.can_use_mtp_tbatch_fusion(1, 5) is False  # T=5 unsupported

    # RS-AG HCCL window budget under routed_moe_tp=True, TP=16 allows M=256 even at 128 MiB!
    monkeypatch.setenv("HCCL_BUFFSIZE", "128")
    _BOOTSTRAP.validate_mla_hccl_window_budgets(
        tp_size=16,
        ep_world=16,
        dp_size=1,
        max_rows_per_source=256,
        max_total_rows=4096,
        routed_moe_tp=True,
    )
    # Config validation
    _ADAPTER.validate_model_path_config(
        {"enable_mtp_tbatch_fusion": True, "kda_state_commit_mode": "direct_spec_slots"}
    )
    _ADAPTER.validate_model_path_config(
        {"enable_mtp_tbatch_fusion": True, "kda_state_commit_mode": "checkpoint_replay"}
    )
    with pytest.raises(ValueError, match="enable_mtp_tbatch_fusion"):
        _ADAPTER.validate_model_path_config({"enable_mtp_tbatch_fusion": "yes"})
    with pytest.raises(ValueError, match="kda_state_commit_mode"):
        _ADAPTER.validate_model_path_config({"kda_state_commit_mode": "invalid_mode"})


def test_sprint1_key31_zero_unroll_full_graph_t234_and_fallback():
    """Sprint 1 Key-31: single-launch T=2/3/4 capture, direct_live_ssm, direct_links, status slab, and fallbacks."""
    dev = torch.device("cpu")
    abi = _ABI.ReviewedAbi(
        generated_header_sha256="a" * 64,
        protocol=_ABI.NATIVE_SHARED_PROTOCOL,
        max_rows_per_source=128,
        max_total_rows=2048,
        variable_rows=True,
        zero_rows=True,
        output_count=50,
    )

    class _RecordingHandle:
        def __init__(self, inputs, outputs, int_attrs, is_mla: bool, propagation_rounds: int = 1):
            self.inputs = inputs
            self.outputs = outputs
            self.int_attrs = list(int_attrs)
            self.is_mla = is_mla
            self.propagation_rounds = int(propagation_rounds)
            self.run_count = 0
            self._ws = torch.empty((4096,), dtype=torch.uint8, device=dev)

        def workspace(self):
            return self._ws

        def run(self):
            self.run_count += 1
            if self.is_mla:
                self.outputs[0].copy_(self.inputs[0])
                self.outputs[1].copy_(self.inputs[1])
                self.outputs[2].copy_(self.inputs[3])
                self.outputs[3].copy_(self.inputs[2])
                self.outputs[6].zero_()
            else:
                self.outputs[37].copy_(self.inputs[5])  # post_h_out -> y
                self.outputs[15].view_as(self.inputs[0]).copy_(self.inputs[0])  # x -> ffn_residual
                # Simulate exact KDA Key-31 in-UB T-step conv_state / recurrent_state progression!
                t_batch = (
                    self.propagation_rounds >> _ABI.KDA_PROP_ROUNDS_TBATCH_SHIFT
                ) & _ABI.KDA_PROP_ROUNDS_TBATCH_MASK
                if t_batch > 1:
                    conv_st = self.inputs[10]  # [M, 3, D]
                    rec_st = self.inputs[12]  # [M, H, 128, 128]
                    st_idx = self.inputs[14]  # [M, 2]
                    num_reqs = int(st_idx.shape[0]) // t_batch
                    for b in range(num_reqs):
                        m0 = b * t_batch
                        c0 = int(st_idx[m0, 0].item())
                        r0 = int(st_idx[m0, 1].item())
                        if c0 < 0 or r0 < 0:
                            continue
                        hist = conv_st[c0].clone()  # [3, D] = [h0, h1, h2]
                        init_rec = rec_st[r0].clone()
                        taps = [hist[0], hist[1], hist[2]] + [
                            torch.full_like(hist[0], float(100 + b * 10 + t)) for t in range(t_batch)
                        ]
                        for t in range(t_batch):
                            ct = int(st_idx[m0 + t, 0].item())
                            rt = int(st_idx[m0 + t, 1].item())
                            conv_st[ct, 0].copy_(taps[t + 1])
                            conv_st[ct, 1].copy_(taps[t + 2])
                            conv_st[ct, 2].copy_(taps[t + 3])
                            rec_st[rt].copy_(init_rec + float(t + 1))
                for sidx in _ABI.STATUS_OUTPUT_INDICES:
                    self.outputs[sidx].zero_()

        def close(self):
            pass

    def _make_kda_session(pool, layer_idx, ordinal, handles_out, *, supports_tbatch: bool):
        heads = 1
        static_w = {
            name: torch.zeros((1,), dtype=torch.bfloat16)
            for name in _ABI.MC2_INPUT_NAMES
            if name
            not in (
                "x",
                "post_h_res",
                "post_h_out",
                "post_h_post",
                "conv_state",
                "recurrent_state",
                "cu_seqlens",
                "state_indices",
            )
        }
        attrs = {k: 1 for k in _ABI.INT_ATTR_NAMES} | {k: 1e-5 for k in _ABI.FLOAT_ATTR_NAMES}
        attrs["stage_limit"] = 28
        attrs["ep_world_size"] = 1
        sc = _SESSION.Mc2SessionConfig(
            opapi_path="/fake/opapi",
            generated_header_path="/fake/hdr.h",
            reviewed_abi=abi,
            heads_per_shard=heads,
            model_num_heads=16,
            local_head_range=(0, 1),
            control_group="ctrl",
            tp_group="tp",
            ep_group="ep",
            control_device=dev,
            tp_algorithm="a",
            ep_algorithm="b",
            expert_shard_digests=("b" * 64,),
            tp_group_name="tp",
            ep_group_name="ep",
            ep_rank=0,
            propagation_rounds=_COLLECTIVES.admission_control(1, 16, True, routed_moe_tp=True),
            generated_header_sha256="a" * 64,
            compute_device=dev,
            routed_moe_tp=True,
            enable_mtp_tbatch_fusion=supports_tbatch,
        )

        def _prep_kda(inp, out, int_attrs, float_attrs, *comm):
            prop_rounds = int(comm[5]) if len(comm) >= 6 else 1
            h = _RecordingHandle(inp, out, int_attrs, is_mla=False, propagation_rounds=prop_rounds)
            handles_out.append((layer_idx, h))
            return h

        with patch.object(torch.distributed, "get_world_size", return_value=16):
            sess = _SESSION.MegaKernelTorchSession(
                sc,
                lambda: "ep0",
                op=None,
                prepare_fn=_prep_kda,
                layer_idx=layer_idx,
                layer_ordinal=ordinal,
                static_weights=static_w,
                attrs=attrs,
                buffer_pool=pool,
                supports_strided_live_ssm=True,
                supports_tbatch_fusion=supports_tbatch,
            )
        return sess

    def _make_desc(num_reqs: int, tpr: int):
        class _Desc:
            cg_mode = types.SimpleNamespace(name="FULL")
            num_ubatches = 1
            num_active_loras = 0

        d = _Desc()
        d.num_reqs = num_reqs
        d.uniform_token_count = tpr
        d.num_tokens = num_reqs * tpr
        return d

    def _pass_or_raise(err, *_a, **_kw):
        if err is not None:
            raise err

    # --- Part A: Key-31 zero-unroll single-launch FULL graph across T in {2, 3, 4} ---
    for tpr in (2, 3, 4):
        pool = SharedStepBufferPool(dev, max_cached_geometries=8, control_device=dev)
        ring_cap = 4 + (tpr - 1)
        B = 4
        M = B * tpr
        kda_handles: list[tuple[int, _RecordingHandle]] = []
        mla_handles: list[tuple[int, _RecordingHandle]] = []

        kda0 = _make_fake_kda_layer(layer_idx=0, ep_rank=0, ep_world=16, tp_rank=0, tp_size=16)
        kda0.self_attn.pcp_size = 1
        kda0.self_attn.projection_tp = None
        kda0.self_attn.kv_cache = (
            torch.zeros((16, 2 + tpr, 384), dtype=torch.bfloat16),
            torch.zeros((16, 1, 128, 128), dtype=torch.float32),
        )
        mla1 = _make_readiness_mla_layer(layer_idx=1, ep_rank=0, ep_world=16, tp_rank=0, tp_size=16)
        mla1.num_hidden_layers = 45
        kv1 = torch.zeros((16, 128, 512), dtype=torch.bfloat16)
        ik1 = torch.zeros((16, 128, 128), dtype=torch.bfloat16)
        it1 = torch.zeros((8, ring_cap, 256), dtype=torch.float32)
        mla1.self_attn.mla_attn.mla_attn.kv_cache = [kv1]
        mla1.self_attn.indexer.k_cache.kv_cache = [ik1]
        mla1.self_attn.indexer.tail_cache.kv_cache = [it1]

        kda2 = _make_fake_kda_layer(layer_idx=2, ep_rank=0, ep_world=16, tp_rank=0, tp_size=16)
        kda2.self_attn.pcp_size = 1
        kda2.self_attn.projection_tp = None
        kda2.self_attn.kv_cache = (
            torch.zeros((16, 2 + tpr, 384), dtype=torch.bfloat16),
            torch.zeros((16, 1, 128, 128), dtype=torch.float32),
        )

        kda0_sess = _make_kda_session(pool, 0, 0, kda_handles, supports_tbatch=True)
        kda2_sess = _make_kda_session(pool, 2, 2, kda_handles, supports_tbatch=True)
        mla1_cfg = MlaSessionConfig(
            tp_group_name="tp",
            ep_group_name="ep",
            tp_algorithm="a",
            ep_algorithm="b",
            ep_rank=0,
            ep_world=1,
            tp_world=16,
            routed_moe_tp=True,
            compute_device=dev,
            mla_mode=1,
            enable_mhc=True,
            kda_heads_for_bank=1,
            enable_mtp_tbatch_fusion=True,
        )

        def _prep_mla(inp, out, int_attrs, float_attrs, *comm, _handles=mla_handles):
            h = _RecordingHandle(inp, out, int_attrs, is_mla=True)
            _handles.append((1, h))
            return h

        mla1_sess = MegaKernelMlaTorchSession(
            mla1_cfg,
            layer_idx=1,
            layer_ordinal=1,
            static_weights={},
            buffer_pool=pool,
            op=None,
            prepare_fn=_prep_mla,
            supports_tbatch_fusion=True,
        )

        class _KdaBe:
            def __init__(self, sess):
                self.session = sess

            def validate_static_once(self, _l):
                return None

            def __call__(self, *a, **kw):
                raise AssertionError("graph capture must not invoke eager backend")

        kda0_be = _KdaBe(kda0_sess)
        mla1_be = MegaKernelMlaBackend(mla1_sess, {})
        mla1_be.validate_static_once = lambda _l: None
        kda2_be = _KdaBe(kda2_sess)

        md, pos = _make_mla_mtp_attn_metadata(
            mla1,
            actual_rows=3,
            padded_rows=B,
            tokens_per_req=tpr,
            seq_lens=[1, 2, 20],  # includes short-prompt seq_len=1,2 to verify clamp(min=1)!
            tail_bs=ring_cap,
        )
        runner = types.SimpleNamespace(
            device=dev,
            vllm_config=types.SimpleNamespace(
                speculative_config=types.SimpleNamespace(enable_adaptive_verification=False),
                cache_config=types.SimpleNamespace(use_replayssm=False, block_size=128),
                model_config=types.SimpleNamespace(max_model_len=4096),
            ),
            kv_cache_config=None,
            model=None,
            model_state=types.SimpleNamespace(attn_metadata=md),
            input_buffers=types.SimpleNamespace(positions=pos),
        )
        ctrl = _GRAPH.MegaKernelGraphController(
            runner=runner,
            gate=types.SimpleNamespace(),
            coordinator=None,
            pool=pool,
            layer_entries=[(kda0, kda0_be), (mla1, mla1_be), (kda2, kda2_be)],
            abi=abi,
            world=16,
            control_device=dev,
            control_group="ctrl",
            dp_size=1,
            manager_cls=type("_MgrK31", (), {"capture": lambda *a: None, "run_fullgraph": lambda *a: None}),
            direct_live_ssm=True,
            fast_full_graph_replay=True,
            mla_require_sync_status=False,
            enable_mtp_tbatch_fusion=True,
        )
        desc = _make_desc(B, tpr)
        fake_npu = types.SimpleNamespace(current_stream=lambda _d: types.SimpleNamespace(npu_stream=801))
        with (
            patch.object(torch, "npu", fake_npu, create=True),
            patch.object(_GRAPH, "agree_preflight", return_value=True),
            patch.object(_GRAPH.dist, "all_reduce", lambda *a, **k: None),
            patch.object(_GRAPH, "agree_or_abort", side_effect=_pass_or_raise),
        ):
            plan = ctrl.prepare_capture_plan(desc, types.SimpleNamespace(npu_stream=801))
        assert plan is not None
        assert plan.tbatch_fusion is True
        assert plan.kda_tbatch_fusion is True
        assert plan.mla_tbatch_fusion is True
        assert plan.is_single_launch_plan is True
        # KDA Key-31 uses rollback-safe provisional [M] state + batched commit (handles any accepted[b] in 1..T).
        assert plan.direct_live_ssm is False
        # Zero-copy inter-layer direct_prev links unlocked for ALL consecutive layers (0->1 and 1->2)!
        assert plan.direct_prev_layers == frozenset({1, 2})
        # Unified single-launch status slabs unlocked!
        assert plan.status_slab_view is not None
        assert plan.mla_status_slab_view is not None and int(plan.mla_status_slab_view.numel()) == 8
        # Compact mHC exit unlocked on exit KDA layer 2!
        assert plan.layer_bindings[2].compact_mhc_exit is True
        # Key-31 ABI verification:
        # KDA matches wt-kda-key31-nb exact 45-input / 50-output / 9-int-attr ABI with tBatch in prop_rounds[20:22]!
        # MLA matches wt-mtp-ops exact 51-input / 7-output / 16-int-attr ABI with int_attrs[0] == 1 | (T << 4)!
        base_prop = _COLLECTIVES.admission_control(1, 16, True, routed_moe_tp=True)
        expected_prop = _ABI.pack_kda_propagation_rounds(base_prop, tokens_per_req=tpr)
        assert expected_prop == (base_prop | (tpr << 20))
        assert len(kda_handles) == 2
        for _, kh in kda_handles:
            assert len(kh.inputs) == 45
            assert len(kh.outputs) == 50
            assert len(kh.int_attrs) == 9
            assert kh.propagation_rounds == expected_prop
            assert tuple(kh.inputs[10].shape) == (M, 3, 384)  # prov_conv [M, 3, 384*H]
            assert tuple(kh.inputs[12].shape) == (M, 1, 128, 128)  # prov_rec [M, H, 128, 128]
            assert tuple(kh.inputs[14].shape) == (M, 2)  # state_indices [M, 2]
        assert len(mla_handles) == 1
        assert len(mla_handles[0][1].inputs) == 51
        assert len(mla_handles[0][1].outputs) == 7
        assert len(mla_handles[0][1].int_attrs) == 16
        assert mla_handles[0][1].int_attrs[0] == _ABI.pack_mla_mode_attr(1, tokens_per_req=tpr)
        assert mla_handles[0][1].int_attrs[0] == (1 | (tpr << 4))
        # MLA metadata buffers: flat [M] token arrays + request-indexed [B, ...] block_table!
        mb = plan.layer_bindings[1]
        assert tuple(mb.row_valid_buf.shape) == (M,)
        assert tuple(mb.seq_lens_buf.shape) == (M,)
        assert tuple(mb.slot_mapping_buf.shape) == (M,)
        assert tuple(mb.block_table_buf.shape)[0] == B
        assert mb.spec_seq_lens_buf is None
        # Zero-copy bank aliasing KDA0 -> MLA1 -> KDA2!
        assert mb.x_buf.data_ptr() == plan.layer_bindings[0].bank.non_status[37].data_ptr()
        assert plan.layer_bindings[2].input_list[0].data_ptr() == mb.bank.non_status[15].data_ptr()

        # Seed distinct non-zero conv_state & recurrent_state to verify rollback-safe gather & commit!
        spec_rec_slots_t = torch.arange(1, 1 + 3 * tpr, dtype=torch.int64).view(3, tpr)
        conv_offsets_t = torch.tensor([0, 1, tpr - 1], dtype=torch.int64)
        rec_init_slots_t = spec_rec_slots_t.gather(1, conv_offsets_t.unsqueeze(1)).squeeze(1)
        kda0_conv, kda0_rec = kda0.self_attn.kv_cache
        kda2_conv, kda2_rec = kda2.self_attn.kv_cache
        for b_idx, c_slot in enumerate((2, 5, 7)):
            r_init_slot = int(rec_init_slots_t[b_idx].item())
            for tap in range(2 + tpr):
                kda0_conv[c_slot, tap].fill_(float(10 * b_idx + tap))
                kda2_conv[c_slot, tap].fill_(float(10 * b_idx + tap))
            kda0_rec[r_init_slot].fill_(float(50 + b_idx))
            kda2_rec[r_init_slot].fill_(float(50 + b_idx))
        # Guard an unused slot (slot 15) to verify padded row 3 never mutates live cache!
        kda0_conv[15].fill_(-7.0)
        kda0_rec[15].fill_(-9.0)

        # Stage replay metadata & run all 3 layers via adapters -> assert SINGLE launch (run_count == 1) per layer!
        a0 = _ADAPTER.DecodeLayerAdapter(kda0_be, lambda *a: False, lambda: "full_graph", lambda _l: False)
        a1 = MlaDecodeLayerAdapter(mla1_be, decode_evidence=lambda _l: False)
        a2 = _ADAPTER.DecodeLayerAdapter(kda2_be, lambda *a: False, lambda: "full_graph", lambda _l: False)
        a0.install(kda0, use_custom_op=False, graph_controller=ctrl)
        a1.install(mla1, use_custom_op=False, graph_controller=ctrl)
        a2.install(kda2, use_custom_op=False, graph_controller=ctrl)

        mla_meta = _ADAPTER.extract_mla_step_metadata(mla1, md, pos, actual_rows=3, max_rows=B, tokens_per_req=tpr)
        kda0_dec = types.SimpleNamespace(
            is_mla=False,
            actual_rows=3,
            rows=B,
            conv_state=kda0_conv,
            recurrent_state=kda0_rec,
            conv_writeback=None,
            conv_slots_i64=torch.tensor([2, 5, 7], dtype=torch.int64),
            recurrent_slots_i64=rec_init_slots_t,
            conv_offsets_i64=conv_offsets_t,
            spec_rec_slots_i64=spec_rec_slots_t,
            conv_cap=16,
            rec_cap=16,
        )
        kda2_dec = types.SimpleNamespace(
            is_mla=False,
            actual_rows=3,
            rows=B,
            conv_state=kda2_conv,
            recurrent_state=kda2_rec,
            conv_writeback=None,
            conv_slots_i64=torch.tensor([2, 5, 7], dtype=torch.int64),
            recurrent_slots_i64=rec_init_slots_t,
            conv_offsets_i64=conv_offsets_t,
            spec_rec_slots_i64=spec_rec_slots_t,
            conv_cap=16,
            rec_cap=16,
        )
        per_layer_dec = [
            (kda0, kda0_dec),
            (mla1, types.SimpleNamespace(is_mla=True, mla_meta=mla_meta, actual_rows=3, rows=B, tokens_per_req=tpr)),
            (kda2, kda2_dec),
        ]
        ctrl._stage_replay_buffers(plan, per_layer_dec)
        # Verify Key-31 flat causal seq_lens with short-prompt clamp>=1 and pad=0!
        expected_flat_seqs = []
        for base_s in (1, 2, 20):
            for t in range(tpr):
                expected_flat_seqs.append(max(1, base_s - ((tpr - 1) - t)))
        expected_flat_seqs.extend([0] * tpr)
        assert mb.seq_lens_buf.tolist() == expected_flat_seqs
        assert mb.row_valid_buf.tolist() == [1] * (3 * tpr) + [0] * tpr
        # Verify bucket shared state_indices [M, 2] has [0..3*T-1] active and [3*T..M-1] padded with -1!
        si_m = plan.bucket.shared_inputs["state_indices"]
        assert si_m[: 3 * tpr].tolist() == [[i, i] for i in range(3 * tpr)]
        assert si_m[3 * tpr :].tolist() == [[-1, -1]] * tpr

        tok = ctrl._active_capture_plan.set(plan)
        try:
            with patch.object(torch, "npu", fake_npu, create=True):
                h0, r0, p0, c0 = kda0.forward(pos, torch.ones((M, 4096), dtype=torch.bfloat16))
                h1, r1, p1, c1 = mla1.forward(pos, h0, r0, p0, c0)
                h2, r2, p2, c2 = kda2.forward(pos, h1, r1, p1, c1)
        finally:
            ctrl._active_capture_plan.reset(tok)
        assert tuple(h2.shape) == (M, 4096) and tuple(r2.shape) == (M, 4, 4096)
        assert tuple(p2.shape) == (M, 4, 1) and tuple(c2.shape) == (M, 4, 4)
        # ZERO unroll: every layer launched EXACTLY ONCE (not T times)!
        assert kda_handles[0][1].run_count == 1
        assert mla_handles[0][1].run_count == 1
        assert kda_handles[1][1].run_count == 1

        # Commit replay -> verify status check + exact committed conv_state (2+T taps) & spec_rec_slots!
        with (
            patch.object(_GRAPH.dist, "all_reduce", lambda *a, **k: None),
            patch.object(torch.distributed, "all_reduce", lambda *a, **k: None),
        ):
            ctrl._commit_replay(plan, per_layer_dec)
        assert plan.verified_once is True
        for b_idx, (c_slot, off) in enumerate(((2, 0), (5, 1), (7, tpr - 1))):
            # conv_state[c_slot] must be [h1, h2, tok0, tok1, ..., tok_{T-1}] where h1=10*b+off+1, h2=10*b+off+2
            expected_taps = [float(10 * b_idx + off + 1), float(10 * b_idx + off + 2)] + [
                float(100 + b_idx * 10 + t) for t in range(tpr)
            ]
            actual_taps = [float(kda0_conv[c_slot, tap, 0].item()) for tap in range(2 + tpr)]
            assert actual_taps == expected_taps, f"tpr={tpr} b={b_idx}: {actual_taps} != {expected_taps}"
            for t in range(tpr):
                r_slot = int(spec_rec_slots_t[b_idx, t].item())
                assert float(kda0_rec[r_slot, 0, 0, 0].item()) == float(50 + b_idx + t + 1)
        assert float(kda0_conv[15, 0, 0].item()) == -7.0
        assert float(kda0_rec[15, 0, 0, 0].item()) == -9.0

        # Verify Mode-B checkpoint_replay commit hook dispatches across KDA layers (no-op in Mode-A)
        assert ctrl.commit_checkpoint_replay(plan, torch.ones((B,), dtype=torch.int32), commit_fn=lambda *a: None) == 0
        replay_commits = []
        plan.kda_state_commit_mode = "checkpoint_replay"
        n_comm = ctrl.commit_checkpoint_replay(
            plan,
            torch.ones((B,), dtype=torch.int32),
            commit_fn=lambda lyr, bnd, acc, _rc=replay_commits: _rc.append((lyr.layer_idx, int(acc.numel()))),
        )
        assert n_comm == 2 and replay_commits == [(0, B), (2, B)]
        plan.kda_state_commit_mode = "direct_spec_slots"

        # Clean close
        with patch.object(_SESSION, "agree_or_abort", side_effect=_pass_or_raise):
            kda0_sess.close()
            kda2_sess.close()
            mla1_sess.close()

    # --- Part B: Automatic seamless fallback when M > 256 or extension lacks Key-31 ---
    for case_name, num_reqs, tpr, ext_tbatch in (
        ("overflow_m_gt_256", 65, 4, True),  # M=260 > 256 -> unrolled fallback!
        ("no_key31_extension", 4, 3, False),  # extension lacks Key-31 -> unrolled fallback!
    ):
        pool_fb = SharedStepBufferPool(dev, max_cached_geometries=8, control_device=dev)
        ring_cap = 4 + (tpr - 1)
        fb_mla_handles: list[_RecordingHandle] = []
        mla_fb = _make_readiness_mla_layer(layer_idx=1, ep_rank=0, ep_world=16, tp_rank=0, tp_size=16)
        mla_fb.num_hidden_layers = 45
        mla_fb.self_attn.mla_attn.mla_attn.kv_cache = [torch.zeros((8, 128, 512), dtype=torch.bfloat16)]
        mla_fb.self_attn.indexer.k_cache.kv_cache = [torch.zeros((8, 128, 128), dtype=torch.bfloat16)]
        mla_fb.self_attn.indexer.tail_cache.kv_cache = [torch.zeros((8, ring_cap, 256), dtype=torch.float32)]
        mla_fb_sess = MegaKernelMlaTorchSession(
            MlaSessionConfig(
                tp_group_name="tp",
                ep_group_name="ep",
                tp_algorithm="a",
                ep_algorithm="b",
                ep_rank=0,
                ep_world=1,
                tp_world=16,
                routed_moe_tp=True,
                compute_device=dev,
                mla_mode=1,
                enable_mhc=True,
                kda_heads_for_bank=1,
                enable_mtp_tbatch_fusion=True,
            ),
            layer_idx=1,
            layer_ordinal=0,
            static_weights={},
            buffer_pool=pool_fb,
            op=None,
            prepare_fn=lambda inp, out, ia, fa, *c, _h=fb_mla_handles: (
                _h.append(_RecordingHandle(inp, out, ia, is_mla=True)) or _h[-1]
            ),
            supports_tbatch_fusion=ext_tbatch,
        )
        mla_fb_be = MegaKernelMlaBackend(mla_fb_sess, {})
        mla_fb_be.validate_static_once = lambda _l: None
        runner_fb = types.SimpleNamespace(
            device=dev,
            vllm_config=types.SimpleNamespace(
                speculative_config=types.SimpleNamespace(enable_adaptive_verification=False),
                cache_config=types.SimpleNamespace(use_replayssm=False, block_size=128),
                model_config=types.SimpleNamespace(max_model_len=4096),
            ),
            kv_cache_config=None,
            model=None,
            model_state=types.SimpleNamespace(attn_metadata={}),
        )
        ctrl_fb = _GRAPH.MegaKernelGraphController(
            runner=runner_fb,
            gate=types.SimpleNamespace(),
            coordinator=None,
            pool=pool_fb,
            layer_entries=[(mla_fb, mla_fb_be)],
            abi=abi,
            world=16,
            control_device=dev,
            control_group="ctrl",
            dp_size=1,
            manager_cls=type("_MgrFb", (), {"capture": lambda *a: None, "run_fullgraph": lambda *a: None}),
            direct_live_ssm=True,
            fast_full_graph_replay=True,
            enable_mtp_tbatch_fusion=True,
        )
        desc_fb = _make_desc(num_reqs, tpr)
        fake_npu = types.SimpleNamespace(current_stream=lambda _d: types.SimpleNamespace(npu_stream=802))
        with (
            patch.object(torch, "npu", fake_npu, create=True),
            patch.object(_GRAPH, "agree_preflight", return_value=True),
            patch.object(_GRAPH.dist, "all_reduce", lambda *a, **k: None),
            patch.object(_GRAPH, "agree_or_abort", side_effect=_pass_or_raise),
        ):
            plan_fb = ctrl_fb.prepare_capture_plan(desc_fb, types.SimpleNamespace(npu_stream=802))
        assert plan_fb is not None, case_name
        assert plan_fb.tbatch_fusion is False, case_name
        assert plan_fb.mla_tbatch_fusion is False, case_name
        assert plan_fb.layer_bindings[1].spec_seq_lens_buf is not None, case_name
        assert len(fb_mla_handles[-1].int_attrs) == 16, case_name
        assert fb_mla_handles[-1].int_attrs[0] == 1, case_name
        mla_fb_sess.close()

    # --- Part C: Hybrid Key-31 (MLA Key-31 single-launch + KDA Key-30 unrolled) + real wt-mtp-ops loader probe ---
    assert _ABI.pack_mla_mode_attr(1) == 1
    assert _ABI.pack_mla_mode_attr(1, tokens_per_req=2) == 0x21
    assert _ABI.pack_mla_mode_attr(1, tokens_per_req=3) == 0x31
    assert _ABI.pack_mla_mode_attr(1, tokens_per_req=4) == 0x41
    assert _ABI.pack_mla_mode_attr(1, tokens_per_req=4, skip_topk=True) == 0x141
    assert _ABI.pack_mla_mode_attr(1, tokens_per_req=4, export_topk=True) == 0x241
    with pytest.raises(ValueError, match="cannot both be True"):
        _ABI.pack_mla_mode_attr(1, skip_topk=True, export_topk=True)
    with pytest.raises(ValueError, match="tokens_per_req"):
        _ABI.pack_mla_mode_attr(1, tokens_per_req=5)

    # Probe loader on exact wt-kda-key31-nb lightning_glm_kda_moe.py surface (repeatable executor, no supports_tbatch)
    ops_kda_mod = types.ModuleType("wt_kda_key31_ext")
    ops_kda_mod.supports_repeatable_executor = lambda: True  # type: ignore[attr-defined]
    ops_kda_mod.supports_strided_live_ssm = lambda: True  # type: ignore[attr-defined]
    ops_kda_mod.prepare_lightning_glm_kda_moe = lambda *a, **k: None  # type: ignore[attr-defined]
    ops_kda_mod.lightning_glm_kda_moe_out = lambda *a, **k: a[1]  # type: ignore[attr-defined]
    prev_kda_tbatch = _SESSION._MC2_EXTENSION_SUPPORTS_TBATCH
    try:
        fake_kda_ns = types.SimpleNamespace(lightning_glm_kda_moe_out=ops_kda_mod.lightning_glm_kda_moe_out)
        with (
            patch.dict(
                sys.modules,
                {"cann_ops_transformer_custom.ops.glm.lightning_glm_kda_moe.lightning_glm_kda_moe": ops_kda_mod},
            ),
            patch.object(torch.ops, "cann_ops_transformer", fake_kda_ns, create=True),
        ):
            _SESSION.load_torch_mc2_extension(load_module=False)
        assert _SESSION.mc2_extension_supports_tbatch() is True
        ops_kda_mod.supports_tbatch_fusion = lambda: False  # type: ignore[attr-defined]
        with (
            patch.dict(
                sys.modules,
                {"cann_ops_transformer_custom.ops.glm.lightning_glm_kda_moe.lightning_glm_kda_moe": ops_kda_mod},
            ),
            patch.object(torch.ops, "cann_ops_transformer", fake_kda_ns, create=True),
        ):
            _SESSION.load_torch_mc2_extension(load_module=False)
        assert _SESSION.mc2_extension_supports_tbatch() is False
    finally:
        _SESSION._MC2_EXTENSION_SUPPORTS_TBATCH = prev_kda_tbatch

    # Probe loader on exact wt-mtp-ops lightning_glm_mla_moe.py surface (16 int_attrs, 7 float_attrs)
    ops_mla_mod = types.ModuleType("wt_mtp_ops_mla_ext")
    ops_mla_mod.max_int_attrs = 16  # type: ignore[attr-defined]
    ops_mla_mod.max_float_attrs = 7  # type: ignore[attr-defined]
    ops_mla_mod.supports_tp_world_size = lambda: True  # type: ignore[attr-defined]
    ops_mla_mod.supports_idx_k_norm_eps = lambda: True  # type: ignore[attr-defined]
    ops_mla_mod.supports_repeatable_executor = lambda: True  # type: ignore[attr-defined]
    ops_mla_mod.prepare_lightning_glm_mla_moe = lambda *a, **k: None  # type: ignore[attr-defined]
    ops_mla_mod.lightning_glm_mla_moe_out = lambda *a, **k: a[1]  # type: ignore[attr-defined]
    prev_flags = (
        _MLA_SESSION._MLA_EXTENSION_SUPPORTS_TP_WORLD_SIZE,
        _MLA_SESSION._MLA_EXTENSION_CAPABILITY_DECLARED,
        _MLA_SESSION._MLA_EXTENSION_SUPPORTS_IDX_K_NORM_EPS,
        _MLA_SESSION._MLA_EXTENSION_SUPPORTS_TBATCH,
        _MLA_SESSION._MLA_EXTENSION_SUPPORTS_SKIP_TOPK,
        _MLA_SESSION._MLA_EXTENSION_SUPPORTS_EXTERNAL_TOPK_IO,
    )
    try:
        fake_ops_ns = types.SimpleNamespace(lightning_glm_mla_moe_out=ops_mla_mod.lightning_glm_mla_moe_out)
        with (
            patch.dict(
                sys.modules,
                {"cann_ops_transformer_custom.ops.glm.lightning_glm_mla_moe.lightning_glm_mla_moe": ops_mla_mod},
            ),
            patch.object(torch.ops, "cann_ops_transformer", fake_ops_ns, create=True),
        ):
            _MLA_SESSION.load_torch_mla_extension(load_module=False)
        assert _MLA_SESSION.mla_extension_supports_tp_world_size() is True
        assert _MLA_SESSION.mla_extension_supports_idx_k_norm_eps() is True
        assert _MLA_SESSION.mla_extension_supports_tbatch() is True
        assert _MLA_SESSION.mla_extension_supports_skip_topk() is False
        assert _MLA_SESSION.mla_extension_supports_external_topk_io() is False
    finally:
        (
            _MLA_SESSION._MLA_EXTENSION_SUPPORTS_TP_WORLD_SIZE,
            _MLA_SESSION._MLA_EXTENSION_CAPABILITY_DECLARED,
            _MLA_SESSION._MLA_EXTENSION_SUPPORTS_IDX_K_NORM_EPS,
            _MLA_SESSION._MLA_EXTENSION_SUPPORTS_TBATCH,
            _MLA_SESSION._MLA_EXTENSION_SUPPORTS_SKIP_TOPK,
            _MLA_SESSION._MLA_EXTENSION_SUPPORTS_EXTERNAL_TOPK_IO,
        ) = prev_flags

    # Hybrid 3-layer KDA0 -> MLA1 -> KDA2 FULL graph: KDA unrolled Key-30 (B=4) + MLA Key-31 single-launch (M=12)!
    pool_hyb = SharedStepBufferPool(dev, max_cached_geometries=8, control_device=dev)
    B_hyb, tpr_hyb = 4, 3
    M_hyb = B_hyb * tpr_hyb
    ring_cap_hyb = 4 + (tpr_hyb - 1)
    hyb_kda_handles: list[tuple[int, _RecordingHandle]] = []
    hyb_mla_handles: list[tuple[int, _RecordingHandle]] = []

    hkda0 = _make_fake_kda_layer(layer_idx=0, ep_rank=0, ep_world=16, tp_rank=0, tp_size=16)
    hkda0.self_attn.pcp_size = 1
    hkda0.self_attn.projection_tp = None
    hkda0.self_attn.kv_cache = (
        torch.zeros((16, 2 + tpr_hyb, 384), dtype=torch.bfloat16),
        torch.zeros((16, 1, 128, 128), dtype=torch.float32),
    )
    hmla1 = _make_readiness_mla_layer(layer_idx=1, ep_rank=0, ep_world=16, tp_rank=0, tp_size=16)
    hmla1.num_hidden_layers = 45
    hmla1.self_attn.mla_attn.mla_attn.kv_cache = [torch.zeros((16, 128, 512), dtype=torch.bfloat16)]
    hmla1.self_attn.indexer.k_cache.kv_cache = [torch.zeros((16, 128, 128), dtype=torch.bfloat16)]
    hmla1.self_attn.indexer.tail_cache.kv_cache = [torch.zeros((8, ring_cap_hyb, 256), dtype=torch.float32)]
    hkda2 = _make_fake_kda_layer(layer_idx=2, ep_rank=0, ep_world=16, tp_rank=0, tp_size=16)
    hkda2.self_attn.pcp_size = 1
    hkda2.self_attn.projection_tp = None
    hkda2.self_attn.kv_cache = (
        torch.zeros((16, 2 + tpr_hyb, 384), dtype=torch.bfloat16),
        torch.zeros((16, 1, 128, 128), dtype=torch.float32),
    )

    hkda0_sess = _make_kda_session(pool_hyb, 0, 0, hyb_kda_handles, supports_tbatch=False)
    hkda2_sess = _make_kda_session(pool_hyb, 2, 2, hyb_kda_handles, supports_tbatch=False)
    hmla1_sess = MegaKernelMlaTorchSession(
        MlaSessionConfig(
            tp_group_name="tp",
            ep_group_name="ep",
            tp_algorithm="a",
            ep_algorithm="b",
            ep_rank=0,
            ep_world=1,
            tp_world=16,
            routed_moe_tp=True,
            compute_device=dev,
            mla_mode=1,
            enable_mhc=True,
            kda_heads_for_bank=1,
            enable_mtp_tbatch_fusion=True,
        ),
        layer_idx=1,
        layer_ordinal=1,
        static_weights={},
        buffer_pool=pool_hyb,
        op=None,
        prepare_fn=lambda inp, out, ia, fa, *c, _h=hyb_mla_handles: (
            _h.append((1, _RecordingHandle(inp, out, ia, is_mla=True))) or _h[-1][1]
        ),
        supports_tbatch_fusion=True,
    )

    class _HybKdaBe:
        def __init__(self, sess):
            self.session = sess

        def validate_static_once(self, _l):
            return None

        def __call__(self, *a, **kw):
            raise AssertionError("graph capture must not invoke eager backend")

    hkda0_be = _HybKdaBe(hkda0_sess)
    hmla1_be = MegaKernelMlaBackend(hmla1_sess, {})
    hmla1_be.validate_static_once = lambda _l: None
    hkda2_be = _HybKdaBe(hkda2_sess)

    md_hyb, pos_hyb = _make_mla_mtp_attn_metadata(
        hmla1, actual_rows=3, padded_rows=B_hyb, tokens_per_req=tpr_hyb, seq_lens=[2, 10, 20], tail_bs=ring_cap_hyb
    )
    runner_hyb = types.SimpleNamespace(
        device=dev,
        vllm_config=types.SimpleNamespace(
            speculative_config=types.SimpleNamespace(enable_adaptive_verification=False),
            cache_config=types.SimpleNamespace(use_replayssm=False, block_size=128),
            model_config=types.SimpleNamespace(max_model_len=4096),
        ),
        kv_cache_config=None,
        model=None,
        model_state=types.SimpleNamespace(attn_metadata=md_hyb),
        input_buffers=types.SimpleNamespace(positions=pos_hyb),
    )
    ctrl_hyb = _GRAPH.MegaKernelGraphController(
        runner=runner_hyb,
        gate=types.SimpleNamespace(),
        coordinator=None,
        pool=pool_hyb,
        layer_entries=[(hkda0, hkda0_be), (hmla1, hmla1_be), (hkda2, hkda2_be)],
        abi=abi,
        world=16,
        control_device=dev,
        control_group="ctrl",
        dp_size=1,
        manager_cls=type("_MgrHyb", (), {"capture": lambda *a: None, "run_fullgraph": lambda *a: None}),
        direct_live_ssm=True,
        fast_full_graph_replay=True,
        mla_require_sync_status=False,
        enable_mtp_tbatch_fusion=True,
    )
    desc_hyb = _make_desc(B_hyb, tpr_hyb)
    fake_npu_hyb = types.SimpleNamespace(current_stream=lambda _d: types.SimpleNamespace(npu_stream=809))
    with (
        patch.object(torch, "npu", fake_npu_hyb, create=True),
        patch.object(_GRAPH, "agree_preflight", return_value=True),
        patch.object(_GRAPH.dist, "all_reduce", lambda *a, **k: None),
        patch.object(_GRAPH, "agree_or_abort", side_effect=_pass_or_raise),
    ):
        plan_hyb = ctrl_hyb.prepare_capture_plan(desc_hyb, types.SimpleNamespace(npu_stream=809))
    assert plan_hyb is not None
    assert plan_hyb.kda_tbatch_fusion is False
    assert plan_hyb.mla_tbatch_fusion is True
    assert plan_hyb.tbatch_fusion is False
    assert plan_hyb.bucket_key == (B_hyb, 809)
    assert plan_hyb.extra_bucket_keys == ((M_hyb, 809),)
    assert pool_hyb._buckets[(B_hyb, 809)].pinned is True
    assert pool_hyb._buckets[(M_hyb, 809)].pinned is True
    assert plan_hyb.direct_prev_layers == frozenset()
    assert plan_hyb.mla_status_slab_view is not None and int(plan_hyb.mla_status_slab_view.numel()) == 8
    # KDA stays strictly 45-input / 9-int-attr Key-30; MLA uses 51-input / 7-output / 16-int-attr Key-31 (0x31)!
    for _, kh in hyb_kda_handles:
        assert len(kh.inputs) == 45 and len(kh.int_attrs) == 9
    assert len(hyb_mla_handles) == 1
    assert len(hyb_mla_handles[0][1].inputs) == 51
    assert len(hyb_mla_handles[0][1].outputs) == 7
    assert len(hyb_mla_handles[0][1].int_attrs) == 16
    assert hyb_mla_handles[0][1].int_attrs[0] == 0x31

    ha0 = _ADAPTER.DecodeLayerAdapter(hkda0_be, lambda *a: False, lambda: "full_graph", lambda _l: False)
    ha1 = MlaDecodeLayerAdapter(hmla1_be, decode_evidence=lambda _l: False)
    ha2 = _ADAPTER.DecodeLayerAdapter(hkda2_be, lambda *a: False, lambda: "full_graph", lambda _l: False)
    ha0.install(hkda0, use_custom_op=False, graph_controller=ctrl_hyb)
    ha1.install(hmla1, use_custom_op=False, graph_controller=ctrl_hyb)
    ha2.install(hkda2, use_custom_op=False, graph_controller=ctrl_hyb)

    hmla_meta = _ADAPTER.extract_mla_step_metadata(
        hmla1, md_hyb, pos_hyb, actual_rows=3, max_rows=B_hyb, tokens_per_req=tpr_hyb
    )
    hkda_dec = types.SimpleNamespace(
        is_mla=False,
        actual_rows=3,
        rows=B_hyb,
        conv_slots_i64=torch.tensor([2, 5, 7], dtype=torch.int64),
        recurrent_slots_i64=torch.tensor([1, 4, 6], dtype=torch.int64),
        conv_offsets_i64=torch.tensor([0, 1, 2], dtype=torch.int64),
        spec_rec_slots_i64=torch.arange(1, 1 + 3 * tpr_hyb, dtype=torch.int64).view(3, tpr_hyb),
    )
    hyb_per_layer = [
        (hkda0, hkda_dec),
        (
            hmla1,
            types.SimpleNamespace(is_mla=True, mla_meta=hmla_meta, actual_rows=3, rows=B_hyb, tokens_per_req=tpr_hyb),
        ),
        (hkda2, hkda_dec),
    ]
    ctrl_hyb._stage_replay_buffers(plan_hyb, hyb_per_layer)
    tok_h = ctrl_hyb._active_capture_plan.set(plan_hyb)
    try:
        with patch.object(torch, "npu", fake_npu_hyb, create=True):
            hh0, hr0, hp0, hc0 = hkda0.forward(pos_hyb, torch.ones((M_hyb, 4096), dtype=torch.bfloat16))
            hh1, hr1, hp1, hc1 = hmla1.forward(pos_hyb, hh0, hr0, hp0, hc0)
            hh2, hr2, hp2, hc2 = hkda2.forward(pos_hyb, hh1, hr1, hp1, hc1)
    finally:
        ctrl_hyb._active_capture_plan.reset(tok_h)
    assert tuple(hh2.shape) == (M_hyb, 4096) and tuple(hr2.shape) == (M_hyb, 4, 4096)
    assert tuple(hp2.shape) == (M_hyb, 4, 1) and tuple(hc2.shape) == (M_hyb, 4, 4)
    # KDA runs T=3 unrolled Key-30; MLA runs EXACTLY ONCE on Key-31!
    assert hyb_kda_handles[0][1].run_count == tpr_hyb
    assert hyb_mla_handles[0][1].run_count == 1
    assert hyb_kda_handles[1][1].run_count == tpr_hyb
    # Verify v0.36.0 1-arg create_forward_fn(desc) without positional warmup succeeds!
    seen_capture_plans: list[Any] = []
    wrapped_v036 = ctrl_hyb._wrap_create_forward_fn(
        types.SimpleNamespace(),
        lambda d: lambda: seen_capture_plans.append(ctrl_hyb.active_capture_plan()),
    )
    with patch.object(torch, "npu", fake_npu_hyb, create=True):
        fn_v036 = wrapped_v036(desc_hyb)
        fn_v036()
    assert len(seen_capture_plans) == 1 and seen_capture_plans[0] is plan_hyb

    # Verify eager T>1 defers cleanly to FULL ACLGraph in StepDecodeCoordinator.preflight_all_layers!
    eager_coord = _ADAPTER.StepDecodeCoordinator(
        gate=types.SimpleNamespace(),
        pool=pool_hyb,
        control_device=dev,
        control_group="ctrl",
        layer_entries=[(hkda0, hkda0_be)],
        defer_state_commit=True,
    )
    eager_dec = types.SimpleNamespace(rows=2, actual_rows=2, tokens_per_req=3)
    with (
        patch.object(_ADAPTER, "prepare_decode_inputs", return_value=eager_dec),
        patch.object(hkda0_be, "validate", lambda *a, **k: None, create=True),
        patch.object(_ADAPTER, "coordinate_layer_preflight", side_effect=lambda err, *a, **k: err is None),
    ):
        acc_eager, _, err_eager = eager_coord.preflight_all_layers(
            first_layer=hkda0,
            forward_context=types.SimpleNamespace(),
            hidden_states=torch.zeros((6, 4096), dtype=torch.bfloat16),
            residual=None,
            post=None,
            comb=None,
            execution_mode="eager",
            scheduler_pure_decode=True,
            step_cache={},
            expected_physical_rows=2,
            expected_actual_rows=2,
            expected_tokens_per_req=3,
        )
    assert acc_eager is False and isinstance(err_eager, _ADAPTER.UnsupportedDecode)

    with patch.object(_SESSION, "agree_or_abort", side_effect=_pass_or_raise):
        hkda0_sess.close()
        hkda2_sess.close()
        hmla1_sess.close()


def test_sprint1_key31_layer45_mtp_skip_topk_and_export_topk():
    """Sprint 1 Key-31: Layer 45 MTP step0 export_topk + step1+ skip_topk routing and native fallback."""
    dev = torch.device("cpu")
    pool = SharedStepBufferPool(dev, max_cached_geometries=8, control_device=dev)
    mtp_layer = _make_fake_mla_layer(layer_idx=45, is_mtp=True, ep_rank=0, ep_world=1, lh=4)
    kv = torch.zeros((8, 128, 512), dtype=torch.bfloat16)
    ik = torch.zeros((8, 128, 128), dtype=torch.bfloat16)
    it = torch.zeros((8, 8, 256), dtype=torch.float32)
    mtp_layer.self_attn.mla_attn.mla_attn.kv_cache = [kv]
    mtp_layer.self_attn.indexer.k_cache.kv_cache = [ik]
    mtp_layer.self_attn.indexer.tail_cache.kv_cache = [it]
    topk_buf = torch.full((16, 2176), 7, dtype=torch.int32)
    mtp_layer.self_attn.mla_attn.topk_indices_buffer = topk_buf
    mtp_layer.self_attn.mla_attn.skip_topk = False

    prepared_records: list[tuple[list[Any], list[torch.Tensor], list[int]]] = []

    class _MtpHandle:
        def __init__(self, inp, out, int_attrs):
            self.inp = inp
            self.out = out
            self.int_attrs = list(int_attrs)
            self.runs = 0
            prepared_records.append((inp, out, list(int_attrs)))

        def workspace(self):
            return None

        def run(self):
            self.runs += 1
            self.out[0].copy_(self.inp[0])
            self.out[1].copy_(self.inp[1])
            self.out[6].zero_()

        def close(self):
            pass

    mtp_cfg = MlaSessionConfig(
        tp_group_name="tp",
        ep_group_name="ep",
        tp_algorithm="a",
        ep_algorithm="b",
        ep_rank=0,
        ep_world=1,
        tp_world=16,
        routed_moe_tp=True,
        compute_device=dev,
        mla_mode=1,
        enable_mhc=False,
        enable_mtp_tbatch_fusion=True,
    )
    mtp_sess = MegaKernelMlaTorchSession(
        mtp_cfg,
        layer_idx=45,
        layer_ordinal=0,
        static_weights={},
        buffer_pool=pool,
        op=None,
        prepare_fn=lambda inp, out, ia, fa, *c: _MtpHandle(inp, out, ia),
        supports_tbatch_fusion=True,
        supports_skip_topk=False,
        supports_external_topk_io=False,
    )
    mtp_be = MegaKernelMlaBackend(mtp_sess, {})
    mtp_be.validate_static_once = lambda _l: None

    # Verify extract_mla_step_metadata gating with allow_skip_topk
    md, pos = _make_mla_mtp_attn_metadata(
        mtp_layer, actual_rows=4, padded_rows=4, tokens_per_req=1, seq_lens=[10, 12, 14, 16], tail_bs=8
    )
    mla_key = _ADAPTER._resolve_mla_metadata_key(mtp_layer.self_attn, mtp_layer.self_attn.mla_attn.mla_attn)
    md[mla_key].skip_topk = True
    with pytest.raises(_ADAPTER.UnsupportedDecode, match="skip_topk"):
        _ADAPTER.extract_mla_step_metadata(mtp_layer, md, pos, actual_rows=4, max_rows=4, allow_skip_topk=False)
    meta_allowed = _ADAPTER.extract_mla_step_metadata(
        mtp_layer, md, pos, actual_rows=4, max_rows=4, allow_skip_topk=True
    )
    assert meta_allowed["skip_topk"] is True

    # Install MlaDecodeLayerAdapter on Layer 45 mtp_block
    fallback_calls = [0]
    mtp_layer.forward = lambda positions, hidden_states, residual=None, post=None, comb=None: (
        fallback_calls.__setitem__(0, fallback_calls[0] + 1) or (hidden_states, hidden_states, None, None)
    )
    adapter = MlaDecodeLayerAdapter(
        mtp_be,
        decode_evidence=lambda _l: True,
        metadata_provider=lambda lyr, p: _ADAPTER.extract_mla_step_metadata(
            lyr,
            md,
            p,
            actual_rows=4,
            max_rows=4,
            allow_skip_topk=bool(mtp_sess.supports_skip_topk and mtp_sess.supports_external_topk_io),
        ),
    )
    adapter.install(mtp_layer, use_custom_op=False)

    # 1. Exact wt-mtp-ops 51-in / 7-out / 16-int-attr mode (supports_external_topk_io=False):
    # Step 0 runs Layer 45 Key-31 cleanly (enable_mhc=0, mla_mode=1, NEVER sets 0x100/0x200 on uninitialized workspace!)
    md[mla_key].skip_topk = False
    mtp_layer.self_attn.mla_attn.skip_topk = False
    mtp_layer._megakernel_skip_topk = False
    mtp_layer._megakernel_mtp_spec_step_index = 0
    mtp_layer._megakernel_topk_indices_buffer = topk_buf
    y_ops, r_ops, p_ops, c_ops = mtp_layer.forward(pos, torch.ones((4, 4096), dtype=torch.bfloat16), residual=None)
    assert tuple(y_ops.shape) == (4, 4096) and tuple(r_ops.shape) == (4, 4096) and p_ops is None and c_ops is None
    assert len(prepared_records) == 1
    inp_ops, out_ops, ia_ops = prepared_records[0]
    assert len(inp_ops) == 51 and len(out_ops) == 7 and len(ia_ops) == 16
    assert ia_ops[0] == 1 and ia_ops[1] == 0  # mla_mode=1, enable_mhc=0 -> Key-31 on wt-mtp-ops!
    # Step 1 with skip_topk=True safely falls back when external topk IO is absent!
    md[mla_key].skip_topk = True
    mtp_layer.self_attn.mla_attn.skip_topk = True
    mtp_layer._megakernel_skip_topk = True
    mtp_layer._megakernel_mtp_spec_step_index = 1
    _ = mtp_layer.forward(pos, torch.ones((4, 4096), dtype=torch.bfloat16), residual=None)
    assert fallback_calls[0] == 1

    # 2. Future external topk IO extension mode (supports_skip_topk=True, supports_external_topk_io=True):
    # Step 0 sets 0x200 (bit 9) and Step 1 sets 0x100 (bit 8) in int_attrs[0] (16 int_attrs, no tBatch collision)
    mtp_sess.supports_skip_topk = True
    mtp_sess.supports_external_topk_io = True
    md[mla_key].skip_topk = False
    mtp_layer.self_attn.mla_attn.skip_topk = False
    mtp_layer._megakernel_skip_topk = False
    mtp_layer._megakernel_mtp_spec_step_index = 0
    y0, r0, p0, c0 = mtp_layer.forward(pos, torch.ones((4, 4096), dtype=torch.bfloat16), residual=None)
    assert tuple(y0.shape) == (4, 4096) and tuple(r0.shape) == (4, 4096) and p0 is None and c0 is None
    assert len(prepared_records) == 2
    inp0, out0, ia0 = prepared_records[1]
    assert len(ia0) == 16
    assert ia0[0] == (1 | _ABI.MLA_MODE_ATTR_EXPORT_TOPK_BIT) == 0x201
    assert (ia0[0] & _ABI.MLA_MODE_ATTR_SKIP_TOPK_BIT) == 0
    assert len(inp0) == 52 and inp0[51] is None
    assert len(out0) == 8 and out0[7].data_ptr() == topk_buf.data_ptr()

    md[mla_key].skip_topk = True
    mtp_layer.self_attn.mla_attn.skip_topk = True
    mtp_layer._megakernel_skip_topk = True
    mtp_layer._megakernel_mtp_spec_step_index = 1
    y1, r1, p1, c1 = mtp_layer.forward(pos, torch.ones((4, 4096), dtype=torch.bfloat16), residual=None)
    assert tuple(y1.shape) == (4, 4096) and tuple(r1.shape) == (4, 4096) and p1 is None and c1 is None
    assert len(prepared_records) == 3
    inp1, out1, ia1 = prepared_records[2]
    assert len(ia1) == 16
    assert ia1[0] == (1 | _ABI.MLA_MODE_ATTR_SKIP_TOPK_BIT) == 0x101
    assert (ia1[0] & _ABI.MLA_MODE_ATTR_EXPORT_TOPK_BIT) == 0
    assert len(inp1) == 52 and inp1[51] is not None and inp1[51].data_ptr() == topk_buf.data_ptr()
    assert len(out1) == 7
    assert fallback_calls[0] == 1

    # Verify mtp.py source forwards spec_step_idx and mirrors skip_topk/topk_indices_buffer onto mtp_block
    mtp_src = (Path(__file__).resolve().parents[3] / "vllm_ascend" / "models" / "glm5next" / "mtp.py").read_text()
    assert "_megakernel_mtp_spec_step_index" in mtp_src
    assert "_megakernel_topk_indices_buffer" in mtp_src
    assert "_megakernel_skip_topk" in mtp_src

    mtp_sess.close()
