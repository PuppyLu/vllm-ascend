# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Unit tests for MegakernelMhcMlaMoe ABI, zero-copy weights, direct_link, and MTP contract."""

from __future__ import annotations

import importlib
import importlib.util
import sys
import types
from pathlib import Path

import torch


def _load_mla_modules() -> dict[str, types.ModuleType]:
    mod_names = (
        "mega_kernel_abi",
        "mega_kernel_collectives",
        "mega_kernel_scheduler",
        "mega_kernel_weights",
        "mega_kernel_torch_session",
        "mega_kernel_adapter",
        "mega_kernel_bootstrap",
    )
    if importlib.util.find_spec("vllm") is not None:
        return {name: importlib.import_module(f"vllm_ascend.models.glm5next.{name}") for name in mod_names}
    glm5next_dir = Path(__file__).resolve().parents[3] / "vllm_ascend/models/glm5next"
    root_dir = Path(__file__).resolve().parents[3]
    for pkg, pkg_path in (
        ("vllm_ascend", [str(root_dir / "vllm_ascend")]),
        ("vllm_ascend.models", [str(root_dir / "vllm_ascend/models")]),
        ("vllm_ascend.models.glm5next", [str(glm5next_dir)]),
    ):
        if pkg not in sys.modules:
            pkg_mod = types.ModuleType(pkg)
            pkg_mod.__path__ = pkg_path  # type: ignore[attr-defined]
            sys.modules[pkg] = pkg_mod
    loaded_mods: dict[str, types.ModuleType] = {}
    for name in mod_names:
        fq = f"vllm_ascend.models.glm5next.{name}"
        if fq in sys.modules:
            loaded_mods[name] = sys.modules[fq]
            continue
        spec = importlib.util.spec_from_file_location(fq, glm5next_dir / f"{name}.py")
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        sys.modules[fq] = mod
        spec.loader.exec_module(mod)
        loaded_mods[name] = mod
    return loaded_mods


_MODS = _load_mla_modules()
_ABI = _MODS["mega_kernel_abi"]
_ADAPTER = _MODS["mega_kernel_adapter"]
_SESSION = _MODS["mega_kernel_torch_session"]
_WEIGHTS = _MODS["mega_kernel_weights"]
_BOOTSTRAP = _MODS["mega_kernel_bootstrap"]

MLA_FLOAT_ATTR_NAMES = _ABI.MLA_FLOAT_ATTR_NAMES
MLA_INPUT_NAMES = _ABI.MLA_INPUT_NAMES
MLA_INT_ATTR_NAMES = _ABI.MLA_INT_ATTR_NAMES
MLA_OUTPUT_NAMES = _ABI.MLA_OUTPUT_NAMES
MLA_PROTOCOL = _ABI.MLA_PROTOCOL
expert_bank_digest = _ABI.expert_bank_digest
mla_output_specs = _ABI.mla_output_specs
MegaKernelMlaBackend = _ADAPTER.MegaKernelMlaBackend
MlaDecodeLayerAdapter = _ADAPTER.MlaDecodeLayerAdapter
MegaKernelMlaTorchSession = _SESSION.MegaKernelMlaTorchSession
MlaSessionConfig = _SESSION.MlaSessionConfig
SharedStepBufferPool = _SESSION.SharedStepBufferPool
map_mla_static_weights = _WEIGHTS.map_mla_static_weights


class _FakeUnquantizedMethod:
    pass


_FakeUnquantizedMethod.__name__ = "AscendUnquantizedFusedMoEMethod"
_FakeUnquantizedMethod.__module__ = "vllm_ascend.ops.fused_moe.routed_experts"


def _make_fake_mla_layer(*, layer_idx: int, is_mtp: bool, ep_rank: int = 0, ep_world: int = 2, lh: int = 8):
    """Build a minimal fake GLM-5.3-Flash MLA/MTP layer matching vLLM-Ascend weight and cache layouts."""
    H = 4096
    E_local = 288 // ep_world
    shared_w = 2048 // ep_world
    q_rank, kv_rank, qk_nope, v_dim = 1536, 512, 256, 256
    idx_h, idx_d, idx_kpool = 32, 128, 4

    layer = types.SimpleNamespace()
    layer.layer_idx = layer_idx
    layer.num_hidden_layers = 45
    layer.layer_kind = "mla"
    layer._mlp_is_moe = True
    layer.is_mtp_layer = is_mtp
    layer.mhc = not is_mtp
    layer.mhc_num_residual_streams = 4
    layer.is_sequence_parallel = False
    layer.hidden_size = H
    layer.n = 4
    layer.mhc_sinkhorn_iterations = 20
    layer.rms_norm_eps = 1e-6
    layer.hc_eps = 1e-6
    layer.mhc_post_mult_value = 2.0

    if not is_mtp:
        layer.hc_attn_fn = torch.zeros((24, 16384), dtype=torch.float32)
        layer.hc_attn_scale = torch.full((3,), 0.1, dtype=torch.float32)
        layer.hc_attn_base = torch.zeros((24,), dtype=torch.float32)
        layer.hc_ffn_fn = torch.zeros((24, 16384), dtype=torch.float32)
        layer.hc_ffn_scale = torch.full((3,), 0.1, dtype=torch.float32)
        layer.hc_ffn_base = torch.zeros((24,), dtype=torch.float32)

    layer.input_layernorm = types.SimpleNamespace(weight=torch.ones((H,), dtype=torch.bfloat16), variance_epsilon=1e-6)
    layer.post_attention_layernorm = types.SimpleNamespace(
        weight=torch.ones((H,), dtype=torch.bfloat16), variance_epsilon=1e-6
    )

    indexer = types.SimpleNamespace(
        n_head=idx_h,
        head_dim=idx_d,
        index_kpool=idx_kpool,
        topk_tokens=2048,
        wq_b=types.SimpleNamespace(weight=torch.zeros((idx_h * idx_d, q_rank), dtype=torch.bfloat16), bias=None),
        wk_weights_proj=types.SimpleNamespace(weight=torch.zeros((idx_d + idx_h, H), dtype=torch.bfloat16), bias=None),
        k_norm=types.SimpleNamespace(
            weight=torch.ones((idx_d,), dtype=torch.float32), bias=torch.zeros((idx_d,), dtype=torch.float32)
        ),
        index_kpool_compress_gate=torch.zeros((idx_d, H), dtype=torch.bfloat16),
        index_kpool_compress_ape=torch.zeros((idx_kpool, idx_d), dtype=torch.float32),
        k_cache=types.SimpleNamespace(kv_cache=torch.zeros((4, 128, idx_d), dtype=torch.bfloat16)),
        tail_cache=types.SimpleNamespace(kv_cache=torch.zeros((4, 4, 2 * idx_d), dtype=torch.float32)),
    )
    mla_inner = types.SimpleNamespace(
        W_UK_T=torch.zeros((lh, qk_nope, kv_rank), dtype=torch.bfloat16),
        W_UV=torch.zeros((lh, kv_rank, v_dim), dtype=torch.bfloat16),
        kv_cache=torch.zeros((4, 128, kv_rank), dtype=torch.bfloat16),
    )
    layer.self_attn = types.SimpleNamespace(
        num_local_heads=lh,
        q_lora_rank=q_rank,
        kv_lora_rank=kv_rank,
        qk_nope_head_dim=qk_nope,
        qk_rope_head_dim=0,
        v_head_dim=v_dim,
        scaling=qk_nope**-0.5,
        fused_qkv_a_proj=types.SimpleNamespace(
            weight=torch.zeros((q_rank + kv_rank, H), dtype=torch.bfloat16), bias=None
        ),
        q_a_layernorm=types.SimpleNamespace(weight=torch.ones((q_rank,), dtype=torch.bfloat16)),
        kv_a_layernorm=types.SimpleNamespace(weight=torch.ones((kv_rank,), dtype=torch.bfloat16)),
        q_b_proj=types.SimpleNamespace(weight=torch.zeros((lh * qk_nope, q_rank), dtype=torch.bfloat16), bias=None),
        kv_b_proj=types.SimpleNamespace(
            weight=torch.zeros((lh * (qk_nope + v_dim), kv_rank), dtype=torch.bfloat16), bias=None
        ),
        o_proj=types.SimpleNamespace(weight=torch.zeros((H, lh * v_dim), dtype=torch.bfloat16), bias=None),
        indexer=indexer,
        mla_attn=types.SimpleNamespace(mla_attn=mla_inner),
    )

    routed = types.SimpleNamespace(
        w13_weight=torch.zeros((E_local, H, H), dtype=torch.bfloat16),
        w2_weight=torch.zeros((E_local, 2048, H), dtype=torch.bfloat16),
        quant_method=_FakeUnquantizedMethod(),
    )
    layer.mlp = types.SimpleNamespace(
        enable_eplb=False,
        n_redundant_experts=0,
        n_routed_experts=288,
        ep_size=ep_world,
        ep_rank=ep_rank,
        physical_expert_start=ep_rank * E_local,
        physical_expert_end=(ep_rank + 1) * E_local,
        routed_scaling_factor=2.5,
        gate=types.SimpleNamespace(
            weight=torch.zeros((288, H), dtype=torch.bfloat16),
            bias=None,
            e_score_correction_bias=torch.zeros((288,), dtype=torch.float32),
        ),
        shared_experts=types.SimpleNamespace(
            gate_up_proj=types.SimpleNamespace(weight=torch.zeros((2 * shared_w, H), dtype=torch.bfloat16), bias=None),
            down_proj=types.SimpleNamespace(weight=torch.zeros((H, shared_w), dtype=torch.bfloat16), bias=None),
        ),
        experts=types.SimpleNamespace(routed_experts=routed),
    )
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
    assert len(MLA_INT_ATTR_NAMES) == 15
    assert len(MLA_FLOAT_ATTR_NAMES) == 6
    specs_mhc = mla_output_specs(32, enable_mhc=True)
    specs_mtp = mla_output_specs(32, enable_mhc=False)
    assert specs_mhc[1] == ((32, 4, 4096), torch.bfloat16)
    assert specs_mtp[1] == ((32, 4096), torch.bfloat16)


def test_map_mla_static_weights_zero_copy_backbone_and_mtp():
    backbone = _make_fake_mla_layer(layer_idx=7, is_mtp=False)
    w_mhc = map_mla_static_weights(backbone, ep_rank=0, ep_world=2, expert_postprocessed=True, full_mla=True)
    # Zero extra expert bank copy: routed weights must share exact data_ptr!
    assert w_mhc["routed_gate_up_weight"].data_ptr() == backbone.mlp.experts.routed_experts.w13_weight.data_ptr()
    assert w_mhc["routed_down_weight"].data_ptr() == backbone.mlp.experts.routed_experts.w2_weight.data_ptr()
    assert w_mhc["attn_hc_fn"] is not None and w_mhc["ffn_hc_fn"] is not None
    assert len(expert_bank_digest(w_mhc)) == 64

    mtp_block = _make_fake_mla_layer(layer_idx=45, is_mtp=True)
    w_mtp = map_mla_static_weights(mtp_block, ep_rank=0, ep_world=2, expert_postprocessed=True, full_mla=True)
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
        assert len(iattrs) == 15
        assert len(fattrs) == 6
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

    bench_calls = []
    advance_calls = []

    def fake_benchmark(actual_layer, positions, hidden_states, residual, post, comb, meta):
        bench_calls.append(int(hidden_states.shape[0]))
        if int(hidden_states.shape[0]) != 4:
            return False
        # Re-entrant benchmark replay must not recurse into benchmark or advance moe_layer_index,
        # and enabling capture_routes must snapshot outputs[4]/[5] cleanly.
        assert actual_layer._megakernel_session is sess
        sess.capture_routes = True
        try:
            actual_layer._megakernel_benchmark_forward(positions, hidden_states, residual, post, comb)
        finally:
            sess.capture_routes = False
        assert sess.last_route_ids is not None and sess.last_route_ids.shape == (4, 8)
        assert sess.last_route_weights is not None and sess.last_route_weights.shape == (4, 8)
        assert torch.equal(sess.last_route_ids[0], torch.arange(8, dtype=torch.int32))
        return True

    adapter = MlaDecodeLayerAdapter(
        backend,
        decode_evidence=lambda _: True,
        metadata_provider=lambda _l, pos: {"active_rows": int(pos.shape[0])},
        benchmark=fake_benchmark,
    )
    adapter.install(layer, use_custom_op=False)
    assert callable(layer._megakernel_benchmark_forward)
    assert layer._megakernel_session is sess

    adapter_mod = _ADAPTER

    with patch.object(
        adapter_mod,
        "_advance_moe_layer_index",
        side_effect=lambda layer_obj, *a, **kw: advance_calls.append(layer_obj.layer_idx),
    ):
        # Step 1: mismatched batch size (2 != 4) -> benchmark returns False,
        # and real forward runs with capture_routes=False.
        x2 = torch.randn((2, 4096), dtype=torch.bfloat16)
        r2 = torch.randn((2, 4, 4096), dtype=torch.bfloat16)
        p2 = torch.ones((2, 4, 1), dtype=torch.float32)
        c2 = torch.ones((2, 4, 4), dtype=torch.float32)
        layer.forward(torch.arange(2, dtype=torch.int32), x2, r2, p2, c2)
        assert bench_calls == [2]
        assert sess.last_route_ids is None
        assert advance_calls == [7]

        # Step 2: matching batch size (4) -> benchmark fires once, inner replay does NOT advance moe_layer_index,
        # then real forward advances moe_layer_index once.
        x4 = torch.randn((4, 4096), dtype=torch.bfloat16)
        r4 = torch.randn((4, 4, 4096), dtype=torch.bfloat16)
        p4 = torch.ones((4, 4, 1), dtype=torch.float32)
        c4 = torch.ones((4, 4, 4), dtype=torch.float32)
        layer.forward(torch.arange(4, dtype=torch.int32), x4, r4, p4, c4)
        assert bench_calls == [2, 4]
        assert advance_calls == [7, 7]

        # Step 3: benchmark is now marked done and never fires again.
        layer.forward(torch.arange(4, dtype=torch.int32), x4, r4, p4, c4)
        assert bench_calls == [2, 4]
        assert advance_calls == [7, 7, 7]

    sess.close()
    assert sess.last_route_ids is None and sess.last_route_weights is None


def test_bootstrap_single_layer_benchmark_accepts_mla_only_when_enabled(tmp_path):
    import json
    from unittest.mock import patch

    import pytest

    bootstrap_mod = _BOOTSTRAP

    class _DummyRunner:
        def prepare_inputs(self, scheduler_output, batch_req_state, batch_desc, num_active_loras=0):
            return None

        def execute_model(self, scheduler_output, dummy_run=False, is_profile=False):
            return None

    header_path = tmp_path / "aclnn_dummy.h"
    header_path.write_text("// stub header\n", encoding="utf-8")

    def _run_preflight(*, enable_mla: bool, bench_layer: int):
        cfg_file = tmp_path / f"cfg_{enable_mla}_{bench_layer}.json"
        cfg_file.write_text(
            json.dumps(
                {
                    "reviewed_generated_header": True,
                    "expert_postprocessed": True,
                    "weights_and_groups_static_for_process": True,
                    "generated_header_path": str(header_path),
                    "accept_loaded_weight_self_consistency": True,
                    "enable_mla": enable_mla,
                    "single_layer_benchmark": {
                        "layer": bench_layer,
                        "rows": 32,
                        "warmup": 1,
                        "samples": 2,
                        "output": str(tmp_path / f"out_{enable_mla}_{bench_layer}.json"),
                        "event_stream_join_attested": True,
                    },
                }
            ),
            encoding="utf-8",
        )
        runner = _DummyRunner()
        runner.model = types.SimpleNamespace()
        runner.vllm_config = types.SimpleNamespace(
            model_config=types.SimpleNamespace(enforce_eager=True),
            compilation_config=types.SimpleNamespace(cudagraph_mode=types.SimpleNamespace(name="NONE")),
        )
        fake_kda = [types.SimpleNamespace(layer_idx=4)]
        fake_mla = [types.SimpleNamespace(layer_idx=7)]
        real_device = torch.device
        fake_npu = types.SimpleNamespace(current_device=lambda: 0)
        fake_group = types.SimpleNamespace(world_size=1, device_group="grp")
        sentinel = RuntimeError("REACHED_NEW_GROUP")
        fake_ps = types.ModuleType("vllm.distributed.parallel_state")
        fake_ps.get_pp_group = lambda: fake_group  # type: ignore[attr-defined]
        fake_ps.get_tp_group = lambda: fake_group  # type: ignore[attr-defined]
        fake_ps.get_ep_group = lambda: fake_group  # type: ignore[attr-defined]
        fake_vllm = types.ModuleType("vllm")
        fake_dist = types.ModuleType("vllm.distributed")
        fake_dist.parallel_state = fake_ps  # type: ignore[attr-defined]
        fake_vllm.distributed = fake_dist  # type: ignore[attr-defined]
        ps_stubs = {
            "vllm": fake_vllm,
            "vllm.distributed": fake_dist,
            "vllm.distributed.parallel_state": fake_ps,
        }

        bootstrap_mod.install_runner_hooks(_DummyRunner)
        try:
            with (
                patch.dict(sys.modules, ps_stubs),
                patch.object(torch, "npu", fake_npu, create=True),
                patch.object(
                    bootstrap_mod.torch,
                    "device",
                    lambda *a, **k: real_device("cpu") if a and a[0] == "npu" else real_device(*a, **k),
                ),
                patch.object(bootstrap_mod.dist, "is_initialized", return_value=True),
                patch.object(bootstrap_mod.dist, "get_world_size", return_value=1),
                patch.object(bootstrap_mod.dist, "get_rank", return_value=0),
                patch.object(bootstrap_mod.dist, "get_process_group_ranks", return_value=[0]),
                patch.object(bootstrap_mod.dist, "new_group", side_effect=sentinel),
                patch.object(bootstrap_mod, "agree_or_abort", lambda *a, **k: None),
                patch.object(bootstrap_mod, "_layer_list", return_value=fake_kda),
                patch.object(bootstrap_mod, "_mla_layer_list", return_value=fake_mla),
            ):
                bootstrap_mod.bootstrap(runner, str(cfg_file))
        finally:
            bootstrap_mod.uninstall_runner_hooks()

    # enable_mla=False must reject targeting MLA layer 7
    with pytest.raises(ValueError, match="invalid single-layer benchmark config"):
        _run_preflight(enable_mla=False, bench_layer=7)

    # enable_mla=True must accept targeting MLA layer 7 (proceeding past preflight to new_group)
    with pytest.raises(RuntimeError, match="REACHED_NEW_GROUP"):
        _run_preflight(enable_mla=True, bench_layer=7)

    # enable_mla=True still rejects an unknown layer index (neither KDA nor MLA)
    with pytest.raises(ValueError, match="invalid single-layer benchmark config"):
        _run_preflight(enable_mla=True, bench_layer=99)
