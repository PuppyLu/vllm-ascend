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
        "mega_kernel_graph",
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

    lo, hi = ep_rank * E_local, (ep_rank + 1) * E_local
    expert_map = torch.tensor([i - lo if lo <= i < hi else -1 for i in range(288)], dtype=torch.int32)
    routed = types.SimpleNamespace(
        w13_weight=torch.zeros((E_local, H, H), dtype=torch.bfloat16),
        w2_weight=torch.zeros((E_local, 2048, H), dtype=torch.bfloat16),
        ascend_expert_map=expert_map,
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
    assert len(MLA_INT_ATTR_NAMES) == 16
    assert MLA_INT_ATTR_NAMES[-2:] == ("ep_world_size", "tp_world_size")
    assert len(MLA_FLOAT_ATTR_NAMES) == 6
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
    # 1. Speculative FULL graph (tokens_per_req > 1) MUST be rejected when MLA layers are present!
    spec_desc = types.SimpleNamespace(
        cg_mode=types.SimpleNamespace(name="FULL"),
        num_ubatches=1,
        num_active_loras=0,
        uniform_token_count=2,
        num_reqs=4,
        num_tokens=8,
    )
    ok_spec, _, _, reason = ctrl.is_desc_eligible(spec_desc)
    assert ok_spec is False and "tokens_per_req > 1" in reason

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
        with pytest.raises(ValueError, match="single_layer_benchmark requires eager mode"):
            _run_bad_cfg(
                {
                    "enable_mla": False,
                    "enable_mtp": False,
                    "mla_mode": ignored_mode,
                    "single_layer_benchmark": {
                        "layer": 4,
                        "rows": 32,
                        "warmup": 1,
                        "samples": 2,
                        "output": str(tmp_path / f"out_kda_only_{ignored_mode}.json"),
                        "event_stream_join_attested": True,
                    },
                },
                cg_name="FULL",
                enforce_eager=False,
            )
    with pytest.raises(ValueError, match="single_layer_benchmark requires eager mode"):
        _run_bad_cfg(
            {
                "single_layer_benchmark": {
                    "layer": 7,
                    "rows": 32,
                    "warmup": 1,
                    "samples": 2,
                    "output": str(tmp_path / "out_fg.json"),
                    "event_stream_join_attested": True,
                }
            },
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


def test_layer_bench_assert_pair_includes_diagnostics_on_failure():
    """_assert_pair must append exact element/cosine/norm diagnostics when assert_close fails."""
    import sys
    from unittest.mock import patch

    import pytest

    fake_fc = types.ModuleType("vllm.forward_context")
    fake_fc.get_forward_context = lambda: types.SimpleNamespace()
    with patch.dict(sys.modules, {"vllm.forward_context": fake_fc}):
        import vllm_ascend.models.glm5next.mega_kernel_layer_bench as bench_mod

    ref = torch.ones(2, 4, dtype=torch.bfloat16)
    actual = ref.clone()
    actual[1, 2] = ref[1, 2] + 0.25
    with pytest.raises(AssertionError) as exc_info:
        bench_mod._assert_pair((ref, None, None, None), (actual, None, None, None), rtol=0.03, atol=0.005)
    msg = str(exc_info.value)
    assert "mismatched=1/8" in msg
    assert "worst_idx=(1, 2)" in msg
    assert "cos=" in msg
    assert "norm(ref)=" in msg
    assert "abs_diff=" in msg


def test_benchmark_deferred_status_and_pool_local_check():
    """Benchmark mode skips in-window Gloo coordinate, passes clone_outputs=False, and checks status post-sync."""
    from unittest.mock import patch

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

    # Verify MlaDecodeLayerAdapter defers status check when _benchmark_active + _megakernel_benchmark_defer_status
    layer = _make_fake_mla_layer(layer_idx=7, is_mtp=False)
    st_out = torch.zeros(8, dtype=torch.int32)
    fake_binding = types.SimpleNamespace(outputs=[None, None, None, None, None, None, st_out])

    class _FakeMlaSess:
        def __init__(self):
            self._pending_benchmark_status = None

        def ensure_geometry(self, *a, **kw):
            return fake_binding

        def stage_step_metadata(self, *a, **kw):
            pass

        def run_binding(self, *a, **kw):
            rows = kw["hidden_states"].shape[0]
            return (
                torch.zeros(rows, 4096, dtype=torch.bfloat16),
                torch.zeros(rows, 4, 4096, dtype=torch.bfloat16),
                torch.zeros(rows, 4, 1, dtype=torch.float32),
                torch.zeros(rows, 4, 4, dtype=torch.float32),
            )

    mla_sess = _FakeMlaSess()
    coord_calls = [0]
    mla_adapter = MlaDecodeLayerAdapter(
        types.SimpleNamespace(session=mla_sess),
        lambda _l: True,
        metadata_provider=lambda _l, pos: {"active_rows": int(pos.shape[0])},
        coordinate=lambda _l, _e: (coord_calls.__setitem__(0, coord_calls[0] + 1) or True),
        control_group=object(),
        control_device="cpu",
    )
    mla_adapter.install(layer, use_custom_op=False)
    mla_adapter._benchmark_active = True
    layer._megakernel_benchmark_defer_status = True
    try:
        with (
            patch.object(torch.distributed, "is_initialized", return_value=True),
            patch.object(
                torch.distributed,
                "all_reduce",
                side_effect=AssertionError("must not call all_reduce inside timed window"),
            ),
        ):
            layer._megakernel_benchmark_forward(
                torch.zeros(2, dtype=torch.int32),
                torch.zeros(2, 4096, dtype=torch.bfloat16),
                torch.zeros(2, 4, 4096, dtype=torch.bfloat16),
                torch.zeros(2, 4, 1, dtype=torch.float32),
                torch.zeros(2, 4, 4, dtype=torch.float32),
            )
    finally:
        mla_adapter._benchmark_active = False
        layer._megakernel_benchmark_defer_status = False
    assert coord_calls[0] == 0
    assert mla_sess._pending_benchmark_status is st_out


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
