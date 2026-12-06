# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Unit tests for MegakernelMhcMlaMoe ABI, zero-copy weights, direct_link, and MTP contract."""

from __future__ import annotations

import types

import torch

from vllm_ascend.models.glm5next.mega_kernel_abi import (
    MLA_FLOAT_ATTR_NAMES,
    MLA_INPUT_NAMES,
    MLA_INT_ATTR_NAMES,
    MLA_OUTPUT_NAMES,
    MLA_PROTOCOL,
    expert_bank_digest,
    mla_output_specs,
)
from vllm_ascend.models.glm5next.mega_kernel_adapter import MegaKernelMlaBackend, MlaDecodeLayerAdapter
from vllm_ascend.models.glm5next.mega_kernel_torch_session import (
    MegaKernelMlaTorchSession,
    MlaSessionConfig,
    SharedStepBufferPool,
)
from vllm_ascend.models.glm5next.mega_kernel_weights import map_mla_static_weights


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
    from vllm_ascend.models.glm5next.mega_kernel_adapter import UnsupportedDecode, extract_mla_step_metadata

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
