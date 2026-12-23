# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Dedicated readiness tests for vllm-ascend enable_mla=true (MLA-C01, C06..C12, R01..R14)."""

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


def _load_modules() -> dict[str, types.ModuleType]:
    mod_names = (
        "mega_kernel_abi",
        "mega_kernel_collectives",
        "mega_kernel_manifest",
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
    loaded: dict[str, types.ModuleType] = {}
    for name in mod_names:
        fq = f"vllm_ascend.models.glm5next.{name}"
        if fq in sys.modules:
            loaded[name] = sys.modules[fq]
            continue
        spec = importlib.util.spec_from_file_location(fq, glm5next_dir / f"{name}.py")
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        sys.modules[fq] = mod
        spec.loader.exec_module(mod)
        loaded[name] = mod
    return loaded


_MODS = _load_modules()
_ABI = _MODS["mega_kernel_abi"]
_COLLECTIVES = _MODS["mega_kernel_collectives"]
_MANIFEST = _MODS["mega_kernel_manifest"]
_WEIGHTS = _MODS["mega_kernel_weights"]
_SESSION = _MODS["mega_kernel_torch_session"]
_ADAPTER = _MODS["mega_kernel_adapter"]
_GRAPH = _MODS["mega_kernel_graph"]
_BOOTSTRAP = _MODS["mega_kernel_bootstrap"]


def _pkg_stubs(mods: dict[str, types.ModuleType]) -> dict[str, types.ModuleType]:
    stubs = {f"vllm_ascend.models.glm5next.{name}": mod for name, mod in mods.items()}
    for pkg in ("vllm_ascend", "vllm_ascend.models", "vllm_ascend.models.glm5next"):
        if pkg in sys.modules:
            stubs[pkg] = sys.modules[pkg]
    return stubs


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


def _make_fake_mla_layer(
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


def _make_fake_kda_layer(
    *, layer_idx: int = 0, ep_rank: int = 0, ep_world: int = 2, tp_rank: int = 0, tp_size: int = 1
) -> types.SimpleNamespace:
    """Build a synthetic GLM5-Next KDA decoder layer for readiness unit tests."""
    model_heads = 16
    local_heads = model_heads // tp_size
    local_shared = 2048 // tp_size
    e_local = 288 // ep_world
    lo, hi = ep_rank * e_local, (ep_rank + 1) * e_local

    def _lin(out_dim: int, in_dim: int, fill: float = 0.0):
        return types.SimpleNamespace(weight=torch.full((out_dim, in_dim), fill, dtype=torch.bfloat16), bias=None)

    class _UnquantMethod:
        pass

    _UnquantMethod.__name__ = "AscendUnquantizedFusedMoEMethod"
    _UnquantMethod.__module__ = "vllm_ascend.ops.fused_moe.routed_experts"

    class _Router:
        pass

    _Router.__name__ = "AscendGroupedTopKRouter"
    bias = torch.zeros(288, dtype=torch.float32)
    router = _Router()
    router.use_grouped_topk = True
    router.top_k = 8
    router.scoring_func = "sigmoid"
    router.renormalize = True
    router.routed_scaling_factor = 2.5
    router.num_expert_group = 1
    router.topk_group = 1
    router.e_score_correction_bias = bias

    expert_map = torch.tensor([i - lo if lo <= i < hi else -1 for i in range(288)], dtype=torch.int32)
    routed_experts = types.SimpleNamespace(
        ascend_expert_map=expert_map,
        quant_method=_UnquantMethod(),
        w13_weight=torch.zeros((e_local, 4096, 4096), dtype=torch.bfloat16),
        w2_weight=torch.zeros((e_local, 2048, 4096), dtype=torch.bfloat16),
        _select_experts=lambda *a, **k: None,
        router=router,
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
    gate.e_score_correction_bias = bias

    self_attn = types.SimpleNamespace(
        local_num_heads=local_heads,
        num_heads=model_heads,
        tp_rank=tp_rank,
        tp_size=tp_size,
        head_dim=128,
        conv_size=4,
        kda_lower_bound=1e-4,
        use_pcp_head_sharding=False,
        projection_tp=None,
        prefix=f"model.layers.{layer_idx}.self_attn",
        in_proj_qkvbfg_a=_lin(385 * local_heads + 256, 4096, 0.3),
        g_b_proj=_lin(local_heads * 128, 128, 0.3),
        o_proj=_lin(4096, local_heads * 128, 0.3),
        f_b_proj=_lin(local_heads * 128, 128, 0.3),
        _merged_conv_weight=torch.zeros((4, local_heads * 384), dtype=torch.bfloat16),
        A_log=torch.zeros((local_heads,), dtype=torch.float32),
        dt_bias=torch.zeros((local_heads, 128), dtype=torch.float32),
        o_norm=types.SimpleNamespace(weight=torch.ones(128, dtype=torch.bfloat16), eps=1e-6),
    )
    return types.SimpleNamespace(
        layer_idx=layer_idx,
        num_hidden_layers=4,
        layer_kind="kda",
        _mlp_is_moe=True,
        mhc=True,
        is_mtp_layer=False,
        is_sequence_parallel=False,
        hidden_size=4096,
        mhc_num_residual_streams=4,
        n=4,
        mhc_sinkhorn_iterations=20,
        hc_eps=1e-6,
        rms_norm_eps=1e-6,
        mhc_post_mult_value=2.0,
        hc_attn_fn=torch.zeros((24, 16384), dtype=torch.float32),
        hc_attn_scale=torch.ones(3, dtype=torch.float32),
        hc_attn_base=torch.zeros(24, dtype=torch.float32),
        hc_ffn_fn=torch.zeros((24, 16384), dtype=torch.float32),
        hc_ffn_scale=torch.ones(3, dtype=torch.float32),
        hc_ffn_base=torch.zeros(24, dtype=torch.float32),
        input_layernorm=types.SimpleNamespace(weight=torch.ones(4096, dtype=torch.bfloat16), variance_epsilon=1e-6),
        post_attention_layernorm=types.SimpleNamespace(
            weight=torch.ones(4096, dtype=torch.bfloat16), variance_epsilon=1e-6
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
            experts=types.SimpleNamespace(
                routed_experts=routed_experts, is_internal_router=True, _compute_router_logits=lambda *a, **k: None
            ),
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
    layer = _make_fake_mla_layer(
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
    layer_unbound = _make_fake_mla_layer()
    u_kv, u_ik, u_it = _ADAPTER._extract_mla_kv_caches(layer_unbound)
    assert u_kv.numel() == 0 and u_ik.numel() == 0 and u_it.numel() == 0

    # Multi-VE selection, AssertionError->VE0 fallback, unexpected RuntimeError propagation, out-of-range VE (MLA-R12)
    kv_ve1 = torch.zeros((4, 16, 1, 512), dtype=torch.bfloat16)
    rope_ve1 = torch.zeros((4, 16, 1, 0), dtype=torch.bfloat16)
    idx_ve1 = torch.zeros((4, 16, 1, 128), dtype=torch.bfloat16)
    tail_ve1 = torch.zeros((4, 4, 256), dtype=torch.float32)
    layer_ve = _make_fake_mla_layer(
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
    layer_quant_idx = _make_fake_mla_layer(
        kv_cache_container=[kv_list],
        idx_k_cache_container=[quant_tuple],
        idx_tail_cache_container=[tail_list],
    )
    with pytest.raises(UnsupportedDecode, match="single unquantized cache tensor"):
        _ADAPTER._extract_mla_kv_caches(layer_quant_idx)

    # Reject non-empty secondary RoPE tensor on kv_cache
    non_empty_rope = torch.zeros((4, 16, 1, 64), dtype=torch.bfloat16)
    layer_rope = _make_fake_mla_layer(
        kv_cache_container=[[kv_4d, non_empty_rope]],
        idx_k_cache_container=[idx_tuple],
        idx_tail_cache_container=[tail_list],
    )
    with pytest.raises(UnsupportedDecode, match="non-empty secondary/RoPE"):
        _ADAPTER._extract_mla_kv_caches(layer_rope)

    # Reject sparse KV offload 6-tuple
    layer_offload = _make_fake_mla_layer(
        kv_cache_container=[(kv_4d, empty_rope, kv_4d, empty_rope, kv_4d, empty_rope)],
        idx_k_cache_container=[idx_tuple],
        idx_tail_cache_container=[tail_list],
    )
    with pytest.raises(UnsupportedDecode, match="unsupported kv_cache"):
        _ADAPTER._extract_mla_kv_caches(layer_offload)

    # Reject 4D num_kv_heads != 1
    layer_h2 = _make_fake_mla_layer(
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
        layer_bad_stride = _make_fake_mla_layer(
            kv_cache_container=[[kv_bad_stride, empty_rope]],
            idx_k_cache_container=[idx_tuple],
            idx_tail_cache_container=[tail_list],
        )
        with pytest.raises(UnsupportedDecode, match="without page padding"):
            _ADAPTER._extract_mla_kv_caches(layer_bad_stride)

    # Reject non-BF16 4D idx_k_cache (e.g. INT8)
    layer_i8 = _make_fake_mla_layer(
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
        layer_bad_cap = _make_fake_mla_layer(
            kv_cache_container=[kv], idx_k_cache_container=[ik], idx_tail_cache_container=[bad_tail]
        )
        with pytest.raises(UnsupportedDecode, match="cap>=4"):
            _ADAPTER._validate_mla_cache_layouts(layer_bad_cap, kv, ik, bad_tail, allow_unbound=False)

    tail_8 = torch.zeros((4, 8, 256), dtype=torch.float32)
    layer_t8 = _make_fake_mla_layer(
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
    cfg = _SESSION.MlaSessionConfig(
        tp_group_name="tp",
        ep_group_name="ep",
        tp_algorithm="ring",
        ep_algorithm="a2a",
        ep_rank=0,
        ep_world=1,
        compute_device=torch.device("cpu"),
        tp_world=1,
    )
    sess = _SESSION.MegaKernelMlaTorchSession(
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

    # 4. Guardrail #2: index_kpool != 4 and idx.k_norm.eps != rms_norm_eps fail closed everywhere
    layer_bad_kpool = _make_fake_mla_layer(index_kpool=2, ep_world=16, tp_size=8)
    with pytest.raises(WeightContractError, match="index_kpool == 4"):
        _WEIGHTS.map_mla_static_weights(layer_bad_kpool, ep_rank=0, ep_world=16, expert_postprocessed=True)
    with pytest.raises(ValueError, match="index_kpool == 4"):
        _BOOTSTRAP._build_mla_session_config(
            layer_bad_kpool, tp_name="tp", ep_name="ep", tp_alg="r", ep_alg="a", ep_rank=0, ep_world=16, device="cpu"
        )

    layer_bad_eps = _make_fake_mla_layer(rms_norm_eps=1e-6, k_norm_eps=1e-5, ep_world=16, tp_size=8)
    with pytest.raises(WeightContractError, match=r"indexer\.k_norm\.eps"):
        _WEIGHTS.map_mla_static_weights(layer_bad_eps, ep_rank=0, ep_world=16, expert_postprocessed=True)
    with pytest.raises(ValueError, match=r"indexer\.k_norm\.eps"):
        _BOOTSTRAP._build_mla_session_config(
            layer_bad_eps, tp_name="tp", ep_name="ep", tp_alg="r", ep_alg="a", ep_rank=0, ep_world=16, device="cpu"
        )
    backend = _ADAPTER.MegaKernelMlaBackend(sess, {})
    with pytest.raises(UnsupportedDecode, match=r"indexer\.k_norm\.eps"):
        backend.validate_static(layer_bad_eps)

    # Matching eps=1e-6 passes cleanly
    layer_good = _make_fake_mla_layer(rms_norm_eps=1e-6, k_norm_eps=1e-6, ep_world=16, tp_size=8)
    mapped = _WEIGHTS.map_mla_static_weights(layer_good, ep_rank=0, ep_world=16, expert_postprocessed=True)
    assert mapped["idx_compress_ape"].shape == (4, 128)
    mcfg = _BOOTSTRAP._build_mla_session_config(
        layer_good, tp_name="tp", ep_name="ep", tp_alg="r", ep_alg="a", ep_rank=0, ep_world=16, device="cpu", tp_size=8
    )
    assert mcfg.index_kpool == 4 and mcfg.rms_norm_eps == 1e-6


def test_mla_c06_c08_strict_active_rows_and_shrinking_block_table_invalidation():
    """MLA-C06 + C08: Reject out-of-range active_rows; initialize & invalidate 2D block tables to -1."""
    pool = _SESSION.SharedStepBufferPool(torch.device("cpu"))
    cfg = _SESSION.MlaSessionConfig(
        tp_group_name="tp",
        ep_group_name="ep",
        tp_algorithm="ring",
        ep_algorithm="a2a",
        ep_rank=0,
        ep_world=1,
        compute_device=torch.device("cpu"),
        tp_world=1,
    )
    sess = _SESSION.MegaKernelMlaTorchSession(
        cfg, layer_idx=3, layer_ordinal=0, static_weights={}, buffer_pool=pool, op=lambda *a: None, prepare_fn=None
    )
    stream = types.SimpleNamespace(npu_stream=202)
    kv = torch.zeros((4, 16, 512), dtype=torch.bfloat16)
    ik = torch.zeros((4, 16, 128), dtype=torch.bfloat16)
    it = torch.zeros((4, 4, 256), dtype=torch.float32)

    for use_shared in (True, False):
        shared_bufs = (
            _SESSION.MlaMetadataGroupBuffers.allocate(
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
    cfg = _SESSION.MlaSessionConfig(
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

    s0 = _SESSION.MegaKernelMlaTorchSession(
        cfg,
        layer_idx=3,
        layer_ordinal=0,
        static_weights={},
        buffer_pool=pool,
        op=lambda *a: None,
        prepare_fn=_fake_prepare,
    )
    s1 = _SESSION.MegaKernelMlaTorchSession(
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

    se = _SESSION.MegaKernelMlaTorchSession(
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
    """MLA-C11: mla_require_sync_status=True (DP2) and DP1 MLA always verify status synchronously & abort on error."""
    dev = torch.device("cpu")
    pool = _SESSION.SharedStepBufferPool(dev)
    cfg = _SESSION.MlaSessionConfig(
        tp_group_name="tp",
        ep_group_name="ep",
        tp_algorithm="ring",
        ep_algorithm="a2a",
        ep_rank=0,
        ep_world=2,
        compute_device=dev,
        tp_world=1,
    )
    mla_sess = _SESSION.MegaKernelMlaTorchSession(
        cfg, layer_idx=3, layer_ordinal=0, static_weights={}, buffer_pool=pool, op=lambda *a: None, prepare_fn=None
    )
    mla_layer = _make_fake_mla_layer(layer_idx=3)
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

    # 2. DP1 MLA with fast_full_graph_replay=True & verified_once=True NEVER skips status check!
    mla_sess._failed = False
    pool._tx_failed = False
    ctrl_dp1 = _GRAPH.MegaKernelGraphController(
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
        mla_require_sync_status=False,
    )
    mla_slab.zero_()
    mla_slab[2] = -3
    with (
        patch.object(_GRAPH.dist, "all_reduce", lambda t, op=None, group=None: None),
        pytest.raises(_COLLECTIVES.MegaKernelCollectiveError, match="FULL graph status check failed"),
    ):
        ctrl_dp1._commit_replay(plan, [])
    assert mla_sess._failed is True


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
    mla_layer = _make_fake_mla_layer(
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
        prev_supports = _SESSION._MLA_EXTENSION_SUPPORTS_TP_WORLD_SIZE
        prev_declared = _SESSION._MLA_EXTENSION_CAPABILITY_DECLARED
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
                            side_effect=lambda: _SESSION.load_torch_mla_extension(load_module=False),
                        )
                    )
                else:
                    _SESSION._MLA_EXTENSION_SUPPORTS_TP_WORLD_SIZE = True
                    _SESSION._MLA_EXTENSION_CAPABILITY_DECLARED = True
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
            _SESSION._MLA_EXTENSION_SUPPORTS_TP_WORLD_SIZE = prev_supports
            _SESSION._MLA_EXTENSION_CAPABILITY_DECLARED = prev_declared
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
    cfg = _SESSION.MlaSessionConfig(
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
        l3 = _make_fake_mla_layer(
            layer_idx=3, kv_cache_container=[kv], idx_k_cache_container=[ik], idx_tail_cache_container=[t_a]
        )
        l7 = _make_fake_mla_layer(
            layer_idx=7, kv_cache_container=[kv], idx_k_cache_container=[ik], idx_tail_cache_container=[t_b]
        )
        s3 = _SESSION.MegaKernelMlaTorchSession(
            cfg, layer_idx=3, layer_ordinal=0, static_weights={}, buffer_pool=pool, op=lambda *a: None, prepare_fn=None
        )
        s7 = _SESSION.MegaKernelMlaTorchSession(
            cfg, layer_idx=7, layer_ordinal=1, static_weights={}, buffer_pool=pool, op=lambda *a: None, prepare_fn=None
        )
        shared_bufs = _SESSION.MlaMetadataGroupBuffers.allocate(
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
    sess_r02 = _SESSION.MegaKernelMlaTorchSession(
        cfg, layer_idx=3, layer_ordinal=0, static_weights={}, buffer_pool=pool, op=lambda *a: None, prepare_fn=None
    )
    stream_r02 = types.SimpleNamespace(npu_stream=402)
    for use_shared in (True, False):
        sbuf = (
            _SESSION.MlaMetadataGroupBuffers.allocate(4, max_kv_blocks=8, max_idx_blocks=8, tail_bt_cols=2, device=dev)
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
    l_r07 = _make_fake_mla_layer(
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
    sbuf_rec = _SESSION.MlaMetadataGroupBuffers.allocate(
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
        l_bad_eps = _make_fake_mla_layer(rms_norm_eps=1e-6, k_norm_eps=bad_eps, ep_world=16, tp_size=8)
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
    monkeypatch.setattr(_SESSION, "_MLA_EXTENSION_SUPPORTS_TP_WORLD_SIZE", True)
    monkeypatch.setattr(_SESSION, "_MLA_EXTENSION_CAPABILITY_DECLARED", False)
    ext_key = "cann_ops_transformer_custom.ops.megakernel.megakernel_mhc_mla_moe.megakernel_mhc_mla_moe"

    def _run_probe(mod: types.ModuleType) -> tuple[bool, bool]:
        fake_ops_ns = types.SimpleNamespace(
            megakernel_mhc_mla_moe_out=getattr(mod, "megakernel_mhc_mla_moe_out", lambda *a: None)
        )
        with (
            patch.dict(sys.modules, {ext_key: mod}),
            patch.object(torch.ops, "cann_ops_transformer", fake_ops_ns, create=True),
        ):
            _SESSION.load_torch_mla_extension(load_module=False)
        return _SESSION.mla_extension_supports_tp_world_size(), _SESSION.mla_extension_capability_declared()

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
    mla_layer_dp1 = _make_fake_mla_layer(layer_idx=3, ep_rank=0, ep_world=16, tp_rank=0, tp_size=16)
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
        with (
            patch.dict(
                sys.modules,
                {
                    **_pkg_stubs(_MODS),
                    "vllm": fake_vllm,
                    "vllm.distributed": fake_dist,
                    "vllm.distributed.parallel_state": fake_ps,
                    "vllm_ascend.ascend_config": fake_ascend_cfg,
                },
            ),
            patch.object(
                torch,
                "npu",
                types.SimpleNamespace(current_device=lambda: 0, synchronize=lambda dev=None: None),
                create=True,
            ),
            patch.object(
                _BOOTSTRAP.torch,
                "device",
                lambda *a, **k: real_device("cpu") if a and a[0] == "npu" else real_device(*a, **k),
            ),
            patch.object(_BOOTSTRAP.dist, "is_initialized", return_value=True),
            patch.object(_BOOTSTRAP.dist, "get_world_size", return_value=world),
            patch.object(_BOOTSTRAP.dist, "get_rank", return_value=0),
            patch.object(_BOOTSTRAP.dist, "get_process_group_ranks", side_effect=lambda g: group_ranks[g]),
            patch.object(_BOOTSTRAP.dist, "new_group", side_effect=_r13_new_group),
            patch.object(_BOOTSTRAP.dist, "all_gather_object", side_effect=_r13_gather),
            patch.object(_BOOTSTRAP.dist, "all_reduce", side_effect=_r13_reduce),
            patch.object(
                _BOOTSTRAP,
                "HcclDomainInspector",
                type("_InspR13", (), {"inspect": lambda self, g, d, r, w: ("hccl_tp_0", "hccl_ep_w")}),
            ),
            patch.object(_BOOTSTRAP, "load_torch_mc2_extension", return_value=(lambda *a: None, lambda *a: None)),
            patch.object(_BOOTSTRAP, "load_torch_mla_extension", return_value=(lambda *a: None, lambda *a: None)),
            patch.object(_BOOTSTRAP, "_layer_list", return_value=[kda_layer]),
            patch.object(_BOOTSTRAP, "_mla_layer_list", return_value=[mla_layer_dp1]),
            patch.object(
                _GRAPH,
                "_default_manager_cls",
                return_value=type("_MgrR13", (), {"capture": lambda *a: None, "run_fullgraph": lambda *a: None}),
            ),
            patch.object(_ADAPTER, "_ensure_custom_ops_registered", lambda: None),
            patch.object(_ABI, "validate_mla_dtype_variant", side_effect=_spy_variant),
            patch.object(_BOOTSTRAP, "validate_mla_dtype_variant", side_effect=_spy_variant),
            patch.object(_BOOTSTRAP, "tensor_sha256", side_effect=_spy_sha),
        ):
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
