# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Unit and multi-process Gloo tests for generic DP x TP = EP MegaKernel adaptation."""

from __future__ import annotations

import contextlib
import hashlib
import importlib
import importlib.util
import json
import subprocess
import sys
import types
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest
import torch


def _load_modules() -> dict[str, types.ModuleType]:
    mod_names = (
        "mega_kernel_abi",
        "mega_kernel_collectives",
        "mega_kernel_scheduler",
        "mega_kernel_weights",
        "mega_kernel_manifest",
        "mega_kernel_torch_session",
        "mega_kernel_adapter",
        "mega_kernel_graph",
        "mega_kernel_layer_bench",
        "mega_kernel_step_events",
        "mega_kernel_step_trace",
        "mega_kernel_bootstrap",
    )
    if importlib.util.find_spec("vllm") is not None:
        return {name: importlib.import_module(f"vllm_ascend.models.glm5next.{name}") for name in mod_names}
    glm5next_dir = Path(__file__).resolve().parents[3] / "vllm_ascend/models/glm5next"
    root_dir = Path(__file__).resolve().parents[3]
    modules: dict[str, types.ModuleType] = {}
    for pkg, pkg_path in (
        ("vllm_ascend", [str(root_dir / "vllm_ascend")]),
        ("vllm_ascend.models", [str(root_dir / "vllm_ascend/models")]),
        ("vllm_ascend.models.glm5next", [str(glm5next_dir)]),
    ):
        pkg_mod = types.ModuleType(pkg)
        pkg_mod.__path__ = pkg_path  # type: ignore[attr-defined]
        modules[pkg] = pkg_mod
    vllm_pkg = types.ModuleType("vllm")
    vllm_pkg.__path__ = []  # type: ignore[attr-defined]
    vllm_fc = types.ModuleType("vllm.forward_context")
    vllm_fc.get_forward_context = lambda: types.SimpleNamespace(attn_metadata={})  # type: ignore[attr-defined]
    modules["vllm"] = vllm_pkg
    modules["vllm.forward_context"] = vllm_fc
    loaded: dict[str, types.ModuleType] = {}
    for name in mod_names:
        fq = f"vllm_ascend.models.glm5next.{name}"
        spec = importlib.util.spec_from_file_location(fq, glm5next_dir / f"{name}.py")
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        modules[fq] = mod
        with patch.dict(sys.modules, modules):
            spec.loader.exec_module(mod)
        loaded[name] = mod
    return loaded


def _pkg_stubs(mods: dict[str, types.ModuleType]) -> dict[str, types.ModuleType]:
    glm5next_dir = Path(__file__).resolve().parents[3] / "vllm_ascend/models/glm5next"
    root_dir = Path(__file__).resolve().parents[3]
    stubs: dict[str, types.ModuleType] = {}
    for pkg, pkg_path in (
        ("vllm_ascend", [str(root_dir / "vllm_ascend")]),
        ("vllm_ascend.models", [str(root_dir / "vllm_ascend/models")]),
        ("vllm_ascend.models.glm5next", [str(glm5next_dir)]),
    ):
        pkg_mod = types.ModuleType(pkg)
        pkg_mod.__path__ = pkg_path  # type: ignore[attr-defined]
        stubs[pkg] = pkg_mod
    for short_name, mod_obj in mods.items():
        stubs[f"vllm_ascend.models.glm5next.{short_name}"] = mod_obj
    return stubs


_MODS = _load_modules()
_ABI = _MODS["mega_kernel_abi"]
_COLLECTIVES = _MODS["mega_kernel_collectives"]
_BOOTSTRAP = _MODS["mega_kernel_bootstrap"]
_GRAPH = _MODS["mega_kernel_graph"]
_BENCH = _MODS["mega_kernel_layer_bench"]
_TRACE = _MODS["mega_kernel_step_trace"]
_SESSION = _MODS["mega_kernel_torch_session"]
_SCHED = _MODS["mega_kernel_scheduler"]


def test_validate_dp_tp_ep_topology_accepts_all_valid_grids():
    validate = _COLLECTIVES.validate_dp_tp_ep_topology
    for world, tp_size in ((1, 1), (2, 2), (2, 1), (4, 2), (8, 8), (16, 8), (16, 4), (16, 1)):
        dp_size = world // tp_size
        ep_ranks = list(range(world))
        expected_part = [list(range(d * tp_size, (d + 1) * tp_size)) for d in range(dp_size)]
        for r in range(world):
            d = r // tp_size
            t = r % tp_size
            got = validate(pp_world=1, tp_ranks=expected_part[d], ep_ranks=ep_ranks, rank=r, world=world)
            assert got == (dp_size, tp_size, d, t, expected_part)


def test_validate_dp_tp_ep_topology_rejects_invalid_layouts():
    validate = _COLLECTIVES.validate_dp_tp_ep_topology
    # PP > 1
    with pytest.raises(ValueError, match="DPxTP=EP"):
        validate(pp_world=2, tp_ranks=[0, 1], ep_ranks=[0, 1], rank=0, world=2)
    # Non-contiguous strided TP ([0, 2] instead of [0, 1])
    with pytest.raises(ValueError, match="DPxTP=EP"):
        validate(pp_world=1, tp_ranks=[0, 2], ep_ranks=[0, 1, 2, 3], rank=0, world=4)
    # Reversed TP order
    with pytest.raises(ValueError, match="DPxTP=EP"):
        validate(pp_world=1, tp_ranks=[1, 0], ep_ranks=[0, 1], rank=0, world=2)
    # Non-divisible TP
    with pytest.raises(ValueError, match="DPxTP=EP"):
        validate(pp_world=1, tp_ranks=[0, 1, 2, 3], ep_ranks=list(range(6)), rank=0, world=6)
    # Non-full EP group
    with pytest.raises(ValueError, match="DPxTP=EP"):
        validate(pp_world=1, tp_ranks=[0, 1], ep_ranks=[0, 1], rank=0, world=4)
    # Wrong TP group for rank
    with pytest.raises(ValueError, match="DPxTP=EP"):
        validate(pp_world=1, tp_ranks=[0, 1], ep_ranks=[0, 1, 2, 3], rank=2, world=4)


def _make_bootstrap_kda_layer(
    *,
    layer_idx: int,
    ep_rank: int,
    ep_world: int,
    tp_rank: int,
    tp_size: int,
    model_heads: int = 16,
):
    """Build a synthetic GLM5Next KDA layer matching TP-sharded heads/shared and EP-sharded routed experts."""
    local_heads = model_heads // tp_size
    local_shared = 2048 // tp_size
    lo = ep_rank * 288 // ep_world
    hi = (ep_rank + 1) * 288 // ep_world
    e_local = hi - lo

    class _UnquantMethod:
        pass

    _UnquantMethod.__name__ = "AscendUnquantizedFusedMoEMethod"
    _UnquantMethod.__module__ = "vllm_ascend.ops.fused_moe.routed_experts"

    class _Router:
        pass

    _Router.__name__ = "AscendFusedTopKRouter"

    def _lin(out_d, in_d, val):
        return types.SimpleNamespace(weight=torch.full((out_d, in_d), val, dtype=torch.bfloat16), bias=None)

    bias = torch.zeros(288, dtype=torch.float32)
    router = _Router()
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


def _make_bootstrap_mla_layer(
    *,
    layer_idx: int,
    ep_rank: int,
    ep_world: int,
    tp_rank: int,
    tp_size: int,
    is_mtp: bool = False,
    bad_shared_tp: bool = False,
):
    """Build a synthetic MLA/MTP layer stub matching DPxTP=EP bootstrap contracts."""
    model_heads = 64
    local_heads = model_heads // tp_size
    local_shared = 2048 // tp_size
    e_local = 288 // ep_world
    lo, hi = ep_rank * e_local, (ep_rank + 1) * e_local
    q_rank, kv_rank, qk_nope, v_dim = 1536, 512, 256, 256
    idx_h, idx_d, idx_kpool = 32, 128, 4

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
    eff_shared_tp = 1 if bad_shared_tp else tp_size
    gate_up = _lin(local_shared * 2, 4096, 0.1)
    gate_up.tp_rank = 0 if bad_shared_tp else tp_rank
    gate_up.tp_size = eff_shared_tp
    gate_up.output_sizes = [2048, 2048]
    gate_up.output_size = 4096
    down_proj = _lin(4096, local_shared, 0.2)
    down_proj.tp_rank = 0 if bad_shared_tp else tp_rank
    down_proj.tp_size = eff_shared_tp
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
        index_kpool=idx_kpool,
        topk_tokens=2048,
        wq_b=_lin(idx_h * idx_d, q_rank),
        wk_weights_proj=_lin(idx_d + idx_h, 4096),
        k_norm=types.SimpleNamespace(
            weight=torch.ones((idx_d,), dtype=torch.float32), bias=torch.zeros((idx_d,), dtype=torch.float32)
        ),
        index_kpool_compress_gate=torch.zeros((idx_d, 4096), dtype=torch.bfloat16),
        index_kpool_compress_ape=torch.zeros((idx_kpool, idx_d), dtype=torch.float32),
        k_cache=types.SimpleNamespace(
            kv_cache=[torch.tensor([])], prefix=f"model.layers.{layer_idx}.self_attn.k_cache"
        ),
        tail_cache=types.SimpleNamespace(
            kv_cache=[torch.tensor([])], prefix=f"model.layers.{layer_idx}.self_attn.tail_cache"
        ),
    )
    mla_inner = types.SimpleNamespace(
        W_UK_T=torch.zeros((local_heads, qk_nope, kv_rank), dtype=torch.bfloat16),
        W_UV=torch.zeros((local_heads, kv_rank, v_dim), dtype=torch.bfloat16),
        kv_cache=[torch.tensor([])],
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
        q_b_proj=_lin(local_heads * qk_nope, q_rank),
        o_proj=_lin(4096, local_heads * v_dim),
        indexer=indexer,
        mla_attn=types.SimpleNamespace(mla_attn=mla_inner),
    )
    layer = types.SimpleNamespace(
        layer_idx=layer_idx,
        num_hidden_layers=4,
        layer_kind="mla",
        _mlp_is_moe=True,
        mhc=not is_mtp,
        is_mtp_layer=is_mtp,
        is_sequence_parallel=False,
        hidden_size=4096,
        mhc_num_residual_streams=4,
        n=4,
        mhc_sinkhorn_iterations=20,
        hc_eps=1e-6,
        rms_norm_eps=1e-6,
        mhc_post_mult_value=2.0,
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
            experts=types.SimpleNamespace(routed_experts=routed_experts),
            gate=gate,
            routed_scaling_factor=2.5,
        ),
        forward=lambda *a, **k: None,
    )
    if not is_mtp:
        layer.hc_attn_fn = torch.zeros((24, 16384), dtype=torch.float32)
        layer.hc_attn_scale = torch.ones(3, dtype=torch.float32)
        layer.hc_attn_base = torch.zeros(24, dtype=torch.float32)
        layer.hc_ffn_fn = torch.zeros((24, 16384), dtype=torch.float32)
        layer.hc_ffn_scale = torch.ones(3, dtype=torch.float32)
        layer.hc_ffn_base = torch.zeros(24, dtype=torch.float32)
    return layer


_DEFAULT_MLA_PREPARE = lambda *a, **k: None  # noqa: E731


def _run_bootstrap_simulation(
    tmp_path: Path,
    *,
    world: int,
    tp_size: int,
    rank: int,
    enable_mla: bool = False,
    enable_mtp: bool = False,
    expert_interleave: bool = False,
    bad_mla_shared_tp: bool = False,
    cudagraph_mode_name: str = "FULL_DECODE_ONLY",
    enforce_eager: bool = False,
    fast_full_graph_replay: bool = True,
    dp_async_status_check: bool | None = None,
    replicate_shared_experts: bool | None = None,
    bench_layer: int | None = None,
    mla_prepare_fn: Any = _DEFAULT_MLA_PREPARE,
    peer_mla_expert_contract: tuple[Any, ...] | None = None,
    peer_mtp_expert_contract: tuple[Any, ...] | None = None,
    agree_or_abort_hook: Any = None,
):
    dp_size = world // tp_size
    dp_rank = rank // tp_size
    tp_rank = rank % tp_size
    tp_partition = [list(range(d * tp_size, (d + 1) * tp_size)) for d in range(dp_size)]
    expected_protocol = _ABI.PADDING_PROTOCOL if tp_size == 1 else _ABI.NATIVE_SHARED_PROTOCOL
    expected_stage = 25 if tp_size == 1 else 28

    header_path = tmp_path / f"aclnn_{world}_{tp_size}.h"
    header_path.write_text("// stub aclnn header\n", encoding="utf-8")
    header_sha = hashlib.sha256(header_path.read_bytes()).hexdigest()

    kda_layer = _make_bootstrap_kda_layer(layer_idx=0, ep_rank=rank, ep_world=world, tp_rank=tp_rank, tp_size=tp_size)
    mla_layer = _make_bootstrap_mla_layer(
        layer_idx=3,
        ep_rank=rank,
        ep_world=world,
        tp_rank=tp_rank,
        tp_size=tp_size,
        is_mtp=False,
        bad_shared_tp=bad_mla_shared_tp,
    )
    mtp_block = _make_bootstrap_mla_layer(
        layer_idx=45, ep_rank=rank, ep_world=world, tp_rank=tp_rank, tp_size=tp_size, is_mtp=True
    )
    if expert_interleave:
        for layer in (kda_layer, mla_layer, mtp_block):
            placement = layer.mlp.experts.routed_experts.ascend_expert_map
            placement.fill_(-1)
            placement[rank::world] = torch.arange(len(placement[rank::world]))
    mapped_w = _MODS["mega_kernel_weights"].map_static_weights(
        kda_layer, ep_rank=rank, ep_world=world, expert_postprocessed=True, expert_interleave=expert_interleave
    )
    exp_digests = ["0" * 64] * world
    exp_digests[rank] = _ABI.expert_bank_digest(mapped_w)
    head_digests = ["1" * 64] * tp_size
    head_digests[tp_rank] = _ABI.tensor_sha256(
        [(n, mapped_w[n]) for n in _ABI.MODEL_FIELDS if n in _ABI.HEAD_FIELDS and mapped_w.get(n) is not None]
    ).hex()
    shared_digest = _ABI.tensor_sha256(
        [(n, mapped_w[n]) for n in _ABI.MODEL_FIELDS if n in _ABI.SHARED_FIELDS and mapped_w.get(n) is not None]
    ).hex()
    shared_digests = [shared_digest] * tp_size
    attrs = _MODS["mega_kernel_manifest"].model_attributes(
        kda_layer, world, stage_limit=expected_stage, tp_size=tp_size
    )
    manifest_path = tmp_path / f"manifest_{world}_{tp_size}.json"
    manifest_path.write_text(
        json.dumps(
            {
                "schema": "megakernel.model_manifest.v1",
                "protocol": expected_protocol,
                "generated_header_sha256": header_sha,
                "max_rows_per_source": 64,
                "max_total_rows": 64 * world,
                "model_digest": "f" * 64,
                "layers": {
                    "0": {
                        "attrs": attrs,
                        "expert_shard_digests": exp_digests,
                        "head_shard_digests": head_digests,
                        "shared_shard_digests": shared_digests,
                        "model_shared_intermediate": 2048,
                    }
                },
            }
        ),
        encoding="utf-8",
    )

    cfg_dict: dict[str, object] = {
        "reviewed_generated_header": True,
        "expert_postprocessed": True,
        "weights_and_groups_static_for_process": True,
        "generated_header_path": str(header_path),
        "manifest_path": str(manifest_path),
        "opapi_path": str(header_path),
        "tp_algorithm": "AllReduce=ring",
        "ep_algorithm": "AlltoAll=alltoall",
        "enable_mla": enable_mla,
        "enable_mtp": enable_mtp,
        "fast_full_graph_replay": fast_full_graph_replay,
        "skip_steady_state_step_agreement": fast_full_graph_replay,
    }
    if expert_interleave:
        cfg_dict["expert_interleave"] = True
    if dp_async_status_check is not None:
        cfg_dict["dp_async_status_check"] = dp_async_status_check
    if replicate_shared_experts is not None:
        cfg_dict["replicate_shared_experts"] = replicate_shared_experts
    if bench_layer is not None:
        cfg_dict["single_layer_benchmark"] = {
            "layer": bench_layer,
            "rows": 32,
            "warmup": 1,
            "samples": 2,
            "output": str(tmp_path / f"bench_{world}_{tp_size}_{bench_layer}.json"),
            "event_stream_join_attested": True,
        }
    cfg_file = tmp_path / f"cfg_{world}_{tp_size}_{enable_mla}.json"
    cfg_file.write_text(json.dumps(cfg_dict), encoding="utf-8")

    class _FakeRunner:
        def prepare_inputs(self, scheduler_output, batch_req_state, batch_desc, num_active_loras=0):
            return None

        def execute_model(self, scheduler_output, dummy_run=False, is_profile=False):
            return None

    class _FakeGraphMgr:
        def capture(self, create_forward_fn, *a, **k):
            return None

        def run_fullgraph(self, desc, *a, **k):
            return None

    runner = _FakeRunner()
    runner.model = types.SimpleNamespace()
    runner.dp_size = dp_size
    runner.vllm_config = types.SimpleNamespace(
        model_config=types.SimpleNamespace(enforce_eager=enforce_eager),
        compilation_config=types.SimpleNamespace(cudagraph_mode=types.SimpleNamespace(name=cudagraph_mode_name)),
    )

    created_groups: list[tuple[str, list[int]]] = []
    group_ranks: dict[str, list[int]] = {
        "pp_dev": [rank],
        "tp_dev": tp_partition[dp_rank],
        "ep_dev": list(range(world)),
    }

    def _new_group(ranks=None, backend=None, **kw):
        del kw
        gid = f"grp_{len(created_groups)}_{backend}"
        created_groups.append((str(backend), list(ranks)))
        group_ranks[gid] = list(ranks)
        return gid

    mla_contract_gather_idx = [0]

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
        elif (
            isinstance(obj, tuple)
            and len(obj) == 2
            and isinstance(obj[0], int)
            and isinstance(obj[1], tuple)
            and len(obj[1]) == 6
        ):
            call_i = mla_contract_gather_idx[0]
            mla_contract_gather_idx[0] += 1
            for r in range(world):
                out_list[r] = obj
            peer_override = (
                peer_mla_expert_contract
                if (enable_mla and call_i == 0)
                else (peer_mtp_expert_contract if enable_mtp else None)
            )
            if peer_override is not None and world > 1:
                peer_rank = 1 if rank == 0 else 0
                out_list[peer_rank] = (obj[0], peer_override)
        else:
            for r in range(world):
                out_list[r] = obj

    def _all_gather(out_list, tensor, group=None):
        del group
        for dst in out_list:
            dst.copy_(tensor)

    def _all_reduce(tensor, op=None, group=None):
        del op
        if group in group_ranks:
            tensor.mul_(len(group_ranks[group]))

    class _FakeInspector:
        def inspect(self, groups, device, r, w):
            del device, r, w
            assert len(groups) == 2
            return (f"hccl_tp_{dp_rank}", "hccl_ep_world")

    fake_ps = types.ModuleType("vllm.distributed.parallel_state")
    fake_ps.get_pp_group = lambda: types.SimpleNamespace(world_size=1, device_group="pp_dev")  # type: ignore[attr-defined]
    fake_ps.get_tp_group = lambda: types.SimpleNamespace(
        world_size=tp_size, rank_in_group=tp_rank, device_group="tp_dev"
    )  # type: ignore[attr-defined]
    fake_ps.get_ep_group = lambda: types.SimpleNamespace(world_size=world, rank_in_group=rank, device_group="ep_dev")  # type: ignore[attr-defined]
    fake_vllm = types.ModuleType("vllm")
    fake_dist = types.ModuleType("vllm.distributed")
    fake_dist.parallel_state = fake_ps  # type: ignore[attr-defined]
    fake_vllm.distributed = fake_dist  # type: ignore[attr-defined]
    fake_ascend_cfg = types.ModuleType("vllm_ascend.ascend_config")
    fake_ascend_cfg.get_ascend_config = lambda: types.SimpleNamespace(enable_force_eplb=False)  # type: ignore[attr-defined]
    fake_aclgraph = types.ModuleType("vllm_ascend.worker.v2.aclgraph_utils")
    fake_aclgraph.ModelAclGraphManager = _FakeGraphMgr  # type: ignore[attr-defined]

    stub_mods = {
        **_pkg_stubs(_MODS),
        "vllm": fake_vllm,
        "vllm.distributed": fake_dist,
        "vllm.distributed.parallel_state": fake_ps,
        "vllm_ascend.ascend_config": fake_ascend_cfg,
        "vllm_ascend.worker.v2.aclgraph_utils": fake_aclgraph,
    }

    real_device = torch.device
    fake_npu = types.SimpleNamespace(current_device=lambda: 0, synchronize=lambda dev=None: None)
    _BOOTSTRAP.install_runner_hooks(_FakeRunner)
    try:
        with (
            patch.dict(sys.modules, stub_mods),
            patch.object(torch, "npu", fake_npu, create=True),
            patch.object(
                _BOOTSTRAP.torch,
                "device",
                lambda *a, **k: real_device("cpu") if a and a[0] == "npu" else real_device(*a, **k),
            ),
            patch.object(_BOOTSTRAP.dist, "is_initialized", return_value=True),
            patch.object(_BOOTSTRAP.dist, "get_world_size", return_value=world),
            patch.object(_BOOTSTRAP.dist, "get_rank", return_value=rank),
            patch.object(_BOOTSTRAP.dist, "get_process_group_ranks", side_effect=lambda g: group_ranks[g]),
            patch.object(_BOOTSTRAP.dist, "new_group", side_effect=_new_group),
            patch.object(_BOOTSTRAP.dist, "all_gather_object", side_effect=_all_gather_object),
            patch.object(_BOOTSTRAP.dist, "all_gather", side_effect=_all_gather),
            patch.object(_BOOTSTRAP.dist, "all_reduce", side_effect=_all_reduce),
            patch.object(
                _BOOTSTRAP,
                "agree_or_abort",
                agree_or_abort_hook if agree_or_abort_hook is not None else (lambda *a, **k: None),
            ),
            patch.object(_BOOTSTRAP, "digest_agreement", lambda *a, **k: None),
            patch.object(_BOOTSTRAP, "HcclDomainInspector", _FakeInspector),
            patch.object(_BOOTSTRAP, "load_torch_mc2_extension", return_value=(lambda *a, **k: None, None)),
            patch.object(_BOOTSTRAP, "load_torch_mla_extension", return_value=(lambda *a, **k: None, mla_prepare_fn)),
            patch.object(_BOOTSTRAP, "_layer_list", return_value=[kda_layer]),
            patch.object(_BOOTSTRAP, "_mla_layer_list", return_value=[mla_layer]),
            patch.object(_BOOTSTRAP, "_mtp_block_list", return_value=[mtp_block] if enable_mtp else []),
        ):
            ids = _BOOTSTRAP.bootstrap(runner, str(cfg_file))
            gate = _BOOTSTRAP._gate
            return ids, runner, created_groups, gate
    finally:
        ctrl = getattr(runner, "_megakernel_graph_controller", None)
        if ctrl is not None:
            ctrl.close()
        _BOOTSTRAP.uninstall_runner_hooks()


def test_bootstrap_expert_interleave_kda_mla_and_mtp(tmp_path: Path):
    ids, runner, _, _ = _run_bootstrap_simulation(
        tmp_path, world=16, tp_size=8, rank=11, enable_mla=True, enable_mtp=True, expert_interleave=True
    )
    assert ids == [0, 3]
    assert len(runner._megakernel_sessions) == 3


def test_bootstrap_dp2_tp8_ep16_with_mla_and_mtp_takeover(tmp_path: Path):
    ids, runner, created_groups, gate = _run_bootstrap_simulation(
        tmp_path,
        world=16,
        tp_size=8,
        rank=11,  # dp_rank=1, tp_rank=3
        enable_mla=True,
        enable_mtp=True,
        cudagraph_mode_name="FULL_DECODE_ONLY",
        enforce_eager=False,
        fast_full_graph_replay=True,
    )
    # KDA layer 0 + MLA layer 3 + MTP block 45 ALL bootstrap cleanly under DP=2, TP=8, EP=16!
    assert ids == [0, 3]
    assert len(runner._megakernel_sessions) == 3
    kda_sess, mla_sess, mtp_sess = runner._megakernel_sessions
    assert kda_sess.stage_limit == 28
    assert kda_sess.protocol == _ABI.NATIVE_SHARED_PROTOCOL
    assert kda_sess.config.shared_tp_sharded is False
    assert kda_sess.config.native_shared is True
    assert kda_sess.config.propagation_rounds == _COLLECTIVES.admission_control(1, 8, True, replicated_shared=True)
    assert kda_sess.config.local_head_range == (6, 8)  # 16 heads / 8 TP = 2 heads/rank, tp_rank=3 -> [6, 8)
    assert kda_sess.config.ep_rank == 11
    # Alternating backbone ordinals enable ping-pong direct_link between KDA(0) and MLA(3)
    assert (kda_sess.layer_ordinal, mla_sess.layer_ordinal) == (0, 1)
    assert mla_sess.config.ep_world == 16
    assert mla_sess.config.tp_world == 8
    assert mla_sess.config.ep_rank == 11
    assert mla_sess.config.reduce_attn_tp is True
    assert mla_sess.config.enable_mhc is True
    assert mla_sess._int_attrs()[-2:] == [16, 8]
    assert mtp_sess.config.ep_world == 16
    assert mtp_sess.config.tp_world == 8
    assert mtp_sess.config.ep_rank == 11
    assert mtp_sess.config.reduce_attn_tp is True
    assert mtp_sess.config.enable_mhc is False
    assert mtp_sess._int_attrs()[-2:] == [16, 8]
    # Communicator group creation order: control (gloo), 2 tp (hccl), 1 ep (hccl) — zero tp_control Gloo subgroups!
    assert created_groups == [
        ("gloo", list(range(16))),
        ("hccl", list(range(0, 8))),
        ("hccl", list(range(8, 16))),
        ("hccl", list(range(16))),
    ]
    # Graph controller covers BOTH KDA + MLA and uses unified single-collective EP agreement under DP > 1
    ctrl = runner._megakernel_graph_controller
    assert ctrl is not None and ctrl.dp_size == 2
    assert len(ctrl.layer_entries) == 2
    assert ctrl.dp_async_status_check is True
    assert gate._steady_state_predicate is None
    assert gate._skip_non_decode_predicate is None
    assert gate._dp_unified_agreement is not None
    assert gate._dp_preflight_hook is not None
    assert ctrl.is_verified_fast_replay(types.SimpleNamespace(cg_mode=types.SimpleNamespace(name="FULL"))) is False
    assert (
        ctrl.can_skip_non_decode_step_agreement(types.SimpleNamespace(cg_mode=types.SimpleNamespace(name="NONE")))
        is False
    )

    # MK-05 parity: replicated shared experts (tp_size=1 under TP=8) on MLA MUST be rejected!
    with pytest.raises(ValueError, match="disagrees with TP size 8"):
        _run_bootstrap_simulation(
            tmp_path,
            world=16,
            tp_size=8,
            rank=11,
            enable_mla=True,
            bad_mla_shared_tp=True,
            cudagraph_mode_name="NONE",
            enforce_eager=True,
        )

    # Explicit opt-out restores TP-sharded shared experts when requested
    _, runner_shtp, _, _ = _run_bootstrap_simulation(
        tmp_path,
        world=16,
        tp_size=8,
        rank=11,
        enable_mla=False,
        cudagraph_mode_name="NONE",
        enforce_eager=True,
        replicate_shared_experts=False,
    )
    shtp_sess = runner_shtp._megakernel_sessions[0]
    assert shtp_sess.config.shared_tp_sharded is True
    assert shtp_sess.config.propagation_rounds == _COLLECTIVES.admission_control(1, 8, True, replicated_shared=False)

    # Explicit opt-out keeps strict synchronous per-step status checks under fast_full_graph_replay=True
    _, runner_sync, _, _ = _run_bootstrap_simulation(
        tmp_path,
        world=16,
        tp_size=8,
        rank=11,
        enable_mla=True,
        cudagraph_mode_name="FULL_DECODE_ONLY",
        enforce_eager=False,
        fast_full_graph_replay=True,
        dp_async_status_check=False,
    )
    assert runner_sync._megakernel_graph_controller.dp_async_status_check is False

    # Targeting MLA layer 3 for single-layer benchmark under DP=2 eager mode is accepted; unknown layer 99 rejected
    ids_bench, _, _, _ = _run_bootstrap_simulation(
        tmp_path,
        world=16,
        tp_size=8,
        rank=11,
        enable_mla=True,
        cudagraph_mode_name="NONE",
        enforce_eager=True,
        bench_layer=3,
    )
    assert ids_bench == [0, 3]
    with pytest.raises(ValueError, match="invalid single-layer benchmark config"):
        _run_bootstrap_simulation(
            tmp_path,
            world=16,
            tp_size=8,
            rank=11,
            enable_mla=True,
            cudagraph_mode_name="NONE",
            enforce_eager=True,
            bench_layer=99,
        )


def test_bootstrap_dp2_tp1_ep2_uses_stage25_padding_protocol(tmp_path: Path):
    ids, runner, created_groups, gate = _run_bootstrap_simulation(
        tmp_path,
        world=2,
        tp_size=1,
        rank=1,  # dp_rank=1, tp_rank=0
        enable_mla=True,
        cudagraph_mode_name="NONE",
        enforce_eager=True,
        fast_full_graph_replay=False,
    )
    assert ids == [0, 3]
    assert len(runner._megakernel_sessions) == 2
    sess, mla_sess = runner._megakernel_sessions
    assert sess.stage_limit == 25
    assert sess.protocol == _ABI.PADDING_PROTOCOL
    assert sess.config.shared_tp_sharded is False
    assert sess.config.native_shared is False
    assert sess.config.propagation_rounds == _COLLECTIVES.admission_control(1, 1, True)
    assert sess.config.local_head_range == (0, 16)
    assert sess.config.ep_rank == 1
    assert mla_sess.config.ep_world == 2
    assert mla_sess.config.tp_world == 1
    assert mla_sess.config.ep_rank == 1
    assert mla_sess.config.reduce_attn_tp is False
    assert mla_sess._int_attrs()[2] == 0
    assert mla_sess._int_attrs()[-2:] == [2, 1]
    assert gate._dp_unified_agreement is not None
    # tp_size == 1 does not allocate redundant per-TP Gloo groups
    assert created_groups == [
        ("gloo", [0, 1]),
        ("hccl", [0]),
        ("hccl", [1]),
        ("hccl", [0, 1]),
    ]


def test_layer_bench_route_indices_and_fp32_ref_for_dp_tp_ep():
    class _Prepare:
        tp_size = 8
        tp_rank = 3
        replace_allreduce = False

    _Prepare.__name__ = "PrepareAndFinalizeWithMC2"
    _Prepare.__module__ = "vllm_ascend.ops.fused_moe.prepare_finalize"

    extra_mod = types.ModuleType("vllm_ascend.ascend_forward_context")
    extra_mod._EXTRA_CTX = types.SimpleNamespace(  # type: ignore[attr-defined]
        moe_comm_method=types.SimpleNamespace(prepare_finalize=_Prepare()),
        padded_num_tokens=64,
        mc2_mask=torch.ones(64, dtype=torch.bool),
    )
    with patch.dict(sys.modules, {"vllm_ascend.ascend_forward_context": extra_mod}):
        # DP2+TP8+EP16 rank=11 -> tp_rank=3, tp_size=8 -> rows [24..31]
        idx = _BENCH._original_route_indices(64, 8, rank=11, world=16, tp_rank=3, tp_size=8)
        assert torch.equal(idx, torch.arange(24, 32, dtype=torch.int64))
        # Mismatched tp_rank must still fail closed
        with pytest.raises(ValueError, match="original router token partition"):
            _BENCH._original_route_indices(64, 8, rank=11, world=16, tp_rank=2, tp_size=8)

    # MK-10: DP2+TP2+EP4 rows=1 padded to 2 rows -> tp_rank=1 receives 1 pure-padding row (captured_rows == rows == 1);
    # must NOT short-circuit to identity [0] before checking MC2 sharding and mc2_mask!
    class _PrepareTp2:
        tp_size = 2
        tp_rank = 1
        replace_allreduce = False

    _PrepareTp2.__name__ = "PrepareAndFinalizeWithMC2"
    _PrepareTp2.__module__ = "vllm_ascend.ops.fused_moe.prepare_finalize"
    extra_mod_pad = types.ModuleType("vllm_ascend.ascend_forward_context")
    extra_mod_pad._EXTRA_CTX = types.SimpleNamespace(  # type: ignore[attr-defined]
        moe_comm_method=types.SimpleNamespace(prepare_finalize=_PrepareTp2()),
        padded_num_tokens=2,
        mc2_mask=torch.tensor([True, False], dtype=torch.bool),
    )
    with patch.dict(sys.modules, {"vllm_ascend.ascend_forward_context": extra_mod_pad}):
        with pytest.raises(ValueError, match="padded original router partitions"):
            _BENCH._original_route_indices(1, 1, rank=3, world=4, tp_rank=1, tp_size=2)
        # TP=1 still maps identity cleanly
        assert torch.equal(
            _BENCH._original_route_indices(1, 1, rank=1, world=2, tp_rank=0, tp_size=1), torch.tensor([0])
        )

    # MK-10 strict: under TP>1, missing prepare_finalize must NOT guess identity from captured_rows == rows!
    extra_mod_empty = types.ModuleType("vllm_ascend.ascend_forward_context")
    extra_mod_empty._EXTRA_CTX = types.SimpleNamespace(moe_comm_method=None)  # type: ignore[attr-defined]
    with (
        patch.dict(sys.modules, {"vllm_ascend.ascend_forward_context": extra_mod_empty}),
        pytest.raises(ValueError, match="original router token partition"),
    ):
        _BENCH._original_route_indices(1, 1, rank=3, world=4, tp_rank=1, tp_size=2)

    # _resolve_fp32_ref_allreduce keys off tp_size (TP=1 under DP2+EP2 -> False; TP=8 -> True)
    with patch.dict("os.environ", {}, clear=False):
        assert _BENCH._resolve_fp32_ref_allreduce(1, None) is False
        assert _BENCH._resolve_fp32_ref_allreduce(2, None) is False
        assert _BENCH._resolve_fp32_ref_allreduce(8, None) is True


def test_step_trace_accepts_dp_tp_ep_and_rejects_noncontiguous(tmp_path: Path):
    class _DummyRunner:
        device = torch.device("cpu")
        vllm_config = types.SimpleNamespace(
            model_config=types.SimpleNamespace(enforce_eager=True),
            compilation_config=types.SimpleNamespace(cudagraph_mode=types.SimpleNamespace(name="NONE")),
        )

        def execute_model(self, scheduler_output, intermediate_tensors=None, dummy_run=False, is_profile=False):
            return None

        def prepare_inputs(self, scheduler_output, batch_req_state, batch_desc, num_active_loras=0):
            return None

    gate = types.SimpleNamespace(
        set_step_agreement=lambda fn: None,
        set_dp_unified_agreement=lambda fn, **kw: None,
        step_id=lambda *a: "0" * 64,
        is_pure_decode=lambda: False,
    )
    cfg = types.SimpleNamespace(
        decode_step_output_join_attested=True,
        decode_step_target_requests=4,
        decode_step_trace_dir=str(tmp_path / "trace"),
        decode_step_trace_label="dp2_tp8_ep16",
    )
    fake_ps = types.ModuleType("vllm.distributed.parallel_state")
    fake_ps.get_pp_group = lambda: types.SimpleNamespace(world_size=1, device_group="pp")  # type: ignore[attr-defined]
    fake_ps.get_tp_group = lambda: types.SimpleNamespace(world_size=8, device_group="tp")  # type: ignore[attr-defined]
    fake_ps.get_ep_group = lambda: types.SimpleNamespace(world_size=16, device_group="ep")  # type: ignore[attr-defined]
    fake_vllm = types.ModuleType("vllm")
    fake_dist = types.ModuleType("vllm.distributed")
    fake_dist.parallel_state = fake_ps  # type: ignore[attr-defined]
    fake_vllm.distributed = fake_dist  # type: ignore[attr-defined]
    stubs = {
        **_pkg_stubs(_MODS),
        "vllm": fake_vllm,
        "vllm.distributed": fake_dist,
        "vllm.distributed.parallel_state": fake_ps,
    }
    ranks_map = {"tp": list(range(8, 16)), "ep": list(range(16))}
    fake_npu = types.SimpleNamespace(
        Event=lambda enable_timing=True: types.SimpleNamespace(),
        current_stream=lambda dev: types.SimpleNamespace(),
    )
    with (
        patch.dict(sys.modules, stubs),
        patch.object(torch, "npu", fake_npu, create=True),
        patch.object(_TRACE.dist, "is_initialized", return_value=True),
        patch.object(_TRACE.dist, "get_world_size", return_value=16),
        patch.object(_TRACE.dist, "get_rank", return_value=11),
        patch.object(_TRACE.dist, "get_process_group_ranks", side_effect=lambda g: ranks_map[g]),
        patch.object(_TRACE.dist, "new_group", return_value=None),
    ):
        hook = _TRACE.install_decode_step_trace(_DummyRunner(), gate, cfg, group_agreed=True)
        hook.uninstall()

        # Non-contiguous TP must still be rejected
        ranks_map["tp"] = [1, 3, 5, 7, 9, 11, 13, 15]
        with pytest.raises(ValueError, match="DPxTP=EP"):
            _TRACE.install_decode_step_trace(_DummyRunner(), gate, cfg, group_agreed=True)


def test_mk03_mk06_dp_full_graph_fallback_preserves_batch_and_zero_extra_gloo():
    """Verify MK-03 (active rank preserves real input_batch/is_padding on mixed fallback) & MK-06 (symmetric Gloo)."""
    scheduler = _MODS["mega_kernel_scheduler"]

    class _FakeGraphMgr:
        def __init__(self, runner):
            self.model_runner = runner
            self.orig_calls = 0

        def capture(self, *a, **k):
            return None

        def run_fullgraph(self, desc, *a, **k):
            self.orig_calls += 1
            return ("orig_graph", desc)

    class _FakeRunner:
        def __init__(self):
            self.dp_size = 2
            self.max_num_reqs = 8
            self.req_states = object()
            self.real_prepare_calls = 0
            self.dummy_prepare_calls = 0
            self.observed_is_padding: list[object] = []
            self.vllm_config = types.SimpleNamespace(
                model_config=types.SimpleNamespace(enforce_eager=False),
                compilation_config=types.SimpleNamespace(cudagraph_mode=types.SimpleNamespace(name="FULL_DECODE_ONLY")),
            )
            self.input_buffers = types.SimpleNamespace(
                input_ids=torch.zeros(4, dtype=torch.int64),
                positions=torch.zeros(4, dtype=torch.int64),
            )
            self.model_state = types.SimpleNamespace(
                attn_metadata={},
                device_metadata=None,
                prepare_inputs=self._ms_prepare_inputs,
                prepare_dummy_inputs=self._ms_prepare_dummy_inputs,
            )
            self.cudagraph_manager = _FakeGraphMgr(self)

        def _ms_prepare_inputs(self, batch, req_states):
            del batch, req_states
            self.real_prepare_calls += 1
            return {"kind": "real"}

        def _ms_prepare_dummy_inputs(self, num_reqs, num_tokens):
            del num_reqs, num_tokens
            self.dummy_prepare_calls += 1
            return {"kind": "dummy"}

        def model(self, **kwargs):
            return ("eager_model", kwargs.get("kind"))

        def prepare_inputs(self, scheduler_output, batch_req_state, batch_desc, num_active_loras=0):
            del scheduler_output, batch_req_state, batch_desc
            return self._next_batch

        def execute_model(self, scheduler_output, intermediate_tensors=None, dummy_run=False, is_profile=False):
            del intermediate_tensors, is_profile
            if not dummy_run:
                self.prepare_inputs(scheduler_output, None, self._next_desc)
            return self.cudagraph_manager.run_fullgraph(self._next_desc)

    gate = scheduler.V2SchedulerEvidence(_FakeRunner, capture_guard=lambda: True)
    gate.install()
    gate.set_dp_unified_agreement(
        lambda **kw: _COLLECTIVES.DpUnifiedStepDecision(
            accepted=False,
            rows=kw["rows"],
            any_dummy=True,
            any_active=True,
            need_sync_status=True,
            any_full_plan=False,
        ),
        tp_size=2,
    )
    runner = _FakeRunner()
    pool = _SESSION.SharedStepBufferPool(torch.device("cpu"), control_device=torch.device("cpu"))
    ctrl = _GRAPH.MegaKernelGraphController(
        runner=runner,
        gate=gate,
        coordinator=None,
        pool=pool,
        layer_entries=[],
        abi=types.SimpleNamespace(max_rows_per_source=16, max_total_rows=32),
        world=4,
        control_device=torch.device("cpu"),
        control_group="ctrl",
        dp_size=2,
        manager_cls=_FakeGraphMgr,
        fast_full_graph_replay=True,
    )
    ctrl.install()

    class _HashDesc:
        def __init__(self, num_tokens: int, num_reqs: int):
            self.cg_mode = types.SimpleNamespace(name="FULL")
            self.num_tokens = num_tokens
            self.num_reqs = num_reqs

    desc_with_plan = _HashDesc(num_tokens=4, num_reqs=4)
    desc_without_plan = _HashDesc(num_tokens=32, num_reqs=32)
    ctrl._plans[desc_with_plan] = types.SimpleNamespace(padded_rows=4, tokens_per_req=1)  # type: ignore[assignment]

    fake_vllm_cfg = types.ModuleType("vllm.config")
    fake_vllm_cfg.set_current_vllm_config = lambda cfg: patch.dict({}, {})  # type: ignore[attr-defined]
    fake_vllm_comp = types.ModuleType("vllm.config.compilation")
    fake_vllm_comp.CUDAGraphMode = types.SimpleNamespace(NONE="NONE")  # type: ignore[attr-defined]
    fake_vllm_fc = types.ModuleType("vllm.forward_context")

    def _capture_set_fc(attn_metadata, vllm_config, **kwargs):
        del attn_metadata, vllm_config
        runner.observed_is_padding.append(kwargs.get("is_padding"))
        return patch.dict({}, {})

    fake_vllm_fc.set_forward_context = _capture_set_fc  # type: ignore[attr-defined]
    stubs = {
        "vllm.config": fake_vllm_cfg,
        "vllm.config.compilation": fake_vllm_comp,
        "vllm.forward_context": fake_vllm_fc,
    }
    preflight_calls: list[bool] = []
    real_pad_mask = torch.tensor([False, False, True, True], dtype=torch.bool)
    active_batch = types.SimpleNamespace(
        input_ids=torch.arange(4, dtype=torch.int64),
        positions=torch.arange(4, dtype=torch.int64),
        is_padding=real_pad_mask,
    )
    active_sched = types.SimpleNamespace(total_num_scheduled_tokens=2, num_scheduled_tokens={"r0": 1, "r1": 1})
    try:
        with (
            patch.dict(sys.modules, stubs),
            patch.object(
                _GRAPH,
                "coordinate_layer_preflight",
                side_effect=lambda err, ok, *a, **k: (preflight_calls.append(bool(ok)), False)[1],
            ),
        ):
            # 1. Active DP rank on mixed step with plan -> 0 extra Gloo preflights, real prepare_inputs preserved!
            runner._next_batch = active_batch
            runner._next_desc = desc_with_plan
            out = runner.execute_model(active_sched, dummy_run=False, is_profile=False)
            assert out == ("eager_model", "real")
            assert runner.real_prepare_calls == 1 and runner.dummy_prepare_calls == 0
            assert runner.observed_is_padding[-1] is real_pad_mask
            assert preflight_calls == []

            # 2. Dummy DP rank on mixed step with plan -> 0 extra Gloo preflights, prepare_dummy_inputs used!
            out = runner.execute_model(active_sched, dummy_run=True, is_profile=False)
            assert out == ("eager_model", "dummy")
            assert runner.real_prepare_calls == 1 and runner.dummy_prepare_calls == 1
            assert runner.observed_is_padding[-1] is None
            assert preflight_calls == []

            # 3. Rejected step on plan-absent desc -> 0 extra Gloo preflights (symmetric with plan-present rank!)
            runner._next_desc = desc_without_plan
            out = runner.execute_model(active_sched, dummy_run=True, is_profile=False)
            assert out == ("orig_graph", desc_without_plan)
            assert preflight_calls == []

            # 4. Globally ACCEPTED unified DP FULL step hitting plan-absent desc -> aborts cleanly with 0 extra Gloo!
            with (
                patch.object(gate, "is_pure_decode", return_value=True),
                pytest.raises(_COLLECTIVES.MegaKernelCollectiveError, match="missing agreed preflight cache or plan"),
            ):
                runner.cudagraph_manager.run_fullgraph(desc_without_plan)
            assert preflight_calls == []
    finally:
        ctrl.close()
        gate.uninstall()


def test_mk04_mk08_dp_full_graph_cache_ptr_check_and_step2_status_guard():
    """Verify MK-04 (normal preflight catches KDA cache ptr replacement) & MK-08 (DP checks status every step)."""
    dev = torch.device("cpu")
    pool = _SESSION.SharedStepBufferPool(dev, control_device=dev)
    conv_a = torch.zeros((4, 3, 2 * 384), dtype=torch.bfloat16)
    rec_a = torch.zeros((4, 2, 128, 128), dtype=torch.float32)
    conv_b = torch.zeros((4, 3, 2 * 384), dtype=torch.bfloat16)
    rec_b = torch.zeros((4, 2, 128, 128), dtype=torch.float32)
    layer0 = types.SimpleNamespace(
        layer_idx=0,
        layer_kind="kda",
        self_attn=types.SimpleNamespace(prefix="l0", kv_cache=(conv_a, rec_a)),
    )
    layer2 = types.SimpleNamespace(
        layer_idx=2,
        layer_kind="kda",
        self_attn=types.SimpleNamespace(prefix="l2", kv_cache=(conv_b, rec_b)),
    )
    fake_backend = types.SimpleNamespace(validate_static_once=lambda lyr: None)
    status_slab = torch.zeros((8,), dtype=torch.int32)
    plan = types.SimpleNamespace(
        padded_rows=4,
        tokens_per_req=1,
        direct_live_ssm=True,
        in_graph_ssm_commit=False,
        verified_once=True,
        replay_count=1,
        group_rep_layers=[(layer0, fake_backend)],
        layer_slot_groups={0: "g0", 2: "g0"},
        rep_live_ptrs={
            0: (int(conv_a.data_ptr()), int(rec_a.data_ptr())),
            2: (int(conv_b.data_ptr()), int(rec_b.data_ptr())),
        },
        mla_layers=[],
        mla_live_ptrs={},
        status_slab_view=status_slab,
        mla_status_slab_view=None,
        layer_bindings={},
    )
    gate = types.SimpleNamespace(
        is_pure_decode=lambda: True,
        execution_mode=lambda: "full_graph",
        current_step_actual_rows=lambda: 2,
        current_step_rows=lambda: 4,
        current_step_tokens_per_req=lambda: 1,
        current_step_cache=lambda: None,
        current_step_batch=lambda: None,
        current_step_reason=lambda: "pure_decode:full_graph",
    )
    runner = types.SimpleNamespace(model_state=types.SimpleNamespace(attn_metadata={}))
    ctrl = _GRAPH.MegaKernelGraphController(
        runner=runner,
        gate=gate,
        coordinator=None,
        pool=pool,
        layer_entries=[(layer0, fake_backend), (layer2, fake_backend)],
        abi=types.SimpleNamespace(max_rows_per_source=16, max_total_rows=32),
        world=4,
        control_device=dev,
        control_group="ctrl",
        dp_size=2,
        manager_cls=type("_Mgr", (), {"capture": lambda *a: None, "run_fullgraph": lambda *a: None}),
        direct_live_ssm=True,
        fast_full_graph_replay=True,
        status_check_interval=0,
    )
    # MK-04: Replace non-representative layer 2's kv_cache with a new tensor of identical shape/dtype/device!
    layer2.self_attn.kv_cache = (torch.zeros_like(conv_b), torch.zeros_like(rec_b))
    fake_decoded = types.SimpleNamespace(
        conv_state=conv_a,
        recurrent_state=rec_a,
        conv_slots_i64=torch.zeros(4, dtype=torch.int64),
        recurrent_slots_i64=torch.zeros(4, dtype=torch.int64),
        conv_writeback=None,
        actual_rows=2,
        rows=4,
    )
    with (
        patch.object(_GRAPH, "prepare_decode_inputs", return_value=fake_decoded),
        patch.object(_GRAPH, "validate_batched_non_spec_host_checks", lambda *a, **k: None),
        patch.object(
            _GRAPH, "coordinate_layer_preflight", side_effect=lambda err, ok, *a, **k: bool(ok and err is None)
        ),
    ):
        accepted, _, _, local_err = ctrl._preflight_replay(plan)
        assert accepted is False
        assert isinstance(local_err, _MODS["mega_kernel_adapter"].UnsupportedDecode)
        assert "live SSM cache pointer changed" in str(local_err)

    # MK-08: Even with fast_full_graph_replay=True, status_check_interval=0, verified_once=True:
    # under dp_size=2, step-2 non-zero kernel status MUST still be detected and raise MegaKernelCollectiveError!
    status_slab[3] = 7
    with (
        patch.object(_GRAPH.dist, "all_reduce", lambda tensor, op=None, group=None: None),
        pytest.raises(_COLLECTIVES.MegaKernelCollectiveError, match="status check failed"),
    ):
        ctrl._commit_replay(plan, [])

    # MK-04 ordinary graph: missing rep_live_ptrs (even with direct_live_ssm=False) must also reject replay!
    ctrl_ord = _GRAPH.MegaKernelGraphController(
        runner=runner,
        gate=gate,
        coordinator=None,
        pool=pool,
        layer_entries=[(layer0, fake_backend)],
        abi=types.SimpleNamespace(max_rows_per_source=16, max_total_rows=32),
        world=4,
        control_device=dev,
        control_group="ctrl",
        dp_size=2,
        manager_cls=type("_Mgr", (), {"capture": lambda *a: None, "run_fullgraph": lambda *a: None}),
        direct_live_ssm=False,
        fast_full_graph_replay=False,
    )
    ord_plan = types.SimpleNamespace(**{**vars(plan), "direct_live_ssm": False, "rep_live_ptrs": {}})
    with (
        patch.object(_GRAPH, "prepare_decode_inputs", return_value=fake_decoded),
        patch.object(_GRAPH, "validate_batched_non_spec_host_checks", lambda *a, **k: None),
        patch.object(
            _GRAPH, "coordinate_layer_preflight", side_effect=lambda err, ok, *a, **k: bool(ok and err is None)
        ),
    ):
        acc, _, _, err = ctrl_ord._preflight_replay(ord_plan)
        assert acc is False and "live SSM cache pointer" in str(err)

    # MK-04 DP=1 fast replay: missing rep_live_ptrs (empty, missing rep layer, or missing non-rep layer) must reject!
    layer2.self_attn.kv_cache = (conv_b, rec_b)
    fast_meta = {
        "l0": types.SimpleNamespace(
            pcp_context=None,
            num_prefills=0,
            num_spec_decodes=0,
            num_decodes=2,
            num_actual_tokens=2,
            num_decode_tokens=2,
            non_spec_decode_metadata=types.SimpleNamespace(
                causal_conv1d=types.SimpleNamespace(cache_indices=torch.zeros(4, dtype=torch.int64))
            ),
            non_spec_state_indices_tensor=torch.zeros(4, dtype=torch.int64),
        )
    }
    ctrl_fast = _GRAPH.MegaKernelGraphController(
        runner=types.SimpleNamespace(model_state=types.SimpleNamespace(attn_metadata=fast_meta)),
        gate=gate,
        coordinator=None,
        pool=pool,
        layer_entries=[(layer0, fake_backend), (layer2, fake_backend)],
        abi=types.SimpleNamespace(max_rows_per_source=16, max_total_rows=32),
        world=1,
        control_device=dev,
        control_group=None,
        dp_size=1,
        manager_cls=type("_Mgr", (), {"capture": lambda *a: None, "run_fullgraph": lambda *a: None}),
        direct_live_ssm=True,
        fast_full_graph_replay=True,
    )
    for bad_ptrs in (
        {},
        {2: (int(conv_b.data_ptr()), int(rec_b.data_ptr()))},
        {0: (int(conv_a.data_ptr()), int(rec_a.data_ptr()))},
    ):
        fast_plan_bad = types.SimpleNamespace(**{**vars(plan), "rep_live_ptrs": bad_ptrs})
        acc, _, _, err = ctrl_fast._fast_preflight_replay(fast_plan_bad)
        assert acc is False and "live SSM cache pointer" in str(err)

    # MK-06: _agree_capture_descriptors rejects identical FULL [4, 8] when PIECEWISE descriptors differ ([4, 8] vs [8])!
    class _ModeKey:
        def __init__(self, name: str):
            self.name = name

    class _HashCapDesc:
        def __init__(self, mode_name: str, num_tokens: int):
            self.cg_mode = _ModeKey(mode_name)
            self.num_tokens = num_tokens
            self.num_reqs = num_tokens
            self.uniform_token_count = 1
            self.max_query_len = 1
            self.num_ubatches = 1
            self.num_active_loras = 0

    full_mode, pw_mode = _ModeKey("FULL"), _ModeKey("PIECEWISE")
    mgr_a = types.SimpleNamespace(
        _capture_descs={
            full_mode: [_HashCapDesc("FULL", 4), _HashCapDesc("FULL", 8)],
            pw_mode: [_HashCapDesc("PIECEWISE", 4), _HashCapDesc("PIECEWISE", 8)],
        }
    )
    peer_pw_mismatch = (
        ("PIECEWISE", 1, (("PIECEWISE", 8, 8, 1, 1, 1, 0, False),)),
        (
            "FULL",
            2,
            (
                ("FULL", 4, 4, 1, 1, 1, 0, False),
                ("FULL", 8, 8, 1, 1, 1, 0, False),
            ),
        ),
    )
    with (
        patch.object(_GRAPH.dist, "is_initialized", return_value=True),
        patch.object(
            _GRAPH.dist,
            "all_gather_object",
            side_effect=lambda out, obj, group=None: (
                out.__setitem__(0, obj),
                out.__setitem__(1, peer_pw_mismatch),
                out.__setitem__(2, obj),
                out.__setitem__(3, obj),
            ),
        ),
        pytest.raises(_COLLECTIVES.MegaKernelCollectiveError, match="capture descriptor sequence"),
    ):
        ctrl._agree_capture_descriptors(mgr_a)


def test_mk05_mk09_shared_expert_tp_layout_and_manifest_migration(tmp_path: Path):
    """Verify MK-05 (replicated shared experts / bad width rejected) & MK-09 (stage_limit default + TP1 migration)."""
    manifest_mod = _MODS["mega_kernel_manifest"]
    kda = _make_bootstrap_kda_layer(layer_idx=0, ep_rank=3, ep_world=4, tp_rank=1, tp_size=2)

    # MK-09: model_attributes defaults to stage 25 for TP=1 and stage 28 for TP>1, rejecting mismatched overrides
    assert manifest_mod.model_attributes(kda, 1)["stage_limit"] == 25
    assert manifest_mod.model_attributes(kda, 8)["stage_limit"] == 28
    assert manifest_mod.model_attributes(kda, 16, tp_size=1)["stage_limit"] == 25
    assert manifest_mod.model_attributes(kda, 16, tp_size=8)["stage_limit"] == 28
    with pytest.raises(ValueError, match="invalid MC2 stage_limit"):
        manifest_mod.model_attributes(kda, 1, stage_limit=28)
    with pytest.raises(ValueError, match="invalid MC2 stage_limit"):
        manifest_mod.model_attributes(kda, 4, tp_size=2, stage_limit=25)

    # MK-05a: Valid TP=2 shared expert passes
    manifest_mod.validate_shared_expert_tp_layout(
        kda, tp_rank=1, tp_size=2, local_shared_width=1024, model_shared_intermediate=2048
    )
    # MK-05b: Replicated shared expert (enable_shared_expert_dp sets tp_size=1, tp_rank=0, full 2048 width) rejected!
    kda_dp = _make_bootstrap_kda_layer(layer_idx=0, ep_rank=3, ep_world=4, tp_rank=1, tp_size=2)
    kda_dp.mlp.shared_experts.down_proj.tp_size = 1
    kda_dp.mlp.shared_experts.down_proj.tp_rank = 0
    kda_dp.mlp.shared_experts.gate_up_proj.tp_size = 1
    kda_dp.mlp.shared_experts.gate_up_proj.tp_rank = 0
    with pytest.raises(ValueError, match="disagrees with TP size"):
        manifest_mod.validate_shared_expert_tp_layout(
            kda_dp, tp_rank=1, tp_size=2, local_shared_width=2048, model_shared_intermediate=4096
        )
    # MK-05 strict: invalid string tp_size or missing sharding metadata under TP>1 must be rejected!
    kda_str = _make_bootstrap_kda_layer(layer_idx=0, ep_rank=3, ep_world=4, tp_rank=1, tp_size=2)
    kda_str.mlp.shared_experts.down_proj.tp_size = "1"
    with pytest.raises(ValueError, match="disagrees with TP size"):
        manifest_mod.validate_shared_expert_tp_layout(kda_str, tp_rank=1, tp_size=2, local_shared_width=1024)
    kda_bare = types.SimpleNamespace(
        mlp=types.SimpleNamespace(
            shared_experts=types.SimpleNamespace(
                gate_up_proj=types.SimpleNamespace(),
                down_proj=types.SimpleNamespace(),
            )
        )
    )
    with pytest.raises(ValueError, match="cannot prove shared_experts is TP-sharded"):
        manifest_mod.validate_shared_expert_tp_layout(kda_bare, tp_rank=1, tp_size=2, local_shared_width=1024)
    # MK-05 fine-grained shared_expert_tensor_parallel_size > 1 rejected in bootstrap even under TP=1!
    fake_fg = types.SimpleNamespace(
        enable_force_eplb=False,
        enable_shared_expert_dp=False,
        finegrained_tp_config=types.SimpleNamespace(shared_expert_tensor_parallel_size=2),
    )
    header_fg = tmp_path / "fg.h"
    header_fg.write_text("// stub\n", encoding="utf-8")
    cfg_fg = tmp_path / "fg.json"
    cfg_fg.write_text(
        json.dumps(
            {
                "reviewed_generated_header": True,
                "expert_postprocessed": True,
                "weights_and_groups_static_for_process": True,
                "accept_loaded_weight_self_consistency": True,
                "generated_header_path": str(header_fg),
                "opapi_path": str(header_fg),
                "tp_algorithm": "AllReduce=ring",
                "ep_algorithm": "AlltoAll=alltoall",
                "max_rows_per_source": 32,
                "max_total_rows": 64,
            }
        ),
        encoding="utf-8",
    )

    class _FgRunner:
        def prepare_inputs(self, scheduler_output, batch_req_state, batch_desc, num_active_loras=0):
            return None

        def execute_model(self, scheduler_output, dummy_run=False, is_profile=False):
            return None

    rfg = _FgRunner()
    rfg.model = types.SimpleNamespace()
    rfg.ascend_config = fake_fg
    rfg.vllm_config = types.SimpleNamespace(
        model_config=types.SimpleNamespace(enforce_eager=True),
        compilation_config=types.SimpleNamespace(cudagraph_mode=types.SimpleNamespace(name="NONE")),
    )
    fake_ps_fg = types.ModuleType("vllm.distributed.parallel_state")
    fake_ps_fg.get_pp_group = lambda: types.SimpleNamespace(world_size=1, device_group="pp")  # type: ignore[attr-defined]
    fake_ps_fg.get_tp_group = lambda: types.SimpleNamespace(world_size=1, rank_in_group=0, device_group="tp")  # type: ignore[attr-defined]
    fake_ps_fg.get_ep_group = lambda: types.SimpleNamespace(world_size=2, rank_in_group=0, device_group="ep")  # type: ignore[attr-defined]
    fake_vllm_fg = types.ModuleType("vllm")
    fake_dist_fg = types.ModuleType("vllm.distributed")
    fake_dist_fg.parallel_state = fake_ps_fg  # type: ignore[attr-defined]
    fake_vllm_fg.distributed = fake_dist_fg  # type: ignore[attr-defined]
    _BOOTSTRAP.install_runner_hooks(_FgRunner)
    try:
        real_dev = torch.device
        with (
            patch.dict(
                sys.modules,
                {
                    "vllm": fake_vllm_fg,
                    "vllm.distributed": fake_dist_fg,
                    "vllm.distributed.parallel_state": fake_ps_fg,
                },
            ),
            patch.object(
                torch,
                "npu",
                types.SimpleNamespace(current_device=lambda: 0, synchronize=lambda d=None: None),
                create=True,
            ),
            patch.object(
                _BOOTSTRAP.torch,
                "device",
                lambda *a, **k: real_dev("cpu") if a and a[0] == "npu" else real_dev(*a, **k),
            ),
            patch.object(_BOOTSTRAP.dist, "is_initialized", return_value=True),
            patch.object(_BOOTSTRAP.dist, "get_world_size", return_value=2),
            patch.object(_BOOTSTRAP.dist, "get_rank", return_value=0),
            patch.object(
                _BOOTSTRAP.dist,
                "get_process_group_ranks",
                side_effect=lambda g: [0] if g == "tp" else [0, 1],
            ),
            patch.object(_BOOTSTRAP, "agree_or_abort", lambda *a, **k: None),
            pytest.raises(ValueError, match="shared_expert_tensor_parallel_size"),
        ):
            _BOOTSTRAP.bootstrap(rfg, str(cfg_fg))
    finally:
        _BOOTSTRAP.uninstall_runner_hooks()
    # MK-05c: Wrong model_shared_intermediate (1, 4096, string "2048", float 2048.9, bool True) rejected!
    for bad_raw in ("2048", 2048.9, True):
        with pytest.raises(ValueError, match="disagrees with"):
            manifest_mod.validate_shared_expert_tp_layout(
                kda, tp_rank=1, tp_size=2, local_shared_width=1024, model_shared_intermediate=bad_raw
            )
    mapped_w = _MODS["mega_kernel_weights"].map_static_weights(
        kda, ep_rank=3, ep_world=4, allow_nz=False, expert_postprocessed=True
    )
    bad_item = {
        "model_shared_intermediate": 4096,
        "expert_shard_digests": ["0" * 64] * 4,
        "head_shard_digests": ["1" * 64] * 2,
        "shared_shard_digests": ["2" * 64] * 2,
    }
    for bad_val in (4096, 1, "2048", 2048.9, True):
        bad_item["model_shared_intermediate"] = bad_val
        with pytest.raises(ValueError, match="model_shared_intermediate"):
            _BOOTSTRAP._verify_layer_weights_startup(
                mapped_w, bad_item, heads=8, tp_rank=1, ep_rank=3, world=4, tp_size=2
            )

    # MK-09b: Legacy world==1 external manifest with NATIVE_SHARED_PROTOCOL gives explicit migration error!
    header_path = tmp_path / "legacy_h.h"
    header_path.write_text("// stub\n", encoding="utf-8")
    header_sha = hashlib.sha256(header_path.read_bytes()).hexdigest()
    legacy_manifest = tmp_path / "legacy_manifest.json"
    legacy_manifest.write_text(
        json.dumps(
            {
                "schema": "megakernel.model_manifest.v1",
                "protocol": _ABI.NATIVE_SHARED_PROTOCOL,
                "generated_header_sha256": header_sha,
                "max_rows_per_source": 64,
                "max_total_rows": 64,
                "model_digest": "f" * 64,
                "layers": {"0": {}},
            }
        ),
        encoding="utf-8",
    )
    cfg_file = tmp_path / "legacy_cfg.json"
    cfg_file.write_text(
        json.dumps(
            {
                "reviewed_generated_header": True,
                "expert_postprocessed": True,
                "weights_and_groups_static_for_process": True,
                "generated_header_path": str(header_path),
                "manifest_path": str(legacy_manifest),
                "opapi_path": str(header_path),
                "tp_algorithm": "AllReduce=ring",
                "ep_algorithm": "AlltoAll=alltoall",
            }
        ),
        encoding="utf-8",
    )

    class _Runner1:
        def prepare_inputs(self, scheduler_output, batch_req_state, batch_desc, num_active_loras=0):
            return None

        def execute_model(self, scheduler_output, dummy_run=False, is_profile=False):
            return None

    r1 = _Runner1()
    r1.model = types.SimpleNamespace()
    r1.vllm_config = types.SimpleNamespace(
        model_config=types.SimpleNamespace(enforce_eager=True),
        compilation_config=types.SimpleNamespace(cudagraph_mode=types.SimpleNamespace(name="NONE")),
    )
    fake_ps = types.ModuleType("vllm.distributed.parallel_state")
    fake_ps.get_pp_group = lambda: types.SimpleNamespace(world_size=1, device_group="pp")  # type: ignore[attr-defined]
    fake_ps.get_tp_group = lambda: types.SimpleNamespace(world_size=1, rank_in_group=0, device_group="tp")  # type: ignore[attr-defined]
    fake_ps.get_ep_group = lambda: types.SimpleNamespace(world_size=1, rank_in_group=0, device_group="ep")  # type: ignore[attr-defined]
    fake_vllm = types.ModuleType("vllm")
    fake_dist = types.ModuleType("vllm.distributed")
    fake_dist.parallel_state = fake_ps  # type: ignore[attr-defined]
    fake_vllm.distributed = fake_dist  # type: ignore[attr-defined]
    fake_ascend_cfg = types.ModuleType("vllm_ascend.ascend_config")
    fake_ascend_cfg.get_ascend_config = lambda: types.SimpleNamespace(enable_force_eplb=False)  # type: ignore[attr-defined]
    stubs = {
        "vllm": fake_vllm,
        "vllm.distributed": fake_dist,
        "vllm.distributed.parallel_state": fake_ps,
        "vllm_ascend.ascend_config": fake_ascend_cfg,
    }
    real_device = torch.device
    fake_npu = types.SimpleNamespace(current_device=lambda: 0, synchronize=lambda d=None: None)
    _BOOTSTRAP.install_runner_hooks(_Runner1)
    try:
        with (
            patch.dict(sys.modules, stubs),
            patch.object(torch, "npu", fake_npu, create=True),
            patch.object(
                _BOOTSTRAP.torch,
                "device",
                lambda *a, **k: real_device("cpu") if a and a[0] == "npu" else real_device(*a, **k),
            ),
            patch.object(_BOOTSTRAP.dist, "is_initialized", return_value=True),
            patch.object(_BOOTSTRAP.dist, "get_world_size", return_value=1),
            patch.object(_BOOTSTRAP.dist, "get_rank", return_value=0),
            patch.object(_BOOTSTRAP.dist, "get_process_group_ranks", return_value=[0]),
            patch.object(_BOOTSTRAP.dist, "new_group", return_value="g"),
            patch.object(
                _BOOTSTRAP.dist,
                "all_gather_object",
                side_effect=lambda out, obj, group=None: out.__setitem__(0, obj),
            ),
            patch.object(_BOOTSTRAP, "agree_or_abort", lambda *a, **k: None),
            patch.object(_BOOTSTRAP, "digest_agreement", lambda *a, **k: None),
            patch.object(_BOOTSTRAP, "_layer_list", return_value=[types.SimpleNamespace(layer_idx=0)]),
            pytest.raises(ValueError, match="regenerate and re-review legacy stage-28 manifest"),
        ):
            _BOOTSTRAP.bootstrap(r1, str(cfg_file))
    finally:
        _BOOTSTRAP.uninstall_runner_hooks()


def test_dp11_unified_packed_payload_canonical_and_bounds():
    """Verify DP-11: scratch sizing, 128-bit BLAKE2b canonical encoding, INT32_MIN reset, and overflow safety."""
    assert _COLLECTIVES.dp_unified_step_scratch_numel(2, 1) == 13
    assert _COLLECTIVES.dp_unified_step_scratch_numel(2, 4) == 45
    assert _COLLECTIVES.dp_unified_step_scratch_numel(4, 4) == 77
    assert _COLLECTIVES.dp_unified_step_scratch_numel(8, 2) == 141

    # Canonical encoding: ambiguous concatenations, reversed order, Unicode, endianness, unsigned overflow
    c2 = np.array([10, 20], dtype="<i8")
    n2 = np.array([1, 1], dtype="<i4")
    fp_ab_c = _COLLECTIVES.compute_tp_batch_fingerprint_words(2, ["ab", "c"], c2, n2)
    fp_a_bc = _COLLECTIVES.compute_tp_batch_fingerprint_words(2, ["a", "bc"], c2, n2)
    fp_rev = _COLLECTIVES.compute_tp_batch_fingerprint_words(2, ["c", "ab"], c2, n2)
    fp_be = _COLLECTIVES.compute_tp_batch_fingerprint_words(
        2, ["ab", "c"], np.array([10, 20], dtype=">i8"), np.array([1, 1], dtype=">i4")
    )
    fp_uni = _COLLECTIVES.compute_tp_batch_fingerprint_words(2, ["请求α", "🚀"], c2, n2)
    assert len(fp_ab_c) == 8 and all(type(w) is int and 0 <= w <= 0xFFFF for w in fp_ab_c)
    assert fp_ab_c != fp_a_bc
    assert fp_ab_c != fp_rev
    assert fp_ab_c == fp_be
    assert fp_uni != fp_ab_c
    with pytest.raises(ValueError, match="unsigned integer exceeding signed int64"):
        _COLLECTIVES.compute_tp_batch_fingerprint_words(
            1, ["r0"], np.array([2**63], dtype=np.uint64), np.array([1], dtype=np.int32)
        )

    # Stale scratch reset to INT32_MIN + out-of-range word/geometry converted cleanly to status=2 / status=1
    stale_scratch = torch.full((77,), 12345, dtype=torch.int32)
    seen_payloads: list[list[int]] = []

    def _capture_ar(tensor, op=None, group=None):
        seen_payloads.append(tensor.tolist())
        # Fill other DP slots as if peers matched
        for d in range(4):
            if d != 2:
                base = 13 + 16 * d
                for k in range(8):
                    tensor[base + k] = 0
                    tensor[base + 8 + k] = 0

    with patch.object(_COLLECTIVES.dist, "all_reduce", side_effect=_capture_ar):
        dec = _COLLECTIVES.agree_dp_step_unified(
            is_dummy=False,
            accepted=True,
            execution_mode="full_graph",
            rows=16,
            tokens_per_req=1,
            padded_tokens=16,
            max_rows_per_source=64,
            max_total_rows=256,
            world=16,
            dp_size=4,
            tp_size=4,
            dp_rank=2,
            device="cpu",
            ep_group="ep",
            need_sync_status=False,
            tp_fingerprint_words=fp_ab_c,
            scratch=stale_scratch,
        )
    assert dec == _COLLECTIVES.DpUnifiedStepDecision(True, 16, False, True, False)
    # Before peers filled slots, all other DP slots were reset to INT32_MIN (not stale 12345!)
    for d in (0, 1, 3):
        base = 13 + 16 * d
        assert seen_payloads[0][base : base + 16] == [-(2**31)] * 16

    # Invalid word (65536) converts into status=2 before entering all_reduce (no pre-collective crash!)
    with (
        patch.object(_COLLECTIVES.dist, "all_reduce", lambda tensor, op=None, group=None: None),
        pytest.raises(_COLLECTIVES.MegaKernelCollectiveError, match="unified DP step coordination failed"),
    ):
        _COLLECTIVES.agree_dp_step_unified(
            is_dummy=False,
            accepted=True,
            execution_mode="full_graph",
            rows=16,
            tokens_per_req=1,
            padded_tokens=16,
            max_rows_per_source=64,
            max_total_rows=256,
            world=4,
            dp_size=2,
            tp_size=2,
            dp_rank=0,
            device="cpu",
            ep_group="ep",
            tp_fingerprint_words=(65536, 0, 0, 0, 0, 0, 0, 0),
        )

    # Geometry >= 2^31 rejected cleanly as status=1 without int32 tensor construction crash
    with patch.object(_COLLECTIVES.dist, "all_reduce", lambda tensor, op=None, group=None: None):
        dec_oob = _COLLECTIVES.agree_dp_step_unified(
            is_dummy=False,
            accepted=True,
            execution_mode="full_graph",
            rows=2**31,
            tokens_per_req=1,
            padded_tokens=2**31,
            max_rows_per_source=2**32,
            max_total_rows=2**34,
            world=2,
            dp_size=2,
            tp_size=1,
            dp_rank=0,
            device="cpu",
            ep_group="ep",
        )
    assert dec_oob.accepted is False


def test_dp03_dp01_unified_preflight_rejects_unsafe_slots_and_bad_metadata():
    """Verify DP-01 & DP-03: unified preflight catches bad slots/query/non-rep ptrs/narrowing and accepts 2D (N,1)."""
    dev = torch.device("cpu")
    conv_a = torch.zeros(4, 3, 2 * 384, dtype=torch.bfloat16)
    rec_a = torch.zeros(4, 2, 128, 128, dtype=torch.float32)
    conv_b = torch.zeros(4, 3, 2 * 384, dtype=torch.bfloat16)
    rec_b = torch.zeros(4, 2, 128, 128, dtype=torch.float32)

    def _make_kda(layer_idx: int, prefix: str, conv: torch.Tensor, rec: torch.Tensor):
        return types.SimpleNamespace(
            layer_idx=layer_idx,
            num_hidden_layers=60,
            layer_kind="kda",
            _mlp_is_moe=True,
            mhc=True,
            is_mtp_layer=False,
            is_sequence_parallel=False,
            mlp=types.SimpleNamespace(enable_eplb=False),
            self_attn=types.SimpleNamespace(
                prefix=prefix,
                pcp_size=1,
                kv_cache=(conv, rec),
                num_heads=4,
                local_num_heads=2,
                head_dim=128,
            ),
        )

    class _HashDesc:
        def __init__(self, mode_name: str, num_reqs: int, num_tokens: int):
            self.cg_mode = types.SimpleNamespace(name=mode_name)
            self.num_reqs = num_reqs
            self.num_tokens = num_tokens

    layer0 = _make_kda(0, "l0", conv_a, rec_a)
    layer2 = _make_kda(2, "l2", conv_b, rec_b)
    desc = _HashDesc("FULL", 4, 4)
    status_slab = torch.zeros(16, dtype=torch.int32)
    plan = _GRAPH.FullGraphPlan(
        desc=desc,
        padded_rows=4,
        tokens_per_req=1,
        padded_tokens=4,
        stream_ptr=0,
        bucket_key=(4, 1),
        bucket=types.SimpleNamespace(set_active_rows=lambda n: None),
        layer_bindings={},
        conv_slots_i64=torch.zeros(4, dtype=torch.int64),
        rec_init_slots_i64=torch.zeros(4, dtype=torch.int64),
        conv_offsets_i64=None,
        spec_rec_slots_i64=None,
        layer_slot_groups={0: "g0", 2: "g0"},
        status_slab_view=status_slab,
        direct_live_ssm=True,
        verified_once=True,
        replay_count=1,
        group_rep_layers=[(layer0, None)],
        rep_live_ptrs={
            0: (int(conv_a.data_ptr()), int(rec_a.data_ptr())),
            2: (int(conv_b.data_ptr()), int(rec_b.data_ptr())),
        },
    )

    def _make_meta(slots_c, slots_r, qsl):
        return types.SimpleNamespace(
            pcp_context=None,
            num_prefills=0,
            num_spec_decodes=0,
            num_decodes=2,
            num_actual_tokens=2,
            num_decode_tokens=2,
            non_spec_query_start_loc=qsl,
            non_spec_decode_metadata=types.SimpleNamespace(causal_conv1d=types.SimpleNamespace(cache_indices=slots_c)),
            non_spec_state_indices_tensor=slots_r,
        )

    runner = types.SimpleNamespace(model_state=types.SimpleNamespace(attn_metadata={}))
    fake_backend = types.SimpleNamespace(validate_static_once=lambda lyr: None)
    pool = types.SimpleNamespace(device=dev, _mark_sessions_failed=lambda: None)
    ctrl = _GRAPH.MegaKernelGraphController(
        runner=runner,
        gate=types.SimpleNamespace(),
        coordinator=None,
        pool=pool,
        layer_entries=[(layer0, fake_backend), (layer2, fake_backend)],
        abi=types.SimpleNamespace(max_rows_per_source=16, max_total_rows=64),
        world=4,
        control_device=dev,
        control_group="ctrl",
        dp_size=2,
        manager_cls=type("_Mgr", (), {"capture": lambda *a: None, "run_fullgraph": lambda *a: None}),
        direct_live_ssm=True,
        fast_full_graph_replay=True,
        dp_async_status_check=True,
    )
    ctrl._plans[desc] = plan
    frame = types.SimpleNamespace(
        local_dummy=False,
        dp_local_pure=True,
        execution_mode="full_graph",
        actual_rows=2,
        rows=4,
        tokens_per_req=1,
        step_metadata_cache={},
    )
    good_q = torch.tensor([0, 1, 2], dtype=torch.int32)
    good_s = torch.tensor([0, 2], dtype=torch.int64)
    # Healthy 1D and singleton-column 2D (N, 1) slots both pass!
    for s_c in (good_s, good_s.unsqueeze(1)):
        frame.step_metadata_cache.clear()
        m = _make_meta(s_c, good_s, good_q)
        runner.model_state.attn_metadata = {"l0": m, "l2": m}
        ok, need_sync, cache, err = ctrl.prepare_dp_unified_preflight(desc, frame)
        assert ok is True and need_sync is False and cache is not None and err is None

    # All 4 DP-03 counterexamples rejected cleanly (preflight_ok=False, err=None -> clean unanimous fallback!)
    for bad_slots, bad_q in (
        (torch.tensor([0, 0], dtype=torch.int64), good_q),  # duplicate slot
        (torch.tensor([-1, 1], dtype=torch.int64), good_q),  # negative slot
        (torch.tensor([0, 4], dtype=torch.int64), good_q),  # out-of-range slot (cap=4)
        (good_s, torch.tensor([0, 0, 2], dtype=torch.int32)),  # malformed query boundaries
    ):
        frame.step_metadata_cache.clear()
        m = _make_meta(bad_slots, bad_slots, bad_q)
        runner.model_state.attn_metadata = {"l0": m, "l2": m}
        ok, _, cache, err = ctrl.prepare_dp_unified_preflight(desc, frame)
        assert ok is False and cache is None and err is None

    # Divergent non-representative layer slot mapping in same KV group rejected!
    frame.step_metadata_cache.clear()
    runner.model_state.attn_metadata = {
        "l0": _make_meta(torch.tensor([0, 1], dtype=torch.int64), torch.tensor([0, 1], dtype=torch.int64), good_q),
        "l2": _make_meta(torch.tensor([1, 0], dtype=torch.int64), torch.tensor([1, 0], dtype=torch.int64), good_q),
    }
    ok, _, cache, err = ctrl.prepare_dp_unified_preflight(desc, frame)
    assert ok is False and cache is None and err is None

    # Replaced non-representative layer kv_cache pointer rejected!
    frame.step_metadata_cache.clear()
    m_ok = _make_meta(good_s, good_s, good_q)
    runner.model_state.attn_metadata = {"l0": m_ok, "l2": m_ok}
    layer2.self_attn.kv_cache = (torch.zeros_like(conv_b), torch.zeros_like(rec_b))
    ok, _, cache, err = ctrl.prepare_dp_unified_preflight(desc, frame)
    assert ok is False and cache is None and err is None


def test_compact_status_full_checks_and_async_missing_write():
    pool = _SESSION.SharedStepBufferPool("cpu")
    bucket = pool.get_or_create_bucket(2, 0)
    _, _, slab = bucket.alloc_status_buffers(total_layers_hint=2)
    bucket.alloc_status_buffers(total_layers_hint=2)
    desc = object()
    plan = _GRAPH.FullGraphPlan(
        desc=desc,
        padded_rows=2,
        tokens_per_req=1,
        padded_tokens=2,
        stream_ptr=0,
        bucket_key=(2, 0),
        bucket=bucket,
        layer_bindings={},
        conv_slots_i64=torch.zeros(2, dtype=torch.int64),
        rec_init_slots_i64=torch.zeros(2, dtype=torch.int64),
        conv_offsets_i64=None,
        spec_rec_slots_i64=None,
        status_slab_view=slab,
        direct_live_ssm=True,
    )
    ctrl = _GRAPH.MegaKernelGraphController(
        runner=None,
        gate=None,
        coordinator=None,
        pool=pool,
        layer_entries=[(types.SimpleNamespace(layer_idx=i), None) for i in range(2)],
        abi=None,
        world=4,
        dp_size=2,
        control_device="cpu",
        control_group="ctrl",
        manager_cls=object,
        fast_full_graph_replay=True,
        dp_async_status_check=True,
        dp_compact_status=True,
        status_check_interval=3,
    )
    ctrl._plans[desc] = plan
    assert not ctrl._effective_fast_replay
    with patch.object(_GRAPH.dist, "all_reduce"), patch.object(ctrl, "_dummy_live_caches_match", return_value=True):
        for step in (1, 2, 3, 4):
            ok, sync, _, err = ctrl.prepare_dp_unified_preflight(desc, types.SimpleNamespace(local_dummy=True))
            assert ok and err is None and sync == (step in (1, 3))
            ctrl._stage_replay_buffers(plan, [], force_status_reset=True, async_status=not sync)
            assert torch.all(slab[::128] == -(2**31))
            assert slab.count_nonzero() == (slab.numel() if sync else slab.numel() // 128)
            # Simulate a missing write in the last block of layer 2 on step 4.
            if step == 4:
                slab[:-128].zero_()
            else:
                slab.zero_()
            ctrl._commit_replay(plan, [], force_sync_status=sync)
        assert isinstance(ctrl.drain_async_status_checks(), _COLLECTIVES.MegaKernelCollectiveError)


def test_dp05_dp06_dp07_async_status_ring_sticky_stream_and_teardown():
    """Verify DP-05/06/07: sync vs async status ring (default with fast_replay), sticky errors, stream wait."""
    dev = torch.device("cpu")
    status_slab = torch.zeros(16, dtype=torch.int32)
    marked_failed = [0]
    unpinned = [0]
    pool = types.SimpleNamespace(
        device=dev,
        get_agree_scratch=lambda: torch.zeros(1, dtype=torch.int32),
        _mark_sessions_failed=lambda: marked_failed.__setitem__(0, marked_failed[0] + 1),
        unpin_all_geometries=lambda: unpinned.__setitem__(0, unpinned[0] + 1),
    )
    layer0 = types.SimpleNamespace(layer_idx=0, layer_kind="kda", self_attn=types.SimpleNamespace(prefix="l0"))
    desc = types.SimpleNamespace(cg_mode=types.SimpleNamespace(name="FULL"), num_reqs=4, num_tokens=4)
    plan = _GRAPH.FullGraphPlan(
        desc=desc,
        padded_rows=4,
        tokens_per_req=1,
        padded_tokens=4,
        stream_ptr=0,
        bucket_key=(4, 1),
        bucket=types.SimpleNamespace(set_active_rows=lambda n: None),
        layer_bindings={},
        conv_slots_i64=torch.zeros(4, dtype=torch.int64),
        rec_init_slots_i64=torch.zeros(4, dtype=torch.int64),
        conv_offsets_i64=None,
        spec_rec_slots_i64=None,
        status_slab_view=status_slab,
        direct_live_ssm=True,
        verified_once=True,
        replay_count=1,
    )

    class _Mgr:
        def capture(self, *a, **k):
            return None

        def run_fullgraph(self, *a, **k):
            return None

    # 1. dp_async_status_check=True (default with fast_replay): 0 post-replay Gloo; nonzero status is sticky.
    ctrl = _GRAPH.MegaKernelGraphController(
        runner=types.SimpleNamespace(model_state=types.SimpleNamespace(attn_metadata={})),
        gate=types.SimpleNamespace(),
        coordinator=None,
        pool=pool,
        layer_entries=[(layer0, types.SimpleNamespace())],
        abi=types.SimpleNamespace(max_rows_per_source=16, max_total_rows=64),
        world=4,
        control_device=dev,
        control_group="ctrl",
        dp_size=2,
        manager_cls=_Mgr,
        direct_live_ssm=True,
        fast_full_graph_replay=True,
        dp_async_status_check=True,
        status_check_interval=0,
    )
    ctrl.install()
    ar_calls = []

    def _track_ar(tensor, op=None, group=None):
        ar_calls.append(int(tensor.item()))

    # Replay 2 healthy -> 0 post-replay Gloo
    with patch.object(_GRAPH.dist, "all_reduce", side_effect=_track_ar):
        ctrl._commit_replay(plan, [], force_sync_status=False)
    assert ar_calls == []
    assert ctrl._poll_async_status_ring(reserve_next=False) is None

    # Replay 3 bad status -> still 0 post-replay Gloo, caught as sticky error on next dummy/fallback poll!
    status_slab[3] = 9
    with patch.object(_GRAPH.dist, "all_reduce", side_effect=_track_ar):
        ctrl._commit_replay(plan, [], force_sync_status=False)
    assert ar_calls == []
    dummy_frame = types.SimpleNamespace(local_dummy=True, dp_local_pure=False, execution_mode="unsupported")
    _, _, _, sticky = ctrl.prepare_dp_unified_preflight(desc, dummy_frame)
    assert isinstance(sticky, _COLLECTIVES.MegaKernelCollectiveError)
    assert marked_failed[0] >= 1

    # Even if replay 4 is clean on an interval sync check, sticky error folds into local_bad=1 BEFORE dist.all_reduce!
    status_slab.zero_()
    with (
        patch.object(_GRAPH.dist, "all_reduce", side_effect=_track_ar),
        pytest.raises(_COLLECTIVES.MegaKernelCollectiveError, match="status check failed"),
    ):
        ctrl._commit_replay(plan, [], force_sync_status=True)
    assert ar_calls == [1]

    # Stream-switch wait_stream + event query failure sticky + teardown drain before unpin & uninstall in finally
    waited_streams = []

    class _FakeStream:
        def __init__(self, name: str):
            self.name = name

        def wait_stream(self, other):
            waited_streams.append((self.name, other.name))

    class _FailingEvent:
        def __init__(self):
            self.synced = False

        def query(self):
            raise RuntimeError("event query boom")

        def synchronize(self):
            self.synced = True

    s1, s2 = _FakeStream("s1"), _FakeStream("s2")
    ctrl._sticky_async_status_error = None
    ctrl._last_status_stream = s1
    ctrl._async_status_pending[0] = True
    ctrl._async_status_events[0] = _FailingEvent()
    with patch.object(_GRAPH, "_current_stream", return_value=s2):
        ctrl._sync_status_stream_before_reset()
    assert waited_streams == [("s2", "s1")]
    err_q = ctrl._poll_async_status_ring(reserve_next=False)
    assert isinstance(err_q, _COLLECTIVES.MegaKernelCollectiveError)

    # CR-05: Teardown drains pending event BEFORE unpinning, uninstalls hooks in finally, AND surfaces sticky error!
    sync_order = []

    class _OrderEvent:
        def query(self):
            return False

        def synchronize(self):
            sync_order.append("event_sync")

    ctrl._async_status_pending[1] = True
    ctrl._async_status_events[1] = _OrderEvent()
    pool.unpin_all_geometries = lambda: sync_order.append("unpin")
    with pytest.raises(_COLLECTIVES.MegaKernelCollectiveError):
        ctrl.close()
    assert sync_order == ["event_sync", "unpin"]
    assert ctrl._installed is False and ctrl._closed is True


def test_dp08_mixed_full_fallback_single_dummy_embedding_and_padding():
    """Verify DP-08: dummy FULL fallback skips duplicate dummy_inputs_embeds and preserves padding."""
    dev = torch.device("cpu")
    dummy_embeds_calls = [0]
    engram_dummy_calls = [0]
    seen_forward_ctx_padding = []
    seen_model_inputs = []

    class _ModelState:
        attn_metadata = {}
        supports_mm_inputs = False
        inputs_embeds = torch.ones(8, 16, dtype=torch.bfloat16)

        def dummy_inputs_embeds(self, nt, input_ids=None):
            dummy_embeds_calls[0] += 1
            return self.inputs_embeds[:nt]

        def prepare_dummy_inputs(self, nr, nt):
            emb = self.dummy_inputs_embeds(nt)
            return {"inputs_embeds": emb, **self.prepare_engram_dummy_inputs(nr, nt)}

        def prepare_engram_dummy_inputs(self, nr, nt):
            engram_dummy_calls[0] += 1
            return {"engram_dummy": True}

    dummy_pad_mask = torch.tensor([True, True, True, True], dtype=torch.bool)
    gate = types.SimpleNamespace(
        current_step_reason=lambda: "dp_rank_dummy_run",
        force_step_fallback=lambda r: None,
        current_step_batch=lambda: None,
        is_local_dummy=lambda: True,
        current_dummy_batch=lambda: types.SimpleNamespace(is_padding=dummy_pad_mask),
        was_dummy_embeds_prepared=lambda: True,
    )
    runner = types.SimpleNamespace(
        dp_size=2,
        uses_inputs_embeds=True,
        is_first_pp_rank=True,
        vllm_config=types.SimpleNamespace(),
        model_state=_ModelState(),
        input_buffers=types.SimpleNamespace(
            input_ids=torch.zeros(8, dtype=torch.int64),
            positions=torch.zeros(8, dtype=torch.int64),
        ),
        model=lambda **kw: (seen_model_inputs.append(kw), torch.zeros(4, 16))[1],
    )
    ctrl = _GRAPH.MegaKernelGraphController(
        runner=runner,
        gate=gate,
        coordinator=None,
        pool=types.SimpleNamespace(device=dev),
        layer_entries=[],
        abi=types.SimpleNamespace(max_rows_per_source=16, max_total_rows=32),
        world=2,
        control_device=dev,
        control_group="ctrl",
        dp_size=2,
        manager_cls=type("_Mgr", (), {"capture": lambda *a: None, "run_fullgraph": lambda *a: None}),
    )
    fake_cfg_mod = types.ModuleType("vllm.config")
    fake_cfg_mod.set_current_vllm_config = lambda cfg: contextlib.nullcontext()  # type: ignore[attr-defined]
    fake_comp_mod = types.ModuleType("vllm.config.compilation")
    fake_comp_mod.CUDAGraphMode = types.SimpleNamespace(NONE="NONE")  # type: ignore[attr-defined]
    fake_fc_mod = types.ModuleType("vllm.forward_context")
    fake_fc_mod.BatchDescriptor = lambda **kw: types.SimpleNamespace(**kw)  # type: ignore[attr-defined]

    def _set_fc(*a, **kw):
        seen_forward_ctx_padding.append(kw.get("is_padding"))
        return contextlib.nullcontext()

    fake_fc_mod.set_forward_context = _set_fc  # type: ignore[attr-defined]
    fake_iface_mod = types.ModuleType("vllm.model_executor.models.interfaces")
    fake_iface_mod.requires_raw_input_tokens = lambda m: False  # type: ignore[attr-defined]
    stubs = {
        "vllm": types.ModuleType("vllm"),
        "vllm.config": fake_cfg_mod,
        "vllm.config.compilation": fake_comp_mod,
        "vllm.forward_context": fake_fc_mod,
        "vllm.model_executor": types.ModuleType("vllm.model_executor"),
        "vllm.model_executor.models": types.ModuleType("vllm.model_executor.models"),
        "vllm.model_executor.models.interfaces": fake_iface_mod,
    }
    desc = types.SimpleNamespace(num_tokens=4, num_reqs=4, num_active_loras=0)
    with patch.dict(sys.modules, stubs):
        out = ctrl._run_eager_fallback(types.SimpleNamespace(use_aux_hidden_state_outputs=False), desc)
    assert out.shape == (4, 16)
    assert dummy_embeds_calls == [0], "prepare_dummy_inputs must NOT be re-invoked when dummy embeds already ran"
    assert engram_dummy_calls == [1]
    assert seen_model_inputs[0]["inputs_embeds"].shape == (4, 16)
    assert seen_model_inputs[0]["input_ids"] is None
    assert seen_model_inputs[0]["engram_dummy"] is True
    assert seen_forward_ctx_padding[0] is dummy_pad_mask


def test_dp09_dp10_lazy_digest_trace_keys_and_legacy_callback_compat():
    """Verify DP-09 (lazy canonical 64-hex StepIdentity & trace keys) and DP-10 (registration separation)."""

    class _Runner:
        vllm_config = types.SimpleNamespace(
            model_config=types.SimpleNamespace(enforce_eager=False),
            compilation_config=types.SimpleNamespace(cudagraph_mode=types.SimpleNamespace(name="FULL_DECODE_ONLY")),
        )

        def __init__(self):
            self.model_state = types.SimpleNamespace(prepare_inputs=lambda ib, rs: {})

        def prepare_inputs(self, scheduler_output, batch_req_state, batch_desc, num_active_loras=0):
            return self._batch

        def execute_model(self, scheduler_output, dummy_run=False, is_profile=False):
            b = self.prepare_inputs(scheduler_output, self._req_state, self._desc)
            self.model_state.prepare_inputs(b, self._req_state)
            # Before digest accessed, hot-path logical_step_id stayed empty (no per-step JSON/SHA256!)
            raw_before = gate._active_frame().logical_step_id
            # Accessing current_step_digest / step_id lazily materializes valid 64-hex SHA256!
            d = gate.current_step_digest()
            sid = gate.step_id(self, scheduler_output, b)
            return raw_before, d, sid

    gate = _SCHED.V2SchedulerEvidence(_Runner, capture_guard=lambda: True)
    gate.install()
    try:
        gate.set_dp_unified_agreement(
            lambda **kw: _COLLECTIVES.DpUnifiedStepDecision(True, kw["rows"], False, True, False),
            tp_size=1,
        )
        # DP-10: mixing unified and legacy callbacks rejected!
        with pytest.raises(RuntimeError, match="single group-wide step agreement"):
            gate.set_step_agreement(lambda *a: True)

        r = _Runner()
        gate.attach_dp_step_hooks(r)
        req_ids = ["r0", "r1"]
        sched_out = types.SimpleNamespace(
            total_num_scheduled_tokens=2,
            num_scheduled_tokens={"r0": 1, "r1": 1},
            scheduled_spec_decode_tokens={},
        )
        r._req_state = types.SimpleNamespace(
            req_ids=req_ids,
            num_scheduled_tokens=np.ones(2, dtype=np.int32),
            is_prefilling_np=np.zeros(2, dtype=np.bool_),
            prefill_runs_as_decode_np=np.zeros(2, dtype=np.bool_),
            prefill_len_np=np.full(2, 4, dtype=np.int32),
            num_computed_prefill_tokens_np=np.full(2, 4, dtype=np.int32),
        )
        r._desc = types.SimpleNamespace(
            cg_mode=types.SimpleNamespace(name="FULL"),
            num_ubatches=1,
            num_active_loras=0,
            num_reqs=4,
            uniform_token_count=1,
        )
        r._batch = types.SimpleNamespace(
            is_dummy=False,
            req_ids=req_ids,
            num_reqs=2,
            num_tokens=2,
            num_draft_tokens=0,
            num_tokens_after_padding=4,
            num_reqs_after_padding=4,
            num_computed_tokens_np=np.full(2, 12, dtype=np.int32),
        )
        raw_before, d, sid = r.execute_model(sched_out, dummy_run=False, is_profile=False)
        assert raw_before == ""
        assert d == sid and len(d) == 64
        # Passes real StepIdentity.validate()!
        _ABI.StepIdentity(0, 1, "a" * 64, d).validate()
    finally:
        gate.uninstall()


def test_cr01_to_cr13_hardening_regressions():
    """Verify CR-02/03/04/05/06/07/08/09/10/11/12/13 hardening regressions directly."""
    dev = torch.device("cpu")

    # CR-02: Unilateral RuntimeError inside torch.any during sync _commit_replay still participates in EP all_reduce!
    status_slab = torch.zeros(16, dtype=torch.int32)
    ar_vals = []
    pool_c2 = types.SimpleNamespace(
        device=dev,
        get_agree_scratch=lambda: torch.zeros(1, dtype=torch.int32),
        _mark_sessions_failed=lambda: None,
    )
    l0_c2 = types.SimpleNamespace(layer_idx=0, layer_kind="kda", self_attn=types.SimpleNamespace(prefix="l0"))
    plan_c2 = _GRAPH.FullGraphPlan(
        desc="d_c2",
        padded_rows=4,
        tokens_per_req=1,
        padded_tokens=4,
        stream_ptr=0,
        bucket_key=(4, 1),
        bucket=types.SimpleNamespace(set_active_rows=lambda n: None),
        layer_bindings={},
        conv_slots_i64=torch.zeros(4, dtype=torch.int64),
        rec_init_slots_i64=torch.zeros(4, dtype=torch.int64),
        conv_offsets_i64=None,
        spec_rec_slots_i64=None,
        status_slab_view=status_slab,
        direct_live_ssm=True,
        verified_once=True,
        replay_count=1,
    )
    ctrl_c2 = _GRAPH.MegaKernelGraphController(
        runner=types.SimpleNamespace(model_state=types.SimpleNamespace(attn_metadata={})),
        gate=types.SimpleNamespace(),
        coordinator=None,
        pool=pool_c2,
        layer_entries=[(l0_c2, types.SimpleNamespace())],
        abi=types.SimpleNamespace(max_rows_per_source=16, max_total_rows=64),
        world=4,
        control_device=dev,
        control_group="ctrl",
        dp_size=2,
        manager_cls=type("_Mgr2", (), {"capture": lambda *a: None, "run_fullgraph": lambda *a: None}),
        direct_live_ssm=True,
    )
    with (
        patch.object(_GRAPH.torch, "any", side_effect=RuntimeError("npu status boom")),
        patch.object(_GRAPH.dist, "all_reduce", side_effect=lambda t, op=None, group=None: ar_vals.append(int(t[0]))),
        pytest.raises(_COLLECTIVES.MegaKernelCollectiveError) as exc_info,
    ):
        ctrl_c2._commit_replay(plan_c2, [], force_sync_status=True)
    assert ar_vals == [1]
    assert isinstance(exc_info.value.__cause__, RuntimeError)

    # CR-03 + CR-04: Device async status requires usable events, preserves slot ownership on record/query fail,
    # falls back to stream.synchronize() on drain, and catches wait_stream failure BEFORE unified vote!
    stream_syncs = [0]

    class _FakeDevStream:
        def __init__(self, fail_wait: bool = False):
            self.fail_wait = fail_wait

        def synchronize(self):
            stream_syncs[0] += 1

        def wait_stream(self, other):
            if self.fail_wait:
                raise RuntimeError("wait_stream boom")

    fake_npu_dev = types.SimpleNamespace(type="npu")
    pool_c3 = types.SimpleNamespace(
        device=fake_npu_dev,
        _mark_sessions_failed=lambda: None,
        unpin_all_geometries=lambda: None,
    )
    ctrl_c3 = _GRAPH.MegaKernelGraphController(
        runner=types.SimpleNamespace(model_state=types.SimpleNamespace(attn_metadata={})),
        gate=types.SimpleNamespace(),
        coordinator=None,
        pool=pool_c3,
        layer_entries=[],
        abi=types.SimpleNamespace(max_rows_per_source=16, max_total_rows=64),
        world=4,
        control_device=dev,
        control_group="ctrl",
        dp_size=2,
        manager_cls=type("_Mgr3", (), {"capture": lambda *a: None, "run_fullgraph": lambda *a: None}),
        direct_live_ssm=True,
        fast_full_graph_replay=True,
        dp_async_status_check=True,
    )
    # Missing Event methods -> rejected before copy_, sticky error set, 0 pending copies!
    with (
        patch.object(_GRAPH, "_current_stream", return_value=_FakeDevStream()),
        patch.object(torch, "npu", types.SimpleNamespace(Event=lambda enable_timing=False: object()), create=True),
    ):
        ctrl_c3._enqueue_async_status_check(plan_c2)
    assert isinstance(ctrl_c3._sticky_async_status_error, _COLLECTIVES.MegaKernelCollectiveError)
    assert ctrl_c3._async_status_pending == [False] * ctrl_c3._async_status_ring_size

    # record() fail retains slot+stream; non-blocking poll keeps pending; drain syncs producer stream!
    ctrl_c3._sticky_async_status_error = None

    class _RecordFailEvent:
        def record(self, s):
            raise RuntimeError("record boom")

        def query(self):
            return False

        def synchronize(self):
            return None

    s_prod = _FakeDevStream()
    with (
        patch.object(_GRAPH, "_current_stream", return_value=s_prod),
        patch.object(
            torch, "npu", types.SimpleNamespace(Event=lambda enable_timing=False: _RecordFailEvent()), create=True
        ),
    ):
        ctrl_c3._enqueue_async_status_check(plan_c2)
    assert ctrl_c3._async_status_pending[0] is True
    assert ctrl_c3._async_status_streams[0] is s_prod
    # Opportunistic poll keeps pending on non-CPU device (never assumes completed without event!)
    ctrl_c3._poll_async_status_ring(reserve_next=False)
    assert ctrl_c3._async_status_pending[0] is True and stream_syncs == [0]
    # Drain synchronizes producer stream before releasing!
    drain_err = ctrl_c3.drain_async_status_checks()
    assert isinstance(drain_err, _COLLECTIVES.MegaKernelCollectiveError)
    assert ctrl_c3._async_status_pending[0] is False and stream_syncs == [1]

    # CR-04: wait_stream failure during prepare_dp_unified_preflight returns sticky_err BEFORE vote!
    ctrl_c3._sticky_async_status_error = None
    ctrl_c3._plans["d_c2"] = plan_c2
    ctrl_c3._last_status_stream = s_prod
    other_slot = (ctrl_c3._async_status_cursor + 1) % ctrl_c3._async_status_ring_size
    ctrl_c3._async_status_pending[other_slot] = True
    ctrl_c3._async_status_events[other_slot] = types.SimpleNamespace(query=lambda: False, synchronize=lambda: None)
    s_bad_wait = _FakeDevStream(fail_wait=True)
    frame_c4 = types.SimpleNamespace(
        local_dummy=False,
        dp_local_pure=True,
        execution_mode="full_graph",
        actual_rows=2,
        rows=4,
        tokens_per_req=1,
        step_metadata_cache={},
    )
    with patch.object(_GRAPH, "_current_stream", return_value=s_bad_wait):
        ok_c4, _, cache_c4, err_c4 = ctrl_c3.prepare_dp_unified_preflight("d_c2", frame_c4)
    assert ok_c4 is False and cache_c4 is None and isinstance(err_c4, _COLLECTIVES.MegaKernelCollectiveError)

    # CR-09 + CR-10: Same-base different-stride query views AND same-pointer changed-stride kv_cache rejected!
    raw_conv = torch.zeros(8, 3, 2 * 384, dtype=torch.bfloat16)
    raw_rec = torch.zeros(8, 2, 128, 128, dtype=torch.float32)
    conv_v0, rec_v0 = raw_conv[:4], raw_rec[:4]
    conv_v2, rec_v2 = raw_conv[:4], raw_rec[:4]
    l0_c9 = types.SimpleNamespace(
        layer_idx=0,
        num_hidden_layers=60,
        layer_kind="kda",
        _mlp_is_moe=True,
        mhc=True,
        is_mtp_layer=False,
        is_sequence_parallel=False,
        mlp=types.SimpleNamespace(enable_eplb=False),
        self_attn=types.SimpleNamespace(
            prefix="l0", pcp_size=1, kv_cache=(conv_v0, rec_v0), num_heads=4, local_num_heads=2, head_dim=128
        ),
    )
    l2_c9 = types.SimpleNamespace(
        layer_idx=2,
        num_hidden_layers=60,
        layer_kind="kda",
        _mlp_is_moe=True,
        mhc=True,
        is_mtp_layer=False,
        is_sequence_parallel=False,
        mlp=types.SimpleNamespace(enable_eplb=False),
        self_attn=types.SimpleNamespace(
            prefix="l2", pcp_size=1, kv_cache=(conv_v2, rec_v2), num_heads=4, local_num_heads=2, head_dim=128
        ),
    )
    layout0 = (
        tuple(conv_v0.shape),
        tuple(conv_v0.stride()),
        conv_v0.dtype,
        conv_v0.device,
        tuple(rec_v0.shape),
        tuple(rec_v0.stride()),
        rec_v0.dtype,
        rec_v0.device,
        False,
    )
    plan_c9 = _GRAPH.FullGraphPlan(
        desc="d_c9",
        padded_rows=4,
        tokens_per_req=1,
        padded_tokens=4,
        stream_ptr=0,
        bucket_key=(4, 1),
        bucket=types.SimpleNamespace(set_active_rows=lambda n: None),
        layer_bindings={},
        conv_slots_i64=torch.zeros(4, dtype=torch.int64),
        rec_init_slots_i64=torch.zeros(4, dtype=torch.int64),
        conv_offsets_i64=None,
        spec_rec_slots_i64=None,
        layer_slot_groups={0: "g0", 2: "g0"},
        status_slab_view=torch.zeros(16, dtype=torch.int32),
        direct_live_ssm=True,
        verified_once=True,
        replay_count=1,
        rep_live_ptrs={
            0: (int(conv_v0.data_ptr()), int(rec_v0.data_ptr())),
            2: (int(conv_v2.data_ptr()), int(rec_v2.data_ptr())),
        },
        rep_live_layouts={0: layout0, 2: layout0},
    )
    runner_c9 = types.SimpleNamespace(model_state=types.SimpleNamespace(attn_metadata={}))
    ctrl_c9 = _GRAPH.MegaKernelGraphController(
        runner=runner_c9,
        gate=types.SimpleNamespace(),
        coordinator=None,
        pool=types.SimpleNamespace(device=dev, _mark_sessions_failed=lambda: None),
        layer_entries=[
            (l0_c9, types.SimpleNamespace(validate_static_once=lambda lyr: None)),
            (l2_c9, types.SimpleNamespace(validate_static_once=lambda lyr: None)),
        ],
        abi=types.SimpleNamespace(max_rows_per_source=16, max_total_rows=64),
        world=4,
        control_device=dev,
        control_group="ctrl",
        dp_size=2,
        manager_cls=type("_Mgr9", (), {"capture": lambda *a: None, "run_fullgraph": lambda *a: None}),
        direct_live_ssm=True,
    )
    ctrl_c9._plans["d_c9"] = plan_c9
    base_q = torch.tensor([0, 1, 2, 3, 4], dtype=torch.int32)
    good_s = torch.tensor([0, 1], dtype=torch.int64)
    # CR-09: same base ptr, different stride: layer 0 has [0,1,2], layer 2 has [0,2,4]!
    runner_c9.model_state.attn_metadata = {
        "l0": types.SimpleNamespace(
            pcp_context=None,
            num_prefills=0,
            num_spec_decodes=0,
            num_decodes=2,
            num_actual_tokens=2,
            num_decode_tokens=2,
            non_spec_query_start_loc=base_q[:3],
            non_spec_decode_metadata=types.SimpleNamespace(causal_conv1d=types.SimpleNamespace(cache_indices=good_s)),
            non_spec_state_indices_tensor=good_s,
        ),
        "l2": types.SimpleNamespace(
            pcp_context=None,
            num_prefills=0,
            num_spec_decodes=0,
            num_decodes=2,
            num_actual_tokens=2,
            num_decode_tokens=2,
            non_spec_query_start_loc=base_q[::2],
            non_spec_decode_metadata=types.SimpleNamespace(causal_conv1d=types.SimpleNamespace(cache_indices=good_s)),
            non_spec_state_indices_tensor=good_s,
        ),
    }
    frame_c9 = types.SimpleNamespace(
        local_dummy=False,
        dp_local_pure=True,
        execution_mode="full_graph",
        actual_rows=2,
        rows=4,
        tokens_per_req=1,
        step_metadata_cache={},
    )
    ok_c9, _, _, err_c9 = ctrl_c9.prepare_dp_unified_preflight("d_c9", frame_c9)
    assert ok_c9 is False and err_c9 is None

    # CR-10: Same base pointer, changed stride on layer 2 recurrent cache (raw_rec[::2] vs raw_rec[:4]) -> REJECTED!
    runner_c9.model_state.attn_metadata["l2"] = runner_c9.model_state.attn_metadata["l0"]
    l2_c9.self_attn.kv_cache = (conv_v2, raw_rec[::2])
    assert int(raw_rec[::2].data_ptr()) == int(rec_v2.data_ptr())
    frame_c9.step_metadata_cache.clear()
    ok_c10, _, _, err_c10 = ctrl_c9.prepare_dp_unified_preflight("d_c9", frame_c9)
    assert ok_c10 is False and err_c10 is None

    # CR-06 + CR-07 + CR-08 + CR-11: execution-level trace under unified DP, late dispatch rebind,
    # graph-controller detach of earlier gate hook, and post-prepare_inputs vote!
    step_events_mod = _MODS["mega_kernel_step_events"]
    dispatch_mod = types.SimpleNamespace(
        dispatch_cg_and_sync_dp=lambda *a, **k: (
            types.SimpleNamespace(name="NONE"),
            types.SimpleNamespace(num_tokens=2),
        )
    )

    class _CRRunner:
        vllm_config = types.SimpleNamespace(
            model_config=types.SimpleNamespace(enforce_eager=False),
            compilation_config=types.SimpleNamespace(cudagraph_mode=types.SimpleNamespace(name="FULL_DECODE_ONLY")),
        )

        def __init__(self):
            self.fail_ms_prepare = False
            self.execute_model_state = None
            self.model_state = types.SimpleNamespace(
                prepare_inputs=self._ms_prepare_inputs,
                prepare_dummy_inputs=lambda nr, nt: {},
            )
            self.cudagraph_manager = _CRMgr(self)

        def _ms_prepare_inputs(self, ib, rs):
            if self.fail_ms_prepare:
                raise RuntimeError("model_state.prepare_inputs boom")
            return {}

        def prepare_inputs(self, scheduler_output, batch_req_state, batch_desc, num_active_loras=0):
            return self._batch

        def execute_model(self, scheduler_output, dummy_run=False, is_profile=False):
            _, desc_out = dispatch_mod.dispatch_cg_and_sync_dp()
            if getattr(desc_out, "num_tokens", 1) == 0:
                return None
            b = self.prepare_inputs(scheduler_output, self._req_state, self._desc)
            self.model_state.prepare_inputs(b, self._req_state)
            self.execute_model_state = types.SimpleNamespace(input_batch=b, hidden_states=torch.zeros(2, 16))
            return self.execute_model_state

    class _CRMgr:
        def __init__(self, mr):
            self.model_runner = mr
            self.orig_calls = 0

        def capture(self, *a, **k):
            return None

        def run_fullgraph(self, desc):
            self.orig_calls += 1
            return torch.zeros(2, 16)

    cr_gate = _SCHED.V2SchedulerEvidence(_CRRunner, capture_guard=lambda: True)
    cr_gate.install()
    votes_seen = []
    accept_flag = [True]

    def _cr_vote(**kw):
        votes_seen.append(kw)
        if kw.get("local_error") is not None:
            raise _COLLECTIVES.MegaKernelCollectiveError("propagated")
        return _COLLECTIVES.DpUnifiedStepDecision(accept_flag[0], kw["rows"], False, True, False)

    cr_gate.set_dp_unified_agreement(_cr_vote, tp_size=2)
    cr_runner = _CRRunner()
    # Attach gate hooks BEFORE controller.install() (CR-08!)
    cr_gate.attach_dp_step_hooks(cr_runner, dispatch_targets=((dispatch_mod, "dispatch_cg_and_sync_dp"),))
    # CR-07: simulate late patch_model_runner replacing dispatch_cg_and_sync_dp, then re-attach!
    dispatch_mod.dispatch_cg_and_sync_dp = lambda *a, **k: (
        types.SimpleNamespace(name="NONE"),
        types.SimpleNamespace(num_tokens=cr_runner._dispatch_tokens),
    )
    cr_gate.attach_dp_step_hooks(cr_runner, dispatch_targets=((dispatch_mod, "dispatch_cg_and_sync_dp"),))
    cr_runner._dispatch_tokens = 2
    # CR-08: now install controller AFTER attach_dp_step_hooks; controller must detach gate's instance wrapper!
    cr_ctrl = _GRAPH.MegaKernelGraphController(
        runner=cr_runner,
        gate=cr_gate,
        coordinator=None,
        pool=types.SimpleNamespace(device=dev, _mark_sessions_failed=lambda: None, unpin_all_geometries=lambda: None),
        layer_entries=[],
        abi=types.SimpleNamespace(max_rows_per_source=16, max_total_rows=64),
        world=4,
        control_device=dev,
        control_group="ctrl",
        dp_size=2,
        manager_cls=_CRMgr,
    )
    cr_ctrl.install()
    assert "run_fullgraph" not in cr_runner.cudagraph_manager.__dict__

    # CR-06: V2DecodeStepHook under unified DP records accepted sample with 64-hex step_id and drops rejected sample!
    class _FakeEvt:
        def record(self, s):
            return None

        def query(self):
            return True

        def elapsed_time(self, other):
            return 1.25

    trace_hook = step_events_mod.V2DecodeStepHook(
        _CRRunner,
        event_factory=lambda r: _FakeEvt(),
        stream_provider=lambda r: None,
        rank_provider=lambda r: 0,
        step_id_provider=cr_gate.step_id,
        sample_gate=lambda r: cr_gate.is_pure_decode(),
        output_dependencies_joined_by_execute_return=True,
        provisional_sample_gate=lambda r: cr_gate.is_provisional_pure_decode(),
        provisional_confirm_register=cr_gate.register_step_cleanup,
    )
    trace_hook.install()
    try:
        req_ids = ["t0", "t1"]
        so = types.SimpleNamespace(
            total_num_scheduled_tokens=2,
            num_scheduled_tokens={"t0": 1, "t1": 1},
            scheduled_spec_decode_tokens={},
        )
        cr_runner._req_state = types.SimpleNamespace(
            req_ids=req_ids,
            num_scheduled_tokens=np.ones(2, dtype=np.int32),
            is_prefilling_np=np.zeros(2, dtype=np.bool_),
            prefill_runs_as_decode_np=np.zeros(2, dtype=np.bool_),
            prefill_len_np=np.full(2, 4, dtype=np.int32),
            num_computed_prefill_tokens_np=np.full(2, 4, dtype=np.int32),
        )
        cr_runner._desc = types.SimpleNamespace(
            cg_mode=types.SimpleNamespace(name="NONE"), num_ubatches=1, num_active_loras=0, num_reqs=2
        )
        cr_runner._batch = types.SimpleNamespace(
            is_dummy=False,
            req_ids=req_ids,
            num_reqs=2,
            num_tokens=2,
            num_draft_tokens=0,
            num_tokens_after_padding=2,
            num_reqs_after_padding=2,
            num_computed_tokens_np=np.full(2, 8, dtype=np.int32),
            is_prefilling_np=np.zeros(2, dtype=np.bool_),
            prefill_runs_as_decode_np=np.zeros(2, dtype=np.bool_),
        )
        # Accepted step -> 1 traced sample with canonical 64-hex step_id!
        accept_flag[0] = True
        cr_runner.execute_model(so, dummy_run=False, is_profile=False)
        snap = trace_hook.snapshot(cr_runner)
        assert len(snap["samples"]) == 1 and len(snap["samples"][0]["step_id"]) == 64

        # Rejected step -> 0 new samples, counted in group_step_rejected!
        accept_flag[0] = False
        cr_runner.execute_model(so, dummy_run=False, is_profile=False)
        snap2 = trace_hook.snapshot(cr_runner)
        assert len(snap2["samples"]) == 1
        assert snap2["skipped"]["group_step_rejected"] == 1

        # CR-07: zero-token exit after late rebind emits 0 votes!
        votes_seen.clear()
        cr_runner._dispatch_tokens = 0
        cr_runner.execute_model(so, dummy_run=False, is_profile=False)
        assert votes_seen == []
        cr_runner._dispatch_tokens = 2

        # CR-11: failure inside model_state.prepare_inputs emits 1 error vote via finally!
        votes_seen.clear()
        cr_runner.fail_ms_prepare = True
        with pytest.raises(_COLLECTIVES.MegaKernelCollectiveError):
            cr_runner.execute_model(so, dummy_run=False, is_profile=False)
        assert len(votes_seen) == 1 and isinstance(votes_seen[0]["local_error"], RuntimeError)
    finally:
        trace_hook.uninstall()
        cr_ctrl.close()
        cr_gate.uninstall()

    # CR-12: Dummy FULL fallback with dummy_inputs_embeds preserves multidimensional RoPE positions with 1 embed call!
    embed_calls_12 = [0]
    seen_inputs_12 = []

    class _MS12:
        attn_metadata = {}
        supports_mm_inputs = False
        inputs_embeds = torch.ones(4, 16, dtype=torch.bfloat16)

        def dummy_inputs_embeds(self, nt, input_ids=None):
            embed_calls_12[0] += 1
            return self.inputs_embeds[:nt]

        def prepare_dummy_inputs(self, nr, nt):
            emb = self.dummy_inputs_embeds(nt)
            return {"inputs_embeds": emb, "positions": torch.zeros(3, nt, dtype=torch.int64)}

    gate_12 = types.SimpleNamespace(
        current_step_reason=lambda: "dp_rank_dummy_run",
        force_step_fallback=lambda r: None,
        current_step_batch=lambda: None,
        is_local_dummy=lambda: True,
        current_dummy_batch=lambda: types.SimpleNamespace(is_padding=torch.ones(4, dtype=torch.bool)),
        was_dummy_embeds_prepared=lambda: True,
    )
    runner_12 = types.SimpleNamespace(
        dp_size=2,
        uses_inputs_embeds=True,
        is_first_pp_rank=True,
        vllm_config=types.SimpleNamespace(),
        model_state=_MS12(),
        input_buffers=types.SimpleNamespace(
            input_ids=torch.zeros(4, dtype=torch.int64),
            positions=torch.zeros(4, dtype=torch.int64),
        ),
        model=lambda **kw: (seen_inputs_12.append(kw), torch.zeros(4, 16))[1],
    )
    ctrl_12 = _GRAPH.MegaKernelGraphController(
        runner=runner_12,
        gate=gate_12,
        coordinator=None,
        pool=types.SimpleNamespace(device=dev),
        layer_entries=[],
        abi=types.SimpleNamespace(max_rows_per_source=16, max_total_rows=32),
        world=2,
        control_device=dev,
        control_group="ctrl",
        dp_size=2,
        manager_cls=type("_Mgr12", (), {"capture": lambda *a: None, "run_fullgraph": lambda *a: None}),
    )
    ctrl_12._run_eager_fallback(
        types.SimpleNamespace(use_aux_hidden_state_outputs=False),
        types.SimpleNamespace(num_tokens=4, num_reqs=4, num_active_loras=0),
    )
    assert embed_calls_12 == [0], "dummy_inputs_embeds must NOT execute a second time"
    assert seen_inputs_12[0]["positions"].shape == (3, 4), "multidimensional RoPE positions override must survive"

    # CR-13: Standalone ImportError fallback fingerprint rejects uint64(2**63) identically to canonical helper!
    sched_path = Path(__file__).resolve().parents[3] / "vllm_ascend/models/glm5next/mega_kernel_scheduler.py"
    spec_fb = importlib.util.spec_from_file_location("standalone_sched_cr13", sched_path)
    assert spec_fb is not None and spec_fb.loader is not None
    mod_fb = importlib.util.module_from_spec(spec_fb)
    with patch.dict(
        sys.modules, {"standalone_sched_cr13": mod_fb, "vllm_ascend.models.glm5next.mega_kernel_collectives": None}
    ):
        spec_fb.loader.exec_module(mod_fb)
    with pytest.raises(ValueError, match="unsigned integer exceeding signed int64"):
        mod_fb._compute_tp_batch_fingerprint_words(
            1, ["r0"], np.array([2**63], dtype=np.uint64), np.array([1], dtype=np.int32)
        )


def test_closure_round2_regressions():
    """Verify CR-01/02/03/04/05/07/11/12 closure round-2 fixes directly."""
    dev = torch.device("cpu")

    # 1. CR-04: unified FULL replay calls wait_stream EXACTLY ONCE (before vote, never a 2nd time in staging!)
    wait_calls = [0]

    class _OnceWaitStream:
        def wait_stream(self, other):
            wait_calls[0] += 1
            if wait_calls[0] >= 2:
                raise RuntimeError("second wait_stream post-vote boom")

    class _MgrC4:
        def __init__(self, r):
            self.model_runner = r
            self.runs = 0

        def capture(self, *a, **k):
            return None

        def run_fullgraph(self, desc):
            self.runs += 1
            return torch.zeros(4, 16)

    raw_c = torch.zeros(8, 3, 2 * 384, dtype=torch.bfloat16)
    raw_r = torch.zeros(8, 2, 128, 128, dtype=torch.float32)
    l0 = types.SimpleNamespace(
        layer_idx=0,
        num_hidden_layers=60,
        layer_kind="kda",
        _mlp_is_moe=True,
        mhc=True,
        is_mtp_layer=False,
        is_sequence_parallel=False,
        mlp=types.SimpleNamespace(enable_eplb=False),
        self_attn=types.SimpleNamespace(
            prefix="l0", pcp_size=1, kv_cache=(raw_c, raw_r), num_heads=4, local_num_heads=2, head_dim=128
        ),
    )
    slab_c4 = torch.zeros(16, dtype=torch.int32)
    s_idx = torch.tensor([0, 1], dtype=torch.int64)
    q_loc = torch.tensor([0, 1, 2], dtype=torch.int32)
    valid_meta_c4 = {
        "l0": types.SimpleNamespace(
            pcp_context=None,
            num_prefills=0,
            num_spec_decodes=0,
            num_decodes=2,
            num_actual_tokens=2,
            num_decode_tokens=2,
            non_spec_query_start_loc=q_loc,
            non_spec_decode_metadata=types.SimpleNamespace(causal_conv1d=types.SimpleNamespace(cache_indices=s_idx)),
            non_spec_state_indices_tensor=s_idx,
        )
    }
    plan_c4 = _GRAPH.FullGraphPlan(
        desc="d_c4",
        padded_rows=4,
        tokens_per_req=1,
        padded_tokens=4,
        stream_ptr=0,
        bucket_key=(4, 1),
        bucket=types.SimpleNamespace(set_active_rows=lambda n: None),
        layer_bindings={},
        conv_slots_i64=torch.zeros(4, dtype=torch.int64),
        rec_init_slots_i64=torch.zeros(4, dtype=torch.int64),
        conv_offsets_i64=None,
        spec_rec_slots_i64=None,
        layer_slot_groups={0: "g0"},
        slot_groups={
            "g0": _GRAPH.SlotGroupBuffers(
                conv_slots_i64=torch.zeros(4, dtype=torch.int64),
                rec_init_slots_i64=torch.zeros(4, dtype=torch.int64),
                conv_offsets_i64=None,
                spec_rec_slots_i64=None,
                state_indices_i32=torch.full((4, 2), -1, dtype=torch.int32),
            )
        },
        status_slab_view=slab_c4,
        direct_live_ssm=True,
        verified_once=True,
        replay_count=1,
        rep_live_ptrs={0: (int(raw_c.data_ptr()), int(raw_r.data_ptr()))},
    )
    runner_c4 = types.SimpleNamespace(model_state=types.SimpleNamespace(attn_metadata=valid_meta_c4))
    runner_c4.cudagraph_manager = _MgrC4(runner_c4)
    cached_c4 = [None]
    gate_c4 = types.SimpleNamespace(
        is_pure_decode=lambda: True,
        is_dp_unified_mode=lambda: True,
        current_dp_preflight_cache=lambda: cached_c4[0],
        current_dp_sync_status_required=lambda: False,
        resolve_dp_step_if_needed=lambda desc=None: None,
    )
    ctrl_c4 = _GRAPH.MegaKernelGraphController(
        runner=runner_c4,
        gate=gate_c4,
        coordinator=None,
        pool=types.SimpleNamespace(device=dev, _mark_sessions_failed=lambda: None, unpin_all_geometries=lambda: None),
        layer_entries=[(l0, types.SimpleNamespace(validate_static_once=lambda lyr: None))],
        abi=types.SimpleNamespace(max_rows_per_source=16, max_total_rows=64),
        world=4,
        control_device=dev,
        control_group="ctrl",
        dp_size=2,
        manager_cls=_MgrC4,
        direct_live_ssm=True,
        fast_full_graph_replay=True,
        dp_async_status_check=True,
        status_check_interval=0,
    )
    ctrl_c4.install()
    try:
        ctrl_c4._plans["d_c4"] = plan_c4
        ctrl_c4._last_status_stream = object()
        ring_c4 = ctrl_c4._async_status_ring_size
        ctrl_c4._async_status_hosts = [torch.zeros(1, dtype=torch.int32) for _ in range(ring_c4)]
        ctrl_c4._async_status_pending = [False] * ring_c4
        ctrl_c4._async_status_pending[1] = True
        ctrl_c4._async_status_events = [None] * ring_c4
        ctrl_c4._async_status_events[1] = types.SimpleNamespace(query=lambda: False, synchronize=lambda: None)
        frame_c4 = types.SimpleNamespace(
            local_dummy=False,
            dp_local_pure=True,
            execution_mode="full_graph",
            actual_rows=2,
            rows=4,
            tokens_per_req=1,
            step_metadata_cache={},
            dp_has_full_plan=False,
        )
        with patch.object(_GRAPH, "_current_stream", return_value=_OnceWaitStream()):
            ok_4, _, cache_4, err_4 = ctrl_c4.prepare_dp_unified_preflight("d_c4", frame_c4)
            assert ok_4 is True and err_4 is None and wait_calls == [1]
            cached_c4[0] = cache_4
            out_4 = runner_c4.cudagraph_manager.run_fullgraph("d_c4")
            assert out_4.shape == (4, 16) and wait_calls == [1] and runner_c4.cudagraph_manager.runs == 1
    finally:
        ctrl_c4._async_status_pending = [False] * ctrl_c4._async_status_ring_size
        ctrl_c4.close()

    # 2. CR-03 + CR-05: Failed event+stream+device sync (and unavailable sync APIs) must NOT read host,
    # must retain pending ownership, must NOT unpin geometries, while release_graphs still calls orig_release!
    events_log: list[str] = []

    class _TrackedHost:
        def item(self):
            events_log.append("host_read")
            return 0

    class _FailEvent:
        def synchronize(self):
            events_log.append("event_sync_failed")
            raise RuntimeError("event fail")

        def query(self):
            return False

    class _FailStream:
        def synchronize(self):
            events_log.append("stream_sync_failed")
            raise RuntimeError("stream fail")

    class _MgrC5:
        def __init__(self, r):
            self.model_runner = r

        def capture(self, *a, **k):
            return None

        def run_fullgraph(self, desc):
            events_log.append("orig_run")
            return None

        def release_graphs(self):
            events_log.append("orig_release")

    runner_c3 = types.SimpleNamespace(model_state=types.SimpleNamespace(attn_metadata={}))
    runner_c3.cudagraph_manager = _MgrC5(runner_c3)
    pool_c3 = types.SimpleNamespace(
        device=types.SimpleNamespace(type="npu"),
        _mark_sessions_failed=lambda: None,
        unpin_all_geometries=lambda: events_log.append("unpin"),
    )
    ctrl_c3 = _GRAPH.MegaKernelGraphController(
        runner=runner_c3,
        gate=types.SimpleNamespace(),
        coordinator=None,
        pool=pool_c3,
        layer_entries=[],
        abi=types.SimpleNamespace(max_rows_per_source=16, max_total_rows=64),
        world=4,
        control_device=dev,
        control_group="ctrl",
        dp_size=2,
        manager_cls=_MgrC5,
        direct_live_ssm=True,
        fast_full_graph_replay=True,
        dp_async_status_check=True,
    )
    ctrl_c3.install()
    try:
        ctrl_c3._captured_mk_descs.add("d_c3")
        ring_c3 = ctrl_c3._async_status_ring_size
        ctrl_c3._async_status_hosts = [_TrackedHost() for _ in range(ring_c3)]
        ctrl_c3._async_status_pending = [True] + [False] * (ring_c3 - 1)
        ctrl_c3._async_status_events = [_FailEvent()] + [None] * (ring_c3 - 1)
        ctrl_c3._async_status_streams = [_FailStream()] + [None] * (ring_c3 - 1)

        def _fail_dev_sync(d):
            events_log.append("device_sync_failed")
            raise RuntimeError("device fail")

        with (
            patch.object(torch, "npu", types.SimpleNamespace(synchronize=_fail_dev_sync), create=True),
            pytest.raises(_COLLECTIVES.MegaKernelCollectiveError),
        ):
            runner_c3.cudagraph_manager.release_graphs()
        assert "host_read" not in events_log
        assert "unpin" not in events_log
        assert "orig_release" in events_log
        assert ctrl_c3._async_status_pending[0] is True
        assert ctrl_c3._async_status_streams[0] is not None
        assert "d_c3" in ctrl_c3._captured_mk_descs

        # Unavailable fallback APIs (no stream, no torch.npu.synchronize) also keep pending and skip host read!
        events_log.clear()
        ctrl_c3._sticky_async_status_error = None
        ctrl_c3._async_status_events = [None] * ring_c3
        ctrl_c3._async_status_streams = [None] * ring_c3
        with patch.object(torch, "npu", types.SimpleNamespace(), create=True):
            err_unavail = ctrl_c3.drain_async_status_checks()
        assert isinstance(err_unavail, _COLLECTIVES.MegaKernelCollectiveError)
        assert "host_read" not in events_log
        assert ctrl_c3._async_status_pending[0] is True
    finally:
        ctrl_c3.uninstall()

    # 3. CR-01: (a) Dummy FULL rank voting inside dummy_inputs_embeds retains dispatched desc and aborts on lost plan!
    #           (b) DP=1 missing-plan on captured MK desc aborts without calling orig_run!
    class _DescC1:
        def __init__(self):
            self.cg_mode = types.SimpleNamespace(name="FULL")
            self.num_tokens = 4
            self.num_reqs = 4

    cap_desc = _DescC1()
    votes_c1: list[dict[str, Any]] = []
    embeds_called_c1 = [0]

    class _MgrC1:
        def __init__(self, r):
            self.model_runner = r
            self.orig_runs = 0

        def capture(self, *a, **k):
            return None

        def run_fullgraph(self, desc):
            self.orig_runs += 1
            return None

    class _RunnerC1:
        vllm_config = types.SimpleNamespace(
            model_config=types.SimpleNamespace(enforce_eager=False),
            compilation_config=types.SimpleNamespace(cudagraph_mode=types.SimpleNamespace(name="FULL_DECODE_ONLY")),
        )

        def __init__(self):
            self.cudagraph_manager = _MgrC1(self)
            self.model_state = types.SimpleNamespace(
                attn_metadata={},
                dummy_inputs_embeds=self._dummy_embeds,
                prepare_dummy_inputs=lambda nr, nt: {},
            )

        def _dummy_embeds(self, nt, input_ids=None):
            embeds_called_c1[0] += 1
            return torch.zeros(nt, 16)

        def dispatch_cg_and_sync_dp(self):
            return (cap_desc.cg_mode, cap_desc)

        def prepare_inputs(self, scheduler_output, batch_req_state, batch_desc, num_active_loras=0):
            return None

        def execute_model(self, scheduler_output, dummy_run=False, is_profile=False):
            _, d = self.dispatch_cg_and_sync_dp()
            self.model_state.dummy_inputs_embeds(d.num_tokens)
            return self.cudagraph_manager.run_fullgraph(d)

    gate_c1 = _SCHED.V2SchedulerEvidence(_RunnerC1, capture_guard=lambda: True)
    gate_c1.install()
    runner_c1 = _RunnerC1()
    ctrl_c1 = _GRAPH.MegaKernelGraphController(
        runner=runner_c1,
        gate=gate_c1,
        coordinator=None,
        pool=types.SimpleNamespace(device=dev, _mark_sessions_failed=lambda: None, unpin_all_geometries=lambda: None),
        layer_entries=[],
        abi=types.SimpleNamespace(max_rows_per_source=16, max_total_rows=64),
        world=4,
        control_device=dev,
        control_group="ctrl",
        dp_size=2,
        manager_cls=_MgrC1,
    )
    ctrl_c1.install()
    try:

        def _vote_c1(**kw):
            votes_c1.append(kw)
            if kw.get("local_error") is not None:
                raise _COLLECTIVES.MegaKernelCollectiveError("lost captured plan abort") from kw["local_error"]
            return _COLLECTIVES.DpUnifiedStepDecision(False, 0, True, True, True)

        gate_c1.set_dp_unified_agreement(_vote_c1, tp_size=2)
        gate_c1.set_dp_preflight_hook(ctrl_c1.prepare_dp_unified_preflight)
        gate_c1.attach_dp_step_hooks(runner_c1, wrap_run_fullgraph=False)
        # Descriptor is captured with MK, but live plan is missing!
        ctrl_c1._captured_mk_descs.add(cap_desc)
        so_c1 = types.SimpleNamespace(total_num_scheduled_tokens=0, num_scheduled_tokens={})
        with pytest.raises(_COLLECTIVES.MegaKernelCollectiveError):
            runner_c1.execute_model(so_c1, dummy_run=True, is_profile=False)
        assert len(votes_c1) == 1 and isinstance(votes_c1[0]["local_error"], _COLLECTIVES.MegaKernelCollectiveError)
        assert embeds_called_c1 == [0] and runner_c1.cudagraph_manager.orig_runs == 0
    finally:
        ctrl_c1.close()
        gate_c1.uninstall()

    # CR-01 (b): DP=1 lost captured plan aborts without replaying stale orig_run!
    runner_dp1 = types.SimpleNamespace(model_state=types.SimpleNamespace(attn_metadata={}))
    runner_dp1.cudagraph_manager = _MgrC1(runner_dp1)
    ctrl_dp1 = _GRAPH.MegaKernelGraphController(
        runner=runner_dp1,
        gate=types.SimpleNamespace(is_pure_decode=lambda: True),
        coordinator=None,
        pool=types.SimpleNamespace(device=dev, _mark_sessions_failed=lambda: None, unpin_all_geometries=lambda: None),
        layer_entries=[],
        abi=types.SimpleNamespace(max_rows_per_source=16, max_total_rows=32),
        world=2,
        control_device=dev,
        control_group="ctrl",
        dp_size=1,
        manager_cls=_MgrC1,
    )
    ctrl_dp1.install()
    try:
        ctrl_dp1._captured_mk_descs.add(cap_desc)
        with pytest.raises(_COLLECTIVES.MegaKernelCollectiveError, match="lost its live plan"):
            runner_dp1.cudagraph_manager.run_fullgraph(cap_desc)
        assert runner_dp1.cudagraph_manager.orig_runs == 0
    finally:
        ctrl_dp1.close()

    # 4. CR-07: Late dispatch_cg_and_sync_dp replacement auto-refreshes WITHOUT calling attach_dp_step_hooks again!
    late_mod = types.SimpleNamespace(
        dispatch_cg_and_sync_dp=lambda: (types.SimpleNamespace(name="NONE"), types.SimpleNamespace(num_tokens=2))
    )

    class _LateRunner:
        vllm_config = types.SimpleNamespace(
            model_config=types.SimpleNamespace(enforce_eager=False),
            compilation_config=types.SimpleNamespace(cudagraph_mode=types.SimpleNamespace(name="NONE")),
        )

        def __init__(self):
            self.fail_after_dispatch = False
            self.model_state = types.SimpleNamespace(prepare_inputs=lambda ib, rs: {})

        def prepare_inputs(self, scheduler_output, batch_req_state, batch_desc, num_active_loras=0):
            return None

        def execute_model(self, scheduler_output, dummy_run=False, is_profile=False):
            _, d = late_mod.dispatch_cg_and_sync_dp()
            if d.num_tokens == 0:
                return "zero"
            if self.fail_after_dispatch:
                raise RuntimeError("post-dispatch boom")
            self.model_state.prepare_inputs(None, None)
            return "ok"

    gate_c7 = _SCHED.V2SchedulerEvidence(_LateRunner, capture_guard=lambda: True)
    gate_c7.install()
    votes_c7: list[dict[str, Any]] = []
    try:

        def _vote_c7(**kw):
            votes_c7.append(kw)
            if kw.get("local_error") is not None:
                raise _COLLECTIVES.MegaKernelCollectiveError("propagated") from kw["local_error"]
            return _COLLECTIVES.DpUnifiedStepDecision(False, 0, False, True, False)

        gate_c7.set_dp_unified_agreement(_vote_c7, tp_size=2)
        lr = _LateRunner()
        gate_c7.attach_dp_step_hooks(lr, dispatch_targets=((late_mod, "dispatch_cg_and_sync_dp"),))
        # Replace dispatch_cg_and_sync_dp AFTER bootstrap WITHOUT calling attach_dp_step_hooks again!
        next_toks = [0]
        late_mod.dispatch_cg_and_sync_dp = lambda: (
            types.SimpleNamespace(name="NONE"),
            types.SimpleNamespace(num_tokens=next_toks[0]),
        )
        so_c7 = types.SimpleNamespace(total_num_scheduled_tokens=2, num_scheduled_tokens={"r0": 2})
        # Zero-token exit emits 0 votes!
        assert lr.execute_model(so_c7, dummy_run=False, is_profile=False) == "zero"
        assert votes_c7 == []
        # Post-dispatch failure participates in error vote!
        next_toks[0] = 2
        lr.fail_after_dispatch = True
        with pytest.raises(_COLLECTIVES.MegaKernelCollectiveError):
            lr.execute_model(so_c7, dummy_run=False, is_profile=False)
        assert len(votes_c7) == 1 and isinstance(votes_c7[0]["local_error"], RuntimeError)
    finally:
        gate_c7.uninstall()

    # 5. CR-02: Non-self-contained FULL plan with MLA status evaluation error still participates in EP all_reduce!
    mla_ar: list[int] = []
    mla_layer = types.SimpleNamespace(layer_idx=3, layer_kind="mla", self_attn=types.SimpleNamespace(prefix="mla3"))
    plan_mla = _GRAPH.FullGraphPlan(
        desc="d_mla",
        padded_rows=4,
        tokens_per_req=1,
        padded_tokens=4,
        stream_ptr=0,
        bucket_key=(4, 1),
        bucket=types.SimpleNamespace(set_active_rows=lambda n: None),
        layer_bindings={},
        conv_slots_i64=torch.zeros(4, dtype=torch.int64),
        rec_init_slots_i64=torch.zeros(4, dtype=torch.int64),
        conv_offsets_i64=None,
        spec_rec_slots_i64=None,
        mla_status_slab_view=torch.zeros(4, dtype=torch.int32),
        direct_live_ssm=False,
        in_graph_ssm_commit=False,
        mla_layers=[(mla_layer, types.SimpleNamespace())],
    )
    ctrl_mla = _GRAPH.MegaKernelGraphController(
        runner=types.SimpleNamespace(model_state=types.SimpleNamespace(attn_metadata={})),
        gate=types.SimpleNamespace(),
        coordinator=None,
        pool=types.SimpleNamespace(
            device=dev,
            get_agree_scratch=lambda: torch.zeros(1, dtype=torch.int32),
            _mark_sessions_failed=lambda: None,
        ),
        layer_entries=[(mla_layer, types.SimpleNamespace())],
        abi=types.SimpleNamespace(max_rows_per_source=16, max_total_rows=64),
        world=2,
        control_device=dev,
        control_group="ctrl",
        dp_size=1,
        manager_cls=_MgrC1,
        direct_live_ssm=False,
    )
    fake_dec = types.SimpleNamespace(is_mla=True, actual_rows=2, rows=4)
    with (
        patch.object(_GRAPH.torch, "any", side_effect=RuntimeError("mla status boom")),
        patch.object(_GRAPH.dist, "all_reduce", side_effect=lambda t, op=None, group=None: mla_ar.append(int(t[0]))),
        pytest.raises(_COLLECTIVES.MegaKernelCollectiveError) as mla_exc,
    ):
        ctrl_mla._commit_replay(plan_mla, [(mla_layer, fake_dec)])
    assert mla_ar == [1] and isinstance(mla_exc.value.__cause__, RuntimeError)

    # 6. CR-12: (a) unprepared dummy embeds executes 1 embed call;
    #           (b) helper-absent model_state preserves RoPE override!
    unprep_embeds = [0]
    unprep_seen: list[dict[str, Any]] = []

    class _MSUnprep:
        attn_metadata = {}
        supports_mm_inputs = False
        inputs_embeds = torch.ones(4, 16, dtype=torch.bfloat16)

        def dummy_inputs_embeds(self, nt, input_ids=None):
            unprep_embeds[0] += 1
            return torch.full((nt, 16), 2.0, dtype=torch.bfloat16)

        def prepare_dummy_inputs(self, nr, nt):
            return {"positions": torch.zeros(3, nt, dtype=torch.int64)}

    gate_u = types.SimpleNamespace(
        current_step_reason=lambda: "dp_rank_dummy_run",
        force_step_fallback=lambda r: None,
        current_step_batch=lambda: None,
        is_local_dummy=lambda: True,
        current_dummy_batch=lambda: None,
        was_dummy_embeds_prepared=lambda: False,
    )
    runner_u = types.SimpleNamespace(
        dp_size=2,
        uses_inputs_embeds=True,
        is_first_pp_rank=True,
        vllm_config=types.SimpleNamespace(),
        model_state=_MSUnprep(),
        input_buffers=types.SimpleNamespace(
            input_ids=torch.zeros(4, dtype=torch.int64),
            positions=torch.zeros(4, dtype=torch.int64),
        ),
        model=lambda **kw: (unprep_seen.append(kw), torch.zeros(4, 16))[1],
    )
    ctrl_u = _GRAPH.MegaKernelGraphController(
        runner=runner_u,
        gate=gate_u,
        coordinator=None,
        pool=types.SimpleNamespace(device=dev),
        layer_entries=[],
        abi=types.SimpleNamespace(max_rows_per_source=16, max_total_rows=32),
        world=2,
        control_device=dev,
        control_group="ctrl",
        dp_size=2,
        manager_cls=_MgrC1,
    )
    ctrl_u._run_eager_fallback(
        types.SimpleNamespace(use_aux_hidden_state_outputs=False),
        types.SimpleNamespace(num_tokens=4, num_reqs=4, num_active_loras=0),
    )
    assert unprep_embeds == [1]
    assert unprep_seen[0]["positions"].shape == (3, 4)
    assert float(unprep_seen[0]["inputs_embeds"][0, 0]) == 2.0

    # CR-12 (b): helper-absent model_state with cached embeds still preserves 3D RoPE positions!
    absent_seen: list[dict[str, Any]] = []

    class _MSNoHelper:
        attn_metadata = {}
        supports_mm_inputs = False
        inputs_embeds = torch.full((4, 16), 3.0, dtype=torch.bfloat16)

        def prepare_dummy_inputs(self, nr, nt):
            return {"positions": torch.zeros(3, nt, dtype=torch.int64)}

    runner_u.model_state = _MSNoHelper()
    runner_u.model = lambda **kw: (absent_seen.append(kw), torch.zeros(4, 16))[1]
    gate_u.was_dummy_embeds_prepared = lambda: True
    ctrl_u._run_eager_fallback(
        types.SimpleNamespace(use_aux_hidden_state_outputs=False),
        types.SimpleNamespace(num_tokens=4, num_reqs=4, num_active_loras=0),
    )
    assert absent_seen[0]["positions"].shape == (3, 4)
    assert float(absent_seen[0]["inputs_embeds"][0, 0]) == 3.0


def test_closure_round3_regressions():
    """Verify round-2 Astra closure probes: CR-03/04/05/07/12 and DP=1 TP=2 CR-01 real Gloo."""
    dev = torch.device("cpu")

    # 1. CR-03 (a): Post-submission copy_ exception retains pending slot + producer stream and syncs before unpin!
    copy_log: list[str] = []

    class _PostSubmitFailHost:
        def copy_(self, src, non_blocking=False):
            copy_log.append("copy_submitted_then_raised")
            raise RuntimeError("post-submit copy boom")

        def item(self):
            copy_log.append("host_read")
            return 0

    class _ProdStream:
        def __init__(self, fail_sync: bool = False):
            self.fail_sync = fail_sync

        def synchronize(self):
            if self.fail_sync:
                copy_log.append("stream_sync_failed")
                raise RuntimeError("stream sync boom")
            copy_log.append("stream_synced")

    class _NoopEvent:
        def record(self, s):
            return None

        def query(self):
            return False

        def synchronize(self):
            return None

    class _MgrR3:
        def __init__(self, r):
            self.model_runner = r
            self.orig_runs = 0
            self.fail_release = False

        def capture(self, *a, **k):
            return None

        def run_fullgraph(self, desc):
            self.orig_runs += 1
            return None

        def release_graphs(self):
            copy_log.append("orig_release")
            if self.fail_release:
                raise RuntimeError("native release boom")

    runner_r3 = types.SimpleNamespace(model_state=types.SimpleNamespace(attn_metadata={}))
    runner_r3.cudagraph_manager = _MgrR3(runner_r3)
    pool_r3 = types.SimpleNamespace(
        device=types.SimpleNamespace(type="npu"),
        _mark_sessions_failed=lambda: None,
        unpin_all_geometries=lambda: copy_log.append("unpin"),
    )
    ctrl_r3 = _GRAPH.MegaKernelGraphController(
        runner=runner_r3,
        gate=types.SimpleNamespace(is_pure_decode=lambda: False),
        coordinator=None,
        pool=pool_r3,
        layer_entries=[],
        abi=types.SimpleNamespace(max_rows_per_source=16, max_total_rows=64),
        world=4,
        control_device=dev,
        control_group="ctrl",
        dp_size=2,
        manager_cls=_MgrR3,
        direct_live_ssm=True,
        fast_full_graph_replay=True,
        dp_async_status_check=True,
    )
    ctrl_r3.install()
    plan_r3 = _GRAPH.FullGraphPlan(
        desc="d_r3",
        padded_rows=4,
        tokens_per_req=1,
        padded_tokens=4,
        stream_ptr=0,
        bucket_key=(4, 1),
        bucket=types.SimpleNamespace(set_active_rows=lambda n: None),
        layer_bindings={},
        conv_slots_i64=torch.zeros(4, dtype=torch.int64),
        rec_init_slots_i64=torch.zeros(4, dtype=torch.int64),
        conv_offsets_i64=None,
        spec_rec_slots_i64=None,
        status_slab_view=torch.zeros(16, dtype=torch.int32),
        direct_live_ssm=True,
        verified_once=True,
    )
    s_prod = _ProdStream(fail_sync=True)
    ctrl_r3._async_status_hosts = [_PostSubmitFailHost() for _ in range(ctrl_r3._async_status_ring_size)]
    with (
        patch.object(_GRAPH, "_current_stream", return_value=s_prod),
        patch.object(torch, "npu", types.SimpleNamespace(Event=lambda enable_timing=False: _NoopEvent()), create=True),
    ):
        ctrl_r3._enqueue_async_status_check(plan_r3)
    assert ctrl_r3._async_status_pending[0] is True
    assert ctrl_r3._async_status_streams[0] is s_prod
    assert isinstance(ctrl_r3._sticky_async_status_error, _COLLECTIVES.MegaKernelCollectiveError)

    # CR-03 (b): Failed close() with unconfirmed DMA keeps _closed=False & retryable; restoring sync succeeds on retry!
    with (
        patch.object(torch, "npu", types.SimpleNamespace(), create=True),
        pytest.raises(_COLLECTIVES.MegaKernelCollectiveError),
    ):
        ctrl_r3.close()
    assert ctrl_r3._closed is False and ctrl_r3._installed is True and ctrl_r3.has_unconfirmed_async_dma is True
    assert "unpin" not in copy_log and "host_read" not in copy_log
    # Restore working stream sync and retry close() -> syncs, unpins, uninstalls, marks closed!
    s_prod.fail_sync = False
    with pytest.raises(_COLLECTIVES.MegaKernelCollectiveError):
        ctrl_r3.close()
    assert "stream_synced" in copy_log and "unpin" in copy_log
    assert copy_log.index("stream_synced") < copy_log.index("unpin")
    assert ctrl_r3._closed is True and ctrl_r3._installed is False and ctrl_r3.has_unconfirmed_async_dma is False

    # 2. CR-05: Native release_graphs failure retains tombstones + pinned geometries & blocks future orig_run!
    copy_log.clear()
    runner_c5 = types.SimpleNamespace(model_state=types.SimpleNamespace(attn_metadata={}))
    runner_c5.cudagraph_manager = _MgrR3(runner_c5)
    runner_c5.cudagraph_manager.fail_release = True
    ctrl_c5 = _GRAPH.MegaKernelGraphController(
        runner=runner_c5,
        gate=types.SimpleNamespace(is_pure_decode=lambda: False),
        coordinator=None,
        pool=types.SimpleNamespace(
            device=dev,
            _mark_sessions_failed=lambda: None,
            unpin_all_geometries=lambda: copy_log.append("unpin"),
        ),
        layer_entries=[],
        abi=types.SimpleNamespace(max_rows_per_source=16, max_total_rows=64),
        world=4,
        control_device=dev,
        control_group="ctrl",
        dp_size=2,
        manager_cls=_MgrR3,
    )
    ctrl_c5.install()
    try:
        ctrl_c5._plans["d_c5"] = plan_r3
        ctrl_c5._captured_mk_descs.add("d_c5")
        # Native-only release failure -> retains tombstone & pinned geometries, subsequent run_fullgraph aborts!
        with pytest.raises(RuntimeError, match="native release boom"):
            runner_c5.cudagraph_manager.release_graphs()
        assert "unpin" not in copy_log
        assert "d_c5" in ctrl_c5._captured_mk_descs
        with pytest.raises(_COLLECTIVES.MegaKernelCollectiveError, match="lost its live plan"):
            runner_c5.cudagraph_manager.run_fullgraph("d_c5")
        assert runner_c5.cudagraph_manager.orig_runs == 0

        # Combined drain + native release failure preserves both messages and keeps tombstone!
        ctrl_c5._sticky_async_status_error = _COLLECTIVES.MegaKernelCollectiveError("sticky drain boom")
        with pytest.raises(_COLLECTIVES.MegaKernelCollectiveError, match="sticky drain boom.*native release boom"):
            runner_c5.cudagraph_manager.release_graphs()
        assert "unpin" not in copy_log and "d_c5" in ctrl_c5._captured_mk_descs

        # Subsequent release_plans() and close() while native release remains unconfirmed MUST NOT retire resources!
        ctrl_c5._sticky_async_status_error = None
        with pytest.raises(_COLLECTIVES.MegaKernelCollectiveError, match="native graph release previously failed"):
            ctrl_c5.release_plans()
        assert "unpin" not in copy_log and "d_c5" in ctrl_c5._captured_mk_descs
        with pytest.raises(_COLLECTIVES.MegaKernelCollectiveError, match="native graph release previously failed"):
            ctrl_c5.close()
        assert ctrl_c5._closed is False and ctrl_c5._installed is True and ctrl_c5.has_unconfirmed_teardown is True
        assert "unpin" not in copy_log and "d_c5" in ctrl_c5._captured_mk_descs
        with pytest.raises(_COLLECTIVES.MegaKernelCollectiveError, match="lost its live plan"):
            runner_c5.cudagraph_manager.run_fullgraph("d_c5")
        assert runner_c5.cudagraph_manager.orig_runs == 0

        # Once native release_graphs() succeeds on retry, tombstones clear, geometries unpin, and close() finishes!
        runner_c5.cudagraph_manager.fail_release = False
        runner_c5.cudagraph_manager.release_graphs()
        assert "unpin" in copy_log and "d_c5" not in ctrl_c5._captured_mk_descs
        assert ctrl_c5.has_unconfirmed_teardown is False
        ctrl_c5.close()
        assert ctrl_c5._closed is True and ctrl_c5._installed is False
    finally:
        ctrl_c5.uninstall()

    # 3. CR-04: Different stream lacking wait_stream cannot proceed without establishing ordering!
    ctrl_c4m = _GRAPH.MegaKernelGraphController(
        runner=types.SimpleNamespace(model_state=types.SimpleNamespace(attn_metadata={})),
        gate=types.SimpleNamespace(),
        coordinator=None,
        pool=types.SimpleNamespace(device=types.SimpleNamespace(type="npu"), _mark_sessions_failed=lambda: None),
        layer_entries=[],
        abi=types.SimpleNamespace(max_rows_per_source=16, max_total_rows=64),
        world=4,
        control_device=dev,
        control_group="ctrl",
        dp_size=2,
        manager_cls=_MgrR3,
        direct_live_ssm=True,
        fast_full_graph_replay=True,
        dp_async_status_check=True,
    )
    ctrl_c4m._plans["d_m"] = plan_r3
    ring_c4m = ctrl_c4m._async_status_ring_size
    ctrl_c4m._async_status_hosts = [torch.zeros(1, dtype=torch.int32) for _ in range(ring_c4m)]
    ctrl_c4m._async_status_pending = [False] * ring_c4m
    ctrl_c4m._async_status_pending[1] = True
    ctrl_c4m._async_status_events = [None] * ring_c4m
    ctrl_c4m._async_status_events[1] = types.SimpleNamespace(query=lambda: False)  # no synchronize
    ctrl_c4m._async_status_streams = [None] * ring_c4m
    ctrl_c4m._async_status_streams[1] = object()  # no synchronize
    ctrl_c4m._last_status_stream = ctrl_c4m._async_status_streams[1]
    frame_m = types.SimpleNamespace(
        local_dummy=False,
        dp_local_pure=True,
        execution_mode="full_graph",
        actual_rows=2,
        rows=4,
        tokens_per_req=1,
        step_metadata_cache={},
        dp_has_full_plan=False,
    )
    with (
        patch.object(_GRAPH, "_current_stream", return_value=object()),  # different stream, no wait_stream!
        patch.object(torch, "npu", types.SimpleNamespace(), create=True),  # no device sync either!
    ):
        ok_m, _, cache_m, err_m = ctrl_c4m.prepare_dp_unified_preflight("d_m", frame_m)
    assert ok_m is False and cache_m is None and isinstance(err_m, _COLLECTIVES.MegaKernelCollectiveError)

    # 4. CR-07: Class-level replacement of inherited runner.dispatch_cg_and_sync_dp auto-refreshes!
    class _ClsDispatchRunner:
        vllm_config = types.SimpleNamespace(
            model_config=types.SimpleNamespace(enforce_eager=False),
            compilation_config=types.SimpleNamespace(cudagraph_mode=types.SimpleNamespace(name="NONE")),
        )

        def __init__(self):
            self.fail_after = False
            self.model_state = types.SimpleNamespace(prepare_inputs=lambda ib, rs: {})

        def dispatch_cg_and_sync_dp(self):
            return (types.SimpleNamespace(name="NONE"), types.SimpleNamespace(num_tokens=4))

        def prepare_inputs(self, scheduler_output, batch_req_state, batch_desc, num_active_loras=0):
            return None

        def execute_model(self, scheduler_output, dummy_run=False, is_profile=False):
            _, d = self.dispatch_cg_and_sync_dp()
            if d.num_tokens == 0:
                return "zero"
            if self.fail_after:
                raise RuntimeError("post-class-replace boom")
            self.model_state.prepare_inputs(None, None)
            return "ok"

    gate_cls = _SCHED.V2SchedulerEvidence(_ClsDispatchRunner, capture_guard=lambda: True)
    gate_cls.install()
    votes_cls: list[dict[str, Any]] = []
    try:

        def _vote_cls(**kw):
            votes_cls.append(kw)
            if kw.get("local_error") is not None:
                raise _COLLECTIVES.MegaKernelCollectiveError("propagated") from kw["local_error"]
            return _COLLECTIVES.DpUnifiedStepDecision(False, 0, False, True, False)

        gate_cls.set_dp_unified_agreement(_vote_cls, tp_size=2)
        cr_obj = _ClsDispatchRunner()
        gate_cls.attach_dp_step_hooks(cr_obj)
        # Replace inherited class method AFTER attachment WITHOUT calling attach_dp_step_hooks again!
        cls_tokens = [0]
        _ClsDispatchRunner.dispatch_cg_and_sync_dp = lambda self: (
            types.SimpleNamespace(name="NONE"),
            types.SimpleNamespace(num_tokens=cls_tokens[0]),
        )
        so_cls = types.SimpleNamespace(total_num_scheduled_tokens=2, num_scheduled_tokens={"r0": 2})
        assert cr_obj.execute_model(so_cls, dummy_run=False, is_profile=False) == "zero"
        assert votes_cls == []
        cls_tokens[0] = 2
        cr_obj.fail_after = True
        with pytest.raises(_COLLECTIVES.MegaKernelCollectiveError):
            cr_obj.execute_model(so_cls, dummy_run=False, is_profile=False)
        assert len(votes_cls) == 1 and isinstance(votes_cls[0]["local_error"], RuntimeError)
    finally:
        gate_cls.uninstall()

    # 5. CR-12: (a) Fresh return tensor from dummy_inputs_embeds beats stale buffer;
    #           (b) Unprepared prepare_dummy_inputs returning cached inputs_embeds key STILL calls dummy_inputs_embeds!
    de_calls_r3 = [0]
    seen_r3: list[dict[str, Any]] = []

    class _MSFresh:
        attn_metadata = {}
        supports_mm_inputs = False
        inputs_embeds = torch.ones(4, 16, dtype=torch.bfloat16)

        def dummy_inputs_embeds(self, nt, input_ids=None):
            de_calls_r3[0] += 1
            return torch.full((nt, 16), 2.0, dtype=torch.bfloat16)

        def prepare_dummy_inputs(self, nr, nt):
            # Returns stale inputs_embeds buffer WITHOUT calling dummy_inputs_embeds!
            return {
                "inputs_embeds": self.inputs_embeds[:nt],
                "positions": torch.zeros(3, nt, dtype=torch.int64),
            }

    gate_f = types.SimpleNamespace(
        current_step_reason=lambda: "dp_rank_dummy_run",
        force_step_fallback=lambda r: None,
        current_step_batch=lambda: None,
        is_local_dummy=lambda: True,
        current_dummy_batch=lambda: None,
        was_dummy_embeds_prepared=lambda: True,
        current_dummy_embeds=lambda: torch.full((4, 16), 2.0, dtype=torch.bfloat16),
    )
    runner_f = types.SimpleNamespace(
        dp_size=2,
        uses_inputs_embeds=True,
        is_first_pp_rank=True,
        vllm_config=types.SimpleNamespace(),
        model_state=_MSFresh(),
        input_buffers=types.SimpleNamespace(
            input_ids=torch.zeros(4, dtype=torch.int64),
            positions=torch.zeros(4, dtype=torch.int64),
        ),
        model=lambda **kw: (seen_r3.append(kw), torch.zeros(4, 16))[1],
    )
    ctrl_f = _GRAPH.MegaKernelGraphController(
        runner=runner_f,
        gate=gate_f,
        coordinator=None,
        pool=types.SimpleNamespace(device=dev),
        layer_entries=[],
        abi=types.SimpleNamespace(max_rows_per_source=16, max_total_rows=32),
        world=2,
        control_device=dev,
        control_group="ctrl",
        dp_size=2,
        manager_cls=_MgrR3,
    )
    # (a) Prepared with fresh return tensor (2.0) vs stale buffer (1.0) -> forward gets 2.0, 0 extra calls!
    ctrl_f._run_eager_fallback(
        types.SimpleNamespace(use_aux_hidden_state_outputs=False),
        types.SimpleNamespace(num_tokens=4, num_reqs=4, num_active_loras=0),
    )
    assert de_calls_r3 == [0]
    assert float(seen_r3[-1]["inputs_embeds"][0, 0]) == 2.0
    assert seen_r3[-1]["positions"].shape == (3, 4)

    # (b) Unprepared + prepare_dummy_inputs returns cached key without calling helper -> helper runs ONCE, gets 2.0!
    gate_f.was_dummy_embeds_prepared = lambda: False
    gate_f.current_dummy_embeds = lambda: None
    ctrl_f._run_eager_fallback(
        types.SimpleNamespace(use_aux_hidden_state_outputs=False),
        types.SimpleNamespace(num_tokens=4, num_reqs=4, num_active_loras=0),
    )
    assert de_calls_r3 == [1]
    assert float(seen_r3[-1]["inputs_embeds"][0, 0]) == 2.0
    assert seen_r3[-1]["positions"].shape == (3, 4)

    # 6. CR-01 real 2-rank (DP=1, TP=2) multiprocess Gloo test!
    worker = Path(__file__).with_name("mega_kernel_dp_tp_ep_gloo_worker.py")
    proc = subprocess.run(
        [sys.executable, str(worker), "dp1_cr01"],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert proc.returncode == 0, f"DP=1 CR-01 worker failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "DP1_CR01_GLOO_WORKER_PASS world=2 tp=2 dp=1" in proc.stdout


@pytest.mark.parametrize(("world", "tp_size"), [(4, 2), (2, 1)])
def test_dp_tp_ep_real_multiprocess_gloo(world: int, tp_size: int):
    worker = Path(__file__).resolve().with_name("mega_kernel_dp_tp_ep_gloo_worker.py")
    proc = subprocess.run(
        [sys.executable, str(worker), str(world), str(tp_size)],
        capture_output=True,
        text=True,
        timeout=90,
        check=False,
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert f"DP_TP_EP_GLOO_WORKER_PASS world={world} tp={tp_size} dp={world // tp_size}" in proc.stdout


def test_dp2_unified_full_graph_mla_preflight_and_async_status_ring():
    """Verify DP > 1 unified FULL preflight + combined KDA/MLA async status ring (1 Gloo/step) and MLA fail-closed."""
    dev = torch.device("cpu")
    pool = _MODS["mega_kernel_torch_session"].SharedStepBufferPool(dev, max_cached_geometries=4, control_device=dev)
    kda_layer = _make_bootstrap_kda_layer(layer_idx=0, ep_rank=0, ep_world=2, tp_rank=0, tp_size=1)
    mla_layer = _make_bootstrap_mla_layer(layer_idx=1, ep_rank=0, ep_world=2, tp_rank=0, tp_size=1)
    # Bind live KDA & MLA caches
    conv_state = torch.zeros((16, 3, 16 * 384), dtype=torch.bfloat16)
    rec_state = torch.zeros((16, 16, 128, 128), dtype=torch.float32)
    kda_layer.self_attn.kv_cache = (conv_state, rec_state)
    kda_layer.self_attn._conv_state_dim_first = False
    kda_layer.self_attn.pcp_size = 1
    kv_cache = torch.zeros((4, 128, 512), dtype=torch.bfloat16)
    idx_k_cache = torch.zeros((4, 128, 128), dtype=torch.bfloat16)
    idx_tail_cache = torch.zeros((4, 4, 256), dtype=torch.float32)
    mla_layer.self_attn.mla_attn.mla_attn.kv_cache = [kv_cache]
    mla_layer.self_attn.indexer.k_cache.kv_cache = [idx_k_cache]
    mla_layer.self_attn.indexer.tail_cache.kv_cache = [idx_tail_cache]

    mla_cfg = _MODS["mega_kernel_torch_session"].MlaSessionConfig(
        tp_group_name="tp0",
        ep_group_name="ep0",
        tp_algorithm="AllReduce=ring",
        ep_algorithm="AlltoAll=alltoall",
        ep_rank=0,
        ep_world=2,
        compute_device=dev,
        tp_world=1,
        reduce_attn_tp=False,
        num_local_heads=64,
        kda_heads_for_bank=16,
    )
    mla_sess = _MODS["mega_kernel_torch_session"].MegaKernelMlaTorchSession(
        mla_cfg, layer_idx=1, layer_ordinal=1, static_weights={}, buffer_pool=pool, op=None, prepare_fn=None
    )
    mla_backend = _MODS["mega_kernel_adapter"].MegaKernelMlaBackend(mla_sess, {})
    mla_binding = mla_sess.ensure_geometry(
        8,
        stream=types.SimpleNamespace(npu_stream=101),
        kv_cache=kv_cache,
        idx_k_cache=idx_k_cache,
        idx_tail_cache=idx_tail_cache,
        max_kv_blocks=1024,
        max_idx_blocks=1024,
        tail_bt_cols=2,
        total_layers_hint=1,
    )
    assert mla_binding.block_table_buf is not None and mla_binding.block_table_buf.shape == (8, 1024)
    assert mla_binding.status_slab_slice is not None and mla_binding.status_slab_slice.shape == (8,)

    kda_status_slab = torch.zeros(16, dtype=torch.int32)
    mla_status_slab = mla_binding.status_slab_slice
    kda_binding = types.SimpleNamespace(
        bucket=mla_binding.bucket,
        status_buffers={8: kda_status_slab},
        status_slab_slice=kda_status_slab,
        status_slab_owner=kda_status_slab,
    )
    kda_backend = types.SimpleNamespace(
        session=types.SimpleNamespace(heads_per_shard=16, layer_ordinal=0, forward_layer_graph=lambda *a, **k: None),
        validate_static_once=lambda _l: None,
    )

    class _HashableDesc:
        cg_mode = types.SimpleNamespace(name="FULL")
        num_ubatches = 1
        num_active_loras = 0
        uniform_token_count = 1
        num_reqs = 8
        num_tokens = 8

    desc = _HashableDesc()
    actual_rows = 3
    conv_slots = torch.tensor([0, 1, 2], dtype=torch.int64)
    rec_slots = torch.tensor([0, 1, 2], dtype=torch.int64)
    positions = torch.tensor([10, 20, 30], dtype=torch.int32)
    block_table = torch.zeros((actual_rows, 4), dtype=torch.int32)
    seq_lens = torch.tensor([11, 21, 31], dtype=torch.int32)
    slot_mapping = torch.tensor([1, 2, 3], dtype=torch.int64)
    tail_bt = torch.zeros((actual_rows, 1), dtype=torch.int32)

    kda_meta = types.SimpleNamespace(
        pcp_context=None,
        num_prefills=0,
        num_spec_decodes=0,
        num_decodes=actual_rows,
        num_actual_tokens=actual_rows,
        num_decode_tokens=actual_rows,
        non_spec_query_start_loc=torch.arange(actual_rows + 1, dtype=torch.int32),
        non_spec_state_indices_tensor=rec_slots,
        non_spec_decode_metadata=types.SimpleNamespace(
            causal_conv1d=types.SimpleNamespace(cache_indices=conv_slots),
        ),
    )
    mla_meta = types.SimpleNamespace(
        num_prefills=0,
        num_spec_decodes=0,
        max_query_len=1,
        num_decodes=actual_rows,
        num_decode_tokens=actual_rows,
        num_actual_tokens=actual_rows,
        block_table=block_table,
        seq_lens=seq_lens,
        slot_mapping=slot_mapping,
    )
    idx_meta = types.SimpleNamespace(block_table=block_table, slot_mapping=slot_mapping)
    tail_meta = types.SimpleNamespace(block_table=tail_bt, slot_mapping=slot_mapping, block_size=4)
    attn_metadata = {
        kda_layer.self_attn.prefix: kda_meta,
        mla_layer.self_attn.mla_attn.mla_attn.prefix: mla_meta,
        mla_layer.self_attn.indexer.k_cache.prefix: idx_meta,
        mla_layer.self_attn.indexer.tail_cache.prefix: tail_meta,
    }
    runner = types.SimpleNamespace(
        model_state=types.SimpleNamespace(attn_metadata=attn_metadata),
        input_buffers=types.SimpleNamespace(positions=positions),
        vllm_config=types.SimpleNamespace(
            model_config=types.SimpleNamespace(max_model_len=131072),
            cache_config=types.SimpleNamespace(block_size=128, use_replayssm=False),
            speculative_config=None,
        ),
    )
    ctrl = _GRAPH.MegaKernelGraphController(
        runner=runner,
        gate=types.SimpleNamespace(),
        coordinator=None,
        pool=pool,
        layer_entries=[(kda_layer, kda_backend), (mla_layer, mla_backend)],
        abi=types.SimpleNamespace(max_rows_per_source=64, max_total_rows=128),
        world=2,
        control_device=dev,
        control_group="ctrl",
        dp_size=2,
        manager_cls=type("_MgrMlaDp", (), {"capture": lambda *a: None, "run_fullgraph": lambda *a: None}),
        direct_live_ssm=True,
        fast_full_graph_replay=True,
        dp_async_status_check=True,
    )
    slot_bufs = _GRAPH.SlotGroupBuffers(
        conv_slots_i64=torch.zeros(8, dtype=torch.int64),
        rec_init_slots_i64=torch.zeros(8, dtype=torch.int64),
        conv_offsets_i64=None,
        spec_rec_slots_i64=None,
        state_indices_i32=torch.full((8, 2), -1, dtype=torch.int32),
    )
    plan = _GRAPH.FullGraphPlan(
        desc=desc,
        padded_rows=8,
        tokens_per_req=1,
        padded_tokens=8,
        stream_ptr=101,
        bucket_key=(8, 101),
        bucket=mla_binding.bucket,
        layer_bindings={0: kda_binding, 1: mla_binding},
        conv_slots_i64=slot_bufs.conv_slots_i64,
        rec_init_slots_i64=slot_bufs.rec_init_slots_i64,
        conv_offsets_i64=None,
        spec_rec_slots_i64=None,
        layer_slot_groups={0: ("layer", 0), 1: ("layer", 1)},
        slot_groups={("layer", 0): slot_bufs, ("layer", 1): slot_bufs},
        status_slab_view=kda_status_slab,
        mla_status_slab_view=mla_status_slab,
        direct_live_ssm=True,
        mla_layers=[(mla_layer, mla_backend)],
        rep_live_ptrs={0: (int(conv_state.data_ptr()), int(rec_state.data_ptr()))},
        mla_live_ptrs={1: (int(kv_cache.data_ptr()), int(idx_k_cache.data_ptr()), int(idx_tail_cache.data_ptr()))},
    )
    ctrl._plans[desc] = plan
    ctrl._captured_mk_descs.add(desc)

    frame = types.SimpleNamespace(
        local_dummy=False,
        dp_local_pure=True,
        execution_mode="full_graph",
        actual_rows=actual_rows,
        rows=8,
        tokens_per_req=1,
        step_metadata_cache={},
        input_batch=types.SimpleNamespace(positions=positions),
    )

    with (
        patch.dict(sys.modules, _pkg_stubs(_MODS)),
        patch.object(
            _GRAPH,
            "prepare_decode_inputs",
            return_value=types.SimpleNamespace(
                conv_slots_i64=conv_slots,
                recurrent_slots_i64=rec_slots,
                conv_state=conv_state,
                recurrent_state=rec_state,
                conv_offsets_i64=None,
                spec_rec_slots_i64=None,
                actual_rows=actual_rows,
                rows=8,
            ),
        ),
    ):
        # Step 1: verified_once=False -> local_need_sync_status=True; both KDA + MLA preflight cleanly!
        ok1, need_sync1, cache1, err1 = ctrl.prepare_dp_unified_preflight(desc, frame)
        assert ok1 is True and need_sync1 is True and err1 is None and cache1 is not None
        assert len(cache1[3]) == 2 and getattr(cache1[3][1][1], "is_mla", False) is True
        ctrl._stage_replay_buffers(plan, cache1[3], force_status_reset=True, skip_stream_sync=True)
        # Padding rows [3..8) must have row_valid=0, slot=-1, seq_len=0
        assert mla_binding.row_valid_buf.tolist() == [1, 1, 1, 0, 0, 0, 0, 0]
        assert mla_binding.slot_mapping_buf[3:].tolist() == [-1, -1, -1, -1, -1]
        assert int(kda_status_slab[0]) == -(2**31) and int(mla_status_slab[0]) == -(2**31)
        # Simulate clean kernel execution on Step 1
        kda_status_slab.zero_()
        mla_status_slab.zero_()
        with patch.object(_GRAPH.dist, "all_reduce", lambda t, op=None, group=None: None):
            ctrl._commit_replay(plan, cache1[3], force_sync_status=True)
        assert plan.verified_once is True

        # Step 2: steady-state 1-Gloo async mode (need_sync=False)!
        ok2, need_sync2, cache2, err2 = ctrl.prepare_dp_unified_preflight(desc, frame)
        assert ok2 is True and need_sync2 is False and err2 is None
        ctrl._stage_replay_buffers(plan, cache2[3], force_status_reset=True, skip_stream_sync=True)
        kda_status_slab.zero_()
        mla_status_slab.zero_()
        ctrl._commit_replay(plan, cache2[3], force_sync_status=False)
        assert ctrl._sticky_async_status_error is None

        # Step 3: MLA-ONLY status failure (KDA status == 0, MLA status[3] == 1) MUST be caught asynchronously!
        ok3, need_sync3, cache3, err3 = ctrl.prepare_dp_unified_preflight(desc, frame)
        assert ok3 is True and need_sync3 is False and err3 is None
        ctrl._stage_replay_buffers(plan, cache3[3], force_status_reset=True, skip_stream_sync=True)
        kda_status_slab.zero_()
        mla_status_slab.zero_()
        mla_status_slab[3] = 1  # MLA-only failure!
        ctrl._commit_replay(plan, cache3[3], force_sync_status=False)

        # Step 4 preflight polls ring -> surfaces sticky MegaKernelCollectiveError for next EP vote!
        _, _, _, err4 = ctrl.prepare_dp_unified_preflight(desc, frame)
        assert isinstance(err4, _COLLECTIVES.MegaKernelCollectiveError)
        assert mla_sess._failed is True

        # Reset sticky error & verify fail-closed when mla_status_slab_view is None on a plan with mla_layers!
        ctrl._sticky_async_status_error = None
        mla_sess._failed = False
        plan.mla_status_slab_view = None
        ok_noslab, need_sync_noslab, _, _ = ctrl.prepare_dp_unified_preflight(desc, frame)
        assert ok_noslab is True and need_sync_noslab is True
        ctrl._enqueue_async_status_check(plan)
        assert isinstance(ctrl._sticky_async_status_error, _COLLECTIVES.MegaKernelCollectiveError)

        # Verify MLA cache pointer drift rejects local preflight cleanly (no crash -> UnsupportedDecode -> ok=False)
        ctrl._sticky_async_status_error = None
        plan.mla_status_slab_view = mla_status_slab
        mla_layer.self_attn.mla_attn.mla_attn.kv_cache = [torch.zeros((4, 128, 512), dtype=torch.bfloat16)]
        ok_drift, _, _, err_drift = ctrl.prepare_dp_unified_preflight(desc, frame)
        assert ok_drift is False and err_drift is None

    # Verify set_inactive_capture_rows sanitizes MLA buffers too
    mla_binding.row_valid_buf.fill_(1)
    mla_binding.slot_mapping_buf.fill_(7)
    plan.set_inactive_capture_rows()
    assert mla_binding.row_valid_buf.tolist() == [0] * 8
    assert mla_binding.slot_mapping_buf.tolist() == [-1] * 8

    # Verify _fast_preflight_replay on an MLA-only plan (group_rep_layers=[]) skips KDA loop cleanly!
    mla_layer.self_attn.mla_attn.mla_attn.kv_cache = [kv_cache]
    mla_only_ctrl = _GRAPH.MegaKernelGraphController(
        runner=runner,
        gate=types.SimpleNamespace(
            is_pure_decode=lambda: True,
            execution_mode=lambda: "full_graph",
            current_step_actual_rows=lambda: actual_rows,
            current_step_rows=lambda: 8,
            current_step_tokens_per_req=lambda: 1,
            current_step_batch=lambda: types.SimpleNamespace(positions=positions),
        ),
        coordinator=None,
        pool=pool,
        layer_entries=[(mla_layer, mla_backend)],
        abi=types.SimpleNamespace(max_rows_per_source=64, max_total_rows=128),
        world=1,
        control_device=dev,
        control_group="ctrl",
        dp_size=1,
        manager_cls=type("_MgrMlaOnly", (), {"capture": lambda *a: None, "run_fullgraph": lambda *a: None}),
        direct_live_ssm=True,
        fast_full_graph_replay=True,
    )
    mla_only_plan = _GRAPH.FullGraphPlan(
        desc=desc,
        padded_rows=8,
        tokens_per_req=1,
        padded_tokens=8,
        stream_ptr=101,
        bucket_key=(8, 101),
        bucket=mla_binding.bucket,
        layer_bindings={1: mla_binding},
        conv_slots_i64=slot_bufs.conv_slots_i64,
        rec_init_slots_i64=slot_bufs.rec_init_slots_i64,
        conv_offsets_i64=None,
        spec_rec_slots_i64=None,
        mla_status_slab_view=mla_status_slab,
        direct_live_ssm=True,
        verified_once=True,
        group_rep_layers=[],
        mla_layers=[(mla_layer, mla_backend)],
        mla_live_ptrs={1: (int(kv_cache.data_ptr()), int(idx_k_cache.data_ptr()), int(idx_tail_cache.data_ptr()))},
    )
    with patch.dict(sys.modules, _pkg_stubs(_MODS)):
        ok_fast, _, decoded_fast, err_fast = mla_only_ctrl._fast_preflight_replay(mla_only_plan)
    assert ok_fast is True and err_fast is None and len(decoded_fast) == 1
    assert getattr(decoded_fast[0][1], "is_mla", False) is True


def test_mla_adapter_dp_row_bounds_and_ep_row_agreement():
    """MlaDecodeLayerAdapter must enforce ABI bounds, agreed step rows, and EP [rows,-rows] agreement on MTP/DP>1."""
    orig_calls = [0]
    run_calls = [0]

    def _make_mtp_layer():
        layer = _make_bootstrap_mla_layer(layer_idx=45, ep_rank=0, ep_world=2, tp_rank=0, tp_size=1, is_mtp=True)

        def _orig(positions, hidden_states, residual=None, post=None, comb=None):
            orig_calls[0] += 1
            return (hidden_states, residual, None, None)

        layer.forward = _orig
        return layer

    st_ok = torch.zeros(8, dtype=torch.int32)
    fake_binding = types.SimpleNamespace(outputs=[None, None, None, None, None, None, st_ok])

    class _FakeSess:
        def __init__(self, ep_world: int, tp_world: int):
            self.config = types.SimpleNamespace(ep_world=ep_world, tp_world=tp_world)
            self.pool = None

        def ensure_geometry(self, *a, **k):
            return fake_binding

        def stage_step_metadata(self, *a, **k):
            return None

        def run_binding(self, binding, **k):
            run_calls[0] += 1
            h = k["hidden_states"]
            return (h, h, None, None)

    # 1. MTP (coord=None) under DP2+TP1+EP2: mismatched DP rows (local=3, peer=5) MUST fall back before run_binding!
    layer_mtp = _make_mtp_layer()
    adapter_mtp = _MODS["mega_kernel_adapter"].MlaDecodeLayerAdapter(
        types.SimpleNamespace(session=_FakeSess(ep_world=2, tp_world=1)),
        lambda _l: True,
        metadata_provider=lambda _l, pos: {"active_rows": int(pos.shape[0])},
        coordinate=lambda _l, err: err is None,
        coordinator=None,
        control_group="ctrl",
        control_device="cpu",
        max_rows_per_source=8,
        max_total_rows=16,
    )
    adapter_mtp.install(layer_mtp, use_custom_op=False)

    def _fake_ar_mismatch(t, op=None, group=None):
        del op, group
        # Simulate peer rank having rows=5 while local has rows=3 -> MAX([3, -3], [5, -5]) = [5, -3]
        if t.numel() == 2:
            t[0] = max(int(t[0].item()), 5)
            t[1] = max(int(t[1].item()), -5)

    with (
        patch.object(torch.distributed, "is_initialized", return_value=True),
        patch.object(torch.distributed, "all_reduce", side_effect=_fake_ar_mismatch),
    ):
        layer_mtp.forward(torch.zeros(3, dtype=torch.int32), torch.zeros(3, 4096, dtype=torch.bfloat16))
    assert orig_calls[0] == 1 and run_calls[0] == 0

    # 2. Matching DP rows (local=5, peer=5 -> [5, -5]) launches run_binding cleanly!
    with (
        patch.object(torch.distributed, "is_initialized", return_value=True),
        patch.object(torch.distributed, "all_reduce", side_effect=_fake_ar_mismatch),
    ):
        layer_mtp.forward(torch.zeros(5, dtype=torch.int32), torch.zeros(5, 4096, dtype=torch.bfloat16))
    assert orig_calls[0] == 1 and run_calls[0] == 1

    # 3. ABI max_rows_per_source violation (rows=9 > 8) falls back cleanly via coordinate BEFORE run_binding!
    layer_mtp.forward(torch.zeros(9, dtype=torch.int32), torch.zeros(9, 4096, dtype=torch.bfloat16))
    assert orig_calls[0] == 2 and run_calls[0] == 1

    # 4. Backbone eager MLA with coord present: rows != agreed_rows (rows=3 != agreed=8) falls back cleanly!
    layer_bb = _make_mtp_layer()
    coord_stub = types.SimpleNamespace(
        gate=types.SimpleNamespace(get_step_preflight=lambda: "accept", current_step_rows=lambda: 8)
    )
    adapter_bb = _MODS["mega_kernel_adapter"].MlaDecodeLayerAdapter(
        types.SimpleNamespace(session=_FakeSess(ep_world=2, tp_world=1)),
        lambda _l: True,
        metadata_provider=lambda _l, pos: {"active_rows": int(pos.shape[0])},
        coordinate=lambda _l, err: err is None,
        coordinator=coord_stub,
        control_group="ctrl",
        control_device="cpu",
        max_rows_per_source=64,
        max_total_rows=128,
    )
    adapter_bb.install(layer_bb, use_custom_op=False)
    layer_bb.forward(torch.zeros(3, dtype=torch.int32), torch.zeros(3, 4096, dtype=torch.bfloat16))
    assert orig_calls[0] == 3 and run_calls[0] == 1


def test_lock01_mla_metadata_ndim_and_exception_coordination():
    """LOCK-01: extract_mla_step_metadata rejects wrong ndim before unified vote; adapter coordinates all exceptions."""
    UnsupportedDecode = _MODS["mega_kernel_adapter"].UnsupportedDecode
    extract_mla_step_metadata = _MODS["mega_kernel_adapter"].extract_mla_step_metadata
    layer = _make_bootstrap_mla_layer(layer_idx=1, ep_rank=0, ep_world=2, tp_rank=0, tp_size=1, is_mtp=False)
    layer.self_attn.mla_attn.mla_attn.prefix = "l1_mla"
    layer.self_attn.mla_attn.mla_attn.kv_cache = [torch.zeros((4, 128, 512), dtype=torch.bfloat16)]
    layer.self_attn.indexer.k_cache.prefix = "l1_idx_k"
    layer.self_attn.indexer.k_cache.kv_cache = [torch.zeros((4, 128, 128), dtype=torch.bfloat16)]
    layer.self_attn.indexer.tail_cache.prefix = "l1_idx_tail"
    layer.self_attn.indexer.tail_cache.kv_cache = [torch.zeros((4, 4, 256), dtype=torch.float32)]

    def _base_meta():
        return {
            "l1_mla": types.SimpleNamespace(
                num_prefills=0,
                num_spec_decodes=0,
                max_query_len=1,
                num_decodes=4,
                num_decode_tokens=4,
                num_actual_tokens=4,
                block_table=torch.zeros((4, 2), dtype=torch.int32),
                seq_lens=torch.full((4,), 16, dtype=torch.int32),
                slot_mapping=torch.arange(4, dtype=torch.int64),
            ),
            "l1_idx_k": types.SimpleNamespace(
                block_table=torch.zeros((4, 2), dtype=torch.int32),
                slot_mapping=torch.arange(4, dtype=torch.int64),
            ),
            "l1_idx_tail": types.SimpleNamespace(
                block_table=torch.zeros((4, 1), dtype=torch.int32),
                slot_mapping=torch.arange(4, dtype=torch.int64),
                block_size=4,
            ),
        }

    pos = torch.arange(4, dtype=torch.int32)
    # Valid 1D vectors & 2D tables pass cleanly
    ok = extract_mla_step_metadata(layer, _base_meta(), pos, actual_rows=4, max_rows=8)
    assert ok["active_rows"] == 4

    # 2D slot_mapping / seq_lens / positions MUST raise UnsupportedDecode
    md_2d_slot = _base_meta()
    md_2d_slot["l1_mla"].slot_mapping = torch.zeros((4, 1), dtype=torch.int64)
    with pytest.raises(UnsupportedDecode, match="slot_mapping must be 1D"):
        extract_mla_step_metadata(layer, md_2d_slot, pos, actual_rows=4, max_rows=8)

    md_2d_seq = _base_meta()
    md_2d_seq["l1_mla"].seq_lens = torch.zeros((4, 1), dtype=torch.int32)
    with pytest.raises(UnsupportedDecode, match="seq_lens must be 1D"):
        extract_mla_step_metadata(layer, md_2d_seq, pos, actual_rows=4, max_rows=8)

    with pytest.raises(UnsupportedDecode, match="positions must be 1D"):
        extract_mla_step_metadata(
            layer, _base_meta(), torch.zeros((4, 1), dtype=torch.int32), actual_rows=4, max_rows=8
        )

    # 1D or 0-width block_table / idx_tail_block_table MUST raise UnsupportedDecode
    md_1d_bt = _base_meta()
    md_1d_bt["l1_mla"].block_table = torch.zeros((4,), dtype=torch.int32)
    with pytest.raises(UnsupportedDecode, match="block_table must be 2D"):
        extract_mla_step_metadata(layer, md_1d_bt, pos, actual_rows=4, max_rows=8)

    md_0col_tbt = _base_meta()
    md_0col_tbt["l1_idx_tail"].block_table = torch.zeros((4, 0), dtype=torch.int32)
    with pytest.raises(UnsupportedDecode, match="idx_tail_block_table must be 2D"):
        extract_mla_step_metadata(layer, md_0col_tbt, pos, actual_rows=4, max_rows=8)

    # Unexpected RuntimeError inside ensure_geometry MUST route through coordinate() (never bypass group sync!)
    coord_seen: list[Exception | None] = []

    class _ExplodingSess:
        config = types.SimpleNamespace(ep_world=2, tp_world=1)
        pool = None

        def ensure_geometry(self, *a, **k):
            raise RuntimeError("boom_in_ensure_geometry")

    def _coord(_l, err):
        coord_seen.append(err)
        if err is not None and not isinstance(err, UnsupportedDecode):
            raise _COLLECTIVES.MegaKernelCollectiveError("coordinated abort") from err
        return err is None

    mtp_l = _make_bootstrap_mla_layer(layer_idx=45, ep_rank=0, ep_world=2, tp_rank=0, tp_size=1, is_mtp=True)
    mtp_l.forward = lambda *a, **k: ("orig",)
    adapter = _MODS["mega_kernel_adapter"].MlaDecodeLayerAdapter(
        types.SimpleNamespace(session=_ExplodingSess()),
        lambda _l: True,
        metadata_provider=lambda _l, p: {"active_rows": int(p.shape[0])},
        coordinate=_coord,
    )
    adapter.install(mtp_l, use_custom_op=False)
    with pytest.raises(_COLLECTIVES.MegaKernelCollectiveError, match="coordinated abort"):
        mtp_l.forward(torch.zeros(4, dtype=torch.int32), torch.zeros(4, 4096, dtype=torch.bfloat16))
    assert len(coord_seen) == 1 and isinstance(coord_seen[0], RuntimeError)
    assert "boom_in_ensure_geometry" in str(coord_seen[0])


def test_lock02_mla_and_mtp_routed_expert_nz_nd_agreement(tmp_path: Path):
    """LOCK-02: EP bootstrap MUST abort when any rank disagrees on routed-expert dtype or NZ vs ND layout."""
    nz_peer = ("torch.int8", "fractal_nz", "torch.int8", "fractal_nz", "torch.float32", "torch.float32")
    int8_dense_peer = ("torch.int8", "dense", "torch.int8", "dense", "torch.float32", "torch.float32")

    with pytest.raises(RuntimeError, match="MLA routed-expert dtype/layout disagrees"):
        _run_bootstrap_simulation(
            tmp_path,
            world=16,
            tp_size=8,
            rank=0,
            enable_mla=True,
            enable_mtp=False,
            peer_mla_expert_contract=nz_peer,
        )

    with pytest.raises(RuntimeError, match="MTP routed-expert dtype/layout disagrees"):
        _run_bootstrap_simulation(
            tmp_path,
            world=16,
            tp_size=8,
            rank=0,
            enable_mla=False,
            enable_mtp=True,
            peer_mtp_expert_contract=int8_dense_peer,
        )


def test_lock03_mla_session_config_positional_backward_compat():
    """LOCK-03: Legacy positional MlaSessionConfig(..., mla_mode, enable_mhc) must not bind mla_mode to tp_world."""
    MlaSessionConfig = _MODS["mega_kernel_torch_session"].MlaSessionConfig
    legacy = MlaSessionConfig("tp", "ep", "ta", "ea", 0, 4, torch.device("cpu"), 1, False)
    assert legacy.mla_mode == 1
    assert legacy.enable_mhc is False
    assert legacy.tp_world == 0

    kw_cfg = MlaSessionConfig("tp", "ep", "ta", "ea", 0, 4, torch.device("cpu"), mla_mode=1, tp_world=2)
    assert kw_cfg.mla_mode == 1
    assert kw_cfg.tp_world == 2


def test_lock04_mla_cache_layout_sig_in_geometry_and_full_preflight():
    """LOCK-04: Re-viewing cache storage at the same data_ptr() with new shape/stride must invalidate key & plan."""
    sess_mod = _MODS["mega_kernel_torch_session"]
    UnsupportedDecode = _MODS["mega_kernel_adapter"].UnsupportedDecode
    dev = torch.device("cpu")
    pool = sess_mod.SharedStepBufferPool(dev, max_cached_geometries=4, control_device=dev)
    prepare_calls = [0]

    def _fake_prepare(*a, **k):
        prepare_calls[0] += 1
        return types.SimpleNamespace(run=lambda: None, workspace=lambda: None, close=lambda: None)

    cfg = sess_mod.MlaSessionConfig("tp", "ep", "a", "b", 0, 2, dev, tp_world=1, reduce_attn_tp=False)
    sess = sess_mod.MegaKernelMlaTorchSession(
        cfg, layer_idx=1, layer_ordinal=1, static_weights={}, buffer_pool=pool, op=None, prepare_fn=_fake_prepare
    )

    # Same backing storage & data_ptr(), different shape/stride views!
    kv_storage = torch.zeros(4 * 128 * 512, dtype=torch.bfloat16)
    kv_v1 = kv_storage.view(4, 128, 512)
    kv_v2 = kv_storage[: 2 * 128 * 512].view(2, 128, 512)
    assert kv_v1.data_ptr() == kv_v2.data_ptr() and kv_v1.shape != kv_v2.shape

    idx_k = torch.zeros(4, 128, 128, dtype=torch.bfloat16)
    idx_tail = torch.zeros(4, 4, 256, dtype=torch.float32)

    b1 = sess.ensure_geometry(4, None, kv_cache=kv_v1, idx_k_cache=idx_k, idx_tail_cache=idx_tail, tail_bt_cols=2)
    b1_again = sess.ensure_geometry(4, None, kv_cache=kv_v1, idx_k_cache=idx_k, idx_tail_cache=idx_tail, tail_bt_cols=2)
    b2 = sess.ensure_geometry(4, None, kv_cache=kv_v2, idx_k_cache=idx_k, idx_tail_cache=idx_tail, tail_bt_cols=2)
    assert b1 is b1_again
    assert b2 is not b1 and prepare_calls[0] == 2

    # FULL graph preflight must also reject same-data_ptr() layout change AND oversized idx_tail_block_table width!
    mla_layer = _make_bootstrap_mla_layer(layer_idx=1, ep_rank=0, ep_world=2, tp_rank=0, tp_size=1, is_mtp=False)
    mla_layer.self_attn.mla_attn.mla_attn.kv_cache = [kv_v1]
    mla_layer.self_attn.mla_attn.mla_attn.prefix = "l1_mla"
    mla_layer.self_attn.indexer.k_cache.kv_cache = [idx_k]
    mla_layer.self_attn.indexer.k_cache.prefix = "l1_idx_k"
    mla_layer.self_attn.indexer.tail_cache.kv_cache = [idx_tail]
    mla_layer.self_attn.indexer.tail_cache.prefix = "l1_idx_tail"

    plan = _GRAPH.FullGraphPlan(
        desc=types.SimpleNamespace(cg_mode=types.SimpleNamespace(name="FULL"), num_reqs=4, num_tokens=4),
        padded_rows=4,
        tokens_per_req=1,
        padded_tokens=4,
        stream_ptr=0,
        bucket_key=(4, 0),
        bucket=b1.bucket,
        layer_bindings={1: b1},
        conv_slots_i64=torch.zeros(4, dtype=torch.int64),
        rec_init_slots_i64=torch.zeros(4, dtype=torch.int64),
        conv_offsets_i64=None,
        spec_rec_slots_i64=None,
        mla_layers=[(mla_layer, types.SimpleNamespace(session=sess))],
        mla_live_ptrs={1: (int(kv_v1.data_ptr()), int(idx_k.data_ptr()), int(idx_tail.data_ptr()))},
        mla_live_layouts={1: _GRAPH.MegaKernelGraphController._mla_live_cache_layout(kv_v1, idx_k, idx_tail)},
    )
    ctrl_stub = _GRAPH.MegaKernelGraphController.__new__(_GRAPH.MegaKernelGraphController)
    good_meta = {
        "kv_cache": kv_v1,
        "idx_k_cache": idx_k,
        "idx_tail_cache": idx_tail,
        "block_table": torch.zeros((4, 2), dtype=torch.int32),
        "idx_block_table": torch.zeros((4, 2), dtype=torch.int32),
        "idx_tail_block_table": torch.zeros((4, 1), dtype=torch.int32),
    }
    ctrl_stub._validate_mla_plan_metadata(plan, mla_layer, good_meta)

    bad_layout_meta = dict(good_meta, kv_cache=kv_v2)
    with pytest.raises(UnsupportedDecode, match="cache layout changed"):
        ctrl_stub._validate_mla_plan_metadata(plan, mla_layer, bad_layout_meta)

    bad_tail_cols_meta = dict(good_meta, idx_tail_block_table=torch.zeros((4, 4), dtype=torch.int32))
    with pytest.raises(UnsupportedDecode, match="idx_tail_block_table width exceeds"):
        ctrl_stub._validate_mla_plan_metadata(plan, mla_layer, bad_tail_cols_meta)


def test_lock05_mla_repeatable_executor_bootstrap_coordination(tmp_path: Path):
    """LOCK-05: Missing repeatable executor (prepare_fn=None) on ANY rank must abort ALL EP ranks via agree_or_abort."""
    seen_phases: list[tuple[str, Exception | None]] = []

    def _recording_agree(local_err, _dev, _grp, phase, **_kw):
        seen_phases.append((phase, local_err))
        if phase == "MLA/MTP repeatable executor extension bootstrap":
            # Simulate peer rank reporting missing repeatable executor even when local rank has one!
            if local_err is not None:
                raise _COLLECTIVES.MegaKernelCollectiveError(f"{phase} failed") from local_err

    # 1. Local rank lacks repeatable executor -> caught & coordinated via agree_or_abort before installing adapters!
    with pytest.raises(_COLLECTIVES.MegaKernelCollectiveError, match="repeatable executor"):
        _run_bootstrap_simulation(
            tmp_path,
            world=16,
            tp_size=8,
            rank=0,
            enable_mla=True,
            enable_mtp=True,
            mla_prepare_fn=None,
            agree_or_abort_hook=_recording_agree,
        )
    assert any(p == "MLA/MTP repeatable executor extension bootstrap" and err is not None for p, err in seen_phases)

    # 2. Local rank has repeatable executor, peer rank lacks it -> agree_or_abort aborts before MLA/MTP install!
    def _peer_missing_agree(local_err, _dev, _grp, phase, **_kw):
        if phase == "MLA/MTP repeatable executor extension bootstrap":
            raise _COLLECTIVES.MegaKernelCollectiveError("peer missing repeatable executor")

    with pytest.raises(_COLLECTIVES.MegaKernelCollectiveError, match="peer missing repeatable executor"):
        _run_bootstrap_simulation(
            tmp_path,
            world=16,
            tp_size=8,
            rank=0,
            enable_mla=True,
            enable_mtp=True,
            mla_prepare_fn=_DEFAULT_MLA_PREPARE,
            agree_or_abort_hook=_peer_missing_agree,
        )


def test_reg01_and_lock01a_v2_padded_num_decodes_and_tail_ring_cap_bounds():
    """REG-01 + LOCK-01-A: Accept V2 padded num_decodes==max_rows; reject bad counts and out-of-range tail_ring_cap."""
    UnsupportedDecode = _MODS["mega_kernel_adapter"].UnsupportedDecode
    extract_mla_step_metadata = _MODS["mega_kernel_adapter"].extract_mla_step_metadata
    layer = _make_bootstrap_mla_layer(layer_idx=1, ep_rank=0, ep_world=2, tp_rank=0, tp_size=1, is_mtp=False)
    layer.self_attn.mla_attn.mla_attn.prefix = "l1_mla"
    layer.self_attn.mla_attn.mla_attn.kv_cache = [torch.zeros((4, 128, 512), dtype=torch.bfloat16)]
    layer.self_attn.indexer.k_cache.prefix = "l1_idx_k"
    layer.self_attn.indexer.k_cache.kv_cache = [torch.zeros((4, 128, 128), dtype=torch.bfloat16)]
    layer.self_attn.indexer.tail_cache.prefix = "l1_idx_tail"
    layer.self_attn.indexer.tail_cache.kv_cache = [torch.zeros((4, 4, 256), dtype=torch.float32)]

    def _v2_meta(*, actual_rows: int, num_decodes: int, num_decode_tokens: int, tail_bs: object = 4):
        return {
            "l1_mla": types.SimpleNamespace(
                num_prefills=0,
                num_spec_decodes=0,
                max_query_len=1,
                num_decodes=num_decodes,
                num_decode_tokens=num_decode_tokens,
                num_actual_tokens=actual_rows,
                block_table=torch.zeros((32, 4), dtype=torch.int32),
                seq_lens=torch.full((32,), 64, dtype=torch.int32),
                slot_mapping=torch.arange(32, dtype=torch.int64),
            ),
            "l1_idx_k": types.SimpleNamespace(
                block_table=torch.zeros((32, 4), dtype=torch.int32),
                slot_mapping=torch.arange(32, dtype=torch.int64),
            ),
            "l1_idx_tail": types.SimpleNamespace(
                block_table=torch.zeros((32, 1), dtype=torch.int32),
                slot_mapping=torch.arange(32, dtype=torch.int64),
                block_size=tail_bs,
            ),
        }

    pos32 = torch.arange(32, dtype=torch.int32)
    # REG-01: Real V2 FULL_DECODE_ONLY padded batches set num_decodes=padded(32), num_actual_tokens=20/12
    for active in (20, 12):
        meta = extract_mla_step_metadata(
            layer,
            _v2_meta(actual_rows=active, num_decodes=32, num_decode_tokens=32),
            pos32,
            actual_rows=active,
            max_rows=32,
        )
        assert meta["active_rows"] == active and meta["tail_ring_cap"] == 4

    # Mismatched num_decodes or num_decodes != num_decode_tokens MUST still reject!
    with pytest.raises(UnsupportedDecode, match="num_decodes"):
        extract_mla_step_metadata(
            layer, _v2_meta(actual_rows=20, num_decodes=25, num_decode_tokens=25), pos32, actual_rows=20, max_rows=32
        )
    with pytest.raises(UnsupportedDecode, match="disagrees with num_decode_tokens"):
        extract_mla_step_metadata(
            layer, _v2_meta(actual_rows=20, num_decodes=32, num_decode_tokens=20), pos32, actual_rows=20, max_rows=32
        )

    # LOCK-01-A: tail_ring_cap <= 0, > int32 max, bool, or > idx_tail_cache.shape[1] MUST reject before vote!
    for bad_cap in (0, -1, 2**31, True, 8):
        with pytest.raises(UnsupportedDecode, match="tail_ring_cap"):
            extract_mla_step_metadata(
                layer,
                _v2_meta(actual_rows=20, num_decodes=32, num_decode_tokens=32, tail_bs=bad_cap),
                pos32,
                actual_rows=20,
                max_rows=32,
            )


def test_lock01b_and_red01_mla_adapter_input_validation_and_coord_row_sync():
    """LOCK-01-B + RED-01: Validate input shapes/dtypes before coordinate(); skip extra row AR when coord agreed."""
    UnsupportedDecode = _MODS["mega_kernel_adapter"].UnsupportedDecode
    layer = _make_bootstrap_mla_layer(layer_idx=1, ep_rank=0, ep_world=2, tp_rank=0, tp_size=1, is_mtp=False)
    orig_calls = [0]
    layer.forward = lambda pos, h, r=None, p=None, c=None: (
        orig_calls.__setitem__(0, orig_calls[0] + 1) or (h, r, p, c)
    )

    st_ok = torch.zeros(8, dtype=torch.int32)
    fake_binding = types.SimpleNamespace(
        x_buf=torch.zeros((4, 4096), dtype=torch.bfloat16),
        outputs=[None, None, None, None, None, None, st_ok],
    )
    run_calls = [0]

    class _FakeSess:
        config = types.SimpleNamespace(ep_world=2, tp_world=1, enable_mhc=True)
        pool = None

        def ensure_geometry(self, *a, **k):
            return fake_binding

        def stage_step_metadata(self, *a, **k):
            return None

        def run_binding(self, binding, **k):
            run_calls[0] += 1
            return (k["hidden_states"], k["residual"], k["post"], k["comb"])

    coord_errs: list[Exception | None] = []
    coord_stub = types.SimpleNamespace(
        gate=types.SimpleNamespace(get_step_preflight=lambda: "accept", current_step_rows=lambda: 4)
    )
    adapter = _MODS["mega_kernel_adapter"].MlaDecodeLayerAdapter(
        types.SimpleNamespace(session=_FakeSess()),
        lambda _l: True,
        metadata_provider=lambda _l, pos: {"active_rows": int(pos.shape[0])},
        coordinate=lambda _l, err: (coord_errs.append(err) or (err is None)),
        coordinator=coord_stub,
        control_group="ctrl",
        control_device="cpu",
    )
    adapter.install(layer, use_custom_op=False)

    pos = torch.arange(4, dtype=torch.int32)
    good_h = torch.zeros((4, 4096), dtype=torch.bfloat16)
    good_r = torch.zeros((4, 4, 4096), dtype=torch.bfloat16)
    good_p = torch.zeros((4, 4, 1), dtype=torch.float32)
    good_c = torch.zeros((4, 4, 4), dtype=torch.float32)

    # LOCK-01-B: Wrong hidden width, residual shape, post shape, and comb dtype must fail before coordinate!
    layer.forward(pos, torch.zeros((4, 4095), dtype=torch.bfloat16), good_r, good_p, good_c)
    layer.forward(pos, good_h, torch.zeros((4, 4096), dtype=torch.bfloat16), good_p, good_c)
    layer.forward(pos, good_h, good_r, torch.zeros((4, 2), dtype=torch.float32), good_c)
    layer.forward(pos, good_h, good_r, good_p, torch.zeros((4, 4, 4), dtype=torch.bfloat16))
    assert len(coord_errs) == 4 and all(isinstance(e, UnsupportedDecode) for e in coord_errs)
    assert run_calls[0] == 0 and orig_calls[0] == 4

    # RED-01: Valid backbone MLA with coord already agreeing rows=4 MUST skip redundant [rows,-rows] all_reduce!
    ar_numels: list[int] = []
    with (
        patch.object(torch.distributed, "is_initialized", return_value=True),
        patch.object(
            torch.distributed, "all_reduce", side_effect=lambda t, op=None, group=None: ar_numels.append(t.numel())
        ),
    ):
        layer.forward(pos, good_h, good_r, good_p, good_c)
    assert run_calls[0] == 1
    assert ar_numels == [1]  # ONLY the 1-int status check, ZERO 2-int [rows, -rows] all_reduce!


def test_lock04a_multirank_mla_full_graph_disables_uncoordinated_fast_replay():
    """LOCK-04-A: Multi-rank (world > 1) FULL graph plans with MLA layers MUST NOT use uncoordinated fast replay."""
    plan_mla = _GRAPH.FullGraphPlan(
        desc="d_mla",
        padded_rows=4,
        tokens_per_req=1,
        padded_tokens=4,
        stream_ptr=0,
        bucket_key=(4, 0),
        bucket=types.SimpleNamespace(),
        layer_bindings={},
        conv_slots_i64=torch.zeros(4, dtype=torch.int64),
        rec_init_slots_i64=torch.zeros(4, dtype=torch.int64),
        conv_offsets_i64=None,
        spec_rec_slots_i64=None,
        direct_live_ssm=True,
        verified_once=True,
        mla_layers=[(types.SimpleNamespace(layer_idx=1, layer_kind="mla"), types.SimpleNamespace())],
    )
    plan_kda_only = _GRAPH.FullGraphPlan(
        desc="d_kda",
        padded_rows=4,
        tokens_per_req=1,
        padded_tokens=4,
        stream_ptr=0,
        bucket_key=(4, 0),
        bucket=types.SimpleNamespace(),
        layer_bindings={},
        conv_slots_i64=torch.zeros(4, dtype=torch.int64),
        rec_init_slots_i64=torch.zeros(4, dtype=torch.int64),
        conv_offsets_i64=None,
        spec_rec_slots_i64=None,
        direct_live_ssm=True,
        verified_once=True,
        mla_layers=[],
    )

    def _make_ctrl(world: int):
        ctrl = _GRAPH.MegaKernelGraphController(
            runner=types.SimpleNamespace(model_state=types.SimpleNamespace(attn_metadata={})),
            gate=types.SimpleNamespace(),
            coordinator=None,
            pool=types.SimpleNamespace(
                device=torch.device("cpu"),
                get_agree_scratch=lambda: torch.zeros(1, dtype=torch.int32),
                _mark_sessions_failed=lambda: None,
            ),
            layer_entries=[],
            abi=types.SimpleNamespace(max_rows_per_source=16, max_total_rows=64),
            world=world,
            control_device=torch.device("cpu"),
            control_group="ctrl",
            dp_size=1,
            manager_cls=type("_MgrL4", (), {"capture": lambda *a: None, "run_fullgraph": lambda *a: None}),
            direct_live_ssm=True,
            fast_full_graph_replay=True,
        )
        ctrl._plans["d_mla"] = plan_mla
        ctrl._plans["d_kda"] = plan_kda_only
        ctrl._captured_mk_descs.add("d_mla")
        ctrl._captured_mk_descs.add("d_kda")
        return ctrl

    plan_mla.mla_status_slab_view = torch.zeros(8, dtype=torch.int32)
    plan_kda_only.status_slab_view = torch.zeros(8, dtype=torch.int32)

    ctrl_w2 = _make_ctrl(world=2)
    assert ctrl_w2._can_use_uncoordinated_fast_replay(plan_mla) is False
    assert ctrl_w2.is_verified_fast_replay("d_mla") is False
    assert ctrl_w2._can_use_uncoordinated_fast_replay(plan_kda_only) is True
    assert ctrl_w2.is_verified_fast_replay("d_kda") is True

    # _commit_replay on multi-rank MLA MUST NOT populate _verified_fast_descs!
    with patch.object(_GRAPH.dist, "all_reduce", lambda t, op=None, group=None: None):
        ctrl_w2._commit_replay(plan_mla, [], force_sync_status=True)
        ctrl_w2._commit_replay(plan_kda_only, [], force_sync_status=True)
    assert "d_mla" not in ctrl_w2._verified_fast_descs
    assert ctrl_w2._is_verified_fast_desc("d_mla") is False
    assert "d_kda" in ctrl_w2._verified_fast_descs

    # If plan_mla is lost on one rank, is_verified_fast_replay MUST NOT return True (never skips agreement)!
    ctrl_w2._plans.pop("d_mla")
    with pytest.raises(_COLLECTIVES.MegaKernelCollectiveError, match="lost its live plan"):
        ctrl_w2.is_verified_fast_replay("d_mla")

    ctrl_w1 = _make_ctrl(world=1)
    assert ctrl_w1._can_use_uncoordinated_fast_replay(plan_mla) is True
    assert ctrl_w1.is_verified_fast_replay("d_mla") is True


def test_reg02_single_layer_benchmark_rejects_piecewise_cudagraph(tmp_path: Path):
    """REG-02: MLA single_layer_benchmark must require eager mode (cudagraph_mode == NONE), rejecting PIECEWISE."""
    with pytest.raises(ValueError, match="single_layer_benchmark requires eager mode"):
        _run_bootstrap_simulation(
            tmp_path,
            world=16,
            tp_size=8,
            rank=0,
            enable_mla=True,
            cudagraph_mode_name="PIECEWISE",
            enforce_eager=False,
            bench_layer=3,
        )


def _make_hybrid_strided_kda_caches(num_pages: int = 8, local_heads: int = 2):
    """Build interleaved non-contiguous hybrid shared-page KDA conv + recurrent views."""
    conv_row_bytes = 3 * local_heads * 384 * 2
    rec_row_bytes = local_heads * 128 * 128 * 4
    gap_bytes = 512
    page_bytes = conv_row_bytes + gap_bytes + rec_row_bytes + gap_bytes
    backing = torch.zeros((num_pages, page_bytes), dtype=torch.uint8)
    conv = torch.as_strided(
        backing.view(torch.bfloat16).view(-1),
        size=(num_pages, 3, local_heads * 384),
        stride=(page_bytes // 2, local_heads * 384, 1),
        storage_offset=0,
    )
    rec = torch.as_strided(
        backing.view(torch.float32).view(-1),
        size=(num_pages, local_heads, 128, 128),
        stride=(page_bytes // 4, 128 * 128, 128, 1),
        storage_offset=(conv_row_bytes + gap_bytes) // 4,
    )
    assert not conv.is_contiguous() and not rec.is_contiguous()
    return backing, conv, rec


def test_p0_1_strided_live_ssm_fast_and_dp_preflight():
    """P0 #1: non-contiguous hybrid shared-page live SSM caches pass fast_path & DP preflight; drift is rejected."""
    dev = torch.device("cpu")
    _backing, conv_s, rec_s = _make_hybrid_strided_kda_caches(num_pages=8, local_heads=2)
    layer0 = types.SimpleNamespace(
        layer_idx=0,
        num_hidden_layers=60,
        layer_kind="kda",
        _mlp_is_moe=True,
        mhc=True,
        is_mtp_layer=False,
        is_sequence_parallel=False,
        mlp=types.SimpleNamespace(enable_eplb=False),
        self_attn=types.SimpleNamespace(
            prefix="l0",
            pcp_size=1,
            kv_cache=(conv_s, rec_s),
            num_heads=4,
            local_num_heads=2,
            head_dim=128,
        ),
    )

    class _HashDesc:
        def __init__(self, num_reqs: int, num_tokens: int):
            self.cg_mode = types.SimpleNamespace(name="FULL")
            self.num_reqs = num_reqs
            self.num_tokens = num_tokens

    desc = _HashDesc(4, 4)
    layout0 = (
        tuple(conv_s.shape),
        tuple(conv_s.stride()),
        conv_s.dtype,
        conv_s.device,
        tuple(rec_s.shape),
        tuple(rec_s.stride()),
        rec_s.dtype,
        rec_s.device,
        False,
    )
    plan = _GRAPH.FullGraphPlan(
        desc=desc,
        padded_rows=4,
        tokens_per_req=1,
        padded_tokens=4,
        stream_ptr=0,
        bucket_key=(4, 1),
        bucket=types.SimpleNamespace(set_active_rows=lambda n: None),
        layer_bindings={},
        conv_slots_i64=torch.zeros(4, dtype=torch.int64),
        rec_init_slots_i64=torch.zeros(4, dtype=torch.int64),
        conv_offsets_i64=None,
        spec_rec_slots_i64=None,
        layer_slot_groups={0: "g0"},
        status_slab_view=torch.zeros(8, dtype=torch.int32),
        direct_live_ssm=True,
        verified_once=True,
        active_preflight_verified_once=True,
        replay_count=1,
        group_rep_layers=[(layer0, None)],
        rep_live_ptrs={0: (int(conv_s.data_ptr()), int(rec_s.data_ptr()))},
        rep_live_layouts={0: layout0},
    )
    slots = torch.tensor([1, 5], dtype=torch.int64)
    qsl = torch.tensor([0, 1, 2], dtype=torch.int32)
    meta = types.SimpleNamespace(
        pcp_context=None,
        num_prefills=0,
        num_spec_decodes=0,
        num_decodes=2,
        num_actual_tokens=2,
        num_decode_tokens=2,
        non_spec_query_start_loc=qsl,
        non_spec_decode_metadata=types.SimpleNamespace(causal_conv1d=types.SimpleNamespace(cache_indices=slots)),
        non_spec_state_indices_tensor=slots,
    )
    runner = types.SimpleNamespace(model_state=types.SimpleNamespace(attn_metadata={"l0": meta}))
    ctrl = _GRAPH.MegaKernelGraphController(
        runner=runner,
        gate=types.SimpleNamespace(
            execution_mode=lambda: "full_graph",
            current_step_actual_rows=lambda: 2,
            current_step_rows=lambda: 4,
            current_step_tokens_per_req=lambda: 1,
            current_step_reason=lambda: "ok",
            current_step_cache=lambda: {},
            current_step_batch=lambda: None,
            is_pure_decode=lambda: True,
        ),
        coordinator=None,
        pool=types.SimpleNamespace(
            device=dev,
            get_preflight_scratch=lambda: torch.zeros(1, dtype=torch.int32),
            _mark_sessions_failed=lambda: None,
        ),
        layer_entries=[(layer0, types.SimpleNamespace(validate_static_once=lambda lyr: None))],
        abi=types.SimpleNamespace(max_rows_per_source=16, max_total_rows=64),
        world=1,
        control_device=dev,
        control_group="ctrl",
        dp_size=1,
        manager_cls=type("_MgrS", (), {"capture": lambda *a: None, "run_fullgraph": lambda *a: None}),
        direct_live_ssm=True,
        fast_full_graph_replay=True,
        dp_async_status_check=True,
    )
    ctrl._plans[desc] = plan

    # 1. All 3 preflight paths (_fast_preflight_replay, _local_preflight_replay_no_collective,
    #    _fast_local_preflight_replay_no_collective) ACCEPT strided live SSM cache!
    ok_fp, first_fp, decoded_fp, err_fp = ctrl._preflight_replay(plan)
    assert ok_fp is True and first_fp is not None and len(decoded_fp) == 1 and err_fp is None
    first_full, decoded_full = ctrl._local_preflight_replay_no_collective(
        plan, actual_rows=2, physical_rows=4, tokens_per_req=1, step_cache={}
    )
    assert first_full.actual_rows == 2 and len(decoded_full) == 1
    first_fast, decoded_fast = ctrl._fast_local_preflight_replay_no_collective(
        plan, actual_rows=2, physical_rows=4, tokens_per_req=1
    )
    assert first_fast.actual_rows == 2 and len(decoded_fast) == 1

    # 2. Drifted stride(0) on same base pointer MUST be rejected cleanly on all 3 paths!
    bad_stride_conv = torch.as_strided(
        conv_s,
        size=conv_s.shape,
        stride=(conv_s.stride(0) + 128, conv_s.stride(1), 1),
        storage_offset=0,
    )
    layer0.self_attn.kv_cache = (bad_stride_conv, rec_s)
    ok_bad, _, _, _ = ctrl._preflight_replay(plan)
    assert ok_bad is False
    with pytest.raises(_GRAPH.UnsupportedDecode):
        ctrl._local_preflight_replay_no_collective(
            plan, actual_rows=2, physical_rows=4, tokens_per_req=1, step_cache={}
        )
    with pytest.raises(_GRAPH.UnsupportedDecode):
        ctrl._fast_local_preflight_replay_no_collective(plan, actual_rows=2, physical_rows=4, tokens_per_req=1)


def test_p0_2_dummy_dp_full_graph_replay_and_verified_lifecycle():
    """P0 #2: mixed active+dummy FULL T=1 replays graph with actual_rows=0; all-dummy/non-FULL/T>1 still rejected."""

    # 1. Unified agreement matrix on CPU mock all_reduce
    def _run_two_dp(r0_kw: dict[str, Any], r1_kw: dict[str, Any]):
        p0, _ = _COLLECTIVES._pack_dp_unified_payload(
            **r0_kw,
            max_rows_per_source=64,
            max_total_rows=128,
            world=2,
            dp_size=2,
            tp_size=1,
            dp_rank=0,
            need_sync_status=False,
            has_full_plan=True,
            tp_fingerprint_words=None,
            local_error=None,
        )
        p1, _ = _COLLECTIVES._pack_dp_unified_payload(
            **r1_kw,
            max_rows_per_source=64,
            max_total_rows=128,
            world=2,
            dp_size=2,
            tp_size=1,
            dp_rank=1,
            need_sync_status=False,
            has_full_plan=True,
            tp_fingerprint_words=None,
            local_error=None,
        )
        reduced = torch.tensor([max(a, b) for a, b in zip(p0, p1)], dtype=torch.int32)

        def _fake_ar(tensor, op=None, group=None):
            tensor.copy_(reduced)

        with patch.object(_COLLECTIVES.dist, "all_reduce", side_effect=_fake_ar):
            return _COLLECTIVES.agree_dp_step_unified(
                **r1_kw,
                max_rows_per_source=64,
                max_total_rows=128,
                world=2,
                dp_size=2,
                tp_size=1,
                dp_rank=1,
                device="cpu",
                ep_group="ep",
            )

    active_full = dict(
        is_dummy=False, accepted=True, execution_mode="full_graph", rows=16, tokens_per_req=1, padded_tokens=16
    )
    dummy_full = dict(
        is_dummy=True, accepted=True, execution_mode="full_graph", rows=16, tokens_per_req=1, padded_tokens=16
    )
    dec_ok = _run_two_dp(active_full, dummy_full)
    assert dec_ok.accepted is True and dec_ok.rows == 16 and dec_ok.any_dummy is True and dec_ok.any_active is True

    # All-dummy MUST reject
    assert _run_two_dp(dummy_full, dummy_full).accepted is False
    # Non-FULL (eager / piecewise) MUST reject
    assert (
        _run_two_dp({**active_full, "execution_mode": "eager"}, {**dummy_full, "execution_mode": "eager"}).accepted
        is False
    )
    assert (
        _run_two_dp(
            {**active_full, "execution_mode": "piecewise"}, {**dummy_full, "execution_mode": "piecewise"}
        ).accepted
        is False
    )
    # T > 1 MUST reject
    assert (
        _run_two_dp(
            {**active_full, "tokens_per_req": 2, "padded_tokens": 32},
            {**dummy_full, "tokens_per_req": 2, "padded_tokens": 32},
        ).accepted
        is False
    )
    # Active rejected or row mismatch MUST reject
    assert _run_two_dp({**active_full, "accepted": False}, dummy_full).accepted is False
    assert _run_two_dp({**active_full, "rows": 32, "padded_tokens": 32}, dummy_full).accepted is False

    # 2. Dummy rank lifecycle: verified_once flips on step 1 -> 0 sync barriers on step 2,
    #    while active_preflight_verified_once stays False until first active step commits!
    dev = torch.device("cpu")
    _backing, conv_s, rec_s = _make_hybrid_strided_kda_caches(num_pages=4, local_heads=2)
    layer0 = types.SimpleNamespace(
        layer_idx=0,
        num_hidden_layers=60,
        layer_kind="kda",
        _mlp_is_moe=True,
        mhc=True,
        is_mtp_layer=False,
        is_sequence_parallel=False,
        mlp=types.SimpleNamespace(enable_eplb=False),
        self_attn=types.SimpleNamespace(
            prefix="l0", pcp_size=1, kv_cache=(conv_s, rec_s), num_heads=4, local_num_heads=2, head_dim=128
        ),
    )

    class _HashDesc:
        def __init__(self):
            self.cg_mode = types.SimpleNamespace(name="FULL")
            self.num_reqs = 4
            self.num_tokens = 4

    desc = _HashDesc()
    active_rows_seen: list[int] = []
    state_idx_buf = torch.zeros((4, 2), dtype=torch.int32)
    status_slab = torch.zeros(8, dtype=torch.int32)
    plan = _GRAPH.FullGraphPlan(
        desc=desc,
        padded_rows=4,
        tokens_per_req=1,
        padded_tokens=4,
        stream_ptr=0,
        bucket_key=(4, 1),
        bucket=types.SimpleNamespace(set_active_rows=lambda n: active_rows_seen.append(n)),
        layer_bindings={},
        conv_slots_i64=torch.zeros(4, dtype=torch.int64),
        rec_init_slots_i64=torch.zeros(4, dtype=torch.int64),
        conv_offsets_i64=None,
        spec_rec_slots_i64=None,
        layer_slot_groups={0: "g0"},
        slot_groups={
            "g0": _GRAPH.SlotGroupBuffers(
                conv_slots_i64=torch.zeros(4, dtype=torch.int64),
                rec_init_slots_i64=torch.zeros(4, dtype=torch.int64),
                conv_offsets_i64=None,
                spec_rec_slots_i64=None,
                state_indices_i32=state_idx_buf,
            )
        },
        status_slab_view=status_slab,
        direct_live_ssm=True,
        verified_once=False,
        active_preflight_verified_once=False,
        replay_count=0,
        group_rep_layers=[(layer0, None)],
        rep_live_ptrs={0: (int(conv_s.data_ptr()), int(rec_s.data_ptr()))},
    )
    runner = types.SimpleNamespace(model_state=types.SimpleNamespace(attn_metadata={}))
    ctrl = _GRAPH.MegaKernelGraphController(
        runner=runner,
        gate=types.SimpleNamespace(),
        coordinator=None,
        pool=types.SimpleNamespace(
            device=dev,
            get_agree_scratch=lambda: torch.zeros(1, dtype=torch.int32),
            _mark_sessions_failed=lambda: None,
        ),
        layer_entries=[(layer0, types.SimpleNamespace(validate_static_once=lambda lyr: None))],
        abi=types.SimpleNamespace(max_rows_per_source=16, max_total_rows=64),
        world=2,
        control_device=dev,
        control_group="ctrl",
        dp_size=2,
        manager_cls=type("_MgrD", (), {"capture": lambda *a: None, "run_fullgraph": lambda *a: None}),
        direct_live_ssm=True,
        fast_full_graph_replay=True,
        dp_async_status_check=True,
    )
    ctrl._plans[desc] = plan
    dummy_frame = types.SimpleNamespace(local_dummy=True, dp_local_pure=False, execution_mode="unsupported")

    # Step 1 (dummy, unverified): ok=True, need_sync=True, stages actual_rows=0 -> all (-1,-1) + resets status slab!
    ok1, sync1, cache1, err1 = ctrl.prepare_dp_unified_preflight(desc, dummy_frame)
    assert ok1 is True and sync1 is True and err1 is None and cache1 is not None
    _, _, dummy_first, per_layer = cache1
    assert dummy_first.actual_rows == 0 and per_layer == []
    ctrl._stage_replay_buffers(plan, dummy_first, force_status_reset=True, skip_stream_sync=True)
    assert active_rows_seen[-1] == 0
    assert bool(torch.all(state_idx_buf == -1).item())
    assert bool(torch.all(status_slab == -(2**31)).item())
    status_slab.zero_()
    with patch.object(_GRAPH.dist, "all_reduce", lambda t, op=None, group=None: None):
        ctrl._commit_replay(plan, per_layer, force_sync_status=True)
    assert plan.verified_once is True and plan.active_preflight_verified_once is False

    # Step 2 (dummy, verified): need_sync=False -> ZERO sync status barrier on steps 2..N of c=1!
    ok2, sync2, _, err2 = ctrl.prepare_dp_unified_preflight(desc, dummy_frame)
    assert ok2 is True and sync2 is False and err2 is None

    # Step 3 (first active step on previously-dummy rank): active_preflight_verified_once is still False,
    # so full preflight MUST run and reject duplicate slots [0, 0]!
    dup_s = torch.tensor([0, 0], dtype=torch.int64)
    qsl = torch.tensor([0, 1, 2], dtype=torch.int32)
    runner.model_state.attn_metadata = {
        "l0": types.SimpleNamespace(
            pcp_context=None,
            num_prefills=0,
            num_spec_decodes=0,
            num_decodes=2,
            num_actual_tokens=2,
            num_decode_tokens=2,
            non_spec_query_start_loc=qsl,
            non_spec_decode_metadata=types.SimpleNamespace(causal_conv1d=types.SimpleNamespace(cache_indices=dup_s)),
            non_spec_state_indices_tensor=dup_s,
        )
    }
    active_frame = types.SimpleNamespace(
        local_dummy=False,
        dp_local_pure=True,
        execution_mode="full_graph",
        actual_rows=2,
        rows=4,
        tokens_per_req=1,
        step_metadata_cache={},
    )
    ok3, _, _, err3 = ctrl.prepare_dp_unified_preflight(desc, active_frame)
    assert ok3 is False and err3 is None

    # Step 4 (dummy with drifted live cache ptr): MUST reject!
    layer0.self_attn.kv_cache = (torch.zeros_like(conv_s), rec_s)
    ok4, _, _, _ = ctrl.prepare_dp_unified_preflight(desc, dummy_frame)
    assert ok4 is False


def test_p1_steady_state_dp_fast_preflight_zero_d2h():
    """P1: steady-state DP > 1 T=1 preflight performs ZERO .cpu()/.tolist()/.item() D2H syncs."""
    dev = torch.device("cpu")
    _backing, conv_s, rec_s = _make_hybrid_strided_kda_caches(num_pages=6, local_heads=2)
    layer0 = types.SimpleNamespace(
        layer_idx=0,
        num_hidden_layers=60,
        layer_kind="kda",
        _mlp_is_moe=True,
        mhc=True,
        is_mtp_layer=False,
        is_sequence_parallel=False,
        mlp=types.SimpleNamespace(enable_eplb=False),
        self_attn=types.SimpleNamespace(
            prefix="l0", pcp_size=1, kv_cache=(conv_s, rec_s), num_heads=4, local_num_heads=2, head_dim=128
        ),
    )

    class _HashDesc:
        def __init__(self):
            self.cg_mode = types.SimpleNamespace(name="FULL")
            self.num_reqs = 4
            self.num_tokens = 4

    desc = _HashDesc()
    plan = _GRAPH.FullGraphPlan(
        desc=desc,
        padded_rows=4,
        tokens_per_req=1,
        padded_tokens=4,
        stream_ptr=0,
        bucket_key=(4, 1),
        bucket=types.SimpleNamespace(set_active_rows=lambda n: None),
        layer_bindings={},
        conv_slots_i64=torch.zeros(4, dtype=torch.int64),
        rec_init_slots_i64=torch.zeros(4, dtype=torch.int64),
        conv_offsets_i64=None,
        spec_rec_slots_i64=None,
        layer_slot_groups={0: "g0"},
        status_slab_view=torch.zeros(8, dtype=torch.int32),
        direct_live_ssm=True,
        verified_once=True,
        active_preflight_verified_once=True,
        replay_count=2,
        group_rep_layers=[(layer0, None)],
        rep_live_ptrs={0: (int(conv_s.data_ptr()), int(rec_s.data_ptr()))},
    )
    good_s = torch.tensor([1, 3], dtype=torch.int64)
    qsl = torch.tensor([0, 1, 2], dtype=torch.int32)

    def _meta(**overrides):
        base = dict(
            pcp_context=None,
            num_prefills=0,
            num_spec_decodes=0,
            num_decodes=2,
            num_actual_tokens=2,
            num_decode_tokens=2,
            non_spec_query_start_loc=qsl,
            non_spec_decode_metadata=types.SimpleNamespace(causal_conv1d=types.SimpleNamespace(cache_indices=good_s)),
            non_spec_state_indices_tensor=good_s,
        )
        base.update(overrides)
        return types.SimpleNamespace(**base)

    runner = types.SimpleNamespace(model_state=types.SimpleNamespace(attn_metadata={"l0": _meta()}))
    ctrl = _GRAPH.MegaKernelGraphController(
        runner=runner,
        gate=types.SimpleNamespace(),
        coordinator=None,
        pool=types.SimpleNamespace(
            device=dev,
            get_agree_scratch=lambda: torch.zeros(1, dtype=torch.int32),
            _mark_sessions_failed=lambda: None,
        ),
        layer_entries=[(layer0, types.SimpleNamespace(validate_static_once=lambda lyr: None))],
        abi=types.SimpleNamespace(max_rows_per_source=16, max_total_rows=64),
        world=4,
        control_device=dev,
        control_group="ctrl",
        dp_size=2,
        manager_cls=type("_MgrP1", (), {"capture": lambda *a: None, "run_fullgraph": lambda *a: None}),
        direct_live_ssm=True,
        fast_full_graph_replay=True,
        dp_async_status_check=True,
    )
    ctrl._plans[desc] = plan
    frame = types.SimpleNamespace(
        local_dummy=False,
        dp_local_pure=True,
        execution_mode="full_graph",
        actual_rows=2,
        rows=4,
        tokens_per_req=1,
        step_metadata_cache={},
    )

    def _forbid_d2h(*args, **kwargs):
        raise AssertionError("unexpected D2H sync in steady-state DP fast preflight")

    # Both 1D (N,) and singleton-2D (N, 1) slots must pass with ZERO .cpu()/.tolist()/.item() calls!
    with (
        patch.object(torch.Tensor, "cpu", _forbid_d2h),
        patch.object(torch.Tensor, "tolist", _forbid_d2h),
        patch.object(torch.Tensor, "item", _forbid_d2h),
    ):
        for s_c in (good_s, good_s.unsqueeze(1)):
            runner.model_state.attn_metadata = {
                "l0": _meta(
                    non_spec_decode_metadata=types.SimpleNamespace(
                        causal_conv1d=types.SimpleNamespace(cache_indices=s_c)
                    )
                )
            }
            ok, need_sync, cache, err = ctrl.prepare_dp_unified_preflight(desc, frame)
            assert ok is True and need_sync is False and cache is not None and err is None

        # Metadata violations are still rejected immediately without D2H!
        for bad_meta in (
            _meta(num_prefills=1),
            _meta(num_spec_decodes=1),
            _meta(pcp_context=object()),
            _meta(num_decodes=3),
        ):
            runner.model_state.attn_metadata = {"l0": bad_meta}
            ok, _, cache, err = ctrl.prepare_dp_unified_preflight(desc, frame)
            assert ok is False and cache is None and err is None

        # Missing layer metadata rejected
        runner.model_state.attn_metadata = {}
        ok, _, cache, err = ctrl.prepare_dp_unified_preflight(desc, frame)
        assert ok is False and cache is None and err is None


def test_cr14_cr15_cr16_hardening():
    """CR-14/15/16: intra-DP TP dummy/active split aborts; non-rep group drift rejected; int64 OOB clamped to -1."""
    # CR-16: Intra-DP TP dummy/active split inside DP replica 0 MUST raise MegaKernelCollectiveError!
    fp_active = (1, 2, 3, 4, 5, 6, 7, 8)
    for active_acc in (True, False):
        p_act, _ = _COLLECTIVES._pack_dp_unified_payload(
            is_dummy=False,
            accepted=active_acc,
            execution_mode="full_graph",
            rows=16,
            tokens_per_req=1,
            padded_tokens=16,
            max_rows_per_source=64,
            max_total_rows=128,
            world=4,
            dp_size=2,
            tp_size=2,
            dp_rank=0,
            need_sync_status=False,
            has_full_plan=True,
            tp_fingerprint_words=fp_active,
            local_error=None,
        )
        p_dummy, _ = _COLLECTIVES._pack_dp_unified_payload(
            is_dummy=True,
            accepted=True,
            execution_mode="full_graph",
            rows=16,
            tokens_per_req=1,
            padded_tokens=16,
            max_rows_per_source=64,
            max_total_rows=128,
            world=4,
            dp_size=2,
            tp_size=2,
            dp_rank=0,
            need_sync_status=False,
            has_full_plan=True,
            tp_fingerprint_words=_COLLECTIVES.DUMMY_DP_TP_FINGERPRINT_WORDS,
            local_error=None,
        )
        p_dp1, _ = _COLLECTIVES._pack_dp_unified_payload(
            is_dummy=False,
            accepted=True,
            execution_mode="full_graph",
            rows=16,
            tokens_per_req=1,
            padded_tokens=16,
            max_rows_per_source=64,
            max_total_rows=128,
            world=4,
            dp_size=2,
            tp_size=2,
            dp_rank=1,
            need_sync_status=False,
            has_full_plan=True,
            tp_fingerprint_words=fp_active,
            local_error=None,
        )
        reduced = torch.tensor([max(a, b, c) for a, b, c in zip(p_act, p_dummy, p_dp1)], dtype=torch.int32)
        with (
            patch.object(
                _COLLECTIVES.dist,
                "all_reduce",
                side_effect=lambda t, op=None, group=None, _r=reduced: t.copy_(_r),
            ),
            pytest.raises(_COLLECTIVES.MegaKernelCollectiveError, match="disagreed on dummy_run role"),
        ):
            _COLLECTIVES.agree_dp_step_unified(
                is_dummy=False,
                accepted=active_acc,
                execution_mode="full_graph",
                rows=16,
                tokens_per_req=1,
                padded_tokens=16,
                max_rows_per_source=64,
                max_total_rows=128,
                world=4,
                dp_size=2,
                tp_size=2,
                dp_rank=0,
                device="cpu",
                ep_group="ep",
                tp_fingerprint_words=fp_active,
            )

    # CR-15 & CR-14: Non-rep divergent tensor rejected; equal distinct tensor accepted; int64 OOB clamped to -1!
    dev = torch.device("cpu")
    _b0, c0, r0 = _make_hybrid_strided_kda_caches(num_pages=4, local_heads=2)
    _b2, c2, r2 = _make_hybrid_strided_kda_caches(num_pages=4, local_heads=2)
    l0 = types.SimpleNamespace(
        layer_idx=0,
        num_hidden_layers=60,
        layer_kind="kda",
        _mlp_is_moe=True,
        mhc=True,
        is_mtp_layer=False,
        is_sequence_parallel=False,
        mlp=types.SimpleNamespace(enable_eplb=False),
        self_attn=types.SimpleNamespace(
            prefix="l0", pcp_size=1, kv_cache=(c0, r0), num_heads=4, local_num_heads=2, head_dim=128
        ),
    )
    l2 = types.SimpleNamespace(
        layer_idx=2,
        num_hidden_layers=60,
        layer_kind="kda",
        _mlp_is_moe=True,
        mhc=True,
        is_mtp_layer=False,
        is_sequence_parallel=False,
        mlp=types.SimpleNamespace(enable_eplb=False),
        self_attn=types.SimpleNamespace(
            prefix="l2", pcp_size=1, kv_cache=(c2, r2), num_heads=4, local_num_heads=2, head_dim=128
        ),
    )

    class _D:
        cg_mode = types.SimpleNamespace(name="FULL")
        num_reqs = 4
        num_tokens = 4

    desc = _D()
    state_idx_buf = torch.full((4, 2), -1, dtype=torch.int32)
    plan = _GRAPH.FullGraphPlan(
        desc=desc,
        padded_rows=4,
        tokens_per_req=1,
        padded_tokens=4,
        stream_ptr=0,
        bucket_key=(4, 1),
        bucket=types.SimpleNamespace(set_active_rows=lambda n: None),
        layer_bindings={},
        conv_slots_i64=torch.zeros(4, dtype=torch.int64),
        rec_init_slots_i64=torch.zeros(4, dtype=torch.int64),
        conv_offsets_i64=None,
        spec_rec_slots_i64=None,
        layer_slot_groups={0: "g0", 2: "g0"},
        slot_groups={
            "g0": _GRAPH.SlotGroupBuffers(
                conv_slots_i64=torch.zeros(4, dtype=torch.int64),
                rec_init_slots_i64=torch.zeros(4, dtype=torch.int64),
                conv_offsets_i64=None,
                spec_rec_slots_i64=None,
                state_indices_i32=state_idx_buf,
            )
        },
        status_slab_view=torch.zeros(8, dtype=torch.int32),
        direct_live_ssm=True,
        verified_once=True,
        active_preflight_verified_once=True,
        replay_count=2,
        group_rep_layers=[(l0, None)],
        rep_live_ptrs={0: (int(c0.data_ptr()), int(r0.data_ptr())), 2: (int(c2.data_ptr()), int(r2.data_ptr()))},
    )
    runner = types.SimpleNamespace(model_state=types.SimpleNamespace(attn_metadata={}))
    ctrl = _GRAPH.MegaKernelGraphController(
        runner=runner,
        gate=types.SimpleNamespace(),
        coordinator=None,
        pool=types.SimpleNamespace(device=dev, _mark_sessions_failed=lambda: None),
        layer_entries=[
            (l0, types.SimpleNamespace(validate_static_once=lambda lyr: None)),
            (l2, types.SimpleNamespace(validate_static_once=lambda lyr: None)),
        ],
        abi=types.SimpleNamespace(max_rows_per_source=16, max_total_rows=64),
        world=4,
        control_device=dev,
        control_group="ctrl",
        dp_size=2,
        manager_cls=type("_MgrC", (), {"capture": lambda *a: None, "run_fullgraph": lambda *a: None}),
        direct_live_ssm=True,
        fast_full_graph_replay=True,
        dp_async_status_check=True,
    )
    ctrl._plans[desc] = plan
    frame = types.SimpleNamespace(
        local_dummy=False,
        dp_local_pure=True,
        execution_mode="full_graph",
        actual_rows=2,
        rows=4,
        tokens_per_req=1,
        step_metadata_cache={},
    )
    qsl = torch.tensor([0, 1, 2], dtype=torch.int32)

    def _mk_meta(s):
        return types.SimpleNamespace(
            pcp_context=None,
            num_prefills=0,
            num_spec_decodes=0,
            num_decodes=2,
            num_actual_tokens=2,
            num_decode_tokens=2,
            non_spec_query_start_loc=qsl,
            non_spec_decode_metadata=types.SimpleNamespace(causal_conv1d=types.SimpleNamespace(cache_indices=s)),
            non_spec_state_indices_tensor=s,
        )

    shared_meta = _mk_meta(torch.tensor([0, 1]))
    runner.model_state.attn_metadata = {"l0": shared_meta, "l2": shared_meta}
    with (
        patch.object(ctrl, "_slot_tensor_identity", wraps=ctrl._slot_tensor_identity) as identity,
        patch.object(ctrl, "_kda_live_cache_matches", wraps=ctrl._kda_live_cache_matches) as live,
    ):
        assert ctrl.prepare_dp_unified_preflight(desc, frame)[0]
        cached_layers = plan.fast_kda_layers
        assert identity.call_count == 2 and live.call_count == 2
        shared_meta.num_prefills = 1
        assert not ctrl.prepare_dp_unified_preflight(desc, frame)[0]
        assert plan.fast_kda_layers is cached_layers

    # CR-15a: Divergent non-rep slot tensor [1, 0] vs [0, 1] -> REJECTED even when active_preflight_verified_once=True!
    runner.model_state.attn_metadata = {
        "l0": _mk_meta(torch.tensor([0, 1], dtype=torch.int64)),
        "l2": _mk_meta(torch.tensor([1, 0], dtype=torch.int64)),
    }
    ok_div, _, _, _ = ctrl.prepare_dp_unified_preflight(desc, frame)
    assert ok_div is False

    # CR-15b: Non-rep layer missing metadata -> REJECTED!
    runner.model_state.attn_metadata = {"l0": _mk_meta(torch.tensor([0, 1], dtype=torch.int64))}
    ok_miss, _, _, _ = ctrl.prepare_dp_unified_preflight(desc, frame)
    assert ok_miss is False

    # CR-15c: Distinct equal-valued tensors -> seamlessly falls back to full check and ACCEPTS!
    frame.step_metadata_cache.clear()
    runner.model_state.attn_metadata = {
        "l0": _mk_meta(torch.tensor([0, 2], dtype=torch.int64)),
        "l2": _mk_meta(torch.tensor([0, 2], dtype=torch.int64)),
    }
    ok_eq, _, _, _ = ctrl.prepare_dp_unified_preflight(desc, frame)
    assert ok_eq is True

    # CR-14a: int64 wraparound slot 4294967297 in direct_live_ssm staging clamped to -1 (NOT 1!)
    oob_s = torch.tensor([0, 4294967297], dtype=torch.int64)
    decoded_oob = types.SimpleNamespace(
        conv_slots_i64=oob_s, recurrent_slots_i64=oob_s, conv_cap=4, rec_cap=4, actual_rows=2, rows=4
    )
    ctrl._stage_replay_buffers(plan, [(l0, decoded_oob)], force_status_reset=False, skip_stream_sync=True)
    assert state_idx_buf[0].tolist() == [0, 0]
    assert state_idx_buf[1].tolist() == [-1, -1]

    decoded_oob.recurrent_slots_i64 = torch.tensor([-2, 3], dtype=torch.int32)
    ctrl._stage_replay_buffers(plan, [(l0, decoded_oob)], force_status_reset=False)
    assert state_idx_buf[:2].tolist() == [[0, -1], [-1, 3]]
    decoded_oob.rec_cap = 3
    ctrl._stage_replay_buffers(plan, [(l0, decoded_oob)], force_status_reset=False)
    assert state_idx_buf[:2].tolist() == [[0, -1], [-1, -1]]
    assert oob_s.tolist() == [0, 4294967297]

    # CR-14b: in_graph_ssm_commit (direct_live_ssm=False) NEVER uses fast DP preflight -> rejects OOB [0, 4]!
    plan.direct_live_ssm = False
    plan.in_graph_ssm_commit = True
    frame.step_metadata_cache.clear()
    bad_s = torch.tensor([0, 4], dtype=torch.int64)
    runner.model_state.attn_metadata = {"l0": _mk_meta(bad_s), "l2": _mk_meta(bad_s)}
    ok_ig, _, _, _ = ctrl.prepare_dp_unified_preflight(desc, frame)
    assert ok_ig is False


def test_p0_2b_dummy_dp_full_graph_replay_with_uses_inputs_embeds():
    """Verify multimodal uses_inputs_embeds=True dummy DP rank replays FULL graph instead of falling back to eager."""
    dev = torch.device("cpu")
    _backing, conv_s, rec_s = _make_hybrid_strided_kda_caches(num_pages=4, local_heads=2)
    layer0 = types.SimpleNamespace(
        layer_idx=0,
        num_hidden_layers=60,
        layer_kind="kda",
        _mlp_is_moe=True,
        mhc=True,
        is_mtp_layer=False,
        is_sequence_parallel=False,
        mlp=types.SimpleNamespace(enable_eplb=False),
        self_attn=types.SimpleNamespace(
            prefix="l0", pcp_size=1, kv_cache=(conv_s, rec_s), num_heads=4, local_num_heads=2, head_dim=128
        ),
    )

    class _Desc:
        def __init__(self, cg_name: str, num_tokens: int):
            self.cg_mode = types.SimpleNamespace(name=cg_name)
            self.num_reqs = num_tokens
            self.num_tokens = num_tokens

    full_desc = _Desc("FULL", 4)
    piece_desc = _Desc("PIECEWISE", 4)
    active_rows_seen: list[int] = []
    votes_seen: list[dict[str, Any]] = []
    state_idx_buf = torch.zeros((4, 2), dtype=torch.int32)
    status_slab = torch.zeros(8, dtype=torch.int32)
    plan = _GRAPH.FullGraphPlan(
        desc=full_desc,
        padded_rows=4,
        tokens_per_req=1,
        padded_tokens=4,
        stream_ptr=0,
        bucket_key=(4, 1),
        bucket=types.SimpleNamespace(set_active_rows=lambda n: active_rows_seen.append(n)),
        layer_bindings={},
        conv_slots_i64=torch.zeros(4, dtype=torch.int64),
        rec_init_slots_i64=torch.zeros(4, dtype=torch.int64),
        conv_offsets_i64=None,
        spec_rec_slots_i64=None,
        layer_slot_groups={0: "g0"},
        slot_groups={
            "g0": _GRAPH.SlotGroupBuffers(
                conv_slots_i64=torch.zeros(4, dtype=torch.int64),
                rec_init_slots_i64=torch.zeros(4, dtype=torch.int64),
                conv_offsets_i64=None,
                spec_rec_slots_i64=None,
                state_indices_i32=state_idx_buf,
            )
        },
        status_slab_view=status_slab,
        direct_live_ssm=True,
        verified_once=True,
        active_preflight_verified_once=True,
        replay_count=1,
        group_rep_layers=[(layer0, None)],
        rep_live_ptrs={0: (int(conv_s.data_ptr()), int(rec_s.data_ptr()))},
    )

    class _Mgr:
        def __init__(self, runner):
            self.model_runner = runner
            self.orig_runs = 0

        def capture(self, *a, **k):
            return None

        def run_fullgraph(self, desc):
            self.orig_runs += 1
            return ("full_graph_ok", desc)

    class _MmRunner:
        dp_size = 2
        uses_inputs_embeds = True
        is_first_pp_rank = True
        vllm_config = types.SimpleNamespace(
            model_config=types.SimpleNamespace(enforce_eager=False),
            compilation_config=types.SimpleNamespace(cudagraph_mode=types.SimpleNamespace(name="FULL_DECODE_ONLY")),
        )

        def __init__(self):
            self.cudagraph_manager = _Mgr(self)
            self.req_states = object()
            self.input_buffers = types.SimpleNamespace(
                input_ids=torch.zeros(4, dtype=torch.int64),
                positions=torch.zeros(4, dtype=torch.int64),
            )
            self.embeds_calls = 0
            self.eager_calls = 0
            self.next_desc = full_desc
            self.outer_cg_override: Any = None
            self.call_dispatch = True
            self.dummy_nt_override: int | None = None
            self.model_state = types.SimpleNamespace(
                attn_metadata={},
                device_metadata=None,
                supports_mm_inputs=True,
                dummy_inputs_embeds=self._dummy_embeds,
                prepare_inputs=lambda batch, rs: {},
                prepare_dummy_inputs=lambda nr, nt: {"inputs_embeds": self.model_state.dummy_inputs_embeds(nt)},
            )

        def _dummy_embeds(self, nt: int, input_ids=None):
            del input_ids
            self.embeds_calls += 1
            return torch.zeros((nt, 16), dtype=torch.bfloat16)

        def dispatch_cg_and_sync_dp(self):
            outer = self.outer_cg_override if self.outer_cg_override is not None else self.next_desc.cg_mode
            return (outer, self.next_desc)

        def prepare_inputs(self, scheduler_output, batch_req_state, batch_desc, num_active_loras=0):
            del scheduler_output, batch_req_state, batch_desc, num_active_loras
            return None

        def model(self, **kwargs):
            self.eager_calls += 1
            return ("eager_fallback", kwargs)

        def execute_model(self, scheduler_output, intermediate_tensors=None, dummy_run=False, is_profile=False):
            del scheduler_output, intermediate_tensors, is_profile
            if self.call_dispatch:
                _, d = self.dispatch_cg_and_sync_dp()
            else:
                d = self.next_desc
            nt = self.dummy_nt_override if self.dummy_nt_override is not None else d.num_tokens
            if dummy_run:
                self.model_state.dummy_inputs_embeds(nt)
                self.model_state.prepare_inputs(None, self.req_states)
            if d.cg_mode.name == "FULL":
                return self.cudagraph_manager.run_fullgraph(d)
            return self.model()

    gate = _SCHED.V2SchedulerEvidence(_MmRunner, capture_guard=lambda: True)
    gate.install()
    runner = _MmRunner()
    ctrl = _GRAPH.MegaKernelGraphController(
        runner=runner,
        gate=gate,
        coordinator=None,
        pool=types.SimpleNamespace(
            device=dev,
            get_agree_scratch=lambda: torch.zeros(1, dtype=torch.int32),
            _mark_sessions_failed=lambda: None,
            unpin_all_geometries=lambda: None,
        ),
        layer_entries=[(layer0, types.SimpleNamespace(validate_static_once=lambda lyr: None))],
        abi=types.SimpleNamespace(max_rows_per_source=16, max_total_rows=64),
        world=8,
        control_device=dev,
        control_group="ctrl",
        dp_size=2,
        manager_cls=_Mgr,
        direct_live_ssm=True,
        fast_full_graph_replay=True,
        dp_async_status_check=True,
    )
    ctrl.install()
    ctrl._plans[full_desc] = plan
    ctrl._captured_mk_descs.add(full_desc)
    peer_accept = {"val": True}
    fallback_sync_calls: list[object] = []

    def _vote(**kw):
        votes_seen.append(dict(kw))
        ok = bool(kw["accepted"]) and peer_accept["val"]
        return _COLLECTIVES.DpUnifiedStepDecision(
            accepted=ok,
            rows=kw["rows"] if ok else 0,
            any_dummy=True,
            any_active=True,
            need_sync_status=False,
            any_full_plan=bool(kw.get("has_full_plan", False)),
        )

    gate.set_dp_unified_agreement(_vote, tp_size=4)
    gate.set_dp_preflight_hook(ctrl.prepare_dp_unified_preflight)
    gate.set_dp_fallback_hooks(None, lambda err: fallback_sync_calls.append(err))
    gate.attach_dp_step_hooks(runner, wrap_run_fullgraph=False)
    so = types.SimpleNamespace(total_num_scheduled_tokens=0, num_scheduled_tokens={})

    fake_cfg = types.ModuleType("vllm.config")
    fake_cfg.set_current_vllm_config = lambda cfg: contextlib.nullcontext()  # type: ignore[attr-defined]
    fake_comp = types.ModuleType("vllm.config.compilation")
    fake_comp.CUDAGraphMode = types.SimpleNamespace(NONE="NONE")  # type: ignore[attr-defined]
    fake_fc = types.ModuleType("vllm.forward_context")
    fake_fc.BatchDescriptor = lambda **kw: types.SimpleNamespace(**kw)  # type: ignore[attr-defined]
    fake_fc.set_forward_context = lambda *a, **kw: contextlib.nullcontext()  # type: ignore[attr-defined]
    fake_iface = types.ModuleType("vllm.model_executor.models.interfaces")
    fake_iface.requires_raw_input_tokens = lambda m: False  # type: ignore[attr-defined]
    stubs = {
        "vllm": types.ModuleType("vllm"),
        "vllm.config": fake_cfg,
        "vllm.config.compilation": fake_comp,
        "vllm.forward_context": fake_fc,
        "vllm.model_executor": types.ModuleType("vllm.model_executor"),
        "vllm.model_executor.models": types.ModuleType("vllm.model_executor.models"),
        "vllm.model_executor.models.interfaces": fake_iface,
    }
    try:
        with (
            patch.dict(sys.modules, stubs),
            patch.object(ctrl, "_sync_status_stream_before_reset", return_value=None),
            patch.object(ctrl, "_enqueue_async_status_check", return_value=None),
        ):
            # 1. Mixed active+dummy FULL T=1 with uses_inputs_embeds=True -> dummy REPLAYS FULL graph!
            out = runner.execute_model(so, dummy_run=True, is_profile=False)
            assert out == ("full_graph_ok", full_desc)
            assert runner.cudagraph_manager.orig_runs == 1
            assert runner.embeds_calls == 1
            assert runner.eager_calls == 0
            assert active_rows_seen == [0]
            assert fallback_sync_calls == []
            assert votes_seen[-1]["accepted"] is True
            assert votes_seen[-1]["execution_mode"] == "full_graph"
            assert votes_seen[-1]["rows"] == 4
            assert votes_seen[-1]["tp_fingerprint_words"] == _COLLECTIVES.DUMMY_DP_TP_FINGERPRINT_WORDS

            # 2. Active peer rejects -> clean eager fallback, dummy_inputs_embeds STILL called only ONCE!
            peer_accept["val"] = False
            embeds_before = runner.embeds_calls
            out_fb = runner.execute_model(so, dummy_run=True, is_profile=False)
            assert out_fb[0] == "eager_fallback"
            assert runner.embeds_calls == embeds_before + 1
            assert runner.eager_calls == 1
            assert len(fallback_sync_calls) == 1

            # 3. Non-FULL (PIECEWISE) dummy step -> fail-closed (accepted=False), no graph replay!
            peer_accept["val"] = True
            runner.next_desc = piece_desc
            out_pw = runner.execute_model(so, dummy_run=True, is_profile=False)
            assert out_pw[0] == "eager_fallback"
            assert votes_seen[-1]["accepted"] is False

            # 4. Mismatched dummy_inputs_embeds num_tokens vs plan.padded_rows -> fail-closed!
            runner.next_desc = full_desc
            runner.dummy_nt_override = 2
            out_mm = runner.execute_model(so, dummy_run=True, is_profile=False)
            assert out_mm[0] == "eager_fallback"
            assert votes_seen[-1]["accepted"] is False

            # 5. Unhooked dispatch (was_dispatched=False) -> fail-closed!
            runner.dummy_nt_override = None
            runner.call_dispatch = False
            out_ud = runner.execute_model(so, dummy_run=True, is_profile=False)
            assert out_ud[0] == "eager_fallback"
            assert votes_seen[-1]["accepted"] is False

            # 6. Outer dispatch cg_mode != FULL (NONE) -> fail-closed!
            runner.call_dispatch = True
            runner.outer_cg_override = types.SimpleNamespace(name="NONE")
            out_ocg = runner.execute_model(so, dummy_run=True, is_profile=False)
            assert out_ocg[0] == "eager_fallback"
            assert votes_seen[-1]["accepted"] is False
    finally:
        ctrl.close()
        gate.uninstall()


@pytest.mark.parametrize("rows", [4, 1024])
def test_async_bor_wait_matches_sync_including_overflow(rows):
    args = dict(
        is_dummy=False,
        accepted=True,
        execution_mode="full_graph",
        rows=rows,
        tokens_per_req=1,
        padded_tokens=rows,
        max_rows_per_source=1024,
        max_total_rows=2048,
        world=2,
        dp_size=2,
        tp_size=1,
        dp_rank=0,
        device="cpu",
        ep_group="ep",
        compact_bor=True,
    )
    events = []

    def reduce(tensor, op, group, async_op=False):
        events.append(op)
        if async_op:
            assert tensor.dtype == torch.int64 and group == "ep"
            return types.SimpleNamespace(wait=lambda: events.append("wait"))

    with patch.object(_COLLECTIVES.dist, "all_reduce", side_effect=reduce):
        handle = _COLLECTIVES.agree_dp_step_unified(**args, async_op=True)
        assert events == [torch.distributed.ReduceOp.BOR]
        result = handle.wait()
        assert events[1] == "wait"
        assert events[2:] == ([torch.distributed.ReduceOp.MAX] if rows == 1024 else [])
        assert result == _COLLECTIVES.agree_dp_step_unified(**args)


def test_m7_h2_compact_bor_gloo_and_overflow_fallback():
    """Verify M7 H2: compact BOR int64 consensus (1+2*dp_size words), CR-16 order, M7-02/04, & overflow fallback."""
    assert _COLLECTIVES.dp_unified_compact_scratch_numel(2, 1) == 1
    assert _COLLECTIVES.dp_unified_compact_scratch_numel(2, 4) == 5
    assert _COLLECTIVES.dp_unified_compact_scratch_numel(2, 8) == 5
    assert _COLLECTIVES.dp_unified_compact_scratch_numel(4, 4) == 9

    dev = torch.device("cpu")
    fp_dp0 = (11, 22, 33, 44, 55, 66, 77, 88)
    fp_dp0_tail_diff = (11, 22, 33, 44, 55, 66, 77, 89)
    fp_dp1 = (101, 202, 303, 404, 505, 606, 707, 808)

    def _sim_compact_dp2_tp2(rank_specs: list[dict[str, Any]], *, max_rows=64, max_total=256):
        packed = []
        for idx, spec in enumerate(rank_specs):
            w, _ = _COLLECTIVES._pack_dp_unified_compact_bor(
                max_rows_per_source=max_rows,
                max_total_rows=max_total,
                world=4,
                dp_size=2,
                tp_size=2,
                dp_rank=idx // 2,
                local_error=spec.get("local_error"),
                is_dummy=spec["is_dummy"],
                accepted=spec["accepted"],
                execution_mode=spec["execution_mode"],
                rows=spec["rows"],
                tokens_per_req=spec["tokens_per_req"],
                padded_tokens=spec["padded_tokens"],
                need_sync_status=spec.get("need_sync_status", False),
                has_full_plan=spec.get("has_full_plan", True),
                tp_fingerprint_words=spec.get("tp_fingerprint_words"),
                actual_rows=spec.get("actual_rows"),
            )
            assert len(w) == 5
            assert all(0 <= val < (1 << 63) for val in w), f"compact BOR word must stay non-negative 63-bit: {w}"
            packed.append(w)
        bor_res = [0] * 5
        for w in packed:
            for j in range(5):
                bor_res[j] |= w[j]

        seen_ops: list[Any] = []
        legacy_calls = [0]

        def _fake_ar(tensor, op=None, group=None):
            seen_ops.append((op, tensor.dtype, int(tensor.numel())))
            if op == _COLLECTIVES.dist.ReduceOp.BOR:
                tensor.copy_(torch.tensor(bor_res, dtype=torch.int64))
            else:
                legacy_calls[0] += 1
                leg_p = []
                for idx, spec in enumerate(rank_specs):
                    p, _ = _COLLECTIVES._pack_dp_unified_payload(
                        max_rows_per_source=max_rows,
                        max_total_rows=max_total,
                        world=4,
                        dp_size=2,
                        tp_size=2,
                        dp_rank=idx // 2,
                        local_error=spec.get("local_error"),
                        is_dummy=spec["is_dummy"],
                        accepted=spec["accepted"],
                        execution_mode=spec["execution_mode"],
                        rows=spec["rows"],
                        tokens_per_req=spec["tokens_per_req"],
                        padded_tokens=spec["padded_tokens"],
                        need_sync_status=spec.get("need_sync_status", False),
                        has_full_plan=spec.get("has_full_plan", True),
                        tp_fingerprint_words=spec.get("tp_fingerprint_words"),
                    )
                    leg_p.append(p)
                max_res = [max(vals) for vals in zip(*leg_p)]
                tensor.copy_(torch.tensor(max_res, dtype=torch.int32))

        scratch = torch.zeros(5, dtype=torch.int64, device=dev)
        with patch.object(_COLLECTIVES.dist, "all_reduce", side_effect=_fake_ar):
            dec = _COLLECTIVES.agree_dp_step_unified(
                is_dummy=rank_specs[0]["is_dummy"],
                accepted=rank_specs[0]["accepted"],
                execution_mode=rank_specs[0]["execution_mode"],
                rows=rank_specs[0]["rows"],
                tokens_per_req=rank_specs[0]["tokens_per_req"],
                padded_tokens=rank_specs[0]["padded_tokens"],
                max_rows_per_source=max_rows,
                max_total_rows=max_total,
                world=4,
                dp_size=2,
                tp_size=2,
                dp_rank=0,
                device=dev,
                ep_group="ep",
                need_sync_status=rank_specs[0].get("need_sync_status", False),
                has_full_plan=rank_specs[0].get("has_full_plan", True),
                tp_fingerprint_words=rank_specs[0].get("tp_fingerprint_words"),
                scratch=scratch,
                local_error=rank_specs[0].get("local_error"),
                compact_bor=True,
                actual_rows=rank_specs[0].get("actual_rows"),
            )
        return dec, seen_ops, legacy_calls[0]

    base_dp0 = dict(
        is_dummy=False,
        accepted=True,
        execution_mode="full_graph",
        rows=32,
        tokens_per_req=1,
        padded_tokens=32,
        tp_fingerprint_words=fp_dp0,
        actual_rows=2,
    )
    base_dp1 = dict(
        is_dummy=False,
        accepted=True,
        execution_mode="full_graph",
        rows=32,
        tokens_per_req=1,
        padded_tokens=32,
        tp_fingerprint_words=fp_dp1,
        actual_rows=2,
    )
    dummy_dp1 = dict(
        is_dummy=True,
        accepted=True,
        execution_mode="full_graph",
        rows=32,
        tokens_per_req=1,
        padded_tokens=32,
        tp_fingerprint_words=_COLLECTIVES.DUMMY_DP_TP_FINGERPRINT_WORDS,
        actual_rows=0,
    )

    # 1. Active+Active & Active+Dummy FULL T=1 accept in 1 BOR call of 5 int64 words (1 + 2*dp_size)
    assert _COLLECTIVES.dp_unified_compact_scratch_numel(2, 2) == 5
    assert _COLLECTIVES.dp_unified_compact_scratch_numel(2, 1) == 1
    assert _COLLECTIVES.step_contract_compact_scratch_numel() == 3
    dec_aa, ops_aa, leg_aa = _sim_compact_dp2_tp2([base_dp0, base_dp0, base_dp1, base_dp1])
    assert dec_aa == _COLLECTIVES.DpUnifiedStepDecision(True, 32, False, True, False, True)
    assert ops_aa == [(_COLLECTIVES.dist.ReduceOp.BOR, torch.int64, 5)] and leg_aa == 0

    dec_ad, ops_ad, leg_ad = _sim_compact_dp2_tp2([base_dp0, base_dp0, dummy_dp1, dummy_dp1])
    assert dec_ad == _COLLECTIVES.DpUnifiedStepDecision(True, 32, True, True, False, True)
    assert ops_ad == [(_COLLECTIVES.dist.ReduceOp.BOR, torch.int64, 5)] and leg_ad == 0

    # 2. Single-bit diff in last TP fingerprint word (word 7) -> rejected cleanly
    dec_fp, _, _ = _sim_compact_dp2_tp2(
        [base_dp0, {**base_dp0, "tp_fingerprint_words": fp_dp0_tail_diff}, base_dp1, base_dp1]
    )
    assert dec_fp.accepted is False

    # 2b. Regression: 30b/31b truncation collision pair (actual_rows=3 vs 4, padded_rows=4)
    #     via real _classify_step MUST reject BOTH with actual_rows AND with actual_rows=None (51-bit hash),
    #     AND forged identical tp_fingerprint_words with differing actual_rows MUST reject deterministically!
    def _classify_pair(req_ids: list[str], padded: int = 4):
        n = len(req_ids)
        runner_m2 = types.SimpleNamespace(
            vllm_config=types.SimpleNamespace(
                model_config=types.SimpleNamespace(enforce_eager=False),
                compilation_config=types.SimpleNamespace(cudagraph_mode=types.SimpleNamespace(name="FULL_DECODE_ONLY")),
                speculative_config=None,
            )
        )
        so = types.SimpleNamespace(
            total_num_scheduled_tokens=n,
            num_scheduled_tokens={rid: 1 for rid in req_ids},
            scheduled_spec_decode_tokens={},
        )
        rs = types.SimpleNamespace(
            req_ids=req_ids,
            num_scheduled_tokens=np.ones(n, dtype=np.int32),
            is_prefilling_np=np.zeros(n, dtype=np.bool_),
            prefill_runs_as_decode_np=np.zeros(n, dtype=np.bool_),
            prefill_len_np=np.full(n, 8, dtype=np.int32),
            num_computed_prefill_tokens_np=np.full(n, 8, dtype=np.int32),
        )
        desc_m2 = types.SimpleNamespace(
            cg_mode=types.SimpleNamespace(name="FULL"),
            num_reqs=padded,
            num_tokens=padded,
            uniform_token_count=1,
        )
        batch_m2 = types.SimpleNamespace(
            is_dummy=False,
            req_ids=req_ids,
            num_reqs=n,
            num_tokens=n,
            num_draft_tokens=0,
            num_tokens_after_padding=padded,
            num_reqs_after_padding=padded,
            num_computed_tokens_np=np.full(n, 16, dtype=np.int32),
        )
        return _SCHED._classify_step(
            runner_m2, so, rs, desc_m2, batch_m2, compute_digest=True, compute_tp_fingerprint=True
        )

    c_pair_a = _classify_pair(["r10204", "r10205", "r10206"], padded=4)
    c_pair_b = _classify_pair(["r184103", "r184104", "r184105", "r184106"], padded=4)
    assert c_pair_a.physical_rows == c_pair_b.physical_rows == 4
    assert c_pair_a.actual_rows == 3 and c_pair_b.actual_rows == 4
    # Reject via 51-bit hash + unhashed actual_rows
    dec_col_ar, _, _ = _sim_compact_dp2_tp2(
        [
            {
                **base_dp0,
                "rows": 4,
                "padded_tokens": 4,
                "tp_fingerprint_words": c_pair_a.tp_fingerprint_words,
                "actual_rows": 3,
            },
            {
                **base_dp0,
                "rows": 4,
                "padded_tokens": 4,
                "tp_fingerprint_words": c_pair_b.tp_fingerprint_words,
                "actual_rows": 4,
            },
            {**base_dp1, "rows": 4, "padded_tokens": 4},
            {**base_dp1, "rows": 4, "padded_tokens": 4},
        ]
    )
    assert dec_col_ar.accepted is False
    # Reject even when actual_rows=None via 51-bit hash
    dec_col_noar, _, _ = _sim_compact_dp2_tp2(
        [
            {
                **base_dp0,
                "rows": 4,
                "padded_tokens": 4,
                "tp_fingerprint_words": c_pair_a.tp_fingerprint_words,
                "actual_rows": None,
            },
            {
                **base_dp0,
                "rows": 4,
                "padded_tokens": 4,
                "tp_fingerprint_words": c_pair_b.tp_fingerprint_words,
                "actual_rows": None,
            },
            {**base_dp1, "rows": 4, "padded_tokens": 4, "actual_rows": None},
            {**base_dp1, "rows": 4, "padded_tokens": 4, "actual_rows": None},
        ]
    )
    assert dec_col_noar.accepted is False
    # Deterministic rejection on forged identical tp_fingerprint_words when actual_rows differs!
    dec_forged_ar, _, _ = _sim_compact_dp2_tp2(
        [
            {
                **base_dp0,
                "rows": 4,
                "padded_tokens": 4,
                "tp_fingerprint_words": c_pair_a.tp_fingerprint_words,
                "actual_rows": 3,
            },
            {
                **base_dp0,
                "rows": 4,
                "padded_tokens": 4,
                "tp_fingerprint_words": c_pair_a.tp_fingerprint_words,
                "actual_rows": 4,
            },
            {**base_dp1, "rows": 4, "padded_tokens": 4, "actual_rows": 2},
            {**base_dp1, "rows": 4, "padded_tokens": 4, "actual_rows": 2},
        ]
    )
    assert dec_forged_ar.accepted is False
    # 62-bit decode step contract rejects the 30b/31b collision pair digests too!
    d62_a = _COLLECTIVES._fold_sha256_hex_62b(c_pair_a.logical_step_id)
    d62_b = _COLLECTIVES._fold_sha256_hex_62b(c_pair_b.logical_step_id)
    assert d62_a != d62_b

    # 3. Geometry mismatch -> rejected cleanly
    dec_gm, _, _ = _sim_compact_dp2_tp2([base_dp0, base_dp0, {**base_dp1, "rows": 16, "padded_tokens": 16}, base_dp1])
    assert dec_gm.accepted is False

    # 4. CR-16: dummy role mismatch within DP0 aborts EVEN when accepted=False!
    with pytest.raises(_COLLECTIVES.MegaKernelCollectiveError, match="disagreed on dummy_run role"):
        _sim_compact_dp2_tp2([{**base_dp0, "accepted": False}, {**dummy_dp1, "accepted": False}, base_dp1, base_dp1])

    # 5. Zero-asymmetry overflow: rows=1024 (> 1023) triggers lockstep fallback to legacy int32 MAX!
    ovf_dp0 = {**base_dp0, "rows": 1024, "padded_tokens": 1024, "actual_rows": 1024}
    ovf_dp1 = {**base_dp1, "rows": 1024, "padded_tokens": 1024, "actual_rows": 1024}
    dec_ovf, ops_ovf, leg_ovf = _sim_compact_dp2_tp2(
        [ovf_dp0, ovf_dp0, ovf_dp1, ovf_dp1], max_rows=2048, max_total=8192
    )
    assert dec_ovf.accepted is True and dec_ovf.rows == 1024 and leg_ovf == 1
    assert ops_ovf[0] == (_COLLECTIVES.dist.ReduceOp.BOR, torch.int64, 5)
    assert ops_ovf[1] == (_COLLECTIVES.dist.ReduceOp.MAX, torch.int32, 45)

    # 6. M7-04 regression: protocol selection NEVER depends on scratch dtype/inference_mode!
    #    (a) compact_bor=False + int64 scratch -> MUST still execute legacy int32 MAX!
    #    (b) compact_bor=True + int32/None/inference_mode scratch -> MUST still execute BOR int64!
    proto_ops: list[Any] = []

    def _rec_proto(t, op=None, group=None):
        proto_ops.append((op, t.dtype, int(t.numel())))

    i64_dp_scratch = torch.zeros(5, dtype=torch.int64, device=dev)
    i32_dp_scratch = torch.zeros(45, dtype=torch.int32, device=dev)
    with patch.object(_COLLECTIVES.dist, "all_reduce", side_effect=_rec_proto):
        _COLLECTIVES.agree_dp_step_unified(
            is_dummy=False,
            accepted=True,
            execution_mode="full_graph",
            rows=4,
            tokens_per_req=1,
            padded_tokens=4,
            max_rows_per_source=16,
            max_total_rows=64,
            world=4,
            dp_size=2,
            tp_size=2,
            dp_rank=0,
            device=dev,
            ep_group="ep",
            tp_fingerprint_words=fp_dp0,
            scratch=i64_dp_scratch,
            compact_bor=False,
        )
        _COLLECTIVES.agree_dp_step_unified(
            is_dummy=False,
            accepted=True,
            execution_mode="full_graph",
            rows=4,
            tokens_per_req=1,
            padded_tokens=4,
            max_rows_per_source=16,
            max_total_rows=64,
            world=4,
            dp_size=2,
            tp_size=2,
            dp_rank=0,
            device=dev,
            ep_group="ep",
            tp_fingerprint_words=fp_dp0,
            scratch=i32_dp_scratch,
            compact_bor=True,
        )
        with torch.inference_mode(True):
            _COLLECTIVES.agree_dp_step_unified(
                is_dummy=False,
                accepted=True,
                execution_mode="full_graph",
                rows=4,
                tokens_per_req=1,
                padded_tokens=4,
                max_rows_per_source=16,
                max_total_rows=64,
                world=4,
                dp_size=2,
                tp_size=2,
                dp_rank=0,
                device=dev,
                ep_group="ep",
                tp_fingerprint_words=fp_dp0,
                scratch=i64_dp_scratch,
                compact_bor=True,
            )
    assert proto_ops == [
        (_COLLECTIVES.dist.ReduceOp.MAX, torch.int32, 45),
        (_COLLECTIVES.dist.ReduceOp.BOR, torch.int64, 5),
        (_COLLECTIVES.dist.ReduceOp.BOR, torch.int64, 5),
    ]

    # 7. Compact 3x int64 BOR agree_decode_step_contract (62-bit digest, mixed scratch / inference_mode safe)
    c_scratch = torch.zeros(3, dtype=torch.int64, device=dev)
    c_ops: list[Any] = []

    def _ar_contract_ok(t, op=None, group=None):
        c_ops.append((op, t.dtype, int(t.numel())))
        if op == _COLLECTIVES.dist.ReduceOp.BOR:
            assert all(0 <= int(x) < (1 << 63) for x in t.tolist())

    with patch.object(_COLLECTIVES.dist, "all_reduce", side_effect=_ar_contract_ok):
        ok_c, rows_c = _COLLECTIVES.agree_decode_step_contract(
            True, 48, "f" * 64, 64, 512, 8, dev, "g", scratch=c_scratch, compact_bor=True
        )
        # compact_bor=False with int64[3] scratch MUST keep legacy int32[35] MAX
        ok_leg, rows_leg = _COLLECTIVES.agree_decode_step_contract(
            True, 48, "f" * 64, 64, 512, 8, dev, "g", scratch=c_scratch, compact_bor=False
        )
        # compact_bor=True inside inference_mode with int32 scratch MUST stay BOR int64[3]
        with torch.inference_mode(True):
            ok_inf, rows_inf = _COLLECTIVES.agree_decode_step_contract(
                True, 48, "f" * 64, 64, 512, 8, dev, "g", scratch=torch.zeros(35, dtype=torch.int32), compact_bor=True
            )
    assert ok_c is True and rows_c == 48 and ok_leg is True and rows_leg == 48 and ok_inf is True and rows_inf == 48
    assert c_ops == [
        (_COLLECTIVES.dist.ReduceOp.BOR, torch.int64, 3),
        (_COLLECTIVES.dist.ReduceOp.MAX, torch.int32, 35),
        (_COLLECTIVES.dist.ReduceOp.BOR, torch.int64, 3),
    ]

    # Digest mismatch on char 63 -> BOR combines both 62-bit dual-rail words -> rejected!
    d0_lo, d0_hi = _COLLECTIVES._fold_sha256_hex_62b("f" * 64)
    d1_lo, d1_hi = _COLLECTIVES._fold_sha256_hex_62b("f" * 63 + "e")
    w1_other = d1_lo | (((~d1_lo) & _COLLECTIVES._CONTRACT_DIGEST_MASK) << _COLLECTIVES._CONTRACT_DIGEST_BITS)
    w2_other = d1_hi | (((~d1_hi) & _COLLECTIVES._CONTRACT_DIGEST_MASK) << _COLLECTIVES._CONTRACT_DIGEST_BITS)

    def _ar_contract_diff(t, op=None, group=None):
        t[1] = int(t[1].item()) | w1_other
        t[2] = int(t[2].item()) | w2_other

    with patch.object(_COLLECTIVES.dist, "all_reduce", side_effect=_ar_contract_diff):
        ok_d, rows_d = _COLLECTIVES.agree_decode_step_contract(
            True, 48, "f" * 64, 64, 512, 8, dev, "g", scratch=c_scratch, compact_bor=True
        )
    assert ok_d is False and rows_d == 0 and (d0_lo, d0_hi) != (d1_lo, d1_hi)


def test_m7_h1_h5_shared_mla_metadata_staging_and_preflight_dedup():
    """Verify M7 H1+H5: shared MlaMetadataGroupBuffers (1x staging, shrink/grow/dummy safe) + 1x preflight dedup."""
    dev = torch.device("cpu")
    rows = 4
    pool = _SESSION.SharedStepBufferPool(dev, control_device=dev)

    def _make_mla_layer_and_session(layer_idx: int, ordinal: int):
        kv = torch.zeros((8, 128, 512), dtype=torch.bfloat16, device=dev)
        ik = torch.zeros((8, 32, 128), dtype=torch.bfloat16, device=dev)
        it = torch.zeros((8, 4, 256), dtype=torch.float32, device=dev)
        mla_pfx = f"model.layers.{layer_idx}.self_attn.mla_attn"
        idx_pfx = f"model.layers.{layer_idx}.self_attn.indexer.k_cache"
        tail_pfx = f"model.layers.{layer_idx}.self_attn.indexer.tail_cache"
        layer = types.SimpleNamespace(
            layer_idx=layer_idx,
            num_hidden_layers=4,
            layer_kind="mla",
            _mlp_is_moe=True,
            mhc=True,
            is_mtp_layer=False,
            is_sequence_parallel=False,
            mlp=types.SimpleNamespace(enable_eplb=False),
            self_attn=types.SimpleNamespace(
                prefix=mla_pfx,
                pcp_size=1,
                dcp_size=1,
                kv_lora_rank=512,
                mla_attn=types.SimpleNamespace(mla_attn=types.SimpleNamespace(layer_name=mla_pfx, kv_cache=[kv])),
                indexer=types.SimpleNamespace(
                    head_dim=128,
                    k_cache=types.SimpleNamespace(layer_name=idx_pfx, kv_cache=[ik]),
                    tail_cache=types.SimpleNamespace(layer_name=tail_pfx, kv_cache=[it]),
                ),
            ),
        )
        cfg = _SESSION.MlaSessionConfig(
            tp_group_name="tp",
            ep_group_name="ep",
            tp_algorithm="ring",
            ep_algorithm="ring",
            ep_rank=0,
            ep_world=2,
            tp_world=2,
            compute_device=dev,
            enable_mhc=True,
        )
        sess = _SESSION.MegaKernelMlaTorchSession(
            cfg,
            layer_idx=layer_idx,
            layer_ordinal=ordinal,
            static_weights={},
            buffer_pool=pool,
            op=None,
            prepare_fn=None,
        )
        backend = types.SimpleNamespace(
            session=sess,
            validate_static_once=lambda _l: None,
            forward_layer_graph=lambda *a, **k: None,
        )
        return layer, backend, mla_pfx, idx_pfx, tail_pfx

    l0, b0, m0, i0, t0 = _make_mla_layer_and_session(0, 0)
    l1, b1, m1, i1, t1 = _make_mla_layer_and_session(1, 1)

    def _make_runtime_meta(n: int, ring_cap: int = 4, val_base: int = 10):
        bt = torch.arange(n * 4, dtype=torch.int32, device=dev).reshape(n, 4) + val_base
        sm = torch.arange(n, dtype=torch.int64, device=dev) + val_base
        sl = torch.full((n,), 128 + val_base, dtype=torch.int32, device=dev)
        pos = torch.full((n,), 127 + val_base, dtype=torch.int32, device=dev)
        ibt = torch.arange(n * 2, dtype=torch.int32, device=dev).reshape(n, 2) + val_base
        ism = torch.arange(n, dtype=torch.int64, device=dev) + 100 + val_base
        tsm = torch.arange(n, dtype=torch.int64, device=dev) + 200 + val_base
        tbt = (torch.arange(n, dtype=torch.int32, device=dev) + val_base).unsqueeze(1)
        mm = types.SimpleNamespace(
            num_prefills=0,
            num_spec_decodes=0,
            max_query_len=1,
            pcp_context=None,
            dcp_context=None,
            uses_pcp_sharded_layout=False,
            pcp_has_global_prefill=False,
            pcp_hidden_restore_indices=None,
            skip_topk=False,
            index_share_for_mtp_iteration=False,
            num_actual_tokens=n,
            num_decodes=n,
            num_decode_tokens=n,
            slot_mapping=sm,
            decode=types.SimpleNamespace(block_table=bt, seq_lens=sl, slot_mapping=sm),
        )
        im = types.SimpleNamespace(
            indexer_row_shard=None,
            write_metadata=None,
            skip_topk=False,
            index_share_for_mtp_iteration=False,
            block_table=ibt,
            slot_mapping=ism,
            positions=pos,
        )
        tm = types.SimpleNamespace(block_table=tbt, slot_mapping=tsm, block_size=ring_cap)
        return mm, im, tm, pos

    mm4, im4, tm4, pos4 = _make_runtime_meta(4, ring_cap=4, val_base=10)
    attn_metadata = {m0: mm4, m1: mm4, i0: im4, i1: im4, t0: tm4, t1: tm4}
    runner = types.SimpleNamespace(
        vllm_config=types.SimpleNamespace(
            model_config=types.SimpleNamespace(max_model_len=131072),
            cache_config=types.SimpleNamespace(block_size=128),
        ),
        kv_cache_config=types.SimpleNamespace(
            kv_cache_groups=[
                types.SimpleNamespace(layer_names=[m0, m1]),
                types.SimpleNamespace(layer_names=[i0, i1]),
                types.SimpleNamespace(layer_names=[t0, t1]),
            ]
        ),
        model_state=types.SimpleNamespace(attn_metadata=attn_metadata),
        input_buffers=types.SimpleNamespace(positions=pos4),
    )
    ctrl = _GRAPH.MegaKernelGraphController(
        runner=runner,
        gate=types.SimpleNamespace(),
        coordinator=None,
        pool=pool,
        layer_entries=[(l0, b0), (l1, b1)],
        abi=types.SimpleNamespace(max_rows_per_source=16, max_total_rows=64),
        world=2,
        control_device=dev,
        control_group="ctrl",
        dp_size=1,
        manager_cls=type("_MgrH1", (), {"capture": lambda *a: None, "run_fullgraph": lambda *a: None}),
        direct_live_ssm=True,
        fast_full_graph_replay=True,
    )

    class _DescH1:
        cg_mode = types.SimpleNamespace(name="FULL")
        num_reqs = rows
        num_tokens = rows
        uniform_token_count = 1
        num_ubatches = 1
        num_active_loras = 0

    desc = _DescH1()
    with (
        patch.dict(sys.modules, _pkg_stubs(_MODS)),
        patch.object(_GRAPH.dist, "all_reduce", lambda t, op=None, group=None: None),
        patch.object(_COLLECTIVES.dist, "all_reduce", lambda t, op=None, group=None: None),
    ):
        plan = ctrl.prepare_capture_plan(desc, types.SimpleNamespace(npu_stream=0))
    assert plan is not None
    bind0, bind1 = plan.layer_bindings[0], plan.layer_bindings[1]
    assert bind0.shared_meta_bufs is not None and bind0.shared_meta_bufs is bind1.shared_meta_bufs
    assert bind0.block_table_buf is bind1.block_table_buf
    assert bind0.slot_mapping_buf is bind1.slot_mapping_buf
    assert bind0.row_valid_buf is bind1.row_valid_buf

    # H5: Preflight dedup calls extract_mla_step_metadata ONCE for 2 layers in same group!
    orig_extract = _GRAPH.extract_mla_step_metadata
    extract_calls = [0]

    def _counting_extract(*a, **k):
        extract_calls[0] += 1
        return orig_extract(*a, **k)

    with patch.object(_GRAPH, "extract_mla_step_metadata", side_effect=_counting_extract):
        decoded_4 = ctrl._preflight_mla_layers(plan, attn_metadata, pos4, actual_rows=4)
    assert extract_calls[0] == 1 and len(decoded_4) == 2

    # H1: _stage_replay_buffers calls stage_step_metadata ONCE (not 2x!) and tracks shrink/grow/dummy!
    stage_calls = [0]
    orig_stage0 = b0.session.stage_step_metadata
    orig_stage1 = b1.session.stage_step_metadata

    def _wrap_stage(fn):
        def _inner(*a, **k):
            stage_calls[0] += 1
            return fn(*a, **k)

        return _inner

    b0.session.stage_step_metadata = _wrap_stage(orig_stage0)
    b1.session.stage_step_metadata = _wrap_stage(orig_stage1)

    # Active=4
    ctrl._stage_replay_buffers(plan, decoded_4, force_status_reset=False, skip_stream_sync=True)
    assert stage_calls[0] == 1
    assert bind0.row_valid_buf.tolist() == [1, 1, 1, 1]
    assert bind0.slot_mapping_buf.tolist() == [10, 11, 12, 13]
    assert bind0.idx_tail_block_table_buf[:, 1].tolist() == [4, 4, 4, 4]

    # Shrink 4 -> 2: padding rows [2:4] MUST be reset to row_valid=0, slot=-1, seq_len=0, tail_bt=-1!
    mm2, im2, tm2, pos2 = _make_runtime_meta(2, ring_cap=4, val_base=50)
    attn_metadata_2 = {m0: mm2, m1: mm2, i0: im2, i1: im2, t0: tm2, t1: tm2}
    decoded_2 = ctrl._preflight_mla_layers(plan, attn_metadata_2, pos2, actual_rows=2)
    ctrl._stage_replay_buffers(plan, decoded_2, force_status_reset=False, skip_stream_sync=True)
    assert stage_calls[0] == 2
    assert bind0.row_valid_buf.tolist() == [1, 1, 0, 0]
    assert bind0.slot_mapping_buf.tolist() == [50, 51, -1, -1]
    assert bind0.seq_lens_buf.tolist() == [178, 178, 0, 0]
    assert bind0.idx_slot_mapping_buf.tolist() == [150, 151, -1, -1]
    assert bind0.idx_tail_slot_mapping_buf.tolist() == [250, 251, -1, -1]
    assert bind0.idx_tail_block_table_buf[:2, 1].tolist() == [4, 4]
    assert bind0.idx_tail_block_table_buf[2:, 1].tolist() == [-1, -1]

    # Grow 2 -> 3 with ring_cap=4: row 2 MUST get row_valid=1 and refilled ring_cap=4!
    mm3, im3, tm3, pos3 = _make_runtime_meta(3, ring_cap=4, val_base=70)
    attn_metadata_3 = {m0: mm3, m1: mm3, i0: im3, i1: im3, t0: tm3, t1: tm3}
    decoded_3 = ctrl._preflight_mla_layers(plan, attn_metadata_3, pos3, actual_rows=3)
    ctrl._stage_replay_buffers(plan, decoded_3, force_status_reset=False, skip_stream_sync=True)
    assert stage_calls[0] == 3
    assert bind0.row_valid_buf.tolist() == [1, 1, 1, 0]
    assert bind0.slot_mapping_buf.tolist() == [70, 71, 72, -1]
    assert bind0.idx_tail_block_table_buf[:3, 1].tolist() == [4, 4, 4]
    assert bind0.idx_tail_block_table_buf[3:, 1].tolist() == [-1]

    # MLA-C07 fail-closed: ring_cap=3 (< index_kpool=4) MUST be rejected before staging!
    mm_bad_cap, im_bad_cap, tm_bad_cap, pos_bad_cap = _make_runtime_meta(2, ring_cap=3, val_base=80)
    bad_cap_meta = {m0: mm_bad_cap, m1: mm_bad_cap, i0: im_bad_cap, i1: im_bad_cap, t0: tm_bad_cap, t1: tm_bad_cap}
    with pytest.raises(_GRAPH.UnsupportedDecode, match="tail_ring_cap=3"):
        ctrl._preflight_mla_layers(plan, bad_cap_meta, pos_bad_cap, actual_rows=2)

    # Dummy reset (actual_rows=0) resets shared buffer & incremental state cleanly!
    ctrl._stage_replay_buffers(plan, [], force_status_reset=False, skip_stream_sync=True)
    assert bind0.row_valid_buf.tolist() == [0, 0, 0, 0]
    assert bind0.slot_mapping_buf.tolist() == [-1, -1, -1, -1]
    assert bind0.shared_meta_bufs.last_active_rows == 0 and bind0.shared_meta_bufs.last_ring_cap == -1

    # H5 Fail-closed #1: Divergent runtime metadata on layer 1 while sharing buffers -> UnsupportedDecode!
    mm4_div, im4_div, tm4_div, pos4_div = _make_runtime_meta(4, ring_cap=4, val_base=99)
    div_meta = {m0: mm4, m1: mm4_div, i0: im4, i1: im4_div, t0: tm4, t1: tm4_div}
    with pytest.raises(_GRAPH.UnsupportedDecode, match="differing runtime metadata"):
        ctrl._preflight_mla_layers(plan, div_meta, pos4, actual_rows=4)

    # H5 Fail-closed #2: Live kv_cache pointer change on non-rep layer 1 STILL caught under O(1) dedup!
    orig_l1_kv = l1.self_attn.mla_attn.mla_attn.kv_cache
    l1.self_attn.mla_attn.mla_attn.kv_cache = [torch.zeros((8, 128, 512), dtype=torch.bfloat16, device=dev)]
    with pytest.raises(_GRAPH.UnsupportedDecode, match="pointer changed"):
        ctrl._preflight_mla_layers(plan, attn_metadata, pos4, actual_rows=4)
    l1.self_attn.mla_attn.mla_attn.kv_cache = orig_l1_kv

    # M7-03 regression: 5 consecutive release_plans() + recapture cycles MUST reuse MlaMetadataGroupBuffers,
    # keep session._bindings == 1, NOT exhaust _mla_status_slab, and keep _has_unified_async_status_slabs == True!
    first_shared_bufs = bind0.shared_meta_bufs
    assert len(b0.session._bindings) == 1 and len(b1.session._bindings) == 1
    assert plan.bucket._mla_status_slab_used == 2
    assert ctrl._has_unified_async_status_slabs(plan) is True
    for cycle in range(5):
        ctrl.release_plans()
        with (
            patch.dict(sys.modules, _pkg_stubs(_MODS)),
            patch.object(_GRAPH.dist, "all_reduce", lambda t, op=None, group=None: None),
            patch.object(_COLLECTIVES.dist, "all_reduce", lambda t, op=None, group=None: None),
        ):
            recap_plan = ctrl.prepare_capture_plan(desc, types.SimpleNamespace(npu_stream=0))
        assert recap_plan is not None, f"cycle {cycle} recapture failed"
        rb0, rb1 = recap_plan.layer_bindings[0], recap_plan.layer_bindings[1]
        assert rb0.shared_meta_bufs is first_shared_bufs and rb1.shared_meta_bufs is first_shared_bufs
        assert len(b0.session._bindings) == 1 and len(b1.session._bindings) == 1
        assert recap_plan.bucket._mla_status_slab_used == 2
        assert ctrl._has_unified_async_status_slabs(recap_plan) is True
        assert rb0.row_valid_buf.tolist() == [0, 0, 0, 0]
        assert first_shared_bufs.last_active_rows == 0


def test_m7_h4_dp1_mla_zero_d2h_preflight_and_h6_ring4_event_reuse():
    """Verify M7 H4 (DP1+TP8 MLA zero-D2H preflight + REG-01), H6 (4-slot Event reuse), and H7 (fast arg extract)."""
    dev = torch.device("cpu")
    conv_live = torch.zeros((8, 3, 2 * 384), dtype=torch.bfloat16, device=dev)
    rec_live = torch.zeros((8, 2, 128, 128), dtype=torch.float32, device=dev)
    qsl = torch.arange(5, dtype=torch.int32, device=dev)
    slots = torch.arange(4, dtype=torch.int64, device=dev)
    kda_layer = types.SimpleNamespace(
        layer_idx=0,
        num_hidden_layers=2,
        layer_kind="kda",
        _mlp_is_moe=True,
        mhc=True,
        is_mtp_layer=False,
        is_sequence_parallel=False,
        mlp=types.SimpleNamespace(enable_eplb=False),
        self_attn=types.SimpleNamespace(
            prefix="layers.0.self_attn",
            local_num_heads=2,
            pcp_size=1,
            projection_tp=None,
            use_recoverssm=False,
            kv_cache=[conv_live, rec_live],
            _conv_state_dim_first=False,
        ),
    )
    kv = torch.zeros((8, 128, 512), dtype=torch.bfloat16, device=dev)
    ik = torch.zeros((8, 32, 128), dtype=torch.bfloat16, device=dev)
    it = torch.zeros((8, 4, 256), dtype=torch.float32, device=dev)
    mla_layer = types.SimpleNamespace(
        layer_idx=1,
        num_hidden_layers=2,
        layer_kind="mla",
        self_attn=types.SimpleNamespace(
            prefix="layers.1.mla",
            pcp_size=1,
            dcp_size=1,
            kv_lora_rank=512,
            mla_attn=types.SimpleNamespace(mla_attn=types.SimpleNamespace(layer_name="layers.1.mla", kv_cache=[kv])),
            indexer=types.SimpleNamespace(
                head_dim=128,
                k_cache=types.SimpleNamespace(layer_name="layers.1.idx", kv_cache=[ik]),
                tail_cache=types.SimpleNamespace(layer_name="layers.1.tail", kv_cache=[it]),
            ),
        ),
    )
    pos = torch.arange(4, dtype=torch.int32, device=dev)
    bt = torch.zeros((4, 4), dtype=torch.int32, device=dev)
    sm = torch.arange(4, dtype=torch.int64, device=dev)
    sl = torch.full((4,), 64, dtype=torch.int32, device=dev)
    tbt = torch.arange(4, dtype=torch.int32, device=dev).unsqueeze(1)
    attn_metadata = {
        "layers.0.self_attn": types.SimpleNamespace(
            pcp_context=None,
            num_prefills=0,
            num_spec_decodes=0,
            num_decodes=4,
            num_actual_tokens=4,
            num_decode_tokens=4,
            non_spec_query_start_loc=qsl,
            non_spec_state_indices_tensor=slots,
            non_spec_decode_metadata=types.SimpleNamespace(
                causal_conv1d=types.SimpleNamespace(cache_indices=slots),
            ),
        ),
        "layers.1.mla": types.SimpleNamespace(
            num_prefills=0,
            num_spec_decodes=0,
            max_query_len=1,
            pcp_context=None,
            dcp_context=None,
            uses_pcp_sharded_layout=False,
            pcp_has_global_prefill=False,
            pcp_hidden_restore_indices=None,
            skip_topk=False,
            index_share_for_mtp_iteration=False,
            num_actual_tokens=4,
            num_decodes=4,
            num_decode_tokens=4,
            slot_mapping=sm,
            decode=types.SimpleNamespace(block_table=bt, seq_lens=sl, slot_mapping=sm),
        ),
        "layers.1.idx": types.SimpleNamespace(
            indexer_row_shard=None,
            write_metadata=None,
            skip_topk=False,
            index_share_for_mtp_iteration=False,
            block_table=bt,
            slot_mapping=sm,
            positions=pos,
        ),
        "layers.1.tail": types.SimpleNamespace(block_table=tbt, slot_mapping=sm, block_size=4),
    }
    mla_binding = types.SimpleNamespace(
        block_table_buf=torch.zeros((4, 16), dtype=torch.int32),
        idx_block_table_buf=torch.zeros((4, 16), dtype=torch.int32),
        idx_tail_block_table_buf=torch.zeros((4, 2), dtype=torch.int32),
        tail_ring_cap=4,
        shared_meta_bufs=None,
    )
    kda_backend = types.SimpleNamespace(validate_static_once=lambda _l: None)
    mla_backend = types.SimpleNamespace(validate_static_once=lambda _l: None)
    plan = _GRAPH.FullGraphPlan(
        desc="d_dp1_mla",
        padded_rows=4,
        tokens_per_req=1,
        padded_tokens=4,
        stream_ptr=0,
        bucket_key=(4, 0),
        bucket=types.SimpleNamespace(set_active_rows=lambda n: None),
        layer_bindings={0: types.SimpleNamespace(), 1: mla_binding},
        conv_slots_i64=torch.zeros(4, dtype=torch.int64),
        rec_init_slots_i64=torch.zeros(4, dtype=torch.int64),
        conv_offsets_i64=None,
        spec_rec_slots_i64=None,
        layer_slot_groups={0: ("kv_group", 0)},
        slot_groups={},
        status_slab_view=torch.zeros(8, dtype=torch.int32),
        mla_status_slab_view=torch.zeros(8, dtype=torch.int32),
        direct_live_ssm=True,
        verified_once=True,
        active_preflight_verified_once=True,
        group_rep_layers=[(kda_layer, kda_backend)],
        mla_layers=[(mla_layer, mla_backend)],
        rep_live_ptrs={0: (int(conv_live.data_ptr()), int(rec_live.data_ptr()))},
        mla_live_ptrs={1: (int(kv.data_ptr()), int(ik.data_ptr()), int(it.data_ptr()))},
    )
    gate = types.SimpleNamespace(
        is_pure_decode=lambda: True,
        execution_mode=lambda: "full_graph",
        current_step_actual_rows=lambda: 4,
        current_step_rows=lambda: 4,
        current_step_tokens_per_req=lambda: 1,
        current_step_reason=lambda: "pure_decode:full_graph",
        current_step_cache=lambda: {},
        current_step_batch=lambda: types.SimpleNamespace(positions=pos),
    )
    runner = types.SimpleNamespace(
        model_state=types.SimpleNamespace(attn_metadata=attn_metadata),
        input_buffers=types.SimpleNamespace(positions=pos),
    )
    pool = types.SimpleNamespace(
        device=dev,
        get_preflight_scratch=lambda: torch.zeros(1, dtype=torch.int32),
        get_agree_scratch=lambda: torch.zeros(1, dtype=torch.int32),
        _mark_sessions_failed=lambda: None,
    )
    ctrl = _GRAPH.MegaKernelGraphController(
        runner=runner,
        gate=gate,
        coordinator=None,
        pool=pool,
        layer_entries=[(kda_layer, kda_backend), (mla_layer, mla_backend)],
        abi=types.SimpleNamespace(max_rows_per_source=16, max_total_rows=128),
        world=8,
        control_device=dev,
        control_group="ctrl",
        dp_size=1,
        manager_cls=type("_MgrH4", (), {"capture": lambda *a: None, "run_fullgraph": lambda *a: None}),
        direct_live_ssm=True,
        fast_full_graph_replay=True,
        dp_async_status_check=True,
    )
    ctrl._plans["d_dp1_mla"] = plan
    # REG-01 preserved: multi-rank MLA keeps is_verified_fast_replay False!
    assert ctrl.is_verified_fast_replay("d_dp1_mla") is False
    # H4 Option A: steady-state DP1+TP8 MLA uses zero-D2H preflight (0 host_checks!) while still coordinating!
    coord_calls = [0]
    host_check_calls = [0]

    def _coord(*a, **k):
        coord_calls[0] += 1
        return True

    def _host_chk(*a, **k):
        host_check_calls[0] += 1

    with (
        patch.object(_GRAPH, "coordinate_layer_preflight", side_effect=_coord),
        patch.object(_GRAPH, "validate_batched_non_spec_host_checks", side_effect=_host_chk),
    ):
        acc, first_dec, decoded, err = ctrl._preflight_replay(plan)
    assert acc is True and err is None and first_dec is not None and len(decoded) == 2
    assert coord_calls[0] == 1 and host_check_calls[0] == 0

    # H6: 4-slot async status ring reuses pre-allocated Event instances across 10 steps!
    assert ctrl._async_status_ring_size == 4
    created_events = [0]

    class _ReusableEvent:
        def __init__(self, enable_timing=False):
            del enable_timing
            created_events[0] += 1
            self.recorded = 0

        def record(self, stream):
            del stream
            self.recorded += 1

        def query(self):
            return True

        def synchronize(self):
            return None

    ctrl_dev = _GRAPH.MegaKernelGraphController(
        runner=runner,
        gate=gate,
        coordinator=None,
        pool=types.SimpleNamespace(device=torch.device("meta"), _mark_sessions_failed=lambda: None),
        layer_entries=[(kda_layer, kda_backend), (mla_layer, mla_backend)],
        abi=types.SimpleNamespace(max_rows_per_source=16, max_total_rows=128),
        world=16,
        control_device=dev,
        control_group="ctrl",
        dp_size=2,
        manager_cls=type("_MgrH6", (), {"capture": lambda *a: None, "run_fullgraph": lambda *a: None}),
        direct_live_ssm=True,
        fast_full_graph_replay=True,
        dp_async_status_check=True,
    )
    ctrl_dev._async_status_hosts = [torch.zeros(1, dtype=torch.int32) for _ in range(4)]
    with (
        patch.object(_GRAPH, "_current_stream", return_value=object()),
        patch.object(torch, "npu", types.SimpleNamespace(Event=_ReusableEvent), create=True),
    ):
        for _ in range(10):
            ctrl_dev._enqueue_async_status_check(plan)
            assert ctrl_dev._poll_async_status_ring(reserve_next=False) is None
    assert created_events[0] == 4, f"expected 4 pooled events across 10 steps, got {created_events[0]}"
    # Non-zero status detected by torch.any(slab) (without != 0 bool allocation)
    plan.mla_status_slab_view[2] = -7
    with (
        patch.object(_GRAPH, "_current_stream", return_value=object()),
        patch.object(torch, "npu", types.SimpleNamespace(Event=_ReusableEvent), create=True),
    ):
        ctrl_dev._enqueue_async_status_check(plan)
        err_nz = ctrl_dev._poll_async_status_ring(reserve_next=False)
    assert isinstance(err_nz, _COLLECTIVES.MegaKernelCollectiveError)

    # H7 / M7-05: V2SchedulerEvidence fast arg extractor matches Signature.bind for ALL invalid calls
    # (unknown kwarg, too many positional args, duplicate pos+kw on tracked/untracked params, missing required)
    # BEFORE acquiring _execute_lock or entering the wrapped body!
    body_calls = [0]

    class _FastArgRunner:
        def execute_model(self, scheduler_output, intermediate_tensors=None, dummy_run=False, is_profile=False):
            body_calls[0] += 1
            return (scheduler_output, intermediate_tensors, dummy_run, is_profile)

        def prepare_inputs(self, scheduler_output, batch_req_state, batch_desc, extra_req):
            body_calls[0] += 1
            return (scheduler_output, batch_req_state, batch_desc, extra_req)

    gate_h7 = _SCHED.V2SchedulerEvidence(_FastArgRunner, capture_guard=lambda: True)
    gate_h7.install()
    try:
        r7 = _FastArgRunner()
        so7 = types.SimpleNamespace(total_num_scheduled_tokens=0, num_scheduled_tokens={})
        assert r7.execute_model(so7, dummy_run=True) == (so7, None, True, False)
        assert body_calls[0] == 1
        # Duplicate pos+kw on tracked param
        with pytest.raises(TypeError):
            r7.execute_model(so7, scheduler_output=so7)
        # Unknown kwarg
        with pytest.raises(TypeError):
            r7.execute_model(so7, unknown_kwarg=123)
        # Too many positional args
        with pytest.raises(TypeError):
            r7.execute_model(so7, None, False, False, "extra")
        # Duplicate pos+kw on UNTRACKED param (intermediate_tensors)
        with pytest.raises(TypeError):
            r7.execute_model(so7, "it_pos", intermediate_tensors="it_kw")
        assert body_calls[0] == 1 and not gate_h7._execute_lock.locked()
    finally:
        gate_h7.uninstall()


def test_m8_p3_all_dp_ranks_dummy_cleanup_logs_debug_without_suppressing_real_warning():
    """Verify all-DP-dummy cleanup tags all_dp_ranks_dummy, logs at DEBUG, and preserves WARNING for real fallbacks."""

    # 1. Scheduler tags all_dp_ranks_dummy when any_dummy=True & any_active=False,
    #    and preserves dp_rank_dummy_run when any_dummy=True & any_active=True!
    class _DummyVoteRunner:
        def __init__(self, decision_box: list[Any]):
            self.decision_box = decision_box
            self.observed_reasons: list[str] = []
            self.vllm_config = types.SimpleNamespace(
                model_config=types.SimpleNamespace(enforce_eager=False),
                compilation_config=types.SimpleNamespace(cudagraph_mode=types.SimpleNamespace(name="FULL_DECODE_ONLY")),
                speculative_config=None,
            )

        def execute_model(self, scheduler_output, dummy_run=False, is_profile=False):
            del scheduler_output, dummy_run, is_profile
            desc = types.SimpleNamespace(
                cg_mode=types.SimpleNamespace(name="FULL"),
                num_reqs=4,
                num_tokens=4,
                uniform_token_count=1,
            )
            self.dispatch_cg_and_sync_dp(desc)
            self._gate.resolve_dp_step_if_needed(desc=desc)
            self.observed_reasons.append(self._gate.current_step_reason())
            return None

        def prepare_inputs(self, scheduler_output, batch_req_state, batch_desc):
            return None

        def dispatch_cg_and_sync_dp(self, desc):
            return desc

    dec_box: list[Any] = []
    runner_v = _DummyVoteRunner(dec_box)
    gate_v = _SCHED.V2SchedulerEvidence(_DummyVoteRunner, capture_guard=lambda: True)
    runner_v._gate = gate_v
    gate_v.install()
    gate_v.set_dp_unified_agreement(lambda **kw: dec_box[0], tp_size=8)
    gate_v.attach_dp_step_hooks(runner_v)
    try:
        so_empty = types.SimpleNamespace(total_num_scheduled_tokens=0, num_scheduled_tokens={})
        dec_box[:] = [_COLLECTIVES.DpUnifiedStepDecision(False, 0, True, False, False, True)]
        runner_v.execute_model(so_empty, dummy_run=True)
        dec_box[:] = [_COLLECTIVES.DpUnifiedStepDecision(False, 0, True, True, False, True)]
        runner_v.execute_model(so_empty, dummy_run=True)
        assert runner_v.observed_reasons == ["all_dp_ranks_dummy", "dp_rank_dummy_run"]
    finally:
        gate_v.uninstall()

    # 2. _run_eager_fallback logs DEBUG (0 WARNING logs) on all_dp_ranks_dummy without consuming group_fallback,
    #    so a later genuine fallback (dp_rank_dummy_run) STILL emits WARNING once!
    dev = torch.device("cpu")
    layer0 = types.SimpleNamespace(layer_idx=0, _megakernel_stats={"hits": 0, "nondecode": 0, "group_fallback": 0})
    step_reason_box = ["all_dp_ranks_dummy"]
    gate_g = types.SimpleNamespace(
        current_step_reason=lambda: step_reason_box[0],
        force_step_fallback=lambda _r: None,
        current_step_batch=lambda: None,
        is_local_dummy=lambda: True,
        current_dummy_batch=lambda: types.SimpleNamespace(is_padding=None),
        consume_dp_fallback_prepared_inputs=lambda _d, _is_d: None,
    )
    runner_g = types.SimpleNamespace(
        vllm_config=types.SimpleNamespace(),
        dp_size=2,
        max_num_reqs=4,
        uses_inputs_embeds=False,
        is_first_pp_rank=True,
        model=lambda **kw: torch.zeros((4, 16), dtype=torch.bfloat16),
        model_state=types.SimpleNamespace(
            attn_metadata={},
            device_metadata=None,
            prepare_dummy_inputs=lambda n_reqs, n_toks: {},
        ),
        input_buffers=types.SimpleNamespace(
            input_ids=torch.zeros(4, dtype=torch.int32),
            positions=torch.zeros(4, dtype=torch.int32),
        ),
    )
    ctrl_g = _GRAPH.MegaKernelGraphController(
        runner=runner_g,
        gate=gate_g,
        coordinator=None,
        pool=types.SimpleNamespace(device=dev),
        layer_entries=[(layer0, types.SimpleNamespace())],
        abi=types.SimpleNamespace(max_rows_per_source=16, max_total_rows=64),
        world=16,
        control_device=dev,
        control_group="ctrl",
        dp_size=2,
        manager_cls=type("_MgrP3", (), {"capture": lambda *a: None, "run_fullgraph": lambda *a: None}),
    )
    mgr_g = types.SimpleNamespace(use_aux_hidden_state_outputs=False)
    desc_g = types.SimpleNamespace(num_tokens=4, num_reqs=4, num_active_loras=0)
    warn_msgs: list[str] = []
    debug_msgs: list[str] = []
    with (
        patch.object(_GRAPH.logger, "warning", side_effect=lambda msg, *a: warn_msgs.append(msg % a)),
        patch.object(_GRAPH.logger, "debug", side_effect=lambda msg, *a: debug_msgs.append(msg % a)),
    ):
        ctrl_g._run_eager_fallback(mgr_g, desc_g, local_reason=None)
        ctrl_g._run_eager_fallback(mgr_g, desc_g, local_reason=None)
        assert len(warn_msgs) == 0 and len(debug_msgs) == 1
        assert layer0._megakernel_stats["all_dp_dummy_cleanup"] == 2
        assert layer0._megakernel_stats["group_fallback"] == 0
        # Subsequent genuine mid-decode fallback MUST still emit WARNING!
        step_reason_box[0] = "dp_rank_dummy_run"
        ctrl_g._run_eager_fallback(mgr_g, desc_g, local_reason=None)
        assert len(warn_msgs) == 1 and "step_reason=dp_rank_dummy_run" in warn_msgs[0]
        assert layer0._megakernel_stats["group_fallback"] == 1
