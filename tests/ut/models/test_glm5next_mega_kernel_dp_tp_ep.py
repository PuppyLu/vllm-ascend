# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Unit and multi-process Gloo tests for generic DP x TP = EP MegaKernel adaptation."""

from __future__ import annotations

import hashlib
import importlib
import importlib.util
import json
import subprocess
import sys
import types
from pathlib import Path
from unittest.mock import patch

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


def _run_bootstrap_simulation(
    tmp_path: Path,
    *,
    world: int,
    tp_size: int,
    rank: int,
    enable_mla: bool = False,
    enable_mtp: bool = False,
    cudagraph_mode_name: str = "FULL_DECODE_ONLY",
    enforce_eager: bool = False,
    fast_full_graph_replay: bool = True,
    bench_layer: int | None = None,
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
    mla_layer = types.SimpleNamespace(layer_idx=3)
    mapped_w = _MODS["mega_kernel_weights"].map_static_weights(
        kda_layer, ep_rank=rank, ep_world=world, allow_nz=False, expert_postprocessed=True
    )
    exp_digests = ["0" * 64] * world
    exp_digests[rank] = _ABI.expert_bank_digest(mapped_w)
    head_digests = ["1" * 64] * tp_size
    head_digests[tp_rank] = _ABI.tensor_sha256(
        [(n, mapped_w[n]) for n in _ABI.MODEL_FIELDS if n in _ABI.HEAD_FIELDS and mapped_w.get(n) is not None]
    ).hex()
    shared_digests = ["2" * 64] * tp_size
    shared_digests[tp_rank] = _ABI.tensor_sha256(
        [(n, mapped_w[n]) for n in _ABI.MODEL_FIELDS if n in _ABI.SHARED_FIELDS and mapped_w.get(n) is not None]
    ).hex()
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

    def _all_gather_object(out_list, obj, group=None):
        del group
        if isinstance(obj, dict) and {"rank", "error", "topo"}.issubset(obj):
            for r in range(world):
                out_list[r] = {
                    "rank": r,
                    "error": None,
                    "topo": (dp_size, tp_size, r // tp_size, r % tp_size, tp_partition),
                }
        elif isinstance(obj, tuple) and len(obj) == 2 and isinstance(obj[0], str) and obj[0].startswith("hccl_tp_"):
            for r in range(world):
                out_list[r] = (f"hccl_tp_{r // tp_size}", obj[1])
        else:
            for r in range(world):
                out_list[r] = obj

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
            patch.object(_BOOTSTRAP.dist, "all_reduce", side_effect=_all_reduce),
            patch.object(_BOOTSTRAP, "agree_or_abort", lambda *a, **k: None),
            patch.object(_BOOTSTRAP, "digest_agreement", lambda *a, **k: None),
            patch.object(_BOOTSTRAP, "HcclDomainInspector", _FakeInspector),
            patch.object(_BOOTSTRAP, "load_torch_mc2_extension", return_value=(lambda *a, **k: None, None)),
            patch.object(_BOOTSTRAP, "_layer_list", return_value=[kda_layer]),
            patch.object(_BOOTSTRAP, "_mla_layer_list", return_value=[mla_layer]),
            patch.object(_BOOTSTRAP, "_mtp_block_list", return_value=[]),
        ):
            ids = _BOOTSTRAP.bootstrap(runner, str(cfg_file))
            gate = _BOOTSTRAP._gate
            return ids, runner, created_groups, gate
    finally:
        ctrl = getattr(runner, "_megakernel_graph_controller", None)
        if ctrl is not None:
            ctrl.close()
        _BOOTSTRAP.uninstall_runner_hooks()


def test_bootstrap_dp2_tp8_ep16_and_mla_isolation(tmp_path: Path):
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
    # MLA/MTP skipped cleanly under DP=2; KDA layer 0 active
    assert ids == [0]
    assert len(runner._megakernel_sessions) == 1
    sess = runner._megakernel_sessions[0]
    assert sess.stage_limit == 28
    assert sess.protocol == _ABI.NATIVE_SHARED_PROTOCOL
    assert sess.config.shared_tp_sharded is True
    assert sess.config.native_shared is True
    assert sess.config.propagation_rounds == _COLLECTIVES.admission_control(1, 8, True)
    assert sess.config.local_head_range == (6, 8)  # 16 heads / 8 TP = 2 heads/rank, tp_rank=3 -> [6, 8)
    assert sess.config.ep_rank == 11
    # Communicator group creation order: control (gloo), 2 tp_control (gloo), 2 tp (hccl), 1 ep (hccl)
    assert created_groups == [
        ("gloo", list(range(16))),
        ("gloo", list(range(0, 8))),
        ("gloo", list(range(8, 16))),
        ("hccl", list(range(0, 8))),
        ("hccl", list(range(8, 16))),
        ("hccl", list(range(16))),
    ]
    # Graph controller retains per-step Gloo agreement under DP > 1
    ctrl = runner._megakernel_graph_controller
    assert ctrl is not None and ctrl.dp_size == 2
    assert gate._steady_state_predicate is None
    assert gate._skip_non_decode_predicate is None
    assert gate._dp_execute_gate is not None
    assert ctrl.is_verified_fast_replay(types.SimpleNamespace(cg_mode=types.SimpleNamespace(name="FULL"))) is False
    assert (
        ctrl.can_skip_non_decode_step_agreement(types.SimpleNamespace(cg_mode=types.SimpleNamespace(name="NONE")))
        is False
    )

    # Targeting an MLA layer for single-layer benchmark under DP=2 must be rejected cleanly
    with pytest.raises(ValueError, match="invalid single-layer benchmark config"):
        _run_bootstrap_simulation(
            tmp_path,
            world=16,
            tp_size=8,
            rank=11,
            enable_mla=True,
            cudagraph_mode_name="NONE",
            enforce_eager=True,
            bench_layer=3,
        )


def test_bootstrap_dp2_tp1_ep2_uses_stage25_padding_protocol(tmp_path: Path):
    ids, runner, created_groups, gate = _run_bootstrap_simulation(
        tmp_path,
        world=2,
        tp_size=1,
        rank=1,  # dp_rank=1, tp_rank=0
        cudagraph_mode_name="NONE",
        enforce_eager=True,
        fast_full_graph_replay=False,
    )
    assert ids == [0]
    sess = runner._megakernel_sessions[0]
    assert sess.stage_limit == 25
    assert sess.protocol == _ABI.PADDING_PROTOCOL
    assert sess.config.shared_tp_sharded is False
    assert sess.config.native_shared is False
    assert sess.config.propagation_rounds == _COLLECTIVES.admission_control(1, 1, True)
    assert sess.config.local_head_range == (0, 16)
    assert sess.config.ep_rank == 1
    assert gate._dp_execute_gate is not None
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

        def prepare_inputs(self, scheduler_output, batch_req_state, batch_desc):
            return None

    gate = types.SimpleNamespace(
        set_step_agreement=lambda fn: None,
        set_dp_execute_gate=lambda fn: None,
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


def test_dp_execute_gate_skips_zero_token_cleanup_and_releases_lock_on_error():
    scheduler = _MODS["mega_kernel_scheduler"]

    class _Runner:
        def __init__(self):
            self.gate = None
            self.observed_reasons: list[str] = []

        def prepare_inputs(self, scheduler_output, batch_req_state, batch_desc):
            return types.SimpleNamespace(num_reqs=1)

        def execute_model(self, scheduler_output, intermediate_tensors=None, dummy_run=False, is_profile=False):
            if not dummy_run and getattr(scheduler_output, "total_num_scheduled_tokens", 1) > 0:
                self.prepare_inputs(scheduler_output, None, None)
            assert self.gate is not None
            self.observed_reasons.append(self.gate.current_step_reason())
            return self.gate.is_pure_decode()

    gate = scheduler.V2SchedulerEvidence(_Runner, capture_guard=lambda: True)
    gate.install()
    runner = _Runner()
    runner.gate = gate
    calls: list[bool] = []
    mode = {"behavior": "all_active"}

    def dp_gate(local_dummy: bool) -> bool:
        calls.append(local_dummy)
        if mode["behavior"] == "boom":
            raise RuntimeError("gloo transport error")
        if mode["behavior"] == "other_dummy":
            return False
        return not local_dummy

    gate.set_dp_execute_gate(dp_gate)
    try:
        # 1. Zero-token CPU cleanup step (dummy_run=False, total_num_scheduled_tokens=0) must NOT invoke dp_gate.
        empty_sched = types.SimpleNamespace(total_num_scheduled_tokens=0, num_scheduled_tokens={})
        assert runner.execute_model(empty_sched, dummy_run=False, is_profile=False) is False
        assert calls == []
        assert runner.observed_reasons[-1] == "no_scheduled_tokens"

        # 2. If dp_gate raises, _execute_lock must be released so subsequent calls and uninstall() succeed.
        mode["behavior"] = "boom"
        active_sched = types.SimpleNamespace(total_num_scheduled_tokens=2, num_scheduled_tokens={"r0": 1, "r1": 1})
        with pytest.raises(RuntimeError, match="gloo transport error"):
            runner.execute_model(active_sched, dummy_run=False, is_profile=False)
        assert calls == [False]

        # 3. Active rank when another DP rank is dummy preserves reason="dp_rank_dummy_run" across prepare_inputs.
        mode["behavior"] = "other_dummy"
        assert runner.execute_model(active_sched, dummy_run=False, is_profile=False) is False
        assert calls == [False, False]
        assert runner.observed_reasons[-1] == "dp_rank_dummy_run"

        # 4. MK-01 pre-DP-sync exception: if execute_model raises BEFORE entering prepare_inputs /
        # native dispatch_cg_and_sync_dp, finally MUST NOT invoke mixed EP sync (no cyclic deadlock)
        # and MUST propagate the original exception immediately while releasing _execute_lock!
        mixed_sync_calls: list[object] = []
        gate.set_dp_execute_gate(lambda local_dummy: (True, True))
        gate.set_dp_mixed_prepare_sync(lambda err: mixed_sync_calls.append(err))
        orig_exec = runner.execute_model

        def _pre_dp_boom(scheduler_output, intermediate_tensors=None, dummy_run=False, is_profile=False):
            del scheduler_output, intermediate_tensors, dummy_run, is_profile
            raise ValueError("pre_dp_sync_debugger_failure")

        # Call through the installed class wrapper on a subclass/instance whose body fails before prepare_inputs
        class _PreDpBoomRunner(_Runner):
            def execute_model(self, scheduler_output, intermediate_tensors=None, dummy_run=False, is_profile=False):
                return _pre_dp_boom(scheduler_output, intermediate_tensors, dummy_run, is_profile)

        del orig_exec
        boom_gate = scheduler.V2SchedulerEvidence(_PreDpBoomRunner, capture_guard=lambda: True)
        boom_gate.install()
        boom_gate.set_dp_execute_gate(lambda local_dummy: (True, True))
        boom_gate.set_dp_mixed_prepare_sync(lambda err: mixed_sync_calls.append(err))
        try:
            boom_runner = _PreDpBoomRunner()
            with pytest.raises(ValueError, match="pre_dp_sync_debugger_failure"):
                boom_runner.execute_model(active_sched, dummy_run=False, is_profile=False)
            assert mixed_sync_calls == [], f"pre-DP-sync failure must not enter mixed EP sync: {mixed_sync_calls}"
        finally:
            boom_gate.uninstall()
    finally:
        gate.uninstall()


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

        def prepare_inputs(self, scheduler_output, batch_req_state, batch_desc):
            del scheduler_output, batch_req_state, batch_desc
            return self._next_batch

        def execute_model(self, scheduler_output, intermediate_tensors=None, dummy_run=False, is_profile=False):
            del intermediate_tensors, is_profile
            if not dummy_run:
                self.prepare_inputs(scheduler_output, None, self._next_desc)
            return self.cudagraph_manager.run_fullgraph(self._next_desc)

    gate = scheduler.V2SchedulerEvidence(_FakeRunner, capture_guard=lambda: True)
    gate.install()
    gate.set_dp_execute_gate(lambda local_dummy: (True, True))  # Mixed active + dummy step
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

            # 4. Globally ACCEPTED pure-decode step hitting plan-absent desc -> emits 1 symmetric preflight(ok=False)
            with patch.object(gate, "is_pure_decode", return_value=True):
                out = runner.cudagraph_manager.run_fullgraph(desc_without_plan)
                assert out == ("orig_graph", desc_without_plan)
                assert preflight_calls == [False]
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
        def prepare_inputs(self, scheduler_output, batch_req_state, batch_desc):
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
        def prepare_inputs(self, scheduler_output, batch_req_state, batch_desc):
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
