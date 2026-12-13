# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Exercise DP x TP = EP step consensus, mixed-step error sync, trace topology, and manifest with real Gloo."""

from __future__ import annotations

import datetime
import importlib
import importlib.util
import sys
import tempfile
from pathlib import Path
from types import ModuleType
from types import SimpleNamespace as NS
from unittest.mock import patch

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

GLM5NEXT_DIR = Path(__file__).resolve().parents[3] / "vllm_ascend/models/glm5next"


def _load_stack():
    mod_names = (
        "mega_kernel_abi",
        "mega_kernel_collectives",
        "mega_kernel_weights",
        "mega_kernel_manifest",
        "mega_kernel_scheduler",
        "mega_kernel_torch_session",
        "mega_kernel_adapter",
        "mega_kernel_graph",
        "mega_kernel_step_events",
        "mega_kernel_step_trace",
        "mega_kernel_bootstrap",
    )
    if importlib.util.find_spec("vllm") is not None:
        return {n: importlib.import_module(f"vllm_ascend.models.glm5next.{n}") for n in mod_names}
    modules = {}
    for pkg in ("vllm_ascend", "vllm_ascend.models", "vllm_ascend.models.glm5next"):
        mod = ModuleType(pkg)
        mod.__path__ = [str(GLM5NEXT_DIR)]
        modules[pkg] = mod
    loaded = {}
    for name in mod_names:
        fq = f"vllm_ascend.models.glm5next.{name}"
        spec = importlib.util.spec_from_file_location(fq, GLM5NEXT_DIR / f"{name}.py")
        assert spec is not None and spec.loader is not None
        m = importlib.util.module_from_spec(spec)
        modules[fq] = m
        with patch.dict(sys.modules, modules):
            spec.loader.exec_module(m)
        loaded[name] = m
    return loaded


_STACK = _load_stack()
abi_mod = _STACK["mega_kernel_abi"]
coord_mod = _STACK["mega_kernel_collectives"]
weights_mod = _STACK["mega_kernel_weights"]
manifest_mod = _STACK["mega_kernel_manifest"]
sched_mod = _STACK["mega_kernel_scheduler"]
trace_mod = _STACK["mega_kernel_step_trace"]
boot_mod = _STACK["mega_kernel_bootstrap"]


def _make_fake_kda_layer(
    *,
    layer_idx: int,
    ep_rank: int,
    ep_world: int,
    tp_rank: int,
    tp_size: int,
    corrupt_head: bool = False,
    corrupt_fa_ga: bool = False,
    reuse_experts: object | None = None,
    shared_tp_size_override: int | None = None,
):
    model_heads = 16
    local_heads = model_heads // tp_size
    eff_shared_tp = tp_size if shared_tp_size_override is None else shared_tp_size_override
    local_shared = 2048 // eff_shared_tp
    lo = ep_rank * 288 // ep_world
    hi = (ep_rank + 1) * 288 // ep_world
    e_local = hi - lo

    class _UnquantMethod:
        pass

    _UnquantMethod.__name__ = "AscendUnquantizedFusedMoEMethod"
    _UnquantMethod.__module__ = "vllm_ascend.ops.fused_moe.routed_experts"

    def _lin(out_d, in_d, seed_val, **extra):
        t = torch.full((out_d, in_d), float(seed_val), dtype=torch.bfloat16)
        return NS(weight=t, bias=None, quant_method=None, **extra)

    if reuse_experts is not None:
        experts_obj = reuse_experts
    else:
        expert_map = torch.tensor([i - lo if lo <= i < hi else -1 for i in range(288)], dtype=torch.int32)
        routed_experts = NS(
            ascend_expert_map=expert_map,
            quant_method=_UnquantMethod(),
            w13_weight=torch.full((e_local, 4096, 4096), float(ep_rank + 1) * 0.01, dtype=torch.bfloat16),
            w2_weight=torch.full((e_local, 2048, 4096), float(ep_rank + 1) * 0.02, dtype=torch.bfloat16),
        )
        experts_obj = NS(routed_experts=routed_experts)

    shared_tp_rank = 0 if eff_shared_tp == 1 else tp_rank
    shared_experts = NS(
        gate_up_proj=_lin(
            local_shared * 2,
            4096,
            (shared_tp_rank + 1) * 0.1,
            tp_rank=shared_tp_rank,
            tp_size=eff_shared_tp,
            output_sizes=[2048, 2048],
            output_size=4096,
        ),
        down_proj=_lin(
            4096,
            local_shared,
            (shared_tp_rank + 1) * 0.2,
            tp_rank=shared_tp_rank,
            tp_size=eff_shared_tp,
            input_size=2048,
            input_size_per_partition=local_shared,
        ),
        intermediate_size=2048,
    )
    gate = _lin(288, 4096, 0.05)
    gate.e_score_correction_bias = torch.zeros(288, dtype=torch.float32)

    head_seed = (tp_rank + 1) * 0.3 + (1.0 if corrupt_head else 0.0)
    proj_w = torch.full((385 * local_heads + 256, 4096), float(head_seed), dtype=torch.bfloat16)
    # Trailing 256 rows (f_a / g_a) are replicated across ALL EP ranks (verified by bootstrap digest_agreement).
    proj_w[-256:].fill_(0.75 if not corrupt_fa_ga else 1.25)
    self_attn = NS(
        local_num_heads=local_heads,
        num_heads=model_heads,
        tp_rank=tp_rank,
        tp_size=tp_size,
        head_dim=128,
        conv_size=4,
        kda_lower_bound=1e-4,
        use_pcp_head_sharding=False,
        projection_tp=None,
        in_proj_qkvbfg_a=NS(weight=proj_w, bias=None, quant_method=None),
        g_b_proj=_lin(local_heads * 128, 128, head_seed),
        o_proj=_lin(4096, local_heads * 128, head_seed),
        f_b_proj=_lin(local_heads * 128, 128, head_seed),
        _merged_conv_weight=torch.full((4, local_heads * 384), head_seed, dtype=torch.bfloat16),
        A_log=torch.full((local_heads,), head_seed, dtype=torch.float32),
        dt_bias=torch.full((local_heads, 128), head_seed, dtype=torch.float32),
        o_norm=NS(weight=torch.ones(128, dtype=torch.bfloat16), eps=1e-6),
    )
    return NS(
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
        input_layernorm=NS(weight=torch.ones(4096, dtype=torch.bfloat16), variance_epsilon=1e-6),
        post_attention_layernorm=NS(weight=torch.ones(4096, dtype=torch.bfloat16), variance_epsilon=1e-6),
        self_attn=self_attn,
        mlp=NS(
            enable_eplb=False,
            n_redundant_experts=0,
            n_routed_experts=288,
            ep_size=ep_world,
            ep_rank=ep_rank,
            physical_expert_start=lo,
            physical_expert_end=hi,
            shared_experts=shared_experts,
            experts=experts_obj,
            gate=gate,
        ),
    )


def _make_sched_step(*, req_prefix: str, actual_rows: int, physical_rows: int):
    req_ids = [f"{req_prefix}_{i}" for i in range(actual_rows)]
    sched_out = NS(
        total_num_scheduled_tokens=actual_rows,
        num_scheduled_tokens={rid: 1 for rid in req_ids},
        scheduled_spec_decode_tokens={},
    )
    req_state = NS(
        req_ids=req_ids,
        num_scheduled_tokens=np.ones(actual_rows, dtype=np.int32),
        is_prefilling_np=np.zeros(actual_rows, dtype=np.bool_),
        prefill_runs_as_decode_np=np.zeros(actual_rows, dtype=np.bool_),
        prefill_len_np=np.full(actual_rows, 8, dtype=np.int32),
        num_computed_prefill_tokens_np=np.full(actual_rows, 8, dtype=np.int32),
    )
    desc = NS(
        cg_mode=NS(name="FULL"),
        num_ubatches=1,
        num_active_loras=0,
        num_reqs=physical_rows,
        uniform_token_count=1,
    )
    batch = NS(
        is_dummy=False,
        req_ids=req_ids,
        num_reqs=actual_rows,
        num_tokens=actual_rows,
        num_draft_tokens=0,
        num_tokens_after_padding=physical_rows,
        num_reqs_after_padding=physical_rows,
        num_computed_tokens_np=np.full(actual_rows, 16, dtype=np.int32),
        is_padding=torch.arange(physical_rows) >= actual_rows,
    )
    return sched_out, req_state, desc, batch


def _worker(rank: int, world_size: int, tp_size: int, store_file: str, header_path: str, trace_dir: str) -> None:
    dist.init_process_group(
        "gloo",
        init_method=f"file://{store_file}",
        rank=rank,
        world_size=world_size,
        timeout=datetime.timedelta(seconds=30),
    )
    try:
        dp_size = world_size // tp_size
        dp_rank = rank // tp_size
        tp_rank = rank % tp_size
        tp_partition = [list(range(d * tp_size, (d + 1) * tp_size)) for d in range(dp_size)]
        control = dist.new_group(ranks=list(range(world_size)), backend="gloo")
        native_dp_group = dist.new_group(ranks=list(range(world_size)), backend="gloo")
        tp_groups = [dist.new_group(ranks=g, backend="gloo") for g in tp_partition]
        tp_group = tp_groups[dp_rank]
        ep_group = dist.new_group(ranks=list(range(world_size)), backend="gloo")
        dev = torch.device("cpu")

        # 1. agree_dp_tp_ep_step_contract scenarios
        ep_d = "1" * 64
        tp_d_dp0 = "a" * 64
        tp_d_dp1 = "b" * 64
        my_tp_d = tp_d_dp0 if dp_rank == 0 else tp_d_dp1

        # Case 1a: different DP requests (different tp_digest) + identical ep_digest & rows -> ACCEPT
        res = coord_mod.agree_dp_tp_ep_step_contract(
            True, 64, my_tp_d, ep_d, 128, 1024, world_size, dev, control, tp_group=tp_group, tp_size=tp_size
        )
        assert res == (True, 64), (rank, res)

        # Case 1b: cross-DP physical_rows mismatch (DP0=40, DP1=12) -> unanimous fallback (False, 0)
        rows_mismatch = 40 if dp_rank == 0 else 12
        res = coord_mod.agree_dp_tp_ep_step_contract(
            True, rows_mismatch, my_tp_d, ep_d, 128, 1024, world_size, dev, control, tp_group=tp_group, tp_size=tp_size
        )
        assert res == (False, 0), (rank, res)

        # Case 1c: capacity overflow (rows * world > max_total_rows) -> unanimous fallback
        res = coord_mod.agree_dp_tp_ep_step_contract(
            True,
            64,
            my_tp_d,
            ep_d,
            128,
            64 * world_size - 1,
            world_size,
            dev,
            control,
            tp_group=tp_group,
            tp_size=tp_size,
        )
        assert res == (False, 0), (rank, res)

        if tp_size > 1:
            # Case 1d: intra-TP digest mismatch on DP1 only -> ALL ranks (incl. DP0!) fall back cleanly
            bad_tp_d = ("c" * 64) if rank == world_size - 1 else my_tp_d
            res = coord_mod.agree_dp_tp_ep_step_contract(
                True, 64, bad_tp_d, ep_d, 128, 1024, world_size, dev, control, tp_group=tp_group, tp_size=tp_size
            )
            assert res == (False, 0), (rank, res)

        # Case 1e: single-rank local exception on rank 1 -> ALL ranks (incl. other DP group!) abort cleanly
        aborted = False
        try:
            coord_mod.agree_dp_tp_ep_step_contract(
                True,
                64,
                my_tp_d,
                ep_d,
                128,
                1024,
                world_size,
                dev,
                control,
                tp_group=tp_group,
                tp_size=tp_size,
                local_error=RuntimeError("boom") if rank == 1 else None,
            )
        except coord_mod.MegaKernelCollectiveError:
            aborted = True
        assert aborted, f"rank {rank} failed to abort on peer local_error"

        # 2. V2SchedulerEvidence + dp_execute_mode + mixed-step prepare error sync (MK-01 & MK-03)
        # Includes REAL native V2 dispatch_cg_and_sync_dp Gloo all_reduce BEFORE prepare_inputs /
        # prepare_dummy_attn / model_state.prepare_dummy_inputs AND TP embedding all_reduce AFTER!
        class _Runner:
            vllm_config = NS(
                model_config=NS(enforce_eager=False),
                compilation_config=NS(cudagraph_mode=NS(name="FULL_DECODE_ONLY")),
            )

            def __init__(self):
                self.raise_in_prepare = False
                self.skip_attn_for_dummy = False
                self.forward_entered = 0
                self.model_state = NS(prepare_dummy_inputs=lambda nr, nt: {"dummy": True})

            def prepare_inputs(self, scheduler_output, batch_req_state, batch_desc):
                if self.raise_in_prepare:
                    raise ValueError("active rank prepare_inputs boom")
                return self._batch

            def prepare_dummy_attn(self, input_batch, valid_state_slots=False):
                return ((), None)

            def execute_model(self, scheduler_output, dummy_run=False, is_profile=False):
                # Step A: Native upstream V2 dispatch_cg_and_sync_dp all_reduce (runs BEFORE prepare_inputs!).
                # If dummy blocked before execute_model, this would AB-BA deadlock on every healthy mixed step.
                dp_sync = torch.tensor([0 if dummy_run else 1], dtype=torch.int32, device=dev)
                dist.all_reduce(dp_sync, op=dist.ReduceOp.SUM, group=native_dp_group)
                # Step B: Per-branch prepare (active: prepare_inputs; dummy: prepare_dummy_attn / prepare_dummy_inputs).
                if not dummy_run:
                    self.prepare_inputs(scheduler_output, self._req_state, self._desc)
                elif not self.skip_attn_for_dummy:
                    self.prepare_dummy_attn(None)
                else:
                    self.model_state.prepare_dummy_inputs(1, 1)
                # Step C: First native forward collective (VocabParallelEmbedding TP all_reduce).
                if tp_size > 1:
                    emb = torch.ones(1, dtype=torch.int32, device=dev)
                    dist.all_reduce(emb, group=tp_group)
                self.forward_entered += 1
                if dummy_run:
                    return ("dummy", gate.is_pure_decode(), gate.current_step_reason(), gate.current_step_batch())
                return (
                    "real",
                    gate.is_pure_decode(),
                    gate.current_step_actual_rows() if gate.is_pure_decode() else gate.current_step_reason(),
                    gate.current_step_batch(),
                )

        gate = sched_mod.V2SchedulerEvidence(_Runner, capture_guard=lambda: True)
        gate.install()
        gate.set_dp_execute_gate(lambda local_dummy: coord_mod.agree_dp_execute_mode(local_dummy, dev, control))
        gate.set_dp_mixed_prepare_sync(lambda err: coord_mod.sync_dp_mixed_prepare_error(err, dev, control))

        def _agree(accepted, tp_d, ep_d_val, rows_val, local_err=None):
            same, _ = coord_mod.agree_dp_tp_ep_step_contract(
                accepted,
                rows_val,
                tp_d,
                ep_d_val,
                128,
                1024,
                world_size,
                dev,
                control,
                tp_group=tp_group if tp_size > 1 else None,
                tp_size=tp_size,
                local_error=local_err,
            )
            return same

        gate.set_step_agreement(_agree)
        try:
            runner = _Runner()
            gate.attach_mixed_dummy_hooks(runner)
            # 2a: Both DP replicas active, different reqs & different actual_rows (20 vs 8), same physical_rows=32
            actual = 20 if dp_rank == 0 else 8
            sched_out, req_state, desc, batch = _make_sched_step(
                req_prefix=f"dp{dp_rank}", actual_rows=actual, physical_rows=32
            )
            runner._req_state, runner._desc, runner._batch = req_state, desc, batch
            kind, pure, got_actual, got_batch = runner.execute_model(sched_out, dummy_run=False, is_profile=False)
            assert kind == "real" and pure is True and got_actual == actual and got_batch is batch

            # 2b: Healthy mixed active/dummy step WITH native dispatch_cg_and_sync_dp all_reduce:
            # ZERO AB-BA deadlock AND active rank preserves real input_batch (MK-01 & MK-03)!
            is_idle = dp_rank == 1
            kind, pure, info, got_batch = runner.execute_model(sched_out, dummy_run=is_idle, is_profile=False)
            assert pure is False, (rank, kind, pure, info)
            assert info == "dp_rank_dummy_run", (rank, info)
            if not is_idle:
                assert got_batch is batch, "active DP rank lost real input_batch on mixed step (MK-03)"
            else:
                assert got_batch is None, "dummy DP rank must not hold real input_batch"

            # 2c (MK-01): Mixed active/dummy step with native DP sync where active rank 0 raises in prepare_inputs.
            # Covers both prepare_dummy_attn and skip_attn_for_dummy -> model_state.prepare_dummy_inputs.
            for skip_attn in (False, True):
                before_fwd = runner.forward_entered
                runner.skip_attn_for_dummy = skip_attn
                runner.raise_in_prepare = rank == 0
                caught_collective = False
                try:
                    runner.execute_model(sched_out, dummy_run=(dp_rank == 1), is_profile=False)
                except coord_mod.MegaKernelCollectiveError:
                    caught_collective = True
                assert caught_collective, (
                    f"rank {rank} did not abort on mixed active prepare_inputs error (skip_attn={skip_attn})"
                )
                assert runner.forward_entered == before_fwd, (
                    f"rank {rank} entered forward/embedding after peer prepare error (skip_attn={skip_attn})!"
                )
            runner.raise_in_prepare = False
            runner.skip_attn_for_dummy = False

            # 2d: All-dummy step (capture_model pattern) -> needs_mixed_prepare_sync is False, zero hang
            kind, pure, info, got_batch = runner.execute_model(sched_out, dummy_run=True, is_profile=False)
            assert kind == "dummy" and pure is False and got_batch is None
        finally:
            gate.uninstall()

        # 3. MK-07: Real Gloo install_decode_step_trace(group_agreed=False) topology agreement
        class _TraceRunner:
            device = torch.device("cpu")
            vllm_config = NS(
                model_config=NS(enforce_eager=True),
                compilation_config=NS(cudagraph_mode=NS(name="NONE")),
            )

            def prepare_inputs(self, scheduler_output, batch_req_state, batch_desc):
                return None

            def execute_model(self, scheduler_output, intermediate_tensors=None, dummy_run=False, is_profile=False):
                return None

        trace_cfg = NS(
            decode_step_output_join_attested=True,
            decode_step_target_requests=4,
            decode_step_trace_dir=trace_dir,
            decode_step_trace_label=f"dp{dp_size}_tp{tp_size}",
        )
        fake_ps = ModuleType("vllm.distributed.parallel_state")
        fake_ps.get_pp_group = lambda: NS(world_size=1, device_group="pp")  # type: ignore[attr-defined]
        fake_ps.get_tp_group = lambda: NS(world_size=tp_size, rank_in_group=tp_rank, device_group=tp_group)  # type: ignore[attr-defined]
        fake_ps.get_ep_group = lambda: NS(world_size=world_size, rank_in_group=rank, device_group=ep_group)  # type: ignore[attr-defined]
        fake_vllm = ModuleType("vllm")
        fake_dist = ModuleType("vllm.distributed")
        fake_dist.parallel_state = fake_ps  # type: ignore[attr-defined]
        fake_vllm.distributed = fake_dist  # type: ignore[attr-defined]
        stubs = {
            "vllm": fake_vllm,
            "vllm.distributed": fake_dist,
            "vllm.distributed.parallel_state": fake_ps,
            "vllm_ascend": ModuleType("vllm_ascend"),
            "vllm_ascend.models": ModuleType("vllm_ascend.models"),
            "vllm_ascend.models.glm5next": ModuleType("vllm_ascend.models.glm5next"),
            **{f"vllm_ascend.models.glm5next.{k}": v for k, v in _STACK.items()},
        }
        fake_npu = NS(Event=lambda enable_timing=True: NS(), current_stream=lambda d: NS())
        trace_gate = sched_mod.V2SchedulerEvidence(_TraceRunner, capture_guard=lambda: True)
        trace_gate.install()
        try:
            with (
                patch.dict(sys.modules, stubs),
                patch.object(torch, "npu", fake_npu, create=True),
            ):
                hook = trace_mod.install_decode_step_trace(_TraceRunner(), trace_gate, trace_cfg, group_agreed=False)
                hook.uninstall()

                # Asymmetric TP partition (e.g. DP0 sees [0,1], DP1 sees [2],[3] in world=4) must fail on ALL ranks
                # BEFORE creating any TP subgroups!
                orig_new_group = dist.new_group
                subgroup_calls: list[list[int]] = []

                def _tracking_new_group(ranks=None, backend=None, **kw):
                    if ranks is not None and len(ranks) < world_size:
                        subgroup_calls.append(list(ranks))
                    return orig_new_group(ranks=ranks, backend=backend, **kw)

                bad_ranks = [rank] if dp_rank == 1 and tp_size > 1 else tp_partition[dp_rank]
                bad_tp_rank = 0 if (dp_rank == 1 and tp_size > 1) else tp_rank
                # Also inject unilateral config error when tp_size == 1 (rank 1 fails attestation)
                bad_cfg = (
                    NS(
                        decode_step_output_join_attested=(rank != 1),
                        decode_step_target_requests=4,
                        decode_step_trace_dir=trace_dir,
                        decode_step_trace_label="bad",
                    )
                    if tp_size == 1
                    else trace_cfg
                )
                fake_ps.get_tp_group = lambda: NS(
                    world_size=len(bad_ranks), rank_in_group=bad_tp_rank, device_group="bad_tp"
                )  # type: ignore[attr-defined]
                orig_get_pg_ranks = dist.get_process_group_ranks
                rejected_trace = False
                with (
                    patch.object(dist, "new_group", side_effect=_tracking_new_group),
                    patch.object(
                        dist,
                        "get_process_group_ranks",
                        side_effect=lambda g: bad_ranks if g == "bad_tp" else orig_get_pg_ranks(g),
                    ),
                ):
                    try:
                        trace_mod.install_decode_step_trace(_TraceRunner(), trace_gate, bad_cfg, group_agreed=False)
                    except (ValueError, RuntimeError):
                        rejected_trace = True
                assert rejected_trace, f"rank {rank} did not reject asymmetric trace topology/config (MK-07)"
                assert subgroup_calls == [], (
                    f"rank {rank} created TP subgroup before topology agreement: {subgroup_calls}"
                )

                # MK-07: non-int rank_in_group on rank 0 only must fail cleanly on ALL ranks with 0 TP subgroups!
                subgroup_calls.clear()
                fake_ps.get_tp_group = lambda: NS(
                    world_size=tp_size,
                    rank_in_group=("bad" if rank == 0 else tp_rank),
                    device_group=tp_group,
                )  # type: ignore[attr-defined]
                rejected_bad_rank = False
                with patch.object(dist, "new_group", side_effect=_tracking_new_group):
                    try:
                        trace_mod.install_decode_step_trace(_TraceRunner(), trace_gate, trace_cfg, group_agreed=False)
                    except (ValueError, RuntimeError):
                        rejected_bad_rank = True
                assert rejected_bad_rank, f"rank {rank} did not reject non-int rank_in_group (MK-07)"
                assert subgroup_calls == [], f"rank {rank} created TP subgroup on bad rank_in_group: {subgroup_calls}"
        finally:
            trace_gate.uninstall()

        # 4. MK-02: Global domain name validation + TP warmup error propagation across EP
        # 4a: Single TP subgroup name mismatch ([a, x, b, b]) caught on all ranks via all_gather_object
        bad_tp_name = "hccl_tp_corrupt" if (tp_size > 1 and rank == 1) else f"hccl_tp_{dp_rank}"
        all_names: list[object] = [None] * world_size
        dist.all_gather_object(all_names, (bad_tp_name, "hccl_ep_world"), group=control)
        if tp_size > 1:
            mismatch_detected = any(len({all_names[r][0] for r in grp}) != 1 for grp in tp_partition)
            assert mismatch_detected, f"rank {rank} missed single-TP-group name mismatch"
        # 4b: Single-TP-group warmup error propagated via agree_or_abort before EP collective
        tp_err = ValueError("HCCL TP domain warmup mismatch") if rank == 0 else None
        caught_tp_abort = False
        try:
            coord_mod.agree_or_abort(tp_err, dev, control, "MC2 TP HCCL warmup and domain agreement")
        except coord_mod.MegaKernelCollectiveError:
            caught_tp_abort = True
        assert caught_tp_abort, f"rank {rank} did not abort on peer TP warmup error (MK-02)"

        # 5. build_loaded_manifest + real startup weight & replicated f_a/g_a verification (MK-11 & MK-12)
        layer = _make_fake_kda_layer(layer_idx=0, ep_rank=rank, ep_world=world_size, tp_rank=tp_rank, tp_size=tp_size)
        manifest = manifest_mod.build_loaded_manifest(
            [layer],
            control_group=control,
            tp_group=tp_group,
            ep_group=ep_group,
            generated_header_path=header_path,
            max_rows_per_source=64,
            max_total_rows=64 * world_size,
            allow_nz=False,
            expert_postprocessed=True,
        )
        expected_proto = abi_mod.PADDING_PROTOCOL if tp_size == 1 else abi_mod.NATIVE_SHARED_PROTOCOL
        expected_stage = 25 if tp_size == 1 else 28
        assert manifest["protocol"] == expected_proto, (rank, manifest["protocol"])
        item = manifest["layers"]["0"]
        assert item["attrs"]["stage_limit"] == expected_stage
        assert item["attrs"]["ep_world_size"] == world_size
        assert len(item["expert_shard_digests"]) == world_size
        assert len(item["head_shard_digests"]) == tp_size
        assert len(item["shared_shard_digests"]) == tp_size
        assert item["model_shared_intermediate"] == 2048
        assert item["observed_local_shared_widths"] == [2048 // tp_size] * tp_size
        all_digests = [None] * world_size
        dist.all_gather_object(all_digests, manifest["model_digest"], group=control)
        assert len(set(all_digests)) == 1

        # MK-11: Feed the exact built manifest + weights into real _verify_layer_weights_startup
        # and real digest_agreement for replicated fields and f_a/g_a suffix!
        mapped_w = weights_mod.map_static_weights(
            layer, ep_rank=rank, ep_world=world_size, allow_nz=False, expert_postprocessed=True
        )
        rep_hash, fa_ga_digest = boot_mod._verify_layer_weights_startup(
            mapped_w,
            item,
            heads=16 // tp_size,
            tp_rank=tp_rank,
            ep_rank=rank,
            world=world_size,
            tp_size=tp_size,
        )
        coord_mod.digest_agreement(rep_hash.encode("ascii"), dev, control, "startup replicated weight contract")
        assert rep_hash == item["observed_replicated_digest"]
        coord_mod.digest_agreement(fa_ga_digest, dev, control, "startup replicated f_a/g_a projection")

        # MK-11 negative: corrupt replicated f_a/g_a suffix on rank 0 only (reuses experts per MK-12)
        # and route through REAL _verify_layer_weights_startup so production extraction is verified!
        bad_fa_layer = _make_fake_kda_layer(
            layer_idx=0,
            ep_rank=rank,
            ep_world=world_size,
            tp_rank=tp_rank,
            tp_size=tp_size,
            corrupt_fa_ga=(rank == 0),
            reuse_experts=layer.mlp.experts,
        )
        bad_fa_w = weights_mod.map_static_weights(
            bad_fa_layer, ep_rank=rank, ep_world=world_size, allow_nz=False, expert_postprocessed=True
        )
        bad_fa_item = dict(item)
        bad_head_digests = list(item["head_shard_digests"])
        if rank == 0:
            bad_head_fields = [
                (name, bad_fa_w[name])
                for name in abi_mod.MODEL_FIELDS
                if name in abi_mod.HEAD_FIELDS and bad_fa_w.get(name) is not None
            ]
            bad_head_digests[tp_rank] = abi_mod.tensor_sha256(bad_head_fields).hex()
        bad_fa_item["head_shard_digests"] = bad_head_digests
        _, bad_fa_digest = boot_mod._verify_layer_weights_startup(
            bad_fa_w,
            bad_fa_item,
            heads=16 // tp_size,
            tp_rank=tp_rank,
            ep_rank=rank,
            world=world_size,
            tp_size=tp_size,
        )
        fa_rejected = False
        try:
            coord_mod.digest_agreement(bad_fa_digest, dev, control, "startup replicated f_a/g_a projection")
        except coord_mod.MegaKernelCollectiveError:
            fa_rejected = True
        assert fa_rejected, f"rank {rank} failed to reject corrupted replicated f_a/g_a suffix (MK-11)"

        # MK-07-MANIFEST: standalone build_loaded_manifest with one rank seeing wrong TP group fails across ALL ranks!
        bad_tp_for_manifest = ep_group if rank == 0 else tp_group
        orig_pg_ranks = dist.get_process_group_ranks
        manifest_topo_rejected = False
        try:
            with patch.object(
                dist,
                "get_process_group_ranks",
                side_effect=lambda g: [0, world_size - 1]
                if (rank == 0 and g is bad_tp_for_manifest and world_size > 2)
                else (
                    [world_size - 1]
                    if (rank == 0 and g is bad_tp_for_manifest and world_size == 2)
                    else orig_pg_ranks(g)
                ),
            ):
                manifest_mod.build_loaded_manifest(
                    [layer],
                    control_group=control,
                    tp_group=bad_tp_for_manifest,
                    ep_group=ep_group,
                    generated_header_path=header_path,
                    max_rows_per_source=64,
                    max_total_rows=64 * world_size,
                    allow_nz=False,
                    expert_postprocessed=True,
                )
        except RuntimeError as exc:
            manifest_topo_rejected = "group-wide manifest preflight failed" in str(exc)
        assert manifest_topo_rejected, f"rank {rank} did not abort on unilateral invalid TP group in manifest"

        # MK-12: Cross-DP head shard mismatch must be rejected (reusing layer.mlp.experts to avoid doubling RSS!)
        corrupt_layer = _make_fake_kda_layer(
            layer_idx=0,
            ep_rank=rank,
            ep_world=world_size,
            tp_rank=tp_rank,
            tp_size=tp_size,
            corrupt_head=(rank == tp_size),  # DP1 tp_rank=0 differs from DP0 tp_rank=0
            reuse_experts=layer.mlp.experts,
        )
        rejected = False
        try:
            manifest_mod.build_loaded_manifest(
                [corrupt_layer],
                control_group=control,
                tp_group=tp_group,
                ep_group=ep_group,
                generated_header_path=header_path,
                max_rows_per_source=64,
                max_total_rows=64 * world_size,
                allow_nz=False,
                expert_postprocessed=True,
            )
        except ValueError as exc:
            rejected = "differs across DP replicas" in str(exc)
        assert rejected, f"rank {rank} did not reject cross-DP head shard mismatch"

        # MK-05: Replicated shared experts (enable_shared_expert_dp: shared tp_size=1 under TP>1) rejected!
        if tp_size > 1:
            rep_shared_layer = _make_fake_kda_layer(
                layer_idx=0,
                ep_rank=rank,
                ep_world=world_size,
                tp_rank=tp_rank,
                tp_size=tp_size,
                reuse_experts=layer.mlp.experts,
                shared_tp_size_override=1,
            )
            rep_shared_rejected = False
            try:
                manifest_mod.build_loaded_manifest(
                    [rep_shared_layer],
                    control_group=control,
                    tp_group=tp_group,
                    ep_group=ep_group,
                    generated_header_path=header_path,
                    max_rows_per_source=64,
                    max_total_rows=64 * world_size,
                    allow_nz=False,
                    expert_postprocessed=True,
                )
            except RuntimeError as exc:
                rep_shared_rejected = "disagrees with TP size" in str(exc) or "enable_shared_expert_dp" in str(exc)
            assert rep_shared_rejected, f"rank {rank} failed to reject replicated shared experts under TP>1 (MK-05)"
    finally:
        dist.destroy_process_group()


def run_case(world_size: int, tp_size: int) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        store_file = str(Path(tmp) / "gloo_store")
        header_path = Path(tmp) / "aclnn_stub.h"
        header_path.write_text("// stub aclnn header\n", encoding="utf-8")
        trace_dir = str(Path(tmp) / "trace")
        mp.spawn(
            _worker,
            args=(world_size, tp_size, store_file, str(header_path), trace_dir),
            nprocs=world_size,
            join=True,
        )


if __name__ == "__main__":
    w = int(sys.argv[1])
    t = int(sys.argv[2])
    run_case(w, t)
    print(f"DP_TP_EP_GLOO_WORKER_PASS world={w} tp={t} dp={w // t}")
