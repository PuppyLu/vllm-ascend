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
        input_ids=torch.zeros(physical_rows, dtype=torch.int64),
        positions=torch.zeros(physical_rows, dtype=torch.int64),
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

        # 3. MK-07: Real Gloo install_decode_step_trace(group_agreed=False) topology agreement
        class _TraceRunner:
            device = torch.device("cpu")
            vllm_config = NS(
                model_config=NS(enforce_eager=True),
                compilation_config=NS(
                    cudagraph_mode=NS(name="NONE"),
                    fast_moe_cold_start=False,
                    static_forward_context={},
                ),
                parallel_config=NS(data_parallel_size=1, use_sequence_parallel_moe=False, is_moe_model=False),
            )

            def prepare_inputs(self, scheduler_output, batch_req_state, batch_desc, num_active_loras=0):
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

        # 6. Unified DP single-collective protocol & DP-01..DP-12 real multiprocess Gloo verification!
        # Separate native DP-column groups (per tp_rank), TP groups, EP control, and cross-DP embed group (DP-12).
        dp_col_groups = [
            dist.new_group(ranks=[d * tp_size + t for d in range(dp_size)], backend="gloo") for t in range(tp_size)
        ]
        dp_col_group = dp_col_groups[tp_rank]
        cross_dp_embed_group = dist.new_group(ranks=list(range(world_size)), backend="gloo")
        unified_scratch = torch.zeros(
            coord_mod.dp_unified_step_scratch_numel(dp_size, tp_size), dtype=torch.int32, device=dev
        )

        # 6a. agree_dp_step_unified direct real Gloo matrix (DP-11)
        fp_dp0 = coord_mod.compute_tp_batch_fingerprint_words(
            4, [f"a{i}" for i in range(4)], np.full(4, 10, dtype=np.int64), np.ones(4, dtype=np.int32)
        )
        fp_dp1 = coord_mod.compute_tp_batch_fingerprint_words(
            2, ["b0", "b1"], np.full(2, 20, dtype=np.int64), np.ones(2, dtype=np.int32)
        )
        my_fp = fp_dp0 if dp_rank == 0 else fp_dp1
        dec_ok = coord_mod.agree_dp_step_unified(
            is_dummy=False,
            accepted=True,
            execution_mode="full_graph",
            rows=32,
            tokens_per_req=1,
            padded_tokens=32,
            max_rows_per_source=64,
            max_total_rows=512,
            world=world_size,
            dp_size=dp_size,
            tp_size=tp_size,
            dp_rank=dp_rank,
            device=dev,
            ep_group=control,
            need_sync_status=(rank == 0),  # rank 0 wants sync -> ALL ranks must agree need_sync_status=True!
            tp_fingerprint_words=my_fp if tp_size > 1 else None,
            scratch=unified_scratch,
        )
        assert dec_ok == coord_mod.DpUnifiedStepDecision(True, 32, False, True, True), (rank, dec_ok)

        # Cross-DP physical_rows mismatch -> unanimous fallback
        dec_row_bad = coord_mod.agree_dp_step_unified(
            is_dummy=False,
            accepted=True,
            execution_mode="full_graph",
            rows=32 if dp_rank == 0 else 16,
            tokens_per_req=1,
            padded_tokens=32 if dp_rank == 0 else 16,
            max_rows_per_source=64,
            max_total_rows=512,
            world=world_size,
            dp_size=dp_size,
            tp_size=tp_size,
            dp_rank=dp_rank,
            device=dev,
            ep_group=control,
            need_sync_status=False,
            tp_fingerprint_words=my_fp if tp_size > 1 else None,
            scratch=unified_scratch,
        )
        assert dec_row_bad.accepted is False

        if tp_size > 1:
            # Intra-TP mismatch on DP1 only -> ALL ranks (incl. DP0!) fall back cleanly in ONE EP Gloo!
            bad_fp = (
                coord_mod.compute_tp_batch_fingerprint_words(
                    2, ["b0", "bX"], np.full(2, 20, dtype=np.int64), np.ones(2, dtype=np.int32)
                )
                if rank == world_size - 1
                else my_fp
            )
            dec_tp_bad = coord_mod.agree_dp_step_unified(
                is_dummy=False,
                accepted=True,
                execution_mode="full_graph",
                rows=32,
                tokens_per_req=1,
                padded_tokens=32,
                max_rows_per_source=64,
                max_total_rows=512,
                world=world_size,
                dp_size=dp_size,
                tp_size=tp_size,
                dp_rank=dp_rank,
                device=dev,
                ep_group=control,
                need_sync_status=False,
                tp_fingerprint_words=bad_fp,
                scratch=unified_scratch,
            )
            assert dec_tp_bad.accepted is False, (rank, dec_tp_bad)

        # 6a-compact. Compact BOR int64 agree_dp_step_unified & agree_decode_step_contract on real Gloo (M7 H2/H4/02/04)
        compact_numel = coord_mod.dp_unified_compact_scratch_numel(dp_size, tp_size)
        assert compact_numel == (1 if tp_size == 1 else 1 + 2 * dp_size)
        compact_scratch = torch.zeros(compact_numel, dtype=torch.int64, device=dev)
        # M7-04: Mix scratch types & inference_mode across ranks with explicit compact_bor=True -> ZERO deadlock!
        if rank % 3 == 0:
            mixed_scratch = compact_scratch
        elif rank % 3 == 1:
            mixed_scratch = None
        else:
            mixed_scratch = torch.zeros(coord_mod.dp_unified_step_scratch_numel(dp_size, tp_size), dtype=torch.int32)
        with torch.inference_mode(rank == world_size - 1):
            dec_c_ok = coord_mod.agree_dp_step_unified(
                is_dummy=False,
                accepted=True,
                execution_mode="full_graph",
                rows=16,
                tokens_per_req=1,
                padded_tokens=16,
                max_rows_per_source=64,
                max_total_rows=64 * world_size,
                world=world_size,
                dp_size=dp_size,
                tp_size=tp_size,
                dp_rank=dp_rank,
                device=dev,
                ep_group=control,
                need_sync_status=(rank == world_size - 1),
                has_full_plan=True,
                tp_fingerprint_words=my_fp if tp_size > 1 else None,
                scratch=mixed_scratch,
                compact_bor=True,
                actual_rows=2,
            )
        assert dec_c_ok == coord_mod.DpUnifiedStepDecision(True, 16, False, True, True, True), (rank, dec_c_ok)
        # Active DP0 + Dummy DP1 FULL T=1
        is_dummy_dp = dp_rank == 1
        dec_c_dummy = coord_mod.agree_dp_step_unified(
            is_dummy=is_dummy_dp,
            accepted=True,
            execution_mode="full_graph",
            rows=16,
            tokens_per_req=1,
            padded_tokens=16,
            max_rows_per_source=64,
            max_total_rows=64 * world_size,
            world=world_size,
            dp_size=dp_size,
            tp_size=tp_size,
            dp_rank=dp_rank,
            device=dev,
            ep_group=control,
            need_sync_status=False,
            has_full_plan=True,
            tp_fingerprint_words=(
                (coord_mod.DUMMY_DP_TP_FINGERPRINT_WORDS if is_dummy_dp else my_fp) if tp_size > 1 else None
            ),
            scratch=compact_scratch,
            compact_bor=True,
            actual_rows=0 if is_dummy_dp else 2,
        )
        assert dec_c_dummy == coord_mod.DpUnifiedStepDecision(True, 16, True, True, False, True), (rank, dec_c_dummy)
        # Zero-asymmetry lockstep geometry overflow fallback (rows=1024 > 1023 on all ranks -> accepted!)
        dec_c_ovf_ok = coord_mod.agree_dp_step_unified(
            is_dummy=False,
            accepted=True,
            execution_mode="full_graph",
            rows=1024,
            tokens_per_req=1,
            padded_tokens=1024,
            max_rows_per_source=2048,
            max_total_rows=2048 * world_size,
            world=world_size,
            dp_size=dp_size,
            tp_size=tp_size,
            dp_rank=dp_rank,
            device=dev,
            ep_group=control,
            need_sync_status=False,
            has_full_plan=True,
            tp_fingerprint_words=my_fp if tp_size > 1 else None,
            scratch=compact_scratch,
            compact_bor=True,
            actual_rows=1024,
        )
        assert dec_c_ovf_ok.accepted is True and dec_c_ovf_ok.rows == 1024, (rank, dec_c_ovf_ok)
        # Asymmetric overflow (only rank 0 has rows=1024, peers have rows=16) -> all enter fallback & cleanly reject!
        dec_c_ovf_bad = coord_mod.agree_dp_step_unified(
            is_dummy=False,
            accepted=True,
            execution_mode="full_graph",
            rows=1024 if rank == 0 else 16,
            tokens_per_req=1,
            padded_tokens=1024 if rank == 0 else 16,
            max_rows_per_source=2048,
            max_total_rows=2048 * world_size,
            world=world_size,
            dp_size=dp_size,
            tp_size=tp_size,
            dp_rank=dp_rank,
            device=dev,
            ep_group=control,
            need_sync_status=False,
            has_full_plan=True,
            tp_fingerprint_words=my_fp if tp_size > 1 else None,
            scratch=compact_scratch,
            compact_bor=True,
            actual_rows=1024 if rank == 0 else 16,
        )
        assert dec_c_ovf_bad.accepted is False, (rank, dec_c_ovf_bad)
        if tp_size > 1:
            bad_fp_c = (
                coord_mod.compute_tp_batch_fingerprint_words(
                    2, ["b0", "bZ"], np.full(2, 20, dtype=np.int64), np.ones(2, dtype=np.int32)
                )
                if rank == world_size - 1
                else my_fp
            )
            dec_c_tp_bad = coord_mod.agree_dp_step_unified(
                is_dummy=False,
                accepted=True,
                execution_mode="full_graph",
                rows=16,
                tokens_per_req=1,
                padded_tokens=16,
                max_rows_per_source=64,
                max_total_rows=64 * world_size,
                world=world_size,
                dp_size=dp_size,
                tp_size=tp_size,
                dp_rank=dp_rank,
                device=dev,
                ep_group=control,
                need_sync_status=False,
                has_full_plan=True,
                tp_fingerprint_words=bad_fp_c,
                scratch=compact_scratch,
                compact_bor=True,
                actual_rows=2,
            )
            assert dec_c_tp_bad.accepted is False, (rank, dec_c_tp_bad)
            # M7-02: Forged identical tp_fingerprint_words with differing actual_rows MUST reject deterministically!
            dec_c_ar_bad = coord_mod.agree_dp_step_unified(
                is_dummy=False,
                accepted=True,
                execution_mode="full_graph",
                rows=4,
                tokens_per_req=1,
                padded_tokens=4,
                max_rows_per_source=64,
                max_total_rows=64 * world_size,
                world=world_size,
                dp_size=dp_size,
                tp_size=tp_size,
                dp_rank=dp_rank,
                device=dev,
                ep_group=control,
                need_sync_status=False,
                has_full_plan=True,
                tp_fingerprint_words=my_fp,
                scratch=compact_scratch,
                compact_bor=True,
                actual_rows=4 if (dp_rank == 0 and tp_rank == 1) else 3,
            )
            assert dec_c_ar_bad.accepted is False, (rank, dec_c_ar_bad)
            # CR-16: dummy_run role mismatch within DP0 MUST raise MegaKernelCollectiveError even if accepted=False!
            caught_c_role = False
            try:
                coord_mod.agree_dp_step_unified(
                    is_dummy=(dp_rank == 0 and tp_rank == 1),
                    accepted=False,
                    execution_mode="full_graph",
                    rows=16,
                    tokens_per_req=1,
                    padded_tokens=16,
                    max_rows_per_source=64,
                    max_total_rows=64 * world_size,
                    world=world_size,
                    dp_size=dp_size,
                    tp_size=tp_size,
                    dp_rank=dp_rank,
                    device=dev,
                    ep_group=control,
                    need_sync_status=False,
                    has_full_plan=True,
                    tp_fingerprint_words=my_fp,
                    scratch=compact_scratch,
                    compact_bor=True,
                    actual_rows=0 if (dp_rank == 0 and tp_rank == 1) else 2,
                )
            except coord_mod.MegaKernelCollectiveError:
                caught_c_role = True
            assert caught_c_role, f"rank {rank} compact BOR missed CR-16 dummy role mismatch"
        # Compact 3x int64 BOR agree_decode_step_contract (mixed scratch & inference_mode safe, 62-bit digest)
        contract_c_scratch = torch.zeros(3, dtype=torch.int64, device=dev)
        with torch.inference_mode(rank == 0):
            ok_cc, rows_cc = coord_mod.agree_decode_step_contract(
                True,
                16,
                "a" * 64,
                64,
                64 * world_size,
                world_size,
                dev,
                control,
                scratch=contract_c_scratch if rank % 2 == 0 else None,
                compact_bor=True,
            )
        assert ok_cc is True and rows_cc == 16
        ok_cc_bad, rows_cc_bad = coord_mod.agree_decode_step_contract(
            True,
            16,
            ("a" * 63 + "b") if rank == 0 else ("a" * 64),
            64,
            64 * world_size,
            world_size,
            dev,
            control,
            scratch=contract_c_scratch,
            compact_bor=True,
        )
        assert ok_cc_bad is False and rows_cc_bad == 0

        # 6b. Full V2 runner lifecycle with unified DP vote + MegaKernelGraphController (DP-01/02/04/05/06/07/12)
        ep_gloo_counts = [0]
        orig_all_reduce = dist.all_reduce

        def _counting_all_reduce(tensor, op=dist.ReduceOp.SUM, group=None, async_op=False):
            if group is control:
                ep_gloo_counts[0] += 1
            return orig_all_reduce(tensor, op=op, group=group, async_op=async_op)

        class _V2Mgr:
            def __init__(self, model_runner):
                self.model_runner = model_runner
                self.use_aux_hidden_state_outputs = False
                self.orig_run_calls = 0

            def capture(self, *a, **k):
                return None

            def run_fullgraph(self, desc):
                # Simulates FULL ACLGraph replay containing VocabParallelEmbedding + MegaKernel
                if tp_size > 1:
                    dist.all_reduce(torch.ones(1, dtype=torch.int32, device=dev), group=tp_group)
                dist.all_reduce(torch.ones(1, dtype=torch.int32, device=dev), group=cross_dp_embed_group)
                self.orig_run_calls += 1
                self.model_runner.status_slab.zero_()
                if self.model_runner.inject_bad_status_on_run:
                    self.model_runner.status_slab[3] = 7
                return torch.zeros(desc.num_tokens, 16)

        class _V2ModelState:
            def __init__(self, r):
                self._r = r
                self.attn_metadata = {}
                self.supports_mm_inputs = False
                self.inputs_embeds = None

            def prepare_attn(self, batch):
                self.attn_metadata = self._r.next_attn_metadata

            def dummy_inputs_embeds(self, nt, input_ids=None):
                self._r.dummy_embeds_calls += 1
                if self._r.uses_inputs_embeds:
                    dist.all_reduce(torch.ones(1, dtype=torch.int32, device=dev), group=cross_dp_embed_group)
                return torch.full((nt, 16), 2.0, dtype=torch.bfloat16)

            def prepare_inputs_embeds(self, scheduled_encoder_inputs, input_batch, req_states):
                self._r.active_embeds_calls += 1
                if self._r.uses_inputs_embeds:
                    dist.all_reduce(torch.ones(1, dtype=torch.int32, device=dev), group=cross_dp_embed_group)
                return torch.full((input_batch.num_tokens_after_padding, 16), 4.0, dtype=torch.bfloat16)

            def prepare_inputs(self, batch, req_states):
                self._r.ms_prepare_inputs_calls += 1
                if self._r.raise_in_ms_prepare:
                    raise RuntimeError("fallback model_state.prepare_inputs boom")
                return {}

            def prepare_dummy_inputs(self, nr, nt):
                self._r.ms_prepare_dummy_calls += 1
                if self._r.raise_in_ms_prepare_dummy:
                    raise RuntimeError("dummy model_state.prepare_dummy_inputs boom")
                out = {"positions": torch.zeros(3, nt, dtype=torch.int64)}
                if self._r.stale_key_dummy_override and self.inputs_embeds is not None:
                    out["inputs_embeds"] = self.inputs_embeds[:nt]
                elif self._r.uses_inputs_embeds:
                    out["inputs_embeds"] = self.dummy_inputs_embeds(nt)
                return out

        class _V2Runner:
            uses_inputs_embeds = False
            is_first_pp_rank = True
            vllm_config = NS(
                model_config=NS(enforce_eager=False),
                compilation_config=NS(
                    cudagraph_mode=NS(name="FULL_DECODE_ONLY"),
                    fast_moe_cold_start=False,
                    static_forward_context={},
                ),
                parallel_config=NS(data_parallel_size=1, use_sequence_parallel_moe=False, is_moe_model=False),
            )

            def __init__(self):
                self.dp_size = dp_size
                self.model_state = _V2ModelState(self)
                self.cudagraph_manager = _V2Mgr(self)
                self.req_states = NS()
                self.input_buffers = NS(
                    input_ids=torch.zeros(64, dtype=torch.int64),
                    positions=torch.zeros(64, dtype=torch.int64),
                )
                self.raise_before_dispatch = False
                self.raise_in_make_dummy = False
                self.raise_in_prepare = False
                self.raise_in_ms_prepare = False
                self.raise_in_ms_prepare_dummy = False
                self.ms_prepare_inputs_calls = 0
                self.ms_prepare_dummy_calls = 0
                self.dummy_embeds_calls = 0
                self.active_embeds_calls = 0
                self.uses_inputs_embeds = False
                self.stale_key_dummy_override = False
                self.last_model_inputs = None
                self.zero_token_dispatch = False
                self.skip_attn_direct_nonfull_dummy = False
                self.inject_bad_status_on_run = False
                self.next_attn_metadata = {}
                self.status_slab = torch.zeros(16, dtype=torch.int32)
                self.forward_entered = 0
                self.eager_fallback_entered = 0

            def model(self, **kw):
                self.last_model_inputs = kw
                self.eager_fallback_entered += 1
                if tp_size > 1:
                    dist.all_reduce(torch.ones(1, dtype=torch.int32, device=dev), group=tp_group)
                dist.all_reduce(torch.ones(1, dtype=torch.int32, device=dev), group=cross_dp_embed_group)
                return torch.zeros(self._desc.num_tokens, 16)

            def dispatch_cg_and_sync_dp(self, dummy_run: bool):
                # Real upstream DP-column group collective (separate from EP control!)
                dp_sync = torch.tensor([0 if dummy_run else 1], dtype=torch.int32, device=dev)
                dist.all_reduce(dp_sync, op=dist.ReduceOp.SUM, group=dp_col_group)
                if self.zero_token_dispatch:
                    return (NS(name="NONE"), NS(num_tokens=0))
                return (self._desc.cg_mode, self._desc)

            def prepare_inputs(self, scheduler_output, batch_req_state, batch_desc, num_active_loras=0):
                if self.raise_in_prepare:
                    raise ValueError("active prepare_inputs boom")
                return self._batch

            def prepare_dummy_attn(self, input_batch, valid_state_slots=False):
                return ((), None)

            def execute_model(self, scheduler_output, dummy_run=False, is_profile=False):
                if is_profile or (not dummy_run and getattr(scheduler_output, "total_num_scheduled_tokens", 1) == 0):
                    return ("early_exit", None)
                if self.raise_before_dispatch:
                    raise ValueError("pre-dispatch boom")
                cg_mode, batch_desc = self.dispatch_cg_and_sync_dp(dummy_run)
                if getattr(batch_desc, "num_tokens", 1) == 0:
                    return ("zero_token_exit", None)
                if not dummy_run:
                    batch = self.prepare_inputs(scheduler_output, self._req_state, batch_desc)
                    self.model_state.prepare_attn(batch)
                    if self.uses_inputs_embeds:
                        self.model_state.prepare_inputs_embeds(None, batch, self.req_states)
                else:
                    if self.raise_in_make_dummy:
                        raise RuntimeError("InputBatch.make_dummy boom")
                    dummy_batch = NS(is_dummy=True, is_padding=torch.ones(batch_desc.num_tokens, dtype=torch.bool))
                    if self.skip_attn_direct_nonfull_dummy:
                        # DP-12: direct non-FULL skip-attention dummy bypasses prepare_dummy_attn/prepare_dummy_inputs
                        self.model_state.prepare_inputs(dummy_batch, self.req_states)
                    else:
                        self.prepare_dummy_attn(dummy_batch)
                        if self.uses_inputs_embeds:
                            self.model_state.dummy_inputs_embeds(batch_desc.num_tokens)
                if cg_mode.name == "FULL":
                    self.cudagraph_manager.run_fullgraph(batch_desc)
                else:
                    extra_nf = (
                        self.model_state.prepare_inputs(batch, self.req_states)
                        if not dummy_run
                        else (
                            {}
                            if self.skip_attn_direct_nonfull_dummy
                            else self.model_state.prepare_dummy_inputs(batch_desc.num_reqs, batch_desc.num_tokens)
                        )
                    )
                    self.model(**(extra_nf if isinstance(extra_nf, dict) else {}))
                self.forward_entered += 1
                return ("ok", u_gate.is_pure_decode(), u_gate.current_step_reason())

        u_local_heads = 2
        conv_t = torch.zeros(16, 3, u_local_heads * 384, dtype=torch.bfloat16)
        rec_t = torch.zeros(16, u_local_heads, 128, 128, dtype=torch.float32)
        kda_l0 = NS(
            layer_idx=0,
            num_hidden_layers=60,
            layer_kind="kda",
            _mlp_is_moe=True,
            mhc=True,
            is_mtp_layer=False,
            is_sequence_parallel=False,
            mlp=NS(enable_eplb=False),
            self_attn=NS(
                prefix="l0",
                pcp_size=1,
                kv_cache=(conv_t, rec_t),
                num_heads=u_local_heads * tp_size,
                local_num_heads=u_local_heads,
                head_dim=128,
            ),
        )
        kda_l2 = NS(
            layer_idx=2,
            num_hidden_layers=60,
            layer_kind="kda",
            _mlp_is_moe=True,
            mhc=True,
            is_mtp_layer=False,
            is_sequence_parallel=False,
            mlp=NS(enable_eplb=False),
            self_attn=NS(
                prefix="l2",
                pcp_size=1,
                kv_cache=(conv_t, rec_t),
                num_heads=u_local_heads * tp_size,
                local_num_heads=u_local_heads,
                head_dim=128,
            ),
        )
        u_runner = _V2Runner()
        u_gate = sched_mod.V2SchedulerEvidence(_V2Runner, capture_guard=lambda: True)
        u_gate.install()
        u_pool = NS(
            device=dev,
            get_agree_scratch=lambda: torch.zeros(1, dtype=torch.int32),
            get_preflight_scratch=lambda: torch.zeros(1, dtype=torch.int32),
            _mark_sessions_failed=lambda: None,
            unpin_all_geometries=lambda: None,
        )
        graph_mod = _STACK["mega_kernel_graph"]
        u_ctrl = graph_mod.MegaKernelGraphController(
            runner=u_runner,
            gate=u_gate,
            coordinator=None,
            pool=u_pool,
            layer_entries=[
                (kda_l0, NS(validate_static_once=lambda lyr: None)),
                (kda_l2, NS(validate_static_once=lambda lyr: None)),
            ],
            abi=NS(max_rows_per_source=64, max_total_rows=512),
            world=world_size,
            control_device=dev,
            control_group=control,
            dp_size=dp_size,
            manager_cls=_V2Mgr,
            direct_live_ssm=True,
            fast_full_graph_replay=True,
            dp_async_status_check=True,
            status_check_interval=0,
        )
        u_ctrl.install()
        u_seq = [0]

        def _u_agree(**kw):
            dec = coord_mod.agree_dp_step_unified(
                **kw,
                max_rows_per_source=64,
                max_total_rows=512,
                world=world_size,
                dp_size=dp_size,
                tp_size=tp_size,
                dp_rank=dp_rank,
                device=dev,
                ep_group=control,
                scratch=unified_scratch,
            )
            if dec.accepted:
                u_seq[0] += 1
            return dec

        u_gate.set_dp_unified_agreement(_u_agree, tp_size=tp_size)
        u_gate.set_dp_preflight_hook(u_ctrl.prepare_dp_unified_preflight)
        u_gate.attach_dp_step_hooks(u_runner)
        try:

            class _HashDesc:
                def __init__(self, mode_name: str, num_reqs: int, num_tokens: int):
                    self.cg_mode = NS(name=mode_name)
                    self.num_ubatches = 1
                    self.num_active_loras = 0
                    self.num_reqs = num_reqs
                    self.num_tokens = num_tokens
                    self.uniform_token_count = 1

            full_desc = _HashDesc("FULL", 8, 8)
            none_desc = _HashDesc("NONE", 4, 4)
            u_plan = graph_mod.FullGraphPlan(
                desc=full_desc,
                padded_rows=8,
                tokens_per_req=1,
                padded_tokens=8,
                stream_ptr=0,
                bucket_key=(8, 1),
                bucket=NS(set_active_rows=lambda n: None),
                layer_bindings={},
                conv_slots_i64=torch.zeros(8, dtype=torch.int64),
                rec_init_slots_i64=torch.zeros(8, dtype=torch.int64),
                conv_offsets_i64=None,
                spec_rec_slots_i64=None,
                layer_slot_groups={0: "g0", 2: "g0"},
                slot_groups={
                    "g0": graph_mod.SlotGroupBuffers(
                        conv_slots_i64=torch.zeros(8, dtype=torch.int64),
                        rec_init_slots_i64=torch.zeros(8, dtype=torch.int64),
                        conv_offsets_i64=None,
                        spec_rec_slots_i64=None,
                        state_indices_i32=torch.full((8, 2), -1, dtype=torch.int32),
                    )
                },
                status_slab_view=u_runner.status_slab,
                direct_live_ssm=True,
                verified_once=False,
                replay_count=0,
                group_rep_layers=[(kda_l0, None)],
                rep_live_ptrs={
                    0: (int(conv_t.data_ptr()), int(rec_t.data_ptr())),
                    2: (int(conv_t.data_ptr()), int(rec_t.data_ptr())),
                },
            )
            u_ctrl._plans[full_desc] = u_plan

            def _make_valid_meta(actual_n: int):
                s = torch.arange(actual_n, dtype=torch.int64)
                q = torch.arange(actual_n + 1, dtype=torch.int32)
                m = NS(
                    pcp_context=None,
                    num_prefills=0,
                    num_spec_decodes=0,
                    num_decodes=actual_n,
                    num_actual_tokens=actual_n,
                    num_decode_tokens=actual_n,
                    non_spec_query_start_loc=q,
                    non_spec_decode_metadata=NS(causal_conv1d=NS(cache_indices=s)),
                    non_spec_state_indices_tensor=s,
                )
                return {"l0": m, "l2": m}

            actual_n = 5 if dp_rank == 0 else 3
            s_out, r_st, _, b_in = _make_sched_step(req_prefix=f"u{dp_rank}", actual_rows=actual_n, physical_rows=8)
            u_runner._req_state, u_runner._desc, u_runner._batch = r_st, full_desc, b_in
            u_runner.next_attn_metadata = _make_valid_meta(actual_n)

            with patch.object(dist, "all_reduce", side_effect=_counting_all_reduce):
                # Step 1 (unverified plan): 1 unified pre-forward EP Gloo + 1 step-1 sync status EP Gloo = 2 total!
                ep_gloo_counts[0] = 0
                res1 = u_runner.execute_model(s_out, dummy_run=False, is_profile=False)
                assert res1[0] == "ok" and res1[1] is True, (rank, res1)
                assert ep_gloo_counts[0] == 2, (rank, ep_gloo_counts[0])
                assert u_plan.verified_once is True and u_plan.replay_count == 1 and u_seq[0] == 1

                # Step 2 (verified plan, dp_async_status_check=True): EXACTLY 1 EP Gloo total!
                ep_gloo_counts[0] = 0
                res2 = u_runner.execute_model(s_out, dummy_run=False, is_profile=False)
                assert res2[0] == "ok" and res2[1] is True, (rank, res2)
                assert ep_gloo_counts[0] == 1, f"expected 1 steady-state EP Gloo, got {ep_gloo_counts[0]}"
                assert u_plan.replay_count == 2 and u_seq[0] == 2

                # DP-01: Rank 1 has bad post-prepare_inputs attn_metadata -> 2 EP Gloo (unified vote + CR-11 barrier),
                # ALL ranks fall back cleanly and prepare_inputs runs exactly once (cached from barrier)!
                ep_gloo_counts[0] = 0
                ms_before = u_runner.ms_prepare_inputs_calls
                u_runner.next_attn_metadata = {} if rank == 1 else _make_valid_meta(actual_n)
                res_bad_meta = u_runner.execute_model(s_out, dummy_run=False, is_profile=False)
                assert res_bad_meta[1] is False and ep_gloo_counts[0] == 2, (rank, res_bad_meta, ep_gloo_counts[0])
                assert u_runner.ms_prepare_inputs_calls == ms_before + 1
                assert u_plan.replay_count == 2  # fallback must NOT increment replay_count!
                u_runner.next_attn_metadata = _make_valid_meta(actual_n)

                # CR-11: Rejected FULL step where active rank 0 raises inside model_state.prepare_inputs ->
                # ALL ranks abort cleanly and ZERO ranks enter model forward or graph replay!
                ep_gloo_counts[0] = 0
                eager_before = u_runner.eager_fallback_entered
                orig_before_cr11 = u_runner.cudagraph_manager.orig_run_calls
                u_runner.next_attn_metadata = {} if rank == 1 else _make_valid_meta(actual_n)
                u_runner.raise_in_ms_prepare = rank == 0
                caught_cr11 = False
                try:
                    u_runner.execute_model(s_out, dummy_run=False, is_profile=False)
                except coord_mod.MegaKernelCollectiveError:
                    caught_cr11 = True
                assert caught_cr11 and ep_gloo_counts[0] == 2, (rank, caught_cr11, ep_gloo_counts[0])
                assert u_runner.eager_fallback_entered == eager_before
                assert u_runner.cudagraph_manager.orig_run_calls == orig_before_cr11
                u_runner.raise_in_ms_prepare = False
                u_runner.next_attn_metadata = _make_valid_meta(actual_n)

                # DP-02a / CR-01:
                # (1) Uncaptured native desc missing from _plans & _captured_mk_descs -> unanimous clean fallback
                # (2) Captured MK desc (in _captured_mk_descs) losing its live plan on rank 1 -> coordinated abort!
                ep_gloo_counts[0] = 0
                if rank == 1:
                    u_ctrl._plans.pop(full_desc)
                res_no_plan = u_runner.execute_model(s_out, dummy_run=False, is_profile=False)
                assert res_no_plan[1] is False and ep_gloo_counts[0] == 2, (rank, res_no_plan, ep_gloo_counts[0])
                assert u_plan.replay_count == 2
                # Mark full_desc captured with MK while plan is missing on rank 1 -> ALL abort, 0 graph runs!
                ep_gloo_counts[0] = 0
                orig_runs_before = u_runner.cudagraph_manager.orig_run_calls
                u_ctrl._captured_mk_descs.add(full_desc)
                caught_missing_mk = False
                try:
                    u_runner.execute_model(s_out, dummy_run=False, is_profile=False)
                except coord_mod.MegaKernelCollectiveError:
                    caught_missing_mk = True
                assert caught_missing_mk and ep_gloo_counts[0] == 1
                assert u_runner.cudagraph_manager.orig_run_calls == orig_runs_before
                u_ctrl._captured_mk_descs.discard(full_desc)
                if rank == 1:
                    u_ctrl._plans[full_desc] = u_plan

                # DP-02b: Rank 1 has verified_once=False while peers verified -> global sync -> ALL 2 Gloo!
                ep_gloo_counts[0] = 0
                if rank == 1:
                    u_plan.verified_once = False
                res_skew = u_runner.execute_model(s_out, dummy_run=False, is_profile=False)
                assert res_skew[1] is True and ep_gloo_counts[0] == 2 and u_plan.verified_once is True
                assert u_plan.replay_count == 3

                # DP-04 + DP-12: zero-token descriptor exit -> 0 EP Gloo votes!
                ep_gloo_counts[0] = 0
                u_runner.zero_token_dispatch = True
                assert u_runner.execute_model(s_out, dummy_run=False, is_profile=False)[0] == "zero_token_exit"
                assert ep_gloo_counts[0] == 0
                u_runner.zero_token_dispatch = False

                # DP-12: frameless capture prepare_dummy_inputs -> 0 EP Gloo votes!
                ep_gloo_counts[0] = 0
                u_runner.model_state.prepare_dummy_inputs(8, 8)
                assert ep_gloo_counts[0] == 0

                # Mixed active + dummy FULL T=1 step -> FULL ACLGraph replay on ALL ranks in 1 EP Gloo!
                # Dummy DP1 stages actual_rows=0 (all (-1,-1) padding rows, zero KV/SSM mutation).
                ep_gloo_counts[0] = 0
                res_mix = u_runner.execute_model(s_out, dummy_run=(dp_rank == 1), is_profile=False)
                assert res_mix[0] == "ok" and res_mix[1] is True and ep_gloo_counts[0] == 1, (
                    rank,
                    res_mix,
                    ep_gloo_counts[0],
                )
                assert u_plan.replay_count == 4
                if dp_rank == 1:
                    assert bool(torch.all(u_plan.slot_groups["g0"].state_indices_i32 == -1).item())
                else:
                    assert bool(torch.all(u_plan.slot_groups["g0"].state_indices_i32[:actual_n] >= 0).item())
                    assert bool(torch.all(u_plan.slot_groups["g0"].state_indices_i32[actual_n:] == -1).item())

                # All-dummy FULL step (no active DP rank) -> STILL rejected to eager fallback (2 EP Gloo)!
                ep_gloo_counts[0] = 0
                res_all_dummy = u_runner.execute_model(s_out, dummy_run=True, is_profile=False)
                assert (
                    res_all_dummy[1] is False
                    and res_all_dummy[2] == "full_graph_eager_fallback"
                    and ep_gloo_counts[0] == 2
                ), (rank, res_all_dummy, ep_gloo_counts[0])

                # CR-11 (rejected mixed active + dummy FULL, e.g. bad active metadata): active rank 0 raises
                # in fallback model_state.prepare_inputs -> ALL ranks (incl. dummy DP1!) abort with 0 forwards!
                ep_gloo_counts[0] = 0
                eager_before_mix = u_runner.eager_fallback_entered
                u_runner.next_attn_metadata = {} if dp_rank == 0 else _make_valid_meta(actual_n)
                u_runner.raise_in_ms_prepare = rank == 0
                caught_cr11_mix = False
                try:
                    u_runner.execute_model(s_out, dummy_run=(dp_rank == 1), is_profile=False)
                except coord_mod.MegaKernelCollectiveError:
                    caught_cr11_mix = True
                assert caught_cr11_mix and ep_gloo_counts[0] == 2
                assert u_runner.eager_fallback_entered == eager_before_mix
                u_runner.raise_in_ms_prepare = False
                u_runner.next_attn_metadata = _make_valid_meta(actual_n)

                # H3 (uses_inputs_embeds=True, mixed active/dummy FULL T=1):
                # Multimodal GLM-5.3-Flash (uses_inputs_embeds=True) replays FULL ACLGraph on ALL ranks
                # (including dummy DP1 with actual_rows=0) in 1 EP Gloo with 1 dummy_inputs_embeds call!
                u_runner.uses_inputs_embeds = True
                u_runner.model_state.inputs_embeds = torch.ones(64, 16, dtype=torch.bfloat16)
                ep_gloo_counts[0] = 0
                de_before_ok = u_runner.dummy_embeds_calls
                eager_before_ok = u_runner.eager_fallback_entered
                res_mm_ok = u_runner.execute_model(s_out, dummy_run=(dp_rank == 1), is_profile=False)
                assert res_mm_ok[0] == "ok" and res_mm_ok[1] is True and ep_gloo_counts[0] == 1, (
                    rank,
                    res_mm_ok,
                    ep_gloo_counts[0],
                )
                assert u_runner.eager_fallback_entered == eager_before_ok
                if dp_rank == 1:
                    assert u_runner.dummy_embeds_calls == de_before_ok + 1
                    assert bool(torch.all(u_plan.slot_groups["g0"].state_indices_i32 == -1).item())
                else:
                    assert bool(torch.all(u_plan.slot_groups["g0"].state_indices_i32[:actual_n] >= 0).item())
                    assert bool(torch.all(u_plan.slot_groups["g0"].state_indices_i32[actual_n:] == -1).item())

                # CR-11 + CR-12 (uses_inputs_embeds=True, REJECTED mixed active/dummy FULL):
                # Active rejects via missing metadata -> active gets 4.0, dummy gets 2.0 + 3D positions
                # with 1 embed & 1 prepare call!
                u_runner.next_attn_metadata = {} if dp_rank == 0 else _make_valid_meta(actual_n)
                de_before = u_runner.dummy_embeds_calls
                pdi_before = u_runner.ms_prepare_dummy_calls
                res_mm_mix = u_runner.execute_model(s_out, dummy_run=(dp_rank == 1), is_profile=False)
                assert res_mm_mix[1] is False and res_mm_mix[2] == "full_graph_eager_fallback"
                if dp_rank == 0:
                    assert float(u_runner.last_model_inputs["inputs_embeds"][0, 0]) == 4.0
                else:
                    assert u_runner.dummy_embeds_calls == de_before + 1
                    assert u_runner.ms_prepare_dummy_calls == pdi_before + 1
                    assert u_runner.last_model_inputs["positions"].shape == (3, 8)
                    assert float(u_runner.last_model_inputs["inputs_embeds"][0, 0]) == 2.0
                u_runner.next_attn_metadata = _make_valid_meta(actual_n)

                # (a2) CR-12: Non-FULL (NONE) dummy returning stale inputs_embeds key (1.0) without calling helper ->
                #      cached override replaces stale key with fresh 2.0 from dummy_inputs_embeds!
                u_runner._desc = none_desc
                u_runner.stale_key_dummy_override = True
                res_nf_stale = u_runner.execute_model(s_out, dummy_run=(dp_rank == 1), is_profile=False)
                assert res_nf_stale[1] is False
                if dp_rank == 1:
                    assert float(u_runner.last_model_inputs["inputs_embeds"][0, 0]) == 2.0
                    assert u_runner.last_model_inputs["positions"].shape == (3, 4)
                u_runner.stale_key_dummy_override = False

                # (a3) CR-11: All-active ACCEPTED eager (NONE) step with uses_inputs_embeds=True where rank 0
                #      raises in model_state.prepare_inputs -> ALL ranks abort BEFORE embeddings or forward!
                s_e, r_e, _, b_e = _make_sched_step(req_prefix=f"e{dp_rank}", actual_rows=4, physical_rows=4)
                u_runner._req_state, u_runner._batch = r_e, b_e
                eager_before_acc = u_runner.eager_fallback_entered
                ae_before_acc = u_runner.active_embeds_calls
                u_runner.raise_in_ms_prepare = rank == 0
                caught_acc_eager = False
                try:
                    u_runner.execute_model(s_e, dummy_run=False, is_profile=False)
                except coord_mod.MegaKernelCollectiveError:
                    caught_acc_eager = True
                assert caught_acc_eager
                assert u_runner.eager_fallback_entered == eager_before_acc
                assert u_runner.active_embeds_calls == ae_before_acc
                u_runner.raise_in_ms_prepare = False
                u_runner._req_state, u_runner._desc, u_runner._batch = r_st, full_desc, b_in

                # (b) Dummy-only prepare_dummy_inputs exception with uses_inputs_embeds=True on rejected FULL ->
                #     ALL ranks abort BEFORE embeddings or forward!
                u_runner.next_attn_metadata = {} if dp_rank == 0 else _make_valid_meta(actual_n)
                eager_before_d = u_runner.eager_fallback_entered
                de_before_d = u_runner.dummy_embeds_calls
                ae_before_d = u_runner.active_embeds_calls
                u_runner.raise_in_ms_prepare_dummy = rank == world_size - 1
                caught_dummy_full = False
                try:
                    u_runner.execute_model(s_out, dummy_run=(dp_rank == 1), is_profile=False)
                except coord_mod.MegaKernelCollectiveError:
                    caught_dummy_full = True
                assert caught_dummy_full
                assert u_runner.eager_fallback_entered == eager_before_d
                assert u_runner.dummy_embeds_calls == de_before_d
                assert u_runner.active_embeds_calls == ae_before_d
                u_runner.raise_in_ms_prepare_dummy = False
                u_runner.next_attn_metadata = _make_valid_meta(actual_n)

                # (c) Dummy-only prepare_dummy_inputs exception on non-FULL (NONE) with uses_inputs_embeds=True ->
                #     ALL ranks abort BEFORE embeddings or forward!
                u_runner._desc = none_desc
                eager_before_nf = u_runner.eager_fallback_entered
                de_before_nf = u_runner.dummy_embeds_calls
                ae_before_nf = u_runner.active_embeds_calls
                u_runner.raise_in_ms_prepare_dummy = rank == world_size - 1
                caught_dummy_nf_mm = False
                try:
                    u_runner.execute_model(s_out, dummy_run=(dp_rank == 1), is_profile=False)
                except coord_mod.MegaKernelCollectiveError:
                    caught_dummy_nf_mm = True
                assert caught_dummy_nf_mm
                assert u_runner.eager_fallback_entered == eager_before_nf
                assert u_runner.dummy_embeds_calls == de_before_nf
                assert u_runner.active_embeds_calls == ae_before_nf
                u_runner.raise_in_ms_prepare_dummy = False

                # (d) Dummy-only prepare_dummy_inputs exception on non-FULL (NONE) with uses_inputs_embeds=False ->
                #     ALL ranks abort in 1 EP Gloo with 0 forward calls!
                u_runner.uses_inputs_embeds = False
                ep_gloo_counts[0] = 0
                eager_before_nf0 = u_runner.eager_fallback_entered
                u_runner.raise_in_ms_prepare_dummy = rank == world_size - 1
                caught_dummy_nf0 = False
                try:
                    u_runner.execute_model(s_out, dummy_run=(dp_rank == 1), is_profile=False)
                except coord_mod.MegaKernelCollectiveError:
                    caught_dummy_nf0 = True
                assert caught_dummy_nf0 and ep_gloo_counts[0] == 1
                assert u_runner.eager_fallback_entered == eager_before_nf0
                u_runner.raise_in_ms_prepare_dummy = False
                u_runner._desc = full_desc

                # DP-12: direct non-FULL skip-attention dummy hitting model_state.prepare_inputs -> 1 EP Gloo!
                ep_gloo_counts[0] = 0
                u_runner._desc = none_desc
                u_runner.skip_attn_direct_nonfull_dummy = True
                res_skip = u_runner.execute_model(s_out, dummy_run=(dp_rank == 1), is_profile=False)
                assert res_skip[1] is False and res_skip[2] == "dp_rank_dummy_run" and ep_gloo_counts[0] == 1, (
                    rank,
                    res_skip,
                    ep_gloo_counts[0],
                )
                u_runner.skip_attn_direct_nonfull_dummy = False
                u_runner._desc = full_desc

                # DP-04: dummy rank throws after dispatch in InputBatch.make_dummy -> ALL abort with 1 Gloo!
                ep_gloo_counts[0] = 0
                fwd_before = u_runner.forward_entered
                u_runner.raise_in_make_dummy = rank == world_size - 1
                caught_dummy_boom = False
                try:
                    u_runner.execute_model(s_out, dummy_run=(dp_rank == 1), is_profile=False)
                except coord_mod.MegaKernelCollectiveError:
                    caught_dummy_boom = True
                assert caught_dummy_boom and ep_gloo_counts[0] == 1 and u_runner.forward_entered == fwd_before
                u_runner.raise_in_make_dummy = False

                # DP-04: pre-dispatch exception on ALL ranks -> 0 EP Gloo votes!
                ep_gloo_counts[0] = 0
                u_runner.raise_before_dispatch = True
                caught_pre = False
                try:
                    u_runner.execute_model(s_out, dummy_run=False, is_profile=False)
                except ValueError:
                    caught_pre = True
                assert caught_pre and ep_gloo_counts[0] == 0
                u_runner.raise_before_dispatch = False

                # DP-05/06/07: async status fail on rank 0 -> 1 Gloo on replay, ALL abort next step!
                ep_gloo_counts[0] = 0
                u_runner.inject_bad_status_on_run = rank == 0
                res_async_bad = u_runner.execute_model(s_out, dummy_run=False, is_profile=False)
                assert res_async_bad[1] is True and ep_gloo_counts[0] == 1
                u_runner.inject_bad_status_on_run = False
                # Next step (even mixed dummy!) catches rank 0 sticky async error in its 1 EP Gloo and aborts ALL!
                ep_gloo_counts[0] = 0
                caught_async_abort = False
                try:
                    u_runner.execute_model(s_out, dummy_run=(dp_rank == 1), is_profile=False)
                except coord_mod.MegaKernelCollectiveError:
                    caught_async_abort = True
                assert caught_async_abort and ep_gloo_counts[0] == 1
        finally:
            try:
                u_ctrl.close()
            except coord_mod.MegaKernelCollectiveError:
                assert rank == 0, "CR-05: only rank 0 had a sticky async status error at teardown"
            u_gate.uninstall()
    finally:
        dist.destroy_process_group()


def _dp1_cr01_worker(rank: int, store_file: str) -> None:
    """Real 2-rank (DP=1, TP=2) Gloo verification of asymmetric captured-plan loss (CR-01)."""
    dist.init_process_group(
        "gloo",
        init_method=f"file://{store_file}",
        rank=rank,
        world_size=2,
        timeout=datetime.timedelta(seconds=30),
    )
    try:
        control = dist.new_group(ranks=[0, 1], backend="gloo")
        dev = torch.device("cpu")
        graph_mod = _STACK["mega_kernel_graph"]

        class _Desc:
            def __init__(self, tag: str):
                self.tag = tag
                self.cg_mode = NS(name="FULL")
                self.num_ubatches = 1
                self.num_active_loras = 0
                self.num_reqs = 4
                self.num_tokens = 4
                self.uniform_token_count = 1

        class _Mgr:
            def __init__(self, r, *, do_tp_collective: bool = True):
                self.model_runner = r
                self.do_tp_collective = do_tp_collective
                self.orig_runs = 0

            def capture(self, *a, **k):
                return None

            def run_fullgraph(self, desc):
                self.orig_runs += 1
                if self.do_tp_collective:
                    dist.all_reduce(torch.ones(1, dtype=torch.int32, device=dev), group=control)
                return torch.zeros(4, 16)

        class _Runner:
            vllm_config = NS(
                model_config=NS(enforce_eager=False),
                compilation_config=NS(
                    cudagraph_mode=NS(name="FULL_DECODE_ONLY"),
                    fast_moe_cold_start=False,
                    static_forward_context={},
                ),
                parallel_config=NS(data_parallel_size=1, use_sequence_parallel_moe=False, is_moe_model=False),
            )

            def __init__(self):
                self.cudagraph_manager = _Mgr(self)
                self.model_state = NS(attn_metadata={})

            def prepare_inputs(self, scheduler_output, batch_req_state, batch_desc, num_active_loras=0):
                return self._batch

            def execute_model(self, scheduler_output, dummy_run=False, is_profile=False):
                self.prepare_inputs(scheduler_output, self._req_state, self._desc)
                return self.cudagraph_manager.run_fullgraph(self._desc)

        conv_t = torch.zeros(8, 3, 2 * 384, dtype=torch.bfloat16)
        rec_t = torch.zeros(8, 2, 128, 128, dtype=torch.float32)
        l0 = NS(
            layer_idx=0,
            num_hidden_layers=60,
            layer_kind="kda",
            _mlp_is_moe=True,
            mhc=True,
            is_mtp_layer=False,
            is_sequence_parallel=False,
            mlp=NS(enable_eplb=False),
            self_attn=NS(
                prefix="l0",
                pcp_size=1,
                kv_cache=(conv_t, rec_t),
                num_heads=4,
                local_num_heads=2,
                head_dim=128,
            ),
        )
        s_idx = torch.tensor([0, 1], dtype=torch.int64)
        q_loc = torch.tensor([0, 1, 2], dtype=torch.int32)
        valid_meta = {
            "l0": NS(
                pcp_context=None,
                num_prefills=0,
                num_spec_decodes=0,
                num_decodes=2,
                num_actual_tokens=2,
                num_decode_tokens=2,
                non_spec_query_start_loc=q_loc,
                non_spec_decode_metadata=NS(causal_conv1d=NS(cache_indices=s_idx)),
                non_spec_state_indices_tensor=s_idx,
            )
        }
        s_out, r_st, _, b_in = _make_sched_step(req_prefix="dp1", actual_rows=2, physical_rows=4)

        def _make_plan(d, *, verified_once: bool, replay_count: int):
            return graph_mod.FullGraphPlan(
                desc=d,
                padded_rows=4,
                tokens_per_req=1,
                padded_tokens=4,
                stream_ptr=0,
                bucket_key=(4, 1),
                bucket=NS(set_active_rows=lambda n: None),
                layer_bindings={},
                conv_slots_i64=torch.zeros(4, dtype=torch.int64),
                rec_init_slots_i64=torch.zeros(4, dtype=torch.int64),
                conv_offsets_i64=None,
                spec_rec_slots_i64=None,
                layer_slot_groups={0: "g0"},
                slot_groups={
                    "g0": graph_mod.SlotGroupBuffers(
                        conv_slots_i64=torch.zeros(4, dtype=torch.int64),
                        rec_init_slots_i64=torch.zeros(4, dtype=torch.int64),
                        conv_offsets_i64=None,
                        spec_rec_slots_i64=None,
                        state_indices_i32=torch.full((4, 2), -1, dtype=torch.int32),
                    )
                },
                status_slab_view=torch.zeros(16, dtype=torch.int32),
                direct_live_ssm=True,
                verified_once=verified_once,
                replay_count=replay_count,
                group_rep_layers=[(l0, None)],
                rep_live_ptrs={0: (int(conv_t.data_ptr()), int(rec_t.data_ptr()))},
            )

        # Case A: Ordinary DP=1, TP=2 (fast_full_graph_replay=False), rank 0 loses live plan ->
        # BOTH ranks abort before run_fullgraph (with real TP collective inside run_fullgraph!), ZERO orig_run!
        gate_a = sched_mod.V2SchedulerEvidence(_Runner, capture_guard=lambda: True)
        gate_a.install()
        gate_a.set_step_agreement(
            lambda acc, dig, rows, err=None: coord_mod.agree_decode_step_contract(
                acc, rows, dig, 64, 128, 2, dev, control, local_error=err
            )[0]
        )
        r_a = _Runner()
        r_a.model_state.attn_metadata = valid_meta
        d_a = _Desc("ordinary")
        r_a._req_state, r_a._desc, r_a._batch = r_st, d_a, b_in
        ctrl_a = graph_mod.MegaKernelGraphController(
            runner=r_a,
            gate=gate_a,
            coordinator=None,
            pool=NS(
                device=dev,
                get_agree_scratch=lambda: torch.zeros(1, dtype=torch.int32),
                get_preflight_scratch=lambda: torch.zeros(1, dtype=torch.int32),
                _mark_sessions_failed=lambda: None,
                unpin_all_geometries=lambda: None,
            ),
            layer_entries=[(l0, NS(validate_static_once=lambda lyr: None))],
            abi=NS(max_rows_per_source=64, max_total_rows=128),
            world=2,
            control_device=dev,
            control_group=control,
            dp_size=1,
            manager_cls=_Mgr,
            direct_live_ssm=True,
            fast_full_graph_replay=False,
        )
        ctrl_a.install()
        try:
            ctrl_a._captured_mk_descs.add(d_a)
            if rank == 1:
                ctrl_a._plans[d_a] = _make_plan(d_a, verified_once=False, replay_count=0)
            caught_a = False
            try:
                r_a.execute_model(s_out, dummy_run=False, is_profile=False)
            except coord_mod.MegaKernelCollectiveError:
                caught_a = True
            assert caught_a, f"rank {rank} failed to abort on DP=1 ordinary captured-plan loss"
            assert r_a.cudagraph_manager.orig_runs == 0
        finally:
            ctrl_a.close()
            gate_a.uninstall()

        # Case B1: Verified fast replay DP=1, TP=2 WITH steady_state_predicate on interval step (interval=2, next=2):
        # BOTH ranks enter 35-word agree_decode_step_contract -> BOTH abort cleanly, ZERO orig_run!
        gate_b = sched_mod.V2SchedulerEvidence(_Runner, capture_guard=lambda: True)
        gate_b.install()
        gate_b.set_step_agreement(
            lambda acc, dig, rows, err=None: coord_mod.agree_decode_step_contract(
                acc, rows, dig, 64, 128, 2, dev, control, local_error=err
            )[0]
        )
        r_b = _Runner()
        r_b.model_state.attn_metadata = valid_meta
        d_b = _Desc("fast_interval")
        r_b._req_state, r_b._desc, r_b._batch = r_st, d_b, b_in
        ctrl_b = graph_mod.MegaKernelGraphController(
            runner=r_b,
            gate=gate_b,
            coordinator=None,
            pool=NS(
                device=dev,
                get_agree_scratch=lambda: torch.zeros(1, dtype=torch.int32),
                get_preflight_scratch=lambda: torch.zeros(1, dtype=torch.int32),
                _mark_sessions_failed=lambda: None,
                unpin_all_geometries=lambda: None,
            ),
            layer_entries=[(l0, NS(validate_static_once=lambda lyr: None))],
            abi=NS(max_rows_per_source=64, max_total_rows=128),
            world=2,
            control_device=dev,
            control_group=control,
            dp_size=1,
            manager_cls=_Mgr,
            direct_live_ssm=True,
            fast_full_graph_replay=True,
            status_check_interval=2,
        )
        ctrl_b.install()
        gate_b.set_steady_state_predicate(ctrl_b.is_verified_fast_replay)
        try:
            ctrl_b._captured_mk_descs.add(d_b)
            ctrl_b._verified_fast_descs[d_b] = 1
            if rank == 1:
                ctrl_b._plans[d_b] = _make_plan(d_b, verified_once=True, replay_count=1)
            caught_b = False
            try:
                r_b.execute_model(s_out, dummy_run=False, is_profile=False)
            except coord_mod.MegaKernelCollectiveError:
                caught_b = True
            assert caught_b, f"rank {rank} failed to abort on DP=1 fast interval captured-plan loss"
            assert r_b.cudagraph_manager.orig_runs == 0

            # Case B2: Verified fast replay DP=1, TP=2 WITHOUT steady_state_predicate (skip_steady_state=False):
            # dp1_plan_guard catches lost plan in 35-word agreement -> BOTH abort cleanly, ZERO orig_run!
            gate_b.set_steady_state_predicate(None)
            caught_b2 = False
            try:
                r_b.execute_model(s_out, dummy_run=False, is_profile=False)
            except coord_mod.MegaKernelCollectiveError:
                caught_b2 = True
            assert caught_b2, f"rank {rank} failed to abort without steady_state_predicate"
            assert r_b.cudagraph_manager.orig_runs == 0

            # Case C: Verified zero-Gloo fast replay (skip_steady_state=True, interval=0):
            # Rank 0 skips unmatched 35-word agree and unmatched preflight, aborts locally with 0 orig_run!
            gate_b.set_steady_state_predicate(ctrl_b.is_verified_fast_replay)
            r_b.cudagraph_manager.do_tp_collective = False
            ctrl_b.status_check_interval = 0
            ctrl_b._verified_fast_descs[d_b] = 2
            if rank == 1:
                ctrl_b._plans[d_b].replay_count = 2
            if rank == 0:
                caught_c = False
                try:
                    r_b.execute_model(s_out, dummy_run=False, is_profile=False)
                except coord_mod.MegaKernelCollectiveError:
                    caught_c = True
                assert caught_c and r_b.cudagraph_manager.orig_runs == 0
            else:
                out_c = r_b.execute_model(s_out, dummy_run=False, is_profile=False)
                assert out_c.shape == (4, 16)
        finally:
            ctrl_b.close()
            gate_b.uninstall()
    finally:
        dist.destroy_process_group()


def run_dp1_cr01_case() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        store_file = str(Path(tmp) / "gloo_store_dp1")
        mp.spawn(_dp1_cr01_worker, args=(store_file,), nprocs=2, join=True)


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
    if len(sys.argv) >= 2 and sys.argv[1] == "dp1_cr01":
        run_dp1_cr01_case()
        print("DP1_CR01_GLOO_WORKER_PASS world=2 tp=2 dp=1")
    else:
        w = int(sys.argv[1])
        t = int(sys.argv[2])
        run_case(w, t)
        print(f"DP_TP_EP_GLOO_WORKER_PASS world={w} tp={t} dp={w // t}")
