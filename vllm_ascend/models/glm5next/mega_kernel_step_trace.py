# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Optional vLLM V2 Decode device-event tracing (eager and ACLGraph) for model A/B experiments."""

from __future__ import annotations

import torch
import torch.distributed as dist

from vllm_ascend.models.glm5next.mega_kernel_collectives import (
    agree_decode_step,
    agree_dp_execute_mode,
    agree_dp_step_unified,
    agree_dp_tp_ep_step_contract,
    agree_dp_tp_ep_topology,
    agree_or_abort,
    dp_unified_step_scratch_numel,
    sync_dp_mixed_prepare_error,
    validate_dp_tp_ep_topology,
)


def install_decode_step_trace(runner, gate, config, *, group_agreed):
    """Install per-rank timing on real runner steps after model loading.

    The timed boundary ends at hidden states, excludes logits/sampling, and is
    complete only when the caller has independently verified the event stream
    joins the needed communication dependencies. No per-step synchronization.
    """
    from vllm.distributed.parallel_state import get_ep_group, get_pp_group, get_tp_group

    from vllm_ascend.models.glm5next.mega_kernel_step_events import V2DecodeStepHook

    if not dist.is_initialized():
        raise RuntimeError("distributed group is required for Decode step matching")
    world = dist.get_world_size()
    rank = dist.get_rank()
    members = list(range(world))

    local_error: Exception | None = None
    pp_world = 0
    tp_ranks: list[int] = []
    ep_ranks: list[int] = []
    wrapper_tp_rank = None
    try:
        if not config.decode_step_output_join_attested:
            raise ValueError("Decode timing requires verified output/communication stream joining")
        enforce_eager = getattr(runner.vllm_config.model_config, "enforce_eager", None)
        cg_mode_name = getattr(
            getattr(getattr(runner.vllm_config, "compilation_config", None), "cudagraph_mode", None),
            "name",
            "NONE",
        )
        if cg_mode_name not in ("NONE", "PIECEWISE", "FULL", "FULL_DECODE_ONLY", "FULL_AND_PIECEWISE"):
            raise ValueError(f"unsupported cudagraph_mode for Decode timing integration: {cg_mode_name}")
        if enforce_eager is True and cg_mode_name != "NONE":
            raise ValueError("inconsistent enforce_eager and cudagraph_mode for Decode timing integration")
        pp_world = get_pp_group().world_size
        tp_group_wrapper = get_tp_group()
        tp_ranks = dist.get_process_group_ranks(tp_group_wrapper.device_group)
        ep_ranks = dist.get_process_group_ranks(get_ep_group().device_group)
        wrapper_tp_rank = getattr(tp_group_wrapper, "rank_in_group", None)
    except Exception as exc:
        local_error = exc

    if not group_agreed:
        control = dist.new_group(ranks=members, backend="gloo")
        control_device = torch.device("cpu")
        dp_size, tp_size, dp_rank, tp_rank, tp_partition = agree_dp_tp_ep_topology(
            pp_world=pp_world,
            tp_ranks=tp_ranks,
            ep_ranks=ep_ranks,
            rank=rank,
            world=world,
            control_group=control,
            local_tp_rank=wrapper_tp_rank,
            local_error=local_error,
        )
        if dp_size == 1:

            def agree_step(eligible, digest, local_error=None):
                return agree_decode_step(eligible, digest, control_device, control, local_error=local_error)

            gate.set_step_agreement(agree_step)

        elif hasattr(gate, "set_dp_unified_agreement"):
            trace_scratch = torch.zeros(
                dp_unified_step_scratch_numel(dp_size, tp_size), dtype=torch.int32, device=control_device
            )

            def agree_trace_dp_unified(
                *,
                is_dummy,
                accepted,
                execution_mode,
                rows,
                tokens_per_req,
                padded_tokens,
                need_sync_status=True,
                has_full_plan=False,
                tp_fingerprint_words=None,
                local_error=None,
            ):
                return agree_dp_step_unified(
                    is_dummy=is_dummy,
                    accepted=accepted,
                    execution_mode=execution_mode,
                    rows=rows,
                    tokens_per_req=tokens_per_req,
                    padded_tokens=padded_tokens,
                    max_rows_per_source=2**30,
                    max_total_rows=2**30,
                    world=world,
                    dp_size=dp_size,
                    tp_size=tp_size,
                    dp_rank=dp_rank,
                    device=control_device,
                    ep_group=control,
                    need_sync_status=need_sync_status,
                    has_full_plan=has_full_plan,
                    tp_fingerprint_words=tp_fingerprint_words,
                    scratch=trace_scratch,
                    local_error=local_error,
                )

            gate.set_dp_unified_agreement(agree_trace_dp_unified, tp_size=tp_size)
            if hasattr(gate, "set_dp_fallback_hooks"):
                gate.set_dp_fallback_hooks(
                    None,
                    lambda err: agree_or_abort(
                        err,
                        control_device,
                        control,
                        "DP trace post-vote input preparation",
                    ),
                )
            if hasattr(gate, "attach_dp_step_hooks"):
                gate.attach_dp_step_hooks(runner)

        else:
            tp_control = None
            if tp_size > 1:
                tp_control_groups = [dist.new_group(ranks=g, backend="gloo") for g in tp_partition]
                tp_control = tp_control_groups[dp_rank]
            gate.set_dp_execute_gate(lambda local_dummy: agree_dp_execute_mode(local_dummy, control_device, control))
            if hasattr(gate, "set_dp_mixed_prepare_sync"):
                gate.set_dp_mixed_prepare_sync(
                    lambda local_error: sync_dp_mixed_prepare_error(local_error, control_device, control)
                )
            if hasattr(gate, "attach_mixed_dummy_hooks"):
                gate.attach_mixed_dummy_hooks(runner)

            def agree_step(eligible, tp_digest, ep_digest, rows, local_error=None):
                same, _ = agree_dp_tp_ep_step_contract(
                    eligible,
                    rows,
                    tp_digest,
                    ep_digest,
                    2**30,
                    2**30,
                    world,
                    control_device,
                    control,
                    tp_group=tp_control,
                    tp_size=tp_size,
                    local_error=local_error,
                )
                return same

            gate.set_step_agreement(agree_step)
    else:
        if local_error is not None:
            raise local_error
        validate_dp_tp_ep_topology(
            pp_world=pp_world,
            tp_ranks=tp_ranks,
            ep_ranks=ep_ranks,
            rank=rank,
            world=world,
        )
    provisional_gate = (
        (lambda r: gate.is_provisional_pure_decode()) if hasattr(gate, "is_provisional_pure_decode") else None
    )
    provisional_confirm = gate.register_step_cleanup if hasattr(gate, "register_step_cleanup") else None
    hook = V2DecodeStepHook(
        type(runner),
        event_factory=lambda r: torch.npu.Event(enable_timing=True),
        stream_provider=lambda r: torch.npu.current_stream(r.device),
        rank_provider=lambda r: dist.get_rank(),
        step_id_provider=gate.step_id,
        sample_gate=lambda r: gate.is_pure_decode(),
        output_dependencies_joined_by_execute_return=True,
        target_requests=config.decode_step_target_requests,
        output_dir=config.decode_step_trace_dir,
        run_label=config.decode_step_trace_label,
        provisional_sample_gate=provisional_gate,
        provisional_confirm_register=provisional_confirm,
        graph_mode_provider=(lambda r: gate.execution_mode()) if hasattr(gate, "execution_mode") else None,
    )
    hook.install()
    return hook
