# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Experimental GLM5Next MegaKernel startup bootstrap and cold admission."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist

from vllm_ascend.models.glm5next.mega_kernel_abi import (
    ATTR_NAMES,
    HEAD_FIELDS,
    MODEL_FIELDS,
    NATIVE_SHARED_PROTOCOL,
    SHARED_FIELDS,
    ReviewedAbi,
    StepIdentity,
    aligned_copy,
    check_abi_tensor,
    expert_bank_digest,
    tensor_sha256,
    validate_expert_bank,
    validate_projection_shapes,
)
from vllm_ascend.models.glm5next.mega_kernel_adapter import (
    DecodeLayerAdapter,
    MegaKernelMlaBackend,
    MegaKernelModelBackend,
    MlaDecodeLayerAdapter,
    StepDecodeCoordinator,
    benchmark_consumer_ready,
    coordinate_layer_preflight,
    default_mla_metadata_provider,
    validate_model_path_config,
)
from vllm_ascend.models.glm5next.mega_kernel_collectives import (
    HcclDomainInspector,
    admission_control,
    agree_decode_step_contract,
    agree_or_abort,
    digest_agreement,
)
from vllm_ascend.models.glm5next.mega_kernel_scheduler import V2SchedulerEvidence
from vllm_ascend.models.glm5next.mega_kernel_torch_session import (
    Mc2SessionConfig,
    MlaSessionConfig,
    SharedStepBufferPool,
    create_mla_torch_session,
    create_torch_session,
    load_torch_mc2_extension,
    load_torch_mla_extension,
)
from vllm_ascend.models.glm5next.mega_kernel_weights import (
    _reuse_or_align_weights,
    map_mla_static_weights,
    map_static_weights,
)

_gate = None


def install_runner_hooks(runner_cls):
    """Install phase tracking once per worker before model execution."""
    global _gate
    if _gate is not None:
        raise RuntimeError("MC2 runner hook already installed")
    gate = V2SchedulerEvidence(runner_cls)
    gate.install()
    _gate = gate
    return gate


def uninstall_runner_hooks():
    """Remove the phase hook after all trace wrappers and model steps stop."""
    global _gate
    if _gate is None:
        return
    _gate.uninstall()
    _gate = None


def _all_true(local, device, group):
    flag = torch.tensor([int(bool(local))], dtype=torch.int32, device=device)
    dist.all_reduce(flag, op=dist.ReduceOp.MIN, group=group)
    return bool(flag.item())


def _layer_list(model):
    from vllm_ascend.models.glm5next.model import Glm5NextDecoderLayer

    found = [
        m
        for _, m in model.named_modules()
        if isinstance(m, Glm5NextDecoderLayer)
        and getattr(m, "layer_kind", None) == "kda"
        and getattr(m, "_mlp_is_moe", False)
        and getattr(m, "mhc", False)
        and not getattr(m, "is_mtp_layer", True)
    ]
    by_id = {m.layer_idx: m for m in found}
    if not by_id or len(by_id) != len(found):
        raise ValueError("missing or duplicate KDA+MoE target layers")
    return [by_id[i] for i in sorted(by_id)]


def _mla_layer_list(model):
    from vllm_ascend.models.glm5next.model import Glm5NextDecoderLayer

    found = [
        m
        for _, m in model.named_modules()
        if isinstance(m, Glm5NextDecoderLayer)
        and getattr(m, "layer_kind", None) == "mla"
        and getattr(m, "_mlp_is_moe", False)
        and getattr(m, "mhc", False)
        and not getattr(m, "is_mtp_layer", True)
    ]
    by_id = {m.layer_idx: m for m in found}
    if len(by_id) != len(found):
        raise ValueError("duplicate MLA+MoE target layers")
    return [by_id[i] for i in sorted(by_id)]


def _mtp_block_list(mtp_model):
    from vllm_ascend.models.glm5next.model import Glm5NextDecoderLayer

    if mtp_model is None:
        return []
    found = [
        m
        for _, m in mtp_model.named_modules()
        if isinstance(m, Glm5NextDecoderLayer)
        and getattr(m, "layer_kind", None) == "mla"
        and getattr(m, "_mlp_is_moe", False)
        and getattr(m, "is_mtp_layer", False)
    ]
    by_id = {m.layer_idx: m for m in found}
    if len(by_id) != len(found):
        raise ValueError("duplicate MTP mtp_block layers")
    return [by_id[i] for i in sorted(by_id)]


def _build_mla_session_config(
    layer: Any,
    *,
    tp_name: str,
    ep_name: str,
    tp_alg: str,
    ep_alg: str,
    ep_rank: int,
    ep_world: int,
    device: Any,
    mla_mode: int = 1,
    kda_heads_for_bank: int = 8,
) -> MlaSessionConfig:
    attn = layer.self_attn
    indexer = getattr(attn, "indexer", None)
    is_mtp = bool(getattr(layer, "is_mtp_layer", False))
    enable_mhc = bool(getattr(layer, "mhc", False)) and not is_mtp
    return MlaSessionConfig(
        tp_group_name=tp_name,
        ep_group_name=ep_name,
        tp_algorithm=tp_alg,
        ep_algorithm=ep_alg,
        ep_rank=ep_rank,
        ep_world=ep_world,
        compute_device=device,
        mla_mode=int(mla_mode),
        enable_mhc=enable_mhc,
        reduce_attn_tp=(ep_world > 1),
        num_local_heads=int(attn.num_local_heads),
        q_lora_rank=int(attn.q_lora_rank),
        kv_lora_rank=int(attn.kv_lora_rank),
        qk_nope_head_dim=int(attn.qk_nope_head_dim),
        v_head_dim=int(attn.v_head_dim),
        index_n_heads=int(getattr(indexer, "n_head", 32)),
        index_head_dim=int(getattr(indexer, "head_dim", 128)),
        index_kpool=int(getattr(indexer, "index_kpool", 4)),
        index_topk=int(getattr(indexer, "topk_tokens", 2048)),
        hc_mult=int(getattr(layer, "n", 4)),
        sinkhorn_iters=int(getattr(layer, "mhc_sinkhorn_iterations", 20)),
        rms_norm_eps=float(getattr(layer, "rms_norm_eps", 1e-6)),
        hc_eps=float(getattr(layer, "hc_eps", 1e-6)),
        mhc_post_mult=float(getattr(layer, "mhc_post_mult_value", 2.0)),
        routed_scaling_factor=float(getattr(getattr(layer, "mlp", None), "routed_scaling_factor", 2.5)),
        softmax_scale=float(getattr(attn, "scaling", 256**-0.5)),
        kda_heads_for_bank=int(kda_heads_for_bank),
    )


def _check_attrs(layer, attrs, stage, world):
    if not isinstance(attrs, dict) or set(attrs) != set(ATTR_NAMES):
        raise ValueError("manifest must contain all 18 actual operator attributes")
    expected = {
        "hc_mult": layer.n,
        "hc_sinkhorn_iters": layer.mhc_sinkhorn_iterations,
        "hc_eps": layer.hc_eps,
        "norm_eps": layer.rms_norm_eps,
        "layer_rms_eps": layer.input_layernorm.variance_epsilon,
        "stage_limit": stage,
        "conv_slot": 0,
        "lower_bound": layer.self_attn.kda_lower_bound,
        "ffn_hc_eps": layer.hc_eps,
        "ffn_norm_eps": layer.rms_norm_eps,
        "ffn_layer_rms_eps": layer.post_attention_layernorm.variance_epsilon,
        "mhc_post_mult_value": layer.mhc_post_mult_value,
        "router_mode": 1,
        "expert_id": -1,
        "route_ordinal": 0,
        "down_expert_id": -1,
        "ep_world_size": world,
    }
    for key, value in expected.items():
        if attrs[key] != value:
            raise ValueError(f"model and reviewed manifest disagree on {key}")
    eps = getattr(layer.self_attn.o_norm, "eps", None)
    if eps is None or attrs["output_norm_eps"] != eps:
        raise ValueError("output norm epsilon missing or disagrees with model")


def _opt_bool(cfg: dict[str, Any], key: str, default: bool) -> bool:
    val = cfg.get(key, default)
    if type(val) is not bool:
        raise ValueError(f"{key} must be a boolean")
    return val


def _opt_optional_bool(cfg: dict[str, Any], key: str) -> bool | None:
    val = cfg.get(key)
    if val is not None and type(val) is not bool:
        raise ValueError(f"{key} must be a boolean")
    return val


def _opt_pos_int(cfg: dict[str, Any], key: str, default: int) -> int:
    val = cfg.get(key, default)
    if type(val) is not int or val < 1:
        raise ValueError(f"{key} must be a positive integer")
    return val


def _verify_layer_weights_startup(
    weights: dict[str, Any],
    manifest_item: dict[str, Any],
    *,
    heads: int,
    tp_rank: int,
    ep_rank: int,
    world: int,
) -> tuple[str, bytes]:
    validate_projection_shapes(weights, heads)
    shared_width = int(manifest_item["model_shared_intermediate"])
    local_shared_width = int(weights["expert_down_weight"].shape[1])
    if shared_width <= 0 or shared_width > 2048 * world:
        raise ValueError("unsupported model_shared_intermediate in manifest")
    validate_expert_bank(weights, ep_rank, world, "sharded", shared_width=local_shared_width)
    if expert_bank_digest(weights) != manifest_item["expert_shard_digests"][ep_rank]:
        raise ValueError("local expert shard disagrees with reviewed manifest")
    head_fields = [
        (name, weights[name]) for name in MODEL_FIELDS if name in HEAD_FIELDS and weights.get(name) is not None
    ]
    if tensor_sha256(head_fields).hex() != manifest_item["head_shard_digests"][tp_rank]:
        raise ValueError("local head weights differ from reviewed shard manifest")
    shared_fields = [
        (name, weights[name]) for name in MODEL_FIELDS if name in SHARED_FIELDS and weights.get(name) is not None
    ]
    if tensor_sha256(shared_fields).hex() != manifest_item["shared_shard_digests"][tp_rank]:
        raise ValueError("local shared-expert weights differ from reviewed shard manifest")
    rep_fields = [
        (name, weights[name])
        for name in MODEL_FIELDS
        if name not in HEAD_FIELDS and name not in SHARED_FIELDS and weights.get(name) is not None
    ]
    rep_hash = tensor_sha256(rep_fields).hex()
    fa_ga_fields = [("f_g_a", weights["projection_weight"][-256:])]
    if weights.get("in_projection_scale") is not None:
        fa_ga_fields.append(("f_g_a_scale", weights["in_projection_scale"][-256:]))
    return rep_hash, tensor_sha256(fa_ga_fields)


def bootstrap(runner: Any, config_path: str):
    """Install all supported target layers with startup-only cold admission and shared pools."""
    from vllm.distributed.parallel_state import get_ep_group, get_pp_group, get_tp_group

    if _gate is None or not dist.is_initialized():
        raise RuntimeError("install runner hooks and initialize distributed first")
    world, rank = dist.get_world_size(), dist.get_rank()
    members = list(range(world))
    device = torch.device("npu", torch.npu.current_device())
    local_error = None
    try:
        cfg_raw = Path(config_path).read_bytes()
        cfg = json.loads(cfg_raw)
        validate_model_path_config(cfg)
        if cfg.get("reviewed_generated_header") is not True or cfg.get("expert_postprocessed") is not True:
            raise ValueError("explicit ABI review and expert post-load attestation required")
        if cfg.get("weights_and_groups_static_for_process") is not True:
            raise ValueError("repeatable MC2 requires explicitly disabling weight refit and group replacement")
        enforce_eager = getattr(runner.vllm_config.model_config, "enforce_eager", None)
        compilation_cfg = getattr(runner.vllm_config, "compilation_config", None)
        cg_mode_obj = getattr(compilation_cfg, "cudagraph_mode", None)
        cg_mode_name = getattr(cg_mode_obj, "name", "NONE")
        if cg_mode_name not in ("NONE", "PIECEWISE", "FULL", "FULL_DECODE_ONLY", "FULL_AND_PIECEWISE"):
            raise ValueError(f"unsupported cudagraph_mode for experimental Decode layer kernel: {cg_mode_name}")
        if enforce_eager is True and cg_mode_name != "NONE":
            raise ValueError("inconsistent enforce_eager=True and cudagraph_mode configuration")
        use_custom_op = (cg_mode_name != "NONE") or (enforce_eager is False)
        has_piecewise_fn = getattr(cg_mode_obj, "has_piecewise_cudagraphs", None)
        needs_output_buffer = (
            bool(has_piecewise_fn())
            if callable(has_piecewise_fn)
            else cg_mode_name in ("PIECEWISE", "FULL_AND_PIECEWISE")
        )
        use_full_graph = (enforce_eager is False) and cg_mode_name in (
            "FULL",
            "FULL_DECODE_ONLY",
            "FULL_AND_PIECEWISE",
        )
        if (
            get_pp_group().world_size != 1
            or dist.get_process_group_ranks(get_tp_group().device_group) != members
            or dist.get_process_group_ranks(get_ep_group().device_group) != members
        ):
            raise ValueError("requires PP1 and full-world ordered TP=EP in this bootstrap")
        repeatable_executor = _opt_bool(cfg, "repeatable_executor", True)
        sync_per_layer_cfg = _opt_optional_bool(cfg, "sync_per_layer")
        consumer_readback = _opt_bool(cfg, "consumer_readback", False)
        defer_state_commit = _opt_bool(cfg, "defer_state_commit", True)
        max_cached_geometries = _opt_pos_int(cfg, "max_cached_geometries", 8)
        direct_live_ssm = _opt_bool(cfg, "direct_live_ssm", False)
        fast_full_graph_replay = _opt_bool(cfg, "fast_full_graph_replay", False)
        skip_steady_state_step_agreement = _opt_bool(cfg, "skip_steady_state_step_agreement", fast_full_graph_replay)
        status_check_interval = cfg.get("status_check_interval", 0)
        if type(status_check_interval) is not int or status_check_interval < 0:
            raise ValueError("status_check_interval must be a non-negative integer")
        header_path = Path(cfg["generated_header_path"])
        if not header_path.is_absolute() or not header_path.is_file():
            raise ValueError("generated_header_path must be an existing absolute file")
        header_hash = hashlib.sha256(header_path.read_bytes()).hexdigest()
        manifest_path = cfg.get("manifest_path")
        if manifest_path is not None:
            manifest_raw = Path(manifest_path).read_bytes()
            manifest = json.loads(manifest_raw)
        else:
            if cfg.get("accept_loaded_weight_self_consistency") is not True:
                raise ValueError("supply a reviewed manifest or explicitly accept a loaded-weight observation")
            manifest_raw = b""
            manifest = None
        enable_mla = _opt_bool(cfg, "enable_mla", False)
        enable_mtp = _opt_bool(cfg, "enable_mtp", False)
        mla_mode_raw = cfg.get("mla_mode", 1)
        if type(mla_mode_raw) is not int or mla_mode_raw != 1:
            raise ValueError(f"mla_mode must be integer 1 (FULL_MLA), got {mla_mode_raw!r}")
        mla_mode_cfg = mla_mode_raw
        layers = _layer_list(runner.model)
        ids = [layer.layer_idx for layer in layers]
        mla_layers = _mla_layer_list(runner.model) if enable_mla else []
        mla_ids = [layer.layer_idx for layer in mla_layers]
        mtp_model = getattr(getattr(runner, "drafter", None), "model", None) if enable_mtp else None
        mtp_blocks = _mtp_block_list(mtp_model) if enable_mtp else []
        mtp_ids = [layer.layer_idx for layer in mtp_blocks]
        valid_bench_ids = set(ids) | set(mla_ids)
        bench_cfg = cfg.get("single_layer_benchmark")
        if bench_cfg is not None:
            if not isinstance(bench_cfg, dict):
                raise ValueError("single_layer_benchmark must be an object")
            if use_full_graph:
                raise ValueError(
                    "single_layer_benchmark requires eager mode (cudagraph_mode NONE / enforce_eager=True)"
                )
            if (
                type(bench_cfg.get("layer")) is not int
                or bench_cfg["layer"] not in valid_bench_ids
                or type(bench_cfg.get("rows")) is not int
                or bench_cfg["rows"] <= 0
                or type(bench_cfg.get("warmup")) is not int
                or bench_cfg["warmup"] < 0
                or type(bench_cfg.get("samples")) is not int
                or bench_cfg["samples"] < 1
                or not isinstance(bench_cfg.get("output"), str)
                or not Path(bench_cfg["output"]).is_absolute()
                or bench_cfg.get("event_stream_join_attested") is not True
            ):
                raise ValueError("invalid single-layer benchmark config or missing event-stream attestation")
    except Exception as exc:
        local_error = exc
    agree_or_abort(local_error, device, dist.group.WORLD, "MC2 bootstrap local setup")
    if local_error is not None:
        raise local_error

    # Isolate MC2 control-plane consensus onto CPU Gloo so host coordination
    # never interleaves with device HCCL / AICPU streams during Decode steps.
    control = dist.new_group(ranks=members, backend="gloo")
    control_device = torch.device("cpu")
    tp = dist.new_group(ranks=members, backend="hccl")
    ep = dist.new_group(ranks=members, backend="hccl")
    digest_agreement(cfg_raw + b"\0" + manifest_raw, control_device, control, "MC2 bootstrap config and manifest")
    all_ids = [None] * world
    dist.all_gather_object(all_ids, ids, group=control)
    if any(x != ids for x in all_ids):
        raise RuntimeError("target layer lists disagree across ranks")
    if enable_mla:
        all_mla_ids = [None] * world
        dist.all_gather_object(all_mla_ids, mla_ids, group=control)
        if any(x != mla_ids for x in all_mla_ids):
            raise RuntimeError("target MLA layer lists disagree across ranks")
    if enable_mtp:
        all_mtp_ids = [None] * world
        dist.all_gather_object(all_mtp_ids, mtp_ids, group=control)
        if any(x != mtp_ids for x in all_mtp_ids):
            raise RuntimeError("target MTP layer lists disagree across ranks")
    if manifest is None:
        from vllm_ascend.models.glm5next.mega_kernel_manifest import build_loaded_manifest

        manifest = build_loaded_manifest(
            layers,
            control_group=control,
            tp_group=tp,
            ep_group=ep,
            generated_header_path=cfg["generated_header_path"],
            max_rows_per_source=cfg["max_rows_per_source"],
            max_total_rows=cfg["max_total_rows"],
            allow_nz=cfg.get("allow_nz") is True,
            expert_postprocessed=True,
        )
    local_error = None
    try:
        if (
            manifest.get("schema") != "megakernel.model_manifest.v1"
            or manifest.get("protocol") != NATIVE_SHARED_PROTOCOL
        ):
            raise ValueError("unsupported checkpoint manifest schema or protocol")
        if header_hash != manifest["generated_header_sha256"]:
            raise ValueError("generated header differs from reviewed manifest")
        if set(map(str, ids)) != set(manifest["layers"]):
            raise ValueError("manifest must cover exactly every target layer")
        abi = ReviewedAbi(
            manifest["generated_header_sha256"],
            NATIVE_SHARED_PROTOCOL,
            manifest["max_rows_per_source"],
            manifest["max_total_rows"],
            True,
            True,
            50,
        )
        abi.validate()
        tp_name, ep_name = HcclDomainInspector().inspect((tp, ep), device, rank, world)
        op, prepare_fn = load_torch_mc2_extension()
    except Exception as exc:
        local_error = exc
    agree_or_abort(local_error, control_device, control, "MC2 manifest and HCCL domain admission")
    if local_error is not None:
        raise local_error
    for group, count in ((tp, world), (ep, world)):
        ping = torch.ones(16, dtype=torch.float32, device=device)
        dist.all_reduce(ping, group=group)
        if not bool(torch.all(ping == count).item()):
            raise ValueError("HCCL domain warmup mismatch")
    digest_agreement(json.dumps(tp_name).encode("utf-8"), device, tp, "MC2 TP domain name")
    digest_agreement(json.dumps(ep_name).encode("utf-8"), device, ep, "MC2 EP domain name")
    torch.npu.synchronize(device)

    use_repeatable = repeatable_executor and prepare_fn is not None
    sync_per_layer = (not use_repeatable) if sync_per_layer_cfg is None else sync_per_layer_cfg

    pool = SharedStepBufferPool(device, max_cached_geometries=max_cached_geometries, control_device=control_device)
    step_contract_scratch = pool.get_step_contract_scratch()
    sequence = [0]

    def agree_step(accepted, step_digest, rows, local_error=None):
        same, _ = agree_decode_step_contract(
            accepted,
            rows,
            step_digest,
            abi.max_rows_per_source,
            abi.max_total_rows,
            world,
            control_device,
            control,
            scratch=step_contract_scratch,
            local_error=local_error,
        )
        if same:
            if sequence[0] >= 2**31 - 1:
                raise RuntimeError("MC2 session step counter exhausted; restart the job")
            sequence[0] += 1
        return same

    _gate.set_max_rows_per_source(abi.max_rows_per_source)
    _gate.set_step_agreement(agree_step)

    sessions, layer_backends = [], []
    prop_rounds = admission_control(1, world, True)
    for ordinal, layer in enumerate(layers):
        item = manifest["layers"][str(layer.layer_idx)]
        local_error = None
        try:
            heads = int(layer.self_attn.local_num_heads)
            model_heads = int(layer.self_attn.num_heads)
            head_rank = int(layer.self_attn.tp_rank)
            local_range = (head_rank * heads, (head_rank + 1) * heads)
            weights = map_static_weights(
                layer, ep_rank=rank, ep_world=world, allow_nz=cfg.get("allow_nz") is True, expert_postprocessed=True
            )
            weights = _reuse_or_align_weights(weights, device, check_abi_tensor, aligned_copy)
            _check_attrs(layer, item["attrs"], 28, world)
            rep_hash, fa_ga_digest = _verify_layer_weights_startup(
                weights,
                item,
                heads=heads,
                tp_rank=head_rank,
                ep_rank=rank,
                world=world,
            )
            sc = Mc2SessionConfig(
                cfg["opapi_path"],
                cfg["generated_header_path"],
                abi,
                heads,
                model_heads,
                local_range,
                control,
                tp,
                ep,
                control_device,
                cfg["tp_algorithm"],
                cfg["ep_algorithm"],
                tuple(item["expert_shard_digests"]),
                head_shard_digests=tuple(item["head_shard_digests"]),
                shared_shard_digests=tuple(item["shared_shard_digests"]),
                model_shared_intermediate=item["model_shared_intermediate"],
                padding_supported=True,
                shared_tp_sharded=True,
                native_shared=True,
                consumer_readback=consumer_readback,
                repeatable_executor=repeatable_executor,
                sync_per_layer=sync_per_layer,
                defer_state_commit=defer_state_commit,
                max_cached_geometries=max_cached_geometries,
                tp_group_name=tp_name,
                ep_group_name=ep_name,
                ep_rank=rank,
                propagation_rounds=prop_rounds,
                generated_header_sha256=header_hash,
                compute_device=device,
            )
            epoch = manifest["model_digest"] + ":" + str(layer.layer_idx)
            session = create_torch_session(
                sc,
                lambda epoch=epoch: epoch,
                layer_idx=layer.layer_idx,
                layer_ordinal=ordinal,
                static_weights=weights,
                attrs=item["attrs"],
                buffer_pool=pool,
                op=op,
                prepare_fn=prepare_fn,
            )

            def identity_factory(actual_layer, decode, *, model_digest=manifest["model_digest"]):
                del decode
                digest = _gate.current_step_digest()
                if sequence[0] < 1:
                    raise RuntimeError("MC2 logical step has not been agreed across ranks")
                return StepIdentity(actual_layer.layer_idx, sequence[0], model_digest, digest)

            backend = MegaKernelModelBackend(session, weights, item["attrs"], identity_factory)
            backend.validate_static_once(layer)
        except Exception as exc:
            local_error = exc
        if not _all_true(local_error is None, control_device, control):
            raise RuntimeError(f"group-wide MC2 model bootstrap failed; local error: {local_error}")
        digest_agreement(rep_hash.encode("ascii"), control_device, control, "startup replicated weight contract")
        expected_rep = item.get("observed_replicated_digest")
        if isinstance(expected_rep, str) and rep_hash != expected_rep:
            raise ValueError("replicated weights differ from manifest digest")
        digest_agreement(fa_ga_digest, control_device, control, "startup replicated f_a/g_a projection")
        sessions.append(session)
        layer_backends.append((layer, backend))

    coordinator = StepDecodeCoordinator(
        gate=_gate,
        pool=pool,
        control_device=control_device,
        control_group=control,
        layer_entries=layer_backends,
        defer_state_commit=defer_state_commit,
    )
    preflight_scratch = pool.get_preflight_scratch()

    def coordinate(actual_layer, error):
        del actual_layer
        return coordinate_layer_preflight(
            error, _gate.is_pure_decode(), control_device, control, scratch=preflight_scratch
        )

    def execution_mode():
        return _gate.execution_mode()

    def decode_evidence(actual_layer):
        del actual_layer
        return _gate.is_pure_decode()

    def _record_benchmark_report(report: dict[str, Any]) -> bool:
        report["consumer_timing_policy"] = "device_synchronize_only"
        write_error = None
        if rank == 0:
            try:
                with Path(bench_cfg["output"]).open("x", encoding="utf-8") as f:
                    json.dump(report, f, ensure_ascii=False, indent=2)
                    f.write("\n")
            except Exception as exc:
                write_error = exc
        agree_or_abort(
            write_error,
            control_device,
            control,
            "single-layer benchmark report",
            scratch=pool.get_agree_scratch(),
        )
        if write_error is not None:
            raise write_error
        return True

    adapters = []
    for layer, backend in layer_backends:
        benchmark = None
        if bench_cfg is not None and layer.layer_idx == bench_cfg["layer"]:

            def benchmark(actual_layer, positions, hidden_states, residual, post, comb, decode):
                if decode.rows != bench_cfg["rows"]:
                    return False
                from vllm_ascend.models.glm5next.mega_kernel_layer_bench import measure

                def consumer_ready(mode, outputs):
                    del mode
                    benchmark_consumer_ready(outputs)

                report = measure(
                    actual_layer,
                    positions,
                    hidden_states,
                    residual,
                    post,
                    comb,
                    control_group=control,
                    control_device=control_device,
                    consumer_ready=consumer_ready,
                    events_join_required_work=True,
                    logical_step_agreed=True,
                    expected_rows=bench_cfg["rows"],
                    warmup=bench_cfg["warmup"],
                    samples=bench_cfg["samples"],
                )
                return _record_benchmark_report(report)

        adapters.append(
            (
                layer,
                DecodeLayerAdapter(
                    backend,
                    coordinate,
                    execution_mode,
                    decode_evidence,
                    benchmark,
                    coordinator=coordinator,
                ),
            )
        )

    all_layer_backends = list(layer_backends)
    mla_adapters: list[tuple[Any, Any]] = []
    if enable_mla or enable_mtp:
        mla_op, mla_prepare_fn = load_torch_mla_extension()
        kda_heads_bank = int(layers[0].self_attn.local_num_heads) if layers else 8
        _MLA_REPLICATED_FIELDS = (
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
        if enable_mla:
            # Reassign layer_ordinal over sorted (KDA + MLA) backbone layers so alternating
            # ping-pong _OutputBank slots enable zero-copy KDA <-> MLA direct_link!
            combined_backbone = sorted(
                [(layer.layer_idx, layer) for layer in layers] + [(layer.layer_idx, layer) for layer in mla_layers],
                key=lambda item: item[0],
            )
            ordinal_by_idx = {idx: ord_i for ord_i, (idx, _) in enumerate(combined_backbone)}
            for layer, backend in layer_backends:
                backend.session.layer_ordinal = ordinal_by_idx[layer.layer_idx]
            for mla_layer in mla_layers:
                local_mla_error = None
                mla_rep_digest = b""
                try:
                    m_weights = map_mla_static_weights(
                        mla_layer,
                        ep_rank=rank,
                        ep_world=world,
                        allow_nz=cfg.get("allow_nz") is True,
                        expert_postprocessed=True,
                        full_mla=(mla_mode_cfg == 1),
                    )
                    m_weights = _reuse_or_align_weights(m_weights, device, check_abi_tensor, aligned_copy)
                    mla_rep_fields = [
                        (name, m_weights[name])
                        for name in _MLA_REPLICATED_FIELDS
                        if isinstance(m_weights.get(name), torch.Tensor)
                    ]
                    mla_rep_digest = tensor_sha256(mla_rep_fields)
                    m_cfg = _build_mla_session_config(
                        mla_layer,
                        tp_name=tp_name,
                        ep_name=ep_name,
                        tp_alg=cfg["tp_algorithm"],
                        ep_alg=cfg["ep_algorithm"],
                        ep_rank=rank,
                        ep_world=world,
                        device=device,
                        mla_mode=mla_mode_cfg,
                        kda_heads_for_bank=kda_heads_bank,
                    )
                    m_session = create_mla_torch_session(
                        m_cfg,
                        layer_idx=mla_layer.layer_idx,
                        layer_ordinal=ordinal_by_idx[mla_layer.layer_idx],
                        static_weights=m_weights,
                        buffer_pool=pool,
                        op=mla_op,
                        prepare_fn=mla_prepare_fn,
                    )
                    m_backend = MegaKernelMlaBackend(m_session, m_weights)
                    m_backend.validate_static_once(mla_layer)
                except Exception as exc:
                    local_mla_error = exc
                agree_or_abort(
                    local_mla_error,
                    control_device,
                    control,
                    f"MLA bootstrap layer {mla_layer.layer_idx}",
                    scratch=pool.get_agree_scratch(),
                )
                if local_mla_error is not None:
                    raise local_mla_error
                digest_agreement(
                    mla_rep_digest,
                    control_device,
                    control,
                    f"startup replicated MLA weight contract layer {mla_layer.layer_idx}",
                )
                sessions.append(m_session)
                all_layer_backends.append((mla_layer, m_backend))
                mla_benchmark = None
                if bench_cfg is not None and mla_layer.layer_idx == bench_cfg["layer"]:

                    def mla_benchmark(actual_layer, positions, hidden_states, residual, post, comb, meta):
                        if (
                            int(hidden_states.shape[0]) != bench_cfg["rows"]
                            or int(meta.get("active_rows", -1)) != bench_cfg["rows"]
                        ):
                            return False
                        from vllm_ascend.models.glm5next.mega_kernel_layer_bench import measure_mla

                        def consumer_ready(mode, outputs):
                            del mode
                            benchmark_consumer_ready(outputs)

                        report = measure_mla(
                            actual_layer,
                            positions,
                            hidden_states,
                            residual,
                            post,
                            comb,
                            control_group=control,
                            control_device=control_device,
                            consumer_ready=consumer_ready,
                            events_join_required_work=True,
                            logical_step_agreed=True,
                            expected_rows=bench_cfg["rows"],
                            warmup=bench_cfg["warmup"],
                            samples=bench_cfg["samples"],
                            mla_meta=meta,
                        )
                        return _record_benchmark_report(report)

                mla_adapters.append(
                    (
                        mla_layer,
                        MlaDecodeLayerAdapter(
                            m_backend,
                            decode_evidence,
                            metadata_provider=default_mla_metadata_provider,
                            benchmark=mla_benchmark,
                            coordinate=coordinate,
                            coordinator=coordinator,
                            control_group=control,
                            control_device=control_device,
                        ),
                    )
                )
                ids.append(mla_layer.layer_idx)
            all_layer_backends.sort(key=lambda pair: pair[0].layer_idx)
            ids.sort()
        if enable_mtp:
            for mtp_block in mtp_blocks:
                local_mtp_error = None
                mtp_rep_digest = b""
                try:
                    mtp_weights = map_mla_static_weights(
                        mtp_block,
                        ep_rank=rank,
                        ep_world=world,
                        allow_nz=cfg.get("allow_nz") is True,
                        expert_postprocessed=True,
                        full_mla=(mla_mode_cfg == 1),
                    )
                    mtp_weights = _reuse_or_align_weights(mtp_weights, device, check_abi_tensor, aligned_copy)
                    mtp_rep_fields = [
                        (name, mtp_weights[name])
                        for name in _MLA_REPLICATED_FIELDS
                        if isinstance(mtp_weights.get(name), torch.Tensor)
                    ]
                    mtp_rep_digest = tensor_sha256(mtp_rep_fields)
                    mtp_cfg = _build_mla_session_config(
                        mtp_block,
                        tp_name=tp_name,
                        ep_name=ep_name,
                        tp_alg=cfg["tp_algorithm"],
                        ep_alg=cfg["ep_algorithm"],
                        ep_rank=rank,
                        ep_world=world,
                        device=device,
                        mla_mode=mla_mode_cfg,
                        kda_heads_for_bank=kda_heads_bank,
                    )
                    mtp_session = create_mla_torch_session(
                        mtp_cfg,
                        layer_idx=mtp_block.layer_idx,
                        layer_ordinal=0,
                        static_weights=mtp_weights,
                        buffer_pool=pool,
                        op=mla_op,
                        prepare_fn=mla_prepare_fn,
                    )
                    mtp_backend = MegaKernelMlaBackend(mtp_session, mtp_weights)
                    mtp_backend.validate_static_once(mtp_block)
                except Exception as exc:
                    local_mtp_error = exc
                agree_or_abort(
                    local_mtp_error,
                    control_device,
                    control,
                    f"MTP bootstrap layer {mtp_block.layer_idx}",
                    scratch=pool.get_agree_scratch(),
                )
                if local_mtp_error is not None:
                    raise local_mtp_error
                digest_agreement(
                    mtp_rep_digest,
                    control_device,
                    control,
                    f"startup replicated MTP weight contract layer {mtp_block.layer_idx}",
                )
                sessions.append(mtp_session)
                mla_adapters.append(
                    (
                        mtp_block,
                        MlaDecodeLayerAdapter(
                            mtp_backend,
                            decode_evidence,
                            metadata_provider=default_mla_metadata_provider,
                            coordinate=coordinate,
                            control_group=control,
                            control_device=control_device,
                        ),
                    )
                )

    controller = None
    if use_full_graph:
        from vllm_ascend.models.glm5next.mega_kernel_graph import MegaKernelGraphController

        controller = MegaKernelGraphController(
            runner=runner,
            gate=_gate,
            coordinator=coordinator,
            pool=pool,
            layer_entries=all_layer_backends,
            abi=abi,
            world=world,
            control_device=control_device,
            control_group=control,
            direct_live_ssm=direct_live_ssm,
            fast_full_graph_replay=fast_full_graph_replay,
            status_check_interval=status_check_interval,
        )
        controller.install()
        if skip_steady_state_step_agreement:
            _gate.set_steady_state_predicate(controller.is_verified_fast_replay)
            _gate.set_skip_non_decode_predicate(controller.can_skip_non_decode_step_agreement)

    for layer, adapter in adapters:
        adapter.install(
            layer,
            use_custom_op=use_custom_op,
            needs_output_buffer=needs_output_buffer,
            graph_controller=controller,
        )
    for layer, adapter in mla_adapters:
        adapter.install(
            layer,
            use_custom_op=use_custom_op,
            needs_output_buffer=needs_output_buffer,
            graph_controller=controller,
        )
    runner._megakernel_graph_controller = controller
    runner._megakernel_sessions = sessions
    torch.npu.synchronize(device)
    return ids
