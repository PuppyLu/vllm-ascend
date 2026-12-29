# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Build a loaded-weight observation manifest and validate shared-expert TP layout for MC2 startup."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Iterable
from typing import Any

import torch
import torch.distributed as dist

from vllm_ascend.models.glm5next.mega_kernel_abi import (
    ATTR_NAMES,
    HEAD_FIELDS,
    MODEL_FIELDS,
    NATIVE_SHARED_PROTOCOL,
    PADDING_PROTOCOL,
    SHARED_FIELDS,
    expert_bank_digest,
    routed_tp_intermediate_width,
)
from vllm_ascend.models.glm5next.mega_kernel_abi import tensor_sha256 as _tensor_hash
from vllm_ascend.models.glm5next.mega_kernel_collectives import validate_dp_tp_ep_topology
from vllm_ascend.models.glm5next.mega_kernel_weights import map_static_weights


def _gather(value: Any, group: Any) -> list[Any]:
    result = [None] * dist.get_world_size(group)
    dist.all_gather_object(result, value, group=group)
    return result


def _finite_float(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label}: expected a scalar numeric model attribute")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{label}: non-finite value")
    return out


def _int(value: Any, label: str) -> int:
    if type(value) is not int:
        raise ValueError(f"{label}: expected an integer model attribute")
    return value


def _check_eq_int(val: Any, expected: int, msg: str) -> bool:
    if val is None:
        return False
    if type(val) is not int or val != expected:
        raise ValueError(msg)
    return True


def model_attributes(
    layer: Any,
    ep_world: int,
    *,
    stage_limit: int | None = None,
    tp_size: int | None = None,
    routed_moe_tp: bool = False,
) -> dict[str, int | float]:
    """Derive supported stage-25/28 attrs from the actual live model configuration."""
    attn = layer.self_attn
    if type(ep_world) is not int or ep_world <= 0:
        raise ValueError("invalid EP world size")
    eff_tp = ep_world if tp_size is None else tp_size
    if routed_moe_tp:
        if ep_world != 1:
            raise ValueError("routed_moe_tp requires ep_world == 1")
        routed_tp_intermediate_width(eff_tp)
    elif type(eff_tp) is not int or eff_tp <= 0 or eff_tp > ep_world or ep_world % eff_tp != 0:
        raise ValueError("invalid TP size for EP world")
    expected_stage = 25 if eff_tp == 1 else 28
    if stage_limit is None:
        stage_limit = expected_stage
    elif type(stage_limit) is not int or stage_limit != expected_stage:
        raise ValueError(f"invalid MC2 stage_limit={stage_limit!r} for tp_size={eff_tp} (expected {expected_stage})")
    hc_eps = _finite_float(layer.hc_eps, "hc_eps")
    norm_eps = _finite_float(layer.rms_norm_eps, "norm_eps")
    values = {
        "hc_mult": _int(layer.n, "hc_mult"),
        "hc_sinkhorn_iters": _int(layer.mhc_sinkhorn_iterations, "hc_sinkhorn_iters"),
        "hc_eps": hc_eps,
        "norm_eps": norm_eps,
        "layer_rms_eps": _finite_float(layer.input_layernorm.variance_epsilon, "layer_rms_eps"),
        "stage_limit": stage_limit,
        "conv_slot": 0,
        "lower_bound": _finite_float(attn.kda_lower_bound, "lower_bound"),
        "output_norm_eps": _finite_float(attn.o_norm.eps, "output_norm_eps"),
        "ffn_hc_eps": hc_eps,
        "ffn_norm_eps": norm_eps,
        "ffn_layer_rms_eps": _finite_float(layer.post_attention_layernorm.variance_epsilon, "ffn_layer_rms_eps"),
        "mhc_post_mult_value": _finite_float(layer.mhc_post_mult_value, "mhc_post_mult_value"),
        "router_mode": 1,
        "expert_id": -1,
        "route_ordinal": 0,
        "down_expert_id": -1,
        "ep_world_size": ep_world,
    }
    if set(values) != set(ATTR_NAMES):
        raise ValueError("MC2 attribute ABI is not the reviewed 18-attribute contract")
    return values


def _hash_model_group(weights: dict[str, Any], selector) -> str:
    fields = [(name, weights[name]) for name in MODEL_FIELDS if selector(name) and weights.get(name) is not None]
    if not fields:
        raise ValueError("empty model field group cannot establish shard consistency")
    return _tensor_hash(fields).hex()


def validate_shared_expert_tp_layout(
    layer: Any,
    *,
    tp_rank: int,
    tp_size: int,
    local_shared_width: int,
    model_shared_intermediate: int | None = None,
) -> None:
    """Verify shared_experts (or dense KDA MLP) weights are TP-sharded across the exact current TP group."""
    if type(local_shared_width) is not int or local_shared_width <= 0 or local_shared_width > 2048:
        raise ValueError(f"unsupported local shared expert intermediate width: {local_shared_width}")
    expected_total = local_shared_width * tp_size
    _check_eq_int(
        model_shared_intermediate,
        expected_total,
        f"shared expert total width {model_shared_intermediate!r} disagrees with "
        f"local_shared_width={local_shared_width} * tp_size={tp_size}",
    )
    mlp = getattr(layer, "mlp", None)
    if getattr(layer, "_mlp_is_moe", True):
        shared = getattr(mlp, "shared_experts", None)
        if shared is None:
            raise ValueError("layer lacks shared_experts")
    else:
        shared = mlp
        if (
            shared is None
            or getattr(shared, "gate_up_proj", None) is None
            or getattr(shared, "down_proj", None) is None
        ):
            raise ValueError("dense KDA layer lacks MLP gate_up_proj/down_proj")

    has_proof = tp_size == 1
    for proj_name in ("gate_up_proj", "down_proj"):
        proj = getattr(shared, proj_name, None)
        if proj is None:
            continue
        has_proof |= _check_eq_int(
            getattr(proj, "tp_size", None),
            tp_size,
            f"shared_experts.{proj_name}.tp_size={getattr(proj, 'tp_size', None)!r} disagrees with TP size {tp_size} "
            "(enable_shared_expert_dp or independent shared-expert TP is unsupported)",
        )
        _check_eq_int(
            getattr(proj, "tp_rank", None),
            tp_rank,
            f"shared_experts.{proj_name}.tp_rank={getattr(proj, 'tp_rank', None)!r} disagrees with TP rank {tp_rank}",
        )
        custom_op = getattr(proj, "custom_op", None)
        if custom_op is not None:
            if type(custom_op).__name__ in ("SharedExpertColumnParallelOp", "SharedExpertRowParallelOp"):
                raise ValueError(
                    f"shared_experts.{proj_name} uses fine-grained {type(custom_op).__name__} (unsupported)"
                )
            _check_eq_int(
                getattr(custom_op, "tp_size", None),
                tp_size,
                f"shared_experts.{proj_name}.custom_op.tp_size disagrees with TP size {tp_size}",
            )
            _check_eq_int(
                getattr(custom_op, "tp_rank", None),
                tp_rank,
                f"shared_experts.{proj_name}.custom_op.tp_rank disagrees with TP rank {tp_rank}",
            )

    down_proj = getattr(shared, "down_proj", None)
    if down_proj is not None:
        _check_eq_int(
            getattr(down_proj, "input_size_per_partition", None),
            local_shared_width,
            f"shared_experts.down_proj.input_size_per_partition disagrees with weight width {local_shared_width}",
        )
        has_proof |= _check_eq_int(
            getattr(down_proj, "input_size", None),
            expected_total,
            f"shared_experts.down_proj.input_size disagrees with TP-sharded total {expected_total} "
            "(shared experts may be replicated rather than TP-sharded)",
        )

    gate_up = getattr(shared, "gate_up_proj", None)
    if gate_up is not None:
        out_sizes = getattr(gate_up, "output_sizes", None)
        if out_sizes is not None:
            if (
                not isinstance(out_sizes, (list, tuple))
                or len(out_sizes) != 2
                or any(type(x) is not int for x in out_sizes)
                or out_sizes[0] != expected_total
                or out_sizes[1] != expected_total
            ):
                raise ValueError(
                    f"shared_experts.gate_up_proj.output_sizes={out_sizes!r} "
                    f"disagrees with TP-sharded total {expected_total}"
                )
            has_proof = True
        else:
            has_proof |= _check_eq_int(
                getattr(gate_up, "output_size", None),
                2 * expected_total,
                f"shared_experts.gate_up_proj.output_size disagrees with 2 * {expected_total}",
            )

    has_proof |= _check_eq_int(
        getattr(shared, "intermediate_size", None),
        expected_total,
        f"shared_experts.intermediate_size disagrees with TP-sharded total {expected_total}",
    )
    if not has_proof:
        raise ValueError(
            "cannot prove shared_experts is TP-sharded across TP > 1 (missing projection tp_size/global width metadata)"
        )


def _local_layer(
    layer: Any,
    rank: int,
    world: int,
    *,
    tp_rank: int,
    tp_size: int,
    stage_limit: int,
    allow_nz: bool,
    expert_postprocessed: bool,
    expert_interleave: bool = False,
    routed_moe_tp: bool = False,
    pre_resharded_routed: Any = None,
    allow_replicated_shared_slice: bool = False,
    allow_dense_mlp: bool = False,
) -> dict[str, Any]:
    eff_ep_rank, eff_ep_world = (0, 1) if routed_moe_tp else (rank, world)
    is_dense_kda = bool(allow_dense_mlp and routed_moe_tp and not getattr(layer, "_mlp_is_moe", False))
    weights = map_static_weights(
        layer,
        ep_rank=eff_ep_rank,
        ep_world=eff_ep_world,
        allow_nz=allow_nz,
        expert_postprocessed=expert_postprocessed,
        expert_interleave=expert_interleave,
        routed_moe_tp=routed_moe_tp,
        tp_size=tp_size,
        tp_rank=tp_rank,
        pre_resharded_routed=pre_resharded_routed,
        allow_replicated_shared_slice=allow_replicated_shared_slice,
        allow_dense_mlp=allow_dense_mlp,
    )
    heads = _int(layer.self_attn.local_num_heads, "local_num_heads")
    total = _int(layer.self_attn.num_heads, "num_heads")
    if heads <= 0 or _int(layer.self_attn.tp_rank, "tp_rank") != tp_rank or heads * tp_size != total:
        raise ValueError("unequal or misordered TP head partitions unsupported by current bootstrap")
    down = weights.get("expert_down_weight")
    if not isinstance(down, torch.Tensor) or down.ndim != 2 or down.shape[1] <= 0:
        raise ValueError("shared expert down projection has no local intermediate width")
    local_shared_width = int(down.shape[1])
    if not allow_replicated_shared_slice or is_dense_kda:
        validate_shared_expert_tp_layout(layer, tp_rank=tp_rank, tp_size=tp_size, local_shared_width=local_shared_width)
    return {
        "rank": rank,
        "dp_rank": rank // tp_size,
        "tp_rank": tp_rank,
        "layer": _int(layer.layer_idx, "layer_idx"),
        "dense_tp": is_dense_kda,
        "attrs": model_attributes(
            layer, eff_ep_world, stage_limit=stage_limit, tp_size=tp_size, routed_moe_tp=routed_moe_tp
        ),
        "heads": heads,
        "model_num_heads": total,
        "shared_width": local_shared_width,
        "expert": expert_bank_digest(weights),
        "head": _hash_model_group(weights, lambda n: n in HEAD_FIELDS),
        "shared": _hash_model_group(weights, lambda n: n in SHARED_FIELDS),
        "replicated": _hash_model_group(weights, lambda n: n not in HEAD_FIELDS and n not in SHARED_FIELDS),
    }


def build_loaded_manifest(
    layers: Iterable[Any],
    *,
    control_group: Any,
    tp_group: Any,
    ep_group: Any,
    generated_header_path: str,
    max_rows_per_source: int,
    max_total_rows: int,
    allow_nz: bool = False,
    expert_postprocessed: bool = False,
    expert_interleave: bool = False,
    routed_moe_tp: bool = False,
    pre_resharded_by_layer: dict[int, Any] | None = None,
    allow_replicated_shared_slice: bool = False,
    allow_dense_mlp: bool = False,
) -> dict[str, Any]:
    """Observe actual shards and return the same self-consistency manifest on all ranks."""
    if not dist.is_initialized():
        raise RuntimeError("distributed backend must be initialized")
    rank, world = dist.get_rank(), dist.get_world_size()
    members = list(range(world))
    if dist.get_process_group_ranks(control_group) != members:
        raise ValueError("bootstrap requires ordered full-world control group")
    local_error, metadata = None, None
    dp_size = tp_size = tp_rank = 0
    protocol, stage_limit, header_sha256 = PADDING_PROTOCOL, 25, ""
    layer_list: list[Any] = []
    try:
        ep_ranks = [rank] if (routed_moe_tp and ep_group is None) else dist.get_process_group_ranks(ep_group)
        dp_size, tp_size, _, tp_rank, tp_partition = validate_dp_tp_ep_topology(
            pp_world=1,
            tp_ranks=dist.get_process_group_ranks(tp_group),
            ep_ranks=ep_ranks,
            rank=rank,
            world=world,
            routed_moe_tp=routed_moe_tp,
        )
        protocol = PADDING_PROTOCOL if tp_size == 1 else NATIVE_SHARED_PROTOCOL
        stage_limit = 25 if tp_size == 1 else 28
        if not 1 <= world <= 32:
            raise ValueError("EP group exceeds the stage-25/28 reviewed 1..32 member limit")
        layer_list = list(layers)
        layer_ids = [_int(layer.layer_idx, "layer_idx") for layer in layer_list]
        if not layer_ids or layer_ids != sorted(set(layer_ids)):
            raise ValueError("layer list must be nonempty, sorted and unique")
        if type(max_rows_per_source) is not int or max_rows_per_source <= 0:
            raise ValueError("max_rows_per_source must be a reviewed positive limit")
        if type(max_total_rows) is not int or max_total_rows < world * max_rows_per_source:
            raise ValueError("reviewed aggregate row limit is too small")
        if type(allow_nz) is not bool or expert_postprocessed is not True:
            raise ValueError("explicitly attest expert post-load processing and allow_nz setting")
        with open(generated_header_path, "rb") as f:
            header_sha256 = hashlib.sha256(f.read()).hexdigest()
        metadata = {
            "layers": layer_ids,
            "header": header_sha256,
            "rows": max_rows_per_source,
            "total_rows": max_total_rows,
            "allow_nz": allow_nz,
            "expert_postprocessed": True,
            "expert_interleave": expert_interleave,
            "routed_moe_tp": routed_moe_tp,
            "dp_size": dp_size,
            "tp_size": tp_size,
            "tp_partition": tp_partition,
            "protocol": protocol,
        }
    except Exception as exc:
        local_error = f"{type(exc).__name__}: {exc}"
    preflight = _gather({"rank": rank, "error": local_error, "metadata": metadata}, control_group)
    if any(x["error"] is not None for x in preflight):
        raise RuntimeError(f"group-wide manifest preflight failed: {preflight}")
    if [x["rank"] for x in preflight] != members or any(x["metadata"] != metadata for x in preflight):
        raise RuntimeError("manifest metadata, layer list or ranks disagree")

    layer_manifest: dict[str, Any] = {}
    dp_keys = ("head", "shared", "shared_width", "expert") if routed_moe_tp else ("head", "shared", "shared_width")
    for layer in layer_list:
        local_error, observed = None, None
        try:
            observed = _local_layer(
                layer,
                rank,
                world,
                tp_rank=tp_rank,
                tp_size=tp_size,
                stage_limit=stage_limit,
                allow_nz=allow_nz,
                expert_postprocessed=expert_postprocessed,
                expert_interleave=expert_interleave,
                routed_moe_tp=routed_moe_tp,
                pre_resharded_routed=(
                    pre_resharded_by_layer.get(layer.layer_idx) if pre_resharded_by_layer is not None else None
                ),
                allow_replicated_shared_slice=allow_replicated_shared_slice,
                allow_dense_mlp=allow_dense_mlp,
            )
        except Exception as exc:
            local_error = f"{type(exc).__name__}: {exc}"
        reports = _gather({"rank": rank, "error": local_error, "observed": observed}, control_group)
        if any(x["error"] is not None for x in reports):
            raise RuntimeError(f"group-wide loaded weight mapping failed: {reports}")
        if [x["rank"] for x in reports] != members:
            raise RuntimeError("loaded-weight report rank order differs from EP/TP order")
        per_rank = [x["observed"] for x in reports]
        if any(x["layer"] != layer.layer_idx for x in per_rank):
            raise RuntimeError("loaded layer IDs disagree across ranks")
        first = per_rank[0]
        for key in ("attrs", "heads", "model_num_heads", "replicated"):
            if any(x[key] != first[key] for x in per_rank):
                raise ValueError(f"loaded model {key} differs across ranks")
        for d in range(dp_size):
            for t in range(tp_size):
                cur, ref = per_rank[d * tp_size + t], per_rank[t]
                if cur["dp_rank"] != d or cur["tp_rank"] != t:
                    raise RuntimeError("loaded-weight DP/TP rank coordinates disagree with partition")
                for key in dp_keys:
                    if cur[key] != ref[key]:
                        raise ValueError(f"loaded model {key} differs across DP replicas for tp_rank={t}")
        tp_ref = per_rank[:tp_size]
        shared_width = sum(x["shared_width"] for x in tp_ref)
        if shared_width <= 0 or shared_width > 2048 * tp_size:
            raise ValueError("unsupported total shared intermediate size")
        expert_source = tp_ref if routed_moe_tp else per_rank
        layer_manifest[str(layer.layer_idx)] = {
            "attrs": first["attrs"],
            "expert_shard_digests": [x["expert"] for x in expert_source],
            "head_shard_digests": [x["head"] for x in tp_ref],
            "shared_shard_digests": [x["shared"] for x in tp_ref],
            "model_shared_intermediate": shared_width,
            "observed_replicated_digest": first["replicated"],
            "observed_local_shared_widths": [x["shared_width"] for x in tp_ref],
        }
    basis: dict[str, Any] = {
        "header_sha256": header_sha256,
        "rank_order": members,
        "layers": layer_manifest,
        "protocol": protocol,
    }
    if routed_moe_tp:
        basis["routed_moe_tp"] = True
    canonical_basis = json.dumps(basis, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    result: dict[str, Any] = {
        "schema": "megakernel.model_manifest.v1",
        "protocol": protocol,
        "generated_header_sha256": header_sha256,
        "max_rows_per_source": max_rows_per_source,
        "max_total_rows": max_total_rows,
        "model_digest": hashlib.sha256(canonical_basis).hexdigest(),
        "layers": layer_manifest,
    }
    if routed_moe_tp:
        result["routed_moe_tp"] = True
    return result
