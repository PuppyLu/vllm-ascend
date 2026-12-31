# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Bootstrap, multi-OPP G98 dlopen probe, G97 async guard, and topology admission for DeepSeek-V4 / V4.1-Flash."""

from __future__ import annotations

import ctypes
import os
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from vllm_ascend.models.deepseek_v4.mega_kernel_abi import (
    DSV4_HC_MULT,
    DSV4_HIDDEN_SIZE,
    DSV4_INDEX_HEAD_DIM,
    DSV4_INDEX_KPOOL,
    DSV4_INDEX_N_HEADS,
    DSV4_INDEX_TOPK,
    DSV4_KV_LORA_RANK,
    DSV4_MAX_T1_ROWS,
    DSV4_MAX_TBATCH_ROWS,
    DSV4_MHC_POST_MULT,
    DSV4_MOE_INTER_SIZE,
    DSV4_NUM_HEADS,
    DSV4_NUM_ROUTED_EXPERTS,
    DSV4_Q_LORA_RANK,
    DSV4_QK_NOPE_HEAD_DIM,
    DSV4_QK_ROPE_HEAD_DIM,
    DSV4_ROUTED_SCALING_FACTOR,
    DSV4_ROUTER_NUM_GROUPS,
    DSV4_ROUTER_TOPK_GROUPS,
    DSV4_SHARED_INTER_SIZE,
    DSV4_SINKHORN_ITERS,
    DSV4_SOFTMAX_SCALE,
    DSV4_SWIGLU_LIMIT,
    DSV4_TOP_K,
    DSV4_V_HEAD_DIM,
    DSV4_VALID_TOKENS_PER_REQ,
    DSV4_WINDOW_SIZE,
    DeepSeekV4LayerAttrs,
    DeepSeekV4LocalDims,
    dsv4_local_dims,
    resolve_dsv4_profile,
    validate_dsv4_tp_world_size,
)
from vllm_ascend.models.deepseek_v4.mega_kernel_adapter import (
    DeepSeekV4DecodeLayerAdapter,
    DeepSeekV4MegaKernelGraphController,
    DeepSeekV4StepDecodeCoordinator,
)
from vllm_ascend.models.deepseek_v4.mega_kernel_weights import extract_dsv4_layer_weights

try:
    from vllm.logger import logger
except ImportError:
    import logging

    logger = logging.getLogger("vllm")

DSV4_PRIMARY_SYMBOL_PAIR = (
    "aclnnInnerLightningDeepSeekMlaMoeGetWorkspaceSize",
    "aclnnLightningDeepSeekMlaMoeRun",
)
DSV4_FALLBACK_SYMBOL_PAIR = (
    "aclnnLightningDeepSeekMlaMoeGetWorkspaceSize",
    "aclnnLightningDeepSeekMlaMoe",
)


@dataclass(frozen=True)
class DeepSeekV4OpapiProbeResult:
    """Result of G98 multi-OPP libcust_opapi.so dlopen + dlsym verification."""

    found: bool
    library_path: str | None
    symbol_pair: tuple[str, str] | None
    searched_paths: tuple[str, ...]
    reason: str


def _default_dlopen(path: str) -> Any:
    return ctypes.CDLL(path, mode=ctypes.RTLD_GLOBAL)


def _has_symbol(handle: Any, name: str) -> bool:
    if isinstance(handle, Mapping):
        return bool(handle.get(name))
    try:
        return getattr(handle, name, None) is not None
    except AttributeError:
        return False


def probe_dsv4_opapi_library(
    *,
    explicit_path: str | None = None,
    env: Mapping[str, str] | None = None,
    dlopen_fn: Callable[[str], Any] | None = None,
) -> DeepSeekV4OpapiProbeResult:
    """G98 multi-OPP dlopen guard verifying LightningDeepSeekMlaMoe ACLNN symbols.

    Search precedence matches ``dsv4_ext.cpp::ResolveOpapiSymbol``:
      1. ``explicit_path`` (e.g. ``deepseek_v4_lightning_kernel_config.opapi_path``)
      2. ``DSV4_OPAPI_PATH`` environment variable
      3. Every colon-separated directory in ``ASCEND_CUSTOM_OPP_PATH`` via
         ``<dir>/op_api/lib/libcust_opapi.so``
      4. Default dynamic linker lookup ``libcust_opapi.so``
    """
    effective_env = os.environ if env is None else env
    loader = _default_dlopen if dlopen_fn is None else dlopen_fn

    candidates: list[str] = []
    if explicit_path:
        candidates.append(explicit_path)
    env_opapi = effective_env.get("DSV4_OPAPI_PATH", "").strip()
    if env_opapi and env_opapi not in candidates:
        candidates.append(env_opapi)
    custom_opp = effective_env.get("ASCEND_CUSTOM_OPP_PATH", "").strip()
    if custom_opp:
        for entry in custom_opp.split(":"):
            entry = entry.strip()
            if not entry:
                continue
            lib_path = str(Path(entry) / "op_api" / "lib" / "libcust_opapi.so")
            if lib_path not in candidates:
                candidates.append(lib_path)
    if "libcust_opapi.so" not in candidates:
        candidates.append("libcust_opapi.so")

    searched: list[str] = []
    for path in candidates:
        searched.append(path)
        try:
            handle = loader(path)
        except OSError:
            continue
        if handle is None:
            continue
        for pair in (DSV4_PRIMARY_SYMBOL_PAIR, DSV4_FALLBACK_SYMBOL_PAIR):
            if _has_symbol(handle, pair[0]) and _has_symbol(handle, pair[1]):
                return DeepSeekV4OpapiProbeResult(
                    found=True,
                    library_path=path,
                    symbol_pair=pair,
                    searched_paths=tuple(searched),
                    reason="resolved",
                )

    return DeepSeekV4OpapiProbeResult(
        found=False,
        library_path=None,
        symbol_pair=None,
        searched_paths=tuple(searched),
        reason=(
            "LightningDeepSeekMlaMoe ACLNN symbols not found in any candidate libcust_opapi.so; "
            "verify ASCEND_CUSTOM_OPP_PATH or DSV4_OPAPI_PATH points to the installed DeepSeek-V4 custom OPP"
        ),
    )


def check_async_scheduling_guard(
    *,
    async_scheduling: bool,
    require_sync_status: bool = False,
    env: Mapping[str, str] | None = None,
) -> list[str]:
    """G97 guard warning on settings that trigger D2H sync stalls under --async-scheduling."""
    effective_env = os.environ if env is None else env
    warnings: list[str] = []
    if not async_scheduling:
        return warnings

    fast_topp = effective_env.get("VLLM_ASCEND_FAST_TOPP_128")
    if fast_topp is None or fast_topp.strip() != "0":
        msg = (
            "DeepSeek-V4 LightningKernel with --async-scheduling recommends VLLM_ASCEND_FAST_TOPP_128=0 "
            f"(current={fast_topp!r}) to avoid host D2H synchronization stalls."
        )
        logger.warning("%s", msg)
        warnings.append(msg)

    if require_sync_status:
        msg = (
            "DeepSeek-V4 LightningKernel require_sync_status=True forces per-step status_out D2H reads, "
            "which reduces --async-scheduling overlap; keep require_sync_status=False in production."
        )
        logger.warning("%s", msg)
        warnings.append(msg)

    return warnings


@dataclass(frozen=True)
class DeepSeekV4TopologyConfig:
    """Validated deployment topology for DeepSeek-V4, DeepSeek-V4.1-Flash, and compact A3 TP2 shapes."""

    model_variant: str = "deepseek_v4"
    tp_world_size: int = 2
    tp_rank: int = 0
    ep_world_size: int = 2
    ep_rank: int = 0
    dp_size: int = 1
    moe_mode: int = 1
    max_rows: int = DSV4_MAX_T1_ROWS
    tokens_per_req: int = 1
    reduce_attn_tp: int = 1
    enable_mhc: int = 1
    hc_mult: int = DSV4_HC_MULT
    sinkhorn_iters: int = DSV4_SINKHORN_ITERS
    hidden_size: int = DSV4_HIDDEN_SIZE
    num_heads: int = DSV4_NUM_HEADS
    q_lora_rank: int = DSV4_Q_LORA_RANK
    kv_lora_rank: int = DSV4_KV_LORA_RANK
    qk_nope_head_dim: int = DSV4_QK_NOPE_HEAD_DIM
    qk_rope_head_dim: int = DSV4_QK_ROPE_HEAD_DIM
    v_head_dim: int = DSV4_V_HEAD_DIM
    rope_mode: int = 0
    enable_indexer: int = 1
    index_n_heads: int = DSV4_INDEX_N_HEADS
    index_head_dim: int = DSV4_INDEX_HEAD_DIM
    index_kpool: int = DSV4_INDEX_KPOOL
    index_topk: int = DSV4_INDEX_TOPK
    window_size: int = DSV4_WINDOW_SIZE
    num_routed_experts: int = DSV4_NUM_ROUTED_EXPERTS
    top_k: int = DSV4_TOP_K
    router_num_groups: int = DSV4_ROUTER_NUM_GROUPS
    router_topk_groups: int = DSV4_ROUTER_TOPK_GROUPS
    norm_topk_prob: int = 1
    shared_inter_size: int = DSV4_SHARED_INTER_SIZE
    moe_inter_size: int = DSV4_MOE_INTER_SIZE
    rms_norm_eps: float = 1e-6
    hc_eps: float = 1e-6
    mhc_post_mult: float = DSV4_MHC_POST_MULT
    softmax_scale: float = DSV4_SOFTMAX_SCALE
    routed_scaling_factor: float = DSV4_ROUTED_SCALING_FACTOR
    swiglu_limit: float = DSV4_SWIGLU_LIMIT
    idx_k_norm_eps: float = 1e-6
    tp_group: str = ""
    ep_group: str = ""
    tp_algorithm: str = "AlltoAll=level0:fullmesh;level1:pairwise"
    ep_algorithm: str = "AlltoAll=level0:fullmesh;level1:pairwise"

    @classmethod
    def from_variant(
        cls,
        variant: str = "deepseek_v4",
        *,
        tp_world_size: int = 2,
        tp_rank: int = 0,
        ep_world_size: int = 2,
        ep_rank: int = 0,
        **overrides: Any,
    ) -> DeepSeekV4TopologyConfig:
        """Build a topology config pre-populated from DeepSeek-V4 or DeepSeek-V4.1-Flash defaults."""
        prof = resolve_dsv4_profile(variant)
        kwargs: dict[str, Any] = {
            "model_variant": prof.name,
            "tp_world_size": tp_world_size,
            "tp_rank": tp_rank,
            "ep_world_size": ep_world_size,
            "ep_rank": ep_rank,
            "enable_mhc": prof.enable_mhc,
            "hc_mult": prof.hc_mult,
            "sinkhorn_iters": prof.sinkhorn_iters,
            "hidden_size": prof.hidden_size,
            "num_heads": prof.num_heads,
            "q_lora_rank": prof.q_lora_rank,
            "kv_lora_rank": prof.kv_lora_rank,
            "qk_nope_head_dim": prof.qk_nope_head_dim,
            "qk_rope_head_dim": prof.qk_rope_head_dim,
            "v_head_dim": prof.v_head_dim,
            "index_n_heads": prof.index_n_heads,
            "index_head_dim": prof.index_head_dim,
            "index_kpool": prof.index_kpool,
            "index_topk": prof.index_topk,
            "window_size": prof.window_size,
            "num_routed_experts": prof.num_routed_experts,
            "top_k": prof.top_k,
            "router_num_groups": prof.router_num_groups,
            "router_topk_groups": prof.router_topk_groups,
            "norm_topk_prob": prof.norm_topk_prob,
            "shared_inter_size": prof.shared_inter_size,
            "moe_inter_size": prof.moe_inter_size,
            "rms_norm_eps": prof.rms_norm_eps,
            "hc_eps": prof.hc_eps,
            "mhc_post_mult": prof.mhc_post_mult,
            "softmax_scale": prof.softmax_scale,
            "routed_scaling_factor": prof.routed_scaling_factor,
            "swiglu_limit": prof.swiglu_limit,
            "idx_k_norm_eps": prof.idx_k_norm_eps,
        }
        kwargs.update(overrides)
        return cls(**kwargs)


def validate_dsv4_topology(cfg: DeepSeekV4TopologyConfig) -> DeepSeekV4LocalDims:
    """Validate DeepSeek-V4 / V4.1-Flash TP/EP/DP/mHC/Indexer/Router/MTP topology."""
    validate_dsv4_tp_world_size(
        cfg.tp_world_size,
        num_heads=cfg.num_heads,
        shared_inter_size=cfg.shared_inter_size,
        moe_inter_size=cfg.moe_inter_size,
        moe_mode=cfg.moe_mode,
    )
    if cfg.dp_size < 1:
        raise ValueError(f"dp_size must be >= 1, got {cfg.dp_size}")
    if cfg.moe_mode not in (0, 1):
        raise ValueError(f"moe_mode must be 0 (EP) or 1 (Routed-TP), got {cfg.moe_mode}")
    if cfg.tokens_per_req not in DSV4_VALID_TOKENS_PER_REQ:
        raise ValueError(f"tokens_per_req must be in {DSV4_VALID_TOKENS_PER_REQ}, got {cfg.tokens_per_req}")
    if not 1 <= cfg.max_rows <= DSV4_MAX_TBATCH_ROWS:
        raise ValueError(f"max_rows must be in [1, {DSV4_MAX_TBATCH_ROWS}], got {cfg.max_rows}")
    if cfg.ep_world_size < 1 or not 0 <= cfg.ep_rank < cfg.ep_world_size:
        raise ValueError(f"invalid ep_rank={cfg.ep_rank} for ep_world_size={cfg.ep_world_size}")

    dims = dsv4_local_dims(
        cfg.tp_world_size,
        tp_rank=cfg.tp_rank,
        ep_world_size=cfg.ep_world_size,
        moe_mode=cfg.moe_mode,
        num_heads=cfg.num_heads,
        q_lora_rank=cfg.q_lora_rank,
        kv_lora_rank=cfg.kv_lora_rank,
        qk_rope_head_dim=cfg.qk_rope_head_dim,
        num_routed_experts=cfg.num_routed_experts,
        shared_inter_size=cfg.shared_inter_size,
        moe_inter_size=cfg.moe_inter_size,
        enable_mhc=cfg.enable_mhc,
        hc_mult=cfg.hc_mult,
    )
    DeepSeekV4LayerAttrs(
        enable_mhc=cfg.enable_mhc,
        hc_mult=cfg.hc_mult if cfg.enable_mhc == 1 else 1,
        sinkhorn_iters=cfg.sinkhorn_iters,
        num_local_heads=dims.num_local_heads,
        q_lora_rank=cfg.q_lora_rank,
        kv_lora_rank=cfg.kv_lora_rank,
        qk_nope_head_dim=cfg.qk_nope_head_dim,
        qk_rope_head_dim=cfg.qk_rope_head_dim,
        v_head_dim=cfg.v_head_dim,
        rope_mode=cfg.rope_mode,
        enable_indexer=cfg.enable_indexer,
        index_n_heads=cfg.index_n_heads,
        index_head_dim=cfg.index_head_dim,
        index_kpool=cfg.index_kpool,
        index_topk=cfg.index_topk,
        window_size=cfg.window_size,
        num_routed_experts=cfg.num_routed_experts,
        top_k=cfg.top_k,
        router_num_groups=cfg.router_num_groups,
        router_topk_groups=cfg.router_topk_groups,
        norm_topk_prob=cfg.norm_topk_prob,
        moe_mode=cfg.moe_mode,
        tokens_per_req=cfg.tokens_per_req,
        reduce_attn_tp=cfg.reduce_attn_tp if cfg.tp_world_size > 1 else 0,
        tp_world_size=cfg.tp_world_size,
        tp_rank=cfg.tp_rank,
        ep_world_size=cfg.ep_world_size,
        ep_rank=cfg.ep_rank,
        rms_norm_eps=cfg.rms_norm_eps,
        hc_eps=cfg.hc_eps,
        mhc_post_mult=cfg.mhc_post_mult,
        softmax_scale=cfg.softmax_scale,
        routed_scaling_factor=cfg.routed_scaling_factor,
        swiglu_limit=cfg.swiglu_limit,
        idx_k_norm_eps=cfg.idx_k_norm_eps,
        tp_group=cfg.tp_group,
        ep_group=cfg.ep_group,
        tp_algorithm=cfg.tp_algorithm,
        ep_algorithm=cfg.ep_algorithm,
    ).validate()
    return dims


@dataclass(frozen=True)
class DeepSeekV4SessionConfig:
    """Extension invocation configuration for LightningDeepSeekMlaMoe."""

    opapi_path: str = ""
    use_repeatable_executor: bool = True


class DeepSeekV4KernelSession:
    """Thin Python wrapper around the dsv4_ext pybind11 extension."""

    def __init__(self, ext: Any, config: DeepSeekV4SessionConfig | None = None) -> None:
        self.ext = ext
        self.config = config or DeepSeekV4SessionConfig()
        supports_fn = getattr(ext, "supports_repeatable_executor", None)
        self._supports_repeatable = bool(
            self.config.use_repeatable_executor and callable(supports_fn) and supports_fn()
        )

    @property
    def supports_repeatable(self) -> bool:
        return self._supports_repeatable

    def execute_out(
        self,
        inputs: list[torch.Tensor | None],
        outputs: list[torch.Tensor],
        attrs: DeepSeekV4LayerAttrs,
    ) -> list[torch.Tensor]:
        """Invoke one-shot lightning_deepseek_mla_moe_out with exact ABI ordering."""
        tp_group, ep_group, tp_alg, ep_alg = attrs.to_mc2_strings()
        return self.ext.lightning_deepseek_mla_moe_out(
            inputs,
            outputs,
            attrs.to_int_attrs(),
            attrs.to_float_attrs(),
            tp_group,
            ep_group,
            tp_alg,
            ep_alg,
            self.config.opapi_path,
        )

    def prepare(
        self,
        inputs: list[torch.Tensor | None],
        outputs: list[torch.Tensor],
        attrs: DeepSeekV4LayerAttrs,
        *,
        shared_workspace: torch.Tensor | None = None,
    ) -> Any:
        """Build a repeatable PreparedLightningDeepSeekMlaMoe executor for NPUGraph replay."""
        tp_group, ep_group, tp_alg, ep_alg = attrs.to_mc2_strings()
        return self.ext.prepare_lightning_deepseek_mla_moe(
            inputs,
            outputs,
            attrs.to_int_attrs(),
            attrs.to_float_attrs(),
            tp_group,
            ep_group,
            tp_alg,
            ep_alg,
            shared_workspace,
            self.config.opapi_path,
        )


@dataclass
class DeepSeekV4BootstrapBundle:
    """Initialized DeepSeek-V4 / V4.1 LightningKernel runtime objects returned by bootstrap."""

    local_dims: DeepSeekV4LocalDims
    library_probe: DeepSeekV4OpapiProbeResult
    async_warnings: tuple[str, ...]
    session: DeepSeekV4KernelSession
    coordinator: DeepSeekV4StepDecodeCoordinator
    graph_controller: DeepSeekV4MegaKernelGraphController


def bootstrap_dsv4_lightning_kernel(
    layers: Sequence[Any],
    *,
    topology_cfg: DeepSeekV4TopologyConfig,
    ext: Any,
    device: torch.device | str = "cpu",
    max_blocks_per_req: int = 64,
    max_idx_blocks_per_req: int | None = None,
    enable_mtp_tbatch: bool = True,
    async_scheduling: bool = False,
    require_sync_status: bool = False,
    export_topk_layers: Sequence[int] = (),
    opapi_path: str | None = None,
    env: Mapping[str, str] | None = None,
    dlopen_fn: Callable[[str], Any] | None = None,
    skip_opapi_probe: bool = False,
    allow_nz_to_nd_dense: bool = False,
) -> DeepSeekV4BootstrapBundle:
    """Run cold admission, G97/G98 checks, zero-copy weight binding, and controller setup."""
    local_dims = validate_dsv4_topology(topology_cfg)
    if skip_opapi_probe:
        probe = DeepSeekV4OpapiProbeResult(
            found=True,
            library_path=opapi_path,
            symbol_pair=DSV4_PRIMARY_SYMBOL_PAIR,
            searched_paths=(),
            reason="skipped",
        )
    else:
        probe = probe_dsv4_opapi_library(explicit_path=opapi_path, env=env, dlopen_fn=dlopen_fn)
        if not probe.found:
            raise RuntimeError(f"DeepSeek-V4 G98 opapi probe failed: {probe.reason} (searched={probe.searched_paths})")

    async_warnings = tuple(
        check_async_scheduling_guard(
            async_scheduling=async_scheduling,
            require_sync_status=require_sync_status,
            env=env,
        )
    )
    session = DeepSeekV4KernelSession(ext, DeepSeekV4SessionConfig(opapi_path=probe.library_path or ""))
    export_set = set(export_topk_layers)
    eff_hc_mult = topology_cfg.hc_mult if topology_cfg.enable_mhc == 1 else 1

    adapters: list[DeepSeekV4DecodeLayerAdapter] = []
    for pos, layer in enumerate(layers):
        layer_idx = int(getattr(layer, "layer_idx", pos))
        layer_enable_indexer = (
            topology_cfg.enable_indexer
            if getattr(getattr(layer, "self_attn", None), "indexer", None) is not None
            else 0
        )
        weights = extract_dsv4_layer_weights(
            layer,
            tp_world_size=topology_cfg.tp_world_size,
            tp_rank=topology_cfg.tp_rank,
            ep_world_size=topology_cfg.ep_world_size,
            moe_mode=topology_cfg.moe_mode,
            enable_mhc=topology_cfg.enable_mhc,
            hc_mult=eff_hc_mult,
            enable_indexer=layer_enable_indexer,
            hidden_size=topology_cfg.hidden_size,
            num_heads=topology_cfg.num_heads,
            q_lora_rank=topology_cfg.q_lora_rank,
            kv_lora_rank=topology_cfg.kv_lora_rank,
            qk_nope_head_dim=topology_cfg.qk_nope_head_dim,
            qk_rope_head_dim=topology_cfg.qk_rope_head_dim,
            v_head_dim=topology_cfg.v_head_dim,
            index_n_heads=topology_cfg.index_n_heads,
            index_head_dim=topology_cfg.index_head_dim,
            num_routed_experts=topology_cfg.num_routed_experts,
            shared_inter_size=topology_cfg.shared_inter_size,
            moe_inter_size=topology_cfg.moe_inter_size,
            allow_nz_to_nd_dense=allow_nz_to_nd_dense,
        )
        attrs = DeepSeekV4LayerAttrs(
            enable_mhc=topology_cfg.enable_mhc,
            hc_mult=eff_hc_mult,
            sinkhorn_iters=topology_cfg.sinkhorn_iters,
            num_local_heads=local_dims.num_local_heads,
            q_lora_rank=topology_cfg.q_lora_rank,
            kv_lora_rank=topology_cfg.kv_lora_rank,
            qk_nope_head_dim=topology_cfg.qk_nope_head_dim,
            qk_rope_head_dim=topology_cfg.qk_rope_head_dim,
            v_head_dim=topology_cfg.v_head_dim,
            rope_mode=topology_cfg.rope_mode,
            enable_indexer=layer_enable_indexer,
            index_n_heads=topology_cfg.index_n_heads,
            index_head_dim=topology_cfg.index_head_dim,
            index_kpool=topology_cfg.index_kpool,
            index_topk=topology_cfg.index_topk,
            window_size=topology_cfg.window_size,
            num_routed_experts=topology_cfg.num_routed_experts,
            top_k=topology_cfg.top_k,
            router_num_groups=topology_cfg.router_num_groups,
            router_topk_groups=topology_cfg.router_topk_groups,
            norm_topk_prob=topology_cfg.norm_topk_prob,
            moe_mode=topology_cfg.moe_mode,
            tokens_per_req=topology_cfg.tokens_per_req,
            reduce_attn_tp=topology_cfg.reduce_attn_tp if topology_cfg.tp_world_size > 1 else 0,
            tp_world_size=topology_cfg.tp_world_size,
            tp_rank=topology_cfg.tp_rank,
            ep_world_size=topology_cfg.ep_world_size,
            ep_rank=topology_cfg.ep_rank,
            rms_norm_eps=topology_cfg.rms_norm_eps,
            hc_eps=topology_cfg.hc_eps,
            mhc_post_mult=topology_cfg.mhc_post_mult,
            softmax_scale=topology_cfg.softmax_scale,
            routed_scaling_factor=topology_cfg.routed_scaling_factor,
            swiglu_limit=topology_cfg.swiglu_limit,
            idx_k_norm_eps=topology_cfg.idx_k_norm_eps,
            tp_group=topology_cfg.tp_group,
            ep_group=topology_cfg.ep_group,
            tp_algorithm=topology_cfg.tp_algorithm,
            ep_algorithm=topology_cfg.ep_algorithm,
        )
        adapters.append(
            DeepSeekV4DecodeLayerAdapter(
                layer_idx=layer_idx,
                weights=weights,
                attrs=attrs,
                session=session,
                export_topk_indices=layer_idx in export_set and layer_enable_indexer == 1,
                kv_source_layer=getattr(layer, "kv_source_layer", None),
                index_source_layer=getattr(layer, "index_source_layer", None),
            )
        )

    coordinator = DeepSeekV4StepDecodeCoordinator(
        adapters=adapters,
        enable_mtp_tbatch=enable_mtp_tbatch,
        require_sync_status=require_sync_status,
    )
    graph_controller = DeepSeekV4MegaKernelGraphController(
        coordinator=coordinator,
        max_rows=topology_cfg.max_rows,
        max_blocks_per_req=max_blocks_per_req,
        max_idx_blocks_per_req=max_idx_blocks_per_req,
        hidden_size=topology_cfg.hidden_size,
        enable_mhc=topology_cfg.enable_mhc,
        hc_mult=eff_hc_mult,
        device=device,
        require_sync_status=require_sync_status,
    )
    return DeepSeekV4BootstrapBundle(
        local_dims=local_dims,
        library_probe=probe,
        async_warnings=async_warnings,
        session=session,
        coordinator=coordinator,
        graph_controller=graph_controller,
    )
