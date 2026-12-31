# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Bootstrap, multi-OPP G98 dlopen probe, G97 async guard, and topology admission for Qwen4Exp."""

from __future__ import annotations

import ctypes
import os
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from vllm_ascend.models.qwen4_exp.mega_kernel_abi import (
    QWEN4_BLOCK_TOPK,
    QWEN4_COMPRESS_RATIO,
    QWEN4_HC_LOWRANK,
    QWEN4_HC_STREAMS,
    QWEN4_HEAD_DIM,
    QWEN4_HIDDEN_SIZE,
    QWEN4_INDEX_HEAD_DIM,
    QWEN4_INDEX_N_HEADS,
    QWEN4_MAX_T1_ROWS,
    QWEN4_MAX_TBATCH_ROWS,
    QWEN4_MOE_INTER_SIZE,
    QWEN4_NUM_KV_HEADS,
    QWEN4_NUM_Q_HEADS,
    QWEN4_NUM_ROUTED_EXPERTS,
    QWEN4_PAGE_SIZE,
    QWEN4_ROTARY_DIM,
    QWEN4_SHARED_INTER_SIZE,
    QWEN4_TOP_K,
    QWEN4_VALID_HC_STREAMS,
    QWEN4_VALID_INDEXER_MODES,
    Qwen4LayerAttrs,
    Qwen4LocalDims,
    qwen4_local_dims,
    validate_qwen4_tp_world_size,
)
from vllm_ascend.models.qwen4_exp.mega_kernel_adapter import (
    Qwen4DecodeLayerAdapter,
    Qwen4MegaKernelGraphController,
    Qwen4StepDecodeCoordinator,
)
from vllm_ascend.models.qwen4_exp.mega_kernel_weights import extract_qwen4_layer_weights

try:
    from vllm.logger import logger
except ImportError:
    import logging

    logger = logging.getLogger("vllm")

QWEN4_PRIMARY_SYMBOL_PAIR = (
    "aclnnInnerLightningQwen4QsaMoeGetWorkspaceSize",
    "aclnnLightningQwen4QsaMoeRun",
)
QWEN4_FALLBACK_SYMBOL_PAIR = (
    "aclnnLightningQwen4QsaMoeGetWorkspaceSize",
    "aclnnLightningQwen4QsaMoe",
)


@dataclass(frozen=True)
class Qwen4OpapiProbeResult:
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


def probe_qwen4_opapi_library(
    *,
    explicit_path: str | None = None,
    env: Mapping[str, str] | None = None,
    dlopen_fn: Callable[[str], Any] | None = None,
) -> Qwen4OpapiProbeResult:
    """G98 multi-OPP dlopen guard verifying LightningQwen4QsaMoe ACLNN symbols.

    Search precedence matches ``qwen4_ext.cpp::ResolveOpapiSymbol``:
      1. ``explicit_path`` (e.g. ``qwen4_lightning_kernel_config.opapi_path``)
      2. ``QWEN4_OPAPI_PATH`` environment variable
      3. Every colon-separated directory in ``ASCEND_CUSTOM_OPP_PATH`` via
         ``<dir>/op_api/lib/libcust_opapi.so``
      4. Default dynamic linker lookup ``libcust_opapi.so``
    """
    effective_env = os.environ if env is None else env
    loader = _default_dlopen if dlopen_fn is None else dlopen_fn

    candidates: list[str] = []
    if explicit_path:
        candidates.append(explicit_path)
    env_opapi = effective_env.get("QWEN4_OPAPI_PATH", "").strip()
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
        for pair in (QWEN4_PRIMARY_SYMBOL_PAIR, QWEN4_FALLBACK_SYMBOL_PAIR):
            if _has_symbol(handle, pair[0]) and _has_symbol(handle, pair[1]):
                return Qwen4OpapiProbeResult(
                    found=True,
                    library_path=path,
                    symbol_pair=pair,
                    searched_paths=tuple(searched),
                    reason="resolved",
                )

    return Qwen4OpapiProbeResult(
        found=False,
        library_path=None,
        symbol_pair=None,
        searched_paths=tuple(searched),
        reason=(
            "LightningQwen4QsaMoe ACLNN symbols not found in any candidate libcust_opapi.so; "
            "verify ASCEND_CUSTOM_OPP_PATH or QWEN4_OPAPI_PATH points to the installed Qwen4 custom OPP"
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
            "Qwen4 LightningKernel with --async-scheduling recommends VLLM_ASCEND_FAST_TOPP_128=0 "
            f"(current={fast_topp!r}) to avoid host D2H synchronization stalls."
        )
        logger.warning("%s", msg)
        warnings.append(msg)

    if require_sync_status:
        msg = (
            "Qwen4 LightningKernel require_sync_status=True forces per-step status_out D2H reads, "
            "which reduces --async-scheduling overlap; keep require_sync_status=False in production."
        )
        logger.warning("%s", msg)
        warnings.append(msg)

    return warnings


@dataclass(frozen=True)
class Qwen4TopologyConfig:
    """Validated deployment topology for Qwen4Exp (QSA + Lightning Indexer + HC + MoE)."""

    tp_world_size: int = 2
    tp_rank: int = 0
    ep_world_size: int = 2
    ep_rank: int = 0
    dp_size: int = 1
    hc_streams: int = QWEN4_HC_STREAMS
    hc_lowrank: int = QWEN4_HC_LOWRANK
    indexer_mode: int = 1
    moe_mode: int = 1
    router_mode: int = 0
    norm_topk_prob: int = 1
    max_rows: int = QWEN4_MAX_T1_ROWS
    tokens_per_req: int = 1
    reduce_attn_tp: int = 1
    hidden_size: int = QWEN4_HIDDEN_SIZE
    head_dim: int = QWEN4_HEAD_DIM
    rotary_dim: int = QWEN4_ROTARY_DIM
    num_q_heads: int = QWEN4_NUM_Q_HEADS
    num_kv_heads: int = QWEN4_NUM_KV_HEADS
    index_n_heads: int = QWEN4_INDEX_N_HEADS
    index_head_dim: int = QWEN4_INDEX_HEAD_DIM
    compress_ratio: int = QWEN4_COMPRESS_RATIO
    block_topk: int = QWEN4_BLOCK_TOPK
    num_routed_experts: int = QWEN4_NUM_ROUTED_EXPERTS
    top_k: int = QWEN4_TOP_K
    shared_inter_size: int = QWEN4_SHARED_INTER_SIZE
    moe_inter_size: int = QWEN4_MOE_INTER_SIZE
    rms_norm_eps: float = 1e-6
    qk_norm_eps: float = 1e-6
    softmax_scale: float = 0.0625
    routed_scaling_factor: float = 1.0
    swiglu_limit: float = 0.0
    tp_group: str = ""
    ep_group: str = ""
    tp_algorithm: str = "AlltoAll=level0:fullmesh;level1:pairwise"
    ep_algorithm: str = "AlltoAll=level0:fullmesh;level1:pairwise"


def validate_qwen4_topology(cfg: Qwen4TopologyConfig) -> Qwen4LocalDims:
    """Validate Qwen4 TP/EP/DP/HC/Indexer/MTP topology and return per-rank dimensions."""
    if cfg.moe_mode not in (0, 1):
        raise ValueError(f"moe_mode must be 0 (EP) or 1 (Routed-TP), got {cfg.moe_mode}")
    validate_qwen4_tp_world_size(
        cfg.tp_world_size,
        num_q_heads=cfg.num_q_heads,
        moe_inter_size=cfg.moe_inter_size,
        moe_mode=cfg.moe_mode,
    )
    if cfg.dp_size < 1:
        raise ValueError(f"dp_size must be >= 1, got {cfg.dp_size}")
    if cfg.hc_streams not in QWEN4_VALID_HC_STREAMS:
        raise ValueError(f"hc_streams must be one of {QWEN4_VALID_HC_STREAMS}, got {cfg.hc_streams}")
    if cfg.hc_streams > 1 and cfg.hc_lowrank <= 0:
        raise ValueError(f"hc_lowrank must be positive when hc_streams={cfg.hc_streams}, got {cfg.hc_lowrank}")
    if cfg.indexer_mode not in QWEN4_VALID_INDEXER_MODES:
        raise ValueError(f"indexer_mode must be one of {QWEN4_VALID_INDEXER_MODES}, got {cfg.indexer_mode}")
    if cfg.compress_ratio <= 0 or QWEN4_PAGE_SIZE % cfg.compress_ratio != 0:
        raise ValueError(f"compress_ratio={cfg.compress_ratio} must divide page_size={QWEN4_PAGE_SIZE}")
    if cfg.router_mode not in (0, 1):
        raise ValueError(f"router_mode must be 0 (softmax) or 1 (sigmoid+bias), got {cfg.router_mode}")
    if cfg.tokens_per_req not in (1, 2, 3, 4):
        raise ValueError(f"tokens_per_req must be in {{1, 2, 3, 4}}, got {cfg.tokens_per_req}")
    if not 1 <= cfg.max_rows <= QWEN4_MAX_TBATCH_ROWS:
        raise ValueError(f"max_rows must be in [1, {QWEN4_MAX_TBATCH_ROWS}], got {cfg.max_rows}")
    if cfg.ep_world_size < 1 or not 0 <= cfg.ep_rank < cfg.ep_world_size:
        raise ValueError(f"invalid ep_rank={cfg.ep_rank} for ep_world_size={cfg.ep_world_size}")

    return qwen4_local_dims(
        cfg.tp_world_size,
        tp_rank=cfg.tp_rank,
        ep_world_size=cfg.ep_world_size,
        moe_mode=cfg.moe_mode,
        num_q_heads=cfg.num_q_heads,
        num_kv_heads=cfg.num_kv_heads,
        num_routed_experts=cfg.num_routed_experts,
        shared_inter_size=cfg.shared_inter_size,
        moe_inter_size=cfg.moe_inter_size,
    )


@dataclass(frozen=True)
class Qwen4SessionConfig:
    """Extension invocation configuration for LightningQwen4QsaMoe."""

    opapi_path: str = ""
    use_repeatable_executor: bool = True


class Qwen4KernelSession:
    """Thin Python wrapper around the qwen4_ext pybind11 extension."""

    def __init__(self, ext: Any, config: Qwen4SessionConfig | None = None) -> None:
        self.ext = ext
        self.config = config or Qwen4SessionConfig()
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
        attrs: Qwen4LayerAttrs,
    ) -> list[torch.Tensor]:
        """Invoke one-shot lightning_qwen4_qsa_moe_out with exact ABI ordering."""
        tp_group, ep_group, tp_alg, ep_alg = attrs.to_mc2_strings()
        return self.ext.lightning_qwen4_qsa_moe_out(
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
        attrs: Qwen4LayerAttrs,
        *,
        shared_workspace: torch.Tensor | None = None,
    ) -> Any:
        """Build a repeatable PreparedLightningQwen4QsaMoe executor for NPUGraph replay."""
        tp_group, ep_group, tp_alg, ep_alg = attrs.to_mc2_strings()
        return self.ext.prepare_lightning_qwen4_qsa_moe(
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


def collect_qwen4_qsa_moe_layers(model_or_layers: Any) -> list[Any]:
    """Collect QSA+MoE decoder layers from an AscendQwen4ExpModel or explicit layer sequence."""
    if isinstance(model_or_layers, Sequence):
        candidates = list(model_or_layers)
    else:
        backbone = getattr(model_or_layers, "model", model_or_layers)
        raw_layers = getattr(backbone, "layers", None)
        if raw_layers is None:
            raise ValueError("model_or_layers must be a layer sequence or expose .layers")
        start = int(getattr(backbone, "start_layer", 0))
        end = int(getattr(backbone, "end_layer", len(raw_layers)))
        candidates = list(raw_layers[start:end])
    return [
        layer
        for layer in candidates
        if getattr(layer, "self_attn", None) is not None and getattr(layer, "mlp", None) is not None
    ]


@dataclass
class Qwen4BootstrapBundle:
    """Initialized Qwen4 LightningKernel runtime objects returned by bootstrap."""

    local_dims: Qwen4LocalDims
    library_probe: Qwen4OpapiProbeResult
    async_warnings: tuple[str, ...]
    session: Qwen4KernelSession
    coordinator: Qwen4StepDecodeCoordinator
    graph_controller: Qwen4MegaKernelGraphController


def bootstrap_qwen4_lightning_kernel(
    model_or_layers: Any,
    *,
    topology_cfg: Qwen4TopologyConfig,
    ext: Any,
    device: torch.device | str = "cpu",
    max_blocks_per_req: int = 64,
    enable_mtp_tbatch: bool = True,
    async_scheduling: bool = False,
    require_sync_status: bool = False,
    share_selected_blocks_buffer: bool = True,
    opapi_path: str | None = None,
    env: Mapping[str, str] | None = None,
    dlopen_fn: Callable[[str], Any] | None = None,
    skip_opapi_probe: bool = False,
    allow_nz_to_nd_dense: bool = False,
) -> Qwen4BootstrapBundle:
    """Run cold admission, G97/G98 checks, zero-copy weight binding, and controller setup."""
    local_dims = validate_qwen4_topology(topology_cfg)
    layers = collect_qwen4_qsa_moe_layers(model_or_layers)
    if not layers:
        raise ValueError("no QSA+MoE decoder layers found for Qwen4 LightningKernel bootstrap")

    if skip_opapi_probe:
        probe = Qwen4OpapiProbeResult(
            found=True,
            library_path=opapi_path,
            symbol_pair=QWEN4_PRIMARY_SYMBOL_PAIR,
            searched_paths=(),
            reason="skipped",
        )
    else:
        probe = probe_qwen4_opapi_library(explicit_path=opapi_path, env=env, dlopen_fn=dlopen_fn)
        if not probe.found:
            raise RuntimeError(f"Qwen4 G98 opapi probe failed: {probe.reason} (searched={probe.searched_paths})")

    async_warnings = tuple(
        check_async_scheduling_guard(
            async_scheduling=async_scheduling,
            require_sync_status=require_sync_status,
            env=env,
        )
    )
    session = Qwen4KernelSession(ext, Qwen4SessionConfig(opapi_path=probe.library_path or ""))

    adapters: list[Qwen4DecodeLayerAdapter] = []
    for pos, layer in enumerate(layers):
        layer_idx = int(getattr(layer, "layer_idx", pos))
        weights = extract_qwen4_layer_weights(
            layer,
            tp_world_size=topology_cfg.tp_world_size,
            tp_rank=topology_cfg.tp_rank,
            ep_world_size=topology_cfg.ep_world_size,
            moe_mode=topology_cfg.moe_mode,
            hc_streams=topology_cfg.hc_streams,
            hc_lowrank=topology_cfg.hc_lowrank,
            indexer_mode=topology_cfg.indexer_mode,
            hidden_size=topology_cfg.hidden_size,
            head_dim=topology_cfg.head_dim,
            num_q_heads=topology_cfg.num_q_heads,
            num_kv_heads=topology_cfg.num_kv_heads,
            index_n_heads=topology_cfg.index_n_heads,
            index_head_dim=topology_cfg.index_head_dim,
            num_routed_experts=topology_cfg.num_routed_experts,
            shared_inter_size=topology_cfg.shared_inter_size,
            moe_inter_size=topology_cfg.moe_inter_size,
            allow_nz_to_nd_dense=allow_nz_to_nd_dense,
        )
        attrs = Qwen4LayerAttrs(
            hc_streams=topology_cfg.hc_streams,
            hc_lowrank=topology_cfg.hc_lowrank,
            indexer_mode=topology_cfg.indexer_mode,
            num_local_q_heads=local_dims.num_local_q_heads,
            num_local_kv_heads=local_dims.num_local_kv_heads,
            head_dim=topology_cfg.head_dim,
            rotary_dim=topology_cfg.rotary_dim,
            index_n_heads=topology_cfg.index_n_heads,
            index_head_dim=topology_cfg.index_head_dim,
            compress_ratio=topology_cfg.compress_ratio,
            block_topk=topology_cfg.block_topk,
            num_routed_experts=topology_cfg.num_routed_experts,
            top_k=topology_cfg.top_k,
            router_mode=topology_cfg.router_mode,
            norm_topk_prob=topology_cfg.norm_topk_prob,
            moe_mode=topology_cfg.moe_mode,
            tokens_per_req=topology_cfg.tokens_per_req,
            reduce_attn_tp=topology_cfg.reduce_attn_tp if topology_cfg.tp_world_size > 1 else 0,
            tp_world_size=topology_cfg.tp_world_size,
            tp_rank=topology_cfg.tp_rank,
            ep_world_size=topology_cfg.ep_world_size,
            ep_rank=topology_cfg.ep_rank,
            rms_norm_eps=topology_cfg.rms_norm_eps,
            qk_norm_eps=topology_cfg.qk_norm_eps,
            softmax_scale=topology_cfg.softmax_scale,
            routed_scaling_factor=topology_cfg.routed_scaling_factor,
            swiglu_limit=topology_cfg.swiglu_limit,
            tp_group=topology_cfg.tp_group,
            ep_group=topology_cfg.ep_group,
            tp_algorithm=topology_cfg.tp_algorithm,
            ep_algorithm=topology_cfg.ep_algorithm,
        )
        has_ple = getattr(layer, "ple", None) is not None or bool(getattr(layer, "has_ple", False))
        adapters.append(
            Qwen4DecodeLayerAdapter(
                layer_idx=layer_idx,
                weights=weights,
                attrs=attrs,
                session=session,
                has_ple=has_ple,
            )
        )

    coordinator = Qwen4StepDecodeCoordinator(
        adapters=adapters,
        enable_mtp_tbatch=enable_mtp_tbatch,
        require_sync_status=require_sync_status,
        share_selected_blocks_buffer=share_selected_blocks_buffer,
    )
    graph_controller = Qwen4MegaKernelGraphController(
        coordinator=coordinator,
        max_rows=topology_cfg.max_rows,
        max_blocks_per_req=max_blocks_per_req,
        hidden_size=topology_cfg.hidden_size,
        hc_streams=topology_cfg.hc_streams,
        device=device,
        require_sync_status=require_sync_status,
    )
    return Qwen4BootstrapBundle(
        local_dims=local_dims,
        library_probe=probe,
        async_warnings=async_warnings,
        session=session,
        coordinator=coordinator,
        graph_controller=graph_controller,
    )
