# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Bootstrap, multi-OPP G98 dlopen probe, G97 async guard, and topology admission for WeLM-V4."""

from __future__ import annotations

import ctypes
import os
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from vllm_ascend.models.welm.mega_kernel_abi import (
    WELM_HEAD_DIM,
    WELM_HIDDEN_SIZE,
    WELM_MAX_T1_ROWS,
    WELM_MAX_TBATCH_ROWS,
    WELM_MOE_INTER_SIZE,
    WELM_NUM_KV_HEADS,
    WELM_NUM_Q_HEADS,
    WELM_NUM_ROUTED_EXPERTS,
    WELM_ROTARY_DIM,
    WELM_SHARED_INTER_SIZE,
    WELM_TOP_K,
    WelmKvMirrorTopology,
    WelmLayerAttrs,
    WelmLocalDims,
    validate_welm_tp_world_size,
    welm_local_dims,
)
from vllm_ascend.models.welm.mega_kernel_adapter import (
    WelmDecodeLayerAdapter,
    WelmMegaKernelGraphController,
    WelmStepDecodeCoordinator,
)
from vllm_ascend.models.welm.mega_kernel_weights import extract_welm_layer_weights

try:
    from vllm.logger import logger
except ImportError:
    import logging

    logger = logging.getLogger("vllm")

WELM_PRIMARY_SYMBOL_PAIR = (
    "aclnnInnerLightningWelmGqaMoeGetWorkspaceSize",
    "aclnnLightningWelmGqaMoeRun",
)
WELM_FALLBACK_SYMBOL_PAIR = (
    "aclnnLightningWelmGqaMoeGetWorkspaceSize",
    "aclnnLightningWelmGqaMoe",
)


@dataclass(frozen=True)
class WelmOpapiProbeResult:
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


def probe_welm_opapi_library(
    *,
    explicit_path: str | None = None,
    env: Mapping[str, str] | None = None,
    dlopen_fn: Callable[[str], Any] | None = None,
) -> WelmOpapiProbeResult:
    """G98 multi-OPP dlopen guard verifying LightningWelmGqaMoe ACLNN symbols.

    Search precedence matches ``welm_ext.cpp::ResolveOpapiSymbol``:
      1. ``explicit_path`` (e.g. ``welm_lightning_kernel_config.opapi_path``)
      2. ``WELM_OPAPI_PATH`` environment variable
      3. Every colon-separated directory in ``ASCEND_CUSTOM_OPP_PATH`` via
         ``<dir>/op_api/lib/libcust_opapi.so``
      4. Default dynamic linker lookup ``libcust_opapi.so``
    """
    effective_env = os.environ if env is None else env
    loader = _default_dlopen if dlopen_fn is None else dlopen_fn

    candidates: list[str] = []
    if explicit_path:
        candidates.append(explicit_path)
    env_opapi = effective_env.get("WELM_OPAPI_PATH", "").strip()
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
        for pair in (WELM_PRIMARY_SYMBOL_PAIR, WELM_FALLBACK_SYMBOL_PAIR):
            if _has_symbol(handle, pair[0]) and _has_symbol(handle, pair[1]):
                return WelmOpapiProbeResult(
                    found=True,
                    library_path=path,
                    symbol_pair=pair,
                    searched_paths=tuple(searched),
                    reason="resolved",
                )

    return WelmOpapiProbeResult(
        found=False,
        library_path=None,
        symbol_pair=None,
        searched_paths=tuple(searched),
        reason=(
            "LightningWelmGqaMoe ACLNN symbols not found in any candidate libcust_opapi.so; "
            "verify ASCEND_CUSTOM_OPP_PATH or WELM_OPAPI_PATH points to the installed WeLM custom OPP"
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
            "WeLM LightningKernel with --async-scheduling recommends VLLM_ASCEND_FAST_TOPP_128=0 "
            f"(current={fast_topp!r}) to avoid host D2H synchronization stalls."
        )
        logger.warning("%s", msg)
        warnings.append(msg)

    if require_sync_status:
        msg = (
            "WeLM LightningKernel require_sync_status=True forces per-step status_out D2H reads, "
            "which reduces --async-scheduling overlap; keep require_sync_status=False in production."
        )
        logger.warning("%s", msg)
        warnings.append(msg)

    return warnings


@dataclass(frozen=True)
class WelmTopologyConfig:
    """Validated deployment topology for WeLM-80B-A3B (48L) and WeLM-130B-A4.9B (78L)."""

    tp_world_size: int = 2
    tp_rank: int = 0
    ep_world_size: int = 2
    ep_rank: int = 0
    dp_size: int = 1
    moe_mode: int = 1
    num_decoder_layers: int = 48
    include_mtp: bool = True
    kv_mirror_mode: int = 2
    max_rows: int = WELM_MAX_T1_ROWS
    tokens_per_req: int = 1
    reduce_attn_tp: int = 1
    hidden_size: int = WELM_HIDDEN_SIZE
    head_dim: int = WELM_HEAD_DIM
    rotary_dim: int = WELM_ROTARY_DIM
    num_q_heads: int = WELM_NUM_Q_HEADS
    num_kv_heads: int = WELM_NUM_KV_HEADS
    num_routed_experts: int = WELM_NUM_ROUTED_EXPERTS
    top_k: int = WELM_TOP_K
    shared_inter_size: int = WELM_SHARED_INTER_SIZE
    moe_inter_size: int = WELM_MOE_INTER_SIZE
    norm_topk_prob: int = 0
    rms_norm_eps: float = 1e-6
    k_norm_eps: float = 1e-6
    softmax_scale: float = 0.0625
    routed_scaling_factor: float = 1.0
    swiglu_limit: float = 0.0
    tp_group: str = ""
    ep_group: str = ""
    tp_algorithm: str = "AlltoAll=level0:fullmesh;level1:pairwise"
    ep_algorithm: str = "AlltoAll=level0:fullmesh;level1:pairwise"


def validate_welm_topology(cfg: WelmTopologyConfig) -> WelmLocalDims:
    """Validate WeLM TP/EP/DP/KV-Mirror/MTP topology and return per-rank dimensions."""
    validate_welm_tp_world_size(cfg.tp_world_size)
    if cfg.dp_size < 1:
        raise ValueError(f"dp_size must be >= 1, got {cfg.dp_size}")
    if cfg.moe_mode not in (0, 1):
        raise ValueError(f"moe_mode must be 0 (EP) or 1 (Routed-TP), got {cfg.moe_mode}")
    if cfg.kv_mirror_mode not in (0, 1, 2):
        raise ValueError(f"kv_mirror_mode must be 0, 1, or 2, got {cfg.kv_mirror_mode}")
    if cfg.tokens_per_req not in (1, 2, 3, 4):
        raise ValueError(f"tokens_per_req must be in {{1, 2, 3, 4}}, got {cfg.tokens_per_req}")
    if not 1 <= cfg.max_rows <= WELM_MAX_TBATCH_ROWS:
        raise ValueError(f"max_rows must be in [1, {WELM_MAX_TBATCH_ROWS}], got {cfg.max_rows}")
    if cfg.ep_world_size < 1 or not 0 <= cfg.ep_rank < cfg.ep_world_size:
        raise ValueError(f"invalid ep_rank={cfg.ep_rank} for ep_world_size={cfg.ep_world_size}")

    # Validate U-shaped KV-Mirror layer count compatibility (e.g. 48L / 78L).
    WelmKvMirrorTopology(
        num_decoder_layers=cfg.num_decoder_layers,
        kv_mirror_mode=cfg.kv_mirror_mode,
        include_mtp=cfg.include_mtp,
    )
    return welm_local_dims(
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
class WelmSessionConfig:
    """Extension invocation configuration for LightningWelmGqaMoe."""

    opapi_path: str = ""
    use_repeatable_executor: bool = True


class WelmKernelSession:
    """Thin Python wrapper around the welm_ext pybind11 extension."""

    def __init__(self, ext: Any, config: WelmSessionConfig | None = None) -> None:
        self.ext = ext
        self.config = config or WelmSessionConfig()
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
        attrs: WelmLayerAttrs,
    ) -> list[torch.Tensor]:
        """Invoke one-shot lightning_welm_gqa_moe_out with exact ABI ordering."""
        tp_group, ep_group, tp_alg, ep_alg = attrs.to_mc2_strings()
        return self.ext.lightning_welm_gqa_moe_out(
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
        attrs: WelmLayerAttrs,
        *,
        shared_workspace: torch.Tensor | None = None,
    ) -> Any:
        """Build a repeatable PreparedLightningWelmGqaMoe executor for NPUGraph replay."""
        tp_group, ep_group, tp_alg, ep_alg = attrs.to_mc2_strings()
        return self.ext.prepare_lightning_welm_gqa_moe(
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
class WelmBootstrapBundle:
    """Initialized WeLM LightningKernel runtime objects returned by bootstrap."""

    topology: WelmKvMirrorTopology
    local_dims: WelmLocalDims
    opapi_probe: WelmOpapiProbeResult
    async_warnings: tuple[str, ...]
    session: WelmKernelSession
    coordinator: WelmStepDecodeCoordinator
    graph_controller: WelmMegaKernelGraphController


def bootstrap_welm_lightning_kernel(
    layers: Sequence[Any],
    *,
    topology_cfg: WelmTopologyConfig,
    ext: Any,
    device: torch.device | str = "cpu",
    max_blocks_per_req: int = 64,
    enable_mtp_tbatch: bool = True,
    async_scheduling: bool = False,
    require_sync_status: bool = False,
    opapi_path: str | None = None,
    env: Mapping[str, str] | None = None,
    dlopen_fn: Callable[[str], Any] | None = None,
    skip_opapi_probe: bool = False,
    allow_nz_to_nd_dense: bool = False,
) -> WelmBootstrapBundle:
    """Run cold admission, G97/G98 checks, zero-copy weight binding, and controller setup."""
    local_dims = validate_welm_topology(topology_cfg)
    kv_topology = WelmKvMirrorTopology(
        num_decoder_layers=topology_cfg.num_decoder_layers,
        kv_mirror_mode=topology_cfg.kv_mirror_mode,
        include_mtp=topology_cfg.include_mtp,
    )
    if skip_opapi_probe:
        probe = WelmOpapiProbeResult(
            found=True,
            library_path=opapi_path,
            symbol_pair=WELM_PRIMARY_SYMBOL_PAIR,
            searched_paths=(),
            reason="skipped",
        )
    else:
        probe = probe_welm_opapi_library(explicit_path=opapi_path, env=env, dlopen_fn=dlopen_fn)
        if not probe.found:
            raise RuntimeError(f"WeLM G98 opapi probe failed: {probe.reason} (searched={probe.searched_paths})")

    async_warnings = tuple(
        check_async_scheduling_guard(
            async_scheduling=async_scheduling,
            require_sync_status=require_sync_status,
            env=env,
        )
    )
    session = WelmKernelSession(ext, WelmSessionConfig(opapi_path=probe.library_path or ""))

    adapters: list[WelmDecodeLayerAdapter] = []
    for pos, layer in enumerate(layers):
        layer_idx = int(getattr(layer, "layer_idx", pos))
        layer_kv_mirror = kv_topology.layer_kv_mirror_mode(layer_idx)
        weights = extract_welm_layer_weights(
            layer,
            tp_world_size=topology_cfg.tp_world_size,
            tp_rank=topology_cfg.tp_rank,
            ep_world_size=topology_cfg.ep_world_size,
            moe_mode=topology_cfg.moe_mode,
            kv_mirror=layer_kv_mirror,
            hidden_size=topology_cfg.hidden_size,
            head_dim=topology_cfg.head_dim,
            num_q_heads=topology_cfg.num_q_heads,
            num_kv_heads=topology_cfg.num_kv_heads,
            num_routed_experts=topology_cfg.num_routed_experts,
            shared_inter_size=topology_cfg.shared_inter_size,
            moe_inter_size=topology_cfg.moe_inter_size,
            allow_nz_to_nd_dense=allow_nz_to_nd_dense,
        )
        attrs = WelmLayerAttrs(
            kv_mirror=layer_kv_mirror,
            num_local_q_heads=local_dims.num_local_q_heads,
            num_local_kv_heads=local_dims.num_local_kv_heads,
            head_dim=topology_cfg.head_dim,
            rotary_dim=topology_cfg.rotary_dim,
            num_routed_experts=topology_cfg.num_routed_experts,
            top_k=topology_cfg.top_k,
            norm_topk_prob=topology_cfg.norm_topk_prob,
            moe_mode=topology_cfg.moe_mode,
            tokens_per_req=topology_cfg.tokens_per_req,
            reduce_attn_tp=topology_cfg.reduce_attn_tp if topology_cfg.tp_world_size > 1 else 0,
            tp_world_size=topology_cfg.tp_world_size,
            tp_rank=topology_cfg.tp_rank,
            ep_world_size=topology_cfg.ep_world_size,
            ep_rank=topology_cfg.ep_rank,
            rms_norm_eps=topology_cfg.rms_norm_eps,
            k_norm_eps=topology_cfg.k_norm_eps,
            softmax_scale=topology_cfg.softmax_scale,
            routed_scaling_factor=topology_cfg.routed_scaling_factor,
            swiglu_limit=topology_cfg.swiglu_limit,
            tp_group=topology_cfg.tp_group,
            ep_group=topology_cfg.ep_group,
            tp_algorithm=topology_cfg.tp_algorithm,
            ep_algorithm=topology_cfg.ep_algorithm,
        )
        adapters.append(
            WelmDecodeLayerAdapter(
                layer_idx=layer_idx,
                weights=weights,
                attrs=attrs,
                session=session,
                export_mirror_hidden=kv_topology.exports_mirror_hidden(layer_idx),
                shared_kv_source_layer=(
                    kv_topology.source_layer_for(layer_idx) if topology_cfg.kv_mirror_mode == 1 else None
                ),
            )
        )

    coordinator = WelmStepDecodeCoordinator(
        adapters=adapters,
        topology=kv_topology,
        enable_mtp_tbatch=enable_mtp_tbatch,
        require_sync_status=require_sync_status,
    )
    graph_controller = WelmMegaKernelGraphController(
        coordinator=coordinator,
        max_rows=topology_cfg.max_rows,
        max_blocks_per_req=max_blocks_per_req,
        hidden_size=topology_cfg.hidden_size,
        device=device,
        require_sync_status=require_sync_status,
    )
    return WelmBootstrapBundle(
        topology=kv_topology,
        local_dims=local_dims,
        opapi_probe=probe,
        async_warnings=async_warnings,
        session=session,
        coordinator=coordinator,
        graph_controller=graph_controller,
    )
