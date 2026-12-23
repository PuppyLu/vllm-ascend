# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Shared test loader and stub helpers for GLM5Next MegaKernel CPU unit tests."""

from __future__ import annotations

import contextlib
import importlib
import importlib.util
import sys
import types
from pathlib import Path
from typing import Any
from unittest.mock import patch

import torch

ROOT_DIR = Path(__file__).resolve().parents[3]
GLM5NEXT_DIR = ROOT_DIR / "vllm_ascend/models/glm5next"

ALL_MEGA_KERNEL_MODULES = (
    "mega_kernel_abi",
    "mega_kernel_collectives",
    "mega_kernel_scheduler",
    "mega_kernel_weights",
    "mega_kernel_manifest",
    "mega_kernel_torch_session",
    "mega_kernel_mla_session",
    "mega_kernel_adapter",
    "mega_kernel_graph",
    "mega_kernel_layer_bench",
    "mega_kernel_step_events",
    "mega_kernel_step_trace",
    "mega_kernel_bootstrap",
)


def make_pkg_stubs(mods: dict[str, types.ModuleType]) -> dict[str, types.ModuleType]:
    """Return minimal sys.modules stubs for vllm_ascend.models.glm5next and loaded MegaKernel modules."""
    stubs: dict[str, types.ModuleType] = {}
    for pkg, pkg_path in (
        ("vllm_ascend", [str(ROOT_DIR / "vllm_ascend")]),
        ("vllm_ascend.models", [str(ROOT_DIR / "vllm_ascend/models")]),
        ("vllm_ascend.models.glm5next", [str(GLM5NEXT_DIR)]),
    ):
        pkg_mod = types.ModuleType(pkg)
        pkg_mod.__path__ = pkg_path  # type: ignore[attr-defined]
        stubs[pkg] = pkg_mod
    for short_name, mod_obj in mods.items():
        stubs[f"vllm_ascend.models.glm5next.{short_name}"] = mod_obj
    return stubs


def load_megakernel_modules(
    mod_names: tuple[str, ...] = ALL_MEGA_KERNEL_MODULES,
    *,
    reuse_cached: bool = True,
) -> dict[str, types.ModuleType]:
    """Load MegaKernel modules directly without triggering full vllm_ascend/vllm package imports."""
    names = list(mod_names)
    if "mega_kernel_torch_session" in names and "mega_kernel_mla_session" not in names:
        names.insert(names.index("mega_kernel_torch_session") + 1, "mega_kernel_mla_session")
    vllm_mod = sys.modules.get("vllm")
    has_real_vllm = (
        getattr(vllm_mod, "__file__", None) is not None
        if vllm_mod is not None
        else importlib.util.find_spec("vllm") is not None
    )
    if has_real_vllm:
        return {name: importlib.import_module(f"vllm_ascend.models.glm5next.{name}") for name in names}

    pkg_defs = (
        ("vllm_ascend", [str(ROOT_DIR / "vllm_ascend")]),
        ("vllm_ascend.models", [str(ROOT_DIR / "vllm_ascend/models")]),
        ("vllm_ascend.models.glm5next", [str(GLM5NEXT_DIR)]),
    )
    pkg_mods: dict[str, types.ModuleType] = {}
    for pkg, pkg_path in pkg_defs:
        existing = sys.modules.get(pkg) if reuse_cached else None
        if existing is not None:
            pkg_mod = existing
        else:
            pkg_mod = types.ModuleType(pkg)
            pkg_mod.__path__ = pkg_path  # type: ignore[attr-defined]
            sys.modules[pkg] = pkg_mod
        pkg_mods[pkg] = pkg_mod
    pkg_mods["vllm_ascend"].models = pkg_mods["vllm_ascend.models"]
    pkg_mods["vllm_ascend.models"].glm5next = pkg_mods["vllm_ascend.models.glm5next"]

    vllm_pkg = types.ModuleType("vllm")
    vllm_pkg.__path__ = []  # type: ignore[attr-defined]
    vllm_fc = types.ModuleType("vllm.forward_context")
    vllm_fc.get_forward_context = lambda: types.SimpleNamespace(attn_metadata={})  # type: ignore[attr-defined]
    vllm_stubs = {
        "vllm": sys.modules.get("vllm", vllm_pkg),
        "vllm.forward_context": sys.modules.get("vllm.forward_context", vllm_fc),
    }

    # Execute in dependency order; torch_session exposes MLA re-exports lazily via __getattr__.
    # Keep vllm_ascend.* and loaded submodules persistently registered in sys.modules so lazy
    # runtime imports inside tests resolve to these stubs instead of importing real vllm_ascend.
    glm5next_pkg = pkg_mods["vllm_ascend.models.glm5next"]
    loaded: dict[str, types.ModuleType] = {}
    for name in names:
        fq = f"vllm_ascend.models.glm5next.{name}"
        if reuse_cached and fq in sys.modules:
            loaded[name] = sys.modules[fq]
            setattr(glm5next_pkg, name, sys.modules[fq])
            continue
        spec = importlib.util.spec_from_file_location(fq, GLM5NEXT_DIR / f"{name}.py")
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        sys.modules[fq] = mod
        setattr(glm5next_pkg, name, mod)
        try:
            with patch.dict(sys.modules, vllm_stubs):
                spec.loader.exec_module(mod)
        except Exception:
            sys.modules.pop(fq, None)
            if hasattr(glm5next_pkg, name):
                delattr(glm5next_pkg, name)
            raise
        loaded[name] = mod
    return loaded


@contextlib.contextmanager
def cpu_pin_memory_guard():
    """Prevent macOS CPU-only PyTorch segfaults when tests mock device.type == 'npu' with pin_memory=True."""
    orig_zeros = torch.zeros

    def _safe_zeros(*args, **kwargs):
        if kwargs.get("pin_memory") and sys.platform == "darwin":
            raise RuntimeError("pin_memory unavailable in macOS CPU test environment")
        return orig_zeros(*args, **kwargs)

    with patch.object(torch, "zeros", side_effect=_safe_zeros):
        yield


def make_fake_kda_layer(
    *,
    layer_idx: int = 0,
    ep_rank: int = 0,
    ep_world: int = 2,
    tp_rank: int = 0,
    tp_size: int = 1,
    corrupt_head: bool = False,
    corrupt_fa_ga: bool = False,
    reuse_experts: object | None = None,
    shared_tp_size_override: int | None = None,
    fill_seed_scales: bool = False,
) -> types.SimpleNamespace:
    """Build a synthetic GLM5-Next KDA decoder layer shared across MegaKernel unit tests."""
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

    class _Router:
        pass

    _Router.__name__ = "AscendGroupedTopKRouter"
    bias = torch.zeros(288, dtype=torch.float32)
    router = _Router()
    router.use_grouped_topk = True
    router.top_k = 8
    router.scoring_func = "sigmoid"
    router.renormalize = True
    router.routed_scaling_factor = 2.5
    router.num_expert_group = 1
    router.topk_group = 1
    router.e_score_correction_bias = bias

    def _lin(out_d: int, in_d: int, val: float = 0.0, **extra: Any) -> types.SimpleNamespace:
        return types.SimpleNamespace(
            weight=torch.full((out_d, in_d), float(val), dtype=torch.bfloat16),
            bias=None,
            quant_method=None,
            **extra,
        )

    if reuse_experts is not None:
        experts_obj: Any = reuse_experts
    else:
        expert_map = torch.tensor([i - lo if lo <= i < hi else -1 for i in range(288)], dtype=torch.int32)
        w13_val = float(ep_rank + 1) * 0.01 if fill_seed_scales else 0.0
        w2_val = float(ep_rank + 1) * 0.02 if fill_seed_scales else 0.0
        routed_experts = types.SimpleNamespace(
            ascend_expert_map=expert_map,
            quant_method=_UnquantMethod(),
            w13_weight=torch.full((e_local, 4096, 4096), w13_val, dtype=torch.bfloat16),
            w2_weight=torch.full((e_local, 2048, 4096), w2_val, dtype=torch.bfloat16),
            _select_experts=lambda *a, **k: None,
            router=router,
            moe_config=types.SimpleNamespace(swiglu_limit=10.0),
        )
        experts_obj = types.SimpleNamespace(
            routed_experts=routed_experts,
            is_internal_router=True,
            _compute_router_logits=lambda *a, **k: None,
        )

    shared_tp_rank = 0 if eff_shared_tp == 1 else tp_rank
    gu_val = (shared_tp_rank + 1) * 0.1 if fill_seed_scales else 0.1
    dn_val = (shared_tp_rank + 1) * 0.2 if fill_seed_scales else 0.2
    shared_experts = types.SimpleNamespace(
        gate_up_proj=_lin(
            local_shared * 2,
            4096,
            gu_val,
            tp_rank=shared_tp_rank,
            tp_size=eff_shared_tp,
            output_sizes=[2048, 2048],
            output_size=4096,
        ),
        down_proj=_lin(
            4096,
            local_shared,
            dn_val,
            tp_rank=shared_tp_rank,
            tp_size=eff_shared_tp,
            input_size=2048,
            input_size_per_partition=local_shared,
        ),
        intermediate_size=2048,
        swiglu_limit=10.0,
    )
    gate = _lin(288, 4096, 0.05)
    gate.e_score_correction_bias = bias

    head_seed = ((tp_rank + 1) * 0.3 + (1.0 if corrupt_head else 0.0)) if fill_seed_scales else 0.3
    proj_w = torch.full((385 * local_heads + 256, 4096), float(head_seed), dtype=torch.bfloat16)
    if fill_seed_scales:
        proj_w[-256:].fill_(0.75 if not corrupt_fa_ga else 1.25)
    zero_seed = head_seed if fill_seed_scales else 0.0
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
        in_proj_qkvbfg_a=types.SimpleNamespace(weight=proj_w, bias=None, quant_method=None),
        g_b_proj=_lin(local_heads * 128, 128, head_seed),
        o_proj=_lin(4096, local_heads * 128, head_seed),
        f_b_proj=_lin(local_heads * 128, 128, head_seed),
        _merged_conv_weight=torch.full((4, local_heads * 384), zero_seed, dtype=torch.bfloat16),
        A_log=torch.full((local_heads,), zero_seed, dtype=torch.float32),
        dt_bias=torch.full((local_heads, 128), zero_seed, dtype=torch.float32),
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
            experts=experts_obj,
            gate=gate,
            routed_scaling_factor=2.5,
        ),
        forward=lambda *a, **k: None,
    )
