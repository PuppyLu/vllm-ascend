# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""CPU unit tests for Routed MoE EP -> TP (Phase 1: KDA 31 layers)."""

from __future__ import annotations

import ast
import importlib
import importlib.util
import json
import sys
import types
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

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
        "mega_kernel_bootstrap",
    )
    if importlib.util.find_spec("vllm") is not None:
        return {name: importlib.import_module(f"vllm_ascend.models.glm5next.{name}") for name in mod_names}
    root_dir = Path(__file__).resolve().parents[3]
    glm5next_dir = root_dir / "vllm_ascend/models/glm5next"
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
    vllm_fc.get_forward_context = lambda: SimpleNamespace(attn_metadata={})  # type: ignore[attr-defined]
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


_MODS = _load_modules()
_ABI = _MODS["mega_kernel_abi"]
_COLLECTIVES = _MODS["mega_kernel_collectives"]
_WEIGHTS = _MODS["mega_kernel_weights"]
_MANIFEST = _MODS["mega_kernel_manifest"]
_SESSION = _MODS["mega_kernel_torch_session"]
_ADAPTER = _MODS["mega_kernel_adapter"]
_BOOTSTRAP = _MODS["mega_kernel_bootstrap"]


def _pkg_stubs() -> dict[str, types.ModuleType]:
    root_dir = Path(__file__).resolve().parents[3]
    glm5next_dir = root_dir / "vllm_ascend/models/glm5next"
    stubs: dict[str, types.ModuleType] = {}
    for pkg, pkg_path in (
        ("vllm_ascend", [str(root_dir / "vllm_ascend")]),
        ("vllm_ascend.models", [str(root_dir / "vllm_ascend/models")]),
        ("vllm_ascend.models.glm5next", [str(glm5next_dir)]),
    ):
        pkg_mod = types.ModuleType(pkg)
        pkg_mod.__path__ = pkg_path  # type: ignore[attr-defined]
        stubs[pkg] = pkg_mod
    for short_name, mod_obj in _MODS.items():
        stubs[f"vllm_ascend.models.glm5next.{short_name}"] = mod_obj
    return stubs


def _make_w8a8_linear(out_size: int, in_size: int, *, tp_size: int | None = None, tp_rank: int | None = None):
    scheme_type = type(
        "AscendW8A8DynamicLinearMethod",
        (),
        {
            "__module__": "vllm_ascend.quantization.methods.w8a8.w8a8_dynamic",
            "act_quant_type": torch.int8,
        },
    )
    linear = SimpleNamespace(
        weight=torch.ones((in_size, out_size), dtype=torch.int8),
        bias=None,
        quant_method=SimpleNamespace(quant_method=scheme_type()),
        weight_scale=torch.full((out_size,), 0.25, dtype=torch.bfloat16),
    )
    if tp_size is not None:
        linear.tp_size = tp_size
        linear.tp_rank = tp_rank
    return linear


def _make_routed_experts(tp_rank, tp_size, routed_moe_tp, ep_rank, ep_world, expert_dtype):
    """Build the local expert bank and its FusedMoE parallel metadata."""
    w_tp = 2048 // tp_size if routed_moe_tp else 2048
    local_count = 288 // ep_world
    moe_scheme_type = type(
        "AscendW8A8DynamicFusedMoEMethod",
        (),
        {
            "__module__": "vllm_ascend.quantization.methods.w8a8.w8a8_dynamic",
            "act_quant_type": torch.int8,
        },
    )
    unquant_type = type(
        "AscendUnquantizedFusedMoEMethod",
        (),
        {"__module__": "vllm_ascend.ops.fused_moe.routed_experts"},
    )

    w13 = _ABI.aligned_empty((local_count, 4096, 2 * w_tp), expert_dtype, "cpu")
    w2 = _ABI.aligned_empty((local_count, w_tp, 4096), expert_dtype, "cpu")
    w13.fill_(1)
    w2.fill_(2)

    routed_experts = SimpleNamespace(
        w13_weight=w13,
        w2_weight=w2,
        w13_weight_scale=torch.full((local_count, 2 * w_tp), 0.5, dtype=torch.float32),
        w2_weight_scale=torch.full((local_count, 4096), 0.25, dtype=torch.float32),
        quant_method=(
            SimpleNamespace(quant_method=moe_scheme_type()) if expert_dtype == torch.int8 else unquant_type()
        ),
        ascend_expert_map=(
            None
            if ep_world == 1
            else torch.tensor(
                [
                    e - ep_rank * local_count if ep_rank * local_count <= e < (ep_rank + 1) * local_count else -1
                    for e in range(288)
                ],
                dtype=torch.int32,
            )
        ),
        moe_config=SimpleNamespace(
            ep_size=ep_world,
            ep_rank=ep_rank,
            tp_rank=tp_rank if routed_moe_tp else 0,
            tp_size=tp_size if routed_moe_tp else 1,
            intermediate_size_per_partition=w_tp,
            swiglu_limit=10.0,
        ),
        log2phy=None,
        mix_placement=False,
        _select_experts=lambda *a, **k: None,
    )
    bias = torch.zeros(288, dtype=torch.float32)
    router_cls = type("AscendFusedTopKRouter", (), {})
    router = router_cls()
    router.top_k = 8
    router.scoring_func = "sigmoid"
    router.renormalize = True
    router.routed_scaling_factor = 2.5
    router.num_expert_group = 1
    router.topk_group = 1
    router.e_score_correction_bias = bias
    routed_experts.router = router
    return routed_experts


def _make_shared_experts(eff_shared_w, tp_size, tp_rank, expert_dtype):
    """Build the shared projections with their TP partition metadata."""
    gate_up = _make_w8a8_linear(2 * eff_shared_w, 4096, tp_size=tp_size, tp_rank=tp_rank)
    gate_up.output_sizes = [eff_shared_w * tp_size, eff_shared_w * tp_size]
    down = _make_w8a8_linear(4096, eff_shared_w, tp_size=tp_size, tp_rank=tp_rank)
    down.input_size_per_partition = eff_shared_w
    down.input_size = eff_shared_w * tp_size
    if expert_dtype == torch.bfloat16:
        gate_up = SimpleNamespace(
            weight=torch.ones((2 * eff_shared_w, 4096), dtype=torch.bfloat16),
            bias=None,
            tp_size=tp_size,
            tp_rank=tp_rank,
            output_sizes=[eff_shared_w * tp_size, eff_shared_w * tp_size],
        )
        down = SimpleNamespace(
            weight=torch.ones((4096, eff_shared_w), dtype=torch.bfloat16),
            bias=None,
            tp_size=tp_size,
            tp_rank=tp_rank,
            input_size_per_partition=eff_shared_w,
            input_size=eff_shared_w * tp_size,
        )

    return SimpleNamespace(
        gate_up_proj=gate_up,
        down_proj=down,
        intermediate_size=eff_shared_w * tp_size,
        swiglu_limit=10.0,
    )


def _make_fake_kda_layer(
    *,
    layer_idx: int = 0,
    tp_rank: int = 0,
    tp_size: int = 8,
    routed_moe_tp: bool = True,
    ep_rank: int = 0,
    ep_world: int = 1,
    shared_width: int | None = None,
    expert_dtype: torch.dtype = torch.int8,
):
    """Build a KDA layer with independent routed and shared expert layouts."""
    heads = 64 // tp_size
    local_count = 288 // ep_world
    routed_experts = _make_routed_experts(tp_rank, tp_size, routed_moe_tp, ep_rank, ep_world, expert_dtype)
    shared_experts = _make_shared_experts(
        2048 // tp_size if shared_width is None else shared_width, tp_size, tp_rank, expert_dtype
    )
    gate = SimpleNamespace(
        weight=torch.zeros((288, 4096), dtype=torch.bfloat16),
        bias=None,
        e_score_correction_bias=routed_experts.router.e_score_correction_bias,
    )
    moe = SimpleNamespace(
        n_routed_experts=288,
        ep_size=ep_world,
        ep_rank=ep_rank,
        physical_expert_start=0 if routed_moe_tp else ep_rank * local_count,
        physical_expert_end=288 if routed_moe_tp else (ep_rank + 1) * local_count,
        enable_eplb=False,
        n_redundant_experts=0,
        routed_scaling_factor=2.5,
        gate=gate,
        shared_experts=shared_experts,
        experts=SimpleNamespace(
            routed_experts=routed_experts,
            is_internal_router=True,
            _compute_router_logits=lambda *a, **k: None,
        ),
    )
    attn = SimpleNamespace(
        head_dim=128,
        conv_size=4,
        local_num_heads=heads,
        num_heads=64,
        tp_rank=tp_rank,
        kda_lower_bound=1e-5,
        in_proj_qkvbfg_a=_make_w8a8_linear(385 * heads + 256, 4096),
        g_b_proj=_make_w8a8_linear(heads * 128, 128),
        o_proj=_make_w8a8_linear(4096, heads * 128),
        f_b_proj=_make_w8a8_linear(heads * 128, 128),
        _merged_conv_weight=torch.zeros((4, heads * 384), dtype=torch.bfloat16),
        A_log=torch.zeros((heads,), dtype=torch.float32),
        dt_bias=torch.zeros((heads, 128), dtype=torch.float32),
        o_norm=SimpleNamespace(weight=torch.ones((128,), dtype=torch.bfloat16), eps=1e-6),
        pcp_size=1,
        use_pcp_head_sharding=False,
        projection_tp=None,
    )
    layer = SimpleNamespace(
        layer_idx=layer_idx,
        layer_kind="kda",
        _mlp_is_moe=True,
        mhc=True,
        is_mtp_layer=False,
        hidden_size=4096,
        mhc_num_residual_streams=4,
        is_sequence_parallel=False,
        n=4,
        mhc_sinkhorn_iterations=20,
        hc_eps=1e-6,
        rms_norm_eps=1e-6,
        mhc_post_mult_value=2.0,
        hc_attn_fn=torch.zeros((24, 16384), dtype=torch.float32),
        hc_attn_scale=torch.ones((3,), dtype=torch.float32),
        hc_attn_base=torch.zeros((24,), dtype=torch.float32),
        hc_ffn_fn=torch.zeros((24, 16384), dtype=torch.float32),
        hc_ffn_scale=torch.ones((3,), dtype=torch.float32),
        hc_ffn_base=torch.zeros((24,), dtype=torch.float32),
        input_layernorm=SimpleNamespace(weight=torch.ones((4096,), dtype=torch.bfloat16), variance_epsilon=1e-6),
        post_attention_layernorm=SimpleNamespace(
            weight=torch.ones((4096,), dtype=torch.bfloat16), variance_epsilon=1e-6
        ),
        self_attn=attn,
        mlp=moe,
    )
    return layer


# ---------------------------------------------------------------------------
# V1: Glm5NextMoE EP-OFF Prefill/Decode Coexistence
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("ep_size,ep_rank", [(1, 0), (8, 3)])
def test_v1_glm5next_moe_ep_off_sets_ep1_and_skips_interleave(ep_size, ep_rank):
    """Verify V1 fix in model.py by inspecting Glm5NextMoE.__init__ directly via AST/exec on isolated stubs."""
    model_path = Path(__file__).resolve().parents[3] / "vllm_ascend/models/glm5next/model.py"
    source = model_path.read_text(encoding="utf-8")
    # Extract Glm5NextMoE.__init__ behavior in an isolated namespace without needing full vLLM/torch_npu.

    tree = ast.parse(source)
    moe_cls_node = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Glm5NextMoE")
    mod_ast = ast.Module(body=[moe_cls_node], type_ignores=[])
    ast.fix_missing_locations(mod_ast)

    interleave_calls = []

    class _FakeEpGroup:
        rank_in_group = ep_rank
        device_group = SimpleNamespace(size=lambda: ep_size)

    class _FakeMLP(torch.nn.Module):
        def __init__(self, **kwargs):
            super().__init__()
            self.kwargs = kwargs

    class _FakeGate(torch.nn.Module):
        def __init__(self, *args, **kwargs):
            super().__init__()
            self.out_dtype = kwargs.get("out_dtype", torch.float32)

    ns = {
        "nn": torch.nn,
        "torch": torch,
        "Glm5NextTextConfig": object,
        "ParallelConfig": object,
        "QuantizationConfig": object,
        "Glm5NextMLP": _FakeMLP,
        "GateLinear": _FakeGate,
        "FusedMoEFactory": lambda **kwargs: SimpleNamespace(kwargs=kwargs),
        "get_tensor_model_parallel_world_size": lambda: 8,
        "get_tensor_model_parallel_rank": lambda: 3,
        "get_ep_group": lambda: _FakeEpGroup(),
        "_get_moe_router_dtype": lambda cfg: torch.float32,
        "get_ascend_config": lambda: SimpleNamespace(decode_expert_interleave=True),
        "configure_expert_interleave": lambda moe: interleave_calls.append(moe),
        "sequence_parallel_chunk": lambda x: x,
        "tensor_model_parallel_all_gather": lambda x, d: x,
    }
    exec(compile(mod_ast, str(model_path), "exec"), ns)
    Glm5NextMoE = ns["Glm5NextMoE"]

    cfg = SimpleNamespace(
        hidden_size=4096,
        n_routed_experts=288,
        n_shared_experts=1,
        moe_intermediate_size=2048,
        hidden_act="silu",
        routed_scaling_factor=2.5,
        topk_method="noaux_tc",
        swiglu_limit=10.0,
        num_experts_per_tok=8,
        norm_topk_prob=True,
        n_group=1,
        topk_group=1,
        scoring_func="sigmoid",
    )

    # Case 1: EP OFF (enable_expert_parallel=False)
    pc_off = SimpleNamespace(
        enable_expert_parallel=False,
        use_sequence_parallel_moe=False,
        eplb_config=SimpleNamespace(num_redundant_experts=0),
        enable_eplb=False,
        enable_ep_weight_filter=True,
        expert_placement_strategy="linear",
    )
    moe_tp = Glm5NextMoE(cfg, pc_off)
    assert moe_tp.ep_size == 1
    assert moe_tp.ep_rank == 0
    assert moe_tp.n_local_physical_experts == 288
    assert (moe_tp.physical_expert_start, moe_tp.physical_expert_end) == (0, 288)
    assert pc_off.expert_placement_strategy == "linear"
    assert interleave_calls == []
    assert moe_tp.shared_experts.kwargs["reduce_results"] is False

    # Case 2: EP ON (enable_expert_parallel=True) — existing EP behavior 100% preserved
    pc_on = SimpleNamespace(
        enable_expert_parallel=True,
        use_sequence_parallel_moe=False,
        eplb_config=SimpleNamespace(num_redundant_experts=0),
        enable_eplb=False,
        enable_ep_weight_filter=True,
        expert_placement_strategy="linear",
    )
    moe_ep = Glm5NextMoE(cfg, pc_on)
    assert (moe_ep.ep_size, moe_ep.ep_rank) == (ep_size, ep_rank)
    count = 288 // ep_size
    assert moe_ep.n_local_physical_experts == count
    assert (moe_ep.physical_expert_start, moe_ep.physical_expert_end) == (ep_rank * count, (ep_rank + 1) * count)
    assert pc_on.expert_placement_strategy == "round_robin"
    assert interleave_calls == ([moe_ep] if ep_size > 1 else [])


# ---------------------------------------------------------------------------
# V3 & V5: ABI, Admission Control, Topology Validation
# ---------------------------------------------------------------------------


def test_v3_admission_control_routed_tp_tag_and_rejections():
    assert _COLLECTIVES.ROUTED_TP_TAG == (1 << 28)
    for tp in (2, 4, 8, 16):
        val = _COLLECTIVES.admission_control(1, tp, True, replicated_shared=False, routed_moe_tp=True)
        assert val == (_COLLECTIVES.FRAMEWORK_ADMISSION_TAG | _COLLECTIVES.ROUTED_TP_TAG | (tp << 8) | 1)
        assert (val & _COLLECTIVES.REPLICATED_SHARED_TAG) == 0

    # EP mode remains untouched
    ep_val = _COLLECTIVES.admission_control(1, 8, True, replicated_shared=True)
    assert ep_val == (_COLLECTIVES.FRAMEWORK_ADMISSION_TAG | _COLLECTIVES.REPLICATED_SHARED_TAG | (8 << 8) | 1)
    assert (ep_val & _COLLECTIVES.ROUTED_TP_TAG) == 0

    with pytest.raises(ValueError, match="incompatible"):
        _COLLECTIVES.admission_control(1, 8, True, replicated_shared=True, routed_moe_tp=True)
    with pytest.raises(ValueError, match="framework"):
        _COLLECTIVES.admission_control(1, 8, False, routed_moe_tp=True)
    with pytest.raises(ValueError, match="rounds == 1"):
        _COLLECTIVES.admission_control(2, 8, True, routed_moe_tp=True)
    for bad_tp in (1, 3, 6, 32):
        with pytest.raises(ValueError, match="tp_size"):
            _COLLECTIVES.admission_control(1, bad_tp, True, routed_moe_tp=True)


@pytest.mark.parametrize("tp_size,w_tp", [(2, 1024), (4, 512), (8, 256), (16, 128)])
def test_v3_validate_expert_bank_routed_tp_nd_and_nz(tp_size: int, w_tp: int):
    assert _ABI.routed_tp_intermediate_width(tp_size) == w_tp
    make = lambda shape, dtype: torch.empty(shape, dtype=dtype, device="meta")
    bank = {
        "expert_weight": make((2 * w_tp, 4096), torch.int8),
        "expert_down_weight": make((4096, w_tp), torch.int8),
        "batch_expert_weight": make((288, 4096, 2 * w_tp), torch.int8),
        "batch_expert_down_weight": make((288, w_tp, 4096), torch.int8),
        "expert_channel_scale": make((2 * w_tp,), torch.float32),
        "expert_down_channel_scale": make((4096,), torch.bfloat16),
        "batch_expert_channel_scale": make((288, 2 * w_tp), torch.float32),
        "batch_expert_down_channel_scale": make((288, 4096), torch.bfloat16),
    }
    _ABI.validate_expert_bank(bank, 0, 1, "sharded", shared_width=w_tp, routed_moe_tp=True, tp_size=tp_size)
    with patch.object(_ABI, "_is_nz", return_value=True):
        _ABI.validate_expert_bank(bank, 0, 1, "sharded", shared_width=w_tp, routed_moe_tp=True, tp_size=tp_size)

    # Reject mixed ND/NZ
    with (
        patch.object(_ABI, "_is_nz", side_effect=[True, False]),
        pytest.raises(ValueError, match="paired"),
    ):
        _ABI.validate_expert_bank(bank, 0, 1, "sharded", shared_width=w_tp, routed_moe_tp=True, tp_size=tp_size)

    # Reject wrong w13 scale shape (e.g. EP 4096 instead of 2*W_tp)
    if 2 * w_tp != 4096:
        bad_scale = dict(bank, batch_expert_channel_scale=make((288, 4096), torch.float32))
        with pytest.raises(ValueError, match="batch_expert_channel_scale"):
            _ABI.validate_expert_bank(
                bad_scale, 0, 1, "sharded", shared_width=w_tp, routed_moe_tp=True, tp_size=tp_size
            )

    # Reject shared_width != W_tp (e.g. replicated 2048)
    with pytest.raises(ValueError, match="shared_width"):
        _ABI.validate_expert_bank(bank, 0, 1, "sharded", shared_width=2048, routed_moe_tp=True, tp_size=tp_size)

    # Reject BF16 experts in Phase 1
    bf16_bank = {
        "expert_weight": make((2 * w_tp, 4096), torch.bfloat16),
        "expert_down_weight": make((4096, w_tp), torch.bfloat16),
        "batch_expert_weight": make((288, 4096, 2 * w_tp), torch.bfloat16),
        "batch_expert_down_weight": make((288, w_tp, 4096), torch.bfloat16),
    }
    with pytest.raises(ValueError, match="W8A8 INT8"):
        _ABI.validate_expert_bank(bf16_bank, 0, 1, "sharded", shared_width=w_tp, routed_moe_tp=True, tp_size=tp_size)


def test_v3_check_abi_tensor_accepts_routed_tp_fractal_nz():
    class _FakeNpuTensor(torch.Tensor):
        @property
        def device(self):
            return SimpleNamespace(type="npu")

    dev = SimpleNamespace(type="npu")
    fake_npu = SimpleNamespace(get_npu_format=lambda t: 29)
    with patch.dict(sys.modules, {"torch_npu": fake_npu}):
        for tp in (2, 4, 8, 16):
            w_tp = 2048 // tp
            # Rebase the aligned CPU allocation so offsets are relative to an aligned storage base.
            storage = _ABI.aligned_empty((289, 4096, 2 * w_tp), torch.int8, "cpu")
            bank = torch.from_numpy(storage.numpy()).as_subclass(_FakeNpuTensor)
            w13 = bank[1:]
            w2 = bank.flatten()[: 288 * w_tp * 4096].view(288, w_tp, 4096)
            partial = bank.flatten()[512 : 512 + w13.numel()].view_as(w13)
            assert partial.data_ptr() % 512 == 0
            with pytest.raises(ValueError, match="storage_offset"):
                _ABI.check_abi_tensor(partial, dev, allow_expert_view=True, allow_routed_tp_expert=True)
            _ABI.check_abi_tensor(w13, dev, allow_expert_view=True, allow_routed_tp_expert=True)
            _ABI.check_abi_tensor(w2, dev, allow_expert_view=True, allow_routed_tp_expert=True)
            # Without allow_routed_tp_expert, narrow routed-TP NZ shapes are rejected!
            with pytest.raises(ValueError, match="unsupported tensor format"):
                _ABI.check_abi_tensor(w13, dev, allow_expert_view=True, allow_routed_tp_expert=False)
            with pytest.raises(ValueError, match="unsupported tensor format"):
                _ABI.check_abi_tensor(w2, dev, allow_expert_view=True, allow_routed_tp_expert=False)

        # Reject BF16 routed-TP NZ shape
        bf16_w2 = _ABI.aligned_empty((288, 256, 4096), torch.bfloat16, "cpu").as_subclass(_FakeNpuTensor)
        with pytest.raises(ValueError, match="unsupported tensor format"):
            _ABI.check_abi_tensor(bf16_w2, dev, allow_expert_view=True, allow_routed_tp_expert=True)


def test_v3_expert_bank_digest_matches_between_nd_and_fractal_nz():
    w13 = torch.randint(-10, 10, (288, 4096, 256), dtype=torch.int8)
    w2 = torch.randint(-10, 10, (288, 128, 4096), dtype=torch.int8)
    s13 = torch.full((288, 256), 0.5, dtype=torch.float32)
    s2 = torch.full((288, 4096), 0.25, dtype=torch.float32)
    bank = {
        "batch_expert_weight": w13,
        "batch_expert_channel_scale": s13,
        "batch_expert_down_weight": w2,
        "batch_expert_down_channel_scale": s2,
    }
    nd_digest = _ABI.expert_bank_digest(bank)
    fake_npu = SimpleNamespace(npu_format_cast=lambda t, fmt: t.clone())
    with (
        patch.object(_ABI, "is_fractal_nz", side_effect=lambda t: t.ndim == 3),
        patch.dict(sys.modules, {"torch_npu": fake_npu}),
    ):
        nz_digest = _ABI.expert_bank_digest(bank)
    assert nz_digest == nd_digest


def test_v5_validate_dp_tp_ep_topology_routed_moe_tp():
    validate = _COLLECTIVES.validate_dp_tp_ep_topology
    for world, tp_size in ((2, 2), (4, 4), (8, 8), (16, 16)):
        dp_size = world // tp_size
        part = [list(range(d * tp_size, (d + 1) * tp_size)) for d in range(dp_size)]
        for r in range(world):
            d, t = r // tp_size, r % tp_size
            got = validate(pp_world=1, tp_ranks=part[d], ep_ranks=[r], rank=r, world=world, routed_moe_tp=True)
            assert got == (dp_size, tp_size, d, t, part)

    # Reject full-world EP ranks when routed_moe_tp=True
    with pytest.raises(ValueError, match="routed_moe_tp"):
        validate(pp_world=1, tp_ranks=[0, 1], ep_ranks=[0, 1], rank=0, world=2, routed_moe_tp=True)
    # Reject invalid TP sizes (1, 3, 32)
    with pytest.raises(ValueError, match="routed_moe_tp"):
        validate(pp_world=1, tp_ranks=[0], ep_ranks=[0], rank=0, world=1, routed_moe_tp=True)
    with pytest.raises(ValueError, match="routed_moe_tp"):
        validate(pp_world=1, tp_ranks=[0, 1, 2], ep_ranks=[0], rank=0, world=3, routed_moe_tp=True)


# ---------------------------------------------------------------------------
# V2: Zero-Copy Weight Mapping (ND & FRACTAL_NZ)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("tp_size", [2, 4, 8, 16])
@pytest.mark.parametrize("use_nz", [False, True])
def test_v2_map_static_weights_routed_moe_tp_zero_copy(tp_size: int, use_nz: bool):
    w_tp = 2048 // tp_size
    layer = _make_fake_kda_layer(tp_rank=0, tp_size=tp_size, routed_moe_tp=True, ep_rank=0, ep_world=1)
    expert = layer.mlp.experts.routed_experts
    orig_w13_ptr = expert.w13_weight.data_ptr()
    orig_w2_ptr = expert.w2_weight.data_ptr()
    orig_w13_shape = tuple(expert.w13_weight.shape)
    orig_w2_shape = tuple(expert.w2_weight.shape)

    fmt_val = 29 if use_nz else 2
    cast_calls = []

    def _fake_cast(t, fmt):
        cast_calls.append(t.data_ptr())
        return t

    fake_npu = SimpleNamespace(get_npu_format=lambda t: fmt_val, npu_format_cast=_fake_cast)
    with (
        patch.object(_WEIGHTS, "_expert_format", return_value=fmt_val),
        patch.dict(sys.modules, {"torch_npu": fake_npu}),
    ):
        mapped = _WEIGHTS.map_static_weights(
            layer,
            ep_rank=0,
            ep_world=1,
            allow_nz=use_nz,
            expert_postprocessed=True,
            routed_moe_tp=True,
            tp_size=tp_size,
            tp_rank=0,
        )
    # Zero-copy pointer identity & Prefill tensor preservation
    assert mapped["batch_expert_weight"].data_ptr() == orig_w13_ptr
    assert mapped["batch_expert_down_weight"].data_ptr() == orig_w2_ptr
    assert tuple(mapped["batch_expert_weight"].shape) == (288, 4096, 2 * w_tp)
    assert tuple(mapped["batch_expert_down_weight"].shape) == (288, w_tp, 4096)
    assert tuple(mapped["batch_expert_channel_scale"].shape) == (288, 2 * w_tp)
    assert tuple(mapped["batch_expert_down_channel_scale"].shape) == (288, 4096)
    assert tuple(mapped["expert_weight"].shape) == (2 * w_tp, 4096)
    assert tuple(mapped["expert_down_weight"].shape) == (4096, w_tp)
    assert tuple(expert.w13_weight.shape) == orig_w13_shape
    assert tuple(expert.w2_weight.shape) == orig_w2_shape
    assert orig_w13_ptr not in cast_calls and orig_w2_ptr not in cast_calls

    # _reuse_or_align_weights never copies routed expert banks
    copy_spy = Mock(side_effect=_ABI.aligned_copy)
    checked = []

    def _check(val, dev, *, allow_expert_view=False, allow_routed_tp_expert=False):
        if allow_expert_view:
            assert allow_routed_tp_expert is True
            checked.append(val.data_ptr())
        _ABI.check_abi_tensor(
            val, dev, allow_expert_view=allow_expert_view, allow_routed_tp_expert=allow_routed_tp_expert
        )

    with patch.object(_WEIGHTS, "_expert_format", return_value=fmt_val):
        reused = _WEIGHTS._reuse_or_align_weights(
            mapped, torch.device("cpu"), _check, copy_spy, allow_routed_tp_expert=True
        )
    assert reused["batch_expert_weight"].data_ptr() == orig_w13_ptr
    assert reused["batch_expert_down_weight"].data_ptr() == orig_w2_ptr
    assert set(checked) == {orig_w13_ptr, orig_w2_ptr}


def test_v2_map_static_weights_routed_moe_tp_rejects_bad_contracts():
    # Reject BF16 experts
    bf16_layer = _make_fake_kda_layer(tp_size=8, routed_moe_tp=True, expert_dtype=torch.bfloat16)
    with pytest.raises(_WEIGHTS.WeightContractError, match="W8A8_DYNAMIC INT8"):
        _WEIGHTS.map_static_weights(
            bf16_layer, ep_rank=0, ep_world=1, expert_postprocessed=True, routed_moe_tp=True, tp_size=8, tp_rank=0
        )
    # Reject replicated shared expert (width=2048 instead of W_tp=256)
    rep_shared_layer = _make_fake_kda_layer(tp_size=8, routed_moe_tp=True, shared_width=2048)
    with pytest.raises(_WEIGHTS.WeightContractError, match="TP-sharded shared expert width"):
        _WEIGHTS.map_static_weights(
            rep_shared_layer, ep_rank=0, ep_world=1, expert_postprocessed=True, routed_moe_tp=True, tp_size=8, tp_rank=0
        )
    # Reject expert_interleave=True
    layer = _make_fake_kda_layer(tp_size=8, routed_moe_tp=True)
    with pytest.raises(_WEIGHTS.WeightContractError, match="expert_interleave"):
        _WEIGHTS.map_static_weights(
            layer,
            ep_rank=0,
            ep_world=1,
            expert_postprocessed=True,
            expert_interleave=True,
            routed_moe_tp=True,
            tp_size=8,
            tp_rank=0,
        )
    # Reject ep_world != 1
    with pytest.raises(_WEIGHTS.WeightContractError, match="ep_world=1"):
        _WEIGHTS.map_static_weights(
            layer, ep_rank=0, ep_world=8, expert_postprocessed=True, routed_moe_tp=True, tp_size=8, tp_rank=0
        )


@pytest.mark.parametrize("field,value", [("tp_rank", 0), ("tp_size", 16), ("ep_rank", 1), ("ep_size", 2)])
def test_manifest_rejects_wrong_routed_expert_shard(field, value):
    layer = _make_fake_kda_layer(tp_rank=3)
    setattr(layer.mlp.experts.routed_experts.moe_config, field, value)
    with pytest.raises(_WEIGHTS.WeightContractError, match=f"moe_config.{field}"):
        _MANIFEST._local_layer(
            layer,
            rank=3,
            world=8,
            tp_rank=3,
            tp_size=8,
            stage_limit=28,
            allow_nz=False,
            expert_postprocessed=True,
            routed_moe_tp=True,
        )


# ---------------------------------------------------------------------------
# V7: Adapter Config & Torch Session Protocol Resolution
# ---------------------------------------------------------------------------


def test_v7_adapter_config():
    _ADAPTER.validate_model_path_config({"routed_moe_tp": True, "replicate_shared_experts": False})
    _ADAPTER.validate_model_path_config({"routed_moe_tp": False, "replicate_shared_experts": True})
    with pytest.raises(ValueError, match="routed_moe_tp must be a boolean"):
        _ADAPTER.validate_model_path_config({"routed_moe_tp": "yes"})
    with pytest.raises(ValueError, match="incompatible"):
        _ADAPTER.validate_model_path_config({"routed_moe_tp": True, "replicate_shared_experts": True})


def _routed_session_config(tp_size=8):
    abi = _ABI.ReviewedAbi("a" * 64, _ABI.NATIVE_SHARED_PROTOCOL, 64, 512, True, True, 50)
    routed_rounds = _COLLECTIVES.admission_control(1, tp_size, True, routed_moe_tp=True)
    return _SESSION.Mc2SessionConfig(
        "/tmp/opapi",
        "/tmp/hdr.h",
        abi,
        64 // tp_size,
        64,
        (0, 64 // tp_size),
        "ctrl",
        "tp",
        "ep",
        torch.device("cpu"),
        "AllReduce=level0:fullmesh",
        "AlltoAll=level0:fullmesh;level1:pairwise",
        ("b" * 64,) * tp_size,
        shared_tp_sharded=True,
        native_shared=True,
        ep_rank=0,
        propagation_rounds=routed_rounds,
        routed_moe_tp=True,
    )


@pytest.mark.parametrize("tp_size", [2, 4, 8, 16])
def test_routed_session_protocol(tp_size, monkeypatch):
    sc = _routed_session_config(tp_size)
    group_size = Mock(return_value=tp_size)
    monkeypatch.setattr(torch.distributed, "get_world_size", group_size)
    assert _SESSION.MegaKernelTorchSession._resolve_protocol(sc) == (_ABI.NATIVE_SHARED_PROTOCOL, 28)
    group_size.assert_called_once_with(sc.tp_group)


def test_routed_session_rejects_invalid_group_size(monkeypatch):
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group: 3)
    with pytest.raises(ValueError, match="tp_size"):
        _SESSION.MegaKernelTorchSession._resolve_protocol(_routed_session_config())


@pytest.mark.parametrize(
    "changes,error",
    [
        ({"routed_moe_tp": False}, "ROUTED_TP_TAG"),
        ({"propagation_rounds": 0x40000801}, "ROUTED_TP_TAG"),
        ({"propagation_rounds": 0x10000801}, "admission control"),
        ({"propagation_rounds": 0x50000301}, "admission control"),
        ({"propagation_rounds": 0x50000401}, "admission control"),
        ({"propagation_rounds": 0x50000802}, "admission control"),
        ({"propagation_rounds": 0x54000801}, "admission control"),
        ({"propagation_rounds": 0x70000801}, "admission control"),
        ({"framework_admission": False}, "framework mode"),
        ({"ep_rank": 1}, "ep_rank == 0"),
        ({"shared_tp_sharded": False}, "TP-sharded shared expert"),
    ],
)
def test_routed_session_rejects_invalid_config(changes, error, monkeypatch):
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group: 8)
    with pytest.raises(ValueError, match=error):
        _SESSION.MegaKernelTorchSession._resolve_protocol(replace(_routed_session_config(), **changes))


# ---------------------------------------------------------------------------
# V4 & V6: Bootstrap + Manifest End-to-End (MoE-TP & EP Non-Regression)
# ---------------------------------------------------------------------------


def _run_mock_bootstrap(
    tmp_path: Path,
    monkeypatch,
    *,
    world: int = 8,
    tp_size: int = 8,
    rank: int = 3,
    enable_expert_parallel: bool = False,
    cfg_overrides: dict | None = None,
    rank_modes: tuple[bool, ...] | None = None,
    created_groups: list[tuple[list[int], str]] | None = None,
    full_decode_only: bool = False,
):
    """Exercise production bootstrap with CPU tensors and simulated collective peers."""
    header = tmp_path / "hdr.h"
    header.write_text("// generated header\n", encoding="utf-8")
    cfg = {
        "opapi_path": "/tmp/libopapi.so",
        "generated_header_path": str(header),
        "reviewed_generated_header": True,
        "expert_postprocessed": True,
        "weights_and_groups_static_for_process": True,
        "accept_loaded_weight_self_consistency": True,
        "max_rows_per_source": 64,
        "max_total_rows": 64 * world,
        "tp_algorithm": "AllReduce=level0:fullmesh",
        "ep_algorithm": "AlltoAll=level0:fullmesh;level1:pairwise",
    }
    if cfg_overrides:
        cfg.update(cfg_overrides)
    cfg_path = tmp_path / "decode_layer_kernel_config.json"
    cfg_path.write_text(json.dumps(cfg), encoding="utf-8")

    routed_tp_layer = not enable_expert_parallel and tp_size > 1
    layer = _make_fake_kda_layer(
        layer_idx=0,
        tp_rank=rank % tp_size,
        tp_size=tp_size,
        routed_moe_tp=routed_tp_layer,
        ep_rank=0 if routed_tp_layer else rank,
        ep_world=1 if routed_tp_layer else world,
    )

    class _FakeLayer(SimpleNamespace):
        def forward(self, *args, **kwargs):
            return args

    layer = _FakeLayer(**vars(layer))
    layers = [layer]
    if full_decode_only:
        layer.num_hidden_layers = 2
        layers.append(_FakeLayer(layer_idx=1, layer_kind="mla", mhc=True, _mlp_is_moe=True, is_mtp_layer=False))

    class _FakeModel:
        def named_modules(self):
            return [(f"model.layers.{item.layer_idx}", item) for item in layers]

    runner = SimpleNamespace(
        model=_FakeModel(),
        vllm_config=SimpleNamespace(
            model_config=SimpleNamespace(enforce_eager=not full_decode_only),
            compilation_config=SimpleNamespace(
                cudagraph_mode=SimpleNamespace(name="FULL_DECODE_ONLY" if full_decode_only else "NONE")
            ),
            parallel_config=SimpleNamespace(enable_expert_parallel=enable_expert_parallel),
            scheduler_config=SimpleNamespace(max_num_seqs=64),
        ),
        ascend_config=SimpleNamespace(enable_shared_expert_dp=False, finegrained_tp_config=None),
    )

    if created_groups is None:
        created_groups = []
    tp_start = rank // tp_size * tp_size
    group_ranks: dict[str, list[int]] = {
        "vllm_tp": list(range(tp_start, tp_start + tp_size)),
        "vllm_ep": list(range(world)),
    }

    def _new_group(ranks=None, backend="gloo"):
        gid = f"pg_{len(created_groups)}_{backend}_{ranks}"
        created_groups.append((list(ranks), backend))
        group_ranks[gid] = list(ranks)
        return gid

    def _all_reduce(tensor, op=None, group=None, async_op=False):
        if group in group_ranks and "_hccl_" in group:
            tensor.mul_(len(group_ranks[group]))
        return None

    all_gather_calls = []

    def _all_gather(out_list, src, group=None):
        all_gather_calls.append(group)
        for dst in out_list:
            dst.copy_(src)

    def _all_gather_object(out_list, obj, group=None):
        if isinstance(obj, tuple) and len(obj) == 2 and isinstance(obj[0], str) and obj[0].startswith("comm_"):
            # Domain names across ranks: same TP name, distinct 1-rank EP names (or shared EP name).
            tp_n, ep_n = obj
            for r in range(len(out_list)):
                if routed_tp_layer:
                    out_list[r] = (tp_n, f"ep_comm_{r}")
                else:
                    out_list[r] = (tp_n, ep_n)
            return
        if isinstance(obj, dict) and "rank" in obj and "observed" in obj:
            for r in range(len(out_list)):
                obs = dict(obj["observed"]) if obj["observed"] is not None else None
                if obs is not None:
                    obs["rank"] = r
                    obs["dp_rank"] = r // tp_size
                    obs["tp_rank"] = r % tp_size
                out_list[r] = {"rank": r, "error": obj["error"], "observed": obs}
            return
        if isinstance(obj, dict) and "rank" in obj and "metadata" in obj:
            for r in range(len(out_list)):
                out_list[r] = {"rank": r, "error": obj["error"], "metadata": obj["metadata"]}
            return
        if isinstance(obj, dict) and "rank" in obj and "topo" in obj:
            for r in range(len(out_list)):
                t = obj["topo"]
                if t is not None:
                    dp_s, tp_s, _, _, part = t
                    t_r = (dp_s, tp_s, r // tp_s, r % tp_s, part)
                else:
                    t_r = None
                mode = obj["routed_moe_tp"] if rank_modes is None else rank_modes[r]
                if r == rank:
                    assert mode is obj["routed_moe_tp"]
                out_list[r] = {**obj, "rank": r, "topo": t_r, "routed_moe_tp": mode}
            return
        for r in range(len(out_list)):
            out_list[r] = obj

    fake_dist = SimpleNamespace(
        is_initialized=lambda: True,
        get_world_size=lambda group=None: len(group_ranks[group]) if group in group_ranks else world,
        get_rank=lambda group=None: (
            group_ranks[group].index(rank) if group in group_ranks and rank in group_ranks[group] else rank
        ),
        get_process_group_ranks=lambda group: list(group_ranks[group]),
        new_group=_new_group,
        all_reduce=_all_reduce,
        all_gather=_all_gather,
        all_gather_object=_all_gather_object,
        ReduceOp=torch.distributed.ReduceOp,
        group=SimpleNamespace(WORLD="WORLD"),
    )

    class _FakeInspector:
        def inspect(self, groups, device, r, w):
            tp_g, ep_g = groups
            assert len(group_ranks[tp_g]) == tp_size
            if routed_tp_layer:
                assert group_ranks[ep_g] == [rank]
                return f"comm_tp_{tp_size}", f"ep_comm_{rank}"
            assert group_ranks[ep_g] == list(range(world))
            return f"comm_tp_{tp_size}", "comm_ep_all"

    fake_parallel_state = types.ModuleType("vllm.distributed.parallel_state")
    fake_parallel_state.__dict__.update(
        get_tp_group=lambda: SimpleNamespace(device_group="vllm_tp", rank_in_group=rank % tp_size),
        get_ep_group=lambda: SimpleNamespace(device_group="vllm_ep", rank_in_group=rank),
        get_pp_group=lambda: SimpleNamespace(world_size=1),
    )
    fake_model_mod = types.ModuleType("vllm_ascend.models.glm5next.model")
    fake_model_mod.__dict__["Glm5NextDecoderLayer"] = _FakeLayer
    fake_ascend_cfg = types.ModuleType("vllm_ascend.ascend_config")
    fake_ascend_cfg.__dict__["get_ascend_config"] = lambda: SimpleNamespace(enable_force_eplb=False)

    fake_gate = SimpleNamespace(
        set_max_rows_per_source=Mock(),
        set_step_agreement=Mock(),
        set_steady_state_predicate=Mock(),
        set_skip_non_decode_predicate=Mock(),
        is_pure_decode=lambda: True,
        execution_mode=lambda: "eager",
        current_step_digest=lambda: "0" * 64,
    )
    fake_npu = SimpleNamespace(current_device=lambda: 0, synchronize=lambda dev=None: None)
    orig_device = torch.device

    def _cpu_device(dev, idx=None):
        if dev == "npu":
            return orig_device("cpu")
        return orig_device(dev) if idx is None else orig_device(dev, idx)

    stubs = _pkg_stubs()
    stubs["vllm.distributed"] = types.ModuleType("vllm.distributed")
    stubs["vllm.distributed.parallel_state"] = fake_parallel_state
    stubs["vllm_ascend.models.glm5next.model"] = fake_model_mod
    stubs["vllm_ascend.ascend_config"] = fake_ascend_cfg

    monkeypatch.setattr(_BOOTSTRAP, "_gate", fake_gate)
    monkeypatch.setattr(_BOOTSTRAP, "dist", fake_dist)
    monkeypatch.setattr(_COLLECTIVES, "dist", fake_dist)
    monkeypatch.setattr(_MANIFEST, "dist", fake_dist)
    monkeypatch.setattr(_BOOTSTRAP, "HcclDomainInspector", _FakeInspector)
    monkeypatch.setattr(torch.distributed, "get_world_size", fake_dist.get_world_size)
    monkeypatch.setattr(_MODS["mega_kernel_graph"], "dist", fake_dist)
    prepare = Mock()
    prepare.return_value.workspace.return_value = None
    monkeypatch.setattr(_BOOTSTRAP, "load_torch_mc2_extension", lambda: (Mock(), prepare))
    monkeypatch.setattr(torch, "npu", fake_npu, raising=False)
    monkeypatch.setattr(torch, "device", _cpu_device)

    with patch.dict(sys.modules, stubs):
        ids = _BOOTSTRAP.bootstrap(runner, str(cfg_path))
    return ids, runner, layer, created_groups, all_gather_calls


def test_v4_v6_bootstrap_routed_moe_tp_end_to_end_and_zero_copy(tmp_path: Path, monkeypatch):
    ids, runner, layer, created_groups, all_gather_calls = _run_mock_bootstrap(
        tmp_path,
        monkeypatch,
        world=8,
        tp_size=8,
        rank=3,
        enable_expert_parallel=False,
        cfg_overrides={"routed_moe_tp": True},
    )
    assert ids == [0]
    assert len(runner._megakernel_sessions) == 1
    session = runner._megakernel_sessions[0]
    sc = session.config
    # Verify 1-rank HCCL EP groups created collectively across all 8 ranks (0 peer HCCL buffer HBM)
    hccl_ep_1rank = [ranks for ranks, backend in created_groups if backend == "hccl" and len(ranks) == 1]
    assert hccl_ep_1rank == [[r] for r in range(8)]
    # Verify ABI & admission tags
    assert sc.routed_moe_tp is True
    assert sc.ep_rank == 0
    assert sc.shared_tp_sharded is True
    assert (sc.propagation_rounds & _COLLECTIVES.ROUTED_TP_TAG) != 0
    assert (sc.propagation_rounds & _COLLECTIVES.REPLICATED_SHARED_TAG) == 0
    assert session._attrs["ep_world_size"] == 1
    assert session._attrs["stage_limit"] == 28
    # Verify ZERO shared-expert all_gather happened
    assert all_gather_calls == []
    # Verify ZERO-COPY routed expert pointer identity (Prefill & Decode share exact HBM!)
    routed = layer.mlp.experts.routed_experts
    assert session._static_weights["batch_expert_weight"].data_ptr() == routed.w13_weight.data_ptr()
    assert session._static_weights["batch_expert_down_weight"].data_ptr() == routed.w2_weight.data_ptr()
    assert tuple(session._static_weights["batch_expert_weight"].shape) == (288, 4096, 512)
    assert tuple(session._static_weights["batch_expert_down_weight"].shape) == (288, 256, 4096)
    assert tuple(session._static_weights["expert_weight"].shape) == (512, 4096)
    assert tuple(session._static_weights["expert_down_weight"].shape) == (4096, 256)
    assert len(sc.expert_shard_digests) == 8


@pytest.mark.parametrize("rank", [0, 1])
def test_bootstrap_rejects_mixed_modes_before_hccl(tmp_path, monkeypatch, rank):
    groups: list[tuple[list[int], str]] = []
    modes = (False, True)
    with pytest.raises(RuntimeError, match="routed_moe_tp mode disagrees across ranks"):
        _run_mock_bootstrap(
            tmp_path,
            monkeypatch,
            world=2,
            tp_size=2,
            rank=rank,
            enable_expert_parallel=not modes[rank],
            cfg_overrides={"routed_moe_tp": modes[rank]},
            rank_modes=modes,
            created_groups=groups,
        )
    assert groups == [([0, 1], "gloo")]


@pytest.mark.parametrize("rank", [3, 11])
def test_bootstrap_rejects_routed_tp_with_dp_before_hccl(tmp_path, monkeypatch, rank):
    groups: list[tuple[list[int], str]] = []
    with pytest.raises(_COLLECTIVES.MegaKernelCollectiveError) as exc:
        _run_mock_bootstrap(
            tmp_path,
            monkeypatch,
            world=16,
            tp_size=8,
            rank=rank,
            cfg_overrides={"routed_moe_tp": True},
            created_groups=groups,
        )
    assert "requires DP == 1" in str(exc.value.__cause__)
    assert not any(backend == "hccl" for _, backend in groups)


@pytest.mark.parametrize("overrides", [{}, {"routed_moe_tp": False}])
def test_bootstrap_requires_explicit_routed_tp_when_ep_off(tmp_path, monkeypatch, overrides):
    with pytest.raises(_COLLECTIVES.MegaKernelCollectiveError) as exc:
        _run_mock_bootstrap(tmp_path, monkeypatch, cfg_overrides=overrides)
    assert "requires routed_moe_tp=True" in str(exc.value.__cause__)


@pytest.mark.parametrize("value", ["false", 0, 1, None])
def test_bootstrap_rejects_non_boolean_manifest_mode(tmp_path, monkeypatch, value):
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps({"schema": "megakernel.model_manifest.v1", "routed_moe_tp": value}))
    with pytest.raises(_COLLECTIVES.MegaKernelCollectiveError) as exc:
        _run_mock_bootstrap(tmp_path, monkeypatch, cfg_overrides={"routed_moe_tp": True, "manifest_path": str(path)})
    assert "routed_moe_tp must be a boolean" in str(exc.value.__cause__)


def test_v4_bootstrap_rejects_invalid_routed_moe_tp_combinations(tmp_path: Path, monkeypatch):
    def _assert_cause(expected: str, **kwargs):
        with pytest.raises(_COLLECTIVES.MegaKernelCollectiveError) as exc_info:
            _run_mock_bootstrap(tmp_path, monkeypatch, **kwargs)
        assert expected in str(exc_info.value.__cause__), f"got cause: {exc_info.value.__cause__!r}"

    # 1. routed_moe_tp=True with enable_expert_parallel=True
    _assert_cause("enable_expert_parallel=False", enable_expert_parallel=True, cfg_overrides={"routed_moe_tp": True})
    # 2. routed_moe_tp=True with replicate_shared_experts=True
    _assert_cause(
        "incompatible with replicate_shared_experts=True",
        enable_expert_parallel=False,
        cfg_overrides={"routed_moe_tp": True, "replicate_shared_experts": True},
    )
    # 3. routed_moe_tp=True with expert_interleave=True
    _assert_cause(
        "incompatible with expert_interleave=True",
        enable_expert_parallel=False,
        cfg_overrides={"routed_moe_tp": True, "expert_interleave": True},
    )
    # 4. routed_moe_tp=True with enable_mla=True (Phase 1 is KDA only)
    _assert_cause(
        "Phase 1 supports KDA layers only",
        enable_expert_parallel=False,
        cfg_overrides={"routed_moe_tp": True, "enable_mla": True},
    )
    # 5. routed_moe_tp=True with enable_mtp=True (Phase 1 is KDA only)
    _assert_cause(
        "Phase 1 supports KDA layers only",
        enable_expert_parallel=False,
        cfg_overrides={"routed_moe_tp": True, "enable_mtp": True},
    )


def test_v7_full_graph_controller_bootstrap_with_routed_moe_tp(tmp_path: Path, monkeypatch):
    """Verify FULL_DECODE_ONLY ACLGraph controller installs cleanly under routed_moe_tp=True."""

    class GraphManager:
        def capture(self, create_forward_fn):
            return create_forward_fn()

        def run_fullgraph(self, desc):
            return desc

    class FullDecode:
        cg_mode = SimpleNamespace(name="FULL")
        num_reqs = 4
        num_tokens = 4
        uniform_token_count = 1

    graph = _MODS["mega_kernel_graph"]
    monkeypatch.setattr(graph, "_default_manager_cls", lambda: GraphManager)
    monkeypatch.setattr(_ADAPTER, "_ensure_custom_ops_registered", Mock())
    monkeypatch.setattr(_ADAPTER, "_MEGAKERNEL_LAYER_REGISTRY", {})
    ids, runner, layer, _, all_gather_calls = _run_mock_bootstrap(
        tmp_path,
        monkeypatch,
        full_decode_only=True,
        cfg_overrides={"routed_moe_tp": True, "fast_full_graph_replay": True},
    )
    controller = runner._megakernel_graph_controller
    assert isinstance(controller, graph.MegaKernelGraphController)
    assert controller._installed and controller.fast_full_graph_replay
    assert ids == [0] and all_gather_calls == []
    assert len(runner._megakernel_sessions) == 1
    session = runner._megakernel_sessions[0]
    assert layer._megakernel_session is session
    mla = dict(runner.model.named_modules())["model.layers.1"]
    assert mla.layer_kind == "mla" and not hasattr(mla, "_megakernel_session")
    assert "forward" not in vars(mla)
    assert (controller.world, controller.dp_size) == (8, 1)
    assert (controller.abi.max_rows_per_source, controller.abi.max_total_rows, controller.abi.output_count) == (
        64,
        512,
        50,
    )

    layer.self_attn.kv_cache = (
        torch.empty((4, 3, 8 * 384), dtype=torch.bfloat16),
        torch.empty((4, 8, 128, 128), dtype=torch.float32),
    )
    desc = FullDecode()
    stream = SimpleNamespace(npu_stream=1)
    plan = controller.prepare_capture_plan(desc, stream)
    assert plan is not None and list(plan.layer_bindings) == [0] and not plan.mla_layers
    assert controller.prepare_capture_plan(desc, stream) is plan
    session._prepare_fn.assert_called_once()
    inputs, outputs, ints, floats, tp, ep, tp_alg, ep_alg, ep_rank, control, _ = session._prepare_fn.call_args.args
    assert (len(inputs), len(outputs), len(ints), len(floats)) == (45, 50, 9, 9)
    assert tp != ep and tp_alg.startswith("AllReduce=") and ep_alg.startswith("AlltoAll=")
    assert (ep_rank, ints[_ABI.INT_ATTR_NAMES.index("ep_world_size")]) == (0, 1)
    assert control == 0x50000801
    controller.uninstall()


@pytest.mark.parametrize("overrides", [{}, {"routed_moe_tp": False}])
def test_ep_mode_regression_preserved(tmp_path: Path, monkeypatch, overrides):
    """Existing EP mode (enable_expert_parallel=True) keeps full-world EP, shrep, and zero ROUTED_TP_TAG."""
    ids, runner, layer, created_groups, all_gather_calls = _run_mock_bootstrap(
        tmp_path,
        monkeypatch,
        world=8,
        tp_size=8,
        rank=3,
        enable_expert_parallel=True,
        cfg_overrides=overrides,
    )
    assert ids == [0]
    session = runner._megakernel_sessions[0]
    sc = session.config
    assert sc.routed_moe_tp is False
    assert sc.ep_rank == 3
    assert session._attrs["ep_world_size"] == 8
    assert (sc.propagation_rounds & _COLLECTIVES.ROUTED_TP_TAG) == 0
    assert (sc.propagation_rounds & _COLLECTIVES.REPLICATED_SHARED_TAG) != 0
    # Shared expert was replicated via TP all-gather as before
    assert len(all_gather_calls) > 0
    assert tuple(session._static_weights["expert_down_weight"].shape) == (4096, 2048)
    # No 1-rank HCCL EP groups were created
    assert not any(backend == "hccl" and len(ranks) == 1 for ranks, backend in created_groups)
    # Routed expert bank still zero-copy borrowed with EP shape [36, 4096, 4096]
    routed = layer.mlp.experts.routed_experts
    assert session._static_weights["batch_expert_weight"].data_ptr() == routed.w13_weight.data_ptr()
    assert tuple(session._static_weights["batch_expert_weight"].shape) == (36, 4096, 4096)
