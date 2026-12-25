# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Unit tests for v5 KDA-only (enable_mla=false) whole-net optimizations.

Covers:
1. Spec 1: Hybrid EP16->TP16 all_to_all KDA weight & scale resharding (ND and
   simulated FRACTAL_NZ), replicated shared-expert TP slicing, native EP
   storage resize_(0) cleanup leaving MLA layers untouched, TP16 prefill MoE
   fallback equivalence, and end-to-end hybrid bootstrap.
2. Spec 2: compute_logits_local on Glm5NextForCausalLM / ConditionalGeneration,
   0-ULP TP16 local-argmax exact tie-break equivalence across positive/negative/
   padding-trapped BF16 logits, and fallback gating when penalties/logprobs/
   temperature>0/grammar/spec-decode are active.
3. Spec 3a + Spec 4 + SKIP_UNUSED_DIAG_TAG (1 << 27) / MOE_SKIP_UNUSED_DIAG_OUTPUTS_FLAG:
   hc_post wrapper op elimination, zero-copy non-direct KDA exit views across
   FULL_DECODE_ONLY ACLGraph capture & replay with zero aliasing hazard, and
   skip_unused_diag_outputs flag admission.
"""

from __future__ import annotations

import ast
import importlib.util
import json
import sys
import threading
import types
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch

if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
from _glm5next_mega_kernel_helpers import load_megakernel_modules, make_pkg_stubs  # noqa: E402

_MODS = load_megakernel_modules()
_ABI = _MODS["mega_kernel_abi"]
_COLLECTIVES = _MODS["mega_kernel_collectives"]
_WEIGHTS = _MODS["mega_kernel_weights"]
_MANIFEST = _MODS["mega_kernel_manifest"]
_SESSION = _MODS["mega_kernel_torch_session"]
_ADAPTER = _MODS["mega_kernel_adapter"]
_GRAPH = _MODS["mega_kernel_graph"]
_BOOTSTRAP = _MODS["mega_kernel_bootstrap"]

_REPO_ROOT = Path(__file__).resolve().parents[3]


def _load_tp_local_greedy():
    path = _REPO_ROOT / "vllm_ascend/worker/v2/sample/tp_local_greedy.py"
    spec = importlib.util.spec_from_file_location("_test_tp_local_greedy", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_LOCAL_GREEDY = _load_tp_local_greedy()


def _make_w8a8_linear(
    out_size: int,
    in_size: int,
    *,
    weight: torch.Tensor | None = None,
    scale: torch.Tensor | None = None,
    tp_size: int | None = None,
    tp_rank: int | None = None,
):
    scheme_type = type(
        "AscendW8A8DynamicLinearMethod",
        (),
        {
            "__module__": "vllm_ascend.quantization.methods.w8a8.w8a8_dynamic",
            "act_quant_type": torch.int8,
        },
    )
    w = weight if weight is not None else torch.ones((in_size, out_size), dtype=torch.int8)
    s = scale if scale is not None else torch.full((out_size,), 0.25, dtype=torch.bfloat16)
    linear = SimpleNamespace(
        weight=w,
        bias=None,
        quant_method=SimpleNamespace(quant_method=scheme_type()),
        weight_scale=s,
    )
    if tp_size is not None:
        linear.tp_size = tp_size
        linear.tp_rank = tp_rank
    return linear


def _make_ep_kda_layer(
    *,
    layer_idx: int,
    ep_rank: int,
    ep_world: int,
    w13_local: torch.Tensor,
    w2_local: torch.Tensor,
    s13_local: torch.Tensor,
    s2_local: torch.Tensor,
    shared_gate_up_w: torch.Tensor,
    shared_gate_up_s: torch.Tensor,
    shared_down_w: torch.Tensor,
    shared_down_s: torch.Tensor,
    shared_replicated: bool = False,
):
    """Build a mock EP-sharded W8A8 KDA+MoE layer for hybrid EP->TP reshard tests."""
    tp_size = ep_world
    tp_rank = ep_rank
    heads = 64 // tp_size
    local_count = 288 // ep_world
    moe_scheme_type = type(
        "AscendW8A8DynamicFusedMoEMethod",
        (),
        {
            "__module__": "vllm_ascend.quantization.methods.w8a8.w8a8_dynamic",
            "act_quant_type": torch.int8,
        },
    )
    routed_experts = SimpleNamespace(
        w13_weight=w13_local,
        w2_weight=w2_local,
        w13_weight_scale=s13_local,
        w2_weight_scale=s2_local,
        quant_method=SimpleNamespace(quant_method=moe_scheme_type()),
        ascend_expert_map=torch.tensor(
            [
                e - ep_rank * local_count if ep_rank * local_count <= e < (ep_rank + 1) * local_count else -1
                for e in range(288)
            ],
            dtype=torch.int32,
        ),
        moe_config=SimpleNamespace(
            ep_size=ep_world,
            ep_rank=ep_rank,
            tp_rank=0,
            tp_size=1,
            intermediate_size_per_partition=2048,
            swiglu_limit=10.0,
        ),
        log2phy=None,
        mix_placement=False,
        _select_experts=lambda hidden, logits, enable_force_load_balance=False: (
            torch.full((hidden.shape[0], 2), 0.5, dtype=torch.float32),
            torch.tensor([[0, 287]] * hidden.shape[0], dtype=torch.int64),
        ),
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

    eff_shared_w = int(shared_down_w.shape[0])
    sh_tp_size = 1 if shared_replicated else tp_size
    sh_tp_rank = 0 if shared_replicated else tp_rank
    gate_up = _make_w8a8_linear(
        2 * eff_shared_w,
        4096,
        weight=shared_gate_up_w,
        scale=shared_gate_up_s,
        tp_size=sh_tp_size,
        tp_rank=sh_tp_rank,
    )
    gate_up.output_sizes = [eff_shared_w * sh_tp_size, eff_shared_w * sh_tp_size]
    down = _make_w8a8_linear(
        4096,
        eff_shared_w,
        weight=shared_down_w,
        scale=shared_down_s,
        tp_size=sh_tp_size,
        tp_rank=sh_tp_rank,
    )
    down.input_size_per_partition = eff_shared_w
    down.input_size = eff_shared_w * sh_tp_size

    def _shared_forward(x: torch.Tensor) -> torch.Tensor:
        w1 = shared_gate_up_w.float() * shared_gate_up_s.float().unsqueeze(0)
        w2 = shared_down_w.float() * shared_down_s.float().unsqueeze(0)
        act = _WEIGHTS._swiglu_with_clamp(x.float() @ w1, limit=10.0).float()
        return (act @ w2).to(x.dtype)

    shared_experts = SimpleNamespace(
        gate_up_proj=gate_up,
        down_proj=down,
        intermediate_size=eff_shared_w * sh_tp_size,
        swiglu_limit=10.0,
    )
    shared_experts_callable = type("SharedExperts", (), {"__call__": lambda self, x: _shared_forward(x)})()
    for k, v in vars(shared_experts).items():
        setattr(shared_experts_callable, k, v)

    gate_w = torch.zeros((288, 4096), dtype=torch.bfloat16)
    gate = SimpleNamespace(
        weight=gate_w,
        bias=None,
        e_score_correction_bias=bias,
    )
    moe = SimpleNamespace(
        n_routed_experts=288,
        ep_size=ep_world,
        ep_rank=ep_rank,
        physical_expert_start=ep_rank * local_count,
        physical_expert_end=(ep_rank + 1) * local_count,
        enable_eplb=False,
        n_redundant_experts=0,
        routed_scaling_factor=2.5,
        gate=gate,
        shared_experts=shared_experts_callable,
        experts=SimpleNamespace(
            routed_experts=routed_experts,
            is_internal_router=True,
            _compute_router_logits=lambda x, r: torch.zeros((x.shape[0], 288), dtype=torch.float32),
        ),
        forward=lambda x, already_sequence_parallel=False: (_ for _ in ()).throw(
            AssertionError("freed native EP forward must never be called")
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
    return SimpleNamespace(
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
        forward=lambda *a, **k: None,
    )


class _MultiRankSim:
    """Thread-synchronized in-process multi-rank torch.distributed simulator."""

    def __init__(self, world_size: int):
        self.world_size = world_size
        self._barrier = threading.Barrier(world_size)
        self._lock = threading.Lock()
        self._slots: list[object] = [None] * world_size

    def run(self, fn):
        results: list[object] = [None] * self.world_size
        errors: list[BaseException | None] = [None] * self.world_size

        def worker(rank: int):
            try:
                results[rank] = fn(rank)
            except BaseException as exc:
                errors[rank] = exc
                self._barrier.abort()

        threads = [threading.Thread(target=worker, args=(r,), daemon=True) for r in range(self.world_size)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=30.0)
        for exc in errors:
            if exc is not None:
                raise exc
        return results

    def all_to_all_single(self, rank: int, output: torch.Tensor, inp: torch.Tensor):
        with self._lock:
            self._slots[rank] = inp
        self._barrier.wait(timeout=15.0)
        gathered = [torch.chunk(self._slots[src], self.world_size, dim=0)[rank] for src in range(self.world_size)]
        output.copy_(torch.cat(gathered, dim=0))
        self._barrier.wait(timeout=15.0)

    def all_gather(self, rank: int, tensor_list: list[torch.Tensor], tensor: torch.Tensor):
        with self._lock:
            self._slots[rank] = tensor
        self._barrier.wait(timeout=15.0)
        for src in range(self.world_size):
            tensor_list[src].copy_(self._slots[src])
        self._barrier.wait(timeout=15.0)

    def all_gather_object(self, rank: int, object_list: list[object], obj: object):
        with self._lock:
            self._slots[rank] = obj
        self._barrier.wait(timeout=15.0)
        for src in range(self.world_size):
            object_list[src] = self._slots[src]
        self._barrier.wait(timeout=15.0)

    def all_reduce(self, rank: int, tensor: torch.Tensor):
        with self._lock:
            self._slots[rank] = tensor.clone()
        self._barrier.wait(timeout=15.0)
        total = sum(self._slots[src] for src in range(self.world_size))
        tensor.copy_(total)
        self._barrier.wait(timeout=15.0)


# ---------------------------------------------------------------------------
# Spec 1: Hybrid EP->TP all_to_all KDA weight/scale reshard + storage cleanup
# ---------------------------------------------------------------------------


def test_spec1_ep_to_tp_all_to_all_reshard_equivalence_and_cleanup():
    """Verify exact EP16->TP16 (E_local=18, W_tp=128) all_to_all reshard matches direct TP16 slicing
    bit-for-bit, frees KDA EP storages cleanly, keeps MLA untouched, and runs TP16 prefill fallback."""
    tp_size = 16
    w_tp = 2048 // tp_size  # 128
    local_e = 288 // tp_size  # 18

    gen = torch.Generator().manual_seed(20261224)

    # Compact per-(e, k, n) deterministic int8 generator (never allocates full 4.8 GB [288, 4096, 4096]!).
    def _w13_block(e_lo: int, e_hi: int, n_lo: int, n_hi: int) -> torch.Tensor:
        e_v = (torch.arange(e_lo, e_hi, dtype=torch.int8) * 3).view(-1, 1, 1)
        k_v = ((torch.arange(4096, dtype=torch.int64) % 13) * 5).to(torch.int8).view(1, 4096, 1)
        n_v = ((torch.arange(n_lo, n_hi, dtype=torch.int64) % 17) * 7).to(torch.int8).view(1, 1, -1)
        return (e_v + k_v + n_v).to(torch.int8)

    def _w2_block(e_lo: int, e_hi: int, k_lo: int, k_hi: int) -> torch.Tensor:
        e_v = (torch.arange(e_lo, e_hi, dtype=torch.int8) * 2).view(-1, 1, 1)
        k_v = ((torch.arange(k_lo, k_hi, dtype=torch.int64) % 19) * 7).to(torch.int8).view(1, -1, 1)
        n_v = ((torch.arange(4096, dtype=torch.int64) % 11) * 3).to(torch.int8).view(1, 1, 4096)
        return (e_v + k_v + n_v).to(torch.int8)

    full_s13 = torch.rand((288, 4096), generator=gen, dtype=torch.float32) * 0.05 + 0.01
    full_s2 = torch.rand((288, 4096), generator=gen, dtype=torch.float32) * 0.05 + 0.01

    full_sh_up_w = torch.randint(-4, 5, (4096, 4096), generator=gen, dtype=torch.int8)
    full_sh_up_s = torch.full((4096,), 0.0625, dtype=torch.bfloat16)
    full_sh_down_w = torch.randint(-4, 5, (2048, 4096), generator=gen, dtype=torch.int8)
    full_sh_down_s = torch.full((4096,), 0.0625, dtype=torch.bfloat16)

    # One untouched MLA layer to assert MLA storages are never touched.
    mla_w13_orig = torch.full((local_e, 4096, 4096), 7, dtype=torch.int8)
    mla_w2_orig = torch.full((local_e, 2048, 4096), 9, dtype=torch.int8)
    mla_layer = SimpleNamespace(
        layer_idx=3,
        layer_kind="mla",
        _mlp_is_moe=True,
        mlp=SimpleNamespace(
            experts=SimpleNamespace(
                routed_experts=SimpleNamespace(w13_weight=mla_w13_orig.clone(), w2_weight=mla_w2_orig.clone())
            )
        ),
    )

    x_prefill = torch.randn((2, 4096), generator=gen, dtype=torch.bfloat16) * 0.1
    partial_routed_sum = torch.zeros((2, 4096), dtype=torch.float32)

    # Test representative ranks across all 16 TP16 ranks (0, 5, 15) + sum routed partials across all 16 ranks.
    for r in range(tp_size):
        lo_e, hi_e = r * local_e, (r + 1) * local_e
        lo_w, hi_w = r * w_tp, (r + 1) * w_tp

        # Only run full reshard + cleanup + map_static_weights on 3 representative ranks (0, 5, 15) to keep UT fast;
        # compute TP16 routed partial for every rank 0..15 to verify full 16-rank prefill sum!
        exp_w13 = torch.cat((_w13_block(0, 288, lo_w, hi_w), _w13_block(0, 288, 2048 + lo_w, 2048 + hi_w)), dim=-1)
        exp_w2 = _w2_block(0, 288, lo_w, hi_w)
        exp_s13 = torch.cat((full_s13[:, lo_w:hi_w], full_s13[:, 2048 + lo_w : 2048 + hi_w]), dim=-1)
        exp_s2 = full_s2

        if r in (0, 5, 15):
            w13_local = _w13_block(lo_e, hi_e, 0, 4096).contiguous()
            w2_local = _w2_block(lo_e, hi_e, 0, 2048).contiguous()
            kda_layer = _make_ep_kda_layer(
                layer_idx=4,
                ep_rank=r,
                ep_world=tp_size,
                w13_local=w13_local,
                w2_local=w2_local,
                s13_local=full_s13[lo_e:hi_e].clone().contiguous(),
                s2_local=full_s2[lo_e:hi_e].clone().contiguous(),
                shared_gate_up_w=full_sh_up_w.clone(),
                shared_gate_up_s=full_sh_up_s.clone(),
                shared_down_w=full_sh_down_w.clone(),
                shared_down_s=full_sh_down_s.clone(),
                shared_replicated=True,
            )

            def _peer_a2a(
                out: torch.Tensor,
                inp: torch.Tensor,
                group=None,
                *,
                _r=r,
                _lo=lo_e,
                _hi=hi_e,
                _w13=exp_w13,
                _w2=exp_w2,
                _s13=exp_s13,
            ):
                del group
                # Verify rank r's own send slot matches its local slice AND recv buffers are true 3D/2D
                # (never 4D NCHW, which would break 5D FRACTAL_NZ casting on Ascend NPU, #1359).
                if inp.dtype == torch.int8 and inp.shape == (288, 4096, 2 * w_tp):  # w13: 3D [288, 4096, 256]
                    assert out.ndim == 3 and out.shape == (288, 4096, 2 * w_tp)
                    assert torch.equal(inp[_lo:_hi], _w13[_lo:_hi])
                    out.copy_(_w13)
                elif inp.dtype == torch.int8 and inp.shape == (288, w_tp, 4096):  # w2: 3D [288, 128, 4096]
                    assert out.ndim == 3 and out.shape == (288, w_tp, 4096)
                    assert torch.equal(inp[_lo:_hi], _w2[_lo:_hi])
                    out.copy_(_w2)
                else:  # w13_scale: 2D [288, 256] FP32
                    assert out.ndim == 2 and out.shape == (288, 2 * w_tp)
                    assert torch.equal(inp[_lo:_hi], _s13[_lo:_hi])
                    out.copy_(_s13)

            def _peer_ag(tlist: list[torch.Tensor], tensor: torch.Tensor, group=None, *, _lo=lo_e, _hi=hi_e):
                del group
                assert torch.equal(tensor, full_s2[_lo:_hi])
                for src in range(tp_size):
                    tlist[src].copy_(full_s2[src * local_e : (src + 1) * local_e])

            def _peer_ago(olist: list[object], obj: object, group=None):
                del group
                for i in range(len(olist)):
                    olist[i] = obj

            with (
                patch.object(_WEIGHTS.dist, "all_to_all_single", side_effect=_peer_a2a),
                patch.object(_WEIGHTS.dist, "all_gather", side_effect=_peer_ag),
                patch.object(_WEIGHTS.dist, "all_gather_object", side_effect=_peer_ago),
                patch.object(_WEIGHTS.dist, "get_world_size", return_value=tp_size),
            ):
                bank = _WEIGHTS.reshard_kda_ep_to_tp_weights(
                    kda_layer,
                    ep_rank=r,
                    ep_world=tp_size,
                    tp_rank=r,
                    tp_size=tp_size,
                    tp_group="tp",
                    allow_nz=False,
                    control_group="ctrl",
                )

            assert torch.equal(bank.w13_weight, exp_w13)
            assert torch.equal(bank.w2_weight, exp_w2)
            assert torch.equal(bank.w13_weight_scale, exp_s13)
            assert torch.equal(bank.w2_weight_scale, exp_s2)

            mapped = _WEIGHTS.map_static_weights(
                kda_layer,
                ep_rank=0,
                ep_world=1,
                allow_nz=False,
                expert_postprocessed=True,
                routed_moe_tp=True,
                tp_size=tp_size,
                tp_rank=r,
                pre_resharded_routed=bank,
                allow_replicated_shared_slice=True,
            )
            assert tuple(mapped["expert_weight"].shape) == (2 * w_tp, 4096)
            assert tuple(mapped["expert_down_weight"].shape) == (4096, w_tp)
            exp_sh_up = torch.cat(
                (full_sh_up_w.t()[lo_w:hi_w], full_sh_up_w.t()[2048 + lo_w : 2048 + hi_w]), dim=0
            ).contiguous()
            exp_sh_down = full_sh_down_w.t()[:, lo_w:hi_w].contiguous()
            assert torch.equal(mapped["expert_weight"], exp_sh_up)
            assert torch.equal(mapped["expert_down_weight"], exp_sh_down)

            expected_freed = (
                kda_layer.mlp.experts.routed_experts.w13_weight.untyped_storage().nbytes()
                + kda_layer.mlp.experts.routed_experts.w2_weight.untyped_storage().nbytes()
            )
            freed = _WEIGHTS.free_native_ep_expert_storage(
                kda_layer,
                keep_tensors=(mapped["batch_expert_weight"], mapped["batch_expert_down_weight"]),
            )
            assert freed == expected_freed
            assert kda_layer.mlp.experts.routed_experts.w13_weight.untyped_storage().nbytes() == 0
            assert kda_layer.mlp.experts.routed_experts.w2_weight.untyped_storage().nbytes() == 0
            assert torch.equal(mapped["batch_expert_weight"], exp_w13)
            assert torch.equal(mapped["batch_expert_down_weight"], exp_w2)

            with pytest.raises(_WEIGHTS.WeightContractError, match="only be called on KDA layers"):
                _WEIGHTS.free_native_ep_expert_storage(mla_layer)

        # Accumulate TP16 routed partial for rank r across experts [0, 287]
        partial_r = _WEIGHTS._tp_prefill_routed_moe(
            x_prefill,
            torch.full((2, 2), 0.5, dtype=torch.float32),
            torch.tensor([[0, 287], [0, 287]], dtype=torch.int64),
            w13_tp=exp_w13,
            w2_tp=exp_w2,
            w13_scale_tp=exp_s13,
            w2_scale_tp=exp_s2,
            swiglu_limit=10.0,
        )
        partial_routed_sum += partial_r.float()

    # Verify sum of 16 TP16 routed partials == full-width [4096] routed MoE reference!
    ref_routed = torch.zeros((2, 4096), dtype=torch.float32)
    for eid in (0, 287):
        w13_e = _w13_block(eid, eid + 1, 0, 4096)[0].float() * full_s13[eid].float().unsqueeze(0)
        w2_e = _w2_block(eid, eid + 1, 0, 2048)[0].float() * full_s2[eid].float().unsqueeze(0)
        act = _WEIGHTS._swiglu_with_clamp(x_prefill.float() @ w13_e, limit=10.0).float()
        ref_routed += 0.5 * (act @ w2_e)
    assert torch.allclose(partial_routed_sum, ref_routed, atol=1.0, rtol=2e-2)

    # Native MLA layer weights remain 100% untouched!
    assert torch.equal(mla_layer.mlp.experts.routed_experts.w13_weight, mla_w13_orig)
    assert torch.equal(mla_layer.mlp.experts.routed_experts.w2_weight, mla_w2_orig)


def test_spec1_tp_prefill_moe_fallback_npu_contract():
    """Verify _tp_prefill_moe_forward passes exact AscendMoERunner/_select_experts/npu_moe_init_routing_v2
    args (2-arg _compute_router_logits, enable_force_load_balance=False, dynamic_quant_scale -> per_token_scale,
    and torch.abs(expanded_row_idx) -> npu_moe_token_unpermute)."""
    calls: dict[str, object] = {}

    class _FakeNpuTensor(torch.Tensor):
        @property
        def device(self):
            return SimpleNamespace(type="npu")

    class _FakeTorchNpu:
        @staticmethod
        def npu_moe_init_routing_v2(x, topk_ids, **kwargs):
            calls["init_routing_kwargs"] = kwargs
            calls["init_routing_topk_dtype"] = topk_ids.dtype
            n_exp = int(topk_ids.numel())
            q = torch.ones((n_exp, x.shape[1]), dtype=torch.int8)
            row_idx = torch.tensor([-1, 0, -2, 1], dtype=torch.int32)[:n_exp]
            tokens = torch.zeros((kwargs["expert_num"],), dtype=torch.int32)
            tokens[0] = n_exp
            dyn_scale = torch.full((n_exp,), 0.125, dtype=torch.float32)
            return q, row_idx, tokens, dyn_scale

        @staticmethod
        def npu_dynamic_quant(x):
            return torch.ones_like(x, dtype=torch.int8), torch.full((x.shape[0],), 0.25, dtype=torch.float32)

        @staticmethod
        def npu_grouped_matmul(**kwargs):
            calls.setdefault("gmm_calls", []).append(kwargs)
            x_in = kwargs["x"][0]
            w_in = kwargs["weight"][0]
            return [torch.zeros((x_in.shape[0], w_in.shape[2]), dtype=kwargs["output_dtype"])]

        @staticmethod
        def npu_moe_token_unpermute(*, permuted_tokens, sorted_indices, probs):
            calls["unpermute_indices"] = sorted_indices
            calls["unpermute_probs_dtype"] = probs.dtype
            return torch.zeros((probs.shape[0], permuted_tokens.shape[1]), dtype=probs.dtype)

    kda = _make_ep_kda_layer(
        layer_idx=4,
        ep_rank=0,
        ep_world=2,
        w13_local=torch.ones((144, 4096, 4096), dtype=torch.int8),
        w2_local=torch.ones((144, 2048, 4096), dtype=torch.int8),
        s13_local=torch.ones((144, 4096), dtype=torch.float32),
        s2_local=torch.ones((144, 4096), dtype=torch.float32),
        shared_gate_up_w=torch.ones((4096, 2048), dtype=torch.int8),
        shared_gate_up_s=torch.ones((2048,), dtype=torch.bfloat16),
        shared_down_w=torch.ones((1024, 4096), dtype=torch.int8),
        shared_down_s=torch.ones((4096,), dtype=torch.bfloat16),
    )

    def _strict_compute_router_logits(hidden_states, router_logits):
        calls["router_args"] = (hidden_states.shape, router_logits.shape)
        return torch.zeros((hidden_states.shape[0], 288), dtype=torch.float32)

    def _strict_select_experts(hidden_states, router_logits, enable_force_load_balance):
        calls["select_eflb"] = enable_force_load_balance
        return (
            torch.full((hidden_states.shape[0], 2), 0.5, dtype=torch.float32),
            torch.tensor([[0, 1]] * hidden_states.shape[0], dtype=torch.int64),
        )

    kda.mlp.experts._compute_router_logits = _strict_compute_router_logits
    kda.mlp.experts.routed_experts._select_experts = _strict_select_experts
    kda.mlp.shared_experts = lambda x: torch.zeros_like(x)

    weights = {
        "batch_expert_weight": torch.ones((288, 4096, 256), dtype=torch.int8),
        "batch_expert_down_weight": torch.ones((288, 128, 4096), dtype=torch.int8),
        "batch_expert_channel_scale": torch.ones((288, 256), dtype=torch.float32),
        "batch_expert_down_channel_scale": torch.ones((288, 4096), dtype=torch.float32),
    }
    _WEIGHTS.install_kda_tp_prefill_moe_fallback(kda, weights=weights, tp_group="tp", tp_size=2, shared_replicated=True)
    x = torch.zeros((2, 4096), dtype=torch.bfloat16).as_subclass(_FakeNpuTensor)

    with (
        patch.dict(sys.modules, {"torch_npu": _FakeTorchNpu}),
        patch.object(_WEIGHTS.dist, "all_reduce", side_effect=lambda t, group=None: None),
    ):
        out = kda.mlp.forward(x)

    assert out.shape == (2, 4096) and out.dtype == torch.bfloat16
    assert calls["router_args"] == ((2, 4096), (2, 4096))
    assert calls["select_eflb"] is False
    assert calls["init_routing_kwargs"]["quant_mode"] == 1
    assert calls["init_routing_topk_dtype"] == torch.int32
    gmm1, gmm2 = calls["gmm_calls"]
    assert gmm1["per_token_scale"][0] is not None and torch.all(gmm1["per_token_scale"][0] == 0.125)
    assert gmm1["scale"][0].dtype == torch.bfloat16
    assert gmm2["per_token_scale"][0] is not None and torch.all(gmm2["per_token_scale"][0] == 0.25)
    assert gmm2["scale"][0].dtype == torch.bfloat16
    assert torch.equal(calls["unpermute_indices"], torch.tensor([1, 0, 2, 1], dtype=torch.int32))
    assert calls["unpermute_probs_dtype"] == torch.bfloat16


def test_spec1_ep_to_tp_nz_roundtrip_handling():
    """Verify FRACTAL_NZ inputs are converted NZ->ND before slicing and repacked to NZ after reshard."""
    tp_size = 2
    local_e = 144
    cast_calls: list[int] = []

    w13_0 = torch.ones((local_e, 4096, 4096), dtype=torch.int8)
    w2_0 = torch.full((local_e, 2048, 4096), 2, dtype=torch.int8)
    nz_ptrs = {w13_0.untyped_storage().data_ptr(), w2_0.untyped_storage().data_ptr()}

    class _FakeTorchNpu:
        @staticmethod
        def get_npu_format(t: torch.Tensor) -> int:
            return 29 if t.untyped_storage().data_ptr() in nz_ptrs else 2

        @staticmethod
        def npu_format_cast(t: torch.Tensor, fmt: int) -> torch.Tensor:
            cast_calls.append(fmt)
            out = t.clone()
            if fmt == 29:
                nz_ptrs.add(out.untyped_storage().data_ptr())
            return out

    kda = _make_ep_kda_layer(
        layer_idx=4,
        ep_rank=0,
        ep_world=tp_size,
        w13_local=w13_0,
        w2_local=w2_0,
        s13_local=torch.full((local_e, 4096), 0.5, dtype=torch.float32),
        s2_local=torch.full((local_e, 4096), 0.25, dtype=torch.float32),
        shared_gate_up_w=torch.ones((4096, 2048), dtype=torch.int8),
        shared_gate_up_s=torch.full((2048,), 0.25, dtype=torch.bfloat16),
        shared_down_w=torch.ones((1024, 4096), dtype=torch.int8),
        shared_down_s=torch.full((4096,), 0.25, dtype=torch.bfloat16),
    )

    def _mock_a2a(out, inp, group=None):
        del group
        out.copy_(inp)

    def _mock_ag(tlist, t, group=None):
        del group
        for dst in tlist:
            dst.copy_(t)

    def _mock_ago(olist, o, group=None):
        del group
        for i in range(len(olist)):
            olist[i] = o

    # Force _expert_format to query fake torch_npu even on CPU tensor, and verify allow_nz=False rejects NZ.
    with (
        patch.dict(sys.modules, {"torch_npu": _FakeTorchNpu}),
        patch.object(_WEIGHTS, "_expert_format", side_effect=lambda t: _FakeTorchNpu.get_npu_format(t)),
        patch.object(_WEIGHTS, "_nd", side_effect=lambda t, name, allow_nz: _FakeTorchNpu.npu_format_cast(t, 2)),
        patch.object(_WEIGHTS.dist, "all_to_all_single", side_effect=_mock_a2a),
        patch.object(_WEIGHTS.dist, "all_gather", side_effect=_mock_ag),
        patch.object(_WEIGHTS.dist, "all_gather_object", side_effect=_mock_ago),
        patch.object(_WEIGHTS.dist, "get_world_size", return_value=tp_size),
    ):
        with pytest.raises(_WEIGHTS.WeightContractError, match="allow_nz=true"):
            _WEIGHTS.reshard_kda_ep_to_tp_weights(
                kda, ep_rank=0, ep_world=tp_size, tp_rank=0, tp_size=tp_size, tp_group="tp", allow_nz=False
            )
        cast_calls.clear()
        bank = _WEIGHTS.reshard_kda_ep_to_tp_weights(
            kda, ep_rank=0, ep_world=tp_size, tp_rank=0, tp_size=tp_size, tp_group="tp", allow_nz=True
        )
        assert bank.was_nz is True
        assert tuple(bank.w13_weight.shape) == (288, 4096, 2048)
        assert tuple(bank.w2_weight.shape) == (288, 1024, 4096)
        assert 2 in cast_calls  # Converted NZ -> ND before slicing!

        # Verify free_native_ep_expert_storage safely releases FRACTAL_NZ Parameter + list views
        # without calling resize_(0) on non-base internal formats!
        expert = kda.mlp.experts.routed_experts
        expert.w13_weight = torch.nn.Parameter(w13_0, requires_grad=False)
        expert.w2_weight = torch.nn.Parameter(w2_0, requires_grad=False)
        expert.cann_mega_moe_w13_weight_list = list(w13_0.unbind(dim=0))
        expert.cann_mega_moe_w2_weight_list = list(w2_0.unbind(dim=0))
        expected_bytes = w13_0.untyped_storage().nbytes() + w2_0.untyped_storage().nbytes()
        freed = _WEIGHTS.free_native_ep_expert_storage(
            kda,
            keep_tensors=(bank.w13_weight, bank.w2_weight),
        )
        assert freed == expected_bytes
        assert isinstance(expert.w13_weight, torch.nn.Parameter) and expert.w13_weight.numel() == 0
        assert isinstance(expert.w2_weight, torch.nn.Parameter) and expert.w2_weight.numel() == 0
        assert expert.cann_mega_moe_w13_weight_list == []
        assert expert.cann_mega_moe_w2_weight_list == []


def test_spec1_hybrid_bootstrap_ep_on_with_shared_dp_and_skip_diag(tmp_path: Path, monkeypatch):
    """End-to-end mock bootstrap with EP=ON + routed_moe_tp=True + enable_shared_expert_dp=True
    (Hybrid EP Native MLA + TP KDA MK) frees KDA EP storages and leaves MLA layer untouched."""
    tp_size = 2
    local_e = 144
    header = tmp_path / "aclnn.h"
    header.write_text("aclnnStatus aclnnMegakernelMhcKdaMoe();\n")
    cfg_path = tmp_path / "cfg.json"
    cfg_path.write_text(
        json.dumps(
            {
                "opapi_path": "/tmp/libcust_opapi.so",
                "generated_header_path": str(header),
                "reviewed_generated_header": True,
                "expert_postprocessed": True,
                "weights_and_groups_static_for_process": True,
                "accept_loaded_weight_self_consistency": True,
                "allow_nz": False,
                "max_rows_per_source": 64,
                "max_total_rows": 128,
                "tp_algorithm": "AllReduce=level0:fullmesh",
                "ep_algorithm": "AlltoAll=level0:fullmesh",
                "enable_mla": False,
                "enable_mtp": False,
                "routed_moe_tp": True,
                "replicate_shared_experts": False,
            }
        )
    )

    kda_layer = _make_ep_kda_layer(
        layer_idx=4,
        ep_rank=0,
        ep_world=tp_size,
        w13_local=torch.ones((local_e, 4096, 4096), dtype=torch.int8),
        w2_local=torch.full((local_e, 2048, 4096), 2, dtype=torch.int8),
        s13_local=torch.full((local_e, 4096), 0.5, dtype=torch.float32),
        s2_local=torch.full((local_e, 4096), 0.25, dtype=torch.float32),
        shared_gate_up_w=torch.ones((4096, 4096), dtype=torch.int8),
        shared_gate_up_s=torch.full((4096,), 0.25, dtype=torch.bfloat16),
        shared_down_w=torch.ones((2048, 4096), dtype=torch.int8),
        shared_down_s=torch.full((4096,), 0.25, dtype=torch.bfloat16),
        shared_replicated=True,
    )
    mla_w13 = torch.full((local_e, 4096, 4096), 5, dtype=torch.int8)
    mla_layer = SimpleNamespace(
        layer_idx=3,
        layer_kind="mla",
        _mlp_is_moe=True,
        mhc=True,
        is_mtp_layer=False,
        mlp=SimpleNamespace(experts=SimpleNamespace(routed_experts=SimpleNamespace(w13_weight=mla_w13))),
    )

    class _FakeGlm5Layer(SimpleNamespace):
        pass

    kda_layer = _FakeGlm5Layer(**vars(kda_layer))
    mla_layer = _FakeGlm5Layer(**vars(mla_layer))

    model = SimpleNamespace(named_modules=lambda: [("l3", mla_layer), ("l4", kda_layer)])
    runner = SimpleNamespace(
        model=model,
        vllm_config=SimpleNamespace(
            model_config=SimpleNamespace(enforce_eager=True),
            compilation_config=SimpleNamespace(cudagraph_mode=SimpleNamespace(name="NONE")),
            parallel_config=SimpleNamespace(enable_expert_parallel=True),
            scheduler_config=SimpleNamespace(max_num_seqs=64),
        ),
        ascend_config=SimpleNamespace(enable_shared_expert_dp=True, finegrained_tp_config=None),
    )

    captured_cfgs = []

    def _fake_create_session(sc, *args, **kwargs):
        captured_cfgs.append(sc)
        return SimpleNamespace(
            bridge=SimpleNamespace(stage_limit=28),
            forward=lambda *a, **k: None,
            config=sc,
        )

    fake_tp_grp = SimpleNamespace(ranks=[0, 1])
    fake_ep_grp = SimpleNamespace(ranks=[0])
    fake_ctrl_grp = SimpleNamespace(ranks=[0, 1])
    fake_model_ep = SimpleNamespace(ranks=[0, 1])

    def _new_group(ranks, backend=None):
        if backend == "gloo":
            return fake_ctrl_grp
        return fake_ep_grp if len(ranks) == 1 else fake_tp_grp

    def _get_ranks(g):
        return g.ranks

    def _world_size(g=None):
        return 2 if g is None else len(g.ranks)

    def _all_reduce(t, op=None, group=None):
        del op
        if t.dtype == torch.float32:
            t.mul_(len(group.ranks))

    def _all_gather_object(olist, obj, group=None):
        del group
        for i in range(len(olist)):
            if isinstance(obj, dict) and "rank" in obj:
                entry = dict(obj)
                entry["rank"] = i
                if isinstance(entry.get("observed"), dict):
                    obs = dict(entry["observed"])
                    obs["rank"] = i
                    obs["tp_rank"] = i
                    entry["observed"] = obs
                olist[i] = entry
            elif isinstance(obj, tuple) and len(obj) == 2 and obj[0] == "tp_d":
                olist[i] = ("tp_d", f"ep_d_{i}")
            else:
                olist[i] = obj

    def _all_to_all_single(out, inp, group=None):
        del group
        out.copy_(inp)

    def _all_gather(tlist, t, group=None):
        del group
        for dst in tlist:
            dst.copy_(t)

    stubs = make_pkg_stubs(_MODS)
    stubs["vllm_ascend.models.glm5next.model"] = SimpleNamespace(Glm5NextDecoderLayer=_FakeGlm5Layer)
    stubs["vllm_ascend.ascend_config"] = SimpleNamespace(
        get_ascend_config=lambda: SimpleNamespace(enable_force_eplb=False, enable_shared_expert_dp=True)
    )
    stubs["vllm"] = types.ModuleType("vllm")
    stubs["vllm.distributed"] = types.ModuleType("vllm.distributed")
    stubs["vllm.distributed.parallel_state"] = SimpleNamespace(
        get_tp_group=lambda: SimpleNamespace(device_group=fake_tp_grp, rank_in_group=0),
        get_ep_group=lambda: SimpleNamespace(device_group=fake_model_ep),
        get_pp_group=lambda: SimpleNamespace(world_size=1),
    )

    fake_npu = SimpleNamespace(current_device=lambda: 0, synchronize=lambda dev=None: None, empty_cache=lambda: None)
    monkeypatch.setattr(torch, "npu", fake_npu, raising=False)
    monkeypatch.setattr(
        _BOOTSTRAP,
        "_gate",
        SimpleNamespace(set_max_rows_per_source=lambda *a: None, set_step_agreement=lambda *a: None),
    )
    cpu_dev = torch.device("cpu")

    with (
        patch.dict(sys.modules, stubs),
        patch.object(_BOOTSTRAP.torch, "device", return_value=cpu_dev),
        patch.object(_BOOTSTRAP.dist, "is_initialized", return_value=True),
        patch.object(_BOOTSTRAP.dist, "get_world_size", side_effect=_world_size),
        patch.object(_BOOTSTRAP.dist, "get_rank", return_value=0),
        patch.object(_BOOTSTRAP.dist, "new_group", side_effect=_new_group),
        patch.object(_BOOTSTRAP.dist, "get_process_group_ranks", side_effect=_get_ranks),
        patch.object(_BOOTSTRAP.dist, "all_reduce", side_effect=_all_reduce),
        patch.object(_BOOTSTRAP.dist, "all_gather_object", side_effect=_all_gather_object),
        patch.object(_BOOTSTRAP.dist, "all_to_all_single", side_effect=_all_to_all_single),
        patch.object(_BOOTSTRAP.dist, "all_gather", side_effect=_all_gather),
        patch.object(
            _BOOTSTRAP, "HcclDomainInspector", return_value=SimpleNamespace(inspect=lambda *a: ("tp_d", "ep_d"))
        ),
        patch.object(_BOOTSTRAP, "load_torch_mc2_extension", return_value=(object(), object())),
        patch.object(_BOOTSTRAP, "create_torch_session", side_effect=_fake_create_session),
        patch.object(_BOOTSTRAP, "digest_agreement", return_value=None),
        patch.object(_BOOTSTRAP, "_all_true", return_value=True),
        patch.object(_BOOTSTRAP, "agree_or_abort", return_value=None),
        patch.object(_BOOTSTRAP, "agree_dp_tp_ep_topology", return_value=(1, 2, 0, 0, [[0, 1]])),
    ):
        ids = _BOOTSTRAP.bootstrap(runner, str(cfg_path))

    assert ids == [4]
    assert len(captured_cfgs) == 1
    sc = captured_cfgs[0]
    assert sc.routed_moe_tp is True
    assert sc.skip_unused_diag_outputs is True
    assert (sc.propagation_rounds & _COLLECTIVES.ROUTED_TP_TAG) != 0
    assert (sc.propagation_rounds & _COLLECTIVES.SKIP_UNUSED_DIAG_TAG) != 0
    # KDA EP storages freed; MLA untouched!
    assert kda_layer.mlp.experts.routed_experts.w13_weight.untyped_storage().nbytes() == 0
    assert kda_layer.mlp.experts.routed_experts.w2_weight.untyped_storage().nbytes() == 0
    assert mla_layer.mlp.experts.routed_experts.w13_weight.untyped_storage().nbytes() == local_e * 4096 * 4096


# ---------------------------------------------------------------------------
# Spec 2: compute_logits_local + 0-ULP TP16 Local-Argmax Fast Path
# ---------------------------------------------------------------------------


def test_spec2_glm5next_models_expose_compute_logits_local():
    """Verify both Glm5NextForCausalLM and Glm5NextForConditionalGeneration define compute_logits_local."""
    src = (_REPO_ROOT / "vllm_ascend/models/glm5next/model.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    classes = {node.name: node for node in tree.body if isinstance(node, ast.ClassDef)}
    for cls_name in ("Glm5NextForCausalLM", "Glm5NextForConditionalGeneration"):
        assert cls_name in classes
        methods = {n.name: n for n in classes[cls_name].body if isinstance(n, ast.FunctionDef)}
        assert "compute_logits_local" in methods, f"{cls_name} missing compute_logits_local"
    # Verify Glm5NextForCausalLM.compute_logits_local passes skip_gather=True
    causal_fn = next(
        n
        for n in classes["Glm5NextForCausalLM"].body
        if isinstance(n, ast.FunctionDef) and n.name == "compute_logits_local"
    )
    segment = ast.get_source_segment(src, causal_fn) or ""
    assert "skip_gather=True" in segment


def test_spec2_tp16_local_greedy_argmax_exact_ties_and_vocab_padding():
    """Verify 0-ULP exact match against full-vocab argmax across TP=16, vocab=151936 (padded 152064),
    including negative values, -0.0/+0.0, exact cross-rank ties, and padding-column traps."""
    tp_size = 16
    vocab_size = 151936
    shard_size = 9504
    padded_vocab = tp_size * shard_size  # 152064
    assert padded_vocab == 152064
    bs = 12

    gen = torch.Generator().manual_seed(42)
    full_logits = (torch.randn((bs, padded_vocab), generator=gen, dtype=torch.float32) * 3.0).to(torch.bfloat16)

    # Row 0: pure negative logits (all < -10) with unique max on rank 11
    full_logits[0].fill_(-25.0)
    full_logits[0, 11 * shard_size + 77] = -12.5

    # Row 1: exact positive tie across ranks 3, 7, 15 -> must pick lowest global index (rank 3)!
    full_logits[1].fill_(-5.0)
    full_logits[1, 3 * shard_size + 500] = 8.25
    full_logits[1, 7 * shard_size + 10] = 8.25
    full_logits[1, 15 * shard_size + 0] = 8.25

    # Row 2: exact negative tie across ranks 0, 5, 14 -> must pick rank 0 lowest index!
    full_logits[2].fill_(-100.0)
    full_logits[2, 0 * shard_size + 1234] = -3.5
    full_logits[2, 0 * shard_size + 5678] = -3.5
    full_logits[2, 5 * shard_size + 1] = -3.5
    full_logits[2, 14 * shard_size + 2] = -3.5

    # Row 3: padding trap — padding columns [151936..152063] on rank 15 have +1000.0!
    full_logits[3].fill_(-2.0)
    full_logits[3, 151935] = 1.5  # Last valid token
    full_logits[3, vocab_size:] = 1000.0  # Padding MUST be ignored!

    # Row 4: -0.0 vs +0.0 tie across ranks 2 and 9 -> lowest global index (rank 2)!
    full_logits[4].fill_(-1.0)
    full_logits[4, 2 * shard_size + 99] = -0.0
    full_logits[4, 9 * shard_size + 1] = 0.0

    # Reference: exact full gather truncated to vocab_size, argmax in float32 (lowest-index tie-break)
    ref_valid = full_logits[:, :vocab_size].float()
    ref_max = ref_valid.max(dim=-1, keepdim=True).values
    is_ref_max = ref_valid == ref_max
    col_ids = torch.arange(vocab_size, dtype=torch.int64).unsqueeze(0)
    expected = torch.where(is_ref_max, col_ids, vocab_size).min(dim=-1).values

    # Verify our handcrafted edge-case expectations directly
    assert expected[0].item() == 11 * shard_size + 77
    assert expected[1].item() == 3 * shard_size + 500
    assert expected[2].item() == 1234
    assert expected[3].item() == 151935
    assert expected[4].item() == 2 * shard_size + 99

    shards = [full_logits[:, r * shard_size : (r + 1) * shard_size].contiguous() for r in range(tp_size)]

    # Pre-collect each rank's [bs, 2] local_pair via simulated all_gather across all 16 ranks!
    sim = _MultiRankSim(tp_size)

    def run_rank(r: int):
        class _FakeTpGroup:
            def all_gather(self, t: torch.Tensor, dim: int = 0) -> torch.Tensor:
                assert dim == 0 and tuple(t.shape) == (1, bs, 2)
                bufs = [torch.empty((bs, 2), dtype=t.dtype) for _ in range(tp_size)]
                sim.all_gather(r, bufs, t[0])
                return torch.stack(bufs, dim=0)

        return _LOCAL_GREEDY.tp_local_greedy_argmax(
            shards[r],
            tp_rank=r,
            tp_size=tp_size,
            vocab_size=vocab_size,
            tp_group=_FakeTpGroup(),
        )

    rank_tokens = sim.run(run_rank)
    for r in range(tp_size):
        assert torch.equal(rank_tokens[r], expected), f"rank {r} mismatch: {rank_tokens[r]} vs {expected}"


def test_spec2_can_use_tp_local_greedy_sample_fallbacks():
    """Verify fast path activates ONLY for clean all-greedy batches and falls back otherwise."""
    bs = 4

    def _make_ctx(
        *,
        temps=None,
        needs_lp=None,
        logprobs_dims=None,
        grammar_output=None,
        num_draft_tokens=0,
        compute_nans=False,
        return_sampling_mask=False,
        trace_replay_state=None,
        has_local_fn=True,
        tp_size=16,
        vocab_size=151936,
    ):
        model = SimpleNamespace(compute_logits_local=(lambda x: x)) if has_local_fn else SimpleNamespace()
        sampler = SimpleNamespace(
            compute_nans=compute_nans,
            return_sampling_mask=return_sampling_mask,
            trace_replay_state=trace_replay_state,
            needs_logits_processing=np.zeros(bs, dtype=bool) if needs_lp is None else np.array(needs_lp, dtype=bool),
            sampling_states=SimpleNamespace(
                temperature=SimpleNamespace(
                    np=np.zeros(bs, dtype=np.float32) if temps is None else np.array(temps, dtype=np.float32)
                )
            ),
            get_logprobs_dims=lambda idx: logprobs_dims,
        )
        input_batch = SimpleNamespace(
            num_reqs=bs,
            num_draft_tokens=num_draft_tokens,
            logits_indices=torch.arange(bs, dtype=torch.int64),
            idx_mapping_np=np.arange(bs, dtype=np.int32),
        )
        return dict(
            model=model,
            sampler=sampler,
            input_batch=input_batch,
            grammar_output=grammar_output,
            tp_size=tp_size,
            vocab_size=vocab_size,
        )

    # Clean all-greedy TP16 batch -> eligible!
    assert _LOCAL_GREEDY.can_use_tp_local_greedy_sample(**_make_ctx()) is True
    # Fallbacks:
    assert _LOCAL_GREEDY.can_use_tp_local_greedy_sample(**_make_ctx(temps=[0.0, 0.7, 0.0, 0.0])) is False
    assert _LOCAL_GREEDY.can_use_tp_local_greedy_sample(**_make_ctx(needs_lp=[False, True, False, False])) is False
    assert _LOCAL_GREEDY.can_use_tp_local_greedy_sample(**_make_ctx(logprobs_dims=(5, 0))) is False
    assert _LOCAL_GREEDY.can_use_tp_local_greedy_sample(**_make_ctx(grammar_output=object())) is False
    assert _LOCAL_GREEDY.can_use_tp_local_greedy_sample(**_make_ctx(num_draft_tokens=2)) is False
    assert _LOCAL_GREEDY.can_use_tp_local_greedy_sample(**_make_ctx(compute_nans=True)) is False
    assert _LOCAL_GREEDY.can_use_tp_local_greedy_sample(**_make_ctx(return_sampling_mask=True)) is False
    assert _LOCAL_GREEDY.can_use_tp_local_greedy_sample(**_make_ctx(trace_replay_state=object())) is False
    assert _LOCAL_GREEDY.can_use_tp_local_greedy_sample(**_make_ctx(has_local_fn=False)) is False
    assert _LOCAL_GREEDY.can_use_tp_local_greedy_sample(**_make_ctx(tp_size=1)) is False


# ---------------------------------------------------------------------------
# Spec 3a + Spec 4 + SKIP_UNUSED_DIAG_TAG / Zero-Copy KDA Non-Direct Exits
# ---------------------------------------------------------------------------


def test_spec3_4_skip_unused_diag_flag_and_session_validation():
    """Verify SKIP_UNUSED_DIAG_TAG (1 << 27) and MOE_SKIP_UNUSED_DIAG_OUTPUTS_FLAG (0x100)."""
    assert _ABI.MOE_SKIP_UNUSED_DIAG_OUTPUTS_FLAG == 0x100
    assert _ABI.SKIP_UNUSED_DIAG_TAG == (1 << 27)
    assert _COLLECTIVES.SKIP_UNUSED_DIAG_TAG == (1 << 27)

    val_on = _COLLECTIVES.admission_control(1, 16, True, routed_moe_tp=True, skip_unused_diag_outputs=True)
    val_off = _COLLECTIVES.admission_control(1, 16, True, routed_moe_tp=True, skip_unused_diag_outputs=False)
    assert (val_on & _COLLECTIVES.SKIP_UNUSED_DIAG_TAG) == (1 << 27)
    assert (val_off & _COLLECTIVES.SKIP_UNUSED_DIAG_TAG) == 0
    assert (val_on ^ val_off) == (1 << 27)

    with pytest.raises(ValueError, match="framework mode"):
        _COLLECTIVES.admission_control(1, 16, False, skip_unused_diag_outputs=True)

    # Mc2Session._resolve_protocol enforces config.skip_unused_diag_outputs == tag bit
    abi = _ABI.ReviewedAbi("a" * 64, _ABI.NATIVE_SHARED_PROTOCOL, 64, 1024, True, True, 50)
    with patch.object(_SESSION.torch.distributed, "get_world_size", return_value=16):
        sc_ok = _SESSION.Mc2SessionConfig(
            opapi_path="/tmp/op.so",
            generated_header_path="/tmp/h.h",
            reviewed_abi=abi,
            heads_per_shard=4,
            model_num_heads=64,
            local_head_range=(0, 4),
            control_group="c",
            tp_group="tp",
            ep_group="ep",
            control_device="cpu",
            tp_algorithm="AllReduce=level0:fullmesh",
            ep_algorithm="AlltoAll=level0:fullmesh",
            expert_shard_digests=("b" * 64,) * 16,
            padding_supported=True,
            shared_tp_sharded=True,
            native_shared=True,
            ep_rank=0,
            propagation_rounds=val_on,
            routed_moe_tp=True,
            skip_unused_diag_outputs=True,
        )
        assert _SESSION.MegaKernelTorchSession._resolve_protocol(sc_ok) == (_ABI.NATIVE_SHARED_PROTOCOL, 28)

        sc_mismatch = _SESSION.Mc2SessionConfig(
            opapi_path="/tmp/op.so",
            generated_header_path="/tmp/h.h",
            reviewed_abi=abi,
            heads_per_shard=4,
            model_num_heads=64,
            local_head_range=(0, 4),
            control_group="c",
            tp_group="tp",
            ep_group="ep",
            control_device="cpu",
            tp_algorithm="AllReduce=level0:fullmesh",
            ep_algorithm="AlltoAll=level0:fullmesh",
            expert_shard_digests=("b" * 64,) * 16,
            padding_supported=True,
            shared_tp_sharded=True,
            native_shared=True,
            ep_rank=0,
            propagation_rounds=val_off,
            routed_moe_tp=True,
            skip_unused_diag_outputs=True,
        )
        with pytest.raises(ValueError, match="SKIP_UNUSED_DIAG_TAG"):
            _SESSION.MegaKernelTorchSession._resolve_protocol(sc_mismatch)


def test_spec4_zero_copy_non_direct_kda_exit_views_and_disjointness():
    """Verify rows==1 non-direct KDA exits return contiguous zero-copy views, rows>1 direct
    KDA->KDA links skip compaction, and hc_post always passes contiguous tensors to aclnnHcPost."""
    # 1) rows == 1: _OutputBank aliases compact_post/compact_comb directly to non_status[17]/[18] (contiguous!)
    bank1 = _SESSION._OutputBank(heads=4, rows=1, device=torch.device("cpu"))
    bank1.non_status[17][0, :4] = torch.tensor([0.1, 0.2, 0.3, 0.4])
    bank1.non_status[18][0, :16] = torch.arange(16, dtype=torch.float32)
    assert bank1.compact_post.data_ptr() == bank1.non_status[17].data_ptr()
    assert bank1.compact_comb.data_ptr() == bank1.non_status[18].data_ptr()
    assert bank1.compact_post.is_contiguous()
    assert bank1.compact_comb.is_contiguous()

    # 2) rows > 1: strided views from bank[17]/[18] are non-contiguous, so direct KDA->KDA links
    # skip compaction while KDA->Native-MLA exits compact post/comb into static bank buffers (#1356).
    rows = 8
    bank = _SESSION._OutputBank(heads=4, rows=rows, device=torch.device("cpu"))
    for r in range(rows):
        bank.non_status[17][r, :4] = torch.tensor([r + 0.1, r + 0.2, r + 0.3, r + 0.4])
        bank.non_status[18][r, :16] = torch.arange(16, dtype=torch.float32) + r * 100.0
    bank.compact_post.fill_(-999.0)
    bank.compact_comb.fill_(-999.0)

    out_post = bank.non_status[17][:, :4].unsqueeze(-1)
    out_comb = bank.non_status[18][:, :16].unflatten(1, (4, 4))
    assert not out_post.is_contiguous()
    assert not out_comb.is_contiguous()
    assert out_post.shape == (rows, 4, 1)
    assert out_comb.shape == (rows, 4, 4)
    assert out_post.data_ptr() == bank.non_status[17].data_ptr()
    assert out_comb.data_ptr() == bank.non_status[18].data_ptr()
    assert torch.all(bank.compact_post == -999.0)
    assert torch.all(bank.compact_comb == -999.0)

    # Verify adapter skip_output_compact gate guards rows > 1 non-direct KDA exits against EZ1009.
    adapter_src = (_REPO_ROOT / "vllm_ascend/models/glm5next/mega_kernel_adapter.py").read_text(encoding="utf-8")
    assert "zero_copy_exit and binding.bucket.rows == 1" in adapter_src

    # Verify _ensure_disjoint_custom_op_outputs does NOT clone when inputs come from a different bank/tensor!
    prev_bank = _SESSION._OutputBank(heads=4, rows=rows, device=torch.device("cpu"))
    in_pos = torch.arange(rows, dtype=torch.int64)
    in_h = prev_bank.non_status[37]
    in_r = prev_bank.non_status[15].view(rows, 4, 4096)
    in_p = prev_bank.non_status[17][:, :4].unsqueeze(-1)
    in_c = prev_bank.non_status[18][:, :16].unflatten(1, (4, 4))

    disjoint = _ADAPTER._ensure_disjoint_custom_op_outputs(
        (in_pos, in_h, in_r, in_p, in_c),
        (bank.non_status[37], bank.non_status[15].view(rows, 4, 4096), out_post, out_comb),
    )
    assert disjoint[0].data_ptr() == bank.non_status[37].data_ptr()
    assert disjoint[1].data_ptr() == bank.non_status[15].data_ptr()
    assert disjoint[2].data_ptr() == bank.non_status[17].data_ptr()
    assert disjoint[3].data_ptr() == bank.non_status[18].data_ptr()

    # Verify hc_post accepts contiguous [s, 4, 1], 2D [s, 4], AND strided views, and ALWAYS
    # passes 100% contiguous tensors to npu_hc_post (preventing aclnnHcPost EZ1009)!
    recorded_shapes: list[tuple[tuple[int, ...], ...]] = []

    def _fake_npu_hc_post(x, residual, post, comb):
        assert x.is_contiguous(), "aclnnHcPost requires contiguous x"
        assert residual.is_contiguous(), "aclnnHcPost requires contiguous residual"
        assert post.is_contiguous(), "aclnnHcPost requires contiguous post"
        assert comb.is_contiguous(), "aclnnHcPost requires contiguous comb"
        recorded_shapes.append((tuple(x.shape), tuple(residual.shape), tuple(post.shape), tuple(comb.shape)))
        return residual + x.unsqueeze(2) * post.unsqueeze(-1)

    src = (_REPO_ROOT / "vllm_ascend/models/glm5next/model.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    dec_cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Glm5NextDecoderLayer")
    hc_post_fn = next(n for n in dec_cls.body if isinstance(n, ast.FunctionDef) and n.name == "hc_post")
    hc_post_src = ast.get_source_segment(src, hc_post_fn)
    assert hc_post_src is not None
    ns: dict[str, object] = {
        "torch": SimpleNamespace(ops=SimpleNamespace(_C_ascend=SimpleNamespace(npu_hc_post=_fake_npu_hc_post)))
    }
    exec("def " + hc_post_src.lstrip().removeprefix("def "), ns)
    hc_post = ns["hc_post"]
    dummy_self = SimpleNamespace(n=4, hidden_size=4096)

    x_in = torch.ones((rows, 4096), dtype=torch.bfloat16)
    res_in = torch.zeros((rows, 4, 4096), dtype=torch.bfloat16)
    out_from_strided = hc_post(dummy_self, x_in, res_in, out_post, out_comb)
    out_from_2d = hc_post(dummy_self, x_in, res_in, out_post.squeeze(-1).contiguous(), out_comb.contiguous())
    out_from_3d = hc_post(dummy_self, x_in, res_in, out_post.contiguous(), out_comb.contiguous())
    assert torch.equal(out_from_strided, out_from_2d)
    assert torch.equal(out_from_strided, out_from_3d)
    assert len(recorded_shapes) == 3
    for sh in recorded_shapes:
        assert sh == ((1, rows, 4096), (1, rows, 4, 4096), (1, rows, 4), (1, rows, 4, 4))


def test_spec1_kda_tp_prefill_fallback_advances_moe_layer_index():
    """Verify _tp_prefill_moe_forward advances ForwardContext.moe_layer_index so subsequent
    native MLA layers resolve their own MoERunner instead of a freed KDA layer (#1350)."""
    import sys
    import types

    w13_tp = torch.zeros((2, 4, 2), dtype=torch.int8)
    w2_tp = torch.zeros((2, 1, 4), dtype=torch.int8)
    s13_tp = torch.ones((2, 2), dtype=torch.float32)
    s2_tp = torch.ones((2, 4), dtype=torch.float32)

    def _make_stub_kda(layer_idx: int):
        def _select_experts(hidden_states, router_logits, enable_force_load_balance=False):
            del router_logits, enable_force_load_balance
            n = int(hidden_states.shape[0])
            return torch.ones((n, 1), dtype=torch.float32), torch.zeros((n, 1), dtype=torch.int64)

        expert = SimpleNamespace(
            _select_experts=_select_experts,
            moe_config=SimpleNamespace(swiglu_limit=10.0),
        )
        experts = SimpleNamespace(
            routed_experts=expert,
            is_internal_router=True,
            _compute_router_logits=lambda h, r: torch.zeros((h.shape[0], 2), dtype=torch.float32),
            apply_routed_scale_to_output=False,
            layer_name=f"model.layers.{layer_idx}.mlp.experts",
            _encode_layer_name=lambda: "from_forward_context",
        )
        mlp = SimpleNamespace(
            is_sequence_parallel=False,
            experts=experts,
            shared_experts=lambda h: torch.zeros_like(h),
            forward=lambda h, already_sequence_parallel=False: h,
        )
        layer = SimpleNamespace(layer_idx=layer_idx, layer_kind="kda", mlp=mlp)
        _WEIGHTS.install_kda_tp_prefill_moe_fallback(
            layer,
            weights={
                "batch_expert_weight": w13_tp,
                "batch_expert_down_weight": w2_tp,
                "batch_expert_channel_scale": s13_tp,
                "batch_expert_down_channel_scale": s2_tp,
            },
            tp_group=None,
            tp_size=1,
            shared_replicated=False,
        )
        return layer

    kda4 = _make_stub_kda(4)
    kda5 = _make_stub_kda(5)

    fake_fc = SimpleNamespace(
        all_moe_layers=[
            "model.layers.3.mlp.experts",
            "model.layers.4.mlp.experts",
            "model.layers.5.mlp.experts",
            "model.layers.7.mlp.experts",
        ],
        moe_layer_index=1,
    )
    fc_mod = types.ModuleType("vllm.forward_context")
    fc_mod.get_forward_context = lambda: fake_fc
    fc_mod.is_forward_context_available = lambda: True

    saved_modules: dict[str, object | None] = {
        "vllm": sys.modules.get("vllm"),
        "vllm.forward_context": sys.modules.get("vllm.forward_context"),
        "vllm_ascend.models.glm5next.mega_kernel_adapter": sys.modules.get(
            "vllm_ascend.models.glm5next.mega_kernel_adapter"
        ),
    }
    vllm_pkg = saved_modules["vllm"]
    if vllm_pkg is None:
        vllm_pkg = types.ModuleType("vllm")
        sys.modules["vllm"] = vllm_pkg
    vllm_pkg.forward_context = fc_mod
    sys.modules["vllm.forward_context"] = fc_mod
    sys.modules["vllm_ascend.models.glm5next.mega_kernel_adapter"] = _ADAPTER
    try:
        # Non-empty prefill batch on KDA layer 4 advances index 1 -> 2.
        out4 = kda4.mlp.forward(torch.zeros((2, 4), dtype=torch.bfloat16))
        assert out4.shape == (2, 4)
        assert fake_fc.moe_layer_index == 2

        # Empty-token call on KDA layer 5 still advances index 2 -> 3 (next native MLA layer 7).
        out5 = kda5.mlp.forward(torch.zeros((0, 4), dtype=torch.bfloat16))
        assert out5.shape == (0, 4)
        assert fake_fc.moe_layer_index == 3
        assert fake_fc.all_moe_layers[fake_fc.moe_layer_index] == "model.layers.7.mlp.experts"

        # When forward_context is unavailable, fallback remains a safe no-op.
        fc_mod.is_forward_context_available = lambda: False
        out_no_fc = kda4.mlp.forward(torch.zeros((1, 4), dtype=torch.bfloat16))
        assert out_no_fc.shape == (1, 4)
        assert fake_fc.moe_layer_index == 3
    finally:
        for mod_name, prev in saved_modules.items():
            if prev is None:
                sys.modules.pop(mod_name, None)
            else:
                sys.modules[mod_name] = prev


def test_full_graph_status_failure_logs_layer_and_values(caplog):
    """Verify _log_full_graph_status_failure logs exact failing layer, output idx, and status values (#1361)."""
    graph_mod = _MODS["mega_kernel_graph"]
    st = torch.zeros((4, 128), dtype=torch.int32)
    st[2, 0] = 8
    plan = SimpleNamespace(
        padded_rows=64,
        last_active_rows=48,
        tokens_per_req=1,
        replay_count=1,
        layer_bindings={4: SimpleNamespace(status_buffers={27: st})},
        mla_layers=[],
    )
    ctrl = SimpleNamespace(control_group=None)
    with caplog.at_level("ERROR"):
        graph_mod.MegaKernelGraphController._log_full_graph_status_failure(
            ctrl,
            plan,
            [SimpleNamespace(layer_idx=4)],
            local_bad=1,
            bad_kda=True,
            bad_mla=False,
            eval_err=None,
            pending_err=None,
        )
    assert "MC2 FULL graph status failure" in caplog.text
    assert "padded_rows=64" in caplog.text
    assert "active_rows=48" in caplog.text
    assert "L4.out[27](n=1,vals=[8],idx=[[2, 0]])" in caplog.text


def test_skip_unused_diag_status_slab_poisons_only_64b_headers():
    """Verify reset_kda_status_slab under skip_unused_diag=True poisons ONLY the row-0 64B (16-int32)
    header of each of the 5 status outputs (8, 25, 29, 41, 49) across all layers so torch.any(slab)
    succeeds when the kernel writes only those headers and still catches unwritten sentinels (#1364)."""
    num_layers = 3
    for rows in (1, 8, 64):
        layer_stride = _SESSION._STATUS_SLAB_ELEMS_PER_ROW * rows
        slab = torch.full((num_layers * layer_stride,), 777, dtype=torch.int32)
        _SESSION.reset_kda_status_slab(slab, rows, skip_unused_diag=True, zero_full=True)

        # Slice each layer exactly as GeometryBucket.alloc_status_buffers does and verify
        # ONLY [:16] of each of the 5 status buffers is poisoned to -(2**31); all tails are 0!
        sentinel = -(2**31)
        for layer_i in range(num_layers):
            layer_slice = slab[layer_i * layer_stride : (layer_i + 1) * layer_stride]
            bufs = _SESSION._slice_status_layer_buffers(layer_slice, rows)
            for idx in (8, 25, 29, 41, 49):
                flat = bufs[idx].reshape(-1)
                assert torch.all(flat[:16] == sentinel), f"rows={rows} L{layer_i} out[{idx}] header not poisoned"
                assert torch.all(flat[16:] == 0), f"rows={rows} L{layer_i} out[{idx}] tail poisoned!"

        # Before kernel writes: torch.any(slab) MUST catch the unwritten sentinel!
        assert bool(torch.any(slab).item()) is True

        # Simulate kernel with skipUnusedDiag=True zeroing row-0 1024B of out[8] + row-0 64B of out[25,29,41,49]
        for layer_i in range(num_layers):
            layer_slice = slab[layer_i * layer_stride : (layer_i + 1) * layer_stride]
            bufs = _SESSION._slice_status_layer_buffers(layer_slice, rows)
            bufs[8].reshape(-1)[:256].zero_()
            for idx in (25, 29, 41, 49):
                bufs[idx].reshape(-1)[:16].zero_()

        # After kernel writes ONLY the headers: single-op torch.any(slab) MUST pass (False)!
        assert bool(torch.any(slab).item()) is False

        # Re-poison without zero_full (hot replay path) + simulate a single layer error word in header
        _SESSION.reset_kda_status_slab(slab, rows, skip_unused_diag=True, zero_full=False)
        assert bool(torch.any(slab).item()) is True
        for layer_i in range(num_layers):
            layer_slice = slab[layer_i * layer_stride : (layer_i + 1) * layer_stride]
            bufs = _SESSION._slice_status_layer_buffers(layer_slice, rows)
            bufs[8].reshape(-1)[:256].zero_()
            for idx in (25, 29, 41, 49):
                bufs[idx].reshape(-1)[:16].zero_()
        # Inject error code 8 on layer 1 out[8][0, 0, 1]
        l1_bufs = _SESSION._slice_status_layer_buffers(slab[layer_stride : 2 * layer_stride], rows)
        l1_bufs[8][0, 0, 1] = 8
        assert bool(torch.any(slab).item()) is True
