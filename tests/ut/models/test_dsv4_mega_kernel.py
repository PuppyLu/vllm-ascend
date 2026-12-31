# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Comprehensive CPU unit tests for DeepSeek-V4 / V4.1-Flash LightningDeepSeekMlaMoe adapter."""

from __future__ import annotations

import importlib.util
import sys
import types
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

_REPO_ROOT = Path(__file__).resolve().parents[3]


def _ensure_dsv4_package_importable() -> None:
    """Allow direct CPU unit testing of vllm_ascend.models.deepseek_v4 without full vllm installed."""
    vllm_mod = sys.modules.get("vllm")
    has_real_vllm = (
        getattr(vllm_mod, "__file__", None) is not None
        if vllm_mod is not None
        else importlib.util.find_spec("vllm") is not None
    )
    if has_real_vllm:
        return
    for pkg, pkg_dir in (
        ("vllm_ascend", _REPO_ROOT / "vllm_ascend"),
        ("vllm_ascend.models", _REPO_ROOT / "vllm_ascend" / "models"),
        ("vllm_ascend.models.deepseek_v4", _REPO_ROOT / "vllm_ascend" / "models" / "deepseek_v4"),
    ):
        if pkg not in sys.modules:
            mod = types.ModuleType(pkg)
            mod.__path__ = [str(pkg_dir)]  # type: ignore[attr-defined]
            sys.modules[pkg] = mod
    sys.modules["vllm_ascend"].models = sys.modules["vllm_ascend.models"]  # type: ignore[attr-defined]
    sys.modules["vllm_ascend.models"].deepseek_v4 = sys.modules["vllm_ascend.models.deepseek_v4"]  # type: ignore[attr-defined]


_ensure_dsv4_package_importable()

from vllm_ascend.models.deepseek_v4.mega_kernel_abi import (  # noqa: E402
    DEEPSEEK_V4_PROFILE,
    DEEPSEEK_V41_FLASH_PROFILE,
    DSV4_FLOAT_ATTR_NAMES,
    DSV4_INPUT_NAMES,
    DSV4_INT_ATTR_NAMES,
    DSV4_MC2_STRING_ATTR_NAMES,
    DSV4_OUTPUT_NAMES,
    DSV4_TILING_KEY_COMPACT_T1,
    DSV4_TILING_KEY_GENERAL,
    DSV4_TILING_KEY_MTP_TBATCH,
    DeepSeekV4LayerAttrs,
    aligned_empty,
    decode_dsv4_status,
    dsv4_local_dims,
    make_dummy_topk_indices_out,
    pack_dsv4_inputs,
    pack_dsv4_outputs,
    resolve_dsv4_profile,
    stage_pad_partial_metadata,
    validate_dsv4_tp_world_size,
)
from vllm_ascend.models.deepseek_v4.mega_kernel_adapter import (  # noqa: E402
    DeepSeekV4UnsupportedDecode,
)
from vllm_ascend.models.deepseek_v4.mega_kernel_bootstrap import (  # noqa: E402
    DSV4_FALLBACK_SYMBOL_PAIR,
    DSV4_PRIMARY_SYMBOL_PAIR,
    DeepSeekV4TopologyConfig,
    bootstrap_dsv4_lightning_kernel,
    check_async_scheduling_guard,
    probe_dsv4_opapi_library,
    validate_dsv4_topology,
)
from vllm_ascend.models.deepseek_v4.mega_kernel_weights import (  # noqa: E402
    DeepSeekV4WeightContractError,
    extract_dsv4_layer_weights,
    is_fractal_nz,
    reuse_or_align_dsv4_weights,
)


def _make_mock_dsv4_layer(
    layer_idx: int,
    *,
    tp_world_size: int = 2,
    ep_world_size: int = 1,
    moe_mode: int = 1,
    enable_mhc: int = 1,
    hc_mult: int = 4,
    enable_indexer: int = 1,
    exp_int8: bool = True,
    proj_int8: bool = True,
    idx_int8: bool = True,
    fused_qkv_a: bool = True,
    use_kv_b_proj: bool = False,
    fused_shared: bool = True,
    routed_nz: bool = False,
    with_attn_sink: bool = True,
    with_router_bias: bool = True,
    hidden_size: int = 256,
    num_heads: int = 16,
    q_lora_rank: int = 64,
    kv_lora_rank: int = 64,
    qk_nope_head_dim: int = 32,
    qk_rope_head_dim: int = 16,
    v_head_dim: int = 32,
    index_n_heads: int = 8,
    index_head_dim: int = 32,
    num_routed_experts: int = 32,
    shared_inter_size: int = 64,
    moe_inter_size: int = 64,
) -> SimpleNamespace:
    dims = dsv4_local_dims(
        tp_world_size,
        ep_world_size=ep_world_size,
        moe_mode=moe_mode,
        num_heads=num_heads,
        q_lora_rank=q_lora_rank,
        kv_lora_rank=kv_lora_rank,
        qk_rope_head_dim=qk_rope_head_dim,
        num_routed_experts=num_routed_experts,
        shared_inter_size=shared_inter_size,
        moe_inter_size=moe_inter_size,
        enable_mhc=enable_mhc,
        hc_mult=hc_mult,
    )

    def _linear(out_features: int, in_features: int, is_int8: bool, scale_dtype: torch.dtype = torch.float32):
        if is_int8:
            return SimpleNamespace(
                weight=torch.randint(-4, 5, (out_features, in_features), dtype=torch.int8),
                weight_scale=torch.ones((out_features,), dtype=scale_dtype) * 0.01,
            )
        return SimpleNamespace(weight=torch.randn((out_features, in_features), dtype=torch.bfloat16) * 0.02)

    attn_kwargs: dict[str, Any] = {
        "q_a_layernorm": SimpleNamespace(weight=torch.ones((q_lora_rank,), dtype=torch.bfloat16)),
        "kv_a_layernorm": SimpleNamespace(weight=torch.ones((kv_lora_rank,), dtype=torch.bfloat16)),
        "q_b_proj": _linear(dims.num_local_heads * (qk_nope_head_dim + qk_rope_head_dim), q_lora_rank, proj_int8),
        "o_proj": _linear(hidden_size, dims.num_local_heads * v_head_dim, proj_int8),
        "attn_sink": torch.zeros((dims.num_local_heads,), dtype=torch.float32) if with_attn_sink else None,
    }
    if fused_qkv_a:
        attn_kwargs["qkv_a_proj"] = _linear(dims.qkv_a_out_dim, hidden_size, proj_int8)
    else:
        attn_kwargs["wq_a"] = _linear(q_lora_rank, hidden_size, proj_int8)
        attn_kwargs["kv_a_proj_with_mqa"] = _linear(kv_lora_rank + qk_rope_head_dim, hidden_size, proj_int8)

    if use_kv_b_proj:
        attn_kwargs["kv_b_proj"] = SimpleNamespace(
            weight=torch.randn(
                (dims.num_local_heads * (qk_nope_head_dim + v_head_dim), kv_lora_rank), dtype=torch.bfloat16
            )
            * 0.02
        )
    else:
        attn_kwargs["w_uk"] = (
            torch.randn((dims.num_local_heads, qk_nope_head_dim, kv_lora_rank), dtype=torch.bfloat16) * 0.02
        )
        attn_kwargs["w_uv"] = torch.randn((dims.num_local_heads, kv_lora_rank, v_head_dim), dtype=torch.bfloat16) * 0.02

    if enable_indexer == 1:
        attn_kwargs["indexer"] = SimpleNamespace(
            wq_b=_linear(index_n_heads * index_head_dim, q_lora_rank, idx_int8),
            wk=SimpleNamespace(weight=torch.randn((index_head_dim, hidden_size), dtype=torch.bfloat16) * 0.02),
            k_norm=SimpleNamespace(weight=torch.ones((index_head_dim,), dtype=torch.float32)),
            weights_proj=SimpleNamespace(weight=torch.randn((index_n_heads, hidden_size), dtype=torch.bfloat16) * 0.02),
        )
    else:
        attn_kwargs["indexer"] = None

    if fused_shared:
        shared = SimpleNamespace(
            gate_up_proj=_linear(2 * dims.shared_inter_local, hidden_size, exp_int8),
            down_proj=_linear(hidden_size, dims.shared_inter_local, exp_int8),
        )
    else:
        shared = SimpleNamespace(
            gate_proj=_linear(dims.shared_inter_local, hidden_size, exp_int8),
            up_proj=_linear(dims.shared_inter_local, hidden_size, exp_int8),
            down_proj=_linear(hidden_size, dims.shared_inter_local, exp_int8),
        )

    if exp_int8:
        w13 = torch.randint(-4, 5, (dims.num_local_experts, 2 * dims.moe_inter_local, hidden_size), dtype=torch.int8)
        w2 = torch.randint(-4, 5, (dims.num_local_experts, hidden_size, dims.moe_inter_local), dtype=torch.int8)
        w13_scale = torch.ones((dims.num_local_experts, 2 * dims.moe_inter_local), dtype=torch.float32) * 0.01
        w2_scale = torch.ones((dims.num_local_experts, hidden_size), dtype=torch.float32) * 0.01
    else:
        w13 = torch.randn((dims.num_local_experts, 2 * dims.moe_inter_local, hidden_size), dtype=torch.bfloat16) * 0.02
        w2 = torch.randn((dims.num_local_experts, hidden_size, dims.moe_inter_local), dtype=torch.bfloat16) * 0.02
        w13_scale = None
        w2_scale = None

    if routed_nz:
        w13._dsv4_npu_format_override = 29  # type: ignore[attr-defined]
        w2._dsv4_npu_format_override = 29  # type: ignore[attr-defined]

    routed_mod = SimpleNamespace(
        w13_weight=w13,
        w13_weight_scale=w13_scale,
        w2_weight=w2,
        w2_weight_scale=w2_scale,
    )
    mlp = SimpleNamespace(
        gate=SimpleNamespace(
            weight=torch.randn((num_routed_experts, hidden_size), dtype=torch.bfloat16) * 0.02,
            e_score_correction_bias=torch.zeros((num_routed_experts,), dtype=torch.float32)
            if with_router_bias
            else None,
        ),
        shared_experts=shared,
        experts=SimpleNamespace(routed_experts=routed_mod),
    )

    layer_kwargs: dict[str, Any] = {
        "layer_idx": layer_idx,
        "input_layernorm": SimpleNamespace(weight=torch.ones((hidden_size,), dtype=torch.bfloat16)),
        "post_attention_layernorm": SimpleNamespace(weight=torch.ones((hidden_size,), dtype=torch.bfloat16)),
        "self_attn": SimpleNamespace(**attn_kwargs),
        "mlp": mlp,
    }
    if enable_mhc == 1:
        mix_hc = (2 + hc_mult) * hc_mult
        hc_dim = hc_mult * hidden_size
        layer_kwargs.update(
            {
                "hc_attn_fn": torch.randn((mix_hc, hc_dim), dtype=torch.float32) * 0.01,
                "hc_attn_scale": torch.ones((3,), dtype=torch.float32),
                "hc_attn_base": torch.zeros((mix_hc,), dtype=torch.float32),
                "hc_ffn_fn": torch.randn((mix_hc, hc_dim), dtype=torch.float32) * 0.01,
                "hc_ffn_scale": torch.ones((3,), dtype=torch.float32),
                "hc_ffn_base": torch.zeros((mix_hc,), dtype=torch.float32),
            }
        )
    return SimpleNamespace(**layer_kwargs)


class _MockPreparedExecutor:
    def __init__(self, ext: _MockDsv4Ext, inputs, outputs, int_attrs, float_attrs, groups, workspace):
        self._ext = ext
        self._inputs = inputs
        self._outputs = outputs
        self._int_attrs = int_attrs
        self._float_attrs = float_attrs
        self._groups = groups
        self._workspace = workspace if workspace is not None else aligned_empty((1024,), torch.uint8, inputs[0].device)
        self.run_count = 0
        self.closed = False

    def run(self) -> None:
        assert not self.closed
        self.run_count += 1
        self._ext.lightning_deepseek_mla_moe_out(
            self._inputs,
            self._outputs,
            self._int_attrs,
            self._float_attrs,
            *self._groups,
            "",
        )

    def close(self) -> None:
        self.closed = True

    def workspace(self) -> torch.Tensor:
        return self._workspace

    def workspace_size(self) -> int:
        return int(self._workspace.numel())


class _MockDsv4Ext:
    def __init__(self, *, repeatable: bool = True, inject_status_code: int = 0) -> None:
        self._repeatable = repeatable
        self.inject_status_code = inject_status_code
        self.calls: list[dict[str, Any]] = []
        self.prepared: list[_MockPreparedExecutor] = []

    def supports_repeatable_executor(self) -> bool:
        return self._repeatable

    def lightning_deepseek_mla_moe_out(
        self,
        inputs: list[torch.Tensor | None],
        outputs: list[torch.Tensor],
        int_attrs: list[int],
        float_attrs: list[float],
        tp_group: str,
        ep_group: str,
        tp_algorithm: str,
        ep_algorithm: str,
        opapi_path: str = "",
    ) -> list[torch.Tensor]:
        assert len(inputs) == len(DSV4_INPUT_NAMES)
        assert len(outputs) == len(DSV4_OUTPUT_NAMES)
        assert len(int_attrs) == len(DSV4_INT_ATTR_NAMES)
        assert len(float_attrs) == len(DSV4_FLOAT_ATTR_NAMES)

        x = inputs[0]
        row_valid = inputs[1]
        assert x is not None
        y, topk_out, route_ids, route_weights, status_out = outputs
        y.copy_(x)
        if row_valid is not None:
            inactive = row_valid == 0
            if inactive.any():
                y[inactive] = 0
                route_ids[inactive] = 0
                route_weights[inactive] = 0.0
                if topk_out.ndim == 2:
                    topk_out[inactive] = -1
            active_rows = int((row_valid != 0).sum().item())
        else:
            active_rows = int(x.shape[0])

        if active_rows > 0:
            y[:active_rows].add_(1.0)
            route_ids[:active_rows].fill_(3)
            route_weights[:active_rows].fill_(0.25)
            if topk_out.ndim == 2:
                topk_out[:active_rows].fill_(7)

        status_out[0] = self.inject_status_code
        status_out[1] = active_rows
        status_out[2] = int_attrs[18]  # router_num_groups
        status_out[3] = int_attrs[25]  # tp_rank

        self.calls.append(
            {
                "inputs": inputs,
                "outputs": outputs,
                "int_attrs": list(int_attrs),
                "float_attrs": list(float_attrs),
                "groups": (tp_group, ep_group, tp_algorithm, ep_algorithm),
                "opapi_path": opapi_path,
            }
        )
        return outputs

    def prepare_lightning_deepseek_mla_moe(
        self,
        inputs: list[torch.Tensor | None],
        outputs: list[torch.Tensor],
        int_attrs: list[int],
        float_attrs: list[float],
        tp_group: str,
        ep_group: str,
        tp_algorithm: str,
        ep_algorithm: str,
        workspace: torch.Tensor | None = None,
        opapi_path: str = "",
    ) -> _MockPreparedExecutor:
        del opapi_path
        exec_obj = _MockPreparedExecutor(
            self,
            inputs,
            outputs,
            list(int_attrs),
            list(float_attrs),
            (tp_group, ep_group, tp_algorithm, ep_algorithm),
            workspace,
        )
        self.prepared.append(exec_obj)
        return exec_obj


def test_abi_parity_with_opdef_and_profiles() -> None:
    """Verify exact 45-in / 5-out / 39-attr ABI parity with LightningDeepSeekMlaMoe OpDef."""
    assert len(DSV4_INPUT_NAMES) == 45
    assert len(DSV4_OUTPUT_NAMES) == 5
    assert len(DSV4_INT_ATTR_NAMES) == 28
    assert len(DSV4_FLOAT_ATTR_NAMES) == 7
    assert len(DSV4_MC2_STRING_ATTR_NAMES) == 4

    # Cross-check verbatim against the OpDef generator if sibling ops worktree is present.
    gen_path = (
        _REPO_ROOT.parent
        / "wt-dsv4-ops"
        / "lightning-kernel"
        / "deepseek"
        / "lightning_deepseek_mla_moe"
        / "op_host"
        / "gen_lightning_deepseek_mla_moe_def.py"
    )
    if gen_path.is_file():
        spec = importlib.util.spec_from_file_location("gen_dsv4_opdef", gen_path)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        opdef_inputs = tuple(name for kind, name, *_ in mod.TENSOR_SPECS if kind == "Input")
        opdef_outputs = tuple(name for kind, name, *_ in mod.TENSOR_SPECS if kind == "Output")
        opdef_attrs = tuple(name for name, *_ in mod.ATTR_SPECS)
        assert opdef_inputs == DSV4_INPUT_NAMES
        assert opdef_outputs == DSV4_OUTPUT_NAMES
        assert opdef_attrs == DSV4_INT_ATTR_NAMES + DSV4_FLOAT_ATTR_NAMES + DSV4_MC2_STRING_ATTR_NAMES

    # Verify both DeepSeek-V4 and DeepSeek-V4.1-Flash canonical profiles.
    v4 = resolve_dsv4_profile("deepseek_v4")
    assert v4 == DEEPSEEK_V4_PROFILE
    assert (v4.hidden_size, v4.num_heads, v4.index_n_heads, v4.hc_mult, v4.num_routed_experts) == (
        7168,
        128,
        64,
        4,
        256,
    )
    assert (v4.router_num_groups, v4.router_topk_groups, v4.top_k, v4.window_size) == (8, 4, 6, 0)

    v41 = resolve_dsv4_profile("deepseek_v41_flash")
    assert v41 == DEEPSEEK_V41_FLASH_PROFILE
    assert (v41.hidden_size, v41.num_heads, v41.index_n_heads, v41.window_size) == (4096, 64, 32, 4096)

    with pytest.raises(ValueError, match="Unsupported DeepSeek-V4 profile"):
        resolve_dsv4_profile("unknown_model")


def test_tp_ep_dims_and_validation() -> None:
    """Verify TP1/2/4/8/16 and EP sharding across DeepSeek-V4 and V4.1-Flash."""
    for tp in (1, 2, 4, 8, 16):
        dims_v4 = dsv4_local_dims(tp, num_heads=128, moe_mode=1)
        assert dims_v4.num_local_heads == 128 // tp
        assert dims_v4.moe_inter_local == 2048 // tp
        assert dims_v4.num_local_experts == 256
        assert dims_v4.qkv_a_out_dim == 1536 + 512 + 64
        assert dims_v4.kv_cache_dim == 512 + 64
        assert dims_v4.mix_hc_dim == 24

        dims_v41 = dsv4_local_dims(tp, num_heads=64, moe_mode=1)
        assert dims_v41.num_local_heads == 64 // tp

    dims_ep = dsv4_local_dims(2, ep_world_size=16, moe_mode=0, num_routed_experts=256)
    assert dims_ep.num_local_experts == 16
    assert dims_ep.moe_inter_local == 2048

    with pytest.raises(ValueError, match="tp_world_size"):
        validate_dsv4_tp_world_size(3)
    with pytest.raises(ValueError, match="router_num_groups"):
        DeepSeekV4LayerAttrs(num_routed_experts=256, router_num_groups=7).validate()
    with pytest.raises(ValueError, match="hc_mult must be 1 when enable_mhc=0"):
        DeepSeekV4LayerAttrs(enable_mhc=0, hc_mult=4).validate()


def test_tiling_key_selection_and_attr_serialization() -> None:
    """Verify Key-20, Key-30 (T=1 compact), and Key-31 (T>1 MTP verify) tiling selection."""
    attrs_t1 = DeepSeekV4LayerAttrs(tokens_per_req=1, moe_mode=1)
    assert len(attrs_t1.to_int_attrs()) == 28
    assert len(attrs_t1.to_float_attrs()) == 7
    assert len(attrs_t1.to_mc2_strings()) == 4
    assert attrs_t1.select_tiling_key(1, exp_int8=True) == DSV4_TILING_KEY_COMPACT_T1
    assert attrs_t1.select_tiling_key(64, exp_int8=True) == DSV4_TILING_KEY_COMPACT_T1
    assert attrs_t1.select_tiling_key(65, exp_int8=True) == DSV4_TILING_KEY_GENERAL
    assert attrs_t1.select_tiling_key(16, exp_int8=False) == DSV4_TILING_KEY_GENERAL

    attrs_ep = DeepSeekV4LayerAttrs(tokens_per_req=1, moe_mode=0)
    assert attrs_ep.select_tiling_key(16, exp_int8=True) == DSV4_TILING_KEY_GENERAL

    for tpr in (2, 3, 4, 8):
        attrs_mtp = DeepSeekV4LayerAttrs(tokens_per_req=tpr, moe_mode=1)
        assert attrs_mtp.select_tiling_key(tpr * 4, exp_int8=True) == DSV4_TILING_KEY_MTP_TBATCH

    with pytest.raises(ValueError, match="divisible"):
        DeepSeekV4LayerAttrs(tokens_per_req=4).select_tiling_key(6)
    with pytest.raises(ValueError, match="must be in"):
        attrs_t1.select_tiling_key(257)


def test_pack_inputs_outputs_and_status_diagnostics() -> None:
    """Verify input/output packing rules for mHC, Indexer, dummy topk_indices_out, and status_out[4]."""
    layer = _make_mock_dsv4_layer(0, enable_mhc=1, enable_indexer=1)
    weights = extract_dsv4_layer_weights(
        layer,
        tp_world_size=2,
        enable_mhc=1,
        hc_mult=4,
        enable_indexer=1,
        hidden_size=256,
        num_heads=16,
        q_lora_rank=64,
        kv_lora_rank=64,
        qk_nope_head_dim=32,
        qk_rope_head_dim=16,
        v_head_dim=32,
        index_n_heads=8,
        index_head_dim=32,
        num_routed_experts=32,
        shared_inter_size=64,
        moe_inter_size=64,
    )
    rows = 4
    base_map = {
        **weights.as_input_dict(),
        "x": torch.zeros((rows, 4, 256), dtype=torch.bfloat16),
        "cos_sin_cache": torch.zeros((64, 16), dtype=torch.float32),
        "kv_cache": torch.zeros((8, 16, 80), dtype=torch.bfloat16),
        "block_table": torch.zeros((rows, 4), dtype=torch.int32),
        "slot_mapping": torch.arange(rows, dtype=torch.int64),
        "seq_lens": torch.ones((rows,), dtype=torch.int32),
        "positions": torch.zeros((rows,), dtype=torch.int32),
        "idx_k_cache": torch.zeros((8, 16, 32), dtype=torch.bfloat16),
        # idx_block_table and idx_slot_mapping intentionally omitted to verify fallback to main KV metadata.
    }
    packed_in = pack_dsv4_inputs(base_map, enable_mhc=1, enable_indexer=1)
    assert len(packed_in) == 45
    assert packed_in[29] is None and packed_in[30] is None

    # Missing mHC tensor fails when enable_mhc=1.
    bad_mhc = dict(base_map, attn_hc_fn=None)
    with pytest.raises(ValueError, match="attn_hc_fn is required when enable_mhc=1"):
        pack_dsv4_inputs(bad_mhc, enable_mhc=1, enable_indexer=1)

    # Outputs with non-exporting [1] dummy topk_indices_out vs full [M, index_topk].
    y = torch.zeros((rows, 4, 256), dtype=torch.bfloat16)
    r_ids = torch.zeros((rows, 6), dtype=torch.int32)
    r_w = torch.zeros((rows, 6), dtype=torch.float32)
    status = torch.tensor([0, rows, 8, 1], dtype=torch.int32)
    packed_out = pack_dsv4_outputs(
        {"y": y, "topk_indices_out": None, "route_ids": r_ids, "route_weights": r_w, "status_out": status},
        rows=rows,
        hidden_size=256,
        enable_mhc=1,
        hc_mult=4,
        index_topk=32,
        top_k=6,
        export_topk_indices=False,
    )
    assert len(packed_out) == 5
    assert tuple(packed_out[1].shape) == (1,)

    full_topk = torch.zeros((rows, 32), dtype=torch.int32)
    with pytest.raises(ValueError, match="non-exporting layer"):
        pack_dsv4_outputs(
            {"y": y, "topk_indices_out": full_topk, "route_ids": r_ids, "route_weights": r_w, "status_out": status},
            rows=rows,
            hidden_size=256,
            enable_mhc=1,
            hc_mult=4,
            index_topk=32,
            top_k=6,
            export_topk_indices=False,
        )

    packed_export = pack_dsv4_outputs(
        {"y": y, "topk_indices_out": full_topk, "route_ids": r_ids, "route_weights": r_w, "status_out": status},
        rows=rows,
        hidden_size=256,
        enable_mhc=1,
        hc_mult=4,
        index_topk=32,
        top_k=6,
        export_topk_indices=True,
    )
    assert packed_export[1] is full_topk
    assert tuple(make_dummy_topk_indices_out("cpu").shape) == (1,)

    # Status diagnostics decoding.
    ok_diag = decode_dsv4_status(status)
    assert ok_diag.ok and ok_diag.code_name == "OK" and ok_diag.active_rows == rows and ok_diag.tp_rank == 1
    ok_diag.raise_if_error(layer_idx=0)

    err_diag = decode_dsv4_status([1, 2, 8, 0])
    assert not err_diag.ok and err_diag.code_name == "COMM_ERROR"
    with pytest.raises(RuntimeError, match="layer=5 status=COMM_ERROR"):
        err_diag.raise_if_error(layer_idx=5)


def test_pad_partial_staging_t1_and_mtp() -> None:
    """Verify pad_partial -1 slot clamp on both KV and Indexer slot mappings for T=1 and T=4."""
    bt = torch.tensor([[1, 2, 3], [4, 5, 6]], dtype=torch.int32)
    sl = torch.tensor([10, 20, 30, 40, 50, 60, 70, 80], dtype=torch.int64)
    idx_sl = torch.tensor([100, 101, 102, 103, 104, 105, 106, 107], dtype=torch.int64)
    sq = torch.tensor([0, 15], dtype=torch.int32)
    pos = torch.tensor([-2, 1, 2, 3, 11, 12, 13, 14], dtype=torch.int32)

    staged = stage_pad_partial_metadata(
        block_table=bt,
        slot_mapping=sl,
        seq_lens=sq,
        positions=pos,
        active_reqs=2,
        padded_reqs=4,
        tokens_per_req=4,
        max_blocks_per_req=6,
        idx_block_table=bt,
        idx_slot_mapping=idx_sl,
        max_idx_blocks_per_req=6,
    )
    assert staged["seq_lens"].tolist() == [1, 15, 1, 1]
    assert staged["slot_mapping"][:8].tolist() == [10, 20, 30, 40, 50, 60, 70, 80]
    assert torch.all(staged["slot_mapping"][8:] == -1)
    assert staged["idx_slot_mapping"][:8].tolist() == [100, 101, 102, 103, 104, 105, 106, 107]
    assert torch.all(staged["idx_slot_mapping"][8:] == -1)
    assert staged["row_valid"][:8].tolist() == [1] * 8
    assert staged["row_valid"][8:].tolist() == [0] * 8
    assert staged["positions"][0].item() == 0
    assert torch.all(staged["positions"][8:] == 0)


def test_zero_copy_weight_extraction_w8a8_bf16_and_nz() -> None:
    """Verify zero-copy routed expert borrowing in ND and FRACTAL_NZ across W8A8 and BF16."""
    common_kw = dict(
        tp_world_size=2,
        hidden_size=256,
        num_heads=16,
        q_lora_rank=64,
        kv_lora_rank=64,
        qk_nope_head_dim=32,
        qk_rope_head_dim=16,
        v_head_dim=32,
        index_n_heads=8,
        index_head_dim=32,
        num_routed_experts=32,
        shared_inter_size=64,
        moe_inter_size=64,
    )
    # 1. W8A8 + FRACTAL_NZ routed experts + split wq_a/kv_a + kv_b_proj + split shared experts.
    layer_nz = _make_mock_dsv4_layer(
        0,
        exp_int8=True,
        proj_int8=True,
        idx_int8=True,
        fused_qkv_a=False,
        use_kv_b_proj=True,
        fused_shared=False,
        routed_nz=True,
        **common_kw,
    )
    w_nz = extract_dsv4_layer_weights(layer_nz, **common_kw)
    assert w_nz.exp_is_int8 and w_nz.proj_is_int8 and w_nz.routed_is_nz
    assert is_fractal_nz(w_nz.routed_gate_up_weight) and is_fractal_nz(w_nz.routed_down_weight)
    raw_w13 = layer_nz.mlp.experts.routed_experts.w13_weight
    raw_w2 = layer_nz.mlp.experts.routed_experts.w2_weight
    assert w_nz.routed_gate_up_weight.data_ptr() == raw_w13.data_ptr()
    assert w_nz.routed_down_weight.data_ptr() == raw_w2.data_ptr()

    # Alignment pass must align dense weights while NEVER copying routed expert banks.
    aligned = reuse_or_align_dsv4_weights(w_nz)
    assert aligned.routed_gate_up_weight.data_ptr() == raw_w13.data_ptr()
    assert aligned.routed_down_weight.data_ptr() == raw_w2.data_ptr()
    assert aligned.qkv_a_weight.data_ptr() % 512 == 0

    # 2. Pure BF16 + non-mHC + no-indexer layer.
    layer_bf16 = _make_mock_dsv4_layer(
        1,
        enable_mhc=0,
        hc_mult=1,
        enable_indexer=0,
        exp_int8=False,
        proj_int8=False,
        with_attn_sink=False,
        with_router_bias=False,
        **common_kw,
    )
    w_bf16 = extract_dsv4_layer_weights(layer_bf16, enable_mhc=0, hc_mult=1, enable_indexer=0, **common_kw)
    assert not w_bf16.exp_is_int8 and not w_bf16.proj_is_int8 and not w_bf16.routed_is_nz
    assert w_bf16.attn_hc_fn is None and w_bf16.idx_wq_b_weight is None and w_bf16.router_bias is None
    assert w_bf16.routed_gate_up_weight.data_ptr() == layer_bf16.mlp.experts.routed_experts.w13_weight.data_ptr()

    # 3. Contract rejection: non-FP32 mHC weight.
    layer_bad_mhc = _make_mock_dsv4_layer(2, **common_kw)
    layer_bad_mhc.hc_attn_fn = layer_bad_mhc.hc_attn_fn.to(torch.bfloat16)
    with pytest.raises(DeepSeekV4WeightContractError, match="mHC parameter must be FP32"):
        extract_dsv4_layer_weights(layer_bad_mhc, **common_kw)

    # 4. Contract rejection: mixed ND / NZ routed experts.
    layer_mixed = _make_mock_dsv4_layer(3, routed_nz=False, **common_kw)
    layer_mixed.mlp.experts.routed_experts.w13_weight._dsv4_npu_format_override = 29
    with pytest.raises(DeepSeekV4WeightContractError, match="must both be ND or both FRACTAL_NZ"):
        extract_dsv4_layer_weights(layer_mixed, **common_kw)


def test_g98_multi_opp_dlopen_probe_and_g97_async_guard() -> None:
    """Verify G98 multi-OPP dlopen precedence and G97 --async-scheduling warnings."""
    env = {
        "DSV4_OPAPI_PATH": "/opt/env/libcust_opapi.so",
        "ASCEND_CUSTOM_OPP_PATH": "/opt/opp_a:/opt/opp_b",
    }

    def _loader_primary(path: str):
        if path == "/opt/opp_b/op_api/lib/libcust_opapi.so":
            return {DSV4_PRIMARY_SYMBOL_PAIR[0]: 1, DSV4_PRIMARY_SYMBOL_PAIR[1]: 1}
        raise OSError("missing")

    res = probe_dsv4_opapi_library(explicit_path="/opt/explicit.so", env=env, dlopen_fn=_loader_primary)
    assert res.found
    assert res.library_path == "/opt/opp_b/op_api/lib/libcust_opapi.so"
    assert res.symbol_pair == DSV4_PRIMARY_SYMBOL_PAIR
    assert res.searched_paths == (
        "/opt/explicit.so",
        "/opt/env/libcust_opapi.so",
        "/opt/opp_a/op_api/lib/libcust_opapi.so",
        "/opt/opp_b/op_api/lib/libcust_opapi.so",
    )

    def _loader_fallback(path: str):
        if path == "libcust_opapi.so":
            return {DSV4_FALLBACK_SYMBOL_PAIR[0]: 1, DSV4_FALLBACK_SYMBOL_PAIR[1]: 1}
        raise OSError("missing")

    res_fb = probe_dsv4_opapi_library(env={}, dlopen_fn=_loader_fallback)
    assert res_fb.found and res_fb.symbol_pair == DSV4_FALLBACK_SYMBOL_PAIR

    res_miss = probe_dsv4_opapi_library(env={}, dlopen_fn=lambda _: None)
    assert not res_miss.found and "LightningDeepSeekMlaMoe" in res_miss.reason

    # G97 async-scheduling guard checks.
    assert check_async_scheduling_guard(async_scheduling=False, require_sync_status=True, env={}) == []
    warns = check_async_scheduling_guard(async_scheduling=True, require_sync_status=True, env={})
    assert len(warns) == 2
    assert "VLLM_ASCEND_FAST_TOPP_128=0" in warns[0]
    assert "require_sync_status=True" in warns[1]
    assert (
        check_async_scheduling_guard(
            async_scheduling=True,
            require_sync_status=False,
            env={"VLLM_ASCEND_FAST_TOPP_128": "0"},
        )
        == []
    )


def test_full_graph_key30_key31_zero_unroll_and_g99_guards() -> None:
    """Verify FULL ACLGraph Key-30 (T=1) & Key-31 (T=4 MTP), ping-pong direct_links, and G99 guards."""
    cfg = DeepSeekV4TopologyConfig(
        model_variant="deepseek_v4",
        tp_world_size=2,
        tp_rank=0,
        ep_world_size=2,
        ep_rank=0,
        moe_mode=1,
        max_rows=32,
        enable_mhc=1,
        hc_mult=4,
        enable_indexer=1,
        hidden_size=128,
        num_heads=16,
        q_lora_rank=32,
        kv_lora_rank=32,
        qk_nope_head_dim=16,
        qk_rope_head_dim=16,
        v_head_dim=16,
        index_n_heads=8,
        index_head_dim=32,
        index_topk=16,
        num_routed_experts=32,
        top_k=6,
        router_num_groups=8,
        router_topk_groups=4,
        shared_inter_size=32,
        moe_inter_size=32,
        tp_group="tp0",
        ep_group="ep0",
    )
    layers = [
        _make_mock_dsv4_layer(
            i,
            tp_world_size=2,
            enable_mhc=1,
            hc_mult=4,
            enable_indexer=1,
            hidden_size=128,
            num_heads=16,
            q_lora_rank=32,
            kv_lora_rank=32,
            qk_nope_head_dim=16,
            qk_rope_head_dim=16,
            v_head_dim=16,
            index_n_heads=8,
            index_head_dim=32,
            num_routed_experts=32,
            shared_inter_size=32,
            moe_inter_size=32,
        )
        for i in range(4)
    ]
    ext = _MockDsv4Ext(repeatable=True)
    bundle = bootstrap_dsv4_lightning_kernel(
        layers,
        topology_cfg=cfg,
        ext=ext,
        device="cpu",
        max_blocks_per_req=8,
        export_topk_layers=(0,),
        skip_opapi_probe=True,
    )

    # G99 eager T>1 deferral vs graph Key-31 admission.
    eager_t4 = bundle.coordinator.preflight_all_layers("eager", batch_size=2, tokens_per_req=4)
    assert not eager_t4.use_mega_kernel and eager_t4.reason == "defer_eager_tbatch_warmup"
    graph_t1 = bundle.coordinator.preflight_all_layers("graph", batch_size=4, tokens_per_req=1)
    assert graph_t1.use_mega_kernel and graph_t1.tiling_key == DSV4_TILING_KEY_COMPACT_T1
    graph_t4 = bundle.coordinator.preflight_all_layers("graph", batch_size=4, tokens_per_req=4)
    assert graph_t4.use_mega_kernel and graph_t4.tiling_key == DSV4_TILING_KEY_MTP_TBATCH

    kv_caches = {i: torch.zeros((8, 16, 48), dtype=torch.bfloat16) for i in range(4)}
    idx_k_caches = {i: torch.zeros((8, 16, 32), dtype=torch.bfloat16) for i in range(4)}
    cos_sin = torch.zeros((64, 16), dtype=torch.float32)

    # G99 single-arg create_forward_fn(desc) compatibility (v0.36.0).
    seen_plans: list[Any] = []

    def _raw_factory(desc: Any):
        def _fwd():
            seen_plans.append(bundle.graph_controller.active_capture_plan)
            return desc

        return _fwd

    wrapped = bundle.graph_controller.wrap_create_forward_fn(
        _raw_factory,
        kv_caches=kv_caches,
        cos_sin_cache=cos_sin,
        idx_k_caches=idx_k_caches,
    )

    @dataclass(frozen=True)
    class _GraphDesc:
        cg_mode: str
        num_tokens: int
        tokens_per_req: int = 1

    desc_t1 = _GraphDesc(cg_mode="FULL", num_tokens=4, tokens_per_req=1)
    desc_t4 = _GraphDesc(cg_mode="FULL", num_tokens=16, tokens_per_req=4)

    # Single-arg v0.36.0 call creates plan on first call, sanitizes on second call.
    fwd_t1 = wrapped(desc_t1)
    fwd_t1()
    assert seen_plans[-1] is bundle.graph_controller.plans[desc_t1]
    plan_t1 = bundle.graph_controller.plans[desc_t1]
    assert plan_t1.direct_links == 3
    assert plan_t1.is_single_launch_plan
    assert tuple(plan_t1.act_bank[0].shape) == (4, 4, 128)
    assert tuple(plan_t1.layer_bindings[0].topk_indices_out.shape) == (4, 16)
    assert tuple(plan_t1.layer_bindings[1].topk_indices_out.shape) == (1,)

    # Key-31 T=4 MTP verify plan (zero Python unroll).
    wrapped(desc_t4)()
    plan_t4 = bundle.graph_controller.plans[desc_t4]
    assert plan_t4.padded_reqs == 4 and plan_t4.tokens_per_req == 4 and plan_t4.padded_tokens == 16
    assert plan_t4.direct_links == 3 and plan_t4.is_single_launch_plan

    # Stage partial batch (active_reqs=2 of 4 -> 8 active tokens, 8 padded tokens) and replay.
    x_in = torch.zeros((8, 4, 128), dtype=torch.bfloat16)
    bt = torch.ones((2, 4), dtype=torch.int32)
    sl = torch.arange(8, dtype=torch.int64)
    sq = torch.tensor([12, 20], dtype=torch.int32)
    pos = torch.arange(8, dtype=torch.int32)
    bundle.graph_controller.stage_replay_step(
        plan_t4,
        x_in,
        block_table=bt,
        slot_mapping=sl,
        seq_lens=sq,
        positions=pos,
        active_reqs=2,
    )
    assert torch.all(plan_t4.meta_buffers.slot_mapping[8:] == -1)
    assert torch.all(plan_t4.meta_buffers.idx_slot_mapping[8:] == -1)
    out_y = bundle.graph_controller.replay_plan(plan_t4)
    assert plan_t4.replay_count == 1
    # 4 layers each add +1.0 to active rows, 0.0 to padded rows.
    assert torch.all(out_y[:8] == 4.0)
    assert torch.all(out_y[8:] == 0.0)
    diags = plan_t4.check_status_slab()
    assert len(diags) == 4 and all(d.ok and d.active_rows == 8 for d in diags)

    # All repeatable executors share the same workspace and close cleanly.
    ws_ptrs = {exec_obj.workspace().data_ptr() for exec_obj in ext.prepared}
    assert len(ws_ptrs) == 1
    bundle.graph_controller.close()
    assert all(exec_obj.closed for exec_obj in ext.prepared)
    assert len(bundle.graph_controller.plans) == 0


def test_v41_flash_window4096_and_eager_multilayer_flow() -> None:
    """Verify DeepSeek-V4.1-Flash (window=4096, 32 idx heads) topology & eager multi-layer execution."""
    flash_full = DeepSeekV4TopologyConfig.from_variant("deepseek_v41_flash", tp_world_size=2, ep_world_size=2)
    dims_full = validate_dsv4_topology(flash_full)
    assert dims_full.num_local_heads == 32
    assert flash_full.hidden_size == 4096 and flash_full.index_n_heads == 32 and flash_full.window_size == 4096

    # Compact V4.1-Flash unit run with non-mHC standard residual and shared KV source layer.
    cfg = DeepSeekV4TopologyConfig.from_variant(
        "deepseek_v41_flash",
        tp_world_size=2,
        ep_world_size=2,
        enable_mhc=0,
        hc_mult=1,
        hidden_size=128,
        num_heads=16,
        q_lora_rank=32,
        kv_lora_rank=32,
        qk_nope_head_dim=16,
        qk_rope_head_dim=16,
        v_head_dim=16,
        index_n_heads=8,
        index_head_dim=32,
        index_topk=16,
        num_routed_experts=32,
        shared_inter_size=32,
        moe_inter_size=32,
        window_size=4096,
    )
    layers = [
        _make_mock_dsv4_layer(
            i,
            tp_world_size=2,
            enable_mhc=0,
            hc_mult=1,
            enable_indexer=1,
            hidden_size=128,
            num_heads=16,
            q_lora_rank=32,
            kv_lora_rank=32,
            qk_nope_head_dim=16,
            qk_rope_head_dim=16,
            v_head_dim=16,
            index_n_heads=8,
            index_head_dim=32,
            num_routed_experts=32,
            shared_inter_size=32,
            moe_inter_size=32,
        )
        for i in range(2)
    ]
    layers[1].kv_source_layer = 0
    layers[1].index_source_layer = 0

    ext = _MockDsv4Ext(repeatable=False)
    bundle = bootstrap_dsv4_lightning_kernel(
        layers,
        topology_cfg=cfg,
        ext=ext,
        device="cpu",
        require_sync_status=True,
        skip_opapi_probe=True,
    )
    x = torch.zeros((4, 128), dtype=torch.bfloat16)
    kv_caches = {0: torch.zeros((4, 16, 48), dtype=torch.bfloat16)}
    idx_k_caches = {0: torch.zeros((4, 16, 32), dtype=torch.bfloat16)}
    y_out, per_layer = bundle.coordinator.run_layers_eager(
        x,
        cos_sin_cache=torch.zeros((64, 16), dtype=torch.float32),
        kv_caches=kv_caches,
        idx_k_caches=idx_k_caches,
        block_table=torch.zeros((4, 4), dtype=torch.int32),
        slot_mapping=torch.arange(4, dtype=torch.int64),
        seq_lens=torch.tensor([8, 16, 4, 4], dtype=torch.int32),
        positions=torch.arange(4, dtype=torch.int32),
        active_reqs=2,
    )
    assert len(per_layer) == 2
    assert tuple(y_out.shape) == (4, 128)
    assert torch.all(y_out[:2] == 2.0) and torch.all(y_out[2:] == 0.0)
    assert ext.calls[0]["int_attrs"][15] == 4096  # window_size attr index 15

    # Exceeding max_rows in graph controller raises DeepSeekV4UnsupportedDecode.
    bad_desc = SimpleNamespace(cg_mode="FULL", num_tokens=512, tokens_per_req=1)
    with pytest.raises(DeepSeekV4UnsupportedDecode, match="exceeds controller max_rows"):
        bundle.graph_controller.prepare_capture_plan(
            bad_desc,
            kv_caches=kv_caches,
            cos_sin_cache=torch.zeros((64, 16), dtype=torch.float32),
            idx_k_caches=idx_k_caches,
        )


def test_ascend_config_dsv4_lightning_kernel_config() -> None:
    """Verify opt-in DeepSeekV4LightningKernelConfig defaults and path validation in ascend_config.py."""
    import ast
    import os
    from typing import Literal

    ascend_cfg_src = (_REPO_ROOT / "vllm_ascend" / "ascend_config.py").read_text(encoding="utf-8")
    assert "class DeepSeekV4LightningKernelConfig:" in ascend_cfg_src
    assert "deepseek_v4_lightning_kernel_config: DeepSeekV4LightningKernelConfig" in ascend_cfg_src

    # Execute the actual DeepSeekV4LightningKernelConfig class definition with pydantic dataclass.
    if importlib.util.find_spec("pydantic") is not None:
        from pydantic import model_validator
        from pydantic.dataclasses import dataclass as pydantic_dataclass

        tree = ast.parse(ascend_cfg_src)
        cls_node = next(
            node
            for node in tree.body
            if isinstance(node, ast.ClassDef) and node.name == "DeepSeekV4LightningKernelConfig"
        )
        cls_mod = ast.Module(body=[cls_node], type_ignores=[])
        ns: dict[str, Any] = {
            "os": os,
            "Literal": Literal,
            "config": pydantic_dataclass,
            "model_validator": model_validator,
        }
        exec(compile(cls_mod, "ascend_config.py", "exec"), ns)
        cfg_cls = ns["DeepSeekV4LightningKernelConfig"]

        default_cfg = cfg_cls()
        assert default_cfg.enabled is False and default_cfg.model_variant == "auto"
        assert default_cfg.enable_full_graph is True and default_cfg.enable_mtp_tbatch is True
        assert default_cfg.enable_mhc is True and default_cfg.enable_indexer is True
        assert default_cfg.require_sync_status is False
        assert cfg_cls(opapi_path="/opt/dsv4/libcust_opapi.so").opapi_path == "/opt/dsv4/libcust_opapi.so"
        with pytest.raises(ValueError, match="opapi_path must be an absolute path"):
            cfg_cls(opapi_path="relative/libcust_opapi.so")
        with pytest.raises(ValueError, match="config_path must be an absolute path"):
            cfg_cls(config_path="relative/dsv4.json")


def test_full_scale_v4_and_v41_topologies() -> None:
    """Verify full-scale DeepSeek-V4 (H=7168, 128H, 256E) and V4.1-Flash (H=4096, 64H) topologies."""
    for tp in (2, 8, 16):
        v4_cfg = DeepSeekV4TopologyConfig.from_variant(
            "deepseek_v4", tp_world_size=tp, ep_world_size=tp, top_k=8, routed_scaling_factor=1.5
        )
        v4_dims = validate_dsv4_topology(v4_cfg)
        assert v4_dims.num_local_heads == 128 // tp
        assert v4_dims.moe_inter_local == 2048 // tp

        v41_cfg = DeepSeekV4TopologyConfig.from_variant("deepseek_v41_flash", tp_world_size=tp, ep_world_size=tp)
        v41_dims = validate_dsv4_topology(v41_cfg)
        assert v41_dims.num_local_heads == 64 // tp
        assert v41_cfg.window_size == 4096


def test_compressor_style_indexer_weights_and_preflight_rejection_gates() -> None:
    """Verify real vllm-ascend Compressor indexer fallback and preflight rejection gates."""
    common_kw = dict(
        tp_world_size=2,
        hidden_size=128,
        num_heads=16,
        q_lora_rank=32,
        kv_lora_rank=32,
        qk_nope_head_dim=16,
        qk_rope_head_dim=16,
        v_head_dim=16,
        index_n_heads=8,
        index_head_dim=32,
        num_routed_experts=32,
        shared_inter_size=32,
        moe_inter_size=32,
    )
    layer = _make_mock_dsv4_layer(0, **common_kw)
    # Mirror real DeepseekV4Indexer layout where wk/k_norm reside under indexer.compressor.
    idx = layer.self_attn.indexer
    idx.compressor = SimpleNamespace(wkv=idx.wk, norm=idx.k_norm)
    idx.wk = None
    idx.k_norm = None
    weights = extract_dsv4_layer_weights(layer, **common_kw)
    assert weights.idx_wk_weight is not None and weights.idx_k_norm_weight is not None

    cfg = DeepSeekV4TopologyConfig(
        tp_world_size=2,
        ep_world_size=2,
        max_rows=256,
        **{k: v for k, v in common_kw.items() if k != "tp_world_size"},
    )
    ext = _MockDsv4Ext(repeatable=False, inject_status_code=1)
    bundle = bootstrap_dsv4_lightning_kernel(
        [layer],
        topology_cfg=cfg,
        ext=ext,
        enable_mtp_tbatch=False,
        require_sync_status=False,
        skip_opapi_probe=True,
    )
    assert bundle.coordinator.preflight_all_layers("graph", batch_size=2, is_pure_decode=False).reason == (
        "non_decode_step"
    )
    assert bundle.coordinator.preflight_all_layers("graph", batch_size=2, tokens_per_req=4).reason == (
        "mtp_tbatch_disabled"
    )
    assert bundle.coordinator.preflight_all_layers("graph", batch_size=257, tokens_per_req=1).reason == (
        "exceeds_max_tbatch_rows"
    )

    # G98 bootstrap failure when probe cannot locate symbols.
    with pytest.raises(RuntimeError, match="DeepSeek-V4 G98 opapi probe failed"):
        bootstrap_dsv4_lightning_kernel(
            [layer],
            topology_cfg=cfg,
            ext=ext,
            env={},
            dlopen_fn=lambda _: None,
            skip_opapi_probe=False,
        )


def test_g99_legacy_two_arg_factory_piecewise_and_g97_status_sync() -> None:
    """Verify legacy create_forward_fn(desc, warmup), PIECEWISE passthrough, and G97 sync toggle."""
    common_kw = dict(
        tp_world_size=2,
        hidden_size=128,
        num_heads=16,
        q_lora_rank=32,
        kv_lora_rank=32,
        qk_nope_head_dim=16,
        qk_rope_head_dim=16,
        v_head_dim=16,
        index_n_heads=8,
        index_head_dim=32,
        num_routed_experts=32,
        shared_inter_size=32,
        moe_inter_size=32,
    )
    layer = _make_mock_dsv4_layer(0, **common_kw)
    cfg = DeepSeekV4TopologyConfig(
        tp_world_size=2,
        ep_world_size=2,
        max_rows=32,
        index_topk=16,
        **{k: v for k, v in common_kw.items() if k != "tp_world_size"},
    )
    ext = _MockDsv4Ext(repeatable=False, inject_status_code=1)
    bundle = bootstrap_dsv4_lightning_kernel(
        [layer],
        topology_cfg=cfg,
        ext=ext,
        require_sync_status=False,
        skip_opapi_probe=True,
    )
    kv_caches = {0: torch.zeros((4, 16, 48), dtype=torch.bfloat16)}
    idx_k_caches = {0: torch.zeros((4, 16, 32), dtype=torch.bfloat16)}
    cos_sin = torch.zeros((64, 16), dtype=torch.float32)

    @dataclass(frozen=True)
    class _Desc:
        cg_mode: str
        num_tokens: int
        tokens_per_req: int = 1

    observed: list[Any] = []

    def _legacy_factory(desc: Any, warmup: bool = False):
        del desc, warmup

        def _fwd():
            observed.append(bundle.graph_controller.active_capture_plan)

        return _fwd

    wrapped = bundle.graph_controller.wrap_create_forward_fn(
        _legacy_factory, kv_caches=kv_caches, cos_sin_cache=cos_sin, idx_k_caches=idx_k_caches
    )
    # PIECEWISE mode must not bind a FULL capture plan.
    wrapped(_Desc(cg_mode="PIECEWISE", num_tokens=4), True)()
    assert observed[-1] is None

    # FULL mode with legacy warmup=True -> False reuses the cached plan.
    full_desc = _Desc(cg_mode="FULL", num_tokens=8, tokens_per_req=8)
    wrapped(full_desc, True)()
    plan_first = observed[-1]
    wrapped(full_desc, False)()
    assert observed[-1] is plan_first and plan_first is not None

    # G97: require_sync_status=False skips D2H check during replay; explicit check catches COMM_ERROR.
    bundle.graph_controller.stage_replay_step(
        plan_first,
        torch.zeros((8, 4, 128), dtype=torch.bfloat16),
        block_table=torch.zeros((1, 4), dtype=torch.int32),
        slot_mapping=torch.arange(8, dtype=torch.int64),
        seq_lens=torch.tensor([16], dtype=torch.int32),
        positions=torch.arange(8, dtype=torch.int32),
        active_reqs=1,
    )
    bundle.graph_controller.replay_plan(plan_first)
    with pytest.raises(RuntimeError, match="COMM_ERROR"):
        plan_first.check_status_slab()
