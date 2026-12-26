# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU unit tests for benchmarks/benchmark_glm5next_single_layer_tp.py."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest
import torch

_BENCH_PATH = Path(__file__).resolve().parents[3] / "benchmarks" / "benchmark_glm5next_single_layer_tp.py"
_SPEC = importlib.util.spec_from_file_location("benchmark_glm5next_single_layer_tp", _BENCH_PATH)
assert _SPEC is not None and _SPEC.loader is not None
_MOD = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = _MOD
_SPEC.loader.exec_module(_MOD)


def test_parse_args_defaults_and_layer_kinds():
    args = _MOD.parse_args([])
    assert args.rows == [1, 8, 16, 32, 64]
    assert args.layers == "moe,dense"
    assert args.mode == "graph"
    assert args.route_pattern == "uniform"
    assert args.pack_v6_nz_weights is False
    assert _MOD.parse_layer_kinds(args.layers) == ["moe", "dense"]
    assert _MOD.parse_layer_kinds("dense, moe, dense") == ["dense", "moe"]

    with pytest.raises(ValueError, match="unsupported layer kind"):
        _MOD.parse_layer_kinds("mla")
    with pytest.raises(ValueError, match="at least one"):
        _MOD.parse_layer_kinds(" , ")


def test_resolve_dense_intermediate_size_tp_rules():
    assert _MOD.resolve_dense_intermediate_size(16, 0) == 12288
    assert _MOD.resolve_dense_intermediate_size(8, 0) == 12288
    assert _MOD.resolve_dense_intermediate_size(2, 0, from_checkpoint=False) == 4096
    assert _MOD.resolve_dense_intermediate_size(4, 0, from_checkpoint=False) == 8192
    assert _MOD.resolve_dense_intermediate_size(2, 2048) == 2048

    with pytest.raises(ValueError, match="requires TP >= 8"):
        _MOD.resolve_dense_intermediate_size(2, 0, from_checkpoint=True)
    with pytest.raises(ValueError, match="divisible"):
        _MOD.resolve_dense_intermediate_size(16, 1000)
    with pytest.raises(ValueError, match="128..2048"):
        _MOD.resolve_dense_intermediate_size(2, 12288)


def test_resolve_opapi_and_header_autodetect(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    custom_opp = tmp_path / "custom_opp"
    opapi = custom_opp / "op_api" / "lib" / "libcust_opapi.so"
    header = custom_opp / "op_api" / "include" / "aclnn" / "inner" / "aclnnInner_megakernel_mhc_kda_moe.h"
    opapi.parent.mkdir(parents=True)
    header.parent.mkdir(parents=True)
    opapi.write_bytes(b"ELF")
    header.write_text("// header\n", encoding="utf-8")

    monkeypatch.setenv("ASCEND_CUSTOM_OPP_PATH", str(custom_opp))
    monkeypatch.delenv("ASCEND_OPP_PATH", raising=False)

    found_opapi, found_header = _MOD.resolve_opapi_and_header("", "")
    assert found_opapi == opapi.resolve()
    assert found_header == header.resolve()


def test_synthetic_config_and_quant_description():
    cfg = _MOD.build_glm5next_text_config_dict(dense_intermediate_size=12288, moe_layer_idx=4, dense_layer_idx=1)
    assert cfg["hidden_size"] == 4096
    assert cfg["n_routed_experts"] == 288
    assert cfg["moe_intermediate_size"] == 2048
    assert cfg["intermediate_size"] == 12288
    assert cfg["layer_types"][1] == "linear_attention"
    assert cfg["layer_types"][4] == "linear_attention"
    assert cfg["mlp_layer_types"][1] == "dense"
    assert cfg["mlp_layer_types"][4] == "sparse"
    assert cfg["mhc"] is True

    qdesc = _MOD.build_synthetic_quant_description([(4, True), (1, False)])
    assert qdesc["model_quant_type"] == "W8A8_DYNAMIC"
    assert qdesc["model.layers.4.self_attn.o_proj.weight"] == "W8A8_DYNAMIC"
    assert qdesc["model.layers.4.mlp.experts.0.gate_proj.weight"] == "W8A8_DYNAMIC"
    assert qdesc["model.layers.4.mlp.shared_experts.down_proj.weight"] == "W8A8_DYNAMIC"
    assert qdesc["model.layers.4.mlp.gate.weight"] == "FLOAT"
    assert qdesc["model.layers.1.mlp.gate_proj.weight"] == "W8A8_DYNAMIC"
    assert qdesc["model.layers.1.self_attn.o_proj.weight"] == "W8A8_DYNAMIC"


def test_parity_metrics_and_markdown_table():
    a = torch.tensor([1.0, 2.0, 3.0], dtype=torch.bfloat16)
    b = torch.tensor([1.0, 2.0, 3.05], dtype=torch.bfloat16)
    cos, max_abs = _MOD.compute_parity_metrics(a, b)
    assert cos > 0.9999
    assert max_abs < 0.06

    rows = [
        _MOD.RowBenchResult(
            layer_name="MoE-KDA",
            layer_idx=4,
            mode="graph",
            rows=32,
            native_us_med=700.0,
            native_us_p90=710.0,
            mk_us_med=420.0,
            mk_us_p90=425.0,
            saved_us=280.0,
            speedup_pct=40.0,
            hidden_cosine=0.999995,
            hidden_max_abs=1.2e-3,
        )
    ]
    md = _MOD.format_markdown_table(rows, title="MoE-KDA (L4) — TP16")
    assert "### MoE-KDA (L4) — TP16" in md
    assert "700.00" in md
    assert "420.00" in md
    assert "+40.0%" in md
    assert "0.999995" in md
