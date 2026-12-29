# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU unit tests for benchmarks/benchmark_glm5next_single_layer_tp.py."""

from __future__ import annotations

import importlib.util
import sys
from dataclasses import InitVar, dataclass, field
from pathlib import Path
from typing import ClassVar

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
    assert args.graph_unroll == 1
    assert args.route_pattern == "uniform"
    assert args.linear_num_heads == 0
    assert args.pack_v6_nz_weights is False
    assert args.tp_algorithm == "AllReduce=level0:fullmesh"
    assert args.ep_algorithm == "AlltoAll=level0:fullmesh;level1:pairwise"
    assert _MOD.parse_args(["--graph-unroll", "10"]).graph_unroll == 10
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
    assert _MOD.resolve_dense_intermediate_size(2, 1536, from_checkpoint=False) == 1536
    assert _MOD.resolve_dense_intermediate_size(4, 0, from_checkpoint=False) == 8192
    assert _MOD.resolve_dense_intermediate_size(2, 2048) == 2048
    assert _MOD.resolve_dense_intermediate_size(2, 0, from_checkpoint=False, default_width=1500) == 1280
    assert _MOD.resolve_dense_intermediate_size(4, 0, from_checkpoint=False, default_width=12288) == 8192
    assert _MOD.resolve_dense_intermediate_size(16, 0, from_checkpoint=True, default_width=8192) == 8192

    with pytest.raises(ValueError, match="requires TP >= 8"):
        _MOD.resolve_dense_intermediate_size(2, 0, from_checkpoint=True)
    with pytest.raises(ValueError, match="divisible"):
        _MOD.resolve_dense_intermediate_size(16, 1000)
    with pytest.raises(ValueError, match="128..2048"):
        _MOD.resolve_dense_intermediate_size(2, 12288)


def test_resolve_linear_num_heads_tp_rules():
    assert _MOD.resolve_linear_num_heads(16, 0) == 64
    assert _MOD.resolve_linear_num_heads(8, 0) == 64
    assert _MOD.resolve_linear_num_heads(2, 0) == 64
    assert _MOD.resolve_linear_num_heads(2, 8) == 8  # local_heads=4 (TP16 TILING_KEY=30 geometry)
    assert _MOD.resolve_linear_num_heads(2, 16) == 16  # local_heads=8 (TP8 TILING_KEY=30 geometry)
    assert _MOD.resolve_linear_num_heads(2, 32) == 32  # local_heads=16 (TP4 TILING_KEY=30 geometry)
    assert _MOD.resolve_linear_num_heads(2, 64, from_checkpoint=True, default_heads=64) == 64

    with pytest.raises(ValueError, match=">= 0"):
        _MOD.resolve_linear_num_heads(2, -8)
    with pytest.raises(ValueError, match="cannot override checkpoint"):
        _MOD.resolve_linear_num_heads(2, 8, from_checkpoint=True, default_heads=64)
    with pytest.raises(ValueError, match="divisible"):
        _MOD.resolve_linear_num_heads(2, 7)
    with pytest.raises(ValueError, match="1..64"):
        _MOD.resolve_linear_num_heads(2, 256)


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

    # Also verify vendors/custom_transformer + include/aclnnop layout used by ops-transformer builds.
    opp_root = tmp_path / "opp_install"
    ct_opapi = opp_root / "vendors" / "custom_transformer" / "op_api" / "lib" / "libcust_opapi.so"
    ct_header = (
        opp_root
        / "vendors"
        / "custom_transformer"
        / "op_api"
        / "include"
        / "aclnnop"
        / "aclnnInner_megakernel_mhc_kda_moe.h"
    )
    ct_opapi.parent.mkdir(parents=True)
    ct_header.parent.mkdir(parents=True)
    ct_opapi.write_bytes(b"ELF")
    ct_header.write_text("// aclnnop header\n", encoding="utf-8")

    monkeypatch.setenv("ASCEND_CUSTOM_OPP_PATH", str(opp_root))
    found_ct_opapi, found_ct_header = _MOD.resolve_opapi_and_header("", "")
    assert found_ct_opapi == ct_opapi.resolve()
    assert found_ct_header == ct_header.resolve()

    # Unrelated custom OPP vendors prepended ahead of custom_transformer must be skipped.
    other_vendor = tmp_path / "fla_npu_transformer"
    other_opapi = other_vendor / "op_api" / "lib" / "libcust_opapi.so"
    other_opapi.parent.mkdir(parents=True)
    other_opapi.write_bytes(b"ELF")
    monkeypatch.setenv("ASCEND_CUSTOM_OPP_PATH", f"{other_vendor}:{opp_root}")
    found_multi_opapi, found_multi_header = _MOD.resolve_opapi_and_header("", "")
    assert found_multi_opapi == ct_opapi.resolve()
    assert found_multi_header == ct_header.resolve()

    # Prefer new lightning_glm_kda_moe header over legacy megakernel_mhc_kda_moe header when both exist.
    lk_header = (
        opp_root
        / "vendors"
        / "custom_transformer"
        / "op_api"
        / "include"
        / "aclnnop"
        / "aclnnInner_lightning_glm_kda_moe.h"
    )
    lk_header.write_text("// lightning aclnnop header\n", encoding="utf-8")
    found_lk_opapi, found_lk_header = _MOD.resolve_opapi_and_header("", "")
    assert found_lk_opapi == ct_opapi.resolve()
    assert found_lk_header == lk_header.resolve()


def test_synthetic_config_and_quant_description():
    cfg = _MOD.build_glm5next_text_config_dict(
        dense_intermediate_size=12288,
        moe_layer_idx=4,
        dense_layer_idx=1,
        linear_num_heads=8,
    )
    assert cfg["hidden_size"] == 4096
    assert cfg["n_routed_experts"] == 288
    assert cfg["moe_intermediate_size"] == 2048
    assert cfg["intermediate_size"] == 12288
    assert cfg["linear_num_heads"] == 8
    assert cfg["layer_types"][1] == "linear_attention"
    assert cfg["layer_types"][4] == "linear_attention"
    assert cfg["mlp_layer_types"][1] == "dense"
    assert cfg["mlp_layer_types"][4] == "sparse"
    assert cfg["mhc"] is True

    qdesc = _MOD.build_synthetic_quant_description([(4, True), (1, False)])
    assert qdesc["model_quant_type"] == "W8A8_DYNAMIC"
    assert qdesc["model.layers.4.self_attn.o_proj.weight"] == "FLOAT"
    assert qdesc["model.layers.4.mlp.experts.0.gate_proj.weight"] == "W8A8_DYNAMIC"
    assert qdesc["model.layers.4.mlp.shared_experts.down_proj.weight"] == "W8A8_DYNAMIC"
    assert qdesc["model.layers.4.mlp.gate.weight"] == "FLOAT"
    assert qdesc["model.layers.1.mlp.gate_proj.weight"] == "W8A8_DYNAMIC"
    assert qdesc["model.layers.1.self_attn.o_proj.weight"] == "FLOAT"


def test_filter_dataclass_kwargs_and_synthetic_model_dir(tmp_path: Path):
    @dataclass
    class _LegacyScheduler:
        max_num_batched_tokens: int
        max_num_seqs: int
        max_model_len: InitVar[int]
        is_encoder_decoder: InitVar[bool]
        enable_chunked_prefill: bool
        long_prefill_token_threshold: int
        disable_chunked_mm_input: bool
        derived: int = field(init=False, default=0)
        cls_tag: ClassVar[str] = "sched"

        def __post_init__(self, max_model_len: int, is_encoder_decoder: bool) -> None:
            self.seen_max_model_len = max_model_len
            self.seen_is_encoder_decoder = is_encoder_decoder

    @dataclass
    class _NewScheduler:
        max_num_batched_tokens: int
        max_num_seqs: int
        runner_type: str = "generate"
        is_multimodal_model: bool = False
        derived: int = field(init=False, default=0)

    candidates = {
        "runner_type": "generate",
        "max_num_batched_tokens": 256,
        "max_num_seqs": 256,
        "max_model_len": 8192,
        "is_encoder_decoder": False,
        "enable_chunked_prefill": True,
        "long_prefill_token_threshold": 0,
        "disable_chunked_mm_input": False,
        "is_multimodal_model": False,
        "derived": 99,
        "cls_tag": "ignored",
    }
    legacy = _LegacyScheduler(**_MOD._filter_dataclass_kwargs(_LegacyScheduler, candidates))
    assert legacy.max_num_seqs == 256
    assert legacy.seen_max_model_len == 8192
    assert legacy.seen_is_encoder_decoder is False
    assert legacy.long_prefill_token_threshold == 0
    assert legacy.disable_chunked_mm_input is False
    assert legacy.derived == 0

    modern = _NewScheduler(**_MOD._filter_dataclass_kwargs(_NewScheduler, candidates))
    assert modern.max_num_seqs == 256
    assert modern.runner_type == "generate"
    assert modern.derived == 0

    assert _MOD._ensure_model_config_dir(str(tmp_path), None, {}) == str(tmp_path.resolve())

    class _FakeCfg:
        def to_dict(self):
            return {"hidden_size": 4096}

    synth_dir = Path(_MOD._ensure_model_config_dir("synthetic-glm5.3-flash-w8a8", _FakeCfg(), {"version": "1.0.0"}))
    assert (synth_dir / "config.json").is_file()
    assert (synth_dir / "quant_model_description.json").is_file()
    _MOD._cleanup_temp_config_dirs()
    assert not synth_dir.exists()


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
            active_experts_mean=100.0,
            max_tok_per_exp=7,
            topk_id_overlap=0.9961,
            row_cos_min=0.9215,
            row_cos_median=0.999998,
        )
    ]
    md = _MOD.format_markdown_table(rows, title="MoE-KDA (L4) — TP16")
    assert "### MoE-KDA (L4) — TP16" in md
    assert "700.00" in md
    assert "420.00" in md
    assert "+40.0%" in md
    assert "0.999995" in md
    assert "0.921500" in md
    assert "100.0" in md
    assert "0.9961" in md


def test_row_cosine_stats_and_routing_diagnostics():
    # 3 rows: 2 identical, 1 orthogonal -> min=0.0, median=1.0
    ref = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]], dtype=torch.bfloat16)
    act = torch.tensor([[1.0, 0.0], [1.0, 0.0], [1.0, 1.0]], dtype=torch.bfloat16)
    rmin, rmed = _MOD.compute_row_cosine_stats(ref, act)
    assert rmin == pytest.approx(0.0, abs=1e-6)
    assert rmed == pytest.approx(1.0, abs=1e-6)

    # Zero-norm rows match convention: (0,0)->1.0, (0,nonzero)->0.0
    z_min, z_med = _MOD.compute_row_cosine_stats(torch.zeros((2, 4)), torch.tensor([[0.0] * 4, [1.0, 0.0, 0.0, 0.0]]))
    assert z_min == 0.0
    assert z_med == 0.5

    # r=1 exact match with permuted Top-8 order -> overlap=1.0, active=8, max_tok=1
    mk1 = torch.tensor([[10, 20, 30, 40, 50, 60, 70, 80]], dtype=torch.int32)
    nat1_perm = torch.tensor([[80, 10, 30, 20, 50, 40, 70, 60]], dtype=torch.int64)
    act_exp, max_tok, ov = _MOD.compute_routing_diagnostics(mk1, nat1_perm, rows=1)
    assert act_exp == 8.0
    assert max_tok == 1
    assert ov == pytest.approx(1.0)

    # r=1 single boundary flip (80 -> 99) -> overlap=7/8=0.875
    nat1_flip = torch.tensor([[10, 20, 30, 40, 50, 60, 70, 99]], dtype=torch.int64)
    act_exp, max_tok, ov = _MOD.compute_routing_diagnostics(mk1, nat1_flip, rows=1)
    assert act_exp == 8.0
    assert max_tok == 1
    assert ov == pytest.approx(7.0 / 8.0)

    # Multi-row skewed routing: 2 rows share experts 0..5, differ on 6..7
    mk2 = torch.tensor(
        [
            [0, 1, 2, 3, 4, 5, 6, 7],
            [0, 1, 2, 3, 4, 5, 8, 9],
        ],
        dtype=torch.int32,
    )
    nat2 = torch.tensor(
        [
            [0, 1, 2, 3, 4, 5, 6, 7],
            [0, 1, 2, 3, 4, 5, 8, 12],
        ],
        dtype=torch.int32,
    )
    act_exp, max_tok, ov = _MOD.compute_routing_diagnostics(mk2, nat2, rows=2)
    assert act_exp == 10.0  # distinct experts {0..9}
    assert max_tok == 2  # experts 0..5 each receive 2 tokens
    assert ov == pytest.approx(15.0 / 16.0)

    # Missing native ids still computes active_experts_mean and max_tok_per_exp cleanly
    act_exp, max_tok, ov = _MOD.compute_routing_diagnostics(mk2, None, rows=2)
    assert act_exp == 10.0
    assert max_tok == 2
    assert ov is None


def test_capture_native_route_ids_restores_hook():
    from types import SimpleNamespace

    class _FakeRouted:
        def _select_experts(self, x):
            rows = x.shape[0]
            ids = torch.arange(8, dtype=torch.int32).unsqueeze(0).expand(rows, 8).clone()
            return torch.ones((rows, 8)), ids

    routed = _FakeRouted()
    layer = SimpleNamespace(mlp=SimpleNamespace(experts=SimpleNamespace(routed_experts=routed)))

    assert "_select_experts" not in routed.__dict__
    with _MOD._capture_native_route_ids(layer) as captured:
        assert "_select_experts" in routed.__dict__
        routed._select_experts(torch.zeros((2, 4)))
    assert "_select_experts" not in routed.__dict__
    assert len(captured) == 1
    assert captured[0].shape == (2, 8)

    # Calling outside the context manager does NOT append to captured (0 timed-loop overhead)
    routed._select_experts(torch.zeros((2, 4)))
    assert len(captured) == 1

    # Also restores pre-existing instance override even on exception
    custom_fn = lambda x: (torch.ones((1, 8)), torch.full((1, 8), 5, dtype=torch.int32))
    routed._select_experts = custom_fn
    with pytest.raises(RuntimeError, match="boom"), _MOD._capture_native_route_ids(layer) as captured_exc:
        routed._select_experts(torch.zeros((1, 4)))
        raise RuntimeError("boom")
    assert routed._select_experts is custom_fn
    assert len(captured_exc) == 1
    assert torch.all(captured_exc[0] == 5)


def _install_stub_module(monkeypatch: pytest.MonkeyPatch, fullname: str, mod: object) -> None:
    """Install a leaf stub in sys.modules while preserving any already-imported parent packages."""
    from types import ModuleType

    parts = fullname.split(".")
    for i in range(1, len(parts)):
        parent_name = ".".join(parts[:i])
        if parent_name not in sys.modules:
            parent_mod = ModuleType(parent_name)
            parent_mod.__path__ = []  # type: ignore[attr-defined]
            monkeypatch.setitem(sys.modules, parent_name, parent_mod)
            if i > 1:
                grandparent = sys.modules[".".join(parts[: i - 1])]
                monkeypatch.setattr(grandparent, parts[i - 1], parent_mod, raising=False)
    monkeypatch.setitem(sys.modules, fullname, mod)
    if len(parts) > 1:
        parent = sys.modules[".".join(parts[:-1])]
        monkeypatch.setattr(parent, parts[-1], mod, raising=False)


def test_build_decode_attn_metadata_real_constructor_and_nonzero_slots(monkeypatch: pytest.MonkeyPatch):
    from dataclasses import dataclass, field
    from types import ModuleType, SimpleNamespace

    post_init_called = False

    @dataclass
    class _FakeGDNAttentionMetadata:
        num_prefills: int
        num_prefill_tokens: int
        num_decodes: int
        num_decode_tokens: int
        num_spec_decodes: int
        num_spec_decode_tokens: int
        num_actual_tokens: int
        has_initial_state: torch.Tensor | None = None
        non_spec_query_start_loc: torch.Tensor | None = None
        non_spec_state_indices_tensor: torch.Tensor | None = None
        spec_query_start_loc: torch.Tensor | None = None
        spec_state_indices_tensor: torch.Tensor | None = None
        spec_sequence_masks: torch.Tensor | None = None
        spec_token_indx: torch.Tensor | None = None
        non_spec_token_indx: torch.Tensor | None = None
        num_accepted_tokens: torch.Tensor | None = None
        prefill_state_indices: torch.Tensor | None = None
        prefill_has_initial_state: torch.Tensor | None = None
        initialized: bool = field(init=False, default=False)

        def __post_init__(self) -> None:
            nonlocal post_init_called
            post_init_called = True
            self.initialized = True

    @dataclass
    class _FakeConvMeta:
        query_start_loc: torch.Tensor
        cache_indices: torch.Tensor
        initial_state_mode: torch.Tensor | None
        output_buffer: torch.Tensor | None = None

    @dataclass
    class _FakeDecodeMeta:
        causal_conv1d: _FakeConvMeta
        actual_seq_lengths: torch.Tensor

    gdn_mod = ModuleType("vllm.v1.attention.backends.gdn_attn")
    gdn_mod.GDNAttentionMetadata = _FakeGDNAttentionMetadata  # type: ignore[attr-defined]
    builder_mod = ModuleType("vllm_ascend.attention.gdn_attn_builder")
    builder_mod.GDNCausalConv1dMetadata = _FakeConvMeta  # type: ignore[attr-defined]
    builder_mod.GDNDecodeMetadata = _FakeDecodeMeta  # type: ignore[attr-defined]

    _install_stub_module(monkeypatch, "vllm.v1.attention.backends.gdn_attn", gdn_mod)
    _install_stub_module(monkeypatch, "vllm_ascend.attention.gdn_attn_builder", builder_mod)

    fake_layer = SimpleNamespace(
        self_attn=SimpleNamespace(prefix="model.layers.4.self_attn", local_projection_size=512)
    )
    meta_map, state_indices = _MOD._build_decode_attn_metadata(fake_layer, rows=4, device=torch.device("cpu"))

    assert post_init_called is True
    meta = meta_map["model.layers.4.self_attn"]
    assert meta.initialized is True
    assert meta.num_prefills == 0
    assert meta.num_prefill_tokens == 0
    assert meta.num_decodes == 4
    assert meta.num_decode_tokens == 4
    assert meta.num_actual_tokens == 4
    assert meta.num_spec_decodes == 0
    assert meta.num_spec_decode_tokens == 0
    assert meta.has_initial_state is None
    assert meta.non_spec_prefill_metadata is None
    assert meta.spec_decode_metadata is None
    assert meta.pcp_context is None

    # 1-based slots avoid NULL_BLOCK_ID=0 in causal_conv1d_update.
    assert state_indices.dtype == torch.int32
    assert state_indices.tolist() == [1, 2, 3, 4]
    assert meta.non_spec_state_indices_tensor.tolist() == [1, 2, 3, 4]
    assert meta.non_spec_query_start_loc.tolist() == [0, 1, 2, 3, 4]

    decode = meta.non_spec_decode_metadata
    assert decode.actual_seq_lengths.tolist() == [0, 1, 1, 1, 1]
    assert decode.causal_conv1d.cache_indices.tolist() == [1, 2, 3, 4]
    assert decode.causal_conv1d.output_buffer.shape == (4, 1536)
    assert decode.causal_conv1d.output_buffer.dtype == torch.bfloat16
    assert torch.count_nonzero(decode.causal_conv1d.output_buffer).item() == 0


def test_load_real_single_layer_weights_passes_model_and_dot_boundaries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    import json
    from contextlib import contextmanager
    from types import ModuleType, SimpleNamespace

    # Prepare synthetic safetensors index pointing to one fake shard.
    ckpt_tensors = {
        "model.language_model.layers.4.self_attn.b_proj.weight": torch.full((4, 4), 1.0),
        "model.language_model.layers.4.self_attn.forget_gate.f_a_proj.weight": torch.full((4, 4), 2.0),
        "model.language_model.layers.4.self_attn.forget_gate.f_b_proj.weight": torch.full((4, 4), 3.0),
        "model.language_model.layers.4.self_attn.g_b_proj.weight": torch.full((4, 4), 4.0),
        "model.language_model.layers.4.attn_hc.fn": torch.full((4, 4), 5.0),
        "model.language_model.layers.4.mlp.experts.0.gate_proj.weight": torch.full((4, 4), 6.0),
    }
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {k: "shard0.safetensors" for k in ckpt_tensors}}),
        encoding="utf-8",
    )

    @contextmanager
    def _fake_safe_open(path: str, framework: str = "pt", device: str = "cpu"):
        del path, framework, device

        class _Reader:
            def keys(self):
                return list(ckpt_tensors.keys())

            def get_tensor(self, k: str):
                return ckpt_tensors[k]

        yield _Reader()

    expert_mapping_calls: list[tuple[tuple, dict]] = []

    def _fake_make_expert_mapping(model, **kwargs):
        expert_mapping_calls.append(((model,), kwargs))
        return [
            ("experts.routed_experts.w13_", "experts.0.gate_proj.", 0, "w1"),
        ]

    class _FakeMapper:
        def _map_name(self, key: str) -> str:
            out = key.replace("model.language_model.", "language_model.model.", 1)
            out = out.replace(".forget_gate.", ".").replace(".attn_hc.fn", ".hc_attn_fn")
            return out

    calls: list[tuple[str, tuple, dict]] = []

    class _FakeLayer(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self._mlp_is_moe = True
            self.num_experts = 288
            self._params: dict[str, torch.nn.Parameter] = {}
            for pname in (
                "self_attn.in_proj_qkvbfg_a.weight",
                "self_attn.f_b_proj.weight",
                "self_attn.g_b_proj.weight",
                "hc_attn_fn",
                "mlp.experts.routed_experts.w13_weight",
            ):
                p = torch.nn.Parameter(torch.zeros((4, 4)), requires_grad=False)
                p.weight_loader = lambda param, tensor, *a, _n=pname, **kw: calls.append((_n, a, kw))  # type: ignore[attr-defined]
                self._params[pname] = p

        def named_parameters(self, prefix: str = "", recurse: bool = True, remove_duplicate: bool = True):
            del prefix, recurse, remove_duplicate
            return self._params.items()

    st_torch = ModuleType("safetensors.torch")
    st_torch.safe_open = _fake_safe_open  # type: ignore[attr-defined]
    fused_moe_mod = ModuleType("vllm.model_executor.layers.fused_moe")
    fused_moe_mod.fused_moe_make_expert_params_mapping = _fake_make_expert_mapping  # type: ignore[attr-defined]
    wutils_mod = ModuleType("vllm.model_executor.model_loader.weight_utils")
    wutils_mod.default_weight_loader = lambda param, tensor: calls.append(("default", (), {}))  # type: ignore[attr-defined]
    glm_model_mod = ModuleType("vllm_ascend.models.glm5next.model")
    glm_model_mod.Glm5NextForConditionalGeneration = SimpleNamespace(hf_to_vllm_mapper=_FakeMapper())  # type: ignore[attr-defined]

    _install_stub_module(monkeypatch, "safetensors.torch", st_torch)
    _install_stub_module(monkeypatch, "vllm.model_executor.layers.fused_moe", fused_moe_mod)
    _install_stub_module(monkeypatch, "vllm.model_executor.model_loader.weight_utils", wutils_mod)
    _install_stub_module(monkeypatch, "vllm_ascend.models.glm5next.model", glm_model_mod)

    layer = _FakeLayer()
    _MOD._load_real_single_layer_weights(layer, tmp_path, layer_idx=4)

    assert len(expert_mapping_calls) == 1
    assert expert_mapping_calls[0][0] == (layer,)
    assert expert_mapping_calls[0][1]["num_experts"] == 288

    by_name = [(n, a, kw) for n, a, kw in calls]
    assert ("self_attn.in_proj_qkvbfg_a.weight", (3,), {}) in by_name
    assert ("self_attn.in_proj_qkvbfg_a.weight", (4,), {}) in by_name
    # f_b_proj / g_b_proj must load directly, never falsely matched by '.b_proj'.
    assert ("self_attn.f_b_proj.weight", (), {}) in by_name
    assert ("self_attn.g_b_proj.weight", (), {}) in by_name
    assert ("hc_attn_fn", (), {}) in by_name
    assert (
        "mlp.experts.routed_experts.w13_weight",
        ("mlp.experts.routed_experts.w13_weight",),
        {"expert_id": 0, "shard_id": "w1"},
    ) in by_name


def test_create_vllm_config_applies_mapper_and_empty_additional_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from dataclasses import dataclass
    from types import ModuleType, SimpleNamespace

    @dataclass
    class _FakeModelConfig:
        model: str
        tokenizer: str
        dtype: str = "bfloat16"
        quantization: str | None = None
        hf_text_config: object = None

        def __post_init__(self) -> None:
            self.hf_text_config = SimpleNamespace(intermediate_size=12288)
            self.is_encoder_decoder = False
            self.is_multimodal_model = False

    @dataclass
    class _FakeParallelConfig:
        pipeline_parallel_size: int = 1
        tensor_parallel_size: int = 1
        enable_expert_parallel: bool = False

    @dataclass
    class _FakeCacheConfig:
        block_size: int = 128
        gpu_memory_utilization: float = 0.9
        cache_dtype: str = "auto"

    @dataclass
    class _FakeSchedulerConfig:
        max_num_batched_tokens: int
        max_num_seqs: int
        max_model_len: int = 8192

    @dataclass
    class _FakeCompilationConfig:
        cudagraph_mode: object = None

    @dataclass
    class _FakeDeviceConfig:
        device: str = "auto"

    @dataclass
    class _FakeLoadConfig:
        load_format: str = "auto"

    @dataclass
    class _FakeVllmConfig:
        model_config: object
        cache_config: object
        parallel_config: object
        scheduler_config: object
        device_config: object
        load_config: object
        quant_config: object
        compilation_config: object
        additional_config: dict

    mapper_sentinel = object()
    applied_mappers: list[object] = []
    init_ascend_called: list[object] = []

    class _FakeQuantConfig:
        def __init__(self, desc: dict) -> None:
            self.quant_description = dict(desc)

        def apply_vllm_mapper(self, mapper: object) -> None:
            applied_mappers.append(mapper)

    cfg_mod = ModuleType("vllm.config")
    cfg_mod.ModelConfig = _FakeModelConfig  # type: ignore[attr-defined]
    cfg_mod.ParallelConfig = _FakeParallelConfig  # type: ignore[attr-defined]
    cfg_mod.CacheConfig = _FakeCacheConfig  # type: ignore[attr-defined]
    cfg_mod.SchedulerConfig = _FakeSchedulerConfig  # type: ignore[attr-defined]
    cfg_mod.CompilationConfig = _FakeCompilationConfig  # type: ignore[attr-defined]
    cfg_mod.DeviceConfig = _FakeDeviceConfig  # type: ignore[attr-defined]
    cfg_mod.LoadConfig = _FakeLoadConfig  # type: ignore[attr-defined]
    cfg_mod.VllmConfig = _FakeVllmConfig  # type: ignore[attr-defined]
    cfg_mod.CUDAGraphMode = SimpleNamespace(FULL_DECODE_ONLY="FULL_DECODE_ONLY")  # type: ignore[attr-defined]

    asc_cfg_mod = ModuleType("vllm_ascend.ascend_config")
    asc_cfg_mod.init_ascend_config = lambda vc: init_ascend_called.append(vc)  # type: ignore[attr-defined]
    ms_mod = ModuleType("vllm_ascend.quantization.configs.modelslim_config")
    ms_mod.AscendModelSlimConfig = _FakeQuantConfig  # type: ignore[attr-defined]
    glm_mod = ModuleType("vllm_ascend.models.glm5next.model")
    glm_mod.Glm5NextForConditionalGeneration = SimpleNamespace(hf_to_vllm_mapper=mapper_sentinel)  # type: ignore[attr-defined]

    _install_stub_module(monkeypatch, "vllm.config", cfg_mod)
    _install_stub_module(monkeypatch, "vllm_ascend.ascend_config", asc_cfg_mod)
    _install_stub_module(monkeypatch, "vllm_ascend.quantization.configs.modelslim_config", ms_mod)
    _install_stub_module(monkeypatch, "vllm_ascend.models.glm5next.model", glm_mod)

    fake_hf_cfg = SimpleNamespace(
        intermediate_size=1536,
        linear_num_heads=8,
        to_dict=lambda: {"intermediate_size": 1536, "linear_num_heads": 8},
    )
    vc = _MOD._create_vllm_config(
        fake_hf_cfg,
        {"model.language_model.layers.4.mlp.experts.0.gate_proj.weight": "W8A8_DYNAMIC"},
        world_size=16,
        max_rows=260,
        model_name=str(tmp_path),
    )

    assert applied_mappers == [mapper_sentinel]
    assert vc.additional_config == {}
    assert vc.device_config.device == "auto"
    assert vc.model_config.hf_text_config.intermediate_size == 1536
    assert vc.model_config.hf_text_config.linear_num_heads == 8
    # max_rows=260 rounded up to multiple of tp_size=16 -> 272
    assert vc.scheduler_config.max_num_batched_tokens == 272
    assert init_ascend_called == [vc]


def test_benchmark_one_layer_conv_state_3tap_2d_indices_and_capture_stream(monkeypatch: pytest.MonkeyPatch):
    from contextlib import contextmanager
    from types import ModuleType, SimpleNamespace

    ensure_calls: list[dict] = []
    graph_streams: list[object] = []
    graph_fwd_calls: list[dict] = []
    eager_fwd_calls: list[dict] = []
    poison_calls: list[tuple[int, bool]] = []
    capturing_seen_during_native: list[bool] = []
    moe_indices_seen_in_capture: list[int] = []
    fwd_ctx = SimpleNamespace(capturing=False, moe_layer_index=0)
    status_checks = 0
    abort_calls: list[bool] = []
    last_binding_ref: list[object] = []

    class _FakeStream:
        def __init__(self, device=None) -> None:
            self.device = device
            self.npu_stream = 123456

        def synchronize(self) -> None:
            pass

    class _FakeEvent:
        def __init__(self, enable_timing: bool = False) -> None:
            self.enable_timing = enable_timing

        def record(self) -> None:
            pass

        def synchronize(self) -> None:
            pass

        def elapsed_time(self, other: object) -> float:
            del other
            return 0.5

    class _FakeNPUGraph:
        def __init__(self) -> None:
            self._is_mk = False

        def replay(self) -> None:
            # Simulate kernel clearing the poisoned status slab on replay.
            if self._is_mk and last_binding_ref:
                last_binding_ref[-1].status_slab_slice.zero_()

    @contextmanager
    def _fake_npu_stream(stream):
        del stream
        yield

    @contextmanager
    def _fake_npu_graph(graph, stream=None):
        graph_streams.append(stream)
        before_mk = len(graph_fwd_calls)
        yield
        graph._is_mk = len(graph_fwd_calls) > before_mk

    fake_npu = SimpleNamespace(
        Stream=_FakeStream,
        Event=_FakeEvent,
        NPUGraph=_FakeNPUGraph,
        stream=_fake_npu_stream,
        graph=_fake_npu_graph,
        synchronize=lambda device=None: None,
        current_stream=lambda device=None: _FakeStream(device),
    )
    monkeypatch.setattr(torch, "npu", fake_npu, raising=False)
    monkeypatch.setattr(torch.distributed, "barrier", lambda group=None: None)
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda tensor, op=None, group=None: None)

    @contextmanager
    def _fake_set_ascend_fc(*args, **kwargs):
        del args, kwargs
        yield

    def _fake_reset_kda_status_slab(slab, rows, *, skip_unused_diag=False, zero_full=False):
        poison_calls.append((rows, bool(skip_unused_diag)))
        if zero_full:
            slab.zero_()
        slab[:16].fill_(-(2**31))

    cfg_mod = ModuleType("vllm.config")
    cfg_mod.CUDAGraphMode = SimpleNamespace(NONE="NONE", FULL="FULL")  # type: ignore[attr-defined]
    fc_mod = ModuleType("vllm.forward_context")
    fc_mod.get_forward_context = lambda: fwd_ctx  # type: ignore[attr-defined]
    asc_fc_mod = ModuleType("vllm_ascend.ascend_forward_context")
    asc_fc_mod.set_ascend_forward_context = _fake_set_ascend_fc  # type: ignore[attr-defined]
    abi_mod = ModuleType("vllm_ascend.models.glm5next.mega_kernel_abi")
    abi_mod.aligned_empty = lambda shape, dtype, device: torch.empty(shape, dtype=dtype, device=device)  # type: ignore[attr-defined]
    sess_mod = ModuleType("vllm_ascend.models.glm5next.mega_kernel_torch_session")
    sess_mod.reset_kda_status_slab = _fake_reset_kda_status_slab  # type: ignore[attr-defined]

    _install_stub_module(monkeypatch, "vllm.config", cfg_mod)
    _install_stub_module(monkeypatch, "vllm.forward_context", fc_mod)
    _install_stub_module(monkeypatch, "vllm_ascend.ascend_forward_context", asc_fc_mod)
    _install_stub_module(monkeypatch, "vllm_ascend.models.glm5next.mega_kernel_abi", abi_mod)
    _install_stub_module(monkeypatch, "vllm_ascend.models.glm5next.mega_kernel_torch_session", sess_mod)

    monkeypatch.setattr(
        _MOD,
        "_build_decode_attn_metadata",
        lambda layer, rows, device: (
            {layer.self_attn.prefix: SimpleNamespace()},
            torch.arange(1, rows + 1, dtype=torch.int32, device=device),
        ),
    )

    class _FakeRoutedExperts:
        def _select_experts(self, rows: int):
            ids = torch.arange(8, dtype=torch.int32).unsqueeze(0).expand(rows, 8).clone()
            return torch.ones((rows, 8)), ids

    class _FakeLayer(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layer_idx = 4
            self.self_attn = SimpleNamespace(
                prefix="model.layers.4.self_attn",
                local_num_heads=4,
                local_projection_size=512,
                conv_size=4,
                kv_cache=None,
                _conv_state_dim_first=False,
            )
            self.mlp = SimpleNamespace(experts=SimpleNamespace(routed_experts=_FakeRoutedExperts()))

        def forward(self, positions, hidden, residual, post, comb):
            del positions
            capturing_seen_during_native.append(bool(fwd_ctx.capturing))
            if fwd_ctx.capturing:
                moe_indices_seen_in_capture.append(fwd_ctx.moe_layer_index)
                fwd_ctx.moe_layer_index += 1
            self.mlp.experts.routed_experts._select_experts(int(hidden.shape[0]))
            return hidden, residual, post, comb

    class _FakePool:
        def abort_step(self, *, mark_failed: bool = True) -> None:
            abort_calls.append(mark_failed)

        def check_pending_statuses_local(self) -> None:
            nonlocal status_checks
            status_checks += 1

    class _FakeSession:
        skip_unused_diag_outputs = True

        def __init__(self) -> None:
            self.last_route_ids = None

        def ensure_geometry(self, rows, stream, **kwargs):
            ensure_calls.append({"rows": rows, "stream": stream, **kwargs})
            binding = SimpleNamespace(
                bucket=SimpleNamespace(set_active_rows=lambda n: None),
                status_slab_slice=torch.zeros(768 * rows, dtype=torch.int32),
            )
            last_binding_ref.append(binding)
            return binding

        def forward_layer_graph(self, **kwargs):
            graph_fwd_calls.append(kwargs)
            return kwargs["hidden_states"], kwargs["residual"], kwargs["post"], kwargs["comb"]

        def forward_layer(self, **kwargs):
            eager_fwd_calls.append(kwargs)
            if kwargs.get("capture_routes"):
                rows = int(kwargs["hidden_states"].shape[0])
                ids = torch.arange(8, dtype=torch.int32).unsqueeze(0).expand(rows, 8).clone()
                ids[0, 7] = 99  # 1 boundary flip on row 0 -> 7/8 overlap at r=1, 63/64 at r=8
                self.last_route_ids = ids
            return kwargs["hidden_states"], kwargs["residual"], kwargs["post"], kwargs["comb"]

    layer = _FakeLayer()
    args = SimpleNamespace(
        rows=[1, 8],
        mode="both",
        graph_unroll=10,
        seed=2026,
        skip_accuracy=False,
        warmup=1,
        trials=1,
        iters_per_trial=2,
    )
    results = _MOD._benchmark_one_layer(
        layer=layer,
        layer_name="MoE-KDA",
        is_dense=False,
        vllm_config=SimpleNamespace(),
        session=_FakeSession(),
        pool=_FakePool(),
        args=args,
        control_group=None,
        device=torch.device("cpu"),
        rank=1,
    )

    assert len(results) == 4  # 2 row sizes x 2 modes
    conv_state, rec_state = layer.self_attn.kv_cache
    assert conv_state.shape == (128, 3, 3 * 4 * 128)
    assert rec_state.shape == (128, 4, 128, 128)
    assert torch.count_nonzero(conv_state[0]).item() == 0
    assert torch.count_nonzero(rec_state[0]).item() == 0

    assert len(ensure_calls) == 2
    assert ensure_calls[0]["rows"] == 1
    assert ensure_calls[0]["compact_mhc_exit"] is False
    assert ensure_calls[0]["state_indices"].shape == (1, 2)
    assert ensure_calls[0]["state_indices"].dtype == torch.int32
    assert ensure_calls[0]["state_indices"].tolist() == [[1, 1]]
    assert ensure_calls[0]["live_conv_state"].shape[1] == 3

    assert ensure_calls[1]["rows"] == 8
    assert ensure_calls[1]["compact_mhc_exit"] is True
    assert ensure_calls[1]["state_indices"].shape == (8, 2)
    assert ensure_calls[1]["state_indices"].tolist() == [[i, i] for i in range(1, 9)]
    # ensure_geometry and torch.npu.graph must share the exact same non-None capture_stream.
    assert graph_streams == [
        ensure_calls[0]["stream"],
        ensure_calls[0]["stream"],
        ensure_calls[1]["stream"],
        ensure_calls[1]["stream"],
    ]
    assert ensure_calls[0]["stream"] is not None
    assert True in capturing_seen_during_native
    assert fwd_ctx.capturing is False
    assert fwd_ctx.moe_layer_index == 0
    # Symmetric graph_unroll=10: Native captured 10 calls per row size (with moe_layer_index reset to 0 each time).
    assert moe_indices_seen_in_capture == [0] * 20
    # MK captured 2 warmups + 10 unrolled calls per row size = 24 total forward_layer_graph calls.
    assert len(graph_fwd_calls) == 24
    assert all(call["reset_status"] is False for call in graph_fwd_calls)
    assert all(
        call["skip_output_compact"] is True and call["compact_mhc_exit"] is False for call in graph_fwd_calls[:12]
    )
    assert all(
        call["skip_output_compact"] is False and call["compact_mhc_exit"] is True for call in graph_fwd_calls[12:]
    )
    # Status slab poisoned once per row size before timed graph replay (never inside captured graph).
    assert poison_calls == [(1, True), (8, True)]
    # Timing divisor: 0.5 ms = 500 us; graph divides by (iters_per_trial=2 * graph_unroll=10) = 25.0 us,
    # eager divides by iters_per_trial=2 = 250.0 us.
    graph_res = [r for r in results if r.mode == "graph"]
    eager_res = [r for r in results if r.mode == "eager"]
    assert all(r.native_us_med == pytest.approx(25.0) and r.mk_us_med == pytest.approx(25.0) for r in graph_res)
    assert all(r.native_us_med == pytest.approx(250.0) and r.mk_us_med == pytest.approx(250.0) for r in eager_res)
    # Routing & per-row cosine diagnostics populated from accuracy step (with capture_routes=True).
    assert eager_fwd_calls[0]["capture_routes"] is True
    assert graph_res[0].active_experts_mean == 8.0
    assert graph_res[0].max_tok_per_exp == 1
    assert graph_res[0].topk_id_overlap == pytest.approx(7.0 / 8.0)
    assert graph_res[0].row_cos_min == pytest.approx(1.0, abs=1e-5)
    assert graph_res[0].row_cos_median == pytest.approx(1.0, abs=1e-5)
    assert graph_res[1].active_experts_mean == 9.0
    assert graph_res[1].max_tok_per_exp == 8
    assert graph_res[1].topk_id_overlap == pytest.approx(63.0 / 64.0)
    # Native route hook must be cleanly removed after accuracy step.
    assert "_select_experts" not in layer.mlp.experts.routed_experts.__dict__
    assert status_checks == 2
    assert abort_calls and all(flag is False for flag in abort_calls)

    # Dense-KDA layer must pass capture_routes=False and leave routing fields None while still populating row_cos.
    eager_fwd_calls.clear()
    dense_results = _MOD._benchmark_one_layer(
        layer=layer,
        layer_name="Dense-KDA",
        is_dense=True,
        vllm_config=SimpleNamespace(),
        session=_FakeSession(),
        pool=_FakePool(),
        args=SimpleNamespace(
            rows=[8],
            mode="graph",
            graph_unroll=1,
            seed=2026,
            skip_accuracy=False,
            warmup=1,
            trials=1,
            iters_per_trial=1,
        ),
        control_group=None,
        device=torch.device("cpu"),
        rank=1,
    )
    assert len(dense_results) == 1
    assert eager_fwd_calls[0]["capture_routes"] is False
    assert dense_results[0].active_experts_mean is None
    assert dense_results[0].max_tok_per_exp is None
    assert dense_results[0].topk_id_overlap is None
    assert dense_results[0].row_cos_min == pytest.approx(1.0, abs=1e-5)
    assert dense_results[0].row_cos_median == pytest.approx(1.0, abs=1e-5)

    # Uncleared poisoned status slab after graph replay must still raise RuntimeError.
    monkeypatch.setattr(_FakeNPUGraph, "replay", lambda self: None)
    with pytest.raises(RuntimeError, match="non-zero status"):
        _MOD._benchmark_one_layer(
            layer=layer,
            layer_name="Dense-KDA",
            is_dense=True,
            vllm_config=SimpleNamespace(),
            session=_FakeSession(),
            pool=_FakePool(),
            args=SimpleNamespace(
                rows=[1],
                mode="graph",
                graph_unroll=1,
                seed=2026,
                skip_accuracy=True,
                warmup=1,
                trials=1,
                iters_per_trial=1,
            ),
            control_group=None,
            device=torch.device("cpu"),
            rank=1,
        )


def test_real_torch_session_zero_copy_graph_trace_r1_and_r8_unroll1_and_10(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Verify real MegaKernelTorchSession records ZERO copies/fills for r=1 & r=8 across unroll=1 & 10."""
    import hashlib
    import importlib.util
    from types import ModuleType, SimpleNamespace

    # Load real mega_kernel_abi, mega_kernel_collectives, mega_kernel_torch_session directly
    # without triggering vllm_ascend.__init__ (so this runs cleanly on CPU-only dev hosts).
    repo_root = Path(__file__).resolve().parents[3]
    glm_dir = repo_root / "vllm_ascend" / "models" / "glm5next"
    for pkg_name, pkg_path in (
        ("vllm_ascend", repo_root / "vllm_ascend"),
        ("vllm_ascend.models", repo_root / "vllm_ascend" / "models"),
        ("vllm_ascend.models.glm5next", glm_dir),
    ):
        pkg = ModuleType(pkg_name)
        pkg.__path__ = [str(pkg_path)]  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, pkg_name, pkg)

    loaded: dict[str, ModuleType] = {}
    for mod_name in ("mega_kernel_abi", "mega_kernel_collectives", "mega_kernel_torch_session"):
        fullname = f"vllm_ascend.models.glm5next.{mod_name}"
        mod_path = glm_dir / f"{mod_name}.py"
        if sys.version_info < (3, 10) and mod_name == "mega_kernel_abi":
            mod = ModuleType(fullname)
            mod.__file__ = str(mod_path)
            monkeypatch.setitem(sys.modules, fullname, mod)
            src = "from __future__ import annotations\n" + mod_path.read_text(encoding="utf-8")
            exec(compile(src, str(mod_path), "exec"), mod.__dict__)
        else:
            spec = importlib.util.spec_from_file_location(fullname, mod_path)
            assert spec is not None and spec.loader is not None
            mod = ModuleType(fullname)
            monkeypatch.setitem(sys.modules, fullname, mod)
            spec.loader.exec_module(mod)
        loaded[mod_name] = mod

    abi_mod = loaded["mega_kernel_abi"]
    coll_mod = loaded["mega_kernel_collectives"]
    sess_mod = loaded["mega_kernel_torch_session"]

    header = tmp_path / "aclnnInner_megakernel_mhc_kda_moe.h"
    header.write_text("// stub header\n", encoding="utf-8")
    header_sha = hashlib.sha256(header.read_bytes()).hexdigest()
    abi = abi_mod.ReviewedAbi(header_sha, abi_mod.NATIVE_SHARED_PROTOCOL, 64, 1024, True, True, 50)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group: 16)
    prop_rounds = coll_mod.admission_control(1, 16, True, routed_moe_tp=True, skip_unused_diag_outputs=True)

    recorded_op_calls: list[tuple[list[object], list[torch.Tensor]]] = []
    runner_run_calls = 0

    def _run_fake_kernel(inputs, outputs):
        # Simulate kernel writing outputs[15, 17, 18, 21, 22, 37] and zeroing all 5 status headers.
        for s_idx in abi_mod.STATUS_OUTPUT_INDICES:
            outputs[s_idx].reshape(-1)[:16].zero_()
        outputs[15].fill_(2.0)
        outputs[17].fill_(0.5)
        outputs[18].fill_(0.25)
        outputs[21][:, :8].fill_(0.125)
        outputs[22][:, :8].copy_(torch.arange(8, dtype=torch.int32).unsqueeze(0).expand(outputs[22].shape[0], 8))
        outputs[37].fill_(3.0)
        return outputs

    def _fake_op(inputs, outputs, int_attrs, float_attrs, *groups):
        del int_attrs, float_attrs, groups
        recorded_op_calls.append((list(inputs), list(outputs)))
        return _run_fake_kernel(inputs, outputs)

    def _fake_prepare_fn(inputs, outputs, int_attrs, float_attrs, *groups_and_ws):
        del int_attrs, float_attrs, groups_and_ws

        class _FakeHandle:
            failed = False

            def workspace(self):
                return torch.empty(64, dtype=torch.uint8)

            def validate_bindings(self):
                pass

            def run(self):
                nonlocal runner_run_calls
                runner_run_calls += 1
                _run_fake_kernel(inputs, outputs)

            def close(self):
                pass

        return _FakeHandle()

    pool = sess_mod.SharedStepBufferPool(
        "cpu",
        max_cached_geometries=16,
        control_device="cpu",
        reuse_output_banks_across_buckets=True,
        stub_unused_diag_outputs=True,
    )
    cfg = sess_mod.Mc2SessionConfig(
        opapi_path="/tmp/fake_libcust_opapi.so",
        generated_header_path=str(header),
        reviewed_abi=abi,
        heads_per_shard=4,
        model_num_heads=64,
        local_head_range=(0, 4),
        control_group="ctrl",
        tp_group="tp",
        ep_group="ep",
        control_device="cpu",
        tp_algorithm="AllReduce=level0:fullmesh",
        ep_algorithm="AlltoAll=level0:fullmesh;level1:pairwise",
        expert_shard_digests=("0" * 64,) * 16,
        padding_supported=True,
        shared_tp_sharded=True,
        native_shared=True,
        repeatable_executor=True,
        tp_group_name="tp_dom",
        ep_group_name="ep_dom",
        ep_rank=0,
        propagation_rounds=prop_rounds,
        generated_header_sha256=header_sha,
        compute_device="cpu",
        routed_moe_tp=True,
        skip_unused_diag_outputs=True,
        stub_unused_diag_outputs=True,
        zero_copy_kda_entry=True,
        compact_mhc_boundary=True,
        compact_mhc_exit_static=True,
    )
    attrs = {name: (1 if name in abi_mod.INT_ATTR_NAMES else 1e-6) for name in abi_mod.ATTR_NAMES}
    attrs["stage_limit"] = 28
    static_weights = {name: None for name in abi_mod.MODEL_FIELDS}
    session = sess_mod.MegaKernelTorchSession(
        cfg,
        lambda: "epoch0",
        op=_fake_op,
        prepare_fn=_fake_prepare_fn,
        layer_idx=4,
        layer_ordinal=0,
        static_weights=static_weights,
        attrs=attrs,
        buffer_pool=pool,
    )

    fake_stream = SimpleNamespace(npu_stream=777, synchronize=lambda: None)
    monkeypatch.setattr(
        torch,
        "npu",
        SimpleNamespace(current_stream=lambda device=None: fake_stream),
        raising=False,
    )
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda tensor, op=None, group=None: None)
    conv_state = abi_mod.aligned_empty((128, 3, 4 * 384), torch.bfloat16, "cpu").zero_()
    rec_state = abi_mod.aligned_empty((128, 4, 128, 128), torch.float32, "cpu").zero_()

    for rows in (1, 8):
        hidden = abi_mod.aligned_empty((rows, 4096), torch.bfloat16, "cpu").fill_(1.0)
        residual = abi_mod.aligned_empty((rows, 4, 4096), torch.bfloat16, "cpu").fill_(2.0)
        post = abi_mod.aligned_empty((rows, 4, 1), torch.float32, "cpu").fill_(0.5)
        comb = abi_mod.aligned_empty((rows, 4, 4), torch.float32, "cpu").fill_(0.25)
        slots_i64 = torch.arange(1, rows + 1, dtype=torch.int64)
        mk_state_indices_i32 = abi_mod.aligned_empty((rows, 2), torch.int32, "cpu")
        mk_state_indices_i32.copy_(torch.arange(1, rows + 1, dtype=torch.int32).unsqueeze(1).expand(rows, 2))

        # Accuracy-step route capture through repeatable runner with stub_unused_diag_outputs=True
        prev_runner_calls = runner_run_calls
        session.forward_layer(
            hidden_states=hidden,
            residual=residual,
            post=post,
            comb=comb,
            conv_state=conv_state,
            recurrent_state=rec_state,
            conv_slots_i64=slots_i64,
            rec_slots_i64=slots_i64,
            is_first_layer=False,
            capture_routes=True,
            defer_commit=False,
        )
        assert runner_run_calls == prev_runner_calls + 1
        assert session.last_route_ids is not None
        assert tuple(session.last_route_ids.shape) == (rows, 8)
        assert session.last_route_ids[0].tolist() == list(range(8))

        use_compact_exit = rows > 1
        binding = session.ensure_geometry(
            rows,
            fake_stream,
            live_conv_state=conv_state,
            live_recurrent_state=rec_state,
            state_indices=mk_state_indices_i32,
            compact_mhc_exit=use_compact_exit,
        )
        assert binding.direct_live_ssm is True
        assert binding.compact_mhc_exit is use_compact_exit
        assert binding.runner.executor_repeatable is True

        # Verify all 17 unwritten diag outputs are (1, 16) stubs while router outputs 21 & 22 stay full (rows, 128).
        for idx in abi_mod.KDA_UNWRITTEN_DIAG_OUTPUT_INDICES:
            assert tuple(binding.outputs[idx].shape) == (1, 16)
        assert tuple(binding.outputs[21].shape) == (rows, 128)
        assert tuple(binding.outputs[22].shape) == (rows, 128)

        # Sentinel-fill shared_inputs to prove ZERO staging copies occur during forward_layer_graph!
        for name in ("x", "post_h_out", "post_h_post", "post_h_res"):
            binding.bucket.shared_inputs[name].fill_(-7.0)

        for unroll in (1, 10):
            recorded_op_calls.clear()
            _MOD._poison_kda_status_slab(binding, rows, skip_unused_diag=True)
            assert bool(torch.any(binding.status_slab_slice != 0).item())
            for _ in range(unroll):
                out_h, out_r, out_p, out_c = session.forward_layer_graph(
                    binding=binding,
                    hidden_states=hidden,
                    residual=residual,
                    post=post,
                    comb=comb,
                    conv_state=conv_state,
                    recurrent_state=rec_state,
                    conv_slots_i64=slots_i64,
                    rec_slots_i64=slots_i64,
                    is_first_layer=False,
                    reset_status=False,
                    skip_output_compact=(rows == 1),
                    compact_mhc_exit=use_compact_exit,
                )
            assert len(recorded_op_calls) == unroll
            # Status slab cleared cleanly to all-zero by kernel run (zero Fill/ViewCopy inside graph).
            assert not bool(torch.any(binding.status_slab_slice != 0).item())
            # Shared staging buffers completely untouched -> ZERO input staging copies!
            for name in ("x", "post_h_out", "post_h_post", "post_h_res"):
                assert torch.all(binding.bucket.shared_inputs[name] == -7.0)
            in_list, out_list = recorded_op_calls[-1]
            # Direct zero-copy entry pointer bindings (including compact post [rows, 4] & comb [rows, 16]).
            assert in_list[sess_mod._MC2_INPUT_INDEX["x"]].data_ptr() == residual.data_ptr()
            assert in_list[sess_mod._MC2_INPUT_INDEX["post_h_out"]].data_ptr() == hidden.data_ptr()
            assert in_list[sess_mod._MC2_INPUT_INDEX["post_h_post"]].data_ptr() == post.data_ptr()
            assert tuple(in_list[sess_mod._MC2_INPUT_INDEX["post_h_post"]].shape) == (rows, 4)
            assert in_list[sess_mod._MC2_INPUT_INDEX["post_h_res"]].data_ptr() == comb.data_ptr()
            assert tuple(in_list[sess_mod._MC2_INPUT_INDEX["post_h_res"]].shape) == (rows, 16)
            assert in_list[sess_mod._MC2_INPUT_INDEX["conv_state"]].data_ptr() == conv_state.data_ptr()
            assert in_list[sess_mod._MC2_INPUT_INDEX["recurrent_state"]].data_ptr() == rec_state.data_ptr()
            # Zero-copy exit at BOTH r=1 (view of non_status[17..18]) and r=8 (static compact outputs[17..18]).
            if rows == 1:
                assert tuple(out_list[17].shape) == (1, 128)
                assert tuple(out_list[18].shape) == (1, 128)
                assert out_p.data_ptr() == out_list[17].data_ptr()
                assert out_c.data_ptr() == out_list[18].data_ptr()
            else:
                assert tuple(out_list[17].shape) == (rows, 4)
                assert tuple(out_list[18].shape) == (rows, 16)
                assert out_p.data_ptr() == binding.bank.compact_post.data_ptr()
                assert out_c.data_ptr() == binding.bank.compact_comb.data_ptr()
            assert out_h.data_ptr() == out_list[37].data_ptr()
            assert out_r.data_ptr() == out_list[15].data_ptr()


def test_postprocess_layer_weights_and_source_contracts(monkeypatch: pytest.MonkeyPatch):
    from types import ModuleType, SimpleNamespace

    seen: list[tuple] = []
    loader_utils_mod = ModuleType("vllm.model_executor.model_loader.utils")
    loader_utils_mod.process_weights_after_loading = lambda layer, mcfg, dev: seen.append((layer, mcfg, dev))  # type: ignore[attr-defined]
    _install_stub_module(monkeypatch, "vllm.model_executor.model_loader.utils", loader_utils_mod)

    fake_layer = SimpleNamespace(name="layer4")
    fake_vc = SimpleNamespace(model_config=SimpleNamespace(dtype=torch.bfloat16))
    dev = torch.device("cpu")
    _MOD._postprocess_layer_weights(fake_layer, fake_vc, dev)
    assert seen == [(fake_layer, fake_vc.model_config, dev)]

    src = _BENCH_PATH.read_text(encoding="utf-8")
    assert "object.__new__" not in src
    assert "ascend_scheduler_config" not in src
    assert "register_ascend_customop" in src
    assert "set_default_torch_dtype" in src
    # init_distributed_environment must run inside set_current_vllm_config for create_hccl_pg_options.
    expected_block = (
        "with set_current_vllm_config(vllm_config):\n"
        "        register_ascend_customop(vllm_config)\n"
        "        init_distributed_environment("
    )
    assert expected_block in src
    # Production-parity v6 adapter flags & zero-copy graph contracts
    assert "stub_unused_diag_outputs=True" in src
    assert "zero_copy_kda_entry=True" in src
    assert "compact_mhc_boundary=True" in src
    assert "compact_mhc_exit_static=True" in src
    assert "reset_status=False" in src
    assert "reset_status=True" not in src
    assert '"graph_unroll": args.graph_unroll' in src
