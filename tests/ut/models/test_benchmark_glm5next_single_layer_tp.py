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
    assert args.route_pattern == "uniform"
    assert args.linear_num_heads == 0
    assert args.pack_v6_nz_weights is False
    assert args.tp_algorithm == "AllReduce=level0:fullmesh"
    assert args.ep_algorithm == "AlltoAll=level0:fullmesh;level1:pairwise"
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
        )
    ]
    md = _MOD.format_markdown_table(rows, title="MoE-KDA (L4) — TP16")
    assert "### MoE-KDA (L4) — TP16" in md
    assert "700.00" in md
    assert "420.00" in md
    assert "+40.0%" in md
    assert "0.999995" in md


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
    capturing_seen_during_native: list[bool] = []
    fwd_ctx = SimpleNamespace(capturing=False)
    status_checks = 0
    abort_calls: list[bool] = []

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
            self._fn = None

        def replay(self) -> None:
            pass

    @contextmanager
    def _fake_npu_stream(stream):
        del stream
        yield

    @contextmanager
    def _fake_npu_graph(graph, stream=None):
        del graph
        graph_streams.append(stream)
        yield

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

    cfg_mod = ModuleType("vllm.config")
    cfg_mod.CUDAGraphMode = SimpleNamespace(NONE="NONE", FULL="FULL")  # type: ignore[attr-defined]
    fc_mod = ModuleType("vllm.forward_context")
    fc_mod.get_forward_context = lambda: fwd_ctx  # type: ignore[attr-defined]
    asc_fc_mod = ModuleType("vllm_ascend.ascend_forward_context")
    asc_fc_mod.set_ascend_forward_context = _fake_set_ascend_fc  # type: ignore[attr-defined]
    abi_mod = ModuleType("vllm_ascend.models.glm5next.mega_kernel_abi")
    abi_mod.aligned_empty = lambda shape, dtype, device: torch.empty(shape, dtype=dtype, device=device)  # type: ignore[attr-defined]

    _install_stub_module(monkeypatch, "vllm.config", cfg_mod)
    _install_stub_module(monkeypatch, "vllm.forward_context", fc_mod)
    _install_stub_module(monkeypatch, "vllm_ascend.ascend_forward_context", asc_fc_mod)
    _install_stub_module(monkeypatch, "vllm_ascend.models.glm5next.mega_kernel_abi", abi_mod)

    monkeypatch.setattr(
        _MOD,
        "_build_decode_attn_metadata",
        lambda layer, rows, device: (
            {layer.self_attn.prefix: SimpleNamespace()},
            torch.arange(1, rows + 1, dtype=torch.int32, device=device),
        ),
    )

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

        def forward(self, positions, hidden, residual, post, comb):
            del positions
            capturing_seen_during_native.append(bool(fwd_ctx.capturing))
            return hidden, residual, post, comb

    class _FakePool:
        def abort_step(self, *, mark_failed: bool = True) -> None:
            abort_calls.append(mark_failed)

        def check_pending_statuses_local(self) -> None:
            nonlocal status_checks
            status_checks += 1

    class _FakeSession:
        def ensure_geometry(self, rows, stream, **kwargs):
            ensure_calls.append({"rows": rows, "stream": stream, **kwargs})
            return SimpleNamespace(
                bucket=SimpleNamespace(set_active_rows=lambda n: None),
                status_slab_slice=torch.zeros(16, dtype=torch.int32),
            )

        def forward_layer_graph(self, **kwargs):
            return kwargs["hidden_states"], kwargs["residual"], kwargs["post"], kwargs["comb"]

        def forward_layer(self, **kwargs):
            return kwargs["hidden_states"], kwargs["residual"], kwargs["post"], kwargs["comb"]

    layer = _FakeLayer()
    args = SimpleNamespace(
        rows=[1, 8],
        mode="both",
        seed=2026,
        skip_accuracy=False,
        warmup=1,
        trials=1,
        iters_per_trial=1,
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
    assert status_checks == 2
    assert abort_calls and all(flag is False for flag in abort_calls)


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
