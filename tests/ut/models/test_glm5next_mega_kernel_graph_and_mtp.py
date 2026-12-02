# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import ast
import importlib.util
import json
import socket
import sys
from contextlib import contextmanager
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from types import ModuleType
from types import SimpleNamespace as NS
from typing import Any
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn

REPO_ROOT = Path(__file__).resolve().parents[3]
GLM5NEXT_DIR = REPO_ROOT / "vllm_ascend/models/glm5next"


class _FakeCUDAGraphMode(Enum):
    NONE = 0
    PIECEWISE = 1
    FULL = 2
    FULL_DECODE_ONLY = 3
    FULL_AND_PIECEWISE = 4

    def requires_piecewise_compilation(self) -> bool:
        return self in (_FakeCUDAGraphMode.PIECEWISE, _FakeCUDAGraphMode.FULL_AND_PIECEWISE)

    def has_full_cudagraphs(self) -> bool:
        return self in (
            _FakeCUDAGraphMode.FULL,
            _FakeCUDAGraphMode.FULL_DECODE_ONLY,
            _FakeCUDAGraphMode.FULL_AND_PIECEWISE,
        )


def _runtime_stubs(
    attn_metadata: Any = None,
    *,
    ascend_config: Any = None,
    kv_transfer: bool = False,
    mods: dict[str, ModuleType] | None = None,
) -> dict[str, Any]:
    vllm_pkg = ModuleType("vllm")
    vllm_pkg.envs = NS()
    vllm_cfg = ModuleType("vllm.config")
    vllm_comp = ModuleType("vllm.config.compilation")
    vllm_dist = ModuleType("vllm.distributed")
    vllm_kv = ModuleType("vllm.distributed.kv_transfer")
    vllm_ps = ModuleType("vllm.distributed.parallel_state")
    vllm_fc = ModuleType("vllm.forward_context")
    vllm_comp_pkg = ModuleType("vllm.compilation")
    vllm_brk = ModuleType("vllm.compilation.breakable_cudagraph")

    class _NoopCtx:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    class _CompilationMode(Enum):
        NONE = 0
        VLLM_COMPILE = 1

    vllm_cfg.VllmConfig = Any
    vllm_cfg.CompilationMode = _CompilationMode
    vllm_cfg.set_current_vllm_config = lambda *a, **k: _NoopCtx()
    vllm_comp.CUDAGraphMode = _FakeCUDAGraphMode
    vllm_kv.has_kv_transfer_group = lambda: kv_transfer
    vllm_fc.get_forward_context = lambda: NS(attn_metadata=attn_metadata if attn_metadata is not None else {})
    vllm_fc.set_forward_context = lambda *a, **k: _NoopCtx()
    vllm_brk.is_breakable_cudagraph_enabled = lambda cfg: False

    # Parallel-state defaults for single-rank or world-group checks.
    class _GroupStub:
        def __init__(self, world: int = 1, device_group: Any = None):
            self.world_size = world
            self.device_group = device_group

    vllm_ps.get_pp_group = lambda: _GroupStub(1)
    vllm_ps.get_tp_group = lambda: _GroupStub(1)
    vllm_ps.get_ep_group = lambda: _GroupStub(1)

    vllm_ascend_cfg = ModuleType("vllm_ascend.ascend_config")
    vllm_ascend_cfg.get_ascend_config = lambda: (
        ascend_config if ascend_config is not None else NS(enable_force_eplb=False)
    )

    kda_mod = ModuleType("vllm_ascend.models.glm5next.kda")
    kda_mod.wait_for_kv_layer_from_connector = lambda prefix: None
    kda_mod.record_attention_compute_start = lambda: None
    kda_mod.maybe_save_kv_layer_to_connector = lambda prefix, out: None

    ops_pkg = ModuleType("vllm_ascend.models.glm5next.ops")
    mhc_mod = ModuleType("vllm_ascend.models.glm5next.ops.mhc_ops")
    mhc_mod.hc_contract = lambda x, n: x[:, 0, :]

    stubs: dict[str, Any] = {
        "vllm": vllm_pkg,
        "vllm.config": vllm_cfg,
        "vllm.config.compilation": vllm_comp,
        "vllm.compilation": vllm_comp_pkg,
        "vllm.compilation.breakable_cudagraph": vllm_brk,
        "vllm.distributed": vllm_dist,
        "vllm.distributed.kv_transfer": vllm_kv,
        "vllm.distributed.parallel_state": vllm_ps,
        "vllm.forward_context": vllm_fc,
        "vllm_ascend.ascend_config": vllm_ascend_cfg,
        "vllm_ascend.models.glm5next.kda": kda_mod,
        "vllm_ascend.models.glm5next.ops": ops_pkg,
        "vllm_ascend.models.glm5next.ops.mhc_ops": mhc_mod,
    }
    if mods is not None:
        for pkg in ("vllm_ascend", "vllm_ascend.models", "vllm_ascend.models.glm5next"):
            pkg_mod = ModuleType(pkg)
            pkg_mod.__path__ = [str(GLM5NEXT_DIR)]
            stubs[pkg] = pkg_mod
        for short_name, mod_obj in mods.items():
            stubs[f"vllm_ascend.models.glm5next.{short_name}"] = mod_obj
    return stubs


def _load_megakernel_modules() -> dict[str, ModuleType]:
    if importlib.util.find_spec("vllm") is not None:
        return {
            name: importlib.import_module(f"vllm_ascend.models.glm5next.{name}")
            for name in (
                "mega_kernel_abi",
                "mega_kernel_collectives",
                "mega_kernel_weights",
                "mega_kernel_scheduler",
                "mega_kernel_torch_session",
                "mega_kernel_adapter",
                "mega_kernel_graph",
                "mega_kernel_step_events",
                "mega_kernel_step_trace",
                "mega_kernel_bootstrap",
            )
        }
    modules: dict[str, ModuleType] = {}
    for pkg in ("vllm_ascend", "vllm_ascend.models", "vllm_ascend.models.glm5next"):
        mod = ModuleType(pkg)
        mod.__path__ = [str(GLM5NEXT_DIR)]
        modules[pkg] = mod
    modules.update(_runtime_stubs())
    names = (
        "mega_kernel_abi",
        "mega_kernel_collectives",
        "mega_kernel_weights",
        "mega_kernel_scheduler",
        "mega_kernel_torch_session",
        "mega_kernel_adapter",
        "mega_kernel_graph",
        "mega_kernel_step_events",
        "mega_kernel_step_trace",
        "mega_kernel_bootstrap",
    )
    loaded_by_short: dict[str, ModuleType] = {}
    for mod_name in names:
        fq = f"vllm_ascend.models.glm5next.{mod_name}"
        spec = importlib.util.spec_from_file_location(fq, GLM5NEXT_DIR / f"{mod_name}.py")
        assert spec is not None and spec.loader is not None
        loaded = importlib.util.module_from_spec(spec)
        modules[fq] = loaded
        with patch.dict(sys.modules, modules):
            spec.loader.exec_module(loaded)
        loaded_by_short[mod_name] = loaded
    return loaded_by_short


MODS = _load_megakernel_modules()


class _RecordingStream:
    def __init__(self, ptr: int) -> None:
        self.npu_stream = int(ptr)
        self.sync_calls = 0

    def synchronize(self) -> None:
        self.sync_calls += 1


class _FakeNpuEnv:
    def __init__(self, default_stream: _RecordingStream, capture_stream: _RecordingStream) -> None:
        self.default_stream = default_stream
        self.capture_stream = capture_stream
        self.active_stream = default_stream
        self.capturing = False

    def current_stream(self, device: Any = None) -> _RecordingStream:
        del device
        return self.active_stream

    def is_current_stream_capturing(self) -> bool:
        return self.capturing

    def synchronize(self, device: Any = None) -> None:
        del device

    @contextmanager
    def stream(self, target_stream: _RecordingStream):
        prev = self.active_stream
        self.active_stream = target_stream
        try:
            yield
        finally:
            self.active_stream = prev


@dataclass
class _FakeGraphDesc:
    cg_mode: Any
    num_reqs: int
    uniform_token_count: int
    num_tokens: int
    num_ubatches: int = 1
    num_active_loras: int = 0

    def __hash__(self) -> int:
        return id(self)


@dataclass
class _FakeGraphEntry:
    aclgraph: Any | None = None
    output: Any | None = None


class _FakeCudaGraphManager:
    """Simulated base CUDA/ACL graph manager with capture(self, create_forward_fn)."""

    def __init__(self, model_runner: Any, npu_env: _FakeNpuEnv, *, capture_on_capture_stream: bool = False) -> None:
        self.model_runner = model_runner
        self._npu_env = npu_env
        self._capture_on_capture_stream = capture_on_capture_stream
        self._capture_descs: dict[Any, list[_FakeGraphDesc]] = {}
        self.graphs: dict[Any, _FakeGraphEntry] = {}
        self.fallback_calls = 0

    def _capture_stream(self, desc: _FakeGraphDesc) -> _RecordingStream:
        del desc
        if self._capture_on_capture_stream:
            return self._npu_env.capture_stream
        return self._npu_env.default_stream

    def capture(self, create_forward_fn: Any, *args: Any, **kwargs: Any) -> None:
        del args, kwargs
        for mode, descs in self._capture_descs.items():
            for desc in descs:
                target_stream = self._capture_stream(desc)
                # 1. Warmup on target_stream (matches vLLM graph_capture context) or default_stream
                self._npu_env.active_stream = (
                    target_stream if self._capture_on_capture_stream else self._npu_env.default_stream
                )
                self._npu_env.capturing = False
                warmup_fn = create_forward_fn(desc, True)
                warmup_fn(mode)

                # 2. Capture on ACLGraph capture_stream
                self._npu_env.active_stream = self._npu_env.capture_stream
                self._npu_env.capturing = True
                try:
                    capture_fn = create_forward_fn(desc, False)
                    out = capture_fn(mode)
                finally:
                    self._npu_env.capturing = False
                    self._npu_env.active_stream = self._npu_env.default_stream

                def _replay(fn=capture_fn, cg_mode=mode):
                    return fn(cg_mode)

                self.graphs[desc] = _FakeGraphEntry(aclgraph=_replay, output=out)

    def run_fullgraph(self, desc: Any) -> Any:
        entry = self.graphs.get(desc)
        if entry is not None and entry.aclgraph is not None:
            return entry.aclgraph()
        self.fallback_calls += 1
        return self.model_runner.model(
            input_ids=self.model_runner.input_buffers.input_ids[: desc.num_tokens],
            positions=self.model_runner.input_buffers.positions[: desc.num_tokens],
        )


class _FakeModelAclGraphManager(_FakeCudaGraphManager):
    """Two-level subclass mirroring ModelAclGraphManager(ModelCudaGraphManager)."""

    def __init__(
        self,
        model_runner: Any,
        npu_env: _FakeNpuEnv,
        capture_descs: dict[Any, list[_FakeGraphDesc]],
        *,
        capture_on_capture_stream: bool = False,
    ) -> None:
        super().__init__(model_runner, npu_env, capture_on_capture_stream=capture_on_capture_stream)
        self._capture_descs = capture_descs
        self.released = False

    def capture(self, model: nn.Module, model_state: Any, *args: Any, **kwargs: Any) -> None:
        del args, kwargs

        def create_forward_fn(desc: _FakeGraphDesc, warmup: bool):
            del warmup
            h = self.model_runner.input_buffers.hidden_states[: desc.num_tokens]
            p = self.model_runner.input_buffers.positions[: desc.num_tokens]

            def forward_fn(cg_mode: Any):
                del cg_mode
                return model(positions=p, hidden_states=h, model_state=model_state)

            return forward_fn

        super().capture(create_forward_fn)

    def release_graphs(self) -> None:
        self.released = True
        self.graphs.clear()


class _FakeMtpDraftGraphManager(_FakeModelAclGraphManager):
    """Separate draft speculator graph manager that must stay untouched by target controller."""

    def __init__(self, model_runner: Any, npu_env: _FakeNpuEnv, speculator: Any) -> None:
        draft_desc = _FakeGraphDesc(cg_mode=_FakeCUDAGraphMode.FULL, num_reqs=4, uniform_token_count=1, num_tokens=4)
        super().__init__(model_runner, npu_env, {_FakeCUDAGraphMode.FULL: [draft_desc]})
        self.speculator = speculator
        self.draft_desc = draft_desc


class _FakeGate:
    def __init__(self) -> None:
        self.pure = True
        self.exec_mode = "full_graph"
        self.reason = "ok"
        self.actual_rows = 2
        self.physical_rows = 4
        self.tokens_per_req = 1
        self.step_cache: dict[Any, Any] = {}
        self.step_batch: Any = None
        self.forced_fallbacks: list[str] = []
        self.preflight_verdict: str | None = None

    def is_pure_decode(self, layer: Any = None) -> bool:
        del layer
        return self.pure

    def current_step_reason(self) -> str:
        return self.reason

    def execution_mode(self) -> str:
        return self.exec_mode

    def current_step_actual_rows(self) -> int:
        return self.actual_rows

    def current_step_rows(self) -> int:
        return self.physical_rows

    def current_step_tokens_per_req(self) -> int:
        return self.tokens_per_req

    def current_step_cache(self) -> dict[Any, Any]:
        return self.step_cache

    def current_step_batch(self) -> Any:
        return self.step_batch

    def force_step_fallback(self, reason: str) -> None:
        self.forced_fallbacks.append(reason)
        self.pure = False
        self.exec_mode = "unsupported"
        self.reason = reason
        self.preflight_verdict = "fallback"

    def get_step_preflight(self) -> str | None:
        return self.preflight_verdict

    def set_step_preflight(self, verdict: str) -> None:
        self.preflight_verdict = verdict

    def register_step_cleanup(self, cb: Any) -> None:
        del cb


class _FakePreparedHandle:
    def __init__(self, inputs: list[Any], outputs: list[torch.Tensor], run_cb: Any, workspace_obj: Any = None) -> None:
        self._inputs = inputs
        self._outputs = outputs
        self._run_cb = run_cb
        self.closed = False
        self.failed = False
        self._ws = torch.zeros(64, dtype=torch.uint8) if workspace_obj is None else workspace_obj

    def workspace(self) -> torch.Tensor:
        return self._ws

    def validate_bindings(self) -> None:
        return None

    def run(self) -> None:
        self._run_cb(self._inputs, self._outputs)

    def close(self) -> None:
        self.closed = True


class _FakeKdaTargetLayer(nn.Module):
    def __init__(
        self,
        layer_idx: int,
        num_hidden_layers: int,
        conv_state: torch.Tensor,
        recurrent_state: torch.Tensor,
    ) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.num_hidden_layers = num_hidden_layers
        self.n = 4
        self.layer_kind = "kda"
        self._mlp_is_moe = True
        self.mhc = True
        self.is_mtp_layer = False
        self.is_sequence_parallel = False
        self.eager_calls = 0

        self.self_attn = NS(
            prefix=f"model.layers.{layer_idx}.kda",
            pcp_size=1,
            projection_tp=None,
            use_recoverssm=False,
            local_num_heads=1,
            kv_cache=(conv_state, recurrent_state),
            _conv_state_dim_first=False,
        )
        bias = torch.zeros(288)
        router = type("AscendFusedTopKRouter", (), {})()
        router.top_k = 8
        router.scoring_func = "sigmoid"
        router.renormalize = True
        router.routed_scaling_factor = 2.5
        router.num_expert_group = 1
        router.topk_group = 1
        router.e_score_correction_bias = bias
        routed = NS(
            router=router,
            log2phy=None,
            mix_placement=False,
            _select_experts=lambda *a: None,
            moe_config=NS(swiglu_limit=10.0),
        )
        self.mlp = NS(
            enable_eplb=False,
            routed_scaling_factor=2.5,
            experts=NS(routed_experts=routed, is_internal_router=True, _compute_router_logits=lambda *a: None),
            shared_experts=NS(swiglu_limit=10.0),
            gate=NS(e_score_correction_bias=bias),
        )

    def hc_post(self, x: torch.Tensor, res: torch.Tensor, post: Any, comb: Any) -> torch.Tensor:
        del post, comb
        return res + x.unsqueeze(1)

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None = None,
        post: torch.Tensor | None = None,
        comb: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        del positions
        self.eager_calls += 1
        if self.layer_idx == self.num_hidden_layers - 1:
            return hidden_states + 10.0, None, None, None
        n = hidden_states.shape[0]
        r = hidden_states.unsqueeze(1).expand(n, 4, 4096).contiguous() if residual is None else residual
        p = torch.zeros(n, 4, 1) if post is None else post
        c = torch.zeros(n, 4, 4) if comb is None else comb
        return hidden_states + 10.0, r, p, c


class _FakeMlaLayer(nn.Module):
    def __init__(self, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.calls = 0

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None = None,
        post: torch.Tensor | None = None,
        comb: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        del positions
        self.calls += 1
        return hidden_states + 1.0, residual, post, comb


class _FakeMixedModel(nn.Module):
    def __init__(self, layer0: _FakeKdaTargetLayer, mla_layer: _FakeMlaLayer, layer2: _FakeKdaTargetLayer) -> None:
        super().__init__()
        self.layers = nn.ModuleList([layer0, mla_layer, layer2])

    def forward(
        self,
        *,
        positions: torch.Tensor | None = None,
        hidden_states: torch.Tensor | None = None,
        input_ids: torch.Tensor | None = None,
        model_state: Any = None,
        intermediate_tensors: Any = None,
        inputs_embeds: Any = None,
    ) -> torch.Tensor:
        del model_state, intermediate_tensors, inputs_embeds
        if hidden_states is None:
            assert input_ids is not None
            hidden_states = input_ids.to(torch.bfloat16).unsqueeze(-1).expand(-1, 4096).contiguous()
        if positions is None:
            positions = torch.zeros(hidden_states.shape[0], dtype=torch.int64)
        r = p = c = None
        h = hidden_states
        for layer in self.layers:
            h, r, p, c = layer(positions, h, r, p, c)
        return h


def _build_controller_harness(
    *,
    mods: dict[str, ModuleType],
    world: int = 1,
    control_group: Any = None,
    npu_env: _FakeNpuEnv | None = None,
    status_override_fn: Any = None,
    allow_prepared_capture: bool = False,
):
    abi_mod = mods["mega_kernel_abi"]
    session_mod = mods["mega_kernel_torch_session"]
    adapter_mod = mods["mega_kernel_adapter"]
    graph_mod = mods["mega_kernel_graph"]

    if npu_env is None:
        s_def = _RecordingStream(0xA100)
        s_cap = _RecordingStream(0xB200)
        npu_env = _FakeNpuEnv(s_def, s_cap)

    conv_len = 5
    cache_cap = 16
    conv0 = (torch.arange(cache_cap * conv_len * 384, dtype=torch.float32).reshape(cache_cap, conv_len, 384) % 97).to(
        torch.bfloat16
    )
    rec0 = (
        (torch.arange(cache_cap, dtype=torch.float32).view(cache_cap, 1, 1, 1) * 10.0)
        .expand(cache_cap, 1, 128, 128)
        .clone()
    )
    conv2 = (torch.arange(cache_cap * conv_len * 384, dtype=torch.float32).reshape(cache_cap, conv_len, 384) % 89).to(
        torch.bfloat16
    )
    rec2 = (
        (torch.arange(cache_cap, dtype=torch.float32).view(cache_cap, 1, 1, 1) * 5.0)
        .expand(cache_cap, 1, 128, 128)
        .clone()
    )

    layer0 = _FakeKdaTargetLayer(0, 3, conv0, rec0)
    layer1_mla = _FakeMlaLayer(1)
    layer2 = _FakeKdaTargetLayer(2, 3, conv2, rec2)
    model = _FakeMixedModel(layer0, layer1_mla, layer2)

    abi = abi_mod.ReviewedAbi(
        generated_header_sha256="a" * 64,
        protocol=abi_mod.NATIVE_SHARED_PROTOCOL,
        max_rows_per_source=16,
        max_total_rows=128,
        variable_rows=True,
        zero_rows=True,
        output_count=50,
    )
    static_weights = {
        name: torch.zeros(1)
        for name in abi_mod.MC2_INPUT_NAMES
        if name
        not in (
            "x",
            "post_h_res",
            "post_h_out",
            "post_h_post",
            "conv_state",
            "recurrent_state",
            "cu_seqlens",
            "state_indices",
            "external_route_ids",
            "external_route_weights",
        )
    }
    attrs = {k: 1 for k in abi_mod.INT_ATTR_NAMES} | {k: 1e-5 for k in abi_mod.FLOAT_ATTR_NAMES}
    attrs["stage_limit"] = 28

    idx_res = abi_mod.MC2_INPUT_NAMES.index("x")
    idx_out_in = abi_mod.MC2_INPUT_NAMES.index("post_h_out")
    idx_conv = abi_mod.MC2_INPUT_NAMES.index("conv_state")
    idx_rec = abi_mod.MC2_INPUT_NAMES.index("recurrent_state")
    idx_state_indices = abi_mod.MC2_INPUT_NAMES.index("state_indices")

    shared_ws = torch.zeros(64, dtype=torch.uint8)
    trace = {
        "warmup_runner_calls": 0,
        "prepared_capture_calls": 0,
        "op_calls": 0,
        "op_capture_calls": 0,
        "capture_state_indices_max": [],
        "seen_prepare_workspaces": [],
    }

    pool = session_mod.SharedStepBufferPool("cpu", max_cached_geometries=8, control_device="cpu")
    sessions = []
    entries = []

    def _sim_kernel(in_list: list[Any], out_list: list[torch.Tensor], layer_idx: int) -> None:
        for sidx in abi_mod.STATUS_OUTPUT_INDICES:
            out_list[sidx].zero_()
        if status_override_fn is not None:
            status_override_fn(out_list, layer_idx, trace)
        # Layer 0 receives input in x[:, 0, :], Layer 2 receives h in post_h_out
        tok = in_list[idx_res][:, 0, :] if layer_idx == 0 else in_list[idx_out_in]
        x_marker = tok[:, :384].to(torch.bfloat16)
        c_buf = in_list[idx_conv]
        r_buf = in_list[idx_rec]
        c_buf[:, 0, :].copy_(c_buf[:, 1, :])
        c_buf[:, 1, :].copy_(c_buf[:, 2, :])
        c_buf[:, 2, :].copy_(x_marker)
        r_buf.add_(tok[:, 0].to(torch.float32).view(-1, 1, 1, 1) + float(layer_idx + 1))
        out_list[37].copy_(tok + 2.0)
        out_list[15].copy_((in_list[idx_res] + 0.5).reshape(out_list[15].shape))
        out_list[17][:, :4].fill_(0.5)
        out_list[18][:, :16].fill_(0.25)

    for ordinal, layer in enumerate((layer0, layer2)):

        def _make_op(l_idx: int):
            def _op(input_list, outputs, int_attrs, float_attrs, *groups):
                del int_attrs, float_attrs, groups
                trace["op_calls"] += 1
                if npu_env.capturing:
                    trace["op_capture_calls"] += 1
                    trace["capture_state_indices_max"].append(int(input_list[idx_state_indices].max().item()))
                _sim_kernel(input_list, outputs, l_idx)
                return tuple(outputs)

            return _op

        def _make_prepare(l_idx: int):
            def _prepare(input_list, outputs, *rest):
                passed_ws = rest[-1]
                trace["seen_prepare_workspaces"].append(passed_ws)
                ws_out = shared_ws if passed_ws is None else passed_ws

                def _cb(in_list, out_list):
                    trace["warmup_runner_calls"] += 1
                    if npu_env.capturing:
                        if not allow_prepared_capture:
                            raise AssertionError("Prepared runner bound to default stream must NOT run during capture")
                        trace["prepared_capture_calls"] += 1
                    trace["capture_state_indices_max"].append(int(in_list[idx_state_indices].max().item()))
                    _sim_kernel(in_list, out_list, l_idx)

                return _FakePreparedHandle(input_list, outputs, _cb, workspace_obj=ws_out)

            return _prepare

        sc = session_mod.Mc2SessionConfig(
            opapi_path="/fake/lib.so",
            generated_header_path="/fake/hdr.h",
            reviewed_abi=abi,
            heads_per_shard=1,
            model_num_heads=world,
            local_head_range=(0, 1),
            control_group=control_group,
            tp_group=None,
            ep_group=None,
            control_device="cpu",
            tp_algorithm="ring",
            ep_algorithm="all2all",
            expert_shard_digests=("d",) * world,
            head_shard_digests=("h",) * world,
            shared_shard_digests=("s",) * world,
            model_shared_intermediate=512,
            repeatable_executor=True,
            sync_per_layer=False,
            defer_state_commit=True,
            tp_group_name="tp0",
            ep_group_name="ep0",
            ep_rank=0,
            generated_header_sha256="a" * 64,
            compute_device="cpu",
        )
        sess = session_mod.MegaKernelTorchSession(
            sc,
            lambda l_idx=layer.layer_idx: f"epoch:{l_idx}",
            op=_make_op(layer.layer_idx),
            prepare_fn=_make_prepare(layer.layer_idx),
            layer_idx=layer.layer_idx,
            layer_ordinal=ordinal,
            static_weights=static_weights,
            attrs=attrs,
            buffer_pool=pool,
        )
        sessions.append(sess)
        backend = adapter_mod.MegaKernelModelBackend(
            sess,
            static_weights,
            attrs,
            lambda actual_l, decode: abi_mod.StepIdentity(actual_l.layer_idx, 1, "b" * 64, "c" * 64),
        )
        entries.append((layer, backend))

    gate = _FakeGate()
    coord = adapter_mod.StepDecodeCoordinator(
        gate=gate,
        pool=pool,
        control_device="cpu",
        control_group=control_group,
        layer_entries=entries,
        defer_state_commit=True,
    )
    input_buffers = NS(
        hidden_states=torch.zeros((128, 4096), dtype=torch.bfloat16),
        positions=torch.zeros(128, dtype=torch.int64),
        input_ids=torch.ones(128, dtype=torch.int64),
    )
    model_state = NS(
        attn_metadata={},
        prepare_inputs=lambda batch, req_states: {"hidden_states": batch.hidden_states},
        prepare_dummy_inputs=lambda nr, nt: {},
    )
    runner = NS(
        model=model,
        model_state=model_state,
        req_states=None,
        input_buffers=input_buffers,
        vllm_config=NS(
            speculative_config=NS(enable_adaptive_verification=False, num_speculative_tokens=3),
            cache_config=NS(use_replayssm=False),
        ),
        cudagraph_manager=None,
        dp_size=1,
        max_num_reqs=16,
    )

    controller = graph_mod.MegaKernelGraphController(
        runner=runner,
        gate=gate,
        coordinator=coord,
        pool=pool,
        layer_entries=entries,
        abi=abi,
        world=world,
        control_device="cpu",
        control_group=control_group,
        manager_cls=_FakeModelAclGraphManager,
    )
    for layer, backend in entries:
        adapter_mod.DecodeLayerAdapter(
            backend,
            lambda layer_obj, e: e is None,
            gate.execution_mode,
            gate.is_pure_decode,
            coordinator=coord,
        ).install(layer, use_custom_op=False, graph_controller=controller)
    controller.install()

    return NS(
        model=model,
        layer0=layer0,
        layer1_mla=layer1_mla,
        layer2=layer2,
        pool=pool,
        sessions=sessions,
        entries=entries,
        gate=gate,
        coord=coord,
        runner=runner,
        controller=controller,
        npu_env=npu_env,
        trace=trace,
        conv0=conv0,
        rec0=rec0,
        conv2=conv2,
        rec2=rec2,
    )


def _set_non_spec_metadata(h: Any, *, active_rows: int, padded_rows: int, conv_slots: list[int], rec_slots: list[int]):
    meta = {
        f"model.layers.{layer_obj.layer_idx}.kda": NS(
            num_prefills=0,
            num_spec_decodes=0,
            num_decodes=active_rows,
            num_actual_tokens=active_rows,
            num_decode_tokens=active_rows,
            non_spec_query_start_loc=torch.arange(active_rows + 1, dtype=torch.int32),
            non_spec_state_indices_tensor=torch.tensor(rec_slots, dtype=torch.int32),
            non_spec_decode_metadata=NS(causal_conv1d=NS(cache_indices=torch.tensor(conv_slots, dtype=torch.int32))),
            pcp_context=None,
        )
        for layer_obj in (h.layer0, h.layer2)
    }
    h.runner.model_state.attn_metadata = meta
    h.gate.pure = True
    h.gate.exec_mode = "full_graph"
    h.gate.actual_rows = active_rows
    h.gate.physical_rows = padded_rows
    h.gate.tokens_per_req = 1
    h.gate.step_cache = {}
    return meta


def _set_spec_metadata(
    h: Any,
    *,
    active_rows: int,
    padded_rows: int,
    tokens_per_req: int,
    conv_slots: list[int],
    spec_rec_slots: list[list[int]],
    accepted: list[int],
):
    actual_tokens = active_rows * tokens_per_req
    meta = {
        f"model.layers.{layer_obj.layer_idx}.kda": NS(
            num_prefills=0,
            num_decodes=0,
            num_spec_decodes=active_rows,
            num_actual_tokens=actual_tokens,
            num_spec_decode_tokens=actual_tokens,
            spec_query_start_loc=torch.arange(0, actual_tokens + 1, tokens_per_req, dtype=torch.int32),
            spec_state_indices_tensor=torch.tensor(spec_rec_slots, dtype=torch.int32),
            spec_token_indx=torch.arange(actual_tokens, dtype=torch.int32),
            non_spec_token_indx=torch.empty(0, dtype=torch.int32),
            num_accepted_tokens=torch.tensor(accepted, dtype=torch.int32),
            spec_decode_metadata=NS(
                spec_causal_conv1d=NS(
                    cache_indices=torch.tensor(conv_slots, dtype=torch.int32),
                    num_accepted_tokens=torch.tensor(accepted, dtype=torch.int32),
                )
            ),
            pcp_context=None,
        )
        for layer_obj in (h.layer0, h.layer2)
    }
    h.runner.model_state.attn_metadata = meta
    h.gate.pure = True
    h.gate.exec_mode = "full_graph"
    h.gate.actual_rows = active_rows
    h.gate.physical_rows = padded_rows
    h.gate.tokens_per_req = tokens_per_req
    h.gate.step_cache = {}
    return meta


def test_full_graph_end_to_end_capture_replay_mtp_fallback_and_draft_isolation() -> None:
    orig_base_capture = _FakeCudaGraphManager.capture
    orig_mgr_capture = _FakeModelAclGraphManager.capture
    orig_mgr_run = _FakeModelAclGraphManager.run_fullgraph
    orig_mgr_release = _FakeModelAclGraphManager.release_graphs

    h = _build_controller_harness(mods=MODS, world=1, control_group=None)
    desc_t1 = _FakeGraphDesc(_FakeCUDAGraphMode.FULL, num_reqs=4, uniform_token_count=1, num_tokens=4)
    desc_t2 = _FakeGraphDesc(_FakeCUDAGraphMode.FULL, num_reqs=4, uniform_token_count=2, num_tokens=8)
    desc_big = _FakeGraphDesc(_FakeCUDAGraphMode.FULL, num_reqs=128, uniform_token_count=1, num_tokens=128)
    capture_descs = {_FakeCUDAGraphMode.FULL: [desc_t1, desc_t2, desc_big]}

    target_mgr = _FakeModelAclGraphManager(h.runner, h.npu_env, capture_descs)
    h.runner.cudagraph_manager = target_mgr
    mtp_draft_mgr = _FakeMtpDraftGraphManager(h.runner, h.npu_env, speculator=object())

    conv0_init = h.conv0.clone()
    rec0_init = h.rec0.clone()
    conv2_init = h.conv2.clone()
    rec2_init = h.rec2.clone()

    # Keep runtime stubs active during capture/replay/fallback.
    stubs = _runtime_stubs(mods=MODS)
    with (
        patch.dict(sys.modules, stubs),
        patch.object(torch, "npu", h.npu_env, create=True),
        patch.object(torch.distributed, "all_reduce", side_effect=lambda *a, **k: None),
    ):
        try:
            # During warmup/capture, gate returns True only on eligible descs
            # (non-eligible falls back to eager original).
            h.gate.pure = False
            h.runner.input_buffers.hidden_states.fill_(3.0)
            target_mgr.capture(h.model, h.runner.model_state)

            # Assertions right after capture:
            assert desc_t1 in h.controller._plans
            assert desc_t2 in h.controller._plans
            assert desc_big not in h.controller._plans  # oversized skipped cleanly
            assert target_mgr.graphs[desc_t1] is not None
            assert target_mgr.graphs[desc_t2] is not None
            assert target_mgr.graphs[desc_big] is not None
            # Warmup used prepared runner on default stream, capture used direct op on capture stream!
            assert h.trace["warmup_runner_calls"] > 0
            assert h.trace["op_capture_calls"] > 0
            # Every warmup/capture launch saw state_indices == -1
            assert max(h.trace["capture_state_indices_max"]) == -1
            # Zero stream synchronizations during capture
            assert h.npu_env.default_stream.sync_calls == 0
            assert h.npu_env.capture_stream.sync_calls == 0
            # Zero KV mutation during capture
            assert torch.equal(h.conv0, conv0_init)
            assert torch.equal(h.rec0, rec0_init)
            assert torch.equal(h.conv2, conv2_init)
            assert torch.equal(h.rec2, rec2_init)
            # Geometry buckets pinned and spec rec pool reserved for T=2, B_pad=4
            key_4 = (4, h.npu_env.default_stream.npu_stream)
            assert h.pool._buckets[key_4].pinned is True
            for sess in h.sessions:
                assert sess._spec_rec_pool is not None
                assert sess._spec_rec_pool_shape == (4, 2)

            # Verify draft graph manager (Glm5NextMTP mock) stays untouched by MegaKernelGraphController
            assert not h.controller._is_target_manager(mtp_draft_mgr)
            plans_before_draft = len(h.controller._plans)
            mtp_draft_mgr.capture(h.model, h.runner.model_state)
            assert len(h.controller._plans) == plans_before_draft
            mtp_draft_mgr.run_fullgraph(mtp_draft_mgr.draft_desc)
            assert h.layer0._megakernel_stats["hits"] == 0

            # 1) Replay (B_pad=4, T=1) with actual_rows=2 -> active-only KV commits + untouched slot 0
            _set_non_spec_metadata(h, active_rows=2, padded_rows=4, conv_slots=[3, 7], rec_slots=[2, 5])
            h.runner.input_buffers.hidden_states[:4].zero_()
            h.runner.input_buffers.hidden_states[0].fill_(6.0)
            h.runner.input_buffers.hidden_states[1].fill_(8.0)
            mla_before = h.layer1_mla.calls
            target_mgr.run_fullgraph(desc_t1)
            assert h.layer1_mla.calls == mla_before + 1
            assert h.layer0._megakernel_stats["hits"] == 1
            assert h.layer2._megakernel_stats["hits"] == 1

            # Active conv slots 3, 7 shifted with row markers 6.0 and 8.0; inactive slots (including 0) untouched
            exp_c0_r0 = torch.stack([conv0_init[3, 1], conv0_init[3, 2], torch.full((384,), 6.0, dtype=torch.bfloat16)])
            exp_c0_r1 = torch.stack([conv0_init[7, 1], conv0_init[7, 2], torch.full((384,), 8.0, dtype=torch.bfloat16)])
            assert torch.equal(h.conv0[3, :3], exp_c0_r0)
            assert torch.equal(h.conv0[7, :3], exp_c0_r1)
            assert torch.equal(h.rec0[2], rec0_init[2] + 6.0 + 1.0)
            assert torch.equal(h.rec0[5], rec0_init[5] + 8.0 + 1.0)
            for s in range(16):
                if s not in (3, 7):
                    assert torch.equal(h.conv0[s], conv0_init[s])
                if s not in (2, 5):
                    assert torch.equal(h.rec0[s], rec0_init[s])

            # 2) Replay (B_pad=4, T=2) with actual_rows=2 and num_accepted_tokens=[1, 2]
            conv0_pre_mtp = h.conv0.clone()
            rec0_pre_mtp = h.rec0.clone()
            _set_spec_metadata(
                h,
                active_rows=2,
                padded_rows=4,
                tokens_per_req=2,
                conv_slots=[4, 8],
                spec_rec_slots=[[1, 6], [9, 11]],
                accepted=[1, 2],
            )
            h.runner.input_buffers.hidden_states[:8].zero_()
            h.runner.input_buffers.hidden_states[0].fill_(11.0)  # req 0 tok 0
            h.runner.input_buffers.hidden_states[1].fill_(12.0)  # req 0 tok 1
            h.runner.input_buffers.hidden_states[2].fill_(21.0)  # req 1 tok 0
            h.runner.input_buffers.hidden_states[3].fill_(22.0)  # req 1 tok 1
            target_mgr.run_fullgraph(desc_t2)
            assert h.layer0._megakernel_stats["hits"] == 2
            # offsets = accepted - 1 = [0, 1] -> row 0 reads [0:3], row 1 reads [1:4]
            assert torch.equal(
                h.conv0[4, :4],
                torch.stack(
                    [
                        conv0_pre_mtp[4, 1],
                        conv0_pre_mtp[4, 2],
                        torch.full((384,), 11.0, dtype=torch.bfloat16),
                        torch.full((384,), 12.0, dtype=torch.bfloat16),
                    ]
                ),
            )
            assert torch.equal(
                h.conv0[8, :4],
                torch.stack(
                    [
                        conv0_pre_mtp[8, 2],
                        conv0_pre_mtp[8, 3],
                        torch.full((384,), 21.0, dtype=torch.bfloat16),
                        torch.full((384,), 22.0, dtype=torch.bfloat16),
                    ]
                ),
            )
            # Row 0: rec init from slot spec_rec_slots[0, 0]=1 -> snap0 in slot 1, snap1 in slot 6
            assert torch.equal(h.rec0[1], rec0_pre_mtp[1] + 11.0 + 1.0)
            assert torch.equal(h.rec0[6], rec0_pre_mtp[1] + 11.0 + 1.0 + 12.0 + 1.0)
            # Row 1: rec init from slot spec_rec_slots[1, 1]=11 -> snap0 in slot 9, snap1 in slot 11
            assert torch.equal(h.rec0[9], rec0_pre_mtp[11] + 21.0 + 1.0)
            assert torch.equal(h.rec0[11], rec0_pre_mtp[11] + 21.0 + 1.0 + 22.0 + 1.0)
            for s in range(16):
                if s not in (4, 8):
                    assert torch.equal(h.conv0[s], conv0_pre_mtp[s])
                if s not in (1, 6, 9, 11):
                    assert torch.equal(h.rec0[s], rec0_pre_mtp[s])

            # 3) Ineligible step hitting run_fullgraph (prefill_runs_as_decode) -> eager fallback
            conv0_pre_fb = h.conv0.clone()
            rec0_pre_fb = h.rec0.clone()
            h.gate.pure = False
            h.gate.reason = "prefill disguised as decode"
            h.gate.step_batch = NS(
                hidden_states=torch.full((4, 4096), 2.0, dtype=torch.bfloat16),
                input_ids=torch.ones(4, dtype=torch.int64),
                positions=torch.zeros(4, dtype=torch.int64),
                is_padding=None,
            )
            out_fb = target_mgr.run_fullgraph(desc_t1)
            assert h.gate.forced_fallbacks == ["full_graph_eager_fallback"]
            assert h.layer0._megakernel_stats["group_fallback"] == 1
            assert h.layer2._megakernel_stats["group_fallback"] == 1
            assert h.layer0.eager_calls >= 1
            assert h.layer2.eager_calls >= 1
            # Original eager layers add 10 (L0) + 1 (MLA) + 10 (L2) = 23.0 on input 2.0
            torch.testing.assert_close(out_fb, torch.full((4, 4096), 23.0, dtype=torch.bfloat16))
            assert torch.equal(h.conv0, conv0_pre_fb)
            assert torch.equal(h.rec0, rec0_pre_fb)

            # 4) Release graphs unpins geometry buckets and clears plans
            target_mgr.release_graphs()
            assert len(h.controller._plans) == 0
            assert not any(b.pinned for b in h.pool._buckets.values())

            # 5) Close uninstalls all hooks cleanly
            h.controller.close()
            assert _FakeModelAclGraphManager.capture is orig_mgr_capture
            assert _FakeModelAclGraphManager.run_fullgraph is orig_mgr_run
            assert _FakeModelAclGraphManager.release_graphs is orig_mgr_release
            assert _FakeCudaGraphManager.capture is orig_base_capture
        finally:
            for sess in h.sessions:
                sess.close()


def test_same_stream_capture_reuses_prepared_runner_and_shared_pools() -> None:
    h = _build_controller_harness(mods=MODS, world=1, control_group=None, allow_prepared_capture=True)
    desc_4 = _FakeGraphDesc(_FakeCUDAGraphMode.FULL, num_reqs=4, uniform_token_count=1, num_tokens=4)
    desc_2 = _FakeGraphDesc(_FakeCUDAGraphMode.FULL, num_reqs=2, uniform_token_count=1, num_tokens=2)
    capture_descs = {_FakeCUDAGraphMode.FULL: [desc_4, desc_2]}

    target_mgr = _FakeModelAclGraphManager(h.runner, h.npu_env, capture_descs, capture_on_capture_stream=True)
    h.runner.cudagraph_manager = target_mgr

    conv0_init = h.conv0.clone()
    rec0_init = h.rec0.clone()
    stubs = _runtime_stubs(mods=MODS)
    with (
        patch.dict(sys.modules, stubs),
        patch.object(torch, "npu", h.npu_env, create=True),
        patch.object(torch.distributed, "all_reduce", side_effect=lambda *a, **k: None),
    ):
        try:
            h.gate.pure = False
            h.runner.input_buffers.hidden_states.fill_(2.0)
            target_mgr.capture(h.model, h.runner.model_state)

            # Both warmup and capture ran on capture_stream using PreparedMegaKernelMc2::Run (zero op calls!).
            assert h.trace["op_calls"] == 0
            assert h.trace["prepared_capture_calls"] == 4  # 2 layers x 2 graph sizes
            assert h.trace["warmup_runner_calls"] == 8  # 2 warmup + 2 capture x 2 layers
            assert max(h.trace["capture_state_indices_max"]) == -1

            plan_4 = h.controller._plans[desc_4]
            plan_2 = h.controller._plans[desc_2]
            assert plan_4.stream_ptr == h.npu_env.capture_stream.npu_stream
            assert plan_2.stream_ptr == h.npu_env.capture_stream.npu_stream

            # Only the very first prepare received workspace=None;
            # every subsequent prepare reused pool.shared_workspace.
            seen_ws = h.trace["seen_prepare_workspaces"]
            assert seen_ws[0] is None
            assert h.pool.shared_workspace is not None
            assert all(ws is h.pool.shared_workspace for ws in seen_ws[1:])

            # Provisional conv/rec buffers share one aligned backing pool per layer across graph sizes 4 and 2.
            for layer_idx in (0, 2):
                b4 = plan_4.layer_bindings[layer_idx]
                b2 = plan_2.layer_bindings[layer_idx]
                assert b4.prov_conv.data_ptr() == b2.prov_conv.data_ptr()
                assert b4.prov_rec.data_ptr() == b2.prov_rec.data_ptr()

            # Replay desc_4 (active_rows=3) and desc_2 (active_rows=1) and verify exact KV commits.
            _set_non_spec_metadata(h, active_rows=3, padded_rows=4, conv_slots=[2, 6, 9], rec_slots=[1, 4, 8])
            for r, val in enumerate((5.0, 7.0, 9.0)):
                h.runner.input_buffers.hidden_states[r].fill_(val)
            target_mgr.run_fullgraph(desc_4)

            assert torch.equal(h.rec0[1], rec0_init[1] + 5.0 + 1.0)
            assert torch.equal(h.rec0[4], rec0_init[4] + 7.0 + 1.0)
            assert torch.equal(h.rec0[8], rec0_init[8] + 9.0 + 1.0)
            assert torch.equal(
                h.conv0[2, :3],
                torch.stack([conv0_init[2, 1], conv0_init[2, 2], torch.full((384,), 5.0, dtype=torch.bfloat16)]),
            )

            rec0_after_4 = h.rec0.clone()
            conv0_after_4 = h.conv0.clone()
            _set_non_spec_metadata(h, active_rows=1, padded_rows=2, conv_slots=[10], rec_slots=[12])
            h.runner.input_buffers.hidden_states[0].fill_(13.0)
            target_mgr.run_fullgraph(desc_2)

            assert torch.equal(h.rec0[12], rec0_after_4[12] + 13.0 + 1.0)
            assert torch.equal(
                h.conv0[10, :3],
                torch.stack(
                    [conv0_after_4[10, 1], conv0_after_4[10, 2], torch.full((384,), 13.0, dtype=torch.bfloat16)]
                ),
            )
            assert torch.equal(h.rec0[0], rec0_init[0])
            assert torch.equal(h.conv0[0], conv0_init[0])
        finally:
            h.controller.close()
            for sess in h.sessions:
                sess.close()


def _gloo_graph_worker(rank: int, world_size: int, port: int, scenario: str, result_dir: str) -> None:
    mods = _load_megakernel_modules()
    collectives_mod = mods["mega_kernel_collectives"]
    stubs = _runtime_stubs(mods=mods)
    dist.init_process_group(
        backend="gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=world_size,
    )
    payload: dict[str, Any] = {}
    try:
        if scenario == "capture_agree_and_disagree":
            h = _build_controller_harness(mods=mods, world=world_size, control_group=dist.group.WORLD)
            stream = h.npu_env.default_stream
            with patch.dict(sys.modules, stubs), patch.object(torch, "npu", h.npu_env, create=True):
                desc_ok = _FakeGraphDesc(_FakeCUDAGraphMode.FULL, num_reqs=4, uniform_token_count=1, num_tokens=4)
                plan = h.controller.prepare_capture_plan(desc_ok, stream)
                payload["agreed_pinned"] = bool(plan is not None and plan.bucket.pinned)

                # Rank 1 makes one layer ineligible (EPLB enabled) while Rank 0 stays eligible
                desc_2 = _FakeGraphDesc(_FakeCUDAGraphMode.FULL, num_reqs=4, uniform_token_count=2, num_tokens=8)
                if rank == 1:
                    h.layer0.mlp.enable_eplb = True
                plan_rej = h.controller.prepare_capture_plan(desc_2, stream)
                payload["rejected_on_both"] = plan_rej is None
                if rank == 1:
                    h.layer0.mlp.enable_eplb = False

                # Geometry disagreement across ranks raises MegaKernelCollectiveError on both ranks
                desc_mismatch = _FakeGraphDesc(
                    _FakeCUDAGraphMode.FULL,
                    num_reqs=4 if rank == 0 else 8,
                    uniform_token_count=1,
                    num_tokens=4 if rank == 0 else 8,
                )
                try:
                    h.controller.prepare_capture_plan(desc_mismatch, stream)
                    payload["disagree_raised"] = False
                except collectives_mod.MegaKernelCollectiveError:
                    payload["disagree_raised"] = True
            h.controller.close()
            for s in h.sessions:
                s.close()

        elif scenario == "replay_mixed_eligibility_fallback":
            h = _build_controller_harness(mods=mods, world=world_size, control_group=dist.group.WORLD)
            desc = _FakeGraphDesc(_FakeCUDAGraphMode.FULL, num_reqs=4, uniform_token_count=1, num_tokens=4)
            mgr = _FakeModelAclGraphManager(h.runner, h.npu_env, {_FakeCUDAGraphMode.FULL: [desc]})
            h.runner.cudagraph_manager = mgr
            conv0_init = h.conv0.clone()
            rec0_init = h.rec0.clone()
            with patch.dict(sys.modules, stubs), patch.object(torch, "npu", h.npu_env, create=True):
                h.gate.pure = False
                mgr.capture(h.model, h.runner.model_state)

                _set_non_spec_metadata(h, active_rows=2, padded_rows=4, conv_slots=[3, 7], rec_slots=[2, 5])
                if rank == 1:
                    # Simulate Rank 1 hitting prefill_runs_as_decode while Rank 0 thinks step is pure decode
                    h.gate.pure = False
                    h.gate.reason = "prefill_runs_as_decode"
                h.gate.step_batch = NS(
                    hidden_states=torch.full((4, 4096), 2.0, dtype=torch.bfloat16),
                    input_ids=torch.ones(4, dtype=torch.int64),
                    positions=torch.zeros(4, dtype=torch.int64),
                    is_padding=None,
                )
                out = mgr.run_fullgraph(desc)
                payload["group_fallback"] = h.layer0._megakernel_stats["group_fallback"]
                payload["hits"] = h.layer0._megakernel_stats["hits"]
                payload["eager_calls"] = h.layer0.eager_calls
                payload["out_mean"] = float(out.float().mean().item())
                payload["kv_unchanged"] = bool(torch.equal(h.conv0, conv0_init) and torch.equal(h.rec0, rec0_init))
            h.controller.close()
            for s in h.sessions:
                s.close()

        elif scenario == "replay_nonzero_status_aborts_both_ranks":
            # Build harness first, inject nonzero status ONLY during replay (not capture) via closure flag.
            in_replay = [False]

            def _status_fn(out_list: list[torch.Tensor], layer_idx: int, trace: dict[str, Any]) -> None:
                del layer_idx, trace
                if in_replay[0] and rank == 1:
                    out_list[49].fill_(7)

            h = _build_controller_harness(
                mods=mods, world=world_size, control_group=dist.group.WORLD, status_override_fn=_status_fn
            )
            desc = _FakeGraphDesc(_FakeCUDAGraphMode.FULL, num_reqs=4, uniform_token_count=1, num_tokens=4)
            mgr = _FakeModelAclGraphManager(h.runner, h.npu_env, {_FakeCUDAGraphMode.FULL: [desc]})
            h.runner.cudagraph_manager = mgr
            conv0_init = h.conv0.clone()
            rec0_init = h.rec0.clone()
            with patch.dict(sys.modules, stubs), patch.object(torch, "npu", h.npu_env, create=True):
                h.gate.pure = False
                mgr.capture(h.model, h.runner.model_state)

                _set_non_spec_metadata(h, active_rows=2, padded_rows=4, conv_slots=[3, 7], rec_slots=[2, 5])
                in_replay[0] = True
                try:
                    mgr.run_fullgraph(desc)
                    payload["collective_error"] = False
                except collectives_mod.MegaKernelCollectiveError:
                    payload["collective_error"] = True
                payload["kv_unchanged"] = bool(torch.equal(h.conv0, conv0_init) and torch.equal(h.rec0, rec0_init))
            h.controller.close()
            for s in h.sessions:
                s.close()
    finally:
        (Path(result_dir) / f"rank_{rank}.json").write_text(json.dumps(payload), encoding="utf-8")
        dist.destroy_process_group()


def _free_tcp_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


@pytest.mark.parametrize(
    "scenario",
    [
        "capture_agree_and_disagree",
        "replay_mixed_eligibility_fallback",
        "replay_nonzero_status_aborts_both_ranks",
    ],
)
def test_multi_rank_gloo_full_graph_consensus(tmp_path: Path, scenario: str) -> None:
    port = _free_tcp_port()
    mp.spawn(_gloo_graph_worker, args=(2, port, scenario, str(tmp_path)), nprocs=2, join=True)
    r0 = json.loads((tmp_path / "rank_0.json").read_text(encoding="utf-8"))
    r1 = json.loads((tmp_path / "rank_1.json").read_text(encoding="utf-8"))

    if scenario == "capture_agree_and_disagree":
        assert r0 == {"agreed_pinned": True, "rejected_on_both": True, "disagree_raised": True}
        assert r1 == r0
    elif scenario == "replay_mixed_eligibility_fallback":
        assert r0["group_fallback"] == 1 and r1["group_fallback"] == 1
        assert r0["hits"] == 0 and r1["hits"] == 0
        assert r0["eager_calls"] >= 1 and r1["eager_calls"] >= 1
        assert r0["kv_unchanged"] is True and r1["kv_unchanged"] is True
    else:
        assert r0 == {"collective_error": True, "kv_unchanged": True}
        assert r1 == r0


def test_platform_splitting_ops_setup_compile_backend(tmp_path: Path) -> None:
    del tmp_path
    platform_path = REPO_ROOT / "vllm_ascend/platform.py"
    source = platform_path.read_text(encoding="utf-8")
    tree = ast.parse(source)
    fn_node = next(
        node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "_setup_compile_backend"
    )
    mod_ast = ast.Module(body=[fn_node], type_ignores=[])
    ns: dict[str, Any] = {
        "VllmConfig": Any,
        "pad_num_tokens": lambda n, cfg, shared_dp: n,
        "update_cudagraph_capture_sizes": lambda cfg, sizes: None,
        "logger": NS(info=lambda *a, **k: None),
    }
    stubs = _runtime_stubs()
    exec(compile(mod_ast, str(platform_path), "exec"), ns)
    setup_fn = ns["_setup_compile_backend"]

    class _CompCfg:
        def __init__(self, cg_mode: Any):
            self.cudagraph_mode = cg_mode
            self.mode = stubs["vllm.config"].CompilationMode.VLLM_COMPILE
            self.splitting_ops: list[str] = []
            self.cudagraph_capture_sizes = [4]
            self.max_cudagraph_capture_size = 4
            self.prefill_cudagraph_capture_token_sizes = None

        def _set_cudagraph_sizes(self):
            return None

        def set_splitting_ops_for_v1(self, **kwargs):
            del kwargs
            self.splitting_ops.extend(["vllm::unified_attention"])

    def _cfg(cg_mode: Any, kernel_cfg: str | None):
        return NS(
            compilation_config=_CompCfg(cg_mode),
            additional_config={
                "decode_layer_kernel_config_path": kernel_cfg,
                "ascend_compilation_config": {},
            },
            scheduler_config=NS(max_num_batched_tokens=16, max_num_scheduled_tokens=16),
            model_config=NS(enforce_eager=False),
            parallel_config=NS(
                tensor_parallel_size=1,
                all2all_backend="allgather_reducescatter",
                data_parallel_size=1,
            ),
            _set_cudagraph_sizes=lambda: None,
            get_decode_cudagraph_query_lens=lambda *a: [1],
            uniform_decode_query_len=1,
        )

    with patch.dict(sys.modules, stubs):
        cfg_pw_on = _cfg(_FakeCUDAGraphMode.PIECEWISE, "/tmp/mc2.json")
        setup_fn(cfg_pw_on, "vllm_ascend.compilation.backend")
        assert "vllm::glm5next_megakernel_layer_forward_with_output" in cfg_pw_on.compilation_config.splitting_ops
        assert "vllm::glm5next_megakernel_final_layer_forward_with_output" in cfg_pw_on.compilation_config.splitting_ops

        cfg_pw_off = _cfg(_FakeCUDAGraphMode.PIECEWISE, None)
        setup_fn(cfg_pw_off, "vllm_ascend.compilation.backend")
        assert "vllm::glm5next_megakernel_layer_forward_with_output" not in cfg_pw_off.compilation_config.splitting_ops

        cfg_full = _cfg(_FakeCUDAGraphMode.FULL, "/tmp/mc2.json")
        setup_fn(cfg_full, "vllm_ascend.compilation.backend")
        assert cfg_full.compilation_config.splitting_ops == []


def test_step_trace_and_bootstrap_graph_mode_validation(tmp_path: Path) -> None:
    step_trace_mod = MODS["mega_kernel_step_trace"]
    bootstrap_mod = MODS["mega_kernel_bootstrap"]
    stubs = _runtime_stubs(mods=MODS)
    npu_env = _FakeNpuEnv(_RecordingStream(1), _RecordingStream(2))
    npu_env.current_device = lambda: 0  # type: ignore[attr-defined]
    npu_env.Event = lambda enable_timing=True: NS()  # type: ignore[attr-defined]

    class _DummyRunner:
        def prepare_inputs(self, scheduler_output, batch_req_state, batch_desc, num_active_loras=0):
            return None

        def execute_model(self, scheduler_output, dummy_run=False, is_profile=False):
            return None

    gate = NS(set_step_agreement=lambda fn: None, step_id=lambda: 1, is_pure_decode=lambda: False)
    trace_cfg = NS(
        decode_step_output_join_attested=True,
        decode_step_target_requests=4,
        decode_step_trace_dir=str(tmp_path / "trace"),
        decode_step_trace_label="test",
    )

    with (
        patch.dict(sys.modules, stubs),
        patch.object(torch, "npu", npu_env, create=True),
        patch.object(dist, "is_initialized", return_value=True),
        patch.object(dist, "get_world_size", return_value=1),
        patch.object(dist, "get_rank", return_value=0),
        patch.object(dist, "get_process_group_ranks", return_value=[0]),
        patch.object(dist, "new_group", return_value=None),
    ):
        for mode_name in ("NONE", "PIECEWISE", "FULL", "FULL_DECODE_ONLY", "FULL_AND_PIECEWISE"):
            runner = _DummyRunner()
            runner.device = torch.device("cpu")
            runner.vllm_config = NS(
                model_config=NS(enforce_eager=(mode_name == "NONE")),
                compilation_config=NS(cudagraph_mode=NS(name=mode_name)),
            )
            hook = step_trace_mod.install_decode_step_trace(runner, gate, trace_cfg, group_agreed=True)
            hook.uninstall()

        # Inconsistent enforce_eager=True + FULL fails
        bad_runner = _DummyRunner()
        bad_runner.vllm_config = NS(
            model_config=NS(enforce_eager=True),
            compilation_config=NS(cudagraph_mode=NS(name="FULL")),
        )
        with pytest.raises(ValueError, match="inconsistent enforce_eager"):
            step_trace_mod.install_decode_step_trace(bad_runner, gate, trace_cfg, group_agreed=True)

        # Unsupported mode fails
        bad_runner.vllm_config = NS(
            model_config=NS(enforce_eager=False),
            compilation_config=NS(cudagraph_mode=NS(name="UNKNOWN")),
        )
        with pytest.raises(ValueError, match="unsupported cudagraph_mode"):
            step_trace_mod.install_decode_step_trace(bad_runner, gate, trace_cfg, group_agreed=True)

        # Bootstrap validation rejects unsupported cudagraph_mode and enforce_eager=True + FULL/PIECEWISE
        cfg_file = tmp_path / "mc2_cfg.json"
        cfg_file.write_text(
            json.dumps(
                {
                    "reviewed_generated_header": True,
                    "expert_postprocessed": True,
                    "weights_and_groups_static_for_process": True,
                }
            ),
            encoding="utf-8",
        )
        bootstrap_mod.install_runner_hooks(_DummyRunner)
        real_device = torch.device
        try:
            with (
                patch.object(bootstrap_mod, "agree_or_abort", lambda *a, **k: None),
                patch.object(
                    bootstrap_mod.torch,
                    "device",
                    lambda *a, **k: real_device("cpu") if a and a[0] == "npu" else real_device(*a, **k),
                ),
            ):
                bs_runner = _DummyRunner()
                bs_runner.vllm_config = NS(
                    model_config=NS(enforce_eager=False),
                    compilation_config=NS(cudagraph_mode=NS(name="BOGUS")),
                )
                with pytest.raises(ValueError, match="unsupported cudagraph_mode"):
                    bootstrap_mod.bootstrap(bs_runner, str(cfg_file))

                for cg in ("FULL", "PIECEWISE"):
                    bs_runner.vllm_config = NS(
                        model_config=NS(enforce_eager=True),
                        compilation_config=NS(cudagraph_mode=NS(name=cg)),
                    )
                    with pytest.raises(ValueError, match="inconsistent enforce_eager=True"):
                        bootstrap_mod.bootstrap(bs_runner, str(cfg_file))
        finally:
            bootstrap_mod.uninstall_runner_hooks()


def test_full_graph_multi_kv_group_slots_and_mtp(caplog: Any) -> None:
    h = _build_controller_harness(mods=MODS, world=1, control_group=None, allow_prepared_capture=True)
    h.runner.kv_cache_config = NS(
        kv_cache_groups=[
            NS(layer_names=["model.layers.0.kda"]),
            NS(layer_names=["model.layers.2.kda"]),
        ]
    )
    desc_t1 = _FakeGraphDesc(_FakeCUDAGraphMode.FULL, num_reqs=4, uniform_token_count=1, num_tokens=4)
    desc_t2 = _FakeGraphDesc(_FakeCUDAGraphMode.FULL, num_reqs=4, uniform_token_count=2, num_tokens=8)
    mgr = _FakeModelAclGraphManager(
        h.runner,
        h.npu_env,
        {_FakeCUDAGraphMode.FULL: [desc_t1, desc_t2]},
        capture_on_capture_stream=True,
    )
    h.runner.cudagraph_manager = mgr

    conv0_init = h.conv0.clone()
    rec0_init = h.rec0.clone()
    conv2_init = h.conv2.clone()
    rec2_init = h.rec2.clone()

    def _set_per_layer_meta(
        *,
        active_rows: int,
        padded_rows: int,
        tokens_per_req: int,
        per_layer_cfg: dict[int, dict[str, Any]],
    ) -> None:
        meta: dict[str, Any] = {}
        actual_tokens = active_rows * tokens_per_req
        for layer_obj in (h.layer0, h.layer2):
            cfg = per_layer_cfg[layer_obj.layer_idx]
            if tokens_per_req == 1:
                meta[layer_obj.self_attn.prefix] = NS(
                    num_prefills=0,
                    num_spec_decodes=0,
                    num_decodes=active_rows,
                    num_actual_tokens=active_rows,
                    num_decode_tokens=active_rows,
                    non_spec_query_start_loc=torch.arange(active_rows + 1, dtype=torch.int32),
                    non_spec_state_indices_tensor=torch.tensor(cfg["rec_slots"], dtype=torch.int32),
                    non_spec_decode_metadata=NS(
                        causal_conv1d=NS(cache_indices=torch.tensor(cfg["conv_slots"], dtype=torch.int32))
                    ),
                    pcp_context=None,
                )
            else:
                meta[layer_obj.self_attn.prefix] = NS(
                    num_prefills=0,
                    num_decodes=0,
                    num_spec_decodes=active_rows,
                    num_actual_tokens=actual_tokens,
                    num_spec_decode_tokens=actual_tokens,
                    spec_query_start_loc=torch.arange(0, actual_tokens + 1, tokens_per_req, dtype=torch.int32),
                    spec_state_indices_tensor=torch.tensor(cfg["spec_rec_slots"], dtype=torch.int32),
                    spec_token_indx=torch.arange(actual_tokens, dtype=torch.int32),
                    non_spec_token_indx=torch.empty(0, dtype=torch.int32),
                    num_accepted_tokens=torch.tensor(cfg["accepted"], dtype=torch.int32),
                    spec_decode_metadata=NS(
                        spec_causal_conv1d=NS(
                            cache_indices=torch.tensor(cfg["conv_slots"], dtype=torch.int32),
                            num_accepted_tokens=torch.tensor(cfg["accepted"], dtype=torch.int32),
                        )
                    ),
                    pcp_context=None,
                )
        h.runner.model_state.attn_metadata = meta
        h.gate.pure = True
        h.gate.exec_mode = "full_graph"
        h.gate.actual_rows = active_rows
        h.gate.physical_rows = padded_rows
        h.gate.tokens_per_req = tokens_per_req
        h.gate.step_cache = {}

    stubs = _runtime_stubs(mods=MODS)
    with (
        patch.dict(sys.modules, stubs),
        patch.object(torch, "npu", h.npu_env, create=True),
        patch.object(torch.distributed, "all_reduce", side_effect=lambda *a, **k: None),
    ):
        try:
            h.gate.pure = False
            mgr.capture(h.model, h.runner.model_state)

            plan = h.controller._plans[desc_t1]
            assert plan.layer_slot_groups[0] == ("kv_group", 0)
            assert plan.layer_slot_groups[2] == ("kv_group", 1)
            assert plan.slot_buffers_for(0).conv_slots_i64 is not plan.slot_buffers_for(2).conv_slots_i64

            # T=1 replay with distinct slots for KDA group 0 (layer 0) vs KDA group 1 (layer 2)
            _set_per_layer_meta(
                active_rows=2,
                padded_rows=4,
                tokens_per_req=1,
                per_layer_cfg={
                    0: {"conv_slots": [3, 7], "rec_slots": [2, 5]},
                    2: {"conv_slots": [1, 9], "rec_slots": [4, 8]},
                },
            )
            h.runner.input_buffers.hidden_states[:4].zero_()
            h.runner.input_buffers.hidden_states[0].fill_(6.0)
            h.runner.input_buffers.hidden_states[1].fill_(8.0)
            mgr.run_fullgraph(desc_t1)

            assert h.layer0._megakernel_stats["hits"] == 1
            assert h.layer2._megakernel_stats["hits"] == 1
            assert h.layer0._megakernel_stats["group_fallback"] == 0
            assert torch.equal(h.rec0[2], rec0_init[2] + 6.0 + 1.0)
            assert torch.equal(h.rec0[5], rec0_init[5] + 8.0 + 1.0)
            assert torch.equal(h.rec2[4], rec2_init[4] + 9.0 + 3.0)
            assert torch.equal(h.rec2[8], rec2_init[8] + 11.0 + 3.0)
            assert torch.equal(
                h.conv0[3, :3],
                torch.stack([conv0_init[3, 1], conv0_init[3, 2], torch.full((384,), 6.0, dtype=torch.bfloat16)]),
            )
            assert torch.equal(
                h.conv2[1, :3],
                torch.stack([conv2_init[1, 1], conv2_init[1, 2], torch.full((384,), 9.0, dtype=torch.bfloat16)]),
            )
            assert torch.equal(h.conv0[1], conv0_init[1])
            assert torch.equal(h.conv2[3], conv2_init[3])

            # T=2 MTP replay with distinct conv/spec_rec slots across the two KV groups
            conv0_pre = h.conv0.clone()
            rec0_pre = h.rec0.clone()
            conv2_pre = h.conv2.clone()
            rec2_pre = h.rec2.clone()
            _set_per_layer_meta(
                active_rows=2,
                padded_rows=4,
                tokens_per_req=2,
                per_layer_cfg={
                    0: {"conv_slots": [4, 8], "spec_rec_slots": [[1, 6], [9, 11]], "accepted": [1, 2]},
                    2: {"conv_slots": [2, 10], "spec_rec_slots": [[3, 5], [7, 12]], "accepted": [1, 2]},
                },
            )
            h.runner.input_buffers.hidden_states[:8].zero_()
            h.runner.input_buffers.hidden_states[0].fill_(10.0)
            h.runner.input_buffers.hidden_states[1].fill_(11.0)
            h.runner.input_buffers.hidden_states[2].fill_(20.0)
            h.runner.input_buffers.hidden_states[3].fill_(21.0)
            mgr.run_fullgraph(desc_t2)

            assert h.layer0._megakernel_stats["hits"] == 2
            assert h.layer2._megakernel_stats["hits"] == 2
            assert h.layer0._megakernel_stats["group_fallback"] == 0
            assert torch.equal(h.rec0[6], rec0_pre[1] + 10.0 + 1.0 + 11.0 + 1.0)
            assert torch.equal(h.rec2[5], rec2_pre[3] + 13.0 + 3.0 + 14.0 + 3.0)
            assert torch.equal(
                h.conv2[2, 2:4],
                torch.stack(
                    [
                        torch.full((384,), 13.0, dtype=torch.bfloat16),
                        torch.full((384,), 14.0, dtype=torch.bfloat16),
                    ]
                ),
            )
            assert torch.equal(h.conv2[2, 4:], conv2_pre[2, 4:])
            assert torch.equal(h.conv0[2], conv0_pre[2])
            assert torch.equal(h.rec0[5], rec0_pre[5])
            assert torch.equal(h.rec2[6], rec2_pre[6])
        finally:
            h.controller.close()
            for sess in h.sessions:
                sess.close()

    # Same KV cache group with differing slots MUST still trigger group fallback and log the reason
    h_same = _build_controller_harness(mods=MODS, world=1, control_group=None, allow_prepared_capture=True)
    h_same.runner.kv_cache_config = NS(kv_cache_groups=[NS(layer_names=["model.layers.0.kda", "model.layers.2.kda"])])
    mgr_same = _FakeModelAclGraphManager(
        h_same.runner,
        h_same.npu_env,
        {_FakeCUDAGraphMode.FULL: [desc_t1]},
        capture_on_capture_stream=True,
    )
    h_same.runner.cudagraph_manager = mgr_same
    with (
        patch.dict(sys.modules, stubs),
        patch.object(torch, "npu", h_same.npu_env, create=True),
        patch.object(torch.distributed, "all_reduce", side_effect=lambda *a, **k: None),
        caplog.at_level("WARNING"),
    ):
        try:
            h_same.gate.pure = False
            mgr_same.capture(h_same.model, h_same.runner.model_state)
            h_same.runner.model_state.attn_metadata = {
                "model.layers.0.kda": NS(
                    num_prefills=0,
                    num_spec_decodes=0,
                    num_decodes=2,
                    num_actual_tokens=2,
                    num_decode_tokens=2,
                    non_spec_query_start_loc=torch.arange(3, dtype=torch.int32),
                    non_spec_state_indices_tensor=torch.tensor([2, 5], dtype=torch.int32),
                    non_spec_decode_metadata=NS(
                        causal_conv1d=NS(cache_indices=torch.tensor([3, 7], dtype=torch.int32))
                    ),
                    pcp_context=None,
                ),
                "model.layers.2.kda": NS(
                    num_prefills=0,
                    num_spec_decodes=0,
                    num_decodes=2,
                    num_actual_tokens=2,
                    num_decode_tokens=2,
                    non_spec_query_start_loc=torch.arange(3, dtype=torch.int32),
                    non_spec_state_indices_tensor=torch.tensor([4, 8], dtype=torch.int32),
                    non_spec_decode_metadata=NS(
                        causal_conv1d=NS(cache_indices=torch.tensor([1, 9], dtype=torch.int32))
                    ),
                    pcp_context=None,
                ),
            }
            h_same.gate.pure = True
            h_same.gate.exec_mode = "full_graph"
            h_same.gate.actual_rows = 2
            h_same.gate.physical_rows = 4
            h_same.gate.tokens_per_req = 1
            h_same.gate.step_cache = {}
            h_same.gate.reason = "pure_decode:full_graph"
            h_same.gate.step_batch = NS(
                hidden_states=torch.full((4, 4096), 2.0, dtype=torch.bfloat16),
                input_ids=torch.ones(4, dtype=torch.int64),
                positions=torch.zeros(4, dtype=torch.int64),
                is_padding=None,
            )
            mgr_same.run_fullgraph(desc_t1)
            assert h_same.layer0._megakernel_stats["group_fallback"] == 1
            assert h_same.layer0._megakernel_stats["hits"] == 0
            assert "same KV cache group" in caplog.text
        finally:
            h_same.controller.close()
            for sess in h_same.sessions:
                sess.close()


def test_eager_fallback_uses_inputs_embeds_for_multimodal_model(caplog: Any) -> None:
    h = _build_controller_harness(mods=MODS, world=1, control_group=None, allow_prepared_capture=True)
    desc = _FakeGraphDesc(_FakeCUDAGraphMode.FULL, num_reqs=4, uniform_token_count=1, num_tokens=4)

    class _MultimodalAotModel(nn.Module):
        requires_raw_input_tokens = False

        def __init__(self, inner: nn.Module) -> None:
            super().__init__()
            self.inner = inner

        def forward(
            self,
            *,
            input_ids: torch.Tensor | None = None,
            positions: torch.Tensor | None = None,
            intermediate_tensors: Any = None,
            inputs_embeds: torch.Tensor | None = None,
            **kwargs: Any,
        ) -> torch.Tensor:
            if "hidden_states" in kwargs:
                return self.inner(positions=positions, hidden_states=kwargs["hidden_states"])
            assert input_ids is None, "multimodal AOT compiled path requires input_ids=None"
            assert inputs_embeds is not None, "multimodal AOT compiled path requires inputs_embeds"
            return self.inner(positions=positions, hidden_states=inputs_embeds)

    h.runner.model = _MultimodalAotModel(h.model)
    h.runner.uses_inputs_embeds = True
    h.runner.is_first_pp_rank = True
    h.runner.model_state.supports_mm_inputs = True
    h.runner.model_state.encoder_runner = NS(inputs_embeds=torch.full((16, 4096), 5.0, dtype=torch.bfloat16))
    h.runner.model_state.prepare_inputs = lambda batch, req_states: {}

    mgr = _FakeModelAclGraphManager(
        h.runner,
        h.npu_env,
        {_FakeCUDAGraphMode.FULL: [desc]},
        capture_on_capture_stream=True,
    )
    h.runner.cudagraph_manager = mgr
    stubs = _runtime_stubs(mods=MODS)

    with (
        patch.dict(sys.modules, stubs),
        patch.object(torch, "npu", h.npu_env, create=True),
        patch.object(torch.distributed, "all_reduce", side_effect=lambda *a, **k: None),
        caplog.at_level("WARNING"),
    ):
        try:
            h.gate.pure = False
            mgr.capture(h.runner.model, h.runner.model_state)

            h.gate.pure = False
            h.gate.reason = "prefill disguised as decode"
            h.gate.step_batch = NS(
                input_ids=torch.ones(4, dtype=torch.int64),
                positions=torch.zeros(4, dtype=torch.int64),
                is_padding=None,
            )
            out = mgr.run_fullgraph(desc)
            assert h.layer0._megakernel_stats["group_fallback"] == 1
            assert h.layer0.eager_calls >= 1
            torch.testing.assert_close(out, torch.full((4, 4096), 26.0, dtype=torch.bfloat16))
            assert "step_reason=prefill disguised as decode" in caplog.text
        finally:
            h.controller.close()
            for sess in h.sessions:
                sess.close()


def test_full_graph_batched_preflight_single_d2h_and_slab_reset() -> None:
    h = _build_controller_harness(mods=MODS, world=1, control_group=None, allow_prepared_capture=True)
    h.runner.kv_cache_config = NS(
        kv_cache_groups=[
            NS(layer_names=["model.layers.0.kda"]),
            NS(layer_names=["model.layers.2.kda"]),
        ]
    )
    desc_t1 = _FakeGraphDesc(_FakeCUDAGraphMode.FULL, num_reqs=4, uniform_token_count=1, num_tokens=4)
    desc_t2 = _FakeGraphDesc(_FakeCUDAGraphMode.FULL, num_reqs=4, uniform_token_count=2, num_tokens=8)
    mgr = _FakeModelAclGraphManager(
        h.runner,
        h.npu_env,
        {_FakeCUDAGraphMode.FULL: [desc_t1, desc_t2]},
        capture_on_capture_stream=True,
    )
    h.runner.cudagraph_manager = mgr
    seen_reset_flags: list[tuple[int, int, bool]] = []
    for layer, sess in zip((h.layer0, h.layer2), h.sessions):
        orig_flg = sess.forward_layer_graph

        def _wrap_flg(orig=orig_flg, lidx=layer.layer_idx, **kwargs):
            seen_reset_flags.append((lidx, kwargs.get("tokens_per_req", 1), kwargs.get("reset_status", True)))
            return orig(**kwargs)

        sess.forward_layer_graph = _wrap_flg

    stubs = _runtime_stubs(mods=MODS)
    with (
        patch.dict(sys.modules, stubs),
        patch.object(torch, "npu", h.npu_env, create=True),
        patch.object(torch.distributed, "all_reduce", side_effect=lambda *a, **k: None),
    ):
        try:
            h.gate.pure = False
            mgr.capture(h.model, h.runner.model_state)

            plan_t1 = h.controller._plans[desc_t1]
            plan_t2 = h.controller._plans[desc_t2]
            assert plan_t1.status_slab_view is not None
            assert plan_t2.status_slab_view is None
            assert any(tpr == 1 and rst is False for _, tpr, rst in seen_reset_flags)
            assert any(tpr == 2 and rst is True for _, tpr, rst in seen_reset_flags)

            # Two distinct KV groups MUST perform only ONE batched .detach().cpu() read during replay preflight
            h.runner.model_state.attn_metadata = {
                "model.layers.0.kda": NS(
                    num_prefills=0,
                    num_spec_decodes=0,
                    num_decodes=2,
                    num_actual_tokens=2,
                    num_decode_tokens=2,
                    non_spec_query_start_loc=torch.arange(3, dtype=torch.int32),
                    non_spec_state_indices_tensor=torch.tensor([2, 5], dtype=torch.int32),
                    non_spec_decode_metadata=NS(
                        causal_conv1d=NS(cache_indices=torch.tensor([3, 7], dtype=torch.int32))
                    ),
                    pcp_context=None,
                ),
                "model.layers.2.kda": NS(
                    num_prefills=0,
                    num_spec_decodes=0,
                    num_decodes=2,
                    num_actual_tokens=2,
                    num_decode_tokens=2,
                    non_spec_query_start_loc=torch.arange(3, dtype=torch.int32),
                    non_spec_state_indices_tensor=torch.tensor([4, 8], dtype=torch.int32),
                    non_spec_decode_metadata=NS(
                        causal_conv1d=NS(cache_indices=torch.tensor([1, 9], dtype=torch.int32))
                    ),
                    pcp_context=None,
                ),
            }
            h.gate.pure = True
            h.gate.exec_mode = "full_graph"
            h.gate.actual_rows = 2
            h.gate.physical_rows = 4
            h.gate.tokens_per_req = 1
            h.gate.step_cache = {}
            orig_cpu = torch.Tensor.cpu
            cpu_calls = 0

            def _counting_cpu(self_t: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
                nonlocal cpu_calls
                cpu_calls += 1
                return orig_cpu(self_t, *args, **kwargs)

            with patch.object(torch.Tensor, "cpu", _counting_cpu):
                accepted, first_decoded, per_layer_decoded, err = h.controller._preflight_replay(plan_t1)
            assert accepted is True and err is None
            assert cpu_calls == 1
            assert first_decoded.state_indices is None and first_decoded.cu_seqlens is None
            assert len(per_layer_decoded) == 2

            # Stage and verify int32 slots were cast into int64 static staging buffers
            h.controller._stage_replay_buffers(plan_t1, per_layer_decoded)
            assert plan_t1.slot_buffers_for(0).conv_slots_i64[:2].tolist() == [3, 7]
            assert plan_t1.slot_buffers_for(2).rec_init_slots_i64[:2].tolist() == [4, 8]
            assert torch.all(plan_t1.status_slab_view == -(2**31))

            # Duplicate slot in group 1 MUST still fail batched validation and trigger rejection
            h.gate.step_cache = {}
            h.runner.model_state.attn_metadata["model.layers.2.kda"].non_spec_state_indices_tensor = torch.tensor(
                [4, 4], dtype=torch.int32
            )
            accepted_bad, _, _, err_bad = h.controller._preflight_replay(plan_t1)
            assert accepted_bad is False
            assert "duplicate" in str(err_bad)
        finally:
            h.controller.close()
            for sess in h.sessions:
                sess.close()
