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
        if c_buf.shape[0] == tok.shape[0]:
            c_buf[:, 0, :].copy_(c_buf[:, 1, :])
            c_buf[:, 1, :].copy_(c_buf[:, 2, :])
            c_buf[:, 2, :].copy_(x_marker)
            r_buf.add_(tok[:, 0].to(torch.float32).view(-1, 1, 1, 1) + float(layer_idx + 1))
        else:
            si = in_list[idx_state_indices]
            for r in range(si.shape[0]):
                c_slot = int(si[r, 0].item())
                r_slot = int(si[r, 1].item())
                if c_slot >= 0:
                    c_buf[c_slot, 0, :].copy_(c_buf[c_slot, 1, :])
                    c_buf[c_slot, 1, :].copy_(c_buf[c_slot, 2, :])
                    c_buf[c_slot, 2, :].copy_(x_marker[r])
                if r_slot >= 0:
                    r_buf[r_slot].add_(float(tok[r, 0].item()) + float(layer_idx + 1))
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


@pytest.mark.parametrize(("dp_size", "bypass"), [(1, False), (1, True), (2, True)])
def test_single_row_native_full_capture_and_replay(dp_size: int, bypass: bool) -> None:
    h = _build_controller_harness(mods=MODS, world=2 * dp_size)
    h.controller.dp_size = dp_size
    one = _FakeGraphDesc(_FakeCUDAGraphMode.FULL, num_reqs=1, uniform_token_count=1, num_tokens=1)
    two = _FakeGraphDesc(_FakeCUDAGraphMode.FULL, num_reqs=2, uniform_token_count=1, num_tokens=2)
    spec = _FakeGraphDesc(_FakeCUDAGraphMode.FULL, num_reqs=1, uniform_token_count=2, num_tokens=2)
    mgr = _FakeModelAclGraphManager(h.runner, h.npu_env, {_FakeCUDAGraphMode.FULL: [two, one]})
    h.runner.cudagraph_manager = mgr
    with (
        patch.dict(sys.modules, _runtime_stubs(mods=MODS)),
        patch.object(torch, "npu", h.npu_env, create=True),
        patch.object(dist, "all_reduce", return_value=None) as reduce,
    ):
        try:
            assert not h.controller.bypass_single_row_megakernel
            if bypass:
                h.controller.bypass_single_row_megakernel = True
            assert h.controller.is_desc_eligible(spec)[0]
            h.gate.pure = False
            mgr.capture(h.model, h.runner.model_state)
            if not bypass:
                assert set(h.controller._plans) == {one, two}
                _set_non_spec_metadata(h, active_rows=1, padded_rows=1, conv_slots=[0], rec_slots=[0])
                mgr.run_fullgraph(one)
                assert h.controller._plans[one].replay_count == 1
                return
            assert one in mgr.graphs and one not in h.controller._captured_mk_descs
            assert set(h.controller._plans) == {two}
            if dp_size > 1:
                frame = NS(local_dummy=False, dp_local_pure=True, execution_mode="full_graph")
                vote = h.controller.prepare_dp_unified_preflight(one, frame)
                assert vote == (False, True, None, None)
                h.gate.pure = vote[0]
                assert not frame.dp_has_full_plan
            before = h.layer0.eager_calls
            reduce.reset_mock()
            mgr.run_fullgraph(one)
            assert h.layer0.eager_calls == before + 1 and mgr.fallback_calls == 0
            reduce.assert_not_called()

            _set_non_spec_metadata(h, active_rows=1, padded_rows=2, conv_slots=[0], rec_slots=[0])
            mgr.run_fullgraph(two)
            assert h.controller._plans[two].replay_count == 1
        finally:
            h.controller.close()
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


def test_platform_splitting_ops_setup_compile_backend() -> None:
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


def test_full_graph_zero_copy_consecutive_layers_and_mla_boundary() -> None:
    """Verify zero-copy ping-pong direct-link across consecutive MK layers and MLA boundary materialization."""
    abi_mod = MODS["mega_kernel_abi"]
    adapter_mod = MODS["mega_kernel_adapter"]
    graph_mod = MODS["mega_kernel_graph"]
    session_mod = MODS["mega_kernel_torch_session"]

    npu_env = _FakeNpuEnv(_RecordingStream(0xA100), _RecordingStream(0xB200))
    # 6-layer topology: L0(MK) -> L1(MK) -> L2(MK) -> L3(MLA) -> L4(MK) -> L5(MK, final)
    num_layers = 6
    mk_indices = (0, 1, 2, 4, 5)
    layers_by_idx: dict[int, Any] = {}
    conv_states: dict[int, torch.Tensor] = {}
    rec_states: dict[int, torch.Tensor] = {}
    for idx in mk_indices:
        cs = torch.zeros((16, 3, 384), dtype=torch.bfloat16)
        rs = torch.zeros((16, 1, 128, 128), dtype=torch.float32)
        conv_states[idx] = cs
        rec_states[idx] = rs
        layers_by_idx[idx] = _FakeKdaTargetLayer(idx, num_layers, cs, rs)
    mla_layer = _FakeMlaLayer(3)
    layers_by_idx[3] = mla_layer

    class _SixLayerModel(nn.Module):
        def __init__(self, ordered_layers: list[Any]) -> None:
            super().__init__()
            self.layers = nn.ModuleList(ordered_layers)
            self.aux_hidden_state_layers: list[int] = []

        def forward(
            self,
            input_ids: torch.Tensor | None = None,
            positions: torch.Tensor | None = None,
            hidden_states: torch.Tensor | None = None,
            model_state: Any = None,
        ) -> torch.Tensor:
            del input_ids, model_state
            assert positions is not None and hidden_states is not None
            h, res, post, comb = hidden_states, None, None, None
            for layer in self.layers:
                h, res, post, comb = layer(positions, h, res, post, comb)
            return h

    model = _SixLayerModel([layers_by_idx[i] for i in range(num_layers)])
    abi = abi_mod.ReviewedAbi("a" * 64, abi_mod.NATIVE_SHARED_PROTOCOL, 64, 64, True, True, 50)
    static_weights = {
        name: torch.zeros(4, dtype=torch.float32)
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
        )
    }
    attrs = {k: 1 for k in abi_mod.INT_ATTR_NAMES} | {k: 1e-5 for k in abi_mod.FLOAT_ATTR_NAMES}
    attrs["stage_limit"] = 28

    idx_x = abi_mod.MC2_INPUT_NAMES.index("x")
    idx_h_res = abi_mod.MC2_INPUT_NAMES.index("post_h_res")
    idx_h_out = abi_mod.MC2_INPUT_NAMES.index("post_h_out")
    idx_h_post = abi_mod.MC2_INPUT_NAMES.index("post_h_post")
    idx_conv = abi_mod.MC2_INPUT_NAMES.index("conv_state")
    idx_rec = abi_mod.MC2_INPUT_NAMES.index("recurrent_state")
    idx_si = abi_mod.MC2_INPUT_NAMES.index("state_indices")

    pool = session_mod.SharedStepBufferPool("cpu", max_cached_geometries=8, control_device="cpu")
    sessions: list[Any] = []
    entries: list[tuple[Any, Any]] = []
    shared_ws = torch.zeros(64, dtype=torch.uint8)

    def _sim_direct_kernel(in_list: list[Any], out_list: list[torch.Tensor], layer_idx: int) -> None:
        for sidx in abi_mod.STATUS_OUTPUT_INDICES:
            out_list[sidx].zero_()
        # Combine x[:, 0, :], post_h_out, post_h_post[:, 0], and post_h_res[:, 0] so any broken link changes outputs.
        x_in = in_list[idx_x][:, 0, :]
        h_in = x_in if layer_idx == 0 else in_list[idx_h_out]
        post_bias = in_list[idx_h_post][:, 0:1].to(torch.bfloat16)
        comb_bias = in_list[idx_h_res][:, 0:1].to(torch.bfloat16)
        out_h = h_in + 1.0 + post_bias + comb_bias
        out_list[37].copy_(out_h)
        out_list[15].copy_((in_list[idx_x] + 0.5).reshape(out_list[15].shape))
        out_list[17][:, :4].fill_(0.25)
        out_list[18][:, :16].fill_(0.5)
        si = in_list[idx_si]
        c_live = in_list[idx_conv]
        r_live = in_list[idx_rec]
        for r in range(si.shape[0]):
            c_slot = int(si[r, 0].item())
            r_slot = int(si[r, 1].item())
            if c_slot >= 0:
                c_live[c_slot, 2].copy_(out_h[r, :384])
            if r_slot >= 0:
                r_live[r_slot].add_(float(layer_idx + 1))

    for ordinal, idx in enumerate(mk_indices):
        layer = layers_by_idx[idx]

        def _make_prepare(l_idx: int):
            def _prepare(input_list, outputs, *rest):
                passed_ws = rest[-1]
                ws_out = shared_ws if passed_ws is None else passed_ws
                return _FakePreparedHandle(
                    input_list,
                    outputs,
                    lambda il, ol: _sim_direct_kernel(il, ol, l_idx),
                    workspace_obj=ws_out,
                )

            return _prepare

        sc = session_mod.Mc2SessionConfig(
            opapi_path="/fake/lib.so",
            generated_header_path="/fake/hdr.h",
            reviewed_abi=abi,
            heads_per_shard=1,
            model_num_heads=1,
            local_head_range=(0, 1),
            control_group=None,
            tp_group=None,
            ep_group=None,
            control_device="cpu",
            tp_algorithm="ring",
            ep_algorithm="all2all",
            expert_shard_digests=("d",),
            head_shard_digests=("h",),
            shared_shard_digests=("s",),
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
            lambda l_idx=idx: f"epoch:{l_idx}",
            op=None,
            prepare_fn=_make_prepare(idx),
            layer_idx=idx,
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
        gate=gate, pool=pool, control_device="cpu", control_group=None, layer_entries=entries, defer_state_commit=True
    )
    input_buffers = NS(
        hidden_states=torch.zeros((16, 4096), dtype=torch.bfloat16),
        positions=torch.zeros(16, dtype=torch.int64),
        input_ids=torch.ones(16, dtype=torch.int64),
    )
    runner = NS(
        model=model,
        vllm_config=NS(speculative_config=None, cache_config=NS(use_replayssm=False)),
        kv_cache_config=NS(
            kv_cache_groups=[NS(layer_names=[f"model.layers.{idx}.kda" for idx in mk_indices])],
        ),
        model_state=NS(attn_metadata={}),
        input_buffers=input_buffers,
        cudagraph_manager=None,
        max_num_reqs=16,
    )
    controller = graph_mod.MegaKernelGraphController(
        runner=runner,
        gate=gate,
        coordinator=coord,
        pool=pool,
        layer_entries=entries,
        abi=abi,
        world=1,
        control_device="cpu",
        control_group=None,
        manager_cls=_FakeModelAclGraphManager,
        direct_live_ssm=True,
        fast_full_graph_replay=True,
        status_check_interval=0,
    )
    controller.install()
    for layer, backend in entries:
        ad = adapter_mod.DecodeLayerAdapter(
            backend,
            lambda _l, _e: True,
            gate.execution_mode,
            gate.is_pure_decode,
            coordinator=coord,
        )
        ad.install(layer, use_custom_op=True, graph_controller=controller)

    desc_4 = _FakeGraphDesc(_FakeCUDAGraphMode.FULL, num_reqs=4, uniform_token_count=1, num_tokens=4)
    mgr = _FakeModelAclGraphManager(
        runner, npu_env, {_FakeCUDAGraphMode.FULL: [desc_4]}, capture_on_capture_stream=True
    )
    runner.cudagraph_manager = mgr
    stubs = _runtime_stubs(mods=MODS)

    with (
        patch.dict(sys.modules, stubs),
        patch.object(torch, "npu", npu_env, create=True),
        patch.object(torch.distributed, "all_reduce", side_effect=lambda *a, **k: None),
    ):
        try:
            mgr.capture(model, runner.model_state)
            plan = controller._plans[desc_4]
            assert plan.direct_live_ssm is True
            assert plan.direct_prev_layers == frozenset({1, 2, 5})
            assert plan.direct_next_layers == frozenset({0, 1, 4})

            # Verify direct-linked bindings point directly to the preceding layer's disjoint output bank.
            for prev_idx, cur_idx in ((0, 1), (1, 2), (4, 5)):
                prev_b = plan.layer_bindings[prev_idx]
                cur_b = plan.layer_bindings[cur_idx]
                assert cur_b.direct_prev_bank is prev_b.bank
                assert cur_b.direct_prev_bank is not cur_b.bank
                assert cur_b.input_list[idx_x].data_ptr() == prev_b.bank.non_status[15].data_ptr()
                assert cur_b.input_list[idx_h_out].data_ptr() == prev_b.bank.non_status[37].data_ptr()
                assert cur_b.input_list[idx_h_post].data_ptr() == prev_b.bank.non_status[17].data_ptr()
                assert cur_b.input_list[idx_h_res].data_ptr() == prev_b.bank.non_status[18].data_ptr()
                # Padding lanes of non_status[17]/[18] remain clean zeros.
                assert torch.all(prev_b.bank.non_status[17][:, 4:] == 0)
                assert torch.all(prev_b.bank.non_status[18][:, 16:] == 0)

            # Verify interior layer L1 executes ZERO wrapper/staging Tensor.copy_ calls during replay.
            orig_copy = torch.Tensor.copy_
            l1_copies = 0
            in_l1 = False
            orig_l1_flg = sessions[1].forward_layer_graph

            def _counting_copy(self_t: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
                nonlocal l1_copies
                if in_l1:
                    l1_copies += 1
                return orig_copy(self_t, *args, **kwargs)

            def _wrap_l1_flg(*args: Any, **kwargs: Any):
                nonlocal in_l1
                in_l1 = True
                try:
                    return orig_l1_flg(*args, **kwargs)
                finally:
                    in_l1 = False

            # Replay with active_rows=3 and verify exact math through MK->MK->MK->MLA->MK->MK(final).
            slots_3 = torch.tensor([2, 5, 9], dtype=torch.int32)
            runner.model_state.attn_metadata = {
                f"model.layers.{idx}.kda": NS(
                    num_prefills=0,
                    num_spec_decodes=0,
                    num_decodes=3,
                    num_actual_tokens=3,
                    num_decode_tokens=3,
                    non_spec_query_start_loc=torch.arange(4, dtype=torch.int32),
                    non_spec_state_indices_tensor=slots_3,
                    non_spec_decode_metadata=NS(causal_conv1d=NS(cache_indices=slots_3)),
                    pcp_context=None,
                )
                for idx in mk_indices
            }
            gate.pure = True
            gate.exec_mode = "full_graph"
            gate.actual_rows = 3
            gate.physical_rows = 4
            gate.tokens_per_req = 1
            gate.step_cache = {}
            input_buffers.hidden_states[:4].fill_(2.0)

            with (
                patch.object(sessions[1], "forward_layer_graph", side_effect=_wrap_l1_flg),
                patch.object(torch.Tensor, "copy_", _counting_copy),
            ):
                out1 = mgr.run_fullgraph(desc_4)

            # L1's only copies inside _sim_direct_kernel are out[37], out[15], and 3 live conv writes (5 copies);
            # zero input copies, zero compact_post/compact_comb copies, and zero custom_op output copies!
            assert l1_copies == 5
            # Expected output value:
            # L0: 2.0 + 1.0 + 0 + 1.0(eye[0,0]) = 4.0
            # L1: 4.0 + 1.0 + 0.25 + 0.5 = 5.75
            # L2: 5.75 + 1.0 + 0.25 + 0.5 = 7.5
            # L3(MLA): 7.5 + 1.0 = 8.5
            # L4: 8.5 + 1.0 + 0.25 + 0.5 = 10.25, residual -> 4.0
            # L5(final): 10.25 + 1.0 + 0.25 + 0.5 = 12.0, residual -> 4.5; hc_post adds residual[:, 0] => 16.5
            assert torch.allclose(out1[:3], torch.full((3, 4096), 16.5, dtype=torch.bfloat16))
            assert plan.verified_once is True
            # Verify live recurrent state updated only for active slots [2, 5, 9] across all 5 MK layers.
            for idx in mk_indices:
                for s in (2, 5, 9):
                    assert torch.all(rec_states[idx][s] == float(idx + 1))
                assert torch.all(rec_states[idx][0] == 0.0)

            # Verify aux_hidden_state_layers=[2] disables direct_next on layer 1 while keeping layer 2 direct_prev.
            model.aux_hidden_state_layers = [2]
            desc_2 = _FakeGraphDesc(_FakeCUDAGraphMode.FULL, num_reqs=2, uniform_token_count=1, num_tokens=2)
            plan_aux = controller.prepare_capture_plan(desc_2, npu_env.capture_stream)
            assert plan_aux is not None
            assert 1 not in plan_aux.direct_next_layers
            assert 2 in plan_aux.direct_prev_layers
        finally:
            controller.close()
            for sess in sessions:
                sess.close()


def test_fast_replay_skips_steady_state_gloo_and_lazy_pads_slots() -> None:
    """Verify verified fast FULL replay skips per-step Gloo agreement, uses fast preflight, and lazy-pads -1."""
    sched_mod = MODS["mega_kernel_scheduler"]
    h = _build_controller_harness(
        mods=MODS,
        world=1,
        control_group=None,
        allow_prepared_capture=True,
    )
    h.layer0.self_attn.kv_cache = (h.conv0[:, :3, :].contiguous(), h.rec0)
    h.layer2.self_attn.kv_cache = (h.conv2[:, :3, :].contiguous(), h.rec2)
    h.controller.direct_live_ssm = True
    h.controller.fast_full_graph_replay = True
    h.controller.status_check_interval = 0
    desc_4 = _FakeGraphDesc(_FakeCUDAGraphMode.FULL, num_reqs=4, uniform_token_count=1, num_tokens=4)
    desc_2 = _FakeGraphDesc(_FakeCUDAGraphMode.FULL, num_reqs=2, uniform_token_count=1, num_tokens=2)
    target_mgr = _FakeModelAclGraphManager(
        h.runner,
        h.npu_env,
        {_FakeCUDAGraphMode.FULL: [desc_4, desc_2]},
        capture_on_capture_stream=True,
    )
    h.runner.cudagraph_manager = target_mgr

    class _StepRunner:
        def __init__(self, vllm_config: Any) -> None:
            self.vllm_config = vllm_config
            self.pcp_manager = None

        def prepare_inputs(
            self,
            scheduler_output: Any,
            batch_req_state: Any,
            batch_desc: Any,
            num_active_loras: int = 0,
        ) -> Any:
            del scheduler_output, batch_req_state, batch_desc
            return self._next_batch

        def execute_model(self, scheduler_output: Any, dummy_run: bool = False, is_profile: bool = False) -> Any:
            del dummy_run, is_profile
            batch = self.prepare_inputs(scheduler_output, self._next_req_state, self._next_desc)
            return batch

    vllm_cfg = NS(
        model_config=NS(enforce_eager=False),
        compilation_config=NS(cudagraph_mode=_FakeCUDAGraphMode.FULL_DECODE_ONLY),
        speculative_config=None,
        cache_config=NS(use_replayssm=False),
    )
    step_runner = _StepRunner(vllm_cfg)
    real_gate = sched_mod.V2SchedulerEvidence(_StepRunner, capture_guard=lambda: True)
    real_gate.install()
    agree_calls: list[tuple[bool, str | None, int]] = []

    def _agree(accepted: bool, digest: str | None, rows: int, local_error: Exception | None = None) -> bool:
        del local_error
        agree_calls.append((accepted, digest, rows))
        return bool(accepted)

    real_gate.set_max_rows_per_source(64)
    real_gate.set_step_agreement(_agree)
    real_gate.set_steady_state_predicate(h.controller.is_verified_fast_replay)

    def _run_sched_step(desc: _FakeGraphDesc, actual_rows: int) -> None:
        import numpy as np

        rids = [f"r{i}" for i in range(actual_rows)]
        sched_out = NS(
            num_scheduled_tokens={rid: 1 for rid in rids},
            scheduled_spec_decode_tokens={rid: [] for rid in rids},
        )
        step_runner._next_req_state = NS(
            req_ids=rids,
            num_scheduled_tokens=np.ones(actual_rows, dtype=np.int32),
            is_prefilling_np=np.zeros(actual_rows, dtype=np.bool_),
            prefill_len_np=np.full(actual_rows, 4, dtype=np.int32),
            num_computed_prefill_tokens_np=np.full(actual_rows, 4, dtype=np.int32),
        )
        step_runner._next_desc = desc
        step_runner._next_batch = NS(
            is_dummy=False,
            req_ids=rids,
            num_reqs=actual_rows,
            num_tokens=actual_rows,
            num_draft_tokens=0,
            num_tokens_after_padding=desc.num_tokens,
            num_reqs_after_padding=desc.num_reqs,
            num_computed_tokens_np=np.full(actual_rows, 4, dtype=np.int32),
        )
        step_runner.execute_model(sched_out, dummy_run=False, is_profile=False)

    stubs = _runtime_stubs(mods=MODS)
    with (
        patch.dict(sys.modules, stubs),
        patch.object(torch, "npu", h.npu_env, create=True),
        patch.object(torch.distributed, "all_reduce", side_effect=lambda *a, **k: None),
    ):
        try:
            target_mgr.capture(h.model, h.runner.model_state)
            plan_4 = h.controller._plans[desc_4]
            plan_2 = h.controller._plans[desc_2]
            assert plan_4.direct_live_ssm is True and plan_4.verified_once is False
            assert h.controller.is_verified_fast_replay(desc_4) is False

            # Step 1 on desc_4: unverified -> runs Gloo agreement + full preflight + step-1 status check.
            _run_sched_step(desc_4, actual_rows=4)
            assert len(agree_calls) == 1
            assert agree_calls[0][0] is True and len(agree_calls[0][1] or "") == 64

            _set_non_spec_metadata(h, active_rows=4, padded_rows=4, conv_slots=[1, 2, 3, 4], rec_slots=[1, 2, 3, 4])
            target_mgr.run_fullgraph(desc_4)
            assert plan_4.verified_once is True
            assert h.controller.is_verified_fast_replay(desc_4) is True
            si = plan_4.slot_buffers_for(0).state_indices_i32
            assert si is not None
            assert si.tolist() == [[1, 1], [2, 2], [3, 3], [4, 4]]

            # Steps 2 & 3 on desc_4: verified -> ZERO Gloo agreement calls, fast preflight, lazy -1 padding.
            _run_sched_step(desc_4, actual_rows=2)
            assert len(agree_calls) == 1  # Skipped!

            same_slots = torch.tensor([7, 9], dtype=torch.int32)
            for idx in (0, 2):
                h.runner.model_state.attn_metadata[f"model.layers.{idx}.kda"] = NS(
                    num_prefills=0,
                    num_spec_decodes=0,
                    num_decodes=2,
                    num_actual_tokens=2,
                    num_decode_tokens=2,
                    non_spec_query_start_loc=torch.arange(3, dtype=torch.int32),
                    non_spec_state_indices_tensor=same_slots,
                    non_spec_decode_metadata=NS(causal_conv1d=NS(cache_indices=same_slots)),
                    pcp_context=None,
                )
            h.gate.actual_rows = 2
            h.gate.physical_rows = 4
            ok, _, decoded_fast, err = h.controller._preflight_replay(plan_4)
            assert ok is True and err is None
            h.controller._stage_replay_buffers(plan_4, decoded_fast)
            assert si.tolist() == [[7, 7], [9, 9], [-1, -1], [-1, -1]]
            assert plan_4.last_active_rows == 2

            # Shrink further to 1 with distinct conv/rec slots -> lazy fills [1:2] only, [2:4] stays -1.
            _set_non_spec_metadata(h, active_rows=1, padded_rows=4, conv_slots=[6], rec_slots=[11])
            ok2, _, decoded_fast2, err2 = h.controller._preflight_replay(plan_4)
            assert ok2 is True and err2 is None
            h.controller._stage_replay_buffers(plan_4, decoded_fast2)
            assert si.tolist() == [[6, 11], [-1, -1], [-1, -1], [-1, -1]]
            assert plan_4.last_active_rows == 1

            # Grow back to 3 -> overwrites [0:3], row 3 remains -1 without needing fill_(-1).
            _set_non_spec_metadata(h, active_rows=3, padded_rows=4, conv_slots=[3, 4, 5], rec_slots=[3, 4, 5])
            ok3, _, decoded_fast3, err3 = h.controller._preflight_replay(plan_4)
            assert ok3 is True and err3 is None
            h.controller._stage_replay_buffers(plan_4, decoded_fast3)
            assert si.tolist() == [[3, 3], [4, 4], [5, 5], [-1, -1]]
            assert plan_4.last_active_rows == 3

            # Unverified desc_2 STILL triggers full Gloo step agreement!
            assert plan_2.verified_once is False
            _run_sched_step(desc_2, actual_rows=2)
            assert len(agree_calls) == 2

            # Live KV cache pointer mutation is caught immediately by _fast_preflight_replay.
            h.layer0.self_attn.kv_cache = (h.conv0.clone(), h.rec0)
            ok_bad, _, _, err_bad = h.controller._preflight_replay(plan_4)
            assert ok_bad is False and err_bad is not None
        finally:
            real_gate.uninstall()
            h.controller.close()
            for sess in h.sessions:
                sess.close()


def test_capture_stream_resolution_from_manager_attribute() -> None:
    """Verify _resolve_capture_stream reads manager.capture_stream when _capture_stream method is absent."""
    h = _build_controller_harness(mods=MODS, world=1, control_group=None, allow_prepared_capture=True)
    desc_4 = _FakeGraphDesc(_FakeCUDAGraphMode.FULL, num_reqs=4, uniform_token_count=1, num_tokens=4)

    class _AttrStreamManager(_FakeModelAclGraphManager):
        _capture_stream = None  # type: ignore[assignment]

        def __init__(self, runner: Any, npu_env: _FakeNpuEnv, capture_descs: dict[Any, list[_FakeGraphDesc]]) -> None:
            super().__init__(runner, npu_env, capture_descs, capture_on_capture_stream=False)
            self.capture_stream = npu_env.capture_stream

        def capture(self, model: nn.Module, model_state: Any, *args: Any, **kwargs: Any) -> None:
            del args, kwargs

            def create_forward_fn(desc: _FakeGraphDesc, warmup: bool):
                del warmup
                h_in = self.model_runner.input_buffers.hidden_states[: desc.num_tokens]
                p_in = self.model_runner.input_buffers.positions[: desc.num_tokens]
                return lambda cg_mode: model(positions=p_in, hidden_states=h_in, model_state=model_state)

            for mode, descs in self._capture_descs.items():
                for desc in descs:
                    self._npu_env.active_stream = self._npu_env.default_stream
                    self._npu_env.capturing = False
                    create_forward_fn(desc, True)(mode)
                    self._npu_env.active_stream = self.capture_stream
                    self._npu_env.capturing = True
                    try:
                        out = create_forward_fn(desc, False)(mode)
                    finally:
                        self._npu_env.capturing = False
                        self._npu_env.active_stream = self._npu_env.default_stream
                    self.graphs[desc] = _FakeGraphEntry(aclgraph=lambda res=out: res, output=out)

    mgr = _AttrStreamManager(h.runner, h.npu_env, {_FakeCUDAGraphMode.FULL: [desc_4]})
    h.runner.cudagraph_manager = mgr
    stubs = _runtime_stubs(mods=MODS)
    with (
        patch.dict(sys.modules, stubs),
        patch.object(torch, "npu", h.npu_env, create=True),
        patch.object(torch.distributed, "all_reduce", side_effect=lambda *a, **k: None),
    ):
        try:
            resolved = h.controller._resolve_capture_stream(mgr, desc_4)
            assert resolved is h.npu_env.capture_stream
            plan = h.controller.prepare_capture_plan(desc_4, resolved)
            assert plan is not None
            assert plan.stream_ptr == h.npu_env.capture_stream.npu_stream
        finally:
            h.controller.close()
            for sess in h.sessions:
                sess.close()


def _make_hybrid_strided_kda_cache(
    num_blocks: int, heads: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, slice, slice]:
    """Create hybrid-page-aliased strided conv/rec views over one raw uint8 backing slab with sentinel padding."""
    conv_bytes = 3 * heads * 384 * 2
    rec_bytes = heads * 128 * 128 * 4
    page_bytes = conv_bytes + rec_bytes + 4096  # extra interleaved MLA/padding bytes per block
    backing = torch.full((num_blocks, page_bytes), 0x5A, dtype=torch.uint8)
    conv_raw = backing[:, :conv_bytes].view(torch.bfloat16).view(num_blocks, 3, heads * 384)
    rec_raw = backing[:, conv_bytes : conv_bytes + rec_bytes].view(torch.float32).view(num_blocks, heads, 128, 128)
    conv_raw.zero_()
    rec_raw.zero_()
    assert not conv_raw.is_contiguous()
    assert not rec_raw.is_contiguous()
    return backing, conv_raw, rec_raw, slice(0, conv_bytes), slice(conv_bytes + rec_bytes, page_bytes)


def _ref_triton_gather_out(state: torch.Tensor, indices: torch.Tensor, output: torch.Tensor) -> None:
    """Exact reference of Triton gather_ssm_states_out with negative-index zero fill."""
    assert indices.ndim == 1 and output.shape[0] == indices.numel()
    for row in range(indices.numel()):
        slot = int(indices[row].item())
        if slot < 0:
            output[row].zero_()
        else:
            output[row].copy_(state[slot])


def _ref_triton_scatter_(state: torch.Tensor, indices: torch.Tensor, source: torch.Tensor) -> None:
    """Exact reference of Triton scatter_ssm_states_ skipping negative indices."""
    assert indices.ndim == 1 and source.shape[0] == indices.numel()
    for row in range(indices.numel()):
        slot = int(indices[row].item())
        if slot < 0:
            continue
        state[slot].copy_(source[row])


def test_in_graph_ssm_commit_strided_hybrid_fast_replay_and_padding_safety() -> None:
    """Verify strided hybrid KDA cache enables in_graph_ssm_commit + fast replay with zero padding corruption."""
    sched_mod = MODS["mega_kernel_scheduler"]
    session_mod = MODS["mega_kernel_torch_session"]
    collectives_mod = MODS["mega_kernel_collectives"]

    h = _build_controller_harness(
        mods=MODS,
        world=1,
        control_group=None,
        allow_prepared_capture=True,
    )
    backing0, conv0, rec0, _, pad_slice0 = _make_hybrid_strided_kda_cache(num_blocks=8, heads=1)
    backing2, conv2, rec2, _, pad_slice2 = _make_hybrid_strided_kda_cache(num_blocks=8, heads=1)
    # Seed distinct sentinel values in live caches so we verify gather reads and non-active slots stay untouched.
    for s in range(8):
        conv0[s].fill_(float(10 + s))
        rec0[s].fill_(float(100 + s))
        conv2[s].fill_(float(20 + s))
        rec2[s].fill_(float(200 + s))
    pad0_before = backing0[:, pad_slice0].clone()
    pad2_before = backing2[:, pad_slice2].clone()

    h.layer0.self_attn.kv_cache = (conv0, rec0)
    h.layer2.self_attn.kv_cache = (conv2, rec2)
    h.controller.direct_live_ssm = True
    h.controller.fast_full_graph_replay = True
    h.controller.status_check_interval = 0

    # Replace fake kernel ops so prov_conv += 1.0 and prov_rec += 2.0 on active rows (state_indices >= 0).
    idx_state_indices = MODS["mega_kernel_abi"].MC2_INPUT_NAMES.index("state_indices")
    idx_conv = MODS["mega_kernel_abi"].MC2_INPUT_NAMES.index("conv_state")
    idx_rec = MODS["mega_kernel_abi"].MC2_INPUT_NAMES.index("recurrent_state")
    fail_next_status = [False]

    def _make_strided_sim_op():
        def _sim_op(inputs, outputs, int_attrs, float_attrs, *groups):
            del int_attrs, float_attrs, groups
            si = inputs[idx_state_indices]
            pc = inputs[idx_conv]
            pr = inputs[idx_rec]
            for r in range(si.shape[0]):
                if int(si[r, 0].item()) >= 0:
                    pc[r].add_(1.0)
                    pr[r].add_(2.0)
            outputs[37].fill_(1.0)
            outputs[15].fill_(1.0)
            outputs[17][:, :4].fill_(0.25)
            outputs[18][:, :16].fill_(0.5)
            for s_idx in MODS["mega_kernel_abi"].STATUS_OUTPUT_INDICES:
                outputs[s_idx].fill_(1 if fail_next_status[0] else 0)
            return outputs

        return _sim_op

    for sess in h.sessions:
        sess._op = _make_strided_sim_op()
        sess._prepare_fn = None

    gather_calls: list[int] = []
    scatter_calls: list[int] = []

    def _counting_gather(state: torch.Tensor, indices: torch.Tensor, output: torch.Tensor) -> None:
        gather_calls.append(int(indices.numel()))
        _ref_triton_gather_out(state, indices, output)

    def _counting_scatter(state: torch.Tensor, indices: torch.Tensor, source: torch.Tensor) -> None:
        scatter_calls.append(int(indices.numel()))
        _ref_triton_scatter_(state, indices, source)

    desc_4 = _FakeGraphDesc(_FakeCUDAGraphMode.FULL, num_reqs=4, uniform_token_count=1, num_tokens=4)
    target_mgr = _FakeModelAclGraphManager(
        h.runner,
        h.npu_env,
        {_FakeCUDAGraphMode.FULL: [desc_4]},
        capture_on_capture_stream=True,
    )
    h.runner.cudagraph_manager = target_mgr

    class _StepRunner:
        def __init__(self, vllm_config: Any) -> None:
            self.vllm_config = vllm_config
            self.pcp_manager = None

        def prepare_inputs(
            self,
            scheduler_output: Any,
            batch_req_state: Any,
            batch_desc: Any,
            num_active_loras: int = 0,
        ) -> Any:
            del scheduler_output, batch_req_state, batch_desc
            return self._next_batch

        def execute_model(self, scheduler_output: Any, dummy_run: bool = False, is_profile: bool = False) -> Any:
            del dummy_run, is_profile
            return self.prepare_inputs(scheduler_output, self._next_req_state, self._next_desc)

    vllm_cfg = NS(
        model_config=NS(enforce_eager=False),
        compilation_config=NS(cudagraph_mode=_FakeCUDAGraphMode.FULL_DECODE_ONLY),
        speculative_config=None,
        cache_config=NS(use_replayssm=False),
    )
    step_runner = _StepRunner(vllm_cfg)
    real_gate = sched_mod.V2SchedulerEvidence(_StepRunner, capture_guard=lambda: True)
    real_gate.install()
    agree_calls: list[int] = []
    real_gate.set_max_rows_per_source(64)
    real_gate.set_step_agreement(
        lambda accepted, digest, rows, local_error=None: (agree_calls.append(rows), bool(accepted))[1]
    )
    real_gate.set_steady_state_predicate(h.controller.is_verified_fast_replay)

    def _run_sched_step(actual_rows: int) -> None:
        import numpy as np

        rids = [f"r{i}" for i in range(actual_rows)]
        sched_out = NS(
            num_scheduled_tokens={rid: 1 for rid in rids},
            scheduled_spec_decode_tokens={rid: [] for rid in rids},
        )
        step_runner._next_req_state = NS(
            req_ids=rids,
            num_scheduled_tokens=np.ones(actual_rows, dtype=np.int32),
            is_prefilling_np=np.zeros(actual_rows, dtype=np.bool_),
            prefill_len_np=np.full(actual_rows, 4, dtype=np.int32),
            num_computed_prefill_tokens_np=np.full(actual_rows, 4, dtype=np.int32),
        )
        step_runner._next_desc = desc_4
        step_runner._next_batch = NS(
            is_dummy=False,
            req_ids=rids,
            num_reqs=actual_rows,
            num_tokens=actual_rows,
            num_draft_tokens=0,
            num_tokens_after_padding=4,
            num_reqs_after_padding=4,
            num_computed_tokens_np=np.full(actual_rows, 4, dtype=np.int32),
        )
        step_runner.execute_model(sched_out, dummy_run=False, is_profile=False)

    all_reduce_count = [0]

    def _count_all_reduce(*args: Any, **kwargs: Any) -> None:
        del args, kwargs
        all_reduce_count[0] += 1

    stubs = _runtime_stubs(mods=MODS)
    with (
        patch.dict(sys.modules, stubs),
        patch.object(torch, "npu", h.npu_env, create=True),
        patch.object(torch.distributed, "all_reduce", side_effect=_count_all_reduce),
        patch.object(
            session_mod,
            "_get_triton_state_index_ops",
            return_value=(_counting_gather, _counting_scatter, lambda *a, **k: None),
        ),
    ):
        try:
            target_mgr.capture(h.model, h.runner.model_state)
            plan = h.controller._plans[desc_4]
            assert plan.direct_live_ssm is False
            assert plan.in_graph_ssm_commit is True
            assert plan.is_self_contained_ssm is True
            assert plan.verified_once is False
            assert h.controller.is_verified_fast_replay(desc_4) is False

            # Capture + warmup ran on (-1) slots -> zero mutation to ANY live cache slot or shared padding bytes!
            for s in range(8):
                assert torch.all(conv0[s] == float(10 + s))
                assert torch.all(rec0[s] == float(100 + s))
                assert torch.all(conv2[s] == float(20 + s))
                assert torch.all(rec2[s] == float(200 + s))
            assert torch.equal(backing0[:, pad_slice0], pad0_before)
            assert torch.equal(backing2[:, pad_slice2], pad2_before)
            assert plan.slot_buffers_for(0).conv_slots_i64.tolist() == [-1, -1, -1, -1]
            assert plan.slot_buffers_for(0).rec_init_slots_i64.tolist() == [-1, -1, -1, -1]

            # Step 1 (actual_rows=2, slots [3, 1]): full preflight + step-1 status check + in-graph commit!
            _run_sched_step(actual_rows=2)
            assert len(agree_calls) == 1
            _set_non_spec_metadata(h, active_rows=2, padded_rows=4, conv_slots=[3, 1], rec_slots=[3, 1])
            gather_calls.clear()
            scatter_calls.clear()
            target_mgr.run_fullgraph(desc_4)

            assert plan.verified_once is True
            assert h.controller.is_verified_fast_replay(desc_4) is True
            assert plan.last_active_rows == 2
            assert plan.slot_buffers_for(0).conv_slots_i64.tolist() == [3, 1, -1, -1]
            assert plan.slot_buffers_for(0).rec_init_slots_i64.tolist() == [3, 1, -1, -1]
            assert plan.bucket.shared_inputs["state_indices"].tolist() == [[0, 0], [1, 1], [-1, -1], [-1, -1]]
            # 2 KDA layers x 2 tensors (conv + rec) = 4 gathers + 4 scatters inside the replayed graph.
            assert len(gather_calls) == 4 and len(scatter_calls) == 4
            # Only slots 3 and 1 updated (+1 conv, +2 rec); slot 0 and all other slots + padding untouched!
            for s in range(8):
                d_conv = 1.0 if s in (3, 1) else 0.0
                d_rec = 2.0 if s in (3, 1) else 0.0
                assert torch.all(conv0[s] == float(10 + s) + d_conv)
                assert torch.all(rec0[s] == float(100 + s) + d_rec)
                assert torch.all(conv2[s] == float(20 + s) + d_conv)
                assert torch.all(rec2[s] == float(200 + s) + d_rec)
            assert torch.equal(backing0[:, pad_slice0], pad0_before)
            assert torch.equal(backing2[:, pad_slice2], pad2_before)

            # Step 2 (steady state, shrink actual_rows=1, slot [2]): ZERO Gloo all_reduce, lazy -1 padding!
            _run_sched_step(actual_rows=1)
            assert len(agree_calls) == 1  # Skipped steady-state Gloo agreement!
            _set_non_spec_metadata(h, active_rows=1, padded_rows=4, conv_slots=[2], rec_slots=[2])
            ar_before = all_reduce_count[0]
            target_mgr.run_fullgraph(desc_4)
            assert all_reduce_count[0] == ar_before  # Zero dist.all_reduce in preflight or commit!
            assert plan.last_active_rows == 1
            assert plan.slot_buffers_for(0).conv_slots_i64.tolist() == [2, -1, -1, -1]
            assert plan.slot_buffers_for(0).rec_init_slots_i64.tolist() == [2, -1, -1, -1]
            assert plan.bucket.shared_inputs["state_indices"].tolist() == [[0, 0], [-1, -1], [-1, -1], [-1, -1]]
            assert torch.all(conv0[2] == 13.0) and torch.all(rec0[2] == 104.0)
            assert torch.all(conv0[1] == 12.0) and torch.all(rec0[1] == 103.0)  # Untouched!
            assert torch.all(conv0[0] == 10.0) and torch.all(rec0[0] == 100.0)  # Untouched!
            assert torch.equal(backing0[:, pad_slice0], pad0_before)
            assert torch.equal(backing2[:, pad_slice2], pad2_before)

            # Step 3 (grow back actual_rows=3, slots [0, 3, 2]): row 3 stays -1, zero all_reduce!
            _run_sched_step(actual_rows=3)
            assert len(agree_calls) == 1
            _set_non_spec_metadata(h, active_rows=3, padded_rows=4, conv_slots=[0, 3, 2], rec_slots=[0, 3, 2])
            ar_before = all_reduce_count[0]
            target_mgr.run_fullgraph(desc_4)
            assert all_reduce_count[0] == ar_before
            assert plan.last_active_rows == 3
            assert plan.slot_buffers_for(0).conv_slots_i64.tolist() == [0, 3, 2, -1]
            assert torch.all(conv0[0] == 11.0) and torch.all(rec0[0] == 102.0)
            assert torch.all(conv0[3] == 15.0) and torch.all(rec0[3] == 107.0)
            assert torch.all(conv0[2] == 14.0) and torch.all(rec0[2] == 106.0)
            assert torch.all(conv0[4] == 14.0) and torch.all(rec0[4] == 104.0)  # Untouched!

            # Live pointer change is caught immediately by _fast_preflight_replay.
            h.layer0.self_attn.kv_cache = (conv0.clone(), rec0)
            ok_bad, _, _, err_bad = h.controller._preflight_replay(plan)
            assert ok_bad is False and err_bad is not None
            h.layer0.self_attn.kv_cache = (conv0, rec0)

            # Non-zero status during a checked step (e.g. step-1 or periodic check) raises MegaKernelCollectiveError.
            plan.verified_once = False
            fail_next_status[0] = True
            _set_non_spec_metadata(h, active_rows=1, padded_rows=4, conv_slots=[5], rec_slots=[5])
            with pytest.raises(collectives_mod.MegaKernelCollectiveError, match="status check failed"):
                target_mgr.run_fullgraph(desc_4)
        finally:
            real_gate.uninstall()
            h.controller.close()
            for sess in h.sessions:
                sess.close()


def test_in_graph_ssm_commit_rejects_when_triton_unavailable_or_dim_first() -> None:
    """Verify in_graph_ssm_commit falls back safely when Triton ops are missing or conv_state is dim-first."""
    session_mod = MODS["mega_kernel_torch_session"]
    h = _build_controller_harness(mods=MODS, world=1, control_group=None, allow_prepared_capture=True)
    _, conv0, rec0, _, _ = _make_hybrid_strided_kda_cache(num_blocks=8, heads=1)
    _, conv2, rec2, _, _ = _make_hybrid_strided_kda_cache(num_blocks=8, heads=1)
    h.layer0.self_attn.kv_cache = (conv0, rec0)
    h.layer2.self_attn.kv_cache = (conv2, rec2)
    h.controller.direct_live_ssm = True
    h.controller.fast_full_graph_replay = True

    desc_4 = _FakeGraphDesc(_FakeCUDAGraphMode.FULL, num_reqs=4, uniform_token_count=1, num_tokens=4)
    desc_2 = _FakeGraphDesc(_FakeCUDAGraphMode.FULL, num_reqs=2, uniform_token_count=1, num_tokens=2)
    stubs = _runtime_stubs(mods=MODS)
    with (
        patch.dict(sys.modules, stubs),
        patch.object(torch, "npu", h.npu_env, create=True),
        patch.object(torch.distributed, "all_reduce", side_effect=lambda *a, **k: None),
    ):
        try:
            # 1. Triton unavailable -> in_graph_ssm_commit=False
            with patch.object(session_mod, "_get_triton_state_index_ops", return_value=None):
                plan_no_triton = h.controller.prepare_capture_plan(desc_4, h.npu_env.capture_stream)
                assert plan_no_triton is not None
                assert plan_no_triton.direct_live_ssm is False
                assert plan_no_triton.in_graph_ssm_commit is False
                assert plan_no_triton.slot_buffers_for(0).conv_slots_i64.tolist() == [0, 0, 0, 0]

            # 2. conv_state dim-first -> in_graph_ssm_commit=False even with Triton ops present
            h.layer0.self_attn._conv_state_dim_first = True
            h.layer0.self_attn.kv_cache = (conv0.transpose(-1, -2).contiguous(), rec0)
            with patch.object(
                session_mod,
                "_get_triton_state_index_ops",
                return_value=(_ref_triton_gather_out, _ref_triton_scatter_, lambda *a, **k: None),
            ):
                plan_dim_first = h.controller.prepare_capture_plan(desc_2, h.npu_env.capture_stream)
                assert plan_dim_first is not None
                assert plan_dim_first.direct_live_ssm is False
                assert plan_dim_first.in_graph_ssm_commit is False
        finally:
            h.controller.close()
            for sess in h.sessions:
                sess.close()


def test_strided_hybrid_direct_live_ssm_skips_triton_and_prov_pools() -> None:
    """Verify supports_strided_live_ssm=True upgrades hybrid strided KDA cache directly to direct_live_ssm=True."""
    session_mod = MODS["mega_kernel_torch_session"]
    h = _build_controller_harness(mods=MODS, world=1, control_group=None, allow_prepared_capture=True)
    backing0, conv0, rec0, _, pad_slice0 = _make_hybrid_strided_kda_cache(num_blocks=8, heads=1)
    backing2, conv2, rec2, _, pad_slice2 = _make_hybrid_strided_kda_cache(num_blocks=8, heads=1)
    for s in range(8):
        conv0[s].fill_(float(10 + s))
        rec0[s].fill_(float(100 + s))
        conv2[s].fill_(float(20 + s))
        rec2[s].fill_(float(200 + s))
    pad0_before = backing0[:, pad_slice0].clone()
    pad2_before = backing2[:, pad_slice2].clone()

    h.layer0.self_attn.kv_cache = (conv0, rec0)
    h.layer2.self_attn.kv_cache = (conv2, rec2)
    h.controller.direct_live_ssm = True
    h.controller.fast_full_graph_replay = True
    h.controller.status_check_interval = 0

    # Enable strided live SSM support on sessions (mirrors updated megakernel_mhc_kda_moe extension).
    idx_state_indices = MODS["mega_kernel_abi"].MC2_INPUT_NAMES.index("state_indices")
    idx_conv = MODS["mega_kernel_abi"].MC2_INPUT_NAMES.index("conv_state")
    idx_rec = MODS["mega_kernel_abi"].MC2_INPUT_NAMES.index("recurrent_state")

    def _make_direct_strided_op():
        def _sim_op(inputs, outputs, int_attrs, float_attrs, *groups):
            del int_attrs, float_attrs, groups
            si = inputs[idx_state_indices]
            cs = inputs[idx_conv]
            rs = inputs[idx_rec]
            assert not cs.is_contiguous() and not rs.is_contiguous()
            for r in range(si.shape[0]):
                c_slot = int(si[r, 0].item())
                r_slot = int(si[r, 1].item())
                if c_slot >= 0:
                    cs[c_slot].add_(1.0)
                if r_slot >= 0:
                    rs[r_slot].add_(2.0)
            outputs[37].fill_(1.0)
            outputs[15].fill_(1.0)
            outputs[17][:, :4].fill_(0.25)
            outputs[18][:, :16].fill_(0.5)
            for s_idx in MODS["mega_kernel_abi"].STATUS_OUTPUT_INDICES:
                outputs[s_idx].zero_()
            return outputs

        return _sim_op

    for sess in h.sessions:
        sess.supports_strided_live_ssm = True
        sess._op = _make_direct_strided_op()
        sess._prepare_fn = None

    desc_4 = _FakeGraphDesc(_FakeCUDAGraphMode.FULL, num_reqs=4, uniform_token_count=1, num_tokens=4)
    target_mgr = _FakeModelAclGraphManager(
        h.runner,
        h.npu_env,
        {_FakeCUDAGraphMode.FULL: [desc_4]},
        capture_on_capture_stream=True,
    )
    h.runner.cudagraph_manager = target_mgr
    triton_invoked = [0]

    def _forbid_triton(*args: Any, **kwargs: Any) -> None:
        del args, kwargs
        triton_invoked[0] += 1
        raise AssertionError("Triton gather/scatter must not run when direct_live_ssm=True")

    all_reduce_count = [0]
    stubs = _runtime_stubs(mods=MODS)
    with (
        patch.dict(sys.modules, stubs),
        patch.object(torch, "npu", h.npu_env, create=True),
        patch.object(
            torch.distributed,
            "all_reduce",
            side_effect=lambda *a, **k: all_reduce_count.__setitem__(0, all_reduce_count[0] + 1),
        ),
        patch.object(
            session_mod,
            "_get_triton_state_index_ops",
            return_value=(_forbid_triton, _forbid_triton, _forbid_triton),
        ),
    ):
        try:
            target_mgr.capture(h.model, h.runner.model_state)
            plan = h.controller._plans[desc_4]
            assert plan.direct_live_ssm is True
            assert plan.in_graph_ssm_commit is False
            # Provisional pools were never pre-allocated when strided direct_live_ssm succeeded!
            for sess in h.sessions:
                assert sess._prov_conv_pool is None
                assert sess._prov_rec_pool is None
            # Bound live tensors are the original strided hybrid cache views directly.
            assert plan.layer_bindings[0].prov_conv is conv0
            assert plan.layer_bindings[0].prov_rec is rec0
            assert plan.layer_bindings[2].prov_conv is conv2
            assert plan.layer_bindings[2].prov_rec is rec2
            # Warmup/capture ran with (-1, -1) -> zero cache or padding mutation.
            for s in range(8):
                assert torch.all(conv0[s] == float(10 + s))
                assert torch.all(rec0[s] == float(100 + s))
            assert torch.equal(backing0[:, pad_slice0], pad0_before)
            assert torch.equal(backing2[:, pad_slice2], pad2_before)

            # Step 1: active slots [4, 2] updated directly in-place, zero Triton calls.
            _set_non_spec_metadata(h, active_rows=2, padded_rows=4, conv_slots=[4, 2], rec_slots=[4, 2])
            target_mgr.run_fullgraph(desc_4)
            assert triton_invoked[0] == 0
            assert plan.verified_once is True
            assert h.controller.is_verified_fast_replay(desc_4) is True
            for s in range(8):
                dc = 1.0 if s in (4, 2) else 0.0
                dr = 2.0 if s in (4, 2) else 0.0
                assert torch.all(conv0[s] == float(10 + s) + dc)
                assert torch.all(rec0[s] == float(100 + s) + dr)
                assert torch.all(conv2[s] == float(20 + s) + dc)
                assert torch.all(rec2[s] == float(200 + s) + dr)
            assert torch.equal(backing0[:, pad_slice0], pad0_before)
            assert torch.equal(backing2[:, pad_slice2], pad2_before)

            # Step 2 (steady state, shrink to 1 row, slot [6]): zero all_reduce, zero Triton, lazy -1 pad.
            _set_non_spec_metadata(h, active_rows=1, padded_rows=4, conv_slots=[6], rec_slots=[6])
            ar_before = all_reduce_count[0]
            target_mgr.run_fullgraph(desc_4)
            assert all_reduce_count[0] == ar_before
            assert triton_invoked[0] == 0
            si = plan.slot_buffers_for(0).state_indices_i32
            assert si is not None and si.tolist() == [[6, 6], [-1, -1], [-1, -1], [-1, -1]]
            assert torch.all(conv0[6] == 17.0) and torch.all(rec0[6] == 108.0)
            assert torch.all(conv0[0] == 10.0) and torch.all(rec0[0] == 100.0)
            assert torch.equal(backing0[:, pad_slice0], pad0_before)
            assert torch.equal(backing2[:, pad_slice2], pad2_before)
        finally:
            h.controller.close()
            for sess in h.sessions:
                sess.close()


def test_strided_direct_live_ssm_rejects_unaligned_ptr_or_row_stride() -> None:
    """Verify _check_local_direct_live_ssm rejects strided caches violating 32-byte base or row stride alignment."""
    h = _build_controller_harness(mods=MODS, world=1, control_group=None, allow_prepared_capture=True)
    h.controller.direct_live_ssm = True
    for sess in h.sessions:
        sess.supports_strided_live_ssm = True

    try:
        # 1) Unaligned base pointer (data_ptr() % 32 != 0) on strided conv_state.
        _, conv_ok, rec_ok, _, _ = _make_hybrid_strided_kda_cache(num_blocks=8, heads=1)
        raw_u8 = torch.zeros(8 * 4096 + 64, dtype=torch.uint8)
        misalign = 2 if (raw_u8.data_ptr() % 32 == 0) else 0
        unaligned_bf16 = raw_u8[misalign : misalign + 8 * 4096].view(torch.bfloat16)
        conv_bad_ptr = torch.as_strided(unaligned_bf16, size=(8, 3, 384), stride=(2048, 384, 1))
        assert conv_bad_ptr.data_ptr() % 32 != 0
        h.layer0.self_attn.kv_cache = (conv_bad_ptr, rec_ok)
        h.layer2.self_attn.kv_cache = (conv_ok, rec_ok)
        ok, is_strided, reason = h.controller._check_local_direct_live_ssm()
        assert ok is False and is_strided is False
        assert reason is not None and "32-byte" in reason

        # 2) Aligned base pointer, but unaligned row stride (stride(0) * elem_size % 32 != 0).
        align_off = (-raw_u8.data_ptr()) % 32
        aligned_bf16 = raw_u8[align_off : align_off + 8 * 4096].view(torch.bfloat16)
        # Row width = 3 * 384 = 1152 bf16 elems; stride 1153 -> 2306 bytes (% 32 == 2 != 0).
        conv_bad_stride = torch.as_strided(aligned_bf16, size=(8, 3, 384), stride=(1153, 384, 1))
        assert conv_bad_stride.data_ptr() % 32 == 0
        assert (conv_bad_stride.stride(0) * conv_bad_stride.element_size()) % 32 != 0
        h.layer0.self_attn.kv_cache = (conv_bad_stride, rec_ok)
        ok2, is_strided2, reason2 = h.controller._check_local_direct_live_ssm()
        assert ok2 is False and is_strided2 is False
        assert reason2 is not None and "32-byte" in reason2
    finally:
        with patch.object(torch.distributed, "all_reduce", side_effect=lambda *a, **k: None):
            h.controller.close()
            for sess in h.sessions:
                sess.close()


def test_kda_mla_boundary_exit_zero_copy_and_prefill_skips_gloo() -> None:
    """Verify FULL_DECODE_ONLY returning custom op skips hidden/residual exit copies and prefill skips Gloo."""
    import numpy as np

    adapter_mod = MODS["mega_kernel_adapter"]
    graph_mod = MODS["mega_kernel_graph"]
    sched_mod = MODS["mega_kernel_scheduler"]

    h = _build_controller_harness(mods=MODS, world=1, control_group=None, allow_prepared_capture=True)
    # Harness has KDA layers 0 and 2 separated by native MLA layer 1, so layer 0 is a KDA->MLA exit boundary.
    l0 = h.layer0
    for idx, (lyr, backend) in enumerate(h.entries):
        for ad_attr in ("_megakernel_original_forward", "_megakernel_layer_key", "_megakernel_stats"):
            if hasattr(lyr, ad_attr):
                delattr(lyr, ad_attr)
        lyr.forward = lambda pos, x, r=None, p=None, c=None, _i=idx: (
            x + 10.0,
            torch.full((x.shape[0], 4, x.shape[1]), 1.0, dtype=x.dtype),
            torch.full((x.shape[0], 4, 1), 0.25, dtype=torch.float32),
            torch.full((x.shape[0], 4, 4), 0.5, dtype=torch.float32),
        )
        adapter_mod.DecodeLayerAdapter(
            backend,
            lambda _l, _e: True,
            h.gate.execution_mode,
            h.gate.is_pure_decode,
            coordinator=h.coord,
        ).install(lyr, use_custom_op=True, needs_output_buffer=False, graph_controller=h.controller)

    h.controller.direct_live_ssm = True
    h.controller.fast_full_graph_replay = True
    h.controller.status_check_interval = 0
    desc_4 = _FakeGraphDesc(_FakeCUDAGraphMode.FULL, num_reqs=4, uniform_token_count=1, num_tokens=4)
    desc_none = _FakeGraphDesc(_FakeCUDAGraphMode.NONE, num_reqs=2, uniform_token_count=None, num_tokens=513)

    # 1. Verify controller.can_skip_non_decode_step_agreement skips Gloo on prefill/mixed BEFORE any FULL replay.
    class _StepRunner:
        pcp_manager = None

        def __init__(self, vllm_config: Any):
            self.vllm_config = vllm_config
            self._next_req_state = None
            self._next_desc = None
            self._next_batch = None

        def prepare_inputs(self, scheduler_output, batch_req_state, batch_desc, num_active_loras=0):
            del scheduler_output, batch_req_state, batch_desc, num_active_loras
            return self._next_batch

        def execute_model(self, scheduler_output, dummy_run=False, is_profile=False):
            del dummy_run, is_profile
            self.prepare_inputs(scheduler_output, self._next_req_state, self._next_desc, 0)
            return real_gate.is_pure_decode()

    vllm_cfg = NS(
        model_config=NS(enforce_eager=False),
        compilation_config=NS(cudagraph_mode=_FakeCUDAGraphMode.FULL_DECODE_ONLY),
        speculative_config=None,
        cache_config=NS(use_replayssm=False),
    )
    step_runner = _StepRunner(vllm_cfg)
    real_gate = sched_mod.V2SchedulerEvidence(_StepRunner, capture_guard=lambda: True)
    real_gate.install()
    agree_calls: list[bool] = []
    real_gate.set_max_rows_per_source(64)
    real_gate.set_step_agreement(
        lambda accepted, digest, rows, err=None: agree_calls.append(bool(accepted)) or accepted
    )
    real_gate.set_steady_state_predicate(h.controller.is_verified_fast_replay)
    real_gate.set_skip_non_decode_predicate(h.controller.can_skip_non_decode_step_agreement)

    stubs = _runtime_stubs(mods=MODS)
    with (
        patch.dict(sys.modules, stubs),
        patch.object(torch, "npu", h.npu_env, create=True),
        patch.object(torch.distributed, "all_reduce", side_effect=lambda *a, **k: None),
    ):
        try:
            # Prefill step before any FULL graph replay -> ZERO Gloo agreement calls.
            step_runner._next_req_state = NS(
                req_ids=["p0", "p1"],
                num_scheduled_tokens=np.array([512, 512], dtype=np.int32),
                is_prefilling_np=np.array([True, True], dtype=np.bool_),
                prefill_len_np=np.array([512, 512], dtype=np.int32),
                num_computed_prefill_tokens_np=np.array([0, 0], dtype=np.int32),
            )
            step_runner._next_desc = desc_none
            step_runner._next_batch = NS(
                is_dummy=False,
                req_ids=["p0", "p1"],
                num_reqs=2,
                num_tokens=1024,
                num_draft_tokens=0,
                num_tokens_after_padding=1024,
                num_computed_tokens_np=np.array([0, 0], dtype=np.int32),
            )
            sched_prefill = NS(
                num_scheduled_tokens={"p0": 512, "p1": 512},
                scheduled_spec_decode_tokens={"p0": [], "p1": []},
            )
            assert step_runner.execute_model(sched_prefill) is False
            assert agree_calls == []

            # Mixed chunked-prefill step (non-uniform counts) -> ZERO Gloo agreement calls.
            step_runner._next_req_state = NS(
                req_ids=["p0", "d1"],
                num_scheduled_tokens=np.array([512, 1], dtype=np.int32),
                is_prefilling_np=np.array([True, False], dtype=np.bool_),
                prefill_len_np=np.array([512, 512], dtype=np.int32),
                num_computed_prefill_tokens_np=np.array([0, 512], dtype=np.int32),
            )
            step_runner._next_batch = NS(
                is_dummy=False,
                req_ids=["p0", "d1"],
                num_reqs=2,
                num_tokens=513,
                num_draft_tokens=0,
                num_tokens_after_padding=513,
                num_computed_tokens_np=np.array([0, 512], dtype=np.int32),
            )
            sched_mixed = NS(
                num_scheduled_tokens={"p0": 512, "d1": 1},
                scheduled_spec_decode_tokens={"p0": [], "d1": []},
            )
            assert step_runner.execute_model(sched_mixed) is False
            assert agree_calls == []

            # Eager pure-decode step (cg_mode=NONE, pure=True) -> MUST still agree via Gloo.
            step_runner._next_req_state = NS(
                req_ids=["d0", "d1"],
                num_scheduled_tokens=np.array([1, 1], dtype=np.int32),
                is_prefilling_np=np.array([False, False], dtype=np.bool_),
                prefill_len_np=np.array([512, 512], dtype=np.int32),
                num_computed_prefill_tokens_np=np.array([512, 512], dtype=np.int32),
            )
            step_runner._next_batch = NS(
                is_dummy=False,
                req_ids=["d0", "d1"],
                num_reqs=2,
                num_tokens=2,
                num_draft_tokens=0,
                num_tokens_after_padding=2,
                num_computed_tokens_np=np.array([512, 512], dtype=np.int32),
            )
            sched_eager = NS(
                num_scheduled_tokens={"d0": 1, "d1": 1},
                scheduled_spec_decode_tokens={"d0": [], "d1": []},
            )
            assert step_runner.execute_model(sched_eager) is True
            assert agree_calls == [True]

            # 2. Verify KDA->MLA boundary exit returns bank[37]/[15] zero-copy and contiguous compact_post/comb.
            stream = h.npu_env.current_stream(torch.device("cpu"))
            plan = h.controller.prepare_capture_plan(desc_4, stream)
            assert plan is not None
            assert 0 not in plan.direct_next_layers
            b0 = plan.layer_bindings[0]
            tok = h.controller._active_capture_plan.set(plan)
            try:
                out_h, out_r, out_p, out_c = l0.forward(
                    torch.zeros(4, dtype=torch.int64),
                    torch.ones(4, 4096, dtype=torch.bfloat16),
                )
            finally:
                h.controller._active_capture_plan.reset(tok)
            assert out_h.data_ptr() == b0.bank.non_status[37].data_ptr()
            assert out_r.data_ptr() == b0.bank.non_status[15].data_ptr()
            assert out_p.data_ptr() == b0.bank.compact_post.data_ptr() and out_p.is_contiguous()
            assert out_c.data_ptr() == b0.bank.compact_comb.data_ptr() and out_c.is_contiguous()
            assert isinstance(graph_mod.MegaKernelGraphController, type)
        finally:
            real_gate.uninstall()
            h.controller.close()
            for sess in h.sessions:
                sess.close()
