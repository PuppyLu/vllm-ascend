import importlib.util
import sys
import types
from pathlib import Path
from types import SimpleNamespace as N

import torch


# Fake only the integration surfaces. No NPU, HCCL or model validation implied.
def install(name):
    mod = types.ModuleType(name)
    sys.modules[name] = mod
    return mod


for n in ["cross_rank_prototype", "vllm", "vllm_ascend", "vllm_ascend.models", "vllm_ascend.models.glm5next"]:
    install(n)
collectives = install("vllm_ascend.models.glm5next.mega_kernel_collectives")


def agree(err, dev, group, label):
    if err:
        raise err


collectives.agree_or_abort = agree


collectives_path = Path(__file__).resolve().parents[3] / "vllm_ascend/models/glm5next/mega_kernel_collectives.py"
collectives_spec = importlib.util.spec_from_file_location("live_collectives_cpu_test", collectives_path)
actual_collectives = importlib.util.module_from_spec(collectives_spec)
collectives_spec.loader.exec_module(actual_collectives)
collectives.enable_diagnostic_route_capture = actual_collectives.enable_diagnostic_route_capture
collectives.MegaKernelCollectiveError = actual_collectives.MegaKernelCollectiveError
context = install("vllm.forward_context")
context.get_forward_context = lambda: N()
install("vllm.distributed")
kv = install("vllm.distributed.kv_transfer")
kv.has_kv_transfer_group = lambda: False
asc = install("vllm_ascend.ascend_config")
asc.get_ascend_config = lambda: N(enable_force_eplb=False)
ad = install("vllm_ascend.models.glm5next.mega_kernel_adapter")
ad.prepare_decode_inputs = lambda *a, **kw: N(state_indices=torch.tensor([[0, 0], [1, 1]], dtype=torch.int32))
ad._copy_live_kda_slots = lambda cache, indices: tuple(t.clone() for t in cache)


class Evt:
    def __init__(self, enable_timing):
        pass

    def record(self, s):
        pass

    def elapsed_time(self, e):
        return 1.0


class Npu:
    Event = Evt

    @staticmethod
    def synchronize():
        pass

    @staticmethod
    def current_stream(device):
        return N()

    @staticmethod
    def is_current_stream_capturing():
        return False


torch.npu = Npu()
spec = importlib.util.spec_from_file_location(
    "live", Path(__file__).resolve().parents[3] / "vllm_ascend/models/glm5next/mega_kernel_layer_bench.py"
)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)

# TP8 original router sees only its token partition. Verify that the comparison
# maps it back to the matching source rows and rejects an invalid mask.
prepare_cls = type("PrepareAndFinalizeWithMC2", (), {"__module__": "vllm_ascend.ops.fused_moe.prepare_finalize"})
prepare = prepare_cls()
prepare.tp_size, prepare.tp_rank, prepare.replace_allreduce = 8, 3, False
extra = N(moe_comm_method=N(prepare_finalize=prepare), padded_num_tokens=64, mc2_mask=torch.ones(64, dtype=torch.bool))
forward_context = install("vllm_ascend.ascend_forward_context")
forward_context._EXTRA_CTX = extra
full_ids = torch.arange(64 * 8, dtype=torch.int32).reshape(64, 8)
full_weights = torch.ones(64, 8)
indices = m._original_route_indices(64, 8, 3, 8)
assert indices.tolist() == list(range(24, 32))
m._assert_routes([(full_weights[indices], full_ids[indices])], [(full_weights, full_ids)], 64, indices)
extra.mc2_mask[24] = False
try:
    m._original_route_indices(64, 8, 3, 8)
except ValueError:
    pass
else:
    raise AssertionError("invalid route mask accepted")
extra.mc2_mask[24] = True
m.dist.get_world_size = lambda group: 1
m.dist.get_rank = lambda group: 0
m.dist.barrier = lambda group: None
m.dist.all_gather_object = lambda out, value, group: out.__setitem__(0, value)


class Routed:
    def _select_experts(self, *args, **kwargs):
        return torch.full((2, 8), 0.125), torch.arange(8, dtype=torch.int32).repeat(2, 1)


routed = Routed()
layer = N(
    layer_idx=5,
    self_attn=N(kv_cache=(torch.zeros(3, 3, 4), torch.zeros(3, 1, 2, 2)), _conv_state_dim_first=False),
    mlp=N(experts=N(routed_experts=routed)),
    _megakernel_stats={"hits": 0},
    _megakernel_session=N(last_route_weights=None, last_route_ids=None, capture_routes=False),
)
capture_modes = []


def actual(positions, hidden, residual, post, comb):
    routed._select_experts()
    layer.self_attn.kv_cache[0][0] += 1
    layer.self_attn.kv_cache[1][1] += 2
    return (hidden.clone(), None, None, None)


def fused(*args):
    result = actual(*args)
    capture_modes.append(layer._megakernel_session.capture_routes)
    if layer._megakernel_session.capture_routes:
        layer._megakernel_session.last_route_weights = torch.full((2, 8), 0.125)
        layer._megakernel_session.last_route_ids = torch.arange(8, dtype=torch.int32).repeat(2, 1)
    layer._megakernel_stats["hits"] += 1
    return result


layer._megakernel_original_forward = actual
layer._megakernel_benchmark_forward = fused
before = tuple(t.clone() for t in layer.self_attn.kv_cache)
result = m.measure(
    layer,
    torch.tensor([1, 2]),
    torch.ones(2, 4),
    None,
    None,
    None,
    control_group=N(),
    control_device="cpu",
    consumer_ready=lambda mode, out: None,
    events_join_required_work=True,
    logical_step_agreed=True,
    expected_rows=2,
    warmup=1,
    samples=2,
)
assert result["status"] == "PAIRED_LIVE_LAYER_PASS" and result["summary"]["speedup_event_ms"] == 1
assert capture_modes == [True, False, False, False]
assert layer._megakernel_session.capture_routes is False
assert all(torch.equal(t, x) for t, x in zip(layer.self_attn.kv_cache, before))
assert "_select_experts" not in routed.__dict__
print("CPU protocol smoke: passed; no A3 or model test")


def internal_fused(positions, hidden, residual, post, comb):
    # Internal routing does not call the model's _select_experts. Its real
    # device outputs, not a reconstructed reference route, must be compared.
    layer._megakernel_session.last_route_weights = torch.full((2, 8), 0.125)
    layer._megakernel_session.last_route_ids = torch.arange(8, dtype=torch.int32).repeat(2, 1)
    layer.self_attn.kv_cache[0][0] += 1
    layer.self_attn.kv_cache[1][1] += 2
    layer._megakernel_stats["hits"] += 1
    return (hidden.clone(), None, None, None)


layer._megakernel_session = N(last_route_weights=None, last_route_ids=None, capture_routes=False)
layer._megakernel_benchmark_forward = internal_fused
result = m.measure(
    layer,
    torch.tensor([1, 2]),
    torch.ones(2, 4),
    None,
    None,
    None,
    control_group=N(),
    control_device="cpu",
    consumer_ready=lambda mode, out: None,
    events_join_required_work=True,
    logical_step_agreed=True,
    expected_rows=2,
    warmup=0,
    samples=1,
)
assert result["status"] == "PAIRED_LIVE_LAYER_PASS" and result["device_consumer_snapshot"] is True

# Older runtimes always return actual route snapshots, with no capture flag.
# Run the real diagnostic path and check that it neither invents the switch
# nor discards real routes while restoring the model's state.
legacy_session = N(last_route_weights=None, last_route_ids=None)
layer._megakernel_session = legacy_session
result = m.measure(
    layer,
    torch.tensor([1, 2]),
    torch.ones(2, 4),
    None,
    None,
    None,
    control_group=N(),
    control_device="cpu",
    consumer_ready=lambda mode, out: None,
    events_join_required_work=True,
    logical_step_agreed=True,
    expected_rows=2,
    warmup=0,
    samples=1,
)
assert result["status"] == "PAIRED_LIVE_LAYER_PASS"
assert not hasattr(legacy_session, "capture_routes")
assert legacy_session.last_route_ids is not None and legacy_session.last_route_weights is not None
assert all(torch.equal(t, x) for t, x in zip(layer.self_attn.kv_cache, before))

# Restore a new-style session for the existing failure-path check.
layer._megakernel_session = N(
    last_route_weights=legacy_session.last_route_weights,
    last_route_ids=legacy_session.last_route_ids,
    capture_routes=False,
)


def bad_fused(*args):
    result = actual(*args)
    layer.self_attn.kv_cache[1][0] += 5
    layer._megakernel_stats["hits"] += 1
    return result


layer._megakernel_benchmark_forward = bad_fused
try:
    m.measure(
        layer,
        torch.tensor([1, 2]),
        torch.ones(2, 4),
        None,
        None,
        None,
        control_group=N(),
        control_device="cpu",
        consumer_ready=lambda mode, out: None,
        events_join_required_work=True,
        logical_step_agreed=True,
        expected_rows=2,
        warmup=0,
        samples=1,
    )
except AssertionError as e:
    assert "recurrent_state" in str(e)
else:
    raise AssertionError("bad state was accepted")
assert all(torch.equal(t, x) for t, x in zip(layer.self_attn.kv_cache, before))
assert "_select_experts" not in routed.__dict__
assert layer._megakernel_session.capture_routes is False
print("CPU failure and state-restoration smoke: passed")

# Route tie-order swap: identical top-8 expert set with swapped slot order must pass
# once weights are aligned by expert ID, while a genuinely different expert must fail.
tie_ref_ids = torch.tensor([[10, 20, 30, 40, 50, 60, 84, 108]], dtype=torch.int64)
tie_ref_w = torch.tensor([[0.20, 0.18, 0.15, 0.12, 0.10, 0.09, 0.0801, 0.0799]], dtype=torch.float32)
tie_act_ids = torch.tensor([[10, 20, 30, 40, 50, 60, 108, 84]], dtype=torch.int32)
tie_act_w = torch.tensor([[0.20, 0.18, 0.15, 0.12, 0.10, 0.09, 0.0799, 0.0801]], dtype=torch.float32)
m._assert_routes([(tie_ref_w, tie_ref_ids)], [(tie_act_w, tie_act_ids)], 1, torch.tensor([0], dtype=torch.int64))
bad_act_ids = torch.tensor([[10, 20, 30, 40, 50, 60, 84, 109]], dtype=torch.int32)
try:
    m._assert_routes([(tie_ref_w, tie_ref_ids)], [(tie_act_w, bad_act_ids)], 1, torch.tensor([0], dtype=torch.int64))
except AssertionError:
    pass
else:
    raise AssertionError("different expert ID was accepted")

# FP32 reference TP all_reduce hook: active only during untimed capture=True original run
# when world > 2, restored before timed runs, and protects against input mutation.
ar_dtypes = []


class FakeDevComm:
    quantized_ar = None

    def all_reduce(self, x):
        ar_dtypes.append(x.dtype)
        if x.dtype == torch.bfloat16:
            # Simulate multi-hop BF16 rounding drift (~0.05 > atol=0.005) while preserving direction.
            x.add_(0.05)
        return x


fake_dev_comm = FakeDevComm()
ps_mod = install("vllm.distributed.parallel_state")
ps_mod.get_tp_group = lambda: N(world_size=8, rank_in_group=0, device_communicator=fake_dev_comm)
unsharded_prepare_cls = type(
    "PrepareAndFinalizeWithAllGather", (), {"__module__": "vllm_ascend.ops.fused_moe.prepare_finalize"}
)
forward_context._EXTRA_CTX = N(moe_comm_method=N(prepare_finalize=unsharded_prepare_cls()))

m.dist.get_world_size = lambda group: 8
m.dist.get_rank = lambda group: 0
m.dist.all_gather_object = lambda out, value, group: [out.__setitem__(r, {**value, "rank": r}) for r in range(8)]


def orig_with_ar(positions, hidden, residual, post, comb):
    routed._select_experts()
    layer.self_attn.kv_cache[0][0] += 1
    layer.self_attn.kv_cache[1][1] += 2
    # In-place input mutation must not leak to fused or caller.
    hidden.mul_(1.0)
    out_h = fake_dev_comm.all_reduce(hidden.clone())
    hidden.fill_(-999.0)
    return (out_h, residual.clone(), post.clone(), comb.clone())


def fused_exact(positions, hidden, residual, post, comb):
    layer._megakernel_session.last_route_weights = torch.full((2, 8), 0.125)
    layer._megakernel_session.last_route_ids = torch.arange(8, dtype=torch.int32).repeat(2, 1)
    layer.self_attn.kv_cache[0][0] += 1
    layer.self_attn.kv_cache[1][1] += 2
    layer._megakernel_stats["hits"] += 1
    return (hidden.clone(), residual.clone(), post.clone(), comb.clone())


layer._megakernel_original_forward = orig_with_ar
layer._megakernel_benchmark_forward = fused_exact
caller_hidden = torch.linspace(1.0, 4.0, 8, dtype=torch.bfloat16).reshape(2, 4)
caller_hidden_orig = caller_hidden.clone()
caller_res = torch.ones(2, 4, dtype=torch.bfloat16)
caller_post = torch.ones(2, 4, 1, dtype=torch.float32)
caller_comb = torch.ones(2, 4, 4, dtype=torch.float32)

res_fp32 = m.measure(
    layer,
    torch.tensor([1, 2]),
    caller_hidden,
    caller_res,
    caller_post,
    caller_comb,
    control_group=N(),
    control_device="cpu",
    consumer_ready=lambda mode, out: None,
    events_join_required_work=True,
    logical_step_agreed=True,
    expected_rows=2,
    warmup=1,
    samples=2,
)
assert res_fp32["status"] == "PAIRED_LIVE_LAYER_PASS"
assert res_fp32["fp32_reference_allreduce"] is True
# Capture pair(0) promoted BF16 -> FP32; the 3 warmup+sample runs stayed unpatched BF16.
assert ar_dtypes == [torch.float32, torch.bfloat16, torch.bfloat16, torch.bfloat16]
assert "all_reduce" not in fake_dev_comm.__dict__
assert torch.equal(caller_hidden, caller_hidden_orig)

# Timed cosine guard must reject severe decorrelation (e.g. cos ~ 0.1) even under FP32 ref mode.
try:
    m._assert_pair(
        (torch.tensor([1.0, 0.0, 0.0, 0.0]), None, None, None),
        (torch.tensor([0.1, 1.0, 0.0, 0.0]), None, None, None),
        hidden_cosine_min=0.995,
    )
except AssertionError as exc:
    assert "cosine similarity" in str(exc)
else:
    raise AssertionError("decorrelated hidden was accepted")

# Upstream vLLM (torch < 2.11, fast_moe_cold_start) dispatches MoE layers sequentially via
# ForwardContext.all_moe_layers[moe_layer_index] and increments moe_layer_index on every call.
# Verify measure() keeps the cursor pinned to the target layer across all replays and restores it.
cursor_ctx = N(
    all_moe_layers=["model.layers.3.mlp.experts", "model.layers.4.mlp.experts", "model.layers.5.mlp.experts"],
    moe_layer_index=1,
)
context.get_forward_context = lambda: cursor_ctx
m.get_forward_context = lambda: cursor_ctx
layer.mlp.experts.layer_name = "model.layers.4.mlp.experts"
layer.mlp.experts._encode_layer_name = lambda: "from_forward_context"
observed_moe_layers = []


def orig_with_moe_cursor(positions, hidden, residual, post, comb):
    idx = cursor_ctx.moe_layer_index
    if idx >= len(cursor_ctx.all_moe_layers):
        raise AssertionError("moe_layer_index overflow")
    resolved = cursor_ctx.all_moe_layers[idx]
    cursor_ctx.moe_layer_index += 1
    observed_moe_layers.append(resolved)
    layer.self_attn.kv_cache[0][0] += 1
    layer.self_attn.kv_cache[1][1] += 2
    if resolved != "model.layers.4.mlp.experts":
        # Simulate dispatching to a different layer's MoE: layer 4's router is bypassed
        # and output hidden states decorrelate completely.
        wrong = torch.tensor([[1.0, -2.0, 0.5, -1.5], [-0.5, 1.5, -1.0, 2.0]], dtype=hidden.dtype)
        return (wrong, residual.clone(), post.clone(), comb.clone())
    routed._select_experts()
    out_h = fake_dev_comm.all_reduce(hidden.clone())
    return (out_h, residual.clone(), post.clone(), comb.clone())


layer._megakernel_original_forward = orig_with_moe_cursor
res_cursor = m.measure(
    layer,
    torch.tensor([1, 2]),
    caller_hidden,
    caller_res,
    caller_post,
    caller_comb,
    control_group=N(),
    control_device="cpu",
    consumer_ready=lambda mode, out: None,
    events_join_required_work=True,
    logical_step_agreed=True,
    expected_rows=2,
    warmup=1,
    samples=2,
)
assert res_cursor["status"] == "PAIRED_LIVE_LAYER_PASS"
assert observed_moe_layers == ["model.layers.4.mlp.experts"] * 4
assert cursor_ctx.moe_layer_index == 1

# Preflight must reject a misaligned cursor when cursor mode is active.
cursor_ctx.moe_layer_index = 2
try:
    m.measure(
        layer,
        torch.tensor([1, 2]),
        caller_hidden,
        caller_res,
        caller_post,
        caller_comb,
        control_group=N(),
        control_device="cpu",
        consumer_ready=lambda mode, out: None,
        events_join_required_work=True,
        logical_step_agreed=True,
        expected_rows=2,
        warmup=0,
        samples=1,
    )
except ValueError as exc:
    assert "moe_layer_index" in str(exc)
else:
    raise AssertionError("misaligned moe_layer_index was accepted")

# On torch >= 2.11 (_encode_layer_name returns LayerName != "from_forward_context"),
# an unused moe_layer_index=0 must not trigger a false preflight failure.
cursor_ctx.moe_layer_index = 0
layer.mlp.experts._encode_layer_name = lambda: N(value="model.layers.4.mlp.experts")
layer._megakernel_original_forward = orig_with_ar
res_non_cursor = m.measure(
    layer,
    torch.tensor([1, 2]),
    caller_hidden,
    caller_res,
    caller_post,
    caller_comb,
    control_group=N(),
    control_device="cpu",
    consumer_ready=lambda mode, out: None,
    events_join_required_work=True,
    logical_step_agreed=True,
    expected_rows=2,
    warmup=0,
    samples=1,
)
assert res_non_cursor["status"] == "PAIRED_LIVE_LAYER_PASS"
assert res_non_cursor["layer_kind"] == "kda"
assert cursor_ctx.moe_layer_index == 0
print("CPU FP32-ref all_reduce, route tie-order & moe_layer_index cursor smoke: passed")

# ---------------------------------------------------------------------------
# MLA single-layer paired replay (measure_mla):
# - Isolates and restores active slots/blocks of (kv_cache, idx_k_cache, non-contiguous
#   page-padded idx_tail_cache) in-place with zero pointer change and zero full-cache clone.
# - Verifies capture_routes toggle, FP32 ref TP all_reduce (world > 2), moe_layer_index
#   cursor preservation, cache divergence failure + restoration, and all-negative idx_slots.
# ---------------------------------------------------------------------------
mla_kv_cache = torch.zeros((4, 128, 8), dtype=torch.bfloat16)
mla_idx_k_cache = torch.zeros((4, 32, 4), dtype=torch.bfloat16)
# Real vLLM tail_cache has page-padded stride(0) = 128*8 > ring_cap*8!
mla_tail_storage = torch.zeros((4, 128, 8), dtype=torch.float32)
mla_tail_storage[:, 4:, :] = 7.25  # sentinel padding bytes that must remain untouched
mla_idx_tail_cache = mla_tail_storage[:, :4, :]
assert not mla_idx_tail_cache.is_contiguous()

mla_slot_mapping = torch.tensor([3, 130], dtype=torch.int64)  # (blk 0, off 3) & (blk 1, off 2)
mla_idx_slot_mapping = torch.tensor([5, 34], dtype=torch.int64)  # (blk 0, off 5) & (blk 1, off 2)
mla_tail_slot_mapping = torch.tensor([1, 6], dtype=torch.int64)  # blk 0 & blk 1 (ring_cap=4)
mla_tail_bt = torch.tensor([[0], [1]], dtype=torch.int32)
mla_meta = {
    "active_rows": 2,
    "kv_cache": mla_kv_cache,
    "idx_k_cache": mla_idx_k_cache,
    "idx_tail_cache": mla_idx_tail_cache,
    "slot_mapping": mla_slot_mapping,
    "idx_slot_mapping": mla_idx_slot_mapping,
    "idx_tail_slot_mapping": mla_tail_slot_mapping,
    "idx_tail_block_table": mla_tail_bt,
    "tail_ring_cap": 4,
}
kv_ptr_before = mla_kv_cache.data_ptr()
idx_ptr_before = mla_idx_k_cache.data_ptr()
tail_ptr_before = mla_idx_tail_cache.data_ptr()
mla_kv_before = mla_kv_cache.clone()
mla_idx_before = mla_idx_k_cache.clone()
mla_tail_storage_before = mla_tail_storage.clone()

mla_cursor_ctx = N(
    all_moe_layers=["model.layers.6.mlp.experts", "model.layers.7.mlp.experts", "model.layers.8.mlp.experts"],
    moe_layer_index=1,
)
context.get_forward_context = lambda: mla_cursor_ctx
m.get_forward_context = lambda: mla_cursor_ctx

mla_routed = Routed()
mla_layer = N(
    layer_idx=7,
    layer_kind="mla",
    mlp=N(
        experts=N(
            routed_experts=mla_routed,
            layer_name="model.layers.7.mlp.experts",
            _encode_layer_name=lambda: "from_forward_context",
        )
    ),
    _megakernel_stats={"hits": 0},
    _megakernel_session=N(last_route_weights=None, last_route_ids=None, capture_routes=False),
)
mla_capture_modes = []
mla_observed_moe = []
ar_dtypes.clear()


def mla_orig(positions, hidden, residual, post, comb):
    idx = mla_cursor_ctx.moe_layer_index
    mla_observed_moe.append(mla_cursor_ctx.all_moe_layers[idx])
    mla_cursor_ctx.moe_layer_index += 1
    mla_routed._select_experts()
    mla_kv_cache[0, 3] += 1.5
    mla_kv_cache[1, 2] += 2.5
    mla_idx_k_cache[0, 5] += 0.5
    mla_idx_k_cache[1, 2] += 0.75
    mla_idx_tail_cache[0, 1] += 3.0
    mla_idx_tail_cache[1, 2] += 4.0
    out_h = fake_dev_comm.all_reduce(hidden.clone())
    return (out_h, residual.clone(), post.clone(), comb.clone())


def mla_fused(positions, hidden, residual, post, comb):
    mla_capture_modes.append(mla_layer._megakernel_session.capture_routes)
    if mla_layer._megakernel_session.capture_routes:
        mla_layer._megakernel_session.last_route_weights = torch.full((2, 8), 0.125)
        mla_layer._megakernel_session.last_route_ids = torch.arange(8, dtype=torch.int32).repeat(2, 1)
    mla_kv_cache[0, 3] += 1.5
    mla_kv_cache[1, 2] += 2.5
    mla_idx_k_cache[0, 5] += 0.5
    mla_idx_k_cache[1, 2] += 0.75
    mla_idx_tail_cache[0, 1] += 3.0
    mla_idx_tail_cache[1, 2] += 4.0
    mla_layer._megakernel_stats["hits"] += 1
    return (hidden.clone(), residual.clone(), post.clone(), comb.clone())


mla_layer._megakernel_original_forward = mla_orig
mla_layer._megakernel_benchmark_forward = mla_fused

mla_res = m.measure_mla(
    mla_layer,
    torch.tensor([10, 20]),
    caller_hidden,
    caller_res,
    caller_post,
    caller_comb,
    control_group=N(),
    control_device="cpu",
    consumer_ready=lambda mode, out: None,
    events_join_required_work=True,
    logical_step_agreed=True,
    expected_rows=2,
    warmup=1,
    samples=2,
    mla_meta=mla_meta,
)
assert mla_res["status"] == "PAIRED_LIVE_LAYER_PASS"
assert mla_res["layer"] == 7
assert mla_res["layer_kind"] == "mla"
assert mla_res["fp32_reference_allreduce"] is True
assert mla_capture_modes == [True, False, False, False]
assert mla_layer._megakernel_session.capture_routes is False
assert ar_dtypes == [torch.float32, torch.bfloat16, torch.bfloat16, torch.bfloat16]
assert mla_observed_moe == ["model.layers.7.mlp.experts"] * 4
assert mla_cursor_ctx.moe_layer_index == 1
assert mla_layer._megakernel_stats["hits"] == 0
assert "_select_experts" not in mla_routed.__dict__
assert mla_kv_cache.data_ptr() == kv_ptr_before
assert mla_idx_k_cache.data_ptr() == idx_ptr_before
assert mla_idx_tail_cache.data_ptr() == tail_ptr_before
assert torch.equal(mla_kv_cache, mla_kv_before)
assert torch.equal(mla_idx_k_cache, mla_idx_before)
assert torch.equal(mla_tail_storage, mla_tail_storage_before)


# Failure path: kv_cache divergence must fail with AssertionError and restore live caches.
def mla_bad_kv(positions, hidden, residual, post, comb):
    out = mla_fused(positions, hidden, residual, post, comb)
    mla_kv_cache[0, 3] += 10.0
    return out


mla_layer._megakernel_benchmark_forward = mla_bad_kv
try:
    m.measure_mla(
        mla_layer,
        torch.tensor([10, 20]),
        caller_hidden,
        caller_res,
        caller_post,
        caller_comb,
        control_group=N(),
        control_device="cpu",
        consumer_ready=lambda mode, out: None,
        events_join_required_work=True,
        logical_step_agreed=True,
        expected_rows=2,
        warmup=0,
        samples=1,
        mla_meta=mla_meta,
    )
except AssertionError as exc:
    assert "kv_cache" in str(exc)
else:
    raise AssertionError("bad MLA kv_cache was accepted")
assert torch.equal(mla_kv_cache, mla_kv_before)
assert torch.equal(mla_idx_k_cache, mla_idx_before)
assert torch.equal(mla_tail_storage, mla_tail_storage_before)
assert mla_layer._megakernel_stats["hits"] == 0
assert mla_cursor_ctx.moe_layer_index == 1
assert mla_layer._megakernel_session.capture_routes is False


# Failure path: idx_tail_cache divergence must fail and restore live caches.
def mla_bad_tail(positions, hidden, residual, post, comb):
    out = mla_fused(positions, hidden, residual, post, comb)
    mla_idx_tail_cache[1, 2] += 9.0
    return out


mla_layer._megakernel_benchmark_forward = mla_bad_tail
try:
    m.measure_mla(
        mla_layer,
        torch.tensor([10, 20]),
        caller_hidden,
        caller_res,
        caller_post,
        caller_comb,
        control_group=N(),
        control_device="cpu",
        consumer_ready=lambda mode, out: None,
        events_join_required_work=True,
        logical_step_agreed=True,
        expected_rows=2,
        warmup=0,
        samples=1,
        mla_meta=mla_meta,
    )
except AssertionError as exc:
    assert "idx_tail_cache" in str(exc)
else:
    raise AssertionError("bad MLA idx_tail_cache was accepted")
assert torch.equal(mla_tail_storage, mla_tail_storage_before)

# Edge case: idx_slot_mapping all -1 (no request completes a KPool-4 window on this step).
mla_layer._megakernel_benchmark_forward = mla_fused
mla_meta_no_idx = dict(mla_meta, idx_slot_mapping=torch.tensor([-1, -1], dtype=torch.int64))
mla_res_no_idx = m.measure_mla(
    mla_layer,
    torch.tensor([10, 20]),
    caller_hidden,
    caller_res,
    caller_post,
    caller_comb,
    control_group=N(),
    control_device="cpu",
    consumer_ready=lambda mode, out: None,
    events_join_required_work=True,
    logical_step_agreed=True,
    expected_rows=2,
    warmup=0,
    samples=1,
    mla_meta=mla_meta_no_idx,
)
assert mla_res_no_idx["status"] == "PAIRED_LIVE_LAYER_PASS"
assert torch.equal(mla_kv_cache, mla_kv_before)
assert torch.equal(mla_tail_storage, mla_tail_storage_before)

# Edge case: MTP spec=3 layout where tail_ring_cap=7 > compress_ratio=4, and idx_tail_slot_mapping uses stride 4
# while idx_tail_block_table col 0 holds the exact physical block IDs (blocks 2 and 3).
mtp_tail_storage = torch.randn((5, 16, 256), dtype=torch.float32)
mtp_tail_view = mtp_tail_storage[:, :7, :]
mtp_tail_before = mtp_tail_storage.clone()
mtp_meta = dict(
    mla_meta,
    idx_tail_cache=mtp_tail_view,
    idx_tail_block_table=torch.tensor([[2], [3]], dtype=torch.int32),
    idx_tail_slot_mapping=torch.tensor([2 * 4 + 1, 3 * 4 + 2], dtype=torch.int64),
    tail_ring_cap=7,
)
snap = m._MlaCacheSnapshot(mtp_meta, expected_rows=2)
assert snap.tail_blocks is not None and snap.tail_blocks.tolist() == [2, 3]
mtp_tail_view[2, 5] += 42.0
mtp_tail_view[3, 6] -= 17.0
snap.restore()
assert torch.equal(mtp_tail_storage, mtp_tail_before)
print("CPU MLA single-layer paired replay smoke: passed")
