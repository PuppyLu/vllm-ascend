# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import sys
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np

if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
from _glm5next_mega_kernel_helpers import load_megakernel_modules  # noqa: E402

module = load_megakernel_modules(("mega_kernel_scheduler",))["mega_kernel_scheduler"]


class SchedulerTests(unittest.TestCase):
    def setUp(self):
        self.ids = ["request-a", "request-b"]
        self.req = NS(
            req_ids=self.ids,
            num_scheduled_tokens=np.array([1, 1]),
            is_prefilling_np=np.zeros(2, dtype=bool),
            prefill_runs_as_decode_np=None,
            prefill_len_np=np.array([5, 7]),
            num_computed_prefill_tokens_np=np.array([5, 7]),
        )
        self.batch = NS(
            req_ids=self.ids,
            is_dummy=False,
            num_reqs=2,
            num_tokens=2,
            num_tokens_after_padding=2,
            num_draft_tokens=0,
            num_computed_tokens_np=np.array([9, 12]),
        )
        self.desc = NS(cg_mode=NS(name="NONE"))
        self.sched = NS(num_scheduled_tokens=dict.fromkeys(self.ids, 1), scheduled_spec_decode_tokens={})
        self.runner = NS(
            pcp_manager=None,
            vllm_config=NS(model_config=NS(enforce_eager=True), compilation_config=NS(cudagraph_mode=NS(name="NONE"))),
        )

    def classify(self):
        return module._classify(self.runner, self.sched, self.req, self.desc, self.batch)

    def test_one_token_decode_and_stable_step_identity(self):
        first = self.classify()
        self.assertEqual(first, self.classify())
        self.batch.num_computed_tokens_np[0] += 1
        self.assertNotEqual(first, self.classify())

    def test_prompt_tail_mixed_and_graph_rejected(self):
        self.req.num_computed_prefill_tokens_np[0] = 4
        with self.assertRaises(module.EvidenceUnavailable):
            self.classify()
        self.req.num_computed_prefill_tokens_np[0] = 5
        self.req.prefill_runs_as_decode_np = np.array([True, False])
        with self.assertRaises(module.EvidenceUnavailable):
            self.classify()
        self.req.prefill_runs_as_decode_np = None
        self.desc.cg_mode.name = "FULL"
        with self.assertRaises(module.EvidenceUnavailable):
            self.classify()

    def test_concurrent_model_execution_fails_fast(self):
        started, release = threading.Event(), threading.Event()

        class Runner:
            def prepare_inputs(self, scheduler_output, batch_req_state, batch_desc, num_active_loras):
                return None

            def execute_model(self, scheduler_output, dummy_run=False, is_profile=False):
                started.set()
                if not release.wait(2):
                    raise RuntimeError("test timed out")

        gate = module.V2SchedulerEvidence(Runner, capture_guard=lambda: True)
        gate.install()
        runner = Runner()
        thread = threading.Thread(target=runner.execute_model, args=(self.sched,))
        thread.start()
        try:
            self.assertTrue(started.wait(2))
            with self.assertRaisesRegex(RuntimeError, "concurrent or nested"):
                runner.execute_model(self.sched)
        finally:
            release.set()
            thread.join(2)
            gate.uninstall()
        self.assertFalse(thread.is_alive())

    def test_every_real_step_agrees_once_and_profile_does_not_vote(self):
        case = self

        class Runner:
            pcp_manager = None
            vllm_config = case.runner.vllm_config

            def prepare_inputs(self, scheduler_output, batch_req_state, batch_desc, num_active_loras):
                return case.batch

            def execute_model(self, scheduler_output, dummy_run=False, is_profile=False):
                self.prepare_inputs(scheduler_output, case.req, case.desc, 0)
                return gate.is_pure_decode()

        gate = module.V2SchedulerEvidence(Runner, capture_guard=lambda: True)
        votes = []
        gate.set_step_agreement(lambda accepted, digest, error: votes.append(accepted) or accepted)
        gate.install()
        try:
            runner = Runner()
            self.assertTrue(runner.execute_model(self.sched))
            self.assertFalse(gate.is_pure_decode())
            self.assertFalse(runner.execute_model(self.sched, is_profile=True))
            self.req.is_prefilling_np[0] = True
            self.assertFalse(runner.execute_model(self.sched))
            self.assertEqual(votes, [True, False])
        finally:
            gate.uninstall()

    def test_three_arg_agreement_and_step_scoped_cache_preflight_cleanup(self):
        case = self
        events = []

        class Runner:
            pcp_manager = None
            vllm_config = case.runner.vllm_config

            def prepare_inputs(self, scheduler_output, batch_req_state, batch_desc, num_active_loras):
                return case.batch

            def execute_model(self, scheduler_output, dummy_run=False, is_profile=False):
                self.prepare_inputs(scheduler_output, case.req, case.desc, 0)
                cache = gate.current_step_cache()
                cache["k"] = "v"
                gate.set_step_preflight("accepted")
                gate.register_step_cleanup(lambda failed: events.append(("cleanup", failed)))
                if getattr(scheduler_output, "fail", False):
                    raise RuntimeError("boom")
                return (
                    gate.current_step_rows(),
                    gate.get_step_preflight(),
                    dict(gate.current_step_cache()),
                )

        gate = module.V2SchedulerEvidence(Runner, capture_guard=lambda: True)
        seen = []
        gate.set_step_agreement(lambda accepted, digest, rows: seen.append((accepted, rows)) or accepted)
        gate.install()
        try:
            runner = Runner()
            rows, verdict, snapshot = runner.execute_model(self.sched)
            self.assertEqual((rows, verdict, snapshot), (2, "accepted", {"k": "v"}))
            self.assertIsNone(gate.current_step_cache())
            self.assertIsNone(gate.get_step_preflight())
            with self.assertRaisesRegex(RuntimeError, "boom"):
                runner.execute_model(
                    NS(
                        num_scheduled_tokens=self.sched.num_scheduled_tokens,
                        scheduled_spec_decode_tokens=self.sched.scheduled_spec_decode_tokens,
                        fail=True,
                    )
                )
            self.assertEqual(seen, [(True, 2), (True, 2)])
            self.assertEqual(events, [("cleanup", False), ("cleanup", True)])
            self.assertIsNone(gate.current_step_cache())
        finally:
            gate.uninstall()

    def test_prepare_error_and_zero_token_step_reset_cleanly(self):
        case = self

        class Runner:
            pcp_manager = None
            vllm_config = case.runner.vllm_config
            fail_prepare = False
            zero_tokens = False

            def prepare_inputs(self, scheduler_output, batch_req_state, batch_desc, num_active_loras):
                if self.fail_prepare:
                    raise RuntimeError("prepare blew up")
                return case.batch

            def execute_model(self, scheduler_output, dummy_run=False, is_profile=False):
                if self.zero_tokens:
                    return "no_forward"
                self.prepare_inputs(scheduler_output, case.req, case.desc, 0)
                gate.set_step_preflight("accepted")
                return gate.is_pure_decode()

        gate = module.V2SchedulerEvidence(Runner, capture_guard=lambda: True)
        recorded = []
        gate.set_step_agreement(
            lambda accepted, digest, rows, local_error=None: recorded.append((accepted, rows, local_error))
            or (local_error is None and accepted)
        )
        gate.install()
        runner = Runner()
        try:
            self.assertTrue(runner.execute_model(self.sched))
            runner.zero_tokens = True
            self.assertEqual(runner.execute_model(self.sched), "no_forward")
            self.assertIsNone(gate.get_step_preflight())
            runner.zero_tokens = False
            runner.fail_prepare = True
            with self.assertRaisesRegex(RuntimeError, "prepare blew up"):
                runner.execute_model(self.sched)
            self.assertEqual(recorded[0], (True, 2, None))
            self.assertEqual(recorded[1][:2], (False, 0))
            self.assertIsInstance(recorded[1][2], RuntimeError)
            runner.fail_prepare = False
            self.assertTrue(runner.execute_model(self.sched))
        finally:
            gate.uninstall()

    def test_graph_modes_padding_and_piecewise_slicing(self):
        self.runner.vllm_config = NS(
            model_config=NS(enforce_eager=False, speculative_config=None),
            compilation_config=NS(cudagraph_mode=NS(name="FULL_AND_PIECEWISE")),
            speculative_config=None,
            cache_config=NS(use_replayssm=False),
        )
        # FULL mode with padded batch (2 active -> 4 physical rows)
        self.desc = NS(cg_mode=NS(name="FULL"), num_reqs=4, uniform_token_count=1, num_ubatches=1, num_active_loras=0)
        self.batch.num_tokens_after_padding = 4
        self.batch.num_reqs_after_padding = 4
        full_info = module._classify_step(self.runner, self.sched, self.req, self.desc, self.batch)
        self.assertEqual(full_info.execution_mode, "full_graph")
        self.assertEqual(full_info.actual_rows, 2)
        self.assertEqual(full_info.physical_rows, 4)
        self.assertEqual(full_info.tokens_per_req, 1)

        # PIECEWISE multiple within max_rows_per_source keeps physical_rows=4
        self.desc = NS(cg_mode=NS(name="PIECEWISE"), num_ubatches=1, num_active_loras=0)
        pw_pad = module._classify_step(self.runner, self.sched, self.req, self.desc, self.batch, max_rows_per_source=8)
        self.assertEqual(pw_pad.execution_mode, "piecewise_graph")
        self.assertEqual(pw_pad.physical_rows, 4)
        self.assertNotEqual(pw_pad.logical_step_id, full_info.logical_step_id)

        # PIECEWISE exceeding max_rows_per_source slices back to actual_rows=2
        pw_sliced = module._classify_step(
            self.runner, self.sched, self.req, self.desc, self.batch, max_rows_per_source=3
        )
        self.assertEqual(pw_sliced.physical_rows, 2)

        # PIECEWISE non-multiple padded_tokens with tokens_per_req=1 is divisible (5 % 1 == 0)
        self.batch.num_tokens_after_padding = 5
        pw_pad5 = module._classify_step(self.runner, self.sched, self.req, self.desc, self.batch, max_rows_per_source=8)
        self.assertEqual(pw_pad5.physical_rows, 5)

        # PIECEWISE uniform MTP with non-multiple padded_tokens (5 % 3 != 0) slices back to actual_rows=1
        mtp_ids = ["r0"]
        mtp_req = NS(
            req_ids=mtp_ids,
            num_scheduled_tokens=np.array([3]),
            is_prefilling_np=np.zeros(1, dtype=bool),
            prefill_runs_as_decode_np=None,
            prefill_len_np=np.array([5]),
            num_computed_prefill_tokens_np=np.array([5]),
        )
        mtp_batch = NS(
            req_ids=mtp_ids,
            is_dummy=False,
            num_reqs=1,
            num_tokens=3,
            num_tokens_after_padding=5,
            num_draft_tokens=2,
            num_computed_tokens_np=np.array([9]),
        )
        mtp_sched = NS(
            num_scheduled_tokens={"r0": 3},
            scheduled_spec_decode_tokens={"r0": [11, 12]},
        )
        mtp_runner = NS(
            pcp_manager=None,
            vllm_config=NS(
                model_config=NS(enforce_eager=False),
                compilation_config=NS(cudagraph_mode=NS(name="FULL_AND_PIECEWISE")),
                speculative_config=NS(num_speculative_tokens=3, enable_adaptive_verification=False),
                cache_config=NS(use_replayssm=False),
            ),
        )
        pw_non_mult = module._classify_step(mtp_runner, mtp_sched, mtp_req, self.desc, mtp_batch, max_rows_per_source=8)
        self.assertEqual(pw_non_mult.execution_mode, "piecewise_graph")
        self.assertEqual(pw_non_mult.physical_rows, 1)
        self.assertEqual(pw_non_mult.tokens_per_req, 3)

        # FULL rejects prefill_runs_as_decode
        self.desc = NS(cg_mode=NS(name="FULL"), num_reqs=4, uniform_token_count=1)
        self.batch.num_tokens_after_padding = 4
        self.req.prefill_runs_as_decode_np = np.array([False, True])
        with self.assertRaises(module.EvidenceUnavailable):
            self.classify()

    def test_uniform_mtp_verify_and_invalid_spec_rejections(self):
        self.runner.vllm_config = NS(
            model_config=NS(enforce_eager=False),
            compilation_config=NS(cudagraph_mode=NS(name="FULL_DECODE_ONLY")),
            speculative_config=NS(num_speculative_tokens=3, enable_adaptive_verification=False),
            cache_config=NS(use_replayssm=False),
        )
        # 2 reqs x (1 + 2 draft = 3 tokens) = 6 actual tokens, FULL padded to 4 reqs x 3 = 12 tokens
        self.req.num_scheduled_tokens = np.array([3, 3])
        self.sched.num_scheduled_tokens = dict.fromkeys(self.ids, 3)
        self.sched.scheduled_spec_decode_tokens = {"request-a": [11, 12], "request-b": [21, 22]}
        self.batch.num_tokens = 6
        self.batch.num_tokens_after_padding = 12
        self.batch.num_reqs_after_padding = 4
        self.batch.num_draft_tokens = 4
        self.desc = NS(cg_mode=NS(name="FULL"), num_reqs=4, uniform_token_count=3)

        info = module._classify_step(self.runner, self.sched, self.req, self.desc, self.batch)
        self.assertEqual(info.execution_mode, "full_graph")
        self.assertEqual(info.actual_rows, 2)
        self.assertEqual(info.physical_rows, 4)
        self.assertEqual(info.tokens_per_req, 3)

        # Non-uniform drafts rejected
        self.sched.scheduled_spec_decode_tokens["request-b"] = [21]
        self.batch.num_draft_tokens = 3
        with self.assertRaises(module.EvidenceUnavailable):
            self.classify()

        # Adaptive verification rejected
        self.sched.scheduled_spec_decode_tokens["request-b"] = [21, 22]
        self.batch.num_draft_tokens = 4
        self.runner.vllm_config.speculative_config.enable_adaptive_verification = True
        with self.assertRaises(module.EvidenceUnavailable):
            self.classify()

        # RecoverSSM rejected on MTP verify
        self.runner.vllm_config.speculative_config.enable_adaptive_verification = False
        self.runner.vllm_config.cache_config.use_replayssm = True
        with self.assertRaises(module.EvidenceUnavailable):
            self.classify()

    def test_skip_non_decode_predicate_preserves_eager_decode_and_local_error(self):
        case = self

        class Runner:
            pcp_manager = None
            vllm_config = case.runner.vllm_config

            def prepare_inputs(self, scheduler_output, batch_req_state, batch_desc, num_active_loras):
                if getattr(scheduler_output, "fail_prepare", False):
                    raise RuntimeError("prepare boom")
                return case.batch

            def execute_model(self, scheduler_output, dummy_run=False, is_profile=False):
                self.prepare_inputs(scheduler_output, case.req, case.desc, 0)
                return gate.is_pure_decode()

        gate = module.V2SchedulerEvidence(Runner, capture_guard=lambda: True)
        with self.assertRaises(TypeError):
            gate.set_skip_non_decode_predicate("not-callable")  # type: ignore[arg-type]
        votes = []
        gate.set_step_agreement(lambda accepted, digest, rows, err: votes.append(accepted) or accepted)
        gate.set_skip_non_decode_predicate(lambda desc: getattr(getattr(desc, "cg_mode", None), "name", None) != "FULL")
        gate.install()
        try:
            runner = Runner()
            # Prefill step (cg_mode=NONE, is_prefilling=True): skips Gloo agreement and stays non-decode.
            self.req.is_prefilling_np[0] = True
            self.assertFalse(runner.execute_model(self.sched))
            self.assertEqual(votes, [])

            # Eager pure-decode step (cg_mode=NONE, pure=True): MUST still run Gloo agreement.
            self.req.is_prefilling_np[0] = False
            self.assertTrue(runner.execute_model(self.sched))
            self.assertEqual(votes, [True])

            # Local prepare error fails fast without entering Gloo agreement.
            bad_sched = NS(
                num_scheduled_tokens=dict.fromkeys(self.ids, 1),
                scheduled_spec_decode_tokens={},
                fail_prepare=True,
            )
            with self.assertRaisesRegex(RuntimeError, "prepare boom"):
                runner.execute_model(bad_sched)
            self.assertEqual(votes, [True])
        finally:
            gate.uninstall()


# ---------------------------------------------------------------------------
# Step event tracing tests (merged from test_glm5next_mega_kernel_step_events.py)
# ---------------------------------------------------------------------------

import tempfile  # noqa: E402

_STEP_EVENTS_MOD = _MODS_SE = __import__(
    "_glm5next_mega_kernel_helpers", fromlist=["load_megakernel_modules"]
).load_megakernel_modules(("mega_kernel_step_events",))["mega_kernel_step_events"]


class _EventStream:
    def __init__(self):
        self.time = 0.0
        self.ready = False


class _FakeEvent:
    def record(self, stream):
        self.stream = stream
        self.time = stream.time

    def query(self):
        return self.stream.ready

    def elapsed_time(self, end):
        return end.time - self.time


class _EventRunner:
    def __init__(self):
        self.stream = _EventStream()
        self.batch = NS(num_reqs=64, is_prefilling_np=np.zeros(64, dtype=bool), prefill_runs_as_decode_np=None)
        self.state = None
        self.desc = None
        self.execute_model_state = None
        self.raise_after_prepare = False
        self.match_output = True
        self.duplicate_prepare = False

    def prepare_inputs(self, scheduler_output, batch_req_state, batch_desc, num_active_loras=0):
        self.stream.time += 7
        return self.batch

    def execute_model(self, scheduler_output, dummy_run=False, is_profile=False):
        batch = self.prepare_inputs(scheduler_output, self.state, self.desc)
        if self.duplicate_prepare:
            self.prepare_inputs(scheduler_output, self.state, self.desc)
        if self.raise_after_prepare:
            raise ValueError("model failed")
        self.stream.time += 3
        self.execute_model_state = NS(input_batch=batch if self.match_output else object(), hidden_states=object())
        return "result"


class TraceTests(unittest.TestCase):
    def setUp(self):
        self.r = _EventRunner()
        self.h = _STEP_EVENTS_MOD.V2DecodeStepHook(
            _EventRunner,
            event_factory=lambda r: _FakeEvent(),
            stream_provider=lambda r: r.stream,
            rank_provider=lambda r: 0,
            step_id_provider=lambda r, s, b: s.key,
            output_dependencies_joined_by_execute_return=True,
            sample_gate=lambda r: True,
            target_requests=64,
        )
        self.h.install()

    def tearDown(self):
        self.h.uninstall()

    def test_deferred_event_boundary_and_schema(self):
        self.assertEqual(self.r.execute_model(NS(key="step")), "result")
        self.assertEqual(self.h.snapshot(self.r)["pending_events"], 1)
        self.r.stream.ready = True
        out = self.h.snapshot(self.r)
        self.assertEqual(out["pending_events"], 0)
        self.assertEqual(out["samples"][0]["elapsed_ms"], 3)
        self.assertEqual(out["samples"][0]["graph_mode"], "eager")
        self.assertEqual(out["samples"][0]["boundary"], _STEP_EVENTS_MOD.BOUNDARY)
        self.assertFalse(out["includes_logits"])
        self.assertFalse(out["global_makespan"])

    def test_graph_mode_provider_records_non_eager_mode(self):
        self.h.uninstall()
        mode = ["full_graph"]
        self.h = _STEP_EVENTS_MOD.V2DecodeStepHook(
            _EventRunner,
            event_factory=lambda r: _FakeEvent(),
            stream_provider=lambda r: r.stream,
            rank_provider=lambda r: 0,
            step_id_provider=lambda r, s, b: s.key,
            output_dependencies_joined_by_execute_return=True,
            sample_gate=lambda r: True,
            target_requests=64,
            graph_mode_provider=lambda r: mode[0],
        )
        self.h.install()
        self.assertEqual(self.r.execute_model(NS(key="step-fg")), "result")
        mode[0] = "piecewise_graph"
        self.assertEqual(self.r.execute_model(NS(key="step-pw")), "result")
        self.r.stream.ready = True
        samples = self.h.snapshot(self.r)["samples"]
        self.assertEqual([s["graph_mode"] for s in samples], ["full_graph", "piecewise_graph"])

    def test_rejected_and_mixed_are_not_timed(self):
        self.h.gate = lambda _: False
        self.h.step = lambda *_: self.fail("must not access a rejected step")
        self.r.execute_model(NS())
        self.assertEqual(self.h.snapshot(self.r)["skipped"]["group_step_rejected"], 1)
        self.h.gate = lambda _: True
        self.r.batch.prefill_runs_as_decode_np = np.ones(64, dtype=bool)
        self.r.execute_model(NS())
        self.assertEqual(self.h.snapshot(self.r)["skipped"]["prefill_or_mixed"], 1)
        self.assertEqual(self.h.snapshot(self.r)["pending_events"], 0)

    def test_failure_and_unverified_return_drop_ticket(self):
        self.r.raise_after_prepare = True
        with self.assertRaisesRegex(ValueError, "model failed"):
            self.r.execute_model(NS(key="x"))
        self.assertEqual(self.h.snapshot(self.r)["pending_events"], 0)
        self.r.raise_after_prepare = False
        self.r.match_output = False
        self.r.execute_model(NS(key="y"))
        snapshot = self.h.snapshot(self.r)
        self.assertEqual(snapshot["skipped"]["unverified_forward_output"], 1)
        self.assertEqual(snapshot["skipped"]["model_error"], 2)

    def test_dummy_and_profile_not_sampled(self):
        self.r.execute_model(NS(), dummy_run=True)
        self.r.execute_model(NS(), is_profile=True)
        self.assertEqual(self.h.snapshot(self.r)["skipped"]["dummy_or_profile"], 2)

    def test_repeated_prepare_fails_closed(self):
        self.r.duplicate_prepare = True
        with self.assertRaises(_STEP_EVENTS_MOD.DecodeTraceError):
            self.r.execute_model(NS(key="a"))
        self.assertEqual(self.h.snapshot(self.r)["pending_events"], 0)

    def test_target_capacity_and_dump_does_not_overwrite(self):
        self.h.sample_limit = 1
        self.r.execute_model(NS(key="a"))
        self.r.execute_model(NS(key="b"))
        self.assertEqual(self.h.snapshot(self.r)["skipped"]["event_capacity"], 1)
        with tempfile.TemporaryDirectory() as d:
            self.h.path = Path(d)
            self.h.label = "x"
            path = self.h.dump(self.r)
            self.assertTrue(path.exists())
            with self.assertRaises(_STEP_EVENTS_MOD.DecodeTraceError):
                self.h.dump(self.r)

    def test_join_attestation_required(self):
        with self.assertRaises(_STEP_EVENTS_MOD.DecodeTraceError):
            _STEP_EVENTS_MOD.V2DecodeStepHook(
                _EventRunner,
                event_factory=_FakeEvent,
                stream_provider=lambda r: r.stream,
                rank_provider=lambda r: 0,
                step_id_provider=lambda *_: "x",
                sample_gate=lambda _: True,
                output_dependencies_joined_by_execute_return=False,
            )

    def test_cannot_uninstall_during_model_step(self):
        self.assertTrue(self.h._lock.acquire(blocking=False))
        try:
            with self.assertRaisesRegex(_STEP_EVENTS_MOD.DecodeTraceError, "during a model step"):
                self.h.uninstall()
        finally:
            self.h._lock.release()


class SchedulerHookIntegrationTests(unittest.TestCase):
    def test_gate_and_trace_wrapper_order(self):
        runner = _EventRunner()
        n = 64
        ids = [str(i) for i in range(n)]
        ones = np.ones(n, dtype=np.int64)
        runner.vllm_config = NS(
            model_config=NS(enforce_eager=True), compilation_config=NS(cudagraph_mode=NS(name="NONE"))
        )
        runner.pcp_manager = None
        runner.state = NS(
            req_ids=ids,
            num_scheduled_tokens=ones,
            is_prefilling_np=np.zeros(n, dtype=bool),
            prefill_runs_as_decode_np=None,
            prefill_len_np=ones,
            num_computed_prefill_tokens_np=ones,
        )
        runner.batch = NS(
            req_ids=ids,
            num_reqs=n,
            num_tokens=n,
            num_tokens_after_padding=n,
            num_draft_tokens=0,
            is_dummy=False,
            is_prefilling_np=np.zeros(n, dtype=bool),
            prefill_runs_as_decode_np=None,
            num_computed_tokens_np=ones,
        )
        runner.desc = NS(cg_mode=NS(name="NONE"))
        gate = module.V2SchedulerEvidence(_EventRunner, capture_guard=lambda: True)
        gate.set_step_agreement(lambda accepted, digest, error: accepted and isinstance(digest, str))
        gate.install()
        hook = _STEP_EVENTS_MOD.V2DecodeStepHook(
            _EventRunner,
            event_factory=lambda r: _FakeEvent(),
            stream_provider=lambda r: r.stream,
            rank_provider=lambda r: 0,
            step_id_provider=gate.step_id,
            sample_gate=lambda r: gate.is_pure_decode(),
            output_dependencies_joined_by_execute_return=True,
            target_requests=n,
        )
        try:
            hook.install()
            runner.execute_model(NS(num_scheduled_tokens={i: 1 for i in ids}, scheduled_spec_decode_tokens={}))
            runner.stream.ready = True
            self.assertEqual(len(hook.snapshot(runner)["samples"]), 1)
            self.assertEqual(hook.snapshot(runner)["samples"][0]["elapsed_ms"], 3)
        finally:
            hook.uninstall()
            gate.uninstall()


if __name__ == "__main__":
    unittest.main()
