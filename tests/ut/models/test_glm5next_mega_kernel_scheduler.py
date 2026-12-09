# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import importlib.util
import sys
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np

path = Path(__file__).resolve().parents[3] / "vllm_ascend/models/glm5next/mega_kernel_scheduler.py"
spec = importlib.util.spec_from_file_location("mega_kernel_scheduler_cpu_test", path)
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)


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


if __name__ == "__main__":
    unittest.main()
