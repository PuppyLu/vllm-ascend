# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""CPU tests for Torch operator argument order and bound-buffer lifecycle."""

import importlib.util
import sys
import unittest
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
from _glm5next_mega_kernel_helpers import load_megakernel_modules  # noqa: E402


def _load_module():
    return load_megakernel_modules(
        ("mega_kernel_abi", "mega_kernel_collectives", "mega_kernel_weights", "mega_kernel_torch_session"),
        reuse_cached=False,
    )["mega_kernel_torch_session"]


class BoundBuffersTests(unittest.TestCase):
    def setUp(self):
        self.module = _load_module()
        self.inputs = {name: torch.tensor([i]) for i, name in enumerate(self.module.MC2_INPUT_NAMES)}
        self.outputs = [torch.zeros(1) for _ in range(50)]
        self.attrs = {
            name: i if name in self.module._INT_ATTRIBUTES else i + 0.25
            for i, name in enumerate(self.module.ATTR_NAMES)
        }
        self.groups = ("tp", "ep", "tp_algo", "ep_algo", 1, 3)
        self.sync_count = 0
        self.calls = []
        self.stream = SimpleNamespace(npu_stream=42, synchronize=self.sync)
        self.npu = SimpleNamespace(current_stream=lambda device: self.stream)

    def sync(self):
        self.sync_count += 1

    def op(self, *args):
        self.calls.append(args)
        return args[1]

    def test_operator_arguments_and_buffer_reuse(self):
        bound = self.module._TorchBoundBuffers(self.inputs, self.outputs, self.attrs, self.groups, self.stream, self.op)
        with patch.object(torch, "npu", self.npu, create=True):
            result = bound.run()
            bound.run()
        self.assertEqual(self.sync_count, 2)
        self.assertIs(result[0], self.outputs[0])
        self.assertEqual(self.calls[0][0], list(self.inputs.values()))
        self.assertEqual(self.calls[0][2], [int(self.attrs[n]) for n in self.module._INT_ATTRIBUTES])
        self.assertEqual(self.calls[0][3], [float(self.attrs[n]) for n in self.module._FLOAT_ATTRIBUTES])
        self.assertEqual(self.calls[0][4:], self.groups)

    def test_replaced_input_is_rejected_before_launch(self):
        bound = self.module._TorchBoundBuffers(self.inputs, self.outputs, self.attrs, self.groups, self.stream, self.op)
        self.inputs["x"] = self.inputs["x"].clone()
        with patch.object(torch, "npu", self.npu, create=True), self.assertRaisesRegex(RuntimeError, "changed"):
            bound.run()
        self.assertFalse(self.calls)

    def test_invalid_attributes_fail_before_launch(self):
        self.attrs["hc_mult"] = 2**63
        with self.assertRaisesRegex(ValueError, "int64"):
            self.module._TorchBoundBuffers(self.inputs, self.outputs, self.attrs, self.groups, self.stream, self.op)
        self.assertFalse(self.calls)

    def test_integer_attributes_reject_float_and_boolean_before_launch(self):
        for value in (1.2, 1.0, True, np.bool_(True), torch.tensor(True)):
            with self.subTest(value=value):
                self.attrs["hc_mult"] = value
                with self.assertRaisesRegex(TypeError, "integer attribute hc_mult"):
                    self.module._TorchBoundBuffers(
                        self.inputs, self.outputs, self.attrs, self.groups, self.stream, self.op
                    )
        self.assertFalse(self.calls)

    def test_integer_attributes_accept_index_protocol_and_int64_bounds(self):
        class IntLike:
            def __index__(self):
                return 7

        for value, expected in ((IntLike(), 7), (np.int64(9), 9), (-(2**63), -(2**63)), (2**63 - 1, 2**63 - 1)):
            with self.subTest(value=value):
                self.attrs["hc_mult"] = value
                bound = self.module._TorchBoundBuffers(
                    self.inputs, self.outputs, self.attrs, self.groups, self.stream, self.op
                )
                self.assertEqual(bound.int_attrs[0], expected)
        self.assertFalse(self.calls)

    def test_failure_disables_reuse_and_keeps_resources(self):
        def failed(*args):
            raise RuntimeError("launch failed")

        bound = self.module._TorchBoundBuffers(self.inputs, self.outputs, self.attrs, self.groups, self.stream, failed)
        with patch.object(torch, "npu", self.npu, create=True), self.assertRaisesRegex(RuntimeError, "launch failed"):
            bound.run()
        bound.close()
        self.assertIs(self.module._FAILED_LAUNCHES[-1], bound)
        with self.assertRaisesRegex(RuntimeError, "closed"):
            bound.validate_bindings()


class _FakePreparedHandle:
    def __init__(self, inputs, outputs, workspace_obj, run_cb):
        self.inputs = inputs
        self.outputs = outputs
        self._workspace = workspace_obj
        self._run_cb = run_cb
        self.closed = False
        self.failed = False
        self.run_calls = 0
        self.close_calls = 0

    def validate_bindings(self):
        if self.closed or self.failed:
            raise RuntimeError("closed or failed")

    def run(self):
        self.run_calls += 1
        self._run_cb(self.inputs, self.outputs)
        return self.outputs

    def close(self):
        self.closed = True
        self.close_calls += 1

    def workspace(self):
        return self._workspace

    def workspace_size(self):
        return 0 if self._workspace is None else int(self._workspace.numel())


class SessionAndPoolTests(unittest.TestCase):
    def setUp(self):
        self.module = _load_module()
        self.header_sha = "a" * 64
        self.model_digest = "b" * 64
        self.abi = self.module.ReviewedAbi(
            self.header_sha,
            self.module.NATIVE_SHARED_PROTOCOL,
            max_rows_per_source=64,
            max_total_rows=512,
            variable_rows=True,
            zero_rows=True,
            output_count=50,
        )
        self.attrs = {
            name: (28 if name == "stage_limit" else i) if name in self.module._INT_ATTRIBUTES else i + 0.5
            for i, name in enumerate(self.module.ATTR_NAMES)
        }
        self.static_weights = {
            name: torch.zeros(1)
            for name in self.module.MC2_INPUT_NAMES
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

    def _make_config(self, **overrides):
        kwargs = dict(
            opapi_path="/abs/opapi.so",
            generated_header_path="/abs/header.h",
            reviewed_abi=self.abi,
            heads_per_shard=1,
            model_num_heads=1,
            local_head_range=(0, 1),
            control_group=SimpleNamespace(),
            tp_group=SimpleNamespace(),
            ep_group=SimpleNamespace(),
            control_device=torch.device("cpu"),
            tp_algorithm="ring",
            ep_algorithm="alltoall",
            expert_shard_digests=("c" * 64,),
            generated_header_sha256=self.header_sha,
            tp_group_name="tp_comm",
            ep_group_name="ep_comm",
            ep_rank=0,
            propagation_rounds=1,
        )
        kwargs.update(overrides)
        return self.module.Mc2SessionConfig(**kwargs)

    def _make_session(self, pool, layer_idx, ordinal, prepare_fn, *, config=None, op=None):
        cfg = config or self._make_config()
        return self.module.MegaKernelTorchSession(
            cfg,
            lambda layer_idx=layer_idx: f"{self.model_digest}:{layer_idx}",
            op=op or (lambda *a: a[1]),
            prepare_fn=prepare_fn,
            layer_idx=layer_idx,
            layer_ordinal=ordinal,
            static_weights=self.static_weights,
            attrs=self.attrs,
            buffer_pool=pool,
        )

    def test_stream_bank_reuse_preserves_pinned_addresses_and_private_status(self):
        pool = self.module.SharedStepBufferPool("cpu", reuse_output_banks_across_buckets=True)
        first = pool.get_or_create_bucket(1, 10)
        pinned = first.get_bank(1, 0).non_status[42].data_ptr()
        pool.pin_geometry((1, 10))
        large = pool.get_or_create_bucket(8, 10)
        bank = large.get_bank(1, 0)
        small = pool.get_or_create_bucket(3, 10)
        view = small.get_bank(1, 0)
        for idx, tensor in view.non_status.items():
            base = bank.non_status[idx]
            self.assertEqual(tensor.data_ptr(), base.data_ptr())
            self.assertEqual(tensor.data_ptr() % 512, 0)
            self.assertEqual(tensor.shape, (3, *base.shape[1:]))
            self.assertEqual(tensor.stride(), base.stride())
        self.assertEqual(view.compact_post.data_ptr(), bank.compact_post.data_ptr())
        self.assertEqual(view.compact_comb.data_ptr(), bank.compact_comb.data_ptr())
        self.assertFalse(view.non_status[17][:, 4:].any())
        self.assertFalse(view.non_status[18][:, 16:].any())
        other = pool.get_or_create_bucket(3, 11)
        for distinct in (small.get_bank(1, 1), small.get_bank(2, 0), other.get_bank(1, 0)):
            self.assertNotEqual(distinct.non_status[42].data_ptr(), bank.non_status[42].data_ptr())
        self.assertEqual(first.get_bank(1, 0).non_status[42].data_ptr(), pinned)
        self.assertNotEqual(pinned, bank.non_status[42].data_ptr())
        self.assertIsNot(small.alloc_status_buffers()[2], large.alloc_status_buffers()[2])
        self.assertIsNot(small.alloc_mla_status_slot()[1], large.alloc_mla_status_slot()[1])

        default = self.module.SharedStepBufferPool("cpu")
        a = default.get_or_create_bucket(3, 10).get_bank(1, 0)
        b = default.get_or_create_bucket(1, 10).get_bank(1, 0)
        self.assertNotEqual(a.non_status[42].data_ptr(), b.non_status[42].data_ptr())

    def test_exact_kda_input_views_skip_copies_and_strided_inputs_stage(self):
        pool = self.module.SharedStepBufferPool("cpu")
        stream = SimpleNamespace(npu_stream=42)
        sess = self._make_session(pool, 1, 1, lambda i, o, *a: _FakePreparedHandle(i, o, None, lambda *a: None))
        with patch.object(torch, "npu", SimpleNamespace(current_stream=lambda dev: stream), create=True):
            binding = sess.ensure_geometry(2, stream)
            shared = binding.bucket.shared_inputs
            inputs = dict(
                binding=binding,
                hidden_states=shared["post_h_out"].view(2, 4096),
                residual=shared["x"].view(2, 4, 4096),
                post=shared["post_h_post"][:, :4].unsqueeze(-1),
                comb=shared["post_h_res"][:, :16].unflatten(1, (4, 4)),
                conv_state=torch.zeros(2, 3, 384, dtype=torch.bfloat16),
                recurrent_state=torch.zeros(2, 1, 128, 128),
                conv_slots_i64=torch.arange(2),
                rec_slots_i64=torch.arange(2),
                is_first_layer=False,
                tokens_per_req=1,
                skip_output_compact=True,
            )
            versions = [v._version for v in shared.values()]
            sess.forward_layer_graph(**inputs)
            self.assertEqual(versions, [v._version for v in shared.values()])
            post = torch.arange(17, dtype=torch.float32)[1::2].view(2, 4, 1)
            comb = torch.arange(32, dtype=torch.float32).view(2, 4, 4).transpose(1, 2)
            inputs.update(post=post, comb=comb)
            sess.forward_layer_graph(**inputs)
            self.assertTrue(torch.equal(shared["post_h_post"][:, :4], post.squeeze(-1)))
            self.assertTrue(torch.equal(shared["post_h_res"][:, :16], comb.reshape(2, 16)))

    def test_shared_pool_ping_pong_workspace_reuse_and_atomic_strided_commit(self):
        pool = self.module.SharedStepBufferPool("cpu", max_cached_geometries=2)
        syncs = []
        stream = SimpleNamespace(npu_stream=101, synchronize=lambda: syncs.append("sync"))
        fake_npu = SimpleNamespace(current_stream=lambda dev: stream)
        shared_ws = torch.empty(1024, dtype=torch.uint8)
        prepared_handles = []

        def fake_prepare(inputs, outputs, int_attrs, float_attrs, *rest):
            passed_ws = rest[-1]
            # Layer 0 receives None, receives shared_ws; Layer 1/2 receive shared_ws back.
            if not prepared_handles:
                self.assertIsNone(passed_ws)
                ws_out = shared_ws
            else:
                self.assertIs(passed_ws, shared_ws)
                ws_out = shared_ws
            idx_conv = self.module.MC2_INPUT_NAMES.index("conv_state")
            idx_rec = self.module.MC2_INPUT_NAMES.index("recurrent_state")

            def run_cb(in_list, out_list):
                for sidx in self.module.STATUS_OUTPUT_INDICES:
                    out_list[sidx].zero_()
                in_list[idx_conv].add_(3)
                in_list[idx_rec].add_(7)
                out_list[37].fill_(1.5)
                out_list[15].fill_(2.0)
                out_list[17][:, :4].fill_(0.25)
                out_list[18][:, :16].fill_(0.5)
                out_list[22][:, :8].fill_(5)
                out_list[21][:, :8].fill_(0.125)

            handle = _FakePreparedHandle(inputs, outputs, ws_out, run_cb)
            prepared_handles.append(handle)
            return handle

        sessions = [self._make_session(pool, i, i, fake_prepare) for i in range(3)]
        rows = 2
        slots = torch.tensor([3, 1], dtype=torch.int64)
        # Strided physical caches: dim-first conv [4, 384, 3] and interleaved 2-plane recurrent [4, 2, 1, 128, 128].
        caches = []
        for _ in range(3):
            raw_conv = torch.zeros(4, 384, 3, dtype=torch.bfloat16)
            conv_view = raw_conv.transpose(-1, -2)
            rec_pool = torch.zeros(4, 2, 1, 128, 128, dtype=torch.float32)
            rec_view = rec_pool[:, 0]
            caches.append((raw_conv, conv_view, rec_pool, rec_view))

        reduce_calls = []

        def fake_all_reduce(tensor, op=None, group=None):
            reduce_calls.append(int(tensor.numel()))

        with (
            patch.object(torch, "npu", fake_npu, create=True),
            patch.object(torch.distributed, "all_reduce", side_effect=fake_all_reduce),
        ):
            hidden = torch.ones(rows, 4096, dtype=torch.bfloat16)
            res = None
            post = None
            comb = None
            for idx, sess in enumerate(sessions):
                _, conv_view, _, rec_view = caches[idx]
                out, res, post, comb = sess.forward_layer(
                    hidden_states=hidden,
                    residual=res,
                    post=post,
                    comb=comb,
                    conv_state=conv_view,
                    recurrent_state=rec_view,
                    conv_slots_i64=slots,
                    rec_slots_i64=slots,
                    is_first_layer=(idx == 0),
                    capture_routes=False,
                    defer_commit=True,
                )
                hidden = out
            # Before finalize_step, none of the physical caches have been mutated!
            for raw_conv, _, rec_pool, _ in caches:
                self.assertEqual(raw_conv.count_nonzero().item(), 0)
                self.assertEqual(rec_pool.count_nonzero().item(), 0)
            pool.finalize_step("cpu", SimpleNamespace())

        # Ping-pong checks: Layer 0 and Layer 2 share bank 0; Layer 1 uses bank 1; all share x and workspace.
        b0 = sessions[0]._bindings[(rows, 101)]
        b1 = sessions[1]._bindings[(rows, 101)]
        b2 = sessions[2]._bindings[(rows, 101)]
        self.assertIs(b0.bucket, b1.bucket)
        self.assertIs(b0.bucket.shared_workspace, shared_ws)
        self.assertIsNot(b0.bank, b1.bank)
        self.assertIs(b0.bank, b2.bank)
        self.assertEqual(syncs, [])
        self.assertEqual(reduce_calls, [1, 1])
        self.assertEqual([h.run_calls for h in prepared_handles], [1, 1, 1])
        self.assertIsNone(sessions[0].last_route_ids)

        # Active slots [3, 1] committed across all 3 layers; inactive slots [0, 2] and interleaved plane 1 untouched.
        for raw_conv, _, rec_pool, _ in caches:
            self.assertTrue(torch.all(raw_conv[[3, 1]] == 3))
            self.assertEqual(raw_conv[[0, 2]].count_nonzero().item(), 0)
            self.assertTrue(torch.all(rec_pool[[3, 1], 0] == 7))
            self.assertEqual(rec_pool[[0, 2], 0].count_nonzero().item(), 0)
            self.assertEqual(rec_pool[:, 1].count_nonzero().item(), 0)

    def test_nonzero_status_and_early_abort_roll_back_all_layers(self):
        pool = self.module.SharedStepBufferPool("cpu", max_cached_geometries=2)
        stream = SimpleNamespace(npu_stream=202, synchronize=lambda: None)
        fake_npu = SimpleNamespace(current_stream=lambda dev: stream)
        status_to_fail = [False]

        def make_prepare(should_fail):
            def fake_prepare(inputs, outputs, *rest):
                def run_cb(in_list, out_list):
                    for sidx in self.module.STATUS_OUTPUT_INDICES:
                        out_list[sidx].zero_()
                    idx_conv = self.module.MC2_INPUT_NAMES.index("conv_state")
                    in_list[idx_conv].fill_(9)
                    if should_fail and status_to_fail[0]:
                        out_list[29].fill_(1)

                return _FakePreparedHandle(inputs, outputs, None, run_cb)

            return fake_prepare

        s0 = self._make_session(pool, 0, 0, make_prepare(False))
        s1 = self._make_session(pool, 1, 1, make_prepare(True))
        c0 = torch.zeros(4, 3, 384, dtype=torch.bfloat16)
        r0 = torch.zeros(4, 1, 128, 128, dtype=torch.float32)
        c1 = torch.zeros(4, 3, 384, dtype=torch.bfloat16)
        r1 = torch.zeros(4, 1, 128, 128, dtype=torch.float32)
        slots = torch.tensor([0, 2], dtype=torch.int64)
        status_to_fail[0] = True
        with (
            patch.object(torch, "npu", fake_npu, create=True),
            patch.object(torch.distributed, "all_reduce", side_effect=lambda *a, **k: None),
        ):
            _, res, post, comb = s0.forward_layer(
                hidden_states=torch.ones(2, 4096, dtype=torch.bfloat16),
                residual=None,
                post=None,
                comb=None,
                conv_state=c0,
                recurrent_state=r0,
                conv_slots_i64=slots,
                rec_slots_i64=slots,
                is_first_layer=True,
                defer_commit=True,
            )
            s1.forward_layer(
                hidden_states=torch.ones(2, 4096, dtype=torch.bfloat16),
                residual=res,
                post=post,
                comb=comb,
                conv_state=c1,
                recurrent_state=r1,
                conv_slots_i64=slots,
                rec_slots_i64=slots,
                is_first_layer=False,
                defer_commit=True,
            )
            with self.assertRaises(self.module.MegaKernelCollectiveError):
                pool.finalize_step("cpu", SimpleNamespace())
        self.assertEqual(c0.count_nonzero().item(), 0)
        self.assertEqual(c1.count_nonzero().item(), 0)
        self.assertTrue(s0._failed and s1._failed)

        # Even if failure happens before record_pending (empty _pending),
        # abort_step marks all registered sessions failed.
        pool2 = self.module.SharedStepBufferPool("cpu", max_cached_geometries=2)
        sa = self._make_session(pool2, 0, 0, None)
        sb = self._make_session(pool2, 1, 1, None)
        pool2.abort_step(mark_failed=True)
        self.assertTrue(sa._failed and sb._failed)

    def test_bounded_lru_geometry_eviction_and_flags(self):
        pool = self.module.SharedStepBufferPool("cpu", max_cached_geometries=2)
        stream = SimpleNamespace(npu_stream=303, synchronize=lambda: None)
        fake_npu = SimpleNamespace(current_stream=lambda dev: stream)
        handles = []

        def fake_prepare(inputs, outputs, *rest):
            def run_cb(in_list, out_list):
                for sidx in self.module.STATUS_OUTPUT_INDICES:
                    out_list[sidx].zero_()

            h = _FakePreparedHandle(inputs, outputs, None, run_cb)
            handles.append(h)
            return h

        cfg = self._make_config(sync_per_layer=False, consumer_readback=True)
        sess = self._make_session(pool, 0, 0, fake_prepare, config=cfg)
        cpu_reads = []
        orig_cpu = torch.Tensor.cpu

        def track_cpu(tensor, *args, **kwargs):
            cpu_reads.append(tensor.numel())
            return orig_cpu(tensor, *args, **kwargs)

        with patch.object(torch, "npu", fake_npu, create=True):
            # Sequence 6 -> 3 -> 6 -> 2: with capacity 2, (3) must be evicted and its handle closed.
            for rows in (6, 3, 6, 2):
                sess.ensure_geometry(rows, stream)
            self.assertEqual(list(pool._buckets.keys()), [(6, 303), (2, 303)])
            self.assertEqual(handles[0].close_calls, 0)
            self.assertEqual(handles[1].close_calls, 1)
            self.assertEqual(handles[2].close_calls, 0)

            # consumer_readback=True triggers D2H on live output 37 (skipping dead out[48]);
            # capture_routes=True populates route tensors.
            c = torch.zeros(8, 3, 384, dtype=torch.bfloat16)
            r = torch.zeros(8, 1, 128, 128, dtype=torch.float32)
            slots = torch.tensor([0, 1], dtype=torch.int64)
            with (
                patch.object(torch.Tensor, "cpu", track_cpu),
                patch.object(torch.distributed, "all_reduce", side_effect=lambda *a, **k: None),
            ):
                sess.forward_layer(
                    hidden_states=torch.ones(2, 4096, dtype=torch.bfloat16),
                    residual=None,
                    post=None,
                    comb=None,
                    conv_state=c,
                    recurrent_state=r,
                    conv_slots_i64=slots,
                    rec_slots_i64=slots,
                    is_first_layer=True,
                    capture_routes=True,
                    defer_commit=False,
                )
            self.assertEqual(cpu_reads, [2 * 4096])
            self.assertIsNotNone(sess.last_route_ids)
            self.assertIsNotNone(sess.last_route_weights)

    def test_load_torch_mc2_extension_checks_supports_repeatable(self):
        fake_prepare = object()
        fake_op = object()
        fake_ops = SimpleNamespace(cann_ops_transformer=SimpleNamespace(megakernel_mhc_kda_moe_out=fake_op))
        for supported, strided, expected in ((False, False, None), (True, True, fake_prepare)):
            fake_mod = SimpleNamespace(
                _builder=SimpleNamespace(load=lambda: None),
                prepare_megakernel_mhc_kda_moe=fake_prepare,
                supports_repeatable_executor=lambda s=supported: s,
                supports_strided_live_ssm=lambda st=strided: st,
            )
            with (
                patch.object(importlib, "import_module", return_value=fake_mod),
                patch.object(torch, "ops", fake_ops),
            ):
                op, prep = self.module.load_torch_mc2_extension(load_module=True)
            self.assertIs(op, fake_op)
            self.assertIs(prep, expected)
            self.assertEqual(self.module._MC2_EXTENSION_SUPPORTS_STRIDED_LIVE_SSM, strided)

        # Verify primary lightning_glm_kda_moe (ops.glm) loading path.
        lightning_op = object()
        lightning_prepare = object()
        lightning_ops = SimpleNamespace(cann_ops_transformer=SimpleNamespace(lightning_glm_kda_moe_out=lightning_op))
        lightning_imported = []

        def _lightning_import(name):
            lightning_imported.append(name)
            return SimpleNamespace(
                _builder=SimpleNamespace(load=lambda: None),
                prepare_lightning_glm_kda_moe=lightning_prepare,
                supports_repeatable_executor=lambda: True,
                supports_strided_live_ssm=lambda: True,
            )

        with (
            patch.object(importlib, "import_module", side_effect=_lightning_import),
            patch.object(torch, "ops", lightning_ops),
        ):
            op, prep = self.module.load_torch_mc2_extension(load_module=True)
        self.assertIs(op, lightning_op)
        self.assertIs(prep, lightning_prepare)
        self.assertEqual(
            lightning_imported,
            ["cann_ops_transformer_custom.ops.glm.lightning_glm_kda_moe.lightning_glm_kda_moe"],
        )

        # Verify fallback from ops.glm -> ops.megakernel -> ops.attention path when newer paths are absent.
        imported = []

        def _fallback_import(name):
            imported.append(name)
            if ".ops.glm." in name or ".ops.megakernel." in name:
                raise ModuleNotFoundError(name)
            return SimpleNamespace(
                _builder=SimpleNamespace(load=lambda: None),
                prepare_megakernel_mhc_kda_moe=fake_prepare,
                supports_repeatable_executor=lambda: True,
                supports_strided_live_ssm=lambda: True,
            )

        with (
            patch.object(importlib, "import_module", side_effect=_fallback_import),
            patch.object(torch, "ops", fake_ops),
        ):
            op, prep = self.module.load_torch_mc2_extension(load_module=True)
        self.assertIs(op, fake_op)
        self.assertIs(prep, fake_prepare)
        self.assertTrue(any(".ops.attention." in name for name in imported))

    def test_legacy_forward_acquires_lock_and_checks_epoch(self):
        pool = self.module.SharedStepBufferPool("cpu", max_cached_geometries=2)
        stream = SimpleNamespace(npu_stream=404, synchronize=lambda: None)
        fake_npu = SimpleNamespace(current_stream=lambda dev: stream)
        epochs = [f"{self.model_digest}:0", f"{self.model_digest}:0", "changed" + "0" * 57]

        cfg = self._make_config()
        sess = self.module.MegaKernelTorchSession(
            cfg,
            lambda: epochs.pop(0),
            op=lambda *a: (
                [o.zero_() if idx in self.module.STATUS_OUTPUT_INDICES else o.fill_(1.0) for idx, o in enumerate(a[1])]
                and a[1]
            ),
            prepare_fn=None,
            layer_idx=0,
            layer_ordinal=0,
            static_weights=self.static_weights,
            attrs=self.attrs,
            buffer_pool=pool,
        )
        rows = 2
        d_inputs = {name: torch.zeros(1) for name in self.module.MC2_INPUT_NAMES}
        d_inputs.update(self.static_weights)
        d_inputs.update(
            x=torch.zeros(rows, 4, 4096, dtype=torch.bfloat16),
            post_h_out=torch.zeros(rows, 4096, dtype=torch.bfloat16),
            post_h_post=torch.zeros(rows, 128, dtype=torch.float32),
            post_h_res=torch.zeros(rows, 128, dtype=torch.float32),
            conv_state=torch.zeros(4, 3, 384, dtype=torch.bfloat16),
            recurrent_state=torch.zeros(4, 1, 128, 128, dtype=torch.float32),
            cu_seqlens=torch.tensor([0, 1], dtype=torch.int32),
            state_indices=torch.tensor([[0, 0], [1, 1]], dtype=torch.int32),
        )
        identity = self.module.StepIdentity(0, 1, self.model_digest, "d" * 64)
        with (
            patch.object(torch, "npu", fake_npu, create=True),
            patch.object(torch.distributed, "all_reduce", side_effect=lambda *a, **k: None),
        ):
            sess.forward(d_inputs, self.attrs, identity, validated_step=True, capture_routes=False)
            self.assertTrue(sess._lock.acquire(blocking=False))
            try:
                with self.assertRaisesRegex(RuntimeError, "concurrent MC2 session"):
                    sess.forward(d_inputs, self.attrs, identity, validated_step=True)
            finally:
                sess._lock.release()
            with self.assertRaisesRegex(RuntimeError, "epoch changed"):
                sess.forward(d_inputs, self.attrs, identity, validated_step=True)

    def test_create_torch_session_defaults_capture_routes_false_and_respects_toggle(self):
        pool = self.module.SharedStepBufferPool("cpu", max_cached_geometries=2)
        stream = SimpleNamespace(npu_stream=505, synchronize=lambda: None)
        fake_npu = SimpleNamespace(current_stream=lambda dev: stream)
        sess = self.module.create_torch_session(
            self._make_config(),
            lambda: f"{self.model_digest}:0",
            layer_idx=0,
            layer_ordinal=0,
            static_weights=self.static_weights,
            attrs=self.attrs,
            buffer_pool=pool,
            op=lambda *a: (
                [o.zero_() if idx in self.module.STATUS_OUTPUT_INDICES else o.fill_(1.0) for idx, o in enumerate(a[1])]
                and a[1]
            ),
            prepare_fn=lambda inp, out, *r: _FakePreparedHandle(
                inp,
                out,
                None,
                lambda i, o: [
                    o[idx].zero_() if idx in self.module.STATUS_OUTPUT_INDICES else o[idx].fill_(2.0)
                    for idx in range(50)
                ],
            ),
        )
        self.assertIs(sess.capture_routes, False)
        c = torch.zeros(4, 3, 384, dtype=torch.bfloat16)
        r = torch.zeros(4, 1, 128, 128, dtype=torch.float32)
        slots = torch.tensor([0, 1], dtype=torch.int64)
        with (
            patch.object(torch, "npu", fake_npu, create=True),
            patch.object(torch.distributed, "all_reduce", side_effect=lambda *a, **k: None),
        ):
            sess.forward_layer(
                hidden_states=torch.ones(2, 4096, dtype=torch.bfloat16),
                residual=None,
                post=None,
                comb=None,
                conv_state=c,
                recurrent_state=r,
                conv_slots_i64=slots,
                rec_slots_i64=slots,
                is_first_layer=True,
                defer_commit=False,
            )
            self.assertIsNone(sess.last_route_ids)
            self.assertIsNone(sess.last_route_weights)

            sess.capture_routes = True
            sess.forward_layer(
                hidden_states=torch.ones(2, 4096, dtype=torch.bfloat16),
                residual=None,
                post=None,
                comb=None,
                conv_state=c,
                recurrent_state=r,
                conv_slots_i64=slots,
                rec_slots_i64=slots,
                is_first_layer=True,
                defer_commit=False,
            )
            self.assertIsNotNone(sess.last_route_ids)
            self.assertIsNotNone(sess.last_route_weights)

            sess.capture_routes = False
            sess.forward_layer(
                hidden_states=torch.ones(2, 4096, dtype=torch.bfloat16),
                residual=None,
                post=None,
                comb=None,
                conv_state=c,
                recurrent_state=r,
                conv_slots_i64=slots,
                rec_slots_i64=slots,
                is_first_layer=True,
                defer_commit=False,
            )
            self.assertIsNone(sess.last_route_ids)

    def test_compute_and_control_device_separation_and_close_device(self):
        pool = self.module.SharedStepBufferPool(torch.device("cpu"), max_cached_geometries=4, control_device="cpu")
        self.assertEqual(pool.get_agree_scratch().device.type, "cpu")
        self.assertEqual(pool.get_preflight_scratch().device.type, "cpu")
        self.assertEqual(pool.get_step_contract_scratch().device.type, "cpu")

        fake_npu_dev = torch.device("meta")
        pool_sep = self.module.SharedStepBufferPool(fake_npu_dev, max_cached_geometries=4, control_device="cpu")
        self.assertEqual(pool_sep.device.type, "meta")
        self.assertEqual(pool_sep.control_device.type, "cpu")
        self.assertEqual(pool_sep.get_agree_scratch().device.type, "cpu")
        self.assertEqual(pool_sep.get_preflight_scratch().device.type, "cpu")
        self.assertEqual(pool_sep.get_step_contract_scratch().device.type, "cpu")

        seen_devices = []
        sess = self._make_session(
            pool,
            0,
            0,
            None,
            config=self._make_config(control_device=torch.device("cpu"), compute_device=torch.device("cpu")),
        )

        def capture_agree(error, device, group, phase, *, scratch=None):
            seen_devices.append((torch.device(device), phase))

        with patch.object(self.module, "agree_or_abort", side_effect=capture_agree):
            sess.close()
        self.assertEqual(seen_devices, [(torch.device("cpu"), "MC2 session teardown")])

    def test_finalize_step_always_coordinates_commit_and_handles_status_exception(self):
        pool = self.module.SharedStepBufferPool("cpu", max_cached_geometries=2)
        stream = SimpleNamespace(npu_stream=606, synchronize=lambda: None)
        fake_npu = SimpleNamespace(current_stream=lambda dev: stream)
        sess = self._make_session(
            pool,
            0,
            0,
            None,
            config=self._make_config(sync_per_layer=True),
            op=lambda *a: (
                [o.zero_() if idx in self.module.STATUS_OUTPUT_INDICES else o.fill_(1.0) for idx, o in enumerate(a[1])]
                and a[1]
            ),
        )
        c = torch.zeros(4, 3, 384, dtype=torch.bfloat16)
        r = torch.zeros(4, 1, 128, 128, dtype=torch.float32)
        slots = torch.tensor([0, 1], dtype=torch.int64)
        agree_calls = []

        def fake_agree(err, dev, grp, phase, *, scratch=None):
            agree_calls.append((err, phase))
            if phase == "MC2 deferred state commit":
                raise self.module.MegaKernelCollectiveError("peer failed commit")

        with (
            patch.object(torch, "npu", fake_npu, create=True),
            patch.object(torch.distributed, "all_reduce", side_effect=lambda *a, **k: None),
            patch.object(self.module, "agree_or_abort", side_effect=fake_agree),
        ):
            sess.forward_layer(
                hidden_states=torch.ones(2, 4096, dtype=torch.bfloat16),
                residual=None,
                post=None,
                comb=None,
                conv_state=c,
                recurrent_state=r,
                conv_slots_i64=slots,
                rec_slots_i64=slots,
                is_first_layer=True,
                defer_commit=True,
            )
            with self.assertRaises(self.module.MegaKernelCollectiveError):
                pool.finalize_step("cpu", SimpleNamespace())
        self.assertEqual(agree_calls, [(None, "MC2 deferred state commit")])
        self.assertTrue(sess._failed)

        # If checking status buffers raises before all_reduce, finalize_step must
        # still invoke all_reduce with 1 so peers never hang waiting in the vote.
        pool2 = self.module.SharedStepBufferPool("cpu", max_cached_geometries=2)
        bad_entry = self.module._PendingCommit(
            session=self._make_session(pool2, 0, 0, None),
            prov_conv=torch.zeros(1),
            prov_rec=torch.zeros(1),
            dst_conv=torch.zeros(1),
            dst_rec=torch.zeros(1),
            conv_slots=slots,
            rec_slots=slots,
            conv_writeback=None,
            status_buffers=(SimpleNamespace(),),  # status_tensor != 0 fails cleanly inside try
        )
        pool2._pending.append(bad_entry)
        seen_flags = []

        def capture_reduce(tensor, op=None, group=None):
            seen_flags.append(int(tensor.item()))

        with (
            patch.object(torch.distributed, "all_reduce", side_effect=capture_reduce),
            self.assertRaises(self.module.MegaKernelCollectiveError),
        ):
            pool2.finalize_step("cpu", SimpleNamespace())
        self.assertEqual(seen_flags, [1])

    def test_1e591b193d_fallback_consecutive_requests_and_eviction_sync(self):
        pool = self.module.SharedStepBufferPool("cpu", max_cached_geometries=2)
        syncs = []
        stream = SimpleNamespace(npu_stream=707, synchronize=lambda: syncs.append("sync"))
        fake_npu = SimpleNamespace(current_stream=lambda dev: stream)
        sess = self._make_session(
            pool,
            0,
            0,
            None,
            config=self._make_config(sync_per_layer=True),
            op=lambda *a: (
                [o.zero_() if idx in self.module.STATUS_OUTPUT_INDICES else o.fill_(1.0) for idx, o in enumerate(a[1])]
                and a[1]
            ),
        )
        self.assertIs(sess.capture_routes, False)
        with (
            patch.object(torch, "npu", fake_npu, create=True),
            patch.object(torch.distributed, "all_reduce", side_effect=lambda *a, **k: None),
        ):
            for rows in (1, 1, 2, 3):
                c = torch.zeros(4, 3, 384, dtype=torch.bfloat16)
                r = torch.zeros(4, 1, 128, 128, dtype=torch.float32)
                slots = torch.arange(rows, dtype=torch.int64)
                sess.forward_layer(
                    hidden_states=torch.ones(rows, 4096, dtype=torch.bfloat16),
                    residual=None,
                    post=None,
                    comb=None,
                    conv_state=c,
                    recurrent_state=r,
                    conv_slots_i64=slots,
                    rec_slots_i64=slots,
                    is_first_layer=True,
                    defer_commit=False,
                )
        self.assertEqual(len(syncs), 4)
        self.assertEqual(list(pool._buckets.keys()), [(2, 707), (3, 707)])

    def test_pin_geometry_protects_captured_buckets_from_lru_eviction(self):
        pool = self.module.SharedStepBufferPool("cpu", max_cached_geometries=2)
        stream = SimpleNamespace(npu_stream=808, synchronize=lambda: None)
        fake_npu = SimpleNamespace(current_stream=lambda dev: stream)
        handles = {}

        def fake_prepare(inputs, outputs, *rest):
            rows = int(inputs[0].shape[0])
            h = _FakePreparedHandle(inputs, outputs, None, lambda i, o: None)
            handles.setdefault(rows, []).append(h)
            return h

        sess = self._make_session(pool, 0, 0, fake_prepare)
        with patch.object(torch, "npu", fake_npu, create=True):
            for r in (4, 8):
                sess.ensure_geometry(r, stream)
                pool.pin_geometry((r, 808))
            for r in (2, 6, 10):
                sess.ensure_geometry(r, stream)
            self.assertEqual(list(pool._buckets.keys()), [(4, 808), (8, 808), (6, 808), (10, 808)])
            self.assertEqual(handles[4][0].close_calls, 0)
            self.assertEqual(handles[8][0].close_calls, 0)
            self.assertEqual(handles[2][0].close_calls, 1)
            pool.unpin_all_geometries()
            sess.ensure_geometry(12, stream)
            self.assertNotIn((4, 808), pool._buckets)
            self.assertEqual(handles[4][0].close_calls, 1)

    def test_conv_width_3_plus_k_and_padded_active_only_commit(self):
        pool = self.module.SharedStepBufferPool("cpu", max_cached_geometries=4)
        stream = SimpleNamespace(npu_stream=809, synchronize=lambda: None)
        fake_npu = SimpleNamespace(current_stream=lambda dev: stream)
        idx_conv = self.module.MC2_INPUT_NAMES.index("conv_state")
        idx_rec = self.module.MC2_INPUT_NAMES.index("recurrent_state")
        idx_states = self.module.MC2_INPUT_NAMES.index("state_indices")
        seen_state_indices = []

        def fake_prepare(inputs, outputs, *rest):
            def run_cb(in_list, out_list):
                for sidx in self.module.STATUS_OUTPUT_INDICES:
                    out_list[sidx].zero_()
                seen_state_indices.append(in_list[idx_states].clone())
                # Mutate ALL rows (including padded rows 2, 3) inside provisional buffers.
                in_list[idx_conv].fill_(9.0)
                in_list[idx_rec].fill_(11.0)
                out_list[37].fill_(1.0)
                out_list[15].fill_(2.0)
                out_list[17][:, :4].fill_(0.5)
                out_list[18][:, :16].fill_(0.25)

            return _FakePreparedHandle(inputs, outputs, None, run_cb)

        sess = self._make_session(pool, 0, 0, fake_prepare)
        for dim_first in (False, True):
            with (
                self.subTest(dim_first=dim_first),
                patch.object(torch, "npu", fake_npu, create=True),
                patch.object(torch.distributed, "all_reduce", side_effect=lambda *a, **k: None),
            ):
                if dim_first:
                    raw = torch.arange(6 * 384 * 5, dtype=torch.bfloat16).reshape(6, 384, 5)
                    conv = raw.transpose(-1, -2)
                else:
                    raw = torch.arange(6 * 5 * 384, dtype=torch.bfloat16).reshape(6, 5, 384)
                    conv = raw
                before_conv = raw.clone()
                rec = torch.ones(6, 1, 128, 128, dtype=torch.float32) * 3.0
                before_rec = rec.clone()
                conv_slots = torch.tensor([4, 2, 0, 0], dtype=torch.int64)
                rec_slots = torch.tensor([5, 1, 0, 0], dtype=torch.int64)
                seen_state_indices.clear()
                sess.forward_layer(
                    hidden_states=torch.ones(4, 4096, dtype=torch.bfloat16),
                    residual=None,
                    post=None,
                    comb=None,
                    conv_state=conv,
                    recurrent_state=rec,
                    conv_slots_i64=conv_slots,
                    rec_slots_i64=rec_slots,
                    is_first_layer=True,
                    defer_commit=False,
                    active_rows=2,
                )
                expected_idx = torch.tensor([[0, 0], [1, 1], [-1, -1], [-1, -1]], dtype=torch.int32)
                torch.testing.assert_close(seen_state_indices[0], expected_idx)
                # Active slots [4, 2] updated in [:3], tail [3:] preserved; padded/slot-0 rows untouched.
                if dim_first:
                    self.assertTrue(torch.all(raw[[4, 2], :, :3] == 9.0))
                    torch.testing.assert_close(raw[[4, 2], :, 3:], before_conv[[4, 2], :, 3:])
                    torch.testing.assert_close(raw[[0, 1, 3, 5]], before_conv[[0, 1, 3, 5]])
                else:
                    self.assertTrue(torch.all(raw[[4, 2], :3, :] == 9.0))
                    torch.testing.assert_close(raw[[4, 2], 3:, :], before_conv[[4, 2], 3:, :])
                    torch.testing.assert_close(raw[[0, 1, 3, 5]], before_conv[[0, 1, 3, 5]])
                self.assertTrue(torch.all(rec[[5, 1]] == 11.0))
                torch.testing.assert_close(rec[[0, 2, 3, 4]], before_rec[[0, 2, 3, 4]])

    def test_mtp_verify_conv_writeback_and_recurrent_snapshots_match_reference(self):
        pool = self.module.SharedStepBufferPool("cpu", max_cached_geometries=4)
        stream = SimpleNamespace(npu_stream=810, synchronize=lambda: None)
        fake_npu = SimpleNamespace(current_stream=lambda dev: stream)
        idx_res = self.module.MC2_INPUT_NAMES.index("x")
        idx_conv = self.module.MC2_INPUT_NAMES.index("conv_state")
        idx_rec = self.module.MC2_INPUT_NAMES.index("recurrent_state")
        step_counter = [0]

        def fake_prepare(inputs, outputs, *rest):
            def run_cb(in_list, out_list):
                for sidx in self.module.STATUS_OUTPUT_INDICES:
                    out_list[sidx].zero_()
                step = step_counter[0]
                step_counter[0] += 1
                # Shift 3-tap conv_state by injecting distinct marker derived from input residual/post_h_out.
                c_buf = in_list[idx_conv]
                r_buf = in_list[idx_rec]
                # Use token input value x_val = float(in_list[idx_res][:, 0, 0]) + step*0 (Layer 0 sets x=hidden_states)
                x_marker = in_list[idx_res][:, 0, :384].to(torch.bfloat16)
                c_buf[:, 0, :].copy_(c_buf[:, 1, :])
                c_buf[:, 1, :].copy_(c_buf[:, 2, :])
                c_buf[:, 2, :].copy_(x_marker)
                # Evolve recurrent state deterministically with step token marker
                r_buf.add_(in_list[idx_res][:, 0, 0].to(torch.float32).view(-1, 1, 1, 1))
                out_list[37].copy_(in_list[idx_res][:, 0, :] + float(step + 1))
                out_list[15].copy_((in_list[idx_res] + 0.5).reshape(out_list[15].shape))
                out_list[17][:, :4].fill_(0.5)
                out_list[18][:, :16].fill_(0.25)

            return _FakePreparedHandle(inputs, outputs, None, run_cb)

        sess = self._make_session(pool, 0, 0, fake_prepare)
        sess.reserve_spec_rec_pool(4, 3)

        for dim_first in (False, True):
            for tokens_per_req in (2, 3):
                with (
                    self.subTest(dim_first=dim_first, tokens_per_req=tokens_per_req),
                    patch.object(torch, "npu", fake_npu, create=True),
                    patch.object(torch.distributed, "all_reduce", side_effect=lambda *a, **k: None),
                ):
                    B_active, B_pad = 2, 4
                    state_len = 2 + tokens_per_req + 1
                    conv_init = (
                        torch.arange(12 * state_len * 384, dtype=torch.float32).reshape(12, state_len, 384) % 100
                    )
                    conv_init = conv_init.to(torch.bfloat16)
                    if dim_first:
                        raw_conv = conv_init.transpose(-1, -2).contiguous()
                        conv = raw_conv.transpose(-1, -2)
                    else:
                        raw_conv = conv_init.clone()
                        conv = raw_conv
                    rec = (
                        (torch.arange(16, dtype=torch.float32).view(16, 1, 1, 1) * 10.0).expand(16, 1, 128, 128).clone()
                    )
                    before_conv = conv_init.clone()
                    before_rec = rec.clone()

                    conv_slots = torch.tensor([3, 7, 0, 0], dtype=torch.int64)
                    offsets = torch.tensor([0, tokens_per_req - 1, 0, 0], dtype=torch.int64)
                    spec_rec_slots = torch.tensor(
                        [
                            [2, 4, 6][:tokens_per_req],
                            [1, 5, 8][:tokens_per_req],
                            [0] * tokens_per_req,
                            [0] * tokens_per_req,
                        ],
                        dtype=torch.int64,
                    )
                    rec_init_slots = spec_rec_slots.gather(1, offsets.unsqueeze(1)).squeeze(1)

                    hidden = torch.zeros(B_pad * tokens_per_req, 4096, dtype=torch.bfloat16)
                    for r in range(B_active):
                        for t in range(tokens_per_req):
                            hidden[r * tokens_per_req + t].fill_(float((r + 1) * 10 + t + 1))

                    out_h, out_r, out_p, out_c = sess.forward_layer(
                        hidden_states=hidden,
                        residual=None,
                        post=None,
                        comb=None,
                        conv_state=conv,
                        recurrent_state=rec,
                        conv_slots_i64=conv_slots,
                        rec_slots_i64=rec_init_slots,
                        is_first_layer=True,
                        defer_commit=False,
                        active_rows=B_active,
                        tokens_per_req=tokens_per_req,
                        conv_offsets_i64=offsets,
                        spec_rec_slots_i64=spec_rec_slots,
                    )
                    self.assertEqual(tuple(out_h.shape), (B_pad * tokens_per_req, 4096))
                    self.assertEqual(tuple(out_r.shape), (B_pad * tokens_per_req, 4, 4096))
                    self.assertEqual(tuple(out_p.shape), (B_pad * tokens_per_req, 4, 1))
                    self.assertEqual(tuple(out_c.shape), (B_pad * tokens_per_req, 4, 4))

                    # Verify WriteBackStateSpec reference math and sequential recurrent checkpoints
                    for r in range(B_active):
                        c_slot = int(conv_slots[r])
                        off = int(offsets[r])
                        actual_conv_view = raw_conv.transpose(-1, -2) if dim_first else raw_conv
                        torch.testing.assert_close(actual_conv_view[c_slot, 0], before_conv[c_slot, off + 1])
                        torch.testing.assert_close(actual_conv_view[c_slot, 1], before_conv[c_slot, off + 2])
                        for t in range(tokens_per_req):
                            expected_x = torch.full((384,), float((r + 1) * 10 + t + 1), dtype=torch.bfloat16)
                            torch.testing.assert_close(actual_conv_view[c_slot, 2 + t], expected_x)
                        # Trailing unused columns untouched
                        torch.testing.assert_close(
                            actual_conv_view[c_slot, 2 + tokens_per_req :],
                            before_conv[c_slot, 2 + tokens_per_req :],
                        )

                        running_rec = before_rec[int(rec_init_slots[r])].clone()
                        for t in range(tokens_per_req):
                            running_rec = running_rec + float((r + 1) * 10 + t + 1)
                            snap_slot = int(spec_rec_slots[r, t])
                            torch.testing.assert_close(rec[snap_slot], running_rec)

                    # Padded slot 0 untouched
                    torch.testing.assert_close(
                        (raw_conv.transpose(-1, -2) if dim_first else raw_conv)[0], before_conv[0]
                    )
                    torch.testing.assert_close(rec[0], before_rec[0])

    def test_mtp_intermediate_step_status_failure_not_masked(self):
        pool = self.module.SharedStepBufferPool("cpu", max_cached_geometries=2)
        stream = SimpleNamespace(npu_stream=811, synchronize=lambda: None)
        fake_npu = SimpleNamespace(current_stream=lambda dev: stream)
        calls = [0]

        def fake_prepare(inputs, outputs, *rest):
            def run_cb(in_list, out_list):
                calls[0] += 1
                for sidx in self.module.STATUS_OUTPUT_INDICES:
                    out_list[sidx].zero_()
                if calls[0] == 1:
                    out_list[29].fill_(7)  # Fails on token 0, succeeds on token 1!

            return _FakePreparedHandle(inputs, outputs, None, run_cb)

        sess = self._make_session(pool, 0, 0, fake_prepare)
        conv = torch.zeros(4, 4, 384, dtype=torch.bfloat16)
        rec = torch.zeros(4, 1, 128, 128, dtype=torch.float32)
        slots = torch.tensor([1], dtype=torch.int64)
        spec_slots = torch.tensor([[1, 2]], dtype=torch.int64)
        offsets = torch.tensor([0], dtype=torch.int64)
        with (
            patch.object(torch, "npu", fake_npu, create=True),
            patch.object(torch.distributed, "all_reduce", side_effect=lambda *a, **k: None),
            self.assertRaises(self.module.MegaKernelCollectiveError),
        ):
            sess.forward_layer(
                hidden_states=torch.ones(2, 4096, dtype=torch.bfloat16),
                residual=None,
                post=None,
                comb=None,
                conv_state=conv,
                recurrent_state=rec,
                conv_slots_i64=slots,
                rec_slots_i64=slots,
                is_first_layer=True,
                defer_commit=False,
                active_rows=1,
                tokens_per_req=2,
                conv_offsets_i64=offsets,
                spec_rec_slots_i64=spec_slots,
            )
        self.assertTrue(sess._failed)
        self.assertEqual(conv.count_nonzero().item(), 0)
        self.assertEqual(rec.count_nonzero().item(), 0)

    def test_forward_layer_graph_has_no_locks_sync_or_pending(self):
        pool = self.module.SharedStepBufferPool("cpu", max_cached_geometries=2)
        syncs = []
        stream = SimpleNamespace(npu_stream=812, synchronize=lambda: syncs.append("sync"))
        fake_npu = SimpleNamespace(current_stream=lambda dev: stream)

        def fake_prepare(inputs, outputs, *rest):
            def run_cb(in_list, out_list):
                for sidx in self.module.STATUS_OUTPUT_INDICES:
                    out_list[sidx].zero_()
                out_list[37].fill_(3.0)
                out_list[15].fill_(4.0)
                out_list[17][:, :4].fill_(0.5)
                out_list[18][:, :16].fill_(0.25)

            return _FakePreparedHandle(inputs, outputs, None, run_cb)

        sess = self._make_session(pool, 0, 0, fake_prepare, config=self._make_config(sync_per_layer=True))
        with patch.object(torch, "npu", fake_npu, create=True):
            sess.reserve_spec_rec_pool(2, 2)
            binding = sess.ensure_geometry(2, stream)
            sess.ensure_spec_buffers(binding, 2)
            binding.bucket.get_conv_gather_indices(4)
            binding.bucket.set_active_rows(0)
            conv = torch.zeros(4, 4, 384, dtype=torch.bfloat16)
            rec = torch.zeros(4, 1, 128, 128, dtype=torch.float32)
            slots = torch.zeros(2, dtype=torch.int64)
            offsets = torch.zeros(2, dtype=torch.int64)
            out1 = sess.forward_layer_graph(
                binding=binding,
                hidden_states=torch.ones(2, 4096, dtype=torch.bfloat16),
                residual=None,
                post=None,
                comb=None,
                conv_state=conv,
                recurrent_state=rec,
                conv_slots_i64=slots,
                rec_slots_i64=slots,
                is_first_layer=True,
                tokens_per_req=1,
            )
            out2 = sess.forward_layer_graph(
                binding=binding,
                hidden_states=torch.ones(4, 4096, dtype=torch.bfloat16),
                residual=None,
                post=None,
                comb=None,
                conv_state=conv,
                recurrent_state=rec,
                conv_slots_i64=slots,
                rec_slots_i64=slots,
                is_first_layer=True,
                tokens_per_req=2,
                conv_offsets_i64=offsets,
            )
        self.assertEqual(syncs, [])
        self.assertEqual(pool._pending, [])
        self.assertFalse(sess._lock.locked())
        self.assertEqual(tuple(out1[0].shape), (2, 4096))
        self.assertEqual(tuple(out2[0].shape), (4, 4096))

    def test_pool_workspace_state_pool_sharing_and_prepare_stream_switch(self):
        pool = self.module.SharedStepBufferPool("cpu", max_cached_geometries=8)
        default_stream = SimpleNamespace(npu_stream=901, synchronize=lambda: None)
        capture_stream = SimpleNamespace(npu_stream=902, synchronize=lambda: None)
        active = [default_stream]

        @contextmanager
        def switch_stream(target) -> Iterator[None]:
            prev = active[0]
            active[0] = target
            try:
                yield
            finally:
                active[0] = prev

        fake_npu = SimpleNamespace(
            current_stream=lambda dev: active[0],
            stream=switch_stream,
            is_current_stream_capturing=lambda: False,
        )
        shared_ws = torch.empty(2048, dtype=torch.uint8)
        smaller_ws = torch.empty(1024, dtype=torch.uint8)
        prepare_log = []

        def fake_prepare(inputs, outputs, int_attrs, float_attrs, *rest):
            passed_ws = rest[-1]
            rows = int(inputs[0].shape[0])
            prepare_log.append((rows, active[0].npu_stream, passed_ws))
            if len(prepare_log) == 1:
                self.assertIsNone(passed_ws)
                ws_out = smaller_ws
            elif rows == 8:
                ws_out = shared_ws
            else:
                self.assertIs(passed_ws, shared_ws)
                ws_out = passed_ws
            return _FakePreparedHandle(inputs, outputs, ws_out, lambda i, o: None)

        s0 = self._make_session(pool, 0, 0, fake_prepare)
        s1 = self._make_session(pool, 1, 1, fake_prepare)
        with patch.object(torch, "npu", fake_npu, create=True):
            s0.reserve_state_pools(8)
            s1.reserve_state_pools(8)
            bindings_s0 = [s0.ensure_geometry(rows, capture_stream) for rows in (4, 8, 2)]
            bindings_s1 = [s1.ensure_geometry(rows, capture_stream) for rows in (4, 8, 2)]

        # Every prepare bound while current_stream was capture_stream (902), then restored default_stream (901).
        self.assertEqual(active[0].npu_stream, 901)
        self.assertTrue(all(stream_ptr == 902 for _, stream_ptr, _ in prepare_log))
        # Larger workspace promotes canonical pool.shared_workspace and keeps smaller_ws alive in extra_workspaces.
        self.assertIs(pool.shared_workspace, shared_ws)
        self.assertIn(smaller_ws, pool.extra_workspaces)
        self.assertIs(bindings_s0[1].bucket.shared_workspace, shared_ws)
        self.assertIs(bindings_s0[2].bucket.shared_workspace, shared_ws)

        # Within each session, (4, 8, 2) slice the exact same aligned contiguous provisional backing pools.
        base_conv_ptr = bindings_s0[0].prov_conv.data_ptr()
        base_rec_ptr = bindings_s0[0].prov_rec.data_ptr()
        self.assertNotEqual(bindings_s0[0].prov_conv.data_ptr(), bindings_s1[0].prov_conv.data_ptr())
        for rows, b in zip((4, 8, 2), bindings_s0):
            self.assertEqual(tuple(b.prov_conv.shape), (rows, 3, 384))
            self.assertEqual(tuple(b.prov_rec.shape), (rows, 1, 128, 128))
            self.assertEqual(b.prov_conv.data_ptr(), base_conv_ptr)
            self.assertEqual(b.prov_rec.data_ptr(), base_rec_ptr)
            self.assertTrue(b.prov_conv.is_contiguous() and b.prov_rec.is_contiguous())
            self.assertEqual(b.prov_conv.data_ptr() % 512, 0)
            self.assertEqual(b.prov_rec.data_ptr() % 512, 0)

        # Calling with capturing=True on matching capture_stream MUST use
        # prepared runner (allow_dynamic_stream_op=True).
        calls = {"op": 0, "runner": 0}
        b2 = bindings_s0[-1]
        for sidx in self.module.STATUS_OUTPUT_INDICES:
            b2.outputs[sidx].zero_()
        b2.outputs[37].fill_(1.0)
        b2.outputs[15].fill_(1.0)
        b2.outputs[17][:, :4].fill_(0.5)
        b2.outputs[18][:, :16].fill_(0.25)

        def fail_op(*a):
            calls["op"] += 1
            return a[1]

        s0._op = fail_op
        orig_run = b2.runner.run
        b2.runner.run = lambda sync=False: (calls.__setitem__("runner", calls["runner"] + 1) or orig_run(sync=sync))
        fake_npu_cap = SimpleNamespace(
            current_stream=lambda dev: capture_stream,
            is_current_stream_capturing=lambda: True,
        )
        with patch.object(torch, "npu", fake_npu_cap, create=True):
            s0.forward_layer_graph(
                binding=b2,
                hidden_states=torch.ones(2, 4096, dtype=torch.bfloat16),
                residual=None,
                post=None,
                comb=None,
                conv_state=torch.zeros(4, 3, 384, dtype=torch.bfloat16),
                recurrent_state=torch.zeros(4, 1, 128, 128, dtype=torch.float32),
                conv_slots_i64=torch.tensor([0, 1], dtype=torch.int64),
                rec_slots_i64=torch.tensor([0, 1], dtype=torch.int64),
                is_first_layer=True,
                tokens_per_req=1,
            )
        self.assertEqual(calls["op"], 0)
        self.assertEqual(calls["runner"], 1)

    def test_control_scratch_allocated_in_inference_mode_closes_cleanly_outside(self):
        pool = self.module.SharedStepBufferPool("cpu", max_cached_geometries=4, control_device="cpu")
        stream = SimpleNamespace(npu_stream=909, synchronize=lambda: None)
        fake_npu = SimpleNamespace(
            current_stream=lambda dev: stream,
            is_current_stream_capturing=lambda: False,
        )
        with patch.object(torch, "npu", fake_npu, create=True):
            with torch.inference_mode():
                agree = pool.get_agree_scratch()
                preflight = pool.get_preflight_scratch()
                contract = pool.get_step_contract_scratch()
                self.assertFalse(agree.is_inference())
                self.assertFalse(preflight.is_inference())
                self.assertFalse(contract.is_inference())
                sess = self._make_session(
                    pool, 0, 0, lambda inp, out, *r: _FakePreparedHandle(inp, out, None, lambda i, o: None)
                )
                sess.ensure_geometry(4, stream)

            self.assertFalse(torch.is_inference_mode_enabled())
            with patch.object(torch.distributed, "all_reduce", side_effect=lambda *a, **k: None):
                sess.close()
            self.assertTrue(sess._closed)

    def test_status_slab_alignment_single_check_and_overflow_fallback(self):
        pool = self.module.SharedStepBufferPool("cpu", max_cached_geometries=4)
        stream = SimpleNamespace(npu_stream=910, synchronize=lambda: None)
        fake_npu = SimpleNamespace(
            current_stream=lambda dev: stream,
            is_current_stream_capturing=lambda: False,
        )

        def make_run_op():
            return lambda *a: (
                [o.zero_() if idx in self.module.STATUS_OUTPUT_INDICES else o.fill_(1.0) for idx, o in enumerate(a[1])]
                and a[1]
            )

        s0 = self._make_session(pool, 0, 0, None, op=make_run_op())
        s1 = self._make_session(pool, 1, 1, None, op=make_run_op())
        with (
            patch.object(torch, "npu", fake_npu, create=True),
            patch.object(torch.distributed, "all_reduce", side_effect=lambda *a, **k: None),
        ):
            b0 = s0.ensure_geometry(4, stream)
            b1 = s1.ensure_geometry(4, stream)
            self.assertIsNotNone(b0.status_slab_slice)
            self.assertIsNotNone(b1.status_slab_slice)
            self.assertIs(b0.status_slab_owner, b1.status_slab_owner)
            for b in (b0, b1):
                for sidx, buf in b.status_buffers.items():
                    self.assertEqual(buf.data_ptr() % 512, 0, msg=f"status {sidx} not 512B aligned")
                    self.assertTrue(buf.is_contiguous())
                    self.assertEqual(buf.dtype, torch.int32)
            slab_view = self.module._contiguous_status_slab_view(
                [b0.status_slab_slice, b1.status_slab_slice],
                [b0.status_slab_owner, b1.status_slab_owner],
            )
            self.assertIsNotNone(slab_view)
            self.assertEqual(int(slab_view.numel()), 2 * 768 * 4)

            # Registering a 3rd session after bucket allocation exceeds initial capacity -> overflow fallback works
            s2 = self._make_session(pool, 2, 2, None, op=make_run_op())
            b2 = s2.ensure_geometry(4, stream)
            self.assertIsNotNone(b2.status_slab_slice)
            self.assertIsNone(b2.status_slab_owner)
            self.assertIsNone(
                self.module._contiguous_status_slab_view(
                    [b0.status_slab_slice, b1.status_slab_slice, b2.status_slab_slice],
                    [b0.status_slab_owner, b1.status_slab_owner, b2.status_slab_owner],
                )
            )
            for b in (b0, b1, b2):
                for buf in b.status_buffers.values():
                    buf.zero_()

            c = torch.zeros(4, 3, 384, dtype=torch.bfloat16)
            r = torch.zeros(4, 1, 128, 128, dtype=torch.float32)
            slots = torch.tensor([0, 1, 2, 3], dtype=torch.int64)
            entries_2 = [
                self.module._PendingCommit(
                    session=s,
                    prov_conv=b.prov_conv,
                    prov_rec=b.prov_rec,
                    dst_conv=c,
                    dst_rec=r,
                    conv_slots=slots,
                    rec_slots=slots,
                    conv_writeback=None,
                    status_buffers=tuple(b.status_buffers.values()),
                    status_slab_slice=b.status_slab_slice,
                    status_slab_owner=b.status_slab_owner,
                )
                for s, b in ((s0, b0), (s1, b1))
            ]
            # Inject nonzero error on layer 1 index 49 -> single-slab finalize_entries detects and raises
            b1.status_buffers[49][2, 7] = 1
            with self.assertRaises(self.module.MegaKernelCollectiveError):
                pool.finalize_entries(entries_2, "cpu", SimpleNamespace())
            pool._tx_failed = False
            s0._failed = False
            s1._failed = False
            b1.status_buffers[49].zero_()

            # Overflow entries (s0, s1, s2) fall back cleanly without crashing and still validate index 41
            entries_3 = entries_2 + [
                self.module._PendingCommit(
                    session=s2,
                    prov_conv=b2.prov_conv,
                    prov_rec=b2.prov_rec,
                    dst_conv=c,
                    dst_rec=r,
                    conv_slots=slots,
                    rec_slots=slots,
                    conv_writeback=None,
                    status_buffers=tuple(b2.status_buffers.values()),
                    status_slab_slice=b2.status_slab_slice,
                    status_slab_owner=b2.status_slab_owner,
                )
            ]
            pool.finalize_entries(entries_3, "cpu", SimpleNamespace())
            b2.status_buffers[41][0, 0] = -1
            with self.assertRaises(self.module.MegaKernelCollectiveError):
                pool.finalize_entries(entries_3, "cpu", SimpleNamespace())

    def test_row_contiguous_strided_dispatch_and_state_index_validation(self):
        # 1. Pure-Python _is_row_contiguous_strided checks
        self.assertTrue(self.module._is_row_contiguous_strided(torch.empty((8, 3, 384), dtype=torch.bfloat16)))
        padded_rec = torch.empty((8, 163840), dtype=torch.float32)[:, :131072].view(8, 8, 128, 128)
        self.assertTrue(self.module._is_row_contiguous_strided(padded_rec))
        sliced_conv = torch.empty((8, 5, 384), dtype=torch.bfloat16)[:, :3, :]
        self.assertTrue(self.module._is_row_contiguous_strided(sliced_conv))
        dim_first = torch.empty((8, 384, 3), dtype=torch.bfloat16).transpose(-1, -2)
        self.assertFalse(self.module._is_row_contiguous_strided(dim_first))
        overlap = torch.as_strided(torch.zeros(20), (4, 8), (4, 1))
        self.assertFalse(self.module._is_row_contiguous_strided(overlap))

        # 2. _dispatch_batched_scatter_group routes 1-item to scatter_ssm_states_ and N-item to batched_scatter_states_
        pool = self.module.SharedStepBufferPool("cpu", max_cached_geometries=4)
        single_calls = []
        batched_calls = []
        triton_ops = (
            lambda *a: None,
            lambda dst, slots, src: single_calls.append((dst, slots, src)),
            lambda dst_ref, da, sa, sla, ds, ss, sls, active_rows, row_size: batched_calls.append(
                (dst_ref, len(da), active_rows, row_size, da.clone(), ds.clone())
            ),
        )
        d0 = torch.zeros((8, 3, 384), dtype=torch.bfloat16)
        d1 = torch.zeros((8, 3, 384), dtype=torch.bfloat16)
        s0 = torch.ones((4, 3, 384), dtype=torch.bfloat16)
        s1 = torch.ones((4, 3, 384), dtype=torch.bfloat16)
        slots = torch.tensor([0, 2, 4, 6], dtype=torch.int64)
        pool._dispatch_batched_scatter_group([(d0, s0, slots)], 4, 3 * 384, triton_ops)
        self.assertEqual(len(single_calls), 1)
        self.assertEqual(len(batched_calls), 0)
        pool._dispatch_batched_scatter_group([(d0, s0, slots), (d1, s1, slots)], 4, 3 * 384, triton_ops)
        self.assertEqual(len(batched_calls), 1)
        self.assertEqual(batched_calls[0][1], 2)
        self.assertEqual(len(pool._batched_commit_tables), 1)
        # Re-dispatching reuses cached address/stride table without adding another entry
        pool._dispatch_batched_scatter_group([(d0, s0, slots), (d1, s1, slots)], 4, 3 * 384, triton_ops)
        self.assertEqual(len(batched_calls), 2)
        self.assertEqual(len(pool._batched_commit_tables), 1)
        # Duplicate dst pointer splits safely into separate rounds
        pool._dispatch_batched_scatter_group([(d0, s0, slots), (d0, s1, slots)], 4, 3 * 384, triton_ops)
        self.assertEqual(len(single_calls), 3)

        # 3. state_index validation helpers (loaded with stubbed vllm.triton_utils)
        state_index_path = Path(__file__).resolve().parents[3] / "vllm_ascend/ops/triton/mamba/state_index.py"
        vllm_stub = ModuleType("vllm")
        triton_utils_stub = ModuleType("vllm.triton_utils")
        triton_utils_stub.triton = SimpleNamespace(
            jit=lambda fn: fn, next_power_of_2=lambda n: 1 << (n - 1).bit_length(), cdiv=lambda a, b: (a + b - 1) // b
        )
        triton_utils_stub.tl = SimpleNamespace(int64="int64", constexpr="constexpr")
        spec = importlib.util.spec_from_file_location("test_state_index_mod", state_index_path)
        assert spec is not None and spec.loader is not None
        si_mod = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, {"vllm": vllm_stub, "vllm.triton_utils": triton_utils_stub}):
            spec.loader.exec_module(si_mod)
        self.assertEqual(si_mod.STATE_IO_BLOCK_SIZE, 1024)
        self.assertEqual(si_mod._select_block_size(8 * 128 * 128, 4), 4096)
        self.assertEqual(si_mod._select_block_size(3 * 3072, 2), 8192)
        with self.assertRaisesRegex(ValueError, "contiguous"):
            si_mod._validate_gather_out_inputs(
                torch.zeros((4, 3, 384), dtype=torch.bfloat16),
                torch.tensor([0, 1], dtype=torch.int64),
                torch.zeros((2, 384, 3), dtype=torch.bfloat16).transpose(-1, -2),
            )
        with self.assertRaisesRegex(ValueError, "active_rows"):
            bad = torch.zeros(1, dtype=torch.int64)
            si_mod.batched_scatter_states_(d0, bad, bad, bad, bad, bad, bad, active_rows=-1, row_size=3 * 384)

    def test_static_compact_mhc_exit_binding_cache_key_and_prepared_runner(self):
        """Verify Patch L static compact_mhc_exit binding, cache key separation, and _PreparedCppRunner dispatch."""
        pool = self.module.SharedStepBufferPool("cpu", max_cached_geometries=8, reuse_output_banks_across_buckets=True)
        stream = SimpleNamespace(npu_stream=955, synchronize=lambda: None)
        fake_npu = SimpleNamespace(current_stream=lambda dev: stream, is_current_stream_capturing=lambda: True)
        prepared_handles: list[_FakePreparedHandle] = []

        def fake_prepare(inputs, outputs, *rest):
            def run_cb(in_list, out_list):
                del in_list
                for sidx in self.module.STATUS_OUTPUT_INDICES:
                    out_list[sidx].zero_()
                out_list[37].fill_(3.25)
                out_list[15].fill_(2.5)
                out_list[17].fill_(0.75)
                out_list[18].fill_(0.125)

            handle = _FakePreparedHandle(inputs, outputs, None, run_cb)
            prepared_handles.append(handle)
            return handle

        op_calls = 0

        def forbid_op(*args):
            nonlocal op_calls
            op_calls += 1
            raise AssertionError("dynamic self._op bypass is forbidden for static compact_mhc_exit")

        sess = self._make_session(
            pool,
            2,
            0,
            fake_prepare,
            config=self._make_config(repeatable_executor=True, compact_mhc_exit_static=True),
            op=forbid_op,
        )
        prev_sess = self._make_session(pool, 1, 1, fake_prepare, op=forbid_op)

        with patch.object(torch, "npu", fake_npu, create=True):
            # 1. rows > 1: non-compact vs compact_mhc_exit bindings never alias and pin bank.compact_post/comb.
            b_std = sess.ensure_geometry(8, stream, compact_mhc_exit=False)
            b_cmp = sess.ensure_geometry(8, stream, compact_mhc_exit=True)
            self.assertIsNot(b_std, b_cmp)
            self.assertNotEqual(b_std.key, b_cmp.key)
            self.assertFalse(b_std.compact_mhc_exit)
            self.assertTrue(b_cmp.compact_mhc_exit)
            self.assertEqual(tuple(b_std.outputs[17].shape), (8, 128))
            self.assertEqual(tuple(b_std.outputs[18].shape), (8, 128))
            self.assertEqual(tuple(b_cmp.outputs[17].shape), (8, 4))
            self.assertEqual(tuple(b_cmp.outputs[18].shape), (8, 16))
            self.assertEqual(b_cmp.outputs[17].data_ptr(), b_cmp.bank.compact_post.data_ptr())
            self.assertEqual(b_cmp.outputs[18].data_ptr(), b_cmp.bank.compact_comb.data_ptr())
            self.assertEqual(b_cmp.outputs[17].data_ptr() % 512, 0)
            self.assertEqual(b_cmp.outputs[18].data_ptr() % 512, 0)
            self.assertIsInstance(b_cmp.runner, self.module._PreparedCppRunner)
            # Cache hit preserves separation without re-preparing.
            n_before = len(prepared_handles)
            self.assertIs(sess.ensure_geometry(8, stream, compact_mhc_exit=False), b_std)
            self.assertIs(sess.ensure_geometry(8, stream, compact_mhc_exit=True), b_cmp)
            self.assertEqual(len(prepared_handles), n_before)

            # 2. Direct live SSM + direct_prev_bank also separates compact vs non-compact keys.
            prev_bank = prev_sess.ensure_geometry(8, stream).bank
            live_conv = self.module.aligned_empty((16, 3, 384), torch.bfloat16, "cpu")
            live_rec = self.module.aligned_empty((16, 1, 128, 128), torch.float32, "cpu")
            state_idx = self.module.aligned_empty((8, 2), torch.int32, "cpu")
            b_dir_std = sess.ensure_geometry(
                8,
                stream,
                live_conv_state=live_conv,
                live_recurrent_state=live_rec,
                state_indices=state_idx,
                direct_prev_bank=prev_bank,
                compact_mhc_exit=False,
            )
            b_dir_cmp = sess.ensure_geometry(
                8,
                stream,
                live_conv_state=live_conv,
                live_recurrent_state=live_rec,
                state_indices=state_idx,
                direct_prev_bank=prev_bank,
                compact_mhc_exit=True,
            )
            self.assertIsNot(b_dir_std, b_dir_cmp)
            self.assertNotEqual(b_dir_std.key, b_dir_cmp.key)
            self.assertTrue(b_dir_cmp.compact_mhc_exit)
            self.assertEqual(tuple(b_dir_cmp.outputs[17].shape), (8, 4))
            self.assertEqual(tuple(b_dir_cmp.outputs[18].shape), (8, 16))

            # 3. forward_layer_graph dispatches via _PreparedCppRunner (0 self._op, 0 non_status[17..18] copies).
            b_cmp.bank.non_status[17].fill_(-999.0)
            b_cmp.bank.non_status[18].fill_(-999.0)
            conv = torch.zeros((16, 3, 384), dtype=torch.bfloat16)
            rec = torch.zeros((16, 1, 128, 128), dtype=torch.float32)
            slots = torch.arange(8, dtype=torch.int64)
            out_h, out_r, out_p, out_c = sess.forward_layer_graph(
                binding=b_cmp,
                hidden_states=torch.ones((8, 4096), dtype=torch.bfloat16),
                residual=torch.ones((8, 4, 4096), dtype=torch.bfloat16),
                post=torch.ones((8, 4, 1), dtype=torch.float32),
                comb=torch.ones((8, 4, 4), dtype=torch.float32),
                conv_state=conv,
                recurrent_state=rec,
                conv_slots_i64=slots,
                rec_slots_i64=slots,
                is_first_layer=False,
                skip_output_compact=False,
                compact_mhc_exit=True,
            )
            self.assertEqual(op_calls, 0)
            self.assertEqual(b_cmp.runner._handle.run_calls, 1)
            self.assertEqual(out_p.data_ptr(), b_cmp.bank.compact_post.data_ptr())
            self.assertEqual(out_c.data_ptr(), b_cmp.bank.compact_comb.data_ptr())
            self.assertEqual(tuple(out_p.shape), (8, 4, 1))
            self.assertEqual(tuple(out_c.shape), (8, 4, 4))
            self.assertTrue(out_p.is_contiguous() and out_c.is_contiguous())
            self.assertTrue(torch.all(out_p == 0.75) and torch.all(out_c == 0.125))
            self.assertTrue(torch.all(out_h == 3.25) and torch.all(out_r == 2.5))
            self.assertTrue(torch.all(b_cmp.bank.non_status[17] == -999.0))
            self.assertTrue(torch.all(b_cmp.bank.non_status[18] == -999.0))

            # 4. rows == 1 keeps standard (1, 128) outputs (compact_post already aliases row 0).
            b_r1_req = sess.ensure_geometry(1, stream, compact_mhc_exit=True)
            b_r1_std = sess.ensure_geometry(1, stream, compact_mhc_exit=False)
            self.assertIs(b_r1_req, b_r1_std)
            self.assertFalse(b_r1_req.compact_mhc_exit)
            self.assertEqual(tuple(b_r1_req.outputs[17].shape), (1, 128))
            self.assertEqual(tuple(b_r1_req.outputs[18].shape), (1, 128))

            # 5. Reuse across buckets (rows=16 -> rows=8) shares aligned compact_post/comb backing (0 extra HBM).
            pool2 = self.module.SharedStepBufferPool(
                "cpu", max_cached_geometries=8, reuse_output_banks_across_buckets=True
            )
            sess_reuse = self._make_session(pool2, 2, 0, fake_prepare, op=forbid_op)
            b16 = sess_reuse.ensure_geometry(16, stream, compact_mhc_exit=True)
            b8 = sess_reuse.ensure_geometry(8, stream, compact_mhc_exit=True)
            self.assertEqual(b8.outputs[17].data_ptr(), b16.outputs[17].data_ptr())
            self.assertEqual(b8.outputs[18].data_ptr(), b16.outputs[18].data_ptr())

            # 6. native_shared=False (TP=1 stage-25) stays non-compact because C++ tiling omits v6FormatFlags.
            abi_s25 = self.module.ReviewedAbi(
                self.header_sha, "stage25-tp1-ep-padding-bf16-w8a8-v2", 64, 512, True, True, 50
            )
            sess_tp1 = self._make_session(
                pool2,
                3,
                1,
                fake_prepare,
                config=self._make_config(reviewed_abi=abi_s25, native_shared=False, shared_tp_sharded=False),
                op=forbid_op,
            )
            b_tp1 = sess_tp1.ensure_geometry(8, stream, compact_mhc_exit=True)
            self.assertFalse(b_tp1.compact_mhc_exit)
            self.assertEqual(tuple(b_tp1.outputs[17].shape), (8, 128))
            self.assertEqual(tuple(b_tp1.outputs[18].shape), (8, 128))


if __name__ == "__main__":
    unittest.main()
