# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
from _glm5next_mega_kernel_helpers import load_megakernel_modules  # noqa: E402

_MODS = load_megakernel_modules(("mega_kernel_abi", "mega_kernel_weights"))
abi = _MODS["mega_kernel_abi"]
module = _MODS["mega_kernel_weights"]


class WeightTests(unittest.TestCase):
    def test_default_expert_placement_is_legacy_floor_partition(self):
        for total, world in ((256, 8), (288, 16), (257, 4)):
            for rank in range(world):
                lo, hi = rank * total // world, (rank + 1) * total // world
                expected = (lo, hi, [e - lo if lo <= e < hi else -1 for e in range(total)])
                self.assertEqual(module._expert_placement(rank, world, total), expected)
                self.assertEqual(module._expert_placement(rank, world, total, expert_interleave=False), expected)

    def test_interleave_loader_and_dispatch_are_inverses(self):
        for total in (256, 288, 259):
            for world in (2, 4, 8, 16):
                physical_order = [e for r in range(world) for e in range(r, total, world)]
                observed = []
                for rank in range(world):
                    loader_map = torch.full((total,), -1, dtype=torch.int32)
                    expert = torch.nn.Module()
                    expert.register_buffer("ascend_expert_map", loader_map)
                    moe = SimpleNamespace(
                        experts=SimpleNamespace(routed_experts=expert),
                        enable_eplb=False,
                        n_redundant_experts=0,
                        n_routed_experts=total,
                        ep_rank=rank,
                        ep_size=world,
                    )
                    module.configure_expert_interleave(moe)
                    lo, hi = moe.physical_expert_start, moe.physical_expert_end
                    self.assertEqual(lo, len(observed))
                    self.assertEqual(hi - lo, len(range(rank, total, world)))
                    self.assertEqual(
                        expert.dispatch_expert_map[expert.expert_dispatch_ids].tolist(), loader_map.tolist()
                    )
                    for e, slot in enumerate(loader_map.tolist()):
                        self.assertEqual(slot, e // world if e % world == rank else -1)
                        if slot >= 0:
                            self.assertEqual(expert.expert_dispatch_ids[e], lo + slot)
                            self.assertEqual(physical_order[lo + slot], e)
                            observed.append(e)
                self.assertEqual(observed, physical_order)

    def test_native_expert_shares_storage_shape_stride_and_values(self):
        for dtype in (torch.int8, torch.bfloat16):
            for shape in ((2, 4, 4), (2, 3, 4)):
                with self.subTest(dtype=dtype, shape=shape):
                    native = torch.arange(torch.tensor(shape).prod().item()).reshape(shape).to(dtype)
                    layer = SimpleNamespace(weight=native)
                    view = module._native_expert_weight(layer, "weight", shape, dtype)
                    self.assertEqual(view.data_ptr(), native.data_ptr())
                    self.assertEqual(view.untyped_storage().data_ptr(), native.untyped_storage().data_ptr())
                    self.assertEqual(tuple(view.shape), shape)
                    self.assertEqual(tuple(view.stride()), tuple(native.stride()))
                    self.assertTrue(torch.equal(view, native))
                    physical = module._validate_native_expert(view)
                    self.assertEqual(physical.data_ptr(), native.data_ptr())
                    self.assertTrue(physical.is_contiguous())
                    # The source used by prefill still has the original layout.
                    self.assertTrue(native.is_contiguous())
                    self.assertEqual(tuple(native.shape), shape)

    def test_native_expert_rejects_noncontiguous_and_wrong_contract(self):
        native = torch.arange(24, dtype=torch.int8).reshape(2, 3, 4)
        with self.assertRaisesRegex(module.WeightContractError, "contiguous"):
            module._native_expert_weight(
                SimpleNamespace(weight=native.transpose(1, 2)), "weight", (2, 4, 3), torch.int8
            )
        with self.assertRaisesRegex(module.WeightContractError, "expected"):
            module._native_expert_weight(SimpleNamespace(weight=native), "weight", native.shape, torch.bfloat16)
        with self.assertRaisesRegex(module.WeightContractError, "contiguous"):
            module._validate_native_expert(native.transpose(1, 2))
        with self.assertRaisesRegex(module.WeightContractError, "contiguous"):
            module._validate_native_expert(native[:, :, ::2])

    def test_nz_pair_is_borrowed_with_native_shape_and_no_copy(self):
        # Mock only the format query: physical NZ storage is validated by the
        # Torch C++ entry and needs real NPU tests, not these CPU tensors.
        for dtype in (torch.int8, torch.bfloat16):
            up = torch.arange(32, dtype=dtype).reshape(2, 4, 4)
            down = torch.arange(24, dtype=dtype).reshape(2, 3, 4)
            expert = SimpleNamespace(w13_weight=up, w2_weight=down)
            copy = unittest.mock.Mock(side_effect=AssertionError("must not copy expert weight"))
            with patch.object(module, "_expert_format", return_value=29):
                mapped_up, mapped_down = module._expert_weight_pair(expert, up.shape, down.shape, dtype)
                self.assertEqual(mapped_up.data_ptr(), up.data_ptr())
                self.assertEqual(mapped_down.data_ptr(), down.data_ptr())
                self.assertEqual(tuple(mapped_down.shape), tuple(down.shape))
                self.assertEqual(tuple(mapped_down.stride()), tuple(down.stride()))
                self.assertIs(module._validate_native_expert(mapped_down), mapped_down)
                mapped = module._reuse_or_align_weights(
                    {"batch_expert_weight": mapped_up, "batch_expert_down_weight": mapped_down},
                    "cpu",
                    lambda value, device, **kwargs: None,
                    copy,
                )
            self.assertEqual(mapped["batch_expert_weight"].data_ptr(), up.data_ptr())
            self.assertEqual(mapped["batch_expert_down_weight"].data_ptr(), down.data_ptr())
            copy.assert_not_called()

    def test_expert_pair_rejects_mixed_formats_and_unsupported_nz_dtype(self):
        up = torch.zeros((2, 4, 4), dtype=torch.int8)
        down = torch.zeros((2, 3, 4), dtype=torch.int8)
        expert = SimpleNamespace(w13_weight=up, w2_weight=down)
        with (
            patch.object(
                module, "_expert_format", side_effect=lambda value: 29 if value.data_ptr() == up.data_ptr() else 2
            ),
            self.assertRaisesRegex(module.WeightContractError, "both be ND or both be"),
        ):
            module._expert_weight_pair(expert, up.shape, down.shape, torch.int8)
        invalid = torch.zeros((2, 3, 4), dtype=torch.float32)
        with (
            patch.object(module, "_expert_format", return_value=29),
            self.assertRaisesRegex(module.WeightContractError, "unsupported expert storage format"),
        ):
            module._native_expert_weight(SimpleNamespace(weight=invalid), "weight", invalid.shape, torch.float32)
        with (
            patch.object(module, "_expert_format", return_value=30),
            self.assertRaisesRegex(module.WeightContractError, "unsupported expert storage format"),
        ):
            module._native_expert_weight(SimpleNamespace(weight=down), "weight", down.shape, torch.int8)

    def test_bootstrap_reuses_expert_storage_or_rejects_it_without_copy(self):
        source = torch.arange(24, dtype=torch.int8).reshape(2, 3, 4)
        view = module._native_expert_weight(SimpleNamespace(weight=source), "weight", source.shape, source.dtype)
        copy = unittest.mock.Mock(side_effect=AssertionError("must not copy expert weight"))
        checked = []

        def check(value, device, *, allow_expert_view=False):
            self.assertEqual(device, "cpu")
            self.assertTrue(allow_expert_view)
            self.assertTrue(value.is_contiguous())
            self.assertEqual(tuple(value.shape), (2, 3, 4))
            checked.append(value.data_ptr())

        mapped = module._reuse_or_align_weights({"batch_expert_weight": view}, "cpu", check, copy)
        self.assertIs(mapped["batch_expert_weight"], view)
        self.assertEqual(checked, [source.data_ptr()])
        copy.assert_not_called()

        def reject(value, device, *, allow_expert_view=False):
            raise ValueError("insufficient alignment")

        with self.assertRaisesRegex(ValueError, "insufficient alignment"):
            module._reuse_or_align_weights({"batch_expert_weight": view}, "cpu", reject, copy)
        copy.assert_not_called()

        with self.assertRaisesRegex(ValueError, "overlaps"):
            module._reuse_or_align_weights(
                {"batch_expert_weight": view, "batch_expert_down_weight": view}, "cpu", check, copy
            )
        copy.assert_not_called()

    def test_dynamic_projection_matches_postload_layout_and_scale(self):
        scheme_type = type(
            "AscendW8A8DynamicLinearMethod",
            (),
            {
                "__module__": "vllm_ascend.quantization.methods.w8a8.w8a8_dynamic",
                "act_quant_type": torch.int8,
            },
        )
        layer = SimpleNamespace(
            weight=torch.arange(12, dtype=torch.int8).reshape(3, 4),
            bias=None,
            quant_method=SimpleNamespace(quant_method=scheme_type()),
            weight_scale=torch.tensor([0.5, 0.25, 1.0, 2.0], dtype=torch.bfloat16),
            weight_offset=torch.ones(4),
        )
        weights, scale = module._projection_pair(layer, 4, 3, allow_nz=False, projection=True)
        self.assertEqual(tuple(weights.shape), (4, 3))
        self.assertEqual(int(weights[1, 2]), 9)
        self.assertEqual(scale.dtype, torch.bfloat16)
        # The pinned vLLM W8A8_DYNAMIC forward does not use weight_offset.
        # This checks parity with that code, not asymmetric quantization support.
        self.assertTrue(module._w8a8_code_is_verified())
        layer.weight_scale = torch.tensor([0.1, 0.25, 1.0, 2.0], dtype=torch.float32)
        with self.assertRaises(module.WeightContractError):
            module._projection_pair(layer, 4, 3, allow_nz=False, projection=True)

    def test_bf16_and_unknown_int8(self):
        layer = SimpleNamespace(weight=torch.ones(4, 3, dtype=torch.bfloat16), bias=None)
        weight, scale = module._projection_pair(layer, 4, 3, allow_nz=False)
        self.assertEqual(tuple(weight.shape), (4, 3))
        self.assertIsNone(scale)
        layer.weight = torch.ones(3, 4, dtype=torch.int8)
        with self.assertRaises(module.WeightContractError):
            module._projection_pair(layer, 4, 3, allow_nz=False)

    def test_allow_nz_conversion_and_native_fractal_nz_expert_borrowing(self):
        class _FakeNpuTensor(torch.Tensor):
            @property
            def device(self):
                return SimpleNamespace(type="npu")

        nz_tensor = torch.ones(4, 3, dtype=torch.bfloat16).as_subclass(_FakeNpuTensor)
        nd_tensor = torch.ones(4, 3, dtype=torch.bfloat16).as_subclass(_FakeNpuTensor)
        still_nz = torch.ones(4, 3, dtype=torch.bfloat16).as_subclass(_FakeNpuTensor)
        formats = {id(nz_tensor): 29, id(nd_tensor): 2, id(still_nz): 29}

        cast_calls = []

        def _fake_cast(t, fmt):
            cast_calls.append(id(t))
            return nd_tensor if fmt == 2 else still_nz

        fake_torch_npu = SimpleNamespace(
            get_npu_format=lambda t: formats.get(id(t), 2),
            npu_format_cast=_fake_cast,
        )
        with patch.dict(sys.modules, {"torch_npu": fake_torch_npu}):
            with self.assertRaisesRegex(module.WeightContractError, "internal NPU format 29"):
                module._nd(nz_tensor, "norm_weight", allow_nz=False)
            converted = module._nd(nz_tensor, "norm_weight", allow_nz=True)
            self.assertIs(converted, nd_tensor)
            self.assertEqual(cast_calls, [id(nz_tensor)])

            # Native FRACTAL_NZ routed-expert bank is borrowed zero-copy without npu_format_cast.
            expert_nz = torch.ones(2, 4, 4, dtype=torch.int8).as_subclass(_FakeNpuTensor)
            formats[id(expert_nz)] = 29
            borrowed = module._native_expert_weight(
                SimpleNamespace(w13_weight=expert_nz), "w13_weight", (2, 4, 4), torch.int8
            )
            self.assertEqual(borrowed.data_ptr(), expert_nz.data_ptr())
            self.assertEqual(cast_calls, [id(nz_tensor)])

        # Post-cast verification rejects a tensor that remains non-ND.
        broken_torch_npu = SimpleNamespace(
            get_npu_format=lambda t: 29,
            npu_format_cast=lambda t, fmt: still_nz,
        )
        with (
            patch.dict(sys.modules, {"torch_npu": broken_torch_npu}),
            self.assertRaisesRegex(module.WeightContractError, "conversion to ND failed"),
        ):
            module._nd(nz_tensor, "norm_weight", allow_nz=True)


class MegaKernelAbiTest(unittest.TestCase):
    def test_ordered_contract_has_expected_boundaries(self):
        expected_inputs = [
            "x",
            "hc_fn",
            "hc_scale",
            "hc_base",
            "post_h_res",
            "post_h_out",
            "post_h_post",
            "norm_weight",
            "projection_weight",
            "conv_weight",
            "conv_state",
            "raw_gate",
            "recurrent_state",
            "cu_seqlens",
            "state_indices",
            "a_log",
            "dt_bias",
            "g_b_weight",
            "o_norm_weight",
            "o_weight",
            "f_b_weight",
            "ffn_c0_diagnostic",
            "ffn_hc_fn",
            "ffn_hc_scale",
            "ffn_hc_base",
            "ffn_norm_weight",
            "router_weight",
            "router_bias",
            "expert_weight",
            "expert_channel_scale",
            "expert_down_weight",
            "expert_down_channel_scale",
            "top8_rows",
            "top8_expert_ids",
            "top8_permutation",
            "batch_expert_weight",
            "batch_expert_channel_scale",
            "batch_expert_down_weight",
            "batch_expert_down_channel_scale",
            "o_quant_weight",
            "o_quant_channel_scale",
            "in_projection_scale",
            "g_projection_scale",
            "o_projection_scale",
            "f_projection_scale",
        ]
        expected_attrs = [
            "hc_mult",
            "hc_sinkhorn_iters",
            "hc_eps",
            "norm_eps",
            "layer_rms_eps",
            "stage_limit",
            "conv_slot",
            "lower_bound",
            "output_norm_eps",
            "ffn_hc_eps",
            "ffn_norm_eps",
            "ffn_layer_rms_eps",
            "mhc_post_mult_value",
            "router_mode",
            "expert_id",
            "route_ordinal",
            "down_expert_id",
            "ep_world_size",
        ]
        self.assertEqual(abi.MC2_INPUT_NAMES, tuple(expected_inputs))
        self.assertEqual(abi.ATTR_NAMES, tuple(expected_attrs))

    def test_mla_mhc_outputs_and_mtp_placeholders(self):
        self.assertEqual(
            abi.mla_output_specs(3, enable_mhc=True)[2:4],
            (((3, 4, 1), torch.float32), ((3, 4, 4), torch.float32)),
        )
        self.assertEqual(abi.mla_output_specs(3, enable_mhc=False)[2:4], (((1,), torch.float32),) * 2)

    def test_allocations_have_alignment_and_tail(self):
        for dtype in (torch.bfloat16, torch.float32, torch.int32, torch.int8):
            with self.subTest(dtype=dtype):
                tensor = abi.aligned_empty((3, 7), dtype, "cpu")
                storage = tensor.untyped_storage()
                end = tensor.data_ptr() - storage.data_ptr() + tensor.numel() * tensor.element_size()
                self.assertEqual(tensor.data_ptr() % 512, 0)
                self.assertGreaterEqual(storage.nbytes() - end, 512)
                self.assertTrue(tensor.is_contiguous())

    def test_copy_does_not_alias_strided_source(self):
        source = torch.arange(24, dtype=torch.float32).reshape(4, 6)[:, ::2]
        copy = abi.aligned_copy(source)
        torch.testing.assert_close(copy, source)
        source.add_(1)
        self.assertFalse(torch.equal(copy, source))
        self.assertEqual(copy.data_ptr() % 512, 0)

    def test_empty_and_nonpositive_shapes_are_rejected(self):
        for shape in ((0,), (-1,), (True,)):
            with self.subTest(shape=shape), self.assertRaises(ValueError):
                abi.aligned_empty(shape, torch.float32, "cpu")

    def test_scalar_allocation_keeps_tail_and_can_be_copied(self):
        tensor = abi.aligned_copy(torch.tensor(3.0))
        self.assertEqual(tensor.shape, torch.Size([]))
        self.assertEqual(tensor.item(), 3.0)
        end = tensor.data_ptr() - tensor.untyped_storage().data_ptr() + tensor.element_size()
        self.assertGreaterEqual(tensor.untyped_storage().nbytes() - end, 512)

    def test_expert_partition_remainder_goes_to_first_ranks_only_when_interleaved(self):
        self.assertEqual(abi.expert_partition(0, 5), (0, 57))
        self.assertEqual(abi.expert_partition(0, 5, expert_interleave=True), (0, 58))
        self.assertEqual(abi.expert_partition(4, 5, expert_interleave=True), (231, 288))

    def test_expert_partition_dtype_and_native_layout(self):
        width, n = 64, 36
        for dtype in (torch.bfloat16, torch.int8):
            with self.subTest(dtype=dtype):
                make = lambda shape, typ: torch.empty(shape, dtype=typ, device="meta")
                values = {
                    "expert_weight": make((2 * width, 4096), dtype),
                    "expert_down_weight": make((4096, width), dtype),
                    "batch_expert_weight": make((n, 4096, 4096), dtype),
                    "batch_expert_down_weight": make((n, 2048, 4096), dtype),
                }
                if dtype == torch.int8:
                    values.update(
                        expert_channel_scale=make((2 * width,), torch.float32),
                        expert_down_channel_scale=make((4096,), torch.bfloat16),
                        batch_expert_channel_scale=make((n, 4096), torch.float32),
                        batch_expert_down_channel_scale=make((n, 4096), torch.bfloat16),
                    )
                abi.validate_expert_bank(values, 3, 8, "sharded", shared_width=width)
                values["batch_expert_down_weight"] = make((n, 4096, 2048), dtype)
                abi.validate_expert_bank(values, 3, 8, "sharded", shared_width=width)
                values["batch_expert_down_weight"] = make((n - 1, 4096, 2048), dtype)
                with self.assertRaisesRegex(ValueError, "expert tensor"):
                    abi.validate_expert_bank(values, 3, 8, "sharded", shared_width=width)

    def test_expert_format_and_scale_contracts(self):
        n, width = 36, 64
        make = lambda shape, dtype: torch.empty(shape, dtype=dtype, device="meta")
        values = {
            "expert_weight": make((2 * width, 4096), torch.int8),
            "expert_down_weight": make((4096, width), torch.int8),
            "batch_expert_weight": make((n, 4096, 4096), torch.int8),
            "batch_expert_down_weight": make((n, 2048, 4096), torch.int8),
            "expert_channel_scale": make((2 * width,), torch.float32),
            "expert_down_channel_scale": make((4096,), torch.bfloat16),
            "batch_expert_channel_scale": make((n, 4096), torch.float32),
            "batch_expert_down_channel_scale": make((n, 4096), torch.bfloat16),
        }
        with patch.object(abi, "_is_nz", side_effect=[True, False]), self.assertRaisesRegex(ValueError, "paired"):
            abi.validate_expert_bank(values, 0, 8, "sharded", shared_width=width)
        values["batch_expert_down_channel_scale"] = make((n, 4096), torch.float32)
        with self.assertRaisesRegex(ValueError, "same BF16 or FP32"):
            abi.validate_expert_bank(values, 0, 8, "sharded", shared_width=width)

    def test_tensor_sha256_casts_fractal_nz_to_nd_before_cpu_copy(self):
        src = torch.arange(2 * 4 * 4, dtype=torch.int8).reshape(2, 4, 4)
        expected = abi.tensor_sha256([("w", src)])
        cast_calls = []

        def fake_cast(val, fmt):
            cast_calls.append((tuple(val.shape), fmt))
            return val.clone()

        fake_npu = SimpleNamespace(npu_format_cast=fake_cast)
        with (
            patch.object(abi, "is_fractal_nz", return_value=True),
            patch.dict(sys.modules, {"torch_npu": fake_npu}),
        ):
            actual = abi.tensor_sha256([("w", src)])
        self.assertEqual(actual, expected)
        self.assertEqual(cast_calls, [((2, 4, 4), 2)])


if __name__ == "__main__":
    unittest.main()
