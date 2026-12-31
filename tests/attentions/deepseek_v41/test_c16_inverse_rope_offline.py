# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""CPU routing and projection checks for FlashTp4Attention and H16 inverse RoPE."""

import unittest
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import torch
from aiter_stub import atom_under_stubs


class H16Routing(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        load = stack.enter_context(atom_under_stubs())
        self.attention = load("atom.models.deepseek_v41.attention")
        self.flash_tp4 = load("atom.models.deepseek_v41.flash_tp4")
        self.fp8 = load("atom.model_ops.attentions.deepseek_v41.fp8_attention")
        self.a8w4 = load("atom.model_ops.attentions.deepseek_v41.a8w4_attention")
        self.mla = load("aiter.ops.mla_sparse_prefill")
        self.native = Mock()
        stack.enter_context(
            patch.multiple(
                self.fp8,
                _split=lambda planes, *args: planes,
                mla_sparse_prefill_v41=self.native,
            )
        )
        stack.enter_context(patch.object(self.attention, "join_stream", Mock()))
        self.layer = self.flash_tp4.FlashTp4Attention.__new__(
            self.flash_tp4.FlashTp4Attention
        )
        torch.nn.Module.__init__(self.layer)
        self.layer.heads = 16
        self.layer.head_dim = 512
        self.layer.groups = 2
        self.layer.o_rank = 1024
        self.layer._flat_wo_b = True
        self.layer._fused_a8w4 = False
        self.layer.softmax_scale = 512**-0.5
        self.layer.attn_sink = Mock()
        self.layer.spec = SimpleNamespace(layer_id=0, kv_owner=0)
        self.layer.index_stream = None
        self.layer.compress_stream = None
        self.layer.wo_a = SimpleNamespace(runs_bf16=False)
        self.layer._use_fused_attention = Mock(return_value=False)
        self.layer.project_qkv = Mock(return_value=(Mock(), Mock()))
        self.layer.qk_norm = Mock(return_value=(Mock(), None, Mock()))
        self.query = MagicMock()
        self.query.dtype = torch.bfloat16
        self.query.shape = torch.Size([1, 4, 16, 512])
        self.layer.wq_b = Mock(
            return_value=SimpleNamespace(unflatten=lambda *a: self.query)
        )
        self.out_fp8 = torch.zeros((4, 2, 4096), dtype=torch.float8_e4m3fn)
        self.out_scale = torch.full((4, 2, 128), 127, dtype=torch.uint8).view(
            torch.float8_e8m0fnu
        )
        self.layer._fused_output_buffers = Mock(
            return_value=(self.out_fp8, self.out_scale)
        )
        self.layer._fork_compress = Mock(return_value=False)
        self.layer._fork_select = Mock()
        self.layer._project_quantized_out = Mock(return_value="projected_fp8")
        self.layer._project_out = Mock(return_value="projected_bf16")

        self.cache = Mock(packed=True, kv_fp8=False, window_fp8=True)
        self.cache.main_view.return_value = ("csa", "cs")
        self.cache.ring_view.return_value = ("ring", "rs")
        self.cache.attention_indices.return_value = ("pi", "pp", "ei", "ep")
        self.cache.rope_positions.return_value = torch.arange(4, dtype=torch.int64)
        self.step = SimpleNamespace(requests=(1,), decode=False, query_tile=32)
        self.rope = SimpleNamespace(
            rope_dim=64,
            cos_cache=torch.ones((8, 32), dtype=torch.bfloat16),
            sin_cache=torch.ones((8, 32), dtype=torch.bfloat16),
        )
        q_val = torch.zeros((1, 4, 16, 512), dtype=torch.float8_e4m3fn)
        q_scl = torch.ones((1, 4, 16, 16), dtype=torch.uint8)
        self.prepared = (True, (q_val, q_scl), ("swa", "ss"), "win_kv")
        self.layer._prepare_attention = Mock(return_value=self.prepared)

    def test_subclass_only_overrides_narrow_hooks(self):
        """FlashTp4Attention reuses base forward, _project_out, and _project_quantized_out."""
        for shared in (
            "forward",
            "_project_out",
            "_project_quantized_out",
            "_a8w4_fusions",
        ):
            self.assertNotIn(shared, vars(self.flash_tp4.FlashTp4Attention))
        self.assertIn("_project_wo_b", vars(self.flash_tp4.FlashTp4Attention))
        self.assertIn("_attend_h16", vars(self.flash_tp4.FlashTp4Attention))

    def test_forward_gate(self):
        fused = Mock(return_value=True)
        with patch.object(self.mla, "try_mla_v41_h16_inv_rope", fused):
            self.assertEqual(
                self.layer.forward(Mock(), None, self.cache, self.step, self.rope),
                "projected_fp8",
            )
            self.assertEqual(fused.call_count, 1)

            self.layer._attend = Mock(return_value=self.query)
            for target, key, value in (
                (self.layer, "heads", 64),
                (self.layer, "groups", 1),
                (self.layer.wo_a, "runs_bf16", True),
                (self.cache, "packed", False),
                (self.query, "dtype", torch.float16),
                (
                    self.layer,
                    "_prepare_attention",
                    Mock(return_value=(False, None, None, None)),
                ),
            ):
                fused.reset_mock()
                with self.subTest(key=key), patch.object(target, key, value):
                    self.assertEqual(
                        self.layer.forward(
                            Mock(), None, self.cache, self.step, self.rope
                        ),
                        "projected_bf16",
                    )
                    fused.assert_not_called()

    def test_live_sources_and_ring_order(self):
        for decode in (True, False):
            events = []
            self.step.decode = decode
            self.step.attention_inputs = self.prepared
            self.cache.write_window.side_effect = lambda *args, events=events: (
                events.append("write")
            )
            fused = Mock(
                side_effect=lambda *a, events=events, **kw: (
                    events.append("read") or True
                )
            )
            with patch.object(self.mla, "try_mla_v41_h16_inv_rope", fused):
                self.layer._attend_h16_inverse(
                    self.query,
                    self.cache,
                    self.step,
                    None,
                    None,
                    self.rope,
                    self.out_fp8,
                    self.out_scale.view(torch.uint8),
                )
            self.assertEqual(events, ["write", "read"] if decode else ["read", "write"])
            self.assertIsNone(self.step.attention_inputs)
            args, kwargs = fused.call_args
            self.assertEqual(args[2:6], ("csa", "cs", "pi", "pp"))
            self.assertEqual(args[6:8], ("ring", "rs") if decode else ("swa", "ss"))
            self.assertEqual(args[8:10], ("ei", "ep"))
            self.assertIs(kwargs["x_fp8"], self.out_fp8)

    def test_decline_raises_without_silent_fallback(self):
        fused = Mock(return_value=False)
        self.step.attention_inputs = self.prepared
        with (
            patch.object(self.mla, "try_mla_v41_h16_inv_rope", fused),
            self.assertRaisesRegex(RuntimeError, "declined"),
        ):
            self.layer._attend_h16_inverse(
                self.query,
                self.cache,
                self.step,
                None,
                None,
                self.rope,
                self.out_fp8,
                self.out_scale.view(torch.uint8),
            )
        self.native.assert_not_called()

    def test_idle_step_zeros_mxfp8(self):
        self.step.requests = ()
        self.out_fp8.view(torch.uint8).fill_(9)
        self.out_scale.view(torch.uint8).fill_(3)
        self.layer._attend_h16_inverse(
            self.query,
            self.cache,
            self.step,
            None,
            None,
            self.rope,
            self.out_fp8,
            self.out_scale.view(torch.uint8),
        )
        self.assertEqual(int(self.out_fp8.view(torch.uint8).abs().max()), 0)
        self.assertTrue((self.out_scale.view(torch.uint8) == 127).all())

    def test_flat_wo_b_requires_hidden_5120_and_tp4(self):
        """_flat_wo_b must reject hidden_size != 5120 or tp_size != 4."""

        def init_base(inst, config, spec, *, compress_stream=None, index_stream=None):
            torch.nn.Module.__init__(inst)
            inst.groups = 2
            inst.o_rank = 1024

        with (
            patch.object(self.attention.Attention, "__init__", init_base),
            patch.object(
                self.flash_tp4,
                "get_tp_group",
                return_value=SimpleNamespace(world_size=4),
            ),
        ):
            ok_layer = self.flash_tp4.FlashTp4Attention(
                SimpleNamespace(hidden_size=5120), SimpleNamespace()
            )
            self.assertTrue(ok_layer._flat_wo_b)

            bad_hidden = self.flash_tp4.FlashTp4Attention(
                SimpleNamespace(hidden_size=4096), SimpleNamespace()
            )
            self.assertFalse(bad_hidden._flat_wo_b)

        with (
            patch.object(self.attention.Attention, "__init__", init_base),
            patch.object(
                self.flash_tp4,
                "get_tp_group",
                return_value=SimpleNamespace(world_size=2),
            ),
        ):
            bad_tp = self.flash_tp4.FlashTp4Attention(
                SimpleNamespace(hidden_size=5120), SimpleNamespace()
            )
            self.assertFalse(bad_tp._flat_wo_b)


if __name__ == "__main__":
    unittest.main()
