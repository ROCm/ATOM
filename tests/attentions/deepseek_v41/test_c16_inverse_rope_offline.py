# SPDX-License-Identifier: MIT
"""CPU-only ATOM routing checks with metadata stubs, without importing torch."""

import ast
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

ROOT = Path(__file__).resolve().parents[3]
ATTENTION = ROOT / "atom/models/deepseek_v41/attention.py"
WRAPPER = ROOT / "atom/model_ops/attentions/deepseek_v41/fp8_attention.py"


def load(path, namespace, *names):
    nodes = [
        n
        for n in ast.walk(ast.parse(path.read_text()))
        if isinstance(n, ast.FunctionDef) and n.name in names
    ]
    assert len(nodes) == len(names)
    for node in nodes:
        node.decorator_list = []
    exec(compile(ast.Module(nodes, []), str(path), "exec"), namespace)  # noqa: S102


class H16Routing(unittest.TestCase):
    def setUp(self):
        self.native = Mock()
        self.inverse = Mock()
        self.ns = {
            "torch": SimpleNamespace(
                float8_e4m3fn="fp8",
                float8_e8m0fnu="e8m0",
                bfloat16="bf16",
                uint8="u8",
            ),
            "envs": SimpleNamespace(ATOM_DSV41_A8W4_ATTN="auto"),
            "_split": lambda planes, *args: planes,
            "mla_sparse_prefill_v41": self.native,
            "inverse_rope_group_quant": self.inverse,
            "supports_fused_a8w4_attention": Mock(return_value=False),
            "_gfx1250": Mock(return_value=True),
            "_log_h16_decline": Mock(),
            "join_stream": Mock(),
        }
        load(WRAPPER, self.ns, "sparse_attn_v41_paged_2src")
        load(ATTENTION, self.ns, "_attend", "forward")
        self.layer = Mock(
            heads=16,
            head_dim=512,
            groups=2,
            _h16_inverse=True,
            _try_decode_attn_mono=None,
            _try_decode_qkv_q_mono=None,
            _try_decode_wo_ab_mono=None,
        )
        self.layer.wo_a.runs_bf16 = False
        self.layer._use_fused_attention.return_value = False
        self.layer._a8w4_fusions.return_value = (False, False)
        self.layer.project_qkv.return_value = (Mock(), Mock())
        self.layer.qk_norm.return_value = (Mock(), None, Mock())
        self.query = self.layer.wq_b.return_value.unflatten.return_value
        self.query.dtype = "bf16"
        self.query.shape = MagicMock()
        self.layer._fused_output_buffers.return_value = (Mock(), Mock())
        self.cache = Mock(packed=True, kv_fp8=False)
        self.cache.main_view.return_value = ("csa", "cs")
        self.cache.ring_view.return_value = ("ring", "rs")
        self.cache.attention_indices.return_value = ("pi", "pp", "ei", "ep")
        self.step = SimpleNamespace(requests=(1,), decode=False, query_tile=32)
        self.rope = Mock()
        self.out, self.scale = Mock(), Mock()
        self.prepared = (True, (Mock(), Mock()), ("swa", "ss"), Mock())
        self.prepared[1][0].flatten.return_value.shape = (4, 16, 512)
        self.layer._prepare_attention.return_value = self.prepared

    def test_quantized_h16_never_uses_raw_q_entry(self):
        probe = Mock(return_value="asm")
        self.ns.update(_a8w4_backend=probe, _asm_sparse_prefill_v41=Mock())
        load(
            WRAPPER.with_name("a8w4_attention.py"),
            self.ns,
            "supports_fused_a8w4_attention",
        )
        check = self.ns["supports_fused_a8w4_attention"]
        query = SimpleNamespace(shape=(4, 16, 512), dtype="bf16")
        table = SimpleNamespace(dtype="bf16")
        rope = SimpleNamespace(rope_dim=64, cos_cache=table, sin_cache=table)
        self.assertFalse(check(query, 512**-0.5, rope))
        probe.assert_not_called()
        self.assertTrue(check(query, 512**-0.5, rope, q_shape=(4, 64, 512)))
        probe.assert_called_once()

    def test_forward_gate(self):
        def run(expected):
            self.layer._attend.reset_mock()
            self.ns["forward"](
                self.layer, Mock(), None, self.cache, self.step, self.rope
            )
            call = self.layer._attend.call_args
            self.assertEqual(call.kwargs.get("h16_inverse", False), expected)
            if expected:
                self.assertIs(call.args[4], self.layer._prepare_attention.return_value)
                self.assertIs(
                    call.kwargs["out"], self.layer._fused_output_buffers.return_value[0]
                )

        run(True)
        for target, key, value in (
            (self.layer, "_h16_inverse", False),
            (self.layer, "heads", 64),
            (self.layer, "groups", 1),
            (self.layer.wo_a, "runs_bf16", True),
            (self.cache, "packed", False),
            (self.query, "dtype", "fp16"),
            (self.ns["envs"], "ATOM_DSV41_A8W4_ATTN", "off"),
            (
                self.layer,
                "_prepare_attention",
                Mock(return_value=(False, None, None, None)),
            ),
        ):
            with self.subTest(key=key), patch.object(target, key, value):
                run(False)
        with patch.dict(self.ns, _gfx1250=lambda device: False):
            run(False)
        self.layer._prepare_attention.return_value = None
        run(True)  # live token region supplies its own planes

    def attend(self, fused, queries=None):
        module = SimpleNamespace(try_mla_v41_h16_inv_rope=fused)
        with patch.dict(sys.modules, {"aiter.ops.mla_sparse_prefill": module}):
            self.step.attention_inputs = self.prepared
            return self.ns["_attend"](
                self.layer,
                self.query,
                self.cache,
                self.step,
                queries,
                rope=self.rope,
                h16_inverse=True,
                out=self.out,
                out_scale=self.scale,
            )

    def test_live_sources_and_ring_order(self):
        for decode in (True, False):
            events = []
            self.step.decode = decode
            self.cache.write_window.side_effect = (
                lambda *args, events=events: events.append("write")
            )
            fused = Mock(
                side_effect=lambda *a, events=events, **kw: events.append("read")
                or True
            )
            self.assertIsNone(self.attend(fused))
            self.assertEqual(events, ["write", "read"] if decode else ["read", "write"])
            self.assertIsNone(self.step.attention_inputs)
            args, kwargs = fused.call_args
            self.assertEqual(args[2:6], ("csa", "cs", "pi", "pp"))
            self.assertEqual(args[6:8], ("ring", "rs") if decode else ("swa", "ss"))
            self.assertEqual(args[8:10], ("ei", "ep"))
            self.assertIs(kwargs["positions"], self.cache.rope_positions.return_value)
            self.assertIs(kwargs["x_fp8"], self.out)
            self.assertIs(kwargs["x_scale"], self.scale.view.return_value)
        self.native.assert_not_called()
        self.inverse.assert_not_called()

    def test_decline_writes_both_graph_buffers(self):
        queries = Mock()
        queries.indices.return_value = (1, 2, 3, 4)
        fused = Mock(return_value=False)
        self.assertIsNone(self.attend(fused, queries))
        self.assertIs(fused.call_args.kwargs["positions"], queries.positions)
        self.native.assert_called_once()
        self.assertIs(
            self.native.call_args.kwargs["out"], self.query.flatten.return_value
        )
        self.inverse.assert_called_once()
        args, kwargs = self.inverse.call_args
        self.assertIs(args[1], queries.positions.flatten().contiguous().long())
        self.assertIs(kwargs["x_fp8"], self.out)
        self.assertIs(kwargs["x_scale"], self.scale.view.return_value)
        self.assertEqual((kwargs["num_groups"], kwargs["quant_group_size"]), (2, 32))

    def test_live_loss_of_a8w4(self):
        self.prepared = (False, None, Mock(), Mock())
        self.ns["packed_prefill"] = Mock()
        fused = Mock()
        self.assertIsNone(self.attend(fused))
        self.ns["packed_prefill"].assert_called_once()
        fused.assert_not_called()
        self.inverse.assert_called_once()

    def test_idle_and_launch_failure(self):
        fused = Mock(side_effect=RuntimeError("launch failed"))
        self.step.requests = ()
        self.assertIsNone(self.attend(fused))
        self.layer._zero_mxfp8.assert_called_once_with(
            self.out, self.scale.view.return_value
        )
        fused.assert_not_called()
        self.step.requests = (1,)
        with self.assertRaisesRegex(RuntimeError, "launch failed"):
            self.attend(fused)
        self.native.assert_not_called()
        self.inverse.assert_not_called()

    def test_missing_optional_inverse_keeps_attention_only(self):
        op = self.ns["sparse_attn_v41_paged_2src"]
        with patch.dict(
            sys.modules, {"aiter.ops.mla_sparse_prefill": SimpleNamespace()}
        ):
            result = op(
                (Mock(shape=(4, 16, 512)), Mock()),
                (1, 2),
                3,
                4,
                (5, 6),
                7,
                8,
                9,
                0.1,
                pool_scale_dtype="fp8",
                inverse_rope_out=(None,) * 5,
            )
        self.assertIs(result, self.native.return_value)

    def test_fp8_prefix_never_attempts_inverse(self):
        op = self.ns["sparse_attn_v41_paged_2src"]
        result = op(
            (Mock(shape=(4, 16, 512)), Mock()),
            (1, 2),
            3,
            4,
            (5, 6),
            7,
            8,
            9,
            0.1,
            num_kv_splits=4,
            inverse_rope_out=(None,) * 5,
        )
        self.assertIs(result, self.native.return_value)
        self.assertEqual(self.native.call_args.kwargs["num_kv_splits"], 4)


if __name__ == "__main__":
    unittest.main()
