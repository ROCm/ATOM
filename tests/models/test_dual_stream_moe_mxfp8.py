# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Unit tests for MXFP8 FFN-seam input plumbing into dual-stream MoE."""

from __future__ import annotations

import ast
import importlib.util
import sys
import unittest
from contextlib import contextmanager
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock

REPO_ROOT = Path(__file__).resolve().parents[2]
MODULE_DISPATCH_PATH = REPO_ROOT / "atom" / "model_ops" / "module_dispatch_ops.py"
V4_INIT_PATH = REPO_ROOT / "atom" / "models" / "deepseek_v4" / "__init__.py"
V41_MOE_PATH = REPO_ROOT / "atom" / "models" / "deepseek_v41" / "moe.py"

try:
    import torch as _REAL_TORCH
except ImportError:
    _REAL_TORCH = None


class _FakeTensor:
    """Minimal tensor double when running under bare stdlib Python (no torch)."""

    def __init__(self, shape, dtype="bfloat16", device="cuda:0", storage=None):
        self.shape = tuple(shape)
        self.dtype = dtype
        self.device = device
        self._storage = storage if storage is not None else object()
        self.recorded_streams = []

    def dim(self):
        return len(self.shape)

    def view(self, *args):
        if len(args) == 1 and isinstance(args[0], str):
            return _FakeTensor(
                self.shape, dtype=args[0], device=self.device, storage=self._storage
            )
        return _FakeTensor(
            args, dtype=self.dtype, device=self.device, storage=self._storage
        )

    def reshape(self, *shape):
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            shape = tuple(shape[0])
        if -1 in shape:
            total = 1
            for s in self.shape:
                total *= s
            known = 1
            for s in shape:
                if s != -1:
                    known *= s
            shape = tuple(total // known if s == -1 else s for s in shape)
        return _FakeTensor(
            shape, dtype=self.dtype, device=self.device, storage=self._storage
        )

    def view_as(self, other):
        return _FakeTensor(
            other.shape, dtype=self.dtype, device=self.device, storage=self._storage
        )

    def new_zeros(self, shape):
        return _FakeTensor(shape, dtype=self.dtype, device=self.device)

    def __getitem__(self, _idx):
        return SimpleNamespace(copy_=lambda _src: None)

    def record_stream(self, stream):
        self.recorded_streams.append(stream)

    def data_ptr(self):
        return id(self._storage)


def _make_torch_stub():
    torch_mod = ModuleType("torch")
    torch_mod.Tensor = _FakeTensor
    torch_mod.bfloat16 = "bfloat16"
    torch_mod.uint8 = "uint8"
    torch_mod.int32 = "int32"
    torch_mod.float32 = "float32"
    torch_mod.float8_e4m3fn = "float8_e4m3fn"
    torch_mod.float8_e8m0fnu = "float8_e8m0fnu"
    torch_mod.Tag = SimpleNamespace(needs_fixed_stride_order="needs_fixed_stride_order")
    torch_mod.empty_like = lambda t, dtype=None: _FakeTensor(
        t.shape, dtype=dtype or t.dtype, device=t.device
    )
    torch_mod.empty = lambda shape, dtype="bfloat16", device="cuda:0": _FakeTensor(
        shape, dtype=dtype, device=device
    )
    torch_mod.cuda = SimpleNamespace(
        Stream=object,
        Event=MagicMock,
        current_stream=lambda _dev=None: MagicMock(name="routed_stream"),
        stream=lambda _s: contextmanager(lambda: (yield))(),
    )
    torch_mod.compiler = SimpleNamespace(is_compiling=lambda: False)
    torch_mod.ops = SimpleNamespace(aiter=SimpleNamespace())
    return torch_mod


def _load_module_dispatch_ops():
    """Load real `atom/model_ops/module_dispatch_ops.py` in an isolated namespace."""
    torch_mod = _REAL_TORCH if _REAL_TORCH is not None else _make_torch_stub()
    registered_ops = {}

    def _register_custom_op(
        *, op_name, op_func, mutates_args=(), fake_impl=None, tags=()
    ):
        registered_ops[op_name] = {
            "op_func": op_func,
            "mutates_args": mutates_args,
            "fake_impl": fake_impl,
            "tags": tags,
        }
        return op_func

    state = {
        "static_forward_context": {},
        "is_prefill": False,
        "tbo_active": False,
        "piecewise": False,
        "single_stream_graph": False,
    }

    atom_pkg = ModuleType("atom")
    atom_config = ModuleType("atom.config")
    atom_config.get_current_atom_config = lambda: SimpleNamespace(
        compilation_config=SimpleNamespace(
            static_forward_context=state["static_forward_context"]
        )
    )
    atom_utils = ModuleType("atom.utils")
    atom_utils.envs = SimpleNamespace(ATOM_TBO_TP_AR_MODE="overlap")
    atom_custom_reg = ModuleType("atom.utils.custom_register")
    atom_custom_reg.direct_register_custom_op = _register_custom_op
    atom_fwd_ctx = ModuleType("atom.utils.forward_context")
    atom_fwd_ctx.get_forward_context = lambda: SimpleNamespace(
        context=SimpleNamespace(is_prefill=state["is_prefill"])
    )
    atom_fwd_ctx.graph_records_single_stream = lambda: state["single_stream_graph"]
    atom_fwd_ctx.plugin_graph_is_piecewise = lambda: state["piecewise"]
    atom_tbo = ModuleType("atom.utils.tbo")
    atom_ubatch = ModuleType("atom.utils.tbo.ubatching")
    atom_ubatch.tbo_active = lambda: state["tbo_active"]

    injected = {
        "atom": atom_pkg,
        "atom.config": atom_config,
        "atom.utils": atom_utils,
        "atom.utils.custom_register": atom_custom_reg,
        "atom.utils.forward_context": atom_fwd_ctx,
        "atom.utils.tbo": atom_tbo,
        "atom.utils.tbo.ubatching": atom_ubatch,
    }
    if _REAL_TORCH is None:
        injected["torch"] = torch_mod

    saved = {k: sys.modules.get(k) for k in injected}
    sys.modules.update(injected)
    try:
        spec = importlib.util.spec_from_file_location(
            "_test_module_dispatch_ops", MODULE_DISPATCH_PATH
        )
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    except Exception:
        for k, prev in saved.items():
            if prev is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = prev
        raise

    def cleanup():
        for k, prev in saved.items():
            if prev is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = prev

    return mod, registered_ops, state, torch_mod, cleanup


def _extract_class_methods(
    path: Path,
    class_name: str,
    method_names: tuple[str, ...],
    extra_globals: dict,
    *,
    base_cls=None,
):
    """Compile real method AST nodes from a source file without heavy imports."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    cls_node = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == class_name
    )
    selected = [
        node
        for node in cls_node.body
        if isinstance(node, ast.FunctionDef) and node.name in method_names
    ]
    found = {node.name for node in selected}
    missing = set(method_names) - found
    if missing:
        raise AssertionError(f"Missing methods {missing} on {class_name} in {path}")
    # Strip decorators like @mark_trace if any were pulled in.
    for fn in selected:
        fn.decorator_list = []
    ns = dict(extra_globals)
    bases = []
    if base_cls is not None:
        ns["_TestBase"] = base_cls
        bases = [ast.Name(id="_TestBase", ctx=ast.Load())]
    stub_cls = ast.ClassDef(
        name=class_name,
        bases=bases,
        keywords=[],
        body=selected,
        decorator_list=[],
    )
    mod_ast = ast.Module(body=[stub_cls], type_ignores=[])
    ast.fix_missing_locations(mod_ast)
    exec(compile(mod_ast, str(path), "exec"), ns)
    return ns[class_name]


class _TorchProxy:
    """Forwards real torch attributes while allowing isolated per-test overrides."""

    def __init__(self, base):
        self._base = base

    def __getattr__(self, name):
        return getattr(self._base, name)


def _make_tensor(torch_mod, shape, dtype, device="cpu"):
    if _REAL_TORCH is not None:
        return torch_mod.zeros(shape, dtype=dtype, device=device)
    return _FakeTensor(shape, dtype=dtype, device=device)


def _make_recordable_tensor(torch_mod, shape, dtype, device="cpu"):
    t = _make_tensor(torch_mod, shape, dtype, device=device)
    if _REAL_TORCH is not None:
        wrapped = MagicMock(wraps=t)
        wrapped.shape = t.shape
        wrapped.dtype = t.dtype
        wrapped.device = t.device
        wrapped.record_stream = MagicMock()
        return wrapped
    return t


class TestDualStreamMoEMxfp8(unittest.TestCase):
    def setUp(self):
        (
            self.dispatch_mod,
            self.registered_ops,
            self.state,
            base_torch,
            cleanup,
        ) = _load_module_dispatch_ops()
        self.addCleanup(cleanup)
        self.torch_mod = _TorchProxy(base_torch)
        self.V4MoE = _extract_class_methods(
            V4_INIT_PATH,
            "MoE",
            (
                "takes_mxfp8_input",
                "_shared_expert_forward",
                "dual_stream_moe_forward",
                "single_stream_moe_forward",
                "forward",
            ),
            {"torch": self.torch_mod},
        )
        self.V41MoE = _extract_class_methods(
            V41_MOE_PATH,
            "MoE",
            ("forward",),
            {"torch": self.torch_mod},
            base_cls=self.V4MoE,
        )

    def _new_moe(self, cls=None, **attrs):
        cls = cls or self.V4MoE
        moe = cls()
        defaults = {
            "prefix": "layers.3.ffn",
            "dim": 64,
            "_use_dual_stream": True,
            "_use_comm_fused_dispatch": False,
            "_dual_stream_token_threshold": 1024,
            "_dual_stream_decode_token_threshold": 1536,
            "shared_experts": SimpleNamespace(reads_mxfp8_input=lambda: True),
            "experts": SimpleNamespace(
                combine_accepts_shared=lambda _rows: False,
                _shared_in_expert=None,
            ),
        }
        defaults.update(attrs)
        for k, v in defaults.items():
            setattr(moe, k, v)
        return moe

    def test_takes_mxfp8_input_enabled_under_dual_stream_and_comm_fused(self):
        reads = SimpleNamespace(reads_mxfp8_input=lambda: True)
        no_reads = SimpleNamespace(reads_mxfp8_input=lambda: False)

        self.assertTrue(
            self._new_moe(
                shared_experts=reads,
                _use_dual_stream=False,
                _use_comm_fused_dispatch=False,
            ).takes_mxfp8_input()
        )
        self.assertTrue(
            self._new_moe(
                shared_experts=reads,
                _use_dual_stream=True,
                _use_comm_fused_dispatch=False,
            ).takes_mxfp8_input()
        )
        self.assertTrue(
            self._new_moe(
                shared_experts=reads,
                _use_dual_stream=False,
                _use_comm_fused_dispatch=True,
            ).takes_mxfp8_input()
        )
        self.assertTrue(
            self._new_moe(
                shared_experts=reads,
                _use_dual_stream=True,
                _use_comm_fused_dispatch=True,
            ).takes_mxfp8_input()
        )
        self.assertFalse(
            self._new_moe(shared_experts=None, _use_dual_stream=True).takes_mxfp8_input()
        )
        self.assertFalse(
            self._new_moe(
                shared_experts=no_reads, _use_dual_stream=True
            ).takes_mxfp8_input()
        )

    def test_custom_op_registration_and_fake_impl_parity(self):
        self.assertIn("maybe_dual_stream_forward_mxfp8", self.registered_ops)
        meta = self.registered_ops["maybe_dual_stream_forward_mxfp8"]
        self.assertEqual(meta["mutates_args"], ())
        self.assertEqual(
            meta["tags"], (self.torch_mod.Tag.needs_fixed_stride_order,)
        )

        x = _make_tensor(self.torch_mod, (16, 64), self.torch_mod.bfloat16)
        x_fp8 = _make_tensor(self.torch_mod, (16, 64), self.torch_mod.uint8)
        x_scale = _make_tensor(self.torch_mod, (16, 2), self.torch_mod.uint8)

        fake_out = meta["fake_impl"](x, x_fp8, x_scale, "layers.3.ffn")
        plain_fake = self.registered_ops["maybe_dual_stream_forward"]["fake_impl"](
            x, "layers.3.ffn"
        )
        self.assertEqual(tuple(fake_out.shape), tuple(plain_fake.shape))
        self.assertEqual(fake_out.dtype, plain_fake.dtype)
        self.assertEqual(fake_out.device, plain_fake.device)

    def test_dispatcher_routes_dual_and_single_stream_and_restores_mxfp8_dtypes(self):
        dual_calls = []
        single_calls = []
        expected_dual = _make_tensor(self.torch_mod, (8, 64), self.torch_mod.bfloat16)
        expected_single = _make_tensor(
            self.torch_mod, (2048, 64), self.torch_mod.bfloat16
        )

        moe = self._new_moe(
            dual_stream_moe_forward=lambda x, fp8, sc: (
                dual_calls.append((x, fp8, sc)) or expected_dual
            ),
            single_stream_moe_forward=lambda x, fp8, sc: (
                single_calls.append((x, fp8, sc)) or expected_single
            ),
        )
        self.state["static_forward_context"]["layers.3.ffn"] = moe

        # Active dual-stream decode (8 <= 1536): uint8 views restored to FP8/E8M0.
        x = _make_tensor(self.torch_mod, (8, 64), self.torch_mod.bfloat16)
        fp8_raw = _make_tensor(self.torch_mod, (8, 64), self.torch_mod.float8_e4m3fn)
        sc_raw = _make_tensor(self.torch_mod, (8, 2), self.torch_mod.float8_e8m0fnu)

        out = self.dispatch_mod.maybe_dual_stream_forward_mxfp8(
            x,
            fp8_raw.view(self.torch_mod.uint8),
            sc_raw.view(self.torch_mod.uint8),
            "layers.3.ffn",
        )
        self.assertIs(out, expected_dual)
        self.assertEqual(len(dual_calls), 1)
        self.assertEqual(len(single_calls), 0)
        got_x, got_fp8, got_sc = dual_calls[0]
        self.assertIs(got_x, x)
        self.assertEqual(got_fp8.dtype, self.torch_mod.float8_e4m3fn)
        self.assertEqual(got_sc.dtype, self.torch_mod.float8_e8m0fnu)
        self.assertEqual(got_fp8.data_ptr(), fp8_raw.data_ptr())
        self.assertEqual(got_sc.data_ptr(), sc_raw.data_ptr())

        # Over decode threshold (2048 > 1536): falls back to single_stream_moe_forward.
        x_big = _make_tensor(self.torch_mod, (2048, 64), self.torch_mod.bfloat16)
        fp8_big = _make_tensor(
            self.torch_mod, (2048, 64), self.torch_mod.float8_e4m3fn
        )
        sc_big = _make_tensor(self.torch_mod, (2048, 2), self.torch_mod.float8_e8m0fnu)
        out_big = self.dispatch_mod.maybe_dual_stream_forward_mxfp8(
            x_big, fp8_big, sc_big, "layers.3.ffn"
        )
        self.assertIs(out_big, expected_single)
        self.assertEqual(len(single_calls), 1)
        self.assertIs(single_calls[0][1], fp8_big)
        self.assertIs(single_calls[0][2], sc_big)

    def _wire_streams(self):
        routed_stream = MagicMock(name="routed_stream")
        alt_stream = MagicMock(name="alt_stream")
        events = []

        @contextmanager
        def _stream_ctx(s):
            events.append(("enter_stream", s))
            try:
                yield
            finally:
                events.append(("exit_stream", s))

        self.torch_mod.cuda = SimpleNamespace(
            Stream=object,
            Event=lambda: MagicMock(name="shared_ready"),
            current_stream=lambda _dev=None: routed_stream,
            stream=_stream_ctx,
        )
        return routed_stream, alt_stream, events

    def test_dual_stream_forwards_mxfp8_on_alt_stream_standard_branch(self):
        routed_stream, alt_stream, stream_log = self._wire_streams()
        x = _make_tensor(self.torch_mod, (4, 64), self.torch_mod.bfloat16)
        x_fp8 = _make_recordable_tensor(
            self.torch_mod, (4, 64), self.torch_mod.float8_e4m3fn
        )
        x_scale = _make_recordable_tensor(
            self.torch_mod, (4, 2), self.torch_mod.float8_e8m0fnu
        )

        routed_out = _make_tensor(self.torch_mod, (4, 64), self.torch_mod.bfloat16)
        shared_out = _make_tensor(self.torch_mod, (4, 64), self.torch_mod.bfloat16)
        combined_out = _make_tensor(self.torch_mod, (4, 64), self.torch_mod.bfloat16)

        shared_calls = []

        def shared_fwd(*args, **kwargs):
            # Verify we are currently inside `with torch.cuda.stream(alt_stream)`.
            self.assertEqual(stream_log[-1], ("enter_stream", alt_stream))
            shared_calls.append((args, kwargs))
            return shared_out

        moe = self._new_moe(
            alt_stream=alt_stream,
            shared_experts=SimpleNamespace(forward=shared_fwd),
            routed_expert_forward=MagicMock(return_value=(routed_out, False)),
            combine_outputs=MagicMock(return_value=combined_out),
        )

        out = moe.dual_stream_moe_forward(x, x_fp8, x_scale)
        self.assertIs(out, combined_out)
        alt_stream.wait_stream.assert_called_once_with(routed_stream)
        routed_stream.wait_stream.assert_called_once_with(alt_stream)
        if _REAL_TORCH is not None:
            x_fp8.record_stream.assert_called_once_with(alt_stream)
            x_scale.record_stream.assert_called_once_with(alt_stream)
        else:
            self.assertEqual(x_fp8.recorded_streams, [alt_stream])
            self.assertEqual(x_scale.recorded_streams, [alt_stream])
        self.assertEqual(
            shared_calls, [((x,), {"x_fp8": x_fp8, "x_scale": x_scale})]
        )

    def test_dual_stream_forwards_mxfp8_combine_accepts_shared_branch(self):
        routed_stream, alt_stream, _ = self._wire_streams()
        x = _make_tensor(self.torch_mod, (4, 64), self.torch_mod.bfloat16)
        x_fp8 = _make_recordable_tensor(
            self.torch_mod, (4, 64), self.torch_mod.float8_e4m3fn
        )
        x_scale = _make_recordable_tensor(
            self.torch_mod, (4, 2), self.torch_mod.float8_e8m0fnu
        )

        shared_out = MagicMock(name="shared_out")
        combined_out = _make_tensor(self.torch_mod, (4, 64), self.torch_mod.bfloat16)
        order = []
        logits = MagicMock(name="router_logits")
        shared_calls = []

        def shared_fwd(*args, **kwargs):
            order.append("shared")
            shared_calls.append((args, kwargs))
            return shared_out

        moe = self._new_moe(
            alt_stream=alt_stream,
            experts=SimpleNamespace(
                combine_accepts_shared=lambda rows: rows == 4,
                _shared_in_expert=None,
            ),
            router_logits=MagicMock(
                side_effect=lambda _x: order.append("router") or logits
            ),
            shared_experts=SimpleNamespace(forward=shared_fwd),
            _routed_with_shared_in_combine=MagicMock(return_value=combined_out),
        )

        out = moe.dual_stream_moe_forward(x, x_fp8, x_scale)
        self.assertIs(out, combined_out)
        self.assertEqual(order, ["router", "shared"])
        alt_stream.wait_stream.assert_called_once_with(routed_stream)
        routed_stream.wait_stream.assert_not_called()
        shared_out.record_stream.assert_called_once_with(routed_stream)
        if _REAL_TORCH is not None:
            x_fp8.record_stream.assert_called_once_with(alt_stream)
            x_scale.record_stream.assert_called_once_with(alt_stream)
        else:
            self.assertEqual(x_fp8.recorded_streams, [alt_stream])
            self.assertEqual(x_scale.recorded_streams, [alt_stream])
        self.assertEqual(
            shared_calls, [((x,), {"x_fp8": x_fp8, "x_scale": x_scale})]
        )

    def test_dual_stream_forwards_mxfp8_comm_fused_branch(self):
        routed_stream, alt_stream, _ = self._wire_streams()
        x = _make_tensor(self.torch_mod, (4, 64), self.torch_mod.bfloat16)
        x_fp8 = _make_recordable_tensor(
            self.torch_mod, (4, 64), self.torch_mod.float8_e4m3fn
        )
        x_scale = _make_recordable_tensor(
            self.torch_mod, (4, 2), self.torch_mod.float8_e8m0fnu
        )

        shared_out = _make_recordable_tensor(
            self.torch_mod, (4, 64), self.torch_mod.bfloat16
        )
        routed_out = _make_tensor(self.torch_mod, (4, 64), self.torch_mod.bfloat16)
        shared_calls = []

        def shared_fwd(*args, **kwargs):
            shared_calls.append((args, kwargs))
            return shared_out

        def run_comm_fused(
            _x, *, before_stage2_for_rows, before_shared_add, stage2_stream
        ):
            self.assertIs(stage2_stream, routed_stream)
            self.assertIs(before_stage2_for_rows(4), shared_out)
            before_shared_add()
            return routed_out, True

        moe = self._new_moe(
            alt_stream=alt_stream,
            _use_comm_fused_dispatch=True,
            shared_experts=SimpleNamespace(forward=shared_fwd),
            routed_expert_forward=run_comm_fused,
            combine_outputs=MagicMock(),
        )

        out = moe.dual_stream_moe_forward(x, x_fp8, x_scale)
        self.assertIs(out, routed_out)
        routed_stream.wait_stream.assert_called_once_with(alt_stream)
        moe.combine_outputs.assert_not_called()
        self.assertEqual(
            shared_calls, [((x,), {"x_fp8": x_fp8, "x_scale": x_scale})]
        )

    def test_dual_stream_fallback_when_x_fp8_is_none(self):
        routed_stream, alt_stream, _ = self._wire_streams()
        x = _make_tensor(self.torch_mod, (4, 64), self.torch_mod.bfloat16)
        routed_out = _make_tensor(self.torch_mod, (4, 64), self.torch_mod.bfloat16)
        shared_out = _make_tensor(self.torch_mod, (4, 64), self.torch_mod.bfloat16)
        combined_out = _make_tensor(self.torch_mod, (4, 64), self.torch_mod.bfloat16)

        # Strict single-arg forward verifies no unexpected x_fp8/x_scale kwargs.
        seen = []
        moe = self._new_moe(
            alt_stream=alt_stream,
            shared_experts=SimpleNamespace(
                forward=lambda inp: seen.append(inp) or shared_out
            ),
            routed_expert_forward=MagicMock(return_value=(routed_out, False)),
            combine_outputs=MagicMock(return_value=combined_out),
        )

        out = moe.dual_stream_moe_forward(x)
        self.assertIs(out, combined_out)
        self.assertEqual(seen, [x])

        # Missing x_scale when x_fp8 is provided must fail loudly.
        x_fp8 = _make_tensor(self.torch_mod, (4, 64), self.torch_mod.float8_e4m3fn)
        with self.assertRaises(AssertionError):
            moe.dual_stream_moe_forward(x, x_fp8, None)

    def test_v41_and_v4_forward_dispatch_to_mxfp8_custom_op_under_dual_stream(self):
        mxfp8_calls = []
        plain_calls = []
        out_2d = _make_tensor(self.torch_mod, (6, 64), self.torch_mod.bfloat16)

        self.torch_mod.ops = SimpleNamespace(
            aiter=SimpleNamespace(
                maybe_dual_stream_forward_mxfp8=lambda x, fp8, sc, prefix: (
                    mxfp8_calls.append((x, fp8, sc, prefix)) or out_2d
                ),
                maybe_dual_stream_forward=lambda x, prefix: (
                    plain_calls.append((x, prefix)) or out_2d
                ),
            )
        )

        # V41MoE with 3D inputs and _use_dual_stream=True -> mxfp8 custom op.
        moe = self._new_moe(cls=self.V41MoE, _use_dual_stream=True)
        hidden = _make_tensor(self.torch_mod, (2, 3, 64), self.torch_mod.bfloat16)
        fp8 = _make_tensor(self.torch_mod, (2, 3, 64), self.torch_mod.float8_e4m3fn)
        scale = _make_tensor(self.torch_mod, (2, 3, 2), self.torch_mod.float8_e8m0fnu)

        res = moe.forward(hidden, fp8, scale)
        self.assertEqual(tuple(res.shape), (2, 3, 64))
        self.assertEqual(len(mxfp8_calls), 1)
        got_x, got_fp8, got_sc, got_prefix = mxfp8_calls[0]
        self.assertEqual(tuple(got_x.shape), (6, 64))
        self.assertEqual(tuple(got_fp8.shape), (6, 64))
        self.assertEqual(tuple(got_sc.shape), (6, 2))
        self.assertEqual(got_fp8.dtype, self.torch_mod.uint8)
        self.assertEqual(got_sc.dtype, self.torch_mod.uint8)
        self.assertEqual(got_prefix, "layers.3.ffn")

        # V41MoE with hidden_fp8=None -> falls back to plain maybe_dual_stream_forward.
        res_plain = moe.forward(hidden)
        self.assertEqual(tuple(res_plain.shape), (2, 3, 64))
        self.assertEqual(len(plain_calls), 1)
        self.assertEqual(plain_calls[0][1], "layers.3.ffn")

        # V41MoE with single-stream -> calls single_stream_moe_forward directly.
        ss_calls = []
        moe_ss = self._new_moe(
            cls=self.V41MoE,
            _use_dual_stream=False,
            _use_comm_fused_dispatch=False,
            single_stream_moe_forward=lambda x, f, s: (
                ss_calls.append((x, f, s)) or out_2d
            ),
        )
        res_ss = moe_ss.forward(hidden, fp8, scale)
        self.assertEqual(tuple(res_ss.shape), (2, 3, 64))
        self.assertEqual(len(ss_calls), 1)
        self.assertEqual([tuple(t.shape) for t in ss_calls[0]], [(6, 64), (6, 64), (6, 2)])


if __name__ == "__main__":
    unittest.main()
