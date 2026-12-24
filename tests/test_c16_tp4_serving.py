# SPDX-License-Identifier: MIT
"""CPU-only dispatch contracts. Run with python3 -I -B tests/test_c16_tp4_serving.py."""

import ast
import inspect
import logging
import os
import runpy
import sys
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1] / "atom"
OPS = "model_ops/moe.py"
V4 = "models/deepseek_v4/__init__.py"
V41 = "models/deepseek_v41/"


def load(ns, path, names, cls=None, base="object"):
    """Execute production methods without importing ROCm or registering GPU ops."""
    tree = ast.parse((ROOT / path).read_text())
    body = (
        tree.body
        if not cls
        else next(
            c.body for c in tree.body if isinstance(c, ast.ClassDef) and c.name == cls
        )
    )
    funcs = [f for f in body if isinstance(f, ast.FunctionDef) and f.name in names]
    assert {f.name for f in funcs} == set(names)
    for f in funcs:
        f.decorator_list = []
    if cls:
        tree = ast.parse(f"class {cls}({base}): pass")
        tree.body[0].body = funcs
    else:
        tree.body = funcs
    import __future__

    exec(  # noqa: S102 - only the production methods from this checkout
        compile(tree, path, "exec", __future__.annotations.compiler_flag), ns
    )
    return ns[cls] if cls else None


class DeviceCount:
    def __init__(self, value):
        self.value = value

    def item(self):
        raise AssertionError("host read of device count")

    __bool__ = __int__ = __index__ = __eq__ = item


class Rows:
    device = "cpu"

    def __init__(self, n, dtype="bf16", width=5120, value=0):
        self.shape, self.dtype, self.value = (n, width), dtype, value

    def reshape(self, *shape):
        return self

    def data_ptr(self):
        return id(self)

    def view_as(self, other):
        return self

    def dim(self):
        return 2

    def is_contiguous(self):
        return True

    def record_stream(self, stream):
        stream.events.append("record")

    def __add__(self, other):
        return Rows(self.shape[0], value=self.value + other.value)


class Stream:
    def __init__(self, name, events):
        self.name, self.events = name, events

    def wait_stream(self, other):
        self.events.append(f"{self.name} waits {other.name}")


class Layout(unittest.TestCase):
    def test_gugu_tail_and_scale_lanes(self):
        try:
            import torch
        except ImportError:
            self.skipTest("CPU torch unavailable")
        ns = {"torch": torch}
        load(ns, OPS, ["_compact_tp4_weights", "_trim_gugu_tp4"])

        # Two experts exercise the cross-expert stride without allocating a
        # full layer. Packed negative zero (both sign bits set) is valid pad.
        def full(shape, value):
            return torch.full((2, *shape), value, device="cpu", dtype=torch.uint8)

        w1, w2 = full((1280, 2560), 0x88), full((5120, 320), 0x88)
        s1, s2 = full((40, 5120), 19), full((160, 640), 23)
        w1[:, :1152] = 7
        tiles = w2.view(2, 320, 20, 16, 16)
        tiles[:, :, :18] = 5
        tiles[1, 319, 17] = 9
        with self.assertRaisesRegex(ValueError, "ABI"):
            ns["_compact_tp4_weights"](w1, w2, s1, s2)
        trim = ns["_trim_gugu_tp4"]
        a, b, c, d = trim(w1, w2, s1, s2)
        self.assertTrue(all(t.is_contiguous() for t in (a, b, c, d)))
        self.assertTrue(torch.equal(a, w1[:, :1152]))
        self.assertEqual(b.shape, (2, 5120, 288))
        self.assertTrue(torch.equal(b.view(2, 320, 18, 16, 16), tiles[:, :, :18]))
        self.assertTrue(torch.equal(c, s1[:, :36]))
        expected = full((160, 640), 23)
        expected.view(2, 160, 5, 32, 4)[:, :, 4, :, 2:] = 127
        self.assertTrue(torch.equal(d, expected))
        self.assertTrue((s2 == 23).all())
        for tail, name in ((w1[:, 1152:], "W13"), (tiles[:, :, 18:], "W2")):
            for value in (1, 16):
                tail.fill_(value)
                with self.assertRaisesRegex(ValueError, name):
                    trim(w1, w2, s1, s2)
                tail.fill_(0x88)


class Serving(unittest.TestCase):
    def setUp(self):
        self.events = []
        self.active = ContextVar("decode", default=False)
        self.ctx = threading.local()
        self.ctx.ctx = NS(context=self.step(), in_hipgraph=False)
        self.config = NS(
            tensor_parallel_size=4,
            parallel_config=NS(data_parallel_size=1),
            dp_logical_size=1,
            sequence_parallel_size=1,
            enable_expert_parallel=False,
            max_num_batched_tokens=16384,
            eplb_enable=False,
            weight_sync_runner=False,
            enable_rapidserve=False,
            plugin_config=None,
            enable_tbo=False,
            enable_tbo_decode=False,
            enable_dp_attention=False,
            enforce_eager=False,
            hf_config=NS(architectures=["DeepseekV41ForCausalLM"], head_dim=128),
            compilation_config=NS(static_forward_context={}),
        )
        self.tp = NS(world_size=4)
        self.main = self.current = Stream("main", self.events)
        self.alt = Stream("alt", self.events)
        self.enterContext(
            patch.dict(os.environ, ATOM_C16_COMPACT="1", AITER_C16_PHASE2="1")
        )
        self.comm = NS(tensor_model_parallel_all_reduce_gather_reduce_add=self.reduce)
        self.scope_mod = "aiter.ops.flydsl.c16_phase2"
        self.phase = NS(
            decode_scope=self.scope,
            active=self.active.get,
            invalidate=Mock(),
            RESERVE_BYTES=118 << 30,
        )
        self.prepare = []
        self.enterContext(
            patch.dict(
                sys.modules,
                {
                    self.scope_mod: self.phase,
                    "aiter.ops.flydsl.dep4": NS(RESERVE_BYTES=25 << 30),
                    "aiter.ops.flydsl": NS(c16_phase2=self.phase),
                    "aiter.dist.parallel_state": NS(get_tp_group=lambda: self.tp),
                    "aiter.jit.utils.chip_info": NS(get_gfx_runtime=lambda: "gfx1250"),
                    "aiter.dist.communication_op": self.comm,
                },
            )
        )
        self.tp4 = NS(**runpy.run_path(str(ROOT / "model_ops/compact_tp4.py")))
        self.ns = ns = {
            "os": os,
            "inspect": inspect,
            "compact_tp4": self.tp4,
            "logger": logging.getLogger(),
            "get_current_atom_config": lambda: self.config,
            "get_tp_group": lambda: self.tp,
            "_forward_context_local": self.ctx,
            "_forward_context": None,
            "_pcp_active": lambda: False,
            "ActivationType": NS(Silu="silu"),
            "tensor_model_parallel_all_reduce": self.plain,
            "tensor_model_parallel_all_reduce_add": self.add_reduce,
            "router_supported": lambda x, weight: True,
            "fixed_order_router_logits": lambda x, weight: self.gate(x),
            "v41_record_tbo_expert_output": lambda out: None,
            "torch": NS(
                cuda=NS(current_stream=lambda device: self.current, stream=self.stream),
                compiler=NS(is_compiling=lambda: False),
                float8_e4m3fn="fp8",
                float8_e8m0fnu="e8",
                uint8="u8",
                ops=NS(aiter=NS()),
            ),
        }
        load(
            ns,
            "utils/forward_context.py",
            ["get_forward_context", "pass_scheduled_tokens_gpu"],
        )
        load(
            ns,
            OPS,
            ["_compact_tp4_supported", "_tp4_verified_decode", "_c16_capabilities"],
        )
        load(ns, V41 + "moe.py", ["v41_compact_moe_mxfp8"])
        self.runtime = load(
            ns,
            V41 + "runtime.py",
            ["forward", "_target_forward", "load_weights"],
            "DeepseekV41RuntimeModel",
        )()
        self.runtime.replay = False
        self.method = load(ns, OPS, ["apply_compact_tp4", "apply"], "Mxfp4MoEMethod")()
        self.method.fused_experts = None
        self.method.select_experts = lambda layer, x, logits: ("w", "ids")
        self.method.place_experts = lambda layer, w, ids: (w, ids)
        self.install(self.compact)
        self.experts = load(ns, OPS, ["_route"], "FusedMoE")()
        vars(self.experts).update(
            quant_method=self.method,
            fused_route=None,
            _shared_in_expert=None,
            expert_mask=None,
            activation="silu",
            apply_router_weight_on_input=False,
            w13_weight=1,
            w2_weight=2,
            w13_weight_scale=3,
            w2_weight_scale=4,
            _routing_logits=lambda x, y: y,
            combine_accepts_shared=lambda rows: False,
            forward_maybe_comm_fused=self.ordinary,
        )

        class Shared:
            def reads_mxfp8_input(obj):
                return True

            def forward(obj, x, *, x_fp8=None, x_scale=None):
                self.shared_pair = (
                    {}
                    if x_fp8 is None and x_scale is None
                    else {"x_fp8": x_fp8, "x_scale": x_scale}
                )
                return self.shared(x)

            __call__ = forward

        ns["V4MoE"] = load(
            ns,
            V4,
            [
                "takes_mxfp8_input",
                "routed_expert_forward",
                "combine_outputs",
                "single_stream_moe_forward",
                "dual_stream_moe_forward",
                "forward",
            ],
            "MoE",
        )
        self.layer = load(
            ns,
            V41 + "moe.py",
            [
                "router_logits",
                "takes_mxfp8_input",
                "_c16_forward",
                "single_stream_moe_forward",
                "dual_stream_moe_forward",
                "routed_expert_forward",
                "forward",
            ],
            "MoE",
            "V4MoE",
        )()
        layer = self.layer
        layer._c16 = False
        layer.tp_size, layer.dim, layer.prefix = 4, 5120, "ffn"
        layer._use_dual_stream = layer._use_comm_fused_dispatch = False
        layer.alt_stream, layer.experts, layer.shared_experts = (
            self.alt,
            self.experts,
            Shared(),
        )
        self.ctx.ctx.no_compile_layers = (
            self.config.compilation_config.static_forward_context
        )
        layer.gate = NS(weight=object())
        self.runtime.layers = [NS(ffn=layer)]
        self.assertTrue(self.tp4.configure_target(NS(), self.runtime, self.config))
        self.assertTrue(self.tp4.enable_decode(self.runtime, self.config))
        ns["_dual_stream_is_active"] = (
            lambda lyr, n: lyr._use_dual_stream and n > 0
        )
        ns["torch"].ops.aiter.maybe_dual_stream_forward = lambda x, name: (
            layer.dual_stream_moe_forward(x)
            if layer._use_dual_stream
            else layer.single_stream_moe_forward(x)
        )
        self.failure = None

    @staticmethod
    def step(**options):
        return NS(
            **dict(
                {
                    "is_prefill": False,
                    "is_draft": False,
                    "running_tokens_are_unified": True,
                    "running_tokens": 48,
                    "scheduled_tokens_gpu": None,
                },
                **options,
            )
        )

    @contextmanager
    def scope(self, enabled, *, prepare=False):
        self.prepare.append(prepare)
        token = self.active.set(enabled)
        try:
            yield
        finally:
            self.active.reset(token)

    @contextmanager
    def stream(self, stream):
        saved, self.current = self.current, stream
        try:
            yield
        finally:
            self.current = saved

    def install(self, run):
        self.method._compact_tp4_run = run
        self.method.c16_reduce, self.method.c16_prequant = self.ns["_c16_capabilities"](
            run
        )

    def gate(self, x):
        self.assertEqual(x.dtype, "bf16")
        self.events.append("gate")
        return "logits"

    def shared(self, x):
        self.events.append("shared:" + self.current.name)
        if self.failure == "shared":
            raise RuntimeError("shared")
        return Rows(x.shape[0], value=7)

    def compact(
        self, x, w1, w2, weights, ids, *, x_scale=None, defer_gather_reduce=False, **kw
    ):
        self.assertIs(self.current, self.main)
        self.assertEqual((w1, w2, weights, ids), (1, 2, "w", "ids"))
        self.assertIs(kw["num_local_tokens"], self.ctx.ctx.context.scheduled_tokens_gpu)
        self.events.append("defer" if defer_gather_reduce else "routed")
        self.used = x, x_scale, kw["decode"]
        if self.failure == "route":
            raise TypeError("route")
        return (
            (11, "map", "weights")
            if defer_gather_reduce
            else Rows(x.shape[0], value=11)
        )

    def ordinary(self, x, logits, *args, **kwargs):
        return (
            self.method.apply(
                self.experts,
                x,
                "w",
                "ids",
                scheduled_tokens_gpu=self.ns["pass_scheduled_tokens_gpu"](x.shape[0]),
            ),
            False,
        )

    def reduce(self, grouped, mapping, weights, shared):
        self.assertEqual(
            (grouped, mapping, weights, shared.value), (11, "map", "weights", 7)
        )
        self.assertIs(self.current, self.main)
        self.events.append("fused")
        if self.failure == "reduce":
            raise RuntimeError("reduce")
        return Rows(shared.shape[0], value=4 * (grouped + shared.value))

    def add_reduce(self, routed, shared):
        self.events.append("add_reduce")
        return Rows(routed.shape[0], value=4 * (routed.value + shared.value))

    def plain(self, partial):
        self.events.append("plain")
        return Rows(partial.shape[0], value=4 * partial.value)

    def run_layer(self, rows=48, dual=True, pq=None, **flags):
        self.events.clear()
        self.ctx.ctx.context = self.step(running_tokens=rows, **flags)
        self.layer._use_dual_stream = dual
        self.runtime.backbone = lambda x, pos, embeds: self.layer.forward(
            x, *(pq or ())
        )
        result = self.runtime.forward(Rows(rows), None)
        self.assertEqual(result.value, 72)
        self.assertFalse(self.active.get())

    def test_model_scopes_and_nested_mask(self):
        def check(*args):
            self.assertTrue(self.active.get())
            self.ctx.ctx.context.is_draft = True
            with self.tp4.decode_scope(self.runtime, self.ctx.ctx):
                self.assertFalse(self.active.get())
            self.ctx.ctx.context.is_draft = False
            self.assertTrue(self.active.get())
            return 17

        self.runtime.backbone = check
        self.assertEqual(self.runtime.forward(1, 2), 17)
        self.assertFalse(self.active.get())
        self.runtime._c16_decode = False
        self.runtime.backbone = lambda *args: self.active.get()
        self.assertFalse(self.runtime.forward(1, 2))

    def test_scope_refusals(self):
        self.runtime.backbone = lambda *args: self.active.get()
        for key in ("ATOM_C16_COMPACT", "AITER_C16_PHASE2"):
            with patch.dict(os.environ, {key: "0"}):
                self.assertFalse(self.runtime.forward(1, 2))
        self.tp4._placement.cache_clear()
        with (
            patch.dict(sys.modules, {"aiter.ops.flydsl": None}),
            self.assertLogs("atom", level="WARNING") as logs,
        ):
            for _ in range(2):
                self.assertFalse(self.runtime.forward(1, 2))
            self.assertEqual(len(logs.output), 1)
        self.tp4._placement.cache_clear()
        for obj, attr, val in [
            (self.config, "tensor_parallel_size", 8),
            (self.tp, "world_size", 2),
            (self.config, "enable_expert_parallel", True),
            (self.config.parallel_config, "data_parallel_size", 2),
            (self.config, "sequence_parallel_size", 2),
            (self.config, "enable_tbo", True),
            (self.config, "enable_tbo_decode", True),
            (self.config, "enable_dp_attention", True),
            (self.config, "dp_logical_size", 4),
            (self.config, "weight_sync_runner", True),
            (self.config, "enforce_eager", True),
            (self.config, "eplb_enable", True),
            (self.config, "max_num_batched_tokens", 16385),
            (self.config.hf_config, "architectures", ["DeepseekV4ForCausalLM"]),
        ]:
            with patch.object(obj, attr, val):
                self.assertFalse(
                    self.tp4.configure_target(NS(), self.runtime, self.config)
                )
        for context in [
            None,
            NS(),
            self.step(is_prefill=True),
            self.step(is_draft=True),
            self.step(running_tokens_are_unified=False),
            self.step(forward_mode=NS(sync=NS(any_rank_has_prefill=True))),
        ]:
            self.ctx.ctx.context = context
            self.assertFalse(self.runtime.forward(1, 2))

    def test_worker_isolation_and_reuse(self):
        barrier = threading.Barrier(2, timeout=5)

        def body(*args):
            barrier.wait()
            result = self.active.get()
            barrier.wait()
            return result

        self.runtime.backbone = body

        def worker(prefill):
            for i in range(8):
                self.ctx.ctx = NS(
                    context=self.step(is_prefill=prefill), in_hipgraph=False
                )
                self.assertEqual(self.runtime.forward(1, 2), not prefill)
                self.assertFalse(self.active.get())
                prefill = not prefill

        with ThreadPoolExecutor(2) as pool:
            list(pool.map(worker, [True, False]))

    def test_stream_order_and_boundaries(self):
        for n in [1, 16, 32, 33, 48, 72, 96]:
            self.run_layer(n)
            self.assertEqual(
                self.events,
                [
                    "alt waits main",
                    "shared:alt",
                    "record",
                    "gate",
                    "defer",
                    "main waits alt",
                    "fused",
                ],
            )
            self.run_layer(n, dual=False)
            self.assertEqual(self.events, ["shared:main", "gate", "defer", "fused"])

    def test_ordinary_reduce(self):
        for dual in (True, False):
            for options in [
                {"rows": 97},
                {"rows": 128},
                {"rows": 0},
                {"is_prefill": True},
                {"is_draft": True},
                {"forward_mode": NS(sync=NS(any_rank_has_prefill=True))},
                {"running_tokens_are_unified": False},
            ]:
                self.run_layer(dual=dual, **options)
                self.assertEqual(
                    self.events[-1], "add_reduce"
                )
                self.assertNotIn("defer", self.events)
                self.assertEqual(self.events.count("routed"), 1)

    def test_counted_rows(self):
        for dual in (True, False):
            for n in (16, 48, 96):
                for count in (0, 1, n - 1, n):
                    self.run_layer(
                        n,
                        dual=dual,
                        scheduled_tokens_gpu=DeviceCount(count),
                        scheduled_tokens=count,
                        is_dummy_run=count == 0,
                    )
                    self.assertEqual(self.events[-1], "fused")
                    self.assertEqual(self.events.count("defer"), 1)
                    self.assertNotIn("plain", self.events)

    def test_old_abi_and_missing_collective(self):
        def legacy(
            x,
            w1,
            w2,
            weights,
            ids,
            *,
            w1_scale,
            w2_scale,
            activation,
            swiglu_limit,
            decode,
            num_local_tokens,
        ):
            return self.compact(
                x,
                w1,
                w2,
                weights,
                ids,
                decode=decode,
                num_local_tokens=num_local_tokens,
            )

        self.install(legacy)
        codes, scales = Rows(48, "fp8"), Rows(48, "e8", 160)
        self.run_layer(dual=False, pq=(codes, scales))
        self.assertIsNone(self.used[1])
        self.assertIs(self.shared_pair["x_fp8"], codes)
        self.assertIs(self.shared_pair["x_scale"], scales)
        self.run_layer()
        self.assertEqual(self.events[-1], "add_reduce")
        del self.comm.tensor_model_parallel_all_reduce_gather_reduce_add
        self.install(self.compact)
        self.run_layer()
        self.assertEqual(self.events[-1], "add_reduce")
        self.assertEqual(self.ns["_c16_capabilities"](object()), (None, False))

    def test_prequant_validity(self):
        self.layer._use_dual_stream = True
        self.layer._c16 = False
        self.assertFalse(self.layer.takes_mxfp8_input())
        self.layer._c16 = True
        self.assertTrue(self.layer.takes_mxfp8_input())
        for dual in (True, False):
            for n in (32, 33, 48, 96, 97):
                for dtype in ("e8", "u8", "wrong"):
                    codes, scales = Rows(n, "fp8"), Rows(n, dtype, 160)
                    self.run_layer(n, dual=dual, pq=(codes, scales))
                    self.assertEqual(
                        self.shared_pair, {"x_fp8": codes, "x_scale": scales}
                    )
                    reuse = 32 < n <= 96 and dtype != "wrong"
                    self.assertEqual(self.used[0] is codes, reuse)
                    self.assertIs(self.used[1], scales if reuse else None)
                    if dual:
                        self.assertIn("shared:alt", self.events)
            # Non-decode (prefill) steps also reuse the FFN MXFP8 pair in shared_experts.
            codes, scales = Rows(48, "fp8"), Rows(48, "e8", 160)
            self.run_layer(48, dual=dual, pq=(codes, scales), is_prefill=True)
            self.assertEqual(self.shared_pair, {"x_fp8": codes, "x_scale": scales})
            self.assertEqual(self.events[-1], "add_reduce")
            if dual:
                self.assertIn("shared:alt", self.events)
            self.run_layer(dual=dual, pq=(Rows(48, "fp8"), Rows(48, "e8", 159)))
            self.assertIsNone(self.used[1])
        block = NS(ffn=self.layer, hc_ffn_fn_packed=object(), hc_ffn_fuse_quant=False)
        self.layer._use_dual_stream = True
        self.layer._c16 = False
        self.runtime.layers = [block]
        with patch.dict(
            sys.modules,
            {
                "atom.model_ops.deepseek_v41.mhc_pre_delayed": NS(
                    fuse_quant_supported=lambda: True
                )
            },
        ):
            self.assertTrue(self.tp4.enable_decode(self.runtime, self.config))
        self.assertTrue(block.hc_ffn_fuse_quant)

    def test_exception_cleanup_no_retry(self):
        for self.failure in ("shared", "route", "reduce"):
            with self.assertRaisesRegex((RuntimeError, TypeError), self.failure):
                self.run_layer()
            self.assertFalse(self.active.get())
            self.assertIs(self.current, self.main)
            self.assertEqual(self.events.count("main waits alt"), 1)
            self.assertNotIn("plain", self.events)
            self.assertNotIn("routed", self.events)

    def test_prepare_and_legacy_scope(self):
        self.runtime.backbone = lambda *args: self.active.get()
        self.assertTrue(self.runtime.forward(1, 2))
        self.ctx.ctx.in_hipgraph = True
        self.assertTrue(self.runtime.forward(1, 2))
        self.ctx.ctx.context.is_prefill = True
        self.assertFalse(self.runtime.forward(1, 2))
        self.assertEqual(self.prepare, [False, True, False])
        self.ctx.ctx.context.is_prefill = False
        with patch.object(
            self.phase, "decode_scope", lambda enabled: self.scope(enabled)
        ):
            self.assertTrue(self.runtime.forward(1, 2))
        self.assertFalse(self.active.get())

    def test_rollout_and_loader_fences(self):
        runner = NS(update_weights=Mock())
        self.assertFalse(self.tp4.configure_target(runner, NS(), self.config))
        updater = load(
            self.ns, "rollout/weight_updater.py", ["_open_sync"], "WeightUpdaterMixin"
        )()
        updater._sync = None
        updater._reload_refusal = lambda: None
        updater.model = self.runtime
        self.ns.update(WeightSyncRecord=object, WeightReloadRefused=RuntimeError)
        self.assertIs(updater._open_sync(), updater._open_sync())
        self.phase.invalidate.assert_called_once_with(None)
        updater._sync = None
        self.phase.invalidate.side_effect = RuntimeError("pins")
        with self.assertRaisesRegex(RuntimeError, "pins"):
            updater._open_sync()
        self.assertIsNone(updater._sync)
        self.phase.invalidate.reset_mock(side_effect=True)
        self.runtime.backbone = lambda *args: self.active.get()
        self.ctx.ctx.in_hipgraph = True
        self.runtime.forward(1, 2)
        load(self.ns, "model_loader/loader.py", ["load_model"])
        for write in (
            updater._open_sync,
            lambda: self.ns["load_model"](self.runtime, "", None),
            lambda: self.runtime.load_weights([]),
        ):
            with self.assertRaisesRegex(RuntimeError, "Captured"):
                write()
        self.phase.invalidate.assert_not_called()

    def test_dep4_loader_fences(self):
        self.runtime._dep4_phase2 = True
        load(self.ns, "model_loader/loader.py", ["load_model"])
        with self.assertRaisesRegex(RuntimeError, "DEP4"):
            self.ns["load_model"](self.runtime, "", None)
        with self.assertRaisesRegex(RuntimeError, "DEP4"):
            self.runtime.load_weights([])
        self.phase.invalidate.assert_not_called()

    def test_runner_load_only_marks_supported_target(self):
        runner = load(
            self.ns,
            "model_engine/model_runner.py",
            ["_build_and_load_model"],
            "ModelRunner",
        )()
        runner.rank_name = "rank"
        self.config.load_dummy = False
        self.config.model = "checkpoint"
        self.ns.update(
            time=time,
            build_model=lambda *args: self.runtime,
            envs=NS(ATOM_PRELOAD=None),
            run_post_load_hooks=Mock(),
        )

        def checkpoint(model, config):
            self.events.append(getattr(self.experts, "_compact_tp4_target", False))
            return {"w"}

        self.ns["load_weights"] = checkpoint
        for eager, rollout, phase, expected in [
            (False, False, "1", True),
            (True, False, "1", False),
            (False, True, "1", False),
            (False, False, "0", False),
        ]:
            self.experts._compact_tp4_target = False
            self.config.enforce_eager = eager
            self.config.weight_sync_runner = rollout
            self.config.compilation_config.static_forward_context.clear()
            with patch.dict(os.environ, AITER_C16_PHASE2=phase):
                runner._build_and_load_model(self.config, object, "gpu")
            self.assertIs(runner._c16_decode, expected)
            self.assertIs(self.events.pop(), not eager and not rollout)
            self.assertIs(
                "ffn" in self.config.compilation_config.static_forward_context, expected
            )
        self.config.enforce_eager = self.config.weight_sync_runner = False
        del self.method._compact_tp4_run
        runner._build_and_load_model(self.config, object, "gpu")
        self.assertFalse(runner._c16_decode)
        self.assertFalse(self.runtime._c16_decode)

    def test_kv_budget_before_rank_agreement(self):
        runner = load(
            self.ns, "model_engine/model_runner.py", ["get_num_blocks"], "ModelRunner"
        )()
        runner.device = "gpu"
        runner.config = self.config
        runner._sub_pool_specs = lambda: ()
        self.config.enable_mixed_prefill_decode = False
        self.ns["daemon_load_extra"] = lambda: 0
        runner._kv_budget_extra_reserve = lambda total: 7
        gib = 1 << 30
        self.config.gpu_memory_utilization = 0.9
        torch = self.ns["torch"]
        torch.set_default_device = lambda device: None
        torch.distributed = NS(is_initialized=lambda: False)
        torch.cuda.memory_stats = lambda: {
            "allocated_bytes.all.peak": 3,
            "allocated_bytes.all.current": 2,
        }
        torch.cuda.memory_reserved = lambda: 200 * gib
        runner._estimate_cudagraph_overhead = lambda: 5

        class Stop(Exception):
            pass

        agree = Mock(side_effect=Stop)
        self.ns.update(
            KVConnectorFactory=NS(kv_budget_reserve_bytes=lambda config: 11),
            agree_kv_budget=agree,
        )
        total = 256 * gib
        for c16, dep4, eager, free_gib, reserve_gib in [
            (True, False, False, 180, 118),
            (True, False, False, 20, 118),
            (True, False, True, 180, 0),
            (False, False, False, 180, 0),
            (False, True, False, 180, 25),
            (False, True, False, 20, 25),
            (False, True, True, 180, 0),
            (True, True, False, 180, 118),
            (True, False, False, 150, 90),
        ]:
            runner._c16_decode = c16
            runner._dep4_phase2 = dep4
            self.config.enforce_eager = eager
            free = free_gib * gib
            if free_gib == 150:
                self.phase.RESERVE_BYTES = 90 * gib
            elif c16 and free_gib == 20:
                del self.phase.RESERVE_BYTES
            reserve = reserve_gib * gib
            torch.cuda.mem_get_info = lambda free=free: (free, total)
            with self.assertRaises(Stop):
                runner.get_num_blocks()
            expected = (
                int(total * 0.9)
                - int(total * 0.02)
                - 3
                - 5
                - 7
                - 11
                - max(total - free - 200 * gib, 0)
            )
            agree.assert_called_with(max(free - reserve, 0), expected - reserve, ())

    def test_unrelated_model_load(self):
        self.phase.invalidate.side_effect = RuntimeError("pinned target")
        self.tp4.invalidate_weights(NS())
        self.tp4.invalidate_weights(NS(_c16_decode=False))
        self.phase.invalidate.assert_not_called()

    def test_tdm_overrides(self):
        for key, valid, invalid in (
            ("AITER_TDM_NEXT_STAGE_PREFETCH", "0", ("1", "", "invalid")),
            ("AITER_FLYDSL_NUM_WAVES_PER_TENSOR_TDM", "2", ("1", "4", "invalid")),
        ):
            with patch.dict(os.environ, {key: valid}):
                self.assertTrue(
                    self.tp4.configure_target(NS(), self.runtime, self.config)
                )
            for value in invalid:
                with patch.dict(os.environ, {key: value}):
                    self.assertFalse(
                        self.tp4.configure_target(NS(), self.runtime, self.config)
                    )

    def test_trim_precedes_generic_iod(self):
        load(self.ns, OPS, ["_process_weight_layout_after_loading"], "Mxfp4MoEMethod")
        method = self.ns["Mxfp4MoEMethod"]()
        parallel = NS(tp_size=4, dp_size=1, use_ep=False, pcp_merge=False)
        vars(method).update(
            moe=NS(moe_parallel_config=parallel),
            is_gfx1250=True,
            is_guinterleave=True,
            fp8_activations=True,
            use_triton=False,
            use_triton_ep=False,
            use_triton_decode=False,
            use_flydsl_herd=False,
            fused_experts=None,
            num_experts=384,
            quant_type="group32",
            intermediate_size=640,
        )
        layer = self.experts
        vars(layer).update(
            hidden_size=5120,
            intermediate_size_per_partition=576,
            w13_bias=None,
            w2_bias=None,
            top_k=6,
            num_fused_shared_experts=0,
            w13_weight=Mock(),
            w2_weight=Mock(),
            w13_weight_scale=Mock(shape=(1280, 160)),
            w2_weight_scale=Mock(shape=(5120, 20)),
        )
        trim = Mock(return_value=(1, 2, 3, 4))
        self.ns.update(
            moe_shuffle_weight=Mock(side_effect=["w1", "w2"]),
            moe_shuffle_scale=Mock(side_effect=["s1", "s2"]),
            atom_parameter=lambda data: NS(data=data),
            QuantType=NS(per_1x32="group32"),
            _compact_tp4_weights=trim,
        )
        iod = Mock()
        sys.modules["aiter.ops.flydsl"].iod_locality = iod
        with (
            patch.dict(
                sys.modules,
                {
                    "aiter.ops.flydsl.grouped_moe_gfx1250": NS(
                        tp4_compact_moe=self.compact
                    )
                },
            ),
            patch.dict(os.environ, AITER_MOE_LOC="1"),
        ):
            method._process_weight_layout_after_loading(layer)
        trim.assert_called_once_with("w1", "w2", "s1", "s2")
        iod.mode.assert_not_called()
        self.assertEqual((method.intermediate_size, method.intermediate_pad), (576, 0))
        self.assertEqual(method._compact_tp4_run, self.compact)

    def test_declined_compact(self):
        self.assertTrue(self.tp4.compact_loaded(self.runtime))
        del self.method._compact_tp4_run
        self.assertFalse(self.tp4.compact_loaded(self.runtime))
        for flag in (
            "AITER_FLYDSL_PERSISTENT_WORKERS1",
            "AITER_FLYDSL_MXFP4_CLUSTER_M",
        ):
            with patch.dict(os.environ, {flag: "2"}):
                self.assertFalse(
                    self.tp4.configure_target(NS(), self.runtime, self.config)
                )

    def test_fused_routes_are_not_placed_twice(self):
        self.experts.fused_route = Mock(return_value=("w", "ids"))
        self.method.select_experts = Mock(side_effect=AssertionError)
        self.method.place_experts = Mock(side_effect=AssertionError)
        self.run_layer()
        self.experts.fused_route.assert_called_once_with("logits")
        self.assertEqual(self.events[-1], "fused")

    def test_phase_one_mixed_and_draft_never_decode(self):
        with patch.dict(os.environ, AITER_C16_PHASE2="0"):
            for flags in (
                {"is_prefill": True},
                {"is_draft": True},
                {"running_tokens_are_unified": False},
                {"forward_mode": NS(sync=NS(any_rank_has_prefill=True))},
            ):
                self.run_layer(**flags)
                self.assertFalse(self.used[2])
            self.run_layer()
            self.assertTrue(self.used[2])

    def test_topology(self):
        for obj, attr, value in (
            (self.config, "tensor_parallel_size", 8),
            (self.config.parallel_config, "data_parallel_size", 2),
        ):
            with patch.object(obj, attr, value):
                self.assertFalse(self.tp4.compact_requested(self.config))
        parallel = NS(tp_size=4, dp_size=1, use_ep=False, pcp_merge=False)
        self.assertTrue(self.ns["_compact_tp4_supported"](parallel, self.config))
        for attr, value in [
            ("tp_size", 8),
            ("dp_size", 2),
            ("use_ep", True),
            ("pcp_merge", True),
        ]:
            with patch.object(parallel, attr, value):
                self.assertFalse(
                    self.ns["_compact_tp4_supported"](parallel, self.config)
                )


if __name__ == "__main__":
    unittest.main()
