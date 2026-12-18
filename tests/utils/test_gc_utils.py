# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Unit tests for synchronized worker GC safety valve and hot-path closure removal.

Pure-Python `unittest` tests (also runnable under pytest) that do not require
a GPU or `torch`.
"""

from __future__ import annotations

import ast
import gc
import importlib.util
import os
import pathlib
import sys
import types
import unittest
import weakref

ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _load_gc_modules():
    try:
        from atom.utils import envs as _envs
        from atom.utils import gc_utils as _gc_utils

        return _envs, _gc_utils
    except ImportError:
        # Pure-Python fallback for environments without POSIX ForkContext / torch.
        for pkg_name, pkg_path in (
            ("atom", ROOT / "atom"),
            ("atom.utils", ROOT / "atom" / "utils"),
        ):
            if pkg_name not in sys.modules:
                pkg = types.ModuleType(pkg_name)
                pkg.__path__ = [str(pkg_path)]
                sys.modules[pkg_name] = pkg
        loaded = []
        for mod_name, rel_path in (
            ("atom.utils.envs", ROOT / "atom" / "utils" / "envs.py"),
            ("atom.utils.gc_utils", ROOT / "atom" / "utils" / "gc_utils.py"),
        ):
            spec = importlib.util.spec_from_file_location(mod_name, rel_path)
            mod = importlib.util.module_from_spec(spec)
            sys.modules[mod_name] = mod
            spec.loader.exec_module(mod)
            loaded.append(mod)
        setattr(sys.modules["atom.utils"], "envs", loaded[0])
        setattr(sys.modules["atom.utils"], "gc_utils", loaded[1])
        return loaded[0], loaded[1]


envs, gc_utils = _load_gc_modules()
SyncWorkerGCController = gc_utils.SyncWorkerGCController
activate_worker_gc = gc_utils.activate_worker_gc
freeze_gc_heap = gc_utils.freeze_gc_heap
get_worker_gc_controller = gc_utils.get_worker_gc_controller
unfreeze_gc_heap = gc_utils.unfreeze_gc_heap
worker_gc_on_idle = gc_utils.worker_gc_on_idle
worker_gc_on_step = gc_utils.worker_gc_on_step


class _Cycle:
    """Self-referential object unreachable by refcount alone."""

    def __init__(self) -> None:
        self.self_ref = self


class TestSyncWorkerGCController(unittest.TestCase):
    def setUp(self) -> None:
        self._was_enabled = gc.isenabled()
        self._thresholds = gc.get_threshold()
        self._saved_env = {
            k: os.environ.get(k)
            for k in (
                "ATOM_GC_FREEZE",
                "ATOM_DISABLE_WORKER_GC",
                "ATOM_GC_SYNC_INTERVAL_STEPS",
                "ATOM_GC_IDLE_INTERVAL_S",
            )
        }
        get_worker_gc_controller().deactivate()
        get_worker_gc_controller().reset_stats()
        gc.unfreeze()
        gc.enable()
        gc.collect()

    def tearDown(self) -> None:
        get_worker_gc_controller().deactivate()
        get_worker_gc_controller().reset_stats()
        gc.unfreeze()
        gc.collect()
        gc.set_threshold(*self._thresholds)
        if self._was_enabled:
            gc.enable()
        else:
            gc.disable()
        for k, v in self._saved_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    def test_freeze_gc_heap_preserves_auto_gc_for_api_server(self) -> None:
        """`freeze_gc_heap` alone must NOT disable CPython automatic GC so
        frontend HTTP servers (`APIServer` / `atomesh`) keep automatic GC."""
        os.environ["ATOM_GC_FREEZE"] = "1"
        live = [object() for _ in range(32)]
        freeze_gc_heap("api_server_test")
        self.assertTrue(gc.isenabled())
        self.assertGreater(gc.get_freeze_count(), 0)
        self.assertEqual(len(live), 32)
        unfreeze_gc_heap()
        self.assertEqual(gc.get_freeze_count(), 0)

    def test_activate_and_unfreeze_lifecycle(self) -> None:
        os.environ["ATOM_GC_FREEZE"] = "1"
        os.environ["ATOM_DISABLE_WORKER_GC"] = "1"
        os.environ["ATOM_GC_SYNC_INTERVAL_STEPS"] = "500"
        os.environ["ATOM_GC_IDLE_INTERVAL_S"] = "10.0"

        freeze_gc_heap("worker_test")
        self.assertTrue(gc.isenabled())

        activated = activate_worker_gc("worker_test")
        self.assertTrue(activated)
        self.assertFalse(gc.isenabled())
        ctrl = get_worker_gc_controller()
        self.assertTrue(ctrl.active)
        self.assertEqual(ctrl.sync_interval_steps, 500)
        self.assertEqual(ctrl.idle_interval_s, 10.0)

        # Idempotent second activation keeps controller active without resetting steps.
        worker_gc_on_step()
        self.assertEqual(ctrl.step_count, 1)
        self.assertTrue(activate_worker_gc("worker_test"))
        self.assertEqual(ctrl.step_count, 1)
        self.assertFalse(gc.isenabled())

        # Shutdown unfreeze restores automatic GC.
        unfreeze_gc_heap()
        self.assertFalse(ctrl.active)
        self.assertTrue(gc.isenabled())

    def test_env_flag_zero_keeps_worker_auto_gc_enabled(self) -> None:
        os.environ["ATOM_DISABLE_WORKER_GC"] = "0"
        activated = activate_worker_gc("worker_disabled_test")
        self.assertFalse(activated)
        self.assertFalse(get_worker_gc_controller().active)
        self.assertTrue(gc.isenabled())

    def test_periodic_deterministic_step_trigger_and_safety_valve(self) -> None:
        """Under 100%-load serving (no idle windows), periodic lockstep sweeps
        fire strictly on `step % interval == 0` and reclaim cyclic garbage."""
        ctrl = SyncWorkerGCController(
            sync_interval_steps=10,
            idle_interval_s=60.0,
            gen1_every=2,
            gen2_every=4,
        )
        ctrl.activate("dp_rank_0")
        self.assertFalse(gc.isenabled())

        obj = _Cycle()
        ref = weakref.ref(obj)
        del obj

        # Steps 1..9 must not run GC.
        for s in range(1, 10):
            reclaimed = ctrl.on_step()
            self.assertEqual(reclaimed, 0)
            self.assertEqual(ctrl.step_count, s)
            self.assertEqual(ctrl.periodic_sweeps, 0)
            self.assertIsNotNone(ref())

        # Step 10 triggers deterministic gen-0 sweep and reclaims the cycle.
        reclaimed = ctrl.on_step()
        self.assertGreater(reclaimed, 0)
        self.assertEqual(ctrl.step_count, 10)
        self.assertEqual(ctrl.periodic_sweeps, 1)
        self.assertIsNone(ref())

        # Simulate a long-lived cycle promoted to gen-1 during an earlier step,
        # then dropped: the gen-1 escalation tick (sweep #2, step 20) reclaims it.
        promoted = _Cycle()
        pref = weakref.ref(promoted)
        # Promote `promoted` from gen-0 to gen-1 via explicit gen-0 sweep while alive.
        gc.collect(0)
        del promoted
        for _ in range(9):
            ctrl.on_step()
        self.assertIsNotNone(pref())
        ctrl.on_step()  # step 20 -> sweep #2 -> gen-1 escalation
        self.assertEqual(ctrl.periodic_sweeps, 2)
        self.assertIsNone(pref())

        ctrl.deactivate()
        self.assertTrue(gc.isenabled())

    def test_zero_interval_disables_periodic_sweeps_only(self) -> None:
        ctrl = SyncWorkerGCController(
            sync_interval_steps=0,
            idle_interval_s=1.0,
            idle_min_gen0_count=1,
        )
        ctrl.activate("idle_only_test")
        obj = _Cycle()
        ref = weakref.ref(obj)
        del obj

        for _ in range(100):
            self.assertEqual(ctrl.on_step(), 0)
        self.assertEqual(ctrl.periodic_sweeps, 0)
        self.assertIsNotNone(ref())

        # Idle window still acts as safety valve once idle_interval_s elapses.
        now = ctrl._last_idle_mono
        self.assertEqual(ctrl.on_idle(now + 0.5), 0)  # throttled
        self.assertIsNotNone(ref())
        reclaimed = ctrl.on_idle(now + 1.5)
        self.assertGreater(reclaimed, 0)
        self.assertEqual(ctrl.idle_sweeps, 1)
        self.assertIsNone(ref())

        ctrl.deactivate()

    def test_idle_window_trigger_respects_interval(self) -> None:
        os.environ["ATOM_DISABLE_WORKER_GC"] = "1"
        os.environ["ATOM_GC_SYNC_INTERVAL_STEPS"] = "0"
        os.environ["ATOM_GC_IDLE_INTERVAL_S"] = "5.0"

        activate_worker_gc("idle_singleton_test")
        ctrl = get_worker_gc_controller()
        ctrl.idle_min_gen0_count = 1
        t0 = ctrl._last_idle_mono

        c = _Cycle()
        ref = weakref.ref(c)
        del c

        self.assertEqual(worker_gc_on_idle(t0 + 2.0), 0)
        self.assertIsNotNone(ref())
        self.assertGreater(worker_gc_on_idle(t0 + 6.0), 0)
        self.assertIsNone(ref())

    def test_api_server_never_disables_gc_and_workers_wire_safety_valve(self) -> None:
        """Verify Plan B process boundary: frontend HTTP servers NEVER disable
        GC, while EngineCore and ModelRunner wire synchronized worker GC."""
        for rel in (
            "atom/entrypoints/openai/api_server.py",
            "atom/entrypoints/atomesh/server.py",
        ):
            src = (ROOT / rel).read_text(encoding="utf-8")
            self.assertNotIn("activate_worker_gc", src, f"{rel} must not disable GC")
            self.assertNotIn("gc.disable(", src, f"{rel} must not call gc.disable()")

        engine_src = (ROOT / "atom/model_engine/engine_core.py").read_text(
            encoding="utf-8"
        )
        self.assertIn("activate_worker_gc(", engine_src)
        self.assertIn("worker_gc_on_step()", engine_src)
        self.assertIn("worker_gc_on_idle(", engine_src)

        runner_src = (ROOT / "atom/model_engine/model_runner.py").read_text(
            encoding="utf-8"
        )
        self.assertIn("activate_worker_gc(", runner_src)
        self.assertIn("worker_gc_on_step()", runner_src)

        # ModelRunner.freeze_gc_heap must still return non-None (RPC contract).
        tree = ast.parse(runner_src)
        fn = next(
            (
                node
                for cls in tree.body
                if isinstance(cls, ast.ClassDef) and cls.name == "ModelRunner"
                for node in cls.body
                if isinstance(node, ast.FunctionDef) and node.name == "freeze_gc_heap"
            ),
            None,
        )
        self.assertIsNotNone(fn)
        self.assertTrue(
            any(
                isinstance(n, ast.Return) and n.value is not None
                for n in ast.walk(fn)
            )
        )

    def test_block_tables_and_h2d_have_zero_hot_path_closures(self) -> None:
        """AST check: `BlockTableState.stage` and `TrackedBlockTableState._stage_tracked`
        must not create per-step lambdas or nested functions for `after_publish`."""
        bt_src = (ROOT / "atom/utils/block_tables.py").read_text(encoding="utf-8")
        tree = ast.parse(bt_src)
        checked = set()
        for cls in tree.body:
            if not isinstance(cls, ast.ClassDef):
                continue
            for node in cls.body:
                if not isinstance(node, ast.FunctionDef):
                    continue
                if (cls.name, node.name) in {
                    ("BlockTableState", "stage"),
                    ("TrackedBlockTableState", "_stage_tracked"),
                }:
                    checked.add((cls.name, node.name))
                    inner = [
                        n
                        for n in ast.walk(node)
                        if n is not node
                        and isinstance(n, (ast.Lambda, ast.FunctionDef))
                    ]
                    self.assertEqual(
                        inner,
                        [],
                        f"{cls.name}.{node.name} must not allocate per-step closures",
                    )
        self.assertEqual(
            checked,
            {
                ("BlockTableState", "stage"),
                ("TrackedBlockTableState", "_stage_tracked"),
            },
        )

        # Verify env defaults parse cleanly.
        self.assertIsInstance(envs.ATOM_DISABLE_WORKER_GC, bool)
        self.assertEqual(envs.ATOM_GC_SYNC_INTERVAL_STEPS, 2000)
        self.assertEqual(envs.ATOM_GC_IDLE_INTERVAL_S, 15.0)


if __name__ == "__main__":
    unittest.main()
