# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Unit tests for the gfx1250 >4-queue side-stream guard and inline Engram event pruning."""

from __future__ import annotations

import contextlib
import importlib.util
import os
import sys
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

REPO_ROOT = Path(__file__).resolve().parents[2]
ENVS_PATH = REPO_ROOT / "atom" / "utils" / "envs.py"
STAGING_PATH = REPO_ROOT / "atom" / "model_ops" / "engram" / "device" / "staging.py"


def _load_module_from_path(module_name: str, path: Path):
    spec = importlib.util.spec_from_file_location(module_name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@contextlib.contextmanager
def _patched_sys_modules(overrides: dict[str, object | None]):
    saved = {name: sys.modules.get(name, None) for name in overrides}
    present = {name for name in overrides if name in sys.modules}
    try:
        for name, mod in overrides.items():
            if mod is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = mod  # type: ignore[assignment]
        yield
    finally:
        for name in overrides:
            if name in present:
                sys.modules[name] = saved[name]  # type: ignore[assignment]
            else:
                sys.modules.pop(name, None)


class _FakeTensor:
    """Minimal tensor stand-in supporting slicing, .view(), .dim(), and .copy_()."""

    def __init__(
        self,
        shape: tuple[int, ...],
        label: str = "t",
        copies: list[object] | None = None,
    ):
        self.shape = shape
        self.label = label
        self.copies: list[object] = [] if copies is None else copies

    def __getitem__(self, key):
        return _FakeTensor(self.shape, f"{self.label}[{key!r}]", self.copies)

    def view(self, *shape):
        return _FakeTensor(shape, self.label)

    def dim(self) -> int:
        return len(self.shape)

    def copy_(self, src):
        self.copies.append(src)
        return self


def _load_staging_module_isolated():
    """Load `atom/model_ops/engram/device/staging.py` with zero external deps and no leaks."""
    fake_torch = types.ModuleType("torch")
    fake_torch.Tensor = object
    fake_torch.cuda = SimpleNamespace(
        current_stream=Mock(),
        stream=lambda _s: contextlib.nullcontext(),
        Stream=Mock,
        Event=Mock,
    )

    fake_hashing = types.ModuleType("atom.model_ops.engram.device.hashing")
    fake_hashing.EngramBatch = object
    fake_hashing.engram_cursor_rows = Mock()
    fake_hashing.engram_snapshot = Mock()

    fake_uva = types.ModuleType("atom.model_ops.engram.device.uva")
    fake_uva.UvaGather = Mock()

    fake_envs = _load_module_from_path("_envs_for_staging_test", ENVS_PATH)
    fake_utils = types.ModuleType("atom.utils")
    fake_utils.envs = fake_envs

    stubs: dict[str, object | None] = {
        "torch": fake_torch,
        "atom": types.ModuleType("atom"),
        "atom.model_ops": types.ModuleType("atom.model_ops"),
        "atom.model_ops.engram": types.ModuleType("atom.model_ops.engram"),
        "atom.model_ops.engram.device": types.ModuleType(
            "atom.model_ops.engram.device"
        ),
        "atom.model_ops.engram.device.hashing": fake_hashing,
        "atom.model_ops.engram.device.uva": fake_uva,
        "atom.utils": fake_utils,
        "atom.utils.envs": fake_envs,
    }
    with _patched_sys_modules(stubs):
        mod = _load_module_from_path("_staging_under_test", STAGING_PATH)
    return mod, fake_torch


class TestGraphSideStreamsDefault(unittest.TestCase):
    def setUp(self):
        self.envs = _load_module_from_path("_envs_under_test", ENVS_PATH)
        self._orig_env = {
            k: os.environ.get(k)
            for k in ("GPU_MAX_HW_QUEUES", "ATOM_GRAPH_SIDE_STREAMS")
        }
        for k in self._orig_env:
            os.environ.pop(k, None)

    def tearDown(self):
        for k, v in self._orig_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        self.envs._runs_on_gfx950.cache_clear()
        self.envs._runs_on_gfx1250.cache_clear()

    @contextlib.contextmanager
    def _with_arch(self, arch: str | None | Exception):
        self.envs._runs_on_gfx950.cache_clear()
        self.envs._runs_on_gfx1250.cache_clear()
        if isinstance(arch, Exception):
            overrides: dict[str, object | None] = {
                "aiter": None,
                "aiter.jit": None,
                "aiter.jit.utils": None,
                "aiter.jit.utils.chip_info": None,
            }
            # Raise ImportError when chip_info is imported by putting a broken module.
            bad_chip = types.ModuleType("aiter.jit.utils.chip_info")

            def _boom():
                raise arch

            bad_chip.get_gfx_runtime = _boom
            overrides["aiter"] = types.ModuleType("aiter")
            overrides["aiter.jit"] = types.ModuleType("aiter.jit")
            overrides["aiter.jit.utils"] = types.ModuleType("aiter.jit.utils")
            overrides["aiter.jit.utils.chip_info"] = bad_chip
        else:
            chip_mod = types.ModuleType("aiter.jit.utils.chip_info")
            chip_mod.get_gfx_runtime = lambda: arch
            overrides = {
                "aiter": types.ModuleType("aiter"),
                "aiter.jit": types.ModuleType("aiter.jit"),
                "aiter.jit.utils": types.ModuleType("aiter.jit.utils"),
                "aiter.jit.utils.chip_info": chip_mod,
            }
        with _patched_sys_modules(overrides):
            try:
                yield
            finally:
                self.envs._runs_on_gfx950.cache_clear()
                self.envs._runs_on_gfx1250.cache_clear()

    def test_gt_4_queues_disables_side_streams_on_gfx950_and_gfx1250_family(self):
        for arch in ("gfx950", "gfx1250", "gfx1250-strict"):
            with self._with_arch(arch):
                for queues in ("5", "8"):
                    os.environ["GPU_MAX_HW_QUEUES"] = queues
                    self.assertEqual(
                        self.envs._graph_side_streams_default(),
                        "0",
                        f"expected '0' for arch={arch} GPU_MAX_HW_QUEUES={queues}",
                    )
                    self.assertFalse(self.envs.ATOM_GRAPH_SIDE_STREAMS)

    def test_unset_or_le_4_queues_keeps_side_streams_enabled(self):
        for arch in ("gfx950", "gfx1250", "gfx1250-strict"):
            with self._with_arch(arch):
                for queues in (None, "", "1", "4", "abc"):
                    if queues is None:
                        os.environ.pop("GPU_MAX_HW_QUEUES", None)
                    else:
                        os.environ["GPU_MAX_HW_QUEUES"] = queues
                    self.assertEqual(
                        self.envs._graph_side_streams_default(),
                        "1",
                        f"expected '1' for arch={arch} GPU_MAX_HW_QUEUES={queues!r}",
                    )
                    self.assertTrue(self.envs.ATOM_GRAPH_SIDE_STREAMS)

    def test_other_archs_and_missing_runtime_keep_side_streams_enabled(self):
        os.environ["GPU_MAX_HW_QUEUES"] = "8"
        for arch in ("gfx942", "gfx90a", None, RuntimeError("no GPU")):
            with self._with_arch(arch):
                self.assertEqual(self.envs._graph_side_streams_default(), "1")
                self.assertTrue(self.envs.ATOM_GRAPH_SIDE_STREAMS)

    def test_explicit_env_override_wins_on_gfx1250(self):
        with self._with_arch("gfx1250-strict"):
            os.environ["GPU_MAX_HW_QUEUES"] = "8"
            os.environ["ATOM_GRAPH_SIDE_STREAMS"] = "1"
            self.assertTrue(self.envs.ATOM_GRAPH_SIDE_STREAMS)

            os.environ["GPU_MAX_HW_QUEUES"] = "4"
            os.environ["ATOM_GRAPH_SIDE_STREAMS"] = "0"
            self.assertFalse(self.envs.ATOM_GRAPH_SIDE_STREAMS)


class TestEngramStagingInlineEvents(unittest.TestCase):
    def setUp(self):
        self.staging_mod, self.fake_torch = _load_staging_module_isolated()

    def _make_staging(
        self, *, with_collective: bool = False, with_tp_fallback: bool = False
    ):
        layer_ids = [2, 5]
        buffers = {
            layer: SimpleNamespace(gpu=_FakeTensor((4, 3), f"buf{layer}"))
            for layer in layer_ids
        }
        tp_group = None
        if with_tp_fallback:
            tp_group = SimpleNamespace(
                all_gather=Mock(return_value=_FakeTensor((4, 6), "tp_gathered"))
            )
        host = SimpleNamespace(
            device="cuda:0",
            layer_ids=layer_ids,
            _tp_group=tp_group,
            local_heads=1,
            head_start=0,
            total_heads=1,
            embed_width=3,
            max_num_tokens=4,
            buffers=buffers,
        )
        s = self.staging_mod.EngramStaging.__new__(self.staging_mod.EngramStaging)
        s.side_programs = 32
        s.host = host
        s.local_width = 3
        s.lookup = _FakeTensor((2 * 4 * 3,), "lookup")
        s.gathered = _FakeTensor((2 * 4 * 3,), "gathered") if with_collective else None
        s.uva = SimpleNamespace(row_ids=_FakeTensor((2, 4), "row_ids"))
        s.gather = Mock()
        s.collective = (
            SimpleNamespace(all_gather_reg=Mock()) if with_collective else None
        )
        s.stream = Mock(name="side_stream")
        s.done = {layer: Mock(name=f"done_{layer}") for layer in layer_ids}
        s.step = SimpleNamespace(served_by_round=False)
        s._served = False
        s._inline = False
        s._snapshot = Mock()
        s._advance_cursor = Mock()
        return s

    @contextlib.contextmanager
    def _forward_env(self, *, is_prefill: bool, single_stream: bool):
        compute = Mock(name="compute_stream")
        self.fake_torch.cuda.current_stream = Mock(return_value=compute)
        self.fake_torch.cuda.stream = lambda _s: contextlib.nullcontext()
        fc_mod = types.ModuleType("atom.utils.forward_context")
        fc_mod.get_forward_context = lambda: SimpleNamespace(
            context=SimpleNamespace(is_prefill=is_prefill)
        )
        fc_mod.graph_records_single_stream = lambda: single_stream
        with _patched_sys_modules({"atom.utils.forward_context": fc_mod}):
            yield compute

    def test_inline_decode_skips_record_and_wait_without_collective(self):
        s = self._make_staging(with_collective=False)
        with self._forward_env(is_prefill=False, single_stream=False) as compute:
            s.start(4)
            self.assertTrue(s._inline)
            s.stream.wait_stream.assert_not_called()
            for layer in s.host.layer_ids:
                self.assertEqual(len(s.host.buffers[layer].gpu.copies), 1)
                s.done[layer].record.assert_not_called()
                s.consume(layer, 4)
            compute.wait_event.assert_not_called()
            s.join()
            compute.wait_stream.assert_not_called()
            s.gather.assert_called_once()

    def test_inline_single_stream_graph_skips_record_and_wait_with_collective(self):
        s = self._make_staging(with_collective=True)
        with self._forward_env(is_prefill=True, single_stream=True) as compute:
            s.start(4)
            self.assertTrue(s._inline)
            s.collective.all_gather_reg.assert_called_once()
            for layer in s.host.layer_ids:
                s.done[layer].record.assert_not_called()
                s.consume(layer, 4)
            compute.wait_event.assert_not_called()
            s.join()
            compute.wait_stream.assert_not_called()

    def test_inline_tp_fallback_still_runs_all_gather_without_wait_event(self):
        s = self._make_staging(with_collective=False, with_tp_fallback=True)
        with self._forward_env(is_prefill=False, single_stream=False) as compute:
            s.start(4)
            self.assertTrue(s._inline)
            s.consume(2, 4)
            compute.wait_event.assert_not_called()
            s.host._tp_group.all_gather.assert_called_once()
            s.done[2].record.assert_not_called()

    def test_prefill_side_stream_preserves_event_sync_without_collective(self):
        s = self._make_staging(with_collective=False)
        with self._forward_env(is_prefill=True, single_stream=False) as compute:
            s.start(4)
            self.assertFalse(s._inline)
            s.stream.wait_stream.assert_called_once_with(compute)
            for layer in s.host.layer_ids:
                s.done[layer].record.assert_called_once_with(s.stream)
                s.consume(layer, 4)
            self.assertEqual(compute.wait_event.call_count, len(s.host.layer_ids))
            compute.wait_event.assert_any_call(s.done[2])
            compute.wait_event.assert_any_call(s.done[5])
            s.join()
            compute.wait_stream.assert_called_once_with(s.stream)

    def test_prefill_side_stream_preserves_event_sync_with_collective(self):
        s = self._make_staging(with_collective=True)
        with self._forward_env(is_prefill=True, single_stream=False) as compute:
            s.start(4)
            self.assertFalse(s._inline)
            s.collective.all_gather_reg.assert_called_once()
            for layer in s.host.layer_ids:
                s.done[layer].record.assert_called_once_with(s.stream)
                s.consume(layer, 4)
            self.assertEqual(compute.wait_event.call_count, len(s.host.layer_ids))
            s.join()
            compute.wait_stream.assert_called_once_with(s.stream)

    def test_alternating_inline_and_prefill_steps_reset_inline_state(self):
        s = self._make_staging(with_collective=False)
        with self._forward_env(is_prefill=False, single_stream=False) as compute_dec:
            s.start(4)
            self.assertTrue(s._inline)
            s.consume(2, 4)
            s.join()
            s.done[2].record.assert_not_called()
            compute_dec.wait_event.assert_not_called()

        with self._forward_env(is_prefill=True, single_stream=False) as compute_pf:
            s.start(4)
            self.assertFalse(s._inline)
            s.consume(2, 4)
            s.join()
            s.done[2].record.assert_called_once_with(s.stream)
            compute_pf.wait_event.assert_called_once_with(s.done[2])
            compute_pf.wait_stream.assert_called_once_with(s.stream)


if __name__ == "__main__":
    unittest.main()
