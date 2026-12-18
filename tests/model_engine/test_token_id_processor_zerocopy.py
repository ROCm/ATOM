# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Unit tests for reusable pinned D2H staging and zero-copy token ID processing."""

from __future__ import annotations

import ast
import math
import unittest
import weakref
from collections import deque
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

REPO_ROOT = Path(__file__).resolve().parents[2]
MODEL_RUNNER_PATH = REPO_ROOT / "atom" / "model_engine" / "model_runner.py"

try:
    import numpy as _REAL_NP
    import torch as _REAL_TORCH
except ImportError:
    _REAL_NP = None
    _REAL_TORCH = None


def _reference_process_token_ids(rows_or_1d):
    """Exact reference matching the original tolist -> np.array -> tolist logic."""
    if not rows_or_1d:
        return []
    if isinstance(rows_or_1d[0], list):
        out = []
        for row in rows_or_1d:
            try:
                end = row.index(-1)
            except ValueError:
                end = len(row)
            out.append(tuple(int(v) for v in row[:end]))
        return out
    return [(int(tid),) for tid in rows_or_1d]


# ---------------------------------------------------------------------------
# Lightweight stdlib Tensor/NDArray doubles (used only when torch/numpy absent)
# ---------------------------------------------------------------------------


def _flatten(data):
    if not isinstance(data, list):
        return [data], ()
    if not data:
        return [], (0,)
    if isinstance(data[0], list):
        cols = len(data[0])
        flat = []
        for r in data:
            flat.extend(r)
        return flat, (len(data), cols)
    return list(data), (len(data),)


def _unflatten(flat, shape):
    if len(shape) == 1:
        return list(flat[: shape[0]])
    rows, cols = shape
    return [list(flat[i * cols : (i + 1) * cols]) for i in range(rows)]


class _FakeArray:
    """Minimal 1D/2D NumPy array double sharing underlying flat list storage."""

    def __init__(self, storage, offset, shape, dtype="int32"):
        self._storage = storage
        self._offset = offset
        self.shape = tuple(shape)
        self.ndim = len(self.shape)
        self.dtype = dtype

    def _slice_flat(self):
        n = math.prod(self.shape)
        return self._storage[self._offset : self._offset + n]

    def tolist(self):
        return _unflatten(self._slice_flat(), self.shape)

    def __eq__(self, value):
        flat = [v == value for v in self._slice_flat()]
        return _FakeArray(flat, 0, self.shape, dtype="bool")

    def any(self, axis=None):
        if axis is None:
            return any(self._slice_flat())
        assert axis == 1 and self.ndim == 2
        rows = self.tolist()
        return _FakeArray([any(r) for r in rows], 0, (len(rows),), dtype="bool")

    def argmax(self, axis=1):
        assert axis == 1 and self.ndim == 2
        rows = self.tolist()
        out = []
        for r in rows:
            idx = 0
            for j, val in enumerate(r):
                if val:
                    idx = j
                    break
            out.append(idx)
        return _FakeArray(out, 0, (len(rows),), dtype="int64")


class _FakeDevice:
    def __init__(self, dev_type):
        self.type = dev_type


class _FakeTensor:
    """Minimal CPU/GPU tensor double with shared storage views and copy_."""

    def __init__(
        self,
        storage,
        offset,
        shape,
        dtype="int32",
        device="cpu",
        pin_memory=False,
    ):
        self._storage = storage
        self._offset = offset
        self.shape = tuple(shape)
        self.dtype = dtype
        self.device = _FakeDevice(device)
        self.is_pinned = pin_memory

    def numel(self):
        return math.prod(self.shape)

    def __getitem__(self, slc):
        assert isinstance(slc, slice) and slc.step is None
        start = slc.start or 0
        stop = slc.stop if slc.stop is not None else self.shape[0]
        return _FakeTensor(
            self._storage,
            self._offset + start,
            (max(stop - start, 0),),
            dtype=self.dtype,
            device=self.device.type,
            pin_memory=self.is_pinned,
        )

    def view(self, shape):
        shape = tuple(shape)
        assert math.prod(shape) == self.numel()
        return _FakeTensor(
            self._storage,
            self._offset,
            shape,
            dtype=self.dtype,
            device=self.device.type,
            pin_memory=self.is_pinned,
        )

    def copy_(self, src, non_blocking=False):
        n = self.numel()
        assert n == src.numel()
        self._storage[self._offset : self._offset + n] = src._storage[
            src._offset : src._offset + n
        ]
        return self

    def to(self, device, non_blocking=False):
        n = self.numel()
        return _FakeTensor(
            list(self._storage[self._offset : self._offset + n]),
            0,
            self.shape,
            dtype=self.dtype,
            device=device,
        )

    def clone(self):
        return self.to(self.device.type)

    def numpy(self):
        assert self.device.type == "cpu"
        return _FakeArray(self._storage, self._offset, self.shape, dtype=self.dtype)

    def tolist(self):
        return self.numpy().tolist()

    def data_ptr(self):
        return id(self._storage)


class _FakeEvent:
    def __init__(self, counter):
        counter["events"] += 1
        self.recorded_streams = []
        self.wait_streams = []
        self.sync_count = 0

    def record(self, stream=None):
        self.recorded_streams.append(stream)

    def wait(self, stream=None):
        self.wait_streams.append(stream)

    def synchronize(self):
        self.sync_count += 1


class _FakeGpuDuck:
    """Matches _FakeGpuTensor in existing runner tests (only implements .to)."""

    def __init__(self, cpu_tensor):
        self._cpu = cpu_tensor

    def to(self, device, non_blocking=False):
        return self._cpu.clone()


def _build_env():
    """Build real or fake torch/numpy namespaces with allocation & event counters."""
    stats = {"empty_calls": [], "events": 0}

    if _REAL_TORCH is not None and _REAL_NP is not None:
        orig_empty = _REAL_TORCH.empty

        def tracked_empty(*args, **kwargs):
            stats["empty_calls"].append((args, dict(kwargs)))
            kwargs_no_pin = dict(kwargs)
            kwargs_no_pin["pin_memory"] = False
            return orig_empty(*args, **kwargs_no_pin)

        torch_ns = SimpleNamespace(
            Tensor=_REAL_TORCH.Tensor,
            int32=_REAL_TORCH.int32,
            int64=_REAL_TORCH.int64,
            float32=_REAL_TORCH.float32,
            empty=tracked_empty,
            tensor=lambda data, dtype=None, device="cpu": _REAL_TORCH.tensor(
                data, dtype=dtype or _REAL_TORCH.int32, device="cpu"
            ),
            cuda=SimpleNamespace(
                Event=lambda: _FakeEvent(stats),
                stream=lambda _s: contextmanager(lambda: (yield))(),
            ),
        )
        np_ns = _REAL_NP
    else:
        def tracked_empty(*args, dtype="int32", device="cpu", pin_memory=False):
            stats["empty_calls"].append(
                (args, {"dtype": dtype, "device": device, "pin_memory": pin_memory})
            )
            shape = args[0] if len(args) == 1 and isinstance(args[0], tuple) else args
            n = math.prod(shape)
            return _FakeTensor(
                [0] * n, 0, shape, dtype=dtype, device=device, pin_memory=pin_memory
            )

        def make_tensor(data, dtype="int32", device="cpu"):
            flat, shape = _flatten(data)
            return _FakeTensor(flat, 0, shape, dtype=dtype, device=device)

        def asarray(data, dtype="int64"):
            if isinstance(data, _FakeArray):
                return data
            flat, shape = _flatten(data)
            return _FakeArray(flat, 0, shape, dtype=dtype)

        torch_ns = SimpleNamespace(
            Tensor=_FakeTensor,
            int32="int32",
            int64="int64",
            float32="float32",
            empty=tracked_empty,
            tensor=make_tensor,
            cuda=SimpleNamespace(
                Event=lambda: _FakeEvent(stats),
                stream=lambda _s: contextmanager(lambda: (yield))(),
            ),
        )
        np_ns = SimpleNamespace(
            ndarray=_FakeArray,
            int32="int32",
            int64="int64",
            asarray=asarray,
            zeros=lambda n, dtype="int32": _FakeArray([0] * n, 0, (n,), dtype=dtype),
        )

    return torch_ns, np_ns, stats


def _load_real_classes(torch_ns, np_ns, unpack_fn):
    """Compile real `_PinnedD2HSlot` and selected `tokenIDProcessor` methods."""
    tree = ast.parse(
        MODEL_RUNNER_PATH.read_text(encoding="utf-8"), filename=str(MODEL_RUNNER_PATH)
    )
    slot_cls = next(
        n
        for n in tree.body
        if isinstance(n, ast.ClassDef) and n.name == "_PinnedD2HSlot"
    )
    proc_cls = next(
        n
        for n in tree.body
        if isinstance(n, ast.ClassDef) and n.name == "tokenIDProcessor"
    )
    method_names = {
        "_reset_token_id_slots",
        "send_to_cpu_async",
        "recv_async_output",
        "recv_logprobs",
        "_wait_for_pending_copies",
        "clean",
        "_batch_process_token_ids",
        "prepare_sampled_ids",
        "owes_prev_output",
        "take_prev_output",
    }
    selected = [
        n
        for n in proc_cls.body
        if isinstance(n, ast.FunctionDef) and n.name in method_names
    ]
    self_names = {n.name for n in selected}
    missing = method_names - self_names
    if missing:
        raise AssertionError(f"Missing tokenIDProcessor methods: {missing}")

    stub_proc = ast.ClassDef(
        name="tokenIDProcessor",
        bases=[],
        keywords=[],
        body=selected,
        decorator_list=[],
    )
    mod_ast = ast.Module(body=[slot_cls, stub_proc], type_ignores=[])
    ast.fix_missing_locations(mod_ast)

    class _DummyQueue:
        def __init__(self, *_a, **_kw):
            pass

        def drain(self):
            pass

        def peek(self):
            return None

    ns = {
        "math": math,
        "deque": deque,
        "torch": torch_ns,
        "np": np_ns,
        "D2HQueue": _DummyQueue,
        "SpecStatusQueue": _DummyQueue,
        "ScheduledBatch": object,
        "TokenLogprob": object,
        "unpack_token_logprobs": unpack_fn,
    }
    exec(compile(mod_ast, str(MODEL_RUNNER_PATH), "exec"), ns)
    return ns["_PinnedD2HSlot"], ns["tokenIDProcessor"]


def _batch(req_ids, return_logprobs=None):
    return SimpleNamespace(
        req_ids=list(req_ids),
        total_seqs_num=len(req_ids),
        return_logprobs=(
            list(return_logprobs)
            if return_logprobs is not None
            else [False] * len(req_ids)
        ),
    )


class TestTokenIDProcessorZeroCopy(unittest.TestCase):
    def setUp(self):
        self.torch_ns, self.np_ns, self.stats = _build_env()
        self.unpack_calls = []

        def _fake_unpack(payload, req_ids, token_id_dict, requested):
            if payload is None:
                return None
            # Snapshot payload contents at unpack time to verify anti-aliasing.
            snap = payload.tolist()
            self.unpack_calls.append((snap, list(req_ids), dict(token_id_dict)))
            return {
                rid: snap[i][: len(token_id_dict[rid])]
                for i, rid in enumerate(req_ids)
                if requested[i]
            }

        self.SlotCls, self.ProcCls = _load_real_classes(
            self.torch_ns, self.np_ns, _fake_unpack
        )

    def _new_processor(self, is_deferred_out=True):
        proc = self.ProcCls()
        proc.async_copy_stream = MagicMock(name="async_copy_stream")
        proc._output_request_capacity = 16
        proc.num_spec_tokens = 4
        proc.is_deferred_out = is_deferred_out
        proc.clean()
        return proc

    def test_batch_process_equivalence_across_shapes_and_sentinels(self):
        cases = [
            # Normal 1D decode (single token per req)
            [101, 202, 303, 404],
            [42],
            [-1, 5],  # 1D never truncates -1 (matches original behavior)
            # Speculative k=5 with no rejections
            [[10, 11, 12, 13, 14], [20, 21, 22, 23, 24]],
            # Speculative k=5 with mixed -1 rejections, all -1 row, non-contiguous -1
            [
                [10, 11, -1, -1, -1],
                [20, 21, 22, 23, 24],
                [-1, -1, -1, -1, -1],
                [30, -1, 99, -1, -1],
                [40, 41, 42, 43, -1],
            ],
            # Single-column 2D with and without -1
            [[7], [-1], [9]],
        ]

        for raw in cases:
            expected = _reference_process_token_ids(raw)
            # Test CPU torch.Tensor path (zero-copy .numpy())
            t = self.torch_ns.tensor(raw, dtype=self.torch_ns.int32)
            got_tensor = self.ProcCls._batch_process_token_ids(t)
            self.assertEqual(got_tensor, expected)
            for tup in got_tensor:
                self.assertIsInstance(tup, tuple)
                for elem in tup:
                    self.assertIs(type(elem), int)

            # Test np.ndarray path
            got_arr = self.ProcCls._batch_process_token_ids(t.numpy())
            self.assertEqual(got_arr, expected)

            # Test legacy Python list path
            got_list = self.ProcCls._batch_process_token_ids(raw)
            self.assertEqual(got_list, expected)

        # Empty shapes: (0,), (0, 5), (3, 0)
        for empty_shape, expected in [((0,), []), ((0, 5), []), ((3, 0), [(), (), ()])]:
            t_empty = self.torch_ns.empty(empty_shape, dtype=self.torch_ns.int32)
            self.assertEqual(self.ProcCls._batch_process_token_ids(t_empty), expected)
        self.assertEqual(self.ProcCls._batch_process_token_ids([]), [])

    def test_pinned_buffer_and_event_reuse_in_steady_state(self):
        proc = self._new_processor(is_deferred_out=True)
        self.stats["empty_calls"].clear()
        self.stats["events"] = 0

        # Run 10 deferred speculative decode steps with varying batch sizes <= 6.
        for step in range(10):
            bs = (step % 5) + 2  # 2..6
            req_ids = [step * 100 + i for i in range(bs)]
            rows = [
                [step * 10 + i, step * 10 + i + 1, -1, -1, -1]
                if i % 2 == 0
                else [step * 10 + i + j for j in range(5)]
                for i in range(bs)
            ]
            gpu_ids = self.torch_ns.tensor(rows, dtype=self.torch_ns.int32)
            ready = _FakeEvent({"events": 0})
            out_dict, lp_map = proc.prepare_sampled_ids(_batch(req_ids), gpu_ids, ready)
            self.assertIsNone(lp_map)
            if step == 0:
                self.assertEqual(out_dict, {})
            else:
                prev_bs = ((step - 1) % 5) + 2
                prev_req_ids = [(step - 1) * 100 + i for i in range(prev_bs)]
                prev_rows = [
                    [(step - 1) * 10 + i, (step - 1) * 10 + i + 1, -1, -1, -1]
                    if i % 2 == 0
                    else [(step - 1) * 10 + i + j for j in range(5)]
                    for i in range(prev_bs)
                ]
                expected = dict(
                    zip(prev_req_ids, _reference_process_token_ids(prev_rows))
                )
                self.assertEqual(out_dict, expected)

        # Steady-state double-buffering creates at most 2 CUDA events total!
        self.assertEqual(self.stats["events"], 2)

        # Verify all staging allocations requested pin_memory=True.
        pinned_allocs = [
            kw for _args, kw in self.stats["empty_calls"] if kw.get("pin_memory") is True
        ]
        self.assertGreaterEqual(len(pinned_allocs), 2)

        # After warmup growth (max bs=6 seen), 10 more steps with bs <= 6 do ZERO allocs & ZERO events!
        allocs_before = len(self.stats["empty_calls"])
        events_before = self.stats["events"]
        for step in range(10, 20):
            bs = (step % 5) + 2
            req_ids = [step * 100 + i for i in range(bs)]
            rows = [[step + i + j for j in range(5)] for i in range(bs)]
            gpu_ids = self.torch_ns.tensor(rows, dtype=self.torch_ns.int32)
            proc.prepare_sampled_ids(_batch(req_ids), gpu_ids, _FakeEvent({"events": 0}))
        self.assertEqual(len(self.stats["empty_calls"]), allocs_before)
        self.assertEqual(self.stats["events"], events_before)

    def test_dynamic_shape_growth_and_dtype_change(self):
        proc = self._new_processor(is_deferred_out=True)

        # Step 0: small shape (2, 5) int32
        t0 = self.torch_ns.tensor([[1, 2, -1, -1, -1], [3, 4, 5, -1, -1]], dtype=self.torch_ns.int32)
        proc.prepare_sampled_ids(_batch([1, 2]), t0, _FakeEvent({"events": 0}))

        # Step 1: larger shape (6, 5) int32 -> grows cleanly
        rows1 = [[10 * i + j for j in range(5)] for i in range(6)]
        t1 = self.torch_ns.tensor(rows1, dtype=self.torch_ns.int32)
        out0, _ = proc.prepare_sampled_ids(_batch(list(range(10, 16))), t1, _FakeEvent({"events": 0}))
        self.assertEqual(out0, {1: (1, 2), 2: (3, 4, 5)})

        # Step 2: dtype switch to int64 -> reallocates cleanly
        rows2 = [[100, 101, -1, -1, -1]]
        t2 = self.torch_ns.tensor(rows2, dtype=self.torch_ns.int64)
        out1, _ = proc.prepare_sampled_ids(_batch([99]), t2, _FakeEvent({"events": 0}))
        self.assertEqual(out1, dict(zip(range(10, 16), _reference_process_token_ids(rows1))))

        # Step 3: drain step 2 via take_prev_output
        taken = proc.take_prev_output()
        self.assertIsNotNone(taken)
        self.assertEqual(taken[0], {99: (100, 101)})

    def test_double_buffer_prevents_aliasing_with_logprobs(self):
        """Step N's send_to_cpu_async must NOT overwrite step N-1's buffer before parse."""
        proc = self._new_processor(is_deferred_out=True)

        # Step 0 with logprobs
        ids0 = self.torch_ns.tensor([[11, 12, -1], [13, 14, 15]], dtype=self.torch_ns.int32)
        lp0 = self.torch_ns.tensor([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]], dtype=self.torch_ns.float32)
        b0 = _batch([1, 2], return_logprobs=[True, True])
        out0, lp_map0 = proc.prepare_sampled_ids(b0, ids0, _FakeEvent({"events": 0}), lp0)
        self.assertEqual(out0, {})
        self.assertIsNone(lp_map0)

        # Step 1 sends completely different ids/logprobs BEFORE step 0 is parsed!
        ids1 = self.torch_ns.tensor([[91, 92, 93], [94, -1, -1]], dtype=self.torch_ns.int32)
        lp1 = self.torch_ns.tensor([[9.1, 9.2, 9.3], [9.4, 9.5, 9.6]], dtype=self.torch_ns.float32)
        b1 = _batch([3, 4], return_logprobs=[True, False])
        out1, lp_map1 = proc.prepare_sampled_ids(b1, ids1, _FakeEvent({"events": 0}), lp1)
        self.assertEqual(out1, {1: (11, 12), 2: (13, 14, 15)})
        self.assertEqual(len(lp_map1[1]), 2)
        self.assertEqual(len(lp_map1[2]), 3)
        self.assertAlmostEqual(lp_map1[1][0], 0.1, places=5)
        self.assertAlmostEqual(lp_map1[2][2], 0.6, places=5)

        # Step 2 (no logprobs): parses step 1 cleanly.
        ids2 = self.torch_ns.tensor([[55, -1, -1]], dtype=self.torch_ns.int32)
        out2, lp_map2 = proc.prepare_sampled_ids(_batch([5]), ids2, _FakeEvent({"events": 0}), None)
        self.assertEqual(out2, {3: (91, 92, 93), 4: (94,)})
        self.assertIn(3, lp_map2)
        self.assertNotIn(4, lp_map2)
        self.assertAlmostEqual(lp_map2[3][0], 9.1, places=5)

    def test_multi_inflight_depth_and_clean_synchronizes_all(self):
        proc = self._new_processor(is_deferred_out=True)
        # Queue 3 transfers before receiving any.
        sent = [
            self.torch_ns.tensor([[1, 2], [3, -1]], dtype=self.torch_ns.int32),
            self.torch_ns.tensor([[4, 5], [6, 7]], dtype=self.torch_ns.int32),
            self.torch_ns.tensor([[8, -1], [9, 10]], dtype=self.torch_ns.int32),
        ]
        for t in sent:
            proc.send_to_cpu_async(t, proc.token_ids_cpu, _FakeEvent({"events": 0}))

        # Verify all 3 staging buffers have distinct backing storage.
        ptrs = {entry[0].data_ptr() for entry in proc.token_ids_cpu}
        self.assertEqual(len(ptrs), 3)

        got = [proc.recv_async_output(proc.token_ids_cpu).tolist() for _ in range(3)]
        self.assertEqual(got, [t.tolist() for t in sent])

        # Queue 2 more and verify clean() synchronizes both events and clears pools.
        ev_a = _FakeEvent({"events": 0})
        ev_b = _FakeEvent({"events": 0})
        proc.send_to_cpu_async(sent[0], proc.token_ids_cpu, _FakeEvent({"events": 0}), copy_done=ev_a)
        proc.send_to_cpu_async(sent[1], proc.token_ids_cpu, _FakeEvent({"events": 0}), copy_done=ev_b)
        proc.clean()
        self.assertEqual(ev_a.sync_count, 1)
        self.assertEqual(ev_b.sync_count, 1)
        self.assertEqual(proc.token_ids_cpu, [])
        self.assertEqual(proc.logprobs_cpu, [])

    def test_undeferred_mode_and_duck_typed_gpu_tensor_source_hold(self):
        # Undeferred mode with spec decode + logprobs
        proc_undef = self._new_processor(is_deferred_out=False)
        ids = self.torch_ns.tensor([[1, 2, -1], [3, 4, 5]], dtype=self.torch_ns.int32)
        lp = self.torch_ns.tensor([[0.5, 0.6, 0.7], [0.8, 0.9, 1.0]], dtype=self.torch_ns.float32)
        ret, lp_map = proc_undef.prepare_sampled_ids(
            _batch([10, 20], return_logprobs=[True, False]),
            ids,
            _FakeEvent({"events": 0}),
            lp,
        )
        self.assertEqual(ret, {10: (1, 2), 20: (3, 4, 5)})
        self.assertEqual(list(lp_map.keys()), [10])
        self.assertEqual(len(lp_map[10]), 2)

        # Duck-typed _FakeGpuDuck source is held until recv_async_output syncs copy_done
        proc = self._new_processor(is_deferred_out=True)
        duck = _FakeGpuDuck(self.torch_ns.tensor([7, 8], dtype=self.torch_ns.int32))
        ref = weakref.ref(duck)
        explicit_ev = _FakeEvent({"events": 0})
        events_before = self.stats["events"]
        proc.send_to_cpu_async(duck, proc.token_ids_cpu, _FakeEvent({"events": 0}), copy_done=explicit_ev)
        # Passing explicit copy_done must not allocate a new Event.
        self.assertEqual(self.stats["events"], events_before)
        del duck
        self.assertIsNotNone(ref())
        out = proc.recv_async_output(proc.token_ids_cpu)
        self.assertEqual(explicit_ev.sync_count, 1)
        self.assertIsNone(ref())
        self.assertEqual(out.tolist(), [7, 8])


if __name__ == "__main__":
    unittest.main()
