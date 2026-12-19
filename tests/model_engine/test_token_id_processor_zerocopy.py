# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Unit tests for reusable pinned D2H staging and zero-copy token ID processing."""

from __future__ import annotations

import weakref
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from aiter_stub import atom_without_aiter

runner_module = None  # bound by `_runner_module` for the whole file


@pytest.fixture(scope="module", autouse=True)
def _runner_module():
    """The real runner module; AITER and Triton are stood in for on a CPU job."""
    global runner_module
    with atom_without_aiter() as load:
        runner_module = load("atom.model_engine.model_runner")
        yield runner_module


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


class _FakeEvent:
    def __init__(self, counter: dict[str, int] | None = None):
        if counter is not None:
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

    def __init__(self, cpu_tensor: torch.Tensor):
        self._cpu = cpu_tensor

    def to(self, device, non_blocking=False):
        return self._cpu.clone()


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


@pytest.fixture
def cpu_env(monkeypatch):
    """Patch CUDA primitives and track pinned host allocations on CPU."""
    stats: dict[str, object] = {
        "empty_calls": [],
        "events": 0,
        "in_copy_stream": False,
        "empty_in_stream": [],
    }
    orig_empty = torch.empty

    def tracked_empty(*args, **kwargs):
        stats["empty_calls"].append((args, dict(kwargs)))
        stats["empty_in_stream"].append(stats["in_copy_stream"])
        kwargs_no_pin = dict(kwargs)
        kwargs_no_pin["pin_memory"] = False
        return orig_empty(*args, **kwargs_no_pin)

    @contextmanager
    def tracked_stream(_stream):
        stats["in_copy_stream"] = True
        try:
            yield
        finally:
            stats["in_copy_stream"] = False

    monkeypatch.setattr(torch, "empty", tracked_empty)
    monkeypatch.setattr(torch.cuda, "Event", lambda: _FakeEvent(stats))
    monkeypatch.setattr(torch.cuda, "stream", tracked_stream)

    unpack_calls = []

    def _fake_unpack(payload, req_ids, token_id_dict, requested):
        if payload is None:
            return None
        # Snapshot payload contents at unpack time to verify anti-aliasing.
        snap = payload.tolist()
        unpack_calls.append((snap, list(req_ids), dict(token_id_dict)))
        return {
            rid: snap[i][: len(token_id_dict[rid])]
            for i, rid in enumerate(req_ids)
            if requested[i]
        }

    monkeypatch.setattr(runner_module, "unpack_token_logprobs", _fake_unpack)

    def make_processor(is_deferred_out: bool = True):
        proc = object.__new__(runner_module.tokenIDProcessor)
        proc.async_copy_stream = MagicMock(name="async_copy_stream")
        proc._output_request_capacity = 16
        proc.num_spec_tokens = 4
        proc.is_deferred_out = is_deferred_out
        proc.clean()
        return proc

    return SimpleNamespace(
        stats=stats,
        unpack_calls=unpack_calls,
        make_processor=make_processor,
    )


def test_batch_process_equivalence_across_shapes_and_sentinels():
    proc_cls = runner_module.tokenIDProcessor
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
        t = torch.tensor(raw, dtype=torch.int32)
        got_tensor = proc_cls._batch_process_token_ids(t)
        assert got_tensor == expected
        for tup in got_tensor:
            assert isinstance(tup, tuple)
            for elem in tup:
                assert type(elem) is int

        # Test np.ndarray path
        got_arr = proc_cls._batch_process_token_ids(t.numpy())
        assert got_arr == expected

        # Test legacy Python list path
        got_list = proc_cls._batch_process_token_ids(raw)
        assert got_list == expected

    # Empty shapes: (0,), (0, 5), (3, 0)
    for empty_shape, expected in [((0,), []), ((0, 5), []), ((3, 0), [(), (), ()])]:
        t_empty = torch.empty(empty_shape, dtype=torch.int32)
        assert proc_cls._batch_process_token_ids(t_empty) == expected
    assert proc_cls._batch_process_token_ids([]) == []


def test_pinned_buffer_and_event_reuse_in_steady_state(cpu_env):
    proc = cpu_env.make_processor(is_deferred_out=True)
    cpu_env.stats["empty_calls"].clear()
    cpu_env.stats["empty_in_stream"].clear()
    cpu_env.stats["events"] = 0

    # Run 10 deferred speculative decode steps with varying batch sizes <= 6.
    for step in range(10):
        bs = (step % 5) + 2  # 2..6
        req_ids = [step * 100 + i for i in range(bs)]
        rows = [
            (
                [step * 10 + i, step * 10 + i + 1, -1, -1, -1]
                if i % 2 == 0
                else [step * 10 + i + j for j in range(5)]
            )
            for i in range(bs)
        ]
        gpu_ids = torch.tensor(rows, dtype=torch.int32)
        out_dict, lp_map = proc.prepare_sampled_ids(
            _batch(req_ids), gpu_ids, _FakeEvent()
        )
        assert lp_map is None
        if step == 0:
            assert out_dict == {}
        else:
            prev_bs = ((step - 1) % 5) + 2
            prev_req_ids = [(step - 1) * 100 + i for i in range(prev_bs)]
            prev_rows = [
                (
                    [(step - 1) * 10 + i, (step - 1) * 10 + i + 1, -1, -1, -1]
                    if i % 2 == 0
                    else [(step - 1) * 10 + i + j for j in range(5)]
                )
                for i in range(prev_bs)
            ]
            expected = dict(zip(prev_req_ids, _reference_process_token_ids(prev_rows)))
            assert out_dict == expected

    # Steady-state double-buffering creates at most 2 CUDA events total.
    assert cpu_env.stats["events"] == 2

    # Verify all staging allocations requested pin_memory=True and were hoisted
    # before entering `with torch.cuda.stream(self.async_copy_stream):`.
    pinned_allocs = [
        kw for _args, kw in cpu_env.stats["empty_calls"] if kw.get("pin_memory") is True
    ]
    assert len(pinned_allocs) >= 2
    assert not any(cpu_env.stats["empty_in_stream"])

    # After warmup growth (max bs=6 seen), 10 more steps with bs <= 6 do ZERO allocs & ZERO events.
    allocs_before = len(cpu_env.stats["empty_calls"])
    events_before = cpu_env.stats["events"]
    for step in range(10, 20):
        bs = (step % 5) + 2
        req_ids = [step * 100 + i for i in range(bs)]
        rows = [[step + i + j for j in range(5)] for i in range(bs)]
        gpu_ids = torch.tensor(rows, dtype=torch.int32)
        proc.prepare_sampled_ids(_batch(req_ids), gpu_ids, _FakeEvent())
    assert len(cpu_env.stats["empty_calls"]) == allocs_before
    assert cpu_env.stats["events"] == events_before


def test_dynamic_shape_growth_and_dtype_change(cpu_env):
    proc = cpu_env.make_processor(is_deferred_out=True)

    # Step 0: small shape (2, 5) int32
    t0 = torch.tensor([[1, 2, -1, -1, -1], [3, 4, 5, -1, -1]], dtype=torch.int32)
    proc.prepare_sampled_ids(_batch([1, 2]), t0, _FakeEvent())

    # Step 1: larger shape (6, 5) int32 -> grows cleanly
    rows1 = [[10 * i + j for j in range(5)] for i in range(6)]
    t1 = torch.tensor(rows1, dtype=torch.int32)
    out0, _ = proc.prepare_sampled_ids(_batch(list(range(10, 16))), t1, _FakeEvent())
    assert out0 == {1: (1, 2), 2: (3, 4, 5)}

    # Step 2: dtype switch to int64 -> reallocates cleanly
    rows2 = [[100, 101, -1, -1, -1]]
    t2 = torch.tensor(rows2, dtype=torch.int64)
    out1, _ = proc.prepare_sampled_ids(_batch([99]), t2, _FakeEvent())
    assert out1 == dict(zip(range(10, 16), _reference_process_token_ids(rows1)))

    # Step 3: drain step 2 via take_prev_output
    taken = proc.take_prev_output()
    assert taken is not None
    assert taken[0] == {99: (100, 101)}


def test_double_buffer_prevents_aliasing_with_logprobs(cpu_env):
    """Step N's send_to_cpu_async must NOT overwrite step N-1's buffer before parse."""
    proc = cpu_env.make_processor(is_deferred_out=True)

    # Step 0 with logprobs
    ids0 = torch.tensor([[11, 12, -1], [13, 14, 15]], dtype=torch.int32)
    lp0 = torch.tensor([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]], dtype=torch.float32)
    b0 = _batch([1, 2], return_logprobs=[True, True])
    out0, lp_map0 = proc.prepare_sampled_ids(b0, ids0, _FakeEvent(), lp0)
    assert out0 == {}
    assert lp_map0 is None

    # Step 1 sends completely different ids/logprobs BEFORE step 0 is parsed.
    ids1 = torch.tensor([[91, 92, 93], [94, -1, -1]], dtype=torch.int32)
    lp1 = torch.tensor([[9.1, 9.2, 9.3], [9.4, 9.5, 9.6]], dtype=torch.float32)
    b1 = _batch([3, 4], return_logprobs=[True, False])
    out1, lp_map1 = proc.prepare_sampled_ids(b1, ids1, _FakeEvent(), lp1)
    assert out1 == {1: (11, 12), 2: (13, 14, 15)}
    assert len(lp_map1[1]) == 2
    assert len(lp_map1[2]) == 3
    assert lp_map1[1][0] == pytest.approx(0.1, abs=1e-5)
    assert lp_map1[2][2] == pytest.approx(0.6, abs=1e-5)

    # Step 2 (no logprobs): parses step 1 cleanly.
    ids2 = torch.tensor([[55, -1, -1]], dtype=torch.int32)
    out2, lp_map2 = proc.prepare_sampled_ids(_batch([5]), ids2, _FakeEvent(), None)
    assert out2 == {3: (91, 92, 93), 4: (94,)}
    assert 3 in lp_map2
    assert 4 not in lp_map2
    assert lp_map2[3][0] == pytest.approx(9.1, abs=1e-5)


def test_multi_inflight_depth_and_clean_synchronizes_all(cpu_env):
    proc = cpu_env.make_processor(is_deferred_out=True)
    # Queue 3 transfers before receiving any.
    sent = [
        torch.tensor([[1, 2], [3, -1]], dtype=torch.int32),
        torch.tensor([[4, 5], [6, 7]], dtype=torch.int32),
        torch.tensor([[8, -1], [9, 10]], dtype=torch.int32),
    ]
    for t in sent:
        proc.send_to_cpu_async(t, proc.token_ids_cpu, _FakeEvent())

    # Verify all 3 staging buffers have distinct backing storage.
    ptrs = {entry[0].data_ptr() for entry in proc.token_ids_cpu}
    assert len(ptrs) == 3

    got = [proc.recv_async_output(proc.token_ids_cpu).tolist() for _ in range(3)]
    assert got == [t.tolist() for t in sent]

    # Queue 2 more and verify clean() synchronizes both events and clears pools.
    ev_a = _FakeEvent()
    ev_b = _FakeEvent()
    proc.send_to_cpu_async(sent[0], proc.token_ids_cpu, _FakeEvent(), copy_done=ev_a)
    proc.send_to_cpu_async(sent[1], proc.token_ids_cpu, _FakeEvent(), copy_done=ev_b)
    proc.clean()
    assert ev_a.sync_count == 1
    assert ev_b.sync_count == 1
    assert proc.token_ids_cpu == []
    assert proc.logprobs_cpu == []


def test_undeferred_mode_and_duck_typed_gpu_tensor_source_hold(cpu_env):
    # Undeferred mode with spec decode + logprobs
    proc_undef = cpu_env.make_processor(is_deferred_out=False)
    ids = torch.tensor([[1, 2, -1], [3, 4, 5]], dtype=torch.int32)
    lp = torch.tensor([[0.5, 0.6, 0.7], [0.8, 0.9, 1.0]], dtype=torch.float32)
    ret, lp_map = proc_undef.prepare_sampled_ids(
        _batch([10, 20], return_logprobs=[True, False]),
        ids,
        _FakeEvent(),
        lp,
    )
    assert ret == {10: (1, 2), 20: (3, 4, 5)}
    assert list(lp_map.keys()) == [10]
    assert len(lp_map[10]) == 2

    # Duck-typed _FakeGpuDuck source is held until recv_async_output syncs copy_done
    proc = cpu_env.make_processor(is_deferred_out=True)
    duck = _FakeGpuDuck(torch.tensor([7, 8], dtype=torch.int32))
    ref = weakref.ref(duck)
    explicit_ev = _FakeEvent()
    events_before = cpu_env.stats["events"]
    proc.send_to_cpu_async(
        duck, proc.token_ids_cpu, _FakeEvent(), copy_done=explicit_ev
    )
    # Passing explicit copy_done must not allocate a new Event.
    assert cpu_env.stats["events"] == events_before
    del duck
    assert ref() is not None
    out = proc.recv_async_output(proc.token_ids_cpu)
    assert explicit_ev.sync_count == 1
    assert ref() is None
    assert out.tolist() == [7, 8]
