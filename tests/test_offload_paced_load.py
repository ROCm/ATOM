# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""CPU tests for paced tier loads (ATOM_OFFLOAD_PACED_LOAD).

Unpaced, a load enqueues every staging group at once and the device works
through the whole load behind free-event waits; paced, the load thread waits
for each group before it enqueues the next, so the device holds at most one
group of a load ahead of the forward's own host-to-device copies.
"""

from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

from atom.kv_transfer.offload import atom_lmcache_staging as staging
from atom.kv_transfer.offload._block_gpu_connector import BlockGPUConnector
from atom.kv_transfer.offload.atom_lmcache_staging import (
    _PipelineStage,
    run_staged_pipeline,
)


class _FakeStream:
    def __init__(self, name, trace):
        self.name, self._trace = name, trace

    def wait_event(self, event):
        self._trace.append(("wait", self.name, event.name))

    def synchronize(self):
        self._trace.append(("synchronize", self.name))


class _FakeEvent:
    def __init__(self, name, trace):
        self.name, self._trace = name, trace

    def record(self, stream):
        self._trace.append(("record", self.name, stream.name))


def _state(trace):
    return SimpleNamespace(
        staging_buffer=SimpleNamespace(
            tensor=None,
            ready_event=_FakeEvent("ready", trace),
            free_event=_FakeEvent("free", trace),
            free_event_valid=False,
        ),
        stream_ctx=lambda stream: nullcontext(),
    )


def _run(monkeypatch, *, paced, groups=3, shared_stream=False):
    trace = []
    monkeypatch.setattr(
        staging,
        "fence_submitted_work",
        lambda stream: trace.append(("host_fence", stream.name)),
    )
    copy = _FakeStream("copy", trace)
    pack = copy if shared_stream else _FakeStream("pack", trace)
    state = _state(trace)
    run_staged_pipeline(
        state,
        [SimpleNamespace(index=i, nbytes=8) for i in range(groups)],
        stage_a=_PipelineStage(
            copy, lambda group, buf: trace.append(("a", group.index))
        ),
        stage_b=_PipelineStage(
            pack, lambda group, buf: trace.append(("b", group.index))
        ),
        ensure_buffer=lambda _buffer, _nbytes: object(),
        group_nbytes=lambda group: group.nbytes,
        paced=paced,
    )
    return trace, state


def test_paced_pipeline_host_fences_each_group_before_the_next(monkeypatch):
    trace, state = _run(monkeypatch, paced=True)
    work = [t for t in trace if t[0] in ("a", "b", "host_fence")]
    assert work == [
        ("a", 0),
        ("b", 0),
        ("host_fence", "pack"),
        ("a", 1),
        ("b", 1),
        ("host_fence", "pack"),
        ("a", 2),
        ("b", 2),
        ("host_fence", "pack"),
    ]
    # The host fence after a group stands in for the device-side free-event
    # wait before the next one: it is not issued at all.
    assert not [t for t in trace if t[:3] == ("wait", "copy", "free")]
    # Stage B still waits for stage A of the same group on the device.
    assert trace.count(("wait", "pack", "ready")) == 3
    assert state.staging_buffer.free_event_valid is True


def test_unpaced_pipeline_enqueues_every_group_then_fences_once(monkeypatch):
    trace, _ = _run(monkeypatch, paced=False)
    work = [t for t in trace if t[0] in ("a", "b", "host_fence")]
    assert work == [
        ("a", 0),
        ("b", 0),
        ("a", 1),
        ("b", 1),
        ("a", 2),
        ("b", 2),
        ("host_fence", "pack"),
    ]
    assert trace.count(("wait", "copy", "free")) == 2


def test_paced_pipeline_on_one_stream(monkeypatch):
    trace, _ = _run(monkeypatch, paced=True, shared_stream=True)
    assert [t for t in trace if t[0] in ("a", "b", "host_fence")] == [
        ("a", 0),
        ("b", 0),
        ("host_fence", "copy"),
        ("a", 1),
        ("b", 1),
        ("host_fence", "copy"),
        ("a", 2),
        ("b", 2),
        ("host_fence", "copy"),
    ]
    # One stream orders the stages itself: no event handshake.
    assert not [t for t in trace if t[0] in ("wait", "record")]


def test_paced_pipeline_with_no_groups_still_fences(monkeypatch):
    trace, _ = _run(monkeypatch, paced=True, groups=0)
    assert trace == [("host_fence", "pack")]


def test_paced_pipeline_failure_takes_the_recovery_path(monkeypatch):
    trace = []
    monkeypatch.setattr(
        staging,
        "fence_submitted_work",
        lambda stream: trace.append(("host_fence", stream.name)),
    )
    copy, pack = _FakeStream("copy", trace), _FakeStream("pack", trace)
    recovered = []

    def stage_b(group, _buf):
        if group.index == 1:
            raise RuntimeError("unpack failed")

    with pytest.raises(RuntimeError, match="unpack failed"):
        run_staged_pipeline(
            _state(trace),
            [SimpleNamespace(index=i, nbytes=8) for i in range(3)],
            stage_a=_PipelineStage(copy, lambda group, buf: None),
            stage_b=_PipelineStage(pack, stage_b),
            ensure_buffer=lambda _buffer, _nbytes: object(),
            group_nbytes=lambda group: group.nbytes,
            recover_buffer=lambda *args: recovered.append(args) or True,
            paced=True,
        )
    assert len(recovered) == 1
    # Group 0 was fenced; group 2 was never enqueued.
    assert trace.count(("host_fence", "pack")) == 1


def _connector(monkeypatch, *, paced, staging_chunks=8):
    monkeypatch.setenv("OFFLOAD_GPU_STAGING_CHUNKS", str(staging_chunks))
    if paced is None:
        monkeypatch.delenv("ATOM_OFFLOAD_PACED_LOAD", raising=False)
    else:
        monkeypatch.setenv("ATOM_OFFLOAD_PACED_LOAD", str(paced))
    codec = SimpleNamespace(device=torch.device("cpu"), bytes_per_block=1)
    return BlockGPUConnector(codec, block_size=1, chunk_size=2)


def _objs(n):
    memory_objs = [
        SimpleNamespace(tensor=torch.empty(2, dtype=torch.uint8)) for _ in range(n)
    ]
    starts = [2 * i for i in range(n)]
    ends = [2 * i + 2 for i in range(n)]
    return memory_objs, starts, ends, list(range(1, 2 * n + 1))


def _capture(connector):
    calls = []

    def capture(_state, groups, **kwargs):
        calls.append(([len(group.chunks) for group in groups], kwargs))

    connector._run_staged_pipeline = capture
    return calls


@pytest.mark.parametrize(
    ("paced", "sizes", "expect_paced"),
    [
        (None, [8, 3], False),
        ("0", [8, 3], False),
        ("3", [3, 3, 3, 2], True),
        # Never larger than the staging buffer.
        ("32", [8, 3], True),
    ],
)
def test_load_groups_and_pacing_follow_the_knob(
    monkeypatch, paced, sizes, expect_paced
):
    connector = _connector(monkeypatch, paced=paced)
    calls = _capture(connector)
    memory_objs, starts, ends, block_ids = _objs(11)
    connector.batched_to_gpu(memory_objs, starts, ends, block_ids=block_ids)
    assert len(calls) == 1
    got_sizes, kwargs = calls[0]
    assert got_sizes == sizes
    assert kwargs["paced"] is expect_paced
    stats = connector.last_transfer_stats()
    if expect_paced:
        assert stats["paced_groups"] == len(sizes)
    else:
        assert "paced_groups" not in stats


def test_saves_are_not_paced(monkeypatch):
    connector = _connector(monkeypatch, paced="3")
    calls = _capture(connector)
    memory_objs, starts, ends, block_ids = _objs(11)
    connector.batched_from_gpu(memory_objs, starts, ends, block_ids=block_ids)
    got_sizes, kwargs = calls[0]
    assert got_sizes == [8, 3]
    assert not kwargs.get("paced", False)


def test_paced_load_knob(monkeypatch):
    from atom.utils import envs

    monkeypatch.delenv("ATOM_OFFLOAD_PACED_LOAD", raising=False)
    assert envs.ATOM_OFFLOAD_PACED_LOAD == 0
    monkeypatch.setenv("ATOM_OFFLOAD_PACED_LOAD", "")
    assert envs.ATOM_OFFLOAD_PACED_LOAD == 0
    monkeypatch.setenv("ATOM_OFFLOAD_PACED_LOAD", "8")
    assert envs.ATOM_OFFLOAD_PACED_LOAD == 8
    monkeypatch.setenv("ATOM_OFFLOAD_PACED_LOAD", "-1")
    with pytest.raises(ValueError, match="ATOM_OFFLOAD_PACED_LOAD"):
        _ = envs.ATOM_OFFLOAD_PACED_LOAD


def test_connector_built_without_init_is_unpaced():
    # Test doubles build the connector with __new__; the class default holds.
    assert BlockGPUConnector.__new__(BlockGPUConnector)._paced_load_chunks == 0
