# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""D2H reuse, FIFO lifetime and owned outputs, independent of model imports."""

import gc
import weakref
from contextlib import nullcontext
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest
import torch

from atom.model_engine.output_transfer import (
    _HOST_MIRRORS,
    D2HQueue,
    attach_host_mirror,
    host_mirror,
)
from atom.spec_decode.status import SpecStatusQueue


@pytest.fixture
def fake_cuda(monkeypatch):
    state = SimpleNamespace(
        stream=mock.Mock(), ready=mock.Mock(), allocations=[], events=[]
    )
    original_empty = torch.empty

    def empty(*args, **kwargs):
        pinned = kwargs.pop("pin_memory", False)
        tensor = original_empty(*args, **kwargs)
        if pinned:
            state.allocations.append(tensor)
        return tensor

    def event():
        result = mock.Mock()
        state.events.append(result)
        return result

    monkeypatch.setattr(torch, "empty", empty)
    monkeypatch.setattr(torch.cuda, "Event", event)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: state.stream)
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: nullcontext())
    return state


def assert_owned_output(output, expected, *, status):
    arrays = output if status else (output,)
    rows = (expected[1], expected[0]) if status else (expected,)
    for array, row in zip(arrays, rows, strict=True):
        assert array.flags.owndata and array.base is None
        assert array.dtype == row.dtype
        np.testing.assert_array_equal(array, row)


@pytest.mark.parametrize("status", [False, True])
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_batch_changes_reuse_capacity_and_completion_event(fake_cuda, status, dtype):
    queue = (
        SpecStatusQueue(128, fake_cuda.stream)
        if status
        else D2HQueue(640, fake_cuda.stream)
    )
    saved = []
    for bs in (64, 63, 64, 1, 128, 0):
        shape = (2, bs) if status else (bs, 5)
        source = torch.arange(np.prod(shape), dtype=dtype).reshape(shape)
        queue.send(source, ready=fake_cuda.ready)
        saved.append((queue.receive(), source.numpy()))
    assert len(fake_cuda.allocations) == len(fake_cuda.events) == 1
    assert fake_cuda.allocations[0].numel() == queue.capacity
    assert fake_cuda.events[0].synchronize.call_count == len(saved)
    with pytest.raises(ValueError, match="exceeds capacity"):
        queue.send(torch.empty(queue.capacity + 1, dtype=dtype))
    for output, expected in saved:
        assert_owned_output(output, expected, status=status)


@pytest.mark.parametrize("status", [False, True])
def test_pending_and_received_outputs_survive_slot_reuse(fake_cuda, status):
    queue = (
        SpecStatusQueue(4, fake_cuda.stream)
        if status
        else D2HQueue(8, fake_cuda.stream)
    )
    sources = [torch.arange(8, dtype=torch.int32).view(2, 4) + 20 * i for i in range(3)]
    for source in sources:
        queue.send(source)
    first = queue.receive()
    queue.send(sources[2])
    assert len(fake_cuda.allocations) == 3
    outputs = [first] + [queue.receive() for _ in range(3)]
    assert queue.receive() is None
    del queue
    for output, source in zip(outputs, [*sources, sources[2]], strict=True):
        assert_owned_output(output, source.numpy(), status=status)


def _alive_at_sync(slot, refs):
    """Record, at each copy_done wait, which sources are still referenced."""
    seen = []
    slot.copy_done.synchronize.side_effect = lambda: seen.append(
        [ref() is not None for ref in refs]
    )
    return seen


@pytest.mark.parametrize("status", [False, True])
def test_source_is_held_until_receive_has_waited_for_its_copy(fake_cuda, status):
    """The side-stream copy reads the source after send returns.

    Callers drop fresh sources (the sampler's verdict) right away; the slot
    must keep it until copy_done has been waited on, or the allocator can
    hand the block to the next allocation before a late copy reads it.
    """
    queue = (
        SpecStatusQueue(4, fake_cuda.stream)
        if status
        else D2HQueue(8, fake_cuda.stream)
    )
    source = torch.arange(8, dtype=torch.int32).view(2, 4)
    ref = weakref.ref(source)
    queue.send(source)
    seen = _alive_at_sync(queue._pending[0], [ref])
    del source
    assert ref() is not None
    output = queue.receive()
    assert seen == [[True]]
    assert ref() is None
    assert_owned_output(
        output, np.arange(8, dtype=np.int32).reshape(2, 4), status=status
    )


@pytest.mark.parametrize("status", [False, True])
def test_drain_waits_for_every_pending_copy_before_dropping_it(fake_cuda, status):
    queue = (
        SpecStatusQueue(4, fake_cuda.stream)
        if status
        else D2HQueue(8, fake_cuda.stream)
    )
    sources = [torch.arange(8, dtype=torch.int32).view(2, 4) + i for i in range(3)]
    refs = [weakref.ref(s) for s in sources]
    for source in sources:
        queue.send(source)
    seen = [
        _alive_at_sync(slot, refs[i : i + 1]) for i, slot in enumerate(queue._pending)
    ]
    del source, sources
    queue.drain()
    assert seen == [[[True]]] * 3
    assert all(ref() is None for ref in refs)
    assert queue.receive() is None
    # The drained slots are reused, not reallocated.
    queue.send(torch.zeros((2, 4), dtype=torch.int32))
    assert len(fake_cuda.allocations) == 3


def _mirrored(host_values):
    """A step output with a host mirror (readable once its ready handle completes)."""
    source = torch.zeros_like(host_values)
    ready = mock.Mock()
    attach_host_mirror(source, host_values, ready)
    return source, ready


def test_a_mirrored_slot_waits_on_its_ready_handle_and_makes_no_copy(fake_cuda):
    queue = D2HQueue(16, fake_cuda.stream)
    host = torch.tensor([[1, 2], [3, 4]], dtype=torch.int32)
    source, ready = _mirrored(host)
    done = queue.send(source)
    # no D2H: nothing was recorded or waited on the copy stream
    fake_cuda.stream.wait_stream.assert_not_called()
    assert not fake_cuda.events[0].record.called
    # no D2H copy is enqueued, so a writer of the source has nothing to wait on
    assert done is None
    output = queue.receive()
    ready.synchronize.assert_called_once()
    assert not fake_cuda.events[0].synchronize.called
    assert_owned_output(output, host.numpy(), status=False)
    # the received array is the caller's own, not a view of the host pair
    host.fill_(0)
    assert output.tolist() == [[1, 2], [3, 4]]


def test_mirrored_and_copied_slots_come_out_in_fifo_order(fake_cuda):
    queue = D2HQueue(16, fake_cuda.stream)
    first, first_ready = _mirrored(torch.tensor([1, 1], dtype=torch.int32))
    plain = torch.tensor([2, 2], dtype=torch.int32)  # no mirror: copied as usual
    third, third_ready = _mirrored(torch.tensor([3, 3], dtype=torch.int32))
    for source in (first, plain, third):
        queue.send(source, ready=fake_cuda.ready)
    # the plain source took the D2H copy, the mirrored ones did not
    assert fake_cuda.ready.wait.call_count == 1
    assert [queue.receive().tolist() for _ in range(3)] == [[1, 1], [2, 2], [3, 3]]
    first_ready.synchronize.assert_called_once()
    third_ready.synchronize.assert_called_once()
    assert queue.receive() is None


def test_peek_reads_a_mirrored_slot_from_host_memory(fake_cuda):
    queue = D2HQueue(16, fake_cuda.stream)
    source, ready = _mirrored(torch.tensor([7, 8, 9], dtype=torch.int32))
    queue.send(source)
    assert queue.peek().tolist() == [7, 8, 9]
    assert queue.peek().tolist() == [7, 8, 9]  # left queued
    assert queue.receive().tolist() == [7, 8, 9]
    assert ready.synchronize.call_count == 3


def test_a_source_without_a_mirror_is_copied_and_a_dropped_mirror_is_forgotten(
    fake_cuda,
):
    queue = D2HQueue(16, fake_cuda.stream)
    plain = torch.tensor([5, 6], dtype=torch.int32)
    assert host_mirror(plain) is None
    queue.send(plain, ready=fake_cuda.ready)
    fake_cuda.ready.wait.assert_called_once()
    assert queue.receive().tolist() == [5, 6]
    mirrored, _ = _mirrored(torch.tensor([1, 2], dtype=torch.int32))
    key = id(mirrored)
    assert key in _HOST_MIRRORS
    del mirrored
    gc.collect()
    assert key not in _HOST_MIRRORS


def test_a_slot_reused_after_a_mirror_copies_the_next_plain_source(fake_cuda):
    queue = D2HQueue(16, fake_cuda.stream)
    source, _ = _mirrored(torch.tensor([4, 4], dtype=torch.int32))
    queue.send(source)
    queue.receive()
    plain = torch.tensor([6, 6], dtype=torch.int32)
    queue.send(plain, ready=fake_cuda.ready)
    assert queue.receive().tolist() == [6, 6]
    assert len(fake_cuda.allocations) == 1  # the same slot served both
