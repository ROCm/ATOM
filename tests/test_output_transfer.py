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
    # no D2H: no slot buffer or event allocated, and nothing queued on the copy stream
    fake_cuda.stream.wait_stream.assert_not_called()
    assert not fake_cuda.allocations and not fake_cuda.events
    # no D2H copy is enqueued, so a writer of the source has nothing to wait on
    assert done is None
    output = queue.receive()
    ready.synchronize.assert_called_once()
    assert not fake_cuda.events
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
    assert len(fake_cuda.allocations) == 1  # mirror allocated no _D2HSlot; plain did


def test_drain_synchronizes_mirrored_slot_without_polluting_free_pool(fake_cuda):
    queue = D2HQueue(None, fake_cuda.stream)
    source, mirror_ready = _mirrored(torch.tensor([4, 5], dtype=torch.int32))
    queue.send(source)
    queue.drain()
    mirror_ready.synchronize.assert_called_once()
    assert len(queue) == 0 and len(queue._free) == 0
    plain = torch.tensor([7, 8], dtype=torch.int32)
    queue.send(plain, ready=fake_cuda.ready)
    assert queue.receive().tolist() == [7, 8]


def test_unbounded_queue_grows_and_reuses_slot_across_shapes_and_dtypes(
    fake_cuda,
):
    queue = D2HQueue(None, fake_cuda.stream)
    assert queue.capacity is None and len(queue) == 0
    # 0-element send allocates floor capacity 1 so a 1-element follow-up reuses it.
    queue.send(torch.empty((0,), dtype=torch.float32), ready=fake_cuda.ready)
    assert queue.receive().shape == (0,)
    queue.send(torch.tensor([5.0], dtype=torch.float32), ready=fake_cuda.ready)
    assert queue.receive().tolist() == [5.0]
    assert len(fake_cuda.allocations) == 1 and len(fake_cuda.events) == 1

    # Larger shapes grow the buffer while reusing the slot event; outputs stay owned.
    s0 = torch.arange(6, dtype=torch.float32).view(2, 3)
    queue.send(s0, ready=fake_cuda.ready)
    out0 = queue.receive()
    assert_owned_output(out0, s0.numpy(), status=False)
    s1 = torch.tensor([[10.0, 20.0, 30.0]], dtype=torch.float32)
    queue.send(s1, ready=fake_cuda.ready)
    assert np.array_equal(out0, s0.numpy()) and np.array_equal(
        queue.receive(), s1.numpy()
    )
    assert len(fake_cuda.allocations) == 2 and len(fake_cuda.events) == 1

    s2 = torch.arange(20, dtype=torch.float32).view(4, 5)
    queue.send(s2, ready=fake_cuda.ready)
    assert np.array_equal(queue.receive(), s2.numpy())
    assert len(fake_cuda.allocations) == 3 and len(fake_cuda.events) == 1

    # Same-shape and smaller-shape dtype changes reallocate without shrinking capacity.
    s3 = torch.arange(20, dtype=torch.float64).view(4, 5)
    queue.send(s3, ready=fake_cuda.ready)
    out3 = queue.receive()
    assert out3.dtype == np.float64 and np.array_equal(out3, s3.numpy())
    assert len(fake_cuda.allocations) == 4 and len(fake_cuda.events) == 1

    s4 = torch.arange(5, dtype=torch.int64).view(1, 5)
    queue.send(s4, ready=fake_cuda.ready)
    assert np.array_equal(queue.receive(), s4.numpy())
    s5 = torch.arange(20, dtype=torch.int64).view(4, 5)
    queue.send(s5, ready=fake_cuda.ready)
    assert np.array_equal(queue.receive(), s5.numpy())
    assert len(fake_cuda.allocations) == 5 and len(fake_cuda.events) == 1


def test_send_none_aligns_optional_transfers_across_peek_receive_and_drain(fake_cuda):
    queue = D2HQueue(None, fake_cuda.stream)
    queue.send_none()
    queue.send(torch.tensor([1.5, 2.5]))
    queue.send_none()
    assert len(queue) == 3 and queue.peek() is None
    assert queue.receive() is None
    assert queue.peek().tolist() == [1.5, 2.5]
    assert queue.receive().tolist() == [1.5, 2.5]
    assert queue.receive() is None and len(queue) == 0

    queue.send_none()
    queue.send(torch.tensor([3.5]))
    queue.send_none()
    queue.drain()
    assert len(queue) == 0 and queue.receive() is None
    assert fake_cuda.events[0].synchronize.call_count == 3


@pytest.mark.parametrize("use_ready", [False, True])
def test_send_orders_wait_copy_and_record_on_copy_stream(
    fake_cuda, monkeypatch, use_ready
):
    order = []
    copy_stream = fake_cuda.stream
    producer = mock.Mock(name="producer_stream")
    ready = fake_cuda.ready
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: producer)
    copy_stream.wait_stream.side_effect = lambda s: order.append(("wait_stream", s))
    ready.wait.side_effect = lambda stream: order.append(("ready_wait", stream))

    orig_copy = torch.Tensor.copy_

    def tracked_copy(self, src, non_blocking=False):
        order.append(("copy_", non_blocking))
        return orig_copy(self, src, non_blocking=non_blocking)

    monkeypatch.setattr(torch.Tensor, "copy_", tracked_copy)

    orig_event = torch.cuda.Event

    def tracked_event():
        ev = orig_event()
        ev.record.side_effect = lambda stream: order.append(("record", stream))
        return ev

    monkeypatch.setattr(torch.cuda, "Event", tracked_event)

    queue = D2HQueue(8, copy_stream)
    done = queue.send(
        torch.tensor([1, 2, 3], dtype=torch.int32),
        ready=ready if use_ready else None,
    )
    assert done is fake_cuda.events[0]
    expected_wait = (
        ("ready_wait", copy_stream) if use_ready else ("wait_stream", producer)
    )
    assert order == [
        expected_wait,
        ("copy_", True),
        ("record", copy_stream),
    ]
