# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Real DMA/scatter correctness, asynchronous source reuse."""

import pytest
import torch

from atom.utils.h2d import PublicationError, PublicationOwner
from tests.test_h2d_publication import _publish, buffer, setup


def test_mixed_bytes_padding_dynamic_counts_and_graph_replay():
    owner = PublicationOwner("cuda", torch.cuda.Event())
    layouts = [
        ((5, 3), torch.float32, "rows", 2),
        ((1031,), torch.int64, "elements", 1027),
        ((19,), torch.bool, "bytes", 17),
        ((21,), torch.bfloat16, "bytes", 41),
    ]
    buffers = [
        buffer(*shape, dtype=dtype, device="cuda") for shape, dtype, _, _ in layouts
    ]
    members = [
        owner.bind(b, str(i), unit=layout[2])
        for i, (b, layout) in enumerate(zip(buffers, layouts))
    ]
    group = owner.group("mixed", members)
    assert group.use_packed() == "packed"
    pointers = [b.gpu.data_ptr() for b in buffers]
    expected = [
        torch.full((b.cpu.numel() * b.cpu.element_size(),), 199, dtype=torch.uint8)
        for b in buffers
    ]
    owner.begin()
    _publish(group, [b.capacity for b in members])  # Compile before delayed work.
    owner.finish()
    for b in buffers:
        b.gpu.view(torch.uint8).fill_(199)
    outputs = [torch.empty_like(b.gpu.view(torch.uint8)) for b in buffers]
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for output, b in zip(outputs, buffers):
            output.copy_(b.gpu.view(torch.uint8))
    for step, counts in enumerate(
        (
            [x[3] for x in layouts],
            [0, 3, None, 1],
            [1, None, None, None],
            [None] * 4,
            [b.capacity for b in members],
        )
    ):
        owner.begin()
        for i, b in enumerate(buffers):
            b.cpu.view(torch.uint8).fill_(71 + step + i)
        torch.cuda._sleep(2_000_000)
        _publish(group, counts)
        owner.finish()
        graph.replay()
        # begin() in the next step must wait before the same arena is packed.
        owner.completion.synchronize()
        torch.cuda.synchronize()
        for i, (b, member, count, output) in enumerate(
            zip(buffers, members, counts, outputs)
        ):
            expected[i][: (count or 0) * member.bytes_per_count] = 71 + step + i
            assert torch.equal(output.cpu().flatten(), expected[i])
            assert b.gpu.data_ptr() == pointers[i]
    assert len(group._backend.prefixes) <= 4


def test_packed_arena_reuse_and_atomic_validation():
    owner, a, b, _, _, group = setup("cuda", shape=(1031,))
    assert group.use_packed() == "packed"
    owner.begin()
    _publish(group, (1031, 1031))
    owner.finish()
    observations = []
    for step in range(6):
        owner.begin()
        a.cpu.fill_(step + 11)
        b.cpu.fill_(step + 21)
        header = group._backend.header.copy()
        with pytest.raises(ValueError):
            _publish(group, (17, 1032))
        assert (header == group._backend.header).all()
        torch.cuda._sleep(3_000_000)
        _publish(group, (1031, 1031))
        observations.append((a.gpu.clone(), b.gpu.clone()))
        with pytest.raises(PublicationError, match="republish_reason"):
            _publish(group, (1, None))
        owner.finish()
    owner.completion.synchronize()
    for step, (first, second) in enumerate(observations):
        assert torch.all(first.cpu() == step + 11)
        assert torch.all(second.cpu() == step + 21)


def test_packed_failure_after_dma_poison_retains_arena(monkeypatch):
    owner, a, b, _, _, group = setup("cuda")
    assert group.use_packed() == "packed"
    owner.begin()
    a.cpu.fill_(17)
    b.cpu.fill_(23)

    class FailingLaunch:
        def __getitem__(self, grid):
            def fail(*args, **kwargs):
                raise RuntimeError("scatter enqueue failed")

            return fail

    monkeypatch.setattr(group._backend, "launch", FailingLaunch())
    with pytest.raises(RuntimeError, match="scatter enqueue"):
        _publish(group, (16, 16))
    assert group._backend.host.is_pinned()
    owner.drain()
    with pytest.raises(PublicationError, match="failed"):
        owner.begin()


def test_packed_initializes_with_cuda_as_default_device():
    with torch.device("cuda"):
        owner, a, b, _, _, group = setup("cuda")
        assert group.use_packed() == "packed"
        assert group._backend.host.device.type == "cpu"
        owner.begin()
        a.cpu.fill_(51)
        b.cpu.fill_(61)
        _publish(group, (16, 16))
        owner.finish()
        owner.completion.synchronize()
        assert torch.all(a.gpu.cpu() == 51) and torch.all(b.gpu.cpu() == 61)


@pytest.mark.parametrize("strided", [False, True])
def test_owner_packs_consumer_boundaries_and_keeps_supported_fallback(strided):
    owner, a, b, x, y, producer = setup("cuda")
    c = buffer(16, device="cuda")
    if strided:
        c.cpu, c.gpu = c.cpu[::2], c.gpu[::2]
    z = owner.bind(c, "c")
    consumer = owner.group("consumer", (x, y, z))
    owner.use_packed_transport()
    # Unsupported large groups must not disable packing a supported producer.
    assert consumer.transport == ("direct" if strided else "packed")
    assert producer.transport == ("packed" if strided else "direct")
    assert (producer._backend is None) != (consumer._backend is None)
    owner.begin()
    a.cpu.fill_(11)
    b.cpu.fill_(22)
    c.cpu.fill_(33)
    _publish(consumer, (16, 16, c.cpu.shape[0]))
    result = (a.gpu.clone(), b.gpu.clone(), c.gpu.clone())
    with pytest.raises(PublicationError, match="republish_reason"):
        _publish(producer, (16, 16))
    owner.finish()
    # The producer remains usable independently in the next epoch.
    owner.begin()
    a.cpu.fill_(44)
    b.cpu.fill_(55)
    _publish(producer, (16, 16))
    owner.finish()
    owner.completion.synchronize()
    assert all(torch.all(t.cpu() == v) for t, v in zip(result, (11, 22, 33)))
    assert torch.all(a.gpu.cpu() == 44) and torch.all(b.gpu.cpu() == 55)


def test_a_boundary_another_covers_still_packs():
    """Two phases may publish the same members: the narrower boundary still
    gets its own arena, while a producer group they cover stays direct."""
    owner, a, b, x, y, producer = setup("cuda")
    z = owner.bind(buffer(16, device="cuda"), "c")
    wide = owner.group("prefill_metadata", (x, y, z))
    narrow = owner.group("decode_metadata", (x, y))
    owner.use_packed_transport({"prefill_metadata", "decode_metadata"})
    assert wide.transport == narrow.transport == "packed"
    assert producer.transport == "direct"
    owner.begin()
    a.cpu.fill_(7)
    b.cpu.fill_(8)
    _publish(narrow, (16, 16))
    owner.finish()
    owner.completion.synchronize()
    assert torch.all(a.gpu.cpu() == 7) and torch.all(b.gpu.cpu() == 8)


def test_disjoint_single_member_publications_do_not_borrow_packed_header(monkeypatch):
    owner, a, b, _, _, group = setup("cuda", shape=(8,))
    assert group.use_packed() == "packed"

    def unexpected_wait():
        pytest.fail("a fresh member must not wait for another member's direct DMA")

    monkeypatch.setattr(owner, "_wait_sources", unexpected_wait)
    owner.begin()
    try:
        a.cpu.fill_(17)
        torch.cuda._sleep(3_000_000)
        _publish(group, (8, None))
        first = a.gpu.clone()
        b.cpu.fill_(23)
        _publish(group, (None, 8))
        second = b.gpu.clone()
        with pytest.raises(PublicationError, match="republish_reason"):
            _publish(group, (8, None))
    finally:
        owner.finish()
        owner.completion.synchronize()
    assert first.cpu().tolist() == [17] * 8
    assert second.cpu().tolist() == [23] * 8


def test_direct_member_preserves_an_in_flight_packed_arena():
    owner = PublicationOwner("cuda", torch.cuda.Event())
    buffers = [buffer(8, device="cuda") for _ in range(5)]
    members = [owner.bind(buf, str(i)) for i, buf in enumerate(buffers)]
    group = owner.group("sparse", members)
    assert group.use_packed() == "packed"
    owner.begin()
    _publish(group, (8, 8, None, None, None))  # Compile before delaying the queue.
    owner.finish()
    owner.begin()
    try:
        for i, buf in enumerate(buffers):
            buf.cpu.fill_(11 + i)
        torch.cuda._sleep(3_000_000)
        _publish(group, (8, 8, None, None, None))
        observed = [buf.gpu.clone() for buf in buffers[:2]]
        # Direct DMA can publish a fresh member while the arena is borrowed.
        _publish(group, (None, None, 8, None, None))
        observed.append(buffers[2].gpu.clone())
        # That direct copy must not release the preceding packed source.
        with pytest.raises(PublicationError, match="transport counts are in flight"):
            _publish(group, (None, None, None, 8, 8))
        members[0].acquire_write(republish_reason="finish the earlier packed read")
        _publish(group, (None, None, None, 8, 8))
        observed.extend(buf.gpu.clone() for buf in buffers[3:])
    finally:
        owner.finish()
        owner.completion.synchronize()
    assert [value.cpu().tolist() for value in observed] == [
        [11 + i] * 8 for i in range(5)
    ]


def test_word_copy_matches_the_bytes_at_any_alignment_and_count():
    """Members of every unit, odd byte tails and unaligned destinations (the
    byte path): each destination gets exactly its count's bytes and nothing
    past them, whether its member takes the int64 word copy or not."""
    import random
    from types import SimpleNamespace

    from atom.utils.packed_h2d import PackedCopy

    rng = random.Random(0)
    for _ in range(30):
        members = []
        for _ in range(rng.randint(2, 12)):
            unit = rng.choice([1, 2, 4, 8, 12, 16, 4096])
            count = rng.randint(1, 3000 if unit < 4096 else 40)
            size = unit * count
            offset = rng.choice([0, 0, 16, 1, 3, 8, 4])
            source = torch.randint(0, 255, (size,), dtype=torch.uint8).pin_memory()
            backing = torch.full((size + 64,), 0xAB, dtype=torch.uint8, device="cuda")
            destination = backing[offset : offset + size]
            members.append(
                SimpleNamespace(
                    source=source,
                    destination=destination,
                    capacity=count,
                    bytes_per_count=unit,
                    unit="elements",
                    row_capacity=count,
                    backing=backing,
                    offset=offset,
                    _copy=lambda c, s=source, d=destination, u=unit: d[: c * u].copy_(
                        s[: c * u], non_blocking=True
                    ),
                )
            )
        packed, why = PackedCopy.create(members, torch.device("cuda"))
        assert packed is not None, why
        assert packed.wide.tolist() == [
            int(m.destination.data_ptr() % 16 == 0) for m in members
        ]
        for _ in range(3):
            counts = [
                rng.choice([None, 0, m.capacity, rng.randint(0, m.capacity)])
                for m in members
            ]
            for m in members:
                m.backing.fill_(0xAB)
            torch.cuda.synchronize()
            packed.submit(counts)
            torch.cuda.synchronize()
            for m, count in zip(members, counts):
                n = (count or 0) * m.bytes_per_count
                got = m.backing.cpu()[m.offset : m.offset + m.destination.numel()]
                assert torch.equal(got[:n], m.source[:n])
                assert (got[n:] == 0xAB).all()


class _CountingEvent:
    """A completion event that counts the records the owner puts on the stream."""

    def __init__(self):
        self.event = torch.cuda.Event()
        self.records = 0

    def record(self, stream=None):
        self.records += 1
        self.event.record(stream)

    def synchronize(self):
        self.event.synchronize()


def _counting_setup():
    owner = PublicationOwner("cuda", _CountingEvent())
    a, b = buffer(64, device="cuda"), buffer(64, device="cuda")
    x, y = owner.bind(a, "a"), owner.bind(b, "b")
    group = owner.group("pair", (x, y))
    assert group.use_packed() == "packed"
    return owner, a, b, group


def test_all_packed_epoch_carries_no_event_and_begin_waits_on_the_flag():
    owner, a, b, group = _counting_setup()
    observations = []
    for step in range(5):
        owner.begin()  # waits for the last arena's scatter, whatever lags
        a.cpu.fill_(step + 1)
        b.cpu.fill_(step + 101)
        torch.cuda._sleep(2_000_000)  # the GPU lags the host
        _publish(group, (64, 64))
        observations.append((a.gpu.clone(), b.gpu.clone()))
        owner.finish()
    owner.begin()
    # The host arena is free again here: its DMA and scatter both ran.
    assert group._backend.landed()
    owner.finish()
    torch.cuda.synchronize()
    # Five epochs of packed uploads only: nothing was recorded for them.
    assert owner.completion.records == 1  # the last, empty epoch's
    for step, (first, second) in enumerate(observations):
        assert torch.all(first.cpu() == step + 1)
        assert torch.all(second.cpu() == step + 101)


def test_direct_copy_in_an_epoch_keeps_the_event():
    owner, a, b, group = _counting_setup()
    c = buffer(64, device="cuda")
    z = owner.bind(c, "c")
    owner.begin()
    _publish(group, (64, 64))
    c.cpu.fill_(9)
    c.copy_to_gpu(64)  # a DMA out of c's own source
    owner.finish()
    assert owner.completion.records == 1
    owner.begin()
    owner.finish()
    assert torch.all(c.gpu.cpu() == 9)
    del z


def test_a_single_live_member_is_a_direct_copy_and_keeps_the_event():
    owner, a, b, group = _counting_setup()
    owner.begin()
    a.cpu.fill_(5)
    _publish(group, (64, None))  # one live member: one DMA, no arena
    owner.finish()
    assert owner.completion.records == 1
    owner.begin()
    owner.finish()
    assert torch.all(a.gpu.cpu() == 5)


def test_a_flag_that_never_lands_falls_back_to_an_event(monkeypatch, caplog):
    from atom.utils import h2d

    monkeypatch.setattr(h2d, "FLAG_WAIT_SECONDS", 0.05)
    owner, a, b, group = _counting_setup()
    owner.begin()
    a.cpu.fill_(7)
    b.cpu.fill_(8)
    _publish(group, (64, 64))
    owner.finish()
    assert owner.completion.records == 0
    monkeypatch.setattr(group._backend, "landed", lambda: False)
    with caplog.at_level("WARNING", logger="atom"):
        owner.begin()  # the signal never arrives: an event stands in for it
    assert "landing flag not seen" in caplog.text
    assert owner.completion.records == 1
    owner.finish()
    torch.cuda.synchronize()
    assert torch.all(a.gpu.cpu() == 7) and torch.all(b.gpu.cpu() == 8)


def test_merged_parts_take_one_packed_upload():
    owner = PublicationOwner("cuda", _CountingEvent())
    names = "abcd"
    bufs = {n: buffer(64, device="cuda") for n in names}
    members = {n: owner.bind(bufs[n], n) for n in names}
    first = owner.group("first", (members["a"], members["b"]))
    second = owner.group("second", (members["c"], members["d"]))
    union = owner.merge("union", (first, second))
    for g in (first, second, union):
        assert g.use_packed() == "packed"
    for step in range(3):
        owner.begin()
        for i, n in enumerate(names):
            bufs[n].cpu.fill_(step * 10 + i + 1)
        first.set_counts({"a": 64, "b": 3})
        first.hold()
        second.set_counts({"c": 5, "d": 64})
        union.publish_parts()
        assert first._backend.seq == 0 and second._backend.seq == 0
        assert union._backend.seq == step + 1  # one packed upload a step
        owner.finish()
        torch.cuda.synchronize()
        assert torch.all(bufs["a"].gpu.cpu() == step * 10 + 1)
        assert torch.all(bufs["b"].gpu.cpu()[:3] == step * 10 + 2)
        assert torch.all(bufs["c"].gpu.cpu()[:5] == step * 10 + 3)
        assert torch.all(bufs["d"].gpu.cpu() == step * 10 + 4)
    # All uploads were packed: the epochs recorded no event.
    assert owner.completion.records == 0
