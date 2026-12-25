# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Publication contracts exercised with real host tensors; the delayed-GPU,
stream, graph and device contracts are tests/gpu/test_h2d_publication.py."""

import gc
import sys
import weakref
from concurrent.futures import ThreadPoolExecutor

import pytest
import torch

from atom.utils import CpuGpuBuffer
from atom.utils.h2d import PublicationError, PublicationOwner, PublicationRegistry


def buffer(*shape, dtype=torch.int32, device="cpu"):
    return CpuGpuBuffer(
        *shape,
        dtype=dtype,
        device=device,
        pin_memory=device != "cpu",
        with_numpy=dtype != torch.bfloat16,
    )


def _publish(group, counts, **kwargs):
    """Publish ``group`` at ``counts``, one a member, as its producers would
    have recorded them."""
    group.counts[:] = counts
    group.publish(**kwargs)


def setup(device="cpu", shape=(16,), dtype=torch.int32, unit="rows"):
    owner = PublicationOwner(device, torch.cuda.Event() if device != "cpu" else None)
    a, b = buffer(*shape, dtype=dtype, device=device), buffer(
        *shape, dtype=dtype, device=device
    )
    x, y = owner.bind(a, "a", unit=unit), owner.bind(b, "b", unit=unit)
    group = owner.group("pair", (x, y))
    return owner, a, b, x, y, group


@pytest.mark.parametrize("bad", [-1, 17, 1.5, True])
def test_group_validation_is_atomic_and_retryable(bad):
    owner, a, b, _, _, group = setup()
    owner.begin()
    a.cpu.fill_(11)
    b.cpu.fill_(22)
    group.set_count(a, 8)
    group.set_count(b, bad)
    with pytest.raises((TypeError, ValueError)):
        group.publish()
    assert torch.all(a.gpu == 0) and torch.all(b.gpu == 0)
    # Correct one producer without losing the other producer's staged prefix.
    group.set_count(b, 8)
    group.publish()
    assert torch.all(a.gpu[:8] == 11) and torch.all(a.gpu[8:] == 0)
    assert torch.all(b.gpu[:8] == 22)


def test_a_publish_consumes_its_counts():
    """The next step uploads only what its producers count: a member counted
    in an earlier step is omitted, its destination left alone."""
    owner, a, b, _, _, group = setup()
    owner.begin()
    a.cpu.fill_(11)
    b.cpu.fill_(22)
    group.set_count(a, 8)
    group.set_count(b, 8)
    group.publish()
    assert group.counts == [None, None]
    owner.finish()
    owner.begin()
    a.cpu.fill_(33)
    b.cpu.fill_(44)
    group.set_count(a, 4)
    group.publish()
    assert torch.all(a.gpu[:4] == 33) and torch.all(a.gpu[4:8] == 11)
    assert torch.all(b.gpu[:8] == 22)


def test_direct_and_groups_share_epoch_including_later_phases():
    owner, a, b, x, _, group = setup()
    other = owner.group("other", (x,))
    owner.begin()
    a.copy_to_gpu(8)
    with pytest.raises(PublicationError, match="republish_reason"):
        _publish(group, (8, 8))
    b.copy_to_gpu(8)  # Failed group did not consume b's publication.
    owner.finish()
    owner.resume()
    with pytest.raises(PublicationError, match="republish_reason"):
        _publish(other, (8,))
    with pytest.raises(PublicationError, match="cannot begin"):
        owner.begin()


def test_a_capture_starts_only_on_a_sealed_epoch():
    """A publish does not check capture on the epoch's own stream, so a
    capture checks once, before it starts, that no epoch is open."""
    owner, a, _, _, _, _ = setup()
    owner.check_sealed()
    owner.begin()
    with pytest.raises(PublicationError, match="before graph capture"):
        owner.check_sealed()
    a.copy_to_gpu()
    owner.finish()
    owner.check_sealed()
    owner.resume()
    with pytest.raises(PublicationError, match="before graph capture"):
        owner.check_sealed()


def test_another_thread_cannot_publish_or_resume_the_owner():
    owner, a, _, _, _, _ = setup()
    owner.begin()
    with ThreadPoolExecutor(max_workers=1) as worker:
        with pytest.raises(PublicationError, match="owner thread"):
            worker.submit(a.copy_to_gpu).result()
        a.copy_to_gpu()
        owner.finish()
        with pytest.raises(PublicationError, match="owner thread"):
            worker.submit(owner.resume).result()
    owner.resume()
    with pytest.raises(PublicationError, match="republish_reason"):
        a.copy_to_gpu()


def test_omitted_members_differ_from_explicit_empty_publication():
    owner, a, b, _, _, group = setup()
    owner.begin()
    _publish(group, (None, None))
    _publish(group, (0, None))
    with pytest.raises(PublicationError, match="republish_reason"):
        a.copy_to_gpu(0)
    b.cpu.fill_(22)
    b.copy_to_gpu(8)
    b.gpu.fill_(-88)
    _publish(group, (None, None))
    assert torch.all(b.gpu == -88)


def test_reason_does_not_release_source_and_reacquire_does_not_reset_ledger():
    owner, a, _, x, _, _ = setup()
    owner.begin()
    a.cpu.fill_(11)
    a.copy_to_gpu()
    first = a.gpu.clone()
    with pytest.raises(PublicationError, match="acquire_write"):
        a.copy_to_gpu(republish_reason="publish postprocess correction")
    with pytest.raises(PublicationError, match="republish_reason"):
        x.acquire_write()
    x.acquire_write(republish_reason="publish postprocess correction").fill_(22)
    with pytest.raises(PublicationError, match="republish_reason"):
        a.copy_to_gpu()
    a.copy_to_gpu(republish_reason="publish postprocess correction")
    assert torch.all(first == 11) and torch.all(a.gpu == 22)


def test_aliases_rejected_across_owners_but_disjoint_regions_allowed():
    registry = PublicationRegistry()
    owner = PublicationOwner("cpu", registry=registry)
    other = PublicationOwner("cpu", registry=registry)
    a, b = buffer(16), buffer(8)
    a.cpu, a.gpu = a.cpu[:8], a.gpu[:8]
    owner.bind(a, "a")
    b.gpu = a.gpu[2:6]
    b.cpu = b.cpu[:4]
    with pytest.raises(ValueError, match="destination overlaps"):
        other.bind(b, "alias")
    c, d = buffer(16), buffer(16)
    d.cpu, d.gpu = c.cpu[8:], c.gpu[8:]
    c.cpu, c.gpu = c.cpu[:8], c.gpu[:8]
    owner.bind(c, "left")
    other.bind(d, "right")


def test_shared_host_arena_cannot_be_registered_with_independent_reuse_state():
    registry = PublicationRegistry()
    one, two = PublicationOwner("cpu", registry=registry), PublicationOwner(
        "cpu", registry=registry
    )
    a, b = buffer(16), buffer(16)
    b.cpu = a.cpu
    one.bind(a, "a")
    with pytest.raises(ValueError, match="source overlaps"):
        two.bind(b, "b")


def test_duplicate_destination_in_group_rejected():
    owner, _, _, x, _, _ = setup()
    with pytest.raises(ValueError, match="destination twice"):
        owner.group("duplicate", (x, x))


@pytest.mark.parametrize(
    "dtype", [torch.int32, torch.int64, torch.float32, torch.bfloat16, torch.bool]
)
def test_mixed_representation_is_bitwise_and_tail_preserved(dtype):
    owner, a, _, _, _, group = setup(shape=(7,), dtype=dtype, unit="bytes")
    src = a.cpu.view(torch.uint8)
    dst = a.gpu.view(torch.uint8)
    src.copy_(torch.arange(src.numel(), dtype=torch.uint8) * 31)
    dst.fill_(197)
    owner.begin()
    _publish(group, (src.numel() - 1, None))
    assert torch.equal(src[:-1], dst[:-1])
    assert dst[-1] == 197


def test_rows_and_flat_prefix_are_distinct_and_legacy_copy_keeps_rows():
    owner, a, b, _, _, group = setup(shape=(3, 16), unit="elements")
    a.cpu.fill_(11)
    b.cpu.fill_(22)
    owner.begin()
    _publish(group, (3 * 5, None))
    b.copy_to_gpu(1)
    assert torch.all(a.gpu.flatten()[:15] == 11)
    assert torch.all(a.gpu.flatten()[15:] == 0)
    assert torch.all(b.gpu[0] == 22) and torch.all(b.gpu[1:] == 0)


def test_noncontiguous_direct_does_not_copy_unselected_columns():
    owner = PublicationOwner("cpu")
    a = buffer(3, 8)
    backing = a.gpu
    a.cpu, a.gpu = a.cpu[:, ::2], a.gpu[:, ::2]
    a.cpu.fill_(11)
    owner.bind(a, "strided")
    owner.begin()
    a.copy_to_gpu(2)
    assert torch.all(backing[:2, ::2] == 11)
    assert torch.all(backing[:, 1::2] == 0) and torch.all(backing[2] == 0)


def test_partial_enqueue_poison_prevents_next_forward(monkeypatch):
    owner, a, b, _, y, group = setup()
    owner.begin()
    a.cpu.fill_(11)
    b.cpu.fill_(22)

    def fail(count):
        raise RuntimeError("injected enqueue failure")

    monkeypatch.setattr(y, "_copy", fail)
    with pytest.raises(RuntimeError, match="injected"):
        _publish(group, (8, 8))
    assert torch.all(a.gpu[:8] == 11) and torch.all(b.gpu == 0)
    owner.drain()
    with pytest.raises(PublicationError, match="failed"):
        owner.begin()
    with pytest.raises(PublicationError, match="failed"):
        _publish(group, (None, None))


@pytest.mark.parametrize("failure_phase", ["begin", "finish", "acquire"])
def test_completion_failure_poison_prevents_source_reuse(failure_phase):
    class Completion:
        fail = False

        def synchronize(self):
            if self.fail:
                raise RuntimeError("event failed")

        def record(self, stream):
            if self.fail:
                raise RuntimeError("event failed")

    owner, a, _, binding, _, group = setup()
    event = owner.completion = Completion()
    if failure_phase != "begin":
        owner.begin()
        a.copy_to_gpu()
    event.fail = True
    with pytest.raises(RuntimeError, match="event failed"):
        if failure_phase == "begin":
            owner.begin()
        elif failure_phase == "finish":
            owner.finish()
        else:
            binding.acquire_write(republish_reason="update after first consumer")
    owner.drain()
    with pytest.raises(PublicationError, match="failed"):
        owner.begin()
    with pytest.raises(PublicationError, match="failed"):
        _publish(group, (None, None))


def test_strong_reference_and_binding_replacement():
    owner, a, _, _, _, group = setup()
    ref = weakref.ref(a.cpu)
    owner.begin()
    with pytest.raises(PublicationError, match="bound metadata storage is fixed"):
        a.cpu = torch.ones_like(a.cpu)
    gc.collect()
    assert ref() is not None
    _publish(group, (8, None))


def test_transport_selection_preserves_fallback_and_owner_lifecycle(monkeypatch):
    owner, a, _, _, _, group = setup()
    # CPU-only users must not import the Triton backend, even when requested.
    monkeypatch.setitem(sys.modules, "atom.utils.packed_h2d", None)
    assert group.use_packed() == "direct"
    assert group.fallback_reason and group._backend is None
    owner.begin()
    a.cpu.fill_(31)
    _publish(group, (8, None))
    with pytest.raises(PublicationError, match="during initialization"):
        group.use_packed()
    with pytest.raises(PublicationError, match="republish_reason"):
        _publish(group, (8, None))
    assert torch.all(a.gpu[:8] == 31) and torch.all(a.gpu[8:] == 0)


@pytest.mark.parametrize("ready", [False, True])
def test_v41_step_reuses_published_query_metadata_or_builds_its_own(ready):
    """Ready: the step's query metadata went up already
    (`prepare_query_metadata`) and the step only reads it. Not ready (a row
    domain's buffers, an isolated caller's): the step builds and publishes
    both. Either way each goes up once."""
    from atom.model_ops.attentions.deepseek_v41.metadata import (
        RequestSpan,
        prepare_batch_step,
    )

    owner = PublicationOwner("cpu")
    buffers = {
        "positions": buffer(8),
        "cu_seqlens_q": buffer(4),
        "batch_id_per_q_token": buffer(8),
        "block_tables": buffer(3, 2),
    }
    cu, batches = buffers["cu_seqlens_q"], buffers["batch_id_per_q_token"]
    owner.bind(cu, "cu_seqlens_q")
    owner.bind(batches, "batch_id_per_q_token")
    owner.begin()
    expected_cu = [0, 2, 5, 5]
    expected_ids = [0, 0, 1, 1, 1, -1, -1, -1]
    if ready:
        cu.cpu.copy_(torch.tensor(expected_cu, dtype=torch.int32))
        batches.cpu.copy_(torch.tensor(expected_ids, dtype=torch.int32))
        cu.copy_to_gpu()
        batches.copy_to_gpu()
    step = prepare_batch_step(
        [RequestSpan(1, 0, 0, 2, 0), RequestSpan(2, 0, 2, 3, 1)],
        "cpu",
        block_tables=[(0,), (1,)],
        buffers=buffers,
        running_bs=3,
        running_tokens=8,
        query_prefix_ready=ready,
    )
    assert step.cu_seqlens_q.tolist() == expected_cu
    assert step.batch_ids.tolist() == expected_ids
    for staged in (cu, batches):
        with pytest.raises(PublicationError, match="republish_reason"):
            staged.copy_to_gpu()


@pytest.mark.parametrize("unit", ["rows", "elements", "bytes"])
def test_repeated_and_changing_prefixes_preserve_contents_and_tail(unit):
    owner, a, _, binding, _, _ = setup(shape=(7, 3), unit=unit)
    expected = torch.zeros_like(a.cpu)
    width = {"rows": 1, "elements": 3, "bytes": 12}[unit]
    for step, rows in enumerate((1, 2, 3, 4, 5, 6, 2, 2, 0, 7), 1):
        owner.begin()
        a.cpu.fill_(step)
        _publish(binding._single, (rows * width,))
        owner.finish()
        expected[:rows] = step
        assert torch.equal(a.gpu.cpu(), expected)


def test_single_member_failure_poison_and_invalid_counts_are_retryable(monkeypatch):
    owner, a, _, binding, _, _ = setup()
    owner.begin()
    for counts, reasons in (((8,), ()), ((True,), None)):
        with pytest.raises((ValueError, TypeError)):
            _publish(binding._single, counts, republish_reasons=reasons)
    assert binding._epoch != owner.epoch and torch.all(a.gpu == 0)

    def fail(count):
        raise RuntimeError("injected single enqueue failure")

    monkeypatch.setattr(binding, "_copy", fail)
    with pytest.raises(RuntimeError, match="single enqueue"):
        a.copy_to_gpu(8)
    with pytest.raises(PublicationError, match="failed"):
        _publish(binding._single, (None,))


def test_a_half_staged_step_that_is_sealed_leaves_the_owner_usable_a_failed_one_does_not():
    """What a CUDA graph capture relies on when the synthetic step it stages cannot be
    built (`ModelRunner._build_capture`): sealing the step keeps the owner usable, the
    next `begin` waits for the copies it queued; `fail` needs the owner rebuilt."""
    owner, a = setup()[:2]
    owner.begin()
    a.np[:4] = 7  # the step is being staged, and then cannot be built

    owner.finish()

    owner.begin()  # the next step (an eager forward, a later capture) starts
    owner.finish()

    owner.begin()
    owner.fail()  # a real step half published
    with pytest.raises(PublicationError, match="cannot begin: owner is failed"):
        owner.begin()


def test_set_counts_valid_and_atomic_on_unknown_member():
    owner, (a, b, c) = PublicationOwner("cpu"), (buffer(16), buffer(16), buffer(16))
    g = owner.group("t", (owner.bind(a, "a"), owner.bind(b, "b"), owner.bind(c, "c")))
    owner.begin()
    a.cpu.fill_(11)
    c.cpu.fill_(33)
    g.set_counts({"a": 4, "c": 8})
    with pytest.raises(KeyError, match=r"not members: \['missing'\]"):
        g.set_counts({"b": 6, "missing": 1})
    assert g.counts == [4, None, 8]
    g.publish()
    assert torch.all(a.gpu[:4] == 11) and torch.all(b.gpu == 0)
    assert torch.all(c.gpu[:8] == 33)


def test_packed_h2d_helpers_single_active_and_prefix_fifo():
    from types import SimpleNamespace as NS

    import numpy as np
    from aiter_stub import atom_without_aiter

    from atom.utils.h2d import RowPlan

    with atom_without_aiter() as load:
        ph = load("atom.utils.packed_h2d")
        assert all(ph._pad16(n) == -(-n // 16) * 16 for n in range(65))
        got = [ph._single_active(x) for x in ([], [None, 0], [None, 5, 0], [3, 4])]
        assert got == [-1, -1, 1, -1]
        cap, step, copies, launches = ph._PREFIX_CACHE, ph._PLANNED_DMA_STEP, [], [0]
        assert cap == 64

        class _K:
            def __getitem__(self, g):
                launches[0] += 1
                return lambda *a, **k: None

        arena, pc, k = (cap + 2) * step, ph.PackedCopy(), _K()
        host = torch.zeros(arena, dtype=torch.uint8)
        m0 = NS(bytes_per_count=4, _copy=lambda c: copies.append((0, c)))
        m1 = NS(bytes_per_count=4, _copy=lambda c: copies.append((1, c)))
        pc.capacity, pc.header_bytes, pc.row_header_bytes = arena, 32, 64
        pc.members, pc.host, pc.device = (m0, m1), host, host.clone()
        pc.arena, pc.payload = host.numpy(), memoryview(host.numpy())
        pc.header = host[:32].view(torch.int64).numpy()
        pc.row_header = host[:64].view(torch.int64).numpy()
        pc.sources = (memoryview(np.zeros(arena, np.uint8)),) * 2
        pc.rows = (np.zeros((2, 16), np.uint8), None)
        pc.pitches = torch.tensor([16, 0], dtype=torch.int64)
        pc.destinations = torch.zeros(2, dtype=torch.int64)
        pc.wide = torch.ones(2, dtype=torch.int32)
        pc.plans, pc.prefixes, pc.planned_prefixes = [None, None], {}, {}
        pc.kernel = pc.launch = pc.row_kernel = pc.row_launch = k
        rp = RowPlan(np.array([0], np.int32), 16)
        assert not pc.submit([4, 0]) and copies == [(0, 4)] and launches == [0]
        pc.plan_rows(0, rp)
        assert not pc.submit([0, 4]) and copies == [(0, 4), (1, 4)] and launches == [0]
        for j in range(1, cap + 2):
            pc.submit([4 * j, 4])
            pc.plan_rows(0, rp)
            pc.submit([1, (j - 1) * (step // 4) + 1])
        assert len(pc.prefixes) == cap and 64 not in pc.prefixes and 80 in pc.prefixes
        assert len(pc.planned_prefixes) == cap
        assert step not in pc.planned_prefixes and 2 * step in pc.planned_prefixes
