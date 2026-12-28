# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The DSpark verify scheduler's pinned ell staging ring, on a real device:
pinning, and a GPU default device. The GPU-free scheduling core is
tests/test_dspark_scheduler.py."""

import torch as _torch
from test_dspark_scheduler import _FakeSlotEvent, _fresh_scheduler


def test_ell_stage_ring_allocates_on_cpu_under_a_gpu_default_device():
    """The pinned ell ring must survive a non-CPU default device.

    It is first allocated on the warmup forward, and ModelRunner.__init__ only
    resets the default device to "cpu" AFTER _maybe_warmup() returns — so an
    unqualified torch.zeros(..., pin_memory=True) allocates on the GPU and
    raises "Only dense CPU tensors can be pinned", killing every rank at
    startup. Reproduces that context exactly.
    """

    class _StubRunnerCfg:
        max_num_seqs = 8

    class _StubRunner:
        config = _StubRunnerCfg()

    vs = _fresh_scheduler()
    vs.runner = _StubRunner()

    # A `torch.device` context, the device mode `set_default_device` enters,
    # popped on exit: `set_default_device(previous)` would push a second
    # (cpu) mode that every later test in the process runs under.
    with _torch.device("cuda"):
        slot = vs._ell_stage(4)

    assert slot.device.type == "cpu"
    assert slot.is_pinned()
    assert slot.shape == (4,)
    assert vs._ell_stage_ring.shape == (4, 8)
    assert vs._ell_stage_idx == 1
    assert vs._ell_last_slot == 0


def test_ell_stage_never_reuses_a_slot_whose_copy_is_still_in_flight():
    """Rotation alone does not free a slot.

    The ring has _MAX_ELL_INFLIGHT slots and record_ell caps _ell_pending at the
    same number, so once the host runs that many steps ahead the index wraps
    onto a slot whose entry is being evicted -- and evicting the bookkeeping
    tuple does NOT cancel its DMA. Handing the slot out anyway puts two copies
    on one pinned buffer and the reader sees torn values: an ell that is neither
    current nor merely stale, which ragged_verify_len then clamps into a legal
    range and passes downstream. Only a device trap far away shows for it.

    Guard: a busy slot is skipped for a one-off buffer, and the index parks so
    the same slot is retried next step rather than being silently burned.
    _ell_stage allocates pinned memory, which needs a real device.
    """

    class _StubRunnerCfg:
        max_num_seqs = 8

    class _StubRunner:
        config = _StubRunnerCfg()

    vs = _fresh_scheduler()
    vs.runner = _StubRunner()

    # Prime the ring, then mark slot 0's copy as still in flight.
    vs._ell_stage(4)
    assert vs._ell_last_slot == 0
    vs._ell_slot_event[0] = _FakeSlotEvent(landed=False)
    vs._ell_stage_idx = 0

    buf = vs._ell_stage(4)

    assert vs._ell_last_slot is None, "must not claim a busy ring slot"
    assert buf.data_ptr() != vs._ell_stage_ring[0].data_ptr()
    assert vs._ell_stage_idx == 0, "index parks; the slot is retried, not burned"
    assert buf.device.type == "cpu" and buf.is_pinned()

    # Once it lands, the same slot is handed out again.
    vs._ell_slot_event[0] = _FakeSlotEvent(landed=True)
    slot = vs._ell_stage(4)
    assert vs._ell_last_slot == 0
    assert slot.data_ptr() == vs._ell_stage_ring[0].data_ptr()
    assert vs._ell_stage_idx == 1
