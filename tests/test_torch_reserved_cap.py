# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""ATOM_TORCH_CAP_HEADROOM_GIB: the allocator fraction that keeps a headroom free."""

import pytest

from atom.utils import envs, torch_reserved_cap

GIB = 1 << 30


def test_the_cap_leaves_the_headroom_beside_what_is_outside_torch():
    total, free, reserved = 288 * GIB, 34 * GIB, 228 * GIB  # 26 GiB outside torch
    f = torch_reserved_cap.cap_fraction(total, free, reserved, 3 * GIB, 10 * GIB)
    assert f * total == pytest.approx(total - 26 * GIB - 3 * GIB)


def test_no_cap_when_torch_could_not_grow_by_its_peak():
    total, free, reserved = 288 * GIB, 4 * GIB, 250 * GIB
    assert (
        torch_reserved_cap.cap_fraction(total, free, reserved, 3.5 * GIB, GIB) is None
    )


def test_no_cap_without_a_profiled_peak():
    """No measured activation peak (a process that never profiled, e.g. a
    RapidServe decode one): nothing to size the room by, so no cap."""
    total, free, reserved = 288 * GIB, 34 * GIB, 228 * GIB
    assert torch_reserved_cap.cap_fraction(total, free, reserved, 3 * GIB) is None


def test_off_by_default(monkeypatch):
    monkeypatch.delenv("ATOM_TORCH_CAP_HEADROOM_GIB", raising=False)
    assert envs.ATOM_TORCH_CAP_HEADROOM_GIB == 0
    assert torch_reserved_cap.apply(envs.ATOM_TORCH_CAP_HEADROOM_GIB) is None


def test_apply_sets_the_fraction(monkeypatch):
    import torch

    seen = {}
    monkeypatch.setattr(
        torch.cuda, "mem_get_info", lambda device=None: (34 * GIB, 288 * GIB)
    )
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device=None: 228 * GIB)
    monkeypatch.setattr(
        torch.cuda,
        "set_per_process_memory_fraction",
        lambda fraction, device=None: seen.setdefault("f", fraction),
    )
    f = torch_reserved_cap.apply(3.0, room=10 * GIB)
    assert seen["f"] == f == pytest.approx((288 - 26 - 3) / 288)


def test_no_cap_below_the_profiled_activation_peak():
    """With the device 89.5% used, 28 GiB of headroom leaves torch 2.16 GiB
    above what it has reserved: room for a 2 GiB activation peak, not for a
    10 GiB one, so no cap then."""
    total, free, reserved = 288 * GIB, int(30.16 * GIB), int(232 * GIB)
    assert (
        torch_reserved_cap.cap_fraction(total, free, reserved, 28 * GIB, 2 * GIB)
        is not None
    )
    assert (
        torch_reserved_cap.cap_fraction(total, free, reserved, 28 * GIB, 10 * GIB)
        is None
    )


def test_a_refused_cap_lifts_an_earlier_one(monkeypatch):
    import torch

    seen = []
    monkeypatch.setattr(
        torch.cuda, "mem_get_info", lambda device=None: (4 * GIB, 288 * GIB)
    )
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device=None: 250 * GIB)
    monkeypatch.setattr(
        torch.cuda,
        "set_per_process_memory_fraction",
        lambda fraction, device=None: seen.append(fraction),
    )
    assert torch_reserved_cap.apply(3.5) is None
    assert seen == [1.0]


def test_a_primed_eager_cache_counts_toward_the_peak():
    """A primed mixed prefill-decode cache sits in `reserved`, free and sized
    for the activation peak: the cap needs room only for the peak beyond it."""
    total, free, reserved = 288 * GIB, 30 * GIB, 232 * GIB  # 10 GiB of it primed
    args = (total, free, reserved, 24 * GIB, 10 * GIB)  # cap at reserved + 6 GiB
    assert torch_reserved_cap.cap_fraction(*args) is None
    f = torch_reserved_cap.cap_fraction(*args, cached=10 * GIB)
    assert f * total == pytest.approx(reserved + 6 * GIB)
    assert torch_reserved_cap.cap_fraction(*args, cached=3 * GIB) is None
    # A cache past the peak buys nothing below what torch has reserved.
    below = (total, free, reserved, 31 * GIB, 10 * GIB)
    assert torch_reserved_cap.cap_fraction(*below, cached=20 * GIB) is None


def test_apply_counts_the_primed_cache(monkeypatch):
    import torch

    seen = []
    monkeypatch.setattr(
        torch.cuda, "mem_get_info", lambda device=None: (30 * GIB, 288 * GIB)
    )
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device=None: 232 * GIB)
    allocated = {"now": 222 * GIB}  # 10 GiB free in torch's cache
    monkeypatch.setattr(
        torch.cuda, "memory_allocated", lambda device=None: allocated["now"]
    )
    monkeypatch.setattr(
        torch.cuda,
        "set_per_process_memory_fraction",
        lambda fraction, device=None: seen.append(fraction),
    )
    f = torch_reserved_cap.apply(24.0, room=10 * GIB, cached=10 * GIB)
    assert seen == [f] and f * 288 * GIB == pytest.approx(238 * GIB)
    # Most of that cache taken since priming: it no longer counts.
    allocated["now"] = 230 * GIB
    assert torch_reserved_cap.apply(24.0, room=10 * GIB, cached=10 * GIB) is None


@pytest.mark.parametrize("headroom, warned", [(None, False), ("6", True)])
def test_a_set_switch_that_is_never_applied_warns(
    monkeypatch, caplog, headroom, warned
):
    if headroom is None:
        monkeypatch.delenv("ATOM_TORCH_CAP_HEADROOM_GIB", raising=False)
    else:
        monkeypatch.setenv("ATOM_TORCH_CAP_HEADROOM_GIB", headroom)
    with caplog.at_level("WARNING", logger="atom"):
        torch_reserved_cap.warn_unapplied("eager mode captures no CUDA graphs")
    assert any("no torch cap" in r.message for r in caplog.records) is warned


@pytest.mark.parametrize("applied", [False, True])
def test_a_capture_lifts_the_cap_that_was_applied(monkeypatch, applied):
    """A recapture (rollout wake) runs without the cap the last one set, even
    with the switch at 0 (a memory plan's margin asked for it), and lifts nothing
    when none was set; the next `apply` caps again."""
    import torch

    seen = []
    monkeypatch.delenv("ATOM_TORCH_CAP_HEADROOM_GIB", raising=False)
    monkeypatch.setattr(torch_reserved_cap, "_capped", False)
    monkeypatch.setattr(
        torch.cuda, "mem_get_info", lambda device=None: (34 * GIB, 288 * GIB)
    )
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device=None: 228 * GIB)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device=None: 228 * GIB)
    monkeypatch.setattr(
        torch.cuda,
        "set_per_process_memory_fraction",
        lambda fraction, device=None: seen.append(fraction),
    )
    if applied:
        torch_reserved_cap.apply(3.0, room=10 * GIB)
    torch_reserved_cap.lift()
    torch_reserved_cap.lift()  # once lifted, nothing more to lift
    capped = pytest.approx((288 - 26 - 3) / 288)
    assert seen == ([capped, 1.0] if applied else [])
    torch_reserved_cap.apply(3.0, room=10 * GIB)  # the recapture caps again
    torch_reserved_cap.lift()
    assert seen[-2:] == [capped, 1.0]
