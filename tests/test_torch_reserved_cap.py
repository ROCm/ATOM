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
    """28 GiB of headroom at 0.95 leaves torch 2.16 GiB: a 10 GiB activation
    peak would OOM at the first full-size prefill, so no cap is set."""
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
