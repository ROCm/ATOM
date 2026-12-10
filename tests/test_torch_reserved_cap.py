# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""ATOM_TORCH_CAP_HEADROOM_GIB: the allocator fraction that keeps a headroom free."""

import pytest

from atom.utils import envs, torch_reserved_cap

GIB = 1 << 30


def test_the_cap_leaves_the_headroom_beside_what_is_outside_torch():
    total, free, reserved = 288 * GIB, 34 * GIB, 228 * GIB  # 26 GiB outside torch
    f = torch_reserved_cap.cap_fraction(total, free, reserved, 3 * GIB)
    assert f * total == pytest.approx(total - 26 * GIB - 3 * GIB)


def test_no_cap_when_torch_could_not_grow_by_a_gib():
    total, free, reserved = 288 * GIB, 4 * GIB, 250 * GIB
    assert torch_reserved_cap.cap_fraction(total, free, reserved, 3.5 * GIB) is None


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
    f = torch_reserved_cap.apply(3.0)
    assert seen["f"] == f == pytest.approx((288 - 26 - 3) / 288)
