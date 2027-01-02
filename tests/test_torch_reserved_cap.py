# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""ATOM_TORCH_CAP_HEADROOM_GIB: the allocator fraction that keeps a headroom free."""

from types import SimpleNamespace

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


def test_an_eager_server_gives_its_cache_back_before_the_cap(monkeypatch):
    """Past the early limit `forward` empties the cache behind its launch, so that the
    allocator need not in the middle of one; below it, and without a cap, never."""
    import torch

    held = [200 * GIB]
    trace = []
    monkeypatch.setattr(
        torch.cuda, "mem_get_info", lambda device=None: (34 * GIB, 288 * GIB)
    )
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device=None: held[0])
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device=None: GIB)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: trace.append("empty"))
    monkeypatch.setattr(
        torch_reserved_cap, "_early", SimpleNamespace(times=0, logged_at=0)
    )
    torch_reserved_cap.give_back_early(270 / 288)
    limit = int((270 - torch_reserved_cap.EARLY_GIB) * GIB)

    @torch_reserved_cap.gives_unused_cache_back
    def forward(runner, batch):
        trace.append(batch)
        return batch

    for held[0], batch in ((limit, "a"), (limit + 1, "b")):
        assert forward(None, batch) == batch
    torch_reserved_cap.give_back_early(None)
    assert forward(None, "c") == "c"
    assert trace == ["a", "b", "empty", "c"]


@pytest.mark.parametrize("free_gib", [34, 1646])
def test_an_absolute_cap_does_not_ask_what_is_free(monkeypatch, free_gib):
    """Beside a large host pool a 288 GiB device can report 1,646 GiB free, and the
    headroom's cap would end above the absolute one. What torch holds past the cap
    goes back first; it refuses a cap below what has to stay."""
    import torch

    seen, held = [], [275 * GIB]
    monkeypatch.setattr(
        torch.cuda, "mem_get_info", lambda device=None: (free_gib * GIB, 288 * GIB)
    )
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device=None: held[-1])
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: held.append(190 * GIB))
    monkeypatch.setattr(
        torch.cuda,
        "set_per_process_memory_fraction",
        lambda fraction, device=None: seen.append(fraction),
    )
    assert torch_reserved_cap.apply_absolute(280.0) == 280 / 288 and len(held) == 1
    assert torch_reserved_cap.apply_absolute(275.0) == 275 / 288 and len(held) == 2
    assert torch_reserved_cap.apply_absolute(270.0) == 270 / 288 and len(held) == 2
    assert seen == [280 / 288, 275 / 288, 270 / 288]
    for refused in (300.0, 189.0):  # above the device, below what torch has to keep
        with pytest.raises(ValueError, match="ATOM_TORCH_CAP_GIB"):
            torch_reserved_cap.apply_absolute(refused)


@pytest.mark.parametrize("switch", [None, "HEADROOM_GIB", "GIB"])
def test_a_capture_lifts_an_earlier_cap(monkeypatch, switch):
    """A recapture (rollout wake) runs without the cap the last one set."""
    import torch

    seen = []
    for name in ("HEADROOM_GIB", "GIB"):
        monkeypatch.setenv(f"ATOM_TORCH_CAP_{name}", "6" if name == switch else "0")
    monkeypatch.setattr(
        torch.cuda,
        "set_per_process_memory_fraction",
        lambda fraction, device=None: seen.append(fraction),
    )
    torch_reserved_cap.lift()
    assert seen == ([1.0] if switch else [])


def test_every_forward_of_an_eager_server_gives_it_back():
    """RapidServe's two processes run forwards of their own."""
    from aiter_stub import atom_under_stubs

    with atom_under_stubs() as load:
        runner = load("atom.model_engine.model_runner")
        for forward in (
            runner.ModelRunner.forward,
            runner.RapidServeModelRunner.forward,
            runner.RapidServeModelRunner.prefill_forward,
        ):
            assert forward.__code__.co_filename == torch_reserved_cap.__file__
