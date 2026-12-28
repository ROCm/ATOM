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


def test_an_eager_server_is_capped_after_its_warm_up():
    """It captures no graph, and its launches run ahead of the GPU: the cache
    that needs the cap most. Read from the source: the engine's start needs a GPU."""
    import ast
    import inspect
    from pathlib import Path

    import atom

    source = Path(inspect.getfile(atom)).parent / "model_engine" / "engine_core.py"
    calls = [
        node.args[0].value
        for node in ast.walk(ast.parse(source.read_text()))
        if isinstance(node, ast.Call)
        and getattr(node.func, "attr", "") == "call_func"
        and node.args
        and isinstance(node.args[0], ast.Constant)
    ]
    assert calls.index("cap_torch_allocator") == calls.index("warmup_kv_cache") + 1


@pytest.mark.parametrize("headroom, lifted", [(None, []), ("6", [1.0])])
def test_a_capture_lifts_an_earlier_cap(monkeypatch, headroom, lifted):
    """A recapture (rollout wake) runs without the cap the last one set."""
    import torch

    seen = []
    if headroom is None:
        monkeypatch.delenv("ATOM_TORCH_CAP_HEADROOM_GIB", raising=False)
    else:
        monkeypatch.setenv("ATOM_TORCH_CAP_HEADROOM_GIB", headroom)
    monkeypatch.setattr(
        torch.cuda,
        "set_per_process_memory_fraction",
        lambda fraction, device=None: seen.append(fraction),
    )
    torch_reserved_cap.lift()
    assert seen == lifted


def test_an_eager_server_gives_its_cache_back_before_the_cap(monkeypatch):
    """Past the early limit `forward` empties the cache after its launch, so the
    allocator never has to in the middle of one; below it, and without a cap,
    nothing is given back."""
    from types import SimpleNamespace

    import torch

    monkeypatch.setattr(
        torch.cuda, "mem_get_info", lambda device=None: (34 * GIB, 288 * GIB)
    )
    monkeypatch.setattr(envs, "ATOM_TORCH_CAP_EARLY_GIB", 2.5, raising=False)
    limit = torch_reserved_cap.early_limit(270 / 288)
    assert limit == pytest.approx(267.5 * GIB)
    assert torch_reserved_cap.early_limit(None) is None

    held = {"reserved": 0}
    trace = []
    monkeypatch.setattr(
        torch.cuda, "memory_reserved", lambda device=None: held["reserved"]
    )
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: trace.append("empty"))

    @torch_reserved_cap.gives_unused_cache_back
    def forward(self, batch):
        trace.append(batch)
        return batch

    runner = SimpleNamespace(torch_early_limit=limit)
    for held["reserved"], batch in ((267 * GIB, "a"), (268 * GIB, "b")):
        assert forward(runner, batch) == batch
    assert trace == ["a", "b", "empty"]
    assert forward(SimpleNamespace(torch_early_limit=None), "c") == "c"
    assert trace[-1] == "c"


@pytest.mark.parametrize("free_gib", [34, 1646])
def test_an_absolute_cap_does_not_ask_what_is_free(monkeypatch, free_gib):
    """1,646 GiB free on a 288 GiB device is what a prefill stage read beside a host
    pool: the headroom's cap ends 17 GiB higher there, the absolute one does not move.
    """
    import torch

    seen = []
    monkeypatch.setattr(
        torch.cuda, "mem_get_info", lambda device=None: (free_gib * GIB, 288 * GIB)
    )
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device=None: 190 * GIB)
    monkeypatch.setattr(
        torch.cuda,
        "set_per_process_memory_fraction",
        lambda fraction, device=None: seen.append(fraction),
    )
    monkeypatch.setenv("ATOM_TORCH_CAP_GIB", "270.7")
    monkeypatch.setenv("ATOM_TORCH_CAP_EARLY_GIB", "2.5")
    fraction = torch_reserved_cap.apply_absolute(envs.ATOM_TORCH_CAP_GIB)
    assert seen == [fraction] == [pytest.approx(270.7 / 288)]
    early = torch_reserved_cap.early_limit(fraction)
    assert early == pytest.approx(268.2 * GIB, rel=1e-6)


def test_an_absolute_cap_above_the_device_is_refused(monkeypatch):
    import torch

    monkeypatch.setattr(
        torch.cuda, "mem_get_info", lambda device=None: (34 * GIB, 288 * GIB)
    )
    with pytest.raises(ValueError, match="more than the device"):
        torch_reserved_cap.apply_absolute(300.0)


@pytest.mark.parametrize("absolute, cap_gib", [("0", 252.0), ("270.7", 270.7)])
def test_an_eager_server_takes_the_absolute_cap_if_one_is_set(
    monkeypatch, absolute, cap_gib
):
    """`ModelRunner.cap_torch_allocator` sets one of the two caps, and the early
    limit lies below that one."""
    from types import SimpleNamespace

    import torch
    from aiter_stub import atom_under_stubs

    seen = []
    monkeypatch.setattr(
        torch.cuda, "mem_get_info", lambda device=None: (34 * GIB, 288 * GIB)
    )
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device=None: 190 * GIB)
    monkeypatch.setattr(
        torch.cuda,
        "set_per_process_memory_fraction",
        lambda fraction, device=None: seen.append(("absolute", fraction * 288)),
    )
    monkeypatch.setenv("ATOM_TORCH_CAP_GIB", absolute)
    monkeypatch.setenv("ATOM_TORCH_CAP_EARLY_GIB", "2.5")

    def headroom_cap():
        seen.append(("headroom", 252.0))
        return 252 / 288

    runner = SimpleNamespace(_cap_torch_allocator=headroom_cap)
    with atom_under_stubs() as load:
        model_runner = load("atom.model_engine.model_runner")
        assert model_runner.ModelRunner.cap_torch_allocator(runner) is True
    which = "headroom" if absolute == "0" else "absolute"
    assert seen == [(which, pytest.approx(cap_gib))]
    assert runner.torch_early_limit == pytest.approx((cap_gib - 2.5) * GIB)
