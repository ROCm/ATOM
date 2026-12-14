# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A producer gives up finished prefills no decode asks for
(``ATOM_PD_UNPULLED_SOURCE_S``), on CPU."""

import pytest
from test_mha_landing import mc  # the connector under the aiter stub


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


@pytest.fixture
def clock(monkeypatch):
    c = Clock()
    monkeypatch.setattr(mc.time, "monotonic", c)
    monkeypatch.setenv("ATOM_PD_UNPULLED_SOURCE_S", "600")
    return c


def producer(pp_rank=0):
    c = object.__new__(mc.MooncakeConnector)
    c.is_producer, c.is_consumer = True, False
    c._init_transfer_state()
    c.pp_rank = pp_rank
    return c


def test_an_unpulled_prefill_is_given_up_and_released(clock):
    c = producer()
    c._track_unpulled(["a", "b"])
    clock.now += 599
    c._expire_unpulled_sources()
    assert c.done_sending == set()
    clock.now += 1
    c._expire_unpulled_sources()
    assert c.done_sending == {"a", "b"}
    # A decode asking now is refused: the blocks may be reused.
    assert c._claim_unpulled("a") is False


def test_a_pulled_prefill_is_never_given_up(clock):
    c = producer()
    c._track_unpulled(["a"])
    assert c._claim_unpulled("a") is True
    clock.now += 10_000
    c._expire_unpulled_sources()
    assert c.done_sending == set()


def test_asked_before_its_completion_is_reported_is_never_clocked(clock):
    # The send process hears of the write request and the READY on two channels.
    c = producer()
    assert c._claim_unpulled("a") is True
    c._track_unpulled(["a"])
    clock.now += 10_000
    c._expire_unpulled_sources()
    assert c.done_sending == set()


def test_a_later_stage_refuses_but_only_stage_0_releases(clock):
    c = producer(pp_rank=2)
    c._track_unpulled(["a"])
    clock.now += 600
    c._expire_unpulled_sources()
    assert c.done_sending == set()
    assert c._claim_unpulled("a") is False


def test_zero_waits_forever(clock, monkeypatch):
    monkeypatch.setenv("ATOM_PD_UNPULLED_SOURCE_S", "0")
    c = producer()
    c._track_unpulled(["a"])
    clock.now += 10_000
    c._expire_unpulled_sources()
    assert c.done_sending == set()
    assert c._claim_unpulled("a") is True


@pytest.fixture
def retire_file(tmp_path, monkeypatch):
    path = tmp_path / "pd_retire"
    monkeypatch.setenv("ATOM_PD_RETIRE_FILE", str(path))
    return path


def test_a_retiring_producer_gives_up_every_unasked_prefill_at_once(clock, retire_file):
    c = producer()
    c._track_unpulled(["a", "b"])
    assert c._claim_unpulled("b") is True  # b is being pulled: it goes on
    c._expire_unpulled_sources()
    assert c.done_sending == set()
    retire_file.touch()
    clock.now += 1  # past the 0.2s look-up interval
    c._expire_unpulled_sources()
    assert c.done_sending == {"a"}
    assert c._claim_unpulled("a") is False


def test_a_retiring_producer_refuses_an_unasked_prefill_on_every_stage(
    clock, retire_file
):
    # No stage has expired it yet: the decode's ask itself is refused.
    stages = [producer(pp_rank=r) for r in range(4)]
    for c in stages:
        c._track_unpulled(["a"])
    retire_file.touch()
    assert [c._claim_unpulled("a") for c in stages] == [False] * 4
    # refused, it is released at once (by the stage that frees sources), not
    # held until a stalled-save sweep long after the switch
    assert [c.done_sending for c in stages] == [{"a"}, set(), set(), set()]
    # a second ask is refused again, and not released twice
    assert stages[0]._claim_unpulled("a") is False
    assert stages[0].done_sending == {"a"}


def test_retiring_with_no_unpulled_clock_still_gives_up(
    clock, retire_file, monkeypatch
):
    monkeypatch.setenv("ATOM_PD_UNPULLED_SOURCE_S", "0")
    c = producer()
    c._track_unpulled(["a"])
    c._expire_unpulled_sources()
    assert c.done_sending == set()
    retire_file.touch()
    clock.now += 1
    c._expire_unpulled_sources()
    assert c.done_sending == {"a"}
