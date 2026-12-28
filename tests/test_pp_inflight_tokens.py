# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""How many batches the PP head keeps in flight (ATOM_PP_MAX_INFLIGHT, ATOM_PP_INFLIGHT_TOKENS). CPU only."""

from types import SimpleNamespace

import pytest
from aiter_stub import stubbed_aiter

from atom.utils import envs


@pytest.fixture(scope="module")
def core():
    """`pp_engine_core`, imported against stand-ins for AITER."""
    with stubbed_aiter("aiter.ops", "aiter.ops.communication"):
        from atom.model_engine import pp_engine_core

        yield pp_engine_core


def _head(sizes, *, most=24, tokens=0, stages=8):
    batches = [(SimpleNamespace(total_tokens_num=n), {}, True) for n in sizes]
    head = SimpleNamespace(_in_flight=batches, pp_max_inflight=most, pp_size=stages)
    head.pp_inflight_tokens = tokens
    return head


def _launched(core, size, **kw):
    """How many batches of `size` tokens the head launches into an empty pipeline."""
    head = _head([], **kw)
    while core.pipeline_has_room(head):
        head._in_flight.append((SimpleNamespace(total_tokens_num=size), {}, True))
    return len(head._in_flight)


def test_without_the_token_bound_only_the_number_counts(core):
    assert _launched(core, 16384, most=12) == 12
    assert _launched(core, 1, most=12) == 12
    head = SimpleNamespace(_in_flight=[], pp_max_inflight=1, pp_size=8)
    assert core.pipeline_has_room(head)  # a head from before the bound existed


def test_full_batches_stop_at_the_tokens_and_short_ones_at_the_number(core):
    full = _launched(core, 16384, tokens=200_000)
    assert full == -(-200_000 // (16384 + core.PP_BATCH_TOKENS)) == 11
    assert _launched(core, 300, tokens=200_000) == 24
    # Between the two: more than of full ones, fewer than of short ones.
    assert _launched(core, 8192, tokens=200_000) == 19


def test_one_batch_a_stage_is_always_let_through(core):
    assert _launched(core, 32768, tokens=50_000) == 8
    assert _launched(core, 32768, tokens=50_000, stages=4) == 4


def test_room_returns_as_batches_leave(core):
    head = _head([16384] * 11, tokens=200_000)
    assert not core.pipeline_has_room(head)
    head._in_flight.pop(0)
    assert core.pipeline_has_room(head)


@pytest.mark.parametrize("value, expected", [(None, 0), ("0", 0), ("200000", 200000)])
def test_switch(monkeypatch, value, expected):
    if value is None:
        monkeypatch.delenv("ATOM_PP_INFLIGHT_TOKENS", raising=False)
    else:
        monkeypatch.setenv("ATOM_PP_INFLIGHT_TOKENS", value)
    assert envs.ATOM_PP_INFLIGHT_TOKENS == expected
