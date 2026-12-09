# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""``ATOM_MONO_ARGMAX_VERIFY_HEAD_MAX_ROWS`` caps the rows the shared mono LM
head is bound for (``bind_verify_head``), so wider verify steps take ATOM's picks;
``0`` keeps the runner's own width; a cap below one request (``rq`` rows)
binds nothing."""

from types import SimpleNamespace

import pytest
from conftest import require_gpu_stack

require_gpu_stack("aiter", "flydsl", reason="atom.mono.lm_head")

from atom.mono.lm_head import head


@pytest.fixture
def bound_rows(monkeypatch):
    """The ``max_rows`` ``bind_verify_head`` hands ``MonoLmHead.bind`` for a
    runner width of ``runner_rows`` under the cap ``cap``."""
    seen = []
    group = SimpleNamespace(world_size=4, cpu_group=None, rank_in_group=0)
    monkeypatch.setattr(head, "get_tp_group", lambda: group)
    monkeypatch.setattr(head, "bind_agreed", lambda bind, cpu_group: bind())

    def bind(weight, bias, norm, tp, max_rows, verifiers, input_ids):
        seen.append(max_rows)
        return SimpleNamespace(max_rows=max_rows, open_peers=lambda g, r: None)

    monkeypatch.setattr(head.MonoLmHead, "bind", staticmethod(bind))
    monkeypatch.setattr(head, "MonoArgmaxVerifyHead", lambda h, fb, g: h)
    fallback = SimpleNamespace(
        lm_head=SimpleNamespace(weight=None, bias=None),
        verifiers=SimpleNamespace(rq=8),
        input_ids=None,
    )

    def ask(cap: int, runner_rows: int) -> int | None:
        monkeypatch.setattr(head.envs, "ATOM_MONO_ARGMAX_VERIFY_HEAD_MAX_ROWS", cap)
        seen.clear()
        got = head.bind_verify_head(fallback, runner_rows)
        if got is fallback:
            assert not seen
            return None
        (rows,) = seen
        return rows

    return ask


def test_no_cap_keeps_the_runner_width(bound_rows):
    assert bound_rows(cap=0, runner_rows=128) == 128


def test_the_cap_narrows_the_bound_width(bound_rows):
    assert bound_rows(cap=8, runner_rows=128) == 8


def test_a_cap_wider_than_the_runner_changes_nothing(bound_rows):
    assert bound_rows(cap=256, runner_rows=64) == 64


def test_a_cap_below_one_request_keeps_the_fallback(bound_rows):
    assert bound_rows(cap=4, runner_rows=128) is None
