# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Picks-only binding caps shared buffers at the measured crossover.
A cap below one request keeps the fallback. Without a measurement the
head keeps the runner's width."""

from types import SimpleNamespace

import pytest
from aiter_stub import atom_without_aiter, stubbed_flydsl

# On the CPU job (no usable AITER / FlyDSL) against stand-ins; a GPU host keeps
# the real kernels. Nothing here launches a kernel.
with atom_without_aiter() as _load, stubbed_flydsl():
    head = _load("atom.mono.lm_head.head")
    serves = _load("atom.mono.lm_head.serves")

# The measured TP4 shards: MiniMax-M3.1 [50016, 6144] and Muse-Spark-Open
# [50512, 8192].
MEASURED_SHAPES = [(50016, 6144), (50512, 8192)]


@pytest.fixture
def bound_rows(monkeypatch):
    """The ``max_rows`` ``bind_verify_head`` hands ``MonoLmHead.bind`` for a
    runner width of ``runner_rows`` on a TP-``tp`` shard of ``shape`` with
    ``rq`` rows a request; None where it keeps the fallback."""
    seen = []

    def bind(
        weight,
        bias,
        norm,
        tp,
        max_rows,
        verifiers,
        input_ids,
    ):
        seen.append(max_rows)
        return SimpleNamespace(
            max_num_tokens=max_rows,
            open_peers=lambda group, rank: None,
            prepare=lambda group: None,
        )

    monkeypatch.setattr(head.MonoLmHead, "bind", staticmethod(bind))
    monkeypatch.setattr(head, "bind_agreed", lambda bind, cpu_group: bind())
    monkeypatch.setattr(head, "MonoArgmaxVerifyHead", lambda h, fb: h)

    def ask(runner_rows, tp=4, shape=(50016, 6144), rq=8):
        group = SimpleNamespace(world_size=tp, cpu_group=None, rank_in_group=0)
        monkeypatch.setattr(head, "get_tp_group", lambda: group)
        fallback = SimpleNamespace(
            lm_head=SimpleNamespace(
                weight=SimpleNamespace(shape=shape),
                bias=None,
                num_embeddings=shape[0] * tp,
            ),
            verifiers=SimpleNamespace(num_tokens_per_req=rq),
            input_ids=None,
        )
        seen.clear()
        got = head.bind_verify_head(fallback, runner_rows)
        if got is fallback:
            assert not seen
            return None
        (rows,) = seen
        return rows

    return ask


@pytest.mark.parametrize("shape", MEASURED_SHAPES)
def test_the_measured_shape_is_capped_at_its_crossover(bound_rows, shape):
    assert bound_rows(128, shape=shape) == 32


@pytest.mark.parametrize("shape", MEASURED_SHAPES)
def test_a_cap_wider_than_the_runner_changes_nothing(bound_rows, shape):
    assert bound_rows(16, shape=shape) == 16


@pytest.mark.parametrize(
    "tp, shape, rq",
    [
        (8, (25008, 6144), 8),
        (2, (100032, 6144), 8),
        (4, (50016, 6144), 4),
        # the measured shard at another TP size (a 100032-row vocab at TP2):
        # the TP field of the key alone decides
        (2, (50016, 6144), 8),
        (8, (25256, 8192), 8),
        (2, (101024, 8192), 8),
        (4, (50512, 8192), 4),
        # the Muse shard at another TP size (a 101024-row vocab at TP2)
        (2, (50512, 8192), 8),
    ],
)
def test_an_unmeasured_shape_keeps_the_runner_width(bound_rows, tp, shape, rq):
    """Other TP sizes (another vocab shard, or the measured shard at another
    TP size) and other draft lengths have no measured crossover: no cap, as
    before."""
    assert bound_rows(128, tp=tp, shape=shape, rq=rq) == 128


@pytest.mark.parametrize(
    "shape, key",
    [
        ((50016, 6144), (4, 50016, 6144, 8)),
        ((50512, 8192), (4, 50512, 8192, 8)),
    ],
)
def test_a_cap_below_one_request_keeps_the_fallback(
    bound_rows, monkeypatch, shape, key
):
    monkeypatch.setitem(serves.MEASURED_MAX_ROWS, key, 4)
    assert bound_rows(128, shape=shape) is None


def test_both_measured_shapes_are_capped():
    """The measured MiniMax-M3.1 and Muse-Spark-Open TP4 shards are both
    capped at 32 rows (8 rows a request); another TP size is not."""
    assert serves.measured_max_rows(4, 50016, 6144, 8) == 32
    assert serves.measured_max_rows(4, 50512, 8192, 8) == 32
    assert serves.measured_max_rows(8, 25256, 8192, 8) is None
