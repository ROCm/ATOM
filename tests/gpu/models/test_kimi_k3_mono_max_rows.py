# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Kimi-K3 mono at 16 rows: the runner and the kernels' own arithmetic for the
wider build. Importing the K3 mono runner and its kernel modules needs FlyDSL
and aiter.dist; the routing wrapper's decisions at each cap are in
tests/models/test_kimi_k3_mono_max_rows.py. Whether the 16-row kernels are
right and faster on a GPU is not something these tests can say.
"""

from itertools import pairwise
from types import SimpleNamespace

import pytest

from atom.models.kimi_k3.mono import config as k3_config


@pytest.fixture
def runner_module():
    from atom.models.kimi_k3.mono import runner

    return runner


def test_the_runner_s_buffers_follow_the_cap(runner_module):
    """``max_rows`` sizes the peer buffer and the scratch; both read the cap the
    config was imported with."""
    assert runner_module.K3MonoDecodeRunner.max_rows == k3_config.MAX_ROWS


@pytest.mark.parametrize(("rows", "qlen"), [(8, 8), (16, 8), (16, 16), (1, 1)])
def test_prepare_keys_a_step_by_its_rows_and_query_length(runner_module, rows, qlen):
    """A step past the cap or of partial requests never reaches ``prepare``
    (``plan.step_shape`` refuses it first); one that does is keyed by both."""
    built = []
    runner = object.__new__(runner_module.K3MonoDecodeRunner)
    runner.kernels = SimpleNamespace(prepare=lambda step: built.append(step) or True)
    assert runner.prepare(rows, qlen)
    assert built == [(rows, qlen)]


def test_the_peer_buffer_doubles_from_8_to_16_rows(runner_module):
    """The buffer is sized for the cap and zeroed whole at every step's start
    (``StepMailboxes.begin_step``), so a cap of 16 also costs the 8-row steps."""
    from atom.models.kimi_k3.mono.kernels import layer as k2

    assert k2.peer_bytes(16) == 2 * k2.peer_bytes(8)


def test_a_16_row_build_stages_the_x_row_in_slabs(runner_module):
    """One slab at 8 rows is the build that was always there; 16 rows' whole
    7168-wide row does not fit gfx950's LDS, so the GEMV walks the column groups
    in order through several slabs, each fitting."""
    from atom.models.kimi_k3.mono.kernels.attention import kda

    assert kda.slab_plan(8) == [(0, kda.PER_WAVE)]
    wide = kda.slab_plan(16)
    assert len(wide) > 1
    assert wide[0][0] == 0
    for (first, take), (nxt, _) in pairwise(wide):
        assert first + take == nxt
    assert sum(take for _, take in wide) == kda.PER_WAVE
    for _, take in wide:
        assert 16 * (take * kda.KGROUP + kda.LDS_PAD) * 2 + kda.LDS_FIXED <= (
            kda.LDS_LIMIT
        )
