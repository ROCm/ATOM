# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""ATOM_POOL_MIDFORWARD beside ATOM_DSPARK_PD_REPLY_AT_LAUNCH: the two-rank run of
`test_first_tokens_late.py` (the real busy loop over a simulated device) with the
pool's hook in place of that file's own. Skipped on a tree without that flag."""

import pytest

pytest.importorskip("atom.model_engine.first_tokens")

import test_first_tokens_late as late
from test_first_tokens_late import (  # noqa: F401 (fixtures and the test itself)
    moriio,
    on,
    test_two_ranks_stay_paired_and_lose_nothing,
)

from atom.kv_transfer.pool.midforward import PoolMidForward
from atom.model_engine.sequence import get_exit_sequence


class _MidForward(PoolMidForward):
    """The hook of a pool that copies from no other: under a forward it takes
    the arrivals in."""

    def __init__(self, engine):
        super().__init__(engine)
        engine.scheduler.asks_midforward = False

    def _pass(self):
        engine = self._engine
        if engine.pull_and_process_input_queue():
            engine.input_queue.put_nowait([get_exit_sequence()])


@pytest.fixture(autouse=True)
def pool_hook(monkeypatch):
    monkeypatch.setattr(late._Rank, "step_hook", _MidForward)
