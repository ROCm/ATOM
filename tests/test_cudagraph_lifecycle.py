# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Dropping the CUDA graphs a runner holds and recording them again
(`atom.model_engine.cudagraph_lifecycle`), shared by sleep / wake and by whatever
else has to re-record.
"""

import weakref
from types import SimpleNamespace

import numpy as np
import pytest

from aiter_stub import stubbed_aiter

from atom.model_engine import cudagraph_lifecycle as lifecycle
from atom.utils import graph_holders
from atom.utils.forward_context import ForwardMode
from atom.utils.graph_holders import register_graph_holder

with stubbed_aiter():
    from atom.model_engine.model_runner import ModelRunner


@pytest.fixture(autouse=True)
def _own_registry(monkeypatch):
    monkeypatch.setattr(graph_holders, "_holders", weakref.WeakSet())


class _Buckets:
    """A `ReqGraph` as the release sees it: its buckets, and their release."""

    def __init__(self, *keys):
        self._keys = dict.fromkeys(keys)

    def keys(self):
        return self._keys.keys()

    def release_graphs(self):
        dropped = len(self._keys)
        self._keys.clear()
        return dropped


class _TokenHolder:
    def __init__(self, graphs):
        self.graphs = graphs
        register_graph_holder(self)

    def release_graphs(self):
        dropped, self.graphs = self.graphs, 0
        return dropped


class _DraftPass:
    def __init__(self, graphs):
        self.graphs = graphs

    def release_graphs(self):
        dropped, self.graphs = self.graphs, 0
        return dropped


class _Runner:
    """What the functions read of a runner, and what a capture does to it."""

    def __init__(self, *, req=(), drafts=(), fail=None):
        self.label = "test"
        self.enforce_eager = False
        self.graphs_failed = None
        self.req_graph = _Buckets(*req) if req else None
        self.drafter = SimpleNamespace(draft_graphs=[_DraftPass(n) for n in drafts])
        self.fail = fail
        self.captures = 0

    @property
    def graphs_off(self):
        return ModelRunner.graphs_off.fget(self)

    def capture_cudagraph(self):
        if self.fail is not None:
            raise self.fail
        self.captures += 1
        self.req_graph = _Buckets(1, 2)
        return 1.5, [1, 2], 0


def test_each_store_is_asked_and_the_answers_are_or_ed():
    holder = _TokenHolder(3)
    runner = _Runner(req=(1, 2), drafts=(2,))

    assert lifecycle.drop_cudagraphs(runner) is True

    assert holder.graphs == 0
    assert list(runner.req_graph.keys()) == []
    assert runner.drafter.draft_graphs[0].graphs == 0
    assert runner._graphs_backup_keys == [1, 2]


@pytest.mark.parametrize("store", ["req", "draft", "token"])
def test_a_single_store_is_enough(store):
    holder = _TokenHolder(2 if store == "token" else 0)
    runner = _Runner(
        req=(1,) if store == "req" else (), drafts=(1,) if store == "draft" else ()
    )

    assert lifecycle.drop_cudagraphs(runner) is True
    assert holder.graphs == 0


def test_nothing_captured_drops_nothing():
    assert lifecycle.drop_cudagraphs(_Runner()) is False


def test_a_recapture_records_again_and_forgets_the_old_buckets_record():
    runner = _Runner(req=(1, 2))
    lifecycle.drop_cudagraphs(runner)

    assert lifecycle.recapture_cudagraphs(runner) == (1.5, [1, 2], 0)

    assert runner.captures == 1 and not hasattr(runner, "_graphs_backup_keys")
    assert runner.enforce_eager is False


def _decode_uses_a_graph(runner):
    """What `ForwardMode.decide` settles for a two-request decode on this runner."""
    batch = SimpleNamespace(
        has_prefill=False,
        total_tokens_num=2,
        total_seqs_num=2,
        final_prefill_requests=lambda: 0,
    )
    mode = ForwardMode.decide(
        batch=batch,
        dp_size=1,
        dp_group=None,
        enforce_eager=runner.graphs_off,
        step_needs_eager=False,
        capture_sizes=np.asarray([1, 2, 4, 8], dtype=np.int32),
        is_block_drafter=False,
        tbo_on=False,
        local_tbo=(False, False, 0, 0),
        max_seqlen_q=1,
        running_tokens_per_dp_rank=np.zeros(1, dtype=np.int32),
    )
    return mode.use_cudagraph


def test_a_failed_recapture_degrades_the_runner_and_leaves_the_users_setting():
    runner = _Runner(req=(1, 2), fail=RuntimeError("capture faulted"))
    assert _decode_uses_a_graph(runner), "before: the decode replays a graph"
    lifecycle.drop_cudagraphs(runner)

    with pytest.raises(RuntimeError, match="capture faulted"):
        lifecycle.recapture_cudagraphs(runner)

    # The next decode runs eagerly instead of replaying a bucket that is gone ...
    assert runner.graphs_off and not _decode_uses_a_graph(runner)
    assert runner.req_graph is None and "capture faulted" in runner.graphs_failed
    # ... and what the user configured is untouched, so nothing is permanently off.
    assert runner.enforce_eager is False
    assert not hasattr(runner, "_graphs_backup_keys")


def test_a_failed_capture_drops_what_it_recorded_of_the_set():
    holder = _TokenHolder(3)
    runner = _Runner(req=(1,), drafts=(2,), fail=RuntimeError("faulted halfway"))

    with pytest.raises(RuntimeError):
        lifecycle.recapture_cudagraphs(runner)

    assert holder.graphs == 0 and runner.drafter.draft_graphs[0].graphs == 0


def test_a_later_recapture_records_again_and_clears_the_degraded_state():
    runner = _Runner(req=(1, 2), fail=RuntimeError("capture faulted"))
    with pytest.raises(RuntimeError):
        lifecycle.recapture_cudagraphs(runner)
    assert runner.graphs_off

    runner.fail = None
    lifecycle.recapture_cudagraphs(runner)

    assert runner.graphs_failed is None and not runner.graphs_off
    assert _decode_uses_a_graph(runner)


def test_a_runner_the_user_started_eager_stays_off_either_way():
    runner = _Runner()
    runner.enforce_eager = True

    assert runner.graphs_off and not _decode_uses_a_graph(runner)
    runner.graphs_failed = "x"
    lifecycle.degrade_cudagraphs(runner, "peer failed")
    assert runner.graphs_off and runner.graphs_failed == "peer failed"


def test_a_runner_whose_capture_worked_degrades_with_its_peers():
    holder = _TokenHolder(2)
    runner = _Runner(req=(1, 2), drafts=(1,))

    lifecycle.degrade_cudagraphs(runner, "a peer engine failed")

    assert runner.graphs_off and runner.req_graph is None
    assert holder.graphs == 0 and runner.drafter.draft_graphs[0].graphs == 0
    assert not _decode_uses_a_graph(runner)
    assert ModelRunner.graph_status(runner) == "a peer engine failed"
