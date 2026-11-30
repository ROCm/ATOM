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

from atom.model_engine import cudagraph_lifecycle as lifecycle
from atom.utils import graph_holders
from atom.utils.forward_context import ForwardMode
from atom.utils.graph_holders import register_graph_holder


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
        self.req_graph = _Buckets(*req) if req else None
        self.drafter = SimpleNamespace(draft_graphs=[_DraftPass(n) for n in drafts])
        self.fail = fail
        self.captures = 0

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
        final_prefill_requests=lambda: [],
    )
    mode = ForwardMode.decide(
        batch=batch,
        dp_size=1,
        dp_group=None,
        enforce_eager=runner.enforce_eager,
        step_needs_eager=False,
        capture_sizes=np.asarray([1, 2, 4, 8], dtype=np.int32),
        is_block_drafter=False,
        tbo_on=False,
        local_tbo=(False, False, 0, 0),
        max_seqlen_q=1,
        running_tokens_per_dp_rank=np.zeros(1, dtype=np.int32),
    )
    return mode.use_cudagraph


def test_a_failed_recapture_leaves_the_runner_really_eager():
    runner = _Runner(req=(1, 2), fail=RuntimeError("capture faulted"))
    assert _decode_uses_a_graph(runner), "before: the decode replays a graph"
    lifecycle.drop_cudagraphs(runner)

    with pytest.raises(RuntimeError, match="capture faulted"):
        lifecycle.recapture_cudagraphs(runner)

    # The next decode runs eagerly instead of replaying a bucket that is gone.
    assert runner.enforce_eager is True and runner.req_graph is None
    assert not _decode_uses_a_graph(runner)
    assert not hasattr(runner, "_graphs_backup_keys")
