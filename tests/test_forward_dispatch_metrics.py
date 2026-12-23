# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""`atom:forward_steps`: every real forward counted once, by model, phase and
whether it replayed a recording, read off the `ForwardMode` the runner decided."""

import types
from unittest import mock

import numpy as np
import pytest
from aiter_stub import atom_without_aiter
from prometheus_client import CollectorRegistry

from atom.metrics.dispatch import ForwardDispatchMetrics
from atom.utils.forward_context import ForwardMode
from atom.utils.region_graph import TokenGraph

LADDER = np.asarray([1, 2, 4, 8, 16, 32, 64], dtype=np.int32)
VERIFY_ROWS = 4
# Prefill token-graph buckets, as a backend with `supports_token_graph` records.
PREFILL_BUCKETS = (256, 512, 1024, 2048)


@pytest.fixture(scope="module")
def Drafter():
    with atom_without_aiter() as load:
        yield load("atom.spec_decode.drafter").Drafter


def _samples(registry):
    return {
        (s.labels["model"], s.labels["phase"], s.labels["cudagraph"]): s.value
        for metric in registry.collect()
        for s in metric.samples
        if s.name == "atom:forward_steps_total"
    }


def _decide(batch, max_seqlen_q, buckets=()):
    with mock.patch.object(
        TokenGraph,
        "captured_sizes",
        staticmethod(lambda phase=None: buckets if phase == "prefill" else ()),
    ):
        return ForwardMode.decide(
            batch=batch,
            dp_size=1,
            dp_group=None,
            enforce_eager=False,
            step_needs_eager=False,
            capture_sizes=LADDER,
            is_block_drafter=True,
            tbo_on=False,
            local_tbo=(False, False, 0, 0),
            max_seqlen_q=max_seqlen_q,
            running_tokens_per_dp_rank=np.zeros(1, dtype=np.int32),
        )


def _decode(bs):
    batch = types.SimpleNamespace(
        total_seqs_num=bs,
        total_seqs_num_prefill=0,
        total_tokens_num=bs * VERIFY_ROWS,
        total_tokens_num_prefill=0,
        total_tokens_num_decode=bs * VERIFY_ROWS,
        num_scheduled_tokens=np.full(bs, VERIFY_ROWS, dtype=np.int32),
        has_prefill=False,
        is_dummy_run=False,
        final_prefill_requests=lambda: 0,
    )
    return _decide(batch, VERIFY_ROWS)


def _prefill(tokens, buckets):
    batch = types.SimpleNamespace(
        total_seqs_num=1,
        total_seqs_num_prefill=1,
        total_tokens_num=tokens,
        total_tokens_num_prefill=tokens,
        total_tokens_num_decode=0,
        num_scheduled_tokens=np.array([tokens], dtype=np.int32),
        has_prefill=True,
        is_dummy_run=False,
        final_prefill_requests=lambda: 1,
    )
    return _decide(batch, tokens, buckets)


def test_every_series_reads_zero_before_any_step():
    registry = CollectorRegistry()
    ForwardDispatchMetrics(registry=registry)
    samples = _samples(registry)
    assert len(samples) == 8 and set(samples.values()) == {0.0}


def test_each_forward_lands_in_its_own_series():
    registry = CollectorRegistry()
    metrics = ForwardDispatchMetrics(registry=registry)
    metrics.record("target", is_prefill=False, cudagraph=True)
    metrics.record("target", is_prefill=False, cudagraph=True)
    metrics.record("target", is_prefill=True, cudagraph=False)
    metrics.record("draft", is_prefill=True, cudagraph=True)
    samples = _samples(registry)
    assert samples[("target", "decode", "true")] == 2
    assert samples[("target", "prefill", "false")] == 1
    assert samples[("draft", "prefill", "true")] == 1
    assert sum(samples.values()) == 4


def test_decodes_on_the_ladder_replay_and_past_it_run_eagerly():
    registry = CollectorRegistry()
    metrics = ForwardDispatchMetrics(registry=registry)
    for bs in range(1, int(LADDER[-1]) + 2):
        mode = _decode(bs)
        metrics.record("target", mode.is_prefill, mode.replays_graph)
    samples = _samples(registry)
    assert samples[("target", "decode", "true")] == LADDER[-1]
    assert samples[("target", "decode", "false")] == 1


def test_a_prefill_that_replays_its_token_graph_counts_as_a_replay():
    """A short prefill pads to a recorded bucket and replays it; one past every
    bucket, or with none recorded, runs eagerly."""
    registry = CollectorRegistry()
    metrics = ForwardDispatchMetrics(registry=registry)
    for tokens, buckets in ((142, PREFILL_BUCKETS), (4096, PREFILL_BUCKETS)):
        mode = _prefill(tokens, buckets)
        assert not mode.use_cudagraph
        metrics.record("target", mode.is_prefill, mode.replays_graph)
    mode = _prefill(142, ())
    metrics.record("target", mode.is_prefill, mode.replays_graph)
    samples = _samples(registry)
    assert samples[("target", "prefill", "true")] == 1
    assert samples[("target", "prefill", "false")] == 2


class _Pass:
    def __init__(self, sizes):
        self.sizes = sizes

    def is_captured(self, running_bs):
        return running_bs in self.sizes


def test_a_draft_replays_only_where_every_declared_pass_was_recorded(Drafter):
    def drafter(*passes):
        return types.SimpleNamespace(draft_graphs=passes)

    both = drafter(_Pass({1, 2, 4}), _Pass({1, 2, 4}))
    assert Drafter.draft_replays(both, 4)
    assert not Drafter.draft_replays(both, 8)
    assert not Drafter.draft_replays(drafter(_Pass({4}), _Pass({2})), 4)
    assert not Drafter.draft_replays(drafter(), 4)
