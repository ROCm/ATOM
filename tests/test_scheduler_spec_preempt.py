# SPDX-License-Identifier: MIT
"""A speculative preemption may replay only finalized host token IDs."""

import logging
from types import SimpleNamespace

import numpy as np
import pytest
from conftest import MockConfig

from atom.model_engine.scheduler import (
    DecodeScheduler,
    ScheduledBatchOutput,
    Scheduler,
    _log_preemption,
)
from atom.model_engine.sequence import Sequence
from atom.sampling_params import SamplingParams


def setup_request():
    sched = Scheduler(
        MockConfig(
            speculative_config=SimpleNamespace(
                num_speculative_tokens=5, block_drafter_profile=None
            ),
            num_kvcache_blocks=64,
        )
    )
    seq = Sequence(
        [10, 11, 12, 13],
        4,
        SamplingParams(max_tokens=40, ignore_eos=True),
        num_draft_tokens=5,
    )
    sched.add(seq)
    batch, active = sched.schedule()
    sched.postprocess(
        list(active.values()),
        ScheduledBatchOutput([], [], None, None, None, is_deferred_out=True),
        batch=batch,
    )
    return sched, seq


def output(seq, tokens, rejected=0):
    return ScheduledBatchOutput(
        [seq.id],
        [tuple(tokens)],
        np.array([rejected]),
        np.array([max(0, len(tokens) - 1)]),
        np.zeros((1, 5), dtype=np.int32),
        is_deferred_out=True,
    )


def preempt(sched, seq):
    sched.running.remove(seq)
    assert sched.preempt(seq)


def test_preempt_before_first_deferred_output_drops_all_placeholders():
    sched, seq = setup_request()
    assert seq.num_placeholder_tokens == 6
    preempt(sched, seq)
    assert list(seq.token_ids) == [10, 11, 12, 13]
    assert seq.num_tokens == seq.num_finalized_tokens == 4
    assert not seq.output_tokens


def test_preemptions_are_logged_the_first_ones_and_every_hundredth(caplog, monkeypatch):
    monkeypatch.setattr(logging.getLogger("atom"), "propagate", True)
    sched, seq = setup_request()
    for tokens, rejected in (([20], 0), ([21, 22], 4)):
        batch, active = sched.schedule()
        sched.postprocess(
            list(active.values()), output(seq, tokens, rejected), batch=batch
        )
    assert "Repairing" not in caplog.text  # nothing the engine does not produce
    with caplog.at_level(logging.WARNING, logger="atom"):
        preempt(sched, seq)
        assert seq.num_prompt_tokens == 4 and seq.num_tokens == 7
        assert f"Preempted request {seq.id}" in caplog.text
        assert "its 7 tokens" in caplog.text
        assert "(preemption 1, 1 waiting)" in caplog.text
        for total in (16, 17, 50, 99, 100, 101, 150, 200):
            caplog.clear()
            _log_preemption(seq, total, 0)
            assert bool(caplog.records) is (total in (16, 100, 200))


def test_the_preemption_log_counts_every_queue_of_a_shared_cache_decode(
    caplog, monkeypatch
):
    monkeypatch.setattr(logging.getLogger("atom"), "propagate", True)
    sched = DecodeScheduler(MockConfig(enable_rapidserve=True), disagg_cu_shm_name="")
    running, *others = [Sequence([1, 2, 3, i], block_size=4) for i in range(4)]
    for seq in (running, *others):
        sched.add(seq)
    assert len(sched.allocate_waiting()) == 4
    sched.on_prefill_done(running.id, 4, 5)
    sched.schedule()
    assert list(sched.prefill_waiting) == [seq.id for seq in others]
    with caplog.at_level(logging.WARNING, logger="atom"):
        preempt(sched, running)
    assert "(preemption 1, 4 waiting)" in caplog.text  # it and the three others


def test_preempt_middle_prefill_never_strips_prompt_tokens():
    sched = Scheduler(
        MockConfig(
            speculative_config=SimpleNamespace(
                num_speculative_tokens=5, block_drafter_profile=None
            ),
            num_kvcache_blocks=64,
            max_num_batched_tokens=4,
            enable_chunked_prefill=True,
        )
    )
    tokens = list(range(10, 23))
    seq = Sequence(tokens, 4, SamplingParams(max_tokens=40), num_draft_tokens=5)
    sched.add(seq)
    batch, active = sched.schedule()
    sched.postprocess(
        list(active.values()),
        ScheduledBatchOutput([], [], None, None, None),
        batch=batch,
    )
    assert seq.is_partial_prefill
    preempt(sched, seq)
    assert list(seq.token_ids) == tokens


def test_immediate_replay_ignores_old_deferred_output_for_same_request():
    sched, seq = setup_request()
    preempt(sched, seq)
    batch, active = sched.schedule()
    assert batch.total_seqs_num_prefill == 1
    sched.postprocess(list(active.values()), output(seq, [77]), batch=batch)
    assert seq.num_finalized_tokens == 4
    assert seq.num_tokens == 10  # exactly one fresh deferred reservation
    assert 77 not in seq.token_ids
    batch, active = sched.schedule()
    sched.postprocess(list(active.values()), output(seq, [88]), batch=batch)
    preempt(sched, seq)
    assert list(seq.token_ids) == [10, 11, 12, 13, 88]


@pytest.mark.parametrize("accepted", range(1, 7))
def test_preempt_after_each_acceptance_length_preserves_emitted_prefix(accepted):
    sched, seq = setup_request()
    batch, active = sched.schedule()
    sched.postprocess(list(active.values()), output(seq, [88]), batch=batch)
    batch, active = sched.schedule()
    emitted = list(range(90, 90 + accepted))
    sched.postprocess(
        list(active.values()), output(seq, emitted, 6 - accepted), batch=batch
    )
    preempt(sched, seq)
    assert list(seq.token_ids) == [10, 11, 12, 13, 88] + emitted
    assert seq.num_tokens == seq.num_finalized_tokens == 5 + accepted


def test_preemption_drops_routing_credit_only_when_allocation_is_released(monkeypatch):
    sched, seq = setup_request()
    seq.dp_est_cached_tokens = 1234
    monkeypatch.setattr(sched, "_is_preemptable", lambda _seq: False)
    assert not sched.preempt(seq)
    assert seq.dp_est_cached_tokens == 1234
    monkeypatch.setattr(sched, "_is_preemptable", lambda _seq: True)
    preempt(sched, seq)
    assert seq.dp_est_cached_tokens == 0
