# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""P/D early handoff from a prefill of eight pipeline stages with recurrent state and a
Mooncake Store (`pd_stages.PdStages`), on CPU: random conversations, every byte that
reaches the decode compared with its prompt's, and nothing left behind."""

from __future__ import annotations

import functools
import random

import pytest
import test_mooncake_store_offload as store_tests
import test_mooncake_store_state_removal as stage_tests
from pd_stages import STAGES, PdStages, report_batch
from test_mooncake_store_state_removal import LeasedStore
from test_prefill_shortest_first import SWITCH
from test_state_checkpoint import paged_copy_config

from atom.kv_transfer.disaggregation.chunked_prefill import ChunkedPrefill
from atom.model_engine.scheduler import ScheduledBatchOutput
from atom.model_engine.sequence import SequenceStatus

# Fixtures of those modules, under names pytest finds them by here.
aiter_arch = store_tests.aiter_arch
unleased_cluster = store_tests.cluster
clock, cluster = stage_tests.clock, stage_tests.cluster


def _stages(monkeypatch, cluster, seed, *, blocks=160, **kwargs):
    """Prefill as a P/D server with a Store runs: the shortest prompt first."""
    monkeypatch.setenv("ATOM_PD_EARLY_HANDOFF", "1")
    monkeypatch.setenv(SWITCH, "1000")
    monkeypatch.setattr(
        stage_tests,
        "paged_copy_config",
        functools.partial(paged_copy_config, enable_rapidserve=False),
    )
    stage_tests._switch(monkeypatch)
    return PdStages(monkeypatch, cluster, seed, blocks=blocks, **kwargs)


def _reads_fail(monkeypatch, seed, share):
    """The Store gives nothing for this share of the reads; how often it did."""
    get, rng, failed = LeasedStore.batch_get_into, random.Random(seed), []

    def flaky(self, keys, ptrs, sizes):
        if rng.random() >= share:
            return get(self, keys, ptrs, sizes)
        failed.append(keys)
        return [-1] * len(keys)

    monkeypatch.setattr(LeasedStore, "batch_get_into", flaky)
    return failed


def _converse(pipe, seed, turns=40):
    stage_tests._converse(
        pipe, seed, turns=turns, think_s=14.0, branches=0.2, repeats=0.05
    )
    pipe.settle(120.0)


def _changed_tables(monkeypatch, pipe):
    """The requests whose blocks changed after the connector had been told of them."""
    changed = []
    for name in ("disown_claimed_prefix", "retreat_joint_to_hbm"):
        real = getattr(pipe.bm, name)

        def watched(seq, *args, real=real, **kwargs):
            before = list(seq.block_table)
            done = real(seq, *args, **kwargs)
            if list(seq.block_table) != before:
                changed.append(seq)
            return done

        monkeypatch.setattr(pipe.bm, name, watched)
    return changed


# ATOM_PD_EARLY_HANDOFF_LAST_PASS: unset, only the next pass may be in front, any number.
MODES = [None, 0, 24]


@pytest.mark.parametrize("last_pass", MODES)
@pytest.mark.parametrize("seed, beside", [(0, True), (1, True), (2, False)])
def test_every_byte_of_a_hand_over_is_the_prompts(
    monkeypatch, cluster, seed, beside, last_pass
):
    pipe = _stages(monkeypatch, cluster, seed, beside=beside, last_pass=last_pass)
    _converse(pipe, seed)
    assert len(pipe.decode.complete) == len(pipe.by_transfer) == 40
    pipe.assert_nothing_left()


@pytest.mark.parametrize("last_pass", [None, 24])
@pytest.mark.parametrize("seed", range(4))
def test_a_request_whose_load_failed_is_sent_from_the_blocks_it_was_computed_into(
    monkeypatch, cluster, seed, last_pass
):
    """A failed load gives back the prefix in HBM it stood on, which others may use, and
    the prompt is computed into other blocks than the workers were told of."""
    pipe = _stages(monkeypatch, cluster, seed, last_pass=last_pass)
    failed = _reads_fail(monkeypatch, seed, 0.03)
    changed = _changed_tables(monkeypatch, pipe)
    _converse(pipe, seed)
    assert failed and changed
    assert len(pipe.decode.complete) == len(pipe.by_transfer) == 40
    pipe.assert_nothing_left()


@pytest.mark.parametrize("last_pass", MODES)
@pytest.mark.parametrize("seed", range(2))
def test_requests_that_go_away_leave_nothing_behind(
    monkeypatch, cluster, seed, last_pass
):
    """Clients leave before a request is answered, after that, and while it is sent."""
    pipe = _stages(monkeypatch, cluster, seed, last_pass=last_pass)
    rng, gone, step, answered = random.Random(seed), [], pipe.step, pipe.on_answer

    def leave(seq):
        if seq.status not in (SequenceStatus.FINISHED, SequenceStatus.ABORTED):
            gone.append(seq)
            pipe.scheduler.abort_request(seq.id)

    def on_answer(seq):
        answered(seq)
        if rng.random() < 0.3:
            pipe.decode.todo.append(functools.partial(leave, seq))

    def some_step():
        if rng.random() < 0.0004:
            leave(rng.choice(list(pipe.by_transfer.values())))
        return step()

    pipe.on_answer, pipe.step = on_answer, some_step
    _converse(pipe, seed)
    decode, transfer = pipe.decode, {s.id: t for t, s in pipe.by_transfer.items()}
    assert len(gone) > 5 and decode.failed
    assert set(decode.failed) <= {transfer[seq.id] for seq in gone}
    came = set(decode.complete)
    assert all(seq in gone or t in came for t, seq in pipe.by_transfer.items())
    pipe.assert_nothing_left()
    # Every write a stage had posted was done when it gave up: with the setting it says
    # so, and the decode need not hold the pages for writes that may still land.
    held = [
        started
        for failed in decode.failed
        for ok, started, _ in decode.asked[failed].reports.values()
        if not ok
    ]
    assert any(held) == (last_pass is None)


@pytest.mark.parametrize("last_pass", MODES)
def test_what_no_decode_asks_for_is_given_back(monkeypatch, cluster, last_pass):
    """Its router or its decode went away after the answer: a minute after the prompt's
    end the blocks and the state slot are free, and other requests went on."""
    pipe = _stages(monkeypatch, cluster, 0, last_pass=last_pass, asks=0.5)
    _converse(pipe, 0)
    assert 5 < len(pipe.decode.complete) < 35 and not pipe.decode.failed
    pipe.assert_nothing_left()


def test_a_decode_that_needs_every_stages_handoff_still_gets_it(monkeypatch, cluster):
    """One of an older build: each stage then waits for the head's metadata, as without
    the setting."""
    pipe = _stages(monkeypatch, cluster, 0, last_pass=24)
    pipe.decode.from_last_stage = False
    _converse(pipe, 0)
    assert len(pipe.decode.complete) == 40
    pipe.assert_nothing_left()


@pytest.mark.parametrize("last_pass", [None, 24])
def test_a_hand_over_ends_with_its_last_pass_not_behind_those_queued_after_it(
    monkeypatch, cluster, last_pass
):
    """A short prompt, and a long one that fills the pipeline behind it. The short one's
    last pass has just left the last stage. Without the setting every later stage still
    waits for the head's metadata, which it handles behind all passes launched since."""
    pipe = _stages(monkeypatch, cluster, 0, last_pass=last_pass)
    short, _long = pipe.add(range(1, 41)), pipe.add(range(1000, 1480))
    pipe.fill()
    pipe.run_through(short)
    queued = [len(sent) for sent in pipe.sent[1:]]
    assert min(queued) > 10
    [transfer] = [t for t, seq in pipe.by_transfer.items() if seq is short]
    if last_pass is not None:
        assert pipe.decode.complete == [transfer]
    else:
        # The head takes the first token in one step, and sends it on in the next.
        for _ in range(2):
            pipe.head._pp_head_step()
        pipe.send()
        assert short.status == SequenceStatus.FINISHED
        assert not pipe.decode.complete and not pipe.decode.failed
        for _ in range(100):
            left = len(pipe.sent[-1])
            for rank in range(1, STAGES):
                pipe.gpus[rank].run()
                pipe._later_stage(rank)
            pipe.send()
            if pipe.decode.complete:
                break
        assert pipe.decode.complete == [transfer]
        assert left <= 2  # the last stage has launched all that was queued on it
    pipe.settle(120.0)
    assert len(pipe.decode.complete) == 2
    pipe.assert_nothing_left()


@pytest.mark.parametrize("last_pass", [None, 24])
def test_the_passes_of_a_long_prompt_may_lie_minutes_apart(
    monkeypatch, cluster, last_pass
):
    """Shorter prompts go first, for up to ten minutes. Answered with its first pass, a
    prompt fails: its sends wait a minute for the next one. Answered with its last, the
    decode learns of it when one trip through the pipeline is left, and no clock of the
    transfer runs before."""
    pipe = _stages(monkeypatch, cluster, 0, last_pass=last_pass)
    pipe.head.pp_max_inflight = 1
    seq = pipe.add(range(1, 121))
    for start in range(3):
        pipe.fill()
        assert seq.num_cached_tokens == 32 * (start + 1)
        while pipe.head._in_flight:
            for rank in range(1, STAGES):
                pipe.gpus[rank].run()
                pipe._later_stage(rank)
            while pipe.sampled:
                report_batch(pipe.last_engine, *pipe.sampled.popleft())
            pipe.head._collect_pp_completions(0)
        pipe.send()
        assert bool(pipe.decode.answered) == (last_pass is None)
        assert last_pass is None or not (pipe.pd._awaiting_send or pipe.pd._spec_pins)
        pipe.clock.now += 600.0
        pipe.pd.build_connector_meta()  # its sweep of admissions that took too long
    pipe.settle(120.0)
    assert seq.leave_reason == "max_tokens"
    ended = (pipe.decode.complete, pipe.decode.failed)
    assert ended == (([], ["early-0"]) if last_pass is None else (["early-0"], []))
    pipe.assert_nothing_left()


def test_a_prompt_that_fails_on_its_first_token_is_cancelled(monkeypatch, cluster):
    """Its grammar refused what was sampled, so there is no first token to hand off."""
    pipe = _stages(monkeypatch, cluster, 0)
    made = ScheduledBatchOutput.__init__

    def refused(self, req_ids, *args, **kwargs):
        made(self, req_ids, *args, **kwargs)
        self.constraint_errors = dict.fromkeys(req_ids, "no such token")

    monkeypatch.setattr(ScheduledBatchOutput, "__init__", refused)
    seq = pipe.add(range(1, 60))
    pipe.settle(5.0)
    assert seq.leave_reason == "structured_output_error"
    assert pipe.decode.failed == list(pipe.by_transfer) and not pipe.decode.complete
    pipe.assert_nothing_left()


@pytest.mark.parametrize("asked", [False, True])
def test_a_source_in_other_blocks_starts_anew_unless_somebody_reads_it(asked):
    source = ChunkedPrefill(1, [4, 9, 1], 10, 4, slot_index=2)
    source.publish(8, "event")
    if asked:
        assert source.acquire(("decode",), 1)
    source.replace_blocks([4, 7, 8], slot_index=3)
    if asked:  # it may have read a block that is somebody else's now
        assert source.cancelled and source.block_ids == (4, 9, 1)
        return
    assert source.block_ids == (4, 7, 8) and source.slot_index == 3
    assert not source.num_ready_blocks and not source.cancelled
    with pytest.raises(ValueError):
        source.replace_blocks([4, 7])
