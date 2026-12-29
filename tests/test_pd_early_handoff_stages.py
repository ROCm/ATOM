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
from pd_stages import PdStages
from test_mooncake_store_state_removal import LeasedStore
from test_prefill_shortest_first import SWITCH
from test_state_checkpoint import paged_copy_config

from atom.kv_transfer.disaggregation.chunked_prefill import ChunkedPrefill
from atom.model_engine.scheduler import ScheduledBatchOutput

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


@pytest.mark.parametrize("seed", range(3))
def test_every_byte_of_a_hand_over_is_the_prompts(monkeypatch, cluster, seed):
    pipe = _stages(monkeypatch, cluster, seed)
    _converse(pipe, seed)
    assert len(pipe.decode.complete) == len(pipe.by_transfer) == 40
    pipe.assert_nothing_left()


@pytest.mark.parametrize("seed", range(4))
def test_a_request_whose_load_failed_is_sent_from_the_blocks_it_was_computed_into(
    monkeypatch, cluster, seed
):
    """A failed load gives back the prefix in HBM it stood on, which others may use, and
    the prompt is computed into other blocks than the workers were told of."""
    pipe = _stages(monkeypatch, cluster, seed)
    failed = _reads_fail(monkeypatch, seed, 0.03)
    changed = _changed_tables(monkeypatch, pipe)
    _converse(pipe, seed)
    assert failed and changed
    assert len(pipe.decode.complete) == len(pipe.by_transfer) == 40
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
