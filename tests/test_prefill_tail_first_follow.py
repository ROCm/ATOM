# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""ATOM_PREFILL_TAIL_FIRST (which running prefill takes its chunk first) and
ATOM_PREFILL_FOLLOW (a request whose prompt starts with one now prefilling waits)."""

import pytest
from conftest import MockConfig

from atom.model_engine.prefix_hash import ship_prompt_hash_chain
from atom.model_engine.scheduler import Scheduler
from atom.model_engine.sequence import SequenceStatus
from atom.utils import envs


def _sched(monkeypatch, *, tail=None, follow=None, max_tokens=16):
    for name, value in (("TAIL_FIRST", tail), ("FOLLOW", follow)):
        name = f"ATOM_PREFILL_{name}"
        if value is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, str(value))
    return Scheduler(
        MockConfig(
            max_num_seqs=8,
            num_kvcache_blocks=256,
            kv_cache_block_size=4,
            max_model_len=512,
            max_num_batched_tokens=max_tokens,
            enable_prefix_caching=True,
        )
    )


def _running(sched, seq, done):
    assert sched.block_manager.allocate(seq, 0)
    seq.num_cached_tokens = done
    seq.is_partial_prefill = True
    seq.status = SequenceStatus.RUNNING
    sched._partial_prefill_count += 1
    sched.running.append(seq)


@pytest.mark.parametrize("tail, first", [(None, "long"), (0, "long"), (8, "short")])
def test_the_prefill_with_the_shortest_tail_goes_first(
    monkeypatch, seq_factory, tail, first
):
    sched = _sched(monkeypatch, tail=tail, max_tokens=128)
    long, short = seq_factory(list(range(100, 400))), seq_factory(list(range(20)))
    _running(sched, long, 4)
    _running(sched, short, 16)
    batch, selected = sched.schedule()
    if first == "long":  # it fills the pass alone, and again the next
        assert list(selected) == [long.id]
    else:
        assert next(iter(selected)) == short.id and long.id in selected
        # What is left of the pass goes out on the chunk grid.
        assert list(batch.num_scheduled_tokens) == [4, 64]


@pytest.mark.parametrize("follow, admitted", [(None, 2), (0, 2), (8, 1), (100, 2)])
def test_a_request_waits_for_the_prefill_of_its_own_prefix(
    monkeypatch, seq_factory, follow, admitted
):
    sched = _sched(monkeypatch, follow=follow, max_tokens=64)
    prompt = list(range(100, 116))
    first, second = seq_factory(prompt), seq_factory(prompt + [1, 2, 3, 4])
    other = seq_factory([7] * 8)
    for seq in (first, second, other):
        ship_prompt_hash_chain(seq, 4)  # as the frontend: only whole chains count
        sched.add(seq)
    _, selected = sched.schedule()
    assert first.id in selected and other.id in selected
    assert (second.id in selected) == (admitted == 2)
    assert (second in sched.waiting) == (admitted == 1)


def test_a_pass_that_only_holds_followers_counts_as_a_prefix_wait(
    monkeypatch, seq_factory
):
    sched = _sched(monkeypatch, follow=8, max_tokens=64)
    prompt = list(range(100, 132))
    first, second = seq_factory(prompt), seq_factory(prompt + [1, 2, 3, 4])
    for seq in (first, second):
        ship_prompt_hash_chain(seq, 4)
    _running(sched, first, 16)
    sched.add(second)
    stops = []
    monkeypatch.setattr(sched.metrics, "record_admission_stop", stops.append)
    _, selected = sched.schedule()  # room for both, but for the hold
    assert set(selected) == {first.id} and second in sched.waiting
    assert stops == ["inflight_prefix_wait"]


def test_both_are_off_by_default(monkeypatch):
    monkeypatch.delenv("ATOM_PREFILL_TAIL_FIRST", raising=False)
    monkeypatch.delenv("ATOM_PREFILL_FOLLOW", raising=False)
    assert envs.ATOM_PREFILL_TAIL_FIRST == envs.ATOM_PREFILL_FOLLOW == 0
