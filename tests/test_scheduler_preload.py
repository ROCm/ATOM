# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Scheduler._settle_preloads.

A Preload instruction (`Sequence.preload_only`) waits where a request waits, so
the early tier load allocates its blocks and submits its load; it ends once the
load landed (or there is none to wait for), having forwarded nothing. What it
loaded stays in the device cache as any cached prefix does: nothing holds it.
"""

from conftest import MockConfig
from test_lmcache_mp import fake_lmcache_modules  # noqa: F401
from test_scheduler_early_load import _Connector, _Delayer, _free

from atom.model_engine.prefill_backlog import prefill_backlog
from atom.model_engine.request import PRELOAD_REASON
from atom.model_engine.scheduler import Scheduler
from atom.model_engine.sequence import SequenceStatus

PROMPT = list(range(16))


class _LoadingConnector(_Connector):
    """The double, recording on a request what its load covers as a tier's
    connector does when the request's blocks are allocated."""

    def update_state_after_alloc(self, seq):
        super().update_state_after_alloc(seq)
        seq.offload_load_start_tokens = int(seq.num_cached_tokens)
        seq.offload_loaded_tokens = self.match[0]


def _make(monkeypatch, seq_factory, preloads=1, requests=0, connector=True, **config):
    """A scheduler with `preloads` Preload instructions, then `requests` requests,
    of other prompts each."""
    monkeypatch.setenv("OFFLOAD_MIN_LOAD_TOKENS", "0")
    config = {
        "max_num_seqs": 8,
        "max_num_batched_tokens": 64,
        "num_kvcache_blocks": 100,
        **config,
    }
    sched = Scheduler(MockConfig(**config))
    if connector:
        sched.kv_connector = _LoadingConnector()
    delayer = _Delayer()
    sched.set_prefill_delayer(delayer)
    seqs = []
    for i in range(preloads + requests):
        seq = seq_factory([100 * i + token for token in PROMPT])
        seq.preload_only = i < preloads
        sched.add(seq)
        seqs.append(seq)
    return sched, delayer, seqs


def _prefills(result) -> int:
    return 0 if result is None else result[0].total_seqs_num_prefill


def test_a_preload_loads_its_prefix_and_ends_without_a_prefill(
    monkeypatch, seq_factory
):
    sched, delayer, (seq,) = _make(monkeypatch, seq_factory, enable_prefix_caching=True)
    free = _free(sched)
    delayer.allow = True  # a FIRE on every tick: a request would prefill

    assert _prefills(sched.schedule()) == 0
    assert seq.status == SequenceStatus.WAITING_FOR_REMOTE_KVS
    assert sched.kv_connector.allocs == [seq.id]
    assert sched.take_rejected() == []

    sched.finished_recving_kv_req_ids.append(seq.id)
    assert _prefills(sched.schedule()) == 0

    assert sched.take_rejected() == [seq]
    assert seq.status == SequenceStatus.FINISHED
    assert seq.leave_reason == PRELOAD_REASON
    assert seq.preloaded_tokens == 8  # the connector's tier hit
    assert not seq.completion_token_ids
    assert seq not in sched.waiting and not sched._preloads
    assert sched._num_parked_remote_kv == 0
    assert seq.id not in sched._early_load.entries
    assert _free(sched) == free  # its blocks are free again

    # What it loaded stays in the device cache: the next request with that
    # prefix finds it there.
    follower = seq_factory([*seq.token_ids, 7, 7, 7, 7])
    hit_blocks = sched.block_manager.can_allocate_memoized(follower)
    assert hit_blocks * sched.block_manager.hash_block_size == 8


def test_a_preload_with_nothing_to_load_ends_on_its_first_tick(
    monkeypatch, seq_factory
):
    sched, delayer, (seq,) = _make(monkeypatch, seq_factory)
    sched.kv_connector.match = (0, False)  # the tier holds nothing of it
    delayer.allow = True

    assert _prefills(sched.schedule()) == 0

    assert sched.take_rejected() == [seq]
    assert seq.leave_reason == PRELOAD_REASON
    assert seq.preloaded_tokens == 0
    assert not seq.block_table and not sched.waiting
    assert sched.kv_connector.allocs == []


def test_a_preload_ends_at_once_on_an_engine_without_a_tier(monkeypatch, seq_factory):
    sched, _, (seq,) = _make(monkeypatch, seq_factory, connector=False)

    sched.schedule()

    assert sched.take_rejected() == [seq]
    assert seq.leave_reason == PRELOAD_REASON
    assert seq.preloaded_tokens == 0


def test_a_preload_whose_lookup_is_unanswered_waits_then_ends(monkeypatch, seq_factory):
    sched, delayer, (seq,) = _make(monkeypatch, seq_factory)
    sched.kv_connector.not_ready_ids = {seq.id}
    delayer.allow = True

    assert _prefills(sched.schedule()) == 0  # never prefilled, FIRE or not
    assert seq.status == SequenceStatus.WAITING and seq in sched.waiting
    assert sched.take_rejected() == []

    monkeypatch.setattr(Scheduler, "_PRELOAD_WAIT_S", 0.0)
    assert _prefills(sched.schedule()) == 0
    assert sched.take_rejected() == [seq]
    assert seq.preloaded_tokens == 0 and not seq.block_table


def test_a_failed_load_ends_the_preload(monkeypatch, seq_factory):
    sched, _, (seq,) = _make(monkeypatch, seq_factory)
    free = _free(sched)
    sched.schedule()
    assert seq.status == SequenceStatus.WAITING_FOR_REMOTE_KVS

    sched.failed_recving_kv_req_ids.append(seq.id)
    sched.schedule()

    assert sched.take_rejected() == [seq]
    assert seq.leave_reason == PRELOAD_REASON
    assert seq.preloaded_tokens == 0
    assert sched._num_parked_remote_kv == 0 and _free(sched) == free


def test_requests_behind_a_preload_prefill_as_without_it(monkeypatch, seq_factory):
    sched, delayer, (preload, request) = _make(monkeypatch, seq_factory, requests=1)
    sched.kv_connector.not_ready_ids = {preload.id}
    sched.schedule()  # HOLD: the request parks for its load
    assert request.status == SequenceStatus.WAITING_FOR_REMOTE_KVS
    sched.finished_recving_kv_req_ids.append(request.id)

    delayer.allow = True
    _batch, scheduled = sched.schedule()

    assert list(scheduled) == [request.id]
    assert list(sched.waiting) == [preload]
    assert preload.status == SequenceStatus.WAITING


def test_a_preload_counts_as_no_prefill_work(monkeypatch, seq_factory):
    sched, _, (preload, request) = _make(monkeypatch, seq_factory, requests=1)

    assert sched.pending_prefill_tokens(preload) == 0
    assert list(sched._waiting_prefills()) == [request]
    assert prefill_backlog(sched) == len(PROMPT)  # the request's alone
    assert sched._arrived_requests == 1
    assert sched.get_next_batch_info() == (True, len(PROMPT), 1)


def test_a_rank_with_a_preload_has_work_until_its_load_is_in_flight(
    monkeypatch, seq_factory
):
    sched, _, (seq,) = _make(monkeypatch, seq_factory)
    assert sched.has_forward_work()  # a pass submits its load

    sched.schedule()
    assert seq.status == SequenceStatus.WAITING_FOR_REMOTE_KVS
    assert not sched.has_forward_work()  # it lands without a forward

    sched.finished_recving_kv_req_ids.append(seq.id)
    assert sched.has_forward_work()  # a pass ends it


def test_an_aborted_preload_is_reclaimed_as_a_request_is(monkeypatch, seq_factory):
    sched, _, (seq,) = _make(monkeypatch, seq_factory)
    sched.schedule()
    assert seq.status == SequenceStatus.WAITING_FOR_REMOTE_KVS

    assert sched.abort_request(seq.id)
    sched.finished_recving_kv_req_ids.append(seq.id)
    sched.schedule()

    assert sched.take_rejected() == [seq]
    assert seq.leave_reason == "aborted"
    assert not sched.waiting and not sched._preloads


def test_a_drain_holds_a_preload_that_has_not_loaded(monkeypatch, seq_factory):
    sched, _, (seq,) = _make(monkeypatch, seq_factory)
    sched.admission_closed = True

    sched.schedule()

    assert seq.status == SequenceStatus.WAITING and not seq.block_table
    assert sched.kv_connector.allocs == []


# ------------------------ what the device cache holds ---------------------- #
BLOCK = 4  # MockConfig's kv_cache_block_size


def _cached(monkeypatch, seq_factory, **kwargs):
    """`_make` on a rank whose device cache is indexed by prefix."""
    return _make(monkeypatch, seq_factory, enable_prefix_caching=True, **kwargs)


def _load(sched, *seqs):
    """Run the instructions' loads to their end; what ended, in order."""
    sched.schedule()
    for seq in seqs:
        assert seq.status == SequenceStatus.WAITING_FOR_REMOTE_KVS
        sched.finished_recving_kv_req_ids.append(seq.id)
    sched.schedule()
    return sched.take_rejected()


def _hit_tokens(sched, seq_factory, prompt) -> int:
    follower = seq_factory([*prompt, 7, 7, 7, 7])
    blocks = sched.block_manager.can_allocate_memoized(follower)
    return blocks * sched.block_manager.hash_block_size


def _fill(sched, seq_factory, blocks: int):
    """Take `blocks` free blocks for a prompt of its own, as a request would."""
    filler = seq_factory([5000 + token for token in range(blocks * BLOCK)])
    sched.block_manager.allocate(filler)
    return filler


def test_a_loaded_prefix_lasts_until_the_pool_hands_its_blocks_out(
    monkeypatch, seq_factory
):
    """Nothing holds what an instruction loaded: it is a cached prefix like any
    other, there for the next request until other requests take its blocks."""
    sched, _, (seq,) = _cached(monkeypatch, seq_factory)
    free = _free(sched)
    assert _load(sched, seq) == [seq]
    sched.schedule()
    assert _free(sched) == free  # the instruction's blocks are free again
    assert _hit_tokens(sched, seq_factory, seq.token_ids) == 8

    # Requests that leave its blocks alone leave the prefix where it is.
    sched.block_manager.deallocate(_fill(sched, seq_factory, free - 2))
    assert _hit_tokens(sched, seq_factory, seq.token_ids) == 8

    sched.block_manager.deallocate(_fill(sched, seq_factory, free))
    assert _hit_tokens(sched, seq_factory, seq.token_ids) == 0


def test_a_preload_of_a_prefix_the_cache_holds_ends_at_once(monkeypatch, seq_factory):
    """The instruction a router sends after a response whose rank still holds
    the prompt: nothing is to load, so it does not wait for the early load."""
    sched, _, (first,) = _cached(monkeypatch, seq_factory)
    sched.kv_connector.match = (12, True)  # all a hit of 16 tokens can cover
    _load(sched, first)
    sched.schedule()
    free = _free(sched)
    allocs = list(sched.kv_connector.allocs)

    again = seq_factory(list(first.token_ids))
    again.preload_only = True
    sched.kv_connector.not_ready_ids = {again.id}  # no early load reaches it
    sched.add(again)
    sched.schedule()

    assert sched.take_rejected() == [again]
    assert again.leave_reason == PRELOAD_REASON and again.preloaded_tokens == 12
    assert sched.kv_connector.allocs == allocs and not again.block_table
    assert _free(sched) == free  # and it holds nothing of it


def test_a_preload_of_a_prefix_partly_held_waits_for_its_load(monkeypatch, seq_factory):
    sched, _, (first,) = _cached(monkeypatch, seq_factory)
    _load(sched, first)  # 8 of its 16 tokens
    sched.schedule()

    again = seq_factory(list(first.token_ids))
    again.preload_only = True
    sched.kv_connector.not_ready_ids = {again.id}
    sched.add(again)
    sched.schedule()

    assert sched.take_rejected() == [] and again in sched.waiting
