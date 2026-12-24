# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""On a P/D prefill server, a waiting request whose KV does not fit HBM yet,
or whose chunk does not fit the rest of the step's budget, keeps its place at
the head while requests behind it that fit are admitted."""

from types import SimpleNamespace

import pytest
from conftest import MockConfig
from test_mixed_budget_consistency import _decode
from test_state_checkpoint import (
    BLOCK,
    DEFAULT_STATE_RUNTIME,
    MIN_FORK,
    PAGED_COPY_RUNTIME,
    ckpt_config,
)

from atom.kv_transfer.disaggregation import blocked_head_walk
from atom.kv_transfer.disaggregation.blocked_head_walk import BlockedHeadWalk
from atom.model_engine import scheduler as scheduler_mod
from atom.model_engine.scheduler import Scheduler
from atom.model_engine.sequence import Sequence, SequenceStatus


def _seq(n):
    return Sequence(list(range(3, 3 + n)), 4)


def _cache_prefix(bm, seq):
    """Leave `seq`'s blocks cached and free in `bm`'s pool, if they fit."""
    hit = bm.can_allocate(seq)
    if hit >= 0 and bm.allocate(seq, hit):
        bm.hash_blocks(seq, seq.num_tokens)
        bm.deallocate(seq)


def _leave_checkpoints(bm, prompt):
    """Prefill `prompt` a block at a time and free it, leaving a state
    checkpoint at each boundary the runtime keeps one for."""
    seq = Sequence(list(prompt), BLOCK, has_per_req_cache=True)
    assert bm.allocate(seq, bm.can_allocate(seq))
    for start in range(0, len(prompt), BLOCK):
        bm.take_state_maintenance_ops()
        seq.num_forwards += 1
        bm.hash_blocks(seq, BLOCK, start_tokens=start)
        seq.num_cached_tokens = start + BLOCK
        bm.take_state_maintenance_ops()
        bm.complete_previous_state_batch()
    bm.deallocate(seq)


def _producer(monkeypatch, sched, on):
    """`on`: the role that walks past (a P/D prefill server), whose connector
    supplies the walk (`blocked_head_walk`)."""
    monkeypatch.setattr(sched, "blocked_head_walk", BlockedHeadWalk() if on else None)


def _setup(monkeypatch, on, max_s=10.0):
    monkeypatch.setattr(blocked_head_walk, "WALK_PAST_MAX_S", max_s)
    # 10 blocks of 4 tokens; a running 32-token prompt holds 8 of them, so a
    # 16-token prompt does not fit now and a 4-token one does.
    sched = Scheduler(MockConfig(num_kvcache_blocks=10))
    _producer(monkeypatch, sched, on)
    sched.add(_seq(32))
    assert sched.schedule() is not None
    big, small = _seq(16), _seq(4)
    sched.add(big)
    sched.add(small)
    return sched, big, small


def _scheduled_ids(sched):
    """The waiting requests this pass admitted (the running one decodes)."""
    waiting = {s.id for s in sched.waiting}
    out = sched.schedule()
    if out is None:
        return set()
    _batch, seqs = out
    return set(seqs) & waiting


def test_another_role_the_head_blocks_the_queue(monkeypatch):
    sched, big, small = _setup(monkeypatch, on=False)
    assert _scheduled_ids(sched) == set()
    assert [s.id for s in sched.waiting] == [big.id, small.id]


def test_on_a_request_behind_an_hbm_short_head_is_admitted(monkeypatch):
    sched, big, small = _setup(monkeypatch, on=True)
    assert _scheduled_ids(sched) == {small.id}
    # The short one keeps its place at the head.
    assert sched.waiting[0].id == big.id
    assert big.id in sched.blocked_head_walk._since


def test_past_its_window_the_short_request_blocks_again(monkeypatch):
    sched, big, small = _setup(monkeypatch, on=True, max_s=5.0)
    # Walked past since t=100; at t=200 it is 100 s past a 5 s window.
    assert sched.blocked_head_walk.walk_past(big.id, 100.0)
    monkeypatch.setattr(scheduler_mod.time, "monotonic", lambda: 200.0)
    assert _scheduled_ids(sched) == set()
    assert [s.id for s in sched.waiting] == [big.id, small.id]


def test_a_zero_window_walks_past_nothing(monkeypatch):
    sched, big, small = _setup(monkeypatch, on=True, max_s=0.0)
    assert _scheduled_ids(sched) == set()
    assert [s.id for s in sched.waiting] == [big.id, small.id]


def test_a_rejected_head_leaves_the_tracked_map(monkeypatch):
    sched, big, _small = _setup(monkeypatch, on=True)
    assert _scheduled_ids(sched)
    assert big.id in sched.blocked_head_walk._since
    sched.waiting.remove(big)
    sched._finish_rejected_waiting(big)
    assert big.id not in sched.blocked_head_walk._since


def test_a_waiting_heads_window_never_restarts():
    """However many heads are tracked, one whose window ended blocks the queue
    until it leaves it: its window does not start again."""
    walk = BlockedHeadWalk()
    assert walk.walk_past(-1, 0.0)
    for seq_id in range(5000):
        walk.walk_past(seq_id, 1000.0)
    assert not walk.walk_past(-1, 1000.0)
    walk.forget(-1)
    assert walk.walk_past(-1, 1000.0)


@pytest.mark.parametrize("on", [False, True])
def test_the_prefillable_probe_reaches_as_far_as_admission(monkeypatch, on):
    sched, _big, _small = _setup(monkeypatch, on=on)
    assert sched._can_admit_head_prefill(sched._prefill_limits()) == on


def test_the_probe_reaches_a_fitting_request_past_four_blocked_heads(monkeypatch):
    """Walked-past heads are not counted as examined: four HBM-short heads
    ahead of one that fits still report a prefillable rank, as Phase 2
    admits it."""
    sched, _big, small = _setup(monkeypatch, on=True)
    sched.waiting.remove(small)
    for _ in range(3):
        sched.add(_seq(16))
    sched.add(small)
    assert sched._can_admit_head_prefill(sched._prefill_limits())
    assert _scheduled_ids(sched) == {small.id}


def _budget_setup(monkeypatch, on):
    """A 20-token prompt, then a 24-token one that must prefill whole (atomic),
    then an 8-token one, under a 32-token step budget: after the first the
    atomic one does not fit what is left (defer `prefill_budget`), the
    8-token one does."""
    sched = Scheduler(MockConfig(num_kvcache_blocks=64, max_num_batched_tokens=32))
    _producer(monkeypatch, sched, on)
    first, big, small = _seq(20), _seq(24), _seq(8)
    monkeypatch.setattr(sched, "_requires_atomic_prefill", lambda seq: seq is big)
    for seq in (first, big, small):
        sched.add(seq)
    return sched, first, big, small


def test_another_role_a_head_over_the_budget_blocks_the_queue(monkeypatch):
    sched, first, big, small = _budget_setup(monkeypatch, on=False)
    assert _scheduled_ids(sched) == {first.id}
    assert [s.id for s in sched.waiting] == [big.id, small.id]


def test_on_a_request_behind_a_head_over_the_budget_is_admitted(monkeypatch):
    sched, first, big, small = _budget_setup(monkeypatch, on=True)
    assert _scheduled_ids(sched) == {first.id, small.id}
    assert [s.id for s in sched.waiting] == [big.id]
    assert big.id in sched.blocked_head_walk._since


def test_admission_ends_the_walked_past_window(monkeypatch):
    sched, _first, big, _small = _budget_setup(monkeypatch, on=True)
    _scheduled_ids(sched)
    assert big.id in sched.blocked_head_walk._since
    # The next step's budget fits it whole: admitted, its window ends.
    assert big.id in _scheduled_ids(sched)
    assert big.id not in sched.blocked_head_walk._since


# ── an offload tier beside the P/D transport: a load parks, then lands ──────


def _offload_producer(monkeypatch, max_s=10.0):
    """A P/D prefill server with an offload tier: every prompt's lookup hits
    its first block and parks for the load; `land` reports the load done, as
    the worker's output would. A 40-token step budget, chunked prefill off: a
    chunk that does not fit the rest of the step waits whole."""
    from test_scheduler import _OffloadMixinStub

    from atom.kv_transfer.disaggregation import KVConnectorOutput

    monkeypatch.setattr(blocked_head_walk, "WALK_PAST_MAX_S", max_s)
    sched = Scheduler(
        MockConfig(
            max_num_seqs=8,
            max_num_batched_tokens=40,
            num_kvcache_blocks=32,
            kv_cache_block_size=16,
            enable_chunked_prefill=False,
        )
    )
    _producer(monkeypatch, sched, True)

    class _Tier(_OffloadMixinStub):
        _do_load = False

        def get_num_new_matched_tokens(self, seq):
            return (16, True) if seq.num_tokens > 16 else (0, False)

        def should_park_for_load_after_alloc(self, seq):
            return seq.num_tokens > 16

        def build_connector_meta(self):
            return None

        def update_state_after_alloc(self, seq): ...

    sched.kv_connector = _Tier()

    def land(*seqs):
        for seq in seqs:
            seq.offload_loaded_tokens = 16
        sched._update_from_kv_xfer_finished(
            KVConnectorOutput(finished_loading={seq.id for seq in seqs})
        )

    return sched, land


def _prompt(first, n):
    return Sequence(list(range(first, first + n)), 16)


def _admitted(sched):
    out = sched.schedule()
    return [] if out is None else list(out[0].req_ids)


def _two_parked(sched):
    """Two 40-token prompts, each admitted and parked for its 16-token load in
    a step of its own: back, each has a 24-token chunk, and the second's does
    not fit what the first leaves of a step (16)."""
    first, second = _prompt(100, 40), _prompt(200, 40)
    for seq in (first, second):
        sched.add(seq)
        assert _admitted(sched) == []
        assert seq.status == SequenceStatus.WAITING_FOR_REMOTE_KVS
    return first, second


def test_a_resumed_request_whose_chunk_does_not_fit_is_walked_past(monkeypatch):
    """Back from its tier load, a request whose next chunk does not fit what is
    left of the step keeps its place, and a smaller request behind it is
    admitted in the same step."""
    sched, land = _offload_producer(monkeypatch)
    first, second = _two_parked(sched)
    land(first, second)
    small = _prompt(500, 8)
    sched.add(small)
    assert _admitted(sched) == [first.id, small.id]
    assert second in sched.waiting and second.id in sched.blocked_head_walk._since


def test_a_request_parked_for_its_load_starts_a_fresh_window(monkeypatch):
    """A request walked past and then parked for its load leaves the walk; back
    after longer than the window, it is walked past again instead of blocking."""
    now = [100.0]
    monkeypatch.setattr(scheduler_mod.time, "monotonic", lambda: now[0])
    sched, land = _offload_producer(monkeypatch, max_s=5.0)
    first, second = _prompt(100, 40), _prompt(200, 40)
    sched.add(first)
    assert _admitted(sched) == []
    assert sched.blocked_head_walk.walk_past(second.id, now[0])  # walked past at t=100
    sched.add(second)
    assert _admitted(sched) == []  # admitted and parked
    assert second.id not in sched.blocked_head_walk._since
    now[0] = 200.0  # well past the first walk's 5 s window
    land(first, second)
    small = _prompt(500, 8)
    sched.add(small)
    assert _admitted(sched) == [first.id, small.id]
    assert second in sched.waiting


@pytest.mark.parametrize("on", [False, True])
def test_the_local_probe_walks_past_a_blocked_head_as_admission_does(monkeypatch, on):
    """The local coalescer's probe (`_probe_local_prefill_work`) counts the
    request behind an HBM-short head on a P/D prefill server, as Phase 2 admits
    it; elsewhere it stops at that head, as Phase 2 does."""
    from atom.model_engine.scheduler import PrefillLimits

    sched, _big, small = _setup(monkeypatch, on=on)
    prefillable, pending, fresh, _ = sched._probe_local_prefill_work(
        PrefillLimits(sched.max_num_batched_tokens)
    )
    assert (prefillable, pending, fresh) == ((True, 4, 1) if on else (False, 0, 0))
    assert _scheduled_ids(sched) == ({small.id} if on else set())


@pytest.mark.parametrize("on", [False, True])
def test_the_local_probe_walks_past_a_head_over_the_budget(monkeypatch, on):
    """The same for a head the step's budget cannot take whole: the probe
    counts the 8-token request behind it on a P/D prefill server."""
    from atom.model_engine.scheduler import PrefillLimits

    sched, _first, _big, _small = _budget_setup(monkeypatch, on=on)
    prefillable, pending, fresh, _ = sched._probe_local_prefill_work(
        PrefillLimits(sched.max_num_batched_tokens)
    )
    assert prefillable and (pending, fresh) == ((28, 2) if on else (20, 1))


def test_the_local_probe_reaches_as_far_as_admission_past_a_blocked_head(
    monkeypatch,
):
    """Past a walked-past head every further head spends the lookup bypass
    bound (16), in Phase 2 and in the probe alike. Under a 64-token budget: a
    20-token prompt, a 50-token one that must prefill whole and no longer
    fits, then forty one-token requests, of which admission takes 16; the
    probe counts the same."""
    from atom.model_engine.scheduler import PrefillLimits

    monkeypatch.setattr(blocked_head_walk, "WALK_PAST_MAX_S", 10.0)
    sched = Scheduler(
        MockConfig(num_kvcache_blocks=200, max_num_seqs=64, max_num_batched_tokens=64)
    )
    _producer(monkeypatch, sched, True)
    first, big = _seq(20), _seq(50)
    small = [_seq(1) for _ in range(40)]
    monkeypatch.setattr(sched, "_requires_atomic_prefill", lambda seq: seq is big)
    for seq in (first, big, *small):
        sched.add(seq)
    prefillable, pending, fresh, _ = sched._probe_local_prefill_work(
        PrefillLimits(sched.max_num_batched_tokens)
    )
    admitted = _scheduled_ids(sched)
    assert first.id in admitted and big.id not in admitted and len(admitted) == 17
    assert prefillable and (pending, fresh) == (20 + 16, 17)


def test_entries_admission_cannot_take_still_spend_the_bound_past_a_walk(
    monkeypatch,
):
    """Phase 2 spends the bound on every entry it pops past a walked head, a
    parked load in flight included; the probe charges the same entries, so 16
    of them between the walked head and the fitting requests leave the probe,
    like admission, with nothing behind them."""
    from atom.model_engine.scheduler import PrefillLimits
    from atom.model_engine.sequence import SequenceStatus

    monkeypatch.setattr(blocked_head_walk, "WALK_PAST_MAX_S", 10.0)
    sched = Scheduler(
        MockConfig(num_kvcache_blocks=200, max_num_seqs=64, max_num_batched_tokens=64)
    )
    _producer(monkeypatch, sched, True)
    first, big = _seq(20), _seq(50)
    loading = [_seq(8) for _ in range(16)]
    small = [_seq(1) for _ in range(20)]
    monkeypatch.setattr(sched, "_requires_atomic_prefill", lambda seq: seq is big)
    for seq in (first, big):
        sched.add(seq)
    for seq in loading:  # parked for a load still in flight
        seq.status = SequenceStatus.WAITING_FOR_REMOTE_KVS
        sched.waiting.append(seq)
    for seq in small:
        sched.add(seq)
    prefillable, pending, fresh, _ = sched._probe_local_prefill_work(
        PrefillLimits(sched.max_num_batched_tokens)
    )
    assert prefillable and (pending, fresh) == (20, 1)
    assert _scheduled_ids(sched) == {first.id}


def test_the_head_probe_spends_the_bound_past_a_walk_as_admission_does(
    monkeypatch,
):
    """`_can_admit_head_prefill` charges the bound by Phase 2's rule
    (`_spends_bypass`) once it walked past a blocked head: with a bound of 3
    (`max_num_seqs` 3), three parked loads in flight between an HBM-short head
    and a fitting request spend it, so admission takes nothing and the probe
    reports no prefill."""
    from atom.model_engine.sequence import SequenceStatus

    monkeypatch.setattr(blocked_head_walk, "WALK_PAST_MAX_S", 10.0)
    sched = Scheduler(MockConfig(num_kvcache_blocks=10, max_num_seqs=3))
    _producer(monkeypatch, sched, True)
    sched.add(_seq(32))  # holds 8 of the 10 blocks
    assert sched.schedule() is not None
    big, small = _seq(16), _seq(4)
    sched.add(big)
    for _ in range(3):  # parked for a load still in flight
        seq = _seq(4)
        seq.status = SequenceStatus.WAITING_FOR_REMOTE_KVS
        sched.waiting.append(seq)
    sched.add(small)
    assert sched._prefix_bypass_limit() == 3
    assert not sched._can_admit_head_prefill(sched._prefill_limits())
    assert _scheduled_ids(sched) == set()


def test_a_lookup_waiter_past_a_walk_is_charged_once(monkeypatch):
    """Past a walked blocked head each lookup waiter spends one of the bound
    (16), as in Phase 2, not two: eight of them and then a fitting request
    leave the probe reporting that request."""
    monkeypatch.setattr(blocked_head_walk, "WALK_PAST_MAX_S", 10.0)
    sched = Scheduler(MockConfig(num_kvcache_blocks=10, max_num_seqs=64))
    _producer(monkeypatch, sched, True)
    sched.add(_seq(32))  # holds 8 of the 10 blocks
    assert sched.schedule() is not None
    big, small = _seq(16), _seq(4)
    waiters = [_seq(4) for _ in range(8)]
    for seq in (big, *waiters, small):
        sched.add(seq)
    ids = {seq.id for seq in waiters}
    monkeypatch.setattr(sched, "_head_waits_on_tier_lookup", lambda seq: seq.id in ids)
    assert sched._prefix_bypass_limit() == 16
    assert sched._can_admit_head_prefill(sched._prefill_limits())


@pytest.mark.parametrize("on", [False, True])
def test_the_local_probe_walks_a_head_waiting_below_its_resume(monkeypatch, on):
    """A head whose chunk would end at or below its resume point
    (`_waits_below_resume`, a replay's backed-off start against what is left
    of the step) is walked on a P/D prefill server by admission and the probe
    alike: the request behind it is counted and admitted."""
    from atom.model_engine.scheduler import PrefillLimits

    monkeypatch.setattr(blocked_head_walk, "WALK_PAST_MAX_S", 10.0)
    sched = Scheduler(MockConfig(num_kvcache_blocks=64, max_num_batched_tokens=32))
    _producer(monkeypatch, sched, on)
    head, small = _seq(12), _seq(8)
    for seq in (head, small):
        sched.add(seq)
    monkeypatch.setattr(sched, "_waits_below_resume", lambda seq, *a: seq is head)
    prefillable, pending, fresh, _ = sched._probe_local_prefill_work(
        PrefillLimits(sched.max_num_batched_tokens)
    )
    assert (prefillable, pending, fresh) == ((True, 8, 1) if on else (False, 0, 0))
    assert _scheduled_ids(sched) == ({small.id} if on else set())


def _hbm_short_head_then_loads(monkeypatch, head, max_num_seqs=3):
    """A P/D prefill server with a bound of 3 (`max_num_seqs` 3): a running
    32-token prompt holds 8 of 10 blocks, then ``head``, three parked loads in
    flight that spend the bound, and a 4-token request that fits."""
    monkeypatch.setattr(blocked_head_walk, "WALK_PAST_MAX_S", 10.0)
    sched = Scheduler(MockConfig(num_kvcache_blocks=10, max_num_seqs=max_num_seqs))
    _producer(monkeypatch, sched, True)
    sched.add(_seq(32))
    assert sched.schedule() is not None
    small = _seq(4)
    sched.add(head)
    for _ in range(3):  # parked for a load still in flight
        seq = _seq(4)
        seq.status = SequenceStatus.WAITING_FOR_REMOTE_KVS
        sched.waiting.append(seq)
    sched.add(small)
    assert sched._prefix_bypass_limit() == 3
    return sched


def test_past_an_hbm_short_head_the_local_probe_spends_the_bound(monkeypatch):
    """Past a head HBM cannot take (`can_allocate_memoized` refuses) the local
    probe spends the bound as Phase 2 does: three parked loads behind it use
    it up, so neither counts nor admits the fitting request after them."""
    from atom.model_engine.scheduler import PrefillLimits

    sched = _hbm_short_head_then_loads(monkeypatch, _seq(16))
    prefillable, pending, fresh, _ = sched._probe_local_prefill_work(
        PrefillLimits(sched.max_num_batched_tokens)
    )
    assert (prefillable, pending, fresh) == (False, 0, 0)
    assert _scheduled_ids(sched) == set()


def test_past_a_head_waiting_below_its_resume_the_local_probe_spends_the_bound(
    monkeypatch,
):
    """The same past a head walked for waiting below its resume point
    (`_waits_below_resume`): the bound is spent by the loads behind it."""
    from atom.model_engine.scheduler import PrefillLimits

    head = _seq(4)
    sched = _hbm_short_head_then_loads(monkeypatch, head)
    monkeypatch.setattr(sched, "_waits_below_resume", lambda seq, *a: seq is head)
    prefillable, pending, fresh, _ = sched._probe_local_prefill_work(
        PrefillLimits(sched.max_num_batched_tokens)
    )
    assert (prefillable, pending, fresh) == (False, 0, 0)
    assert _scheduled_ids(sched) == set()


def test_a_shared_prefix_waiter_past_a_walk_is_charged_once(monkeypatch):
    """Past a walked blocked head each request waiting for its prefix from
    another rank's pool (`shared_prefix_pending`) spends one of the bound
    (16), as in Phase 2, not two: eight of them and then a fitting request
    leave the head probe reporting that request, and admission takes it."""
    monkeypatch.setattr(blocked_head_walk, "WALK_PAST_MAX_S", 10.0)
    sched = Scheduler(MockConfig(num_kvcache_blocks=10, max_num_seqs=64))
    _producer(monkeypatch, sched, True)
    sched.add(_seq(32))  # holds 8 of the 10 blocks
    assert sched.schedule() is not None
    big, small = _seq(16), _seq(4)
    waiters = [_seq(4) for _ in range(8)]
    for seq in (big, *waiters, small):
        sched.add(seq)
    ids = {seq.id for seq in waiters}
    monkeypatch.setattr(
        sched.block_manager, "shared_prefix_pending", lambda seq: seq.id in ids
    )
    assert sched._prefix_bypass_limit() == 16
    assert sched._can_admit_head_prefill(sched._prefill_limits())
    assert small.id in _scheduled_ids(sched)


@pytest.mark.parametrize("kind", ["tier_lookup", "shared_prefix"])
def test_past_a_walk_the_local_probe_does_not_count_a_parked_waiter(monkeypatch, kind):
    """Past a walked blocked head, Phase 2 parks a request whose tier lookup
    is in flight or whose prefix is still copying in from another rank's pool,
    so the local probe does not count its rows: behind an HBM-short head, a
    parked 4-token waiter and a ready 4-token request leave 4 tokens of
    pending work, the ready request's."""
    from atom.model_engine.scheduler import PrefillLimits

    monkeypatch.setattr(blocked_head_walk, "WALK_PAST_MAX_S", 10.0)
    sched = Scheduler(MockConfig(num_kvcache_blocks=10, max_num_seqs=64))
    _producer(monkeypatch, sched, True)
    sched.add(_seq(32))  # holds 8 of the 10 blocks
    assert sched.schedule() is not None
    big, waiter, small = _seq(16), _seq(4), _seq(4)
    for seq in (big, waiter, small):
        sched.add(seq)
    if kind == "tier_lookup":
        monkeypatch.setattr(
            sched, "_head_waits_on_tier_lookup", lambda seq: seq is waiter
        )
    else:
        monkeypatch.setattr(
            sched.block_manager, "shared_prefix_pending", lambda seq: seq is waiter
        )
    prefillable, pending, fresh, _ = sched._probe_local_prefill_work(
        PrefillLimits(sched.max_num_batched_tokens)
    )
    assert (prefillable, pending, fresh) == (True, 4, 1)
    if kind == "shared_prefix":
        # A tier lookup is parked through the connector, which this stand-in
        # does not have, so only the shared-prefix case reaches admission.
        admitted = _scheduled_ids(sched)
        assert small.id in admitted and waiter.id not in admitted


def test_past_a_walk_the_head_probe_is_bounded_by_the_bypass_not_four_entries(
    monkeypatch,
):
    """Main's head probe skipped at most four unschedulable, loading or
    aborted entries; past a walked blocked head Phase 2 is bounded only by the
    bypass bound (16), and so is the probe: four parked loads in flight between an HBM-short head and a
    fitting request leave both reaching that request."""
    monkeypatch.setattr(blocked_head_walk, "WALK_PAST_MAX_S", 10.0)
    sched = Scheduler(MockConfig(num_kvcache_blocks=10, max_num_seqs=64))
    _producer(monkeypatch, sched, True)
    sched.add(_seq(32))  # holds 8 of the 10 blocks
    assert sched.schedule() is not None
    big, small = _seq(16), _seq(4)
    sched.add(big)
    for _ in range(4):  # parked for a load still in flight
        seq = _seq(4)
        seq.status = SequenceStatus.WAITING_FOR_REMOTE_KVS
        sched.waiting.append(seq)
    sched.add(small)
    assert sched._prefix_bypass_limit() == 16
    assert sched._can_admit_head_prefill(sched._prefill_limits())
    assert small.id in _scheduled_ids(sched)


@pytest.mark.parametrize("on", [False, True])
def test_the_cost_estimate_walks_past_a_blocked_head_as_admission_does(monkeypatch, on):
    """DP prefill cost balancing reads `_estimate_prefill_chunk_cost`: past an
    HBM-short head that Phase 2 walks past, the estimate counts the request
    behind it, which admission takes; reporting 0 would let a peer's target
    cut this rank's chunk short."""
    sched, _big, small = _setup(monkeypatch, on=on)
    cost = sched._estimate_prefill_chunk_cost(sched._prefill_limits())
    if on:
        assert cost == sched._chunk_cost(0, small.num_tokens)
        assert _scheduled_ids(sched) == {small.id}
    else:
        assert cost == 0


def test_past_an_hbm_short_head_the_cost_estimate_spends_the_bound(monkeypatch):
    """Parked loads past a walked head spend the bound in the estimate as in
    Phase 2: three of them use up a bound of 3, so the estimate, like
    admission, counts nothing behind them."""
    sched = _hbm_short_head_then_loads(monkeypatch, _seq(16))
    assert sched._estimate_prefill_chunk_cost(sched._prefill_limits()) == 0
    assert _scheduled_ids(sched) == set()


def test_walked_past_heads_do_not_use_up_the_estimates_reach(monkeypatch):
    """With `max_num_seqs` 3, three HBM-short heads ahead of a request that
    fits: Phase 2 walks past them and admits it, and the estimate counts it
    rather than stopping after three entries."""
    monkeypatch.setattr(blocked_head_walk, "WALK_PAST_MAX_S", 10.0)
    sched = Scheduler(MockConfig(num_kvcache_blocks=10, max_num_seqs=3))
    _producer(monkeypatch, sched, True)
    sched.add(_seq(32))
    assert sched.schedule() is not None
    small = _seq(4)
    for _ in range(3):
        sched.add(_seq(16))
    sched.add(small)
    cost = sched._estimate_prefill_chunk_cost(sched._prefill_limits())
    assert cost == sched._chunk_cost(0, small.num_tokens)
    assert _scheduled_ids(sched) == {small.id}


@pytest.mark.parametrize("trial", range(300))
def test_the_probes_and_the_estimate_take_what_phase_2_admits(monkeypatch, trial):
    """Generated queues under step budgets of 16 to 8192 tokens, prompts of 1
    to 8192 tokens, chunked prefill on or off, as a P/D prefill server
    (walking past blocked heads) or not, beside decodes holding seats:
    requests that fit, heads short of KV, parked loads in flight, early loads
    still loading, requests waiting on a shared prefix, requests the
    connector is not ready for, whole prompts (half of them within 4 tokens of
    the budget), tier resumes that own their
    blocks, and requests aborted while they held blocks (finished when the
    abort arrives, which frees them). The local probe, the head probe and
    the DP cost estimate each take exactly what Phase 2 then admits, row for
    row (`_admission_decision`)."""
    import random

    rng = random.Random(trial)
    monkeypatch.setattr(blocked_head_walk, "WALK_PAST_MAX_S", 1e9)
    budget = rng.choice([16, 32, 64, 128, 1024, 8192])
    max_prompt = rng.choice([100, 2000, 8192])
    sched = Scheduler(
        MockConfig(
            num_kvcache_blocks=rng.choice([400, 2500]),
            max_num_seqs=rng.choice([3, 5, 8, 64]),
            max_num_batched_tokens=budget,
            max_model_len=8192,
            enable_chunked_prefill=rng.random() < 0.7,
            enable_prefix_caching=rng.random() < 0.5,
        )
    )
    if sched.block_manager.enable_prefix_caching:
        # Every prompt starts with the same tokens (`_seq`): leave a prefix
        # cached but free, which the requests sharing it claim once.
        _cache_prefix(sched.block_manager, _seq(rng.randint(4, max_prompt)))
    _producer(monkeypatch, sched, rng.random() < 0.5)
    for seed in range(rng.choice([0, 0, 2])):
        _decode(sched, seed + 1)
    short, loading, sharing, unready = set(), set(), set(), set()
    whole, tier = set(), set()
    kinds = rng.choices("bslepuwta", [2, 8, 1, 1, 1, 1, 4, 1, 1], k=rng.randint(1, 20))
    for kind in kinds:
        if kind in "le":
            seq = _seq(8)
            seq.status = SequenceStatus.WAITING_FOR_REMOTE_KVS
            sched.waiting.append(seq)
            if kind == "e":
                sched._early_load.entries[seq.id] = (seq, 0.0)
                loading.add(seq.id)
            continue
        size = rng.randint(1, max_prompt)
        if kind == "w" and rng.random() < 0.5:
            size = min(8192, rng.randint(budget - 4, budget + 4))
        seq = _seq(size)
        sched.add(seq)
        if kind in "ta":
            # It holds blocks: a tier resume owns them, and an aborted
            # request held those it parked with. Only a request admission
            # could schedule holds blocks.
            hit = sched.block_manager.can_allocate(seq)
            if hit < 0 or sched._unschedulable_reason(seq) is not None:
                continue
            assert sched.block_manager.allocate(seq, hit)
            if kind == "t":
                seq.offload_loaded = True
                seq.num_cached_tokens = rng.randrange(0, seq.num_tokens + 1, 4)
                tier.add(seq.id)
            else:
                assert sched.abort_request(seq.id)
            continue
        {"b": short, "p": sharing, "u": unready, "w": whole, "s": set()}[kind].add(
            seq.id
        )
    evaluate = sched.block_manager._evaluate
    monkeypatch.setattr(
        sched.block_manager,
        "_evaluate",
        lambda seq, *args, **kwargs: (
            -1 if seq.id in short else evaluate(seq, *args, **kwargs)
        ),
    )
    monkeypatch.setattr(sched, "_still_loading", lambda seq: seq.id in loading)
    monkeypatch.setattr(
        sched.block_manager, "shared_prefix_pending", lambda seq: seq.id in sharing
    )
    monkeypatch.setattr(sched, "_held_at_admission_gate", lambda seq: seq.id in unready)
    monkeypatch.setattr(sched, "_requires_atomic_prefill", lambda seq: seq.id in whole)
    monkeypatch.setattr(sched, "_is_offload_prefill_resume", lambda seq: seq.id in tier)
    limits = sched._unreserved_prefill_limits  # Phase 2's, with mixed off
    cost = sched._estimate_prefill_chunk_cost(limits)
    prefillable, pending, fresh, _ = sched._probe_local_prefill_work(limits)
    head = sched._can_admit_head_prefill(limits)
    waiting = {seq.id for seq in sched.waiting}
    out = sched.schedule()
    rows = []
    if out is not None:
        batch, seqs = out
        rows = [
            (seqs[req_id].num_cached_tokens, int(n))
            for req_id, n in zip(batch.req_ids, batch.num_scheduled_tokens)
            if req_id in waiting
        ]
    assert cost == pytest.approx(sum(sched._chunk_cost(*row) for row in rows))
    assert (pending, fresh) == (sum(n for _, n in rows), len(rows))
    assert head is prefillable is bool(rows)


@pytest.mark.parametrize("trial", range(200))
@pytest.mark.parametrize("runtime", ["fork", "page"])
def test_the_probes_take_what_phase_2_admits_with_per_request_state(runtime, trial):
    """Generated queues of requests that each take a state slot, under fork or
    PAGE state checkpoints. Half of the trials bind on slots and blocks, with
    nothing cached; the others leave checkpoints along two prompts, which the
    queued requests resume from, in a pool with room for both. (A checkpoint
    that a request ahead pins or evicts in a full pool is not walked.) The local
    probe, the head probe and the DP cost estimate each take exactly what
    Phase 2 then admits."""
    import random

    rng = random.Random(trial)
    cached = rng.random() < 0.5
    sched = Scheduler(
        ckpt_config(
            pool_entries={"state": 32 if cached else rng.choice([1, 2, 3, 5])},
            num_kvcache_blocks=400 if cached else rng.choice([20, 30, 45]),
            max_num_seqs=8,
            max_num_batched_tokens=rng.choice([32, 50, 64, 256]),
            enable_chunked_prefill=rng.random() < 0.7,
        ),
        state_runtime=(
            DEFAULT_STATE_RUNTIME if runtime == "fork" else PAGED_COPY_RUNTIME
        ),
    )
    prompts = [
        [1000 * k + i for i in range(BLOCK * rng.randint(2, 12))] for k in (1, 2)
    ]
    if cached:
        for prompt in prompts:
            _leave_checkpoints(sched.block_manager, prompt)
    for i in range(rng.randint(1, 10)):
        own = [20000 + 100 * i + j for j in range(rng.randint(MIN_FORK, 40))]
        sched.add(
            Sequence(rng.choice([*prompts, []]) + own, BLOCK, has_per_req_cache=True)
        )
    limits = sched._unreserved_prefill_limits
    cost = sched._estimate_prefill_chunk_cost(limits)
    prefillable, pending, fresh, _ = sched._probe_local_prefill_work(limits)
    head = sched._can_admit_head_prefill(limits)
    out = sched.schedule()
    rows = []
    if out is not None:
        batch, seqs = out
        rows = [
            (seqs[req_id].num_cached_tokens, int(n))
            for req_id, n in zip(batch.req_ids, batch.num_scheduled_tokens)
        ]
    assert cost == pytest.approx(sum(sched._chunk_cost(*row) for row in rows))
    assert (pending, fresh) == (sum(n for _, n in rows), len(rows))
    assert head is prefillable is bool(rows)


@pytest.mark.parametrize("on", [False, True])
@pytest.mark.parametrize("chunked", [False, True])
def test_the_cost_estimate_counts_no_part_of_a_whole_prompt_over_the_budget(
    monkeypatch, on, chunked
):
    """A 40-token budget and prompts of 20, 24 and 8 tokens, the 24-token one
    prefilling whole (chunked prefill off, or a prompt that must go whole):
    Phase 2 admits 20 and, walking past the 24 on a P/D prefill server, 8;
    elsewhere it stops on the 24. The estimate counts the same rows, never a
    part of the 24."""
    sched = Scheduler(
        MockConfig(
            num_kvcache_blocks=64,
            max_num_batched_tokens=40,
            enable_chunked_prefill=chunked,
        )
    )
    _producer(monkeypatch, sched, on)
    first, big, small = _seq(20), _seq(24), _seq(8)
    if chunked:
        monkeypatch.setattr(sched, "_requires_atomic_prefill", lambda seq: seq is big)
    for seq in (first, big, small):
        sched.add(seq)
    cost = sched._estimate_prefill_chunk_cost(sched._prefill_limits())
    admitted = _scheduled_ids(sched)
    assert admitted == ({first.id, small.id} if on else {first.id})
    want = sched._chunk_cost(0, 20) + (sched._chunk_cost(0, 8) if on else 0)
    assert cost == pytest.approx(want)


def test_past_a_walk_no_probe_counts_a_request_the_connector_is_not_ready_for(
    monkeypatch,
):
    """Behind an HBM-short head, a 12-token request the KV connector is not
    ready to admit (`admission_ready`, which Phase 2 parks) and a ready
    4-token one: the local probe, the head probe and the DP cost estimate
    count only the ready request."""
    from atom.model_engine.scheduler import PrefillLimits

    monkeypatch.setattr(blocked_head_walk, "WALK_PAST_MAX_S", 10.0)
    sched = Scheduler(MockConfig(num_kvcache_blocks=20, max_num_seqs=64))
    _producer(monkeypatch, sched, True)
    sched.add(_seq(32))  # holds 8 of the 20 blocks
    assert sched.schedule() is not None
    big, unready, ready = _seq(60), _seq(12), _seq(4)
    for seq in (big, unready, ready):
        sched.add(seq)
    sched.kv_connector = _gate_connector(unready)
    prefillable, pending, fresh, _ = sched._probe_local_prefill_work(
        PrefillLimits(sched.max_num_batched_tokens)
    )
    assert (prefillable, pending, fresh) == (True, 4, 1)
    assert sched._can_admit_head_prefill(sched._prefill_limits())
    cost = sched._estimate_prefill_chunk_cost(sched._prefill_limits())
    assert cost == pytest.approx(sched._chunk_cost(0, 4))
    # Phase 2 asks the same gate: it parks the unready one, admits the other.
    admitted = _scheduled_ids(sched)
    assert ready.id in admitted and unready.id not in admitted


def test_the_head_probe_finds_nothing_behind_a_blocked_head_but_an_unready_one(
    monkeypatch,
):
    """Behind an HBM-short head only a request the connector is not ready for:
    Phase 2 admits nothing, and the head probe says so."""
    monkeypatch.setattr(blocked_head_walk, "WALK_PAST_MAX_S", 10.0)
    sched = Scheduler(MockConfig(num_kvcache_blocks=20, max_num_seqs=64))
    _producer(monkeypatch, sched, True)
    sched.add(_seq(32))  # holds 8 of the 20 blocks
    assert sched.schedule() is not None
    big, unready = _seq(60), _seq(12)
    for seq in (big, unready):
        sched.add(seq)
    sched.kv_connector = _gate_connector(unready)
    assert not sched._can_admit_head_prefill(sched._prefill_limits())
    assert _scheduled_ids(sched) == set()


def _gate_connector(unready):
    """A connector with nothing to transfer whose admission gate holds
    `unready` (`admission_ready`)."""
    from test_multi_connector import FakeSchedSub

    connector = FakeSchedSub()
    connector.admission_ready = lambda seq: seq is not unready
    return connector


def test_the_admission_gate_is_the_connectors_answer():
    sched = Scheduler(MockConfig())
    assert not sched._held_at_admission_gate(_seq(4))  # no connector: no gate
    held = _seq(4)
    sched.kv_connector = SimpleNamespace(admission_ready=lambda seq: seq is not held)
    assert sched._held_at_admission_gate(held)
    assert not sched._held_at_admission_gate(_seq(4))


@pytest.mark.parametrize("chunked", [False, True])
def test_the_probes_see_the_blocks_an_aborted_head_frees(chunked):
    """A waiting head aborted in place while it holds blocks is finished at
    the tick's start, so the probes size the 4000-token prompt behind it
    against the freed pool, as Phase 2 admits it."""
    sched = Scheduler(
        MockConfig(
            num_kvcache_blocks=1750,  # 7000 tokens of 4-token blocks
            max_num_batched_tokens=8192,
            max_model_len=8192,
            enable_chunked_prefill=chunked,
        )
    )
    held, prompt = _seq(4000), _seq(4000)
    sched.add(held)
    assert sched.block_manager.allocate(held)
    sched.add(prompt)
    held.status = SequenceStatus.ABORTED
    sched._finish_rejected_waiting_requests()
    limits = sched._unreserved_prefill_limits
    assert sched._can_admit_head_prefill(limits)
    assert sched._probe_local_prefill_work(limits)[:3] == (True, 4000, 1)
    cost = sched._estimate_prefill_chunk_cost(limits)
    assert cost == sched._chunk_cost(0, 4000)
    assert _scheduled_ids(sched) == {prompt.id}


@pytest.mark.parametrize("tier_resume", [False, True])
def test_a_whole_prompt_waits_for_a_step_with_room_for_all_of_it(
    monkeypatch, tier_resume
):
    """With chunked prefill, a prompt that prefills whole behind one admitted
    this step: the budget left (96 of 256) holds an aligned chunk (64) but
    not its 120 rows, so admission and its probes leave it for the next step
    whole, a fresh prompt or one resuming after its tier load alike."""
    sched = Scheduler(
        MockConfig(
            num_kvcache_blocks=400,
            max_num_batched_tokens=256,
            max_model_len=4096,
            enable_chunked_prefill=True,
        )
    )
    first, whole = _seq(160), _seq(120)
    sched.add(first)
    sched.add(whole)
    monkeypatch.setattr(sched, "_requires_atomic_prefill", lambda seq: seq is whole)
    if tier_resume:
        assert sched.block_manager.allocate(whole)
        whole.offload_loaded = True
        monkeypatch.setattr(
            sched, "_is_offload_prefill_resume", lambda seq: seq is whole
        )
    limits = sched._unreserved_prefill_limits
    assert sched._probe_local_prefill_work(limits)[:3] == (True, 160, 1)
    assert sched._estimate_prefill_chunk_cost(limits) == sched._chunk_cost(0, 160)
    assert _scheduled_ids(sched) == {first.id}


def test_the_probes_charge_a_shared_cached_prefix_once():
    """Two 10-block prompts share an 8-block prefix the pool holds cached but
    free, beside 4 more free blocks: the first claims the prefix and takes 2
    new blocks, the second takes 2 more, and Phase 2 admits both. The probes
    charge the shared prefix once, as admission's claims do, and count both."""
    sched = Scheduler(
        MockConfig(
            num_kvcache_blocks=12,
            max_num_batched_tokens=256,
            max_model_len=4096,
            enable_prefix_caching=True,
        )
    )
    seed = _seq(32)
    _cache_prefix(sched.block_manager, seed)
    prefix = list(seed.token_ids)
    a = Sequence(prefix + list(range(1000, 1008)), 4)
    b = Sequence(prefix + list(range(2000, 2008)), 4)
    sched.add(a)
    sched.add(b)
    limits = sched._unreserved_prefill_limits
    assert sched._probe_local_prefill_work(limits)[:3] == (True, 16, 2)
    cost = sched._estimate_prefill_chunk_cost(limits)
    assert cost == 2 * sched._chunk_cost(32, 8)
    assert _scheduled_ids(sched) == {a.id, b.id}


def test_the_tick_start_finishes_requests_aborted_in_place_and_keeps_the_order():
    """Requests the connector aborted in place, interleaved with others: the
    tick's start finishes every one it reports (`take_aborted_waiting`) and
    leaves the rest in arrival order; with none reported it scans nothing."""
    sched = Scheduler(MockConfig(num_kvcache_blocks=400, max_model_len=4096))
    seqs = [_seq(4) for _ in range(9)]
    for seq in seqs:
        sched.add(seq)
    for seq in seqs[1::3]:
        seq.status = SequenceStatus.ABORTED
    reported = []
    sched.kv_connector = SimpleNamespace(take_aborted_waiting=lambda: reported)
    sched._finish_rejected_waiting_requests()
    assert list(sched.waiting) == seqs  # not reported: kept for Phase 2
    reported.extend(seqs[1::3])
    sched._finish_rejected_waiting_requests()
    assert list(sched.waiting) == [s for i, s in enumerate(seqs) if i % 3 != 1]
    assert all(s.status == SequenceStatus.FINISHED for s in seqs[1::3])


def _probes_match_phase_2(sched):
    """Whether the local probe and the head probe take exactly the prefill
    rows and requests Phase 2 then admits from `waiting`."""
    sched.block_manager.complete_previous_state_batch()
    limits = sched._unreserved_prefill_limits
    probed = sched._probe_local_prefill_work(limits)
    head = sched._can_admit_head_prefill(limits)
    waiting = {seq.id for seq in sched.waiting}
    out = sched.schedule()
    rows = []
    if out is not None and out[0].total_seqs_num_prefill:
        batch = out[0]
        rows = [
            int(n)
            for req_id, n in zip(batch.req_ids, batch.num_scheduled_tokens)
            if req_id in waiting
        ]
    return (probed[1], probed[2]) == (sum(rows), len(rows)) and head is bool(rows)


def _prefix_scheduler(num_kvcache_blocks):
    return Scheduler(
        MockConfig(
            enable_prefix_caching=True,
            kv_cache_block_size=4,
            max_num_seqs=16,
            max_num_batched_tokens=512,
            max_model_len=512,
            num_kvcache_blocks=num_kvcache_blocks,
        )
    )


def test_the_probes_count_a_prefix_partly_held_and_partly_cached_free():
    """A 32-token prefix whose first 20 tokens a running request holds and
    whose rest the pool holds cached but free, shared by three prompts: the
    first admission claims the free part, the others take it again for
    nothing, so all three fit, as Phase 2 admits them."""
    sched = _prefix_scheduler(18)
    prefix = list(range(3, 35))
    _cache_prefix(sched.block_manager, Sequence(prefix, 4))
    bm = sched.block_manager
    holder = Sequence(prefix[:20], 4)
    assert bm.allocate(holder, bm.can_allocate(holder))
    for i in (1, 2, 3):
        sched.waiting.append(Sequence([*prefix, *range(1000 * i, 1000 * i + 8)], 4))
    assert _probes_match_phase_2(sched)


def test_the_probes_count_the_state_slots_of_earlier_admissions():
    """Four stateful prompts and two state slots: the probes count the two
    Phase 2 admits, not four."""
    from test_state_checkpoint import BLOCK, ckpt_config

    sched = Scheduler(
        ckpt_config(
            pool_entries={"state": 2},
            max_num_seqs=8,
            num_kvcache_blocks=400,
            enable_chunked_prefill=True,
        )
    )
    for i in range(4):
        sched.waiting.append(
            Sequence(range(1000 * i + 3, 1000 * i + 11), BLOCK, has_per_req_cache=True)
        )
    assert _probes_match_phase_2(sched)


def test_the_probes_park_behind_a_prefix_admitted_ahead_in_the_same_tick():
    """Under the local coalescer, a prompt extending one admitted ahead of it
    in the same tick waits for that one's prompt-end checkpoint, as Phase 2
    parks it behind the request it has just put in `running`."""
    from test_scheduler import _LocalDelayer
    from test_state_checkpoint import BLOCK, ckpt_config, make_scheduler

    sched = make_scheduler(
        ckpt_config(
            state_checkpoint_interval_tokens=-1,
            enable_chunked_prefill=True,
            max_num_batched_tokens=64,
            max_num_seqs=8,
            pool_entries={"state": 8},
            long_prefill_token_threshold=16,
        )
    )
    sched.set_prefill_delayer(_LocalDelayer())
    for tokens in (
        range(3, 203),
        [*range(3, 203), *range(900, 908)],
        range(5000, 5020),
    ):
        sched.waiting.append(Sequence(tokens, BLOCK, has_per_req_cache=True))
    assert _probes_match_phase_2(sched)


def test_a_request_held_for_its_image_verdict_charges_the_heads_behind_it(
    monkeypatch,
):
    """A request held a pass for the state offload's verdict on its image
    keeps its place, and every head behind it spends the bypass bound, so
    Phase 2 admits at most `_prefix_bypass_limit` of them this pass."""
    sched = Scheduler(
        MockConfig(
            num_kvcache_blocks=400,
            max_num_seqs=64,
            max_num_batched_tokens=4096,
            max_model_len=4096,
        )
    )
    held, ready = _seq(4), [_seq(4) for _ in range(20)]
    for seq in (held, *ready):
        sched.add(seq)
    allocate = sched._allocate_admitted_prefill
    monkeypatch.setattr(
        sched,
        "_allocate_admitted_prefill",
        lambda seq, *args: None if seq is held else allocate(seq, *args),
    )
    assert _scheduled_ids(sched) == {seq.id for seq in ready[:16]}
    assert sched._prefix_bypass_limit() == 16


def test_the_estimate_goes_on_past_a_request_only_the_tier_can_tell():
    """With every remote-load seat taken, a request an offload tier may load
    is uncertain: the head probe stops there, the DP cost estimate counts it
    as a local prefill and goes on."""
    from test_state_checkpoint import _OffloadConnector

    sched = Scheduler(
        MockConfig(num_kvcache_blocks=400, max_num_seqs=4, max_model_len=4096)
    )
    sched.kv_connector = _OffloadConnector()
    sched.kv_connector.runs_no_prefill = None
    sched._num_parked_remote_kv = 4
    first, second = _seq(8), _seq(12)
    sched.add(first)
    sched.add(second)
    limits = sched._unreserved_prefill_limits
    walk = sched._admission_walk(limits.tokens, 0, first_only=True)
    assert walk.is_uncertain and not walk.admitted
    assert sched._estimate_prefill_chunk_cost(limits) == sched._chunk_cost(
        0, 8
    ) + sched._chunk_cost(0, 12)


@pytest.mark.parametrize("num_kvcache_blocks", [18, 19, 20])
def test_the_probes_ask_checkpoint_room_after_the_admissions_ahead(
    num_kvcache_blocks,
):
    """With PAGE checkpoints and checkpoint demand on, whether a request has
    room for a checkpoint image at its demand position depends on the blocks
    the requests ahead take. A running request holds a prefix with no
    checkpoint; the prompt behind a 28-token request extends it. The probes
    ask that room after the admission ahead, as Phase 2 does, and do not cut
    the prompt at a demand position Phase 2 has no room for."""
    from test_state_checkpoint import BLOCK, PAGED_COPY_RUNTIME, ckpt_config

    sched = Scheduler(
        ckpt_config(
            pool_entries={"state": 4},
            max_num_seqs=8,
            num_kvcache_blocks=num_kvcache_blocks,
            enable_chunked_prefill=True,
            max_num_batched_tokens=256,
            state_checkpoint_demand=True,
            state_checkpoint_interval_tokens=-1,
        ),
        state_runtime=PAGED_COPY_RUNTIME,
    )
    bm = sched.block_manager
    prefix = list(range(3, 3 + 4 * BLOCK))
    holder = Sequence(prefix, BLOCK)
    assert bm.allocate(holder, bm.can_allocate(holder))
    bm.hash_blocks(holder, holder.num_tokens)
    holder.num_cached_tokens = holder.num_tokens  # held, with no checkpoint
    sched.waiting.append(
        Sequence(range(5000, 5000 + 7 * BLOCK), BLOCK, has_per_req_cache=True)
    )
    sched.waiting.append(
        Sequence([*prefix, *range(900, 900 + 2 * BLOCK)], BLOCK, has_per_req_cache=True)
    )
    assert _probes_match_phase_2(sched)


def test_past_its_window_the_probe_stops_at_the_short_request(monkeypatch):
    sched, big, _small = _setup(monkeypatch, on=True, max_s=5.0)
    limits = sched._prefill_limits()
    assert sched._can_admit_head_prefill(limits)
    assert sched.blocked_head_walk.walk_past(big.id, 100.0)
    monkeypatch.setattr(scheduler_mod.time, "monotonic", lambda: 200.0)
    assert not sched._can_admit_head_prefill(limits)
    assert _scheduled_ids(sched) == set()
