# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2025, Advanced Micro Devices, Inc. All rights reserved.

"""Unit tests for the rapidserve prefill-straggler decode throttle.

Under the paired topology both halves run in lockstep, so a rank holding a much
costlier prefill than its peers sets the pace for the whole group. The throttle
caps that rank's decode batch so its decode stops competing with the prefill it
shares a GPU with.

What matters, and what these pin:

- the policy only fires against a GROUP -- one prefilling rank is not a
  straggler relative to anything;
- an applied cap is never 0, because every decode rank owes the group one
  forward per step and a rank that schedules nothing would wedge the MoE
  collective its peers entered;
- the per-rank costs reach every rank through the ONE all_reduce that was
  already there, with each rank's value landing in its own slot;
- a capped `_schedule` ROTATES. This is the one that would bite in production:
  `_schedule` used to requeue scheduled sequences at the head, so a cap would
  re-serve the same sequence forever and starve everything behind it.
"""

from __future__ import annotations

from collections import deque
from types import MethodType, SimpleNamespace

import numpy as np
import pytest

from atom.model_engine.scheduler import _straggler_decode_cap


# ── the policy function ──────────────────────────────────────────────────


@pytest.fixture
def armed(monkeypatch):
    """Throttle on, cap 1, no absolute floor in the way."""
    monkeypatch.setenv("ATOM_RS_STRAGGLER_DECODE_CAP", "1")
    monkeypatch.setenv("ATOM_RS_STRAGGLER_SLACK", "0.1")
    monkeypatch.setenv("ATOM_RS_STRAGGLER_MIN_COST", "0")


class TestDisabled:
    def test_default_off_never_caps(self):
        # No env set: the policy is inert however lopsided the group is.
        assert _straggler_decode_cap(1e12, [1.0, 1.0, 1e12], 128) == 128

    def test_explicit_zero_means_do_not_throttle(self, monkeypatch):
        monkeypatch.setenv("ATOM_RS_STRAGGLER_DECODE_CAP", "0")
        assert _straggler_decode_cap(1e12, [1.0, 1.0, 1e12], 128) == 128


class TestNoGroupToCompareAgainst:
    def test_single_rank_vector_never_fires(self, armed):
        """The symmetric topology: `rank_costs` is this rank's own value, and a
        rank cannot be a straggler relative to itself."""
        assert _straggler_decode_cap(5e9, [5e9], 128) == 128

    def test_one_prefilling_rank_among_idle_peers_never_fires(self, armed):
        """Zeros are excluded from the comparison. Counted, they would drag the
        mean down and make the only working rank a straggler -- which would
        throttle decode on the one rank with prefill to overlap."""
        assert _straggler_decode_cap(5e9, [5e9, 0.0, 0.0, 0.0], 128) == 128

    def test_empty_vector_never_fires(self, armed):
        """`_sync_decode_group_state` fails open to an empty tuple."""
        assert _straggler_decode_cap(5e9, (), 128) == 128

    def test_rank_with_no_prefill_of_its_own_never_fires(self, armed):
        assert _straggler_decode_cap(0.0, [5e9, 1e9], 128) == 128


class TestFiring:
    def test_balanced_group_is_not_throttled(self, armed):
        costs = [1e9, 1e9, 1e9, 1e9]
        assert _straggler_decode_cap(1e9, costs, 128) == 128

    def test_within_slack_is_not_throttled(self, armed):
        # mean 1.0e9, target 1.1e9; 1.05e9 is above the mean but inside slack.
        costs = [1e9, 1e9, 1e9, 1.05e9]
        assert _straggler_decode_cap(1.05e9, costs, 128) == 128

    def test_clear_straggler_is_throttled(self, armed):
        costs = [1e9, 1e9, 1e9, 8e9]
        assert _straggler_decode_cap(8e9, costs, 128) == 1

    def test_only_the_straggler_is_throttled(self, armed):
        """Every rank evaluates the same vector; they differ by `own_cost`. A
        peer must not throttle itself on the straggler's number."""
        costs = [1e9, 1e9, 1e9, 8e9]
        assert _straggler_decode_cap(1e9, costs, 128) == 128

    def test_min_cost_floor_suppresses_noise(self, monkeypatch):
        monkeypatch.setenv("ATOM_RS_STRAGGLER_DECODE_CAP", "1")
        monkeypatch.setenv("ATOM_RS_STRAGGLER_SLACK", "0.1")
        monkeypatch.setenv("ATOM_RS_STRAGGLER_MIN_COST", str(10**9))
        # Over target by 4e8 -- real, but under the floor.
        costs = [1e9, 1e9, 1e9, 1.5e9]
        assert _straggler_decode_cap(1.5e9, costs, 128) == 128
        # Same shape, scaled past the floor.
        costs = [1e9, 1e9, 1e9, 8e9]
        assert _straggler_decode_cap(8e9, costs, 128) == 1


class TestCapIsNeverZero:
    """A rank that schedules nothing returns None from `_schedule` and runs a
    dummy, which is fine. A rank with work and a cap of 0 would schedule
    nothing forever. Either way 0 must never reach the loop bound."""

    @pytest.mark.parametrize("raw", ["0", "1", "4"])
    def test_applied_cap_is_at_least_one(self, monkeypatch, raw):
        monkeypatch.setenv("ATOM_RS_STRAGGLER_DECODE_CAP", raw)
        monkeypatch.setenv("ATOM_RS_STRAGGLER_MIN_COST", "0")
        cap = _straggler_decode_cap(8e9, [1e9, 1e9, 8e9], 128)
        assert cap >= 1

    def test_cap_never_exceeds_max_num_seqs(self, monkeypatch):
        monkeypatch.setenv("ATOM_RS_STRAGGLER_DECODE_CAP", "64")
        monkeypatch.setenv("ATOM_RS_STRAGGLER_MIN_COST", "0")
        assert _straggler_decode_cap(8e9, [1e9, 1e9, 8e9], 8) == 8


# ── the per-rank exchange ────────────────────────────────────────────────


def _engine(rank, world, *, inflight_cost, busy=True, work=True):
    """A stub `self` carrying only what `_sync_decode_group_state` touches."""
    return SimpleNamespace(
        label=f"decode{rank}",
        dp_rank=rank,
        dp_group=f"group-of-{world}",
        _dp_lockstep=True,
        scheduler=SimpleNamespace(
            prefill_batch_inflight=busy,
            has_decode_work=lambda: work,
            decode_tokens_estimate=lambda: 7,
            prefill_pending_estimate=lambda: 11,
            inflight_prefill_cost=lambda: inflight_cost,
        ),
    )


class _FakeDist:
    """Stands in for the decode group's gloo all_reduce(MAX).

    `peer_costs` is what every rank would have contributed, so the reduction
    can be applied in place on the one call the test makes -- which is what the
    caller sees in production, where the other ranks are real.
    """

    def __init__(self, world, peer_costs=None):
        import torch

        self.world = world
        self.peer_costs = peer_costs or [0.0] * world
        self.calls = 0
        # The op enum is read off the module under test; only the collective
        # itself is faked.
        self.ReduceOp = torch.distributed.ReduceOp

    def get_world_size(self, group=None):
        return self.world

    def all_reduce(self, buf, op=None, group=None):
        self.calls += 1
        assert op is self.ReduceOp.MAX, "the one-hot trick only works under MAX"
        for r, cost in enumerate(self.peer_costs):
            buf[4 + r] = max(int(buf[4 + r]), int(cost))


def _sync(engine, fake):
    import torch

    from atom.model_engine.engine_core import DecodeEngineCore

    real = torch.distributed
    torch.distributed = fake  # type: ignore[assignment]
    try:
        return DecodeEngineCore._sync_decode_group_state(engine)
    finally:
        torch.distributed = real  # type: ignore[assignment]


class TestPerRankExchange:
    def test_each_rank_reads_back_the_whole_vector(self):
        """One-hot slots under a MAX reduce reconstruct the per-rank costs, so
        the throttle needs no collective of its own."""
        world = 4
        costs = [1e9, 2e9, 3e9, 8e9]
        for rank in range(world):
            fake = _FakeDist(world, peer_costs=costs)
            state = _sync(_engine(rank, world, inflight_cost=costs[rank]), fake)
            assert fake.calls == 1, "the throttle must not add a collective"
            assert list(state.rank_prefill_costs) == costs, (
                f"rank {rank} must see every rank's cost"
            )

    def test_each_rank_writes_only_its_own_slot(self):
        """If a rank wrote into a peer's slot the MAX would silently keep the
        larger of the two and the vector would be wrong in a way that still
        looks well-formed."""
        world = 4
        fake = _FakeDist(world)  # peers contribute nothing
        state = _sync(_engine(2, world, inflight_cost=7e9), fake)
        assert list(state.rank_prefill_costs) == [0.0, 0.0, 7e9, 0.0]

    def test_scalar_fields_survive_the_extension(self):
        world = 2
        fake = _FakeDist(world)
        state = _sync(_engine(0, world, inflight_cost=5e9), fake)
        assert state.busy is True
        assert state.will_forward is True
        assert state.max_decode_tokens == 7
        assert state.max_prefill_pending == 11

    def test_single_rank_skips_the_collective_and_reports_itself(self):
        engine = _engine(0, 1, inflight_cost=5e9)
        engine._dp_lockstep = False
        fake = _FakeDist(1)
        state = _sync(engine, fake)
        assert fake.calls == 0, "no group, no collective"
        assert state.rank_prefill_costs == (5e9,)

    def test_fail_open_reports_no_costs(self):
        class _Boom(_FakeDist):
            def all_reduce(self, buf, op=None, group=None):
                raise RuntimeError("peer down")

        state = _sync(_engine(0, 4, inflight_cost=5e9), _Boom(4))
        assert state.rank_prefill_costs == ()
        # And the pre-existing fail-open contract is unchanged.
        assert state.busy is False
        assert state.will_forward is True
        # An empty vector must not throttle.
        assert _straggler_decode_cap(5e9, state.rank_prefill_costs, 128) == 128


# ── the cap, applied ─────────────────────────────────────────────────────


class _Seq:
    def __init__(self, sid):
        self.id = sid
        self.status = None
        self.type = None
        self.spec_token_ids = np.empty(0, dtype=np.int32)


class _FakeBlockManager:
    def complete_previous_state_batch(self):
        pass

    def can_append(self, seq, n):
        return True

    def may_append(self, seq, n):
        pass

    def take_state_maintenance_ops(self):
        return None


def _scheduler(running, cap, max_num_seqs=128):
    import threading

    from atom.model_engine.scheduler import DecodeScheduler

    sched = SimpleNamespace(
        block_manager=_FakeBlockManager(),
        prefill_done=deque(),
        running=deque(running),
        _prefill_lock=threading.Lock(),
        max_num_seqs=max_num_seqs,
        _decode_cap=cap,
        mtp_k=0,
        spec_decode_local=False,
        cu_fraction=None,
        config=SimpleNamespace(),
        _throttle_stats=[0, 0],
        _consume_state_forks=lambda seqs: None,
        _consume_first_decode=lambda seqs: None,
        preempt=lambda seq: True,
    )
    sched._schedule = MethodType(DecodeScheduler._schedule, sched)
    return sched


@pytest.fixture
def light_batch(monkeypatch):
    """`ScheduledBatch` wants real Sequences; the loop under test does not."""
    import atom.model_engine.scheduler as mod

    class _Batch:
        def __init__(self, **kw):
            self.__dict__.update(kw)
            self.decode_throttled = False

    monkeypatch.setattr(mod, "ScheduledBatch", _Batch)
    monkeypatch.setattr(mod, "_log_sched_batch", lambda *a, **k: None)


class TestCapApplied:
    def test_uncapped_schedules_everything(self, light_batch):
        seqs = [_Seq(i) for i in range(5)]
        sched = _scheduler(seqs, cap=128)
        batch, scheduled = sched._schedule()
        assert list(scheduled) == [0, 1, 2, 3, 4]
        assert batch.decode_throttled is False

    def test_uncapped_order_is_preserved(self, light_batch):
        """The requeue changed from `extendleft(reversed(...))` to `extend(...)`.
        With no cap the loop drains `running`, so both restore the original
        order on an empty deque -- pin that, since every non-throttled step in
        production takes this path."""
        seqs = [_Seq(i) for i in range(5)]
        sched = _scheduler(seqs, cap=128)
        sched._schedule()
        assert [s.id for s in sched.running] == [0, 1, 2, 3, 4]

    def test_cap_limits_the_batch(self, light_batch):
        seqs = [_Seq(i) for i in range(5)]
        sched = _scheduler(seqs, cap=1)
        batch, scheduled = sched._schedule()
        assert list(scheduled) == [0]
        assert batch.decode_throttled is True

    def test_cap_rotates_so_nothing_starves(self, light_batch):
        """The bug this exists for: with a head-of-queue requeue, `cap=1` runs
        sequence 0 on every step forever and the other four never decode."""
        seqs = [_Seq(i) for i in range(5)]
        sched = _scheduler(seqs, cap=1)
        served = []
        for _ in range(5):
            _, scheduled = sched._schedule()
            served.extend(scheduled)
        assert served == [0, 1, 2, 3, 4], "every sequence gets a turn"

    def test_rotation_at_cap_above_one(self, light_batch):
        seqs = [_Seq(i) for i in range(6)]
        sched = _scheduler(seqs, cap=2)
        served = []
        for _ in range(3):
            _, scheduled = sched._schedule()
            served.extend(scheduled)
        assert sorted(served) == [0, 1, 2, 3, 4, 5]

    def test_not_marked_throttled_when_the_cap_does_not_bind(self, light_batch):
        """Fewer running sequences than the cap: the batch is small because
        that is all there is, not because of policy. The trace label must not
        claim otherwise -- it is read by grouping on batch size."""
        seqs = [_Seq(i) for i in range(2)]
        sched = _scheduler(seqs, cap=4)
        batch, scheduled = sched._schedule()
        assert len(scheduled) == 2
        assert batch.decode_throttled is False

    def test_throttle_stats_count_deferred_work(self, light_batch):
        seqs = [_Seq(i) for i in range(5)]
        sched = _scheduler(seqs, cap=1)
        sched._schedule()
        steps, deferred = sched._throttle_stats
        assert steps == 1
        assert deferred == 4


class TestSetDecodeCap:
    """`set_decode_cap` is the clamp the loop bound trusts."""

    def _sched(self, max_num_seqs=128):
        from atom.model_engine.scheduler import DecodeScheduler

        s = SimpleNamespace(max_num_seqs=max_num_seqs, _decode_cap=max_num_seqs)
        s.set_decode_cap = MethodType(DecodeScheduler.set_decode_cap, s)
        return s

    @pytest.mark.parametrize("raw", [-5, 0, 1])
    def test_floor_is_one(self, raw):
        s = self._sched()
        s.set_decode_cap(raw)
        assert s._decode_cap == 1

    def test_ceiling_is_max_num_seqs(self):
        s = self._sched(max_num_seqs=8)
        s.set_decode_cap(999)
        assert s._decode_cap == 8
