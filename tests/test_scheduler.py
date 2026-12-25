# SPDX-License-Identifier: MIT
# Tests for atom/model_engine/scheduler.py — public API only


import itertools
import logging
import time
from collections import deque
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest
from conftest import MockConfig
from test_state_checkpoint import ckpt_config, make_scheduler, stateful_seq

from atom.kv_transfer.disaggregation.base import KVConnectorSchedulerBase
from atom.kv_transfer.disaggregation.types import (
    KVConnectorOutput,
    SaveOperationId,
)
from atom.kv_transfer.offload._offload_common import OffloadSchedulerMixin
from atom.model_engine.early_load import EarlyLoadState
from atom.model_engine.engine_stats import EngineStats
from atom.model_engine.prefill_delayer import (
    PrefillDecision,
    PrefillDelayer,
    PrefillProbe,
)
from atom.model_engine.scheduler import (
    ScheduledBatch,
    ScheduledBatchOutput,
    Scheduler,
)
from atom.model_engine.sequence import Sequence, SequenceStatus, SequenceType
from atom.sampling_params import SamplingParams


class _ConnectorStub(KVConnectorSchedulerBase):
    """Concrete shared interface with no retained resources."""

    def get_num_new_matched_tokens(self, seq):
        return 0, False

    def update_state_after_alloc(self, seq): ...
    def build_connector_meta(self):
        return None

    def request_finished(self, seq): ...
    def send_finished(self, req_id): ...
    def source_blocks_released(self, seq): ...
    def should_defer_free(self, seq):
        return False


class _ConnectorNamespace(SimpleNamespace, _ConnectorStub):
    """A partial test double with the shared scheduler capability defaults."""


class _OffloadMixinStub(OffloadSchedulerMixin, _ConnectorStub):
    """Concrete `OffloadSchedulerMixin` for scheduler tests.

    `OffloadSchedulerMixin` declares the seven save/load lifecycle methods
    abstract so a missing forwarder is a construction-time TypeError. These test doubles
    exercise only the scheduler's deferred-free / preemption paths, so this base
    fills the contract with harmless defaults and each local `_Connector`
    overrides the methods it drives.
    """

    is_producer = False
    is_offload = True

    def save_finished(self, req_id) -> None: ...
    def abandon_save(self, req_id) -> None: ...
    def release_stalled_save(self, seq) -> None: ...
    def source_blocks_released(self, seq) -> None: ...
    def load_failed(self, req_id) -> bool:
        return False

    def load_finished(self, req_id) -> bool:
        return True

    def cancel_pending_load(self, seq) -> None: ...


# ── EngineStats: spec section ────────────────────────────────────────────────


class TestSpecSection:
    def test_no_division_by_zero_with_valid_mtp_k(self):
        """EngineStats spec section with mtp_k >= 1 must not raise on update."""
        stats = EngineStats(use_spec=True, mtp_k=1)
        # Should not raise ZeroDivisionError
        stats.update_spec(num_accepted_tokens=1)
        stats.update_spec(num_accepted_tokens=2)

    def test_update_accumulates_draft_tokens(self):
        stats = EngineStats(use_spec=True, mtp_k=2)
        stats.update_spec(num_accepted_tokens=1)
        assert stats.total_draft_tokens == 2

    def test_acceptance_rate_zero_when_no_updates(self):
        stats = EngineStats(use_spec=True, mtp_k=3)
        assert stats.acceptance_rate == 0.0


# ── EngineStats: cache section ───────────────────────────────────────────────


class TestCacheSection:
    def test_update_accumulates_tokens(self):
        stats = EngineStats(enable_prefix_caching=True)
        # update_cache(cached, full, compressed, wanted, reusable)
        stats.update_cache(4, 10, 8, 6, 9)
        assert stats.total_requests == 1
        assert stats.total_cached_tokens == 4
        assert stats.total_full_tokens == 10
        assert stats.total_compressed_tokens == 8
        assert stats.total_wanted_tokens == 6
        assert stats.total_reusable_tokens == 9

    def test_hit_rate_zero_when_no_updates(self):
        stats = EngineStats(enable_prefix_caching=True)
        assert stats.cache_hit_rate == 0.0

    def test_hit_rate_is_over_reusable_not_full(self):
        """`full` includes the trailing block no cache may serve, so the rate is
        denominated in `reusable` — 4/8, not 4/10."""
        stats = EngineStats(enable_prefix_caching=True)
        stats.update_cache(4, 10, 8, 6, 8)
        assert stats.cache_hit_rate == 0.5

    def test_recent_hit_rate_tracks_the_window_not_all_history(self):
        """The reviewer's scenario: a long run whose early traffic reused a lot
        and whose later traffic reuses nothing. The lifetime figure stays high
        and barely moves; the windowed one follows the current workload."""
        stats = EngineStats(enable_prefix_caching=True, cache_hit_rate_window=100)
        for _ in range(100):  # early: 80% reuse
            stats.update_cache(80, 100, 80, 80, 100)
        assert stats.recent_cache_hit_rate == pytest.approx(0.8)

        for _ in range(100):  # later: none at all, filling the window
            stats.update_cache(0, 100, 0, 0, 100)
        assert stats.recent_cache_hit_rate == pytest.approx(0.0)
        # Lifetime still reports the average of both halves, as it should.
        assert stats.cache_hit_rate == pytest.approx(0.4)

    def test_recent_hit_rate_is_none_before_any_observation(self):
        stats = EngineStats(enable_prefix_caching=True)
        assert stats.recent_cache_hit_rate is None

    def test_window_is_bounded(self):
        """The deque must not grow with the run — it is a fixed-size window."""
        stats = EngineStats(enable_prefix_caching=True, cache_hit_rate_window=10)
        for _ in range(500):
            stats.update_cache(1, 10, 1, 1, 10)
        assert len(stats._recent_hits) == 10
        assert stats._recent_reusable_tokens == 100  # 10 requests x 10 tokens
        assert stats.total_requests == 500, "lifetime counters keep counting"

    def test_update_is_noop_when_cache_disabled(self):
        """The cache section gates internally, so a disabled EngineStats
        ignores update_cache rather than the caller having to guard it."""
        stats = EngineStats(enable_prefix_caching=False)
        stats.update_cache(4, 10, 8, 6, 9)
        assert stats.total_requests == 0
        assert stats.total_cached_tokens == 0


# ── EngineStats: throughput section ──────────────────────────────────────────


class TestThroughputSection:
    def test_update_accumulates_tokens(self):
        stats = EngineStats(enable_log_stats=True)
        stats.update_throughput(num_prompt_tokens=10, num_generation_tokens=5)
        assert stats.num_prompt_tokens == 10
        assert stats.num_generation_tokens == 5

    def test_maybe_log_below_interval_keeps_counters(self):
        """Time-based pace: below the wall-clock interval nothing is logged or
        reset, so the accumulated counts survive to the next tick."""
        stats = EngineStats(enable_log_stats=True, throughput_log_interval_s=1e6)
        stats.update_throughput(num_prompt_tokens=10, num_generation_tokens=5)
        stats.maybe_log_throughput(num_running_reqs=1, num_waiting_reqs=0, kv_usage=0.0)
        assert stats.num_prompt_tokens == 10
        assert stats.num_generation_tokens == 5

    def test_update_is_noop_when_log_stats_disabled(self):
        stats = EngineStats(enable_log_stats=False)
        stats.update_throughput(num_prompt_tokens=10, num_generation_tokens=5)
        assert stats.num_prompt_tokens == 0
        assert stats.num_generation_tokens == 0

    def test_an_all_quiet_window_closes_without_logging(self, caplog):
        """A quiet engine must not fill the log with 0.0 lines — but the
        window still has to close, because a stale start is what made the
        first line after a lull divide its tokens by the whole lull."""
        stats = EngineStats(enable_log_stats=True)
        stats._throughput_last_log_time -= 43.0
        with caplog.at_level(logging.INFO, logger="atom"):
            stats.maybe_log_throughput(
                num_running_reqs=0, num_waiting_reqs=0, kv_usage=0.0
            )
        assert "Engine" not in caplog.text, "all-quiet window must stay silent"
        # Closed anyway: the start is fresh, so the next window measures its
        # own interval rather than the 43s that preceded it.
        assert time.monotonic() - stats._throughput_last_log_time < 1.0

    def test_a_burst_then_idle_is_still_reported(self, caplog):
        """Silence is gated on zero tokens *as well as* an empty engine, so a
        window still holding a finished burst's tokens prints even though
        nothing is running by the time it closes."""
        stats = EngineStats(enable_log_stats=True)
        stats.update_throughput(num_prompt_tokens=30000)
        stats._throughput_last_log_time -= 43.0
        with caplog.at_level(logging.INFO, logger="atom"):
            stats.maybe_log_throughput(
                num_running_reqs=0, num_waiting_reqs=0, kv_usage=0.0
            )
        assert "Engine 000" in caplog.text, "a burst must not be swallowed"
        assert stats.num_prompt_tokens == 0, "reported tokens must be cleared"

    def test_running_requests_keep_the_zero_line(self, caplog):
        """Zero tokens with requests in flight means the engine is stuck —
        exactly when the 0.0 line is worth printing. Only a window with
        nothing running *and* nothing queued is suppressed."""
        stats = EngineStats(enable_log_stats=True)
        stats._throughput_last_log_time -= 43.0
        with caplog.at_level(logging.INFO, logger="atom"):
            stats.maybe_log_throughput(
                num_running_reqs=8, num_waiting_reqs=0, kv_usage=0.5
            )
        assert "Avg prompt throughput: 0.0 tokens/s" in caplog.text
        assert "Running: 8 reqs" in caplog.text

    def test_idle_does_not_leave_the_window_start_stale(self, caplog):
        """The regression this fixes: after a lull, the next active window
        must measure its own interval, not lull-plus-interval.

        Both stretches are moved on the clock rather than slept through. A
        `sleep` here would put the assertion on a wall-time budget that a GC
        pause or a contended runner can blow, turning an unrelated hiccup into
        a red build pointing at a regression that never happened.
        """
        interval = 10.0
        stats = EngineStats(enable_log_stats=True, throughput_log_interval_s=interval)
        # 43s of idleness, closed silently by the heartbeat — that close is
        # what keeps the window start fresh.
        stats._throughput_last_log_time -= 43.0
        stats.maybe_log_throughput(num_running_reqs=0, num_waiting_reqs=0, kv_usage=0.0)
        # Work arrives, then exactly one interval goes by.
        stats.update_throughput(num_prompt_tokens=7700)
        stats._throughput_last_log_time -= interval
        caplog.clear()  # only the line under test, so the parse below is exact
        with caplog.at_level(logging.INFO, logger="atom"):
            stats.maybe_log_throughput(
                num_running_reqs=1, num_waiting_reqs=0, kv_usage=0.1
            )
        assert caplog.text.count("Avg prompt throughput: ") == 1
        rate = float(caplog.text.split("Avg prompt throughput: ")[1].split(" ")[0])
        # 7700 over the 10s window it belongs to (770/s). Without the silent
        # close the window would still span the lull as well — 53s, ~145/s.
        assert 700 < rate < 800, f"window does not match its own interval: {rate}"

    def test_non_positive_interval_is_refused(self):
        """A `ValueError`, not an `assert`: `python -O` strips asserts, and
        this check is all that stands between the interval and a
        ZeroDivisionError raised inside the scheduler loop."""
        for bad in (0, -1, -0.5):
            with pytest.raises(ValueError, match="throughput_log_interval_s"):
                EngineStats(enable_log_stats=True, throughput_log_interval_s=bad)

    def test_zero_elapsed_cannot_divide(self):
        """The division is guarded at its own site too, so reaching it with a
        window that has not advanced returns instead of raising."""
        stats = EngineStats(enable_log_stats=True, throughput_log_interval_s=10.0)
        stats.update_throughput(num_prompt_tokens=100)
        # Interval tampered with after construction, window not advanced.
        stats.throughput_log_interval_s = 0.0
        stats._throughput_last_log_time = time.monotonic() + 5.0
        stats.maybe_log_throughput(num_running_reqs=1, num_waiting_reqs=0, kv_usage=0.0)
        assert stats.num_prompt_tokens == 100, "nothing should have been reported"

    def test_interval_comes_from_config(self):
        """`--throughput-log-interval` has to reach EngineStats, not just sit
        on Config — the cadence was a hard-coded keyword default before."""
        sched = Scheduler(
            MockConfig(enable_log_stats=True, throughput_log_interval=2.5)
        )
        assert sched.engine_stats.throughput_log_interval_s == 2.5

    def test_hit_rate_window_comes_from_config(self):
        """Same wiring as the interval above: `--cache-hit-rate-window` has to
        reach EngineStats rather than stop at Config."""
        sched = Scheduler(MockConfig(cache_hit_rate_window=250))
        assert sched.engine_stats._recent_window == 250

    def test_non_positive_hit_rate_window_is_rejected(self):
        """0 would evict each request as it arrives and read `n/a` forever;
        a negative window never evicts, turning the "recent" rate into a
        lifetime one. Neither should fail silently — and a bare assert would,
        under `python -O`."""
        with pytest.raises(ValueError, match="cache_hit_rate_window"):
            EngineStats(enable_prefix_caching=True, cache_hit_rate_window=0)

    def test_window_expired_gates_the_heartbeat(self):
        stats = EngineStats(enable_log_stats=True, throughput_log_interval_s=10.0)
        assert stats.window_expired(time.monotonic()) is False
        assert stats.window_expired(time.monotonic() + 11.0) is True

    def test_window_expired_is_false_when_log_stats_disabled(self):
        stats = EngineStats(enable_log_stats=False)
        assert stats.window_expired(time.monotonic() + 1e6) is False

    def test_hit_rate_is_na_until_something_is_measured(self, caplog):
        """Prefix caching enabled but nothing observed yet — "0.0%" would be a
        claim about reuse made without ever having looked. This is the shape
        a scheduler is in before its first local prefill or completed remote
        prefill admission."""
        stats = EngineStats(
            enable_log_stats=True,
            enable_prefix_caching=True,
            throughput_log_interval_s=1e-6,
        )
        with caplog.at_level(logging.INFO, logger="atom"):
            stats.update_throughput(num_generation_tokens=100)
            stats.maybe_log_throughput(
                num_running_reqs=8, num_waiting_reqs=0, kv_usage=0.5
            )
        assert "Prefix cache hit rate: n/a" in caplog.text

    def test_hit_rate_appears_once_measured(self, caplog):
        stats = EngineStats(
            enable_log_stats=True,
            enable_prefix_caching=True,
            throughput_log_interval_s=1e-6,
        )
        stats.update_cache(4, 10, 8, 6, 8)  # cached=4 of reusable=8
        with caplog.at_level(logging.INFO, logger="atom"):
            stats.update_throughput(num_prompt_tokens=10)
            stats.maybe_log_throughput(
                num_running_reqs=1, num_waiting_reqs=0, kv_usage=0.1
            )
        assert "Prefix cache hit rate: 50.0%" in caplog.text

    def test_label_defaults_to_empty_so_the_line_is_unchanged(self):
        assert EngineStats(enable_log_stats=True).label == ""

    def test_absent_kv_pool_logs_na_not_zero(self, caplog):
        """`kv_usage=None` means "this scheduler owns no KV pool" (P/D prefill),
        which must not read as a real, empty pool."""
        stats = EngineStats(
            enable_log_stats=True, label="Prefill ", throughput_log_interval_s=1e-6
        )
        with caplog.at_level(logging.INFO, logger="atom"):
            stats.update_throughput(num_prompt_tokens=100)
            stats.maybe_log_throughput(
                num_running_reqs=2, num_waiting_reqs=1, kv_usage=None
            )
        line = caplog.text
        assert "Prefill Engine 000" in line
        assert "GPU KV cache usage: n/a" in line
        # Prefix caching is off here too, so that one is n/a as well.
        assert "Prefix cache hit rate: n/a" in line


# ── schedule() closes the throughput window ────────────────────────────────


class TestScheduleTicksTheWindow:
    """`schedule()` is the single tick for the scheduling side.

    These pin the property the tick was moved there for: no return path inside
    `_schedule` can stall the 10s cadence. Written to fail under the two
    mutations that previously stayed green — dropping the prompt-token
    argument, and making the tick a no-op.
    """

    def test_prompt_tokens_reach_the_window(self, seq_factory):
        """Catches a dropped `num_prompt_tokens`: the headline number of this
        feature would otherwise read 0.0 forever with the suite still green."""
        sched = Scheduler(MockConfig(enable_log_stats=True))
        sched.add(seq_factory([1, 2, 3, 4]))
        batch, _ = sched.schedule()
        assert batch.total_tokens_num_prefill == 4
        assert sched.engine_stats.num_prompt_tokens == 4

    def test_empty_return_path_still_closes_the_window(self):
        """`_schedule` bails out early with nothing running or waiting. The
        window must still close, or an idle stretch lands in the denominator
        of the next line."""
        sched = Scheduler(MockConfig(enable_log_stats=True))
        stats = sched.engine_stats
        stats._throughput_last_log_time -= 43.0
        assert sched.schedule() is None
        assert time.monotonic() - stats._throughput_last_log_time < 1.0

    def test_decode_override_inherits_the_tick(self, seq_factory):
        """DecodeScheduler overrides `_schedule`, not `schedule()`, so it gets
        the tick for free — the three hand-placed ones it used to carry could
        all be deleted with its own test still passing."""
        from atom.model_engine.scheduler import DecodeScheduler

        sched = DecodeScheduler(
            MockConfig(enable_log_stats=True), disagg_cu_shm_name=""
        )
        stats = sched.engine_stats
        stats._throughput_last_log_time -= 43.0
        assert sched.schedule() is None  # nothing running: early return
        assert time.monotonic() - stats._throughput_last_log_time < 1.0

    def test_prefill_scheduler_reports_its_prompt_tokens(self, seq_factory):
        from atom.model_engine.scheduler import PrefillScheduler

        sched = PrefillScheduler(MockConfig(enable_log_stats=True))
        seq = seq_factory([10, 20, 30, 40])
        seq.block_table = [0, 1]
        seq.num_cached_tokens = 0
        sched.add(seq)
        sched.schedule()
        assert sched.engine_stats.num_prompt_tokens == 4


class TestGroupPrefillTick:
    """When a peer prefills, the scheduling mode determines who yields decode."""

    @pytest.mark.parametrize("recorded", [False, True])
    @pytest.mark.parametrize("mixed", [False, True])
    @pytest.mark.parametrize("local", [False, True])
    def test_yields_only_for_separate_phases_with_group_delayer_and_graphs(
        self, monkeypatch, recorded, mixed, local
    ):
        monkeypatch.setenv("ATOM_TOKEN_GRAPH_SIZES", "256,512")
        sched = Scheduler(
            MockConfig(enable_mixed_prefill_decode=mixed), prefill_token_graphs=recorded
        )
        sched.set_prefill_delayer(SimpleNamespace(is_local=local))
        decision = PrefillDecision(allow=True, prefillable_ranks=1)
        assert sched._should_yield_decode_to_group_prefill(decision) is (
            recorded and not mixed and not local
        )

    @pytest.mark.parametrize("mixed", [False, True])
    @pytest.mark.parametrize("has_prefill", [False, True])
    @pytest.mark.parametrize("has_decode", [False, True])
    def test_schedules_local_rows_on_group_prefill(
        self, seq_factory, mixed, has_prefill, has_decode
    ):
        sched = Scheduler(
            MockConfig(enable_mixed_prefill_decode=mixed), prefill_token_graphs=True
        )
        decode = seq_factory([10] * 4)
        if has_decode:
            sched.add(decode)
            batch, _ = sched.schedule()
            _step(sched, batch, batch.req_ids)

        delayer = mock.Mock(spec=PrefillDelayer, is_local=False, max_queue_ms=None)
        delayer.protects_decode.return_value = False
        delayer.should_allow_prefill.return_value = PrefillDecision(
            allow=True, prefillable_ranks=1
        )
        sched.set_prefill_delayer(delayer)
        prompt = seq_factory([20] * 8)
        if has_prefill:
            sched.add(prompt)

        result = sched.schedule()
        prefills = [prompt.id] if has_prefill else []
        decodes = [decode.id] if has_decode and mixed else []
        if not (prefills or decodes):
            assert result is None
            return
        assert result is not None
        batch, _ = result
        assert batch.req_ids == prefills + decodes
        assert batch.total_tokens_num_prefill == 8 * len(prefills)
        assert batch.total_tokens_num_decode == len(decodes)


# ── add / extend / query ───────────────────────────────────────────────────


class TestSchedulerAddQuery:
    def test_is_finished_when_empty(self, scheduler):
        assert scheduler.is_finished()

    def test_add_makes_not_finished(self, scheduler, seq_factory):
        scheduler.add(seq_factory([1, 2, 3]))
        assert not scheduler.is_finished()

    def test_deferred_offload_work_keeps_scheduler_alive(self, scheduler):
        scheduler.deferred_free_blocks[17] = SimpleNamespace(id=17)

        assert not scheduler.is_finished()

    def test_extend(self, scheduler, seq_factory):
        scheduler.extend([seq_factory([1]), seq_factory([2])])
        assert scheduler.get_num_unfinished_requests() == 2

    def test_has_unfinished_requests(self, scheduler, seq_factory):
        assert not scheduler.has_unfinished_requests()
        scheduler.add(seq_factory([1]))
        assert scheduler.has_unfinished_requests()

    def test_get_request_counts(self, scheduler, seq_factory):
        scheduler.add(seq_factory([1, 2, 3, 4]))
        assert scheduler.get_request_counts() == (0, 1)
        scheduler.schedule()
        assert scheduler.get_request_counts() == (1, 0)


# ── schedule() ─────────────────────────────────────────────────────────────


class TestSchedule:
    def test_non_offload_abort_retains_receive_until_terminal(self):
        seq = SimpleNamespace(
            id=96,
            status=SequenceStatus.ABORTED,
            offload_loaded=False,
            offload_load_failed=False,
            _counted_as_inflight_load=True,
        )
        sched = Scheduler.__new__(Scheduler)
        sched._return_routed_experts = False
        sched._early_load = EarlyLoadState()
        sched._rejected = []
        sched._inflight_prefix_wait = {}
        sched.deferred_free_blocks = {}
        sched.finished_recving_kv_req_ids = []
        sched.failed_recving_kv_req_ids = []
        sched._num_parked_remote_kv = 1
        sched.kv_connector = _ConnectorNamespace(is_offload=False)

        sched._finish_rejected_waiting(seq)

        assert sched.deferred_free_blocks == {seq.id: seq}
        assert sched._num_parked_remote_kv == 1
        assert seq._awaiting_aborted_load_cleanup
        assert sched._rejected == [seq]

    @staticmethod
    def _parked_pd_receive(seq_factory, max_num_seqs=4):
        """A decode with a P/D request whose blocks are allocated and parked."""
        sched = Scheduler(
            MockConfig(
                max_num_seqs=max_num_seqs,
                max_num_batched_tokens=64,
                num_kvcache_blocks=100,
            )
        )
        sched.kv_connector = _ConnectorNamespace(
            is_producer=False,
            is_offload=False,
            build_connector_meta=lambda: None,
        )
        free_before = sched.block_manager.pool_occupancy()["free"]
        seq = seq_factory(list(range(8)))
        sched.add(seq)
        bm = sched.block_manager
        assert bm.allocate(seq, bm.can_allocate(seq))
        seq.status = SequenceStatus.WAITING_FOR_REMOTE_KVS
        sched._count_inflight_load(seq)
        return sched, seq, free_before

    def test_a_failed_pd_receive_aborts_the_request(self, seq_factory):
        """The decode does not prefill it, so its blocks go back at once."""
        sched, seq, free_before = self._parked_pd_receive(seq_factory, 1)
        sched.running.append(SimpleNamespace(id=-1))  # no free seq slot

        sched._update_from_kv_xfer_finished(
            KVConnectorOutput(failed_recving={str(seq.id)})
        )

        assert seq.status == SequenceStatus.FINISHED
        assert seq.leave_reason == "aborted"
        assert sched.take_rejected() == [seq]
        assert seq not in sched.waiting
        assert sched.failed_recving_kv_req_ids == []
        assert sched._num_parked_remote_kv == 0
        assert sched.deferred_free_blocks == {}
        assert sched.block_manager.pool_occupancy()["free"] == free_before

    def test_a_client_abort_frees_a_pd_receive_only_at_its_failure(self, seq_factory):
        """The connector reports the failure once no late write can land."""
        sched, seq, free_before = self._parked_pd_receive(seq_factory)
        assert sched.abort_request(seq.id)
        assert sched.block_manager.pool_occupancy()["free"] < free_before

        sched._update_from_kv_xfer_finished(KVConnectorOutput(failed_recving={seq.id}))

        assert sched.take_rejected() == [seq]
        assert sched._num_parked_remote_kv == 0
        assert sched.block_manager.pool_occupancy()["free"] == free_before

    @pytest.mark.parametrize("producer", [False, True])
    @pytest.mark.parametrize("load_outcome", ["finished_loading", "failed_loading"])
    @pytest.mark.parametrize("first_terminal", ["load", "save"])
    def test_aborted_load_and_save_both_finish_before_release(
        self,
        first_terminal,
        load_outcome,
        producer,
    ):
        load = 97
        save = 97
        seq = SimpleNamespace(
            id=97,
            status=SequenceStatus.ABORTED,
            offload_loaded=False,
            offload_load_failed=False,
            block_table=[1],
            has_per_req_cache=False,
            _counted_as_inflight_load=True,
        )
        events = []

        class _Connector(_OffloadMixinStub):
            is_offload = True
            is_producer = producer

            def __init__(self):
                self.pending_save = True
                self.pending_send = False

            def load_finished(self, operation):
                events.append(("load_finished", operation))
                return operation == load

            def load_failed(self, operation):
                events.append(("load_failed", operation))
                return operation == load

            def save_finished(self, operation):
                events.append(("save_finished", operation))
                if operation == save:
                    self.pending_save = False

            def should_defer_free(self, value):
                assert value is seq
                return self.pending_save or self.pending_send

            def request_finished(self, value):
                events.append(("request_finished", value.id))
                self.pending_send = self.is_producer

            def send_finished(self, req_id):
                assert req_id == seq.id
                self.pending_send = False

            def source_blocks_released(self, value):
                events.append(("source_blocks_released", value.id))

        sched = Scheduler.__new__(Scheduler)

        sched._return_routed_experts = False
        sched._early_load = EarlyLoadState()
        sched.waiting = deque()
        sched.running = deque()
        sched._rejected = []
        sched._inflight_prefix_wait = {}
        sched.deferred_free_blocks = {}
        sched.finished_recving_kv_req_ids = []
        sched.failed_recving_kv_req_ids = []
        sched._num_parked_remote_kv = 1
        sched.kv_connector = _Connector()
        sched.block_manager = SimpleNamespace(
            deallocate=lambda value: events.append(("deallocate", value.id))
        )
        sched._finish_rejected_waiting(seq)

        assert sched.deferred_free_blocks == {seq.id: seq}
        assert seq._awaiting_aborted_load_cleanup is True

        outputs = {
            "load": KVConnectorOutput(**{load_outcome: {load}}),
            "save": KVConnectorOutput(finished_saving={save}),
        }
        second_terminal = "save" if first_terminal == "load" else "load"

        sched._update_from_kv_xfer_finished(outputs[first_terminal])

        assert sched.deferred_free_blocks == {seq.id: seq}
        assert not any(event[0] == "deallocate" for event in events)

        sched._update_from_kv_xfer_finished(outputs[second_terminal])

        assert sched.deferred_free_blocks == {}
        assert sched._num_parked_remote_kv == 0
        assert not sched.kv_connector.pending_send
        assert events.count(("request_finished", seq.id)) == 1
        assert events.count(("deallocate", seq.id)) == 1
        assert events[-2:] == [
            ("deallocate", seq.id),
            ("source_blocks_released", seq.id),
        ]

    def test_empty_returns_none(self, scheduler):
        assert scheduler.schedule() is None

    def test_prefill(self, scheduler, seq_factory):
        seq = seq_factory([1, 2, 3, 4])
        scheduler.add(seq)
        batch, _seqs = scheduler.schedule()
        assert batch.total_seqs_num_prefill == 1
        assert batch.total_tokens_num_prefill == 4
        assert seq.status == SequenceStatus.RUNNING
        assert seq.type == SequenceType.PREFILL

    def test_prefill_respects_max_num_seqs(self, seq_factory):
        sched = Scheduler(
            MockConfig(
                max_num_seqs=2, max_num_batched_tokens=1000, num_kvcache_blocks=100
            )
        )
        for _ in range(5):
            sched.add(seq_factory([1, 2, 3, 4]))
        batch, _ = sched.schedule()
        assert batch.total_seqs_num_prefill == 2

    def test_remote_kv_decode_promotion_respects_max_num_seqs(self, seq_factory):
        """A PD consumer ready for first-decode must NOT be promoted into a full
        running queue — the bug that let decode-side running climb to 2x
        max_num_seqs and thrash (preempt -> full recompute) at KV exhaustion."""
        sched = Scheduler(
            MockConfig(
                max_num_seqs=2, max_num_batched_tokens=1000, num_kvcache_blocks=100
            )
        )
        # Fill running to the cap with two decode seqs.
        r0, r1 = seq_factory([1, 2, 3, 4]), seq_factory([5, 6, 7, 8])
        for r in (r0, r1):
            r.status = SequenceStatus.RUNNING
            r.type = SequenceType.DECODE
        sched.running = deque([r0, r1])
        # A consumer whose remote KV has arrived and is ready for first decode.
        consumer = seq_factory([9, 10, 11, 12])
        consumer.status = SequenceStatus.WAITING_FOR_REMOTE_KVS
        sched.waiting = deque([consumer])

        promoted = []
        with (
            mock.patch.object(sched, "_resolve_waiting_remote_kv", return_value=True),
            mock.patch.object(
                sched,
                "_schedule_first_decode_after_remote_kv",
                side_effect=lambda s: promoted.append(s),
            ),
        ):
            sched.schedule()

        assert promoted == []  # capped out, not promoted
        assert consumer in sched.waiting  # requeued for a later tick
        assert len(sched.running) <= sched.max_num_seqs

    def test_prefill_respects_max_batched_tokens(self, seq_factory):
        # Budgets here are multiples of the 64-token chunk alignment: a leftover
        # under one aligned unit is deliberately not scheduled at all (see
        # Scheduler._align_truncated_chunk), so a 6-token budget would pack one
        # seq, not two, and prove nothing about the budget being respected.
        sched = Scheduler(
            MockConfig(
                max_num_batched_tokens=192,
                max_model_len=1024,
                num_kvcache_blocks=100,
                enable_chunked_prefill=True,
            )
        )
        sched.add(seq_factory(list(range(128))))
        sched.add(seq_factory(list(range(200, 328))))  # only 64 fit in budget
        batch, _ = sched.schedule()
        assert batch.total_seqs_num_prefill == 2
        assert batch.total_tokens_num_prefill == 192
        assert list(batch.num_scheduled_tokens) == [128, 64]

    def test_budget_sliver_is_left_for_the_next_step(self, seq_factory):
        """Chunk alignment must not manufacture its own tail.

        Flooring seq 2's chunk to the block grid frees the remainder, and
        handing that remainder to seq 3 splits seq 3's prefill for nothing — it
        lands in the same later step either way, one forward worse off and off
        the block grid. Production saw a 16384-token budget go out as
        `..., 640, 10`.
        """
        sched = Scheduler(
            MockConfig(
                max_num_batched_tokens=200,
                max_model_len=1024,
                num_kvcache_blocks=400,
                enable_chunked_prefill=True,
            )
        )
        for start in (0, 200, 400):
            sched.add(seq_factory(list(range(start, start + 128))))
        batch, _ = sched.schedule()
        # 200 - 128 = 72 for seq 2, floored to 64; the freed 8 stays unspent.
        assert list(batch.num_scheduled_tokens) == [128, 64]
        assert batch.total_tokens_num_prefill == 192

    def test_prefill_completed_is_set_with_the_last_chunk(self, seq_factory):
        """The DP router reads it to tell a prefix that exists (the last chunk
        has completed its forward) from one that never
        will."""
        sched = Scheduler(
            MockConfig(
                max_num_batched_tokens=6,
                num_kvcache_blocks=100,
                kv_cache_block_size=4,
                enable_chunked_prefill=True,
            )
        )
        seq = seq_factory(list(range(10)))
        sched.add(seq)
        assert seq.prefill_completed is False

        batch1, _ = sched.schedule()
        assert batch1.total_tokens_num_prefill == 6
        assert seq.prefill_completed is False  # a middle chunk
        sched.postprocess(
            list(sched.running),
            ScheduledBatchOutput(
                req_ids=[],
                token_ids=[],
                num_rejected=None,
                num_bonus=None,
                draft_token_ids=None,
            ),
            batch=batch1,
        )
        batch2, _ = sched.schedule()  # dispatch alone is not completion
        assert seq.prefill_completed is False
        sched.postprocess(
            list(sched.running),
            ScheduledBatchOutput(
                req_ids=[],
                token_ids=[],
                num_rejected=None,
                num_bonus=None,
                draft_token_ids=None,
            ),
            batch=batch2,
        )
        assert seq.prefill_completed is True

        # A preempted request keeps it: the prefix it hashed is still the
        # prefix the rank holds, whatever its next admission does.
        sched.running.remove(seq) if seq in sched.running else None
        sched.running.append(seq)
        assert sched.preempt(seq)
        assert seq.prefill_completed is True

    def test_chunked_prefill_splits_prompt_across_steps(self, seq_factory):
        sched = Scheduler(
            MockConfig(
                max_num_batched_tokens=6,
                num_kvcache_blocks=100,
                kv_cache_block_size=4,
                enable_chunked_prefill=True,
            )
        )
        seq = seq_factory(list(range(10)))
        sched.add(seq)

        batch1, _ = sched.schedule()
        assert batch1.total_tokens_num_prefill == 6
        assert list(batch1.scheduled_tokens) == list(range(6))
        assert list(batch1.num_cached_tokens) == [0]

        sched.postprocess(
            list(sched.running),
            ScheduledBatchOutput(
                req_ids=[],
                token_ids=[],
                num_rejected=None,
                num_bonus=None,
                draft_token_ids=None,
            ),
            batch=batch1,
        )
        assert seq.is_partial_prefill is True
        assert seq.num_cached_tokens == 6

        batch2, _ = sched.schedule()
        assert batch2.total_tokens_num_prefill == 4
        assert list(batch2.scheduled_tokens) == list(range(6, 10))
        assert list(batch2.num_cached_tokens) == [6]

    def test_multimodal_prefill_shortened_after_alloc_is_requeued_whole(
        self, seq_factory
    ):
        # A multimodal prompt must forward in one chunk (its vision embeddings
        # are scattered onto placeholder positions for the whole prompt). The
        # pre-allocation atomic guard enforces that, but a post-allocation
        # adjuster -- offload chunk deferral or state-checkpoint alignment --
        # can shorten the chunk *after* that guard passed. When it does, the
        # prompt must be requeued whole, not split into a partial chunk that
        # would scatter the embeddings against the wrong positions.
        sched = Scheduler(
            MockConfig(
                max_num_batched_tokens=64,
                num_kvcache_blocks=100,
                kv_cache_block_size=4,
                enable_chunked_prefill=True,
            )
        )
        # Whole 8-token prompt clears the pre-alloc guard (budget 64 >= 8);
        # only the post-alloc adjuster shortens it.
        sched._adjust_prefill_chunk_after_alloc = lambda seq, chunk: 4
        seq = seq_factory(list(range(8)), multimodal_data={"pixel_values": object()})
        sched.add(seq)

        batch, _ = sched.schedule()

        # Not split into a 4-token partial chunk -- deferred whole.
        assert batch.total_seqs_num_prefill == 0
        assert seq.is_partial_prefill is False
        assert seq in sched.waiting

    def test_text_prefill_shortened_after_alloc_still_splits(self, seq_factory):
        # Control for the guard above: a non-multimodal prompt shortened by the
        # same post-alloc adjuster is chunked as usual -- the requeue is
        # multimodal-only.
        sched = Scheduler(
            MockConfig(
                max_num_batched_tokens=64,
                num_kvcache_blocks=100,
                kv_cache_block_size=4,
                enable_chunked_prefill=True,
            )
        )
        sched._adjust_prefill_chunk_after_alloc = lambda seq, chunk: 4
        seq = seq_factory(list(range(8)))
        sched.add(seq)

        batch, _ = sched.schedule()

        assert batch.total_seqs_num_prefill == 1
        assert list(batch.num_scheduled_tokens) == [4]

    def test_multimodal_prefill_spanning_checkpoint_rung_admits_whole(
        self, seq_factory
    ):
        # The requeue test above forces the shortening through the *offload*
        # adjuster, whose real-world shortening goes away once the load lands --
        # so a single pass is enough to prove the requeue. The state-checkpoint
        # rung cut in `_finalize_prefill_chunk` is different: it is deterministic,
        # so a multimodal prompt spanning one interval is shortened the *same* way
        # every pass, and requeue-whole then loops forever (idle GPUs, head-of-
        # line blocking). A one-pass test cannot see that. Drive two passes with a
        # fixed rung cut in place and assert the prompt is admitted whole and
        # prefill actually completes -- the cut must be suppressed for multimodal.
        sched = Scheduler(
            MockConfig(
                max_num_batched_tokens=64,
                num_kvcache_blocks=100,
                kv_cache_block_size=4,
                enable_chunked_prefill=True,
            )
        )
        # A rung that always lands 4 tokens short of the chunk end -- the same
        # shortening on every pass, exactly as a real ladder cuts a prompt that
        # spans an interval. If the cut were honoured for multimodal, the atomic
        # re-assert would requeue whole and this seq would never make progress.
        sched.block_manager.checkpoint_cut = lambda seq, start, end: end - 4
        seq = seq_factory(list(range(8)), multimodal_data={"pixel_values": object()})
        sched.add(seq)

        # Pass 1: admitted whole, not shortened to a 4-token partial, not requeued.
        batch1, _ = sched.schedule()
        assert batch1.total_seqs_num_prefill == 1
        assert list(batch1.num_scheduled_tokens) == [8]
        assert seq.is_partial_prefill is False
        assert seq not in sched.waiting

        sched.postprocess(
            list(sched.running),
            ScheduledBatchOutput(
                req_ids=[],
                token_ids=[],
                num_rejected=None,
                num_bonus=None,
                draft_token_ids=None,
            ),
            batch=batch1,
        )

        # Pass 2: prefill is done, so the seq is not bounced back to waiting to
        # be re-shortened -- the livelock would show here as the seq reappearing
        # in `waiting` with no forward progress.
        assert seq not in sched.waiting

    def test_prefill_respects_block_availability(self, seq_factory):
        sched = Scheduler(MockConfig(num_kvcache_blocks=1, kv_cache_block_size=4))
        sched.add(seq_factory([1, 2, 3, 4]))  # 1 block
        sched.add(seq_factory([5, 6, 7, 8, 9]))  # 2 blocks → no room
        batch, _ = sched.schedule()
        assert batch.total_seqs_num_prefill == 1

    def test_decode_after_prefill(self, scheduler, seq_factory):
        seq = seq_factory([1, 2, 3, 4])
        scheduler.add(seq)
        scheduler.schedule()  # prefill
        seq.num_cached_tokens = seq.num_prompt_tokens  # simulate forward pass
        seq.append_token(5)
        batch, _ = scheduler.schedule()  # decode
        assert batch.total_seqs_num_decode == 1

    def test_decode_preemption(self, seq_factory):
        sched = Scheduler(MockConfig(num_kvcache_blocks=2, kv_cache_block_size=4))
        s1 = seq_factory([1, 2, 3, 4])
        s2 = seq_factory([5, 6, 7, 8])
        sched.add(s1)
        sched.add(s2)
        sched.schedule()  # prefill both
        s1.num_cached_tokens = s1.num_prompt_tokens  # simulate forward pass
        s2.num_cached_tokens = s2.num_prompt_tokens
        s1.append_token(9)
        s2.append_token(10)
        sched.schedule()  # one preempted
        statuses = {s1.status, s2.status}
        assert SequenceStatus.RUNNING in statuses
        assert SequenceStatus.WAITING in statuses

    def test_decode_preemption_skips_save_pinned_victim(self, seq_factory):
        sched = Scheduler(MockConfig(num_kvcache_blocks=2, kv_cache_block_size=4))
        current = seq_factory([1, 2, 3, 4])
        pinned_victim = seq_factory([5, 6, 7, 8])
        sched.add(current)
        sched.add(pinned_victim)
        sched.schedule()
        current.num_cached_tokens = current.num_prompt_tokens
        pinned_victim.num_cached_tokens = pinned_victim.num_prompt_tokens
        current.append_token(9)
        pinned_victim.append_token(10)
        operation = SaveOperationId(pinned_victim.id, 50)

        class _Connector(_OffloadMixinStub):
            is_producer = False
            is_offload = True
            _do_load = False

            def __init__(self):
                self.pending = {operation}

            def should_defer_free(self, seq):
                return seq is pinned_victim and operation in self.pending

            def save_finished(self, value):
                self.pending.discard(value)

            def build_connector_meta(self):
                return None

        sched.kv_connector = _Connector()
        pinned_blocks = list(pinned_victim.block_table)

        batch, _ = sched.schedule()

        assert current.status == SequenceStatus.WAITING
        assert pinned_victim.status == SequenceStatus.RUNNING
        assert list(pinned_victim.block_table[:1]) == pinned_blocks
        assert list(batch.req_ids) == [pinned_victim.id]

    def test_decode_preemption_stalls_pinned_current_until_save_terminal(
        self, seq_factory
    ):
        sched = Scheduler(MockConfig(num_kvcache_blocks=1, kv_cache_block_size=4))
        pinned = seq_factory([1, 2, 3, 4])
        sched.add(pinned)
        sched.schedule()
        pinned.num_cached_tokens = pinned.num_prompt_tokens
        pinned.append_token(9)
        operation = SaveOperationId(pinned.id, 51)

        class _Connector(_OffloadMixinStub):
            is_producer = False
            is_offload = True
            _do_load = False

            def __init__(self):
                self.pending = {operation}

            def should_defer_free(self, seq):
                return seq is pinned and operation in self.pending

            def save_finished(self, value):
                self.pending.discard(value)

            def build_connector_meta(self):
                return None

        sched.kv_connector = _Connector()
        pinned_blocks = list(pinned.block_table)

        blocked, _ = sched.schedule()

        assert list(blocked.req_ids) == []
        assert pinned.status == SequenceStatus.RUNNING
        assert list(pinned.block_table) == pinned_blocks
        assert sched.preempt(pinned) is False
        assert list(pinned.block_table) == pinned_blocks

        sched._update_from_kv_xfer_finished(
            KVConnectorOutput(finished_saving={operation})
        )
        sched.schedule()

        assert pinned.status == SequenceStatus.WAITING
        assert len(pinned.block_table) == 0
        assert sched.waiting.popleft() is pinned
        sched.kv_connector = None
        replacement = seq_factory([10, 11, 12, 13])
        sched.add(replacement)
        resumed, _ = sched.schedule()
        assert list(resumed.req_ids) == [replacement.id]

    def test_ready_remote_kv_waiter_is_promoted_ahead_of_fresh_head(self):
        sched = Scheduler.__new__(Scheduler)
        sched._return_routed_experts = False
        sched._early_load = EarlyLoadState()
        fresh = SimpleNamespace(id=1, status=SequenceStatus.WAITING)
        ready = SimpleNamespace(id=2, status=SequenceStatus.WAITING_FOR_REMOTE_KVS)
        blocked = SimpleNamespace(id=3, status=SequenceStatus.WAITING_FOR_REMOTE_KVS)
        sched.waiting = deque([fresh, ready, blocked])
        sched.finished_recving_kv_req_ids = ["2"]
        sched.failed_recving_kv_req_ids = []
        sched.kv_connector = None  # P/D: resolved at admission

        sched._prioritize_ready_remote_kv_requests()

        assert [seq.id for seq in sched.waiting] == [2, 1, 3]

    @pytest.mark.parametrize("failed", [False, True])
    def test_settled_offload_resume_precedes_a_preempted_head(self, failed):
        sched = self._offload_sched(3)
        preempted = Sequence(list(range(16)), 16)
        assert sched.block_manager.allocate(preempted)
        resume = self._settled_resume(sched, 100, failed=failed)
        preempted.num_cached_tokens = 16
        preempted.status = SequenceStatus.RUNNING
        preempted.append_token(77)
        sched.waiting.append(resume)

        # The finished id has already been consumed. A decode now needs a
        # second block, preempts, and returns behind the allocated resume.
        assert not sched.block_manager._has_page_units(
            sched.block_manager.append_blocks_needed(preempted, 1, 0)
        )
        assert sched.preempt(preempted)
        assert list(sched.waiting) == [resume, preempted]
        assert sched.block_manager.can_allocate(preempted) < 0
        assert not sched.finished_recving_kv_req_ids

        batch, _ = sched.schedule()

        assert list(batch.req_ids) == [resume.id]
        assert list(batch.num_scheduled_tokens) == [16]
        assert resume in sched.running
        assert preempted in sched.waiting
        assert sched._num_parked_remote_kv == 0

    @staticmethod
    def _offload_sched(num_blocks):
        sched = Scheduler(
            MockConfig(
                max_num_seqs=4,
                max_num_batched_tokens=32,
                num_kvcache_blocks=num_blocks,
                kv_cache_block_size=16,
            )
        )

        class _Connector(_OffloadMixinStub):
            _do_load = False

            def get_num_new_matched_tokens(self, seq):
                return 0, False

            def build_connector_meta(self):
                return None

            def update_state_after_alloc(self, seq): ...

        sched.kv_connector = _Connector()
        return sched

    @staticmethod
    def _settled_resume(sched, first_token, failed=False):
        """A two-block request whose offload load already settled: it keeps its
        blocks and is not in flight any more."""
        seq = Sequence(
            list(range(first_token, first_token + 32)),
            16,
            SamplingParams(max_tokens=2),
        )
        assert sched.block_manager.allocate(seq)
        seq.status = SequenceStatus.WAITING
        seq.num_cached_tokens = 16
        seq.offload_loaded = not failed
        seq.offload_load_failed = failed
        sched._count_inflight_load(seq)
        return seq

    @staticmethod
    def _in_flight_load(sched, first_token, blocks=True):
        seq = Sequence(
            list(range(first_token, first_token + 32)),
            16,
            SamplingParams(max_tokens=2),
        )
        if blocks:
            assert sched.block_manager.allocate(seq)
        seq.num_cached_tokens = 16
        seq.status = SequenceStatus.WAITING_FOR_REMOTE_KVS
        sched._count_inflight_load(seq)
        return seq

    def test_preempted_head_queues_behind_settled_resumes_and_all_finish(self):
        """Over many ticks: two settled resumes hold four of five blocks and a
        decode preempts. The victim queues behind both, in their order, and the
        pool drains: resumes first, then the victim. At the head instead it
        cannot allocate, admission stops there every tick, and the resumes that
        would free its blocks never run."""
        sched = self._offload_sched(5)
        first = self._settled_resume(sched, 100)
        second = self._settled_resume(sched, 200)
        victim = Sequence(list(range(16)), 16, SamplingParams(max_tokens=2))
        assert sched.block_manager.allocate(victim)
        victim.status = SequenceStatus.RUNNING
        victim.num_cached_tokens = 16
        victim.append_token(77)
        sched.running.append(victim)
        sched.waiting.extend([first, second])
        assert not sched.block_manager._has_page_units(
            sched.block_manager.append_blocks_needed(victim, 1, 0)
        )
        sched.running.remove(victim)
        assert sched.preempt(victim)
        assert list(sched.waiting) == [first, second, victim]

        admitted = []
        for _ in range(30):
            out = sched.schedule()
            if out is not None:
                batch, _ = out
                admitted.extend(r for r in batch.req_ids if r not in admitted)
                _step(sched, batch, batch.req_ids)
            if not sched.waiting and not sched.running:
                break

        assert admitted == [first.id, second.id, victim.id]
        for seq in (first, second, victim):
            assert seq.status == SequenceStatus.FINISHED
        assert sched._num_parked_remote_kv == 0

    def test_preempt_queues_behind_the_resume_past_an_in_flight_load(self):
        """An in-flight load at the head is skipped by admission, so it does not
        count as ahead: the victim still goes behind the resume after it."""
        sched = self._offload_sched(5)
        in_flight = self._in_flight_load(sched, 300, blocks=False)
        resume = self._settled_resume(sched, 100)
        victim = Sequence(list(range(17)), 16, SamplingParams(max_tokens=2))
        victim.status = SequenceStatus.RUNNING
        sched.waiting.extend([in_flight, resume])

        assert sched.preempt(victim)
        assert list(sched.waiting) == [in_flight, resume, victim]
        batch, _ = sched.schedule()
        assert list(batch.req_ids) == [resume.id]

    def test_preempt_goes_in_front_of_in_flight_loads_with_no_resume_behind_them(self):
        """With no settled resume behind them, in-flight loads (which admission
        skips) are not ahead of the victim: it stays inside the first entries the
        head-prefill probe reads, however many loads are in flight."""
        sched = self._offload_sched(12)
        loads = [self._in_flight_load(sched, 300 + 20 * i) for i in range(5)]
        victim = Sequence(list(range(17)), 16, SamplingParams(max_tokens=2))
        victim.status = SequenceStatus.RUNNING
        sched.waiting.extend(loads)

        assert sched.preempt(victim)
        assert list(sched.waiting) == [victim, *loads]
        assert sched._can_admit_head_prefill(sched._prefill_limits())

    def test_preempt_goes_behind_the_last_resume_of_the_leading_run(self):
        sched = self._offload_sched(12)
        first = self._in_flight_load(sched, 300)
        resume = self._settled_resume(sched, 100)
        second = self._in_flight_load(sched, 400)
        fresh = Sequence(list(range(500, 508)), 16)
        victim = Sequence(list(range(17)), 16, SamplingParams(max_tokens=2))
        victim.status = SequenceStatus.RUNNING
        sched.waiting.extend([first, resume, second, fresh])

        assert sched.preempt(victim)
        assert list(sched.waiting) == [first, resume, victim, second, fresh]

    def test_a_reload_in_flight_is_not_a_settled_resume_for_placement(self):
        """A request parked again for a second load keeps the flags and blocks of
        its first one; only its status says it is in flight. It must not count as
        a settled resume when placing a victim."""
        sched = self._offload_sched(12)
        reloads = []
        for i in range(4):
            seq = self._in_flight_load(sched, 300 + 20 * i)
            seq.offload_loaded = True  # left by the earlier load
            assert sched._is_offload_prefill_resume(seq)
            reloads.append(seq)
        victim = Sequence(list(range(17)), 16, SamplingParams(max_tokens=2))
        victim.status = SequenceStatus.RUNNING
        sched.waiting.extend(reloads)

        assert sched.preempt(victim)
        assert list(sched.waiting) == [victim, *reloads]
        assert sched._can_admit_head_prefill(sched._prefill_limits())

    def test_parked_partial_prefills_queue_behind_a_settled_resume(self):
        """Four partial prefills parked for their loads must not push a settled
        resume out of the window `_can_admit_head_prefill` reads: event-free ticks
        never re-rank, so the probe has to see it on every later tick too."""
        sched = self._offload_sched(12)
        sched.kv_connector.should_park_partial_prefill_for_load = lambda seq: True
        resume = self._settled_resume(sched, 100)
        sched.waiting.append(resume)
        partials = []
        for i in range(4):
            seq = Sequence(list(range(300 + 20 * i, 316 + 20 * i)), 16)
            seq.status = SequenceStatus.RUNNING
            partials.append(seq)
        sched.running.extend(partials)

        sched._park_ready_offload_partial_prefills()

        assert list(sched.waiting) == [resume, *partials]
        for _ in range(2):  # event-free ticks leave the order alone
            sched._prioritize_ready_remote_kv_requests()
            assert next(iter(sched.waiting)) is resume
            assert sched._can_admit_head_prefill(sched._prefill_limits())

    def test_an_idle_tick_leaves_the_waiting_queue_alone(self):
        """Without a finished or failed id nothing is scanned, however long the
        queue: a settled resume is promoted once, when its load ends, and
        `preempt` and parking, which both queue behind it, keep it in front
        afterwards. Ready loads keep arrival order ahead of everyone else."""
        sched = self._offload_sched(8)
        early = self._settled_resume(sched, 100)
        late = self._in_flight_load(sched, 200)
        fresh = [Sequence(list(range(i, i + 8)), 16) for i in (400, 500)]
        sched.waiting.extend([fresh[0], early, fresh[1], late])

        with mock.patch.object(
            sched,
            "_is_offload_prefill_resume",
            wraps=sched._is_offload_prefill_resume,
        ) as scan:
            sched._prioritize_ready_remote_kv_requests()
            assert scan.call_count == 0
            assert list(sched.waiting) == [fresh[0], early, fresh[1], late]

            sched.finished_recving_kv_req_ids.append(late.id)
            sched._prioritize_ready_remote_kv_requests()
            assert scan.call_count == 4

        assert list(sched.waiting) == [early, late, fresh[0], fresh[1]]
        assert late.status == SequenceStatus.WAITING and late.offload_loaded

    def test_failed_load_without_blocks_does_not_jump_a_resume(self):
        sched = self._offload_sched(8)
        resume = self._settled_resume(sched, 100)
        lost = self._in_flight_load(sched, 200, blocks=False)
        fresh = Sequence(list(range(400, 408)), 16)
        sched.waiting.extend([lost, fresh, resume])
        sched.failed_recving_kv_req_ids.append(lost.id)

        sched._prioritize_ready_remote_kv_requests()

        assert lost.status == SequenceStatus.WAITING and lost.offload_load_failed
        assert list(sched.waiting) == [resume, lost, fresh]

    def test_a_failed_load_alone_opens_the_promotion(self):
        sched = self._offload_sched(8)
        fresh = Sequence(list(range(400, 408)), 16)
        failed = self._in_flight_load(sched, 200)
        sched.waiting.extend([fresh, failed])
        sched.failed_recving_kv_req_ids.append(failed.id)
        assert not sched.finished_recving_kv_req_ids

        sched._prioritize_ready_remote_kv_requests()

        assert failed.offload_load_failed
        assert list(sched.waiting) == [failed, fresh]

    def test_offload_parked_count_released_only_after_resume(self, seq_factory):
        sched = Scheduler(
            MockConfig(
                max_num_seqs=2,
                max_num_batched_tokens=64,
                num_kvcache_blocks=100,
            )
        )
        sched.kv_connector = _ConnectorNamespace(
            is_offload=True,
            build_connector_meta=lambda: None,
        )

        seq = seq_factory(list(range(8)))
        seq.num_cached_tokens = 4
        seq.block_table = [0]
        seq.offload_loaded_tokens = 4
        sched._park_for_remote_load(seq, deque())
        sched._count_inflight_load(seq)
        sched.finished_recving_kv_req_ids.append(seq.id)

        sched._resolve_offload_load(seq)
        # Handed back to admission as a resume at the load's end, still
        # counted as parked until it is admitted.
        assert seq.status == SequenceStatus.WAITING and seq.offload_loaded
        assert sched._is_offload_prefill_resume(seq)
        assert seq.num_cached_tokens == 4
        assert sched._num_parked_remote_kv == 1
        sched.waiting.append(seq)

        batch, _ = sched.schedule()

        assert batch.total_seqs_num_prefill == 1
        assert seq in sched.running
        assert sched._num_parked_remote_kv == 0
        assert seq._counted_as_inflight_load is False

        sched.running.clear()
        failed = seq_factory(list(range(8)))
        failed.num_cached_tokens = 4
        failed.block_table = [0]
        sched._park_for_remote_load(failed, deque())
        sched.failed_recving_kv_req_ids.append(failed.id)
        sched.waiting.append(failed)

        sched.schedule()

        assert failed.offload_load_failed is True
        assert failed in sched.running
        assert failed.block_table == [0]
        assert sched._num_parked_remote_kv == 0

    def test_a_retreated_joint_resumes_on_its_existing_blocks(self, seq_factory):
        sched = Scheduler(
            MockConfig(
                max_num_seqs=2,
                max_num_batched_tokens=64,
                num_kvcache_blocks=100,
            )
        )
        sched.kv_connector = _ConnectorNamespace(
            is_offload=True,
            build_connector_meta=lambda: None,
        )
        seq = seq_factory(list(range(32)))
        seq.num_cached_tokens = 8
        seq.block_table = [7, 8]
        seq.offload_joint.boundary_tokens = 256
        seq.offload_joint.load_hash = 99

        def retreat(retreated):
            retreated.num_cached_tokens = 16
            retreated.offload_joint.load_hash = -1
            retreated.offload_joint.reset_joint()
            return True

        sched.block_manager.retreat_joint_to_hbm = retreat
        sched._park_for_remote_load(seq, deque())
        sched.failed_recving_kv_req_ids.append(seq.id)
        sched.waiting.append(seq)

        sched.schedule()

        assert seq.offload_load_failed is True
        assert seq.block_table == [7, 8]
        assert seq.num_cached_tokens == 16
        assert seq in sched.running
        assert sched._num_parked_remote_kv == 0

    def test_a_resumed_offload_prefill_reports_the_hit_the_load_gave_it(
        self, seq_factory
    ):
        """`cached_tokens` must count the tokens LMCache brought back.

        The load is the entire point of parking: `_mark_offload_load_ready`
        raises `num_cached_tokens` from the pre-park HBM-only hit to the
        post-load one. But the resume branch `continue`s before either
        `prefix_cache_hit_tokens` assignment, so the field keeps the pre-park
        value while `CacheStats` is fed the fresh `num_cached_tokens` in
        `_schedule_prefill_seq`. The two then disagree about the same request,
        and the one the user sees is the one that undercounts -- making the
        offload tier look like it did nothing.
        """
        sched = Scheduler(
            MockConfig(
                max_num_seqs=2,
                max_num_batched_tokens=64,
                num_kvcache_blocks=100,
            )
        )
        sched.kv_connector = _ConnectorNamespace(
            is_offload=True,
            build_connector_meta=lambda: None,
        )

        seq = seq_factory(list(range(8)))
        seq.num_cached_tokens = 2  # the HBM-only hit, before the load
        seq.prefix_cache_hit_tokens = 2
        seq.block_table = [0]
        seq.offload_loaded_tokens = 6  # LMCache returned four more
        sched._park_for_remote_load(seq, deque())
        sched._count_inflight_load(seq)
        sched.finished_recving_kv_req_ids.append(seq.id)
        sched._resolve_offload_load(seq)
        assert seq.status == SequenceStatus.WAITING and seq.offload_loaded
        assert sched._is_offload_prefill_resume(seq)
        assert seq.num_cached_tokens == 6
        sched.waiting.append(seq)

        sched.schedule()

        assert seq in sched.running, "precondition: the resume must be admitted"
        assert seq.num_cached_tokens == 6, "precondition: the load was applied"
        assert seq.prefix_cache_hit_tokens == 6

    def test_partial_prefill_ready_for_offload_load_moves_to_waiting(self):
        class _Connector(_ConnectorStub):
            def should_park_partial_prefill_for_load(self, seq):
                return seq.id == 2

        sched = Scheduler.__new__(Scheduler)

        sched._return_routed_experts = False
        sched._early_load = EarlyLoadState()
        sched.kv_connector = _Connector()
        sched.waiting = deque()
        sched._partial_prefill_count = 1
        sched._num_parked_remote_kv = 0
        keep = SimpleNamespace(
            id=1,
            status=SequenceStatus.RUNNING,
            is_partial_prefill=False,
        )
        ready = SimpleNamespace(
            id=2,
            status=SequenceStatus.RUNNING,
            is_partial_prefill=True,
            _counted_as_inflight_load=False,
        )
        sched.running = deque([keep, ready])

        sched._park_ready_offload_partial_prefills()

        assert [seq.id for seq in sched.running] == [1]
        assert [seq.id for seq in sched.waiting] == [2]
        assert ready.status == SequenceStatus.WAITING_FOR_REMOTE_KVS
        assert ready.is_partial_prefill is False
        assert not hasattr(ready, "_discard_next_deferred_output")
        assert sched._partial_prefill_count == 0
        assert sched._num_parked_remote_kv == 1
        assert ready._counted_as_inflight_load is True

    def test_offload_partial_handoff_keeps_resumed_deferred_output(self, seq_factory):
        sched = Scheduler(
            MockConfig(
                max_num_batched_tokens=64,
                num_kvcache_blocks=10,
                kv_cache_block_size=4,
                enable_chunked_prefill=True,
            )
        )
        seq = seq_factory(list(range(10)), sampling_params=SamplingParams(max_tokens=4))
        seq.status = SequenceStatus.RUNNING
        seq.type = SequenceType.PREFILL
        seq.num_cached_tokens = 8
        # The pre-handoff partial-prefill postprocess already appended the
        # deferred-output placeholder before the request was parked.
        seq.append_token(sched.eos_token_id)
        sched.running = deque([seq])

        sched.postprocess(
            [seq],
            ScheduledBatchOutput(
                req_ids=[seq.id],
                token_ids=[(999,)],
                num_rejected=[0],
                num_bonus=[0],
                draft_token_ids=None,
                is_deferred_out=True,
            ),
            batch=SimpleNamespace(req_ids=[seq.id], num_scheduled_tokens=[2]),
        )

        assert seq.num_cached_tokens == 10
        assert list(seq.output_tokens) == [999, sched.eos_token_id]


# ── _waiting_new_token_count (PrefillDelayer queue signal) ─────────────────


class TestWaitingNewTokenCount:
    """The coalescer fill signal must count only ADMITTABLE waiting seqs,
    mirroring `_can_admit_head_prefill`'s skip set — otherwise remote-KV /
    unschedulable tokens inflate the aggregate and reach the fill target early."""

    def _sched(self):
        return Scheduler(
            MockConfig(
                num_kvcache_blocks=100,
                kv_cache_block_size=4,
                max_num_batched_tokens=1000,
                max_model_len=64,
                enable_chunked_prefill=True,
            )
        )

    def test_counts_normal_waiting_tokens(self, seq_factory):
        sched = self._sched()
        sched.waiting = deque(
            [seq_factory(list(range(8))), seq_factory(list(range(10)))]
        )
        assert sched._waiting_new_token_count() == 18

    def test_skips_remote_kv_seqs(self, seq_factory):
        sched = self._sched()
        normal = seq_factory(list(range(8)))
        remote = seq_factory(list(range(10)))
        remote.status = SequenceStatus.WAITING_FOR_REMOTE_KVS
        sched.waiting = deque([normal, remote])
        # Only the 8 admittable tokens count; the 10 remote-KV tokens are skipped.
        assert sched._waiting_new_token_count() == 8

    def test_skips_unschedulable_oversized_seq(self, seq_factory):
        # Prompt longer than max_model_len is permanently unschedulable → skipped.
        sched = self._sched()
        normal = seq_factory(list(range(8)))
        oversized = seq_factory(list(range(200)))  # > max_model_len=64
        sched.waiting = deque([normal, oversized])
        assert sched._waiting_new_token_count() == 8

    def test_an_unschedulable_reject_takes_the_abort_teardown(
        self, seq_factory, monkeypatch
    ):
        """A prompt over max_model_len leaves without running: the schedule
        hands it to the abort teardown (`_finish_rejected_waiting`) with its own
        reason."""
        sched = self._sched()
        calls = []
        real = sched._finish_rejected_waiting
        monkeypatch.setattr(
            sched,
            "_finish_rejected_waiting",
            lambda seq, reason="aborted": (calls.append(reason), real(seq, reason)),
        )
        oversized = seq_factory(list(range(200)))  # > max_model_len=64
        sched.add(oversized)
        sched._lookup_detach_declined.add(oversized.id)
        sched.schedule()
        assert len(calls) == 1 and calls[0].startswith("unschedulable")
        assert oversized.leave_reason == calls[0]
        assert oversized in sched._rejected
        assert oversized.id not in sched._lookup_detach_declined

    def test_the_abort_teardown_tells_connectors_the_prefill_never_ran(
        self, seq_factory
    ):
        sched = self._sched()
        events = []

        class _Connector(_ConnectorStub):
            is_offload = True

            def cancel_pending_load(self, seq):
                events.append(("cancel", seq.id))

            def request_finished(self, seq):
                events.append(("finished", seq.id, seq.prefill_completed))

        sched.kv_connector = _Connector()
        seq = seq_factory(list(range(200)))
        sched._finish_rejected_waiting(seq, reason="unschedulable: too long")
        assert seq.leave_reason == "unschedulable: too long"
        assert events == [("cancel", seq.id), ("finished", seq.id, False)]

    def test_saturates_at_cap(self, seq_factory):
        sched = Scheduler(
            MockConfig(
                num_kvcache_blocks=100,
                kv_cache_block_size=4,
                max_num_batched_tokens=16,
                max_model_len=64,
                enable_chunked_prefill=True,
            )
        )
        sched.waiting = deque([seq_factory(list(range(10))) for _ in range(5)])
        assert sched._waiting_new_token_count() == 16  # capped, scan short-circuits


class TestPartialPrefillRemainingTokens:
    """Remaining tokens of mid-chunked-prefill seqs, folded into the coalescer
    pending signal so a small partial tail chunk batches instead of firing
    its own tiny forward. `remaining = num_tokens - num_cached_tokens`."""

    def _sched(self):
        return Scheduler(
            MockConfig(
                num_kvcache_blocks=100,
                kv_cache_block_size=4,
                max_num_batched_tokens=1000,
                max_model_len=64,
                enable_chunked_prefill=True,
            )
        )

    def test_zero_when_no_partials(self, seq_factory):
        sched = self._sched()
        sched.running = deque([seq_factory(list(range(8)))])  # not partial
        assert sched._partial_prefill_remaining_tokens() == 0

    def test_sums_partial_remaining(self, seq_factory):
        sched = self._sched()
        p1 = seq_factory(list(range(20)))
        p1.is_partial_prefill = True
        p1.num_cached_tokens = 8  # 12 remaining
        p2 = seq_factory(list(range(30)))
        p2.is_partial_prefill = True
        p2.num_cached_tokens = 25  # 5 remaining
        plain = seq_factory(list(range(10)))  # not partial → excluded
        sched.running = deque([p1, p2, plain])
        sched._partial_prefill_count = 2
        assert sched._partial_prefill_remaining_tokens() == 17

    def test_saturates_at_cap(self, seq_factory):
        sched = Scheduler(
            MockConfig(
                num_kvcache_blocks=1000,
                kv_cache_block_size=4,
                max_num_batched_tokens=16,
                max_model_len=4096,
                enable_chunked_prefill=True,
            )
        )
        big = seq_factory(list(range(100)))
        big.is_partial_prefill = True
        sched.running = deque([big])
        sched._partial_prefill_count = 1
        assert sched._partial_prefill_remaining_tokens() == 16  # capped


_PREFIX = list(range(1, 37))  # 9 whole 4-token blocks


def _probe_sched(**overrides):
    config = {
        "enable_prefix_caching": True,
        "enable_chunked_prefill": True,
        "kv_cache_block_size": 4,
        "num_kvcache_blocks": 200,
        "max_num_seqs": 8,
        "max_num_batched_tokens": 32,
        "max_model_len": 128,
    }
    config.update(overrides)
    return Scheduler(MockConfig(**config))


def _step(sched, batch, req_ids):
    sched.postprocess(
        list(sched.running),
        ScheduledBatchOutput(
            req_ids=list(req_ids),
            token_ids=[(999,)] * len(req_ids),
            num_rejected=None,
            num_bonus=None,
            draft_token_ids=None,
        ),
        batch=batch,
    )


def _cache_prefix(sched, seq_factory):
    """Prefill a prompt starting with `_PREFIX`; it stays running, decoding."""
    seed = seq_factory(
        _PREFIX + [500, 501, 502, 503], sampling_params=SamplingParams(max_tokens=64)
    )
    sched.add(seed)
    for _ in range(8):
        if seed in sched.running and not seed.is_partial_prefill:
            return
        batch, _ = sched.schedule()
        _step(sched, batch, [seed.id])
    assert seed in sched.running and not seed.is_partial_prefill


def _count_fits(sched, monkeypatch):
    calls = []
    fit = sched.block_manager.can_allocate_memoized
    monkeypatch.setattr(
        sched.block_manager,
        "can_allocate_memoized",
        lambda seq, **kwargs: calls.append(seq) or fit(seq, **kwargs),
    )
    return calls


def test_probe_scans_past_long_cached_prompts(seq_factory):
    # Two 40-token prompts, each over the 32-token budget, with 4 uncached rows.
    sched = _probe_sched()
    _cache_prefix(sched, seq_factory)
    for tail in ([600, 601, 602, 603], [700, 701, 702, 703]):
        sched.add(seq_factory(_PREFIX + tail))
    assert sched._local_prefill_pending_work(limits=sched._prefill_limits()) == (
        True,
        8,
        2,
        False,
    )
    batch, _ = sched.schedule()
    assert batch.total_tokens_num_prefill == 8


def test_probe_stops_once_the_budget_is_filled(seq_factory, monkeypatch):
    sched = _probe_sched()
    _cache_prefix(sched, seq_factory)
    for i in range(3):  # 16 uncached rows each; two fill the budget
        sched.add(seq_factory(_PREFIX + [600 + 16 * i + j for j in range(16)]))
    fits = _count_fits(sched, monkeypatch)
    # Scanning on would report the same; the stop saves the third fit.
    assert sched._local_prefill_pending_work(
        limits=sched._unreserved_prefill_limits
    ) == (
        True,
        32,
        2,
        False,
    )
    assert len(fits) == 2
    batch, _ = sched.schedule()
    assert batch.total_tokens_num_prefill == 32


def test_probe_stops_once_the_slots_are_used(seq_factory, monkeypatch):
    sched = _probe_sched(max_num_seqs=2)  # the decoding seed takes one slot
    _cache_prefix(sched, seq_factory)
    for i in range(3):
        sched.add(seq_factory(_PREFIX + [600 + 4 * i + j for j in range(4)]))
    fits = _count_fits(sched, monkeypatch)
    # Scanning on would report the same; the stop saves the other fits.
    assert sched._local_prefill_pending_work(limits=sched._prefill_limits()) == (
        True,
        4,
        1,
        False,
    )
    assert len(fits) == 1
    batch, _ = sched.schedule()
    assert batch.total_tokens_num_prefill == 4


class _LocalDelayer:
    """A local coalescer that releases prefill every tick."""

    is_local = True
    max_queue_ms = None
    ttft_max_ticks = 5
    rank_prefill_costs = ()

    def protects_decode(self, running_decode_batch):
        return False

    def should_allow_prefill(self, prefillable, pending_tokens, **kwargs):
        return PrefillDecision(allow=True, prefillable_ranks=1)


def test_probe_walks_past_a_seq_waiting_for_an_inflight_prefix():
    # A hybrid producer is prefilling a 200-token prompt; the consumer resends
    # it with 8 more tokens, so admission defers it until the producer's
    # prompt-end checkpoint. The probe must not count the consumer as fill.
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
    producer = stateful_seq(list(range(3, 203)))
    sched.add(producer)
    batch, _ = sched.schedule()
    _step(sched, batch, [])
    assert producer.is_partial_prefill
    consumer = stateful_seq(list(range(3, 203)) + list(range(900, 908)))
    behind = stateful_seq(list(range(5000, 5020)))
    sched.add(consumer)
    sched.add(behind)

    # Admission parks the consumer and admits the request behind it, and so
    # the probe counts: the producer's next chunk and the 12 rows behind.
    assert sched._local_prefill_pending_work(limits=sched._prefill_limits()) == (
        True,
        28,
        1,
        False,
    )
    assert sched._inflight_prefix_wait == {}  # the probe starts no deadline
    batch, _ = sched.schedule()
    assert batch.num_scheduled_tokens[0] == 16
    assert behind in sched.running
    assert consumer not in sched.running
    assert consumer.id in sched._inflight_prefix_wait


def test_a_request_waits_only_for_a_running_producer_short_of_its_anchor():
    """The producer's prompt-end checkpoint is worth waiting for while the
    producer runs and has not reached it."""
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
    producer = stateful_seq(list(range(3, 203)))
    sched.add(producer)
    batch, _ = sched.schedule()
    _step(sched, batch, [])
    consumer = stateful_seq(list(range(3, 203)) + list(range(900, 908)))
    assert sched._waits_for_inflight_prefix(consumer, 0)
    producer.status = SequenceStatus.FINISHED
    assert not sched._waits_for_inflight_prefix(consumer, 0)
    producer.status = SequenceStatus.RUNNING
    producer.num_cached_tokens = producer.checkpoint_end_pos
    assert not sched._waits_for_inflight_prefix(consumer, 0)


class _RampDelayer(PrefillDelayer):
    """A cross-DP delayer in its initial ramp that records what the scheduler
    reports each tick and holds prefill: a PrefillDelayer whose __init__ is
    not run, so the real `_ramp_full_chunk` reads what the scheduler passed."""

    is_local = False
    max_queue_ms = None
    rank_prefill_costs = ()
    prefill_ramp = True
    ramp_active = True
    target_fill = 0.5

    def __init__(self):
        self.reports = []

    def protects_decode(self, running_decode_batch):
        return False

    def should_allow_prefill(self, prefillable, pending_tokens, **kwargs):
        # The real delayer's full-chunk decision over what the scheduler passed.
        full = self.prefill_ramp and self._ramp_full_chunk(
            prefillable,
            kwargs["running_decode_batch"],
            kwargs["free_slots"],
            kwargs["probe"],
            kwargs["prefill_budget"],
        )
        self.reports.append(
            {
                "prefillable": prefillable,
                "pending_tokens": pending_tokens,
                "full_chunk": full,
                **kwargs,
            }
        )
        return PrefillDecision(allow=False, prefillable_ranks=int(prefillable))


class _ProtectingRampDelayer(_RampDelayer):
    """In its decode-protection window (the decode interval a ramp FIRE arms):
    the scheduler only checks prefill exists, as on main, and the ramp probes
    its fill itself."""

    def protects_decode(self, running_decode_batch):
        return True


class _LocalRampDelayer(_RampDelayer):
    """DP 1: the local coalescer probes the queue."""

    is_local = True
    ttft_max_ticks = 5


class TestInitialRampFullChunk:
    """The ramp's full chunk: a fresh request waits for a free seq slot, and
    admission's own probe of the resumable partials plus the waiting prompts
    that fit the free seq slots reaches target_fill (0.5) of the 64-token
    chunk, 32 tokens."""

    def _sched(self):
        return Scheduler(
            MockConfig(num_kvcache_blocks=100, max_model_len=128, max_num_seqs=4)
        )

    def _report(self, sched, delayer):
        sched.set_prefill_delayer(delayer)
        sched.schedule()
        return delayer.reports[-1]

    def _partial(self, sched, seq_factory, tokens):
        """A seq mid-chunked-prefill with ``tokens - 8`` tokens left."""
        part = seq_factory(list(range(100, 100 + tokens)))
        sched.add(part)
        sched.schedule()
        part.num_cached_tokens = 8
        part.is_partial_prefill = True
        sched._partial_prefill_count = 1
        return part

    def test_the_local_probe_sizes_fresh_work_after_the_partial_chunks(
        self, seq_factory
    ):
        """The local probe sizes waiting prompts in what the partial prefills
        leave of the budget, as Phase 2 admits them after Phase 1."""
        from atom.model_engine.scheduler import PrefillLimits

        sched = self._sched()
        self._partial(sched, seq_factory, 40)  # 32 rows left
        sched.add(seq_factory(list(range(10, 30))))  # 20 rows
        found = sched._probe_local_prefill_work(PrefillLimits(40))
        assert found[:3] == (True, 32, 0)

    def test_waiting_prompts_reach_target_fill(self, seq_factory):
        sched = self._sched()
        sched.add(seq_factory(list(range(10, 30))))
        sched.add(seq_factory(list(range(30, 50))))
        report = self._report(sched, _RampDelayer())
        assert report["full_chunk"] is True  # 20 + 20 >= 32
        assert report["admittable_requests"] == 2

    def test_fill_is_measured_against_this_steps_prefill_budget(self, seq_factory):
        """With mixed batching the decode reservation shrinks the step's
        prefill budget (`limits.tokens`); target_fill is a fraction of that,
        not of max_num_batched_tokens (64): 12 probed tokens fill half of a
        16-token budget but not half of 64."""
        d = PrefillDelayer(
            dp_size=1,
            cpu_group=None,
            max_num_batched_tokens=64,
            target_fill=0.5,
            prefill_decode_interval=2,
            prefill_ramp=True,
        )
        found = PrefillProbe(prefillable=True, tokens=12, fresh=1, budget_stopped=False)
        assert d._ramp_full_chunk(True, 1, 2, lambda: found, 16)
        assert not d._ramp_full_chunk(True, 1, 2, lambda: found, 64)

    def test_schedule_passes_the_decode_reserved_budget_to_the_ramp(self, seq_factory):
        """Through schedule() with mixed batching and four decodes: the ramp
        measures fill against the budget left after their reservation."""
        sched = Scheduler(
            MockConfig(
                enable_mixed_prefill_decode=True,
                max_num_batched_tokens=16,
                num_kvcache_blocks=100,
                kv_cache_block_size=4,
                max_num_seqs=8,
            )
        )
        decodes = [seq_factory(list(range(4 * i, 4 * i + 4))) for i in range(4)]
        for seq in decodes:
            sched.add(seq)
        sched.schedule()
        for seq in decodes:
            seq.num_cached_tokens = seq.num_prompt_tokens
            seq.append_token(99)
        sched.add(seq_factory(list(range(50, 57))))
        report = self._report(sched, _RampDelayer())
        # 7 tokens fill half of the 12 left, not half of 16.
        assert report["prefill_budget"] == 12
        assert report["full_chunk"] is True

    def test_the_ramps_probe_runs_on_the_decode_reserved_budget(self, seq_factory):
        """The probe the ramp calls sizes work against the same reserved budget
        as `prefill_budget`. Four decodes leave 12 of 16 tokens; a partial with
        12 tokens left fills them before the fresh 4-token request, so no fresh
        request is counted. On the unreserved 16 it would count the fresh one
        and report a full chunk."""
        sched = Scheduler(
            MockConfig(
                enable_mixed_prefill_decode=True,
                enable_chunked_prefill=True,
                max_num_batched_tokens=16,
                num_kvcache_blocks=100,
                kv_cache_block_size=4,
                max_num_seqs=8,
            )
        )
        decodes = [seq_factory(list(range(4 * i, 4 * i + 4))) for i in range(4)]
        for seq in decodes:
            sched.add(seq)
        sched.schedule()
        for seq in decodes:
            seq.num_cached_tokens = seq.num_prompt_tokens
            seq.append_token(99)
        self._partial(sched, seq_factory, 20)  # 12 tokens left
        sched.add(seq_factory(list(range(50, 54))))
        report = self._report(sched, _RampDelayer())
        assert report["prefill_budget"] == 12
        assert report["probe"]() == (True, 12, 0, False)
        assert report["full_chunk"] is False

    def test_waiting_prompts_short_of_target_fill(self, seq_factory):
        sched = self._sched()
        sched.add(seq_factory(list(range(10, 30))))
        assert self._report(sched, _RampDelayer())["full_chunk"] is False  # 20

    def test_partial_counts_toward_target_fill(self, seq_factory):
        sched = self._sched()
        self._partial(sched, seq_factory, 24)  # 16 tokens left, one slot
        sched.add(seq_factory(list(range(10, 30))))
        report = self._report(sched, _RampDelayer())
        assert report["full_chunk"] is True  # 16 + 20 >= 32
        assert report["admittable_requests"] == 2

    def test_a_budget_that_cannot_take_the_next_prompt_is_full(self, seq_factory):
        """Without chunked prefill whole prompts rarely pack to target_fill:
        40 tokens fit, the next 40 do not (24 left of 64). The rank still has
        more work than one batch, so it counts as full (40 < 0.9 * 64)."""
        sched = Scheduler(
            MockConfig(
                num_kvcache_blocks=100,
                max_model_len=128,
                max_num_seqs=4,
                enable_chunked_prefill=False,
            )
        )
        sched.add(seq_factory(list(range(10, 50))))
        sched.add(seq_factory(list(range(50, 90))))
        delayer = _RampDelayer()
        delayer.target_fill = 0.9
        assert self._report(sched, delayer)["full_chunk"] is True
        # One 40-token prompt alone fits and leaves the budget unfilled.
        sched = Scheduler(
            MockConfig(
                num_kvcache_blocks=100,
                max_model_len=128,
                max_num_seqs=4,
                enable_chunked_prefill=False,
            )
        )
        sched.add(seq_factory(list(range(10, 50))))
        delayer = _RampDelayer()
        delayer.target_fill = 0.9
        assert self._report(sched, delayer)["full_chunk"] is False

    def test_a_partial_alone_is_not_a_full_chunk(self, seq_factory):
        """One long prompt's remaining chunks fill a chunk every tick, but no
        request waits for a slot: the ramp is for empty slots, not for it."""
        sched = self._sched()
        self._partial(sched, seq_factory, 120)
        report = self._report(sched, _RampDelayer())
        assert report["prefillable"] and report["full_chunk"] is False

    def test_no_free_slot_skips_the_probe(self, seq_factory):
        """A partial filling the budget and a waiting head, but every seq slot
        taken: the ramp reports no full chunk without probing."""
        sched = self._sched()
        self._partial(sched, seq_factory, 120)
        sched.max_num_seqs = len(sched.running)
        sched.add(seq_factory(list(range(10, 30))))
        with mock.patch.object(
            sched,
            "_local_prefill_pending_work",
            side_effect=AssertionError("no probe without a free slot"),
        ):
            report = self._report(sched, _RampDelayer())
        assert report["prefillable"] and report["full_chunk"] is False

    def test_the_scheduler_hands_the_delayer_its_probe_slots_and_kv_reader(
        self, seq_factory
    ):
        """The delayer decides the ramp; the scheduler passes its free seq
        slots, admission's own probe and its KV reader."""
        sched = self._sched()
        sched.add(seq_factory(list(range(10, 30))))
        report = self._report(sched, _RampDelayer())
        assert report["free_slots"] == sched.max_num_seqs - len(sched.running)
        found = sched._prefill_probe(sched._prefill_limits(), None)
        assert report["probe"]() == found
        reader = report["read_kv_usage"]
        assert reader.__self__ is sched and reader.__func__ is Scheduler._kv_usage

    def test_a_partial_filling_the_budget_ahead_of_a_waiting_request(self, seq_factory):
        """A long prompt's partial fills the budget before the probe reaches
        the waiting request: no fresh request is counted, so no full chunk."""
        sched = self._sched()
        self._partial(sched, seq_factory, 120)
        sched.add(seq_factory(list(range(10, 14))))
        report = self._report(sched, _RampDelayer())
        assert report["probe"]() == (True, 64, 0, False)
        assert report["full_chunk"] is False

    def test_protection_window_passes_mains_kv_and_the_reader(self, seq_factory):
        """Inside the protection window the scheduler passes 0 as on main, and
        the KV reader the delayer's active ramp uses there."""
        sched = self._sched()
        self._partial(sched, seq_factory, 40)  # holds KV blocks
        sched.add(seq_factory(list(range(10, 30))))
        assert sched._kv_usage() > 0
        report = self._report(sched, _ProtectingRampDelayer())
        assert report["kv_usage"] == 0.0
        reader = report["read_kv_usage"]
        assert reader.__self__ is sched and reader.__func__ is Scheduler._kv_usage

    def _unchunked(self):
        return Scheduler(
            MockConfig(
                num_kvcache_blocks=100,
                max_model_len=128,
                max_num_seqs=4,
                enable_chunked_prefill=False,
            )
        )

    def test_each_probe_starts_its_ramp_counts_afresh(self, seq_factory):
        sched = self._unchunked()
        sched.add(seq_factory(list(range(10, 50))))
        second = seq_factory(list(range(50, 90)))
        sched.add(second)
        found = sched._prefill_probe(sched._prefill_limits(), None)
        assert found.budget_stopped and found.fresh == 1
        sched.waiting.remove(second)
        found = sched._prefill_probe(sched._prefill_limits(), None)
        assert not found.budget_stopped and found.fresh == 1

    @pytest.mark.parametrize("stop", ["kv_refusal", "inflight_prefix", "replay"])
    def test_a_stop_other_than_the_budget_is_not_fill(self, seq_factory, stop):
        """Only the budget refusing the next request marks a full chunk; a KV
        refusal, an in-flight prefix (where admission waits) or a replay wait
        do not."""
        sched = self._unchunked()
        sched.add(seq_factory(list(range(10, 50))))
        sched.add(seq_factory(list(range(50, 90))))
        if stop == "kv_refusal":
            patch = mock.patch.object(
                sched.block_manager, "can_allocate_memoized", return_value=-1
            )
        elif stop == "inflight_prefix":
            sched._local_prefill_coalescing = True
            patch = mock.patch.object(
                sched, "_waits_for_inflight_prefix", return_value=True
            )
        else:
            patch = mock.patch.object(sched, "_waits_below_resume", return_value=True)
        with patch:
            found = sched._prefill_probe(sched._prefill_limits(), None)
        assert not found.budget_stopped and found.fresh == 0

    def test_dp_counts_past_an_in_flight_prefix_as_admission_does(self, seq_factory):
        """On DP>1 admission does not wait for an in-flight prefix (only the
        local coalescer does), so the probe counts that request."""
        sched = self._sched()
        sched.add(seq_factory(list(range(10, 30))))
        sched.add(seq_factory(list(range(30, 50))))
        with mock.patch.object(sched, "_waits_for_inflight_prefix", return_value=True):
            report = self._report(sched, _RampDelayer())
        assert report["full_chunk"] is True  # 20 + 20 >= 32

    @pytest.mark.parametrize("cost_balance", [False, True])
    def test_a_checkpoint_held_partial_is_not_fill(self, seq_factory, cost_balance):
        """Admission skips a held partial this tick, so the probe does too,
        with or without the DP cost estimate."""
        sched = self._sched()
        sched.cost_balance = cost_balance
        part = self._partial(sched, seq_factory, 120)
        sched._checkpoint_holds[part.id] = object()
        sched.add(seq_factory(list(range(10, 30))))
        assert self._report(sched, _RampDelayer())["full_chunk"] is False  # 20

    def test_parked_remote_kv_reserves_no_slot_without_a_connector(self, seq_factory):
        """With 3 of the 4 slots parked for remote-KV loads, a server with no
        connector still admits both fresh prompts (only a connector's match
        parks a load), so admission's probe counts both."""
        sched = self._sched()
        sched.add(seq_factory(list(range(10, 30))))
        sched.add(seq_factory(list(range(30, 50))))
        sched._num_parked_remote_kv = 3
        report = self._report(sched, _RampDelayer())
        assert report["full_chunk"] is True  # 20 + 20 >= 32

    def test_default_dp_scans_the_backlog_once(self, seq_factory):
        sched = self._sched()
        for start in (10, 30, 50):
            sched.add(seq_factory(list(range(start, start + 20))))
        with mock.patch.object(
            sched, "_waiting_new_token_count", wraps=sched._waiting_new_token_count
        ) as waiting_scan:
            report = self._report(sched, _RampDelayer())
        assert waiting_scan.call_count == 1
        assert report["pending_tokens"] == 60  # the coalescer's backlog
        assert report["full_chunk"] is True

    def _cached_head(self, sched, seq_factory):
        """A 20-token prompt whose first 16 tokens hit the prefix cache, ahead
        of a 20-token miss: 24 tokens to prefill, short of the 32-token fill,
        though the un-probed upper bound reads 40."""
        hit = seq_factory(list(range(10, 30)))
        sched.add(hit)
        sched.add(seq_factory(list(range(30, 50))))
        probe = sched.block_manager.can_allocate_memoized
        hit_blocks = 16 // sched.block_manager.hash_block_size
        return mock.patch.object(
            sched.block_manager,
            "can_allocate_memoized",
            side_effect=lambda seq, **kw: (
                hit_blocks if seq is hit else probe(seq, **kw)
            ),
        )

    def test_cached_prefix_is_not_a_full_chunk(self, seq_factory):
        sched = self._sched()
        with self._cached_head(sched, seq_factory):
            report = self._report(sched, _RampDelayer())
        assert report["full_chunk"] is False
        assert report["pending_tokens"] == 40  # the coalescer keeps its bound

    def test_protection_window_keeps_mains_existence_check(self, seq_factory):
        sched = self._sched()
        with self._cached_head(sched, seq_factory):
            report = self._report(sched, _ProtectingRampDelayer())
        assert report["prefillable"] is True and report["full_chunk"] is False
        sched = self._sched()
        sched.add(seq_factory(list(range(10, 30))))
        sched.add(seq_factory(list(range(30, 50))))
        report = self._report(sched, _ProtectingRampDelayer())
        assert report["prefillable"] is True and report["full_chunk"] is True

    def test_local_coalescer_and_the_ramp_count_alike(self, seq_factory):
        """DP 1 with decode: the coalescer's pending tokens and the ramp's
        probe count the same cached-prefix work."""
        sched = self._sched()
        sched.add(seq_factory(list(range(100, 108))))
        sched.schedule()  # now decoding: the coalescer probes the queue
        with self._cached_head(sched, seq_factory):
            report = self._report(sched, _LocalRampDelayer())
            assert report["pending_tokens"] == 24 == report["probe"]().tokens
        assert report["full_chunk"] is False

    @pytest.mark.parametrize("delayer", ["local_no_decode", "ramp_off"])
    def test_no_probe_where_the_ramp_cannot_fire(self, seq_factory, delayer):
        """A local delayer with no decode fires anyway; a delayer out of its
        ramp ignores the flag: neither pays for the probe."""
        sched = self._sched()
        sched.add(seq_factory(list(range(10, 30))))
        sched.add(seq_factory(list(range(30, 50))))
        d = _LocalRampDelayer() if delayer == "local_no_decode" else _RampDelayer()
        d.ramp_active = delayer != "ramp_off"
        with mock.patch.object(
            sched,
            "_local_prefill_pending_work",
            side_effect=AssertionError("no probe"),
        ):
            assert self._report(sched, d)["full_chunk"] is False


def test_delayer_gets_the_partial_count(seq_factory):
    # waiting_requests counts every resumable partial; the delayer also gets
    # how many of them there are (prefill_admit_policy adaptive's backlog
    # flag subtracts them all), next to the has_partial flag
    sched = Scheduler(
        MockConfig(num_kvcache_blocks=100, max_model_len=128, max_num_seqs=4)
    )
    parts = [seq_factory(list(range(100 + 50 * i, 120 + 50 * i))) for i in range(2)]
    for part in parts:
        sched.add(part)
    sched.schedule()
    assert all(part in sched.running for part in parts)
    for part in parts:
        part.num_cached_tokens = 8
        part.is_partial_prefill = True
    sched._partial_prefill_count = 2
    sched.add(seq_factory(list(range(10, 30))))
    delayer = _RampDelayer()
    sched.set_prefill_delayer(delayer)
    sched.schedule()
    report = delayer.reports[-1]
    assert report["partial_requests"] == 2
    assert report["waiting_requests"] == 3
    assert report["has_partial"] is True


class TestInitialRampWithTheDelayer:
    """The real delayer (DP 1, decode interval 2) and the real scheduler, with
    the engine's prefill report, from startup."""

    def _pair(self, ramp, **config):
        sched = Scheduler(
            MockConfig(
                **{
                    "num_kvcache_blocks": 200,
                    "max_model_len": 512,
                    "max_num_seqs": 4,
                    **config,
                }
            )
        )
        delayer = PrefillDelayer(
            dp_size=1,
            cpu_group=None,
            max_num_batched_tokens=sched.max_num_batched_tokens,
            target_fill=0.5,
            prefill_decode_interval=2,
            prefill_ramp=ramp,
        )
        sched.set_prefill_delayer(delayer)
        return sched, delayer

    def _run(self, sched, ticks):
        """Each tick's prefilled tokens (0 for a decode), reporting a prefill
        forward to the delayer as `EngineCore` does."""
        kinds = []
        for _ in range(ticks):
            batch, seqs = sched.schedule()
            kinds.append(batch.total_tokens_num_prefill)
            if batch.total_seqs_num_prefill:
                sched.prefill_delayer.notify_prefill_executed(
                    batch.total_tokens_num_prefill
                )
            _step(sched, batch, list(seqs))
        return kinds

    def _decoding(self, sched, seq_factory, start):
        seq = seq_factory(
            list(range(start, start + 8)), sampling_params=SamplingParams(max_tokens=64)
        )
        sched.add(seq)
        return seq

    @pytest.mark.parametrize("ramp", [True, False])
    def test_the_ramp_fills_empty_slots_back_to_back(self, seq_factory, ramp):
        """A burst at startup: three 32-token prompts, each a full chunk while a
        slot is free. The first tick (no decode yet) prefills two; the ramp
        prefills the third on the next tick, where the interval would hold."""
        sched, delayer = self._pair(ramp)
        for start in (100, 140, 180):
            sched.add(seq_factory(list(range(start, start + 32))))
        kinds = self._run(sched, 2)
        assert kinds[0] == 64
        assert kinds[1] == (32 if ramp else 0)
        assert delayer._stat_fire_ramp == int(ramp)

    def test_one_probe_a_tick_while_the_ramp_runs(self, seq_factory, monkeypatch):
        """DP 1 with decode running, outside the protection window: the
        coalescer's probe also answers the ramp, one probe a tick."""
        sched, delayer = self._pair(True)
        self._decoding(sched, seq_factory, 10)
        self._run(sched, 1)
        sched.add(seq_factory(list(range(100, 132))))
        # Past the decode interval the first prefill armed.
        delayer._decode_interval_remaining = 0
        delayer._prefill_only_since_last_decision = False
        probe = mock.Mock(wraps=sched._probe_local_prefill_work)
        monkeypatch.setattr(sched, "_probe_local_prefill_work", probe)
        assert self._run(sched, 1) == [32]
        assert delayer._stat_fire_ramp == 1 and probe.call_count == 1

    def test_a_long_prompt_alone_lets_decode_run(self, seq_factory):
        """A short prompt and a 256-token one at startup. The ramp admits the
        waiting long prompt's first chunk; then only its partial is left. It
        fills a chunk every tick, but no request waits for a slot, so the ramp
        ends and the interval lets the short request decode."""
        sched, delayer = self._pair(True)
        self._decoding(sched, seq_factory, 10)
        sched.add(seq_factory(list(range(100, 356))))
        kinds = self._run(sched, 3)
        assert kinds == [8, 64, 0]
        assert not delayer.ramp_active and delayer._stat_fire_ramp == 1

    def test_a_long_prompt_ahead_of_a_queued_request_does_not_ramp(self, seq_factory):
        """At startup, with the ramp armed: a short request (decoding after
        the first tick), a 640-token prompt (ten 64-token chunks) and a 4-token
        request queued behind it. The ramp admits the long prompt's first chunk
        (a fresh request into a free slot); from then on its partial fills
        each chunk before the probe reaches the queued request, no fresh
        request is counted, and the ramp ends: chunks alternate with decode as
        with the ramp off, instead of running back to back."""
        runs, fires = {}, {}
        for ramp in (True, False):
            sched, delayer = self._pair(
                ramp, num_kvcache_blocks=400, max_model_len=1024
            )
            self._decoding(sched, seq_factory, 10)
            sched.add(seq_factory(list(range(100, 740))))
            sched.add(seq_factory(list(range(800, 804))))
            runs[ramp] = self._run(sched, 14)
            fires[ramp] = delayer._stat_fire_ramp
        on = runs[True]
        assert fires == {True: 1, False: 0}
        assert not any(a and b for a, b in itertools.pairwise(on[1:]))
        assert on.count(0) >= runs[False].count(0) - 1


class TestOldestWaitingPrefillAge:
    """TTFT SLA guard signal: age (ms) of the oldest ADMITTABLE waiting prefill,
    skipping the same non-admittable seqs as _can_admit_head_prefill."""

    def _sched(self):
        return Scheduler(
            MockConfig(
                num_kvcache_blocks=100,
                kv_cache_block_size=4,
                max_num_batched_tokens=1000,
                max_model_len=64,
                enable_chunked_prefill=True,
            )
        )

    def test_zero_when_empty(self):
        sched = self._sched()
        sched.waiting = deque()
        assert sched._oldest_waiting_prefill_age_ms() == 0.0

    def test_uses_oldest_arrival(self, seq_factory):
        sched = self._sched()
        new = seq_factory(list(range(8)))
        old = seq_factory(list(range(8)))
        sched.waiting = deque([new, old])
        with mock.patch("atom.model_engine.scheduler.time.time", return_value=1000.0):
            new.arrive_time = 999.0  # 1s ago
            old.arrive_time = 997.5  # 2.5s ago → oldest
            assert sched._oldest_waiting_prefill_age_ms() == 2500.0

    def test_skips_remote_kv(self, seq_factory):
        sched = self._sched()
        admittable = seq_factory(list(range(8)))
        remote = seq_factory(list(range(8)))
        remote.status = SequenceStatus.WAITING_FOR_REMOTE_KVS
        sched.waiting = deque([admittable, remote])
        with mock.patch("atom.model_engine.scheduler.time.time", return_value=1000.0):
            admittable.arrive_time = 999.0  # 1s
            remote.arrive_time = 990.0  # 10s but skipped (remote-KV)
            assert sched._oldest_waiting_prefill_age_ms() == 1000.0


# ── long_prefill_token_threshold ──────────────────────────────────────────


class TestLongPrefillTokenThreshold:
    """Per-request cap on prefill tokens per step (vLLM parity)."""

    def test_disabled_by_default(self, seq_factory):
        """threshold=0 → no per-request cap, only max_num_batched_tokens applies."""
        sched = Scheduler(
            MockConfig(
                num_kvcache_blocks=100,
                kv_cache_block_size=4,
                max_num_batched_tokens=1000,
                enable_chunked_prefill=True,
            )
        )
        sched.add(seq_factory(list(range(20))))
        batch, _ = sched.schedule()
        assert list(batch.num_scheduled_tokens) == [20]

    def test_caps_single_long_request(self, seq_factory):
        """A 20-token prompt with threshold=8 → first step does 8 tokens."""
        sched = Scheduler(
            MockConfig(
                num_kvcache_blocks=100,
                kv_cache_block_size=4,
                max_num_batched_tokens=1000,
                long_prefill_token_threshold=8,
                enable_chunked_prefill=True,
            )
        )
        sched.add(seq_factory(list(range(20))))
        batch, _ = sched.schedule()
        assert list(batch.num_scheduled_tokens) == [8]

    def test_short_request_unaffected(self, seq_factory):
        """Prompt shorter than threshold → full prefill in one step."""
        sched = Scheduler(
            MockConfig(
                num_kvcache_blocks=100,
                kv_cache_block_size=4,
                max_num_batched_tokens=1000,
                long_prefill_token_threshold=16,
                enable_chunked_prefill=True,
            )
        )
        sched.add(seq_factory([1, 2, 3, 4, 5]))
        batch, _ = sched.schedule()
        assert list(batch.num_scheduled_tokens) == [5]

    def test_applied_per_request_not_batch(self, seq_factory):
        """Two long prompts each capped at 8 → batch carries 16 tokens."""
        sched = Scheduler(
            MockConfig(
                num_kvcache_blocks=100,
                kv_cache_block_size=4,
                max_num_batched_tokens=1000,
                long_prefill_token_threshold=8,
                enable_chunked_prefill=True,
            )
        )
        sched.add(seq_factory(list(range(20))))
        sched.add(seq_factory(list(range(20, 40))))
        batch, _ = sched.schedule()
        assert list(batch.num_scheduled_tokens) == [8, 8]
        assert batch.total_tokens_num_prefill == 16

    def test_min_with_budget_remaining(self, seq_factory):
        """budget < threshold → chunk is bounded by budget, not threshold."""
        sched = Scheduler(
            MockConfig(
                num_kvcache_blocks=400,
                kv_cache_block_size=4,
                max_model_len=1024,
                max_num_batched_tokens=192,
                long_prefill_token_threshold=128,
                enable_chunked_prefill=True,
            )
        )
        sched.add(seq_factory(list(range(320))))  # capped at the threshold, 128
        sched.add(seq_factory(list(range(400, 720))))  # budget left = 64
        batch, _ = sched.schedule()
        assert list(batch.num_scheduled_tokens) == [128, 64]

    def test_ignored_when_chunked_prefill_disabled(self, seq_factory):
        """No chunked prefill → threshold is a no-op (full prompt or reject)."""
        sched = Scheduler(
            MockConfig(
                num_kvcache_blocks=100,
                kv_cache_block_size=4,
                max_num_batched_tokens=1000,
                long_prefill_token_threshold=8,
                enable_chunked_prefill=False,
            )
        )
        sched.add(seq_factory(list(range(20))))
        batch, _ = sched.schedule()
        # Full 20-token prompt scheduled in one shot, threshold ignored.
        assert list(batch.num_scheduled_tokens) == [20]

    def test_partial_prefill_resume_capped(self, seq_factory):
        """Phase-1 resume of a partial-prefill seq is also capped by threshold."""
        sched = Scheduler(
            MockConfig(
                num_kvcache_blocks=100,
                kv_cache_block_size=4,
                max_num_batched_tokens=8,  # forces chunking on the 20-tok prompt
                long_prefill_token_threshold=8,
                enable_chunked_prefill=True,
            )
        )
        seq = seq_factory(list(range(20)))
        sched.add(seq)

        # Step 1: new request, capped at 8.
        batch1, _ = sched.schedule()
        assert list(batch1.num_scheduled_tokens) == [8]
        # Simulate postprocess marking it partial (would normally happen after
        # forward returns and num_cached_tokens < num_prompt_tokens).
        seq.num_cached_tokens = 8
        seq.is_partial_prefill = True
        sched._partial_prefill_count += 1

        # Step 2: partial-prefill resume, also capped at 8 (not 12 remaining).
        batch2, _ = sched.schedule()
        assert list(batch2.num_scheduled_tokens) == [8]


# ── mixed prefill+decode (decode-first budget reservation) ──────────────────


class TestMixedDecodeFirst:
    """Decode reservation, mixed row layout and per-chunk bookkeeping."""

    def _mixed_sched(self, **kw):
        cfg = {
            "enable_mixed_prefill_decode": True,
            "enable_chunked_prefill": True,
            "max_num_batched_tokens": 8,
            "num_kvcache_blocks": 100,
            "kv_cache_block_size": 4,
            "max_num_seqs": 8,
        }
        cfg.update(kw)
        return Scheduler(MockConfig(**cfg))

    @pytest.mark.parametrize("mixed", [False, True])
    def test_mixed_batch_layout_prefill_first(self, seq_factory, mixed):
        sched = self._mixed_sched(enable_mixed_prefill_decode=mixed)
        p, d = self._arm_mixed(sched, seq_factory)
        batch, _ = sched.schedule()
        assert batch.is_mixed is mixed
        assert batch.req_ids == ([p.id, d.id] if mixed else [p.id])
        assert batch.total_seqs_num_prefill == 1
        assert (
            batch.total_seqs_num_decode == batch.total_tokens_num_decode == int(mixed)
        )

    @pytest.mark.parametrize("prefix_cache", [False, True])
    def test_new_prefill_cannot_spend_existing_decodes_last_page(
        self, seq_factory, prefix_cache
    ):
        sched = self._mixed_sched(
            num_kvcache_blocks=3, enable_prefix_caching=prefix_cache
        )
        old = seq_factory([1, 2, 3, 4])
        sched.add(old)
        sched.schedule()
        old.num_cached_tokens = old.num_prompt_tokens
        old.append_token(5)
        new = seq_factory(list(range(20, 28)))  # needs the two remaining pages
        sched.add(new)
        batch, _ = sched.schedule()
        assert batch.req_ids == [old.id]
        assert batch.total_seqs_num_decode == 1
        assert old in sched.running and new in sched.waiting
        assert len(old.block_table) == 2
        assert not new.block_table

    def _arm_mixed(self, sched, seq_factory):
        """Everything up to (but NOT including) the mixed schedule() call.

        Split out so a spy can cover only the step under test: the setup step
        below is itself a prefill schedule and calls the same bookkeeping.
        """
        d = seq_factory([1, 2, 3, 4])
        sched.add(d)
        sched.schedule()
        d.num_cached_tokens = d.num_prompt_tokens
        d.append_token(5)
        p = seq_factory([10, 11, 12, 13, 14, 15, 16, 17])
        sched.add(p)
        return p, d

    def _mixed_batch(self, sched, seq_factory):
        p, d = self._arm_mixed(sched, seq_factory)
        batch, _ = sched.schedule()
        assert batch.is_mixed, "harness failed to build a mixed batch"
        return batch, p, d

    @pytest.mark.parametrize("readable", [False, True])
    def test_plan_midstep_runs_for_readable_prefill_rows(self, seq_factory, readable):
        """Mixed rows keep the cache-capability gate and plan only prefills."""
        sched = self._mixed_sched()
        p, _d = self._arm_mixed(sched, seq_factory)
        with (
            mock.patch.object(
                type(sched.block_manager),
                "plans_midstep",
                new_callable=mock.PropertyMock,
                return_value=readable,
            ),
            mock.patch.object(
                sched.block_manager,
                "plan_midstep",
                wraps=sched.block_manager.plan_midstep,
            ) as spy,
        ):
            batch, _ = sched.schedule()
        assert batch.is_mixed, "harness failed to build a mixed batch"
        assert spy.call_count == int(readable) * batch.total_seqs_num_prefill, (
            f"plan_midstep called {spy.call_count}x for "
            f"{batch.total_seqs_num_prefill} prefill row(s)"
        )
        # The prefill row, not the decode one.
        if readable:
            assert spy.call_args[0][0] is p

    def test_is_final_chunk_is_set_and_row_aligned(self, seq_factory):
        sched = self._mixed_sched()
        batch, _p, _d = self._mixed_batch(sched, seq_factory)
        assert batch.is_final_chunk is not None, (
            "is_final_chunk left None on a mixed batch; produces_output() "
            "reads None as True"
        )
        assert len(batch.is_final_chunk) == len(batch.req_ids), (
            "is_final_chunk must have one entry per ROW -- "
            "_record_kv_cache_ready zips it against req_ids with strict=True"
        )
        # This prompt is 8 tokens against a budget of 8 minus 1 reserved for
        # decode, so the prefill row is a MIDDLE chunk.
        assert batch.is_final_chunk[0] is False
        # Decode rows are not prompt chunks.
        assert batch.is_final_chunk[-1] is False

    @pytest.mark.parametrize("mixed", [False, True])
    @pytest.mark.parametrize("readable", [False, True])
    def test_a_pure_prefill_batch_is_settled_with_either_flag(
        self, seq_factory, mixed, readable
    ):
        """Both flag states settle final markers and honor cache readability."""
        sched = self._mixed_sched(enable_mixed_prefill_decode=mixed)
        p = seq_factory([10, 11, 12, 13])
        sched.add(p)
        with (
            mock.patch.object(
                type(sched.block_manager),
                "plans_midstep",
                new_callable=mock.PropertyMock,
                return_value=readable,
            ),
            mock.patch.object(
                sched.block_manager,
                "plan_midstep",
                wraps=sched.block_manager.plan_midstep,
            ) as spy,
        ):
            batch, _ = sched.schedule()
        assert batch.total_seqs_num_decode == 0, "expected a pure-prefill batch"
        assert spy.call_count == int(readable)
        assert batch.is_final_chunk == [True]

    @pytest.mark.parametrize("cut", [0, 1])
    def test_batch_snapshots_midstep_destinations_before_advancing(
        self, monkeypatch, seq_factory, cut
    ):
        sched = self._mixed_sched()
        p, d = self._arm_mixed(sched, seq_factory)
        sched.advance_on_schedule = True
        sched.drafter_needs_next_token = True
        decode_cached = d.num_cached_tokens
        planned = []

        def plan(seq, start, end, **kwargs):
            planned.append((seq.id, start, end))
            seq.has_per_req_cache = True
            seq.state_slots = [41]
            seq.midstep_reservations = [(42, end - cut, 0)]
            return end - cut

        monkeypatch.setattr(
            type(sched.block_manager), "plans_midstep", property(lambda _: True)
        )
        monkeypatch.setattr(sched.block_manager, "plan_midstep", plan)
        batch, _ = sched.schedule()
        assert batch.is_mixed
        assert batch.req_ids == [p.id, d.id]
        assert planned == [(p.id, 0, 7)]
        end = 7 - cut
        assert batch.state_save_all == [[(42, end)]]
        assert batch.num_scheduled_tokens.tolist() == [end, 1]
        assert batch.total_tokens_num_prefill == end
        assert batch.total_tokens_num == end + 1
        assert batch.num_cached_tokens == [0, decode_cached]
        assert batch.scheduled_tokens[:end].tolist() == list(range(10, 10 + end))
        assert batch.is_final_chunk == [False, False]
        assert batch.next_token_ids == [10 + end, -1]
        assert p.num_cached_tokens == end and p.is_partial_prefill
        assert d.num_cached_tokens == decode_cached and not d.is_partial_prefill

    def _finish_prefill(self, sched, batch):
        sched.postprocess(
            list(sched.running),
            ScheduledBatchOutput(
                req_ids=[],
                token_ids=[],
                num_rejected=None,
                num_bonus=None,
                draft_token_ids=None,
            ),
            batch=batch,
        )

    @pytest.mark.parametrize("prefix_cache", [False, True])
    def test_final_prefills_do_not_reserve_decode_pages_in_the_same_step(
        self, seq_factory, prefix_cache
    ):
        sched = self._mixed_sched(
            max_num_seqs=4, num_kvcache_blocks=2, enable_prefix_caching=prefix_cache
        )
        first = seq_factory([1, 2, 3, 4])
        second = seq_factory([5, 6, 7, 8])
        sched.add(first)
        sched.add(second)
        batch, _ = sched.schedule()
        assert batch.req_ids == [first.id, second.id]
        assert batch.total_seqs_num_prefill == 2
        assert batch.total_tokens_num == 8
        assert not batch.is_mixed

    def test_previous_final_prefill_still_reserves_first_decode(self, seq_factory):
        sched = self._mixed_sched(max_num_seqs=4)
        old = seq_factory([1, 2, 3, 4])
        sched.add(old)
        sched.schedule()
        old.num_cached_tokens = old.num_prompt_tokens
        old.append_token(5)
        assert old.type == SequenceType.PREFILL
        assert sched._prefill_limits().tokens == 7

    def test_partial_prefill_probe_uses_the_scheduled_budget(
        self, seq_factory, monkeypatch
    ):
        sched = self._mixed_sched(max_num_seqs=4)
        decode = seq_factory([1, 2, 3, 4])
        sched.add(decode)
        sched.schedule()
        decode.num_cached_tokens = decode.num_prompt_tokens
        decode.append_token(5)
        prompt = seq_factory(list(range(20, 52)))
        sched.add(prompt)
        first, _ = sched.schedule()
        self._finish_prefill(sched, first)
        assert first.is_mixed and prompt.is_partial_prefill
        preview = mock.Mock(wraps=sched._preview_prefill_chunk)
        monkeypatch.setattr(sched, "_preview_prefill_chunk", preview)
        found = sched._probe_local_prefill_work(limits=sched._prefill_limits())
        assert found == (True, 7, 0, False)
        offered = preview.call_args.args[-1]
        batch, _ = sched.schedule()
        assert offered == batch.total_tokens_num_prefill == 7

    @pytest.mark.parametrize("mixed", [False, True])
    def test_connector_metadata_follows_midstep_settlement(
        self, seq_factory, monkeypatch, mixed
    ):
        sched = self._mixed_sched(max_num_seqs=4, enable_mixed_prefill_decode=mixed)
        prompt = seq_factory(list(range(20)))
        sched.add(prompt)
        first, _ = sched.schedule()
        self._finish_prefill(sched, first)
        events = []
        # A resumed partial prefill needs no connector admission query.
        sched.kv_connector = SimpleNamespace(
            is_offload=False,
            is_producer=False,
            build_connector_meta=lambda: events.append("connector"),
            take_aborted_waiting=list,
        )
        monkeypatch.setattr(sched, "_publish_state_loads", lambda: None)
        monkeypatch.setattr(sched, "_publish_state_stores", lambda: None)
        monkeypatch.setattr(sched, "_note_connector_scheduled_tokens", lambda *a: None)
        plan = sched.block_manager.plan_midstep

        def record_plan(*args, **kwargs):
            events.append("midstep")
            return plan(*args, **kwargs)

        monkeypatch.setattr(
            type(sched.block_manager), "plans_midstep", property(lambda _: True)
        )
        monkeypatch.setattr(sched.block_manager, "plan_midstep", record_plan)
        batch, _ = sched.schedule()
        assert events == ["midstep", "connector"]
        assert batch.is_final_chunk == [False]


# ── prefix caching ────────────────────────────────────────────────────────


class TestPrefixCaching:
    """Verify that prefix cache hits correctly reduce scheduled token counts."""

    def _make_prefix_scheduler(self):
        return Scheduler(
            MockConfig(
                enable_prefix_caching=True,
                kv_cache_block_size=4,
                num_kvcache_blocks=20,
                max_num_seqs=4,
                max_num_batched_tokens=256,
            )
        )

    def test_generated_blocks_feed_the_next_turn(self, seq_factory):
        """Multi-turn reuse: turn 2's prompt is turn 1's prompt plus its answer.

        Exercises the postprocess call site, where the committed KV length is
        the only thing separating a finalized block from one the next step may
        still rewrite.
        """
        sched = Scheduler(
            MockConfig(
                enable_prefix_caching=True,
                kv_cache_block_size=4,
                num_kvcache_blocks=40,
                max_num_seqs=4,
                max_num_batched_tokens=256,
                max_model_len=64,
            )
        )
        prompt = [1, 3, 4, 5, 6, 7, 8, 9]  # 2 whole blocks
        seq1 = seq_factory(prompt, sampling_params=SamplingParams(max_tokens=64))
        sched.add(seq1)
        batch, _ = sched.schedule()  # prefill

        generated = list(range(100, 112))  # 3 more blocks
        for token in generated:
            sched.postprocess(
                list(sched.running),
                ScheduledBatchOutput(
                    req_ids=[seq1.id],
                    token_ids=[(token,)],
                    num_rejected=None,
                    num_bonus=None,
                    draft_token_ids=None,
                ),
                batch=batch,
            )
            batch, _ = sched.schedule()  # next decode step

        assert list(seq1.token_ids) == prompt + generated
        # 20 tokens on the seq, but token 20 was sampled this step and no
        # forward has written its KV — the block it closes stays unhashed until
        # the next step consumes it.
        assert seq1.num_hashed_tokens == 16

        sched.postprocess(
            list(sched.running),
            ScheduledBatchOutput(
                req_ids=[seq1.id],
                token_ids=[(112,)],
                num_rejected=None,
                num_bonus=None,
                draft_token_ids=None,
            ),
            batch=batch,
        )
        assert seq1.num_hashed_tokens == 20

        followup = seq_factory(prompt + generated)
        sched.add(followup)
        batch2, _ = sched.schedule()
        # 20 tokens, 5 blocks; the last is never reused so 16 tokens are cached
        # and only the final block's 4 tokens get forwarded.
        assert batch2.total_tokens_num_prefill == 4

    def test_deferred_output_hashes_up_to_the_committed_length(self, seq_factory):
        """The same KV line, reached from the other side of the output lag.

        Deferred output patches sampled ids one step late and appends its
        placeholder after hashing, so the committed length it hands over
        already excludes the token still in flight. Subtracting one there —
        correct for undeferred output, see the test above — would leave every
        generated block a step behind for the whole run.
        """
        sched = Scheduler(
            MockConfig(
                enable_prefix_caching=True,
                kv_cache_block_size=4,
                num_kvcache_blocks=40,
                max_num_seqs=4,
                max_num_batched_tokens=256,
                max_model_len=64,
            )
        )
        prompt = [1, 3, 4, 5, 6, 7, 8, 9]  # 2 whole blocks
        seq1 = seq_factory(prompt, sampling_params=SamplingParams(max_tokens=64))
        sched.add(seq1)
        batch, _ = sched.schedule()  # prefill

        def step(token_ids):
            nonlocal batch
            sched.postprocess(
                list(sched.running),
                ScheduledBatchOutput(
                    req_ids=[seq1.id] if token_ids else [],
                    token_ids=[token_ids] if token_ids else [],
                    num_rejected=np.zeros(1, dtype=np.int32),
                    num_bonus=np.zeros(1, dtype=np.int32),
                    draft_token_ids=None,
                    is_deferred_out=True,
                ),
                batch=batch,
            )
            batch, _ = sched.schedule()

        # The prefill step returns nothing; its sampled token surfaces next.
        step(())
        for token in range(100, 108):
            step((token,))

        # Every id that surfaced was sampled by a forward that has since run
        # again, so all eight are backed by KV: 16 tokens, 4 whole blocks. A
        # blanket subtract-one would stop at 12 and stay a block behind.
        assert seq1.num_hashed_tokens == 16

    def test_prefix_cache_reduces_token_count(self, seq_factory):
        """After a first request populates the cache, a second request sharing
        the same prefix should only schedule the non-cached tokens."""
        sched = self._make_prefix_scheduler()

        # First request: [1,2,3,4, 5,6,7,8, 9] — 3 blocks, first 2 full
        seq1 = seq_factory([1, 2, 3, 4, 5, 6, 7, 8, 9])
        sched.add(seq1)
        batch1, _ = sched.schedule()
        assert batch1.total_tokens_num_prefill == 9  # no cache, all tokens

        # Complete seq1 so its blocks are freed (but hashes remain).
        # `batch=batch1` is required for postprocess to call hash_blocks().
        seq1.append_token(2)  # EOS
        sched.postprocess(
            list(sched.running),
            ScheduledBatchOutput(
                req_ids=[seq1.id],
                token_ids=[(2,)],
                num_rejected=None,
                num_bonus=None,
                draft_token_ids=None,
            ),
            batch=batch1,
        )

        # Second request shares the same prefix, differs in last block
        # [1,2,3,4, 5,6,7,8, 10,11] — first 2 blocks (8 tokens) should be cached
        seq2 = seq_factory([1, 2, 3, 4, 5, 6, 7, 8, 10, 11])
        sched.add(seq2)
        batch2, _ = sched.schedule()

        # With the fix: only 2 new tokens (10, 11) should be scheduled
        # Without the fix: all 10 tokens would be scheduled (the bug)
        assert batch2.total_tokens_num_prefill == 2
        assert batch2.num_scheduled_tokens == [2]
        assert seq2.num_cached_tokens == 8

    def test_prefix_cache_scheduled_tokens_content(self, seq_factory):
        """Verify that scheduled_tokens only contains the non-cached suffix."""
        sched = self._make_prefix_scheduler()

        seq1 = seq_factory([1, 2, 3, 4, 5, 6, 7, 8, 9])
        sched.add(seq1)
        batch1, _ = sched.schedule()

        seq1.append_token(2)  # EOS
        sched.postprocess(
            list(sched.running),
            ScheduledBatchOutput(
                req_ids=[seq1.id],
                token_ids=[(2,)],
                num_rejected=None,
                num_bonus=None,
                draft_token_ids=None,
            ),
            batch=batch1,
        )

        seq2 = seq_factory([1, 2, 3, 4, 5, 6, 7, 8, 10, 11])
        sched.add(seq2)
        batch2, _ = sched.schedule()

        # scheduled_tokens should be the last num_new_tokens of token_ids
        import numpy as np

        np.testing.assert_array_equal(batch2.scheduled_tokens, [10, 11])

    def test_no_prefix_cache_full_tokens_scheduled(self, seq_factory):
        """Without prefix caching, all tokens should be scheduled."""
        sched = Scheduler(
            MockConfig(
                enable_prefix_caching=False,
                kv_cache_block_size=4,
                num_kvcache_blocks=20,
            )
        )

        seq1 = seq_factory([1, 2, 3, 4, 5, 6, 7, 8, 9])
        sched.add(seq1)
        sched.schedule()

        seq1.append_token(2)  # EOS
        sched.postprocess(
            list(sched.running),
            ScheduledBatchOutput(
                req_ids=[seq1.id],
                token_ids=[(2,)],
                num_rejected=None,
                num_bonus=None,
                draft_token_ids=None,
            ),
        )

        seq2 = seq_factory([1, 2, 3, 4, 5, 6, 7, 8, 10, 11])
        sched.add(seq2)
        batch2, _ = sched.schedule()

        # No prefix caching → all 10 tokens are scheduled
        assert batch2.total_tokens_num_prefill == 10
        assert seq2.num_cached_tokens == 0


# ── preempt ────────────────────────────────────────────────────────────────


class TestPreempt:
    def test_preempt(self, scheduler, seq_factory):
        seq = seq_factory([1, 2, 3, 4])
        scheduler.add(seq)
        scheduler.schedule()
        scheduler.preempt(seq)
        assert seq.status == SequenceStatus.WAITING
        assert len(seq.block_table) == 0

    def test_preempt_releases_stalled_save_before_freeing_blocks(
        self, scheduler, seq_factory
    ):
        """A stall-escaped save is preemptable, and the free runs no
        `request_finished`; the connector must be told to drop its save tracker
        at the free, and told BEFORE the blocks are deallocated so its save loop
        can never race in and read them."""
        seq = seq_factory([1, 2, 3, 4])
        scheduler.add(seq)
        scheduler.schedule()
        events: list[str] = []
        block_table_at_release: list = []

        class _Connector(_ConnectorStub):
            def should_defer_free(self, s):
                return False  # stall-escaped -> preemptable

            def release_stalled_save(self, s):
                events.append("release")
                block_table_at_release[:] = list(s.block_table)

        scheduler.kv_connector = _Connector()
        original_deallocate = scheduler.block_manager.deallocate

        def _recording_deallocate(s):
            events.append("deallocate")
            return original_deallocate(s)

        scheduler.block_manager.deallocate = _recording_deallocate

        assert scheduler.preempt(seq) is True
        # Released, and released first -- the blocks were still held then.
        assert events == ["release", "deallocate"]
        assert block_table_at_release  # non-empty at the moment of release
        assert seq.status == SequenceStatus.WAITING
        assert len(seq.block_table) == 0


class TestNextDecodeCompletionSteps:
    """Steps until a running decode reaches max_tokens, the delayer's
    `next_completion_steps`: partial prefills excluded, drafts accepted."""

    def test_none_without_decode(self, scheduler, seq_factory):
        partial = seq_factory(list(range(8)))
        partial.is_partial_prefill = True
        scheduler.running = deque([partial])
        assert scheduler._next_decode_completion_steps() is None

    def test_fewest_tokens_left_in_steps(self, scheduler, seq_factory):
        near = seq_factory(
            list(range(8)), sampling_params=SamplingParams(max_tokens=10)
        )
        for t in range(3):
            near.append_token(t)  # 7 left
        far = seq_factory(list(range(8)), sampling_params=SamplingParams(max_tokens=50))
        scheduler.running = deque([far, near])
        assert scheduler._next_decode_completion_steps() == 7
        scheduler.mtp_k = 3  # up to 4 tokens a step
        scheduler.use_spec = True
        assert scheduler._next_decode_completion_steps() == 2
        # not speculating: a token a step
        scheduler.use_spec = False
        scheduler.mtp_k = 0  # __init__ clears the effective width with use_spec
        assert scheduler._next_decode_completion_steps() == 7


def _spec_config(mtp_k):
    """Stand-in for SpeculativeConfig, carrying the two members the scheduler
    reads: the draft width and whether the drafter consumes the target's token
    stream."""
    return SimpleNamespace(
        num_speculative_tokens=mtp_k,
        use_dspark=lambda: False,
    )


class TestProducerPreemptability:
    """A P/D producer must not make its own running requests unpreemptable.

    `_is_preemptable` negates `should_defer_free`, the predicate that now
    carries the send's claim. Claiming at alloc instead of at
    `request_finished` would pin every running request on a prefill node.
    """

    def test_preemptable_until_the_send_is_published(self, scheduler, seq_factory):
        seq = seq_factory([1, 2, 3, 4])
        scheduler.add(seq)
        scheduler.schedule()
        published: set[str] = set()
        scheduler.kv_connector = _ConnectorNamespace(
            is_producer=True,
            # Claim only once the peer has the addresses, as the real ones do.
            request_finished=lambda s: published.add(str(s.id)),
            should_defer_free=lambda s: str(s.id) in published,
        )

        assert scheduler._is_preemptable(seq) is True
        scheduler.kv_connector.request_finished(seq)
        assert scheduler._is_preemptable(seq) is False

        published.clear()
        assert scheduler._preempt_one_running(seq) is True
        assert seq.status == SequenceStatus.WAITING


class TestPreemptStripsExactlyThePlaceholders:
    """`preempt()` and `postprocess()` have to agree on the placeholder width.

    postprocess appends `mtp_k + is_deferred_out - num_rejected` trailing
    `eos_token_id` slots and records the count on the sequence. preempt has to
    delete that many and no more. Leave one behind and it stops being a
    placeholder: the recompute prefills a context ending in `<|endoftext|>`, so
    the model starts a new document and the placeholder is also handed back as
    generated output. Delete one too many and a real token goes with it, along
    with its logprob.
    """

    def _sched(self, mtp_k):
        return Scheduler(
            MockConfig(
                num_kvcache_blocks=64,
                kv_cache_block_size=4,
                max_model_len=256,
                max_num_batched_tokens=256,
                speculative_config=_spec_config(mtp_k) if mtp_k else None,
            )
        )

    @staticmethod
    def _deferred_prefill_output():
        """A deferred-output forward whose sampled token is still in flight: no
        row for the sequence, so postprocess only appends placeholders."""
        return ScheduledBatchOutput(
            req_ids=[],
            token_ids=[],
            num_rejected=None,
            num_bonus=None,
            draft_token_ids=None,
            is_deferred_out=True,
        )

    @pytest.mark.parametrize("mtp_k", [0, 1, 3])
    def test_no_placeholder_survives_into_the_recompute(self, mtp_k, seq_factory):
        """`is_deferred_out` is `pipeline_parallel_size == 1`, so a TP-only
        engine -- the normal MTP deployment -- carries `mtp_k + 1`
        placeholders. A `mtp_k`-wide strip leaves exactly one EOS."""
        sched = self._sched(mtp_k)
        prompt = [5, 6, 7, 8]
        seq = seq_factory(prompt)
        sched.add(seq)
        sched.schedule()
        sched.postprocess(list(sched.running), self._deferred_prefill_output())

        assert seq.num_placeholder_tokens == mtp_k + 1
        assert list(seq.token_ids) == prompt + [sched.eos_token_id] * (mtp_k + 1)

        assert sched.preempt(seq) is True

        assert sched.eos_token_id not in list(seq.token_ids)
        assert list(seq.token_ids) == prompt
        assert list(seq.output_tokens) == []
        assert seq.num_tokens == seq.num_prompt_tokens
        assert seq.num_completion_tokens == 0
        assert seq.num_placeholder_tokens == 0

    @pytest.mark.parametrize("num_rejected", [0, 1, 2, 3])
    def test_rejected_drafts_narrow_the_strip(self, num_rejected, seq_factory):
        """postprocess appends *fewer* placeholders as more drafts are
        rejected. Re-deriving the width as `mtp_k + num_rejected` moves it the
        other way, so the strip eats `2 * num_rejected - 1` real tokens."""
        mtp_k = 3
        sched = self._sched(mtp_k)
        prompt = [5, 6, 7, 8]
        seq = seq_factory(prompt)
        sched.add(seq)
        sched.schedule()
        real = [41, 42, 43]
        for token in real:
            seq.append_token(token)
        # What a verify step leaves behind: this many of the seq's drafts did
        # not survive, so the placeholder run appends a narrower block.
        seq.num_rejected = num_rejected
        sched.postprocess(list(sched.running), self._deferred_prefill_output())

        appended = mtp_k + 1 - num_rejected
        assert seq.num_placeholder_tokens == appended
        assert list(seq.token_ids) == prompt + real + [sched.eos_token_id] * appended

        assert sched.preempt(seq) is True

        assert list(seq.token_ids) == prompt + real
        assert list(seq.output_tokens) == real
        assert seq.num_tokens == len(prompt) + len(real)
        assert seq.num_completion_tokens == len(real)

    def test_strip_is_bounded_by_what_is_there(self, seq_factory):
        """A truncating stop moves `num_tokens` back over the placeholders
        without shortening the arrays. An unbounded `del token_ids[-strip:]`
        then clears the whole list and drives the completion count negative."""
        sched = self._sched(mtp_k=3)
        prompt = [5, 6, 7, 8]
        seq = seq_factory(prompt)
        sched.add(seq)
        sched.schedule()
        sched.postprocess(list(sched.running), self._deferred_prefill_output())
        # Wider than the sequence has to give, in either direction.
        seq.num_placeholder_tokens = seq.num_tokens + 10

        assert sched.preempt(seq) is True

        assert list(seq.token_ids) == prompt
        assert seq.num_tokens == seq.num_prompt_tokens
        assert seq.num_completion_tokens == 0

    @staticmethod
    def _verify_output(seq_id, tokens, num_rejected, mtp_k):
        """A step that actually verified drafts.

        The row is what the other cases in this class do not have. Without one,
        postprocess skips the in-place overwrite entirely and only appends, so
        the two widths coincide and nothing here is under test.

        `num_new + num_rejected == drafts + 1` is a law of the verify step -- the
        model is given one anchor plus `drafts` drafts and hands back the
        accepted prefix plus one -- so a pair that breaks it describes a step no
        engine runs.
        """
        return ScheduledBatchOutput(
            req_ids=[seq_id],
            token_ids=[tuple(tokens)],
            num_rejected=np.array([num_rejected], dtype=np.int32),
            num_bonus=np.array([0], dtype=np.int32),
            draft_token_ids=np.array([[900 + i for i in range(mtp_k)]], dtype=np.int32),
            is_deferred_out=True,
        )

    @staticmethod
    def _trailing_eos(seq, eos):
        tokens = list(seq.token_ids)
        count = 0
        while count < len(tokens) and tokens[-1 - count] == eos:
            count += 1
        return count

    @pytest.mark.parametrize(
        "mtp_k,accepted", [(1, 0), (1, 1), (2, 0), (2, 2), (3, 0), (3, 1), (3, 3)]
    )
    def test_a_verify_step_widens_the_run_and_the_strip_follows(
        self, mtp_k, accepted, seq_factory
    ):
        """The overwrite consumes only part of the window it is given.

        The window is `num_placeholder + mtp_k` wide on a verify step, and the
        step hands back `mtp_k - num_rejected + 1` tokens for it, so
        `mtp_k + num_rejected` slots of it are still `eos_token_id` when the run
        for the NEXT step is appended behind them. The trailing run settles at
        `2 * mtp_k + 1`, whatever the acceptance rate, and the width recorded for
        `preempt` used to name only the appended part of it -- leaving that many
        EOS in the recomputed context, which is the fault this class is about.
        """
        sched = self._sched(mtp_k)
        prompt = [5, 6, 7, 8]
        seq = seq_factory(prompt)
        sched.add(seq)
        sched.schedule()
        sched.postprocess(list(sched.running), self._deferred_prefill_output())

        # Three steps, so the tail reaches its steady state rather than the
        # narrower run the prefill step alone leaves.
        real = []
        for step in range(3):
            sched.schedule()
            rows = [200 + 10 * step + i for i in range(accepted + 1)]
            real += rows
            sched.postprocess(
                list(sched.running),
                self._verify_output(seq.id, rows, mtp_k - accepted, mtp_k),
            )

        eos = sched.eos_token_id
        assert self._trailing_eos(seq, eos) == 2 * mtp_k + 1
        assert seq.num_placeholder_tokens == 2 * mtp_k + 1

        assert sched.preempt(seq) is True

        assert eos not in list(seq.token_ids)
        assert list(seq.token_ids) == prompt + real
        assert list(seq.output_tokens) == real
        assert seq.num_completion_tokens == len(real)

    def test_transferred_drafts_are_stripped_but_t0_is_kept(self, seq_factory):
        """The P/D first-decode path appends the remote's T0 -- a real
        generated token -- followed by its drafts, which are placeholders in
        the same sense. A remote that sent fewer than `mtp_k` drafts has the
        verify window padded out with `eos_token_id`, so the recorded width is
        the whole window: the padding is a placeholder too, and leaving it
        behind would put an EOS in the recomputed context."""
        mtp_k = 3
        sched = self._sched(mtp_k)
        prompt = [5, 6, 7, 8]
        seq = seq_factory(prompt)
        sched.add(seq)
        sched.schedule()
        t0, drafts = 77, [101, 102]  # fewer drafts than mtp_k
        seq.kv_transfer_params = {"first_token_id": t0, "draft_token_ids": drafts}
        sched._schedule_first_decode_after_remote_kv(seq)

        assert seq.num_placeholder_tokens == mtp_k
        assert sched.eos_token_id in list(seq.token_ids)[-mtp_k:]

        assert sched.preempt(seq) is True

        assert list(seq.token_ids) == prompt + [t0]
        assert seq.num_completion_tokens == 1


# ── postprocess ────────────────────────────────────────────────────────────


class _DSparkSpecConfig:
    """The two fields Scheduler reads off speculative_config, DSpark-shaped."""

    def __init__(self, num_speculative_tokens: int):
        self.num_speculative_tokens = num_speculative_tokens

    def use_dspark(self) -> bool:
        return True


class _EagleSpecConfig:
    """Same surface, serial MTP / EAGLE: the drafter reads the successor."""

    def __init__(self, num_speculative_tokens: int):
        self.num_speculative_tokens = num_speculative_tokens
        self.method = "eagle"

    def use_dspark(self) -> bool:
        return False


class TestPostprocess:
    def _prefill(self, scheduler, seq):
        scheduler.add(seq)
        scheduler.schedule()
        return seq

    def _output(self, seq_id, tokens):
        return ScheduledBatchOutput(
            req_ids=[seq_id],
            token_ids=[tuple(tokens)],
            num_rejected=None,
            num_bonus=None,
            draft_token_ids=None,
        )

    def test_appends_token(self, scheduler, seq_factory):
        seq = self._prefill(scheduler, seq_factory([1, 2, 3, 4]))
        finished = scheduler.postprocess(
            list(scheduler.running), self._output(seq.id, [10])
        )
        assert 10 in seq.token_ids
        assert finished == []

    def test_generation_counted_from_committed_not_scheduled(self, seq_factory):
        """Throughput's generation count comes from postprocess (the tokens
        actually committed), not from schedule()'s scheduled draft count —
        aligning with vLLM's `len(output.new_token_ids)`."""
        sched = Scheduler(MockConfig(enable_log_stats=True))
        sp = SamplingParams(ignore_eos=True, max_tokens=100)
        seq = seq_factory([1, 2, 3, 4], sampling_params=sp)
        sched.add(seq)
        sched.schedule()
        # schedule() does not feed generation tokens anymore.
        assert sched.engine_stats.num_generation_tokens == 0
        # Two committed tokens this step → generation count bumps by exactly 2.
        sched.postprocess(list(sched.running), self._output(seq.id, [10, 11]))
        assert sched.engine_stats.num_generation_tokens == 2

    def test_generation_excludes_tokens_dropped_past_eos(self, seq_factory):
        """Counted from what the client receives, not from the forward output.

        The sampler does not inspect EOS, so on a spec-decode step it can emit
        accepted drafts after it; postprocess trims them off `new_tokens`
        before they reach RequestOutput. Counting the untrimmed output made the
        status line claim tokens nobody was sent, and disagree with the
        `total_generation_tokens` the same call derives from the trimmed length.
        """
        sched = Scheduler(MockConfig(enable_log_stats=True))
        seq = seq_factory([1, 2, 3, 4])
        sched.add(seq)
        sched.schedule()
        # EOS (2) lands second, so the trailing 99 never reaches the client.
        finished = sched.postprocess(
            list(sched.running), self._output(seq.id, [10, 2, 99])
        )
        assert len(finished) == 1 and finished[0].leave_reason == "eos"
        assert (
            sched.engine_stats.num_generation_tokens == 2
        ), "the post-EOS token must not be counted"

    @staticmethod
    def _sched_with_kv_role(kv_config):
        """Scheduler carrying a kv_transfer_config, without standing up a real
        connector (Mooncake's needs a distributed config and open ports)."""
        cfg = MockConfig(
            speculative_config=_DSparkSpecConfig(3), kv_transfer_config=kv_config
        )
        with mock.patch(
            "atom.utils.forward_context.get_kvconnector", return_value=None
        ):
            return Scheduler(cfg)

    def test_a_pd_producer_does_not_speculate(self):
        """The producer hands off after T0 and never proposes, so speculation
        must be off: with it on, postprocess pads mtp_k placeholders that hold
        num_tokens short of max_tokens and the handoff never fires."""
        for kv_config in (
            {"kv_connector": "mooncake", "kv_role": "kv_producer"},
            {
                "kv_connector": "multi",
                "connectors": [
                    {"kv_connector": "lmcache_offload", "kv_role": "offload"},
                    {"kv_connector": "mooncake", "kv_role": "kv_producer"},
                ],
            },
        ):
            sched = self._sched_with_kv_role(kv_config)
            assert sched.use_spec is False
            assert sched.mtp_k == 0
            # DSpark does not read the successor, so the producer stays off it.
            assert sched.drafter_needs_next_token is False

    def test_an_eagle_producer_still_records_the_successor(self, seq_factory):
        """Verification stays off; the successor token does not.

        `use_spec` sizes the decode window. EAGLE's middle-chunk draft KV and
        the DP alignment anchor both read `next_token_ids`, which is a
        property of the drafter and has to survive on a producer.
        """
        cfg = MockConfig(
            speculative_config=_EagleSpecConfig(3),
            kv_transfer_config={
                "kv_connector": "mooncake",
                "kv_role": "kv_producer",
            },
            max_num_batched_tokens=6,
            num_kvcache_blocks=100,
            kv_cache_block_size=4,
            enable_chunked_prefill=True,
        )
        with mock.patch(
            "atom.utils.forward_context.get_kvconnector", return_value=None
        ):
            sched = Scheduler(cfg)
        assert sched.use_spec is False
        assert sched.mtp_k == 0
        assert sched.drafter_needs_next_token is True

        seq = seq_factory(list(range(10)))
        sched.add(seq)
        batch, _ = sched.schedule()
        assert batch.total_tokens_num_prefill == 6
        assert batch.next_token_ids == [6]

    def test_a_pd_consumer_still_speculates(self):
        sched = self._sched_with_kv_role(
            {"kv_connector": "mooncake", "kv_role": "kv_consumer"}
        )
        assert sched.use_spec is True
        assert sched.mtp_k == 3

    def test_absent_drafts_leave_spec_token_ids_empty(self, seq_factory):
        """A P/D producer runs with mtp_k set but never calls propose(): it
        disables deferred output so the consumer consumes T0 once, and the
        runner only drafts on the deferred path. postprocess used to index the
        resulting None and take the prefill engine down on the first request."""
        sched = Scheduler(MockConfig(speculative_config=_DSparkSpecConfig(3)))
        assert sched.mtp_k == 3
        seq = self._prefill(sched, seq_factory([1, 2, 3, 4]))

        # What the runner emits with propose() skipped: counts are still real
        # zero-filled arrays, only the drafts are absent.
        sched.postprocess(
            list(sched.running),
            ScheduledBatchOutput(
                req_ids=[seq.id],
                token_ids=[(10,)],
                num_rejected=np.zeros(1, dtype=np.int32),
                num_bonus=np.zeros(1, dtype=np.int32),
                draft_token_ids=None,
            ),
        )

        assert list(seq.spec_token_ids) == []

    def test_eos_finishes(self, scheduler, seq_factory):
        seq = self._prefill(scheduler, seq_factory([1, 2, 3, 4]))
        finished = scheduler.postprocess(
            list(scheduler.running), self._output(seq.id, [2])
        )
        assert len(finished) == 1
        assert finished[0].leave_reason == "eos"
        assert finished[0].status == SequenceStatus.FINISHED

    def test_ignore_eos(self, scheduler, seq_factory):
        sp = SamplingParams(ignore_eos=True, max_tokens=100)
        seq = self._prefill(scheduler, seq_factory([1, 2, 3, 4], sampling_params=sp))
        finished = scheduler.postprocess(
            list(scheduler.running), self._output(seq.id, [2])
        )
        assert finished == []

    def test_max_tokens(self, scheduler, seq_factory):
        sp = SamplingParams(max_tokens=2, ignore_eos=True)
        seq = self._prefill(scheduler, seq_factory([1, 2, 3, 4], sampling_params=sp))
        scheduler.postprocess(list(scheduler.running), self._output(seq.id, [10]))
        finished = scheduler.postprocess(
            list(scheduler.running), self._output(seq.id, [11])
        )
        assert len(finished) == 1
        assert finished[0].leave_reason == "max_tokens"

    def test_stop_token_ids(self, seq_factory):
        sched = Scheduler(MockConfig(stop_token_ids=[99]))
        seq = seq_factory([1, 2, 3, 4])
        sched.add(seq)
        sched.schedule()
        finished = sched.postprocess(
            list(sched.running),
            ScheduledBatchOutput(
                req_ids=[seq.id],
                token_ids=[(99,)],
                num_rejected=None,
                num_bonus=None,
                draft_token_ids=None,
            ),
        )
        assert len(finished) == 1
        assert "stop_99" in finished[0].leave_reason

    def test_stop_token_sequences(self, scheduler, seq_factory):
        seq = self._prefill(
            scheduler, seq_factory([1, 2, 3, 4], stop_token_sequences=[[10, 11]])
        )
        scheduler.postprocess(list(scheduler.running), self._output(seq.id, [10]))
        finished = scheduler.postprocess(
            list(scheduler.running), self._output(seq.id, [11])
        )
        assert len(finished) == 1
        assert finished[0].leave_reason == "stop_sequence"

    def test_finished_removed_from_running(self, scheduler, seq_factory):
        seq = self._prefill(scheduler, seq_factory([1, 2, 3, 4]))
        scheduler.postprocess(list(scheduler.running), self._output(seq.id, [2]))
        assert scheduler.get_request_counts() == (0, 0)

    @pytest.mark.parametrize("pp_size", [1, 4])
    def test_producer_retains_blocks_until_send_finishes(self, seq_factory, pp_size):
        # The claim lives on the connector, not on a producer branch here: the
        # scheduler only asks `should_defer_free` and retires via `send_finished`.
        sched = Scheduler(MockConfig(pipeline_parallel_size=pp_size))
        seq = self._prefill(sched, seq_factory([1, 2, 3, 4]))
        pending_send: set[str] = set()
        sched.kv_connector = _ConnectorNamespace(
            is_producer=True,
            request_finished=lambda s: pending_send.add(str(s.id)),
            should_defer_free=lambda s: str(s.id) in pending_send,
            send_finished=lambda rid: pending_send.discard(str(rid)),
        )
        sched.postprocess([seq], self._output(seq.id, [2]))

        assert seq.block_table
        assert not sched.is_finished()
        sched._update_from_kv_xfer_finished(
            KVConnectorOutput(finished_sending={seq.id})
        )
        assert not seq.block_table
        assert sched.is_finished()

    def test_per_request_state_without_capability_keeps_whole_request_deferred(
        self, seq_factory
    ):
        sched = Scheduler(
            MockConfig(
                pool_entries={"state": 2},
                pool_entries_per_req={"state": 1},
            )
        )
        seq = self._prefill(
            sched,
            seq_factory([1, 2, 3, 4], has_per_req_cache=True),
        )
        pending: set[str] = set()
        sched.kv_connector = _ConnectorNamespace(
            request_finished=lambda s: pending.add(str(s.id)),
            should_defer_free=lambda s: str(s.id) in pending,
            protected_block_ids=lambda _s: frozenset(),
        )

        sched.postprocess([seq], self._output(seq.id, [sched.eos_token_id]))

        assert sched.deferred_free_blocks[seq.id] is seq
        assert seq.block_table
        assert seq.state_slot >= 0

    @pytest.mark.parametrize("pp_size", [1, 4])
    @pytest.mark.parametrize("streaming", [False, True])
    @pytest.mark.parametrize(
        "tokens,max_tokens,stop_sequences",
        [
            ([7], 100, []),
            ([2, 7], 100, []),
            ([7, 8], 1, []),
            ([7, 8], 100, [[7]]),
            ([9, 8], 100, []),
        ],
        ids=["abort", "eos", "max_tokens", "stop_sequence", "stop_token"],
    )
    def test_an_aborted_producer_request_gets_its_blocks_back(
        self,
        seq_factory,
        pp_size,
        streaming,
        tokens,
        max_tokens,
        stop_sequences,
    ):
        """The claim is conditional on `leave_reason`, so it must be set first.

        A backend declines to claim an abort because an abort never sends and
        nothing would ever retire the claim. That guard only works if
        `postprocess` has assigned `seq.leave_reason` by the time it calls
        `request_finished` -- it used to assign it afterwards, so every aborted
        request on a producer node was claimed and then parked forever.
        """
        sched = Scheduler(
            MockConfig(pipeline_parallel_size=pp_size, stop_token_ids=[9])
        )
        seq = self._prefill(
            sched,
            seq_factory(
                [1, 2, 3, 4],
                sampling_params=SamplingParams(max_tokens=max_tokens),
                stop_token_sequences=stop_sequences,
            ),
        )
        pending_send: set[str] = set()
        seen_reasons: list = []

        def _finish(s):
            seen_reasons.append(getattr(s, "leave_reason", None))
            if getattr(s, "leave_reason", None) != "aborted":
                pending_send.add(str(s.id))

        sched.kv_connector = _ConnectorNamespace(
            is_producer=True,
            request_finished=_finish,
            should_defer_free=lambda s: str(s.id) in pending_send,
            send_finished=lambda rid: pending_send.discard(str(rid)),
        )
        seq.status = SequenceStatus.ABORTED

        stream = mock.Mock() if streaming else None
        finished = sched.postprocess([seq], self._output(seq.id, tokens), stream)

        assert finished == [seq]
        assert seen_reasons == ["aborted"], "exactly once, with the reason settled"
        assert not pending_send
        assert not seq.block_table
        assert not sched.deferred_free_blocks
        assert sched.is_finished()
        # Cancellation now finishes before consuming sampled output; the
        # engine delivers the terminal sequence through its output queue.
        assert seq.num_tokens == seq.num_prompt_tokens
        if streaming:
            stream.put_nowait.assert_not_called()

    def test_an_abort_retires_a_claim_the_backend_took_anyway(self, seq_factory):
        """The scheduler does not depend on every backend re-deriving the guard.

        Whether a send will be issued is the scheduler's knowledge; a backend
        that claims unconditionally must not be able to strand the blocks.
        """
        sched = Scheduler(MockConfig())
        seq = self._prefill(sched, seq_factory([1, 2, 3, 4]))
        pending_send: set[str] = set()
        sched.kv_connector = _ConnectorNamespace(
            is_producer=True,
            request_finished=lambda s: pending_send.add(str(s.id)),
            should_defer_free=lambda s: str(s.id) in pending_send,
            send_finished=lambda rid: pending_send.discard(str(rid)),
        )
        seq.status = SequenceStatus.ABORTED

        sched.postprocess([seq], self._output(seq.id, [7]), mock.Mock())

        assert not pending_send, "the scheduler retired the claim itself"
        assert not seq.block_table
        assert not sched.deferred_free_blocks

    def test_the_release_tells_the_connector_its_blocks_are_back(self, seq_factory):
        """`source_blocks_released`, not a second `request_finished`.

        The offload schedulers key their save tracker on the *blocks*, so they
        can only drop it at the release -- and the release must not re-arm the
        P/D send claim that `request_finished` takes.
        """
        sched = Scheduler(MockConfig())
        seq = self._prefill(sched, seq_factory([1, 2, 3, 4]))
        saving = {str(seq.id)}
        finished: list = []
        released: list = []
        sched.kv_connector = _ConnectorNamespace(
            is_producer=False,
            request_finished=finished.append,
            should_defer_free=lambda s: str(s.id) in saving,
            source_blocks_released=released.append,
        )

        sched.postprocess([seq], self._output(seq.id, [2]), mock.Mock())
        assert finished == [seq] and released == []
        assert seq.id in sched.deferred_free_blocks

        saving.clear()
        sched._maybe_release_deferred(seq)

        assert released == [seq], "the terminal the deferred path never reached"
        assert finished == [seq], "and not by finishing the request a second time"
        assert not seq.block_table

    def test_producer_without_a_send_claim_frees_immediately(self, seq_factory):
        # No claim -> nothing defers it. The old producer branch parked it
        # anyway, waiting for a send that was never issued.
        sched = Scheduler(MockConfig())
        seq = self._prefill(sched, seq_factory([1, 2, 3, 4]))
        sched.kv_connector = _ConnectorNamespace(
            is_producer=True, should_defer_free=lambda s: False
        )
        sched.postprocess([seq], self._output(seq.id, [2]))

        assert not seq.block_table
        assert not sched.deferred_free_blocks
        assert sched.is_finished()


# ── chunked-prefill finality ───────────────────────────────────────────────


class TestChunkedPrefillFinality:
    """A prefill ends at the admitted length, not at the prompt boundary.

    A sequence re-admitted after `preempt` has to recompute prompt *plus*
    every token it had already generated, so `num_cached_tokens >=
    num_prompt_tokens` is the normal state of one of its middle chunks. Ending
    the prefill there leaves the rest of the context with no KV, and the
    sequence then decodes against blocks still holding whatever the previous
    owner wrote into them.
    """

    PROMPT = tuple(range(10, 18))  # 8 tokens
    GENERATED = tuple(range(100, 112))  # 12 more to recompute -> 20 admitted

    def _sched(self, max_num_batched_tokens=16):
        return Scheduler(
            MockConfig(
                num_kvcache_blocks=64,
                kv_cache_block_size=4,
                max_model_len=256,
                max_num_batched_tokens=max_num_batched_tokens,
                max_num_seqs=4,
            )
        )

    def _readmitted(self, sched, seq_factory):
        """A sequence as `preempt` leaves it: back in `waiting`, owing a
        prefill over prompt + everything it had generated."""
        seq = seq_factory(self.PROMPT)
        for token in self.GENERATED:
            seq.append_token(token)
        assert seq.num_tokens > seq.num_prompt_tokens
        sched.add(seq)
        return seq

    @staticmethod
    def _output(seq_id, tokens):
        return ScheduledBatchOutput(
            req_ids=[seq_id],
            token_ids=[tuple(tokens)],
            num_rejected=None,
            num_bonus=None,
            draft_token_ids=None,
        )

    def _batch(self, seq, chunk, cached, is_final):
        return ScheduledBatch(
            seqs={seq.id: seq},
            num_scheduled_tokens=[chunk],
            total_tokens_num=chunk,
            total_tokens_num_prefill=chunk,
            total_seqs_num=1,
            total_seqs_num_prefill=1,
            num_cached_tokens=[cached],
            is_final_chunk=is_final,
        )

    def test_schedule_measures_finality_against_the_admitted_length(self, seq_factory):
        """The 337-token recompute split into 256 + 81 was declared complete
        after the first chunk, because `256 >= 128` held against the prompt."""
        sched = self._sched()
        seq = self._readmitted(sched, seq_factory)

        batch, _ = sched.schedule()
        first = int(batch.num_scheduled_tokens[0])

        assert first < seq.num_tokens
        assert first >= seq.num_prompt_tokens, "the interesting case: past the prompt"
        assert batch.is_final_chunk == [False]
        # A batch of middle chunks yields no token for the head to consume.
        assert batch.produces_output() is False

        sched.postprocess(list(sched.running), self._output(seq.id, [99]), batch=batch)
        batch2, _ = sched.schedule()

        assert int(batch2.num_scheduled_tokens[0]) == seq.num_tokens - first
        assert batch2.is_final_chunk == [True]

    def test_postprocess_takes_finality_from_the_batch(self, seq_factory):
        """`num_cached_tokens < num_prompt_tokens` is not a usable predicate
        here: it calls this middle chunk final, and by the time postprocess
        runs `num_tokens` may have grown by the sampled token, so neither
        length is a valid bound."""
        sched = self._sched()
        seq = self._readmitted(sched, seq_factory)
        chunk = 16
        batch, _ = sched.schedule()
        assert int(batch.num_scheduled_tokens[0]) == chunk

        sched.postprocess(list(sched.running), self._output(seq.id, [99]), batch=batch)

        assert seq.num_cached_tokens == chunk
        assert seq.num_cached_tokens >= seq.num_prompt_tokens  # the length trap
        assert seq.is_partial_prefill is True
        assert sched._partial_prefill_count == 1
        # A middle chunk's sampled token is not real output.
        assert 99 not in list(seq.token_ids)

    def test_postprocess_clears_partial_on_the_final_chunk(self, seq_factory):
        sched = self._sched()
        seq = self._readmitted(sched, seq_factory)
        sched.schedule()  # first chunk: 16 of the 20 admitted tokens
        seq.num_cached_tokens = 16
        seq.is_partial_prefill = True
        sched._partial_prefill_count = 1
        batch = self._batch(seq, chunk=4, cached=16, is_final=[True])

        sched.postprocess(list(sched.running), self._output(seq.id, [99]), batch=batch)

        assert seq.num_cached_tokens == 20
        assert seq.is_partial_prefill is False
        assert sched._partial_prefill_count == 0

    def test_postprocess_falls_back_to_lengths_without_the_field(self, seq_factory):
        """The fallback is for callers that hand a batch without the field; the
        scheduler itself always sets it."""
        sched = self._sched()
        seq = self._readmitted(sched, seq_factory)
        sched.schedule()
        seq.num_cached_tokens = 0
        batch = self._batch(seq, chunk=4, cached=0, is_final=None)
        assert batch.is_final_chunk is None

        sched.postprocess(list(sched.running), self._output(seq.id, [99]), batch=batch)

        # 4 < 8 prompt tokens, so the length comparison still says partial.
        assert seq.is_partial_prefill is True


# ── offload-resume admission ───────────────────────────────────────────────


class TestOffloadResumeAdmission:
    """An offload resume is sized by what it owes, not by its prompt.

    A sequence re-admitted after `preempt` has to recompute prompt *plus* the
    tokens it had already generated, and `_mark_offload_load_ready` sets
    `num_cached_tokens` to whatever the tier returned, which is not bounded by
    the prompt. Sized against `num_prompt_tokens` that width is non-positive:
    `_prefill_chunk_for_budget` answers None and the sequence goes back to the
    head of `waiting` with the loop broken -- every tick, forever.
    """

    PROMPT = tuple(range(8))
    GENERATED = tuple(range(100, 112))  # owes 20 positions in total

    def _sched(self, **overrides):
        cfg = {
            "max_num_seqs": 4,
            "max_num_batched_tokens": 64,
            "num_kvcache_blocks": 100,
            "kv_cache_block_size": 4,
            "max_model_len": 256,
        }
        cfg.update(overrides)
        sched = Scheduler(MockConfig(**cfg))
        sched.kv_connector = _ConnectorNamespace(
            is_offload=True,
            build_connector_meta=lambda: None,
            # Reached only by a sequence that is not resuming: nothing on the
            # tier for it, so nothing to park for and nothing to arm.
            get_num_new_matched_tokens=lambda seq: (0, False),
            update_state_after_alloc=lambda seq: None,
        )
        return sched

    def _parked(self, sched, seq_factory, cached):
        """A sequence as the offload connector leaves it: blocks still held
        from the pre-park allocate, load reported, ready to resume."""
        seq = seq_factory(self.PROMPT)
        for token in self.GENERATED:
            seq.append_token(token)
        seq.block_table = [0, 1, 2, 3, 4]
        seq.offload_loaded = True
        seq.num_cached_tokens = cached
        sched.waiting.append(seq)
        return seq

    def test_a_resume_past_the_prompt_boundary_is_admitted(self, seq_factory):
        sched = self._sched()
        # The tier came back with the prompt and four of the generated tokens.
        seq = self._parked(sched, seq_factory, cached=12)
        assert seq.num_cached_tokens > seq.num_prompt_tokens, "the failing case"

        batch, scheduled = sched.schedule()

        assert batch is not None, "nothing scheduled: the resume was requeued"
        assert seq.id in scheduled
        assert int(batch.num_scheduled_tokens[0]) == seq.num_tokens - 12
        assert not sched.waiting

    def test_a_resume_at_exactly_the_prompt_boundary_is_admitted(self, seq_factory):
        """The two failure modes differ by one token, and both are reachable
        with chunked prefill on: a `num_prompt_tokens`-sized width is negative
        above the boundary, which trips `_assert_positive_prefill_chunk`, and
        exactly zero on it, which `_prefill_chunk_for_budget` reports as None
        -- the silent requeue-and-break."""
        sched = self._sched()
        seq = self._parked(sched, seq_factory, cached=len(self.PROMPT))

        batch, scheduled = sched.schedule()

        assert batch is not None, "the silent starvation case"
        assert seq.id in scheduled
        assert int(batch.num_scheduled_tokens[0]) == len(self.GENERATED)

    def test_a_resume_the_tier_covered_entirely_is_admitted(self, seq_factory):
        """The tier's lookup runs over the whole prompt and is not bounded
        below it, unlike the HBM match whose loop stops one hash block short
        precisely so a prefill always has something to forward. A first
        admission whose prompt is wholly resident therefore arrives with
        `num_cached_tokens == num_tokens`, and a width of zero is the silent
        requeue-and-break again -- this time with nothing left to size."""
        sched = self._sched()
        seq = seq_factory(list(self.PROMPT))
        seq.block_table = [0, 1, 2, 3, 4]
        seq.offload_loaded = True
        seq.num_cached_tokens = seq.num_tokens
        sched.waiting.append(seq)

        batch, scheduled = sched.schedule()

        assert batch is not None, "nothing scheduled: the resume was requeued"
        assert seq.id in scheduled
        # One token still has to be forwarded: the first decode samples from
        # the logits this prefill produces.
        assert int(batch.num_scheduled_tokens[0]) >= 1
        assert not sched.waiting

    def test_a_resume_short_of_the_prompt_boundary_still_works(self, seq_factory):
        """The same arithmetic on a first admission, where the two lengths
        agree up to the generated tail."""
        sched = self._sched()
        seq = self._parked(sched, seq_factory, cached=4)

        batch, scheduled = sched.schedule()

        assert seq.id in scheduled
        assert int(batch.num_scheduled_tokens[0]) == seq.num_tokens - 4

    def test_it_does_not_starve_the_queue_behind_it(self, seq_factory):
        """The symptom an operator sees: one resume at the head of `waiting`
        holds up every request queued behind it, because the admission loop
        `break`s rather than skipping."""
        sched = self._sched()
        self._parked(sched, seq_factory, cached=12)
        behind = seq_factory([7, 7, 7, 7])
        sched.add(behind)

        _, scheduled = sched.schedule()

        assert behind.id in scheduled, "starved behind the offload resume"

    def test_a_resume_leaves_the_decode_reserve(self, seq_factory):
        """With mixed batching on, a resume spends only `prefill_budget`, like
        a first admission: sized against the whole batch budget it took every
        token and pushed the running decode out of the step."""
        sched = self._sched(
            enable_mixed_prefill_decode=True,
            enable_chunked_prefill=True,
            max_num_batched_tokens=16,
        )
        d = seq_factory([1, 2, 3, 4])
        sched.add(d)
        sched.schedule()
        d.num_cached_tokens = d.num_prompt_tokens
        d.append_token(5)
        # Owes 16 positions: exactly the batch budget.
        seq = self._parked(sched, seq_factory, cached=4)

        batch, scheduled = sched.schedule()

        assert seq.id in scheduled and d.id in scheduled
        assert batch.is_mixed
        assert int(batch.num_scheduled_tokens[0]) == 15


# ── get_next_batch_info ────────────────────────────────────────────────────


class TestGetNextBatchInfo:
    def test_empty(self, scheduler):
        assert scheduler.get_next_batch_info() == (False, 0, 0)

    def test_waiting(self, scheduler, seq_factory):
        scheduler.add(seq_factory([1, 2, 3, 4]))
        is_prefill, n, num_reqs = scheduler.get_next_batch_info()
        assert is_prefill is True
        assert n == 4
        assert num_reqs == 1

    def test_running(self, scheduler, seq_factory):
        seq = seq_factory([1, 2, 3, 4])
        scheduler.add(seq)
        scheduler.schedule()
        seq.num_cached_tokens = seq.num_prompt_tokens  # simulate forward pass
        is_prefill, n, num_reqs = scheduler.get_next_batch_info()
        assert is_prefill is False
        assert n == 1
        assert num_reqs == 1


# ── ScheduledBatch: PD consumer first decode primed with T0 + drafts (MTP) ──


class TestScheduledBatchPDFirstDecodeMTP:

    def test_first_decode_slices_t0_then_drafts(self):
        mtp_k = 3
        prompt_tok, t0 = 6366, 14
        drafts = [101, 102, 103]  # mtp_k transferred drafts
        seq = Sequence([prompt_tok], block_size=16)  # 1-token prompt
        seq.append_token(t0)  # injected T0
        for d in drafts:  # primed drafts
            seq.append_token(d)
        seq.type = SequenceType.DECODE
        assert seq.num_tokens == 1 + 1 + mtp_k  # prompt + T0 + drafts

        batch = ScheduledBatch(
            seqs={seq.id: seq},
            num_scheduled_tokens=[mtp_k + 1],
            total_tokens_num=mtp_k + 1,
            total_tokens_num_decode=mtp_k + 1,
            total_seqs_num=1,
            total_seqs_num_decode=1,
            num_spec_step=mtp_k,
        )

        assert list(batch.scheduled_tokens) == [t0, *drafts]

    def test_window_starts_at_t0_when_the_producer_sent_no_drafts(self):
        """The producer does not speculate, so the handoff carries T0 alone.
        The window must still open at T0: unpadded, the trailing mtp_k+1 slice
        reaches back into the prompt and verifies prompt tokens as drafts."""
        mtp_k = 3
        prompt = [11, 22, 33, 44, 55, 66]
        t0 = 14
        sched = Scheduler(MockConfig(speculative_config=_DSparkSpecConfig(mtp_k)))
        seq = Sequence(prompt, block_size=16)
        seq.kv_transfer_params = {"first_token_id": t0}

        sched._schedule_first_decode_after_remote_kv(seq)
        seq.type = SequenceType.DECODE

        batch = ScheduledBatch(
            seqs={seq.id: seq},
            num_scheduled_tokens=[mtp_k + 1],
            total_tokens_num=mtp_k + 1,
            total_tokens_num_decode=mtp_k + 1,
            total_seqs_num=1,
            total_seqs_num_decode=1,
            num_spec_step=mtp_k,
        )

        assert next(iter(batch.scheduled_tokens)) == t0
        assert not set(batch.scheduled_tokens) & set(prompt)

    def test_normal_decode_window_unchanged(self):
        """offset >= 0 path is byte-for-byte the trailing mtp_k+1 slice."""
        mtp_k = 3
        toks = list(range(100, 110))  # 10 tokens, ample context
        seq = Sequence(toks[:6], block_size=16)
        for t in toks[6:]:
            seq.append_token(t)
        seq.type = SequenceType.DECODE

        batch = ScheduledBatch(
            seqs={seq.id: seq},
            num_scheduled_tokens=[mtp_k + 1],
            total_tokens_num=mtp_k + 1,
            total_tokens_num_decode=mtp_k + 1,
            total_seqs_num=1,
            total_seqs_num_decode=1,
            num_spec_step=mtp_k,
        )

        assert list(batch.scheduled_tokens) == toks[-(mtp_k + 1) :]


# ── detailed annotation aggregates ──────────────────────────────────────────


class TestComputeDetailedAggregates:
    """Unit tests for Scheduler.compute_detailed_aggregates (pure Python).

    The method only touches ``self.profile_active`` and the cached
    ``self._detailed_annotation_enabled`` flag, so a lightweight
    SimpleNamespace stands in for both the scheduler and the sequences — no
    GPU or full Scheduler construction required.
    """

    @staticmethod
    def _make_batch(num_scheduled_tokens):
        return SimpleNamespace(
            num_scheduled_tokens=num_scheduled_tokens,
            detailed_sqsq=None,
            detailed_sqsk=None,
            detailed_sk=None,
        )

    @staticmethod
    def _make_seqs():
        # Two prefill requests + one decode request.
        #   prefill A: N_Q=4, cached=2 -> N_KV=6  -> sqsq 16, sqsk 24, sk 6
        #   prefill B: N_Q=3, cached=0 -> N_KV=3  -> sqsq  9, sqsk  9, sk 3
        #   decode  C: N_Q=1,          -> N_KV=10 -> sqsq  1, sqsk 10, sk 10
        return {
            0: SimpleNamespace(
                type=SequenceType.PREFILL, num_tokens=6, num_cached_tokens=2
            ),
            1: SimpleNamespace(
                type=SequenceType.PREFILL, num_tokens=3, num_cached_tokens=0
            ),
            2: SimpleNamespace(
                type=SequenceType.DECODE, num_tokens=10, num_cached_tokens=9
            ),
        }

    def test_aggregates_when_enabled(self):
        fake_self = SimpleNamespace(
            profile_active=True, _detailed_annotation_enabled=True
        )
        batch = self._make_batch([4, 3, 1])

        Scheduler.compute_detailed_aggregates(fake_self, batch, self._make_seqs())

        assert batch.detailed_sqsq == 16 + 9 + 1
        assert batch.detailed_sqsk == 24 + 9 + 10
        assert batch.detailed_sk == 6 + 3 + 10

    def test_noop_when_flag_disabled(self):
        fake_self = SimpleNamespace(
            profile_active=True, _detailed_annotation_enabled=False
        )
        batch = self._make_batch([4, 3, 1])

        Scheduler.compute_detailed_aggregates(fake_self, batch, self._make_seqs())

        assert batch.detailed_sqsq is None
        assert batch.detailed_sqsk is None
        assert batch.detailed_sk is None

    def test_noop_when_profiling_inactive(self):
        fake_self = SimpleNamespace(
            profile_active=False, _detailed_annotation_enabled=True
        )
        batch = self._make_batch([4, 3, 1])

        Scheduler.compute_detailed_aggregates(fake_self, batch, self._make_seqs())

        assert batch.detailed_sqsq is None
        assert batch.detailed_sqsk is None
        assert batch.detailed_sk is None

    def test_no_int32_overflow_large_prefill(self):
        # Regression: num_scheduled_tokens is np.int32, so nq*nq must not
        # overflow for long prefills. np.int32(65536)**2 wraps to 0, which
        # would silently corrupt the estimate the feature exists to produce.
        fake_self = SimpleNamespace(
            profile_active=True, _detailed_annotation_enabled=True
        )
        nq = 65536
        batch = self._make_batch(np.asarray([nq], dtype=np.int32))
        seqs = {
            0: SimpleNamespace(
                type=SequenceType.PREFILL, num_tokens=nq, num_cached_tokens=0
            )
        }

        Scheduler.compute_detailed_aggregates(fake_self, batch, seqs)

        assert batch.detailed_sqsq == nq * nq  # 4294967296, not 0
        assert batch.detailed_sqsk == nq * nq
        assert batch.detailed_sk == nq
        assert isinstance(batch.detailed_sqsq, int)

    def test_decode_counts_scheduled_query_tokens(self):
        # MTP/spec-decode schedules mtp_k+1 query tokens; nq must reflect the
        # scheduled count rather than a hardcoded 1 (otherwise undercounted).
        fake_self = SimpleNamespace(
            profile_active=True, _detailed_annotation_enabled=True
        )
        batch = self._make_batch(np.asarray([3], dtype=np.int32))
        seqs = {
            0: SimpleNamespace(
                type=SequenceType.DECODE, num_tokens=100, num_cached_tokens=97
            )
        }

        Scheduler.compute_detailed_aggregates(fake_self, batch, seqs)

        assert batch.detailed_sqsq == 9  # 3^2
        assert batch.detailed_sqsk == 300  # 3 * 100
        assert batch.detailed_sk == 100


class TestStalledOffloadSaveReclaim:
    """`_reconcile_stalled_deferred_saves`: the way out for a save nobody answers.

    LMCache's pin monitor force-unpins a stalled transfer without emitting a
    completion, so `should_defer_free` stays True forever, `has_pending_kv_work()`
    never clears, and the engine busy-loops with every GPU idle. Reproduced on
    the k3-dev line as a hard hang under a tight pool.
    """

    @staticmethod
    def _sched(monkeypatch, deferred, connector=None):
        import atom.model_engine.scheduler as sched_mod

        s = object.__new__(sched_mod.Scheduler)

        s._return_routed_experts = False
        s.deferred_free_blocks = {seq.id: seq for seq in deferred}
        s._abandoned_saves = 0
        s._next_save_reconcile_at = 0.0
        # The window is now sourced from the connector, not a scheduler constant:
        # the scheduler asks `kv_connector.save_abandon_timeout_s()` for it (the
        # value is LMCache knowledge). Tests choose their own via the stub.
        if connector is None:
            connector = SimpleNamespace(save_abandon_timeout_s=lambda: 100.0)
        s.kv_connector = connector
        freed: list[int] = []
        s.block_manager = SimpleNamespace(deallocate=lambda q: freed.append(q.id))
        return s, freed

    def test_a_save_past_the_window_gets_its_blocks_back(self, monkeypatch):
        import time as _time

        now = _time.monotonic()
        stale = SimpleNamespace(id=1, _deferred_save_at=now - 500.0)
        fresh = SimpleNamespace(id=2, _deferred_save_at=now)
        s, freed = self._sched(monkeypatch, [stale, fresh])

        assert s._reconcile_stalled_deferred_saves() == 1
        assert freed == [1], "only the stalled save is reclaimed"
        assert 2 in s.deferred_free_blocks, "a save still inside its window is kept"
        assert s._abandoned_saves == 1

    def test_reclaim_notifies_the_connector_to_drop_the_save(self, monkeypatch):
        """Freeing blocks is not enough: without `abandon_save` the connector's
        `_save_inflight` keeps the request, `has_pending_kv_work()` never clears,
        and the engine busy-loops (review finding #4)."""
        import time as _time

        now = _time.monotonic()
        stale = SimpleNamespace(id=1, _deferred_save_at=now - 500.0)
        abandoned: list = []
        connector = SimpleNamespace(
            save_abandon_timeout_s=lambda: 100.0,
            abandon_save=lambda sid: abandoned.append(sid),
        )
        s, freed = self._sched(monkeypatch, [stale], connector=connector)

        assert s._reconcile_stalled_deferred_saves() == 1
        assert freed == [1]
        # Notified with the string request id, matching the connector's sid keys.
        assert abandoned == ["1"]

    def test_save_timeout_does_not_release_a_pending_producer_send(self, monkeypatch):
        """Abandoning the save must not free a source the RDMA still reads.

        The reclaimer drops offload's work, then re-asks the composite: an
        unreported send keeps its claim, so the blocks stay put -- but the seq
        stays stalled, so every later pass tries again. Giving up after the
        first attempt (by clearing the stamp) is how a claim nobody would ever
        answer -- an abort's above all -- lost its blocks for good.
        """
        import time as _time

        seq = SimpleNamespace(id=1, _deferred_save_at=_time.monotonic() - 500.0)
        pending_send = {"1"}
        abandoned: list = []
        connector = SimpleNamespace(
            save_abandon_timeout_s=lambda: 100.0,
            abandon_save=abandoned.append,
            should_defer_free=lambda s: str(s.id) in pending_send,
            send_finished=lambda rid: pending_send.discard(str(rid)),
        )
        s, freed = self._sched(monkeypatch, [seq], connector=connector)
        assert s._reconcile_stalled_deferred_saves() == 0
        assert not freed
        assert seq.id in s.deferred_free_blocks
        # Counted as abandoned though nothing was released, and still stamped so
        # a later pass revisits it.
        assert s._abandoned_saves == 1
        assert abandoned == ["1"]
        assert seq._deferred_save_at is not None

        # A second pass retries the release without re-abandoning the save.
        s._next_save_reconcile_at = 0.0
        assert s._reconcile_stalled_deferred_saves() == 0
        assert s._abandoned_saves == 1
        assert abandoned == ["1"]

        # Once the send reports, that retry is what collects the blocks.
        connector.send_finished(1)
        s._next_save_reconcile_at = 0.0
        assert s._reconcile_stalled_deferred_saves() == 1
        assert freed == [seq.id]
        assert not s.deferred_free_blocks
        assert seq._deferred_save_at is None

    def test_a_connector_that_waits_for_reports_is_left_alone(
        self, monkeypatch, caplog
    ):
        """LMCache MP cannot prove a stalled DMA stopped, keeps the blocks until
        a report and fails stop itself at its deadline. Reclaim must neither
        abandon it nor, after the retries, log it as a wedged P/D send."""
        import logging
        import time as _time

        import atom.model_engine.scheduler as sched_mod

        seq = SimpleNamespace(id=1, _deferred_save_at=_time.monotonic() - 500.0)
        abandoned: list = []
        connector = SimpleNamespace(
            save_abandon_timeout_s=lambda: 100.0,
            abandon_save=abandoned.append,
            should_defer_free=lambda _seq: True,
            waits_for_transfer_report=lambda _seq: True,
        )
        s, freed = self._sched(monkeypatch, [seq], connector=connector)
        with caplog.at_level(logging.WARNING, logger="atom"):
            for _ in range(sched_mod._RELEASE_WEDGE_ATTEMPTS + 1):
                s._next_save_reconcile_at = 0.0
                assert s._reconcile_stalled_deferred_saves() == 0
        assert not abandoned and not freed
        assert s._abandoned_saves == 0
        assert seq.id in s.deferred_free_blocks
        assert not caplog.records

    def test_a_claim_nobody_will_retire_is_escalated(self, monkeypatch, caplog):
        """The retry is not an escape hatch on its own, so it must be visible.

        Dropping the save no longer guarantees the release: `abandon_save` does
        not clear an active load, and a send whose report is never coming keeps
        its claim. The reclaimer then retries forever with nothing to show for
        it -- the same wedge it exists to prevent, only silent. One ERROR after
        `_RELEASE_WEDGE_ATTEMPTS` passes is what makes it diagnosable.
        """
        import logging
        import time as _time

        import atom.model_engine.scheduler as sched_mod

        seq = SimpleNamespace(id=1, _deferred_save_at=_time.monotonic() - 500.0)
        connector = SimpleNamespace(
            save_abandon_timeout_s=lambda: 100.0,
            abandon_save=lambda rid: None,
            should_defer_free=lambda s: True,  # a claim that never clears
        )
        s, freed = self._sched(monkeypatch, [seq], connector=connector)

        with caplog.at_level(logging.ERROR, logger=sched_mod.logger.name):
            for _ in range(sched_mod._RELEASE_WEDGE_ATTEMPTS - 1):
                s._next_save_reconcile_at = 0.0
                s._reconcile_stalled_deferred_saves()
            assert not caplog.records, "a merely slow send must not trip it"

            s._next_save_reconcile_at = 0.0
            s._reconcile_stalled_deferred_saves()
            assert len(caplog.records) == 1
            assert "[1]" in caplog.records[0].getMessage()

            s._next_save_reconcile_at = 0.0
            s._reconcile_stalled_deferred_saves()
            assert len(caplog.records) == 1, "once per request, not once per pass"

        assert not freed
        assert s._abandoned_saves == 1, "the save is still only abandoned once"

    def test_it_self_throttles_so_a_1ms_poll_is_cheap(self, monkeypatch):
        import time as _time

        stale = SimpleNamespace(id=1, _deferred_save_at=_time.monotonic() - 500.0)
        s, freed = self._sched(monkeypatch, [stale])

        assert s._reconcile_stalled_deferred_saves() == 1
        # Second call inside the throttle interval must not rescan.
        s.deferred_free_blocks = {
            9: SimpleNamespace(id=9, _deferred_save_at=_time.monotonic() - 500.0)
        }
        assert s._reconcile_stalled_deferred_saves() == 0
        assert freed == [1]

    def test_a_non_positive_window_restores_wait_forever(self, monkeypatch):
        import time as _time

        import atom.model_engine.scheduler as sched_mod

        s = object.__new__(sched_mod.Scheduler)

        s._return_routed_experts = False
        s.deferred_free_blocks = {
            1: SimpleNamespace(id=1, _deferred_save_at=_time.monotonic() - 1e6)
        }
        s._abandoned_saves = 0
        s._next_save_reconcile_at = 0.0
        # A connector reporting a non-positive window disables reclamation.
        s.kv_connector = _ConnectorNamespace(save_abandon_timeout_s=lambda: 0.0)
        s.block_manager = SimpleNamespace(deallocate=lambda q: pytest.fail("reclaimed"))

        assert s._reconcile_stalled_deferred_saves() == 0

    def test_the_window_sits_above_lmcaches_own_pin_timeout(self, monkeypatch):
        """Deriving it from LMCache's knob IS the safety argument.

        Two independent env vars would let ours be set below the timeout it has
        to exceed, and nothing would say so. The derivation now lives on the
        offload connector (`offload_save_abandon_timeout_s`), since the pin
        timeout is LMCache knowledge; the scheduler only asks for the result.
        """
        import atom.kv_transfer.offload._offload_common as offload_common

        monkeypatch.setattr(offload_common, "_save_abandon_timeout_s", None)
        monkeypatch.setenv("LMCACHE_EC_PIN_TIMEOUT_SEC", "900")
        assert offload_common.offload_save_abandon_timeout_s() == 930.0

        monkeypatch.setattr(offload_common, "_save_abandon_timeout_s", None)
        monkeypatch.delenv("LMCACHE_EC_PIN_TIMEOUT_SEC", raising=False)
        assert offload_common.offload_save_abandon_timeout_s() == 330.0

    def test_no_offload_connector_disables_reclamation(self):
        """`_save_abandon_timeout_s` returns 0 when nothing offloads.

        A non-offload connector (or none at all) has no save to reclaim, so the
        scheduler must read a non-positive window and skip the scan rather than
        raise reaching for a method that is not there.
        """
        import atom.model_engine.scheduler as sched_mod

        s = object.__new__(sched_mod.Scheduler)

        s._return_routed_experts = False
        s.kv_connector = None
        assert s._save_abandon_timeout_s() == 0.0
        s.kv_connector = _ConnectorNamespace()  # a connector without the offload face
        assert s._save_abandon_timeout_s() == 0.0


class TestStateStorePendingCap:
    """`_state_store_pending_cap`: the state leg reads the KV leg's save bound.

    It must share the connector's real `max_pending_saves` so both legs pin the
    same slice of the pool -- and read it off the *public* accessor, never by
    reaching through the delegating shell's `_impl` (review finding §2b).
    """

    @staticmethod
    def _sched(connector):
        import atom.model_engine.scheduler as sched_mod

        s = object.__new__(sched_mod.Scheduler)

        s._return_routed_experts = False
        s.kv_connector = connector
        return s

    def test_reads_the_public_bound_off_the_connector(self):
        s = self._sched(SimpleNamespace(max_pending_saves=5))
        assert s._state_store_pending_cap() == 5

    def test_falls_back_to_env_when_the_connector_does_not_bound(self, monkeypatch):
        """dense reports None (its save queue is unbounded); use the env reader."""
        import atom.model_engine.scheduler as sched_mod

        monkeypatch.setattr(sched_mod, "_MAX_PENDING_OFFLOAD", None)
        monkeypatch.setenv("OFFLOAD_MAX_PENDING_SAVES", "3")
        s = self._sched(SimpleNamespace(max_pending_saves=None))
        assert s._state_store_pending_cap() == 3

    def test_under_multi_reaches_the_bound_on_the_state_tier_sub(self):
        """The composite bounds nothing of its own; the sub carries the bound."""
        sub = SimpleNamespace(max_pending_saves=7)
        conn = SimpleNamespace(max_pending_saves=None, _state_tier_sub=lambda: sub)
        s = self._sched(conn)
        assert s._state_store_pending_cap() == 7


class TestTheTierSplitPartitionsServedReuse:
    """`[Cache Tiers]` exists to answer "what does the CPU tier buy", so its two
    halves have to be two halves of one thing.

    `cached` and `offload` are that: `cached` is what the HBM walk actually
    handed over, `offload` is what the tier added on top, and they sum to
    `num_cached`. `compressed` is NOT -- it is how far the walk reached before
    the state gates cut it, so it counts reuse nobody got.
    """

    @staticmethod
    def stats(**kw):
        from atom.model_engine.engine_stats import EngineStats

        s = EngineStats(enable_prefix_caching=True)
        s.update_cache(**kw)
        return s

    def test_the_two_halves_sum_to_the_end_to_end_rate(self):
        s = self.stats(
            num_cached_tokens=300,
            num_full_tokens=1200,
            num_compressed_tokens=800,
            num_wanted_tokens=300,
            num_reusable_tokens=1000,
            num_offload_tokens=700,
        )
        assert s.cache_hit_rate + s.lmcache_hit_rate == pytest.approx(1.0)

    def test_the_halves_never_exceed_the_denominator(self):
        """K3's ordinary anchor-only shape: the walk reaches 8 blocks, the only
        resumable rung is at 3, the joint boundary lands at 10. Pairing
        `compressed` against `offload` prints 80% + 70% here -- 150% of a
        denominator that is the ceiling."""
        s = self.stats(
            num_cached_tokens=300,  # the gate cut the walk from 800 to 300
            num_full_tokens=1200,
            num_compressed_tokens=800,
            num_wanted_tokens=300,
            num_reusable_tokens=1000,
            num_offload_tokens=700,
        )
        assert s.paged_hit_rate + s.lmcache_hit_rate > 1.0, (
            "precondition: this is the shape that makes the wrong pairing "
            "exceed 100%, so the assertion below is not vacuous"
        )
        assert s.cache_hit_rate + s.lmcache_hit_rate <= 1.0

    def test_the_line_reports_cached_not_compressed(self, caplog):
        """Reads the emitted text: swapping `hit_rate` back for
        `paged_hit_rate` has to be what fails here."""
        import logging

        s = self.stats(
            num_cached_tokens=300,
            num_full_tokens=1200,
            num_compressed_tokens=800,
            num_wanted_tokens=300,
            num_reusable_tokens=1000,
            num_offload_tokens=700,
        )
        with caplog.at_level(logging.INFO, logger="atom"):
            s._log_pools()
        line = next(
            r.getMessage() for r in caplog.records if "[Cache Tiers]" in r.getMessage()
        )
        assert "300/1000" in line, f"HBM half must be `cached`, got: {line}"
        assert "800/1000" not in line, f"`compressed` is reach, not served: {line}"
        assert "700/1000" in line

    def test_no_tier_attached_emits_no_tier_line(self, caplog):
        import logging

        s = self.stats(
            num_cached_tokens=300,
            num_full_tokens=1200,
            num_compressed_tokens=800,
            num_wanted_tokens=300,
            num_reusable_tokens=1000,
        )
        with caplog.at_level(logging.INFO, logger="atom"):
            s._log_pools()
        assert not any("[Cache Tiers]" in r.getMessage() for r in caplog.records)


@pytest.mark.parametrize("partial", [True, False])
def test_cancel_without_sampled_output_releases_state_and_pages(partial):
    from atom.model_engine.kv_block import STATE_SLOT_CLASS

    config = MockConfig(
        max_num_seqs=2,
        max_model_len=64,
        max_num_batched_tokens=4,
        kv_cache_block_size=4,
        num_kvcache_blocks=32,
        pool_entries={STATE_SLOT_CLASS: 2},
    )
    scheduler = Scheduler(config)
    seq = Sequence(list(range(1, 13 if partial else 5)), 4, has_per_req_cache=True)
    scheduler.add(seq)
    batch, seqs = scheduler.schedule()
    empty = ScheduledBatchOutput(
        req_ids=[],
        token_ids=[],
        num_rejected=None,
        num_bonus=None,
        draft_token_ids=None,
        is_deferred_out=True,
    )
    scheduler.postprocess(list(seqs.values()), empty, batch=batch)
    assert seq.is_partial_prefill == partial
    assert seq.state_slot >= 0 and seq.block_table
    scheduler.kv_connector = _ConnectorNamespace(
        request_finished=mock.Mock(),
        send_finished=mock.Mock(),
        should_defer_free=lambda seq: False,
    )
    seq.status = SequenceStatus.ABORTED
    # A completed middle chunk or deferred first decode carries no sampled
    # token for this request. It must still drive the normal finish/free path.
    finished = scheduler.postprocess([], empty)
    assert finished == [seq]
    assert seq.leave_reason == "aborted" and seq.status == SequenceStatus.FINISHED
    assert seq.state_slot == -1 and not seq.block_table
    assert scheduler._partial_prefill_count == 0
    assert not scheduler.running
    assert scheduler.total_finished_requests == 1
    scheduler.kv_connector.request_finished.assert_called_once_with(seq)
    scheduler.kv_connector.send_finished.assert_called_once_with(seq.id)


@pytest.mark.parametrize("enabled", [False, True])
def test_scheduled_batch_logprob_gate(enabled):
    seqs = [Sequence([1, 2], block_size=16) for _ in range(2)]
    for seq in seqs:
        seq.return_logprobs = False
        del seq.top_logprobs
    if enabled:
        seqs[1].return_logprobs = True
        seqs[0].top_logprobs = 0
        seqs[1].top_logprobs = 5
    batch = ScheduledBatch(
        seqs={seq.id: seq for seq in seqs},
        num_scheduled_tokens=[2, 2],
        total_tokens_num=4,
        total_seqs_num=2,
        total_seqs_num_prefill=2,
        total_tokens_num_prefill=4,
    )
    assert batch.any_logprobs is enabled
    assert batch.logprob_requested == ((1,) if enabled else ())
    assert batch.top_logprobs == ([0, 5] if enabled else None)


@pytest.mark.parametrize("pp", [False, True])
@pytest.mark.parametrize("final_chunk", [False, True])
def test_abort_after_forward_keeps_actual_prefill_completion(
    seq_factory, pp, final_chunk
):
    sched = Scheduler(
        MockConfig(
            enable_prefix_caching=True,
            num_kvcache_blocks=40,
            max_num_batched_tokens=8 if final_chunk else 4,
        )
    )
    sched.advance_on_schedule = pp
    seq = seq_factory(list(range(8)), sampling_params=SamplingParams(max_tokens=16))
    sched.add(seq)
    batch, _ = sched.schedule()
    assert not seq.prefill_completed  # even PP schedule-time advancement is not proof
    seq.status = SequenceStatus.ABORTED
    finished = sched.postprocess(
        list(sched.running),
        ScheduledBatchOutput(
            req_ids=[],
            token_ids=[],
            num_rejected=None,
            num_bonus=None,
            draft_token_ids=None,
            is_deferred_out=True,
        ),
        batch=batch,
    )
    assert seq in finished
    assert seq.prefill_completed == final_chunk


@pytest.mark.parametrize("resumes", [1, 2])
@pytest.mark.parametrize("settled", ["loaded", "failed"])
@pytest.mark.parametrize("counted", [False, True])
def test_coalescing_ready_resume_consumes_one_slot(
    seq_factory, resumes, settled, counted
):
    sched = _probe_sched(max_num_seqs=resumes + 2, max_num_batched_tokens=64)
    sched.kv_connector = _ConnectorNamespace(is_offload=True)
    decode = seq_factory([1000] * 4)
    assert sched.block_manager.allocate(decode)
    decode.status = SequenceStatus.RUNNING
    decode.num_cached_tokens = 4
    decode.append_token(1001)
    decode.type = SequenceType.DECODE
    sched.running.append(decode)
    for i in range(resumes):
        resume = seq_factory([2000 + i] * 16)
        assert sched.block_manager.allocate(resume)
        resume.num_cached_tokens = 8
        resume.status = SequenceStatus.WAITING
        setattr(
            resume,
            "offload_loaded" if settled == "loaded" else "offload_load_failed",
            True,
        )
        if counted:
            sched._count_inflight_load(resume)
        sched.waiting.append(resume)
    fresh = seq_factory([3000] * 16)
    sched.waiting.append(fresh)
    before = (
        sched._num_parked_remote_kv,
        [(q.status, list(q.block_table), q.num_cached_tokens) for q in sched.waiting],
    )
    assert sched._local_prefill_pending_work(limits=sched._prefill_limits()) == (
        True,
        resumes * 8 + 16,
        resumes + 1,
        False,
    )
    assert (
        sched._num_parked_remote_kv,
        [(q.status, list(q.block_table), q.num_cached_tokens) for q in sched.waiting],
    ) == before


def test_coalescing_keeps_inflight_load_slot_reserved(seq_factory):
    sched = _probe_sched(max_num_seqs=2, max_num_batched_tokens=64)
    sched.kv_connector = _ConnectorNamespace(is_offload=True)
    ready = seq_factory([2000] * 16)
    assert sched.block_manager.allocate(ready)
    ready.num_cached_tokens = 8
    ready.status = SequenceStatus.WAITING
    ready.offload_loaded = True
    sched._count_inflight_load(ready)
    inflight = seq_factory([2100] * 16)
    assert sched.block_manager.allocate(inflight)
    inflight.status = SequenceStatus.WAITING_FOR_REMOTE_KVS
    sched._count_inflight_load(inflight)
    fresh = seq_factory([3000] * 16)
    sched.waiting.extend([ready, inflight, fresh])
    assert sched._local_prefill_pending_work(limits=sched._prefill_limits()) == (
        True,
        8,
        1,
        False,
    )
    assert sched._num_parked_remote_kv == 2
    assert inflight.status == SequenceStatus.WAITING_FOR_REMOTE_KVS


# ── mixed prefill+decode batch (Phase 2) ───────────────────────────────────


class TestMixedBatch:
    """Verify that --enable-mixed-prefill-decode merges prefill chunks and
    decode seqs into one ScheduledBatch (Phase 2 of chunked prefill)."""

    def _mixed_scheduler(self, **overrides):
        cfg = {
            "enable_mixed_prefill_decode": True,
            "num_kvcache_blocks": 20,
            "max_num_seqs": 4,
            "max_num_batched_tokens": 256,
        }
        cfg.update(overrides)
        return Scheduler(MockConfig(**cfg))

    def _prefill_only_scheduler(self, **overrides):
        cfg = MockConfig(
            enable_mixed_prefill_decode=False,
            num_kvcache_blocks=20,
            max_num_seqs=4,
            max_num_batched_tokens=256,
            **overrides,
        )
        return Scheduler(cfg)

    def _ready_decode_seq(self, sched, seq_factory, token_ids):
        seq = seq_factory(token_ids)
        sched.add(seq)
        sched.schedule()  # prefill
        seq.num_cached_tokens = seq.num_prompt_tokens
        seq.append_token(99)
        return seq

    def test_decode_page_reservation_defers_a_prefill_before_it_is_scheduled(
        self, seq_factory
    ):
        """Do not admit a prompt whose pages would force a running decode out."""
        sched = self._mixed_scheduler(
            num_kvcache_blocks=3,
            kv_cache_block_size=4,
            max_num_batched_tokens=16,
            enable_chunked_prefill=True,
        )
        d = self._ready_decode_seq(sched, seq_factory, [1, 2, 3, 4])
        assert len(d.block_table) == 1  # its 5th token needs a second block
        p = seq_factory([10, 11, 12, 13, 14, 15, 16, 17])
        sched.add(p)

        batch, scheduled = sched.schedule()

        assert d.id in scheduled and d.status == SequenceStatus.RUNNING
        assert p.id not in scheduled and p.status == SequenceStatus.WAITING
        assert p in sched.waiting and not p.block_table
        assert len(batch.block_tables) == batch.total_seqs_num

    def test_prefill_hash_registration_skips_a_mixed_batchs_decode_rows(
        self, seq_factory
    ):
        """PP hashes a middle chunk's blocks outside postprocess
        (`register_prefill_hashes`). A decode row is not a prompt chunk, so its
        tokens never go into the prefix cache, whatever batch reaches here."""
        sched = self._mixed_scheduler(enable_prefix_caching=True)
        decode_seq = self._ready_decode_seq(sched, seq_factory, [1, 2, 3, 4])
        prefill_seq = seq_factory([5, 6, 7, 8])
        sched.add(prefill_seq)
        batch, _ = sched.schedule()
        assert batch.is_mixed
        assert batch.req_ids == [prefill_seq.id, decode_seq.id]

        with mock.patch.object(sched.block_manager, "hash_blocks") as hash_blocks:
            sched.register_prefill_hashes(batch, list(sched.running))
        assert [c.args[0] for c in hash_blocks.call_args_list] == [prefill_seq]

    def test_reserve_skips_rows_whose_pp_token_is_in_flight(self, seq_factory):
        """The decode loop skips a row whose PP token is in flight, so the
        reserve does not hold its width back from prefill."""
        sched = self._mixed_scheduler(max_num_batched_tokens=64, max_num_seqs=16)
        seqs = [
            self._ready_decode_seq(sched, seq_factory, [1, 2, 3, 4]) for _ in range(6)
        ]
        assert sched._prefill_limits().tokens == 64 - 6
        sched._inflight_token_block.update(seq.id for seq in seqs[:3])
        assert sched._prefill_limits().tokens == 64 - 3

    def test_an_in_progress_prompt_keeps_a_chunk_under_a_full_reserve(
        self, seq_factory
    ):
        """With more decodes than the batch budget the reserve would take all
        of it, and a chunked prompt that already holds its blocks would get no
        chunk until the decodes drain. It keeps `max_num_batched_tokens // 8`;
        the decodes that do not fit wait a step, as on any full step."""
        sched = self._mixed_scheduler(
            max_num_batched_tokens=16, max_num_seqs=32, num_kvcache_blocks=200
        )
        for i in range(20):
            self._ready_decode_seq(sched, seq_factory, [100 + i, 1, 2, 3])
        prompt = seq_factory(list(range(200, 240)))  # 40 tokens: chunked
        sched.add(prompt)
        batch, _ = sched.schedule()
        assert prompt.id in batch.req_ids
        assert batch.num_scheduled_tokens[batch.req_ids.index(prompt.id)] >= 16 // 8

    def test_mixed_final_prefill_chunk_completes_its_trace(self, seq_factory):
        """With progress advanced at schedule time, a mixed step's final
        prefill chunk closes its prefill span even though a decode row shares
        the step: the loop covers prefill rows only, so the batch's decode
        count says nothing about which rows are prefills."""
        sched = self._mixed_scheduler()
        decode_seq = self._ready_decode_seq(sched, seq_factory, [1, 2, 3, 4])
        sched.advance_on_schedule = True
        prefill_seq = seq_factory([5, 6, 7, 8])
        sched.add(prefill_seq)
        batch, _ = sched.schedule()
        assert batch.is_mixed
        assert batch.req_ids == [prefill_seq.id, decode_seq.id]

        with mock.patch(
            "atom.model_engine.scheduler.tracing.prefill_complete"
        ) as prefill_complete:
            sched.postprocess(
                list(sched.running),
                ScheduledBatchOutput(
                    req_ids=[prefill_seq.id, decode_seq.id],
                    token_ids=[(10,), (11,)],
                    num_rejected=None,
                    num_bonus=None,
                    draft_token_ids=None,
                ),
                batch=batch,
            )
        prefill_complete.assert_called_once_with(prefill_seq)

    def test_flag_off_full_budget_leaves_the_queue_order_alone(self, seq_factory):
        """As on main: once the budget is full, the loop stops before popping
        the next row, so a partial / PP-inflight row is not rotated to the
        tail on the way out."""
        sched = self._prefill_only_scheduler()
        d1 = self._ready_decode_seq(sched, seq_factory, [1, 2, 3, 4])
        d2 = self._ready_decode_seq(sched, seq_factory, [5, 6, 7, 8])
        x = self._ready_decode_seq(sched, seq_factory, [9, 10, 11, 12])
        d3 = self._ready_decode_seq(sched, seq_factory, [13, 14, 15, 16])
        sched.running = deque([d1, d2, x, d3])
        x.is_partial_prefill = True  # skipped by the decode loop if reached
        sched.max_num_batched_tokens = 2  # room for exactly d1 and d2

        _, scheduled = sched.schedule()

        assert set(scheduled) == {d1.id, d2.id}
        assert [s.id for s in sched.running] == [d1.id, d2.id, x.id, d3.id]

    def test_flag_off_keeps_batch_pure_prefill(self, seq_factory):
        """Back-compat: without the flag, a step with both pending prefill and
        running decode emits prefill-only (decode waits)."""
        sched = self._prefill_only_scheduler()
        self._ready_decode_seq(sched, seq_factory, [1, 2, 3, 4])
        sched.add(seq_factory([5, 6, 7, 8]))  # new prefill
        batch, _ = sched.schedule()
        assert batch.total_seqs_num_prefill == 1
        assert batch.total_seqs_num_decode == 0
        assert batch.is_mixed is False

    def test_flag_on_produces_mixed_batch(self, seq_factory):
        sched = self._mixed_scheduler()
        self._ready_decode_seq(sched, seq_factory, [1, 2, 3, 4])
        sched.add(seq_factory([5, 6, 7, 8]))  # new prefill
        batch, _ = sched.schedule()
        assert batch.total_seqs_num_prefill == 1
        assert batch.total_seqs_num_decode == 1
        assert batch.is_mixed is True
        # prefill rows come first, then decode rows
        assert batch.num_scheduled_tokens[0] == 4  # prefill chunk
        assert batch.num_scheduled_tokens[1] == 1  # decode token

    def test_decode_loop_skips_seq_already_scheduled_as_prefill(self, seq_factory):
        """A newly-added prefill seq must not also be picked by the decode
        loop in the same step (it isn't in running, but guard the contract)."""
        sched = self._mixed_scheduler()
        decode_seq = self._ready_decode_seq(sched, seq_factory, [1, 2, 3, 4])
        prefill_seq = seq_factory([5, 6, 7, 8])
        sched.add(prefill_seq)
        batch, _ = sched.schedule()
        # Both seqs scheduled exactly once
        assert len(batch.num_scheduled_tokens) == 2
        ids = list(batch.req_ids) if hasattr(batch, "req_ids") else None
        if ids is not None:
            assert ids.count(decode_seq.id) == 1
            assert ids.count(prefill_seq.id) == 1

    def test_mixed_batch_decode_only_when_no_prefill(self, seq_factory):
        """If no prefill is pending, mixed flag still produces a decode-only
        batch (is_mixed False)."""
        sched = self._mixed_scheduler()
        self._ready_decode_seq(sched, seq_factory, [1, 2, 3, 4])
        batch, _ = sched.schedule()
        assert batch.total_seqs_num_prefill == 0
        assert batch.total_seqs_num_decode == 1
        assert batch.is_mixed is False

    def test_mixed_batch_prefill_only_when_no_decode(self, seq_factory):
        """If no decode is ready, flag still produces a prefill-only batch."""
        sched = self._mixed_scheduler()
        sched.add(seq_factory([5, 6, 7, 8]))
        batch, _ = sched.schedule()
        assert batch.total_seqs_num_prefill == 1
        assert batch.total_seqs_num_decode == 0
        assert batch.is_mixed is False


class TestMixedSpecDecodeReserve:
    """Decode-first reserves what the decode loop spends, `mtp_k+1`.

    Both use the engine's effective speculative width: target-only producers
    reserve and schedule one token per decode.
    """

    def _sched(self, mtp_k, **overrides):
        return Scheduler(
            MockConfig(
                enable_mixed_prefill_decode=overrides.pop(
                    "enable_mixed_prefill_decode", True
                ),
                num_kvcache_blocks=64,
                max_num_seqs=4,
                max_num_batched_tokens=16,
                max_model_len=128,
                speculative_config=_spec_config(mtp_k),
                **overrides,
            )
        )

    def test_spend_and_reserve_share_one_width(self):
        assert self._sched(3).mtp_k == 3
        # PP now verifies drafts locally. Mixed + PP speculation is gated
        # separately; the ordinary PP scheduler must retain the draft width.
        assert (
            self._sched(
                3, pipeline_parallel_size=2, enable_mixed_prefill_decode=False
            ).mtp_k
            == 3
        )

    def test_a_pure_prefill_step_verifies_nothing(self, seq_factory):
        """With the flag on a pure-prefill batch leaves through the decode
        loop's fall-through, not the prefill-only return. It still verifies
        nothing: under DP a block drafter MAX-reduces `num_spec_step + 1`, and
        a prefill rank reporting the decode width widens its decoding peers."""
        sched = self._sched(3)
        sched.add(seq_factory([1, 2, 3, 4]))
        batch, _ = sched.schedule()
        assert batch.total_seqs_num_decode == 0 and batch.total_seqs_num_prefill == 1
        assert batch.num_spec_step == 0

    def test_a_mixed_step_keeps_the_decode_width(self, seq_factory):
        sched = self._sched(3)
        decode = seq_factory([1, 2, 3, 4])
        sched.add(decode)
        sched.schedule()
        decode.num_cached_tokens = decode.num_prompt_tokens
        decode.append_token(99)
        sched.add(seq_factory(list(range(10, 20))))
        batch, _ = sched.schedule()
        assert batch.is_mixed and batch.num_spec_step == 3

    def test_mixed_step_fills_the_budget_exactly(self, seq_factory):
        sched = self._sched(3)
        decode = seq_factory([1, 2, 3, 4])
        sched.add(decode)
        sched.schedule()  # prefill
        decode.num_cached_tokens = decode.num_prompt_tokens
        decode.append_token(99)
        sched.add(seq_factory(list(range(10, 40))))  # 30-token prompt: chunked
        batch, _ = sched.schedule()
        assert batch.is_mixed
        # [prefill chunk | decode row]; the decode row forwards anchor + 3.
        assert batch.num_scheduled_tokens[1] == 4
        # 16 - one reserved row of 4 = 12 for prefill, and nothing left over.
        assert batch.num_scheduled_tokens[0] == 12
        assert batch.total_tokens_num == 16


def _record_owed(scheduler, batch):
    """`_record_routes_owed` as `postprocess` calls it, with the running index."""
    scheduler._record_routes_owed(batch, {seq.id: seq for seq in scheduler.running})


def _routed_output(routed_experts=None, **kwargs):
    """A `ScheduledBatchOutput` carrying a routes patch, set the way the
    runner sets it with R3 on: on every output, None when there is no patch."""
    output = ScheduledBatchOutput(**kwargs)
    output.routed_experts = routed_experts
    return output


class TestRoutedExpertPatches:
    @pytest.fixture
    def scheduler(self, scheduler):
        """Patches reach `postprocess` only with R3 on."""
        scheduler._return_routed_experts = True
        return scheduler

    def _output(self, seq_id, tokens, routed=None):
        return _routed_output(
            req_ids=[seq_id],
            token_ids=[tuple(tokens)],
            num_rejected=None,
            num_bonus=None,
            draft_token_ids=None,
            routed_experts=routed,
        )

    @staticmethod
    def _patch(*segments):
        """``(req_id, start, rows)`` segments as one step's batch-order patch."""
        from atom.model_ops.fused_moe.routed_experts_capturer import (
            RoutedExpertsPatch,
        )

        lens = [len(rows) for _, _, rows in segments]
        return RoutedExpertsPatch(
            np.asarray([r for r, _, _ in segments], np.int64),
            np.asarray([s for _, s, _ in segments], np.int64),
            np.concatenate([[0], np.cumsum(lens)]).astype(np.int64),
            np.concatenate([rows for _, _, rows in segments]),
        )

    def test_postprocess_merges_contiguous_patches(self, scheduler, seq_factory):
        seq = seq_factory([1, 2, 3, 4])
        scheduler.add(seq)
        scheduler.schedule()
        first = np.arange(8, dtype=np.int16).reshape(4, 1, 2)
        scheduler.postprocess(
            list(scheduler.running),
            self._output(seq.id, [10], self._patch((seq.id, 0, first))),
        )
        np.testing.assert_array_equal(seq.routed_experts, first)
        nxt = np.array([[[8, 9]]], dtype=np.int16)
        scheduler.postprocess(
            list(scheduler.running),
            self._output(seq.id, [11], self._patch((seq.id, 4, nxt))),
        )
        assert seq.routed_expert_rows == 5
        np.testing.assert_array_equal(seq.routed_experts[4:], nxt)

    def test_postprocess_deferred_overlap_overwrites_last_row(
        self, scheduler, seq_factory
    ):
        seq = seq_factory([1, 2, 3, 4])
        scheduler.add(seq)
        scheduler.schedule()
        first = np.arange(8, dtype=np.int16).reshape(4, 1, 2)
        scheduler.postprocess(
            list(scheduler.running),
            self._output(seq.id, [10], self._patch((seq.id, 0, first))),
        )
        nxt = np.array([[[80, 81], [82, 83]]], dtype=np.int16).reshape(2, 1, 2)
        start = seq.routed_expert_rows - 1
        scheduler.postprocess(
            list(scheduler.running),
            self._output(seq.id, [11], self._patch((seq.id, start, nxt))),
        )
        assert seq.routed_expert_rows == 5
        np.testing.assert_array_equal(seq.routed_experts[:3], first[:3])
        np.testing.assert_array_equal(seq.routed_experts[3:], nxt)

    def test_postprocess_gap_raises(self, scheduler, seq_factory):
        sp = SamplingParams(ignore_eos=True, max_tokens=100)
        seq = seq_factory([1, 2, 3, 4], sampling_params=sp)
        scheduler.add(seq)
        scheduler.schedule()
        zeros = np.zeros((2, 1, 1), dtype=np.int16)
        scheduler.postprocess(
            list(scheduler.running),
            self._output(seq.id, [10], self._patch((seq.id, 0, zeros))),
        )
        with pytest.raises(RuntimeError, match="were never returned"):
            scheduler.postprocess(
                list(scheduler.running),
                self._output(
                    seq.id,
                    [11],
                    self._patch((seq.id, 4, np.ones((1, 1, 1), np.int16))),
                ),
            )

    def test_postprocess_applies_each_segment_in_order(self, scheduler, seq_factory):
        """Two requests in one step, plus a prefix segment ahead of a step one."""
        a = seq_factory([1, 2, 3, 4])
        b = seq_factory([5, 6, 7, 8])
        scheduler.add(a)
        scheduler.add(b)
        scheduler.schedule()
        rows = np.arange(12, dtype=np.int16).reshape(6, 1, 2)
        patch = self._patch(
            (a.id, 0, rows[:2]), (b.id, 0, rows[2:5]), (b.id, 3, rows[5:])
        )
        scheduler.postprocess(
            list(scheduler.running),
            _routed_output(
                req_ids=[a.id, b.id],
                token_ids=[(10,), (11,)],
                num_rejected=None,
                num_bonus=None,
                draft_token_ids=None,
                routed_experts=patch,
            ),
        )
        np.testing.assert_array_equal(a.routed_experts, rows[:2])
        np.testing.assert_array_equal(b.routed_experts, rows[2:])

    def test_prefix_hit_plans_cached_range_once(self, scheduler, seq_factory):
        seq = seq_factory([1, 2, 3, 4, 5, 6])
        seq.type = SequenceType.PREFILL
        batch = ScheduledBatch(
            seqs={seq.id: seq},
            num_scheduled_tokens=[2],
            total_tokens_num=2,
            total_seqs_num=1,
            num_cached_tokens=[4],
        )
        scheduler._plan_routed_experts(batch, {seq.id: seq})
        assert batch.routed_prefix_ranges == [(0, 0, 4)]
        assert seq.routed_forwarded_end == 6
        again = ScheduledBatch(
            seqs={seq.id: seq},
            num_scheduled_tokens=[2],
            total_tokens_num=2,
            total_seqs_num=1,
            num_cached_tokens=[4],
        )
        scheduler._plan_routed_experts(again, {seq.id: seq})
        assert again.routed_prefix_ranges is None
        assert "routed_prefix_ranges" not in vars(again)

    def test_chunked_prefill_plans_no_prefix(self, scheduler, seq_factory):
        seq = seq_factory([1, 2, 3, 4, 5, 6])
        seq.type = SequenceType.PREFILL
        for cached in (0, 3):
            batch = ScheduledBatch(
                seqs={seq.id: seq},
                num_scheduled_tokens=[3],
                total_tokens_num=3,
                total_seqs_num=1,
                num_cached_tokens=[cached],
            )
            scheduler._plan_routed_experts(batch, {seq.id: seq})
            assert batch.routed_prefix_ranges is None
        assert seq.routed_forwarded_end == 6

    def test_route_fields_stay_off_per_step_pickles_without_routes(
        self, mock_config, seq_factory
    ):
        """With R3 off, the batch sent to each TP worker and the output sent
        back carry no route attributes, so their pickles match main's."""
        scheduler = Scheduler(mock_config)
        assert not scheduler._return_routed_experts
        seq = seq_factory([1, 2, 3, 4])
        scheduler.add(seq)
        batch, _ = scheduler.schedule()
        output = ScheduledBatchOutput(
            req_ids=[seq.id],
            token_ids=[(10,)],
            num_rejected=None,
            num_bonus=None,
            draft_token_ids=None,
        )

        assert "routed_prefix_ranges" not in vars(batch)
        assert "routed_epochs" not in vars(batch)
        assert "routed_experts" not in vars(output)
        assert batch.routed_prefix_ranges is None

    def test_postprocess_overlap_then_trim_on_finish(self, scheduler, seq_factory):
        seq = seq_factory([1, 2, 3, 4])
        scheduler.add(seq)
        scheduler.schedule()
        scheduler.postprocess(
            list(scheduler.running),
            self._output(
                seq.id,
                [10],
                self._patch((seq.id, 0, np.arange(8, dtype=np.int16).reshape(4, 1, 2))),
            ),
        )
        replacement = np.array([[[1, 1], [2, 2]]], dtype=np.int16).reshape(2, 1, 2)
        scheduler.postprocess(
            list(scheduler.running),
            self._output(seq.id, [11], self._patch((seq.id, 1, replacement))),
        )
        # The overlap rewrites rows 1-2 and keeps row 3.
        assert seq.routed_expert_rows == 4
        np.testing.assert_array_equal(seq.routed_experts[1:3], replacement)
        decode = np.array([[[7, 7]], [[8, 8]]], dtype=np.int16)
        finished = scheduler.postprocess(
            list(scheduler.running),
            self._output(seq.id, [2], self._patch((seq.id, 4, decode))),
        )
        assert finished[0].leave_reason == "eos"
        # 4 prompt tokens + 10, 11, eos: num_tokens = 7, so finish keeps 6 rows.
        assert seq.routed_expert_rows == 6
        np.testing.assert_array_equal(seq.routed_experts[1:3], replacement)
        np.testing.assert_array_equal(seq.routed_experts[4:], decode)

    def test_postprocess_trim_overlong_routes_on_eos(self, scheduler, seq_factory):
        seq = seq_factory([1, 2, 3, 4])
        scheduler.add(seq)
        scheduler.schedule()
        # 8 route rows, then EOS: num_tokens becomes 5, keep 4.
        extra = np.arange(16, dtype=np.int16).reshape(8, 1, 2)
        finished = scheduler.postprocess(
            list(scheduler.running),
            self._output(seq.id, [2], self._patch((seq.id, 0, extra))),
        )
        assert finished[0].leave_reason == "eos"
        assert seq.routed_experts.shape[0] == seq.num_tokens - 1

    def test_preempt_drops_accumulated_routes(self, scheduler, seq_factory):
        """Preemption clears held rows so an early finish after a weight sync
        cannot return old-weight routes past what the resume has rewritten."""
        sp = SamplingParams(ignore_eos=True, max_tokens=100)
        seq = seq_factory([1, 2, 3, 4], sampling_params=sp)
        scheduler.add(seq)
        scheduler.schedule()
        rows = np.arange(8, dtype=np.int16).reshape(4, 1, 2)
        scheduler.postprocess(
            list(scheduler.running),
            self._output(seq.id, [10], self._patch((seq.id, 0, rows))),
        )
        # Production always removes from ``running`` before ``preempt()``.
        scheduler.running.remove(seq)
        assert scheduler.preempt(seq)
        assert seq.routed_expert_rows == 0
        assert seq.routed_experts is None or seq.routed_experts.shape[0] == 0

    def _preempted_mid_recompute(self, seq_factory):
        """A request preempted after decoding, resumed by one recompute chunk
        (its rows held on the device), then left partial: the next chunk is
        held back, as the prefill delayer does."""
        scheduler = self._chunked_r3_scheduler()
        sp = SamplingParams(ignore_eos=True, max_tokens=100)
        seq = seq_factory([1, 2, 3, 4], sampling_params=sp)
        scheduler.add(seq)
        batch, seqs = scheduler.schedule()
        scheduler.postprocess(
            list(seqs.values()),
            self._output(
                seq.id, [10], self._patch((seq.id, 0, np.zeros((4, 1, 2), np.int16)))
            ),
            batch=batch,
        )
        for token in range(11, 18):
            batch, seqs = scheduler.schedule()
            start = seq.routed_expert_rows
            need = max(seq.num_tokens - 1 - start, 1)
            scheduler.postprocess(
                list(seqs.values()),
                self._output(
                    seq.id,
                    [token],
                    self._patch((seq.id, start, np.zeros((need, 1, 2), np.int16))),
                ),
                batch=batch,
            )
        scheduler.running.remove(seq)
        assert scheduler.preempt(seq)
        batch, seqs = scheduler.schedule()
        scheduler.postprocess(
            list(seqs.values()), self._tokenless(batch.req_ids), batch=batch
        )
        assert seq.is_partial_prefill
        assert seq.routed_forwarded_end > seq.num_prompt_tokens
        return scheduler, seq

    def _held_rows(self, seq):
        """The resumed chunk's held rows, as the next copy carries them."""
        patch = self._patch(
            (seq.id, 0, np.zeros((seq.routed_forwarded_end, 1, 2), np.int16))
        )
        return patch._replace(epochs=np.asarray([seq.routed_epoch], np.int64))

    def test_abort_mid_recompute_after_preempt_does_not_raise(self, seq_factory):
        """Aborted while the next recompute chunk is held back: the routes stop
        at what was forwarded, short of ``num_tokens - 1``, without raising
        into the engine loop."""
        scheduler, seq = self._preempted_mid_recompute(seq_factory)
        # A step without this request (its chunk held) carries the held rows.
        scheduler.postprocess(
            list(scheduler.running), self._routes_only(self._held_rows(seq))
        )
        seq.status = SequenceStatus.ABORTED
        finished = scheduler.postprocess(
            list(scheduler.running), self._routes_only(None)
        )
        assert finished == [seq]
        assert seq.leave_reason == "aborted"
        assert seq.routed_expert_rows == seq.routed_forwarded_end
        assert seq.routed_expert_rows < seq.num_tokens - 1

    def test_lost_recompute_rows_still_raise(self, seq_factory):
        """The same abort with the held rows never delivered and nothing owed
        is a lost patch, and still raises."""
        scheduler, seq = self._preempted_mid_recompute(seq_factory)
        scheduler.postprocess(list(scheduler.running), self._routes_only(None))
        scheduler.postprocess(list(scheduler.running), self._routes_only(None))
        assert seq.routed_owed_from is None
        seq.status = SequenceStatus.ABORTED
        with pytest.raises(RuntimeError, match="rows"):
            scheduler.postprocess(list(scheduler.running), self._routes_only(None))

    @staticmethod
    def _chunked_r3_scheduler():
        """Chunks of 6 tokens, so a 10+ token prompt starts with a pure middle
        chunk; R3 on."""
        return Scheduler(
            MockConfig(
                max_num_batched_tokens=6,
                num_kvcache_blocks=200,
                kv_cache_block_size=4,
                enable_chunked_prefill=True,
                enable_return_routed_experts=True,
            )
        )

    @staticmethod
    def _tokenless(req_ids, patch=None):
        """What a step's forward hands postprocess with no sampled ids: a pure
        middle chunk's (no patch: the runner holds its rows), or a step's that
        carries routes only."""
        return _routed_output(
            req_ids=list(req_ids),
            token_ids=[],
            num_rejected=None,
            num_bonus=None,
            draft_token_ids=None,
            routed_experts=patch,
        )

    def test_middle_chunk_rows_arrive_with_the_next_output(self, seq_factory):
        """A pure middle chunk returns no output: the runner holds its rows,
        and they ride the next step's copy ahead of that step's segment."""
        from atom.model_ops.fused_moe.routed_experts_capturer import (
            merge_routed_patches,
        )

        scheduler = self._chunked_r3_scheduler()
        seq = seq_factory(list(range(10)))
        scheduler.add(seq)
        middle, seqs = scheduler.schedule()
        scheduler.postprocess(
            seqs.values(), self._tokenless(middle.req_ids), batch=middle
        )
        assert seq.routed_expert_rows == 0
        assert seq.is_partial_prefill is True

        last, seqs = scheduler.schedule()
        held = np.arange(12, dtype=np.int16).reshape(6, 1, 2)
        own = np.arange(12, 20, dtype=np.int16).reshape(4, 1, 2)
        patch = merge_routed_patches(
            [self._patch((seq.id, 0, held)), self._patch((seq.id, 6, own))]
        )
        scheduler.postprocess(
            seqs.values(), self._output(seq.id, [10], patch), batch=last
        )
        np.testing.assert_array_equal(seq.routed_experts[:6], held)
        np.testing.assert_array_equal(seq.routed_experts[6:10], own)

    def test_abort_does_not_clear_accumulated_routes(self, scheduler, seq_factory):
        seq = seq_factory([1, 2, 3, 4])
        scheduler.add(seq)
        scheduler.schedule()
        rows = np.arange(8, dtype=np.int16).reshape(4, 1, 2)
        scheduler.postprocess(
            list(scheduler.running),
            self._output(seq.id, [10], self._patch((seq.id, 0, rows))),
        )
        seq.status = SequenceStatus.ABORTED
        finished = scheduler.postprocess(
            list(scheduler.running),
            _routed_output(
                req_ids=[],
                token_ids=[],
                num_rejected=None,
                num_bonus=None,
                draft_token_ids=None,
            ),
        )
        assert finished == [seq]
        np.testing.assert_array_equal(seq.routed_experts, rows)

    def test_abort_trims_overlong_routes_and_freezes_them(self, scheduler, seq_factory):
        seq = seq_factory([1, 2, 3, 4])
        scheduler.add(seq)
        scheduler.schedule()
        extra = np.arange(16, dtype=np.int16).reshape(8, 1, 2)
        scheduler.postprocess(
            list(scheduler.running),
            self._output(seq.id, [10], self._patch((seq.id, 0, extra))),
        )
        seq.status = SequenceStatus.ABORTED
        finished = scheduler.postprocess(
            list(scheduler.running),
            _routed_output(
                req_ids=[],
                token_ids=[],
                num_rejected=None,
                num_bonus=None,
                draft_token_ids=None,
            ),
        )
        assert finished == [seq]
        routes = seq.routed_experts
        assert routes.shape[0] == seq.num_tokens - 1
        assert np.shares_memory(routes, seq.routed_experts)
        assert not routes.flags.writeable

    @staticmethod
    def _routes_only(patch):
        """A deferred step's late output: routes, no sampled row for the seq."""
        return _routed_output(
            req_ids=[],
            token_ids=[],
            num_rejected=None,
            num_bonus=None,
            draft_token_ids=None,
            routed_experts=patch,
        )

    def test_patch_from_before_preemption_is_dropped_after_resume(self, seq_factory):
        """A chunk scheduled before `preempt_running` reports after the request
        is running again. Its rows are from a forward the request no longer
        owes (on old weights, after a weight sync): only the resumed
        forward's rows land."""
        scheduler = self._chunked_r3_scheduler()
        seq = seq_factory(list(range(10)))
        scheduler.add(seq)
        first, seqs = scheduler.schedule()
        assert "routed_epochs" not in vars(first)
        scheduler.postprocess(
            seqs.values(), self._tokenless(first.req_ids), batch=first
        )
        assert seq.routed_forwarded_end == 6

        assert scheduler.preempt_running() == 1
        assert seq.routed_forwarded_end == 0 and seq.routed_epoch == 1

        resumed, seqs = scheduler.schedule()
        assert resumed.routed_epochs == [1]
        stale = self._patch((seq.id, 0, np.full((6, 1, 2), 7, dtype=np.int16)))
        scheduler.postprocess(
            seqs.values(), self._tokenless(resumed.req_ids, stale), batch=resumed
        )
        assert seq.routed_expert_rows == 0

        rows = np.arange(12, dtype=np.int16).reshape(6, 1, 2)
        fresh = self._patch((seq.id, 0, rows))._replace(epochs=np.array([1]))
        scheduler.postprocess(seqs.values(), self._tokenless((), fresh))
        np.testing.assert_array_equal(seq.routed_experts, rows)

    def test_resume_with_a_prefix_hit_rereads_the_rows_it_holds(self, seq_factory):
        """After a preemption the cached blocks a request resumes on may hold
        a newer forward's KV (after a weight sync, another request's or its
        own recompute), so a hit's rows are read from them again even where
        the request already holds rows."""
        scheduler = Scheduler(
            MockConfig(
                num_kvcache_blocks=100,
                kv_cache_block_size=4,
                enable_prefix_caching=True,
                enable_return_routed_experts=True,
            )
        )
        sp = SamplingParams(ignore_eos=True, max_tokens=100)
        seq = seq_factory(list(range(10, 22)), sampling_params=sp)
        scheduler.add(seq)
        prefill, seqs = scheduler.schedule()
        rows = np.arange(24, dtype=np.int16).reshape(12, 1, 2)
        scheduler.postprocess(
            seqs.values(),
            self._output(seq.id, [5], self._patch((seq.id, 0, rows))),
            batch=prefill,
        )
        assert seq.routed_expert_rows == 12

        assert scheduler.preempt_running() == 1
        assert seq.routed_forwarded_end == 0
        resumed, _ = scheduler.schedule()
        hit = seq.num_cached_tokens
        assert hit > 0
        assert resumed.routed_prefix_ranges == [(0, 0, hit)]

    @pytest.mark.parametrize("preemption", ["kv_change", "memory_pressure"])
    def test_held_patch_from_before_preemption_does_not_crash_resume(
        self, seq_factory, preemption
    ):
        """The first chunk's rows are in flight and the middle chunk's held by
        the runner when the request is preempted. The first patch arrives while
        it waits and is dropped; the held one arrives once it is running again,
        starting past the rows it holds. That used to raise in postprocess."""
        scheduler = self._chunked_r3_scheduler()
        seq = seq_factory(list(range(20)))
        scheduler.add(seq)
        for _ in range(2):
            batch, seqs = scheduler.schedule()
            scheduler.postprocess(
                seqs.values(), self._tokenless(batch.req_ids), batch=batch
            )
        assert seq.routed_forwarded_end == 12

        if preemption == "kv_change":
            assert scheduler.preempt_running() == 1
        else:
            assert scheduler._preempt_one_running(seq)
        assert seq.status == SequenceStatus.WAITING

        # Another request's output step: the first chunk's rows, seq waiting.
        first = np.full((6, 1, 2), 1, dtype=np.int16)
        scheduler.postprocess([], self._tokenless((), self._patch((seq.id, 0, first))))
        assert seq.routed_expert_rows == 0

        resumed, seqs = scheduler.schedule()
        assert list(resumed.req_ids) == [seq.id]
        held = np.full((6, 1, 2), 2, dtype=np.int16)
        scheduler.postprocess(
            seqs.values(),
            self._tokenless(resumed.req_ids, self._patch((seq.id, 6, held))),
            batch=resumed,
        )
        assert seq.routed_expert_rows == 0

    def test_patch_in_flight_at_abort_is_dropped(self, scheduler, seq_factory):
        """Finishing freezes the routes; a step that reports afterwards
        cannot change what the caller was handed."""
        seq = seq_factory([1, 2, 3, 4])
        scheduler.add(seq)
        prefill, _ = scheduler.schedule()
        rows = np.arange(8, dtype=np.int16).reshape(4, 1, 2)
        scheduler.postprocess(
            list(scheduler.running),
            self._output(seq.id, [10], self._patch((seq.id, 0, rows))),
            batch=prefill,
        )
        decode, _ = scheduler.schedule()
        in_flight = list(scheduler.running)
        seq.status = SequenceStatus.ABORTED
        assert scheduler.postprocess(
            in_flight, self._routes_only(None), batch=decode
        ) == [seq]
        frozen = seq.routed_experts

        late = np.full((1, 1, 2), 9, dtype=np.int16)
        scheduler.postprocess(
            in_flight, self._routes_only(self._patch((seq.id, 4, late)))
        )
        assert np.shares_memory(seq.routed_experts, frozen)
        np.testing.assert_array_equal(seq.routed_experts, rows)

    def test_short_routes_at_a_normal_finish_raise(self, scheduler, seq_factory):
        """With nothing owed, fewer than ``num_tokens - 1`` rows are rows lost."""
        seq = seq_factory([1, 2, 3, 4])
        seq.routed_forwarded_end = 4
        seq.apply_routed_expert_patch(0, np.zeros((2, 1, 2), dtype=np.int16))
        with pytest.raises(RuntimeError, match="2 of 4 rows"):
            scheduler._mark_finished(seq, "eos", 5)

    @pytest.mark.parametrize("reason", ["eos", "aborted", "structured_output_error"])
    def test_short_routes_are_allowed_only_where_a_forward_owes_them(
        self, scheduler, seq_factory, reason
    ):
        """The exemption is the owed range, whatever the finish reason: rows
        owed by an in-flight forward may be missing, rows before it may not."""
        seq = seq_factory([1, 2, 3, 4])
        seq.routed_forwarded_end = 4
        seq.apply_routed_expert_patch(0, np.zeros((2, 1, 2), dtype=np.int16))
        # The in-flight forward starts at the final token's position: rows
        # 2..3 belonged to a step that already reported.
        seq.routed_owed_from = 4
        with pytest.raises(RuntimeError, match="2 of 4 rows"):
            scheduler._mark_finished(seq, reason, 5)

        seq = seq_factory([1, 2, 3, 4])
        seq.routed_forwarded_end = 4
        seq.apply_routed_expert_patch(0, np.zeros((2, 1, 2), dtype=np.int16))
        seq.routed_owed_from = 2
        scheduler._mark_finished(seq, reason, 5)
        assert seq.routed_expert_rows == 2

    def test_a_partly_forwarded_prompt_expects_only_its_forwarded_rows(
        self, scheduler, seq_factory
    ):
        """Mid-prefill, positions past ``routed_forwarded_end`` never ran: a
        finish returns the forwarded rows, but a forwarded chunk whose rows
        never arrived is still rows lost."""
        seq = seq_factory(list(range(10)))
        seq.routed_forwarded_end = 6
        seq.apply_routed_expert_patch(0, np.zeros((6, 1, 2), dtype=np.int16))
        scheduler._mark_finished(seq, "aborted", 10)
        assert seq.routed_expert_rows == 6

        seq = seq_factory(list(range(10)))
        seq.routed_forwarded_end = 6
        seq.apply_routed_expert_patch(0, np.zeros((3, 1, 2), dtype=np.int16))
        with pytest.raises(RuntimeError, match="3 of 6 rows"):
            scheduler._mark_finished(seq, "aborted", 10)

    def test_abort_between_prefill_chunks_returns_the_forwarded_rows(self, seq_factory):
        """A long prompt's first chunk reports with another request's output,
        a step that leaves the prompt out. Aborting it before its next chunk
        returns that chunk's rows instead of stopping the engine."""
        scheduler = Scheduler(
            MockConfig(
                max_num_batched_tokens=6,
                num_kvcache_blocks=100,
                kv_cache_block_size=4,
                enable_chunked_prefill=True,
            )
        )
        scheduler._return_routed_experts = True
        sp = SamplingParams(ignore_eos=True, max_tokens=100)
        short = seq_factory([1, 2, 3], sampling_params=sp)
        scheduler.add(short)
        prefill, _ = scheduler.schedule()
        scheduler.postprocess(
            list(scheduler.running),
            self._output(
                short.id,
                [10],
                self._patch((short.id, 0, np.zeros((3, 1, 2), np.int16))),
            ),
            batch=prefill,
        )

        long = seq_factory(list(range(20)), sampling_params=sp)
        scheduler.add(long)
        first_chunk, _ = scheduler.schedule()
        forwarded = long.routed_forwarded_end
        assert 0 < forwarded < long.num_prompt_tokens - 1
        # A pure middle chunk: no sampled token, and its rows stay on the
        # device for the next step's copy.
        scheduler.postprocess(
            list(scheduler.running),
            _routed_output(
                req_ids=[long.id],
                token_ids=[],
                num_rejected=None,
                num_bonus=None,
                draft_token_ids=None,
            ),
            batch=first_chunk,
        )
        assert long.is_partial_prefill
        assert long.routed_owed_from == 0

        # Decode steps for `short` alone. The first one's copy takes `long`'s
        # held chunk rows, so they are owed until the second one's output,
        # which carries them; after it nothing is owed for `long`.
        decode_only = ScheduledBatch(
            seqs={short.id: short},
            num_scheduled_tokens=[1],
            total_tokens_num=1,
            total_seqs_num=1,
            num_cached_tokens=[short.num_tokens - 1],
        )
        chunk = np.ones((forwarded, 1, 2), np.int16)

        def short_output(token, *segments):
            return _routed_output(
                req_ids=[short.id],
                token_ids=[(token,)],
                num_rejected=None,
                num_bonus=None,
                draft_token_ids=None,
                routed_experts=self._patch(*segments),
            )

        scheduler.postprocess(
            list(scheduler.running),
            short_output(11, (short.id, 3, np.zeros((1, 1, 2), np.int16))),
            batch=decode_only,
        )
        assert long.routed_owed_from == 0
        assert long.routed_expert_rows == 0
        scheduler.postprocess(
            list(scheduler.running),
            short_output(
                12,
                (long.id, 0, chunk),
                (short.id, 4, np.zeros((1, 1, 2), np.int16)),
            ),
            batch=decode_only,
        )
        assert long.routed_owed_from is None
        assert long.routed_expert_rows == forwarded

        assert scheduler.abort_request(long.id)
        finished = scheduler.postprocess(
            list(scheduler.running), self._routes_only(None), batch=decode_only
        )
        assert long in finished
        assert long.leave_reason == "aborted"
        np.testing.assert_array_equal(long.routed_experts, chunk)

    def test_structured_error_while_prefill_routes_are_in_flight(
        self, scheduler, seq_factory
    ):
        """Deferred output: a grammar that fails on prefill step N is reported
        with step N-1's output, before step N's routes arrive. The request
        finishes with what arrived instead of stopping the engine."""
        seq = seq_factory([1, 2, 3, 4])
        scheduler.add(seq)
        batch, _ = scheduler.schedule()
        out = _routed_output(
            req_ids=[],
            token_ids=[],
            num_rejected=None,
            num_bonus=None,
            draft_token_ids=None,
            constraint_errors={seq.id: "grammar compile failed"},
        )
        finished = scheduler.postprocess(list(scheduler.running), out, batch=batch)
        assert finished == [seq]
        assert seq.leave_reason == "structured_output_error"
        assert seq.routed_expert_rows == 0

    def test_owed_routes_follow_the_runner_output_rule(self, scheduler, seq_factory):
        """An output carries the previous copy. A middle chunk queues none: its
        rows wait on the device for the next step's copy, and stay owed until
        the output after it."""
        seq = seq_factory(list(range(10)))
        seq.type = SequenceType.PREFILL
        scheduler.running.append(seq)

        def chunk(cached, n, final):
            return ScheduledBatch(
                seqs={seq.id: seq},
                num_scheduled_tokens=[n],
                total_tokens_num=n,
                total_seqs_num=1,
                total_seqs_num_prefill=1,
                num_cached_tokens=[cached],
                is_final_chunk=[final],
            )

        first = chunk(0, 4, False)
        assert not first.produces_output()
        _record_owed(scheduler, first)
        assert (seq.routed_owed_from, seq.routed_held_from) == (0, 0)
        # A second middle chunk: chunk 0's routes are still on the device.
        _record_owed(scheduler, chunk(4, 3, False))
        assert (seq.routed_owed_from, seq.routed_held_from) == (0, 0)
        # The final chunk's copy takes both held chunks with its own rows, so
        # all three stay owed until the next output.
        _record_owed(scheduler, chunk(7, 3, True))
        assert (seq.routed_owed_from, seq.routed_held_from) == (0, None)
        # A DP dummy step's output carries that copy.
        _record_owed(scheduler, None)
        assert seq.routed_owed_from is None

    def test_held_routes_stay_owed_past_a_step_that_leaves_them_out(
        self, scheduler, seq_factory
    ):
        """A step with output that does not run the held request still
        carries its held rows in its copy; they are owed until the output
        after it, and a DP dummy's copy carries them the same way."""
        seq = seq_factory(list(range(10)))
        seq.type = SequenceType.PREFILL
        other = seq_factory([1, 2, 3])
        scheduler.running.extend([seq, other])
        middle = ScheduledBatch(
            seqs={seq.id: seq},
            num_scheduled_tokens=[4],
            total_tokens_num=4,
            total_seqs_num=1,
            total_seqs_num_prefill=1,
            num_cached_tokens=[0],
            is_final_chunk=[False],
        )
        _record_owed(scheduler, middle)
        decode_other = ScheduledBatch(
            seqs={other.id: other},
            num_scheduled_tokens=[1],
            total_tokens_num=1,
            total_seqs_num=1,
            num_cached_tokens=[2],
        )
        _record_owed(scheduler, decode_other)
        assert (seq.routed_owed_from, seq.routed_held_from) == (0, None)
        _record_owed(scheduler, decode_other)
        assert seq.routed_owed_from is None

        _record_owed(scheduler, middle)
        _record_owed(scheduler, None)
        assert (seq.routed_owed_from, seq.routed_held_from) == (0, None)
        _record_owed(scheduler, None)
        assert seq.routed_owed_from is None

    def test_preempt_clears_owed_routes(self, scheduler, seq_factory):
        sp = SamplingParams(ignore_eos=True, max_tokens=100)
        seq = seq_factory([1, 2, 3, 4], sampling_params=sp)
        scheduler.add(seq)
        batch, _ = scheduler.schedule()
        scheduler.postprocess(
            list(scheduler.running), self._routes_only(None), batch=batch
        )
        assert seq.routed_owed_from == 0
        seq.routed_held_from = 0
        assert scheduler.preempt(seq)
        assert seq.routed_owed_from is None
        assert seq.routed_held_from is None

    def test_patch_for_a_request_no_longer_running_is_dropped(self, caplog):
        """Rows are matched by request id, never by position; a request that
        left ``running`` (one per finished request under deferred output) is
        dropped without logging."""
        live = mock.Mock(routed_epoch=0)
        with caplog.at_level(logging.DEBUG, logger="atom"):
            Scheduler._apply_routed_experts_patch(
                {7: live},
                self._patch(
                    (42, 0, np.zeros((3, 1, 2), np.int16)),
                    (7, 5, np.ones((1, 1, 2), np.int16)),
                ),
            )
        assert not caplog.records
        live.apply_routed_expert_patch.assert_called_once()
        start, rows = live.apply_routed_expert_patch.call_args.args
        assert start == 5
        np.testing.assert_array_equal(rows, np.ones((1, 1, 2), np.int16))

    @pytest.mark.parametrize("mtp_k,accepted", [(1, 0), (2, 1), (3, 3)])
    def test_verify_steps_keep_only_accepted_positions(
        self, mtp_k, accepted, seq_factory
    ):
        """Each verify step forwards an anchor plus `mtp_k` drafts; the rows of
        rejected drafts are trimmed, so routes stay `num_tokens - 1` long."""
        spec = TestPreemptStripsExactlyThePlaceholders
        sched = spec()._sched(mtp_k)
        sched._return_routed_experts = True
        prompt = [5, 6, 7, 8]
        seq = seq_factory(prompt)
        sched.add(seq)
        sched.schedule()
        expected = np.arange(4, dtype=np.int16).reshape(4, 1, 1)
        prefill = spec._deferred_prefill_output()
        prefill.routed_experts = self._patch((seq.id, 0, expected))
        sched.postprocess(list(sched.running), prefill)

        real = []
        for step in range(3):
            sched.schedule()
            tokens = [200 + 10 * step + i for i in range(accepted + 1)]
            real += tokens
            verify = (100 * (step + 1) + np.arange(mtp_k + 1)).astype(np.int16)
            verify = verify.reshape(-1, 1, 1)
            out = spec._verify_output(seq.id, tokens, mtp_k - accepted, mtp_k)
            out.routed_experts = self._patch((seq.id, seq.routed_expert_rows, verify))
            sched.postprocess(list(sched.running), out)

            keep = len(prompt) + len(real) - 1
            expected = np.concatenate([expected, verify])[:keep]
            assert seq.routed_expert_rows == keep
            np.testing.assert_array_equal(seq.routed_experts, expected)
