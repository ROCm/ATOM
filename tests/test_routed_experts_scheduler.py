# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Routed-expert replay through the scheduler: what each step is asked to
return, and how its routes reach their requests."""

import logging

import numpy as np
import pytest
import test_scheduler
from conftest import MockConfig
from routed_experts_helpers import routes_patch

from atom.model_engine.routed_experts import (
    RoutedExpertsSchedulerHook,
    request_routes,
)
from atom.model_engine.scheduler import (
    ScheduledBatch,
    ScheduledBatchOutput,
    Scheduler,
)
from atom.model_engine.sequence import SequenceStatus, SequenceType
from atom.model_ops.fused_moe.routed_experts_capturer import merge_routed_patches
from atom.sampling_params import SamplingParams


def _with_replay(scheduler):
    """``scheduler`` as `EngineCore` sets it up with R3 on."""
    scheduler.output_hooks = (RoutedExpertsSchedulerHook(),)
    return scheduler


def _record_owed(scheduler, batch):
    """What `postprocess` records of a step whose output has no routes."""
    (hook,) = scheduler.output_hooks
    hook.on_output(batch, _routed_output(), scheduler.running)


def _routed_output(req_ids=(), token_ids=(), patch=None, **kwargs):
    """A step's output, with the routes patch its runner hook attached."""
    output = ScheduledBatchOutput(
        req_ids=list(req_ids),
        token_ids=list(token_ids),
        num_rejected=None,
        num_bonus=None,
        draft_token_ids=None,
        **kwargs,
    )
    output.extra_output = patch
    return output


class TestRoutedExpertPatches:
    @pytest.fixture
    def scheduler(self, scheduler):
        """Patches reach `postprocess` only with R3 on."""
        return _with_replay(scheduler)

    def _output(self, seq_id, tokens, routed=None):
        return _routed_output(
            req_ids=[seq_id],
            token_ids=[tuple(tokens)],
            patch=routed,
        )

    def test_postprocess_merges_contiguous_patches(self, scheduler, seq_factory):
        seq = seq_factory([1, 2, 3, 4])
        scheduler.add(seq)
        scheduler.schedule()
        first = np.arange(8, dtype=np.int16).reshape(4, 1, 2)
        scheduler.postprocess(
            list(scheduler.running),
            self._output(seq.id, [10], routes_patch((seq.id, 0, first))),
        )
        np.testing.assert_array_equal(request_routes(seq).rows, first)
        nxt = np.array([[[8, 9]]], dtype=np.int16)
        scheduler.postprocess(
            list(scheduler.running),
            self._output(seq.id, [11], routes_patch((seq.id, 4, nxt))),
        )
        assert request_routes(seq).num_rows == 5
        np.testing.assert_array_equal(request_routes(seq).rows[4:], nxt)

    def test_postprocess_deferred_overlap_overwrites_last_row(
        self, scheduler, seq_factory
    ):
        seq = seq_factory([1, 2, 3, 4])
        scheduler.add(seq)
        scheduler.schedule()
        first = np.arange(8, dtype=np.int16).reshape(4, 1, 2)
        scheduler.postprocess(
            list(scheduler.running),
            self._output(seq.id, [10], routes_patch((seq.id, 0, first))),
        )
        nxt = np.array([[[80, 81], [82, 83]]], dtype=np.int16).reshape(2, 1, 2)
        start = request_routes(seq).num_rows - 1
        scheduler.postprocess(
            list(scheduler.running),
            self._output(seq.id, [11], routes_patch((seq.id, start, nxt))),
        )
        assert request_routes(seq).num_rows == 5
        np.testing.assert_array_equal(request_routes(seq).rows[:3], first[:3])
        np.testing.assert_array_equal(request_routes(seq).rows[3:], nxt)

    def test_postprocess_gap_raises(self, scheduler, seq_factory):
        sp = SamplingParams(ignore_eos=True, max_tokens=100)
        seq = seq_factory([1, 2, 3, 4], sampling_params=sp)
        scheduler.add(seq)
        scheduler.schedule()
        zeros = np.zeros((2, 1, 1), dtype=np.int16)
        scheduler.postprocess(
            list(scheduler.running),
            self._output(seq.id, [10], routes_patch((seq.id, 0, zeros))),
        )
        with pytest.raises(RuntimeError, match="were never returned"):
            scheduler.postprocess(
                list(scheduler.running),
                self._output(
                    seq.id,
                    [11],
                    routes_patch((seq.id, 4, np.ones((1, 1, 1), np.int16))),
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
        patch = routes_patch(
            (a.id, 0, rows[:2]), (b.id, 0, rows[2:5]), (b.id, 3, rows[5:])
        )
        scheduler.postprocess(
            list(scheduler.running),
            _routed_output(
                req_ids=[a.id, b.id],
                token_ids=[(10,), (11,)],
                patch=patch,
            ),
        )
        np.testing.assert_array_equal(request_routes(a).rows, rows[:2])
        np.testing.assert_array_equal(request_routes(b).rows, rows[2:])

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
        scheduler.output_hooks[0].on_schedule(batch, {seq.id: seq})
        assert batch.extra_output.prefix_ranges == [(0, 0, 4)]
        assert request_routes(seq).forwarded_end == 6
        again = ScheduledBatch(
            seqs={seq.id: seq},
            num_scheduled_tokens=[2],
            total_tokens_num=2,
            total_seqs_num=1,
            num_cached_tokens=[4],
        )
        scheduler.output_hooks[0].on_schedule(again, {seq.id: seq})
        assert again.extra_output is None
        assert "extra_output" not in vars(again)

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
            scheduler.output_hooks[0].on_schedule(batch, {seq.id: seq})
            assert batch.extra_output is None
        assert request_routes(seq).forwarded_end == 6

    def test_route_fields_stay_off_per_step_pickles_without_routes(
        self, mock_config, seq_factory
    ):
        """With R3 off, the batch sent to each TP worker and the output sent
        back carry no route attributes, so their pickles match main's."""
        scheduler = Scheduler(mock_config)
        assert scheduler.output_hooks == ()
        seq = seq_factory([1, 2, 3, 4])
        scheduler.add(seq)
        batch, _ = scheduler.schedule()
        output = ScheduledBatchOutput([seq.id], [(10,)], None, None, None)

        for carrier in (batch, output, seq):
            assert "extra_output" not in vars(carrier)
            assert carrier.extra_output is None

    def test_postprocess_overlap_then_trim_on_finish(self, scheduler, seq_factory):
        seq = seq_factory([1, 2, 3, 4])
        scheduler.add(seq)
        scheduler.schedule()
        scheduler.postprocess(
            list(scheduler.running),
            self._output(
                seq.id,
                [10],
                routes_patch(
                    (seq.id, 0, np.arange(8, dtype=np.int16).reshape(4, 1, 2))
                ),
            ),
        )
        replacement = np.array([[[1, 1], [2, 2]]], dtype=np.int16).reshape(2, 1, 2)
        scheduler.postprocess(
            list(scheduler.running),
            self._output(seq.id, [11], routes_patch((seq.id, 1, replacement))),
        )
        # The overlap rewrites rows 1-2 and keeps row 3.
        assert request_routes(seq).num_rows == 4
        np.testing.assert_array_equal(request_routes(seq).rows[1:3], replacement)
        decode = np.array([[[7, 7]], [[8, 8]]], dtype=np.int16)
        finished = scheduler.postprocess(
            list(scheduler.running),
            self._output(seq.id, [2], routes_patch((seq.id, 4, decode))),
        )
        assert finished[0].leave_reason == "eos"
        # 4 prompt tokens + 10, 11, eos: num_tokens = 7, so finish keeps 6 rows.
        assert request_routes(seq).num_rows == 6
        np.testing.assert_array_equal(request_routes(seq).rows[1:3], replacement)
        np.testing.assert_array_equal(request_routes(seq).rows[4:], decode)

    def test_postprocess_trim_overlong_routes_on_eos(self, scheduler, seq_factory):
        seq = seq_factory([1, 2, 3, 4])
        scheduler.add(seq)
        scheduler.schedule()
        # 8 route rows, then EOS: num_tokens becomes 5, keep 4.
        extra = np.arange(16, dtype=np.int16).reshape(8, 1, 2)
        finished = scheduler.postprocess(
            list(scheduler.running),
            self._output(seq.id, [2], routes_patch((seq.id, 0, extra))),
        )
        assert finished[0].leave_reason == "eos"
        assert request_routes(seq).rows.shape[0] == seq.num_tokens - 1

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
            self._output(seq.id, [10], routes_patch((seq.id, 0, rows))),
        )
        # Production always removes from ``running`` before ``preempt()``.
        scheduler.running.remove(seq)
        assert scheduler.preempt(seq)
        assert request_routes(seq).num_rows == 0
        assert (
            request_routes(seq).rows is None or request_routes(seq).rows.shape[0] == 0
        )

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
                seq.id, [10], routes_patch((seq.id, 0, np.zeros((4, 1, 2), np.int16)))
            ),
            batch=batch,
        )
        for token in range(11, 18):
            batch, seqs = scheduler.schedule()
            start = request_routes(seq).num_rows
            need = max(seq.num_tokens - 1 - start, 1)
            scheduler.postprocess(
                list(seqs.values()),
                self._output(
                    seq.id,
                    [token],
                    routes_patch((seq.id, start, np.zeros((need, 1, 2), np.int16))),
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
        assert request_routes(seq).forwarded_end > seq.num_prompt_tokens
        return scheduler, seq

    def _held_rows(self, seq):
        """The resumed chunk's held rows, as the next copy carries them."""
        patch = routes_patch(
            (seq.id, 0, np.zeros((request_routes(seq).forwarded_end, 1, 2), np.int16))
        )
        return patch._replace(epochs=np.asarray([request_routes(seq).epoch], np.int64))

    def test_abort_mid_recompute_after_preempt_does_not_raise(self, seq_factory):
        """Aborted while the next recompute chunk is held back: the routes stop
        at what was forwarded, short of ``num_tokens - 1``, without raising
        into the engine loop."""
        scheduler, seq = self._preempted_mid_recompute(seq_factory)
        # A step without this request (its chunk held) carries the held rows.
        scheduler.postprocess(
            list(scheduler.running), self._tokenless((), self._held_rows(seq))
        )
        seq.status = SequenceStatus.ABORTED
        finished = scheduler.postprocess(list(scheduler.running), self._tokenless(()))
        assert finished == [seq]
        assert seq.leave_reason == "aborted"
        assert request_routes(seq).num_rows == request_routes(seq).forwarded_end
        assert request_routes(seq).num_rows < seq.num_tokens - 1

    def test_lost_recompute_rows_still_raise(self, seq_factory):
        """The same abort with the held rows never delivered and nothing owed
        is a lost patch, and still raises."""
        scheduler, seq = self._preempted_mid_recompute(seq_factory)
        scheduler.postprocess(list(scheduler.running), self._tokenless(()))
        scheduler.postprocess(list(scheduler.running), self._tokenless(()))
        assert request_routes(seq).owed_from is None
        seq.status = SequenceStatus.ABORTED
        with pytest.raises(RuntimeError, match="rows"):
            scheduler.postprocess(list(scheduler.running), self._tokenless(()))

    @staticmethod
    def _chunked_r3_scheduler():
        """Chunks of 6 tokens, so a 10+ token prompt starts with a pure middle
        chunk; R3 on."""
        return _with_replay(
            Scheduler(
                MockConfig(
                    max_num_batched_tokens=6,
                    num_kvcache_blocks=200,
                    kv_cache_block_size=4,
                    enable_chunked_prefill=True,
                )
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
            patch=patch,
        )

    def test_middle_chunk_rows_arrive_with_the_next_output(self, seq_factory):
        """A pure middle chunk returns no output: the runner holds its rows,
        and they ride the next step's copy ahead of that step's segment."""
        scheduler = self._chunked_r3_scheduler()
        seq = seq_factory(list(range(10)))
        scheduler.add(seq)
        middle, seqs = scheduler.schedule()
        scheduler.postprocess(
            seqs.values(), self._tokenless(middle.req_ids), batch=middle
        )
        assert request_routes(seq).num_rows == 0
        assert seq.is_partial_prefill is True

        last, seqs = scheduler.schedule()
        held = np.arange(12, dtype=np.int16).reshape(6, 1, 2)
        own = np.arange(12, 20, dtype=np.int16).reshape(4, 1, 2)
        patch = merge_routed_patches(
            [routes_patch((seq.id, 0, held)), routes_patch((seq.id, 6, own))]
        )
        scheduler.postprocess(
            seqs.values(), self._output(seq.id, [10], patch), batch=last
        )
        np.testing.assert_array_equal(request_routes(seq).rows[:6], held)
        np.testing.assert_array_equal(request_routes(seq).rows[6:10], own)

    def test_abort_does_not_clear_accumulated_routes(self, scheduler, seq_factory):
        seq = seq_factory([1, 2, 3, 4])
        scheduler.add(seq)
        scheduler.schedule()
        rows = np.arange(8, dtype=np.int16).reshape(4, 1, 2)
        scheduler.postprocess(
            list(scheduler.running),
            self._output(seq.id, [10], routes_patch((seq.id, 0, rows))),
        )
        seq.status = SequenceStatus.ABORTED
        finished = scheduler.postprocess(
            list(scheduler.running),
            _routed_output(
                req_ids=[],
                token_ids=[],
            ),
        )
        assert finished == [seq]
        np.testing.assert_array_equal(request_routes(seq).rows, rows)

    def test_abort_trims_overlong_routes_and_freezes_them(self, scheduler, seq_factory):
        seq = seq_factory([1, 2, 3, 4])
        scheduler.add(seq)
        scheduler.schedule()
        extra = np.arange(16, dtype=np.int16).reshape(8, 1, 2)
        scheduler.postprocess(
            list(scheduler.running),
            self._output(seq.id, [10], routes_patch((seq.id, 0, extra))),
        )
        seq.status = SequenceStatus.ABORTED
        finished = scheduler.postprocess(
            list(scheduler.running),
            _routed_output(
                req_ids=[],
                token_ids=[],
            ),
        )
        assert finished == [seq]
        routes = request_routes(seq).rows
        assert routes.shape[0] == seq.num_tokens - 1
        assert np.shares_memory(routes, request_routes(seq).rows)
        assert not routes.flags.writeable

    def test_patch_from_before_preemption_is_dropped_after_resume(self, seq_factory):
        """A chunk scheduled before `preempt_running` reports after the request
        is running again. Its rows are from a forward the request no longer
        owes (on old weights, after a weight sync): only the resumed
        forward's rows land."""
        scheduler = self._chunked_r3_scheduler()
        seq = seq_factory(list(range(10)))
        scheduler.add(seq)
        first, seqs = scheduler.schedule()
        assert first.extra_output is None
        scheduler.postprocess(
            seqs.values(), self._tokenless(first.req_ids), batch=first
        )
        assert request_routes(seq).forwarded_end == 6

        assert scheduler.preempt_running() == 1
        assert request_routes(seq).forwarded_end == 0 and request_routes(seq).epoch == 1

        resumed, seqs = scheduler.schedule()
        assert resumed.extra_output.epochs == [1]
        stale = routes_patch((seq.id, 0, np.full((6, 1, 2), 7, dtype=np.int16)))
        scheduler.postprocess(
            seqs.values(), self._tokenless(resumed.req_ids, stale), batch=resumed
        )
        assert request_routes(seq).num_rows == 0

        rows = np.arange(12, dtype=np.int16).reshape(6, 1, 2)
        fresh = routes_patch((seq.id, 0, rows))._replace(epochs=np.array([1]))
        scheduler.postprocess(seqs.values(), self._tokenless((), fresh))
        np.testing.assert_array_equal(request_routes(seq).rows, rows)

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
            )
        )
        _with_replay(scheduler)
        sp = SamplingParams(ignore_eos=True, max_tokens=100)
        seq = seq_factory(list(range(10, 22)), sampling_params=sp)
        scheduler.add(seq)
        prefill, seqs = scheduler.schedule()
        rows = np.arange(24, dtype=np.int16).reshape(12, 1, 2)
        scheduler.postprocess(
            seqs.values(),
            self._output(seq.id, [5], routes_patch((seq.id, 0, rows))),
            batch=prefill,
        )
        assert request_routes(seq).num_rows == 12

        assert scheduler.preempt_running() == 1
        assert request_routes(seq).forwarded_end == 0
        resumed, _ = scheduler.schedule()
        hit = seq.num_cached_tokens
        assert hit > 0
        assert resumed.extra_output.prefix_ranges == [(0, 0, hit)]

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
        assert request_routes(seq).forwarded_end == 12

        if preemption == "kv_change":
            assert scheduler.preempt_running() == 1
        else:
            assert scheduler._preempt_one_running(seq)
        assert seq.status == SequenceStatus.WAITING

        # Another request's output step: the first chunk's rows, seq waiting.
        first = np.full((6, 1, 2), 1, dtype=np.int16)
        scheduler.postprocess([], self._tokenless((), routes_patch((seq.id, 0, first))))
        assert request_routes(seq).num_rows == 0

        resumed, seqs = scheduler.schedule()
        assert list(resumed.req_ids) == [seq.id]
        held = np.full((6, 1, 2), 2, dtype=np.int16)
        scheduler.postprocess(
            seqs.values(),
            self._tokenless(resumed.req_ids, routes_patch((seq.id, 6, held))),
            batch=resumed,
        )
        assert request_routes(seq).num_rows == 0

    def test_patch_in_flight_at_abort_is_dropped(self, scheduler, seq_factory):
        """Finishing freezes the routes; a step that reports afterwards
        cannot change what the caller was handed."""
        seq = seq_factory([1, 2, 3, 4])
        scheduler.add(seq)
        prefill, _ = scheduler.schedule()
        rows = np.arange(8, dtype=np.int16).reshape(4, 1, 2)
        scheduler.postprocess(
            list(scheduler.running),
            self._output(seq.id, [10], routes_patch((seq.id, 0, rows))),
            batch=prefill,
        )
        decode, _ = scheduler.schedule()
        in_flight = list(scheduler.running)
        seq.status = SequenceStatus.ABORTED
        assert scheduler.postprocess(in_flight, self._tokenless(()), batch=decode) == [
            seq
        ]
        frozen = request_routes(seq).rows

        late = np.full((1, 1, 2), 9, dtype=np.int16)
        scheduler.postprocess(
            in_flight, self._tokenless((), routes_patch((seq.id, 4, late)))
        )
        assert np.shares_memory(request_routes(seq).rows, frozen)
        np.testing.assert_array_equal(request_routes(seq).rows, rows)

    def test_short_routes_at_a_normal_finish_raise(self, scheduler, seq_factory):
        """With nothing owed, fewer than ``num_tokens - 1`` rows are rows lost."""
        seq = seq_factory([1, 2, 3, 4])
        request_routes(seq).forwarded_end = 4
        request_routes(seq).apply(0, np.zeros((2, 1, 2), dtype=np.int16))
        with pytest.raises(RuntimeError, match="2 of 4 rows"):
            scheduler._mark_finished(seq, "eos", 5)

    @pytest.mark.parametrize("reason", ["eos", "aborted", "structured_output_error"])
    def test_short_routes_are_allowed_only_where_a_forward_owes_them(
        self, scheduler, seq_factory, reason
    ):
        """The exemption is the owed range, whatever the finish reason: rows
        owed by an in-flight forward may be missing, rows before it may not."""
        seq = seq_factory([1, 2, 3, 4])
        request_routes(seq).forwarded_end = 4
        request_routes(seq).apply(0, np.zeros((2, 1, 2), dtype=np.int16))
        # The in-flight forward starts at the final token's position: rows
        # 2..3 belonged to a step that already reported.
        request_routes(seq).owed_from = 4
        with pytest.raises(RuntimeError, match="2 of 4 rows"):
            scheduler._mark_finished(seq, reason, 5)

        seq = seq_factory([1, 2, 3, 4])
        request_routes(seq).forwarded_end = 4
        request_routes(seq).apply(0, np.zeros((2, 1, 2), dtype=np.int16))
        request_routes(seq).owed_from = 2
        scheduler._mark_finished(seq, reason, 5)
        assert request_routes(seq).num_rows == 2

    def test_a_partly_forwarded_prompt_expects_only_its_forwarded_rows(
        self, scheduler, seq_factory
    ):
        """Mid-prefill, positions past ``forwarded_end`` never ran: a
        finish returns the forwarded rows, but a forwarded chunk whose rows
        never arrived is still rows lost."""
        seq = seq_factory(list(range(10)))
        request_routes(seq).forwarded_end = 6
        request_routes(seq).apply(0, np.zeros((6, 1, 2), dtype=np.int16))
        scheduler._mark_finished(seq, "aborted", 10)
        assert request_routes(seq).num_rows == 6

        seq = seq_factory(list(range(10)))
        request_routes(seq).forwarded_end = 6
        request_routes(seq).apply(0, np.zeros((3, 1, 2), dtype=np.int16))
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
        _with_replay(scheduler)
        sp = SamplingParams(ignore_eos=True, max_tokens=100)
        short = seq_factory([1, 2, 3], sampling_params=sp)
        scheduler.add(short)
        prefill, _ = scheduler.schedule()
        scheduler.postprocess(
            list(scheduler.running),
            self._output(
                short.id,
                [10],
                routes_patch((short.id, 0, np.zeros((3, 1, 2), np.int16))),
            ),
            batch=prefill,
        )

        long = seq_factory(list(range(20)), sampling_params=sp)
        scheduler.add(long)
        first_chunk, _ = scheduler.schedule()
        forwarded = request_routes(long).forwarded_end
        assert 0 < forwarded < long.num_prompt_tokens - 1
        # A pure middle chunk: no sampled token, and its rows stay on the
        # device for the next step's copy.
        scheduler.postprocess(
            list(scheduler.running),
            _routed_output(
                req_ids=[long.id],
                token_ids=[],
            ),
            batch=first_chunk,
        )
        assert long.is_partial_prefill
        assert request_routes(long).owed_from == 0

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
                patch=routes_patch(*segments),
            )

        scheduler.postprocess(
            list(scheduler.running),
            short_output(11, (short.id, 3, np.zeros((1, 1, 2), np.int16))),
            batch=decode_only,
        )
        assert request_routes(long).owed_from == 0
        assert request_routes(long).num_rows == 0
        scheduler.postprocess(
            list(scheduler.running),
            short_output(
                12,
                (long.id, 0, chunk),
                (short.id, 4, np.zeros((1, 1, 2), np.int16)),
            ),
            batch=decode_only,
        )
        assert request_routes(long).owed_from is None
        assert request_routes(long).num_rows == forwarded

        assert scheduler.abort_request(long.id)
        finished = scheduler.postprocess(
            list(scheduler.running), self._tokenless(()), batch=decode_only
        )
        assert long in finished
        assert long.leave_reason == "aborted"
        np.testing.assert_array_equal(request_routes(long).rows, chunk)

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
            constraint_errors={seq.id: "grammar compile failed"},
        )
        finished = scheduler.postprocess(list(scheduler.running), out, batch=batch)
        assert finished == [seq]
        assert seq.leave_reason == "structured_output_error"
        assert request_routes(seq).num_rows == 0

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
        assert (request_routes(seq).owed_from, request_routes(seq).held_from) == (0, 0)
        # A second middle chunk: chunk 0's routes are still on the device.
        _record_owed(scheduler, chunk(4, 3, False))
        assert (request_routes(seq).owed_from, request_routes(seq).held_from) == (0, 0)
        # The final chunk's copy takes both held chunks with its own rows, so
        # all three stay owed until the next output.
        _record_owed(scheduler, chunk(7, 3, True))
        assert (request_routes(seq).owed_from, request_routes(seq).held_from) == (
            0,
            None,
        )
        # A DP dummy step's output carries that copy.
        _record_owed(scheduler, None)
        assert request_routes(seq).owed_from is None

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
        assert (request_routes(seq).owed_from, request_routes(seq).held_from) == (
            0,
            None,
        )
        _record_owed(scheduler, decode_other)
        assert request_routes(seq).owed_from is None

        _record_owed(scheduler, middle)
        _record_owed(scheduler, None)
        assert (request_routes(seq).owed_from, request_routes(seq).held_from) == (
            0,
            None,
        )
        _record_owed(scheduler, None)
        assert request_routes(seq).owed_from is None

    def test_preempt_clears_owed_routes(self, scheduler, seq_factory):
        sp = SamplingParams(ignore_eos=True, max_tokens=100)
        seq = seq_factory([1, 2, 3, 4], sampling_params=sp)
        scheduler.add(seq)
        batch, _ = scheduler.schedule()
        scheduler.postprocess(list(scheduler.running), self._tokenless(()), batch=batch)
        assert request_routes(seq).owed_from == 0
        request_routes(seq).held_from = 0
        assert scheduler.preempt(seq)
        assert request_routes(seq).owed_from is None
        assert request_routes(seq).held_from is None

    def test_patch_for_a_request_no_longer_running_is_dropped(
        self, scheduler, seq_factory, caplog
    ):
        """Rows are matched by request id, never by position; a request that
        left ``running`` (one per finished request under deferred output) is
        dropped without logging."""
        live = seq_factory([1, 2, 3])
        request_routes(live).apply(0, np.zeros((5, 1, 2), np.int16))
        gone = seq_factory([1, 2, 3])
        scheduler.running.append(live)
        patch = routes_patch(
            (gone.id, 0, np.zeros((3, 1, 2), np.int16)),
            (live.id, 5, np.ones((1, 1, 2), np.int16)),
        )
        with caplog.at_level(logging.DEBUG, logger="atom"):
            scheduler.output_hooks[0].on_output(
                None, _routed_output(patch=patch), scheduler.running
            )
        assert not caplog.records
        assert gone.extra_output is None
        np.testing.assert_array_equal(
            request_routes(live).rows[5:], np.ones((1, 1, 2), np.int16)
        )

    @pytest.mark.parametrize("mtp_k,accepted", [(1, 0), (2, 1), (3, 3)])
    def test_verify_steps_keep_only_accepted_positions(
        self, mtp_k, accepted, seq_factory
    ):
        """Each verify step forwards an anchor plus `mtp_k` drafts; the rows of
        rejected drafts are trimmed, so routes stay `num_tokens - 1` long."""
        spec = test_scheduler.TestPreemptStripsExactlyThePlaceholders
        sched = spec()._sched(mtp_k)
        _with_replay(sched)
        prompt = [5, 6, 7, 8]
        seq = seq_factory(prompt)
        sched.add(seq)
        sched.schedule()
        expected = np.arange(4, dtype=np.int16).reshape(4, 1, 1)
        prefill = spec._deferred_prefill_output()
        prefill.extra_output = routes_patch((seq.id, 0, expected))
        sched.postprocess(list(sched.running), prefill)

        real = []
        for step in range(3):
            sched.schedule()
            tokens = [200 + 10 * step + i for i in range(accepted + 1)]
            real += tokens
            verify = (100 * (step + 1) + np.arange(mtp_k + 1)).astype(np.int16)
            verify = verify.reshape(-1, 1, 1)
            out = spec._verify_output(seq.id, tokens, mtp_k - accepted, mtp_k)
            out.extra_output = routes_patch(
                (seq.id, request_routes(seq).num_rows, verify)
            )
            sched.postprocess(list(sched.running), out)

            keep = len(prompt) + len(real) - 1
            expected = np.concatenate([expected, verify])[:keep]
            assert request_routes(seq).num_rows == keep
            np.testing.assert_array_equal(request_routes(seq).rows, expected)
