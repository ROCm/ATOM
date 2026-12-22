# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""`DecodeScheduler` must answer "does decode have work?" the same way everywhere.

It asks the question in four places, and they have drifted before. The hazard
is structural: `_schedule()` PROMOTES `prefill_done` into `running` and it runs
AFTER the other three callers in a tick --

    _process_engine_step:  drain_prefill_completions()   # fills prefill_done
                           _sync_decode_group_state()    # has_decode_work,
                                                         # decode_tokens_estimate
                           build_prefill_batch()         # the delayer
                           schedule()                    # promotes -> running

-- so on the tick after a prefill batch retires, `prefill_done` holds the newly
decodable requests while `running` is still empty. Any predicate reading
`running` alone reports "no decode work" exactly when decode is about to become
busy.

`has_decode_work`'s own docstring records that this already bit once ("Reading
`running` alone stranded every one of them... a livelock that drains the prefill
side, fills this queue, then generates nothing"). It bit a second time in
`build_prefill_batch`, where the delayer's `running_decode_batch` was
`len(self.running)`: the delayer's `g_running_dec == 0` fast path then fires
`nodecode`, releasing prefill with no coalescing. Measured on an agentic run,
`nodecode` was 257 of 579 releases (44%) against 549 prefill batches.

These tests pin the agreement rather than any one call site, so the next
predicate added has to join it.
"""

import pytest
from conftest import MockConfig


@pytest.fixture
def sched():
    from atom.model_engine.scheduler import DecodeScheduler

    return DecodeScheduler(MockConfig())


class _Seq:
    """Minimal stand-in.

    The counting predicates only need an object in the queue, but
    `_partial_prefill_remaining_tokens` walks `prefill_partial` reading the
    two token fields, so carry those too.
    """

    def __init__(self, i, num_tokens=64, num_cached_tokens=0):
        self.id = i
        self.num_tokens = num_tokens
        self.num_cached_tokens = num_cached_tokens
        self.is_partial_prefill = False


def _put(sched, *, running=0, prefill_done=0):
    sched.running.clear()
    sched.prefill_done.clear()
    for i in range(running):
        sched.running.append(_Seq(i))
    for i in range(prefill_done):
        sched.prefill_done.append(_Seq(100 + i))


class TestPredicatesAgree:
    """The post-retirement window: prefill_done populated, running empty."""

    def test_has_decode_work_sees_prefill_done(self, sched):
        _put(sched, running=0, prefill_done=3)
        assert sched.has_decode_work() is True

    def test_decode_tokens_estimate_sees_prefill_done(self, sched):
        _put(sched, running=0, prefill_done=3)
        assert sched.decode_tokens_estimate() > 0

    def test_request_counts_see_prefill_done(self, sched):
        _put(sched, running=0, prefill_done=3)
        running_like, _ = sched.get_request_counts()
        assert running_like == 3

    def test_delayer_sees_prefill_done(self, sched, monkeypatch):
        """The regression: the delayer must not be told decode is idle here.

        Captures the kwargs `build_prefill_batch` hands the delayer rather
        than asserting on an internal, so it fails if the call site reverts to
        `len(self.running)`.
        """
        seen = {}

        class _Delayer:
            def should_allow_prefill(self, **kwargs):
                seen.update(kwargs)
                return False  # hold; we only care about what it was told

        sched.prefill_delayer = _Delayer()
        _put(sched, running=0, prefill_done=3)
        sched.build_prefill_batch(skip_delayer=False, cu_fraction=None)
        assert seen, "the delayer was never consulted"
        assert seen["running_decode_batch"] == 3, (
            "decode has 3 requests awaiting promotion; reporting 0 trips the "
            "delayer's `g_running_dec == 0` -> fire('nodecode') fast path"
        )

    def test_all_four_agree_across_queue_states(self, sched, monkeypatch):
        seen = {}

        class _Delayer:
            def should_allow_prefill(self, **kwargs):
                seen.update(kwargs)
                return False

        sched.prefill_delayer = _Delayer()
        for running, done in ((0, 0), (0, 1), (1, 0), (2, 3), (5, 0), (0, 5)):
            _put(sched, running=running, prefill_done=done)
            seen.clear()
            sched.build_prefill_batch(skip_delayer=False, cu_fraction=None)
            expect = running + done
            assert sched.has_decode_work() is (expect > 0)
            assert seen["running_decode_batch"] == expect
            assert sum(sched.get_request_counts()) >= expect
            if expect:
                assert sched.decode_tokens_estimate() > 0
            else:
                assert sched.decode_tokens_estimate() == 0


class TestNoPartialSubtraction:
    """A rapidserve partial is never in `running`, so nothing is subtracted.

    The base `Scheduler` passes `len(self.running) - self._partial_prefill_count`
    because there `running` holds mid-chunk prefills. Under `DecodeScheduler`
    they live in `prefill_partial` (see `_partial_prefill_remaining_tokens`),
    so copying that subtraction across would under-report decode load.
    """

    def test_partials_do_not_reduce_the_reported_decode_batch(self, sched):
        seen = {}

        class _Delayer:
            def should_allow_prefill(self, **kwargs):
                seen.update(kwargs)
                return False

        sched.prefill_delayer = _Delayer()
        _put(sched, running=4, prefill_done=0)
        sched.prefill_partial.append(_Seq(900))
        sched.prefill_partial.append(_Seq(901))
        sched.build_prefill_batch(skip_delayer=False, cu_fraction=None)
        assert seen["running_decode_batch"] == 4
        assert seen["has_partial"] is True


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
