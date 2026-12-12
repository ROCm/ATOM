# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2025, Advanced Micro Devices, Inc. All rights reserved.

"""Unit tests for the rapidserve regime-gated profiler window.

`DecodeEngineCore._maybe_profile_window` is a pure state machine over one
all-reduced input, so it is exercised here against a stub `self` rather than a
real engine: constructing one needs a model, two GPUs and an IPC handshake.

What matters, and what these pin:

- a window covers exactly `ITERS` decode steps of ONE regime;
- it closes the moment the regime flips, because a contaminated window is
  worse than a short one -- it reads as clean;
- every rank driven by the same reduced input makes the same calls on the same
  tick, which is what keeps the DP group from wedging.
"""

from types import SimpleNamespace

import pytest


class _StubRunnerMgr:
    def __init__(self):
        self.calls = []

    def call_func(self, name, *args, **kwargs):
        self.calls.append((name, args))
        return True


def _gate(regime="solo", iters=3, skip=1, windows=1, decode_rank=0):
    """A stub `self` carrying only what the method touches.

    `_report_profile_stall` is bound from the real class rather than faked:
    it is reached on the most common path through the gate (armed, waiting),
    so a stub would hide a crash in exactly the code that runs most often.
    """
    from types import MethodType

    from atom.model_engine.engine_core import DecodeEngineCore

    gate = SimpleNamespace(
        _rs_prof_regime=regime,
        _rs_prof_iters=iters,
        _rs_prof_skip=skip,
        _rs_prof_max_windows=windows,
        _rs_prof_left=None,
        _rs_prof_warm=0,
        _rs_prof_done=0,
        _rs_prof_windows=0,
        _rs_prof_mix={"solo": 0, "overlap": 0},
        _rs_prof_last_report=0.0,
        _decode_rank=decode_rank,
        runner_mgr=_StubRunnerMgr(),
        # `profile_active` is what gates compute_detailed_aggregates, i.e.
        # whether the steps in the window carry `sk=`.
        scheduler=SimpleNamespace(profile_active=False),
    )
    gate._report_profile_stall = MethodType(
        DecodeEngineCore._report_profile_stall, gate
    )
    return gate


def _tick(gate, busy, will_forward=True):
    from atom.model_engine.engine_core import DecodeEngineCore

    DecodeEngineCore._maybe_profile_window(gate, busy, will_forward)


def _names(gate):
    return [c[0] for c in gate.runner_mgr.calls]


class TestDisabled:
    def test_unset_regime_never_calls_the_profiler(self):
        gate = _gate(regime=None)
        for busy in (False, True, False, True, False):
            _tick(gate, busy)
        assert gate.runner_mgr.calls == []


class TestSoloWindow:
    def test_opens_after_skip_and_captures_exactly_iters_steps(self):
        gate = _gate(regime="solo", iters=3, skip=1)
        _tick(gate, False)  # warm 1 -- consumed by skip
        assert _names(gate) == []
        _tick(gate, False)  # OPEN; this tick's forward is step 1
        assert _names(gate) == ["start_profiler"]
        _tick(gate, False)  # step 2
        _tick(gate, False)  # step 3
        assert _names(gate) == ["start_profiler"]
        _tick(gate, False)  # budget spent -> CLOSE, before this tick's forward
        assert _names(gate) == ["start_profiler", "stop_profiler"]

    def test_trace_name_carries_regime_and_rank(self):
        gate = _gate(regime="solo", skip=0, decode_rank=5)
        _tick(gate, False)
        assert gate.runner_mgr.calls[0] == ("start_profiler", ("rs_solo_dp5",))

    def test_prefill_arriving_mid_window_closes_it(self):
        """A `solo` trace must not quietly contain overlapped steps."""
        gate = _gate(regime="solo", iters=50, skip=0)
        _tick(gate, False)  # OPEN
        _tick(gate, False)
        _tick(gate, True)  # regime flipped -> CLOSE on the spot
        assert _names(gate) == ["start_profiler", "stop_profiler"]
        assert gate._rs_prof_left is None

    def test_busy_ticks_do_not_arm_a_solo_gate(self):
        gate = _gate(regime="solo", skip=0)
        for _ in range(10):
            _tick(gate, True)
        assert gate.runner_mgr.calls == []


class TestOverlapWindow:
    def test_opens_only_while_the_group_is_busy(self):
        gate = _gate(regime="overlap", iters=2, skip=0)
        _tick(gate, False)
        assert _names(gate) == []
        _tick(gate, True)  # OPEN
        assert _names(gate) == ["start_profiler"]
        assert gate.runner_mgr.calls[0][1] == ("rs_overlap_dp0",)

    def test_decode_going_solo_mid_window_closes_it(self):
        gate = _gate(regime="overlap", iters=50, skip=0)
        _tick(gate, True)
        _tick(gate, False)
        assert _names(gate) == ["start_profiler", "stop_profiler"]


class TestAnyMode:
    """`any` captures one window spanning both regimes; `ov=` sorts them out.

    This is the mode to prefer. Two single-regime runs are two different
    workloads sharing a command line -- different request mix, different KV
    pressure -- so a time delta between them is not attributable to the
    overlap. One window holds one server state, and cannot come back empty the
    way a single-regime window can when that regime never arrives.
    """

    def test_regime_flip_does_not_close_the_window(self):
        gate = _gate(regime="any", iters=6, skip=0)
        for busy in (False, False, True, True, False, True):
            _tick(gate, busy)
        assert _names(gate) == ["start_profiler"], "a transition must be captured"

    def test_captures_the_full_budget_across_transitions(self):
        gate = _gate(regime="any", iters=4, skip=0)
        for busy in (False, True, False, True):
            _tick(gate, busy)
        assert gate._rs_prof_done == 4
        assert gate._rs_prof_mix == {"solo": 2, "overlap": 2}
        _tick(gate, False)  # budget spent -> CLOSE
        assert _names(gate) == ["start_profiler", "stop_profiler"]

    def test_opens_on_either_regime(self):
        for first in (False, True):
            gate = _gate(regime="any", skip=0)
            _tick(gate, first)
            assert _names(gate) == ["start_profiler"]

    def test_trace_is_named_for_the_mode_not_the_opening_tick(self):
        """An `any` window that opens on a solo tick is not a solo trace."""
        gate = _gate(regime="any", skip=0, decode_rank=2)
        _tick(gate, False)  # opens while solo
        assert gate.runner_mgr.calls[0] == ("start_profiler", ("rs_any_dp2",))

    def test_still_requires_decode_work_to_open(self):
        gate = _gate(regime="any", skip=0)
        for busy in (True, False, True, False):
            _tick(gate, busy, will_forward=False)
        assert gate.runner_mgr.calls == []

    def test_filtered_modes_still_close_on_a_flip(self):
        """`any` relaxes the filter; it must not remove it for solo/overlap."""
        gate = _gate(regime="solo", iters=50, skip=0)
        _tick(gate, False)
        _tick(gate, True)
        assert _names(gate) == ["start_profiler", "stop_profiler"]


class TestIdleDecode:
    """A window must not open over a decode group that is not decoding.

    Regression from a real capture: an `overlap` run opened a window on the
    regime alone, stayed open 32.9 ms across all 8 ranks, and wrote a trace
    containing one `hipDeviceSynchronize` and no forward. During a
    prefill-heavy phase every request is mid-prefill and every decode rank
    sits at `Running: 0`, so "prefill is in flight" says nothing about whether
    there is a decode step to capture.

    `will_forward` comes from the same reduction as `busy`, so requiring it
    costs no extra collective and keeps every rank aligned.
    """

    def test_window_does_not_open_while_no_rank_is_decoding(self):
        gate = _gate(regime="overlap", skip=0)
        for _ in range(10):
            _tick(gate, True, will_forward=False)
        assert gate.runner_mgr.calls == []

    def test_window_opens_once_decode_work_appears(self):
        gate = _gate(regime="overlap", skip=0)
        _tick(gate, True, will_forward=False)
        assert _names(gate) == []
        _tick(gate, True, will_forward=True)
        assert _names(gate) == ["start_profiler"]

    def test_idle_ticks_inside_a_window_do_not_spend_budget(self):
        """An idle stretch mid-window must not consume the step budget.

        Otherwise a 3-step window returns one real step and two flat gaps.
        """
        gate = _gate(regime="overlap", iters=3, skip=0)
        _tick(gate, True)  # OPEN, step 1
        for _ in range(20):
            _tick(gate, True, will_forward=False)  # idle: no budget spent
        assert _names(gate) == ["start_profiler"], "idle must not close it"
        _tick(gate, True)  # step 2
        _tick(gate, True)  # step 3
        assert _names(gate) == ["start_profiler"]
        # Read the captured count BEFORE the closing tick: the close logs it
        # and then resets, so afterwards it reads 0.
        assert gate._rs_prof_done == 3
        _tick(gate, True)  # budget spent -> CLOSE
        assert _names(gate) == ["start_profiler", "stop_profiler"]

    def test_idle_does_not_close_the_window(self):
        gate = _gate(regime="solo", iters=50, skip=0)
        _tick(gate, False)
        _tick(gate, False, will_forward=False)
        assert _names(gate) == ["start_profiler"]
        assert gate.scheduler.profile_active is True

    def test_regime_flip_still_closes_even_while_idle(self):
        gate = _gate(regime="solo", iters=50, skip=0)
        _tick(gate, False)
        _tick(gate, True, will_forward=False)
        assert _names(gate) == ["start_profiler", "stop_profiler"]


class TestStallDiagnostics:
    """An armed gate that never opens must say so, and say why.

    It writes no trace, and an empty trace directory is the same artifact you
    get when ATOM_RS_PROFILE_REGIME never reached the engine process. Two
    different fixes, one symptom -- so the two cases have to be
    distinguishable from the log alone.
    """

    def test_no_decode_work_is_named_as_the_reason(self, caplog):
        gate = _gate(regime="any", skip=0)
        with caplog.at_level("INFO", logger="atom"):
            _tick(gate, True, will_forward=False)
        assert "no decode rank has decode work" in caplog.text

    def test_regime_mismatch_is_named_as_the_reason(self, caplog):
        gate = _gate(regime="overlap", skip=0)
        with caplog.at_level("INFO", logger="atom"):
            _tick(gate, False, will_forward=True)  # solo, but overlap wanted
        assert "waiting for 'overlap'" in caplog.text

    def test_the_two_reasons_are_distinguishable(self, caplog):
        """The point of the fix: not just 'stalled', but which stall."""
        with caplog.at_level("INFO", logger="atom"):
            _tick(_gate(regime="overlap", skip=0), False, will_forward=True)
            idle = _gate(regime="overlap", skip=0)
            idle._rs_prof_last_report = 0.0
            _tick(idle, True, will_forward=False)
        assert "waiting for" in caplog.text
        assert "no decode rank has decode work" in caplog.text

    def test_reports_are_throttled(self, caplog):
        """A per-tick line would bury the log it exists to help with."""
        gate = _gate(regime="any", skip=0)
        with caplog.at_level("INFO", logger="atom"):
            for _ in range(500):
                _tick(gate, True, will_forward=False)
        assert caplog.text.count("no window yet") == 1

    def test_silent_when_the_gate_is_off(self, caplog):
        gate = _gate(regime=None)
        with caplog.at_level("INFO", logger="atom"):
            for _ in range(50):
                _tick(gate, True, will_forward=False)
        assert "rs-prof" not in caplog.text


class TestExitFlush:
    """A window open at shutdown must still be written.

    kineto writes the trace in `stop_profiler`'s `__exit__` and nowhere else,
    so without this an open window is lost silently -- and silently is the
    problem: the result is indistinguishable from a gate that never armed.
    It is also what makes a deliberately huge `ATOM_RS_PROFILE_ITERS` (capture
    the whole run) workable rather than a footgun, since that budget is never
    reached by construction.
    """

    def _flush(self, gate):
        from atom.model_engine.engine_core import DecodeEngineCore

        DecodeEngineCore._flush_profile_window_at_exit(gate)

    def test_open_window_is_stopped(self):
        gate = _gate(regime="any", iters=1000, skip=0)
        _tick(gate, False)
        assert _names(gate) == ["start_profiler"]
        self._flush(gate)
        assert _names(gate) == ["start_profiler", "stop_profiler"]
        assert gate._rs_prof_left is None

    def test_no_window_open_is_a_no_op(self):
        gate = _gate(regime="any", skip=5)
        _tick(gate, False)  # still warming, nothing open
        self._flush(gate)
        assert gate.runner_mgr.calls == []

    def test_partially_built_engine_does_not_raise(self):
        """`run_engine` calls exit() from a finally; __init__ may have raised."""
        from types import SimpleNamespace

        self._flush(SimpleNamespace())  # no _rs_prof_* attributes at all

    def test_a_failing_stop_does_not_propagate(self):
        """Shutdown must not be derailed by the profiler."""

        class _Boom:
            def call_func(self, *a, **k):
                raise RuntimeError("worker already gone")

        gate = _gate(regime="any", iters=1000, skip=0)
        _tick(gate, False)
        gate.runner_mgr = _Boom()
        self._flush(gate)  # must not raise
        assert gate._rs_prof_left is None


class TestDetailedAggregates:
    """`profile_active` must track the window, not the HTTP profile command.

    The gate bypasses `_handle_start_profile`, which is the only other thing
    that flips this flag. Left unset, `compute_detailed_aggregates` no-ops and
    the captured steps carry batch size but no `sk=` -- so the two regimes
    could only be compared at matched batch, not at matched context, which for
    MLA decode is the term that dominates.
    """

    def test_flag_is_on_only_inside_the_window(self):
        gate = _gate(regime="solo", iters=2, skip=1)
        _tick(gate, False)  # warm
        assert gate.scheduler.profile_active is False
        _tick(gate, False)  # OPEN
        assert gate.scheduler.profile_active is True
        _tick(gate, False)  # step 2
        assert gate.scheduler.profile_active is True
        _tick(gate, False)  # CLOSE
        assert gate.scheduler.profile_active is False

    def test_flag_clears_when_a_flip_closes_the_window(self):
        gate = _gate(regime="solo", iters=50, skip=0)
        _tick(gate, False)
        assert gate.scheduler.profile_active is True
        _tick(gate, True)  # regime flip -> CLOSE
        assert gate.scheduler.profile_active is False


class TestWindowBudget:
    def test_gate_disarms_after_the_configured_window_count(self):
        gate = _gate(regime="solo", iters=1, skip=0, windows=2)
        for _ in range(20):
            _tick(gate, False)
        assert _names(gate) == ["start_profiler", "stop_profiler"] * 2
        assert gate._rs_prof_regime is None

    def test_a_broken_run_can_be_resumed_by_a_later_window(self):
        """A flip-closed window still counts, so WINDOWS>1 keeps sampling."""
        gate = _gate(regime="solo", iters=50, skip=0, windows=2)
        _tick(gate, False)  # OPEN #1
        _tick(gate, True)  # CLOSE #1 (flip)
        _tick(gate, False)  # OPEN #2
        _tick(gate, True)  # CLOSE #2 (flip)
        _tick(gate, False)  # disarmed
        assert _names(gate) == ["start_profiler", "stop_profiler"] * 2


class TestRankAlignment:
    def test_every_rank_fed_the_reduced_bit_acts_on_the_same_tick(self):
        """The property the DP group's liveness depends on.

        `group.busy` is all-reduced, so each rank sees the same sequence. If
        the state machine is a pure function of it, no rank ever runs a
        blocking profiler RPC on a tick its peers skipped -- which would stall
        them inside the next MoE collective.
        """
        pattern = [False, False, True, True, False, False, False, True]
        gates = [_gate(regime="solo", iters=2, skip=1, decode_rank=r) for r in range(8)]
        for busy in pattern:
            for gate in gates:
                _tick(gate, busy)
        first = _names(gates[0])
        assert first, "the pattern should have opened a window"
        for gate in gates[1:]:
            assert _names(gate) == first


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
