# SPDX-License-Identifier: MIT
"""The P/D decode census (log-only): per-second forwards, dummies, Running vs
scheduled; off on every other engine."""

import logging
from types import SimpleNamespace

from conftest import MockConfig

from atom.model_engine.scheduler import DecodeCensus, Scheduler


def test_census_logs_a_window(caplog):
    c = DecodeCensus()
    full = (SimpleNamespace(total_seqs_num=8), {})
    c.note(8, full)
    c.note(8, None)  # a dummy: nothing of this rank's
    c.note(9, full)  # one Running request left out
    c.t0 -= DecodeCensus.WINDOW_S
    with caplog.at_level(logging.INFO, logger="atom"):
        c.note(8, full)
    line = [r.getMessage() for r in caplog.records if "decode census" in r.getMessage()]
    assert line and "4 forwards" in line[0] and "1 dummy" in line[0]
    assert "2 forwards left a Running request out" in line[0]
    assert c.forwards == 0  # window reset


def test_census_is_off_without_a_pd_consumer():
    assert Scheduler(MockConfig())._decode_census is None


def test_census_line_ends_with_the_rank_and_the_context(caplog):
    c = DecodeCensus(rank=2)
    seqs = {
        1: SimpleNamespace(num_tokens=100_000),
        2: SimpleNamespace(num_tokens=50_000),
    }
    c.note(2, (SimpleNamespace(total_seqs_num=2), seqs))
    c.note(1, (SimpleNamespace(total_seqs_num=1), {1: seqs[1]}))
    c.t0 -= DecodeCensus.WINDOW_S
    with caplog.at_level(logging.INFO, logger="atom"):
        c.note(0, None)
    (line,) = [
        r.getMessage() for r in caplog.records if "decode census" in r.getMessage()
    ]
    # The fields before stay as they were for the readers that parse them.
    assert line.startswith("decode census: 3 forwards / ")
    assert line.endswith("dp rank 2, context 83.3K tokens a forward (max 150.0K)")


# --- iteration stalls (`iter_stall`)


def _clock(monkeypatch, ticks):
    from atom.model_engine import iter_stall

    it = iter(ticks)
    monkeypatch.setattr(iter_stall.time, "perf_counter", lambda: next(it))
    return iter_stall.PhaseClock("dp1")


def test_a_stall_is_logged_by_phase_with_its_facts(monkeypatch, caplog):
    clock = _clock(monkeypatch, [0.0, 0.002, 0.050, 0.051, 0.0515])
    clock.start()
    clock.mark("schedule")  # 2 ms
    clock.mark("forward_rpc")  # 48 ms
    clock.mark("schedule")  # +1 ms
    clock.note(running=26, arrived=9)
    with caplog.at_level(logging.INFO, logger="atom"):
        assert round(clock.finish(), 1) == 51.5
    (line,) = [r.getMessage() for r in caplog.records]
    assert line == (
        "iteration stall: dp1 51.5 ms [forward_rpc 48.0, schedule 3.0, other 0.5] "
        "{running=26, arrived=9}"
    )


def test_a_normal_iteration_logs_nothing(monkeypatch, caplog):
    clock = _clock(monkeypatch, [0.0, 0.010, 0.012])
    clock.start()
    clock.mark("forward_rpc")
    with caplog.at_level(logging.INFO, logger="atom"):
        clock.finish()
    assert not caplog.records


def test_the_scheduler_marks_its_phases():
    import numpy as np

    from atom.model_engine.iter_stall import PhaseClock
    from atom.model_engine.scheduler import ScheduledBatchOutput
    from atom.model_engine.sequence import Sequence
    from atom.sampling_params import SamplingParams

    sched = Scheduler(
        MockConfig(
            num_kvcache_blocks=64,
            max_num_seqs=8,
            max_num_batched_tokens=256,
            max_model_len=256,
        )
    )
    sched.iter_clock = clock = PhaseClock("dp0")
    seq = Sequence(
        list(range(100, 110)), 4, sampling_params=SamplingParams(max_tokens=8)
    )
    sched.add(seq)
    clock.start()
    batch, _ = sched.schedule()  # the prefill
    assert {"sched_prologue", "sched_resume", "sched_admit"} <= set(clock.phases)
    sched.postprocess(
        list(sched.running),
        ScheduledBatchOutput(
            req_ids=[seq.id],
            token_ids=[(7,)],
            num_rejected=np.zeros(1, np.int64),
            num_bonus=np.zeros(1, np.int64),
            draft_token_ids=None,
        ),
        batch=batch,
    )
    clock.start()
    sched.schedule()  # a decode
    assert {"sched_decode", "sched_connector_meta", "sched_build"} <= set(clock.phases)


def test_no_scheduler_carries_a_clock_by_default():
    assert Scheduler(MockConfig()).iter_clock is None
