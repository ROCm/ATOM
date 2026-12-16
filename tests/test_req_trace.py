# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""ATOM_REQ_TRACE: off installs nothing; on writes JSONL the analyser reads."""

import importlib
import json
import sys
import threading
from pathlib import Path

import pytest
from conftest import MockConfig

from atom.model_engine.scheduler import ScheduledBatchOutput, Scheduler
from atom.model_engine.sequence import Sequence
from atom.observability import req_trace
from atom.sampling_params import SamplingParams

sys.path.insert(0, str(Path(__file__).parents[1] / "tools" / "req_trace"))
import analyze


@pytest.fixture
def traced(monkeypatch, tmp_path):
    """The module reloaded with the flag on, writing under tmp_path; the
    module is reloaded with the flag off again afterwards."""
    monkeypatch.setenv("ATOM_REQ_TRACE", "1")
    monkeypatch.setenv("ATOM_REQ_TRACE_DIR", str(tmp_path))
    mod = importlib.reload(req_trace)
    yield mod
    monkeypatch.delenv("ATOM_REQ_TRACE")
    importlib.reload(req_trace)


def records(tmp_path):
    req_trace.flush()
    out = []
    for p in tmp_path.glob("req_*.jsonl"):
        out += [json.loads(line) for line in p.read_text().splitlines()]
    return out


def test_off_installs_nothing(tmp_path, monkeypatch):
    monkeypatch.delenv("ATOM_REQ_TRACE", raising=False)
    monkeypatch.setenv("ATOM_REQ_TRACE_DIR", str(tmp_path))
    # A writer started by an earlier traced test in this process (a daemon
    # thread, never stopped) is not this module's.
    writers = {t for t in threading.enumerate() if t.name == "atom-req-trace"}
    mod = importlib.reload(req_trace)
    assert not mod.ON
    for hook in (mod.ev, mod.ev_seq_id, mod.ev_xfer, mod.step, mod.defer):
        assert hook is mod._noop
    seq = Sequence([1, 2, 3], block_size=4)
    mod.ev(seq, "queued")
    mod.defer(seq, "pd_admission")
    assert not hasattr(seq, "_req_trace_defer")
    assert mod._state["thread"] is None
    assert {t for t in threading.enumerate() if t.name == "atom-req-trace"} == writers
    assert list(tmp_path.iterdir()) == []


def test_on_writes_jsonl_and_dedups_defer(traced, tmp_path):
    traced.set_context(dp=2, pp=1)
    seq = Sequence([1, 2, 3], block_size=4, request_id="r-1")
    seq.kv_transfer_params = {"transfer_id": "x-9"}
    traced.ev(seq, "queued")
    traced.defer(seq, "pd_admission")
    traced.defer(seq, "pd_admission")  # same reason: no second record
    traced.defer(seq, "token_budget")
    traced.ev_seq_id(seq.id, "kv_done")
    traced.ev_xfer("x-9", "p_sent")
    recs = records(tmp_path)
    assert [r["ev"] for r in recs] == ["queued", "defer", "defer", "kv_done", "p_sent"]
    q = recs[0]
    assert (q["seq"], q["req"], q["xfer"], q["dp"], q["pp"]) == (
        seq.id,
        "r-1",
        "x-9",
        2,
        1,
    )
    assert [r["reason"] for r in recs if r["ev"] == "defer"] == [
        "pd_admission",
        "token_budget",
    ]
    assert recs[4]["seq"] is None and recs[4]["xfer"] == "x-9"


def test_a_failing_hook_never_raises(traced):
    class Bad:
        @property
        def id(self):
            raise RuntimeError("boom")

    traced.ev(Bad(), "queued")
    traced.step(object(), "not a float")


def test_real_scheduler_emits_stages(traced, tmp_path, monkeypatch):
    sched = Scheduler(MockConfig(max_num_batched_tokens=4))
    monkeypatch.setattr(sched.metrics, "enqueue", lambda *a, **k: None)
    monkeypatch.setattr(sched.metrics, "record_forward", lambda *a: None)
    seqs = [
        Sequence(
            list(range(10, 18)),
            block_size=4,
            sampling_params=SamplingParams(max_tokens=2, ignore_eos=True),
        )
        for _ in range(2)
    ]
    sched.extend(seqs)
    batch, _ = sched.schedule()  # budget 4: the second request is held back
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
    by_seq = {}
    for r in records(tmp_path):
        by_seq.setdefault(r["seq"], []).append(r)
    first = [r["ev"] for r in by_seq[seqs[0].id]]
    assert first[:2] == ["queued", "sched_prefill"]
    held = by_seq[seqs[1].id]
    assert held[0]["ev"] == "queued"
    assert {r.get("reason") for r in held if r["ev"] == "defer"} == {"token_budget"}


def _synthetic(tmp_path):
    """Two D requests and their P side, plus D forward steps."""
    rows = []

    def add(t, ev, pid, seq=None, xfer="", **kw):
        rows.append(
            dict(t=t, pid=pid, ev=ev, seq=seq, req="", xfer=xfer, dp=0, pp=0, **kw)
        )

    for i, base in enumerate((100.0, 101.0)):
        x = f"x{i}"
        add(base, "recv", 2, i, x)
        add(base + 0.01, "queued", 2, i, x)
        add(base + 0.05, "defer", 2, i, x, reason="pd_admission")
        add(base + 0.30, "park", 2, i, x)
        add(base + 0.31, "d_wreq", 2, None, x)
        add(base + 0.32, "p_wreq", 1, None, x)
        add(base + 0.20, "queued", 1, 50 + i, x)
        add(base + 0.21, "sched_prefill", 1, 50 + i, x)
        add(base + 0.40, "prefill_done", 1, 50 + i, x)
        add(base + 0.45, "p_sent", 1, None, x)
        add(base + 0.50, "kv_done", 2, i, x)
        add(base + 0.51, "kv_landed", 2, i, x)
        add(base + 0.52, "sched_decode", 2, i, x)
        add(base + 0.60, "first_tok", 2, i, x)
        add(base + 3.0, "finish", 2, i, x)
    for k in range(40):
        t = 100.0 + k * 0.1
        add(
            t,
            "step",
            2,
            dur=0.05 if 100.3 <= t <= 100.5 else 0.01,
            n_pre=0,
            n_dec=2,
            tok=2,
        )
    (tmp_path / "req_1.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n{torn"
    )
    return tmp_path


def test_analyzer_tables(tmp_path):
    d = _synthetic(tmp_path)
    out = analyze.report([str(d)], 0, 0, top=2)
    assert "D stages" in out and "P stages" in out
    line = next(ln for ln in out.splitlines() if ln.startswith("queued->park"))
    assert float(line.split()[2]) == pytest.approx(0.29, abs=1e-6)
    assert "pd_admission" in out and "not_reached" in out
    assert "d_wreq->p_wreq" in out and "p_sent->D kv_done" in out
    assert "by receives in flight" in out and "stalls (>2x p50)" in out
    assert "slowest D requests" in out
    assert "Little (D)" in out


def test_analyzer_compare(tmp_path):
    a = _synthetic(tmp_path / "a" if (tmp_path / "a").mkdir() is None else None)
    b = _synthetic(tmp_path / "b" if (tmp_path / "b").mkdir() is None else None)
    out = analyze.compare(str(a), str(b), 0, 0)
    assert "queued->park" in out and "0.0%" in out


def test_output_gaps_by_layer(traced, tmp_path, monkeypatch):
    clock = [1000.0]
    monkeypatch.setattr(traced.time, "time", lambda: clock[0])
    for dt in (0.01, 0.01, 0.30, 0.01):  # one 300 ms stall
        clock[0] += dt
        traced.out("core", 7, 7)
        traced.out("http", "r-7", None, "r-7")
    traced.out_done("core", 7)
    clock[0] += 5.0
    traced.out("core", 7, 7)  # after out_done: a new stream, no gap
    recs = records(tmp_path)
    gaps = [r for r in recs if r["ev"].endswith("_gap")]
    assert [(r["ev"], round(r["gap"], 2)) for r in gaps] == [
        ("core_gap", 0.3),
        ("http_gap", 0.3),
    ]
    assert gaps[1]["req"] == "r-7"
    recs.append({"t": clock[0], "ev": "outs", "core": 5, "http": 4, "pid": 1})
    text = analyze.output_gaps(recs, 0, 1e12)
    core = next(ln for ln in text.splitlines() if ln.startswith("core"))
    assert core.split()[1:3] == ["5", "1"]
