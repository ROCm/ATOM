# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The step watchdog names a long forward by its kind (Mono kernels run only in
decode-only steps, so a long prefill or mixed forward must not read as a Mono
stall), reports it and ends with the engine, and the runner keeps a
GPU-guard-blocked step off Mono-captured graphs."""

import threading
import time
from types import SimpleNamespace

import pytest
from aiter_stub import atom_without_aiter


@pytest.fixture(scope="module")
def m():
    """The modules under test; on a host without a usable AITER (the CPU job)
    against its stand-ins, kept for the module's tests."""
    with atom_without_aiter() as load:
        yield SimpleNamespace(
            engine_core=load("atom.model_engine.engine_core"),
            model_runner=load("atom.model_engine.model_runner"),
        )


def _batch(prefill, decode, blocked=False, spec=0):
    return SimpleNamespace(
        total_seqs_num_prefill=prefill,
        total_seqs_num_decode=decode,
        total_seqs_num=prefill + decode,
        total_tokens_num=prefill * 100 + decode,
        num_spec_step=spec,
        mono_blocked=blocked,
    )


def test_forward_kind(m):
    kind = m.engine_core.EngineCore._forward_kind
    assert kind(_batch(1, 0)) == "prefill"
    assert kind(_batch(9, 0)) == "prefill"
    assert kind(_batch(2, 3)) == "mixed"
    assert kind(_batch(0, 1)) == "decode"
    assert kind(_batch(0, 4, blocked=True)) == "decode (Mono off)"


@pytest.mark.parametrize("present", [True, False])
def test_timed_forward_takes_the_guard_verdict_and_clears_the_step(m, present):
    seen = []

    def call_func(name, batch, wait_out):
        seen.append((name, batch.mono_blocked, engine._step[1]))
        return "out"

    engine = SimpleNamespace(
        gpu_guard=SimpleNamespace(present=lambda: present),
        runner_mgr=SimpleNamespace(call_func=call_func),
        _step=None,
    )
    batch = _batch(0, 4)
    assert m.engine_core.EngineCore._timed_forward(engine, batch) == "out"
    kind = "decode (Mono off)" if present else "decode"
    assert seen == [("forward", present, kind)]
    assert engine._step is None


def _engine_with_watchdog(m):
    engine = SimpleNamespace(
        label="test",
        gpu_guard=SimpleNamespace(gpus={}, own=set(), stop=lambda: None),
        _step=None,
        long_forwards={},
        _watchdog_stop=threading.Event(),
    )
    engine._watchdog = threading.Thread(
        target=m.engine_core.EngineCore._step_watchdog, args=(engine,), daemon=True
    )
    return engine


def test_watchdog_reports_a_long_forward_and_its_end(m, monkeypatch, caplog):
    monkeypatch.setattr(m.engine_core, "STEP_WATCHDOG_S", 0.05)
    monkeypatch.setattr(m.engine_core, "scan", lambda gpus: {})
    engine = _engine_with_watchdog(m)
    engine._step = (time.monotonic() - 1.0, "decode", (0, 4, 4, False))
    with caplog.at_level("WARNING", logger="atom"):
        engine._watchdog.start()
        try:
            deadline = time.monotonic() + 5
            while "a forward has run" not in caplog.text:
                assert time.monotonic() < deadline
                time.sleep(0.01)
            engine._step = None
            while not engine.long_forwards:
                assert time.monotonic() < deadline
                time.sleep(0.01)
        finally:
            m.engine_core.EngineCore._stop_step_threads(engine)
    assert engine.long_forwards == {"decode": 1}
    assert "0 prefill + 4 decode reqs" in caplog.text
    assert "finished after" in caplog.text


def test_exit_ends_the_watchdog_thread(m):
    engine = _engine_with_watchdog(m)
    engine._watchdog.start()
    m.engine_core.EngineCore._stop_step_threads(engine)
    assert not engine._watchdog.is_alive()


def _blocked_step(m, batch, tokens):
    calls = []
    runner = SimpleNamespace(
        model=SimpleNamespace(
            mono_set_blocked=calls.append, mono_graph_tokens=set(tokens)
        )
    )
    return m.model_runner.ModelRunner._mono_blocked_step(runner, batch), calls


def test_blocked_step_runs_eagerly_only_where_a_mono_graph_could_replay(m):
    assert _blocked_step(m, _batch(0, 4, blocked=True), {8, 16}) == (True, [True])
    # past the largest Mono graph, or a prefill: no Mono graph replays it
    assert _blocked_step(m, _batch(0, 20, blocked=True), {8, 16})[0] is False
    assert _blocked_step(m, _batch(1, 0, blocked=True), {8, 16})[0] is False
    # spec decode counts rows per sequence
    assert _blocked_step(m, _batch(0, 4, blocked=True, spec=3), {8, 16})[0] is True
    assert _blocked_step(m, _batch(0, 8, blocked=True, spec=3), {8, 16})[0] is False
    # not blocked: the flag is cleared and nothing is forced eager
    assert _blocked_step(m, _batch(0, 4), {8, 16}) == (False, [False])
    # a model without Mono hooks: never forced eager
    plain = SimpleNamespace(model=SimpleNamespace())
    step = m.model_runner.ModelRunner._mono_blocked_step
    assert step(plain, _batch(0, 4, blocked=True)) is False
