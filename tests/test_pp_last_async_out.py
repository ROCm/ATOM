# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A deferring last PP stage (the IPC boundary, or ATOM_PP_LAST_ASYNC_OUT over
NCCL): which servers defer, completions keep FIFO order, and a deferred output
is collected only after the next forward is launched, at an idle poll, when
the stage is held, or at shutdown."""

import logging
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from aiter_stub import stubbed_aiter

with stubbed_aiter():
    from atom.model_engine.pp_engine_core import (
        PPEngineCoreProc,
        pp_last_async_out_over_nccl,
    )
from atom.metrics.pp_stage import PPLoopMetrics

PENDING = "PP_OUTPUT_PENDING"


def _batch(rid, output=True, ack=False):
    return SimpleNamespace(
        req_ids=[rid],
        connector_meta_output=None,
        produces_output=lambda: output,
        pp_completion_ack=ack,
    )


def _run(batches):
    """Drive the last stage's loop over ``batches``; the events it produced."""
    proc = PPEngineCoreProc.__new__(PPEngineCoreProc)
    proc.pp_loop_metrics = PPLoopMetrics(1)
    proc.is_last = True
    proc.pp_last_async_out = True
    proc.kv_transfer_enabled = False
    proc.scheduler = MagicMock()
    proc.scheduler.kv_connector = None
    proc.utility_handler = MagicMock()
    proc.utility_queue = MagicMock()
    proc._is_engine_held = lambda: False
    feed, events, pending = list(batches), [], []
    # Stop a few idle polls after the feed is drained.
    polls = iter(range(len(batches) + 4))
    proc.pull_and_process_input_queue = lambda: next(polls) >= len(batches) + 3

    def recv_metadata(timeout_ms):
        events.append(("poll", timeout_ms, len(pending)))
        return feed.pop(0) if feed else None

    proc.pp_transport = MagicMock()
    proc.pp_transport.recv_metadata.side_effect = recv_metadata
    proc.pp_transport.send_completion.side_effect = lambda ids, out=None: events.append(
        ("done", ids[0], out)
    )

    def call_func(name, *args, wait_out=False):
        if name == "forward":
            events.append(("forward", args[0].req_ids[0]))
            if args[0].produces_output():
                pending.append(args[0].req_ids[0])
                return PENDING
            return SimpleNamespace(empty=True)
        if name == "pp_collect_output":
            events.append(("collect",))
            return f"out{pending.pop(0)}"
        return True

    proc.runner_mgr = MagicMock()
    proc.runner_mgr.call_func.side_effect = call_func
    proc._downstream_busy_loop()
    return events


def test_deferred_output_collected_after_next_forward():
    events = _run([_batch(1), _batch(2), _batch(3)])
    assert [e for e in events if e[0] != "poll"] == [
        ("forward", 1),
        ("forward", 2),
        ("collect",),
        ("done", 1, "out1"),
        ("forward", 3),
        ("collect",),
        ("done", 2, "out2"),
        ("collect",),
        ("done", 3, "out3"),
    ]
    # A deferred output never waits behind a blocking metadata poll.
    assert all(e[1] == 0 for e in events if e[0] == "poll" and e[2])


def test_middle_chunk_ack_waits_behind_deferred_output():
    events = _run([_batch(1), _batch(2, output=False, ack=True), _batch(3)])
    assert [e[1] for e in events if e[0] == "done"] == [1, 2, 3]


# -- Over the NCCL boundary (ATOM_PP_LAST_ASYNC_OUT) ---------------------------

_MORIIO_P = {"kv_connector": "moriio", "kv_role": "kv_producer"}
# Our MI455 P: MoRIIO push beside a Mooncake Store offload tier.
_MULTI_P = {
    "kv_connector": "multi",
    "connectors": [_MORIIO_P, {"kv_connector": "mooncake_store", "kv_role": "kv_both"}],
}


def _config(kv=_MORIIO_P, pp=2, tp=1, pcp=1, dcp=1, sp=1, dp=1, pp_rank=1):
    return SimpleNamespace(
        kv_transfer_config=kv,
        pipeline_parallel_size=pp,
        tensor_parallel_size=tp,
        prefill_context_parallel_size=pcp,
        decode_context_parallel_size=dcp,
        sequence_parallel_size=sp,
        parallel_config=SimpleNamespace(
            data_parallel_size=dp,
            data_parallel_rank=0,
            pipeline_parallel_rank=pp_rank,
            pp_meta_addrs=[],
            pp_token_addr="",
        ),
    )


@pytest.fixture
def nccl_env(monkeypatch):
    for name in ("ATOM_PP_LAST_ASYNC_OUT", "ATOM_PP_MAX_INFLIGHT"):
        monkeypatch.delenv(name, raising=False)
    return monkeypatch


@pytest.mark.parametrize(
    "config, on",
    [
        (_config(), True),
        (_config(kv=_MULTI_P), True),
        (_config(kv={"kv_connector": "mooncake", "kv_role": "kv_producer"}), True),
        (_config(pp=4), True),
        (_config(pp=1), False),
        # a server that decodes keeps synchronous output
        (_config(kv={}), False),
        (_config(kv={"kv_connector": "moriio", "kv_role": "kv_consumer"}), False),
        (_config(kv={"kv_connector": "mooncake_store", "kv_role": "kv_both"}), False),
        (_config(tp=2), False),
        (_config(pcp=2), False),
        (_config(dcp=2), False),
        (_config(sp=2), False),
        (_config(dp=2), False),
    ],
)
def test_only_a_producer_with_one_rank_a_stage_defers_over_nccl(nccl_env, config, on):
    assert pp_last_async_out_over_nccl(config) is False
    nccl_env.setenv("ATOM_PP_LAST_ASYNC_OUT", "1")
    assert pp_last_async_out_over_nccl(config) is on


def test_a_refused_flag_says_why(nccl_env, caplog):
    nccl_env.setenv("ATOM_PP_LAST_ASYNC_OUT", "1")
    with caplog.at_level(logging.WARNING, logger="atom"):
        assert not pp_last_async_out_over_nccl(_config(tp=2, dp=2))
        assert not pp_last_async_out_over_nccl(_config(kv={}))
    messages = [r.getMessage() for r in caplog.records]
    assert any("more than one rank a stage (TP=2, DP=2)" in m for m in messages)
    assert any("not a prefill-only P/D producer" in m for m in messages)


@pytest.mark.parametrize(
    "env, ipc, pp_rank, on",
    [
        ("1", False, 1, True),
        ("0", False, 1, False),
        (None, False, 1, False),
        # the IPC boundary's last stage defers whatever the flag says
        (None, True, 1, True),
        # only the last stage collects late
        ("1", False, 0, False),
    ],
)
def test_the_last_stage_takes_the_deferral_from_its_config(
    nccl_env, env, ipc, pp_rank, on
):
    if env is not None:
        nccl_env.setenv("ATOM_PP_LAST_ASYNC_OUT", env)
    stage = _stage(nccl_env, pp_rank, ipc)
    assert stage.is_last is (pp_rank == 1)
    assert stage.pp_last_async_out is on
    # NCCL keeps the stage count in flight (ATOM_PP_MAX_INFLIGHT sets more).
    assert stage.pp_max_inflight == (4 if ipc else 2)


def test_the_round_two_recipe_takes_twice_the_stages_in_flight(nccl_env):
    """Our P's round-2 env (ATOM_PP_MAX_INFLIGHT = 2 x stages): the head
    keeps 4 in flight over NCCL beside the deferring last stage."""
    nccl_env.setenv("ATOM_PP_LAST_ASYNC_OUT", "1")
    nccl_env.setenv("ATOM_PP_MAX_INFLIGHT", "4")
    head, last = _stage(nccl_env, 0, False), _stage(nccl_env, 1, False)
    assert head.pp_max_inflight == 4 and not head.pp_last_async_out
    assert last.pp_last_async_out


def _stage(monkeypatch, pp_rank, ipc):
    """`PPEngineCoreProc.__init__` for stage `pp_rank` of `_config()`, its
    engine core, transport and metrics stood in for."""

    def engine_core_init(self, config, input_address, output_address):
        self.label = "stage"
        self.runner_mgr = SimpleNamespace(label="mgr")
        self.scheduler = SimpleNamespace(
            block_manager=SimpleNamespace(enable_prefix_caching=False),
            kv_connector=None,
        )

    # The class's own module and base: modules imported under the stub are dropped.
    module = PPEngineCoreProc.__init__.__globals__
    monkeypatch.setitem(module, "PPStageTransport", MagicMock())
    monkeypatch.setitem(module, "PPLoopMetrics", MagicMock())
    monkeypatch.setitem(module, "worker_engine_role", lambda config: "prefill")
    monkeypatch.setitem(module, "stages_push_load_terminals", lambda config: False)
    monkeypatch.setitem(module, "pp_ipc_enabled", lambda config: ipc)
    monkeypatch.setattr(PPEngineCoreProc.__bases__[0], "__init__", engine_core_init)
    return PPEngineCoreProc(_config(pp_rank=pp_rank), "in", "out")


def _script_loop(monkeypatch, script):
    """Drive the deferring last stage's loop over ``script``, one entry per
    iteration: a batch, None (no metadata), "held" or "stop"; the events.
    A batch whose output is not ready returns PP_OUTPUT_PENDING."""
    proc = PPEngineCoreProc.__new__(PPEngineCoreProc)
    proc.pp_loop_metrics = PPLoopMetrics(1)
    proc.is_last = True
    proc.pp_last_async_out = True
    proc.kv_transfer_enabled = False
    proc._is_rl_weights_offloaded = False
    proc.scheduler = MagicMock()
    proc.scheduler.kv_connector = None
    proc.utility_handler = MagicMock()
    proc.utility_queue = MagicMock()
    steps, events, pending = list(script), [], []
    now = []
    monkeypatch.setitem(
        PPEngineCoreProc.__init__.__globals__,
        "time",
        SimpleNamespace(monotonic=lambda: 0.0, sleep=lambda s: None),
    )

    def pull():
        now[:] = [steps.pop(0) if steps else "stop"]
        return now[0] == "stop"

    proc.pull_and_process_input_queue = pull
    proc._is_engine_held = lambda: now[0] == "held"

    def recv_metadata(timeout_ms):
        events.append(("poll", timeout_ms))
        return now[0]

    proc.pp_transport = MagicMock()
    proc.pp_transport.recv_metadata.side_effect = recv_metadata
    proc.pp_transport.send_completion.side_effect = lambda ids, out=None: events.append(
        ("done", ids[0], out)
    )

    def call_func(name, *args, wait_out=False):
        if name == "forward":
            events.append(("forward", args[0].req_ids[0]))
            if args[0].produces_output():
                pending.append(args[0].req_ids[0])
                return PENDING
            return SimpleNamespace(empty=True)
        if name == "pp_collect_output":
            events.append(("collect",))
            return f"out{pending.pop(0)}"
        if name == "set_pp_async_out":
            events.append(("set_pp_async_out",))
        if name == "record_kv_pool_progress":
            events.append(("pool progress", args[0]))
            return args[0]
        return True

    proc.runner_mgr = MagicMock()
    proc.runner_mgr.call_func.side_effect = call_func
    proc._downstream_busy_loop()
    return [e for e in events if e[0] != "poll"], events


def test_the_loop_turns_the_runner_deferral_on_before_any_forward(monkeypatch):
    events, _ = _script_loop(monkeypatch, [_batch(1)])
    assert events[0] == ("set_pp_async_out",)
    assert events.index(("set_pp_async_out",)) < events.index(("forward", 1))


def test_an_idle_poll_reports_the_deferred_batch_without_waiting(monkeypatch):
    """No metadata after a deferred batch: the poll does not wait, and the
    batch is collected and reported at once (the idle flush)."""
    events, polls = _script_loop(monkeypatch, [_batch(1), None, None])
    assert events == [
        ("set_pp_async_out",),
        ("forward", 1),
        ("collect",),
        ("done", 1, "out1"),
    ]
    # The poll after the launch has a deferred batch: timeout 0.
    assert polls[polls.index(("forward", 1)) + 1] == ("poll", 0)
    # Nothing deferred any more: back to the ordinary idle poll.
    assert polls[-1] == ("poll", 100)


def test_a_held_stage_reports_its_deferred_batch(monkeypatch):
    """A fence (`_is_engine_held`) waits for every stage's report: the held
    stage collects what it deferred before it sleeps."""
    events, _ = _script_loop(monkeypatch, [_batch(1), "held", _batch(2)])
    assert events == [
        ("set_pp_async_out",),
        ("forward", 1),
        ("collect",),
        ("done", 1, "out1"),
        ("forward", 2),
        ("collect",),
        ("done", 2, "out2"),
    ]


def test_shutdown_reports_the_deferred_batch(monkeypatch):
    """Stopping right after a deferred launch still reports it (the loop's
    `finally`), so the head's exit drain finds its completion."""
    events, _ = _script_loop(monkeypatch, [_batch(1), "stop"])
    assert events[-2:] == [("collect",), ("done", 1, "out1")]


def test_an_ack_only_chunk_and_a_pool_progress_keep_fifo_order(monkeypatch):
    """Middle chunks and pool-progress markers between deferred batches do
    not let a completion overtake an older one."""
    # The loop's own class: modules imported under the stub may be dropped.
    progress = PPEngineCoreProc.__init__.__globals__["PPPoolProgress"](7)
    events, _ = _script_loop(
        monkeypatch,
        [
            _batch(1),
            progress,
            _batch(2, output=False, ack=True),
            _batch(3),
            _batch(4, output=False, ack=False),
            None,
        ],
    )
    done = [e[1] for e in events if e[0] == "done"]
    assert done == [1, 2, 3]
    assert ("pool progress", 7) in events
    # Each deferred batch is collected exactly once, after a later launch or
    # the idle flush, never before its own launch returned.
    assert events.count(("collect",)) == 2
