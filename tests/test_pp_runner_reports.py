# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""ATOM_PP_RUNNER_REPORTS: the last stage's runner queues each forward's
completion itself, later stages' runners push their KV status, and the stage
loop only launches forwards; off keeps the loop's own reports."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from aiter_stub import atom_without_aiter, stubbed_aiter

from atom.distributed.pp_transport import PPKVStatusPush
from atom.kv_transfer.disaggregation.types import KVConnectorOutput

with stubbed_aiter():
    from atom.model_engine.pp_engine_core import PPEngineCoreProc

runner_module = None


@pytest.fixture(scope="module")
def _runner_module():
    global runner_module
    with atom_without_aiter() as load:
        runner_module = load("atom.model_engine.model_runner")
        yield runner_module


def _batch(rid, output=True, ack=False):
    return SimpleNamespace(
        req_ids=[rid],
        connector_meta_output=None,
        produces_output=lambda: output,
        pp_completion_ack=ack,
    )


# -- who reports, decided at init ----------------------------------------------


class _Built(Exception):
    pass


@pytest.mark.parametrize("ipc", [True, False], ids=["ipc", "nccl"])
@pytest.mark.parametrize("switch", ["1", "0"], ids=["on", "off"])
@pytest.mark.parametrize("rank", [0, 1, 2], ids=["head", "middle", "last"])
@pytest.mark.parametrize("status_addr", ["ipc://kv", ""], ids=["status", "nostatus"])
def test_init_gives_each_report_exactly_one_sender(
    ipc, switch, rank, status_addr, monkeypatch
):
    # The module itself is gone from sys.modules once the AITER stub is lifted.
    module = PPEngineCoreProc.__init__.__globals__
    monkeypatch.setenv("ATOM_PP_RUNNER_REPORTS", switch)
    monkeypatch.setitem(module, "pp_ipc_enabled", lambda config: ipc)
    monkeypatch.setattr(module["EngineCore"], "__init__", lambda *a: None)
    transports = []

    def transport(*args, **kwargs):
        transports.append(kwargs)
        raise _Built

    monkeypatch.setitem(module, "PPStageTransport", transport)
    pc = SimpleNamespace(
        pipeline_parallel_rank=rank,
        pp_meta_addrs=["a", "b", "c"],
        pp_token_addr="t",
        pp_kv_status_addr=status_addr,
    )
    config = SimpleNamespace(parallel_config=pc, pipeline_parallel_size=3)
    proc = PPEngineCoreProc.__new__(PPEngineCoreProc)
    with pytest.raises(_Built):
        PPEngineCoreProc.__init__(proc, config, None, None)
    runner_reports = ipc and switch == "1"
    loop_sends = transports[0]["sends_completions"]
    if rank == 2:
        # The last stage's completions: its runner or its loop, never both.
        assert proc.pp_runner_reports == runner_reports
        assert loop_sends != proc.pp_runner_reports
        assert proc.pp_last_async_out == ipc
    else:
        assert not proc.pp_runner_reports and not proc.pp_last_async_out
    # The runner pushes KV status only past the head, with somewhere to push it.
    assert proc.pp_kv_push == (runner_reports and rank > 0 and bool(status_addr))


def test_a_later_stage_config_without_the_status_addr_fails(monkeypatch):
    # The field is always on ParallelConfig; a config without it must fail,
    # not silently keep the loop's KV poll with the switch on.
    module = PPEngineCoreProc.__init__.__globals__
    monkeypatch.setenv("ATOM_PP_RUNNER_REPORTS", "1")
    monkeypatch.setitem(module, "pp_ipc_enabled", lambda config: True)
    pc = SimpleNamespace(
        pipeline_parallel_rank=1, pp_meta_addrs=["a", "b", "c"], pp_token_addr="t"
    )
    config = SimpleNamespace(parallel_config=pc, pipeline_parallel_size=3)
    proc = PPEngineCoreProc.__new__(PPEngineCoreProc)
    with pytest.raises(AttributeError, match="pp_kv_status_addr"):
        PPEngineCoreProc.__init__(proc, config, None, None)


# -- the stage loop -----------------------------------------------------------


def _run_loop(batches, *, runner_reports=False, kv_push=False, is_last=True, drop=None):
    proc = PPEngineCoreProc.__new__(PPEngineCoreProc)
    proc.is_last = is_last
    # Only the last stage has an output to collect.
    proc.pp_last_async_out = is_last
    proc.pp_runner_reports = runner_reports
    proc.pp_kv_push = kv_push
    proc.kv_transfer_enabled = kv_push
    proc.scheduler = MagicMock()
    proc.scheduler.kv_connector = None
    proc.utility_handler = MagicMock()
    proc.utility_queue = MagicMock()
    proc._is_engine_held = lambda: False
    proc._is_rl_weights_offloaded = False
    feed, calls = list(batches), []
    polls = iter(range(len(batches) + 4))
    proc.pull_and_process_input_queue = lambda: next(polls) >= len(batches) + 3
    proc.pp_transport = MagicMock()
    proc.pp_transport.recv_metadata.side_effect = lambda timeout_ms: (
        feed.pop(0) if feed else None
    )

    def call_func(name, *args, wait_out=False):
        calls.append(name)
        if name == "forward":
            return "PP_OUTPUT_REPORTED" if runner_reports else "x"
        return True

    proc.runner_mgr = MagicMock()
    proc.runner_mgr.call_func.side_effect = call_func
    proc.runner_mgr.call_func_with_aggregation.side_effect = lambda name: calls.append(
        name
    )
    if drop:
        delattr(proc, drop)
    proc._downstream_busy_loop()
    return proc, calls


@pytest.mark.parametrize("flag", ["pp_runner_reports", "pp_kv_push"])
def test_the_loop_reads_its_flags_plainly(flag):
    # __init__ always sets both; a stand-in that skips it must fail, not
    # silently run with the switch off.
    with pytest.raises(AttributeError, match=flag):
        _run_loop([_batch(1)], kv_push=True, drop=flag)


def test_with_runner_reports_the_loop_sends_and_collects_nothing():
    proc, calls = _run_loop(
        [_batch(1), _batch(2, output=False, ack=True)], runner_reports=True
    )
    assert calls[0] == "start_pp_reporting"
    assert "set_pp_async_out" not in calls and "pp_collect_output" not in calls
    assert calls.count("forward") == 2
    assert "pp_drain_outputs" in calls
    proc.pp_transport.send_completion.assert_not_called()


def test_off_the_loop_keeps_the_async_output():
    _, calls = _run_loop([_batch(1)])
    assert calls[0] == "set_pp_async_out"
    assert "start_pp_reporting" not in calls and "pp_drain_outputs" not in calls


@pytest.mark.parametrize("is_last", [True, False], ids=["last", "middle"])
def test_a_pushing_stage_polls_only_off_the_forward_path(is_last):
    proc, calls = _run_loop([_batch(1), _batch(2)], kv_push=True, is_last=is_last)
    assert "start_pp_kv_push" in calls
    forwards = [i for i, c in enumerate(calls) if c == "forward"]
    assert len(forwards) == 2
    # No poll between back-to-back forwards: the runner pushed at each one's end.
    # (A poll after the last one is the idle poll, when no batch is waiting.)
    assert "async_proc_aggregation" not in calls[forwards[0] : forwards[1]]
    if not is_last:
        # A middle stage sends no completions and collects no output.
        assert "set_pp_async_out" not in calls and "pp_collect_output" not in calls
        proc.pp_transport.send_completion.assert_not_called()


def test_the_switch_is_off_by_default(monkeypatch):
    from atom.utils import envs

    monkeypatch.delenv("ATOM_PP_RUNNER_REPORTS", raising=False)
    assert envs.ATOM_PP_RUNNER_REPORTS is False


# -- the runner's forward end ---------------------------------------------------


class _Reporter:
    def __init__(self):
        self.log = []

    def complete(self, req_ids, out=None):
        self.log.append(("complete", list(req_ids), out))

    def complete_after(self, done, req_ids, build):
        self.log.append(("after", done, list(req_ids), build()))


def _reports(reporter=None, kv_push=None):
    reports = runner_module.PPRunnerReports()
    reports.reporter, reports.kv_push = reporter, kv_push
    return reports


def _runner(reporter=None, kv_push=None):
    return SimpleNamespace(
        _pp_reports=_reports(reporter, kv_push) if reporter or kv_push else None,
        _pp_pending_out=[],
        _finished_kv_transfers=lambda: KVConnectorOutput(finished_sending={"r"}),
    )


def _end(runner, batch, out):
    return runner_module.ModelRunner._pp_forward_end(runner, batch, out)


@pytest.mark.usefixtures("_runner_module")
def test_without_the_switch_the_forward_output_is_returned():
    runner = _runner()
    assert _end(runner, _batch(1), "out") == "out"


def _later_reporter(cls, copy_stream):
    """A `PPReporter` with no thread: each completion's event and builder are
    kept for the test to run."""
    import threading

    from atom.model_engine.output_transfer import D2HQueue

    reporter = cls.__new__(cls)
    reporter._ids = D2HQueue(None, copy_stream)
    reporter._ids_lock = threading.Lock()
    reporter.after = []
    reporter.complete_after = lambda done, req_ids, build: reporter.after.append(
        (done, list(req_ids), build)
    )
    return reporter


@pytest.fixture
def cpu_d2h(monkeypatch, _runner_module):
    """D2HQueue on the CPU: plain host buffers and stand-in events/streams."""
    empty = torch.empty
    monkeypatch.setattr(
        torch, "empty", lambda *a, pin_memory=False, **kw: empty(*a, **kw)
    )
    monkeypatch.setattr(torch.cuda, "Event", MagicMock)
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: MagicMock())


@pytest.mark.usefixtures("cpu_d2h")
def test_deferred_ids_ride_the_reporters_own_queue_and_go_out_in_order(
    monkeypatch,
):
    """The forward thread sends each step's ids on a queue only the reporter's
    thread receives from; the runner's own output queue is left alone."""
    import threading

    made, cls = [], runner_module.PPReporter
    monkeypatch.setattr(
        runner_module,
        "PPReporter",
        lambda addr, stream: made.append(_later_reporter(cls, stream)) or made[-1],
    )
    tokens = runner_module.tokenIDProcessor.__new__(runner_module.tokenIDProcessor)
    tokens.async_copy_stream = MagicMock()
    tokens._output_request_capacity, tokens.num_spec_tokens = 4, 0
    tokens.clean()
    runner = _runner()
    runner.tokenID_processor = tokens
    runner.forward_done_event = MagicMock()
    runner.structured_output = None
    runner.config = SimpleNamespace(parallel_config=SimpleNamespace(pp_token_addr="t"))
    model_runner = runner_module.ModelRunner
    assert model_runner.start_pp_reporting(runner) and runner._pp_last_async_out
    (reporter,) = made
    queue = reporter._ids
    assert queue.stream is tokens.async_copy_stream
    for ids, sampled in (([7, 9], [11, 12]), ([8], [13])):
        pending = model_runner._defer_pp_last_output(
            runner, SimpleNamespace(req_ids=ids), torch.tensor(sampled)
        )
        assert _end(runner, _batch(ids[0]), pending) == runner_module.PP_OUTPUT_REPORTED
    assert not runner._pp_pending_out and len(tokens.token_ids_cpu) == 0
    # Each report waits for its own copy, the event the queue's send returned.
    assert [done for done, _, _ in reporter.after] == [
        slot.copy_done for slot in queue._pending
    ]
    outs = []
    thread = threading.Thread(
        target=lambda: outs.extend(build() for _, _, build in reporter.after)
    )
    thread.start()
    thread.join(5)
    assert [(o.req_ids, o.token_ids) for o in outs] == [
        ([7, 9], [(11,), (12,)]),
        ([8], [(13,)]),
    ]
    assert outs[0].num_rejected.tolist() == [0, 0] and outs[0].draft_token_ids is None
    assert len(queue) == 0 and len(queue._free) == 2


@pytest.mark.usefixtures("_runner_module")
def test_sync_outputs_and_acks_are_queued_in_turn():
    reporter = _Reporter()
    runner = _runner(reporter)
    _end(runner, _batch(1), "sync")
    _end(runner, _batch(2, output=False, ack=True), "chunk")
    _end(runner, _batch(3, output=False), "chunk")  # neither: nothing to send
    assert reporter.log == [("complete", [1], "sync"), ("complete", [2], None)]


@pytest.mark.usefixtures("_runner_module")
def test_a_pushing_runner_pushes_at_each_forward_end_and_poll():
    pushed = []
    runner = _runner(kv_push=SimpleNamespace(push=pushed.append))
    _end(runner, _batch(1), "out")
    assert [o.finished_sending for o in pushed] == [{"r"}]
    got = runner_module.ModelRunner.async_proc_aggregation.__wrapped__(runner)
    assert got.is_empty() and len(pushed) == 2


@pytest.mark.usefixtures("_runner_module")
def test_exit_closes_the_reporter_and_the_kv_push(monkeypatch):
    """The push's close is what sends a final KV status the head refused."""
    closed = []
    monkeypatch.setattr(runner_module, "get_kvconnector", lambda: None)
    monkeypatch.setattr(runner_module, "destroy_dist_env", lambda: None)
    monkeypatch.setattr(runner_module, "close_eplb_manager", lambda: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    runner = SimpleNamespace(
        still_running=True,
        vision_embeddings=SimpleNamespace(clear=lambda: None),
        structured_compile_executor=None,
        _pp_reports=_reports(
            SimpleNamespace(close=lambda s: closed.append(("report", s))),
            SimpleNamespace(close=lambda: closed.append(("kv", None))),
        ),
    )
    runner_module.ModelRunner.exit(runner)
    assert closed == [("report", runner_module._PP_REPORT_DRAIN_S), ("kv", None)]


@pytest.mark.usefixtures("_runner_module")
def test_a_last_stage_that_also_pushes_keeps_both_in_one_reports_object(monkeypatch):
    """`start_pp_reporting` and `start_pp_kv_push` on one runner fill the
    same `PPRunnerReports`; a middle stage's has no reporter to drain."""
    monkeypatch.setattr(runner_module, "PPReporter", lambda addr, stream: "reporter")
    monkeypatch.setattr(runner_module, "PPKVStatusPush", lambda rank, addr: "push")
    pc = SimpleNamespace(
        pp_token_addr="t", pipeline_parallel_rank=1, pp_kv_status_addr="k"
    )
    runner = _runner()
    runner.config = SimpleNamespace(parallel_config=pc)
    runner.tokenID_processor = SimpleNamespace(async_copy_stream=None)
    model_runner = runner_module.ModelRunner
    assert model_runner.start_pp_kv_push(runner)
    reports = runner._pp_reports
    assert (reports.reporter, reports.kv_push) == (None, "push")
    assert model_runner.pp_drain_outputs(runner)  # nothing to drain
    assert model_runner.start_pp_reporting(runner)
    assert runner._pp_reports is reports
    assert (reports.reporter, reports.kv_push) == ("reporter", "push")


# -- PPKVStatusPush -------------------------------------------------------------


def _push(try_send):
    from collections import deque

    from atom.kv_transfer.disaggregation.aggregator import KVOutputAggregator

    push = PPKVStatusPush.__new__(PPKVStatusPush)
    push._pusher = SimpleNamespace(try_send=try_send, pp_rank=1, close=lambda: None)
    push._unique = KVOutputAggregator(world_size=1)
    push._unsent = deque()
    return push


def test_a_refused_push_goes_out_before_the_next_and_repeats_are_dropped():
    sent, accept = [], [False]

    def try_send(output):
        if accept[0]:
            sent.append(output.finished_sending)
        return accept[0]

    push = _push(try_send)
    push.push(KVConnectorOutput(finished_sending={"a"}))
    assert sent == []
    accept[0] = True
    push.push(KVConnectorOutput(finished_sending={"b"}))
    push.push(KVConnectorOutput())
    assert sent == [{"a"}, {"b"}]


def test_close_sends_a_refused_final_push_once_the_pipe_takes_it():
    """No push follows the last one: close drains it, bounded."""
    sent, refusals = [], [3]

    def try_send(output):
        if refusals[0]:
            refusals[0] -= 1
            return False
        sent.append(output.finished_sending)
        return True

    push = _push(try_send)
    push.push(KVConnectorOutput(finished_sending={"last"}))
    assert sent == []
    push.close(5)
    assert sent == [{"last"}]


def test_close_gives_up_on_a_pipe_that_stays_full(caplog):
    push = _push(lambda output: False)
    push.push(KVConnectorOutput(finished_sending={"last"}))
    push.close(0.05)
    assert "1 KV status report(s) unsent at close" in caplog.text
