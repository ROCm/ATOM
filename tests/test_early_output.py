# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Early output: a deferred step's output leaves before its draft launch and
nothing else changes (`ModelRunner.postprocess` on CPU stand-ins with the real
`tokenIDProcessor` queues, `AsyncIOProc` over a fixed RPC script)."""

import atexit
import pickle
import sys
from unittest import mock

import pytest
import torch
from aiter_stub import atom_without_aiter

runner_module = async_proc_module = None
K = 3  # draft tokens per request
# Request 8 ends with step 1's output (the engine learns it at step 2's output).
SCHEDULE = [[7, 8], [7, 8], [7, 8], [7], [7], [9, 7]]
BASE_ORDER = ["draft", "recv"]
# the second receive, inside the draft launch, finds the queue empty
EARLY_ORDER = ["recv", "sink", "draft", "recv"]
CALLS = [("forward", [0]), ("other", [1]), ("forward", [2]), ("exit", [])]


@pytest.fixture(scope="module", autouse=True)
def _modules():
    global runner_module, async_proc_module
    with atom_without_aiter() as load, pytest.MonkeyPatch.context() as patch:
        runner_module = load("atom.model_engine.model_runner")
        async_proc_module = load("atom.model_engine.async_proc")
        for name in ("sp_is_enabled", "pcp_is_enabled"):
            patch.setattr(runner_module, name, lambda: False)
        patch.setattr(runner_module, "get_tp_group", lambda: mock.Mock(world_size=1))
        patch.setattr(runner_module, "get_forward_context", mock.Mock)
        empty = torch.empty
        patch.setattr(torch, "empty", lambda *a, pin_memory=0, **k: empty(*a, **k))
        for name in ("Event", "current_stream", "stream"):
            patch.setattr(torch.cuda, name, lambda *a, **k: mock.MagicMock())
        yield


def _run(sink=None, served=None):
    """SCHEDULE through postprocess: each step's calls and return."""
    log, logs, outs = [], [], []
    processor = object.__new__(runner_module.tokenIDProcessor)
    processor.async_copy_stream, processor.is_deferred_out = mock.Mock(), True
    processor._output_request_capacity, processor.num_spec_tokens = 4, K
    processor.clean()
    recv = processor.recv_draft_token_ids
    processor.recv_draft_token_ids = lambda: log.append("recv") or recv()
    runner = object.__new__(runner_module.ModelRunner)
    runner.tokenID_processor, runner.forward_done_event = processor, mock.Mock()
    runner.verify_head, runner.drafter = mock.Mock(ids_agree=True), mock.Mock(spec=[])
    runner.structured_output, runner._served = None, served
    runner._early_output_sink = sink and (lambda out: log.append("sink") or sink(out))

    def draft_or_commit(batch, *args):  # queues its ids as propose() does
        log.append("draft")
        step = len(logs)
        drafts = [[1000 * step + 10 * r + j for j in range(K)] for r in batch.req_ids]
        return processor.prepare_draft_ids(batch, torch.tensor(drafts).int())

    runner._draft_or_commit = draft_or_commit
    for step, req_ids in enumerate(SCHEDULE):
        log.clear()
        prev_status = processor.recv_spec_status()  # as prepare_model takes it
        processor.prev_rejected_num, processor.prev_bonus_num = prev_status
        bonus = torch.tensor([(step + r) % (K + 1) for r in req_ids]).int()
        status = torch.stack([bonus, K - bonus, torch.arange(len(req_ids)).int()])
        ids = [[100 * step + 10 * r + j for j in range(K + 1)] for r in req_ids]
        verified = mock.Mock(token_ids=torch.tensor(ids).int(), spec_status=status)
        batch = mock.Mock(spec=[], req_ids=req_ids, total_seqs_num=len(req_ids))
        batch.is_mixed = batch.any_logprobs = batch.required_channel = None
        batch.structured_requests, batch.num_spec_step = None, K
        sampling = runner_module._step_sampling(batch, None, None, None, True, False)
        outs.append(runner.postprocess(batch, sampling, (verified, None), None))
        logs.append(list(log))
    return logs, outs


def test_each_early_output_leaves_first_and_equals_the_base_output():
    # byte for byte as the engine receives it: every field, arrays with dtype
    _, base_outs = _run()
    sent = []
    logs, outs = _run(sink=sent.append)
    assert logs == [EARLY_ORDER] * len(SCHEDULE) and outs == [None] * len(SCHEDULE)
    assert [pickle.dumps(out) for out in sent] == list(map(pickle.dumps, base_outs))
    assert [out.req_ids for out in sent] == [[]] + SCHEDULE[:-1]
    assert sent[2].draft_token_ids[1].tolist() == [1080, 1081, 1082]  # step 1's


@pytest.mark.parametrize(
    "served", [mock.Mock(output_stream=None), None], ids=["served", "constraints"]
)
def test_an_excluded_step_keeps_the_base_order(monkeypatch, served):
    if served is None:  # a constrained step instead
        monkeypatch.setattr(runner_module.TokenConstraints, "apply", mock.Mock())
    logs, outs = _run(sink=pytest.fail, served=served)
    assert logs == [BASE_ORDER] * len(SCHEDULE) and all(outs)


class _Sent(list):
    send = list.append


# forward(n): sent through an armed sink, then `after_send(n)`; else returned
class _Runner:
    def __init__(self, *args, blocker=None, after_send=lambda n: None):
        self.early_output_blocker = lambda: blocker
        self.after_send, self.armed, self._early_output_sink = after_send, [], None

    def forward(self, n):
        sink = self._early_output_sink
        self.armed.append(sink is not None)
        return n if sink is None else sink(n) or self.after_send(n)

    other = forward


def _drive(runner, rank=0, side_kv_addr=None):
    # as `AsyncIOProcManager` builds it: a KV aggregation channel on every rank
    proc = object.__new__(async_proc_module.AsyncIOProc)
    proc.label, proc.runners, proc.kv_output = "test", [runner], _Sent()
    runner.replies = proc.primary_output = _Sent() if rank == 0 else None
    proc._init_early_output(side_kv_addr)
    proc.get_func = iter(CALLS).__next__
    proc.busy_loop()


@pytest.mark.parametrize(
    "rank, side_kv_addr, blocker",
    [(0, None, None), (0, "ipc://side-kv", None), (0, None, "DSpark"), (1, None, None)],
)
def test_rank0_alone_arms_each_forward_unless_blocked(rank, side_kv_addr, blocker):
    runner = _Runner(blocker=blocker)
    _drive(runner, rank, side_kv_addr)
    is_armed = (rank, side_kv_addr, blocker) == (0, None, None)
    assert runner.armed == [is_armed, False, is_armed]
    assert runner.replies == ([0, 1, 2] if rank == 0 else None)


@pytest.mark.parametrize(
    "after_send, error",
    [(mock.Mock(side_effect=RuntimeError("launch")), "launch"), (int, "already sent")],
)
def test_a_forward_failing_after_its_early_send_ends_the_loop(after_send, error):
    runner = _Runner(after_send=after_send)
    with pytest.raises(RuntimeError, match=error):
        _drive(runner)
    assert runner.replies == [0] and runner._early_output_sink is None


def test_init_arms_rank0_once_its_runner_is_built(monkeypatch):
    # what a worker does to its own process and its GPU's NUMA node, stubbed
    stubbed = ["setup_model_runner_process", "set_process_title", "init_exit_handler"]
    stubbed += ["tune_gc", "cap_worker_threads", "numa_bind_to_node"]
    for name in [*stubbed, "worker_process_name", "local_device_index"]:
        monkeypatch.setattr(async_proc_module, name, mock.Mock())
    monkeypatch.setattr(sys.modules["atom.utils"], "enable_orphan_reaping", mock.Mock())
    monkeypatch.setattr(atexit, "register", mock.Mock())
    monkeypatch.setattr(async_proc_module, "PushSender", lambda addr: _Sent())
    monkeypatch.setattr(async_proc_module, "resolve_obj_by_qualname", lambda q: _Runner)
    monkeypatch.setattr(async_proc_module.AsyncIOProc, "busy_loop", mock.Mock())
    args = ("w", "ipc://out", 0, "x.R", 0, "ipc://kv", None, mock.Mock())
    assert async_proc_module.AsyncIOProc(*args, rpc_output_addr="x")._has_early_output


@pytest.mark.parametrize(
    "shape, reason",
    [({}, None), ({"is_deferred_out": False}, "output not deferred")]
    + [({"drafter": None}, "no drafter"), ({"verify_scheduler": 1}, "DSpark")]
    + [({"kv_transfer_config": {"kv_role": "kv_consumer"}}, "KV transfer")]
    + [({"data_parallel_size": 2}, "DP"), ({"pcp": 2}, "PCP")]
    + [({"runner": "RapidServeModelRunner"}, "RapidServe")],
)
def test_each_shape_names_its_blocker(monkeypatch, shape, reason):
    # a TP-only rank with deferred output and an MTP (EAGLE) drafter, but `shape`
    get = {"is_deferred_out": True, "kv_transfer_config": {}, **shape}.get
    monkeypatch.setattr(runner_module, "get_pcp_world_size", lambda: get("pcp", 1))
    runner = mock.Mock(spec=[], config=mock.Mock())
    runner.tokenID_processor = mock.Mock(is_deferred_out=get("is_deferred_out"))
    runner.drafter = get("drafter", mock.Mock(verify_scheduler=get("verify_scheduler")))
    runner.config.kv_transfer_config = get("kv_transfer_config")
    runner.config.parallel_config.data_parallel_size = get("data_parallel_size", 1)
    cls = getattr(runner_module, get("runner", "ModelRunner"))
    assert cls.early_output_blocker(runner) == reason
