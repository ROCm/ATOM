# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Early output: a deferred step's output leaves before the step's draft
launch, and nothing else changes.

`ModelRunner.postprocess` runs on CPU stand-ins (as test_output_transfer_runner)
with the real `tokenIDProcessor` queues; the draft launch is a stub that
queues its ids through `prepare_draft_ids`, as `propose_draft_token_ids`
does. `AsyncIOProc.busy_loop` runs over a fixed script (as
test_collective_rpc_transport).
"""

import pickle
import types
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest
import torch
from aiter_stub import atom_without_aiter

runner_module = None
async_proc_module = None

K = 3  # draft tokens per request


@pytest.fixture(scope="module", autouse=True)
def _modules():
    global runner_module, async_proc_module
    with atom_without_aiter() as load:
        runner_module = load("atom.model_engine.model_runner")
        async_proc_module = load("atom.model_engine.async_proc")
        yield


@pytest.fixture(autouse=True)
def _cpu(monkeypatch):
    monkeypatch.setattr(runner_module, "sp_is_enabled", lambda: False)
    monkeypatch.setattr(runner_module, "pcp_is_enabled", lambda: False)
    monkeypatch.setattr(runner_module, "get_pcp_world_size", lambda: 1)
    monkeypatch.setattr(
        runner_module, "get_tp_group", lambda: SimpleNamespace(world_size=1)
    )
    monkeypatch.setattr(
        runner_module, "get_pp_group", lambda: SimpleNamespace(world_size=1)
    )
    monkeypatch.setattr(
        runner_module,
        "get_forward_context",
        lambda: SimpleNamespace(spec_decode_metadata=SimpleNamespace()),
    )
    original_empty = torch.empty

    def empty(*args, pin_memory=False, **kwargs):
        return original_empty(*args, **kwargs)

    monkeypatch.setattr(torch, "empty", empty)
    monkeypatch.setattr(torch.cuda, "Event", mock.Mock)
    monkeypatch.setattr(torch.cuda, "current_stream", mock.Mock)
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: mock.MagicMock())


# ---- postprocess: the order, the output, an error after the send


def _processor(log):
    processor = object.__new__(runner_module.tokenIDProcessor)
    processor.async_copy_stream = mock.Mock()
    processor._output_request_capacity = 4
    processor.num_spec_tokens = K
    processor.is_deferred_out = True
    processor.zero_spec_counts = torch.zeros(8, dtype=torch.int32)
    processor.clean()

    def logged(name, method):
        def call(*args, **kwargs):
            log.append(name)
            return method(*args, **kwargs)

        return call

    processor.prepare_sampled_ids = logged(
        "prepare_sampled_ids", processor.prepare_sampled_ids
    )
    processor.recv_draft_token_ids = logged(
        "recv_draft", processor.recv_draft_token_ids
    )
    processor.send_draft_token_ids_to_cpu = logged(
        "send_draft", processor.send_draft_token_ids_to_cpu
    )
    processor.spec_status_queue.send = logged(
        "spec_send", processor.spec_status_queue.send
    )
    return processor


def _batch(req_ids, is_dummy_run=False):
    batch_size = len(req_ids)
    return SimpleNamespace(
        req_ids=list(req_ids),
        total_seqs_num=batch_size,
        is_mixed=False,
        temperatures=np.ones(batch_size, np.float32),
        return_logprobs=[False] * batch_size,
        any_logprobs=False,
        required_channel=None,
        structured_requests=None,
        num_spec_step=K,
        is_dummy_run=is_dummy_run,
    )


def _runner(log, sink=None):
    processor = _processor(log)
    runner = SimpleNamespace(
        tokenID_processor=processor,
        verify_head=SimpleNamespace(ids_agree=True),
        drafter=SimpleNamespace(lossless=None),
        forward_done_event=mock.Mock(),
        _served=None,
        _settle_outputs=None,
        structured_output=None,
        _pp_last_async_out=False,
        _early_output_sink=sink,
        launched=[],
    )
    runner._step_output = types.MethodType(
        runner_module.ModelRunner._step_output, runner
    )

    def draft_or_commit(batch, hidden_states, next_token_ids, rejected, anchors):
        # The draft launch: this step's ids, queued as propose() queues them.
        log.append("draft_launch")
        step = len(runner.launched)
        runner.launched.append(list(batch.req_ids))
        drafts = torch.tensor(
            [[1000 * step + 10 * r + j for j in range(K)] for r in batch.req_ids],
            dtype=torch.int32,
        )
        return processor.prepare_draft_ids(batch, drafts)

    runner._draft_or_commit = draft_or_commit
    return runner


def _step(runner, req_ids, step, is_dummy_run=False):
    """One forward's postprocess: the previous verify's status taken first
    (prepare_model), then a verify with `step`-dependent ids and counts."""
    processor = runner.tokenID_processor
    processor.prev_rejected_num, processor.prev_bonus_num = processor.recv_spec_status()
    batch_size = len(req_ids)
    ids = torch.tensor(
        [[100 * step + 10 * r + j for j in range(K + 1)] for r in req_ids],
        dtype=torch.int32,
    )
    bonus = torch.tensor([(step + r) % (K + 1) for r in req_ids], dtype=torch.int32)
    status = torch.stack(
        [bonus, K - bonus, torch.arange(batch_size, dtype=torch.int32)]
    )
    verified = SimpleNamespace(token_ids=ids, spec_status=status)
    batch = _batch(req_ids, is_dummy_run)
    return runner_module.ModelRunner.postprocess(
        runner,
        batch,
        runner_module._step_sampling(
            batch, torch.ones(batch_size), None, None, True, False
        ),
        runner_module.LmHeadOutput(verified, None),
        hidden_states=None,
    )


# Request 8 ends with the output of step 1 (the engine learns it at step 2's
# output, which already ran for it), as a request hitting max_tokens or a stop.
SCHEDULE = [[7, 8], [7, 8], [7, 8], [7], [7], [9, 7]]


def _public_fields(out):
    """Every public attribute of a step output, arrays with their dtype."""
    fields = {}
    for name, value in vars(out).items():
        if name.startswith("_"):
            continue  # a cache derived from the public fields
        if isinstance(value, np.ndarray):
            value = ("ndarray", value.dtype.str, value.shape, value.tolist())
        fields[name] = value
    return fields


def _run(sink_on):
    """SCHEDULE through postprocess; -> (per-step call logs, each step's
    output as the engine receives it, the draft launches)."""
    per_step, sent, outs = [], [], []
    runner = _runner(
        per_step,
        sink=(lambda o: per_step.append("sink") or sent.append(o)) if sink_on else None,
    )
    logs = []
    for step, req_ids in enumerate(SCHEDULE):
        per_step.clear()
        n_sent = len(sent)
        out = _step(runner, req_ids, step)
        logs.append(list(per_step))
        if sink_on:
            assert out is None
            assert len(sent) == n_sent + 1
            out = sent[-1]
        outs.append(pickle.loads(pickle.dumps(out)))
    return logs, outs, runner.launched


BASE_ORDER = [
    "prepare_sampled_ids",
    "spec_send",
    "draft_launch",
    "recv_draft",
    "send_draft",
]
EARLY_ORDER = [
    "prepare_sampled_ids",
    "spec_send",
    "recv_draft",
    "sink",
    "draft_launch",
    "send_draft",
]


def test_without_a_sink_every_step_keeps_the_base_order():
    logs, outs, launched = _run(sink_on=False)
    assert logs == [BASE_ORDER] * len(SCHEDULE)
    assert launched == SCHEDULE
    assert outs[0].req_ids == [] and outs[0].draft_token_ids.size == 0


def test_the_previous_output_leaves_before_the_draft_launch():
    logs, _, _ = _run(sink_on=True)
    assert logs == [EARLY_ORDER] * len(SCHEDULE)


def test_each_early_output_equals_the_base_builders_output():
    """Field for field (arrays by dtype, shape and values) what postprocess
    returns through `_step_output` without a sink, sent once per step, and
    the same draft launches: the request that ended (8) is drafted only where
    the base drafts it (steps 1-2, already scheduled) and never after."""
    _, base_outs, base_launched = _run(sink_on=False)
    _, early_outs, early_launched = _run(sink_on=True)
    assert all(type(o) is runner_module.ScheduledBatchOutput for o in early_outs)
    assert [_public_fields(o) for o in early_outs] == [
        _public_fields(o) for o in base_outs
    ]
    assert early_launched == base_launched == SCHEDULE
    assert all(8 not in ids for ids in early_launched[3:])
    # each step's output reports the previous step's requests exactly once
    assert [o.req_ids for o in early_outs] == [[]] + SCHEDULE[:-1]
    # the drafts that left early are the previous step's launch, not this one's
    assert early_outs[2].draft_token_ids.tolist() == [
        [1000 + 10 * r + j for j in range(K)] for r in (7, 8)
    ]


def test_a_dummy_run_keeps_the_base_order_and_returns_its_output():
    sent, log = [], []
    runner = _runner(log, sink=sent.append)
    out = _step(runner, [7], 0, is_dummy_run=True)
    assert sent == [] and out is not None
    assert log == BASE_ORDER


def test_a_step_serving_its_own_drafts_keeps_the_base_order():
    """Drafts a step override serves are not the drafter's own, so the early
    send does not apply: the step returns its output as before."""
    sent, log = [], []
    runner = _runner(log, sink=sent.append)
    runner._served = SimpleNamespace(
        output_stream=None, served_draft_ids=lambda batch_size: None
    )
    out = _step(runner, [7], 0)
    assert sent == [] and out is not None
    assert log == BASE_ORDER


def test_an_error_in_the_draft_launch_after_the_send_still_raises():
    sent = []
    runner = _runner([], sink=sent.append)
    _step(runner, [7], 0)

    def failing(*args):
        raise RuntimeError("draft launch failed")

    runner._draft_or_commit = failing
    with pytest.raises(RuntimeError, match="draft launch failed"):
        _step(runner, [7], 1)
    assert len(sent) == 2  # the output went out once, then the error surfaced


def test_a_draft_launch_that_queues_nothing_is_an_error():
    """A step's drafts must be queued for the next step's early output."""
    sent = []
    runner = _runner([], sink=sent.append)
    runner._draft_or_commit = lambda *args: None
    with pytest.raises(RuntimeError, match="draft ids were not queued"):
        _step(runner, [7], 0)


# ---- AsyncIOProc: who arms, one reply per forward, errors after the send


class _Sent:
    def __init__(self):
        self.sent = []

    def send(self, result):
        self.sent.append(pickle.loads(pickle.dumps(result)))


class _Runner:
    """forward(n): sends n through the sink when one is armed (as postprocess
    does) and returns None; otherwise returns n. `fail` raises after the
    send, `resend` returns n after it."""

    def __init__(self, blocker=None, fail=False, resend=False):
        self.blocker, self.fail, self.resend, self.armed = blocker, fail, resend, []
        self._early_output_sink = None

    def early_output_blocker(self):
        return self.blocker

    def forward(self, n):
        sink = self._early_output_sink
        self.armed.append(sink is not None)
        if sink is None:
            return n
        sink(n)
        if self.fail:
            raise RuntimeError("draft launch failed")
        return n if self.resend else None


def _proc(runner, rank=0, side_kv_addr=None):
    """An AsyncIOProc as `AsyncIOProcManager` builds rank `rank`: every rank
    has a KV aggregation channel, only rank 0 the primary one. Early output
    is resolved by the same `_init_early_output` call `__init__` makes."""
    proc = object.__new__(async_proc_module.AsyncIOProc)
    proc.label = f"test-rank-{rank}"
    proc.rank = rank
    proc.runners = [runner]
    proc.all_ranks_barrier = None
    proc.primary_output = _Sent() if rank == 0 else None
    proc.kv_output = _Sent()
    proc.rpc_output = _Sent()
    proc._init_early_output(side_kv_addr)
    return proc


def _drive(proc, calls):
    it = iter(list(calls) + [("exit", [])])
    proc.get_func = lambda: next(it)
    proc.busy_loop()
    return proc.primary_output.sent if proc.primary_output is not None else None


def test_rank0_arms_beside_the_kv_aggregation_channel():
    """A deployed rank 0 has a KV aggregation channel (every rank has one)
    and no side KV channel; that channel must not keep it off."""
    runner = _Runner()
    proc = _proc(runner)
    assert proc.kv_output is not None and proc._early_output
    assert _drive(proc, [("forward", [0]), ("forward", [1])]) == [0, 1]
    assert runner.armed == [True, True]
    assert runner._early_output_sink is None  # disarmed after each forward


@pytest.mark.parametrize(
    "rank, side_kv_addr, blocker",
    [(0, "ipc://side-kv", None), (0, None, "DSpark"), (1, None, None)],
    ids=["side-kv-channel", "runner-blocker", "not-rank-0"],
)
def test_a_blocked_rank_never_arms_and_replies_as_before(rank, side_kv_addr, blocker):
    runner = _Runner(blocker=blocker)
    proc = _proc(runner, rank=rank, side_kv_addr=side_kv_addr)
    assert not proc._early_output
    sent = _drive(proc, [("forward", [5])])
    assert runner.armed == [False]
    assert sent == ([5] if rank == 0 else None)


def test_an_error_after_the_early_send_ends_the_loop_after_one_reply():
    proc = _proc(_Runner(fail=True))
    with pytest.raises(RuntimeError, match="draft launch failed"):
        _drive(proc, [("forward", [5]), ("forward", [6])])
    assert proc.primary_output.sent == [5]
    assert proc.runners[0]._early_output_sink is None


def test_a_forward_that_also_returns_its_sent_output_is_an_error():
    proc = _proc(_Runner(resend=True))
    with pytest.raises(RuntimeError, match="already sent"):
        _drive(proc, [("forward", [5])])
    assert proc.primary_output.sent == [5]


# ---- the runner's blockers


def _runner_shape(**over):
    """A rank of a TP-only deployment with deferred output and an MTP (EAGLE)
    drafter that proposes, no KV transfer: the shape early output serves."""
    fields = {
        "tokenID_processor": SimpleNamespace(
            is_deferred_out=True, is_pipeline_parallel=False, is_pd_producer=False
        ),
        "drafter": SimpleNamespace(context_kv_only=False),
        "config": SimpleNamespace(
            kv_transfer_config={},
            parallel_config=SimpleNamespace(data_parallel_size=1),
        ),
    }
    fields.update(over)
    return SimpleNamespace(**fields)


def _processor_shape(**over):
    fields = {
        "is_deferred_out": True,
        "is_pipeline_parallel": False,
        "is_pd_producer": False,
    }
    fields.update(over)
    return SimpleNamespace(**fields)


def test_the_tp_only_deferred_drafter_shape_has_no_blocker():
    runner = _runner_shape()
    assert runner_module.ModelRunner.early_output_blocker(runner) is None


@pytest.mark.parametrize(
    "over, reason",
    [
        (
            {"tokenID_processor": _processor_shape(is_deferred_out=False)},
            "output not deferred",
        ),
        ({"drafter": None}, "no drafter"),
        ({"drafter": SimpleNamespace(context_kv_only=True)}, "context-only drafter"),
        (
            {"drafter": SimpleNamespace(context_kv_only=False, verify_scheduler=1)},
            "DSpark",
        ),
        ({"tokenID_processor": _processor_shape(is_pipeline_parallel=True)}, "PP"),
        ({"tokenID_processor": _processor_shape(is_pd_producer=True)}, "P/D producer"),
        (
            {
                "config": SimpleNamespace(
                    kv_transfer_config={"kv_role": "kv_consumer"},
                    parallel_config=SimpleNamespace(data_parallel_size=1),
                )
            },
            "KV transfer",
        ),
        (
            {
                "config": SimpleNamespace(
                    kv_transfer_config={},
                    parallel_config=SimpleNamespace(data_parallel_size=2),
                )
            },
            "DP",
        ),
        (
            {
                "config": SimpleNamespace(
                    kv_transfer_config={},
                    parallel_config=SimpleNamespace(data_parallel_size=1),
                    enable_rapidserve=True,
                )
            },
            "RapidServe",
        ),
    ],
)
def test_other_shapes_name_their_blocker(over, reason):
    runner = _runner_shape(**over)
    assert runner_module.ModelRunner.early_output_blocker(runner) == reason


@pytest.mark.parametrize("group, reason", [("pp", "PP group"), ("pcp", "PCP")])
def test_pp_and_pcp_groups_block(monkeypatch, group, reason):
    if group == "pp":
        monkeypatch.setattr(
            runner_module, "get_pp_group", lambda: SimpleNamespace(world_size=2)
        )
    else:
        monkeypatch.setattr(runner_module, "get_pcp_world_size", lambda: 2)
    runner = _runner_shape()
    assert runner_module.ModelRunner.early_output_blocker(runner) == reason
