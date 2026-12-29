# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Last PP stage over the IPC boundary: completions keep FIFO order and a
deferred output is collected only after the next forward is launched, with a
drafter only under ATOM_PP_LAST_STAGE_AHEAD and where it skips propose. Then a
report leaves once the device has run all that its forward put on the stream."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch
from aiter_stub import atom_without_aiter, stubbed_aiter

with stubbed_aiter():
    from atom.model_engine.pp_engine_core import PPEngineCoreProc

PENDING = "PP_OUTPUT_PENDING"


def _batch(rid, output=True, ack=False):
    return SimpleNamespace(
        req_ids=[rid],
        connector_meta_output=None,
        produces_output=lambda: output,
        pp_completion_ack=ack,
    )


def _drive(batches, call_func, events, pending, *, idle_polls=3, held=lambda: False):
    """The last stage's loop over ``batches``, its runner's calls answered by
    ``call_func``, until ``idle_polls`` after the feed is drained. Polls, with how
    many outputs are ``pending`` then, completions and the stop go to ``events``."""
    proc = PPEngineCoreProc.__new__(PPEngineCoreProc)
    proc.is_last = True
    proc.pp_last_async_out = True
    proc.kv_transfer_enabled = False
    proc.scheduler = MagicMock()
    proc.scheduler.kv_connector = None
    proc.utility_handler = MagicMock()
    proc.utility_queue = MagicMock()
    proc._is_engine_held = held
    feed = list(batches)
    polls = iter(range(len(batches) + idle_polls + 1))

    def stopped():
        if next(polls) < len(batches) + idle_polls:
            return False
        events.append(("stop",))
        return True

    proc.pull_and_process_input_queue = stopped

    def recv_metadata(timeout_ms):
        events.append(("poll", timeout_ms, len(pending)))
        return feed.pop(0) if feed else None

    proc.pp_transport = MagicMock()
    proc.pp_transport.recv_metadata.side_effect = recv_metadata
    proc.pp_transport.send_completion.side_effect = lambda ids, out=None: events.append(
        ("done", ids[0], out)
    )
    proc.runner_mgr = MagicMock()
    proc.runner_mgr.call_func.side_effect = call_func
    proc._downstream_busy_loop()


def _run(batches, *, held_from=None, **drive):
    """Drive the last stage's loop over ``batches``, the engine held from the event
    ``held_from`` on; the events it produced."""
    events, pending = [], []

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

    def held():
        return held_from in events

    _drive(batches, call_func, events, pending, held=held, **drive)
    return events


def _without_polls(events):
    return [e for e in events if e[0] != "poll"]


def test_deferred_output_collected_after_next_forward():
    events = _run([_batch(1), _batch(2), _batch(3)])
    assert _without_polls(events) == [
        ("forward", 1),
        ("forward", 2),
        ("collect",),
        ("done", 1, "out1"),
        ("forward", 3),
        ("collect",),
        ("done", 2, "out2"),
        ("collect",),
        ("done", 3, "out3"),
        ("stop",),
    ]
    # A deferred output never waits behind a blocking metadata poll.
    assert all(e[1] == 0 for e in events if e[0] == "poll" and e[2])


def test_middle_chunk_ack_waits_behind_deferred_output():
    events = _run([_batch(1), _batch(2, output=False, ack=True), _batch(3)])
    assert [e[1] for e in events if e[0] == "done"] == [1, 2, 3]


def test_a_held_engine_reports_what_it_owes():
    """A pause waits for the pipeline to drain, so the head must hear of it."""
    events = _run([_batch(1)], held_from=("forward", 1))
    assert _without_polls(events) == [
        ("forward", 1),
        ("collect",),
        ("done", 1, "out1"),
        ("stop",),
    ]


def test_a_stage_that_stops_reports_what_it_owes():
    events = _run([_batch(1), _batch(2)], idle_polls=0)
    assert _without_polls(events) == [
        ("forward", 1),
        ("forward", 2),
        ("collect",),
        ("done", 1, "out1"),
        ("stop",),
        ("collect",),
        ("done", 2, "out2"),
    ]


# ---- the real runner behind the loop ----------------------------------------------


class _Stream:
    """The forward's stream. It runs nothing before the host waits for it: ids read
    too early show, and so does work that no event covers."""

    def __init__(self):
        self.work, self.num_run = [], 0

    def put(self, name, run=lambda: None):
        self.work.append((name, run))

    def run(self, end):
        """The host waits for the first ``end`` pieces of work."""
        for _name, run in self.work[self.num_run : end]:
            run()
        self.num_run = max(self.num_run, end)

    def event(self):
        """`torch.cuda.Event`."""
        event = SimpleNamespace(end=0)
        event.record = lambda _stream=None: setattr(event, "end", len(self.work))
        event.synchronize = lambda: self.run(event.end)
        return event


class _Ids:
    """Sampled ids on the device, or the host's copy of them; ``log`` has when the
    host reads them."""

    def __init__(self, stream, log, ids, on_host=False):
        self.stream, self.log, self.ids, self.on_host = stream, log, ids, on_host

    def tolist(self):
        if not self.on_host:
            self.stream.run(len(self.stream.work))
        self.log.append(("read", list(self.ids)))
        return list(self.ids)

    def to(self, device, non_blocking):
        assert (device, non_blocking) == ("cpu", True)
        copy = _Ids(self.stream, self.log, [None] * len(self.ids), on_host=True)
        self.stream.put("copy", lambda: copy.ids.__setitem__(slice(None), self.ids))
        return copy

    def view(self, *shape):
        return torch.tensor(self.ids, dtype=torch.int32).view(*shape)


@pytest.fixture(scope="module")
def runner_module():
    with atom_without_aiter() as load:
        yield load("atom.model_engine.model_runner")


def _forwarded(rid, seqs=1, output=True, logprobs=False, constrained=False):
    """A batch as the loop and the runner read it; its ids are 10 * rid, ..."""
    batch = _batch(rid, output=output, ack=not output)
    batch.req_ids = [rid + 100 * i for i in range(seqs)]
    vars(batch).update(
        constrained=constrained,
        total_seqs_num=seqs,
        total_seqs_num_prefill=seqs,
        is_final_chunk=[output] * seqs,
        is_dummy_run=False,
        flush_prev=False,
        temperatures=np.zeros(seqs, np.float32),
        any_logprobs=logprobs,
        logprob_rows=None,
        return_logprobs=[logprobs] * seqs,
        required_channel=None,
        structured_requests=None,
        num_spec_step=0,
        is_mixed=False,
        next_token_ids=None,
    )
    return batch


def _producer_runner(mod, monkeypatch, stream, log, *, proposes):
    """The last stage's runner of a P/D producer with a drafter: the real `forward`,
    `postprocess` and `pp_collect_output` over a model, a sampler and a drafter that
    only put their names on ``stream``."""
    for name in ("sp_is_enabled", "pcp_is_enabled"):
        monkeypatch.setattr(mod, name, lambda: False)
    monkeypatch.setattr(mod, "get_pcp_world_size", lambda: 1)
    monkeypatch.setattr(mod, "get_tp_group", lambda: SimpleNamespace(world_size=1))
    last_of_8 = SimpleNamespace(world_size=8, is_last_rank=True)
    monkeypatch.setattr(mod, "get_pp_group", lambda: last_of_8)
    monkeypatch.setattr(mod, "get_kvconnector", lambda: None)
    monkeypatch.setattr(mod, "gather_token_logprobs", lambda *_, **__: (None,))
    monkeypatch.setattr(mod, "pack_token_logprobs", lambda _: None)
    constraint = SimpleNamespace(commit=lambda *_: None)

    def apply(_runner, batch, *_):
        return constraint if batch.constrained else None

    monkeypatch.setattr(mod, "TokenConstraints", SimpleNamespace(apply=apply))
    monkeypatch.setattr(mod.torch.cuda, "Event", stream.event)
    context = SimpleNamespace(
        spec_decode_metadata=None,
        attn_metadata="step",
        context=SimpleNamespace(positions=None),
    )
    monkeypatch.setattr(mod, "get_forward_context", lambda: context)
    monkeypatch.setattr(mod, "reset_forward_context", lambda: None)

    processor = object.__new__(mod.tokenIDProcessor)
    vars(processor).update(
        is_deferred_out=False,
        is_pipeline_parallel=True,
        prev_batch=None,
        zero_spec_counts=torch.zeros(16, dtype=torch.int32),
        input_ids=SimpleNamespace(gpu=torch.zeros(8, dtype=torch.int32)),
    )
    runner = object.__new__(mod.ModelRunner)
    vars(runner).update(
        rank=0,
        config=SimpleNamespace(parallel_config=SimpleNamespace(data_parallel_size=1)),
        tokenID_processor=processor,
        drafter=SimpleNamespace(
            context_kv_only=not proposes,
            draft_kv_duplicates_propose=False,
            compute_draft_kv=lambda *_: stream.put("window"),
            prepare_inputs=torch.arange,
        ),
        attn_metadata_builder=SimpleNamespace(
            commit_speculative_state=lambda *_: stream.put("commit")
        ),
        forward_done_event=stream.event(),
        structured_output=SimpleNamespace(errors={3: "no such rule"}),
        _served=None,
        _settle_outputs=None,
        _pp_pending_out=[],
        _kv_pool_memory=lambda: SimpleNamespace(writes_issued=lambda: None),
    )
    for name in (
        "_advance_forward_vars",
        "_gate_staging_reuse",
        "_mark_staging_h2d_enqueued",
        "_settle_target_pcp_split",
        "_finish_pp_aux",
        "_record_forward_vars_event",
    ):
        setattr(runner, name, lambda *_: None)
    runner.prepare_model = lambda batch, *_: (None, None, None, None, True, False)

    def run_model(_input_ids, batch):
        log.append(("launch", batch.req_ids[0]))
        stream.put("model")
        return torch.zeros(batch.total_seqs_num, 8)

    def sampler(logits, *_, **__):
        _launch, rid = log[-1]
        stream.put("sample")
        return _Ids(stream, log, [10 * rid + i for i in range(len(logits))])

    runner.run_model, runner.sampler = run_model, sampler
    runner.run_lm_head = lambda batch, *_: mod.LmHeadOutput(
        None, torch.zeros(batch.total_seqs_num, 1, 8)
    )
    runner.propose_draft_token_ids = lambda batch, *_: np.full(
        (batch.total_seqs_num, 1), 7
    )
    return runner


def _serve(mod, monkeypatch, batches, *, ahead, proposes=False):
    """The loop over that runner: ``log``, what the host did in order; ``done``, the
    completions the head got; ``work``, what the stream was given; ``early``, the
    deferred batches reported before all their forward gave it had run."""
    monkeypatch.setenv("ATOM_PP_LAST_STAGE_AHEAD", "1" if ahead else "0")
    stream, log, events, ends, early = _Stream(), [], [], {}, []
    runner = _producer_runner(mod, monkeypatch, stream, log, proposes=proposes)

    def call_func(name, *args, wait_out=False):
        if name == "flush_pp_send":
            return True
        out = getattr(runner, name)(*args)
        if name == "forward":
            ends[args[0].req_ids[0]] = len(stream.work)
        elif name == "pp_collect_output" and stream.num_run < ends[out.req_ids[0]]:
            early.append(out.req_ids[0])
        return out

    _drive(batches, call_func, events, runner._pp_pending_out)
    done = [(e[1], e[2]) for e in events if e[0] == "done"]
    work = [name for name, _run in stream.work]
    return SimpleNamespace(log=log, done=done, work=work, early=early)


def _fields(completions):
    """What the head reads of each completion."""
    return [
        (
            rid,
            (
                None
                if out is None
                else (
                    out.req_ids,
                    out.token_ids,
                    out.num_rejected.tolist(),
                    out.num_bonus.tolist(),
                    (
                        None
                        if out.draft_token_ids is None
                        else out.draft_token_ids.tolist()
                    ),
                    out.is_deferred_out,
                    out.logprobs,
                    out.dspark_ell,
                    out.constraint_errors,
                )
            ),
        )
        for rid, out in completions
    ]


def test_a_producer_with_a_drafter_launches_before_it_reads(runner_module, monkeypatch):
    """The drafter's window and its commit are behind the forward on the stream and
    in front of the ids' copy: a report covers them, and nothing waits for ids."""
    batches = [_forwarded(1, seqs=2), _forwarded(2), _forwarded(3)]
    served = _serve(runner_module, monkeypatch, batches, ahead=True)
    assert served.log == [
        ("launch", 1),
        ("launch", 2),
        ("read", [10, 11]),
        ("launch", 3),
        ("read", [20]),
        ("read", [30]),
    ]
    assert served.work == ["model", "window", "sample", "commit", "copy"] * 3
    assert served.early == []
    tokens = [out.token_ids for _, out in served.done]
    assert tokens == [[(10,), (11,)], [(20,)], [(30,)]]


def test_without_the_switch_a_producer_reads_before_it_launches(
    runner_module, monkeypatch
):
    batches = [_forwarded(1), _forwarded(2)]
    served = _serve(runner_module, monkeypatch, batches, ahead=False)
    assert served.log == [("launch", 1), ("read", [10]), ("launch", 2), ("read", [20])]
    assert served.work == ["model", "window", "sample", "commit"] * 2


def test_the_head_gets_the_same_completions_in_the_same_order(
    runner_module, monkeypatch
):
    """Outputs, middle chunks and batches that are not deferred."""

    def completions(ahead):
        batches = [
            _forwarded(1, seqs=3),
            _forwarded(2, output=False),
            _forwarded(3),
            _forwarded(4, logprobs=True),
            _forwarded(5),
            _forwarded(6, output=False),
            _forwarded(7, constrained=True),
            _forwarded(8, seqs=2),
        ]
        served = _serve(runner_module, monkeypatch, batches, ahead=ahead)
        assert served.early == []
        return _fields(served.done)

    reported = completions(True)
    assert [rid for rid, _ in reported] == [1, 2, 3, 4, 5, 6, 7, 8]
    assert reported == completions(False)


@pytest.mark.parametrize("extra", ["logprobs", "constrained"])
def test_a_report_with_more_than_ids_leaves_before_the_next_launch(
    runner_module, monkeypatch, extra
):
    batches = [_forwarded(1, **{extra: True}), _forwarded(2)]
    served = _serve(runner_module, monkeypatch, batches, ahead=True)
    assert served.log == [("launch", 1), ("read", [10]), ("launch", 2), ("read", [20])]


def test_a_drafter_that_proposes_still_waits_for_its_batch(runner_module, monkeypatch):
    batches = [_forwarded(1), _forwarded(2)]
    served = _serve(runner_module, monkeypatch, batches, ahead=True, proposes=True)
    assert served.log == [("launch", 1), ("read", [10]), ("launch", 2), ("read", [20])]
    drafts = [out.draft_token_ids.tolist() for _, out in served.done]
    assert drafts == [[[7]], [[7]]]
