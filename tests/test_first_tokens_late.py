# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""ATOM_DSPARK_PD_REPLY_AT_LAUNCH, the engine's and the worker process's half
(`atom.model_engine.first_tokens`); the runner's step is in
`test_first_tokens_runner.py`.

A prefill pass that finishes prompts replies when it is launched and its
sampled ids follow in a second message. Checked, CPU only, with the real
scheduler and MoRI-IO's scheduler half:
  * what leaves the engine for a request, and what the engine keeps of it, is
    what the reply with its ids gave, whichever message comes first; an abort
    before, between or after them; exactly one output each;
  * the messages over real sockets, and a failure on either thread ends the
    process that would otherwise wait;
  * two DP ranks in the real busy loop over a simulated device: as many
    forwards and votes on each, one right first token a request, every block and
    state slot back, and nothing lost at shutdown;
  * the wait before the next pass is scheduled;
  * off, or where it does not apply, nothing is tagged.
"""

from __future__ import annotations

import copy
import pickle
import queue
import random
import tempfile
import threading
import time
import types
from types import SimpleNamespace

import pytest
import torch
import zmq
from aiter_stub import atom_under_stubs, stubbed_aiter
from conftest import MockConfig
from test_umbp_pool_scheduler import PROMPT, _scheduler, ranks  # noqa: F401

from atom.kv_transfer.disaggregation.types import KVConnectorOutput
from atom.model_engine.first_tokens import (
    TOKEN_LATER,
    FirstTokens,
    FirstTokenSender,
    HeldFirstTokens,
    held_first_tokens,
)
from atom.model_engine.scheduler import ScheduledBatchOutput, Scheduler
from atom.model_engine.sequence import Sequence, SequenceStatus, get_exit_sequence
from atom.sampling_params import SamplingParams
from atom.utils import tracepoints
from atom.utils.zmq_push import PushSender

with stubbed_aiter():
    from atom.model_engine import engine_core
    from atom.model_engine.async_proc import AsyncIOProc, AsyncIOProcManager
    from atom.model_engine.block_table_codec import BlockTableDeltaEncoder
    from atom.model_engine.engine_core import DPEngineCoreProc, EngineCore

EOS, STOP = 2, 9
P_CONFIG = SimpleNamespace(
    kv_transfer_config={"kv_role": "kv_producer"},
    pipeline_parallel_size=1,
    speculative_config=SimpleNamespace(use_dspark=lambda: True),
)


@pytest.fixture(scope="module")
def moriio():
    with atom_under_stubs() as load:
        return load("atom.kv_transfer.disaggregation.moriio.moriio_connector")


@pytest.fixture
def on(monkeypatch):
    monkeypatch.setenv("ATOM_DSPARK_PD_REPLY_AT_LAUNCH", "1")
    monkeypatch.setenv("ATOM_DSPARK_PD_IMMEDIATE_OUTPUT", "1")
    monkeypatch.setenv("ATOM_DSPARK_PD_SCHEDULE_LEAD_MS", "0")
    monkeypatch.setenv("ATOM_HOST_IP", "10.0.0.1")


def prefill_scheduler(moriio, slots=6, blocks=600, state=True):
    """A producer's scheduler: a state slot a request, MoRI-IO's send claims."""
    pools = {"pool_entries": {"state": slots}, "pool_entries_per_req": {"state": 1}}
    sched = Scheduler(
        MockConfig(
            num_kvcache_blocks=blocks,
            enable_prefix_caching=True,
            max_num_seqs=slots,
            max_num_batched_tokens=128,
            max_model_len=512,
            stop_token_ids=[STOP],
            **(pools if state else {}),
        )
    )
    sched.kv_connector = moriio.MoRIIOConnectorScheduler(
        types.SimpleNamespace(
            kv_transfer_config={
                "kv_role": "kv_producer",
                "kv_connector": "moriio",
                "protocol": "fabric",
                "moriio_mode": "write",
                "handshake_port": 7301,
            },
            tensor_parallel_size=1,
            pipeline_parallel_size=1,
            parallel_config=types.SimpleNamespace(
                data_parallel_size=1, data_parallel_rank=0
            ),
            kv_cache_block_size=4,
            decode_context_parallel_size=1,
            state_transfer_slots=0,
            speculative_config=None,
        )
    )
    return sched


def request(prompt, stops=(), **params):
    return Sequence(
        list(prompt),
        4,
        SamplingParams(**{"max_tokens": 1, **params}),
        stop_token_sequences=[list(s) for s in stops],
        has_per_req_cache=True,
    )


def make_engine(sched, cls=EngineCore, mgr=None):
    engine = cls.__new__(cls)
    engine.label = "test"
    engine.scheduler = sched
    engine.output_queue = queue.Queue()
    engine.stream_output_queue = queue.Queue()
    engine.input_queue = queue.Queue()
    engine.utility_queue = queue.Queue()
    engine.kv_transfer_enabled = True
    engine._release_attention_requests = False
    engine._wake_event = threading.Event()
    engine._next_idle_kv_drain = 0.0
    engine._ingested_seqs = 0
    engine.runner_mgr = mgr or SimpleNamespace(proc_num=1, call_func=lambda *a: None)
    engine.first_tokens = held_first_tokens(engine, P_CONFIG)
    engine.runner_mgr.first_tokens = engine.first_tokens
    return engine


def reply(batch, tokens=None):
    """The worker's reply to ``batch``: with its ids, or ahead of them."""
    later = tokens is None
    out = ScheduledBatchOutput(
        req_ids=list(batch.req_ids),
        token_ids=[(TOKEN_LATER if later else tokens[r],) for r in batch.req_ids],
        num_rejected=None,
        num_bonus=None,
        draft_token_ids=None,
    )
    if later:
        out.first_tokens_tag = batch.first_tokens_tag
        out.first_tokens_rows = int(batch.total_tokens_num)
    return out


def drain(q):
    out = []
    while not q.empty():
        out.append(q.get_nowait())
    return out


# When the request came and when its source expires, and the port of the engine.
NOT_COMPARED = ("remote_port", "source_deadline")


def kept(seq):
    """What the front end gets of a finished request, and the engine keeps."""
    state = {k: repr(v) for k, v in vars(seq).items()}
    assert seq.first_token_time > 0
    state["kv_transfer_params_output"] = {
        k: v for k, v in seq.kv_transfer_params_output.items() if k not in NOT_COMPARED
    }
    return {
        k: v
        for k, v in state.items()
        if "_time" not in k and "=" not in v and k != "_deferred_save_at"
    }


# ---- what leaves is what left before ----------------------------------------

CASES = {
    "max_tokens": ({}, (), 77),
    "eos": ({}, (), EOS),
    "stop token": ({}, (), STOP),
    "ignored eos": ({"ignore_eos": True}, (), EOS),
    "ignored stop token": ({"ignore_eos": True}, (), STOP),
    "stop sequence": ({}, ((8, 77),), 77),
    "a stop sequence that does not match": ({}, ((7, 77),), 77),
    "stop sequence before eos": ({}, ((EOS,),), EOS),
}


@pytest.mark.parametrize("first", ["reply", "ids"])
@pytest.mark.parametrize("case", CASES)
def test_the_output_is_the_one_a_full_reply_gives(moriio, on, case, first):
    params, stops, token = CASES[case]

    def run(late):
        Sequence.counter = iter(range(100))
        sched = prefill_scheduler(moriio)
        engine = make_engine(sched)
        # One prompt that ends in the pass and one it only begins.
        seqs = [request(range(1, 9), stops, **params), request(range(1000, 1200))]
        for seq in seqs:
            sched.add(seq)
        batch, active = sched.schedule()
        assert list(batch.is_final_chunk) == [True, False]
        ids = {seqs[0].id: token, seqs[1].id: 5}
        if late:
            engine.first_tokens.offer(batch, active)
            assert batch.first_tokens_tag == 1
            message = FirstTokens(1, ids, time.monotonic())
            if first == "ids":
                engine.first_tokens.arrived(message)
            engine._postprocess(active.values(), reply(batch), batch)
            # Out of the scheduler at the reply, before any id is here.
            assert list(sched.running) == [seqs[1]]
            assert list(sched.deferred_free_blocks) == [seqs[0].id]
            if first == "reply":
                assert engine.output_queue.empty()
                assert not engine.first_tokens.none_out()
                came = time.time()
                engine.first_tokens.arrived(message)
                assert seqs[0].first_token_time >= came  # not at the reply
            assert engine.first_tokens.none_out()
        else:
            engine._postprocess(active.values(), reply(batch, ids), batch)
        out = drain(engine.output_queue)
        (kind, streams), finished = out
        assert kind == "STREAM" and finished == [seqs[0]]
        return streams, kept(seqs[0]), kept_running(sched, seqs[1])

    def kept_running(sched, seq):
        return (
            seq.num_cached_tokens,
            list(seq.token_ids),
            sched.total_finished_requests,
            sched.total_generation_tokens,
            sched.block_manager.kv.num_free,
            sched.block_manager.state.num_free(),
            sorted(sched.kv_connector._awaiting_send),
        )

    full, late = run(False), run(True)
    differ = {k: (v, late[1][k]) for k, v in full[1].items() if v != late[1][k]}
    assert not differ and full[1].keys() == late[1].keys()
    assert full[2] == late[2]
    for streams in (full[0], late[0]):
        for name in NOT_COMPARED:
            streams[0][1].kv_transfer_params_output.pop(name)
    assert full[0] == late[0]
    [(_, output)] = late[0]
    assert output.output_tokens == [token] and output.finished
    assert output.kv_transfer_params_output["first_token_id"] == token


def pass_of(engine, seqs):
    """Schedule ``seqs``, whose prompts all end in the pass, and offer it."""
    for seq in seqs:
        engine.scheduler.add(seq)
    batch, active = engine.scheduler.schedule()
    assert all(batch.is_final_chunk) and len(batch.req_ids) == len(seqs)
    engine.first_tokens.offer(batch, active)
    assert batch.first_tokens_tag is not None
    return batch, active


def outputs(engine):
    """[(request id, token or None)] in the order they left."""
    out = []
    for item in drain(engine.output_queue):
        if isinstance(item, tuple):
            out += [("stream", r, o.output_tokens[0]) for r, o in item[1]]
        else:
            out += [("done", s.id, s.leave_reason) for s in item]
    return out


@pytest.mark.parametrize("late", [True, False])
def test_the_first_token_is_traced_when_its_id_is_here(moriio, on, late):
    engine = make_engine(prefill_scheduler(moriio))
    batch, active = pass_of(engine, [a := request(range(1, 5))])
    notes = []
    tracepoints.arm(lambda kind, seq_id, _: notes.append((kind, seq_id)))
    first = (tracepoints.D_FIRST, a.id)
    try:
        out = reply(batch) if late else reply(batch, {a.id: 70})
        engine._postprocess(active.values(), out, batch)
        assert notes.count(first) == (not late)
        if late:
            engine.first_tokens.arrived(FirstTokens(1, {a.id: 70}, 0.0))
        assert notes.count(first) == 1
    finally:
        tracepoints.disarm()


def test_an_abort_before_the_reply_leaves_at_once_and_takes_no_token(moriio, on):
    engine = make_engine(prefill_scheduler(moriio))
    a, b = request(range(1, 5)), request(range(11, 15))
    batch, active = pass_of(engine, [a, b])
    assert engine.scheduler.abort_request(a.id)
    engine._postprocess(active.values(), reply(batch), batch)
    assert outputs(engine) == [("done", a.id, "aborted")]
    # No handoff, and its blocks and slot are back.
    assert a.kv_transfer_params_output is None and not a.block_table
    assert list(engine.scheduler.deferred_free_blocks) == [b.id]
    engine.first_tokens.arrived(FirstTokens(1, {a.id: 70, b.id: 71}, 0.0))
    assert outputs(engine) == [
        ("stream", b.id, 71),
        ("done", b.id, "max_tokens"),
    ]


def test_a_pass_whose_prompts_are_all_aborted_still_takes_its_ids(moriio, on):
    engine = make_engine(prefill_scheduler(moriio))
    a, b = request(range(1, 5)), request(range(11, 15))
    batch, active = pass_of(engine, [a])
    engine.scheduler.abort_request(a.id)
    engine._postprocess(active.values(), reply(batch), batch)
    assert not engine.first_tokens.none_out()
    engine.first_tokens.arrived(FirstTokens(1, {a.id: 70}, 0.0))
    assert engine.first_tokens.none_out()
    assert outputs(engine) == [("done", a.id, "aborted")]
    batch, active = pass_of(engine, [b])
    engine._postprocess(active.values(), reply(batch), batch)
    engine.first_tokens.arrived(FirstTokens(2, {b.id: 71}, 0.0))
    assert [o[:2] for o in outputs(engine)] == [("stream", b.id), ("done", b.id)]


def test_an_abort_between_the_messages_finds_a_finished_request(moriio, on):
    """As it did while the forward ran: the prompt is done, its token goes out
    once, and the source stays for whoever releases it."""
    engine = make_engine(prefill_scheduler(moriio))
    a = request(range(1, 5))
    batch, active = pass_of(engine, [a])
    engine._postprocess(active.values(), reply(batch), batch)
    assert not engine.scheduler.abort_request(a.id)
    engine.first_tokens.arrived(FirstTokens(1, {a.id: 70}, 0.0))
    assert not engine.scheduler.abort_request(a.id)
    assert outputs(engine) == [("stream", a.id, 70), ("done", a.id, "max_tokens")]
    sched = engine.scheduler
    assert list(sched.deferred_free_blocks) == [a.id] and a.block_table
    sched._update_from_kv_xfer_finished(KVConnectorOutput(finished_sending={a.id}))
    assert not a.block_table and not sched.deferred_free_blocks
    assert sched.block_manager.state.num_free() == 6
    assert sched.is_finished()


def test_a_blocks_prefix_is_hit_from_the_reply_on(moriio, on):
    """Published with the reply, as a middle chunk's: the next pass runs behind
    this one on the device."""
    engine = make_engine(prefill_scheduler(moriio, state=False))
    a, b = request(range(1, 9)), request([*range(1, 9), 50, 51])
    a.has_per_req_cache = b.has_per_req_cache = False
    batch, active = pass_of(engine, [a])
    engine._postprocess(active.values(), reply(batch), batch)
    engine.scheduler.add(b)
    batch, _ = engine.scheduler.schedule()
    assert batch.req_ids == [b.id] and list(batch.num_cached_tokens) == [8]


def test_another_pool_sees_a_pass_only_behind_the_next_ones_event(
    ranks,  # noqa: F811
    monkeypatch,
    on,
):
    """The worker marks how far the pool got before it replies, and the engine
    publishes after the reply: that mark covers none of this pass's blocks,
    which may not be written yet. The next pass's does."""
    sched = _scheduler(monkeypatch, ranks())
    engine = make_engine(sched)
    a = Sequence(PROMPT, 4, SamplingParams(max_tokens=1))
    batch, active = pass_of(engine, [a])
    pool_id, l1 = (
        sched.block_manager.kv.umbp.pool_id,
        sched.block_manager.kv.umbp._client,
    )
    issued = time.monotonic_ns()  # `UmbpPoolMemory.writes_issued`
    engine._postprocess(active.values(), reply(batch), batch)
    slots = list(l1.pools[pool_id]["index"].values())
    assert len(slots) == 5
    l1.commit(pool_id, issued)
    assert not any(l1._readable(pool_id, slot) for slot in slots)
    # Its blocks were freed too (no claim of a decode here): none may be filled.
    assert not a.block_table
    assert not any(l1._fillable(pool_id, slot) for slot in slots)
    l1.commit(pool_id, time.monotonic_ns())
    assert all(l1._readable(pool_id, slot) for slot in slots)


def test_the_two_messages_may_race(moriio, on):
    """The reply handled on the engine's thread while the ids arrive on the
    other: one output each, whoever is second."""
    sched = prefill_scheduler(moriio, slots=2, blocks=4000)
    engine = make_engine(sched)
    messages = queue.Queue()
    order = []

    def receive():
        while (message := messages.get()) is not None:
            time.sleep(0.0005 * (message.tag % 2))
            order.append(engine.first_tokens.none_out())
            engine.first_tokens.arrived(message)

    thread = threading.Thread(target=receive)
    thread.start()
    want = {}
    for i in range(300):
        seq = request([1000 + i, 2, 3, 4])
        batch, active = pass_of(engine, [seq])
        want[seq.id] = 100 + i
        messages.put(FirstTokens(batch.first_tokens_tag, {seq.id: 100 + i}, 0.0))
        time.sleep(0.0005 * (i % 2))
        engine._postprocess(active.values(), reply(batch), batch)
        assert engine.first_tokens.wait_none_out(10)
        sched._update_from_kv_xfer_finished(
            KVConnectorOutput(finished_sending={seq.id})
        )
    messages.put(None)
    thread.join()
    out = outputs(engine)
    assert [o[1:] for o in out if o[0] == "stream"] == list(want.items())
    assert [o[1] for o in out if o[0] == "done"] == list(want)
    assert len(set(order)) == 2, "only one order was seen"


def test_a_token_for_a_request_that_would_go_on_is_an_error(moriio, on):
    engine = make_engine(prefill_scheduler(moriio))
    a = request(range(1, 5))
    batch, active = pass_of(engine, [a])
    a.max_tokens = 2
    with pytest.raises(RuntimeError, match="goes on after"):
        engine._postprocess(active.values(), reply(batch), batch)


def test_the_engine_leaves_after_the_last_ids(moriio, on):
    """A finished prompt no decode takes holds nothing the exit drain knows."""
    sched = prefill_scheduler(moriio)
    engine = make_engine(sched)
    engine._advance_idle_kv_transfer = lambda dispatch_new: None
    a = request(range(1, 5))
    batch, active = pass_of(engine, [a])
    engine._postprocess(active.values(), reply(batch), batch)
    sched.deferred_free_blocks.clear()
    sched.kv_connector._handed_off_sends = None
    assert not engine.has_pending_kv_work() and sched.is_finished()
    late = threading.Timer(
        0.05, lambda: engine.first_tokens.arrived(FirstTokens(1, {a.id: 70}, 0.0))
    )
    late.start()
    engine._drain_kv_work_at_exit()
    assert outputs(engine) == [("stream", a.id, 70), ("done", a.id, "max_tokens")]
    late.join()


def test_ids_that_never_come_do_not_keep_the_engine(moriio, on, monkeypatch):
    monkeypatch.setattr(engine_core, "KV_SHUTDOWN_DRAIN_TIMEOUT_S", 0.05)
    engine = make_engine(prefill_scheduler(moriio))
    batch, active = pass_of(engine, [request(range(1, 5))])
    engine._postprocess(active.values(), reply(batch), batch)
    engine._drain_kv_work_at_exit()
    assert outputs(engine) == []


# ---- which passes -----------------------------------------------------------


@pytest.mark.parametrize(
    "why, params, change",
    [
        ("more than one token", {"max_tokens": 2}, None),
        ("no token", {"max_tokens": 0}, None),
        ("logprobs", {"logprobs": True}, None),
        ("a middle chunk alone", {}, "long"),
        ("a decode beside it", {}, "decode"),
        ("media", {}, "media"),
        ("a grammar", {}, "grammar"),
        ("a required channel", {}, "channel"),
    ],
)
def test_other_passes_reply_as_before(moriio, on, why, params, change):
    engine = make_engine(prefill_scheduler(moriio))
    seqs = [request(range(1, 100 if change == "long" else 5), **params)]
    if change != "long":
        seqs.append(request(range(11, 15)))
    if change == "channel":
        seqs[0].required_channel = object()
    batch = SimpleNamespace(
        req_ids=[s.id for s in seqs],
        is_final_chunk=[change != "long"] * len(seqs),
        total_seqs_num_decode=int(change == "decode"),
        any_logprobs=seqs[0].return_logprobs,
        structured_requests={0: object()} if change == "grammar" else {},
        multimodal_data={0: object()} if change == "media" else {},
        first_tokens_tag=None,
    )
    engine.first_tokens.offer(batch, {s.id: s for s in seqs})
    assert batch.first_tokens_tag is None


def test_a_full_reply_to_an_offered_pass_is_taken_as_it_is(moriio, on):
    """The reply decides: a runner that kept the ids sends them with it."""
    engine = make_engine(prefill_scheduler(moriio))
    a = request(range(1, 5))
    batch, active = pass_of(engine, [a])
    engine._postprocess(active.values(), reply(batch, {a.id: 70}), batch)
    assert outputs(engine) == [("stream", a.id, 70), ("done", a.id, "max_tokens")]
    assert engine.first_tokens.none_out() and engine.first_tokens.passes == 0


def test_off_or_elsewhere_there_is_nothing(moriio, on, monkeypatch, caplog):
    sched = prefill_scheduler(moriio)

    def built(config=None, connector=None, **engine):
        fields = dict(vars(P_CONFIG), **(config or {}))
        fake = SimpleNamespace(
            label="test",
            scheduler=SimpleNamespace(
                kv_connector=connector or sched.kv_connector,
                eos_token_id=EOS,
                stop_token_ids=[],
            ),
            runs_step_hooks=True,
            runner_mgr=SimpleNamespace(proc_num=1),
            _release_attention_requests=False,
            output_queue=queue.Queue(),
        )
        vars(fake).update(engine)
        return held_first_tokens(fake, SimpleNamespace(**fields))

    assert isinstance(built(), HeldFirstTokens)
    assert built({"kv_transfer_config": {"kv_role": "kv_consumer"}}) is None
    assert built({"kv_transfer_config": None}) is None
    assert built({"pipeline_parallel_size": 2}) is None
    assert built(runs_step_hooks=False) is None
    assert built(runner_mgr=SimpleNamespace(proc_num=2)) is None
    assert built(_release_attention_requests=True) is None
    # A connector that sends the first token on a channel of its own.
    assert built(connector=SimpleNamespace(is_producer=True)) is None
    monkeypatch.setenv("ATOM_ENABLE_OTEL_TRACE", "1")
    assert built() is None
    monkeypatch.delenv("ATOM_ENABLE_OTEL_TRACE")
    monkeypatch.setenv("ATOM_DSPARK_PD_IMMEDIATE_OUTPUT", "0")
    hf = {"hf_config": MockConfig().hf_config}
    assert built(hf) is None
    monkeypatch.setenv("ATOM_DSPARK_PD_IMMEDIATE_OUTPUT", "1")
    monkeypatch.setenv("ATOM_DSPARK_PD_REPLY_AT_LAUNCH", "0")
    assert built() is None
    # And neither message carries anything new.
    seq = request(range(1, 5))
    sched.add(seq)
    batch, _ = sched.schedule()
    assert "first_tokens_tag" not in vars(batch)
    assert not {"first_tokens_tag", "first_tokens_rows"} & set(
        vars(reply(batch, {seq.id: 1}))
    )


def test_connectors_say_whether_the_token_may_come_late(moriio):
    from atom.kv_transfer.disaggregation.base import KVConnectorSchedulerBase
    from atom.kv_transfer.disaggregation.multi.multi_connector import (
        MultiConnectorScheduler,
    )
    from atom.kv_transfer.pool.umbp.connector import UmbpPoolConnectorScheduler

    assert not KVConnectorSchedulerBase.takes_first_token_late
    both = MultiConnectorScheduler.__new__(MultiConnectorScheduler)
    both._connectors = [
        moriio.MoRIIOConnectorScheduler.__new__(moriio.MoRIIOConnectorScheduler),
        UmbpPoolConnectorScheduler.__new__(UmbpPoolConnectorScheduler),
    ]
    assert both.takes_first_token_late
    both._connectors.append(SimpleNamespace(takes_first_token_late=False))
    assert not both.takes_first_token_late


# ---- when the next pass is scheduled ------------------------------------------


class _Clock:
    def __init__(self, monkeypatch):
        self.now = 100.0
        from atom.model_engine import first_tokens

        monkeypatch.setattr(
            first_tokens,
            "time",
            SimpleNamespace(
                monotonic=lambda: self.now,
                time=lambda: self.now,
                perf_counter=lambda: self.now,
                sleep=time.sleep,
            ),
        )


def held_pass(ledger, clock, tag, rows, takes):
    ledger.hold(SimpleNamespace(first_tokens_tag=tag, first_tokens_rows=rows), [], [])
    at = ledger.schedule_at()
    clock.now += takes
    ledger.arrived(FirstTokens(tag, {}, clock.now))
    return at


def test_the_next_pass_waits_for_the_expected_end_less_the_lead(monkeypatch):
    clock = _Clock(monkeypatch)
    ledger = HeldFirstTokens(lambda *a: None, eos_token_id=EOS, lead_s=0.045)
    # Nothing is known of this size until four passes of it have run.
    for tag, takes in enumerate((0.30, 0.25, 0.27, 0.40), 1):
        assert held_pass(ledger, clock, tag, 16000, takes) is None
    begun = clock.now
    # The shortest of them, less the lead.
    assert held_pass(ledger, clock, 5, 16384, 0.3) == pytest.approx(begun + 0.205)
    # Another size knows nothing yet; one that is over by then does not wait.
    for tag in range(6, 11):
        assert held_pass(ledger, clock, tag, 3000, 0.04) is None
    # The last eight passes only.
    for tag in range(11, 19):
        held_pass(ledger, clock, tag, 16000, 0.5)
    begun = clock.now
    assert held_pass(ledger, clock, 19, 16000, 0.5) == pytest.approx(begun + 0.455)


def test_a_lead_of_zero_schedules_at_once(monkeypatch):
    clock = _Clock(monkeypatch)
    ledger = HeldFirstTokens(lambda *a: None, eos_token_id=EOS, lead_s=0.0)
    assert [held_pass(ledger, clock, t, 16000, 0.3) for t in range(1, 9)] == [None] * 8


def test_no_wait_once_the_ids_are_here(monkeypatch):
    clock = _Clock(monkeypatch)
    ledger = HeldFirstTokens(lambda *a: None, eos_token_id=EOS, lead_s=0.01)
    for tag in range(1, 6):
        held_pass(ledger, clock, tag, 16000, 0.3)
    ledger.arrived(FirstTokens(6, {}, clock.now))
    ledger.hold(SimpleNamespace(first_tokens_tag=6, first_tokens_rows=16000), [], [])
    assert ledger.schedule_at() is None


def test_the_wait_does_the_midforward_work_and_ends_with_the_ids(moriio, on):
    mgr = AsyncIOProcManager.__new__(AsyncIOProcManager)
    mgr.label, mgr.proc_num, mgr.outputs_queue = "test", 1, queue.Queue()
    mgr.still_running, mgr.exit = False, lambda: None
    engine = make_engine(prefill_scheduler(moriio), mgr=mgr)
    calls = []
    engine._poll_kv_transfer_progress = lambda: calls.append("poll")
    engine.step_hooks = (
        SimpleNamespace(on_schedule_resumed=lambda: calls.append("resumed")),
        SimpleNamespace(),
    )
    mgr.while_forward = lambda: calls.append("pass")
    ledger = engine.first_tokens
    # Not to be waited for: straight on.
    engine._await_schedule_time()
    assert calls == []
    ledger.schedule_at = lambda: time.monotonic() + 0.05
    ledger.none_out = lambda: False
    mgr.wake()
    started = time.monotonic()
    engine._await_schedule_time()
    assert 0.05 <= time.monotonic() - started < 1.0
    assert calls == ["pass", "poll", "resumed"] and mgr.outputs_queue.empty()
    # The next wake queues again.
    mgr.wake()
    assert not mgr.outputs_queue.empty()
    ledger.schedule_at = lambda: time.monotonic() + 30
    over = iter([False, False, True])
    ledger.none_out = lambda: next(over, True)
    started = time.monotonic()
    engine._await_schedule_time()
    assert time.monotonic() - started < 5
    ledger.none_out = lambda: False
    mgr.outputs_queue.put(SystemExit("worker died"))
    with pytest.raises(SystemExit, match="worker died"):
        engine._await_schedule_time()


# ---- the worker process and the sockets ---------------------------------------


class _Event:
    """A device event: fires at a time, or when told."""

    def __init__(self, at=None):
        self._fired = threading.Event()
        self.at = at
        self.waits = 0

    def fire(self):
        self._fired.set()

    def query(self):
        return self._fired.is_set() or (
            self.at is not None and time.monotonic() >= self.at
        )

    def synchronize(self):
        self.waits += 1
        while not self.query():
            time.sleep(0.0002)


def ids_of(req_ids, tokens):
    return SimpleNamespace(req_ids=req_ids, token_ids=[(t,) for t in tokens])


def test_the_ids_leave_on_their_own_when_no_pass_follows():
    sent = queue.Queue()
    sender = FirstTokenSender(sent.put)
    landed = _Event()
    sender.put(3, landed, lambda: ids_of([1, 2], [10, 20]))
    time.sleep(0.02)
    assert sent.empty() and landed.waits == 0
    landed.fire()
    message = sent.get(timeout=5)
    assert (message.tag, message.tokens) == (3, {1: 10, 2: 20})
    sender.deliver()
    assert sent.empty()
    sender.stop()


def test_the_next_launch_sends_what_is_left_in_order_and_once():
    for round_ in range(20):
        sent = []
        sender = FirstTokenSender(sent.append)
        events = [_Event(time.monotonic() + 0.001 * k) for k in range(1, 4)]
        for tag, event in enumerate(events):
            sender.put(tag, event, lambda tag=tag: ids_of([tag], [tag]))
        sender.deliver()
        assert [m.tag for m in sent] == [0, 1, 2], round_
        sender.stop()


def test_a_failure_to_send_reaches_the_rpc_loop():
    def broken(_):
        raise OSError("socket")

    sender = FirstTokenSender(broken)
    event = _Event()
    event.fire()
    sender.put(1, event, lambda: ids_of([1], [1]))
    sender._thread.join(5)
    assert isinstance(sender.error, OSError)
    worker = AsyncIOProc.__new__(AsyncIOProc)
    worker.label = "test"
    worker._first_tokens = sender
    worker.get_func = lambda: ("forward", [])
    with pytest.raises(RuntimeError, match="could not be sent"):
        worker.busy_loop()


def test_stop_looks_at_no_event_any_more():
    looked = []
    sender = FirstTokenSender(None)
    event = SimpleNamespace(query=lambda: looked.append(1) or False)
    sender.put(1, event, None)
    time.sleep(0.01)
    sender.stop()
    sender._thread.join(5)
    assert not sender._thread.is_alive() and looked


def socket_manager(tmp):
    """The manager's receiving half over a real socket at ``tmp``."""
    mgr = AsyncIOProcManager.__new__(AsyncIOProcManager)
    mgr.label, mgr.proc_num = "test", 1
    mgr.outputs_queue = queue.Queue()
    mgr.zmq_ctx = zmq.Context()
    mgr.still_running = True
    # Under test nothing tears a manager down.
    mgr.exit = lambda: None
    mgr.output_thread = threading.Thread(
        target=mgr.process_output_sockets, args=(f"ipc://{tmp}/primary",), daemon=True
    )
    mgr.output_thread.start()
    return mgr


def close_manager(mgr, *senders):
    mgr.still_running = False
    mgr.output_thread.join(5)
    for sender in senders:
        if isinstance(sender, FirstTokenSender):
            sender.stop()
            sender._work.set()
            if sender._thread is not None:
                sender._thread.join(5)
            sender = sender._send.__self__
        sender.close()
    mgr.zmq_ctx.term()


@pytest.mark.parametrize("ids_first", [False, True])
def test_reply_and_ids_over_the_sockets(moriio, on, ids_first):
    """The worker's RPC loop, its two sockets and the manager's thread: the
    reply is what a call gets, the ids never are."""
    with tempfile.TemporaryDirectory() as tmp:
        mgr = socket_manager(tmp)
        engine = make_engine(prefill_scheduler(moriio), mgr=mgr)
        a = request(range(1, 5))
        batch, active = pass_of(engine, [a])
        wire = pickle.loads(pickle.dumps(batch))
        landed = _Event()

        class Runner:
            first_token_sink = None

            def forward(self, batch):
                self.first_token_sink.put(
                    batch.first_tokens_tag, landed, lambda: ids_of([a.id], [70])
                )
                if ids_first:
                    landed.fire()
                    while self.first_token_sink._pending:
                        time.sleep(0.001)
                    time.sleep(0.02)
                return reply(batch)

        worker = AsyncIOProc.__new__(AsyncIOProc)
        worker.label, worker.rank = "test", 0
        worker.still_running, worker.exit = False, lambda: None
        worker.kv_output = worker.all_ranks_barrier = None
        worker.primary_output = PushSender(f"ipc://{tmp}/primary")
        worker.runners = [Runner()]
        worker._bind_first_token_sink(f"ipc://{tmp}/primary")
        calls = iter([("forward", [wire]), ("exit", [])])
        worker.get_func = lambda: next(calls)
        try:
            worker.busy_loop()
            out = mgr.outputs_queue.get(timeout=5)
            assert out.first_tokens_tag == 1
            engine._postprocess(active.values(), out, batch)
            landed.fire()
            assert engine.first_tokens.wait_none_out(5)
            assert mgr.outputs_queue.empty()
        finally:
            close_manager(mgr, worker.primary_output, worker._first_tokens)
        assert outputs(engine) == [("stream", a.id, 70), ("done", a.id, "max_tokens")]


def test_ids_the_engine_cannot_place_end_it(moriio, on):
    with tempfile.TemporaryDirectory() as tmp:
        mgr = socket_manager(tmp)
        engine = make_engine(prefill_scheduler(moriio), mgr=mgr)
        a = request(range(1, 5))
        batch, active = pass_of(engine, [a])
        engine._postprocess(active.values(), reply(batch), batch)
        out = PushSender(f"ipc://{tmp}/primary")
        try:
            out.send(FirstTokens(1, {a.id + 1: 70}, 0.0))
            assert isinstance(mgr.outputs_queue.get(timeout=5), SystemExit)
        finally:
            close_manager(mgr, out)
        assert outputs(engine) == []


# ---- two DP ranks over a simulated device --------------------------------------


class _Together:
    """A collective of the ranks: every one brings the same kind and count."""

    def __init__(self, size):
        self.barrier = threading.Barrier(size, timeout=30)
        self.values = [None] * size
        self.log = [[] for _ in range(size)]

    def exchange(self, rank, kind, value):
        self.values[rank] = (kind, len(self.log[rank]), value)
        self.log[rank].append(kind)
        self.barrier.wait()
        entries = list(self.values)
        self.barrier.wait()
        assert len({e[:2] for e in entries}) == 1, entries
        return [e[2] for e in entries]


def over_the_wire(name, *args):
    """What a worker gets of a call: a batch by value, as it stood then."""
    if name == "forward":
        batch = copy.copy(args[0])
        batch.connector_meta_output = None  # its class is a stand-in's
        args = [pickle.loads(pickle.dumps(batch))]
    return name, *args


class _Arrivals:
    """A step hook that takes the arrivals in while the engine waits for a
    forward or beside one."""

    def __init__(self, engine):
        self._engine = engine
        engine.runner_mgr.while_forward = self._pass

    def before_schedule(self):
        pass

    def on_scheduled(self, batch):
        pass

    def on_forward_done(self, seconds):
        pass

    def _pass(self):
        engine = self._engine
        if engine.pull_and_process_input_queue():
            engine.input_queue.put_nowait([get_exit_sequence()])


class _Rank:
    """One DP rank: the real engine loop, and a worker whose device runs the
    group's passes one after the other, each as long as its largest rank's."""

    step_hook = _Arrivals

    def __init__(self, moriio, rank, votes, gather, seed, tmp, late):
        self.rank, self.votes, self.gather, self.late = rank, votes, gather, late
        self.rng = random.Random(100 * seed + rank)
        self.rpcs = queue.Queue()
        self.mgr = mgr = socket_manager(tmp)
        mgr._block_table_encoder = BlockTableDeltaEncoder()
        mgr.rpc_broadcast_mq = SimpleNamespace(
            enqueue=lambda msg: self.rpcs.put(over_the_wire(*msg))
        )
        mgr.kv_outputs_queues = [queue.Queue()]
        mgr._pending_kv_aggregation = None
        mgr._kv_agg_stall_s = 0
        mgr.kv_output_aggregator = SimpleNamespace(
            aggregate=lambda worker_outputs: worker_outputs[0]
        )
        self.sched = sched = prefill_scheduler(moriio)
        sched.is_deferred_out = False
        self.engine = engine = make_engine(sched, DPEngineCoreProc, mgr)
        engine._is_rl_weights_offloaded = engine._weight_sync_fenced = False
        engine._generation_paused = engine._shutting_down = False
        engine._idle_when_blocked = engine._dp_group_hidden_work = False
        engine._idle_sync_wait_s = 0.0
        engine._state_group = None
        engine._last_requested_pool_progress = 0
        engine._ends_new = None
        engine.dp_rank, engine.dp_group = rank, SimpleNamespace(rank=rank)
        engine.utility_handler = SimpleNamespace(
            process_queue=lambda *a: None, push_metrics=lambda: None
        )
        engine.step_hooks = (self.step_hook(engine),)
        self.primary = PushSender(f"ipc://{tmp}/primary")
        self.sender = FirstTokenSender(PushSender(f"ipc://{tmp}/primary").send)
        self.want, self.got, self.order = {}, {}, {}
        self.passes = []  # (tag or None, launched, device end)
        self.ready = {}  # request -> when its KV is written on the device
        self.sent, self.failures = set(), []
        self.end = 0.0
        self.lock = threading.Lock()
        self.early = 0  # passes that replied ahead of their ids

    # the worker

    def token(self, req_id):
        return 10 + (7 * req_id + self.rank) % 50

    def forward(self, batch):
        rows = 0 if batch is None else int(batch.total_tokens_num)
        sizes = self.gather.exchange(self.rank, "pass", rows)
        # The gather runs behind the last pass's collectives.
        while time.monotonic() < self.end:
            time.sleep(0.0002)
        self.sender.deliver()
        launched = time.monotonic()
        time.sleep(0.0005)
        self.end = max(self.gather.exchange(self.rank, "end", launched)) + (
            0.001 + 0.00005 * max(sizes)
        )
        if batch is None:
            time.sleep(max(0.0, self.end - time.monotonic()))
            return ScheduledBatchOutput([], [], None, None, None)
        tokens = {r: self.token(r) for r in batch.req_ids}
        finals = [r for r, f in zip(batch.req_ids, batch.is_final_chunk) if f]
        with self.lock:
            self.ready.update(dict.fromkeys(finals, self.end))
        self.passes.append((batch.first_tokens_tag, launched, self.end))
        if not finals:
            return ScheduledBatchOutput(list(batch.req_ids), [], None, None, None)
        if self.late and self.rng.random() < 0.9:  # a runner may still wait
            assert batch.first_tokens_tag is not None
            self.sender.put(
                batch.first_tokens_tag,
                _Event(self.end),
                lambda: ids_of(list(tokens), list(tokens.values())),
            )
            self.early += 1
            return reply(batch)
        time.sleep(max(0.0, self.end - time.monotonic()))
        return reply(batch, tokens)

    def work(self):
        try:
            while True:
                name, *args = self.rpcs.get()
                if name == "exit":
                    return
                if name in ("forward", "dummy_execution"):
                    self.primary.send(self.forward(args[0] if args else None))
                elif name == "async_proc_aggregation":
                    with self.lock:
                        done, self.sent = self.sent, set()
                    self.mgr.kv_outputs_queues[0].put(
                        KVConnectorOutput(finished_sending=done)
                    )
                elif name == "record_kv_pool_progress":
                    self.primary.send(args[0])
        except BaseException as exc:  # noqa: BLE001 - checked at the end
            self.failures.append(exc)
            self.mgr.outputs_queue.put(SystemExit("worker"))

    # the front end and the decode side

    def consume(self):
        try:
            while (item := self.engine.output_queue.get()) is not None:
                if isinstance(item, tuple):
                    for req_id, out in item[1]:
                        self.take(req_id, out)
                else:
                    for seq in pickle.loads(pickle.dumps(item)):
                        self.order.setdefault(seq.id, []).append(seq.leave_reason)
        except BaseException as exc:  # noqa: BLE001 - checked at the end
            self.failures.append(exc)

    def take(self, req_id, out):
        assert out.finished and out.output_tokens == [self.token(req_id)]
        assert out.kv_transfer_params_output["first_token_id"] == self.token(req_id)
        assert req_id not in self.got, "a second first token"
        # The decode asks from here on; the push waits for the ready event, which
        # was recorded before anything left.
        assert self.ready[req_id] <= time.monotonic()
        self.got[req_id] = out.output_tokens[0]

        def push():
            with self.lock:
                self.sent.add(req_id)

        threading.Timer(self.rng.random() * 0.01, push).start()

    def loop(self):
        try:
            self.engine.busy_loop()
        except BaseException as exc:  # noqa: BLE001 - checked at the end
            self.failures.append(exc)
            self.votes.barrier.abort()
            self.gather.barrier.abort()


@pytest.mark.parametrize("lead_ms", [0, 3])
@pytest.mark.parametrize("late", [True, False])
@pytest.mark.parametrize("seed", range(3))
def test_two_ranks_stay_paired_and_lose_nothing(
    moriio, on, monkeypatch, seed, late, lead_ms
):
    if not late:
        monkeypatch.setenv("ATOM_DSPARK_PD_REPLY_AT_LAUNCH", "0")
        if lead_ms:
            pytest.skip("no lead without the late ids")
    monkeypatch.setenv("ATOM_DSPARK_PD_SCHEDULE_LEAD_MS", str(lead_ms))
    votes, gather = _Together(2), _Together(2)

    monkeypatch.setattr(
        torch.distributed,
        "all_reduce",
        lambda tensor, op=None, group=None: tensor.copy_(
            torch.tensor(votes.exchange(group.rank, "vote", tensor.tolist())).amax(0)
        ),
    )
    monkeypatch.setattr(engine_core.tracing, "shutdown", lambda: None)
    monkeypatch.setattr(
        engine_core,
        "group_max_each",
        lambda values, g: tuple(
            map(max, zip(*votes.exchange(g.rank, "bounds", list(values))))
        ),
    )
    rng = random.Random(seed)
    with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
        ranks = [
            _Rank(moriio, r, votes, gather, seed, tmp, late)
            for r, tmp in enumerate((a, b))
        ]
        threads = [
            threading.Thread(target=target, daemon=True)
            for r in ranks
            for target in (r.work, r.consume, r.loop)
        ]
        for thread in threads:
            thread.start()
        aborted = {0: set(), 1: set()}
        for i in range(60):
            # Uneven: rank 1 gets a third of them and is often empty.
            r = ranks[rng.random() < 0.33]
            first = rng.choice((0, 0, 300 + 100 * i))
            seq = request(range(first, first + rng.choice((3, 20, 70, 300))))
            r.want[seq.id] = r.token(seq.id)
            r.engine.input_queue.put([seq])
            if rng.random() < 0.7:
                r.mgr.wake()
            if rng.random() < 0.1:
                # What the engine thread does for an abort, at any moment.
                seq.status = SequenceStatus.ABORTED
                aborted[r.rank].add(seq.id)
            if rng.random() < 0.5:
                time.sleep(rng.random() * 0.01)
        # Shut down with work in the queues and ids on the device.
        for r in ranks:
            while not r.engine.input_queue.empty():
                time.sleep(0.001)
            r.engine.input_queue.put([get_exit_sequence()])
        for r, loop in zip(ranks, threads[2::3]):
            loop.join(60)
            assert not loop.is_alive(), r.failures
        for r in ranks:
            r.rpcs.put(("exit",))
            r.engine.output_queue.put(None)
        for thread in threads:
            thread.join(10)
        for r in ranks:
            close_manager(r.mgr, r.primary, r.sender)
    for r in ranks:
        assert not r.failures, r.failures
        # A request that was aborted in time has no token; every other one one.
        missing = set(r.want) - set(r.got)
        assert missing <= aborted[r.rank]
        assert r.got.items() <= r.want.items()
        assert {i: len(v) for i, v in r.order.items()} == dict.fromkeys(r.want, 1)
        assert all((r.order[i] == ["aborted"]) == (i in missing) for i in r.want)
        # Every block and every state slot is back.
        bm = r.sched.block_manager
        assert not r.sched.running and not r.sched.waiting
        assert not r.sched.deferred_free_blocks and bm.kv.num_used == 0
        assert bm.state.num_free() == 6
    # As many votes and as many passes on both, each paired with its own.
    assert votes.log[0] == votes.log[1] and gather.log[0] == gather.log[1]
    tagged = [sum(tag is not None for tag, *_ in r.passes) for r in ranks]
    assert all(tagged) if late else not any(tagged)
    if late:
        for r in ranks:
            assert r.engine.first_tokens.none_out()
            assert not r.engine.first_tokens._early
        # Whether the next pass was there before the device was done with these
        # depends on the host's load, so it is not checked.
        assert any(r.early for r in ranks)
