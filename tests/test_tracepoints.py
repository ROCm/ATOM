# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Engine tracepoints (`atom.utils.tracepoints`): the module, and the notes the
scheduler, the P/D connector and the PP transport emit once armed. CPU only."""

import logging
import os
import select
import signal
import tempfile
import threading
import warnings
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock

import msgpack
import pytest
import zmq
from aiter_stub import atom_without_aiter, stubbed_aiter
from conftest import MockConfig
from test_mixed_decode_view import make_batch

from atom.distributed import pp_transport
from atom.kv_transfer.disaggregation.types import (
    KVConnectorOutput,
    LoadOperationId,
    note_load,
)
from atom.model_engine import scheduler as scheduler_mod
from atom.model_engine.scheduler import ScheduledBatch, ScheduledBatchOutput, Scheduler
from atom.model_engine.sequence import SequenceStatus, new_block_table
from atom.utils import tracepoints as tp

with stubbed_aiter():
    from atom.kv_transfer.disaggregation.mooncake import mooncake_connector as mc
    from atom.kv_transfer.disaggregation.mooncake import send_process
    from atom.kv_transfer.offload._offload_common import OffloadSchedulerMixin
    from atom.kv_transfer.offload.hybrid.kimi_k3.state_tier import StateOffloadTier
    from atom.model_engine.pp_engine_core import PPEngineCoreProc


@pytest.fixture
def notes():
    """Arms the module for one test; the notes it received, in order."""
    got = []
    tp.arm(lambda kind, a, b: got.append((kind, a, b)))
    yield got
    tp.disarm()


def test_unarmed_note_is_a_no_op_and_sites_skip_it(monkeypatch, seq_factory, caplog):
    assert tp.ON is False
    tp.note(tp.REQ_ARRIVE, 1, 2)  # no sink: dropped, neither raised nor logged
    assert not caplog.records
    called = []
    monkeypatch.setattr(tp, "note", lambda *args: called.append(args))
    sched = Scheduler(MockConfig())
    sched.extend([seq_factory([1, 2, 3, 4])])
    sched.schedule()
    assert called == []


def test_armed_sink_receives_kind_a_b(notes):
    tp.note(tp.PD_SUBMIT, 7, 3)
    tp.note(tp.D_FIRST, 9)
    assert notes == [(tp.PD_SUBMIT, 7, 3), (tp.D_FIRST, 9, 0)]


def test_a_raising_sink_is_logged_once_and_disarmed(caplog):
    calls = []

    def refuse(*note):
        calls.append(note)
        raise OverflowError("ring full")

    tp.arm(refuse)
    try:
        with caplog.at_level(logging.ERROR, logger="atom"):
            tp.note(tp.REQ_ADMIT, 1, 6)  # never raises into the site
            tp.note(tp.REQ_ADMIT, 2, 6)
        assert tp.ON is False
    finally:
        tp.disarm()
    assert calls == [(tp.REQ_ADMIT, 1, 6)]
    assert [record.exc_info[0] for record in caplog.records] == [OverflowError]


def test_a_raising_sink_leaves_the_one_armed_meanwhile(notes):
    """`notes` is armed again while an older sink is still in its call."""
    current = tp._sink

    def refuse(*note):
        tp.arm(current)
        raise OverflowError("ring full")

    tp.arm(refuse)
    tp.note(tp.REQ_ADMIT, 1, 6)
    tp.note(tp.REQ_ADMIT, 2, 6)
    assert tp.ON is True
    assert notes == [(tp.REQ_ADMIT, 2, 6)]


@pytest.mark.parametrize("change, sink", [(tp.arm, print), (tp.disarm, None)])
def test_the_sink_and_its_switch_change_together(notes, change, sink):
    """One that is armed while another is being disarmed stays armed."""
    changed = threading.Thread(target=change, args=(print,) if sink else ())
    with tp._lock:
        changed.start()
        changed.join(timeout=0.1)
        assert changed.is_alive() and tp._sink not in (print, None)
    changed.join(timeout=10)
    assert tp._sink is sink and tp.ON is (sink is not None)


def test_kinds_and_names_are_the_wire_numbers():
    assert tp.NAMES == {  # 6, 7 and 15 stay free
        1: "req.arrive",
        2: "req.admit",
        3: "pp.batch",
        4: "pp.stage_recv",
        5: "pp.stage_done",
        8: "pd.submit",
        9: "pd.exec",
        10: "pd.done",
        11: "d.landed",
        12: "d.first",
        13: "pd.handoff",
        14: "d.recv",
        16: "state.load_ok",
        17: "state.load_failed",
        18: "load.joint_ok",
        19: "load.joint_failed",
        20: "load.engine_ok",
        21: "load.engine_failed",
        22: "load.identity_unsupported",
    }
    assert (tp.REQ_ARRIVE, tp.PD_DONE, tp.D_RECV) == (1, 10, 14)
    assert (tp.STATE_LOAD_OK, tp.LOAD_IDENTITY_UNSUPPORTED) == (16, 22)


def test_a_load_note_carries_the_generation_or_names_a_foreign_id(notes):
    note_load(tp.LOAD_ENGINE_OK, LoadOperationId(7, 0))
    note_load(tp.STATE_LOAD_OK, 7)  # a bare id has no generation
    note_load(tp.LOAD_JOINT_FAILED, "cmpl-7")
    note_load(tp.LOAD_JOINT_OK, LoadOperationId(1 << 63, 2))
    assert notes == [
        (tp.LOAD_ENGINE_OK, 7, 0),
        (tp.STATE_LOAD_OK, 7, -1),
        (tp.LOAD_IDENTITY_UNSUPPORTED, tp.LOAD_JOINT_FAILED, 0),
        (tp.LOAD_IDENTITY_UNSUPPORTED, tp.LOAD_JOINT_OK, 0),
    ]


def test_key_is_stable_and_signed_64_bit():
    # Fixed across processes and runs (no hash()): a reader recomputes it.
    assert tp.key("10.0.0.1", 42) == -1407479663945658693
    assert tp.key(7) == tp.key("7")
    assert tp.key("a", "b") != tp.key("ab")
    assert all(-(1 << 63) <= tp.key(i) < 1 << 63 for i in range(1000))
    # A lone surrogate, which strict UTF-8 refuses, still tells two ids apart.
    assert len({tp.key("req-\ud800"), tp.key("cmpl-\ud800x"), 0}) == 3


def test_disarm_stops_notes(notes):
    tp.note(tp.D_FIRST, 1)
    tp.disarm()
    tp.note(tp.D_FIRST, 2)
    assert tp.ON is False
    assert notes == [(tp.D_FIRST, 1, 0)]


def test_a_forked_child_starts_disarmed(notes):
    """Also when another thread held the lock at the fork."""
    read, write = os.pipe()
    with tp._lock, warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)  # fork with threads
        pid = os.fork()
        if pid == 0:
            os.close(read)
            tp.note(tp.D_FIRST, 3)  # the parent's sink must not see it
            os.write(write, b"%d" % tp.ON)
            os._exit(0)
    os.close(write)
    if not select.select([read], [], [], 30)[0]:  # it waits for the lock
        os.kill(pid, signal.SIGKILL)
    with os.fdopen(read) as fh:
        on = fh.read()
    os.waitpid(pid, 0)
    assert on == "0"
    assert tp.ON is True and notes == []


# --- sites ---------------------------------------------------------------


def test_scheduler_notes_arrive_admit_first_token_and_landing(seq_factory):
    notes = []
    sched = Scheduler(
        MockConfig(
            num_kvcache_blocks=16, kv_cache_block_size=4, enable_prefix_caching=True
        )
    )

    def prefill(seq):
        sched.extend([seq])
        batch, _ = sched.schedule()
        sched.postprocess(
            list(sched.running),
            ScheduledBatchOutput(
                req_ids=[seq.id],
                token_ids=[(42,)],
                num_rejected=None,
                num_bonus=None,
                draft_token_ids=None,
            ),
            batch=batch,
        )

    prefill(seq_factory([1, 2, 3, 4, 5]))  # caches the block [1, 2, 3, 4]
    scheduler_mod.tracepoints.arm(lambda kind, a, b: notes.append((kind, a, b)))
    try:
        seq = seq_factory([1, 2, 3, 4, 5, 6], request_id="req-a")
        prefill(seq)
        assert notes == [
            (tp.REQ_ARRIVE, seq.id, tp.key("req-a")),
            (tp.REQ_ADMIT, seq.id, 2),  # past the 4 tokens the cache holds
            (tp.D_FIRST, seq.id, 0),
        ]

        # The samples of an n > 1 request share its id; one may have none.
        samples = [seq_factory([7], parent_request_id="req-b") for _ in range(2)]
        anonymous = seq_factory([8])
        notes.clear()
        sched.extend([*samples, anonymous])
        assert notes == [
            *((tp.REQ_ARRIVE, sample.id, tp.key("req-b")) for sample in samples),
            (tp.REQ_ARRIVE, anonymous.id, 0),
        ]

        # D: the KV landed over a 4-token prefix hit of its own.
        # It is noted then, not once a seat is free.
        landed = seq_factory(list(range(10)))
        landed.num_cached_tokens = 4
        landed.status = SequenceStatus.WAITING_FOR_REMOTE_KVS
        sched.waiting.append(landed)
        sched.max_num_seqs = len(sched.running)
        notes.clear()
        sched._update_from_kv_xfer_finished(
            KVConnectorOutput(finished_recving={landed.id})
        )
        assert notes == [(tp.D_LANDED, landed.id, 4 << 32 | 10)]
    finally:
        scheduler_mod.tracepoints.disarm()


def _connector_scheduler(monkeypatch, is_producer, handshake_port=7000):
    monkeypatch.setattr(mc, "get_ip", lambda: "10.0.0.1")
    monkeypatch.setattr(mc, "get_open_port", lambda: 6400)
    role = "kv_producer" if is_producer else "kv_consumer"
    config = SimpleNamespace(
        kv_transfer_config={"kv_role": role, "handshake_port": handshake_port},
        tensor_parallel_size=1,
        pipeline_parallel_size=1,
        parallel_config=SimpleNamespace(data_parallel_size=1, data_parallel_rank=0),
        kv_cache_block_size=4,
        decode_context_parallel_size=1,
        num_kvcache_blocks=100,
    )
    return mc.MooncakeConnectorScheduler(config)


def test_pd_handoff_key_is_what_decode_and_the_send_compute(monkeypatch, seq_factory):
    p = _connector_scheduler(monkeypatch, is_producer=True)
    d = _connector_scheduler(monkeypatch, is_producer=False)
    notes = []
    mc.tracepoints.arm(lambda kind, a, b: notes.append((kind, a, b)))
    try:
        p_seq = seq_factory([1, 2, 3, 4, 5])
        p_seq.kv_transfer_params = {"do_remote_decode": True}
        p_seq.block_table = new_block_table([3, 4])
        p_seq.prefill_completed = True
        p_seq.append_token(42)
        p.request_finished(p_seq)
        local = seq_factory([6, 7])  # served on P without a remote decode
        local.block_table = new_block_table([5])
        local.prefill_completed = True
        local.append_token(44)
        p.request_finished(local)
        params = p_seq.kv_transfer_params_output

        d_seq = seq_factory([1, 2, 3, 4, 5])
        d_seq.kv_transfer_params = dict(params)
        d_seq.block_table = new_block_table([7, 8])
        d.update_state_after_alloc(d_seq)
        d.update_state_after_alloc(d_seq)  # preempted: a local replay, no receive
        plain = seq_factory([6, 7, 8])  # served on D without P/D params
        plain.block_table = new_block_table([9])
        d.update_state_after_alloc(plain)
        d_seq.append_token(43)
        d.request_finished(d_seq)  # D's own finish hands nothing off
        # A second producer on the same host: its own handshake port, same seq.id.
        p2 = _connector_scheduler(monkeypatch, is_producer=True, handshake_port=7100)
        p2.pp_size = 2  # its transfer ids are not its sequence ids
        p2_seq = seq_factory([1, 2, 3, 4, 5], id=p_seq.id)
        p2_seq.kv_transfer_params = {"do_remote_decode": True}
        p2_seq.block_table = new_block_table([3, 4])
        p2_seq.prefill_completed = True
        p2_seq.append_token(42)
        p2.request_finished(p2_seq)
    finally:
        mc.tracepoints.disarm()

    transfer_key = tp.key("10.0.0.1", 7000, p_seq.id)
    p2_transfer_id = p2_seq.kv_transfer_params_output["transfer_id"]
    assert p2_transfer_id != p2_seq.id
    assert notes == [
        (tp.PD_HANDOFF, p_seq.id, transfer_key),
        (tp.D_RECV, transfer_key, d_seq.id),
        (tp.PD_HANDOFF, p_seq.id, tp.key("10.0.0.1", 7100, p2_transfer_id)),
    ]
    assert notes[-1][2] != transfer_key
    # P's send worker keys D's write request (which echoes transfer_id) alike,
    # and a send process gets every attribute the key reads.
    sender = mc.MooncakeConnector.__new__(mc.MooncakeConnector)
    sender.local_ip, sender.base_handshake_port = "10.0.0.1", 7000
    assert sender._transfer_key({"transfer_id": params["transfer_id"]}) == transfer_key
    assert {"local_ip", "base_handshake_port"} <= set(send_process.STATE_KEYS)
    # An older decode names its request alone.
    assert sender._transfer_key({"request_id": params["transfer_id"]}) == transfer_key


@pytest.mark.parametrize("outcome", ["ok", "failed", "refused", "malformed", "none"])
def test_pd_send_notes_exec_then_done(outcome):
    c = mc.MooncakeConnector.__new__(mc.MooncakeConnector)
    c.local_ip, c.base_handshake_port = "10.0.0.1", 7000
    c.tp_size = c.dcp_size = 1
    c.pp_size, c.pp_rank = 2, 1
    c._send_transfer = mc._SendTransfer()
    c._rail_pool = None
    c.transfer_engine = SimpleNamespace()
    c._transfer_refcount, c._transfer_refcount_lock = {}, threading.Lock()
    c._get_kv_cache_ready_event = lambda transfer_id: None
    c._execute_block_transfer = lambda *args, **kwargs: True
    c._ready_key = lambda transfer_id: transfer_id
    c._drop_ready_event = lambda key: None
    c._begin_send = lambda transfer_id: outcome != "refused"  # its source retired
    c._end_send = lambda transfer_id: None
    request = {
        "request_id": "r",
        "transfer_id": 11,
        "consumer_host": "10.0.0.2",
        "consumer_rpc_port": 1,
        "consumer_tp_rank": 3,
        "dst_block_ids": [5, 6],
    }
    ok = outcome == "ok"
    if ok:  # without the head's source pages a PP stage fails the send
        request["src_block_ids"] = [1, 2]
    if outcome == "malformed":
        del request["dst_block_ids"]
    elif outcome == "none":
        request["dst_block_ids"] = None
    notes = []
    mc.tracepoints.arm(lambda kind, a, b: notes.append((kind, a, b)))
    try:
        c._execute_transfer(request)
    finally:
        mc.tracepoints.disarm()
    key = tp.key("10.0.0.1", 7000, 11)
    pages = len(request.get("dst_block_ids") or ())
    assert notes == [
        (tp.PD_EXEC, key, 3 << 32 | pages),
        (tp.PD_DONE, key, 3 << 32 | ok),
    ]


def test_pd_write_listener_notes_each_write_request(monkeypatch, notes):
    c = mc.MooncakeConnector.__new__(mc.MooncakeConnector)
    c.local_ip, c.base_handshake_port = "10.0.0.1", 7000
    c._side_channel_port, c.pp_size = 1, 1
    c._listener_bound, c._listener_error = threading.Event(), None
    c._completed_prefills_lock = threading.Lock()
    c._pending_chunked_requests = []
    c._dispatch_ready_chunked_requests = lambda: None
    c._expire_unpulled_sends = lambda: None
    c._send_executor = SimpleNamespace(submit=lambda fn, request: None)
    request = {
        "request_id": "r",
        "consumer_host": "d",
        "consumer_rpc_port": 1,
    }
    messages = [  # two consumer TP ranks write transfer 11
        {**request, "transfer_id": 11, "dst_block_ids": [5, 6], "consumer_tp_rank": 0},
        {**request, "transfer_id": 11, "dst_block_ids": [5, 6], "consumer_tp_rank": 1},
        # Malformed: refused where it is served.
        {**request, "transfer_id": 13},
        {**request, "transfer_id": 14, "dst_block_ids": None, "consumer_tp_rank": "0"},
        {**request, "transfer_id": 15, "dst_block_ids": "x"},
        # An older decode names no TP rank.
        {**request, "transfer_id": 12, "dst_block_ids": [7], "chunked_transfer": True},
    ]

    class Stop(Exception):
        pass

    class Socket:
        def poll(self, timeout):
            if not messages:
                raise Stop
            return zmq.POLLIN

        def recv_multipart(self):
            return [b"d", mc.MSG_WRITE_REQUEST, msgpack.dumps(messages.pop(0))]

    monkeypatch.setattr(mc, "zmq_socket_ctx", lambda *a, **k: nullcontext(Socket()))
    with pytest.raises(Stop):
        c._write_listener()
    assert notes == [
        (tp.PD_SUBMIT, tp.key("10.0.0.1", 7000, 11), 2),
        (tp.PD_SUBMIT, tp.key("10.0.0.1", 7000, 11), 1 << 32 | 2),
        (tp.PD_SUBMIT, tp.key("10.0.0.1", 7000, 13), 0),
        (tp.PD_SUBMIT, tp.key("10.0.0.1", 7000, 14), 0),
        (tp.PD_SUBMIT, tp.key("10.0.0.1", 7000, 15), 0),
        (tp.PD_SUBMIT, tp.key("10.0.0.1", 7000, 12), 1),  # chunked: noted on arrival
    ]


def test_pp_head_numbers_batches_and_stages_note_them():
    ctx = zmq.Context()
    notes = []
    with tempfile.TemporaryDirectory() as tmp:
        meta = [f"ipc://{os.path.join(tmp, f'meta{s}')}" for s in range(3)]
        token = f"ipc://{os.path.join(tmp, 'token')}"
        transports = [
            pp_transport.PPStageTransport(s, 3, meta, token, ctx=ctx) for s in (1, 2, 0)
        ]
        *stages, head = transports
        try:
            head.send_metadata(make_batch())  # unarmed: not numbered
            tp.arm(lambda kind, a, b: notes.append((kind, a, b)))
            head.send_metadata(ScheduledBatch({}, [], 0))  # connector metadata only
            head.send_metadata(make_batch())
            got = []
            for stage in stages:
                for _ in range(3):
                    batch = stage.recv_metadata(timeout_ms=2000)
                    got.append((stage.pp_rank, stage.batch_seq, len(batch.req_ids)))
            tp.disarm()
            head.send_metadata(make_batch())  # unarmed again: not numbered
            for stage in stages:
                stage.recv_metadata(timeout_ms=2000)
            after_disarm = [stage.batch_seq for stage in stages]
        finally:
            tp.disarm()
            for t in transports:
                t.close()
            ctx.term()
    assert got == [
        (s, seq, rows) for s in (1, 2) for seq, rows in ((0, 5), (0, 0), (1, 5))
    ]
    assert after_disarm == [0, 0]
    assert notes == [
        (tp.PP_BATCH, 1, 5),
        (tp.PP_STAGE_RECV, 0, 1),  # the batch sent before the head was armed
        (tp.PP_STAGE_RECV, 1, 1),
        (tp.PP_STAGE_RECV, 0, 2),
        (tp.PP_STAGE_RECV, 1, 2),
    ]


def test_pp_head_notes_a_batch_before_its_first_send():
    events = []

    class Sock:
        def bind(self, addr):
            pass

        def connect(self, addr):
            pass

        def send(self, payload, copy):
            events.append("send")

    head = pp_transport.PPStageTransport(
        0, 3, ["", "s1", "s2"], "token", ctx=SimpleNamespace(socket=lambda _: Sock())
    )
    tp.arm(lambda kind, a, b: events.append((kind, a, b)))
    try:
        head.send_metadata(make_batch())
    finally:
        tp.disarm()
    assert events == [(tp.PP_BATCH, 1, 5), "send", "send"]


def test_pp_stage_notes_each_forward_it_runs(notes):
    stage = PPEngineCoreProc.__new__(PPEngineCoreProc)
    stage.is_last = False
    stage.kv_transfer_enabled = False
    stage.scheduler = MagicMock(kv_connector=None)
    stage.utility_handler = MagicMock()
    stage.utility_queue = None
    stage._is_engine_held = lambda: False
    feed = [ScheduledBatch({}, [], 0), make_batch()]  # the first runs no forward
    polls = iter(range(3))
    stage.pull_and_process_input_queue = lambda: next(polls) >= 2
    stage.pp_transport = SimpleNamespace(
        batch_seq=7, recv_metadata=lambda timeout_ms: feed.pop(0) if feed else None
    )
    stage.runner_mgr = SimpleNamespace(call_func=lambda *args, **kwargs: None)
    stage._downstream_busy_loop()
    assert notes == [(tp.PP_STAGE_DONE, 7, 0)]


def test_state_tier_notes_each_codec_load(notes):
    def get(h, slot, deadline=None):
        if h == 3:
            raise RuntimeError("store gone")
        return h == 1

    forwards_done = SimpleNamespace(synchronize=lambda: None)
    tier = StateOffloadTier(SimpleNamespace(get=get, close=lambda: None))
    try:
        for req_id, h in ((7, 1), (8, 2), (9, 3)):
            tier.submit_load(req_id, h, 0, forwards_done)
            tier.drain()
    finally:
        tier.shutdown()
    assert notes == [
        (tp.STATE_LOAD_OK, 7, -1),
        (tp.STATE_LOAD_FAILED, 8, -1),
        (tp.STATE_LOAD_FAILED, 9, -1),
    ]


def test_worker_notes_the_load_terminals_its_poll_returns(monkeypatch):
    notes = []
    with atom_without_aiter() as load:
        runner_module = load("atom.model_engine.model_runner")
        types = load("atom.kv_transfer.disaggregation.types")
        output = types.KVConnectorOutput(
            finished_recving={5},
            finished_loading={types.LoadOperationId(7, 3)},
            failed_loading={types.LoadOperationId(8, 4)},
        )
        connector = SimpleNamespace(get_finished=lambda: output)
        monkeypatch.setattr(runner_module, "get_kvconnector", lambda: connector)
        runner_module.tracepoints.arm(lambda *note: notes.append(note))
        try:
            polled = runner_module.ModelRunner.async_proc_aggregation(None)
        finally:
            runner_module.tracepoints.disarm()
    assert polled is output
    assert notes == [(tp.LOAD_JOINT_OK, 7, 3), (tp.LOAD_JOINT_FAILED, 8, 4)]


def test_engine_notes_only_the_load_generation_it_accepts(notes):
    scheduler = SimpleNamespace(
        load_finished=lambda value: value.generation == 3,
        load_failed=lambda value: value.generation == 4,
        _accepted_loads=OffloadSchedulerMixin._accepted_loads,
    )
    output = KVConnectorOutput(
        finished_loading={LoadOperationId(7, 2), LoadOperationId(7, 3)},
        failed_loading={LoadOperationId(8, 4), LoadOperationId(8, 5)},
    )
    OffloadSchedulerMixin.process_completions(scheduler, output)
    assert output.finished_loading == {7} and output.failed_loading == {8}
    assert notes == [(tp.LOAD_ENGINE_OK, 7, 3), (tp.LOAD_ENGINE_FAILED, 8, 4)]
