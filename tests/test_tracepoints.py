# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Engine tracepoints (`atom.utils.tracepoints`): the module, and the notes the
scheduler, the P/D connector and the PP transport emit once armed. CPU only."""

import logging
import multiprocessing
import threading
from contextlib import contextmanager, nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock

import msgpack
import pytest
from aiter_stub import atom_without_aiter, stubbed_aiter
from conftest import MockConfig
from test_mixed_decode_view import make_batch
from test_pd_early_handoff import make_scheduler_connector

from atom.distributed.pp_transport import PPStageTransport
from atom.kv_transfer.disaggregation.types import (
    KVConnectorOutput,
    LoadOperationId,
    note_load,
)
from atom.model_engine.scheduler import ScheduledBatch, ScheduledBatchOutput, Scheduler
from atom.model_engine.sequence import SequenceStatus, new_block_table
from atom.utils import tracepoints as tp

with stubbed_aiter():
    from atom.kv_transfer.disaggregation.mooncake import mooncake_connector as mc
    from atom.kv_transfer.offload._offload_common import OffloadSchedulerMixin
    from atom.kv_transfer.offload.hybrid.kimi_k3.state_tier import StateOffloadTier
    from atom.model_engine.pp_engine_core import PPEngineCoreProc


@contextmanager
def armed(tracepoints):
    """Arms the module; the notes it receives, in order."""
    got = []
    tracepoints.arm(lambda *note: got.append(note))
    try:
        yield got
    finally:
        tracepoints.disarm()


@pytest.fixture
def notes():
    with armed(tp) as got:
        yield got


def test_a_note_without_a_sink_is_dropped(caplog):
    tp.note(tp.REQ_ARRIVE, 1, 2)
    assert tp.ON is False and not caplog.records


def test_a_raising_sink_is_logged_once_and_disarmed(notes, monkeypatch):
    calls, logged = [], []

    def refuse(*note):
        calls.append(note)
        raise OverflowError("ring full")

    def emit(record):
        logged.append((record.exc_info[0], tp.ON))
        raise OSError("log host gone")

    handler = logging.Handler()
    handler.emit = emit
    monkeypatch.setattr(tp.logger, "handlers", [handler])
    tp.arm(refuse)
    tp.note(tp.REQ_ADMIT, 1, 6)  # never raises into the site
    tp.note(tp.REQ_ADMIT, 2, 6)
    assert calls == [(tp.REQ_ADMIT, 1, 6)]
    assert logged == [(OverflowError, False)]  # disarmed before it is logged


def test_a_raising_sink_leaves_the_one_armed_meanwhile(notes):
    """`notes` is armed again while an older sink is still in its call."""
    current = tp._sink

    def refuse(*note):
        tp.arm(current)
        raise OverflowError("ring full")

    tp.arm(refuse)
    tp.note(tp.REQ_ADMIT, 1, 6)
    tp.note(tp.REQ_ADMIT, 2, 6)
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


def test_kinds_keep_their_wire_numbers():
    names = """
        req.arrive req.admit pp.batch pp.stage_recv pp.stage_done
        pd.submit pd.exec pd.done d.landed d.first pd.handoff d.recv
        state.load_ok state.load_failed load.joint_ok load.joint_failed
        load.engine_ok load.engine_failed load.identity_unsupported
    """
    kinds = [*range(1, 6), *range(8, 15), *range(16, 23)]  # 6, 7 and 15 stay free
    assert tp.NAMES == dict(zip(kinds, names.split(), strict=True))
    for kind, name in tp.NAMES.items():
        assert getattr(tp, name.upper().replace(".", "_")) == kind


def test_a_load_note_names_a_request_id_that_is_no_int64(notes):
    for req_id in ("cmpl-7", 1 << 63):
        note_load(tp.LOAD_JOINT_FAILED, LoadOperationId(req_id, 2))
    assert notes == [(tp.LOAD_IDENTITY_UNSUPPORTED, tp.LOAD_JOINT_FAILED, 0)] * 2


def test_key_is_stable_and_signed_64_bit():
    # Fixed across processes and runs (no hash()): a reader recomputes it.
    assert tp.key("10.0.0.1", 42) == -1407479663945658693
    assert tp.key(7) == tp.key("7")
    assert tp.key("a", "b") != tp.key("ab")
    assert all(-(1 << 63) <= tp.key(i) < 1 << 63 for i in range(1000))
    # A lone surrogate, which strict UTF-8 refuses, still tells two ids apart.
    assert len({tp.key("req-\ud800"), tp.key("cmpl-\ud800x"), 0}) == 3


def test_a_forked_child_starts_disarmed(notes):
    """Also when another thread held the lock at the fork."""
    fork = multiprocessing.get_context("fork")
    read, write = fork.Pipe(duplex=False)

    def child():
        tp.note(tp.D_FIRST, 3)
        write.send((tp.ON, notes))

    process = fork.Process(target=child)
    with tp._lock:
        process.start()
    answered = read.poll(30)  # not if it waits for the lock
    process.kill()
    process.join()
    assert answered and read.recv() == (False, [])


def test_scheduler_notes_arrive_admit_first_token_and_landing(notes, seq_factory):
    sched = Scheduler(MockConfig(num_kvcache_blocks=16, enable_prefix_caching=True))
    cached = seq_factory([1, 2, 3, 4, 5])
    seq = seq_factory([1, 2, 3, 4, 5, 6], request_id="req-a")
    for on, prefill in ((False, cached), (True, seq)):
        tp.ON = on
        sched.extend([prefill])
        batch, _ = sched.schedule()
        output = ScheduledBatchOutput([prefill.id], [(42,)], None, None, None)
        sched.postprocess(list(sched.running), output, batch=batch)
    sample = seq_factory([7], parent_request_id="req-b")  # of an n > 1 request
    landed = seq_factory(list(range(10)))
    sched.extend([sample, landed])
    landed.num_cached_tokens = 4
    landed.status = SequenceStatus.WAITING_FOR_REMOTE_KVS
    # The sample waits for no receive.
    received = KVConnectorOutput(finished_recving={landed.id, sample.id})
    sched._update_from_kv_xfer_finished(received)
    assert notes == [
        (tp.REQ_ARRIVE, seq.id, tp.key("req-a")),
        (tp.REQ_ADMIT, seq.id, 2),  # past the 4 tokens the cache holds
        (tp.D_FIRST, seq.id, 0),
        (tp.REQ_ARRIVE, sample.id, tp.key("req-b")),
        (tp.REQ_ARRIVE, landed.id, 0),  # no external id
        (tp.D_LANDED, landed.id, 4 << 32 | 10),
    ]


def _sender():
    """The send worker of P's last PP stage, without an engine or a port."""
    c = mc.MooncakeConnector.__new__(mc.MooncakeConnector)
    c.local_ip, c.base_handshake_port = "10.0.0.1", 7000
    c.is_producer, c.pp_size, c.pp_rank = True, 2, 1
    c.tp_size = c.dcp_size = 1
    c._init_transfer_state()
    return c


def test_pd_handoff_key_is_what_decode_and_the_send_compute(
    monkeypatch, notes, seq_factory
):
    p = make_scheduler_connector(monkeypatch, True, early=False)
    p.pp_size = 2  # its transfer ids are not its sequence ids
    d = make_scheduler_connector(monkeypatch, False, early=False)
    d.host_ip, d.base_handshake_port = "10.0.0.2", 7100

    def prefilled(params):
        seq = seq_factory([1, 2, 3, 4, 5], kv_transfer_params=params)
        seq.block_table = new_block_table([3, 4])
        seq.prefill_completed = True
        seq.append_token(42)
        return seq

    p.request_finished(prefilled({}))  # served on P without a remote decode
    p_seq = prefilled({"do_remote_decode": True})
    p.request_finished(p_seq)
    params = p_seq.kv_transfer_params_output
    d_seq = prefilled(dict(params))
    d.update_state_after_alloc(d_seq)
    d.update_state_after_alloc(d_seq)  # preempted: a local replay, no receive

    key = tp.key(p.host_ip, p.base_handshake_port, params["transfer_id"])
    assert notes == [(tp.PD_HANDOFF, p_seq.id, key), (tp.D_RECV, key, d_seq.id)]
    assert params["transfer_id"] != p_seq.id


@pytest.mark.parametrize("outcome", ["ok", "failed", "refused"])
def test_pd_send_notes_exec_then_done(notes, outcome):
    c = _sender()
    c._send_transfer = mc._SendTransfer()
    c._rail_pool = c.transfer_engine = None
    c._execute_block_transfer = lambda *args, **kwargs: outcome == "ok"
    c._begin_send = lambda transfer_id: outcome != "refused"  # its source retired
    c._end_send = lambda transfer_id: None
    request = {
        "request_id": 11,  # an older decode names its request alone
        "consumer_host": "10.0.0.2",
        "consumer_rpc_port": 1,
        "consumer_tp_rank": 3,
        "src_block_ids": [1, 2],
        "dst_block_ids": [5, 6],
    }
    c._execute_transfer(request)
    key = tp.key("10.0.0.1", 7000, 11)
    done = 3 << 32 | (outcome == "ok")
    assert notes == [(tp.PD_EXEC, key, 3 << 32 | 2), (tp.PD_DONE, key, done)]


def test_pd_write_listener_notes_each_write_request(monkeypatch, notes):
    c = _sender()
    c._side_channel_port, c._listener_bound = 1, threading.Event()
    c._dispatch_ready_chunked_requests = lambda: None
    c._send_executor = MagicMock()
    rows = [  # transfer id, the request's other fields, the note's b
        (11, {"dst_block_ids": [5, 6], "consumer_tp_rank": 1}, 1 << 32 | 2),
        (12, {"dst_block_ids": [7], "chunked_transfer": True}, 1),  # an older decode
        (13, {}, 0),  # 13 to 15 are malformed: refused where served
        (14, {"dst_block_ids": None, "consumer_tp_rank": "0"}, 0),
        (15, {"dst_block_ids": "x"}, 0),
    ]
    requests = [{"request_id": "r", "transfer_id": i, **row} for i, row, _ in rows]
    sock = MagicMock()
    sock.recv_multipart.side_effect = [
        (b"d", mc.MSG_WRITE_REQUEST, msgpack.dumps(request)) for request in requests
    ]
    monkeypatch.setattr(mc, "zmq_socket_ctx", lambda *a, **k: nullcontext(sock))
    with pytest.raises(StopIteration):  # after the last request
        c._write_listener()
    assert notes == [(tp.PD_SUBMIT, tp.key("10.0.0.1", 7000, i), b) for i, _, b in rows]


def _pp_transport(pp_rank, sock):
    ctx = SimpleNamespace(socket=lambda _: sock)
    return PPStageTransport(pp_rank, 3, ["", "s1", "s2"], "token", ctx=ctx)


def test_pp_head_numbers_batches_and_stages_note_them(notes):
    sock = MagicMock()
    head, stage = _pp_transport(0, sock), _pp_transport(2, sock)
    got = []
    for head_on, batch in (
        (True, ScheduledBatch({}, [], 0)),  # connector metadata only
        (True, make_batch()),
        (False, make_batch()),
    ):
        tp.ON = head_on
        head.send_metadata(batch)
        sock.recv.return_value = sock.send.call_args.args[0]
        tp.ON = True
        got.append((len(stage.recv_metadata().req_ids), stage.batch_seq))
    assert got == [(0, 0), (5, 1), (5, 0)]
    assert notes == [
        (tp.PP_BATCH, 1, 5),
        (tp.PP_STAGE_RECV, 1, 2),
        (tp.PP_STAGE_RECV, 0, 2),
    ]


def test_pp_head_notes_a_batch_before_its_first_send(notes):
    sock = MagicMock()
    sock.send.side_effect = lambda payload, copy: notes.append("send")
    _pp_transport(0, sock).send_metadata(make_batch())
    assert notes == [(tp.PP_BATCH, 1, 5), "send", "send"]


def test_pp_stage_notes_each_forward_it_runs(notes):
    stage = MagicMock(is_last=False, kv_transfer_enabled=False)
    stage._is_engine_held.return_value = False
    stage.pull_and_process_input_queue.side_effect = [False, False, True]
    stage.pp_transport.batch_seq = 7
    no_rows = ScheduledBatch({}, [], 0)  # runs no forward
    stage.pp_transport.recv_metadata.side_effect = [no_rows, make_batch()]
    PPEngineCoreProc._downstream_busy_loop(stage)
    assert notes == [(tp.PP_STAGE_DONE, 7, 0)]


def test_state_tier_notes_each_codec_load(notes):
    codec = MagicMock()
    codec.get.side_effect = [True, False]
    tier = StateOffloadTier(codec)
    for req_id in (7, 8):
        tier.submit_load(req_id, 1, 0, MagicMock())
        tier.drain()
    tier.shutdown()
    assert notes == [(tp.STATE_LOAD_OK, 7, -1), (tp.STATE_LOAD_FAILED, 8, -1)]


def test_worker_notes_the_load_terminals_its_poll_returns(monkeypatch):
    with atom_without_aiter() as load:
        runner_module = load("atom.model_engine.model_runner")
        types = load("atom.kv_transfer.disaggregation.types")
        output = types.KVConnectorOutput(
            finished_loading={types.LoadOperationId(7, 3)},
            failed_loading={types.LoadOperationId(8, 4)},
        )
        connector = SimpleNamespace(get_finished=lambda: output)
        monkeypatch.setattr(runner_module, "get_kvconnector", lambda: connector)
        with armed(runner_module.tracepoints) as notes:
            polled = runner_module.ModelRunner.async_proc_aggregation(None)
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
