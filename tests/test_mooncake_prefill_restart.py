# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""A Mooncake prefill that restarts under a living decode (non-chunked handoff).

Requests that wait on the decode still name the prefill they were answered by. Its
request ids start over with the restart, so theirs belong to other requests now.

The real schedulers and connectors, on the AITER stand-ins.
"""

from contextlib import contextmanager
from types import SimpleNamespace
from unittest import mock

import msgpack
import pytest
from aiter_stub import stubbed_aiter
from conftest import MockConfig

from atom.kv_transfer.disaggregation.types import KVConnectorOutput, read_transfer_id
from atom.model_engine.scheduler import ScheduledBatchOutput, Scheduler
from atom.model_engine.sequence import Sequence
from atom.sampling_params import SamplingParams

with stubbed_aiter():
    from atom.kv_transfer.disaggregation.mooncake import mooncake_connector as mc

P_HOST, P_PORT = "10.0.0.1", 6301


def engine_scheduler(role, pp=1, server_id=""):
    config = MockConfig(
        tensor_parallel_size=1,
        pipeline_parallel_size=pp,
        parallel_config=SimpleNamespace(
            data_parallel_size=1, data_parallel_rank=0, server_instance_id=server_id
        ),
        num_kvcache_blocks=100,
    )
    # Built by hand below: the factory would import the connector anew.
    sched = Scheduler(config)
    config.kv_transfer_config = {"kv_role": role, "handshake_port": P_PORT}
    with mock.patch.object(mc, "get_ip", lambda: P_HOST):
        sched.kv_connector = mc.MooncakeConnectorScheduler(config)
    return sched


def worker(*, producer, pp=(0, 1), server_id=""):
    """A rank as `__init__` leaves it, less its engine, GPU and threads. What it
    sends is on ``sent``, the source blocks of each transfer on ``written``."""
    conn = object.__new__(mc.MooncakeConnector)
    conn.is_producer = producer
    conn._init_transfer_state()
    conn.pp_rank, conn.pp_size = pp
    conn._server_id = server_id
    conn.tp_rank = conn.dp_rank = conn.dcp_rank = 0
    conn.tp_size = conn.dcp_size = conn.dcp_interleave_size = 1
    conn.local_ip, conn.rpc_port, conn.ib_device = "10.0.0.2", 42000, None
    conn._side_channel_port = P_PORT + mc._port_offset(0, 0, 1, *pp, 1)
    conn._notification_port, conn._num_local_layers = 42001, 0
    conn._write_request_error, conn.transfer_engine = None, object()
    conn._send_executor = SimpleNamespace(submit=lambda fn, *args: fn(*args))
    conn._record_write_fence = lambda: None
    conn.sent, conn.written = [], []
    conn._send_on_socket = lambda addr, parts, repeat=1: conn.sent.append((addr, parts))
    conn._enqueue_write_requests = lambda requests, fence: conn.sent.extend(requests)
    conn._execute_block_transfer = lambda request, target, src, *args, **kw: (
        conn.written.append(list(src)) or True
    )
    return conn


def started(server_id, pp=1):
    """A prefill server: its scheduler and its workers."""
    ranks = [
        worker(producer=True, pp=(stage, pp), server_id=server_id)
        for stage in range(pp)
    ]
    return engine_scheduler("kv_producer", pp, server_id), ranks


def prefilled(sched, ranks=(), prompt=(1, 2, 3, 4), req_id=None):
    """Run one request through its prefill and hand it off."""
    seq = Sequence(
        list(prompt),
        4,
        sampling_params=SamplingParams(max_tokens=1),
        kv_transfer_params={"do_remote_decode": True},
        id=req_id,
    )
    sched.add(seq)
    sched.schedule()
    sched.postprocess(
        list(sched.running),
        ScheduledBatchOutput(
            req_ids=[seq.id],
            token_ids=[(10,)],
            num_rejected=None,
            num_bonus=None,
            draft_token_ids=None,
        ),
    )
    meta = sched.kv_connector.build_connector_meta()
    for conn in ranks:
        conn.start_load_kv(meta)
    return seq


class _Stop(Exception):
    """Ends a run of the write listener."""


def deliver(sent, ranks):
    """Each message reaches the write listener of the rank it was sent to."""
    for addr, parts in sent:
        port = int(addr.removeprefix(f"tcp://{P_HOST}:"))
        (conn,) = (r for r in ranks if r._side_channel_port == port)
        socket = mock.MagicMock()
        socket.recv_multipart.side_effect = [[b"decode", *parts], _Stop]

        @contextmanager
        def bound(*args, socket=socket, **kwargs):
            yield socket

        with mock.patch.object(mc, "zmq_socket_ctx", bound), pytest.raises(_Stop):
            conn._write_listener()
    sent.clear()


def receive(seq, ranks):
    """A decode's whole receive of the KV ``seq`` was answered with: its write
    requests, their results, and its release. The decode's rank, at the end."""
    decode, d_rank = engine_scheduler("kv_consumer"), worker(producer=False)
    params = dict(seq.kv_transfer_params_output)
    params["remote_dp_rank"] = params.pop("dp_rank")
    d_seq = Sequence(list(seq.token_ids[:4]), 4, kv_transfer_params=params)
    decode.add(d_seq)
    batch, _ = decode.schedule()
    d_rank.start_load_kv(batch.connector_meta_output)
    deliver(d_rank.sent, ranks)
    for conn in ranks:
        for _, (kind, payload) in conn.sent:
            if kind == mc.MSG_WRITE_DONE:
                done = msgpack.loads(payload)
                d_rank._record_write_done(
                    done["request_id"],
                    done["pp_rank"],
                    0,
                    done["write_nonce"],
                    success=done["success"],
                    started_writes=done.get("started_writes", True),
                )
        conn.sent.clear()
    deliver(d_rank.sent, ranks)
    return d_rank


def poll(sched, ranks):
    done = ranks[0].get_finished().finished_sending
    sched._update_from_kv_xfer_finished(KVConnectorOutput(finished_sending=done))


@pytest.mark.parametrize("pp", [1, 2])
def test_an_old_request_gets_nobodys_kv_after_a_restart(pp):
    old = prefilled(*started("5f0c", pp), [1, 2, 3, 4])
    prefill, ranks = started("a91e", pp)
    new = prefilled(prefill, ranks, [9, 10, 11, 12], req_id=old.id)
    prefilled(prefill, ranks, [5, 6, 7, 8], req_id=old.id + 1)
    ids = [
        read_transfer_id(seq.kv_transfer_params_output["transfer_id"])[0]
        for seq in (old, new)
    ]
    assert ids[0] == ids[1]

    d_rank = receive(old, ranks)
    assert not any(conn.written for conn in ranks)
    assert len(d_rank.failed_recving) == 1 and not d_rank.done_recving
    poll(prefill, ranks)
    assert new.id in prefill.deferred_free_blocks

    # The new request's own decode still gets its KV, and gives it back.
    blocks = list(new.block_table)
    d_rank = receive(new, ranks)
    assert [conn.written for conn in ranks] == [[blocks]] * pp
    assert len(d_rank.done_recving) == 1 and not d_rank.failed_recving
    poll(prefill, ranks)
    assert new.id not in prefill.deferred_free_blocks


def test_a_prefill_without_a_server_id_serves_its_own_requests():
    """`server_instance_id` is empty where no `CoreManager` started the engine."""
    prefill, ranks = started("")
    seq = prefilled(prefill, ranks, [1, 2, 3, 4])
    assert receive(seq, ranks).done_recving and ranks[0].written


def test_an_answer_of_an_older_version_gets_no_kv_after_the_update():
    """It names the source by the bare transfer id, as a prefill did before."""
    old = prefilled(*started("5f0c"), [1, 2, 3, 4])
    bare, _ = read_transfer_id(old.kv_transfer_params_output["transfer_id"])
    assert read_transfer_id(bare) == (bare, "")
    old.kv_transfer_params_output["transfer_id"] = bare
    prefill, ranks = started("a91e")
    new = prefilled(prefill, ranks, [9, 10, 11, 12], req_id=old.id)

    d_rank = receive(old, ranks)
    assert not ranks[0].written and len(d_rank.failed_recving) == 1
    poll(prefill, ranks)
    assert new.id in prefill.deferred_free_blocks


def test_a_refusal_that_cannot_be_sent_is_logged(caplog):
    old = prefilled(*started("5f0c"), [1, 2, 3, 4])
    _, ranks = started("a91e")
    ranks[0]._notify_transfer_result = mock.MagicMock(side_effect=OSError("no route"))
    transfer_id = old.kv_transfer_params_output["transfer_id"]
    ranks[0]._serve_write_request({"request_id": "d1", "transfer_id": transfer_id})
    assert "telling decode that write request d1 was refused failed" in caplog.text
