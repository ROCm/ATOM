# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The PP metadata fan-out ships a batch's block tables as appends."""

import os
import pickle
import tempfile
from dataclasses import dataclass, field

import pytest
import zmq

from atom.distributed.pp_transport import PPStageTransport
from atom.model_engine.block_table_codec import BlockTableDelta, BlockTableDeltaEncoder
from atom.model_engine.sequence import BlockTable


@dataclass
class _Batch:
    req_ids: list
    block_tables: list = field(default_factory=list)


class _Recorder:
    """A PUSH socket that keeps a copy of every payload it sends."""

    def __init__(self, sock):
        self.sock, self.sent = sock, []

    def send(self, payload, copy=True):
        self.sent.append(bytes(payload))
        self.sock.send(payload, copy=copy)

    def close(self, linger=None):
        self.sock.close(linger=linger)


@pytest.fixture
def pipeline(request):
    """A head and two downstream stages over IPC sockets; the head's
    `max_inflight` is the indirect parameter (0 when not given)."""
    ctx = zmq.Context()
    with tempfile.TemporaryDirectory() as tmp:
        meta = [f"ipc://{os.path.join(tmp, f'meta{s}')}" for s in range(3)]
        token = f"ipc://{os.path.join(tmp, 'token')}"
        stages = [PPStageTransport(s, 3, meta, token, ctx=ctx) for s in (1, 2)]
        head = PPStageTransport(
            0, 3, meta, token, ctx=ctx, max_inflight=getattr(request, "param", 0)
        )
        head._meta_send = [_Recorder(sock) for sock in head._meta_send]
        yield head, stages
        for transport in (head, *stages):
            transport.close()
    ctx.term()


def _fan_out(head, stages, batch):
    """Send `batch`; return each stage's copy and the wire form it travelled in."""
    head.send_metadata(batch)
    wire = pickle.loads(head._meta_send[0].sent[-1])
    return [stage.recv_metadata(timeout_ms=2000) for stage in stages], wire


def test_a_grown_table_travels_as_its_appended_ids(pipeline):
    head, stages = pipeline
    a, b = BlockTable(range(100)), BlockTable(range(200, 260))
    _fan_out(head, stages, _Batch([1, 2], [a, b]))
    a.extend([100, 101])
    c = BlockTable([7, 8, 9])
    got, wire = _fan_out(head, stages, _Batch([1, 2, 3], [a, b, c]))
    assert isinstance(wire.block_tables, BlockTableDelta)
    assert list(wire.block_tables.base_lengths) == [100, 60, 0]
    assert list(wire.block_tables.tail_values) == [100, 101, 7, 8, 9]
    for batch in got:
        assert [list(row) for row in batch.block_tables] == [
            list(a),
            list(b),
            list(c),
        ]


@pytest.mark.parametrize("pipeline", [20], indirect=True)
def test_the_heads_window_follows_its_batches_in_flight(pipeline):
    head, stages = pipeline
    got, wire = _fan_out(head, stages, _Batch([1], [BlockTable([1, 2])]))
    assert wire.block_tables.keep == 21
    assert [list(batch.block_tables[0]) for batch in got] == [[1, 2], [1, 2]]


def test_a_rewritten_table_is_sent_whole(pipeline):
    head, stages = pipeline
    a = BlockTable(range(10))
    _fan_out(head, stages, _Batch([1], [a]))
    a[3] = 99  # not an append: a new version
    got, wire = _fan_out(head, stages, _Batch([1], [a]))
    assert list(wire.block_tables.base_lengths) == [0]
    assert all(list(batch.block_tables[0]) == list(a) for batch in got)


def test_a_batch_without_requests_keeps_what_the_stages_were_told(pipeline):
    head, stages = pipeline
    a = BlockTable(range(50))
    _fan_out(head, stages, _Batch([1], [a]))
    empty, _ = _fan_out(head, stages, _Batch([]))
    assert all(batch.req_ids == [] for batch in empty)
    a.append(50)
    got, wire = _fan_out(head, stages, _Batch([1], [a]))
    assert list(wire.block_tables.base_lengths) == [50]
    assert all(list(batch.block_tables[0]) == list(a) for batch in got)


def test_a_stage_keeps_a_grown_rows_version_for_its_own_workers(pipeline):
    """The stage's runner channel can then send its workers the appends too."""
    head, stages = pipeline
    a = BlockTable(range(30))
    [first, _], _ = _fan_out(head, stages, _Batch([1], [a]))
    a.append(30)
    [second, _], _ = _fan_out(head, stages, _Batch([1], [a]))
    workers = BlockTableDeltaEncoder()
    workers.encode(first)
    assert list(workers.encode(second).block_tables.base_lengths) == [30]


def test_a_stage_that_missed_a_batch_refuses_the_next(pipeline):
    """Fail closed: the missed batch rewrote a row at the same length, which the
    next batch's prefix length alone cannot tell from the stale ids."""
    head, stages = pipeline
    a = BlockTable(range(10))
    _fan_out(head, stages, _Batch([1], [a]))
    a[3] = 99
    head.send_metadata(_Batch([1], [a]))
    stages[0].recv_metadata(timeout_ms=2000)
    stages[1]._meta_recv.recv()  # read past the stage's decoder
    a.append(10)
    head.send_metadata(_Batch([1], [a]))
    assert list(stages[0].recv_metadata(timeout_ms=2000).block_tables[0]) == list(a)
    with pytest.raises(RuntimeError, match="missed a batch"):
        stages[1].recv_metadata(timeout_ms=2000)
