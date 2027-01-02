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
def pipeline():
    """A head and two downstream stages over IPC sockets."""
    ctx = zmq.Context()
    with tempfile.TemporaryDirectory() as tmp:
        meta = [f"ipc://{os.path.join(tmp, f'meta{s}')}" for s in range(3)]
        token = f"ipc://{os.path.join(tmp, 'token')}"
        stages = [PPStageTransport(s, 3, meta, token, ctx=ctx) for s in (1, 2)]
        head = PPStageTransport(0, 3, meta, token, ctx=ctx)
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


def test_grown_rows_travel_as_appends_and_keep_their_version(pipeline):
    """Across a batch without requests too; stages keep each row's version."""
    head, stages = pipeline
    a, b = BlockTable(range(100)), BlockTable(range(200, 260))
    [first, _], _ = _fan_out(head, stages, _Batch([1, 2], [a, b]))
    empty, _ = _fan_out(head, stages, _Batch([]))
    assert all(batch.req_ids == [] for batch in empty)
    a.extend([100, 101])
    c = BlockTable([7, 8, 9])
    got, wire = _fan_out(head, stages, _Batch([1, 2, 3], [a, b, c]))
    assert isinstance(wire.block_tables, BlockTableDelta)
    assert list(wire.block_tables.base_lengths) == [100, 60, 0]
    assert list(wire.block_tables.tail_values) == [100, 101, 7, 8, 9]
    for batch in got:
        assert [list(row) for row in batch.block_tables] == [list(a), list(b), list(c)]
    # So the stage's runner channel sends its workers the appends too.
    workers = BlockTableDeltaEncoder()
    workers.encode(first)
    assert list(workers.encode(got[0]).block_tables.base_lengths) == [100, 60, 0]
