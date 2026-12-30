# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""A MoRIIO prefill's source is freed once each of its TP ranks has heard that the
request is done. A decode of a smaller TP takes the KV from some of them only, so
its ranks tell the others too.

The real schedulers, connectors and aggregator, on the AITER stand-ins.
"""

import threading
import unittest
from collections import Counter
from types import SimpleNamespace
from unittest import mock

import pytest
import torch
from conftest import MockConfig
from test_moriio_fabric import (
    MoRIIOConnector,
    MoRIIOConnectorScheduler,
    MoRIIOConstants,
    build_worker,
    make_config,
    moriio_connector,
    moriio_engine,
)

from atom.kv_transfer.disaggregation.aggregator import KVOutputAggregator
from atom.model_engine.scheduler import ScheduledBatchOutput, Scheduler
from atom.model_engine.sequence import Sequence
from atom.sampling_params import SamplingParams

P_HOST, P_PORT, D_PORT = "10.0.0.1", 7301, 7401
PROMPT = [1, 2, 3, 4]


class Transfer:
    """The read or the push of one decode rank's KV, as MoRI reports it."""

    ended = False
    failed = False

    def Succeeded(self):
        return self.ended and not self.failed

    def Failed(self):
        return self.ended and self.failed

    def Message(self):
        return "flushed"

    def Code(self):
        return 1


class _Stop(Exception):
    """Ends a run of the handshake listener."""


class Pair:
    """A prefill and a decode with one request between them; what their workers
    send each other waits on ``wire``."""

    def __init__(self, case, mode, p_tp, d_tp):
        self.case, self.mode, self.wire = case, mode, []
        self.told = Counter()  # done notices, by the producer rank they went to
        self.transfers = [Transfer() for _ in range(d_tp)]
        self.prefill = self.scheduler("kv_producer", p_tp)
        self.p_ranks = [self.worker("kv_producer", p_tp, r) for r in range(p_tp)]
        self.d_ranks = [self.worker("kv_consumer", d_tp, r) for r in range(d_tp)]
        self.aggregator = KVOutputAggregator(p_tp)
        self.source = self.prefilled()

    def config(self, role, tp):
        port = P_PORT if role == "kv_producer" else D_PORT
        return make_config(
            {"kv_role": role, "moriio_mode": self.mode, "handshake_port": port},
            tensor_parallel_size=tp,
        )

    def scheduler(self, role, tp):
        sched = Scheduler(MockConfig(tensor_parallel_size=tp))
        with mock.patch.object(moriio_connector, "get_ip", lambda: P_HOST):
            sched.kv_connector = MoRIIOConnectorScheduler(self.config(role, tp))
        return sched

    def worker(self, role, tp, rank):
        """A rank of an MLA model, whose KV is the same on every TP rank. The one
        peer it moves KV with is known to it."""
        config = self.config(role, tp)
        conn, wrapper = build_worker(
            self.case, config, cls=MoRIIOConnector, tp_rank=rank
        )
        layer = SimpleNamespace(
            per_request_state=False, k_cache=torch.zeros(1600, 4), v_cache=None
        )
        conn.register_kv_caches({"layer": layer})
        peer = conn._engine_name_with_dp(f"{P_HOST}:{P_PORT}", 0)
        conn._remote_agents[peer] = {"agent"}
        conn.remote_moriio_metadata[peer] = conn.started_meta
        conn._get_or_build_sessions = lambda _: ([({(0, 0): None}, {})], None)
        conn._write_target_ready = lambda request: True
        if rank < len(self.transfers):
            wrapper.read_remote_data.return_value = self.transfers[rank]
            conn._write_blocks = lambda *_: [self.transfers[rank]]
        real = moriio_engine.MoRIIOWrapper()
        real._dealer = lambda host, port: (
            f"{host}:{port}",
            SimpleNamespace(send_multipart=lambda m: self.wire.append((int(port), m))),
        )
        wrapper.send_notify.side_effect = real.send_notify
        wrapper.send_message.side_effect = real.send_message
        return conn

    def prefilled(self):
        """Run one request through its prefill and hand it off."""
        seq = Sequence(PROMPT, 4, sampling_params=SamplingParams(max_tokens=1))
        self.prefill.add(seq)
        self.prefill.schedule()
        self.prefill.postprocess(
            list(self.prefill.running),
            ScheduledBatchOutput(
                req_ids=[seq.id],
                token_ids=[(10,)],
                num_rejected=None,
                num_bonus=None,
                draft_token_ids=None,
            ),
        )
        return seq

    def receive(self, **meta_fields):
        """The decode allocates the request, and its workers start its receive."""
        decode = self.scheduler("kv_consumer", len(self.d_ranks))
        params = dict(self.source.kv_transfer_params_output)
        params["remote_dp_rank"] = params.pop("dp_rank")
        params["remote_dp_size"] = 1
        decode.add(Sequence(PROMPT, 4, kv_transfer_params=params))
        batch, _ = decode.schedule()
        metadata = batch.connector_meta_output
        (meta,) = metadata.reqs_to_recv.values()
        for name, value in meta_fields.items():
            setattr(meta, name, value)
        for conn in self.d_ranks:
            conn.start_load_kv(metadata)

    def settle(self):
        """Both engines poll their workers until these have nothing left to say."""
        while True:
            outputs = [conn.get_finished() for conn in self.p_ranks]
            done = self.aggregator.aggregate(outputs)
            self.prefill._update_from_kv_xfer_finished(done)
            for conn in self.d_ranks:
                conn.get_finished()
            if not self.wire:
                return
            self.deliver()

    def deliver(self):
        ranks = {conn.side_channel_port: conn for conn in self.p_ranks + self.d_ranks}
        for port, message in self.wire:
            if message[0] == MoRIIOConstants.POP_DONE_RECV:
                self.told[port - P_PORT] += 1
            socket = mock.MagicMock()
            listener = socket.__enter__.return_value
            listener.recv_multipart.side_effect = [[b"peer", *message], _Stop]
            with (
                mock.patch.object(moriio_connector, "_zmq_ctx", return_value=socket),
                pytest.raises(_Stop),
            ):
                ranks[port]._handshake_listener(None, threading.Event(), port, 0, 0, {})
        self.wire.clear()

    @property
    def held(self):
        assert bool(self.source.block_table) == bool(self.prefill.deferred_free_blocks)
        return bool(self.source.block_table)


@pytest.fixture
def pair():
    case = unittest.TestCase()
    yield lambda *args: Pair(case, *args)
    case.doCleanups()


@pytest.mark.parametrize("mode", ["read", "write"])
@pytest.mark.parametrize("p_tp, d_tp", [(2, 1), (4, 2), (4, 1), (3, 2), (2, 2)])
def test_a_source_is_freed_once_the_last_decode_rank_has_its_kv(pair, mode, p_tp, d_tp):
    pd = pair(mode, p_tp, d_tp)
    pd.receive()
    for transfer in pd.transfers:
        pd.settle()
        assert pd.held
        transfer.ended = True
    pd.settle()
    assert not pd.held
    # One word to each rank, and none to one that pushed the KV itself.
    first = 0 if mode == "read" else d_tp
    assert pd.told == {rank: 1 for rank in range(first, p_tp)}


@pytest.mark.parametrize("mode", ["read", "write"])
def test_a_decode_rank_past_the_prefills_asks_and_tells_no_other_dp_rank(pair, mode):
    """The port it would use is that of the prefill's next DP rank."""
    pd = pair(mode, 1, 2)
    pd.receive()
    past = pd.d_ranks[1]
    assert past._failed_before_read and not past._awaiting_write
    assert {port for port, _ in pd.wire} <= {P_PORT}
    pd.transfers[0].ended = True
    pd.settle()
    assert pd.told == ({0: 1} if mode == "read" else {}) and not pd.held


def test_an_answer_without_a_tp_size_counts_as_one_of_the_decodes(pair):
    pd = pair("read", 2, 2)
    pd.receive(tp_size=None)
    for transfer in pd.transfers:
        transfer.ended = True
    pd.settle()
    assert pd.told == {0: 1, 1: 1} and not pd.held


@pytest.mark.parametrize("mode", ["read", "write"])
@pytest.mark.parametrize("how", ["refused", "failed", "unanswered"])
def test_a_receive_that_fails_frees_its_source_too(pair, mode, how):
    pd = pair(mode, 2, 1)
    if how == "unanswered":  # no handshake, or no report before the deadline
        (conn,) = pd.d_ranks
        conn._remote_agents.clear()
        conn._initiate_background_handshake = lambda *_: None
        conn._handshake_timeout_s = conn._write_timeout_s = -1e6
    pd.receive(src_block_skip_factor=2 if how == "refused" else 1)
    if how == "unanswered":
        pd.wire.clear()
    pd.transfers[0].ended = pd.transfers[0].failed = True
    pd.settle()
    assert not pd.held
