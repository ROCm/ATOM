# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""A P/D decode whose receive failed answers its client an error, not an empty
completion: from the real scheduler, over the real output delivery, to each API's
route."""

from types import SimpleNamespace

import pytest
from conftest import MockConfig

from atom.entrypoints.openai import api_server
from atom.entrypoints.openai.streaming_dispatch import StreamBatchDispatcher
from atom.kv_transfer.disaggregation.types import KVConnectorOutput
from atom.model_engine.engine_core_mgr import CoreManager
from atom.model_engine.scheduler import Scheduler
from atom.model_engine.sequence import Sequence, SequenceStatus
from tests.entrypoints.test_pd_messages_responses import _post, stub_engine
from tests.entrypoints.test_server_abort_routes import ROUTES
from tests.test_scheduler import _ConnectorNamespace

HANDOFF = {"do_remote_prefill": True, "remote_block_ids": [10], "transfer_id": 7}
# What `stub_engine` replaces.
REAL = {
    name: getattr(api_server, name)
    for name in ("generate_async", "setup_streaming_request", "cleanup_stream")
}


@pytest.fixture
def decode(monkeypatch):
    """`api_server` over a decode that parks each request for its KV, whose receive
    then fails. Returns the seq ids the server aborted in it."""
    stub_engine(monkeypatch)
    for name, real in REAL.items():
        monkeypatch.setattr(api_server, name, real)
    monkeypatch.setattr(
        api_server, "_stream_batch_dispatcher", StreamBatchDispatcher(None)
    )
    sched = Scheduler(MockConfig(num_kvcache_blocks=100))
    sched.kv_connector = _ConnectorNamespace(
        is_producer=False,
        is_offload=False,
        get_num_new_matched_tokens=lambda seq: (len(seq.token_ids), True),
    )
    manager = CoreManager.__new__(CoreManager)
    manager.label, manager._seq_id_to_callback = "test", {}
    aborted = []

    def preprocess(_prompt, sampling_params, stream_callback=None, **kwargs):
        params = kwargs.get("kv_transfer_params")
        seq = Sequence([1, 2, 3], 4, sampling_params, kv_transfer_params=params)
        seq.stream_callback = stream_callback
        return seq

    def add_request(seqs):
        for seq in seqs:
            manager._seq_id_to_callback[seq.id] = seq.stream_callback
        sched.extend(seqs)
        sched.schedule()
        assert all(s.status == SequenceStatus.WAITING_FOR_REMOTE_KVS for s in seqs)
        failed = {seq.id for seq in seqs}
        sched._update_from_kv_xfer_finished(KVConnectorOutput(failed_recving=failed))
        for seq in sched.take_rejected():
            assert manager._deliver_terminal_output(seq)
        api_server.flush_stream_batch()

    api_server.engine.io_processor.preprocess = preprocess
    api_server.engine.io_processor.requests = {}
    api_server.engine.core_mgr = SimpleNamespace(
        add_request=add_request, abort_request=aborted.append
    )
    return aborted


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("path", ROUTES)
def test_a_failed_receive_is_answered_an_error(decode, path, stream):
    body, stream_error = ROUTES[path]
    body = {"model": "m", "stream": stream, "kv_transfer_params": HANDOFF, **body}
    reply = _post(path, body)
    assert reply.status_code == (200 if stream else 503)
    assert "its KV did not arrive from the prefill" in reply.text
    assert not stream or stream_error in reply.text
    assert '"finish_reason":"stop"' not in reply.text
    assert decode == []  # the engine ended it: nothing left to abort
