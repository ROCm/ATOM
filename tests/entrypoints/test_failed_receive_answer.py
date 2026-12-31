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
from atom.kv_transfer.disaggregation.pd_admission import set_pd_admission_hooks
from atom.kv_transfer.disaggregation.types import KVConnectorOutput
from atom.model_engine.engine_core_mgr import CoreManager
from atom.model_engine.scheduler import Scheduler
from atom.model_engine.sequence import Sequence, SequenceStatus
from tests.entrypoints.test_pd_messages_responses import _post, stub_engine
from tests.entrypoints.test_server_abort_routes import ROUTES
from tests.test_scheduler import _ConnectorNamespace

HANDOFF = {"do_remote_prefill": True, "remote_block_ids": [10], "transfer_id": 7}
# Of an image request: the prefill keeps the image.
IMAGE_HANDOFF = {**HANDOFF, "cache_seed": 5}
# What `stub_engine` replaces.
REAL = {
    name: getattr(api_server, name)
    for name in ("generate_async", "setup_streaming_request", "cleanup_stream")
}


@pytest.fixture
def decode(monkeypatch):
    """`api_server` over a decode that parks each request for its KV, whose receive
    then fails; an image request finds no KV to wait for. Returns its scheduler, and
    the seq ids the server aborted in it."""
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
        get_num_new_matched_tokens=lambda seq: (
            (0, False) if seq.media_on_prefill_instance else (len(seq.token_ids), True)
        ),
    )
    set_pd_admission_hooks(sched.kv_connector)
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
        parked = {
            s.id for s in seqs if s.status == SequenceStatus.WAITING_FOR_REMOTE_KVS
        }
        assert len(parked) == sum(not s.media_on_prefill_instance for s in seqs)
        sched._update_from_kv_xfer_finished(KVConnectorOutput(failed_recving=parked))
        for seq in sched.take_rejected():
            assert manager._deliver_terminal_output(seq)
        api_server.flush_stream_batch()

    api_server.engine.io_processor.preprocess = preprocess
    api_server.engine.io_processor.requests = {}
    api_server.engine.core_mgr = SimpleNamespace(
        add_request=add_request, abort_request=aborted.append
    )
    return SimpleNamespace(scheduler=sched, aborted=aborted)


CASES = [(path, HANDOFF, "its KV did not arrive from the prefill") for path in ROUTES]
CASES.append(("/v1/chat/completions", IMAGE_HANDOFF, "its image is with the prefill"))


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("path, handoff, why", CASES)
def test_a_request_without_its_kv_is_answered_an_error(
    decode, caplog, path, handoff, why, stream
):
    body, stream_error = ROUTES[path]
    body = {"model": "m", "stream": stream, "kv_transfer_params": handoff, **body}
    reply = _post(path, body)
    assert reply.status_code == (200 if stream else 503)
    assert "Request aborted: its KV" in reply.text and why in reply.text
    assert not stream or stream_error in reply.text
    assert '"finish_reason":"stop"' not in reply.text
    # A router reads here that it cannot tell which end failed.
    assert ("x-atom-pd-kv-lost" in reply.headers) == (not stream)
    assert ('"kv_lost":true' in reply.text) == stream
    assert decode.aborted == []  # the engine ended it: nothing left to abort
    assert "returned without running: server_abort: kv_lost: its KV" in caplog.text


@pytest.mark.parametrize("stream", [False, True])
def test_an_image_request_on_a_server_that_receives_no_kv_counts_against_it(
    decode, caplog, stream
):
    decode.scheduler.kv_connector = None
    path = "/v1/chat/completions"
    body = {"model": "m", "stream": stream, "kv_transfer_params": IMAGE_HANDOFF}
    reply = _post(path, {**body, **ROUTES[path][0]})
    assert reply.status_code == (200 if stream else 503)
    assert "Request aborted: this server receives no KV" in reply.text
    assert "x-atom-pd-kv-lost" not in reply.headers and "kv_lost" not in reply.text
    assert "returned without running: server_abort: this server" in caplog.text
