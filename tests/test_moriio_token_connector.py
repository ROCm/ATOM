# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Real CPU token/landing pipeline with only native copies and GPU scatter replaced."""

import ctypes
import queue
import threading
import time
from concurrent.futures import Future
from types import SimpleNamespace
from unittest.mock import Mock

import msgpack
import pytest
import torch

from atom.kv_transfer.disaggregation.mooncake.landing import (
    MSG_LANDING_CREDIT,
    LandingCredits,
    LandingReceiver,
)
from atom.kv_transfer.disaggregation.moriio.landing_sender import LandingSender
from atom.kv_transfer.disaggregation.moriio.landing_transport import (
    RegisteredLanding,
    RegisteredStaging,
)
from atom.kv_transfer.disaggregation.moriio.token_connector import (
    TOKEN_LAYOUT_VERSION,
    TokenLanding,
    token_landing_reserve_bytes,
    token_landing_role,
)


class NativeStatus:
    success = False

    def Succeeded(self):
        return self.success

    def Failed(self):
        return False


def test_k3_hybrid_admission_uses_env_mode_and_reserves_both_roles(monkeypatch):
    monkeypatch.setenv("ATOM_MORIIO_MODE", "write")
    monkeypatch.setenv("ATOM_PD_MLA_STAGING", "1")
    monkeypatch.setenv("ATOM_PD_MLA_LANDING", "1")
    config = SimpleNamespace(
        kv_transfer_config={"moriio_backend": "fabric", "kv_role": "kv_producer"},
        hf_config=SimpleNamespace(
            model_type="kimi_linear", kv_lora_rank=512, architectures=[]
        ),
        decode_context_parallel_size=1,
        dcp_config=SimpleNamespace(interleave_size=1),
        kv_cache_block_size=128,
    )
    assert token_landing_role(config) == "producer"
    assert token_landing_reserve_bytes(config) == 32 << 20
    config.kv_transfer_config["kv_role"] = "kv_consumer"
    config.decode_context_parallel_size = 8
    assert token_landing_role(config) == "consumer"
    assert token_landing_reserve_bytes(config) > 256 << 20
    config.hf_config.architectures = ["DeepseekV4ForCausalLM"]
    assert token_landing_role(config) is None


class PageRegion:
    def __init__(self, tensor):
        self.base = tensor.data_ptr()
        self.unit = 16
        self.total = tensor.numel()

    def offset(self, index):
        if not 0 <= index < self.total // self.unit:
            raise ValueError("Page is outside the fixture region")
        return index * self.unit


class MemoryWrapper:
    """Register real CPU storage and implement the wrapper's byte-offset ABI."""

    def __init__(self, registry):
        self.registry = registry
        self.statuses, self.messages = [], []
        self.route = None

    def register_local_tensor(self, tensor):
        descriptor = f"mr-{len(self.registry)}".encode()
        self.registry[descriptor] = tensor
        return descriptor

    def get_unpack_memory_metadata(self, descriptor):
        return self.registry[descriptor]

    def build_session(self, local, remote):
        return local, remote

    def write_remote_data_status(self, sizes, local_offsets, remote_offsets, session):
        local, remote = session
        assert len(sizes) == len(local_offsets) == len(remote_offsets)
        for size, src, dst in zip(sizes, local_offsets, remote_offsets):
            assert 0 <= src < src + size <= local.numel()
            assert 0 <= dst < dst + size <= remote.numel()
            ctypes.memmove(remote.data_ptr() + dst, local.data_ptr() + src, size)
        status = NativeStatus()
        self.statuses.append(status)
        return status

    def send_message(self, parts, host, port):
        self.messages.append((threading.get_ident(), parts, host, port))
        if self.route is not None:
            self.route(parts, host, port)


def adapter(connector):
    result = TokenLanding.__new__(TokenLanding)
    result.connector = connector
    result.sender = result.receiver = result.registered = None
    result._waiting, result._peers = {}, {}
    result._approved = set()
    result._active, result._finished = {}, {}
    result._outgoing = queue.SimpleQueue()
    return result


def pipeline(slot_bytes=64):
    """Do not start the receiver thread: each test decides when scatter runs."""
    registry = {}
    pw, dw = MemoryWrapper(registry), MemoryWrapper(registry)
    source = torch.arange(128, dtype=torch.uint8).reshape(8, 4, 4)
    destination = torch.full((8, 4, 4), 165, dtype=torch.uint8)
    reports, finishes, copies = [], [], []
    dc = SimpleNamespace(
        moriio_wrapper=dw,
        dcp_size=2,
        dcp_rank=1,
        dcp_interleave=1,
        kv_cache_block_size=4,
        _page_views=[destination],
        _page_regions=[PageRegion(destination)],
        _record_write_report=lambda req, ok, digest, *, stage: reports.append(
            (req, ok, digest, stage)
        ),
    )
    decode = adapter(dc)

    def finish(*args):
        finishes.append(args)
        decode._finish_receive(*args)

    receiver = LandingReceiver(
        device=None,
        pool_slots=2,
        slot_bytes=slot_bytes,
        units_per_page=4,
        consumer_key="D",
        region_bases=[destination.data_ptr()],
        region_block_bytes=[16],
        region_indices=[0],
        send=decode._send,
        finish=finish,
        table_segments=32,
    )

    def copy_segments(src, dst, nbytes, events):
        assert not events
        copies.append(len(src))
        for so, do, size in zip(src.tolist(), dst.tolist(), nbytes.tolist()):
            assert 0 <= so < so + size <= receiver.pool.numel()
            assert 0 <= do < do + size <= destination.numel()
            ctypes.memmove(
                receiver._dst_origin + do, receiver.pool.data_ptr() + so, size
            )

    receiver._copy_segments = copy_segments
    decode.receiver = receiver
    decode.registered = RegisteredLanding(dw, receiver)
    pc = SimpleNamespace(
        moriio_wrapper=pw,
        remote_moriio_metadata={
            "D": SimpleNamespace(
                token_layout_version=TOKEN_LAYOUT_VERSION,
                landing_desc=decode.registered.descriptor,
                landing_epoch=receiver.epoch,
                landing_slot_bytes=slot_bytes,
                landing_pool_slots=2,
            )
        },
        _page_views=[source],
        _page_regions=[PageRegion(source)],
        _page_consumer_indices=None,
        _remote_regions=lambda *_: dc._page_regions,
        kv_cache_block_size=4,
        dcp_size=1,
        pp_rank=0,
        _verify_kv=False,
    )
    producer = adapter(pc)
    producer.sender = LandingSender(
        RegisteredStaging(pw, torch.empty(slot_bytes, dtype=torch.uint8)),
        slot_bytes,
        LandingCredits(),
    )
    pw.route = lambda parts, *_: decode.dispatch(
        parts[0], msgpack.unpackb(parts[1], raw=False)
    )
    dw.route = lambda parts, *_: producer.dispatch(
        parts[0], msgpack.unpackb(parts[1], raw=False)
    )
    fields, offers = decode.begin("decode-r", [4, 1, 3], [5, 2], {0: "producer:4100"})
    request = {
        **fields,
        "request_id": "producer-r",
        "decode_req_id": "decode-r",
        "src_block_ids": [4, 1, 3],
        "dst_block_ids": [5, 2],
        "decode_host": "decode",
        "decode_handshake_port": 4200,
        "decode_tp_size": 2,
        "decode_tp_rank": 1,
        "decode_dp_rank": 0,
        "token_landing": offers[0],
        "deadline": time.time() + 60,
    }
    return SimpleNamespace(
        producer=producer,
        decode=decode,
        receiver=receiver,
        pw=pw,
        dw=dw,
        request=request,
        destination=destination,
        reports=reports,
        finishes=finishes,
        copies=copies,
    )


def done_report(p, ok=True):
    report = {"decode_req_id": "decode-r", "pp_rank": 0, "ok": ok}
    p.producer.report(p.request, report)
    return report


def test_cancelled_preflight_future_finishes_failure_once():
    connector = SimpleNamespace(_fail_before_transfer=Mock(), _request_write=Mock())
    token = adapter(connector)
    future = Future()
    assert future.cancel()
    meta = object()
    token._peers["P"] = future
    token._waiting["r"] = (meta, [("P", future)], time.monotonic() + 60)
    token.poll()
    token.poll()
    connector._fail_before_transfer.assert_called_once_with("r", meta)
    connector._request_write.assert_not_called()
    assert not token._waiting and not token._peers and not token._approved


def test_failed_receiver_begin_leaves_no_unfinishable_active_request():
    p = pipeline()
    p.receiver.begin = Mock(side_effect=RuntimeError("compute event could not record"))
    with pytest.raises(RuntimeError, match="compute event"):
        p.decode.begin("new-r", [4, 1, 3], [5, 2], {0: "producer:4100"})
    assert "new-r" not in p.decode._active


def test_full_prefix_state_only_write_is_reported_as_started():
    p = pipeline()
    p.request["_state_writes_started"] = True
    report = done_report(p)
    assert report["landed_slots"] == []
    assert report["started_writes"] is True


def test_uncertain_credit_delivery_cannot_release_a_new_lease():
    p = pipeline()
    credits = p.producer.sender.credits
    credits.sync("D", p.request["token_landing"])
    slot = credits.acquire("D", p.receiver.epoch, 0)

    def delivered_then_error(parts, *_):
        p.producer.dispatch(parts[0], msgpack.loads(parts[1]))
        assert credits.acquire("D", p.receiver.epoch, 0) == slot
        raise OSError("socket failed after handing the credit to its peer")

    p.dw.route = delivered_then_error
    p.receiver._send_credits("producer:4100", [slot])
    p.decode.poll()
    p.decode.poll()
    assert len(p.dw.messages) == 1
    assert credits.acquire("D", p.receiver.epoch, 0) != slot
    assert credits.acquire("D", p.receiver.epoch, 0) is None


def test_receiver_credit_callback_only_queues_until_main_thread_poll():
    p = pipeline()
    callback_thread = threading.Thread(
        target=p.receiver._send_credits, args=("producer:4100", [1])
    )
    callback_thread.start()
    callback_thread.join(timeout=5)
    assert not callback_thread.is_alive()
    assert not p.dw.messages
    p.decode.poll()
    assert len(p.dw.messages) == 1
    ident, parts, host, port = p.dw.messages[0]
    assert ident == threading.get_ident() and ident != callback_thread.ident
    assert (host, port, parts[0]) == ("producer", 4100, MSG_LANDING_CREDIT)
    assert msgpack.unpackb(parts[1], raw=False) == {
        "consumer": "D",
        "epoch": p.receiver.epoch,
        "slots": [1],
    }
    p.decode.poll()
    assert len(p.dw.messages) == 1


def test_native_success_and_done_wait_for_real_receiver_scatter():
    p = pipeline()
    (status,) = p.producer.write(p.request, "D")
    assert not status.Succeeded()
    assert not p.pw.messages and torch.all(p.destination == 165)
    p.pw.statuses[0].success = True
    assert status.Succeeded()
    ready = msgpack.unpackb(p.pw.messages[0][1][1], raw=False)
    assert ready["request_id"] == "decode-r"
    assert ready["items"] == [[0, 0, 6, 0]]
    assert p.pw.messages[0][2:] == ("decode", 4201)
    assert p.decode.on_done(done_report(p))
    assert not p.reports and not p.finishes and torch.all(p.destination == 165)
    tasks = p.receiver._drain(False)
    assert len(tasks) == 1
    p.receiver._process(tasks)
    expected = torch.full_like(p.destination, 165)
    # Independent physical-token oracle: selected source rows 17,19,5,7,13,15.
    expected[5] = torch.tensor(
        [[68, 69, 70, 71], [76, 77, 78, 79], [20, 21, 22, 23], [28, 29, 30, 31]],
        dtype=torch.uint8,
    )
    expected[2, :2] = torch.tensor(
        [[52, 53, 54, 55], [60, 61, 62, 63]], dtype=torch.uint8
    )
    assert torch.equal(p.destination, expected)
    assert p.copies and p.reports == [("decode-r", True, None, 0)]
    assert len(p.finishes) == 1 and not p.dw.messages
    assert "decode-r" not in p.receiver._requests
    slot = status.landed_slots[0]
    assert slot in p.producer.sender.credits._targets["D"].in_flight
    p.decode.poll()
    assert slot not in p.producer.sender.credits._targets["D"].in_flight


def test_cancel_waits_for_queued_task_and_rejects_late_native_ready():
    p = pipeline(slot_bytes=16)  # Six rows require two native writes.
    (status,) = p.producer.write(p.request, "D")
    assert not status.Succeeded()
    p.pw.statuses[0].success = True
    assert not status.Succeeded()  # First READY is queued, second write not posted.
    assert not status.Succeeded()  # Second native write is now in flight.
    tasks = p.receiver._drain(False)
    assert len(tasks) == 1 and p.receiver._requests["decode-r"].pending == 1
    assert p.decode.expire("decode-r")
    assert not p.reports and not p.finishes and "decode-r" in p.decode._active
    # A successful late write still emits READY; cancel must keep it off KV pages.
    p.pw.statuses[1].success = True
    assert status.Succeeded()
    assert not p.receiver._drain(False)
    assert p.receiver._requests["decode-r"].pending == 1
    p.receiver._process(tasks)
    assert not p.copies and torch.all(p.destination == 165)
    assert p.reports == [("decode-r", False, None, 0)] and len(p.finishes) == 1
    assert "decode-r" not in p.decode._active
    assert "decode-r" in p.receiver._requests
    # Late DONE includes both READY attempts, even though the second was dropped.
    ready = [msgpack.unpackb(message[1][1], raw=False) for message in p.pw.messages]
    assert len(ready) == 2 and [item["seq"] for item in ready] == [0, 1]
    slots = [item["slot"] for item in ready]
    assert len(set(slots)) == 2
    assert p.receiver._requests["decode-r"].stages[0].seen == dict(enumerate(slots))
    report = done_report(p)
    assert report["landed_slots"] == status.landed_slots == slots
    assert p.decode.on_done(report)
    assert "decode-r" not in p.receiver._requests
    assert len(p.finishes) == len(p.reports) == 1
    p.decode.poll()
    assert not p.producer.sender.credits._targets["D"].in_flight


def test_late_done_retires_receiver_after_adapter_active_has_been_popped():
    p = pipeline()
    assert p.decode.expire("decode-r")
    assert "decode-r" not in p.decode._active
    assert "decode-r" in p.receiver._requests
    assert p.reports == [("decode-r", False, None, 0)] and len(p.finishes) == 1
    report = done_report(p, ok=False)  # Producer failed before creating a send.
    assert report["started_writes"] is False and report["landed_slots"] == []
    assert p.decode.on_done(report)
    assert "decode-r" not in p.receiver._requests
    assert p.decode.on_done(report)
    assert len(p.finishes) == len(p.reports) == 1 and not p.copies


def test_mapped_target_digest_survives_default_strict_msgpack_roundtrip():
    p = pipeline()
    c = p.producer.connector
    c._page_consumer_indices = [7]
    c._verify_kv = True
    # CPU digest hook; this test targets the adapter's mapping and wire types.
    c._token_select_sum = lambda rows, indices: rows.index_select(0, indices).sum()
    p.producer.write(p.request, "D")
    digest = p.request["token_page_digest"]
    assert digest == {"rows": 6, "regions": {"7": 1252}}
    # Keep strict_map_key at its real default, including the nested region map.
    decoded = msgpack.loads(msgpack.dumps({"token_page_digest": digest}), raw=False)
    assert decoded["token_page_digest"] == digest
    assert not p.pw.statuses  # Wire validation does not claim a completed write.
