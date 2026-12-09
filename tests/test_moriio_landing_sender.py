# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""CPU sender state-machine checks with native statuses controlled explicitly."""

import gc
import weakref

import pytest
import torch

from atom.kv_transfer.disaggregation.mooncake.landing import LandingCredits
from atom.kv_transfer.disaggregation.moriio import landing_sender as sender_module
from atom.kv_transfer.disaggregation.moriio.landing_sender import LandingSender
from atom.kv_transfer.disaggregation.moriio.landing_transport import RegisteredStaging
from atom.kv_transfer.disaggregation.moriio.token_relayout import (
    build_token_relayout_plan,
)
from atom.kv_transfer.disaggregation.transfer_plan import RegionLayout


class Native:
    def __init__(self, state="pending"):
        self.state = state

    def Succeeded(self):
        return self.state == "success"

    def Failed(self):
        return self.state == "failed"

    def Message(self):
        return "native failed"

    def Code(self):
        return "native-code"


class Engine:
    def __init__(self, statuses):
        self.statuses = list(statuses)
        self.sessions, self.writes = [], []

    def register_local_tensor(self, tensor):
        self.tensor = tensor
        return b"P-staging"

    def get_unpack_memory_metadata(self, descriptor):
        return ("unpacked", descriptor)

    def build_session(self, local, remote):
        session = object()
        self.sessions.append((local, remote, session))
        return session

    def write_remote_data_status(self, sizes, local_offsets, remote_offsets, session):
        self.writes.append((sizes, local_offsets, remote_offsets, session))
        status = self.statuses.pop(0)
        if isinstance(status, Exception):
            raise status
        return status


class Event:
    done = False

    def query(self):
        return self.done


def setup_sender(monkeypatch, statuses, *, local_slots=1, slot_bytes=16):
    engine = Engine(statuses)
    tensor = torch.zeros(local_slots * slot_bytes, dtype=torch.uint8)
    credits = LandingCredits()
    now = [10.0]
    sender = LandingSender(
        RegisteredStaging(engine, tensor), slot_bytes, credits, clock=lambda: now[0]
    )
    gathers = []

    def gather(plan, items, sources, indices, output):
        # Byte correctness is covered by the unchanged gather oracle. Here a
        # marker detects reuse while a native write still owns this storage.
        gathers.append((sources, indices))
        used = sum(
            (stop - start) * plan.regions[pos].gather.unit_bytes
            for pos, start, stop, _ in items
        )
        output[:used].fill_(int(sources[0][0]))
        return used

    monkeypatch.setattr(sender_module, "gather_landing_slot", gather)
    return sender, engine, credits, now, gathers


def offer(**changes):
    result = {
        "epoch": 11,
        "descriptor": b"D-landing",
        "slot_bytes": 16,
        "pool_slots": 4,
        "slots": [0, 1, 2, 3],
        "base": 0xABC000,  # Must never be added to an MR-relative offset.
    }
    result.update(changes)
    return result


def submit(sender, ready, *, landing=None, peer="D", marker=17, deadline=None, pages=2):
    request = {
        "src_block_ids": list(range(pages)),
        # Already prefix-trimmed: READY starts at row zero.
        "dst_block_ids": list(range(5, 5 + (pages + 1) // 2)),
        "decode_dcp_size": 2,
        "decode_dcp_rank": 0,
        "decode_dcp_interleave": 1,
    }
    plan = build_token_relayout_plan(
        request, [RegionLayout(0, 7, 0, 16, 16)], 4, source_dcp_size=1
    )
    return sender.submit(
        peer=peer,
        offer=offer() if landing is None else landing,
        decode_req_id="D-request",
        write_nonce=23,
        pp_rank=6,
        plan=plan,
        source_regions={0: torch.full((pages * 16,), marker, dtype=torch.uint8)},
        source_indices=torch.from_numpy(plan.source_units),
        send_ready=ready,
        deadline=deadline,
    )


def test_pending_gather_then_pending_native_precede_ready(monkeypatch):
    native = Native()
    sender, engine, _, _, gathers = setup_sender(monkeypatch, [native])
    event = Event()
    gather = sender._gather

    def delayed(*args):
        used, _, error = gather(*args)
        return used, event, error

    monkeypatch.setattr(sender, "_gather", delayed)
    ready = []
    transfer = submit(sender, ready.append)
    assert not transfer.Succeeded()
    assert not transfer.started_writes and not engine.writes and not ready
    assert gathers[0][1] is transfer.source_indices
    event.done = True
    assert not transfer.Succeeded()
    assert transfer.started_writes and not ready
    assert engine.writes[0][:3] == ([16], [0], [48])
    assert not transfer.Failed() and not ready
    native.state = "success"
    assert transfer.Succeeded()
    assert transfer.landed_slots == [3]
    assert ready == [
        {
            "request_id": "D-request",
            "write_nonce": 23,
            "pp_rank": 6,
            "slot": 3,
            "seq": 0,
            "items": [[7, 0, 4, 0]],
        }
    ]


def test_shared_local_slot_is_not_reused_while_write_is_pending(monkeypatch):
    first, second = Native(), Native()
    sender, engine, _, _, gathers = setup_sender(monkeypatch, [first, second])
    a, b = submit(sender, lambda _: None, marker=17), submit(
        sender, lambda _: None, marker=29
    )
    assert not a.Succeeded()
    assert not b.Succeeded()
    assert len(engine.writes) == len(gathers) == 1
    assert torch.all(sender.staging.tensor == 17)
    first.state = "success"
    assert a.Succeeded()
    assert not b.Succeeded()
    assert len(engine.writes) == len(gathers) == 2
    assert torch.all(sender.staging.tensor == 29)


def test_concurrent_slots_use_local_and_remote_mr_strides(monkeypatch):
    sender, engine, _, _, _ = setup_sender(
        monkeypatch, [Native(), Native()], local_slots=2, slot_bytes=32
    )
    a = submit(sender, lambda _: None, marker=17)
    b = submit(sender, lambda _: None, marker=29)
    assert not a.Succeeded() and not b.Succeeded()
    assert [write[:3] for write in engine.writes] == [
        ([16], [32], [48]),
        ([16], [0], [32]),
    ]
    assert torch.all(sender.staging.tensor[32:48] == 17)
    assert torch.all(sender.staging.tensor[:16] == 29)


def test_no_credit_does_not_hold_a_local_slot_or_gather(monkeypatch):
    sender, engine, _, _, gathers = setup_sender(monkeypatch, [Native()])
    transfer = submit(sender, lambda _: None, landing=offer(slots=[]))
    assert not transfer.Succeeded() and not transfer.Failed()
    assert not gathers and not engine.writes and sender._free == [0]


def test_session_cache_binds_peer_epoch_and_descriptor(monkeypatch):
    sender, engine, _, _, _ = setup_sender(monkeypatch, [])
    a = submit(sender, lambda _: None)
    same = submit(sender, lambda _: None)
    peer = submit(sender, lambda _: None, peer="D2")
    epoch = submit(sender, lambda _: None, landing=offer(epoch=12))
    descriptor = submit(
        sender, lambda _: None, landing=offer(epoch=12, descriptor=b"D-replaced")
    )
    assert a.session is same.session
    assert len({id(t.session) for t in (a, peer, epoch, descriptor)}) == 4
    assert len(engine.sessions) == 4
    assert all(local == ("unpacked", b"P-staging") for local, _, _ in engine.sessions)


def test_epoch_replacement_cancels_old_gather_before_native_post(monkeypatch):
    sender, engine, credits, _, _ = setup_sender(monkeypatch, [Native()], local_slots=2)
    event = Event()
    gather = sender._gather

    def delayed_old(transfer, *args):
        used, completion, error = gather(transfer, *args)
        return used, event if transfer.epoch == 11 else completion, error

    monkeypatch.setattr(sender, "_gather", delayed_old)
    a = submit(sender, lambda _: None, landing=offer(slots=[0], pool_slots=1))
    assert not a.Succeeded() and not engine.writes
    b = submit(sender, lambda _: None, landing=offer(epoch=12, slots=[0], pool_slots=1))
    assert not b.Succeeded() and len(engine.writes) == 1
    event.done = True
    assert a.Failed() and a.Code() == "peer-changed"
    assert not a.started_writes and len(engine.writes) == 1
    assert 0 in credits._targets["D"].in_flight
    assert len(sender._free) == 1


def test_failed_native_quarantines_credit_and_retires_source_slot(monkeypatch):
    native = Native()
    sender, engine, credits, now, gathers = setup_sender(monkeypatch, [native])
    ready = []
    transfer = submit(sender, ready.append, deadline=11)
    assert not transfer.Succeeded()
    now[0] = 12
    assert not transfer.Failed()
    assert 3 in credits._targets["D"].in_flight
    assert not credits._targets["D"].quarantined
    native.state = "failed"
    assert transfer.Failed()
    assert (transfer.Message(), transfer.Code()) == ("native failed", "native-code")
    assert 3 in credits._targets["D"].quarantined
    assert not sender._free and not ready and not transfer.landed_slots
    assert transfer in sender._retired
    # Failed can mean only the first failed WR, not that all source reads ended.
    other = submit(sender, lambda _: None, marker=29)
    assert not other.Succeeded()
    assert len(engine.writes) == len(gathers) == 1
    assert torch.all(sender.staging.tensor == 17)


def test_ready_send_exception_records_possibly_delivered_slot(monkeypatch):
    native = Native()
    sender, _, credits, _, _ = setup_sender(monkeypatch, [native])
    received = []

    def partial_send(data):
        received.append(data)
        raise OSError("delivery acknowledgement lost")

    transfer = submit(sender, partial_send)
    assert not transfer.Succeeded()
    native.state = "success"
    assert transfer.Failed()
    assert transfer.Code() == "ready-send"
    assert transfer.landed_slots == [3] and len(received) == 1
    assert 3 in credits._targets["D"].in_flight
    assert not credits._targets["D"].quarantined and sender._free == [0]


def test_expired_unsent_request_does_not_gather_or_take_credit(monkeypatch):
    sender, engine, credits, _, gathers = setup_sender(monkeypatch, [])
    transfer = submit(sender, lambda _: None, deadline=9)
    assert transfer.Failed() and transfer.Code() == "deadline"
    assert not transfer.started_writes and not gathers and not engine.writes
    assert credits.acquire("D", 11, 0) == 3


def test_deadline_holds_pending_gather_until_its_event_completes(monkeypatch):
    sender, engine, credits, now, _ = setup_sender(monkeypatch, [])
    event = Event()
    monkeypatch.setattr(sender, "_gather", lambda *_: (16, event, None))
    transfer = submit(sender, lambda _: None, deadline=11)
    assert not transfer.Succeeded()
    now[0] = 12
    assert not transfer.Failed() and not sender._free
    event.done = True
    assert transfer.Failed() and not transfer.started_writes
    assert not engine.writes and sender._free == [0]
    assert credits.acquire("D", 11, 0) == 3


def test_deadline_announces_completed_chunk_before_cancelling_unsent_chunks(
    monkeypatch,
):
    native = Native()
    sender, engine, credits, now, _ = setup_sender(monkeypatch, [native])
    ready = []
    transfer = submit(sender, ready.append, deadline=11, pages=3)
    assert not transfer.Succeeded()
    now[0] = 12
    assert not transfer.Failed() and not ready and not sender._free
    native.state = "success"
    assert not transfer.Succeeded()
    assert ready[0]["items"] == [[7, 0, 4, 0]]
    assert transfer.landed_slots == [3]
    assert transfer.Failed() and transfer.Code() == "deadline"
    assert len(engine.writes) == 1 and 3 in credits._targets["D"].in_flight


def test_last_post_may_complete_successfully_after_deadline(monkeypatch):
    native = Native()
    sender, _, _, now, _ = setup_sender(monkeypatch, [native])
    ready = []
    transfer = submit(sender, ready.append, deadline=11)
    assert not transfer.Succeeded()
    now[0] = 12
    assert not transfer.Failed()
    native.state = "success"
    assert transfer.Succeeded() and len(ready) == 1


def test_later_native_failure_preserves_previously_announced_slot(monkeypatch):
    first, second = Native(), Native()
    sender, engine, credits, _, _ = setup_sender(monkeypatch, [first, second])
    ready = []
    transfer = submit(sender, ready.append, pages=3)
    assert not transfer.Succeeded()
    first.state = "success"
    assert not transfer.Succeeded()
    assert transfer.landed_slots == [3]
    assert not transfer.Succeeded() and len(engine.writes) == 2
    second.state = "failed"
    assert transfer.Failed()
    assert transfer.landed_slots == [3] and len(ready) == 1
    assert 3 in credits._targets["D"].in_flight
    assert 2 in credits._targets["D"].quarantined


def test_post_exception_retires_storage_and_keeps_uncertain_credit(monkeypatch):
    sender, engine, credits, _, _ = setup_sender(monkeypatch, [RuntimeError("post")])
    transfer = submit(sender, lambda _: None)
    source_ref = weakref.ref(transfer.source_regions[0])
    indices_ref = weakref.ref(transfer.source_indices)
    assert transfer.Failed() and transfer.Code() == "post-unknown"
    assert transfer.started_writes and not transfer.landed_slots
    assert not sender._free and 3 in credits._targets["D"].in_flight
    assert not credits._targets["D"].quarantined
    del transfer
    gc.collect()
    assert source_ref() is not None and indices_ref() is not None
    other = submit(sender, lambda _: None)
    assert not other.Succeeded() and len(engine.writes) == 1


@pytest.mark.parametrize(
    "changes",
    [
        {"descriptor": b""},
        {"descriptor": "not-bytes"},
        {"slot_bytes": 32},
        {"slot_bytes": 0},
        {"slot_bytes": 15},
        {"pool_slots": 0},
        {"slots": [4]},
        {"slots": [-1]},
        {"slots": [0, 0]},
        {"slots": [True]},
    ],
)
def test_invalid_offer_is_rejected_before_any_gather_or_post(monkeypatch, changes):
    sender, engine, _, _, gathers = setup_sender(monkeypatch, [])
    with pytest.raises(ValueError):
        submit(sender, lambda _: None, landing=offer(**changes))
    assert not engine.sessions and not engine.writes and not gathers
