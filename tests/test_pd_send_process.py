# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The P->D send process (``ATOM_PD_SEND_PROCESS``), on CPU.

`create` builds its connector from a stage's state, and each transfer case runs
it beside the in-process producer and compares bytes, READYs and write-dones;
T6 starts and serves one as well. Lifecycle cases spawn stand-ins.
"""

import ctypes
import importlib.machinery
import multiprocessing
import os
import signal
import socket
import sys
import threading
import time
from types import SimpleNamespace
from unittest.mock import MagicMock

import msgpack
import msgspec
import pd_send_children as children
import psutil
import pytest
import test_pd_chunked_transfer as protocol
import torch
import zmq
from test_mha_landing import (  # noqa: F401 - host_gather, host_streams: autouse
    LAST,
    SINGLE,
    STAGES,
    Harness,
    byte_view,
    host_gather,
    host_streams,
    mc,
)
from wait_helpers import WAIT_S, wait_until

from atom.config import KVCacheTensor
from atom.distributed.pp_transport import PPStageTransport
from atom.kv_transfer.disaggregation.factory import KVConnectorFactory
from atom.kv_transfer.disaggregation.mooncake import send_process as sp
from atom.kv_transfer.disaggregation.staging_config import staging_reserve_bytes
from atom.kv_transfer.disaggregation.types import (
    KVTransferRegion,
    KVTransferTensors,
    PageRegion,
)
from atom.mono.runtime import hip_ipc

SRC, DST = [3, 1, 2], [2, 0, 3]
SPAWN = multiprocessing.get_context("spawn")  # what atom.utils.get_mp_context returns


@pytest.fixture(autouse=True)
def harness_connector_module(monkeypatch):
    # The harness imported the connector under a dropped aiter stub; reuse it.
    import atom.kv_transfer.disaggregation.mooncake as package

    monkeypatch.setitem(sys.modules, mc.__name__, mc)
    monkeypatch.setattr(package, "mooncake_connector", mc, raising=False)
    monkeypatch.delenv("ATOM_PD_SEND_PROCESS", raising=False)
    # Early handoff is on by default and the send process refuses it; a send
    # process deployment sets ATOM_PD_EARLY_HANDOFF=0, as these tests do.
    monkeypatch.setenv("ATOM_PD_EARLY_HANDOFF", "0")


@pytest.fixture
def spawnable(monkeypatch):
    # A spawned child re-runs a script __main__ (the aiter-stub runner) unless
    # it looks like a package's.
    main = sys.modules["__main__"]
    if getattr(main, "__spec__", None) is None:
        spec = importlib.machinery.ModuleSpec("pytest.__main__", None)
        monkeypatch.setattr(main, "__spec__", spec, raising=False)


def minimax_config(
    pp_rank=0, pp_size=1, layers=2, block_size=16, *, chunked=False, role="kv_producer"
):
    return SimpleNamespace(
        hf_config=SimpleNamespace(model_type="minimax_m3", num_hidden_layers=layers),
        tensor_parallel_size=1,
        decode_context_parallel_size=1,
        pipeline_parallel_size=pp_size,
        parallel_config=SimpleNamespace(
            pipeline_parallel_rank=pp_rank, pp_kv_status_addr=""
        ),
        kv_cache_block_size=block_size,
        dcp_config=SimpleNamespace(interleave_size=1),
        kv_transfer_config={
            "kv_connector": "mooncake",
            "kv_role": role,
            "protocol": "rdma",
            "ib_device": "ionic_0",
            "enable_chunked_transfer": chunked,
        },
    )


def stage_connector(monkeypatch, *, send_process, rails="", config=None):
    """A MiniMax page-staging producer stage, as the factory builds it."""
    group = SimpleNamespace(rank_in_group=0, world_size=1)
    monkeypatch.setattr(mc, "get_tp_group", lambda: group)
    monkeypatch.setattr(mc, "get_dp_group", lambda: group)
    monkeypatch.setattr(mc, "get_ip", lambda: "192.0.2.2")
    monkeypatch.setattr(mc, "get_open_port", lambda: 17000)
    monkeypatch.setattr(mc, "_MOONCAKE_AVAILABLE", True)
    monkeypatch.setattr(mc.mooncake_hca, "ib_device_exists", lambda device: True)
    monkeypatch.setattr(mc.torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(mc, "ThreadPoolExecutor", MagicMock())
    monkeypatch.setattr(mc.zmq, "Context", MagicMock())
    engines = []

    def engine():
        engines.append(MagicMock())
        engines[-1].initialize.return_value = 0
        engines[-1].get_rpc_port.return_value = 17001
        return engines[-1]

    monkeypatch.setattr(mc, "TransferEngine", engine, raising=False)
    monkeypatch.setenv("ATOM_PD_MINIMAX_LANDING", "1")
    monkeypatch.setenv("ATOM_PD_SEND_PROCESS", "1" if send_process else "0")
    monkeypatch.setenv("ATOM_MOONCAKE_MATCHED_RAILS", rails)
    monkeypatch.delenv("ATOM_MOONCAKE_IB_DEVICE", raising=False)
    connector = KVConnectorFactory.create_connector(config or minimax_config())
    return connector, engines


def send_stage():
    """`protocol.producer`'s stand-in as a send-process stage."""
    stage = protocol.producer()[0]
    stage.__class__ = sp.stage_class()
    return stage


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


# What register_kv_caches sets on a stage; taken from the harness's pages.
REGISTERED = (
    "_start_layer", "_num_local_layers", "_per_block_bytes_list",
    "_block_region_roles", "_block_head_major_runs", "_block_unit_specs",
    "_block_region_consumer_indices",
)  # fmt: skip
# Taken too where the harness stage has slot regions (a draft ring).
SLOT_STATE = (
    "_has_slot_regions", "_slot_region_consumer_indices", "_slot_region_tp_segments",
    "_slot_region_tp_replicated",
)  # fmt: skip


def created_state(h, monkeypatch):
    """The state `start` takes from a stage the factory built at the harness's PP
    placement, over its pages; a key the stage lacks raises."""
    executor, context = mc.ThreadPoolExecutor, mc.zmq.Context
    config = minimax_config(
        h.pp_rank, len(h.partition), h.c.num_hidden_layers, h.c.block_size
    )
    stage, _ = stage_connector(monkeypatch, send_process=True, config=config)
    monkeypatch.setattr(mc, "ThreadPoolExecutor", executor)
    monkeypatch.setattr(mc.zmq, "Context", context)
    for key in REGISTERED:
        setattr(stage, key, getattr(h.c, key))
    for key in SLOT_STATE:
        if hasattr(h.c, key):
            setattr(stage, key, getattr(h.c, key))
    stage._side_channel_port = free_port()
    stage._transfers_state = False
    specs = []
    monkeypatch.setattr(sp, "export_views", lambda views, handles=None: (b"", []))
    monkeypatch.setattr(sp, "StageLink", specs.append)
    sp.start(stage, dict(enumerate(h.src_views)))
    return specs[0].state


# What `serve` sets, and the harness's sockets and streams, taken from its stage.
SERVED = (
    "transfer_engine", "_kv_staging", "_kv_staging_slots", "_send_on_socket",
    "_send_worker_stream",
)  # fmt: skip


def as_child(h, monkeypatch, ready=("xfer-a",), keep=16, slots=()):
    """The send process's connector, built by `create` from the harness stage's
    state; it becomes ``h.c``."""
    monkeypatch.setattr(mc, "KV_CACHE_READY_EXPIRED_MAX", keep)
    done = []
    c = sp._connector_class().create(
        created_state(h, monkeypatch),
        dict(enumerate(h.src_views)),
        done.append,
        slots,
    )
    c._done_ids = done
    c._ready.mark(ready)
    for key in SERVED:
        setattr(c, key, getattr(h.c, key))
    c._ready_event = h.event
    if "mla_landing" in h.req:  # what its write listener does with the request
        c._landing_credits.sync("cpu:1", h.req["mla_landing"])
    h.c._landing_credits = c._landing_credits  # where the decode returns credits
    h.c = c
    return c


def prepare(
    h,
    monkeypatch,
    *,
    child,
    fault=None,
    ready=("xfer-a",),
    keep=16,
    deadline_s=None,
    slots=(),
):
    """A write request for ``_execute_transfer``, in process or in the send
    process's connector; ``go()`` runs it and returns what it did. It has no
    transfer deadline unless ``deadline_s`` (or a deadline ``fault``) gives
    one, so only a test about the deadline depends on the wall clock."""
    h.recv.pool.zero_()  # only what lands is compared
    monkeypatch.setenv("VLLM_PP_LAYER_PARTITION", ",".join(map(str, h.partition)))
    deadline = None if deadline_s is None else time.monotonic() + deadline_s
    h.req.update(src_block_ids=list(SRC), _deadline=deadline)
    prefill = {"block_ids": list(SRC), "slot_index": -1, "swa_block_ids": []}
    # Only a TP-TP stage keeps saved prefills; a PP stage writes from the request.
    saved = {"xfer-a": prefill} if len(h.partition) == 1 else {}
    if child:
        c = as_child(h, monkeypatch, ready, keep, slots)
        c.cache_saved_prefills(saved)
    else:
        c = h.c
        del c._notify_transfer_result  # the protocol fixture's mock
        c._transfer_refcount, c._transfer_refcount_lock = {}, threading.Lock()
        c._completed_prefills = saved
        c._kv_cache_ready_events["xfer-a"] = h.event
    if len(h.partition) > 1:
        c._await_release({"xfer-a": "xfer-a"})  # the save: it holds the source
    done, ready_sink = [], c._send_on_socket

    def send(addr, parts, repeat=1):
        if parts[0] == mc.MSG_WRITE_DONE:
            done.append(msgpack.loads(parts[-1]))
        else:
            ready_sink(addr, parts)

    c._send_on_socket = send
    write = c.transfer_engine.batch_transfer_sync_write
    calls = []

    def faulty(target, srcs, dsts, sizes):
        calls.append(len(srcs))
        if fault == "rdma" and len(calls) == 2:
            return -1
        ret = write(target, srcs, dsts, sizes)
        if fault == "deadline_mid":
            h.req["_deadline"] = time.monotonic() - 1
        return ret

    c.transfer_engine = SimpleNamespace(batch_transfer_sync_write=faulty)
    if fault == "deadline_first":
        h.req["_deadline"] = time.monotonic() - 1

    def go(request=None):
        c._execute_transfer(h.req if request is None else request)
        return trace(h, done)

    return go


def full_transfer(h, monkeypatch, **kwargs):
    return prepare(h, monkeypatch, **kwargs)()


def trace(h, done):
    buffers = [h.recv.pool, *h.dst_views]

    def where(address):
        for i, b in enumerate(buffers):
            if b.data_ptr() <= address < b.data_ptr() + b.numel():
                return i, address - b.data_ptr()
        raise AssertionError(hex(address))

    credits = {
        target: (sorted(t.free), sorted(t.in_flight), sorted(t.quarantined))
        for target, t in h.c._landing_credits._targets.items()
    }
    return {
        "bytes": [b.clone() for b in buffers],
        "writes": [([where(d) for d in dsts], sizes) for _, dsts, sizes in h.writes],
        "ready": list(h.ready),
        "done": list(done),
        "credits": credits,
        "staging_free": list(h.c._kv_staging_slots.free),
    }


def assert_same(child, inproc):
    for got, want in zip(child.pop("bytes"), inproc.pop("bytes"), strict=True):
        assert torch.equal(got, want)
    assert child == inproc


def write_done(pp_rank, success, landed_slots):
    message = {
        "request_id": 21,
        "pp_rank": pp_rank,
        "tp_rank": 0,
        "write_nonce": 3,
        "success": success,
        "landed_slots": landed_slots,
        "prefill_handoff": None,
    }
    if not success:  # every failure here fails before posting a write
        message["started_writes"] = False
    return message


# ---- T1: the send process's connector sends what the stage sends today ----


@pytest.mark.parametrize("stage", STAGES)
@pytest.mark.parametrize("rank", range(4))
@pytest.mark.parametrize("offer", [False, True])
def test_child_sends_the_same_bytes_readys_and_write_done(
    stage, rank, offer, monkeypatch
):
    inproc = full_transfer(Harness(stage, rank, offer=offer), monkeypatch, child=False)
    h = Harness(stage, rank, offer=offer)
    child = full_transfer(h, monkeypatch, child=True)
    h.check(SRC, DST)
    landed = h.req.get("_landed_slots", []) if offer else None
    assert child["done"] == [write_done(stage[0], True, landed)]
    assert bool(child["ready"]) == offer
    assert_same(child, inproc)


@pytest.mark.parametrize("stage", [SINGLE, LAST])
@pytest.mark.parametrize(
    "fault, wrote",
    [
        ("credit_timeout", True),
        ("deadline_first", False),
        ("deadline_mid", True),
        ("rdma", True),
    ],
)
def test_child_fails_as_the_stage_does(stage, fault, wrote, monkeypatch):
    pump = fault != "credit_timeout"
    arms = {}
    for child in (False, True):
        h = Harness(stage, 1, pump=pump)
        arms[child] = full_transfer(h, monkeypatch, child=child, fault=fault)
    inproc, child = arms[False], arms[True]
    assert bool(child["writes"]) == wrote
    if fault == "credit_timeout":
        # Two landing slots never come back; the rest goes straight to the pages.
        assert len(child["ready"]) == 2 and child["done"][0]["success"]
        assert any(len(dsts) > 1 for dsts, _ in child["writes"])
    else:
        assert [d["success"] for d in inproc["done"]] == [False]
    if fault == "rdma":
        assert len(child["writes"]) == 1  # the failed second write moved nothing
        (target,) = child["credits"]
        assert child["credits"][target][2], "the failed slot is quarantined"
    assert_same(child, inproc)


def test_a_transfer_without_a_head_cut_fails_closed_with_no_write(monkeypatch, caplog):
    # Without a cut the stage writes straight from its KV, which the send
    # process registers with no NIC.
    h = Harness(LAST, 1)
    go = prepare(h, monkeypatch, child=True)
    plan = h.c._block_plan(h.req, len(h.req["consumer_base_addrs"]), "uncut")
    monkeypatch.setattr(h.c, "_block_plan", lambda *a: mc._UnitPlan(plan.cmap, None))
    got = go()
    assert "is not from staging" in caplog.text
    assert not got["writes"] and not got["ready"]
    assert got["done"] == [write_done(LAST[0], False, [])]


@pytest.mark.parametrize("child", [False, True])
@pytest.mark.parametrize("rank", [0, 3])
def test_the_last_stage_lands_its_pages_then_writes_its_ring_before_write_done(
    child, rank, monkeypatch
):
    """A DSpark draft ring (a slot region) beside landed PAGEs: the PAGEs land,
    the ring's decode-rank cut goes direct, and only then the write-done."""
    h = Harness(LAST, rank)
    ring = torch.arange(3 * 128).remainder(251).to(torch.uint8)  # 3 slots, TP1
    dst_ring = torch.zeros(5 * 32, dtype=torch.uint8)  # 5 slots, TP4
    # What registration and `_init_transfer_state` set, beside the harness's.
    h.c._fp4_index_layout, h.c._gather_slot = False, None
    h.c._block_regions, h.c._swa_block_regions = [], []
    h.c._has_slot_regions = True
    h.c._slot_regions = [(ring.data_ptr(), 128)]
    h.c._slot_region_consumer_indices = [0]
    h.c._slot_region_tp_segments = [(64, 64)]
    h.c._slot_region_tp_replicated = [False]
    h.req.update(
        has_slot_regions=True,
        src_slot_index=2,
        dst_slot_index=4,
        write_nonce=3,
        consumer_block_base_addrs=h.req.pop("consumer_base_addrs"),
        consumer_slot_base_addrs=[dst_ring.data_ptr()],
        consumer_slot_bps=[32],
    )
    order, page_write = [], h.c.transfer_engine.batch_transfer_sync_write

    def write(target, srcs, dsts, sizes):
        if len(srcs) and ring.data_ptr() <= srcs[0] < ring.data_ptr() + ring.numel():
            order.append("ring")
            for src, dst, n in zip(srcs, dsts, sizes):
                byte_view([dst_ring], dst, n).copy_(byte_view([ring], src, n))
            return 0
        return page_write(target, srcs, dsts, sizes)

    h.c.transfer_engine = SimpleNamespace(batch_transfer_sync_write=write)
    slots = [(ring.data_ptr(), ring.numel(), 128)]
    go = prepare(h, monkeypatch, child=child, slots=slots if child else ())
    inner = h.c._send_on_socket
    h.c._send_on_socket = lambda addr, parts, repeat=1: (
        order.append(parts[0]),
        inner(addr, parts, repeat),
    )
    got = go()
    landed = h.req["_landed_slots"]
    assert landed and got["done"] == [write_done(LAST[0], True, landed)]
    assert order == [mc.MSG_LANDING_READY] * len(landed) + ["ring", mc.MSG_WRITE_DONE]
    assert not h.finished  # the decode settles on the write-done
    h.recv.stage_done(21, LAST[0], 3, True, landed)
    h.pump()
    assert h.finished == [(21, False)]
    h.check(SRC, DST)
    want = ring[2 * 128 :].view(2, 4, 16)[:, rank].reshape(-1)
    assert torch.equal(dst_ring[4 * 32 : 5 * 32], want)
    assert not dst_ring[: 4 * 32].any()


# ---- T2: KV readiness through the stage's READY ----


def test_a_request_before_ready_waits_then_sends(monkeypatch):
    h = Harness(LAST, 2)
    go = prepare(h, monkeypatch, child=True, ready=())
    result = {}
    worker = threading.Thread(target=lambda: result.update(go()))
    worker.start()
    time.sleep(0.3)
    assert worker.is_alive() and not h.writes
    h.c._ready.mark(["xfer-a"])
    worker.join(WAIT_S)
    assert not worker.is_alive()
    assert result["done"] == [write_done(LAST[0], True, h.req["_landed_slots"])]
    h.check(SRC, DST)


@pytest.mark.parametrize("why", ["never", "evicted", "deadline"])
def test_a_request_whose_ready_never_comes_fails_closed_with_no_write(why, monkeypatch):
    # Without a deadline, only the lookup timeout (or the eviction) ends the
    # wait. With one, the wait gets the deadline's time left, not the lookup
    # timeout: what it is handed, not how long it took.
    lookup_s = WAIT_S if why == "deadline" else 0.2
    monkeypatch.setattr(mc, "PREFILL_LOOKUP_TIMEOUT", lookup_s)
    waits, ready_wait = [], sp.ReadyTable.wait

    def wait(table, transfer_id, timeout_s):
        waits.append(timeout_s)
        return ready_wait(table, transfer_id, timeout_s)

    monkeypatch.setattr(sp.ReadyTable, "wait", wait)
    kwargs = {
        "never": {"ready": ()},
        # The newest two READYs stay: this request's was the oldest of three.
        "evicted": {"ready": ("xfer-a", "b", "c"), "keep": 2},
        "deadline": {"ready": (), "deadline_s": 0.2},
    }[why]
    h = Harness(LAST, 0)
    got = full_transfer(h, monkeypatch, child=True, **kwargs)
    assert waits and max(waits) <= 0.2, waits
    assert not got["writes"] and not got["ready"]
    assert got["done"] == [write_done(LAST[0], False, [])]
    assert got["credits"]["cpu:1"][1] == [], "no landing slot taken"


def test_a_duplicate_ready_is_one_entry_and_a_dropped_one_can_return():
    table = sp.ReadyTable(2)
    table.mark(["a"])
    table.mark(["a"])
    assert list(table._ready) == ["a"] and table.wait("a", 0)
    table.mark(["b", "c"])  # the newest two stay
    assert not table.wait("a", 0) and table.wait("b", 0) and table.wait("c", 0)
    table.drop("c")
    assert not table.wait("c", 0)
    table.mark(["c"])
    assert table.wait("c", 0)
    threading.Timer(0.05, table.mark, (["late"],)).start()
    assert table.wait("late", WAIT_S)


def test_the_stage_messages_mark_ready_and_cache_saved_until_stop(monkeypatch):
    c = as_child(Harness(SINGLE, 0), monkeypatch, ready=())
    reader, writer = multiprocessing.Pipe(duplex=False)
    entry = {"block_ids": SRC, "swa_block_ids": [], "slot_index": -1}
    for message in ((sp.SAVED, {"r": entry}), (sp.READY, ["r"]), (sp.STOP, None)):
        writer.send(message)
    writer.send((sp.READY, ["after-stop"]))
    sp._follow_stage(c, reader)
    assert c._completed_prefills["r"] == entry
    assert c._ready.wait("r", 0) and not c._ready.wait("after-stop", 0)
    writer.close()
    sp._follow_stage(c, reader)  # returns at EOF too


def test_the_stage_messages_start_stage_0s_clock_of_a_pp_source():
    c = protocol.producer(pp_rank=0, pp_size=2)[0]
    reader, writer = multiprocessing.Pipe(duplex=False)
    for message in ((sp.AWAITED, {"r": "r"}), (sp.STOP, None)):
        writer.send(message)
    sp._follow_stage(c, reader)
    assert list(c._unpulled.idle_since) == ["r"]
    writer.close()


def test_the_stage_messages_retire_an_aborted_source_after_its_save(monkeypatch):
    """ABORTED follows the SAVED of the same step down the pipe; the send
    process, which caches the save, retires the source and reports it done."""
    c = as_child(Harness(SINGLE, 0), monkeypatch, ready=())
    reader, writer = multiprocessing.Pipe(duplex=False)
    entry = {"block_ids": SRC, "swa_block_ids": [], "slot_index": -1}
    for message in (
        (sp.SAVED, {"r": entry}),
        (sp.ABORTED, ["r", "never-saved"]),
        (sp.STOP, None),
    ):
        writer.send(message)
    sp._follow_stage(c, reader)
    assert "r" not in c._completed_prefills
    assert c._done_ids == ["r"]
    assert "r" in c._unpulled.retired and "never-saved" not in c._unpulled.retired
    writer.close()


# ---- T3: releases ----


def test_all_decode_ranks_releasing_sends_one_done_and_drops_the_ready(monkeypatch):
    c = as_child(Harness(SINGLE, 0), monkeypatch)
    c._await_release({"xfer-a": "xfer-a"})  # stage 0's save
    for _ in range(5):  # four ranks and a duplicate
        c._record_release("xfer-a", 4)
    assert c._done_ids == ["xfer-a"] and not c.done_sending
    assert not c._ready.wait("xfer-a", 0)


@pytest.mark.parametrize("child", [False, True])
def test_a_single_stage_marks_done_once_every_consumer_rank_is_served(
    child, monkeypatch
):
    h = Harness(SINGLE, 0, offer=False)
    go = prepare(h, monkeypatch, child=child)
    for rank in range(4):
        go(dict(h.req, consumer_tp_rank=rank))
    if child:
        assert h.c._done_ids == ["xfer-a"] and not h.c.done_sending
    else:
        assert h.c.done_sending == {"xfer-a"}


def link_to(child, monkeypatch, label="pd-send-pp0"):
    monkeypatch.setattr(sp, "child_main", child)
    return sp.StageLink(SimpleNamespace(label=label))


def test_the_stage_reports_a_done_once_and_stops_its_send_process(
    spawnable, monkeypatch
):
    stage = send_stage()
    stage._send_process = link_to(children.bound_then_done, monkeypatch)
    finished = set()

    def reported():
        nonlocal finished
        finished = stage.get_finished().finished_sending
        return bool(finished)

    wait_until(reported, "the stage's done report")
    assert finished == {"xfer-a"}
    assert not stage.get_finished().finished_sending
    stage.close()
    assert stage._send_process.proc.exitcode == 0


def test_the_stage_takes_unread_prefixes_beside_releases_and_still_dies_on_fatal(
    spawnable, monkeypatch
):
    stage = send_stage()
    stage._send_process = link_to(
        children.bound_then_unread_done_then_fatal, monkeypatch
    )
    try:
        done, unread = set(), {}

        def reported():
            out = stage.get_finished()
            done.update(out.finished_sending)
            unread.update(out.unread_prefix)
            return done and unread

        wait_until(reported, "the stage's done and unread reports")
        assert (done, unread) == ({"xfer-a"}, {"xfer-a": 3})
        stage._send_process.saved({})  # anything the stage hands over
        with pytest.raises(RuntimeError, match="pd-send-pp0 failed: write listener"):
            wait_until(lambda: stage.get_finished() and False, "the stage's error")
    finally:
        stage._send_process.proc.kill()


def test_the_send_process_reports_stage_0s_unread_prefix_once_every_rank_asked(
    monkeypatch,
):
    h = Harness(LAST, 1)
    state = created_state(h, monkeypatch)
    state.update(_free_unread_prefix=True, pp_rank=0)
    done, unread = [], []
    c = sp._connector_class().create(
        state,
        dict(enumerate(h.src_views)),
        done.append,
        unread=lambda *u: unread.append(u),
    )
    c._await_release({"xfer-a": "req-a"})  # the save of its finished prefill
    for rank, computed in ((0, 2), (1, 1)):
        c._note_unread_prefix(
            {
                "request_id": f"d{rank}",
                "transfer_id": "xfer-a",
                "consumer_tp_size": 2,
                "consumer_tp_rank": rank,
                "num_computed_blocks": computed,
                "src_block_skip_factor": 2,
            }
        )
        assert unread == ([] if rank == 0 else [("req-a", 2)])
    with c._completion_lock:
        c._mark_done_sending("req-a")
    assert done == ["req-a"] and unread == [("req-a", 2)]


@pytest.fixture
def pp_head(tmp_path):
    """The PP head's transport and its kv_status address."""
    ctx = zmq.Context()
    kv = f"ipc://{tmp_path}/kv"
    meta = [f"ipc://{tmp_path}/meta{i}" for i in range(2)]
    transport = PPStageTransport(
        0, 2, meta, f"ipc://{tmp_path}/tok", kv_status_addr=kv, ctx=ctx
    )
    yield transport, kv
    transport.close()
    ctx.term()


@pytest.mark.parametrize("head", ["listens", "full", "none"])
def test_stage_0s_releases_go_to_the_pp_head_and_a_refused_one_to_the_stage(
    spawnable, monkeypatch, pp_head, head
):
    """The real `child_main` pushes each unread prefix and release, in order, to
    the PP head's kv_status socket; one the head's pipe refuses, or any without
    a head, reaches the stage instead. A fault still stops the stage."""
    child = children.releasing_to_a_full_head if head == "full" else children.releasing
    monkeypatch.setattr(sp, "child_main", child)
    transport, kv = pp_head
    state = {"_cuda_device": 0, "pp_rank": 0}
    addr = "" if head == "none" else kv
    link = sp.StageLink(
        sp.SendProcessSpec(state, b"", [], "pd-send-pp0", kv_status_addr=addr)
    )
    try:
        link.saved({"xfer-a": 3, "xfer-b": 0})
        pushed, done, unread = [], set(), {}

        def took():
            pushed.extend(transport.recv_kv_status(timeout_ms=10))
            released, prefixes = link.poll_releases_and_unread()
            done.update(released)
            unread.update(prefixes)
            return len(pushed) == 4 or len(done) == 2

        wait_until(took, "the reports")
        if head == "listens":
            assert [(r, o.unread_prefix, o.finished_sending) for r, o in pushed] == [
                (0, {"xfer-a": 3}, set()),
                (0, {}, {"xfer-a"}),
                (0, {"xfer-b": 0}, set()),
                (0, {}, {"xfer-b"}),
            ]
            assert (done, unread) == (set(), {})
        else:
            assert pushed == []
            assert (done, unread) == ({"xfer-a", "xfer-b"}, {"xfer-a": 3, "xfer-b": 0})
        link.saved({})  # ends the listener
        with pytest.raises(RuntimeError, match="pd-send-pp0 failed: write listener"):
            wait_until(
                lambda: link.poll_releases_and_unread() and False, "the child's fault"
            )
    finally:
        link.proc.kill()


def test_a_pushing_send_process_that_dies_still_stops_the_stage(
    spawnable, monkeypatch, pp_head
):
    """Nothing comes over the stage's pipe while the child pushes; its exit is
    still seen at the stage's next poll."""
    monkeypatch.setattr(sp, "child_main", children.releasing)
    transport, kv = pp_head
    state = {"_cuda_device": 0, "pp_rank": 0}
    link = sp.StageLink(
        sp.SendProcessSpec(state, b"", [], "pd-send-pp0", kv_status_addr=kv)
    )
    try:
        link.saved({"xfer-a": 3})
        pushed = []

        def took_both():
            pushed.extend(transport.recv_kv_status(timeout_ms=10))
            return len(pushed) == 2

        wait_until(took_both, "both pushes")
        assert link.poll_releases_and_unread() == (set(), {})
        link.proc.kill()
        link.proc.join(10)
        with pytest.raises(RuntimeError, match=r"pd-send-pp0 exited \(-9\)"):
            link.poll_releases_and_unread()
    finally:
        link.proc.kill()


@pytest.mark.parametrize(
    ("pp_rank", "tp", "pcp", "addr", "pushes"),
    [
        (0, 1, 1, "ipc://kv", True),
        (3, 1, 1, "ipc://kv", False),
        (0, 2, 1, "ipc://kv", False),
        (0, 1, 2, "ipc://kv", False),
        (0, 1, 1, "", False),
    ],
    ids=["stage-0", "stage-3", "tp2", "pcp2", "no-pp-head"],
)
def test_only_a_one_rank_stage_0_pushes_to_the_pp_head(pp_rank, tp, pcp, addr, pushes):
    """Only stage 0 hears releases, and a stage of several ranks reports through
    the head's poll, which takes every rank's answer first."""
    config = SimpleNamespace(
        tensor_parallel_size=tp,
        prefill_context_parallel_size=pcp,
        parallel_config=SimpleNamespace(
            pipeline_parallel_rank=pp_rank, pp_kv_status_addr=addr
        ),
    )
    assert sp.head_push_addr(config) == ("ipc://kv" if pushes else "")


# ---- T4: the pool's views across the process boundary ----


@pytest.fixture
def pool(monkeypatch):
    """4096 bytes, a fake allocation of ``size["bytes"]`` of them, and the HIP
    calls as seen from it."""
    memory = torch.arange(4096, dtype=torch.int64).remainder(251).to(torch.uint8)
    base, size = memory.data_ptr(), {"bytes": 4096}

    def allocation_base(pointer):
        return base if base <= pointer < base + size["bytes"] else pointer

    def handle(allocation):
        assert allocation == base
        return b"h" * 64

    def view_at(address, shape, device):
        raw = (ctypes.c_ubyte * int(torch.Size(shape).numel())).from_address(address)
        return torch.frombuffer(raw, dtype=torch.uint8).view(shape)

    monkeypatch.setattr(hip_ipc, "get_allocation_base", allocation_base)
    monkeypatch.setattr(hip_ipc, "get_ipc_handle", handle)
    monkeypatch.setattr(hip_ipc, "open_ipc_handle", {b"h" * 64: base}.__getitem__)
    monkeypatch.setattr(sp, "_device_view", view_at)
    return memory, size


def test_views_cross_as_offsets_into_one_mapping(pool):
    memory, _ = pool
    views = {
        0: memory[0:1024].view(4, 1, 256),
        1: memory[1024:2048].view(8, 1, 128),
        2: memory[3072:4096].view(2, 1, 512),
    }
    handle, placed = sp.export_views(views)
    assert placed == [
        (0, 0, (4, 1, 256)),
        (1, 1024, (8, 1, 128)),
        (2, 3072, (2, 1, 512)),
    ]
    rebuilt = sp._open_views(
        sp.SendProcessSpec({"_cuda_device": 0}, handle, placed, "pd-send-pp0")
    )
    for region, view in views.items():
        assert rebuilt[region].data_ptr() == view.data_ptr()
        assert rebuilt[region].shape == view.shape
        assert torch.equal(rebuilt[region], view)


@pytest.mark.parametrize("where", ["another allocation", "past its end"])
def test_a_view_outside_the_pool_allocation_is_refused(where, pool):
    memory, size = pool
    if where == "past its end":
        size["bytes"] = 3072  # the last view's tail lies beyond it
        stray = memory[2048:4096].view(4, 1, 512)
    else:
        stray = torch.zeros(512, dtype=torch.uint8).view(1, 1, 512)
    views = {0: memory[0:1024].view(4, 1, 256), 1: stray}
    with pytest.raises(RuntimeError, match="inside one allocation"):
        sp.export_views(views)


def test_slot_regions_in_the_pool_allocation_reuse_its_handle_and_mapping(
    pool, monkeypatch
):
    memory, _ = pool
    base = memory.data_ptr()
    asked, opens = [], []
    get_handle, open_handle = hip_ipc.get_ipc_handle, hip_ipc.open_ipc_handle
    monkeypatch.setattr(
        hip_ipc, "get_ipc_handle", lambda b: asked.append(b) or get_handle(b)
    )
    monkeypatch.setattr(
        hip_ipc, "open_ipc_handle", lambda h: opens.append(h) or open_handle(h)
    )
    handles: dict[int, bytes] = {}
    handle, placed = sp.export_views({0: memory[0:1024].view(4, 1, 256)}, handles)
    regions = [
        SimpleNamespace(base_addr=base + 2048, total_bytes=1024, unit_bytes=256),
        SimpleNamespace(base_addr=base + 3072, total_bytes=512, unit_bytes=128),
    ]
    slots = sp.export_slot_regions(regions, handles)
    assert slots == [(handle, 2048, 1024, 256), (handle, 3072, 512, 128)]
    assert asked == [base]
    spec = sp.SendProcessSpec(
        {"_cuda_device": 0}, handle, placed, "pd-send-pp0", slots, 2
    )
    opened: dict[bytes, int] = {}
    sp._open_views(spec, opened)
    assert sp._open_slot_regions(spec, opened) == [
        (base + 2048, 1024, 256),
        (base + 3072, 512, 128),
    ]
    assert opens == [handle]


def test_a_slot_region_past_its_allocation_is_refused(pool):
    memory, size = pool
    size["bytes"] = 3072
    region = SimpleNamespace(
        base_addr=memory.data_ptr() + 2048, total_bytes=2048, unit_bytes=256
    )
    with pytest.raises(RuntimeError, match="each slot region inside one allocation"):
        sp.export_slot_regions([region])


def test_the_child_hands_the_stage_slot_regions_to_its_connector(pool, monkeypatch):
    """`child_main` maps the stage's slot regions and builds its connector over
    them, with the stage's slot count."""
    import atom.utils

    memory, _ = pool
    base = memory.data_ptr()
    handles: dict[int, bytes] = {}
    handle, placed = sp.export_views({0: memory[0:1024].view(4, 1, 256)}, handles)
    ring = SimpleNamespace(base_addr=base + 2048, total_bytes=1024, unit_bytes=256)
    spec = sp.SendProcessSpec(
        {"_cuda_device": 0, "pp_rank": 3},
        handle,
        placed,
        "pd-send-pp3",
        sp.export_slot_regions([ring], handles),
        4,
    )
    created, reported = [], []

    class Exited(Exception):
        pass

    class Connector:
        @classmethod
        def create(cls, state, views, done, slots=(), num_slots=0, unread=None):
            created.append((sorted(views), slots, num_slots))
            return cls()

        def serve(self):
            raise RuntimeError("stop here")

    def exit_(code):
        raise Exited(code)

    monkeypatch.setattr(atom.utils, "enable_orphan_reaping", lambda: None)
    monkeypatch.setattr(atom.utils, "set_process_title", lambda label: None)
    monkeypatch.setattr(sp.logger, "addFilter", lambda f: None)
    monkeypatch.setattr(torch.cuda, "set_device", lambda device: None)
    monkeypatch.setattr(sp, "_connector_class", lambda: Connector)
    monkeypatch.setattr(sp.os, "_exit", exit_)
    to_stage = SimpleNamespace(send=reported.append)
    with pytest.raises(Exited):
        sp.child_main(spec, None, to_stage)
    assert created == [([0], [(base + 2048, 1024, 256)], 4)]
    assert reported[-1][0] == sp.FATAL


@pytest.mark.parametrize("views", ["one short", "one extra", "renumbered"])
def test_create_refuses_views_but_one_per_block_region(views, monkeypatch):
    h = Harness(LAST, 0)
    given = dict(enumerate(h.src_views))
    n = len(given)
    given = {
        "one short": {i: given[i] for i in range(n - 1)},
        "one extra": {**given, n: given[0]},
        "renumbered": {i + 1: view for i, view in given.items()},
    }[views]
    with pytest.raises(RuntimeError, match="one view per block region"):
        sp._connector_class().create(created_state(h, monkeypatch), given, print)


def test_serve_registers_staging_only_and_warms_each_cut_before_listening(
    monkeypatch,
):
    h = Harness(LAST, 0)
    state = created_state(h, monkeypatch)
    state.update(_kv_staging_reserve=2 * mc.STAGING_SLOT_BYTES, _num_send_workers=2)
    steps, gathers = [], []
    engine = MagicMock()
    engine.initialize.side_effect = lambda *a: steps.append("engine") or 0
    engine.get_rpc_port.return_value = 17002
    engine.batch_register_memory.side_effect = lambda ptrs, sizes: (
        steps.append(("register", ptrs, sizes)) or 0
    )
    monkeypatch.setattr(mc, "TransferEngine", lambda: engine, raising=False)

    def gather(source, index, out, plan):
        steps.append("gather")
        gathers.append((index.data_ptr() % 16 == 0, out.data_ptr() % 16 == 0))

    monkeypatch.setattr(mc, "gather_units", gather)
    monkeypatch.setattr(sp, "_completed_event", lambda device: steps.append("event"))

    def listen(c):
        steps.append("listen")
        c._publish_listener_state()

    monkeypatch.setattr(mc.MooncakeConnector, "_write_listener", listen)
    c = sp._connector_class().create(state, dict(enumerate(h.src_views)), print)
    c.serve()
    assert steps[0] == "engine" and steps[-2:] == ["event", "listen"]
    (_, ptrs, sizes), warm = steps[1], steps[2:-2]
    low = c._kv_staging.data_ptr()
    assert sum(sizes) == c._kv_staging.numel() == 2 * mc.STAGING_SLOT_BYTES
    assert ptrs[0] == low and ptrs[-1] + sizes[-1] == low + sum(sizes)
    cut = [runs for runs in state["_block_head_major_runs"] if runs is not None]
    assert cut and set(warm) == {"gather"}
    tps = [t for t in (2, 4, 8) if 4 % t == 0 or t % 4 == 0]
    assert len(gathers) == len(cut) * len(tps) * 4
    assert set(gathers) == {(True, True), (False, True), (True, False), (False, False)}


def test_serve_registers_and_publishes_the_slot_regions_it_was_handed(monkeypatch):
    """The child's engine registers the ring's slot regions beside its staging,
    and its metadata describes them, slot count included."""
    h = Harness(LAST, 0)
    state = created_state(h, monkeypatch)
    state.update(
        _kv_staging_reserve=mc.STAGING_SLOT_BYTES,
        _num_send_workers=1,
        _has_slot_regions=True,
    )
    ring = (ctypes.c_ubyte * (3 * 256))()
    base = ctypes.addressof(ring)
    registered = []
    engine = MagicMock()
    engine.initialize.return_value = 0
    engine.get_rpc_port.return_value = 17002
    engine.batch_register_memory.side_effect = lambda ptrs, sizes: (
        registered.append((ptrs, sizes)) or 0
    )
    monkeypatch.setattr(mc, "TransferEngine", lambda: engine, raising=False)
    monkeypatch.setattr(mc, "gather_units", lambda *args: None)
    monkeypatch.setattr(sp, "_completed_event", lambda device: None)
    monkeypatch.setattr(
        mc.MooncakeConnector, "_write_listener", lambda c: c._publish_listener_state()
    )
    c = sp._connector_class().create(
        state, dict(enumerate(h.src_views)), print, [(base, 3 * 256, 256)], 3
    )
    c.serve()
    [(ptrs, sizes)] = registered
    in_ring = [(p, n) for p, n in zip(ptrs, sizes) if base <= p < base + 3 * 256]
    assert in_ring and in_ring[0][0] == base and sum(n for _, n in in_ring) == 3 * 256
    meta = c._local_metadata
    assert meta.has_slot_regions and meta.num_slots == 3
    assert (meta.slot_base_addrs, meta.slot_bps) == ([base], [256])


# ---- T5: lifecycle ----


@pytest.mark.parametrize(
    "child, message",
    [
        (children.bound_then_exit, "pd-send-pp0 exited"),
        (children.bound_then_fatal, "pd-send-pp0 failed: write listener exited"),
    ],
)
def test_the_stage_raises_once_its_send_process_dies_or_fails(
    child, message, spawnable, monkeypatch
):
    stage = send_stage()
    stage._send_process = link_to(child, monkeypatch)
    try:
        with pytest.raises(RuntimeError, match=message):
            wait_until(lambda: stage.get_finished() and False, "the stage's error")
    finally:
        stage._send_process.proc.kill()


def test_no_bound_fails_registration_and_kills_the_child(spawnable, monkeypatch):
    monkeypatch.setattr(sp, "BOUND_TIMEOUT_S", 0.5)
    procs, process = [], SPAWN.Process
    monkeypatch.setattr(
        SPAWN, "Process", lambda *a, **k: procs.append(process(*a, **k)) or procs[-1]
    )
    with pytest.raises(RuntimeError, match="did not bind within 0.5s"):
        link_to(children.silent, monkeypatch)
    assert len(procs) == 1 and not procs[0].is_alive()


def test_a_send_process_that_cannot_start_fails_registration(spawnable):
    # The real child_main: on a host without a GPU it fails at set_device.
    spec = sp.SendProcessSpec({"_cuda_device": 0, "pp_rank": 2}, b"", [], "pd-send-pp2")
    with pytest.raises(RuntimeError, match="pd-send-pp2 failed to start"):
        sp.StageLink(spec)


def test_ready_is_relayed_only_after_its_forward_completed(spawnable, monkeypatch):
    link = link_to(children.echo, monkeypatch)
    completed = threading.Event()
    forward = SimpleNamespace(synchronize=lambda: completed.wait(30))
    link.saved({"a": 1})
    link.ready(forward, ["a"])
    link.saved({"b": 2})
    assert link._from_child.recv() == ("echo", (sp.SAVED, {"a": 1}))
    assert not link._from_child.poll(0.3)  # READY waits for the forward
    completed.set()
    assert link._from_child.recv() == ("echo", (sp.READY, ["a"]))
    assert link._from_child.recv() == ("echo", (sp.SAVED, {"b": 2}))
    link.close()
    assert link._from_child.recv() == ("echo", (sp.STOP, None))
    assert link.proc.exitcode == 0


def test_the_send_process_dies_with_its_stage(spawnable, monkeypatch, tmp_path):
    marker = tmp_path / "child-pid"
    monkeypatch.setenv(children.MARKER, str(marker))
    spec = sp.SendProcessSpec({"_cuda_device": 0, "pp_rank": 1}, b"", [], "pd-send-pp1")
    stage = SPAWN.Process(target=children.stage_with_blocked_child, args=(spec,))
    stage.start()
    try:
        deadline = time.monotonic() + 300  # two cold imports on a loaded host
        while not (marker.exists() and marker.read_text()):
            assert time.monotonic() < deadline, "the send process never started"
            time.sleep(0.05)
        child = psutil.Process(int(marker.read_text()))
        assert child.ppid() == stage.pid
        os.kill(stage.pid, signal.SIGKILL)  # no close() and no atexit: PDEATHSIG
        stage.join(WAIT_S)
        deadline = time.monotonic() + WAIT_S
        while not gone(child):
            if time.monotonic() > deadline:
                child.kill()
                pytest.fail("the send process outlived its stage")
            time.sleep(0.05)
    finally:
        if stage.is_alive():
            stage.kill()


def gone(process):
    try:
        return process.status() == psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:
        return True


# ---- the gate and the stage's hooks ----


def test_the_flag_is_off_unless_set_and_refused_where_it_cannot_serve(monkeypatch):
    monkeypatch.setenv("ATOM_PD_MINIMAX_LANDING", "1")
    assert not sp.send_process_enabled(minimax_config())
    base = KVConnectorFactory.kv_budget_reserve_bytes(minimax_config())
    assert base == staging_reserve_bytes(minimax_config()) > 0
    monkeypatch.setenv("ATOM_PD_SEND_PROCESS", "1")
    assert sp.send_process_enabled(minimax_config())
    reserve = KVConnectorFactory.kv_budget_reserve_bytes(minimax_config())
    assert reserve == base + sp.SEND_PROCESS_RESERVE_BYTES
    assert not sp.send_process_enabled(minimax_config(role="kv_consumer"))
    with pytest.raises(RuntimeError, match="without chunked transfer only"):
        sp.send_process_enabled(minimax_config(chunked=True))
    monkeypatch.setenv("ATOM_PD_EARLY_HANDOFF", "1")
    with pytest.raises(RuntimeError, match="without chunked transfer only"):
        sp.send_process_enabled(minimax_config())
    monkeypatch.setenv("ATOM_PD_EARLY_HANDOFF", "0")
    monkeypatch.setenv("ATOM_PD_MINIMAX_LANDING", "0")
    with pytest.raises(RuntimeError, match="MiniMax page-staging"):
        sp.send_process_enabled(minimax_config())


def test_a_send_process_stage_starts_no_engine_and_no_send_workers(monkeypatch):
    stage, engines = stage_connector(monkeypatch, send_process=False)
    assert len(engines) == 1 and stage._send_executor is not None
    assert type(stage) is mc.MooncakeConnector
    stage, engines = stage_connector(monkeypatch, send_process=True)
    assert type(stage) is sp.stage_class() and not engines
    assert stage.transfer_engine is None and stage._send_executor is None
    with pytest.raises(RuntimeError, match="no matched rails"):
        stage_connector(monkeypatch, send_process=True, rails="ionic_0,ionic_1")


def test_the_stage_hands_ready_saved_and_close_to_its_link(monkeypatch):
    stage = send_stage()
    stage._completed_prefills = {}
    link = stage._send_process = MagicMock()
    event, stream = MagicMock(), object()
    monkeypatch.setattr(mc.torch.cuda, "Event", lambda blocking: blocking and event)
    monkeypatch.setattr(mc.torch.cuda, "current_stream", lambda device: stream)
    stage.record_kv_cache_ready([5, 6])
    stage.record_kv_cache_ready([])
    event.record.assert_called_once_with(stream)
    link.ready.assert_called_once_with(event, [5, 6])
    meta = protocol.ConnectorMetadata()
    meta.add_new_req_to_save(9, [4, 5], {"transfer_id": "xfer-b"})
    stage.start_load_kv(meta)
    link.saved.assert_called_once_with(
        {9: {"block_ids": [4, 5], "swa_block_ids": [], "slot_index": -1}}
    )
    assert 9 not in stage._completed_prefills
    # An advertised abort goes to the send process too, behind that save.
    link.reset_mock()
    meta = protocol.ConnectorMetadata()
    meta.add_new_req_to_save(10, [6], {"transfer_id": "xfer-c"})
    meta.reqs_not_processed = {10}
    stage.start_load_kv(meta)
    assert [name for name, _, _ in link.method_calls] == ["saved", "aborted"]
    link.aborted.assert_called_once_with({10})
    stage.close()
    link.close.assert_called_once_with()


@pytest.mark.parametrize("pp_rank", [0, 1, 3])
@pytest.mark.parametrize("send_process", [False, True])
def test_a_pp_stage_keeps_no_saved_prefill(send_process, pp_rank):
    # A PP stage's writes take blocks and slot from the consumer and can finish
    # before its own save comes; a kept save would then outlive its transfer.
    stage = protocol.producer(pp_rank=pp_rank, pp_size=4)[0]
    stage._completed_prefills = {}
    if send_process:
        stage.__class__ = sp.stage_class()
        stage._send_process = MagicMock()
    meta = protocol.ConnectorMetadata()
    meta.add_new_req_to_save(9, [4, 5], {"transfer_id": "xfer-b"})
    stage.start_load_kv(meta)
    assert stage._completed_prefills == {}
    if send_process:
        stage._send_process.saved.assert_not_called()
        # Every stage's send process hears the save: each holds the source from
        # then on, and stage 0's also keeps the clock.
        assert [c.args[0] for c in stage._send_process.awaited.call_args_list] == (
            [{"xfer-b": 9}]
        )
    else:
        # Keyed by the source's transfer id; every stage holds it.
        assert list(stage._unpulled.idle_since) == (["xfer-b"] if pp_rank == 0 else [])
        assert stage._unpulled.owner == {"xfer-b": 9}


@pytest.mark.parametrize(
    "extra", [None, "ring", "slot staging", "window", "index", "host"]
)
def test_registration_sends_staged_pages_only(extra, monkeypatch):
    stage = send_stage()
    started = []
    monkeypatch.setattr(
        sp, "start", lambda c, views, *slots: started.append((views, slots)) or "link"
    )
    view = SimpleNamespace(
        is_cuda=extra != "host", dtype=torch.uint8, is_contiguous=lambda: True
    )
    tt = SimpleNamespace(
        block_tensor_views=[view, view],
        block_regions=["r0", "r1"],
        swa_block_regions=["w"] if extra == "window" else [],
        index_staging_region="i" if extra == "index" else None,
        staging_region="s" if extra == "slot staging" else None,
        slot_regions=["ring"] if extra == "ring" else [],
        num_slots=3,
    )
    stage._has_slot_regions = extra in ("ring", "slot staging")
    if extra in (None, "ring"):
        stage._register_and_serve(tt)
        views, slots = started[0]
        assert stage._send_process == "link" and list(views) == [0, 1]
        assert slots == (tt.slot_regions, 3)
    else:
        with pytest.raises(RuntimeError, match="staged PAGE regions and slot"):
            stage._register_and_serve(tt)


def test_registration_hands_the_pool_to_the_send_process_and_registers_nothing(
    monkeypatch,
):
    stage, _ = stage_connector(monkeypatch, send_process=True)
    stage.transfer_engine = MagicMock()  # where a NIC registration would land
    started = []
    monkeypatch.setattr(
        sp, "start", lambda c, views, *slots: started.append((c, views)) or "link"
    )
    view = SimpleNamespace(is_cuda=True, dtype=torch.uint8, is_contiguous=lambda: True)
    pages = (ctypes.c_ubyte * 48)()
    region = KVTransferRegion(ctypes.addressof(pages), len(pages), 4)
    transfer = KVTransferTensors(
        pages=[PageRegion(region, view=view)], slot_regions=[], swa_block_regions=[]
    )
    transfer.set_block_count(12)
    stage.register_kv_caches({"layer": KVCacheTensor(0)}, transfer_tensors=transfer)
    assert started == [(stage, {0: view})] and stage._send_process == "link"
    stage.transfer_engine.batch_register_memory.assert_not_called()
    stage.transfer_engine.register_memory.assert_not_called()


# ---- T6: a send process as start, create and serve build it ----

FIRST = STAGES[1]  # stage 0 of PP4, which the decode ranks release to


def test_a_created_send_process_sends_and_releases_over_its_listener(monkeypatch):
    h = Harness(FIRST, 1)
    state = created_state(h, monkeypatch)
    sources, sent = [], []

    def write(target, srcs, dsts, sizes):
        sent.append(len(srcs))
        for src, dst, n in zip(srcs, dsts, sizes):
            byte_view([h.recv.pool, *h.dst_views], dst, n).copy_(
                byte_view(sources, src, n)
            )
        return 0

    engine = MagicMock()
    engine.initialize.return_value = engine.batch_register_memory.return_value = 0
    engine.get_rpc_port.return_value = 17002
    engine.batch_transfer_sync_write.side_effect = write
    monkeypatch.setattr(mc, "TransferEngine", lambda: engine, raising=False)
    monkeypatch.setattr(mc.torch.cuda, "set_device", lambda device: None)
    monkeypatch.setattr(sp, "_completed_event", lambda device: h.event)
    released, write_dones, to_decode = [], [], h.c._send_on_socket
    c = sp._connector_class().create(
        state, dict(enumerate(h.src_views)), released.append
    )
    c._send_worker_stream = lambda: h.stream  # the GPU's streams, on CPU
    # A PP stage reaches the other stages' listeners from these (`_stage_listener_path`).
    assert (c.dp_size, c.base_handshake_port) == (
        state["dp_size"],
        state["base_handshake_port"],
    )

    to_stages = []

    def notify(addr, parts, repeat=1):
        if parts[0] == mc.MSG_WRITE_DONE:
            write_dones.append(msgpack.loads(parts[-1]))
        elif parts[0] == mc.MSG_RETIRE_SOURCE:
            to_stages.append((addr, msgpack.loads(parts[1])))
        else:
            to_decode(addr, parts)

    c._send_on_socket = notify
    h.c._landing_credits = c._landing_credits  # where the decode returns credits
    c.serve()  # its listener has no stop: a daemon thread, it ends with pytest
    sources.append(c._kv_staging)  # the only memory its engine registered
    reader, writer = multiprocessing.Pipe(duplex=False)
    for message in (
        (sp.AWAITED, {"xfer-a": "xfer-a"}),
        (sp.READY, ["xfer-a"]),
        (sp.STOP, None),
    ):
        writer.send(message)
    sp._follow_stage(c, reader)
    monkeypatch.setenv("VLLM_PP_LAYER_PARTITION", ",".join(map(str, h.partition)))
    release = msgpack.dumps({"transfer_id": "xfer-a", "consumer_tp_size": 4})
    context = zmq.Context()
    decode = context.socket(zmq.DEALER)
    decode.setsockopt(zmq.LINGER, 0)
    decode.setsockopt(zmq.RCVTIMEO, 30_000)
    decode.connect(f"tcp://127.0.0.1:{state['_side_channel_port']}")
    try:
        request = dict(h.req, src_block_ids=list(SRC))
        decode.send_multipart([mc.MSG_WRITE_REQUEST, msgpack.dumps(request)])
        wait_until(lambda: write_dones, "the write-done")
        landed = write_dones[0]["landed_slots"]
        assert landed and write_dones == [write_done(FIRST[0], True, landed)]
        assert sent
        h.check(SRC, DST)
        assert not released, "stage 0 frees its pages on release only"
        for _ in range(5):  # four decode ranks and a duplicate
            decode.send_multipart([mc.MSG_RELEASE, release])
        decode.send_multipart([mc.MSG_GET_META])  # answered after the releases
        meta = msgspec.msgpack.decode(
            decode.recv_multipart()[-1], type=mc.MooncakeAgentMetadata
        )
    finally:
        decode.close()
        context.term()
        c._send_executor.shutdown()
    assert released == ["xfer-a"]
    assert not c._ready.wait("xfer-a", 0)
    # Stage 0 tells each later stage, once, that decode released the source.
    assert [data for _, data in to_stages] == [
        {"transfer_id": "xfer-a", "answer": False}
    ] * (len(h.partition) - 1)
    assert meta.engine_id == f"{state['local_ip']}:17002"
    assert meta.kv_caches_base_addr == [v.data_ptr() for v in h.src_views]


def test_stage_before_registration_has_nothing_to_send():
    """Warmup forwards reach the connector before register_kv_caches starts the
    send process (the KV pool's provider creates it early): a no-op, not an error."""
    stage = send_stage()
    assert stage._send_process is None
    stage.record_kv_cache_ready(["warmup-0"])
