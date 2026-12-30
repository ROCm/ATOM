# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Superseded SWA tail reclaim: non-force removal retries (13 s, at most two),
revive safety (a key stored or loaded again while its batch is out is never
sent to `remove_many`), wider tail windows, and the lease budget."""

from __future__ import annotations

from collections import Counter
from concurrent.futures import Future
from types import SimpleNamespace as SN

import pytest

from atom.kv_transfer.disaggregation.types import StateStoreOperationId
from atom.kv_transfer.offload import muse_swa as mswa
from atom.kv_transfer.offload.kv_store.keys import (
    DIGEST_BYTES,
)
from atom.kv_transfer.offload.mooncake_store import state_tier as store_k3

NS, CHUNK = "atomkv1-tail-reclaim", 256
LEASE, NOT_FOUND = (
    store_k3.store_client.OBJECT_HAS_LEASE,
    store_k3.store_client.OBJECT_NOT_FOUND,
)


class Executor:
    def __init__(self, name, pending=False):
        self.pending, self.submitted = pending, []

    def submit(self, fn, *args):
        future = Future()
        if self.pending:
            self.submitted.append((future, fn, args))
            return future
        try:
            future.set_result(fn(*args))
        except (RuntimeError, ValueError, TypeError, KeyError, OSError) as exc:
            future.set_exception(exc)
        return future

    shutdown = lambda self: None


class TailClient:
    def __init__(self, codes=()):
        self.codes, self.calls = list(codes), []

    def remove_many(self, keys, *, force=False):
        self.calls.append((list(keys), bool(force)))
        code = self.codes.pop(0) if self.codes else 0
        return list(code) if isinstance(code, (list, tuple)) else [code for _ in keys]


def _clock_worker(monkeypatch, clock, client, executor=Executor):
    w = object.__new__(mswa.MuseSwaMooncakeConnector)
    w._client, w._namespace, w._rank, w._world = client, NS, 0, 2
    w._swa_pages_per_object, w._swa_stats = 1, Counter()
    w._swa_log_stats = lambda: None
    monkeypatch.setattr(mswa, "DaemonExecutor", executor)
    w._tail_removals = mswa.DeferredRemover(
        w._swa_remove_tail_batch,
        executor=lambda: mswa.DaemonExecutor("swa-tail-remove"),
        on_done=w._note_swa_tail_removes,
        warn_failed="[SWA-HYBRID] tail removal failed",
        warn_no_thread="[SWA-HYBRID] no tail-remove thread",
        clock=lambda: clock[0],
    )
    return w, w._tail_removals


def _meta(digest, pages=32):
    meta = mswa.MuseSwaOffloadMetadata()
    meta.swa_tail_removes = [(digest, pages)]
    return meta


class CountingCkpt:
    def __init__(self, ready=()):
        self.ready, self.leased, self.ops = set(ready), [], 0

    fate = lambda self, h: "ready" if h in self.ready else "none"

    def lease_source(self, h):
        self.ops += 1
        self.leased.append(h)
        return StateStoreOperationId(h, self.ops), tuple(range(1, 33))


def test_tail_refusal_retries_13s_twice_then_gives_up(monkeypatch):
    clock = [1000.0]
    client = TailClient([LEASE, LEASE, LEASE, LEASE])
    w, rem = _clock_worker(monkeypatch, clock, client)
    d, st = b"\x11" * DIGEST_BYTES, w._swa_stats
    w._queue_swa_tail_removes(_meta(d))
    assert [c[1] for c in client.calls] == [False]
    assert client.calls[0][0] == mswa.tail_keys(NS, 0, 2, d, 32)
    assert (st["tail_remove_refused"], st["tail_remove_retried"]) == (1, 1)
    assert 12.0 <= rem.retry[d][1] - clock[0] <= 15.0
    clock[0] = rem.retry[d][1] - 0.001
    w._queue_swa_tail_removes(mswa.MuseSwaOffloadMetadata())
    assert len(client.calls) == 1
    for refused in (2, 3):
        clock[0] = rem.retry[d][1]
        w._queue_swa_tail_removes(mswa.MuseSwaOffloadMetadata())
        assert (len(client.calls), st["tail_remove_refused"]) == (refused, refused)
    assert st["tail_remove_retried"] == 2 and not (d in rem.retry or d in rem.attempts)
    clock[0] += 100 * rem.retry_s
    w._queue_swa_tail_removes(mswa.MuseSwaOffloadMetadata())
    assert len(client.calls) == 3

    clock2, ok_client = [2000.0], TailClient([LEASE, [0, NOT_FOUND]])
    w2, rem2 = _clock_worker(monkeypatch, clock2, ok_client)
    w2._queue_swa_tail_removes(_meta(d, pages=2))
    clock2[0] = rem2.retry[d][1]
    w2._queue_swa_tail_removes(mswa.MuseSwaOffloadMetadata())
    assert len(ok_client.calls) == 2 and w2._swa_stats["tail_reclaimed"] == 1
    assert all(force is False for _keys, force in ok_client.calls)


def test_cancel_of_a_key_the_remover_does_not_hold_bumps_nothing():
    rem = mswa.DeferredRemover(
        lambda batch: [],
        executor=lambda: Executor("swa-tail-remove"),
        on_done=lambda future: None,
        warn_failed="",
        warn_no_thread="",
    )
    rem.submit(cancels=[b"\x01" * DIGEST_BYTES])
    assert not rem.live_gen


def test_stop_client_users_waits_for_an_in_flight_tail_batch(monkeypatch):
    clock = [1000.0]
    w, rem = _clock_worker(monkeypatch, clock, TailClient([0]))
    w._swa_tail_ex = SN(shutdown=lambda wait=True: None)
    w._taint_marker = None
    rem.executor = Executor("swa-tail-remove", pending=True)
    w._queue_swa_tail_removes(_meta(b"\x12" * DIGEST_BYTES))
    assert w._stop_client_users() is False
    future, fn, args = rem.executor.submitted.pop()
    future.set_result(fn(*args))
    w._note_swa_tail_removes(future)
    assert w._stop_client_users() is True


@pytest.mark.parametrize("cancel", ["store", "save_request", "load_request", "forget"])
def test_tail_retry_cancelled_by_revive_during_delay(monkeypatch, cancel):
    clock = [1000.0]
    client = TailClient([LEASE, 0])
    w, rem = _clock_worker(monkeypatch, clock, client)
    d = b"\x33" * DIGEST_BYTES
    w._queue_swa_tail_removes(_meta(d))
    assert d in rem.retry
    if cancel == "store":
        meta = mswa.MuseSwaOffloadMetadata()
        meta.swa_tail_stores = [
            mswa.SwaTailStore(StateStoreOperationId(1, 1), d, 256, tuple(range(1, 33)))
        ]
        w._queue_swa_tail_removes(meta)
    elif cancel == "save_request":
        meta = mswa.MuseSwaOffloadMetadata()
        meta.requests = [mswa.SwaReqMeta(1, [], [], swa_save=SN(digest=d))]
        w._queue_swa_tail_removes(meta)
    elif cancel == "load_request":
        meta = mswa.MuseSwaOffloadMetadata()
        meta.requests = [mswa.SwaReqMeta(1, [], [], swa_load=SN(digest=d))]
        w._queue_swa_tail_removes(meta)
    else:
        w._forget_queued_tail_remove((d,))
    assert d not in rem.retry and d not in rem.attempts
    clock[0] += 10 * rem.retry_s
    w._queue_swa_tail_removes(mswa.MuseSwaOffloadMetadata())
    assert len(client.calls) == 1


def test_tail_inflight_refusal_does_not_requeue_revived_tail(monkeypatch):
    clock = [1000.0]
    w, rem = _clock_worker(monkeypatch, clock, TailClient([LEASE, 0]))
    rem.executor = Executor("swa-tail-remove", pending=True)
    d = b"\x44" * DIGEST_BYTES
    w._queue_swa_tail_removes(_meta(d))
    [(future, fn, args)] = rem.executor.submitted
    w._forget_queued_tail_remove((d,))
    future.set_result(fn(*args))
    w._note_swa_tail_removes(future)
    assert d not in rem.retry and w._swa_stats["tail_remove_retried"] == 0


def test_an_in_flight_batch_skips_a_revived_tail(monkeypatch):
    """send -> tail stored again (cancel) -> the batch reaches the Store:
    the revived tail is dropped under the lock and never sent to remove_many."""
    clock = [1000.0]
    client = TailClient([0])
    w, rem = _clock_worker(monkeypatch, clock, client)
    rem.executor = Executor("swa-tail-remove", pending=True)
    d1, d2 = b"\x55" * DIGEST_BYTES, b"\x66" * DIGEST_BYTES
    meta = mswa.MuseSwaOffloadMetadata()
    meta.swa_tail_removes = [(d1, 32), (d2, 32)]
    w._queue_swa_tail_removes(meta)
    [(future, fn, args)] = rem.executor.submitted
    w._forget_queued_tail_remove((d1,))
    future.set_result(fn(*args))
    w._note_swa_tail_removes(future)
    assert len(client.calls) == 1
    assert client.calls[0][0] == mswa.tail_keys(NS, 0, 2, d2, 32)
    assert w._swa_stats["tail_reclaimed"] == 1


def test_an_in_flight_batch_with_every_tail_revived_sends_nothing(monkeypatch):
    clock = [1000.0]
    client = TailClient([0])
    w, rem = _clock_worker(monkeypatch, clock, client)
    rem.executor = Executor("swa-tail-remove", pending=True)
    d = b"\x77" * DIGEST_BYTES
    w._queue_swa_tail_removes(_meta(d))
    [(future, fn, args)] = rem.executor.submitted
    w._forget_queued_tail_remove((d,))
    future.set_result(fn(*args))
    w._note_swa_tail_removes(future)
    assert client.calls == []
    assert w._swa_stats["tail_reclaimed"] == 0
    assert not rem.retry and not rem.attempts


def test_tail_inflight_window_is_widened():
    assert mswa._TAIL_INFLIGHT_MAX == 64


def test_lease_tail_images_leases_64_and_defers_rest():
    total = 70
    ckpt = CountingCkpt(ready=range(1, total + 1))
    s = object.__new__(mswa.MuseSwaScheduler)
    s._swa_wants, s._swa_tail_ops = {}, {}
    s._swa_stuck, s._swa_removed_parents, s._swa_inflight = frozenset(), {}, set()
    s.swa_stats, s._block_manager = Counter(), SN(swa_checkpoints=ckpt)
    now = mswa.time.monotonic()
    for h in range(1, total + 1):
        s._swa_wants[h] = mswa._TailWant(
            h.to_bytes(DIGEST_BYTES, "big"), 2 * CHUNK, now
        )
    meta = mswa.MuseSwaOffloadMetadata()
    s._lease_tail_images(meta)
    assert len(meta.swa_tail_stores) == len(s._swa_tail_ops) == len(ckpt.leased) == 64
    assert (s.swa_stats["img_peak_leases"], s.swa_stats["img_deferred"]) == (64, 1)
    assert len(s._swa_wants) == total - 64
    s._swa_tail_ops.clear()
    meta2 = mswa.MuseSwaOffloadMetadata()
    s._lease_tail_images(meta2)
    assert len(meta2.swa_tail_stores) == total - 64 and not s._swa_wants
