# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2024-2026 ATOM Project Contributors

"""LMCache MP lookup driver, transfer thread and same-step saves."""

from __future__ import annotations

import os
import sys
import threading
import time
from types import SimpleNamespace
from typing import ClassVar

import pytest
from test_lmcache_mp import (  # noqa: F401
    _config,
    _install_salt_adapters,
    _SaltKey,
    _WorkerAdapter,
    _WorkerFuture,
    fake_lmcache_modules,
)
from test_lmcache_mp_async_lookup import CHUNK, _Adapter, _Client
from wait_helpers import WAIT_S, wait_until

from atom.kv_transfer.offload.chunked_scheduler import ChunkedOffloadSchedulerBase
from atom.kv_transfer.offload.metadata import (
    LMCacheOffloadMetadata,
    SaveSpec,
)
from atom.kv_transfer.offload.mp import lookup as mp_lookup
from atom.kv_transfer.offload.mp import lookup_driver, transfer_thread
from atom.kv_transfer.offload.mp import scheduler as mp_scheduler
from atom.kv_transfer.offload.mp import worker as mp_worker
from atom.kv_transfer.offload.mp.lookup_driver import _LockedAdapter
from atom.model_engine.sequence import SequenceStatus
from tests.lmcache_mp_support import bare_mp_scheduler, worker_request
from tests.lmcache_mp_support import shipped_tokens as _shipped_tokens


def _driven_client(adapter, window=4):
    lock = threading.RLock()
    client = mp_lookup._MPLookupClient(
        _LockedAdapter(adapter, lock),
        config=_config(),
        timeout=5.0,
        poll_interval=0.01,
        lock=lock,
        driver_window=window,
    )
    return client


class _PerRequestClient(_Client):
    """Acks every lookup at once; its status answers when released."""

    def __init__(self, chunks):
        super().__init__(chunks)
        self.ready = threading.Event()
        self.ready.set()

    def query_prefetch_status(self, request_id):
        self.status_queries.append(request_id)
        return _StatusInFlight(self.ready, self.chunks)


class _StatusInFlight:
    """A status query in flight until `ready` is set, then answered: the
    same future completes, as the server's does."""

    def __init__(self, ready: threading.Event, chunks: int):
        self._ready = ready
        self._chunks = chunks

    def query(self):
        return self._ready.is_set()

    def result(self, timeout=None):
        assert self._ready.is_set(), "result() of a status still in flight"
        return self._chunks


# ── lookup driver ────────────────────────────────────────────────────────


def test_driver_sends_and_answers_an_offered_lookup_without_a_pump():
    fake = _PerRequestClient(chunks=2)
    adapter = _Adapter(fake)
    client = _driven_client(adapter)
    try:
        assert client.offer("req", lambda: list(range(10)))
        # Nobody pumps: the driver sends it and chains the status query.
        wait_until(lambda: "req" in client._async_hits, "the answer to req")
        assert len(fake.lookups) == 1
        assert client.driver_stats["sent"] == 1
        # Admission consumes it with no second round trip.
        assert client.lookup(list(range(10)), "req") == 2 * CHUNK
        assert len(fake.lookups) == 1
    finally:
        client.close()


@pytest.mark.parametrize("salt", ["11", ""])
def test_offered_and_submitted_lookups_key_under_the_prompts_salt(monkeypatch, salt):
    class AtomMPSchedulerAdapter(_Adapter):
        def __init__(self, **_kwargs):
            super().__init__(_PerRequestClient(chunks=1))

        def _create_key(self, token_ids, start, end, request_id, worker_id):
            return _SaltKey(request_id)

    _install_salt_adapters(monkeypatch, scheduler_base=AtomMPSchedulerAdapter)
    adapter = mp_scheduler._make_scheduler_adapter(_config())
    client = _driven_client(adapter)
    configs = {"request_configs": {"lmcache.tag.cache_salt": salt}} if salt else {}
    try:
        assert client.offer("offered", lambda: list(range(8)), **configs)
        assert client.submit(list(range(8)), "submitted", **configs)
        wait_until(lambda: len(adapter._client.lookups) == 2, "both lookups")
    finally:
        client.close()
    assert [key.cache_salt for key, _ in adapter._client.lookups] == [salt, salt]


def test_driver_keeps_answered_plus_in_flight_lookups_within_the_window(
    monkeypatch,
):
    # Only a wake-up can move an idle driver within the waits below.
    monkeypatch.setattr(lookup_driver, "_DRIVER_IDLE_S", 10 * WAIT_S)
    fake = _PerRequestClient(chunks=1)
    adapter = _Adapter(fake)
    client = _driven_client(adapter, window=2)
    try:
        for i in range(5):
            client.offer(f"r{i}", lambda i=i: list(range(8 + i)))
        wait_until(lambda: len(client._async_hits) == 2, "two answers")
        time.sleep(0.02)
        assert len(fake.lookups) == 2  # held: answered ones keep read locks
        assert list(client._offered) == ["r2", "r3", "r4"]
        # Consuming one frees a slot for the next arrival, in order, at once
        # rather than after the driver's idle wake.
        assert client.lookup(list(range(8)), "r0") == CHUNK
        wait_until(lambda: "r2" in client._async_hits, "r2 once r0 is consumed")
        assert len(fake.lookups) == 3
        # So does discarding an answered one.
        client.discard("r1")
        wait_until(lambda: "r3" in client._async_hits, "r3 once r1 is discarded")
        assert len(fake.lookups) == 4
    finally:
        client.close()


def test_a_failed_lookup_wakes_the_driver_for_pending_offers():
    class _FailingStatus(_Client):
        def query_prefetch_status(self, request_id):
            raise RuntimeError("status query failed")

    adapter = _Adapter(_FailingStatus(1))
    client = _driven_client(adapter, window=1)
    # Stop the thread so the only wake-up is the one under test.
    client._driver.stop()
    woken = []
    client._driver.notify = lambda: woken.append(True)
    try:
        assert client.submit(list(range(8)), "bad")  # scheduler-side prefetch
        with client._lock:
            client._offered["next"] = lambda: list(range(8))
        with pytest.raises(RuntimeError, match="status query failed"):
            client.lookup(list(range(8)), "bad")
        assert "bad" not in client._async
        assert woken
    finally:
        client.close()


def test_driver_skips_a_request_that_stopped_waiting_and_discard_drops_offers():
    fake = _PerRequestClient(chunks=1)
    adapter = _Adapter(fake)
    client = _driven_client(adapter, window=1)
    try:
        client.offer("held", lambda: list(range(8)))
        wait_until(lambda: "held" in client._async_hits, "the answer to held")
        client.offer("gone", lambda: None)  # admitted or aborted meanwhile
        client.offer("dropped", lambda: list(range(8)))
        client.discard("dropped")
        client.discard("held")  # answered: its locks are released now
        wait_until(lambda: not client._offered, "the driver to take every offer")
        time.sleep(0.02)
        assert len(fake.lookups) == 1
        assert adapter.freed and adapter.freed[0]["end"] == CHUNK
    finally:
        client.close()


def test_driver_releases_an_answer_left_unconsumed_and_asks_again(monkeypatch):
    fake = _PerRequestClient(chunks=1)
    adapter = _Adapter(fake)
    client = _driven_client(adapter)
    try:
        client.offer("req", lambda: list(range(8)))
        wait_until(lambda: "req" in client._async_hits, "the answer to req")
        with client._lock:
            client._answered_at["req"] -= client._max_unconsumed_hold_s + 1
        client._driver.notify()
        wait_until(
            lambda: client.driver_stats["stale_released"] == 1,
            "the stale answer's release",
        )
        assert adapter.freed[0]["end"] == CHUNK
        wait_until(lambda: len(fake.lookups) == 2, "req's second lookup")
        wait_until(lambda: "req" in client._async_hits, "req's fresh answer")
        # The fresh answer is not a detached lookup's: no save floor report.
        assert client.pop_discarded_hits() == {}
    finally:
        client.close()


def test_unconsumed_hold_follows_the_configured_read_ttl():
    adapter = _Adapter(_PerRequestClient(chunks=1))
    client = mp_lookup._MPLookupClient(
        adapter, config=_config(), timeout=5.0, poll_interval=0.01, read_ttl_s=900.0
    )
    try:
        assert client._max_unconsumed_hold_s == pytest.approx(360.0)
    finally:
        client.close()
    for bad in (0.0, -1.0, float("inf")):
        with pytest.raises(ValueError, match="read_ttl_seconds"):
            mp_lookup._MPLookupClient(
                adapter,
                config=_config(),
                timeout=5.0,
                poll_interval=0.01,
                read_ttl_s=bad,
            )


def test_offer_is_a_noop_without_a_driver():
    client = mp_lookup._MPLookupClient(
        _Adapter(_Client(1)), config=_config(), timeout=1.0, poll_interval=0.01
    )
    assert not client.driving
    assert not client.offer("req", lambda: list(range(8)))


def test_scheduler_offers_only_waiting_requests_to_the_driver():
    adapter = _Adapter(_PerRequestClient(chunks=1))
    client = _driven_client(adapter)
    sched = bare_mp_scheduler()
    sched._mp_adapter = adapter
    ChunkedOffloadSchedulerBase.__init__(
        sched, _config(), chunk_size=CHUNK, lookup_client=client
    )
    try:
        waiting = SimpleNamespace(
            id=1,
            num_prompt_tokens=8,
            token_ids=list(range(8)),
            status=SequenceStatus.WAITING,
        )
        running = SimpleNamespace(
            id=2,
            num_prompt_tokens=8,
            token_ids=list(range(8)),
            status=SequenceStatus.RUNNING,
        )
        sched.offer_lookups([waiting, running])
        wait_until(lambda: "1" in client._async_hits, "the waiting request's answer")
        time.sleep(0.02)
        assert [key[1] for key, _ in adapter._client.lookups] == [
            mp_lookup._mp_session_id(client._config, "1")
        ]
    finally:
        client.close()


# ── producer fences and the transfer thread ─────────────────────────────


@pytest.fixture(autouse=True)
def _not_hip(monkeypatch):
    """Not read from the installed torch: on a ROCm build every fake is emulated."""
    monkeypatch.setattr(transfer_thread, "_HIP", False)


class _FakeEvent:
    created = 0

    def __init__(self, interprocess=False):
        assert interprocess
        _FakeEvent.created += 1
        self.records = 0
        self.done = True

    def record(self, stream=None):
        self.records += 1

    def query(self):
        if isinstance(self.done, Exception):
            raise self.done
        return self.done


def test_fences_reuse_events_and_retire_them_after_the_record_limit(monkeypatch):
    monkeypatch.setattr(transfer_thread.torch.cuda, "Event", _FakeEvent)
    monkeypatch.setattr(transfer_thread.torch.cuda, "current_stream", lambda: None)
    _FakeEvent.created = 0
    fences = transfer_thread._ProducerFences(slots=2)
    events = [fences.record() for _ in range(2 * transfer_thread._FENCE_MAX_RECORDS)]
    assert _FakeEvent.created == 2
    assert events[0].records == transfer_thread._FENCE_MAX_RECORDS
    fresh = fences.record()
    assert _FakeEvent.created == 3 and fresh is not events[0]
    assert fences._retired == [events[0]]
    assert fences.release_retired() == [events[0]]
    assert fences._retired == []


def _hip_handle(kind: int) -> bytes:
    """A HIP interprocess event handle: type, creator pid, payload."""
    return (kind.to_bytes(4, "little") + os.getpid().to_bytes(4, "little")).ljust(
        64, b"\0"
    )


_SHARED_SIGNAL = _hip_handle(1)
# The last is an event whose handle cannot be read: not pooled as a shared one.
_EMULATED = [
    _hip_handle(0),
    b"/hip_4242_0".ljust(64, b"\0"),
    b"",
    RuntimeError("no IPC handle"),
]


class _HipEvent(_FakeEvent):
    handle = _SHARED_SIGNAL

    def ipc_handle(self):
        if isinstance(self.handle, Exception):
            raise self.handle
        return self.handle


def _hip_events(monkeypatch, handle, done=True):
    class Event(_HipEvent):
        def __init__(self, interprocess=False):
            super().__init__(interprocess)
            self.handle, self.done = handle, done

    monkeypatch.setattr(transfer_thread, "_HIP", True)
    monkeypatch.setattr(transfer_thread.torch.cuda, "Event", Event)
    monkeypatch.setattr(transfer_thread.torch.cuda, "current_stream", lambda: None)
    _FakeEvent.created = 0


@pytest.mark.parametrize(
    "handle, shared",
    [(_SHARED_SIGNAL, True)] + [(h, False) for h in _EMULATED],
    ids=["shared-signal", "emulated", "name-only", "empty", "unreadable"],
)
def test_inline_fences_record_an_emulated_hip_event_only_once(
    monkeypatch, handle, shared
):
    """ROCm/rocm-systems#11511: the import of a re-recorded emulated event can
    open a new zero-filled object, so inline submission, which cannot wait for
    the fence, gets a new event per transfer; a shared-signal one is reused."""
    _hip_events(monkeypatch, handle)
    fences = transfer_thread._ProducerFences(slots=1)
    first, second = fences.record(), fences.record()
    assert (first is second) is shared
    assert _FakeEvent.created == (1 if shared else 2)
    assert first.records == (2 if shared else 1)


@pytest.mark.usefixtures("fake_lmcache_modules")
@pytest.mark.parametrize(
    "handle", [_SHARED_SIGNAL, _EMULATED[0]], ids=["shared", "emulated"]
)
@pytest.mark.parametrize("threaded", [False, True])
def test_worker_pools_fences_only_inline_and_only_shared_signal_ones(
    monkeypatch, threaded, handle
):
    """With the transfer thread every fence point gets a fresh event (dropped on
    the forward thread from `take_spent`), whatever the runtime; inline
    OFFLOAD_MP_REUSE_FENCES pools only shared-signal events."""
    _hip_events(monkeypatch, handle)
    monkeypatch.setattr(mp_worker.envs, "OFFLOAD_MP_TRANSFER_THREAD", threaded)
    monkeypatch.setattr(mp_worker.envs, "OFFLOAD_MP_REUSE_FENCES", True)
    worker = mp_worker.LMCacheMPConnector(_config())
    worker._adapter = _WorkerAdapter()
    worker._start_transfer_thread(0)
    try:
        assert (worker._transfer is not None) is threaded
        assert (worker._fences is None) is threaded
        fences = [worker._producer_fence() for _ in range(65)]
        pooled = not threaded and handle == _SHARED_SIGNAL
        assert (fences[64] is fences[0]) is pooled
        assert _FakeEvent.created == (64 if pooled else 65)
    finally:
        worker.close()


def test_transfer_thread_runs_in_order_off_the_caller_and_returns_arguments():
    caller = threading.current_thread()
    seen = []
    thread = transfer_thread._TransferThread("mp-transfer-test")
    try:
        for i in range(20):
            thread.submit(
                lambda i, marker: seen.append((i, threading.current_thread())), i, i
            )
        assert thread.drain(WAIT_S)
        assert [i for i, _ in seen] == list(range(20))
        assert all(t is not caller for _, t in seen)
        assert len(thread.take_spent()) == 20
        assert thread.take_spent() == []
    finally:
        thread.close(5.0)


def test_a_spent_submission_is_released_on_the_transfer_thread_under_the_lock():
    # Once in `_spent`, take_spent may hand it over at once: the forward
    # thread must then hold its last reference.
    still_held = []

    class _Lock:
        def __init__(self):
            self._lock = threading.Lock()

        def __enter__(self):
            self._lock.acquire()

        def __exit__(self, *exc):
            if threading.current_thread() is thread._thread:
                still_held.append("args" in sys._getframe(1).f_locals)
            self._lock.release()

    thread = transfer_thread._TransferThread("mp-transfer-test")
    thread._spent_lock = _Lock()
    try:
        thread.submit(lambda marker: None, object())
        assert thread.drain(WAIT_S)
        assert len(thread.take_spent()) == 1
    finally:
        thread.close(5.0)
    assert still_held == [False]


def test_transfer_thread_reraises_a_failed_submission_on_the_caller():
    thread = transfer_thread._TransferThread("mp-transfer-test")
    try:

        def fail():
            raise RuntimeError("duplicate operation")

        thread.submit(fail)
        assert thread.drain(WAIT_S)
        with pytest.raises(RuntimeError, match="duplicate operation"):
            thread.raise_error()
        thread.raise_error()  # reported once
    finally:
        thread.close(5.0)


def test_an_asked_round_polls_before_the_rest_of_the_queue():
    """A backlog of submissions must not hold back a finished load's report
    or a fence: the round asked for runs after the submission in progress."""
    order = []
    gate = threading.Event()
    running = threading.Event()

    def first():
        running.set()
        gate.wait(WAIT_S)
        order.append("first")

    thread = transfer_thread._TransferThread(
        "mp-transfer-test", poll=lambda _thread: order.append("poll")
    )
    try:
        thread.submit(first)
        assert running.wait(WAIT_S)
        thread.submit(order.append, "second")
        thread.submit(order.append, "third")
        thread.look(0)
        gate.set()
        assert thread.drain(WAIT_S)
        after = order[order.index("first") :]
        assert after[:2] == ["first", "poll"]
    finally:
        thread.close(5.0)


def test_a_failed_poll_round_stops_the_polling(caplog):
    """The failure is raised on the forward thread; another round would only
    fail and log again, every `_IDLE_POLL_S`, until the engine stepped."""
    rounds = []

    def poll(_thread):
        rounds.append(1)
        raise RuntimeError("transfer deadline")

    thread = transfer_thread._TransferThread("mp-transfer-test", poll=poll)
    try:
        assert thread.wait_round(thread.request_round(), WAIT_S)
        assert not thread.wait_round(thread.request_round(), 5.0)
        assert len(rounds) == 1
        assert caplog.text.count("transfer poll failed") == 1
        # Raised on every call: nothing else would report what is left.
        for _ in range(2):
            with pytest.raises(RuntimeError, match="transfer deadline"):
                thread.raise_error()
    finally:
        thread.close(5.0)


def test_the_polling_timer_runs_only_while_transfers_are_in_flight():
    """Idle, a rank's thread waits for a submission or a request; with a
    transfer in flight it polls on its own, for a rank that stopped stepping."""
    in_flight = [False]
    rounds = []

    def poll(_thread):
        rounds.append(1)
        return in_flight[0]

    thread = transfer_thread._TransferThread("mp-transfer-test", poll=poll)
    try:
        assert thread.wait_round(thread.request_round(), WAIT_S)
        time.sleep(4 * transfer_thread._IDLE_POLL_S)
        assert len(rounds) == 1
        in_flight[0] = True
        target = thread.request_round()
        assert thread.wait_round(target + 2, WAIT_S)
    finally:
        thread.close(5.0)


def test_a_handed_back_future_is_dropped_once_nothing_else_holds_it():
    """One LMCache still references stays queued: its last reference would
    otherwise be dropped by LMCache's next submission, on the transfer
    thread."""
    thread = transfer_thread._TransferThread(
        "mp-transfer-test", poll=lambda _thread: None
    )
    try:
        lmcache = [object()]
        ident = id(lmcache[0])
        thread.hand_back(lmcache[0])
        assert thread.take_returned() == []
        lmcache.clear()
        assert [id(future) for future in thread.take_returned()] == [ident]
        assert thread.take_returned() == []
    finally:
        thread.close(5.0)


# ── worker: same-step saves go out behind the forward ───────────────────


class _RecordingAdapter(_WorkerAdapter):
    ACCEPTS_RECORDED_PRODUCER_EVENTS = True

    def __init__(self):
        super().__init__()
        self.kwargs = []

    def submit_store_request(self, request_id, op, event, **kwargs):
        self.kwargs.append(kwargs)
        return super().submit_store_request(request_id, op, event)

    def submit_retrieve_request(self, request_id, op, event, **kwargs):
        self.kwargs.append(kwargs)
        return super().submit_retrieve_request(request_id, op, event)

    def submit_store_request_with_chunk_events(self, request_id, op, event, **kwargs):
        return self.submit_store_request(request_id, op, event, **kwargs)


def _save(req_id, *, after_forward):
    return worker_request(
        req_id=req_id,
        token_ids=list(range(8)),
        block_ids=[10],
        save_spec=SaveSpec(skip_leading_tokens=0, can_save=True),
        after_forward=after_forward,
    )


def _meta(*requests):
    meta = LMCacheOffloadMetadata()
    for request in requests:
        meta.add_request(request)
    return meta


class _Fence:
    """A recorded producer event the test completes by hand."""

    def __init__(self, name):
        self.name = name
        self.done = threading.Event()

    def query(self):
        return self.done.is_set()

    def __repr__(self):
        return self.name


def _fenced_worker(adapter, *, threaded):
    worker = mp_worker.LMCacheMPConnector(_config())
    worker._adapter = adapter
    worker.chunk_size = 8
    worker.block_size = 8
    worker.fences = []

    def fence():
        worker.fences.append(_Fence(f"fence{len(worker.fences)}"))
        return worker.fences[-1]

    worker._producer_fence = fence
    if threaded:
        worker._transfer = transfer_thread._TransferThread("mp-transfer-test")
    return worker


def _submitted(adapter):
    return [(rid, repr(ev)) for rid, _, ev, _ in adapter.saves]


@pytest.mark.usefixtures("fake_lmcache_modules")
def test_threaded_same_step_save_goes_out_once_its_forward_fence_completes():
    adapter = _RecordingAdapter()
    worker = _fenced_worker(adapter, threaded=True)
    try:
        worker.start_load_kv(
            _meta(_save(1, after_forward=False), _save(2, after_forward=True))
        )
        assert worker._transfer.drain(WAIT_S)
        # The earlier-step save goes out behind the pre-forward fence ...
        assert _submitted(adapter) == [("atom-offload-dp0:1", "fence0")]
        worker.after_forward()
        time.sleep(0.02)
        # ... the same-step one waits for the fence recorded after the forward
        assert len(adapter.saves) == 1
        worker.fences[1].done.set()
        assert worker._transfer.drain(WAIT_S)
        assert _submitted(adapter)[1] == ("atom-offload-dp0:2", "fence1")
        assert adapter.kwargs == [{"producer_event_recorded": True}] * 2
        worker.get_finished()
        assert len(adapter.saves) == 2  # nothing left to flush
    finally:
        worker.close()


@pytest.mark.usefixtures("fake_lmcache_modules")
def test_inline_same_step_save_goes_out_after_the_forward_returns():
    adapter = _RecordingAdapter()
    worker = _fenced_worker(adapter, threaded=False)
    worker.start_load_kv(_meta(_save(3, after_forward=True)))
    worker.after_forward()  # inline: never submits mid-forward
    assert adapter.saves == []
    worker.get_finished()  # runs after the forward on the same thread
    assert _submitted(adapter) == [("atom-offload-dp0:3", "fence0")]
    assert adapter.kwargs == [{}]
    assert not worker._late_flush_logged


@pytest.mark.usefixtures("fake_lmcache_modules")
def test_same_step_saves_left_by_a_missing_hook_go_out_in_get_finished():
    adapter = _RecordingAdapter()
    worker = _fenced_worker(adapter, threaded=True)
    try:
        worker.start_load_kv(_meta(_save(4, after_forward=True)))
        worker.get_finished()  # the runner never called after_forward
        assert worker._transfer.drain(WAIT_S)
        assert _submitted(adapter) == [("atom-offload-dp0:4", "fence0")]
        assert worker._late_flush_logged
    finally:
        worker.close()


def test_transfer_thread_holds_later_submissions_behind_an_unready_one():
    gate = threading.Event()
    seen = []
    thread = transfer_thread._TransferThread("mp-transfer-test")
    try:
        thread.submit(seen.append, "same-step save", ready=gate.is_set)
        thread.submit(seen.append, "next load")
        time.sleep(0.02)
        assert seen == []
        gate.set()
        assert thread.drain(WAIT_S)
        assert seen == ["same-step save", "next load"]
    finally:
        thread.close(5.0)


@pytest.mark.usefixtures("fake_lmcache_modules")
@pytest.mark.parametrize("reuse", [False, True])
def test_inline_worker_reuses_its_fences_with_reuse_fences(monkeypatch, reuse):
    """``OFFLOAD_MP_REUSE_FENCES``: no transfer thread, but the reused producer events,
    so no fence is destroyed on the forward thread after its submission."""
    monkeypatch.setattr(mp_worker.envs, "OFFLOAD_MP_TRANSFER_THREAD", False)
    monkeypatch.setattr(mp_worker.envs, "OFFLOAD_MP_REUSE_FENCES", reuse)
    monkeypatch.setattr(transfer_thread.torch.cuda, "Event", _FakeEvent)
    monkeypatch.setattr(transfer_thread.torch.cuda, "current_stream", lambda: None)
    monkeypatch.setattr(mp_worker.torch.cuda, "Event", _FakeEvent)
    monkeypatch.setattr(mp_worker.torch.cuda, "current_stream", lambda: None)
    worker = mp_worker.LMCacheMPConnector(_config())
    worker._adapter = _WorkerAdapter()
    worker._start_transfer_thread(0)
    assert worker._transfer is None
    _FakeEvent.created = 0
    first, second = worker._producer_fence(), worker._producer_fence()
    if reuse:
        assert isinstance(worker._fences, transfer_thread._ProducerFences)
        assert _FakeEvent.created == 2 and first.records == second.records == 1
        assert worker._producer_fence() is not None and _FakeEvent.created == 3
        for _ in range(61):
            worker._producer_fence()
        assert _FakeEvent.created == 64  # one a slot, then each slot re-recorded
        worker._producer_fence()
        assert _FakeEvent.created == 64 and first.records == 2
    else:
        assert worker._fences is None and _FakeEvent.created == 2


# ── OFFLOAD_MP_OFF_STEP: interprocess events die on a reaper thread ──────


class _Held:
    """Stands for an interprocess event: notes the thread that drops it."""

    dropped_on: ClassVar[list[str]] = []

    def query(self):
        return True

    def __del__(self):
        _Held.dropped_on.append(threading.current_thread().name)


def test_reaper_drops_what_it_is_handed_on_its_own_thread():
    _Held.dropped_on = []
    reaper = transfer_thread._EventReaper("mp-reaper-test")
    try:
        batch = [_Held(), _Held()]
        reaper.drop(batch)
        assert batch == []  # the caller's references are gone with the call
        reaper.drop([])
        assert reaper.drain(5.0)
        assert _Held.dropped_on == ["mp-reaper-test"] * 2
    finally:
        assert reaper.close(5.0)


@pytest.mark.usefixtures("fake_lmcache_modules")
@pytest.mark.parametrize("on", [False, True])
def test_off_step_switch_builds_the_page_worker_off_step_with_a_reaper(monkeypatch, on):
    from atom.kv_transfer.offload.mp import connector as mp_connector

    monkeypatch.setattr(mp_connector.envs, "OFFLOAD_MP_OFF_STEP", on)
    monkeypatch.setattr(mp_connector.envs, "OFFLOAD_MP_KEEP_IPC_EVENTS", 0)
    worker = mp_connector._page_worker(_config())
    assert worker._transfers_off_step is on and worker._reap_ipc_events is on
    assert worker._keep_ipc_events == 0


@pytest.mark.usefixtures("fake_lmcache_modules")
@pytest.mark.parametrize("off_step", [False, True])
def test_keep_switch_holds_events_instead_of_reaping_them(monkeypatch, off_step):
    from atom.kv_transfer.offload.mp import connector as mp_connector

    monkeypatch.setattr(mp_connector.envs, "OFFLOAD_MP_OFF_STEP", off_step)
    monkeypatch.setattr(mp_connector.envs, "OFFLOAD_MP_KEEP_IPC_EVENTS", 16384)
    worker = mp_connector._page_worker(_config())
    assert worker._transfers_off_step is off_step
    assert not worker._reap_ipc_events
    assert worker._keep_ipc_events == (16384 if off_step else 0)


def _reaping_worker(monkeypatch):
    monkeypatch.setattr(transfer_thread.torch.cuda, "Event", _FakeEvent)
    monkeypatch.setattr(transfer_thread.torch.cuda, "current_stream", lambda: None)
    worker = mp_worker.LMCacheMPConnector(
        _config(), transfers_off_step=True, reap_ipc_events=True
    )
    worker._adapter = _WorkerAdapter()
    worker._start_transfer_thread(0)
    return worker


@pytest.mark.usefixtures("fake_lmcache_modules")
@pytest.mark.parametrize("defer", [False, True])
def test_reaping_worker_never_drops_an_event_on_the_forward_thread(monkeypatch, defer):
    """Finished futures (the server's imported event) and spent fences go to
    the reaper, without waiting for an idle stream, OFFLOAD_MP_DEFER_EVENT_DESTROY
    or not (its held futures are the transfer thread's, which the reaper takes)."""
    _Held.dropped_on = []
    monkeypatch.setattr(mp_worker.envs, "OFFLOAD_MP_DEFER_EVENT_DESTROY", defer)
    worker = _reaping_worker(monkeypatch)
    try:
        assert worker._transfer.polls and worker._reaper is not None
        if defer:  # what the forward thread's `_hold` keeps, the reaper takes
            assert worker._held is worker._transfer
            worker._hold(_Held())
        worker._transfer.hand_back(_Held())
        worker._transfer.submit(lambda event: None, _Held())
        assert worker._transfer.drain(5.0)
        worker.get_finished()
        assert worker._reaper.drain(5.0)
        assert _Held.dropped_on == ["mp-reaper-0"] * (3 if defer else 2)
        assert worker._transfer.returned == 0
    finally:
        worker.close()
    assert worker._reaper is None and worker._adapter is None


@pytest.mark.usefixtures("fake_lmcache_modules")
def test_keeping_worker_holds_spent_events_up_to_its_cap(monkeypatch):
    """Finished futures and spent fences are held, not destroyed; past the
    cap the oldest go, on the forward thread; close drops the rest."""
    _Held.dropped_on = []
    monkeypatch.setattr(transfer_thread.torch.cuda, "Event", _FakeEvent)
    monkeypatch.setattr(transfer_thread.torch.cuda, "current_stream", lambda: None)
    worker = mp_worker.LMCacheMPConnector(
        _config(), transfers_off_step=True, keep_ipc_events=3
    )
    worker._adapter = _WorkerAdapter()
    worker._start_transfer_thread(0)
    assert worker._reaper is None
    try:
        worker._transfer.hand_back(_Held())
        worker._transfer.hand_back(_Held())
        req = object()
        worker._transfer.submit(lambda req, event: None, req, _Held())
        assert worker._transfer.drain(5.0)
        worker.get_finished()
        assert _Held.dropped_on == [] and len(worker._kept) == 3
        # The fence alone, not the submission's request.
        assert all(isinstance(held, _Held) for held in worker._kept)
        assert worker._transfer.returned == 0
        worker._transfer.hand_back(_Held())
        worker.get_finished()
        assert _Held.dropped_on == [threading.current_thread().name]
        assert len(worker._kept) == 3
    finally:
        worker.close()
    assert len(_Held.dropped_on) == 4 and not worker._kept


@pytest.mark.usefixtures("fake_lmcache_modules")
@pytest.mark.parametrize("reap", [False, True])
def test_close_unregisters_before_it_drops_spent_events(monkeypatch, reap):
    """Dropping many held events can outlast the engine's shutdown timeout: the
    pool is unregistered first, so a killed worker does not leave it mapped."""
    order = []

    class Held(_Held):
        def __del__(self):
            order.append("drop")

    monkeypatch.setattr(transfer_thread.torch.cuda, "Event", _FakeEvent)
    monkeypatch.setattr(transfer_thread.torch.cuda, "current_stream", lambda: None)
    worker = mp_worker.LMCacheMPConnector(
        _config(),
        transfers_off_step=True,
        reap_ipc_events=reap,
        keep_ipc_events=0 if reap else 8,
    )
    adapter = worker._adapter = _WorkerAdapter()
    adapter.shutdown = lambda: order.append("shutdown")
    worker._start_transfer_thread(0)
    worker._transfer.hand_back(Held())
    if not reap:
        worker.get_finished()
        assert len(worker._kept) == 1
    worker.close()
    assert order == ["shutdown", "drop"]


@pytest.mark.usefixtures("fake_lmcache_modules")
def test_reaping_worker_close_reaps_what_is_still_handed_back(monkeypatch):
    _Held.dropped_on = []
    worker = _reaping_worker(monkeypatch)
    reaper = worker._reaper
    worker._transfer.hand_back(_Held())
    worker.close()
    assert _Held.dropped_on == ["mp-reaper-0"]
    assert not reaper._thread.is_alive()


@pytest.mark.usefixtures("fake_lmcache_modules")
def test_close_stops_the_reaper_when_the_transfer_thread_does_not_stop(monkeypatch):
    """The adapter stays registered, but the reaper and held events go, and a
    second close does not touch the gone transfer thread."""
    _Held.dropped_on = []
    worker = _reaping_worker(monkeypatch)
    reaper, thread = worker._reaper, worker._transfer
    thread.close = lambda timeout=None: False
    worker._kept.append(_Held())
    try:
        worker.close()
        assert worker._reaper is None and not reaper._thread.is_alive()
        assert not worker._kept and worker._adapter is not None
        worker.close()
    finally:
        assert transfer_thread._TransferThread.close(thread, 5.0)


def test_reap_and_keep_exclude_each_other():
    with pytest.raises(ValueError, match="exclude each other"):
        mp_worker.LMCacheMPConnector(
            _config(), transfers_off_step=True, reap_ipc_events=True, keep_ipc_events=2
        )


@pytest.mark.usefixtures("fake_lmcache_modules")
def test_worker_stays_inline_when_the_adapter_would_record_its_own_event(monkeypatch):
    monkeypatch.setattr(mp_worker.envs, "OFFLOAD_MP_TRANSFER_THREAD", True)
    adapter = _WorkerAdapter()
    adapter._producer_events = object()  # pooled, without the capability flag
    worker = mp_worker.LMCacheMPConnector(_config())
    worker._adapter = adapter
    worker._start_transfer_thread(0)
    assert worker._transfer is None and worker._fences is None


@pytest.mark.usefixtures("fake_lmcache_modules")
def test_threaded_save_failure_stops_the_engine_on_the_forward_thread():
    adapter = _RecordingAdapter()
    worker = _fenced_worker(adapter, threaded=True)
    try:
        worker._completed_save_operations.add("save:4")
        worker.start_load_kv(_meta(_save(4, after_forward=False)))
        assert worker._transfer.drain(WAIT_S)
        with pytest.raises(RuntimeError, match="duplicate"):
            worker.get_finished()
    finally:
        worker.close()


def _deferring_worker(monkeypatch, thread=False, defer=True):
    monkeypatch.setattr(mp_worker.envs, "OFFLOAD_MP_TRANSFER_THREAD", thread)
    monkeypatch.setattr(mp_worker.envs, "OFFLOAD_MP_DEFER_EVENT_DESTROY", defer)
    worker = mp_worker.LMCacheMPConnector(_config())
    worker._adapter, worker.chunk_size = _WorkerAdapter(), 8
    return worker


@pytest.mark.usefixtures("fake_lmcache_modules")
@pytest.mark.parametrize("switch, own_events", [(0, 0), (1, 0), (1, 1)])
def test_an_inline_worker_reuses_its_fences_only_with_the_switch(
    monkeypatch, switch, own_events
):
    worker = _deferring_worker(monkeypatch, defer=switch)
    if own_events:  # an adapter that records its own events keeps fresh fences
        worker._adapter._producer_events = object()
    worker._start_transfer_thread(0)
    assert worker._transfer is None and (worker._held is not None) == switch
    assert (worker._fences is not None) == (switch and not own_events)


@pytest.mark.usefixtures("fake_lmcache_modules")
def test_finished_futures_and_retired_fences_die_only_while_the_stream_is_idle(
    monkeypatch,
):
    stream = SimpleNamespace(query=lambda: False)
    monkeypatch.setattr(mp_worker.torch.cuda, "current_stream", lambda: stream)
    worker = _deferring_worker(monkeypatch)
    retired = iter([[_WorkerFuture()]])  # a fence replaced after its record limit
    worker._fences = SimpleNamespace(release_retired=lambda: next(retired, []))
    future = _WorkerFuture()
    future.ready = True
    for op, held in (("1", future), ("2", None)):
        worker._pending_saves[f"save:{op}"] = mp_worker._PendingSave(
            completion=op, future=held, start=0, end=8
        )
    assert worker.get_finished().finished_saving == {"1", "2"}
    assert worker._held.returned == 2 and worker._held._returned[1] is future
    worker.get_finished()  # a busy stream: both stay
    assert worker._held.returned == 2
    stream.query = lambda: True
    worker.get_finished()
    assert list(worker._held._returned) == [future]
    del future
    worker.get_finished()
    assert not worker._held.returned
    stream.query = lambda: False
    monkeypatch.setattr(mp_worker, "_RETURNED_FUTURES_CAP", 2)
    monkeypatch.setattr(mp_worker, "_RETURNED_FUTURES_BATCH", 1)
    for _ in range(3):
        worker._held.hand_back(object())
    worker.get_finished()
    assert worker._held.returned == 2


@pytest.mark.usefixtures("fake_lmcache_modules")
def test_a_transfer_thread_is_the_one_holder(monkeypatch):
    worker = _deferring_worker(monkeypatch, thread=True)
    worker._start_transfer_thread(0)
    held, transfer = worker._held, worker._transfer
    worker.close()
    assert held is transfer is not None


# ── scheduler: emit a chunk's save in the step that computes it ─────────


def _same_step_scheduler():
    adapter = _Adapter(_Client(0))
    client = mp_lookup._MPLookupClient(
        adapter, config=_config(), timeout=1.0, poll_interval=0.01
    )
    sched = bare_mp_scheduler()
    sched._mp_adapter = adapter
    ChunkedOffloadSchedulerBase.__init__(
        sched, _config(), chunk_size=CHUNK, lookup_client=client
    )
    sched._same_step_save = True
    return sched


def _prefill_seq(sid=7, n=16):
    return SimpleNamespace(
        id=sid,
        num_tokens=n,
        num_prompt_tokens=n,
        num_cached_tokens=0,
        token_ids=list(range(n)),
        block_table=list(range(100, 100 + n)),
    )


def _saves(meta):
    return [req for req in meta.requests if req.save_spec is not None]


def test_save_of_a_chunk_is_emitted_in_the_step_that_computes_it():
    sched = _same_step_scheduler()
    seq = _prefill_seq()
    sched.update_state_after_alloc(seq)
    # This step's forward computes tokens [0, 10) of the 16-token prompt.
    sched.note_scheduled_tokens({seq.id: seq}, [10])
    (save,) = _saves(sched.build_connector_meta())
    assert len(_shipped_tokens(save)) == 2 * CHUNK  # chunk floor of 10
    assert save.after_forward
    assert not save.is_last_prefill
    # Nothing was computed before this step: the frontier came from the note.
    assert sched._save_frontier(seq) == 0


def test_save_covering_only_earlier_steps_is_not_held_for_the_forward():
    sched = _same_step_scheduler()
    seq = _prefill_seq()
    seq.num_cached_tokens = 8
    sched.update_state_after_alloc(seq)
    # A decode-like step that computes nothing past the next chunk boundary.
    sched.note_scheduled_tokens({seq.id: seq}, [1])
    (save,) = _saves(sched.build_connector_meta())
    assert len(_shipped_tokens(save)) == 8
    assert not save.after_forward


def test_idle_build_does_not_reuse_the_previous_steps_note():
    sched = _same_step_scheduler()
    seq = _prefill_seq()
    sched.update_state_after_alloc(seq)
    sched._step_compute_end = {}
    sched.note_scheduled_tokens({seq.id: seq}, [16])
    sched._same_step_save = True
    sched.build_connector_meta()  # consumes the note
    sched._save_inflight.clear()
    seq2 = _prefill_seq(sid=8)
    sched.update_state_after_alloc(seq2)
    # An idle-path build (no note, no forward) sees only computed tokens.
    assert _saves(sched.build_connector_meta()) == []


def test_deferred_decode_save_leaves_a_same_step_prefill_save_alone():
    """`OFFLOAD_MP_DEFER_DECODE_SAVE` holds the save of a request whose prompt
    earlier forwards computed, not the same-step save of its last chunk."""
    sched = _same_step_scheduler()
    sched._hold_decode_saves = True  # what `__init__` sets with the switch on
    seq = _prefill_seq()
    seq.status = SequenceStatus.RUNNING
    sched.update_state_after_alloc(seq)
    sched.note_scheduled_tokens({seq.id: seq}, [16])  # the whole prompt
    (save,) = _saves(sched.build_connector_meta())
    assert save.is_last_prefill and save.after_forward
    assert sched._perf_counters["save_deferred_steps"] == 0

    decoding = _prefill_seq(sid=8)
    decoding.status = SequenceStatus.RUNNING
    decoding.num_cached_tokens = 16
    sched.update_state_after_alloc(decoding)
    sched.note_scheduled_tokens({decoding.id: decoding}, [1])  # a decode step
    assert _saves(sched.build_connector_meta()) == []
    assert sched._perf_counters["save_deferred_steps"] == 1


def test_a_held_decode_save_never_blocks_preemption():
    """A request holding its save (`OFFLOAD_MP_DEFER_DECODE_SAVE`) whose next
    decode needs a block the pool lacks is preempted, not refused every step
    (an engine hang); the held save goes with its blocks."""
    from conftest import MockConfig
    from test_scheduler import _OffloadMixinStub

    from atom.kv_transfer.offload.mp import connector as mp_connector
    from atom.model_engine.scheduler import Scheduler
    from atom.model_engine.sequence import Sequence

    mp = _same_step_scheduler()
    mp._same_step_save = False
    mp._hold_decode_saves = True  # what `__init__` sets with the switch on
    shell = mp_connector.LMCacheMPConnectorScheduler.__new__(
        mp_connector.LMCacheMPConnectorScheduler
    )
    shell._impl = mp
    sched = Scheduler(MockConfig(num_kvcache_blocks=1, kv_cache_block_size=4))
    seq = Sequence([11, 12, 13, 14], 4)
    sched.add(seq)
    sched.schedule()  # prefill: the prompt fills the pool
    seq.num_cached_tokens = seq.num_prompt_tokens
    seq.append_token(15)
    mp.update_state_after_alloc(seq)
    assert _saves(mp.build_connector_meta()) == []  # held while it decodes

    class _Connector(_OffloadMixinStub):
        _do_load = False

        def should_defer_free(self, s):
            return shell.should_defer_free(s)

        def release_stalled_save(self, s):
            shell.release_stalled_save(s)

        def build_connector_meta(self):
            return None

    sched.kv_connector = _Connector()
    sched.schedule()  # the decode needs a second block
    assert seq.status == SequenceStatus.WAITING
    assert str(seq.id) not in mp._save_tracker  # no save reads freed blocks


def test_the_vllm_plugin_keeps_the_decode_save_switch_off(monkeypatch):
    """The plugin's requests (`SeqView`) carry no ATOM status or leave reason:
    its MP scheduler leaves the switch off rather than read them."""
    plugin = pytest.importorskip("atom.plugin.vllm.kv_transfer.plugin_schedulers")
    monkeypatch.setenv("OFFLOAD_MP_DEFER_DECODE_SAVE", "1")
    monkeypatch.setattr(
        mp_scheduler, "_make_scheduler_adapter", lambda *a, **k: _Adapter(_Client(0))
    )
    assert mp_scheduler.LMCacheMPConnectorScheduler(_config())._hold_decode_saves
    assert not plugin.PluginMPScheduler(_config())._hold_decode_saves


def test_note_is_ignored_when_same_step_saves_are_off():
    sched = _same_step_scheduler()
    sched._same_step_save = False
    seq = _prefill_seq()
    sched.update_state_after_alloc(seq)
    sched.note_scheduled_tokens({seq.id: seq}, [16])
    assert _saves(sched.build_connector_meta()) == []
