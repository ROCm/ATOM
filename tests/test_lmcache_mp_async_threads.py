# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2024-2026 ATOM Project Contributors

"""LMCache MP lookup driver, transfer thread and same-step saves."""

from __future__ import annotations

import threading
import time
from types import SimpleNamespace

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
    LMCacheReqMeta,
    SaveSpec,
)
from atom.kv_transfer.offload.mp import lookup as mp_lookup
from atom.kv_transfer.offload.mp import lookup_driver, transfer_thread
from atom.kv_transfer.offload.mp import scheduler as mp_scheduler
from atom.kv_transfer.offload.mp import worker as mp_worker
from atom.kv_transfer.offload.mp.lookup_driver import _LockedAdapter
from atom.model_engine.sequence import SequenceStatus
from tests.lmcache_mp_support import bare_mp_scheduler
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


class _FakeEvent:
    created = 0

    def __init__(self, interprocess=False):
        assert interprocess
        _FakeEvent.created += 1
        self.records = 0

    def record(self, stream=None):
        self.records += 1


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
    return LMCacheReqMeta(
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
        worker._fences = SimpleNamespace(release_retired=lambda: None)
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
        assert worker.saves_behind_forward()  # the same-step one is still held
        worker.after_forward()
        assert not worker.saves_behind_forward()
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
    assert worker.saves_behind_forward()
    worker.after_forward()  # inline: never submits mid-forward
    assert adapter.saves == []
    worker.get_finished()  # runs after the forward on the same thread
    assert _submitted(adapter) == [("atom-offload-dp0:3", "fence0")]
    assert adapter.kwargs == [{}]
    assert not worker._late_flush_logged


@pytest.mark.usefixtures("fake_lmcache_modules")
@pytest.mark.parametrize("reused", [False, True])
def test_a_request_waits_only_for_a_forward_told_that_nothing_copies(
    monkeypatch, reused
):
    """The server copies a request's block ids ahead of its wait for the fence."""
    adapter, seen = _RecordingAdapter(), []

    class Event(_FakeEvent):
        def record(self, stream=None):
            super().record(stream)
            self.behind = len(seen)

        def synchronize(self):
            seen.append(("ended", len(adapter.saves), self.behind))

    monkeypatch.setattr(mp_worker.torch.cuda, "Event", Event)
    monkeypatch.setattr(mp_worker.torch.cuda, "current_stream", lambda: None)
    worker = mp_worker.LMCacheMPConnector(_config())
    worker._adapter, worker.chunk_size, worker.block_size = adapter, 8, 8
    if reused:
        worker._fences = transfer_thread._ProducerFences()
    # A runner that never asks: no request is held back, nothing is noted.
    worker.start_load_kv(_meta(_save(1, after_forward=False)))
    worker.start_load_kv(_meta(_save(2, after_forward=False)))
    assert len(adapter.saves) == 2 and not seen and worker._alone_until is None

    def told():
        seen.append(("told", len(adapter.saves)))

    assert worker.copies_beside_forward(told)  # that forward knows of the two
    worker.start_load_kv(_meta(_save(3, after_forward=False)))
    assert len(adapter.saves) == 3 and not seen
    worker._pending_saves.clear()
    assert not worker.copies_beside_forward(told)
    worker.start_load_kv(
        _meta(_save(4, after_forward=False), _save(5, after_forward=False))
    )
    # Once, ahead of both; the fence is behind what `told` launched.
    assert len(adapter.saves) == 5 and seen == [("told", 3), ("ended", 3, 1)]
    worker.start_load_kv(_meta(_save(6, after_forward=False)))
    assert len(adapter.saves) == 6 and len(seen) == 2
    worker._pending_saves.clear()
    assert not worker.copies_beside_forward()  # nobody to call: the wait alone
    worker.start_load_kv(_meta(_save(7, after_forward=False)))
    assert seen[2:] == [("ended", 6, 2)]
    # A yes ahead of the copy ends nothing: the forward before may still run.
    worker._pending_saves.clear()
    assert not worker.copies_beside_forward(told)
    worker.start_load_kv(_meta(_save(8, after_forward=True)))
    assert worker.copies_beside_forward(told) and len(adapter.saves) == 7
    worker.after_forward()
    worker.get_finished()
    assert len(adapter.saves) == 8 and seen[3:] == [("told", 7), ("ended", 7, 4)]


@pytest.mark.usefixtures("fake_lmcache_modules")
@pytest.mark.parametrize("threaded", [False, True])
def test_copies_run_beside_the_forwards_from_the_held_save_on(threaded):
    """Held for its forward, queued behind its fence, sent: open all the way, so no
    forward launched meanwhile is told that nothing copies."""
    worker = _fenced_worker(_RecordingAdapter(), threaded=threaded)
    try:
        assert not worker.copies_beside_forward()
        worker.start_load_kv(_meta(_save(6, after_forward=True)))
        assert worker.copies_beside_forward()
        worker.after_forward()
        assert worker.copies_beside_forward()
        if threaded:
            assert not worker._pending_saves  # still waits for its fence
            worker.fences[0].done.set()
            assert worker._transfer.drain(WAIT_S)
        else:
            worker.get_finished()
        assert worker._pending_saves
        assert worker.copies_beside_forward()
        worker._pending_saves.clear()
        assert not worker.copies_beside_forward()
    finally:
        worker.close()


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


@pytest.mark.usefixtures("fake_lmcache_modules")
@pytest.mark.parametrize("saves", [[], [_save(5, after_forward=False)]])
def test_a_step_without_same_step_saves_has_none_behind_its_forward(saves):
    worker = _fenced_worker(_RecordingAdapter(), threaded=False)
    assert not worker.saves_behind_forward()
    worker.start_load_kv(_meta(*saves))
    assert not worker.saves_behind_forward()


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


# ── ATOM_OFFLOAD_ASYNC_PREFILL_SAVE: no IPC event dies on the step path ──


@pytest.mark.usefixtures("fake_lmcache_modules")
@pytest.mark.parametrize("switch", [False, True])
def test_an_inline_worker_reuses_its_fences_only_with_the_switch(monkeypatch, switch):
    monkeypatch.setattr(mp_worker.envs, "OFFLOAD_MP_TRANSFER_THREAD", False)
    monkeypatch.setattr(mp_worker.envs, "ATOM_OFFLOAD_ASYNC_PREFILL_SAVE", switch)
    monkeypatch.setattr(transfer_thread.torch.cuda, "Event", _FakeEvent)
    busy = _Stream()
    monkeypatch.setattr(transfer_thread.torch.cuda, "current_stream", lambda: busy)
    _FakeEvent.created = 0
    worker = mp_worker.LMCacheMPConnector(_config())
    worker._adapter = _WorkerAdapter()
    worker.chunk_size = 8
    worker._start_transfer_thread(0)
    assert worker._transfer is None
    if not switch:
        assert worker._fences is None and worker._held is None
        return
    slots = len(worker._fences._events)
    fences = [worker._producer_fence() for _ in range(slots + 1)]
    assert _FakeEvent.created == slots
    assert fences[slots] is fences[0]
    # A fence replaced after its record limit is held at the step boundary,
    # not let go (and destroyed) on the step path.
    first = fences[0]
    del fences
    for _ in range(slots * transfer_thread._FENCE_MAX_RECORDS):
        worker._producer_fence()
    worker.get_finished()
    assert any(held is first for held in worker._held)


@pytest.mark.usefixtures("fake_lmcache_modules")
def test_an_adapter_that_records_its_own_events_keeps_fresh_fences(monkeypatch):
    monkeypatch.setattr(mp_worker.envs, "OFFLOAD_MP_TRANSFER_THREAD", False)
    monkeypatch.setattr(mp_worker.envs, "ATOM_OFFLOAD_ASYNC_PREFILL_SAVE", True)
    worker = mp_worker.LMCacheMPConnector(_config())
    worker._adapter = _WorkerAdapter()
    worker._adapter._producer_events = object()
    worker._start_transfer_thread(0)
    assert worker._fences is None and worker._held is not None


class _Held:
    """Stands for a finished future or a replaced fence."""


class _Stream:
    idle = False

    def query(self):
        return self.idle


@pytest.mark.usefixtures("fake_lmcache_modules")
def test_finished_futures_and_retired_fences_die_only_while_the_stream_is_idle(
    monkeypatch,
):
    import weakref

    monkeypatch.setattr(mp_worker.envs, "ATOM_OFFLOAD_ASYNC_PREFILL_SAVE", True)
    stream = _Stream()
    monkeypatch.setattr(mp_worker.torch.cuda, "current_stream", lambda: stream)
    monkeypatch.setattr(mp_worker, "_HELD_IDLE_BATCH", 2)
    worker = mp_worker.LMCacheMPConnector(_config())
    worker._adapter = _WorkerAdapter()
    worker.chunk_size = 8
    replaced = [_Held()]
    worker._fences = SimpleNamespace(release_retired=lambda: replaced[:1])

    # A save that lands is reported as before, and its future is kept.
    future = _WorkerFuture()
    worker._pending_saves["save:1"] = mp_worker._PendingSave(
        completion="1", future=future, start=0, end=8
    )
    # A pre-submit drop (no future) settles too, and is not held.
    worker._pending_saves["save:2"] = mp_worker._PendingSave(
        completion="2", future=None, start=0, end=8
    )
    future.ready = True
    assert worker.get_finished().finished_saving == {"1", "2"}
    assert list(worker._held) == [replaced[0], future]
    lmcache = [future]  # LMCache still holds it until its next submission
    gone = [weakref.ref(future), weakref.ref(replaced[0])]
    del future
    replaced.clear()

    worker.get_finished()  # busy stream: nothing dies
    assert len(worker._held) == 2
    stream.idle = True
    worker.get_finished()  # idle: only what nothing else holds
    assert gone[1]() is None and gone[0]() is not None
    # LMCache's item stays held for a later boundary, not let go to die in
    # LMCache's next submission on the step path.
    assert list(worker._held) == lmcache
    lmcache.clear()
    worker.get_finished()
    assert gone[0]() is None and not worker._held

    # Past the cap a busy stream drops back to the cap, however many arrive.
    stream.idle = False
    monkeypatch.setattr(mp_worker, "_RETURNED_FUTURES_CAP", 2)
    for _ in range(3):
        worker._held.extend(_Held() for _ in range(4))
        worker.get_finished()
        assert len(worker._held) == 2
    # An idle boundary drops _HELD_IDLE_BATCH, or back to the cap past it.
    stream.idle = True
    worker._held.extend(_Held() for _ in range(3))
    worker.get_finished()
    assert len(worker._held) == 2
    for _ in range(3):
        worker._held.extend(_Held() for _ in range(12))
        worker.get_finished()
        assert len(worker._held) == 2
    monkeypatch.setattr(mp_worker, "_RETURNED_FUTURES_CAP", 8)
    worker._held.extend(_Held() for _ in range(3))
    worker.get_finished()
    assert len(worker._held) == 3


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
