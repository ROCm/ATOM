# SPDX-License-Identifier: MIT

"""Bounded arrival-time Store lookups, without blocking the scheduler thread.

Only completed Store answers are cached, scoped to one request lifecycle.
The worker rechecks/renews before loading; a stale answer never authorizes
reuse of missing bytes. One lookup executor serializes the arrival-time queries;
a lease renewal has an executor of its own and takes the backend ahead of any
queued query, waiting only for the call in flight.
"""

import heapq
import itertools
import logging
import queue
import threading
import time
from collections import OrderedDict, deque
from concurrent.futures import Future
from concurrent.futures import TimeoutError as FutureTimeout
from contextlib import contextmanager
from threading import Condition, RLock

from atom.kv_transfer import progress_doorbell
from atom.kv_transfer.offload.lookup_client import LookupClient

logger = logging.getLogger("atom")


def _ring_kv_progress(_future) -> None:
    progress_doorbell.ring()


# Called with no arguments, on the thread that completes it, each time a lookup
# answers (`load_wait.OffloadLoadWait`). Must not block.
on_answer = None


def _lookup_answered(_future) -> None:
    if on_answer is not None:
        on_answer()


# How long the scheduler thread waits for its own advisory renewal RPC: a slow
# Store RPC must not stall the scheduler and, through the DP lockstep, its peers.
RENEW_TIMEOUT_S = 1.0
KEEP_FAILED = object()
KEEP_KEYS_PER_CALL = 4096

# The alarm below sleeps on the real clock, as its condition wait does.
_monotonic = time.monotonic


class _RenewalExpiryAlarm:
    """Rings the KV progress doorbell when an async renewal reaches its timeout
    unfinished.

    A finished renewal rings it itself (`_ring_kv_progress`); a stalled one
    rings nothing, yet from its timeout on its load may go out (`renew_async`
    answers "timeout"). Without this ring an engine holding its step for that
    load (`load_wait.OffloadLoadWait`) would sleep to the hold's bound. One
    daemon thread for all renewals, started on first use.
    """

    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._heap: list = []  # (expiry, seq no, future)
        self._order = itertools.count()
        self._thread = None
        self._closed = False

    def arm(self, future, timeout_s: float) -> None:
        with self._cond:
            if self._closed:
                return
            expiry = _monotonic() + timeout_s
            heapq.heappush(self._heap, (expiry, next(self._order), future))
            if self._thread is None:
                self._thread = threading.Thread(
                    target=self._run, name="store-renew-alarm", daemon=True
                )
                self._thread.start()
            self._cond.notify()

    def _run(self) -> None:
        while True:
            expired = []
            with self._cond:
                while not self._closed:
                    now = _monotonic()
                    while self._heap and self._heap[0][0] <= now:
                        expired.append(heapq.heappop(self._heap)[2])
                    if expired:
                        break
                    self._cond.wait(self._heap[0][0] - now if self._heap else None)
                if self._closed:
                    return
            if any(not f.done() for f in expired):
                progress_doorbell.ring()

    def close(self) -> None:
        with self._cond:
            self._closed = True
            self._heap.clear()
            self._cond.notify()


class DaemonExecutor:
    """One worker thread that cannot hold the interpreter's exit.

    A `ThreadPoolExecutor` worker is joined at interpreter shutdown, and
    cancelling a running future does not interrupt its Store RPC, so a hung call
    would keep the engine process alive after `close()`. A daemon thread does
    not.
    """

    def __init__(self, name: str, limit: int | None = None) -> None:
        self._queue: queue.SimpleQueue = queue.SimpleQueue()
        self._closed = False
        # Tasks queued and not yet taken by the worker, cancelled ones included:
        # a stalled Store RPC must not let submit/cancel cycles pile them up.
        self._limit = limit
        self._queued = 0
        self._queued_lock = threading.Lock()
        threading.Thread(target=self._run, name=name, daemon=True).start()

    def submit(self, fn, *args) -> Future | None:
        """None when `limit` tasks are already waiting for the worker."""
        future: Future = Future()
        if self._closed:
            future.cancel()
            return future
        with self._queued_lock:
            if self._limit is not None and self._queued >= self._limit:
                return None
            self._queued += 1
        item = [future, fn, args]
        # A cancelled task releases its arguments (the sequence) at once.
        future.add_done_callback(
            lambda _f, item=item: item.__setitem__(slice(1, 3), (None, ()))
        )
        self._queue.put(item)
        return future

    def _run(self) -> None:
        while True:
            item = self._queue.get()
            if item is None:
                return
            with self._queued_lock:
                self._queued -= 1
            future, fn, args = item
            if not future.set_running_or_notify_cancel():
                continue
            try:
                future.set_result(fn(*args))
            except BaseException as exc:  # noqa: BLE001  # handed to the waiter
                future.set_exception(exc)

    def shutdown(self) -> None:
        """Cancel what has not started; the worker may still be inside a call."""
        self._closed = True
        while True:
            try:
                item = self._queue.get_nowait()
            except queue.Empty:
                break
            if item is not None:
                item[0].cancel()
        self._queue.put(None)


class _BackendSlot:
    """One call at a time into the synchronous Store client, served by class:
    a renewal, then a lease keeper call a gate waits on, then a query, then a
    keeper call for the prefetch window. Each goes ahead of every lower one,
    but a window call waiting for the slot ranks as a gate's once a query took
    it or a gate asked the keeper (`age_window`): it lets one query go ahead
    of it at most, and none once a gate waits behind it."""

    RENEWAL, GATE, QUERY, WINDOW = 3, 2, 1, 0

    def __init__(self) -> None:
        self._cond = Condition()
        self._busy = False
        # Takers waiting, by class.
        self._waiting = [0, 0, 0, 0]
        # Bumped each time the window calls waiting were moved up to GATE.
        self._aged = 0

    @contextmanager
    def take(self, renewal: bool = False, *, order: int | None = None, urgent=None):
        """``urgent`` (a window call's): a gate asked the keeper after this
        call's group was taken, so it ranks as a gate's from the start."""
        if order is None:
            order = self.RENEWAL if renewal else self.QUERY
        with self._cond:
            aged = self._aged
            if order == self.WINDOW and urgent is not None and urgent():
                order = self.GATE
            self._waiting[order] += 1
            while self._busy or any(self._waiting[order + 1 :]):
                self._cond.wait()
                if order == self.WINDOW and self._aged != aged:
                    order = self.GATE  # `_age_window` moved it up
            self._waiting[order] -= 1
            self._busy = True
            if order == self.QUERY:
                self._age_window()
        try:
            yield
        finally:
            with self._cond:
                self._busy = False
                self._cond.notify_all()

    def age_window(self) -> None:
        """Rank the window calls waiting for the slot as gates' (a gate asked)."""
        with self._cond:
            self._age_window()

    def _age_window(self) -> None:
        if self._waiting[self.WINDOW]:
            self._waiting[self.GATE] += self._waiting[self.WINDOW]
            self._waiting[self.WINDOW] = 0
            self._aged += 1
            self._cond.notify_all()


class _Keeper:
    """The lease keeper's queues (`AsyncStoreLookup.keep_submit`)."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.gate: deque = deque()  # sids a gate holds back: served first
        self.window: deque = deque()  # the prefetch window's sids
        self.queued: dict = {}  # sid -> item
        self.running: dict = {}  # sid -> when its call took the slot, or None
        self.retired: set = set()  # in-flight calls whose lifecycle was released
        self.done: dict = {}  # sid -> KeptLease or KEEP_FAILED
        self.stats = {"keep_calls": 0, "keep_keys": 0, "keep_us": 0}
        # A gate asked since the group in hand was taken: its call ranks as a gate's.
        self.urgent = False
        self.active = False
        self.executor = DaemonExecutor("store-keep", limit=2)


class AsyncStoreLookup(LookupClient):
    def __init__(self, backend, capacity=4096):
        self.backend = backend
        self.capacity = capacity
        self.lock = RLock()
        self.executor = DaemonExecutor("store-query", limit=capacity)
        # Renewals ride their own worker so a burst of arrival-time queries
        # cannot queue one behind it; the slot keeps the synchronous Store
        # client (and the pool state around it) to one call at a time.
        self.renew_executor = DaemonExecutor("store-renew", limit=capacity)
        self._renewing = False
        # sid -> (ident, future, submitted) of the renewals the scheduler thread
        # polls; `_stuck_renewals` holds retired futures whose RPC still runs.
        self._renewals = {}
        self._stuck_renewals = []
        self._renewal_alarm = _RenewalExpiryAlarm()
        self.backend_slot = _BackendSlot()
        self._keeper: _Keeper | None = None
        self.pending = {}
        self._pending_seqs = {}
        self._pending_tokens = {}
        self._found_images: OrderedDict = OrderedDict()
        self._keeper_images: OrderedDict = OrderedDict()
        # sid -> when its Store query was sent: the read lease the answer grants
        # runs from then, not from when the scheduler takes the answer.
        self.asked_at: OrderedDict = OrderedDict()
        self.discarded = set()
        self.discarded_hits = {}
        self.closed = False
        # Per kind ("lookup", "lease renewal"): when its next warning may be
        # logged, so one kind's failures never mute the other's.
        self._next_warning_at: dict[str, float] = {}

    def supports_async(self):
        return True

    def _warn_failure(self, what, outcome, exc):
        now = time.monotonic()
        with self.lock:
            if now < self._next_warning_at.get(what, 0.0):
                return
            self._next_warning_at[what] = now + 60.0
        logger.warning("Mooncake Store %s failed; %s: %s", what, outcome, exc)

    def _query(self, seq, sid, token):
        with self.backend_slot.take():
            with self.lock:
                if self._pending_tokens.get(sid) is not token:
                    return None
                self.asked_at[sid] = time.monotonic()
                self.asked_at.move_to_end(sid)
                while len(self.asked_at) > 2 * self.capacity:
                    self.asked_at.popitem(last=False)
            images = ()
            try:
                result = self.backend.lookup(seq, lookup_id=sid)
            finally:
                # A new query cannot publish backend images while this call
                # holds the backend slot. Retired answers are consumed here.
                take_images = getattr(self.backend, "take_found_images", None)
                if take_images is not None:
                    images = tuple(take_images(sid))
                with self.lock:
                    if self._pending_tokens.get(sid) is not token:
                        self._discard_retired_query(seq)
            with self.lock:
                if self._pending_tokens.get(sid) is not token:
                    self._discard_retired_query(seq)
                    return None
                if result is None:
                    images = ()
                for cache in (self._found_images, self._keeper_images):
                    if images:
                        cache[sid] = (seq, images)
                        cache.move_to_end(sid)
                        while len(cache) > self.capacity:
                            cache.popitem(last=False)
                    else:
                        cache.pop(sid, None)
                return result

    @staticmethod
    def _discard_retired_query(seq):
        if hasattr(seq, "_store_found_images"):
            seq._store_found_images = ()
        if hasattr(seq, "_kv_store_chunk_hashes"):
            del seq._kv_store_chunk_hashes

    def found_images(self, sid, seq):
        """The latest accepted ticket's images for the keeper, without taking."""
        with self.lock:
            answer = self._keeper_images.get(sid)
            return answer[1] if answer is not None and answer[0] is seq else ()

    def take_found_images(self, sid, seq):
        """Take accepted images for this request's state index once."""
        with self.lock:
            answer = self._found_images.get(sid)
            if answer is None or answer[0] is not seq:
                return ()
            del self._found_images[sid]
            return answer[1]

    def query_started(self, sid):
        """When the Store query behind `sid`'s answer was sent; None if unknown."""
        with self.lock:
            return self.asked_at.get(sid)

    def submit(self, seq, sid):
        with self.lock:
            if self.closed or sid in self.pending or len(self.pending) >= self.capacity:
                return False
            token = object()
            future = self.executor.submit(self._query, seq, sid, token)
            if future is None:
                return False
            self.pending[sid] = future
            self._pending_seqs[sid] = seq
            self._pending_tokens[sid] = token
            self._found_images.pop(sid, None)
            self._keeper_images.pop(sid, None)
            future.add_done_callback(_lookup_answered)
            return True

    def submit_if(self, seq, sid, keep):
        """`submit`, if `keep()` still holds. Terminal cleanup takes the same
        lock, so a request cleaned up meanwhile never gets a lookup."""
        with self.lock:
            return keep() and self.submit(seq, sid)

    def pump(self):
        with self.lock:
            for sid in list(self.discarded):
                f = self.pending.get(sid)
                if f is None or f.done():
                    self.discarded.remove(sid)
                    self.pending.pop(sid, None)
                    self._pending_seqs.pop(sid, None)
                    self._pending_tokens.pop(sid, None)
                    if f is not None and not f.cancelled():
                        try:
                            hit = f.result()
                            if hit is not None:
                                self.discarded_hits[sid] = hit
                        except Exception as exc:  # noqa: BLE001
                            self._warn_failure("lookup", "answer unavailable", exc)

    def pending_ids(self):
        self.pump()
        with self.lock:
            return set(self.pending)

    def is_pending(self, sid):
        """Submitted and not answered yet."""
        with self.lock:
            f = self.pending.get(sid)
            return f is not None and not f.done()

    def answered(self, sid):
        """Whether the lookup for `sid` has completed (read-only)."""
        with self.lock:
            f = self.pending.get(sid)
            return f is not None and f.done() and not f.cancelled()

    def poll(self, sid):
        with self.lock:
            f = self.pending.get(sid)
            return f is not None and f.done()

    def lookup(self, seq, lookup_id=None):
        # Admission still reaches this after its defer window. A pending Store
        # query is a non-answer, not a reason to block the scheduler or a miss.
        sid = lookup_id or str(seq.id)
        self.submit(seq, sid)
        with self.lock:
            f = self.pending.get(sid)
        if f is None or not f.done():
            return None
        try:
            result = f.result()
        except Exception as exc:  # noqa: BLE001
            self._warn_failure("lookup", "answer unavailable", exc)
            result = None
        with self.lock:
            if self.pending.get(sid) is f and f.done():
                self.pending.pop(sid)
                self._pending_seqs.pop(sid, None)
                self._pending_tokens.pop(sid, None)
        return result

    def clear_lookup_status(self, sid):
        with self.lock:
            self.asked_at.pop(sid, None)
            f = self.pending.pop(sid, None)
            self._pending_seqs.pop(sid, None)
            self._pending_tokens.pop(sid, None)
            self._found_images.pop(sid, None)
            self._keeper_images.pop(sid, None)
            if f is not None:
                f.cancel()
            self.discarded.discard(sid)
            self.discarded_hits.pop(sid, None)

    def discard(self, sid):
        with self.lock:
            if sid in self.pending:
                self.discarded.add(sid)
        self.pump()

    def pop_discarded_hits(self):
        self.pump()
        with self.lock:
            hits, self.discarded_hits = self.discarded_hits, {}
            return hits

    def peek(self, sid, *, seq=None):
        """``(hit, asked_at)`` of `sid`'s answered lookup the scheduler has not
        taken, without taking it; None if there is none or it hit nothing."""
        with self.lock:
            if seq is not None and self._pending_seqs.get(sid) is not seq:
                return None
            f = self.pending.get(sid)
            asked_at = self.asked_at.get(sid)
        if f is None or asked_at is None or not f.done() or f.cancelled():
            return None
        try:
            hit = f.result()
        except Exception:  # noqa: BLE001  # `lookup` reports it when taken
            return None
        return (int(hit), asked_at) if hit else None

    # -- the lease keeper (``ATOM_STORE_LEASE_KEEPER``) ------------------------
    def start_keeper(self) -> None:
        """Renew waiting requests' read leases on a worker of its own.

        Group requests under KEEP_KEYS_PER_CALL per pool. A larger request
        is served alone, as its ordinary pre-dispatch renewal would be.
        """
        if self._keeper is None:
            self._keeper = _Keeper()

    def keep_submit(self, items, *, gate: bool = False) -> int:
        """Queue keeper ``items``, ``(sid, ...)`` as `_StoreLookup.keep` takes
        them, one per sid (the newest); a ``gate`` item goes ahead of the
        window's, and a window call still waiting for the slot (its own,
        maybe) then ranks as a gate's. Returns how many sids were not queued
        or running yet."""
        keeper = self._keeper
        added = 0
        with keeper.lock:
            if self.closed:
                return 0
            keeper.urgent = keeper.urgent or gate
            for item in items:
                sid = item[0]
                if sid in keeper.running:
                    continue
                if sid in keeper.queued:
                    keeper.queued[sid] = item
                    if gate and sid in keeper.window:
                        keeper.window.remove(sid)
                        keeper.gate.append(sid)
                    continue
                if len(keeper.queued) + len(keeper.running) >= self.capacity:
                    continue
                keeper.queued[sid] = item
                (keeper.gate if gate else keeper.window).append(sid)
                added += 1
            if keeper.queued and not keeper.active:
                keeper.active = keeper.executor.submit(self._keep_loop) is not None
        if gate:
            self.backend_slot.age_window()
        return added

    def _keep_loop(self) -> None:
        keeper = self._keeper
        while True:
            with keeper.lock:
                if self.closed or not keeper.queued:
                    keeper.active = False
                    return
                gate = bool(keeper.gate)
                keeper.urgent = False
                fifo = keeper.gate if gate else keeper.window
                group, budget = [], None
                while fifo:
                    cost, renewal = self._keep_cost(keeper.queued[fifo[0]])
                    if budget is None:
                        budget = min(KEEP_KEYS_PER_CALL, renewal)
                    elif cost > budget:
                        break
                    sid = fifo.popleft()
                    group.append(keeper.queued.pop(sid))
                    keeper.running[sid] = None  # stamped once it holds the slot
                    budget -= cost
            kept, sent, started = {}, 0, None
            try:
                order = _BackendSlot.GATE if gate else _BackendSlot.WINDOW
                with self.backend_slot.take(order=order, urgent=lambda: keeper.urgent):
                    with keeper.lock:
                        started = time.monotonic()
                        keeper.running.update((item[0], started) for item in group)
                    kept, sent = self.backend.keep(group)
            except Exception as exc:  # noqa: BLE001  # no answer: renewed at dispatch
                self._warn_failure("lease keeper call", "renewed at dispatch", exc)
            with keeper.lock:
                for item in group:
                    keeper.running.pop(item[0], None)
                    if item[0] not in keeper.retired and not self.closed:
                        keeper.done[item[0]] = kept.get(item[0], KEEP_FAILED)
                    keeper.retired.discard(item[0])
                keeper.stats["keep_calls"] += 1
                keeper.stats["keep_keys"] += sent
                if started is not None:
                    elapsed = time.monotonic() - started
                    keeper.stats["keep_us"] += int(elapsed * 1e6)
            try:
                _lookup_answered(None)
                _ring_kv_progress(None)
            except Exception:
                logger.exception("Mooncake Store keeper progress notification failed")

    def _keep_cost(self, item) -> tuple[int, int]:
        """`_StoreLookup.keep_cost`; a full call's budget if it fails, so the
        item goes alone and the keeper keeps running."""
        try:
            return self.backend.keep_cost(item)
        except Exception:  # an estimate only
            logger.debug("lease keeper: no key cost for %r", item[0], exc_info=True)
            return KEEP_KEYS_PER_CALL, KEEP_KEYS_PER_CALL

    def keep_take(self):
        """The keeper's answers since the last take, by sid: a `KeptLease`, or
        `KEEP_FAILED` where its call raised or no pool answered."""
        keeper = self._keeper
        with keeper.lock:
            done, keeper.done = keeper.done, {}
        return done

    def keep_stats(self) -> dict[str, int]:
        """The keeper's calls, keys sent and microseconds since the last read."""
        keeper = self._keeper
        with keeper.lock:
            stats = dict(keeper.stats)
            keeper.stats = dict.fromkeys(stats, 0)
        return stats

    def keep_outstanding(self, sid) -> bool:
        """Whether `sid` is queued for, or in, a keeper call."""
        keeper = self._keeper
        with keeper.lock:
            return sid in keeper.queued or sid in keeper.running

    def keep_stuck(self) -> bool:
        """Whether a keeper call has held the backend longer than
        `RENEW_TIMEOUT_S`: a renewal now would wait for it past its own bound."""
        keeper = self._keeper
        now = time.monotonic()
        with keeper.lock:
            return any(
                at is not None and now - at > RENEW_TIMEOUT_S
                for at in keeper.running.values()
            )

    def keep_forget(self, sid) -> None:
        """Drop a request's queued item and discard its in-flight answer."""
        keeper = self._keeper
        with keeper.lock:
            if keeper.queued.pop(sid, None) is not None:
                (keeper.gate if sid in keeper.gate else keeper.window).remove(sid)
            keeper.done.pop(sid, None)
            if sid in keeper.running:
                keeper.retired.add(sid)

    def _renew(self, seq, start, end, images=()):
        with self.backend_slot.take(renewal=True):
            if images:
                return self.backend.renew(seq, start, end, images)
            return self.backend.renew(seq, start, end)

    def _renew_keys(self, keys):
        with self.backend_slot.take(renewal=True):
            return self.backend.renew_keys(keys)

    def _renewal_done(self, _future) -> None:
        self._renewing = False

    def renew(self, seq, start, end, images=()):
        """Renew the read leases of tokens ``[start, end)``, and of ``images``
        (a joint load's state image keys) in the same RPC; 0 if it is not done
        in time.

        Runs on the renewal executor, ahead of any queued lookup. The scheduler
        thread waits at most `RENEW_TIMEOUT_S` for it, and skips renewal while
        an earlier one is still stuck behind a slow RPC.
        The load goes ahead whatever the answer (its all-or-nothing get fails on
        a chunk the Store lost and the request is prefilled), so a renewal that
        is late costs a lease, never correctness.
        """
        if self._renewing:
            return 0
        self._renewing = True
        future = self.renew_executor.submit(self._renew, seq, start, end, images)
        future.add_done_callback(self._renewal_done)
        try:
            return future.result(timeout=RENEW_TIMEOUT_S)
        except FutureTimeout:
            future.cancel()
            logger.warning(
                "Mooncake Store lease renewal for seq=%s did not finish in %.1fs; "
                "the load is dispatched without it",
                seq.id,
                RENEW_TIMEOUT_S,
            )
            return 0

    def renew_async(self, sid, ident, make_keys):
        """Renew `sid`'s keys on the renewal executor; scheduler thread only.

        `ident` names the keys: a ticket with the same `ident` is polled, and
        the keys, `make_keys()`, are built only to submit.

        "pending" while the renewal (queued or running) has not finished and was
        submitted less than `RENEW_TIMEOUT_S` ago.
        Anything else lets the load go ahead, as after the synchronous `renew`:
        "ready" for an answered renewal (judged by `done()` first, however late
        it is polled), else the reason the answer is missing: "timeout",
        "error", "cancelled", "rejected" (queue full or executor closed) or
        "renewal_busy" (a retired renewal still occupies the worker).
        """
        ticket = self._renewals.get(sid)
        if ticket is not None and ticket[0] != ident:
            self.cancel_renewal(sid)
            ticket = None
        if ticket is None:
            self._stuck_renewals = [f for f in self._stuck_renewals if not f.done()]
            if self._stuck_renewals:
                return "renewal_busy"
            keys = make_keys()
            future = self.renew_executor.submit(self._renew_keys, keys)
            if future is None or future.cancelled():
                return "rejected"
            # The load it holds back can leave now: wake an engine holding its
            # step for it (`load_wait.OffloadLoadWait`); a no-op otherwise.
            future.add_done_callback(_ring_kv_progress)
            ticket = self._renewals[sid] = (ident, future, time.monotonic())
            # A renewal stalled to its timeout releases the load too: wake
            # the engine then as well.
            self._renewal_alarm.arm(future, RENEW_TIMEOUT_S)
        _, future, submitted = ticket
        if future.done():
            del self._renewals[sid]
            if future.cancelled():
                return "cancelled"
            exc = future.exception()
            if exc is not None:
                self._warn_failure(
                    "lease renewal", "the load is dispatched without it", exc
                )
                return "error"
            return "ready"
        if time.monotonic() - submitted >= RENEW_TIMEOUT_S:
            self.cancel_renewal(sid)
            return "timeout"
        return "pending"

    def cancel_renewal(self, sid):
        """Retire `sid`'s renewal; a running RPC cannot be stopped, so its
        future is kept until it returns and later loads skip renewal."""
        ticket = self._renewals.pop(sid, None)
        if ticket is not None and not ticket[1].cancel() and not ticket[1].done():
            self._stuck_renewals.append(ticket[1])

    def close(self):
        with self.lock:
            self.closed = True
            for f in self.pending.values():
                f.cancel()
            self.pending.clear()
            self._pending_seqs.clear()
            self._pending_tokens.clear()
            self._found_images.clear()
            self._keeper_images.clear()
        # Daemon workers: a hung Store RPC does not hold engine exit.
        self.executor.shutdown()
        self.renew_executor.shutdown()
        self._renewal_alarm.close()
        if self._keeper is not None:
            with self._keeper.lock:
                self._keeper.queued.clear()
                self._keeper.gate.clear()
                self._keeper.window.clear()
                self._keeper.done.clear()
            self._keeper.executor.shutdown()
        # And the backend's own workers (the Store's per-pool lookups).
        if self.backend is not None:
            self.backend.close()
