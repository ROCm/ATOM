# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Superseded objects queued for removal from the Mooncake Store, one non-force
batch at a time on a daemon thread, retried after a refused removal (-706, a
read lease), with live generations keeping a batch out from removing an object
made live again.

Everything that mutates the queue or the generations does so under the
remover's own lock; callers use the locked methods (`submit`, `cancel_keys`,
`send`, `note`, `close`). Right before a batch reaches the Store its keys are
filtered under the lock against the current generations: a key stored or
loaded again in the meantime is never sent to `remove_many`. The window is the
batch's Store round trip: a key stored again while `remove_batch` runs may
still be removed, and such a `REMOVED` entry is not counted in `removed`."""

from __future__ import annotations

import logging
import threading
import time
from collections import OrderedDict
from enum import IntEnum

from atom.kv_transfer.offload.mooncake_store import client as store_client
from atom.kv_transfer.offload.mooncake_store.superseded_images import RETENTION_CAP

logger = logging.getLogger("atom")


class RemoveOutcome(IntEnum):
    """How one removal batch's entry ended: the object is gone (`REMOVED`), the
    removal cannot be retried (`TERMINAL`), it was refused (retried after a
    delay, bounded), or refused for a reader's read lease (`LEASED`)."""

    REMOVED = 0
    TERMINAL = 1
    REFUSED = 2
    LEASED = 3


def store_code_outcome(code: int) -> RemoveOutcome:
    """The one classification of a Store removal code (`0` removed,
    `OBJECT_NOT_FOUND` already gone, `OBJECT_HAS_LEASE` under a read lease,
    anything else refused)."""
    if code == 0 or code == store_client.OBJECT_NOT_FOUND:
        return RemoveOutcome.REMOVED
    if code == store_client.OBJECT_HAS_LEASE:
        return RemoveOutcome.LEASED
    return RemoveOutcome.REFUSED


def store_codes_outcome(codes) -> RemoveOutcome:
    """The outcome of one object made of several Store keys (its objects share
    one group): gone only when every key is gone, leased if any key is."""
    outcomes = [store_code_outcome(int(code)) for code in codes]
    if outcomes and all(outcome is RemoveOutcome.REMOVED for outcome in outcomes):
        return RemoveOutcome.REMOVED
    if RemoveOutcome.LEASED in outcomes:
        return RemoveOutcome.LEASED
    return RemoveOutcome.REFUSED


class DeferredRemover:
    """`remove_batch(batch)` runs on the worker over `(key, value, generation)`
    entries and returns one `RemoveOutcome` per entry.

    The key's live generation is bumped only by a `cancel` of a key the remover
    actually holds (queued, delayed, or in an in-flight batch), so reviving a
    key outside the remover costs nothing. Filters the batch against the live
    generations right before `remove_batch`."""

    def __init__(
        self,
        remove_batch,
        executor,
        on_done,
        warn_failed,
        warn_no_thread,
        clock=time.monotonic,
        queue_cap=4096,
        retry_s=13.0,
        max_retries=2,
    ):
        self._lock = threading.RLock()
        self.queue, self.attempts, self.batches = {}, {}, {}
        self.retry, self.live_gen = OrderedDict(), OrderedDict()
        # In-flight batch keys, reference-counted per batch (O(1) `_holds_locked`).
        self._inflight_keys: dict = {}
        self.executor = self.inflight = None
        self.closed = self.warned = False
        self.removed = self.refused = self.leased = 0
        self.dropped = self.retried = 0
        self._remove_batch = remove_batch
        self._new_executor, self._on_done = executor, on_done
        self._warn_failed, self._warn_no_thread = warn_failed, warn_no_thread
        self._clock, self.queue_cap, self.retry_s = clock, queue_cap, retry_s
        self.max_retries = max_retries

    # -- locked queue mutations ---------------------------------------------
    def cancel_keys(self, keys) -> None:
        with self._lock:
            for key in keys:
                self._cancel_locked(key)

    def submit(self, enqueues=(), cancels=()) -> bool:
        """Under one lock: promote due retries, enqueue the new removals, and
        cancel the keys made live again. Returns whether anything is queued or
        delayed for the next send."""
        with self._lock:
            self._promote_locked()
            for key, value in enqueues:
                self._enqueue_locked(key, value)
            for key in cancels:
                self._cancel_locked(key)
            return bool(self.queue or self.retry)

    def has_pending(self) -> bool:
        """Whether any removal is queued, waiting for retry, or currently in flight."""
        return bool(self.queue or self.retry or self.batches)

    def _cancel_locked(self, key) -> None:
        if not self._holds_locked(key):
            return
        self.live_gen[key] = self.live_gen.pop(key, 0) + 1
        while len(self.live_gen) > RETENTION_CAP:
            self.live_gen.popitem(last=False)
        for mapping in (self.queue, self.retry, self.attempts):
            mapping.pop(key, None)

    def _holds_locked(self, key) -> bool:
        return (
            key in self.queue
            or key in self.retry
            or key in self.attempts
            or key in self._inflight_keys
        )

    def _enqueue_locked(self, key, value=None) -> None:
        self.retry.pop(key, None)
        self.attempts.pop(key, None)
        if len(self.queue) < self.queue_cap:
            self.queue[key] = value
        else:
            self.dropped += 1

    def _promote_locked(self) -> None:
        now = self._clock()
        while self.retry:
            key, (value, due) = next(iter(self.retry.items()))
            if due > now:
                break
            self.retry.popitem(last=False)
            if len(self.queue) >= self.queue_cap:
                self.dropped += 1
                self.attempts.pop(key, None)
            else:
                self.queue[key] = value

    # -- the batch out ------------------------------------------------------
    def send(self) -> None:
        with self._lock:
            self._promote_locked()
            if self.closed or not self.queue:
                return
            if self.inflight is not None and not self.inflight.done():
                return
            batch = [
                (key, value, self.live_gen.get(key, 0))
                for key, value in self.queue.items()
            ]
            self.queue.clear()
            try:
                if self.executor is None:
                    self.executor = self._new_executor()
                future = self.executor.submit(self._run_batch, batch)
            except RuntimeError:
                self.closed = True
                self.dropped += len(batch)
                self._drop(batch)
                logger.warning(self._warn_no_thread, exc_info=True)
                return
            if future is None:
                self._drop(batch)
                return
            self.inflight = future
            self.batches[future] = batch
            self._hold_inflight(batch)
        future.add_done_callback(self._on_done)

    def _hold_inflight(self, batch) -> None:
        for key, _value, _generation in batch:
            self._inflight_keys[key] = self._inflight_keys.get(key, 0) + 1

    def _release_inflight(self, batch) -> None:
        for key, _value, _generation in batch:
            count = self._inflight_keys.get(key, 0) - 1
            if count > 0:
                self._inflight_keys[key] = count
            else:
                self._inflight_keys.pop(key, None)

    def _run_batch(self, batch):
        """Filter out the keys whose generation moved in the meantime, then
        hand the surviving entries to `remove_batch`."""
        with self._lock:
            live = [
                entry for entry in batch if self.live_gen.get(entry[0], 0) == entry[2]
            ]
        if not live:
            return [], []
        return live, list(self._remove_batch(live))

    def note(self, future) -> bool:
        if future.cancelled():
            with self._lock:
                batch = self.batches.pop(future, None)
                if batch is not None:
                    self._release_inflight(batch)
                    self._drop(batch)
            return False
        failure = future.exception()
        result = future.result() if failure is None else None
        with self._lock:
            batch = self.batches.pop(future, None)
            if batch is None:
                return False  # already noted (the done callback ran first)
            self._release_inflight(batch)
            if failure is None:
                self._apply(*result)
            else:
                self._drop(batch)
        if failure is not None and not self.warned:
            self.warned = True
            logger.warning(self._warn_failed, exc_info=failure)
        return True

    def _drop(self, batch) -> None:
        for key, _value, _generation in batch:
            self.attempts.pop(key, None)
            self.retry.pop(key, None)

    def _apply(self, batch, outcomes) -> None:
        now = self._clock()
        for (key, value, generation), kind in zip(batch, outcomes):
            kind = RemoveOutcome(kind)
            if kind in (RemoveOutcome.REMOVED, RemoveOutcome.TERMINAL):
                if kind is RemoveOutcome.TERMINAL:
                    self.refused += 1
                elif self.live_gen.get(key, 0) == generation:
                    # Stored again while the batch was in the Store: it is
                    # removed already, but not counted as a reclaim.
                    self.removed += 1
                if key is not None:
                    self.attempts.pop(key, None)
                    self.retry.pop(key, None)
                continue
            self.refused += 1
            if kind is RemoveOutcome.LEASED:
                self.leased += 1
            if key is None:
                continue
            attempts = self.attempts.get(key, 0)
            if self.live_gen.get(key, 0) != generation or attempts >= self.max_retries:
                self.attempts.pop(key, None)
                self.retry.pop(key, None)
                continue
            self.retry.setdefault(key, (value, now + self.retry_s))
            self.attempts[key] = attempts + 1
            self.retried += 1
            while len(self.retry) > self.queue_cap:
                self.attempts.pop(self.retry.popitem(last=False)[0], None)
                self.dropped += 1

    def close(self) -> None:
        with self._lock:
            self.closed = True
            executor, self.executor = self.executor, None
        if executor is not None:
            executor.shutdown()
