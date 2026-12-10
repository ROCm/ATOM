# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Where a tier transfer's device copies run, and what orders them.

A tier load copies bytes from registered staging memory into KV blocks or an
Active Slot; a KDA image store copies a checkpoint into staging. Two places
to run them:

* ``forward``: the forward's stream. Ordered after every forward queued
  before the copy by the stream itself, and after none queued later -- but a
  copy also waits behind every forward queued before *it*, so under load each
  copy waits out the forward backlog of the moment, and a thread that waits
  for its copy waits with it.
* ``copy``: a stream of the copying thread's own (`stream`). Ordered by
  events: where the transfer is dispatched, on the thread that queues the
  forwards, `dispatch_fence` records an event behind every forward queued so
  far -- the ones that may still touch the destination (its previous owner's
  last forwards) -- and the copy stream waits for it on the device
  (`order_after`) before the transfer's first copy. Forwards queued after the
  dispatch cannot touch the destination: its request is parked until the
  transfer reports. The copying thread host-waits only on events of its own
  stream (`atom_lmcache_staging.mark_submitted_work` / `wait_marked_work`),
  never on the forward's stream, and a transfer reports only after its
  copies are done, so the forward that reads the bytes is issued after they
  landed, on every PP stage, without the forward stream ever waiting.

Neither the dispatch fence nor a copy holds the thread that enqueued it: a
copy's completion -- releasing the staging it reads, reporting its transfer
-- is the `CopyReaper`'s, a thread that waits for each copy's event in turn.
The enqueuing thread moves on to its next get at once; the staging memory
(slots, lanes) is what holds it back, and it is freed when the copy out of it
is done.

On a host device both are plain synchronous copies, completed inline.
"""

from __future__ import annotations

import logging
import threading
from collections import deque
from collections.abc import Callable
from typing import Any

import torch

from atom.kv_transfer.offload import atom_lmcache_staging

logger = logging.getLogger("atom")

COPY = "copy"
FORWARD = "forward"


class CopyReaper:
    """Runs each copy's completion once the copy is done, off the copying
    threads.

    `submit` takes an event (`atom_lmcache_staging.mark_submitted_work`) and
    a callback; one daemon thread host-waits for the events in submission
    order and calls each callback with whether its wait returned, never
    before. A copy already done (no event) completes inline. Copies of one
    worker are dispatched behind fences in step order, so waiting for them
    in order delays a completion by little. The callbacks must not raise and
    must not wait for another copy.
    """

    def __init__(self, label: str = "offload") -> None:
        self._label = label
        self._cond = threading.Condition()
        self._pending: deque[tuple[Any, Callable[[bool], None]]] = deque()
        self._thread: threading.Thread | None = None
        self._closed = False

    def submit(self, mark: Any, on_done: Callable[[bool], None]) -> None:
        """Call ``on_done(ok)`` once the work behind ``mark`` is done; at
        once, on this thread, when there is no ``mark``."""
        if mark is None:
            try:
                on_done(True)
            except Exception:  # as the reaper thread does
                logger.exception("%s: a copy's completion raised", self._label)
            return
        with self._cond:
            if self._closed:
                raise RuntimeError(f"{self._label}: the copy reaper is closed")
            self._pending.append((mark, on_done))
            if self._thread is None:
                self._thread = threading.Thread(
                    target=self._run, name=f"{self._label}-copy-reaper", daemon=True
                )
                self._thread.start()
            self._cond.notify_all()

    def pending(self) -> int:
        """Copies submitted and not yet completed."""
        with self._cond:
            return len(self._pending)

    def drain(self) -> None:
        """Block until every copy submitted so far has completed."""
        with self._cond:
            while self._pending:
                self._cond.wait()

    def close(self) -> None:
        """Complete what is pending, then stop the thread."""
        with self._cond:
            self._closed = True
            self._cond.notify_all()
            thread = self._thread
        if thread is not None:
            thread.join()

    def _run(self) -> None:
        while True:
            with self._cond:
                while not self._pending and not self._closed:
                    self._cond.wait()
                if not self._pending:
                    return
                mark, on_done = self._pending[0]
            ok = True
            try:
                atom_lmcache_staging.wait_marked_work(mark)
            except Exception:  # the callback is told
                ok = False
                logger.exception("%s: waiting for a copy failed", self._label)
            try:
                on_done(ok)
            except Exception:  # one completion cannot stop the rest
                logger.exception("%s: a copy's completion raised", self._label)
            with self._cond:
                self._pending.popleft()
                self._cond.notify_all()


class TierCopyStream:
    """One worker's choice of stream for its tier copies, its per-thread copy
    streams, and the reaper that completes the copies."""

    def __init__(
        self,
        device: torch.device | str,
        *,
        dedicated: bool,
        forward_stream: Callable[[], Any] | None,
        label: str = "offload",
    ) -> None:
        self.device = torch.device(device)
        # Only a device has streams; a host copy is synchronous either way.
        self.dedicated = bool(dedicated) and self.device.type == "cuda"
        self._forward_stream = forward_stream
        self._tls = threading.local()
        self.reaper = CopyReaper(label)

    def complete_after(self, stream: Any, on_done: Callable[[bool], None]) -> None:
        """Call ``on_done(ok)`` once the copies enqueued on ``stream`` so far
        are done, without waiting for them here (`CopyReaper`). No stream:
        the copies are done (a host copy, or one that fenced itself)."""
        mark = (
            None if stream is None else atom_lmcache_staging.mark_submitted_work(stream)
        )
        self.reaper.submit(mark, on_done)

    def close(self) -> None:
        """Complete every copy still pending, then stop the reaper."""
        self.reaper.close()

    @property
    def mode(self) -> str:
        """``copy`` or ``forward``: what the startup logs name."""
        return COPY if self.dedicated else FORWARD

    def forward_stream(self) -> Any:
        """The forward's stream as the worker last heard of it, else the
        calling thread's current stream (the forward's, on the thread that
        dispatches)."""
        stream = self._forward_stream() if self._forward_stream else None
        if stream is None and self.device.type == "cuda":
            stream = torch.cuda.current_stream(self.device)
        return stream

    def dispatch_fence(self) -> Any:
        """An event behind every forward queued so far on the forward's stream.

        Called where a step's transfers are dispatched (``start_load_kv``), on
        the thread that queues the forwards. None where the copies run on the
        forward's stream, which orders them by itself, or on the host.
        """
        if not self.dedicated:
            return None
        with torch.cuda.device(self.device):
            fence = torch.cuda.Event()
            fence.record(self.forward_stream())
        return fence

    def stream(self) -> Any:
        """The stream the calling thread's copies run on: its own copy
        stream, made on first use, or the forward's. None on the host.

        A copy stream is also made the calling thread's current stream, so
        whatever a copy's library calls enqueue without naming a stream --
        an upload, an allocation's first use -- lands there too, never on
        the stream the forward runs on (the device's default stream, unless
        the runner picks another).
        """
        if self.device.type != "cuda":
            return None
        if not self.dedicated:
            return self.forward_stream()
        stream = getattr(self._tls, "stream", None)
        if stream is None:
            stream = torch.cuda.Stream(device=self.device)
            self._tls.stream = stream
        torch.cuda.set_stream(stream)
        return stream

    @staticmethod
    def order_after(stream: Any, fence: Any) -> None:
        """Device-side: ``stream`` runs nothing it takes from now on before
        ``fence`` has passed. No host wait."""
        if stream is not None and fence is not None:
            stream.wait_event(fence)

    def run(self, launch: Callable[[], None], *, fence: Any = None) -> None:
        """Run ``launch``'s copies on the calling thread's stream, after
        ``fence``, and return once they are done (a host wait on that
        stream's own event)."""
        stream = self.stream()
        if stream is None:
            launch()
            return
        with torch.cuda.device(self.device):
            self.order_after(stream, fence)
            with torch.cuda.stream(stream):
                launch()
            done = atom_lmcache_staging.mark_submitted_work(stream)
        atom_lmcache_staging.wait_marked_work(done)


__all__ = ["COPY", "FORWARD", "CopyReaper", "TierCopyStream"]
