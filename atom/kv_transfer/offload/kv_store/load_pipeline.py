# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""How a load's windows wait for their in-place unpacks.

:class:`SerialLoads` (``ATOM_STORE_LOAD_PIPELINE=0``, the default) is the
serial loop: every unpack is fenced and its slots released before the next
get, and the taint marker is looked for before every get.
:class:`PipelinedLoads` (``1``) queues each unpack on the forward stream
behind an event and starts the next get at once; a queued unpack's slots
return once its event completed, and the load waits for every one of them
before it reports, so the blocks it wrote are idle when it is reported, as
after the serial fence.
"""

from __future__ import annotations

import logging
import threading
import time
from collections import deque
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from atom.kv_transfer.offload.kv_store.pool import Slot, TransferSlotPool
    from atom.kv_transfer.offload.kv_store.worker import KVStoreOffloadConnector

logger = logging.getLogger("atom")


class SerialLoads:
    """Each window's unpack fenced and its slots released before the next get."""

    fence = True
    looks_before_every_get = True

    def register(self, pool: TransferSlotPool) -> None:
        pass

    def make_room(self, pool: TransferSlotPool) -> float:
        return 0.0

    def settle(self, pool: TransferSlotPool) -> float:
        return 0.0


class PipelinedLoads:
    """Unpacks queued behind events, at most a thread's share of the region.

    The taint marker is looked for before a load's first get only: the look
    after its last get still fails a load a mark could reach; a look before
    every get only stopped it sooner.
    """

    fence = False
    looks_before_every_get = False

    def __init__(self, connector: KVStoreOffloadConnector) -> None:
        self._connector = connector
        self._tls = threading.local()

    def register(self, pool: TransferSlotPool) -> None:
        if self.limit(pool) == 0:
            logger.warning(
                "%s: ATOM_STORE_LOAD_PIPELINE=1 with %d load threads: a "
                "thread's share of the load region holds one window, so its "
                "windows still wait for each other's unpack",
                self._connector.LABEL,
                self._connector.load_workers,
            )

    def limit(self, pool: TransferSlotPool) -> int:
        """Unpacks one load thread may leave queued while it gets its next
        window: the windows of its share of the load region's usable slots,
        less the one it acquires. The threads then never wait on slots they
        hold themselves or on each other's."""
        workers = self._connector.load_workers
        window = pool.window("load", workers)
        share = pool.usable("load") // workers
        return max(0, share // window - 1)

    def pending(self) -> deque:
        """This load thread's queued unpacks: ``(slots, event, owner)``, oldest first."""
        pending = getattr(self._tls, "pending", None)
        if pending is None:
            pending = self._tls.pending = deque()
        return pending

    def queue(self, slots: list[Slot], ticket: tuple[Any, Any]) -> None:
        """Keep ``slots`` until the unpack ``ticket`` = ``(event, owner)`` ran."""
        self.pending().append((slots, *ticket))

    def make_room(self, pool: TransferSlotPool) -> float:
        """Before a get: settle this thread's queue down to its limit."""
        return self._settle(pool, self.limit(pool), self.pending())

    def settle(self, pool: TransferSlotPool) -> float:
        """Wait for every unpack this thread queued and return its slots.
        Every way out of a load passes here, so nothing stays queued."""
        return self._settle(pool, 0, self.pending())

    def _settle(self, pool: TransferSlotPool, keep: int, pending: deque) -> float:
        """Return the slots of every queued unpack the device has run, and wait
        for the oldest ones until at most ``keep`` are left. Milliseconds waited.

        An event that cannot be waited on leaves its slots quarantined.
        """
        waited = 0.0
        while pending:
            slots, done, _owner = pending[0]
            if len(pending) <= keep and not done.query():
                break
            t0 = time.perf_counter()
            try:
                done.synchronize()
            except Exception:  # the slots stay out of use
                logger.exception(
                    "%s: a queued unpack did not fence", self._connector.LABEL
                )
                pool.quarantine(slots, reason="a queued unpack did not fence")
            else:
                pool.release(slots)
            waited += (time.perf_counter() - t0) * 1000
            pending.popleft()
        return waited
