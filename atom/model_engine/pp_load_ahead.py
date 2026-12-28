# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""``ATOM_PP_LOAD_AHEAD``: a later pipeline stage starts its tier loads when the
head's metadata arrives, not after the passes queued in front of it.

A later stage handles the head's metadata strictly in order, one forward RPC at
a time, and a step's loads leave with that step's metadata. So a load waits on
stage r for every pass the stage has not launched yet: the stages of one group
of loads start one pass time apart, and behind a pass that is slow to launch
they start one after the other, although each loads its own layers over its own
NIC. `LoadAhead` reads the metadata on a thread of its own and hands a step's
loads to the runner at once, over the side channel the runner reads while it is
inside a forward (`AsyncIOProc.recv_side_kv`). Everything else of the step --
the pass, saves, state stores, touches, P/D sends -- stays in order.

The order also protects memory. The head hands a block or a state slot to the
next request as soon as it is done with it and relies on each stage to run what
it was sent before: a pass still queued here (an aborted request's next chunk,
a checkpoint copy out of units evicted since) may read or write what a later
load fills. A load therefore goes ahead only if no batch in front of it on this
stage touches its targets (`_touched_by`); otherwise it stays where it was. A
batch counts as in front until its forward RPC has returned, which is when an
in-order load would have started. From there on nothing changes: a KV unpack
runs on the forward's stream, behind every pass launched before it.
"""

from __future__ import annotations

import logging
import queue
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import replace
from typing import NamedTuple

import numpy as np

from atom.kv_transfer.disaggregation.multi.multi_connector import (
    MultiConnectorMetadata,
)
from atom.kv_transfer.offload.metadata import LMCacheOffloadMetadata, LMCacheReqMeta
from atom.utils import envs

logger = logging.getLogger("atom")

_READ_POLL_MS = 100
_NO_BLOCKS = np.empty(0, dtype=np.int32)


class _Touched(NamedTuple):
    """KV blocks (PAGE units included) and state slots a batch may use."""

    blocks: np.ndarray
    slots: frozenset[int]


def _touched_by(batch) -> _Touched:
    """Everything `batch` may read or write on this stage: its requests' whole
    block tables and state slots, and the state copies it runs first."""
    ops = batch.state_maintenance_ops
    blocks = [np.array(table, dtype=np.int32) for table in batch.block_tables]
    blocks += [np.array(ids, dtype=np.int32) for ids in ops.block_copies]
    blocks.append(np.array(batch.remote_kv_block_ids, dtype=np.int32))
    slots = {slot for group in batch.state_slots for slot in group}
    slots.update(batch.state_fork_srcs)
    slots.update(slot for saves in batch.state_save_all for slot, _position in saves)
    slots.update(slot for pair in ops.relocations for slot in pair)
    for op in ops.checkpoint_stores:
        slots.update((op.src_slot, op.scratch_slot, op.step_slot))
        blocks.append(np.array(op.unit_ids, dtype=np.int32))
    for op in ops.checkpoint_restores:
        slots.add(op.dst_slot)
        blocks.append(np.array(op.unit_ids, dtype=np.int32))
    return _Touched(np.concatenate(blocks), frozenset(slots - {-1}))


class _InUse:
    """What the batches in front of a step touch, as one lookup."""

    def __init__(self, ahead: list[_Touched]) -> None:
        blocks = np.concatenate([_NO_BLOCKS, *(touched.blocks for touched in ahead)])
        self._blocks = np.zeros(int(blocks.max(initial=-1)) + 1, dtype=bool)
        self._blocks[blocks] = True
        self._slots = frozenset().union(*(touched.slots for touched in ahead))

    def holds(self, blocks: np.ndarray, slot: int | None) -> bool:
        known = blocks[blocks < self._blocks.size]
        return slot in self._slots or bool(self._blocks[known].any())


def _load_targets(req: LMCacheReqMeta, block_tokens: int) -> np.ndarray:
    """The blocks a KV load writes. Those below its HBM prefix are shared with
    running requests and only read, by others."""
    spec = req.load_spec
    end = spec.transfer_end_tokens
    end = spec.lmcache_cached_tokens if end is None else end
    first = int(spec.hbm_cached_tokens) // block_tokens
    return np.array(req.block_ids[first : -(-int(end) // block_tokens)], dtype=np.int32)


def take_loads(meta, in_use: _InUse, block_tokens: int):
    """Take the tier loads that may go ahead out of `meta`; their own metadata,
    or None when there are none.

    A request's KV load and state load leave together: the worker parks the pair
    until both have reported (`_JointPark`), and arms it from one metadata.
    """
    subs = getattr(meta, "metas", None)
    if subs is not None:
        early = [take_loads(sub, in_use, block_tokens) for sub in subs]
        return MultiConnectorMetadata(early) if any(early) else None
    if not isinstance(meta, LMCacheOffloadMetadata):
        return None

    targets: dict = {}
    stay = set()
    for req in meta.requests:
        if req.load_spec is None:
            continue
        targets[req.req_id] = (_load_targets(req, block_tokens), None)
        if req.native_state is not None or req.slot_load_spec is not None:
            stay.add(req.req_id)  # it also writes state named elsewhere
    for req_id, _hash, slot in meta.state_loads:
        blocks, _ = targets.get(req_id, (_NO_BLOCKS, None))
        targets[req_id] = (blocks, int(slot))
    go = {
        req_id
        for req_id, (blocks, slot) in targets.items()
        if req_id not in stay and not in_use.holds(blocks, slot)
    }
    if not go:
        return None

    early = LMCacheOffloadMetadata()
    # A state load's deadline counts from the head's dispatch, here as in order.
    early.state_dispatched_at = meta.state_dispatched_at
    early.state_dispatch_clock = meta.state_dispatch_clock
    early.state_loads = [load for load in meta.state_loads if load[0] in go]
    meta.state_loads = [load for load in meta.state_loads if load[0] not in go]
    in_order = []
    for req in meta.requests:
        if req.load_spec is None or req.req_id not in go:
            in_order.append(req)
        elif req.save_spec is None:
            early.requests.append(req)
        else:
            early.requests.append(replace(req, save_spec=None))
            in_order.append(replace(req, load_spec=None))
    meta.requests = in_order
    return early


def _count_loads(meta) -> int:
    """Requests with a tier load in `meta`."""
    if (subs := getattr(meta, "metas", None)) is not None:
        return sum(map(_count_loads, subs))
    if not isinstance(meta, LMCacheOffloadMetadata):
        return 0
    loads = {req.req_id for req in meta.requests if req.load_spec is not None}
    return len(loads | {req_id for req_id, _hash, _slot in meta.state_loads})


class LoadAhead:
    """A later stage's metadata reader: the stage loop takes each batch from
    `recv_metadata`, in the order the head sent them, and calls `launched` once
    per batch when it is done with it.

    `held` says that the engine runs nothing (a pause, a KV change): the loads
    of a batch that arrives then stay in order.
    """

    def __init__(
        self,
        transport,
        send_side_kv: Callable[[object], None],
        block_tokens: int,
        rank: int,
        held: Callable[[], bool] = lambda: False,
    ) -> None:
        self._transport = transport
        self._send_side_kv = send_side_kv
        self._block_tokens = block_tokens
        self._rank = rank
        self._held = held
        self._received: queue.SimpleQueue = queue.SimpleQueue()
        # What each batch received and not yet launched touches, oldest first.
        self._ahead: deque[_Touched] = deque()
        self._lock = threading.Lock()
        self._stop = threading.Event()
        # The metadata and side-channel sockets are this thread's from here on.
        self._thread = threading.Thread(
            target=self._read, name="pp-load-ahead", daemon=True
        )
        self._thread.start()

    # -- the stage loop's side ---------------------------------------------------
    def recv_metadata(self, timeout_ms: int | None = None):
        """The next batch, None on timeout, as `PPStageTransport.recv_metadata`.
        Raises what ended the reader."""
        try:
            batch, note, error = self._received.get(
                timeout=None if timeout_ms is None else timeout_ms / 1000
            )
        except queue.Empty:
            return None
        if error is not None:
            raise RuntimeError("the PP metadata reader failed") from error
        if note is not None:
            received_at, went, passes = note
            # Now is when an in-order stage would have started these loads.
            logger.info(
                "[PP-LOAD-AHEAD] rank=%d loads=%d in_order=%d passes_ahead=%d "
                "started_earlier_ms=%.1f",
                self._rank,
                went,
                _count_loads(batch.connector_meta_output),
                passes,
                (time.monotonic() - received_at) * 1000,
            )
        return batch

    def launched(self) -> None:
        """The oldest batch is launched: a later load runs behind it anyway."""
        with self._lock:
            self._ahead.popleft()

    def close(self) -> None:
        self._stop.set()
        self._thread.join()

    # -- the reader thread -------------------------------------------------------
    def _read(self) -> None:
        try:
            while not self._stop.is_set():
                batch = self._transport.recv_metadata(timeout_ms=_READ_POLL_MS)
                if batch is not None:
                    note = self._start_loads(batch)
                    with self._lock:
                        self._ahead.append(_touched_by(batch))
                    self._received.put((batch, note, None))
        except BaseException as exc:
            logger.exception("[PP-LOAD-AHEAD] rank=%d stops reading", self._rank)
            self._received.put((None, None, exc))  # raised by the stage loop

    def _start_loads(self, batch) -> tuple | None:
        """Send `batch`'s loads to the runner, except those that must wait."""
        meta = batch.connector_meta_output
        if not _count_loads(meta) or self._held():
            return None
        received_at = time.monotonic()
        with self._lock:
            ahead = list(self._ahead)  # it only shrinks meanwhile
        early = take_loads(meta, _InUse(ahead), self._block_tokens)
        if early is not None:
            self._send_side_kv(early)
        if not envs.OFFLOAD_PROFILE:
            return None
        return received_at, _count_loads(early), len(ahead)
