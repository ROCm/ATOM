# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""A PP head's offload loads, sent to every later stage's runner ahead of their
batch, so each stage starts its share as the head publishes it.

The batch still carries every load and names the ones sent ahead
(`fanned_out_loads`); a stage starts each from the first copy it gets. Only load
starts go ahead, and only those no batch in flight can touch (`Footprint`): a
load's unpack may land on a stage's forward stream before such a batch's forward.
"""

from __future__ import annotations

import copy
import logging
import pickle
import threading
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from typing import Any

import torch
import zmq
from prometheus_client import Counter

from atom.kv_transfer.disaggregation.multi.multi_connector import (
    MultiConnectorMetadata,
)
from atom.kv_transfer.offload.metadata import LMCacheOffloadMetadata

logger = logging.getLogger("atom")

# How often the receiver looks up from its socket to see whether it is closed.
_POLL_MS = 100
# What became of each load the head published (`atom:pp_load_fanout_loads`).
LOAD_OUTCOMES = ("sent", "released", "socket_full", "state_busy")


def load_fanout_addr(meta_addr: str) -> str:
    """Where a stage's runner takes the loads sent ahead: beside the endpoint
    its engine core takes the head's batches on (`pp_meta_addrs`)."""
    return f"{meta_addr}-loads"


def load_id(req) -> Any:
    """The identity a load reports under (`OffloadWorkerMixin._load_completion_id`)."""
    return req.load_operation or req.req_id


def offload_metas(meta) -> Iterator[LMCacheOffloadMetadata]:
    """The offload metadata in a step's connector metadata (`multi`: per sub)."""
    if isinstance(meta, LMCacheOffloadMetadata):
        yield meta
    elif isinstance(meta, MultiConnectorMetadata):
        for sub in meta.metas:
            yield from offload_metas(sub)


def _project(meta, offload: Callable, other: Callable):
    if isinstance(meta, LMCacheOffloadMetadata):
        return offload(meta)
    if not isinstance(meta, MultiConnectorMetadata):
        return other(meta)
    out = copy.copy(meta)
    out.metas = [None if m is None else _project(m, offload, other) for m in meta.metas]
    return out


def _is_load(req, ids) -> bool:
    return req.load_spec is not None and load_id(req) in ids


def loads_only(meta, ids):
    """`meta` with nothing but the loads `ids` and their state legs."""

    def keep(offload):
        out = type(offload)()
        out.requests = [r for r in offload.requests if _is_load(r, ids)]
        joint = {r.req_id for r in out.requests}
        out.state_loads = [e for e in offload.state_loads if e[0] in joint]
        # The state tier's read window counts from the scheduler's stamp.
        out.state_dispatched_at = offload.state_dispatched_at
        out.state_dispatch_clock = offload.state_dispatch_clock
        return out

    return _project(meta, keep, lambda _other: None)


def without_loads(meta, ids):
    """`meta` without the loads `ids` and their state legs."""

    def drop(offload):
        joint = {r.req_id for r in offload.requests if _is_load(r, ids)}
        if not joint:
            return offload
        out = copy.copy(offload)
        out.requests = [r for r in offload.requests if not _is_load(r, ids)]
        out.state_loads = [e for e in offload.state_loads if e[0] not in joint]
        # A loading request's lookup pin is the load's: no unpin for it either.
        sids = {str(rid) for rid in joint}
        out.lookup_requests_in_step = [
            sid for sid in offload.lookup_requests_in_step if sid not in sids
        ]
        return out

    return _project(meta, drop, lambda other: other)


@dataclass(frozen=True)
class Footprint:
    """What a launched batch's forward may still touch on a later stage."""

    # Each request's block table, with its version at launch: a table changed
    # since lost blocks to the pool, which ones it no longer says.
    rows: tuple
    slots: frozenset  # the state slots it reads or writes
    units: frozenset  # the PAGE units its state moves read or write

    @classmethod
    def of(cls, batch) -> Footprint:
        slots, units = set(batch.state_fork_srcs), set()
        for group in batch.state_slots:
            slots.update(group)
        for saves in batch.state_save_all:
            slots.update(slot for slot, _pos in saves)
        ops = batch.state_maintenance_ops
        for pair in ops.relocations:
            slots.update(pair)
        for op in (*ops.checkpoint_stores, *ops.post_forward_stores):
            slots.update((op.src_slot, op.scratch_slot, op.step_slot))
            units.update(op.unit_ids)
        for op in ops.checkpoint_restores:
            slots.add(op.dst_slot)
            units.update(op.unit_ids)
        for pair in ops.block_copies:
            units.update(pair)
        return cls(
            rows=tuple((row, row.version) for row in batch.block_tables),
            slots=frozenset(s for s in slots if s >= 0),
            units=frozenset(units),
        )

    def released(self) -> bool:
        return any(row.version != version for row, version in self.rows)


class PPLoadFanout:
    """The PP head's side of the fan-out: sends a batch's loads to every later
    stage's runner (`PPLoadReceiver`), on `PPStageTransport.send_metadata`."""

    def __init__(
        self,
        meta_addrs: list[str],
        in_flight: Callable[[], Iterable],
        *,
        dp_rank: int = 0,
        engine_role: str = "default",
        registry=None,
    ):
        # The batches launched and not yet retired (`PPEngineCoreProc._in_flight`).
        self._in_flight = in_flight
        self._prints: dict[int, tuple[Any, Footprint]] = {}
        self._socks = []
        for addr in meta_addrs[1:]:
            sock = zmq.Context.instance().socket(zmq.PUSH)
            sock.setsockopt(zmq.LINGER, 0)
            sock.connect(load_fanout_addr(addr))
            self._socks.append(sock)
        labels = {"dp_rank": str(dp_rank), "engine_role": engine_role}
        loads = Counter(
            "atom:pp_load_fanout_loads",
            "Offload loads of the batches a PP head published, by outcome: sent "
            "ahead to the later stages, or left for each stage to start with its "
            "batch because a batch in flight had lost blocks (released), a "
            "stage's socket was full (socket_full) or a batch in flight's state "
            "work touches the load's state slot or blocks (state_busy).",
            [*labels, "outcome"],
            registry=registry,
        )
        self._loads = {
            outcome: loads.labels(**labels, outcome=outcome)
            for outcome in LOAD_OUTCOMES
        }
        batches = Counter(
            "atom:pp_load_fanout_batches",
            "Batches with offload loads a PP head published: sent (some loads "
            "went ahead) or held (none did; each stage starts them with the batch).",
            [*labels, "outcome"],
            registry=registry,
        )
        self._batches = {
            outcome: batches.labels(**labels, outcome=outcome)
            for outcome in ("sent", "held")
        }

    def publish(self, batch) -> None:
        """Send `batch`'s loads ahead that no batch in flight touches, and name
        them on its metadata; then count `batch` among those in flight."""
        live = {id(b) for b in self._in_flight()}
        for key in [k for k in self._prints if k not in live]:
            del self._prints[key]
        prints = [fp for _batch, fp in self._prints.values()]
        meta = batch.connector_meta_output
        if meta is not None:
            if any(fp.released() for fp in prints):
                loads = sum(
                    r.load_spec is not None
                    for offload in offload_metas(meta)
                    for r in offload.requests
                )
                self._count({"released": loads})
            else:
                self._count(self._send_ahead(meta, prints))
        if getattr(batch, "req_ids", None):
            self._prints[id(batch)] = (batch, Footprint.of(batch))

    def _count(self, outcomes: dict[str, int]) -> None:
        """Count a published batch's loads by outcome, and the batch if it has any."""
        if not any(outcomes.values()):
            return
        for outcome, n in outcomes.items():
            if n:
                self._loads[outcome].inc(n)
        self._batches["sent" if outcomes.get("sent") else "held"].inc()

    def _send_ahead(self, meta, prints: list[Footprint]) -> dict[str, int]:
        """Send the loads of `meta` no print touches; how many loads, by outcome."""
        busy = None
        picked = []
        state_busy = 0
        for offload in offload_metas(meta):
            loads = [r for r in offload.requests if r.load_spec is not None]
            if not loads:
                continue
            if busy is None:
                # A print touches a load iff their union does: one pass per load.
                busy = (
                    frozenset().union(*(fp.slots for fp in prints)),
                    frozenset().union(*(fp.units for fp in prints)),
                )
            busy_slots, busy_units = busy
            slots = {rid: slot for rid, _h, slot in offload.state_loads}
            ids = frozenset(
                load_id(r)
                for r in loads
                if slots.get(r.req_id, -1) not in busy_slots
                and not (busy_units and not busy_units.isdisjoint(r.block_ids))
            )
            state_busy += len(loads) - len(ids)
            if ids:
                picked.append((offload, ids))
        free = sum(len(ids) for _, ids in picked)
        # All stages or none: a stage left out would keep its copy of each in `_seen`.
        if not picked or not all(s.poll(0, zmq.POLLOUT) for s in self._socks):
            return {"socket_full": free, "state_busy": state_busy}
        payload = pickle.dumps(
            loads_only(meta, frozenset().union(*(i for _, i in picked)))
        )
        for sock in self._socks:
            sock.send(payload, copy=False)  # writable, and the head its only writer
        for offload, ids in picked:
            offload.fanned_out_loads = ids
        return {"sent": free, "state_busy": state_busy}

    def close(self) -> None:
        for sock in self._socks:
            sock.close(linger=0)


class PPLoadReceiver:
    """A later PP stage runner's side of the fan-out: starts each load sent
    ahead on its own thread, even while the runner's thread runs a forward.

    `lock` is taken by this thread's `start_load_kv` and by the runner's
    `process_kvconnector_output` and `async_proc_aggregation` (its KV status
    poll), which reach the joint park and the state tier as a loads-only
    `start_load_kv` does. The connector calls a forward makes unlocked do not
    need it: `set_forward_stream` is one attribute store, which a load reads
    once when it stages its unpack (it gets either stream),
    `publish_prefill_chunks` and `record_kv_cache_ready` act only on the P/D
    connector, which no loads-only metadata reaches, and `after_forward` only on
    `lmcache_mp`, which cannot run beside the Mooncake Store (a multi config
    takes one offload connector, and the fan-out arms only on the Store). A failure
    to start loads here is set under `lock` and raised on the runner's thread
    at its next locked call, before it can skip a load marked started.
    `device` is the stage's GPU: a load start records events on its current
    stream, which on this thread would otherwise be device 0's.
    """

    def __init__(
        self, addr: str, start_load_kv: Callable[[Any], None], device: torch.device
    ):
        self._start_load_kv = start_load_kv
        self._device = device
        self.lock = threading.Lock()
        # Loads seen in one copy only: the other copy, when it comes, is dropped.
        self._seen: set = set()
        self._error: BaseException | None = None
        self._closed = threading.Event()
        self._sock = zmq.Context.instance().socket(zmq.PULL)
        self._sock.bind(addr)
        self._thread = threading.Thread(
            target=self._run, name="pp-load-fanout", daemon=True
        )
        self._thread.start()

    def _first(self, ident) -> bool:
        """Whether this copy of load `ident` is its first; the caller holds `lock`."""
        if ident in self._seen:
            self._seen.discard(ident)
            return False
        self._seen.add(ident)
        return True

    def _run(self) -> None:
        try:
            if self._device.type == "cuda":
                torch.cuda.set_device(self._device)
            while not self._closed.is_set():
                if not self._sock.poll(_POLL_MS):
                    continue
                meta = pickle.loads(self._sock.recv())
                with self.lock:
                    fresh = set()
                    for offload in offload_metas(meta):
                        for r in offload.requests:
                            if r.load_spec is not None and self._first(load_id(r)):
                                fresh.add(load_id(r))
                    try:
                        if fresh:
                            with torch.inference_mode():
                                self._start_load_kv(loads_only(meta, fresh))
                    except Exception as exc:
                        self._error = exc  # before a dispatch can take the lock
                        raise
        except Exception as exc:  # raised on the runner's thread
            logger.exception("PP load fan-out: starting loads sent ahead failed")
            self._error = exc

    def _raise_if_failed(self) -> None:
        """The caller holds `lock`."""
        if self._error is not None:
            raise RuntimeError("PP load fan-out failed") from self._error

    def skipping_started(self, dispatch: Callable[[Any], None]) -> Callable:
        """`dispatch` (the runner's connector dispatch) without the loads
        already started from their copy sent ahead."""

        def dispatch_rest(meta) -> None:
            with self.lock:
                self._raise_if_failed()
                started = {
                    ident
                    for offload in offload_metas(meta)
                    for ident in offload.fanned_out_loads
                    if not self._first(ident)
                }
                dispatch(without_loads(meta, started) if started else meta)

        return dispatch_rest

    def locked(self, call: Callable) -> Callable:
        """`call`, under `lock`."""

        def locked_call(*args):
            with self.lock:
                self._raise_if_failed()
                return call(*args)

        return locked_call

    def close(self, timeout: float = 5.0) -> None:
        """Stop the thread; raise if a load start outlives `timeout`, so the
        caller does not tear the connector down under it."""
        self._closed.set()
        self._thread.join(timeout=timeout)
        if self._thread.is_alive():
            raise RuntimeError(
                f"PP load fan-out: a load start still runs after {timeout} s"
            )
        self._sock.close(linger=0)
