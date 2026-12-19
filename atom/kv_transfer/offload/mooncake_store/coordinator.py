# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The Store coordinator of ``ATOM_STORE_MODE=incremental`` with several P.

One process per Store decides every write and every delete of a KV chunk
(256 tokens, named by its prefix-chain digest; all PP/TP ranks of a chunk are
one entry). Each prefill server (a *member*) streams what its HBM prefix cache
holds; the coordinator keeps a chunk in the Store unless every member holds it.

Rules (coord_design.md section 6, with the review gates):

* **Fixed membership.** The members are named at start (``--members``). A
  member that is absent, restarting or out of sync blocks deletes; it never
  enables one. Messages carry the member's incarnation and a per-member
  sequence number; a gap or a new incarnation makes the member unsynced until
  it sends a snapshot.
* **Held.** A member holds a chunk when every block of it is resident and
  indexed, reachable by its contiguous prefix walk from chunk 0, and has its
  draft rows. The member reports ADD / EVICT; a chunk it only tracks for
  write-back (indexed, but not reachable or without draft rows) is TRACK: it
  may go COLD and be written, but never counts toward a delete. The
  coordinator only counts.
* **Delete** a chunk only when EVERY P's HBM holds it
  (``ATOM_STORE_DELETE_ALL_HBM``, the only rule; 0 deletes nothing): every
  configured member is live (synced, heard from within ``_LIVE_S``) and holds
  it in its HBM (ADD, not TRACK, no EVICT since), no member
  reported it COLD, no member reads it (READ / UNREAD around a Store load), and
  no write or delete of it is in flight -- after a non-leasing probe found it,
  with one unforced remove of every rank's (and draft rank's) object. A remove
  refused for a lease is retried later. Hysteresis: all of that must have held
  without a break for ``delete_hold_s`` (``--delete-hold-s``, 120 s), and no
  delete within ``rewrite_quiet_s`` (``--rewrite-quiet-s``, 600 s) of a
  rewrite a delete of the chunk cost. And only under Store pressure: no master
  reports its occupancy here, so pressure is the Store's own evictions as the
  coordinator sees them (a chunk known stored found gone), at least
  ``--pressure-evictions`` (64) in ``--pressure-window-s`` (120 s).
* **Write back before loss.** A member reports COLD when a held chunk enters
  its LRU tail (with ``ATOM_STORE_COLD_ZONE_S``, its cold zone: the coldest
  blocks covering that many seconds of evictions, written back unpinned, and
  WARM when a hit takes it out again); it pins the chunk's blocks then
  (not in a cold zone). COLD stays until that member
  evicts the chunk (or resyncs), so a chunk written back is not deleted again
  while the old holders still count. The coordinator answers each COLD with a
  grant: SKIP if a fresh non-leasing probe finds the chunk in the Store, WRITE
  to one member otherwise (others wait for its outcome: one write per chunk).
  A grant waits while a remove of the chunk is in flight, so a repair put never
  races an older remove. The member releases its pin only after its write is
  confirmed (WROTE ok); a failed write keeps the pin, and the chunk is granted
  again after a backoff.
* **Start fence.** No delete for ``fence_s`` after start: a previous
  coordinator's removes settle first.
* **Layout from the members.** Each HELLO carries the Store key layout
  (namespace, world, chunk tokens, draft ranks). The first one is adopted;
  a member whose layout differs is refused. No probe or remove is issued
  before a layout is known: the Store calls are built from it.

`CoordinatorCore` is the whole policy, single threaded, with no I/O: it takes
messages and Store results and returns actions (send, probe, remove), so it
runs on a fake clock in tests. `CoordinatorServer` runs it over ZMQ with the
Store calls on a worker; `CoordinatorClient` is a member's non-blocking end.
Messages are msgpack (`msgspec`): data only, nothing a peer sends is run.
"""

from __future__ import annotations

import argparse
import logging
import os
import queue
import threading
import time
from collections import Counter, OrderedDict, deque
from dataclasses import dataclass, field
from typing import Any

import msgspec

logger = logging.getLogger("atom")

# Store state of a chunk as the coordinator knows it.
UNKNOWN, ABSENT, STORED, WRITING, DELETING = (
    "unknown",
    "absent",
    "stored",
    "writing",
    "deleting",
)

_FENCE_S = 120.0
_WRITE_DEADLINE_S = 300.0
_REGRANT_BACKOFF_S = 5.0
_REMOVE_RETRY_S = 11.0
_REMOVE_RETRY_MAX_S = 60.0
_STATS_INTERVAL_S = 60.0
# Most digests remembered as deleted, or as once found or put in the Store.
_HISTORY_CAP = 1 << 18
# Digests known stored (found or put, not seen evicted since), at most.
_STORED_CAP = 1 << 20
# Delete hysteresis (both on by default; 0 turns one off). A chunk is deleted
# only once every member has held it, none of them reporting it cold, for
# _DELETE_HOLD_S without a break; and not within _REWRITE_QUIET_S of a rewrite
# its last delete cost (v18k: 110,857 deletes, 110,588 of them rewritten).
_DELETE_HOLD_S = 300.0
_REWRITE_QUIET_S = 300.0
# Delete pacing: at most _DELETE_CHUNKS_S chunks a second (a token bucket of
# _DELETE_PIECE_CHUNKS) and _DELETE_PIECE_CHUNKS outstanding (probing or
# removing). The breaker: when _DELETE_BREAKER_FRAC of the last
# _DELETE_BREAKER_COUNT settled deletes were rewritten within
# _DELETE_BREAKER_WINDOW_S of their delete (at least _DELETE_BREAKER_MIN of
# them), deletes pause for _DELETE_PAUSE_S.
_DELETE_CHUNKS_S = 8.0
_DELETE_PIECE_CHUNKS = 16
_DELETE_BREAKER_FRAC = 0.5
_DELETE_BREAKER_COUNT = 1024
_DELETE_BREAKER_MIN = 64
_DELETE_BREAKER_WINDOW_S = 600.0
_DELETE_PAUSE_S = 600.0
# With the masters' fill known (`set_store_fill`): deletes only at or above
# this fill; a fill older than _FILL_FRESH_S falls back to the eviction proxy.
_DELETE_HIGH_WATERMARK = 0.85
_FILL_FRESH_S = 30.0
# Deletes only under Store pressure: no master reports its occupancy to us, so
# the signal is the Store's own evictions as this coordinator sees them -- a
# chunk it knew stored found gone (a rewrite grant, a delete probe). At least
# _PRESSURE_EVICTIONS of them in the last _PRESSURE_WINDOW_S: under pressure.
# 0 evictions: always (deletes as before).
_PRESSURE_EVICTIONS = 64
# A member not heard from for this long is not live: no delete then.
_LIVE_S = 60.0
# ATOM_STORE_SHARED_LEASES: a member's lease demand older than this is not
# counted in the split.
_LEASE_DEMAND_S = 15.0
# ATOM_STORE_MISS_ATTRIB: digests remembered as confirmed in the Store.
_CONFIRMED_CAP = 1 << 21
_MISS_CLASSES = (
    "held_other_hbm",
    "held_other_hbm_cold",
    "deleted_by_coord",
    "written_then_store_evicted",
    "never_written",
)
_PRESSURE_WINDOW_S = 120.0


@dataclass
class _Chunk:
    holders: set = field(default_factory=set)
    # Members that track it for write-back only: they may report it COLD and
    # write it, but never count toward its delete.
    tracked: set = field(default_factory=set)
    cold: set = field(default_factory=set)
    readers: Counter = field(default_factory=Counter)
    store: str = UNKNOWN
    writer: str | None = None
    write_deadline: float = 0.0
    # Members whose COLD awaits a grant, and when one may be granted again.
    waiting: set = field(default_factory=set)
    grant_after: float = 0.0
    verify: bool = False
    remove_attempts: int = 0
    remove_after: float = 0.0
    probing: bool = False
    # Since when every rule but the hysteresis allows its delete (0: not now).
    deletable_since: float = 0.0
    # Deleted while members held it: a write is owed once one goes cold or
    # drops it (re-offered first).
    owed: bool = False


@dataclass
class _Member:
    incarnation: Any = None
    next_seq: int = 0
    synced: bool = False
    held: set = field(default_factory=set)
    # When a message of it last came (a delete needs every member live).
    heard_at: float = float("-inf")


def _remember(history: OrderedDict, digest: bytes, cap: int = _HISTORY_CAP) -> None:
    history[digest] = None
    history.move_to_end(digest)
    while len(history) > cap:
        history.popitem(last=False)


def lease_grants(demands: dict, budget: int) -> dict:
    """Split one lease budget (chunks) over members' demands, each
    ``(load chunks, [waiter run chunks, queue head first])``: every load in
    flight first (always granted, even past the budget), then the waiters
    of all members in turn -- one each, members in name order -- while the
    budget lasts; the waiter it ends in gets what is left (the head of its
    run)."""
    grants = {name: loads for name, (loads, _w) in demands.items()}
    left = budget - sum(grants.values())
    names = sorted(demands)
    position = dict.fromkeys(names, 0)
    while left > 0:
        progressed = False
        for name in names:
            waiters = demands[name][1]
            index = position[name]
            if index >= len(waiters):
                continue
            progressed = True
            take = min(waiters[index], left)
            grants[name] += take
            left -= take
            position[name] = index + 1
            if left <= 0:
                break
        if not progressed:
            break
    return grants


def store_layout(value: Any) -> dict | None:
    """A member's Store key layout, normalized; None if malformed."""
    if not isinstance(value, dict):
        return None
    namespace, world = value.get("namespace"), value.get("world")
    chunk, draft = value.get("chunk"), value.get("draft_ranks")
    ints = (world, chunk, *(draft if isinstance(draft, list) else ["x"]))
    if (
        not isinstance(namespace, str)
        or not namespace
        or any(isinstance(v, bool) or not isinstance(v, int) for v in ints)
        or world <= 0
        or chunk <= 0
        or any(not 0 <= rank < world for rank in draft)
        or draft != list(range(draft[0], draft[-1] + 1) if draft else [])
    ):
        return None
    return {
        "namespace": namespace,
        "world": world,
        "chunk": chunk,
        "draft_ranks": draft,
    }


class CoordinatorCore:
    """The coordinator's policy. Every method returns a list of actions:
    ``("send", member, message)``, ``("probe", request, digests)`` (a
    non-leasing presence check of every rank's object; answered through
    `probe_done`) and ``("remove", request, digests)`` (unforced; answered
    through `remove_done` with "removed" / "gone" / "retry" / "failed" per
    digest)."""

    def __init__(
        self,
        members,
        *,
        now: float,
        generation: Any = None,
        fence_s: float = _FENCE_S,
        delete_hold_s: float = _DELETE_HOLD_S,
        rewrite_quiet_s: float = _REWRITE_QUIET_S,
        pressure_evictions: int = _PRESSURE_EVICTIONS,
        pressure_window_s: float = _PRESSURE_WINDOW_S,
        delete_all_hbm: bool = True,
        live_s: float = _LIVE_S,
        delete_chunks_s: float = _DELETE_CHUNKS_S,
        delete_piece_chunks: int = _DELETE_PIECE_CHUNKS,
        delete_breaker_frac: float = _DELETE_BREAKER_FRAC,
        delete_pause_s: float = _DELETE_PAUSE_S,
        delete_high_watermark: float = _DELETE_HIGH_WATERMARK,
        delete_pressure_gate: bool = True,
    ) -> None:
        self.members = {str(m): _Member() for m in members}
        if not self.members:
            raise ValueError("the coordinator needs at least one member")
        self.generation = generation if generation is not None else now
        self.fence_until = now + fence_s
        self.chunks: dict[bytes, _Chunk] = {}
        self.layout: dict | None = None
        self._dirty: set[bytes] = set()
        self._requests = 0
        self._pending: dict[int, tuple[str, list]] = {}
        self._outbox: list = []
        # Per member: chunks it added that the Store is known to hold, and
        # chunks just deleted -- so a member does not pin a stored chunk going
        # cold, and pins again one deleted since.
        self._notices: dict[str, dict] = {}
        # Digests this coordinator deleted, and ones it knew stored (found or
        # put) since: a WRITE grant or a READ of one tells a delete, or the
        # Store's own eviction, cost a rewrite or a failed load.
        self._deleted: OrderedDict[bytes, None] = OrderedDict()
        self._was_stored: OrderedDict[bytes, None] = OrderedDict()
        # The `coord_deletes` switch (`switches.Switches`): off, nothing is
        # deleted; every other rule runs as before.
        self.deletes_enabled = True
        # ATOM_STORE_DELETE_ALL_HBM: a Store block is deleted only when EVERY
        # P's HBM holds it; off, nothing is deleted (there is no other rule).
        self.delete_all_hbm = bool(delete_all_hbm)
        self.live_s = float(live_s)
        # Delete pacing (0 chunks/s: unpaced) and the rewrite breaker.
        self.delete_chunks_s = float(delete_chunks_s)
        self.delete_piece_chunks = max(1, int(delete_piece_chunks))
        self._delete_tokens = float(self.delete_piece_chunks)
        self._delete_tokens_at = now
        self.delete_breaker_frac = float(delete_breaker_frac)
        self.delete_pause_s = float(delete_pause_s)
        self._deletes_paused_until = 0.0
        # The last settled deletes: digest -> (when, rewritten within the window).
        self._settled_deletes: OrderedDict[bytes, list] = OrderedDict()
        # The masters' fill (max over pools, 0-1) and when it was read; None:
        # unknown, the eviction proxy decides pressure.
        self.delete_high_watermark = float(delete_high_watermark)
        self._store_fill: tuple[float, float] | None = None
        # ATOM_STORE_DELETE_PRESSURE_GATE: 0, deletes do not wait for Store
        # pressure (`under_pressure` is always True); the pressure is still
        # read and counted.
        self.delete_pressure_gate = bool(delete_pressure_gate)
        self.delete_hold_s = float(delete_hold_s)
        self.rewrite_quiet_s = float(rewrite_quiet_s)
        # Digests rewritten after a delete, and when (`_REWRITE_QUIET_S`).
        self._rewritten: OrderedDict[bytes, float] = OrderedDict()
        self.pressure_evictions = int(pressure_evictions)
        self.pressure_window_s = float(pressure_window_s)
        # When the Store's evictions were seen, oldest first (within the window).
        self._evictions_seen: deque[float] = deque()
        self._pressured = False
        self.stats: Counter = Counter()
        # ATOM_STORE_MISS_ATTRIB: misses by (member, kind, class, weight), and
        # the digests confirmed in the Store, from the first report on.
        self.miss_attrib: Counter = Counter()
        self._confirmed: OrderedDict[bytes, None] | None = None
        # ATOM_STORE_SHARED_LEASES: member -> (when, load chunks, waiter runs,
        # shared budget) of its last lease demand.
        self._lease_demand: dict[str, tuple] = {}
        self._lease_issued: dict[str, int] = {}

    # -- messages -------------------------------------------------------------
    def on_message(self, message: dict, now: float) -> list:
        member = str(message.get("m"))
        state = self.members.get(member)
        if state is None:
            self.stats["rejected_unknown_member"] += 1
            return [("send", member, {"t": "reject", "gen": self.generation})]
        if now - state.heard_at > self.live_s:
            self._dirty.update(self.chunks)  # live again: weigh every chunk
        state.heard_at = now
        kind = message.get("t")
        if kind == "hello":
            return self._hello(member, state, message)
        if message.get("inc") != state.incarnation:
            # A message of an incarnation not (or no longer) introduced: a
            # snapshot of it would be refused the same way, so ask for HELLO.
            self.stats["stale_messages"] += 1
            return [("send", member, {"t": "need_hello", "gen": self.generation})]
        if kind == "snap":
            return self._snapshot(member, state, message, now)
        if kind == "lease":
            return self._lease(member, message, now)
        if kind == "ev":
            if not state.synced or message.get("seq") != state.next_seq:
                self.stats["sequence_gaps"] += int(state.synced)
                self._unsync(member, state)
                return [self._need_snapshot(member)]
            state.next_seq += 1
            for event in message.get("ev", ()):
                self._event(member, state, event, now)
            return []
        return []

    def _lease(self, member: str, message: dict, now: float) -> list:
        """ATOM_STORE_SHARED_LEASES: `member`'s lease demand (chunks of its
        loads in flight; its waiters' runs, queue head first, and the shared
        budget). Answered with its share of the budget over every member
        whose demand is fresh (`lease_grants`)."""
        try:
            loads = max(0, int(message.get("loads", 0)))
            waiters = [max(0, int(size)) for size in message.get("waiters", ())]
            budget = max(0, int(message.get("budget", 0)))
        except (TypeError, ValueError):
            self.stats["lease_malformed"] += 1
            return []
        self._lease_demand[member] = (now, loads, waiters, budget)
        fresh = {
            name: demand
            for name, demand in self._lease_demand.items()
            if now - demand[0] <= _LEASE_DEMAND_S
        }
        budget = min(d[3] for d in fresh.values())
        fair = lease_grants({name: (d[1], d[2]) for name, d in fresh.items()}, budget)
        # Never past the budget with what the others hold now: their grants
        # follow their next demand, one round later.
        others = sum(
            granted
            for name, granted in self._lease_issued.items()
            if name != member and name in fresh
        )
        grant = max(loads, min(fair[member], budget - others))
        self._lease_issued[member] = grant
        self.stats["lease_rounds"] += 1
        return [
            (
                "send",
                member,
                {"t": "lease_grant", "gen": self.generation, "chunks": grant},
            )
        ]

    def _hello(self, member: str, state: _Member, message: dict) -> list:
        layout = store_layout(message.get("layout"))
        if layout is None or (self.layout is not None and layout != self.layout):
            self.stats["rejected_layout"] += 1
            logger.error(
                "store coordinator: member %s REFUSED: its Store layout %r %s",
                member,
                message.get("layout"),
                (
                    "is malformed"
                    if layout is None
                    else f"differs from the adopted {self.layout!r}"
                ),
            )
            return [("send", member, {"t": "reject", "gen": self.generation})]
        if self.layout is None:
            self.layout = layout
            logger.info(
                "store coordinator: Store layout from member %s: %r", member, layout
            )
        if message.get("inc") != state.incarnation:
            self._unsync(member, state)
            state.incarnation = message.get("inc")
        return [self._need_snapshot(member)]

    def _need_snapshot(self, member: str):
        return ("send", member, {"t": "need_snap", "gen": self.generation})

    def _unsync(self, member: str, state: _Member) -> None:
        """Forget what `member` held, read and reported cold."""
        state.synced = False
        for digest in state.held:
            chunk = self.chunks.get(digest)
            if chunk is not None:
                chunk.holders.discard(member)
                chunk.deletable_since = 0.0
                chunk.tracked.discard(member)
                chunk.cold.discard(member)
                self._dirty.add(digest)
        state.held = set()
        for digest, chunk in self.chunks.items():
            if member in chunk.readers or member in chunk.waiting:
                chunk.readers.pop(member, None)
                chunk.waiting.discard(member)
                self._dirty.add(digest)
            if chunk.writer == member:
                self._write_failed(digest, chunk, 0.0)

    def _snapshot(self, member: str, state: _Member, message: dict, now: float) -> list:
        self._unsync(member, state)
        for digest in message.get("held", ()):
            self._add(member, state, digest)
        for digest in message.get("tracked", ()):
            self._add(member, state, digest, counted=False)
        for digest in message.get("cold", ()):
            self._cold(member, digest, now)
        for digest in message.get("reads", ()):
            self._chunk(digest).readers[member] += 1
        for digest in message.get("writing", ()):
            # A write the member still runs, granted before the resync.
            chunk = self._chunk(bytes(digest))
            if self._tracks(member, chunk) and chunk.store not in (WRITING, DELETING):
                chunk.waiting.discard(member)
                chunk.store, chunk.writer = WRITING, member
                chunk.write_deadline = now + _WRITE_DEADLINE_S
        state.next_seq = int(message.get("seq", 0)) + 1
        state.synced = True
        self.stats["snapshots"] += 1
        return [("send", member, {"t": "synced", "gen": self.generation})]

    def _event(self, member: str, state: _Member, event, now: float) -> None:
        kind, digest = event[0], bytes(event[1])
        if kind == "add":
            self._add(member, state, digest)
        elif kind == "track":
            self._add(member, state, digest, counted=False)
        elif kind == "evict":
            state.held.discard(digest)
            chunk = self.chunks.get(digest)
            if chunk is not None:
                chunk.holders.discard(member)
                chunk.deletable_since = 0.0
                chunk.tracked.discard(member)
                chunk.cold.discard(member)  # COLD lasts until the holder goes
                chunk.waiting.discard(member)
                if chunk.writer == member:
                    self._write_failed(digest, chunk, now)
                if chunk.owed and chunk.store == ABSENT:
                    # Deleted while it held it, and now dropped: a holder left
                    # writes it, first (`tick`), before the last one goes.
                    keepers = sorted(chunk.holders | chunk.tracked)
                    if keepers:
                        chunk.waiting.add(keepers[0])
                        self.stats["owed_write_reoffers"] += 1
                    else:
                        chunk.owed = False
                        self.stats["owed_write_lost"] += 1
                self._dirty.add(digest)
        elif kind == "cold":
            self._cold(member, digest, now)
        elif kind == "miss":
            self._attribute_miss(member, digest, str(event[2]), int(event[3]))
        elif kind == "warm":
            # Back from the member's cold zone (a hit): it no longer leaves
            # that HBM soon. A pending grant answer stays; a delete may come,
            # under pressure and after the hysteresis.
            chunk = self.chunks.get(digest)
            if chunk is not None and member in chunk.cold:
                chunk.cold.discard(member)
                chunk.deletable_since = 0.0
                self.stats["warm"] += 1
                self._dirty.add(digest)
        elif kind == "read":
            self._chunk(digest).readers[member] += 1
            if digest in self._deleted:
                self.stats["reads_after_delete"] += 1
        elif kind == "unread":
            chunk = self.chunks.get(digest)
            if chunk is not None and chunk.readers[member] > 0:
                chunk.readers[member] -= 1
                if not chunk.readers[member]:
                    del chunk.readers[member]
                self._dirty.add(digest)
        elif kind == "wrote":
            chunk = self.chunks.get(digest)
            if chunk is None or chunk.writer != member:
                return
            if event[2] is None:
                # A terminal that does not say whether the put succeeded: the
                # Store is asked (`tick`); the writer keeps its pin meanwhile.
                chunk.verify = True
            elif event[2]:
                chunk.writer = None
                self._now_stored(digest, chunk)
                self.stats["writes_confirmed"] += 1
                # The others waiting for this chunk keep nothing to write.
                skipped = sorted(chunk.waiting)
                chunk.waiting.clear()
                for other in skipped:
                    self._outbox.append(("send", other, self._grant(skip=[digest])))
            else:
                self.stats["writes_failed"] += 1
                self._write_failed(digest, chunk, now)
            self._dirty.add(digest)

    def _chunk(self, digest: bytes) -> _Chunk:
        chunk = self.chunks.get(digest)
        if chunk is None:
            chunk = self.chunks[digest] = _Chunk()
        self._dirty.add(digest)
        return chunk

    def _add(
        self, member: str, state: _Member, digest: bytes, counted: bool = True
    ) -> None:
        digest = bytes(digest)
        state.held.add(digest)
        chunk = self._chunk(digest)
        (chunk.holders if counted else chunk.tracked).add(member)
        (chunk.tracked if counted else chunk.holders).discard(member)
        if chunk.store == STORED:
            self._notice(member, "stored", digest)

    def _notice(self, member: str, kind: str, digest: bytes) -> None:
        self._notices.setdefault(member, {}).setdefault(kind, []).append(digest)

    def _now_stored(self, digest: bytes, chunk: _Chunk) -> None:
        """Found or put in the Store: its other trackers learn it before it
        goes cold with them (a cold one is answered by its grant)."""
        chunk.store = STORED
        chunk.owed = False
        self._deleted.pop(digest, None)
        # A Store's worth (`[STORE-COORD-OVERLAP]` counts the unheld ones).
        _remember(self._was_stored, digest, _STORED_CAP)
        if self._confirmed is not None:
            self._confirmed[digest] = None
            self._confirmed.move_to_end(digest)
            if len(self._confirmed) > _CONFIRMED_CAP:
                self._confirmed.popitem(last=False)
                self.miss_attrib["confirmed_lru_overflow"] += 1
        for member in (chunk.holders | chunk.tracked) - chunk.cold:
            self._notice(member, "stored", digest)

    def _attribute_miss(self, member: str, digest: bytes, kind: str, count: int):
        """ATOM_STORE_MISS_ATTRIB (log-only): why the Store lacked `digest`,
        the first chunk of a miss of `count` chunks `member` reported:
        held_other_hbm(_cold) -- another member holds it (cold there or
        not); deleted_by_coord -- this coordinator deleted it;
        written_then_store_evicted -- it was in the Store (found or put),
        gone now; never_written -- none of these."""
        if self._confirmed is None:
            self._confirmed = OrderedDict()  # from the first report on
        chunk = self.chunks.get(digest)
        others = (chunk.holders | chunk.tracked) - {member} if chunk is not None else ()
        if others:
            hot = [m for m in others if m not in chunk.cold]
            cls = "held_other_hbm" if hot else "held_other_hbm_cold"
        elif digest in self._deleted:
            cls = "deleted_by_coord"
        elif digest in self._confirmed or digest in self._was_stored:
            cls = "written_then_store_evicted"
        else:
            cls = "never_written"
        stats = self.miss_attrib
        stats[(member, kind, cls, "req")] += 1
        stats[(member, kind, cls, "chunks")] += count

    def overlap_line(self, chunk_bytes: int = 0) -> str:
        """``[STORE-COORD-OVERLAP]``: chunks held in at least one member's HBM
        (``held_any``), in every member's (``held_all``), held and known stored
        (``held_and_stored``: confirmed or SKIP, not seen evicted since), known
        stored and held by none (``stored_not_held``, of the last 1M stored),
        and the deletes so far (``deleted_bytes``: deletes x `chunk_bytes`,
        every rank's object; -1 unknown)."""
        members = set(self.members)
        held_any = held_all = held_and_stored = 0
        for chunk in self.chunks.values():
            if chunk.holders:
                held_any += 1
                held_all += chunk.holders == members
                held_and_stored += chunk.store == STORED
        stored_not_held = 0
        for digest in self._was_stored:
            chunk = self.chunks.get(digest)
            if chunk is None or not chunk.holders:
                stored_not_held += 1
        deletes = int(self.stats["deletes"])
        return (
            f"[STORE-COORD-OVERLAP] members={len(members)} held_any={held_any} "
            f"held_all={held_all} held_and_stored={held_and_stored} "
            f"stored_not_held={stored_not_held} deletes={deletes} "
            f"deleted_bytes={deletes * chunk_bytes if chunk_bytes else -1}"
        )

    def miss_attrib_lines(self) -> list[str]:
        """The cumulative [STORE-MISS-ATTRIB] lines, one per member and kind
        (lookup / load_fail); none before a member reported a miss."""
        stats = self.miss_attrib
        keys = sorted({k[:2] for k in stats if isinstance(k, tuple)})
        lines = []
        for member, kind in keys:
            parts = []
            for weight in ("req", "chunks"):
                parts.append(
                    weight
                    + ": "
                    + " ".join(
                        f"{cls}={stats[(member, kind, cls, weight)]}"
                        for cls in _MISS_CLASSES
                    )
                )
            lines.append(
                f"[STORE-MISS-ATTRIB] member={member} kind={kind} "
                + " | ".join(parts)
                + f" | confirmed_lru={len(self._confirmed or ())}"
                f" confirmed_lru_overflow={stats['confirmed_lru_overflow']}"
            )
        return lines

    @staticmethod
    def _tracks(member: str, chunk: _Chunk) -> bool:
        return member in chunk.holders or member in chunk.tracked

    def _cold(self, member: str, digest: bytes, now: float) -> None:
        chunk = self._chunk(bytes(digest))
        if not self._tracks(member, chunk):
            return
        chunk.cold.add(member)
        chunk.deletable_since = 0.0  # cold on one: the hold starts again
        if chunk.writer != member:
            chunk.waiting.add(member)

    def _write_failed(self, digest: bytes, chunk: _Chunk, now: float) -> None:
        writer, chunk.writer = chunk.writer, None
        chunk.store = ABSENT
        if writer is not None and writer in chunk.cold and self._tracks(writer, chunk):
            chunk.waiting.add(writer)  # it still holds its pin: ask again
        chunk.grant_after = now + _REGRANT_BACKOFF_S
        self._dirty.add(digest)

    def _grant(self, write=(), skip=()) -> dict:
        return {
            "t": "grant",
            "gen": self.generation,
            "write": list(write),
            "skip": list(skip),
        }

    # -- the step -------------------------------------------------------------
    def tick(self, now: float) -> list:
        actions, self._outbox = self._outbox, []
        notices, self._notices = self._notices, {}
        for member, kinds in notices.items():
            message = self._grant()
            message.update(kinds)
            actions.append(("send", member, message))
        if self.layout is None:
            return actions  # no Store calls without the key layout
        self.under_pressure(now)  # its onset weighs every chunk again
        delete_budget = self._delete_budget(now)
        to_probe_grant, to_probe_delete, to_verify = [], [], []
        dirty, self._dirty = self._dirty, set()
        for digest in list(self.chunks):
            chunk = self.chunks[digest]
            if chunk.store == WRITING and now > chunk.write_deadline:
                self.stats["writes_timed_out"] += 1
                # Reported written but not yet confirmed by the Store, or
                # never reported by the writer at all.
                self.stats[
                    (
                        "writes_timed_out_verifying"
                        if chunk.verify
                        else "writes_timed_out_unreported"
                    )
                ] += 1
                self._write_failed(digest, chunk, now)
                dirty.add(digest)
        for digest in dirty:
            chunk = self.chunks.get(digest)
            if chunk is None or chunk.probing:
                continue
            if chunk.verify and chunk.store == WRITING:
                to_verify.append(digest)
                continue
            if chunk.waiting and chunk.store not in (WRITING, DELETING):
                if now >= chunk.grant_after:
                    to_probe_grant.append(digest)
                else:
                    self._dirty.add(digest)
                continue
            verdict = self._deletable(chunk, now, digest)
            if verdict == "yes":
                if len(to_probe_delete) < delete_budget:
                    to_probe_delete.append(digest)
                else:
                    self._dirty.add(digest)  # paced: a later tick
                    self.stats["deletes_paced"] += 1
            elif verdict == "later":
                self._dirty.add(digest)
            elif (
                not chunk.holders
                and not chunk.tracked
                and not chunk.readers
                and not chunk.waiting
                and chunk.writer is None
                and chunk.store in (UNKNOWN, ABSENT, STORED)
            ):
                del self.chunks[digest]  # nothing to decide about it
        # Owed writes first.
        to_probe_grant.sort(key=lambda digest: not self.chunks[digest].owed)
        self._delete_tokens -= len(to_probe_delete)
        for purpose, digests in (
            ("grant", to_probe_grant),
            ("delete", to_probe_delete),
            ("verify", to_verify),
        ):
            if digests:
                for digest in digests:
                    self.chunks[digest].probing = True
                actions.append(("probe", self._request(purpose, digests), digests))
        return actions

    def _delete_budget(self, now: float) -> int:
        """How many deletes may start this tick: none while the breaker
        pauses them; at most `delete_piece_chunks` outstanding (probing or
        removing) and, at `delete_chunks_s` a second, the tokens saved up
        (at most `delete_piece_chunks`)."""
        if now < self._deletes_paused_until:
            return 0
        outstanding = sum(
            len(digests)
            for purpose, digests in self._pending.values()
            if purpose in ("delete", "remove")
        )
        budget = self.delete_piece_chunks - outstanding
        if self.delete_chunks_s > 0:
            elapsed = max(0.0, now - self._delete_tokens_at)
            self._delete_tokens = min(
                float(self.delete_piece_chunks),
                self._delete_tokens + elapsed * self.delete_chunks_s,
            )
            self._delete_tokens_at = now
            budget = min(budget, int(self._delete_tokens))
        return max(0, budget)

    def _delete_settled(self, digest: bytes, now: float) -> None:
        settled = self._settled_deletes
        settled[digest] = [now, False]
        settled.move_to_end(digest)
        while len(settled) > _DELETE_BREAKER_COUNT:
            settled.popitem(last=False)

    def _delete_rewritten(self, digest: bytes, now: float) -> None:
        """A write granted for a chunk deleted `_DELETE_BREAKER_WINDOW_S` ago
        or less: the breaker counts it, and trips past its fraction."""
        entry = self._settled_deletes.get(digest)
        if entry is None or entry[1] or now - entry[0] > _DELETE_BREAKER_WINDOW_S:
            return
        entry[1] = True
        settled = self._settled_deletes
        rewritten = sum(1 for _at, again in settled.values() if again)
        if (
            len(settled) >= _DELETE_BREAKER_MIN
            and rewritten >= self.delete_breaker_frac * len(settled)
            and now >= self._deletes_paused_until
        ):
            self._deletes_paused_until = now + self.delete_pause_s
            self.stats["delete_breaker_trips"] += 1
            logger.warning(
                "store coordinator: %d of the last %d deletes were rewritten "
                "within %.0f s: deletes pause for %.0f s",
                rewritten,
                len(settled),
                _DELETE_BREAKER_WINDOW_S,
                self.delete_pause_s,
            )

    def set_store_fill(self, fill: float | None, now: float) -> None:
        """The masters' fill (used / capacity, max over pools) as last read;
        None: unknown (the eviction proxy decides pressure again)."""
        previous = self._store_fill
        self._store_fill = None if fill is None else (float(fill), now)
        if (previous is None) != (self._store_fill is None):
            self.stats[
                (
                    "pressure_source_metrics"
                    if fill is not None
                    else "pressure_source_proxy"
                )
            ] += 1

    def _deletable(self, chunk: _Chunk, now: float, digest: bytes | None = None) -> str:
        """ "yes", "later" (the start fence, a remove backoff or the delete
        hysteresis holds it) or "no"."""
        if not (
            self.deletes_enabled
            and self.delete_all_hbm
            # EVERY P's HBM holds it: each configured member, each live.
            and chunk.holders == set(self.members)
            and all(
                state.synced and now - state.heard_at <= self.live_s
                for state in self.members.values()
            )
            and not chunk.cold
            and not chunk.readers
            and not chunk.waiting
            and chunk.store not in (WRITING, DELETING, ABSENT)
        ):
            chunk.deletable_since = 0.0
            return "no"
        if not chunk.deletable_since:
            chunk.deletable_since = now
        if not self.under_pressure(now):
            # Weighed again when pressure starts (`under_pressure`).
            return "no"
        if now < self.fence_until or now < chunk.remove_after:
            return "later"
        if now - chunk.deletable_since < self.delete_hold_s:
            return "later"
        rewritten = self._rewritten.get(digest) if digest is not None else None
        if rewritten is not None and now - rewritten < self.rewrite_quiet_s:
            return "later"
        return "yes"

    def _store_evicted(self, digest: bytes, now: float) -> None:
        self._was_stored.pop(digest, None)
        self._evictions_seen.append(now)

    def under_pressure(self, now: float) -> bool:
        """Whether deletes may run for want of Store space: always with the
        pressure gate off (`delete_pressure_gate`), else `store_pressured`."""
        pressured = self.store_pressured(now)
        return pressured or not self.delete_pressure_gate

    def store_pressured(self, now: float) -> bool:
        """Whether the Store is short of space: the masters' fill at or above
        `delete_high_watermark`, or without a fresh fill it evicted at least
        `pressure_evictions` chunks we knew stored in the last
        `pressure_window_s` (always, with 0). Turning on, every chunk is
        weighed for a delete again."""
        fill = self._store_fill
        if fill is not None and now - fill[1] <= _FILL_FRESH_S:
            pressured = fill[0] >= self.delete_high_watermark
            if pressured != self._pressured:
                self._pressured = pressured
                self.stats["pressure_on" if pressured else "pressure_off"] += 1
                if pressured:
                    self._dirty.update(self.chunks)
            return pressured
        if self.pressure_evictions <= 0:
            return True
        seen = self._evictions_seen
        while seen and seen[0] < now - self.pressure_window_s:
            seen.popleft()
        pressured = len(seen) >= self.pressure_evictions
        if pressured != self._pressured:
            self._pressured = pressured
            self.stats["pressure_on" if pressured else "pressure_off"] += 1
            if pressured:
                self._dirty.update(self.chunks)
        return pressured

    def set_deletes(self, enabled: bool) -> None:
        if enabled and not self.deletes_enabled:
            self._dirty.update(self.chunks)  # weigh every chunk again
        self.deletes_enabled = bool(enabled)

    def _request(self, purpose: str, digests: list) -> int:
        self._requests += 1
        self._pending[self._requests] = (purpose, list(digests))
        return self._requests

    def probe_done(self, request: int, present: list, now: float) -> list:
        """`present[i]`: True / False / None (unknown) for digest i."""
        purpose, digests = self._pending.pop(request)
        actions, removes, writes = [], [], {}
        for digest, found in zip(digests, present):
            chunk = self.chunks.get(digest)
            if chunk is None:
                continue
            chunk.probing = False
            if purpose == "verify":
                chunk.verify = False
                if chunk.store != WRITING:
                    continue
                if found:
                    # Confirmed: the writer and the members waiting unpin.
                    writer, chunk.writer = chunk.writer, None
                    self._now_stored(digest, chunk)
                    for member in sorted(chunk.waiting | ({writer} - {None})):
                        actions.append(("send", member, self._grant(skip=[digest])))
                    chunk.waiting.clear()
                    self.stats["writes_confirmed"] += 1
                else:
                    self.stats["writes_failed"] += 1
                    self._write_failed(digest, chunk, now)
                continue
            if purpose == "grant":
                if not chunk.waiting or chunk.store in (WRITING, DELETING):
                    self._dirty.add(digest)
                    continue
                if found:
                    self._now_stored(digest, chunk)
                    for member in sorted(chunk.waiting):
                        actions.append(("send", member, self._grant(skip=[digest])))
                    self.stats["grants_skip"] += len(chunk.waiting)
                    chunk.waiting.clear()
                else:
                    writer = min(chunk.waiting)
                    chunk.waiting.discard(writer)
                    chunk.store, chunk.writer = WRITING, writer
                    chunk.write_deadline = now + _WRITE_DEADLINE_S
                    writes.setdefault(writer, []).append(digest)
                    self.stats["grants_write"] += 1
                    if digest in self._deleted:
                        self._delete_rewritten(digest, now)
                        self.stats["rewrites_after_delete"] += 1
                        self._rewritten[digest] = now
                        self._rewritten.move_to_end(digest)
                        while len(self._rewritten) > _HISTORY_CAP:
                            self._rewritten.popitem(last=False)
                    elif digest in self._was_stored:
                        # Found or put before, absent now: the Store evicted it.
                        self.stats["rewrites_after_store_eviction"] += 1
                        self._store_evicted(digest, now)
            else:  # delete
                if self._deletable(chunk, now, digest) != "yes":
                    self._dirty.add(digest)
                    continue
                if found is False:
                    if digest in self._was_stored:
                        self._store_evicted(digest, now)
                    chunk.store = ABSENT
                    self._dirty.add(digest)
                elif found:
                    chunk.store = DELETING
                    removes.append(digest)
        for member, digests_ in writes.items():
            actions.append(("send", member, self._grant(write=digests_)))
        if removes:
            actions.append(("remove", self._request("remove", removes), removes))
        return actions

    def remove_done(self, request: int, outcomes: dict, now: float) -> list:
        _purpose, digests = self._pending.pop(request)
        for digest in digests:
            chunk = self.chunks.get(digest)
            if chunk is None:
                continue
            outcome = outcomes.get(digest, "failed")
            if outcome in ("removed", "gone"):
                chunk.store = ABSENT
                chunk.remove_attempts = 0
                self.stats["deletes"] += outcome == "removed"
                _remember(self._deleted, digest)
                if outcome == "removed":
                    self._delete_settled(digest, now)
                    chunk.owed = bool(chunk.holders)
                self._was_stored.pop(digest, None)
                for member in self.members:
                    self._notice(member, "absent", digest)
            else:
                # Refused (a reader's lease) or failed: still there.
                chunk.store = STORED
                chunk.remove_attempts += 1
                chunk.remove_after = now + min(
                    _REMOVE_RETRY_MAX_S,
                    _REMOVE_RETRY_S * 2 ** (chunk.remove_attempts - 1),
                )
                self.stats["deletes_refused"] += 1
            # A COLD that waited for the remove to settle is granted now.
            self._dirty.add(digest)
        return []


# -- transport ------------------------------------------------------------------


def _encode(message: dict) -> bytes:
    return msgspec.msgpack.encode(message)


def _decode(payload: bytes) -> dict | None:
    """A message, or None for anything that is not a msgpack map."""
    try:
        message = msgspec.msgpack.decode(payload)
    except msgspec.DecodeError:
        logger.warning("store coordinator: a malformed message was dropped")
        return None
    return message if isinstance(message, dict) else None


class CoordinatorClient:
    """A member's end: non-blocking sends, replies drained by `poll`.

    Never waits: a send the socket cannot take now is dropped and the member
    resyncs (`lost` -> the caller sends a snapshot)."""

    def __init__(self, endpoint: str, member: str) -> None:
        import zmq

        self._zmq = zmq
        self._socket = zmq.Context.instance().socket(zmq.DEALER)
        self._socket.setsockopt(zmq.IDENTITY, member.encode())
        self._socket.setsockopt(zmq.SNDHWM, 10000)
        self._socket.setsockopt(zmq.LINGER, 0)
        self._socket.connect(endpoint)
        self.lost = False

    def send(self, message: dict) -> bool:
        try:
            self._socket.send(_encode(message), flags=self._zmq.NOBLOCK)
            return True
        except self._zmq.Again:
            self.lost = True
            return False

    def poll(self) -> list[dict]:
        out = []
        while True:
            try:
                payload = self._socket.recv(flags=self._zmq.NOBLOCK)
            except self._zmq.Again:
                return out
            message = _decode(payload)
            if message is not None:
                out.append(message)

    def close(self) -> None:
        self._socket.close(0)


class CoordinatorServer:
    """`CoordinatorCore` over a ZMQ ROUTER, its Store calls on a worker.

    `store` (``probe`` / ``remove``), or None and `store_factory(layout)`
    builds it from the first layout the core adopts."""

    def __init__(
        self,
        bind: str,
        core: CoordinatorCore,
        store=None,
        store_factory=None,
        switches=None,
        fill_poller=None,
    ) -> None:
        import zmq

        if store is None and store_factory is None:
            raise ValueError("the coordinator server needs a store or a factory")
        self._zmq = zmq
        self.core = core
        self.store = store
        self._store_factory = store_factory
        self._switches = switches
        # The masters' fill (DELETE_HIGH_WATERMARK); None: the eviction proxy.
        self._fill_poller = fill_poller
        self._fill_source = None
        self._fill_logged = False
        # Bytes of one chunk's every rank object (`--chunk-bytes`), for the
        # deleted bytes; 0: unknown.
        self.chunk_bytes = 0
        self._socket = zmq.Context.instance().socket(zmq.ROUTER)
        self._socket.setsockopt(zmq.LINGER, 0)
        self._socket.bind(bind)
        self._work: queue.SimpleQueue = queue.SimpleQueue()
        self._results: queue.SimpleQueue = queue.SimpleQueue()
        self._stop = threading.Event()
        threading.Thread(target=self._worker, daemon=True, name="store-coord").start()

    def _worker(self) -> None:
        while not self._stop.is_set():
            kind, request, digests = self._work.get()
            try:
                if kind == "probe":
                    result = self.store.probe(digests)
                else:
                    result = self.store.remove(digests)
            except Exception:  # unknown: retried
                logger.warning("store coordinator: %s failed", kind, exc_info=True)
                result = [None] * len(digests) if kind == "probe" else {}
            self._results.put((kind, request, result))

    def _apply(self, actions) -> None:
        for action in actions:
            if action[0] == "send":
                _kind, member, message = action
                self._socket.send_multipart([member.encode(), _encode(message)])
            else:
                if self.store is None:
                    # The core issues Store calls only once a layout is known.
                    self.store = self._store_factory(self.core.layout)
                self._work.put(action)

    def run(self, *, poll_ms: int = 50) -> None:
        poller = self._zmq.Poller()
        poller.register(self._socket, self._zmq.POLLIN)
        next_stats = time.monotonic() + _STATS_INTERVAL_S
        while not self._stop.is_set():
            if poller.poll(poll_ms):
                while True:
                    try:
                        frames = self._socket.recv_multipart(flags=self._zmq.NOBLOCK)
                    except self._zmq.Again:
                        break
                    message = _decode(frames[-1]) if len(frames) == 2 else None
                    if message is None:
                        self.core.stats["malformed_messages"] += 1
                        continue
                    try:
                        actions = self.core.on_message(message, time.monotonic())
                    except Exception:  # a message of the wrong shape
                        logger.warning(
                            "store coordinator: a message was refused", exc_info=True
                        )
                        self.core.stats["malformed_messages"] += 1
                        continue
                    self._apply(actions)
            now = time.monotonic()
            if self._switches is not None:
                self._switches.poll(now)
                self.core.set_deletes(self._switches.coord_deletes)
            if self._fill_poller is not None:
                self._read_fill(now)
            while True:
                try:
                    kind, request, result = self._results.get_nowait()
                except queue.Empty:
                    break
                done = (
                    self.core.probe_done if kind == "probe" else self.core.remove_done
                )
                self._apply(done(request, result, now))
            self._apply(self.core.tick(now))
            if now >= next_stats:
                next_stats = now + _STATS_INTERVAL_S
                logger.info(
                    "[STORE-COORD] chunks=%d %s gate=%d pressured=%d %s",
                    len(self.core.chunks),
                    self.fill_text(),
                    int(self.core.delete_pressure_gate),
                    int(self.core._pressured),
                    " ".join(f"{k}={v}" for k, v in sorted(self.core.stats.items())),
                )
                for line in self.core.miss_attrib_lines():
                    logger.info("%s", line)
                logger.info("%s", self.core.overlap_line(self.chunk_bytes))

    def _read_fill(self, now: float) -> None:
        """The masters' fill into the core; logged when its source changes,
        and once at the first nonzero reading (a master that has just started
        reads 0)."""
        fill = self._fill_poller.fill()
        if fill is not None:
            self.core.set_store_fill(fill, now)
        source = "metrics" if fill is not None else "eviction_proxy"
        if source != self._fill_source or (
            fill is not None and fill > 0 and not self._fill_logged
        ):
            self._fill_source = source
            if fill is not None and fill > 0:
                self._fill_logged = True
            logger.info(
                "store coordinator: Store pressure from %s%s",
                source,
                "" if fill is None else f" ({self.fill_text()})",
            )

    def fill_text(self) -> str:
        """``fill=<max> fills=<per master>``, the masters' fill as last read
        (``none``: unread)."""
        poller = self._fill_poller
        if poller is None:
            return "fill=none"
        fill = poller.fill()
        per = ",".join(
            "none" if value is None else f"{value:.3f}"
            for value in poller.fills.values()
        )
        return f"fill={'none' if fill is None else f'{fill:.3f}'} fills={per}"

    def stop(self) -> None:
        self._stop.set()


class LookupStoreOps:
    """The coordinator's Store calls through a `_StoreLookup` (its pools and
    key layout): a non-leasing probe of every rank's object of a chunk, and an
    unforced removal of them all."""

    def __init__(self, lookup) -> None:
        self.lookup = lookup

    def _keys(self, digests: list) -> tuple[list, int]:
        joined = b"".join(digests)
        chunks = range(len(digests))
        keys = self.lookup._keys_by_rank(
            self.lookup._namespace, range(self.lookup._world), joined, chunks
        ) + self.lookup._draft_keys(joined, chunks)
        return keys, len(digests)

    def probe(self, digests: list) -> list:
        keys, count = self._keys(digests)
        merged = self.lookup._ask(keys, method="probe")
        if merged is None:
            return [None] * count
        result = []
        for index in range(count):
            codes = merged[index::count]
            if all(code == 1 for code in codes):
                result.append(True)
            elif any(code == 0 for code in codes):
                result.append(False)
            else:
                result.append(None)
        return result

    def remove(self, digests: list) -> dict:
        keys, _count = self._keys(digests)
        box = {}
        self.lookup._remove_everywhere(
            keys, digests, lambda _removed, _refused, outcomes: box.update(outcomes)
        )
        return box


def parse_master_fill(text: str) -> float | None:
    """A Mooncake master's ``/metrics`` (Prometheus text): allocated over total
    capacity bytes (``master_allocated_bytes`` / ``master_total_capacity_bytes``),
    None when either is missing or the capacity is 0."""
    values = {}
    for line in text.splitlines():
        if line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) >= 2:
            name = parts[0].split("{", 1)[0]
            if name in ("master_allocated_bytes", "master_total_capacity_bytes"):
                try:
                    values[name] = float(parts[1])
                except ValueError:
                    pass
    total = values.get("master_total_capacity_bytes")
    used = values.get("master_allocated_bytes")
    if not total or used is None:
        return None
    return used / total


def master_metrics_urls(pools: dict, port_offset: int) -> list[str]:
    """Each master's metrics URL: its RPC port plus `port_offset`
    (``--metrics_port``; 26090 = 26051 + 39 in the TW launch)."""
    from atom.kv_transfer.offload.mooncake_store.config import _pools

    urls = []
    for master in sorted({pool.master for pool in _pools(pools).values()}):
        host, _, port = str(master).rpartition(":")
        urls.append(f"http://{host}:{int(port) + int(port_offset)}/metrics")
    return urls


class MasterFillPoller:
    """Reads every master's fill every `period_s` on its own thread; `fill()`
    is the max over the masters read, None when none answered lately."""

    def __init__(self, urls: list[str], period_s: float = 5.0, fetch=None) -> None:
        self.urls = list(urls)
        self.period_s = float(period_s)
        self._fetch = fetch or self._http
        self._latest: float | None = None
        # Each master's fill as last read (None: no reading).
        self.fills: dict[str, float | None] = dict.fromkeys(self.urls)
        self._stop = threading.Event()
        self.failures = 0
        if self.urls:
            threading.Thread(
                target=self._run, daemon=True, name="store-coord-fill"
            ).start()

    @staticmethod
    def _http(url: str) -> str:
        from urllib.request import urlopen

        with urlopen(url, timeout=1.0) as response:  # our masters
            return response.read().decode("utf-8", "replace")

    def read_once(self) -> float | None:
        fills = []
        for url in self.urls:
            try:
                fill = parse_master_fill(self._fetch(url))
            except Exception:  # noqa: BLE001  # unreachable: the proxy decides
                fill = None
            self.fills[url] = fill
            if fill is None:
                self.failures += 1
            else:
                fills.append(fill)
        self._latest = max(fills) if fills else None
        return self._latest

    def fill(self) -> float | None:
        return self._latest

    def _run(self) -> None:
        while not self._stop.wait(self.period_s):
            self.read_once()

    def stop(self) -> None:
        self._stop.set()


def lookup_store_ops(pools: dict, local_hostname: str):
    """A factory of the coordinator's Store calls over `pools` (RDMA device
    -> {"master", "metadata"}, the prefill servers' ``mooncake_store.pools``):
    every pool is asked, as a prefill's lookup asks them. The calls are master
    RPCs over a tcp client that mounts no segment: no RDMA, no GPU."""
    from types import SimpleNamespace

    from atom.kv_transfer.offload.mooncake_store.config import _pools
    from atom.kv_transfer.offload.mooncake_store.scheduler import _StoreLookup

    by_device = _pools(pools)
    cfg = SimpleNamespace(
        store_masters=lambda: sorted(set(by_device.values())),
        local_hostname=local_hostname,
    )

    def build(layout: dict) -> LookupStoreOps:
        draft = layout["draft_ranks"]
        lookup = _StoreLookup(
            cfg,
            namespace=layout["namespace"],
            world=layout["world"],
            chunk_tokens=layout["chunk"],
            # Only the draft keys are asked of it; their ranks are the layout's.
            draft_window=object() if draft else None,
            draft_ranks=range(draft[0], draft[-1] + 1) if draft else range(0),
        )
        lookup._coevict = False
        logger.info(
            "store coordinator: Store calls on %d pool(s): %s",
            len(lookup._pools),
            ", ".join(pool.pool.master for pool in lookup._pools),
        )
        return LookupStoreOps(lookup)

    return build


def main(argv=None) -> None:
    import json

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--bind", required=True, help="e.g. tcp://*:26999")
    parser.add_argument("--members", required=True, help="comma-separated P ids")
    parser.add_argument(
        "--pools-json",
        required=True,
        help="the prefill servers' mooncake_store.pools object: "
        '{"<rdma device>": {"master": "host:port", "metadata": "<url>"}, ...}',
    )
    parser.add_argument(
        "--local-hostname",
        required=True,
        help="this host's address, as the Store clients register it",
    )
    parser.add_argument("--fence-s", type=float, default=_FENCE_S)
    parser.add_argument(
        "--delete-hold-s",
        type=float,
        default=float(os.getenv("ATOM_STORE_DELETE_HOLD_S", _DELETE_HOLD_S)),
        help="a chunk is deleted only after every member held it, none cold, "
        "this long (0: at once)",
    )
    parser.add_argument(
        "--rewrite-quiet-s",
        type=float,
        default=float(os.getenv("ATOM_STORE_REWRITE_QUIET_S", _REWRITE_QUIET_S)),
        help="no delete within this long of a rewrite a delete cost (0: off)",
    )
    parser.add_argument(
        "--pressure-evictions",
        type=int,
        default=_PRESSURE_EVICTIONS,
        help="delete only after the Store evicted this many chunks known "
        "stored within --pressure-window-s (0: delete without pressure)",
    )
    parser.add_argument("--pressure-window-s", type=float, default=_PRESSURE_WINDOW_S)
    parser.add_argument(
        "--delete-chunks-s",
        type=float,
        default=float(os.getenv("ATOM_STORE_DELETE_CHUNKS_S", _DELETE_CHUNKS_S)),
        help="deletes started per second (0: unpaced)",
    )
    parser.add_argument(
        "--delete-piece-chunks",
        type=int,
        default=int(os.getenv("ATOM_STORE_DELETE_PIECE_CHUNKS", _DELETE_PIECE_CHUNKS)),
        help="deletes outstanding at once",
    )
    parser.add_argument(
        "--delete-breaker-frac",
        type=float,
        default=float(
            os.getenv("ATOM_STORE_DELETE_BREAKER_FRAC", _DELETE_BREAKER_FRAC)
        ),
    )
    parser.add_argument(
        "--delete-pause-s",
        type=float,
        default=float(os.getenv("ATOM_STORE_DELETE_PAUSE_S", _DELETE_PAUSE_S)),
    )
    parser.add_argument(
        "--delete-high-watermark",
        type=float,
        default=float(
            os.getenv("ATOM_STORE_DELETE_HIGH_WATERMARK", _DELETE_HIGH_WATERMARK)
        ),
        help="with the masters' metrics: delete only at or above this fill",
    )
    parser.add_argument(
        "--metrics-port-offset",
        type=int,
        default=int(os.getenv("ATOM_STORE_MASTER_METRICS_PORT_OFFSET", "39")),
        help="each master's metrics port minus its RPC port (-1: no metrics; "
        "the eviction proxy decides pressure)",
    )
    parser.add_argument(
        "--chunk-bytes",
        type=int,
        default=int(os.getenv("ATOM_STORE_CHUNK_BYTES", "0")),
        help="bytes of one chunk over every rank (deleted_bytes; 0: unknown)",
    )
    parser.add_argument(
        "--delete-all-hbm",
        type=int,
        default=int(os.getenv("ATOM_STORE_DELETE_ALL_HBM", "1") == "1"),
        help="1: a Store block is deleted only when EVERY P's HBM holds it; "
        "0: nothing is deleted (default ATOM_STORE_DELETE_ALL_HBM, 1)",
    )
    parser.add_argument(
        "--delete-pressure-gate",
        type=int,
        default=int(os.getenv("ATOM_STORE_DELETE_PRESSURE_GATE", "1") != "0"),
        help="1: deletes wait for Store pressure (the masters' fill at the "
        "watermark, else the eviction proxy); 0: they do not, gated only by "
        "every P's HBM holding the chunk, the hold, pacing and the breaker "
        "(default ATOM_STORE_DELETE_PRESSURE_GATE, 1)",
    )
    parser.add_argument(
        "--control-file",
        default=None,
        help="switch file read while running (coord_deletes=0|1); default "
        "ATOM_STORE_INCR_CONTROL",
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO)
    from atom.kv_transfer.offload.mooncake_store.switches import Switches

    switches = Switches(args.control_file)
    factory = lookup_store_ops(json.loads(args.pools_json), args.local_hostname)
    members = [m for m in args.members.split(",") if m]
    core = CoordinatorCore(
        members,
        now=time.monotonic(),
        fence_s=args.fence_s,
        delete_hold_s=args.delete_hold_s,
        rewrite_quiet_s=args.rewrite_quiet_s,
        pressure_evictions=args.pressure_evictions,
        pressure_window_s=args.pressure_window_s,
        delete_all_hbm=bool(args.delete_all_hbm),
        delete_chunks_s=args.delete_chunks_s,
        delete_piece_chunks=args.delete_piece_chunks,
        delete_breaker_frac=args.delete_breaker_frac,
        delete_pause_s=args.delete_pause_s,
        delete_high_watermark=args.delete_high_watermark,
        delete_pressure_gate=bool(args.delete_pressure_gate),
    )
    logger.info(
        "store coordinator: delete pressure gate %s",
        (
            f"on (fill >= {args.delete_high_watermark:g}, else the eviction proxy)"
            if args.delete_pressure_gate
            else "off (the pressure is read and logged, not waited for)"
        ),
    )
    core.set_deletes(switches.coord_deletes)
    poller = None
    if args.metrics_port_offset >= 0:
        poller = MasterFillPoller(
            master_metrics_urls(json.loads(args.pools_json), args.metrics_port_offset)
        )
    server = CoordinatorServer(
        args.bind, core, store_factory=factory, switches=switches, fill_poller=poller
    )
    server.chunk_bytes = args.chunk_bytes
    server.run()


if __name__ == "__main__":
    main()
