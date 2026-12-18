# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""A prefill server's side of the Store coordinator (`coordinator.py`).

Active with ``ATOM_STORE_MODE=incremental`` and ``ATOM_STORE_COORDINATOR``
(the coordinator's endpoint) and ``ATOM_STORE_COORDINATOR_MEMBER`` (this
server's member id, one of the coordinator's fixed ``--members``). It replaces
the per-server policy of `incremental.StoreIncrementalMixin`: no removal on
reuse or after a load, no deferred-record pre-write. Instead:

* **Holdings.** When a request finishes, every full prompt chunk whose blocks
  are resident, indexed, reachable from chunk 0 (its parent chunk held) and
  have their draft rows is held: ADD. A block leaving the HBM index (the pool's
  eviction hook, `clear_index`) evicts every chunk it belongs to and, since
  their prefix is no longer reachable, every descendant: EVICT.
* **Cold.** The tail scan marks a held chunk COLD when one of its blocks is in
  the coldest `ATOM_STORE_INCREMENTAL_TAIL_PCT` of the free LRU -- and only
  once its blocks are pinned (claimed), inside the pre-write pin cap, so it
  cannot be evicted before it is written back. COLD is never withdrawn; it
  ends with the chunk's eviction.
* **Writes** only on the coordinator's grant: SKIP (the Store holds it) frees
  the pin; WRITE puts it with the late-save path, and the pin is freed only
  after the store terminal confirmed it (WROTE). A failed write keeps the pin;
  the coordinator grants it again.
* **Reads.** The run a held Store hit will load is READ until the hit is
  released (load reported, request finished, no load); the coordinator never
  deletes a chunk being read.
* **Sync.** Events are batched per step with a sequence number; on the
  coordinator's request (a gap, a new incarnation, a new coordinator) the
  server sends a snapshot of what it holds, reports cold and reads.
* **Fallback.** With no message from the coordinator for `_FALLBACK_S`, pinned
  cold chunks are written without a grant (the Store is never shrunk then:
  only the coordinator removes).

Nothing here waits: sends are non-blocking, grants are polled each step.
"""

from __future__ import annotations

import logging
import os
import time
from collections import Counter
from dataclasses import dataclass

from atom.kv_transfer.offload.kv_store.keys import chunk_digest
from atom.kv_transfer.offload.kv_store.scheduler import prompt_chunk_hashes
from atom.utils import envs

logger = logging.getLogger("atom")

# Seconds without any coordinator message after which pinned cold chunks are
# written without a grant.
_FALLBACK_S = 10.0


@dataclass(eq=False)
class _Held:
    seq: object
    index: int
    hashes: tuple
    parent: bytes | None


class CoordinatedStoreMixin:
    """The coordinator member hooks; inert unless `_coord` is set."""

    _coord = False

    # -- setup -----------------------------------------------------------------
    def _coord_init_from_env(self) -> None:
        endpoint = envs.ATOM_STORE_COORDINATOR
        if not endpoint:
            return
        member = envs.ATOM_STORE_COORDINATOR_MEMBER
        if not member:
            raise ValueError(
                "ATOM_STORE_COORDINATOR needs ATOM_STORE_COORDINATOR_MEMBER, this "
                "server's member id"
            )
        from atom.kv_transfer.offload.mooncake_store.coordinator import (
            CoordinatorClient,
        )

        self._coord_enable(CoordinatorClient(endpoint, member), member)

    def _coord_enable(self, client, member: str) -> None:
        """Become member `member` through `client` (`send` / `poll`)."""
        self._coord = True
        self._incr_removals = False  # the coordinator alone removes
        self._coord_client = client
        self._coord_member = str(member)
        self._coord_incarnation = f"{os.getpid()}-{time.time_ns()}"
        self._coord_seq = 0
        self._coord_events: list = []
        self._coord_generation = None
        self._coord_heard_at = time.monotonic()
        self._coord_held: dict[bytes, _Held] = {}
        self._coord_by_block: dict[int, set] = {}
        self._coord_children: dict[bytes, set] = {}
        self._coord_cold: set = set()
        self._coord_pins: dict[bytes, tuple] = {}
        self._coord_to_write: dict[bytes, bool] = {}
        self._coord_writing: set = set()
        self._coord_reads: dict[str, tuple] = {}
        self.coordinator_stats: Counter = Counter()
        if self._block_manager is not None:
            self._coord_bind(self._block_manager)
        self._coord_hello()
        logger.info(
            "Mooncake Store offload: incremental Store under the coordinator as "
            "member %s",
            member,
        )

    def _coord_bind(self, manager) -> None:
        """Hook the pool: a block leaving the index evicts its chunks."""
        if getattr(self, "_coord_bound", None) is manager:
            return
        self._coord_bound = manager
        pool = getattr(manager, "kv", None)
        if pool is None or not hasattr(pool, "_on_evict"):
            raise RuntimeError("the Store coordinator needs ATOM's BlockPool")
        previous = pool._on_evict

        def on_evict(block_hash, previous=previous):
            if previous is not None:
                previous(block_hash)
            self._coord_block_gone(block_hash)

        pool._on_evict = on_evict
        clear_index = pool.clear_index

        def clear(clear_index=clear_index):
            clear_index()
            for digest in list(self._coord_held):
                self._coord_evict(digest)

        pool.clear_index = clear

    # -- messages ----------------------------------------------------------------
    def _coord_send(self, message: dict) -> None:
        message.update(m=self._coord_member, inc=self._coord_incarnation)
        if not self._coord_client.send(message):
            self.coordinator_stats["send_dropped"] += 1

    def _coord_hello(self) -> None:
        layout = {
            "namespace": getattr(self, "_namespace", None),
            "chunk": int(self.chunk_size),
        }
        self._coord_send({"t": "hello", "layout": layout})

    def _coord_snapshot(self) -> None:
        self._coord_events = []
        reads = [
            d for _seq, digests, _key in self._coord_reads.values() for d in digests
        ]
        self._coord_send(
            {
                "t": "snap",
                "seq": self._coord_seq,
                "held": list(self._coord_held),
                "cold": [d for d in self._coord_cold if d in self._coord_held],
                "reads": reads,
                "writing": [d for d in self._coord_writing if d in self._coord_held],
            }
        )
        self._coord_seq += 1
        self.coordinator_stats["snapshots"] += 1

    def _coord_event(self, *event) -> None:
        self._coord_events.append(event)

    def _coord_flush(self) -> None:
        if not self._coord_events:
            return
        events, self._coord_events = self._coord_events, []
        self._coord_send({"t": "ev", "seq": self._coord_seq, "ev": events})
        self._coord_seq += 1

    def _coord_receive(self, now: float) -> None:
        for message in self._coord_client.poll():
            self._coord_heard_at = now
            generation = message.get("gen")
            kind = message.get("t")
            if generation is not None and generation != self._coord_generation:
                new = self._coord_generation is not None
                self._coord_generation = generation
                if new and kind != "need_snap":
                    self._coord_hello()  # a new coordinator: resync
            if kind == "need_snap":
                self._coord_snapshot()
            elif kind == "grant":
                for digest in message.get("skip", ()):
                    self._coord_to_write.pop(digest, None)
                    self._coord_unpin(digest)
                    self.coordinator_stats["grants_skip"] += 1
                for digest in message.get("write", ()):
                    if digest in self._coord_pins:
                        self._coord_to_write[digest] = True
                        self.coordinator_stats["grants_write"] += 1
            elif kind == "reject":
                logger.error(
                    "Mooncake Store offload: the coordinator refused member %s",
                    self._coord_member,
                )

    # -- holdings ----------------------------------------------------------------
    def _coord_add_prefix(self, seq) -> None:
        """Hold every reachable, complete chunk of a finished request."""
        manager = self._block_manager
        if manager is None:
            return
        chunk = int(self.chunk_size)
        per_chunk = chunk // int(self.virtual_block_size)
        frontier = min(int(seq.num_cached_tokens), int(seq.num_prompt_tokens))
        table = list(seq.block_table)
        hashes = prompt_chunk_hashes(seq, chunk)
        kv = manager.kv
        parent = None
        for index in range(frontier // chunk):
            blocks = table[index * per_chunk : (index + 1) * per_chunk]
            if len(blocks) < per_chunk:
                return
            block_hashes = []
            for block_id in blocks:
                block_hash = kv.block(int(block_id)).hash
                if block_hash == -1 or kv.lookup(block_hash) != int(block_id):
                    return
                block_hashes.append(block_hash)
            if self._draft_window is not None and self._draft_rows_missing_in(
                table, index
            ):
                return  # without its draft rows it is not held, nor above it
            digest = chunk_digest(hashes, index)
            held = self._coord_held.get(digest)
            if held is not None:
                held.seq = seq  # the freshest source for a write-back
            else:
                self._coord_held[digest] = _Held(
                    seq, index, tuple(block_hashes), parent
                )
                for block_hash in block_hashes:
                    self._coord_by_block.setdefault(block_hash, set()).add(digest)
                if parent is not None:
                    self._coord_children.setdefault(parent, set()).add(digest)
                self._coord_event("add", digest)
            parent = digest

    def _coord_block_gone(self, block_hash: int) -> None:
        for digest in list(self._coord_by_block.get(block_hash, ())):
            self._coord_evict(digest)

    def _coord_evict(self, digest: bytes) -> None:
        """Evict `digest` and every chunk above it (no longer reachable)."""
        stack = [digest]
        while stack:
            current = stack.pop()
            held = self._coord_held.pop(current, None)
            if held is None:
                continue
            for block_hash in held.hashes:
                owners = self._coord_by_block.get(block_hash)
                if owners is not None:
                    owners.discard(current)
                    if not owners:
                        del self._coord_by_block[block_hash]
            if held.parent is not None:
                siblings = self._coord_children.get(held.parent)
                if siblings is not None:
                    siblings.discard(current)
            stack.extend(self._coord_children.pop(current, ()))
            self._coord_cold.discard(current)
            self._coord_to_write.pop(current, None)
            self._coord_unpin(current)
            self._coord_event("evict", current)
            self.coordinator_stats["evicted"] += 1

    # -- cold, pins, writes ------------------------------------------------------
    def _coord_scan_cold(self, tail) -> None:
        if tail is None:
            return
        kv = self._block_manager.kv
        cap = self._incr_pin_cap()
        pinned = self._incr_pinned_blocks()
        for block_id in tail:
            for digest in list(self._coord_by_block.get(kv.block(block_id).hash, ())):
                if digest in self._coord_cold or digest not in self._coord_held:
                    continue
                if pinned >= cap:
                    self.coordinator_stats["cold_unpinned"] += 1
                    return
                blocks = self._coord_pin(digest)
                if blocks is None:
                    continue
                pinned += blocks
                self._coord_cold.add(digest)
                self._coord_event("cold", digest)

    def _coord_pin(self, digest: bytes) -> int | None:
        """Claim every block of `digest`; None (and evicted) if one is gone."""
        held = self._coord_held[digest]
        kv = self._block_manager.kv
        claimed = []
        for block_hash in held.hashes:
            block_id = kv.lookup(block_hash)
            if block_id < 0 or kv.block(block_id).hash != block_hash:
                if claimed:
                    self._block_manager.free_leased_blocks(claimed)
                self._coord_evict(digest)
                return None
            kv.claim(block_id)
            claimed.append(block_id)
        self._coord_pins[digest] = tuple(claimed)
        return len(claimed)

    def _coord_unpin(self, digest: bytes) -> None:
        blocks = self._coord_pins.pop(digest, None)
        if blocks:
            self._block_manager.free_leased_blocks(blocks)

    def _coord_pinned_blocks(self) -> int:
        return sum(len(blocks) for blocks in self._coord_pins.values())

    def _coord_emit_writes(self, now: float) -> None:
        """Put the granted chunks, one late save per run of a request's
        contiguous chunks, at most one per request at a time."""
        if now - self._coord_heard_at > _FALLBACK_S:
            # The coordinator is gone: write what is pinned, unasked.
            for digest in self._coord_pins:
                if digest not in self._coord_writing:
                    self._coord_to_write.setdefault(digest, False)
        if not self._coord_to_write:
            return
        runs: dict[int, list] = {}
        for digest in self._coord_to_write:
            held = self._coord_held.get(digest)
            if held is not None and digest not in self._coord_writing:
                runs.setdefault(id(held.seq), []).append(held)
        chunk = int(self.chunk_size)
        for helds in runs.values():
            seq = helds[0].seq
            sid = str(seq.id)
            if sid in self._save_tracker:
                continue  # its previous run is still being put
            helds.sort(key=lambda held: held.index)
            first = last = helds[0].index
            for held in helds[1:]:
                if held.index != last + 1:
                    break
                last = held.index
            seq._offload_finished = True
            seq._offload_released = True
            seq._offload_finished_cached_tokens = (last + 1) * chunk
            self._save_tracker[sid] = [seq, first * chunk]
            hashes = prompt_chunk_hashes(seq, chunk)
            for index in range(first, last + 1):
                digest = chunk_digest(hashes, index)
                self._coord_to_write.pop(digest, None)
                self._coord_writing.add(digest)
            self.coordinator_stats["writes"] += 1

    def _coord_write_done(self, digests, succeeded: bool | None) -> None:
        """A late save's store terminal: tell the coordinator; free the pins
        of what is confirmed in the Store, keep the rest for the next grant.

        None: a terminal that does not say whether the put succeeded (no early
        block release); the pin stays until the coordinator, having checked
        the Store, answers SKIP (it is there) or WRITE (put it again)."""
        for digest in digests:
            if digest not in self._coord_writing:
                continue
            self._coord_writing.discard(digest)
            self._coord_event("wrote", digest, succeeded)
            if succeeded:
                self._coord_unpin(digest)
                self.coordinator_stats["written"] += 1
            elif succeeded is None:
                self.coordinator_stats["written_unverified"] += 1
            else:
                self.coordinator_stats["write_failed"] += 1

    # -- reads -------------------------------------------------------------------
    def _coord_read(self, sid: str, seq, first: int, end: int) -> None:
        chunk = int(self.chunk_size)
        previous = self._coord_reads.get(sid)
        key = (first // chunk, end // chunk)
        if previous is not None and previous[0] is seq and previous[2] == key:
            return
        self._coord_unread(sid)
        hashes = prompt_chunk_hashes(seq, chunk)
        digests = [chunk_digest(hashes, i) for i in range(*key)]
        self._coord_reads[sid] = (seq, digests, key)
        for digest in digests:
            self._coord_event("read", digest)

    def _coord_unread(self, sid: str) -> None:
        previous = self._coord_reads.pop(sid, None)
        if previous is not None:
            for digest in previous[1]:
                self._coord_event("unread", digest)

    # -- the step ------------------------------------------------------------------
    def _coord_tick(self, now: float, tail) -> None:
        self._coord_receive(now)
        self._coord_scan_cold(tail)
        self._coord_emit_writes(now)
        if getattr(self._coord_client, "lost", False):
            self._coord_client.lost = False
            self._coord_snapshot()
        self._coord_flush()


__all__ = ["CoordinatedStoreMixin"]
