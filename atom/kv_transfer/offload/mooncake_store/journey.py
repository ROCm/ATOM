# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""ATOM_STORE_JOURNEY_LOG: log-only request and eviction joins (full and
incremental). Changes no decision.

One ``[STORE-JOURNEY]`` line per finished request, key=value:

- ``rid`` the request id, ``prompt`` its prompt tokens;
- ``hbm_arrival`` the usable HBM prefix (tokens, the admission walk) when the
  request arrived (`offer_lookups`, else its first lookup), ``hbm_admit``
  that walk at admission, ``admitted`` the HBM hit admission took (after its
  gates: ``hbm_admit - admitted`` is KV the walk found but admission could not
  use, e.g. a prefix without its state), ``wait_s`` arrival to admission;
- ``store_hit`` the tokens the Store load was to add, ``loaded`` those it did
  (0 when it failed), ``load_failed`` 1 when a load was found and then failed
  (``load_retried`` its retry), ``computed`` the prompt tokens prefilled;
- ``recompute`` the computed tokens of chunks this server had computed before
  (the same digests, recomputed: lost from HBM and not loaded).

One ``[STORE-EVICT-MIX]`` line per minute: HBM blocks evicted (and per
second), split into ``fresh`` (computed here) and ``reloaded`` (loaded from
the Store) content, and -- with the coordinator, which knows -- the evicted
chunks whose Store copy is known (``store_yes``), known absent
(``store_no``) or believed too long ago (``store_unknown``).

`/tmp/t62rt/journey_parse.py` reads both.
"""

from __future__ import annotations

import logging
import random
import time
from collections import OrderedDict, deque

from atom.kv_transfer.offload.kv_store.keys import DIGEST_BYTES, chunk_digest
from atom.kv_transfer.offload.kv_store.scheduler import prompt_chunk_hashes

logger = logging.getLogger("atom")

_INTERVAL_S = 60.0
# Digests this server computed (for `recompute`), and block hashes it loaded
# (for `reloaded`): bounded LRUs.
_COMPUTED_CAP = 1 << 20
_LOADED_CAP = 1 << 21
# [STORE-OVERLAP]: complete chunks this server's HBM index holds (bounded),
# and how many of them a minute's sample probes.
_RESIDENT_CAP = 1 << 21
OVERLAP_SAMPLE = 2048


def _remember(history: OrderedDict, key) -> None:
    history[key] = None
    history.move_to_end(key)


class StoreJourney:
    """The joins of one scheduler; every method is cheap and never raises
    into the caller's decision."""

    def __init__(self, label: str) -> None:
        self.label = label
        # sid -> the request's fields so far.
        self.requests: dict[str, dict] = {}
        self.computed: OrderedDict = OrderedDict()
        self.loaded_blocks: OrderedDict = OrderedDict()
        self.evict = {
            "evicted": 0,
            "fresh": 0,
            "reloaded": 0,
            "store_yes": 0,
            "store_no": 0,
            "store_unknown": 0,
        }
        # Complete chunks resident in HBM: digest -> its blocks' hashes, and
        # block hash -> the digests it is part of (dropped on its eviction).
        self.resident: OrderedDict[bytes, tuple] = OrderedDict()
        self._by_block: dict[int, set] = {}
        # `BlockManager.draft_rows_missing` where a draft window is kept.
        self.draft_rows_missing = None
        # Overlap probes answered (off the scheduler thread), to log.
        self.overlap_done: deque = deque()
        # The caller's clock, from its first tick.
        self._next_at: float | None = None
        self._window_at = 0.0

    # -- requests -------------------------------------------------------------
    def arrived(self, seq, hbm: int) -> None:
        sid = str(seq.id)
        if sid in self.requests:
            return
        self.requests[sid] = {
            "seq": seq,
            "prompt": int(seq.num_prompt_tokens),
            "hbm_arrival": int(hbm),
            "arrived_at": time.monotonic(),
        }

    def admitted(self, seq, hbm_walk: int) -> None:
        entry = self.requests.get(str(seq.id))
        if entry is None or entry["seq"] is not seq or "admitted" in entry:
            return
        entry["hbm_admit"] = int(hbm_walk)
        entry["admitted"] = int(getattr(seq, "num_cached_tokens", 0) or 0)
        entry["wait_s"] = time.monotonic() - entry["arrived_at"]

    def load_planned(self, seq, hbm: int, end: int) -> None:
        entry = self.requests.get(str(seq.id))
        if entry is not None and entry["seq"] is seq:
            entry["store_hit"] = max(0, int(end) - int(hbm))
            entry["load"] = (int(hbm), int(end))

    def load_done(self, sid: str, ok: bool) -> None:
        entry = self.requests.get(sid)
        if entry is None or "load" not in entry:
            return
        hbm, end = entry.pop("load")
        if not ok:
            entry["load_failed"] = 1
            entry["load_retried"] = entry.get("load_retried", -1) + 1
            return
        entry["loaded"] = entry.get("loaded", 0) + max(0, end - hbm)
        entry.setdefault("loaded_ranges", []).append((hbm, end))

    def finished(self, seq, chunk: int, block_size: int, hash_of) -> None:
        """`seq` finished: its line; the blocks its loads filled (published by
        now, `hash_of(block id)`) count as reloaded when evicted."""
        entry = self.requests.pop(str(seq.id), None)
        if entry is None or entry["seq"] is not seq:
            return
        if block_size > 0 and hash_of is not None:
            table = list(getattr(seq, "block_table", ()))
            self._record_resident(seq, table, chunk, block_size, hash_of, entry)
            for hbm, end in entry.get("loaded_ranges", ()):
                for index in range(
                    hbm // block_size, min(len(table), end // block_size)
                ):
                    block_hash = hash_of(table[index])
                    if block_hash != -1:
                        _remember(self.loaded_blocks, block_hash)
            while len(self.loaded_blocks) > _LOADED_CAP:
                self.loaded_blocks.popitem(last=False)
        prompt = entry["prompt"]
        start = min(prompt, entry.get("admitted", 0) + entry.get("loaded", 0))
        computed = max(
            0, min(int(getattr(seq, "num_cached_tokens", 0)), prompt) - start
        )
        recompute = 0
        if chunk > 0:
            hashes = prompt_chunk_hashes(seq, chunk)
            count = len(hashes) // DIGEST_BYTES
            first = -(-start // chunk)
            last = min(count, prompt // chunk)
            for index in range(first, last):
                digest = chunk_digest(hashes, index)
                if digest in self.computed:
                    recompute += chunk
                _remember(self.computed, digest)
            while len(self.computed) > _COMPUTED_CAP:
                self.computed.popitem(last=False)
        logger.info(
            "[STORE-JOURNEY] p=%s rid=%s prompt=%d hbm_arrival=%d hbm_admit=%d "
            "admitted=%d wait_s=%.3f store_hit=%d loaded=%d load_failed=%d "
            "load_retried=%d computed=%d recompute=%d",
            self.label,
            getattr(seq, "id", "?"),
            prompt,
            entry["hbm_arrival"],
            entry.get("hbm_admit", -1),
            entry.get("admitted", -1),
            entry.get("wait_s", -1.0),
            entry.get("store_hit", 0),
            entry.get("loaded", 0),
            entry.get("load_failed", 0),
            max(0, entry.get("load_retried", 0)),
            computed,
            recompute,
        )

    def _record_resident(self, seq, table, chunk, block_size, hash_of, entry) -> None:
        """The complete chunks of `seq`'s prompt its HBM blocks hold, as
        resident (`[STORE-OVERLAP]`), until a block of one is evicted."""
        if chunk <= 0 or chunk % block_size:
            return
        per_chunk = chunk // block_size
        hashes = prompt_chunk_hashes(seq, chunk)
        frontier = min(int(getattr(seq, "num_cached_tokens", 0)), entry["prompt"])
        missing = self.draft_rows_missing
        for index in range(min(len(hashes) // DIGEST_BYTES, frontier // chunk)):
            blocks = table[index * per_chunk : (index + 1) * per_chunk]
            if len(blocks) < per_chunk:
                break
            if missing is not None and any(missing(b) for b in blocks):
                break  # without its draft rows: not a complete hit
            block_hashes = tuple(hash_of(b) for b in blocks)
            if -1 in block_hashes:
                break
            digest = chunk_digest(hashes, index)
            self.resident[digest] = block_hashes
            self.resident.move_to_end(digest)
            for block_hash in block_hashes:
                self._by_block.setdefault(block_hash, set()).add(digest)
        while len(self.resident) > _RESIDENT_CAP:
            digest, block_hashes = self.resident.popitem(last=False)
            for block_hash in block_hashes:
                owners = self._by_block.get(block_hash)
                if owners is not None:
                    owners.discard(digest)
                    if not owners:
                        del self._by_block[block_hash]

    def overlap_sample(self, count: int = OVERLAP_SAMPLE) -> list[bytes]:
        """Up to `count` random resident complete chunks."""
        digests = list(self.resident)
        if len(digests) > count:
            digests = random.sample(digests, count)
        return digests

    def overlap_answered(self, total: int, codes: list) -> None:
        """A sample's probe: per chunk 1 (every rank's object present), 0
        (one absent) or None (unanswered). Logged at the next tick."""
        self.overlap_done.append((total, codes))

    # -- evictions -------------------------------------------------------------
    def block_evicted(self, block_hash: int) -> None:
        for digest in self._by_block.pop(block_hash, ()):
            self.resident.pop(digest, None)
        evict = self.evict
        evict["evicted"] += 1
        if block_hash in self.loaded_blocks:
            del self.loaded_blocks[block_hash]
            evict["reloaded"] += 1
        else:
            evict["fresh"] += 1

    def chunk_evicted(self, verdict: str) -> None:
        self.evict["store_" + verdict] += 1

    def _log_overlap(self) -> None:
        while self.overlap_done:
            total, codes = self.overlap_done.popleft()
            logger.info(
                "[STORE-OVERLAP] p=%s hbm_chunks_total=%d sampled=%d in_store=%d "
                "absent=%d unknown=%d",
                self.label,
                total,
                len(codes),
                sum(1 for code in codes if code == 1),
                sum(1 for code in codes if code == 0),
                sum(1 for code in codes if code not in (0, 1)),
            )

    def tick(self, now: float, probe=None) -> None:
        """Once a minute: the eviction mix, and (`probe(digests, done)`, off
        the caller's thread) a sample of the resident chunks probed."""
        self._log_overlap()
        if self._next_at is None:
            self._window_at, self._next_at = now, now + _INTERVAL_S
        if now < self._next_at:
            return
        span = max(1e-9, now - self._window_at)
        evict = self.evict
        logger.info(
            "[STORE-EVICT-MIX] p=%s interval_s=%.0f blocks_evicted=%d "
            "blocks_per_s=%.1f fresh=%d reloaded=%d store_yes=%d store_no=%d "
            "store_unknown=%d",
            self.label,
            span,
            evict["evicted"],
            evict["evicted"] / span,
            evict["fresh"],
            evict["reloaded"],
            evict["store_yes"],
            evict["store_no"],
            evict["store_unknown"],
        )
        for key in evict:
            evict[key] = 0
        self._window_at = now
        self._next_at = now + _INTERVAL_S
        if probe is not None:
            total = len(self.resident)
            sample = self.overlap_sample()
            if sample:
                probe(sample, lambda codes: self.overlap_answered(total, codes))
