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
import time
from collections import OrderedDict

from atom.kv_transfer.offload.kv_store.keys import DIGEST_BYTES, chunk_digest
from atom.kv_transfer.offload.kv_store.scheduler import prompt_chunk_hashes

logger = logging.getLogger("atom")

_INTERVAL_S = 60.0
# Digests this server computed (for `recompute`), and block hashes it loaded
# (for `reloaded`): bounded LRUs.
_COMPUTED_CAP = 1 << 20
_LOADED_CAP = 1 << 21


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

    # -- evictions -------------------------------------------------------------
    def block_evicted(self, block_hash: int) -> None:
        evict = self.evict
        evict["evicted"] += 1
        if block_hash in self.loaded_blocks:
            del self.loaded_blocks[block_hash]
            evict["reloaded"] += 1
        else:
            evict["fresh"] += 1

    def chunk_evicted(self, verdict: str) -> None:
        self.evict["store_" + verdict] += 1

    def tick(self, now: float) -> None:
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
