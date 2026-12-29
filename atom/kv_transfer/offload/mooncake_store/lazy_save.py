# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""``ATOM_STORE_LAZY_SAVE``: the Store keeps the KV that HBM evicts.

The eager policy stores every prompt chunk as it is computed. Both tiers evict by
last use, so a Store not much larger than the HBM prefix cache holds what HBM
holds, and mostly not what HBM lost. Here no request stores its own prompt:

* When a request's blocks are released, each full prompt chunk is remembered by
  its block ids and their content hashes (`_note_released`).
* Every few steps the chunks among the blocks the next allocations would evict
  are pinned and stored (`_demote`), an ordinary save request to the workers,
  then given back where they were found (`BlockPool.unpin`). A few seconds after
  the last allocation no save starts any more.
* HBM evicts a prompt tail first, so its head is in HBM and its tail in the
  Store. A lookup keeps which chunks the Store holds, and the hit is the run
  that starts where HBM's ends. An answer is asked for again when HBM handed
  the Store the start of that run since, or when its read lease ran out
  (`_ask_again_if_outdated`).

A chunk evicted before it was stored is recomputed, never misread: a key names
its tokens, and a pinned block cannot be handed out. Another engine or DP rank
finds a prefix only once this one's HBM evicted it, so this is for conversations
that stay on one rank (``ATOM_DP_SESSION_AFFINITY``).
"""

from __future__ import annotations

import logging
import time
from collections import OrderedDict

from atom.kv_transfer.disaggregation.types import SaveOperationId
from atom.kv_transfer.offload.chunked_scheduler import (
    DENSE_PAGE_SOURCE_QUIESCENT_CHANNEL,
    DENSE_PAGE_STORE_CHANNEL,
)
from atom.kv_transfer.offload.kv_store.keys import chunk_digest
from atom.kv_transfer.offload.kv_store.scheduler import (
    monotonic_clock_id,
    prompt_chunk_hashes,
)
from atom.kv_transfer.offload.metadata import LMCacheReqMeta, SaveSpec
from atom.kv_transfer.offload.mooncake_store.scheduler import (
    MooncakeStoreOffloadScheduler,
)
from atom.model_engine.block_pool import BlockPool
from atom.model_engine.sequence import SequenceStatus, resumes_offload_prefill
from atom.utils import envs

logger = logging.getLogger("atom")

#: The request ID of the demotions: no request holds their blocks.
LAZY_SAVE_REQ_ID = "lazy-save"
#: Chunks of one demotion: it pins its blocks until the last of them is stored.
_CHUNKS_PER_SAVE = 128
#: Demotions in flight: past them the rest waits, and the horizon absorbs it.
_MAX_SAVES = 6
#: Steps between two looks at the cold end: they allocate little beside the horizon.
_EVERY = 4
#: No save starts this long after the last allocation: sleep waits 30 s for those
#: in flight. Not at once, a prefill that allocates nothing is when saves catch up.
_QUIET_S = 5.0
_LOG_INTERVAL_S = 60.0
#: Stored chunks remembered: more than a rank stores while a request queues.
_STORED_CAP = 1 << 18


class LazyMooncakeStoreScheduler(MooncakeStoreOffloadScheduler):
    """The Store scheduler with demotions instead of a request's own saves."""

    def __init__(self, config) -> None:
        super().__init__(config)
        reason = self._refusal(config)
        if reason is not None:
            self.close()
            raise ValueError(f"ATOM_STORE_LAZY_SAVE {reason}")
        self._horizon = 0
        self._lease_ttl_s = self._store_cfg.lease_ttl_s
        # block id -> (chunk digest, block ids, block hashes) of the released
        # chunk it holds, under each of the chunk's blocks; checked against
        # the pool before use, since a block may hold something else by then.
        self._released: dict[int, tuple] = {}
        # operation -> (pinned block ids, when it was sent)
        self._pinned: dict[SaveOperationId, tuple[list[int], float]] = {}
        # operation -> (its `_released` entries, when it was sent), until the
        # workers say whether it was stored.
        self._unsettled: dict[SaveOperationId, tuple[list, float]] = {}
        self._failed_at = 0.0
        self._tick = 0
        # How far allocations had come when the whole horizon was last looked at:
        # the cold end is walked again once they spent a part of it.
        self._clean_at: int | None = None
        # `pool.blocks_allocated`, and when it was last seen to move.
        self._allocated, self._allocated_at = -1, 0.0
        self._counts = dict.fromkeys(
            ("demoted", "stale", "failed", "reclaimed", "asked_again"), 0
        )
        self._next_log = time.monotonic() + _LOG_INTERVAL_S
        # lookup id -> per chunk, whether every rank's object is in the Store.
        self._presence = self._lookup_client.backend.presence = OrderedDict()
        # chunk digest -> when its demotion was stored.
        self._stored_at: OrderedDict[bytes, float] = OrderedDict()

    def _refusal(self, config) -> str | None:
        """Why lazy saves cannot run here, or None."""
        if not (self._do_save and self._do_load):
            return f"needs a role that saves and loads, not {self.kv_role!r}"
        if envs.ATOM_STORE_COEVICT_ORPHANS:
            return (
                "and ATOM_STORE_COEVICT_ORPHANS cannot be on together: lazy saves "
                "leave a prompt's head in HBM only, and the other removes every "
                "stored chunk behind a missing head"
            )
        routing = config.dp_load_balance
        ranks = config.parallel_config.data_parallel_size
        if self._store_cfg.session_migrate_margin is not None:
            routing = "mooncake_store.session_migrate_margin"
        elif ranks == 1 or routing not in ("prefix_spread", "share_cache"):
            return None
        return (
            f"does not run with {routing}, which counts on the Store holding what "
            "another rank computed"
        )

    def bind_block_manager(self, block_manager) -> None:
        super().bind_block_manager(block_manager)
        if not block_manager.enable_prefix_caching:
            raise ValueError(
                "ATOM_STORE_LAZY_SAVE stores what the HBM prefix cache evicts: it "
                "needs --enable_prefix_caching"
            )
        pool = block_manager.kv
        if type(pool) is not BlockPool:
            raise ValueError(
                "ATOM_STORE_LAZY_SAVE reads the eviction order of BlockPool, not "
                f"of {type(pool).__name__}"
            )
        ranks = self._config.parallel_config.data_parallel_size
        if ranks > 1 and not envs.ATOM_DP_SESSION_AFFINITY:
            logger.warning(
                "Mooncake Store offload: lazy saves without ATOM_DP_SESSION_AFFINITY: "
                "a conversation that changes rank misses what its last rank holds"
            )
        # 3/16: what a burst of admissions evicts while saves wait has to fit. At
        # 1/16, 19% of a measured load's evicted chunks left unsaved, here 3%.
        self._horizon = (
            envs.ATOM_STORE_LAZY_SAVE_HORIZON or pool.num_usable_blocks * 3 // 16
        )
        pool.stamp_release = True  # `BlockPool.unpin` goes by the release times
        block_manager.on_release = self._note_released
        logger.info(
            "Mooncake Store offload: lazy saves on; chunks within %d of %d blocks "
            "of eviction are stored",
            self._horizon,
            pool.num_usable_blocks,
        )

    # -- what a request leaves -------------------------------------------------
    def update_state_after_alloc(self, seq) -> None:
        super().update_state_after_alloc(seq)
        self._save_tracker.pop(str(seq.id), None)

    def _note_released(self, seq) -> None:
        """`seq`'s computed prompt chunks, as its blocks are about to be freed."""
        size = self.chunk_size // self.block_size
        done = min(int(seq.num_cached_tokens), int(seq.num_prompt_tokens))
        table = seq.block_table
        chunks = min(done // self.chunk_size, len(table) // size)
        if not chunks:
            return
        pool = self._block_manager.kv
        blocks, index, released = pool.blocks, pool.index_get, self._released
        digests = prompt_chunk_hashes(seq, self.chunk_size)
        for chunk in range(chunks):
            ids = tuple(table[chunk * size : (chunk + 1) * size])
            hashes = tuple([blocks[b].hash for b in ids])
            if -1 in hashes or index(hashes[-1]) != ids[-1]:
                continue  # not published, or another block is the canonical one
            entry = (chunk_digest(digests, chunk), ids, hashes)
            for b in ids:
                released[b] = entry

    # -- demotion ----------------------------------------------------------------
    def build_connector_meta(self):
        meta = super().build_connector_meta()
        self._reclaim_demotions()
        if self._do_save:  # not `build_load_meta`: saves leave with a step's own
            self._tick += 1
            if self._tick % _EVERY == 0:
                self._demote(meta)
                self._maybe_log()
        return meta

    def _demote(self, meta) -> None:
        pool = self._block_manager.kv
        # Vacant blocks go first, and those being stored come back at the front.
        vacant = pool.num_free - pool.num_reusable_free
        pinned = sum(len(ids) for ids, _ in self._pinned.values())
        if vacant >= self._horizon:
            self._clean_at = None  # nothing left in it, as after a cache reset
            return
        want = self._horizon - vacant - pinned
        # A pinned block cannot be allocated: a quarter of the free ones, at
        # least, stay for the requests.
        room = ((pool.num_free + pinned) * 3 // 4 - pinned) // (
            self.chunk_size // self.block_size
        )
        room = min(room, (_MAX_SAVES - len(self._pinned)) * _CHUNKS_PER_SAVE)
        if want <= 0 or room <= 0 or not self._may_emit_save():
            return
        now = time.monotonic()
        if pool.blocks_allocated != self._allocated:
            self._allocated, self._allocated_at = pool.blocks_allocated, now
        elif now - self._allocated_at >= _QUIET_S:
            return
        taken = pool.blocks_evicted - vacant
        # A look walks the whole horizon: one per sixteenth of it spent.
        if self._clean_at is not None and taken - self._clean_at < self._horizon // 16:
            return
        self._clean_at = taken
        for group, _ in self._pick(pool, want, room):
            ids = [b for _, chunk_ids, _ in group for b in chunk_ids]
            pool.pin(ids)
            operation = SaveOperationId(LAZY_SAVE_REQ_ID, self._save_nonce)
            self._save_nonce += 1
            self._pinned[operation] = (ids, now)
            self._unsettled[operation] = (group, now)
            self._track_save_statistics(operation, len(group) * self.chunk_size)
            meta.add_request(
                LMCacheReqMeta(
                    req_id=LAZY_SAVE_REQ_ID,
                    token_ids=[],
                    block_ids=ids,
                    save_spec=SaveSpec(skip_leading_tokens=0, can_save=True),
                    save_operation=operation,
                    chunk_hashes=b"".join(digest for digest, _, _ in group),
                    # Also where the reclaim below counts from: the workers stop
                    # reading the blocks before it unpins them.
                    dispatched_at=now,
                    dispatch_clock=monotonic_clock_id(),
                )
            )
            self._counts["demoted"] += len(group)

    def _pick(self, pool, want: int, room: int) -> list[tuple[list, set]]:
        """At most `room` noted chunks among the `want` coldest blocks, as saves
        and the blocks each reads. A save cannot read a block twice, and prompts
        that part inside a chunk share its first blocks: those chunks go to
        different saves, or wait for the next round."""
        released, blocks, index = self._released, pool.blocks, pool.index_get
        taken = {entry[0] for group, _ in self._unsettled.values() for entry in group}
        saves: list[tuple[list, set]] = []
        for looked, block_id in enumerate(pool.coldest()):
            if looked >= want:
                break
            if room <= 0:
                self._clean_at = None  # more is left
                break
            entry = released.get(block_id)
            if entry is None:
                continue
            digest, ids, hashes = entry
            # Part of it was evicted, or another request published the same
            # chunk since: that copy is the one a hit finds, and the one stored
            # (the Store refuses a call that names one key twice).
            stale = (
                any(blocks[b].hash != h for b, h in zip(ids, hashes))
                or index(hashes[-1]) != ids[-1]
                or digest in taken
            )
            if not stale:
                for group, reads in saves:
                    if len(group) < _CHUNKS_PER_SAVE and reads.isdisjoint(ids):
                        break
                else:
                    if len(self._pinned) + len(saves) >= _MAX_SAVES:
                        self._clean_at = None
                        continue
                    group, reads = [], set()
                    saves.append((group, reads))
                group.append(entry)
                reads.update(ids)
                taken.add(digest)
                room -= 1
            self._counts["stale"] += stale
            for b in ids:
                if released.get(b) is entry:
                    del released[b]
        return saves

    def connector_completion(self, completion) -> bool | None:
        operation = completion.operation_id
        if (
            not isinstance(operation, SaveOperationId)
            or operation.req_id != LAZY_SAVE_REQ_ID
        ):
            return super().connector_completion(completion)
        channel, succeeded = completion.channel, completion.succeeded
        if channel == DENSE_PAGE_STORE_CHANNEL and succeeded:
            self._demotion_stored(operation)
        elif channel == DENSE_PAGE_STORE_CHANNEL:
            self._demotion_failed(operation)
        elif channel == DENSE_PAGE_SOURCE_QUIESCENT_CHANNEL and succeeded:
            self._unpin(operation)  # no rank reads its blocks any more
        else:
            return False
        return None

    def _demotion_stored(self, operation) -> None:
        self._unpin(operation)
        group, _ = self._unsettled.pop(operation, ((), 0.0))
        self._finish_save_statistics(operation)
        self._resume_saves()
        now, stored = time.monotonic(), self._stored_at
        for digest, _, _ in group:
            stored[digest] = now
            stored.move_to_end(digest)
        while len(stored) > _STORED_CAP:
            stored.popitem(last=False)

    def _demotion_failed(self, operation) -> None:
        """Its blocks stay pinned until every rank stopped reading them, or
        `_reclaim_demotions`; then its chunks can be picked again."""
        group, sent = self._unsettled.pop(operation, ((), 0.0))
        self._cancel_save_statistics(operation)
        self._counts["failed"] += len(group)
        for entry in group:
            for b in entry[1]:
                self._released.setdefault(b, entry)
        self._clean_at = None
        # Demotions one fault fails together lengthen the pause once.
        if group and sent >= self._failed_at:
            self._failed_at = time.monotonic()
            self._pause_saves()

    def _unpin(self, operation) -> None:
        self._block_manager.kv.unpin(*self._pinned.pop(operation, ((), 0.0)))

    def _reclaim_demotions(self) -> None:
        """Unpin demotions no worker reported within the save abandon window;
        the workers stopped reading their blocks well before it."""
        expired = time.monotonic() - self.save_abandon_timeout_s()
        for operation, (_, sent) in list(self._pinned.items()):
            if sent > expired:
                break
            self._counts["reclaimed"] += 1
            self._unpin(operation)
            if self._unsettled.pop(operation, None) is not None:
                self._cancel_save_statistics(operation)

    def has_pending_work(self) -> bool:
        return bool(self._pinned) or super().has_pending_work()

    def _maybe_log(self) -> None:
        now = time.monotonic()
        if now < self._next_log:
            return
        self._next_log = now + _LOG_INTERVAL_S
        logger.info(
            "[OFFLOAD-LAZY] chunks demoted=%d stale=%d failed=%d "
            "saves_reclaimed=%d lookups_again=%d in_flight=%d blocks_evicted=%d",
            *self._counts.values(),
            len(self._pinned),
            self._block_manager.kv.blocks_evicted,
        )

    # -- hits ----------------------------------------------------------------------
    def _first_missing_chunk(self, seq) -> int:
        """The chunk in which HBM's run of `seq`'s prompt ends."""
        held = self._block_manager.prefix_hit_blocks(seq)
        return held * self.block_size // self.chunk_size

    def _lease_ran_out(self, sid: str) -> bool:
        asked, lease = self._lookup_client.query_started(sid), self._lease_ttl_s
        return asked is not None and time.monotonic() - asked >= lease

    def _start_moved(self, seq, sid: str) -> bool:
        """Whether the chunk past what HBM holds of `seq`'s prompt was stored
        after the Store was asked about it."""
        asked = self._lookup_client.query_started(sid)
        if asked is None or not self._stored_at:
            return False
        if next(reversed(self._stored_at.values())) < asked:
            return False
        digests = prompt_chunk_hashes(seq, self.chunk_size)
        digest = chunk_digest(digests, self._first_missing_chunk(seq))
        return self._stored_at.get(digest, 0.0) >= asked

    def _ask_again_if_outdated(self, seq, outdated) -> None:
        """Ask the Store again about a waiting `seq` whose answer `outdated(sid)`
        rejects, also one that armed a load no admission has taken yet."""
        sid = str(seq.id)
        client = self._lookup_client
        if (
            seq.status != SequenceStatus.WAITING
            or sid in self._reqs_need_recv
            or sid in self._active_load_operations
            or resumes_offload_prefill(seq)
            or self._load_failed_seqs.get(sid) is seq
            or client.is_pending(sid)
            or not outdated(sid)
        ):
            return
        asked = client.query_started(sid)
        if asked is None or time.monotonic() - asked > envs.OFFLOAD_LOOKUP_DEFER_S:
            # A wait for the dropped answer may have left its clock running; it
            # is not the new query's. A younger answer keeps the clock, so a
            # lease shorter than a round trip cannot hold the request for good.
            self._lookup_defer_since.pop(sid, None)
        self._clear_pending_load(sid)
        self._lookup_results.pop(sid, None)
        self._forget_tier_hit(sid)
        self._counts["asked_again"] += 1
        client.submit(seq, sid)

    def prefetch_lookups(self, seqs) -> None:
        # Ahead of admission, so an answer that only aged costs it no wait.
        seqs = list(seqs)
        for seq in seqs:
            self._ask_again_if_outdated(seq, self._lease_ran_out)
        super().prefetch_lookups(seqs)

    def _lookup_in_flight(self, seq) -> bool:
        self._ask_again_if_outdated(
            seq, lambda sid: self._lease_ran_out(sid) or self._start_moved(seq, sid)
        )
        return super()._lookup_in_flight(seq)

    def _answer_from_tier_hit(self, seq, sid: str, hit: int):
        """`hit` counts from chunk 0; the usable one starts where HBM's ends."""
        presence = self._presence.get(sid)
        if presence is not None:
            first = self._first_missing_chunk(seq)
            end = presence.find(b"\0", first) if first < len(presence) else first
            end = len(presence) if end < 0 else end
            hit = self._loadable_hit(end * self.chunk_size, seq.num_prompt_tokens)
            if hit <= first * self.chunk_size:
                hit = 0
                if sid not in self._reqs_need_recv:
                    # A load an earlier, longer answer armed is no longer there.
                    self._load_specs.pop(sid, None)
        return super()._answer_from_tier_hit(seq, sid, hit)

    def request_finished(self, seq) -> None:
        self._presence.pop(str(seq.id), None)
        super().request_finished(seq)


__all__ = ["LazyMooncakeStoreScheduler"]
