# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""``ATOM_STORE_LAZY_SAVE``: the Store keeps the KV that HBM evicts.

Both tiers evict by last use, so a Store not much larger than the HBM prefix
cache that is given every chunk as it is computed holds what HBM holds, and
mostly not what HBM lost. Here no request stores its own prompt:

* As a request's blocks are released, each full prompt chunk is remembered by its
  block ids and their content hashes (`_note_released`).
* Every few steps the chunks among the blocks evicted next are pinned, stored by
  an ordinary save of the workers, and given back where they were (`_demote`).
* HBM evicts a prompt tail first, so a hit is the run of chunks the Store holds
  from where HBM's ends. An answer is asked for again when the start of that run
  was stored since, or its read lease ran out (`_ask_again_if_outdated`).

A chunk evicted before it was stored is recomputed, never misread: a key names
its tokens, and a pinned block cannot be handed out.
"""

from __future__ import annotations

import logging
import time
from collections import OrderedDict
from itertools import islice

from atom.kv_transfer.disaggregation.types import SaveOperationId
from atom.kv_transfer.offload.kv_store.keys import chunk_digest
from atom.kv_transfer.offload.kv_store.scheduler import (
    monotonic_clock_id,
    prompt_chunk_hashes,
)
from atom.kv_transfer.offload.metadata import LMCacheReqMeta, SaveSpec
from atom.kv_transfer.offload.mooncake_store.layouts import (
    DENSE_CODEC_ID,
    mooncake_codec_id,
)
from atom.kv_transfer.offload.mooncake_store.scheduler import (
    MooncakeStoreOffloadScheduler,
)
from atom.model_engine.block_pool import PinningBlockPool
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
        self._max_saves = min(_MAX_SAVES, self._max_pending_saves or _MAX_SAVES)
        self._chunk_blocks = self.chunk_size // self.block_size
        # block id -> (chunk digest, block ids, block hashes) of the released chunk
        # it was part of; the block may hold something else by now.
        self._released: dict[int, tuple] = {}
        # operation -> (pinned block ids, when it was sent)
        self._pinned: dict[SaveOperationId, tuple[list[int], float]] = {}
        # operation -> (its `_released` entries, when it was sent), until stored
        # or failed.
        self._unsettled: dict[SaveOperationId, tuple[list, float]] = {}
        self._failed_at = 0.0
        self._tick = 0
        # How far allocations had come when all of the horizon was last looked at.
        self._clean_at: int | None = None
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
        if config.pipeline_parallel_size > 1:
            # A save reclaimed here would leave its tally in `PPKVAggregator`, and
            # the engine would never look idle again.
            return "does not run with pipeline parallelism"
        if envs.ATOM_STORE_COEVICT_ORPHANS:
            # It removes chunks behind a missing head: here the head is in HBM only.
            return "does not run with ATOM_STORE_COEVICT_ORPHANS"
        if envs.ATOM_SCHED_RETAIN_WAITING_PREFIX:
            return "does not run with ATOM_SCHED_RETAIN_WAITING_PREFIX"
        if (
            self._store_cfg.protocol == "tcp"
            and mooncake_codec_id(config) == DENSE_CODEC_ID
        ):
            # A dense save packs up to four windows ahead there. Where they leave too
            # few slots for its next one, it waits for slots only it can free, and a
            # lazy save is long enough for that.
            return "does not run with dense KV over mooncake_store.protocol tcp"
        routing = config.dp_load_balance
        ranks = config.parallel_config.data_parallel_size
        if self._store_cfg.session_migrate_margin is not None:
            routing = "mooncake_store.session_migrate_margin"
        elif ranks == 1 or routing not in ("prefix_spread", "share_cache"):
            return None
        return f"does not run with {routing}: the Store lacks what other ranks hold"

    def make_block_pool(self, config, num_blocks, **kwargs):
        return PinningBlockPool(num_blocks, **kwargs)

    def bind_block_manager(self, block_manager) -> None:
        super().bind_block_manager(block_manager)
        if not block_manager.enable_prefix_caching:
            raise ValueError("ATOM_STORE_LAZY_SAVE needs --enable_prefix_caching")
        ranks = self._config.parallel_config.data_parallel_size
        if ranks > 1 and not envs.ATOM_DP_SESSION_AFFINITY:
            logger.warning(
                "ATOM_STORE_LAZY_SAVE without ATOM_DP_SESSION_AFFINITY: a "
                "conversation that changes rank misses what its last rank holds"
            )
        # 3/16: what a burst of admissions evicts while saves wait has to fit. At
        # 1/16, 19% of a measured load's evicted chunks left unsaved, here 3%.
        blocks = block_manager.kv.num_usable_blocks
        self._horizon = min(
            envs.ATOM_STORE_LAZY_SAVE_HORIZON or blocks * 3 // 16, blocks
        )
        logger.info("[OFFLOAD-LAZY] horizon %d of %d blocks", self._horizon, blocks)
        block_manager.on_release = self._note_released

    # -- what a request leaves -------------------------------------------------
    def update_state_after_alloc(self, seq) -> None:
        super().update_state_after_alloc(seq)
        self._save_tracker.pop(str(seq.id), None)

    def _note_released(self, seq) -> None:
        """`seq`'s computed prompt chunks, as its blocks are about to be freed."""
        size, table = self._chunk_blocks, seq.block_table
        done = min(int(seq.num_cached_tokens), int(seq.num_prompt_tokens))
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

    def build_drain_meta(self):
        return self.build_load_meta()  # only demotions are saves here

    def _demote(self, meta) -> None:
        pool = self._block_manager.kv
        # Vacant blocks go first, and those being stored come back at the front.
        vacant = pool.num_free - pool.num_reusable_free
        pinned = sum(len(ids) for ids, _ in self._pinned.values())
        if vacant >= self._horizon:
            self._clean_at = None  # nothing left in it, as after a cache reset
            return
        want = self._horizon - vacant - pinned
        # At least a quarter of the free blocks stay for the requests.
        room = ((pool.num_free + pinned) * 3 // 4 - pinned) // self._chunk_blocks
        room = min(room, (self._max_saves - len(self._pinned)) * _CHUNKS_PER_SAVE)
        if want <= 0 or room <= 0 or not self._may_emit_save():
            return
        taken = pool.blocks_evicted - vacant
        # A look walks the whole horizon: one per sixteenth of it spent.
        if self._clean_at is not None and taken - self._clean_at < self._horizon // 16:
            return
        self._clean_at = taken
        now = time.monotonic()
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
                    dispatched_at=now,  # as `_reclaim_demotions` counts
                    dispatch_clock=monotonic_clock_id(),
                )
            )
            self._counts["demoted"] += len(group)

    def _pick(self, pool, want: int, room: int) -> list[tuple[list, set]]:
        """At most `room` noted chunks among the `want` coldest blocks, as saves and
        the blocks each reads. Prompts that part inside a chunk share its first
        blocks, and a save cannot read one twice: such chunks go to different saves,
        or wait for the next round."""
        released, blocks, index = self._released, pool.blocks, pool.index_get
        taken = {entry[0] for group, _ in self._unsettled.values() for entry in group}
        saves: list[tuple[list, set]] = []
        for block_id in islice(pool.coldest(), want):
            if room <= 0:
                self._clean_at = None  # more is left
                break
            entry = released.get(block_id)
            if entry is None:
                continue
            digest, ids, hashes = entry
            # Part of it was evicted, or another copy is the one a hit finds (the
            # Store refuses a call that names one key twice).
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
                    if len(self._pinned) + len(saves) >= self._max_saves:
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

    def _store_finished(self, operation, *, succeeded: bool) -> None:
        """A demotion's report: no request has saves of its own."""
        group, sent = self._unsettled.pop(operation, ((), 0.0))
        now = time.monotonic()
        if succeeded:
            self._source_quiescent(operation)
            super()._store_finished(operation, succeeded=True)
            for digest, _, _ in group:
                self._stored_at[digest] = now
                self._stored_at.move_to_end(digest)
            while len(self._stored_at) > _STORED_CAP:
                self._stored_at.popitem(last=False)
            return
        # Its blocks stay pinned until every rank stopped reading them.
        self._cancel_save_statistics(operation)
        self._counts["failed"] += len(group)
        for entry in group:
            for b in entry[1]:
                self._released.setdefault(b, entry)
        self._clean_at = None
        # Demotions one fault fails together lengthen the pause once.
        if group and sent >= self._failed_at:
            self._failed_at = now
            self._pause_saves()

    def _source_quiescent(self, operation) -> None:
        """No rank reads its blocks any more."""
        self._block_manager.kv.unpin(*self._pinned.pop(operation, ((), 0.0)))

    def _reclaim_demotions(self) -> None:
        """Unpin demotions no worker reported within the save abandon window;
        the workers stopped reading their blocks well before it."""
        expired = time.monotonic() - self.save_abandon_timeout_s()
        for operation, (_, sent) in list(self._pinned.items()):
            if sent > expired:
                break
            self._counts["reclaimed"] += 1
            self._source_quiescent(operation)
            if self._unsettled.pop(operation, None) is not None:
                self._cancel_save_statistics(operation)

    def has_pending_work(self) -> bool:
        return bool(self._pinned) or super().has_pending_work()

    def pinned_save_blocks(self) -> int:
        return len(set().union(*(ids for ids, _ in self._pinned.values())))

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
        at = self._lookup_client.query_started(sid)
        return at is not None and time.monotonic() - at >= self._store_cfg.lease_ttl_s

    def _start_moved(self, seq, sid: str) -> bool:
        """Whether the chunk past what HBM holds of `seq`'s prompt was stored
        after the Store was asked about it."""
        asked = self._lookup_client.query_started(sid)
        if asked is None or next(reversed(self._stored_at.values()), 0.0) < asked:
            return False
        digests = prompt_chunk_hashes(seq, self.chunk_size)
        digest = chunk_digest(digests, self._first_missing_chunk(seq))
        return self._stored_at.get(digest, 0.0) >= asked

    def _ask_again_if_outdated(self, seq, outdated) -> None:
        """Ask the Store again about a waiting `seq` whose answer `outdated(sid)`
        rejects, also one that armed a load no admission has taken yet."""
        sid, client = str(seq.id), self._lookup_client
        asked = client.query_started(sid)
        if (
            asked is None
            or seq.status != SequenceStatus.WAITING  # its load is queued or out
            or resumes_offload_prefill(seq)
            or self._load_failed_seqs.get(sid) is seq
            or client.is_pending(sid)
            or not outdated(sid)
        ):
            return
        if time.monotonic() - asked > envs.OFFLOAD_LOOKUP_DEFER_S:
            # The clock of a wait for the old answer is not the new query's. A young
            # answer keeps it: a tiny lease must not hold the request for good.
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
        """The base's, once an answer gone out of date was asked for again."""
        self._ask_again_if_outdated(
            seq, lambda sid: self._lease_ran_out(sid) or self._start_moved(seq, sid)
        )
        return super()._lookup_in_flight(seq)

    def _hit_past_hbm(self, seq, sid: str) -> int | None:
        """The end, in tokens, of the run of chunks the Store holds from where HBM's
        ends; 0 if it holds none there, None before the Store answered."""
        presence = self._presence.get(sid)
        if presence is None:
            return None
        first = self._first_missing_chunk(seq)
        end = presence.find(b"\0", first) if first < len(presence) else first
        end = len(presence) if end < 0 else end
        hit = self._loadable_hit(end * self.chunk_size, seq.num_prompt_tokens)
        return hit if hit > first * self.chunk_size else 0

    def _get_num_new_matched_tokens(self, seq) -> tuple[int, bool]:
        answer = super()._get_num_new_matched_tokens(seq)
        if not answer[1]:
            # `seq` may be admitted to compute now, with the Store's answer or
            # before it: a load armed earlier would write the same blocks.
            self._load_specs.pop(str(seq.id), None)
            self._handoff_loads.discard(str(seq.id))
        return answer

    def _answer_from_tier_hit(self, seq, sid: str, hit: int):
        """`hit` counts from chunk 0, the usable one from where HBM's ends."""
        # Remembered until its lease runs out, not for a number of looks: past
        # them a look has no answer, and HBM may lose the prefix just then.
        self._remember_tier_hit(seq, sid, hit)
        usable = self._hit_past_hbm(seq, sid)
        return super()._answer_from_tier_hit(
            seq, sid, hit if usable is None else usable
        )

    def peek_prefix_for_order(self, seq):
        usable = self._hit_past_hbm(seq, str(seq.id))
        return super().peek_prefix_for_order(seq) if usable is None else usable

    def request_finished(self, seq) -> None:
        self._presence.pop(str(seq.id), None)
        super().request_finished(seq)
