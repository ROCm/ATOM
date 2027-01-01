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
from dataclasses import dataclass
from itertools import islice

from atom.kv_transfer.disaggregation.types import SaveOperationId
from atom.kv_transfer.offload.kv_store.keys import chunk_digest
from atom.kv_transfer.offload.kv_store.scheduler import (
    monotonic_clock_id,
    prompt_chunk_hashes,
)
from atom.kv_transfer.offload.metadata import LMCacheReqMeta, SaveSpec
from atom.kv_transfer.offload.mooncake_store import client as store_client
from atom.kv_transfer.offload.mooncake_store.scheduler import (
    MooncakeStoreOffloadScheduler,
    _StoreLookup,
)
from atom.model_engine.block_pool import PinningBlockPool
from atom.model_engine.sequence import SequenceStatus, resumes_offload_prefill
from atom.utils import envs

logger = logging.getLogger("atom")

#: Chunks of one demotion: it holds its blocks until the last of them is stored.
_CHUNKS_PER_SAVE = 128
#: Demotions in flight: past them the rest waits, and the horizon absorbs it.
_MAX_SAVES = 6
#: Between two looks at the cold end: steps allocate little beside the horizon.
_STEPS_PER_LOOK = 4
_LOG_INTERVAL_S = 60.0
#: Stored chunks remembered: more than a rank stores while a request queues.
_STORED_CAP = 1 << 18


@dataclass(eq=False)
class _Demotion:
    """One save of released chunks, in the place of the request in the base's
    records of a save."""

    id: str  # its own, so that several can be in flight
    chunks: list[tuple]  # its entries of `_released`
    sent: float


class _ChunkPresenceLookup(_StoreLookup):
    """`_StoreLookup` that also keeps which chunks every rank has, a byte each. They
    take the place of the SWA tails a lookup found (`_found_windows`): lazy saves
    refuse a model that has any."""

    def _hit_chunks(self, merged, chunks: int, lookup_id: str | None):
        if lookup_id is not None:
            by_chunk = zip(*self._rank_answers(merged, chunks))
            presence = bytes(all(code == 1 for code in codes) for codes in by_chunk)
            self._keep_found_windows(lookup_id, presence)
        return super()._hit_chunks(merged, chunks, lookup_id)

    def chunks_found(self, lookup_id: str) -> bytes | None:
        """The row of `lookup_id`'s last answer, None before it."""
        with self._found_lock:
            return self._found_windows.get(lookup_id)


class LazyMooncakeStoreScheduler(MooncakeStoreOffloadScheduler):
    """The Store scheduler with demotions instead of a request's own saves."""

    LOOKUP_CLASS = _ChunkPresenceLookup

    def __init__(self, config) -> None:
        super().__init__(config)
        reason = self._refusal(config)
        if reason is not None:
            self.close()
            raise ValueError(f"ATOM_STORE_LAZY_SAVE {reason}")
        self._max_pending_saves = min(_MAX_SAVES, self._max_pending_saves or _MAX_SAVES)
        self._horizon = 0
        self._chunk_blocks = self.chunk_size // self.block_size
        # block id -> (chunk digest, block ids, block hashes) of the released chunk
        # it was part of; the block may hold something else by now.
        self._released: dict[int, tuple] = {}
        self._failed_at = 0.0
        self._tick = 0
        # How far allocations had come when all of the horizon was last looked at.
        self._blocks_taken_at_last_look: int | None = None
        self._counts = dict.fromkeys(("demoted", "stale", "failed", "lookups_again"), 0)
        self._next_log = time.monotonic() + _LOG_INTERVAL_S
        # chunk digest -> when its demotion was stored.
        self._stored_at: OrderedDict[bytes, float] = OrderedDict()

    def _refusal(self, config) -> str | None:
        """Why lazy saves cannot run here, or None."""
        if not (self._do_save and self._do_load):
            return f"needs a role that saves and loads, not {self.kv_role!r}"
        if config.pipeline_parallel_size > 1:
            # A reclaimed save would leave its tally in `PPKVAggregator`, and the
            # engine would never look idle again.
            return "does not run with pipeline parallelism"
        if envs.ATOM_STORE_COEVICT_ORPHANS:
            # It removes chunks behind a missing head: here the head is in HBM only.
            return "does not run with ATOM_STORE_COEVICT_ORPHANS"
        if envs.ATOM_SCHED_RETAIN_WAITING_PREFIX:
            return "does not run with ATOM_SCHED_RETAIN_WAITING_PREFIX"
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
        # Why 3/16: `ATOM_STORE_LAZY_SAVE_HORIZON` in docs/environment_variables.md.
        blocks = block_manager.kv.num_usable_blocks
        self._horizon = min(
            envs.ATOM_STORE_LAZY_SAVE_HORIZON or blocks * 3 // 16, blocks
        )
        logger.info(
            "[OFFLOAD-LAZY] horizon %d of %d blocks, at most %d saves in flight",
            self._horizon,
            blocks,
            self._max_pending_saves,
        )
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
        blocks, released = self._block_manager.kv.blocks, self._released
        digests = prompt_chunk_hashes(seq, self.chunk_size)
        for chunk in range(chunks):
            ids = tuple(table[chunk * size : (chunk + 1) * size])
            hashes = tuple([blocks[b].hash for b in ids])
            entry = (chunk_digest(digests, chunk), ids, hashes)
            for b in ids:
                released[b] = entry

    # -- demotion ----------------------------------------------------------------
    def build_connector_meta(self):
        meta = super().build_connector_meta()
        if self._do_save:  # not `build_load_meta`: saves leave with a step's own
            self._tick += 1
            if self._tick % _STEPS_PER_LOOK == 0:
                self._demote(meta)
                self._maybe_log()
        return meta

    def build_drain_meta(self):
        return self.build_load_meta()  # only demotions are saves here

    def _demote(self, meta) -> None:
        pool = self._block_manager.kv
        # Vacant blocks go first, and those being stored come back at the front.
        vacant = pool.num_free - pool.num_reusable_free
        if vacant >= self._horizon:
            # Nothing is left in it, as after a cache reset.
            self._blocks_taken_at_last_look = None
            return
        pinned = sum(map(len, self._save_lease_blocks.values()))
        want = self._horizon - vacant - pinned
        # At least a quarter of the free blocks stay for the requests.
        room = ((pool.num_free + pinned) * 3 // 4 - pinned) // self._chunk_blocks
        if want <= 0 or room <= 0 or not self._may_emit_save():
            return
        blocks_taken = pool.blocks_evicted - vacant
        last = self._blocks_taken_at_last_look
        # A look walks the whole horizon: one per sixteenth of it spent.
        if last is not None and blocks_taken - last < self._horizon // 16:
            return
        self._blocks_taken_at_last_look = blocks_taken
        for chunks, _ in self._pick(pool, want, room):
            # The workers store the last chunk first. A hit needs the least cold one, so
            # it goes last and the Store evicts it last, as in a request's own save.
            chunks.reverse()
            nonce, self._save_nonce = self._save_nonce, self._save_nonce + 1
            demotion = _Demotion(f"lazy-save-{nonce}", chunks, time.monotonic())
            operation = SaveOperationId(demotion.id, nonce)
            block_ids = [b for _, ids, _ in chunks for b in ids]
            pool.pin(block_ids)
            self._save_inflight[demotion.id] = operation
            self._save_previous_owner[operation] = demotion
            self._record_save_source(
                operation, demotion, dict(enumerate(block_ids)), frozenset(block_ids)
            )
            self._track_save_statistics(operation, len(chunks) * self.chunk_size)
            meta.add_request(
                LMCacheReqMeta(
                    req_id=demotion.id,
                    token_ids=[],
                    block_ids=block_ids,
                    save_spec=SaveSpec(skip_leading_tokens=0, can_save=True),
                    save_operation=operation,
                    chunk_hashes=b"".join(digest for digest, _, _ in chunks),
                    dispatched_at=demotion.sent,  # before its lease starts
                    dispatch_clock=monotonic_clock_id(),
                )
            )
            self._counts["demoted"] += len(chunks)

    def _pick(self, pool, want: int, room: int) -> list[tuple[list, set]]:
        """At most `room` noted chunks among the `want` coldest blocks, as saves and
        the blocks each reads. Prompts that part inside a chunk share its first
        blocks, and a save cannot read one twice: such chunks go to different saves,
        or wait for the next round."""
        released, blocks, index = self._released, pool.blocks, pool.index_get
        # A failed save counts until no rank reads its blocks any more.
        max_saves = self._max_pending_saves - len(self._save_operation_blocks)
        saves: list[tuple[list, set]] = []
        for block_id in islice(pool.coldest(), want):
            if room <= 0:
                self._blocks_taken_at_last_look = None  # more is left
                break
            entry = released.get(block_id)
            if entry is None:
                continue
            _, ids, hashes = entry
            # Part of it was never published (-1 says nothing of what it holds now) or
            # was evicted, or another copy is the one a hit finds (the Store refuses a
            # call that names one key twice).
            stale = (
                -1 in hashes
                or index(hashes[-1]) != ids[-1]
                or any(blocks[b].hash != h for b, h in zip(ids, hashes))
            )
            if not stale:
                for chunks, reads in saves:
                    if len(chunks) < _CHUNKS_PER_SAVE and reads.isdisjoint(ids):
                        break
                else:
                    if len(saves) >= max_saves:
                        self._blocks_taken_at_last_look = None  # the rest stays noted
                        if all(len(chunks) == _CHUNKS_PER_SAVE for chunks, _ in saves):
                            break  # also when no save is free
                        continue  # it shares a block with each save that has room
                    chunks, reads = [], set()
                    saves.append((chunks, reads))
                chunks.append(entry)
                reads.update(ids)
                room -= 1
            self._counts["stale"] += stale
            for b in ids:
                if released.get(b) is entry:
                    del released[b]
        return saves

    def _source_group_finished(self, identity) -> None:
        """Nothing yet: a demotion's blocks go back together, in one walk of the free
        blocks. Until then their lease's timer ends a save that never reports."""

    def _store_finished(self, operation, *, succeeded: bool) -> None:
        demotion = self._save_previous_owner.get(operation)
        super()._store_finished(operation, succeeded=succeeded)
        if demotion is None:
            return  # reclaimed before it reported
        now = time.monotonic()
        if succeeded:
            for digest, _, _ in demotion.chunks:
                self._stored_at[digest] = now
                self._stored_at.move_to_end(digest)
            while len(self._stored_at) > _STORED_CAP:
                self._stored_at.popitem(last=False)
            return
        self._counts["failed"] += len(demotion.chunks)
        for entry in demotion.chunks:
            for b in entry[1]:
                self._released.setdefault(b, entry)
        self._blocks_taken_at_last_look = None
        # Demotions one fault fails together lengthen the pause once.
        if demotion.sent >= self._failed_at:
            self._failed_at = now
            self._pause_saves()

    def _maybe_log(self) -> None:
        now = time.monotonic()
        if now < self._next_log:
            return
        self._next_log = now + _LOG_INTERVAL_S
        logger.info(
            "[OFFLOAD-LAZY] chunks demoted=%d stale=%d failed=%d "
            "lookups_again=%d in_flight=%d blocks_evicted=%d",
            *self._counts.values(),
            len(self._save_inflight),
            self._block_manager.kv.blocks_evicted,
        )

    # -- hits ----------------------------------------------------------------------
    def _first_missing_chunk(self, seq) -> int:
        """The chunk in which HBM's run of `seq`'s prompt ends."""
        held = self._block_manager.prefix_hit_blocks(seq)
        return held * self.block_size // self.chunk_size

    def _lease_ran_out(self, sid: str) -> bool:
        at = self._lookup_client.query_started(sid)
        return at is not None and time.monotonic() - at >= store_client.READ_LEASE_S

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
            # answer keeps it: a start that moves at every look must not hold the
            # request for good.
            self._lookup_defer_since.pop(sid, None)
        self._clear_pending_load(sid)
        self._lookup_results.pop(sid, None)
        self._forget_tier_hit(sid)
        self._counts["lookups_again"] += 1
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
        presence = self._lookup_client.backend.chunks_found(sid)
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
        self._lookup_client.backend.take_found_windows(str(seq.id))
        super().request_finished(seq)
