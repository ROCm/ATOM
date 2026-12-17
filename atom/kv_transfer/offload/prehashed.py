# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Prehashed LMCache saves for the in-process offload path.

``ATOM_OFFLOAD_PREHASHED_SAVE``. Without it every save of the in-process
``lmcache_offload`` connector costs O(context) host work, most of it on the TP
workers and all of it repeated per save of the same request:

* the scheduler copies the request's whole computed token prefix into the
  save's ``LMCacheReqMeta.token_ids`` (``list(seq.token_ids[:aligned])``),
  pickles it into the step's connector metadata, and every TP worker unpickles
  it on its forward thread before the step's forward (~2 MiB / 10 ms at 512K
  tokens);
* each worker's save thread then turns it into a tensor (``tokens_to_tensor``)
  and ``LMCacheEngine.store`` re-hashes the WHOLE prefix chunk by chunk
  (``ChunkedTokenDatabase.process_tokens`` slices the tensor and calls
  ``.cpu().tolist()`` per 256-token chunk, ~2000 times at 512K) only to skip
  the masked, already-saved chunks.

That save-thread work holds the GIL in thousands of short slices, so for tens
of milliseconds after every prefill each rank's forward thread waits up to a
switch interval (5 ms) at every GIL hand-off, by a different amount on each
rank: the ranks fall out of step and the leading rank spins in the next
all-reduce. Measured on MiniMax-M3.1 (TP4, 510K context, 2K new tokens): a
28 ms engine gap before the first decode, then ~8 decode steps of 17-30 ms
instead of 6 ms.

With the flag, the scheduler hashes each prompt's LMCache chunk chain once (with
the lookup client's own ``ChunkedTokenDatabase``, so the hashes are exactly the
ones LMCache itself would compute), sends the tier lookup as those hashes
(LMCache's own lookup message), and emits each save as
:class:`~atom.kv_transfer.offload.metadata.PrehashedSave` -- the hashes of the
chunks the save adds. The worker builds the keys with LMCache's
``_make_key_by_hash`` and runs the same allocate / ``batched_from_gpu`` /
``batched_put`` sequence ``LMCacheEngine.store`` runs, for those chunks only.
Keys, chunk boundaries, the producer fence, source-safe reporting and
completion reporting are unchanged, so a later lookup or retrieve (which still
hashes tokens) finds exactly what was stored.

``ATOM_OFFLOAD_ASYNC_TIER_LOOKUP`` (needs the above) also takes the tier lookup
off the scheduler thread. The in-process lookup is a synchronous ZMQ round trip
to every TP worker, whose lookup-server thread builds one key per prompt chunk,
pins every hit chunk and touches them in the cache policy -- tens of
milliseconds at 512K tokens, during which the scheduler dispatches nothing. All
lookups now run on one scheduler-side thread (the ZMQ client is not
thread-safe), and a request whose HBM prefix already leaves fewer than
``OFFLOAD_MIN_LOAD_TOKENS`` uncached -- so no tier answer could be loaded -- is
admitted without waiting, through the scheduler's existing detach path
(``OFFLOAD_SKIP_LOOKUP_ON_HBM_HIT``), which until now only the LMCache MP
client could take. Its lookup is still sent, for the CPU tier's LRU recency;
its answer lowers the request's save floor if the tier holds less than the HBM
prefix (those chunks are stored again), and its pins are released through the
next step's ``lookup_requests_in_step``, like any lookup that did not load.
"""

from __future__ import annotations

import logging
import os
import queue
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext

import torch

from atom.kv_transfer.offload import config as offcfg
from atom.kv_transfer.offload._offload_common import tier_cache_salt
from atom.kv_transfer.offload.metadata import (
    LMCacheReqMeta,
    PrehashedSave,
    SaveSpec,
)
from atom.kv_transfer.offload.tier_index import TierIndex
from atom.utils import envs

logger = logging.getLogger("atom")

# Rebuild the per-request chain table's liveness view every this many inserts.
_PRUNE_EVERY = 64
# `tier_probe`: how long a waiting request's probed tier hit is reused, and the
# prompt chunks all probes together may hash per scheduler step (the chain the
# request's lookup and keys hash anyway, a step's share of it at a time).
_TIER_PROBE_REFRESH_S = 1.0
_TIER_PROBE_HASH_CHUNKS = 1024


def _chunk_list(tokens, start: int, end: int) -> list[int]:
    """`tokens[start:end]` as a list of ints (`array.array` or list input)."""
    chunk = tokens[start:end]
    tolist = getattr(chunk, "tolist", None)
    return tolist() if callable(tolist) else list(chunk)


class PrehashedSaveSchedulerMixin:
    """Scheduler half: one chunk-hash chain per request, reused by lookup and saves.

    Mixed in ahead of a ``ChunkedOffloadSchedulerBase`` subclass whose lookup
    client is LMCache's in-process ``LMCacheLookupClient``. Call
    :meth:`_init_prehashed_save` at the end of ``__init__``.
    """

    def _init_prehashed_save(self) -> None:
        self._prehashed = False
        self._prehash_tdb = None
        self._prehash_verified = False
        # sid -> (weak ref to the sequence, its prompt's chunk-hash chain so far)
        self._prehash_chains: dict[str, tuple[object, list[int]]] = {}
        self._prehash_inserts = 0
        # ATOM_OFFLOAD_ASYNC_TIER_LOOKUP: the one thread every lookup RPC runs
        # on, and the answers of detached lookups for the scheduler thread.
        self._lookup_pool: ThreadPoolExecutor | None = None
        self._detached_answers: queue.SimpleQueue = queue.SimpleQueue()
        # ATOM_PREFILL_ORDER=cached_first: what the tier is known to hold
        # (`tier_probe`), and sid -> (weak ref, start chunk, hit, reuse until).
        self._tier_index: TierIndex | None = None
        self._tier_probes: dict[str, tuple[object, int, int, float]] = {}
        self._tier_probes_prune_at = 4 * _PRUNE_EVERY
        self._tier_probe_hash_left = _TIER_PROBE_HASH_CHUNKS
        if not envs.ATOM_OFFLOAD_PREHASHED_SAVE:
            if envs.ATOM_OFFLOAD_ASYNC_TIER_LOOKUP:
                logger.warning(
                    "ATOM_OFFLOAD_ASYNC_TIER_LOOKUP ignored: it needs "
                    "ATOM_OFFLOAD_PREHASHED_SAVE"
                )
            return
        client = getattr(self, "_lookup_client", None)
        tdb = getattr(client, "token_database", None)
        transport = getattr(client, "transport", None)
        reason = None
        if client is None or tdb is None or transport is None:
            reason = "no in-process LMCache lookup client"
        elif getattr(client, "enable_blending", False):
            reason = "LMCache blending sends tokens, not hashes"
        elif not callable(getattr(tdb, "_hash_tokens", None)) or not callable(
            getattr(tdb, "_get_init_hash", None)
        ):
            reason = "LMCache token database has no chunk hash hooks"
        elif getattr(tdb, "hash_func", None) is hash and os.environ.get(
            "PYTHONHASHSEED", "random"
        ) in ("", "random"):
            # Builtin hash differs per process without a fixed seed, so a key
            # hashed here would not be the one a worker hashes on retrieve.
            reason = "builtin hash without PYTHONHASHSEED"
        if reason is not None:
            logger.warning(
                "ATOM_OFFLOAD_PREHASHED_SAVE ignored: %s; saves ship tokens", reason
            )
            return
        self._prehash_tdb = tdb
        self._prehashed = True
        if envs.ATOM_OFFLOAD_ASYNC_TIER_LOOKUP:
            self._lookup_pool = ThreadPoolExecutor(
                max_workers=1, thread_name_prefix="lmc-tier-lookup"
            )
        logger.info(
            "LMCache offload scheduler: prehashed saves on (chunk=%d), "
            "async tier lookup %s",
            int(self.chunk_size),
            "on" if self._lookup_pool is not None else "off",
        )
        if envs.ATOM_PREFILL_ORDER == "cached_first" and self._do_load:
            self._init_tier_index()

    def _init_tier_index(self) -> None:
        horizon = offcfg.lmcache_tier_horizon_tokens(self._config)
        chunks = (horizon or 0) // int(self.chunk_size)
        if chunks <= 0:
            logger.warning(
                "ATOM_PREFILL_ORDER=cached_first: no CPU tier size estimate for "
                "this model and budget; waiting requests rank by the tier only "
                "after their lookup"
            )
            return
        self._tier_index = TierIndex(chunks)
        logger.info(
            "ATOM_PREFILL_ORDER=cached_first: waiting requests rank by the "
            "tier's known chunks (index of up to %d chunks)",
            chunks,
        )

    # -- the chain ---------------------------------------------------------
    def _prune_prehash_chains(self) -> None:
        live = []
        for sid, (ref, _chain) in self._prehash_chains.items():
            seq = ref()
            if seq is None:
                continue
            probe = self._tier_probes.get(sid)
            if (
                sid in self._save_tracker
                or self._load_lifecycles.get(sid) is seq
                or (probe is not None and probe[0]() is seq)
            ):
                live.append(sid)
        self._prehash_chains = {sid: self._prehash_chains[sid] for sid in live}

    def _prefix_chunk_hashes(self, seq, n_chunks: int) -> list[int] | None:
        """LMCache's hashes of `seq`'s first `n_chunks` chunks, or None.

        Extends the request's cached chain only by the chunks it lacks, so a
        request hashes each prompt chunk once over its lifetime (its lookup
        usually hashes the whole prompt; its saves then only slice). None turns
        the feature off: the first chain is checked against LMCache's own
        ``process_tokens`` and a mismatch must not reach a store. A salted
        (multimodal) prompt's keys carry its ``cache_salt``, which these hashes
        do not: None, and it takes the token path.
        """
        if not self._prehashed or tier_cache_salt(seq):
            return None
        chunk = int(self.chunk_size)
        n_chunks = max(0, int(n_chunks))
        tokens = seq.token_ids
        if n_chunks * chunk > len(tokens):
            raise ValueError(
                f"prehashed save: {n_chunks} chunks exceed {len(tokens)} tokens "
                f"of seq {seq.id}"
            )
        sid = str(seq.id)
        entry = self._prehash_chains.get(sid)
        if entry is None or entry[0]() is not seq:
            chain: list[int] = []
            self._prehash_chains[sid] = (self._weak_seq(seq), chain)
            self._prehash_inserts += 1
            if self._prehash_inserts % _PRUNE_EVERY == 0:
                self._prune_prehash_chains()
                self._prehash_chains.setdefault(sid, (self._weak_seq(seq), chain))
        else:
            chain = entry[1]
        if len(chain) < n_chunks:
            t0 = time.perf_counter()
            self._extend_prehash_chain(chain, tokens, n_chunks)
            self._perf_bump("prehash_us", int((time.perf_counter() - t0) * 1e6))
            self._perf_bump("prehash_chunks", n_chunks)
        if (
            not self._prehash_verified
            and n_chunks > 0
            and not self._verify_prehash_chain(tokens, chain, n_chunks)
        ):
            return None
        return chain

    def _extend_prehash_chain(self, chain: list[int], tokens, n_chunks: int) -> None:
        """Append the chained hashes of `tokens`' chunks `len(chain)` to `n_chunks`."""
        tdb = self._prehash_tdb
        chunk = int(self.chunk_size)
        prev = chain[-1] if chain else tdb._get_init_hash()
        for i in range(len(chain), n_chunks):
            prev = tdb._hash_tokens(
                _chunk_list(tokens, i * chunk, (i + 1) * chunk), prev
            )
            chain.append(prev)

    def _verify_prehash_chain(self, tokens, chain: list[int], n_chunks: int) -> bool:
        """Compare the first chain with LMCache's own hashing, once."""
        chunk = int(self.chunk_size)
        expected = [
            h
            for (_s, _e, h) in self._prehash_tdb.process_tokens(
                _chunk_list(tokens, 0, n_chunks * chunk), make_key=False
            )
        ][:n_chunks]
        if expected != chain[:n_chunks]:
            logger.error(
                "ATOM_OFFLOAD_PREHASHED_SAVE disabled: the scheduler's chunk "
                "hashes do not match LMCache's process_tokens (first %d chunks); "
                "saves ship tokens",
                n_chunks,
            )
            self._prehashed = False
            self._prehash_chains.clear()
            return False
        self._prehash_verified = True
        return True

    # -- tier_probe: the ranking's tier hit, without a lookup ---------------
    def _tier_probe_start(self, num_hbm_tokens: int) -> int:
        """Where a lookup past an HBM hit of `num_hbm_tokens` would start
        (`_tier_lookup_start`): the whole prompt here."""
        return 0

    def tier_probe(self, seq, num_hbm_tokens: int) -> int:
        """The prompt tokens the tier likely holds, by :class:`TierIndex`: the
        end of the run of indexed chunks from where `seq`'s lookup would start,
        0 if none. For `Scheduler._order_waiting` only.

        Sends nothing and pins nothing. Reused for `_TIER_PROBE_REFRESH_S`
        while the start holds; hashes at most `_TIER_PROBE_HASH_CHUNKS` new
        prompt chunks a step across requests, a run cut short by that answering
        what it reached and walking on at the next call.
        """
        index = self._tier_index
        if index is None or not self._prehashed:
            return 0
        chunk = int(self.chunk_size)
        n_chunks = int(seq.num_prompt_tokens) // chunk
        start = min(self._tier_probe_start(num_hbm_tokens) // chunk, n_chunks)
        sid = str(seq.id)
        now = time.monotonic()
        memo = self._tier_probes.get(sid)
        if memo is not None and memo[0]() is seq and memo[1] == start and now < memo[3]:
            return memo[2]
        chain = self._prefix_chunk_hashes(seq, 0)
        if chain is None:  # a salted prompt: its tier keys are not these
            return 0
        pos, complete = start, True
        while pos < n_chunks:
            if pos >= len(chain):
                left = self._tier_probe_hash_left
                if left <= 0:
                    complete = False
                    break
                have = len(chain)
                grow = min(n_chunks, have + min(left, max(pos + 1 - have, 64)))
                chain = self._prefix_chunk_hashes(seq, grow)
                if chain is None:
                    return 0
                self._tier_probe_hash_left = left - (grow - have)
                if pos >= len(chain):
                    continue
            if chain[pos] not in index:
                break
            pos += 1
        hit = pos * chunk if pos > start else 0
        if len(self._tier_probes) >= self._tier_probes_prune_at:
            # Admitted and finished requests are probed no more.
            self._tier_probes = {
                k: v
                for k, v in self._tier_probes.items()
                if v[0]() is not None and now - v[3] < 4 * _TIER_PROBE_REFRESH_S
            }
            self._tier_probes_prune_at = max(
                4 * _PRUNE_EVERY, 2 * len(self._tier_probes)
            )
        self._tier_probes[sid] = (
            self._weak_seq(seq),
            start,
            hit,
            now + _TIER_PROBE_REFRESH_S if complete else now,
        )
        return hit

    # -- lookup: LMCache's own message, built from the cached chain ---------
    def _lookup_rpc(self, hashes: list[int], sid: str) -> int | None:
        """`LMCacheLookupClient.lookup` minus its hashing; None if no rank answered.

        Runs on the scheduler thread, or on the lookup thread under
        ATOM_OFFLOAD_ASYNC_TIER_LOOKUP -- never both, the transport's sockets
        are not thread-safe.
        """
        chunk = int(self.chunk_size)
        client = self._lookup_client
        responses = client.transport.send_and_recv_all(
            [hashes, [chunk] * len(hashes), sid, ""]
        )
        if not responses:
            return None
        results = [int.from_bytes(resp, "big") for resp in responses]
        if len(set(results)) > 1:
            logger.debug(
                "LMCache prehashed lookup %s: hits differ across ranks %s", sid, results
            )
        hit = min(results)
        status = getattr(client, "reqs_status", None)
        if isinstance(status, dict):
            status[sid] = hit
        return hit

    def _tier_lookup(self, seq, sid: str) -> int | None:
        chunk = int(self.chunk_size)
        n_chunks = int(seq.num_prompt_tokens) // chunk
        chain = self._prefix_chunk_hashes(seq, n_chunks)
        if chain is None:
            return super()._tier_lookup(seq, sid)
        start = min(self._tier_lookup_start(seq) // chunk, n_chunks)
        if start == n_chunks:
            # LMCacheLookupClient.lookup: no hashes -> a hit of 0, no RPC.
            return 0
        hashes = chain[start:n_chunks]
        if self._lookup_pool is not None:
            hit = self._lookup_pool.submit(self._lookup_rpc, hashes, sid).result()
        else:
            hit = self._lookup_rpc(hashes, sid)
        if hit is not None and self._tier_index is not None:
            self._tier_index.observe_lookup(hashes, int(hit) // chunk)
            self._tier_probes.pop(sid, None)
        # LMCacheLookupClient answers 0, not None, when the transport failed.
        # The tier's contiguous run from `start` counts from the prompt's head;
        # none at all is no hit.
        return start * chunk + hit if hit else 0

    # -- detached lookups (ATOM_OFFLOAD_ASYNC_TIER_LOOKUP) -------------------
    def can_detach_lookup(self, seq, num_hbm_tokens: int) -> bool:
        if self._lookup_pool is None or not self._prehashed:
            return super().can_detach_lookup(seq, num_hbm_tokens)
        if not self._load_ruled_out(seq, num_hbm_tokens):
            return False
        sid = str(seq.id)
        if (
            sid in self._load_specs
            or sid in self._lookup_results
            or sid in self._active_load_operations
        ):
            return False
        return self._lookup_len(seq) > 0

    def detach_lookup(self, seq, num_hbm_tokens: int) -> bool:
        """Admit `seq` now; its lookup runs on the lookup thread.

        The save floor starts at the HBM prefix, as the base detach does, and
        `_drain_detached_answers` lowers it if the tier holds less.
        """
        if self._lookup_pool is None or not self._prehashed:
            return super().detach_lookup(seq, num_hbm_tokens)
        if not self.can_detach_lookup(seq, num_hbm_tokens):
            return False
        chunk = int(self.chunk_size)
        n_chunks = int(seq.num_prompt_tokens) // chunk
        chain = self._prefix_chunk_hashes(seq, n_chunks)
        if chain is None:
            return False
        sid = str(seq.id)
        self._lookup_defer_since.pop(sid, None)
        self._forget_tier_hit(sid)
        floor = self._chunk_floor(max(0, int(num_hbm_tokens)))
        if floor > 0:
            self._hit_save_floors[sid] = floor
        if n_chunks > 0:
            self._lookup_pool.submit(
                self._detached_lookup_job, chain[:n_chunks], sid, self._weak_seq(seq)
            )
        self._perf_bump("lookup_detached")
        return True

    def _detached_lookup_job(self, hashes: list[int], sid: str, ref) -> None:
        try:
            hit = self._lookup_rpc(hashes, sid)
        except Exception:  # a lost answer only costs recency
            logger.warning("LMCache detached lookup %s failed", sid, exc_info=True)
            hit = None
        self._detached_answers.put((sid, ref, hit))

    def _drain_detached_answers(self) -> None:
        """Apply detached lookups' answers on the scheduler thread.

        Every answered lookup pinned its hit on the workers, so its id joins
        this step's `lookup_requests_in_step`, whose dispatch unpins it. A
        tier holding less than the request's save floor lowers the floor (the
        missing chunks are stored again); no answer lowers it to 0.
        """
        while True:
            try:
                sid, ref, hit = self._detached_answers.get_nowait()
            except queue.Empty:
                return
            if sid not in self._lookup_in_step:
                self._lookup_in_step.append(sid)
            seq = ref()
            if seq is None:
                continue
            floor = 0 if hit is None else self._chunk_floor(max(0, int(hit)))
            if self._lower_save_floor(sid, seq, floor):
                self._perf_bump("detached_floor_lowered")

    def build_connector_meta(self):
        if self._lookup_pool is not None:
            self._drain_detached_answers()
        self._tier_probe_hash_left = _TIER_PROBE_HASH_CHUNKS
        return super().build_connector_meta()

    # -- save: ship the new chunks' hashes ---------------------------------
    def _build_save_request(
        self,
        seq,
        saved: int,
        aligned: int,
        operation,
        block_ids: list[int],
        is_last_prefill: bool,
    ) -> LMCacheReqMeta | None:
        chunk = int(self.chunk_size)
        chain = None
        if saved % chunk == 0 and aligned % chunk == 0:
            try:
                chain = self._prefix_chunk_hashes(seq, aligned // chunk)
            except Exception:  # the token path still works
                logger.warning(
                    "LMCache prehashed save of %s fell back to tokens",
                    seq.id,
                    exc_info=True,
                )
        if chain is None:
            return super()._build_save_request(
                seq, saved, aligned, operation, block_ids, is_last_prefill
            )
        self._perf_bump("prehashed_saves")
        return self._request_meta_type(
            req_id=seq.id,
            token_ids=[],
            block_ids=block_ids,
            save_spec=SaveSpec(skip_leading_tokens=saved, can_save=True),
            is_last_prefill=is_last_prefill,
            save_operation=operation,
            prehashed_save=PrehashedSave(
                start=int(saved),
                hashes=tuple(chain[saved // chunk : aligned // chunk]),
            ),
        )


def _tier_scan_steps(engine) -> int:
    """Entries the CPU tier's victim searches examined so far (the ATOM
    policies count them, `cache_policy.SLRUCachePolicy.scan_steps`); 0 for a
    policy that does not count."""
    storage_manager = getattr(engine, "storage_manager", None)
    backends = getattr(storage_manager, "storage_backends", None) or {}
    return sum(
        int(getattr(getattr(backend, "cache_policy", None), "scan_steps", 0) or 0)
        for backend in backends.values()
    )


def _make_coldest(backend, key) -> None:
    """Put a CPU-tier chunk first in its backend's eviction order."""
    coldest = getattr(backend.cache_policy, "make_coldest", None)
    if coldest is not None:
        coldest(key)
    elif isinstance(backend.hot_cache, OrderedDict):
        # LMCache's LRU evicts in the mapping's order.
        backend.hot_cache.move_to_end(key, last=False)


def _log_pin_release_failure(future) -> None:
    """A pin release the save thread ran (`_unpin_unloaded_lookup`) raised:
    its chunks stay pinned, so say so instead of losing it in the future."""
    if future.cancelled():
        return
    exc = future.exception()
    if exc is not None:
        logger.warning("LMCache offload: releasing lookup pins failed", exc_info=exc)


def _make_recent(backend, key) -> None:
    """Count a CPU-tier chunk as hit, as a retrieve does."""
    backend.cache_policy.update_on_hit(key, backend.hot_cache)


class PrehashedSaveWorkerMixin:
    """Worker half: store a :class:`PrehashedSave` without its tokens.

    Mixed in ahead of ``DenseOffloadConnector`` (or a subclass). A request
    without ``prehashed_save`` takes the parent's token path unchanged.
    """

    def start_load_kv(self, metadata) -> None:
        cold = getattr(metadata, "tier_cold_chunks", None)
        if cold:
            if self._tier_ops_off_dispatch():
                # Submitted ahead of this step's demotions (below, in
                # `super().start_load_kv`): the save thread runs them in that
                # order (one save worker, the default; with more, a demotion of
                # the same chunk may store first, which costs room only).
                self._save_executor.submit(
                    self._tier_backends_do, list(cold), _make_coldest
                )
            else:
                self._tier_backends_do(cold, _make_coldest)
        super().start_load_kv(metadata)

    def _tier_ops_off_dispatch(self) -> bool:
        """`ATOM_OFFLOAD_TIER_OPS_OFF_DISPATCH`, read once per worker.

        `start_load_kv` runs on the worker's RPC thread right before the
        step's forward. `_tier_backends_do` and LMCache's `lookup_unpin` take
        LMCache's CPU-tier lock, which this rank's save thread holds while it
        evicts for a store and its load and lookup-server threads take too: a
        rank whose tier is busy starts its forward late, and the other ranks
        wait for it in the step's first collective.
        """
        flag = getattr(self, "_tier_ops_off_dispatch_flag", None)
        if flag is None:
            flag = bool(envs.ATOM_OFFLOAD_TIER_OPS_OFF_DISPATCH)
            self._tier_ops_off_dispatch_flag = flag
        return flag

    def _unpin_unloaded_lookup(self, lookup_id) -> None:
        """Under `ATOM_OFFLOAD_TIER_OPS_OFF_DISPATCH`: take the lookup's pin
        record off LMCache's engine here, which needs no lock, and release
        its pins on the save thread, ahead of this step's demotions.

        The record goes now, not later: a lookup id holds one record, which
        the next lookup of that id replaces (releasing the old one first), so
        a release by id on another thread could release the next lookup's
        pins instead. Pins are counted (`MemoryObj.pin_count`), so releasing
        this record's after a later lookup pinned the same chunk leaves that
        pin in place. A lookup without a record goes to LMCache's own call,
        which then takes no lock either.
        """
        if not self._tier_ops_off_dispatch():
            super()._unpin_unloaded_lookup(lookup_id)
            return
        engine = getattr(self, "_engine", None)
        pins = getattr(engine, "lookup_pins", None)
        record = pins.pop(str(lookup_id), None) if pins is not None else None
        if not record:
            super()._unpin_unloaded_lookup(lookup_id)
            return
        future = self._save_executor.submit(self._release_pin_record, record)
        future.add_done_callback(_log_pin_release_failure)

    def _release_pin_record(self, record) -> None:
        """Release one lookup's pins, as LMCache's `lookup_unpin` does."""
        storage_manager = self._engine.storage_manager
        for location, keys in record.items():
            storage_manager.batched_unpin(keys, [location])

    def _tier_backends_do(self, hashes, op) -> None:
        """Apply `op(backend, key)` to the CPU tier's entries for `hashes`,
        under the backend's cache lock, as LMCache calls its cache policy.

        For a lazy exclusive tier (`ATOM_OFFLOAD_LAZY_EXCLUSIVE`) or a
        duplicate-first one (`ATOM_OFFLOAD_LAZY_DUP_FIRST`): the scheduler
        names chunks HBM holds, whose tier copies go to the front of the
        eviction order, and a demotion finding a chunk still held makes it
        recent again. Best effort: a copy left where it was costs only room.
        """
        try:
            engine = self._engine
            make_key = engine.token_database._make_key_by_hash
            keys = [make_key(int(h)) for h in hashes]
            for backend in engine.storage_manager.storage_backends.values():
                hot = getattr(backend, "hot_cache", None)
                lock = getattr(backend, "cpu_lock", None)
                if hot is None or lock is None:
                    continue
                with lock:
                    for key in keys:
                        if key in hot:
                            op(backend, key)
        except Exception:
            if not getattr(self, "_tier_order_failure_logged", False):
                logger.warning(
                    "LMCache lazy exclusive: reordering CPU-tier chunks failed",
                    exc_info=True,
                )
                self._tier_order_failure_logged = True

    def _do_save_req(self, req: LMCacheReqMeta, *, producer_event=None) -> None:
        prehashed = getattr(req, "prehashed_save", None)
        if prehashed is None:
            return super()._do_save_req(req, producer_event=producer_event)
        return self._do_prehashed_save(req, prehashed, producer_event)

    @torch.inference_mode()
    def _do_prehashed_save(
        self, req: LMCacheReqMeta, prehashed: PrehashedSave, producer_event
    ) -> None:
        """``LMCacheEngine.store`` for the chunks ``prehashed`` names.

        The same steps in the same order as ``store``'s non-layerwise path --
        its early exits, a prefix-contiguous allocation that stops at the first
        refusal, ``batched_from_gpu`` with the store kwargs this connector
        passes on the token path, then ``batched_put`` -- with the keys built
        from the shipped hashes instead of from re-hashing the prefix, and
        under ``torch.inference_mode`` as ``store`` is (the KV pool and
        LMCache's buffers may be inference tensors). KV events and LMCache's
        store statistics are not produced.

        ``must_store_all`` (a lazy demotion): chunks the tier already holds are
        skipped, and a refused allocation or an engine that stores nothing
        reports a failure instead of ``store``'s shorter success.
        """
        chunk = int(self.chunk_size)
        start = int(prehashed.start)
        hashes = prehashed.hashes
        if start % chunk != 0:
            raise ValueError(
                f"prehashed save of {req.req_id} starts off a chunk boundary: "
                f"{start} % {chunk}"
            )
        if not hashes:
            self._record_store_terminal(req, True)
            return
        t0 = time.perf_counter()
        synchronize = getattr(producer_event, "synchronize", None)
        if synchronize is not None:
            synchronize()
        t_fenced = time.perf_counter()
        engine = self._engine
        profile = self._profile_enabled()
        scan0 = _tier_scan_steps(engine) if profile else 0
        must_store_all = prehashed.must_store_all
        is_passive = getattr(engine, "_is_passive", None)
        if (
            not engine.is_healthy()
            or (callable(is_passive) and is_passive())
            or engine.is_frozen()
        ):
            # `store` returns without storing in all three cases, and the token
            # path then reports the save as done.
            self._record_store_terminal(req, not must_store_all)
            return
        token_database = engine.token_database
        storage_manager = engine.storage_manager
        shapes = engine.metadata.get_shapes(chunk)
        dtypes = engine.metadata.get_dtypes()
        busy_loop = engine.config.get_extra_config_value("force_store_wait", False)
        keys, memory_objs, starts, ends = [], [], [], []
        held = []  # chunks the tier holds already: HBM is evicting its copy
        refused = False
        for index, chunk_hash in enumerate(hashes):
            key = token_database._make_key_by_hash(int(chunk_hash))
            if must_store_all and storage_manager.contains(key) is not None:
                held.append(chunk_hash)
                continue
            memory_obj = storage_manager.allocate(
                shapes, dtypes, busy_loop=busy_loop, fmt=engine.fmt
            )
            if memory_obj is None:
                refused = True
                logger.warning(
                    "LMCache offload: CPU tier under pressure, storing %d of %d "
                    "chunks of req=%s%s",
                    len(memory_objs),
                    len(hashes),
                    req.req_id,
                    " (reported failed)" if must_store_all else "",
                )
                break
            chunk_start = start + index * chunk
            keys.append(key)
            memory_objs.append(memory_obj)
            starts.append(chunk_start)
            ends.append(chunk_start + chunk)
        t_allocated = time.perf_counter()
        if memory_objs:
            self._reset_gpu_connector_transfer_stats()
            gpu_connector = engine.gpu_connector
            track_source = getattr(gpu_connector, "track_save_source", None)
            source_context = (
                track_source(req.save_operation)
                if getattr(self, "_early_release", False) and callable(track_source)
                else nullcontext()
            )
            kwargs = {"block_ids": req.block_ids, "req_id": str(req.req_id)}
            if producer_event is not None:
                kwargs["producer_event"] = producer_event
            try:
                with source_context:
                    gpu_connector.batched_from_gpu(memory_objs, starts, ends, **kwargs)
            except BaseException:
                # Not put, so nothing else drops the allocation's reference.
                for memory_obj in memory_objs:
                    try:
                        memory_obj.ref_count_down()
                    except Exception:  # noqa: BLE001, S110  # best-effort cleanup
                        pass
                raise
            storage_manager.batched_put(
                keys, memory_objs, transfer_spec=None, location=engine.store_location
            )
        if profile:
            stats = self._last_gpu_connector_transfer_stats()
            # fence_ms: the wait for the producing step's kernels; alloc_ms: the
            # tier's allocations, evictions included, under its CPU lock;
            # evict_scan: the entries the tier's victim searches examined.
            logger.info(
                "[OFFLOAD-SAVE-PROF] rank=%s req=%s prehashed start=%d chunks=%d "
                "stored=%d total_bytes=%d producer_fenced=%d pack_ms=%.2f "
                "copy_ms=%.2f sync_ms=%.2f fence_ms=%.2f alloc_ms=%.2f "
                "evict_scan=%d total_ms=%.2f",
                getattr(self, "_rank", "?"),
                req.req_id,
                start,
                len(hashes),
                len(memory_objs),
                int(stats.get("total_bytes", 0)),
                int(stats.get("producer_fenced", 0)),
                float(stats.get("pack_ms", 0.0)),
                float(stats.get("copy_ms", 0.0)),
                float(stats.get("sync_ms", 0.0)),
                (t_fenced - t0) * 1000,
                (t_allocated - t_fenced) * 1000,
                _tier_scan_steps(engine) - scan0,
                (time.perf_counter() - t0) * 1000,
            )
        if held and (
            envs.ATOM_OFFLOAD_LAZY_EXCLUSIVE or envs.ATOM_OFFLOAD_LAZY_DUP_FIRST
        ):
            # HBM is evicting its copy: the tier's is the only one now.
            self._tier_backends_do(held, _make_recent)
        self._record_store_terminal(req, not (refused and must_store_all))


__all__ = ["PrehashedSaveSchedulerMixin", "PrehashedSaveWorkerMixin"]
