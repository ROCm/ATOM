# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The Mooncake Store offload of a dense model whose sliding-window layers keep
their KV in the SWA window pool (`model_engine/swa_window_pool.py`).

With the window pool the HBM holds two pools: the full-attention layers', addressed
by scheduler block id, and the window pool's, addressed by window page. The Store
therefore holds two kinds of objects per rank:

* the chunks of a prompt, as without the pool but with the full-attention layers'
  bytes only (a chunk is a fraction of what it was): the `DenseKVByteCodec` over
  those layers, under the same keys, in a namespace of their own (the codec id
  `dense-swa-window-v1` that the layout registry reports for an engine that runs
  the pool; see `mooncake_store.config.store_worker_class` for where the engine
  switches to these classes);
* the *window* of a prompt: the pages of the window pool behind the last full chunk
  boundary of its prompt, the only part of the sliding layers' KV a request that
  resumes at that boundary reads. A window is `ceil(pages / pages_per_object)`
  objects of a second `DenseKVByteCodec` that addresses window pages, in the
  Mooncake group of the chunk at the boundary: the master evicts a group whole,
  by the lease its members share, so the window lives and dies with that chunk
  and every lookup that keeps the chunk keeps the window.

A host hit is usable only at a boundary that has a window in the Store, so the
scheduler caps every hit at the rightmost such boundary (`_window_hit_cap`, through
the hook `ChunkedOffloadSchedulerBase.install_hit_cap_hook`). The load then restores
the chunks `[hbm, boundary)` into their blocks and the window into pages the
scheduler reserved for it (`SwaWindowManager.reserve_for_load`).

Saves: the scheduler pins the window's pages (`SwaWindowManager.hold_window`) when
it emits the save that reaches the prompt's last full chunk, the workers pack and
put the window after that save's chunks, and report on `WINDOW_SAVE_CHANNEL`; once
every rank has reported, the scheduler releases the pin and adds the boundary to its
index of windows. Nothing here reads an environment variable: the switch is the
window pool itself, on where `swa_pool_refusal` allows it.
"""

from __future__ import annotations

import dataclasses
import logging
import time
from collections import Counter, OrderedDict
from typing import Any

import torch

from atom.kv_transfer.disaggregation.types import ConnectorCompletion
from atom.kv_transfer.offload import atom_lmcache_staging
from atom.kv_transfer.offload.kv_store.client import CallRefused
from atom.kv_transfer.offload.kv_store.keys import DIGEST_BYTES, rank_key_prefix
from atom.kv_transfer.offload.kv_store.scheduler import prompt_chunk_hashes
from atom.kv_transfer.offload.metadata import LMCacheReqMeta
from atom.kv_transfer.offload.mooncake_store import client as store_client
from atom.kv_transfer.offload.mooncake_store.keys import chunk_group_id
from atom.kv_transfer.offload.mooncake_store.scheduler import (
    MooncakeStoreOffloadScheduler,
)
from atom.kv_transfer.offload.mooncake_store.worker import (
    MooncakeStoreOffloadConnector,
)
from atom.model_engine.swa_window_pool import (
    MIN_SWA_PAGES,
    SwaPoolExhausted,
    SwaWindowManager,
    swa_pool_pages,
)

logger = logging.getLogger("atom")

#: One report per save that carried a window (the operation id is the save's), from every rank.
WINDOW_SAVE_CHANNEL = "dense.swa_window.saved"

#: One report per load that carried a window, from every rank (the operation id is the request's; the TP aggregator completes a key only when
#: every rank has reported it). `succeeded=False`: this rank's get found the window's objects missing or of another size, so the window is
#: gone. `True` for every other outcome, which says nothing about the window: it was restored, or no restore was tried, or the load failed
#: for the chunks, for lack of pages, or because the Store refused calls.
WINDOW_LOAD_CHANNEL = "dense.swa_window.loaded"

#: Windows the scheduler remembers, least recently used first. The Store evicts on
#: its own: an entry it no longer serves costs one failed load, then is forgotten.
_WINDOW_INDEX_MAX = 200_000

#: Finished window loads whose digest the scheduler keeps for a late window-gone report.
_WINDOW_LOAD_DONE_MAX = 1024

#: Seconds between two `[OFFLOAD-WINDOW]` summaries.
_STATS_INTERVAL_S = 30.0


@dataclasses.dataclass(frozen=True)
class WindowSaveSpec:
    """The window a save carries: the pages before `boundary_tokens`, pinned by the scheduler until every rank reports."""

    digest: bytes  # the chunk digest at the boundary: it names the window
    boundary_tokens: int
    pages: tuple[int, ...]  # window pages of blocks [k - len, k), in window order


@dataclasses.dataclass(frozen=True)
class WindowLoadSpec:
    """The window a load restores into the pages the scheduler reserved for it."""

    digest: bytes
    boundary_tokens: int
    # In window order; the scratch page (0) where the request already holds the block's page and the object's part for it is skipped.
    # Empty: no window could be arranged, so the load must fail.
    pages: tuple[int, ...]


@dataclasses.dataclass
class WindowReqMeta(LMCacheReqMeta):
    window_save: WindowSaveSpec | None = None
    window_load: WindowLoadSpec | None = None


def _with_window(req: LMCacheReqMeta, **window) -> WindowReqMeta:
    values = {f.name: getattr(req, f.name) for f in dataclasses.fields(LMCacheReqMeta)}
    return WindowReqMeta(**values, **window)


def window_keys(
    namespace: str, rank: int, world: int, digest: bytes, parts: int
) -> list[str]:
    """One rank's keys of the objects of the window named `digest`; none is a chunk key."""
    prefix = rank_key_prefix(namespace, rank, world)
    return [f"{prefix}swa-{bytes(digest).hex()}/{part:02d}" for part in range(parts)]


def window_group(namespace: str, digest: bytes) -> str:
    """The Mooncake group of the window named `digest`: that of the chunk it names, whose digest is the same."""
    return chunk_group_id(namespace, digest)


def window_objects(pages, per_object: int) -> list[list[int]]:
    """`pages` cut into the objects of a window: `per_object` pages each, the last one what is left."""
    return [list(pages[i : i + per_object]) for i in range(0, len(pages), per_object)]


# ======================================================================================================================================
# worker
# ======================================================================================================================================
class MooncakeStoreWindowConnector(MooncakeStoreOffloadConnector):
    """The Store's worker connector of an engine with the window pool: the chunks of the full-attention pool, and the windows."""

    def __init__(self, config: Any) -> None:
        super().__init__(config)
        self._window_codec = None
        self._window_pages_per_object = 0
        self._window_stats: Counter = Counter()
        self._next_window_log_at = 0.0
        # The serial `_do_save_req` or the pipelined one, whichever the base chose.
        chunks = self._do_save_req

        def save_then_window(req, *, producer_event=None):
            try:
                chunks(req, producer_event=producer_event)
            finally:
                spec = getattr(req, "window_save", None)
                if spec is not None and not getattr(req, "_window_reported", False):
                    self._save_window(req, spec, producer_event)

        self._do_save_req = save_then_window

    # -- registration ------------------------------------------------------------------------------------------------------------------
    def _build_codec(
        self, kv_caches: Any, transfer_tensors: Any, num_blocks: int | None
    ) -> Any:
        window = {
            name: tensor
            for name, tensor in kv_caches.items()
            if getattr(tensor, "window_pool", False)
        }
        if not window:  # this engine runs one pool: the plain connector
            return super()._build_codec(kv_caches, transfer_tensors, num_blocks)
        pages = swa_pool_pages(self._config)
        full = {name: kv_caches[name] for name in kv_caches if name not in window}
        if not full or pages < MIN_SWA_PAGES:
            raise RuntimeError(
                "the window pool and the Mooncake Store offload are both on, but the KV tensors do not split into the two pools: "
                f"{len(full)} full-attention layers, {len(window)} window layers, {pages} window pages"
            )
        from atom.kv_transfer.offload.dense.kv_byte_codec import DenseKVByteCodec

        self._window_codec = DenseKVByteCodec(window, num_blocks=pages)
        return super()._build_codec(full, transfer_tensors, num_blocks)

    def register_kv_caches(
        self, kv_caches: dict, transfer_tensors=None, num_blocks: int | None = None
    ) -> None:
        super().register_kv_caches(kv_caches, transfer_tensors, num_blocks)
        if self._window_codec is None:
            return
        page_bytes = self._window_codec.bytes_per_block
        per_object = self._chunk_bytes // page_bytes
        if per_object < 1:
            raise RuntimeError(
                f"a window page of {page_bytes} bytes does not fit a transfer slot of {self._chunk_bytes} bytes"
            )
        self._window_pages_per_object = per_object
        self._next_window_log_at = time.monotonic() + _STATS_INTERVAL_S
        if self._rank == 0:
            logger.info(
                "SWA window pool on together with the %s: chunks of %d bytes (%d full-attention segments), "
                "window objects of up to %d pages = %d bytes (%d window segments, a pool of %d pages)",
                self.LABEL,
                self._chunk_bytes,
                len(self._codec._segments),
                per_object,
                per_object * page_bytes,
                len(self._window_codec._segments),
                self._window_codec.num_blocks,
            )

    # -- the window codec ----------------------------------------------------------------------------------------------------------------
    def _pack_window(self, stage: torch.Tensor, objects: list[list[int]]) -> None:
        """The objects' pages into `stage`, object after object, on this thread's copy stream."""
        codec, stream = self._window_codec, self._in_place_stream()
        owner = codec.prepare_block_id_groups(
            [objects], device=codec.device, stream=stream
        )
        codec.gpu_to_chunk_major_device_buffer_prepared(stage, owner, 0, stream=stream)

    def _unpack_window(self, stage: torch.Tensor, objects: list[list[int]]) -> None:
        """`stage` into the objects' pages; the scratch page takes the parts the request has pages for already."""
        codec, stream = self._window_codec, self._in_place_stream()
        owner = codec.prepare_block_id_groups(
            [objects],
            device=codec.device,
            stream=stream,
            scratch_block=SwaWindowManager.NULL_PAGE,
        )
        codec.chunk_major_device_buffer_to_gpu_prepared(stage, owner, 0, stream=stream)

    def _window_stage(self, nbytes: int, stream: torch.cuda.Stream) -> torch.Tensor:
        with torch.cuda.stream(stream):
            return torch.empty(
                nbytes, dtype=torch.uint8, device=self._window_codec.device
            )

    # -- save ----------------------------------------------------------------------------------------------------------------------------
    def _save_window(self, req: WindowReqMeta, spec: WindowSaveSpec, producer_event):
        ok = False
        try:
            ok = self._put_window(req, spec, producer_event)
        except (
            Exception
        ):  # reported as a failed window: the chunks have their own terminal
            logger.exception("%s: a window save failed, req=%s", self.LABEL, req.req_id)
        self._report_window_save(req, ok)

    def _report_window_save(self, req: WindowReqMeta, ok: bool) -> None:
        """The one report of a save that carried a window; the scheduler releases the pin on it."""
        req._window_reported = True
        self._window_stats["saved" if ok else "save_failed"] += 1
        with self._lock:
            self._connector_completions.add(
                ConnectorCompletion(WINDOW_SAVE_CHANNEL, req.save_operation, ok)
            )
        self._log_window_stats()

    def _record_save_failure(self, req, *, source_quiescent=False) -> None:
        super()._record_save_failure(req, source_quiescent=source_quiescent)
        # A save that failed before its chunks ran (or that gave up on them) still owes the scheduler its pin's release.
        if getattr(req, "window_save", None) is not None and not getattr(
            req, "_window_reported", False
        ):
            self._report_window_save(req, False)

    def _put_window(
        self, req: WindowReqMeta, spec: WindowSaveSpec, producer_event
    ) -> bool:
        pool, client, _ = self._registered()
        page_bytes = self._window_codec.bytes_per_block
        objects = window_objects(spec.pages, self._window_pages_per_object)
        keys = window_keys(
            self._namespace, self._rank, self._world, spec.digest, len(objects)
        )
        group = window_group(self._namespace, spec.digest)
        deadline = self._source_read_deadline(req)
        stream = self._in_place_stream()
        if producer_event is not None:
            stream.wait_event(producer_event)
        t0 = time.perf_counter()
        step = max(1, pool.window("save", self.save_workers))
        for lo in range(0, len(objects), step):
            part = objects[lo : lo + step]
            if deadline is not None and time.monotonic() >= deadline:
                self._window_stats["past_deadline"] += 1
                self._warn_rate_limited(
                    "window:deadline",
                    "%s: a window save is past the source read deadline, req=%s",
                    self.LABEL,
                    req.req_id,
                )
                return False
            sizes = [len(obj) * page_bytes for obj in part]
            slots = pool.acquire("save", len(part))
            try:
                stage = self._window_stage(sum(sizes), stream)
                self._pack_window(stage, part)
                with torch.cuda.stream(stream):
                    offset = 0
                    for slot, size in zip(slots, sizes, strict=True):
                        slot.tensor[:size].copy_(
                            stage[offset : offset + size], non_blocking=True
                        )
                        offset += size
                atom_lmcache_staging.fence_submitted_work(stream)
            except BaseException:
                self._release_once_device_idle(pool, slots)
                raise
            clock = store_client.CallClock()
            try:
                codes = client.put(
                    keys[lo : lo + len(part)],
                    [slot.ptr for slot in slots],
                    sizes,
                    group_ids=[group] * len(part),
                )
            except CallRefused:
                pool.release(slots)
                return False
            except Exception as exc:  # noqa: BLE001
                pool.quarantine(slots, reason="a window put raised")
                self._distrust_store(f"a window put raised {exc!r}")
                return False
            problem = self._settle_put(pool, slots, (codes, clock.seconds()))
            if problem is not None:
                self._warn_rate_limited(
                    "window:put",
                    "%s: a window put failed (%s), req=%s",
                    self.LABEL,
                    problem,
                    req.req_id,
                )
                return False
            self._window_stats["put_bytes"] += sum(sizes)
        if self._profile_enabled():
            logger.info(
                "[OFFLOAD-WINDOW-PROF] save rank=%s req=%s boundary=%d objects=%d bytes=%d total_ms=%.1f",
                self._rank,
                req.req_id,
                spec.boundary_tokens,
                len(objects),
                len(spec.pages) * page_bytes,
                (time.perf_counter() - t0) * 1000,
            )
        return True

    # -- load ----------------------------------------------------------------------------------------------------------------------------
    def _report_load_terminal(self, req: LMCacheReqMeta, ok: bool) -> None:
        spec = getattr(req, "window_load", None)
        if ok and spec is not None:
            try:
                ok = self._get_window(req, spec)
            except Exception:  # the load fails and the request prefills instead
                logger.exception(
                    "%s: a window load failed, req=%s", self.LABEL, req.req_id
                )
                ok = False
            self._window_stats["loaded" if ok else "load_failed"] += 1
            self._log_window_stats()
        if spec is not None:
            self._report_window_load(req)
        super()._report_load_terminal(req, ok)

    def _report_window_load(self, req: WindowReqMeta) -> None:
        """The one report of a load that carried a window: tells the scheduler whether the Store still serves it."""
        gone = bool(getattr(req, "_window_gone", False))
        with self._lock:
            self._connector_completions.add(
                ConnectorCompletion(WINDOW_LOAD_CHANNEL, req.req_id, not gone)
            )

    def _get_window(self, req: WindowReqMeta, spec: WindowLoadSpec) -> bool:
        if not spec.pages:
            self._warn_rate_limited(
                "window:no_pages",
                "%s: no window to restore (it is gone from the index or the pool has no pages), req=%s; it is prefilled instead",
                self.LABEL,
                req.req_id,
            )
            return False
        pool, client, _ = self._registered()
        page_bytes = self._window_codec.bytes_per_block
        objects = window_objects(spec.pages, self._window_pages_per_object)
        keys = window_keys(
            self._namespace, self._rank, self._world, spec.digest, len(objects)
        )
        # An object whose pages the request holds already (the hit it claimed) is not read.
        needed = [i for i, obj in enumerate(objects) if any(obj)]
        stream = self._in_place_stream()
        step = max(1, pool.window("load", self.load_workers))
        t0 = time.perf_counter()
        for lo in range(0, len(needed), step):
            idx = needed[lo : lo + step]
            refusal = self._load_refusal(client)
            if refusal is not None:
                self._warn_rate_limited(
                    "window:refused",
                    "%s: a window load is refused (%s), req=%s",
                    self.LABEL,
                    refusal,
                    req.req_id,
                )
                return False
            sizes = [len(objects[i]) * page_bytes for i in idx]
            slots = pool.acquire("load", len(idx))
            clock = store_client.CallClock()
            try:
                codes = client.get(
                    [keys[i] for i in idx], [slot.ptr for slot in slots], sizes
                )
            except CallRefused:
                pool.release(slots)
                return False
            except Exception:
                pool.quarantine(slots, reason="a window get raised")
                raise
            bad = [
                code for code, size in zip(codes, sizes, strict=True) if code != size
            ]
            if bad:
                self._settle(pool, slots, codes, clock.seconds())
                self._warn_rate_limited(
                    "window:get",
                    "%s: a window get failed (%s), req=%s; it is prefilled instead",
                    self.LABEL,
                    store_client.describe(bad[0]) if bad[0] < 0 else f"{bad[0]} bytes",
                    req.req_id,
                )
                req._window_gone = (
                    True  # reported with the load's terminal (`_report_window_load`)
                )
                return False
            try:
                stage = self._window_stage(sum(sizes), stream)
                with torch.cuda.stream(stream):
                    offset = 0
                    for slot, size in zip(slots, sizes, strict=True):
                        stage[offset : offset + size].copy_(
                            slot.tensor[:size], non_blocking=True
                        )
                        offset += size
                self._unpack_window(stage, [objects[i] for i in idx])
                atom_lmcache_staging.fence_submitted_work(stream)
            except BaseException:
                self._release_once_device_idle(pool, slots)
                raise
            pool.release(slots)
            self._window_stats["get_bytes"] += sum(sizes)
        # As after a chunk load's last get: a mark placed while a get ran may mean it read what a given-up put wrote.
        if self._load_refusal(client) is not None:
            return False
        if self._profile_enabled():
            logger.info(
                "[OFFLOAD-WINDOW-PROF] load rank=%s req=%s boundary=%d objects=%d/%d total_ms=%.1f",
                self._rank,
                req.req_id,
                spec.boundary_tokens,
                len(needed),
                len(objects),
                (time.perf_counter() - t0) * 1000,
            )
        return True

    def _log_window_stats(self) -> None:
        now = time.monotonic()
        if now < self._next_window_log_at:
            return
        self._next_window_log_at = now + _STATS_INTERVAL_S
        logger.info(
            "[OFFLOAD-WINDOW] worker rank=%s %s",
            self._rank,
            " ".join(f"{k}={v}" for k, v in sorted(self._window_stats.items())),
        )


# ======================================================================================================================================
# scheduler
# ======================================================================================================================================
class MooncakeStoreWindowScheduler(MooncakeStoreOffloadScheduler):
    """The Store's scheduler connector of an engine with the window pool: saves, loads and hits with the windows in mind."""

    def __init__(self, config: Any) -> None:
        super().__init__(config)
        # On once the block manager has a window pool (`bind_block_manager`).
        self._window_on = False
        # Boundaries (digests) whose window every rank stored, least recently used first.
        self._windows: OrderedDict[bytes, None] = OrderedDict()
        # save operation -> (digest, when the window was pinned, the hold's token); digests of the windows being saved
        self._window_pending: dict[Any, tuple[bytes, float, Any]] = {}
        self._window_inflight: set[bytes] = set()
        # request id -> (digest, when) of a finished request's prompt-end window pinned before its save is emitted (`request_finished`)
        self._window_prehold: dict[str, tuple[bytes, float]] = {}
        # request id -> the window its load restores, until the load reports
        self._window_load_digest: dict[str, bytes] = {}
        # the same for loads that have reported, kept briefly: a window-gone report may arrive after its load's terminal
        self._window_load_done: OrderedDict[str, bytes] = OrderedDict()
        # The worker stops reading a save's source before the scheduler may reclaim it, so a pin older than this is of a save that is gone.
        self._window_pin_ttl_s = float(self._store_cfg.save_abandon_timeout_s) + 10.0
        self._next_window_log_at = time.monotonic() + _STATS_INTERVAL_S
        self.window_stats: Counter = Counter()

    def bind_block_manager(self, block_manager) -> None:
        super().bind_block_manager(block_manager)
        if getattr(block_manager, "swa", None) is not None:
            if block_manager.swa.hold_slots <= 0:
                # `hold_window` takes no hold with no slots: no window would ever be saved, and the Store would then cap every host hit to a miss.
                logger.warning(
                    "%s scheduler: the window pool was built without hold slots (`connector_window_geometry`), so no window can be saved "
                    "and host hits are capped to misses",
                    self.LABEL,
                )
            self._window_on = True
            self.install_hit_cap_hook(self._window_hit_cap)
            logger.info(
                "%s scheduler: hits are capped at the boundaries whose window the Store holds",
                self.LABEL,
            )

    @property
    def _swa(self) -> SwaWindowManager:
        return self._block_manager.swa

    @staticmethod
    def _window_token(seq) -> tuple:
        """The token of the hold on a request's prompt-end window."""
        return ("window", str(seq.id))

    def _digest(self, seq, boundary: int) -> bytes:
        index = boundary // self.chunk_size
        hashes = prompt_chunk_hashes(seq, self.chunk_size)
        return hashes[(index - 1) * DIGEST_BYTES : index * DIGEST_BYTES]

    # -- hits ----------------------------------------------------------------------------------------------------------------------------
    def _window_hit_cap(self, seq, hit: int) -> int:
        """The rightmost chunk boundary at or below `hit` whose window is in the Store; 0 when none is (the hit cannot be resumed from)."""
        hashes = prompt_chunk_hashes(seq, self.chunk_size)
        for index in range(
            min(int(hit) // self.chunk_size, len(hashes) // DIGEST_BYTES), 0, -1
        ):
            if (
                hashes[(index - 1) * DIGEST_BYTES : index * DIGEST_BYTES]
                in self._windows
            ):
                self.window_stats["hit_capped"] += 1
                return index * self.chunk_size
        self.window_stats["hit_dropped"] += 1
        return 0

    # -- saves ---------------------------------------------------------------------------------------------------------------------------
    def request_finished(self, seq) -> None:
        if self._window_on:
            self._pin_unsaved_window(seq)
        super().request_finished(seq)

    def _pin_unsaved_window(self, seq) -> None:
        """A request that finishes before the save of its prompt's last chunk is emitted (the Store writes slower than prefill computes) leaves its
        blocks and pages behind; the save, a late one, reads them back. The chunks are protected for it, so the window must be too: the pool gives a
        retained window up to whoever needs the page. Pin it while the request still holds its pages.
        """
        sid = str(seq.id)
        entry = self._save_tracker.get(sid)
        if entry is None or entry[0] is not seq or not self._do_save:
            return
        prompt_full = (int(seq.num_prompt_tokens) // self.chunk_size) * self.chunk_size
        computed = min(int(seq.num_cached_tokens), int(seq.num_prompt_tokens))
        if prompt_full <= 0 or computed < prompt_full or int(entry[1]) >= prompt_full:
            return  # the prompt end was not computed, or its save has been emitted already
        digest = self._digest(seq, prompt_full)
        if digest in self._window_inflight or sid in self._window_prehold:
            return
        now = time.monotonic()
        pages = self._swa.hold_window(
            self._window_token(seq),
            seq.block_table,
            prompt_full // self.virtual_block_size,
            now,
        )
        if pages is None:
            self.window_stats["prehold_missed"] += 1
            return
        self._window_prehold[sid] = (digest, now)
        self.window_stats["prehold"] += 1

    def _build_save_request(
        self, seq, saved, aligned, operation, block_ids, is_last_prefill
    ):
        req = super()._build_save_request(
            seq, saved, aligned, operation, block_ids, is_last_prefill
        )
        if not self._window_on or req is None:
            return req
        # The window is saved once per prompt, by the save that reaches the prompt's last full chunk.
        if (
            aligned <= 0
            or aligned
            != (int(seq.num_prompt_tokens) // self.chunk_size) * self.chunk_size
        ):
            return req
        digest = self._digest(seq, aligned)
        if digest in self._window_inflight:
            # Another save of the same prompt end is on its way. One that finds the window stored needs no check of its own: a save that reaches the
            # last chunk has just computed it, so the Store did not hold that chunk, and its window went with it.
            self.window_stats["save_skipped_inflight"] += 1
            return req
        k = aligned // self.virtual_block_size
        if k > len(block_ids):
            return req
        now = time.monotonic()
        token = self._window_token(seq)
        held = self._window_prehold.pop(str(seq.id), None)
        if held is not None and held[0] == digest:
            # Pinned when the request finished, because this save was still to come: the window it is about to save is still there.
            pages = self._swa.held_window(token)
        else:
            if held is not None:
                self._swa.release_hold(token)
            pages = self._swa.hold_window(token, block_ids, k, now)
        if pages is None:
            self.window_stats["save_skipped_no_window"] += 1
            return req
        self._window_pending[operation] = (digest, now, token)
        self._window_inflight.add(digest)
        self.window_stats["saves"] += 1
        return _with_window(
            req,
            window_save=WindowSaveSpec(
                digest=digest, boundary_tokens=aligned, pages=tuple(pages)
            ),
        )

    def connector_completion(self, completion):
        if completion.channel == WINDOW_LOAD_CHANNEL:
            if completion.succeeded:
                return None  # restored, or not the window's fault: nothing to change
            req_id = str(completion.operation_id)
            digest = self._window_load_digest.get(req_id)
            if digest is None:
                digest = self._window_load_done.get(req_id)
            if digest is not None and digest in self._windows:
                # A window the Store no longer serves would fail every later load alike: forget it until a request saves it again.
                del self._windows[digest]
                self.window_stats["window_forgotten"] += 1
            return None
        if completion.channel != WINDOW_SAVE_CHANNEL:
            return super().connector_completion(completion)
        record = self._window_pending.pop(completion.operation_id, None)
        if record is None:
            return None  # the pin expired: the window is not trusted
        digest, _, token = record
        self._window_inflight.discard(digest)
        self._swa.release_hold(token)
        if completion.succeeded:
            self._windows[digest] = None
            self._windows.move_to_end(digest)
            while len(self._windows) > _WINDOW_INDEX_MAX:
                self._windows.popitem(last=False)
            self.window_stats["stored"] += 1
        else:
            self.window_stats["store_failed"] += 1
        return None

    def build_connector_meta(self):
        if self._window_on:
            now = time.monotonic()
            expired = [
                op
                for op, (_, pinned, _) in self._window_pending.items()
                if now - pinned >= self._window_pin_ttl_s
            ]
            for op in expired:
                digest, _, _ = self._window_pending.pop(op)
                self._window_inflight.discard(digest)
            if expired or self._window_prehold:
                self._swa.expire_holds(now, self._window_pin_ttl_s)
            # A window pinned for a save that will not come (its request's save was retired, or the pin expired) is let go.
            for sid in [
                sid
                for sid in self._window_prehold
                if sid not in self._save_tracker
                or self._swa.held_window(("window", sid)) is None
            ]:
                del self._window_prehold[sid]
                self._swa.release_hold(("window", sid))
            if now >= self._next_window_log_at:
                self._next_window_log_at = now + _STATS_INTERVAL_S
                logger.info(
                    "[OFFLOAD-WINDOW] windows=%d %s",
                    len(self._windows),
                    " ".join(f"{k}={v}" for k, v in sorted(self.window_stats.items())),
                )
        return super().build_connector_meta()

    # -- loads ---------------------------------------------------------------------------------------------------------------------------
    def _build_load_request(self, seq, load_spec, load_operation, transfer_end):
        req = super()._build_load_request(seq, load_spec, load_operation, transfer_end)
        if not self._window_on:
            return req
        boundary = int(load_spec.lmcache_cached_tokens)
        digest = self._digest(seq, boundary)
        pages: list[int] = []
        if boundary > 0 and digest in self._windows:
            self._windows.move_to_end(digest)
            try:
                pages = self._swa.reserve_for_load(
                    seq.id, seq.block_table, boundary // self.virtual_block_size
                )
            except SwaPoolExhausted:  # the load fails and the request prefills
                logger.warning(
                    "%s: no window pages for the load of %s; it is prefilled instead",
                    self.LABEL,
                    seq.id,
                )
                self.window_stats["load_no_pages"] += 1
            self._window_load_digest[str(seq.id)] = digest
        else:
            self.window_stats["load_no_window"] += 1
        self.window_stats["loads"] += 1
        return _with_window(
            req,
            window_load=WindowLoadSpec(
                digest=digest, boundary_tokens=boundary, pages=tuple(pages)
            ),
        )

    def _retire_window_load(self, req_id) -> None:
        req = str(getattr(req_id, "req_id", req_id))
        digest = self._window_load_digest.pop(req, None)
        if digest is not None:
            self._window_load_done[req] = digest
            while len(self._window_load_done) > _WINDOW_LOAD_DONE_MAX:
                self._window_load_done.popitem(last=False)

    def load_finished(self, req_id):
        done = super().load_finished(req_id)
        if done is not False:
            self._retire_window_load(req_id)
        return done

    def load_failed(self, req_id):
        # A failed load is not by itself a lost window: the chunks may have failed, or the pages, or the Store may have refused calls. The window is
        # forgotten only when the ranks' combined report says a get found its objects gone (`WINDOW_LOAD_CHANNEL`).
        failed = super().load_failed(req_id)
        if failed is not False:
            self._retire_window_load(req_id)
        return failed


__all__ = [
    "WINDOW_LOAD_CHANNEL",
    "WINDOW_SAVE_CHANNEL",
    "MooncakeStoreWindowConnector",
    "MooncakeStoreWindowScheduler",
    "WindowLoadSpec",
    "WindowReqMeta",
    "WindowSaveSpec",
    "window_group",
    "window_keys",
    "window_objects",
]
