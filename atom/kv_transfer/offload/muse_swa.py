# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Muse Spark hybrid KV (atom/model_engine/swa_window.py) with the Mooncake Store offload.

With the hybrid layout the HBM keeps two pools: the full-attention pool (16 target layers + the draft, addressed by scheduler block id) and a small
pool of sliding-window pages (46 layers, addressed through `swa_map`).  The Store therefore holds two kinds of objects per rank:

* full-pool chunks, exactly as before but only the full pool's layers (3.4 MB per 256-token chunk instead of 9.4 MB): the plain `DenseKVByteCodec` over
  the full pool's layers, keys unchanged apart from the namespace suffix;
* the SWA *tail* of a prompt: the window of the last 2048 positions before a chunk boundary B (the prompt end floored to a chunk), the only part of
  the sliding-window layers' KV a request that resumes at B needs.  One tail = ceil(32 pages / pages_per_object) objects, each `pages_per_object` SWA
  pages packed by a second `DenseKVByteCodec` that addresses SWA *pages* (not block ids), all in one Mooncake group so the master evicts a tail whole.

A host hit is usable only at a boundary that has a tail (`MuseSwaScheduler._swa_hit_cap`, the joint boundary); the load then restores the full chunks
[hbm, B) and the tail's window into SWA pages the scheduler reserved (`SwaWindowManager.reserve_for_load`).

Saves: a tail is saved once per prompt end.  The scheduler pins the window's pages (`SwaWindowManager.hold_window`, bounded by `HOLD_SLOTS`) when it emits
the save of the prompt's last chunk, the workers pack and put the tail after the request's chunk save, and report on `SWA_SAVE_CHANNEL`; the quorum of
the TP ranks releases the pin and adds the boundary to the scheduler's tail index.  Nothing here reads an environment variable; the switch is the
hybrid flag (`--muse-swa-hybrid-kv`, on by default) plus a mooncake_store offload connector, and rank 0 logs when both are on.

With the window checkpoint (the unified pool, `--swa-window-checkpoint`) the tail is not saved from window pages the SWA pool keeps pinned for it but from
the window's image in the paged pool (`swa_tail_from_image`, on with the checkpoint; the objects, their keys and their bytes are the same, so what reads a
tail is unchanged).  A finishing request that filed its prompt-end window as an image (`BlockManager.swa_tail_hook`) leaves a *want* under the image's hash;
once the image is READY the scheduler leases its PAGE units (`SwaWindowCheckpoints.lease_source`: no eviction, no overwrite while leased) and sends the
units to the workers in the step's metadata (`MuseSwaOffloadMetadata.swa_tail_stores`); each worker gathers the image into the tail objects on the forward's
stream (`SwaWindowExport`) and copies them to the Store's host slots on a side stream, puts them, reports that it stopped reading the units
(`SWA_TAIL_SOURCE_CHANNEL`) and that the tail is stored
(`SWA_TAIL_STORED_CHANNEL`).  No save pins a window of the SWA pool then, so the pool is not sized for holds (`swa_pool_plan(tail_from_image=True)`).  A window with
no image (a short prompt, one the checkpoint refused, a boundary off the chunk grid) gets no tail.
"""

from __future__ import annotations

import dataclasses
import logging
import threading
import time
from collections import OrderedDict
from typing import Any

import torch

from atom.kv_transfer.disaggregation.types import (
    ConnectorCompletion,
    StateStoreOperationId,
    req_id_of,
)
from atom.kv_transfer.offload import atom_lmcache_staging
from atom.kv_transfer.offload._offload_common import OffloadExecutor
from atom.kv_transfer.offload.kv_store.client import CallRefused
from atom.kv_transfer.offload.kv_store.keys import DIGEST_BYTES, chunk_digest
from atom.kv_transfer.offload.kv_store.scheduler import prompt_chunk_hashes
from atom.kv_transfer.offload.metadata import LMCacheOffloadMetadata, LMCacheReqMeta
from atom.kv_transfer.offload.mooncake_store.async_lookup import DaemonExecutor
from atom.kv_transfer.offload.mooncake_store.deferred_remover import (
    DeferredRemover,
    RemoveOutcome,
    store_codes_outcome,
)
from atom.kv_transfer.offload.mooncake_store.scheduler import (
    MooncakeStoreOffloadScheduler,
)
from atom.kv_transfer.offload.mooncake_store.state_tier import (
    MooncakeStoreStateConnector,
    MooncakeStoreStateScheduler,
)
from atom.kv_transfer.offload.mooncake_store.superseded_images import (
    RETENTION_CAP,
    SupersededImages,
    store_drop_superseded_enabled,
)
from atom.kv_transfer.offload.mooncake_store.worker import MooncakeStoreOffloadConnector
from atom.model_engine.prefix_hash import chained_block_hashes
from atom.model_engine.swa_window import (
    SWA_POOL_CLASS,
    swa_hybrid_enabled,
)

logger = logging.getLogger("atom")

#: The grace window a Muse engine puts on superseded state images and SWA tails:
#: long enough for the next turn of the conversation to resume from the newer
#: object and touch the old one back to live.
SUPERSEDED_GRACE_S = 360.0

#: terminal of the SWA tail part of a save, one per save operation that carried a tail (operation id = the save's `SaveOperationId`)
SWA_SAVE_CHANNEL = "dense.swa.tail_saved"

#: terminals of the tail read out of a window image (`SwaTailStore`), one pair per lease: the workers stopped reading the image's PAGE units (success only), and
#: the tail is in the Store or is not (failure-dominant over the TP ranks)
SWA_TAIL_SOURCE_CHANNEL = "dense.swa.tail_image_source"
SWA_TAIL_STORED_CHANNEL = "dense.swa.tail_image_stored"

#: window images the scheduler has leased to the workers at once (bounded: one
#: lease pins an image's PAGE units in the pool), and how long a want waits for
#: its image to turn READY
_TAIL_INFLIGHT_MAX = 64
_TAIL_WANT_TTL_S = 300.0
#: a lease no report ended for this long is counted stuck (`img_stuck_leases`) and no longer keeps the engine polling; its units stay pinned (a reader that did not report may still be reading)
_TAIL_OP_TTL_S = 900.0
_TAIL_WANTS_MAX = 1024

#: tails the scheduler remembers (an LRU; the Store evicts on its own, a stale entry costs one failed load)
_TAIL_INDEX_MAX = 200_000


#: tail windows pinned ahead of their save (`MuseSwaScheduler._prehold_tails`): how many at once, and for how long at most
_PRE_SLOTS = 40
_PRE_TTL_S = 100.0


@dataclasses.dataclass(frozen=True)
class SwaSaveSpec:
    """The tail a save carries: the window pages before `boundary_tokens`, pinned by the scheduler until the report."""

    digest: bytes  # chunk digest at the boundary (names the tail)
    boundary_tokens: int
    pages: tuple[int, ...]  # SWA pages of blocks [k - len, k), window order


@dataclasses.dataclass(frozen=True)
class SwaLoadSpec:
    """The tail a load restores into the pages the scheduler reserved (0 = the request already holds that block's page, leave it)."""

    digest: bytes
    boundary_tokens: int
    pages: tuple[int, ...]  # empty: no tail could be arranged, the load must fail


@dataclasses.dataclass(frozen=True)
class SwaTailStore:
    """The tail the workers read out of a leased window image: `unit_ids` are the PAGE units of the image (window order, as the copy cut it),
    `operation` names the lease (and the two terminals), `digest` and `boundary_tokens` name the tail as `SwaSaveSpec` does.
    """

    operation: StateStoreOperationId
    digest: bytes
    boundary_tokens: int
    unit_ids: tuple[int, ...]


class MuseSwaOffloadMetadata(LMCacheOffloadMetadata):
    """`LMCacheOffloadMetadata` plus the tails to read out of window images this step."""

    WORK_FIELDS = LMCacheOffloadMetadata.WORK_FIELDS + (
        "swa_tail_stores",
        "swa_tail_removes",
    )

    def __init__(self) -> None:
        super().__init__()
        self.swa_tail_stores: list[SwaTailStore] = []
        self.swa_tail_removes: list[tuple[bytes, int]] = []


@dataclasses.dataclass
class _TailWant:
    """A tail waiting for its window image to turn READY."""

    digest: bytes
    boundary_tokens: int
    since: float
    resumed: bytes | None = None
    seq: Any = None


@dataclasses.dataclass
class _TailResume:
    """Tails one request resumed from, for the superseded-tail policy."""

    seq_token: int
    keys: set[bytes]
    last: bytes


class _TailIndex:
    """`_swa_tails` as the retention policy's index (`hashes`, `forget`)."""

    verified_for_s = 0.0

    def __init__(self, tails: OrderedDict) -> None:
        self._tails = tails

    @property
    def hashes(self) -> OrderedDict:
        return self._tails

    def forget(self, key) -> None:
        self._tails.pop(key, None)


@dataclasses.dataclass
class SwaReqMeta(LMCacheReqMeta):
    swa_save: SwaSaveSpec | None = None
    swa_load: SwaLoadSpec | None = None


def _as_swa_meta(req: LMCacheReqMeta, **extra) -> SwaReqMeta:
    values = {f.name: getattr(req, f.name) for f in dataclasses.fields(LMCacheReqMeta)}
    return SwaReqMeta(**values, **extra)


def tail_keys(
    namespace: str, rank: int, world: int, digest: bytes, parts: int
) -> list[str]:
    hexd = bytes(digest).hex()
    return [
        f"{namespace}/swa/w{rank}of{world}/{hexd}/{part:02d}" for part in range(parts)
    ]


def tail_group(namespace: str, digest: bytes) -> str:
    return f"{namespace}/swagroup/{bytes(digest).hex()}"


class StoreTailProbe:
    """The tail keys a KV lookup also asks for: every rank's first tail object at each chunk boundary of the prompt, so that tails which
    another process stored, or this one before a restart, are found too. A tail is found when every rank has its first object (the objects of
    one tail share a Mooncake group, evicted whole).

    The lookup runs on the scheduler's lookup thread and `known` and `saving` (reads of the scheduler's own index) are only read there. A tail
    this process is saving is not asked for (its first object is there before its last), and of those it knows only the prompt's last, where a
    load resumes when the hit reaches it: its lease is then as fresh as the chunks'. A load that resumes at an older one renews that one itself.
    """

    def __init__(self, namespace: str, world: int, known, saving, retired=None) -> None:
        self._namespace = namespace
        self._world = int(world)
        self._known = known
        self._saving = saving
        self._retired = retired

    def keys(self, hashes: bytes, chunks: int) -> tuple[list[bytes], list[str]]:
        """The digests of the boundaries to ask about, and their keys digest by digest, rank by rank."""
        found = [d for d in (chunk_digest(hashes, i) for i in range(chunks)) if d]
        retired = self._retired
        last = next(
            (
                d
                for d in reversed(found)
                if self._known(d) and not (retired and retired(d))
            ),
            None,
        )
        digests = [
            d
            for d in found
            if d == last
            or not (self._known(d) or self._saving(d) or (retired and retired(d)))
        ]
        return digests, [key for d in digests for key in self.tail(d)]

    def tail(self, digest: bytes) -> list[str]:
        """Every rank's first object of one tail; its group is evicted whole, by the lease its members share."""
        return [
            tail_keys(self._namespace, rank, self._world, digest, 1)[0]
            for rank in range(self._world)
        ]

    def present(self, digests: list[bytes], codes: list) -> list[bytes]:
        """The digests every rank's key is present for."""
        n = self._world
        return [
            d
            for i, d in enumerate(digests)
            if all(code == 1 for code in codes[i * n : (i + 1) * n])
        ]

    def missing(self, digests: list[bytes], codes: list) -> list[bytes]:
        n, out = self._world, []
        for i, d in enumerate(digests):
            part = codes[i * n : (i + 1) * n]
            if part and all(c in (0, 1) for c in part) and 0 in part:
                out.append(d)
        return out


def _pages_per_tail_object(
    num_swa_layers: int, num_full_layers: int, chunk_tokens: int, block_tokens: int
) -> int:
    """SWA pages one tail object holds: one full-attention chunk's bytes over
    the SWA layers' pages (shared by the scheduler's key probe and the worker)."""
    if not (
        num_swa_layers
        and num_full_layers
        and block_tokens > 0
        and chunk_tokens > 0
        and chunk_tokens % block_tokens == 0
    ):
        return 1
    return max(1, (num_full_layers * chunk_tokens) // (num_swa_layers * block_tokens))


def _layer_counts(config: Any) -> tuple[int, int]:
    """(SWA layers, full-attention layers) of the model's `layer_types`."""
    hf = config.hf_config
    types = list(getattr(getattr(hf, "text_config", hf), "layer_types", None) or ())
    num_swa = types.count("sliding_attention")
    return num_swa, len(types) - num_swa


def _objects(pages, pages_per_object: int) -> list[list[int]]:
    """`pages` cut into objects of `pages_per_object` pages (the last one padded with the scratch page 0)."""
    out = []
    for i in range(0, len(pages), pages_per_object):
        obj = list(pages[i : i + pages_per_object])
        obj += [0] * (pages_per_object - len(obj))
        out.append(obj)
    return out


# ======================================================================================================================================
# worker side
# ======================================================================================================================================
_SWA_TAIL_LOCK = threading.Lock()


class MuseSwaMooncakeConnector(MooncakeStoreOffloadConnector):
    """`MooncakeStoreOffloadConnector` that also moves the SWA tail when the hybrid KV layout is on; identical to it otherwise."""

    def __init__(self, config: Any) -> None:
        super().__init__(config)
        self._swa_on = swa_hybrid_enabled(config)
        self._swa_codec = None
        self._swa_pages_per_object = 0
        self._swa_object_bytes = 0
        self._swa_stats = {
            "saved": 0,
            "save_failed": 0,
            "loaded": 0,
            "load_failed": 0,
            "put_bytes": 0,
            "get_bytes": 0,
            "skipped_deadline": 0,
            "image_saved": 0,
            "image_failed": 0,
            "tail_reclaimed": 0,
            "tail_remove_refused": 0,
            "tail_remove_dropped": 0,
            "tail_remove_retried": 0,
        }
        # ATOM_STORE_STATE_DROP_SUPERSEDED: one non-force remove batch at a time
        # on a daemon thread of its own; a refusal (a reader's lease, -706) is
        # retried after 13 s, twice, and a live generation stops a batch out
        # from removing a tail stored or loaded again. A batch still inside the
        # Store keeps the client open (`_stop_client_users`).
        self._tail_removals = DeferredRemover(
            self._swa_remove_tail_batch,
            executor=lambda: DaemonExecutor("swa-tail-remove"),
            on_done=self._note_swa_tail_removes,
            warn_failed="[SWA-HYBRID] tail removal failed",
            warn_no_thread="[SWA-HYBRID] no tail-remove thread",
        )
        # the tails are read out of window images (`SwaWindowExport`, published by the runner and bound at registration) when the engine runs the window
        # checkpoint with `swa_tail_from_image`; the connector is built before the runner has sized the checkpoint, so registration decides
        self._swa_image = False
        self._swa_export = None
        # Neither pool starts a thread before its first job. The first is for the tail stores,
        # not the save executor: a tail waits for no chunk save, and a backlog of those (a minute under load) must not hold an image's units leased
        self._swa_store_ex = OffloadExecutor(
            max_workers=2, thread_name_prefix="swa-tail-store"
        )
        # for the tail loads the slot reaper hands over (a Store over tcp)
        self._swa_tail_ex = OffloadExecutor(
            max_workers=2, thread_name_prefix="swa-tail-load"
        )
        self._swa_tail_copy_stream = None
        self._swa_next_log = 0.0
        if self._swa_on:
            inner = (
                self._do_save_req
            )  # serial `_do_save_req` or the pipelined one (instance attribute set by the base)

            def save_then_tail(req, *, producer_event=None):
                try:
                    inner(req, producer_event=producer_event)
                finally:
                    if getattr(req, "swa_save", None) is not None:
                        self._swa_save(req, producer_event)

            self._do_save_req = save_then_tail

    # -- registration ------------------------------------------------------------------------------------------------------------------
    def _build_codec(
        self, kv_caches: Any, transfer_tensors: Any, num_blocks: int | None
    ) -> Any:
        if not self._swa_on:
            return super()._build_codec(kv_caches, transfer_tensors, num_blocks)
        pages = int(
            (getattr(self._config, "pool_entries", None) or {}).get(SWA_POOL_CLASS, 0)
        )
        if pages < 8:
            raise RuntimeError(
                f"hybrid KV + offload: bad SWA pool size {pages} (blocks {num_blocks})"
            )
        from atom.kv_transfer.offload.dense.kv_byte_codec import DenseKVByteCodec

        hf = self._config.hf_config
        layer_types = list(
            getattr(getattr(hf, "text_config", hf), "layer_types", None) or ()
        )
        full, swa = {}, {}
        for name, kvt in kv_caches.items():
            # "layer_<global layer number>" (target layers 0..n-1, the draft's follow): the SWA pool serves the target's sliding-window layers
            n = int(str(name).rsplit("_", 1)[-1])
            (
                swa
                if n < len(layer_types) and layer_types[n] == "sliding_attention"
                else full
            )[name] = kvt
        if not swa or not full:
            raise RuntimeError(
                f"hybrid KV + offload: cannot split the KV tensors by pool ({len(full)} full, {len(swa)} SWA); "
                f"leading dims {sorted({int(t.k_cache.shape[0]) for t in kv_caches.values()})}, SWA pages {pages}, blocks {num_blocks}"
            )
        bad = [
            n
            for n, t in swa.items()
            if int(t.k_cache.shape[0]) != int(next(iter(swa.values())).k_cache.shape[0])
        ]
        if bad or any(int(t.k_cache.shape[0]) == int(num_blocks) for t in swa.values()):
            raise RuntimeError(
                f"hybrid KV + offload: SWA tensors are not one pool (leading dims {sorted({int(t.k_cache.shape[0]) for t in swa.values()})}, blocks {num_blocks})"
            )
        self._swa_codec = DenseKVByteCodec(swa, num_blocks=pages)
        if swa and any(int(t.k_cache.shape[0]) != pages for t in swa.values()):
            logger.info(
                "[SWA-HYBRID] SWA tensor leading dim %s differs from the %d pages (a page = several rows)",
                int(next(iter(swa.values())).k_cache.shape[0]),
                pages,
            )
        codec = super()._build_codec(full, transfer_tensors, num_blocks)
        self._swa_num_pages = pages
        self._swa_layers = len(swa)
        self._swa_full_layers = len(full)
        return codec

    def _store_namespace(self) -> str:
        return (
            super()._store_namespace()
        )  # `store_namespace` adds the hybrid suffix itself (mooncake_store/keys.py)

    def register_kv_caches(
        self, kv_caches: dict, transfer_tensors=None, num_blocks: int | None = None
    ) -> None:
        super().register_kv_caches(kv_caches, transfer_tensors, num_blocks)
        if not self._swa_on:
            return
        obj = self._swa_codec.bytes_per_block
        ppo = _pages_per_tail_object(
            self._swa_layers,
            self._swa_full_layers,
            int(self.chunk_size),
            int(self._config.kv_cache_block_size),
        )
        self._swa_pages_per_object = ppo
        self._swa_object_bytes = ppo * obj
        if self._swa_object_bytes > self._chunk_bytes:
            raise RuntimeError(
                "hybrid KV + offload: a SWA object does not fit a transfer slot"
            )
        export = getattr(transfer_tensors, "window_export", None)
        self._swa_image = export is not None
        if export is not None:
            # a mismatch of the codec's segments and the window pool's regions raises: tails that the readers could not unpack must never reach the Store
            export.bind(
                [t.data_ptr() for t in self._swa_codec._segments],
                self._swa_codec._seg_block_bytes,
                ppo,
            )
            if export.object_bytes != self._swa_object_bytes:
                raise RuntimeError(
                    f"[SWA-HYBRID] tail object of {export.object_bytes} B from the window export, {self._swa_object_bytes} B from the codec"
                )
            self._swa_export = export
            if self._rank == 0:
                logger.info(
                    "[SWA-HYBRID] Store tails are read out of the window images (%s): %d objects of %d B from %d PAGE units a window",
                    export.layout_id,
                    export.objects,
                    export.object_bytes,
                    export.units,
                )
        if self._rank == 0:
            logger.info(
                "[SWA-HYBRID] hybrid KV layout ON together with the Mooncake Store offload: full-pool chunk %d B (%d layers' segments), SWA tail objects of %d pages "
                "= %d B (%d SWA segments, pool %d pages), %d objects per 32-page tail",
                self._chunk_bytes,
                len(getattr(self._codec, "_segments", ()) or ()),
                ppo,
                self._swa_object_bytes,
                len(self._swa_codec._segments),
                self._swa_num_pages,
                -(-32 // ppo),
            )

    # -- tail codec moves --------------------------------------------------------------------------------------------------------------
    def _swa_pack(self, stage: torch.Tensor, objects: list[list[int]]) -> None:
        codec = self._swa_codec
        flat = [p for obj in objects for p in obj]
        counts = [len(obj) for obj in objects]
        codec._fused_kv_staging.fused_pack_chunk_major(
            codec._segments, codec._seg_block_bytes, counts, flat, stage
        )

    def _swa_unpack(self, stage: torch.Tensor, objects: list[list[int]]) -> None:
        codec = self._swa_codec
        flat = [p for obj in objects for p in obj]
        counts = [len(obj) for obj in objects]
        if flat and (min(flat) < 0 or max(flat) >= codec.num_blocks):
            raise ValueError("SWA page out of range")
        codec._fused_kv_staging.fused_unpack_chunk_major(
            stage, codec._segments, codec._seg_block_bytes, counts, flat
        )

    def _swa_log_stats(self) -> None:
        now = time.monotonic()
        if now < self._swa_next_log:
            return
        self._swa_next_log = now + 30.0
        logger.info(
            "[SWA-HYBRID] worker rank=%s tails %s",
            self._rank,
            " ".join(f"{k}={v}" for k, v in self._swa_stats.items()),
        )

    def _swa_report(self, operation, ok: bool) -> None:
        with self._lock:
            self._connector_completions.add(
                ConnectorCompletion(SWA_SAVE_CHANNEL, operation, bool(ok))
            )

    # -- save --------------------------------------------------------------------------------------------------------------------------
    def _swa_save(self, req: SwaReqMeta, producer_event) -> None:
        ok = False
        try:
            ok = self._swa_save_tail(req, producer_event)
        except (
            Exception
        ):  # reported as a failed tail, the chunk save has its own terminal
            logger.exception("[SWA-HYBRID] tail save failed req=%s", req.req_id)
        finally:
            self._swa_stats["saved" if ok else "save_failed"] += 1
            self._swa_report(req.save_operation, ok)
            self._swa_log_stats()

    def _swa_save_tail(self, req: SwaReqMeta, producer_event) -> bool:
        sp = req.swa_save
        self._forget_queued_tail_remove((sp.digest,))
        pool, client, _ = self._registered()
        ppo, obj_bytes = self._swa_pages_per_object, self._swa_object_bytes
        objects = _objects(sp.pages, ppo)
        keys = tail_keys(
            self._namespace, self._rank, self._world, sp.digest, len(objects)
        )
        group = tail_group(self._namespace, sp.digest)
        deadline = self._source_read_deadline(req)
        stream = self._in_place_stream()
        if producer_event is not None:
            stream.wait_event(producer_event)
        t0 = time.perf_counter()
        window = max(1, pool.window("save", self.save_workers))
        put_ms = 0.0
        for lo in range(0, len(objects), window):
            part = objects[lo : lo + window]
            if deadline is not None and time.monotonic() >= deadline:
                self._swa_stats["skipped_deadline"] += 1
                self._warn_rate_limited(
                    "swa:deadline",
                    "[SWA-HYBRID] tail save past the source read deadline, req=%s",
                    req.req_id,
                )
                return False
            slots = pool.acquire("save", len(part))
            try:
                stage = torch.empty(
                    len(part) * obj_bytes, dtype=torch.uint8, device=self._codec.device
                )
                with torch.cuda.stream(stream):
                    self._swa_pack(stage, part)
                    for i, slot in enumerate(slots):
                        slot.tensor[:obj_bytes].copy_(
                            stage[i * obj_bytes : (i + 1) * obj_bytes],
                            non_blocking=True,
                        )
                atom_lmcache_staging.fence_submitted_work(stream)
            except BaseException:
                self._release_once_device_idle(pool, slots)
                raise
            t_put = time.perf_counter()
            try:
                clock_codes = client.put(
                    keys[lo : lo + len(part)],
                    [s.ptr for s in slots],
                    [obj_bytes] * len(part),
                    group_ids=[group] * len(part),
                )
            except CallRefused:
                pool.release(slots)
                return False
            except Exception as exc:  # noqa: BLE001
                pool.quarantine(slots, reason="a tail put raised")
                self._distrust_store(f"a tail put raised {exc!r}")
                return False
            secs = time.perf_counter() - t_put
            put_ms += secs * 1000
            problem = self._settle_put(pool, slots, (clock_codes, secs))
            if problem is not None:
                self._warn_rate_limited(
                    "swa:put",
                    "[SWA-HYBRID] tail put failed (%s), req=%s",
                    problem,
                    req.req_id,
                )
                return False
            self._swa_stats["put_bytes"] += obj_bytes * len(part)
        if self._profile_enabled():
            logger.info(
                "[SWA-HYBRID] tail saved rank=%s req=%s boundary=%d objects=%d bytes=%d put_ms=%.1f total_ms=%.1f",
                self._rank,
                req.req_id,
                sp.boundary_tokens,
                len(objects),
                obj_bytes * len(objects),
                put_ms,
                (time.perf_counter() - t0) * 1000,
            )
        return True

    # -- tails read out of window images -----------------------------------------------------------------------------------------------
    def _start_legs(self, metadata) -> None:
        try:
            self._queue_swa_tail_removes(metadata)
            if metadata.swa_tail_stores:
                self._start_swa_tail_stores(metadata.swa_tail_stores)
        finally:
            super()._start_legs(metadata)

    def close(self) -> None:
        self._swa_store_ex.shutdown(wait=True)
        self._tail_removals.close()
        super().close()

    def _stop_client_users(self) -> bool:
        # Closing the client under a tail load's get crashes the process. The pool refuses a tail handed over after this, and its load is reported failed.
        self._swa_tail_ex.shutdown(wait=True)
        inflight = self._tail_removals.inflight
        return super()._stop_client_users() and (inflight is None or inflight.done())

    def _client_kept_open(self) -> None:
        inflight = self._tail_removals.inflight
        if inflight is None or inflight.done():
            super()._client_kept_open()
        else:
            logger.warning("[SWA-HYBRID] tail removal in flight; client open")

    def _sync_removal_stats(self) -> None:
        remover = self._tail_removals
        st = self._swa_stats
        st["tail_reclaimed"] = remover.removed
        st["tail_remove_refused"] = remover.refused
        st["tail_remove_dropped"] = remover.dropped
        st["tail_remove_retried"] = remover.retried

    def _queue_swa_tail_removes(self, metadata) -> None:
        remover = self._tail_removals
        if not metadata.swa_tail_removes and not remover.has_pending():
            return
        enqueues = [
            (bytes(digest), int(pages)) for digest, pages in metadata.swa_tail_removes
        ]
        cancels = []
        for req in metadata.requests:
            if isinstance(req, SwaReqMeta):
                for spec in filter(None, (req.swa_save, req.swa_load)):
                    cancels.append(bytes(spec.digest))
        cancels += [bytes(st.digest) for st in metadata.swa_tail_stores]
        remover.submit(enqueues, cancels)
        self._send_swa_tail_removes()
        self._sync_removal_stats()

    def _forget_queued_tail_remove(self, digests) -> None:
        self._tail_removals.cancel_keys([bytes(digest) for digest in digests])

    def _send_swa_tail_removes(self) -> None:
        self._tail_removals.send()

    def _note_swa_tail_removes(self, future) -> None:
        if self._tail_removals.note(future):
            self._send_swa_tail_removes()
            self._sync_removal_stats()
            self._swa_log_stats()

    def _swa_remove_tail_batch(self, batch):
        client, namespace = self._client, self._namespace
        ppo, rank, world = self._swa_pages_per_object, self._rank, self._world
        outcomes = []
        for digest, pages, _generation in batch:
            if client is None or not namespace:
                outcomes.append(RemoveOutcome.TERMINAL)
                continue
            nobj = max(1, -(-pages // ppo)) if ppo > 0 and pages > 0 else 1
            keys = tail_keys(namespace, rank, world, digest, nobj)
            codes = client.remove_many(keys, force=False)
            outcomes.append(store_codes_outcome(codes))
        return outcomes

    def _swa_tail_report(self, channel: str, operation, ok: bool) -> None:
        with self._lock:
            self._connector_completions.add(
                ConnectorCompletion(channel, operation, bool(ok))
            )

    def _swa_tail_fail_unread(self, stores) -> None:
        """Tails this worker will not read: nothing touched the units, the lease goes back at once and the tail is reported not stored."""
        for st in stores:
            self._swa_tail_report(SWA_TAIL_SOURCE_CHANNEL, st.operation, True)
            self._swa_tail_report(SWA_TAIL_STORED_CHANNEL, st.operation, False)

    def _start_swa_tail_stores(self, stores) -> None:
        """Hand this step's leased images to the tail executor (RPC thread: enqueue only).  The fence is the step's `producer_fence`, behind every copy
        the scheduler's earlier batches issued: an image is READY only once the batch that carried its copy was issued, so a gather ordered after the fence
        reads bytes the copy wrote."""
        if self._swa_export is None or not self._do_save:
            logger.warning(
                "[SWA-HYBRID] %d tail(s) to read out of window images but this worker cannot (export=%s, save=%s)",
                len(stores),
                self._swa_export is not None,
                self._do_save,
            )
            self._swa_tail_fail_unread(stores)
            return
        fence = self.producer_fence.record()
        if fence is None:  # a failed fence reads nothing
            self._swa_tail_fail_unread(stores)
            return
        for st in stores:
            try:
                self._swa_store_ex.submit(self._swa_tail_job, st, fence)
            except Exception:  # shut down, or no thread: nothing was or will be read
                logger.exception("[SWA-HYBRID] tail job could not be scheduled")
                self._swa_tail_fail_unread([st])

    def _swa_tail_job(self, st: SwaTailStore, fence) -> None:
        ok = released = False

        def release() -> None:
            nonlocal released
            if not released:
                released = True
                self._swa_tail_report(SWA_TAIL_SOURCE_CHANNEL, st.operation, True)

        try:
            ok = self._swa_store_tail_from_image(st, fence, release)
        except Exception:  # reported as a failed tail
            logger.exception(
                "[SWA-HYBRID] tail store from image failed boundary=%s",
                st.boundary_tokens,
            )
        finally:
            if not released:
                # an error part-way: the units are handed back only once the device is known to have stopped reading them
                try:
                    torch.cuda.synchronize(self._codec.device)
                except (
                    Exception
                ):  # unconfirmed: the lease is left to the store report (`settle_source`)
                    logger.exception(
                        "[SWA-HYBRID] the device did not fence after a failed tail read; the image's lease is not released by this worker"
                    )
                else:
                    release()
            self._swa_stats["image_saved" if ok else "image_failed"] += 1
            self._swa_tail_report(SWA_TAIL_STORED_CHANNEL, st.operation, ok)
            self._swa_log_stats()

    def _swa_tail_stream(self) -> torch.cuda.Stream:
        """The stream a tail's device -> host copies stage on: a side stream, not the forward's.

        The gather stays on the forward's stream (`_in_place_stream`): it is an offload kernel, and this backend keeps those on the forward
        (`STAGES_ON_FORWARD_STREAM`).  The copy it feeds does not need the forward's queue: queued there, each 32-page tail (48.2 MB)
        and its PCIe transfer held every later forward kernel for its whole length, and on a side stream the copy engine moves it while the forward
        computes -- the move `_block_gpu_connector.batched_from_gpu` makes for the full-chunk save's DMA leg, for the same reason.  The
        gather records an event and the copies wait on it, as that path hands its staging buffer from pack to copy.

        One stream per worker, shared by the tail executor's threads: a job's put is host-fenced behind its own window's copies, and sharing
        one stream makes that fence cover a sibling job's copies too, which costs at most the one window in flight.
        """
        stream = self._swa_tail_copy_stream
        if stream is None:
            with _SWA_TAIL_LOCK:
                stream = self._swa_tail_copy_stream
                if stream is None:
                    with torch.cuda.device(self._codec.device):
                        stream = torch.cuda.Stream()
                    self._swa_tail_copy_stream = stream
        return stream

    def _swa_store_tail_from_image(self, st: SwaTailStore, fence, release) -> bool:
        """Gather the image into the tail's objects window by window and put them: the keys, the group and the bytes are what `_swa_save_tail` makes of
        the same window's pages.  `release` is called once the device has stopped reading the image's units (the last gather fenced).
        """
        export = self._swa_export
        self._forget_queued_tail_remove((st.digest,))
        pool, client, _ = self._registered()
        obj_bytes, nobj = export.object_bytes, export.objects
        keys = tail_keys(self._namespace, self._rank, self._world, st.digest, nobj)
        group = tail_group(self._namespace, st.digest)
        self._pin_in_place_stream()
        gather_stream = self._in_place_stream()
        gather_stream.wait_event(fence)
        copy_stream = self._swa_tail_stream()
        t0 = time.perf_counter()
        window = max(1, pool.window("save", self.save_workers))
        put_ms = 0.0
        for lo in range(0, nobj, window):
            hi = min(nobj, lo + window)
            slots = pool.acquire("save", hi - lo)
            try:
                with torch.cuda.stream(gather_stream):
                    stage = torch.empty(
                        (hi - lo) * obj_bytes,
                        dtype=torch.uint8,
                        device=self._codec.device,
                    )
                    export.gather(st.unit_ids, lo, hi, stage)
                # The copies may start only after the kernel that fills `stage` has run; the host wait below keeps the next window's `stage`
                # (allocated on the gather's stream) from reusing this one while the copy still reads it.
                copy_stream.wait_stream(gather_stream)
                with torch.cuda.stream(copy_stream):
                    for i, slot in enumerate(slots):
                        slot.tensor[:obj_bytes].copy_(
                            stage[i * obj_bytes : (i + 1) * obj_bytes],
                            non_blocking=True,
                        )
                atom_lmcache_staging.fence_submitted_work(copy_stream)
            except BaseException:
                self._release_once_device_idle(pool, slots)
                raise
            if hi == nobj:
                release()
            t_put = time.perf_counter()
            try:
                clock_codes = client.put(
                    keys[lo:hi],
                    [s.ptr for s in slots],
                    [obj_bytes] * (hi - lo),
                    group_ids=[group] * (hi - lo),
                )
            except CallRefused:
                pool.release(slots)
                return False
            except Exception as exc:  # noqa: BLE001
                pool.quarantine(slots, reason="a tail put raised")
                self._distrust_store(f"a tail put raised {exc!r}")
                return False
            secs = time.perf_counter() - t_put
            put_ms += secs * 1000
            problem = self._settle_put(pool, slots, (clock_codes, secs))
            if problem is not None:
                self._warn_rate_limited(
                    "swa:put",
                    "[SWA-HYBRID] tail put failed (%s), boundary=%s",
                    problem,
                    st.boundary_tokens,
                )
                return False
            self._swa_stats["put_bytes"] += obj_bytes * (hi - lo)
        if self._profile_enabled():
            logger.info(
                "[SWA-HYBRID] tail saved from image rank=%s boundary=%d objects=%d bytes=%d put_ms=%.1f total_ms=%.1f",
                self._rank,
                st.boundary_tokens,
                nobj,
                obj_bytes * nobj,
                put_ms,
                (time.perf_counter() - t0) * 1000,
            )
        return True

    # -- load --------------------------------------------------------------------------------------------------------------------------
    def _report_load_terminal(self, req: LMCacheReqMeta, ok: bool) -> None:
        sl = getattr(req, "swa_load", None)
        if (
            ok
            and sl is not None
            and threading.current_thread().name == "kv-load-slot-reaper"
        ):
            # The unpack-ahead path reports from the reaper thread, which is also the only thread that returns the slots of the windows queued behind this
            # call: a tail load blocking here on `pool.acquire` while the load threads hold the slots would never wake (nor would the reaper).
            try:
                self._swa_tail_ex.submit(self._tail_then_report, req, ok, sl)
                return
            except (
                Exception
            ):  # executor shut down, or no thread for it: report the load as failed, the request is prefilled
                logger.exception(
                    "[SWA-HYBRID] tail load could not be scheduled req=%s", req.req_id
                )
                ok = False
                sl = None
        self._tail_then_report(req, ok, sl)

    def _tail_then_report(self, req: LMCacheReqMeta, ok: bool, sl) -> None:
        if ok and sl is not None:
            try:
                ok = self._swa_load_tail(req, sl)
            except Exception:
                logger.exception("[SWA-HYBRID] tail load failed req=%s", req.req_id)
                ok = False
            self._swa_stats["loaded" if ok else "load_failed"] += 1
            self._swa_log_stats()
        super()._report_load_terminal(req, ok)

    def _swa_load_tail(self, req: SwaReqMeta, sl: SwaLoadSpec) -> bool:
        if not sl.pages:
            self._warn_rate_limited(
                "swa:nopages",
                "[SWA-HYBRID] no SWA pages for the tail load, req=%s; it is prefilled instead",
                req.req_id,
            )
            return False
        pool, client, _ = self._registered()
        ppo, obj_bytes = self._swa_pages_per_object, self._swa_object_bytes
        objects = _objects(sl.pages, ppo)
        keys = tail_keys(
            self._namespace, self._rank, self._world, sl.digest, len(objects)
        )
        # an object whose pages are all held already (the claimed HBM hit) is not read
        needed = [i for i, obj in enumerate(objects) if any(obj)]
        stream = self._in_place_stream()
        window = max(1, pool.window("load", self.load_workers))
        t0 = time.perf_counter()
        for lo in range(0, len(needed), window):
            idx = needed[lo : lo + window]
            refusal = self._load_refusal(client)
            if refusal is not None:
                self._warn_rate_limited(
                    "swa:distrust",
                    "[SWA-HYBRID] tail load refused (%s), req=%s",
                    refusal,
                    req.req_id,
                )
                return False
            slots = pool.acquire("load", len(idx))
            t_get = time.perf_counter()
            try:
                codes = client.get(
                    [keys[i] for i in idx],
                    [s.ptr for s in slots],
                    [obj_bytes] * len(idx),
                )
            except CallRefused:
                pool.release(slots)
                return False
            except Exception:
                pool.quarantine(slots, reason="a tail get raised")
                raise
            secs = time.perf_counter() - t_get
            bad = [c for c in codes if c != obj_bytes]
            if bad:
                self._settle(pool, slots, codes, secs)
                self._warn_rate_limited(
                    "swa:get",
                    "[SWA-HYBRID] tail get failed (%s), req=%s; it is prefilled instead",
                    bad[0],
                    req.req_id,
                )
                return False
            part = [objects[i] for i in idx]
            try:
                stage = torch.empty(
                    len(idx) * obj_bytes, dtype=torch.uint8, device=self._codec.device
                )
                with torch.cuda.stream(stream):
                    for i, slot in enumerate(slots):
                        stage[i * obj_bytes : (i + 1) * obj_bytes].copy_(
                            slot.tensor[:obj_bytes], non_blocking=True
                        )
                    self._swa_unpack(stage, part)
                atom_lmcache_staging.fence_submitted_work(stream)
            except BaseException:
                self._release_once_device_idle(pool, slots)
                raise
            pool.release(slots)
            self._swa_stats["get_bytes"] += obj_bytes * len(idx)
        refusal = self._load_refusal(client)
        if refusal is not None:
            return False
        if self._profile_enabled():
            logger.info(
                "[SWA-HYBRID] tail loaded rank=%s req=%s boundary=%d objects=%d/%d total_ms=%.1f",
                self._rank,
                req.req_id,
                sl.boundary_tokens,
                len(needed),
                len(objects),
                (time.perf_counter() - t0) * 1000,
            )
        return True


# ======================================================================================================================================
# scheduler side
# ======================================================================================================================================
class MuseSwaScheduler(MooncakeStoreOffloadScheduler):
    """`MooncakeStoreOffloadScheduler` that arranges the SWA tail (saves, loads, the joint boundary) when the hybrid KV layout is on."""

    _step_meta_type = MuseSwaOffloadMetadata

    def __init__(self, config: Any) -> None:
        super().__init__(config)
        self._swa_on = swa_hybrid_enabled(config)
        self._swa_image = False
        self._swa_wants = (
            {}
        )  # image hash -> the tail waiting for that image (`_on_windows_filed`)
        self._swa_tail_ops = {}  # lease operation -> (image hash, digest, time leased)
        self._swa_tails: OrderedDict[bytes, float] = (
            OrderedDict()
        )  # boundaries whose tail every rank stored
        self._swa_tail_index = _TailIndex(self._swa_tails)
        self._swa_pending: dict[Any, tuple[bytes, float]] = (
            {}
        )  # save operation -> (digest, hold time)
        self._swa_inflight: set[bytes] = set()
        self._swa_policy: SupersededImages | None = None
        self._swa_policy_configured = False
        self._swa_removed_parents = {}
        self._swa_back_blocks = 0
        self._swa_stuck: frozenset = frozenset()
        # tail windows pinned ahead of their save (request id -> (digest, hold time)); see `_prehold_tails`
        self._swa_pre: dict[str, tuple[bytes, float]] = {}
        self._swa_pre_missed: set[str] = (
            set()
        )  # requests whose pre-hold found the window gone or the slots full: their save tries once more
        self._swa_load_digest: dict[str, bytes] = (
            {}
        )  # request id -> the tail its load restores (also the policy's in-flight load map)
        # request id -> tails it resumed from, and tail digest -> boundary tokens at which its window lives
        self._swa_resumed: OrderedDict[str, _TailResume] = OrderedDict()
        self._swa_boundaries: OrderedDict[bytes, int] = OrderedDict()
        self._swa_ttl = float(self._store_cfg.save_abandon_timeout_s) + 10.0
        self.swa_stats = {
            "tail_saves": 0,
            "tail_saved": 0,
            "tail_failed": 0,
            "tail_skipped_dup": 0,
            "tail_skipped_hold": 0,
            "cap_calls": 0,
            "cap_hits": 0,
            "cap_zero": 0,
            "loads": 0,
            "load_no_tail": 0,
            "load_no_pages": 0,
            "tail_dropped_on_fail": 0,
            "tail_dropped_on_check": 0,
            "tail_reclaimed": 0,
            "tail_grace_queued": 0,
            "tail_grace_cancelled": 0,
            "pre_held": 0,
            "pre_miss": 0,
            "pre_used": 0,
            "pre_expired": 0,
            "pre_gone": 0,
            # tails read out of window images: asked for (`img_wanted`), leased, and how a want ended without a lease
            "img_filed": 0,
            "img_wanted": 0,
            "img_dup": 0,
            "img_offgrid": 0,
            "img_leased": 0,
            "img_lost": 0,
            "img_expired": 0,
            "img_deferred": 0,
            "img_wants_now": 0,
            "img_leases_now": 0,
            "img_peak_leases": 0,
            "img_stuck_leases": 0,
        }

    def bind_block_manager(self, block_manager) -> None:
        super().bind_block_manager(block_manager)
        if self._swa_on and getattr(block_manager, "swa", None) is not None:
            self.install_hit_cap_hook(self._swa_hit_cap)
            # A joint load (KV with a draft ring's image) resumes at one boundary for both: the image is not enough there
            block_manager.host_window_ok = self._host_window_ok
            self._swa_back_blocks = getattr(block_manager.swa, "back_blocks", 0)
            self._configure_swa_reclaim()
            # Tails this process did not save (a restart, another engine on the Store) are found by key in the KV lookup's RPC
            backend = getattr(self._lookup_client, "backend", None)
            if backend is not None and hasattr(backend, "window_probe"):
                from atom.kv_transfer.offload import config as offcfg

                policy = self._swa_policy
                backend.window_probe = StoreTailProbe(
                    self._namespace,
                    offcfg.lmcache_replica_world_size(self._config),
                    lambda digest: digest in self._swa_tails,
                    lambda digest: digest in self._swa_inflight,
                    retired=(
                        (lambda digest: digest in policy.retired)
                        if policy is not None
                        else None
                    ),
                )
            logger.info(
                "[SWA-HYBRID] offload scheduler: hit cap by SWA tail index installed (chunk %d)",
                self.chunk_size,
            )
            # With the window checkpoint the tails are read out of the images: no save pins a window of the SWA pool (the pool is not sized for holds)
            if getattr(block_manager, "swa_checkpoints", None) is not None and bool(
                getattr(self._config, "swa_tail_from_image", True)
            ):
                self._swa_image = True
                block_manager.swa_tail_hook = self._on_windows_filed
                logger.info(
                    "[SWA-HYBRID] offload scheduler: Store tails are read out of the window images (up to %d leased at once)",
                    _TAIL_INFLIGHT_MAX,
                )
            elif getattr(
                self._config, "swa_window_checkpoint_spec", None
            ) is not None and bool(getattr(self._config, "swa_tail_from_image", True)):
                # the runner planned the SWA pool without holds for the saves, and the block manager kept no checkpoints (a pool too small for the floor of images)
                logger.error(
                    "[SWA-HYBRID] the SWA pool was planned without holds for the Store tails, but the window checkpoints are off: the held-window tails "
                    "may exhaust the pool; start with --no-swa-tail-from-image"
                )
        else:
            self._swa_on = False

    @property
    def _swa(self):
        return self._block_manager.swa

    def _sync_swa_policy_stats(self) -> None:
        policy = self._swa_policy
        if policy is None:
            return
        self.swa_stats.update(
            tail_reclaimed=policy.images_retired,
            tail_grace_queued=policy.images_grace_queued,
            tail_grace_cancelled=policy.images_grace_cancelled,
        )

    def _configure_swa_reclaim(self) -> None:
        if self._swa_policy_configured:
            return
        self._swa_policy_configured = True
        enabled = store_drop_superseded_enabled(
            self._config, label="[SWA-HYBRID] SWA tails"
        )
        self._swa_policy = (
            SupersededImages(
                grace_seconds=SUPERSEDED_GRACE_S,
                defer_loads=True,
                inflight_loads=self._swa_load_digest,
            )
            if enabled
            else None
        )
        self._sync_swa_policy_stats()

    def _swa_set_boundary(self, key: bytes, boundary: int) -> None:
        self._swa_boundaries[key] = int(boundary)
        self._swa_boundaries.move_to_end(key)
        while len(self._swa_boundaries) > RETENTION_CAP:
            self._swa_boundaries.popitem(last=False)

    def _swa_note_resume(self, seq, digest: bytes, boundary: int = 0) -> None:
        """`seq` resumed from the tail `digest` at `boundary` tokens (bounded)."""
        policy = self._swa_policy
        if policy is None:
            return
        sid = str(seq.id)
        resume = self._swa_resumed.get(sid)
        if resume is None or resume.seq_token != id(seq):
            self._swa_resumed[sid] = _TailResume(id(seq), {digest}, digest)
            counted = False
        else:
            counted = digest in resume.keys
            resume.keys.add(digest)
            resume.last = digest
        self._swa_resumed.move_to_end(sid)
        while len(self._swa_resumed) > RETENTION_CAP:
            self._swa_resumed.popitem(last=False)
        if boundary > 0:
            self._swa_set_boundary(digest, boundary)
        policy.resumed(self._swa_tail_index, digest, counted=not counted)

    def _swa_resumed_for(self, seq) -> bytes | None:
        resume = self._swa_resumed.get(str(seq.id))
        return (
            resume.last if resume is not None and resume.seq_token == id(seq) else None
        )

    def _swa_tail_parent(self, seq, boundary: int, new_digest: bytes) -> bytes | None:
        if self._swa_policy is None:
            return None
        old = self._swa_resumed_for(seq)
        return old if old not in (None, new_digest) and old in self._swa_tails else None

    def _anchor_hash(self, seq, digest: bytes) -> int | None:
        boundary = self._swa_boundaries.get(digest, 0)
        hbs, toks = self._block_manager.hash_block_size, seq.token_ids
        if boundary <= 0 or hbs <= 0 or boundary % hbs or len(toks) < boundary:
            return None
        chain = chained_block_hashes(toks, hbs, 0, boundary // hbs, int(seq.cache_seed))
        return chain[-1] if chain else None

    def _swa_page_shared(self, block_id: int, own: bool) -> bool:
        return self._block_manager.swa.page_ref_count(block_id) > int(own)

    def _hbm_shared(self, h: int, seq) -> bool:
        bm = self._block_manager
        bid = bm.kv.lookup(h)
        if bid >= 0:
            own = seq is not None and bid in seq.block_table
            if bm.kv.block(bid).ref_count > int(own):
                return True
            if self._swa_page_shared(bid, seq is not None):
                return True
        if bm.swa_checkpoints is not None:
            record = bm.swa_checkpoints.store.records.get(
                bm.swa_checkpoints.store.lookup(h)
            )
            if record is not None and record.restores > 1:
                return True
        paged = bm.paged_state_checkpoints
        return paged is not None and paged.restored_more_than_once(h)

    def _grace_check(self, seq, parent: bytes, anchor_hash):
        first = [seq]

        def check() -> bool:
            live = first.pop() if first else None
            h = anchor_hash if live is None else self._anchor_hash(live, parent)
            return h is not None and self._hbm_shared(h, live)

        return check

    def _swa_tail_stored(self, digest: bytes, ok: bool) -> None:
        policy = self._swa_policy
        if policy is None:
            return
        removed_parent = self._swa_removed_parents.pop(digest, None)
        if not ok:
            return
        policy.stored(self._swa_tail_index, digest)
        if removed_parent is not None:
            parent, seq, boundary = removed_parent
            if boundary:
                self._swa_set_boundary(digest, boundary)
            shared = self._grace_check(seq, parent, self._anchor_hash(seq, parent))
            policy.superseded(self._swa_tail_index, parent, digest, shared_check=shared)
            self._swa_resumed.pop(str(seq.id), None)
        policy.drain_due(self._swa_tail_index)
        self._sync_swa_policy_stats()

    def _swa_tail_pages(self) -> int:
        return self._swa_back_blocks or self._swa.back_blocks

    # -- joint boundary ----------------------------------------------------------------------------------------------------------------
    def _digest(self, hashes: bytes, boundary: int) -> bytes:
        c = boundary // self.chunk_size
        return hashes[(c - 1) * DIGEST_BYTES : c * DIGEST_BYTES]

    def _adopt_found_tails(self, seq) -> None:
        """The tails the KV lookup of `seq` found in the Store join the index, as if this process had saved them;
        the known tails that lookup verified gone leave it."""
        client = self._lookup_client
        if client is None:
            return
        backend = client.backend
        take_dropped = getattr(backend, "take_dropped_windows", None)
        dropped = set(take_dropped(str(seq.id))) if take_dropped is not None else set()
        if dropped:
            self.swa_stats["tail_dropped_on_check"] += sum(
                self._swa_tails.pop(d, None) is not None for d in dropped
            )
        policy = self._swa_policy
        retired = policy.retired if policy is not None else ()
        for digest in backend.take_found_windows(str(seq.id)):
            if digest in dropped or digest in retired:
                continue
            if digest not in self._swa_tails:
                self.swa_stats["tail_found"] = self.swa_stats.get("tail_found", 0) + 1
            self._swa_tails[digest] = time.monotonic()
            self._swa_tails.move_to_end(digest)
        while len(self._swa_tails) > _TAIL_INDEX_MAX:
            self._swa_tails.popitem(last=False)

    def _host_window_ok(self, seq, boundary: int) -> bool:
        """Whether the Store holds the SWA tail of `seq`'s prompt at `boundary` tokens: a chunk boundary whose tail every rank stored."""
        digest = self._held_tail(seq, boundary)
        if digest is not None:
            self._swa_note_resume(seq, digest, boundary)
            return True
        return False

    def _held_tail(self, seq, boundary: int) -> bytes | None:
        """The digest of the SWA tail of `seq`'s prompt at `boundary` tokens, None if the index has none there."""
        if boundary <= 0 or boundary % self.chunk_size:
            return None
        digest = self._digest(prompt_chunk_hashes(seq, self.chunk_size), boundary)
        return digest if digest in self._swa_tails else None

    def _tail_boundary(self, seq) -> int:
        """The chunk boundary whose tail a prompt's save carries: its last full chunk, short of the prompt's final block, which no hit covers
        (a prompt that ends on a chunk boundary puts its state class's prompt-end anchor a chunk below it, `BlockManager._record_checkpoint_end`,
        and a joint load resumes at one boundary for the state and the window)."""
        # With a state class (the draft ring) the tail is saved where the state's image is: the prompt-end anchor (`BlockManager._record_checkpoint_end`).
        # The two formulas differ for a prompt whose last block starts just past a chunk boundary (a quarter to a half of them), and then no boundary
        # held both the image and the tail: a conversation's next turn found no joint boundary and recomputed its whole context.
        anchor = int(getattr(seq, "swa_tail_anchor", 0) or 0)
        if anchor > 0 and anchor % self.chunk_size == 0:
            return anchor
        prompt = int(seq.num_prompt_tokens)
        last_block = (
            -(-prompt // self.virtual_block_size) - 1
        ) * self.virtual_block_size
        return (min(prompt, last_block) // self.chunk_size) * self.chunk_size

    def _swa_hit_cap(self, seq, hit: int) -> int:
        """The rightmost chunk boundary <= `hit` whose SWA tail is on the host (0: none, the host hit cannot be resumed from)."""
        self.swa_stats["cap_calls"] += 1
        self._adopt_found_tails(seq)
        hashes = prompt_chunk_hashes(seq, self.chunk_size)
        chunks = min(int(hit) // self.chunk_size, len(hashes) // DIGEST_BYTES)
        tails = self._swa_tails
        for c in range(chunks, 0, -1):
            digest = hashes[(c - 1) * DIGEST_BYTES : c * DIGEST_BYTES]
            if digest in tails:
                self._swa_note_resume(seq, digest, c * self.chunk_size)
                self.swa_stats["cap_hits"] += 1
                return c * self.chunk_size
        self.swa_stats["cap_zero"] += 1
        return 0

    # -- saves -------------------------------------------------------------------------------------------------------------------------
    def _build_save_request(
        self, seq, saved, aligned, operation, block_ids, is_last_prefill
    ):
        req = super()._build_save_request(
            seq, saved, aligned, operation, block_ids, is_last_prefill
        )
        if not self._swa_on or req is None or self._swa_image:
            return req  # (with the images the tail is not part of a chunk save: `_on_windows_filed`)
        chunk = self.chunk_size
        # The save that first reaches the boundary carries the tail (it may reach past it when one save takes the whole prompt)
        boundary = self._tail_boundary(seq)
        if not 0 < boundary <= aligned or saved >= boundary:
            if saved >= boundary > 0:
                self._swa_drop_pre(str(seq.id))
            return req
        hashes = prompt_chunk_hashes(seq, chunk)
        digest = self._digest(hashes, boundary)
        if digest in self._swa_tails or digest in self._swa_inflight:
            self.swa_stats["tail_skipped_dup"] += 1
            self._swa_drop_pre(str(seq.id))
            return req
        k = boundary // self.virtual_block_size
        if k > len(block_ids):
            return req
        now = time.monotonic()
        pre = self._swa_pre.get(str(seq.id))
        pages = None
        if pre is not None and pre[0] == digest:
            # the window was pinned when the request passed the boundary, ahead of this save (which can come a minute later, behind the saves queued)
            pages = self._swa.rekey_hold(("pre", str(seq.id)), operation)
            del self._swa_pre[str(seq.id)]
            if pages is not None:
                self.swa_stats["pre_used"] += 1
        if pages is None:
            pages = self._swa.hold_window(operation, block_ids, k, now)
        if pages is None:
            self.swa_stats["tail_skipped_hold"] += 1
            if (
                self.swa_stats["tail_skipped_hold"] <= 40
            ):  # which window blocks were gone, and whether the request had already finished (a late save)
                po, nb = self._swa._page_of, self._swa.back_blocks
                present = "".join(
                    "1" if po.get(block_ids[i]) is not None else "0"
                    for i in range(max(0, k - nb), k)
                )
                logger.info(
                    "[SWA-HYBRID] tail hold miss seq=%s boundary=%d k=%d window(low->high)=%s finished=%s hit=%d prompt=%d holds=%d "
                    "computed=%d aligned=%d saved=%d table=%d held=%d released=%s status=%s",
                    seq.id,
                    boundary,
                    k,
                    present,
                    getattr(seq, "_offload_finished_block_ids", None) is not None,
                    int(getattr(seq, "prefix_cache_hit_tokens", 0) or 0),
                    int(seq.num_prompt_tokens),
                    len(self._swa._holds),
                    int(getattr(seq, "num_cached_tokens", 0) or 0),
                    aligned,
                    saved,
                    len(block_ids),
                    len(self._swa._held.get(seq.id, ())),
                    getattr(seq, "_offload_released", None),
                    getattr(seq, "status", None),
                )
            return req
        parent = self._swa_tail_parent(seq, boundary, digest)
        if parent is not None:
            self._swa_removed_parents[digest] = (parent, seq, boundary)
        self._swa_pending[operation] = (digest, now)
        self._swa_inflight.add(digest)
        self.swa_stats["tail_saves"] += 1
        return _as_swa_meta(
            req,
            swa_save=SwaSaveSpec(
                digest=digest, boundary_tokens=boundary, pages=tuple(pages)
            ),
        )

    # -- tails read out of window images -----------------------------------------------------------------------------------------------
    def _on_windows_filed(self, seq, filed) -> None:
        """`BlockManager.swa_tail_hook`: the finishing request `seq` has its windows held as images (or asked for) under `filed`'s `(boundary blocks, hash)`.
        The one at the tail boundary is the tail's source: a want under the image's hash, leased once the image is READY (`_lease_tail_images`).  A boundary the
        image is not at (the tail's is the state anchor, `_tail_boundary`; where that is off the chunk grid the two differ) gets no tail.
        """
        boundary = self._tail_boundary(seq)
        policy = self._swa_policy
        if boundary > 0:
            match = [
                (k, h) for k, h in filed if k * self.virtual_block_size == boundary
            ]
            self.swa_stats["img_filed"] += len(filed)
            if match:
                digest = self._digest(
                    prompt_chunk_hashes(seq, self.chunk_size), boundary
                )
                resumed = self._swa_tail_parent(seq, boundary, digest)
                for _k, h in match:
                    if (
                        digest in self._swa_tails
                        or digest in self._swa_inflight
                        or any(w.digest == digest for w in self._swa_wants.values())
                    ):
                        self.swa_stats["img_dup"] += 1
                        continue
                    self._swa_wants[h] = _TailWant(
                        digest, boundary, time.monotonic(), resumed, seq
                    )
                    self.swa_stats["img_wanted"] += 1
                while len(self._swa_wants) > _TAIL_WANTS_MAX:
                    self._swa_wants.pop(next(iter(self._swa_wants)))
                    self.swa_stats["img_expired"] += 1
            else:
                self.swa_stats["img_offgrid"] += 1
        if policy is not None:
            self._swa_resumed.pop(str(seq.id), None)

    def _lease_tail_images(self, meta) -> None:
        """Lease the READY images the wants wait for (at most `_TAIL_INFLIGHT_MAX` out at once, oldest want first) and hand their units to the workers."""
        now = time.monotonic()
        self._swa_stuck = frozenset(
            op
            for op, (_h, _d, t) in self._swa_tail_ops.items()
            if now - t >= _TAIL_OP_TTL_S
        )
        self.swa_stats["img_wants_now"] = len(self._swa_wants)
        self.swa_stats["img_leases_now"] = len(self._swa_tail_ops)
        self.swa_stats["img_stuck_leases"] = len(self._swa_stuck)
        if not self._swa_wants:
            return
        ckpt = self._block_manager.swa_checkpoints
        for h in list(self._swa_wants):
            want = self._swa_wants[h]
            fate = ckpt.fate(h)
            if fate == "ready":
                if len(self._swa_tail_ops) >= _TAIL_INFLIGHT_MAX:
                    self.swa_stats["img_deferred"] += 1
                    break
                got = ckpt.lease_source(h)
                if got is None:  # another lease of the hash is out: a later pass
                    continue
                op, units = got
                del self._swa_wants[h]
                self._swa_tail_ops[op] = (h, want.digest, now)
                if want.resumed is not None:
                    self._swa_removed_parents[want.digest] = (
                        want.resumed,
                        want.seq,
                        want.boundary_tokens,
                    )  # (parent, seq, boundary)
                self._swa_inflight.add(want.digest)
                store = SwaTailStore(
                    op, want.digest, want.boundary_tokens, tuple(map(int, units))
                )
                meta.swa_tail_stores.append(store)
                self.swa_stats["img_leased"] += 1
                self.swa_stats["tail_saves"] += 1
                self.swa_stats["img_peak_leases"] = max(
                    self.swa_stats["img_peak_leases"], len(self._swa_tail_ops)
                )
            elif (
                fate == "none"
            ):  # the image was dropped for want of units, or evicted before it was READY
                del self._swa_wants[h]
                self.swa_stats["img_lost"] += 1
            elif now - want.since >= _TAIL_WANT_TTL_S:
                del self._swa_wants[h]
                self.swa_stats["img_expired"] += 1

    def has_pending_work(self) -> bool:
        policy = self._swa_policy
        return (
            len(self._swa_tail_ops) > len(self._swa_stuck)
            or bool(policy is not None and policy.has_removes())
            or super().has_pending_work()
        )

    def connector_completion(self, completion):
        if completion.channel == SWA_TAIL_SOURCE_CHANNEL:
            if completion.operation_id in self._swa_tail_ops:
                self._block_manager.swa_checkpoints.release_source(
                    completion.operation_id
                )
            return None
        if completion.channel == SWA_TAIL_STORED_CHANNEL:
            tail_op = self._swa_tail_ops.pop(completion.operation_id, None)
            if tail_op is None:
                return None  # a report of a lease this scheduler no longer has
            _h, digest, _t = tail_op
            self._block_manager.swa_checkpoints.settle_source(completion.operation_id)
            self._swa_inflight.discard(digest)
            if completion.succeeded:
                self._swa_tails[digest] = time.monotonic()
                self._swa_tails.move_to_end(digest)
                while len(self._swa_tails) > _TAIL_INDEX_MAX:
                    self._swa_tails.popitem(last=False)
                self.swa_stats["tail_saved"] += 1
            else:
                self.swa_stats["tail_failed"] += 1
            self._swa_tail_stored(digest, completion.succeeded)
            return None
        if completion.channel != SWA_SAVE_CHANNEL:
            return super().connector_completion(completion)
        operation = completion.operation_id
        pending = self._swa_pending.pop(operation, None)
        if pending is None:
            return (
                None  # expired or unknown: the hold is gone, so the tail is not trusted
            )
        digest, _ = pending
        self._swa_inflight.discard(digest)
        self._swa.release_hold(operation)
        if completion.succeeded:
            self._swa_tails[digest] = time.monotonic()
            self._swa_tails.move_to_end(digest)
            while len(self._swa_tails) > _TAIL_INDEX_MAX:
                self._swa_tails.popitem(last=False)
            self.swa_stats["tail_saved"] += 1
        else:
            self.swa_stats["tail_failed"] += 1
        self._swa_tail_stored(digest, completion.succeeded)
        return None

    def _swa_drop_pre(self, sid: str) -> None:
        if self._swa_pre.pop(sid, None) is not None and self._swa.release_hold(
            ("pre", sid)
        ):
            self.swa_stats["pre_expired"] += 1

    def _prehold_tails(self, now: float) -> None:
        """Pin each request's tail window as soon as the request has computed up to its tail boundary, not when the save that carries it is emitted.

        The save follows the request's earlier chunk saves and the saves queued ahead of them (a minute or more under a replay's prefill load) while
        the window's pages do not wait: the request's next turn finishing first supersedes them, a block recycled invalidates them, and the hold then
        found a window with its oldest blocks gone (a third of the tails were never saved). A pre-hold is a hold like the save's own and goes
        to it (`rekey_hold`); one that no save takes (a request that retired first, a boundary the KV save already passed) expires with the others.
        """
        pre = self._swa_pre
        tracker = self._save_tracker
        # A pre-hold is a bet that the save comes soon. Behind a backlog (a warm-up's worth of prompts queued for the Store, minutes of lag) it would pin
        # the SWA pool for nothing, so they are few (`_PRE_SLOTS`) and short-lived (`_PRE_TTL_S`), and given back as soon as the save cannot carry the tail
        # (the request is gone, its saved frontier passed the boundary, another request saved the same tail).
        for sid in list(pre):
            digest, t = pre[sid]
            entry = tracker.get(sid)
            gone = entry is None
            if (
                gone
                or now - t >= _PRE_TTL_S
                or entry[1] >= self._tail_boundary(entry[0])
                or digest in self._swa_tails
            ):
                if self._swa.release_hold(("pre", sid)):
                    self.swa_stats["pre_gone" if gone else "pre_expired"] += 1
                del pre[sid]
        if self._swa_pre_missed:
            self._swa_pre_missed.intersection_update(tracker)
        if len(pre) >= _PRE_SLOTS:
            return
        for sid, entry in list(tracker.items()):
            if sid in pre or sid in self._swa_pre_missed:
                continue
            if len(pre) >= _PRE_SLOTS:
                break
            seq, saved = entry
            boundary = self._tail_boundary(seq)
            if (
                boundary <= 0
                or saved >= boundary
                or self._save_computed_tokens(seq) < boundary
            ):
                continue
            digest = self._digest(prompt_chunk_hashes(seq, self.chunk_size), boundary)
            if digest in self._swa_tails or digest in self._swa_inflight:
                continue
            block_ids = getattr(seq, "_offload_finished_block_ids", None)
            if block_ids is None:
                block_ids = seq.block_table
            k = boundary // self.virtual_block_size
            if k > len(block_ids) or any(
                b < 0 for b in block_ids[max(0, k - self._swa.back_blocks) : k]
            ):
                continue  # a finished request's table is gone: its save finds the window through the late source
            if self._swa.hold_window(("pre", sid), block_ids, k, now) is None:
                self.swa_stats["pre_miss"] += 1
                self._swa_pre_missed.add(
                    sid
                )  # not retried every step; its save tries once more
                continue
            pre[sid] = (digest, now)
            self.swa_stats["pre_held"] += 1

    def build_connector_meta(self):
        if self._swa_on and not self._swa_image:
            self._prehold_tails(time.monotonic())
        if self._swa_on and self._swa_pending:
            now = time.monotonic()
            expired = [
                op
                for op, (_, t) in self._swa_pending.items()
                if now - t >= self._swa_ttl
            ]
            for op in expired:
                digest, _ = self._swa_pending.pop(op)
                self._swa_inflight.discard(digest)
                self._swa_removed_parents.pop(digest, None)
            if expired:
                self._swa.expire_holds(now, self._swa_ttl)
        meta = super().build_connector_meta()
        if self._swa_on and self._swa_image:
            self._lease_tail_images(meta)
        policy = self._swa_policy
        if policy is not None:
            policy.drain_due(self._swa_tail_index)
            if removes := policy.take_removes():
                pages = self._swa_tail_pages()
                meta.swa_tail_removes = [(d, pages) for d in removes]
            self._sync_swa_policy_stats()
        return meta

    # -- loads -------------------------------------------------------------------------------------------------------------------------
    def _keys_beside_chunks(self, seq, spec, leased=()) -> list[str]:
        """The tail at the load's boundary, whose lease its renewal renews too: the lookup's may have run out in the wait."""
        keys = super()._keys_beside_chunks(seq, spec, leased)
        if self._swa_on:
            digest = self._held_tail(seq, int(spec.lmcache_cached_tokens))
            if digest is not None and digest not in leased:
                keys += self._lookup_client.backend.window_probe.tail(digest)
        return keys

    def _build_load_request(self, seq, load_spec, load_operation, transfer_end):
        req = super()._build_load_request(seq, load_spec, load_operation, transfer_end)
        if not self._swa_on:
            return req
        boundary = int(load_spec.lmcache_cached_tokens)
        digest = self._held_tail(seq, boundary)
        self.swa_stats["loads"] += 1
        if digest is None:
            self.swa_stats["load_no_tail"] += 1
            return _as_swa_meta(
                req,
                swa_load=SwaLoadSpec(digest=b"", boundary_tokens=boundary, pages=()),
            )
        policy = self._swa_policy
        self._swa_note_resume(seq, digest, boundary)
        k = boundary // self.virtual_block_size
        try:
            pages = self._swa.reserve_for_load(seq.id, seq.block_table, k)
        except Exception:  # SwaPoolExhausted: the load fails, the request prefills
            logger.exception(
                "[SWA-HYBRID] cannot reserve SWA pages for the tail load of %s", seq.id
            )
            self.swa_stats["load_no_pages"] += 1
            pages = []
        self._swa_tails.move_to_end(digest)
        if policy is not None:
            policy.load_started(self._swa_tail_index, digest, token=str(seq.id))
        else:
            self._swa_load_digest[str(seq.id)] = digest
        return _as_swa_meta(
            req,
            swa_load=SwaLoadSpec(
                digest=digest, boundary_tokens=boundary, pages=tuple(pages)
            ),
        )

    def load_finished(self, req_id):
        done = super().load_finished(req_id)
        if done is not False:
            rid = req_id_of(req_id)
            digest = self._swa_load_digest.pop(rid, None)
            if digest is not None and (policy := self._swa_policy) is not None:
                policy.load_done(self._swa_tail_index, digest, token=str(rid))
                policy.drain_due(self._swa_tail_index)
                self._sync_swa_policy_stats()
        return done

    def load_failed(self, req_id):
        failed = super().load_failed(req_id)
        if failed is not False:
            rid = req_id_of(req_id)
            digest = self._swa_load_digest.pop(rid, None)
            if digest is not None:
                if self._swa_tails.pop(digest, None) is not None:
                    self.swa_stats["tail_dropped_on_fail"] += 1
                if (policy := self._swa_policy) is not None:
                    policy.load_done(self._swa_tail_index, digest, token=str(rid))
                    policy.drain_due(self._swa_tail_index)
                    self._sync_swa_policy_stats()
        return failed


class MuseSwaStateConnector(MooncakeStoreStateConnector, MuseSwaMooncakeConnector):
    """The worker of an engine with Muse Spark's hybrid KV layout and a draft ring on the Store's state tier: the state tier's hooks first, then
    the SWA tail's, then the Store's."""

    # The state tier's classes turn early block release off ("never run under a joint KV-and-state load"); this stack saves the ring as an image
    # from PAGE units, which no request block backs, so a finished request's blocks are released at once and only the unsaved suffix is leased
    # (`ChunkedOffloadScheduler.protected_block_ids`) as on the hybrid layout alone. Without it every finished request keeps all its blocks, and its
    # SWA window pages, until its saves end: a save backlog pins the SWA pool (`SwaPoolExhausted`) and the hits of the conversations whose tails it evicts.
    _supports_early_block_release = True


class MuseSwaStateScheduler(MooncakeStoreStateScheduler, MuseSwaScheduler):
    """The scheduler of an engine with the hybrid layout and a state tier."""

    _supports_early_block_release = True  # as `MuseSwaStateConnector`
    _superseded_grace_s = SUPERSEDED_GRACE_S


__all__ = [
    "SWA_SAVE_CHANNEL",
    "MuseSwaMooncakeConnector",
    "MuseSwaScheduler",
    "MuseSwaStateConnector",
    "MuseSwaStateScheduler",
    "SwaLoadSpec",
    "SwaReqMeta",
    "SwaSaveSpec",
]
