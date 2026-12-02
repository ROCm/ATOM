# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Worker side of a KV-store offload, whatever the store.

Everything but the transport is the dense offload's: the executors and the
per-step producer fence (``start_load_kv``), the completion reports, the block
GPU connector and the codec of the layout the server resolves to. A packed
chunk moves through:

* save: KV blocks --pack, copy--> a slot of the registered transfer pool
  --``client.put``--> the store;
* load: store --``client.get``--> a pool slot --copy, unpack--> KV blocks.

The pool is in the worker GPU's HBM: the store's transport reads and writes
GPU memory directly, and no byte passes through host memory.

A load is pipelined: each load thread holds up to two windows of slots
(``_LOAD_WINDOWS_PER_THREAD``), and the get of one runs while the unpack of
the one before it is still on the device. Where the unpacks run --
the forward's stream or a copy stream of the thread's own -- and what orders
them is `TierCopyStream`'s; a window's slots return to the pool only once its
unpack is done, and a load reports, done or failed, only once every unpack it
enqueued is. The load region holds the same number of slots on every PP stage
(`_fewest_across_stages`), so every stage needs the same windows for a
request, whatever its chunk's size.

Completion protocol, per worker and operation:

* A save ends in exactly one store terminal (``_record_store_terminal``,
  directly or through ``_record_save_failure``). A failure once every GPU read
  of the save has finished -- a failed put, a pool with no slot left, the
  source read deadline -- also claims the source quiescent and reports the
  chunks it never read as source-safe, so the scheduler may retry at once and
  every PP stage reports the same per-chunk set. On the serial path an
  exception from the GPU copy claims neither: it propagates, and ``_guard``
  reports the failure without the quiescent claim. A pipelined save instead
  first waits for its native puts, then, only if a fresh device fence proves
  the source idle, claims the source quiescent and reports source-safe every
  chunk below the lowest one read (on the staged path that can repeat a group
  already reported before a later one raised; the aggregators drop repeats).
* A chunk the store already holds when a save reaches its window is neither
  read nor put: it is source-safe at once and counts as stored, so a save
  whose every chunk was held ends in a success like any other.
* A load ends in exactly one of done or failed, all-or-nothing. Where PP
  stages push (``stages_push_load_terminals``), that terminal goes to the PP
  head's kv_status socket as it lands, or to this stage's poll when the head's
  pipe is full; a load that raises still reports through the poll (``_guard``).
* A slot returns to the pool only once no GPU or store access can still reach
  it. One a store transfer or a GPU copy may still reach is quarantined for
  good, and the pool's memory then outlives the worker (``pool.close``).
* A put that leaves its slot quarantined may also still write store memory
  the store has since given to another key: from then on the worker loads
  nothing from the store, and marks it as the backend can
  (``_distrust_store``). Before every get, and after a load's last one, it
  asks whether it still may (``_load_refusal``).

:class:`KVStoreOffloadConnector` is that loop. A backend subclasses it with
its client, its settings, its startup probe, how it reads its client's
answers (``_put_chunks`` / ``_settle_put``, ``_get_chunks`` /
``_get_failure``) and how it marks a store it no longer trusts.
"""

from __future__ import annotations

import hashlib
import logging
import threading
import time
from collections import Counter, OrderedDict
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import Future
from contextlib import nullcontext
from functools import partial
from typing import Any

import numpy as np
import torch

from atom.distributed.pp_transport import (
    PPKVStatusPusher,
    stages_push_load_terminals,
)
from atom.kv_transfer.disaggregation.types import (
    KVConnectorOutput,
    SaveOperationId,
    SaveSourceGroupId,
)
from atom.kv_transfer.offload import atom_lmcache_staging
from atom.kv_transfer.offload._block_gpu_connector import (
    _DEFAULT_GPU_STAGING_BYTES,
    BlockGPUConnector,
)
from atom.kv_transfer.offload._offload_common import pp_aware_rank_and_world
from atom.kv_transfer.offload.dense.connector import DenseOffloadConnector
from atom.kv_transfer.offload.kv_store.client import CallRefused, KVStoreClient
from atom.kv_transfer.offload.kv_store.keys import DIGEST_BYTES, chunk_keys
from atom.kv_transfer.offload.kv_store.pool import (
    Slot,
    SlotPoolExhausted,
    TransferSlotPool,
    pool_allocation_bytes,
    slot_stride,
)
from atom.kv_transfer.offload.kv_store.save_pipeline import (
    MAX_BATCH_CHUNKS,
    Sender,
    SettlementTransaction,
    StreamStopped,
)
from atom.kv_transfer.offload.kv_store.scheduler import (
    monotonic_clock_id,
    require_monotonic_clock_id,
)
from atom.kv_transfer.offload.metadata import LMCacheOffloadMetadata, LMCacheReqMeta
from atom.kv_transfer.offload.tier_copy_stream import TierCopyStream
from atom.utils import envs

logger = logging.getLogger("atom")

# Seconds between two summaries of a worker's store traffic.
_STATS_LOG_INTERVAL_S = 60.0
# Seconds between two warnings of one kind; failures repeat while a store or
# fabric is unhealthy, and their count is in the next warning and the
# [OFFLOAD-STORE-STATS] line.
_WARNING_INTERVAL_S = 30.0
# A save stops reading its source blocks this long (at most) before the
# scheduler may reclaim them; see `_source_read_deadline`.
_MAX_SOURCE_READ_MARGIN_S = 60.0
# Windows of the load region one load thread holds at once: the one its get
# fills while the unpack of the one before it runs on the device.
_LOAD_WINDOWS_PER_THREAD = 2
# KV verify: chunk digests kept per worker, oldest dropped.
_KV_VERIFY_DIGESTS_MAX = 1 << 20
# KV verify outcomes, in the order [OFFLOAD-STORE-STATS] prints them.
_KV_VERIFY_OUTCOMES = (
    "kv_verify_ok",
    "kv_verify_server_mismatch",
    "kv_verify_dest_mismatch",
    "kv_verify_unknown",
)


def _digest_bytes(data: np.ndarray) -> int:
    """A 64-bit digest of a host byte array."""
    try:
        import xxhash
    except ImportError:  # pragma: no cover - the image ships xxhash
        return int.from_bytes(hashlib.blake2b(data, digest_size=8).digest(), "little")
    return xxhash.xxh64(data).intdigest()


def _host_bytes(tensors: list[torch.Tensor], stream: Any) -> np.ndarray:
    """The bytes of ``tensors`` (flat uint8), in order, on the host.

    A device's are copied on ``stream`` into one pinned buffer and waited for
    by that stream's own event, never by the forward's.
    """
    flat = [t.reshape(-1) for t in tensors]
    if flat[0].device.type != "cuda":
        return torch.cat(flat).numpy()
    host = torch.empty(
        sum(int(t.numel()) for t in flat), dtype=torch.uint8, pin_memory=True
    )
    with torch.cuda.device(flat[0].device), torch.cuda.stream(stream):
        at = 0
        for t in flat:
            host[at : at + t.numel()].copy_(t, non_blocking=True)
            at += t.numel()
        done = atom_lmcache_staging.mark_submitted_work(stream)
    atom_lmcache_staging.wait_marked_work(done)
    return host.numpy()


def _staging_buffer_bound() -> int:
    """Bytes each staging buffer of the block GPU connector may hold.

    Windows whose slots are scattered go through it, one buffer per copy
    thread, allocated after the KV cache is sized. A bound from settings alone,
    not from the KV geometry, is one ``kv_budget_reserve_bytes`` can hold back.
    """
    bound = envs.OFFLOAD_GPU_STAGING_MAX_BYTES
    return _DEFAULT_GPU_STAGING_BYTES if bound is None else int(bound)


def _tp_group():
    from aiter.dist.parallel_state import get_tp_group

    return get_tp_group()


def _pp_group():
    from aiter.dist.parallel_state import get_pp_group

    return get_pp_group()


def _fewest_across_stages(config: Any, count: int | None, what: str) -> int:
    """The smallest ``count`` any PP stage of this engine passes in.

    Collective over the PP group's CPU group, which holds one rank per stage:
    every stage's worker calls it once, at the same point of its
    registration. A stage that could not compute its count passes None, and
    then every stage raises alike -- one raising alone would leave the others
    waiting here. Without PP, or without a distributed run (a single-process
    test), the stage's own count.

    Raises:
        RuntimeError: A stage passed None.
    """
    pp_size = int(getattr(config, "pipeline_parallel_size", 1) or 1)
    counts = [count]
    if pp_size > 1 and torch.distributed.is_initialized():
        try:
            group = _pp_group()
        except Exception as exc:  # noqa: BLE001  # no PP group: this stage alone
            logger.warning(
                "KV store offload: no PP group to agree the %s on (%r); this "
                "stage sizes it alone, and stages may need different windows",
                what,
                exc,
            )
        else:
            counts = [None] * group.world_size
            torch.distributed.all_gather_object(counts, count, group=group.cpu_group)
    missing = [stage for stage, value in enumerate(counts) if value is None]
    if missing:
        raise RuntimeError(
            f"KV store offload: PP stage(s) {missing} could not size their "
            f"{what} (see their own error); every stage stops"
        )
    return min(int(value) for value in counts)


class _LoadJob:
    """One load on its way (`KVStoreOffloadConnector._do_load_req`): its
    windows whose unpacks are still on the device, its outcome once its last
    get is done, and what its profile line reports.

    ``future`` is set once nothing the load enqueued can still touch HBM.
    """

    def __init__(self, req: LMCacheReqMeta, first: int, end: int, t_total0: float):
        self.req = req
        self.first = first
        self.end = end
        self.t_total0 = t_total0
        self.t_sealed = 0.0
        self.future: Future = Future()
        self.lock = threading.Lock()
        # Windows handed to the reaper and not yet done.
        self.in_flight = 0
        # No window is added any more (`_seal_load_job`).
        self.sealed = False
        # The thread raised: `_guard` reported it, the reaper only frees slots.
        self.abandoned = False
        self.copy_failed = False
        self.failure: str | None = None
        self.detail: str | None = None
        self.stream_mode = "forward"
        self.windows_run = self.windows_overlapped = self.slot_waits = 0
        self.loaded_chunks = self.in_place_windows = self.keys = 0
        self.get_ms = self.unpack_ms = 0.0


def _tail_first_windows(start: int, end: int, size: int) -> list[range]:
    """``[start, end)`` in windows of ``size`` chunks, the highest first."""
    windows = []
    high = end
    while high > start:
        low = max(start, high - size)
        windows.append(range(low, high))
        high = low
    return windows


def _stream_chunks(
    segments: Iterable[tuple[range, bool, list[str], float | None]],
    batch_chunks: int,
    reserve: Callable[[], None],
) -> Iterator[tuple[range, bool, list[str], float | None]]:
    """Split each segment into batches, highest first, reusing its lookup.

    ``reserve`` runs before each batch the store does not hold is yielded.
    """
    for segment, held, keys, lookup_ms in segments:
        for run in _tail_first_windows(segment.start, segment.stop, batch_chunks):
            if not held:
                reserve()
            offset = run.start - segment.start
            yield run, held, keys[offset : offset + len(run)], lookup_ms
            lookup_ms = None


def _head_first_windows(start: int, end: int, size: int) -> list[range]:
    """``[start, end)`` in windows of ``size`` chunks, the lowest first."""
    return [range(low, min(end, low + size)) for low in range(start, end, size)]


def _held_runs(window: range, held: list[bool]) -> list[tuple[range, bool]]:
    """``window`` in maximal runs of chunks alike in ``held``, the highest first.

    ``held[i]`` is chunk ``window[i]``'s.
    """
    runs: list[tuple[range, bool]] = []
    high = window.stop
    while high > window.start:
        state = held[high - 1 - window.start]
        low = high - 1
        while low > window.start and held[low - 1 - window.start] == state:
            low -= 1
        runs.append((range(low, high), state))
        high = low
    return runs


class KVStoreOffloadConnector(DenseOffloadConnector):
    """Offload worker whose tier is an external KV store, reached directly.

    A subclass sets the class attributes below and implements the hooks that
    raise ``NotImplementedError``.
    """

    # How logs name the backend.
    LABEL = "KV store offload"
    # The backend's transfer pool (a `TransferSlotPool` naming the backend).
    POOL_CLASS: type[TransferSlotPool] = TransferSlotPool
    # Whether the copies stage on the forward's stream (`set_forward_stream`)
    # instead of side streams of their own. Offload kernels on a side stream
    # run concurrently with the forward, and on ROCm a forward kernel that
    # needs every CU co-resident (a persistent kernel) can then wait for CUs
    # those kernels hold while they wait for it: the engine hangs. A backend
    # turns this off only where it has shown not to.
    STAGES_ON_FORWARD_STREAM = True
    # Whether the copies run on a copy stream of each copying thread's own
    # instead (`TierCopyStream`), the thread's current stream: no load or save
    # thread then enqueues anything on the forward's stream. A load's unpacks
    # are ordered after the forwards queued before its dispatch by a
    # device-side event wait, not behind every forward queued since; a save's
    # packs after its producer fence, as on any stream. A backend answers
    # through `_tier_copy_streams`.
    TIER_COPY_STREAMS = False

    @classmethod
    def _tier_copy_streams(cls) -> bool:
        """Whether this worker's copies run on its threads' own copy streams."""
        return cls.TIER_COPY_STREAMS

    @classmethod
    def _load_worker_count(cls, config: Any) -> int:
        """Load threads of this worker (``OFFLOAD_LOAD_WORKERS``)."""
        return envs.OFFLOAD_LOAD_WORKERS

    @classmethod
    def _kv_verify_enabled(cls) -> bool:
        """Whether this worker checks every chunk it loads against the bytes
        it packed under that key (`_remember_chunk_digests`,
        `_verify_window`); a backend's debug switch."""
        return False

    def _init_worker_common(self, config, *, load_workers=None, **kwargs) -> None:
        if load_workers is None:
            load_workers = self._load_worker_count(config)
        super()._init_worker_common(config, load_workers=load_workers, **kwargs)

    def __init__(self, config: Any) -> None:
        super().__init__(config)
        kvc = getattr(config, "kv_transfer_config", {}) or {}
        self._store_cfg = self._parse_store_config(kvc)
        self._check_engine_compatibility(self._store_cfg, config)
        self._require_monotonic_clock_id()
        self.chunk_size = self._store_cfg.chunk_tokens
        self._client: KVStoreClient | None = None
        self._pool: TransferSlotPool | None = None
        self._gpu_connector: BlockGPUConnector | None = None
        self._namespace: str | None = None
        self._world = 1
        # Where load terminals go instead of this stage's KV poll, if anywhere.
        self._load_terminal_pusher: PPKVStatusPusher | None = None
        self._chunk_bytes = 0
        self._stats_lock = threading.Lock()
        # Whether one-run windows are copied in place; see `register_kv_caches`.
        self._in_place = False
        # Per copy thread: the stream its in-place packs and unpacks run on.
        self._in_place_tls = threading.local()
        self._next_stats_log_at = 0.0
        self._next_warning_at: dict[str, float] = {}
        self._suppressed_warnings: Counter = Counter()
        # Per save: the windows looked up, and the chunks put and found held.
        self._save_counts: Counter = Counter()
        # Per load window: windows got, those whose get ran while an earlier
        # unpack was still on the device, and those that waited for slots;
        # and the milliseconds loads waited, after their last get, for their
        # unpacks to be done (`_do_load_req`).
        self._load_counts: Counter = Counter()
        self._load_complete_ms = 0.0
        # Where load unpacks run; set at registration.
        self._copy_streams: TierCopyStream | None = None
        # The backend's KV verify (`_kv_verify_enabled`): the digest of the
        # first bytes this worker packed under each chunk key, oldest dropped.
        self._kv_verify = self._kv_verify_enabled()
        self._kv_verify_digests: OrderedDict[str, int] = OrderedDict()
        # Why this worker loads nothing from the store any more, once it does
        # not: its own put (`_distrust_store`) or the backend's mark of it.
        self._store_distrusted: str | None = None
        batch = self._save_batch_chunks = envs.ATOM_STORE_SAVE_BATCH_CHUNKS
        if not 0 <= batch <= MAX_BATCH_CHUNKS:
            raise ValueError(f"ATOM_STORE_SAVE_BATCH_CHUNKS needs 0-{MAX_BATCH_CHUNKS}")
        if batch and self.save_workers > 1:
            # `Sender.preparing` is one flag for the worker: a second save
            # thread would leak a credit or trip `assert self.preparing`.
            raise ValueError(
                "ATOM_STORE_SAVE_BATCH_CHUNKS needs one save thread "
                "(OFFLOAD_COPY_WORKERS=1)"
            )
        self._sender = Sender(self) if self._save_batch_chunks else None
        if self._sender is not None:  # the serial path keeps `_do_save_req` as is
            self._do_save_req = self._do_save_pipelined
        timeout = self._store_cfg.save_abandon_timeout_s
        self._source_read_window_s = timeout - min(
            _MAX_SOURCE_READ_MARGIN_S, timeout / 5
        )

    # -- the backend ------------------------------------------------------
    @classmethod
    def _parse_store_config(cls, kv_transfer_config: Any) -> Any:
        """The backend's parsed settings (``chunk_tokens``, pool sizes,
        ``save_abandon_timeout_s`` and its own)."""
        raise NotImplementedError

    @staticmethod
    def _check_engine_compatibility(store_cfg: Any, config: Any) -> None:
        """Refuse an engine the backend does not serve."""
        raise NotImplementedError

    @staticmethod
    def _require_monotonic_clock_id() -> str:
        return require_monotonic_clock_id()

    def _build_codec(
        self, kv_caches: Any, transfer_tensors: Any, num_blocks: int | None
    ) -> Any:
        """The codec of the layout the server resolves to."""
        raise NotImplementedError

    def _store_namespace(self) -> str:
        """This server's key namespace."""
        raise NotImplementedError

    def _select_endpoint(self, device: torch.device) -> Any:
        """What the client connects to, before anything is allocated."""
        raise NotImplementedError

    def _endpoint_log(self, endpoint: Any) -> str:
        """How the registration log names ``endpoint``."""
        raise NotImplementedError

    def _open_client(self, endpoint: Any) -> KVStoreClient:
        """A connected client of ``endpoint``."""
        raise NotImplementedError

    def _stop_client_users(self) -> bool:
        """Stop the backend's own users of the client; whether none is still
        inside a call (the client may then be closed)."""
        return True

    def _client_kept_open(self) -> None:
        """Called by `close` when `_stop_client_users` says the client is busy."""

    def _probe_store(
        self,
        client: KVStoreClient,
        pool: TransferSlotPool,
        namespace: str,
        rank: int,
    ) -> None:
        """Send one chunk through the store and compare it back, or raise."""
        raise NotImplementedError

    def _store_marked(self, client: KVStoreClient, endpoint: Any) -> bool:
        """Whether the store is marked as one no client may load from.

        Raises when that cannot be told: registration then fails.
        """
        return False

    def _refuse_loads_from_startup_mark(self, endpoint: Any) -> None:
        """Load nothing more from a store `_store_marked` found marked."""
        raise NotImplementedError

    def _put_chunks(
        self,
        client: KVStoreClient,
        req: LMCacheReqMeta,
        run: range,
        keys: list[str],
        slots: list[Slot],
    ) -> Any:
        """Put chunks ``run`` of ``req`` from ``slots`` under ``keys``.

        Returns whatever `_settle_put` reads. Raises :class:`CallRefused`
        when nothing was sent; anything else it raises leaves the slots
        quarantined and the store distrusted.
        """
        raise NotImplementedError

    def _settle_put(
        self,
        pool: TransferSlotPool | SettlementTransaction,
        slots: list[Slot],
        answer: Any,
    ) -> str | None:
        """Release or quarantine a put's slots; why it failed, None if stored."""
        raise NotImplementedError

    def _get_chunks(
        self, client: KVStoreClient, keys: list[str], slots: list[Slot]
    ) -> Any:
        """Get ``keys`` into ``slots``; whatever `_get_failure` reads.

        Raises like `_put_chunks`; anything but :class:`CallRefused` leaves
        the slots quarantined.
        """
        raise NotImplementedError

    def _get_failure(
        self, pool: TransferSlotPool, slots: list[Slot], answer: Any
    ) -> str | None:
        """Why a get did not read every chunk whole, None when it did.

        On a failure the slots are released or quarantined here; on a success
        they stay leased for the unpack.
        """
        raise NotImplementedError

    def _distrust_store(self, why: str) -> None:
        """Load nothing more from the store after a put that may still write.

        Calls `_refuse_loads` and marks the store as the backend can.
        """
        raise NotImplementedError

    def _load_refusal(self, client: KVStoreClient) -> str | None:
        """Why this worker may not load from its store now; None when it may."""
        raise NotImplementedError

    # -- sizing and lifecycle --------------------------------------------
    @classmethod
    def _transfer_extra_bytes(cls, config: Any) -> int:
        """Bytes the transfer pool carves past its slots for the backend's own
        transfers (`TransferSlotPool.extra_view`), registered with them."""
        return 0

    @classmethod
    def kv_budget_reserve_bytes(cls, config: Any) -> int:
        """HBM this worker allocates once the KV cache is sized.

        The transfer slot pool, which `register_kv_caches` allocates (its
        extra region included), and a staging buffer per save and load thread
        (the widths `_init_worker_common` gives the executors), each at most
        `_staging_buffer_bound`.
        """
        kvc = getattr(config, "kv_transfer_config", {}) or {}
        cfg = cls._parse_store_config(kvc)
        threads = envs.OFFLOAD_COPY_WORKERS + cls._load_worker_count(config)
        return (
            pool_allocation_bytes(
                cfg.save_pool_bytes,
                cfg.load_pool_bytes,
                cls._transfer_extra_bytes(config),
            )
            + threads * _staging_buffer_bound()
        )

    def close(self) -> None:
        """Join the executors, then release the GPU connector, pool and client.

        With the save pipeline the sender first gets a bounded wait to drain.
        Saves still queued, and the running one at its next batch, then end
        as failed (``StreamStopped``); batches already submitted are still put.
        The executors are joined either way, which waits for every save to
        drain its puts -- a native put that never returns blocks here, as on
        main. A sender that had not drained gets a second bounded wait; only a
        lookup queued ahead for a window its save never reached can still be
        there. If it is, the GPU connector, pool and client all stay open and
        ``_stop_client_users`` is skipped (``ModelRunner.exit`` calls
        ``close`` once).
        """
        drained = True
        if self._sender is not None:
            for executor in (self._save_executor, self._load_executor):
                executor.shutdown(wait=False)
            drained = self._sender.close()
        super().close()
        # The load threads are joined: complete the unpacks they enqueued
        # (their slots back, their loads reported) before the pool goes.
        copies = getattr(self, "_copy_streams", None)
        if copies is not None:
            copies.close()
        # The unpacks are complete too: no terminal is still on its way out.
        pusher, self._load_terminal_pusher = self._load_terminal_pusher, None
        if pusher is not None:
            pusher.close()
        if not drained and not self._sender.close():
            logger.warning(
                "%s: the save sender is still busy; resources stay open",
                self.LABEL,
            )
            return
        # A backend's own call still inside the client keeps it open: closing
        # it would pull it from under the call.
        client_idle = self._stop_client_users()
        gpu_connector, self._gpu_connector = self._gpu_connector, None
        if gpu_connector is not None:
            gpu_connector.close()
        pool, self._pool = self._pool, None
        if pool is not None:
            pool.close()
        client, self._client = self._client, None
        if client is not None and client_idle:
            client.close()
        elif client is not None:
            self._client_kept_open()

    # The stream the forward runs on: seeded at registration, then reported
    # before each forward by `RapidServeModelRunner`, the one runner that picks
    # a stream per forward (`RapidServeModelRunner.prefill_forward`). Stays
    # None for a backend that stages on side streams.
    _forward_stream: Any = None

    def set_forward_stream(self, stream: Any) -> None:
        if stream is not None and self.STAGES_ON_FORWARD_STREAM:
            self._forward_stream = stream

    def register_kv_caches(
        self, kv_caches: dict, transfer_tensors=None, num_blocks: int | None = None
    ) -> None:
        # The model runner's thread: its current stream is the forward's. The
        # first load is dispatched before the first forward reports its stream.
        if torch.cuda.is_available():
            self.set_forward_stream(torch.cuda.current_stream())
        rank, world = pp_aware_rank_and_world(self._config, _tp_group())
        self._rank = rank
        self._world = world
        self._load_terminal_pusher = self._open_load_terminal_pusher()
        cfg = self._store_cfg
        gpu_connector = None
        try:
            # Scheduler blocks, threaded from the model runner. MLA stores its
            # KV token-major, so the codec cannot infer the count from
            # shape[0]. The dense codec reads kv_caches. M3 and V4.1 read the
            # PAGE region map. V4.1 also requires the replay contract; its
            # state is not stored.
            self._codec = self._build_codec(kv_caches, transfer_tensors, num_blocks)
            namespace = self._store_namespace()
            device = self._codec.device
            endpoint = self._select_endpoint(device)
            gpu_connector = BlockGPUConnector(
                self._codec,
                self.block_size,
                chunk_size=self.chunk_size,
                virtual_block_size=self.virtual_block_size,
                source_safe_callback=self._source_group_safe,
                max_staging_bytes=_staging_buffer_bound(),
                # Staged on the stream the copying thread pinned -- the
                # forward's, or a load thread's copy stream -- unless the
                # backend opts out (`STAGES_ON_FORWARD_STREAM`).
                compute_stream_provider=(
                    self._pinned_copy_stream if self.STAGES_ON_FORWARD_STREAM else None
                ),
            )
            stage_load_slots = cfg.load_pool_bytes // slot_stride(
                gpu_connector.gpu_staging_chunk_bytes
            )
        except BaseException:
            # The other stages wait in the agreement below for this one: tell
            # them, then raise this stage's own error.
            if gpu_connector is not None:
                gpu_connector.close()
            try:
                _fewest_across_stages(self._config, None, "load region")
            except RuntimeError:
                pass
            raise
        try:
            # Every stage moves the same chunks of a request, so every stage's
            # load region holds the same number of them: as many as the stage
            # with the largest chunk fits in ``load_pool_bytes``. The others
            # allocate less than the budget reserves; none allocates more.
            load_slots = _fewest_across_stages(
                self._config, stage_load_slots, "load region"
            )
        except BaseException:
            gpu_connector.close()
            raise
        client = pool = None
        try:
            client = self._open_client(endpoint)
            pool = self.POOL_CLASS(
                device=device,
                chunk_bytes=gpu_connector.gpu_staging_chunk_bytes,
                save_bytes=cfg.save_pool_bytes,
                load_bytes=cfg.load_pool_bytes,
                client=client,
                extra_bytes=self._transfer_extra_bytes(self._config),
                load_slots=load_slots,
            )
            self._probe_store(client, pool, namespace, rank)
            marked = self._store_marked(client, endpoint)
        except BaseException:
            client_idle = self._stop_client_users()
            if pool is not None:
                pool.close()
            if client is not None and client_idle:
                client.close()
            gpu_connector.close()
            raise
        if marked:
            self._refuse_loads_from_startup_mark(endpoint)
        self._gpu_connector = gpu_connector
        self._client = client
        self._pool = pool
        self._namespace = namespace
        self._chunk_bytes = gpu_connector.gpu_staging_chunk_bytes
        # A window whose slots are one run of the pool is a chunk-major buffer
        # the codec fills or drains with one kernel; the block GPU connector
        # instead stages it 48 MB at a time, with a copy per chunk and a
        # stream handshake per group, each a GIL round trip against the
        # forward thread. A codec with ``supports_strided_restore`` (the
        # DSV4/M3 PAGE codec) also restores a run of padded slots in place;
        # saves into padded slots still stage. The fused kernel exists only on
        # the GPU.
        self._in_place = self._codec.has_fused_chunk_major_staging
        self._copy_streams = TierCopyStream(
            device,
            dedicated=self._tier_copy_streams(),
            forward_stream=lambda: self._forward_stream,
        )
        self._next_stats_log_at = time.monotonic() + _STATS_LOG_INTERVAL_S
        load_window = pool.window(
            "load", self.load_workers, windows_per_thread=_LOAD_WINDOWS_PER_THREAD
        )
        logger.info(
            "%s worker rank=%d world=%d: namespace=%s %s "
            "bytes_per_block=%d chunk=%d chunk_bytes=%d "
            "pool=%s save_slots=%d load_slots=%d gpu_staging_buffer_bytes=%d "
            "save=%s load=%s save_workers=%d load_workers=%d "
            "load_window_chunks=%d load_windows_per_thread=%d load_stream=%s "
            "pool_hbm_bytes=%d (save %d, load %d, extra %d; "
            "load_pool_bytes %d reserved)",
            self.LABEL,
            rank,
            world,
            namespace,
            self._endpoint_log(endpoint),
            self._codec.bytes_per_block,
            self.chunk_size,
            self._chunk_bytes,
            pool.device,
            pool.capacity("save"),
            pool.capacity("load"),
            gpu_connector.gpu_staging_buffer_bytes,
            self._do_save,
            self._do_load,
            self.save_workers,
            self.load_workers,
            load_window,
            _LOAD_WINDOWS_PER_THREAD,
            self._copy_streams.mode,
            pool.nbytes,
            pool.capacity("save") * pool.slot_stride,
            pool.capacity("load") * pool.slot_stride,
            pool.extra_bytes,
            cfg.load_pool_bytes,
        )

    def _pinned_copy_stream(self) -> Any:
        """The stream the calling copy thread pinned for its transfer
        (`_pin_in_place_stream`, `_pin_load_stream`), else the forward's."""
        pinned = getattr(self._in_place_tls, "pinned", None)
        return self._forward_stream if pinned is None else pinned

    # -- per-step (RPC thread): only enqueue, never copy ------------------
    def start_load_kv(self, metadata) -> None:
        if isinstance(metadata, LMCacheOffloadMetadata):
            # The source read deadline of a save counts from its dispatch, not
            # from whenever a save thread gets to it; see
            # `_source_read_deadline`. Placed here, once per save.
            received_at = time.monotonic()
            loads = []
            for req in metadata.requests:
                if req.save_spec is not None:
                    req._kv_store_dispatched_at = self._dispatch_time(req, received_at)
                if req.load_spec is not None and self._do_load:
                    loads.append(req)
            self._fence_load_dispatch(loads)
        super().start_load_kv(metadata)

    def _fence_load_dispatch(self, loads: list[LMCacheReqMeta]) -> None:
        """Give this step's loads one event behind every forward queued so far.

        On a copy stream a load's unpacks are ordered by it, device-side,
        after the forwards that may still touch its destination blocks (their
        previous owner's); see `TierCopyStream`. Here, on the thread that
        queues the forwards, before this step's forward is. A fence that
        cannot be recorded sends the step's loads to the forward's stream,
        which orders them by itself.
        """
        copies = self._copy_streams
        if not loads or copies is None or not copies.dedicated:
            return
        try:
            fence = copies.dispatch_fence()
        except Exception:  # noqa: BLE001  # the forward's stream orders them
            self._warn_rate_limited(
                "load:dispatch_fence",
                "%s: a load dispatch fence could not be recorded; this step's "
                "loads unpack on the forward's stream",
                self.LABEL,
                exc_info=True,
            )
            return
        for req in loads:
            req._load_dispatch_fence = fence

    def _dispatch_time(self, req: LMCacheReqMeta, received_at: float) -> float:
        """When the scheduler dispatched ``req``, on this worker's monotonic
        clock, or an instant no later: never a save younger than the
        scheduler counts it.

        The scheduler stamps it on its CLOCK_MONOTONIC, the clock its reclaim
        deadline runs on. On the scheduler's host that is this worker's clock
        too, shared by every process of the boot and moved by no wall-clock
        step: a save's age read off it is the age the scheduler counts. A PP
        stage on another host reads the stamp the PP head bounded for its
        host's clock (``dispatch_stamps``; `atom.distributed.pp_clock`), never
        later than the dispatch there, so the age it counts is never less.
        A save from another clock with no stamp for this one -- the head held
        no bound on this host yet -- has no age this worker can read, and one
        counted too short would let the save read blocks the scheduler already
        handed to other requests: the save is placed a whole read window
        before its receipt, so it reads nothing (and is retried). A save
        without a stamp counts from its receipt. Both sides refuse to start
        where the kernel does not name the boot (`require_monotonic_clock_id`),
        so the clock here is always named.
        """
        if req.dispatched_at is None:
            return received_at
        clock = monotonic_clock_id()
        if req.dispatch_clock == clock:
            stamp = req.dispatched_at
        else:
            stamp = (req.dispatch_stamps or {}).get(clock)
        if stamp is None:
            self._warn_rate_limited(
                "save:foreign_clock",
                "%s: req=%s was dispatched on another clock (boot %s; this "
                "worker's is %s) with no bound on this host's clock; its save "
                "reads nothing",
                self.LABEL,
                req.req_id,
                req.dispatch_clock,
                clock,
            )
            return received_at - self._source_read_window_s
        # On this clock a dispatch never comes after its receipt.
        return min(float(stamp), received_at)

    def _source_read_deadline(self, req: LMCacheReqMeta) -> float | None:
        """When a save must stop starting GPU reads of its source blocks.

        The scheduler reclaims the source of a save that has not reported for
        ``save_abandon_timeout_s``, counted from its dispatch, and hands the
        blocks to other requests. A save still queued then would pack their
        bytes under this prompt's keys -- a poisoned cache entry. Saves that
        reach a window past the deadline stop instead. The window counts from
        the dispatch too, not from when this worker received the save: a
        downstream PP stage receives it only after the forwards queued ahead
        of it, seconds later, maybe on another host (`_dispatch_time`). The
        margin covers the copy in flight, which finishes within milliseconds.
        """
        dispatched_at = getattr(req, "_kv_store_dispatched_at", None)
        if dispatched_at is None:
            return None
        return float(dispatched_at) + self._source_read_window_s

    # -- copy daemon threads ---------------------------------------------
    def _registered(
        self,
    ) -> tuple[TransferSlotPool, KVStoreClient, BlockGPUConnector]:
        if self._pool is None or self._client is None or self._gpu_connector is None:
            raise RuntimeError(f"{self.LABEL}: KV caches are not registered")
        return self._pool, self._client, self._gpu_connector

    def _window_keys(self, req: LMCacheReqMeta, window: range) -> list[str]:
        """This rank's store keys of the chunks of ``req`` in ``window``."""
        return chunk_keys(
            self._namespace,
            self._rank,
            self._world,
            req.chunk_hashes,
            window.start,
            window.stop,
        )

    def _save_segments(
        self,
        client: KVStoreClient,
        req: LMCacheReqMeta,
        windows: list[range],
    ) -> Iterator[tuple[range, bool, list[str], float | None]]:
        """``windows`` in runs of chunks the store holds or not, highest first.

        Per run: its chunks, whether the store holds them, their keys and the
        milliseconds the lookup took, on a window's first run only (None on
        the rest). One
        lookup per window, made when the save reaches it (under the pipeline
        the ``Lookahead`` client queues it one window earlier). Another request's
        save often stored a prefix already -- the scheduler's lookup counts
        only the prefix every rank holds, so a save starts below what this
        rank has -- and putting it again would pack and send bytes the store
        then drops. A lookup that fails, or a key it has no answer for, holds
        nothing: the chunk is put as it would be without a lookup. The client
        answers one code per key or raises (`KVStoreClient.exists`).
        """
        for window in windows:
            keys = self._window_keys(req, window)
            t0 = time.perf_counter()
            try:
                held = [answer == 1 for answer in client.exists(keys)]
            except Exception as exc:  # noqa: BLE001  # the window is put whole
                self._warn_rate_limited(
                    "save:exists_failed",
                    "%s: a save's lookup failed (%r), req=%s; its "
                    "chunks are put without one",
                    self.LABEL,
                    exc,
                    req.req_id,
                )
                held = [False] * len(window)
            lookup_ms = (time.perf_counter() - t0) * 1000
            with self._stats_lock:
                self._save_counts["lookups"] += 1
            for run, run_held in _held_runs(window, held):
                offset = run.start - window.start
                yield run, run_held, keys[offset : offset + len(run)], lookup_ms
                lookup_ms = None

    def _do_save_pipelined(self, req: LMCacheReqMeta, *, producer_event=None) -> None:
        """`_do_save_req` with the sender: on a failure, drain its native work first."""
        sender = self._sender
        sender.begin_request(req)
        try:
            KVStoreOffloadConnector._do_save_req(
                self, req, producer_event=producer_event
            )
        except BaseException as exc:  # drain native work first
            sender.release_preparing()
            sender.drain_request(req)
            if not isinstance(exc, Exception):
                raise
            self._warn_rate_limited(
                "save:stream_exception",
                "%s: a pipelined save failed (%r), req=%s; native work has drained",
                self.LABEL,
                exc,
                req.req_id,
                exc_info=True,
            )
            try:
                _synchronize(self._registered()[0].device)
            except Exception:  # noqa: BLE001  # a failed fence cannot free the source
                self._record_save_failure(req, source_quiescent=False)
            else:
                start = int(req.save_spec.skip_leading_tokens) // self.chunk_size
                end = len(req.chunk_hashes or b"") // DIGEST_BYTES
                read_from = sender.read_from(req)
                self._abort_save(
                    req, range(start, end if read_from is None else read_from)
                )
        finally:
            sender.forget_request(req)

    def _do_save_req(self, req: LMCacheReqMeta, *, producer_event=None) -> None:
        ss = req.save_spec
        assert ss is not None
        self._pin_save_stream(producer_event)
        t_total0 = time.perf_counter()
        chunk = self.chunk_size
        end = len(req.chunk_hashes or b"") // DIGEST_BYTES
        start = int(ss.skip_leading_tokens) // chunk
        if start >= end:
            self._record_store_terminal(req, True)
            return
        pool, client, gpu_connector = self._registered()
        deadline = self._source_read_deadline(req)
        windows = _tail_first_windows(
            start, end, pool.window("save", self.save_workers)
        )
        # The lowest chunk handed to the GPU or found held so far; [start,
        # read_from) is unread.
        read_from = end
        sender = self._sender
        failure = detail = None
        segments_run = put_bytes = in_place_segments = 0
        windows_reached = put_chunks = held_chunks = 0
        pack_ms = put_ms = exists_ms = 0.0
        t_store0 = time.perf_counter()
        segments = self._save_segments(
            client if sender is None else sender.lookahead(req, windows),
            req,
            windows,
        )
        if sender is not None:
            segments = _stream_chunks(
                segments, self._save_batch_chunks, partial(sender.reserve, req)
            )
        try:
            for segment, held, keys, lookup_ms in segments:
                if lookup_ms is not None:  # the first segment of a window
                    windows_reached += 1
                    exists_ms += lookup_ms
                if held:
                    # Already in the store: neither read nor put, and source-safe
                    # at once, highest first like the rest.
                    self._chunks_source_safe(req.save_operation, reversed(segment))
                    read_from = segment.start
                    held_chunks += len(segment)
                    continue
                try:
                    slots = pool.acquire("save", len(segment))
                except SlotPoolExhausted as exc:
                    failure, detail = "pool_exhausted", str(exc)
                    break
                # Checked after the wait for slots, right before the GPU read.
                if deadline is not None and time.monotonic() >= deadline:
                    pool.release(slots)
                    failure = "source_read_deadline"
                    detail = (
                        f"queued past {self._source_read_window_s:.0f}s, after which "
                        "the scheduler may reclaim the source blocks"
                    )
                    break
                segments_run += 1
                run = pool.contiguous_view(slots) if self._in_place else None
                t_pack0 = time.perf_counter()
                try:
                    if run is not None:
                        self._copy_in_place(
                            run,
                            segment,
                            req.block_ids,
                            pack=True,
                            producer_event=producer_event,
                        )
                    else:
                        with gpu_connector.track_save_source(req.save_operation):
                            gpu_connector.batched_from_gpu(
                                slots,
                                [index * chunk for index in segment],
                                [(index + 1) * chunk for index in segment],
                                block_ids=req.block_ids,
                                producer_event=producer_event,
                            )
                except BaseException:
                    self._release_once_device_idle(pool, slots)
                    raise
                pack_ms += (time.perf_counter() - t_pack0) * 1000
                # Both paths return after their final stream sync: no GPU work of
                # this segment still reads the source or writes the slots.
                if self._kv_verify:
                    self._remember_chunk_digests(keys, slots)
                read_from = segment.start
                if run is not None:
                    in_place_segments += 1
                    # Highest first, as the block GPU connector reports them.
                    self._chunks_source_safe(req.save_operation, reversed(segment))
                if sender is not None:
                    sender.submit(req, segment, keys, slots)
                    continue
                t_put0 = time.perf_counter()
                try:
                    answer = self._put_chunks(client, req, segment, keys, slots)
                except CallRefused as exc:
                    # Refused before the store had the call: nothing was sent.
                    pool.release(slots)
                    failure, detail = "put_refused", str(exc)
                    break
                except Exception as exc:  # noqa: BLE001  # reported below
                    pool.quarantine(slots, reason="a put raised")
                    self._distrust_store(f"a put raised {exc!r}")
                    failure, detail = "put_raised", repr(exc)
                    break
                put_ms += (time.perf_counter() - t_put0) * 1000
                put_chunks += len(slots)
                problem = self._settle_put(pool, slots, answer)
                if problem is not None:
                    failure, detail = "put_failed", problem
                    break
                put_bytes += self._chunk_bytes * len(slots)
        except StreamStopped as exc:  # the sender closed, or an earlier put failed
            failure, detail = "stream_stopped", str(exc)
        finally:
            if sender is not None:
                sender.note_read_from(req, read_from)
        if sender is not None:
            sender.release_preparing()
            completed = sender.drain_request(req)
            put_ms = completed.native_ms
            put_chunks = completed.returned_chunks
            put_bytes = self._chunk_bytes * completed.stored_chunks
            if completed.problem is not None and failure in (None, "stream_stopped"):
                failure, detail = completed.kind, completed.problem
        with self._stats_lock:
            self._save_counts["put_chunks"] += put_chunks
            self._save_counts["held_chunks"] += held_chunks
        store_ms = (time.perf_counter() - t_store0) * 1000
        if failure is not None:
            self._warn_rate_limited(
                f"save:{failure}",
                "%s: a save failed (%s: %s), req=%s; its "
                "remaining chunks are not stored",
                self.LABEL,
                failure,
                detail,
                req.req_id,
            )
        if self._profile_enabled():
            logger.info(
                "[OFFLOAD-SAVE-PROF] rank=%s req=%s toks=%d skip=%d chunks=%d "
                "held_chunks=%d put_chunks=%d windows=%d segments=%d "
                "in_place_segments=%d put_bytes=%d producer_fenced=%d "
                "exists_ms=%.2f pack_ms=%.2f put_ms=%.2f store_ms=%.2f "
                "total_ms=%.2f status=%s",
                self._rank,
                req.req_id,
                end * chunk,
                start * chunk,
                end - start,
                held_chunks,
                put_chunks,
                windows_reached,
                segments_run,
                in_place_segments,
                put_bytes,
                int(producer_event is not None and segments_run > 0),
                exists_ms,
                pack_ms,
                put_ms,
                store_ms,
                (time.perf_counter() - t_total0) * 1000,
                failure or "ok",
            )
        self._maybe_log_store_stats()
        # The terminal goes last: anything raising before it leaves one report
        # of the failure (`_guard` serially, `_do_save_pipelined` with the pipeline),
        # never a second terminal after a first.
        if failure is None:
            self._record_store_terminal(req, True)
        else:
            self._abort_save(req, range(start, read_from))

    def _abort_save(self, req: LMCacheReqMeta, unread: range) -> None:
        """End a save whose GPU reads have all finished, as a failure.

        Quiescent, and every chunk it never read is source-safe on this
        worker: the other stages report their chunks as their copies finish,
        and a stage that stopped early must report the same set, or those
        groups never reach their all-stage quorum.
        """
        self._chunks_source_safe(req.save_operation, unread)
        self._record_save_failure(req, source_quiescent=True)

    def _chunks_source_safe(
        self, operation: SaveOperationId, indices: Iterable[int]
    ) -> None:
        """Report chunks ``indices`` of a save source-safe, one group each."""
        chunk = self.chunk_size
        for index in indices:
            self._source_group_safe(
                SaveSourceGroupId(operation, ((index * chunk, (index + 1) * chunk),))
            )

    def _open_load_terminal_pusher(self) -> PPKVStatusPusher | None:
        """A PUSH to the PP head's kv_status socket, where stages push (else None)."""
        if not stages_push_load_terminals(self._config):
            return None
        pc = self._config.parallel_config
        return PPKVStatusPusher(pc.pipeline_parallel_rank, pc.pp_kv_status_addr)

    def _report_load_terminal(self, req: LMCacheReqMeta, ok: bool) -> None:
        """A load's one terminal: pushed to the PP head when a pusher is open and
        takes it, else kept for this stage's next KV poll (`get_finished`)."""
        completion = self._load_completion_id(req)
        with self._lock:
            if not ok:
                self._record_load_error_blocks(req)
            pusher = self._load_terminal_pusher
            if pusher is not None and pusher.try_send(
                KVConnectorOutput(finished_loading={completion})
                if ok
                else KVConnectorOutput(failed_loading={completion})
            ):
                return
            (self._done_load if ok else self._failed_load).add(completion)

    def _do_load_req(self, req: LMCacheReqMeta) -> None:
        """Get ``req``'s chunks window by window and enqueue their unpacks.

        Returns once its last unpack is enqueued, not once it is done: the
        copy reaper (`TierCopyStream.reaper`) releases each window's slots
        when its unpack is done, and reports the load, done or failed, only
        once every unpack it enqueued is (`_finish_load_job`). So the thread
        is never held by a copy or by the fence ordering it, and the get of a
        window runs while the unpacks of earlier ones -- this load's or the
        thread's previous loads' -- are still on the device. What holds a
        thread back is the load region: a thread waiting for slots holds none
        (every window it enqueued is the reaper's, which frees it with no
        help from any load thread), so threads sharing the region never
        deadlock.
        """
        ls = req.load_spec
        assert ls is not None
        hbm = int(ls.hbm_cached_tokens)
        lmc = int(ls.lmcache_cached_tokens)
        t_total0 = time.perf_counter()
        if lmc <= hbm:
            self._report_load_terminal(req, ok=True)
            return
        chunk = self.chunk_size
        end_tokens = (
            lmc if ls.transfer_end_tokens is None else int(ls.transfer_end_tokens)
        )
        first, end = hbm // chunk, end_tokens // chunk
        problem = None
        if hbm % chunk:
            problem = f"HBM prefix {hbm} is not chunk-aligned"
        elif end_tokens % chunk or end_tokens < lmc:
            problem = f"transfer end {end_tokens} does not cover {lmc} in chunks"
        elif len(req.chunk_hashes or b"") < end * DIGEST_BYTES:
            problem = "the request carries too few chunk digests"
        if problem is not None:
            logger.warning(
                "%s: cannot load req=%s hbm=%d lmc=%d chunk=%d: %s; re-prefill",
                self.LABEL,
                req.req_id,
                hbm,
                lmc,
                chunk,
                problem,
            )
            self._report_load_terminal(req, ok=False)
            return

        pool, client, gpu_connector = self._registered()
        copies = self._tier_copies()
        job = _LoadJob(req, first, end, t_total0)
        job.stream_mode = self._pin_load_stream(req, copies)
        # `wait_for_requests` (a preemption's fence) waits for the job's
        # last unpack, not only for this thread.
        self._track_job(req.req_id, job.future)
        # A whole window of slots for every window, a short last one too: the
        # region stays cut into whole windows, so every window is one run of
        # slots, unpacked in place by one kernel.
        window_slots = pool.window(
            "load", self.load_workers, windows_per_thread=_LOAD_WINDOWS_PER_THREAD
        )
        failure = detail = None
        current: list[Slot] | None = None
        try:
            for window in _head_first_windows(first, end, window_slots):
                # Checked before every get: a save thread may give up a put
                # while this load runs, and the store may be marked meanwhile.
                refusal = self._load_refusal(client)
                if refusal is not None:
                    failure, detail = "store_distrusted", refusal
                    break
                try:
                    current = pool.try_acquire("load", window_slots)
                    if current is None:
                        # Every window this thread enqueued is the reaper's:
                        # it waits holding none.
                        job.slot_waits += 1
                        current = pool.acquire("load", window_slots)
                except SlotPoolExhausted as exc:
                    failure, detail = "pool_exhausted", str(exc)
                    break
                used = current[: len(window)]
                job.windows_run += 1
                # An unpack (of this load or an earlier one) is still on the
                # device while this get runs: the pipeline at work.
                overlapped = copies.reaper.pending() > 0
                keys = self._window_keys(req, window)
                t_get0 = time.perf_counter()
                try:
                    answer = self._get_chunks(client, keys, used)
                except CallRefused as exc:
                    pool.release(current)
                    current = None
                    failure, detail = "get_refused", str(exc)
                    break
                except Exception as exc:  # noqa: BLE001  # reported below
                    # A get's late transfer writes only these slots: it reads
                    # the store's memory and writes none of it, so
                    # quarantining them is all it takes, unlike a put's
                    # (`_distrust_store`). The window's unused slots it never
                    # named go back.
                    pool.quarantine(used, reason="a get raised")
                    pool.release(current[len(used) :])
                    current = None
                    failure, detail = "get_raised", repr(exc)
                    break
                job.get_ms += (time.perf_counter() - t_get0) * 1000
                job.keys += len(keys)
                # All-or-nothing: an object of another size is another layout.
                problem = self._get_failure(pool, used, answer)
                if problem is not None:
                    pool.release(current[len(used) :])
                    current = None
                    failure, detail = "get_failed", problem
                    break
                job.windows_overlapped += overlapped
                t_unpack0 = time.perf_counter()
                stream, keep_alive = self._enqueue_unpack(
                    used, window, req.block_ids, gpu_connector, job
                )
                job.unpack_ms += (time.perf_counter() - t_unpack0) * 1000
                job.loaded_chunks += len(window)
                with job.lock:
                    job.in_flight += 1
                verify = (
                    (keys, window, req.block_ids, used) if self._kv_verify else None
                )
                try:
                    copies.complete_after(
                        stream,
                        partial(self._window_done, job, current, keep_alive, verify),
                    )
                except BaseException:
                    with job.lock:  # not handed over: the window is still ours
                        job.in_flight -= 1
                    raise
                current = None
            if failure is None:
                # And once after the last get: a mark placed while a get ran
                # is one the look before it missed, and that get may have
                # read what the given-up put wrote. The load fails, so
                # nothing it unpacked is used.
                refusal = self._load_refusal(client)
                if refusal is not None:
                    failure, detail = "store_distrusted", refusal
        except BaseException:
            # `_guard` reports the failure as soon as this raises: fence the
            # device first, so no unpack this load enqueued still writes the
            # blocks its prefill will write. The reaper frees their slots.
            job.abandoned = True
            self._release_once_device_idle(pool, current or [])
            self._seal_load_job(job)
            raise
        job.failure, job.detail = failure, detail
        self._seal_load_job(job)

    def _tier_copies(self) -> TierCopyStream:
        """Where this worker's load unpacks run (`register_kv_caches`); the
        forward's stream for a worker assembled without registering."""
        with self._stats_lock:
            if self._copy_streams is None:
                device = getattr(self._codec, "device", None) or self._pool.device
                self._copy_streams = TierCopyStream(
                    device,
                    dedicated=False,
                    forward_stream=lambda: self._forward_stream,
                    label=self.LABEL,
                )
            return self._copy_streams

    def _pin_load_stream(self, req: LMCacheReqMeta, copies: TierCopyStream) -> str:
        """Pin the stream this thread's unpacks of ``req`` run on, and say
        which: its own copy stream, ordered device-side after the forwards
        queued before ``req`` was dispatched (`_fence_load_dispatch`), or the
        forward's (`_pin_in_place_stream`), which orders them by itself."""
        fence = getattr(req, "_load_dispatch_fence", None)
        if copies.dedicated and fence is not None:
            stream = copies.stream()
            copies.order_after(stream, fence)
            self._in_place_tls.pinned = stream
            return copies.mode
        self._pin_in_place_stream()
        return "forward"

    def _pin_save_stream(self, producer_event: Any) -> None:
        """Pin the stream this thread's coming save packs on: its own copy
        stream, which every pack orders after ``producer_event`` device-side
        as any stream does, or -- with no such event, or no copy streams --
        the forward's (`_pin_in_place_stream`)."""
        copies = self._copy_streams
        if copies is not None and copies.dedicated and producer_event is not None:
            self._in_place_tls.pinned = copies.stream()
            return
        self._pin_in_place_stream()

    def _enqueue_unpack(
        self,
        used: list[Slot],
        window: range,
        block_ids: list[int],
        gpu_connector: BlockGPUConnector,
        job: _LoadJob,
    ) -> tuple[Any, Any]:
        """Enqueue the unpack of ``window`` from ``used`` into its KV blocks.

        Returns the stream to mark its end on, and what must outlive it; a
        stream of None means the copy is already done (the staging copy
        fences before it returns).
        """
        pool = self._pool
        chunk = self.chunk_size
        run = pool.contiguous_view(used) if self._in_place else None
        chunk_stride_bytes = None
        if run is None and self._in_place and self._codec.supports_strided_restore:
            run = pool.strided_view(used)
            if run is not None:
                chunk_stride_bytes = pool.slot_stride
        if run is None:
            gpu_connector.batched_to_gpu(
                used,
                [index * chunk for index in window],
                [(index + 1) * chunk for index in window],
                block_ids=block_ids,
            )
            return None, None
        stream, owner = self._enqueue_in_place_copy(
            run,
            window,
            block_ids,
            pack=False,
            chunk_stride_bytes=chunk_stride_bytes,
        )
        job.in_place_windows += 1
        return stream, (run, owner)

    def _window_done(
        self,
        job: _LoadJob,
        slots: list[Slot],
        keep_alive: Any,
        verify: Any,
        ok: bool,
    ) -> None:
        """The reaper: a window's unpack is done (or its wait failed). Its
        slots go back -- only once the device is idle if the wait failed --
        and the load reports once its last window is in. With KV verify on,
        the window is checked first, while its slots still hold what the
        store returned."""
        del keep_alive  # held until here: the unpack read it
        if ok and verify is not None:
            try:
                self._verify_window(*verify)
            except Exception:  # a check that fails says nothing of the load
                logger.exception("%s: a KV verify check raised", self.LABEL)
        if ok:
            self._pool.release(slots)
        else:
            self._release_once_device_idle(self._pool, slots)
        with job.lock:
            job.in_flight -= 1
            job.copy_failed |= not ok
            finished = job.sealed and job.in_flight == 0
        if finished:
            self._finish_load_job(job)

    def _seal_load_job(self, job: _LoadJob) -> None:
        """No window is added to ``job`` any more; report it now if none is
        still on the device, else its last `_window_done` will."""
        job.t_sealed = time.perf_counter()
        with job.lock:
            job.sealed = True
            finished = job.in_flight == 0
        if finished:
            self._finish_load_job(job)

    def _finish_load_job(self, job: _LoadJob) -> None:
        """Report a load once every unpack it enqueued is done: done, or
        failed (a get that failed, or a copy whose end could not be
        confirmed). A load whose thread raised was already reported by
        `_guard`; only its fence is lifted."""
        req = job.req
        try:
            if job.abandoned:
                return
            failure, detail = job.failure, job.detail
            if failure is None and job.copy_failed:
                failure, detail = (
                    "copy_unconfirmed",
                    "an unpack's end could not be waited for",
                )
            if failure is not None:
                self._warn_rate_limited(
                    f"load:{failure}",
                    "%s: a load failed (%s: %s), req=%s; it is prefilled instead",
                    self.LABEL,
                    failure,
                    detail,
                    req.req_id,
                )
            t_done = time.perf_counter()
            complete_ms = (t_done - job.t_sealed) * 1000 if job.t_sealed else 0.0
            with self._stats_lock:
                counts = self._load_counts
                counts["windows"] += job.windows_run
                counts["windows_overlapped"] += job.windows_overlapped
                counts["slot_waits"] += job.slot_waits
                self._load_complete_ms += complete_ms
            if self._profile_enabled():
                retrieve_ms = job.get_ms + job.unpack_ms
                total_bytes = job.loaded_chunks * self._chunk_bytes
                ls = req.load_spec
                logger.info(
                    "[OFFLOAD-LOAD-PROF] rank=%s req=%s hbm=%d lmc=%d retrieved=%d "
                    "status=%s chunks=%d windows=%d in_place_windows=%d "
                    "total_bytes=%d get_ms=%.2f unpack_ms=%.2f retrieve_ms=%.2f "
                    "total_ms=%.2f effective_gbps=%.2f get_calls=%d keys=%d "
                    "windows_overlapped=%d slot_waits=%d complete_ms=%.2f "
                    "load_stream=%s",
                    self._rank,
                    req.req_id,
                    int(ls.hbm_cached_tokens),
                    int(ls.lmcache_cached_tokens),
                    job.loaded_chunks * self.chunk_size,
                    failure or "ok",
                    job.end - job.first,
                    job.windows_run,
                    job.in_place_windows,
                    total_bytes,
                    job.get_ms,
                    job.unpack_ms,
                    retrieve_ms,
                    (t_done - job.t_total0) * 1000,
                    total_bytes / retrieve_ms / 1e6 if retrieve_ms > 0 else 0.0,
                    job.windows_run,
                    job.keys,
                    job.windows_overlapped,
                    job.slot_waits,
                    complete_ms,
                    job.stream_mode,
                )
            self._maybe_log_store_stats()
            # Last, for the reason `_do_save_req` gives.
            self._report_load_terminal(req, ok=failure is None)
        finally:
            job.future.set_result(None)

    # -- KV verify -----------------------------------------------------------
    def _remember_chunk_digests(self, keys: list[str], slots: list[Slot]) -> None:
        """Keep the digest of each chunk just packed into ``slots`` under its
        key: the first one only, as the store keeps the first put of a key.
        Read on the stream the pack ran on, after it."""
        data = _host_bytes([slot.tensor for slot in slots], self._in_place_stream())
        size = self._chunk_bytes
        with self._stats_lock:
            digests = self._kv_verify_digests
            for index, key in enumerate(keys):
                if key not in digests:
                    digests[key] = _digest_bytes(
                        data[index * size : (index + 1) * size]
                    )
            while len(digests) > _KV_VERIFY_DIGESTS_MAX:
                digests.popitem(last=False)

    def _verify_window(
        self, keys: list[str], window: range, block_ids: list[int], used: list[Slot]
    ) -> None:
        """Check a window whose unpack is done, chunk by chunk, against the
        digest of what this worker packed under its key: the bytes the store
        returned (still in ``used``), and its destination blocks packed back
        into the chunk layout. On the reaper's own stream, waited for there.

        A slot released or refilled before its unpack read it, or an unpack
        into the wrong blocks, is a destination mismatch.
        """
        stream = self._copy_streams.stream()
        returned = _host_bytes([slot.tensor for slot in used], stream)
        landed = self._repack_destination(window, block_ids, stream)
        size = self._chunk_bytes
        outcomes: Counter = Counter()
        for index, key in enumerate(keys):
            part = slice(index * size, (index + 1) * size)
            with self._stats_lock:
                expected = self._kv_verify_digests.get(key)
            got = _digest_bytes(returned[part])
            dest = None if landed is None else _digest_bytes(landed[part])
            if expected is None:
                outcome = "kv_verify_unknown"
            elif got != expected:
                outcome = "kv_verify_server_mismatch"
            elif dest is not None and dest != expected:
                outcome = "kv_verify_dest_mismatch"
            else:
                outcome = "kv_verify_ok"
            outcomes[outcome] += 1
            if outcome in ("kv_verify_server_mismatch", "kv_verify_dest_mismatch"):
                logger.error(
                    "[UMBP-KV-VERIFY] %s rank=%s key=%s chunk=%d stored=%016x "
                    "returned=%016x dest=%s %s",
                    self.LABEL,
                    self._rank,
                    key,
                    window.start + index,
                    expected,
                    got,
                    "-" if dest is None else f"{dest:016x}",
                    outcome,
                )
        with self._stats_lock:
            self._load_counts.update(outcomes)

    def _repack_destination(
        self, window: range, block_ids: list[int], stream: Any
    ) -> np.ndarray | None:
        """``window``'s destination blocks packed back into the chunk layout,
        on the host; None where the codec cannot pack in place."""
        if not self._in_place:
            return None
        codec = self._codec
        chunk = self.chunk_size
        per_chunk = chunk // self.virtual_block_size
        offsets = range(len(window))
        groups = self._gpu_connector._ranges_to_block_ids(
            [offset * chunk for offset in offsets],
            [(offset + 1) * chunk for offset in offsets],
            block_ids=block_ids[window.start * per_chunk : window.stop * per_chunk],
        )
        device = torch.device(codec.device)
        scratch = torch.empty(
            len(window) * self._chunk_bytes, dtype=torch.uint8, device=device
        )
        on_device = device.type == "cuda"
        with torch.cuda.stream(stream) if on_device else nullcontext():
            owner = codec.prepare_block_id_groups(
                [groups], device=codec.device, stream=stream
            )
            codec.gpu_to_chunk_major_device_buffer_prepared(
                scratch, owner, 0, stream=stream
            )
        return _host_bytes([scratch], stream)

    # -- in-place copies ---------------------------------------------------
    def _in_place_stream(self) -> torch.cuda.Stream:
        """This copy thread's stream for in-place packs and unpacks."""
        # The stream pinned when this transfer began (`_pin_in_place_stream`,
        # `_pin_load_stream`), so every window of it uses one stream.
        shared = getattr(self._in_place_tls, "pinned", None)
        if shared is not None:
            return shared
        stream = getattr(self._in_place_tls, "stream", None)
        if stream is None:
            stream = torch.cuda.Stream(device=self._codec.device)
            self._in_place_tls.stream = stream
        return stream

    def _pin_in_place_stream(self) -> None:
        """Pin the stream this thread's coming load or save stages on: the
        forward's, as it is now (None on a side-stream backend). A runner that
        picks a stream per forward may move on during the transfer; the switch
        happens between transfers."""
        self._in_place_tls.pinned = self._forward_stream

    def _copy_in_place(
        self,
        run: torch.Tensor,
        window: range,
        block_ids: list[int],
        *,
        pack: bool,
        producer_event: Any = None,
        chunk_stride_bytes: int | None = None,
    ) -> None:
        """Pack ``window``'s KV blocks into ``run``, or unpack it into them.
        With ``chunk_stride_bytes``, ``run`` holds padded Store slots and is
        unpacked in place; each slot's padding is skipped, not read.

        Returns once the copy is done. A pack is ordered after
        ``producer_event`` like the staged pack, so the kernels that produced
        the KV finish first.
        """
        stream, _owner = KVStoreOffloadConnector._enqueue_in_place_copy(
            self,
            run,
            window,
            block_ids,
            pack=pack,
            producer_event=producer_event,
            chunk_stride_bytes=chunk_stride_bytes,
        )
        atom_lmcache_staging.fence_submitted_work(stream)

    def _enqueue_in_place_copy(
        self,
        run: torch.Tensor,
        window: range,
        block_ids: list[int],
        *,
        pack: bool,
        producer_event: Any = None,
        chunk_stride_bytes: int | None = None,
    ) -> tuple[Any, Any]:
        """`_copy_in_place` without the wait: the stream the copy is on and
        the owner of its uploaded block ids, which must outlive the copy."""
        codec = self._codec
        chunk = self.chunk_size
        stream = self._in_place_stream()
        if producer_event is not None:
            # Also on the forward's stream: it may have changed since the
            # producer recorded the event, and a same-stream wait is free.
            stream.wait_event(producer_event)
        # Only the window's part of the block table, with token offsets from
        # its first chunk: converting the whole table would cost every window
        # time in proportion to the prompt's length.
        per_chunk = chunk // self.virtual_block_size
        offsets = range(len(window))
        groups = self._gpu_connector._ranges_to_block_ids(
            [offset * chunk for offset in offsets],
            [(offset + 1) * chunk for offset in offsets],
            block_ids=block_ids[window.start * per_chunk : window.stop * per_chunk],
        )
        owner = codec.prepare_block_id_groups(
            [groups], device=codec.device, stream=stream
        )
        if chunk_stride_bytes is not None:
            codec.chunk_major_strided_buffer_to_gpu_prepared(
                run,
                owner,
                0,
                stream=stream,
                items_per_chunk=per_chunk,
                chunk_stride_bytes=chunk_stride_bytes,
            )
        elif pack:
            codec.gpu_to_chunk_major_device_buffer_prepared(
                run, owner, 0, stream=stream
            )
        else:
            codec.chunk_major_device_buffer_to_gpu_prepared(
                run, owner, 0, stream=stream
            )
        return stream, owner

    # -- distrust -----------------------------------------------------------
    def _refuse_loads(self, why: str) -> bool:
        """Load nothing more from the store; True the first time only."""
        with self._stats_lock:
            if self._store_distrusted is not None:
                return False
            self._store_distrusted = why
        return True

    def _release_once_device_idle(
        self, pool: TransferSlotPool, slots: list[Slot]
    ) -> None:
        """After a failure: release the slots only if the device is idle.

        A GPU copy that raised may still run; a device that cannot be fenced
        leaves the slots quarantined.
        """
        try:
            _synchronize(pool.device)
        except Exception:
            logger.exception(
                "%s: device synchronize failed after a "
                "transfer slot's copy or transfer failed",
                self.LABEL,
            )
            pool.quarantine(slots, reason="a GPU copy failed and did not fence")
            return
        pool.release(slots)

    # -- observability -----------------------------------------------------
    def _warn_rate_limited(
        self, kind: str, message: str, *args: Any, exc_info: bool = False
    ) -> None:
        """At most one warning of ``kind`` per interval, counting the rest."""
        now = time.monotonic()
        with self._stats_lock:
            if now < self._next_warning_at.get(kind, 0.0):
                self._suppressed_warnings[kind] += 1
                return
            self._next_warning_at[kind] = now + _WARNING_INTERVAL_S
            suppressed = self._suppressed_warnings.pop(kind, 0)
        logger.warning(
            message + " (%d more since the last warning)",
            *args,
            suppressed,
            exc_info=exc_info,
        )

    def _maybe_log_store_stats(self) -> None:
        client, pool = self._client, self._pool
        if client is None or pool is None:
            return
        now = time.monotonic()
        with self._stats_lock:
            if now < self._next_stats_log_at:
                return
            self._next_stats_log_at = now + _STATS_LOG_INTERVAL_S
            save_counts = Counter(self._save_counts)
            load_counts = Counter(self._load_counts)
            load_complete_ms = self._load_complete_ms
        stats = client.stats()
        counts = stats["counts"]
        failures = ",".join(
            f"{name}x{count}" for name, count in sorted(stats["failures"].items())
        )
        copies = self._copy_streams
        logger.info(
            "[OFFLOAD-STORE-STATS] rank=%s puts=%d put_keys=%d put_bytes=%d "
            "save_exists=%d save_put_chunks=%d save_held_chunks=%d "
            "save_held_bytes=%d "
            "gets=%d get_keys=%d get_bytes=%d failures=%s "
            "quarantined_slots=save:%d,load:%d "
            "load_windows=%d load_windows_overlapped=%d load_slot_waits=%d "
            "load_complete_ms=%.1f load_unpacks_pending=%d load_stream=%s",
            self._rank,
            counts.get("put_calls", 0),
            counts.get("put_keys", 0),
            counts.get("put_bytes", 0),
            save_counts["lookups"],
            save_counts["put_chunks"],
            save_counts["held_chunks"],
            save_counts["held_chunks"] * self._chunk_bytes,
            counts.get("get_calls", 0),
            counts.get("get_keys", 0),
            counts.get("get_bytes", 0),
            failures or "-",
            pool.quarantined("save"),
            pool.quarantined("load"),
            load_counts["windows"],
            load_counts["windows_overlapped"],
            load_counts["slot_waits"],
            load_complete_ms,
            0 if copies is None else copies.reaper.pending(),
            "forward" if copies is None else copies.mode,
        )
        if self._kv_verify:
            logger.info(
                "[OFFLOAD-STORE-STATS] rank=%s %s kv_verify_digests=%d",
                self._rank,
                " ".join(f"{name}={load_counts[name]}" for name in _KV_VERIFY_OUTCOMES),
                len(self._kv_verify_digests),
            )


def _synchronize(device: torch.device) -> None:
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)


__all__ = ["KVStoreOffloadConnector"]
