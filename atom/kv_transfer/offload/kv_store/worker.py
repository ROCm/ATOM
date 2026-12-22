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
* With ``ATOM_STORE_SAVE_BEHIND_FORWARD``, where the codec packs Store slots
  in place, every save is packed on the forward's stream when its metadata
  arrives, behind the forward that computed it and ahead of the next, a window
  at a time, each one run of slots taken without waiting (``_pack_pieces``).
  A window with no slot free waits, and every save behind it, for the forward
  thread's next metadata or KV poll, still behind that forward. The put thread
  waits for each pack alone, reports its chunks source-safe and puts what the
  store lacks; the last one reports the save's one terminal. Otherwise saves
  take the save thread.
* A load ends in exactly one of done or failed, all-or-nothing.
* Where PP stages push (``stages_push_kv_reports``), load terminals and
  save reports go to the PP head's kv_status socket as they land, or to this
  stage's poll when the head's pipe is full (``ATOM_STORE_PUSH_SAVE_REPORTS=0``
  keeps save reports on the poll); a load that raises still reports through
  the poll (``_guard``). The reports a save files at once -- the chunks of a
  window, a failure and its unread chunks -- go as one report.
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

import logging
import threading
import time
from collections import Counter, deque
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from functools import partial
from typing import Any

import torch

from atom.distributed.pp_transport import (
    PPKVStatusPusher,
    stages_push_kv_reports,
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
from atom.utils import envs

try:  # a host wait that need not spin a core, where this tree has one
    from atom.utils.host_wait import wait_event as _wait_event
except ImportError:
    _wait_event = None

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
# One save's `[OFFLOAD-SAVE-PROF]` line (OFFLOAD_PROFILE=1), whichever path it
# took. `path=save_thread`: `windows` looked up, `segments` packed and put
# (`in_place_segments` in place), `pack_ms` the host-fenced packs, `total_ms`
# from the save thread's start. `path=behind_forward`: `pieces` (as `windows`
# and `segments`) packed on the forward's stream; `pack_ms` the put thread's
# wait for them, `pack_gpu_ms` their GPU time, `slot_wait_ms` how long the
# last one waited for slots, `store_ms` the put thread's time on the save.
# `wall_ms` runs from the save's hand-over (`start_load_kv`) to its terminal.
_SAVE_PROFILE_LINE = (
    "[OFFLOAD-SAVE-PROF] rank=%s req=%s toks=%d skip=%d chunks=%d "
    "held_chunks=%d put_chunks=%d windows=%d segments=%d "
    "in_place_segments=%d put_bytes=%d producer_fenced=%d "
    "exists_ms=%.2f pack_ms=%.2f put_ms=%.2f store_ms=%.2f "
    "total_ms=%.2f status=%s path=%s pieces=%d pack_gpu_ms=%.2f "
    "slot_wait_ms=%.2f wall_ms=%.2f"
)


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


def page_copy_variants(
    *,
    in_place: bool,
    strided: bool,
    slot_stride: int,
    chunk_bytes: int,
    blocks_per_chunk: int,
) -> list[tuple[str, int, int | None]]:
    """``(buffer, items per chunk, chunk stride)`` of each PAGE copy a transfer
    can take: staged through the block GPU connector's buffer (slots that are no
    run), and in place in a run of Store slots, contiguous or padded."""
    variants = [("staging", 1, None)]
    if in_place and slot_stride == chunk_bytes:
        variants.append(("pool", 1, None))
    elif in_place and strided:
        variants.append(("pool", blocks_per_chunk, slot_stride))
    return variants


@dataclass
class _Piece:
    """Chunks of a save packed in place behind a forward, on their way to a put."""

    chunks: range
    # One run of slots: the pack is one launch.
    slots: list[Slot]
    # Events around the pack, kept with the uploaded block ids it reads
    # (``owner``) until it ran, so none is destroyed on the forward's thread.
    start: Any = None
    done: Any = None
    owner: Any = None
    error: BaseException | None = None


class _SaveInPieces:
    """A save packed behind the forwards a window at a time (`_pack_pieces`).

    The forward's thread packs its pieces, highest first, as slots allow; the
    put thread puts each once its pack ran, and the job of the last one
    reports the save's one terminal.
    """

    def __init__(self, req: LMCacheReqMeta, fence: Any, chunks: range) -> None:
        self.req = req
        # The step's producer fence, dropped by the last job, on the put thread.
        self.fence = fence
        self.chunks = chunks
        # Chunks not packed yet, the lowest of the save's.
        self.remaining = chunks
        # Chunks never read: source-safe at a quiescent failure.
        self.unread: list[range] = []
        self.failure: tuple[str, str] | None = None
        # False once a GPU read of the save may still run.
        self.quiescent = True
        self.submitted_at = time.perf_counter()
        # When its last piece was enqueued: past `submitted_at` when it
        # waited for slots.
        self.packed_at = self.submitted_at
        self.pieces = self.held_chunks = self.put_chunks = self.put_bytes = 0
        # The packs' GPU time, and the put thread's wait for them.
        self.pack_gpu_ms = self.pack_wait_ms = 0.0
        self.put_ms = self.exists_ms = 0.0
        self.busy_s = 0.0
        self._lock = threading.Lock()

    def fail(self, kind: str, detail: str) -> None:
        """Record why the save fails; the first reason stands."""
        with self._lock:
            if self.failure is None:
                self.failure = (kind, detail)

    def leave_unread(self, chunks: range) -> None:
        with self._lock:
            if chunks:
                self.unread.append(chunks)


def _gpu_ms(start: Any, done: Any) -> float:
    """Milliseconds the stream spent between two of its completed events."""
    try:
        return float(start.elapsed_time(done))
    except Exception:  # noqa: BLE001  # a profile figure only
        return 0.0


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
        # Where load terminals and save reports go instead of this stage's KV
        # poll, if anywhere.
        self._terminal_pusher: PPKVStatusPusher | None = None
        # Save reports go there too unless ATOM_STORE_PUSH_SAVE_REPORTS=0.
        self._push_save_reports = envs.ATOM_STORE_PUSH_SAVE_REPORTS
        # Per thread: the save reports being gathered into one
        # (`_batched_save_reports`), or None.
        self._report_tls = threading.local()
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
        # ATOM_STORE_STRIDED_PACK: saves into padded slots pack where they lie
        # (`_strided_pack`) instead of through the staging buffer.
        self._strided_pack_on = envs.ATOM_STORE_STRIDED_PACK
        timeout = self._store_cfg.save_abandon_timeout_s
        self._source_read_window_s = timeout - min(
            _MAX_SOURCE_READ_MARGIN_S, timeout / 5
        )
        # ATOM_STORE_SAVE_BEHIND_FORWARD: saves pack behind their forward on
        # the forward's thread (`_packs_behind_forward`), and a put thread puts
        # them; its thread starts at the first save it gets.
        self._behind_forward = envs.ATOM_STORE_SAVE_BEHIND_FORWARD
        self._put_executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="offload-put"
        )
        # Saves with pieces left to pack, oldest first; the forward's thread
        # packs them as slots free up (`_pack_waiting`).
        self._waiting_saves: deque[_SaveInPieces] = deque()
        self._waiting_saves_lock = threading.Lock()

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
    def kv_budget_reserve_bytes(cls, config: Any) -> int:
        """HBM this worker allocates once the KV cache is sized.

        The transfer slot pool, which `register_kv_caches` allocates, and a
        staging buffer per save and load thread (the widths
        `_init_worker_common` gives the executors), each at most
        `_staging_buffer_bound`.
        """
        kvc = getattr(config, "kv_transfer_config", {}) or {}
        cfg = cls._parse_store_config(kvc)
        threads = envs.OFFLOAD_COPY_WORKERS + envs.OFFLOAD_LOAD_WORKERS
        return (
            pool_allocation_bytes(cfg.save_pool_bytes, cfg.load_pool_bytes)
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
        # Saves still waiting for slots read nothing more; the put thread then
        # settles every piece packed and reports each save's terminal.
        self._end_waiting_saves(
            lambda _save: True, "closed", "the worker closed before it was packed"
        )
        self._put_executor.shutdown(wait=True)
        super().close()
        # The put, save and load threads are joined: no report is on its way out.
        pusher, self._terminal_pusher = self._terminal_pusher, None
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
        self._terminal_pusher = self._open_terminal_pusher()
        # Scheduler blocks, threaded from the model runner. MLA stores its KV
        # token-major, so the codec cannot infer the count from shape[0].
        # The dense codec reads kv_caches. M3 and V4.1 read the PAGE region map.
        # V4.1 also requires the replay contract; its state is not stored.
        self._codec = self._build_codec(kv_caches, transfer_tensors, num_blocks)
        cfg = self._store_cfg
        namespace = self._store_namespace()
        device = self._codec.device
        endpoint = self._select_endpoint(device)
        gpu_connector = BlockGPUConnector(
            self._codec,
            self.block_size,
            chunk_size=self.chunk_size,
            virtual_block_size=self.virtual_block_size,
            # Only early block release reads per-chunk source-safe groups;
            # without it the staged path records no event to report them.
            source_safe_callback=(
                self._source_group_safe
                if getattr(self, "_early_release", False)
                else None
            ),
            source_safe_batch=self._batched_save_reports,
            max_staging_bytes=_staging_buffer_bound(),
            # Staged on the forward's stream unless the backend opts out
            # (`STAGES_ON_FORWARD_STREAM`).
            compute_stream_provider=(
                (lambda: self._forward_stream)
                if self.STAGES_ON_FORWARD_STREAM
                else None
            ),
        )
        client = pool = None
        try:
            client = self._open_client(endpoint)
            pool = self.POOL_CLASS(
                device=device,
                chunk_bytes=gpu_connector.gpu_staging_chunk_bytes,
                save_bytes=cfg.save_pool_bytes,
                load_bytes=cfg.load_pool_bytes,
                client=client,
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
        # DSV4/M3 PAGE codec) also restores a run of padded slots in place,
        # and with ``supports_strided_pack`` packs one in place too
        # (ATOM_STORE_STRIDED_PACK; else saves into padded slots stage). The
        # fused kernel exists only on the GPU.
        self._in_place = self._codec.has_fused_chunk_major_staging
        self._warm_copies(pool, gpu_connector)
        self._next_stats_log_at = time.monotonic() + _STATS_LOG_INTERVAL_S
        logger.info(
            "%s worker rank=%d world=%d: namespace=%s %s "
            "bytes_per_block=%d chunk=%d chunk_bytes=%d "
            "pool=%s save_slots=%d load_slots=%d gpu_staging_buffer_bytes=%d "
            "save=%s load=%s save_workers=%d load_workers=%d save_path=%s "
            "strided_pack=%s save_window=%d",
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
            "behind_forward" if self._packs_behind_forward() else "save_thread",
            self._strided_pack(),
            pool.window("save", self.save_workers),
        )
        if self._packs_behind_forward() and self.save_workers > 1:
            logger.warning(
                "%s: saves pack behind their forward and one put thread puts "
                "them in order; OFFLOAD_COPY_WORKERS=%d save threads stay idle",
                self.LABEL,
                self.save_workers,
            )
        if self._behind_forward and not self._packs_behind_forward():
            logger.warning(
                "%s: ATOM_STORE_SAVE_BEHIND_FORWARD is on, but saves take the save "
                "thread: %s",
                self.LABEL,
                self._why_not_behind_forward(pool),
            )

    def _why_not_behind_forward(self, pool: TransferSlotPool) -> str:
        """Why `_packs_behind_forward` says no, for the registration log."""
        if self._sender is not None:
            return "the save pipeline (ATOM_STORE_SAVE_BATCH_CHUNKS) is on"
        if not self._in_place:
            return "the codec has no fused in-place copy here"
        return (
            f"a {pool.chunk_bytes}-byte chunk leaves its {pool.slot_stride}-byte "
            "slot padded, and padded slots pack in place only with "
            "ATOM_STORE_STRIDED_PACK=1 on a codec that can"
        )

    def _warm_copies(self, pool: TransferSlotPool, gpu_connector: Any) -> None:
        """Build and load each PAGE copy kernel this pool's chunk geometry takes
        before the first save or load: a first build or load holds the GIL on
        the thread that copies, against the forward thread.

        What a copy is specialized on follows from the pool's geometry: a slot
        run of the pool, or a buffer of the staging size, with the items per
        chunk and the chunk stride the transfer passes. Nothing is launched. A
        failure is logged, and each copy then builds at its first transfer.
        """
        codec = self._codec
        warm = getattr(codec, "warm_page_copies", None)
        if warm is None or getattr(codec.device, "type", None) != "cuda":
            return
        variants = page_copy_variants(
            in_place=self._in_place,
            strided=bool(
                getattr(codec, "supports_strided_pack", False)
                or getattr(codec, "supports_strided_restore", False)
            ),
            slot_stride=pool.slot_stride,
            chunk_bytes=pool.chunk_bytes,
            blocks_per_chunk=self.chunk_size // self.virtual_block_size,
        )
        t0 = time.perf_counter()
        slots = None
        warmed = []
        try:
            slots = pool.acquire_run("save", 1)
            for kind, per_chunk, stride in variants:
                if kind == "pool" and slots is None:
                    continue
                # The buffer a copy passes: a slot run, or one of the staging size.
                buffer = (
                    pool.strided_view(slots)
                    if kind == "pool"
                    else torch.empty(
                        gpu_connector.gpu_staging_buffer_bytes,
                        dtype=torch.uint8,
                        device=pool.device,
                    )
                )
                if warm(buffer, items_per_chunk=per_chunk, chunk_stride_bytes=stride):
                    warmed.append(f"{kind}(items={per_chunk}, stride={stride})")
        except Exception:  # serving builds them at first use
            logger.warning(
                "%s: the copy kernels could not be warmed; each builds at its "
                "first transfer",
                self.LABEL,
                exc_info=True,
            )
        else:
            if warmed:
                logger.info(
                    "%s: PAGE copy kernels built and loaded for %s in %.0f ms",
                    self.LABEL,
                    ", ".join(warmed),
                    (time.perf_counter() - t0) * 1000,
                )
        finally:
            if slots:
                pool.release(slots)

    # -- per-step (RPC thread): only enqueue, never copy ------------------
    def start_load_kv(self, metadata) -> None:
        if isinstance(metadata, LMCacheOffloadMetadata):
            # The source read deadline of a save counts from its dispatch, not
            # from whenever a save thread gets to it; see
            # `_source_read_deadline`. Placed here, once per save.
            received_at = time.monotonic()
            for req in metadata.requests:
                if req.save_spec is not None:
                    req._kv_store_dispatched_at = self._dispatch_time(
                        req.dispatched_at,
                        req.dispatch_clock,
                        received_at,
                        f"req={req.req_id}",
                    )
        super().start_load_kv(metadata)

    def _submit_save(self, req: LMCacheReqMeta, producer_event: Any) -> None:
        """Pack the save behind this step's forward where saves are packed there
        (`_packs_behind_forward`), else hand it to the save thread."""
        req._kv_store_submitted_at = time.perf_counter()
        if not self._packs_behind_forward():
            super()._submit_save(req, producer_event)
            return
        end = len(req.chunk_hashes or b"") // DIGEST_BYTES
        start = int(req.save_spec.skip_leading_tokens) // self.chunk_size
        if start >= end:
            self._record_store_terminal(req, True)
            return
        with self._waiting_saves_lock:
            self._waiting_saves.append(
                _SaveInPieces(req, producer_event, range(start, end))
            )
            self._pack_waiting_locked()

    def _packs_behind_forward(self) -> bool:
        """Whether saves are packed in place behind their forward: asked for
        (ATOM_STORE_SAVE_BEHIND_FORWARD), without the save pipeline, and the
        codec packs a run of Store slots in place (padded ones with
        `_strided_pack`)."""
        pool = self._pool
        if (
            not self._behind_forward
            or self._sender is not None
            or not self._in_place
            or pool is None
        ):
            return False
        return pool.slot_stride == pool.chunk_bytes or self._strided_pack()

    def _pack_waiting(self) -> None:
        """Pack what waiting saves can now; on the forward's thread."""
        if self._waiting_saves:
            with self._waiting_saves_lock:
                self._pack_waiting_locked()

    def _pack_waiting_locked(self) -> None:
        """Pack the waiting saves' pieces in order while slots are free: one
        left short keeps its place, and every save behind it waits."""
        waiting = self._waiting_saves
        while waiting and self._pack_pieces(waiting[0]):
            waiting.popleft()

    def _pack_pieces(self, save: _SaveInPieces) -> bool:
        """Pack ``save``'s pieces on the forward's stream while slots are free,
        the highest first; whether none is left to pack.

        Called on the thread that enqueues the forwards, after the forward that
        computed the save's chunks: each pack waits for the forwards enqueued
        so far, not for later ones. A piece is at most a window and one run of
        slots, taken without waiting, packed in one launch. Past the source
        read deadline, or once the save failed, the rest is not read.
        """
        pool = self._pool
        deadline = self._source_read_deadline(save.req)
        while save.remaining:
            slots = None
            if deadline is not None and time.monotonic() >= deadline:
                save.fail(
                    "source_read_deadline",
                    f"queued past {self._source_read_window_s:.0f}s, after which "
                    "the scheduler may reclaim the source blocks",
                )
            if save.failure is None:
                window = pool.window("save", self.save_workers)
                try:
                    slots = pool.acquire_run("save", min(len(save.remaining), window))
                except SlotPoolExhausted as exc:
                    save.fail("pool_exhausted", str(exc))
            if save.failure is not None:
                self._leave_unpacked(save)
                return True
            if slots is None:
                return False
            remaining = save.remaining
            piece = _Piece(range(remaining.stop - len(slots), remaining.stop), slots)
            save.remaining = range(remaining.start, piece.chunks.start)
            save.pieces += 1
            save.packed_at = time.perf_counter()
            self._enqueue_pack(save, piece)
            if piece.error is not None:
                save.fail("pack_failed", repr(piece.error))
                save.leave_unread(save.remaining)
                save.remaining = range(save.remaining.start, save.remaining.start)
            self._submit_piece(save, piece, last=not save.remaining)
        return True

    def _enqueue_pack(self, save: _SaveInPieces, piece: _Piece) -> None:
        """Enqueue ``piece``'s pack on the forward's stream, behind the step's
        producer fence, between two events; an exception is the put thread's."""
        pool = self._pool
        run, stride = pool.contiguous_view(piece.slots), None
        if run is None:
            run, stride = pool.strided_view(piece.slots), pool.slot_stride
        self._pin_in_place_stream()
        try:
            if run is None:
                raise RuntimeError(f"{len(piece.slots)} save slots are not one run")
            stream = self._in_place_stream()
            stream.wait_event(save.fence)
            piece.start = self._record_event(stream)
            piece.done, piece.owner = self._copy_in_place(
                run,
                piece.chunks,
                save.req.block_ids,
                pack=True,
                chunk_stride_bytes=stride,
                fence=False,
            )
        except Exception as exc:  # noqa: BLE001  # settled on the put thread
            piece.error = exc

    def _leave_unpacked(self, save: _SaveInPieces) -> None:
        """Read nothing more of ``save``: its terminal follows the pieces packed."""
        save.leave_unread(save.remaining)
        save.remaining = range(save.remaining.start, save.remaining.start)
        self._submit_piece(save, None, last=True)

    def _submit_piece(
        self, save: _SaveInPieces, piece: _Piece | None, *, last: bool
    ) -> None:
        """Queue ``piece``'s put, after every earlier one of the put thread."""
        self._track_job(
            save.req.req_id,
            self._put_executor.submit(
                self._guard,
                "save",
                self._put_piece,
                save.req,
                save=save,
                piece=piece,
                last=last,
            ),
        )

    def _end_waiting_saves(
        self, ends: Callable[[_SaveInPieces], bool], kind: str, detail: str
    ) -> None:
        """Leave unread the rest of the waiting saves ``ends`` picks."""
        with self._waiting_saves_lock:
            kept: deque[_SaveInPieces] = deque()
            for save in self._waiting_saves:
                if ends(save):
                    save.fail(kind, detail)
                    self._leave_unpacked(save)
                else:
                    kept.append(save)
            self._waiting_saves = kept

    def wait_for_requests(self, req_ids) -> None:
        # A waiting save of these requests would read blocks about to be
        # handed on: it reads nothing more, then its jobs are waited for.
        wanted = {str(req_id) for req_id in req_ids or ()}
        self._end_waiting_saves(
            lambda save: str(save.req.req_id) in wanted,
            "preempted",
            "its request was preempted before it was packed",
        )
        super().wait_for_requests(req_ids)

    def get_finished(self):
        # On the step's thread, which also enqueues the forwards: pack what
        # waited for slots, still behind the forwards that computed it.
        self._pack_waiting()
        return super().get_finished()

    def _dispatch_time(
        self,
        dispatched_at: float | None,
        dispatch_clock: str | None,
        received_at: float,
        what: str,
    ) -> float:
        """When the scheduler dispatched ``what``, on this worker's monotonic clock.

        The scheduler stamps it on its CLOCK_MONOTONIC, the clock its reclaim
        deadline runs on. Every process of an engine runs on one host -- the PP
        stages pass metadata over ipc:// sockets, the TP workers their calls
        over shared memory -- where that is one clock, shared by all and moved
        by no wall-clock step: a transfer's age read off it is the age the
        scheduler counts, never less. A stamp from another clock has no age
        this worker can read, and one counted too short would let the transfer
        touch memory the scheduler already handed to other requests: it is
        placed a whole read window before its receipt, so it starts nothing (a
        save reads no block, a state load writes no slot). A transfer without
        a stamp counts from its receipt. Both sides refuse to
        start where the kernel does not name the boot
        (`require_monotonic_clock_id`), so the clock here is always named.
        """
        if dispatched_at is None:
            return received_at
        clock = monotonic_clock_id()
        if dispatch_clock != clock:
            self._warn_rate_limited(
                "save:foreign_clock",
                "%s: %s was dispatched on another clock "
                "(boot %s; this worker's is %s); it starts nothing",
                self.LABEL,
                what,
                dispatch_clock,
                clock,
            )
            return received_at - self._source_read_window_s
        # On one clock a dispatch never comes after its receipt.
        return min(float(dispatched_at), received_at)

    def _strided_pack(self) -> bool:
        """Whether saves pack padded Store slots in place: asked for
        (ATOM_STORE_STRIDED_PACK) and the codec can (`supports_strided_pack`,
        the DSV4/M3 PAGE codec)."""
        return self._strided_pack_on and bool(
            getattr(self._codec, "supports_strided_pack", False)
        )

    def _source_read_deadline(self, req: LMCacheReqMeta) -> float | None:
        """When a save must stop starting GPU reads of its source blocks.

        The scheduler reclaims the source of a save that has not reported for
        ``save_abandon_timeout_s``, counted from its dispatch, and hands the
        blocks to other requests. A save still queued then would pack their
        bytes under this prompt's keys -- a poisoned cache entry. Saves that
        reach a window past the deadline stop instead. The window counts from
        the dispatch too, not from when this worker received the save: a
        downstream PP stage receives it only after the forwards queued ahead
        of it, seconds later (`_dispatch_time`). The margin covers the copy in
        flight, which finishes within milliseconds.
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
            held, lookup_ms = self._held_chunks(client, req, keys)
            for run, run_held in _held_runs(window, held):
                offset = run.start - window.start
                yield run, run_held, keys[offset : offset + len(run)], lookup_ms
                lookup_ms = None

    def _held_chunks(
        self, client: KVStoreClient, req: LMCacheReqMeta, keys: list[str]
    ) -> tuple[list[bool], float]:
        """Per key whether the store holds it, and the lookup's milliseconds.

        A lookup that fails holds nothing: every chunk is put.
        """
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
            held = [False] * len(keys)
        with self._stats_lock:
            self._save_counts["lookups"] += 1
        return held, (time.perf_counter() - t0) * 1000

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
        self._pin_in_place_stream()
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
                stride = None
                if run is None and self._in_place and self._strided_pack():
                    # Padded slots, packed where they lie (ATOM_STORE_STRIDED_PACK).
                    run = pool.strided_view(slots)
                    stride = None if run is None else pool.slot_stride
                t_pack0 = time.perf_counter()
                try:
                    if run is not None:
                        self._copy_in_place(
                            run,
                            segment,
                            req.block_ids,
                            pack=True,
                            producer_event=producer_event,
                            chunk_stride_bytes=stride,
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
            now = time.perf_counter()
            submitted = getattr(req, "_kv_store_submitted_at", None)
            logger.info(
                _SAVE_PROFILE_LINE,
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
                (now - t_total0) * 1000,
                failure or "ok",
                "save_thread",
                0,
                0.0,
                0.0,
                (now - (t_total0 if submitted is None else submitted)) * 1000,
            )
        self._maybe_log_store_stats()
        # The terminal goes last: anything raising before it leaves one report
        # of the failure (`_guard` serially, `_do_save_pipelined` with the pipeline),
        # never a second terminal after a first.
        if failure is None:
            self._record_store_terminal(req, True)
        else:
            self._abort_save(req, range(start, read_from))

    # -- the put thread: saves packed behind their forward ---------------
    def _put_piece(
        self,
        req: LMCacheReqMeta,
        *,
        save: _SaveInPieces,
        piece: _Piece | None,
        last: bool,
    ) -> None:
        """The put thread's half of a save packed behind its forwards.

        Waits for ``piece``'s pack alone, reports its chunks source-safe, asks
        the store which it holds and puts the rest. The job of the save's last
        piece, or of the rest left unread (no ``piece``), reports its terminal.
        """
        if piece is not None:
            try:
                self._settle_piece(save, piece)
            except Exception as exc:  # the last job reports it
                logger.exception("%s: a save's put raised", self.LABEL)
                save.quiescent = False
                save.fail("put_thread_raised", repr(exc))
        if last:
            self._end_pieces(save)

    def _wait_for_pack(self, done: Any) -> None:
        """Wait on the host until the event behind a pack completed.

        `event.synchronize()` spins a core for the wait under HIP's defaults;
        where `atom.utils.host_wait.wait_event` exists it takes the wait (it
        polls with sleeps once ATOM_HOST_WAIT_POLL_US is set).
        """
        if _wait_event is None:
            done.synchronize()
        else:
            _wait_event(done)

    def _settle_piece(self, save: _SaveInPieces, piece: _Piece) -> None:
        """Wait for ``piece``'s pack, put what the store lacks, return its slots."""
        pool, client, _gpu_connector = self._registered()
        req, chunks, slots = save.req, piece.chunks, piece.slots
        if piece.error is not None:
            # Unread only once a device fence proves nothing it queued runs.
            try:
                _synchronize(pool.device)
            except Exception:  # nothing proves the source idle
                logger.exception(
                    "%s: device synchronize failed after a save's pack failed",
                    self.LABEL,
                )
                pool.quarantine(
                    slots, reason="a pack failed and the device did not fence"
                )
                save.quiescent = False
                return
            pool.release(slots)
            save.leave_unread(chunks)
            return
        t_wait0 = time.perf_counter()
        try:
            self._wait_for_pack(piece.done)
        except Exception:  # its slots and source stay claimed
            logger.exception("%s: a save's pack did not fence", self.LABEL)
            self._release_once_device_idle(pool, slots)
            save.quiescent = False
            save.fail("pack_unfenced", "its pack's event could not be waited on")
            return
        packed_at = time.perf_counter()
        save.pack_wait_ms += (packed_at - t_wait0) * 1000
        save.pack_gpu_ms += _gpu_ms(piece.start, piece.done)
        runs: deque = deque([(chunks, True)])  # released unput if the save failed
        try:
            # Neither the source nor, but for the puts below, the slots are read.
            self._chunks_source_safe(req.save_operation, reversed(chunks))
            if save.failure is not None:
                return
            keys = self._window_keys(req, chunks)
            held, lookup_ms = self._held_chunks(client, req, keys)
            save.exists_ms += lookup_ms
            runs = deque(_held_runs(chunks, held))
            while runs:
                run, run_held = runs.popleft()
                offset = run.start - chunks.start
                run_slots = slots[offset : offset + len(run)]
                if run_held:
                    pool.release(run_slots)
                    save.held_chunks += len(run)
                    continue
                t_put0 = time.perf_counter()
                try:
                    answer = self._put_chunks(
                        client, req, run, keys[offset : offset + len(run)], run_slots
                    )
                except CallRefused as exc:
                    pool.release(run_slots)
                    save.fail("put_refused", str(exc))
                    break
                except Exception as exc:  # noqa: BLE001  # reported below
                    pool.quarantine(run_slots, reason="a put raised")
                    self._distrust_store(f"a put raised {exc!r}")
                    save.fail("put_raised", repr(exc))
                    break
                save.put_ms += (time.perf_counter() - t_put0) * 1000
                save.put_chunks += len(run_slots)
                problem = self._settle_put(pool, run_slots, answer)
                if problem is not None:
                    save.fail("put_failed", problem)
                    break
                save.put_bytes += self._chunk_bytes * len(run_slots)
        finally:
            # Runs never reached: their pack ran and nothing else touches them.
            for run, _held in runs:
                offset = run.start - chunks.start
                pool.release(slots[offset : offset + len(run)])
            save.busy_s += time.perf_counter() - packed_at

    def _end_pieces(self, save: _SaveInPieces) -> None:
        """The save's one terminal, once each piece was put or left unread."""
        req = save.req
        save.fence = None
        with self._stats_lock:
            self._save_counts["put_chunks"] += save.put_chunks
            self._save_counts["held_chunks"] += save.held_chunks
        failure = save.failure
        if failure is not None:
            self._warn_rate_limited(
                f"save:{failure[0]}",
                "%s: a save failed (%s: %s), req=%s; its "
                "remaining chunks are not stored",
                self.LABEL,
                failure[0],
                failure[1],
                req.req_id,
            )
        if self._profile_enabled():
            now = time.perf_counter()
            chunk = self.chunk_size
            logger.info(
                _SAVE_PROFILE_LINE,
                self._rank,
                req.req_id,
                save.chunks.stop * chunk,
                save.chunks.start * chunk,
                len(save.chunks),
                save.held_chunks,
                save.put_chunks,
                save.pieces,
                save.pieces,
                save.pieces,
                save.put_bytes,
                int(save.pieces > 0),
                save.exists_ms,
                save.pack_wait_ms,
                save.put_ms,
                save.busy_s * 1000 + save.pack_wait_ms,
                (now - save.submitted_at) * 1000,
                "ok" if failure is None else failure[0],
                "behind_forward",
                save.pieces,
                save.pack_gpu_ms,
                (save.packed_at - save.submitted_at) * 1000,
                (now - save.submitted_at) * 1000,
            )
        self._maybe_log_store_stats()
        # Last, for the reason `_do_save_req` gives.
        if failure is None:
            self._record_store_terminal(req, True)
        elif not save.quiescent:
            self._record_save_failure(req, source_quiescent=False)
        else:
            # One report: the unread chunks, the failure and its quiescent claim.
            with self._batched_save_reports():
                for unread in save.unread:
                    self._chunks_source_safe(req.save_operation, unread)
                self._record_save_failure(req, source_quiescent=True)

    def _abort_save(self, req: LMCacheReqMeta, unread: range) -> None:
        """End a save whose GPU reads have all finished, as a failure.

        Quiescent, and every chunk it never read is source-safe on this
        worker: the other stages report their chunks as their copies finish,
        and a stage that stopped early must report the same set, or those
        groups never reach their all-stage quorum. One report.
        """
        with self._batched_save_reports():
            self._chunks_source_safe(req.save_operation, unread)
            self._record_save_failure(req, source_quiescent=True)

    def _chunks_source_safe(
        self, operation: SaveOperationId, indices: Iterable[int]
    ) -> None:
        """Report chunks ``indices`` of a save source-safe, one group each, in
        one report."""
        chunk = self.chunk_size
        with self._batched_save_reports():
            for index in indices:
                self._source_group_safe(
                    SaveSourceGroupId(
                        operation, ((index * chunk, (index + 1) * chunk),)
                    )
                )

    def _open_terminal_pusher(self) -> PPKVStatusPusher | None:
        """A PUSH to the PP head's kv_status socket, where stages push (else None).

        A stage there is one rank, so its own report is the stage's: its load
        terminals and save reports skip the stage's poll.
        """
        if not stages_push_kv_reports(self._config):
            return None
        pc = self._config.parallel_config
        return PPKVStatusPusher(pc.pipeline_parallel_rank, pc.pp_kv_status_addr)

    @contextmanager
    def _batched_save_reports(self) -> Iterator[None]:
        """Gather the save reports this thread files inside into one report.

        Pushed, each report is a message the PP head unpickles and aggregates
        on its scheduler thread: a window's chunks, or a failure with its
        unread chunks, go as one message, not one a chunk. Nested, the
        outermost files them.
        """
        tls = self._report_tls
        if getattr(tls, "batch", None) is not None:
            yield
            return
        batch = tls.batch = ([], [])
        try:
            yield
        finally:
            tls.batch = None
            finished_saving, completions = batch
            if finished_saving or completions:
                self._send_save_reports(finished_saving, completions)

    def _file_save_reports(self, *, finished_saving=(), completions=()) -> None:
        """Save reports: pushed to the PP head when a pusher is open and takes
        them, else kept for this stage's next KV poll (`get_finished`); inside
        `_batched_save_reports`, with the rest of the batch."""
        batch = getattr(self._report_tls, "batch", None)
        if batch is not None:
            batch[0].extend(finished_saving)
            batch[1].extend(completions)
            return
        self._send_save_reports(finished_saving, completions)

    def _send_save_reports(
        self, finished_saving: Iterable[Any], completions: Iterable[Any]
    ) -> None:
        """One report on its way: to the PP head, or to this stage's poll.

        A report the head's pipe refused leaves on the poll's socket, so a later
        one pushed may reach the head first. Nothing depends on their order:
        the head's aggregator keeps a quorum a key, and the scheduler drops a
        source-safe group whose save already ended (its block map is gone).
        """
        finished_saving, completions = set(finished_saving), set(completions)
        pusher = self._terminal_pusher if self._push_save_reports else None
        if pusher is not None and self._push(
            pusher,
            KVConnectorOutput(
                finished_saving=finished_saving, connector_completions=completions
            ),
        ):
            return
        super()._file_save_reports(
            finished_saving=finished_saving, completions=completions
        )

    def _push(self, pusher: PPKVStatusPusher, output: KVConnectorOutput) -> bool:
        """Whether the PP head's pipe took ``output``; a push that raises (a
        pusher closing under it) leaves it to the poll, as a full pipe does."""
        try:
            return pusher.try_send(output)
        except Exception as exc:  # noqa: BLE001  # the poll still reports it
            self._warn_rate_limited(
                "report:push_failed",
                "%s: a report could not be pushed to the PP head (%r); it goes "
                "to this stage's poll",
                self.LABEL,
                exc,
            )
            return False

    def _report_load_terminal(self, req: LMCacheReqMeta, ok: bool) -> None:
        """A load's one terminal: pushed to the PP head when a pusher is open and
        takes it, else kept for this stage's next KV poll (`get_finished`)."""
        completion = self._load_completion_id(req)
        with self._lock:
            if not ok:
                self._record_load_error_blocks(req)
            pusher = self._terminal_pusher
            if (
                pusher is not None
                and self._pushes_load_terminal(completion)
                and self._push(
                    pusher,
                    (
                        KVConnectorOutput(finished_loading={completion})
                        if ok
                        else KVConnectorOutput(failed_loading={completion})
                    ),
                )
            ):
                return
            (self._done_load if ok else self._failed_load).add(completion)

    def _pushes_load_terminal(self, completion) -> bool:
        """Whether this load's terminal may skip this stage's poll."""
        return True

    def _do_load_req(self, req: LMCacheReqMeta) -> None:
        ls = req.load_spec
        assert ls is not None
        self._pin_in_place_stream()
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
        windows = _head_first_windows(
            first, end, pool.window("load", self.load_workers)
        )
        failure = detail = None
        windows_run = loaded_chunks = in_place_windows = 0
        get_ms = unpack_ms = 0.0
        for window in windows:
            # Checked before every get: a save thread may give up a put
            # while this load runs, and the store may be marked meanwhile.
            refusal = self._load_refusal(client)
            if refusal is not None:
                failure, detail = "store_distrusted", refusal
                break
            try:
                slots = pool.acquire("load", len(window))
            except SlotPoolExhausted as exc:
                failure, detail = "pool_exhausted", str(exc)
                break
            windows_run += 1
            keys = self._window_keys(req, window)
            t_get0 = time.perf_counter()
            try:
                answer = self._get_chunks(client, keys, slots)
            except CallRefused as exc:
                pool.release(slots)
                failure, detail = "get_refused", str(exc)
                break
            except Exception as exc:  # noqa: BLE001  # reported below
                # A get's late transfer writes only these slots: it reads the
                # store's memory and writes none of it, so quarantining them
                # is all it takes, unlike a put's (`_distrust_store`).
                pool.quarantine(slots, reason="a get raised")
                failure, detail = "get_raised", repr(exc)
                break
            get_ms += (time.perf_counter() - t_get0) * 1000
            # All-or-nothing: an object of another size is another layout.
            problem = self._get_failure(pool, slots, answer)
            if problem is not None:
                failure, detail = "get_failed", problem
                break
            run = pool.contiguous_view(slots) if self._in_place else None
            chunk_stride_bytes = None
            if run is None and self._in_place and self._codec.supports_strided_restore:
                run = pool.strided_view(slots)
                if run is not None:
                    chunk_stride_bytes = pool.slot_stride
            t_unpack0 = time.perf_counter()
            try:
                if run is not None:
                    self._copy_in_place(
                        run,
                        window,
                        req.block_ids,
                        pack=False,
                        chunk_stride_bytes=chunk_stride_bytes,
                    )
                    in_place_windows += 1
                else:
                    gpu_connector.batched_to_gpu(
                        slots,
                        [index * chunk for index in window],
                        [(index + 1) * chunk for index in window],
                        block_ids=req.block_ids,
                    )
            except BaseException:
                self._release_once_device_idle(pool, slots)
                raise
            unpack_ms += (time.perf_counter() - t_unpack0) * 1000
            # Both paths synchronized before returning: the slots are idle.
            pool.release(slots)
            loaded_chunks += len(window)
        if failure is None:
            # And once after the last get: a mark placed while a get ran is
            # one the look before it missed, and that get may have read what
            # the given-up put wrote. The load fails, so nothing it unpacked
            # is used.
            refusal = self._load_refusal(client)
            if refusal is not None:
                failure, detail = "store_distrusted", refusal
        if failure is not None:
            self._warn_rate_limited(
                f"load:{failure}",
                "%s: a load failed (%s: %s), req=%s; it is prefilled instead",
                self.LABEL,
                failure,
                detail,
                req.req_id,
            )
        if self._profile_enabled():
            retrieve_ms = get_ms + unpack_ms
            total_bytes = loaded_chunks * self._chunk_bytes
            logger.info(
                "[OFFLOAD-LOAD-PROF] rank=%s req=%s hbm=%d lmc=%d retrieved=%d "
                "status=%s chunks=%d windows=%d in_place_windows=%d total_bytes=%d "
                "get_ms=%.2f unpack_ms=%.2f retrieve_ms=%.2f total_ms=%.2f "
                "effective_gbps=%.2f",
                self._rank,
                req.req_id,
                hbm,
                lmc,
                loaded_chunks * chunk,
                failure or "ok",
                end - first,
                windows_run,
                in_place_windows,
                total_bytes,
                get_ms,
                unpack_ms,
                retrieve_ms,
                (time.perf_counter() - t_total0) * 1000,
                total_bytes / retrieve_ms / 1e6 if retrieve_ms > 0 else 0.0,
            )
        self._maybe_log_store_stats()
        # Last, for the reason `_do_save_req` gives.
        self._report_load_terminal(req, ok=failure is None)

    # -- in-place copies ---------------------------------------------------
    def _in_place_stream(self) -> torch.cuda.Stream:
        """This copy thread's stream for in-place packs and unpacks."""
        # The forward's stream as pinned when this transfer began
        # (`_pin_in_place_stream`), so every window of it uses one stream.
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
        fence: bool = True,
    ) -> Any:
        """Pack ``window``'s KV blocks into ``run``, or unpack it into them.
        With ``chunk_stride_bytes``, ``run`` holds padded Store slots and is
        packed or unpacked in place; each slot's padding is skipped.

        Returns once the copy is done (None). Without ``fence`` it returns as
        soon as the copy is queued, with ``(event, owner)``: the event marks
        its end on the stream, and ``owner`` (the uploaded block ids) must be
        kept until the event has completed. A pack is ordered after
        ``producer_event`` like the staged pack, so the kernels that produced
        the KV finish first.
        """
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
            strided = (
                codec.gpu_to_chunk_major_strided_buffer_prepared
                if pack
                else codec.chunk_major_strided_buffer_to_gpu_prepared
            )
            strided(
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
        if fence:
            atom_lmcache_staging.fence_submitted_work(stream)
            return None
        return self._record_event(stream), owner

    @staticmethod
    def _record_event(stream: Any) -> Any:
        """An event at the current end of ``stream``, timed (`_gpu_ms`)."""
        done = torch.cuda.Event(blocking=False, enable_timing=True)
        done.record(stream)
        return done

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
        stats = client.stats()
        counts = stats["counts"]
        failures = ",".join(
            f"{name}x{count}" for name, count in sorted(stats["failures"].items())
        )
        logger.info(
            "[OFFLOAD-STORE-STATS] rank=%s puts=%d put_keys=%d put_bytes=%d "
            "save_exists=%d save_put_chunks=%d save_held_chunks=%d "
            "save_held_bytes=%d "
            "gets=%d get_keys=%d get_bytes=%d failures=%s "
            "quarantined_slots=save:%d,load:%d",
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
        )


def _synchronize(device: torch.device) -> None:
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)


__all__ = ["KVStoreOffloadConnector"]
