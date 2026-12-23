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
* A load window is unpacked in place where the codec can, whether its slots
  are one run or scattered: one upload of its block ids, one launch a run of
  slots, and one fence or event after the last run, which alone returns the
  window's slots (``_unpack_runs``).
* A slot returns to the pool only once no GPU or store access can still reach
  it. One a store transfer or a GPU copy may still reach is quarantined for
  good, and the pool's memory then outlives the worker (``pool.close``).
* A put that leaves its slot quarantined may also still write store memory
  the store has since given to another key: from then on the worker loads
  nothing from the store, and marks it as the backend can
  (``_distrust_store``). Before every get (before a load's first one with
  ``ATOM_STORE_LOAD_PIPELINE``), and after a load's last one, it asks whether
  it still may (``_load_refusal``).

:class:`KVStoreOffloadConnector` is that loop. A backend subclasses it with
its client, its settings, its startup probe, how it reads its client's
answers (``_put_chunks`` / ``_settle_put``, ``_get_chunks`` /
``_get_failure``) and how it marks a store it no longer trusts.
"""

from __future__ import annotations

import logging
import os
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
from atom.kv_transfer.offload.kv_store import profiling as store_profiling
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

# A host wait that need not spin a core (ATOM_HOST_WAIT_POLL_US).
from atom.utils.host_wait import wait_event as _wait_event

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
    "slot_wait_ms=%.2f wall_ms=%.2f dp_rank=%s pid=%s "
    "save_id=%s save_generation=%s"
)

# Experiment switch (default off): ATOM_STORE_DEFER_UNPACK=1 restores a load's
# in-place windows on the forward's stream with no host fence. The load is
# reported done once its unpacks are enqueued; the forward that uses the KV is
# enqueued on the same stream after that report, so the GPU orders it after the
# unpack. The window's slots go back to the pool once its event completed
# (`_reap_deferred`), which a load reaps itself while it waits for slots
# (`_acquire_load_slots`). See `_unpack_deferred`; read per worker in
# `__init__`.
# With it: the share of the usable load region deferred windows may hold. A
# window past it is unpacked with a fence instead, so a load never waits for
# the forward stream's backlog to free a slot (`_acquire_load_slots`).
_DEFER_UNPACK_MAX_FRAC = envs.ATOM_STORE_DEFER_UNPACK_MAX_FRAC
# Poll period of a load waiting for deferred windows' events.
_DEFER_UNPACK_POLL_S = 0.002
# Poll period of a pipelined load short of slots with no queued unpack of its
# own, between looks at every load thread's (`_acquire_queued_load_slots`).
_QUEUED_UNPACK_POLL_S = 0.002
# With OFFLOAD_PROFILE (or the deferred unpack): time every Nth in-place unpack
# kernel on the GPU with a pair of timing events; 0 times none.
_UNPACK_GPU_TIMING_EVERY = envs.ATOM_STORE_UNPACK_GPU_TIMING_EVERY
# Seconds between two [UNPACK-PROF] summaries.
_UNPACK_PROF_INTERVAL_S = 60.0


def _timeable(stream: Any) -> bool:
    """Whether timing events can be recorded on `stream` (a real GPU stream)."""
    return isinstance(stream, torch.cuda.Stream) and torch.cuda.is_available()


def _wait_on_host(event: Any) -> None:
    """Wait on the host until ``event`` completed, as a copy thread does for
    its own GPU work: `atom.utils.host_wait.wait_event`, which polls with
    sleeps under ATOM_HOST_WAIT_POLL_US, else is the `synchronize()` it
    replaces (that spins a core for the wait under HIP's defaults)."""
    _wait_event(event)


@dataclass(eq=False)
class _DeferredUnpack:
    """One window unpacked without a host fence: its slots wait for ``event``."""

    event: Any
    slots: list
    # The prepared block IDs the kernel reads; kept until the event completed.
    owner: Any
    # (start, end) timing events of a sampled window, else None.
    timing: Any
    chunks: int
    # The KV blocks the kernel writes: a fenced copy into one of them waits
    # for this event first (`_wait_deferred_writers`).
    blocks: frozenset = frozenset()


class _UnpackStats:
    """Where the in-place unpack's wall time goes, per load thread summed up.

    prep: block-table slice and the block-ID upload; launch: the kernel enqueue;
    fence: the host wait for the stream to pass the kernel (0 when deferred);
    gpu: the kernel itself, from sampled timing events; reap: host waits for
    deferred windows' events because the load region had no slots for a
    window; over_cap: deferred-mode windows unpacked with a
    fence because deferred ones held their share of the region; staged:
    windows the codec could not unpack in place (padded slots it cannot
    restore where they lie), which took the staged, fenced copy.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._next_log_at = time.monotonic() + _UNPACK_PROF_INTERVAL_S
        self._seq = 0
        self._reset()

    def _reset(self) -> None:
        self.windows = self.chunks = self.bytes = 0
        self.prep_ms = self.launch_ms = self.fence_ms = 0.0
        self.max_fence_ms = 0.0
        self.gpu_n = 0
        self.gpu_ms = self.max_gpu_ms = 0.0
        self.reap_waits = 0
        self.reap_wait_ms = self.max_reap_wait_ms = 0.0
        self.max_deferred_slots = 0
        self.over_cap = self.staged = 0

    def want_gpu_timing(self) -> bool:
        if not _UNPACK_GPU_TIMING_EVERY:
            return False
        with self._lock:
            self._seq += 1
            return self._seq % _UNPACK_GPU_TIMING_EVERY == 1 % _UNPACK_GPU_TIMING_EVERY

    def note(
        self,
        *,
        prep_ms: float,
        launch_ms: float,
        fence_ms: float,
        chunks: int,
        nbytes: int,
    ) -> None:
        with self._lock:
            self.windows += 1
            self.chunks += chunks
            self.bytes += nbytes
            self.prep_ms += prep_ms
            self.launch_ms += launch_ms
            self.fence_ms += fence_ms
            self.max_fence_ms = max(self.max_fence_ms, fence_ms)

    def note_gpu(self, ms: float) -> None:
        with self._lock:
            self.gpu_n += 1
            self.gpu_ms += ms
            self.max_gpu_ms = max(self.max_gpu_ms, ms)

    def note_reap_wait(self, ms: float) -> None:
        with self._lock:
            self.reap_waits += 1
            self.reap_wait_ms += ms
            self.max_reap_wait_ms = max(self.max_reap_wait_ms, ms)

    def note_over_cap(self) -> None:
        with self._lock:
            self.over_cap += 1

    def note_staged(self) -> None:
        with self._lock:
            self.staged += 1

    def note_deferred(self, slots: int) -> None:
        with self._lock:
            self.max_deferred_slots = max(self.max_deferred_slots, slots)

    def maybe_log(self, label: str, rank: Any, mode: str) -> None:
        now = time.monotonic()
        with self._lock:
            if now < self._next_log_at:
                return
            self._next_log_at = now + _UNPACK_PROF_INTERVAL_S
            n = self.windows
            if n:
                gpu_avg = self.gpu_ms / self.gpu_n if self.gpu_n else 0.0
                chunk_avg = self.chunks / n
                bytes_avg = self.bytes / n
                logger.info(
                    "%s: [UNPACK-PROF] rank=%s mode=%s windows=%d chunks/win=%.1f "
                    "MB/win=%.2f prep_ms=%.3f launch_ms=%.3f fence_ms=%.3f "
                    "max_fence_ms=%.2f gpu_ms=%.3f (n=%d max=%.2f gpu_GBps=%.0f) "
                    "reap_waits=%d reap_wait_ms=%.1f max_deferred_slots=%d "
                    "max_reap_wait_ms=%.1f over_cap=%d staged=%d",
                    label,
                    rank,
                    mode,
                    n,
                    chunk_avg,
                    bytes_avg / 1e6,
                    self.prep_ms / n,
                    self.launch_ms / n,
                    self.fence_ms / n,
                    self.max_fence_ms,
                    gpu_avg,
                    self.gpu_n,
                    self.max_gpu_ms,
                    bytes_avg / gpu_avg / 1e6 if gpu_avg > 0 else 0.0,
                    self.reap_waits,
                    self.reap_wait_ms,
                    self.max_deferred_slots,
                    self.max_reap_wait_ms,
                    self.over_cap,
                    self.staged,
                )
            self._reset()


def _staging_buffer_bound() -> int:
    """Bytes each staging buffer of the block GPU connector may hold.

    Windows the codec does not copy in place go through it (a save's
    scattered slots, a load's padded slots the codec cannot restore where they
    lie), one buffer per copy thread, allocated after the KV cache is sized. A
    bound from settings alone, not from the KV geometry, is one
    ``kv_budget_reserve_bytes`` can hold back.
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


def _run_block_id_groups(
    runs: list[tuple[Any, range]],
    block_ids: list[int],
    *,
    chunk: int,
    per_chunk: int,
    ranges_to_block_ids: Callable[..., Any],
) -> list:
    """One block-id group a run of ``runs`` (``(buffer, chunks)`` pairs): only
    the run's part of the block table, with token offsets from its first chunk
    (converting the whole table would cost every window time in proportion to
    the prompt's length)."""
    groups = []
    for _buffer, chunks in runs:
        offsets = range(len(chunks))
        groups.append(
            ranges_to_block_ids(
                [offset * chunk for offset in offsets],
                [(offset + 1) * chunk for offset in offsets],
                block_ids=block_ids[chunks.start * per_chunk : chunks.stop * per_chunk],
            )
        )
    return groups


def _launch_runs(
    codec: Any,
    runs: list[tuple[Any, range]],
    owner: Any,
    stream: Any,
    *,
    pack: bool,
    per_chunk: int,
    chunk_stride_bytes: int | None,
) -> None:
    """Enqueue one copy a run on ``stream``, run ``i`` with prepared group ``i``
    of ``owner``: a strided pack into or restore from padded slots, else a
    pack into or an unpack from the run's buffer."""
    for index, (buffer, _chunks) in enumerate(runs):
        if chunk_stride_bytes is not None:
            strided = (
                codec.gpu_to_chunk_major_strided_buffer_prepared
                if pack
                else codec.chunk_major_strided_buffer_to_gpu_prepared
            )
            strided(
                buffer,
                owner,
                index,
                stream=stream,
                items_per_chunk=per_chunk,
                chunk_stride_bytes=chunk_stride_bytes,
            )
        elif pack:
            codec.gpu_to_chunk_major_device_buffer_prepared(
                buffer, owner, index, stream=stream
            )
        else:
            codec.chunk_major_device_buffer_to_gpu_prepared(
                buffer, owner, index, stream=stream
            )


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
    # turns this off only where it has shown not to; an operator can with
    # ATOM_STORE_SIDE_STREAM_COPY=1 (experimental, default off: that hang is
    # not ruled out), see `__init__`.
    STAGES_ON_FORWARD_STREAM = True

    def _profile_dp_rank(self) -> int:
        # Object keys intentionally share a rank namespace across DP replicas.
        # Profiling needs the owning engine as well as that object-layout rank.
        parallel = getattr(getattr(self, "_config", None), "parallel_config", None)
        return getattr(parallel, "data_parallel_rank", -1)

    def __init__(self, config: Any) -> None:
        super().__init__(config)
        if envs.ATOM_STORE_SIDE_STREAM_COPY and self.STAGES_ON_FORWARD_STREAM:
            # Opt-in only: side-stream copies overlap the forward, at the risk
            # of the persistent-kernel hang `STAGES_ON_FORWARD_STREAM` names.
            self.STAGES_ON_FORWARD_STREAM = False
            logger.warning(
                "%s: ATOM_STORE_SIDE_STREAM_COPY=1: Store copies stage on side "
                "streams (experimental; a forward with persistent kernels may "
                "hang)",
                self.LABEL,
            )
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
        # The deferred in-place unpack (`ATOM_STORE_DEFER_UNPACK`): windows
        # enqueued on the forward's stream whose slots wait for their event,
        # oldest first. The lock also orders an enqueue against a forward that
        # moves to another stream (`set_forward_stream`).
        self._defer_unpack = envs.ATOM_STORE_DEFER_UNPACK
        self._deferred: deque[_DeferredUnpack] = deque()
        self._deferred_lock = threading.Lock()
        self._unpack_stats = _UnpackStats()
        self._warned_pageable_ids = False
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
        self._load_pipeline = envs.ATOM_STORE_LOAD_PIPELINE
        if self._load_pipeline not in (0, 1, 2):
            raise ValueError("ATOM_STORE_LOAD_PIPELINE needs 0, 1 or 2")
        if self._load_pipeline == 2 and not self.STAGES_ON_FORWARD_STREAM:
            # A load reported at enqueue is ordered before its readers only
            # when the unpack runs on the stream they run on.
            raise ValueError(
                "ATOM_STORE_LOAD_PIPELINE=2 needs copies on the forward stream"
            )
        if self._load_pipeline and self._defer_unpack:
            # Two ways to leave a load's unpacks queued on the forward stream,
            # each with its own slot bookkeeping: one at a time.
            raise ValueError(
                "ATOM_STORE_LOAD_PIPELINE and ATOM_STORE_DEFER_UNPACK cannot be "
                "set together"
            )
        # Every load thread's queued unpacks, for `close` to settle and for a
        # thread short of slots to return those that ran
        # (`_release_ran_unpacks`). The lock guards every change to any of
        # those queues: their own thread's and another's alike.
        self._all_pending_unpacks: list[deque] = []
        self._pending_unpacks_lock = threading.Lock()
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
        *,
        _profile=None,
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
        # And no load enqueues an unpack any more: settle the deferred ones.
        self._drain_deferred()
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
            # The executors are joined: no load thread touches these any more.
            for pending in self._all_pending_unpacks:
                self._settle_unpacks(pool, 0, pending)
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
    # The forward's stream whatever `STAGES_ON_FORWARD_STREAM` says: where the
    # deferred unpack enqueues (`_unpack_deferred`).
    _model_stream: Any = None
    _defer_unpack = False
    _load_pipeline = 0

    def set_forward_stream(self, stream: Any) -> None:
        if stream is None:
            return
        if self.STAGES_ON_FORWARD_STREAM:
            if (
                self._load_pipeline == 2
                and self._forward_stream is not None
                and stream != self._forward_stream
            ):
                raise RuntimeError(
                    "ATOM_STORE_LOAD_PIPELINE=2 needs one forward stream: a load "
                    "reported at enqueue is ordered before its readers by that stream"
                )
            self._forward_stream = stream
        previous = self._model_stream
        if not self._defer_unpack or previous is None or stream == previous:
            self._model_stream = stream
            return
        # The forward moves to another stream. The deferred unpacks still in
        # flight were enqueued on the old one, and some of their loads are
        # already reported done: the new stream waits for them (a device wait
        # on kernels that wait for nothing), and later ones enqueue on it.
        with self._deferred_lock:
            for entry in self._deferred:
                stream.wait_event(entry.event)
            self._model_stream = stream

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
        # (ATOM_STORE_STRIDED_PACK; else saves into padded slots stage). A
        # load window whose slots are scattered is unpacked in place a run at
        # a time (`_unpack_runs`); a save's still stages. The fused kernel
        # exists only on the GPU.
        self._in_place = self._codec.has_fused_chunk_major_staging
        self._warm_copies(pool, gpu_connector)
        if self._load_pipeline == 2 and self._queued_unpack_limit(pool) == 0:
            logger.warning(
                "%s: ATOM_STORE_LOAD_PIPELINE=%d with %d load threads: a "
                "thread's share of the load region holds one window, so its "
                "windows still wait for each other's unpack",
                self.LABEL,
                self._load_pipeline,
                self.load_workers,
            )
        self._next_stats_log_at = time.monotonic() + _STATS_LOG_INTERVAL_S
        logger.info(
            "%s worker rank=%d world=%d: namespace=%s %s "
            "bytes_per_block=%d chunk=%d chunk_bytes=%d "
            "pool=%s save_slots=%d load_slots=%d gpu_staging_buffer_bytes=%d "
            "save=%s load=%s save_workers=%d load_workers=%d save_path=%s "
            "strided_pack=%s save_window=%d dp_rank=%s pid=%s",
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
            self._profile_dp_rank(),
            os.getpid(),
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
            if self._sender is None and self._profile_enabled():
                profile = store_profiling.SaveProfile(self, req)
                profile.mark_submit()
                self._track_job(
                    req.req_id,
                    self._save_executor.submit(
                        self._guard,
                        "save",
                        self._do_save_req,
                        req,
                        producer_event=producer_event,
                        _profile=profile,
                    ),
                )
                profile.submitted()
                return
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
                # The put thread may have failed the save since the look above
                # (`_settle_piece`, `_put_piece`): slots taken meanwhile have
                # nothing enqueued on them, and no job would return them.
                if slots:
                    pool.release(slots)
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

    def _do_save_req(
        self, req: LMCacheReqMeta, *, producer_event=None, _profile=None
    ) -> None:
        if _profile is None and self._sender is None and self._profile_enabled():
            entered = store_profiling.monotonic_ns()
            _profile = store_profiling.SaveProfile(self, req)
        elif _profile is not None:
            entered = store_profiling.monotonic_ns()
        else:
            self._do_save_req_impl(req, producer_event=producer_event)
            return
        _profile.enter(entered)
        try:
            self._do_save_req_impl(
                req, producer_event=producer_event, _profile=_profile
            )
        finally:
            _profile.finish()

    def _do_save_req_impl(
        self, req: LMCacheReqMeta, *, producer_event=None, _profile=None
    ) -> None:
        ss = req.save_spec
        assert ss is not None
        self._pin_in_place_stream()
        t_total0 = time.perf_counter()
        if _profile is not None:
            _profile.service_started()
        chunk = self.chunk_size
        end = len(req.chunk_hashes or b"") // DIGEST_BYTES
        start = int(ss.skip_leading_tokens) // chunk
        if start >= end:
            self._record_store_terminal(req, True)
            if _profile is not None:
                _profile.status = "empty"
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
                    if _profile is None:
                        answer = self._put_chunks(client, req, segment, keys, slots)
                    else:
                        answer = self._put_chunks(
                            client, req, segment, keys, slots, _profile=_profile
                        )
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
                self._profile_dp_rank(),
                os.getpid(),
                _profile.save_id if _profile is not None else "unrecorded",
                getattr(req.save_operation, "generation", "unrecorded"),
            )
        self._maybe_log_store_stats()
        # The terminal goes last: anything raising before it leaves one report
        # of the failure (`_guard` serially, `_do_save_pipelined` with the pipeline),
        # never a second terminal after a first.
        if failure is None:
            self._record_store_terminal(req, True)
        else:
            self._abort_save(req, range(start, read_from))
        if _profile is not None:
            _profile.status = failure or "ok"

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
        """Wait on the host until the event behind a pack completed
        (`_wait_on_host`: it polls with sleeps once ATOM_HOST_WAIT_POLL_US is
        set)."""
        _wait_on_host(done)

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
                self._profile_dp_rank(),
                os.getpid(),
                "unrecorded",
                getattr(req.save_operation, "generation", "unrecorded"),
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
        windows_run = loaded_chunks = in_place_windows = unpack_runs = 0
        get_ms = unpack_ms = settle_ms = 0.0
        for window in windows:
            # Checked before every get: a save thread may give up a put
            # while this load runs, and the store may be marked meanwhile.
            # Pipelined, before the first get only: the look after the last
            # get still fails a load such a mark could reach; a look before
            # every get only stopped it sooner.
            if not self._load_pipeline or window.start == first:
                refusal = self._load_refusal(client)
                if refusal is not None:
                    failure, detail = "store_distrusted", refusal
                    break
            # Pipelined, the unpacks the device ran return here and the rest
            # stay queued: the stream is waited for only when the region has
            # no slots for the window (`_acquire_queued_load_slots`). Mode 2
            # also keeps to its share: its queued slots outlive the load.
            pending = len(self._pending_unpacks()) if self._load_pipeline else 0
            keep = (
                self._queued_unpack_limit(pool) if self._load_pipeline == 2 else pending
            )
            settle_ms += self._settle_unpacks(pool, keep)
            try:
                if self._defer_unpack:
                    # Never parked on the pool while deferred windows hold
                    # its slots: those come back only when someone reaps.
                    slots = self._acquire_load_slots(pool, len(window))
                elif self._load_pipeline:
                    slots, waited_ms = self._acquire_queued_load_slots(
                        pool, len(window)
                    )
                    settle_ms += waited_ms
                else:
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
            # One run of slots, or scattered ones (other windows or quarantine
            # broke the region up) a run at a time: unpacked in place either
            # way where the codec can, never through the staging copy.
            runs, chunk_stride_bytes = self._unpack_runs(pool, slots, window)
            t_unpack0 = time.perf_counter()
            deferred = False
            # `ATOM_STORE_LOAD_PIPELINE`: the queued unpack's (event, owner).
            ticket = None
            try:
                if (
                    runs is not None
                    and self._defer_unpack
                    and self._model_stream is not None
                ):
                    # Enqueued, not waited for: the slots go back once the
                    # kernels ran (`_reap_deferred`). Past the deferred share
                    # of the region it is fenced below instead.
                    deferred = self._unpack_deferred(
                        runs,
                        window,
                        req.block_ids,
                        slots,
                        chunk_stride_bytes=chunk_stride_bytes,
                    )
                if deferred:
                    in_place_windows += 1
                    unpack_runs += len(runs)
                else:
                    if self._defer_unpack:
                        # A fenced copy is not ordered after the deferred
                        # unpacks on the forward's stream: one into a block a
                        # deferred window still writes (the block was freed
                        # and handed out again) waits for that window first.
                        self._wait_deferred_writers(
                            self._window_blocks(window, req.block_ids)
                        )
                    if runs is not None:
                        ticket = self._copy_in_place(
                            runs,
                            window,
                            req.block_ids,
                            pack=False,
                            chunk_stride_bytes=chunk_stride_bytes,
                            fence=not self._load_pipeline,
                        )
                        in_place_windows += 1
                        unpack_runs += len(runs)
                    else:
                        if self._defer_unpack and self._in_place:
                            self._unpack_stats.note_staged()
                        gpu_connector.batched_to_gpu(
                            slots,
                            [index * chunk for index in window],
                            [(index + 1) * chunk for index in window],
                            block_ids=req.block_ids,
                        )
            except BaseException:
                try:
                    self._settle_unpacks(pool, 0)
                finally:
                    # Whatever the queued ones did: this window's slots are
                    # released once the device is idle, or quarantined.
                    self._release_once_device_idle(pool, slots)
                raise
            unpack_ms += (time.perf_counter() - t_unpack0) * 1000
            if deferred:
                # A deferred window's slots wait for its event, recorded after
                # its last run (`_reap_deferred`).
                pass
            elif ticket is None:
                # Both fenced paths synchronized before returning: the slots
                # are idle.
                pool.release(slots)
            else:
                # Queued on the forward's stream; the slots return once its
                # last run did.
                pending = self._pending_unpacks()
                with self._pending_unpacks_lock:
                    pending.append((slots, *ticket))
            loaded_chunks += len(window)
        if self._load_pipeline == 1 or failure is not None:
            # Reported once the device ran every unpack. With 2 the load is
            # reported at enqueue: every reader of its blocks (the request's
            # prefill, a save, the P/D gather behind its ready event) is
            # ordered after the unpacks on the forward's stream, and only
            # the slots wait, until the next load or `close` settles them.
            settle_ms += self._settle_unpacks(pool, 0)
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
                "effective_gbps=%.2f settle_ms=%.2f unpack_runs=%d dp_rank=%s pid=%s",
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
                settle_ms,
                unpack_runs,
                self._profile_dp_rank(),
                os.getpid(),
            )
        if self._profile_enabled() or self._defer_unpack:
            self._unpack_stats.maybe_log(
                self.LABEL, self._rank, "defer" if self._defer_unpack else "fence"
            )
        self._maybe_log_store_stats()
        # Last, for the reason `_do_save_req` gives. A deferred unpack is
        # enqueued on the forward's stream: whatever this report lets the
        # scheduler run on those blocks is enqueued after it.
        self._report_load_terminal(req, ok=failure is None)
        if self._deferred:
            self._reap_deferred()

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
        run: torch.Tensor | list[tuple[torch.Tensor, range]],
        window: range,
        block_ids: list[int],
        *,
        pack: bool,
        producer_event: Any = None,
        chunk_stride_bytes: int | None = None,
        fence: bool = True,
    ) -> Any:
        """Pack ``window``'s KV blocks into ``run``, or unpack it into them.
        ``run`` is one buffer of the whole window, or the window as runs of
        slots: ``(buffer, chunks)`` pairs in window order (`_unpack_runs`).
        Every run's block ids go up in one upload, then each run is one
        launch. With ``chunk_stride_bytes``, the buffers hold padded Store
        slots and are packed or unpacked in place; each slot's padding is
        skipped.

        Returns once the copies are done (None). Without ``fence`` it returns
        as soon as they are queued, with ``(event, owner)``: the event,
        recorded after the last run's launch, marks their end on the stream
        (one recorded earlier would free slots a later run still reads), and
        ``owner`` (the uploaded block ids) must be kept until it has
        completed. A pack's event is timed (`_record_event`: the save behind
        the forward reads its GPU time, `_gpu_ms`); an unpack's is not. A pack
        is ordered after ``producer_event`` like the staged pack, so the
        kernels that produced the KV finish first.
        """
        runs = run if isinstance(run, list) else [(run, window)]
        codec = self._codec
        chunk = self.chunk_size
        stream = self._in_place_stream()
        # Unpacks only, and only with OFFLOAD_PROFILE or the deferred unpack
        # ([UNPACK-PROF]): where the wait goes. Otherwise no timing event and
        # no extra synchronize, as without the stats.
        stats = None if pack else getattr(self, "_unpack_stats", None)
        if stats is not None and not (self._defer_unpack or self._profile_enabled()):
            stats = None
        t0 = time.perf_counter() if stats is not None else 0.0
        if producer_event is not None:
            # Also on the forward's stream: it may have changed since the
            # producer recorded the event, and a same-stream wait is free.
            stream.wait_event(producer_event)
        per_chunk = chunk // self.virtual_block_size
        owner = codec.prepare_block_id_groups(
            _run_block_id_groups(
                runs,
                block_ids,
                chunk=chunk,
                per_chunk=per_chunk,
                ranges_to_block_ids=self._gpu_connector._ranges_to_block_ids,
            ),
            device=codec.device,
            stream=stream,
        )
        timing = None
        if stats is not None:
            t1 = time.perf_counter()
            # Fenced copies only: reading the timing waits for the kernel,
            # which `ATOM_STORE_LOAD_PIPELINE` must not.
            if fence and _timeable(stream) and stats.want_gpu_timing():
                timing = (
                    torch.cuda.Event(enable_timing=True),
                    torch.cuda.Event(enable_timing=True),
                )
                timing[0].record(stream)
        _launch_runs(
            codec,
            runs,
            owner,
            stream,
            pack=pack,
            per_chunk=per_chunk,
            chunk_stride_bytes=chunk_stride_bytes,
        )
        if timing is not None:
            timing[1].record(stream)
        t2 = time.perf_counter() if stats is not None else 0.0
        ticket = None
        if fence:
            atom_lmcache_staging.fence_submitted_work(stream)
        else:
            # After the last run: the slots return once every run read them.
            done = self._record_event(stream) if pack else self._record_done(stream)
            ticket = done, owner
        if stats is not None:
            t3 = time.perf_counter()
            stats.note(
                prep_ms=(t1 - t0) * 1000,
                launch_ms=(t2 - t1) * 1000,
                fence_ms=(t3 - t2) * 1000,
                chunks=len(window),
                nbytes=len(window) * int(getattr(self, "_chunk_bytes", 0) or 0),
            )
            if timing is not None:
                timing[1].synchronize()
                stats.note_gpu(timing[0].elapsed_time(timing[1]))
        return ticket

    def _unpacks_runs_in_place(self, pool: TransferSlotPool) -> bool:
        """Whether a load window is unpacked in place, a run of slots at a
        time however its slots lie: the codec copies a chunk-major buffer in
        place (`register_kv_caches`), and restores padded slots where they
        lie when the pool pads its slots."""
        if not self._in_place:
            return False
        if pool.slot_stride == pool.chunk_bytes:
            return True
        return bool(getattr(self._codec, "supports_strided_restore", False))

    def _unpack_runs(
        self, pool: TransferSlotPool, slots: list[Slot], window: range
    ) -> tuple[list[tuple[torch.Tensor, range]] | None, int | None]:
        """``window``'s slots as the runs its in-place unpack reads, and the
        chunk stride of padded slots (None unpadded).

        Each run is ``(buffer, chunks)``: the slots' own memory, from
        ``strided_view``, and the window's chunks they hold, in window order;
        a window whose slots are one run is one. (None, None) where the codec
        cannot unpack them in place: the staging copy takes the window.
        """
        if not self._unpacks_runs_in_place(pool):
            return None, None
        runs, start = [], window.start
        for piece in pool.runs(slots):
            buffer = pool.strided_view(piece)
            if buffer is None:  # not the pool's own slots: never in place
                return None, None
            runs.append((buffer, range(start, start + len(piece))))
            start += len(piece)
        padded = pool.slot_stride != pool.chunk_bytes
        return runs, pool.slot_stride if padded else None

    @staticmethod
    def _record_done(stream: Any) -> Any:
        """An event at the current end of ``stream``."""
        done = torch.cuda.Event(blocking=False)
        done.record(stream)
        return done

    @staticmethod
    def _record_event(stream: Any) -> Any:
        """An event at the current end of ``stream``, timed (`_gpu_ms`)."""
        done = torch.cuda.Event(blocking=False, enable_timing=True)
        done.record(stream)
        return done

    def _queued_unpack_limit(self, pool: TransferSlotPool) -> int:
        """Unpacks one load thread may leave queued while it gets its next
        window: the windows of its share of the load region's usable slots,
        less the one it acquires; 0 when not pipelined. Mode 2 keeps to it
        (`_do_load_req`): its queued slots outlive the load, so an idle
        thread holds no more than its share. They come back at its next load,
        or sooner, once they ran, through another thread short of slots
        (`_release_ran_unpacks`): a quarantine can shrink the region below
        what idle threads hold."""
        if not self._load_pipeline:
            return 0
        window = pool.window("load", self.load_workers)
        share = pool.usable("load") // self.load_workers
        return max(0, share // window - 1)

    def _acquire_queued_load_slots(
        self, pool: TransferSlotPool, n: int
    ) -> tuple[list[Slot], float]:
        """``n`` load slots for a pipelined load, and the milliseconds spent
        waiting for them: for queued unpacks, and for the pool.

        The stream is waited for only when the region has no ``n`` slots
        free: then for this thread's oldest queued unpack, whose slots come
        back once it ran, and again until the window fits. It never waits on
        the pool while its own queued unpacks hold slots. With none of its own
        queued, the slots are held by other threads' windows, which come back
        as those loads go on, and by their queued unpacks: an idle thread's
        (mode 2 leaves its share queued after a load) would come back only at
        its next load, so it never parks on the pool either: it returns every
        thread's unpacks that ran, tries, and waits a poll period (or for a
        release) before it looks again.
        """
        pending = self._pending_unpacks()
        waited = 0.0
        while pending:
            slots = pool.try_acquire("load", n)
            if slots is not None:
                return slots, waited
            waited += self._settle_unpacks(pool, len(pending) - 1)
        t0 = time.perf_counter()
        tried = None  # the release mark of the last failed try
        while True:
            self._release_ran_unpacks(pool)
            mark = pool.releases
            # A try sorts the free slots: only again once something changed.
            if tried != mark:
                slots = pool.try_acquire("load", n)
                if slots is not None:
                    return slots, waited + (time.perf_counter() - t0) * 1000
                tried = mark
            pool.wait_for_release(_QUEUED_UNPACK_POLL_S, since=mark)

    def _release_ran_unpacks(self, pool: TransferSlotPool) -> int:
        """Return the slots of every load thread's queued unpacks the device
        ran, each queue's oldest first, without waiting; how many returned.
        An unpack that cannot be asked is left to its own thread, whose wait
        quarantines its slots (`_settle_unpacks`)."""
        with self._stats_lock:
            queues = list(self._all_pending_unpacks)
        ran = []
        with self._pending_unpacks_lock:
            for pending in queues:
                try:
                    while pending and pending[0][1].query():
                        ran.append(pending.popleft())
                except Exception:  # its thread's wait reports it
                    logger.debug(
                        "%s: a queued unpack could not be asked; left to its thread",
                        self.LABEL,
                        exc_info=True,
                    )
        for slots, _done, _owner in ran:
            pool.release(slots)
        return len(ran)

    def _pending_unpacks(self) -> deque:
        """This load thread's queued unpacks: ``(slots, event, owner)``, oldest first."""
        pending = getattr(self._in_place_tls, "pending", None)
        if pending is None:
            pending = self._in_place_tls.pending = deque()
            with self._stats_lock:
                self._all_pending_unpacks.append(pending)
        return pending

    def _settle_unpacks(
        self, pool: TransferSlotPool, keep: int, pending: deque | None = None
    ) -> float:
        """Return the slots of every queued unpack the device has run, and wait
        for the oldest ones until at most ``keep`` are left. Milliseconds waited.

        An event that cannot be waited on leaves its slots quarantined. The
        wait is a host wait (`_wait_on_host`), polled under
        ATOM_HOST_WAIT_POLL_US like the fenced unpack's. Another thread may
        return an unpack of ``pending`` that ran meanwhile
        (`_release_ran_unpacks`): each one is taken off under the lock, by
        whichever thread finds it first.
        """
        pending = self._pending_unpacks() if pending is None else pending
        lock = self._pending_unpacks_lock
        waited = 0.0
        while True:
            with lock:
                if not pending:
                    break
                entry = pending[0]
                beyond = len(pending) > keep
            slots, done, _owner = entry
            if not beyond and not done.query():
                break
            t0 = time.perf_counter()
            try:
                _wait_on_host(done)
            except Exception:  # the slots stay out of use
                logger.exception("%s: a queued unpack did not fence", self.LABEL)
                unfenced = True
            else:
                unfenced = False
            waited += (time.perf_counter() - t0) * 1000
            with lock:
                if not pending or pending[0] is not entry:
                    continue  # another thread found it ran and returned it
                pending.popleft()
            if unfenced:
                pool.quarantine(slots, reason="a queued unpack did not fence")
            else:
                pool.release(slots)
        return waited

    # -- the deferred unpack (`ATOM_STORE_DEFER_UNPACK`) ----------------------
    def _unpack_deferred(
        self,
        run: torch.Tensor | list[tuple[torch.Tensor, range]],
        window: range,
        block_ids: list[int],
        slots: list[Slot],
        *,
        chunk_stride_bytes: int | None = None,
    ) -> bool:
        """Unpack ``run`` into ``window``'s blocks on the forward's stream and
        return without waiting for it; ``slots`` (``run``'s) stay leased until
        the kernels ran (`_reap_deferred`). ``run`` is one buffer or the
        window's runs of slots, as `_copy_in_place` takes it: one launch a
        run, then one event, after the last run, returns every slot. False,
        with nothing enqueued, when deferred windows would then hold more
        than their share of the load region
        (``ATOM_STORE_DEFER_UNPACK_MAX_FRAC``): the caller unpacks it with a
        fence, so the rest of the region stays for loads that cannot wait for
        the forward stream's backlog.

        Correct because the KV is read only by work the load's completion
        report lets the scheduler start, all enqueued on the forward's stream
        after this enqueue (the report follows it on this thread): the next
        forward, its P/D send after that forward's own fence, a save's pack
        ordered after that forward's producer event. A forward that moves to
        another stream first waits for every deferred unpack still in flight
        (`set_forward_stream`); the enqueue and that switch are one under
        ``_deferred_lock``. A plain kernel on the forward's own stream waits
        for no other stream, so the persistent-kernel hang of side-stream
        copies (`STAGES_ON_FORWARD_STREAM`) cannot arise.

        The block IDs go up from pinned memory where the codec can: a pageable
        upload may wait on the host for the stream to reach it, which here is
        the end of the forward in flight.
        """
        runs = run if isinstance(run, list) else [(run, window)]
        codec = self._codec
        chunk = self.chunk_size
        stats = self._unpack_stats
        pool = self._pool
        cap = (
            int(_DEFER_UNPACK_MAX_FRAC * pool.usable("load"))
            if pool is not None
            else len(slots)
        )
        if len(slots) > cap:
            stats.note_over_cap()
            return False
        t0 = time.perf_counter()
        per_chunk = chunk // self.virtual_block_size
        window_ids = block_ids[window.start * per_chunk : window.stop * per_chunk]
        groups = _run_block_id_groups(
            runs,
            block_ids,
            chunk=chunk,
            per_chunk=per_chunk,
            ranges_to_block_ids=self._gpu_connector._ranges_to_block_ids,
        )
        pinned = bool(getattr(codec, "supports_pinned_id_upload", False))
        if not pinned and not self._warned_pageable_ids:
            self._warned_pageable_ids = True
            logger.warning(
                "%s: ATOM_STORE_DEFER_UNPACK: the codec uploads block IDs from "
                "pageable memory; an upload may wait for the forward in flight",
                self.LABEL,
            )
        timing = None
        if _timeable(self._model_stream) and stats.want_gpu_timing():
            timing = (
                torch.cuda.Event(enable_timing=True),
                torch.cuda.Event(enable_timing=True),
            )
        # Windows that ran since the last reap hold no share of the region.
        self._reap_deferred()
        with self._deferred_lock:
            # Checked and taken under one lock: the share holds across threads.
            if sum(len(entry.slots) for entry in self._deferred) + len(slots) > cap:
                stats.note_over_cap()
                return False
            stream = self._model_stream
            owner = codec.prepare_block_id_groups(
                groups,
                device=codec.device,
                stream=stream,
                **({"pinned_upload": True} if pinned else {}),
            )
            t1 = time.perf_counter()
            if timing is not None:
                timing[0].record(stream)
            _launch_runs(
                codec,
                runs,
                owner,
                stream,
                pack=False,
                per_chunk=per_chunk,
                chunk_stride_bytes=chunk_stride_bytes,
            )
            if timing is not None:
                timing[1].record(stream)
            # After the last run: one recorded earlier would return slots a
            # later run still reads.
            event = torch.cuda.Event()
            event.record(stream)
            self._deferred.append(
                _DeferredUnpack(
                    event, slots, owner, timing, len(window), frozenset(window_ids)
                )
            )
            held = sum(len(entry.slots) for entry in self._deferred)
        t2 = time.perf_counter()
        stats.note(
            prep_ms=(t1 - t0) * 1000,
            launch_ms=(t2 - t1) * 1000,
            fence_ms=0.0,
            chunks=len(window),
            nbytes=len(window) * int(self._chunk_bytes or 0),
        )
        stats.note_deferred(held)
        return True

    def _settle_deferred(self, entry: _DeferredUnpack) -> None:
        """``entry``'s event completed: its timing read, its slots back."""
        if entry.timing is not None:
            try:
                self._unpack_stats.note_gpu(
                    entry.timing[0].elapsed_time(entry.timing[1])
                )
            except Exception:  # stats only
                logger.debug("[UNPACK-PROF] GPU timing unavailable", exc_info=True)
        entry.owner = None
        pool = self._pool
        if pool is not None:
            pool.release(entry.slots)

    def _reap_deferred(self) -> int:
        """Return the slots of every deferred unpack that finished, whichever
        finished (not only a prefix: windows a moved forward stream waits for
        may finish out of order). Never waits; returns the slots returned."""
        with self._deferred_lock:
            if not self._deferred:
                return 0
            done = [entry for entry in self._deferred if entry.event.query()]
            if not done:
                return 0
            settled = set(map(id, done))
            self._deferred = deque(
                entry for entry in self._deferred if id(entry) not in settled
            )
        for entry in done:
            self._settle_deferred(entry)
        return sum(len(entry.slots) for entry in done)

    def _acquire_load_slots(self, pool: TransferSlotPool, n: int) -> list[Slot]:
        """``pool.acquire("load", n)`` for the deferred unpack.

        Deferred windows' slots come back only when a load thread reaps them
        (another thread may defer some while this one waits), so this never
        parks on the pool: it reaps every finished one, tries, and otherwise
        waits a poll period (or until another thread releases slots) and reaps
        again -- blocked on no one event. It takes whichever slots are free:
        scattered ones are unpacked in place a run at a time like one run
        (`_unpack_runs`), so it never holds out for a run. Deferred windows
        hold at most their share of the region (`_unpack_deferred`), so the
        rest frees up as fenced windows finish, whatever the forward stream's
        backlog.
        """
        t0 = None
        tried = None  # the release mark of the last failed try
        while True:
            self._reap_deferred()
            mark = pool.releases
            # A try sorts the free slots: only again once something changed.
            if tried != mark:
                slots = pool.try_acquire("load", n)
                if slots is not None:
                    break
                tried = mark
            if t0 is None:
                t0 = time.perf_counter()
            pool.wait_for_release(_DEFER_UNPACK_POLL_S, since=mark)
        if t0 is not None:
            self._unpack_stats.note_reap_wait((time.perf_counter() - t0) * 1000)
        return slots

    def _window_blocks(self, window: range, block_ids: list[int]) -> frozenset:
        """The KV blocks ``window``'s unpack writes."""
        per_chunk = self.chunk_size // self.virtual_block_size
        return frozenset(block_ids[window.start * per_chunk : window.stop * per_chunk])

    def _wait_deferred_writers(self, blocks: frozenset) -> None:
        """Wait on the host for the deferred unpacks that write any of
        ``blocks``: a block freed while its unpack was still queued may be
        handed to another request before the kernel ran. A host wait
        (`_wait_on_host`), polled under ATOM_HOST_WAIT_POLL_US."""
        with self._deferred_lock:
            writers = [entry for entry in self._deferred if entry.blocks & blocks]
        for entry in writers:
            t0 = time.perf_counter()
            _wait_on_host(entry.event)
            self._unpack_stats.note_reap_wait((time.perf_counter() - t0) * 1000)

    def _drain_deferred(self) -> None:
        """At close: wait for every deferred unpack and return its slots; a
        window whose stream cannot be fenced keeps its slots quarantined."""
        if not getattr(self, "_deferred", None):
            return
        with self._deferred_lock:
            entries = list(self._deferred)
            self._deferred.clear()
        pool = self._pool
        for entry in entries:
            try:
                _wait_on_host(entry.event)
            except Exception:  # noqa: BLE001  # the slots stay out of use
                if pool is not None:
                    pool.quarantine(
                        entry.slots, reason="a deferred unpack did not fence"
                    )
                continue
            self._settle_deferred(entry)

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
            "quarantined_slots=save:%d,load:%d dp_rank=%d pid=%d",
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
            self._profile_dp_rank(),
            os.getpid(),
        )


def _synchronize(device: torch.device) -> None:
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)


__all__ = ["KVStoreOffloadConnector"]
