# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""A per-request state tier on the Mooncake Store: KV chunks plus checkpoint
images of a copy-checkpointed state (Kimi-K3's KDA state, or a DSpark draft
window kept as state), one image object per (PP stage, TP rank) and prefix
hash, moved GPUDirect from HBM lanes. A load's scatter is queued on the
forward's stream, which waits on no device work (`StoreStateCodec.get`).

The tier's worker and scheduler halves are the ones Kimi-K3 runs over LMCache
(`hybrid.kimi_k3`), mixed in front of the Store's; only the codec is the
Store's own (`StoreStateCodec`)."""

from __future__ import annotations

import logging
import queue
import threading
import time
from collections import deque
from collections.abc import Callable
from concurrent.futures import Future

import torch

from atom.kv_transfer.offload import config as offcfg
from atom.kv_transfer.offload._offload_common import (
    _SAVE_ABANDON_MARGIN_S,
    max_pending_saves_configured,
)
from atom.kv_transfer.offload.hybrid.kimi_k3.connector import (
    _SAVE_STALL_DEFAULT_S,
    KimiK3OffloadConnector,
    KimiK3StateScheduling,
)
from atom.kv_transfer.offload.hybrid.kimi_k3.staging import StagedTransfer
from atom.kv_transfer.offload.hybrid.kimi_k3.state_object import TouchResult
from atom.kv_transfer.offload.kv_store import pool as pool_mod
from atom.kv_transfer.offload.mooncake_store import client as store_client
from atom.kv_transfer.offload.mooncake_store.async_lookup import DaemonExecutor
from atom.kv_transfer.offload.mooncake_store.scheduler import (
    MooncakeStoreOffloadScheduler,
    monotonic_clock_id,
)
from atom.kv_transfer.offload.mooncake_store.worker import (
    MooncakeStoreOffloadConnector,
)
from atom.model_engine.prefix_hash import chained_block_hashes
from atom.model_engine.state_offload import (
    _HASH_MASK,
    state_image_key,
    state_key_prefixes,
    state_tier_chunk_tokens,
)
from atom.utils import envs

logger = logging.getLogger("atom")

#: The lanes `StateOffloadTier`'s store thread packs into and puts from: it
#: runs one store at a time, and the second is a spare: a put that gave up
#: with RDMA work possibly posted retires its lane for good, and stores go on
#: in the other (with one, the process would store no image any more).
STATE_LANES = 2
#: The lanes a load gets its image into. A lane comes back once the scatter
#: queued from it on the forward's stream has run, so this many loads can sit
#: queued behind the forwards before the next waits for the oldest of them.
STATE_LOAD_LANES = 4
#: Seconds a store waits for its lane, or a load for a load lane, before it
#: fails.
LANE_WAIT_S = 30.0
#: Every lane starts on this alignment: the gather and the scatter built at
#: warm-up (`StagedTransfer.warm`, over an aligned buffer) then serve every
#: lane, whatever the image's size.
_LANE_ALIGN = 4096
#: Seconds between two looks at the oldest queued scatter while a load waits
#: for a lane: a poll, not a device wait.
_LANE_POLL_S = 0.001
#: Seconds between two warnings of one kind about failed state loads.
_LOAD_WARNING_INTERVAL_S = 30.0


class _DeviceBlob:
    """A device tensor where `StagedTransfer` expects a MemoryObj."""

    def __init__(self, tensor: torch.Tensor) -> None:
        self.tensor = tensor


class _QueuedScatter:
    """A load's scatter queued on a stream from load lane `lane`: the lane and
    `owner` (what the scatter reads besides the lane: its uploaded segment
    addresses) are kept until `done`, an event recorded behind it on
    `stream`, has completed."""

    __slots__ = ("done", "lane", "owner", "stream")

    def __init__(self, lane: int, done, owner, stream) -> None:
        self.lane = lane
        self.done = done
        self.owner = owner
        self.stream = stream


def _same_stream(a, b) -> bool:
    """Whether `a` and `b` are one stream: `torch.cuda.Stream` objects compare
    by the stream they wrap (`current_stream()` makes a new object a call)."""
    if a is b:
        return True
    try:
        return bool(a == b)
    except Exception:  # noqa: BLE001  # an object that cannot say is another
        return False


# A worker's image keys (`state_key_prefixes`, `state_image_key`) are named
# where a pool's image layer names its own too.
_image_key = state_image_key


class StoreImageProbe:
    """The image keys a KV lookup also asks for: every holder's key at each
    chunk boundary a joint load may resume at, so images another process
    stored are found too. An image is found when all holders have their part."""

    def __init__(
        self,
        namespace: str,
        world: int,
        holders,
        layout_id: str,
        hash_block_size: int,
        chunk_tokens: int,
    ) -> None:
        self._prefixes = [
            state_key_prefixes(namespace, rank, world, layout_id)[0] for rank in holders
        ]
        self._hash_block_size = int(hash_block_size)
        self._blocks_per_chunk = int(chunk_tokens) // self._hash_block_size

    def keys(self, seq) -> tuple[list[int], list[str]]:
        """The candidate boundaries' prefix hashes, and their keys hash by hash."""
        hbs, step = self._hash_block_size, self._blocks_per_chunk
        # `BlockManager._joint_kv_boundary`'s cap, at most the prompt, floored
        # to the chunk grid a joint load resumes on.
        last = min(seq.num_prompt_tokens // hbs, -(-seq.num_tokens // hbs) - 1)
        last -= last % step
        if last < step:
            return [], []
        # The engine's chain (`BlockManager._chain_to`), off its caches: this
        # runs on the lookup thread.
        chain = chained_block_hashes(seq.token_ids, hbs, 0, last, seq.cache_seed)
        hashes = chain[step - 1 :: step]
        return hashes, [_image_key(p, h) for h in hashes for p in self._prefixes]

    def image_keys(self, h: int) -> list[str]:
        """Every holder's key of the image at prefix hash ``h``."""
        return [_image_key(p, h) for p in self._prefixes]

    def present(self, hashes: list[int], codes: list) -> list[int]:
        """The hashes every holder's key is present for."""
        n = len(self._prefixes)
        return [
            h
            for i, h in enumerate(hashes)
            if all(code == 1 for code in codes[i * n : (i + 1) * n])
        ]


class StoreStateCodec:
    """`StateByteCodec`'s contract over the Store, which evicts on its own; a
    lane that RDMA work may still reach is retired, as KV slots are quarantined.

    A store packs its image into the store lane and puts it from there. A load
    gets its image into a load lane and queues the scatter into the request's
    slot on the forward's stream (`forward_stream`), reporting as soon as it
    is queued, as a KV window's in-place unpack: whatever reads the slot is
    the request's next forward, enqueued on that stream after the report, so
    behind the scatter. Nothing waits on the device: on a PP producer's last
    stage those waits lasted as long as the forwards queued ahead of them.
    The lane comes back once an event recorded behind the scatter completed.
    Without a forward stream (a backend that stages on side streams) a load
    scatters on the codec's own stream and waits for it, as before.
    """

    _max_entries = None

    def __init__(
        self,
        backend,
        staged: StagedTransfer,
        entry_bytes: int,
        *,
        client,
        key_prefix: str,
        group_prefix: str,
        device,
        lanes: int = STATE_LANES,
        load_lanes: int = STATE_LOAD_LANES,
        forward_stream: Callable[[], object] | None = None,
        on_unsettled_put: Callable[[str], None] | None = None,
        load_refusal: Callable[[], str | None] | None = None,
        warn: Callable[..., None] | None = None,
    ) -> None:
        self._backend = backend
        self._staged = staged
        self.entry_bytes = int(entry_bytes)
        if self.entry_bytes <= 0:
            raise ValueError("state entry bytes must be > 0")
        if int(lanes) < 1 or int(load_lanes) < 1:
            raise ValueError("a state codec needs a store lane and a load lane")
        self._client = client
        self._key_prefix = key_prefix
        self._group_prefix = group_prefix
        self._on_unsettled_put = on_unsettled_put
        self._load_refusal = load_refusal
        # The forward's stream as the worker knows it now; None where the
        # backend stages on side streams.
        self._forward_stream = forward_stream or (lambda: None)
        self._warn = warn
        # Store lanes first, then load lanes, each on its own aligned stride.
        self._store_lanes = int(lanes)
        self._load_lanes = int(load_lanes)
        stride = -(-self.entry_bytes // _LANE_ALIGN) * _LANE_ALIGN
        self._lanes = torch.empty(
            (self._store_lanes + self._load_lanes, stride),
            dtype=torch.uint8,
            device=device,
        )
        client.register(self._lanes.data_ptr(), self._lanes.numel())
        self._on_device = self._lanes.is_cuda
        self._free: queue.SimpleQueue[int] = queue.SimpleQueue()
        for lane in range(self._store_lanes):
            self._free.put(lane)
        self._load_free: queue.SimpleQueue[int] = queue.SimpleQueue()
        for lane in range(self._store_lanes, self._store_lanes + self._load_lanes):
            self._load_free.put(lane)
        self._retired = 0
        self._retired_loads = 0
        # Loads' scatters queued and not yet seen to have run, oldest first.
        # The lock also orders a load's queueing against a stream switch
        # (`follow_forward_stream`).
        self._queued: deque[_QueuedScatter] = deque()
        self._queued_lock = threading.Lock()
        self._next_warning_at: dict[str, float] = {}
        self._warned_verify = False
        self._closed = False
        # Per load thread: its last get's waits (`last_load_ms`).
        self._load_timing = threading.local()

    def key(self, h: int) -> str:
        return _image_key(self._key_prefix, h)

    def _group(self, h: int) -> str:
        return f"{self._group_prefix}/{int(h) & _HASH_MASK:016x}"

    def _lane(self, lane: int) -> torch.Tensor:
        """Lane `lane`'s image bytes: a contiguous view of its first
        `entry_bytes`."""
        return self._lanes[lane, : self.entry_bytes]

    def _is_load_lane(self, lane: int) -> bool:
        return lane >= self._store_lanes

    def _free_lane(self, lane: int) -> None:
        (self._load_free if self._is_load_lane(lane) else self._free).put(lane)

    def _take_lane(self) -> int:
        """A store lane, waiting at most `LANE_WAIT_S` for it."""
        try:
            return self._free.get(timeout=LANE_WAIT_S)
        except queue.Empty:
            raise RuntimeError(
                f"no state lane came free in {LANE_WAIT_S:.0f}s "
                f"({self._retired} retired)"
            ) from None

    def _retire(self, lane: int, why: str) -> None:
        loads = self._is_load_lane(lane)
        if loads:
            self._retired_loads += 1
        else:
            self._retired += 1
        logger.error(
            "Mooncake Store state tier: %s lane %d retired for good: %s",
            "load" if loads else "store",
            lane,
            why,
        )
        if loads and self._loads_exhausted():
            logger.error(
                "Mooncake Store state tier: every load lane is retired; state "
                "images are not loaded for the life of the process"
            )
        elif not loads and self._exhausted():
            logger.error(
                "Mooncake Store state tier: every store lane is retired; state "
                "images are not stored for the life of the process"
            )

    def _exhausted(self) -> bool:
        """Every store lane retired: nothing is stored any more."""
        return self._retired >= self._store_lanes

    def _loads_exhausted(self) -> bool:
        """Every load lane retired: nothing is loaded any more."""
        return self._retired_loads >= self._load_lanes

    def _settle(self, lane: int, code: int, seconds: float) -> bool:
        """Free `lane` if no NIC access can still reach it, else retire it."""
        if store_client.buffer_settled(code, seconds):
            self._free_lane(lane)
            return True
        self._retire(
            lane,
            f"a transfer gave up after {seconds:.0f}s "
            f"({store_client.describe(code)}) with RDMA work possibly posted",
        )
        return False

    def _distrust(self, why: str) -> None:
        if self._on_unsettled_put is not None:
            self._on_unsettled_put(why)

    def _refused(self) -> bool:
        return self._refusal() is not None

    def _refusal(self) -> str | None:
        """Why no load may run now (every load lane retired, or the worker's
        load refusal: a taint mark, or no answer about one); None when it may."""
        if self._loads_exhausted():
            return "every load lane is retired"
        return None if self._load_refusal is None else self._load_refusal()

    @staticmethod
    def _past(deadline, h: int, what: str) -> bool:
        if deadline is None or time.monotonic() < deadline:
            return False
        logger.warning(
            "Mooncake Store state tier: %s of hash %d dropped, past its deadline",
            what,
            h,
        )
        return True

    def _load_failed(self, kind: str, detail: str, h: int) -> bool:
        """Warn of a failed load, once per kind and interval; False."""
        message = (
            "Mooncake Store state tier: a state image load failed (%s: %s), "
            "hash=%x; the request recomputes"
        )
        if self._warn is not None:
            self._warn(f"state_load:{kind}", message, kind, detail, h)
            return False
        now = time.monotonic()
        if now >= self._next_warning_at.get(kind, 0.0):
            self._next_warning_at[kind] = now + _LOAD_WARNING_INTERVAL_S
            logger.warning(message, kind, detail, h)
        return False

    def put(self, h: int, unit_ids, on_source_released=None, deadline=None) -> bool:
        if self._exhausted():
            if on_source_released is not None:
                on_source_released()
            return False
        key = self.key(h)
        if self._client.exists([key])[0] == 1:
            if on_source_released is not None:
                on_source_released()
            return True
        lane = self._take_lane()
        if self._past(deadline, h, "store"):
            # The engine may have handed the units to another request: their
            # bytes would go out under this key, found by every instance.
            self._free.put(lane)
            return False
        blob = _DeviceBlob(self._lane(lane))
        try:
            self._staged.pack_units(self._backend, unit_ids, blob)
        except BaseException:
            # A failed pack drained the device: nothing reads or writes the lane.
            self._free.put(lane)
            raise
        # `pack` synchronized its stream: the units are no longer read.
        if on_source_released is not None:
            on_source_released()
        clock = store_client.CallClock()
        try:
            [code] = self._client.put(
                [key],
                [self._lane(lane).data_ptr()],
                [self.entry_bytes],
                group_ids=[self._group(h)],
            )
        except store_client.CallRefused:
            self._free.put(lane)
            raise
        except BaseException as exc:
            self._retire(lane, "a put raised")
            self._distrust(f"a state image put raised {exc!r}")
            raise
        seconds = clock.seconds()
        if not self._settle(lane, code, seconds):
            self._distrust(f"a state image put gave up after {seconds:.0f}s")
        return code == 0

    def get(self, h: int, slot, deadline=None) -> bool:
        """Get image `h` into a load lane and queue its scatter into `slot` on
        the forward's stream; True once queued (see the class docstring).

        Fails closed, into a recompute: no lane within `LANE_WAIT_S`, a get
        that is not the whole image, a load refusal (a taint mark) before or
        during the get, and a deadline passed before the scatter is queued
        each fail with nothing written into the slot. A raising get retires
        its lane (RDMA may still write it); a raising scatter frees it once
        the device is idle.
        """
        if self._refused():
            return False
        t_lane0 = time.perf_counter()
        lane = self._take_load_lane(h)
        if lane is None:
            return False
        if self._past(deadline, h, "load"):
            self._free_lane(lane)
            return False
        t_get0 = time.perf_counter()
        clock = store_client.CallClock()
        try:
            [code] = self._client.get(
                [self.key(h)], [self._lane(lane).data_ptr()], [self.entry_bytes]
            )
        except store_client.CallRefused:
            self._free_lane(lane)
            raise
        except BaseException:
            # A get's late RDMA writes only this lane, never the owners'.
            self._retire(lane, "a get raised")
            raise
        self._note_load_waits(h, t_lane0, t_get0)
        if code != self.entry_bytes:
            # A miss (the Store evicted it) or not the whole image: recompute.
            # A lane RDMA may still reach is retired instead, and logged there.
            if self._settle(lane, code, clock.seconds()):
                got = f"{code} of {self.entry_bytes} bytes"
                self._load_failed(
                    "get_failed", store_client.describe(code) if code < 0 else got, h
                )
            return False
        if self._past(deadline, h, "load"):
            # The engine may have handed the slot to another request.
            self._free_lane(lane)
            return False
        refusal = self._refusal()
        if refusal is not None:
            # A taint mark placed while the get ran: what it read may be
            # garbage, so none of it reaches the slot.
            self._free_lane(lane)
            return self._load_failed("store_distrusted", refusal, h)
        try:
            views = self._backend.state_entry_views(slot)
        except BaseException:
            self._free_lane(lane)
            raise
        if self._past(deadline, h, "load"):
            # The look at the taint mark is a call to the Store's master: the
            # deadline may have passed during it.
            self._free_lane(lane)
            return False
        stream = self._forward_stream()
        if stream is None:
            return self._unpack_now(lane, views, h, slot)
        try:
            owner = self._staged.scatter_on(self._lane(lane), views, stream)
            done = self._record_done(stream)
        except BaseException:
            self._free_once_device_idle(lane)
            raise
        self._queue(_QueuedScatter(lane, done, owner, stream))
        self._verify_loaded(h, slot, stream)
        return True

    def _note_load_waits(self, h: int, t_lane0: float, t_get0: float) -> None:
        """Keep this load's waits for `last_load_ms`: for a lane, and in the
        Store's get. On a hip Store a get of the worker's own segment is a
        device copy that waits for every forward queued on the device's null
        stream, where the stage's forwards run: that wait is the get's."""
        now = time.perf_counter()
        lane_ms = (t_get0 - t_lane0) * 1000
        get_ms = (now - t_get0) * 1000
        self._load_timing.last = (lane_ms, get_ms)
        logger.debug(
            "Mooncake Store state tier: load of hash %x waited %.1fms for a "
            "lane, %.1fms in its get",
            h,
            lane_ms,
            get_ms,
        )

    def last_load_ms(self) -> tuple[float, float] | None:
        """The calling thread's last load: ms waiting for a load lane, and ms
        in the Store's get; None before its first."""
        return getattr(self._load_timing, "last", None)

    def _unpack_now(self, lane: int, views, h: int, slot) -> bool:
        """The scatter on the codec's own stream, waited for: where no forward
        stream orders the slot's reader after it."""
        try:
            self._staged.unpack(_DeviceBlob(self._lane(lane)), views)
        finally:
            # `unpack` synchronized, or drained the device before raising.
            self._free_lane(lane)
        self._verify_loaded(h, slot, None)
        return True

    @staticmethod
    def _record_done(stream):
        """An event at the current end of `stream`."""
        done = torch.cuda.Event()
        done.record(stream)
        return done

    def _queue(self, entry: _QueuedScatter) -> None:
        """Keep `entry` until its scatter ran. If the forwards moved to another
        stream since the load read it, the one they run on now waits for the
        scatter; a switch after this is handled by `follow_forward_stream`.
        Both under one lock, so neither misses the other."""
        with self._queued_lock:
            self._queued.append(entry)
            current = self._forward_stream()
            if current is None or _same_stream(current, entry.stream):
                return
            try:
                current.wait_event(entry.done)
                return
            except Exception:
                logger.exception(
                    "Mooncake Store state tier: the forwards' stream could not "
                    "wait for a state scatter; waiting for it here"
                )
        # Nothing orders the slot's reader after the scatter: wait for it.
        entry.done.synchronize()

    def follow_forward_stream(self, stream) -> None:
        """Work `stream` runs from now waits for every scatter still queued on
        another one, whose loads may have reported already: the stream the
        forwards move to (`set_forward_stream`), and the stream of the thread
        a load's report leaves from (`get_finished`), which enqueues the
        forwards that read the slot. Nothing on a stream the scatters are on.
        """
        if stream is None:
            return
        with self._queued_lock:
            for entry in self._queued:
                if not _same_stream(entry.stream, stream):
                    stream.wait_event(entry.done)

    def order_this_thread_after_queued(self) -> None:
        """`follow_forward_stream` for the calling thread's current stream:
        the forwards it enqueues from now run behind every queued scatter."""
        if self._on_device and self.queued_scatters():
            self.follow_forward_stream(self._current_stream())

    def _current_stream(self):
        return torch.cuda.current_stream(self._lanes.device)

    def queued_scatters(self) -> int:
        """Loads whose scatter is not yet seen to have run."""
        with self._queued_lock:
            return len(self._queued)

    def _release_ran_scatters(self) -> None:
        """Free the lanes of queued scatters that ran, in any order, without
        waiting. A device that cannot say retires them all."""
        ran = []
        with self._queued_lock:
            if not self._queued:
                return
            try:
                ran = [entry for entry in self._queued if entry.done.query()]
            except Exception:  # the device failed: nothing is reused
                logger.exception(
                    "Mooncake Store state tier: a queued state scatter could not "
                    "be queried"
                )
                self._retire_queued_locked("its scatter could not be queried")
                return
            for entry in ran:
                self._queued.remove(entry)
        for entry in ran:
            self._load_free.put(entry.lane)

    def _retire_queued_locked(self, why: str) -> None:
        while self._queued:
            self._retire(self._queued.popleft().lane, why)

    def _take_load_lane(self, h: int) -> int | None:
        """A load lane, the lanes of scatters that ran freed first. With none
        free, waits for the oldest queued scatter to run (polling its event,
        not waiting on the device); None after `LANE_WAIT_S`."""
        deadline = time.monotonic() + LANE_WAIT_S
        while True:
            self._release_ran_scatters()
            try:
                return self._load_free.get_nowait()
            except queue.Empty:
                pass
            if self._loads_exhausted():
                return None
            now = time.monotonic()
            if now >= deadline:
                self._load_failed(
                    "lane_timeout",
                    f"no load lane came free in {LANE_WAIT_S:.0f}s "
                    f"({self._retired_loads} retired, "
                    f"{self.queued_scatters()} scatters queued)",
                    h,
                )
                return None
            with self._queued_lock:
                oldest = self._queued[0] if self._queued else None
            if oldest is None:
                # Every free lane is in another load's get: wait for one back.
                try:
                    return self._load_free.get(timeout=min(deadline - now, 0.05))
                except queue.Empty:
                    continue
            self._wait_ran(oldest, deadline)

    def _wait_ran(self, entry: _QueuedScatter, deadline: float) -> None:
        """Until `entry`'s scatter ran, or `deadline`."""
        while time.monotonic() < deadline:
            try:
                if entry.done.query():
                    return
            except Exception:  # noqa: BLE001  # `_release_ran_scatters` retires them
                return
            time.sleep(_LANE_POLL_S)

    def _free_once_device_idle(self, lane: int) -> None:
        """After a scatter raised: free its lane once nothing queued can still
        read it, or retire it when the device cannot be fenced."""
        try:
            if self._lanes.is_cuda:
                torch.cuda.synchronize(self._lanes.device)
        except Exception:
            logger.exception(
                "Mooncake Store state tier: the device did not fence after a "
                "state scatter failed"
            )
            self._retire(lane, "a scatter failed and the device did not fence")
            return
        self._free_lane(lane)

    def _verify_loaded(self, h: int, slot, stream) -> None:
        """`ATOM_STATE_IMAGE_VERIFY`: the backend compares the slot with its
        image's sums as stored, behind the scatter (`verify_loaded_image`). A
        check that raises costs the check, never the load."""
        verify = getattr(self._backend, "verify_loaded_image", None)
        if verify is None:
            return
        try:
            verify(h, slot, stream)
        except Exception:
            if not self._warned_verify:
                self._warned_verify = True
                logger.warning(
                    "Mooncake Store state tier: a loaded image could not be "
                    "verified",
                    exc_info=True,
                )

    def touch(self, h: int) -> TouchResult:
        return self.touch_many([h])[0]

    def touch_many(self, hashes) -> list[TouchResult]:
        # `exists` grants a short read lease but does not reorder eviction.
        # A negative code (`RPC_FAIL`) is unanswered: kept, as a raising touch.
        found = self._client.exists([self.key(h) for h in hashes])
        return [
            TouchResult.GONE if code == 0 else TouchResult.PRESENT for code in found
        ]

    def _settle_queued(self) -> bool:
        """Wait for every queued scatter to run; False if the device could
        not say (their lanes are then retired)."""
        while True:
            with self._queued_lock:
                if not self._queued:
                    return True
                entry = self._queued[0]
            try:
                entry.done.synchronize()
            except Exception:
                logger.exception(
                    "Mooncake Store state tier: a queued state scatter did not "
                    "fence at close"
                )
                with self._queued_lock:
                    self._retire_queued_locked("its scatter did not fence")
                return False
            with self._queued_lock:
                if self._queued and self._queued[0] is entry:
                    self._queued.popleft()
            self._load_free.put(entry.lane)

    def close(self) -> None:
        """Unregister the lanes, unless a retired one may still be reached;
        after the tier's threads are joined, before the client closes. A
        scatter still queued reads its lane: waited for first."""
        if self._closed:
            return
        self._closed = True
        self._settle_queued()
        retired = self._retired + self._retired_loads
        if retired:
            pool_mod._UNSETTLED_ALLOCATIONS.append(self._lanes)
            logger.warning(
                "Mooncake Store state tier: %d retired lane(s); its %d bytes stay "
                "registered and allocated for the life of the process",
                retired,
                self._lanes.numel(),
            )
        else:
            self._client.unregister(self._lanes.data_ptr())


class NullStateCodec:
    """A PP stage holding none of the state (a draft window's other stages):
    every image it is asked for is whole at no bytes, so the stages' joint
    verdict is the stages' that hold some."""

    _max_entries = None
    entry_bytes = 0

    def put(self, h: int, unit_ids, on_source_released=None, deadline=None) -> bool:
        if on_source_released is not None:
            on_source_released()
        return True

    def get(self, h: int, slot, deadline=None) -> bool:
        return True

    def touch(self, h: int) -> TouchResult:
        return TouchResult.PRESENT

    def touch_many(self, hashes) -> list[TouchResult]:
        return [TouchResult.PRESENT] * len(hashes)

    def close(self) -> None:
        """Nothing to release."""


class MooncakeStoreStateConnector(
    KimiK3OffloadConnector, MooncakeStoreOffloadConnector
):
    """The state tier over the Store's KV worker."""

    def __init__(self, config) -> None:
        super().__init__(config)
        # A Store `exists` has no timeout: touches run off the step thread, on
        # a daemon a hung call cannot hold the process's exit with.
        self._touch_executor = DaemonExecutor("state-touch")
        self._touch_queue: list = []
        self._touch_inflight: tuple[list, Future] | None = None

    def close(self) -> None:
        self._touch_executor.shutdown()
        super().close()

    def _state_transfer_deadline(self, metadata) -> float:
        # The KV saves' window from the scheduler's stamp: a store past it could
        # publish reclaimed units by key, a load write a reclaimed slot.
        dispatched_at = self._dispatch_time(
            metadata.state_dispatched_at,
            metadata.state_dispatch_clock,
            time.monotonic(),
            "a step's state transfer",
        )
        return dispatched_at + self._source_read_window_s

    def _joint_park_window_s(self) -> float:
        # The engine's window on the Store, past every load's deadline.
        return self._store_cfg.save_abandon_timeout_s

    def _stop_client_users(self) -> bool:
        # A touch still inside `exists` keeps the client open.
        inflight = self._touch_inflight
        return super()._stop_client_users() and (inflight is None or inflight[1].done())

    def _client_kept_open(self) -> None:
        inflight = self._touch_inflight
        if inflight is None or inflight[1].done():
            super()._client_kept_open()
            return
        logger.warning(
            "Mooncake Store state tier: a touch is still inside the Store; the "
            "Store client stays open"
        )

    def _pushes_load_terminal(self, completion) -> bool:
        # A load paired with a state image settles in the joint park (`get_finished`).
        park = self._joint_park
        return not (park.waits_for(completion) or park.expired(completion))

    def _touch_states(self, metadata) -> None:
        """A step's touches in one `exists` on the touch thread: on the Store
        each is a master round trip with no timeout, not a dict move as on
        LMCache. Touches made while one batch is out ride the next, one per
        hash: another for a queued hash is answered as a failed touch is, kept
        unrefreshed, so a hung master cannot grow the queue."""
        touches = getattr(metadata, "state_touches", None)
        if not touches or self._state_tier is None:
            super()._touch_states(metadata)
            return
        queued = {touch.prefix_hash for touch in self._touch_queue}
        for touch in touches:
            if touch.prefix_hash in queued:
                self._touch_verdicts[touch] = TouchResult.PRESENT
            else:
                queued.add(touch.prefix_hash)
                self._touch_queue.append(touch)
        self._send_touches()

    def _send_touches(self) -> None:
        if self._touch_inflight is not None or not self._touch_queue:
            return
        touches, self._touch_queue = self._touch_queue, []
        hashes = [touch.prefix_hash for touch in touches]
        codec = self._state_tier.codec
        future = self._touch_executor.submit(codec.touch_many, hashes)
        self._touch_inflight = (touches, future)

    def _emit_touch_verdicts(self, out) -> None:
        """Also the verdicts of a touch batch that finished since the last
        call. The engine's admission hold (`OFFLOAD_LOOKUP_DEFER_S`) bounds
        how long a request waits for one."""
        inflight = self._touch_inflight
        if inflight is not None and inflight[1].done():
            touches, future = inflight
            self._touch_inflight = None
            try:
                found = future.result()
            except Exception:
                # Says nothing about the bytes: kept, not refreshed.
                if not self._warned_touch_failure:
                    self._warned_touch_failure = True
                    logger.warning(
                        "Mooncake Store state tier: a touch failed; failed "
                        "touches keep the images indexed",
                        exc_info=True,
                    )
                found = [TouchResult.PRESENT] * len(touches)
            self._touch_verdicts.update(zip(touches, found))
            self._send_touches()
        super()._emit_touch_verdicts(out)

    def _make_state_codec(self, backend, spec, entry_bytes, layout_id, rank, world):
        if not entry_bytes:
            return NullStateCodec()
        device = self._codec.device
        key_prefix, group_prefix = state_key_prefixes(
            self._namespace, rank, world, layout_id
        )
        # Never allocates: the lanes are on its device, so it packs in place.
        staged = StagedTransfer(device, staging_buffer_bytes=entry_bytes)
        return StoreStateCodec(
            backend,
            staged,
            entry_bytes,
            client=self._client,
            key_prefix=key_prefix,
            group_prefix=group_prefix,
            device=device,
            # Where a load queues its scatter: the forward's stream, as the KV
            # worker's in-place copies stage on it (None on a side-stream
            # backend, where a load waits for its own scatter).
            forward_stream=lambda: self._forward_stream,
            on_unsettled_put=self._distrust_store,
            load_refusal=lambda: self._load_refusal(self._client),
            warn=self._warn_rate_limited,
        )

    def get_finished(self):
        """Also: before a state load's report leaves, this thread's stream
        waits for every scatter still queued on another one (none on the
        forward's: a same-stream order needs no wait). The forwards that read a
        reported slot are enqueued after this, so they run behind its scatter
        even where a runner moved the forwards without saying so."""
        out = super().get_finished()
        codec = getattr(getattr(self, "_state_tier", None), "codec", None)
        order = getattr(codec, "order_this_thread_after_queued", None)
        if order is not None:
            order()
        return out

    def set_forward_stream(self, stream) -> None:
        """Also: the stream the forwards move to waits for every state scatter
        still queued on another one (`StoreStateCodec.follow_forward_stream`):
        their loads may have reported, and the requests' next forwards run on
        the new one. A runner that reports the same stream before each forward
        moves nothing."""
        previous = self._forward_stream
        super().set_forward_stream(stream)
        current = self._forward_stream
        if current is None or (
            previous is not None and _same_stream(previous, current)
        ):
            return
        codec = getattr(getattr(self, "_state_tier", None), "codec", None)
        follow = getattr(codec, "follow_forward_stream", None)
        if follow is not None:
            follow(current)


class MooncakeStoreStateScheduler(KimiK3StateScheduling, MooncakeStoreOffloadScheduler):
    """The state tier over the Store's chunked KV scheduling."""

    # `multi` routes the state face to the sub that says it hosts the tier.
    has_state_tier = True
    # Loads start on any tick (`Scheduler._early_load_tier_prefixes`): a joint
    # load's image is queued at admission and published right before the next
    # metadata is built, by a batch or by the idle dispatch alike
    # (`_publish_state_loads`), so its KV leg and its image leave in one
    # metadata and the workers' joint park holds the request until both
    # report. The renewal before the load stays synchronous (below), which is
    # what keeps the two legs in one build.
    supports_early_load = True
    # Early block release has not run under a joint KV-and-state load.
    _supports_early_block_release = False
    # A parked renewal would hold the KV leg while the state leg lands.
    supports_async_renew = False
    # When this step's first state transfer was enqueued, just after the engine
    # pinned its units or committed its slot: where their reclaim clocks start.
    _state_dispatched_at: float | None = None

    def _save_stall_s(self) -> float:
        # Under the Store's own abandon window, not LMCache's pin timeout.
        timeout = self.save_abandon_timeout_s()
        margin = min(_SAVE_ABANDON_MARGIN_S, timeout / 5)
        return min(_SAVE_STALL_DEFAULT_S, timeout - margin)

    def _kv_saves_uncapped(self) -> bool:
        # With the saves that overlap (`KVStoreOffloadScheduler`), one switch.
        return envs.ATOM_STORE_UNCAPPED_SAVES

    def _stamp_state_dispatch(self, transfers) -> None:
        if transfers and self._state_dispatched_at is None:
            self._state_dispatched_at = time.monotonic()

    def enqueue_state_loads(self, loads) -> bool:
        self._stamp_state_dispatch(loads)
        return super().enqueue_state_loads(loads)

    def enqueue_state_stores(self, stores) -> bool:
        self._stamp_state_dispatch(stores)
        return super().enqueue_state_stores(stores)

    def build_connector_meta(self):
        meta = super().build_connector_meta()
        if meta.state_stores or meta.state_loads:
            meta.state_dispatched_at = self._state_dispatched_at
            meta.state_dispatch_clock = monotonic_clock_id()
        self._state_dispatched_at = None
        return meta

    def bind_block_manager(self, block_manager) -> None:
        """Images are also found by key, in the KV lookup's RPC: the engine
        index knows only those this process stored. A draft window's images
        are stored with at least one in flight per state slot
        (`_bound_window_stores`); K3's under the save bound."""
        super().bind_block_manager(block_manager)
        coordinator = block_manager.paged_state_checkpoints
        index = block_manager.state_offload
        if coordinator is None or index is None:
            return
        self._bound_window_stores(block_manager, index)
        if not index.can_load:
            return
        hbs = block_manager.hash_block_size
        chunk = state_tier_chunk_tokens(self._config)
        if not chunk or chunk % hbs:
            return  # no joint load resumes from the tier
        spec = coordinator.store.spec
        world = offcfg.lmcache_replica_world_size(self._config)
        stages = int(getattr(self._config, "pipeline_parallel_size", 1) or 1)
        ranks = world // stages
        holders = [
            stage * ranks + rank
            for stage in (spec.pipeline_holders or range(stages))
            for rank in range(ranks)
        ]
        self._lookup_client.backend.image_probe = StoreImageProbe(
            self._namespace, world, holders, spec.layout_id, hbs, chunk
        )

    def _bound_window_stores(self, block_manager, index) -> None:
        """Raise the state stores' bound to at least one a state slot, for a
        draft window (`BlockManager.state_rebuild`) this engine stores.

        Each prompt-end anchor keeps the window as an image the next turn
        resumes from. An image stays pinned from its hand-out until the stage
        holding it gathered it, a pipeline round trip later, so under the save
        bound (`max(2, 2 x OFFLOAD_COPY_WORKERS) x pp_size`, 4 at PP2) the
        images queue unpinned, HBM spends them before their turn, and the
        next turn rebuilds the window. An explicit `max_pending_saves` or
        `OFFLOAD_MAX_PENDING_SAVES` is taken as given, and KV saves keep their
        own bound. A stalled Store can then pin up to `num_state_slots` images
        until the stale-pin reclaim (`reclaim_stale_state_store_pins`).
        ATOM_STORE_WINDOW_STORES_PER_SLOT=0 leaves the save bound alone.
        """
        if (
            block_manager.state_rebuild is None
            or not index.can_store
            or not envs.ATOM_STORE_WINDOW_STORES_PER_SLOT
        ):
            return
        kvc = getattr(self._config, "kv_transfer_config", None) or {}
        if max_pending_saves_configured(kvc):
            return
        slots = int(block_manager.num_state_slots)
        self._max_pending_state_stores = max(self._max_pending_state_stores, slots)
        logger.info(
            "%s: up to %d draft window stores in flight (%d state slots)",
            self.LABEL,
            self._max_pending_state_stores,
            slots,
        )

    def _renew_before_load(self, seq, sid: str, start: int, end: int) -> bool:
        """The KV chunks' renewal, asking for a joint load's state image too.

        In the same `exists` call: the image is read beside the chunks (its
        state get on the stage that holds it), and only its lookup's or its
        last touch's read lease kept it from eviction while the request waited
        for blocks. Every holder's part is asked (`StoreImageProbe.image_keys`);
        the load goes ahead whatever the answer, as the chunks' does: an image
        lost meanwhile fails its state get and the joint park fails the pair.
        Without a probe (an engine that loads no image by key) only the chunks
        are renewed.
        """
        probe = self._lookup_client.backend.image_probe
        joint = getattr(seq, "offload_joint", None)
        h = -1 if joint is None else int(joint.load_hash)
        if probe is None or h == -1:
            return super()._renew_before_load(seq, sid, start, end)
        images = tuple(probe.image_keys(h))
        held = self._lookup_client.renew(seq, start, end, images)
        self._perf_bump("renew_joint")
        logger.debug(
            "[OFFLOAD-LOOKUP] seq=%s renewed the leases of tokens [%d, %d) and "
            "of its state image %x (%d keys): the Store holds %d of the "
            "chunks' objects; dispatched whatever it holds",
            seq.id,
            start,
            end,
            h,
            len(images),
            held,
        )
        return True

    def _load_image_hashes(self, seq) -> tuple[int, ...]:
        """The joint load's state image must share the keeper's renewed lease."""
        joint = getattr(seq, "offload_joint", None)
        image_hash = -1 if joint is None else int(joint.load_hash)
        return () if image_hash == -1 else (image_hash,)

    def get_num_new_matched_tokens(self, seq):
        matched = super().get_num_new_matched_tokens(seq)
        # The lookup's found images, indexed before admission weighs them.
        for h in self._lookup_client.backend.take_found_images(str(seq.id)):
            self._block_manager.state_offload.note_stored(h)
        return matched
