# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""A per-request state tier on the Mooncake Store: KV chunks plus checkpoint
images of a copy-checkpointed state (Kimi-K3's KDA state), one image object
per (PP stage, TP rank) and prefix hash. TCP transfers use a pinned host
lane; RDMA transfers use an HBM lane.

The tier's worker and scheduler halves are the ones Kimi-K3 runs over LMCache
(`hybrid.kimi_k3`), mixed in front of the Store's; only the codec is the
Store's own (`StoreStateCodec`)."""

from __future__ import annotations

import hashlib
import logging
import queue
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Mapping
from concurrent.futures import Future
from itertools import takewhile

import torch

from atom.kv_transfer.offload import config as offcfg
from atom.kv_transfer.offload._offload_common import _SAVE_ABANDON_MARGIN_S
from atom.kv_transfer.offload.hybrid.kimi_k3.connector import (
    _SAVE_STALL_DEFAULT_S,
    KimiK3OffloadConnector,
    KimiK3StateScheduling,
)
from atom.kv_transfer.offload.hybrid.kimi_k3.staging import StagedTransfer
from atom.kv_transfer.offload.hybrid.kimi_k3.state_object import TouchResult
from atom.kv_transfer.offload.kv_store import pool as pool_mod
from atom.kv_transfer.offload.metadata import LMCacheOffloadMetadata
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
from atom.model_engine.state_offload import state_tier_chunk_tokens
from atom.utils import envs

logger = logging.getLogger("atom")

#: One lane per tier thread: `StateOffloadTier` runs one store and one load.
STATE_LANES = 2
#: Seconds a state transfer waits for a free lane before it fails.
LANE_WAIT_S = 30.0
_HASH_MASK = (1 << 64) - 1
# ATOM_STORE_STATE_DROP_SUPERSEDED: requests, successors and retired images
# remembered at once, and hashes a worker queues until their removal is due.
_RETENTION_CAP = 1 << 14
_REMOVE_QUEUE_CAP = 4096
# Seconds a removal waits on the worker. The Store refuses to remove a key under
# a read lease, and the request that retired the image looked it up or loaded it
# before it was released: its own lease is over by then. The margin covers a
# lookup, touch or load that was already on its way.
_REMOVE_DELAY_S = store_client.READ_LEASE_S + 1.0


class _StateBlob:
    """A registered lane where `StagedTransfer` expects a MemoryObj."""

    def __init__(self, tensor: torch.Tensor) -> None:
        self.tensor = tensor


def state_key_prefixes(
    namespace: str, rank: int, world: int, layout_id: str
) -> tuple[str, str]:
    """`(key prefix, group prefix)` of a worker's checkpoint images: keys per
    worker, groups per hash, so a checkpoint's parts are evicted together."""
    layout = hashlib.sha256(layout_id.encode()).hexdigest()[:16]
    return (
        f"{namespace}/w{int(rank)}of{int(world)}/state-{layout}",
        f"{namespace}/state-{layout}",
    )


def _image_key(key_prefix: str, h: int) -> str:
    return f"{key_prefix}/{int(h) & _HASH_MASK:016x}"


class MooncakeStoreStateMetadata(LMCacheOffloadMetadata):
    """A Store step also carries what became of superseded state images
    (`ATOM_STORE_STATE_DROP_SUPERSEDED`), as prefix hashes; no report back."""

    WORK_FIELDS = LMCacheOffloadMetadata.WORK_FIELDS + ("state_removes", "state_keeps")

    def __init__(self) -> None:
        super().__init__()
        # Superseded images each holding worker removes from the Store.
        self.state_removes: list[int] = []
        # Those of earlier steps stored again since: a worker that still holds
        # the removal back drops it.
        self.state_keeps: list[int] = []


class SupersededImages:
    """``ATOM_STORE_STATE_DROP_SUPERSEDED``: the Store tier's retention policy
    on the engine's `StateOffloadIndex` (`StateOffloadIndex.retention`).

    A request that resumed from image H (an HBM checkpoint, or a Store load
    that landed for it) and stored newer images of its prompt makes H
    superseded: the next turn of its conversation resumes from one of those,
    and H only holds Store capacity the KV chunks could use. H is retired --
    dropped from the index, kept out of discovery, and removed (non-force) by
    every holder -- once a successor is fresh in the Store: its store or a load
    of it landed within `fresh_s` seconds, or with 0 the index's verified window
    (touch verdicts are not evidence: an unanswered touch reads as present).
    Until then H stays the fallback, so a resume normally has one of the two.
    Not always: a successor the Store evicted inside the window is noticed only
    when its load or a touch misses, and Mooncake evicts by when a read lease
    runs out while a put grants none, so the newer image can go shortly before H.
    An image more than one request resumed from -- HBM restores (`restored`) and
    Store loads (`load_landed`) counted together, as they happen -- is a shared
    prefix and stays; that is checked again when a deferred retirement comes
    due. An image stored again is live again: its unsent removal and any pending
    retirement of it are dropped.
    """

    def __init__(self, fresh_s: float = 0.0) -> None:
        self._fresh_s = fresh_s
        self._resumed_from: OrderedDict = OrderedDict()
        # image -> requests that resumed from it (HBM restores + Store loads).
        self._uses: OrderedDict[int, int] = OrderedDict()
        # superseded image -> (successors any of which retires it, is_shared)
        self._waiting: OrderedDict[int, tuple[set[int], Callable]] = OrderedDict()
        self._by_successor: dict[int, set[int]] = {}
        # Store residency evidence of this policy's own: landed stores, loads.
        self._fresh: OrderedDict[int, float] = OrderedDict()
        self.retired: OrderedDict[int, None] = OrderedDict()
        self._pending: dict[int, None] = {}
        # Stored again after their removal went to the workers, which hold it
        # back for a while (`_REMOVE_DELAY_S`): they are told to drop it.
        self._kept: dict[int, None] = {}
        self.images_retired = 0

    # -- index events ------------------------------------------------------
    def load_landed(self, index, req_id, h: int) -> None:
        h = int(h)
        self._resumed_from[req_id] = h
        # A load that settles after its request was released is never taken.
        while len(self._resumed_from) > _RETENTION_CAP:
            self._resumed_from.popitem(last=False)
        self._count_use(h)
        self._resident(index, h)

    def restored(self, index, h: int) -> None:
        self._count_use(h)

    def stored(self, index, h: int) -> None:
        # Stored again: live, whatever was planned for it.
        if h in self.retired and h not in self._pending:
            self._kept[h] = None
        self.retired.pop(h, None)
        self._pending.pop(h, None)
        self._drop_waiting(h)
        self._resident(index, h)

    def released(self, index, req_id, resumed: int, stored, is_shared) -> None:
        loaded = self._resumed_from.pop(req_id, -1)
        if resumed == -1:
            resumed = loaded
        newer = {int(h) for h in stored if h != resumed}
        if resumed == -1 or not newer or self._shared(resumed, is_shared):
            return
        resumed = int(resumed)
        if any(self._is_fresh(index, h) for h in newer):
            self._retire(index, resumed)
            return
        successors = self._waiting.pop(resumed, (set(), None))[0] | newer
        self._waiting[resumed] = (successors, is_shared)
        for h in newer:
            self._by_successor.setdefault(h, set()).add(resumed)
        while len(self._waiting) > _RETENTION_CAP:
            self._drop_waiting(next(iter(self._waiting)))

    def stats(self) -> dict[str, int]:
        """Counters for the periodic `state checkpoints:` line."""
        return {"images_retired": self.images_retired}

    def forgotten(self, h: int) -> None:
        # Out of the index: earlier residency evidence no longer holds, and a
        # later discovery (`note_stored(found=True)`) does not restore it.
        self._fresh.pop(h, None)

    def has_removes(self) -> bool:
        """Whether images retired, or stored again, wait for the next metadata."""
        return bool(self._pending or self._kept)

    def take_removes(self) -> list[int]:
        removes = list(self._pending)
        self._pending.clear()
        return removes

    def take_kept(self) -> list[int]:
        kept = list(self._kept)
        self._kept.clear()
        return kept

    # -- internals ---------------------------------------------------------
    def _count_use(self, h: int) -> None:
        self._uses[h] = self._uses.pop(h, 0) + 1
        while len(self._uses) > _RETENTION_CAP:
            self._uses.popitem(last=False)

    def _shared(self, h: int, is_shared) -> bool:
        """More than one request resumed from `h`: the HBM restores and
        Store loads this policy counted, or HBM's own record while it holds
        the image."""
        return self._uses.get(h, 0) > 1 or is_shared(h)

    def _is_fresh(self, index, h: int) -> bool:
        # Still indexed too: a failed load or a negative touch since the
        # evidence has taken it out, and it is no fallback then.
        at = self._fresh.get(h)
        window = self._fresh_s or index.verified_for_s
        return (
            at is not None
            and window > 0
            and time.monotonic() - at <= window
            and h in index.hashes
        )

    def _resident(self, index, h: int) -> None:
        if h not in index.hashes:
            # A failed load (or a negative touch) dropped h meanwhile: as at
            # release (`_is_fresh`), an unindexed image is no fallback.
            return
        self._fresh[h] = time.monotonic()
        self._fresh.move_to_end(h)
        while len(self._fresh) > _RETENTION_CAP:
            self._fresh.popitem(last=False)
        for old in list(self._by_successor.get(h, ())):
            entry = self._waiting.get(old)
            if entry is not None and not self._shared(old, entry[1]):
                self._retire(index, old)
            else:
                self._drop_waiting(old)

    def _drop_waiting(self, old: int) -> None:
        entry = self._waiting.pop(old, None)
        if entry is None:
            return
        for h in entry[0]:
            olds = self._by_successor.get(h)
            if olds is not None:
                olds.discard(old)
                if not olds:
                    del self._by_successor[h]

    def _retire(self, index, h: int) -> None:
        self._drop_waiting(h)
        # Images waiting on h keep waiting: h leaves the index here, so a load
        # of it that lands later is no evidence (`_resident`); only h stored
        # again -- live again -- retires them.
        index.forget(h)
        self.retired[h] = None
        self.retired.move_to_end(h)
        while len(self.retired) > _RETENTION_CAP:
            self.retired.popitem(last=False)
        self._pending[h] = None
        self.images_retired += 1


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
        # Retired images (`SupersededImages.retired`): never asked, so a
        # lookup neither renews their lease nor finds them again.
        self.skip: Mapping[int, None] = {}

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
        hashes = [h for h in chain[step - 1 :: step] if h not in self.skip]
        return hashes, [_image_key(p, h) for h in hashes for p in self._prefixes]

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
    lane that pending transfers may still reach is retired, as KV slots are
    quarantined."""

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
        host_lanes: bool = False,
        on_unsettled_put: Callable[[str], None] | None = None,
        load_refusal: Callable[[], str | None] | None = None,
    ) -> None:
        self._backend = backend
        self._staged = staged
        self.entry_bytes = int(entry_bytes)
        if self.entry_bytes <= 0:
            raise ValueError("state entry bytes must be > 0")
        self._client = client
        self._key_prefix = key_prefix
        self._group_prefix = group_prefix
        self._on_unsettled_put = on_unsettled_put
        self._load_refusal = load_refusal
        # TCP reads a device pointer in small synchronous copies on the default
        # stream. Stage the whole image on the worker's copy stream instead.
        shape = (int(lanes), self.entry_bytes)
        if host_lanes and torch.device(device).type == "cuda":
            try:
                self._lanes = torch.empty(
                    shape, dtype=torch.uint8, device="cpu", pin_memory=True
                )
            except RuntimeError:
                logger.warning("Mooncake TCP state: using pageable host lanes")
                self._lanes = torch.empty(shape, dtype=torch.uint8, device="cpu")
        else:
            self._lanes = torch.empty(shape, dtype=torch.uint8, device=device)
        client.register(self._lanes.data_ptr(), self._lanes.numel())
        self._free: queue.SimpleQueue[int] = queue.SimpleQueue()
        for lane in range(int(lanes)):
            self._free.put(lane)
        self._retired = 0
        self._closed = False

    def key(self, h: int) -> str:
        return _image_key(self._key_prefix, h)

    def _group(self, h: int) -> str:
        return f"{self._group_prefix}/{int(h) & _HASH_MASK:016x}"

    def _take_lane(self) -> int:
        try:
            return self._free.get(timeout=LANE_WAIT_S)
        except queue.Empty:
            raise RuntimeError(
                f"no state lane came free in {LANE_WAIT_S:.0f}s "
                f"({self._retired} retired)"
            ) from None

    def _retire(self, lane: int, why: str) -> None:
        self._retired += 1
        logger.error(
            "Mooncake Store state tier: lane %d retired for good: %s", lane, why
        )
        if self._exhausted():
            logger.error(
                "Mooncake Store state tier: every lane is retired; state images "
                "are neither stored nor loaded for the life of the process"
            )

    def _exhausted(self) -> bool:
        return self._retired >= self._lanes.shape[0]

    def _settle(self, lane: int, code: int, seconds: float) -> bool:
        """Free `lane` if no NIC access can still reach it, else retire it."""
        if store_client.buffer_settled(code, seconds):
            self._free.put(lane)
            return True
        self._retire(
            lane,
            f"a transfer gave up after {seconds:.0f}s "
            f"({store_client.describe(code)}) with pending transfers possibly posted",
        )
        return False

    def _distrust(self, why: str) -> None:
        if self._on_unsettled_put is not None:
            self._on_unsettled_put(why)

    def _refused(self) -> bool:
        if self._exhausted():
            return True
        return self._load_refusal is not None and self._load_refusal() is not None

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
        blob = _StateBlob(self._lanes[lane])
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
                [self._lanes[lane].data_ptr()],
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
        if self._refused():
            return False
        lane = self._take_lane()
        if self._past(deadline, h, "load"):
            self._free.put(lane)
            return False
        clock = store_client.CallClock()
        try:
            [code] = self._client.get(
                [self.key(h)], [self._lanes[lane].data_ptr()], [self.entry_bytes]
            )
        except store_client.CallRefused:
            self._free.put(lane)
            raise
        except BaseException:
            # A get's late RDMA writes only this lane, never the owners'.
            self._retire(lane, "a get raised")
            raise
        if code != self.entry_bytes:
            self._settle(lane, code, clock.seconds())
            return False
        if self._past(deadline, h, "load"):
            # The engine may have handed the slot to another request.
            self._free.put(lane)
            return False
        try:
            self._staged.unpack(
                _StateBlob(self._lanes[lane]), self._backend.state_entry_views(slot)
            )
        finally:
            # `unpack` synchronized, or drained the device before raising.
            self._free.put(lane)
        # A taint mark placed while the get ran: what it read may be garbage.
        return not self._refused()

    def touch(self, h: int) -> TouchResult:
        return self.touch_many([h])[0]

    def touch_many(self, hashes) -> list[TouchResult]:
        # `exists` grants a read lease, which also moves the image back in the
        # Store's eviction order (oldest lease first).
        # A negative code (`RPC_FAIL`) is unanswered: kept, as a raising touch.
        found = self._client.exists([self.key(h) for h in hashes])
        return [
            TouchResult.GONE if code == 0 else TouchResult.PRESENT for code in found
        ]

    def remove_many(self, hashes) -> list[int]:
        """Remove this worker's part of each superseded image in one batched
        call, non-force: a key under a read lease stays for the Store's own
        eviction. The request that retires the image may have left one on it
        (`_remove_states`), so the caller sends this once, after that is over
        (`_REMOVE_DELAY_S`); one refused then is another reader's. Per hash 0
        (removed) or the Store's negative code."""
        return self._client.remove_many([self.key(h) for h in hashes], force=False)

    def close(self) -> None:
        """Unregister the lanes, unless a retired one may still be reached;
        after the tier's threads are joined, before the client closes."""
        if self._closed:
            return
        self._closed = True
        if self._retired:
            pool_mod._UNSETTLED_ALLOCATIONS.append(self._lanes)
            logger.warning(
                "Mooncake Store state tier: %d retired lane(s); its %d bytes stay "
                "registered and allocated for the life of the process",
                self._retired,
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

    def remove_many(self, hashes) -> list[int]:
        return [0] * len(hashes)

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
        # ATOM_STORE_STATE_DROP_SUPERSEDED: one remove batch at a time on its
        # own thread (touches never wait behind it), each hash once it is due
        # (`_REMOVE_DELAY_S`); up to `_REMOVE_QUEUE_CAP` wait (the rest are
        # left to the Store's eviction). A batch still inside the Store keeps
        # the client open (`_stop_client_users`); `close` drops what waits.
        # Started on the first removal: most workers never remove anything.
        self._remove_executor: DaemonExecutor | None = None
        self._removes_closed = False
        # Guards the queue and the batch out: a finished batch sends what came
        # due meanwhile from the remove thread.
        self._remove_lock = threading.Lock()
        # hash -> `time.monotonic()` it may be sent at, soonest first.
        self._remove_queue: dict[int, float] = {}
        self._remove_inflight: Future | None = None
        self.state_images_removed = 0
        self.state_image_removes_refused = 0
        self.state_image_removes_leased = 0  # those refused for a read lease
        self.state_image_removes_dropped = 0
        self._warned_remove_failure = False

    def close(self) -> None:
        self._touch_executor.shutdown()
        with self._remove_lock:
            self._removes_closed = True
            executor = self._remove_executor
        if executor is not None:
            executor.shutdown()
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

    def _maybe_log_store_stats(self) -> None:
        logged_at = self._next_stats_log_at
        super()._maybe_log_store_stats()
        removes = (
            self.state_images_removed,
            self.state_image_removes_refused,
            self.state_image_removes_dropped,
            self.state_image_removes_leased,
        )
        # On the base's cadence, as a line of its own, once any is non-zero.
        if self._next_stats_log_at != logged_at and any(removes):
            logger.info(
                "[OFFLOAD-STORE-STATS] rank=%s state_images_removed=%d "
                "state_image_removes_refused=%d state_image_removes_dropped=%d "
                "state_image_removes_leased=%d",
                self._rank,
                *removes,
            )

    def _store_calls_done(self) -> bool:
        # A touch still inside `exists`, or the remove batch still inside the
        # Store, keeps the client open.
        inflight = self._touch_inflight
        remove = self._remove_inflight
        return (inflight is None or inflight[1].done()) and (
            remove is None or remove.done()
        )

    def _stop_client_users(self) -> bool:
        return super()._stop_client_users() and self._store_calls_done()

    def _client_kept_open(self) -> None:
        if self._store_calls_done():
            super()._client_kept_open()
            return
        logger.warning(
            "Mooncake Store state tier: a touch or remove is still inside the "
            "Store; the Store client stays open"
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
        self._remove_states(metadata)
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

    def _remove_states(self, metadata) -> None:
        """The step's superseded images, queued for the remove thread: a Store
        remove is a master round trip with no timeout. Each goes out once,
        `_REMOVE_DELAY_S` from now. Until then the image may be under a read
        lease, and the Store would refuse: the releasing request's own if it ran
        under 10 s, or the next turn's, whose lookup asked for the image too and
        whose load of the newer one retired it. Best effort; a refusal or
        failure leaves the image to the Store's eviction."""
        removes = metadata.state_removes
        stores = metadata.state_stores
        if self._state_tier is None or not (removes or self._remove_queue):
            return
        due = time.monotonic() + _REMOVE_DELAY_S
        with self._remove_lock:
            # Before the removals: one of these may have been retired again.
            for h in metadata.state_keeps:
                self._remove_queue.pop(h, None)
            for h in map(int, removes):
                if h in self._remove_queue:
                    continue
                if len(self._remove_queue) >= _REMOVE_QUEUE_CAP:
                    self.state_image_removes_dropped += 1
                else:
                    self._remove_queue[h] = due
            # An image this step stores again is live: its queued removal
            # must not run after the new put.
            for op, _units in stores:
                self._remove_queue.pop(op.prefix_hash, None)
        self._send_removes()

    def _send_removes(self) -> None:
        """Send the removals that are due, unless a batch is still out."""
        with self._remove_lock:
            inflight = self._remove_inflight
            if (inflight is not None and not inflight.done()) or not self._remove_queue:
                return
            if self._removes_closed:
                return
            now, waiting = time.monotonic(), self._remove_queue
            batch = list(takewhile(lambda h: waiting[h] <= now, waiting))
            if not batch:
                return
            for h in batch:
                del waiting[h]
            try:
                if self._remove_executor is None:
                    self._remove_executor = DaemonExecutor("state-remove")
                future = self._remove_executor.submit(
                    self._state_tier.codec.remove_many, batch
                )
            except RuntimeError:
                # The OS refused the thread (a thread or pids limit). Never
                # out of the serving step: give removals up for good and
                # leave superseded images to the Store's eviction.
                self._removes_closed = True
                logger.warning(
                    "Mooncake Store state tier: no thread for state-image "
                    "removals; superseded images are left to the Store's "
                    "eviction from now on",
                    exc_info=True,
                )
                return
            if future is None:
                return
            self._remove_inflight = future
        future.add_done_callback(self._note_removes)

    def _note_removes(self, future) -> None:
        if future.cancelled():  # the tier closed before the batch ran
            return
        failure = future.exception()
        # What came due behind this batch goes now, even with no further step.
        self._send_removes()
        if failure is None:
            codes = future.result()
            self.state_images_removed += sum(1 for code in codes if code == 0)
            self.state_image_removes_refused += sum(1 for code in codes if code != 0)
            self.state_image_removes_leased += codes.count(
                store_client.OBJECT_HAS_LEASE
            )
        elif not self._warned_remove_failure:
            self._warned_remove_failure = True
            logger.warning(
                "Mooncake Store state tier: removing superseded state images "
                "failed; they are left to the Store's eviction",
                exc_info=failure,
            )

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
        how long a request waits for one.

        The removals that came due go out here too: the engine polls this every
        step, and hands over metadata only when a step has connector work."""
        if self._remove_queue:
            self._send_removes()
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
        # Pack/unpack still run on the model device for both transports.
        staged = StagedTransfer(device, staging_buffer_bytes=entry_bytes)
        return StoreStateCodec(
            backend,
            staged,
            entry_bytes,
            client=self._client,
            key_prefix=key_prefix,
            group_prefix=group_prefix,
            device=device,
            host_lanes=self._store_cfg.protocol == "tcp",
            on_unsettled_put=self._distrust_store,
            load_refusal=lambda: self._load_refusal(self._client),
        )


class MooncakeStoreStateScheduler(KimiK3StateScheduling, MooncakeStoreOffloadScheduler):
    """The state tier over the Store's chunked KV scheduling."""

    _step_meta_type = MooncakeStoreStateMetadata
    # `multi` routes the state face to the sub that says it hosts the tier.
    has_state_tier = True
    # Neither has run under a joint KV-and-state load.
    supports_early_load = False
    _supports_early_block_release = False
    # A parked renewal would hold the KV leg while the state leg lands.
    supports_async_renew = False
    # When this step's first state transfer was enqueued, just after the engine
    # pinned its units or committed its slot: where their reclaim clocks start.
    _state_dispatched_at: float | None = None
    # ATOM_STORE_STATE_DROP_SUPERSEDED's policy (`bind_block_manager`).
    _superseded: SupersededImages | None = None

    def can_partially_deallocate_state(self, seq) -> bool:
        """A finished request's state slot is not a source of anything queued.

        The Store's state images are read from the checkpoint coordinator's
        PAGE units, pinned from the hand-out to the worker until its report; the
        request's own slot is read only by the checkpoint copies the next
        batches carry, which `BlockManager.deallocate_state` waits for. So the
        slot can go back while the request's KV blocks wait for their save: a
        save queue as long as the Store is slow would otherwise hold every slot.
        """
        manager = self._block_manager
        return (
            bool(getattr(seq, "has_per_req_cache", False))
            and manager is not None
            and manager.paged_state_checkpoints is not None
        )

    def _save_stall_s(self) -> float:
        # Under the Store's own abandon window, not LMCache's pin timeout.
        timeout = self.save_abandon_timeout_s()
        margin = min(_SAVE_ABANDON_MARGIN_S, timeout / 5)
        return min(_SAVE_STALL_DEFAULT_S, timeout - margin)

    def _stamp_state_dispatch(self, transfers) -> None:
        if transfers and self._state_dispatched_at is None:
            self._state_dispatched_at = time.monotonic()

    def enqueue_state_loads(self, loads) -> bool:
        self._stamp_state_dispatch(loads)
        return super().enqueue_state_loads(loads)

    def enqueue_state_stores(self, stores) -> bool:
        self._stamp_state_dispatch(stores)
        return super().enqueue_state_stores(stores)

    def has_pending_work(self) -> bool:
        policy = self._superseded
        return super().has_pending_work() or (
            policy is not None and policy.has_removes()
        )

    def build_connector_meta(self):
        meta = super().build_connector_meta()
        policy = self._superseded
        if policy is not None:
            meta.state_removes = policy.take_removes()
            meta.state_keeps = policy.take_kept()
        if meta.state_stores or meta.state_loads:
            meta.state_dispatched_at = self._state_dispatched_at
            meta.state_dispatch_clock = monotonic_clock_id()
        self._state_dispatched_at = None
        return meta

    def bind_block_manager(self, block_manager) -> None:
        """Images are also found by key, in the KV lookup's RPC: the engine
        index knows only those this process stored."""
        super().bind_block_manager(block_manager)
        coordinator = block_manager.paged_state_checkpoints
        index = block_manager.state_offload
        if (
            envs.ATOM_STORE_STATE_DROP_SUPERSEDED
            and index is not None
            and index.can_store
        ):
            dp_size = self._config.parallel_config.data_parallel_size
            if dp_size > 1 and not (
                envs.ATOM_STORE_STATE_DROP_SUPERSEDED_DP
                and envs.ATOM_DP_SESSION_AFFINITY
            ):
                # Every DP rank reads and writes the same image keys, and the
                # policy sees only this engine's resumes: an image another
                # rank resumes from would not count as shared. Session affinity
                # leaves that to the images conversations share, and to
                # conversations whose requests carry no session id.
                logger.warning(
                    "Mooncake Store state tier: ATOM_STORE_STATE_DROP_SUPERSEDED "
                    "is off: %d DP ranks share the Store namespace, and the "
                    "policy counts only this engine's resumes; "
                    "ATOM_STORE_STATE_DROP_SUPERSEDED_DP=1 with "
                    "ATOM_DP_SESSION_AFFINITY=1 turns it on",
                    dp_size,
                )
            else:
                # A producer stores without loading: retention needs no probe.
                self._superseded = index.retention = SupersededImages(
                    envs.ATOM_STORE_STATE_SUCCESSOR_FRESH_S
                )
                if dp_size > 1:
                    logger.info(
                        "Mooncake Store state tier: superseded state images are "
                        "dropped over %d DP ranks; a conversation stays on one "
                        "rank only if its requests carry X-Dynamo-Session-ID, "
                        "X-Session-ID or X-Correlation-ID, and without one a turn "
                        "may find its image removed, fail the load and recompute",
                        dp_size,
                    )
        if coordinator is None or index is None or not index.can_load:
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
        probe = StoreImageProbe(
            self._namespace, world, holders, spec.layout_id, hbs, chunk
        )
        self._lookup_client.backend.image_probe = probe
        if self._superseded is not None:
            probe.skip = self._superseded.retired

    def get_num_new_matched_tokens(self, seq):
        matched = super().get_num_new_matched_tokens(seq)
        # The lookup's found images, indexed before admission weighs them.
        policy = self._superseded
        for h in self._lookup_client.backend.take_found_images(str(seq.id)):
            if policy is None or h not in policy.retired:
                # Adopted, not stored: no residency evidence for the
                # retention policy and no revival of a pending retirement.
                self._block_manager.state_offload.note_stored(h, found=True)
        return matched
