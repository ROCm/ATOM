# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""A per-request state tier on the Mooncake Store: KV chunks plus checkpoint
images of a copy-checkpointed state (Kimi-K3's KDA state), one image object
per (PP stage, TP rank) and prefix hash, moved GPUDirect from an HBM lane.

The tier's worker and scheduler halves are the ones Kimi-K3 runs over LMCache
(`hybrid.kimi_k3`), mixed in front of the Store's; only the codec is the
Store's own (`StoreStateCodec`)."""

from __future__ import annotations

import hashlib
import logging
import queue
import threading
import time
from collections import OrderedDict, deque
from collections.abc import Callable, Collection, Mapping
from concurrent.futures import Future
from functools import partial
from types import MappingProxyType

import torch

from atom.distributed.pp_transport import stages_load_ahead
from atom.kv_transfer.disaggregation.types import KVConnectorOutput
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
from atom.kv_transfer.offload.mooncake_store import client as store_client
from atom.kv_transfer.offload.mooncake_store.async_lookup import DaemonExecutor
from atom.kv_transfer.offload.mooncake_store.keys import rank_key_prefix
from atom.kv_transfer.offload.mooncake_store.scheduler import (
    MooncakeStoreOffloadScheduler,
    monotonic_clock_id,
)
from atom.kv_transfer.offload.mooncake_store.worker import (
    MooncakeStoreOffloadConnector,
)
from atom.model_engine.prefix_hash import chained_block_hashes
from atom.model_engine.state_offload import (
    state_drop_retry_s,
    state_tier_chunk_tokens,
)
from atom.utils import envs

logger = logging.getLogger("atom")

#: One lane per tier thread: `StateOffloadTier` runs one store and one load.
STATE_LANES = 2
#: Seconds a state transfer waits for a free lane before it fails.
LANE_WAIT_S = 30.0
_HASH_MASK = (1 << 64) - 1
# ATOM_STORE_STATE_DROP_SUPERSEDED: requests, successors and retired images
# remembered at once, and hashes a worker queues while a remove batch is out.
_RETENTION_CAP = 1 << 14
_REMOVE_QUEUE_CAP = 4096
# ATOM_STATE_TIER_DROP_RETRY_S: how often a worker asks for one removal at most.
_REMOVE_ASKS = 4


class _DeviceBlob:
    """A device tensor where `StagedTransfer` expects a MemoryObj."""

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


class SupersededImages:
    """``ATOM_STORE_STATE_DROP_SUPERSEDED``: the Store tier's retention policy
    on the engine's `StateOffloadIndex` (`StateOffloadIndex.retention`).

    A request that resumed from image H (an HBM checkpoint, or a Store load
    that landed for it) and left newer images makes H superseded: the next
    turn of its conversation resumes from one of those, and H only holds Store
    capacity the KV chunks could use. H is retired -- dropped from the index,
    kept out of discovery, and removed (non-force) by every holder -- once a
    successor is fresh in the Store: its store or a load of it landed within
    the index's verified window (touch verdicts are not evidence: an
    unanswered touch reads as present). Until then H stays the fallback, so a
    resume always has one of the two. An image more than one request resumed
    from -- HBM restores (`restored`) and Store loads (`load_landed`) counted
    together, as they happen -- is a shared prefix and stays; that is checked again when a
    deferred retirement comes due. An image stored again is live again: its
    unsent removal and any pending retirement of it are dropped.
    """

    def __init__(self) -> None:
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
        """Whether retired images wait for the next metadata."""
        return bool(self._pending)

    def take_removes(self) -> list[int]:
        removes = list(self._pending)
        self._pending.clear()
        return removes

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
        window = index.verified_for_s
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
        self.holders = list(holders)
        self._prefixes = [
            state_key_prefixes(namespace, rank, world, layout_id)[0]
            for rank in self.holders
        ]
        self._hash_block_size = int(hash_block_size)
        self._blocks_per_chunk = int(chunk_tokens) // self._hash_block_size
        # Retired images (either rule's `SupersededImages.retired`): never asked,
        # so a lookup neither renews their lease nor finds them again.
        self.skip: Mapping[int, object] = {}
        # ``ATOM_STORE_PROMPT_TAIL``: the engine's images (`StateOffloadIndex.hashes`).
        # Those at prompt tails lie between the boundaries; one the hit has passed
        # is asked for too, so its lease is renewed and its residency confirmed.
        self.known: Collection[int] = ()

    def keys(self, seq, hit_tokens: int | None = None) -> tuple[list[int], list[str]]:
        """The candidate boundaries' prefix hashes, shallowest first, and
        their keys hash by hash; with `hit_tokens`, only boundaries within it."""
        hbs, step = self._hash_block_size, self._blocks_per_chunk
        # `BlockManager._joint_kv_boundary`'s cap, at most the prompt, floored
        # to the chunk grid a joint load resumes on.
        last = min(seq.num_prompt_tokens // hbs, -(-seq.num_tokens // hbs) - 1)
        if hit_tokens is not None:
            last = min(last, int(hit_tokens) // hbs)
        last -= last % step
        if last < step:
            return [], []
        # The engine's chain (`BlockManager._chain_to`), off its caches: this
        # runs on the lookup thread.
        chain = chained_block_hashes(seq.token_ids, hbs, 0, last, seq.cache_seed)
        if self.known:
            chain = [
                h for i, h in enumerate(chain, 1) if i % step == 0 or h in self.known
            ]
        else:
            chain = chain[step - 1 :: step]
        hashes = [h for h in chain if h not in self.skip]
        return hashes, [_image_key(p, h) for h in hashes for p in self._prefixes]

    def keys_at(
        self, seq, ends: list[int]
    ) -> tuple[list[int], list[str], dict[int, int]]:
        """`keys` at the token positions ``ends`` (hash-block multiples), and
        the position of each hash: where prompt tails end."""
        hbs = self._hash_block_size
        chain = chained_block_hashes(
            seq.token_ids, hbs, 0, max(ends) // hbs, seq.cache_seed
        )
        at = {chain[end // hbs - 1]: end for end in ends}
        hashes = [h for h in at if h not in self.skip]
        return hashes, [_image_key(p, h) for h in hashes for p in self._prefixes], at

    def holder_slices(self, start: int) -> list[tuple[int, slice]]:
        """Each holder's rank, and where its keys are in a list that ends with
        `keys`' from place `start` on: every `len(holders)`-th of them."""
        n = len(self.holders)
        return [
            (rank, slice(start + i, None, n)) for i, rank in enumerate(self.holders)
        ]

    def present(self, hashes: list[int], codes: list) -> list[int]:
        """The hashes every holder's key is present for."""
        n = len(self._prefixes)
        return [
            h
            for i, h in enumerate(hashes)
            if all(code == 1 for code in codes[i * n : (i + 1) * n])
        ]


def stored_layout_id(layout_id: str) -> str:
    """The layout images are stored under: another one for halved images, so a
    process reads only bytes of the form it writes."""
    return f"{layout_id}+fp16" if envs.ATOM_STATE_TIER_FP16 else layout_id


class HalvedImage:
    """An image whose fp32 parts are fp16 in the Store and fp32 everywhere else.

    The recurrent state is 90 % of an image and computes in fp32; only what a
    checkpoint holds is rounded, once for every turn that resumes from it. A value
    fp16 cannot hold refuses the image: a recompute, never a wrong state."""

    def __init__(self, views: list[torch.Tensor], lanes: int, device) -> None:
        # (place in the image, place in the stored one, bytes in the image, fp32),
        # neighbours merged.
        self.parts: list[tuple[int, int, int, bool]] = []
        at = stored = 0
        for view in views:
            size = view.numel() * view.element_size()
            wide = view.dtype == torch.float32
            if wide and (at % 4 or stored % 2):
                raise ValueError("an fp32 part of the state image is not aligned")
            taken = size // 2 if wide else size
            if self.parts and self.parts[-1][3] == wide:
                a, b, n, _ = self.parts[-1]
                self.parts[-1] = (a, b, n + size, wide)
            else:
                self.parts.append((at, stored, size, wide))
            at, stored = at + size, stored + taken
        self.bytes, self.stored_bytes = at, stored
        self.device = torch.device(device)
        self.wide = torch.empty((lanes, at), dtype=torch.uint8, device=device)
        self._tls = threading.local()

    def _run(self, work):
        if self.device.type != "cuda":
            return work()
        with torch.cuda.device(self.device):
            stream = getattr(self._tls, "stream", None)
            if stream is None:
                stream = self._tls.stream = torch.cuda.Stream(self.device)
            try:
                with torch.cuda.stream(stream):
                    return work()
            finally:
                # Before the lane is posted or handed on, on every path.
                stream.synchronize()

    def narrow(self, lane: int, out: torch.Tensor) -> bool:
        """The packed image of `lane` into `out`; False if fp16 cannot hold it."""

        def work():
            fits = []
            for at, to, size, wide in self.parts:
                src = self.wide[lane, at : at + size]
                if not wide:
                    out[to : to + size].copy_(src)
                    continue
                half = out[to : to + size // 2].view(torch.float16)
                half.copy_(src.view(torch.float32))
                fits.append(torch.isfinite(half).all())
            return not fits or bool(torch.stack(fits).all())

        return self._run(work)

    def widen(self, lane: int, stored: torch.Tensor) -> None:
        def work():
            for at, to, size, wide in self.parts:
                dst = self.wide[lane, at : at + size]
                if wide:
                    half = stored[to : to + size // 2].view(torch.float16)
                    dst.view(torch.float32).copy_(half)
                else:
                    dst.copy_(stored[to : to + size])

        self._run(work)


class StoreStateCodec:
    """`StateByteCodec`'s contract over the Store, which evicts on its own; a
    lane that RDMA work may still reach is retired, as KV slots are quarantined."""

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
        on_unsettled_put: Callable[[str], None] | None = None,
        load_refusal: Callable[[], str | None] | None = None,
        halved: HalvedImage | None = None,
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
        if halved is not None and halved.bytes != self.entry_bytes:
            raise ValueError(
                f"the state's views hold {halved.bytes} bytes, an image "
                f"{self.entry_bytes}"
            )
        self._halved = halved
        self._warned_range = False
        # What the Store holds of an image; the lanes are what it reads and writes.
        self.stored_bytes = halved.stored_bytes if halved else self.entry_bytes
        self._lanes = torch.empty(
            (int(lanes), self.stored_bytes), dtype=torch.uint8, device=device
        )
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
            f"({store_client.describe(code)}) with RDMA work possibly posted",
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
        halved = self._halved
        blob = _DeviceBlob((halved.wide if halved else self._lanes)[lane])
        fits = True
        try:
            self._staged.pack_units(self._backend, unit_ids, blob)
            if halved is not None:
                fits = halved.narrow(lane, self._lanes[lane])
        except BaseException:
            # A failed pack drained the device: nothing reads or writes the lane.
            self._free.put(lane)
            raise
        # `pack` synchronized its stream: the units are no longer read.
        if on_source_released is not None:
            on_source_released()
        if not fits:
            self._free.put(lane)
            if not self._warned_range:
                self._warned_range = True
                logger.warning(
                    "Mooncake Store state tier: a state image holds values fp16 "
                    "cannot (ATOM_STATE_TIER_FP16); such images are not stored"
                )
            return False
        clock = store_client.CallClock()
        try:
            [code] = self._client.put(
                [key],
                [self._lanes[lane].data_ptr()],
                [self.stored_bytes],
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
                [self.key(h)], [self._lanes[lane].data_ptr()], [self.stored_bytes]
            )
        except store_client.CallRefused:
            self._free.put(lane)
            raise
        except BaseException:
            # A get's late RDMA writes only this lane, never the owners'.
            self._retire(lane, "a get raised")
            raise
        if code != self.stored_bytes:
            self._settle(lane, code, clock.seconds())
            return False
        if self._past(deadline, h, "load"):
            # The engine may have handed the slot to another request.
            self._free.put(lane)
            return False
        image = self._lanes[lane]
        try:
            if self._halved is not None:
                self._halved.widen(lane, image)
                image = self._halved.wide[lane]
            self._staged.unpack(
                _DeviceBlob(image), self._backend.state_entry_views(slot)
            )
        finally:
            # `unpack` synchronized, or drained the device before raising.
            self._free.put(lane)
        # A taint mark placed while the get ran: what it read may be garbage.
        return not self._refused()

    def touch(self, h: int) -> TouchResult:
        return self.touch_many([h])[0]

    def touch_many(self, hashes) -> list[TouchResult]:
        # `exists` grants a short read lease but does not reorder eviction.
        # A negative code (`RPC_FAIL`) is unanswered: kept, as a raising touch.
        found = self._client.exists([self.key(h) for h in hashes])
        return [
            TouchResult.GONE if code == 0 else TouchResult.PRESENT for code in found
        ]

    def remove_many(self, hashes) -> list[int]:
        """Remove this worker's part of each superseded image in one batched
        call, non-force: a key a reader holds a lease on stays, for another try
        or the Store's own eviction. Per hash 0 (removed) or the Store's
        negative code."""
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
        # `ATOM_PP_LOAD_AHEAD`: joint loads settle on the load threads too, and
        # start beside a forward. Guards the joint park; taken before `_lock`.
        self._settles_on_load_threads = stages_load_ahead(config)
        self._park_lock = threading.RLock()
        # ATOM_STATE_TIER_DROP_SUPERSEDED_S without ATOM_STATE_TIER_DROP_RETRY_S:
        # removal batches out, on the touches' thread; no step waits for one.
        self._drops_inflight: list[Future] = []
        self._warned_drop_failure = False
        # ATOM_STORE_STATE_DROP_SUPERSEDED: one remove batch at a time on its
        # own thread (touches never wait behind it); hashes asked while one is
        # out ride the next, up to `_REMOVE_QUEUE_CAP` (the rest are left to
        # the Store's eviction). One still inside the Store keeps the client
        # open (`_stop_client_users`).
        # Started on the first removal: most workers never remove anything.
        self._remove_executor: DaemonExecutor | None = None
        self._removes_closed = False
        # Guards the queue and the batch out: a finished batch sends the next
        # from the remove thread, so an idle engine still drains the queue.
        self._remove_lock = threading.Lock()
        # An image -> the times this removal of it was refused, a list of its own.
        self._remove_queue: dict[int, list[int]] = {}
        self._remove_inflight: Future | None = None
        # ATOM_STATE_TIER_DROP_RETRY_S: the images whose removal is not over here,
        # with that list, and when to ask for a refused one again. An answer or a
        # due time with another list than the table's is of a removal before the
        # image was stored again, and void. The batches then run on the tier's
        # store thread, among its stores.
        self._remove_retry_s = state_drop_retry_s()
        self._removing: dict[int, list[int]] = {}
        self._remove_again: deque[tuple[float, int, list[int]]] = deque()
        self.state_images_removed = 0
        self.state_image_removes_refused = 0
        self.state_image_removes_dropped = 0
        self.state_image_removes_retried = 0
        self.state_image_removes_given_up = 0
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
            self.state_image_removes_retried,
            self.state_image_removes_given_up,
        )
        # On the base's cadence, as a line of its own, once any is non-zero.
        if self._next_stats_log_at != logged_at and any(removes):
            logger.info(
                "[OFFLOAD-STORE-STATS] rank=%s state_images_removed=%d "
                "state_image_removes_refused=%d state_image_removes_dropped=%d "
                "state_image_removes_retried=%d state_image_removes_given_up=%d",
                self._rank,
                *removes,
            )

    def _store_calls_done(self) -> bool:
        # A touch still inside `exists`, or a removal still inside the Store,
        # keeps the client open.
        inflight = self._touch_inflight
        remove = self._remove_inflight
        return (
            (inflight is None or inflight[1].done())
            and (remove is None or remove.done())
            and all(drop.done() for drop in self._drops_inflight)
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
        remove is a master round trip with no timeout. Best effort; a refusal
        or failure leaves the image to the Store's eviction, or to another try
        (`_ask_again`)."""
        removes = metadata.state_removes
        stores = metadata.state_stores
        if self._state_tier is None or not (
            removes or self._remove_queue or self._removing
        ):
            return
        with self._remove_lock:
            for h in removes:
                if len(self._remove_queue) >= _REMOVE_QUEUE_CAP:
                    self.state_image_removes_dropped += 1
                else:
                    self._remove_queue[int(h)] = refused = [0]
                    if self._remove_retry_s >= 0:
                        self._removing[int(h)] = refused
            # An image this step stores again is live: its queued removal
            # must not run after the new put.
            for op, _units in stores:
                self._remove_queue.pop(op.prefix_hash, None)
                self._removing.pop(op.prefix_hash, None)
        self._send_removes()

    def _ask_again(self, batch: Mapping[int, list[int]], codes: list[int]) -> None:
        """File a batch's answers: a part still there, as a rule for a read lease
        on it, is asked for again once that has run out, unless the image was
        stored again since the batch went out or was asked for `_REMOVE_ASKS`
        times."""
        at = time.monotonic() + self._remove_retry_s
        with self._remove_lock:
            for (h, refused), code in zip(batch.items(), codes):
                if self._removing.get(h) is not refused:
                    continue
                if code not in (0, store_client.OBJECT_NOT_FOUND):
                    refused[0] += 1
                    if refused[0] < _REMOVE_ASKS:
                        self._remove_again.append((at, h, refused))
                        continue
                    self.state_image_removes_given_up += 1
                del self._removing[h]

    def _send_removes(self) -> None:
        with self._remove_lock:
            now = time.monotonic()
            while self._remove_again and self._remove_again[0][0] <= now:
                _, h, refused = self._remove_again.popleft()
                if self._removing.get(h) is refused:
                    self._remove_queue[h] = refused
                    self.state_image_removes_retried += 1
            inflight = self._remove_inflight
            if (inflight is not None and not inflight.done()) or not self._remove_queue:
                return
            if self._removes_closed:
                return
            batch, self._remove_queue = self._remove_queue, {}
            try:
                if self._remove_retry_s >= 0:
                    future = self._state_tier.submit_remove(list(batch))
                else:
                    if self._remove_executor is None:
                        self._remove_executor = DaemonExecutor("state-remove")
                    future = self._remove_executor.submit(
                        self._state_tier.codec.remove_many, list(batch)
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
        future.add_done_callback(partial(self._note_removes, batch=batch))

    def _note_removes(self, future, batch: Mapping = MappingProxyType({})) -> None:
        if future.cancelled():  # the tier closed before the batch ran
            return
        failure = future.exception()
        if self._remove_retry_s >= 0:
            no_answer = [store_client.RPC_FAIL] * len(batch)
            self._ask_again(batch, future.result() if failure is None else no_answer)
        # What queued behind this batch goes now, even with no further step.
        self._send_removes()
        if failure is None:
            codes = future.result()
            self.state_images_removed += sum(1 for code in codes if code == 0)
            self.state_image_removes_refused += sum(1 for code in codes if code != 0)
        elif not self._warned_remove_failure:
            self._warned_remove_failure = True
            logger.warning(
                "Mooncake Store state tier: removing superseded state images "
                "failed; they are left to the Store's eviction",
                exc_info=failure,
            )

    def _build_state_tier(self, transfer_tensors) -> None:
        super()._build_state_tier(transfer_tensors)
        if self._settles_on_load_threads and self._state_tier is not None:
            self._state_tier.on_load_settled = self._push_settled_loads

    def start_load_kv(self, metadata) -> None:
        self._drop_states(metadata)
        self._drop_tails(metadata)
        with self._park_lock:
            super().start_load_kv(metadata)

    def get_finished(self):
        if self._remove_again:  # also without a further step
            self._send_removes()
        with self._park_lock:
            return super().get_finished()

    def _report_load_terminal(self, req, ok: bool) -> None:
        super()._report_load_terminal(req, ok)
        if self._settles_on_load_threads:
            self._push_settled_loads()

    def _push_settled_loads(self) -> None:
        """On a load thread: settle the joint loads as `get_finished` does, and
        push those whose two legs have landed to the PP head. The next poll may
        be a whole forward away, or behind one waiting for the stage before."""
        with self._park_lock, self._lock:
            pusher, tier = self._load_terminal_pusher, self._state_tier
            if pusher is None:
                return  # the poll reports them
            state = (set(), set()) if tier is None else tier.get_finished()
            done, failed = self._settle_joint(
                self._done_load, self._failed_load, *state
            )
            self._done_load, self._failed_load = set(), set()
            if not done and not failed:
                return  # each waits for its other leg
            # A terminal and its disposition go in one message (the aggregator
            # reads them together), so what waits here goes along.
            out = KVConnectorOutput(
                finished_loading=done,
                failed_loading=failed,
                connector_completions=self._connector_completions,
            )
            self._emit_load_dispositions(out)
            if pusher.try_send(out):
                self._connector_completions = set()
            else:  # the head's pipe is full: the next poll's
                self._done_load, self._failed_load = done, failed

    def _drop_states(self, metadata) -> None:
        """Remove this worker's part of the step's superseded images, off the
        step thread. One that stays (leased, or a failed call) is left to the
        Store's eviction."""
        hashes = getattr(metadata, "state_drops", None)
        if not hashes or self._state_tier is None:
            return
        codec = self._state_tier.codec
        drop = self._touch_executor.submit(codec.remove_many, hashes)
        drop.add_done_callback(self._drop_done)
        self._drops_inflight = [f for f in self._drops_inflight if not f.done()]
        self._drops_inflight.append(drop)

    def _drop_tails(self, metadata) -> None:
        """Remove this rank's object of each prompt tail whose anchor image the
        step removes (``ATOM_STORE_PROMPT_TAIL``), off the step thread, as
        `_drop_states` does: non-force, one that stays is left to eviction."""
        digests = getattr(metadata, "tail_drops", None)
        if not digests or self._state_tier is None:
            return
        prefix = rank_key_prefix(self._namespace, self._rank, self._world)
        keys = [prefix + bytes(digest).hex() for digest in digests]
        drop = self._touch_executor.submit(self._client.remove_many, keys)
        drop.add_done_callback(self._drop_done)
        self._drops_inflight = [f for f in self._drops_inflight if not f.done()]
        self._drops_inflight.append(drop)

    def _drop_done(self, future: Future) -> None:
        exc = None if future.cancelled() else future.exception()
        if exc is not None and not self._warned_drop_failure:
            self._warned_drop_failure = True
            logger.warning(
                "Mooncake Store state tier: removing superseded state images "
                "failed; they stay until the Store evicts them",
                exc_info=exc,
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
            self._namespace, rank, world, stored_layout_id(layout_id)
        )
        halved = None
        if envs.ATOM_STATE_TIER_FP16:
            halved = HalvedImage(backend.state_entry_views(0), STATE_LANES, device)
            logger.info(
                "Mooncake Store state tier: fp32 state stored as fp16, %.1f of "
                "%.1f MiB an image",
                halved.stored_bytes / (1 << 20),
                halved.bytes / (1 << 20),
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
            on_unsettled_put=self._distrust_store,
            load_refusal=lambda: self._load_refusal(self._client),
            halved=halved,
        )


class MooncakeStoreStateScheduler(KimiK3StateScheduling, MooncakeStoreOffloadScheduler):
    """The state tier over the Store's chunked KV scheduling."""

    # `multi` routes the state face to the sub that says it hosts the tier.
    has_state_tier = True
    # Neither has run under a joint KV-and-state load. A pipeline's head admits such a
    # load early by itself (`pp_loads_between.start_due_loads`).
    supports_early_load = False
    _supports_early_block_release = False
    # A parked renewal would hold the KV leg while the state leg lands: with
    # `ATOM_STORE_ASYNC_RENEW` the load goes out and the renewal beside it.
    supports_async_renew = False
    # When this step's first state transfer was enqueued, just after the engine
    # pinned its units or committed its slot: where their reclaim clocks start.
    _state_dispatched_at: float | None = None
    # ATOM_STORE_STATE_DROP_SUPERSEDED's policy (`bind_block_manager`).
    _superseded: SupersededImages | None = None
    # The images the removal rule in use retired: no lookup asks for one, and one an
    # earlier lookup found is not taken up.
    _retired: Mapping[int, object] = MappingProxyType({})

    def __init__(self, config) -> None:
        super().__init__(config)
        self._pending_state_drops: list[int] = []
        self._asks_drops_again = state_drop_retry_s() >= 0
        # ATOM_STORE_PROMPT_TAIL: anchor image hash -> its tail's digest.
        self._tail_of_image: OrderedDict[int, bytes] = OrderedDict()

    def _note_tail(self, seq, tail: int, digest: bytes) -> None:
        manager = self._block_manager
        hbs = manager.hash_block_size
        h = manager.prefix_hash_chain(seq, [], tail // hbs)[-1]
        self._tail_of_image[h] = digest
        self._tail_of_image.move_to_end(h)
        while len(self._tail_of_image) > _RETENTION_CAP:
            self._tail_of_image.popitem(last=False)

    def enqueue_state_drops(self, hashes) -> bool:
        """Superseded images for every worker to remove its part of."""
        self._pending_state_drops.extend(int(h) for h in hashes)
        return True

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
        return (
            super().has_pending_work()
            or bool(self._pending_state_drops)
            or (policy is not None and policy.has_removes())
        )

    def build_connector_meta(self):
        meta = super().build_connector_meta()
        policy = self._superseded
        if policy is not None:
            meta.state_removes = policy.take_removes()
        if meta.state_stores or meta.state_loads:
            meta.state_dispatched_at = self._state_dispatched_at
            meta.state_dispatch_clock = monotonic_clock_id()
        self._state_dispatched_at = None
        drops, self._pending_state_drops = self._pending_state_drops, []
        if self._asks_drops_again:
            meta.state_removes = drops
        else:
            meta.state_drops = drops
        tails = self._tail_of_image
        if tails:
            meta.tail_drops = [
                tails.pop(h)
                for h in (*meta.state_removes, *meta.state_drops)
                if h in tails
            ]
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
            if dp_size > 1:
                # Every DP rank reads and writes the same image keys, and the
                # policy sees only this engine's resumes: an image another
                # rank resumes from would not count as shared.
                logger.warning(
                    "Mooncake Store state tier: ATOM_STORE_STATE_DROP_SUPERSEDED "
                    "is off: %d DP ranks share the Store namespace, and the "
                    "policy counts only this engine's resumes",
                    dp_size,
                )
            else:
                # A producer stores without loading: retention needs no probe.
                self._superseded = index.retention = SupersededImages()
                self._retired = self._superseded.retired
        elif index is not None and index.superseded is not None:
            self._retired = index.superseded.retired
        self._bind_prompt_tail(block_manager)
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
            self._namespace,
            world,
            holders,
            stored_layout_id(spec.layout_id),
            hbs,
            chunk,
        )
        self._lookup_client.backend.image_probe = probe
        probe.skip = self._retired
        if self._prompt_tail:
            probe.known = index.hashes

    def _bind_prompt_tail(self, block_manager) -> None:
        """``ATOM_STORE_PROMPT_TAIL``: prompt-end anchors stay on the hash
        block, each prompt's tail is saved, and lookups ask for tails. Only
        where a joint load resumes from the Store at all."""
        if not envs.ATOM_STORE_PROMPT_TAIL:
            return
        hbs = block_manager.hash_block_size
        chunk = self.chunk_size
        if (
            block_manager.paged_state_checkpoints is None
            or block_manager.state_offload is None
            or chunk <= hbs
            or chunk % hbs
        ):
            logger.warning(
                "Mooncake Store state tier: ATOM_STORE_PROMPT_TAIL is off: no joint "
                "load of KV chunks (%d tokens) and state images on hash blocks of %d",
                chunk,
                hbs,
            )
            return
        self._prompt_tail = True
        self._lookup_client.backend.prompt_tail_block = hbs
        block_manager.keep_anchor_in_tail(chunk)
        logger.info(
            "Mooncake Store state tier: ATOM_STORE_PROMPT_TAIL on: prompt-end "
            "anchors stay on the %d-token hash block, and the prompt's KV from the "
            "last %d-token chunk boundary to its anchor is stored as a tail object",
            hbs,
            chunk,
        )

    def get_num_new_matched_tokens(self, seq):
        matched = super().get_num_new_matched_tokens(seq)
        # The lookup's found images, indexed before admission weighs them.
        for h in self._lookup_client.backend.take_found_images(str(seq.id)):
            if h not in self._retired:
                # Adopted, not stored: no residency evidence for the
                # retention policy and no revival of a pending retirement.
                self._block_manager.state_offload.note_stored(h, found=True)
        return matched
