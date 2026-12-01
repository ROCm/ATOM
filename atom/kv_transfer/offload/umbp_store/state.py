# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Kimi-K3's KDA state images on a UMBP standalone server.

One object holds one PP stage's checkpoint image of one block boundary: the
stage's KDA conv and SSM planes as the checkpoint store keeps them, a few tens
of MB. Its key is

    ``{state namespace}/w{rank}of{world}/{prefix hash:016x}``

shaped like a KV chunk's key (`kv_store.keys`): the rank is the PP-aware
worker id, the prefix hash ATOM's block hash at the boundary -- the identity
`StateOffloadIndex`, the HBM checkpoint store and every report already use.
The state namespace folds the KV namespace in (model, dtypes, PP split,
speculative config) with the stages' joint checkpoint layout id (every
stage's conv/SSM shapes and dtypes, layer counts, image sizes) and this
codec's id, so a build that changes either reads none of another's images.

The bytes pass through staging lanes carved from the worker's registered
transfer pool (`StateStagingPool`): a stage's checkpoint store, and the
per-request state on a prefill node with a MoRIIO fabric, may live in VMM
memory the server cannot map. A store copies the image from its checkpoint
store entry into a lane and puts the lane; a load gets into a lane and
scatters it over the request's Active Slot. The copies run on the forward's
stream, as the KV leg's do (`KVStoreOffloadConnector.STAGES_ON_FORWARD_STREAM`).

What UMBP adds to the tier's contract (`StateOffloadTier` drives this codec
as it drives LMCache's):

* First writer wins and nothing is removed: a put of a key the server holds
  answers True and keeps the old bytes. A store must therefore never read its
  source after the engine may have reclaimed it, or another prefix's bytes
  would stay on the server under this prefix's hash for good, behind every
  later correct put. `put` refuses past the source read window, counted from
  the worker's own receipt of the store.
* A put that raised may leave the server reading its lane: the lane is
  quarantined and the worker loads nothing more from the server
  (`UMBPStoreOffloadConnector._distrust_store`), images or KV.
* A lookup refreshes what it finds in the server's LRU, so a touch is an
  ``exists``.
"""

from __future__ import annotations

import hashlib
import json
import logging
import threading
import time
import uuid
from collections import Counter, OrderedDict
from collections.abc import Callable, Iterable
from typing import Any

import torch

from atom.kv_transfer.offload.hybrid.kimi_k3.state_object import TouchResult
from atom.kv_transfer.offload.kv_store.client import CallRefused
from atom.kv_transfer.offload.kv_store.keys import probe_key
from atom.kv_transfer.offload.kv_store.pool import SlotPoolExhausted
from atom.utils import envs

logger = logging.getLogger("atom")

#: The prefix of every state namespace: no state key is ever a KV chunk key.
STATE_NAMESPACE_PREFIX = "atomumbp1s-"
#: Bumped when the byte order of an image object changes.
K3_STATE_CODEC_ID = "k3-state-image-v1"
#: A lane starts on a page, as a transfer slot does.
_LANE_ALIGN = 4096
#: Lanes beyond this are left uncarved: the tier runs one store and one load
#: at a time, plus the startup probe.
_MAX_LANES = 8
#: Seconds between two warnings of one kind.
_WARNING_INTERVAL_S = 30.0
_MIB = 1 << 20
#: ATOM_UMBP_STATE_VERIFY: stored digests kept per stage, oldest dropped, and
#: how many restores are logged one by one (every mismatch is).
_VERIFY_DIGESTS_MAX = 1 << 18
_VERIFY_LOG_FIRST = 20


def state_namespace(kv_namespace: str, joint_layout_id: str) -> str:
    """The namespace a stage's images are keyed under, for this KV namespace
    and the stages' joint checkpoint layout."""
    document = json.dumps(
        {"kv": kv_namespace, "layout": joint_layout_id, "codec": K3_STATE_CODEC_ID},
        sort_keys=True,
        separators=(",", ":"),
    ).encode()
    return (
        STATE_NAMESPACE_PREFIX + hashlib.blake2b(document, digest_size=12).hexdigest()
    )


def state_key(namespace: str, rank: int, world: int, prefix_hash: int) -> str:
    """The key of worker `rank`'s image of the boundary `prefix_hash`."""
    h = int(prefix_hash) & 0xFFFF_FFFF_FFFF_FFFF
    return f"{namespace}/w{int(rank)}of{int(world)}/{h:016x}"


def _round_up(value: int, multiple: int) -> int:
    return -(-int(value) // multiple) * multiple


class Lane:
    """One image-sized piece of the registered staging memory."""

    __slots__ = ("index", "leased", "ptr", "tensor")

    def __init__(self, index: int, tensor: torch.Tensor) -> None:
        self.index = index
        self.tensor = tensor
        self.ptr = int(tensor.data_ptr())
        self.leased = False

    def __repr__(self) -> str:
        return f"Lane#{self.index}@{self.ptr:#x}"


class StateStagingPool:
    """Image-sized lanes carved from a worker's registered transfer memory.

    `acquire` blocks until a lane is free. A lane whose last server or GPU
    access is unconfirmed (a call or copy that raised) is quarantined for
    good, as a transfer slot is; the transfer pool then keeps its memory at
    close (`unsettled`).
    """

    def __init__(
        self,
        view: torch.Tensor,
        image_bytes: int,
        *,
        setting: str = "umbp_store.state_staging_mib",
        label: str = "UMBP K3 offload",
    ) -> None:
        self.image_bytes = int(image_bytes)
        if self.image_bytes <= 0:
            raise ValueError("a state image needs a positive size")
        self.label = label
        self.stride = _round_up(self.image_bytes, _LANE_ALIGN)
        count = min(_MAX_LANES, int(view.numel()) // self.stride)
        if count < 2:
            need = -(-2 * self.stride // _MIB)
            raise ValueError(
                f"{setting} holds {count} lane(s) of this stage's "
                f"{self.image_bytes}-byte KDA state image; the state tier needs "
                f"two (a store and a load at once): set {setting} to at least "
                f"{need}"
            )
        self._lanes = [
            Lane(i, view[i * self.stride : i * self.stride + self.image_bytes])
            for i in range(count)
        ]
        self._free = list(self._lanes)
        self._quarantined = 0
        self._closed = False
        self._cond = threading.Condition()
        self.waits = 0
        self.wait_ms_total = 0.0
        self.wait_ms_max = 0.0

    @property
    def capacity(self) -> int:
        return len(self._lanes)

    @property
    def quarantined(self) -> int:
        with self._cond:
            return self._quarantined

    def acquire(self) -> Lane:
        """A free lane, waiting for one.

        Raises:
            SlotPoolExhausted: Every lane is quarantined.
            RuntimeError: The pool is closed.
        """
        started = time.perf_counter()
        waited = False
        with self._cond:
            while True:
                if self._closed:
                    raise RuntimeError(
                        f"{self.label}: the state staging pool is closed"
                    )
                if self._quarantined >= len(self._lanes):
                    raise SlotPoolExhausted(
                        f"{self.label}: every state staging lane is quarantined"
                    )
                if self._free:
                    lane = self._free.pop(0)
                    lane.leased = True
                    break
                waited = True
                self._cond.wait()
            if waited:
                ms = (time.perf_counter() - started) * 1000.0
                self.waits += 1
                self.wait_ms_total += ms
                self.wait_ms_max = max(self.wait_ms_max, ms)
        return lane

    def release(self, lane: Lane) -> None:
        """Return a lane no server or GPU access can still reach."""
        with self._cond:
            self._require_leased(lane)
            lane.leased = False
            self._free.append(lane)
            self._cond.notify_all()

    def quarantine(self, lane: Lane, reason: str) -> None:
        """Take a lane out of use for good: its last access is unconfirmed."""
        with self._cond:
            self._require_leased(lane)
            lane.leased = False
            self._quarantined += 1
            out, total = self._quarantined, len(self._lanes)
            self._cond.notify_all()
        logger.warning(
            "%s: quarantined state staging lane %r for good (%s); %d of %d out of use",
            self.label,
            lane,
            reason,
            out,
            total,
        )

    def unsettled(self) -> bool:
        """Whether a transfer may still reach a lane: one is leased or
        quarantined (`TransferSlotPool.close` keeps the memory then)."""
        with self._cond:
            return self._quarantined > 0 or any(lane.leased for lane in self._lanes)

    def close(self) -> None:
        with self._cond:
            self._closed = True
            self._cond.notify_all()

    @staticmethod
    def _require_leased(lane: Lane) -> None:
        if not lane.leased:
            raise RuntimeError(f"{lane!r} is not held by a transfer")


def _as_bytes(segment: torch.Tensor) -> torch.Tensor:
    """A contiguous tensor's bytes, flat."""
    if not segment.is_contiguous():
        raise ValueError("a state image segment must be contiguous")
    return segment.reshape(-1).view(torch.uint8)


def _host_digest(host: torch.Tensor) -> int:
    """A 64-bit digest of a host byte tensor's bytes."""
    data = host.reshape(-1).view(torch.uint8).numpy()
    try:
        import xxhash
    except ImportError:  # pragma: no cover - the image ships xxhash
        return int.from_bytes(hashlib.blake2b(data, digest_size=8).digest(), "little")
    return xxhash.xxh64(data).intdigest()


class UMBPStateCodec:
    """One stage's KDA checkpoint image as one UMBP object.

    The surface `StateOffloadTier` drives (`put` / `get` / `touch`), plus
    `touch_many`, which the worker asks once per step for all of a step's
    touches. `put` reads the image's checkpoint store units
    (`backend.page_unit_views`), `get` writes the request's Active Slot
    (`backend.state_entry_views`); the two are one ordered byte stream.
    """

    #: `StateOffloadTier` hands `put` the worker's receipt time.
    takes_receipt_time = True

    def __init__(
        self,
        backend: Any,
        staging: StateStagingPool,
        worker: Any,
        *,
        namespace: str,
        rank: int,
        world: int,
        image_bytes: int,
        stream_provider: Callable[[], Any] | None,
        read_window_s: float,
        label: str = "UMBP K3 offload",
    ) -> None:
        self._backend = backend
        self._staging = staging
        self._worker = worker
        self._namespace = namespace
        self._rank = int(rank)
        self._world = int(world)
        self.entry_bytes = int(image_bytes)
        if self.entry_bytes != staging.image_bytes:
            raise ValueError(
                f"state lanes of {staging.image_bytes} B for {self.entry_bytes}-byte images"
            )
        self._stream_provider = stream_provider
        self._read_window_s = float(read_window_s)
        self._label = label
        self._counts: Counter = Counter()
        self._counts_lock = threading.Lock()
        self._next_warning_at: dict[str, float] = {}
        # ATOM_UMBP_STATE_VERIFY: the digest of the first image stored under
        # each prefix hash (first writer wins on the server too).
        self._verify = bool(envs.ATOM_UMBP_STATE_VERIFY)
        self._verify_digests: OrderedDict[int, int] = OrderedDict()
        self._verify_logged = 0

    @property
    def namespace(self) -> str:
        return self._namespace

    def key(self, prefix_hash: int) -> str:
        return state_key(self._namespace, self._rank, self._world, prefix_hash)

    # -- the tier's surface ------------------------------------------------
    def put(
        self,
        prefix_hash: int,
        unit_ids,
        on_source_released: Callable[[], None] | None = None,
        *,
        received_at: float | None = None,
    ) -> bool:
        """Store the image in `unit_ids` under `prefix_hash`; whether the
        server holds an object of that key once it returns.

        Raises what the client raises; a put that raised leaves its lane
        quarantined and the server distrusted.
        """
        try:
            return self._put(prefix_hash, unit_ids, on_source_released, received_at)
        except BaseException:
            self._count("stores_failed")
            raise

    def _put(self, prefix_hash, unit_ids, on_source_released, received_at) -> bool:
        client = self._worker._client
        if client is None:
            raise CallRefused(f"{self._label}: the worker is not registered")
        key = self.key(prefix_hash)
        lane = self._staging.acquire()
        # After the wait for a lane, right before the source is read: past the
        # window the engine may have handed the units to another image.
        if (
            received_at is not None
            and time.monotonic() - float(received_at) > self._read_window_s
        ):
            self._staging.release(lane)
            self._count("stores_past_read_window")
            self._warn(
                "store:read_window",
                "%s: a state store reached its source %.0fs after the worker took "
                "it, past the %.0fs read window; nothing is read or stored",
                self._label,
                time.monotonic() - float(received_at),
                self._read_window_s,
            )
            return False
        try:
            self._gather(lane.tensor, self._backend.page_unit_views(unit_ids))
        except BaseException:
            self._release_once_idle(lane, "a state image copy raised")
            raise
        if self._verify:
            self._remember_digest(prefix_hash, lane.tensor)
        if on_source_released is not None:
            on_source_released()
        try:
            [stored] = client.put([key], [lane.ptr], [self.entry_bytes])
        except CallRefused:
            self._staging.release(lane)
            raise
        except BaseException as exc:
            self._staging.quarantine(lane, "a state image put raised")
            self._worker._distrust_store(f"a state image put raised {exc!r}")
            raise
        # The server copied before it answered: the lane is idle.
        self._staging.release(lane)
        self._count("stores_ok" if stored else "stores_refused")
        return bool(stored)

    def get(self, prefix_hash: int, slot) -> bool:
        """Load the image of `prefix_hash` into Active Slot `slot`; False on a
        miss (evicted, never stored, another size) or a server this worker no
        longer loads from."""
        try:
            return self._get(prefix_hash, slot)
        except BaseException:
            self._count("loads_failed")
            raise

    def _get(self, prefix_hash: int, slot) -> bool:
        client = self._worker._client
        if client is None or self._worker._load_refusal(client) is not None:
            self._count("loads_refused")
            return False
        key = self.key(prefix_hash)
        lane = self._staging.acquire()
        try:
            [read] = client.get([key], [lane.ptr], [self.entry_bytes])
        except CallRefused:
            self._staging.release(lane)
            raise
        except BaseException:
            # A late transfer of the get writes only this lane.
            self._staging.quarantine(lane, "a state image get raised")
            raise
        if not read:
            self._staging.release(lane)
            self._count("loads_missed")
            return False
        returned = self._digest_of([lane.tensor]) if self._verify else None
        try:
            self._scatter(lane.tensor, self._backend.state_entry_views(slot))
        except BaseException:
            self._release_once_idle(lane, "a state image copy raised")
            raise
        self._staging.release(lane)
        if self._verify:
            self._check_restore(prefix_hash, returned, slot)
        # And once after the get, as the KV leg does: a mark placed while it
        # ran is one the look before it missed.
        if self._worker._load_refusal(client) is not None:
            self._count("loads_refused")
            return False
        self._count("loads_ok")
        return True

    def touch(self, prefix_hash: int) -> TouchResult:
        return self.touch_many([prefix_hash])[int(prefix_hash)]

    def touch_many(self, hashes: Iterable[int]) -> dict[int, TouchResult]:
        """Whether each image is still on the server, refreshing those that
        are (the server's lookup refreshes what it finds). GONE for every
        image of a server this worker no longer loads from: the index forgets
        them before a request parks on a load that would be refused."""
        hashes = [int(h) for h in hashes]
        client = self._worker._client
        if client is None or self._worker._load_refusal(client) is not None:
            return dict.fromkeys(hashes, TouchResult.GONE)
        present = client.exists([self.key(h) for h in hashes])
        found = {
            h: TouchResult.REFRESHED if held else TouchResult.GONE
            for h, held in zip(hashes, present, strict=True)
        }
        gone = sum(1 for r in found.values() if r is TouchResult.GONE)
        self._count("touches", len(hashes))
        self._count("touches_gone", gone)
        return found

    # -- startup ---------------------------------------------------------------
    def probe(self, timeout_s: float, retry_s: float = 0.5) -> None:
        """Send one image of random bytes through two lanes and the server and
        compare it back, or raise.

        UMBP cannot remove by key: the probe's object stays on the server
        until it is evicted, one image per worker start.
        """
        client = self._worker._client
        key = probe_key(self._namespace, self._rank, uuid.uuid4().hex)
        n = self.entry_bytes
        held: list[Lane] = []
        try:
            source = self._staging.acquire()
            held.append(source)
            target = self._staging.acquire()
            held.append(target)
            source.tensor.copy_(
                torch.randint(
                    0, 256, (n,), dtype=torch.uint8, device=source.tensor.device
                )
            )
            target.tensor.zero_()
            self._synchronize(source.tensor.device)
            deadline = time.monotonic() + timeout_s
            while True:
                [stored] = self._probe_call(
                    held, source, lambda: client.put([key], [source.ptr], [n]), put=True
                )
                if stored or time.monotonic() >= deadline:
                    break
                time.sleep(retry_s)
            if not stored:
                raise RuntimeError(
                    f"{self._label} startup probe: the server at {client.address} "
                    f"did not store a {n}-byte state image"
                )
            [present] = client.exists([key])
            if not present:
                raise RuntimeError(
                    f"{self._label} startup probe: a state image just put is not on "
                    f"the server at {client.address}"
                )
            [read] = self._probe_call(
                held, target, lambda: client.get([key], [target.ptr], [n])
            )
            if not read:
                raise RuntimeError(
                    f"{self._label} startup probe: the server at {client.address} "
                    "did not return the state image just put"
                )
            self._synchronize(target.tensor.device)
            if not torch.equal(source.tensor, target.tensor):
                raise RuntimeError(
                    f"{self._label} startup probe: the state image read back "
                    "differs from the one written"
                )
        except BaseException:
            for lane in held:
                self._release_once_idle(lane, "a state startup probe failed")
            raise
        for lane in held:
            self._staging.release(lane)
        logger.warning(
            "%s startup probe: UMBP cannot remove by key; the state probe object "
            "%s stays on the server until it is evicted",
            self._label,
            key,
        )

    def _probe_call(self, held, lane, call, *, put: bool = False):
        try:
            return call()
        except CallRefused:
            raise
        except BaseException as exc:
            held.remove(lane)
            self._staging.quarantine(lane, "a state startup probe call raised")
            if put:
                self._worker._distrust_store(
                    f"the state startup probe's put raised {exc!r}"
                )
            raise

    # -- copies ------------------------------------------------------------------
    def _gather(self, lane: torch.Tensor, segments: list[torch.Tensor]) -> None:
        """The image's segments, in order, into `lane`; done when this returns."""
        segments = list(segments)
        sizes = [int(s.numel()) * s.element_size() for s in segments]
        if sum(sizes) != self.entry_bytes:
            raise ValueError(
                f"{self._label}: a state image's units hold {sum(sizes)} B, "
                f"not {self.entry_bytes}"
            )
        if lane.device.type != "cuda":
            at = 0
            for segment, size in zip(segments, sizes, strict=True):
                lane[at : at + size].copy_(_as_bytes(segment))
                at += size
            return

        def launch():
            if len(segments) == 1:
                lane.copy_(_as_bytes(segments[0]), non_blocking=True)
                return
            from atom.kv_transfer.offload.dense.triton_kv_staging import (
                fused_pack_chunk_major,
            )

            fused_pack_chunk_major(segments, sizes, [1], [0], lane)

        self._on_forward_stream(lane.device, launch)

    def _scatter(self, lane: torch.Tensor, segments: list[torch.Tensor]) -> None:
        """`lane` over the Active Slot's segments, in order; done when this
        returns."""
        segments = list(segments)
        sizes = [int(s.numel()) * s.element_size() for s in segments]
        if sum(sizes) != self.entry_bytes:
            raise ValueError(
                f"{self._label}: an Active Slot holds {sum(sizes)} B, "
                f"not {self.entry_bytes}"
            )
        if lane.device.type != "cuda":
            at = 0
            for segment, size in zip(segments, sizes, strict=True):
                _as_bytes(segment).copy_(lane[at : at + size])
                at += size
            return

        def launch():
            if len(segments) == 1:
                _as_bytes(segments[0]).copy_(lane, non_blocking=True)
                return
            from atom.kv_transfer.offload.dense.triton_kv_staging import (
                fused_unpack_chunk_major,
            )

            fused_unpack_chunk_major(lane, segments, sizes, [1], [0])

        self._on_forward_stream(lane.device, launch)

    def _on_forward_stream(self, device: torch.device, launch) -> None:
        """Run `launch` on the forward's stream and wait for it.

        The forward's stream, not a side stream: a copy kernel beside a
        persistent kernel that needs every CU can deadlock with it (the KV
        leg's `STAGES_ON_FORWARD_STREAM`). Ordered after every forward queued
        before it, which a store's source (written by the copy of an earlier
        batch) needs anyway.
        """
        stream = self._stream_provider() if self._stream_provider else None
        with torch.cuda.device(device):
            if stream is None:
                stream = torch.cuda.current_stream(device)
            with torch.cuda.stream(stream):
                launch()
                done = torch.cuda.Event()
                done.record(stream)
        done.synchronize()

    def _release_once_idle(self, lane: Lane, reason: str) -> None:
        """After a copy that raised: release the lane only once the device is
        idle, else quarantine it."""
        try:
            self._synchronize(lane.tensor.device)
        except Exception:  # noqa: BLE001  # cannot fence: keep the lane out
            self._staging.quarantine(lane, f"{reason}, and the device did not fence")
            return
        self._staging.release(lane)

    @staticmethod
    def _synchronize(device: torch.device) -> None:
        if torch.device(device).type == "cuda":
            torch.cuda.synchronize(device)

    # -- ATOM_UMBP_STATE_VERIFY ---------------------------------------------------
    def _digest_of(self, segments) -> int:
        """The digest of `segments`' bytes in order, copied to the host on the
        forward's stream like `_gather` -- never on the legacy default stream,
        which waits for every stream of the device, a PP send or receive in
        flight included, and stalls the pipeline behind it."""
        flat = [_as_bytes(s) for s in segments]
        host = torch.empty(sum(int(t.numel()) for t in flat), dtype=torch.uint8)
        if flat[0].device.type != "cuda":
            at = 0
            for t in flat:
                host[at : at + t.numel()].copy_(t)
                at += t.numel()
            return _host_digest(host)

        def launch():
            at = 0
            for t in flat:
                host[at : at + t.numel()].copy_(t)
                at += t.numel()

        self._on_forward_stream(flat[0].device, launch)
        return _host_digest(host)

    def _remember_digest(self, prefix_hash: int, image: torch.Tensor) -> None:
        """Keep the first stored image's digest of `prefix_hash`; a later store
        of other bytes under it is counted (the server keeps the first)."""
        h = int(prefix_hash)
        digest = self._digest_of([image])
        with self._counts_lock:
            first = self._verify_digests.get(h)
            if first is None:
                self._verify_digests[h] = digest
                if len(self._verify_digests) > _VERIFY_DIGESTS_MAX:
                    self._verify_digests.popitem(last=False)
        if first is not None and first != digest:
            self._count("verify_put_differs")
            logger.error(
                "[UMBP-STATE-VERIFY] %s rank=%d h=%016x: a second store of this "
                "boundary carries other bytes (first %016x, now %016x)",
                self._label,
                self._rank,
                h & 0xFFFF_FFFF_FFFF_FFFF,
                first,
                digest,
            )

    def _check_restore(self, prefix_hash: int, returned: int, slot) -> None:
        """Compare the bytes the server returned and the Active Slot after the
        scatter with the stored image's digest."""
        h = int(prefix_hash)
        restored = self._digest_of(self._backend.state_entry_views(slot))
        with self._counts_lock:
            expected = self._verify_digests.get(h)
        if expected is None:
            outcome = "verify_unknown"
        elif returned != expected:
            outcome = "verify_server_mismatch"
        elif restored != expected:
            outcome = "verify_slot_mismatch"
        else:
            outcome = "verify_ok"
        self._count(outcome)
        bad = outcome in ("verify_server_mismatch", "verify_slot_mismatch")
        if bad or self._verify_logged < _VERIFY_LOG_FIRST:
            self._verify_logged += 1
            (logger.error if bad else logger.info)(
                "[UMBP-STATE-VERIFY] %s rank=%d h=%016x stored=%s returned=%016x "
                "slot=%016x %s",
                self._label,
                self._rank,
                h & 0xFFFF_FFFF_FFFF_FFFF,
                "-" if expected is None else f"{expected:016x}",
                returned,
                restored,
                outcome,
            )

    # -- observability -----------------------------------------------------------
    def _count(self, name: str, n: int = 1) -> None:
        with self._counts_lock:
            self._counts[name] += n

    def stats(self) -> dict[str, float]:
        """Cumulative calls by outcome, and the lanes' waits."""
        with self._counts_lock:
            counts = dict(self._counts)
        staging = self._staging
        counts.update(
            lane_waits=staging.waits,
            lane_wait_ms_total=round(staging.wait_ms_total, 3),
            lane_wait_ms_max=round(staging.wait_ms_max, 3),
            lanes_quarantined=staging.quarantined,
        )
        return counts

    def _warn(self, kind: str, message: str, *args: Any) -> None:
        now = time.monotonic()
        if now < self._next_warning_at.get(kind, 0.0):
            return
        self._next_warning_at[kind] = now + _WARNING_INTERVAL_S
        logger.warning(message, *args)


__all__ = [
    "K3_STATE_CODEC_ID",
    "STATE_NAMESPACE_PREFIX",
    "Lane",
    "StateStagingPool",
    "UMBPStateCodec",
    "state_key",
    "state_namespace",
]
