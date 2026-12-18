# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The paged KV pool, with the part MORI-UMBP manages shared across ranks.

`UmbpBlockPool` is what the `umbp_pool` connector hands the scheduler: this
process's own `BlockPool` for block ids `[0, P)` and a `UmbpL1Pool` for
`[P, N)`, where `P = split_point(N, share_ratio)` -- 0 at a ratio of 1, when
UMBP manages every block. Placement is private first; a private block whose
content is about to be overwritten is demoted into the UMBP part rather than
dropped, so other ranks can still fetch it. Kernels see one arena either way;
only who manages a block differs.

`UmbpL1Pool` is the scheduler's view of the UMBP part. Every change to it is
one this process asked for, so the view here is exact without a notification
channel:

  * hold / release / publish are applied locally at once and sent to UMBP in
    order, in a batch, before the next call that needs a decision from it;
  * `pop` (which block next, what gets evicted) and `fetch` (what other pools
    hold) are decided by UMBP.

UMBP owns the free list, eviction and the content index of that part. Pools of
one group share the index, so a prefix another engine instance (another DP
rank) already computed is copied into this rank's pool on demand and then read
locally.

`UmbpPoolMemory` is the model runner's side: it supplies the allocation's
`[P, N)` layout to UMBP and tells UMBP how far the GPU has got. Local IPC uses
this process's ordinary allocation; the optional FABRIC path obtains the final
KV tensor from UMBP's native L1 memory helper in this same process.

That last part is what makes sharing safe. The scheduler publishes a block when
the forward that fills it is issued, and frees one while a forward may still be
writing it; a forward returns before the device is done. Within this engine
that is fine, because its readers queue behind its writers on the device. UMBP
copies from another process and is not in that queue. So every batch of
updates carries a timestamp, the runner records a device event after each
forward, and when the event completes it tells UMBP that everything stamped up
to then has landed. UMBP reads or fills a block from outside only after that.

Built by the `umbp_pool` KV connector (`connector.py`), which reads its settings
off `kv_transfer_config` (`settings.py`). Needs the `mori_umbp_l1` client
module and a running UMBP L1 service.
"""

from __future__ import annotations

import array
import hashlib
import json
import logging
import os
import threading
import time
from collections import deque
from collections.abc import Callable, Hashable, Iterable, Sequence
from itertools import islice, pairwise
from typing import Any

from atom.kv_transfer.pool.umbp.settings import UmbpPoolSettings
from atom.model_engine.block_pool import BlockPool
from atom.model_engine.kv_block import Block
from atom.model_engine.kv_block_pool import KVBlockPool, KVPoolMemory

logger = logging.getLogger("atom")

_KEY_BYTES = 8
_PARTS_WAIT_S = 120.0


def _pipeline_parts(config) -> int:
    return int(getattr(config, "pipeline_parallel_size", 1) or 1)


def _open_pool(client, pool_id: str, parts: int) -> int:
    deadline = time.monotonic() + (_PARTS_WAIT_S if parts > 1 else 0)
    while True:
        try:
            return client.open(pool_id)
        except RuntimeError as exc:
            if "not attached and bound" not in str(exc) or time.monotonic() >= deadline:
                raise
            time.sleep(0.2)


class FabricFetchInDoubtError(RuntimeError):
    """A FABRIC destination may still be written; its slots must stay held."""


def _wait_writable(client, pool_id, groups, reason, *, best_effort=False):
    """Wait on a private snapshot. Fetch threads never edit scheduler state."""
    started = time.perf_counter()
    for ticket, slots in groups.items():
        # Only an imminent overwrite may forgo a queued cache save. MORI
        # still fences reads already in progress before returning success.
        if best_effort and reason in ("compute", "fetch"):
            client.wait_writable(pool_id, ticket, slots, drop_queued=True)
        else:
            client.wait_writable(pool_id, ticket, slots)
    elapsed = time.perf_counter() - started
    if elapsed >= 0.005:
        logger.info(
            "UMBP reserve wait pool=%s path=%s tickets=%d slots=%d ms=%.3f",
            pool_id,
            reason,
            len(groups),
            sum(map(len, groups.values())),
            elapsed * 1e3,
        )


def _fetch_reserved(client, pool_id, keys, ids, groups, *, best_effort=False):
    # Fetch can start H2D before admission or even before this pass ends.
    # The existing server-side check for prior owner-stream writes still applies.
    _wait_writable(client, pool_id, groups, "fetch", best_effort=best_effort)
    return client.fetch(pool_id, keys, dst_slots=ids)


def _load_client_module():
    try:
        import mori_umbp_l1
    except ImportError as exc:  # pragma: no cover - deployment error
        raise RuntimeError(
            "the umbp_pool connector needs the mori_umbp_l1 module on "
            "PYTHONPATH (built from mori with -DBUILD_UMBP_L1_PYTHON=ON)"
        ) from exc
    return mori_umbp_l1


def _load_native_l1_helpers():
    try:
        from mori.umbp_l1 import NativeL1Memory, require_native_l1_support
    except ImportError as exc:  # pragma: no cover - deployment error
        raise RuntimeError(
            "UMBP FABRIC needs mori.umbp_l1.NativeL1Memory; install the MORI "
            "Python package matching the native L1 cross-tray build"
        ) from exc
    return NativeL1Memory, require_native_l1_support


def _connect(settings: UmbpPoolSettings):
    module = _load_client_module()
    if settings.transport == "fabric":
        if getattr(module, "NATIVE_L1_FABRIC_VERSION", None) != 3:
            raise RuntimeError(
                "UMBP FABRIC needs the MORI extension with "
                "NATIVE_L1_FABRIC_VERSION=3"
            )
        if (
            settings.layout == "canonical"
            and getattr(module, "NATIVE_L1_NAMED_LAYOUT_VERSION", 0) != 1
        ):
            raise RuntimeError("canonical UMBP needs native L1 named layout support")
        _, require_native_l1_support = _load_native_l1_helpers()
        module = require_native_l1_support(module)
    return module, module.L1Client(settings.address)


def pool_id_for(config, settings: UmbpPoolSettings, rank: int = 0) -> str:
    """The name both processes of one engine rank know their pool by."""
    dp_rank = config.parallel_config.data_parallel_rank
    namespace = settings.namespace
    if settings.transport == "fabric":
        namespace = f"{settings.node_id}:{namespace}"
    return f"{namespace}:dp{dp_rank}:tp{rank}"


def share_group_for(config, settings: UmbpPoolSettings) -> str:
    """Pools exchange blocks only inside one group.

    The id has to change whenever a block's bytes would mean something else:
    another model, another KV or index dtype, another block size. Built from
    plain values only, so every rank of an engine derives the same one. UMBP
    additionally refuses a pool whose per-region block sizes differ from its
    group's.
    """
    if settings.group and settings.transport != "fabric":
        return settings.group
    spec = config.speculative_config
    facts = {
        "model": str(config.model),
        "kv_cache_dtype": str(config.kv_cache_dtype),
        "index_cache_dtype": str(config.index_cache_dtype),
        "block_size": int(config.kv_cache_block_size),
        "online_quant": json.dumps(
            config.quant_config.online_quant_config_raw, sort_keys=True, default=str
        ),
        "draft": None if spec is None else [str(spec.method), str(spec.model)],
    }
    if settings.transport == "fabric":
        # Config has resolved the cache dtypes/layout before either process
        # gets here. Model (including draft) revisions belong in the explicit
        # group: their local filesystem paths need not match across trays.
        del facts["model"]
        facts["index_cache_layout"] = config.index_cache_layout
        facts["draft"] = (
            None
            if spec is None
            else [str(spec.method), spec.draft_kv_dtype, spec.num_speculative_tokens]
        )
    if settings.layout == "canonical":
        # Native L1 validates the complete PAGE schema across every part.
        # A distinct group keeps old positional layouts out of this namespace.
        facts["page_layout"] = "canonical-v1"
    elif _pipeline_parts(config) > 1:
        # A PP block comprises different layer ranges, not the DP full-layer
        # block. Their backing-store keys must never alias.
        facts["pipeline_parallel_size"] = _pipeline_parts(config)
        facts["pipeline_partition"] = os.getenv("VLLM_PP_LAYER_PARTITION")
    digest = hashlib.sha1(json.dumps(facts, sort_keys=True).encode()).hexdigest()
    if settings.transport == "fabric":
        return f"{settings.group}:atom-{digest[:16]}"
    return f"atom-{digest[:16]}"


def _key(h: int) -> bytes:
    return h.to_bytes(_KEY_BYTES, "little")


def _hash(key: bytes) -> int:
    return int.from_bytes(key, "little")


class UmbpL1Pool(KVBlockPool):
    """`KVBlockPool` over the blocks UMBP manages (the `[P, N)` part).

    `client` is MORI's `mori_umbp_l1.L1Client`, which needs `Fetch` with
    `dst_slots` / `probe_only` and `Attach` with an external handle (ROCm/mori
    #1045). Its calls may come from several threads at once -- the scheduler's
    and the background fetches' -- which the client allows: each call is one
    gRPC request on a shared channel, with the GIL released.
    """

    shares_content = True
    async_fetch = True
    # With `fetch` off too: that stops this pool copying in, not the others
    # copying out of it.
    read_by_other_pools = True

    def __init__(
        self,
        client,
        ops,
        pool_id: str,
        num_blocks: int,
        on_evict: Callable[[int], None] | None = None,
        on_remap: Callable[[int], None] | None = None,
        grant_batch: int = 32,
        transport: str = "ipc",
        parts: int = 1,
    ):
        self._client = client
        self._fabric = transport == "fabric"
        self._fetch_error: FabricFetchInDoubtError | None = None
        self._op_hold, self._op_release, self._op_publish = ops
        self.pool_id = pool_id
        opened = _open_pool(client, pool_id, parts)
        if opened != num_blocks:
            raise ValueError(
                f"UMBP pool {pool_id} has {opened} blocks but the scheduler "
                f"addresses {num_blocks}"
            )
        self.num_blocks = num_blocks
        self.max_blocks = num_blocks
        self._on_evict = on_evict
        self._on_remap = on_remap
        # Told (block id, hash, tokens) before UMBP's grant destroys indexed
        # content, while the block still holds it (`UmbpBlockPool` keeps it).
        self.on_reclaim: Callable[[int, int, array.array], None] | None = None
        self.blocks: list[Block] = [Block(i) for i in range(num_blocks)]
        self._hash_to_block_id: dict[int, int] = {}
        # Publication survives index remapping/eviction until this allocation
        # is recycled or the group is explicitly cleared.
        self._published_hashes: dict[int, int] = {}
        self.index_version = 0
        self._used: set[int] = set()
        # Free blocks whose content is still indexed, i.e. what a prefix hit
        # could claim and what the next grant may destroy.
        self._cached_free = 0
        # Blocks UMBP has granted for fresh content: `_stash` not yet handed to
        # the manager, `_granted` handed out by `pop` and awaiting `allocate`.
        self._grant_batch = max(1, grant_batch)
        self._stash: deque[int] = deque()
        self._granted: set[int] = set()
        # Only the scheduler touches this map. An entry stays until the old
        # bytes are safe to overwrite, including while a fetch owns the slot.
        self._reservation_for: dict[int, int] = {}
        self._fetch_destinations: set[int] = set()
        self._reservation_block_size = 0
        self._reserve_best_effort = False
        self._reserve_calls = self._reserved_dirty = 0
        # Hold / release / publish transitions UMBP has not been told yet.
        self._op_kinds: list[int] = []
        self._op_slots: list[int] = []
        self._op_keys: list[bytes] = []
        self.blocks_evicted = 0
        self.blocks_retired = 0
        self.blocks_fetched = 0
        self.bytes_fetched = 0
        self.fetch_seconds = 0.0
        # owner -> (future, block ids, hashes, tokens_of, start, generation,
        # issued pass, asking duration) of a copy into held blocks (`fetch_async`).
        self._fetches: dict = {}
        # Scheduling passes so far (`poll_fetches(new_pass=True)`), which a
        # copy is stamped with when it starts: how many passes later it was
        # indexed is what the hand-off cost, the copy itself being milliseconds.
        self._pass = 0
        self.fetches_indexed = 0
        self.fetches_indexed_same_pass = 0
        self._executor = None
        # Bumped by `clear_index`: a copy started before a clear (a weight
        # update, a cache reset) must not be indexed after it.
        self._clear_generation = 0

    # ------------------------------- counts -------------------------------- #
    @property
    def num_usable_blocks(self) -> int:
        return self.num_blocks  # UMBP's part reserves no block

    @property
    def num_free(self) -> int:
        return self.num_blocks - len(self._used)

    @property
    def num_used(self) -> int:
        return len(self._used)

    @property
    def num_indexed(self) -> int:
        return len(self._hash_to_block_id)

    @property
    def num_reusable_free(self) -> int:
        return self._cached_free

    def has_free(self, n: int) -> bool:
        return self.num_free >= n

    def is_used(self, block_id: int) -> bool:
        return block_id in self._used

    def block(self, block_id: int) -> Block:
        return self.blocks[block_id]

    def eviction_stats(self) -> dict[str, int]:
        return {
            "blocks_evicted": self.blocks_evicted,
            "blocks_retired": self.blocks_retired,
            "blocks_total": self.num_blocks,
            "blocks_used": self.num_used,
            "blocks_free": self.num_free,
            "blocks_free_reusable": self.num_reusable_free,
            "blocks_indexed": self.num_indexed,
            "blocks_fetched": self.blocks_fetched,
        }

    # ------------------------------- index --------------------------------- #
    def lookup(self, h: int) -> int:
        return self._hash_to_block_id.get(h, -1)

    @property
    def index_get(self):
        return self._hash_to_block_id.get

    def count_used(self, block_ids: list[int], n: int) -> int:
        return len(self._used.intersection(islice(block_ids, n)))

    def _indexed(self, block_id: int) -> bool:
        h = self.blocks[block_id].hash
        return h != -1 and self._hash_to_block_id.get(h) == block_id

    def publish(self, block_id: int, h: int, token_ids: array.array) -> None:
        if block_id in self._reservation_for or block_id in self._fetch_destinations:
            raise RuntimeError(f"UMBP: publishing unfenced reserved slot {block_id}")
        block = self.blocks[block_id]
        index = self._hash_to_block_id
        old = block.hash
        if old not in (-1, h) and index.get(old) == block_id:
            del index[old]
            self.index_version += 1
            if self._on_evict is not None:
                self._on_evict(old)
        block.update(h, token_ids)
        prev = index.get(h)
        # A superseded held copy may still be read into DRAM, even after its
        # replacement is evicted. Do not resurrect that pinned slot. Clear
        # and allocation recycling reset its publication record explicitly.
        if prev == block_id or self._published_hashes.get(block_id) == h:
            return
        index[h] = block_id
        if prev is not None:
            # The older copy stops being reachable; UMBP frees it likewise.
            if prev not in self._used:
                self._cached_free -= 1
            self.index_version += 1
            if self._on_remap is not None:
                self._on_remap(h)
        self._published_hashes[block_id] = h
        self._defer(self._op_publish, block_id, _key(h))

    def clear_index(self) -> None:
        if self.reservations_enabled:
            self._drain_reservations()
        self.flush()
        self._client.clear(self.pool_id)
        self._hash_to_block_id.clear()
        self._published_hashes.clear()
        self.index_version += 1
        self._clear_generation += 1
        for block in self.blocks:
            if block.ref_count == 0:
                block.hash = -1
                block.token_ids = array.array("i")
        self._cached_free = 0

    def _forget(self, block_id: int) -> int:
        """UMBP handed out free block `block_id`: drop what it held.

        Returns the hash whose content that destroyed, or -1.
        """
        block = self.blocks[block_id]
        gone = -1
        if self._indexed(block_id):
            gone = block.hash
            if self.on_reclaim is not None:
                self.on_reclaim(block_id, gone, block.token_ids)
            del self._hash_to_block_id[gone]
            self.index_version += 1
            self.blocks_evicted += 1
            self._cached_free -= 1
            if self._on_evict is not None:
                self._on_evict(gone)
        block.hash = -1
        block.token_ids = array.array("i")
        self._published_hashes.pop(block_id, None)
        return gone

    def _check_evicted(self, mine: list[int], theirs: list[bytes]) -> None:
        if sorted(mine) != sorted(_hash(k) for k in theirs):
            raise RuntimeError(
                f"UMBP pool {self.pool_id}: local view diverged "
                f"(evicted here {len(mine)}, by UMBP {len(theirs)})"
            )

    # --------------------------- deferred updates -------------------------- #
    def _defer(self, kind: int, block_id: int, key: bytes | None = None) -> None:
        self._op_kinds.append(kind)
        self._op_slots.append(block_id)
        if key is not None:
            self._op_keys.append(key)

    def flush(self) -> None:
        self._check_fetch_state()
        if not self._op_kinds:
            return
        # A cancelled prompt can return untouched tail slots. Batch their
        # fences before Apply releases any of them back to MORI.
        if self._reservation_for:
            self._fence(set(self._op_slots), "release")
        kinds, slots, keys = self._op_kinds, self._op_slots, self._op_keys
        self._op_kinds, self._op_slots, self._op_keys = [], [], []
        # Stamped now, which is after every forward that could still be writing
        # these blocks was issued. UMBP leaves them alone until the runner's
        # device has caught up with this instant (`UmbpPoolMemory`).
        stamp = time.monotonic_ns()
        self._client.apply(self.pool_id, kinds, slots, keys, stamp)
        self.owner_progress_stamp = stamp

    # ---------------------------- allocation ------------------------------- #
    @property
    def reservations_enabled(self) -> bool:
        return self._reservation_block_size > 0

    def enable_reservations(self, block_size: int) -> None:
        if (
            not self._fabric
            or block_size <= 0
            or not all(
                callable(getattr(self._client, name, None))
                for name in ("reserve", "wait_writable")
            )
        ):
            raise RuntimeError(
                "ATOM_UMBP_RESERVE requires MORI FABRIC reservation support"
            )
        self._reservation_block_size = block_size
        self._reserve_best_effort = os.getenv("ATOM_UMBP_RESERVE_BEST_EFFORT") == "1"
        logger.info(
            "UMBP reserve enabled pool=%s block_size=%d best_effort=%d",
            self.pool_id,
            block_size,
            self._reserve_best_effort,
        )

    def _groups(self, slots: Iterable[int]) -> dict[int, list[int]]:
        groups: dict[int, list[int]] = {}
        pending = self._reservation_for
        for slot in slots:
            ticket = pending.get(slot)
            if ticket is not None:
                groups.setdefault(ticket, []).append(slot)
        return groups

    def _fence(self, slots: Iterable[int], reason: str) -> None:
        self._check_fetch_state()
        groups = self._groups(slots)
        if not groups:
            return
        try:
            _wait_writable(
                self._client,
                self.pool_id,
                groups,
                reason,
                best_effort=self._reserve_best_effort,
            )
        except Exception as exc:
            self._fetch_error = FabricFetchInDoubtError(
                f"UMBP pool {self.pool_id}: {reason} reservation wait failed; "
                "keeping slots held. Stop serving."
            )
            raise self._fetch_error from exc
        for ids in groups.values():
            for slot in ids:
                del self._reservation_for[slot]

    def wait_for_batch(self, seqs, widths) -> None:
        """Fresh prefill writes and all preceding reads must be ready.

        The producer only writes draft context KV to the target's slots. A
        possible q=1 decode on the producer fences its whole table instead.
        """
        self._check_fetch_state()
        if not self._reservation_for and not self._fetch_destinations:
            return
        from atom.model_engine.sequence import SequenceType

        size = self._reservation_block_size
        needed = set()
        for seq, width in zip(seqs.values(), widths, strict=True):
            table = seq.block_table
            if seq.type == SequenceType.PREFILL:
                end = int(seq.num_cached_tokens) + int(width)
                count = (end + size - 1) // size
                if count > len(table):
                    raise RuntimeError(f"UMBP: short prefill block table for {seq.id}")
                needed.update(islice(table, count))
            else:
                needed.update(table)
        if not needed.isdisjoint(self._fetch_destinations):
            raise RuntimeError("UMBP: scheduled a context with an unindexed fetch")
        self._fence(needed, "compute")

    def _drain_reservations(self) -> None:
        self._check_fetch_state()
        if self._fetches:
            from concurrent.futures import wait

            # A clear or shutdown must not republish a late copy, even
            # transiently. Only release its destinations after fetch has ended.
            self._clear_generation += 1
            wait([entry[0] for entry in self._fetches.values()])
            self.poll_fetches(new_pass=False)
        self._fence(self._reservation_for, "drain")

    def _reserve(self, count: int, need: int):
        try:
            slots, evicted, ticket, dirty = self._client.reserve(
                self.pool_id, count, need
            )
            granted = set(slots)
            if (
                len(granted) != len(slots)
                or len(slots) > count
                or any(i < 0 or i >= self.num_blocks for i in slots)
                or not granted.isdisjoint(self._used)
                or not granted.isdisjoint(self._granted)
                or not granted.isdisjoint(self._stash)
                or any(i in self._reservation_for for i in slots)
                or (dirty and ticket <= 0)
                or not granted.issuperset(dirty)
                or len(dirty) != len(set(dirty))
            ):
                raise ValueError("invalid UMBP reservation grant")
            self._reservation_for.update(dict.fromkeys(dirty, ticket))
        except Exception as exc:
            self._fetch_error = FabricFetchInDoubtError(
                f"UMBP pool {self.pool_id}: reservation failed. Stop serving."
            )
            raise self._fetch_error from exc
        self._reserve_calls += 1
        self._reserved_dirty += len(dirty)
        if self._reserve_calls == 1 or self._reserve_calls % 256 == 0:
            logger.info(
                "UMBP reserve pool=%s calls=%d dirty_total=%d pending=%d",
                self.pool_id,
                self._reserve_calls,
                self._reserved_dirty,
                len(self._reservation_for),
            )
        return slots, evicted

    def _refill(self, need: int) -> bool:
        """Get blocks from UMBP: `need` of them even if that evicts content,
        and up to a batch more as long as they cost nothing."""
        # Blocks already granted are free here but held at UMBP.
        available = self.num_free - len(self._stash) - len(self._granted)
        need = min(need, available)
        if need <= 0:
            return False
        self.flush()
        count = min(max(need, self._grant_batch), available)
        if self.reservations_enabled:
            slots, evicted = self._reserve(count, need)
        else:
            slots, evicted = self._client.allocate(self.pool_id, count, need)
        gone = [h for h in map(self._forget, slots) if h != -1]
        self._check_evicted(gone, evicted)
        self._stash.extend(slots)
        return bool(slots)

    def prepare(self, count: int) -> None:
        short = count - len(self._stash)
        if short > 0:
            self._refill(short)

    def pop(self) -> int:
        if not self._stash and not self._refill(1):
            raise AssertionError("No free blocks available")
        block_id = self._stash.popleft()
        self._granted.add(block_id)
        return block_id

    def allocate(self, block_id: int) -> Block:
        if block_id not in self._granted:
            raise NotImplementedError(
                "a UMBP pool allocates only the block ids `pop` handed out"
            )
        self._granted.remove(block_id)
        block = self.blocks[block_id]
        assert block.ref_count == 0
        block.reset()
        self._used.add(block_id)
        return block

    def claim(self, block_id: int) -> Block:
        block = self.blocks[block_id]
        if block_id in self._used:
            block.ref_count += 1
            return block
        assert block.ref_count == 0
        assert block_id not in self._granted and block_id not in self._stash
        block.ref_count = 1
        self._used.add(block_id)
        if self._indexed(block_id):
            self._cached_free -= 1
        self._defer(self._op_hold, block_id)
        return block

    def claim_many(self, block_ids: Iterable[int]) -> None:
        for block_id in block_ids:
            self.claim(block_id)

    def free(self, block_id: int) -> None:
        if block_id in self._fetch_destinations:
            raise RuntimeError(f"UMBP: fetch still owns destination slot {block_id}")
        block = self.blocks[block_id]
        block.ref_count -= 1
        if block.ref_count:
            return
        self._used.remove(block_id)
        if self._indexed(block_id):
            self._cached_free += 1
        self._defer(self._op_release, block_id)

    # ------------------------------ raw units ------------------------------ #
    def reserve_units(self, count: int, owner: Hashable) -> list[int] | None:
        raise NotImplementedError("raw PAGE units are not supported by the UMBP pool")

    def release_units(self, unit_ids: Iterable[int], owner: Hashable) -> None:
        raise NotImplementedError("raw PAGE units are not supported by the UMBP pool")

    def rekey_units(
        self, unit_ids: Iterable[int], old_owner: Hashable, new_owner: Hashable
    ) -> None:
        raise NotImplementedError("raw PAGE units are not supported by the UMBP pool")

    # ------------------------------ resizing ------------------------------- #
    def extend(self, count: int) -> int:
        return 0  # the pool is created at its full size

    def retire_top(self):
        return None

    # ------------------------------- sharing ------------------------------- #
    def fetch(
        self, hashes: Sequence[int], tokens_of: Callable[[int], array.array]
    ) -> int:
        self._check_fetch_state()
        if self._fabric:
            raise RuntimeError("UMBP FABRIC requires the held-slot fetch_async path")
        if not hashes:
            return 0
        self.flush()
        started = time.perf_counter()
        slots, evicted, copied, copied_bytes, *_ = self._client.fetch(
            self.pool_id, [_key(h) for h in hashes]
        )
        index = self._hash_to_block_id
        # What UMBP destroyed to make room comes first, and on its own: a
        # fetch that stops early (a copy or a lower tier failed) has emptied
        # destinations it then did not fill, so they are not among `slots`.
        for key in evicted:
            block_id = index.get(_hash(key))
            if block_id is None or block_id in self._used:
                raise RuntimeError(
                    f"UMBP pool {self.pool_id}: local view diverged "
                    f"(UMBP evicted a block this view does not hold free)"
                )
            self._forget(block_id)
        for i, block_id in enumerate(slots):
            h = hashes[i]
            current = index.get(h)
            if current == block_id:
                continue
            if current is not None or block_id in self._used or self._indexed(block_id):
                raise RuntimeError(
                    f"UMBP pool {self.pool_id}: local view diverged on fetch"
                )
            block = self.blocks[block_id]
            block.hash = h
            block.token_ids = tokens_of(i)
            self._published_hashes[block_id] = h
            index[h] = block_id
            self._cached_free += 1
        elapsed = time.perf_counter() - started
        self.blocks_fetched += copied
        self.bytes_fetched += copied_bytes
        self.fetch_seconds += elapsed
        if copied:
            logger.info(
                "UMBP pool %s: fetched %d of %d blocks from peer pools "
                "(%.1f MiB in %.1f ms)",
                self.pool_id,
                copied,
                len(hashes),
                copied_bytes / (1 << 20),
                elapsed * 1e3,
            )
        return len(slots)

    # --------------------------- background fetch --------------------------- #
    # `fetch` copies on the scheduler's thread, and under DP-attention every
    # rank waits for the slowest one's step. Copying into blocks this pool
    # already holds instead touches nothing UMBP decides, so the copy can run
    # while the scheduler keeps allocating and the device keeps computing:
    # the blocks are granted here, filled by UMBP, then published and released
    # here like any block a forward filled.

    def fetch_async(
        self,
        owner: Hashable,
        hashes: Sequence[int],
        tokens_of: Callable[[int], array.array],
    ) -> bool:
        """Start copying in the leading run of `hashes` other pools hold.

        True while a copy for `owner` is in flight (`fetch_pending`); its
        blocks are indexed by `poll_fetches` once it lands.
        """
        self._check_fetch_state()
        if owner in self._fetches:
            return True
        if not hashes:
            return False
        asked = time.perf_counter()
        keys = [_key(h) for h in hashes]
        *_, available = self._client.fetch(self.pool_id, keys, probe_only=True)
        room = self.num_free - len(self._stash) - len(self._granted)
        n = min(available, room)
        if n <= 0:
            return False
        self.prepare(n)
        n = min(n, len(self._stash))
        if n <= 0:
            return False
        ids = [self.pop() for _ in range(n)]
        for block_id in ids:
            # Held at UMBP since it granted them; nothing to tell it.
            self.allocate(block_id)
        groups = self._groups(ids) if self._reservation_for else None
        if self.reservations_enabled:
            self._fetch_destinations.update(ids)
        try:
            if groups:
                future = self._fetch_executor().submit(
                    _fetch_reserved,
                    self._client,
                    self.pool_id,
                    keys[:n],
                    ids,
                    groups,
                    best_effort=self._reserve_best_effort,
                )
            else:
                future = self._fetch_executor().submit(
                    self._client.fetch, self.pool_id, keys[:n], dst_slots=ids
                )
            self._fetches[owner] = (
                future,
                ids,
                list(hashes[:n]),
                tokens_of,
                (submitted := time.perf_counter()),
                self._clear_generation,
                self._pass,
                # What the caller's thread spent before the copy was on its way:
                # asking what other pools hold and for the blocks to copy into.
                submitted - asked,
            )
        except Exception as exc:
            if not self.reservations_enabled:
                raise
            # submit() can enqueue a copy and then fail to start a thread.
            # Without a tracked future, even a drain cannot prove completion.
            self._fetch_error = FabricFetchInDoubtError(
                f"UMBP: cannot confirm fetch submission for pool {self.pool_id}"
            )
            raise self._fetch_error from exc
        return True

    def fetch_pending(self, owner: Hashable) -> bool:
        self._check_fetch_state()
        return owner in self._fetches

    def _check_fetch_state(self) -> None:
        if self._fetch_error is not None:
            raise self._fetch_error

    def wait_fetch(self, owner: Hashable, timeout_s: float) -> bool:
        self._check_fetch_state()
        entry = self._fetches.get(owner)
        if entry is None:
            return True
        future = entry[0]
        if not future.done() and timeout_s > 0:
            from concurrent.futures import wait

            wait((future,), timeout=timeout_s)
        return future.done()

    def poll_fetches(self, new_pass: bool = True) -> None:
        """Index what finished copies brought in; release the rest."""
        self._check_fetch_state()
        if new_pass:
            self._pass += 1
        if not self._fetches:
            return
        done = [o for o, entry in self._fetches.items() if entry[0].done()]
        for owner in done:
            future, ids, hashes, tokens_of, started, generation, issued, asking = (
                self._fetches[owner]
            )
            try:
                slots, _, copied, copied_bytes, *_ = future.result()
                if self._fabric and list(slots) != ids[: len(slots)]:
                    raise ValueError(
                        "FABRIC fetch returned a non-prefix destination list"
                    )
            except Exception as exc:
                if self._fabric:
                    # A lost RPC reply is not proof that DMA stopped. Keep
                    # every destination held and the owner pending, and fail
                    # closed rather than recomputing into these slots. A
                    # drained failure must be returned by MORI as a completed
                    # (possibly empty) prefix, not as an ambiguous exception.
                    self._fetch_error = FabricFetchInDoubtError(
                        f"UMBP pool {self.pool_id}: FABRIC completion is unknown; "
                        f"quarantining {len(ids)} destination slots. Stop serving; "
                        "do not recycle KV memory until peers have drained."
                    )
                    raise self._fetch_error from exc
                logger.exception("UMBP pool %s: background fetch failed", self.pool_id)
                slots, copied, copied_bytes = [], 0, 0
            del self._fetches[owner]
            if self.reservations_enabled:
                self._fetch_destinations.difference_update(ids)
                # The worker waited for ALL destinations, even if the fetch
                # returned a short prefix. No one else could reuse a held id.
                for block_id in ids:
                    self._reservation_for.pop(block_id, None)
            # Content from before a clear is not indexed again.
            landed = len(slots) if generation == self._clear_generation else 0
            index = self._hash_to_block_id
            published = 0
            for i, block_id in enumerate(ids):
                h = hashes[i]
                # Computed here meanwhile: keep that copy, drop this one.
                if i < landed and h not in index:
                    self.publish(block_id, h, tokens_of(i))
                    published += 1
                self.free(block_id)
            if published:
                # A memoised walk stops at a miss it rereads; make it reread.
                self.index_version += 1
            elapsed = time.perf_counter() - started
            self.blocks_fetched += copied
            self.bytes_fetched += copied_bytes
            self.fetch_seconds += elapsed
            # 0: the pass that started the copy also indexed it (it waited).
            # 1: the next pass's top did, a step later. More: the copy was
            # still running at a pass top in between.
            passes_later = self._pass - issued
            self.fetches_indexed += 1
            self.fetches_indexed_same_pass += passes_later == 0
            when = (
                "same pass"
                if passes_later == 0
                else (
                    "1 pass later"
                    if passes_later == 1
                    else f"{passes_later} passes later"
                )
            )
            if copied:
                logger.info(
                    "UMBP pool %s: fetched %d of %d blocks from peer pools in the "
                    "background (%.1f MiB, %.1f ms until indexed), %s, "
                    "%.1f ms to ask",
                    self.pool_id,
                    copied,
                    len(ids),
                    copied_bytes / (1 << 20),
                    elapsed * 1e3,
                    when,
                    asking * 1e3,
                )

    def _fetch_executor(self):
        if self._executor is None:
            from concurrent.futures import ThreadPoolExecutor

            # The calls release the GIL; a few at once overlap their RPCs and
            # their copies, which UMBP runs outside its lock.
            self._executor = ThreadPoolExecutor(4, thread_name_prefix="umbp-fetch")
        return self._executor

    def close(self) -> None:
        if self.reservations_enabled:
            self._drain_reservations()
        try:
            self.flush()
        except Exception:  # noqa: BLE001 - the server may already be gone
            logger.debug("UMBP pool %s: flush on close failed", self.pool_id)
        if self._executor is not None:
            self._executor.shutdown(wait=False, cancel_futures=True)


class UmbpPoolMemory(KVPoolMemory):
    """Adapt the runner's KV allocation and `[P, N)` layout to UMBP.

    Blocks `[0, P)` stay private, `[P, N)` are UMBP's slots `[0, N - P)`
    (`split_point`; at a share ratio of 1 that is the whole pool). In FABRIC
    mode UMBP's in-process memory helper owns allocation, export, registration
    and safe detach. This adapter supplies the layout and owner write progress.
    The existing IPC path adopts an ordinary torch allocation.
    """

    # NativeL1Memory uses torch.empty in a scoped torch.cuda.MemPool. MORI
    # supplies its backing allocation; Torch's caching allocator still tracks
    # allocated bytes, as it does for IPC's torch.zeros. The opt-in FABRIC GPU
    # accounting test checks this contract on the deployed Torch runtime.
    counted_by_torch = True
    shares_blocks = True

    def __init__(
        self,
        client,
        pool_id: str,
        group: str,
        ratio: float,
        device_offset: int = 0,
        *,
        transport: str = "ipc",
        part: int = 0,
        num_parts: int = 1,
        layout: str = "partitioned",
    ):
        if transport == "fabric" and device_offset:
            raise ValueError(
                "UMBP FABRIC requires device_offset=0: the worker and L1 "
                "service must use the same GPU ordering"
            )
        self._client = client
        self.pool_id = pool_id
        self.group = group
        self.ratio = ratio
        self.part = part
        self.num_parts = num_parts
        self.layout = layout
        # Where this process's first device stands among the UMBP server's.
        self.device_offset = device_offset
        self._native_memory = None
        if transport == "fabric":
            NativeL1Memory, _ = _load_native_l1_helpers()
            kwargs = {"part": part, "num_parts": num_parts} if num_parts > 1 else {}
            self._native_memory = NativeL1Memory(client, pool_id, group, **kwargs)
        self._device = None
        # Where UMBP's part was adopted from; None until `bind_layout`.
        self._mapped_base: int | None = None
        # (when it was recorded, device event) per forward, oldest first.
        self._issued: deque = deque()
        self._wake = threading.Event()
        self._stopping = threading.Event()
        self._watcher: threading.Thread | None = None
        self._closed = False

    def writes_issued(self) -> int | None:
        if self._closed or self._stopping.is_set():
            if self._native_memory is not None:
                raise RuntimeError(f"UMBP pool {self.pool_id}: memory is closing")
            return
        if self._mapped_base is None:
            return
        import torch

        # Read the clock first: whatever the scheduler stamped before this
        # instant was decided before the event below was recorded, so the
        # event completing proves those writes landed.
        stamp = time.monotonic_ns()
        event = torch.cuda.Event()
        event.record()
        self._issued.append((stamp, event))
        if self._watcher is None:
            self._watcher = threading.Thread(
                target=self._report_progress,
                name=f"umbp-l1-commit-{self.pool_id}",
                daemon=True,
            )
            self._watcher.start()
        self._wake.set()
        return stamp

    def _report_progress(self) -> None:
        """Tell UMBP each time the device finishes another forward's writes."""
        issued = self._issued
        failed = False
        pending_stamp = None
        retry_delay = 0.01
        while not self._stopping.is_set():
            if not issued and pending_stamp is None:
                self._wake.clear()
                if self._stopping.is_set():
                    break
                if not issued:
                    self._wake.wait()
                continue
            if issued:
                # Polled, not waited on: a blocking wait here could hold up
                # the thread that issues the next forward. Keep the highest
                # completed stamp until Commit acknowledges it, including
                # when an idle owner will not issue another forward.
                if issued[0][1].query():
                    pending_stamp = issued.popleft()[0]
                    while issued and issued[0][1].query():
                        pending_stamp = issued.popleft()[0]
                elif pending_stamp is None:
                    time.sleep(0.0005)
                    continue
            try:
                if self._native_memory is not None:
                    # Bound reporter shutdown separately from memory teardown.
                    # A timed-out Commit is not evidence that DMA has drained.
                    kwargs = {"part": self.part} if self.num_parts > 1 else {}
                    self._client.commit(
                        self.pool_id, pending_stamp, timeout_ms=1000, **kwargs
                    )
                else:
                    self._client.commit(self.pool_id, pending_stamp)
                pending_stamp = None
                failed = False
                retry_delay = 0.01
            except Exception:  # sharing degrades, serving goes on
                if not failed:
                    logger.exception(
                        "UMBP pool %s: could not report device progress; other "
                        "pools will not see this rank's new blocks",
                        self.pool_id,
                    )
                failed = True
                if self._native_memory is not None:
                    self._stopping.wait(retry_delay)
                    retry_delay = min(retry_delay * 2, 1.0)
                else:
                    # Preserve IPC's existing behavior: the next completed
                    # forward supplies a new cumulative progress stamp.
                    pending_stamp = None

    def allocate(self, nbytes: int, device) -> Any:
        if self._device is not None:
            raise NotImplementedError(
                f"UMBP pool {self.pool_id}: the runner asked for a second paged pool"
            )
        self._device = device
        if self._native_memory is not None:
            return self._native_memory.allocate(nbytes, device)
        import torch

        return torch.zeros(nbytes, dtype=torch.uint8, device=device)

    def bind_transfer_layout(self, buf, transfer_tensors, num_blocks: int) -> None:
        if self.layout != "canonical":
            return super().bind_transfer_layout(buf, transfer_tensors, num_blocks)
        pages = transfer_tensors.pages if transfer_tensors is not None else ()
        if not pages or any(page.unit_spec is None for page in pages):
            raise ValueError(
                "canonical UMBP needs a PageUnitSpec for every PAGE region"
            )
        identities = []
        for page in pages:
            spec = page.unit_spec
            if getattr(page.region, "shard_world", 1) != 1:
                raise ValueError("canonical UMBP does not support sharded PAGE regions")
            identities.append(
                json.dumps(
                    [
                        spec.namespace,
                        spec.field,
                        spec.layer,
                        spec.dim,
                        spec.dtype,
                        page.head_major_runs,
                    ],
                    separators=(",", ":"),
                )
            )
        if len(set(identities)) != len(identities):
            raise ValueError("canonical UMBP PAGE identities must be unique")
        self.bind_layout(
            buf, [page.region for page in pages], num_blocks, identities=identities
        )

    def bind_layout(
        self, buf, block_regions: Sequence[Any], num_blocks: int, *, identities=None
    ) -> None:
        if self.layout == "canonical" and identities is None:
            raise ValueError("canonical UMBP requires the semantic PAGE layout")
        offset = split_point(num_blocks, self.ratio)
        slots = num_blocks - offset
        if slots <= 0 or not block_regions:
            return
        base = buf.data_ptr()
        layout = []
        for region in block_regions:
            if region.reverse_indexed:
                raise NotImplementedError("reverse-indexed PAGE regions")
            # UMBP's blocks of each region start at block `offset`.
            layout.append(
                (
                    region.base_addr - base + offset * region.unit_bytes,
                    region.unit_bytes,
                )
            )
        # Blocks are copied one region at a time, so a block's bytes must not
        # be reachable through two regions: copying it would then also write
        # part of a neighbouring block.
        ordered = sorted(layout)
        overlaps = [(a, b) for a, b in pairwise(ordered) if a[0] + slots * a[1] > b[0]]
        end = ordered[-1][0] + slots * ordered[-1][1]
        if overlaps or ordered[0][0] < 0 or end > buf.numel():
            raise NotImplementedError(
                f"UMBP pool {self.pool_id}: PAGE regions overlap or leave the "
                f"pool ({len(overlaps)} overlapping pairs, pool {buf.numel()} B, "
                f"last region ends at {end})"
            )
        if self._native_memory is not None:
            named = {"identities": identities} if identities is not None else {}
            self._native_memory.bind_layout(buf, slots, layout, **named)
        else:
            from atom.mono.runtime import hip_ipc

            device = (buf.device.index or 0) + self.device_offset
            allocation = hip_ipc.get_allocation_base(base)
            handle = hip_ipc.get_ipc_handle(allocation)
            self._client.attach(
                self.pool_id,
                self.group,
                device,
                buf.numel(),
                external_handle=handle,
                external_offset=base - allocation,
            )
            self._client.bind_layout(self.pool_id, slots, layout)
        self._mapped_base = base
        logger.info(
            "UMBP pool %s: adopted %d of %d blocks (ratio %.2f) of this process's "
            "%.2f GiB pool on %s",
            self.pool_id,
            slots,
            num_blocks,
            self.ratio,
            buf.numel() / (1 << 30),
            buf.device,
        )

    def close(self) -> None:
        if self._closed:
            return

        # Connector.close runs before ModelRunner drops KV tensors. Stop the
        # progress reporter for either transport before the optional UMBP
        # helper synchronizes and detaches. Its lifecycle error propagates.
        self._stopping.set()
        self._wake.set()
        if self._watcher is not None:
            # Keep IPC's bounded shutdown; FABRIC requires a drained reporter.
            # FABRIC Commit uses a one-second RPC deadline. Let an in-flight
            # call return before native close; a join timeout is not proof
            # that the reporter has stopped using KV.
            # The later GPU synchronization and Detach have their own waits.
            self._watcher.join(timeout=None if self._native_memory is not None else 1.0)
        if self._native_memory is not None:
            self._native_memory.close()
        elif self._mapped_base is not None:
            try:
                self._client.detach(self.pool_id)
            except Exception:  # noqa: BLE001 - the server may already be gone
                logger.debug("UMBP pool %s: detach on close failed", self.pool_id)
        self._closed = True
        self._mapped_base = None
        self._issued.clear()


def make_umbp_l1_pool(
    config,
    settings: UmbpPoolSettings,
    num_blocks: int,
    *,
    on_evict: Callable[[int], None] | None = None,
    on_remap: Callable[[int], None] | None = None,
) -> UmbpL1Pool:
    module, client = _connect(settings)
    pool = UmbpL1Pool(
        client,
        (module.OP_HOLD, module.OP_RELEASE, module.OP_PUBLISH),
        pool_id_for(config, settings),
        num_blocks,
        on_evict=on_evict,
        on_remap=on_remap,
        transport=settings.transport,
        parts=_pipeline_parts(config),
    )
    pool.shares_content = settings.fetch
    return pool


def make_umbp_pool_memory(
    config, settings: UmbpPoolSettings, rank: int = 0
) -> UmbpPoolMemory:
    if rank != 0:
        raise NotImplementedError(
            "the UMBP pool backs one runner per engine rank; tensor-parallel "
            "attention within a rank is not supported yet"
        )
    _, client = _connect(settings)
    pool_id = pool_id_for(config, settings, rank)
    group = share_group_for(config, settings)
    return UmbpPoolMemory(
        client,
        pool_id,
        group,
        settings.share_ratio,
        device_offset=settings.device_offset,
        transport=settings.transport,
        part=getattr(config.parallel_config, "pipeline_parallel_rank", 0),
        num_parts=_pipeline_parts(config),
        layout=settings.layout,
    )


def split_point(num_blocks: int, ratio: float) -> int:
    """The first block id UMBP manages: blocks below it are private."""
    managed = min(num_blocks, max(0, round(num_blocks * ratio)))
    return num_blocks - managed


class UmbpBlockPool(KVBlockPool):
    """Private `BlockPool` below `offset`, `UmbpL1Pool` from `offset` on.

    Always the pool the `umbp_pool` connector provides; at a share ratio of 1
    `offset` is 0 and every call goes to the UMBP part.

    `placement` "private": fresh content goes to the private part first, and
    content it is about to lose moves into the UMBP part. "shared": the UMBP
    part first, so other ranks see what was just computed, and content UMBP
    reclaims from this pool moves into the private part. "write_through": the
    private part first, and every block published there is also copied into a
    UMBP block; nothing is demoted or kept.
    """

    def __init__(
        self,
        private: BlockPool,
        umbp: UmbpL1Pool,
        offset: int,
        placement: str = "private",
    ):
        self.private = private
        self.umbp = umbp
        self.offset = offset
        self.shared_first = placement == "shared" and offset > 0
        self.write_through = placement == "write_through" and offset > 0
        self.blocks_written_through = 0
        if self.shared_first:
            umbp.on_reclaim = self._keep
        self.num_blocks = offset + umbp.num_blocks
        self.max_blocks = self.num_blocks
        # Private -> UMBP copies the batch being built has to run first.
        self._copies: list[tuple[int, int]] = []
        # Demoted UMBP slots whose copy is not yet in a taken batch, and
        # those whose batch was taken and awaits its postprocess.
        self._unissued: list[tuple[int, int, array.array, int]] = []
        self._issued: list[tuple[int, int, array.array, int]] = []
        # The same for UMBP blocks kept in private blocks (shared first).
        self._kept_unissued: list[tuple[int, int, array.array, int]] = []
        self._kept_issued: list[tuple[int, int, array.array, int]] = []
        self.blocks_kept = 0
        self._version = 0
        # Bumped by `clear_index`; a move recorded before it publishes nothing.
        self._clear_generation = 0
        self.blocks_demoted = 0
        self.demotions_dropped = 0
        self._logged_demoted = 0

    # --------------------------- routing helpers --------------------------- #
    def _is_umbp(self, block_id: int) -> bool:
        return block_id >= self.offset

    def holds(self, h: int) -> bool:
        """Whether content `h` is still in the pool, a demotion in flight
        included: losing a private copy then is a move, not an eviction."""
        if self.private.lookup(h) != -1 or self.umbp.lookup(h) != -1:
            return True
        return any(
            e[1] == h
            for moves in (
                self._unissued,
                self._issued,
                self._kept_unissued,
                self._kept_issued,
            )
            for e in moves
        )

    @property
    def shares_content(self) -> bool:
        return self.umbp.shares_content

    @property
    def async_fetch(self) -> bool:
        return self.umbp.async_fetch

    @property
    def read_by_other_pools(self) -> bool:
        # Asked of the pool, not of a block: a private block is this rank's
        # alone, but a prefix hit can run on into UMBP's part.
        return self.umbp.read_by_other_pools

    @property
    def owner_progress_stamp(self) -> int:
        return self.umbp.owner_progress_stamp

    # ------------------------------- counts -------------------------------- #
    @property
    def num_usable_blocks(self) -> int:
        return self.private.num_usable_blocks + self.umbp.num_usable_blocks

    @property
    def num_free(self) -> int:
        return self.private.num_free + self.umbp.num_free

    @property
    def num_used(self) -> int:
        return self.private.num_used + self.umbp.num_used

    @property
    def num_indexed(self) -> int:
        return self.private.num_indexed + self.umbp.num_indexed

    @property
    def num_reusable_free(self) -> int:
        return self.private.num_reusable_free + self.umbp.num_reusable_free

    @property
    def index_version(self) -> int:
        return self.private.index_version + self.umbp.index_version + self._version

    @property
    def blocks_evicted(self) -> int:
        return self.private.blocks_evicted + self.umbp.blocks_evicted

    @property
    def blocks_retired(self) -> int:
        return self.private.blocks_retired + self.umbp.blocks_retired

    def has_free(self, n: int) -> bool:
        return self.num_free >= n

    def is_used(self, block_id: int) -> bool:
        if self._is_umbp(block_id):
            return self.umbp.is_used(block_id - self.offset)
        return self.private.is_used(block_id)

    def block(self, block_id: int) -> Block:
        if self._is_umbp(block_id):
            return self.umbp.block(block_id - self.offset)
        return self.private.block(block_id)

    def eviction_stats(self) -> dict[str, int]:
        """The whole pool's figures under the names every pool reports (the
        stats lines read them), then each part's under a prefix."""
        private = self.private.eviction_stats()
        umbp = self.umbp.eviction_stats()
        stats = {
            k: private.get(k, 0) + umbp.get(k, 0)
            for k in (
                "blocks_evicted",
                "blocks_retired",
                "blocks_total",
                "blocks_used",
                "blocks_free",
                "blocks_free_reusable",
                "blocks_indexed",
            )
        }
        stats.update({f"private_{k}": v for k, v in private.items()})
        stats.update({f"umbp_{k}": v for k, v in umbp.items()})
        stats["blocks_fetched"] = umbp.get("blocks_fetched", 0)
        stats["blocks_demoted"] = self.blocks_demoted
        stats["blocks_kept"] = self.blocks_kept
        stats["blocks_written_through"] = self.blocks_written_through
        stats["demotions_dropped"] = self.demotions_dropped
        return stats

    # ------------------------------- index --------------------------------- #
    def lookup(self, h: int) -> int:
        # The private copy first: it is the hot one, and it is not shared.
        block_id = self.private.lookup(h)
        if block_id != -1:
            return block_id
        block_id = self.umbp.lookup(h)
        return block_id + self.offset if block_id != -1 else -1

    @property
    def index_get(self):
        get_private = self.private.index_get
        get_umbp = self.umbp.index_get
        offset = self.offset

        def get(h):
            block_id = get_private(h)
            if block_id is not None:
                return block_id
            block_id = get_umbp(h)
            return None if block_id is None else block_id + offset

        return get

    def count_used(self, block_ids: list[int], n: int) -> int:
        # Asked on every admission probe, for a whole prefix hit: each part
        # counts its own ids as a set, not block by block through `is_used`.
        offset = self.offset
        if not offset:
            return self.umbp.count_used(block_ids, n)
        head = block_ids[:n]
        return self.private.count_used(
            [b for b in head if b < offset], n
        ) + self.umbp.count_used([b - offset for b in head if b >= offset], n)

    def publish(self, block_id: int, h: int, token_ids: array.array) -> None:
        if self._is_umbp(block_id):
            self.umbp.publish(block_id - self.offset, h, token_ids)
        else:
            self.private.publish(block_id, h, token_ids)
            if self.write_through:
                self._write_through(block_id, h, token_ids)

    def _write_through(self, block_id: int, h: int, token_ids: array.array) -> None:
        """Copy private block `block_id` (content `h`) into a UMBP block."""
        if self.umbp.lookup(h) != -1 or any(e[1] == h for e in self._unissued):
            return
        slot = self._take_umbp_slot()
        if slot is None:
            return
        self._copies.append((block_id, slot + self.offset))
        self._unissued.append(
            (slot, h, array.array("i", token_ids), self._clear_generation)
        )
        self.blocks_written_through += 1

    def clear_index(self) -> None:
        self.private.clear_index()
        self.umbp.clear_index()
        self._version += 1
        self._clear_generation += 1

    # ---------------------------- allocation ------------------------------- #
    def prepare(self, count: int) -> None:
        if self.shared_first:
            self.umbp.prepare(count)
            return
        # Private blocks need no preparing; ask the UMBP part only for what
        # the private part cannot cover.
        short = count - self.private.num_free
        if short > 0:
            self.umbp.prepare(short)

    def pop(self) -> int:
        if self.shared_first:
            try:
                return self.umbp.pop() + self.offset
            except AssertionError:  # every UMBP block is held
                pass
        if self.private.num_free:
            return self.private.pop()
        return self.umbp.pop() + self.offset

    def allocate(self, block_id: int) -> Block:
        if self._is_umbp(block_id):
            return self.umbp.allocate(block_id - self.offset)
        block = self.private.block(block_id)
        if (
            not self.shared_first
            and not self.write_through
            and block.hash != -1
            and self.private.lookup(block.hash) == block_id
        ):
            self._demote(block_id, block.hash, block.token_ids)
        return self.private.allocate(block_id)

    def _demote(self, block_id: int, h: int, token_ids: array.array) -> None:
        """Keep the content `block_id` is about to lose in a UMBP block."""
        if self.umbp.lookup(h) != -1:
            return  # already in the UMBP part
        slot = self._take_umbp_slot()
        if slot is None:
            return
        self._copies.append((block_id, slot + self.offset))
        self._unissued.append(
            (slot, h, array.array("i", token_ids), self._clear_generation)
        )
        self.blocks_demoted += 1

    def _take_umbp_slot(self) -> int | None:
        """A UMBP block, taken, for a copy out of the private part; None (a
        dropped copy, counted) when UMBP grants none. It can grant fewer blocks
        than asked even with some free: one that stays pinned past its wait is
        not handed out, and `pop` then has nothing to give."""
        try:
            slot = self.umbp.pop()
        except AssertionError:
            self.demotions_dropped += 1
            return None
        self.umbp.allocate(slot)
        return slot

    def _keep(self, slot: int, h: int, token_ids: array.array) -> None:
        """UMBP is reclaiming UMBP block `slot`: keep its content `h` in a
        private block, for this rank alone (shared first)."""
        if self.private.lookup(h) != -1 or not self.private.num_free:
            return
        block_id = self.private.pop()
        self.private.allocate(block_id)
        self._copies.append((slot + self.offset, block_id))
        self._kept_unissued.append(
            (block_id, h, array.array("i", token_ids), self._clear_generation)
        )
        self.blocks_kept += 1

    def take_block_copies(self) -> tuple[tuple[int, int], ...]:
        """The copies the batch being built runs before its forward."""
        copies = tuple(self._copies)
        self._copies.clear()
        self._issued.extend(self._unissued)
        self._unissued.clear()
        self._kept_issued.extend(self._kept_unissued)
        self._kept_unissued.clear()
        return copies

    def settle(self) -> None:
        """Publish moved blocks whose copy has been issued (postprocess)."""
        if not self._issued and not self._kept_issued:
            return
        # A move recorded before a clear carries content from before it.
        for slot, h, token_ids, generation in self._issued:
            current = generation == self._clear_generation
            # A demoted block: unless it was computed again meanwhile. A
            # written-through one: its private copy stays, so only UMBP's
            # part decides.
            if (
                current
                and self.umbp.lookup(h) == -1
                and (self.write_through or self.private.lookup(h) == -1)
            ):
                self.umbp.publish(slot, h, token_ids)
            self.umbp.free(slot)
        self._issued.clear()
        for block_id, h, token_ids, generation in self._kept_issued:
            current = generation == self._clear_generation
            if current and self.lookup(h) == -1:
                self.private.publish(block_id, h, token_ids)
            self.private.free(block_id)
        self._kept_issued.clear()
        self._version += 1
        moved = self.blocks_demoted + self.blocks_kept + self.blocks_written_through
        if moved // 1024 != self._logged_demoted // 1024:
            self._logged_demoted = moved
            logger.info(
                "KV pool: %d blocks demoted into the UMBP part, %d dropped "
                "(UMBP part full of held blocks), %d kept in the private part, "
                "%d written through",
                self.blocks_demoted,
                self.demotions_dropped,
                self.blocks_kept,
                self.blocks_written_through,
            )

    def claim(self, block_id: int) -> Block:
        if self._is_umbp(block_id):
            return self.umbp.claim(block_id - self.offset)
        return self.private.claim(block_id)

    def claim_many(self, block_ids: Iterable[int]) -> None:
        for block_id in block_ids:
            self.claim(block_id)

    def free(self, block_id: int) -> None:
        if self._is_umbp(block_id):
            self.umbp.free(block_id - self.offset)
        else:
            self.private.free(block_id)

    # ------------------------------ raw units ------------------------------ #
    # PAGE checkpoints stay in the private part; the UMBP part holds only
    # blocks a prefix hit can reuse.
    def reserve_units(self, count: int, owner: Hashable) -> list[int] | None:
        return self.private.reserve_units(count, owner)

    def release_units(self, unit_ids: Iterable[int], owner: Hashable) -> None:
        self.private.release_units(unit_ids, owner)

    def rekey_units(
        self, unit_ids: Iterable[int], old_owner: Hashable, new_owner: Hashable
    ) -> None:
        self.private.rekey_units(unit_ids, old_owner, new_owner)

    # ------------------------------ resizing ------------------------------- #
    def extend(self, count: int) -> int:
        return 0

    def retire_top(self):
        return None

    # ------------------------------- sharing ------------------------------- #
    def fetch(
        self, hashes: Sequence[int], tokens_of: Callable[[int], array.array]
    ) -> int:
        return self.umbp.fetch(hashes, tokens_of)

    def fetch_async(self, owner: Hashable, hashes, tokens_of) -> bool:
        return self.umbp.fetch_async(owner, hashes, tokens_of)

    def fetch_pending(self, owner: Hashable) -> bool:
        return self.umbp.fetch_pending(owner)

    def wait_fetch(self, owner: Hashable, timeout_s: float) -> bool:
        return self.umbp.wait_fetch(owner, timeout_s)

    def poll_fetches(self, new_pass: bool = True) -> None:
        self.umbp.poll_fetches(new_pass)

    def flush(self) -> None:
        self.umbp.flush()

    def close(self) -> None:
        self.umbp.close()


def make_umbp_block_pool(
    config,
    settings: UmbpPoolSettings,
    num_blocks: int,
    *,
    on_evict: Callable[[int], None] | None = None,
    on_remap: Callable[[int], None] | None = None,
    cache_policy: str = "lru",
    protected_ratio: float = 0.5,
    reserve_null_block: bool = False,
) -> UmbpBlockPool:
    ratio = settings.share_ratio
    if cache_policy.strip().lower() != "lru":
        logger.warning(
            "prefix cache policy %s applies to the private blocks only: "
            "UMBP evicts its part least recently released first",
            cache_policy,
        )
    offset = split_point(num_blocks, ratio)
    if reserve_null_block and offset == 0:
        raise ValueError(
            "paged state checkpoints reserve block 0, which a share ratio of 1 "
            "gives to UMBP: use a share ratio below 1 or turn the checkpoints off"
        )
    pool: UmbpBlockPool | None = None

    # A hash leaves the pool only when neither part still holds it: a
    # demotion moves content, it does not evict it.
    def evicted(h: int) -> None:
        if on_evict is not None and (pool is None or not pool.holds(h)):
            on_evict(h)

    private = BlockPool(
        offset,
        on_evict=evicted,
        cache_policy=cache_policy,
        protected_ratio=protected_ratio,
        on_remap=on_remap,
        reserve_null_block=reserve_null_block,
    )
    umbp = make_umbp_l1_pool(
        config,
        settings,
        num_blocks - offset,
        on_evict=evicted,
        on_remap=on_remap,
    )
    pool = UmbpBlockPool(private, umbp, offset, settings.placement)
    logger.info(
        "KV pool: %d private blocks, %d managed by UMBP (share ratio %.2f, "
        "%s first)",
        offset,
        num_blocks - offset,
        ratio,
        settings.placement,
    )
    return pool
