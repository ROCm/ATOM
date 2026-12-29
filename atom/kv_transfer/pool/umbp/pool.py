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

Under pipeline parallelism every stage reports for its own part, and a slot is
readable or fillable once the slowest part has caught up. The head stamps what
it decided for the batch it is building, while a downstream stage may still be
some batches behind it. Raw PAGE units (state checkpoint images, below) are
written and read by copies those batches carry, so with them the reports are
capped (`fences_pipeline_progress`): a stage never reports past the stamp the
head flushed with the newest batch that stage has issued
(`ScheduledBatch.pool_progress_stamp`, `UmbpPoolMemory.writes_issued`). What
the head decided in pass P touches units of batches up to P, so it takes effect
outside only once every stage has issued batch P, however deep the pipeline.

Under paged state checkpoints (a DSpark draft window kept as per-request
state) the checkpoint images live in raw PAGE units, and at a share ratio of 1
in UMBP's part: blocks UMBP granted, held and never published as KV
(`reserve_units`). Block 0 is then the null page a zero-padded block table
reads, held for good and never granted (`null_slot`). An image that leaves HBM
may stay: its units published under keys of their own and released
(`spill_units`), never in the KV index and never reported to the KV
callbacks, then claimed back while cached here (`claim_image_units`) or copied
into fresh units with a prefix's copy (`fetch_async`'s `image`), as
`pool_state_images.PoolStateImages` decides.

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
from collections import Counter, OrderedDict, deque
from collections.abc import Callable, Hashable, Iterable, Sequence
from itertools import groupby, islice, pairwise
from typing import Any

from atom.kv_transfer.pool.umbp.settings import UmbpPoolSettings
from atom.model_engine.block_pool import BlockPool
from atom.model_engine.kv_block import Block
from atom.model_engine.kv_block_pool import KVBlockPool, KVPoolMemory
from atom.utils import envs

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
        # The split `get_pp_indices` uses: VLLM_PP_LAYER_PARTITION, else the
        # one ATOM_PP_LAYER_PARTITION resolved (kv_balanced 32,28 and the even
        # 30,30 put other layers in a part's block), else the even one (None).
        partition = os.getenv("VLLM_PP_LAYER_PARTITION")
        resolved = getattr(config, "pp_layer_partition", None)
        if partition is None and resolved:
            partition = ",".join(str(int(n)) for n in resolved)
        facts["pipeline_partition"] = partition
    digest = hashlib.sha1(json.dumps(facts, sort_keys=True).encode()).hexdigest()
    if settings.transport == "fabric":
        return f"{settings.group}:atom-{digest[:16]}"
    return f"atom-{digest[:16]}"


def _key(h: int) -> bytes:
    return h.to_bytes(_KEY_BYTES, "little")


def _hash(key: bytes) -> int:
    return int.from_bytes(key, "little")


class _Ask:
    """An ask of other pools in flight on the ask executor
    (ATOM_POOL_ASK_ASYNC): the chain asked for, the blocks its grant may take
    (`reserved`), the clear generation it was asked under, and the blocks
    changed here since (`touched`: block id -> hash it was indexed under
    first, -1 for none)."""

    __slots__ = (
        "abandoned",
        "candidates",
        "future",
        "generation",
        "hashes",
        "image",
        "keys",
        "reserved",
        "submit_seconds",
        "tokens_of",
        "touched",
    )

    def __init__(
        self,
        *,
        keys,
        hashes,
        tokens_of,
        reserved,
        generation,
        touched,
        image=None,
        candidates=(),
    ):
        self.keys = keys
        self.hashes = hashes
        self.tokens_of = tokens_of
        self.reserved = reserved
        self.generation = generation
        self.touched = touched
        # The images the copy may bring along (`fetch_async`'s `image`) and
        # their candidates as this pool saw them when asked; None and none.
        self.image = image
        self.candidates = candidates
        self.future = None
        self.abandoned = False
        self.submit_seconds = 0.0


class _ImageCandidate:
    """One image a copy may bring along (`fetch_async`'s `image`): `blocks`
    of the asked chain its boundary needs, its prefix hash, its unit keys in
    unit order, the pieces cached here, claimed when it was asked so the
    grant cannot evict them (`claimed`, piece -> slot), and those to copy in
    (`missing`, (piece, key) pairs)."""

    __slots__ = ("blocks", "claimed", "keys", "missing", "prefix_hash")

    def __init__(self, blocks: int, prefix_hash: int, keys) -> None:
        self.blocks = blocks
        self.prefix_hash = prefix_hash
        self.keys = list(keys)
        self.claimed: dict[int, int] = {}
        self.missing = list(enumerate(self.keys))


class _ImageLeg:
    """The image a copy brings along: the image ask it answers, the candidate
    chosen, the KV blocks of the copy ahead of it and the pieces claimed here
    (piece -> slot). Its fetched units follow the KV blocks in the copy's
    destinations, in `candidate.missing` order."""

    __slots__ = ("ask", "candidate", "claimed", "kv_blocks")

    def __init__(self, ask, candidate: _ImageCandidate, kv_blocks: int) -> None:
        self.ask = ask
        self.candidate = candidate
        self.kv_blocks = kv_blocks
        self.claimed: dict[int, int] = {}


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

    # See `on_async_done`.
    _async_done = None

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
        null_slot: bool = False,
        raw_units: bool = False,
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
        # ATOM_KV_BLOCK_RUNS: runs of blocks in one pass, and how a grant's
        # evictions are then reported (`report_eviction_runs`).
        self.block_runs = envs.ATOM_KV_BLOCK_RUNS
        self._eviction_reporter: (
            Callable[[], Callable[[list[int]], None] | None] | None
        ) = None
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
        # Refills whose evictions went in one pass, and block by block, with
        # ATOM_KV_BLOCK_RUNS=1.
        self.evict_runs = 0
        self.evict_runs_by_block = 0
        self.blocks_retired = 0
        self.blocks_fetched = 0
        self.bytes_fetched = 0
        self.fetch_seconds = 0.0
        # `fetch_async` asks that failed (the index probe's RPC), each a miss.
        self.probe_failures = 0
        # owner -> (future, block ids, hashes, tokens_of, start, generation,
        # issued pass, asking duration) of a copy into held blocks (`fetch_async`).
        self._fetches: dict = {}
        # Scheduling passes so far (`poll_fetches(new_pass=True)`), which a
        # copy is stamped with when it starts: how many passes later it was
        # indexed is what the hand-off cost, the copy itself being milliseconds.
        self._pass = 0
        self.fetches_indexed = 0
        self.fetches_indexed_same_pass = 0
        # What `fetch_async` cost its caller's thread, over every ask: how many
        # there were and how many of them copied nothing, the time asking what
        # other pools hold and the time getting blocks to copy into, and the
        # whole time of the asks that copied nothing.
        self.copy_asks = 0
        self.copy_asks_empty = 0
        self.ask_probe_seconds = 0.0
        self.ask_grant_seconds = 0.0
        self.ask_empty_seconds = 0.0
        self._executor = None
        # Bumped by `clear_index`: a copy started before a clear (a weight
        # update, a cache reset) must not be indexed after it.
        self._clear_generation = 0
        # ATOM_POOL_COPY_TAIL_FIRST: landed blocks are released tail first, so
        # the head of the copied prefix is the most recently used.
        self._tail_first = envs.ATOM_POOL_COPY_TAIL_FIRST
        # ATOM_POOL_COPY_KEEP_LANDED_S: owner -> (block ids, deadline) of a
        # copy that landed and is still held for the request it was made for.
        self._keep_landed_s = envs.ATOM_POOL_COPY_KEEP_LANDED_S
        if envs.ATOM_POOL_RESERVE_PASSES > 0:
            self._keep_landed_s = 0.0  # held for a reservation, or not at all
        self._landed: dict = {}
        self.landed_expired = 0
        # ATOM_POOL_RESERVE_PASSES: owner -> blocks held for it, with no
        # deadline (`reserve_for`), and the owners a copy failed (`came_short`).
        self._reserved_for: dict[Hashable, list[int]] = {}
        self._short: set[Hashable] = set()
        # ATOM_POOL_ASK_ASYNC: owner -> `_Ask` whose probe and grant run on
        # the ask executor (`_ask_job`); `advance_asks` commits each answer.
        self._ask_async = envs.ATOM_POOL_ASK_ASYNC
        # ATOM_POOL_ASK_PROBE_ONLY: only the probe runs there, the grant on
        # this thread when the answer is committed (`_commit_probe`).
        self._probe_only = self._ask_async and envs.ATOM_POOL_ASK_PROBE_ONLY
        self._asks: dict = {}
        self._ask_executor = None
        # Blocks the grants of those asks may take: UMBP may have handed them
        # out already, so they are not free here until the answer is in.
        self._reserving = 0
        self.asks_abandoned = 0
        # owner -> (blocks its committed ask copied into, of them the units of
        # the image it brings along) (`fetch_size`, `fetch_image_units`), until
        # `release_landed`.
        self._given: dict = {}
        # The probe and grant time of those asks, on the ask threads.
        self.offthread_probe_seconds = 0.0
        self.offthread_grant_seconds = 0.0
        # Raw PAGE units (`reserve_units`): block id -> (owner, piece). Only
        # with `raw_units`, which also caps the stages' progress reports under
        # PP (`fences_pipeline_progress`, the module doc).
        self._raw_units = bool(raw_units)
        self._raw_unit_owner: dict[int, tuple[Hashable, int]] = {}
        self.fences_pipeline_progress = self._raw_units and parts > 1
        # Release times of the free blocks whose content is still indexed, in
        # release order, for the checkpoint store to weigh against its images
        # (`next_reusable_release`). Kept once the store asks for them
        # (`stamp_release`), as `BlockPool` keeps them.
        self.stamp_release = False
        self._released: OrderedDict[int, float] = OrderedDict()
        # Checkpoint images kept in this pool's slots under keys of their own
        # (`spill_units`), with raw units: slot -> image unit key, and back.
        # Never in the KV index and never reported to the KV callbacks; UMBP
        # evicts them like any cached slot, which `_forget` mirrors.
        self.carries_unit_images = self._raw_units
        self._image_units: dict[int, int] = {}
        self._image_index: dict[int, int] = {}
        self.image_units_spilled = 0
        self.image_units_claimed = 0
        self.image_units_evicted = 0
        # What copies brought in for images (`fetch_async`'s image leg),
        # landed whole or not: units, not KV blocks, so not among
        # `blocks_fetched` and `bytes_fetched`.
        self.image_units_fetched = 0
        self.image_bytes_fetched = 0
        # Block 0 as the null page a zero-padded block table reads, when paged
        # state checkpoints reserve it and this part has every block (a share
        # ratio of 1). Held from here on and never granted, so neither a raw
        # checkpoint image nor any pool's content lands in it; `clear` leaves a
        # held slot held.
        self._null_slot = bool(null_slot)
        if self._null_slot:
            self._defer(self._op_hold, 0)
            self.flush()
            logger.info(
                "UMBP pool %s: block 0 held as the null page of zero-padded "
                "block tables (paged state checkpoints)",
                pool_id,
            )

    # ------------------------------- counts -------------------------------- #
    @property
    def num_usable_blocks(self) -> int:
        # UMBP's part reserves no block but the null page.
        return self.num_blocks - self._null_slot

    @property
    def num_free(self) -> int:
        return max(
            0, self.num_blocks - self._null_slot - len(self._used) - self._reserving
        )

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
        stats = {
            "blocks_evicted": self.blocks_evicted,
            "blocks_retired": self.blocks_retired,
            "blocks_total": self.num_usable_blocks,
            "blocks_used": self.num_used,
            "blocks_free": self.num_free,
            "blocks_free_reusable": self.num_reusable_free,
            "blocks_indexed": self.num_indexed,
            "blocks_fetched": self.blocks_fetched,
        }
        if self.block_runs:
            stats["evict_runs"] = self.evict_runs
            stats["evict_runs_by_block"] = self.evict_runs_by_block
        if self.carries_unit_images:
            stats["image_units_cached"] = len(self._image_units)
            stats["image_units_spilled"] = self.image_units_spilled
            stats["image_units_claimed"] = self.image_units_claimed
            stats["image_units_fetched"] = self.image_units_fetched
            stats["image_units_evicted"] = self.image_units_evicted
        return stats

    def copy_ask_stats(self) -> dict[str, float]:
        stats = {
            "asks": self.copy_asks,
            "asks_empty": self.copy_asks_empty,
            "probe_seconds": self.ask_probe_seconds,
            "grant_seconds": self.ask_grant_seconds,
            "empty_seconds": self.ask_empty_seconds,
        }
        if self._ask_async:
            stats["offthread_probe_seconds"] = self.offthread_probe_seconds
            stats["offthread_grant_seconds"] = self.offthread_grant_seconds
        return stats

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

    def _indexed_hash(self, block_id: int) -> int:
        """The hash `block_id` is indexed under here, or -1."""
        return self.blocks[block_id].hash if self._indexed(block_id) else -1

    def _content_hash(self, block_id: int) -> int:
        """The key `block_id`'s content is known by here: the hash it is
        indexed under, or the image unit key it holds, or -1."""
        image = self._image_units.get(block_id)
        return image if image is not None else self._indexed_hash(block_id)

    def _note_touch(self, block_id: int) -> None:
        """A change to `block_id` that the grants of the asks in flight did not
        see (ATOM_POOL_ASK_ASYNC): recorded for each, with what the block was
        indexed under before it, for `_commit_ask`."""
        if self._probe_only:
            return  # no grant is out while an ask is
        h = self._content_hash(block_id)
        for ask in self._asks.values():
            ask.touched.setdefault(block_id, h)

    def publish(self, block_id: int, h: int, token_ids: array.array) -> None:
        if self._null_slot and not block_id:
            raise AssertionError("the null page (block 0) is never published")
        if block_id in self._reservation_for or block_id in self._fetch_destinations:
            raise RuntimeError(f"UMBP: publishing unfenced reserved slot {block_id}")
        if self._asks:
            self._note_touch(block_id)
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
        if prev is not None and self._asks:
            self._note_touch(prev)  # no longer indexed here
        index[h] = block_id
        if prev is not None:
            # The older copy stops being reachable; UMBP frees it likewise.
            if prev not in self._used:
                self._cached_free -= 1
                self._released.pop(prev, None)
            self.index_version += 1
            if self._on_remap is not None:
                self._on_remap(h)
        self._published_hashes[block_id] = h
        self._defer(self._op_publish, block_id, _key(h))

    def publish_received(self, block_ids, hashes, token_ids, start, block_size) -> int:
        if (
            (self._asks and not self._probe_only)
            or self._reservation_for
            or self._fetch_destinations
        ):
            return super().publish_received(
                block_ids, hashes, token_ids, start, block_size
            )
        assert isinstance(token_ids, array.array)  # `Block.update`
        blocks, index = self.blocks, self._hash_to_block_id
        published = self._published_hashes
        for i, (block_id, h) in enumerate(zip(block_ids, hashes, strict=True)):
            tokens = token_ids[start : start + block_size]
            start += block_size
            block = blocks[block_id]
            indexed = index.get(h)
            if indexed is not None:
                if blocks[indexed].token_ids != tokens:
                    return i
                block.hash = h
                block.token_ids = tokens
                block.received = False
            elif block.hash != -1 or not block_id or block_id in published:
                # It names something already, or is the null page.
                self.publish(block_id, h, tokens)
                block.received = True
            else:
                block.hash = h
                block.token_ids = tokens
                block.received = True
                index[h] = block_id
                published[block_id] = h
                self._op_kinds.append(self._op_publish)
                self._op_slots.append(block_id)
                self._op_keys.append(_key(h))
        return -1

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
        self._released.clear()
        # UMBP's clear unindexes every slot, held ones too.
        self._image_units.clear()
        self._image_index.clear()

    def _forget(self, block_id: int) -> int:
        """UMBP handed out free block `block_id`: drop what it held.

        Returns the hash whose content that destroyed, or -1.
        """
        image = self._image_units.pop(block_id, None)
        if image is not None:
            # An image unit (`spill_units`): no KV left the index.
            del self._image_index[image]
            self.image_units_evicted += 1
            return image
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
            self._released.pop(block_id, None)
            if self._on_evict is not None:
                self._on_evict(gone)
        block.hash = -1
        block.token_ids = array.array("i")
        self._published_hashes.pop(block_id, None)
        return gone

    def _forget_all(self, block_ids: Sequence[int]) -> list[int]:
        """`_forget` of every block one UMBP call took, in this order; the
        hashes and image unit keys that call destroyed.

        Named before any is forgotten: the eviction callback of a boundary
        block spills its image (`spill_units`), which takes over the keys of an
        older copy, whose units this same call may have taken too. By then
        those say nothing here, though UMBP evicted them under their keys.
        """
        gone = [h for h in map(self._content_hash, block_ids) if h != -1]
        for block_id in block_ids:
            self._forget(block_id)
        return gone

    def report_eviction_runs(self, reporter) -> None:
        self._eviction_reporter = reporter

    def _forget_run(self, slots: list[int]) -> list[int]:
        """`_forget_all`, in one pass with one report where it is KV alone and
        nobody has to see a block before it goes."""
        report = self._eviction_reporter and self._eviction_reporter()
        if report is None or self._image_units or self.on_reclaim is not None:
            self.evict_runs_by_block += 1
            return self._forget_all(slots)
        self.evict_runs += 1
        blocks, index = self.blocks, self._hash_to_block_id
        published, released = self._published_hashes, self._released
        gone: list[int] = []
        for block_id in slots:
            block = blocks[block_id]
            h = block.hash
            if h != -1:
                if index.get(h) == block_id:
                    del index[h]
                    released.pop(block_id, None)
                    gone.append(h)
                block.hash = -1
            if block.token_ids:
                block.token_ids = array.array("i")
            published.pop(block_id, None)
        if gone:
            self.index_version += len(gone)
            self.blocks_evicted += len(gone)
            self._cached_free -= len(gone)
            report(gone)
        return gone

    def _check_evicted(self, mine: list[int], theirs: list[bytes]) -> None:
        # UMBP reports in the order it granted the slots: compare as they come,
        # and sort only what differs.
        if self.block_runs and [_key(h) for h in mine] == theirs:
            return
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
        forget = self._forget_run if self.block_runs else self._forget_all
        self._check_evicted(forget(slots), evicted)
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

    def take_prepared(self, count: int) -> list[int]:
        # A stashed block is free and holds nothing, so with one in hand the
        # caller's `_ensure_page_units(1)` before each `pop` finds a vacant
        # unit and spends no checkpoint. Not while asks in flight may take
        # blocks that count as free here (`num_free`).
        if self._reserving:
            return []
        stash, blocks = self._stash, self.blocks
        # Checked before any leaves the stash: a failed check changes nothing.
        ids = list(islice(stash, count))
        assert not any(blocks[block_id].ref_count for block_id in ids)
        for block_id in ids:
            stash.popleft()
            blocks[block_id].reset()
        self._used.update(ids)
        return ids

    def claim(self, block_id: int) -> Block:
        if self._asks:
            self._note_touch(block_id)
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
            self._released.pop(block_id, None)
        self._defer(self._op_hold, block_id)
        return block

    def claim_many(self, block_ids: Iterable[int]) -> None:
        """`claim` of each, in one loop: an admission claims every cached block
        of its prefix (thousands) between two forwards."""
        if self._asks and not self._probe_only:
            for block_id in block_ids:
                self.claim(block_id)
            return
        blocks, used, index = self.blocks, self._used, self._hash_to_block_id
        granted, stash, released = self._granted, self._stash_view(), self._released
        kind, kinds, slots = self._op_hold, self._op_kinds, self._op_slots
        for block_id in block_ids:
            block = blocks[block_id]
            if block_id in used:
                block.ref_count += 1
                continue
            assert block.ref_count == 0
            assert block_id not in granted and block_id not in stash
            block.ref_count = 1
            used.add(block_id)
            h = block.hash
            if h != -1 and index.get(h) == block_id:
                self._cached_free -= 1
                released.pop(block_id, None)
            kinds.append(kind)
            slots.append(block_id)

    def _stash_view(self):
        """The stash for membership tests: it is a deque, scanned per test."""
        return frozenset(self._stash)

    def free_many(self, block_ids: Iterable[int]) -> None:
        """`free` of each, in this order, in one loop."""
        if self._asks and not self._probe_only:
            for block_id in block_ids:
                self.free(block_id)
            return
        blocks, used, index = self.blocks, self._used, self._hash_to_block_id
        raw, landing, released = (
            self._raw_unit_owner,
            self._fetch_destinations,
            self._released,
        )
        kind, kinds, slots = self._op_release, self._op_kinds, self._op_slots
        stamp = self.stamp_release
        for block_id in block_ids:
            if block_id in raw or block_id in landing:
                self.free(block_id)  # raises
                continue
            block = blocks[block_id]
            block.ref_count -= 1
            if block.ref_count:
                continue
            used.remove(block_id)
            h = block.hash
            if h != -1 and index.get(h) == block_id:
                self._cached_free += 1
                if stamp:
                    released.pop(block_id, None)
                    released[block_id] = time.monotonic()
            kinds.append(kind)
            slots.append(block_id)

    def free(self, block_id: int) -> None:
        if block_id in self._raw_unit_owner:
            raise AssertionError(
                f"block {block_id} is a reserved raw unit; use release_units"
            )
        if block_id in self._fetch_destinations:
            raise RuntimeError(f"UMBP: fetch still owns destination slot {block_id}")
        if self._asks:
            self._note_touch(block_id)
        block = self.blocks[block_id]
        block.ref_count -= 1
        if block.ref_count:
            return
        self._used.remove(block_id)
        if self._indexed(block_id):
            self._cached_free += 1
            if self.stamp_release:
                self._released.pop(block_id, None)
                self._released[block_id] = time.monotonic()
        self._defer(self._op_release, block_id)

    def next_reusable_release(self) -> float | None:
        """Release time of the cached block a grant would evict next, or None.

        UMBP evicts its cached slots least recently released first, and every
        release it applies is one this view made, in this order, so the front
        of `_released` is what the next grant past the vacant slots destroys.
        An approximation where UMBP keeps the last copy of shared content
        longer (`UMBP_L1_KEEP_COPIES`): there a block other pools also hold may
        go before an older one only this pool holds.
        """
        for block_id, released in self._released.items():
            if block_id not in self._used and self._indexed(block_id):
                return released
        return None

    # ------------------------------ raw units ------------------------------ #
    # A paged state checkpoint's image (`PageUnitCheckpointStore`) lives in
    # raw PAGE units: blocks UMBP granted and this pool holds, never published
    # as KV, so no index names them and no other pool reads them. Released,
    # an unpublished unit is vacant at UMBP again. Only with `raw_units`, which
    # also turns the pipeline progress fence on.

    def _check_raw_units(self) -> None:
        if not self._raw_units:
            raise NotImplementedError(
                f"UMBP pool {self.pool_id} was built without raw PAGE units"
            )

    def reserve_units(self, count: int, owner: Hashable) -> list[int] | None:
        """`count` raw units for `owner`, or None when this part cannot give
        them: fewer free here, or UMBP grants fewer (a slot pinned past its
        wait), in which case what it granted stays granted for the next
        allocation and nothing is taken."""
        self._check_raw_units()
        if count < 0:
            raise ValueError(f"unit count must be non-negative, got {count}")
        if owner is None:
            raise ValueError("a raw-unit reservation needs an owner")
        if not self.has_free(count):
            return None
        self.prepare(count)
        if len(self._stash) < count:
            return None
        unit_ids: list[int] = []
        for piece_index in range(count):
            block_id = self.pop()
            # Held at UMBP since it granted it; nothing to tell it.
            self.allocate(block_id)
            self._raw_unit_owner[block_id] = (owner, piece_index)
            unit_ids.append(block_id)
        if self._reservation_for:
            # A raw unit is written as soon as it is handed out (a draft window
            # checkpoint image, a state transfer): wait for what UMBP is still
            # saving there first, as a prefill chunk does (ATOM_UMBP_RESERVE).
            self._fence(unit_ids, "compute")
        return unit_ids

    def _check_unit_owner(self, ids: list[int], owner: Hashable, verb: str) -> None:
        if len(ids) != len(set(ids)):
            raise ValueError(f"a raw-unit {verb} contains duplicate ids")
        for piece_index, block_id in enumerate(ids):
            actual = self._raw_unit_owner.get(block_id)
            expected = (owner, piece_index)
            if actual != expected:
                raise AssertionError(
                    f"raw unit {block_id} belongs to {actual!r}, not {expected!r}"
                )

    def release_units(self, unit_ids: Iterable[int], owner: Hashable) -> None:
        """Give a whole reservation back: vacant at UMBP again."""
        ids = list(unit_ids)
        self._check_unit_owner(ids, owner, "release")
        for block_id in ids:
            del self._raw_unit_owner[block_id]
            self.free(block_id)

    def rekey_units(
        self, unit_ids: Iterable[int], old_owner: Hashable, new_owner: Hashable
    ) -> None:
        """Hand a reservation to another owner without releasing it."""
        ids = list(unit_ids)
        if old_owner is None or new_owner is None:
            raise ValueError("raw-unit ownership transfer needs both owners")
        self._check_unit_owner(ids, old_owner, "ownership transfer")
        for piece_index, block_id in enumerate(ids):
            self._raw_unit_owner[block_id] = (new_owner, piece_index)

    # ---------------------------- image units ------------------------------ #
    # A checkpoint image that leaves HBM may stay in the pool: its raw units
    # published under keys of their own (`state_offload.pool_image_unit_hashes`)
    # and released, cached like any slot UMBP may evict or write to its store.
    # Claimed back whole while they are still here, or copied into fresh
    # units from wherever they went (`fetch_async`'s image leg).

    def spill_units(
        self, unit_ids: Iterable[int], owner: Hashable, keys: Sequence[int]
    ) -> bool:
        """Release `owner`'s reservation as an image: each unit published
        under its key, then released, in one batch. False (nothing done) for a
        pool without raw units."""
        if not self._raw_units:
            return False
        ids, keys = list(unit_ids), list(keys)
        if len(ids) != len(keys):
            raise ValueError("an image needs one key a unit")
        self._check_unit_owner(ids, owner, "spill")
        for block_id, key in zip(ids, keys, strict=True):
            if self._asks:
                self._note_touch(block_id)
            old = self._image_index.get(key)
            if old is not None and old != block_id:
                # UMBP moves the key to this slot: the older copy loses it.
                if self._asks:
                    self._note_touch(old)
                del self._image_units[old]
            self._image_units[block_id] = key
            self._image_index[key] = block_id
            self._defer(self._op_publish, block_id, _key(key))
            del self._raw_unit_owner[block_id]
            self.free(block_id)
        self.image_units_spilled += len(ids)
        return True

    def image_unit_slots(self, keys: Sequence[int]) -> list[int | None]:
        """The free slot holding each image unit key here, or None."""
        get = self._image_index.get
        return [
            None if (slot := get(key)) is None or slot in self._used else slot
            for key in keys
        ]

    def claim_image_units(
        self,
        keys: Sequence[int],
        owner: Hashable,
        pieces: Sequence[int] | None = None,
    ) -> list[int] | None:
        """Take the units cached here under `keys` back as raw units of
        `owner`, piece `pieces[i]` (default `i`) for `keys[i]`, with their
        bytes and keys as they are; None (nothing taken) unless every one is
        here and free."""
        if not self._raw_units:
            return None
        slots = self.image_unit_slots(keys)
        if not slots or None in slots or len(set(slots)) != len(slots):
            return None
        pieces = range(len(slots)) if pieces is None else pieces
        for slot, piece in zip(slots, pieces, strict=True):
            if self._asks:
                self._note_touch(slot)
            block = self.blocks[slot]
            assert block.ref_count == 0
            block.ref_count = 1
            self._used.add(slot)
            self._defer(self._op_hold, slot)
            self._raw_unit_owner[slot] = (owner, piece)
        self.image_units_claimed += len(slots)
        return slots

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
        # Each found before any is forgotten (`_forget_all`).
        emptied = []
        for key in evicted:
            block_id = index.get(_hash(key))
            if block_id is None:
                block_id = self._image_index.get(_hash(key))
            if block_id is None or block_id in self._used:
                raise RuntimeError(
                    f"UMBP pool {self.pool_id}: local view diverged "
                    f"(UMBP evicted a block this view does not hold free)"
                )
            emptied.append(block_id)
        self._forget_all(emptied)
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
            if self.stamp_release:
                self._released[block_id] = time.monotonic()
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
        image=None,
    ) -> bool:
        """Start copying in the leading run of `hashes` other pools hold.

        True while a copy for `owner` is in flight (`fetch_pending`); its
        blocks are indexed by `poll_fetches` once it lands. With
        ATOM_POOL_ASK_ASYNC, True from the ask on: the probe and the grant run
        off this thread and `advance_asks` starts the copy (`_submit_ask`).

        `image`, with raw units: checkpoint images the same copy may bring
        along (`pool_state_images.PoolImageAsk`). The rightmost candidate whose
        KV the leading run reaches and whose missing units some pool or the
        store holds whole (`_choose_image`) rides the copy into fresh units,
        with the units still cached here claimed; the KV copied is then what
        that image or `image.kv_blocks` asks for, not the whole run. Every
        candidate is reported once: a landed one handed over as raw units of
        `image.unit_owner` (`image.landed`), any other as lost (`image.lost`),
        found short, without room, or not chosen (the copy does not bring it).
        """
        self._check_fetch_state()
        if owner in self._fetches or owner in self._asks:
            return True
        # A new ask for the owner: what an earlier ask was given is not this
        # one's (`fetch_size`). What an earlier copy kept held for it stays
        # held, with this copy's once it lands (`poll_fetches`), until the
        # owner's admission, its end or the deadline (`release_landed`).
        self._given.pop(owner, None)
        if image is not None and not self._raw_units:
            image = None
        if not hashes and image is None:
            return False
        candidates = self._image_candidates(image)
        if self._ask_async:
            self._submit_ask(owner, hashes, tokens_of, image, candidates)
            return True
        asked = time.perf_counter()
        keys = [_key(h) for h in hashes]
        try:
            available = self._probe(keys)
        except RuntimeError as exc:
            self._take_image_leg(image, candidates, None, 0, 0)
            self._note_probe_failure(owner, exc)
            return False
        chosen, stale = self._choose_image(candidates, available)
        probed = time.perf_counter()
        return self._grant_and_copy(
            owner,
            keys,
            hashes,
            tokens_of,
            image,
            candidates,
            (available, chosen, stale),
            asked,
            probed,
        )

    def _grant_and_copy(
        self,
        owner: Hashable,
        keys: list[bytes],
        hashes: Sequence[int],
        tokens_of: Callable[[int], array.array],
        image,
        candidates,
        answer,
        asked: float,
        probed: float,
    ) -> bool:
        """The rest of an ask on the scheduler's thread once its probe
        answered (`answer`: the leading run available, the image chosen, those
        found short): get the blocks, sent after every hold and release made
        here so far, and start the copy. True when one started."""
        available, chosen, stale = answer
        for h in stale:
            image.lost(h, "stale")
        room = self.num_free - len(self._stash) - len(self._granted)
        if owner in self._reserved_for:
            room += len(self._stash)  # granted already, and counted for it
        n, units = self._copy_size(image, chosen, available, room)
        if n + units > 0:
            self.prepare(n + units)
            if units and len(self._stash) < n + units:
                units = 0  # no room for the image's units: the KV alone
                n = self._copy_size(image, None, available, room)[0]
            n = min(n, len(self._stash) - units)
        if owner in self._reserved_for and (n, units) != self._copy_size(
            image, chosen, available, 2 * self.num_blocks
        ):
            self._short.add(owner)
        leg = self._take_image_leg(image, candidates, chosen, n, units, stale)
        if leg is None:
            units = 0
        self._log_ask(owner, len(keys), available, room, n)
        if n <= 0 and not units:
            self._count_copy_ask(asked, probed, time.perf_counter(), copies=False)
            if leg is not None:
                self._land_image(leg, [], whole=True)
            return False
        ids = [self.pop() for _ in range(n + units)]
        for block_id in ids:
            # Held at UMBP since it granted them; nothing to tell it.
            self.allocate(block_id)
        submitted = time.perf_counter()
        # What the caller's thread spent before the copy was on its way:
        # asking what other pools hold and for the blocks to copy into (the
        # second part alone: UMBP evicts for them, and writes the last copies
        # it evicts to its store first).
        self._start_copy(
            owner,
            ids,
            self._copy_keys(keys, n, leg),
            hashes,
            tokens_of,
            submitted,
            (submitted - asked, submitted - probed),
            leg,
        )
        self._count_copy_ask(asked, probed, submitted, copies=True)
        return True

    def _probe(self, keys: list[bytes]) -> int:
        """The leading run of `keys` some pool or the store holds."""
        if not keys:
            return 0
        *_, available = self._client.fetch(self.pool_id, keys, probe_only=True)
        return available

    def _image_candidates(self, image) -> list[_ImageCandidate]:
        """`image`'s candidates, each with its units cached here claimed for
        `image.unit_owner` (before any grant could evict them) and the rest
        to copy in. On the scheduler's thread."""
        if image is None:
            return []
        candidates = []
        for blocks, h, keys in image.candidates:
            candidate = _ImageCandidate(blocks, h, keys)
            slots = self.image_unit_slots(keys)
            pieces = [i for i, slot in enumerate(slots) if slot is not None]
            claimed = self.claim_image_units(
                [keys[i] for i in pieces], image.unit_owner, pieces
            )
            if pieces and claimed is not None:
                candidate.claimed = dict(zip(pieces, claimed, strict=True))
                candidate.missing = [
                    (i, k) for i, k in enumerate(candidate.keys) if slots[i] is None
                ]
            candidates.append(candidate)
        return candidates

    def _unclaim(self, candidates, keep=None) -> None:
        """Let the pieces claimed for `candidates` go, but `keep`'s: cached
        under their keys again."""
        for candidate in candidates:
            if candidate is keep:
                continue
            for slot in candidate.claimed.values():
                del self._raw_unit_owner[slot]
                self.free(slot)
            candidate.claimed = {}

    def _choose_image(
        self, candidates: list[_ImageCandidate], available: int
    ) -> tuple[_ImageCandidate | None, list[int]]:
        """The rightmost candidate whose KV the copy's leading run reaches and
        whose missing units some pool or the store holds whole, and the
        prefix hashes of those found short before it. One probe a candidate;
        touches nothing of the local view, so it may run on the ask threads.
        A probe that fails says nothing of the image: skipped, not short."""
        stale: list[int] = []
        for candidate in candidates:
            if candidate.blocks > available:
                continue
            keys = [_key(k) for _, k in candidate.missing]
            try:
                held = self._probe(keys)
            except RuntimeError:
                continue
            if held == len(keys):
                return candidate, stale
            stale.append(candidate.prefix_hash)
        return None, stale

    @staticmethod
    def _copy_size(image, chosen, available: int, room: int) -> tuple[int, int]:
        """`(KV blocks, image units)` a copy takes: without an image ask the
        leading run, within `room`; with one, as far as the chosen image's
        boundary or `image.kv_blocks` reaches, and the image's missing units
        only if both fit."""
        if image is None:
            return min(available, room), 0
        kv = max(0, min(image.kv_blocks, available))
        if chosen is None:
            return min(kv, room), 0
        kv = max(kv, chosen.blocks)
        units = len(chosen.missing)
        if kv + units > room:
            return min(max(0, min(image.kv_blocks, available)), room), 0
        return kv, units

    def _take_image_leg(
        self, image, candidates, chosen, kv_blocks: int, units: int, reported=()
    ):
        """The chosen image's leg of a copy of `kv_blocks` KV blocks and
        `units` fresh units, with the pieces claimed for it; None (and the
        image reported lost) when there is no room for its units. Every other
        candidate not reported yet (`reported`, their prefix hashes) is
        reported unchosen: this copy does not bring it, so a request waiting
        for it asks for it itself. The pieces claimed for them go back either
        way."""
        leg = None
        if chosen is not None:
            if units < len(chosen.missing):
                image.lost(chosen.prefix_hash, "room")
            else:
                leg = _ImageLeg(image, chosen, kv_blocks)
                leg.claimed = dict(chosen.claimed)
        for candidate in candidates:
            if candidate is not chosen and candidate.prefix_hash not in reported:
                image.lost(candidate.prefix_hash, "unchosen")
        self._unclaim(candidates, keep=None if leg is None else chosen)
        return leg

    @staticmethod
    def _copy_keys(keys: list[bytes], kv_blocks: int, leg) -> list[bytes]:
        """The keys a copy fetches: its KV blocks, then its image's units."""
        if leg is None:
            return keys
        return keys[:kv_blocks] + [_key(k) for _, k in leg.candidate.missing]

    def _land_image(
        self, leg: _ImageLeg, unit_ids: list[int], *, whole: bool, why="failed"
    ) -> None:
        """Hand the image a copy brought over, or let it go: its fetched units
        (`unit_ids`, in `candidate.missing` order) and the pieces claimed here
        become raw units of the ask's owner, in unit order, when the copy
        landed whole; otherwise what was fetched is vacant again, what was
        claimed cached again under its keys, and the image is reported lost
        (`why`)."""
        candidate, owner = leg.candidate, leg.ask.unit_owner
        if not whole:
            for slot in unit_ids:
                self.free(slot)
            for slot in leg.claimed.values():
                del self._raw_unit_owner[slot]
                self.free(slot)
            leg.ask.lost(candidate.prefix_hash, why)
            return
        pieces = dict(leg.claimed)
        for (piece, _), slot in zip(candidate.missing, unit_ids, strict=True):
            self._raw_unit_owner[slot] = (owner, piece)
            pieces[piece] = slot
        leg.ask.landed(candidate.prefix_hash, [pieces[i] for i in range(len(pieces))])

    def _note_probe_failure(self, owner: Hashable, exc: Exception) -> None:
        # The probe reads the index and moves no data, so a failed one (an RPC
        # deadline under load) leaves nothing in doubt: the request takes what
        # is local, as if other pools held none of it. Raising would end the
        # engine from the scheduler's copy paths.
        self.probe_failures += 1
        if owner in self._reserved_for:
            self._short.add(owner)  # it asks once more
        logger.warning(
            "UMBP pool %s: request %s: asking other pools failed (%s); "
            "no copy (%d failed asks so far)",
            self.pool_id,
            owner,
            exc,
            self.probe_failures,
        )

    def _log_ask(
        self, owner: Hashable, asked_for: int, available: int, room: int, n: int
    ) -> None:
        if n < asked_for:
            # Diagnostic: what limited the copy -- what the other pools hold of
            # the chain (a leading run), or the room and granted blocks here.
            logger.info(
                "UMBP pool %s: request %s asked for %d blocks, other pools hold "
                "the first %d, room %d, stash %d: copying %d",
                self.pool_id,
                owner,
                asked_for,
                available,
                room,
                len(self._stash),
                max(n, 0),
            )

    def _start_copy(
        self,
        owner: Hashable,
        ids: list[int],
        keys: list[bytes],
        hashes: Sequence[int],
        tokens_of: Callable[[int], array.array],
        started: float,
        asking: tuple[float, float],
        leg: _ImageLeg | None = None,
    ) -> None:
        """Copy the leading `len(ids)` of `keys` into `ids`, blocks this pool
        holds; `poll_fetches` indexes them once the copy lands. `asking`: the
        seconds the ask took, and of them the grant's. With an image `leg`,
        `ids` and `keys` end with its units, past its `kv_blocks`."""
        n = len(ids)
        # ATOM_UMBP_RESERVE (ROCm/ATOM#4616): a destination UMBP may still be
        # saving is waited for on the fetch thread, before the copy writes it.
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
        except Exception as exc:
            if not self.reservations_enabled:
                raise
            # submit() can enqueue a copy and then fail to start a thread.
            # Without a tracked future, even a drain cannot prove completion.
            self._fetch_error = FabricFetchInDoubtError(
                f"UMBP: cannot confirm fetch submission for pool {self.pool_id}"
            )
            raise self._fetch_error from exc
        kv = n if leg is None else leg.kv_blocks
        self._fetches[owner] = (
            future,
            ids,
            list(hashes[:kv]),
            tokens_of,
            started,
            self._clear_generation,
            self._pass,
            asking,
            leg,
        )
        self._watch(future)

    # -- ATOM_POOL_ASK_ASYNC: the ask off the scheduler's thread ------------ #
    # An ask is two RPCs: the probe of what other pools hold, then the grant
    # of blocks to copy into, which UMBP makes room for by evicting, the longer
    # the more is copied. Both run on the ask executor (`_ask_job`). What has
    # to stay on this thread is everything the local view and the block
    # manager see -- the index, `index_version`, the eviction callbacks, the
    # held blocks -- and the start of the copy, which may only write into a
    # block nothing here took meanwhile; `_commit_ask` does those on a later
    # pass. Until then the blocks the grant may take are not free here
    # (`_reserving`), and every change here to a block the grant may also
    # take is noted (`_note_touch`), because UMBP may apply it before or after
    # the grant.

    def _submit_ask(
        self,
        owner: Hashable,
        hashes: Sequence[int],
        tokens_of: Callable[[int], array.array],
        image=None,
        candidates=(),
    ) -> None:
        asked = time.perf_counter()
        keys = [_key(h) for h in hashes]
        room = max(0, self.num_free - len(self._stash) - len(self._granted))
        # An image's units come on top of the KV, the most any candidate needs.
        units = max((len(c.missing) for c in candidates), default=0)
        reserved = min(len(keys) + units, room)
        if not self._probe_only:
            self._reserving += reserved
        ask = _Ask(
            keys=keys,
            hashes=list(hashes),
            tokens_of=tokens_of,
            reserved=reserved,
            generation=self._clear_generation,
            # Deferred and not yet sent: UMBP may apply them on either side
            # of the grant, as it may whatever changes here from now on.
            touched=(
                {}
                if self._probe_only
                else {s: self._content_hash(s) for s in set(self._op_slots)}
            ),
            image=image,
            candidates=candidates,
        )
        self._asks[owner] = ask
        if self._probe_only:
            ask.future = self._ask_executor_pool().submit(
                self._probe_job, keys, candidates
            )
        elif image is None:
            ask.future = self._ask_executor_pool().submit(self._ask_job, keys, reserved)
        else:
            ask.future = self._ask_executor_pool().submit(
                self._ask_job, keys, reserved, image, candidates
            )
        self._watch(ask.future)
        ask.submit_seconds = time.perf_counter() - asked

    def _ask_job(self, keys: list[bytes], room: int, image=None, candidates=()):
        """On the ask executor: the probe, then the grant of up to `room`
        blocks for the leading run other pools hold, and for an image's units
        when one is chosen (`_choose_image`, `_copy_size`). Touches nothing of
        this pool's local view. Returns (available or None, probe error,
        granted slots, evicted keys, probe seconds, grant seconds, and with an
        image ask (chosen candidate, short candidates' hashes, KV blocks,
        image units))."""
        started = time.perf_counter()
        try:
            available = self._probe(keys)
        except RuntimeError as exc:
            return None, exc, [], [], time.perf_counter() - started, 0.0, None
        chosen, stale = self._choose_image(candidates, available)
        probed = time.perf_counter()
        n, units = self._copy_size(image, chosen, available, room)
        slots, evicted = ([], [])
        if n + units > 0:
            slots, evicted = self._client.allocate(self.pool_id, n + units, n + units)
        return (
            available,
            None,
            list(slots),
            list(evicted),
            probed - started,
            time.perf_counter() - probed,
            None if image is None else (chosen, stale, n, units),
        )

    def _probe_job(self, keys: list[bytes], candidates=()):
        """On the ask executor with ATOM_POOL_ASK_PROBE_ONLY: what other pools
        hold of `keys`, and the image to bring. Takes and evicts nothing."""
        started = time.perf_counter()
        try:
            available = self._probe(keys)
        except RuntimeError as exc:
            return None, exc, time.perf_counter() - started
        chosen, stale = self._choose_image(candidates, available)
        return (available, chosen, stale), None, time.perf_counter() - started

    def _commit_probe(self, owner: Hashable, ask: _Ask) -> None:
        """The answer of an ATOM_POOL_ASK_PROBE_ONLY ask, on this thread: the
        grant is made here, so UMBP sees it after every hold and release this
        pool made before it and none in between. A grant beside them evicts
        blocks a request here has just claimed or refreshed, which leaves a
        hole in that prefix, and hands out blocks this view still counts."""
        committing = time.perf_counter()
        answer, error, probe_s = ask.future.result()
        self.offthread_probe_seconds += probe_s
        if error is not None:
            self._take_image_leg(ask.image, ask.candidates, None, 0, 0)
            self._note_probe_failure(owner, error)
            return
        if ask.abandoned or ask.generation != self._clear_generation:
            for candidate in ask.candidates:
                ask.image.lost(candidate.prefix_hash, "abandoned")
            self._unclaim(ask.candidates)
            return
        before = committing - ask.submit_seconds
        started = self._grant_and_copy(
            owner,
            ask.keys,
            ask.hashes,
            ask.tokens_of,
            ask.image,
            ask.candidates,
            answer,
            before,
            committing,
        )
        # For `fetch_size` until its request is admitted or gone
        # (`release_landed`), as `_commit_ask` keeps it.
        self._given[owner] = (
            (self.fetch_size(owner), self.fetch_image_units(owner))
            if started
            else (0, 0)
        )

    def copies_in_flight(self) -> int:
        return len(self._asks) + len(self._fetches)

    def advance_asks(self, grants: bool = True) -> None:
        """Commit the asks whose probe and grant have answered: the copies of
        those that got blocks start here. Called at each pass's poll and by
        the PP head while its pipeline is full. Not ``grants``: only those that
        need no block, whose requests this very pass can admit."""
        if not self._asks:
            return
        done = [o for o, ask in self._asks.items() if ask.future.done()]
        if not grants:
            done = [o for o in done if self._needs_no_grant(self._asks[o])]
        for owner in done:
            commit = self._commit_probe if self._probe_only else self._commit_ask
            commit(owner, self._asks.pop(owner))

    def _needs_no_grant(self, ask: _Ask) -> bool:
        """Whether an answered ATOM_POOL_ASK_PROBE_ONLY ask copies nothing: no
        pool has more of the prefix, the probe failed, or its request is gone."""
        if not self._probe_only:
            return False
        answer, error, _ = ask.future.result()
        if ask.abandoned or error is not None:
            return True
        available, chosen, _ = answer
        return available <= 0 and chosen is None

    def _commit_ask(self, owner: Hashable, ask: _Ask) -> None:
        committing = time.perf_counter()
        self._reserving -= ask.reserved
        try:
            available, probe_error, slots, evicted, probe_s, grant_s, plan = (
                ask.future.result()
            )
        except Exception as exc:
            # The grant failed: UMBP may or may not have handed out and
            # evicted blocks this view still counts as free and indexed. As
            # when it fails on this thread, serving cannot go on.
            raise RuntimeError(
                f"UMBP pool {self.pool_id}: the grant for request {owner} failed; "
                "the local view may have diverged"
            ) from exc
        if probe_error is not None:
            self._take_image_leg(ask.image, ask.candidates, None, 0, 0)
            self._note_probe_failure(owner, probe_error)
            return
        stale = ask.generation != self._clear_generation
        dests: list[int] = []
        certain: list[int] = []
        possible: list[int] = []
        for slot in slots:
            if slot in ask.touched:
                # Changed here while the grant was out: what UMBP held there
                # is evicted either way, but the block may be a request's
                # now, so it is no destination. One still held keeps its
                # bytes; a free one goes back.
                if (h := ask.touched[slot]) != -1:
                    possible.append(h)
                # Published as an image unit meanwhile (`spill_units`): UMBP
                # may have evicted that key instead.
                image_key = self._image_units.get(slot)
                if image_key is not None and image_key != h:
                    possible.append(image_key)
                if slot in self._used:
                    self._unindex_held(slot)
                else:
                    self._forget(slot)
                    self._return_granted(slot)
                continue
            gone = self._forget(slot)
            if gone != -1:
                certain.append(gone)
            if stale or ask.abandoned:
                self._return_granted(slot)
            else:
                dests.append(slot)
        if not stale:
            self._check_granted(certain, possible, evicted)
        if stale or ask.abandoned:
            dests = []
        leg = None
        if plan is not None:
            dests, leg = self._commit_image(ask, plan, available, dests)
        # The units of the image the copy brings, past its KV blocks.
        units = 0 if leg is None else len(dests) - leg.kv_blocks
        if not (stale or ask.abandoned):
            self._log_ask(
                owner, len(ask.keys), available, ask.reserved, len(dests) - units
            )
        # Kept for `fetch_size` until its request is admitted or gone
        # (`release_landed`): the copy may land before the budget looks again.
        self._given[owner] = (len(dests), units)
        if leg is not None and not dests:
            # Its units were all here and its KV too: nothing to copy.
            self._land_image(leg, [], whole=True)
        if dests:
            for block_id in dests:
                # Held at UMBP since it granted them; nothing to tell it.
                self._granted.add(block_id)
                self.allocate(block_id)
            self._start_copy(
                owner,
                dests,
                self._copy_keys(ask.keys, leg.kv_blocks if leg else 0, leg),
                ask.hashes,
                ask.tokens_of,
                time.perf_counter(),
                (probe_s + grant_s, grant_s),
                leg,
            )
        self._count_async_ask(
            ask.submit_seconds,
            time.perf_counter() - committing,
            probe_s,
            grant_s,
            copies=bool(dests),
        )

    def _count_async_ask(
        self,
        submit_s: float,
        commit_s: float,
        probe_s: float,
        grant_s: float,
        *,
        copies: bool,
    ) -> None:
        """One ATOM_POOL_ASK_ASYNC ask in `copy_ask_stats`: what it cost the
        caller's thread (its submit, counted as the probe, and its commit,
        counted as the grant), and apart, the probe and the grant on the ask
        threads."""
        self.copy_asks += 1
        self.ask_probe_seconds += submit_s
        self.ask_grant_seconds += commit_s
        self.offthread_probe_seconds += probe_s
        self.offthread_grant_seconds += grant_s
        if not copies:
            self.copy_asks_empty += 1
            self.ask_empty_seconds += submit_s + commit_s

    def _commit_image(
        self, ask: _Ask, plan, available: int, dests: list[int]
    ) -> tuple[list[int], _ImageLeg | None]:
        """An image ask's answer, on this thread: every candidate reported
        but the chosen one, whose leg it is when every destination it needs
        survived the grant and its pieces cached here are still here.
        Returns the destinations to copy into (the KV blocks, then the
        image's units) and the leg; destinations past them go back."""
        chosen, stale, kv, units = plan
        image = ask.image
        reported = set(stale)
        for h in stale:
            image.lost(h, "stale")
        if chosen is not None:
            dropped = None
            if ask.abandoned or ask.generation != self._clear_generation:
                dropped = "abandoned"
            elif len(dests) < kv + units:
                dropped = "touched"
            if dropped is not None:
                image.lost(chosen.prefix_hash, dropped)
                reported.add(chosen.prefix_hash)
                chosen = None
        leg = self._take_image_leg(image, ask.candidates, chosen, kv, units, reported)
        if leg is None:
            # The KV a hit can use with no image of this copy's.
            kv = max(0, min(image.kv_blocks, available))
            units = 0
        keep = min(len(dests), kv + units)
        for slot in dests[keep:]:
            self._return_granted(slot)
        return dests[:keep], leg

    def _unindex_held(self, block_id: int) -> None:
        """UMBP evicted what `block_id` held, which a request here holds: no
        longer indexed, its bytes left as they are for that request."""
        image = self._image_units.pop(block_id, None)
        if image is not None:
            del self._image_index[image]
            self.image_units_evicted += 1
        if self._indexed(block_id):
            gone = self.blocks[block_id].hash
            del self._hash_to_block_id[gone]
            self.index_version += 1
            self.blocks_evicted += 1
            if self._on_evict is not None:
                self._on_evict(gone)
        self._published_hashes.pop(block_id, None)

    def _return_granted(self, block_id: int) -> None:
        """Give back a granted block that is free here. A hold then a release
        leave it vacant at UMBP whether the grant reached UMBP before a hold and
        release this pool sent meanwhile or after them."""
        self._defer(self._op_hold, block_id)
        self._defer(self._op_release, block_id)

    def _check_granted(
        self, certain: list[int], possible: list[int], evicted: list[bytes]
    ) -> None:
        theirs = Counter(_hash(k) for k in evicted)
        mine = Counter(certain)
        if mine - theirs or theirs - (mine + Counter(possible)):
            raise RuntimeError(
                f"UMBP pool {self.pool_id}: local view diverged on a grant "
                f"(evicted here {len(certain)}, possibly {len(possible)} more, "
                f"by UMBP {sum(theirs.values())})"
            )

    def on_async_done(self, callback: Callable[[], None]) -> None:
        self._async_done = callback

    def _watch(self, future) -> None:
        if (done := self._async_done) is not None:
            future.add_done_callback(lambda _: done())

    def cancel_fetch(self, owner: Hashable) -> None:
        """`owner` no longer needs its prefix: an ask still in flight starts no
        copy, and its blocks go back. A copy already running lands as before."""
        ask = self._asks.get(owner)
        if ask is not None and not ask.abandoned:
            ask.abandoned = True
            self.asks_abandoned += 1

    def ask_pending(self, owner: Hashable) -> bool:
        return owner in self._asks

    def _ask_executor_pool(self):
        if self._ask_executor is None:
            from concurrent.futures import ThreadPoolExecutor

            # Its own threads: an ask must not queue behind the copies.
            self._ask_executor = ThreadPoolExecutor(2, thread_name_prefix="umbp-ask")
        return self._ask_executor

    def _count_copy_ask(
        self, asked: float, probed: float, done: float, *, copies: bool
    ) -> None:
        """One `fetch_async` ask in the counters `copy_ask_stats` reports: it
        began at `asked`, had the other pools' answer at `probed` and returned
        to its caller at `done`, with a copy on its way or (`copies` false)
        with nothing to copy or no block to copy into."""
        self.copy_asks += 1
        self.ask_probe_seconds += probed - asked
        self.ask_grant_seconds += done - probed
        if not copies:
            self.copy_asks_empty += 1
            self.ask_empty_seconds += done - asked

    def fetch_pending(self, owner: Hashable) -> bool:
        self._check_fetch_state()
        return owner in self._fetches or owner in self._asks

    def fetch_size(self, owner: Hashable) -> int:
        entry = self._fetches.get(owner)
        if entry is not None:
            return len(entry[1])
        ask = self._asks.get(owner)
        if ask is not None:
            # Not answered yet: the most its grant may take.
            return ask.reserved
        return self._given.get(owner, (0, 0))[0]

    def fetch_image_units(self, owner: Hashable) -> int:
        entry = self._fetches.get(owner)
        if entry is not None:
            leg = entry[8]
            # The image's units follow the KV blocks of the copy.
            return 0 if leg is None else len(entry[1]) - leg.kv_blocks
        ask = self._asks.get(owner)
        if ask is not None:
            # Not answered yet: what its grant may take past the KV asked for.
            return max(0, ask.reserved - len(ask.keys))
        return self._given.get(owner, (0, 0))[1]

    def _check_fetch_state(self) -> None:
        if self._fetch_error is not None:
            raise self._fetch_error

    def wait_fetch(self, owner: Hashable, timeout_s: float) -> bool:
        self._check_fetch_state()
        entry = self._fetches.get(owner)
        if entry is not None:
            future = entry[0]
        elif owner in self._asks:
            # Its ask: once it is in, the poll that follows starts the copy.
            future = self._asks[owner].future
        else:
            return True
        if not future.done() and timeout_s > 0:
            from concurrent.futures import wait

            wait((future,), timeout=timeout_s)
        return future.done()

    def poll_fetches(self, new_pass: bool = True, hold_asks: bool = False) -> None:
        """Index what finished copies brought in; release the rest."""
        self._check_fetch_state()
        if new_pass:
            self._pass += 1
            if self._landed:
                self._expire_landed()
        # `hold_asks`: the pass has work without them, and the forward it sends
        # takes their answers (`PoolMidForward`): a grant evicts at UMBP, up to
        # hundreds of ms, with no forward running here.
        self.advance_asks(grants=not hold_asks)
        if not self._fetches:
            return
        done = [o for o, entry in self._fetches.items() if entry[0].done()]
        for owner in done:
            future, ids, hashes, tokens_of, started, generation, issued, asking, leg = (
                self._fetches[owner]
            )
            raised = False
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
                raised = True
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
            kept: list[int] = []
            reserved = self._reserved_for.get(owner)
            if reserved is not None and landed < len(ids):
                self._short.add(owner)
            # The image units this copy brought in, which are no KV blocks.
            units = 0
            if leg is not None:
                units = min(copied, max(0, len(slots) - leg.kv_blocks))
                # The image's units follow the KV blocks: whole only if the
                # copy landed through its last one, and not across a clear.
                # A copy stops at its first key it cannot bring, so one that
                # stopped short of the units (or raised, saying nothing of
                # where) never tried them: no word on the image.
                if generation != self._clear_generation:
                    why = "abandoned"
                elif raised or landed < leg.kv_blocks:
                    why = "untried"
                else:
                    why = "failed"
                self._land_image(
                    leg, ids[leg.kv_blocks :], whole=landed >= len(ids), why=why
                )
                ids = ids[: leg.kv_blocks]
            for i, block_id in enumerate(ids):
                h = hashes[i]
                # Computed here meanwhile: keep that copy, drop this one.
                if i < landed and h not in index:
                    self.publish(block_id, h, tokens_of(i))
                    published += 1
                    kept.append(block_id)
                else:
                    self.free(block_id)
                    if reserved is not None and i < landed:
                        self.claim(index[h])
                        kept.append(index[h])
            if reserved is not None:
                reserved += kept  # until its admission or its end
            elif self._keep_landed_s > 0 and kept:
                # Held for `owner` until its admission claims them
                # (`release_landed`) or the deadline: other requests' grants
                # cannot evict a prefix that has just been copied in for it.
                # What an earlier copy kept for it is held on with them.
                earlier = self._landed.pop(owner, ((), 0.0))[0]
                self._landed[owner] = (
                    [*earlier, *kept],
                    time.monotonic() + self._keep_landed_s,
                )
            else:
                self._free_chain(kept)
            if published:
                # A memoised walk stops at a miss it rereads; make it reread.
                self.index_version += 1
            elapsed = time.perf_counter() - started
            # Every slot holds as many bytes, a KV block or an image's unit.
            unit_bytes = copied_bytes * units // copied if units else 0
            self.blocks_fetched += copied - units
            self.bytes_fetched += copied_bytes - unit_bytes
            self.image_units_fetched += units
            self.image_bytes_fetched += unit_bytes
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
                    "UMBP pool %s: fetched %d of %d blocks%s from peer pools in "
                    "the background (%.1f MiB, %.1f ms until indexed), %s, "
                    "%.1f ms to ask (%.1f ms for the blocks)",
                    self.pool_id,
                    copied - units,
                    len(ids),
                    f" and {units} image units" if units else "",
                    copied_bytes / (1 << 20),
                    elapsed * 1e3,
                    when,
                    asking[0] * 1e3,
                    asking[1] * 1e3,
                )

    def _free_chain(self, block_ids: list[int]) -> None:
        """Release blocks of one prefix chain, in chain order. Tail first with
        ATOM_POOL_COPY_TAIL_FIRST: the pool evicts its least recently released
        block first, and an evicted head block makes the rest of the chain
        unreachable."""
        for block_id in reversed(block_ids) if self._tail_first else block_ids:
            self.free(block_id)

    def release_landed(self, owner: Hashable) -> None:
        """Let go of what a landed copy kept held for `owner`
        (ATOM_POOL_COPY_KEEP_LANDED_S): after its admission claimed the blocks
        it hits, or when it no longer needs them. A no-op without a hold. Also
        forgets what an ask of `owner`'s committed off this thread was given
        (`fetch_size`)."""
        self._given.pop(owner, None)
        entry = self._landed.pop(owner, None)
        if entry is not None:
            self._free_chain(entry[0])
        reserved = self._reserved_for.pop(owner, None)
        if reserved is not None:
            self._short.discard(owner)
            self.free_many(reversed(reserved))

    def reserve_for(self, owner: Hashable) -> None:
        self._reserved_for[owner] = []

    def held_for(self, owner: Hashable) -> int:
        under_way = self.fetch_size(owner) - self.fetch_image_units(owner)
        return len(self._reserved_for.get(owner, ())) + (
            under_way if owner in self._fetches else 0
        )

    def came_short(self, owner: Hashable) -> bool:
        return owner in self._short

    def _expire_landed(self) -> None:
        now = time.monotonic()
        for owner in [o for o, (_, end) in self._landed.items() if end <= now]:
            self.landed_expired += 1
            self.release_landed(owner)

    def _fetch_executor(self):
        if self._executor is None:
            from concurrent.futures import ThreadPoolExecutor

            # The calls release the GIL; a few at once overlap their RPCs and
            # their copies, which UMBP runs outside its lock.
            self._executor = ThreadPoolExecutor(
                max(1, envs.ATOM_POOL_FETCH_THREADS), thread_name_prefix="umbp-fetch"
            )
        return self._executor

    def close(self) -> None:
        if self.reservations_enabled:
            self._drain_reservations()
        for owner in list(self._landed):
            self.release_landed(owner)
        try:
            self.flush()
        except Exception:  # noqa: BLE001 - the server may already be gone
            logger.debug("UMBP pool %s: flush on close failed", self.pool_id)
        if self._executor is not None:
            self._executor.shutdown(wait=False, cancel_futures=True)
        if self._ask_executor is not None:
            self._ask_executor.shutdown(wait=False, cancel_futures=True)


class _ServerOrdinals:
    """The L1 client for a process that sees only its own GPUs: `attach` names
    the GPU by its place in the UMBP server's list."""

    def __init__(self, client, offset: int) -> None:
        self._client, self._offset = client, offset

    def __getattr__(self, name):
        return getattr(self._client, name)

    def attach(self, pool_id, group, device, *args, **kwargs):
        return self._client.attach(
            pool_id, group, device + self._offset, *args, **kwargs
        )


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
            native = _ServerOrdinals(client, device_offset) if device_offset else client
            self._native_memory = NativeL1Memory(native, pool_id, group, **kwargs)
        self._device = None
        # Where UMBP's part was adopted from; None until `bind_layout`.
        self._mapped_base: int | None = None
        # (when it was recorded, device event) per forward, oldest first.
        self._issued: deque = deque()
        self._wake = threading.Event()
        self._stopping = threading.Event()
        self._watcher: threading.Thread | None = None
        self._closed = False
        # The head's flush stamp carried by the newest batch issued here, once
        # the scheduler fences pipeline progress (`writes_issued`); None until
        # a batch carries one.
        self._progress_cap: int | None = None

    @property
    def caps_progress(self) -> bool:
        """Whether this part reports progress capped at the head's stamps."""
        return self._progress_cap is not None

    def writes_issued(self, cap: int | None = None) -> int | None:
        """See `KVPoolMemory.writes_issued`. `cap`: the stamp the head flushed
        with the batch just issued (`ScheduledBatch.pool_progress_stamp`).
        From the first one on, this part never reports past the newest cap it
        was given: under pipeline parallelism the head stamps the batch it is
        building while this stage may not have issued the batches before it,
        whose copies read and write the raw units that stamp releases or
        publishes (the module doc)."""
        if cap is not None:
            self._progress_cap = cap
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
        if self._progress_cap is not None:
            stamp = min(stamp, self._progress_cap)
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
    null_slot: bool = False,
    raw_units: bool = False,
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
        null_slot=null_slot,
        raw_units=raw_units,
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
        # Raw units the UMBP part first, where images are kept beyond HBM
        # (`pool_state_images.PoolStateImages`): a unit of the private part
        # cannot be kept there.
        self.units_ride_pool = False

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

    @property
    def fences_pipeline_progress(self) -> bool:
        return self.umbp.fences_pipeline_progress

    @property
    def carries_unit_images(self) -> bool:
        return self.umbp.carries_unit_images

    @property
    def stamp_release(self) -> bool:
        return self.private.stamp_release

    @stamp_release.setter
    def stamp_release(self, on: bool) -> None:
        # Both parts keep release times once the checkpoint store asks.
        self.private.stamp_release = on
        self.umbp.stamp_release = on

    def next_reusable_release(self) -> float | None:
        """The earlier of the two parts' next cached victims: which part a
        take spends depends on the placement, and the colder one is the safe
        side for the checkpoint store's comparison."""
        times = [
            t
            for t in (
                self.private.next_reusable_release(),
                self.umbp.next_reusable_release(),
            )
            if t is not None
        ]
        return min(times) if times else None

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
        if not self.offset and self.umbp.block_runs:
            return self.umbp.index_get  # no private part to ask first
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

    # Runs go straight to UMBP's part where it is the whole pool.
    def report_eviction_runs(self, reporter) -> None:
        # With a private part, content leaving one part may still be in the
        # other (`holds`): asked hash by hash.
        if not self.offset:
            self.umbp.report_eviction_runs(reporter)

    def take_prepared(self, count: int) -> list[int]:
        return [] if self.offset else self.umbp.take_prepared(count)

    def publish_received(self, block_ids, hashes, token_ids, start, block_size) -> int:
        part = super() if self.offset else self.umbp
        return part.publish_received(block_ids, hashes, token_ids, start, block_size)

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
        for umbp, ids in self._runs(block_ids):
            if umbp:
                self.umbp.claim_many(ids)
            else:
                for block_id in ids:
                    self.private.claim(block_id)

    def free_many(self, block_ids: Iterable[int]) -> None:
        for umbp, ids in self._runs(block_ids):
            if umbp:
                self.umbp.free_many(ids)
            else:
                for block_id in ids:
                    self.private.free(block_id)

    def _runs(self, block_ids: Iterable[int]):
        """`block_ids` cut into runs that lie in one part, in order, with that
        part's own ids."""
        offset = self.offset
        for umbp, run in groupby(block_ids, self._is_umbp):
            ids = list(run)
            yield umbp, [i - offset for i in ids] if umbp else ids

    def free(self, block_id: int) -> None:
        if self._is_umbp(block_id):
            self.umbp.free(block_id - self.offset)
        else:
            self.private.free(block_id)

    # ------------------------------ raw units ------------------------------ #
    # A reservation lies in one part: the private part first, then UMBP's
    # (the only one at a share ratio of 1). Ids route back by range.
    def _parts_for_units(self) -> tuple[Any, ...]:
        if self.units_ride_pool:
            return (self.umbp, self.private)
        return (self.private, self.umbp)

    def reserve_units(self, count: int, owner: Hashable) -> list[int] | None:
        for part in self._parts_for_units():
            if part is self.umbp and not self.umbp._raw_units:
                continue
            ids = part.reserve_units(count, owner)
            if ids is not None:
                shift = self.offset if part is self.umbp else 0
                return [block_id + shift for block_id in ids]
        return None

    def _unit_part(self, ids: list[int]) -> tuple[Any, list[int]]:
        umbp = [self._is_umbp(block_id) for block_id in ids]
        if any(umbp) and not all(umbp):
            raise AssertionError("a raw-unit reservation spans both pool parts")
        if ids and umbp[0]:
            return self.umbp, [block_id - self.offset for block_id in ids]
        return self.private, ids

    def release_units(self, unit_ids: Iterable[int], owner: Hashable) -> None:
        part, ids = self._unit_part(list(unit_ids))
        part.release_units(ids, owner)

    def spill_units(
        self, unit_ids: Iterable[int], owner: Hashable, keys: Sequence[int]
    ) -> bool:
        """See `UmbpL1Pool.spill_units`; False for units of the private part,
        which no other pool reads."""
        part, ids = self._unit_part(list(unit_ids))
        if part is not self.umbp:
            return False
        return self.umbp.spill_units(ids, owner, keys)

    def image_unit_slots(self, keys: Sequence[int]) -> list[int | None]:
        offset = self.offset
        return [
            None if slot is None else slot + offset
            for slot in self.umbp.image_unit_slots(keys)
        ]

    def claim_image_units(
        self,
        keys: Sequence[int],
        owner: Hashable,
        pieces: Sequence[int] | None = None,
    ) -> list[int] | None:
        slots = self.umbp.claim_image_units(keys, owner, pieces)
        return None if slots is None else [slot + self.offset for slot in slots]

    def rekey_units(
        self, unit_ids: Iterable[int], old_owner: Hashable, new_owner: Hashable
    ) -> None:
        part, ids = self._unit_part(list(unit_ids))
        part.rekey_units(ids, old_owner, new_owner)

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

    def fetch_async(self, owner: Hashable, hashes, tokens_of, image=None) -> bool:
        if image is None:
            return self.umbp.fetch_async(owner, hashes, tokens_of)
        return self.umbp.fetch_async(
            owner, hashes, tokens_of, image=_ShiftedImageAsk(image, self.offset)
        )

    def fetch_pending(self, owner: Hashable) -> bool:
        return self.umbp.fetch_pending(owner)

    def fetch_size(self, owner: Hashable) -> int:
        return self.umbp.fetch_size(owner)

    def fetch_image_units(self, owner: Hashable) -> int:
        return self.umbp.fetch_image_units(owner)

    def copy_ask_stats(self) -> dict[str, float]:
        return self.umbp.copy_ask_stats()

    def wait_fetch(self, owner: Hashable, timeout_s: float) -> bool:
        return self.umbp.wait_fetch(owner, timeout_s)

    def poll_fetches(self, new_pass: bool = True, hold_asks: bool = False) -> None:
        self.umbp.poll_fetches(new_pass, hold_asks)

    def copies_in_flight(self) -> int:
        """Requests with an ask or a copy that has not landed."""
        return self.umbp.copies_in_flight()

    def advance_asks(self) -> None:
        self.umbp.advance_asks()

    def on_async_done(self, callback: Callable[[], None]) -> None:
        self.umbp.on_async_done(callback)

    def cancel_fetch(self, owner: Hashable) -> None:
        self.umbp.cancel_fetch(owner)

    def ask_pending(self, owner: Hashable) -> bool:
        return self.umbp.ask_pending(owner)

    def release_landed(self, owner: Hashable) -> None:
        self.umbp.release_landed(owner)

    def reserve_for(self, owner: Hashable) -> None:
        self.umbp.reserve_for(owner)

    def held_for(self, owner: Hashable) -> int:
        return self.umbp.held_for(owner)

    def came_short(self, owner: Hashable) -> bool:
        return self.umbp.came_short(owner)

    def flush(self) -> None:
        self.umbp.flush()

    def close(self) -> None:
        self.umbp.close()


class _ShiftedImageAsk:
    """An image ask as the UMBP part answers it inside a split pool: landed
    unit ids reach the asker in the whole pool's ids."""

    def __init__(self, image, offset: int) -> None:
        self._image = image
        self._offset = offset

    def __getattr__(self, name):
        return getattr(self._image, name)

    def landed(self, prefix_hash: int, unit_ids: list[int]) -> None:
        self._image.landed(prefix_hash, [u + self._offset for u in unit_ids])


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
    pool: UmbpBlockPool | None = None

    # A hash leaves the pool only when neither part still holds it: a
    # demotion moves content, it does not evict it.
    def evicted(h: int) -> None:
        if on_evict is not None and (pool is None or not pool.holds(h)):
            on_evict(h)

    # Paged state checkpoints reserve block 0 as the null page: the private
    # part's, or with no private part UMBP's slot 0, which the UMBP part then
    # holds for good. Their images are raw units, in either part.
    private = BlockPool(
        offset,
        on_evict=evicted,
        cache_policy=cache_policy,
        protected_ratio=protected_ratio,
        on_remap=on_remap,
        reserve_null_block=reserve_null_block and offset > 0,
    )
    checkpoints = (
        {"raw_units": True, "null_slot": offset == 0} if reserve_null_block else {}
    )
    umbp = make_umbp_l1_pool(
        config,
        settings,
        num_blocks - offset,
        on_evict=evicted,
        on_remap=on_remap,
        **checkpoints,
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
