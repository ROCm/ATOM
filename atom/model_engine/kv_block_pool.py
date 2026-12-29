# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The seam between ATOM and whatever manages its paged KV blocks.

Two interfaces, one per process that touches the pool:

`KVBlockPool`   the scheduler's side. Which block to write next, which blocks
                hold which content, when content is destroyed. `BlockManager`
                calls nothing else.
`KVPoolMemory`  the model runner's side. Where the bytes of the pool live,
                and when the device has finished writing them.

ATOM's own implementation (`block_pool.BlockPool` over a tensor this process
allocates) is the default. A KV connector can provide both instead
(`KVConnectorBase.kv_pool_memory`, `KVConnectorSchedulerBase.make_block_pool`),
e.g. `umbp_pool`, which hands the pool to MORI-UMBP so engine ranks share it
(`atom/kv_transfer/pool`). `BlockManager` and `ModelRunner` only ever see the
interfaces.
"""

from __future__ import annotations

import array
from abc import ABC, abstractmethod
from collections.abc import Callable, Hashable, Iterable, Sequence
from typing import TYPE_CHECKING, Any

from atom.model_engine.kv_block import Block

if TYPE_CHECKING:
    import torch

    from atom.model_engine.block_pool import BlockRetirement


class KVBlockPool(ABC):
    """Paged KV blocks with ref counts and a content-addressed index.

    A block is free or held. A held block has `ref_count` holders. A free block
    may still carry content reachable by its hash until the pool hands it out
    again, so `allocate` — not `free` — is the eviction event, and `on_evict`
    fires there.

    Implementations expose these attributes:

      `num_blocks`      blocks currently in the pool
      `max_blocks`      how far `extend` may grow it
      `index_version`   bumped when a hash leaves the index or moves to another
                        block id; ids resolved at version v hold while it is v
      `blocks_evicted`, `blocks_retired`   content destroyed, by cause
    """

    num_blocks: int
    max_blocks: int
    index_version: int
    blocks_evicted: int
    blocks_retired: int

    #: Whether content published by another pool can become resident here
    #: (`fetch`). `BlockManager` skips the work of asking when it cannot.
    shares_content: bool = False

    #: Whether `fetch_async` copies in the background (the scheduler then holds
    #: a sequence back while `fetch_pending`), rather than `fetch` in line.
    async_fetch: bool = False

    #: Whether other pools copy out what this one publishes, whether or not it
    #: fetches itself: an indexed block may be read from outside this process
    #: at any time, so its bytes have to stay as published.
    read_by_other_pools: bool = False

    #: Latest metadata Apply that needs an owner device event at or after it.
    owner_progress_stamp: int = 0

    #: Whether every pipeline stage must cap the progress it reports at the
    #: stamp the head flushed with the newest batch it issued
    #: (`ScheduledBatch.pool_progress_stamp`): raw units another process may
    #: read or fill are written and read by copies those batches carry.
    fences_pipeline_progress: bool = False

    #: Whether a checkpoint image leaving HBM may stay in this pool, its raw
    #: units published under keys of their own (`spill_units`), to be claimed
    #: back (`claim_image_units`) or copied in with a prefix (`fetch_async`'s
    #: `image`). `PoolStateImages` keeps the catalogue.
    carries_unit_images: bool = False

    # ------------------------------- counts -------------------------------- #
    @property
    @abstractmethod
    def num_usable_blocks(self) -> int:
        """Blocks that can be handed out: `num_blocks` less a reserved null
        block, what capacity checks compare a request against."""

    @property
    @abstractmethod
    def num_free(self) -> int: ...

    @property
    @abstractmethod
    def num_used(self) -> int: ...

    @property
    @abstractmethod
    def num_indexed(self) -> int:
        """Blocks reachable by content hash, held or merely not yet overwritten."""

    @property
    @abstractmethod
    def num_reusable_free(self) -> int:
        """Free blocks still holding content a prefix hit could claim."""

    @abstractmethod
    def has_free(self, n: int) -> bool: ...

    @abstractmethod
    def is_used(self, block_id: int) -> bool: ...

    @abstractmethod
    def block(self, block_id: int) -> Block: ...

    @abstractmethod
    def eviction_stats(self) -> dict[str, int]: ...

    def next_reusable_release(self) -> float | None:
        """Release time of the cached block a take spends next, or None for a
        pool that keeps none: PAGE checkpoints then stay behind its cached
        blocks, as before."""
        return None

    # ------------------------------- index --------------------------------- #
    @abstractmethod
    def lookup(self, h: int) -> int:
        """Block id indexed under content hash `h`, or -1."""

    @property
    @abstractmethod
    def index_get(self) -> Callable[[int], int | None]:
        """A `dict.get`-like lookup of one hash: block id or None. Read it per
        walk, not once per pool."""

    @abstractmethod
    def count_used(self, block_ids: list[int], n: int) -> int:
        """How many of the first `n` of `block_ids` (distinct) are held."""

    @abstractmethod
    def publish(self, block_id: int, h: int, token_ids: array.array) -> None:
        """Index `block_id` under the content hash of the tokens it now holds."""

    @abstractmethod
    def clear_index(self) -> None:
        """Drop every content-hash entry, keeping blocks live sequences hold."""

    # ---------------------------- allocation ------------------------------- #
    @abstractmethod
    def pop(self) -> int:
        """A free block id for fresh content; raises when none is free."""

    def prepare(self, count: int) -> None:
        """`count` calls to `pop` are about to follow.

        A hint, for a backend where getting blocks one at a time is a round
        trip each. It changes nothing a caller can observe.
        """

    @abstractmethod
    def allocate(self, block_id: int) -> Block:
        """Take `block_id` (from `pop`) for fresh content, evicting what it held."""

    @abstractmethod
    def claim(self, block_id: int) -> Block:
        """Take a share of `block_id` for the content it already holds."""

    @abstractmethod
    def claim_many(self, block_ids: Iterable[int]) -> None:
        """`claim` each of `block_ids`, in order."""

    def free_many(self, block_ids: Iterable[int]) -> None:
        """`free` each of `block_ids`, in order."""
        for block_id in block_ids:
            self.free(block_id)

    @abstractmethod
    def free(self, block_id: int) -> None:
        """Drop one share of `block_id`."""

    # ----------------------------- block runs ------------------------------ #
    # Whole runs of the calls above (ATOM_KV_BLOCK_RUNS), each with the outcome
    # of the calls made one by one. The defaults suit any pool.
    def report_eviction_runs(
        self, reporter: Callable[[], Callable[[list[int]], None] | None]
    ) -> None:
        """Offer the pool a way to report a run of evictions in one call.
        `reporter()` gives a callable that does what `on_evict` of each hash
        in turn would, or None while only `on_evict` itself will do."""

    def take_prepared(self, count: int) -> list[int]:
        """Up to `count` blocks for fresh content out of what `prepare` already
        got, as `pop` and `allocate` would hand them out one by one. May be
        short, or empty: the caller takes the rest that way."""
        return []

    def publish_received(
        self,
        block_ids: Sequence[int],
        hashes: Sequence[int],
        token_ids: array.array,
        start: int,
        block_size: int,
    ) -> int:
        """Index held blocks a P/D push filled: `block_ids[i]` under
        `hashes[i]`, for the `block_size` tokens of `token_ids` from
        `start + i * block_size` on. A block whose hash is indexed already only
        takes the name. Returns the position of the first one whose tokens are
        not those indexed under its hash (it and the rest are left as they
        were), or -1."""
        for i, (block_id, h) in enumerate(zip(block_ids, hashes, strict=True)):
            tokens = token_ids[start : start + block_size]
            start += block_size
            block = self.block(block_id)
            indexed = self.lookup(h)
            if indexed == -1:
                self.publish(block_id, h, tokens)
                block.received = True
            elif self.block(indexed).token_ids != tokens:
                return i
            else:
                block.update(h, tokens)
        return -1

    # ------------------------------ raw units ------------------------------ #
    @abstractmethod
    def reserve_units(self, count: int, owner: Hashable) -> list[int] | None: ...

    @abstractmethod
    def release_units(self, unit_ids: Iterable[int], owner: Hashable) -> None: ...

    @abstractmethod
    def rekey_units(
        self, unit_ids: Iterable[int], old_owner: Hashable, new_owner: Hashable
    ) -> None: ...

    def spill_units(
        self, unit_ids: Iterable[int], owner: Hashable, keys: Sequence[int]
    ) -> bool:
        """Release `owner`'s raw units as an image kept under `keys`, one a
        unit (`carries_unit_images`); False, releasing nothing, where the pool
        cannot keep them."""
        return False

    def image_unit_slots(self, keys: Sequence[int]) -> list[int | None]:
        """The free block holding each image unit key here, or None."""
        return [None] * len(keys)

    def claim_image_units(
        self,
        keys: Sequence[int],
        owner: Hashable,
        pieces: Sequence[int] | None = None,
    ) -> list[int] | None:
        """Take an image's units still cached here back as raw units of
        `owner`, all or none; None where none are."""
        return None

    # ------------------------------ resizing ------------------------------- #
    @abstractmethod
    def extend(self, count: int) -> int:
        """Grow the pool by up to `count` blocks; returns how many it took."""

    @abstractmethod
    def retire_top(self) -> BlockRetirement | None:
        """Take the highest block id out of the pool, or None if it cannot."""

    # ------------------------------- sharing ------------------------------- #
    def fetch(
        self, hashes: Sequence[int], tokens_of: Callable[[int], array.array]
    ) -> int:
        """Make the longest leading run of `hashes` resident in this pool.

        `hashes` is a chain no local block is indexed under. A backend that
        shares content copies what other pools hold into free blocks of this
        one and indexes them, so the next `lookup` hits; the bytes are local
        before this returns. `tokens_of(i)` is the tokens `hashes[i]` stands
        for. Returns how many leading hashes are now resident.
        """
        return 0

    def fetch_async(
        self,
        owner: Hashable,
        hashes: Sequence[int],
        tokens_of: Callable[[int], array.array],
        image=None,
    ) -> bool:
        """Start making the leading run of `hashes` resident in the background,
        for `owner`. True while that copy is in flight (`fetch_pending`); its
        blocks are indexed by `poll_fetches` once it lands. `image`: images
        the copy may bring along (`carries_unit_images`), passed only where
        there are some."""
        return False

    def fetch_pending(self, owner: Hashable) -> bool:
        """Whether a background copy for `owner` is still in flight."""
        return False

    def fetch_size(self, owner: Hashable) -> int:
        """How many blocks `owner`'s background copy in flight was given;
        while its ask of other pools is still out (ATOM_POOL_ASK_ASYNC), the
        most it may be given."""
        return 0

    def fetch_image_units(self, owner: Hashable) -> int:
        """Of `fetch_size(owner)`, the blocks given to the units of an image
        the copy brings along (`fetch_async`'s `image`), which hold no KV;
        while its ask is still out, the most they may take."""
        return 0

    def ask_pending(self, owner: Hashable) -> bool:
        """Whether `owner`'s ask of other pools is still out
        (ATOM_POOL_ASK_ASYNC): its copy, if any, is not on its way yet."""
        return False

    def copy_ask_stats(self) -> dict[str, float]:
        """What `fetch_async` cost its caller's thread so far, cumulative:
        `asks` and those that copied nothing (`asks_empty`), the seconds spent
        asking what other pools hold (`probe_seconds`) and getting blocks to
        copy into (`grant_seconds`), and the seconds of the asks that copied
        nothing (`empty_seconds`). Empty for a pool that never copies. With
        ATOM_POOL_ASK_ASYNC the two RPCs run off the caller's thread: then
        `probe_seconds` and `grant_seconds` are the asks' submit and commit
        on it, and `offthread_probe_seconds` / `offthread_grant_seconds` the
        RPCs on the ask threads."""
        return {}

    def wait_fetch(self, owner: Hashable, timeout_s: float) -> bool:
        """Wait at most `timeout_s` for `owner`'s background copy to finish.
        True once none is in flight for it: landed or failed, either way
        `poll_fetches` has what to do with it."""
        return True

    def poll_fetches(self, new_pass: bool = True, hold_asks: bool = False) -> None:
        """Index what finished background copies brought in. Once per
        scheduling pass, before any prefix walk (`new_pass`), and again within
        a pass by a scheduler that waited for copies it had just started."""

    def release_landed(self, owner: Hashable) -> None:
        """Let go of blocks a landed background copy keeps held for `owner`
        until its admission (ATOM_POOL_COPY_KEEP_LANDED_S). A no-op where
        nothing is kept."""

    def reserve_for(self, owner: Hashable) -> None:
        """Hold what the copies of `owner` bring in from now on until
        `release_landed` (ATOM_POOL_RESERVE_PASSES)."""

    def held_for(self, owner: Hashable) -> int:
        """KV blocks held for `owner` since `reserve_for`: what landed and what
        its copy under way writes into."""
        return 0

    def came_short(self, owner: Hashable) -> bool:
        """Whether a copy for `owner` since `reserve_for` got fewer blocks than
        the other pools said they had, or landed fewer than it got."""
        return False

    def advance_asks(self) -> None:
        """Take in the answers of asks running off this thread
        (ATOM_POOL_ASK_ASYNC) and start the copies they allow. `poll_fetches`
        does it too; a no-op where asking is synchronous."""

    def on_async_done(self, callback: Callable[[], None]) -> None:
        """Have `callback` called, on any thread, each time an ask or a copy
        running off this thread ends: `poll_fetches` has something to take in.
        A no-op where nothing runs off this thread."""

    def cancel_fetch(self, owner: Hashable) -> None:
        """`owner` no longer needs its prefix: an ask of other pools still in
        flight for it starts no copy. A no-op where there is none."""

    def take_block_copies(self) -> tuple[tuple[int, int], ...]:
        """Whole-block copies (source id, destination id) the batch being
        built must run before its forward, taken once."""
        return ()

    def settle(self) -> None:
        """After the postprocess of a batch: what its copies moved is in place."""

    def flush(self) -> None:
        """Push any deferred bookkeeping to the backend. Cheap when idle."""

    def close(self) -> None:
        """Release what the pool holds outside this process."""


class KVPoolMemory(ABC):
    """Where the bytes of the paged pool come from."""

    #: Whether `allocate` shows up in this process's torch allocator statistics.
    #: `ModelRunner` checks its sizing against those only when it does.
    counted_by_torch: bool = True

    #: Whether other engine ranks can read and fill blocks of this pool.
    shares_blocks: bool = False

    #: Whether the pool has to be one allocation, addressed by offset (a
    #: backend that adopts it whole). A builder that allocates its arena in
    #: parts takes them all from one `allocate` then, and the state owner's
    #: per-request state rides at the end of the runner's (`ModelRunner.
    #: _carve_paged_pool`): what registers the allocation reaches nothing else.
    single_allocation: bool = True

    @abstractmethod
    def allocate(self, nbytes: int, device: torch.device) -> torch.Tensor:
        """A zero-filled `uint8` buffer of `nbytes` on `device`."""

    def bind_layout(
        self, buf: torch.Tensor, block_regions: Sequence[Any], num_blocks: int
    ) -> None:
        """Declare how `buf` divides into blocks.

        `block_regions` are the pool's `KVTransferRegion`s: block `i` of a
        region is `unit_bytes` at `base_addr + i * unit_bytes`. A backend that
        moves blocks itself needs this; one that does not ignores it.
        """

    def bind_transfer_layout(self, buf, transfer_tensors, num_blocks: int) -> None:
        """Bind the PAGE layout, retaining semantic identities when needed."""
        self.bind_layout(
            buf,
            transfer_tensors.block_regions if transfer_tensors is not None else (),
            num_blocks,
        )

    def writes_issued(self, cap: int | None = None) -> int | None:
        """Every write of one forward into the pool has been issued.

        Called by the runner on the thread and stream it issues them on, once
        per forward. Issued is not finished: the forward returns before the
        device is done. A backend that lets another process read or fill
        blocks needs to know when they are, and this is where it can find out
        (a device event recorded here completes after every earlier write).
        Also called before idle, after the scheduler's final metadata Apply.
        Return the recorded event's progress stamp, or None for a local pool.

        `cap`, passed only where the scheduler's pool fences pipeline progress
        (`KVBlockPool.fences_pipeline_progress`): the stamp the head flushed
        with the batch just issued, past which this stage may not report.
        """

    def close(self) -> None:
        """Release the buffer."""


def shared_pool_state_refusal(
    memory: KVPoolMemory, transfer: Any, state_builder: Any
) -> str | None:
    """Why per-request state moved by `transfer` cannot run over `memory`, a
    pool other ranks read and fill, or None.

    Another rank's block carries PAGE regions only. A state with nothing to
    hand over (MiniMax-M3's paged KV and index cache) needs none of it, and a
    bounded replay rebuilds the state below a hit. A copy-checkpointed state
    that holds only trailing positions (a DSpark draft window,
    `checkpoints_ride_shared_pool`) needs no more: every hit resumes at a
    boundary whose image this rank holds (`BlockManager._gated_hit`) or
    rebuilds the state from far enough back. Any other state would resume a
    block another rank handed over without the state behind it.
    """
    if not memory.shares_blocks or transfer.replays or transfer.kind == "none":
        return None
    if transfer.copies and getattr(
        state_builder, "checkpoints_ride_shared_pool", False
    ):
        return None
    return (
        "a pool shared across ranks needs encoder SWA bounded replay "
        "(--enable-encoder-swa-bounded-replay)"
    )


class LocalPoolMemory(KVPoolMemory):
    """The pool is a tensor this process allocates."""

    single_allocation = False

    def allocate(self, nbytes: int, device: torch.device) -> torch.Tensor:
        import torch

        return torch.zeros(nbytes, dtype=torch.uint8, device=device)


def make_block_pool(
    config,
    num_blocks: int,
    *,
    on_evict: Callable[[int], None] | None = None,
    on_remap: Callable[[int], None] | None = None,
    cache_policy: str = "lru",
    protected_ratio: float = 0.5,
    reserve_null_block: bool = False,
    kv_connector: Any = None,
) -> KVBlockPool:
    """The scheduler-side pool: the connector's if it provides one, else ATOM's."""
    if kv_connector is not None:
        pool = kv_connector.make_block_pool(
            config,
            num_blocks,
            on_evict=on_evict,
            on_remap=on_remap,
            cache_policy=cache_policy,
            protected_ratio=protected_ratio,
            reserve_null_block=reserve_null_block,
        )
        if pool is not None:
            return pool
    from atom.model_engine.block_pool import BlockPool

    return BlockPool(
        num_blocks,
        on_evict=on_evict,
        cache_policy=cache_policy,
        protected_ratio=protected_ratio,
        on_remap=on_remap,
        reserve_null_block=reserve_null_block,
    )


def make_pool_memory(config, rank: int = 0, kv_connector: Any = None) -> KVPoolMemory:
    """The runner-side memory provider: the connector's if any, else local."""
    if kv_connector is not None:
        memory = kv_connector.kv_pool_memory(config, rank)
        if memory is not None:
            return memory
    return LocalPoolMemory()
