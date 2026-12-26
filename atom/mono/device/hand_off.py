# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Reader visibility for data exchanged through GPU memory.

- ``WITHIN_LAUNCH`` reaches CTAs on this GPU across XCDs. Device scope
  bypasses per-XCD caches that can hold data from an earlier launch.
- ``ACROSS_RANKS`` reaches peer CTAs over XGMI at system scope.
- ``ACROSS_LAUNCHES`` relies on the launch boundary for visibility and
  uses the default cache policy.

Announce in-launch writes with a primitive that drains the stores, such as
``sync.publish``, ``pending_floor_queue.signal_arrival`` or ``post_arrival``.
The drain orders the writes. The cache policy determines who can see them.
Default stores on gfx12 can be visible only to the writer's CU.

Use ``store_hand_off`` and ``load_hand_off`` (or their ``_at`` variants) at
the same reader scope. Reading a neighboring word before publication can
cache a stale line. The announcement alone does not invalidate it. A
default load needs an intervening acquire that invalidates the line, as
for pending floor outputs. ``store_for`` and ``load_for`` also accept a
reader in a later launch. Direct copies into LDS bypass VGPR staging.
The DMA aux operand carries the reader's cache policy (``access.cache``).
"""

from typing import NamedTuple

import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr.typing import Float32, Int32, T

from atom.mono.device.queue import word
from atom.mono.device.target import CachePolicy, cache_policy


class HandOffAccess(NamedTuple):
    """A hand-off's reader, as the cache policy its stores and
    loads take."""

    policy: CachePolicy

    @property
    def cache(self) -> int:
        """A buffer access's cache modifier (`target.cache_policy`)."""
        return cache_policy(self.policy)


WITHIN_LAUNCH = HandOffAccess(CachePolicy.DEVICE)
ACROSS_RANKS = HandOffAccess(CachePolicy.SYSTEM)
ACROSS_LAUNCHES = HandOffAccess(CachePolicy.DEFAULT)


def store_hand_off(access: HandOffAccess, value, resource, offset):
    """``value`` into word ``offset`` of the buffer resource ``resource``, for
    a reader of the writer's launch (``access`` `WITHIN_LAUNCH` or
    `ACROSS_RANKS`): announced by a primitive that drains it (module doc)."""
    assert access in (WITHIN_LAUNCH, ACROSS_RANKS), access
    bo.buffer_store(value, resource, offset, cache_modifier=access.cache)


#: Sync scopes for `load_hand_off_at` and `store_hand_off_at`.
_SYNC_SCOPES = {
    CachePolicy.DEVICE: fx.rocdl.SyncScope.Agent,
    CachePolicy.SYSTEM: fx.SyncScope.System,
}


def load_hand_off_at(access: HandOffAccess, addr):
    """Load a published i32 through each lane's own global address."""
    assert access in (WITHIN_LAUNCH, ACROSS_RANKS), access
    return Int32(
        fx.generic_load(
            word(addr),
            memory_order=fx.AtomicOrdering.Monotonic,
            syncscope=_SYNC_SCOPES[access.policy],
        )
    )


def store_hand_off_at(access: HandOffAccess, value, addr):
    """The i32 ``value`` at the lane's own 64-bit ``addr``, for a reader of
    the writer's launch (``access`` `WITHIN_LAUNCH` or `ACROSS_RANKS`): a
    relaxed atomic store at the reader's scope, which the memory model gives
    the policy's cache bits (`store_hand_off`'s through a buffer resource);
    announced by a primitive that drains it (module doc)."""
    assert access in (WITHIN_LAUNCH, ACROSS_RANKS), access
    fx.generic_store(
        fx.inttoptr(fx.PointerType.get(T.i32, fx.AddressSpace.Global, 4), addr),
        Int32(value),
        memory_order=fx.AtomicOrdering.Monotonic,
        syncscope=_SYNC_SCOPES[access.policy],
    )


def store_for(access: HandOffAccess, value, resource, offset):
    """``value`` into word ``offset`` of the buffer resource ``resource`` for
    the reader ``access`` names: a later launch's at the target's default
    policy, the launch boundary making it seen; a reader of the writer's
    launch's by `store_hand_off`."""
    if access == ACROSS_LAUNCHES:
        bo.buffer_store(value, resource, offset)
    else:
        store_hand_off(access, value, resource, offset)


def load_hand_off(
    access: HandOffAccess,
    resource,
    offset,
    vec_width: int,
    soffset_bytes=None,
    *,
    dtype=None,
):
    """``vec_width`` elements (i32 by default) from element ``offset`` of
    ``resource`` (past ``soffset_bytes``, a scalar byte offset, where given),
    a hand-off of a writer of the reader's launch (``access``
    `WITHIN_LAUNCH` or `ACROSS_RANKS`), read past the primitive that
    announced it (module doc)."""
    assert access in (WITHIN_LAUNCH, ACROSS_RANKS), access
    return bo.buffer_load(
        resource,
        offset,
        vec_width=vec_width,
        dtype=T.i32 if dtype is None else dtype,
        cache_modifier=access.cache,
        soffset_bytes=soffset_bytes,
    )


def load_for(
    access: HandOffAccess,
    resource,
    offset,
    vec_width: int,
    soffset_bytes=None,
    *,
    dtype=None,
):
    """Read elements (i32 by default) at the reader's scope. The vector
    offset counts elements and the optional scalar offset counts bytes."""
    if access == ACROSS_LAUNCHES:
        return bo.buffer_load(
            resource,
            offset,
            vec_width=vec_width,
            dtype=T.i32 if dtype is None else dtype,
            soffset_bytes=soffset_bytes,
        )
    return load_hand_off(
        access, resource, offset, vec_width, soffset_bytes, dtype=dtype
    )


def word_runs(count: int):
    """``(first, words)`` of ``count`` consecutive words moved in accesses of
    4, 2 and 1 words, in order without padding."""
    e = 0
    while e < count:
        words = 4 if count - e >= 4 else (2 if count - e >= 2 else 1)
        yield e, words
        e += words


def load_word_run(access: HandOffAccess, resource, first, count: int):
    """Read a complete run of words using the reader's cache policy."""
    words = []
    for e, words_per_load in word_runs(count):
        word_offset = first if e == 0 else first + e
        v = load_for(access, resource, word_offset, words_per_load)
        if const_expr(words_per_load == 1):
            words.append(Int32(v))
        else:
            v = fx.Vector(v)
            words += [Int32(v[k]) for k in range_constexpr(words_per_load)]
    return words


def words_as_f32(words):
    """Reinterpret each 32-bit word as a float without changing its bits."""
    return [w.bitcast(Float32) for w in words]
