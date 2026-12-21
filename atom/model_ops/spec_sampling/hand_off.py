# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""How the lossless sampling kernels hand data to a reader: the reader names
the cache policy a hand-off's stores and loads take (`HandOffAccess`).

- `WITHIN_LAUNCH`: another CTA of the writer's launch, on the same GPU --
  device scope, past the per-XCD caches, which may hold the line from an
  earlier launch.
- `ACROSS_RANKS`: a TP peer's CTA of the same launch, over XGMI -- system
  scope.
- `ACROSS_LAUNCHES`: a later launch -- the target's default; the launch
  boundary makes every store seen.

A hand-off read while its writer's launch runs is announced past its stores
by a primitive that drains them (`sync.publish`,
`pending_floor_queue.signal_arrival` / `post_arrival`): the drain orders
the stores, the policy makes them seen at the reader's scope. Its stores go
through `store_hand_off`, which takes only the two in-launch readers, so a
store at the default policy (CU scope on gfx12) cannot announce data to
another CTA. Its loads take the reader's policy too: `load_hand_off` reads a
buffer resource's words at it, `ops.ld_dev` a word at device scope alike. A
load at the default policy (CU scope) may hit a line the reader's CU cached
before the stores landed (a word beside it read earlier in the launch), and
nothing past the announcement invalidates it; a plain load reads a hand-off
only past an acquire that does (`pending_floor_queue`'s finished outputs).
"""

from typing import NamedTuple

from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr.typing import T

from atom.mono.device.target import CachePolicy, cache_policy


class HandOffAccess(NamedTuple):
    """A hand-off's reader (module doc), as the cache policy its stores and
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


def load_hand_off(
    access: HandOffAccess, resource, offset, vec_width: int, soffset_bytes=None
):
    """``vec_width`` words from word ``offset`` of the buffer resource
    ``resource`` (past ``soffset_bytes``, a scalar byte offset, where given),
    a hand-off of a writer of the reader's launch (``access``
    `WITHIN_LAUNCH` or `ACROSS_RANKS`), read past the primitive that
    announced it (module doc)."""
    assert access in (WITHIN_LAUNCH, ACROSS_RANKS), access
    return bo.buffer_load(
        resource,
        offset,
        vec_width=vec_width,
        dtype=T.i32,
        cache_modifier=access.cache,
        soffset_bytes=soffset_bytes,
    )
