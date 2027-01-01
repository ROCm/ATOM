# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""When a waiting request's prefix is copied in from other ranks' pools, and what
is held for the request until its admission. A block manager builds the one its
scheduler's prefill order names (`ArrivalOrder.prefix_copies`).

What is copied in lands in free cached blocks. With more requests waiting than
the pool can hold prefixes for, the next copies evict it before its request runs,
which computes it again. With `PoolReservations` a request first reserves all it
will need, or nothing: its prefix here is held, what is copied in is held as it
lands, and the blocks of its new tokens stay free, counted. No other waiting
request takes them. A running one may, where the engine decodes too: it comes
first, and the request waits, with what it holds, until there is room again.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, Any
from weakref import WeakKeyDictionary, WeakSet

from atom.model_engine.sequence import Sequence

if TYPE_CHECKING:
    from atom.model_engine.block_manager import BlockManager


class PrefixCopies:
    """Asks for each prefix once per cache seed, at its first walk, and holds
    nothing."""

    def __init__(self, block_manager: BlockManager) -> None:
        self.block_manager = block_manager
        self.kv = block_manager.kv
        self._asked: WeakKeyDictionary[Sequence, int] = WeakKeyDictionary()

    def before_walk(self, seq: Sequence) -> None:
        if self._asked.get(seq) != seq.cache_seed:
            self._asked[seq] = seq.cache_seed
            self.block_manager.fetch_shared_prefix(seq, self.kv.fetch_async)

    def is_pending(self, seq: Sequence) -> bool:
        """Whether `seq` waits for its copy; starts it on the first ask."""
        self.before_walk(seq)
        return self.kv.fetch_pending(seq.id)

    def kept_from(self, seq: Sequence, num_new_blocks: int) -> int:
        """Free blocks that `seq`, which needs `num_new_blocks`, may not take."""
        return 0

    def landed(self) -> None:
        """The index may have gained blocks: copies that finished, or what a
        forward computed."""

    def release(self, seq: Sequence) -> None:
        """`seq` has claimed its prefix at its admission, or is gone."""

    def clear(self) -> None:
        """The index is about to be cleared."""

    def stats(self) -> dict[str, int]:
        """For the pressure line."""
        return {}


@dataclass(slots=True)
class _Reservation:
    seq: Sequence
    num_blocks: int  # what its admission takes in all
    held: list[int]  # of them, its prefix blocks here, claimed for it
    falls_short: bool = False  # it needs more than that (`refuse`)
    # What `landed` last saw: the walk's list, and whether a copy was in flight.
    seen: tuple[list[int] | None, bool] = (None, False)


class PoolReservations(PrefixCopies):
    """Asks for a prefix when its request reserves, and only then
    (`prefill_order.ReservedOrder` says which do)."""

    def __init__(self, block_manager: BlockManager) -> None:
        super().__init__(block_manager)
        self._reservations: dict[Any, _Reservation] = {}
        # Those that reserve without holding anything (`refuse`).
        self._refused: WeakSet[Sequence] = WeakSet()

    def before_walk(self, seq: Sequence) -> None:
        pass

    def is_pending(self, seq: Sequence) -> bool:
        return not self.is_reserved(seq) or self.kv.fetch_pending(seq.id)

    def reserve(self, seq: Sequence) -> bool:
        """Reserve all `seq` needs and start copying what of its prefix other
        pools hold. False, with nothing changed, when there is no room for it
        beside what is free for the reservations made before."""
        bm = self.block_manager
        refused = seq in self._refused
        held = [] if refused else list(bm.cached_prefix_blocks(seq))
        num_blocks = bm.num_pool_blocks(len(seq)) + bm.draft_lookahead_blocks(len(seq))
        need = num_blocks - self.kv.count_used(held, len(held))
        kept = sum(map(self._to_take, self._reservations.values()))
        if not self.kv.has_free(need + kept):
            return False
        self.kv.claim_many(held)
        self._reservations[seq.id] = _Reservation(seq, num_blocks, held)
        if not refused:
            # The answer comes with a later poll, which cannot tell a media-seeded
            # chain: nothing of one is told to the event stream.
            ask = partial(self.kv.ask_async, reports_miss=seq.cache_seed == -1)
            bm.fetch_shared_prefix(seq, ask)
        return True

    def reserved(self) -> list[Sequence]:
        return [reservation.seq for reservation in self._reservations.values()]

    def ready(self) -> list[Sequence]:
        """Those reserved whose copy is here."""
        return [seq for seq in self.reserved() if not self.is_pending(seq)]

    def is_reserved(self, seq: Sequence) -> bool:
        return seq.id in self._reservations

    def num_new_tokens(self, seq: Sequence) -> int:
        """Tokens reserved `seq` has to compute, as far as is known: what other
        pools may hold counts until its copy is under way."""
        new_blocks = self._to_take(self._reservations[seq.id])
        return new_blocks * self.block_manager.hash_block_size

    def _to_take(self, reservation: _Reservation) -> int:
        """Blocks its admission has still to take from the free ones."""
        copying = self.kv.fetch_size(reservation.seq.id)
        return reservation.num_blocks - len(reservation.held) - copying

    def kept_from(self, seq: Sequence, num_new_blocks: int) -> int:
        # Those kept for others, once it needs more than its own keeps for it.
        own = self._reservations.get(seq.id)
        if own is not None:
            own.falls_short = num_new_blocks > self._to_take(own)
            if not own.falls_short:
                return 0
        return sum(
            self._to_take(other)
            for other in self._reservations.values()
            if other is not own
        )

    def landed(self) -> None:
        """Hold what is here of each prefix now, before anything can evict it:
        a copy for it may have landed, or another request computed a block of it
        anew, whose copy the index then names instead of the one held."""
        for reservation in self._reservations.values():
            seq = reservation.seq
            if seq in self._refused:
                continue
            ids = self.block_manager.cached_prefix_blocks(seq)
            is_copying = self.kv.fetch_size(seq.id) > 0
            walked, was_copying = reservation.seen
            if ids is walked and is_copying == was_copying:
                continue  # the memoised walk: no block of it moved
            reservation.seen = ids, is_copying
            if is_copying:
                # What is being copied is counted apart until it has landed.
                ids = ids[: len(reservation.held)]
            if ids != reservation.held:
                ids = list(ids)
                self.kv.claim_many(ids)
                self.kv.free_many(reversed(reservation.held))
                reservation.held = ids

    def drop(self, seq: Sequence) -> None:
        """Let go of all that is held for `seq`."""
        reservation = self._reservations.pop(seq.id, None)
        if reservation is not None:
            self.block_manager.drop_shared_prefix_ask(seq)
            self.kv.free_many(reversed(reservation.held))

    def release(self, seq: Sequence) -> None:
        self.drop(seq)
        self._refused.discard(seq)

    def clear(self) -> None:
        for reservation in list(self._reservations.values()):
            self.drop(reservation.seq)  # it holds the old content
        self._refused.clear()  # so did the hits they could not resume from

    def refuse(self, seq: Sequence) -> None:
        """Reserved `seq` was not admitted for want of room. When it resumes from
        less than it holds (no state for the whole hit), it needs new blocks
        beside those, and several such requests would keep each other out for
        good, each by what it holds. So it lets go, and when it reserves again it
        holds nothing and all its blocks are kept free for it. Any other waits
        with what it has."""
        reservation = self._reservations.get(seq.id)
        if reservation is not None and reservation.falls_short:
            self.drop(seq)
            self._refused.add(seq)

    def stats(self) -> dict[str, int]:
        reservations = self._reservations.values()
        return {
            "requests_reserved": len(reservations),
            "blocks_held_for_waiting": sum(len(r.held) for r in reservations),
            "blocks_kept_for_waiting": sum(map(self._to_take, reservations)),
        }
