# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""What a CPU state tier's retention policy shares: the order the tier evicts
in (`DemotedFirstLRU`), kept alike by the engine's `StateOffloadIndex` and the
worker codecs, and the base every policy derives (`StateRetention`)."""

from collections import OrderedDict
from collections.abc import Callable

#: Requests whose landed tier load a retention policy remembers until they are
#: released, and images outside the index whose resume count it keeps.
_RETENTION_CAP = 1 << 14


class DemotedFirstLRU:
    """Keys in eviction order: the demoted ones first, oldest demote first,
    then the rest least recently used first.

    The one order the CPU state tier evicts in, kept by the engine's
    `StateOffloadIndex` and by each worker's LMCache codec alike, so the two
    trim the same images. Two ordered dicts, a demoted key in both: every
    operation is O(1). Not thread-safe; a caller shared across threads holds
    its own lock around each call.
    """

    __slots__ = ("_demoted", "_lru")

    def __init__(self) -> None:
        self._lru: OrderedDict = OrderedDict()
        self._demoted: OrderedDict = OrderedDict()

    def __len__(self) -> int:
        return len(self._lru)

    def __contains__(self, key) -> bool:
        return key in self._lru

    def __iter__(self):
        """Every key, the next one evicted first. O(n): for tests and logs."""
        demoted = self._demoted
        yield from demoted
        yield from (key for key in self._lru if key not in demoted)

    def add(self, key) -> None:
        """Insert `key`, or store it again, at the warm end; not demoted."""
        self._lru.pop(key, None)
        self._lru[key] = None
        self._demoted.pop(key, None)

    def use(self, key) -> bool:
        """Move `key` to the warm end, no longer demoted; False if absent."""
        if key not in self._lru:
            return False
        self._lru.move_to_end(key)
        self._demoted.pop(key, None)
        return True

    def demote(self, key) -> bool:
        """Evict `key` before every key not demoted, after those demoted
        earlier; a repeat moves it behind them all, as the engine's index
        has (`DemoteSuperseded` sends a key's demote again only after a use
        it did not send). False if absent."""
        if key not in self._lru:
            return False
        self._demoted.pop(key, None)
        self._demoted[key] = None
        return True

    def discard(self, key) -> bool:
        """Drop `key`; False if absent."""
        if key not in self._lru:
            return False
        del self._lru[key]
        self._demoted.pop(key, None)
        return True

    def next_victim(self):
        """The key evicted next. Only called on a non-empty order."""
        return next(iter(self._demoted or self._lru))


class StateRetention:
    """A tier's retention policy on `StateOffloadIndex.retention`: what it is
    told, and what every policy needs to decide.

    It remembers the tier load each request resumed from until the request is
    released (`resumed_from`), and counts the resumes of each image, HBM
    restores and landed tier loads together (`is_shared`). The other events
    do nothing here. A tier that evicts by more than recency derives its own
    and installs it when its connector binds the block manager.
    """

    #: Whether this policy orders the tier's evictions (`demote`). A tier
    #: that evicts on its own leaves it False and ignores demotes.
    orders_evictions = False

    def __init__(self) -> None:
        # Requests and unindexed images remembered at once; a policy's own
        # bounds read it too.
        self._cap = _RETENTION_CAP
        # Request -> the tier image a load brought it, until it is released.
        self._loaded: OrderedDict = OrderedDict()
        # Resumes per image, whether or not the tier holds it yet. Oldest use
        # dropped first past the cap; an indexed image keeps its count.
        self._uses: OrderedDict[int, int] = OrderedDict()

    # -- index events ------------------------------------------------------
    def stored(self, index, h: int) -> None:
        """A store of `h` landed and `h` is indexed."""

    def forgotten(self, index, h: int) -> None:
        """`h` left the index: a failed load, a negative touch or the cap."""

    def load_offered(self, index, h: int) -> None:
        """A tier load of `h` was accepted; counted once it lands."""

    def load_landed(self, index, req_id, h: int) -> None:
        """`req_id`'s tier load of `h` landed."""
        h = int(h)
        self._loaded[req_id] = h
        # A load that settles after its request was released is never taken.
        while len(self._loaded) > self._cap:
            self._loaded.popitem(last=False)
        self._count_use(index, h)

    def restored(self, index, h: int) -> None:
        """A request resumed from HBM image `h`."""
        self._count_use(index, int(h))

    def touched(self, index, h: int) -> None:
        """A touch found `h` in the tier and moved it to the warm end."""

    def released(
        self, index, req_id, resumed: int, stored, is_shared, prompt_chain
    ) -> None:
        """See `StateOffloadIndex.on_release`."""

    def stats(self) -> dict[str, int]:
        """Counters for the periodic `state checkpoints:` line."""
        return {}

    def demote(self, index, h: int) -> bool:
        """Have the tier evict `h` before the images not demoted, where this
        policy orders its evictions (`orders_evictions`); False here."""
        return False

    def is_demoted(self, h: int) -> bool:
        """Whether this policy demoted `h` and it was not used since, sent
        to the workers or not; False here."""
        return False

    # -- for the policies --------------------------------------------------
    def resumed_from(self, req_id, resumed: int) -> int:
        """The image released request `req_id` resumed from: `resumed`, its
        HBM one, else the tier load that landed for it; -1 for none."""
        loaded = self._loaded.pop(req_id, -1)
        return int(loaded if resumed == -1 else resumed)

    def is_shared(self, h: int, hbm_shared: Callable[[int], bool]) -> bool:
        """Whether more than one request resumed from `h`: the HBM restores
        and tier loads counted here, or `hbm_shared(h)`, HBM's own record
        while it holds the image (`on_release`'s `is_shared`)."""
        return self._uses.get(h, 0) > 1 or bool(hbm_shared(h))

    def _count_use(self, index, h: int) -> None:
        self._uses[h] = self._uses.pop(h, 0) + 1
        # At most `len(index.hashes)` counts are indexed, so past this bound
        # one that is not always goes.
        while len(self._uses) > self._cap + len(index.hashes):
            old, uses = self._uses.popitem(last=False)
            if old in index.hashes:
                self._uses[old] = uses
