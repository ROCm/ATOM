# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Opt-in eviction policies for LMCache's CPU tier, chosen by its cache_policy.

``ATOM_SLRU`` (:class:`SLRUCachePolicy`) keeps reused chunks over single-use ones.

``ATOM_SLRU_PARK`` and ``ATOM_LRU_PARK`` (:class:`ParkingSLRUCachePolicy`) bound
what a victim search costs while many chunks are pinned. LMCache searches once
per chunk a full tier stores, under the tier's lock, and does not tell the policy
when a pin goes. Loads that wait in a queue pin the oldest chunks, so a search
from the cold end walks all of them again for every chunk stored.
"""

from collections import OrderedDict
from typing import Any

from atom.kv_transfer.offload._lmcache_compat import import_inprocess

LRUCachePolicy = import_inprocess(
    "lmcache.v1.storage_backend.cache_policy.lru",
    "lmcache.inprocess.v1.storage_backend.cache_policy.lru",
    "LRUCachePolicy",
)

# Victim searches between two looks at the parked chunks. A parked chunk that is
# unpinned is a candidate again within this many searches, and one search pays
# 1/this of the parked set on average.
_RECHECK_EVERY = 64


class SLRUCachePolicy(LRUCachePolicy):
    """Protect reused chunks; single-use chunks compete in probationary LRU.

    Protection covers at most half the resident chunks. ATOM M3 PAGE chunks
    have a fixed byte size, so this also bounds the protected byte budget.
    The CPU backend owns synchronization and calls these methods under its
    cache lock. A pinned or referenced chunk is never an eviction candidate.
    """

    def __init__(self) -> None:
        super().__init__()
        self._probationary: OrderedDict[Any, None] = OrderedDict()
        self._protected: OrderedDict[Any, None] = OrderedDict()

    def update_on_hit(self, key: Any, cache_dict: OrderedDict) -> None:
        """Promote a reused chunk and age out excess protection."""
        super().update_on_hit(key, cache_dict)
        self._probationary.pop(key, None)
        self._protected[key] = None
        self._protected.move_to_end(key)
        while len(self._protected) > len(cache_dict) // 2:
            demoted, _ = self._protected.popitem(last=False)
            self._probationary[demoted] = None

    def update_on_put(self, key: Any) -> None:
        """Admit new data without displacing protected data's priority."""
        super().update_on_put(key)
        self._protected.pop(key, None)
        self._probationary[key] = None
        self._probationary.move_to_end(key)

    def update_on_force_evict(self, key: Any) -> None:
        """Forget a chunk explicitly removed by the storage backend."""
        self._probationary.pop(key, None)
        self._protected.pop(key, None)

    def get_evict_candidates(
        self, cache_dict: OrderedDict, num_candidates: int = 1
    ) -> list:
        """Choose from probation without scanning the protected segment.

        Normal pressure removals do not issue a policy callback. Drop stale
        keys lazily, but retain selected candidates until they are actually
        removed: a caller may retry or decide not to evict them. With evictable
        probationary entries this is amortized O(1) per victim; pinned entries
        still require scanning because pin changes have no policy callback.
        """
        if num_candidates <= 0:
            return []
        candidates = []
        for queue in (self._probationary, self._protected):
            stale = []
            for key in queue:
                cache = cache_dict.get(key)
                if cache is None:
                    stale.append(key)
                elif cache.can_evict:
                    candidates.append(key)
                    if len(candidates) == num_candidates:
                        break
            for key in stale:
                queue.pop(key, None)
            if len(candidates) == num_candidates:
                break
        return candidates


class ParkingSLRUCachePolicy(SLRUCachePolicy):
    """``SLRUCachePolicy`` that does not walk pinned chunks on every search.

    A search moves each chunk it cannot evict from its queue to a parked set,
    and looks at that set again every ``_RECHECK_EVERY`` searches, or at once
    when the queues hold too few candidates. Parked chunks that are evictable by
    then return to the cold end of their queue in the order they were parked.
    While pins hold, the victims and their order are ``SLRUCachePolicy``'s. A
    parked chunk does not count toward the protected half until it returns.
    """

    def __init__(self) -> None:
        super().__init__()
        # In park order; the value is whether the chunk was protected.
        self._parked: OrderedDict[Any, bool] = OrderedDict()
        self._searches = 0

    def update_on_hit(self, key: Any, cache_dict: OrderedDict) -> None:
        self._parked.pop(key, None)
        super().update_on_hit(key, cache_dict)

    def update_on_put(self, key: Any) -> None:
        self._parked.pop(key, None)
        super().update_on_put(key)

    def update_on_force_evict(self, key: Any) -> None:
        self._parked.pop(key, None)
        super().update_on_force_evict(key)

    def get_evict_candidates(
        self, cache_dict: OrderedDict, num_candidates: int = 1
    ) -> list:
        """``SLRUCachePolicy``'s candidates, with the unevictable chunks parked."""
        if num_candidates <= 0:
            return []
        self._searches += 1
        if self._searches >= _RECHECK_EVERY:
            self._unpark(cache_dict)
        candidates = self._search(cache_dict, num_candidates)
        if len(candidates) < num_candidates and self._parked:
            self._unpark(cache_dict)
            candidates = self._search(cache_dict, num_candidates)
        return candidates

    def _search(self, cache_dict: OrderedDict, num_candidates: int) -> list:
        """Walk the queues from the cold end, parking what cannot be evicted."""
        candidates = []
        for protected, queue in ((False, self._probationary), (True, self._protected)):
            stale, unevictable = [], []
            for key in queue:
                cache = cache_dict.get(key)
                if cache is None:
                    stale.append(key)
                elif not cache.can_evict:
                    unevictable.append(key)
                else:
                    candidates.append(key)
                    if len(candidates) == num_candidates:
                        break
            for key in stale:
                del queue[key]
            for key in unevictable:
                del queue[key]
                self._parked[key] = protected
            if len(candidates) == num_candidates:
                break
        return candidates

    def _unpark(self, cache_dict: OrderedDict) -> None:
        """Return the parked chunks that are evictable now to the cold end of
        their queues, and drop those the backend removed."""
        self._searches = 0
        # Backwards, so that the first one parked ends up coldest.
        for key, protected in reversed(list(self._parked.items())):
            cache = cache_dict.get(key)
            if cache is not None and not cache.can_evict:
                continue
            del self._parked[key]
            if cache is not None:
                queue = self._protected if protected else self._probationary
                queue[key] = None
                queue.move_to_end(key, last=False)


class ParkingLRUCachePolicy(ParkingSLRUCachePolicy):
    """LMCache's ``LRU`` order with parking: a hit protects nothing, it makes the
    chunk the most recent one."""

    def update_on_hit(self, key: Any, cache_dict: OrderedDict) -> None:
        super().update_on_hit(key, cache_dict)
        self._protected.pop(key, None)
        self._probationary[key] = None
        self._probationary.move_to_end(key)


def register_slru_policy() -> None:
    """Register ATOM's policies through LMCache's public policy registry."""
    POLICY_MAPPING = import_inprocess(
        "lmcache.v1.storage_backend.cache_policy",
        "lmcache.inprocess.v1.storage_backend.cache_policy",
        "POLICY_MAPPING",
    )

    POLICY_MAPPING["ATOM_SLRU"] = SLRUCachePolicy
    POLICY_MAPPING["ATOM_SLRU_PARK"] = ParkingSLRUCachePolicy
    POLICY_MAPPING["ATOM_LRU_PARK"] = ParkingLRUCachePolicy
