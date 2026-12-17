# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Opt-in scan-resistant eviction for LMCache's CPU tier.

``ATOM_SLRU`` (:class:`SLRUCachePolicy`) protects reused chunks. Its victim
search walks the probationary queue from the head and skips every chunk it
cannot evict (pinned by a lookup, or referenced by a retrieve or a store).
Nothing tells the policy when a pin goes, so those chunks are walked again by
every search, under LMCache's CPU-tier lock: a tier full while a backlog of
loads holds its chunks pinned -- those are the oldest chunks, at the head --
pays that whole backlog per evicted chunk, i.e. per chunk a save stores.

``ATOM_SLRU_PARK`` / ``ATOM_LRU_PARK`` (:class:`ParkingSLRUCachePolicy`, opt
in through ``LMCACHE_CACHE_POLICY``): a search moves a chunk it cannot evict
out of its queue into a parked set, in order, and looks at the parked set
again only every ``_RECHECK_EVERY`` searches, or when the queues have nothing
evictable left; parked chunks evictable by then go back to the head of the
queue they came from, in the order they were parked. A search then walks each
unevictable chunk about once, not once per evicted chunk. ``ATOM_LRU_PARK``
protects nothing: a hit makes a chunk the most recent, as LMCache's ``LRU``.
"""

from collections import OrderedDict
from typing import Any

from lmcache.v1.storage_backend.cache_policy.lru import LRUCachePolicy

# The parked set is looked at again once per this many victim searches: a
# parked chunk unpinned since waits at most this many searches to be a
# candidate again, and each search pays 1/this of the parked set.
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
        # Entries the victim searches examined, for diagnostics: a search that
        # walks pinned chunks shows here.
        self.scan_steps = 0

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

    def make_coldest(self, key: Any) -> None:
        """Put a chunk first in line for eviction, whichever queue held it: a
        lazy exclusive tier's copy of a chunk HBM holds again."""
        self._protected.pop(key, None)
        self._probationary[key] = None
        self._probationary.move_to_end(key, last=False)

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
        scanned = 0
        for queue in (self._probationary, self._protected):
            stale = []
            for key in queue:
                scanned += 1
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
        self.scan_steps += scanned
        return candidates


class ParkingSLRUCachePolicy(SLRUCachePolicy):
    """``SLRUCachePolicy`` whose victim search parks the chunks it cannot
    evict instead of walking them again on every search (module doc).

    ``protect=False`` is the plain LRU order (``ATOM_LRU_PARK``): every chunk
    stays in the probationary queue and a hit moves it to its tail.
    """

    def __init__(self, protect: bool = True) -> None:
        super().__init__()
        self._protect = bool(protect)
        # key -> the queue it was parked from (True: protected), park order.
        self._parked: OrderedDict[Any, bool] = OrderedDict()
        self._searches = 0

    def update_on_hit(self, key: Any, cache_dict: OrderedDict) -> None:
        self._parked.pop(key, None)
        if self._protect:
            super().update_on_hit(key, cache_dict)
            return
        LRUCachePolicy.update_on_hit(self, key, cache_dict)
        self._protected.pop(key, None)
        self._probationary[key] = None
        self._probationary.move_to_end(key)

    def update_on_put(self, key: Any) -> None:
        self._parked.pop(key, None)
        super().update_on_put(key)

    def make_coldest(self, key: Any) -> None:
        self._parked.pop(key, None)
        super().make_coldest(key)

    def update_on_force_evict(self, key: Any) -> None:
        self._parked.pop(key, None)
        super().update_on_force_evict(key)

    def _unpark(self, cache_dict: OrderedDict) -> None:
        """Return the parked chunks evictable now to the head of their queues,
        in park order; forget the ones the backend dropped."""
        back: list[tuple[Any, bool]] = []
        gone = []
        scanned = 0
        for key, protected in self._parked.items():
            scanned += 1
            cache = cache_dict.get(key)
            if cache is None:
                gone.append(key)
            elif cache.can_evict:
                back.append((key, protected))
        self.scan_steps += scanned
        for key in gone:
            del self._parked[key]
        for key, protected in reversed(back):
            del self._parked[key]
            queue = self._protected if protected else self._probationary
            queue[key] = None
            queue.move_to_end(key, last=False)

    def _search(self, cache_dict: OrderedDict, num_candidates: int, chosen=()) -> list:
        candidates = []
        scanned = 0
        for protected, queue in ((False, self._probationary), (True, self._protected)):
            stale = []
            parked = []
            for key in queue:
                scanned += 1
                cache = cache_dict.get(key)
                if cache is None:
                    stale.append(key)
                elif key in chosen:
                    continue
                elif cache.can_evict:
                    candidates.append(key)
                    if len(candidates) == num_candidates:
                        break
                else:
                    parked.append(key)
            for key in stale:
                queue.pop(key, None)
            for key in parked:
                del queue[key]
                self._parked[key] = protected
            if len(candidates) == num_candidates:
                break
        self.scan_steps += scanned
        return candidates

    def get_evict_candidates(
        self, cache_dict: OrderedDict, num_candidates: int = 1
    ) -> list:
        """As ``SLRUCachePolicy``'s, the chunks it cannot evict parked."""
        if num_candidates <= 0:
            return []
        self._searches += 1
        if self._parked and self._searches >= _RECHECK_EVERY:
            self._searches = 0
            self._unpark(cache_dict)
        candidates = self._search(cache_dict, num_candidates)
        if len(candidates) < num_candidates and self._parked:
            # Nothing evictable left in the queues: whatever a parked chunk's
            # pin let go of since is the next victim.
            self._searches = 0
            self._unpark(cache_dict)
            candidates += self._search(
                cache_dict, num_candidates - len(candidates), set(candidates)
            )
        return candidates


def register_slru_policy() -> None:
    """Register ATOM_SLRU (and the parking ATOM_SLRU_PARK / ATOM_LRU_PARK)
    through LMCache's public policy registry."""
    from lmcache.v1.storage_backend.cache_policy import POLICY_MAPPING

    POLICY_MAPPING["ATOM_SLRU"] = SLRUCachePolicy
    POLICY_MAPPING["ATOM_SLRU_PARK"] = ParkingSLRUCachePolicy
    POLICY_MAPPING["ATOM_LRU_PARK"] = _ParkingLRUCachePolicy


class _ParkingLRUCachePolicy(ParkingSLRUCachePolicy):
    """``ATOM_LRU_PARK``: ``ParkingSLRUCachePolicy(protect=False)`` under a
    name LMCache's registry can construct without arguments."""

    def __init__(self) -> None:
        super().__init__(protect=False)
