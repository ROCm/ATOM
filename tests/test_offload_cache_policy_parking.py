# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The CPU tier's victim search past chunks it cannot evict
(`atom.kv_transfer.offload.cache_policy`).

LMCache calls ``get_evict_candidates`` under its CPU-tier lock once per chunk a
full tier stores. ``ATOM_SLRU`` walks every pinned or referenced chunk ahead of
the first evictable one on each call; ``ATOM_SLRU_PARK`` / ``ATOM_LRU_PARK``
park them. Runs against LMCache's own ``LRUCachePolicy`` where LMCache is
installed, else against a stand-in of the two methods the policies call, loaded
under a private module name so no ``atom`` module is bound to it.
"""

import importlib.util
import sys
import time
import types
from collections import OrderedDict
from pathlib import Path
from types import SimpleNamespace

import pytest

import atom


def _policy_module():
    try:
        import lmcache.v1.storage_backend.cache_policy.lru  # noqa: F401
    except ImportError:
        pass
    else:
        from atom.kv_transfer.offload import cache_policy

        return cache_policy

    class LRUCachePolicy:  # LMCache's base, as far as the policies use it
        def update_on_hit(self, key, cache_dict):
            cache_dict.move_to_end(key)

        def update_on_put(self, key):
            pass

    names = [
        "lmcache",
        "lmcache.v1",
        "lmcache.v1.storage_backend",
        "lmcache.v1.storage_backend.cache_policy",
        "lmcache.v1.storage_backend.cache_policy.lru",
    ]
    saved = {name: sys.modules.get(name) for name in names}
    try:
        for name in names:
            sys.modules[name] = types.ModuleType(name)
        sys.modules[names[-1]].LRUCachePolicy = LRUCachePolicy
        path = (
            Path(atom.__file__).parent / "kv_transfer" / "offload" / "cache_policy.py"
        )
        spec = importlib.util.spec_from_file_location("_cache_policy_under_test", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        for name, module_ in saved.items():
            if module_ is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module_


cp = _policy_module()


def _tier(policy, n):
    cache = OrderedDict()
    for key in range(n):
        cache[key] = SimpleNamespace(can_evict=True)
        policy.update_on_put(key)
    return cache


def _evict(policy, cache, new_key):
    (victim,) = policy.get_evict_candidates(cache)
    del cache[victim]  # a pressure removal: no policy callback
    cache[new_key] = SimpleNamespace(can_evict=True)
    policy.update_on_put(new_key)
    return victim


@pytest.mark.parametrize(
    "parking", [cp.ParkingSLRUCachePolicy, cp._ParkingLRUCachePolicy]
)
def test_parking_evicts_what_slru_evicts_while_pins_hold(parking):
    """Pins that never go: the same victims, in the same order."""
    base, park = cp.SLRUCachePolicy(), parking()
    cache_a, cache_b = _tier(base, 200), _tier(park, 200)
    for key in range(0, 60, 3):  # pinned among the coldest
        cache_a[key].can_evict = cache_b[key].can_evict = False
    victims_a = [_evict(base, cache_a, 1000 + i) for i in range(150)]
    victims_b = [_evict(park, cache_b, 1000 + i) for i in range(150)]
    assert victims_a == victims_b
    assert all(cache_b[key] for key in range(0, 60, 3))


def test_a_pinned_backlog_is_walked_once_not_once_per_victim():
    pinned, victims = 5000, 1000
    base, park = cp.SLRUCachePolicy(), cp.ParkingSLRUCachePolicy()
    timings = {}
    for name, policy in (("ATOM_SLRU", base), ("ATOM_SLRU_PARK", park)):
        cache = _tier(policy, pinned + 2 * victims)
        for key in range(pinned):  # the oldest chunks, pinned by queued loads
            cache[key].can_evict = False
        t0 = time.perf_counter()
        for i in range(victims):
            assert _evict(policy, cache, 10**6 + i) >= pinned
        timings[name] = time.perf_counter() - t0
    # SLRU walks the backlog per victim; parking walks it once, then 1/64 of
    # it per victim at each recheck.
    assert base.scan_steps >= pinned * victims
    assert (
        park.scan_steps <= pinned * (1 + victims // cp._RECHECK_EVERY + 1) + 2 * victims
    )
    print(
        f"\n{pinned} pinned, {victims} victims: ATOM_SLRU {base.scan_steps} entries "
        f"{timings['ATOM_SLRU'] * 1e3:.1f} ms; ATOM_SLRU_PARK {park.scan_steps} "
        f"entries {timings['ATOM_SLRU_PARK'] * 1e3:.1f} ms"
    )


def test_an_unpinned_parked_chunk_is_a_victim_again_at_the_next_recheck():
    policy = cp.ParkingSLRUCachePolicy()
    cache = _tier(policy, 300)
    cache[0].can_evict = False
    assert _evict(policy, cache, 1000) == 1 and 0 in policy._parked
    cache[0].can_evict = True  # its load finished: unpinned
    victims = []
    while 0 not in victims:
        victims.append(_evict(policy, cache, 2000 + len(victims)))
    # Within one recheck period, and then as the coldest it was: the next
    # victim after the recheck.
    assert len(victims) < cp._RECHECK_EVERY
    assert victims[:-1] == list(range(2, 2 + len(victims) - 1))
    assert not policy._parked


def test_parked_chunks_come_back_once_the_queues_have_nothing_left():
    policy = cp.ParkingSLRUCachePolicy()
    cache = _tier(policy, 4)
    for value in cache.values():
        value.can_evict = False
    assert policy.get_evict_candidates(cache) == []
    assert len(policy._parked) == 4
    cache[2].can_evict = cache[3].can_evict = True
    assert policy.get_evict_candidates(cache, 2) == [2, 3]
    assert list(policy._parked) == [0, 1]


def test_callbacks_take_a_chunk_off_the_parked_set():
    policy = cp.ParkingSLRUCachePolicy()
    cache = _tier(policy, 6)
    for key in range(4):
        cache[key].can_evict = False
    policy.get_evict_candidates(cache)
    assert list(policy._parked) == [0, 1, 2, 3]
    policy.update_on_hit(0, cache)  # retrieved: protected now
    policy.update_on_put(1)
    policy.make_coldest(2)
    del cache[3]
    policy.update_on_force_evict(3)
    assert not policy._parked
    assert 0 in policy._protected and 1 in policy._probationary
    assert next(iter(policy._probationary)) == 2


def test_lru_park_protects_nothing():
    policy = cp._ParkingLRUCachePolicy()
    cache = _tier(policy, 4)
    policy.update_on_hit(0, cache)
    policy.update_on_hit(1, cache)
    assert not policy._protected
    assert list(policy._probationary) == [2, 3, 0, 1]
    assert policy.get_evict_candidates(cache, 4) == [2, 3, 0, 1]


def test_slru_counts_its_scan_without_changing_its_choice():
    policy = cp.SLRUCachePolicy()
    cache = _tier(policy, 4)
    cache[0].can_evict = False
    assert policy.get_evict_candidates(cache) == [1]
    assert policy.scan_steps == 2
    assert 0 in policy._probationary  # still walked by the next search
