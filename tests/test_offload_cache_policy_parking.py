# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""ATOM_SLRU_PARK / ATOM_LRU_PARK: a victim search past chunks it cannot evict.

Runs without LMCache too: the policies are loaded on a stand-in of the base class
and of the registry, the two things they take from it. tests/
test_offload_cache_policy.py covers ATOM_SLRU against LMCache itself."""

import importlib.util
import sys
from collections import OrderedDict
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from atom.kv_transfer.offload import config as offload_config

CACHE_POLICY = "atom.kv_transfer.offload.cache_policy"
REGISTRY = "lmcache.v1.storage_backend.cache_policy"


class LRUCachePolicy:
    """LMCache's base class, as far as the policies call it."""

    def update_on_hit(self, key, cache_dict):
        cache_dict.move_to_end(key)

    def update_on_put(self, key):
        pass


def _module(name, **attrs):
    module = ModuleType(name)
    vars(module).update(attrs)
    return module


@pytest.fixture
def policies(monkeypatch):
    """The policy module on the stand-in, with an empty LMCache registry."""
    lru = _module(f"{REGISTRY}.lru", LRUCachePolicy=LRUCachePolicy)
    monkeypatch.setitem(sys.modules, lru.__name__, lru)
    registry = _module(REGISTRY, POLICY_MAPPING={})
    monkeypatch.setitem(sys.modules, REGISTRY, registry)
    path = Path(offload_config.__file__).with_name("cache_policy.py")
    spec = importlib.util.spec_from_file_location(CACHE_POLICY, path)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, CACHE_POLICY, module)
    spec.loader.exec_module(module)
    return module


class CountedCache(OrderedDict):
    """The backend's hot cache; ``visits`` counts the entries a search looks at."""

    visits = 0

    def get(self, key, default=None):
        self.visits += 1
        return super().get(key, default)


def _tier(policy, size, pinned=()):
    cache = CountedCache()
    for key in range(size):
        cache[key] = SimpleNamespace(can_evict=key not in pinned)
        policy.update_on_put(key)
    return cache


def _store(policy, cache, key):
    """Store one chunk in a full tier; returns the chunk evicted for it."""
    (victim,) = policy.get_evict_candidates(cache)
    del cache[victim]  # the backend's pressure removal, which issues no callback
    cache[key] = SimpleNamespace(can_evict=True)
    policy.update_on_put(key)
    return victim


@pytest.mark.parametrize("name", ["ParkingSLRUCachePolicy", "ParkingLRUCachePolicy"])
def test_victims_match_slru_while_pins_hold(policies, name):
    pinned = range(0, 60, 3)
    plain, parking = policies.SLRUCachePolicy(), getattr(policies, name)()
    plain_cache = _tier(plain, 200, pinned)
    parking_cache = _tier(parking, 200, pinned)
    want = [_store(plain, plain_cache, 1000 + i) for i in range(300)]
    got = [_store(parking, parking_cache, 1000 + i) for i in range(300)]
    assert got == want
    assert all(key in parking_cache for key in pinned)


def test_a_pinned_backlog_is_not_walked_for_every_victim(policies):
    pinned, victims = 2000, 640
    visits = {}
    for policy in (policies.SLRUCachePolicy(), policies.ParkingSLRUCachePolicy()):
        cache = _tier(policy, pinned + victims, range(pinned))
        for i in range(victims):
            assert _store(policy, cache, 10_000 + i) == pinned + i
        visits[type(policy)] = cache.visits
    assert visits[policies.SLRUCachePolicy] >= pinned * victims
    # The backlog once, then once per recheck; each victim itself and, at the
    # next search, its stale entry.
    walks = 1 + victims // policies._RECHECK_EVERY
    assert visits[policies.ParkingSLRUCachePolicy] <= pinned * walks + 2 * victims


def test_an_unpinned_chunk_is_a_victim_again_at_the_next_recheck(policies):
    policy = policies.ParkingSLRUCachePolicy()
    cache = _tier(policy, 300, pinned=(0, 1))
    assert _store(policy, cache, 1000) == 2
    cache[0].can_evict = cache[1].can_evict = True
    victims = [_store(policy, cache, 2000 + i) for i in range(70)]
    # The coldest again, in their old order, within one recheck period.
    at = victims.index(0)
    assert at < policies._RECHECK_EVERY
    assert victims[at : at + 2] == [0, 1]
    assert victims[:at] == list(range(3, 3 + at))


def test_parked_chunks_are_looked_at_as_soon_as_the_queues_run_dry(policies):
    policy = policies.ParkingSLRUCachePolicy()
    cache = _tier(policy, 4, pinned=range(4))
    assert policy.get_evict_candidates(cache) == []
    cache[2].can_evict = cache[3].can_evict = True
    assert policy.get_evict_candidates(cache, 2) == [2, 3]
    assert policy.get_evict_candidates(cache, 0) == []


def test_a_parked_chunk_that_is_hit_is_protected(policies):
    policy = policies.ParkingSLRUCachePolicy()
    cache = _tier(policy, 6, pinned=range(3))
    assert policy.get_evict_candidates(cache) == [3]  # parks 0, 1 and 2
    policy.update_on_hit(0, cache)
    policy.update_on_put(1)
    del cache[2]
    policy.update_on_force_evict(2)
    for entry in cache.values():
        entry.can_evict = True
    # 1 was stored again, so it is the newest; 0 was reused, so it goes last.
    assert policy.get_evict_candidates(cache, 6) == [3, 4, 5, 1, 0]


def test_a_parked_chunk_the_backend_removed_is_forgotten(policies):
    policy = policies.ParkingSLRUCachePolicy()
    cache = _tier(policy, 3, pinned=(0,))
    assert policy.get_evict_candidates(cache) == [1]
    del cache[0]
    assert policy.get_evict_candidates(cache, 3) == [1, 2]
    assert not policy._parked


def test_a_protected_chunk_returns_protected(policies):
    policy = policies.ParkingSLRUCachePolicy()
    cache = _tier(policy, 4)
    policy.update_on_hit(0, cache)
    for entry in cache.values():
        entry.can_evict = False
    assert policy.get_evict_candidates(cache) == []
    for entry in cache.values():
        entry.can_evict = True
    assert policy.get_evict_candidates(cache, 4) == [1, 2, 3, 0]


def test_lru_parking_protects_nothing(policies):
    policy = policies.ParkingLRUCachePolicy()
    cache = _tier(policy, 4, pinned=(0,))
    assert policy.get_evict_candidates(cache) == [1]
    policy.update_on_hit(0, cache)
    policy.update_on_hit(1, cache)
    cache[0].can_evict = True
    assert policy.get_evict_candidates(cache, 4) == [2, 3, 0, 1]


@pytest.mark.parametrize(
    ("configured", "name", "policy"),
    [
        ("ATOM_SLRU", "ATOM_SLRU", "SLRUCachePolicy"),
        (" atom_slru_park ", "ATOM_SLRU_PARK", "ParkingSLRUCachePolicy"),
        ("Atom_Lru_Park", "ATOM_LRU_PARK", "ParkingLRUCachePolicy"),
        ("LRU", "LRU", None),
    ],
)
def test_config_selects_and_registers_the_policy(
    policies, monkeypatch, configured, name, policy
):
    class LMCacheEngineConfig:
        @staticmethod
        def from_env():
            return SimpleNamespace(
                cache_policy=configured,
                lookup_server_worker_ids=None,
                local_cpu=True,
                max_local_cpu_size=1,
                local_disk=None,
                max_local_disk_size=0,
                enable_p2p=False,
                enable_pd=False,
            )

    engine_config = _module(
        "lmcache.v1.config", LMCacheEngineConfig=LMCacheEngineConfig
    )
    monkeypatch.setitem(sys.modules, engine_config.__name__, engine_config)
    cfg = offload_config.build_lmcache_config()
    mapping = sys.modules[REGISTRY].POLICY_MAPPING
    assert cfg.cache_policy == name
    if policy is None:
        assert not mapping
    else:
        assert type(mapping[cfg.cache_policy]()) is getattr(policies, policy)
