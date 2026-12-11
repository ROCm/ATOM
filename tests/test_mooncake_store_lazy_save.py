# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""``mooncake_store.save_policy: lazy`` (`mooncake_store.lazy`): the Store holds
only what the GPU prefix cache evicted.

The Store is `test_mooncake_store_offload`'s fake, with the master's read
leases added (`LeasedStore`): a lookup leases every group it finds for
`LEASE` seconds, during which none of the group's objects can be removed.
What the master itself does with leases -- that, and how they order its
eviction -- `test_mooncake_store_lazy_master` checks on a real one. The pool
is the real `BlockPool`, and the end-to-end tests drive the real `Scheduler`;
the workers are the Store's own over the fake GPU connector.
"""

# Pytest discovers these imported fixtures by their original names.
# ruff: noqa: F811

from __future__ import annotations

import copy
import math
import threading
import time
from types import SimpleNamespace

import pytest
from conftest import MockConfig
from test_mooncake_store_offload import (  # noqa: F401  # fixtures
    BYTES_PER_BLOCK,
    MASTER,
    METADATA,
    FakeCluster,
    FakeGPUConnector,
    FakeStore,
    _extra,
    aiter_arch,
    save_mode,
)
from test_mooncake_store_offload import _config as _store_config
from test_offload_lazy_save import (
    PP,
    _finish,
    _hold,
    _multi,
    _poll,
    _pp_head,
    _Producer,
    _seq,
)

from atom.kv_transfer.disaggregation.factory import KVConnectorFactory
from atom.kv_transfer.disaggregation.types import (
    ConnectorCompletion,
    KVConnectorOutput,
)
from atom.kv_transfer.offload import config as offcfg
from atom.kv_transfer.offload import lazy_save
from atom.kv_transfer.offload.chunked_scheduler import DENSE_PAGE_STORE_CHANNEL
from atom.kv_transfer.offload.kv_store import pool as pool_mod
from atom.kv_transfer.offload.kv_store.keys import chain_seed, chunk_hash_chain
from atom.kv_transfer.offload.lazy_save import LazyOffloadScheduler
from atom.kv_transfer.offload.mooncake_store import client as store_client
from atom.kv_transfer.offload.mooncake_store import config as store_config
from atom.kv_transfer.offload.mooncake_store import keys, taint
from atom.kv_transfer.offload.mooncake_store import lazy as lazy_mod
from atom.kv_transfer.offload.mooncake_store.config import (
    parse_mooncake_store_config,
    store_scheduler_class,
    store_worker_class,
)
from atom.kv_transfer.offload.mooncake_store.lazy import (
    LazyMooncakeStoreOffloadScheduler,
)
from atom.kv_transfer.offload.mooncake_store.pool import TransferSlotPool
from atom.kv_transfer.offload.mooncake_store.scheduler import (
    MooncakeStoreOffloadScheduler,
    monotonic_clock_id,
    prompt_chunk_hashes,
)
from atom.kv_transfer.offload.mooncake_store.worker import (
    MooncakeStoreOffloadConnector,
)
from atom.model_engine.block_pool import BlockPool
from atom.model_engine.scheduler import ScheduledBatchOutput, Scheduler
from atom.model_engine.sequence import Sequence, SequenceStatus
from atom.sampling_params import SamplingParams

BLOCK = 4  # tokens per KV block, and per Store chunk
STEP = 8  # max_num_batched_tokens: a demotion is two blocks
RESERVE = 4  # free blocks a demotion leaves: two demotions' worth
LEASE = 120.0  # the read lease the deployed master grants
SLOT = 4096  # one transfer slot


# --------------------------------------------------------------- the Store
class LeasedCluster(FakeCluster):
    """`FakeCluster` with the master's read leases: per master, when each
    group's lease ends (a key without a group is its own)."""

    def __init__(self) -> None:
        super().__init__()
        self.lease_s = LEASE
        self.leased_until: dict[str, dict[str, float]] = {}

    @staticmethod
    def now() -> float:
        return time.monotonic()

    def new_store(self) -> LeasedStore:
        store = LeasedStore(self)
        self.stores.append(store)
        return store


class LeasedStore(FakeStore):
    def setup(self, *args):
        rc = super().setup(*args)
        if rc == 0:
            self.leased_until = self.cluster.leased_until.setdefault(args[6], {})
        return rc

    def _group(self, key: str) -> str:
        return self.groups.get(key, key)

    def _leased(self, key: str) -> bool:
        return self.leased_until.get(self._group(key), -math.inf) > self.cluster.now()

    def batch_is_exist(self, keys):
        codes = super().batch_is_exist(keys)
        until = self.cluster.now() + self.cluster.lease_s
        for key, code in zip(keys, codes, strict=True):
            if code == 1 and key in self.objects:
                group = self._group(key)
                self.leased_until[group] = max(self.leased_until.get(group, 0), until)
        return codes

    def batch_remove(self, keys, force=False):
        self.calls.append(("remove", list(keys), force))
        codes = []
        for key in keys:
            if key not in self.objects:
                codes.append(store_client.OBJECT_NOT_FOUND)
            elif self._leased(key) and not force:
                codes.append(store_client.OBJECT_HAS_LEASE)
            else:
                self.objects.pop(key)
                self.groups.pop(key, None)
                codes.append(0)
        return codes


@pytest.fixture
def cluster(monkeypatch):
    monkeypatch.delenv("ATOM_STORE_ASYNC_RENEW", raising=False)
    monkeypatch.delenv("ATOM_OFFLOAD_LAZY_EXCLUSIVE", raising=False)
    monkeypatch.delenv("ATOM_OFFLOAD_LAZY_DUP_FIRST", raising=False)
    cluster = LeasedCluster()
    monkeypatch.setattr(store_client, "_new_distributed_store", cluster.new_store)
    monkeypatch.setattr(
        store_client,
        "_new_replicate_config",
        lambda group_ids: SimpleNamespace(group_ids=list(group_ids)),
    )
    monkeypatch.setattr(
        store_client,
        "_new_marker_config",
        lambda replicas: SimpleNamespace(replica_num=replicas, with_hard_pin=True),
    )
    monkeypatch.setattr(pool_mod, "_UNSETTLED_ALLOCATIONS", [])
    return cluster


@pytest.fixture
def clock(monkeypatch):
    """Every `time.monotonic()` of the process, advanced by hand: the
    scheduler's abandon and lease clocks, the lookup's `asked_at`, the fake
    master's leases and the workers' deadlines all read it."""
    now = [float(math.floor(time.monotonic()))]
    monkeypatch.setattr(lazy_save.time, "monotonic", lambda: now[0])
    return now


@pytest.fixture
def built():
    """Schedulers to close (their lookup threads) when the test ends."""
    schedulers = []
    yield schedulers
    for scheduler in schedulers:
        scheduler.close()


# --------------------------------------------------------------- helpers
def _lazy_config(*, pp=1, role="offload", **settings):
    settings = {"chunk_tokens": BLOCK, "save_policy": "lazy", **settings}
    return _store_config(
        role,
        pp=pp,
        extra=_extra(**settings),
        kv_cache_block_size=BLOCK,
        max_num_batched_tokens=STEP,
    )


def _lazy(built, blocks=300, *, pp=1, policy="slru", **settings):
    """The lazy scheduler over a `BlockPool` of `blocks`."""
    sched = LazyMooncakeStoreOffloadScheduler(_lazy_config(pp=pp, **settings))
    built.append(sched)
    sched._min_load_tokens = 0
    pool = BlockPool(blocks, cache_policy=policy)
    sched.bind_block_manager(SimpleNamespace(kv=pool, enable_prefix_caching=True))
    return sched, pool


def _cold(built, keyed, *, vacant=RESERVE, blocks=300, pp=1, **settings):
    """As `test_offload_lazy_save._cold`: a finished request's `keyed` blocks
    are the coldest free ones with content, behind `vacant` vacant ones; a
    running request holds the rest. Returns the scheduler, the pool, the
    finished request and its blocks, coldest first."""
    sched, pool = _lazy(built, blocks, pp=pp, **settings)
    seq = _seq(keyed)
    cold = _hold(pool, seq)[::-1]
    _hold(pool, _seq(blocks - keyed - vacant, base=10_000))
    _finish(sched, pool, seq)
    return sched, pool, seq, cold


def _digests(seq, n=None):
    hashes = prompt_chunk_hashes(seq, BLOCK)
    count = len(hashes) // keys.DIGEST_BYTES if n is None else n
    return [keys.chunk_digest(hashes, index) for index in range(count)]


def _demotions(meta):
    return [
        req
        for req in (meta.requests if meta else ())
        if str(req.req_id).startswith(
            LazyMooncakeStoreOffloadScheduler._DEMOTION_REQ_ID
        )
    ]


def _report(sched, reqs, ok=True):
    """The store terminals a demotion's workers report (TP- and PP-quorumed)."""
    operations = {req.save_operation for req in reqs}
    sched.process_completions(
        KVConnectorOutput(
            finished_saving=set(operations),
            connector_completions={
                ConnectorCompletion(DENSE_PAGE_STORE_CHANNEL, op, ok)
                for op in operations
            },
        )
    )


def _store_of(cluster):
    """The fake master's store that writes on behalf of the tests."""
    for store in cluster.stores:
        if store.setup_args and store.setup_args[6] == MASTER:
            return store
    store = cluster.new_store()
    assert store.setup("10.0.0.2", METADATA, 0, 0, "tcp", "", MASTER) == 0
    return store


def _put(cluster, sched, digests, *, ranks=None, world=1):
    """Put `digests`' objects of `ranks` (every rank) as workers would, each
    chunk's in its group."""
    store = _store_of(cluster)
    namespace = sched._namespace
    for digest in digests:
        group = keys.chunk_group_id(namespace, digest)
        for rank in range(world) if ranks is None else ranks:
            key = keys.rank_key_prefix(namespace, rank, world) + digest.hex()
            store.objects[key] = bytes(BYTES_PER_BLOCK)
            store.groups[key] = group


def _store_demotions(cluster, sched, reqs, *, world=1, ok=True):
    """What every rank's worker does for `reqs`, then their quorumed report."""
    if ok:
        for req in reqs:
            n = len(req.chunk_hashes) // keys.DIGEST_BYTES
            _put(
                cluster,
                sched,
                [keys.chunk_digest(req.chunk_hashes, i) for i in range(n)],
                world=world,
            )
    _report(sched, reqs, ok)


def _answered(sched, seq):
    """Send `seq`'s lookup and wait for the answer, as a prefetch would."""
    sched.prefetch_lookups([seq])
    lookup = sched._lookup_client
    with lookup.lock:
        future = lookup.pending.get(str(seq.id))
    if future is not None:
        future.result(timeout=5)


def _wait_answer(sched, seq):
    """Wait for the answer to `seq`'s query in flight, sending nothing."""
    lookup = sched._lookup_client
    with lookup.lock:
        future = lookup.pending.get(str(seq.id))
    assert future is not None, "no query in flight"
    future.result(timeout=5)


class _HeldQueries:
    """Hold the Store queries on the lookup thread until `release` is set, so a
    query stays in flight while a test looks."""

    def __init__(self, sched, monkeypatch) -> None:
        backend = sched._lookup_client.backend
        real = backend.lookup
        self.release = threading.Event()

        def lookup(seq, lookup_id=None):
            self.release.wait(5)
            return real(seq, lookup_id=lookup_id)

        monkeypatch.setattr(backend, "lookup", lookup)


def _matched(sched, seq, hbm_tokens):
    """`get_num_new_matched_tokens` after an admission probe of `hbm_tokens`."""
    seq.offload_hbm_probe_tokens = hbm_tokens
    if str(seq.id) not in sched._lookup_results and not sched._presences.get(
        str(seq.id)
    ):
        _answered(sched, seq)
    return sched.get_num_new_matched_tokens(seq)


def _exists_calls(cluster):
    return sum(
        1 for store in cluster.stores for call in store.calls if call[0] == "exists"
    )


# --------------------------------------------------------- configuration
def test_the_default_policy_is_eager_and_builds_the_eager_classes(cluster, built):
    config = _store_config()
    assert parse_mooncake_store_config(config.kv_transfer_config).save_policy == "eager"
    assert store_scheduler_class(config) is MooncakeStoreOffloadScheduler
    assert store_worker_class(config) is MooncakeStoreOffloadConnector
    sched = MooncakeStoreOffloadScheduler(config)
    built.append(sched)
    assert not sched.needs_hbm_probe_before_lookup
    assert not sched.lookup_answers_presence
    assert not _multi(_Producer(), sched).needs_hbm_probe_before_lookup


def test_lazy_builds_the_lazy_scheduler_beside_the_eager_worker(cluster, built):
    config = _lazy_config()
    assert store_scheduler_class(config) is LazyMooncakeStoreOffloadScheduler
    assert store_worker_class(config) is MooncakeStoreOffloadConnector
    assert (
        KVConnectorFactory._scheduler_class("mooncake_store", config)
        is LazyMooncakeStoreOffloadScheduler
    )
    sched = LazyMooncakeStoreOffloadScheduler(config)
    built.append(sched)
    assert sched.needs_hbm_probe_before_lookup and sched.supports_early_load
    assert _multi(_Producer(), sched).needs_hbm_probe_before_lookup
    assert sched._lookup_client.backend._presence
    # No request saves its prompt.
    assert not sched._do_save


def test_the_lazy_settings_and_their_defaults():
    cfg = parse_mooncake_store_config(_lazy_config().kv_transfer_config)
    assert (cfg.save_policy, cfg.capacity_gib) == ("lazy", None)
    assert (cfg.eviction_high_watermark, cfg.lease_ttl_s) == (0.89, 10.0)
    cfg = parse_mooncake_store_config(
        _lazy_config(
            capacity_gib=2000, eviction_high_watermark=0.9, lease_ttl_s=120
        ).kv_transfer_config
    )
    assert (cfg.capacity_gib, cfg.eviction_high_watermark, cfg.lease_ttl_s) == (
        2000.0,
        0.9,
        120.0,
    )


@pytest.mark.parametrize(
    "settings,match",
    [
        ({"save_policy": "sometimes"}, "save_policy must be one of"),
        ({"capacity_gib": 0}, "capacity_gib must be finite and > 0"),
        (
            {"eviction_high_watermark": 1.5},
            r"eviction_high_watermark must be in \(0, 1\]",
        ),
        ({"lease_ttl_s": 0}, "lease_ttl_s must be finite and > 0"),
    ],
)
def test_a_bad_lazy_setting_is_refused(settings, match):
    with pytest.raises(ValueError, match=match):
        parse_mooncake_store_config(_lazy_config(**settings).kv_transfer_config)


@pytest.mark.parametrize("where", ["extra", "top"])
def test_an_unprefixed_save_policy_is_refused_not_ignored(where):
    """`lmcache_offload` spells it `save_policy`: copied onto the Store's config
    it would otherwise leave the tier eager without a word."""
    config = _store_config()
    kvc = config.kv_transfer_config
    (kvc["kv_connector_extra_config"] if where == "extra" else kvc)[
        "save_policy"
    ] = "lazy"
    for read in (
        lambda: parse_mooncake_store_config(kvc),
        lambda: store_scheduler_class(config),
        lambda: store_worker_class(config),
    ):
        with pytest.raises(ValueError, match="reads mooncake_store.save_policy"):
            read()


@pytest.mark.parametrize(
    "change,match",
    [
        (
            lambda c, mp: c.kv_transfer_config["kv_connector_extra_config"].update(
                {"mooncake_store.chunk_tokens": 2 * BLOCK}
            ),
            r"mooncake_store.chunk_tokens \(8\) must equal the tokens a block spans",
        ),
        (lambda c, mp: c.kv_transfer_config.update(kv_role="kv_consumer"), "kv_role"),
        (lambda c, mp: setattr(c, "data_parallel_size", 2), "data_parallel_size 1"),
        (
            lambda c, mp: mp.setenv("ATOM_OFFLOAD_LAZY_EXCLUSIVE", "1"),
            "exclusive tiers",
        ),
        (
            lambda c, mp: mp.setattr(lazy_mod, "store_state_tier", lambda _c: True),
            "state tier",
        ),
        (
            lambda c, mp: mp.setattr(
                MooncakeStoreOffloadConnector, "_supports_early_block_release", False
            ),
            "early block release",
        ),
    ],
)
def test_what_lazy_cannot_run_is_refused_at_startup(
    cluster, monkeypatch, change, match
):
    config = _lazy_config()
    change(config, monkeypatch)
    with pytest.raises(ValueError, match=match):
        LazyMooncakeStoreOffloadScheduler(config)


def test_a_state_tier_layout_is_refused_on_both_sides(monkeypatch):
    monkeypatch.setattr(store_config, "store_state_tier", lambda _c: True)
    for build in (store_scheduler_class, store_worker_class):
        with pytest.raises(ValueError, match="does not run with a state tier"):
            build(_lazy_config())
    # Eager keeps the state tier's classes.
    assert store_scheduler_class(_store_config()).__name__ == (
        "MooncakeStoreStateScheduler"
    )


def test_the_worker_refuses_lazy_without_early_block_release(cluster, monkeypatch):
    monkeypatch.setattr(
        MooncakeStoreOffloadConnector, "_supports_early_block_release", False
    )
    with pytest.raises(ValueError, match="early block release on the worker"):
        MooncakeStoreOffloadConnector(_lazy_config())
    MooncakeStoreOffloadConnector(_store_config()).close()  # eager does not care


def test_a_pool_without_write_back_or_prefix_caching_is_refused(cluster, built):
    sched = LazyMooncakeStoreOffloadScheduler(_lazy_config())
    built.append(sched)
    umbp_like = SimpleNamespace(num_blocks=8, free=lambda block_id: None)
    with pytest.raises(ValueError, match="needs a KV pool with write-back"):
        sched.bind_block_manager(
            SimpleNamespace(kv=umbp_like, enable_prefix_caching=True)
        )
    with pytest.raises(ValueError, match="prefix-cache"):
        sched.bind_block_manager(
            SimpleNamespace(kv=BlockPool(8), enable_prefix_caching=False)
        )


# ------------------------------------------------------- keys, demotions
def _prompt(n_blocks, base=0, **fields):
    """A prompt of `n_blocks` whole chunks and one token more, so its last
    chunk is loadable (`_loadable_hit` keeps a token to prefill)."""
    seq = Sequence(
        list(range(base, base + n_blocks * BLOCK + 1)),
        BLOCK,
        sampling_params=SamplingParams(max_tokens=1),
    )
    for name, value in fields.items():
        setattr(seq, name, value)
    return seq


def _saved(sched, blocks):
    return [sched._block_keys[b][2] for b in blocks]


def test_a_finished_request_keys_its_blocks_with_their_store_digests(cluster, built):
    sched, pool = _lazy(built, 64)
    seq = _seq(6)
    blocks = _hold(pool, seq)
    _finish(sched, pool, seq)
    digests = _digests(seq)
    assert {b: sched._block_keys[b] for b in blocks} == {
        b: (pool.blocks[b].hash, digests[i], False) for i, b in enumerate(blocks)
    }


def test_no_request_saves_its_prompt(cluster, built):
    sched, pool = _lazy(built, 64)
    seq = _prompt(6)
    _hold(pool, seq)
    seq.num_cached_tokens = seq.num_prompt_tokens
    sched.update_state_after_alloc(seq)
    assert not sched.build_connector_meta().requests
    assert not sched._save_tracker and not sched.should_defer_free(seq)


def test_a_demotion_is_a_save_request_of_the_coldest_keyed_blocks(
    cluster, built, clock
):
    sched, pool, _, cold = _cold(built, 2)
    (req,) = sched.build_connector_meta().requests
    operation = req.save_operation
    assert req.req_id == operation.req_id
    assert operation.req_id.startswith("store-lazy-demotion-")
    assert sorted(req.block_ids) == sorted(cold)
    # Chunk i is block i under its digest: the worker names its keys from them.
    assert req.chunk_hashes == b"".join(sched._block_keys[b][1] for b in req.block_ids)
    assert (req.save_spec.skip_leading_tokens, req.save_spec.can_save) == (0, True)
    assert req.prehashed_save is None and req.token_ids == []
    # One stamp: the abandon clock's start is the worker's dispatch time.
    assert req.dispatched_at == clock[0] == sched._demotions[operation][1]
    assert req.dispatch_clock == monotonic_clock_id()
    assert all(pool.is_used(b) for b in cold)  # pinned until it reports


def test_a_stored_demotion_is_saved_unpinned_and_counted(cluster, built, clock):
    sched, pool, _, cold = _cold(built, 2)
    (req,) = sched.build_connector_meta().requests
    _report(sched, [req])
    assert _saved(sched, cold) == [True, True]
    assert not any(pool.is_used(b) for b in cold)
    stats = sched.get_statistics()
    assert stats["lazy_demoted_chunks"] == 2 and stats["lazy_demotions_failed"] == 0
    assert stats["lazy_hbm_saved_blocks"] == 2  # still in HBM, now in both tiers
    assert set(sched._demoted_at) == {sched._block_keys[b][1] for b in cold}


def test_failures_back_off_from_1s_doubling_to_30s_and_a_store_resets_it(
    cluster, built, clock
):
    sched, _pool, _, cold = _cold(built, 2)
    pauses = []
    for _ in range(7):
        (req,) = sched.build_connector_meta().requests
        _report(sched, [req], ok=False)
        pauses.append(sched._backoff_until - clock[0])
        clock[0] += pauses[-1] - 0.25
        assert not sched.build_connector_meta().requests  # paused
        clock[0] += 0.25
    assert pauses == [1, 2, 4, 8, 16, 30, 30]
    (req,) = sched.build_connector_meta().requests
    _report(sched, [req])
    assert _saved(sched, cold) == [True, True]
    assert sched._demotion_failures_in_a_row == 0
    assert sched.get_statistics()["lazy_demotions_failed"] == 7


def test_a_store_that_keeps_failing_leaves_the_idle_engine_idle(cluster, built, clock):
    """Paused after a failure with nothing in flight, the scheduler reports no
    work: the engine's idle loop would otherwise build metadata every
    millisecond of a pause up to 30 s long."""
    sched, _pool, _, _ = _cold(built, 2)
    assert sched.has_pending_work()  # a look is due
    (req,) = sched.build_connector_meta().requests
    assert sched.has_pending_work()  # in flight
    _report(sched, [req], ok=False)
    # The lazy core alone would keep the engine busy for the whole pause.
    assert lazy_save.LazySaveSchedulerMixin.has_pending_work(sched)
    assert not sched.has_pending_work()
    assert not any(sched.build_connector_meta().requests for _ in range(100))
    clock[0] += 1.0
    assert sched.has_pending_work()
    assert len(sched.build_connector_meta().requests) == 1


def test_demotions_one_fault_fails_together_pause_once(cluster, built, clock):
    """One fault fails every demotion in flight (up to 16 under PP4). They
    count once: the pause is 1 s, and doubles only when a demotion sent after
    it fails too."""
    sched, _pool, _, _ = _cold(built, 8, blocks=1000)  # a window of 20
    reqs = sched.build_connector_meta().requests
    assert len(reqs) == 4
    for req in reqs:
        _report(sched, [req], ok=False)
    assert sched._backoff_until - clock[0] == 1
    assert sched.get_statistics()["lazy_demotions_failed"] == 4
    clock[0] += 1
    retries = sched.build_connector_meta().requests
    assert len(retries) == 4
    for req in retries:
        _report(sched, [req], ok=False)
    assert sched._backoff_until - clock[0] == 2


def test_a_failure_sent_before_the_last_counted_one_still_pauses_a_second(
    cluster, built, clock
):
    """Three demotions out together: one fails (counted), one is stored (the
    count resets and the pause ends), the third fails last. Sent before the
    counted failure, it adds nothing to the count, but still pauses 1 s."""
    sched, _pool, _, _ = _cold(built, 6, blocks=1000)
    first, second, third = sched.build_connector_meta().requests
    _report(sched, [first], ok=False)
    _report(sched, [second])
    assert sched._backoff_until == 0.0 and sched._demotion_failures_in_a_row == 0
    _report(sched, [third], ok=False)
    assert sched._demotion_failures_in_a_row == 0
    assert sched._backoff_until - clock[0] == 1


def test_a_stored_demotion_ends_the_pause_and_one_in_flight_is_work(
    cluster, built, clock
):
    """A pause holds new demotions back, not the reports of those in flight:
    the engine keeps polling for them, and a stored one ends the pause, as a
    stored save resumes eager saves."""
    sched, _pool, _, _ = _cold(built, 4, blocks=1000)
    first, second = sched.build_connector_meta().requests
    _report(sched, [first], ok=False)
    assert clock[0] < sched._backoff_until
    assert sched.has_pending_work()  # `second` is still in flight
    assert not sched.build_connector_meta().requests
    _report(sched, [second])
    assert sched._backoff_until == 0.0
    (retry,) = sched.build_connector_meta().requests
    assert sorted(retry.block_ids) == sorted(first.block_ids)


def test_an_abandoned_demotion_is_unpinned_unsaved_and_its_late_report_is_ignored(
    cluster, built, clock
):
    sched, pool, _, cold = _cold(built, 2, save_abandon_timeout_s=50)
    abandoned = []
    sched.bind_save_abandoned(abandoned.append)
    (req,) = sched.build_connector_meta().requests
    clock[0] += 50 - 0.01
    assert not sched.build_connector_meta().requests
    assert req.save_operation in sched._demotions and not abandoned
    clock[0] += 0.01
    meta = sched.build_connector_meta()
    assert req.save_operation not in sched._demotions
    assert abandoned == [req.req_id]
    # Back in the window unsaved, and demoted again at once.
    (again,) = meta.requests
    assert again.save_operation != req.save_operation
    assert sorted(again.block_ids) == sorted(cold)
    assert set(sched._unconfirmed) == {sched._block_keys[b][1] for b in cold}
    # A store report of the abandoned demotion arriving now releases nothing:
    # the blocks stay pinned by the new one, unsaved.
    _report(sched, [req])
    assert all(pool.is_used(b) for b in cold) and _saved(sched, cold) == [False] * 2
    _report(sched, [again])
    assert _saved(sched, cold) == [True, True] and not sched._unconfirmed
    assert sched.get_statistics()["lazy_unconfirmed_left_hbm"] == 0


def test_a_worker_stops_reading_before_the_abandon_window_ends(cluster):
    worker = MooncakeStoreOffloadConnector(_lazy_config(save_abandon_timeout_s=50))
    try:
        assert worker._source_read_window_s == 40  # 50 less min(60, 50 / 5)
    finally:
        worker.close()


def test_failed_chunks_that_leave_hbm_are_counted_and_nothing_is_removed(
    cluster, built, clock
):
    sched, pool, _, cold = _cold(built, 2)
    digests = {sched._block_keys[b][1] for b in cold}
    (req,) = sched.build_connector_meta().requests
    _report(sched, [req], ok=False)
    assert set(sched._unconfirmed) == digests
    # Allocations take the vacant blocks, then evict the dirty ones: nothing
    # clean is left.
    for _ in range(RESERVE + 2):
        pool.allocate(pool.pop())
    assert pool.blocks_evicted_dirty == 2
    sched.build_connector_meta()
    stats = sched.get_statistics()
    assert stats["lazy_unconfirmed_left_hbm"] == 2 and not sched._unconfirmed
    assert not any(c[0] == "remove" for s in cluster.stores for c in s.calls)


def test_unconfirmed_chunks_are_looked_at_once_a_second(cluster, built, clock):
    sched, pool, _, _ = _cold(built, 2)
    (req,) = sched.build_connector_meta().requests
    _report(sched, [req], ok=False)
    sched.build_connector_meta()  # looks: both still in HBM
    for _ in range(RESERVE + 2):
        pool.allocate(pool.pop())
    sched.build_connector_meta()
    assert sched.get_statistics()["lazy_unconfirmed_left_hbm"] == 0  # not yet
    clock[0] += 1.0
    sched.build_connector_meta()
    assert sched.get_statistics()["lazy_unconfirmed_left_hbm"] == 2


def test_with_async_renewal_the_build_still_demotes(cluster, built, monkeypatch):
    monkeypatch.setenv("ATOM_STORE_ASYNC_RENEW", "1")
    sched, _pool, _, cold = _cold(built, 2)
    # Bound on the instance by the Store scheduler; it calls the class's build.
    assert (
        sched.build_connector_meta.__func__
        is MooncakeStoreOffloadScheduler._build_connector_meta_async
    )
    assert sched.has_pending_work()
    (req,) = sched.build_connector_meta().requests
    assert sorted(req.block_ids) == sorted(cold)


def test_a_media_salted_prompt_is_keyed_under_its_seeded_digests(cluster, built):
    sched, pool = _lazy(built, 64)
    plain, salted = _seq(3), _seq(3)
    salted.cache_seed = 1234
    blocks = _hold(pool, salted)
    _finish(sched, pool, salted)
    tokens = list(salted.token_ids[: salted.num_prompt_tokens])
    seeded = chunk_hash_chain(tokens, BLOCK, seed=chain_seed(1234))
    assert [sched._block_keys[b][1] for b in blocks] == [
        keys.chunk_digest(seeded, i) for i in range(3)
    ]
    assert _digests(salted) != _digests(plain)
    # LMCache's tier keys by tokens alone and skips such a prompt.
    assert LazyOffloadScheduler._lazy_skips_salted(None, salted)
    assert not sched._lazy_skips_salted(salted)
    # Its lookup asks the same seeded keys.
    again = _prompt(3, cache_seed=1234)
    _put(cluster, sched, [keys.chunk_digest(seeded, i) for i in range(3)])
    assert _matched(sched, again, 0) == (3 * BLOCK, True)


# ------------------------------------------------------------ lookups
def test_the_hit_is_the_run_past_the_hbm_hit_and_0_without_one(cluster, built):
    sched, _pool = _lazy(built, 64)
    seq = _prompt(6)
    _put(cluster, sched, _digests(seq)[2:5])
    assert _matched(sched, seq, 2 * BLOCK) == (5 * BLOCK, True)
    # HBM ends at chunk 1, which the Store lacks: no hit -- not 1 * BLOCK,
    # which would read as a load of nothing.
    assert _matched(sched, seq, 1 * BLOCK) == (0, False)
    assert str(seq.id) not in sched._load_specs  # the earlier round's is gone
    assert _matched(sched, seq, 5 * BLOCK) == (0, False)
    # An eager tier reads from chunk 0, which HBM holds and the Store does not.
    eager = MooncakeStoreOffloadScheduler(
        _store_config(extra=_extra(chunk_tokens=BLOCK), kv_cache_block_size=BLOCK)
    )
    built.append(eager)
    eager._min_load_tokens = 0
    other = _prompt(6)
    _answered(eager, other)
    assert eager.get_num_new_matched_tokens(other) == (0, False)


def test_a_held_answer_is_read_again_against_each_rounds_hbm_hit(cluster, built):
    """Two admission rounds of one waiting request: the pool refused the first,
    and HBM's hit moved before the second, shorter or longer."""
    sched, _pool = _lazy(built, 64)
    seq = _prompt(6)
    _put(cluster, sched, _digests(seq)[2:5])
    assert _matched(sched, seq, 2 * BLOCK) == (5 * BLOCK, True)
    asked = _exists_calls(cluster)
    assert _matched(sched, seq, 1 * BLOCK) == (0, False)  # shorter: chunk 1 missing
    assert _matched(sched, seq, 3 * BLOCK) == (5 * BLOCK, True)  # longer
    assert sched._load_specs[str(seq.id)].lmcache_cached_tokens == 5 * BLOCK
    assert _exists_calls(cluster) == asked  # read from the presence, not asked


def test_a_presence_older_than_the_lease_is_asked_again(
    cluster, built, clock, monkeypatch
):
    sched, _pool = _lazy(built, 64, lease_ttl_s=LEASE)
    seq = _prompt(6)
    sid = str(seq.id)
    _put(cluster, sched, _digests(seq)[2:5])
    assert _matched(sched, seq, 2 * BLOCK) == (5 * BLOCK, True)
    asked = _exists_calls(cluster)
    clock[0] += LEASE - 1
    assert sched.lookup_ready(seq)
    assert _matched(sched, seq, 2 * BLOCK) == (5 * BLOCK, True)
    clock[0] += 1
    assert not sched.lookup_ready(seq)
    # The match itself drops it and asks again (admission past its defer
    # window, `lookup_pending` having let it through): no answer this round.
    held = _HeldQueries(sched, monkeypatch)
    seq.offload_hbm_probe_tokens = 2 * BLOCK
    assert sched.get_num_new_matched_tokens(seq) == (0, False)
    lookup = sched._lookup_client
    assert lookup.is_pending(sid)  # sent by the match, not by a prefetch
    future = lookup.pending[sid]
    assert sched._perf_count("lazy_lookup_reasked") == 1
    # A query in flight is no answer to ask again.
    sched.prefetch_lookups([seq])
    assert sched.lookup_pending(seq) and lookup.pending[sid] is future
    assert sched._perf_count("lazy_lookup_reasked") == 1
    held.release.set()
    _wait_answer(sched, seq)
    assert sched.get_num_new_matched_tokens(seq) == (5 * BLOCK, True)
    assert _exists_calls(cluster) == asked + 1


def test_phase_2_waits_for_an_untaken_answer_asked_again(
    cluster, built, clock, monkeypatch
):
    """Its query left on arrival and was answered, but the request queued a
    lease long before admission reached it: the answer is asked again and the
    request waits for it, as for any lookup in flight, instead of being
    admitted on no answer."""
    sched, _pool = _lazy(built, 64, lease_ttl_s=LEASE)
    seq = _prompt(6)
    _put(cluster, sched, _digests(seq)[2:5])
    sched.offer_lookups([seq])
    _wait_answer(sched, seq)
    clock[0] += LEASE
    held = _HeldQueries(sched, monkeypatch)
    seq.offload_hbm_probe_tokens = 2 * BLOCK
    # The early load's probes send nothing, and keep it off the request.
    assert not sched.lookup_ready(seq) and sched.lookup_would_defer(seq)
    assert sched._perf_count("lazy_lookup_reasked") == 0
    assert sched.lookup_pending(seq)  # asked again; Phase 2 waits
    assert sched._perf_count("lazy_lookup_reasked") == 1
    held.release.set()
    _wait_answer(sched, seq)
    assert not sched.lookup_pending(seq)
    assert sched.get_num_new_matched_tokens(seq) == (5 * BLOCK, True)
    stats = sched.get_statistics()
    assert (stats["lazy_lookup_reasked"], stats["lazy_answer_stale"]) == (1, 0)


def test_an_answer_asked_again_gets_a_defer_window_of_its_own(
    cluster, built, clock, monkeypatch
):
    """Phase 2 saw the arrival query in flight (the defer clock started), then
    broke on full sequence slots before reaching the request again for a
    lease. The answer it asks again is waited for in a window of its own, not
    the one that ran out while it queued."""
    sched, _pool = _lazy(built, 64, lease_ttl_s=LEASE)
    seq = _prompt(6)
    sid = str(seq.id)
    _put(cluster, sched, _digests(seq)[2:5])
    held = _HeldQueries(sched, monkeypatch)
    sched.offer_lookups([seq])
    seq.offload_hbm_probe_tokens = 2 * BLOCK
    assert sched.lookup_pending(seq)  # in flight: the defer clock starts
    held.release.set()
    _wait_answer(sched, seq)
    assert sid in sched._lookup_defer_since  # nothing reached it since
    clock[0] += LEASE  # queued behind full slots
    held.release.clear()
    assert sched.lookup_pending(seq)  # asked again, and waited for
    assert sched._perf_count("lazy_lookup_reasked") == 1
    assert sched._perf_count("lookup_defer_expired") == 0
    held.release.set()
    _wait_answer(sched, seq)
    assert not sched.lookup_pending(seq)
    assert sched.get_num_new_matched_tokens(seq) == (5 * BLOCK, True)


def test_a_lease_shorter_than_the_defer_window_keeps_its_defer_clock(
    cluster, built, clock, monkeypatch
):
    """Every answer is past its lease a moment after it lands: asked again
    each time, the request is still waited for only one defer window, then
    admitted as for any lookup -- not held back for good."""
    monkeypatch.setenv("OFFLOAD_LOOKUP_DEFER_S", "2")
    lease = 0.5
    sched, _pool = _lazy(built, 64, lease_ttl_s=lease)
    seq = _prompt(6)
    _put(cluster, sched, _digests(seq)[2:5])
    held = _HeldQueries(sched, monkeypatch)
    sched.offer_lookups([seq])
    seq.offload_hbm_probe_tokens = 2 * BLOCK
    waited = 0
    while sched.lookup_pending(seq):
        waited += 1
        assert waited < 20, "the request is held back for good"
        held.release.set()
        _wait_answer(sched, seq)
        held.release.clear()
        clock[0] += lease
    held.release.set()
    # Asked again at 0.5, 1, 1.5, 2 and 2.5 s; past the 2 s window at 2.5.
    assert waited == 5
    assert sched._perf_count("lookup_defer_expired") == 1
    assert sched._perf_count("lazy_lookup_reasked") == 5


def test_phase_2_waits_for_a_key_no_pool_answered_where_the_run_ends(
    cluster, built, monkeypatch
):
    """A held answer whose run a key no pool answered decides is asked again
    by Phase 2, and the request waits for it rather than go without a load."""
    sched, _pool = _lazy(built, 64, pp=2)
    namespace = sched._namespace
    seq = _prompt(6)
    sid = str(seq.id)
    digests = _digests(seq)
    _put(cluster, sched, digests[2:6], ranks=[0], world=2)
    _put(cluster, sched, digests[2:5], ranks=[1], world=2)
    unanswered = keys.rank_key_prefix(namespace, 1, 2) + digests[5].hex()
    cluster.exist_codes[unanswered] = store_client.RPC_FAIL
    assert _matched(sched, seq, 2 * BLOCK) == (0, False)
    assert sid in sched._presences  # held, deciding nothing
    held = _HeldQueries(sched, monkeypatch)
    # The pool answers again: rank 1 lacks chunk 5.
    cluster.exist_codes.pop(unanswered)
    for pool in sched._lookup_client.backend._pools:
        pool.paused_until = 0.0
    assert sched.lookup_pending(seq)  # asked again; Phase 2 waits
    assert sched._lookup_client.is_pending(sid)
    assert sched._perf_count("lazy_lookup_reasked") == 1
    held.release.set()
    _wait_answer(sched, seq)
    assert not sched.lookup_pending(seq)
    assert sched.get_num_new_matched_tokens(seq) == (5 * BLOCK, True)


def test_an_answer_whose_query_start_was_forgotten_is_asked_again(cluster, built):
    """`AsyncStoreLookup.asked_at` is bounded: an untaken answer whose start it
    no longer knows may be past its lease, so it is asked again."""
    sched, _pool = _lazy(built, 64, lease_ttl_s=LEASE)
    seq = _prompt(6)
    sid = str(seq.id)
    _put(cluster, sched, _digests(seq)[2:5])
    sched.offer_lookups([seq])
    _wait_answer(sched, seq)
    lookup = sched._lookup_client
    with lookup.lock:
        del lookup.asked_at[sid]  # crowded out by newer queries
    seq.offload_hbm_probe_tokens = 2 * BLOCK
    assert not sched.lookup_ready(seq) and sched.lookup_would_defer(seq)
    asked = _exists_calls(cluster)
    sched.lookup_pending(seq)
    assert sched._perf_count("lazy_lookup_reasked") == 1
    _wait_answer(sched, seq)
    assert _exists_calls(cluster) == asked + 1
    assert lookup.query_started(sid) is not None
    assert sched.get_num_new_matched_tokens(seq) == (5 * BLOCK, True)


def test_a_parked_requests_answer_is_not_asked_again(cluster, built, clock):
    """Admitted and parked for its load, a request keeps the answer its load
    was read from until the load is dispatched, whatever its age."""
    sched, _pool = _lazy(built, 64, lease_ttl_s=LEASE)
    seq = _prompt(6)
    _put(cluster, sched, _digests(seq)[2:5])
    assert _matched(sched, seq, 2 * BLOCK) == (5 * BLOCK, True)
    sched.update_state_after_alloc(seq)  # admitted: its presence is spent
    seq.status = SequenceStatus.WAITING_FOR_REMOTE_KVS
    clock[0] += LEASE
    asked = _exists_calls(cluster)
    sched.prefetch_lookups([seq])
    assert not sched.lookup_pending(seq)
    assert str(seq.id) in sched._lookup_results
    assert sched._perf_count("lazy_lookup_reasked") == 0
    assert _exists_calls(cluster) == asked


def test_a_stale_held_answer_is_sent_again_by_the_prefetch(cluster, built, clock):
    sched, _pool = _lazy(built, 64, lease_ttl_s=LEASE)
    seq = _prompt(6)
    _put(cluster, sched, _digests(seq)[2:5])
    assert _matched(sched, seq, 2 * BLOCK) == (5 * BLOCK, True)
    clock[0] += LEASE
    asked = _exists_calls(cluster)
    _answered(sched, seq)  # the prefetch drops the stale answer and asks
    assert _exists_calls(cluster) == asked + 1
    assert sched.lookup_ready(seq)


def test_own_demotions_after_the_query_count_as_held(cluster, built, clock):
    sched, _pool = _lazy(built, 64)
    seq = _prompt(6)
    digests = _digests(seq)
    _put(cluster, sched, digests[2:4])
    assert _matched(sched, seq, 2 * BLOCK) == (4 * BLOCK, True)
    asked_at = sched._presences[str(seq.id)][1].asked_at
    # Chunk 5 was demoted before the query and is gone: still a miss.
    sched._demoted_at[digests[5]] = asked_at - 1
    clock[0] += 1
    sched._lazy_chunks_stored([digests[4]])  # every rank stored it since
    assert _matched(sched, seq, 2 * BLOCK) == (5 * BLOCK, True)


def test_a_tainted_pool_counts_none_of_this_schedulers_demotions(cluster, built, clock):
    sched, _pool = _lazy(built, 64)
    seq = _prompt(6)
    digests = _digests(seq)
    _put(cluster, sched, digests[2:4])
    assert _matched(sched, seq, 2 * BLOCK) == (4 * BLOCK, True)
    clock[0] += 1
    sched._lazy_chunks_stored([digests[4]])
    (pool,) = sched._lookup_client.backend._pools
    pool.tainted = True  # as a lookup finding the taint marker leaves it
    assert _matched(sched, seq, 2 * BLOCK) == (4 * BLOCK, True)


def test_a_remembered_answer_past_the_lease_is_sent_again_by_the_prefetch(
    cluster, built, clock
):
    """A miss arms no load, so the step's dispatch drops its held answer and
    only the memo keeps it -- which holds the base's prefetch back."""
    sched, _pool = _lazy(built, 64, lease_ttl_s=LEASE)
    seq = _prompt(6)
    assert _matched(sched, seq, 2 * BLOCK) == (0, False)  # the Store is empty
    sched.build_connector_meta()
    sid = str(seq.id)
    assert sid not in sched._lookup_results and sid in sched._tier_hit_memo
    clock[0] += LEASE
    asked = _exists_calls(cluster)
    _answered(sched, seq)
    assert _exists_calls(cluster) == asked + 1


def test_an_answer_taken_after_its_lease_ran_out_is_no_answer(cluster, built, clock):
    sched, _pool = _lazy(built, 64, lease_ttl_s=LEASE)
    seq = _prompt(6)
    _put(cluster, sched, _digests(seq)[2:5])
    _answered(sched, seq)  # answered at once, taken only after the lease
    clock[0] += LEASE
    seq.offload_hbm_probe_tokens = 2 * BLOCK
    assert sched.get_num_new_matched_tokens(seq) == (0, False)
    assert str(seq.id) not in sched._presences
    asked = _exists_calls(cluster)
    assert _matched(sched, seq, 2 * BLOCK) == (5 * BLOCK, True)  # asked again
    assert _exists_calls(cluster) == asked + 1


def test_uneven_and_stranded_count_only_past_the_hbm_hit(cluster, built):
    sched, _pool = _lazy(built, 64, pp=2)
    backend = sched._lookup_client.backend
    seq = _prompt(6)
    digests = _digests(seq)
    _put(cluster, sched, digests[0:5], ranks=[0], world=2)
    _put(cluster, sched, digests[0:3], ranks=[1], world=2)
    assert _matched(sched, seq, 2 * BLOCK) == (3 * BLOCK, True)
    # From chunk 2: rank 0 holds 3, rank 1 holds 1.
    assert (backend.lookups, backend.uneven_lookups, backend.stranded_objects) == (
        1,
        1,
        2,
    )
    even = _prompt(6, base=1000)
    digests = _digests(even)
    _put(cluster, sched, digests[0:4], ranks=[0], world=2)
    _put(cluster, sched, digests[2:4], ranks=[1], world=2)  # rank 1 lacks 0, 1
    assert _matched(sched, even, 2 * BLOCK) == (4 * BLOCK, True)
    assert (backend.lookups, backend.uneven_lookups) == (2, 1)


def test_a_key_no_pool_answered_decides_the_hit_only_where_it_ends_the_run(
    cluster, built
):
    sched, _pool = _lazy(built, 64, pp=2)
    namespace = sched._namespace

    def key(digest, rank):
        return keys.rank_key_prefix(namespace, rank, 2) + digest.hex()

    def ask(seq, hbm):
        for pool in sched._lookup_client.backend._pools:
            pool.paused_until = 0.0  # an error code pauses the pool a while
        return _matched(sched, seq, hbm)

    # Below the HBM hit: it does not matter.
    seq = _prompt(6)
    digests = _digests(seq)
    _put(cluster, sched, digests[2:5], world=2)
    cluster.exist_codes[key(digests[0], 1)] = store_client.RPC_FAIL
    assert ask(seq, 2 * BLOCK) == (5 * BLOCK, True)
    # Where the run ends, beside a rank that answered absent: the run ends.
    seq = _prompt(6, base=1000)
    digests = _digests(seq)
    _put(cluster, sched, digests[2:5], world=2)
    cluster.exist_codes[key(digests[5], 1)] = store_client.RPC_FAIL
    assert ask(seq, 2 * BLOCK) == (5 * BLOCK, True)
    # Where every other rank holds the chunk: unanswered, asked again later.
    seq = _prompt(6, base=2000)
    digests = _digests(seq)
    _put(cluster, sched, digests[2:6], ranks=[0], world=2)
    _put(cluster, sched, digests[2:5], ranks=[1], world=2)
    cluster.exist_codes[key(digests[5], 1)] = store_client.RPC_FAIL
    assert ask(seq, 2 * BLOCK) == (0, False)
    assert str(seq.id) not in sched._lookup_results


def test_a_taken_back_admission_asks_again(cluster, built):
    """`cancel_preadmission` drops the held answer; the next admission asks the
    Store again rather than trust an answer nothing renewed."""
    sched, _pool = _lazy(built, 64)
    seq = _prompt(6)
    _put(cluster, sched, _digests(seq)[2:5])
    assert _matched(sched, seq, 2 * BLOCK) == (5 * BLOCK, True)
    sched.update_state_after_alloc(seq)
    sched.cancel_preadmission(seq)
    sid = str(seq.id)
    assert sid not in sched._lookup_results and sid not in sched._presences
    asked = _exists_calls(cluster)
    assert _matched(sched, seq, 2 * BLOCK) == (5 * BLOCK, True)
    assert _exists_calls(cluster) == asked + 1  # a new query, not the old answer


def test_a_detached_lookups_presence_is_drained(cluster, built):
    sched, _pool = _lazy(built, 64)
    seq = _prompt(6)
    sid = str(seq.id)
    sched._detached_lookups[sid] = seq
    _answered(sched, seq)
    sched._lookup_client.discard(sid)
    sched.reconcile_detached_lookups()  # a presence, not a hit: no int() of it
    assert not sched._detached_lookups
    assert not sched._lookup_client.pop_discarded_hits()


# ------------------------------------------------------------- the worker
class _BlockGPU(FakeGPUConnector):
    """The fake GPU connector at one block per chunk."""

    gpu_staging_chunk_bytes = BYTES_PER_BLOCK
    gpu_staging_buffer_bytes = 4 * BYTES_PER_BLOCK


@pytest.fixture
def lazy_worker(cluster):
    """A Store worker under the lazy config, its GPU connector, pool and client
    the fakes; `namespace` is the scheduler's."""
    workers = []

    def build(namespace, *, rank=0, world=1, save_slots=16):
        worker = MooncakeStoreOffloadConnector(_lazy_config(pp=world))
        gpu = _BlockGPU(worker._source_group_safe)
        client = store_client.MooncakeStoreClient(
            local_hostname="10.0.0.2",
            metadata_server=METADATA,
            master_server_addr=MASTER,
            protocol="tcp",
            rdma_devices="",
        )
        pool = TransferSlotPool(
            device="cpu",
            chunk_bytes=BYTES_PER_BLOCK,
            save_bytes=save_slots * SLOT,
            load_bytes=4 * SLOT,
            client=client,
        )
        worker._gpu_connector, worker._client, worker._pool = gpu, client, pool
        worker._taint_marker = taint.TaintMarker(client)
        worker._namespace = namespace
        worker._rank, worker._world = rank, world
        worker._chunk_bytes = BYTES_PER_BLOCK
        workers.append(worker)
        return worker, gpu

    yield build
    for worker in workers:
        worker.close()


def _key_of(namespace, digest, rank=0, world=1):
    return keys.rank_key_prefix(namespace, rank, world) + digest.hex()


def _terminal(output, operation):
    """The store terminal `output` reports for `operation`, None if none."""
    for completion in output.connector_completions:
        if (
            completion.channel == DENSE_PAGE_STORE_CHANNEL
            and completion.operation_id == operation
        ):
            return completion.succeeded
    return None


def test_the_worker_stores_a_demotion_under_the_prompts_store_keys(
    cluster, built, lazy_worker
):
    sched, _pool, _, cold = _cold(built, 2)
    (req,) = sched.build_connector_meta().requests
    namespace = sched._namespace
    worker, gpu = lazy_worker(namespace)
    worker._do_save_req(req)
    output = worker.get_finished()
    assert _terminal(output, req.save_operation) is True
    objects, groups = cluster.objects[MASTER], cluster.groups[MASTER]
    for index, block in enumerate(req.block_ids):
        digest = keys.chunk_digest(req.chunk_hashes, index)
        assert objects[_key_of(namespace, digest)] == gpu.pattern(block)
        assert groups[_key_of(namespace, digest)] == keys.chunk_group_id(
            namespace, digest
        )
    sched.process_completions(output)
    assert _saved(sched, cold) == [True, True]
    # The keys are the prompt's own: its lookup finds them.
    assert _matched(sched, _prompt(2), 0) == (2 * BLOCK, True)


def test_a_chunk_the_store_holds_is_not_put_again_and_counts_as_stored(
    cluster, built, lazy_worker
):
    sched, _pool, _, _ = _cold(built, 2)
    (req,) = sched.build_connector_meta().requests
    worker, gpu = lazy_worker(sched._namespace)
    held = keys.chunk_digest(req.chunk_hashes, 0)
    _put(cluster, sched, [held])
    worker._do_save_req(req)
    assert _terminal(worker.get_finished(), req.save_operation) is True
    assert [call[1] for call in gpu.calls] == [[BLOCK]]  # chunk 1 alone read


@pytest.mark.parametrize("failure", ["put", "pool", "deadline"])
def test_a_demotion_the_store_does_not_take_whole_fails(
    cluster, built, lazy_worker, clock, failure
):
    """`must_store_all`: a refused put, a pool whose slots are all quarantined
    (`SlotPoolExhausted`) or a source past its read deadline fails it; the
    scheduler keeps the blocks dirty and pauses."""
    sched, pool, _, cold = _cold(built, 2)
    (req,) = sched.build_connector_meta().requests
    worker, gpu = lazy_worker(sched._namespace)
    if failure == "put":
        cluster.put_code = store_client.NO_AVAILABLE_HANDLE
    elif failure == "pool":
        slots = worker._pool.acquire("save", worker._pool.capacity("save"))
        worker._pool.quarantine(slots, reason="a test's")
    else:
        clock[0] += 300  # the save abandon timeout; reads stop 60 s before
        req._kv_store_dispatched_at = worker._dispatch_time(
            req.dispatched_at, req.dispatch_clock, clock[0], "a demotion"
        )
    worker._do_save_req(req)
    output = worker.get_finished()
    assert _terminal(output, req.save_operation) is False
    if failure != "put":
        assert gpu.calls == []  # no block read
    sched.process_completions(output)
    assert _saved(sched, cold) == [False, False]
    assert not any(pool.is_used(b) for b in cold)
    assert sched.get_statistics()["lazy_demotions_failed"] == 1


# ------------------------------------------------------ pipeline parallelism
def test_under_pp_each_stage_stores_its_rank_and_the_demotion_ends_once_all_did(
    cluster, built, lazy_worker, monkeypatch
):
    sched, pool, _, cold = _cold(built, 2, pp=PP)
    head, reports = _pp_head(monkeypatch, sched)
    (req,) = sched.build_connector_meta().requests
    namespace = sched._namespace
    for stage in range(PP):
        worker, _gpu = lazy_worker(namespace, rank=stage, world=PP)
        worker._do_save_req(copy.deepcopy(req))
        _poll(head, reports, stage, worker.get_finished())
        if stage < PP - 1:
            assert req.save_operation in sched._demotions
            assert all(pool.is_used(b) for b in cold)
            assert _saved(sched, cold) == [False, False]
    assert _saved(sched, cold) == [True, True] and not sched._demotions
    assert not any(pool.is_used(b) for b in cold)
    # Every rank's object of a chunk in the chunk's one group.
    groups = cluster.groups[MASTER]
    for index in range(2):
        digest = keys.chunk_digest(req.chunk_hashes, index)
        group = keys.chunk_group_id(namespace, digest)
        assert [groups[_key_of(namespace, digest, r, PP)] for r in range(PP)] == [
            group
        ] * PP


def test_under_pp_a_stage_that_failed_has_stopped_reading_before_the_blocks_are_reused(
    cluster, built, lazy_worker, monkeypatch, clock, save_mode
):
    """Stage 2's puts fail. Its terminal comes only once its reads are done
    (the pipelined path drains first), the head unpins once every stage
    reported, and blocks reused for other content are never packed under the
    demotion's keys: not by a late read, not by a retry."""
    sched, pool, _, cold = _cold(built, 2, pp=PP)
    head, reports = _pp_head(monkeypatch, sched)
    (req,) = sched.build_connector_meta().requests
    namespace = sched._namespace
    stages = [lazy_worker(namespace, rank=r, world=PP) for r in range(PP)]
    failing = stages[2][0]._client._store
    for index in range(2):
        digest = keys.chunk_digest(req.chunk_hashes, index)
        failing.put_codes[_key_of(namespace, digest, 2, PP)] = (
            store_client.NO_AVAILABLE_HANDLE
        )
    reads = []
    for stage, (worker, gpu) in enumerate(stages):
        worker._do_save_req(copy.deepcopy(req))
        reads.append(len(gpu.calls))
        _poll(head, reports, stage, worker.get_finished())
    assert not sched._demotions and _saved(sched, cold) == [False, False]
    assert not any(pool.is_used(b) for b in cold)
    # The pool hands the blocks out again: the vacant ones, then these two.
    for _ in range(RESERVE + 2):
        pool.allocate(pool.pop())
    for _worker, gpu in stages:
        for block in cold:
            gpu.kv[block] = b"\xff" * BYTES_PER_BLOCK
    time.sleep(0.05)  # a stray pipelined put would land by now
    assert [len(gpu.calls) for _worker, gpu in stages] == reads
    assert b"\xff" * BYTES_PER_BLOCK not in cluster.objects[MASTER].values()
    clock[0] += 1.0  # the pause
    meta = sched.build_connector_meta()
    assert not _demotions(meta)  # the keys went stale with the blocks
    assert sched.get_statistics()["lazy_unconfirmed_left_hbm"] == 2


def test_under_pp_an_abandoned_demotions_late_stage_reports_release_nothing(
    cluster, built, monkeypatch, clock
):
    sched, pool, _, cold = _cold(built, 2, pp=PP, save_abandon_timeout_s=50)
    head, reports = _pp_head(monkeypatch, sched)
    (req,) = sched.build_connector_meta().requests
    _poll(head, reports, 0, _stored_output([req]))
    clock[0] += 50
    (again,) = sched.build_connector_meta().requests  # abandoned, demoted anew
    for stage in range(1, PP):
        _poll(head, reports, stage, _stored_output([req]))
    # The head forgot the abandoned one's tally: its late reports end nothing.
    assert req.save_operation not in sched._demotions
    assert again.save_operation in sched._demotions
    assert all(pool.is_used(b) for b in cold) and _saved(sched, cold) == [False] * 2
    for stage in range(PP):
        _poll(head, reports, stage, _stored_output([again]))
    assert _saved(sched, cold) == [True, True] and not sched._demotions


def _stored_output(reqs, ok=True):
    operations = {req.save_operation for req in reqs}
    return KVConnectorOutput(
        finished_saving=set(operations),
        connector_completions={
            ConnectorCompletion(DENSE_PAGE_STORE_CHANNEL, op, ok) for op in operations
        },
    )


# --------------------------------------------- duplicate-first, a dry run
def test_duplicate_first_counts_what_it_would_reclaim_and_what_a_lease_would_bounce(
    cluster, built, clock, monkeypatch
):
    # A Store of two chunks once at its watermark.
    monkeypatch.setattr(offcfg, "store_tier_horizon_tokens", lambda c, b: 2 * BLOCK)
    sched, pool, seq, cold = _cold(built, 2, capacity_gib=1, lease_ttl_s=LEASE)
    assert sched._dup_first and sched._tier_room == 2
    (req,) = sched.build_connector_meta().requests
    _store_demotions(cluster, sched, [req])
    assert sched._tier_room == 0  # full from here
    # A request on the same prefix finishes: saved blocks keyed again, copies
    # in both tiers.
    dup = _seq(2)
    _hold(pool, dup)
    _finish(sched, pool, dup)
    assert sorted(sched._dups) == sorted(cold)
    # A lookup of the prefix leases both chunks' groups.
    assert _matched(sched, _prompt(2), 0) == (2 * BLOCK, True)
    # A demotion of two other chunks owes one reclaim (0.5 a stored chunk).
    other = _seq(2, base=500)
    _hold(pool, other)
    _finish(sched, pool, other)
    (demotion,) = _demotions(sched.build_connector_meta())
    assert set(demotion.block_ids).isdisjoint(cold)
    stats = sched.get_statistics()
    assert (stats["lazy_dup_would_reclaim"], stats["lazy_dup_would_bounce"]) == (1, 1)
    assert stats["lazy_dups_reclaimed"] == 0
    # Nothing changed: the block is saved, the Store keeps its copy.
    assert _saved(sched, cold) == [True, True]
    namespace = sched._namespace
    copies = [_key_of(namespace, d) for d in _digests(seq)]
    assert all(key in cluster.objects[MASTER] for key in copies)
    assert not any(c[0] == "remove" for s in cluster.stores for c in s.calls)
    # The fake master agrees: a removal now would bounce off the lease...
    store = _store_of(cluster)
    assert store.batch_remove([copies[1]]) == [store_client.OBJECT_HAS_LEASE]
    # ...and once it ran out, the next one would not.
    clock[0] += LEASE
    sched._reclaim_dups(SimpleNamespace(tier_cold_chunks=[]), pool, 2)
    stats = sched.get_statistics()
    assert (stats["lazy_dup_would_reclaim"], stats["lazy_dup_would_bounce"]) == (2, 1)
    assert store.batch_remove([copies[0]]) == [0]


def test_without_a_capacity_the_duplicate_first_dry_run_is_off(
    cluster, built, monkeypatch
):
    sched, _pool = _lazy(built, 64)
    assert not sched._dup_first
    monkeypatch.setattr(offcfg, "store_tier_horizon_tokens", lambda c, b: 8)
    sched, _pool = _lazy(built, 64, capacity_gib=1)
    assert sched._dup_first and sched._tier_room == 2
    monkeypatch.setenv("ATOM_OFFLOAD_LAZY_DUP_FIRST", "0")
    sched, _pool = _lazy(built, 64, capacity_gib=1)
    assert not sched._dup_first


def test_the_capacity_hint_counts_every_ranks_bytes_at_the_watermark(monkeypatch):
    monkeypatch.setattr(offcfg, "_pp_stage_kv_bytes", lambda c, pp: [100] * pp)
    config = SimpleNamespace(pipeline_parallel_size=4, tensor_parallel_size=2)
    # 4 stages x 2 TP ranks x 100 B a token.
    assert offcfg.store_tier_horizon_tokens(config, 800 * 1000) == 1000
    monkeypatch.setattr(offcfg, "_pp_stage_kv_bytes", lambda c, pp: None)
    assert offcfg.store_tier_horizon_tokens(config, 800 * 1000) is None


# ------------------------------------------------ a P/D producer beside it
@pytest.mark.parametrize("send_first", [False, True])
def test_a_block_a_demotion_pins_and_a_sending_request_holds_is_freed_once(
    cluster, built, send_first
):
    """A demotion pins a finished prompt's blocks; a request of the P/D
    producer hits them, finishes and holds them for its send. Whichever lets
    go first, the block returns to the free list once, saved."""
    sched, pool, _, cold = _cold(built, 2)
    producer = _Producer()
    multi = _multi(producer, sched)
    (req,) = multi.build_connector_meta().metas[1].requests
    free = pool.num_free
    sending = _seq(2, kv_transfer_params={"do_remote_decode": True})
    assert sorted(_hold(pool, sending)) == sorted(cold)  # a prefix hit, shared
    assert pool.num_free == free
    multi.request_finished(sending)
    assert multi.should_defer_free(sending)
    held = list(sending.block_table)

    def send_done():
        producer.send_finished(sending.id)
        for block_id in reversed(held):
            pool.free(block_id)
        multi.source_blocks_released(sending)

    if send_first:
        send_done()
        assert all(pool.is_used(b) for b in cold)  # the pin still holds them
        _report(sched, [req])
    else:
        _report(sched, [req])
        assert all(pool.is_used(b) for b in cold)  # the send still holds them
        send_done()
    assert not any(pool.is_used(b) for b in cold)
    assert pool.num_free == free + 2
    assert _saved(sched, cold) == [True, True]
    assert all(pool.blocks[b].ref_count == 0 for b in cold)


# ------------------------------------------------------------- end to end
def _unbound(built, *, step=STEP, **settings):
    """The lazy scheduler before an engine binds its block manager."""
    sched = LazyMooncakeStoreOffloadScheduler(
        _store_config(
            extra=_extra(chunk_tokens=BLOCK, save_policy="lazy", **settings),
            kv_cache_block_size=BLOCK,
            max_num_batched_tokens=step,
        )
    )
    built.append(sched)
    sched._min_load_tokens = 0
    return sched


def _engine(sched, blocks):
    engine = Scheduler(
        MockConfig(
            enable_prefix_caching=True,
            num_kvcache_blocks=blocks,
            kv_cache_block_size=BLOCK,
            max_num_batched_tokens=sched._config.max_num_batched_tokens,
            max_model_len=256,
            offload_min_load_tokens=0,
        )
    )
    engine.kv_connector = sched
    sched.bind_block_manager(engine.block_manager)
    return engine


def _engine_step(engine, cluster):
    """One engine step (`test_offload_lazy_save._step`), every demotion it
    sends stored by every rank and reported through the engine."""
    result = engine.schedule()
    sched = engine.kv_connector
    if result is None or result[0] is None:
        meta = sched.build_connector_meta() if sched.has_pending_work() else None
    else:
        batch, seqs = result
        engine.postprocess(
            list(seqs.values()),
            ScheduledBatchOutput(
                req_ids=list(seqs),
                token_ids=[(7,)] * len(seqs),
                num_rejected=None,
                num_bonus=None,
                draft_token_ids=None,
            ),
            batch=batch,
        )
        meta = batch.connector_meta_output
    requests = list(meta.requests) if meta else []
    # No request saves its prompt: a save is a demotion.
    assert all(r.save_spec is None or r in _demotions(meta) for r in requests)
    demoted = _demotions(meta)
    if demoted:
        _put_requests(cluster, sched, demoted)
        engine._update_from_kv_xfer_finished(_stored_output(demoted))
    time.sleep(0.001)  # the lookup thread answers between steps
    return requests


def _put_requests(cluster, sched, reqs):
    for req in reqs:
        n = len(req.chunk_hashes) // keys.DIGEST_BYTES
        _put(cluster, sched, [keys.chunk_digest(req.chunk_hashes, i) for i in range(n)])


def _serve(engine, cluster, seq):
    engine.add(seq)
    for _ in range(300):
        if seq.status == SequenceStatus.FINISHED:
            return
        _engine_step(engine, cluster)
    raise AssertionError("the request never finished")


def _settle(engine, cluster):
    """Idle builds until no demotion is due."""
    sched = engine.kv_connector
    for _ in range(20):
        meta = sched.build_connector_meta()
        demoted = _demotions(meta)
        if demoted:
            _put_requests(cluster, sched, demoted)
            engine._update_from_kv_xfer_finished(_stored_output(demoted))
        elif not sched.has_pending_work():
            return
    raise AssertionError("demotions did not settle")


def _in_store(cluster, sched, digests):
    objects = cluster.objects.get(MASTER, {})
    return [_key_of(sched._namespace, d) in objects for d in digests]


def test_the_store_holds_what_hbm_evicted_and_it_reloads_past_the_hbm_hit(
    cluster, built
):
    """`test_offload_lazy_save.test_a_lazy_tier_holds_what_hbm_evicted_and_
    reloads_it`'s pool and steps, over the Store."""
    sched = _unbound(built, step=4 * BLOCK)
    engine = _engine(sched, 10)
    pool = engine.block_manager.kv
    first = _seq(6, sampling_params=SamplingParams(max_tokens=1))
    _serve(engine, cluster, first)
    digests = _digests(first)
    assert len(sched._block_keys) == 6  # keyed at the finish
    assert _in_store(cluster, sched, digests) == [False] * 6
    _settle(engine, cluster)
    # The four coldest, the window past the vacant ones; HBM keeps them too.
    assert _in_store(cluster, sched, digests) == [False] * 2 + [True] * 4
    filler = _seq(6, base=1000, sampling_params=SamplingParams(max_tokens=1))
    _serve(engine, cluster, filler)
    _settle(engine, cluster)
    assert pool.blocks_evicted_dirty == 0  # nothing lost unsaved
    again = Sequence(
        list(first.token_ids[: first.num_prompt_tokens]),
        BLOCK,
        sampling_params=SamplingParams(max_tokens=1),
    )
    engine.add(again)
    loads = []
    for _ in range(300):
        loads += [r for r in _engine_step(engine, cluster) if r.load_spec]
        if loads:
            break
    (load,) = loads
    # HBM's hit ends where the filler evicted; the Store holds the rest but
    # the prompt's last block, which is always recomputed.
    assert again.offload_hbm_probe_tokens == 2 * BLOCK
    assert again.status == SequenceStatus.WAITING_FOR_REMOTE_KVS
    assert load.load_spec.hbm_cached_tokens == 2 * BLOCK
    assert load.load_spec.lmcache_cached_tokens == 5 * BLOCK


def test_early_load_allocates_and_parks_on_a_hit_past_hbm_and_not_without_one(
    cluster, built
):
    """The Store's early load beside an HBM probe first, a pairing only this
    tier runs: a request with Store chunks past its HBM hit is allocated and
    parked; one without is neither (a hit of 0, not of its HBM prefix)."""
    sched = _unbound(built)
    # Large enough that an early load stays under its share of the pool
    # (`ATOM_OFFLOAD_EARLY_LOAD_MAX_FRAC`).
    engine = _engine(sched, 100)
    first = _seq(6, sampling_params=SamplingParams(max_tokens=1))
    _serve(engine, cluster, first)
    prefix = list(first.token_ids[: first.num_prompt_tokens])
    longer = Sequence(
        prefix + list(range(5000, 5000 + 4 * BLOCK + 1)),
        BLOCK,
        sampling_params=SamplingParams(max_tokens=1),
    )
    _put(cluster, sched, _digests(longer)[6:10])  # demoted by an earlier life
    other = Sequence(
        prefix + list(range(7000, 7000 + 4 * BLOCK + 1)),
        BLOCK,
        sampling_params=SamplingParams(max_tokens=1),
    )
    for seq in (longer, other):
        engine.add(seq)
        _answered(sched, seq)
    assert engine._early_load_tier_prefixes() == 1
    # Probed first, then allocated, then parked for the Store's chunks 6-9.
    assert longer.offload_hbm_probe_tokens == 6 * BLOCK
    assert longer.status == SequenceStatus.WAITING_FOR_REMOTE_KVS
    assert longer.num_cached_tokens == 6 * BLOCK
    meta = sched.build_connector_meta()
    (load,) = [r for r in meta.requests if r.load_spec]
    assert (load.load_spec.hbm_cached_tokens, load.load_spec.lmcache_cached_tokens) == (
        6 * BLOCK,
        10 * BLOCK,
    )
    # Nothing past its HBM hit: not allocated, left to prefill at its turn.
    assert other.offload_hbm_probe_tokens == 6 * BLOCK
    assert other.status == SequenceStatus.WAITING and not other.block_table
    assert str(other.id) not in sched._load_specs


@pytest.mark.parametrize("queued", [False, True])
def test_a_request_queued_past_the_lease_still_loads_from_the_store(
    cluster, built, queued
):
    """Its lookup left on arrival (`offer_lookups`) and was answered. Taken at
    once, the request parks for its load. Left untaken for longer than the
    lease -- the request queued behind full sequence slots -- it still parks
    for its load rather than run without one: the answer is asked again and
    the request waits for it."""
    lease = 0.5
    sched = _unbound(built, lease_ttl_s=lease)
    engine = _engine(sched, 100)
    seq = _prompt(6)
    _put(cluster, sched, _digests(seq))  # demoted by an earlier life
    engine.add(seq)
    sched.offer_lookups([seq])
    _wait_answer(sched, seq)
    if queued:
        time.sleep(lease + 0.1)
    loads = []
    for _ in range(300):
        loads += [r for r in _engine_step(engine, cluster) if r.load_spec]
        if loads or seq.status not in (
            SequenceStatus.WAITING,
            SequenceStatus.WAITING_FOR_REMOTE_KVS,
        ):
            break
    assert seq.status == SequenceStatus.WAITING_FOR_REMOTE_KVS
    (load,) = loads
    assert (load.load_spec.hbm_cached_tokens, load.load_spec.lmcache_cached_tokens) == (
        0,
        6 * BLOCK,
    )
    stats = sched.get_statistics()
    assert stats["lazy_lookup_reasked"] == (1 if queued else 0)
    assert stats["lazy_answer_stale"] == 0


def test_a_request_deferred_on_arrival_then_queued_past_the_lease_still_loads(
    cluster, built, monkeypatch
):
    """Phase 2 saw the request's arrival query in flight, which starts its
    defer clock; then full sequence slots made Phase 2 break before reaching
    it for longer than a lease. When a slot frees while the answer asked again
    is still in flight, the request is waited for and parks for its load,
    rather than admitted on a defer window that ran out while it queued.
    Scaled from 120 s / 2 s (lease / defer window) to 0.6 s / 0.3 s."""
    lease = 0.6
    monkeypatch.setenv("OFFLOAD_LOOKUP_DEFER_S", "0.3")
    sched = _unbound(built, step=4 * BLOCK, lease_ttl_s=lease)
    engine = Scheduler(
        MockConfig(
            enable_prefix_caching=True,
            num_kvcache_blocks=6000,  # the fillers decode through the test
            kv_cache_block_size=BLOCK,
            max_num_batched_tokens=sched._config.max_num_batched_tokens,
            max_model_len=100_000,
            offload_min_load_tokens=0,
        )
    )
    engine.kv_connector = sched
    sched.bind_block_manager(engine.block_manager)
    seq = _prompt(6)
    _put(cluster, sched, _digests(seq))  # demoted by an earlier life
    held = _HeldQueries(sched, monkeypatch)
    engine.add(seq)
    sched.offer_lookups([seq])
    _engine_step(engine, cluster)  # its query in flight: the defer clock starts
    assert seq.status == SequenceStatus.WAITING
    assert str(seq.id) in sched._lookup_defer_since
    fillers = [
        Sequence(
            [900 + 10 * i, 901 + 10 * i, 902 + 10 * i],
            BLOCK,
            sampling_params=SamplingParams(max_tokens=100_000),
        )
        for i in range(engine.max_num_seqs)
    ]
    for filler in fillers:
        engine.add(filler)
    _engine_step(engine, cluster)
    held.release.set()
    _wait_answer(sched, seq)
    assert len(engine.running) == engine.max_num_seqs
    assert seq.status == SequenceStatus.WAITING
    # Queued behind the full slots for longer than a lease.
    started = time.monotonic()
    while time.monotonic() - started < lease + 0.1:
        _engine_step(engine, cluster)
    assert seq.status == SequenceStatus.WAITING
    # A slot frees while the next answer asked again is in flight.
    held.release.clear()
    time.sleep(lease + 0.05)
    engine.abort_request(fillers[0].id)
    loads = [r for r in _engine_step(engine, cluster) if r.load_spec]
    held.release.set()
    for _ in range(300):
        if loads or seq.status != SequenceStatus.WAITING:
            break
        loads += [r for r in _engine_step(engine, cluster) if r.load_spec]
    assert len(loads) == 1, f"loads={len(loads)}, the request {seq.status.name}"
    assert seq.status == SequenceStatus.WAITING_FOR_REMOTE_KVS
    (load,) = loads
    assert (load.load_spec.hbm_cached_tokens, load.load_spec.lmcache_cached_tokens) == (
        0,
        6 * BLOCK,
    )
    assert sched._perf_count("lookup_defer_expired") == 0
