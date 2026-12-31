# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""MiniMax-M3's split index cache (``ATOM_M3_INDEX_CACHE_SPLIT``), off the GPU.

Under indexer CP rank ``r`` scores only the blocks at positions ``b`` with
``b % P == r``; split, it also holds only those pages, page ``p`` on rank
``p % P`` at row ``p // P``. That holds only if every block a table puts at
position ``b`` has ``p % P == b % P``, so the pieces tested here are the ones
that keep or rely on that invariant:

* the gate: off unless asked for, and refused wherever a rank would prefill;
* the pool and the manager: a block per position class, and admission that
  asks each class for its share instead of the pool for a total;
* the scheduler: a request that would prefill on a split decode is finished,
  not run;
* the addressing: the index write's slot mapping, a split transfer region and
  the producer's split writes.
"""

import array
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from aiter_stub import atom_without_aiter, stubbed_aiter
from conftest import MockConfig

from atom.distributed import indexer_cp
from atom.entrypoints.openai.protocol import ServerAborted, raise_for_server_abort
from atom.model_engine.block_manager import (
    AdmissionProbe,
    BlockManager,
    ResidueClassBlockManager,
)
from atom.model_engine.block_pool import BlockPool, ResidueClassBlockPool
from atom.model_engine.page_unit_checkpoint import (
    PagedStateCheckpointSpec,
    PageUnitCheckpointStore,
)
from atom.model_engine.request import server_abort
from atom.model_engine.scheduler import Scheduler
from atom.model_ops.minimax_m3.geometry import split_index_slots

with stubbed_aiter():
    from atom.kv_transfer.disaggregation.mooncake import mooncake_connector as mc

P = 4
CONSUMER = {"kv_connector": "mooncake", "kv_role": "kv_consumer"}


# ──────────────────────────────────────────────────────────────── gate ──


def _config(indexer_cp=True, block=128, kvt=CONSUMER, tp=P):
    return SimpleNamespace(
        dcp_config=SimpleNamespace(indexer_dcp_only=indexer_cp),
        kv_cache_block_size=block,
        kv_transfer_config=kvt,
        tensor_parallel_size=tp,
    )


@pytest.fixture
def split_on(monkeypatch):
    monkeypatch.setenv("ATOM_M3_INDEX_CACHE_SPLIT", "1")
    monkeypatch.setattr(indexer_cp, "is_plugin_mode", lambda: False)


def test_off_by_default_even_under_indexer_cp(monkeypatch):
    # ATOM_M3_INDEXER_CP alone keeps the whole cache on every rank: aggregated
    # serving with it prefills, which a split rank cannot.
    monkeypatch.delenv("ATOM_M3_INDEX_CACHE_SPLIT", raising=False)
    assert indexer_cp.index_cache_splits(_config(kvt={})) == 1
    assert indexer_cp.index_cache_splits(_config()) == 1


def test_mooncake_consumer_splits_tp_ways(split_on):
    assert indexer_cp.index_cache_splits(_config()) == P


@pytest.mark.parametrize(
    "config, error, match",
    [
        (_config(indexer_cp=False), ValueError, "ATOM_M3_INDEXER_CP=1"),
        (_config(block=64), ValueError, "--block-size 64"),
        # aggregated serving: its prefills would need the whole cache
        (_config(kvt={}), NotImplementedError, "Mooncake P/D decode"),
        (
            _config(kvt={"kv_connector": "mooncake", "kv_role": "kv_producer"}),
            NotImplementedError,
            "Mooncake P/D decode",
        ),
        (
            _config(kvt={"kv_connector": "lmcache_offload", "kv_role": "kv_both"}),
            NotImplementedError,
            "Mooncake P/D decode",
        ),
    ],
)
def test_refused_where_a_rank_would_prefill(split_on, config, error, match):
    with pytest.raises(error, match=match):
        indexer_cp.index_cache_splits(config)


def test_refused_in_plugin_mode(monkeypatch):
    monkeypatch.setenv("ATOM_M3_INDEX_CACHE_SPLIT", "1")
    monkeypatch.setattr(indexer_cp, "is_plugin_mode", lambda: True)
    with pytest.raises(NotImplementedError, match="ATOM-native"):
        indexer_cp.index_cache_splits(_config())


# ──────────────────────────────────────────────────────────────── pool ──


def _counts(pool):
    return [pool.num_free_in_class(r) for r in range(pool.residue_classes)]


def test_one_class_is_mains_pool_in_mains_order():
    # flag off: `make_block_pool` builds the plain `BlockPool`, which pops
    # vacant ids lowest first, then cached blocks least recently freed first
    from atom.model_engine.kv_block_pool import make_block_pool

    config = MockConfig()
    pool = make_block_pool(config, 8)
    assert type(pool) is BlockPool
    assert type(make_block_pool(config, 8, residue_classes=P)) is (
        ResidueClassBlockPool
    )
    taken = [pool.pop() for _ in range(3)]
    assert taken == [0, 1, 2]
    for i, block_id in enumerate(taken):
        pool.allocate(block_id)
        pool.publish(block_id, 100 + i, array.array("i", [i]))
    for block_id in (2, 0, 1):  # cached in this order
        pool.free(block_id)
    assert [pool.pop() for _ in range(8)] == [3, 4, 5, 6, 7, 2, 0, 1]


class TestResidueClasses:
    def test_pop_takes_the_class_asked_for(self):
        pool = ResidueClassBlockPool(16, residue_classes=P)
        for position in range(16):
            block_id = pool.pop(position)
            pool.allocate(block_id)
            assert block_id % P == position % P
        assert _counts(pool) == [0, 0, 0, 0]

    def test_counts_follow_every_way_a_block_moves(self):
        pool = ResidueClassBlockPool(8, max_blocks=12, residue_classes=P)
        assert _counts(pool) == [2, 2, 2, 2]
        block_id = pool.pop(1)
        pool.allocate(block_id)
        assert _counts(pool) == [2, 1, 2, 2]
        # published and released: still free, still its class
        pool.publish(block_id, 77, array.array("i", [77]))
        pool.free(block_id)
        assert _counts(pool) == [2, 2, 2, 2]
        # a prefix hit claims that very block
        pool.claim(block_id)
        assert _counts(pool) == [2, 1, 2, 2]
        pool.free(block_id)
        assert pool.extend(4) == 4
        assert _counts(pool) == [3, 3, 3, 3]

    def test_empty_class_raises_without_spending_another(self):
        pool = ResidueClassBlockPool(8, residue_classes=P)
        for position in (2, 6):
            pool.allocate(pool.pop(position))
        with pytest.raises(AssertionError, match="No free blocks"):
            pool.pop(2)
        assert _counts(pool) == [2, 2, 0, 2]
        assert pool.num_free == 6

    def test_pop_prefers_vacant_then_cached_within_the_class(self):
        pool = ResidueClassBlockPool(8, residue_classes=P)
        ids = [pool.pop(0), pool.pop(0)]  # 0 and 4
        for i, block_id in enumerate(ids):
            pool.allocate(block_id)
            pool.publish(block_id, 100 + i, array.array("i", [i]))
        pool.free(ids[1])  # cached first: 4, then 0
        pool.free(ids[0])
        assert pool.pop(0) == 4  # least recently freed cached block
        assert pool.pop(1) == 1  # vacant, lowest id

    def test_raw_units_take_any_class(self):
        pool = ResidueClassBlockPool(8, residue_classes=P)
        units = pool.reserve_units(3, owner="ckpt")
        assert units == [0, 1, 2]
        assert _counts(pool) == [1, 1, 1, 2]

    def test_free_many_and_claim_many_keep_each_block_in_its_class(self):
        # `BlockPool.free_many` / `claim_many` (main's linked release order):
        # a freed block is linked into its own class's list, a claimed one
        # leaves it, and a class pops its cached blocks least recently freed
        # first
        pool = ResidueClassBlockPool(16, residue_classes=P)
        taken = [pool.pop(r) for r in (0, 1, 0, 1, 2)]  # 0, 1, 4, 5, 2
        for i, block_id in enumerate(taken):
            pool.allocate(block_id)
            pool.publish(block_id, 100 + i, array.array("i", [i]))
        pool.free_many([4, 1, 0, 5, 2])
        assert pool.num_reusable_free == 5
        assert list(pool._cached.in_class(0)) == [4, 0]
        assert list(pool._cached.in_class(1)) == [1, 5]
        pool.claim_many([0, 5])  # prefix hits on blocks 0 and 5
        assert list(pool._cached.in_class(0)) == [4]
        assert list(pool._cached.in_class(1)) == [1]
        assert _counts(pool) == [3, 3, 4, 4]
        for residue in (0, 1):  # spend the vacant ids first
            for _ in range(2):
                pool.allocate(pool.pop(residue))
        assert pool.pop(0) == 4 and pool.pop(1) == 1  # then the cached ones
        with pytest.raises(AssertionError, match="No free blocks"):
            pool.pop(0)

    def test_slru_protects_and_trims_per_class(self):
        # a reused block goes to its class's protected list; allocating it
        # again unlinks it there (`BlockPool._unindex`); past the pool's bound
        # the classes demote in turn
        pool = ResidueClassBlockPool(
            8, residue_classes=P, cache_policy="slru", protected_ratio=0.25
        )
        ids = [pool.pop(r) for r in range(P)]  # 0, 1, 2, 3
        for block_id in ids:
            pool.allocate(block_id)
            pool.publish(block_id, 200 + block_id, array.array("i", [block_id]))
            pool.claim(block_id)  # reused: protected on release
        for block_id in ids:
            pool.free(block_id)
            pool.free(block_id)
        # bound 2: two of the four were demoted to their classes' cached lists
        assert len(pool._protected) == 2 and len(pool._cached) == 2
        assert set(pool._protected) | set(pool._cached) == set(ids)
        survivor = next(iter(pool._protected))
        pool.allocate(survivor)  # off the protected list, content dropped
        assert survivor not in pool._protected and pool.lookup(200 + survivor) < 0

    def test_next_release_and_clear_index_cover_every_class(self, monkeypatch):
        # `next_reusable_release`: the oldest of the classes' cached fronts.
        # `clear_index` (`/reset_prefix_cache`): every class's list emptied and
        # every class's vacant heap redrawn, so each class pops lowest first
        # and a block freed afterwards is its class list's only member.
        from atom.model_engine import block_pool

        pool = ResidueClassBlockPool(16, residue_classes=P)
        pool.stamp_release = True
        taken = [pool.pop(0), pool.pop(1), pool.pop(0)]  # 0, 1, 4
        for block_id in taken:
            pool.allocate(block_id)
            pool.publish(block_id, 300 + block_id, array.array("i", [block_id]))
        stamps = iter([20.0, 10.0, 30.0, 40.0])
        monkeypatch.setattr(block_pool, "monotonic", lambda: next(stamps))
        for block_id in taken:  # class 0 front at 20, class 1 front at 10
            pool.free(block_id)
        assert pool.next_reusable_release() == 10.0
        pool.clear_index()
        assert pool.num_reusable_free == 0 and pool.next_reusable_release() is None
        popped = [[pool.pop(r) for _ in range(4)] for r in range(P)]
        assert popped == [[r, r + 4, r + 8, r + 12] for r in range(P)]
        pool.allocate(5)
        pool.publish(5, 305, array.array("i", [5]))
        pool.free(5)
        assert [list(pool._cached.in_class(r)) for r in range(P)] == [[], [5], [], []]

    def test_pop_reads_only_its_own_class(self, monkeypatch):
        # One class spent, the others full of vacant and cached blocks: taking
        # from that class must not walk the others' free ids.
        from atom.model_engine import block_pool

        pool = ResidueClassBlockPool(4096, residue_classes=P)
        taken = [pool.pop(0) for _ in range(1024)]
        for block_id in taken:
            pool.allocate(block_id)
        others = [pool.pop(r) for r in (1, 2, 3) for _ in range(256)]
        for i, block_id in enumerate(others):
            pool.allocate(block_id)
            pool.publish(block_id, 1000 + i, array.array("i", [i]))
            pool.free(block_id)  # cached in its own class
        pool.free(taken[-1])  # one vacant block of class 0
        pops = []
        real = block_pool.heappop
        monkeypatch.setattr(
            block_pool, "heappop", lambda heap: pops.append(1) or real(heap)
        )
        assert pool.pop(0) == taken[-1]
        assert len(pops) == 1
        pool.allocate(taken[-1])
        with pytest.raises(AssertionError, match="No free blocks"):
            pool.pop(0)
        assert len(pops) == 1
        assert _counts(pool) == [0, 1024, 1024, 1024]

    def test_retire_top_keeps_the_class_of_a_moved_block(self):
        pool = ResidueClassBlockPool(8, residue_classes=P)
        for position in range(8):
            pool.allocate(pool.pop(position))
        pool.free(3)  # the only free block of class 3
        pool.free(0)
        retired = pool.retire_top()  # block 7, class 3, in use
        assert retired.retired == 7 and retired.moved_to == 3


# ───────────────────────────────────────────────────── PAGE checkpoints ──


def _checkpoint_store(num_units=8, units_per_image=2):
    pool = ResidueClassBlockPool(num_units, residue_classes=P)
    store = PageUnitCheckpointStore(
        pool,
        PagedStateCheckpointSpec(
            page_unit_bytes=10,
            slot_bytes=10 * units_per_image,
            layout_id="split-test",
            image_bytes=10 * units_per_image,
        ),
    )
    return pool, store


def test_checkpoint_units_keep_the_classes_even():
    # an image's units hold no position: each comes from the fullest class
    pool, store = _checkpoint_store(units_per_image=4)
    assert store.begin_store(1, src_slot=0) is not None
    assert _counts(pool) == [1, 1, 1, 1]


def test_checkpoint_eviction_counts_each_class():
    pool, store = _checkpoint_store()
    assert store.begin_store(1, src_slot=0) is not None  # units of classes 0, 1
    store.complete_inflight()
    for residue in (0, 1):  # use up the rest of classes 0 and 1
        pool.allocate(pool.pop(residue))
    assert _counts(pool) == [0, 0, 2, 2]
    # evicting the image frees one unit of class 0, none of a second
    assert store.has_available_units(1, class_need=[1, 0, 0, 0])
    assert not store.has_available_units(2, class_need=[2, 0, 0, 0])
    assert not store.ensure_free_units(2, class_need=[2, 0, 0, 0])
    assert store.lookup(1) >= 0  # refused before anything was spent
    assert store.ensure_free_units(1, class_need=[1, 0, 0, 0])
    assert store.lookup(1) < 0 and _counts(pool) == [1, 1, 2, 2]


def test_class_eviction_keeps_images_of_no_short_class():
    pool, store = _checkpoint_store()
    for prefix in (1, 2):  # image 1: classes 0, 1; image 2: classes 2, 3
        assert store.begin_store(prefix, src_slot=0) is not None
        store.complete_inflight()
    pool.allocate(pool.pop(2))  # class 2's last free unit
    assert _counts(pool) == [1, 1, 0, 1]
    # image 1 is older but frees nothing of class 2: image 2 goes, 1 stays
    assert store.ensure_free_units(1, class_need=[0, 0, 1, 0])
    assert store.lookup(1) >= 0 and store.lookup(2) < 0
    assert _counts(pool) == [1, 1, 1, 2]


def test_split_index_is_no_part_of_a_checkpoint_unit():
    # a split index field holds this rank's pages at `p // P`, so an image keeps
    # to the other fields (and the draft window skips the split regions)
    with atom_without_aiter() as load:
        aa = load("atom.model_ops.attentions.aiter_attention")
        field = load("atom.model_ops.attentions.pool_layout.entry_arena").EntryField
        builder = aa.AiterAttentionMetadataBuilder.__new__(
            aa.AiterAttentionMetadataBuilder
        )
        pool = SimpleNamespace(
            field_groups=[
                [field("k", 2, (8,), torch.uint8), field("v", 2, (8,), torch.uint8)],
                [],
                [field("index", 2 + P - 1, (4 // P,), torch.uint8)],
            ]
        )
        builder._declare_kv_pools = lambda: {"g": pool}
        builder._index_cache_splits = P
        assert builder.checkpoint_page_unit_bytes() == 2 * 8 * 2


# ───────────────────────────────────────────────────────────── manager ──


def _split_manager(monkeypatch, num_blocks, prefix_caching=False):
    return ResidueClassBlockManager(
        MockConfig(
            num_kvcache_blocks=num_blocks,
            kv_cache_block_size=4,
            enable_prefix_caching=prefix_caching,
            max_model_len=256,
            kv_block_residue_classes=P,
        )
    )


def test_one_class_takes_no_class_path(monkeypatch, seq_factory):
    # flag off, the scheduler builds main's manager over main's pool: neither
    # has a class path to take
    bm = Scheduler(
        MockConfig(num_kvcache_blocks=16, kv_cache_block_size=4, max_model_len=256)
    ).block_manager
    assert type(bm) is BlockManager and type(bm.kv) is BlockPool
    assert not hasattr(bm, "_class_need") and not hasattr(bm, "classes_hold")
    split = Scheduler(MockConfig(num_kvcache_blocks=16, kv_block_residue_classes=P))
    assert type(split.block_manager) is ResidueClassBlockManager
    # P/D admission's free-KV check: main's total, bound once
    from atom.kv_transfer.disaggregation.pd_admission import PdAdmissionController

    policy = PdAdmissionController(None, 1024, None, bm, reserve_tokens=4)
    assert policy._has_kv_room == policy._has_kv_room_total
    seq = seq_factory(list(range(3, 9)))
    assert bm.can_allocate(seq) >= 0
    bm.allocate(seq)
    for _ in range(4):
        seq.append_token(5)
        assert bm.can_append(seq)
        bm.may_append(seq)
    assert len(seq.block_table) == 3
    bm.deallocate(seq)


@pytest.mark.parametrize("store", [None, "paged_state", "swa"])
def test_can_append_asks_what_has_page_units_asks(seq_factory, store):
    # `can_append` inlines `_has_page_units`: each checkpoint store that can
    # give units back answers both alike
    bm = BlockManager(
        MockConfig(num_kvcache_blocks=2, kv_cache_block_size=4, max_model_len=256)
    )
    seq = seq_factory(list(range(3, 11)))  # two full blocks: the pool is full
    bm.allocate(seq)
    seq.append_token(5)
    needed = bm.append_blocks_needed(seq, 1, 0)
    assert needed == 1 and bm.kv.num_free == 0
    if store is not None:
        spare = SimpleNamespace(has_available_units=lambda count, **kw: count <= 1)
        setattr(bm, f"{store}_checkpoints", spare)
    assert bm.can_append(seq) is bm._has_page_units(needed) is (store is not None)


def test_split_pool_drops_a_copy_the_index_does_not_name():
    # `BlockPool.dedupe`: the dead copy's unit goes to its own class's heap
    pool = ResidueClassBlockPool(8, residue_classes=P)
    pool.dedupe = True
    first, second = pool.pop(1), pool.pop(1)  # 1, 5
    for block_id in (first, second):
        pool.allocate(block_id)
        pool.publish(block_id, 77, array.array("i", [7]))
    pool.free(first)  # the index names `second`
    assert pool.num_reusable_free == 0 and _counts(pool) == [2, 1, 2, 2]
    assert pool.pop(1) == first
    pool.free_many([second])
    assert list(pool._cached.in_class(1)) == [second]


def test_split_decode_runs_without_queue_retention(monkeypatch):
    # `ATOM_SCHED_RETAIN_WAITING_PREFIX` orders a `RetainingBlockPool`; a
    # split decode keeps its own pool and says retention is off
    from atom.utils import envs

    monkeypatch.setenv("ATOM_SCHED_RETAIN_WAITING_PREFIX", "1")
    assert envs.ATOM_SCHED_RETAIN_WAITING_PREFIX
    config = {"num_kvcache_blocks": 16, "enable_prefix_caching": True}
    split = Scheduler(MockConfig(kv_block_residue_classes=P, **config))
    assert type(split.block_manager.kv) is ResidueClassBlockPool
    assert split.waiting_retention is None
    assert Scheduler(MockConfig(**config)).waiting_retention is not None


def test_pd_growth_reserve_counts_each_class(monkeypatch, seq_factory):
    # `pd_admission`'s growth reserve: the pool's total can cover it while the
    # class the next decode blocks come from cannot, so that one defers too
    from atom.kv_transfer.disaggregation.pd_admission import PdAdmissionController
    from atom.sampling_params import SamplingParams

    def admits(class3_spent):
        bm = _split_manager(monkeypatch, 16)
        for _ in range(class3_spent):
            bm.kv.allocate(bm.kv.pop(3))
        policy = PdAdmissionController(
            None,
            1024,
            SimpleNamespace(pd_receive_block_offset=lambda seq, n, cached: 0),
            bm,
            reserve_tokens=4,
        )
        params = SamplingParams(max_tokens=100)
        running = seq_factory(list(range(3, 15)), sampling_params=params)
        bm.allocate(running)  # positions 0-2; grows into position 3: class 3
        candidate = seq_factory(list(range(20, 32)), sampling_params=params)
        probe = SimpleNamespace(num_cached_blocks=0, num_new_blocks=3)
        # 13 - 3 free past the candidate's prompt, 2 reserved: the total holds
        assert bm.kv.num_free - 3 - 2 >= 0
        assert policy._has_kv_room == policy._has_kv_room_by_class
        ok, _ = policy.check(candidate, probe, running=[running])
        return ok, policy.deferred["free_kv"]

    assert admits(class3_spent=2) == (True, 0)  # class 3: 2 free, 2 reserved
    assert admits(class3_spent=3) == (False, 1)  # class 3: 1 free, 2 reserved


def test_flag_off_pops_without_a_position(monkeypatch, seq_factory):
    # a connector's pool (`KVBlockPool.pop`, UMBP's) takes no position
    bm = BlockManager(
        MockConfig(num_kvcache_blocks=16, kv_cache_block_size=4, max_model_len=256)
    )
    pop = bm.kv.pop
    monkeypatch.setattr(bm.kv, "pop", lambda: pop())
    seq = seq_factory([1, 2, 3, 4, 5, 6])
    assert bm.can_allocate(seq) >= 0
    bm.allocate(seq)
    assert len(seq.block_table) == 2


def _assert_classes(seq):
    assert all(b % P == i % P for i, b in enumerate(seq.block_table)), seq.block_table


class TestManager:
    def test_every_position_gets_its_class(self, monkeypatch, seq_factory):
        bm = _split_manager(monkeypatch, 32)
        seq = seq_factory(list(range(1, 23)))  # 6 blocks
        assert bm.can_allocate(seq) >= 0
        bm.allocate(seq)
        _assert_classes(seq)
        for token in range(10):
            seq.append_token(100 + token)
            assert bm.can_append(seq)
            bm.may_append(seq)
        _assert_classes(seq)

    def test_admission_asks_each_class_not_the_total(self, monkeypatch, seq_factory):
        bm = _split_manager(monkeypatch, 16)
        # four one-block requests take all of class 0
        for i in range(4):
            seq = seq_factory([10 * i + 1, 10 * i + 2, 10 * i + 3])
            assert bm.can_allocate(seq) >= 0
            bm.allocate(seq)
            _assert_classes(seq)
        assert bm.kv.num_free == 12 and bm.kv.num_free_in_class(0) == 0
        # 12 blocks free, but a request's first block is class 0: refuse it
        # rather than admit it and fail inside `allocate`
        assert bm.can_allocate(seq_factory([7, 7, 7])) < 0

    def test_receive_lowering_checks_its_positions(self, monkeypatch, seq_factory):
        # a P/D receive lowering its HBM hit (`lower_hit_to_receive`) asks each
        # class for its share of the receive's positions, as `can_allocate` does
        bm = _split_manager(monkeypatch, 32)
        seq = seq_factory(list(range(1, 23)))
        spans = []
        class_need = bm._class_need
        monkeypatch.setattr(
            bm,
            "_class_need",
            lambda count, span: spans.append(span) or class_need(count, span),
        )
        probe = AdmissionProbe(
            num_cached_blocks=4, block_hashes=[11, 12, 13, 14], num_new_blocks=2
        )
        assert bm.lower_hit_to_receive(probe, 1, seq)
        assert spans == [bm._admission_span(seq)]
        assert probe.num_cached_blocks == 1

    def test_append_needs_the_next_position_class(self, monkeypatch, seq_factory):
        bm = _split_manager(monkeypatch, 8)
        seq = seq_factory([1, 2, 3, 4])  # one full block, position 0
        bm.allocate(seq)
        other = seq_factory([5, 6, 7, 8, 9, 10, 11, 12, 13])  # positions 0..2
        bm.allocate(other)
        # take class 1's last free block: position 1 of `seq` has no class 1
        bm.kv.allocate(bm.kv.pop(1))
        assert bm.kv.num_free_in_class(1) == 0 and bm.kv.num_free > 0
        seq.append_token(99)
        assert not bm.can_append(seq)

    def test_prefix_hit_blocks_stay_in_their_class(self, monkeypatch, seq_factory):
        bm = _split_manager(monkeypatch, 32, prefix_caching=True)
        prompt = list(range(1, 18))  # 5 blocks, 4 full
        first = seq_factory(prompt)
        bm.allocate(first, 0)
        bm.hash_blocks(first, len(prompt))
        _assert_classes(first)
        resident = list(first.block_table[:4])
        bm.deallocate(first)
        second = seq_factory(prompt[:16] + [500, 501])
        hit = bm.can_allocate(second)
        assert hit == 4
        bm.allocate(second, hit)
        _assert_classes(second)
        assert list(second.block_table[:hit]) == resident


# ─────────────────────────────────────────────────────────── scheduler ──


def _refusal(splits, kv_transfer_params):
    host = SimpleNamespace(can_recompute_prompts=splits == 1)
    seq = SimpleNamespace(kv_transfer_params=kv_transfer_params)
    return Scheduler._local_prefill_refusal(host, seq)


def test_whole_cache_prefills_anything():
    assert _refusal(1, None) is None


def test_split_decode_admits_only_remote_prefills():
    assert _refusal(P, {"do_remote_prefill": True}) is None
    # preempted or a failed transfer (the connector cleared the flag at
    # admission), or a request sent straight to the decode
    assert "can_recompute_prompts" in _refusal(P, {"do_remote_prefill": False})
    assert "can_recompute_prompts" in _refusal(P, None)


def test_a_split_decode_cannot_recompute_prompts():
    # so a KV pool change is refused (`EngineCore.prepare_kv_change`) rather
    # than preempting every running request into a server abort
    split = Scheduler(MockConfig(num_kvcache_blocks=32, kv_block_residue_classes=P))
    assert split.can_recompute_prompts is False
    assert Scheduler(MockConfig(num_kvcache_blocks=32)).can_recompute_prompts


def test_schedule_ends_a_local_prefill_on_a_split_decode(monkeypatch, seq_factory):
    # through `schedule`: a request with no remote KV is never prefilled here
    sched = Scheduler(
        MockConfig(
            num_kvcache_blocks=32,
            kv_cache_block_size=4,
            max_model_len=256,
            kv_block_residue_classes=P,
        )
    )
    seq = seq_factory([1, 2, 3, 4, 5])
    sched.extend([seq])
    sched.schedule()
    assert [s.id for s in sched.take_rejected()] == [seq.id]
    assert server_abort(seq.leave_reason) is not None


@pytest.mark.parametrize("splits", [1, P])
def test_a_failed_transfer_is_a_server_abort_on_a_split_decode(seq_factory, splits):
    # through the connector's report: the client of a split decode is answered
    # 503 and can retry; elsewhere the request ends as it does on main
    from atom.kv_transfer.disaggregation.types import KVConnectorOutput
    from atom.model_engine.sequence import SequenceStatus

    sched = Scheduler(
        MockConfig(
            num_kvcache_blocks=32,
            kv_cache_block_size=4,
            max_model_len=256,
            kv_block_residue_classes=splits,
        )
    )
    seq = seq_factory([1, 2, 3, 4, 5], kv_transfer_params={"do_remote_prefill": False})
    sched.extend([seq])
    sched.block_manager.allocate(seq)
    seq.status = SequenceStatus.WAITING_FOR_REMOTE_KVS
    sched._update_from_kv_xfer_finished(KVConnectorOutput(failed_recving={seq.id}))
    assert [s.id for s in sched.take_rejected()] == [seq.id]
    if splits == 1:
        assert seq.leave_reason == "aborted"
        return
    with pytest.raises(ServerAborted, match="KV transfer failed"):
        raise_for_server_abort(seq.leave_reason)


@pytest.mark.parametrize("null_block", [False, True])
def test_a_prompt_no_class_can_hold_is_refused_not_parked(
    monkeypatch, seq_factory, null_block
):
    # block 0 reserved, class 0 has 3 of 16 blocks: 12 blocks is the longest
    # prompt, though 15 are usable, and a longer one is refused at once instead
    # of heading the queue for good
    if null_block:
        from atom.model_engine import block_manager as bm_module

        make = bm_module.make_block_pool
        monkeypatch.setattr(
            bm_module,
            "make_block_pool",
            lambda *a, **kw: make(*a, **{**kw, "reserve_null_block": True}),
        )
    sched = Scheduler(
        MockConfig(
            num_kvcache_blocks=16,
            kv_cache_block_size=4,
            max_model_len=256,
            max_num_batched_tokens=256,
            kv_block_residue_classes=P,
        )
    )
    bm, longest = sched.block_manager, 12 if null_block else 16
    assert bm.kv.num_usable_blocks == 16 - null_block
    assert bm.max_prompt_blocks == longest and bm.max_pool_tokens == 4 * longest
    for blocks in range(1, 18):
        seq = seq_factory(list(range(4 * blocks)))
        fits = bm.can_allocate(seq, record=False) >= 0
        assert fits is (blocks <= longest)
        # the static check and the allocator agree at every length
        assert (sched._unschedulable_reason(seq) is None) is fits
    if null_block:
        reason = sched._unschedulable_reason(seq_factory(list(range(4 * 13))))
        assert "of a pool of 15, one prompt can use 12" in reason


def test_the_longest_prompt_follows_an_uneven_pool():
    # a pool whose count is no multiple of P: the class that runs out first
    bm = SimpleNamespace(residue_classes=P)
    for blocks in range(P, 3 * P):
        for null_block in (False, True):
            bm.kv = ResidueClassBlockPool(
                blocks, residue_classes=P, reserve_null_block=null_block
            )
            free = _counts(bm.kv)
            assert [bm.kv.num_usable_in_class(r) for r in range(P)] == free
            longest = max(
                n
                for n in range(blocks + 1)
                if all(len(range(r, n, P)) <= free[r] for r in range(P))
            )
            assert ResidueClassBlockManager.max_prompt_blocks.fget(bm) == longest


def test_a_refused_request_is_a_server_abort():
    # a preempted request already streamed part of its output: the client is
    # answered an error it can retry, not a completion cut short
    reason = _refusal(P, None)
    assert server_abort(reason) is not None
    with pytest.raises(ServerAborted, match="can_recompute_prompts"):
        raise_for_server_abort(reason)


# ────────────────────────────────────────────────────────── addressing ──


@pytest.mark.parametrize("flag", [False, True])
def test_the_flag_reaches_the_layer_and_its_index_cache(monkeypatch, flag):
    # the production path, no hand-set split: a real `Config` with the flag on,
    # the attention impl's own `__init__`, the builder's index cache geometry
    from atom.config import DCPConfig
    from tests.test_minimax_m3_mxfp4_cache import _m3, sparse_hf

    monkeypatch.setenv("ATOM_M3_INDEXER_CP", "1")
    monkeypatch.setenv("ATOM_M3_INDEX_CACHE_SPLIT", str(int(flag)))
    with monkeypatch.context() as stubs:  # its chip probe, off before the layer's
        config = _m3(
            stubs,
            tensor_parallel_size=P,
            hf={**sparse_hf(sparse_index_dim=128), "num_key_value_heads": P},
            dcp_config=DCPConfig(indexer_dcp_only=True),
            kv_transfer_config=dict(CONSUMER),
            index_cache_dtype="fp4",
        )
    splits = P if flag else 1
    assert config.kv_block_residue_classes == splits
    with atom_without_aiter() as load:
        _check_split_wiring(load, monkeypatch, config, splits)


def _check_split_wiring(load, monkeypatch, config, splits):
    attention_mha = load("atom.model_ops.attention_mha")
    aa = load("atom.model_ops.attentions.aiter_attention")
    mha_kv_pool = load("atom.model_ops.attentions.mha_kv_pool")
    cp = load("atom.distributed.indexer_cp")

    def base_init(self, **kwargs):  # it allocates on the GPU
        torch.nn.Module.__init__(self)
        self.kv_cache_dtype = kwargs["kv_cache_dtype"]

    monkeypatch.setattr(attention_mha.PagedAttentionImpl, "__init__", base_init)
    monkeypatch.setattr(attention_mha, "get_current_atom_config", lambda: config)
    monkeypatch.setattr(cp, "indexer_cp_enabled", lambda: True)
    monkeypatch.setattr(cp, "get_indexer_cp_group", lambda: object())
    monkeypatch.setattr(cp, "get_indexer_cp_rank", lambda: 1)
    monkeypatch.setattr(cp, "get_indexer_cp_world_size", lambda: P)

    def layer():
        return attention_mha.SparseMHAPagedAttentionImpl(
            num_heads=1,
            head_dim=128,
            scale=1.0,
            num_kv_heads=1,
            kv_cache_dtype="fp8",
            index_head_dim=128,
            topk=16,
        )

    assert layer().index_cache_splits == splits
    if splits > 1:  # a split the group does not match is refused, not dropped
        monkeypatch.setattr(cp, "get_indexer_cp_world_size", lambda: 2)
        with pytest.raises(ValueError, match="index cache split 4 ways"):
            layer()

    layers, blocks, page = 3, 2 * P, 8704  # an MXFP4 page of 128 keys
    builder = aa.AiterAttentionMetadataBuilder.__new__(aa.AiterAttentionMetadataBuilder)
    builder.model_runner = SimpleNamespace(config=config)
    builder._has_sparse_attention, builder.block_size = True, 128
    builder.row_counts = lambda: {aa.INDEX_ROWS: layers}
    builder._index_cache_splits = config.kv_block_residue_classes
    spec = builder._index_cache_spec(128)
    # 1/P of a page an entry, and P - 1 spare rows for the last layer's span
    assert (spec.rows, spec.field_shape) == (layers + splits - 1, (page // splits,))
    pool = mha_kv_pool.MhaKvPool(
        layers=layers,
        block_size=128,
        num_kv_heads=1,
        head_dim=128,
        kv_dtype=torch.uint8,
        extra_fields=builder._index_cache_fields(128),
    )
    pool.allocate(blocks, "cpu")
    views = [builder._bind_index_cache(pool, spec, row) for row in range(layers)]
    held = blocks // splits  # the pages this rank holds of each layer
    for row, view in enumerate(views):
        assert view.shape == (blocks, page)  # as many as aiter's writer checks for
        view[:held] = row + 1
    for row, view in enumerate(views):  # no layer's pages are another's
        assert (view[:held] == row + 1).all()


def test_index_slot_mapping():
    # page 5 (rank 1, row 1), page 9 (rank 1, row 2), page 6 (rank 2), a pad
    slots = torch.tensor([5 * 128 + 3, 9 * 128, 6 * 128 + 7, -1])
    assert split_index_slots(slots, P, 1).tolist() == [1 * 128 + 3, 2 * 128, -1, -1]
    assert split_index_slots(slots, P, 2).tolist() == [-1, -1, 1 * 128 + 7, -1]


def test_attention_takes_the_built_split_slots():
    # `_index_slot_mapping`: the KV slots with a whole cache; else the step's
    # built split slots, or `split_index_slots` where none were built
    with atom_without_aiter() as load:
        attention_mha = load("atom.model_ops.attention_mha")
    index_slots = attention_mha.SparseMHAPagedAttentionImpl._index_slot_mapping
    slots = torch.tensor([5 * 128 + 3, 9 * 128, 6 * 128 + 7, -1])
    whole = SimpleNamespace(index_cache_splits=1, indexer_cp_rank=0)
    split = SimpleNamespace(index_cache_splits=P, indexer_cp_rank=1)
    built = torch.tensor([7, 7, 7, 7])
    assert index_slots(whole, SimpleNamespace(slot_mapping=slots)) is slots
    md = SimpleNamespace(slot_mapping=slots, index_slot_mapping=built)
    assert index_slots(split, md) is built
    warmup = SimpleNamespace(slot_mapping=slots, index_slot_mapping=None)
    assert index_slots(split, warmup).tolist() == [1 * 128 + 3, 2 * 128, -1, -1]


@pytest.mark.parametrize("scorer", ["fp4", "bf16"])
@pytest.mark.parametrize("splits", [1, P])
def test_decode_scores_its_rows_and_selects_kv_blocks(monkeypatch, splits, scorer):
    # through `_sparse_decode`: the scorer reads the index cache by the split
    # table (`block_table // P`), and the selection emits the KV block table's
    with atom_without_aiter() as load:  # its lazy imports too
        _check_split_scoring(load, monkeypatch, splits, scorer)


def _check_split_scoring(load, monkeypatch, splits, scorer):
    attention_mha = load("atom.model_ops.attention_mha")
    exchange = load("atom.model_ops.minimax_m3.indexer_candidate_exchange")
    context = load("atom.model_ops.minimax_m3.indexer_context_parallel")
    cp = load("atom.distributed.indexer_cp")
    seen = {}

    class Selected(Exception):
        """The attention kernel past the selection is not this test's."""

    def score(index_q, cache, rows, *args):
        seen["scored"] = rows
        return torch.zeros(P, 1, 2)

    def select(scores, seq_lens, table, *args, **kwargs):
        seen["selected"] = table
        raise Selected

    name = "indexer_context_scores" + ("_fp4" if scorer == "fp4" else "")
    monkeypatch.setattr(context, name, score)
    monkeypatch.setattr(exchange, "select_exchanged_candidates", select)
    monkeypatch.setattr(
        cp, "candidate_mailbox", lambda: SimpleNamespace(fits=lambda *a: True)
    )
    layer = object.__new__(attention_mha.SparseMHAPagedAttentionImpl)
    torch.nn.Module.__init__(layer)
    for field, value in {
        "index_cache_splits": splits,
        "indexer_cp_group": object(),
        "indexer_cp_rank": 1,
        "indexer_cp_world": P,
        "kv_cache_dtype": "nvfp4",
        "index_cache_dtype": scorer,
        "index_cache": None,
        "skip_index_topk": False,
        "index_topk_cache_state": {},
        "topk": 2,
        "init_blocks": 1,
        "local_blocks": 0,
        "num_kv_heads": 1,
        "num_heads": 1,
        "scale": 1.0,
        "layer_num": 0,
        "sparse_layer_ordinal": 0,
        "_select_page_kwargs": {},
        "_index_q_cache_key_info": None,
        "_index_scorer": lambda md: object() if scorer == "fp4" else None,
        "_fused_index_select": lambda rows, md: False,
    }.items():
        setattr(layer, field, value)
    table = torch.tensor([[5, 9]], dtype=torch.int32)
    decode = SimpleNamespace(
        seq_lens=torch.tensor([200], dtype=torch.int32),
        block_table=table,
        index_block_table=table // P if splits > 1 else None,
        max_query_len=1,
    )
    md = SimpleNamespace(decode=decode, max_seq_len=200)
    ctx = SimpleNamespace(attn_metadata=SimpleNamespace(sparse_attention_metadata=md))

    def decode_step():
        layer._index_q = torch.zeros(1, P, 8)
        q = torch.zeros(1, 1, 8)
        layer._sparse_decode(q, None, q, None, None, None, None, ctx)

    with pytest.raises(Selected):
        decode_step()
    assert seen["scored"].tolist() == ([[1, 2]] if splits > 1 else [[5, 9]])
    assert seen["selected"] is table
    if splits > 1:  # nor the whole cache's rows when the split table is missing
        decode.index_block_table = None
        with pytest.raises(RuntimeError, match="without its decode block table"):
            decode_step()


def test_prefill_is_refused_on_a_split_cache():
    with atom_without_aiter() as load:
        attention_mha = load("atom.model_ops.attention_mha")
        layer = SimpleNamespace(index_cache_splits=P)
        with pytest.raises(RuntimeError, match="ATOM_M3_INDEX_CACHE_SPLIT"):
            attention_mha.SparseMHAPagedAttentionImpl._sparse_prefill(
                layer, *[None] * 8
            )


def test_decode_metadata_builds_the_split_once(monkeypatch):
    # the builder's persistent buffers get the step's split slots and
    # `block_table // P`; every layer then reads them (`index_slot_mapping`)
    with atom_without_aiter() as load:
        sparse_attn = load("atom.model_ops.minimax_m3.sparse_attn")
        _check_split_metadata(sparse_attn, monkeypatch)


def _check_split_metadata(sparse_attn, monkeypatch):
    monkeypatch.setattr(
        sparse_attn, "build_n_valid_column_per_row", lambda *a, **k: None
    )
    slot_out = torch.full((8,), 99, dtype=torch.int64)
    table_out = torch.zeros(4, 4, dtype=torch.int32)
    md = sparse_attn.make_sparse_decode_metadata(
        seq_lens=torch.tensor([200, 100], dtype=torch.int32),
        block_table=torch.tensor([[5, 9], [6, 0]], dtype=torch.int32),
        slot_mapping=torch.tensor([5 * 128 + 3, 9 * 128, 6 * 128 + 7, -1]),
        max_seq_len=200,
        num_idx_heads=P,
        index_block_table_out=table_out,
        index_slot_mapping_out=slot_out,
        index_cache_splits=P,
        index_cache_rank=1,
    )
    assert md.index_slot_mapping.data_ptr() == slot_out.data_ptr()
    assert md.index_slot_mapping.tolist() == [1 * 128 + 3, 2 * 128, -1, -1]
    assert md.decode.index_block_table.tolist() == [[1, 2], [1, 0]]


def test_producer_writes_each_block_to_its_rank_row():
    adds = []
    batch = SimpleNamespace(add=lambda s, d, n: adds.append((s, d, n)) or True)
    host = SimpleNamespace(
        kv_caches_base_addr=[0, 10_000], _per_block_bytes_list=[8, 16]
    )
    ok = mc.MooncakeConnector._write_split_regions(
        host,
        batch,
        {1: (P, 3)},
        SimpleNamespace(cuts=None),
        consumer_base_addrs=[500_000, 900_000],
        cmap=[0, 1],
        src_block_ids=[0, 1, 2, 3],
        dst_block_ids=[4, 7, 11, 15],
    )
    assert ok and len(adds) == 1
    srcs, dsts, lens = (np.asarray(x).tolist() for x in adds[0])
    # destination blocks 7, 11, 15 are rank 3's: rows 1, 2, 3
    assert srcs == [10_000 + 1 * 16, 10_000 + 2 * 16, 10_000 + 3 * 16]
    assert dsts == [900_000 + 1 * 16, 900_000 + 2 * 16, 900_000 + 3 * 16]
    assert lens == [16, 16, 16]


def test_split_pages_are_staged_to_their_rank_row():
    # with staging, split regions ride it too (a send-process producer sends
    # nothing else), each kept block written to page `b // P` of its rank
    from atom.kv_transfer.disaggregation.gather import GatherLayout

    host = SimpleNamespace(_check_staging_sources=lambda plan: plan)
    whole = GatherLayout(16, 16, ((0, 16),))
    unit_plan = SimpleNamespace(
        cmap=[0, 1], cuts=[(8, None, GatherLayout(8, 8, ((0, 8),))), (16, None, whole)]
    )
    request = {"consumer_base_addrs": [500_000, 900_000]}
    plan = mc.MooncakeConnector._make_split_page_plan(
        host, request, unit_plan, {1: (P, 3)}, [0, 1, 2, 3], [4, 7, 11, 15]
    )
    # destination blocks 7, 11, 15 are rank 3's: rows 1, 2, 3
    assert [r.source_region for r in plan.regions] == [1]
    assert plan.regions[0].target_base == 900_000
    assert plan.source_units.tolist() == [1, 2, 3]
    assert plan.destination_pages.tolist() == [1, 2, 3]
    # a rank that holds none of the blocks gets no plan
    assert (
        mc.MooncakeConnector._make_split_page_plan(
            host, request, unit_plan, {1: (P, 1)}, [0], [4]
        )
        is None
    )


def test_staged_block_transfer_keeps_split_regions_off_the_page_plan():
    # a staged `_execute_block_transfer` sends the split region (1) only in
    # its own plan, to page `b // P` of its rank; the whole-page plan must not
    # carry it too (`skip_regions`), or it would land at `b` on every rank
    from atom.kv_transfer.disaggregation.gather import GatherLayout

    host = object.__new__(mc.MooncakeConnector)
    unit_plan = SimpleNamespace(
        cmap=[0, 1],
        cuts=[
            (8, None, GatherLayout(8, 8, ((0, 8),))),
            (16, None, GatherLayout(16, 16, ((0, 16),))),
        ],
    )
    staged = []
    host.__dict__.update(
        kv_caches_base_addr=[0, 10_000],
        dcp_size=1,
        _kv_staging=object(),
        _MAX_RDMA_ENTRIES_PER_BATCH=1024,
        _block_plan=lambda request, n, req_id: unit_plan,
        _check_staging_sources=lambda plan: plan,
        _execute_staged_transfer=lambda request, target, plan, req_id, event, *, engine: staged.append(
            (request, plan)
        )
        or True,
    )
    request = {
        "consumer_base_addrs": [500_000, 900_000],
        "consumer_region_splits": [None, (P, 3)],
        "mla_landing": {"units": 4},
    }
    ok = host._execute_block_transfer(
        request, "peer", [0, 1, 2, 3], [4, 7, 11, 15], "r", object()
    )
    assert ok and len(staged) == 2
    (split_request, split_plan), (_, page_plan) = staged
    assert "mla_landing" not in split_request
    assert [r.source_region for r in split_plan.regions] == [1]
    assert split_plan.destination_pages.tolist() == [1, 2, 3]
    assert [r.source_region for r in page_plan.regions] == [0]
    assert page_plan.destination_pages.tolist() == [4, 7, 11, 15]


def test_builder_declares_the_index_split_the_pool_publishes(monkeypatch):
    # the writer: the builder's index field carries (splits, this rank), and
    # the pool tags the index regions it publishes with it; a whole cache none
    with atom_without_aiter() as load:
        aa = load("atom.model_ops.attentions.aiter_attention")
        cp = load("atom.distributed.indexer_cp")
        mha_kv_pool = load("atom.model_ops.attentions.mha_kv_pool")
    monkeypatch.setattr(cp, "get_indexer_cp_rank", lambda: 3)

    def index_regions(splits):
        builder = aa.AiterAttentionMetadataBuilder.__new__(
            aa.AiterAttentionMetadataBuilder
        )
        builder._index_cache_splits = splits
        builder._index_cache_spec = lambda entry_tokens: SimpleNamespace(
            rows=1 + P - 1, field_shape=(128 // P,)
        )
        fields = builder._index_cache_fields(128)
        pool = mha_kv_pool.MhaKvPool(
            layers=1,
            block_size=128,
            num_kv_heads=1,
            head_dim=128,
            kv_dtype=torch.uint8,
            extra_fields=fields,
        )
        pool.allocate(8, "cpu")
        pages = pool.transfer_pages(
            "mha", "mha.x", [10], extra={"index": ([10], 128, torch.uint8)}
        )
        units = [p.region.unit_split for p in pages if p.unit_spec.field == "index"]
        return [f.split for f in fields], units

    assert index_regions(P) == ([(P, 3)], [(P, 3)])
    assert index_regions(1) == ([None], [None])


def test_pool_publishes_a_split_index_field_as_its_field_declares():
    # the split rides on the field (`EntryField.split`), so the pool tags the
    # index regions with it and the builder's export does not pass it along
    from atom.model_ops.attentions.mha_kv_pool import MhaKvPool
    from atom.model_ops.attentions.pool_layout.entry_arena import EntryField

    def index_pages(split):
        pool = MhaKvPool(
            layers=1,
            block_size=128,
            num_kv_heads=1,
            head_dim=128,
            kv_dtype=torch.uint8,
            extra_fields=(
                EntryField("index", 1 + P - 1, (128 // P,), torch.uint8, split=split),
            ),
        )
        pool.allocate(8, "cpu")
        pages = pool.transfer_pages(
            "mha", "mha.x", [10], extra={"index": ([10], 128, torch.uint8)}
        )
        return [p for p in pages if p.unit_spec.field == "index"], pages

    split_index, pages = index_pages((P, 1))
    assert [p.region.unit_split for p in split_index] == [(P, 1)]
    assert all(p.region.unit_split is None for p in pages if p not in split_index)
    whole_index, _ = index_pages(None)
    assert [p.region.unit_split for p in whole_index] == [None]
