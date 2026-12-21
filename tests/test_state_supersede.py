# SPDX-License-Identifier: MIT
"""A session's older CPU state images are retired once a newer one is resumed from.

Without this, every turn of every session leaves one image in the CPU tier and
the tier's LRU cap is spent on images no request will load again (c80 AgentX:
847 kept, 5696 evicted in 3600 s).
"""

from types import SimpleNamespace

from atom.kv_transfer.disaggregation.types import StateStoreOperationId
from atom.model_engine.block_manager import BlockManager
from atom.model_engine.block_pool import BlockPool
from atom.model_engine.page_unit_checkpoint import (
    PagedStateCheckpointCoordinator,
    PagedStateCheckpointSpec,
)
from atom.model_engine.state_offload import StateOffloadIndex


def _seq(slot):
    return SimpleNamespace(
        has_per_req_cache=True, state_slot=slot, state_slots=[slot], num_forwards=0
    )


def test_supersedes_is_not_part_of_the_operation_identity():
    a = StateStoreOperationId(11, 3)
    b = StateStoreOperationId(11, 3, supersedes=7)
    assert a == b and hash(a) == hash(b)
    assert {a: 1}[b] == 1
    assert a.supersedes == -1 and b.supersedes == 7


class TestIndex:
    def index(self, cap_entries=None):
        return StateOffloadIndex(max_cpu_entries=cap_entries)

    def test_a_demoted_hash_is_trimmed_first(self):
        ix = self.index(cap_entries=16 + 3)  # margin 16 -> cap 3
        for h in (1, 2, 3):
            ix.note_stored(h)
        assert ix.demote(2)
        ix.note_stored(4)
        assert ix.hashes == {1, 3, 4}
        assert ix.superseded_demoted == 1

    def test_demote_keeps_the_hash_loadable(self):
        ix = self.index()
        ix.note_stored(5)
        assert ix.demote(5)
        assert ix.could_serve(5)

    def test_a_shared_image_is_not_demoted(self):
        ix = self.index()
        ix.note_stored(5)
        for req in ("r1", "r2"):
            assert ix.request_load(req, 5)
            ix.complete_load(req)
        assert ix.is_shared(5)
        assert not ix.demote(5)

    def test_hbm_restores_count_as_uses(self):
        ix = self.index()
        ix.on_restore(5)  # before the tier holds it
        ix.note_stored(5)
        assert not ix.is_shared(5)
        ix.on_restore(5)
        assert ix.is_shared(5)
        assert not ix.demote(5)

    def test_an_hbm_restore_and_a_tier_load_make_it_shared(self):
        ix = self.index()
        ix.note_stored(5)
        ix.on_restore(5)
        assert ix.request_load("r1", 5)
        ix.complete_load("r1")
        assert ix.is_shared(5)

    def test_a_pending_load_is_seen(self):
        ix = self.index()
        ix.note_stored(5)
        assert ix.request_load("r1", 5)
        assert ix.is_loading(5)
        ix.complete_load("r1")
        assert not ix.is_loading(5)

    def test_unknown_hash_is_not_demoted(self):
        assert not self.index().demote(99)

    def test_parent_map_is_dropped_with_the_hash(self):
        ix = self.index()
        ix.note_stored(5)
        ix.note_parent(5, 4)
        assert ix.parent_of(5) == 4
        ix.forget(5)
        assert ix.parent_of(5) == -1


class TestCoordinatorNamesTheResumedImage:
    @staticmethod
    def coordinator():
        c = PagedStateCheckpointCoordinator(
            BlockPool(40),
            PagedStateCheckpointSpec(10, 25, "layout-v1", image_bytes=25),
            enabled=True,
        )
        c.store._offload_sink = True
        return c

    @staticmethod
    def store_for(c, seq, h):
        c.checkpoint(seq, 0, h)
        c.take_checkpoint_ops()
        c.complete_previous_batch()
        assert c.store.contains(h)

    def test_a_tier_resumed_request_names_its_source(self):
        c = self.coordinator()
        seq = _seq(1)
        c.note_tier_resume(seq, 11)
        self.store_for(c, seq, 22)
        [(op, _units)] = c.store.take_offload_stores(max_inflight=4)
        assert (op.prefix_hash, op.supersedes) == (22, 11)

    def test_an_hbm_resumed_request_names_its_source(self):
        c = self.coordinator()
        self.store_for(c, _seq(0), 11)
        c.store.take_offload_stores(max_inflight=4)
        seq = _seq(1)
        assert c.begin_restore(11, seq)
        c.take_checkpoint_ops()
        c.complete_previous_batch()
        self.store_for(c, seq, 22)
        [(op, _units)] = c.store.take_offload_stores(max_inflight=4)
        assert (op.prefix_hash, op.supersedes) == (22, 11)

    def test_a_fresh_request_names_nothing(self):
        c = self.coordinator()
        self.store_for(c, _seq(0), 11)
        [(op, _units)] = c.store.take_offload_stores(max_inflight=4)
        assert op.supersedes == -1

    def test_a_midstep_image_names_its_source(self):
        from atom.model_engine.state_pool import StateSlotPool

        c = PagedStateCheckpointCoordinator(
            BlockPool(20),
            PagedStateCheckpointSpec(10, 25, "layout-v1", image_bytes=25),
            enabled=True,
            readable_midstep=True,
        )
        c.attach_midstep_scratch(StateSlotPool(2), 8)
        c.store._offload_sink = True
        seq = _seq(1)
        seq.midstep_anchor_pos = 40
        c.note_tier_resume(seq, 11)
        c.publish_midstep(c.reserve_midstep(seq, [(40, 22)]), seq)
        c.take_checkpoint_ops()
        c.complete_previous_batch()
        assert c.store.contains(22)
        [(op, _units)] = c.store.take_offload_stores(max_inflight=4)
        assert (op.prefix_hash, op.supersedes) == (22, 11)
        assert c._scratch_parent == {}

    def test_the_resume_is_forgotten_with_the_request(self):
        c = self.coordinator()
        seq = _seq(1)
        c.note_tier_resume(seq, 11)
        c.rerank_checkpoints(seq)
        assert id(seq) not in c._tier_resumed_from


class TestTakeStateStoresRetiresTheGrandparent:
    """Turn k+1 resumed from turn k's image, whose request resumed from turn
    k-1's: turn k-1's is what goes. Turn k's is kept, as HBM keeps it, for a
    next turn that diverges inside its anchor block."""

    @staticmethod
    def manager(ix, handed):
        bm = BlockManager.__new__(BlockManager)
        bm.state_offload = ix
        bm.paged_state_checkpoints = SimpleNamespace(
            take_offload_stores=lambda max_inflight: list(handed)
        )
        return bm

    def test_chain(self):
        ix = StateOffloadIndex()
        for h in (11, 22):
            ix.note_stored(h)
        ix.note_parent(22, 11)
        op = StateStoreOperationId(33, 1, supersedes=22)
        [(out, units)] = self.manager(ix, [(op, (1, 2))]).take_state_stores(4)
        assert out == op and units == (1, 2)
        assert out.supersedes == 11
        assert ix.parent_of(33) == 22

    def test_no_grandparent_retires_nothing(self):
        ix = StateOffloadIndex()
        ix.note_stored(11)
        op = StateStoreOperationId(22, 1, supersedes=11)
        [(out, _)] = self.manager(ix, [(op, ())]).take_state_stores(4)
        assert out.supersedes == -1

    def test_a_shared_grandparent_is_kept(self):
        ix = StateOffloadIndex()
        for h in (11, 22):
            ix.note_stored(h)
        ix.note_parent(22, 11)
        for req in ("a", "b"):
            assert ix.request_load(req, 11)
            ix.complete_load(req)
        op = StateStoreOperationId(33, 1, supersedes=22)
        [(out, _)] = self.manager(ix, [(op, ())]).take_state_stores(4)
        assert out.supersedes == -1

    def test_a_grandparent_being_loaded_is_kept(self):
        ix = StateOffloadIndex()
        for h in (11, 22):
            ix.note_stored(h)
        ix.note_parent(22, 11)
        assert ix.request_load("other", 11)
        op = StateStoreOperationId(33, 1, supersedes=22)
        [(out, _)] = self.manager(ix, [(op, ())]).take_state_stores(4)
        assert out.supersedes == -1

    def test_a_grandparent_restored_from_hbm_twice_is_kept(self):
        ix = StateOffloadIndex()
        for h in (11, 22):
            ix.note_stored(h)
        ix.note_parent(22, 11)
        ix.on_restore(11)
        ix.on_restore(11)
        op = StateStoreOperationId(33, 1, supersedes=22)
        [(out, _)] = self.manager(ix, [(op, ())]).take_state_stores(4)
        assert out.supersedes == -1

    def test_settle_demotes_on_success_only(self):
        ix = StateOffloadIndex(max_cpu_entries=16 + 3)
        for h in (11, 22, 5):
            ix.note_stored(h)
        bm = BlockManager.__new__(BlockManager)
        bm.state_offload = ix
        bm.paged_state_checkpoints = None
        op = StateStoreOperationId(33, 1, supersedes=11)
        ix.stores_attempted += 1
        bm.settle_state_store(op, ok=False)
        assert ix.superseded_demoted == 0
        bm.settle_state_store(op, ok=True)
        assert ix.superseded_demoted == 1
        # cap 3: 33 pushed out the demoted 11, not the older 22
        assert ix.hashes == {22, 5, 33}


class _Codec:
    """The real `demote` on a codec with only its LRU bookkeeping."""

    def __init__(self, keys):
        import threading
        from collections import OrderedDict

        from atom.kv_transfer.offload.hybrid.kimi_k3.state_object import (
            StateByteCodec,
        )

        self._cache_keys = OrderedDict((k, None) for k in keys)
        self._loads = {}
        self._cache_lock = threading.Lock()
        self.key = lambda h: h
        self.demote = StateByteCodec.demote.__get__(self)
        self.loads_of = StateByteCodec.loads_of.__get__(self)


def test_codec_demote_moves_the_key_to_the_evict_end():
    codec = _Codec([1, 2, 3])
    assert codec.demote(3)
    assert list(codec._cache_keys) == [3, 1, 2]
    assert not codec.demote(9)


def test_codec_keeps_an_image_loaded_twice_or_since_submit():
    codec = _Codec([1, 2, 3])
    codec._loads[1] = 2
    assert not codec.demote(1)
    codec._loads[2] = 1
    assert not codec.demote(2, loads_at_submit=0)
    assert codec.demote(2, loads_at_submit=1)
    assert next(iter(codec._cache_keys)) == 2
    assert codec.loads_of(2) == 1 and codec.loads_of(9) == 0


def test_worker_store_demotes_only_after_a_successful_put():
    from atom.kv_transfer.offload.hybrid.kimi_k3 import state_tier

    calls = []

    class Codec:
        def __init__(self):
            self.ok = True
            self.loads = {}

        def put(self, h, unit_ids, on_source_released=None, deadline=None):
            if on_source_released:
                on_source_released()
            return self.ok

        def loads_of(self, h):
            return self.loads.get(h, 0)

        def demote(self, h, loads_at_submit=None):
            if self.loads.get(h, 0) > (loads_at_submit or 0):
                return False
            calls.append(h)
            return True

    tier = state_tier.StateOffloadTier.__new__(state_tier.StateOffloadTier)
    import threading

    tier._lock = threading.Lock()
    tier._staging_budget = threading.BoundedSemaphore(1)
    tier._source_released = set()
    tier._store_submitted_at = {}
    tier._supersede_loads = {}
    tier._indexed = set()
    tier._index_failed = set()
    tier.codec = Codec()
    orig = state_tier.wait_save_fence
    state_tier.wait_save_fence = lambda ev: None

    def store(op, load_between=False):
        # What `submit_store` records, then the worker's run of it.
        tier._supersede_loads[op] = tier.codec.loads_of(op.supersedes)
        if load_between:
            tier.codec.loads[op.supersedes] = 1
        tier._do_store(op, (), None, None)

    try:
        store(StateStoreOperationId(33, 1, supersedes=11))
        tier.codec.ok = False
        store(StateStoreOperationId(44, 2, supersedes=22))
        tier.codec.ok = True
        store(StateStoreOperationId(55, 3))
        # Loaded by another request after the engine named it: kept.
        store(StateStoreOperationId(66, 4, supersedes=12), load_between=True)
    finally:
        state_tier.wait_save_fence = orig
    assert calls == [11]
    assert tier._supersede_loads == {}


def test_an_external_transfer_lease_names_nothing():
    c = TestCoordinatorNamesTheResumedImage.coordinator()
    seq = _seq(1)
    c.note_tier_resume(seq, 11)
    TestCoordinatorNamesTheResumedImage.store_for(c, seq, 22)
    leased = c.store.acquire_checkpoint_source(22)
    assert leased is not None and leased[0].supersedes == -1
