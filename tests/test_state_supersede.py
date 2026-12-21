# SPDX-License-Identifier: MIT
"""A session's older CPU state images are retired once a newer one is resumed from.

Without this, every turn of every session leaves one image in the CPU tier and
the tier's LRU cap is spent on images no request will load again (c80 AgentX:
847 kept, 5696 evicted in 3600 s).
"""

from collections import OrderedDict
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

    def test_a_withdrawn_tier_load_is_forgotten(self):
        c = self.coordinator()
        seq = _seq(1)
        c.note_tier_resume(seq, 11)
        c.forget_tier_resume(seq)
        self.store_for(c, seq, 22)
        [(op, _units)] = c.store.take_offload_stores(max_inflight=4)
        assert op.supersedes == -1

    def test_an_hbm_restore_replaces_a_tier_resume(self):
        c = self.coordinator()
        self.store_for(c, _seq(0), 11)
        c.store.take_offload_stores(max_inflight=4)
        seq = _seq(1)
        c.note_tier_resume(seq, 99)
        assert c.begin_restore(11, seq)
        c.take_checkpoint_ops()
        c.complete_previous_batch()
        self.store_for(c, seq, 22)
        [(op, _units)] = c.store.take_offload_stores(max_inflight=4)
        assert (op.prefix_hash, op.supersedes) == (22, 11)

    @staticmethod
    def wired_manager(c):
        bm = BlockManager.__new__(BlockManager)
        bm.paged_state_checkpoints = c
        bm.state_offload = StateOffloadIndex(max_cpu_entries=1000)
        bm.state_offload.note_stored(11)
        bm._state_loads = []
        return bm

    @staticmethod
    def loading_seq(slot):
        seq = _seq(slot)
        seq.id = f"req-{slot}"
        seq.offload_joint = SimpleNamespace(load_hash=-1)
        return seq

    def test_a_requested_tier_load_names_its_source(self):
        c = self.coordinator()
        bm = self.wired_manager(c)
        seq = self.loading_seq(1)
        assert bm._request_state_load(seq, 11)
        self.store_for(c, seq, 22)
        [(op, _units)] = c.store.take_offload_stores(max_inflight=4)
        assert (op.prefix_hash, op.supersedes) == (22, 11)

    def test_a_dropped_tier_load_names_nothing(self):
        c = self.coordinator()
        bm = self.wired_manager(c)
        seq = self.loading_seq(1)
        assert bm._request_state_load(seq, 11)
        bm._drop_boundary_state(seq)
        self.store_for(c, seq, 22)
        [(op, _units)] = c.store.take_offload_stores(max_inflight=4)
        assert op.supersedes == -1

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
        ix = StateOffloadIndex(max_cpu_entries=1000)
        for h in (11, 22):
            ix.note_stored(h)
        ix.note_parent(22, 11)
        op = StateStoreOperationId(33, 1, supersedes=22)
        [(out, units)] = self.manager(ix, [(op, (1, 2))]).take_state_stores(4)
        assert out == op and units == (1, 2)
        assert out.supersedes == 11
        assert ix.parent_of(33) == 22

    def test_no_grandparent_retires_nothing(self):
        ix = StateOffloadIndex(max_cpu_entries=1000)
        ix.note_stored(11)
        op = StateStoreOperationId(22, 1, supersedes=11)
        [(out, _)] = self.manager(ix, [(op, ())]).take_state_stores(4)
        assert out.supersedes == -1

    def test_a_shared_grandparent_is_kept(self):
        ix = StateOffloadIndex(max_cpu_entries=1000)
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
        ix = StateOffloadIndex(max_cpu_entries=1000)
        for h in (11, 22):
            ix.note_stored(h)
        ix.note_parent(22, 11)
        assert ix.request_load("other", 11)
        op = StateStoreOperationId(33, 1, supersedes=22)
        [(out, _)] = self.manager(ix, [(op, ())]).take_state_stores(4)
        assert out.supersedes == -1

    def test_a_grandparent_restored_from_hbm_twice_is_kept(self):
        ix = StateOffloadIndex(max_cpu_entries=1000)
        for h in (11, 22):
            ix.note_stored(h)
        ix.note_parent(22, 11)
        ix.on_restore(11)
        ix.on_restore(11)
        op = StateStoreOperationId(33, 1, supersedes=22)
        [(out, _)] = self.manager(ix, [(op, ())]).take_state_stores(4)
        assert out.supersedes == -1

    def test_an_uncapped_index_retires_nothing(self):
        ix = StateOffloadIndex()  # the Mooncake Store's: no cap
        for h in (11, 22):
            ix.note_stored(h)
        ix.note_parent(22, 11)
        op = StateStoreOperationId(33, 1, supersedes=22)
        [(out, _)] = self.manager(ix, [(op, ())]).take_state_stores(4)
        assert out.supersedes == -1 and ix.parent_of(33) == -1

    def test_settle_rewarms_an_image_it_refuses_to_demote(self):
        ix = StateOffloadIndex(max_cpu_entries=1000, verified_for_s=1.0)
        ix.note_stored(11)
        ix.on_restore(11)
        ix.on_restore(11)  # shared after the hint was handed out
        bm = BlockManager.__new__(BlockManager)
        bm.state_offload = ix
        bm.paged_state_checkpoints = None
        ix.stores_attempted += 1
        bm.settle_state_store(StateStoreOperationId(33, 1, supersedes=11), ok=True)
        assert ix.superseded_demoted == 0 and ix.superseded_rewarmed == 1
        assert 11 in ix.take_touches()

    def test_a_disown_forgets_the_tier_resume(self):
        forgotten = []
        bm = BlockManager.__new__(BlockManager)
        bm.enable_prefix_caching = False
        bm.paged_state_checkpoints = SimpleNamespace(
            forget_tier_resume=forgotten.append
        )
        seq = _seq(1)
        assert bm.disown_claimed_prefix(seq)
        assert forgotten == [seq]

    def test_settle_demotes_on_success_only(self):
        ix = StateOffloadIndex(max_cpu_entries=16 + 3)
        for h in (22, 11, 5):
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
        # cap 3: 33 trims the oldest, 22, then 11 goes to the trim end -- the
        # order the codec keeps (put, then demote) -- and the next store takes it.
        assert ix.hashes == {11, 5, 33}
        ix.note_stored(44)
        assert ix.hashes == {5, 33, 44}

    def test_an_image_being_loaded_is_not_demoted(self):
        ix = StateOffloadIndex(max_cpu_entries=1000)
        ix.note_stored(11)
        assert ix.request_load("r", 11)
        assert not ix.demote(11)


class _Codec:
    """The real `demote` on a codec with only its LRU bookkeeping."""

    def __init__(self, keys):
        import threading
        from collections import OrderedDict

        from atom.kv_transfer.offload.hybrid.kimi_k3.state_object import (
            StateByteCodec,
        )

        self._cache_keys = OrderedDict((k, None) for k in keys)
        self._cache_lock = threading.Lock()
        self.key = lambda h: h
        self.demote = StateByteCodec.demote.__get__(self)


def test_codec_demote_moves_the_key_to_the_evict_end():
    codec = _Codec([1, 2, 3])
    assert codec.demote(3)
    assert list(codec._cache_keys) == [3, 1, 2]
    assert not codec.demote(9)


class _Inline:
    """An executor that runs each job as it is submitted."""

    def submit(self, fn, *args):
        from concurrent.futures import Future

        fut = Future()
        fn(*args)
        fut.set_result(None)
        return fut


class _Held(_Inline):
    """An executor that holds its jobs until `run`."""

    def __init__(self):
        self.jobs = []

    def submit(self, fn, *args):
        self.jobs.append((fn, args))
        return super().submit(lambda: None)

    def run(self):
        for fn, args in self.jobs:
            fn(*args)
        self.jobs.clear()


def _tier(monkeypatch, codec):
    import threading

    from atom.kv_transfer.offload.hybrid.kimi_k3 import state_tier

    monkeypatch.setattr(state_tier, "wait_save_fence", lambda ev: None)
    tier = state_tier.StateOffloadTier.__new__(state_tier.StateOffloadTier)
    tier._lock = threading.Lock()
    tier._staging_budget = threading.BoundedSemaphore(1)
    tier._inflight = set()
    tier._loads_unreported = set()
    tier._done, tier._failed = set(), set()
    tier._source_released = set()
    tier._store_submitted_at = {}
    tier._loads_seen = OrderedDict()
    tier._supersede_seen = {}
    tier._indexed, tier._index_failed = set(), set()
    tier._store_executor = _Inline()
    tier._load_executor = _Inline()
    tier.codec = codec
    codec.tier = tier
    return tier


class _WorkerCodec:
    def __init__(self):
        self.ok = True
        self.demoted = []
        self.tier = None

    def put(self, h, unit_ids, on_source_released=None, deadline=None):
        if on_source_released:
            on_source_released()
        return self.ok

    def get(self, h, slot, deadline=None):
        return True

    def demote(self, h):
        # Under the lock `submit_load` counts under: no load slips in between
        # the freshness check and the demote.
        assert self.tier is None or self.tier._lock.locked()
        self.demoted.append(h)
        return True


def test_worker_store_demotes_only_after_a_successful_put(monkeypatch):
    codec = _WorkerCodec()
    tier = _tier(monkeypatch, codec)
    tier.submit_store(StateStoreOperationId(33, 1, supersedes=11), (), None)
    codec.ok = False
    tier.submit_store(StateStoreOperationId(44, 2, supersedes=22), (), None)
    codec.ok = True
    tier.submit_store(StateStoreOperationId(55, 3), (), None)
    assert codec.demoted == [11]
    assert tier._supersede_seen == {}


def test_worker_drops_a_hint_loaded_since_or_shared(monkeypatch):
    codec = _WorkerCodec()
    tier = _tier(monkeypatch, codec)
    # One earlier load (the session's own resume) is not sharing.
    tier.submit_load("own", 11, 0)
    # A load submitted while the store is queued makes the hint stale.
    tier._store_executor = held = _Held()
    tier.submit_store(StateStoreOperationId(33, 1, supersedes=11), (), None)
    tier.submit_load("other", 11, 1)
    held.run()
    assert codec.demoted == []
    # Loaded twice before the store was submitted: shared.
    tier._store_executor = _Inline()
    tier.submit_load("a", 12, 0)
    tier.submit_load("b", 12, 1)
    tier.submit_store(StateStoreOperationId(44, 2, supersedes=12), (), None)
    assert codec.demoted == []
    # Loaded once, nothing since: demoted.
    tier.submit_load("c", 13, 0)
    tier.submit_store(StateStoreOperationId(55, 3, supersedes=13), (), None)
    assert codec.demoted == [13]


def test_an_external_transfer_lease_names_nothing():
    c = TestCoordinatorNamesTheResumedImage.coordinator()
    seq = _seq(1)
    c.note_tier_resume(seq, 11)
    TestCoordinatorNamesTheResumedImage.store_for(c, seq, 22)
    leased = c.store.acquire_checkpoint_source(22)
    assert leased is not None and leased[0].supersedes == -1
