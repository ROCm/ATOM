# SPDX-License-Identifier: MIT
"""A session's older CPU state images are retired once a newer one is resumed from.

Without this, every turn of every session leaves one image in the CPU tier and
the tier's LRU cap is spent on images no request will load again (c80 AgentX:
600 kept, 5,485 evicted in 3,600 s).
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
    def index(self, cap_entries=1000):
        # Capped: only the LMCache tier's index retires superseded images.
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

    def test_a_parent_not_in_the_tier_keeps_the_grandparent(self):
        # 22's store failed (or was refused, or has not landed): 33's request
        # resumed 22 from HBM, and 11 stays the tier's fallback.
        ix = StateOffloadIndex(max_cpu_entries=1000)
        ix.note_stored(11)
        ix.note_parent(22, 11)
        op = StateStoreOperationId(33, 1, supersedes=22)
        [(out, _)] = self.manager(ix, [(op, ())]).take_state_stores(4)
        assert out.supersedes == -1
        ix.note_stored(22)  # once 22 is in the tier, 11 goes
        op = StateStoreOperationId(44, 1, supersedes=22)
        [(out, _)] = self.manager(ix, [(op, ())]).take_state_stores(4)
        assert out.supersedes == 11

    def test_a_parent_gone_by_the_settle_keeps_the_grandparent(self):
        ix = StateOffloadIndex(max_cpu_entries=1000)
        for h in (11, 22):
            ix.note_stored(h)
        ix.note_parent(22, 11)
        op = StateStoreOperationId(33, 1, supersedes=22)
        bm = self.manager(ix, [(op, ())])
        [(out, _)] = bm.take_state_stores(4)
        assert out.supersedes == 11
        ix.forget(22)  # a touch found it gone before 33 landed
        bm.paged_state_checkpoints = None
        bm.settle_state_store(out, ok=True)
        assert 11 not in ix._demoted
        assert ix.superseded_demoted == 0

    def test_an_uncapped_index_retires_nothing(self):
        ix = StateOffloadIndex()  # the Mooncake Store's: no cap
        for h in (11, 22):
            ix.note_stored(h)
        ix.note_parent(22, 11)
        op = StateStoreOperationId(33, 1, supersedes=22)
        [(out, _)] = self.manager(ix, [(op, ())]).take_state_stores(4)
        assert out.supersedes == -1 and ix.parent_of(33) == -1

    def test_settle_sends_no_demote_it_refuses(self):
        ix = StateOffloadIndex(max_cpu_entries=1000, verified_for_s=1.0)
        ix.note_stored(11)
        ix.on_restore(11)
        ix.on_restore(11)  # shared after the hint was handed out
        bm = BlockManager.__new__(BlockManager)
        bm.state_offload = ix
        bm.paged_state_checkpoints = None
        ix.stores_attempted += 1
        bm.settle_state_store(StateStoreOperationId(33, 1, supersedes=11), ok=True)
        conn = _Connector()
        ix.publish_reorders(conn)
        assert ix.superseded_demoted == 0 and conn.sent == []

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
        ix.note_parent(33, 5)  # 33's request resumed from 5, still indexed
        op = StateStoreOperationId(33, 1, supersedes=11)
        ix.stores_attempted += 1
        bm.settle_state_store(op, ok=False)
        assert ix.superseded_demoted == 0
        bm.settle_state_store(op, ok=True)
        assert ix.superseded_demoted == 1
        # cap 3: 33 trims the oldest, 22, then 11 goes to the trim end -- the
        # order the codec keeps (put, then demote) -- and the next store takes it.
        assert ix.hashes == {11, 5, 33}
        conn = _Connector()
        ix.publish_reorders(conn)
        assert conn.sent == [([11], [])]
        ix.note_stored(44)
        assert ix.hashes == {5, 33, 44}

    def test_an_image_being_loaded_is_not_demoted(self):
        ix = StateOffloadIndex(max_cpu_entries=1000)
        ix.note_stored(11)
        assert ix.request_load("r", 11)
        assert not ix.demote(11)


class _Connector:
    """Records what `publish_reorders` hands over; `ok=False` refuses it."""

    def __init__(self, ok=True):
        self.ok = ok
        self.sent = []

    def enqueue_state_reorders(self, demotes, rewarms):
        self.sent.append((list(demotes), list(rewarms)))
        return self.ok


def _demoted_and_sent(ix, h, conn):
    """Retire `h` at a store's settle and hand the demote to the workers."""
    bm = BlockManager.__new__(BlockManager)
    bm.state_offload = ix
    bm.paged_state_checkpoints = None
    ix.note_stored(h + 500)  # the parent, in the tier
    ix.note_parent(h + 1000, h + 500)
    ix.stores_attempted += 1
    bm.settle_state_store(StateStoreOperationId(h + 1000, 1, supersedes=h), ok=True)
    ix.publish_reorders(conn)
    assert conn.sent[-1] == ([h], [])


class TestEngineSendsTheDecision:
    """The engine alone decides what is retired (it sees HBM restores and
    offered loads); the workers only apply what it sends."""

    def test_a_restore_before_the_demote_goes_out_cancels_it(self):
        ix = StateOffloadIndex(max_cpu_entries=1000)
        ix.note_stored(11)
        assert ix.demote(11)
        ix.on_restore(11)
        conn = _Connector()
        ix.publish_reorders(conn)
        assert conn.sent == []
        assert ix.superseded_rewarmed == 0

    def test_a_restore_after_the_demote_rewarms_it_even_if_just_touched(self):
        # The repair must not be throttled like a vote's touch: one dropped
        # leaves an image in use at the evict end.
        ix = StateOffloadIndex(max_cpu_entries=1000, verified_for_s=1.0)
        ix.note_stored(11)
        conn = _Connector()
        _demoted_and_sent(ix, 11, conn)
        ix.want_touch(11)
        assert ix.take_touches() == [11]  # touched just now
        ix.on_restore(11)
        ix.publish_reorders(conn)
        assert conn.sent[-1] == ([], [11])
        assert ix.superseded_rewarmed == 1
        # Back at the warm end of the index too.
        assert next(reversed(ix._hash_lru)) == 11

    def test_a_rewarm_is_counted_only_once_queued(self):
        ix = StateOffloadIndex(max_cpu_entries=1000)
        ix.note_stored(11)
        _demoted_and_sent(ix, 11, _Connector())
        ix.on_restore(11)
        ix.publish_reorders(_Connector(ok=False))
        assert ix.superseded_rewarmed == 0
        # A connector that carries none turns the retirement off.
        assert not ix.retires_superseded
        ix.note_stored(12)
        assert not ix.demote(12)

    def test_a_load_offered_after_the_demote_rewarms_it_in_the_same_step(self):
        ix = StateOffloadIndex(max_cpu_entries=1000)
        ix.note_stored(11)
        conn = _Connector()
        _demoted_and_sent(ix, 11, conn)
        assert ix.request_load("r", 11)
        ix.publish_reorders(conn)
        assert conn.sent[-1] == ([], [11])

    def test_a_second_demote_of_a_demoted_image_does_nothing(self):
        # One request's several stores all retire the same grandparent: the
        # second demote must not hide the first from a later restore.
        ix = StateOffloadIndex(max_cpu_entries=1000)
        ix.note_stored(11)
        conn = _Connector()
        _demoted_and_sent(ix, 11, conn)
        assert not ix.demote(11)
        assert ix.superseded_demoted == 1
        ix.on_restore(11)
        ix.publish_reorders(conn)
        assert conn.sent[-1] == ([], [11])

    def test_a_restore_of_a_demoted_hash_undoes_the_demote(self):
        ix = StateOffloadIndex(max_cpu_entries=1000)
        ix.note_stored(22)
        assert ix.demote(22)
        ix.note_stored(22)  # stored again before the demote went out
        conn = _Connector()
        ix.publish_reorders(conn)
        assert conn.sent == []
        _demoted_and_sent(ix, 22, conn)
        ix.note_stored(22)  # stored again after it went out
        ix.publish_reorders(conn)
        assert conn.sent[-1] == ([], [22])
        assert next(reversed(ix._hash_lru)) == 22

    def test_a_re_store_after_a_trim_drops_the_queued_demote(self):
        # Demoted, then trimmed by the index's cap before the demote went out,
        # then stored again: the fresh image must not reach the evict end.
        ix = StateOffloadIndex(max_cpu_entries=16 + 2)  # margin 16 -> cap 2
        for h in (21, 22):
            ix.note_stored(h)
        assert ix.demote(22)
        ix.note_stored(23)  # trims 22 first
        assert 22 not in ix.hashes
        ix.note_stored(22)
        conn = _Connector()
        ix.publish_reorders(conn)
        assert all(22 not in demotes for demotes, _ in conn.sent)

    def test_an_undemoted_image_is_not_rewarmed_twice(self):
        ix = StateOffloadIndex(max_cpu_entries=1000)
        ix.note_stored(11)
        conn = _Connector()
        _demoted_and_sent(ix, 11, conn)
        ix.on_restore(11)
        ix.on_restore(11)
        ix.publish_reorders(conn)
        ix.publish_reorders(conn)
        assert conn.sent[1:] == [([], [11])]


class _Codec:
    """The real `demote`/`rewarm` on a codec with only its LRU bookkeeping,
    and a capped `put` that evicts its front key, as `StateByteCodec.put`."""

    def __init__(self, keys, cap=None):
        import threading

        from atom.kv_transfer.offload.hybrid.kimi_k3.state_object import (
            StateByteCodec,
        )

        self._cache_keys = OrderedDict((k, None) for k in keys)
        self._cache_lock = threading.Lock()
        self.cap = cap
        self.key = lambda h: h
        self.demote = StateByteCodec.demote.__get__(self)
        self.rewarm = StateByteCodec.rewarm.__get__(self)
        self.tier = None

    def put(self, h, unit_ids, on_source_released=None, deadline=None):
        with self._cache_lock:
            while self.cap is not None and len(self._cache_keys) >= self.cap:
                del self._cache_keys[next(iter(self._cache_keys))]
            self._cache_keys[h] = None
        if on_source_released:
            on_source_released()
        return True

    def get(self, h, slot, deadline=None):
        return True


def test_codec_demote_and_rewarm_move_the_key():
    codec = _Codec([1, 2, 3])
    assert codec.demote(3)
    assert list(codec._cache_keys) == [3, 1, 2]
    assert codec.rewarm(3)
    assert list(codec._cache_keys) == [1, 2, 3]
    assert not codec.demote(9) and not codec.rewarm(9)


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
    tier._indexed, tier._index_failed = set(), set()
    tier._store_executor = _Inline()
    tier._load_executor = _Inline()
    tier.codec = codec
    codec.tier = tier
    return tier


def test_a_queued_store_does_not_evict_an_image_restored_meanwhile(monkeypatch):
    """The card's A4 interleaving: a store naming G as superseded, a second
    store queued behind it on the one store thread, and G restored from HBM
    by another request in between. The worker must not move G on the first
    store's hint, or the second store's capped put evicts it."""
    # G (11) is not the codec's oldest: only a demote puts it at the front.
    codec = _Codec([5, 11, 6], cap=4)
    tier = _tier(monkeypatch, codec)
    tier._store_executor = held = _Held()
    ix = StateOffloadIndex(max_cpu_entries=1000)
    for h in (5, 11, 6):
        ix.note_stored(h)
    tier.submit_store(StateStoreOperationId(33, 1, supersedes=11), (), None)
    tier.submit_store(StateStoreOperationId(44, 2), (), None)
    ix.on_restore(11)
    ix.on_restore(11)  # another request resumed from G: shared
    held.run()
    assert 11 in codec._cache_keys
    # Its settle refuses the demote, so nothing moves G later either.
    bm = BlockManager.__new__(BlockManager)
    bm.state_offload = ix
    bm.paged_state_checkpoints = None
    ix.stores_attempted += 1
    bm.settle_state_store(StateStoreOperationId(33, 1, supersedes=11), ok=True)
    conn = _Connector()
    ix.publish_reorders(conn)
    assert conn.sent == []


def test_the_worker_applies_reorders_before_the_steps_loads():
    from atom.kv_transfer.offload.hybrid.kimi_k3.connector import (
        KimiK3OffloadConnector,
    )

    codec = _Codec([1, 2, 3, 4])
    worker = KimiK3OffloadConnector.__new__(KimiK3OffloadConnector)
    worker._state_tier = SimpleNamespace(codec=codec)
    worker._reorder_states(SimpleNamespace(state_demotes=[3, 4], state_rewarms=[1]))
    assert list(codec._cache_keys) == [4, 3, 2, 1]
    # A codec without the methods (the Mooncake Store's) is left alone.
    worker._state_tier = SimpleNamespace(codec=SimpleNamespace())
    worker._reorder_states(SimpleNamespace(state_demotes=[3], state_rewarms=[1]))


def test_the_scheduler_side_carries_reorders_on_the_metadata():
    from atom.kv_transfer.offload.hybrid.kimi_k3.connector import (
        KimiK3StateScheduling,
    )

    s = KimiK3StateScheduling.__new__(KimiK3StateScheduling)
    s._pending_state_demotes, s._pending_state_rewarms = [], []
    assert s.enqueue_state_reorders([11], [12])
    assert (s._pending_state_demotes, s._pending_state_rewarms) == ([11], [12])


def test_an_external_transfer_lease_names_nothing():
    c = TestCoordinatorNamesTheResumedImage.coordinator()
    seq = _seq(1)
    c.note_tier_resume(seq, 11)
    TestCoordinatorNamesTheResumedImage.store_for(c, seq, 22)
    leased = c.store.acquire_checkpoint_source(22)
    assert leased is not None and leased[0].supersedes == -1


def test_the_engines_reorders_reach_the_codec_before_the_steps_loads(monkeypatch):
    """The whole handoff: the scheduler publishes the index's decisions, the
    K3 metadata carries them, and the worker applies them before its loads."""
    from atom.kv_transfer.offload.connector import LMCacheOffloadConnectorScheduler
    from atom.kv_transfer.offload.dense.connector import (
        DenseOffloadConnector,
        DenseOffloadScheduler,
    )
    from atom.kv_transfer.offload.hybrid.kimi_k3.connector import (
        KimiK3OffloadConnector,
        KimiK3OffloadScheduler,
    )
    from atom.kv_transfer.offload.metadata import LMCacheOffloadMetadata
    from atom.model_engine.scheduler import Scheduler

    # Engine: 12 was retired and sent, then restored again (a rewarm); 11 is
    # retired by a store settling now (a demote).
    ix = StateOffloadIndex(max_cpu_entries=1000)
    for h in (11, 12, 13):
        ix.note_stored(h)
    _demoted_and_sent(ix, 12, _Connector())
    ix.on_restore(12)
    bm = BlockManager.__new__(BlockManager)
    bm.state_offload = ix
    bm.paged_state_checkpoints = None
    ix.stores_attempted += 1
    ix.note_parent(1011, 13)  # resumed from 13, in the tier
    bm.settle_state_store(StateStoreOperationId(1011, 1, supersedes=11), ok=True)

    # Scheduler side: the K3 state scheduling behind the offload connector.
    monkeypatch.setattr(
        DenseOffloadScheduler,
        "build_connector_meta",
        lambda self: LMCacheOffloadMetadata(),
    )
    k3 = KimiK3OffloadScheduler.__new__(KimiK3OffloadScheduler)
    k3._pending_state_loads = []
    k3._pending_state_stores = []
    k3._pending_state_touches = []
    k3._pending_state_demotes = []
    k3._pending_state_rewarms = []
    k3._touch_generation = 0
    k3._refresh_save_stall = lambda: None
    conn = LMCacheOffloadConnectorScheduler.__new__(LMCacheOffloadConnectorScheduler)
    conn._impl = k3
    sched = Scheduler.__new__(Scheduler)
    sched.kv_connector = conn
    sched.block_manager = SimpleNamespace(state_offload=ix)
    sched._publish_state_loads()
    meta = k3.build_connector_meta()
    assert (meta.state_demotes, meta.state_rewarms) == ([11], [12])

    # Worker side: the codec is reordered before this step's loads run.
    monkeypatch.setattr(DenseOffloadConnector, "start_load_kv", lambda self, m: None)
    codec = _Codec([12, 13, 11])
    seen = []
    worker = KimiK3OffloadConnector.__new__(KimiK3OffloadConnector)
    worker._state_tier = SimpleNamespace(codec=codec)
    worker._touch_states = lambda m: None
    worker._arm_joint_loads = lambda m: None
    worker._start_state_loads = lambda m: seen.append(list(codec._cache_keys))
    worker._start_state_stores = lambda m: None
    worker.start_load_kv(meta)
    assert seen == [[11, 13, 12]]
