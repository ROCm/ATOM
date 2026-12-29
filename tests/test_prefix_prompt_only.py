# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Prompt-only prefix publishing (ATOM_PREFIX_CACHE_PROMPT_ONLY) and the
per-path state image cap (ATOM_STATE_CHECKPOINTS_PER_PATH)."""

from types import SimpleNamespace

from conftest import MockConfig
from test_page_unit_checkpoint import make_store, ready
from test_state_checkpoint import PAGED_COPY_RUNTIME, ckpt_config, make_block_manager

from atom.kv_transfer.disaggregation.types import StateStoreOperationId
from atom.kv_transfer.offload.hybrid.kimi_k3.superseded import DemoteSuperseded
from atom.model_engine import state_offload
from atom.model_engine.block_manager import BlockManager
from atom.model_engine.block_pool import RetainingBlockPool
from atom.model_engine.page_unit_checkpoint import PageUnitCheckpointStore
from atom.model_engine.path_cap import PathImageCap
from atom.model_engine.state_offload import StateOffloadIndex, StateRetention

BS = 4


def _bm(monkeypatch, prompt_only):
    monkeypatch.setenv("ATOM_PREFIX_CACHE_PROMPT_ONLY", "1" if prompt_only else "0")
    return BlockManager(
        MockConfig(
            num_kvcache_blocks=100,
            kv_cache_block_size=BS,
            enable_prefix_caching=True,
            max_model_len=256,
        )
    )


def _run_turn(bm, seq, generated):
    bm.allocate(seq, bm.can_allocate(seq))
    bm.hash_blocks(seq, seq.num_prompt_tokens - seq.num_cached_tokens)
    for token in generated:
        seq.append_token(token)
        bm.may_append(seq)
    bm.hash_decode_blocks(seq, seq.num_tokens, snapshot_step=0)


class TestPromptOnlyPublish:
    def test_generated_blocks_are_not_published(self, monkeypatch, seq_factory):
        bm = _bm(monkeypatch, prompt_only=True)
        prompt, generated = list(range(8)), list(range(100, 112))
        _run_turn(bm, seq_factory(prompt), generated)
        assert bm._publish_cap is not None
        # The prompt's two blocks still hit; none of the answer's.
        assert bm.can_allocate(seq_factory(prompt + generated)) == 2

    def test_default_publishes_the_answer(self, monkeypatch, seq_factory):
        bm = _bm(monkeypatch, prompt_only=False)
        prompt, generated = list(range(8)), list(range(100, 112))
        _run_turn(bm, seq_factory(prompt), generated)
        assert bm.can_allocate(seq_factory(prompt + generated)) == 4

    def test_the_block_the_prompt_ends_in_is_not_published(
        self, monkeypatch, seq_factory
    ):
        # 10 prompt tokens: two full blocks, the third block finished by decode.
        bm = _bm(monkeypatch, prompt_only=True)
        prompt, generated = list(range(10)), list(range(100, 106))
        seq = seq_factory(prompt)
        _run_turn(bm, seq, generated)
        assert seq.num_hashed_tokens == 2 * BS
        assert bm.can_allocate(seq_factory(prompt + generated)) == 2

    def test_a_resent_prompt_still_hits(self, monkeypatch, seq_factory):
        bm = _bm(monkeypatch, prompt_only=True)
        prompt = list(range(12))
        _run_turn(bm, seq_factory(prompt), list(range(100, 108)))
        # can_allocate never hands back the last block: 3 blocks, a hit of 2.
        assert bm.can_allocate(seq_factory(prompt + [7])) == 3

    def test_a_preempted_request_republishes_only_its_prompt(
        self, monkeypatch, seq_factory
    ):
        bm = _bm(monkeypatch, prompt_only=True)
        prompt, generated = list(range(8)), list(range(100, 112))
        seq = seq_factory(prompt)
        _run_turn(bm, seq, generated)
        bm.deallocate(seq)
        # Re-prefill the prompt and the output in one forward, as after a
        # preemption: the forward runs past the prompt's last full block.
        bm.allocate(seq, bm.can_allocate(seq))
        committed = []
        real = bm.commit_midstep
        monkeypatch.setattr(
            bm, "commit_midstep", lambda s: committed.append(s) or real(s)
        )
        bm.hash_blocks(seq, seq.num_tokens - seq.num_cached_tokens)
        assert bm.can_allocate(seq_factory(prompt + generated)) == 2
        assert committed == [seq]

    def test_a_forward_past_the_prompt_files_no_checkpoint(
        self, monkeypatch, seq_factory
    ):
        # Prompt and output forwarded together from nothing cached (a
        # preempted request on a cold cache): the prompt's blocks are
        # published, but the forward's position is past them.
        bm = _bm(monkeypatch, prompt_only=True)
        seq = seq_factory(list(range(8)))
        for token in range(100, 112):
            seq.append_token(token)
        bm.allocate(seq, bm.can_allocate(seq))
        asked = []
        monkeypatch.setattr(
            bm, "checkpointers_at", lambda *args, **kwargs: asked.append(args) or []
        )
        bm.hash_blocks(seq, seq.num_tokens)
        assert seq.num_hashed_tokens == 2 * BS
        assert asked == []

    def test_decode_files_no_checkpoint_under_a_prompt_block(
        self, monkeypatch, seq_factory
    ):
        # A prefill that forwarded only the tail past a hit named no block, so
        # the first decode registers the prompt's blocks. Its state is past
        # them: whatever it hashes, it must not checkpoint there.
        bm = _bm(monkeypatch, prompt_only=True)
        seq = seq_factory(list(range(10)))
        bm.allocate(seq, bm.can_allocate(seq))
        for token in (100, 101, 102):
            seq.append_token(token)
            bm.may_append(seq)
        asked = []
        real = bm.checkpointers_at

        def spy(seq, pos, next_forward_tokens=None, *args, **kwargs):
            asked.append((pos, next_forward_tokens))
            return real(seq, pos, next_forward_tokens, *args, **kwargs)

        monkeypatch.setattr(bm, "checkpointers_at", spy)
        bm.hash_decode_blocks(seq, 12, next_forward_tokens=1, snapshot_step=0)
        assert seq.num_hashed_tokens == 2 * BS
        assert asked == [(2 * BS, 0)]


class _Store:
    """The HBM store's surface `PathImageCap` reads."""

    def __init__(self, held, shared=()):
        self.held = set(held)
        self.shared = set(shared)
        self.demoted = []
        # Demoted and not used since; a test empties it for a restore.
        self.still_demoted = set()

    def contains_or_pending(self, h):
        return h in self.held

    def is_demoted(self, h):
        return h in self.still_demoted

    def demote(self, h):
        if h in self.shared:
            return False
        self.demoted.append(h)
        self.still_demoted.add(h)
        return True


def _capped_manager(cap, chain, store, index):
    bm = BlockManager.__new__(BlockManager)
    bm.paged_state_checkpoints = SimpleNamespace(
        store=store,
        take_offload_stores=lambda max_inflight: [],
        was_reclaimed=lambda op: False,
        settle_offload_store=lambda op: None,
    )
    bm.state_offload = index
    bm.state_caches = ()
    bm.full_prompt_chain = lambda seq: list(chain)
    bm._path_cap = PathImageCap(
        cap, bm.paged_state_checkpoints, index, bm.full_prompt_chain
    )
    return bm


def _capped_index(hashes, retention=DemoteSuperseded):
    index = StateOffloadIndex(max_cpu_entries=1000)
    if retention is not None:
        index.retention = retention()
    for h in hashes:
        index.note_stored(h)
    return index


def _land(bm, *hashes, ok=True):
    for h in hashes:
        bm.state_offload.stores_attempted += 1
        bm.settle_state_store(StateStoreOperationId(h, 1), ok=ok)


_SEQ = SimpleNamespace(has_per_req_cache=True)


class TestStateImagesPerPath:
    def test_hbm_keeps_the_deepest_images(self):
        store = _Store(held=(1, 2, 3, 4))
        bm = _capped_manager(2, (1, 2, 3, 4), store, None)
        bm._path_cap.on_teardown(_SEQ, ())
        assert store.demoted == [1, 2]  # shallowest first
        assert bm._path_cap.demoted_hbm == 2
        assert bm.state_checkpoint_fates() == {"path_cap_demoted": 2}

    def test_images_past_the_cap_are_evicted_shallowest_first(self):
        chain = (101, 102, 103, 104, 105)
        _, store = make_store(num_units=15)  # five images, nothing free
        for h in chain:
            ready(store, h)
        store.spend_demoted_in_order()
        bm = _capped_manager(2, chain, store, None)
        bm._path_cap.on_teardown(_SEQ, ())
        assert bm._path_cap.demoted_hbm == 3
        order = []
        for units in (3, 6, 9):  # one image each
            assert store.ensure_free_units(units)
            order += [h for h in chain if not store.contains(h) and h not in order]
        assert order == [101, 102, 103]

    def test_an_image_still_demoted_is_not_counted_again(self):
        store = _Store(held=(1, 2, 3))
        bm = _capped_manager(1, (1, 2, 3), store, None)
        bm._path_cap.on_teardown(_SEQ, ())
        bm._path_cap.on_teardown(_SEQ, ())  # a later turn on the same path
        assert store.demoted == [1, 2]
        assert bm._path_cap.demoted_hbm == 2

    def test_a_request_caps_its_path_once(self):
        # Its slot goes back first and its blocks after its save: the second
        # teardown finds an image a later turn restored in between.
        store = _Store(held=(1, 2, 3))
        bm = _capped_manager(1, (1, 2, 3), store, None)
        bm.paged_state_checkpoints = SimpleNamespace(
            store=store,
            forget_pending=lambda seq: None,
            images_stored_by=lambda seq: (3,),
            rerank_checkpoints=lambda seq: (-1, ()),
        )
        bm._path_cap.coordinator = bm.paged_state_checkpoints
        bm.cancel_midstep = lambda seq: None
        bm.state = SimpleNamespace(
            release_many=lambda slots: None, drop_reader=lambda slot: None
        )
        seq = SimpleNamespace(
            has_per_req_cache=True,
            state_slots=[0],
            state_fork_src=-1,
            offload_joint=SimpleNamespace(load_hash=-1),
        )
        bm._release_request_state(seq)
        assert store.demoted == [1, 2] and not seq.state_slots
        store.still_demoted.clear()  # restored by the later turn
        bm._release_request_state(seq)
        assert store.demoted == [1, 2]
        assert bm._path_cap.demoted_hbm == 2

    def test_a_shared_hbm_image_is_kept(self):
        store = _Store(held=(1, 2, 3), shared=(1,))
        bm = _capped_manager(1, (1, 2, 3), store, None)
        bm._path_cap.on_teardown(_SEQ, ())
        assert store.demoted == [2]

    def test_tier_images_past_the_cap_retire_with_the_next_stores(self):
        index = _capped_index((1, 2, 3, 4))
        bm = _capped_manager(2, (1, 2, 3, 4), _Store(held=()), index)
        bm._path_cap.on_teardown(_SEQ, ())
        assert list(index._retire_queue) == [2, 1]
        assert bm.state_checkpoint_fates() == {}  # nothing demoted in HBM
        _land(bm, 50)
        assert index.is_demoted(2) and not index.is_demoted(1)
        _land(bm, 51, 52)
        assert index.is_demoted(1) and not index._retire_queue
        assert index.path_cap_retired == 2
        assert index.retention.take_reorders(index) == ([2, 1], [])
        assert index.stats()["path_cap_queued"] == 2

    def test_own_images_in_flight_count_against_the_cap(self):
        # 4 is this request's own store, not yet indexed: it is kept, so 3 is
        # the only other image within a cap of 2.
        index = _capped_index((1, 2, 3))
        bm = _capped_manager(2, (1, 2, 3, 4), _Store(held=()), index)
        bm._path_cap.on_teardown(_SEQ, (4,))
        assert list(index._retire_queue) == [2, 1]

    def test_own_images_count_only_where_the_tier_stores(self):
        index = _capped_index((1, 2, 3))
        index.can_store = False
        bm = _capped_manager(2, (1, 2, 3, 4), _Store(held=()), index)
        bm._path_cap.on_teardown(_SEQ, (4,))
        assert list(index._retire_queue) == [1]

    def test_a_shared_or_loading_tier_image_is_not_retired(self):
        index = _capped_index((1, 2, 3))
        for req in ("a", "b"):
            assert index.request_load(req, 1)
            index.complete_load(req)
        bm = _capped_manager(1, (1, 2, 3), _Store(held=()), index)
        bm._path_cap.on_teardown(_SEQ, ())
        assert list(index._retire_queue) == [2]
        assert index.request_load("c", 2)  # loading by the time a store lands
        _land(bm, 50)
        assert not index.is_demoted(2) and not index._retire_queue
        assert index.path_cap_retired == 0

    def test_an_image_is_queued_once(self):
        index = _capped_index((1, 2))
        bm = _capped_manager(1, (1, 2), _Store(held=()), index)
        bm._path_cap.on_teardown(_SEQ, ())
        bm._path_cap.on_teardown(_SEQ, ())
        assert list(index._retire_queue) == [1]
        assert index.path_cap_queued == 1

    def test_the_queue_is_bounded(self, monkeypatch):
        monkeypatch.setattr(state_offload, "_RETIRE_QUEUE_CAP", 2)
        index = _capped_index((1, 2, 3))
        for h in (1, 2, 3):
            assert index.queue_retirement(h)
        assert list(index._retire_queue) == [2, 3]

    def test_a_store_landing_with_nothing_queued_retires_nothing(self):
        # Also on a manager that never read the cap (`settle_state_store`).
        index = _capped_index((1, 2))
        assert index.retire_queued(3) == -1
        assert not index.is_demoted(1) and not index.is_demoted(2)

    def test_a_tier_that_evicts_on_its_own_is_left_alone(self):
        # No policy, or one that does not order evictions (the Mooncake
        # Store's): nothing is queued.
        for retention in (None, StateRetention):
            index = _capped_index((1, 2, 3), retention)
            bm = _capped_manager(1, (1, 2, 3), _Store(held=()), index)
            bm._path_cap.on_teardown(_SEQ, ())
            assert not index._retire_queue
            assert index.retire_queued(50) == -1

    def test_only_a_landing_store_retires(self):
        index = _capped_index((1, 2, 3))
        bm = _capped_manager(1, (1, 2, 3), _Store(held=()), index)
        bm._path_cap.on_teardown(_SEQ, ())
        _land(bm, 50, ok=False)
        assert not index.is_demoted(2) and list(index._retire_queue) == [2, 1]
        _land(bm, 51)
        assert index.is_demoted(2) and list(index._retire_queue) == [1]
        assert index.path_cap_retired == 1

    def test_a_store_never_retires_its_own_image(self):
        index = _capped_index((1, 2))
        assert not index.queue_retirement(9)  # not in the tier
        assert index.queue_retirement(1) and index.queue_retirement(2)
        assert index.retire_queued(1) == 2
        assert index.retire_queued(3) == -1

    def test_a_retired_image_is_not_queued_again(self):
        # It stays indexed until evicted, so each later turn walks past it.
        index = _capped_index((1, 2))
        assert index.queue_retirement(1) and index.queue_retirement(2)
        assert index.retention.demote(index, 1)  # superseded while queued
        assert index.retire_queued(3) == 2
        assert not index.queue_retirement(1)
        assert index.path_cap_queued == 2

    def test_a_shared_tier_image_is_not_queued(self):
        index = _capped_index((1, 2))
        index.on_restore(1)
        index.on_restore(1)
        assert not index.queue_retirement(1)
        assert index.queue_retirement(2)


class TestDemotedSpentInOrder:
    """With the cap on, HBM spends demoted images oldest demotion first."""

    @staticmethod
    def store(in_order=True):
        _, store = make_store(num_units=9)  # three images, nothing free
        for h in (101, 102, 103):
            ready(store, h)
        if in_order:
            store.spend_demoted_in_order()
        return store

    @staticmethod
    def evicted(store):
        assert store.ensure_free_units(1)
        return [h for h in (101, 102, 103) if not store.contains(h)]

    def test_the_oldest_demotion_goes_first(self):
        store = self.store()
        assert store.demote(101) and store.demote(102)
        assert store.is_demoted(101) and not store.is_demoted(103)
        assert self.evicted(store) == [101]
        assert list(store._demoted) == [store.lookup(102)]  # 101's is gone

    def test_without_it_the_newest_demotion_goes_first(self):
        store = self.store(in_order=False)
        assert store.demote(101) and store.demote(102)
        assert self.evicted(store) == [102]

    def test_a_repeat_demote_keeps_its_place(self):
        store = self.store()
        assert store.demote(101) and store.demote(102) and store.demote(101)
        assert self.evicted(store) == [101]

    def test_a_restored_image_demoted_again_goes_behind(self):
        store = self.store()
        assert store.demote(101) and store.demote(102)
        assert store.begin_restore(101, dst_slot=3) is not None
        store.take_restore_ops()
        store.complete_inflight()
        assert not store.is_demoted(101)
        assert store.demote(101)
        assert self.evicted(store) == [102]

    def test_an_image_used_since_its_demote_is_passed_over(self):
        store = self.store()
        assert store.demote(101) and store.demote(102)
        store.touch(101)
        assert not store.is_demoted(101)
        assert self.evicted(store) == [102]

    def test_an_image_a_restore_still_reads_is_passed_over(self):
        store = self.store()
        assert store.begin_restore(101, dst_slot=3) is not None
        store.take_restore_ops()
        assert store.demote(101) and store.demote(102)
        assert self.evicted(store) == [102]

    def test_queue_aware_retention_keeps_its_own_order(self):
        store = PageUnitCheckpointStore(RetainingBlockPool(9), make_store()[1].spec)
        store.spend_demoted_in_order()
        assert "_victim_in_order" not in vars(store)
        assert "demote" not in vars(store)

    def test_the_cap_binds_it(self, monkeypatch):
        for per_path, bound in (("2", True), ("0", False)):
            monkeypatch.setenv("ATOM_STATE_CHECKPOINTS_PER_PATH", per_path)
            bm = make_block_manager(
                ckpt_config(num_kvcache_blocks=160, pool_entries={"state": 8}),
                state_runtime=PAGED_COPY_RUNTIME,
            )
            store = bm.paged_state_checkpoints.store
            assert ("_victim_in_order" in vars(store)) is bound
            assert (bm._path_cap is not None) is bound


class TestStateImagesPerPathSwitches:
    def test_without_paged_checkpoints_the_cap_is_off(self, monkeypatch):
        monkeypatch.setenv("ATOM_STATE_CHECKPOINTS_PER_PATH", "2")
        bm = BlockManager(MockConfig(enable_prefix_caching=True))
        assert bm.paged_state_checkpoints is None
        assert bm._path_cap is None

    def test_unset_env_takes_the_config_value(self, monkeypatch):
        monkeypatch.delenv("ATOM_STATE_CHECKPOINTS_PER_PATH", raising=False)
        monkeypatch.delenv("ATOM_PREFIX_CACHE_PROMPT_ONLY", raising=False)
        bm = make_block_manager(
            ckpt_config(
                num_kvcache_blocks=160,
                pool_entries={"state": 8},
                state_checkpoints_per_path=2,
                prefix_cache_prompt_only=True,
            ),
            state_runtime=PAGED_COPY_RUNTIME,
        )
        assert bm._path_cap is not None and bm._path_cap.cap == 2
        assert bm._publish_cap is not None

    def test_env_zero_overrides_config_on(self, monkeypatch):
        for empty_is_unset in (False, True):
            value = "" if empty_is_unset else "0"
            monkeypatch.setenv("ATOM_STATE_CHECKPOINTS_PER_PATH", value)
            monkeypatch.setenv("ATOM_PREFIX_CACHE_PROMPT_ONLY", value)
            bm = make_block_manager(
                ckpt_config(
                    num_kvcache_blocks=160,
                    pool_entries={"state": 8},
                    state_checkpoints_per_path=2,
                    prefix_cache_prompt_only=True,
                ),
                state_runtime=PAGED_COPY_RUNTIME,
            )
            # 0 turns both off; empty reads as unset, so the config holds.
            assert (bm._path_cap is not None) is empty_is_unset
            assert (bm._publish_cap is not None) is empty_is_unset

    def test_env_value_overrides_config(self, monkeypatch):
        monkeypatch.setenv("ATOM_STATE_CHECKPOINTS_PER_PATH", "3")
        monkeypatch.setenv("ATOM_PREFIX_CACHE_PROMPT_ONLY", "1")
        bm = make_block_manager(
            ckpt_config(
                num_kvcache_blocks=160,
                pool_entries={"state": 8},
                state_checkpoints_per_path=2,
                prefix_cache_prompt_only=False,
            ),
            state_runtime=PAGED_COPY_RUNTIME,
        )
        assert bm._path_cap is not None and bm._path_cap.cap == 3
        assert bm._publish_cap is not None

    def test_off_by_default(self, monkeypatch):
        monkeypatch.delenv("ATOM_STATE_CHECKPOINTS_PER_PATH", raising=False)
        monkeypatch.delenv("ATOM_PREFIX_CACHE_PROMPT_ONLY", raising=False)
        bm = BlockManager(MockConfig(enable_prefix_caching=True))
        assert bm._path_cap is None and bm._publish_cap is None
