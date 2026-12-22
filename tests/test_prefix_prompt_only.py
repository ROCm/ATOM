# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Prompt-only prefix publishing (ATOM_PREFIX_CACHE_PROMPT_ONLY) and the
per-path state image cap (ATOM_STATE_CHECKPOINTS_PER_PATH)."""

from types import SimpleNamespace

from conftest import MockConfig

from atom.kv_transfer.disaggregation.types import StateStoreOperationId
from atom.model_engine.block_manager import BlockManager
from atom.model_engine.state_offload import StateOffloadIndex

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
        assert bm.publishes_prompt_only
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
        bm.hash_blocks(seq, seq.num_tokens - seq.num_cached_tokens)
        assert bm.can_allocate(seq_factory(prompt + generated)) == 2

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
    """The HBM store's surface `_cap_path_images` reads."""

    def __init__(self, held, shared=()):
        self.held = set(held)
        self.shared = set(shared)
        self.demoted = []

    def contains_or_pending(self, h):
        return h in self.held

    def demote(self, h):
        if h in self.shared:
            return False
        self.demoted.append(h)
        return True


def _capped_manager(cap, chain, store, index):
    bm = BlockManager.__new__(BlockManager)
    bm.state_images_per_path = cap
    bm.paged_state_checkpoints = SimpleNamespace(
        store=store,
        take_offload_stores=lambda max_inflight: [],
        was_reclaimed=lambda op: False,
        settle_offload_store=lambda op: None,
    )
    bm.state_offload = index
    bm.full_prompt_chain = lambda seq: list(chain)
    return bm


def _capped_index(hashes):
    index = StateOffloadIndex(max_cpu_entries=1000)
    for h in hashes:
        index.note_stored(h)
    return index


_SEQ = SimpleNamespace(has_per_req_cache=True)


class TestStateImagesPerPath:
    def test_hbm_keeps_the_deepest_images(self):
        store = _Store(held=(1, 2, 3, 4))
        bm = _capped_manager(2, (1, 2, 3, 4), store, None)
        bm._cap_path_images(_SEQ, ())
        assert store.demoted == [2, 1]
        assert bm.path_images_demoted_hbm == 2

    def test_a_shared_hbm_image_is_kept(self):
        store = _Store(held=(1, 2, 3), shared=(1,))
        bm = _capped_manager(1, (1, 2, 3), store, None)
        bm._cap_path_images(_SEQ, ())
        assert store.demoted == [2]

    def test_tier_images_past_the_cap_retire_with_the_next_stores(self):
        index = _capped_index((1, 2, 3, 4))
        bm = _capped_manager(2, (1, 2, 3, 4), _Store(held=()), index)
        bm._cap_path_images(_SEQ, ())
        assert list(index._retire_queue) == [2, 1]
        handed = [StateStoreOperationId(h, 1) for h in (50, 51, 52)]
        bm.paged_state_checkpoints.take_offload_stores = lambda max_inflight: [
            (op, ()) for op in handed
        ]
        out = [op.supersedes for op, _ in bm.take_state_stores(4)]
        assert out == [2, 1, -1]
        assert list(index._retiring.values()) == [2, 1]

    def test_own_images_in_flight_count_against_the_cap(self):
        # 4 is this request's own store, not yet indexed: it is kept, so 3 is
        # the only other image within a cap of 2.
        index = _capped_index((1, 2, 3))
        bm = _capped_manager(2, (1, 2, 3, 4), _Store(held=()), index)
        bm._cap_path_images(_SEQ, (4,))
        assert list(index._retire_queue) == [2, 1]

    def test_a_shared_or_loading_tier_image_is_not_retired(self):
        index = _capped_index((1, 2, 3))
        for req in ("a", "b"):
            assert index.request_load(req, 1)
            index.complete_load(req)
        bm = _capped_manager(1, (1, 2, 3), _Store(held=()), index)
        bm._cap_path_images(_SEQ, ())
        assert list(index._retire_queue) == [2]
        assert index.request_load("c", 2)  # loading by the time a store lands
        bm.paged_state_checkpoints.take_offload_stores = lambda max_inflight: [
            (StateStoreOperationId(50, 1), ())
        ]
        [(op, _)] = bm.take_state_stores(4)
        assert op.supersedes == -1

    def test_an_image_is_queued_once(self):
        index = _capped_index((1, 2))
        bm = _capped_manager(1, (1, 2), _Store(held=()), index)
        bm._cap_path_images(_SEQ, ())
        bm._cap_path_images(_SEQ, ())
        assert list(index._retire_queue) == [1]

    def test_an_uncapped_tier_is_left_alone(self):
        index = StateOffloadIndex()  # the Mooncake Store's: retires nothing
        for h in (1, 2, 3):
            index.note_stored(h)
        bm = _capped_manager(1, (1, 2, 3), _Store(held=()), index)
        bm._cap_path_images(_SEQ, ())
        assert not index._retire_queue

    def test_a_landing_store_demotes_its_retirement(self):
        # Midstep stores carry no parent: the retirement must not wait on one.
        index = _capped_index((1, 2, 3))
        bm = _capped_manager(1, (1, 2, 3), _Store(held=()), index)
        bm._cap_path_images(_SEQ, ())
        ops = [StateStoreOperationId(h, 1) for h in (50, 51)]
        bm.paged_state_checkpoints.take_offload_stores = lambda max_inflight: [
            (op, ()) for op in ops
        ]
        landed, failed = (op for op, _ in bm.take_state_stores(4))
        assert (landed.supersedes, failed.supersedes) == (2, 1)
        bm.settle_state_store(landed, ok=True)
        bm.settle_state_store(failed, ok=False)
        assert list(index._demote_wanted) == [2]
        assert index.path_cap_retired == 1
        assert not index._retiring

    def test_a_store_never_retires_its_own_image(self):
        index = _capped_index((1, 2))
        assert not index.queue_retirement(9)  # not in the tier
        assert index.queue_retirement(1) and index.queue_retirement(2)
        assert index.next_retirement(StateStoreOperationId(1, 1)) == 2
        assert index.next_retirement(StateStoreOperationId(3, 1)) == -1

    def test_without_paged_checkpoints_the_cap_is_off(self, monkeypatch):
        monkeypatch.setenv("ATOM_STATE_CHECKPOINTS_PER_PATH", "2")
        bm = BlockManager(MockConfig(enable_prefix_caching=True))
        assert bm.paged_state_checkpoints is None
        assert bm.state_images_per_path == 0

    def test_off_by_default(self, monkeypatch):
        monkeypatch.delenv("ATOM_STATE_CHECKPOINTS_PER_PATH", raising=False)
        monkeypatch.delenv("ATOM_PREFIX_CACHE_PROMPT_ONLY", raising=False)
        bm = BlockManager(MockConfig(enable_prefix_caching=True))
        assert bm.state_images_per_path == 0 and not bm.publishes_prompt_only
