# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Prompt-only prefix publishing (ATOM_PREFIX_CACHE_PROMPT_ONLY) and the
per-path state image cap (ATOM_STATE_CHECKPOINTS_PER_PATH)."""

from collections import OrderedDict, deque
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
        store=store, take_offload_stores=lambda max_inflight: []
    )
    bm.state_offload = index
    bm.full_prompt_chain = lambda seq: list(chain)
    bm._tier_retire_queue = deque(maxlen=8192)
    bm._tier_retire_seen = OrderedDict()
    bm.path_images_demoted_hbm = 0
    bm.path_images_queued_tier = 0
    bm.path_images_retired_tier = 0
    bm._path_cap_log_at = float("inf")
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
        assert list(bm._tier_retire_queue) == [2, 1]
        handed = [StateStoreOperationId(h, 1) for h in (50, 51, 52)]
        bm.paged_state_checkpoints.take_offload_stores = lambda max_inflight: [
            (op, ()) for op in handed
        ]
        out = [op.supersedes for op, _ in bm.take_state_stores(4)]
        assert out == [2, 1, -1]
        assert bm.path_images_retired_tier == 2

    def test_own_images_in_flight_count_against_the_cap(self):
        # 4 is this request's own store, not yet indexed: it is kept, so 3 is
        # the only other image within a cap of 2.
        index = _capped_index((1, 2, 3))
        bm = _capped_manager(2, (1, 2, 3, 4), _Store(held=()), index)
        bm._cap_path_images(_SEQ, (4,))
        assert list(bm._tier_retire_queue) == [2, 1]

    def test_a_shared_or_loading_tier_image_is_not_retired(self):
        index = _capped_index((1, 2, 3))
        for req in ("a", "b"):
            assert index.request_load(req, 1)
            index.complete_load(req)
        bm = _capped_manager(1, (1, 2, 3), _Store(held=()), index)
        bm._cap_path_images(_SEQ, ())
        assert list(bm._tier_retire_queue) == [2]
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
        assert list(bm._tier_retire_queue) == [1]

    def test_an_uncapped_tier_is_left_alone(self):
        index = StateOffloadIndex()  # the Mooncake Store's: retires nothing
        for h in (1, 2, 3):
            index.note_stored(h)
        bm = _capped_manager(1, (1, 2, 3), _Store(held=()), index)
        bm._cap_path_images(_SEQ, ())
        assert not bm._tier_retire_queue

    def test_off_by_default(self, monkeypatch):
        monkeypatch.delenv("ATOM_STATE_CHECKPOINTS_PER_PATH", raising=False)
        monkeypatch.delenv("ATOM_PREFIX_CACHE_PROMPT_ONLY", raising=False)
        bm = BlockManager(MockConfig(enable_prefix_caching=True))
        assert bm.state_images_per_path == 0 and not bm.publishes_prompt_only
