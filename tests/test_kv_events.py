# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2024-2026 ATOM Project Contributors

"""Tests for atom/distributed/kv_events.py and the BlockManager hooks.

Covers:
  * Event schema + msgspec round-trip
  * BlockManager emits BlockStored only for newly finalized blocks (cache-hit reuse skips)
  * BlockManager emits BlockRemoved on lazy eviction
  * `take_events()` drain semantics
  * `clear_cache()` emits AllBlocksCleared
  * `record_remote_store()` emits BlockStored(medium=GPU)
  * a multimodal seq's blocks carry its seed in `extra_keys`
  * the wire encoding and replay protocol are vLLM's
  * ZmqEventPublisher PUB→SUB round-trip
  * NullEventPublisher is a no-op
"""

from __future__ import annotations

import array
import contextlib
import time
from types import SimpleNamespace

import msgspec
import pytest
from conftest import MockConfig
from wait_helpers import WAIT_S, wait_until

import atom.model_engine.block_manager as block_manager_mod
from atom.config import KVEventsConfig
from atom.distributed.kv_events import (
    _PACK_MIN_TOKENS,
    MEDIUM_GPU,
    REPLAY_CHUNK,
    REPLAY_DONE,
    AllBlocksCleared,
    BlockRemoved,
    BlockStored,
    BlockTransferred,
    EventBatch,
    NullEventPublisher,
    ZmqEventPublisher,
    event_encoder,
    make_publisher,
    offset_endpoint,
    pack_token_ids,
)
from atom.metrics.pp_stage import PPLoopMetrics
from atom.model_engine.block_manager import BlockManager
from atom.model_engine.scheduler import Scheduler
from atom.model_engine.sequence import new_token_ids

# zmq poll timeouts are in milliseconds.
_WAIT_MS = int(WAIT_S * 1000)
_POLL_MS = 200

# ── helpers ───────────────────────────────────────────────────────────────


def _bm_with_events(**overrides) -> BlockManager:
    """BlockManager wired up with KV events enabled."""

    class _KVEventsConfig:
        enable = True

    kwargs = {
        "enable_prefix_caching": True,
        "kv_cache_block_size": 4,
        "num_kvcache_blocks": 8,
    }
    kwargs.update(overrides)
    cfg = MockConfig(**kwargs)
    cfg.kv_events_config = _KVEventsConfig()
    return BlockManager(cfg)


def _chain_hashes(bm: BlockManager, seq, blocks: int) -> list[int]:
    """`seq`'s first `blocks` chained hashes, one `compute_hash` per block,
    independent of the manager's chain cache."""
    hbs, h, out = bm.hash_block_size, seq.cache_seed, []
    for i in range(blocks):
        h = bm.compute_hash(seq.token_ids[i * hbs : (i + 1) * hbs], h)
        out.append(h)
    return out


def _cache_chain_under_seed(bm: BlockManager, seq, seed: int) -> None:
    """Leave `seq`'s whole prompt chain cached, by its production writer,
    under `seed` in place of the seq's own (restored before returning)."""
    own, seq.cache_seed = seq.cache_seed, seed
    try:
        chain = bm.full_prompt_chain(seq)
        assert chain == _chain_hashes(bm, seq, len(chain))
    finally:
        seq.cache_seed = own
    assert bm._prompt_hash_chains[seq][0] == seed


def _token_ids(event: BlockStored) -> list[int]:
    """An event's tokens as a decoder reads them: the block manager hands the
    encoder the `array("i")` a sequence keeps them in."""
    return list(event.token_ids)


def _dcp_bm_with_events(monkeypatch) -> BlockManager:
    bm = _bm_with_events(decode_context_parallel_size=2)
    monkeypatch.setattr(
        bm,
        "num_pool_blocks",
        lambda seq_len: (seq_len + bm.hash_block_size - 1) // bm.hash_block_size,
    )
    return bm


# ── schema / msgspec round-trip ───────────────────────────────────────────


class TestEventSchema:
    def test_block_stored_roundtrip(self):
        evt = BlockStored(
            block_hashes=[111, 222],
            parent_block_hash=None,
            token_ids=[1, 2, 3, 4, 5, 6, 7, 8],
            block_size=4,
            lora_id=None,
            medium=MEDIUM_GPU,
            lora_name=None,
        )
        enc = msgspec.msgpack.Encoder().encode(evt)
        dec = msgspec.msgpack.Decoder(BlockStored).decode(enc)
        assert dec.block_hashes == [111, 222]
        assert dec.parent_block_hash is None
        assert dec.medium == MEDIUM_GPU
        assert dec.block_size == 4

    def test_block_stored_token_offset_roundtrip(self):
        # token_offset records the sequence position the first block of the run
        # covers, so consumers can map each block to [offset + i*block_size, ...).
        evt = BlockStored(
            block_hashes=[111, 222],
            parent_block_hash=None,
            token_ids=[1, 2, 3, 4, 5, 6, 7, 8],
            block_size=4,
            lora_id=None,
            medium=MEDIUM_GPU,
            lora_name=None,
            token_offset=16,
        )
        enc = msgspec.msgpack.Encoder().encode(evt)
        dec = msgspec.msgpack.Decoder(BlockStored).decode(enc)
        assert dec.token_offset == 16

    def test_block_stored_token_offset_defaults_none(self):
        evt = BlockStored(
            block_hashes=[1],
            parent_block_hash=None,
            token_ids=[1, 2, 3, 4],
            block_size=4,
            lora_id=None,
            medium=MEDIUM_GPU,
            lora_name=None,
        )
        dec = msgspec.msgpack.Decoder(BlockStored).decode(
            msgspec.msgpack.Encoder().encode(evt)
        )
        assert dec.token_offset is None

    def test_block_removed_roundtrip(self):
        evt = BlockRemoved(block_hashes=[111], medium=MEDIUM_GPU)
        enc = msgspec.msgpack.Encoder().encode(evt)
        dec = msgspec.msgpack.Decoder(BlockRemoved).decode(enc)
        assert dec.block_hashes == [111]

    def test_all_blocks_cleared_roundtrip(self):
        evt = AllBlocksCleared()
        enc = msgspec.msgpack.Encoder().encode(evt)
        dec = msgspec.msgpack.Decoder(AllBlocksCleared).decode(enc)
        assert dec.medium is None

    def test_block_transferred_roundtrip(self):
        evt = BlockTransferred(
            block_hashes=[1, 2, 3],
            from_medium=MEDIUM_GPU,
            to_medium="CPU",
        )
        enc = msgspec.msgpack.Encoder().encode(evt)
        dec = msgspec.msgpack.Decoder(BlockTransferred).decode(enc)
        assert dec.from_medium == MEDIUM_GPU
        assert dec.to_medium == "CPU"

    def test_event_batch_tagged_union(self):
        batch = EventBatch(
            ts=time.time(),
            events=[
                BlockStored(
                    block_hashes=[1],
                    parent_block_hash=None,
                    token_ids=[1, 2, 3, 4],
                    block_size=4,
                    lora_id=None,
                    medium=MEDIUM_GPU,
                    lora_name=None,
                ),
                BlockRemoved(block_hashes=[2], medium=MEDIUM_GPU),
                AllBlocksCleared(),
            ],
            data_parallel_rank=0,
        )
        enc = msgspec.msgpack.Encoder().encode(batch)
        dec = msgspec.msgpack.Decoder(EventBatch).decode(enc)
        assert len(dec.events) == 3
        assert isinstance(dec.events[0], BlockStored)
        assert isinstance(dec.events[1], BlockRemoved)
        assert isinstance(dec.events[2], AllBlocksCleared)


# ── BlockManager hooks ─────────────────────────────────────────────────────


def _admit(bm: BlockManager, seq):
    """allocate(seq, num_cached) + hash_blocks() — mirrors the scheduler."""
    n = bm.can_allocate(seq)
    if n < 0:
        raise AssertionError("no admission for seq")
    bm.allocate(seq, n)
    num_new_tokens = (seq.num_blocks - n) * bm.block_size
    bm.hash_blocks(seq, num_new_tokens)


class TestBlockManagerHooks:
    def test_disabled_no_overhead(self, block_manager_prefix, seq_factory):
        seq = seq_factory([1, 2, 3, 4, 5, 6, 7, 8])
        _admit(block_manager_prefix, seq)
        assert block_manager_prefix.take_events() == []

    def test_block_stored_on_first_allocate(self, seq_factory):
        bm = _bm_with_events()
        seq = seq_factory([1, 2, 3, 4, 5, 6, 7, 8])
        _admit(bm, seq)
        events = bm.take_events()
        stored = [e for e in events if isinstance(e, BlockStored)]
        assert len(stored) == 1
        assert stored[0].block_size == 4
        assert stored[0].medium == MEDIUM_GPU

    def test_block_stored_first_run_offset_is_zero(self, seq_factory):
        bm = _bm_with_events()
        seq = seq_factory([1, 2, 3, 4, 5, 6, 7, 8])
        _admit(bm, seq)
        stored = [e for e in bm.take_events() if isinstance(e, BlockStored)]
        assert len(stored) == 1
        assert stored[0].token_offset == 0

    def test_block_stored_offset_after_cached_prefix(self, seq_factory):
        # s2 reuses s1's first two blocks (tokens 1-8) and adds a third
        # block (tokens 9-12). The new run starts at block index 2, so its
        # token_offset must be 2 * block_size == 8.
        bm = _bm_with_events()
        s1 = seq_factory([1, 2, 3, 4, 5, 6, 7, 8])
        _admit(bm, s1)
        bm.take_events()

        s2 = seq_factory([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12])
        _admit(bm, s2)
        stored = [e for e in bm.take_events() if isinstance(e, BlockStored)]
        assert len(stored) == 1
        assert stored[0].token_offset == 8

    def test_drain_is_destructive(self, seq_factory):
        bm = _bm_with_events()
        seq = seq_factory([1, 2, 3, 4, 5, 6, 7, 8])
        _admit(bm, seq)
        first = bm.take_events()
        second = bm.take_events()
        assert first
        assert second == []

    def test_cache_hit_emits_only_new_blocks(self, seq_factory):
        bm = _bm_with_events()
        s1 = seq_factory([1, 2, 3, 4, 5, 6, 7, 8])
        _admit(bm, s1)
        first = bm.take_events()
        first_stored = [e for e in first if isinstance(e, BlockStored)]
        assert len(first_stored) == 1
        first_hashes = first_stored[0].block_hashes

        s2 = seq_factory([1, 2, 3, 4, 5, 6, 7, 8])
        _admit(bm, s2)
        events = bm.take_events()
        stored = [e for e in events if isinstance(e, BlockStored)]
        assert len(stored) == 1
        assert stored[0].parent_block_hash == first_hashes[0]

    def test_eviction_emits_block_removed(self, seq_factory):
        # Pool with a single block so the free FIFO has no choice but to
        # recycle the block that still carries s1's stale hash → eviction.
        bm = _bm_with_events(num_kvcache_blocks=1, kv_cache_block_size=4)
        s1 = seq_factory([1, 2, 3, 4])
        _admit(bm, s1)
        bm.deallocate(s1)
        bm.take_events()

        s2 = seq_factory([9, 9, 9, 9])
        _admit(bm, s2)
        events = bm.take_events()
        removed = [e for e in events if isinstance(e, BlockRemoved)]
        assert removed, f"expected BlockRemoved on eviction, got: {events}"
        assert removed[0].medium == MEDIUM_GPU

    def test_evictions_in_a_row_are_one_block_removed(self, seq_factory):
        # A prompt taking the pool's four cached blocks evicts them one after
        # the other: one event names all four. The blocks it then stores start
        # the next event, and so does an eviction after them.
        bm = _bm_with_events(num_kvcache_blocks=4, kv_cache_block_size=4)
        s1 = seq_factory(list(range(16)))
        _admit(bm, s1)
        (cached,) = [e for e in bm.take_events() if isinstance(e, BlockStored)]
        bm.deallocate(s1)

        s2 = seq_factory(list(range(100, 116)))
        _admit(bm, s2)
        removed, stored = bm.take_events()
        assert isinstance(removed, BlockRemoved) and isinstance(stored, BlockStored)
        assert sorted(removed.block_hashes) == sorted(cached.block_hashes)
        bm.deallocate(s2)

        _admit(bm, seq_factory(list(range(200, 204))))
        again, _ = bm.take_events()
        assert isinstance(again, BlockRemoved) and len(again.block_hashes) == 1
        assert again.block_hashes[0] in stored.block_hashes

    def test_cache_hit_reuse_does_not_emit_block_removed(self, seq_factory):
        bm = _bm_with_events(num_kvcache_blocks=8, kv_cache_block_size=4)
        s1 = seq_factory([1, 2, 3, 4, 5, 6, 7, 8])
        _admit(bm, s1)
        bm.deallocate(s1)
        bm.take_events()

        s2 = seq_factory([1, 2, 3, 4, 5, 6, 7, 8])
        _admit(bm, s2)
        events = bm.take_events()
        removed = [e for e in events if isinstance(e, BlockRemoved)]
        assert removed == [], f"cache hit must not emit BlockRemoved, got: {events}"

    def test_clear_cache_emits_all_cleared(self, seq_factory):
        bm = _bm_with_events()
        s1 = seq_factory([1, 2, 3, 4])
        _admit(bm, s1)
        bm.deallocate(s1)
        bm.take_events()

        bm.clear_cache()
        events = bm.take_events()
        cleared = [e for e in events if isinstance(e, AllBlocksCleared)]
        assert len(cleared) == 1

    def test_clear_cache_drops_hash_index(self, seq_factory):
        bm = _bm_with_events()
        s1 = seq_factory([1, 2, 3, 4])
        _admit(bm, s1)
        bm.deallocate(s1)
        assert bm.kv.num_indexed, "preconditions: hash should be cached"
        bm.clear_cache()
        assert bm.kv.num_indexed == 0

    def test_record_remote_store(self, seq_factory):
        # Received KV lives in this engine's HBM: reported on GPU, not as a
        # remote tier a consumer would have to know about.
        bm = _bm_with_events()
        bm.record_remote_store(
            block_hashes=[42, 43],
            token_ids=[1, 2, 3, 4, 5, 6, 7, 8],
            parent_block_hash=None,
        )
        events = bm.take_events()
        assert len(events) == 1
        assert isinstance(events[0], BlockStored)
        assert events[0].medium == MEDIUM_GPU
        assert events[0].block_hashes == [42, 43]
        assert events[0].extra_keys is None

    def test_multimodal_blocks_name_the_seed_in_extra_keys(self, seq_factory):
        # The seed starts a multimodal seq's whole hash chain, so every block
        # carries it, one `((seed, 0),)` entry per hash, the seed as 16 hex
        # digits at a fixed offset 0.
        import msgpack

        bm = _bm_with_events()
        seq = seq_factory(list(range(8)), multimodal_data={"cache_seed": 0x2A})
        _admit(bm, seq)
        (event,) = [e for e in bm.take_events() if isinstance(e, BlockStored)]
        assert len(event.block_hashes) == 2
        assert event.extra_keys == [(("000000000000002a", 0),)] * 2
        wire = msgpack.unpackb(event_encoder().encode(event))
        assert wire["extra_keys"] == [[["000000000000002a", 0]]] * 2

        bm.record_remote_store(
            block_hashes=[42, 43, 44],
            token_ids=list(range(12)),
            cache_seed=2**64 - 1,
        )
        (event,) = bm.take_events()
        assert event.extra_keys == [(("ffffffffffffffff", 0),)] * 3

    def test_multimodal_loaded_prefix_names_the_seed(self, seq_factory):
        bm = _bm_with_events()
        seq = seq_factory(list(range(8)), multimodal_data={"cache_seed": 7})
        bm.allocate(seq)
        assert bm.publish_loaded_prefix(seq, start_token=0, end_token=8) == 8
        (event,) = [e for e in bm.take_events() if isinstance(e, BlockStored)]
        assert event.extra_keys == [(("0000000000000007", 0),)] * 2

    def test_text_blocks_leave_extra_keys_off_the_wire(self, seq_factory):
        import msgpack

        bm = _bm_with_events()
        _admit(bm, seq_factory(list(range(8))))
        (event,) = [e for e in bm.take_events() if isinstance(e, BlockStored)]
        assert event.extra_keys is None
        assert "extra_keys" not in msgpack.unpackb(event_encoder().encode(event))

    def test_publish_loaded_prefix_offset_after_cached_prefix(self, seq_factory):
        # Blocks 0-1 hashed by the prefill path, blocks 2-3 restored by the
        # offload loader: one BlockStored for the two loaded blocks, positioned
        # at token 8 and chained off block 1's hash.
        bm = _bm_with_events()
        seq = seq_factory(list(range(16)))
        bm.allocate(seq)
        bm.hash_blocks(seq, 8)
        local = [e for e in bm.take_events() if isinstance(e, BlockStored)]
        assert len(local) == 1 and local[0].token_offset == 0

        assert bm.publish_loaded_prefix(seq, start_token=8, end_token=16) == 8

        (loaded,) = [e for e in bm.take_events() if isinstance(e, BlockStored)]
        assert (loaded.token_offset, loaded.block_size) == (8, 4)
        assert loaded.parent_block_hash == local[0].block_hashes[-1]
        assert loaded.block_hashes == [bm.kv.block(b).hash for b in seq.block_table[2:]]
        assert _token_ids(loaded) == list(range(8, 16))

    def test_a_loaded_run_ends_at_a_block_already_indexed(self, seq_factory):
        # Another request indexed the prompt's second block of four meanwhile:
        # the load reports the block before it and the two after it, each run
        # chained off the block it follows.
        bm = _bm_with_events(num_kvcache_blocks=16)
        tokens = list(range(16))
        hashes = []
        for i in range(4):
            parent = hashes[-1] if hashes else -1
            hashes.append(
                bm.compute_hash(
                    seq_factory(tokens).token_ids[i * 4 : i * 4 + 4], parent
                )
            )
        other = seq_factory(tokens[:8])
        bm.allocate(other)
        bm.kv.publish(other.block_table[1], hashes[1], other.token_ids[4:8])

        seq = seq_factory(tokens)
        bm.allocate(seq)
        bm.take_events()
        assert bm.publish_loaded_prefix(seq, start_token=0, end_token=16) == 16

        first, rest = [e for e in bm.take_events() if isinstance(e, BlockStored)]
        assert (first.block_hashes, first.parent_block_hash) == (hashes[:1], None)
        assert (first.token_offset, _token_ids(first)) == (0, tokens[:4])
        assert (rest.block_hashes, rest.parent_block_hash) == (hashes[2:], hashes[1])
        assert (rest.token_offset, _token_ids(rest)) == (8, tokens[8:])

    @pytest.mark.parametrize(
        "collision, hashed",
        [
            (None, [(1, 2), (2, 34), (34, 66), (66, 70)]),
            (1, [(1, 2)]),
            (34, [(1, 2), (2, 34), (34, 66)]),
            (49, [(1, 2), (2, 34), (34, 66)]),
        ],
    )
    def test_loaded_prefix_across_hash_batches(
        self, seq_factory, monkeypatch, collision, hashed
    ):
        # Block 0 is cached. Load block 1, then two batches of 32 and a tail.
        # A collision must stop publication even if later hashes are ready,
        # and no batch past the one holding it is hashed.
        bm = _bm_with_events(num_kvcache_blocks=96)
        tokens = list(range(70 * 4 + 3))
        seed = 2**64 - 1
        seq = seq_factory(tokens, multimodal_data={"cache_seed": seed})
        bm.allocate(seq)
        hashes = []
        for i in range(70):
            piece = seq.token_ids[i * 4 : i * 4 + 4]
            hashes.append(bm.compute_hash(piece, hashes[-1] if hashes else seed))
        bm.hash_blocks(seq, 4)
        if collision is not None:
            other = seq_factory([0, 1, 2, 3])
            bm.allocate(other)
            bm.kv.publish(other.block_table[0], hashes[collision], other.token_ids)
        bm.take_events()
        calls = []
        hash_run = bm._hash_run

        def spy(s, start, end, parent, known=()):
            calls.append((start, end))
            return hash_run(s, start, end, parent, known)

        monkeypatch.setattr(bm, "_hash_run", spy)

        stop = collision if collision is not None else len(hashes)
        assert bm.publish_loaded_prefix(seq, 4, len(tokens)) == (stop - 1) * 4
        assert calls == hashed
        assert [bm.kv.block(b).hash for b in seq.block_table[:stop]] == hashes[:stop]
        assert all(bm.kv.block(b).hash == -1 for b in seq.block_table[stop:])
        assert list(seq.token_ids) == tokens
        if stop == 1:
            assert not bm.take_events()
            return
        (event,) = bm.take_events()
        assert event.parent_block_hash == hashes[0]
        assert event.block_hashes == hashes[1:stop]
        assert event.token_offset == 4
        assert _token_ids(event) == tokens[4 : stop * 4]
        assert len(event.extra_keys) == stop - 1

    @staticmethod
    def _spy_hashing(bm, monkeypatch):
        """Record the `_hash_run` calls and the blocks they actually hash:
        `(start, end)` per `chained_block_hashes` run, `1` per lone block."""
        calls, hashed = [], []
        hash_run, compute_hash = bm._hash_run, bm.compute_hash
        chained = block_manager_mod.chained_block_hashes

        def spy_run(s, start, end, parent, known=()):
            calls.append((start, end))
            return hash_run(s, start, end, parent, known)

        def spy_chained(tokens, hbs, start, end, parent):
            hashed.append((start, end))
            return chained(tokens, hbs, start, end, parent)

        def spy_one(block, parent):
            hashed.append(1)
            return compute_hash(block, parent)

        monkeypatch.setattr(bm, "_hash_run", spy_run)
        monkeypatch.setattr(bm, "compute_hash", spy_one)
        monkeypatch.setattr(block_manager_mod, "chained_block_hashes", spy_chained)
        return calls, hashed

    @pytest.mark.parametrize(
        "chain, hashed",
        [
            ("full", []),
            ("first_40", [(40, 66), (66, 70)]),
            ("stale_link", [1, (2, 34), (34, 66), (66, 70)]),
            ("other_seed", [1, (2, 34), (34, 66), (66, 70)]),
        ],
    )
    def test_loaded_prefix_names_blocks_from_prompt_chain(
        self, seq_factory, monkeypatch, chain, hashed
    ):
        # Block 0 is cached; blocks 1-69 are loaded. Blocks the seq's prompt
        # chain names are not hashed again; a chain for another seed, or one
        # whose link before the load is not the parent, is not used.
        bm = _bm_with_events(num_kvcache_blocks=96)
        tokens = list(range(70 * 4 + 3))
        seed = 2**64 - 1
        seq = seq_factory(tokens, multimodal_data={"cache_seed": seed})
        bm.allocate(seq)
        hashes = _chain_hashes(bm, seq, 70)
        bm.hash_blocks(seq, 4)
        assert bm.kv.block(seq.block_table[0]).hash == hashes[0]
        # The chain is cached by its production writer (`_prompt_hashes`).
        if chain == "full":
            assert bm.full_prompt_chain(seq) == hashes
        elif chain == "first_40":
            assert bm.prefix_hash_chain(seq, [], 40) == hashes[:40]
        elif chain == "other_seed":
            _cache_chain_under_seed(bm, seq, seed ^ 1)
        else:
            # Defensive guard only: no production path is known to leave a
            # chain under the seq's own seed whose link before the load
            # differs from the block table, so this state is written by hand.
            bm._prompt_hash_chains[seq] = (seed, [h ^ 1 for h in hashes])
        cached = len(bm._prompt_hash_chains[seq][1])
        assert cached == (40 if chain == "first_40" else 70)
        bm.take_events()
        calls, got = self._spy_hashing(bm, monkeypatch)

        assert bm.publish_loaded_prefix(seq, 4, len(tokens)) == 69 * 4
        assert calls == [(1, 2), (2, 34), (34, 66), (66, 70)]
        assert got == hashed
        assert [bm.kv.block(b).hash for b in seq.block_table[:70]] == hashes
        (event,) = bm.take_events()
        assert event.block_hashes == hashes[1:]
        assert _token_ids(event) == tokens[4:280]

    @pytest.mark.parametrize("other_seed", [False, True])
    def test_loaded_prefix_from_block_0_checks_chain_seed(
        self, seq_factory, monkeypatch, other_seed
    ):
        # A load from block 0 has no parent link to check: only the seed
        # keeps another seed's chain out.
        bm = _bm_with_events(num_kvcache_blocks=96)
        tokens = list(range(70 * 4 + 3))
        seq = seq_factory(tokens)
        bm.allocate(seq)
        hashes = _chain_hashes(bm, seq, 70)
        if other_seed:
            _cache_chain_under_seed(bm, seq, 7)  # the seq's own is -1
        else:
            assert bm.full_prompt_chain(seq) == hashes
        bm.take_events()
        calls, got = self._spy_hashing(bm, monkeypatch)

        assert bm.publish_loaded_prefix(seq, 0, len(tokens)) == 70 * 4
        assert calls == [(0, 1), (1, 33), (33, 65), (65, 70)]
        assert got == ([1, (1, 33), (33, 65), (65, 70)] if other_seed else [])
        assert [bm.kv.block(b).hash for b in seq.block_table[:70]] == hashes
        (event,) = bm.take_events()
        assert event.block_hashes == hashes

    def test_completion_block_never_looks_up_the_prompt_chain(
        self, seq_factory, monkeypatch
    ):
        # A completion block lies past the prompt chain (which ends at the
        # last full prompt block), so publishing it never reads the chain:
        # `_known_chain` runs only on the `_hash_run` branch, not per step.
        bm = _bm_with_events(num_kvcache_blocks=16)
        tokens = list(range(2 * 4 + 1))
        seq = seq_factory(tokens)
        assert bm.allocate(seq)
        hashes = _chain_hashes(bm, seq, 2)
        assert bm.full_prompt_chain(seq) == hashes
        looked_up = []
        known_chain = bm._known_chain

        def spy(s, start, parent):
            looked_up.append(start)
            return known_chain(s, start, parent)

        monkeypatch.setattr(bm, "_known_chain", spy)
        bm.hash_blocks(seq, len(tokens))
        assert looked_up == [0]  # the prompt run reads the chain
        assert [bm.kv.block(b).hash for b in seq.block_table[:2]] == hashes
        bm.take_events()
        looked_up.clear()

        for t in range(3):
            seq.append_token(100 + t)
        assert len(seq.block_table) == 3
        bm.hash_decode_blocks(seq, 12, snapshot_step=0)
        assert looked_up == []
        (h2,) = _chain_hashes(bm, seq, 3)[2:]
        assert bm.kv.block(seq.block_table[2]).hash == h2
        (event,) = bm.take_events()
        assert event.block_hashes == [h2]
        assert event.parent_block_hash == hashes[1]
        assert _token_ids(event) == [8, 100, 101, 102]

    def test_packed_token_ids_decode_as_the_list(self):
        # The array header changes form at 16 and at 65536 tokens.
        for n in (0, 1, 15, 16, 127, 128, 4096, 65535, 65536, 70000):
            tokens = new_token_ids((i * 7919) % 200_000 for i in range(n))
            event = BlockStored(
                block_hashes=[1],
                parent_block_hash=None,
                token_ids=tokens,
                block_size=max(n, 1),
                lora_id=None,
                medium=MEDIUM_GPU,
                lora_name=None,
            )
            # The publisher's encoder takes the array; a list encodes to the
            # same value.
            packed = event_encoder().encode(event)
            wire = msgspec.msgpack.Decoder(BlockStored).decode(packed)
            assert wire.token_ids == tokens.tolist(), n
            assert msgspec.msgpack.decode(pack_token_ids(tokens)) == tokens.tolist()

    def test_a_short_token_array_goes_out_as_the_list_does(self):
        # numpy's fixed cost is more than a short list's encoding (decode
        # stores a block of 16 tokens a seq a step), so below the threshold
        # the wire is byte for byte what a list field gives; from it on every
        # token takes the 5-byte uint32 form.
        def stored(token_ids):
            return BlockStored(
                block_hashes=[1],
                parent_block_hash=None,
                token_ids=token_ids,
                block_size=16,
                lora_id=None,
                medium=MEDIUM_GPU,
                lora_name=None,
            )

        threshold = _PACK_MIN_TOKENS
        # Ids of every msgpack width: 1, 2, 3 and 5 bytes.
        ids = [7, 127, 128, 255, 256, 65535, 65536, 199_999]
        for n in (0, 1, 16, threshold - 1):
            tokens = new_token_ids(ids[i % len(ids)] for i in range(n))
            as_array = event_encoder().encode(stored(tokens))
            assert as_array == msgspec.msgpack.encode(stored(tokens.tolist())), n
        for n in (threshold, threshold + 1, 4096):
            tokens = new_token_ids(ids[i % len(ids)] for i in range(n))
            as_array = event_encoder().encode(stored(tokens))
            as_list = msgspec.msgpack.encode(stored(tokens.tolist()))
            assert bytes(pack_token_ids(tokens)) in as_array, n
            assert len(as_array) > len(as_list), n
            assert msgspec.msgpack.decode(as_array) == msgspec.msgpack.decode(as_list)

    def test_record_remote_store_carries_token_offset(self, seq_factory):
        bm = _bm_with_events()
        bm.record_remote_store(
            block_hashes=[42, 43],
            token_ids=[1, 2, 3, 4, 5, 6, 7, 8],
            parent_block_hash=None,
            token_offset=16,
        )
        events = bm.take_events()
        assert len(events) == 1
        assert events[0].token_offset == 16

    def test_record_remote_store_no_op_when_disabled(self, block_manager):
        # block_manager fixture has events disabled
        block_manager.record_remote_store(block_hashes=[1], token_ids=[0])
        assert block_manager.take_events() == []


class TestDCPBlockStoredGranularity:
    @staticmethod
    def _only_stored_event(bm):
        stored = [event for event in bm.take_events() if isinstance(event, BlockStored)]
        assert len(stored) == 1
        return stored[0]

    @staticmethod
    def _assert_hash_block_aligned(event, expected_hashes):
        assert event.block_size == 8
        assert len(event.block_hashes) == expected_hashes
        assert len(_token_ids(event)) == expected_hashes * event.block_size

    def test_hash_blocks_reports_hash_block_size(self, seq_factory, monkeypatch):
        bm = _dcp_bm_with_events(monkeypatch)
        seq = seq_factory(list(range(16)))
        bm.allocate(seq)

        bm.hash_blocks(seq, seq.num_prompt_tokens)

        event = self._only_stored_event(bm)
        self._assert_hash_block_aligned(event, expected_hashes=2)
        assert _token_ids(event) == list(range(16))

    def test_publish_loaded_prefix_reports_hash_block_size(
        self, seq_factory, monkeypatch
    ):
        bm = _dcp_bm_with_events(monkeypatch)
        seq = seq_factory(list(range(8)))
        bm.allocate(seq)

        assert bm.publish_loaded_prefix(seq, start_token=0, end_token=8) == 8

        event = self._only_stored_event(bm)
        self._assert_hash_block_aligned(event, expected_hashes=1)
        assert _token_ids(event) == list(range(8))

    def test_publish_loaded_prefix_offset_after_cached_prefix_dcp(
        self, seq_factory, monkeypatch
    ):
        # Block-table entry 0 was hashed locally (8 tokens at hbs=8); the
        # offload load fills entry 1. Its event must start at token 8, in
        # hash-block units, and chain off the locally hashed block.
        bm = _dcp_bm_with_events(monkeypatch)
        seq = seq_factory(list(range(16)))
        bm.allocate(seq)
        bm.hash_blocks(seq, 8)
        local = self._only_stored_event(bm)

        assert bm.publish_loaded_prefix(seq, start_token=8, end_token=16) == 8

        event = self._only_stored_event(bm)
        self._assert_hash_block_aligned(event, expected_hashes=1)
        assert event.token_offset == 8
        assert event.parent_block_hash == local.block_hashes[-1]
        assert _token_ids(event) == list(range(8, 16))

    def test_record_remote_store_reports_hash_block_size(self, monkeypatch):
        bm = _dcp_bm_with_events(monkeypatch)

        bm.record_remote_store(
            block_hashes=[42, 43],
            token_ids=list(range(16)),
        )

        event = self._only_stored_event(bm)
        self._assert_hash_block_aligned(event, expected_hashes=2)
        assert event.medium == MEDIUM_GPU


# ── Scheduler: BlockStored on remote-KV completion ─────────────────────────


class TestSchedulerRemoteStore:
    """`Scheduler._update_waiting_for_remote_kv` walks the block table and
    emits one BlockStored for the blocks that arrived from the
    producer. The stub block manager records the call so the test pins the
    offset/parent derivation without a real pool."""

    @staticmethod
    def _scheduler(hash_block_size: int, blocks: dict[int, tuple[int, list[int]]]):
        calls: list[dict] = []
        # A block keeps its tokens as int32 bytes (`Block.token_bytes`).
        table = {
            bid: SimpleNamespace(hash=h, token_bytes=array.array("i", toks).tobytes())
            for bid, (h, toks) in blocks.items()
        }
        bm = SimpleNamespace(
            kv_events_enabled=True,
            enable_prefix_caching=False,  # isolate the event path
            hash_block_size=hash_block_size,
            kv=SimpleNamespace(block=lambda bid: table[bid]),
            record_remote_store=lambda **kw: calls.append(kw),
        )
        sched = Scheduler.__new__(Scheduler)
        sched.block_manager = bm
        sched.kv_connector = SimpleNamespace(is_offload=False)
        sched.finished_recving_kv_req_ids = []
        return sched, calls

    def test_offset_and_parent_follow_first_remote_block(self):
        # Blocks 0-1 were a local prefix hit (8 cached tokens at hbs=4), blocks
        # 2-3 arrived remotely. The event must start at token 8 and chain off
        # the last cached hash.
        sched, calls = self._scheduler(
            hash_block_size=4,
            blocks={
                10: (100, [0, 1, 2, 3]),
                11: (101, [4, 5, 6, 7]),
                12: (102, [8, 9, 10, 11]),
                13: (103, [12, 13, 14, 15]),
            },
        )
        sched.finished_recving_kv_req_ids = ["7"]
        seq = SimpleNamespace(
            id=7, block_table=[10, 11, 12, 13], num_cached_tokens=8, cache_seed=-1
        )

        assert sched._update_waiting_for_remote_kv(seq) is True
        assert calls == [
            {
                "block_hashes": [102, 103],
                "token_ids": new_token_ids(range(8, 16)),
                "parent_block_hash": 101,
                "token_offset": 8,
                "cache_seed": -1,
            }
        ]

    def test_unhashed_block_pushes_offset_past_cached_prefix(self):
        # An unhashed (partial) block right after the cached prefix is skipped;
        # the offset must come from the first remote block's real index (3),
        # not from num_cached_blocks (2).
        sched, calls = self._scheduler(
            hash_block_size=4,
            blocks={
                10: (100, [0, 1, 2, 3]),
                11: (101, [4, 5, 6, 7]),
                12: (-1, []),
                13: (103, [12, 13, 14, 15]),
            },
        )
        sched.finished_recving_kv_req_ids = [8]
        seq = SimpleNamespace(
            id=8, block_table=[10, 11, 12, 13], num_cached_tokens=8, cache_seed=-1
        )

        assert sched._update_waiting_for_remote_kv(seq) is True
        assert len(calls) == 1
        assert calls[0]["block_hashes"] == [103]
        assert calls[0]["parent_block_hash"] == 101
        assert calls[0]["token_offset"] == 12

    def test_offset_uses_hash_block_size_under_dcp(self):
        # DCP world size 2, block_size 4 -> each block-table entry spans 8
        # global tokens. One cached entry (8 tokens) then one remote entry: the
        # remote event starts at token 8, not at 1 * block_size == 4.
        sched, calls = self._scheduler(
            hash_block_size=8,
            blocks={
                20: (200, list(range(8))),
                21: (201, list(range(8, 16))),
            },
        )
        sched.finished_recving_kv_req_ids = ["9"]
        seq = SimpleNamespace(
            id=9, block_table=[20, 21], num_cached_tokens=8, cache_seed=-1
        )

        assert sched._update_waiting_for_remote_kv(seq) is True
        assert calls == [
            {
                "block_hashes": [201],
                "token_ids": new_token_ids(range(8, 16)),
                "parent_block_hash": 200,
                "token_offset": 8,
                "cache_seed": -1,
            }
        ]

    def test_multimodal_seed_reaches_the_event(self):
        sched, calls = self._scheduler(
            hash_block_size=4, blocks={10: (100, [0, 1, 2, 3])}
        )
        sched.finished_recving_kv_req_ids = ["5"]
        seq = SimpleNamespace(id=5, block_table=[10], num_cached_tokens=0, cache_seed=9)

        assert sched._update_waiting_for_remote_kv(seq) is True
        assert [call["cache_seed"] for call in calls] == [9]

    def test_no_event_when_everything_was_cached(self):
        sched, calls = self._scheduler(
            hash_block_size=4, blocks={10: (100, [0, 1, 2, 3])}
        )
        sched.finished_recving_kv_req_ids = ["1"]
        seq = SimpleNamespace(id=1, block_table=[10], num_cached_tokens=4)

        assert sched._update_waiting_for_remote_kv(seq) is True
        assert calls == []


# ── Config ─────────────────────────────────────────────────────────────────


class TestKVEventsConfig:
    def test_new_fields_do_not_shift_positional_callers(self):
        # replay_* were appended after the pre-existing fields so a positional
        # KVEventsConfig(enable, publisher, endpoint, topic, hwm, buffer_steps)
        # still binds the same way.
        cfg = KVEventsConfig(True, "zmq", "tcp://127.0.0.1:5557", "t", 128, 64)
        assert cfg.hwm == 128
        assert cfg.buffer_steps == 64
        assert cfg.replay_endpoint == ""
        assert cfg.replay_buffer_steps == 10_000


class TestPPPublisherOwnership:
    @staticmethod
    def _scheduler(pp_rank: int) -> Scheduler:
        class _KVEventsConfig:
            enable = True
            publisher = "zmq"
            endpoint = f"inproc://test-kv-pp-{pp_rank}"
            topic = ""
            hwm = 0
            buffer_steps = 8
            replay_endpoint = ""
            replay_buffer_steps = 8

        cfg = MockConfig(enable_prefix_caching=True)
        cfg.kv_events_config = _KVEventsConfig()
        cfg.parallel_config = SimpleNamespace(
            data_parallel_rank=0, pipeline_parallel_rank=pp_rank
        )
        return Scheduler(cfg)

    def test_head_stage_publishes(self):
        pytest.importorskip("zmq")
        sched = self._scheduler(pp_rank=0)
        try:
            assert isinstance(sched.kv_event_publisher, ZmqEventPublisher)
        finally:
            sched.shutdown_kv_events()

    def test_downstream_stage_gets_null_publisher(self):
        # Downstream PP stages never schedule, so they must not bind the
        # (per-DP-rank) endpoints the head stage on the same host owns.
        sched = self._scheduler(pp_rank=1)
        assert isinstance(sched.kv_event_publisher, NullEventPublisher)
        sched.shutdown_kv_events()


class TestPPLoopPublication:
    STORED = BlockStored(
        block_hashes=[1],
        parent_block_hash=None,
        token_ids=[1, 2, 3, 4],
        block_size=4,
        lora_id=None,
        medium=MEDIUM_GPU,
        lora_name=None,
    )
    REMOVED = BlockRemoved(block_hashes=[1], medium=MEDIUM_GPU)

    @staticmethod
    def _run(loop, steps, *, work="forward", publish=None, calls=None):
        """Run a PP stage's `loop` for one iteration per entry of `steps`: the
        events the iteration's work logs, ending, if the work fails, with the
        exception it raises. The head's `work` is a forward, idle KV-transfer
        progress (`"kv"`), or none. Returns what reached the publisher, with the
        phase it reached it in, and the events left in the log; `calls` gets the
        phase of every `publish_kv_events` call."""
        from aiter_stub import stubbed_aiter

        with stubbed_aiter():
            from atom.model_engine.engine_core import EngineCore
            from atom.model_engine.pp_engine_core import PPEngineCoreProc

        log, published, phase = [], [], ["serving"]
        calls = [] if calls is None else calls
        pending, left = iter(steps), iter(range(len(steps), -1, -1))

        def do_work():
            for item in next(pending):
                if isinstance(item, Exception):
                    raise item
                log.append(item)

        def take_events():
            events = log[:]
            log.clear()
            return events

        def shutdown_requested():
            if next(left) == 0:
                phase[0] = "shutdown"
            return phase[0] == "shutdown"

        def recv_metadata(**_):
            do_work()

        def record(events):
            published.append((phase[0], events))

        def publish_kv_events():
            calls.append(phase[0])
            Scheduler.publish_kv_events(scheduler)

        def run_then_publish(step):
            return EngineCore._run_then_publish_kv_events(proc, step)

        scheduler = SimpleNamespace(
            block_manager=SimpleNamespace(take_events=take_events),
            kv_event_publisher=SimpleNamespace(publish=publish or record),
            heartbeat_throughput=lambda _: None,
            stop_charging_admission_gates=lambda: None,
            is_finished=lambda: work != "forward",
            shutdown_kv_events=lambda: None,
            close_kv_connector=lambda: None,
            publish_kv_events=publish_kv_events,
        )
        proc = SimpleNamespace(
            utility_queue=None,
            utility_handler=SimpleNamespace(
                process_queue=lambda *_: None, push_metrics=lambda **_: None
            ),
            pull_and_process_input_queue=shutdown_requested,
            _is_engine_held=lambda: False,
            _in_flight=(),
            _pp_head_step=do_work,
            _run_then_publish_kv_events=run_then_publish,
            has_pending_kv_work=lambda: work == "kv",
            _advance_idle_kv_transfer=do_work,
            _wait_for_input=lambda: None,
            _drain_kv_work_at_exit=lambda: None,
            kv_transfer_enabled=False,
            pp_transport=SimpleNamespace(recv_metadata=recv_metadata),
            pp_loop_metrics=PPLoopMetrics(1),
            runner_mgr=SimpleNamespace(call_func=lambda *_, **__: None),
            scheduler=scheduler,
        )
        getattr(PPEngineCoreProc, loop)(proc)
        return published, log

    def test_head_publishes_each_forwards_events_while_serving(self):
        stored, removed = self.STORED, self.REMOVED
        published, left = self._run("_head_busy_loop", [[stored], [removed], [stored]])
        assert published == [
            ("serving", [stored]),
            ("serving", [removed]),
            ("serving", [stored]),
        ]
        assert left == []

    def test_head_publishes_after_idle_kv_transfer_progress(self):
        removed = self.REMOVED
        published, left = self._run("_head_busy_loop", [[removed]], work="kv")
        assert published == [("serving", [removed])]
        assert left == []

    def test_head_publishes_nothing_on_an_idle_spin(self):
        calls = []
        self._run("_head_busy_loop", [[]] * 1000, work=None, calls=calls)
        assert calls == ["shutdown"]

    def test_a_publisher_error_is_logged_and_masks_no_step_error(self, caplog):
        def fail(events):
            raise RuntimeError("publisher down")

        failed = "KV event publish after engine step failed"
        self._run("_head_busy_loop", [[self.STORED], [self.STORED]], publish=fail)
        assert caplog.text.count(failed) == 2
        with pytest.raises(ValueError, match="step failed"):
            steps = [[self.STORED, ValueError("step failed")]]
            self._run("_head_busy_loop", steps, publish=fail)
        assert caplog.text.count(failed) == 3

    def test_downstream_stages_publish_nothing(self):
        calls = []
        steps = [[self.STORED], [self.REMOVED]]
        published, _ = self._run("_downstream_busy_loop", steps, calls=calls)
        assert published == []
        assert calls == []


def test_disagg_decode_publishes_each_steps_events():
    """The disagg decode process owns the KV blocks, so its step override runs
    under the same step-then-publish as `EngineCore`'s."""
    from aiter_stub import stubbed_aiter

    with stubbed_aiter():
        from atom.model_engine.engine_core import DecodeEngineCore

    stored, log, published = TestPPLoopPublication.STORED, [], []

    def schedule():
        # Still waiting for PrefillDone: returns None, after logging an event.
        log.append(stored)

    def take_events():
        events = log[:]
        log.clear()
        return events

    scheduler = SimpleNamespace(
        block_manager=SimpleNamespace(take_events=take_events),
        kv_event_publisher=SimpleNamespace(publish=published.append),
        has_requests=lambda: True,
        schedule=schedule,
    )
    scheduler.publish_kv_events = lambda: Scheduler.publish_kv_events(scheduler)
    core = object.__new__(DecodeEngineCore)
    core.scheduler = scheduler
    assert core._process_engine_step() is False
    assert published == [[stored]]
    assert log == []


# ── Per-DP-rank endpoints ──────────────────────────────────────────────────


class TestEndpointOffset:
    @pytest.mark.parametrize(
        ("endpoint", "rank", "expected"),
        [
            ("tcp://127.0.0.1:5557", None, "tcp://127.0.0.1:5557"),
            ("tcp://127.0.0.1:5557", 0, "tcp://127.0.0.1:5557"),
            ("tcp://127.0.0.1:5557", 3, "tcp://127.0.0.1:5560"),
            ("tcp://*:5557", 1, "tcp://*:5558"),
            ("tcp://[::1]:5557", 2, "tcp://[::1]:5559"),
            ("ipc:///tmp/kv-events.sock", 1, "ipc:///tmp/kv-events.sock_dp1"),
            ("inproc://kv", 2, "inproc://kv_dp2"),
        ],
    )
    def test_offset_endpoint(self, endpoint, rank, expected):
        assert offset_endpoint(endpoint, rank) == expected

    def test_tcp_without_numeric_port_is_rejected_for_nonzero_rank(self):
        with pytest.raises(ValueError, match="numeric port"):
            offset_endpoint("tcp://127.0.0.1:*", 1)

    def test_bind_collision_explains_endpoint_rules(self):
        pytest.importorskip("zmq")
        pub = ZmqEventPublisher(endpoint="inproc://test-kv-collide", buffer_steps=4)
        try:
            with pytest.raises(RuntimeError, match="data_parallel_size apart"):
                ZmqEventPublisher(endpoint="inproc://test-kv-collide", buffer_steps=4)
        finally:
            pub.shutdown()

    def test_dp_ranks_bind_distinct_pub_and_replay_sockets(self):
        # Two ranks configured with the *same* endpoints (as every DP Scheduler
        # is) must both start; before the offset rank 1 died on address-in-use.
        pytest.importorskip("zmq")
        pub_ep = "inproc://test-kv-dp-pub"
        replay_ep = "inproc://test-kv-dp-router"
        pubs = []
        try:
            for rank in (0, 1):
                pubs.append(
                    ZmqEventPublisher(
                        endpoint=pub_ep,
                        replay_endpoint=replay_ep,
                        buffer_steps=4,
                        data_parallel_rank=rank,
                    )
                )
            assert pubs[0].endpoint == pub_ep
            assert pubs[0].replay_endpoint == replay_ep
            assert pubs[1].endpoint == pub_ep + "_dp1"
            assert pubs[1].replay_endpoint == replay_ep + "_dp1"
        finally:
            for pub in pubs:
                pub.shutdown()


# ── Publisher ──────────────────────────────────────────────────────────────


class TestPublisher:
    def test_null_publisher_is_no_op(self):
        pub = NullEventPublisher()
        pub.publish([BlockRemoved(block_hashes=[1], medium=MEDIUM_GPU)])
        pub.shutdown()

    def test_make_publisher_disabled_returns_null(self):
        pub = make_publisher(enabled=False, publisher_kind="zmq", endpoint="tcp://*:0")
        assert isinstance(pub, NullEventPublisher)

    def test_make_publisher_null_kind_returns_null(self):
        pub = make_publisher(enabled=True, publisher_kind="null", endpoint="")
        assert isinstance(pub, NullEventPublisher)

    def test_make_publisher_unknown_kind_raises(self):
        with pytest.raises(ValueError):
            make_publisher(enabled=True, publisher_kind="kafka", endpoint="")


class TestReplayEndpointWiring:
    def test_make_publisher_forwards_replay_endpoint(self):
        pytest.importorskip("zmq")
        pub = make_publisher(
            enabled=True,
            publisher_kind="zmq",
            endpoint="inproc://mp-replay-pub",
            replay_endpoint="inproc://mp-replay-router",
        )
        try:
            assert pub._replay is not None
            assert pub._replay_buffer is not None
        finally:
            pub.shutdown()

    def test_make_publisher_no_replay_by_default(self):
        pytest.importorskip("zmq")
        pub = make_publisher(
            enabled=True, publisher_kind="zmq", endpoint="inproc://mp-noreplay"
        )
        try:
            assert pub._replay is None
        finally:
            pub.shutdown()

    def test_env_replay_endpoint_default_and_override(self, monkeypatch):
        from atom.utils import envs

        monkeypatch.delenv("ATOM_KV_EVENTS_REPLAY_ENDPOINT", raising=False)
        assert envs.ATOM_KV_EVENTS_REPLAY_ENDPOINT == ""
        monkeypatch.setenv("ATOM_KV_EVENTS_REPLAY_ENDPOINT", "tcp://127.0.0.1:5558")
        assert envs.ATOM_KV_EVENTS_REPLAY_ENDPOINT == "tcp://127.0.0.1:5558"

    def test_replay_buffer_steps_is_independent_knob(self):
        pytest.importorskip("zmq")
        # replay buffer size is decoupled from the send-queue depth.
        pub = ZmqEventPublisher(
            endpoint="inproc://rb-knob-pub",
            replay_endpoint="inproc://rb-knob-router",
            buffer_steps=64,
            replay_buffer_steps=3,
        )
        try:
            assert pub._replay_buffer.maxlen == 3
        finally:
            pub.shutdown()

    def test_env_replay_buffer_steps(self, monkeypatch):
        from atom.utils import envs

        monkeypatch.delenv("ATOM_KV_EVENTS_REPLAY_BUFFER_STEPS", raising=False)
        assert envs.ATOM_KV_EVENTS_REPLAY_BUFFER_STEPS == 10000
        monkeypatch.setenv("ATOM_KV_EVENTS_REPLAY_BUFFER_STEPS", "7")
        assert envs.ATOM_KV_EVENTS_REPLAY_BUFFER_STEPS == 7

    def test_zmq_publisher_roundtrip(self):
        # Skip cleanly when pyzmq isn't installed (zmq is an optional dep of
        # the publisher, not of the engine).
        zmq = pytest.importorskip("zmq")

        # inproc:// avoids TCP port collisions in CI; it shares the
        # process-wide zmq.Context.instance() the publisher binds to.
        endpoint = "inproc://test-kv-events-roundtrip"
        pub = ZmqEventPublisher(endpoint=endpoint, buffer_steps=16)
        ctx = zmq.Context.instance()
        sub = ctx.socket(zmq.SUB)
        try:
            sub.setsockopt(zmq.SUBSCRIBE, b"")
            sub.connect(endpoint)
            decoder = msgspec.msgpack.Decoder(EventBatch)
            event = BlockRemoved(block_hashes=[7], medium=MEDIUM_GPU)
            frames = _first_live_batch(sub, lambda: pub.publish([event]))
            # Wire layout is [topic, seq, payload]; topic is empty by default.
            assert len(frames) == 3
            topic, seq_bytes, payload = frames
            assert topic == b""
            # 8-byte big-endian seq frame (don't assume which batch arrived
            # first — the warm-up loop above may drop early ones on connect).
            assert len(seq_bytes) == 8
            batch = decoder.decode(payload)
            assert len(batch.events) == 1
            assert isinstance(batch.events[0], BlockRemoved)
        finally:
            sub.close(linger=0)
            pub.shutdown()

    def test_zmq_publisher_seq_is_monotonic(self):
        zmq = pytest.importorskip("zmq")
        endpoint = "inproc://test-kv-events-seq"
        pub = ZmqEventPublisher(endpoint=endpoint, buffer_steps=64)
        ctx = zmq.Context.instance()
        sub = ctx.socket(zmq.SUB)
        try:
            sub.setsockopt(zmq.SUBSCRIBE, b"")
            sub.connect(endpoint)
            # Warm up past the ZMQ "slow joiner": publish until the SUB actually
            # receives one (subscription now live), then drain extras. A
            # warm-up batch arriving after the drain still carries the seq
            # right before the next ones, so the check below holds either way.
            warm_up = BlockRemoved(block_hashes=[0], medium=MEDIUM_GPU)
            _first_live_batch(sub, lambda: pub.publish([warm_up]))
            while sub.poll(timeout=100):
                sub.recv_multipart()
            # The next batches must arrive with strictly consecutive seqs.
            for i in range(5):
                pub.publish([BlockRemoved(block_hashes=[i], medium=MEDIUM_GPU)])
            seqs: list[int] = []
            while len(seqs) < 5 and sub.poll(timeout=_WAIT_MS):
                _, seq_bytes, _ = sub.recv_multipart()
                seqs.append(int.from_bytes(seq_bytes, "big"))
            assert len(seqs) == 5, seqs
            assert all(seqs[i + 1] == seqs[i] + 1 for i in range(4)), seqs
        finally:
            sub.close(linger=0)
            pub.shutdown()

    def test_replay_recovers_missed_batches(self):
        # No SUB here: the replay buffer is populated by the sender regardless
        # of delivery, so we wait on stats["sent"] and avoid slow-joiner flake.
        zmq = pytest.importorskip("zmq")
        pub_ep = "inproc://test-kv-replay-pub"
        replay_ep = "inproc://test-kv-replay-router"
        pub = ZmqEventPublisher(
            endpoint=pub_ep, replay_endpoint=replay_ep, buffer_steps=64
        )
        ctx = zmq.Context.instance()
        try:
            for i in range(3):
                pub.publish([BlockRemoved(block_hashes=[i], medium=MEDIUM_GPU)])
            _wait_sent(pub, 3)

            dealer = ctx.socket(zmq.DEALER)
            dealer.connect(replay_ep)
            dealer.send(b"\x00" * 8)  # start_seq = 0
            replayed_seqs: list[int] = []
            while len(replayed_seqs) < 3 and dealer.poll(timeout=_WAIT_MS):
                _, seq_bytes, payload = dealer.recv_multipart()
                replayed_seqs.append(int.from_bytes(seq_bytes, "big"))
                msgspec.msgpack.Decoder(EventBatch).decode(payload)
            dealer.close(linger=0)
            assert replayed_seqs == [0, 1, 2]
        finally:
            pub.shutdown()

    def test_replay_only_returns_from_start_seq(self):
        zmq = pytest.importorskip("zmq")
        pub_ep = "inproc://test-kv-replay-pub2"
        replay_ep = "inproc://test-kv-replay-router2"
        pub = ZmqEventPublisher(
            endpoint=pub_ep, replay_endpoint=replay_ep, buffer_steps=64
        )
        ctx = zmq.Context.instance()
        try:
            for i in range(4):
                pub.publish([BlockRemoved(block_hashes=[i], medium=MEDIUM_GPU)])
            _wait_sent(pub, 4)

            dealer = ctx.socket(zmq.DEALER)
            dealer.connect(replay_ep)
            dealer.send((2).to_bytes(8, "big"))  # start_seq = 2
            replayed_seqs: list[int] = []
            while len(replayed_seqs) < 2 and dealer.poll(timeout=_WAIT_MS):
                _, seq_bytes, _ = dealer.recv_multipart()
                replayed_seqs.append(int.from_bytes(seq_bytes, "big"))
            dealer.close(linger=0)
            assert replayed_seqs == [2, 3]
        finally:
            pub.shutdown()

    def test_replay_sends_terminal_frame(self):
        # After the matched batches, a REPLAY_DONE terminal frame carries the
        # [oldest, latest] window so the consumer knows replay is complete.
        zmq = pytest.importorskip("zmq")
        pub = ZmqEventPublisher(
            endpoint="inproc://term-pub",
            replay_endpoint="inproc://term-router",
            buffer_steps=64,
        )
        ctx = zmq.Context.instance()
        try:
            for i in range(3):
                pub.publish([BlockRemoved(block_hashes=[i], medium=MEDIUM_GPU)])
            _wait_sent(pub, 3)
            dealer = ctx.socket(zmq.DEALER)
            dealer.connect("inproc://term-router")
            dealer.send(b"\x00" * 8)
            data: list[int] = []
            window = None
            while dealer.poll(timeout=_WAIT_MS):
                _, seq_bytes, payload = dealer.recv_multipart()
                if seq_bytes == REPLAY_DONE:
                    window = msgspec.msgpack.decode(payload)
                    break
                data.append(int.from_bytes(seq_bytes, "big"))
            dealer.close(linger=0)
            assert data == [0, 1, 2]
            assert window == [0, 2]  # [oldest, latest]
        finally:
            pub.shutdown()

    def test_replay_zero_match_still_terminates(self):
        # A start_seq past the newest batch yields no data frames but still a
        # terminal frame, so the consumer never hangs waiting.
        zmq = pytest.importorskip("zmq")
        pub = ZmqEventPublisher(
            endpoint="inproc://term-pub2",
            replay_endpoint="inproc://term-router2",
            buffer_steps=64,
        )
        ctx = zmq.Context.instance()
        try:
            for i in range(2):
                pub.publish([BlockRemoved(block_hashes=[i], medium=MEDIUM_GPU)])
            _wait_sent(pub, 2)
            dealer = ctx.socket(zmq.DEALER)
            dealer.connect("inproc://term-router2")
            dealer.send((99).to_bytes(8, "big"))  # start_seq beyond latest
            data: list[int] = []
            got_terminal = False
            while dealer.poll(timeout=_WAIT_MS):
                _, seq_bytes, _ = dealer.recv_multipart()
                if seq_bytes == REPLAY_DONE:
                    got_terminal = True
                    break
                data.append(int.from_bytes(seq_bytes, "big"))
            dealer.close(linger=0)
            assert data == []
            assert got_terminal
        finally:
            pub.shutdown()

    def test_malformed_replay_request_is_rejected(self):
        # start_seq must be exactly 8 bytes: b"" would parse as 0 and trigger
        # a full replay, so short/long frames are dropped and only the
        # well-formed request that follows is answered.
        zmq = pytest.importorskip("zmq")
        pub = ZmqEventPublisher(
            endpoint="inproc://test-kv-replay-malformed-pub",
            replay_endpoint="inproc://test-kv-replay-malformed-router",
            buffer_steps=64,
        )
        ctx = zmq.Context.instance()
        try:
            for i in range(3):
                pub.publish([BlockRemoved(block_hashes=[i], medium=MEDIUM_GPU)])
            _wait_sent(pub, 3)
            dealer = ctx.socket(zmq.DEALER)
            dealer.connect("inproc://test-kv-replay-malformed-router")
            dealer.send(b"")  # empty start_seq
            dealer.send(b"\x00" * 3)  # too short
            dealer.send(b"\x00" * 9)  # too long
            dealer.send((1).to_bytes(8, "big"))  # the only valid one
            # The router answers in request order, so a reply to a malformed
            # request would arrive before the valid one's terminal frame.
            got: list[int] = []
            done = False
            while dealer.poll(timeout=_WAIT_MS):
                _, seq_bytes, _ = dealer.recv_multipart()
                if seq_bytes == REPLAY_DONE:
                    done = True
                    break
                got.append(int.from_bytes(seq_bytes, "big"))
            dealer.close(linger=0)
            assert got == [1, 2]
            assert done
            assert pub.stats["replayed"] == 2
        finally:
            pub.shutdown()

    def test_large_replay_is_chunked_and_complete(self):
        # A window several chunks long is delivered in order and finished with
        # REPLAY_DONE; the chunking is invisible to the consumer.
        zmq = pytest.importorskip("zmq")
        n = REPLAY_CHUNK * 3 + 5
        pub = ZmqEventPublisher(
            endpoint="inproc://test-kv-replay-chunk-pub",
            replay_endpoint="inproc://test-kv-replay-chunk-router",
            buffer_steps=n,
            replay_buffer_steps=n,
        )
        ctx = zmq.Context.instance()
        try:
            for i in range(n):
                pub.publish([BlockRemoved(block_hashes=[i], medium=MEDIUM_GPU)])
            _wait_sent(pub, n)
            dealer = ctx.socket(zmq.DEALER)
            dealer.connect("inproc://test-kv-replay-chunk-router")
            dealer.send((10).to_bytes(8, "big"))
            got: list[int] = []
            window = None
            while dealer.poll(timeout=_WAIT_MS):
                _, seq_bytes, payload = dealer.recv_multipart()
                if seq_bytes == REPLAY_DONE:
                    window = msgspec.msgpack.decode(payload)
                    break
                got.append(int.from_bytes(seq_bytes, "big"))
            dealer.close(linger=0)
            assert got == list(range(10, n))
            assert window == [0, n - 1]
            assert pub.stats["replayed"] == n - 10
        finally:
            pub.shutdown()

    def test_replay_yields_to_live_queue_between_chunks(self):
        # Drive the sender-loop pieces by hand: one _advance_replay call sends
        # exactly one chunk and leaves the request pending, which is the seam
        # where _run drains the live queue before the next chunk.
        zmq = pytest.importorskip("zmq")
        pub = ZmqEventPublisher(
            endpoint="inproc://test-kv-replay-yield-pub",
            replay_endpoint="inproc://test-kv-replay-yield-router",
            buffer_steps=64,
            replay_buffer_steps=64,
        )
        ctx = zmq.Context.instance()
        dealer = ctx.socket(zmq.DEALER)
        try:
            for i in range(20):
                pub.publish([BlockRemoved(block_hashes=[i], medium=MEDIUM_GPU)])
            _wait_sent(pub, 20)
            _stop_sender(pub)
            pub._replay_chunk = 7

            dealer.connect("inproc://test-kv-replay-yield-router")
            dealer.send(b"\x00" * 8)
            assert pub._replay.poll(timeout=_WAIT_MS)
            pub._accept_replay_request()
            assert pub._pending_replay is not None

            pub._advance_replay()
            assert pub.stats["replayed"] == 7
            assert pub._pending_replay[1] == 7  # resumes at seq 7
            pub._advance_replay()
            assert pub.stats["replayed"] == 14
            pub._advance_replay()  # 6 left, then the terminal frame
            assert pub.stats["replayed"] == 20
            assert pub._pending_replay is None

            got: list[int] = []
            done = False
            while dealer.poll(timeout=_WAIT_MS):
                _, seq_bytes, _ = dealer.recv_multipart()
                if seq_bytes == REPLAY_DONE:
                    done = True
                    break
                got.append(int.from_bytes(seq_bytes, "big"))
            assert got == list(range(20))
            assert done
        finally:
            dealer.close(linger=0)
            with contextlib.suppress(Exception):
                pub._socket.close(linger=0)
            with contextlib.suppress(Exception):
                pub._replay.close(linger=0)

    def test_slow_replay_client_does_not_stall_live_publishing(self):
        # A DEALER that requests a large window and never reads fills its pipe.
        # The replay must be abandoned (non-blocking send -> EAGAIN under
        # ROUTER_MANDATORY) and the sender thread must keep serving PUB.
        zmq = pytest.importorskip("zmq")
        pub_ep = "inproc://test-kv-replay-slow-pub"
        replay_ep = "inproc://test-kv-replay-slow-router"
        # An inproc pipe holds ROUTER SNDHWM + DEALER RCVHWM complete messages,
        # and libzmq snapshots the binder's HWM at bind time, so the publisher
        # side stays at its default (1000) and the dealer side is pinned to 1:
        # a replay of more than 1001 batches must hit the wall.
        n = 1200
        pub = ZmqEventPublisher(
            endpoint=pub_ep,
            replay_endpoint=replay_ep,
            buffer_steps=n,
            replay_buffer_steps=n,
        )
        ctx = zmq.Context.instance()
        dealer = ctx.socket(zmq.DEALER)
        dealer.set_hwm(1)
        try:
            for i in range(n):
                pub.publish([BlockRemoved(block_hashes=[i], medium=MEDIUM_GPU)])
            _wait_sent(pub, n)

            dealer.connect(replay_ep)
            dealer.send(b"\x00" * 8)  # start_seq = 0: replay everything, never read
            wait_until(
                lambda: pub.stats["replay_aborted"] > 0, "the replay to be abandoned"
            )
            assert pub.stats["replay_aborted"] == 1
            assert pub.stats["replayed"] < n
            assert pub._sender.is_alive()

            # Live publication keeps flowing after the abandoned replay.
            pub.publish([BlockRemoved(block_hashes=[n], medium=MEDIUM_GPU)])
            _wait_sent(pub, n + 1)
        finally:
            dealer.close(linger=0)
            pub.shutdown()

    def test_replay_buffer_steps_must_be_positive(self):
        pytest.importorskip("zmq")
        with pytest.raises(ValueError):
            ZmqEventPublisher(
                endpoint="inproc://rb-zero-pub",
                replay_endpoint="inproc://rb-zero-router",
                replay_buffer_steps=0,
            )

    def test_seq_never_equals_replay_done_sentinel(self):
        # The reserved terminal value (2**64-1) must never be produced as a
        # data seq, even when the raw counter lands exactly on it.
        pytest.importorskip("zmq")
        pub = ZmqEventPublisher(endpoint="inproc://sentinel-pub", buffer_steps=4)
        _stop_sender(pub)  # so we can inspect the queue
        try:
            reserved = int.from_bytes(REPLAY_DONE, "big")  # 2**64 - 1
            pub._seq_gen = iter([reserved, reserved + 1, 5])
            pub.publish([BlockRemoved(block_hashes=[1], medium=MEDIUM_GPU)])
            item = next(it for it in list(pub._queue.queue) if it is not None)
            assert item[0] != reserved
            assert item[0] == 0  # reserved % (2**64 - 1)
        finally:
            with contextlib.suppress(Exception):
                pub._socket.close(linger=0)

    def test_encode_failure_consumes_seq_number(self):
        # seq is assigned before encoding, so a batch lost to an encode error is
        # a visible gap like an overflow drop, not a silent renumbering.
        pytest.importorskip("zmq")
        pub = ZmqEventPublisher(endpoint="inproc://test-kv-seq-encode", buffer_steps=4)
        _stop_sender(pub)  # so we can inspect the queue

        class _BadEncoder:
            def encode(self, _):
                raise RuntimeError("boom")

        try:
            good_encoder = pub._encoder
            pub._encoder = _BadEncoder()
            pub.publish([BlockRemoved(block_hashes=[1], medium=MEDIUM_GPU)])
            pub.publish([BlockRemoved(block_hashes=[2], medium=MEDIUM_GPU)])
            pub._encoder = good_encoder
            pub.publish([BlockRemoved(block_hashes=[3], medium=MEDIUM_GPU)])
            assert pub.stats["encode_errors"] == 2
            item = next(it for it in list(pub._queue.queue) if it is not None)
            assert item[0] == 2  # seqs 0 and 1 were consumed by the failures
        finally:
            with contextlib.suppress(Exception):
                pub._socket.close(linger=0)

    def test_dropped_batches_consume_seq_numbers(self):
        # seq must be assigned at enqueue time so that a batch dropped on queue
        # overflow still consumes a sequence number -> the drop shows up as a
        # gap for subscribers (rather than silently vanishing).
        pytest.importorskip("zmq")
        pub = ZmqEventPublisher(endpoint="inproc://test-kv-seq-drop", buffer_steps=1)
        _stop_sender(pub)  # so the queue stays full
        try:
            for i in range(5):
                pub.publish([BlockRemoved(block_hashes=[i], medium=MEDIUM_GPU)])
            # buffer_steps=1 => 4 dropped, 1 remains; the survivor is the LAST
            # published batch (seq=4), proving seqs 0..3 were assigned to the
            # dropped batches and are now gaps.
            remaining = [it for it in list(pub._queue.queue) if it is not None]
            assert len(remaining) == 1
            item = remaining[0]
            assert (
                isinstance(item, tuple) and item[0] == 4
            ), f"expected (seq=4, payload); got {item!r}"
            assert pub.stats["dropped"] >= 4
        finally:
            with contextlib.suppress(Exception):
                pub._socket.close(linger=0)

    def test_publish_drops_oldest_on_overflow(self):
        # buffer_steps=1 + stopped sender => every publish past the first must
        # drop the oldest queued item and tick stats["dropped"].
        pytest.importorskip("zmq")
        pub = ZmqEventPublisher(endpoint="inproc://test-kv-events-drop", buffer_steps=1)
        _stop_sender(pub)  # so the queue stays at capacity
        try:
            for i in range(5):
                pub.publish([BlockRemoved(block_hashes=[i], medium=MEDIUM_GPU)])
            assert pub.stats["dropped"] >= 4
        finally:
            with contextlib.suppress(Exception):
                pub._socket.close(linger=0)

    def test_publish_counts_encode_errors_without_raising(self):
        pytest.importorskip("zmq")
        pub = ZmqEventPublisher(
            endpoint="inproc://test-kv-events-encode-error", buffer_steps=4
        )

        class _BadEncoder:
            def encode(self, _):
                raise RuntimeError("boom")

        pub._encoder = _BadEncoder()
        try:
            pub.publish([BlockRemoved(block_hashes=[1], medium=MEDIUM_GPU)])
            pub.publish([BlockRemoved(block_hashes=[2], medium=MEDIUM_GPU)])
            assert pub.stats["encode_errors"] == 2
            assert pub.stats["sent"] == 0
        finally:
            pub.shutdown()


# ── A subscriber written to vLLM's protocol ────────────────────────────────


def _wait_sent(pub, n: int) -> None:
    wait_until(lambda: pub.stats["sent"] >= n, f"the sender to send {n} batches")
    assert pub.stats["sent"] == n


def _stop_sender(pub) -> None:
    pub._queue.put_nowait(None)
    pub._sender.join(timeout=WAIT_S)
    assert not pub._sender.is_alive()


def _first_live_batch(sub, publish) -> list[bytes]:
    """Publish until the SUB receives a batch: a SUB misses whatever is
    published before its subscription reaches the PUB (ZMQ "slow joiner"),
    and nothing tells when it has."""
    frames: list[list[bytes]] = []

    def received() -> bool:
        publish()
        if sub.poll(timeout=_POLL_MS):
            frames.append(sub.recv_multipart())
        return bool(frames)

    wait_until(received, "the SUB to receive a batch")
    return frames[0]


def _vllm_replay(zmq, endpoint: str, start_seq: int) -> list[list[bytes]]:
    """Replay the way vLLM's subscribers ask for it: a DEALER sends an empty
    delimiter and the 8-byte start seq, then reads frames up to and including
    the one whose seq is REPLAY_DONE."""
    dealer = zmq.Context.instance().socket(zmq.DEALER)
    try:
        dealer.connect(endpoint)
        dealer.send_multipart([b"", start_seq.to_bytes(8, "big")])
        frames: list[list[bytes]] = []
        while dealer.poll(timeout=_WAIT_MS):
            frames.append(dealer.recv_multipart())
            if frames[-1][2:3] == [REPLAY_DONE]:
                break
        return frames
    finally:
        dealer.close(linger=0)


class TestVllmSubscriber:
    """SUB for the live stream, a DEALER for replay and schema-free msgpack for
    the payloads, against the publisher the scheduler builds."""

    @pytest.mark.parametrize("topic", ["", "kv-events"])
    def test_clear_first_then_vllm_replay_and_live_frames(self, topic):
        zmq = pytest.importorskip("zmq")
        import msgpack

        name = f"test-kv-vllm-sub-{topic or 'untopic'}"
        pub = make_publisher(
            enabled=True,
            publisher_kind="zmq",
            endpoint=f"inproc://{name}-pub",
            topic=topic,
            replay_endpoint=f"inproc://{name}-router",
            data_parallel_rank=1,
        )
        sub = zmq.Context.instance().socket(zmq.SUB)
        try:
            pub.publish([BlockRemoved(block_hashes=[5], medium=MEDIUM_GPU)])
            _wait_sent(pub, 2)

            *data, end = _vllm_replay(zmq, pub.replay_endpoint, 0)
            assert [len(frame) for frame in data] == [4, 4]
            assert all(frame[:2] == [b"", topic.encode()] for frame in data)
            assert [int.from_bytes(frame[2], "big") for frame in data] == [0, 1]
            assert msgpack.unpackb(data[0][3])[1:] == [
                [{"type": "AllBlocksCleared"}],
                1,
            ]
            assert len(end) == 4 and end[:3] == [b"", b"", REPLAY_DONE]
            assert msgpack.unpackb(end[3]) == [0, 1]

            sub.setsockopt(zmq.SUBSCRIBE, topic.encode())
            sub.connect(pub.endpoint)
            event = BlockRemoved(block_hashes=[6], medium=MEDIUM_GPU)
            live = _first_live_batch(sub, lambda: pub.publish([event]))
            assert len(live) == 3 and live[0] == topic.encode()
            assert int.from_bytes(live[1], "big") >= 2
            assert msgpack.unpackb(live[2])[1] == [
                {"type": "BlockRemoved", "block_hashes": [6], "medium": "GPU"}
            ]
        finally:
            sub.close(linger=0)
            pub.shutdown()

    def test_payload_is_vllm_encoding_with_defaults_left_out(self):
        zmq = pytest.importorskip("zmq")
        import msgpack

        pub = make_publisher(
            enabled=True,
            publisher_kind="zmq",
            endpoint="inproc://test-kv-vllm-enc-pub",
            replay_endpoint="inproc://test-kv-vllm-enc-router",
        )
        try:
            pub.publish(
                [
                    BlockStored(
                        block_hashes=[1, 2],
                        parent_block_hash=None,
                        token_ids=list(range(8)),
                        block_size=4,
                        lora_id=None,
                        medium=MEDIUM_GPU,
                        lora_name=None,
                    ),
                    BlockRemoved(block_hashes=[2], medium=MEDIUM_GPU),
                    AllBlocksCleared(),
                ]
            )
            _wait_sent(pub, 2)
            (_, _, _, payload), _ = _vllm_replay(zmq, pub.replay_endpoint, 1)
            # The batch is positional, so it keeps the unset rank; an event
            # leaves its defaults out, but not the keys vLLM's decoder requires.
            ts, events, rank = msgpack.unpackb(payload)
            assert isinstance(ts, float) and rank is None
            assert events == [
                {
                    "type": "BlockStored",
                    "block_hashes": [1, 2],
                    "parent_block_hash": None,
                    "token_ids": list(range(8)),
                    "block_size": 4,
                    "lora_id": None,
                    "medium": "GPU",
                    "lora_name": None,
                },
                {"type": "BlockRemoved", "block_hashes": [2], "medium": "GPU"},
                {"type": "AllBlocksCleared"},
            ]
        finally:
            pub.shutdown()
