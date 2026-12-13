# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""ATOM_KV_FRESH_BLOCKS_ASCENDING: an admission's fresh blocks in ascending id
order, and what that does to a P/D push's copy segments."""

import numpy as np
import pytest
from conftest import MockConfig

from atom.kv_transfer.disaggregation.sharded_transfer import coalesce_contiguous
from atom.model_engine.block_manager import BlockManager

BS = 4


def _manager(monkeypatch, ascending, num_blocks=16):
    if ascending is None:
        monkeypatch.delenv("ATOM_KV_FRESH_BLOCKS_ASCENDING", raising=False)
    else:
        monkeypatch.setenv("ATOM_KV_FRESH_BLOCKS_ASCENDING", "1" if ascending else "0")
    cfg = MockConfig(
        num_kvcache_blocks=num_blocks,
        kv_cache_block_size=BS,
        enable_prefix_caching=True,
    )
    return BlockManager(cfg)


def _admit(bm, seq_factory, tokens):
    seq = seq_factory(tokens)
    bm.allocate(seq, bm.can_allocate(seq))
    bm.hash_blocks(seq, seq.num_tokens - seq.num_cached_tokens)
    return seq


_prompts = iter(range(10_000, 10**9, 10_000))


def _churned(bm, seq_factory, blocks):
    """Fill the pool's cached queue with one finished request's blocks (a
    prompt no other request shares): `deallocate` frees them tail first, so
    they wait there in descending ids."""
    base = next(_prompts)
    first = _admit(bm, seq_factory, list(range(base, base + blocks * BS)))
    taken = list(first.block_table)
    bm.deallocate(first)
    return taken


def _segments(src, dst):
    """Copy segments of a push for one region: pairs in destination order, runs
    contiguous on both ends merged (`fabric.unit_batch`'s rule)."""
    src = np.asarray(src, dtype=np.int64)
    dst = np.asarray(dst, dtype=np.int64)
    order = np.argsort(dst, kind="stable")
    s, _, _ = coalesce_contiguous(src[order], dst[order], np.ones_like(src))
    return len(s)


class TestDefaultKeepsPopOrder:
    @pytest.mark.parametrize("ascending", [None, False])
    def test_fresh_blocks_in_pop_order(self, monkeypatch, seq_factory, ascending):
        bm = _manager(monkeypatch, ascending)
        assert not bm.fresh_blocks_ascending
        taken = _churned(bm, seq_factory, 16)
        seq = _admit(bm, seq_factory, list(range(2000, 2000 + 16 * BS)))
        # The cached queue's order: the freed table, tail first.
        assert list(seq.block_table) == list(reversed(taken))


class TestAscending:
    def test_fresh_blocks_sorted(self, monkeypatch, seq_factory):
        bm = _manager(monkeypatch, True)
        assert bm.fresh_blocks_ascending
        taken = _churned(bm, seq_factory, 16)
        seq = _admit(bm, seq_factory, list(range(2000, 2000 + 16 * BS)))
        assert list(seq.block_table) == sorted(taken)

    def test_same_blocks_and_evictions_as_default(self, monkeypatch, seq_factory):
        """Only the table order differs: the pool hands out, and evicts, the
        same blocks."""
        tables, evicted, free = [], [], []
        for ascending in (False, True):
            bm = _manager(monkeypatch, ascending, num_blocks=24)
            _churned(bm, seq_factory, 10)
            _churned(bm, seq_factory, 10)
            seq = _admit(bm, seq_factory, list(range(5000, 5000 + 14 * BS)))
            tables.append(list(seq.block_table))
            evicted.append(bm.kv.blocks_evicted)
            free.append(bm.kv.num_free)
        assert sorted(tables[0]) == tables[1]
        assert tables[0] != tables[1]
        assert evicted[0] == evicted[1] > 0
        assert free[0] == free[1]

    def test_prefix_hit_stays_ahead_of_the_fresh_tail(self, monkeypatch, seq_factory):
        bm = _manager(monkeypatch, True, num_blocks=24)
        prompt = list(range(1, 1 + 6 * BS))
        first = _admit(bm, seq_factory, prompt)
        hit = list(first.block_table)
        bm.deallocate(first)
        _churned(bm, seq_factory, 10)
        # The same six blocks, then ten fresh ones.
        seq = _admit(bm, seq_factory, prompt + list(range(500, 500 + 10 * BS)))
        assert seq.num_cached_tokens == 6 * BS
        assert list(seq.block_table[:6]) == hit
        tail = list(seq.block_table[6:])
        assert tail == sorted(tail) and len(tail) == 10

    def test_a_failed_admission_still_tables_what_it_took(
        self, monkeypatch, seq_factory
    ):
        bm = _manager(monkeypatch, True)
        _churned(bm, seq_factory, 16)
        real, calls = bm._fresh_block, []

        def fail_third():
            if len(calls) == 2:
                raise AssertionError("No PAGE unit available for a fresh KV block")
            calls.append(real())
            return calls[-1]

        monkeypatch.setattr(bm, "_fresh_block", fail_third)
        seq = seq_factory(list(range(2000, 2000 + 8 * BS)))
        with pytest.raises(AssertionError):
            bm.allocate(seq, bm.can_allocate(seq))
        assert list(seq.block_table) == sorted(calls)
        free = bm.kv.num_free
        bm.deallocate(seq)
        assert bm.kv.num_free == free + 2

    def test_table_version_survives(self, monkeypatch, seq_factory):
        """Appending keeps the table's delta-encoding version (`BlockTable`):
        the fresh tail is sorted before it goes in, not rewritten in place."""
        bm = _manager(monkeypatch, True)
        _churned(bm, seq_factory, 16)
        seq = seq_factory(list(range(2000, 2000 + 16 * BS)))
        version = seq.block_table.version
        bm.allocate(seq, bm.can_allocate(seq))
        assert seq.block_table.version == version

    def test_one_fresh_block_is_untouched(self, monkeypatch, seq_factory):
        bm = _manager(monkeypatch, True)
        seq = _admit(bm, seq_factory, [1, 2, 3])
        assert len(seq.block_table) == 1


class TestPushSegments:
    """A P/D push pairs the prefill's table with the decode's by position.
    An end with vacant blocks hands a request an ascending run (lowest id
    first); an end whose pool is full of freed requests hands it a descending
    one (`deallocate` frees tail first). One of each leaves no pair contiguous
    on both ends: one copy segment per block and per PAGE region."""

    @pytest.mark.parametrize("prefill_churned", [False, True])
    @pytest.mark.parametrize(
        "p_ascending, d_ascending", [(False, False), (True, False), (False, True)]
    )
    def test_one_ascending_one_descending_end_today(
        self, monkeypatch, seq_factory, prefill_churned, p_ascending, d_ascending
    ):
        prefill = _manager(monkeypatch, p_ascending)
        decode = _manager(monkeypatch, d_ascending)
        _churned(prefill if prefill_churned else decode, seq_factory, 16)
        tokens = list(range(3000, 3000 + 12 * BS))
        src = _admit(prefill, seq_factory, tokens).block_table
        dst = _admit(decode, seq_factory, tokens).block_table
        # Only the churned end's flag can fix it, and alone it is not enough
        # in general (the other test below); here the fresh end is ascending.
        fixed = p_ascending if prefill_churned else d_ascending
        assert _segments(src, dst) == (1 if fixed else 12)

    @pytest.mark.parametrize("prefill_churned", [False, True])
    def test_ascending_on_both_ends_is_one_segment(
        self, monkeypatch, seq_factory, prefill_churned
    ):
        prefill = _manager(monkeypatch, True)
        decode = _manager(monkeypatch, True)
        _churned(prefill if prefill_churned else decode, seq_factory, 16)
        tokens = list(range(3000, 3000 + 12 * BS))
        src = _admit(prefill, seq_factory, tokens).block_table
        dst = _admit(decode, seq_factory, tokens).block_table
        assert _segments(src, dst) == 1

    def test_mixed_runs_need_both_ends(self, monkeypatch, seq_factory):
        """An end whose pool has a few vacant blocks left and a freed request
        behind them hands out an ascending run, then a descending one. With
        only the other end sorted the push still breaks at every block of the
        descending part; with both, one segment."""
        segments = {}
        for p_asc, d_asc in ((False, False), (False, True), (True, True)):
            prefill = _manager(monkeypatch, p_asc)
            decode = _manager(monkeypatch, d_asc)
            _churned(prefill, seq_factory, 10)  # 6 vacant, then 10 descending
            _churned(decode, seq_factory, 16)
            tokens = list(range(3000, 3000 + 14 * BS))
            src = _admit(prefill, seq_factory, tokens).block_table
            dst = _admit(decode, seq_factory, tokens).block_table
            segments[p_asc, d_asc] = _segments(src, dst)
        assert segments[False, False] > 6
        assert segments[False, True] > 6
        # The vacant ids (10..15) and the freed ones taken (9..2) sort into
        # one run.
        assert segments[True, True] == 1

    def test_descending_on_both_ends_merges_after_the_destination_sort(
        self, monkeypatch, seq_factory
    ):
        """Why one end alone does not help: the push sorts pairs by
        destination, so two descending runs line up, while one ascending
        against one descending never does."""
        assert _segments([9, 8, 7, 6], [5, 4, 3, 2]) == 1
        assert _segments([6, 7, 8, 9], [5, 4, 3, 2]) == 4
