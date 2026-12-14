# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""`BlockManager.allocate` puts an admission's fresh blocks in ascending id
order (`_append_fresh_blocks`), and what that does to a P/D transfer's
segments.

The pool hands out vacant blocks lowest id first and cached ones in release
order, and `deallocate` releases a table tail first, so a recycled request's
blocks come back descending. A transfer merges only pairs of blocks whose ids
step by one on both ends; one end ascending where the other descends moves one
segment per block.
"""

import ast
import itertools
import random
from pathlib import Path

import numpy as np
import pytest
from conftest import MockConfig

from atom.kv_transfer.disaggregation.sharded_transfer import coalesce_contiguous
from atom.model_engine.block_manager import BlockManager

BS = 4
CONNECTOR = (
    Path(__file__).resolve().parents[1]
    / "atom/kv_transfer/disaggregation/moriio/moriio_connector.py"
)


def _manager(num_blocks=16):
    return BlockManager(
        MockConfig(
            num_kvcache_blocks=num_blocks,
            kv_cache_block_size=BS,
            enable_prefix_caching=True,
        )
    )


def _pool_order(monkeypatch, bm):
    """`bm` tables its fresh blocks in the order the pool hands them out, one
    append each: what `allocate` did before."""

    def append_in_pool_order(block_table, count):
        for _ in range(count):
            block_table.append(bm._fresh_block())

    monkeypatch.setattr(bm, "_append_fresh_blocks", append_in_pool_order)
    return bm


def _record_pops(monkeypatch, bm):
    popped = []
    pop = bm.kv.pop

    def recording_pop():
        popped.append(pop())
        return popped[-1]

    monkeypatch.setattr(bm.kv, "pop", recording_pop)
    return popped


def _admit(bm, seq_factory, tokens):
    seq = seq_factory(tokens)
    hit = bm.can_allocate(seq)
    assert hit >= 0
    bm.allocate(seq, hit)
    bm.hash_blocks(seq, seq.num_tokens - seq.num_cached_tokens)
    return seq


_prompts = itertools.count(10_000, 10_000)


def _recycle(bm, seq_factory, blocks):
    """Run one request no other shares through `bm` and release it: its blocks
    wait in the pool's cached queue, tail first."""
    base = next(_prompts)
    seq = _admit(bm, seq_factory, list(range(base, base + blocks * BS)))
    taken = list(seq.block_table)
    bm.deallocate(seq)
    return taken


class TestFreshBlocksAscend:
    def test_recycled_blocks_go_in_ascending(self, monkeypatch, seq_factory):
        bm = _manager()
        taken = _recycle(bm, seq_factory, 16)
        popped = _record_pops(monkeypatch, bm)
        seq = _admit(bm, seq_factory, list(range(2000, 2000 + 16 * BS)))
        # The pool hands them out tail first; the table holds them ascending.
        assert popped == list(reversed(taken))
        assert list(seq.block_table) == sorted(taken)

    def test_pool_hands_out_and_evicts_the_same_blocks(self, monkeypatch, seq_factory):
        seen = []
        for ordered in (False, True):
            bm = _manager(num_blocks=24)
            if not ordered:
                _pool_order(monkeypatch, bm)
            _recycle(bm, seq_factory, 10)
            _recycle(bm, seq_factory, 10)
            popped = _record_pops(monkeypatch, bm)
            seq = _admit(bm, seq_factory, list(range(5000, 5000 + 14 * BS)))
            seen.append(
                (
                    popped,
                    list(seq.block_table),
                    bm.kv.blocks_evicted,
                    bm.kv.num_free,
                )
            )
        (pops0, table0, evicted0, free0), (pops1, table1, evicted1, free1) = seen
        assert pops0 == pops1
        assert table0 == pops0 and table1 == sorted(pops0) != table0
        assert evicted0 == evicted1 > 0
        assert free0 == free1

    def test_prefix_hit_stays_ahead_of_the_fresh_tail(self, seq_factory):
        bm = _manager(num_blocks=24)
        prompt = list(range(1, 1 + 6 * BS))
        first = _admit(bm, seq_factory, prompt)
        hit = list(first.block_table)
        bm.deallocate(first)
        _recycle(bm, seq_factory, 10)
        seq = _admit(bm, seq_factory, prompt + list(range(500, 500 + 10 * BS)))
        assert seq.num_cached_tokens == 6 * BS
        assert list(seq.block_table[:6]) == hit
        tail = list(seq.block_table[6:])
        assert len(tail) == 10 and tail == sorted(tail)

    def test_a_failed_admission_still_tables_what_it_took(
        self, monkeypatch, seq_factory
    ):
        bm = _manager()
        _recycle(bm, seq_factory, 16)
        fresh_block, taken = bm._fresh_block, []

        def fail_third():
            if len(taken) == 2:
                raise AssertionError("No PAGE unit available for a fresh KV block")
            taken.append(fresh_block())
            return taken[-1]

        monkeypatch.setattr(bm, "_fresh_block", fail_third)
        seq = seq_factory(list(range(2000, 2000 + 8 * BS)))
        with pytest.raises(AssertionError):
            bm.allocate(seq, bm.can_allocate(seq))
        assert list(seq.block_table) == sorted(taken)
        free = bm.kv.num_free
        bm.deallocate(seq)
        assert bm.kv.num_free == free + 2

    def test_the_table_keeps_its_version(self, seq_factory):
        """The fresh tail is sorted before it goes in, then appended: the
        table's delta-encoding version (`BlockTable`) survives."""
        bm = _manager()
        _recycle(bm, seq_factory, 16)
        seq = seq_factory(list(range(2000, 2000 + 16 * BS)))
        version = seq.block_table.version
        bm.allocate(seq, bm.can_allocate(seq))
        assert seq.block_table.version == version

    def test_cache_behaves_alike_over_a_churned_workload(
        self, monkeypatch, seq_factory
    ):
        """Shared prefixes, one-off prompts and releases in mixed order: every
        admission hits as much, evicts as much and leaves the same content
        indexed whichever way the fresh blocks sit in its table. Only the ids
        holding that content differ."""

        def run(ordered):
            bm = _manager(num_blocks=24)
            if not ordered:
                _pool_order(monkeypatch, bm)
            rng = random.Random(0)
            unique = itertools.count(100_000)
            prefixes = [
                list(range(1000 * k, 1000 * k + n * BS))
                for k, n in ((1, 3), (2, 5), (3, 4))
            ]
            live, trace, tables = [], [], []
            for _ in range(300):
                prefix = rng.choice([*prefixes, []])
                tail = rng.randint(1, 6) * BS - rng.randint(0, BS - 1)
                seq = seq_factory(prefix + [next(unique) for _ in range(tail)])
                while (hit := bm.can_allocate(seq)) < 0:
                    assert live
                    bm.deallocate(live.pop(rng.randrange(len(live))))
                bm.allocate(seq, hit)
                bm.hash_blocks(seq, seq.num_tokens - seq.num_cached_tokens)
                live.append(seq)
                if len(live) > 3:
                    # Any but the newest: releases come in mixed order.
                    bm.deallocate(live.pop(rng.randrange(len(live) - 1)))
                trace.append(
                    (
                        seq.num_cached_tokens,
                        bm.kv.blocks_evicted,
                        bm.kv.num_free,
                        frozenset(bm.kv._hash_to_block_id),
                    )
                )
                tables.append(list(seq.block_table))
            return trace, tables

        pool_trace, pool_tables = run(ordered=False)
        trace, tables = run(ordered=True)
        assert trace == pool_trace
        assert sum(a != b for a, b in zip(tables, pool_tables)) > 0
        assert sum(hits for hits, *_ in trace) > 0


def _moriio_merge():
    """MoRIIO's `merge_contiguous_blocks`, taken from the connector's source
    (pure numpy; the module itself needs MoRI)."""
    tree = ast.parse(CONNECTOR.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "merge_contiguous_blocks":
            node.decorator_list = []
            node.args.args = [a for a in node.args.args if a.arg != "self"]
            scope = {"np": np}
            code = compile(ast.Module([node], []), str(CONNECTOR), "exec")
            exec(code, scope)  # noqa: S102
            return scope["merge_contiguous_blocks"]
    raise AssertionError("merge_contiguous_blocks not found")


def _segments(src, dst):
    """Segments of one PAGE region's transfer, by each connector's rule:
    MoRIIO merges after sorting the pairs by source, Mooncake in table order."""
    unit = 1024
    sizes = [unit] * len(src)
    moriio = len(
        _moriio_merge()([s * unit for s in src], [d * unit for d in dst], sizes)[0]
    )
    s, d = np.asarray(src, dtype=np.int64), np.asarray(dst, dtype=np.int64)
    mooncake = len(coalesce_contiguous(s, d, np.ones_like(s))[0])
    return moriio, mooncake


class TestTransferSegments:
    """A producer and a consumer admit the same prompt and the producer's
    table is paired with the consumer's by position."""

    @staticmethod
    def _tables(monkeypatch, seq_factory, ordered, recycle_p, recycle_d, blocks=12):
        prefill, decode = _manager(), _manager()
        if not ordered:
            _pool_order(monkeypatch, prefill)
            _pool_order(monkeypatch, decode)
        if recycle_p:
            _recycle(prefill, seq_factory, recycle_p)
        if recycle_d:
            _recycle(decode, seq_factory, recycle_d)
        tokens = list(range(3000, 3000 + blocks * BS))
        src = list(_admit(prefill, seq_factory, tokens).block_table)
        dst = list(_admit(decode, seq_factory, tokens).block_table)
        return src, dst

    @pytest.mark.parametrize("recycled_end", ["prefill", "decode"])
    def test_one_recycled_end_moves_a_segment_per_block_in_pool_order(
        self, monkeypatch, seq_factory, recycled_end
    ):
        """One end takes vacant blocks (ascending), the other a released
        request's (descending): nothing merges in pool order."""
        recycle = (16, 0) if recycled_end == "prefill" else (0, 16)
        src, dst = self._tables(monkeypatch, seq_factory, False, *recycle)
        assert _segments(src, dst) == (12, 12)
        src, dst = self._tables(monkeypatch, seq_factory, True, *recycle)
        assert _segments(src, dst) == (1, 1)

    def test_both_recycled_ends_merge_only_after_moriio_sorts(
        self, monkeypatch, seq_factory
    ):
        """Both ends descending line up once MoRIIO sorts the pairs by source,
        never in Mooncake's table order; ascending, both merge."""
        src, dst = self._tables(monkeypatch, seq_factory, False, 16, 16)
        assert _segments(src, dst) == (1, 12)
        src, dst = self._tables(monkeypatch, seq_factory, True, 16, 16)
        assert _segments(src, dst) == (1, 1)

    def test_vacant_then_recycled_blocks(self, monkeypatch, seq_factory):
        """A producer with 6 vacant blocks left and a released request behind
        them takes an ascending run, then a descending one."""
        src, dst = self._tables(monkeypatch, seq_factory, False, 10, 16, blocks=14)
        moriio, mooncake = _segments(src, dst)
        assert moriio > 6 and mooncake > 6
        src, dst = self._tables(monkeypatch, seq_factory, True, 10, 16, blocks=14)
        # The vacant ids and the released ones taken sort into one run.
        assert _segments(src, dst) == (1, 1)
