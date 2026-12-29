# SPDX-License-Identifier: MIT
"""Scheduler regression tests for fresh physical pages of V4.1 FP4 indexers."""

from types import SimpleNamespace

import pytest
from conftest import MockConfig

from atom.model_engine.block_manager import BlockManager, _index_page_order


def test_aligned_octets_keep_fragments():
    pages = [99, 20, 18, 76, 21, 22, 23, 16, 17, 19, 42]
    assert _index_page_order(pages) == [16, 18, 20, 22, 17, 19, 21, 23, 99, 76, 42]
    assert _index_page_order(pages[:6]) == pages[:6]


@pytest.mark.parametrize("prefix", [0, 1, 3, 4, 7])
def test_fresh_only(monkeypatch, seq_factory, prefix):
    cfg = MockConfig(
        num_kvcache_blocks=96,
        kv_cache_block_size=128,
        enable_prefix_caching=True,
        index_cache_dtype="fp4",
        index_cache_layout="natural",
    )
    cfg.hf_config = SimpleNamespace(model_type="deepseek_v41_text")
    tokens = list(range(128 * 32 + 9))

    def scenario(enabled):
        monkeypatch.setenv("ATOM_GFX1250_IX_IOD", str(int(enabled)))
        bm = BlockManager(cfg)
        assert bm._index_iod is enabled
        # Seed the same prefix in both scenarios, as with a cache hit.
        bm._index_iod = False
        first = seq_factory(tokens[: 128 * prefix + 1])
        bm.allocate(first, 0)
        bm.hash_blocks(first, len(first))
        before = list(first.block_table)
        bm._index_iod = enabled
        seq = seq_factory(tokens)
        bm.allocate(seq, prefix)
        table = list(seq.block_table)
        assert table[:prefix] == before[:prefix]
        assert list(first.block_table) == before
        assert not set(table[prefix:]).intersection(before)
        assert len(set(table)) == len(table)
        bm.deallocate(seq)
        assert list(first.block_table) == before
        bm.deallocate(first)
        return table

    plain = scenario(False)
    paired = scenario(True)
    start = (prefix + 3) // 4 * 4
    assert paired == plain[:start] + _index_page_order(plain[start:])
    assert paired != plain
