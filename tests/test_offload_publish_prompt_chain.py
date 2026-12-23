# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""ATOM_OFFLOAD_PUBLISH_PROMPT_CHAIN: a loaded prefix is published with the
prompt's hash chain instead of rehashing each block; the index it builds must
be exactly the one the rehashing path builds."""

import pytest
from conftest import MockConfig

from atom.model_engine.block_manager import BlockManager

N_TOK = 4096
BLOCK = 16


def _tokens(n_tok=N_TOK):
    return [(i * 7919) % 50021 for i in range(n_tok)]


def _manager(monkeypatch, flag, n_tok=N_TOK):
    monkeypatch.setenv("ATOM_OFFLOAD_PUBLISH_PROMPT_CHAIN", flag)
    cfg = MockConfig(
        num_kvcache_blocks=n_tok // BLOCK + 8,
        kv_cache_block_size=BLOCK,
        enable_prefix_caching=True,
    )
    bm = BlockManager(cfg)
    assert bm.prompt_chain_publish is (flag == "1")
    return bm


def _published(monkeypatch, seq_factory, flag, start, end, prime=True):
    """Publish ``[start, end)`` of a fresh prompt as a landed load; returns
    the tokens published, the block hashes and the manager."""
    bm = _manager(monkeypatch, flag)
    s = seq_factory(_tokens())
    bm.allocate(s)
    if prime:
        # The chain the admission walk builds (or the frontend ships).
        bm.prefix_hash_chain(s, [], N_TOK // BLOCK)
        assert len(bm._prompt_hashes(s)) == N_TOK // BLOCK
    if start:
        # The blocks before the load are hashed already (an HBM hit).
        assert bm.publish_loaded_prefix(s, start_token=0, end_token=start) == start
    n = bm.publish_loaded_prefix(s, start_token=start, end_token=end)
    return n, [bm.kv.block(b).hash for b in s.block_table], bm


@pytest.mark.parametrize("start,end", [(0, 4096), (512, 4096), (512, 1000), (0, 16)])
def test_same_index_with_and_without_the_chain(monkeypatch, seq_factory, start, end):
    n_off, hashes_off, bm_off = _published(monkeypatch, seq_factory, "0", start, end)
    n_on, hashes_on, bm_on = _published(monkeypatch, seq_factory, "1", start, end)
    assert n_off == n_on and hashes_off == hashes_on
    for h in hashes_on:
        if h != -1:
            assert bm_on.kv.lookup(h) == bm_off.kv.lookup(h)


def test_without_a_prompt_chain_it_rehashes(monkeypatch, seq_factory):
    expected = _published(monkeypatch, seq_factory, "0", 0, 4096)[:2]
    got = _published(monkeypatch, seq_factory, "1", 0, 4096, prime=False)[:2]
    assert got == expected


def test_a_chain_from_another_parent_is_not_used(monkeypatch, seq_factory):
    expected = _published(monkeypatch, seq_factory, "0", 512, 4096)[1]
    bm = _manager(monkeypatch, "1")
    s = seq_factory(_tokens())
    bm.allocate(s)
    bm.prefix_hash_chain(s, [], N_TOK // BLOCK)
    chain = bm._prompt_hashes(s)
    bm.publish_loaded_prefix(s, start_token=0, end_token=512)
    # A chain that does not continue from the published parent.
    chain[512 // BLOCK - 1] ^= 1
    bm.publish_loaded_prefix(s, start_token=512, end_token=4096)
    assert [bm.kv.block(b).hash for b in s.block_table] == expected


def test_the_flag_is_off_by_default(monkeypatch):
    monkeypatch.delenv("ATOM_OFFLOAD_PUBLISH_PROMPT_CHAIN", raising=False)
    from atom.utils import envs

    assert envs.ATOM_OFFLOAD_PUBLISH_PROMPT_CHAIN is False


def test_the_chain_is_what_it_reads(monkeypatch, seq_factory):
    """With the flag on and a full chain, no block is rehashed."""
    from atom.model_engine import block_manager as bm_mod

    calls = []
    orig = bm_mod.BlockManager.compute_hash.__func__

    def counted(cls, token_ids, prefix=-1):
        calls.append(1)
        return orig(cls, token_ids, prefix)

    monkeypatch.setattr(bm_mod.BlockManager, "compute_hash", classmethod(counted))
    bm = _manager(monkeypatch, "1")
    s = seq_factory(_tokens())
    bm.allocate(s)
    bm.prefix_hash_chain(s, [], N_TOK // BLOCK)
    assert len(calls) >= N_TOK // BLOCK  # the chain itself
    calls.clear()
    assert bm.publish_loaded_prefix(s, start_token=0, end_token=4096) == 4096
    assert calls == []
