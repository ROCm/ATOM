# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The order a UMBP lookup names its keys, on CPU.

The standalone server refreshes the LRU place of every key a lookup finds, in
the order the lookup names them (``BatchContains`` touches what it found). A
lookup asked rank by rank from chunk 0 left a prompt's head its coldest object,
so the server evicted prefixes from their heads -- after which nothing past
the evicted chunk was reachable -- and rank 0's objects before the others'.
The lookup names the highest chunk first and one chunk's ranks side by side.
"""

from __future__ import annotations

import array
from types import SimpleNamespace

import pytest
from kv_store_test_support import engine_config, install_fake_aiter
from test_umbp_store_offload import ADDRESS, FakeServer

from atom.kv_transfer.offload.kv_store import keys
from atom.kv_transfer.offload.umbp_store import client as umbp_client
from atom.kv_transfer.offload.umbp_store.config import store_namespace
from atom.kv_transfer.offload.umbp_store.scheduler import make_umbp_store_scheduler

BLOCK = 4
PP = 2


@pytest.fixture(autouse=True)
def _aiter(monkeypatch):
    install_fake_aiter(monkeypatch)


@pytest.fixture
def server(monkeypatch):
    server = FakeServer()
    monkeypatch.setattr(umbp_client, "_new_umbp_client", server.connect)
    return server


def _config():
    return engine_config(
        "umbp_store",
        {
            "umbp_store.address": ADDRESS,
            "umbp_store.chunk_tokens": BLOCK,
            "umbp_store.save_policy": "eager",
            "umbp_store.lookup_threads": 0,
        },
        pp=PP,
    )


def _prompt(n_chunks):
    return SimpleNamespace(
        id=7,
        token_ids=array.array("i", range(n_chunks * BLOCK + 1)),
        num_prompt_tokens=n_chunks * BLOCK + 1,
        num_cached_tokens=0,
        cache_seed=-1,
    )


def _keys(config, seq, chunks):
    hashes = keys.chunk_hash_chain(list(seq.token_ids), BLOCK)
    namespace = store_namespace(config, BLOCK)
    return {
        (chunk, rank): keys.chunk_keys(namespace, rank, PP, hashes, chunk, chunk + 1)[0]
        for chunk in chunks
        for rank in range(PP)
    }


def test_a_lookup_names_the_prompts_tail_first_and_a_chunks_ranks_together(server):
    config = _config()
    sched = make_umbp_store_scheduler(config)
    seq = _prompt(3)
    names = _keys(config, seq, range(3))
    server.at().update(dict.fromkeys(names.values(), b""))
    try:
        assert sched._tier_lookup(seq, "7") == 3 * BLOCK
        [fake] = server.clients
        [asked] = [call[1] for call in fake.calls if call[0] == "exists"]
        assert asked == [names[(c, r)] for c in (2, 1, 0) for r in range(PP)]
        # Chunk 0 is refreshed last: the server evicts the prompt's tail first.
        assert asked[-PP:] == [names[(0, r)] for r in range(PP)]
    finally:
        sched.close()


def test_a_chunk_one_rank_lost_still_ends_the_hit_on_every_rank(server):
    config = _config()
    sched = make_umbp_store_scheduler(config)
    seq = _prompt(3)
    names = _keys(config, seq, range(3))
    server.at().update(dict.fromkeys(names.values(), b""))
    del server.at()[names[(1, 1)]]
    try:
        assert sched._tier_lookup(seq, "7") == 1 * BLOCK
        lookup = sched._lookup_client
        # Rank 0 holds all three chunks, rank 1 one: two stranded objects.
        assert (lookup.uneven_lookups, lookup.stranded_objects) == (1, 2)
    finally:
        sched.close()
