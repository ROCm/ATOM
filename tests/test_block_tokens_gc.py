# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""A turned-over KV block pool leaves nothing for the cyclic GC to walk.

The engine freezes its startup heap (`gc.freeze()`), so a gen-2 collection
only walks objects born since. The pool republishes blocks for as long as the
server runs, and each publish used to store a fresh `array("i")` slice in the
block: a GC-tracked object, one per block once the pool has turned over (944K
per rank on a c2048 decode), and a gen-2 pass that grew with uptime to
~180 ms of stop-the-world. `Block.token_bytes` is `bytes`, which the collector
does not track, so the census after any number of turnovers is what it was
after the freeze.

Each census test has a control that keeps the old array slices alive the same
way, so a census that could not see the growth would fail rather than pass.
"""

import array
import gc

import pytest
from conftest import MockConfig

from atom.model_engine.block_manager import BlockManager
from atom.model_engine.block_pool import BlockPool
from atom.model_engine.kv_block import Block, pack_tokens
from atom.model_engine.prefix_hash import block_hash

BLOCK = 4


def _tracked() -> int:
    """Objects a gen-2 pass would walk: everything tracked and not frozen."""
    gc.collect()
    return len(gc.get_objects())


@pytest.fixture
def frozen_heap():
    """The engine's startup state: what exists now is frozen, as
    `gc.freeze()` after warmup leaves it. Unfrozen again afterwards so the
    rest of the session collects as before."""
    gc.collect()
    gc.freeze()
    try:
        yield
    finally:
        gc.unfreeze()


def test_a_block_holds_untracked_bytes():
    block = Block(0)
    tokens = array.array("i", [1, 2, 3, 129279, -1])
    block.update(7, tokens)
    assert type(block.token_bytes) is bytes
    assert not gc.is_tracked(block.token_bytes)
    assert block.token_bytes == tokens.tobytes()
    # The ids read back as the array they were published from.
    assert block.token_ids == tokens and block.token_ids.typecode == "i"
    block.reset()
    assert block.token_bytes == b"" and len(block.token_ids) == 0
    # Control: what was stored before is a tracked object.
    assert gc.is_tracked(tokens)


def test_pack_tokens_takes_int32_arrays_and_bytes_only():
    tokens = array.array("i", [5, 6])
    assert pack_tokens(tokens) == tokens.tobytes()
    raw = tokens.tobytes()
    assert pack_tokens(raw) is raw
    for wrong in ([5, 6], array.array("q", [5, 6]), bytearray(raw)):
        with pytest.raises(AssertionError, match="must be an array"):
            pack_tokens(wrong)


def test_the_hash_check_compares_what_the_array_compare_did():
    """Equal bytes iff equal int32 arrays, for the ids a vocab can hold."""
    a = array.array("i", [0, 1, 2**31 - 1, -1])
    b = array.array("i", [0, 1, 2**31 - 1, -2])
    block = Block(0)
    block.update(1, a)
    assert block.token_bytes == a[:].tobytes()
    assert block.token_bytes != b.tobytes()
    assert block.token_bytes != a[:-1].tobytes()  # a short block never matches


@pytest.mark.parametrize("start,end", [(0, 1), (3, 4), (0, 10), (3, 7), (5, 5)])
@pytest.mark.parametrize("named", [0, 2, 5, 10])
def test_a_run_hashes_and_keeps_what_block_by_block_did(seq_factory, start, end, named):
    """`BlockManager._hash_run` (a run hashed in one pass, the bytes sliced off
    one copy) against the per-block `compute_hash` chain and array slices it
    replaced: bit-identical digests and tokens, with or without a prompt chain
    naming the leading blocks."""
    bm = BlockManager(
        MockConfig(
            num_kvcache_blocks=16, kv_cache_block_size=BLOCK, enable_prefix_caching=True
        )
    )
    seq = seq_factory([7, -1, 129279, 0] + list(range(1000, 1036)))  # 10 blocks
    seed = 12345
    chain, h = [], seed
    for i in range(10):
        h = bm.compute_hash(bm._hash_block_tokens(seq, i), h)
        chain.append(h)
    parent = chain[start - 1] if start else seed
    hashes, tokens = bm._hash_run(seq, start, end, parent, tuple(chain[:named]))
    assert hashes == chain[start:end]
    assert tokens == [
        bm._hash_block_tokens(seq, i).tobytes() for i in range(start, end)
    ]
    assert all(type(t) is bytes for t in tokens)


def _turn_over(pool: BlockPool, rounds: int, keep=None) -> None:
    """Hand out every block `rounds` times, each time with new content, the
    way prefill publishes and finished requests release."""
    n = pool.num_usable_blocks
    seq = array.array("i", range(n * BLOCK * rounds))
    for r in range(rounds):
        ids = [pool.pop() for _ in range(n)]
        for k, block_id in enumerate(ids):
            pool.allocate(block_id)
            i = r * n + k
            tokens = seq[i * BLOCK : (i + 1) * BLOCK]
            pool.publish(block_id, block_hash(tokens), tokens)
            if keep is not None:
                keep.append(tokens)
        for block_id in ids:
            pool.free(block_id)


def test_pool_turnover_leaves_the_tracked_heap_flat(frozen_heap):
    n = 4096
    pool = BlockPool(n)
    gc.collect()
    gc.freeze()  # the pool is startup state, as in the engine
    before = _tracked()
    _turn_over(pool, rounds=3)
    grown = _tracked() - before
    assert pool.num_indexed == n and pool.blocks_evicted == 2 * n
    assert grown < 64, f"{grown} tracked objects left by {3 * n} publishes"

    # Control: the arrays the blocks used to hold, kept alive as the blocks
    # kept them, are one tracked object each -- the census sees them.
    kept: list = []
    _turn_over(pool, rounds=1, keep=kept)
    assert _tracked() - before >= n


def test_block_manager_turnover_leaves_the_tracked_heap_flat(frozen_heap, seq_factory):
    """The real publish path (`hash_blocks`), the hit check that follows, and
    release, over a pool turned over twice."""
    n = 512
    bm = BlockManager(
        MockConfig(
            num_kvcache_blocks=n,
            kv_cache_block_size=BLOCK,
            enable_prefix_caching=True,
        )
    )
    per_seq = 32  # blocks

    def prompt(k: int) -> list[int]:
        return list(range(k * 10_000, k * 10_000 + per_seq * BLOCK))

    def serve(k: int):
        seq = seq_factory(prompt(k))
        bm.allocate(seq)
        bm.hash_blocks(seq, per_seq * BLOCK, start_tokens=0)
        bm.deallocate(seq)

    serve(0)  # warm whatever the manager builds lazily
    gc.collect()
    gc.freeze()
    before = _tracked()
    last = 2 * (n // per_seq)
    for k in range(1, last + 1):
        serve(k)
    grown = _tracked() - before
    assert bm.kv.blocks_evicted > 0, "the pool never turned over"
    assert grown < 256, f"{grown} tracked objects left by a pool turnover"

    # The last prompt is still cached and its blocks still verify.
    hit = bm.can_allocate(seq_factory(prompt(last)), record=False)
    assert hit == per_seq - 1
    assert bm.can_allocate(seq_factory(prompt(last + 1)), record=False) == 0
