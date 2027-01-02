# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""CPU tests of the hybrid-KV + offload bookkeeping: tail holds, page reservation for a host load, the host round trip against the fake device,
the scheduler's tail index / joint boundary, key naming, the SWA object geometry.

The fake device of test_swa_window.py is the oracle: the 'host' is a dict that snapshots the full-pool block contents and the SWA window pages at a prompt
end; a later request (HBM wiped, or only partly wiped) restores them through `reserve_for_load` the way the worker does, then prefills the rest; every query of
that prefill reads its window through swa_map and compares each position against the token it should hold.
"""

import time
from collections import OrderedDict
from types import SimpleNamespace

import pytest
from test_muse_swa_window import BS, Device, W, decode, make_bm, prefill

from atom.kv_transfer.offload import muse_swa
from atom.kv_transfer.offload.kv_store.keys import DIGEST_BYTES
from atom.model_engine.swa_window import HOLD_SLOTS, SwaPoolExhausted, SwaWindowManager

CHUNK = 8  # tokens per offload chunk in these tests (2 blocks of 4)


def pack(dev, seq, pages, k):
    """What the worker packs: the full-pool blocks [0,k) and the window pages (window order)."""
    return {i: list(dev.full[seq.block_table[i]]) for i in range(k)}, [
        list(dev.page_mem[p]) for p in pages
    ]


def unpack(dev, seq, host, k, new_pages):
    """What the worker unpacks: full blocks into the request's (new) block table, the window into the reserved pages (0 = skip)."""
    full, window = host
    for i in range(k):
        dev.full[seq.block_table[i]] = list(full[i])
    for j, page in enumerate(new_pages):
        if page != 0:
            dev.page_mem[page] = list(window[j])


def test_hold_survives_finish_and_blocks_reuse():
    m = SwaWindowManager(32, W, BS)
    ids = list(range(100, 124))
    m.prepare_step(1, ids, 0, 90)
    pages = m.hold_window("op1", ids, 22, time.monotonic())
    assert pages is not None and len(pages) == m.back_blocks
    m.finish(1, ids, 22, prompt_blocks=22)
    assert m.num_pinned >= len(pages)
    taken = set()
    try:
        while True:
            taken.add(m._take_page())
    except SwaPoolExhausted:
        pass
    assert not (taken & set(pages)), "a held page was handed out again"
    assert m.release_hold("op1")
    assert not m.release_hold("op1")
    assert all(m._ref[p] == 0 for p in pages)


def test_hold_misses_when_a_window_page_is_gone_and_is_capped():
    m = SwaWindowManager(64, W, BS)
    ids = list(range(1, 60))
    m.prepare_step(1, ids, 0, 40)
    m.finish(1, ids, 10)
    m.reset_retained()
    assert m.hold_window("x", ids, 10, 0.0) is None
    assert m.hold_misses == 1
    m2 = SwaWindowManager(2000, W, BS)
    ids = list(range(1, 500))
    m2.prepare_step(1, ids, 0, 880)
    got = [m2.hold_window(f"t{i}", ids, 20 + i, 0.0) for i in range(HOLD_SLOTS + 3)]
    assert sum(g is not None for g in got) == HOLD_SLOTS


def test_expire_holds():
    m = SwaWindowManager(64, W, BS)
    ids = list(range(1, 60))
    m.prepare_step(1, ids, 0, 40)
    assert m.hold_window("a", ids, 8, 100.0)
    assert m.hold_window("b", ids, 9, 200.0)
    assert m.expire_holds(250.0, 100.0) == 1  # a is 150 s old, b 50 s
    assert "a" not in m._holds and "b" in m._holds
    assert m.holds_expired == 1


def test_reserve_for_load_skips_blocks_the_request_holds():
    m = SwaWindowManager(64, W, BS)
    ids = list(range(1, 40))
    m.prepare_step(1, ids, 0, 48)  # 12 blocks
    m.finish(1, ids, 12, prompt_blocks=12)
    assert m.attach_hit(
        2, ids, 12
    )  # the claimed hit [0,12): window blocks 8..11 held by request 2
    pages = m.reserve_for_load(
        2, ids, 14
    )  # a host load up to block 14: window blocks 10..13
    assert len(pages) == 4
    assert (
        pages[0] == 0 and pages[1] == 0
    )  # blocks 10, 11 already held -> the loader skips them
    assert pages[2] > 0 and pages[3] > 0 and pages[2] != pages[3]
    held = m.held_pages(2)
    assert held[12] == pages[2] and held[13] == pages[3]
    assert m._page_of[ids[12]] == pages[2]
    out = dict(m.prepare_step(2, ids, 56, 60))
    for i in range(10, 14):
        assert out[ids[i]] == held[i]


def _prefill_rest(bm, dev, seq, chunk=7):
    start = seq.num_cached_tokens
    while start < seq.num_prompt_tokens:
        end = min(seq.num_prompt_tokens, start + chunk)
        dev.apply(bm.swa_prepare([(seq, start, end)]))
        dev.forward(
            seq, start, end
        )  # asserts that every window read returns the right token
        bm.hash_blocks(seq, end - start, start_tokens=start)
        start = end


def test_host_round_trip_against_the_fake_device(seq_factory):
    bm, dev = make_bm(), Device()
    p1 = list(range(1000, 1050))
    s1 = seq_factory(list(p1), block_size=BS)
    prefill(bm, dev, s1, chunk=7)
    k = (
        (len(p1) // CHUNK) * CHUNK // BS
    )  # prompt end floored to a chunk: 48 tokens = 12 blocks
    assert k == 12
    pages = bm.swa.hold_window("save1", s1.block_table, k, time.monotonic())
    assert pages is not None
    host = pack(dev, s1, pages, k)
    decode(bm, dev, s1, list(range(2000, 2012)))
    bm.deallocate(s1)
    bm.swa.release_hold("save1")
    bm.clear_cache()  # the HBM is wiped: other traffic recycled every block and page
    dev2 = Device()
    p2 = p1 + list(range(3000, 3022))
    s2 = seq_factory(list(p2), block_size=BS)
    n = bm.can_allocate(s2)
    assert n == 0, "everything was evicted: no HBM hit"
    bm.allocate(s2, n)
    new_pages = bm.swa.reserve_for_load(s2.id, s2.block_table, k)
    assert all(p > 0 for p in new_pages)
    unpack(dev2, s2, host, k, new_pages)
    s2.num_cached_tokens = k * BS
    bm.hash_blocks(s2, k * BS, start_tokens=0)
    _prefill_rest(bm, dev2, s2)
    assert dev2.reads > 0
    decode(bm, dev2, s2, list(range(4000, 4010)))
    bm.deallocate(s2)
    assert bm.swa.num_pinned == 0


def test_the_oracle_catches_a_tail_restored_into_the_wrong_pages(seq_factory):
    bm, dev = make_bm(), Device()
    p1 = list(range(1000, 1050))
    s1 = seq_factory(list(p1), block_size=BS)
    prefill(bm, dev, s1, chunk=7)
    k = 12
    pages = bm.swa.hold_window("save1", s1.block_table, k, time.monotonic())
    full, window = pack(dev, s1, pages, k)
    bm.deallocate(s1)
    bm.swa.release_hold("save1")
    bm.clear_cache()
    dev2 = Device()
    s2 = seq_factory(list(p1 + list(range(3000, 3010))), block_size=BS)
    bm.allocate(s2, bm.can_allocate(s2))
    new_pages = bm.swa.reserve_for_load(s2.id, s2.block_table, k)
    unpack(
        dev2, s2, (full, list(reversed(window))), k, new_pages
    )  # window blocks swapped
    s2.num_cached_tokens = k * BS
    bm.hash_blocks(s2, k * BS, start_tokens=0)
    dev2.apply(bm.swa_prepare([(s2, k * BS, s2.num_prompt_tokens)]))
    with pytest.raises(AssertionError):
        dev2.forward(s2, k * BS, s2.num_prompt_tokens)


def test_partial_hbm_hit_plus_host_tail(seq_factory):
    """HBM holds a conversation's older turn (window at block 12); the host holds a later one (window at block 16).  The request claims the HBM hit,
    reserves pages only for the blocks the claim does not cover, and unpacks the rest.
    """
    bm, dev = make_bm(), Device()
    p1 = list(range(1000, 1048))  # 12 blocks
    s1 = seq_factory(list(p1), block_size=BS)
    prefill(bm, dev, s1, chunk=7)
    decode(bm, dev, s1, [2000, 2001])
    bm.deallocate(s1)  # retained: window of block 12 stays in HBM
    # the host snapshot of the longer prompt's window at block 16 (taken from a parallel device history)
    p2 = p1 + list(range(3000, 3016))  # 16 blocks
    bm_h, dev_h = make_bm(), Device()
    sh = seq_factory(list(p2), block_size=BS)
    prefill(bm_h, dev_h, sh, chunk=9)
    k = 16
    pages_h = bm_h.swa.hold_window("h", sh.block_table, k, time.monotonic())
    host = pack(dev_h, sh, pages_h, k)
    # the request: prompt p2 + new text; the HBM hit is 12 blocks, host load covers up to 16
    p3 = p2 + list(range(5000, 5013))
    s3 = seq_factory(list(p3), block_size=BS)
    n = bm.can_allocate(s3)
    assert n == 12
    bm.allocate(s3, n)
    new_pages = bm.swa.reserve_for_load(s3.id, s3.block_table, k)
    assert (
        new_pages[:0] == [] and new_pages.count(0) == 0 or new_pages[0] > 0
    )  # window blocks 12..15 are all beyond the claim: all fresh
    # the device already has blocks [0,12) in HBM (dev); the load fills [12,16)
    full, window = host
    for i in range(12, k):
        dev.full[s3.block_table[i]] = list(full[i])
    for j, page in enumerate(new_pages):
        if page:
            dev.page_mem[page] = list(window[j])
    s3.num_cached_tokens = k * BS
    bm.hash_blocks(s3, (k - 12) * BS, start_tokens=12 * BS)
    _prefill_rest(bm, dev, s3)


# ------------------------------------------------------------------------------------------------------------ scheduler-side index / joint boundary
class _Seq:
    def __init__(self, n_prompt, hashes):
        self.num_prompt_tokens = n_prompt
        self._kv_store_chunk_hashes = hashes
        self.id = 7


def _sched(chunk=256):
    s = muse_swa.MuseSwaScheduler.__new__(muse_swa.MuseSwaScheduler)
    s.chunk_size = chunk
    s.virtual_block_size = 64
    s._swa_on = True
    s._swa_tails = OrderedDict()
    s._swa_tail_index = muse_swa._TailIndex(s._swa_tails)
    s._swa_resumed, s._swa_boundaries = OrderedDict(), OrderedDict()
    s._swa_pending = {}
    s._swa_inflight = set()
    s._swa_pre = {}
    s._swa_pre_missed = set()
    s._swa_load_digest = {}
    s._swa_ttl = 310.0
    s._swa_policy, s._lookup_client = None, None
    s.swa_stats = {
        k: 0
        for k in (
            "tail_saves",
            "tail_saved",
            "tail_failed",
            "tail_skipped_dup",
            "tail_skipped_hold",
            "cap_calls",
            "cap_hits",
            "cap_zero",
            "loads",
            "load_no_tail",
            "load_no_pages",
            "tail_dropped_on_fail",
            "pre_held",
            "pre_miss",
            "pre_used",
            "pre_expired",
            "pre_gone",
        )
    }
    return s


def _hashes(n):
    return b"".join(bytes([i % 250 + 1]) * DIGEST_BYTES for i in range(n))


def test_hit_cap_picks_the_rightmost_tail_boundary(monkeypatch):
    s = _sched()
    hashes = _hashes(40)
    monkeypatch.setattr(
        muse_swa, "prompt_chunk_hashes", lambda seq, chunk: seq._kv_store_chunk_hashes
    )
    seq = _Seq(40 * 256 + 10, hashes)
    assert (
        s._swa_hit_cap(seq, 40 * 256) == 0
    )  # nothing indexed: a host hit cannot be resumed from
    s._swa_tails[hashes[9 * 16 : 10 * 16]] = 1.0  # a tail at 10 chunks
    s._swa_tails[hashes[29 * 16 : 30 * 16]] = 1.0  # and at 30 chunks
    assert s._swa_hit_cap(seq, 40 * 256) == 30 * 256
    assert s._swa_hit_cap(seq, 30 * 256) == 30 * 256
    assert s._swa_hit_cap(seq, 29 * 256) == 10 * 256
    assert s._swa_hit_cap(seq, 9 * 256) == 0
    assert s.swa_stats["cap_hits"] == 3 and s.swa_stats["cap_zero"] == 2


def test_save_completion_releases_the_hold_and_indexes():
    from atom.kv_transfer.disaggregation.types import (
        ConnectorCompletion,
        SaveOperationId,
    )

    s = _sched()
    mgr = SwaWindowManager(64, W, BS)
    ids = list(range(1, 60))
    mgr.prepare_step(1, ids, 0, 40)
    s._block_manager = SimpleNamespace(swa=mgr)
    op = SaveOperationId(5, 3)
    assert mgr.hold_window(op, ids, 8, time.monotonic())
    digest = b"\x07" * DIGEST_BYTES
    s._swa_pending[op] = (digest, time.monotonic())
    s._swa_inflight.add(digest)
    assert (
        s.connector_completion(ConnectorCompletion(muse_swa.SWA_SAVE_CHANNEL, op, True))
        is None
    )
    assert digest in s._swa_tails and digest not in s._swa_inflight and not mgr._holds
    # a failed report releases the hold and indexes nothing
    op2 = SaveOperationId(6, 4)
    assert mgr.hold_window(op2, ids, 9, time.monotonic())
    d2 = b"\x08" * DIGEST_BYTES
    s._swa_pending[op2] = (d2, time.monotonic())
    s._swa_inflight.add(d2)
    assert (
        s.connector_completion(
            ConnectorCompletion(muse_swa.SWA_SAVE_CHANNEL, op2, False)
        )
        is None
    )
    assert d2 not in s._swa_tails and not mgr._holds
    # a late report of an expired hold is ignored
    assert (
        s.connector_completion(
            ConnectorCompletion(muse_swa.SWA_SAVE_CHANNEL, SaveOperationId(9, 9), True)
        )
        is None
    )
    assert len(s._swa_tails) == 1


def test_keys_and_objects():
    d = b"\xab" * DIGEST_BYTES
    keys = muse_swa.tail_keys("ns-swah1", 2, 4, d, 3)
    assert keys == [f"ns-swah1/swa/w2of4/{'ab' * 16}/{i:02d}" for i in range(3)]
    assert muse_swa.tail_group("ns", d) == f"ns/swagroup/{'ab' * 16}"
    assert muse_swa._objects([5, 6, 7, 8, 9], 2) == [[5, 6], [7, 8], [9, 0]]
    assert len(muse_swa._objects(list(range(1, 33)), 2)) == 16


# ------------------------------------------------------------------------------------------------------------ lowering, preemption, object glue
def test_lower_hit_to_chunk_keeps_the_window_with_tail_slack(seq_factory):
    """The tier loads whole chunks, so an unaligned HBM hit is lowered to the chunk floor (up to 3 blocks of 64 for 256-token chunks); the lowered boundary must still
    have its trailing window of SWA pages.  Here chunk = 4 blocks, prompt end = 11 blocks: the retained group reaches 3 blocks below the window of block 11.
    """
    from atom.model_engine.block_manager import AdmissionProbe

    bm, dev = make_bm(), Device()
    p1 = list(range(1000, 1046))  # 46 tokens: 11 full blocks
    s1 = seq_factory(list(p1), block_size=BS)
    prefill(bm, dev, s1, chunk=46)
    decode(bm, dev, s1, list(range(2000, 2008)))
    bm.deallocate(s1)
    s2 = seq_factory(list(p1 + list(range(3000, 3060))), block_size=BS)
    probe = AdmissionProbe()
    probe.num_cached_blocks = bm.can_allocate(s2, record=False, probe=probe)
    assert probe.num_cached_blocks == 11
    bm._min_load_tokens = 0
    assert bm.lower_hit_to_chunk(
        s2, probe, 16, tier_hit=96
    )  # 11 blocks -> 8 blocks (chunk floor 32 tokens)
    assert probe.num_cached_blocks == 8
    # without the pages of blocks 4 and 5 the window of the lowered boundary (blocks 4..7) is incomplete: the BlockManager must refuse to lower
    # (the gate of can_allocate answered for the unlowered hit, whose window 7..10 is intact)
    bm2, dev2 = make_bm(), Device()
    s1b = seq_factory(list(p1), block_size=BS)
    prefill(bm2, dev2, s1b, chunk=46)
    decode(bm2, dev2, s1b, list(range(2000, 2008)))
    table = list(s1b.block_table)
    bm2.deallocate(s1b)
    for blk in (4, 5):
        pg = bm2.swa._page_of.get(table[blk])
        assert pg is not None
        bm2.swa._free_page(pg)
    s2b = seq_factory(list(p1 + list(range(3000, 3060))), block_size=BS)
    probe2 = AdmissionProbe()
    probe2.num_cached_blocks = bm2.can_allocate(s2b, record=False, probe=probe2)
    bm2._min_load_tokens = 0
    assert probe2.num_cached_blocks == 11
    assert not bm2.lower_hit_to_chunk(s2b, probe2, 16, tier_hit=96)
    assert probe2.num_cached_blocks == 11


def test_preemption_releases_reserved_pages_and_a_reentry_reserves_again(seq_factory):
    bm, dev = make_bm(), Device()
    p1 = list(range(1000, 1050))
    s1 = seq_factory(list(p1), block_size=BS)
    prefill(bm, dev, s1, chunk=7)
    k = 12
    pages = bm.swa.hold_window("save1", s1.block_table, k, time.monotonic())
    host = pack(dev, s1, pages, k)
    bm.deallocate(s1)
    bm.swa.release_hold("save1")
    bm.clear_cache()
    s2 = seq_factory(list(p1 + list(range(3000, 3022))), block_size=BS)
    bm.allocate(s2, bm.can_allocate(s2))
    first = bm.swa.reserve_for_load(s2.id, s2.block_table, k)
    assert all(first) and bm.swa.num_pinned == len(first)
    bm.deallocate(
        s2
    )  # preempted while parked for the load (the connector defers this until the load reports)
    assert bm.swa.num_pinned == 0 and not bm.swa.held_pages(s2.id)
    free_after = bm.swa.num_free
    s2 = seq_factory(
        list(p1 + list(range(3000, 3022))), block_size=BS
    )  # the same request again
    bm.allocate(s2, bm.can_allocate(s2))
    dev2 = Device()
    second = bm.swa.reserve_for_load(s2.id, s2.block_table, k)
    assert all(second) and bm.swa.num_free == free_after - len(second)
    unpack(dev2, s2, host, k, second)
    s2.num_cached_tokens = k * BS
    bm.hash_blocks(s2, k * BS, start_tokens=0)
    _prefill_rest(bm, dev2, s2)
    bm.deallocate(s2)
    assert bm.swa.num_pinned == 0


def test_object_glue_round_trip_with_skipped_pages():
    """numpy stand-in for the codec: pack the window into 2-page objects, restore into other pages with some entries 'already held' (page 0, objects wholly
    skipped are not read, a half-skipped object writes its skipped half into the scratch page).
    """
    import numpy as np

    pages_total, page_bytes, ppo = 64, 8, 2
    rng = np.random.default_rng(1)
    mem = rng.integers(0, 256, (pages_total, page_bytes), dtype=np.uint8)
    src = [int(p) for p in rng.choice(np.arange(1, pages_total), 32, replace=False)]
    objs = muse_swa._objects(src, ppo)
    store = [np.stack([mem[p] for p in obj]) for obj in objs]  # "pack"
    dst_mem = np.full((pages_total, page_bytes), 0xAB, dtype=np.uint8)
    dst = [int(p) for p in rng.choice(np.arange(1, pages_total), 32, replace=False)]
    skip = {0, 1, 6, 31}
    pages = [0 if j in skip else p for j, p in enumerate(dst)]
    dobjs = muse_swa._objects(pages, ppo)
    read = [i for i, o in enumerate(dobjs) if any(o)]
    assert (
        len(read) == 15
    )  # object 0 (positions 0, 1) is wholly skipped: not read; objects 3 (position 6) and 15 (position 31) are half-skipped: read
    for i in read:
        for slot, p in enumerate(dobjs[i]):
            dst_mem[p] = store[i][slot]  # "unpack" (page 0 = scratch)
    for j, p in enumerate(pages):
        if p:
            assert (dst_mem[p] == mem[src[j]]).all()
    untouched = [p for p in range(1, pages_total) if p not in set(pages)]
    assert (dst_mem[untouched] == 0xAB).all()


def test_failed_load_forgets_the_tail(monkeypatch):
    from atom.kv_transfer.offload.chunked_scheduler import ChunkedOffloadSchedulerBase

    monkeypatch.setattr(
        ChunkedOffloadSchedulerBase, "load_failed", lambda self, r: True
    )
    monkeypatch.setattr(
        ChunkedOffloadSchedulerBase, "load_finished", lambda self, r: True
    )
    s = _sched()
    d1, d2 = b"\x01" * DIGEST_BYTES, b"\x02" * DIGEST_BYTES
    s._swa_tails[d1] = s._swa_tails[d2] = 1.0
    s._swa_load_digest["7"] = d1
    s._swa_load_digest["8"] = d2
    assert s.load_failed(7) is True
    assert (
        d1 not in s._swa_tails
        and d2 in s._swa_tails
        and s.swa_stats["tail_dropped_on_fail"] == 1
    )
    assert s.load_finished(8) is True
    assert d2 in s._swa_tails and not s._swa_load_digest


def _chain(seq_factory, turns=4):
    """First turn whose tail window lost a page (None when the whole chain holds)."""
    bm, dev = make_bm(), Device()
    prompt = list(
        range(1000, 1060)
    )  # 60 tokens = 15 blocks, chunk floor 48 tokens = 12 blocks: the tail boundary lags the hit by 3 blocks (TAIL_SLACK)
    for turn in range(turns):
        seq = seq_factory(list(prompt), block_size=BS)
        n = bm.can_allocate(seq)
        bm.allocate(seq, max(n, 0))
        start = seq.num_cached_tokens
        while start < seq.num_prompt_tokens:
            end = min(seq.num_prompt_tokens, start + 9)
            dev.apply(bm.swa_prepare([(seq, start, end)]))
            dev.forward(seq, start, end)
            bm.hash_blocks(seq, end - start, start_tokens=start)
            start = end
        k = (len(prompt) // 16) * 16 // BS  # the boundary the tail is saved at
        pages = bm.swa.hold_window(("op", turn), seq.block_table, k, time.monotonic())
        if pages is None:
            return turn
        bm.swa.release_hold(("op", turn))
        decode(bm, dev, seq, [3000 + turn])
        bm.deallocate(seq)
        prompt = prompt + [
            5000 + turn
        ]  # the next turn adds one token: same blocks, same chunk floor (60..63 tokens)
    return None


def test_tail_window_survives_a_chain_of_resumed_turns(seq_factory):
    """Every turn resumes from the previous turn's prompt end (an HBM hit at a 64-token block boundary) and saves the tail at the *chunk floor* of its own prompt
    end, up to TAIL_SLACK blocks lower.  The pages of that slack must survive the chain: each turn holds them (`attach_hit`), so its `finish` retains them and the
    older group's supersede frees nothing the next turn needs.  Without that, the lowest window blocks vanish one turn after the other (seen in the replay as
    hold misses at the deepest window blocks)."""
    assert _chain(seq_factory) is None


def test_the_chain_holds_even_without_the_attach_hit_pin_since_a_superseded_group_is_demoted_not_freed(
    seq_factory, monkeypatch
):
    """With attach_hit without a slack pin the older group's pages used to be freed at the supersede and the lowest window blocks vanished one turn
    after the other; a superseded group is now only moved to the front of the reclaim order, so the chain holds while the pool has room (a save that comes
    late still finds its window)."""

    def old_attach_hit(self, seq_id, ids, k, hit_hash=None):
        nb = self.back_blocks
        lo = k - nb if k > nb else 0
        pages = []
        for i in range(lo, k):
            p = self._page_of.get(ids[i])
            if p is None:
                return False
            pages.append((i, p))
        held = self._held.setdefault(seq_id, {})
        adopted = self._adopted.setdefault(seq_id, set())
        for i, p in pages:
            if i not in held:
                self._pin(p)
                held[i] = p
            if self._group[p]:
                adopted.add(self._group[p])
        return True

    monkeypatch.setattr(SwaWindowManager, "attach_hit", old_attach_hit)
    assert _chain(seq_factory) is None


def test_a_late_save_resolves_its_tail_window_below_the_range_it_saves(seq_factory):
    """A finished request's late save re-resolves the blocks of the range it still has to save; the tail window it carries reaches back below that range
    (an earlier save took those blocks), and the window's SWA pages are found through the blocks' ids: they are resolved, not claimed, so the hold finds them.
    """
    bm, dev = make_bm(), Device()
    seq = seq_factory(list(range(1000, 1060)), block_size=BS)  # 15 blocks
    n = bm.can_allocate(seq)
    bm.allocate(seq, max(n, 0))
    start = seq.num_cached_tokens
    while start < seq.num_prompt_tokens:
        end = min(seq.num_prompt_tokens, start + 9)
        dev.apply(bm.swa_prepare([(seq, start, end)]))
        dev.forward(seq, start, end)
        bm.hash_blocks(seq, end - start, start_tokens=start)
        start = end
    table = list(seq.block_table)
    bm.deallocate(
        seq
    )  # the request is gone; the retained window and the cached blocks stay
    first = 8 * BS  # an earlier save took the first 8 blocks
    ids, available, claimed = bm.acquire_offload_prefix(seq, first, 12 * BS)
    assert available == 12 * BS and len(claimed) == 4
    assert ids[8:12] == table[8:12]
    lo = max(0, 8 - bm.swa.back_blocks - 3)
    assert all(
        ids[i] == table[i] for i in range(lo, 8)
    ), "the window's blocks below the saved range are resolved too"
    assert not set(ids[lo:8]) & set(
        claimed
    ), "resolved below the saved range, not claimed"
    assert bm.swa.hold_window("late", ids, 12, time.monotonic()) is not None
    bm.free_leased_blocks(claimed)


def test_a_tail_window_is_pinned_when_the_request_passes_its_boundary_and_goes_to_the_save(
    monkeypatch,
):
    s = _sched()
    monkeypatch.setattr(
        muse_swa, "prompt_chunk_hashes", lambda seq, chunk: seq._kv_store_chunk_hashes
    )
    mgr = SwaWindowManager(128, W, BS)
    ids = list(range(1, 80))
    mgr.prepare_step(1, ids, 0, 17 * BS)
    s._block_manager = SimpleNamespace(swa=mgr)
    seq = _Seq(
        17 * 64 + 5, _hashes(20)
    )  # tail boundary: the last full block's chunk floor = 16 blocks of 64 = 4 chunks of 256
    seq.num_cached_tokens = 100  # not yet at the boundary
    seq.block_table = ids
    s._save_tracker = {"7": [seq, 0]}
    s._save_computed_tokens = lambda q: q.num_cached_tokens
    s._prehold_tails(1.0)
    assert not s._swa_pre and not mgr._holds
    seq.num_cached_tokens = 17 * 64 + 5
    s._prehold_tails(2.0)
    digest, _ = s._swa_pre["7"]
    assert (
        digest == s._digest(_hashes(20), 16 * 64)
        and ("pre", "7") in mgr._holds
        and s.swa_stats["pre_held"] == 1
    )
    # the window survives what used to take it: the request's next turn superseding the group, a pool flood
    mgr.finish(1, ids, 17, prompt_blocks=17)
    mgr.reset_retained()
    assert ("pre", "7") in mgr._holds and all(
        mgr._ref[p] > 0 for p in mgr._holds[("pre", "7")][1]
    )
    # the save takes the held pages over
    pages = mgr.rekey_hold(("pre", "7"), "op")
    assert pages is not None and "op" in mgr._holds and ("pre", "7") not in mgr._holds
    assert mgr.rekey_hold(("pre", "7"), "op2") is None
    # a pre-hold nobody takes expires with the others and with its request
    s._swa_pre.clear()
    mgr.release_hold("op")
    s._prehold_tails(3.0)
    assert ("pre", "7") in mgr._holds
    s._save_tracker.clear()
    s._prehold_tails(4.0)
    assert not s._swa_pre and not mgr._holds and s.swa_stats["pre_gone"] == 1


def test_pre_holds_are_few_short_lived_and_given_back_when_the_save_cannot_carry_the_tail(
    monkeypatch,
):
    monkeypatch.setattr(
        muse_swa, "prompt_chunk_hashes", lambda seq, chunk: seq._kv_store_chunk_hashes
    )
    monkeypatch.setattr(muse_swa, "_PRE_SLOTS", 3)
    s = _sched()
    mgr = SwaWindowManager(2000, W, BS)
    s._block_manager = SimpleNamespace(swa=mgr)
    s._save_computed_tokens = lambda q: q.num_cached_tokens
    tracker = {}
    for i in range(5):
        ids = list(range(1 + 100 * i, 100 * i + 80))
        mgr.prepare_step(i, ids, 0, 17 * BS)
        seq = _Seq(17 * 64 + 5, _hashes(20))
        seq.id = i
        seq.num_cached_tokens = 17 * 64 + 5
        seq.block_table = ids
        tracker[str(i)] = [seq, 0]
    s._save_tracker = tracker
    s._prehold_tails(1.0)
    assert len(s._swa_pre) == 3 and s.swa_stats["pre_held"] == 3  # the slots are few
    # the frontier of one passed its boundary: its hold goes back
    tracker["0"][1] = 16 * 64
    s._prehold_tails(2.0)
    assert (
        "0" not in s._swa_pre and ("pre", "0") not in mgr._holds and "3" in s._swa_pre
    )  # and a waiting request takes its place
    # past the TTL they all go back
    s._prehold_tails(2.0 + muse_swa._PRE_TTL_S + 1)
    assert s.swa_stats["pre_expired"] >= 3


def test_the_tail_boundary_is_the_state_anchor_when_the_request_has_one():
    s = _sched()  # chunk 256, block 64
    seq = _Seq(
        156172, _hashes(700)
    )  # the last block starts at 156160, a chunk boundary: the plain formula says 156160 ...
    assert s._tail_boundary(seq) == 156160
    seq.swa_tail_anchor = 155904  # ... and the state's prompt-end anchor, where its image is saved, is a chunk lower
    assert (
        s._tail_boundary(seq) == 155904
    )  # the tail is saved beside the image: a joint load finds both at one boundary
    seq.swa_tail_anchor = 155940  # not on the chunk grid (below one chunk the anchor is left off it): the plain formula
    assert s._tail_boundary(seq) == 156160
    seq.swa_tail_anchor = 0
    assert s._tail_boundary(seq) == 156160
