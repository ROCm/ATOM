# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""CPU tests of what a KV connector asks of the SWA window pool: pin the window behind a block for a save
(`SwaWindowManager.hold_window`), reserve pages for the window a load is about to fill (`reserve_for_load`), and keep the window behind
a prompt's end long enough for the connector's chunk boundary (`tail_slack`).

The oracle is the fake device of `test_swa_window_pool_scheduler.py`. The "host" here is a dict that snapshots the full-attention blocks
and the window pages at a prompt end; a later request, whose HBM was wiped or only partly wiped, restores them through
`reserve_for_load` the way a connector's worker does, then prefills the rest. Every query of that prefill reads its window through
`swa_map` and compares each position with the token it should hold, so a window restored into the wrong page fails the read.
"""

import random
import time

import pytest
from test_swa_window_pool_scheduler import BS, Device, W, decode, make_bm, prefill

from atom.model_engine.block_manager import AdmissionProbe
from atom.model_engine.swa_window_pool import (
    SwaPoolExhausted,
    SwaWindowManager,
    swa_pool_plan,
)


def pack(dev, seq, pages, k):
    """What a worker packs: the full-attention blocks [0, k) and the window pages, in window order."""
    return {i: list(dev.full[seq.block_table[i]]) for i in range(k)}, [
        list(dev.page_mem[p]) for p in pages
    ]


def unpack(dev, seq, host, k, new_pages):
    """What a worker unpacks: the blocks into the request's block table, the window into the reserved pages (0 = the scratch page)."""
    full, window = host
    for i in range(k):
        dev.full[seq.block_table[i]] = list(full[i])
    for j, page in enumerate(new_pages):
        dev.page_mem[page] = list(
            window[j]
        )  # page 0 is the scratch page: it may take anything


def _prefill_rest(bm, dev, seq, chunk=7):
    start = seq.num_cached_tokens
    while start < seq.num_prompt_tokens:
        end = min(seq.num_prompt_tokens, start + chunk)
        dev.apply(bm.swa_prepare([(seq, start, end, end)]))
        dev.forward(
            seq, start, end
        )  # asserts that every window read returns the right token
        bm.hash_blocks(seq, end - start, start_tokens=start)
        start = end


def _with_holds(bm, slack=0, holds=4, pages=64):
    """The block manager's pool replaced by one that serves a connector."""
    bm.swa = SwaWindowManager(pages, W, BS, tail_slack=slack, hold_slots=holds)
    return bm


def test_a_hold_outlives_the_request_and_keeps_its_pages_out_of_reuse():
    m = SwaWindowManager(32, W, BS, hold_slots=4)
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


def test_a_hold_can_be_read_back_until_it_is_released():
    m = SwaWindowManager(64, W, BS, hold_slots=2)
    ids = list(range(1, 60))
    m.prepare_step(1, ids, 0, 40)
    pages = m.hold_window("a", ids, 8, 0.0)
    assert m.held_window("a") == pages and m.held_window("b") is None
    m.release_hold("a")
    assert m.held_window("a") is None


def test_a_hold_is_refused_for_a_missing_window_page_and_past_the_cap():
    m = SwaWindowManager(64, W, BS, hold_slots=4)
    ids = list(range(1, 60))
    m.prepare_step(1, ids, 0, 40)
    m.finish(1, ids, 10)
    m.reset_retained()
    assert m.hold_window("x", ids, 10, 0.0) is None
    assert m.hold_misses == 1 and not m._holds
    m2 = SwaWindowManager(2000, W, BS, hold_slots=4)
    ids = list(range(1, 500))
    m2.prepare_step(1, ids, 0, 400)
    got = [m2.hold_window(f"t{i}", ids, 20 + i, 0.0) for i in range(7)]
    assert sum(g is not None for g in got) == 4
    assert m2.hold_cap_misses == 3
    assert m2.hold_window("t0", ids, 20, 0.0) is None  # a token holds one window


def test_a_pool_without_hold_slots_holds_nothing():
    m = SwaWindowManager(64, W, BS)
    ids = list(range(1, 60))
    m.prepare_step(1, ids, 0, 40)
    assert m.hold_window("x", ids, 8, 0.0) is None
    assert m.num_pinned == len(m.held_pages(1))


def test_expired_holds_are_released_oldest_first():
    m = SwaWindowManager(64, W, BS, hold_slots=4)
    ids = list(range(1, 60))
    m.prepare_step(1, ids, 0, 40)
    assert m.hold_window("a", ids, 8, 100.0)
    assert m.hold_window("b", ids, 9, 200.0)
    assert m.expire_holds(250.0, 100.0) == 1  # a is 150 s old, b 50 s
    assert "a" not in m._holds and "b" in m._holds
    assert m.holds_expired == 1


def test_reserve_for_load_leaves_the_blocks_the_request_already_holds():
    m = SwaWindowManager(64, W, BS)
    ids = list(range(1, 40))
    m.prepare_step(1, ids, 0, 48)  # 12 blocks
    m.finish(1, ids, 12, prompt_blocks=12)
    assert m.attach_hit(
        2, ids, 12
    )  # the claimed hit [0, 12): window blocks 8..11 held by request 2
    pages = m.reserve_for_load(
        2, ids, 14
    )  # a load up to block 14: window blocks 10..13
    assert len(pages) == 4
    assert (
        pages[0] == pages[1] == m.NULL_PAGE
    )  # blocks 10 and 11 are held already: the loader skips them
    assert pages[2] > 0 and pages[3] > 0 and pages[2] != pages[3]
    held = m.held_pages(2)
    assert held[12] == pages[2] and held[13] == pages[3]
    assert m._page_of[ids[12]] == pages[2]
    out = dict(m.prepare_step(2, ids, 56, 60))
    for i in range(10, 14):
        assert out[ids[i]] == held[i]


def test_a_reservation_the_pool_cannot_back_takes_nothing():
    m = SwaWindowManager(12, W, BS)  # 11 usable pages
    ids = list(range(1, 40))
    m.prepare_step(1, ids, 0, 20)  # request 1 pins 9 of them
    free = m.num_free
    assert free == 2
    with pytest.raises(SwaPoolExhausted):
        m.reserve_for_load(2, ids, 30)
    assert (
        m.held_pages(2) == {} and m.num_free == free
    )  # the two pages it took went back
    m.finish(2, ids, 0)
    assert m.num_pinned == len(m.held_pages(1))


def test_the_host_round_trip_reads_the_right_window(seq_factory):
    bm, dev = _with_holds(make_bm()), Device()
    p1 = list(range(1000, 1050))
    s1 = seq_factory(list(p1), block_size=BS)
    prefill(bm, dev, s1, chunk=7)
    k = 12  # the prompt's last full block, 48 tokens
    pages = bm.swa.hold_window("save1", s1.block_table, k, time.monotonic())
    assert pages is not None
    host = pack(dev, s1, pages, k)
    decode(bm, dev, s1, list(range(2000, 2012)))
    bm.deallocate(s1)
    bm.swa.release_hold("save1")
    bm.clear_cache()  # other traffic recycled every block and page
    dev2 = Device()
    s2 = seq_factory(p1 + list(range(3000, 3022)), block_size=BS)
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


def test_the_oracle_catches_a_window_restored_into_the_wrong_pages(seq_factory):
    bm, dev = _with_holds(make_bm()), Device()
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
    s2 = seq_factory(p1 + list(range(3000, 3010)), block_size=BS)
    bm.allocate(s2, bm.can_allocate(s2))
    new_pages = bm.swa.reserve_for_load(s2.id, s2.block_table, k)
    unpack(
        dev2, s2, (full, list(reversed(window))), k, new_pages
    )  # window blocks swapped
    s2.num_cached_tokens = k * BS
    bm.hash_blocks(s2, k * BS, start_tokens=0)
    dev2.apply(
        bm.swa_prepare([(s2, k * BS, s2.num_prompt_tokens, s2.num_prompt_tokens)])
    )
    with pytest.raises(AssertionError):
        dev2.forward(s2, k * BS, s2.num_prompt_tokens)


def test_a_partial_hbm_hit_plus_a_host_window(seq_factory):
    """HBM holds a conversation's older turn (window at block 12); the host holds a later one (window at block 16). The request claims
    the HBM hit, reserves pages only for the blocks the claim does not cover, and the load fills the rest.
    """
    bm, dev = _with_holds(make_bm()), Device()
    p1 = list(range(1000, 1048))  # 12 blocks
    s1 = seq_factory(list(p1), block_size=BS)
    prefill(bm, dev, s1, chunk=7)
    decode(bm, dev, s1, [2000, 2001])
    bm.deallocate(s1)  # retained: the window of block 12 stays in HBM
    # the host's snapshot of the longer prompt's window at block 16, taken from a parallel device history
    p2 = p1 + list(range(3000, 3016))  # 16 blocks
    bm_h, dev_h = _with_holds(make_bm()), Device()
    sh = seq_factory(list(p2), block_size=BS)
    prefill(bm_h, dev_h, sh, chunk=9)
    k = 16
    pages_h = bm_h.swa.hold_window("h", sh.block_table, k, time.monotonic())
    host = pack(dev_h, sh, pages_h, k)
    p3 = p2 + list(range(5000, 5013))
    s3 = seq_factory(list(p3), block_size=BS)
    n = bm.can_allocate(s3)
    assert n == 12
    bm.allocate(s3, n)
    new_pages = bm.swa.reserve_for_load(s3.id, s3.block_table, k)
    assert all(
        p > 0 for p in new_pages
    )  # window blocks 12..15 all lie beyond the claim
    full, window = host
    for i in range(
        12, k
    ):  # the device already holds blocks [0, 12); the load fills [12, 16)
        dev.full[s3.block_table[i]] = list(full[i])
    for j, page in enumerate(new_pages):
        dev.page_mem[page] = list(window[j])
    s3.num_cached_tokens = k * BS
    bm.hash_blocks(s3, (k - 12) * BS, start_tokens=12 * BS)
    _prefill_rest(bm, dev, s3)
    bm.deallocate(s3)
    assert bm.swa.num_pinned == 0


def test_a_load_that_overlaps_the_claimed_hit_leaves_its_pages_alone(seq_factory):
    """The load's window overlaps the claimed hit's: the overlap keeps the pages the request holds (they may be another request's too),
    the loader writes that part of the window into the scratch page, and the rest lands in fresh pages.
    """
    bm, dev = _with_holds(make_bm()), Device()
    p1 = list(range(1000, 1048))  # 12 blocks
    s1 = seq_factory(list(p1), block_size=BS)
    prefill(bm, dev, s1, chunk=7)
    bm.deallocate(s1)
    bm_h, dev_h = _with_holds(make_bm()), Device()
    p2 = p1 + list(range(3000, 3008))  # 14 blocks
    sh = seq_factory(list(p2), block_size=BS)
    prefill(bm_h, dev_h, sh, chunk=9)
    k = 14
    host = pack(dev_h, sh, bm_h.swa.hold_window("h", sh.block_table, k, 0.0), k)
    s3 = seq_factory(p2 + list(range(5000, 5010)), block_size=BS)
    n = bm.can_allocate(s3)
    assert n == 12
    bm.allocate(s3, n)
    before = {i: bm.swa.held_pages(s3.id)[i] for i in range(8, 12)}
    new_pages = bm.swa.reserve_for_load(s3.id, s3.block_table, k)
    assert new_pages[:2] == [0, 0] and all(
        new_pages[2:]
    )  # blocks 10, 11 are the claim's; 12, 13 are new
    assert {i: bm.swa.held_pages(s3.id)[i] for i in range(8, 12)} == before
    full, window = host
    for i in range(12, k):
        dev.full[s3.block_table[i]] = list(full[i])
    for j, page in enumerate(new_pages):
        if page:
            dev.page_mem[page] = list(window[j])
        else:
            dev.page_mem[0] = list(
                window[j]
            )  # the scratch page takes what the claim already has
    s3.num_cached_tokens = k * BS
    bm.hash_blocks(s3, (k - 12) * BS, start_tokens=12 * BS)
    _prefill_rest(bm, dev, s3)
    bm.deallocate(s3)


def test_preemption_releases_reserved_pages_and_a_reentry_reserves_again(seq_factory):
    bm, dev = _with_holds(make_bm()), Device()
    p1 = list(range(1000, 1050))
    s1 = seq_factory(list(p1), block_size=BS)
    prefill(bm, dev, s1, chunk=7)
    k = 12
    pages = bm.swa.hold_window("save1", s1.block_table, k, time.monotonic())
    host = pack(dev, s1, pages, k)
    bm.deallocate(s1)
    bm.swa.release_hold("save1")
    bm.clear_cache()
    p2 = p1 + list(range(3000, 3022))
    s2 = seq_factory(list(p2), block_size=BS)
    bm.allocate(s2, bm.can_allocate(s2))
    first = bm.swa.reserve_for_load(s2.id, s2.block_table, k)
    assert all(first) and bm.swa.num_pinned == len(first)
    bm.deallocate(s2)  # preempted while parked for the load
    assert bm.swa.num_pinned == 0 and not bm.swa.held_pages(s2.id)
    s2 = seq_factory(list(p2), block_size=BS)  # the same request again
    bm.allocate(s2, bm.can_allocate(s2))
    dev2 = Device()
    second = bm.swa.reserve_for_load(s2.id, s2.block_table, k)
    assert all(second) and bm.swa.num_pinned == len(second)
    unpack(dev2, s2, host, k, second)
    s2.num_cached_tokens = k * BS
    bm.hash_blocks(s2, k * BS, start_tokens=0)
    _prefill_rest(bm, dev2, s2)
    bm.deallocate(s2)
    assert bm.swa.num_pinned == 0


def _lowered_probe(bm, seq, chunk, tier_hit):
    probe = AdmissionProbe()
    probe.num_cached_blocks = bm.can_allocate(seq, record=False, probe=probe)
    bm._min_load_tokens = 0
    return probe, bm.lower_hit_to_chunk(seq, probe, chunk, tier_hit=tier_hit)


def test_lowering_a_hit_to_the_chunk_floor_needs_the_window_of_the_floor(seq_factory):
    """A tier loads whole chunks, so an HBM hit that ends inside a chunk is lowered to the chunk floor, which can sit several blocks
    below the window `can_allocate` gated. Here a chunk is 4 blocks and the hit 11: the floor is 8, whose window is blocks 4..7.
    """
    p1 = list(range(1000, 1046))  # 46 tokens: 11 full blocks

    def history(drop):
        bm, dev = _with_holds(make_bm(), slack=3), Device()
        s1 = seq_factory(list(p1), block_size=BS)
        prefill(bm, dev, s1, chunk=46)
        decode(bm, dev, s1, list(range(2000, 2008)))
        table = list(s1.block_table)
        bm.deallocate(s1)
        for blk in drop:
            page = bm.swa._page_of.get(table[blk])
            assert page is not None
            bm.swa._free_page(page)
        return bm

    follow_up = list(p1 + list(range(3000, 3060)))
    bm = history(())
    probe, lowered = _lowered_probe(
        bm, seq_factory(list(follow_up), block_size=BS), 16, 96
    )
    assert lowered and probe.num_cached_blocks == 8
    # without the pages of blocks 4 and 5 the window of the floor is incomplete, though the window the gate answered for (7..10) is intact
    bm = history((4, 5))
    probe, lowered = _lowered_probe(
        bm, seq_factory(list(follow_up), block_size=BS), 16, 96
    )
    assert probe.num_cached_blocks == 11 and not lowered


def _chain(seq_factory, slack, turns=4, pages=64, filler=0):
    """The first turn whose window at the chunk boundary lost a page (None when the whole chain holds).

    Every turn resumes from the previous turn's prompt end and saves the window at the chunk floor of its own prompt end, up to `slack`
    blocks below it. With `filler` > 0 an unrelated prompt of that many tokens runs between two turns, so the pages the pool gives up to
    make room are the oldest cold ones: the slack blocks, when the pool does not keep them.
    """
    bm, dev = _with_holds(make_bm(blocks=400), slack=slack, pages=pages), Device()
    prompt = list(
        range(1000, 1060)
    )  # 15 blocks; the chunk floor (16 tokens) is block 12
    for turn in range(turns):
        seq = seq_factory(list(prompt), block_size=BS)
        n = bm.can_allocate(seq)
        bm.allocate(seq, max(n, 0))
        start = seq.num_cached_tokens
        while start < seq.num_prompt_tokens:
            end = min(seq.num_prompt_tokens, start + 9)
            dev.apply(bm.swa_prepare([(seq, start, end, end)]))
            dev.forward(seq, start, end)
            bm.hash_blocks(seq, end - start, start_tokens=start)
            start = end
        k = (len(prompt) // 16) * 16 // BS
        pages = bm.swa.hold_window(("op", turn), seq.block_table, k, time.monotonic())
        if pages is None:
            return turn
        bm.swa.release_hold(("op", turn))
        decode(bm, dev, seq, [3000 + turn])
        bm.deallocate(seq)
        if filler:
            other = seq_factory(
                list(range(100_000 * (turn + 1), 100_000 * (turn + 1) + filler)),
                block_size=BS,
            )
            if bm.can_allocate(other) >= 0:
                prefill(bm, dev, other, 16)
                bm.deallocate(other)
        prompt = prompt + [
            5000 + turn
        ]  # one token more: the same blocks, the same chunk floor
    return None


def test_the_window_at_the_chunk_floor_survives_a_chain_of_resumed_turns(seq_factory):
    assert _chain(seq_factory, slack=3) is None


def test_the_slack_is_what_keeps_the_window_at_the_chunk_floor_under_page_pressure(
    seq_factory,
):
    """In a pool nothing evicts, a chain passes without the slack; here an unrelated prompt between turns takes the oldest cold pages, which
    are the slack blocks' unless the pool holds them in the tail group."""
    assert _chain(seq_factory, slack=3, pages=32, filler=64) is None
    assert _chain(seq_factory, slack=0, pages=32, filler=64) is not None


def test_a_claimed_hit_also_pins_the_slack_below_its_window():
    """The window a connector saves can reach `tail_slack` blocks below the claimed hit's: the request holds them too, so its `finish`
    keeps them and the next turn's chunk boundary still has its window."""

    def held_after_claim(slack):
        m = SwaWindowManager(64, W, BS, tail_slack=slack, hold_slots=1)
        ids = list(range(1, 40))
        m.prepare_step(1, ids, 0, 48)  # 12 blocks
        m.finish(1, ids, 12, prompt_blocks=12)
        assert m.attach_hit(2, ids, 12)
        return set(m.held_pages(2))

    assert held_after_claim(0) == {8, 9, 10, 11}
    assert held_after_claim(3) == {5, 6, 7, 8, 9, 10, 11}


@pytest.mark.parametrize("seed", range(6))
def test_random_conversations_with_holds_and_loads_keep_every_page_accounted(
    seed, seq_factory
):
    rnd = random.Random(seed)
    bm = _with_holds(
        make_bm(blocks=rnd.choice([160, 300])),
        slack=rnd.choice([0, 3]),
        holds=rnd.choice([1, 4]),
        pages=rnd.choice([70, 100, 160]),
    )
    dev = Device()
    convs = [
        list(range(10_000 * (i + 1), 10_000 * (i + 1) + rnd.randint(20, 90)))
        for i in range(5)
    ]
    live, held = {}, {}
    taken = 0
    for step in range(60):
        ci = rnd.randrange(len(convs))
        if ci in live:
            seq = live.pop(ci)
            decode(
                bm,
                dev,
                seq,
                [rnd.randrange(50_000, 60_000) for _ in range(rnd.randint(1, 12))],
            )
            convs[ci] = list(seq.token_ids[: seq.num_prompt_tokens]) + [
                rnd.randrange(60_000, 70_000) for _ in range(rnd.randint(3, 20))
            ]
            bm.deallocate(seq)
        else:
            if len(live) >= 3:
                continue
            seq = seq_factory(list(convs[ci]), block_size=BS)
            if bm.can_allocate(seq) < 0:
                continue
            prefill(bm, dev, seq, rnd.choice([5, 9, 16, 64]))
            live[ci] = seq
            k = (seq.num_prompt_tokens // 16) * 16 // BS
            pages = bm.swa.hold_window(("op", step), seq.block_table, k, float(step))
            if pages is not None:
                taken += 1
                held[("op", step)] = list(pages)
        # the pages of every window held for a save stay pinned, whatever else runs
        for token, pages in held.items():
            if token in bm.swa._holds:
                assert all(bm.swa._ref[p] > 0 for p in pages)
        if rnd.random() < 0.5 and held:
            token = next(iter(held))
            held.pop(token)
            bm.swa.release_hold(token)
    for token in list(held):
        bm.swa.release_hold(token)
    for seq in live.values():
        bm.deallocate(seq)
    st = bm.swa.stats()
    assert st["pinned"] == 0 and st["holds"] == 0
    assert st["free"] + st["retained"] + st["cold"] == st["pages"]
    assert taken > 0 and dev.reads > 0


def test_the_pool_plan_grows_with_a_connector_and_is_unchanged_without():
    base = swa_pool_plan(32, 8192, 128, 16)
    assert swa_pool_plan(32, 8192, 128, 16, tail_slack=0, hold_slots=0) == base
    per_req, extra = swa_pool_plan(32, 8192, 128, 16, tail_slack=15, hold_slots=16)
    back = 8  # ceil(127 / 16)
    assert per_req == base[0] + (15 - 2)
    assert extra > base[1] + 16 * back


def test_a_pool_refuses_a_negative_slack_or_hold_count():
    for kw in ({"tail_slack": -1}, {"hold_slots": -1}):
        with pytest.raises(ValueError, match="must not be negative"):
            SwaWindowManager(64, W, BS, **kw)
    SwaWindowManager(64, W, BS, tail_slack=0, hold_slots=0)


def test_a_repeat_hold_is_counted_and_leaves_the_first_hold_alone():
    m = SwaWindowManager(64, W, BS, hold_slots=4)
    ids = list(range(1, 30))
    m.prepare_step(1, ids, 0, 40)
    first = m.hold_window("t", ids, 8, 0.0)
    assert first is not None and m.hold_misses == 0
    assert m.hold_window("t", ids, 8, 1.0) is None
    assert (m.hold_misses, m.hold_repeat_misses, m.hold_cap_misses) == (1, 1, 0)
    assert m.stats()["hold_repeat_misses"] == 1
    assert (
        m.held_window("t") == first
    )  # the first hold is still the one to use or to release
    assert m.release_hold("t") and m.held_window("t") is None


def test_window_complete_is_a_plain_question():
    m = SwaWindowManager(64, W, BS)
    ids = list(range(1, 30))
    m.prepare_step(1, ids, 0, 40)
    before = (m.gate_calls, m.hit_blocks_in, m.hit_blocks_out, list(m._cold))
    assert m.window_complete(ids, 8) and m.window_complete(ids, 0)
    assert not m.window_complete(ids, 20)
    assert (m.gate_calls, m.hit_blocks_in, m.hit_blocks_out, list(m._cold)) == before
    assert m.gate(ids, 8) == 8 and m.gate_calls == before[0] + 1


def _check_pool(m):
    """What must hold after any operation, however the pool is pressed."""
    pinned = [p for p in range(1, m.num_pages) if m._ref[p] > 0]
    assert m._pinned == len(pinned) and all(r >= 0 for r in m._ref)
    free = list(m._free)
    assert len(free) == len(set(free)) and 0 not in free
    for p in free:
        assert m._ref[p] == 0 and m._block_of[p] == -1 and not m._group[p]
        assert p not in m._cold
    for p in m._cold:
        assert m._ref[p] == 0 and m._bound(p) and not m._group[p]
    for block, p in m._page_of.items():
        assert m._block_of[p] == block
    for g, members in m._groups.items():
        assert members and all(m._group[p] == g for p in members)
    for _, pages in m._holds.values():
        assert all(m._ref[p] > 0 for p in pages)
    # every page is somewhere: free, cold, in a tail group, or pinned
    seen = set(free) | set(m._cold) | {p for g in m._groups.values() for p in g}
    assert seen | set(pinned) == set(range(1, m.num_pages))


def test_a_reservation_that_runs_out_of_pages_gives_back_what_it_took():
    m = SwaWindowManager(12, W, BS, tail_slack=0, hold_slots=2)
    ids_a = list(range(100, 140))
    m.prepare_step(1, ids_a, 0, 16)  # a request pins part of the pool
    pinned = m.num_pinned
    free = m.num_free
    ids_b = list(range(200, 240))
    held_before = dict(m.held_pages(2))
    with pytest.raises(SwaPoolExhausted):
        m.reserve_for_load(
            2, ids_b, 30
        )  # a window of 4 blocks, more than the pool has left
    assert m.num_pinned == pinned and m.num_free == free  # nothing is left taken
    assert m.held_pages(2) == held_before == {}
    assert m.load_pages_reserved == 0
    assert not any(b in m._page_of for b in ids_b)
    _check_pool(m)
    # a retry, once the pool has room, gets real pages for the whole window, not NULL_PAGE for the ones the first try had taken
    m.finish(1, ids_a, 4, prompt_blocks=4)
    m.reset_retained()
    pages = m.reserve_for_load(2, ids_b, 8)
    assert len(pages) == m.back_blocks and all(p >= 1 for p in pages)
    assert m.load_pages_reserved == len(pages)
    _check_pool(m)


@pytest.mark.parametrize("seed", range(8))
def test_random_holds_and_reservations_under_page_pressure_keep_the_pool_consistent(
    seed,
):
    rnd = random.Random(seed)
    m = SwaWindowManager(
        rnd.choice([14, 20, 30]),
        W,
        BS,
        tail_slack=rnd.choice([0, 2]),
        hold_slots=rnd.choice([1, 3]),
    )
    live: dict[int, list[int]] = {}
    holds: list = []
    exhausted = reserved = 0
    for step in range(300):
        op = rnd.choice(["prefill", "finish", "hold", "release", "reserve", "inval"])
        if op == "prefill" and len(live) < 3:
            sid = 1000 + step
            ids = list(range(10_000 * (step + 1), 10_000 * (step + 1) + 24))
            try:
                n = rnd.randint(8, 80)
                m.begin_batch()
                m.prepare_step(sid, ids, 0, n, prompt_blocks=n // BS)
                live[sid] = ids
            except SwaPoolExhausted:
                exhausted += 1
                m.finish(sid, ids, 0)
        elif op == "finish" and live:
            sid = rnd.choice(list(live))
            m.finish(sid, live.pop(sid), rnd.randint(0, 16), prompt_blocks=8)
        elif op == "hold" and live:
            sid = rnd.choice(list(live))
            token = ("op", step)
            if m.hold_window(token, live[sid], rnd.randint(4, 16), float(step)):
                holds.append(token)
        elif op == "release" and holds:
            m.release_hold(holds.pop(rnd.randrange(len(holds))))
        elif op == "reserve":
            sid = 5000 + step
            ids = list(range(10_000 * (step + 1), 10_000 * (step + 1) + 24))
            before = (m.num_pinned, m.load_pages_reserved)
            try:
                m.reserve_for_load(sid, ids, rnd.randint(4, 20))
                live[sid] = ids
                reserved += 1
            except SwaPoolExhausted:
                exhausted += 1
                # a refused reservation pins nothing and holds nothing (it may have reclaimed cold pages or a tail on the way: that is the pool's
                # to do whenever a request needs a page)
                assert (m.num_pinned, m.load_pages_reserved) == before
                assert m.held_pages(sid) == {}
        elif op == "inval":
            m.invalidate(rnd.randrange(10_000, 10_000 * (step + 2)))
        _check_pool(m)
    for token in holds:
        m.release_hold(token)
    for sid, ids in list(live.items()):
        m.finish(sid, ids, 0)
    _check_pool(m)
    assert m.num_pinned == 0 and not m._holds
    assert reserved > 0 and exhausted > 0
