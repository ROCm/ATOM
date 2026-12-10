# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""CPU tests of the SWA window pool's `BlockManager` / `Scheduler` hooks
(`BlockManager.swa`, `swa_prepare`, `Scheduler._attach_swa_assign`), over the real
`BlockManager`.

The oracle is a fake device: full-attention memory per block id, window memory
per *page*, and the runner's `swa_map`. Every forward the test drives (chunked
prefill, decode, prefix-hit resume, preemption, shared blocks) writes the step's
tokens and then checks, for every query, that each position of its window reads
the right token from the page the map points at. A recycled or missing page
fails the read.
"""

import random

import numpy as np
import pytest
from conftest import MockConfig

from atom.model_engine.block_manager import BlockManager
from atom.model_engine.swa_window_pool import SWA_POOL_CLASS

BS = 4
W = 16  # 4 blocks behind a boundary (positions B-15..B-1)


def make_bm(blocks=200, swa_pages=64, window=W, block_size=BS, **kw):
    cfg = MockConfig(
        num_kvcache_blocks=blocks,
        kv_cache_block_size=block_size,
        enable_prefix_caching=True,
        max_model_len=4096,
        pool_entries={SWA_POOL_CLASS: swa_pages},
        swa_window_tokens=window,
        **kw,
    )
    return BlockManager(cfg)


class Device:
    """Fake runner/device: swa_map + page contents; checks every read of a window."""

    def __init__(self):
        self.full = {}
        self.page_mem = {}
        self.map = {}
        self.reads = 0

    def apply(self, assign):
        if assign is None:
            return
        for b, p in zip(*assign):
            self.map[int(b)] = int(p)

    def forward(self, seq, start, end):
        self.write(seq, start, end)
        self.read(seq, start, end)

    def forward_batch(self, rows):
        """One launch over several rows: every row writes, then every row reads."""
        for seq, start, end in rows:
            self.write(seq, start, end)
        for seq, start, end in rows:
            self.read(seq, start, end)

    def write(self, seq, start, end):
        toks = seq.token_ids
        for p in range(start, end):
            b = seq.block_table[p // BS]
            self.full.setdefault(b, [None] * BS)[p % BS] = toks[p]
            page = self.map.get(b, 0)
            assert page != 0, f"write of position {p} (block {b}) hit the scratch page"
            self.page_mem.setdefault(page, [None] * BS)[p % BS] = toks[p]

    def read(self, seq, start, end):
        toks = seq.token_ids
        for q in range(start, end):
            for k in range(max(0, q - W + 1), q + 1):
                b = seq.block_table[k // BS]
                page = self.map.get(b, 0)
                assert page != 0, f"query {q}: window position {k} has no page"
                got = self.page_mem.get(page, [None] * BS)[k % BS]
                assert (
                    got == toks[k]
                ), f"query {q}: SWA read of position {k} got {got} want {toks[k]}"
                assert self.full[b][k % BS] == toks[k]
                self.reads += 1


def prefill(bm, dev, seq, chunk):
    n = bm.can_allocate(seq)
    assert n >= 0, "does not fit"
    bm.allocate(seq, n)
    start = seq.num_cached_tokens
    hit = start
    while start < seq.num_prompt_tokens:
        end = min(seq.num_prompt_tokens, start + chunk)
        # the next chunk starts where this one ends (Scheduler._attach_swa_assign)
        dev.apply(bm.swa_prepare([(seq, start, end, end)]))
        dev.forward(seq, start, end)
        bm.hash_blocks(seq, end - start, start_tokens=start)
        start = end
    return hit


def decode(bm, dev, seq, tokens):
    for t in tokens:
        seq.append_token(t)
        bm.may_append(seq)
        n = seq.num_tokens
        # the scheduler widens a decode row by 8 tokens either side (Scheduler._attach_swa_assign)
        start = max(0, n - 1 - 8)
        dev.apply(bm.swa_prepare([(seq, start, n + 8, start)]))
        dev.forward(seq, n - 1, n)
    bm.hash_decode_blocks(seq, seq.num_tokens, snapshot_step=0)


def test_chunked_prefill_and_decode_read_the_right_window(seq_factory):
    bm, dev = make_bm(), Device()
    seq = seq_factory(list(range(1000, 1050)), block_size=BS)
    prefill(bm, dev, seq, chunk=7)
    decode(bm, dev, seq, list(range(2000, 2030)))
    assert dev.reads > 0
    bm.deallocate(seq)
    assert bm.swa.num_pinned == 0


def test_followup_turn_resumes_from_the_retained_window(seq_factory):
    bm, dev = make_bm(), Device()
    p1 = list(range(1000, 1050))
    g1 = list(range(2000, 2023))
    s1 = seq_factory(p1, block_size=BS)
    prefill(bm, dev, s1, chunk=16)
    decode(bm, dev, s1, g1)
    bm.deallocate(s1)
    s2 = seq_factory(p1 + g1 + [3000, 3001, 3002, 3003, 3004, 3005], block_size=BS)
    hit = prefill(bm, dev, s2, chunk=16)
    assert (
        hit >= 70 and hit % BS == 0
    )  # the whole prior context but its last (partial / last) block
    assert bm.swa.hit_blocks_out == bm.swa.hit_blocks_in > 0


def test_followup_that_shares_only_the_prompt_resumes_from_the_prompt_end(seq_factory):
    # trace-replay style: the next turn's prompt is the previous prompt plus new text; the model's own output is not in it
    bm, dev = make_bm(), Device()
    p1 = list(range(1000, 1050))  # 12 full blocks + 2 tokens
    s1 = seq_factory(p1, block_size=BS)
    prefill(bm, dev, s1, chunk=16)
    decode(
        bm, dev, s1, list(range(2000, 2060))
    )  # 15 blocks of output: the window slides far past the prompt end
    bm.deallocate(s1)
    s2 = seq_factory(p1 + list(range(7000, 7010)), block_size=BS)
    hit = prefill(bm, dev, s2, chunk=16)
    assert hit == 48  # all 12 full prompt blocks
    bm.deallocate(s2)


def test_hit_is_cut_to_zero_when_the_window_pages_were_reclaimed(seq_factory):
    # plenty of full-attention blocks, a SWA pool only just big enough for one request: the retained tail of conversation A cannot survive B
    bm, dev = make_bm(blocks=400, swa_pages=26), Device()
    pa = list(range(1000, 1060))
    a = seq_factory(pa, block_size=BS)
    prefill(bm, dev, a, 16)
    decode(bm, dev, a, [2000 + i for i in range(5)])
    bm.deallocate(a)
    # B needs the whole pool
    b = seq_factory(list(range(5000, 5096)), block_size=BS)
    prefill(bm, dev, b, 96)  # one 96-token chunk pins 24 of the 25 pages
    bm.deallocate(b)
    a2 = seq_factory(
        pa + [2000 + i for i in range(5)] + [9, 9, 9, 9, 9, 9, 9, 9], block_size=BS
    )
    n = bm.can_allocate(a2)
    assert (
        n == 0
    ), "full-attention blocks are still cached but their SWA window is gone: no usable hit"
    assert bm.swa.gate_zero >= 1
    prefill(bm, dev, a2, 16)  # and the recompute is correct


def test_shared_prefix_two_live_requests_and_release_order(seq_factory):
    bm, dev = make_bm(), Device()
    base = list(range(1000, 1048))
    s1 = seq_factory(base + [1, 2, 3, 4, 5], block_size=BS)
    prefill(bm, dev, s1, 16)
    decode(bm, dev, s1, [70, 71, 72, 73])
    bm.deallocate(s1)
    s2 = seq_factory(base + [1, 2, 3, 4, 5, 70, 71, 72, 73, 8, 8, 8, 8], block_size=BS)
    s3 = seq_factory(base + [1, 2, 3, 4, 5, 70, 71, 72, 73, 9, 9, 9, 9], block_size=BS)
    h2 = prefill(bm, dev, s2, 8)
    h3 = prefill(bm, dev, s3, 8)  # both hit the same retained window while s2 is live
    assert h2 > 0 and h3 > 0
    decode(bm, dev, s2, [11, 12, 13])
    decode(bm, dev, s3, [21, 22, 23])
    bm.deallocate(s2)
    decode(bm, dev, s3, [24, 25])
    bm.deallocate(s3)
    assert bm.swa.num_pinned == 0


def test_preempt_and_readmit(seq_factory):
    bm, dev = make_bm(), Device()
    s = seq_factory(list(range(1000, 1060)), block_size=BS)
    prefill(bm, dev, s, 12)
    decode(bm, dev, s, [5, 6, 7, 8, 9])
    toks = list(s.token_ids)
    bm.deallocate(s)  # preempted
    s2 = seq_factory(toks, block_size=BS)
    hit = prefill(bm, dev, s2, 12)
    assert hit > 0
    assert bm.swa.num_pinned >= 1
    bm.deallocate(s2)
    assert bm.swa.num_pinned == 0


@pytest.mark.parametrize("seed", range(8))
def test_random_multi_conversation_workload(seed, seq_factory):
    rnd = random.Random(seed)
    bm, dev = (
        make_bm(
            blocks=rnd.choice([120, 200, 400]), swa_pages=rnd.choice([48, 64, 120])
        ),
        Device(),
    )
    convs = [
        list(range(10_000 * (i + 1), 10_000 * (i + 1) + rnd.randint(20, 90)))
        for i in range(6)
    ]
    live = {}
    reads_with_hit = 0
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
            # even seeds: the next turn re-sends the model's output (chat); odd seeds: it shares only the previous prompt (trace replay)
            base = (
                list(seq.token_ids)
                if seed % 2 == 0
                else list(seq.token_ids[: seq.num_prompt_tokens])
            )
            convs[ci] = base + [
                rnd.randrange(60_000, 70_000) for _ in range(rnd.randint(3, 20))
            ]
            bm.deallocate(seq)
            continue
        if len(live) >= 3:
            continue
        seq = seq_factory(list(convs[ci]), block_size=BS)
        if bm.can_allocate(seq) < 0:
            continue
        hit = prefill(bm, dev, seq, rnd.choice([5, 9, 16, 64]))
        reads_with_hit += hit > 0
        live[ci] = seq
    for seq in live.values():
        bm.deallocate(seq)
    st = bm.swa.stats()
    assert st["pinned"] == 0
    assert st["free"] + st["retained"] + st["cold"] == st["pages"]
    assert dev.reads > 0


def test_disabled_layout_is_untouched(seq_factory):
    cfg = MockConfig(
        num_kvcache_blocks=50, kv_cache_block_size=BS, enable_prefix_caching=True
    )
    bm = BlockManager(cfg)
    assert bm.swa is None
    seq = seq_factory(list(range(20)), block_size=BS)
    bm.allocate(seq, bm.can_allocate(seq))
    assert bm.swa_prepare([(seq, 0, 20)]) is None
    bm.deallocate(seq)


def test_scheduler_attaches_swa_assign_to_the_batches_it_builds(seq_factory):
    """Scheduler._attach_swa_assign: a prefill batch carries (block ids, pages) for every block of the chunk; a decode batch for the window."""
    from atom.model_engine.scheduler import Scheduler

    cfg = MockConfig(
        num_kvcache_blocks=200,
        kv_cache_block_size=BS,
        enable_prefix_caching=True,
        max_model_len=4096,
        pool_entries={SWA_POOL_CLASS: 64},
        swa_window_tokens=W,
        max_num_batched_tokens=64,
    )
    sched = Scheduler(cfg)
    assert sched.block_manager.swa is not None
    seq = seq_factory(list(range(1000, 1050)), block_size=BS)
    sched.add(seq)
    result = sched.schedule()
    assert result is not None
    batch, _seqs = result
    assert batch.swa_assign is not None
    ids, pages = batch.swa_assign
    table = list(seq.block_table)
    assert {int(i) for i in ids} <= set(table)
    assert (
        len(ids) == len(pages)
        and (np.asarray(pages) >= 1).all()
        and (np.asarray(pages) < 64).all()
    )
    # every block the 50 prompt tokens touch has a page: blocks 0..12 (13 blocks)
    assert {int(i) for i in ids} >= set(table[:13])


class _EveryFifthBlock:
    """A state class that resumes only at multiples of 5 blocks."""

    enabled = True

    def applies(self, seq):
        return True

    def resumable_hit(self, seq, boundary, block_hashes, assume_checkpointed=False):
        return boundary // 5 * 5


def test_the_window_gate_and_a_state_class_settle_on_a_boundary_both_accept(
    seq_factory,
):
    """Without a state class one `gate` call is the answer (the dense layout). With one, applying the window after it would hand back a boundary
    the state class declines; the pair runs to a fixpoint instead."""
    bm = make_bm()
    seq = seq_factory(list(range(1000, 1060)), block_size=BS)
    ids = list(range(100, 120))
    # pages for blocks 2..5 only: the window of boundary 6 (blocks 2..5) is resident, that of 10 or 5 is not
    bm.swa._page_of = {ids[i]: 1 + i for i in range(2, 6)}
    calls = bm.swa.gate_calls
    assert bm._swa_gated_hit(seq, ids, 10, []) == 6
    assert bm.swa.gate_calls == calls + 1  # no repeat without a state class
    bm.state_caches = (_EveryFifthBlock(),)
    got = bm._swa_gated_hit(seq, ids, 10, [])
    assert (
        got == 0
    )  # 6 is not a multiple of 5, and the window of 5 (blocks 1..4) is not resident
    # a boundary that both accept is kept
    bm.swa._page_of = {ids[i]: 1 + i for i in range(1, 6)}
    assert bm._swa_gated_hit(seq, ids, 10, []) == 5
    for b in (bm._swa_gated_hit(seq, ids, 10, []),):
        assert bm.state_caches[0].resumable_hit(seq, b, []) == b
        assert bm.swa.gate(ids, b) == b
    # a P/D receive writes the state whole: no state class is asked
    assert bm._swa_gated_hit(seq, ids, 10, [], state_gated=False) == 6


def test_a_claim_given_back_for_a_lost_window_leaves_no_joint_boundary(seq_factory):
    """`allocate` hands the claim back when the pages of a hit's window were reclaimed between the probe and the claim; the joint boundary and
    claim length the probe settled go with it."""
    bm, dev = make_bm(), Device()
    p = list(range(1000, 1050))
    a = seq_factory(p, block_size=BS)
    prefill(bm, dev, a, 16)
    bm.deallocate(a)
    b = seq_factory(p + [1, 2, 3, 4], block_size=BS)
    n = bm.can_allocate(b)
    assert n >= 0
    b.offload_joint.boundary_tokens = 48
    b.offload_joint.claim_tokens = 48
    b.offload_joint.boundary_hash = 5
    b.offload_joint.kv_tokens = 48
    bm.swa.attach_hit = lambda *args: False  # the window was reclaimed
    bm.allocate(b, n)
    assert b.num_cached_tokens == 0
    assert b.offload_joint.boundary_tokens == 0
    assert b.offload_joint.boundary_hash == -1
    assert b.offload_joint.kv_tokens == 0
    assert b.offload_joint.claim_tokens == 0


def test_the_p_d_decode_side_still_refuses_a_window_pool_it_cannot_size():
    """The window pool is not a per-request slot, so the per-request state check leaves it out; the decode side of a P/D pair never ran sizing
    and must still refuse it."""
    from types import SimpleNamespace

    try:  # needs the whole AITER, which the CPU job does not have
        from atom.model_engine.model_runner import ModelRunner
    except ImportError as e:
        pytest.skip(f"ModelRunner is not importable here: {e}")
    from atom.model_ops.attentions.pool_layout.sub_pool_spec import Pool

    runner = object.__new__(ModelRunner)
    runner._sub_pool_specs = lambda: [
        SimpleNamespace(name="kv", pool=Pool.PAGE),
        SimpleNamespace(name=SWA_POOL_CLASS, pool=Pool.STATE),
    ]
    assert runner._state_pool_names() == []
    assert runner._state_pool_names(with_window_pool=True) == [SWA_POOL_CLASS]
    with pytest.raises(NotImplementedError, match=SWA_POOL_CLASS):
        runner._bind_kv_cache_to_modules(10)


@pytest.mark.parametrize(
    "scheduled", [1, 8]
)  # a plain decode step, and one that verifies 7 drafts
def test_scheduler_attaches_swa_assign_to_a_decode_batch(seq_factory, scheduled):
    """`Scheduler._attach_swa_assign` for a decode row: the pages of its window and of the slack on both sides of its context, not the whole
    table, computed by the scheduler (the `decode` helper above states the range again for the manager-only tests).
    """
    from types import SimpleNamespace

    from atom.model_engine.scheduler import Scheduler
    from atom.model_engine.sequence import SequenceType
    from atom.model_engine.swa_window_pool import DECODE_SLACK_TOKENS

    cfg = MockConfig(
        num_kvcache_blocks=200,
        kv_cache_block_size=BS,
        enable_prefix_caching=True,
        max_model_len=4096,
        pool_entries={SWA_POOL_CLASS: 64},
        swa_window_tokens=W,
        max_num_batched_tokens=64,
    )
    sched = Scheduler(cfg)
    seq = seq_factory(list(range(1000, 1050)), block_size=BS)
    sched.add(seq)
    assert sched.schedule() is not None  # the prefill allocates the blocks
    seq.type = SequenceType.DECODE
    seq.append_token(2000)
    sched.block_manager.may_append(seq)
    batch = SimpleNamespace(is_dummy_run=False, swa_assign=None)
    sched._attach_swa_assign(batch, {seq.id: seq}, [scheduled])
    assert batch.swa_assign is not None
    ids, pages = batch.swa_assign
    table = list(seq.block_table)
    n = seq.num_tokens
    # every position a query of [n - scheduled - slack, n + slack) reads has its block's page, up to the end of the table
    need = {
        table[p // BS]
        for p in range(
            max(0, n - scheduled - DECODE_SLACK_TOKENS - W + 1),
            min(n + DECODE_SLACK_TOKENS, len(table) * BS),
        )
    }
    assigned = {int(i) for i in ids}
    assert need <= assigned <= set(table)
    assert (np.asarray(pages) >= 1).all() and (np.asarray(pages) < 64).all()
    # and nothing far behind the window: the first blocks of the prompt are not assigned
    assert table[0] not in assigned
    # a dummy batch gets nothing and leaves the manager alone
    dummy = SimpleNamespace(is_dummy_run=True, swa_assign=None)
    sched._attach_swa_assign(dummy, {seq.id: seq}, [1])
    assert dummy.swa_assign is None


def test_a_prompt_shared_by_other_conversations_is_a_hit_while_its_windows_are_resident(
    seq_factory,
):
    bm, dev = make_bm(), Device()
    system = list(range(1000, 1064))  # 16 blocks every conversation starts with
    a = seq_factory(system + list(range(2000, 2090)), block_size=BS)
    prefill(bm, dev, a, 16)
    decode(bm, dev, a, [1, 2, 3])
    bm.deallocate(a)
    # no request ever ended at the system prompt's end, but its windows slid out of
    # A's pool as A went on and are still resident: B resumes from there
    b = seq_factory(system + list(range(3000, 3050)), block_size=BS)
    hit = prefill(bm, dev, b, 16)
    assert hit == 64
    decode(bm, dev, b, [4, 5, 6])  # and reads the pages A wrote
    bm.deallocate(b)
    assert bm.swa.num_pinned == 0


def test_a_hit_the_pool_cannot_back_is_declined_not_served_stale(seq_factory):
    # a pool just big enough for one request: C's prompt flushes the windows A left
    bm, dev = make_bm(blocks=400, swa_pages=30), Device()
    system = list(range(1000, 1064))
    a = seq_factory(system + list(range(2000, 2060)), block_size=BS)
    prefill(bm, dev, a, 16)
    bm.deallocate(a)
    c = seq_factory(list(range(7000, 7100)), block_size=BS)
    prefill(bm, dev, c, 100)
    bm.deallocate(c)
    b = seq_factory(system + list(range(3000, 3040)), block_size=BS)
    hit = prefill(bm, dev, b, 16)  # the oracle reads every window position it needs
    assert hit == 0 and bm.swa.gate_zero >= 1
    bm.deallocate(b)


@pytest.mark.parametrize("seed", range(4))
def test_random_conversations_that_share_a_system_prompt(seed, seq_factory):
    rnd = random.Random(100 + seed)
    bm = make_bm(blocks=300, swa_pages=rnd.choice([40, 64, 120]))
    dev = Device()
    system = list(range(1000, 1000 + 4 * rnd.randint(6, 20)))
    live, hits = {}, 0
    for step in range(50):
        ci = rnd.randrange(8)
        if ci in live:
            seq = live.pop(ci)
            decode(
                bm,
                dev,
                seq,
                [rnd.randrange(50_000, 60_000) for _ in range(rnd.randint(1, 9))],
            )
            bm.deallocate(seq)
            continue
        if len(live) >= 3:
            continue
        seq = seq_factory(
            system + [rnd.randrange(60_000, 70_000) for _ in range(rnd.randint(8, 60))],
            block_size=BS,
        )
        if bm.can_allocate(seq) < 0:
            continue
        hits += prefill(bm, dev, seq, rnd.choice([5, 9, 16, 64])) > 0
        live[ci] = seq
    for seq in live.values():
        bm.deallocate(seq)
    assert bm.swa.num_pinned == 0 and dev.reads > 0
    assert hits > 0  # the shared prompt is reused across conversations


def test_interleaved_long_prefills_do_not_exhaust_the_pool(seq_factory):
    # Six prompts of 100 blocks prefill in 50-block chunks, one chunk at a time in turn: each request sits on its last chunk while the
    # others run, 300 blocks' worth of pins in a pool of 140 pages (six windows, one chunk, a little slack). What is behind a request's
    # window is taken back by whoever needs a page.
    bm, dev = make_bm(blocks=800, swa_pages=140), Device()
    seqs = [
        seq_factory(
            list(range(10_000 * (i + 1), 10_000 * (i + 1) + 400)), block_size=BS
        )
        for i in range(6)
    ]
    for seq in seqs:
        assert bm.can_allocate(seq) >= 0
        bm.allocate(seq)
    done = dict.fromkeys(seqs, 0)
    while any(done[s] < s.num_prompt_tokens for s in seqs):
        for seq in seqs:
            start = done[seq]
            if start >= seq.num_prompt_tokens:
                continue
            end = min(seq.num_prompt_tokens, start + 200)
            dev.apply(bm.swa_prepare([(seq, start, end, end)]))
            dev.forward(seq, start, end)
            done[seq] = end
    for seq in seqs:
        bm.deallocate(seq)
    assert bm.swa.num_pinned == 0


def test_the_rows_of_one_batch_never_take_each_others_pages(seq_factory):
    # Two rows chunk through 50-block prompts in one launch each step, in a pool that holds both rows' chunks and little else: the dead
    # pins of the earlier steps are taken back, a row's own pages for this step never are (every row writes before any row reads).
    bm, dev = make_bm(blocks=800, swa_pages=96), Device()
    a = seq_factory(list(range(1000, 1200)), block_size=BS)
    b = seq_factory(list(range(5000, 5200)), block_size=BS)
    for seq in (a, b):
        assert bm.can_allocate(seq) >= 0
        bm.allocate(seq)
    for start in range(0, 200, 100):
        end = start + 100
        rows = [(a, start, end), (b, start, end)]
        dev.apply(bm.swa_prepare([(s, st, e, e) for s, st, e in rows]))
        dev.forward_batch(rows)
    for seq in (a, b):
        bm.deallocate(seq)
