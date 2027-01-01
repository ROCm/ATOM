# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""CPU tests of the hybrid-KV bookkeeping (atom/model_engine/swa_window.py + its BlockManager hooks).

The oracle is a fake device: full-attention memory per block id, SWA memory per *page*, and the runner's swa_map.  Every forward the test
drives (chunked prefill, decode, prefix-hit resume, preemption, shared blocks) writes the step's tokens and then checks, for every query,
that each position of its window reads the right token from the SWA page the map points at.  A recycled or missing page fails the read.
"""

import random
from types import SimpleNamespace
from typing import ClassVar

import pytest
from conftest import MockConfig

from atom.model_engine.block_manager import BlockManager
from atom.model_engine.swa_window import (
    HOLD_SLOTS,
    SWA_POOL_CLASS,
    SwaPoolExhausted,
    SwaWindowManager,
    swa_hybrid_enabled,
    swa_hybrid_reason,
    swa_pool_plan,
)

BS = 4
W = 16  # 4 blocks behind a boundary (positions B-15..B-1)


class _Hf:
    model_type = "muse_spark"
    architectures: ClassVar[list[str]] = ["MuseSparkForConditionalGeneration"]
    sliding_window = W
    layer_types: ClassVar[list[str]] = ["sliding_attention", "full_attention"]


def make_bm(blocks=200, swa_pages=64, **kw):
    cfg = MockConfig(
        num_kvcache_blocks=blocks,
        kv_cache_block_size=BS,
        enable_prefix_caching=True,
        max_model_len=4096,
        hf_config=_Hf(),
        kv_cache_dtype="fp8",
        pool_entries={SWA_POOL_CLASS: swa_pages},
        muse_swa_hybrid_kv=True,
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
        toks = seq.token_ids
        for p in range(start, end):
            b = seq.block_table[p // BS]
            self.full.setdefault(b, [None] * BS)[p % BS] = toks[p]
            page = self.map.get(b, 0)
            assert page != 0, f"write of position {p} (block {b}) hit the scratch page"
            self.page_mem.setdefault(page, [None] * BS)[p % BS] = toks[p]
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
        dev.apply(bm.swa_prepare([(seq, start, end)]))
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
        dev.apply(bm.swa_prepare([(seq, max(0, n - 1 - 8), n + 8)]))
        dev.forward(seq, n - 1, n)
    bm.hash_decode_blocks(seq, seq.num_tokens, snapshot_step=0)


# ------------------------------------------------------------------------------------------------------------ manager unit tests
def test_gate_requires_the_trailing_window():
    m = SwaWindowManager(32, W, BS)
    assert m.back_blocks == 4
    ids = list(range(100, 120))
    m.prepare_step(
        1, ids, 0, 80
    )  # 20 blocks, positions 0..79: window of the last query = blocks 16..19
    m.finish(1, ids, 20)
    assert m.gate(ids, 20) == 20
    assert (
        m.gate(ids, 19) == 0
    )  # blocks 15..18 -> block 15 has no page (slid out), no earlier boundary has a window either
    # evict everything: no window anywhere
    m.reset_retained()
    assert m.gate(ids, 20) == 0


def test_short_prefix_needs_every_block():
    m = SwaWindowManager(32, W, BS)
    ids = [5, 6, 7]
    m.prepare_step(1, ids, 0, 12)
    m.finish(1, ids, 3)
    assert m.gate(ids, 3) == 3  # fewer blocks than the window: all must be there
    assert m.gate([5, 99, 7], 3) == 1  # block 5 alone is a complete (short) window
    assert m.gate([99, 6, 7], 3) == 0


def test_sliding_release_keeps_a_bounded_number_of_pages():
    m = SwaWindowManager(64, W, BS)
    ids = list(range(1, 201))
    for pos in range(0, 790, 1):
        m.prepare_step(7, ids, pos, pos + 1)
        assert (
            len(m.held_pages(7)) <= m.back_blocks + 1 + m.keep_extra + 5
        )  # window + current + margin + lookahead
    m.finish(7, ids, 197)
    assert m.num_pinned == 0
    assert m.num_retained <= m.back_blocks
    assert m.num_free + m.num_retained == 63


def test_lru_group_eviction_and_pinned_pages_survive():
    m = SwaWindowManager(40, W, BS)
    a = list(range(1000, 1016))
    b = list(range(2000, 2016))
    m.prepare_step(1, a, 0, 64)
    m.finish(1, a, 16)
    m.prepare_step(2, b, 0, 64)
    m.finish(2, b, 16)
    assert m.gate(a, 16) == 16 and m.gate(b, 16) == 16
    # a live request that hits b pins its window, then a flood forces eviction
    assert m.attach_hit(3, b, 16)
    flood = list(range(3000, 3200))
    m.prepare_step(
        4, flood, 0, 110
    )  # a 32-page chunk: more than the free list, less than the pool minus b's pinned window
    assert m.gate(a, 16) == 0
    assert m.gate(b, 16) == 16  # pinned by request 3
    m.finish(3, b, 16)
    assert m.num_pinned >= 1


def test_a_resumed_conversation_supersedes_its_older_tail():
    m = SwaWindowManager(64, W, BS)
    a = list(range(1000, 1040))  # 40 blocks
    m.prepare_step(1, a, 0, 160)
    m.finish(1, a, 40)  # tail group: blocks 36..39
    assert m.gate(a, 40) == 40
    b = a + list(
        range(2000, 2040)
    )  # the next turn: 80 blocks, resumes from the 40-block tail
    assert m.attach_hit(2, b, 40)
    m.prepare_step(2, b, 160, 320)
    m.finish(2, b, 80)
    assert m.groups_superseded == 1
    assert m.gate(b, 80) == 80
    assert m.num_pinned == 0
    # the older boundary stays usable while the pool has room (an offload save that has not yet pinned it still finds it), and is the first
    # group the pool gives up when pages run short: a conversation moves forward
    assert m.gate(a, 40) == 40
    m.gate(b, 80)  # b is the more recently used group again
    flood = list(range(3000, 3200))
    need = (
        len(m._free) + 1
    )  # one page more than the free list holds: the pool must reclaim one retained group
    m.prepare_step(4, flood, 0, need * BS - m.lookahead)  # (blocks lo..hi = need)
    assert m.gate(a, 40) == 0
    assert m.gate(b, 80) == 80


def test_a_probe_keeps_the_tail_a_queued_request_needs():
    m = SwaWindowManager(40, W, BS)
    a = list(range(1000, 1016))
    b = list(range(2000, 2016))
    m.prepare_step(1, a, 0, 64)
    m.finish(1, a, 16)
    m.prepare_step(2, b, 0, 64)
    m.finish(2, b, 16)
    assert (
        m.gate(a, 16) == 16
    )  # a waiting request probes a: a is now the most recently used group
    flood = list(range(3000, 3200))
    m.prepare_step(4, flood, 0, 110)  # evicts the least recently used group: b, not a
    assert m.gate(a, 16) == 16
    assert m.gate(b, 16) == 0


def test_prompt_end_window_survives_decoding_past_it():
    m = SwaWindowManager(200, W, BS)
    ids = list(range(1000, 1100))
    pb = 40  # prompt = 40 blocks
    m.prepare_step(1, ids, 0, 160, prompt_blocks=pb)
    for pos in range(160, 320):  # decode 40 more blocks
        m.prepare_step(1, ids, pos, pos + 1, prompt_blocks=pb)
    m.finish(1, ids, 80, pb)
    assert (
        m.gate(ids, 40) == 40
    )  # the next turn resumes from the previous prompt's end (it shares the prompt, not the generated text)
    assert (
        m.gate(ids, 80) == 80
    )  # a chat that re-sends the model's own output resumes from the output's end
    assert m.num_pinned == 0


def test_pool_exhaustion_is_loud():
    m = SwaWindowManager(12, W, BS)
    with pytest.raises(SwaPoolExhausted):
        m.prepare_step(1, list(range(50)), 0, 200)


def test_invalidate_frees_a_retained_page():
    m = SwaWindowManager(32, W, BS)
    ids = list(range(10, 30))
    m.prepare_step(1, ids, 0, 80)
    m.finish(1, ids, 20)
    free_before = m.num_free
    m.invalidate(ids[18])
    assert m.num_free == free_before + 1
    assert m.gate(ids, 20) == 0


def test_hybrid_switches():
    cfg = SimpleNamespace(
        hf_config=_Hf(),
        kv_cache_dtype="fp8",
        kv_transfer_config={},
        muse_swa_hybrid_kv=True,
    )
    assert swa_hybrid_enabled(cfg)
    cfg.kv_transfer_config = {"kv_connector": "x", "kv_role": "offload"}
    assert "connector" in swa_hybrid_reason(cfg)
    cfg.kv_transfer_config = {
        "kv_connector": "mooncake_store",
        "kv_role": "kv_producer",
    }
    assert "role" in swa_hybrid_reason(cfg)
    cfg.kv_transfer_config = {
        "kv_connector": "mooncake_store",
        "kv_role": "offload",
    }  # the Mooncake Store offload moves the SWA pool
    assert swa_hybrid_enabled(cfg)
    cfg.kv_transfer_config = {}
    cfg.kv_cache_dtype = "bf16"
    assert not swa_hybrid_enabled(cfg)
    cfg.kv_cache_dtype = "fp8"
    cfg.muse_swa_hybrid_kv = False
    assert not swa_hybrid_enabled(cfg)
    cfg.muse_swa_hybrid_kv = True
    cfg.hf_config = SimpleNamespace(
        model_type="llama", architectures=["LlamaForCausalLM"]
    )
    assert swa_hybrid_reason(cfg) == "not a Muse Spark model"


def test_pool_plan_numbers():
    per_req, extra = swa_pool_plan(13, 24576, 2048, 64)
    assert per_req == 70  # 2 windows + max(keep_extra, TAIL_SLACK) + 3
    assert (
        extra == 2 * 384 + 4 * 70 + 64 * (32 + 16) + HOLD_SLOTS * 32
    )  # + the tail windows the offload saves may pin (HOLD_SLOTS)
    pages = 13 * per_req + extra
    assert 4000 < pages < 9000  # ~11 GiB at 1,507,328 B a page


# ------------------------------------------------------------------------------------------------------------ BlockManager + oracle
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
    # Multi-turn chat: the next turn's prompt is the previous prompt plus new text; the model's own output is not in it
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
            # even seeds: the next turn re-sends the model's output (chat); odd seeds: it shares only the previous prompt (multi-turn tool-use trace)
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
    assert st["free"] + st["retained"] == st["pages"]
    assert dev.reads > 0


def test_fresh_prompt_blocks_drop_the_window_pages_of_their_old_content(seq_factory):
    """A prompt's fresh blocks come from `kv.append_fresh`, not `_fresh_block`: the SWA page an evicted block still had must go with its content."""
    bm = make_bm(blocks=20)
    dev = Device()
    old = seq_factory(list(range(80)), block_size=BS)
    prefill(bm, dev, old, 16)
    bm.deallocate(old)
    retained = set(bm.swa._page_of)
    assert retained
    new = seq_factory(list(range(1000, 1080)), block_size=BS)
    assert bm.can_allocate(new) == 0
    bm.allocate(new, 0)
    assert retained <= set(new.block_table)
    assert not bm.swa._page_of
    bm.deallocate(new)


def test_a_failed_admission_drops_the_window_pages_of_the_blocks_it_took(seq_factory):
    bm = make_bm(blocks=20)
    dev = Device()
    old = seq_factory(list(range(80)), block_size=BS)
    prefill(bm, dev, old, 16)
    bm.deallocate(old)
    assert bm.swa._page_of
    new = seq_factory(list(range(1000, 1084)), block_size=BS)  # one block too many
    with pytest.raises(AssertionError, match="No PAGE unit"):
        bm.allocate(new, 0)
    assert len(new.block_table) == 20
    assert not bm.swa._page_of
    bm.deallocate(new)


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
    import numpy as np

    from atom.model_engine.scheduler import Scheduler

    cfg = MockConfig(
        num_kvcache_blocks=200,
        kv_cache_block_size=BS,
        enable_prefix_caching=True,
        max_model_len=4096,
        hf_config=_Hf(),
        kv_cache_dtype="fp8",
        pool_entries={SWA_POOL_CLASS: 64},
        muse_swa_hybrid_kv=True,
        max_num_batched_tokens=64,
    )
    sched = Scheduler(cfg)
    assert sched.block_manager.swa is not None
    seq = seq_factory(list(range(1000, 1050)), block_size=BS)
    sched.add(seq)
    result = sched.schedule()
    assert result is not None
    batch, _ = result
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
