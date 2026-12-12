# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""CPU tests of the SWA window pool's page bookkeeping (`SwaWindowManager` in
`model_engine/swa_window_pool.py`): the prefix-hit gate, the sliding release, the
retained tails and their LRU eviction, and what a batch may take from another.
"""

import pytest

from atom.model_engine.swa_window_pool import SwaPoolExhausted, SwaWindowManager

BS = 4
W = 16  # 4 blocks behind a boundary (positions B-15..B-1)


def test_gate_requires_the_trailing_window():
    m = SwaWindowManager(32, W, BS)
    assert m.back_blocks == 4
    ids = list(range(100, 120))
    m.prepare_step(
        1, ids, 0, 80
    )  # 20 blocks, positions 0..79: window of the last query = blocks 16..19
    m.finish(1, ids, 20)
    assert m.gate(ids, 20) == 20
    # the windows the request left behind as it slid are still there (cold), so earlier boundaries are hits too
    assert m.gate(ids, 19) == 19
    # a boundary needs every block of its trailing window: without block 15's page, boundary 19 (blocks 15..18) is out
    m.invalidate(ids[15])
    assert m.gate(ids, 19) == 15
    assert m.gate(ids, 20) == 20  # blocks 16..19 are the tail group
    # evict everything: no window anywhere
    m.reset_retained()
    assert m.gate(ids, 20) == 0
    assert m.num_cold == 0 and m.num_retained == 0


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
    assert m.num_free + m.num_retained + m.num_cold == 63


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
    # the older tail is no longer a group (the conversation moved forward) but its pages stay valid, cold...
    assert m.gate(b, 40) == 40
    assert m.num_pinned == 0
    # ...and are the first pages given up: a request that needs the whole free list takes them before the newer tail
    flood = list(range(3000, 3400))
    # (`prepare_step` also maps the lookahead's blocks: 4 more than the tokens it is given)
    m.prepare_step(9, flood, 0, BS * (m.num_free + m.num_cold - 4))
    assert m.gate(b, 40) == 0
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
    # block 18 is gone from every window that contains it: boundary 18 (blocks 14..17) is the last one standing
    assert m.gate(ids, 20) == 18


def test_what_is_behind_a_rows_window_is_free_to_take_only_from_the_next_batch():
    # `begin_batch` is what makes a row's `resume_at` count: until the next batch starts, what is behind its window is still read by this one
    ids, other = list(range(100, 140)), list(range(500, 540))

    def pool():
        m = SwaWindowManager(24, W, BS)  # 23 usable pages
        m.begin_batch()
        m.prepare_step(
            1, ids, 0, 32, resume_at=32
        )  # blocks 0..11: 12 pages, the first two dead from the next batch on
        return m

    m = pool()
    with pytest.raises(SwaPoolExhausted):
        m.prepare_step(
            2, other, 0, 36
        )  # 13 pages, 11 free: the same batch may not take row 1's
    m = pool()
    m.begin_batch()
    m.prepare_step(2, other, 0, 36)  # the next batch takes the two dead ones
    assert sorted(m.held_pages(1)) == list(range(2, 12))
    assert len(m.held_pages(2)) == 13
