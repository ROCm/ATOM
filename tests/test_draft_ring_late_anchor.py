# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""ATOM_DRAFT_RING_LATE_ANCHOR_BLOCKS: the prompt-end anchor of a draft window
kept as state is filed from the forward that runs to the prompt's end, so the
prefill is not cut onto it. CPU proof that what a resume reads is the same."""

import numpy as np
import pytest
from test_state_checkpoint import (
    PAGED_COPY_RUNTIME,
    ckpt_config,
    make_block_manager,
)

from atom.model_engine.per_request_state import StateRebuild
from atom.model_engine.sequence import Sequence
from atom.spec_decode.draft_window import DraftWindow

# MiniMax-M3.1 Flash: window 4096, 16-token read page, K=7 (lookahead 14),
# 128-token blocks.
M31 = {"window": 4096, "read_page": 16, "lookahead": 14, "block_size": 128}


# --- geometry ------------------------------------------------------------------


def test_extra_blocks_grow_the_ring_and_open_the_late_window():
    base = DraftWindow(**M31)
    assert base.ring_blocks == 33 and base.late_anchor_tokens == 0
    two = DraftWindow(**M31, extra_blocks=2)
    assert two.ring_blocks == 35
    assert two.ring_tokens == 4480
    # Covers every tail the 256-token Store chunk grid leaves (at most 256).
    assert two.late_anchor_tokens == 4480 - 4096 - 14 == 370
    assert two.late_anchor_tokens >= 256
    assert DraftWindow(**M31, extra_blocks=1).late_anchor_tokens == 242


# --- the aliasing proof on the real ring layout --------------------------------


def _slots(window, positions):
    """Each position's ring slot in slot 0's ring (`context_slots`, every row
    its own request end so none is dropped)."""
    n = len(positions)
    slots = window.context_slots(
        positions,
        np.arange(n, dtype=np.int64),
        positions + 1,
        np.zeros(n, dtype=np.int64),
    )
    assert (slots >= 0).all()
    return slots


def _ring_after(window, rows):
    """One request's ring (slot 0) after writing `rows` [(position, value)] in
    order, through the ring's own slot mapping (`context_slots`)."""
    ring = np.full(window.ring_tokens + window.block_size, -1, dtype=np.int64)
    positions = np.array([p for p, _ in rows], dtype=np.int64)
    values = np.array([v for _, v in rows], dtype=np.int64)
    slots = _slots(window, positions)
    for slot, value in zip(slots, values):
        assert slot >= 0
        ring[slot] = value
    return ring


def _resume_reads(window, image, anchor, new_tokens):
    """What a resume from `anchor` reads: it writes its own rows (positions
    `anchor..`) over `image`, then a reader at its last position takes
    `[page floor of last - window, last]` plus the lookahead rows it writes."""
    ring = image.copy()
    rows = [(p, 7_000_000 + p) for p in range(anchor, anchor + new_tokens)]
    last = anchor + new_tokens - 1
    look = [(p, 8_000_000 + p) for p in range(last + 1, last + 1 + window.lookahead)]
    ring = _overwrite(window, ring, rows + look)
    first = (last - window.window + 1) // window.read_page * window.read_page
    want = np.arange(max(first, 0), last + 1 + window.lookahead, dtype=np.int64)
    return ring[_slots(window, want)]


def _overwrite(window, ring, rows):
    out = _ring_after(window, rows)
    keep = out >= 0
    ring = ring.copy()
    ring[keep] = out[keep]
    return ring


def _prompt_rows(end, lookahead=0):
    """The prompt's rows up to `end`, then the draft block rows the final
    step writes past it."""
    rows = [(p, 1_000_000 + p) for p in range(end)]
    return rows + [(p, 2_000_000 + p) for p in range(end, end + lookahead)]


@pytest.mark.parametrize("extra", [1, 2])
@pytest.mark.parametrize("new_tokens", [1, 17, 300])
def test_an_image_taken_past_the_anchor_reads_like_one_taken_on_it(extra, new_tokens):
    window = DraftWindow(**M31, extra_blocks=extra)
    anchor = 8192
    # Today: the forward ends on the anchor and its image is taken there.
    cut = _ring_after(window, _prompt_rows(anchor))
    want = _resume_reads(window, cut, anchor, new_tokens)
    for tail in range(1, window.late_anchor_tokens + 1):
        late = _ring_after(window, _prompt_rows(anchor + tail, window.lookahead))
        got = _resume_reads(window, late, anchor, new_tokens)
        assert np.array_equal(got, want), tail
    if new_tokens > 1:
        return
    # A one-token resume reads furthest back: one row further and the oldest
    # row it reads is gone, so the window is exact, not just safe.
    tail = window.late_anchor_tokens + 1
    late = _ring_after(window, _prompt_rows(anchor + tail, window.lookahead))
    assert not np.array_equal(_resume_reads(window, late, anchor, new_tokens), want)


# --- the block manager: no cut, same checkpoint ---------------------------------

BLOCK = 16


def _bm(late, interval=-1):
    rebuild = StateRebuild(tokens=64, resume_read_tokens=48, late_anchor_tokens=late)
    return make_block_manager(
        ckpt_config(
            kv_cache_block_size=BLOCK,
            num_kvcache_blocks=600,
            max_num_batched_tokens=4096,
            max_model_len=4096,
            pool_entries={"state": 8},
            state_checkpoint_interval_tokens=interval,
            state_checkpoint_demand=False,
            state_rebuild=rebuild,
        ),
        state_runtime=PAGED_COPY_RUNTIME,
    )


def _run_turn(bm, tokens, scheduled=False):
    """Admit, prefill on the checkpoint cuts, finish: (resumed, anchor,
    forwards, anchor hash stored)."""
    seq = Sequence(tokens, BLOCK, has_per_req_cache=True)
    hit = bm.can_allocate(seq)
    assert hit >= 0
    assert bm.allocate(seq, hit)
    resumed, anchor, forwards = seq.num_cached_tokens, seq.checkpoint_end_pos, 0
    while seq.num_cached_tokens < seq.num_prompt_tokens:
        start = seq.num_cached_tokens
        target = bm.checkpoint_cut(seq, start, seq.num_prompt_tokens)
        chunk = (target or seq.num_prompt_tokens) - start
        if scheduled:
            assert bm.checkpoint_when_scheduled(seq, start + chunk)
        bm.take_state_maintenance_ops()  # this batch's drain
        seq.num_forwards += 1  # the batch counts its forward
        bm.hash_blocks(seq, chunk, start_tokens=start)  # retire
        seq.num_cached_tokens = start + chunk
        bm.take_state_maintenance_ops()  # the next batch carries the copy
        bm.complete_previous_state_batch()
        forwards += 1
    stored = None
    if anchor:
        h = bm._chain_to(seq, [], anchor // BLOCK)[-1]
        stored = bm.paged_state_checkpoints.store.contains_or_pending(h)
    bm.deallocate(seq)
    return resumed, anchor, forwards, stored


def _turns(bm, scheduled=False):
    first = list(range(100, 100 + 200))  # anchor at 192, tail 8
    second = first + list(range(5000, 5000 + 40))
    return [_run_turn(bm, first, scheduled), _run_turn(bm, second, scheduled)]


@pytest.mark.parametrize("scheduled", [False, True])
def test_late_anchor_runs_the_prompt_in_one_forward_and_keeps_the_anchor(scheduled):
    cut = _turns(_bm(0), scheduled)
    late = _turns(_bm(16), scheduled)
    # Same anchor, same checkpoint kept under its hash, same resume next turn.
    assert [t[1] for t in late] == [t[1] for t in cut]
    assert [t[3] for t in late] == [t[3] for t in cut] == [True, True]
    assert [t[0] for t in late] == [t[0] for t in cut]
    assert cut[1][0] == cut[0][1] > 0  # turn 2 resumed at turn 1's anchor
    # Today the anchor cuts the prompt in two; late, it runs in one forward.
    assert [t[2] for t in cut] == [2, 2]
    assert [t[2] for t in late] == [1, 1]


def test_a_tail_past_the_late_window_is_still_cut():
    bm = _bm(4)  # tail 8 > 4
    _resumed, anchor, forwards, stored = _run_turn(bm, list(range(100, 300)))
    assert anchor and stored and forwards == 2


def test_a_draft_rank_logs_the_ring_geometry(caplog):
    """The boot line both sides of a P/D pair are gated on."""
    from types import SimpleNamespace

    from atom.spec_decode import draft_window_state as dws

    window = DraftWindow(**M31, extra_blocks=2)
    builder = object.__new__(dws.DraftWindowStateBuilder)
    builder._make_pool = object()  # a stage holding the draft

    def base_init(self, model_runner, make_pool, block_size, kv_scale):
        self._make_pool = make_pool

    runner = SimpleNamespace(config=SimpleNamespace(decode_context_parallel_size=1))
    original = dws.DraftKvBuilder.__init__
    dws.DraftKvBuilder.__init__ = base_init
    try:
        with caplog.at_level("INFO", logger="atom"):
            dws.DraftWindowStateBuilder.__init__(builder, runner, object(), window)
    finally:
        dws.DraftKvBuilder.__init__ = original
    assert (
        "draft window ring: window 4096 read_page 16 lookahead 14 block 128 "
        "ring_blocks 35 extra_blocks 2 late_anchor_tokens 370"
    ) in caplog.text


# --- a one-token request freed by the step that finished it -------------------


def _finish_and_free_at_once(bm, tokens):
    """A prefill that finishes in its last forward (max_tokens 1) and is freed
    by that step, before the next drain: what the engine does when nothing
    defers the free (no pending offload save -- incremental Store mode, or no
    offload at all). Returns (resumed, anchor)."""
    from atom.model_engine.sequence import SequenceStatus

    seq = Sequence(tokens, BLOCK, has_per_req_cache=True)
    assert bm.allocate(seq, bm.can_allocate(seq))
    resumed, anchor = seq.num_cached_tokens, seq.checkpoint_end_pos
    while seq.num_cached_tokens < seq.num_prompt_tokens:
        start = seq.num_cached_tokens
        target = bm.checkpoint_cut(seq, start, seq.num_prompt_tokens)
        chunk = (target or seq.num_prompt_tokens) - start
        bm.take_state_maintenance_ops()
        seq.num_forwards += 1
        bm.hash_blocks(seq, chunk, start_tokens=start)
        seq.num_cached_tokens = start + chunk
        if seq.num_cached_tokens < seq.num_prompt_tokens:
            bm.take_state_maintenance_ops()
            bm.complete_previous_state_batch()
    seq.status = SequenceStatus.FINISHED
    bm.deallocate(seq)  # the finishing step frees it
    bm.take_state_maintenance_ops()  # the next batch's drain
    bm.complete_previous_state_batch()
    return resumed, anchor


def test_a_request_freed_as_it_finishes_keeps_its_late_anchor():
    """The CAP2P collapse: a one-token prefill reaching its prompt-end anchor
    in its last forward (the late anchor) files the image as pending; freed
    at once, the free used to drop it (`forget_pending`), so the next turn
    found its KV in HBM but no state image to resume from and went to the
    Store. Only a deferred free (FULL's pending save) used to keep it."""
    bm = _bm(16)
    checkpoints = bm.paged_state_checkpoints
    free_slots = bm.state.num_free()
    first = list(range(100, 100 + 200))  # anchor at 192, tail 8: no cut
    _resumed, anchor = _finish_and_free_at_once(bm, first)
    assert anchor == 192
    assert checkpoints.checkpoints_kept == 1
    assert checkpoints.anchors_retained == 1 and checkpoints.pending_forgotten == 0
    assert bm.state.num_free() == free_slots  # the held slot went back
    resumed, _ = _finish_and_free_at_once(bm, first + list(range(5000, 5040)))
    assert resumed == anchor  # the next turn resumes in HBM, at the anchor


def test_a_preempted_request_does_not_hold_its_slot():
    bm = _bm(16)
    seq = Sequence(list(range(100, 300)), BLOCK, has_per_req_cache=True)
    assert bm.allocate(seq, bm.can_allocate(seq))
    bm.take_state_maintenance_ops()
    seq.num_forwards += 1
    bm.hash_blocks(seq, 200, start_tokens=0)
    seq.num_cached_tokens = 200
    bm.deallocate(seq)  # preempted, not finished: it comes back as `seq`
    checkpoints = bm.paged_state_checkpoints
    assert checkpoints.anchors_retained == 0 and checkpoints.pending_forgotten == 1


def test_held_anchor_slots_never_stall_admission():
    """STK2P: every finished request held its state slot for its anchor, and
    the slot goes back only once a batch has drained it. Three one-token
    requests finishing together on a three-slot pool held all three: nothing
    could be admitted, so no batch came, so nothing went back -- running 0,
    waiting > 0, for good. A slot is held only while one request's slots stay
    free besides."""
    from atom.model_engine.sequence import SequenceStatus

    rebuild = StateRebuild(tokens=64, resume_read_tokens=48, late_anchor_tokens=16)
    bm = make_block_manager(
        ckpt_config(
            kv_cache_block_size=BLOCK,
            num_kvcache_blocks=400,
            max_num_batched_tokens=4096,
            max_model_len=4096,
            pool_entries={"state": 3},
            state_checkpoint_interval_tokens=-1,
            state_checkpoint_demand=False,
            state_rebuild=rebuild,
        ),
        state_runtime=PAGED_COPY_RUNTIME,
    )
    waiting = [list(range(1000 * i, 1000 * i + 200)) for i in range(6)]
    finished, idle_steps = 0, 0
    for _step in range(12):
        batch = []
        while waiting:
            seq = Sequence(waiting[0], BLOCK, has_per_req_cache=True)
            hit = bm.can_allocate(seq)
            if hit < 0:
                break
            assert bm.allocate(seq, hit)
            waiting.pop(0)
            batch.append(seq)
        if not batch:
            idle_steps += 1 if waiting else 0
            continue
        bm.take_state_maintenance_ops()  # this batch's drain
        bm.complete_previous_state_batch()
        for seq in batch:  # one forward, finished and freed by the same step
            seq.num_forwards += 1
            bm.hash_blocks(seq, seq.num_prompt_tokens, start_tokens=0)
            seq.num_cached_tokens = seq.num_prompt_tokens
            seq.status = SequenceStatus.FINISHED
            bm.deallocate(seq)
            finished += 1
    assert idle_steps == 0 and finished == 6 and not waiting
    checkpoints = bm.paged_state_checkpoints
    assert checkpoints.anchors_retained > 0 and checkpoints.anchors_no_room > 0


def _staggered_replay(follow_hint, steps=60):
    """Requests of mixed lengths prefilling 72 tokens a step on a pool with as
    many state slots as requests may run (3); each finishes after its last
    forward and is freed by that step. The scheduler marks a free during which
    other requests stay running (`state_drain_follows`); `follow_hint=False`
    replays the rule before it. Returns (finished, idle steps with waiting
    requests, anchors kept, anchors given up for room)."""
    from atom.model_engine.sequence import SequenceStatus

    rebuild = StateRebuild(tokens=64, resume_read_tokens=48, late_anchor_tokens=16)
    bm = make_block_manager(
        ckpt_config(
            kv_cache_block_size=BLOCK,
            num_kvcache_blocks=800,
            max_num_batched_tokens=4096,
            max_model_len=4096,
            pool_entries={"state": 3},
            state_checkpoint_interval_tokens=-1,
            state_checkpoint_demand=False,
            state_rebuild=rebuild,
        ),
        state_runtime=PAGED_COPY_RUNTIME,
    )
    lengths = [200, 136, 264, 200, 328, 136, 200, 264, 136, 328, 200, 264]
    waiting = [list(range(1000 * i, 1000 * i + n)) for i, n in enumerate(lengths)]
    running, finished, idle = [], 0, 0
    for _step in range(steps):
        bm.complete_previous_state_batch()  # every `_schedule` starts so
        while waiting and len(running) < 3:
            seq = Sequence(waiting[0], BLOCK, has_per_req_cache=True)
            hit = bm.can_allocate(seq)
            if hit < 0:
                break
            assert bm.allocate(seq, hit)
            waiting.pop(0)
            running.append(seq)
        if not running:
            idle += 1 if waiting else 0
            continue
        bm.take_state_maintenance_ops()  # this batch's drain
        done = []
        for seq in running:  # one chunk each, at most 72 tokens, on the cuts
            start = seq.num_cached_tokens
            cut = bm.checkpoint_cut(seq, start, seq.num_prompt_tokens)
            chunk = min(72, (cut or seq.num_prompt_tokens) - start)
            seq.num_forwards += 1
            bm.hash_blocks(seq, chunk, start_tokens=start)
            seq.num_cached_tokens = start + chunk
            if seq.num_cached_tokens >= seq.num_prompt_tokens:
                seq.status = SequenceStatus.FINISHED
                done.append(seq)
        bm.state_drain_follows = follow_hint and len(done) < len(running)
        for seq in done:
            bm.deallocate(seq)
            running.remove(seq)
            finished += 1
        bm.state_drain_follows = False
    checkpoints = bm.paged_state_checkpoints
    return finished, idle, checkpoints.checkpoints_kept, checkpoints.anchors_no_room


def test_anchors_are_kept_while_a_batch_is_sure_to_follow():
    """TW STK2P: 944 / 1108 anchors given up for room against 14096 / 16413
    kept -- the last free slot went to admission even while other requests
    were running, whose next batch drains and hands the held slot back. With
    the scheduler's hint the anchors stay, and nothing stalls."""
    before = _staggered_replay(follow_hint=False)
    after = _staggered_replay(follow_hint=True)
    assert before[0] == after[0] == 12 and before[1] == after[1] == 0
    assert before[3] == 8 and before[2] == 3  # the room rule alone
    # Only the very last request, with nothing left running, gives its up.
    assert after[3] == 1 and after[2] == 11


def test_a_transfer_slot_is_not_held_for_an_anchor():
    """A P/D producer's finished request moved to a transfer slot
    (`move_state_to_transfer_slot`) and freed before a drain: that slot is
    the send's, and goes back to the transfer list -- held for the anchor it
    went back through the live pool's `release`, a transfer id in it."""
    from atom.model_engine.sequence import SequenceStatus

    rebuild = StateRebuild(tokens=64, resume_read_tokens=48, late_anchor_tokens=16)
    bm = make_block_manager(
        ckpt_config(
            kv_cache_block_size=BLOCK,
            num_kvcache_blocks=400,
            max_num_batched_tokens=4096,
            max_model_len=4096,
            pool_entries={"state": 6},
            state_transfer_slots=2,
            state_checkpoint_interval_tokens=-1,
            state_checkpoint_demand=False,
            state_rebuild=rebuild,
        ),
        state_runtime=PAGED_COPY_RUNTIME,
    )
    live = bm.num_state_slots
    seq = Sequence(list(range(100, 300)), BLOCK, has_per_req_cache=True)
    assert bm.allocate(seq, bm.can_allocate(seq))
    bm.take_state_maintenance_ops()
    seq.num_forwards += 1
    bm.hash_blocks(seq, 200, start_tokens=0)  # the late anchor: pending
    seq.num_cached_tokens = 200
    seq.status = SequenceStatus.FINISHED
    assert bm.move_state_to_transfer_slot(seq) is not None
    bm.deallocate(seq)
    for _ in range(2):  # the drain, then the batch after it
        bm.take_state_maintenance_ops()
        bm.complete_previous_state_batch()
    assert bm.paged_state_checkpoints.anchors_retained == 0
    assert len(bm._free_transfer_slots) == 2
    assert all(slot < live for slot in bm.state._free)
    assert bm.state.num_free() == live


def test_admission_waits_on_held_anchors_are_counted():
    from atom.model_engine.sequence import SequenceStatus

    rebuild = StateRebuild(tokens=64, resume_read_tokens=48, late_anchor_tokens=16)
    bm = make_block_manager(
        ckpt_config(
            kv_cache_block_size=BLOCK,
            num_kvcache_blocks=400,
            max_num_batched_tokens=4096,
            max_model_len=4096,
            pool_entries={"state": 2},
            state_checkpoint_interval_tokens=-1,
            state_checkpoint_demand=False,
            state_rebuild=rebuild,
        ),
        state_runtime=PAGED_COPY_RUNTIME,
    )
    first = Sequence(list(range(100, 300)), BLOCK, has_per_req_cache=True)
    other = Sequence(list(range(500, 700)), BLOCK, has_per_req_cache=True)
    for seq in (first, other):
        assert bm.allocate(seq, bm.can_allocate(seq))
    bm.take_state_maintenance_ops()
    first.num_forwards += 1
    bm.hash_blocks(first, 200, start_tokens=0)
    first.num_cached_tokens = 200
    first.status = SequenceStatus.FINISHED
    bm.state_drain_follows = True  # `other` still runs
    bm.deallocate(first)
    bm.state_drain_follows = False
    waiting = Sequence(list(range(900, 1100)), BLOCK, has_per_req_cache=True)
    assert bm.can_allocate(waiting) < 0  # both slots taken: one held
    fates = bm.state_checkpoint_fates()
    assert fates["admit_waits_no_slot"] == 1
    assert fates["admit_waits_on_held_anchor"] == 1
