# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""`LATE_ANCHOR_BLOCKS`: the prompt-end anchor of a draft window
kept as state is filed from the forward that runs to the prompt's end, so the
prefill is not cut onto it. CPU proof that what a resume reads is the same."""

from types import SimpleNamespace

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
    # Off the page grid the read reaches a page further back than the window.
    off = DraftWindow(**OFF_PAGE, extra_blocks=2)
    assert off.read_back_tokens == 4112
    assert off.late_anchor_tokens == 4480 - 4112 - 2 == 366


# Muse Spark's DFlash2: window 2048, no read page (the scheduler's 64-token
# block), K=7 (lookahead 14), 64-token blocks; 4 extra blocks cover the
# 256-token Store chunk grid's tail.
MUSE_DFLASH2 = {
    "window": 2048,
    "read_page": 0,
    "lookahead": 14,
    "block_size": 64,
}


def test_the_muse_ring_opens_the_late_window_for_the_chunk_grid_tail():
    base = DraftWindow(**MUSE_DFLASH2)
    assert base.ring_blocks == 33 and base.ring_tokens == 2112
    assert base.late_anchor_tokens == 0
    late = DraftWindow(**MUSE_DFLASH2, extra_blocks=4)
    assert late.ring_blocks == 37 and late.ring_tokens == 2368
    expected = 2368 - 2047 - 14
    assert late.late_anchor_tokens == expected == 307
    assert expected >= 256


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


# A window off the read-page grid (4100, K=1): a resume's first read starts a
# page below `anchor - window + 1`, 16 rows further back than the window.
OFF_PAGE = {"window": 4100, "read_page": 16, "lookahead": 2, "block_size": 128}


@pytest.mark.parametrize("geometry", [M31, OFF_PAGE], ids=["m31", "off_page"])
@pytest.mark.parametrize("extra", [1, 2])
@pytest.mark.parametrize("new_tokens", [1, 17, 300])
def test_an_image_taken_past_the_anchor_reads_like_one_taken_on_it(
    geometry, extra, new_tokens
):
    window = DraftWindow(**geometry, extra_blocks=extra)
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


def test_the_muse_image_taken_past_the_anchor_keeps_the_resume_rows_whole():
    """Every tail the 256-token chunk grid leaves (<= 256) leaves the rows a
    resume from the anchor reads whole in the ring, block start included."""
    window = DraftWindow(**MUSE_DFLASH2, extra_blocks=4)
    anchor = 8192
    cut = _ring_after(window, _prompt_rows(anchor))
    rows = np.arange(anchor - 2048, anchor)
    want = cut[_slots(window, rows)]
    assert np.array_equal(want, rows + 1_000_000)
    for tail in range(1, 257):
        late = _ring_after(window, _prompt_rows(anchor + tail, window.lookahead))
        assert np.array_equal(late[_slots(window, rows)], want), tail


BLOCK = 16


# The role the late anchor applies to: a P/D prefill server.
PRODUCER = {"kv_connector": "mooncake", "kv_role": "kv_producer"}


def _bm(late, interval=-1):
    """A P/D producer's block manager: `late` is the config's late window
    (`Config.late_anchor_tokens`, filled by `draft_window.late_anchor_tokens`;
    0 on every other role)."""
    rebuild = StateRebuild(tokens=64, resume_read_tokens=48)
    return make_block_manager(
        ckpt_config(
            kv_transfer_config=PRODUCER,
            kv_cache_block_size=BLOCK,
            num_kvcache_blocks=600,
            max_num_batched_tokens=4096,
            max_model_len=4096,
            pool_entries={"state": 8},
            state_checkpoint_interval_tokens=interval,
            state_checkpoint_demand=False,
            state_rebuild=rebuild,
            late_anchor_tokens=late,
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
        # As the scheduler settles the chunk (`_settle_prefill_chunks`).
        bm.file_late_anchor(seq, start, start + chunk)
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


def test_a_late_anchor_is_the_policys_anchor_and_a_deeper_turn_supersedes_it(
    monkeypatch,
):
    monkeypatch.setenv("ATOM_SCHED_DROP_SUPERSEDED_CKPT", "1")
    bm = _bm(16)
    paged = bm.paged_state_checkpoints
    first = list(range(100, 100 + 200))  # anchor at 192, tail 8
    _resumed, anchor, forwards, stored = _run_turn(bm, first)
    assert (anchor, forwards, stored) == (192, 1, True)  # filed late
    h = bm.full_prompt_chain(Sequence(first, BLOCK))[anchor // BLOCK - 1]
    assert paged.store.lookup(h) in paged.store.policy._anchors
    resumed, *_ = _run_turn(bm, first + list(range(5000, 5000 + 40)))
    assert resumed == anchor
    assert not paged.store.contains(h)
    assert paged.checkpoint_fates()["checkpoints_superseded"] == 1


def test_a_tail_past_the_late_window_is_still_cut():
    bm = _bm(4)  # tail 8 > 4
    _resumed, anchor, forwards, stored = _run_turn(bm, list(range(100, 300)))
    assert anchor and stored and forwards == 2


def test_a_prompt_ending_on_the_grid_keeps_the_anchor_cut():
    """The prompt end keeps a grid checkpoint of its own: the late anchor
    would be superseded by it, so the anchor is still cut and filed, and an
    identical resend resumes there."""
    tokens = list(range(100, 100 + 208))  # 13 blocks, on a 208-token grid
    for late in (0, 16):
        bm = _bm(late, interval=208)
        _resumed, anchor, forwards, stored = _run_turn(bm, tokens)
        assert anchor and stored and forwards == 2, late
        resumed, *_ = _run_turn(bm, tokens)
        assert resumed == anchor, late


def _covers(bm, tokens, anchor, *, max_tokens=None):
    seq = Sequence(tokens, BLOCK, has_per_req_cache=True)
    if max_tokens is not None:
        seq.max_tokens = max_tokens
    hit = bm.can_allocate(seq)
    assert bm.allocate(seq, hit)
    seq.checkpoint_end_pos = anchor
    return bm._late_anchor_covers(seq, anchor, 0, len(tokens))


def test_a_checkpoint_inside_the_tail_keeps_the_anchor_cut(monkeypatch):
    """A grid or demand point strictly between the anchor and the prompt end
    (a coarser chunk than the block, say) would supersede the late anchor."""
    tokens = list(range(100, 100 + 216))  # anchor 192, tail 24 <= 32
    bm = _bm(32)
    assert _covers(bm, tokens, 192)
    bm = _bm(32)
    monkeypatch.setattr(bm, "checkpointers_at", lambda seq, pos, *a, **k: pos == 208)
    assert not _covers(bm, tokens, 192)


def test_a_rung_inside_a_margined_tail_keeps_the_anchor(monkeypatch):
    """ATOM_STATE_CHECKPOINT_END_MARGIN 5, a prompt 3 tokens past a 192-token
    rung: the anchor (176) sits before the rung, which the late window would
    otherwise run past. The anchor is still filed, and a resend diverging
    before the rung resumes from it, as with the cut."""
    monkeypatch.setenv("ATOM_STATE_CHECKPOINT_END_MARGIN", "5")
    tokens = list(range(100, 100 + 195))
    resend = tokens[:186] + list(range(9000, 9040))
    for late in (0, 32):
        bm = _bm(late, interval=192)
        _resumed, anchor, _forwards, stored = _run_turn(bm, tokens)
        assert anchor == 176 and stored, late
        resumed, *_ = _run_turn(bm, resend)
        assert resumed == anchor, late


def test_the_late_anchor_survives_a_release_before_any_further_batch():
    """The race: the producer's last chunk runs past the anchor, the decode
    pulls the KV and the slot is released while the producer has nothing else
    to schedule (or the request had no remote decode and is freed at finish).
    The anchor's copy rode the chunk's own batch, after its forward, so the
    image survives the release and the next drain publishes it."""
    bm = _bm(16)
    tokens = list(range(100, 100 + 200))  # anchor 192, tail 8
    seq = Sequence(tokens, BLOCK, has_per_req_cache=True)
    assert bm.allocate(seq, bm.can_allocate(seq))
    anchor = seq.checkpoint_end_pos
    assert anchor == 192
    assert bm.checkpoint_cut(seq, 0, len(tokens)) in (0, None, len(tokens))
    bm.file_late_anchor(seq, 0, len(tokens))
    ops = bm.take_state_maintenance_ops()  # the chunk's own batch
    h = bm._chain_to(seq, [], anchor // BLOCK)[-1]
    (op,) = ops.post_forward_stores
    assert op.src_slot == seq.state_slot
    assert not ops.checkpoint_stores  # nothing left for a later batch
    seq.num_forwards += 1
    bm.hash_blocks(seq, len(tokens), start_tokens=0)  # retire
    seq.num_cached_tokens = len(tokens)
    bm.deallocate(seq)  # released before any further batch is built
    bm.complete_previous_state_batch()  # the next scheduling tick
    assert bm.paged_state_checkpoints.store.contains(h)


def test_a_pd_producer_schedule_carries_the_anchor_copy_in_its_own_batch(
    monkeypatch,
):
    """Through the scheduler: a P/D producer (Mooncake, kv_producer) with a
    kept ring and a 200-token prompt whose tail (8) fits the late window. The
    batch `schedule()` returns runs the whole prompt and carries the anchor's
    store from the request's slot as a post-forward store, none for a later
    batch (`Scheduler._settle_prefill_chunks` files it before the drain)."""
    from types import SimpleNamespace
    from unittest import mock

    from aiter_stub import stubbed_aiter

    from atom.model_engine.scheduler import Scheduler

    with stubbed_aiter():
        from atom.kv_transfer.disaggregation.mooncake import mooncake_connector
    monkeypatch.setattr(mooncake_connector, "get_open_port", lambda: 30000)
    monkeypatch.setattr(mooncake_connector, "get_ip", lambda: "127.0.0.1")
    config = ckpt_config(
        kv_cache_block_size=BLOCK,
        num_kvcache_blocks=600,
        max_num_batched_tokens=4096,
        max_model_len=4096,
        pool_entries={"state": 8},
        state_checkpoint_interval_tokens=-1,
        state_checkpoint_demand=False,
        state_rebuild=StateRebuild(tokens=64, resume_read_tokens=48),
        late_anchor_tokens=16,
        kv_transfer_config=PRODUCER,
        tensor_parallel_size=1,
        parallel_config=SimpleNamespace(data_parallel_size=1, data_parallel_rank=0),
    )
    connector = mooncake_connector.MooncakeConnectorScheduler(config)
    with mock.patch("atom.utils.forward_context.get_kvconnector", lambda *a: connector):
        sched = Scheduler(config, state_runtime=PAGED_COPY_RUNTIME)
    seq = Sequence(list(range(100, 300)), BLOCK, has_per_req_cache=True)
    seq.kv_transfer_params = {"do_remote_decode": True}
    sched.add(seq)
    batch, _ = sched.schedule()
    assert seq.checkpoint_end_pos == 192
    assert batch.num_scheduled_tokens == [200]  # no cut at the anchor
    ops = batch.state_maintenance_ops
    (op,) = ops.post_forward_stores
    assert op.src_slot == seq.state_slot
    assert not ops.checkpoint_stores


@pytest.mark.parametrize("late, files", [(16, True), (0, False)])
def test_whether_late_anchors_are_filed_is_decided_at_construction(late, files):
    """From the config's late window alone (`Config.late_anchor_tokens`, as
    `BlockManager` reads it)."""
    bm = make_block_manager(_late_config(late), state_runtime=PAGED_COPY_RUNTIME)
    assert bm.late_anchor_tokens == late
    assert bm.files_late_anchors is files


def test_a_server_that_files_no_late_anchor_never_asks(monkeypatch):
    """The scheduler skips the prefill rows' late-anchor walk outright."""
    from atom.model_engine.block_manager import BlockManager
    from atom.model_engine.scheduler import Scheduler

    monkeypatch.setattr(
        BlockManager,
        "file_late_anchor",
        lambda *a: pytest.fail("asked on a server that files no late anchor"),
    )
    sched = Scheduler(_late_config(0), state_runtime=PAGED_COPY_RUNTIME)
    assert not sched.block_manager.files_late_anchors
    sched.add(Sequence(list(range(100, 300)), BLOCK, has_per_req_cache=True))
    batch, _ = sched.schedule()
    assert batch.num_scheduled_tokens == [192]  # the plain prompt-end anchor


def _late_config(late, **kw):
    return ckpt_config(
        kv_cache_block_size=BLOCK,
        num_kvcache_blocks=600,
        max_num_batched_tokens=4096,
        max_model_len=4096,
        pool_entries={"state": 8},
        state_checkpoint_interval_tokens=-1,
        state_checkpoint_demand=False,
        state_rebuild=StateRebuild(tokens=64, resume_read_tokens=48),
        late_anchor_tokens=late,
        **kw,
    )


def test_the_post_forward_copy_runs_after_the_forward_and_its_draft_writes():
    """`ModelRunner.forward` runs the post-forward stores behind the target
    forward and the draft KV writes, before the step's output (each PP stage
    runs its own forward(): a non-last stage returns after the same point)."""
    import ast
    import pathlib

    src = (
        pathlib.Path(__file__).resolve().parent.parent
        / "atom"
        / "model_engine"
        / "model_runner.py"
    ).read_text()
    runner = next(
        n
        for n in ast.parse(src).body
        if isinstance(n, ast.ClassDef) and n.name == "ModelRunner"
    )
    forward = next(
        n for n in runner.body if isinstance(n, ast.FunctionDef) and n.name == "forward"
    )
    calls = [
        n.func.attr
        for n in ast.walk(forward)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
    ]
    lines = {
        name: min(
            n.lineno
            for n in ast.walk(forward)
            if isinstance(n, ast.Call)
            and isinstance(n.func, ast.Attribute)
            and n.func.attr == name
        )
        for name in (
            "run_model",
            "compute_draft_kv",
            "_run_post_forward_state_stores",
            "_is_pure_middle_chunk",
            "postprocess",
        )
        if name in calls
    }
    assert (
        lines["run_model"]
        < lines["compute_draft_kv"]
        < lines["_run_post_forward_state_stores"]
        < lines["postprocess"]
    )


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


def _admitted(bm, tokens):
    seq = Sequence(tokens, BLOCK, has_per_req_cache=True)
    hit = bm.can_allocate(seq)
    assert hit >= 0 and bm.allocate(seq, hit)
    return seq


def test_a_chunk_ending_mid_tail_is_cut_when_the_whole_tail_is_past_the_window():
    """Decided per prompt: a chunk ending within the window of the anchor is
    still cut onto it when the prompt's tail (8) is past the window (4), since
    under PP the next chunk may write the slot before this one is filed."""
    bm = _bm(4)
    seq = _admitted(bm, list(range(100, 300)))
    anchor = seq.checkpoint_end_pos
    assert anchor == 192
    assert bm.checkpoint_cut(seq, 0, anchor + 2) == anchor
    assert bm._late_anchor(seq, 0, anchor + 2) == 0


def test_a_forward_starting_past_the_anchor_does_not_file_it():
    bm = _bm(16)
    seq = _admitted(bm, list(range(100, 300)))
    anchor = seq.checkpoint_end_pos
    assert bm._late_anchor(seq, 0, anchor + 8) == anchor
    assert bm._late_anchor(seq, anchor + 1, anchor + 8) == 0


# --- post-forward stores: what the drain skips ----------------------------------


def _admitted_on_a_slot(bm, tokens):
    seq = Sequence(tokens, BLOCK, has_per_req_cache=True)
    hit = bm.can_allocate(seq)
    assert hit >= 0 and bm.allocate(seq, hit)
    assert seq.state_slot >= 0
    return seq


def test_a_post_forward_store_whose_slot_was_released_copies_nothing():
    """A boundary filed for after the forward whose request lost its slot
    before the batch was built has no state to copy: no store begins."""
    bm = _bm(late=256)
    coordinator = bm.paged_state_checkpoints
    seq = _admitted_on_a_slot(bm, list(range(100, 300)))
    h = 0xA11C
    coordinator.checkpoint_after_forward(seq, h, 256)
    seq.state_slot = -1
    assert coordinator.take_post_forward_ops() == ()
    assert not coordinator.store.contains_or_pending(h)
    assert coordinator.checkpoints_kept == 0


def test_a_post_forward_store_of_a_held_image_is_shared_not_dropped():
    """A boundary whose image is already stored (or being stored) is taken as
    this request's own without a second copy, and is not counted dropped."""
    bm = _bm(late=256)
    coordinator = bm.paged_state_checkpoints
    first = _admitted_on_a_slot(bm, list(range(100, 300)))
    second = _admitted_on_a_slot(bm, list(range(1000, 1200)))
    h = 0xA11C
    coordinator.checkpoint_after_forward(first, h, 256)
    assert len(coordinator.take_post_forward_ops()) == 1
    dropped = coordinator.checkpoints_dropped
    coordinator.checkpoint_after_forward(second, h, 256)
    assert coordinator.take_post_forward_ops() == ()
    assert coordinator.checkpoints_dropped == dropped
    assert h in coordinator._stored_by[id(second)]


def test_a_post_forward_store_is_kept_or_counted_dropped(monkeypatch):
    """A store that begins is counted kept and is the request's own image; one
    the store has no room for copies nothing and is counted dropped."""
    bm = _bm(late=256)
    coordinator = bm.paged_state_checkpoints
    seq = _admitted_on_a_slot(bm, list(range(100, 300)))
    kept, dropped = coordinator.checkpoints_kept, coordinator.checkpoints_dropped
    coordinator.checkpoint_after_forward(seq, 0xA11C, 256)
    assert len(coordinator.take_post_forward_ops()) == 1
    assert coordinator._stored_by[id(seq)] == [0xA11C]
    assert coordinator.checkpoints_kept == kept + 1

    monkeypatch.setattr(coordinator.store, "begin_store", lambda h, slot: None)
    coordinator.checkpoint_after_forward(seq, 0xA11D, 256)
    assert coordinator.take_post_forward_ops() == ()
    assert coordinator._stored_by[id(seq)] == [0xA11C]
    assert coordinator.checkpoints_kept == kept + 1
    assert coordinator.checkpoints_dropped == dropped + 1


def test_a_batch_with_only_a_post_forward_store_has_state_to_move():
    """`empty` is what decides whether a batch's state copies are ordered
    against the joint draft readers: a post-forward store counts."""
    from atom.model_engine.state_runtime import StateMaintenanceOps

    assert StateMaintenanceOps().empty
    assert not StateMaintenanceOps(post_forward_stores=("store",)).empty


# --- the offload-only Muse DFlash2 ring on a standalone server ------------------


def _muse_dflash_config():
    """A standalone Muse Spark server config with DFlash2's kept ring."""
    draft = SimpleNamespace(
        architectures=["DFlash2DraftModel"],
        sliding_window=MUSE_DFLASH2["window"],
        num_key_value_heads=8,
    )
    spec = SimpleNamespace(
        draft_model_hf_config=draft,
        num_speculative_tokens=MUSE_DFLASH2["lookahead"] // 2,
    )
    return ckpt_config(
        kv_cache_block_size=64,
        num_kvcache_blocks=600,
        max_num_batched_tokens=4096,
        max_model_len=4096,
        pool_entries={"state": 8},
        state_checkpoint_interval_tokens=-1,
        state_checkpoint_demand=False,
        speculative_config=spec,
        dspark=SimpleNamespace(draft_window_state=None),
        enable_rapidserve=False,
        enable_dp_attention=False,
        tensor_parallel_size=4,
        decode_context_parallel_size=1,
    )


def test_a_kept_muse_ring_sets_the_configs_late_anchor_tokens():
    """The offload-only DFlash2 ring has no `state_rebuild`, yet its late
    window is the config's: `draft_window.late_anchor_tokens` returns 307 and
    `BlockManager` files late anchors from the same field."""
    from atom.spec_decode.draft_window import late_anchor_tokens

    config = _muse_dflash_config()
    assert config.state_rebuild is None
    assert late_anchor_tokens(config) == 307
    config.late_anchor_tokens = late_anchor_tokens(config)
    bm = make_block_manager(config, state_runtime=PAGED_COPY_RUNTIME)
    assert bm.late_anchor_tokens == 307 and bm.files_late_anchors is True


def test_the_block_manager_reads_the_config_late_window():
    """One decision (`Config.late_anchor_tokens`), not `state_rebuild`."""
    config = _late_config(0)
    config.late_anchor_tokens = 307
    bm = make_block_manager(config, state_runtime=PAGED_COPY_RUNTIME)
    assert bm.late_anchor_tokens == 307 and bm.files_late_anchors is True


def test_a_real_config_sets_late_anchor_tokens_in_post_init(monkeypatch):
    """`Config.__post_init__` fills `late_anchor_tokens` from the kept
    DFlash2 ring (`draft_window.late_anchor_tokens`), not the field default."""
    from transformers import PretrainedConfig

    from atom.config import SpeculativeConfig
    from tests.test_draft_kv_dtype import _llama

    monkeypatch.setattr(SpeculativeConfig, "_resolve_synthetic_acceptance", lambda s: 0)
    draft = PretrainedConfig(
        architectures=["DFlash2DraftModel"],
        model_type="muse_spark",
        sliding_window=MUSE_DFLASH2["window"],
        num_key_value_heads=8,
        dspark_target_layer_ids=[1, 2],
        dspark_noise_token_id=0,
    )
    config = _llama(
        monkeypatch,
        speculative_config=SpeculativeConfig(
            method="dspark",
            model="draft",
            num_speculative_tokens=MUSE_DFLASH2["lookahead"] // 2,
            draft_model_hf_config=draft,
        ),
        tensor_parallel_size=4,
        kv_cache_block_size=MUSE_DFLASH2["block_size"],
    )
    assert config.late_anchor_tokens == 307
