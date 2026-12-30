# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""CPU unit tests for `make_compress_plans` write/compress slice capacities.

Covers the three slicing modes (eager / decode-CUDAGraph / extend-shaped verify)
and the CUDAGraph invariance that lets the decode write grid shrink to
`running_bs * min(qlen, K_pool)` while keeping `[bs, running_bs)` padding rows
sentinel-filled. No GPU required — a fake CpuGpuBuffer backs the plan tensors.
"""

import importlib.util
import pathlib

import numpy as np
import pytest
import torch

# Load compress_plan.py directly by path: it has no atom imports (numpy+torch
# only), so this avoids triggering `atom.model_ops.__init__`, whose heavy
# import chain needs a full atom.config that the CPU test env stubs out.
_CP_PATH = (
    pathlib.Path(__file__).resolve().parent.parent
    / "atom/model_ops/v4_kernels/compress_plan.py"
)
_spec = importlib.util.spec_from_file_location("_compress_plan_under_test", _CP_PATH)
_cp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_cp)
make_compress_plans = _cp.make_compress_plans

# V4-Pro layer geometry: (ratio, is_overlap). CSA r=4 overlap (K_pool=8),
# HCA r=128 non-overlap (K_pool=128).
RATIOS_OVERLAP = [(4, True), (128, False)]
POSITION_COL = 2  # write/compress plan row = [ragged_id, batch_id, position, wlen]


def _k_pool(ratio, is_overlap):
    return (2 if is_overlap else 1) * ratio


class _FakeBuf:
    """Minimal CpuGpuBuffer stand-in: numpy-backed, `copy_to_gpu(n)` returns a
    from-base torch view (shares memory, so host writes are visible)."""

    def __init__(self, rows):
        # Pre-fill with a non-sentinel sentinel so we can prove the -1 fill ran.
        self.np = np.full((rows, 4), 7, dtype=np.int32)
        self._t = torch.from_numpy(self.np)

    def copy_to_gpu(self, n=None):
        return self._t if n is None else self._t[:n]


def _buffers(compress_rows=256, write_rows=256):
    return {
        ratio: {"compress": _FakeBuf(compress_rows), "write": _FakeBuf(write_rows)}
        for ratio, _ in RATIOS_OVERLAP
    }


def _uniform_decode(bs, qlen, ctx=100):
    extend = np.full(bs, qlen, dtype=np.int32)
    context = np.full(bs, ctx, dtype=np.int32)
    return extend, context


# ── eager path (running_bs=None) ────────────────────────────────────────────


def test_eager_compress_tight_write_full_buffer():
    extend, context = _uniform_decode(bs=5, qlen=4)
    bufs = _buffers(write_rows=200)
    plans = make_compress_plans(
        extend, context, RATIOS_OVERLAP, plan_buffers=bufs, extra_write=0
    )
    for ratio, _ in RATIOS_OVERLAP:
        p = plans[ratio]
        # compress slice is tight; write slice is the full buffer (legacy).
        assert p.compress_plan_gpu.shape[0] == p.num_compress
        assert p.write_plan_gpu.shape[0] == 200


# ── decode CUDAGraph path (running_bs set) ──────────────────────────────────


def test_decode_cg_slice_equals_graph_bs_times_bound():
    running_bs, qlen = 8, 4
    extend, context = _uniform_decode(bs=5, qlen=qlen)
    bufs = _buffers()
    plans = make_compress_plans(
        extend,
        context,
        RATIOS_OVERLAP,
        plan_buffers=bufs,
        running_bs=running_bs,
        max_q_len=qlen,
        extra_write=0,
    )
    for ratio, is_overlap in RATIOS_OVERLAP:
        p = plans[ratio]
        exp_ccap = running_bs * ((qlen + ratio - 1) // ratio)
        exp_wcap = running_bs * min(qlen, _k_pool(ratio, is_overlap))
        assert p.compress_plan_gpu.shape[0] == exp_ccap
        assert p.write_plan_gpu.shape[0] == exp_wcap


def test_decode_write_count_is_bs_times_bound():
    # For decode (qlen <= K_pool) every query token lands in the ring window,
    # so num_write is EXACTLY bs * min(qlen, K_pool) — content-independent.
    running_bs, qlen, bs = 8, 4, 5
    extend, context = _uniform_decode(bs=bs, qlen=qlen)
    plans = make_compress_plans(
        extend,
        context,
        RATIOS_OVERLAP,
        plan_buffers=_buffers(),
        running_bs=running_bs,
        max_q_len=qlen,
        extra_write=0,
    )
    for ratio, is_overlap in RATIOS_OVERLAP:
        assert plans[ratio].num_write == bs * min(qlen, _k_pool(ratio, is_overlap))


def test_decode_padding_region_is_sentinel():
    # The [n_write, cap) tail == the [bs, running_bs) padding seqs → all sentinel.
    running_bs, qlen, bs = 8, 4, 5
    extend, context = _uniform_decode(bs=bs, qlen=qlen)
    plans = make_compress_plans(
        extend,
        context,
        RATIOS_OVERLAP,
        plan_buffers=_buffers(),
        running_bs=running_bs,
        max_q_len=qlen,
        extra_write=0,
    )
    for ratio, _ in RATIOS_OVERLAP:
        p = plans[ratio]
        active = p.write_plan_gpu[: p.num_write, POSITION_COL]
        padding = p.write_plan_gpu[p.num_write :, POSITION_COL]
        assert (active >= 0).all(), "active write rows must carry real positions"
        assert (padding == -1).all(), "padding rows must be sentinel (position=-1)"


def test_decode_cg_invariant_across_real_bs():
    # Same (running_bs, qlen), different real bs → identical slice shapes. This is
    # the CUDAGraph capture/replay invariant: capture runs at bs==running_bs,
    # replay at bs<running_bs, both must dispatch the same-shaped kernel.
    running_bs, qlen = 16, 2
    shapes = {}
    for bs in (running_bs, 1, 7):
        extend, context = _uniform_decode(bs=bs, qlen=qlen)
        plans = make_compress_plans(
            extend,
            context,
            RATIOS_OVERLAP,
            plan_buffers=_buffers(),
            running_bs=running_bs,
            max_q_len=qlen,
            extra_write=0,
        )
        shapes[bs] = {
            r: (plans[r].compress_plan_gpu.shape[0], plans[r].write_plan_gpu.shape[0])
            for r, _ in RATIOS_OVERLAP
        }
    assert shapes[running_bs] == shapes[1] == shapes[7]


# ── empty fwd ─────────────────────────────────────────────────────────────


def test_empty_fwd_decode_cg_matches_caps_all_sentinel():
    running_bs, qlen = 8, 4
    extend = np.zeros(running_bs, dtype=np.int32)
    context = np.zeros(running_bs, dtype=np.int32)
    plans = make_compress_plans(
        extend,
        context,
        RATIOS_OVERLAP,
        plan_buffers=_buffers(),
        running_bs=running_bs,
        max_q_len=qlen,
        extra_write=0,
    )
    for ratio, is_overlap in RATIOS_OVERLAP:
        p = plans[ratio]
        assert p.num_write == 0 and p.num_compress == 0
        assert p.write_plan_gpu.shape[0] == running_bs * min(
            qlen, _k_pool(ratio, is_overlap)
        )
        assert (p.write_plan_gpu[:, POSITION_COL] == -1).all()


def test_empty_fwd_eager_compress_zero_write_full():
    extend = np.zeros(4, dtype=np.int32)
    context = np.zeros(4, dtype=np.int32)
    bufs = _buffers(write_rows=50)
    plans = make_compress_plans(
        extend, context, RATIOS_OVERLAP, plan_buffers=bufs, extra_write=0
    )
    for ratio, _ in RATIOS_OVERLAP:
        assert plans[ratio].compress_plan_gpu.shape[0] == 0
        assert plans[ratio].write_plan_gpu.shape[0] == 50


# ── extend-shaped verify path (explicit compress cap) ─────────────────────


def test_verify_explicit_compress_cap_write_full_buffer():
    extend, context = _uniform_decode(bs=3, qlen=2)
    bufs = _buffers(compress_rows=64, write_rows=64)
    cap = {4: 40, 128: 40}
    plans = make_compress_plans(
        extend,
        context,
        RATIOS_OVERLAP,
        plan_buffers=bufs,
        decode_capacity_per_ratio=cap,
        extra_write=0,
    )
    for ratio, _ in RATIOS_OVERLAP:
        p = plans[ratio]
        assert p.compress_plan_gpu.shape[0] == cap[ratio]  # explicit fixed cap
        assert p.write_plan_gpu.shape[0] == 64  # full buffer (legacy)


# ── per-ratio row content ─────────────────────────────────────────────────
#
# Every test above checks a COUNT. These check what is in the rows, which is
# what a shared row block would get wrong: the four columns are built once per
# call and only `window_len` is rewritten per ratio, so a plan published for one
# ratio must still carry that ratio's K after a later ratio has been built.


def _window_len(j_in_seq, k_pool):
    return max(0, k_pool - min(j_in_seq + 1, k_pool))


def _rows_carry_own_k(rows, extend, ratio, is_overlap):
    """Every row's `window_len` recomputed from its own (ragged_id, batch_id)."""
    cu = np.concatenate([[0], np.cumsum(extend)]).astype(np.int64)
    k_pool = _k_pool(ratio, is_overlap)
    for ragged_id, batch_id, _pos, wlen in rows:
        if ragged_id < 0:  # sentinel padding row
            continue
        j = int(ragged_id) - int(cu[int(batch_id)])
        assert wlen == _window_len(j, k_pool), (
            f"ratio={ratio}: row(ragged={ragged_id}, batch={batch_id}, j={j}) "
            f"has window_len={wlen}, expected {_window_len(j, k_pool)} for "
            f"K_pool={k_pool}"
        )


def test_each_ratio_publishes_its_own_window_len():
    # Ragged extend lens and a context long enough that both ratios have live
    # write rows; qlen > 1 so `j_in_seq` actually varies within a sequence.
    extend = np.array([6, 3, 5, 1], dtype=np.int32)
    context = np.array([600, 40, 271, 9], dtype=np.int32)
    bufs = _buffers(compress_rows=512, write_rows=512)
    plans = make_compress_plans(
        extend, context, RATIOS_OVERLAP, plan_buffers=bufs, extra_write=0
    )
    checked = 0
    for ratio, is_overlap in RATIOS_OVERLAP:
        p = plans[ratio]
        compress_rows = bufs[ratio]["compress"].np[: p.num_compress]
        _rows_carry_own_k(compress_rows, extend, ratio, is_overlap)
        checked += p.num_compress
        write_rows = bufs[ratio]["write"].np[: p.num_write]
        _rows_carry_own_k(write_rows, extend, ratio, is_overlap)
        checked += p.num_write
    # The two ratios must disagree somewhere, or the assertions above are vacuous.
    assert checked > 0
    assert _window_len(0, _k_pool(4, True)) != _window_len(0, _k_pool(128, False))


def test_extra_write_is_what_keeps_a_fwd_wider_than_its_pool_window():
    """A fwd must be able to retain every position it computed.

    `K_pool` is the read window, so retaining only that drops a fwd's own
    tokens the moment it is wider -- and it is the rejected drafts of a
    speculative round that go missing, exactly the ones the next round reads
    back into. Ratio 1 stands in for CSA2, whose `K_pool` is 1: V4's own 8 and
    128 are wider than any draft span, which is why this is invisible there.
    """
    qlen, ratio = 6, 1
    extend, context = _uniform_decode(bs=1, qlen=qlen, ctx=100)
    kept = {}
    for extra_write in (0, qlen - 1):
        bufs = {ratio: {"compress": _FakeBuf(64), "write": _FakeBuf(64)}}
        plan = make_compress_plans(
            extend,
            context,
            [(ratio, False)],
            plan_buffers=bufs,
            extra_write=extra_write,
        )[ratio]
        kept[extra_write] = sorted(
            int(p) for p in bufs[ratio]["write"].np[: plan.num_write, POSITION_COL]
        )
    # Without the slack only the pool window survives; with it, the whole fwd.
    assert kept[0] == [99]
    assert kept[qlen - 1] == [94, 95, 96, 97, 98, 99]


def test_graph_bs_and_decode_cap_mutually_exclusive():
    extend, context = _uniform_decode(bs=2, qlen=2)
    with pytest.raises(AssertionError):
        make_compress_plans(
            extend,
            context,
            RATIOS_OVERLAP,
            plan_buffers=_buffers(),
            running_bs=4,
            max_q_len=2,
            decode_capacity_per_ratio={4: 8, 128: 8},
            extra_write=0,
        )


@pytest.mark.parametrize("ratio", [1, 2])
@pytest.mark.parametrize("qlen", [1, 6])
def test_v41_full_plans_keep_addresses_and_clear_replay_tail(ratio, qlen):
    """Reuse the capture's actual storage across full/partial/empty batches."""
    capacity = 4
    bufs = {ratio: {name: _FakeBuf(64) for name in ("compress", "write")}}
    captured = None
    for count, start in [(capacity, 0), (capacity, 1), (1, 8), (0, 10)]:
        extend = np.full(count, qlen, dtype=np.int32)
        ends = np.full(count, start + qlen, dtype=np.int32)
        plan = make_compress_plans(
            extend,
            ends,
            [(ratio, False)],
            plan_buffers=bufs,
            running_bs=capacity,
            max_q_len=qlen,
            extra_write=qlen - 1,
        )[ratio]
        signature = (
            plan.compress_plan_gpu.shape,
            plan.compress_plan_gpu.data_ptr(),
            plan.write_plan_gpu.shape,
            plan.write_plan_gpu.data_ptr(),
        )
        if captured is None:
            captured = signature
        assert signature == captured
        assert plan.compress_plan_gpu.shape[0] == capacity * -(-qlen // ratio)
        assert plan.write_plan_gpu.shape[0] == capacity * qlen
        assert (plan.compress_plan_gpu[plan.num_compress :, POSITION_COL] == -1).all()
        assert (plan.write_plan_gpu[plan.num_write :, POSITION_COL] == -1).all()
        if ratio == 2 and qlen == 1:
            # Capturing at position zero must still record a nonzero dispatch;
            # the next step activates those same rows at the ratio-2 boundary.
            assert plan.num_compress == (count if start % 2 else 0)


# ── write_from: rows a rebuilding forward recomputes but must not write ──────


def test_write_from_drops_groups_the_cache_already_holds():
    """A request rebuilding its state from 256 below a hit at 512 compresses
    only the groups ending at or past the hit; the other keeps them all."""
    ratios = [(2, False)]
    extend = np.asarray([300, 300], dtype=np.int32)
    context = np.asarray([256 + 300, 300], dtype=np.int32)
    bufs = {2: {"compress": _FakeBuf(512), "write": _FakeBuf(512)}}
    plans = make_compress_plans(
        extend,
        context,
        ratios,
        plan_buffers=bufs,
        extra_write=0,
        write_from=np.asarray([512, 0], dtype=np.int32),
    )
    rows = bufs[2]["compress"].np[: plans[2].num_compress]
    first = rows[rows[:, 1] == 0][:, POSITION_COL]
    second = rows[rows[:, 1] == 1][:, POSITION_COL]
    # every group of the first ends at or past the hit, and none is lost there
    assert first.min() == 513 and len(first) == (556 - 512) // 2
    assert np.all((first + 1) % 2 == 0)
    assert len(second) == 150


def test_write_from_at_a_replay_end_drops_the_cached_prefix_boundaries():
    """A replaying seq must not write the boundaries of its cached prefix.

    seq0 replays `[24, 304)` with its hit ending at 256: its CSA boundaries at
    27..255 and HCA boundary 255 sit in shared cached blocks and must go; 259..
    and 383 are new. seq1 has no floor and keeps everything. The write plan is
    the same with and without a floor -- the replay needs every ring row.
    """
    extend = np.array([280, 64], dtype=np.int32)
    context = np.array([304, 512], dtype=np.int32)
    floor = np.array([256, 0], dtype=np.int32)
    plain_bufs = _buffers(512, 512)
    plain = make_compress_plans(
        extend, context, RATIOS_OVERLAP, plan_buffers=plain_bufs, extra_write=0
    )
    floored_bufs = _buffers(512, 512)
    floored = make_compress_plans(
        extend,
        context,
        RATIOS_OVERLAP,
        plan_buffers=floored_bufs,
        extra_write=0,
        write_from=floor,
    )

    def rows(bufs, plans, ratio):
        return bufs[ratio]["compress"].np[: plans[ratio].num_compress]

    for ratio, _ in RATIOS_OVERLAP:
        kept = rows(floored_bufs, floored, ratio)
        full = rows(plain_bufs, plain, ratio)
        expected = full[(full[:, 2] >= floor[full[:, 1]])]
        assert np.array_equal(kept, expected)
        assert (kept[kept[:, 1] == 0][:, 2] >= 256).all()
        assert floored[ratio].num_write == plain[ratio].num_write
    # CSA: seq0 keeps 259..303 (12 rows) and seq1 all 16 of 451..511.
    csa = rows(floored_bufs, floored, 4)
    assert int((csa[:, 1] == 0).sum()) == 12
    assert int((csa[:, 1] == 1).sum()) == 16
    # HCA: seq0's only boundary in range is 255, below the floor.
    assert int((rows(floored_bufs, floored, 128)[:, 1] == 0).sum()) == 0


def test_an_all_zero_write_from_drops_nothing():
    extend = np.array([6, 3], dtype=np.int32)
    context = np.array([600, 40], dtype=np.int32)
    a = make_compress_plans(
        extend, context, RATIOS_OVERLAP, plan_buffers=_buffers(), extra_write=0
    )
    b = make_compress_plans(
        extend,
        context,
        RATIOS_OVERLAP,
        plan_buffers=_buffers(),
        extra_write=0,
        write_from=np.zeros(2, dtype=np.int32),
    )
    for ratio, _ in RATIOS_OVERLAP:
        assert a[ratio].num_compress == b[ratio].num_compress


# ── moving a staged plan (`move_compress_plans`) ────────────────────────────


def test_a_moved_verify_plan_is_the_plan_staged_at_its_new_positions():
    """A verify's plans staged at one set of heads, then moved to the heads
    its verdict settles (`_settle_heads`), are what `make_compress_plans`
    stages at those heads: request 0 loses its ratio-4 boundary (99), request
    1's ratio-4 boundary moves from 43 to 127, where it gains a ratio-128
    one."""
    spec = 2
    extend = np.full(2, spec + 1, dtype=np.int32)

    def staged(context, buffers):
        return make_compress_plans(
            extend,
            context,
            RATIOS_OVERLAP,
            plan_buffers=buffers,
            extra_write=spec,
            running_bs=4,
            max_q_len=spec + 1,
        )

    # positions 98..100 and 42..44 -> 96..98 and 125..127
    moved_buffers, fresh_buffers = _buffers(), _buffers()
    plans = staged(np.array([101, 45], dtype=np.int32), moved_buffers)
    context = np.array([99, 128], dtype=np.int32)
    positions = np.concatenate([np.arange(end - spec - 1, end) for end in context])
    moved = _cp.move_compress_plans(plans, moved_buffers, positions)
    fresh = staged(context, fresh_buffers)
    assert [moved[ratio].num_compress for ratio, _ in RATIOS_OVERLAP] == [1, 1]
    for ratio, _ in RATIOS_OVERLAP:
        assert moved[ratio].num_compress == fresh[ratio].num_compress
        assert moved[ratio].num_write == fresh[ratio].num_write
        for kind, plan in (
            ("compress", fresh[ratio].compress_plan_gpu),
            ("write", fresh[ratio].write_plan_gpu),
        ):
            assert np.array_equal(
                moved_buffers[ratio][kind].np[: plan.shape[0]],
                fresh_buffers[ratio][kind].np[: plan.shape[0]],
            )


@pytest.mark.parametrize(
    ("positions", "refusal"),
    [
        ([1, 2], "a 3-row write plan cannot move 2 tokens"),
        ([1, 2, 3], "1 boundaries past a 0-row compress slice"),
    ],
)
def test_a_plan_that_cannot_move_in_place_is_refused(positions, refusal):
    """A prefill's tight grid fits its own tokens alone: a move of fewer
    tokens than its write rows is refused, and so is one that closes a group
    where positions 4..6 closed none (its compress slice is empty)."""
    buffers = _buffers()
    plans = make_compress_plans(
        np.array([3], dtype=np.int32),
        np.array([7], dtype=np.int32),
        RATIOS_OVERLAP,
        plan_buffers=buffers,
        extra_write=0,
    )
    with pytest.raises(ValueError, match=refusal):
        _cp.move_compress_plans(plans, buffers, np.array(positions))


def test_pow2_and_ratio1_fast_paths_key_rope_and_invalid_ratio():
    def _kr(n):
        a = np.full(n, 99, dtype=np.int64)
        t = torch.from_numpy(a)
        return type("_KR", (), {"np": a, "copy_to_gpu": lambda s, k=None: t[:k]})()

    def _check(plans, e, ctx, ratios, ex, w_from):
        for r, ov in ratios:
            kp, cr, wr, rag = r * (2 if ov else 1), [], [], 0
            for b, (q, cl) in enumerate(zip(e.tolist(), ctx.tolist())):
                for j in range(q):
                    pos = cl - q + j
                    row = [rag, b, pos, max(kp - 1 - j, 0)]
                    if (pos + 1) % r == 0 and (w_from is None or pos >= int(w_from[b])):
                        cr.append(row)
                    if pos + kp + ex >= cl:
                        wr.append(row)
                    rag += 1
            p, cnp = plans[r], plans[r].compress_plan_gpu.numpy()
            assert p.num_compress == len(cr) and p.num_write == len(wr)
            assert cnp[: len(cr)].tolist() == cr
            assert p.write_plan_gpu.numpy()[: len(wr)].tolist() == wr
            kr_exp = (cnp[:, 2].astype(np.int64) // r) * r
            assert np.array_equal(p.key_rope_positions_gpu.numpy(), kr_exp)

    ratios = [(1, False), (2, False), (3, False), (4, True), (8, False), (128, False)]
    ext, ctx = np.array([1, 5, 13, 7], np.int32), np.array([10, 520, 260, 15], np.int32)
    wf = np.array([0, 518, 256, 0], np.int32)
    for rbs, ql, ex, w_from in [(None, None, 0, wf), (8, 4, 3, None)]:
        e = np.full(4, ql, np.int32) if rbs else ext
        bs = {
            r: {"compress": _FakeBuf(256), "write": _FakeBuf(256), "key_rope": _kr(256)}
            for r, _ in ratios
        }
        plans = make_compress_plans(
            e,
            ctx,
            ratios,
            plan_buffers=bs,
            running_bs=rbs,
            max_q_len=ql,
            extra_write=ex,
            write_from=w_from,
        )
        _check(plans, e, ctx, ratios, ex, w_from)
        if rbs is not None:
            m_ctx = np.array([12, 519, 258, 14], np.int32)
            m_pos = np.concatenate(
                [np.arange(c - ql, c, dtype=np.int32) for c in m_ctx]
            )
            moved = _cp.move_compress_plans(plans, bs, m_pos, write_from=wf)
            _check(moved, e, m_ctx, ratios, ex, wf)
    sent, cb = np.array([-129, -128, -4, -1, 0, 1, 7, 127, 128], np.int32), _FakeBuf(9)
    cb.np[:, 2] = sent
    for r in (1, 2, 3, 4, 8, 128):
        b = _cp._stage_key_rope_positions({r: {"key_rope": _kr(9)}}, r, cb, 9)
        assert np.array_equal(b.np[:9], (sent.astype(np.int64) // r) * r)
    for bad in (0, -2):
        with pytest.raises(ValueError, match="compression ratio must be positive"):
            _cp._stage_key_rope_positions({bad: {"key_rope": _kr(1)}}, bad, cb, 1)
        with pytest.raises(ValueError, match="compression ratio must be positive"):
            _cp._boundary_rows(cb.np[:2], sent[:2], bad)
