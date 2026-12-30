# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""MiniMax-M3 lightning-indexer selection: the kernels, run on the device. The
launch policies above them, plain Python that needs the Triton stack but no GPU,
are tests/compile_only/test_minimax_m3_index_topk.py; it imports `TOPK` from here.

Anything asserted about a kernel is asserted against the op's definition rather
than against another kernel -- a comparison can only catch a defect the two
implementations do not share, and the second implementation was removed once
it lost.

Two tests break that rule on purpose:
`test_the_two_selectors_agree_where_the_dispatch_switches` and its prefill
counterpart `test_the_prefill_selectors_agree_where_the_dispatch_switches`.
Two selectors are
live again, chosen by row width, and the dispatch's whole claim is that the
cheaper one computes the same answer -- so agreement between them is the
property, not a stand-in for one.
"""

from __future__ import annotations

import pytest
import torch

from atom.model_ops.minimax_m3 import index_topk as m
from atom.model_ops.minimax_m3.index_topk import SPARSE_BLOCK_SIZE

TOPK = 16


# ---------------------------------------------------------------------------
# Kernel behaviour.
# ---------------------------------------------------------------------------
HEAD_DIM, INIT, LOCAL = 128, 0, 1


def _inputs(qlens, prefixes, heads, device):
    """One (q_len, prefix_len) pair per request: ragged and chunked by default."""
    batch = len(qlens)
    seqs = [p + q for q, p in zip(qlens, prefixes)]
    nblk = max(-(-s // SPARSE_BLOCK_SIZE) for s in seqs)
    total_q = sum(qlens)
    g = torch.Generator(device=device).manual_seed(total_q)
    i32 = {"dtype": torch.int32, "device": device}

    def randn(*shape):
        return (torch.randn(*shape, generator=g, device=device) * 0.3).to(
            torch.bfloat16
        )

    return {
        "idx_q": randn(total_q, heads, HEAD_DIM),
        "index_kv_cache": randn(batch * nblk, SPARSE_BLOCK_SIZE, HEAD_DIM),
        "block_table": torch.arange(batch * nblk, **i32).view(batch, nblk),
        "cu_seqlens_q": torch.tensor(
            [0, *torch.tensor(qlens).cumsum(0).tolist()], **i32
        ),
        "seq_lens": torch.tensor(seqs, **i32),
        "prefix_lens": torch.tensor(prefixes, **i32),
        "max_query_len": max(qlens),
        "max_seq_len": max(seqs),
        "topk": TOPK,
        "init_blocks": INIT,
        "local_blocks": LOCAL,
        "num_kv_heads": heads,
        "sm_scale": HEAD_DIM**-0.5,
    }


class TestForcedSelection:
    """A row with no more candidates than topk has only one right answer.

    Every block is in, so the emitted set must be exactly {0 .. valid-1} and
    sparse_ctx must be the row's causal length. That is checkable without a
    reference implementation, and it is the regime a short-prompt workload
    spends all of its time in.
    """

    @pytest.mark.parametrize(
        "qlens,prefixes",
        [
            ([1147] * 4, [0] * 4),  # whole prompt, uniform
            ([1100, 950, 1300, 890], [0] * 4),  # whole prompt, ragged
            ([600] * 4, [547] * 4),  # a middle chunk
            ([500, 600, 400, 700], [647, 580, 550, 600]),  # ragged and chunked
            ([128] * 4, [1019] * 4),  # the tail chunk
            ([1] * 4, [1146] * 4),  # a one-token chunk
        ],
    )
    def test_prefill(self, qlens, prefixes):
        from atom.model_ops.minimax_m3.index_topk import minimax_m3_index_topk

        kw = _inputs(qlens, prefixes, 1, "cuda")
        idx, _, sctx = minimax_m3_index_topk(**kw, emit_sparse_block_table=True)
        causal = torch.cat(
            [torch.arange(p + 1, p + n + 1) for n, p in zip(qlens, prefixes)]
        )
        self._check(idx, sctx, causal)

    @pytest.mark.parametrize("ctx", [1147, 1677, 2048])
    @pytest.mark.parametrize("q_per_req", [1, 4])
    def test_decode(self, ctx, q_per_req):
        from atom.model_ops.minimax_m3.index_topk import minimax_m3_index_topk_decode

        batch, heads = 4, 1
        kw = _inputs([q_per_req] * batch, [ctx - q_per_req] * batch, heads, "cuda")
        idx, _, sctx = minimax_m3_index_topk_decode(
            kw["idx_q"], kw["index_kv_cache"], kw["block_table"], kw["seq_lens"],
            ctx, TOPK, INIT, LOCAL, heads, kw["sm_scale"],
            emit_sparse_block_table=True, max_query_len=q_per_req,
        )  # fmt: skip
        causal = (
            torch.full((batch,), ctx - q_per_req).repeat_interleave(q_per_req)
            + torch.arange(q_per_req).repeat(batch) + 1
        )  # fmt: skip
        self._check(idx, sctx, causal)

    @staticmethod
    def _check(idx, sctx, causal):
        idx = idx.reshape(-1, idx.shape[-1]).cpu()
        sctx = sctx.reshape(-1).cpu()
        valid = torch.div(
            causal + SPARSE_BLOCK_SIZE - 1, SPARSE_BLOCK_SIZE, rounding_mode="floor"
        )
        forced = valid <= TOPK
        assert forced.any(), "the shape under test left the forced regime"
        for r in forced.nonzero().flatten().tolist():
            got = {int(v) for v in idx[r] if v >= 0}
            assert got == set(range(int(valid[r]))), f"row {r}"
            assert int(sctx[r]) == int(causal[r]), f"row {r} ctx"


def test_emitted_order_is_full_blocks_by_score_then_the_partial_tail():
    """sparse_bt order is the attention's accumulation order, so it is contract.

    Checked against the score the kernel itself produced, not against a second
    selector: the tail block is the only one that can be partial, so it has to
    land last however it scored.
    """
    import triton

    from atom.model_ops.minimax_m3 import index_topk as m

    qlens, prefixes, heads = [600] * 4, [547] * 4, 1
    kw = _inputs(qlens, prefixes, heads, "cuda")
    total_q, max_block = sum(qlens), triton.cdiv(kw["max_seq_len"], SPARSE_BLOCK_SIZE)
    score = torch.empty((heads, total_q, max_block), dtype=torch.float32, device="cuda")
    config = m._prefill_score_config(
        m.get_gfx_runtime(),
        kw["index_kv_cache"].dtype in m._FP8_DTYPES,
        kw["max_query_len"],
        max_block,
        len(qlens),
        heads,
        m._compute_units(kw["idx_q"].device.index),
    )
    q_tiles = triton.cdiv(kw["max_query_len"], config.block_size_q)
    cb = config.chunk_blocks
    m._index_block_score_kernel[(q_tiles, len(qlens) * heads, triton.cdiv(max_block, cb))](
        kw["idx_q"], kw["index_kv_cache"], score, kw["block_table"], kw["cu_seqlens_q"],
        kw["seq_lens"], kw["prefix_lens"], heads, HEAD_DIM, kw["sm_scale"], cb,
        *kw["idx_q"].stride(), *kw["index_kv_cache"].stride(), *score.stride(),
        kw["block_table"].stride(0), BLOCK_SIZE_Q=config.block_size_q,
        BLOCK_SIZE_K=SPARSE_BLOCK_SIZE, STORE_GROUP=config.store_group,
        PREFETCH_PAGES=config.prefetch_pages,
        POST_REDUCE_SCALE=config.post_reduce_scale,
        num_warps=config.num_warps, num_stages=config.num_stages,
    )  # fmt: skip
    idx, sbt, _ = m.minimax_m3_index_topk(**kw, emit_sparse_block_table=True)

    s, emitted, sbt = score[0].cpu(), idx[0].cpu(), sbt.cpu()
    causal = torch.cat(
        [torch.arange(p + 1, p + n + 1) for n, p in zip(qlens, prefixes)]
    )
    req = torch.cat([torch.full((n,), b) for b, n in enumerate(qlens)])
    bt = kw["block_table"].cpu()
    for r in range(0, total_q, 97):  # every row is the same assertion; sample
        valid = -(-int(causal[r]) // SPARSE_BLOCK_SIZE)
        if valid > TOPK:
            continue
        tail = (int(causal[r]) - 1) // SPARSE_BLOCK_SIZE
        want = sorted(
            (b for b in range(valid) if b != tail), key=lambda b: -float(s[r, b])
        ) + [tail]
        pages = m.PAGES_PER_SPARSE_BLOCK
        expect = [
            int(bt[int(req[r]), b]) * pages * heads + pj * heads
            for b in want
            for pj in range(pages)
        ]
        expect += [0] * (TOPK * pages - len(expect))
        assert [int(v) for v in sbt[r]] == expect, f"row {r}"
        assert {int(v) for v in emitted[r] if v >= 0} == set(want)


class TestMetadataRowBounds:
    """`MiniMaxM3SparseMetadata.n_valid_column_per_row`, and what it selects.

    The counts are `ceil(causal_len / SPARSE_BLOCK_SIZE)` repeated per index
    head; the selection they enable still owes the forced-regime answer.
    """

    @staticmethod
    def _want(causal, heads):
        valid = torch.div(
            causal + SPARSE_BLOCK_SIZE - 1, SPARSE_BLOCK_SIZE, rounding_mode="floor"
        )
        return valid.repeat(heads).to(torch.int32)

    @staticmethod
    def _dummy_slot_mapping():
        return torch.zeros(1, dtype=torch.int64, device="cuda")

    @pytest.mark.parametrize(
        "qlens,prefixes",
        [
            ([1147] * 4, [0] * 4),
            ([500, 600, 400, 700], [647, 580, 550, 600]),
        ],
    )
    @pytest.mark.parametrize("heads", [1, 2])
    def test_prefill_counts(self, qlens, prefixes, heads):
        from atom.model_ops.minimax_m3.sparse_attn import make_sparse_prefill_metadata

        kw = _inputs(qlens, prefixes, heads, "cuda")
        md = make_sparse_prefill_metadata(
            cu_seqlens_q=kw["cu_seqlens_q"],
            seq_lens=kw["seq_lens"],
            block_table=kw["block_table"],
            slot_mapping=self._dummy_slot_mapping(),
            max_query_len=kw["max_query_len"],
            max_seq_len=kw["max_seq_len"],
            num_prefills=len(qlens),
            num_prefill_tokens=sum(qlens),
            num_idx_heads=heads,
        )
        causal = torch.cat(
            [torch.arange(p + 1, p + n + 1) for n, p in zip(qlens, prefixes)]
        )
        assert torch.equal(md.n_valid_column_per_row.cpu(), self._want(causal, heads))

    @pytest.mark.parametrize("q_per_req", [1, 4])
    @pytest.mark.parametrize("heads", [1, 2])
    def test_decode_counts(self, q_per_req, heads):
        from atom.model_ops.minimax_m3.sparse_attn import make_sparse_decode_metadata

        batch, ctx = 4, 1677
        kw = _inputs([q_per_req] * batch, [ctx - q_per_req] * batch, heads, "cuda")
        md = make_sparse_decode_metadata(
            seq_lens=kw["seq_lens"],
            block_table=kw["block_table"],
            slot_mapping=self._dummy_slot_mapping(),
            max_seq_len=ctx,
            max_query_len=q_per_req,
            num_idx_heads=heads,
        )
        causal = (
            torch.full((batch,), ctx - q_per_req).repeat_interleave(q_per_req)
            + torch.arange(q_per_req).repeat(batch) + 1
        )  # fmt: skip
        assert torch.equal(md.n_valid_column_per_row.cpu(), self._want(causal, heads))

    @pytest.mark.parametrize("q_per_req", [1, 4])
    def test_narrow_rows_still_answer_with_the_bounds_published(self, q_per_req):
        """Publishing the bounds must not change the answer where they are unused.

        14 columns is under `_AITER_MIN_WIDTH_WITH_EMIT`, so Triton serves it
        with a tensor in hand that it never reads -- the common decode shape.
        """
        from atom.model_ops.minimax_m3 import index_topk as m
        from atom.model_ops.minimax_m3.sparse_attn import make_sparse_decode_metadata

        batch, heads, ctx = 4, 1, 1677
        kw = _inputs([q_per_req] * batch, [ctx - q_per_req] * batch, heads, "cuda")
        md = make_sparse_decode_metadata(
            seq_lens=kw["seq_lens"],
            block_table=kw["block_table"],
            slot_mapping=self._dummy_slot_mapping(),
            max_seq_len=ctx,
            max_query_len=q_per_req,
            num_idx_heads=heads,
        )
        idx, _, sctx = m.minimax_m3_index_topk_decode(
            kw["idx_q"], kw["index_kv_cache"], kw["block_table"], kw["seq_lens"],
            ctx, TOPK, INIT, LOCAL, heads, kw["sm_scale"],
            emit_sparse_block_table=True, max_query_len=q_per_req,
            n_valid_column_per_row=md.n_valid_column_per_row,
        )  # fmt: skip
        causal = (
            torch.full((batch,), ctx - q_per_req).repeat_interleave(q_per_req)
            + torch.arange(q_per_req).repeat(batch) + 1
        )  # fmt: skip
        TestForcedSelection._check(idx, sctx, causal)

    def test_empty_batch_publishes_nothing(self):
        from atom.model_ops.minimax_m3.sparse_attn import make_sparse_decode_metadata

        i32 = {"dtype": torch.int32, "device": "cuda"}
        md = make_sparse_decode_metadata(
            seq_lens=torch.empty(0, **i32),
            block_table=torch.empty((0, 4), **i32),
            slot_mapping=self._dummy_slot_mapping(),
            max_seq_len=0,
            num_idx_heads=2,
        )
        assert md.n_valid_column_per_row is None


class TestPerForwardHoist:
    """`n_valid_column_per_row_for_forward`, the plugins' stand-in for the field.

    One build per forward, no crosstalk between a hybrid batch's two phases,
    and -- the load-bearing one -- a new owner builds fresh, since that is what
    caching with no content key rests on.
    """

    class _Owner:
        """Stands in for a framework's per-forward metadata / batch object."""

    @staticmethod
    def _call(owner, phase, batch, total_q, heads, decode_max_q):
        from atom.model_ops.minimax_m3.index_topk import (
            n_valid_column_per_row_for_forward,
        )

        i32 = {"dtype": torch.int32, "device": "cuda"}
        if decode_max_q:
            lens = torch.full((batch,), 1677, **i32)
            starts = prefix = lens
        else:
            q = total_q // batch
            starts = torch.arange(0, total_q + 1, q, **i32)
            prefix = torch.zeros(batch, **i32)
        return n_valid_column_per_row_for_forward(
            owner,
            phase,
            starts,
            prefix,
            batch=batch,
            total_q=total_q,
            num_idx_heads=heads,
            decode_max_q=decode_max_q,
        )

    def test_second_layer_reads_the_first_layer_s_tensor(self):
        owner = self._Owner()
        first = self._call(owner, "decode", 4, 4, 2, 1)
        assert self._call(owner, "decode", 4, 4, 2, 1) is first

    def test_the_two_phases_of_one_batch_do_not_share(self):
        owner = self._Owner()
        decode = self._call(owner, "decode", 4, 4, 2, 1)
        prefill = self._call(owner, "prefill", 4, 512, 2, 0)
        assert decode is not prefill
        assert self._call(owner, "decode", 4, 4, 2, 1) is decode

    def test_a_new_forward_builds_new(self):
        first = self._call(self._Owner(), "decode", 4, 4, 2, 1)
        assert self._call(self._Owner(), "decode", 4, 4, 2, 1) is not first

    def test_an_owner_that_refuses_attributes_still_answers(self):
        class Slotted:
            __slots__ = ()

        owner = Slotted()
        got = self._call(owner, "decode", 4, 4, 2, 1)
        # Correct, just rebuilt per layer: 1677 keys is 14 blocks of 128.
        assert torch.equal(
            got.cpu(),
            torch.full((8,), -(-1677 // SPARSE_BLOCK_SIZE), dtype=torch.int32),
        )
        assert self._call(owner, "decode", 4, 4, 2, 1) is not got


def test_the_two_selectors_agree_where_the_dispatch_switches(monkeypatch):
    """Above the width threshold both paths must return the same selection.

    The dispatch claims only that aiter computes the same answer more cheaply,
    so agreement is the property. 262144 tokens is 2048 columns, the first
    width `_aiter_selector_wins` takes with emission on
    (`_AITER_MIN_WIDTH_WITH_EMIT`, in decode and prefill alike; prefill without
    emission switches at `_AITER_MIN_PREFILL_WIDTH`, exercised below).
    """
    from atom.model_ops.minimax_m3 import index_topk as m2
    from atom.model_ops.minimax_m3.sparse_attn import make_sparse_decode_metadata

    batch, heads, ctx = 2, 1, m2._AITER_MIN_WIDTH_WITH_EMIT * SPARSE_BLOCK_SIZE
    kw = _inputs([1] * batch, [ctx - 1] * batch, heads, "cuda")
    md = make_sparse_decode_metadata(
        seq_lens=kw["seq_lens"],
        block_table=kw["block_table"],
        slot_mapping=torch.zeros(1, dtype=torch.int64, device="cuda"),
        max_seq_len=ctx,
        max_query_len=1,
        num_idx_heads=heads,
    )

    def run(bounds):
        return m2.minimax_m3_index_topk_decode(
            kw["idx_q"], kw["index_kv_cache"], kw["block_table"], kw["seq_lens"],
            ctx, TOPK, INIT, LOCAL, heads, kw["sm_scale"],
            emit_sparse_block_table=True, max_query_len=1,
            n_valid_column_per_row=bounds,
        )  # fmt: skip

    # Spied so a declined aiter call (False -> Triton fallback) cannot make the
    # comparison pass with Triton on both sides.
    served = []
    original_select = m2._select_with_aiter

    def tracked_select(*a, **k):
        ok = original_select(*a, **k)
        served.append(ok)
        return ok

    monkeypatch.setattr(m2, "_select_with_aiter", tracked_select)

    ait_idx, ait_bt, ait_ctx = run(md.n_valid_column_per_row)
    aiter_served = bool(served) and all(served)
    assert aiter_served, "the bounds-enabled decode call was not served by aiter"
    served.clear()
    tri_idx, tri_bt, tri_ctx = run(None)
    assert not served, "the reference run must stay on Triton"
    rows = heads * batch
    assert torch.equal(
        torch.sort(ait_idx.reshape(rows, TOPK), dim=1).values,
        torch.sort(tri_idx.reshape(rows, TOPK), dim=1).values,
    )
    assert torch.equal(ait_ctx, tri_ctx)
    assert torch.equal(ait_bt, tri_bt)


@pytest.mark.parametrize(
    "width,emit,past_work_gate",
    [
        (m._AITER_MIN_PREFILL_WIDTH, False, False),
        (m._AITER_MIN_PREFILL_WIDTH + 252, False, False),
        (640, True, True),
        (m._AITER_MIN_WIDTH_WITH_EMIT, True, True),
    ],
)
@pytest.mark.arch("gfx950")  # the prefill aiter crossover is gfx950-only
def test_the_prefill_selectors_agree_where_the_dispatch_switches(
    monkeypatch, width, emit, past_work_gate
):
    """Prefill counterpart of the decode agreement test (valarLip review, #3788).

    At each prefill gate, the aiter selector must return the same selection as
    the Triton fallback -- the dispatch's only claim is that the cheaper one
    computes the same answer. Each gate is tested with the emission it governs:
    ``_AITER_MIN_PREFILL_WIDTH`` (512, and a ragged width past it) without
    emission, and with emission W640 and W2048 on a chunk whose rows * width
    just passes ``_AITER_MIN_CELLS_PER_CU`` per CU (~6.6K / ~2K rows on 256
    CUs) -- up to W2048 an emitting prefill at or below that work stays on
    Triton, so comparing it there would be vacuous. (Past W2048 an emitting
    prefill takes aiter at any row count; that route's agreement is covered
    by the wide-W bench in the PR, not here.)
    Ragged prefixes, and the page-16 SHUFFLE emitted table
    (``pages_per_block=8``, ``block_page_stride=8`` -- the
    ``minimax_m3_index_topk`` defaults).

    Restricted to gfx950, where the prefill gate lives (on gfx942/gfx1250 these
    shapes stay on Triton, so the comparison would be vacuous). The bounds-enabled
    run is spied to assert aiter actually served it, so a silent fall back to
    Triton cannot make the test pass for free. Scores can tie at a block boundary,
    so the primary assertion is the selected block-id SET per row (sorted), which
    a tie-break cannot change; the emitted table and sparse context match exactly.
    """

    from atom.model_ops.minimax_m3.index_topk import minimax_m3_index_topk
    from atom.model_ops.minimax_m3.sparse_attn import make_sparse_prefill_metadata

    bs = SPARSE_BLOCK_SIZE
    # Ragged q-lens and prefixes, every row exactly `width` valid blocks so the
    # prefill dispatch routes to aiter at this width.
    qlens = [8, 5, 11, 3]
    if past_work_gate:
        # Four ragged requests whose selector rows just pass the work gate.
        need = m._compute_units(0) * m._AITER_MIN_CELLS_PER_CU // width + 64
        qlens = [need // 4 + d for d in (40, -24, 8, -24)]
    prefixes = [width * bs - q for q in qlens]
    kw = _inputs(qlens, prefixes, 1, "cuda")
    md = make_sparse_prefill_metadata(
        cu_seqlens_q=kw["cu_seqlens_q"],
        seq_lens=kw["seq_lens"],
        block_table=kw["block_table"],
        slot_mapping=torch.zeros(sum(qlens), dtype=torch.int64, device="cuda"),
        max_query_len=kw["max_query_len"],
        max_seq_len=kw["max_seq_len"],
        num_prefills=len(qlens),
        num_prefill_tokens=sum(qlens),
        num_idx_heads=1,
    )

    served = []
    original_select = m._select_with_aiter

    def tracked_select(*a, **k):
        # Record whether aiter actually served the call: `_select_with_aiter`
        # returns False when aiter declines, and `_launch_select` then falls back
        # to Triton, so an attempted call alone is not service.
        ok = original_select(*a, **k)
        served.append(ok)
        return ok

    monkeypatch.setattr(m, "_select_with_aiter", tracked_select)

    ait = minimax_m3_index_topk(
        **kw,
        emit_sparse_block_table=emit,
        n_valid_column_per_row=md.n_valid_column_per_row,
    )
    aiter_served = bool(served) and all(served)
    assert aiter_served, "the bounds-enabled prefill call was not served by aiter"
    served.clear()
    tri = minimax_m3_index_topk(
        **kw, emit_sparse_block_table=emit, n_valid_column_per_row=None
    )
    assert not served, "the reference run must stay on Triton"

    ait_idx, tri_idx = (ait[0], tri[0]) if emit else (ait, tri)
    rows = ait_idx.reshape(-1, TOPK).shape[0]
    assert torch.equal(
        torch.sort(ait_idx.reshape(rows, TOPK), dim=1).values,
        torch.sort(tri_idx.reshape(rows, TOPK), dim=1).values,
    )
    if emit:
        assert torch.equal(ait[2], tri[2])  # sparse ctx
        assert torch.equal(ait[1], tri[1])  # emitted block table


@pytest.mark.parametrize(
    "S,heads,width",
    [
        (8, 2, 70),
        (1, 2, m._AITER_MIN_WIDTH_WITH_EMIT + 252),
        (8, 1, m._AITER_MIN_WIDTH_WITH_EMIT + 252),
    ],
)
def test_pad_rows_of_a_padded_step_emit_nothing_and_live_rows_are_unchanged(
    monkeypatch, S, heads, width
):
    """A decode step padded from 3 to 6 requests (pad rows length 0, a poisoned block
    table), on both selectors: a pad row emits context 0 and page 0 and never reads
    its table; a live row's context is the closed form of its selection. The wide
    case must actually be served by aiter's selector, and agree with Triton."""
    live_lens = [width * SPARSE_BLOCK_SIZE - 5, 300 + S, 9 * SPARSE_BLOCK_SIZE + S]
    batch, live = 6, len(live_lens)
    dev = "cuda"
    seq = torch.zeros(batch, dtype=torch.int32, device=dev)
    seq[:live] = torch.tensor(live_lens, dtype=torch.int32)
    table = torch.full((batch, width), 0x7FFFFFFF, dtype=torch.int32, device=dev)
    table[:live] = torch.randperm(10_000, device=dev)[: live * width].reshape(live, -1).int()  # fmt: skip
    total_q = batch * S
    score = torch.randn(heads, total_q, width, device=dev)
    nvalid = m.build_n_valid_column_per_row(
        seq, seq, batch=batch, total_q=total_q, num_idx_heads=heads, decode_max_q=S
    )

    served = []
    real, supported = m._small_k_selector()

    def served_by(*a):
        served.append(1)
        return real(*a)

    monkeypatch.setattr(m, "_small_k_selector", lambda: (served_by, supported))
    monkeypatch.setattr(m, "_AITER_SERVES", {})

    def run(bounds):
        topk_idx = torch.empty((heads, total_q, TOPK), dtype=torch.int32, device=dev)
        (sbt, sctx), args = m._alloc_emit(total_q, heads, TOPK, table, True, dev, 1)
        m._launch_select(
            score, topk_idx, seq, seq, batch, TOPK, 0, 1, table, (sbt, sctx, *args[2:]),
            heads, rows_per_req=S, decode_max_q=S,
            block_size_k=m.DECODE_TOPK_BLOCK_SIZE_K, num_warps=m.DECODE_TOPK_NUM_WARPS,
            emit=True, block_page_stride=1, n_valid_column_per_row=bounds,
            pages_per_block=1,
        )  # fmt: skip
        return topk_idx, sbt, sctx

    tri_idx, tri_bt, tri_ctx = run(None)
    assert not served
    ait_idx, ait_bt, ait_ctx = run(nvalid)
    assert bool(served) == (width >= m._AITER_MIN_WIDTH_WITH_EMIT)
    rows = heads * total_q
    assert torch.equal(
        torch.sort(ait_idx.reshape(rows, TOPK), dim=1).values,
        torch.sort(tri_idx.reshape(rows, TOPK), dim=1).values,
    )
    for bt, ctx in ((tri_bt, tri_ctx), (ait_bt, ait_ctx)):
        n = live * S * heads
        # live rows (token-major, head-minor): the closed form of the context
        for r in range(live * S):
            b, t = divmod(r, S)
            causal = live_lens[b] - S + t + 1
            last = (causal - 1) // SPARSE_BLOCK_SIZE
            want = (min(TOPK, last + 1) - 1) * SPARSE_BLOCK_SIZE + causal - last * SPARSE_BLOCK_SIZE  # fmt: skip
            assert ctx[r * heads : (r + 1) * heads].tolist() == [want] * heads
        # pad rows: nothing, and no poisoned page id got out
        assert int(ctx[n:].abs().max()) == 0 and int(bt[n:].abs().max()) == 0
        assert int(bt[:n].max()) < 10_000 * 8 * heads
    assert torch.equal(ait_ctx, tri_ctx) and torch.equal(ait_bt, tri_bt)


@pytest.mark.parametrize(
    "q_len,prefix_len,heads",
    [
        (4104, 238336, 1),
        (16384, 65536, 4),
        (32768, 49152, 4),
    ],
)
@pytest.mark.arch("gfx1250")  # gfx1250 wave32 selector regression
def test_gfx1250_wave32_selector_matches_prefill_fallback(
    monkeypatch, q_len, prefix_len, heads
):
    m._small_k_selector()

    kw = _inputs([q_len], [prefix_len], heads, "cuda")
    bounds = m.build_n_valid_column_per_row(
        kw["cu_seqlens_q"],
        kw["prefix_lens"],
        batch=1,
        total_q=q_len,
        num_idx_heads=heads,
        decode_max_q=0,
    )
    used_aiter = False
    original_select = m._select_with_aiter

    def tracked_select(*args, **kwargs):
        # Served, not merely attempted: a declined call returns False and falls
        # back to Triton.
        nonlocal used_aiter
        used_aiter = original_select(*args, **kwargs)
        return used_aiter

    monkeypatch.setattr(m, "_select_with_aiter", tracked_select)
    candidate = m.minimax_m3_index_topk(
        **kw,
        emit_sparse_block_table=True,
        n_valid_column_per_row=bounds,
    )
    assert used_aiter

    fallback = m.minimax_m3_index_topk(
        **kw,
        emit_sparse_block_table=True,
        n_valid_column_per_row=None,
    )
    assert all(torch.equal(a, b) for a, b in zip(candidate, fallback))


@pytest.mark.arch("gfx1250")  # gfx1250 page-128 selector regression
def test_page128_prefill_emit_uses_aiter_or_fallback_without_parallel_workspace(
    monkeypatch,
):
    """MXFP4's one-page output is too small to alias as parallel-topk workspace."""

    rows, width = 4096, 1280
    dev = "cuda"
    score = torch.randn((1, rows, width), device=dev)
    row_starts = torch.tensor([0, rows], dtype=torch.int32, device=dev)
    prefix = width * SPARSE_BLOCK_SIZE - rows
    row_prefix = torch.tensor([prefix], dtype=torch.int32, device=dev)
    block_table = torch.arange(width, dtype=torch.int32, device=dev)[None, :]
    bounds = m.build_n_valid_column_per_row(
        row_starts,
        row_prefix,
        batch=1,
        total_q=rows,
        num_idx_heads=1,
        decode_max_q=0,
    )

    def run(n_valid):
        topk_idx = torch.empty((1, rows, TOPK), dtype=torch.int32, device=dev)
        (sparse_bt, sparse_ctx), emit_args = m._alloc_emit(
            rows, 1, TOPK, block_table, True, dev, pages_per_block=1
        )
        m._launch_select(
            score,
            topk_idx,
            row_starts,
            row_prefix,
            1,
            TOPK,
            INIT,
            LOCAL,
            block_table,
            emit_args,
            1,
            rows_per_req=rows,
            decode_max_q=0,
            block_size_k=m._prefill_topk_block_size_k(width),
            num_warps=m.PREFILL_TOPK_NUM_WARPS,
            emit=True,
            block_page_stride=1,
            n_valid_column_per_row=n_valid,
            pages_per_block=1,
        )
        return topk_idx, sparse_bt, sparse_ctx

    aiter_out = run(bounds)
    monkeypatch.setattr(
        m,
        "_launch_parallel_prefill_selector",
        lambda *args, **kwargs: pytest.fail(
            "page-128 output cannot provide parallel-selector workspace"
        ),
    )
    fallback_out = run(None)
    assert all(torch.equal(a, b) for a, b in zip(aiter_out, fallback_out))


@pytest.mark.parametrize("heads", [1, 4])
@pytest.mark.parametrize("strided_q", [False, True])
@pytest.mark.parametrize("cache_dtype", [torch.bfloat16, torch.float8_e4m3fn])
@pytest.mark.parametrize(
    "qlens,prefixes,q_zero",
    [
        ([1], [128], False),
        ([129, 17, 0], [127, 4096, 0], False),
        ([257], [4096], True),
        ([1703, 717], [120832, 114432], False),
        ([640] * 4, [32256] * 4, False),
        ([2517], [102784], False),
        ([2858], [501632], False),
        ([4104], [238336], False),
        ([2331], [343936], True),
        ([2858, 2331], [501632, 343936], False),
    ],
)
@pytest.mark.arch("gfx1250")  # gfx1250 launch-policy regression
def test_prefill_launch_policy_preserves_scores_and_selection(
    monkeypatch, heads, strided_q, cache_dtype, qlens, prefixes, q_zero
):
    """Compare the tuned launch with `_default_prefill_score_config`'s launch."""
    import triton

    kw = _inputs(qlens, prefixes, heads, "cuda")
    q = kw["idx_q"]
    if strided_q:
        storage = torch.empty(
            (q.shape[0], heads * 2, HEAD_DIM), dtype=q.dtype, device=q.device
        )
        storage[:, 1 : heads + 1].copy_(q)
        q = storage[:, 1 : heads + 1]
        kw["idx_q"] = q
    if q_zero:
        q.zero_()
    cache = kw["index_kv_cache"].to(cache_dtype)
    kw["index_kv_cache"] = cache
    # Check that logical and physical page ids are not accidentally conflated.
    kw["block_table"] = torch.randperm(
        cache.shape[0], dtype=torch.int32, device=q.device
    ).reshape(kw["block_table"].shape)
    total_q = sum(qlens)
    max_block = triton.cdiv(kw["max_seq_len"], SPARSE_BLOCK_SIZE)
    valid_counts = torch.cat(
        [
            (torch.arange(length, device=q.device) + prefix + SPARSE_BLOCK_SIZE)
            // SPARSE_BLOCK_SIZE
            for length, prefix in zip(qlens, prefixes)
        ]
    )
    valid = (
        torch.arange(max_block, device=q.device)[None, None, :]
        < valid_counts[None, :, None]
    ).expand(heads, -1, -1)

    def score(block_q, chunk, warps, stages, kernel_config):
        q_tiles = triton.cdiv(kw["max_query_len"], block_q)
        store_group, prefetch_pages, post_reduce_scale = kernel_config
        result = torch.full((heads, total_q, max_block), float("nan"), device=q.device)
        m._index_block_score_kernel[
            (q_tiles, len(qlens) * heads, triton.cdiv(max_block, chunk))
        ](
            q,
            cache,
            result,
            kw["block_table"],
            kw["cu_seqlens_q"],
            kw["seq_lens"],
            kw["prefix_lens"],
            heads,
            HEAD_DIM,
            kw["sm_scale"],
            chunk,
            *q.stride(),
            *cache.stride(),
            *result.stride(),
            kw["block_table"].stride(0),
            BLOCK_SIZE_Q=block_q,
            BLOCK_SIZE_K=SPARSE_BLOCK_SIZE,
            STORE_GROUP=store_group,
            PREFETCH_PAGES=prefetch_pages,
            POST_REDUCE_SCALE=post_reduce_scale,
            num_warps=warps,
            num_stages=stages,
        )
        return result

    arch, is_fp8 = m.get_gfx_runtime(), cache_dtype in m._FP8_DTYPES
    policy_args = (
        arch,
        is_fp8,
        kw["max_query_len"],
        max_block,
        len(qlens),
        heads,
        m._compute_units(q.device.index),
    )
    old_config = m._prefill_policy._default_prefill_score_config(*policy_args)
    score_config = m._prefill_score_config(*policy_args)
    kernel_config = (
        score_config.store_group,
        score_config.prefetch_pages,
        score_config.post_reduce_scale,
    )
    old_score = score(
        old_config.block_size_q,
        old_config.chunk_blocks,
        old_config.num_warps,
        old_config.num_stages,
        (
            old_config.store_group,
            old_config.prefetch_pages,
            old_config.post_reduce_scale,
        ),
    )
    new_score = score(
        score_config.block_size_q,
        score_config.chunk_blocks,
        score_config.num_warps,
        score_config.num_stages,
        kernel_config,
    )
    torch.cuda.synchronize()
    assert torch.isfinite(old_score[valid]).all()
    assert torch.equal(old_score[valid], new_score[valid])

    # Exercise the production wrapper too; do not validate only a raw launch.
    parallel_launches = []
    real_parallel_launch = m._launch_parallel_prefill_selector

    def tracked_parallel_launch(*args, **kwargs):
        parallel_launches.append(1)
        return real_parallel_launch(*args, **kwargs)

    monkeypatch.setattr(m, "_launch_parallel_prefill_selector", tracked_parallel_launch)
    new_outputs = m.minimax_m3_index_topk(**kw, emit_sparse_block_table=True)
    if qlens == [2858, 2331] and heads == 1:
        assert parallel_launches
    expect_parallel = m._parallel_prefill_selector_wins(
        arch=arch,
        width=max_block,
        query_rows=total_q,
        compute_units=m._compute_units(q.device.index),
        emit=True,
        topk=TOPK,
        num_idx_heads=heads,
        decode_max_q=0,
        pages_per_block=m.PAGES_PER_SPARSE_BLOCK,
    )
    assert bool(parallel_launches) is expect_parallel
    with monkeypatch.context() as patch:
        patch.setattr(
            m,
            "_prefill_score_config",
            m._prefill_policy._default_prefill_score_config,
        )
        patch.setattr(m, "_parallel_prefill_selector_wins", lambda **kwargs: False)
        old_outputs = m.minimax_m3_index_topk(**kw, emit_sparse_block_table=True)
    torch.cuda.synchronize()
    for old_output, new_output in zip(old_outputs, new_outputs):
        assert torch.equal(old_output, new_output)


@pytest.mark.parametrize("q_zero", [False, True])
@pytest.mark.parametrize(
    "q_len,prefix_len",
    [(2369, 95_935), (2517, 102_784), (2688, 128_384)],
)
@pytest.mark.arch("gfx1250")  # gfx1250 #341 launch regression
def test_gfx1250_issue_341_tp4_launch_is_bit_exact(
    monkeypatch, q_zero, q_len, prefix_len
):
    """The measured #341 launch changes only geometry, including tie-heavy rows."""
    kw = _inputs([q_len], [prefix_len], 1, "cuda")
    kw["index_kv_cache"] = kw["index_kv_cache"].to(torch.float8_e4m3fn)
    if q_zero:
        kw["idx_q"].zero_()

    tuned = m.minimax_m3_index_topk(**kw, emit_sparse_block_table=True)
    with monkeypatch.context() as patch:
        patch.setattr(
            m,
            "_prefill_score_config",
            m._prefill_policy._default_prefill_score_config,
        )
        previous = m.minimax_m3_index_topk(**kw, emit_sparse_block_table=True)
    torch.cuda.synchronize()
    assert all(torch.equal(a, b) for a, b in zip(tuned, previous))


@pytest.mark.parametrize("cache", ["bf16", "fp8"])
@pytest.mark.parametrize(
    "prefix", [0, m._AITER_MIN_WIDTH_WITH_EMIT * SPARSE_BLOCK_SIZE]
)
def test_chunks_scored_into_one_stale_workspace_select_as_fresh_buffers(cache, prefix):
    """A long prefill's chunks share one workspace, poisoned between them; both
    selectors (the prefix decides which) must return what fresh buffers give."""
    from atom.model_ops.sparse_indexer_chunk import LogitsWorkspace

    heads, chunk, chunks = 2, 256, 3
    width = -(-(prefix + chunks * chunk) // SPARSE_BLOCK_SIZE)
    ws = LogitsWorkspace(heads * chunk * width, "cuda")
    fp8 = (
        torch.float8_e4m3fnuz
        if m.get_gfx_runtime() == "gfx942"
        else torch.float8_e4m3fn
    )
    for i in range(chunks):
        kw = _inputs([chunk], [prefix + i * chunk], heads, "cuda")
        if cache == "fp8":
            kw["index_kv_cache"] = kw["index_kv_cache"].to(fp8)
        kw["n_valid_column_per_row"] = m.build_n_valid_column_per_row(
            kw["cu_seqlens_q"],
            kw["prefix_lens"],
            batch=1,
            total_q=chunk,
            num_idx_heads=heads,
            decode_max_q=0,
        )
        want = m.minimax_m3_index_topk(**kw, emit_sparse_block_table=True)
        ws.logits(1, ws.capacity).fill_(float("inf"))
        got = m.minimax_m3_index_topk(
            **kw, emit_sparse_block_table=True, score_workspace=ws
        )
        torch.cuda.synchronize()
        for fresh, reused in zip(want, got):
            assert torch.equal(fresh, reused)


def test_a_chunk_scored_into_the_workspace_allocates_no_score_buffer():
    """The per-chunk growth itself: a wider second chunk must not allocate its scores."""
    from atom.model_ops.sparse_indexer_chunk import LogitsWorkspace

    heads, chunk, prefix = 2, 256, m._AITER_MIN_WIDTH * SPARSE_BLOCK_SIZE
    width = -(-(prefix + 2 * chunk) // SPARSE_BLOCK_SIZE)
    ws = LogitsWorkspace(heads * chunk * width, "cuda")
    first, second = (
        _inputs([chunk], [prefix + i * chunk], heads, "cuda") for i in (0, 1)
    )
    m.minimax_m3_index_topk(**first, score_workspace=ws)  # compiles outside the window
    torch.cuda.synchronize()
    before = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    m.minimax_m3_index_topk(**second, score_workspace=ws)
    torch.cuda.synchronize()
    # a fresh score buffer alone is heads * chunk * width fp32
    assert torch.cuda.max_memory_allocated() - before < heads * chunk * width * 4
