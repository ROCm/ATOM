# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The one-wave-a-row block selector (gfx1250, ATOM_MINIMAX_M3_FLY_BLOCK_TOPK) against an exact reference: the 16
best columns by score, then by the larger column, in that order, with the forced columns first and -1 past a
row's live ones. Rows of one to several windows, ragged and empty, with random, tied, sorted and flat scores.
The block table it writes on the way is the one ATOM's own launch makes of the ids. Where it stands in for aiter's
selector, equal scores at the 16th place included, the ids are that one's, and `_launch_select` writes the same bytes
with the switch as without. On contexts of up to 1M tokens the whole indexer is held against aiter's fused scorer +
top-16, whose place the scorer and this selector take there."""

import itertools

import pytest
import torch

if not torch.cuda.is_available():
    pytest.skip("runs the gfx1250 selector; needs a GPU", allow_module_level=True)

from aiter.jit.utils.chip_info import get_gfx_runtime

if get_gfx_runtime() != "gfx1250":
    pytest.skip("the one-wave selector is gfx1250's", allow_module_level=True)

from atom.extensions import load_extensions
from atom.model_ops.minimax_m3 import index_topk
from atom.models.minimax_m3.mono.gfx1250 import block_topk as selector

load_extensions()  # ATOM_EXTENSIONS names the extension, if one provides the scorer

BlockTable, block_topk, writes_table = (
    selector.BlockTable,
    selector.block_topk,
    selector.writes_table,
)

ROWS = 1500


def make_scores(kind, width, g):
    x = torch.randn(ROWS, width, generator=g, device="cuda")
    column = torch.arange(width, device="cuda", dtype=torch.float32)
    if kind == "tied":
        return (x * 4).round() / 4  # -0 and +0 included
    if kind == "few":  # a few ones, then ties at 0 and -0
        return torch.where(x > 2.5, 1.0, torch.where(x < -1, -0.0, 0.0))
    if kind == "rising":
        return column.expand(ROWS, width).clone()
    if kind == "flat":
        return torch.zeros_like(x)
    if kind == "lanes":  # most of a row's best with three of the wave's lanes
        return x + 3.0 * ((column // 4) % 32 < 3)
    return x + column / width  # later blocks score higher, as real ones do


def reference(scores, lens, init, local):
    width = scores.shape[1]
    column = torch.arange(width, device="cuda")[None]
    bits = (scores + 0.0).view(torch.int32)  # -0 is 0
    key = (bits ^ ((bits >> 31) & 0x7FFFFFFF)).long()
    live = lens.clamp(0, width)[:, None].long()
    key = key.masked_fill(column < init, 1 << 41)
    key = key.masked_fill(column >= live - local, 1 << 40)
    key = key.masked_fill(column >= live, -(1 << 41))
    best = (key * (1 << 16) + column).topk(16, dim=1).indices
    rank = torch.arange(16, device="cuda")[None]
    return best.masked_fill(rank >= live, -1).int()


@pytest.mark.parametrize("kind", ["scores", "tied", "few", "rising", "flat"])
@pytest.mark.parametrize("width", [16, 37, 256, 801, 1024, 1300, 4096, 8191, 8192])
def test_matches_the_exact_selection(width, kind):
    g = torch.Generator(device="cuda").manual_seed(width)
    scores = make_scores(kind, width, g)
    lens = torch.randint(0, width + 1, (ROWS,), generator=g, device="cuda").int()
    lens[::3] = width
    lens[1::97] = -5  # a pad row
    for init, local in ((0, 1), (0, 0), (2, 3)):
        out = torch.full((ROWS + 2, 16), 77, dtype=torch.int32, device="cuda")
        assert block_topk(scores, lens, out[:ROWS], init, local)
        torch.cuda.synchronize()
        assert torch.equal(out[:ROWS], reference(scores, lens, init, local))
        assert (out[ROWS:] == 77).all()


@pytest.mark.parametrize("kind", ["scores", "lanes", "tied", "rising", "flat"])
@pytest.mark.parametrize("width", [256, 700, 1100, 1536, 1800, 3300])
def test_rows_that_end_anywhere_in_the_window(width, kind):
    """Rows of one launch that end at, just before and just behind every 128th column: a row does no work for the
    columns past its end, where the buffer still holds other rows' scores, here larger ones than its own.
    """
    g = torch.Generator(device="cuda").manual_seed(width + 2)
    edges = torch.arange(0, width + 128, 128, device="cuda")[:, None]
    ends = (edges + torch.tensor([-1, 0, 1, 2, 18], device="cuda")).flatten()
    lens = ends.clamp(0, width).repeat(ROWS // len(ends) + 1)[:ROWS].int()
    scores = make_scores(kind, width, g)
    past = torch.arange(width, device="cuda")[None] >= lens[:, None]
    scores[past] = float("inf")
    for init, local in ((0, 1), (0, 0), (2, 3)):
        out = torch.full((ROWS, 16), 77, dtype=torch.int32, device="cuda")
        assert block_topk(scores, lens, out, init, local)
        torch.cuda.synchronize()
        assert torch.equal(out, reference(scores, lens, init, local)), (init, local)


@pytest.mark.parametrize("kind", ["scores", "tied", "few", "rising", "flat"])
@pytest.mark.parametrize(
    "width", [37, 64, 256, 512, 801, 802, 803, 1024, 1300, 2000, 4096]
)
def test_by_chunk_is_aiters_selection(width, kind):
    """As ATOM calls aiter's selector, the last live block forced, and with other pins. Its launch ends a row's
    buffer at the width, and a read across that end can lose a score: where no block is forced over it, the row
    gets whole vectors."""
    from aiter.ops.flydsl.topk.topk_per_row_small_k import topk_per_row_small_k

    g = torch.Generator(device="cuda").manual_seed(width + 1)
    scores = make_scores(kind, width, g)
    lens = torch.randint(0, width + 1, (ROWS,), generator=g, device="cuda").int()
    lens[::3] = width
    whole = torch.nn.functional.pad(scores, (0, -width % 4))
    moved = 0
    for init, local in ((0, 1), (0, 0), (0, 5), (3, 1)):
        got, want = (
            torch.full((ROWS, 16), 77, dtype=torch.int32, device="cuda")
            for _ in range(2)
        )
        topk_per_row_small_k(scores if local else whole, lens, want, 16, init, local)
        assert block_topk(scores, lens, got, init, local, by_chunk=True)
        torch.cuda.synchronize()
        assert torch.equal(got, want), (init, local)
        moved += int((want != reference(scores, lens, init, local)).any(1).sum())
    if kind in ("tied", "few", "flat") and width >= 512:
        assert moved  # rows where the larger column is not what aiter takes


@pytest.mark.parametrize("later_ties", [False, True])
@pytest.mark.parametrize("width", [300, 700, 1100])
def test_launch_select_writes_the_same_bytes(monkeypatch, width, later_ties):
    """A prefill's selection and block table, with the switch and without: 3 requests, 4 heads, tied scores.
    ``later_ties`` has the later block, as the fused op would."""
    g = torch.Generator(device="cuda").manual_seed(width)
    heads, queries = 4, 4300
    starts = torch.tensor([0, 1700, 3000, queries], dtype=torch.int32, device="cuda")
    prefix = torch.tensor([width * 128 - 1700, 0, 40 * 128], device="cuda").int()
    lens = torch.empty(heads, queries, dtype=torch.int32, device="cuda")
    for r in range(3):
        at = torch.arange(int(starts[r + 1] - starts[r]), device="cuda")
        lens[:, starts[r] : starts[r + 1]] = (prefix[r] + at + 128) // 128
    x = torch.randn(heads, queries, width, generator=g, device="cuda")
    scores = (x * 4).round() / 4
    blocks = torch.randint(0, 5000, (3, width), generator=g, device="cuda").int()

    def run(on, later=False):
        serves = selector if on else None
        monkeypatch.setattr(index_topk, "_fly_block_topk", lambda topk: serves)
        ids = torch.full((heads, queries, 16), -9, dtype=torch.int32, device="cuda")
        table = torch.full((heads * queries, 16), -9, dtype=torch.int32, device="cuda")
        tokens = torch.full((heads * queries,), -9, dtype=torch.int32, device="cuda")
        index_topk._launch_select(
            scores,
            ids,
            starts,
            prefix,
            3,
            16,
            0,
            1,
            blocks,
            (table, tokens, width, 16),
            heads,
            rows_per_req=1700,
            decode_max_q=0,
            block_size_k=256,
            num_warps=4,
            emit=True,
            block_page_stride=1,
            n_valid_column_per_row=lens.view(-1),
            pages_per_block=1,
            later_ties=later,
        )
        torch.cuda.synchronize()
        return ids, table, tokens

    got = run(True, later_ties)
    if later_ties:
        exact = reference(scores.view(-1, width), lens.view(-1), 0, 1)
        assert torch.equal(got[0].view(-1, 16), exact)
        return
    for a, b in zip(got, run(False)):
        assert torch.equal(a, b)


def test_the_switch(monkeypatch):
    for on, topk, want in (("1", 16, selector), ("1", 8, None), ("0", 16, None)):
        monkeypatch.setenv("ATOM_MINIMAX_M3_FLY_BLOCK_TOPK", on)
        index_topk._fly_block_topk.cache_clear()
        assert index_topk._fly_block_topk(topk) is want
    index_topk._fly_block_topk.cache_clear()


@pytest.mark.parametrize("local", [1, 0])
@pytest.mark.parametrize("requests", [1, 3, 32])
def test_writes_the_table_the_emission_writes(requests, local):
    """Requests of different query and prefix lengths (one of them without a query), four heads."""
    g = torch.Generator(device="cuda").manual_seed(requests)
    heads, stride, width = 4, 3, 700
    queries = torch.randint(1, 60, (requests,), generator=g, device="cuda")
    prefix = torch.randint(0, width * 128 - 60, (requests,), generator=g, device="cuda")
    if requests > 1:
        queries[1], prefix[0] = 0, 0
    starts = torch.cat([queries.new_zeros(1), queries.cumsum(0)]).int()
    prefix, total = prefix.int(), int(queries.sum())
    pad = 5  # rows of a padded step past its requests: left alone
    rows = heads * (total + pad)
    lens = torch.zeros(heads, total + pad, dtype=torch.int32, device="cuda")
    for r in range(requests):
        at = torch.arange(int(queries[r]), device="cuda")
        lens[:, starts[r] : starts[r + 1]] = (prefix[r] + at + 128) // 128
    scores = torch.randn(rows, width, generator=g, device="cuda")
    pages = torch.randint(0, 5000, (requests, width + 3), generator=g, device="cuda")
    ids = torch.empty(rows, 16, dtype=torch.int32, device="cuda")

    def buffers():
        table = torch.full((rows, 16), -9, dtype=torch.int32, device="cuda")
        return table, torch.full((rows,), -9, dtype=torch.int32, device="cuda")

    got, got_tokens = buffers()
    table = BlockTable(
        starts, prefix, pages.int(), got, got_tokens, heads, stride * heads
    )
    assert writes_table(table, rows, width)
    assert block_topk(scores, lens.view(-1), ids, 0, local, table)
    torch.cuda.synchronize()
    assert torch.equal(ids, reference(scores, lens.view(-1), 0, local))

    want, want_tokens = buffers()
    index_topk._launch_sparse_block_table_emit(
        ids.view(heads, total + pad, 16),
        row_starts=starts,
        row_prefix=prefix,
        batch=requests,
        topk=16,
        block_table=pages.int(),
        emit_args=(want, want_tokens, width + 3, 16),
        num_idx_heads=heads,
        rows_per_req=int(queries.max()),
        decode_max_q=0,
        block_page_stride=stride,
        pages_per_block=1,
    )
    assert torch.equal(got, want) and torch.equal(got_tokens, want_tokens)


def wide_prefill(requests, pages, g):
    """`minimax_m3_index_topk`'s arguments for ``requests`` = [(new tokens, blocks)] and four heads, over an NVFP4
    index of random keys. The blocks share its ``pages`` pages, and blocks of one page score the same; every seventh
    query is zero, and so are its scores."""

    def ints(values):
        return torch.tensor(values, dtype=torch.int32, device="cuda")

    def codes(low, high, *shape):
        return torch.randint(low, high, shape, generator=g, device="cuda").byte()

    new, blocks = zip(*requests)
    q = torch.randn(sum(new), 4, 128, generator=g, device="cuda").bfloat16()
    q[::7] = 0
    table = torch.randint(
        0, pages, (len(new), max(blocks)), generator=g, device="cuda"
    ).int()
    starts, seq = ints([0, *itertools.accumulate(new)]), ints(blocks) * 128 - 5
    prefix = seq - ints(new)
    lens = [
        (int(p) + torch.arange(n, device="cuda")) // 128 + 1
        for p, n in zip(prefix, new)
    ]
    args = (q, codes(0, 256, pages, 128, 64), table, starts, seq, prefix, max(new))
    return (*args, int(seq.max()), 16, 0, 1, 4, 128**-0.5), {
        "n_valid_column_per_row": torch.cat(lens * 4).int(),
        "index_kv_scale": codes(0x20, 0x40, pages, 128, 8),
    }


@pytest.mark.parametrize("pages_per_block", [1, index_topk.PAGES_PER_SPARSE_BLOCK])
@pytest.mark.parametrize(
    "requests, pages",
    [
        ([(4096, 8192)], 8192),
        ([(2048, 8192)], 40),
        ([(300, 3), (2100, 8192), (9, 1), (2600, 4097), (1500, 900)], 40),
        ([(8192, 700), (20480, 8192), (4096, 5000)], 40),  # 4 GiB of scores
    ],
)
def test_long_contexts_get_the_fused_ops_selection(
    monkeypatch, requests, pages, pages_per_block
):
    """Blocks, block table and tokens, with the switch and without. With 40 pages the 16th place of nearly every long
    row is a tie of more blocks than there are places."""
    for name in (
        "TOPK_FLYDSL_PREFILL",
        "SCORE_FLYDSL_PREFILL",
        "SCORE_FLYDSL_MIN_ROWS",
    ):
        monkeypatch.delenv(f"ATOM_M3_INDEX_{name}", raising=False)
    g = torch.Generator(device="cuda").manual_seed(len(requests))
    args, kw = wide_prefill(requests, pages, g)
    merges, merge = [], index_topk._launch_prefill_merge
    monkeypatch.setattr(
        index_topk,
        "_launch_prefill_merge",
        lambda *a: (merges.append(1), merge(*a)),
    )

    def run(on):
        serves = selector if on else None
        monkeypatch.setattr(index_topk, "_fly_block_topk", lambda topk: serves)
        merges.clear()
        out = index_topk.minimax_m3_index_topk(
            *args,
            emit_sparse_block_table=True,
            pages_per_block=pages_per_block,
            block_page_stride=pages_per_block,
            **kw,
        )
        torch.cuda.synchronize()
        assert bool(merges) is not on  # the fused op's keys are merged
        return out

    got, want = run(True), run(False)
    for a, b in zip(got, want):
        assert torch.equal(a, b)
    if pages == 40:
        blocks = [b for _, b in requests]
        r = blocks.index(max(blocks))
        ids = got[0][0, int(args[3][r]) : int(args[3][r + 1])].long()
        held = args[2][r][ids[:, 1:]]  # past the query's own block, which goes first
        assert (held == held[:, :1]).all(1).float().mean() > 0.8


@pytest.mark.parametrize("pages", [8192, 40])  # 40: ties at nearly every 16th place
@pytest.mark.parametrize(
    "requests",
    [
        [(128, 1100)],
        [(1024, 1500)],
        [(128, 900), (64, 40), (300, 2000), (1, 700), (260, 1300)],
        [(700, 3000), (341, 2500), (2047, 100)],
    ],
)
def test_short_steps_get_the_same_selection(monkeypatch, requests, pages):
    """Steps none of whose requests has the rows for aiter's scorer, with
    ATOM_M3_INDEX_SCORE_FLYDSL_STEP_ROWS (that scorer and the one-wave selector) and
    without (the Triton scorer and the selectors before it)."""
    for name in (
        "TOPK_FLYDSL_PREFILL",
        "SCORE_FLYDSL_PREFILL",
        "SCORE_FLYDSL_MIN_ROWS",
    ):
        monkeypatch.delenv(f"ATOM_M3_INDEX_{name}", raising=False)
    g = torch.Generator(device="cuda").manual_seed(len(requests))
    args, kw = wide_prefill(requests, pages, g)
    launched, scorer = [], index_topk._flydsl_prefill_scorer

    def pick(*a):
        op = scorer(*a)
        launched.append("Triton's scores" if op is None else "aiter's scores")
        return op

    monkeypatch.setattr(index_topk, "_flydsl_prefill_scorer", pick)
    monkeypatch.setattr(index_topk, "_fly_block_topk", lambda topk: selector)
    monkeypatch.setattr(
        selector,
        "block_topk",
        lambda *a, **k: launched.append("one wave a row") or block_topk(*a, **k),
    )

    def run(step_rows):
        monkeypatch.setenv("ATOM_M3_INDEX_SCORE_FLYDSL_STEP_ROWS", step_rows)
        launched.clear()
        out = index_topk.minimax_m3_index_topk(
            *args,
            emit_sparse_block_table=True,
            pages_per_block=1,
            block_page_stride=1,
            **kw,
        )
        torch.cuda.synchronize()
        return out

    got = run("128")
    assert launched == ["aiter's scores", "one wave a row"]
    want, short = run("0"), sum(n for n, _ in requests) < 2048
    assert launched == ["Triton's scores"] + ["one wave a row"] * (not short)
    for a, b in zip(got, want):
        assert torch.equal(a, b)


def test_strided_rows():
    g = torch.Generator(device="cuda").manual_seed(3)
    wide = make_scores("scores", 1024, g)
    scores = wide[:, :700]
    lens = torch.full((ROWS,), 700, dtype=torch.int32, device="cuda")
    out = torch.empty(ROWS, 16, dtype=torch.int32, device="cuda")
    assert block_topk(scores, lens, out, 0, 1)
    assert torch.equal(out, reference(scores.contiguous(), lens, 0, 1))


def test_declines():
    scores = torch.zeros(4, 64, device="cuda")
    lens = torch.full((4,), 64, dtype=torch.int32, device="cuda")
    out = torch.empty(4, 16, dtype=torch.int32, device="cuda")
    assert not block_topk(scores.half(), lens, out, 0, 1)
    assert not block_topk(scores, lens.long(), out, 0, 1)
    assert not block_topk(scores, lens, out[:, :8], 0, 1)
    assert not block_topk(scores, lens, out, 16, 1)
    assert block_topk(scores[:0], lens[:0], out[:0], 0, 1)
