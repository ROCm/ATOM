# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""index_stream's kernels on the GPU: their logits against float64 and AITER's,
exactly the visible columns written, and a recorded decode step that reads its
lengths, tables and keys again at every replay; and the prefill launches that keep
no logits: their ids against an exact top-k of the logits, whatever these are."""

import pytest
import torch
from aiter.ops.triton.fp8_mqa_logits import fp8_mqa_logits

from atom.model_ops import index_stream, stream_gemm
from atom.model_ops.index_stream import prefill_topk

FP8, HEADS, DIM, ROW_BYTES = torch.float8_e4m3fn, 32, 128, 144
UNTOUCHED = -12345.0

pytestmark = pytest.mark.arch("gfx950")


@pytest.fixture(autouse=True)
def seeded():
    if not stream_gemm._gfx950_256():
        pytest.skip("the kernels take a gfx950 with 256 CUs")
    torch.manual_seed(31)


def rows_of(count):
    query = (torch.randn(count, HEADS, DIM, device="cuda") * 60).to(FP8)
    return query, torch.randn(count, HEADS, device="cuda") * 0.02


def keys_of(count):
    keys = (torch.randn(count, DIM, device="cuda") * 60).to(FP8)
    return keys, torch.exp2(torch.randint(-9, -6, (count,), device="cuda").float())


def check_row(logits, query, weights, keys, scales):
    """One row's visible logits: the FP8 MFMA's own rounding, no more (3.2e-5 at
    worst, for AITER's kernels alike). It follows the terms summed, not their
    sum, which cancels in a row of few keys."""
    dots = torch.relu(query.double() @ keys.double().T)
    terms = dots * weights.double()[:, None] * scales.double()
    error = (logits - terms.sum(0)).abs().max()
    assert error <= 5e-5 * terms.abs().sum(0).max()


def paged(keys, scales, block):
    """A request's keys as the cache holds them: preshuffled, then their scales."""
    pages = -(-len(keys) // block)
    padded = torch.zeros(pages * block, DIM, dtype=torch.uint8, device="cuda")
    padded[: len(keys)] = keys.view(torch.uint8)
    factors = torch.zeros(pages * block, device="cuda")
    factors[: len(keys)] = scales
    out = torch.zeros(pages, block * ROW_BYTES, dtype=torch.uint8, device="cuda")
    tiles = padded.view(pages, block // 16, 16, 8, 16).transpose(2, 3)
    out[:, : block * DIM] = tiles.reshape(pages, -1)
    out[:, block * DIM : block * (DIM + 4)] = factors.view(pages, -1).view(torch.uint8)
    return out.view(pages, block, ROW_BYTES)


def decode_step(lengths, group, block, width):
    """Requests of `lengths` keys on scattered pages, `group` rows each."""
    requests = [keys_of(n) for n in lengths]
    pages = torch.cat([paged(*r, block) for r in requests if len(r[0])])
    order = torch.randperm(len(pages), device="cuda")
    cache = torch.empty_like(pages)
    cache[order] = pages
    table = torch.zeros(len(lengths), width // block, dtype=torch.int32, device="cuda")
    first = 0
    for request, count in enumerate(-(-n // block) for n in lengths):
        table[request, :count] = order[first : first + count]
        first += count
    query, weights = rows_of(len(lengths) * group)
    ends = torch.tensor(lengths, dtype=torch.int32, device="cuda")
    call = (query.view(-1, group, HEADS, DIM), cache, weights)
    return requests, call, (ends, table)


def check_decode(out, requests, call, group):
    query, _, weights = call
    for row, logits in enumerate(out):
        keys, scales = requests[row // group]
        end = max(0, len(keys) - group + 1 + row % group) if len(keys) else 0
        assert (logits[end:] == UNTOUCHED).all()
        if end:
            args = query.view(-1, HEADS, DIM)[row], weights[row]
            check_row(logits[:end], *args, keys[:end], scales[:end])


@pytest.mark.parametrize("block", [64, 128])
@pytest.mark.parametrize("group", [1, 2, 5, 7, 8])
def test_decode_scores_uneven_requests(group, block):
    lengths = [9001, 0, 130, 20480, group, 127, 4096, 64]
    requests, call, step = decode_step(lengths, group, block, 20480)
    out = torch.full((len(lengths) * group, 20480), UNTOUCHED, device="cuda")
    assert index_stream.decode_refusal(*call, out, *step) is None
    index_stream.score_decode(*call, out, *step)
    check_decode(out, requests, call, group)


def test_a_recorded_decode_step_follows_its_requests():
    group, width = 7, 20480
    old = decode_step([20000, 500, 9000], group, 64, width)
    new = decode_step([7, 20480, 9985], group, 64, width)
    held = [torch.empty_like(t) for t in (*old[1], *old[2])]
    pages = max(len(old[1][1]), len(new[1][1]))
    held[1] = torch.empty(pages, 64, ROW_BYTES, dtype=torch.uint8, device="cuda")
    out = torch.empty(3 * group, width, device="cuda")

    def load(step):
        for home, value in zip(held, (*step[1], *step[2])):
            home[: len(value)] = value
        out.fill_(UNTOUCHED)

    load(old)
    index_stream.score_decode(*held[:3], out, *held[3:])
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        index_stream.score_decode(*held[:3], out, *held[3:])
    for step in (new, old):
        load(step)
        graph.replay()
        check_decode(out, step[0], step[1], group)


@pytest.mark.parametrize("wide", [False, True])
@pytest.mark.parametrize("rows", [(40,), (1100,), (300, 17, 90)])
def test_prefill_scores_packed_rows_as_aiter(rows, wide):
    contexts = [6000 + 2500 * i for i in range(len(rows))]
    keys, scales = keys_of(sum(contexts))
    query, weights = rows_of(sum(rows))
    starts, ends, first = [], [], 0
    for count, context in zip(rows, contexts):
        starts += [first] * count
        ends += [first + context - count + 1 + row for row in range(count)]
        first += context
    starts, ends = (
        torch.tensor(v, dtype=torch.int32, device="cuda") for v in (starts, ends)
    )
    starts[5] = ends[5] = 0  # a padding row
    spans = (ends - starts + 63) // 64 * 64
    offsets = (spans.cumsum(0) - spans).to(torch.int64 if wide else torch.int32)
    mine, aiters = (
        torch.full((int(spans.sum()) + 64,), UNTOUCHED, device="cuda") for _ in "ab"
    )
    band = (query, keys, scales, weights, starts, ends)
    assert index_stream.prefill_refusal(*band, mine, offsets) is None
    index_stream.score_prefill(*band, mine, offsets)
    fp8_mqa_logits(
        Q=query,
        KV=keys,
        kv_scales=scales.view(-1, 1),
        weights=weights,
        cu_starts=starts,
        cu_ends=ends,
        clean_logits=False,
        out=aiters,
        out_offsets=offsets,
    )
    # A last bit apart at most: AITER has two kernels, one of them in this order.
    written = aiters != UNTOUCHED
    assert torch.equal(mine != UNTOUCHED, written)
    assert (mine - aiters).abs().max() <= 3e-7 * aiters[written].abs().max()
    for row in (0, sum(rows) // 2, sum(rows) - 1):
        a, z, at = int(starts[row]), int(ends[row]), int(offsets[row])
        check_row(
            mine[at : at + z - a], query[row], weights[row], keys[a:z], scales[a:z]
        )


TOPK = 2048


def prefill_rows(contexts, rows):
    """Starts and ends of `rows[i]` rows at the end of context i, one key apart."""
    starts, ends, first = [], [], 0
    for context, count in zip(contexts, rows):
        starts += [first] * count
        ends += [max(first, first + context - count + 1 + row) for row in range(count)]
        first += context
    return (torch.tensor(v, dtype=torch.int32, device="cuda") for v in (starts, ends))


def check_topk(query, keys, scales, weights, starts, ends):
    """Every row holds different keys of its own whose logits are the best ones: of
    equal logits at the cut, any. Returns the rows whose threshold failed."""
    num_rows = len(starts)
    ids = torch.full((num_rows, TOPK), -7, dtype=torch.int32, device="cuda")
    workspace = torch.empty(prefill_topk.workspace_elements(num_rows), device="cuda")
    rows = (query, keys, scales, weights, starts, ends)
    assert prefill_topk.topk_refusal(*rows, workspace, TOPK) is None
    retried = int(prefill_topk.topk_prefill(*rows, ids, workspace))
    width = max(TOPK, (int((ends - starts).max()) + 63) // 64 * 64)
    logits = torch.full((num_rows * width,), float("-inf"), device="cuda")
    offsets = torch.arange(num_rows, device="cuda", dtype=torch.int32) * width
    index_stream.score_prefill(*rows, logits, offsets)
    logits = logits.view(num_rows, width)
    listed = (ends - starts).clamp(max=TOPK)
    column = torch.arange(TOPK, device="cuda")
    valid = column < listed.unsqueeze(1)
    assert (ids[~valid] == -1).all() and (ids[valid] >= 0).all()
    distinct = torch.where(valid, ids.long(), -1 - column).sort(1).values
    assert (distinct[:, 1:] != distinct[:, :-1]).all()
    picked = logits.gather(1, ids.long().clamp_min(0))
    picked = torch.where(valid, picked, float("-inf")).sort(1, descending=True).values
    assert torch.equal(picked, logits.topk(TOPK, 1).values)
    return retried


@pytest.mark.parametrize(
    "contexts, rows",
    [
        ((60000,), (128,)),
        ((1500,), (33,)),  # fewer keys than are asked for
        ((9000, 40000, 100, 3000), (40, 700, 50, 17)),  # blocks across requests
        ((30000,), (4100,)),  # four rows a wave in the threshold launch
        ((200000, 5000), (20, 30)),
    ],
)
def test_prefill_topk_is_an_exact_one(contexts, rows):
    query, weights = rows_of(sum(rows))
    assert check_topk(
        query, *keys_of(sum(contexts)), weights, *prefill_rows(contexts, rows)
    ) in (0, 1, 2)


@pytest.mark.parametrize("logits", ["equal", "zero", "few levels", "one spot"])
def test_prefill_topk_of_logits_no_threshold_parts(logits):
    """More equal logits at the cut than a list holds: the rows are scored again."""
    count, context = 40, 60000
    query, weights = rows_of(count)
    keys, scales = keys_of(context)
    if logits == "equal":
        keys, scales = keys[:1].repeat(context, 1), torch.ones_like(scales)
    elif logits == "zero":
        weights = weights * 0
    elif logits == "few levels":
        level = torch.randint(0, 7, (context,), device="cuda")
        keys, scales = keys[level], torch.ones_like(scales)
    else:  # the best keys next to each other, as in a text that comes to its point
        scales[17000:19500] *= 64
        weights = weights.abs()
    retried = check_topk(
        query, keys, scales, weights, *prefill_rows((context,), (count,))
    )
    assert retried == (0 if logits == "one spot" else count)
