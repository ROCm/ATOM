# SPDX-License-Identifier: MIT
"""Exact rank-local decode kernels on gfx1250, including graph replay."""

from types import SimpleNamespace

import pytest
import torch

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or "gfx1250" not in getattr(torch.cuda.get_device_properties(0), "gcnArchName", ""),
    reason="gfx1250 required",
)


def _capture(fn):
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        fn()
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        outputs = fn()
    return graph, outputs


def test_packed_selection_boundaries():
    from aiter.ops.topk import top_k_per_row_decode

    from atom.model_ops.deepseek_v41.candidate_table import bind_candidates
    from atom.model_ops.deepseek_v41.indexer import (
        pick_candidate_blocks_packed,
        top_k_within_candidates,
    )
    from atom.models.deepseek_v41.mono.gfx1250.kernels import ix_native as k

    torch.manual_seed(7359)
    lib = k.load()
    assert lib is not None
    lens = [
        0,
        1,
        7,
        8,
        511,
        512,
        513,
        8192,
        8193,
        16381,
        16384,
        16385,
        65537,
        81920,
        163841,
        196609,
        307200,
        327680,
        327681,
        524287,
    ]
    n = len(lens)
    width = 524288
    ends = torch.tensor(lens, dtype=torch.int32, device="cuda")
    offsets = torch.arange(n, device="cuda", dtype=torch.int32) * width
    packed = SimpleNamespace(visible=ends, offsets=offsets, block_offsets=offsets // 8)
    pages = torch.randint(
        0, 65536, (n, width // 128 + 8), device="cuda", dtype=torch.int32
    )
    batch = torch.arange(n, device="cuda", dtype=torch.int32)
    batch[0] = -1
    step = SimpleNamespace(batch_ids=batch, block_tables=pages[:, : width // 128])
    logits = torch.randn(n * width, device="cuda")
    maxima = torch.empty(n * width // 8, device="cuda")
    plane = torch.empty((n, 16384), device="cuda")
    lengths = torch.empty_like(ends)
    ids = torch.empty((n, 2048), device="cuda", dtype=torch.int32)
    expected = torch.empty((n, 512), device="cuda", dtype=torch.int32)
    full = torch.empty_like(expected)

    def run():
        top_k_per_row_decode(
            logits,
            1,
            ends,
            full,
            n,
            0,
            1,
            k=512,
            stable=True,
            row_starts=offsets,
            plane_width=width,
        )
        pick_candidate_blocks_packed(
            logits, offsets, maxima, packed.block_offsets, ends, 8, ids, width
        )
        top_k_within_candidates(
            logits, offsets, ends, ids, 8, expected, 512, plane, lengths
        )
        ref = bind_candidates(ids, step.block_tables, batch, 16, ends, rows_per_block=8)
        selected, bound = k.produce(lib, logits, packed, step, maxima)
        return (
            (full, k.select(lib, logits, ends, offsets=offsets)),
            (ids, bound.ids),
            (ref.context, bound.context),
            (ref.table, bound.table),
            (expected, selected),
            (expected, k.select(lib, plane, lengths, ids)),
        )

    graph, pairs = _capture(run)
    for i in range(7):
        pages.random_(0, 65536)
        if i == 1:
            # A small boundary bin at zero must rank the complete float.
            logits.fill_(-1.0)
            rows = logits.view(n, width)
            rows[:, :511] = 2.0
            rows[:, 511:513] = 1e-8
            rows[:, 512] = 2e-8
        if i == 2:
            logits.random_(-3, 4)
            logits[::23] = float("nan")
            logits[::151] = float("inf")
        if i == 3:
            logits.zero_()
            logits[::3] = -0.0
        if i == 4:
            logits.fill_(-float("inf"))
        if i == 5:
            logits.fill_(float("nan"))
        if i == 6:
            logits.normal_()
            ends[1:].random_(0, width + 1)
            logits.view(n, width).masked_fill_(
                torch.arange(width, device="cuda")[None, :] >= ends[:, None],
                float("nan"),
            )
        graph.replay()
        for ref, actual in pairs:
            assert torch.equal(ref, actual), i


@pytest.mark.parametrize("n", [192, 288, 384])
def test_pair_quantization_and_split_order(n):
    from aiter.tuned_gemm import tgemm

    from atom.model_ops.deepseek_v41.paged_scoring import quantize_query_fp4
    from atom.model_ops.deepseek_v41.rotary import RotaryEmbedding
    from atom.models.deepseek_v41.mono.gfx1250.kernels import ix_native as k

    if not k.same_reduction(n):
        pytest.skip("The installed GEMM uses another reduction order")
    lib = k.load_pair()
    assert lib is not None
    torch.manual_seed(n)
    query = torch.randn((1, n, 4096), dtype=torch.bfloat16, device="cuda")
    hidden = torch.randn((1, n, 5120), dtype=torch.bfloat16, device="cuda")
    weight = torch.randn((32, 5120), dtype=torch.bfloat16, device="cuda")
    pos = torch.arange(n, dtype=torch.int64, device="cuda")
    rope = RotaryEmbedding(
        64,
        n + 128,
        base=160000.0,
        original_length=65536,
        factor=16.0,
        beta_fast=32,
        beta_slow=1,
    ).cuda()
    cs = torch.cat((rope.cos_cache, rope.sin_cache), dim=-1).contiguous()
    rope.cos_sin_cache = cs

    def run():
        q = quantize_query_fp4(query.view(n, 32, 128), rope, pos, layout="natural")
        w = tgemm.mm(hidden, weight, None, otype=torch.bfloat16)[0]
        actual, weights = k.project_pair(lib, hidden, weight, query, pos, cs)
        return (*q, w), (*actual, weights)

    graph, (ref, got) = _capture(run)
    for i in range(3):
        if i == 1:
            hidden.normal_()
            query.normal_()
            pos.random_(0, n)
        if i == 2:
            query[:, ::2] = 0.0
            hidden[:, ::3] = 0.0
        graph.replay()
        for a, b in zip(ref, got):
            assert torch.equal(a.view(torch.uint8), b.view(torch.uint8))


@pytest.mark.parametrize("shift,n", [(0, 192), (1, 192), (-1, 192), (-1, 288)])
def test_opus_score_graph(shift, n):
    from aiter.ops.opus.pa_mqa_logits_mxfp4 import (
        mqa_logits_mxfp4,
        mqa_logits_mxfp4_config,
    )

    from atom.models.deepseek_v41.mono.gfx1250.kernels import ix_native as k

    torch.manual_seed(12475)
    lib = k.load_score()
    assert lib is not None
    gather = shift < 0
    bs = n if gather else n // 6
    size = 16384 if gather else 32768
    pitch = size // (8 if gather else 64 << shift)
    dev = torch.device("cuda", torch.cuda.current_device())

    def rand(shape, a=0, b=256):
        return torch.randint(a, b, shape, device=dev, dtype=torch.uint8)

    def ints(lst):
        return torch.tensor(lst, device=dev, dtype=torch.int32)

    q = rand((n, 32, 64)), rand((n, 32, 4), 120, 131)
    w = torch.randn(n, 32, device=dev).bfloat16()
    kv = SimpleNamespace(
        values=rand((8192, 8, 64)), scales=rand((8192, 8, 4), 120, 131)
    )
    max_page = 8192 if gather else 8192 // (8 << shift)
    pages = torch.randint(
        0, max_page, (bs, pitch + (0 if gather else 16)), device=dev, dtype=torch.int32
    )[:, :pitch]
    qlen = 1 if gather else 6
    cu = ints(range(0, n + 1, qlen))
    end = ints([size] * n)
    src = ints([8192] * n) if n == 288 else None
    off = None if gather else ints(range(0, n * size, size))
    out = torch.empty((n, size), device=dev, dtype=torch.float32)
    ref = torch.empty_like(out)
    cfg = mqa_logits_mxfp4_config(
        dev,
        heads=32,
        page_size=8,
        pages_per_block=1 if gather else 8 << shift,
        max_rows=n,
        max_seqs=bs,
        max_qlen=qlen,
        max_seq_len=size,
    )

    def run():
        mqa_logits_mxfp4(
            *q,
            kv.values,
            kv.scales,
            w,
            pages,
            cu,
            end,
            cfg=cfg,
            weight_scale=1 / 64,
            out=ref if gather else ref.view(-1),
            out_offsets=off,
        )
        if gather:
            k.score(lib, q, w, kv, pages, end, out, parts=4096 // n, source_lengths=src)
        else:
            k.score(
                lib, q, w, kv, pages, end, out.view(-1), offsets=off, cu=cu, shift=shift
            )

    g, _ = _capture(run)
    cases = [
        0,
        1,
        7,
        8,
        31,
        63,
        64,
        65,
        127,
        128,
        129,
        253,
        257,
        15872,
        8191,
        8192,
        16381,
        16384,
        size - 1,
        size,
    ]
    for trial in range(9):
        if src is not None:
            src.fill_(8192)
            src[0] = 131080 + trial % 2
            src[-1] = 307200 if trial % 3 == 1 else 65536
        lens = [qlen] * bs
        if not gather and trial >= 2:
            lens = [(j + trial) % 7 for j in range(bs)]
        cu.copy_(ints([sum(lens[:i]) for i in range(bs + 1)]))
        lengths = []
        for i, l in enumerate(lens):
            last = size if trial == 0 else cases[(i + trial) % len(cases)]
            lengths.extend(range(last - l + 1, last + 1))
        end.copy_(ints([max(0, v) for v in lengths] + [0] * (n - len(lengths))))
        pages.random_(0, max_page)
        if gather:
            pages.masked_fill_(
                torch.arange(pitch, device=dev)[None, :] * 8 >= end[:, None], -17
            )
        else:
            off.copy_(ints([(n - i - 1 if trial % 2 else i) * size for i in range(n)]))
        if trial >= 3:
            q[1][::17, 0, 0] = 255
            kv.scales[trial::49, trial % 8, 0] = 255
        out.fill_(13.75)
        ref.fill_(13.75)
        g.replay()
        torch.testing.assert_close(out, ref, atol=0, rtol=0, equal_nan=True)
        assert torch.equal(torch.isnan(out), torch.isnan(ref))
        if trial < 3:
            assert torch.equal(out.view(torch.int32), ref.view(torch.int32))
