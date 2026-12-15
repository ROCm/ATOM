# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""V4.1 Mono reads the same FP4 keys from either physical cache layout."""

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="ROCm required")

# the key readers ``_keys`` picks: (index_mfma, index_prefilter)
READERS = {
    # page-8 plane, 16x16 MFMA lanes
    "flydsl": (False, False),
    # FP4_MFMA plane with the prefilter: 16x16 MFMA lanes (``_mfma_keys``)
    "opus": (True, True),
    # FP4_MFMA plane without it: 32x32x64 MFMA operands (``_keys32``)
    "opus32": (True, False),
}


def _page_block(reader, lane):
    """The block whose page this lane looks up: lane b (b < 8) holds block b
    on 32x32 lanes (``_page32``); on 16x16 ones (``_page``) lane l's is l // 2
    on the page-8 plane, and on the FP4_MFMA plane block b sits at lane
    (b & 1) << 3 | (b >> 1) << 1."""
    from flydsl.expr import const_expr

    if const_expr(reader == "opus32"):
        return lane & 7
    l = lane % 16
    if const_expr(READERS[reader][0]):
        return ((l >> 1) & 3) << 1 | (l >> 3) & 1
    return l // 2


def _key_probe(reader):
    import flydsl.compiler as flyc
    import flydsl.expr as fx
    from aiter.ops.flydsl.kernels import buffer_ops as bo
    from flydsl.expr import range_constexpr

    from atom.models.deepseek_v41.mono.kernels.index_score_fp4 import SCORE4_ARGS, _keys
    from atom.mono.device.ops import ld_i32, rsrc

    mfma, prefilter = READERS[reader]

    @flyc.kernel
    def probe(
        values: fx.Int64,
        scales: fx.Int64,
        pages: fx.Int64,
        out: fx.Int64,
        out_scale: fx.Int64,
    ):
        lane, block = fx.thread_idx.x, fx.block_idx.x
        args = {name: fx.Int64(0) for name in SCORE4_ARGS}
        args.update(plane=values, pscale=scales)
        page = ld_i32(pages, block * 8 + _page_block(reader, lane))
        c = {
            "args": args,
            "tid": lane,
            "lane": lane,
            "index_mfma": mfma,
            "index_prefilter": prefilter,
        }
        kv, ks = _keys(c, page, False)
        for t in range_constexpr(4):
            bo.buffer_store(kv[t], rsrc(out), ((block * 64 + lane) * 4 + t) * 4)
        bo.buffer_store(ks, rsrc(out_scale), block * 64 + lane)

    @flyc.jit
    def launch(
        values: fx.Int64,
        scales: fx.Int64,
        pages: fx.Int64,
        out: fx.Int64,
        out_scale: fx.Int64,
        stream: fx.Stream,
    ):
        probe(values, scales, pages, out, out_scale).launch(
            grid=(4, 1, 1), block=(64, 1, 1), stream=stream
        )

    return launch


def _expected_keys(reader, lane):
    """(block, row, K chunk) of each lane's tile / operand t, each [64, 4].

    16x16 lanes (l, g) = (lane % 16, lane // 16): tile t holds key
    ``_col_key``, K chunk g -- on the page-8 plane 4 l + t (block l // 2, row
    (l % 2) * 4 + t); on the FP4_MFMA plane 16 t + l (block 2 t + l // 8, row
    l % 8). 32x32 lanes (g, i) = (lane // 32, lane % 32): operand t = 2 j +
    kt holds key 32 j + i (block 4 j + i // 8, row i % 8), K chunk 2 kt + g
    (``_keys_kc3``)."""
    t = torch.arange(4, device=lane.device)[None]
    if reader == "opus32":
        i, g = (lane % 32)[:, None], (lane // 32)[:, None]
        j, kt = t // 2, t % 2
        return 4 * j + i // 8, (i % 8).expand(-1, 4), 2 * kt + g
    l, g = (lane % 16)[:, None], (lane // 16)[:, None].expand(-1, 4)
    if reader == "opus":
        return 2 * t + l // 8, (l % 8).expand(-1, 4), g
    return (l // 2).expand(-1, 4), (l % 2) * 4 + t, g


@pytest.mark.parametrize("reader", list(READERS))
def test_mono_key_reader_matches_natural_bytes_and_graph(reader):
    from aiter.jit.utils.chip_info import get_gfx
    from aiter.ops.flydsl.kernels.mqa_logits.pa_mqa_logits_fp4_rowgroup import (
        pack_kv_cache,
    )
    from flydsl.expr import Stream

    if get_gfx() != "gfx950":
        pytest.skip("gfx950 layout")
    torch.manual_seed(6952)
    values = torch.randint(0, 256, (256, 64), dtype=torch.uint8, device="cuda")
    scales = torch.randint(0, 256, (256, 4), dtype=torch.uint8, device="cuda")
    if READERS[reader][0]:
        kv = values.view(4, 64, 4, 16).permute(0, 2, 1, 3).contiguous()
        ks = scales.view(4, 2, 32, 2, 2).permute(0, 4, 2, 3, 1).contiguous()
    else:
        kv, ks = pack_kv_cache(values, scales, 8)
    pages = torch.randperm(32, dtype=torch.int32, device="cuda").view(4, 8)
    out = torch.empty(4, 64, 4, 4, dtype=torch.int32, device="cuda")
    out_scale = torch.empty(4, 64, dtype=torch.int32, device="cuda")
    launch = _key_probe(reader)

    def run():
        launch(
            kv.data_ptr(),
            ks.data_ptr(),
            pages.data_ptr(),
            out.data_ptr(),
            out_scale.data_ptr(),
            Stream(torch.cuda.current_stream()),
        )

    def check():
        lane = torch.arange(64, device="cuda")
        blocks, row, chunk = _expected_keys(reader, lane)
        rows = pages[:, blocks].long() * 8 + row[None]
        chunks = chunk[None].expand_as(rows)
        expected = values.view(256, 4, 16)[rows, chunks].contiguous().view(torch.int32)
        torch.testing.assert_close(out, expected, rtol=0, atol=0)
        # scale byte b: tile b's on 16x16 lanes; on 32x32 ones operand
        # (j, kt) = (b % 2, b // 2)'s, t = 2 j + kt (``_kvs_kc3``)
        b = torch.arange(4, device="cuda")
        at = 2 * (b % 2) + b // 2 if reader == "opus32" else b
        scale = scales[rows[..., at], chunks[..., at]]
        torch.testing.assert_close(
            out_scale, scale.contiguous().view(torch.int32).squeeze(-1), rtol=0, atol=0
        )

    run()
    check()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    pages.copy_(pages.flip((0, 1)))
    graph.replay()
    check()
