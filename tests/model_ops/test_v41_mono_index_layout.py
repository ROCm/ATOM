# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""V4.1 Mono reads the same FP4 keys from either physical cache layout."""

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="ROCm required")


def _key_probe(mfma):
    import flydsl.compiler as flyc
    import flydsl.expr as fx
    from aiter.ops.flydsl.kernels import buffer_ops as bo
    from flydsl.expr import range_constexpr

    from atom.models.deepseek_v41.mono.kernels.index_score_fp4 import SCORE4_ARGS, _keys
    from atom.mono.device.ops import ld_i32, rsrc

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
        # the block whose page lane l looks up (``_page``): l // 2 on the
        # page-8 plane; on the FP4_MFMA plane block b sits at lane
        # (b & 1) << 3 | (b >> 1) << 1
        l = lane % 16
        b = (((l >> 1) & 3) << 1 | (l >> 3) & 1) if mfma else l // 2
        page = ld_i32(pages, block * 8 + b)
        kv, ks = _keys({"args": args, "tid": lane, "index_mfma": mfma}, page, False)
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


@pytest.mark.parametrize("mfma", [False, True], ids=["flydsl", "opus"])
def test_mono_key_reader_matches_natural_bytes_and_graph(mfma):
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
    if mfma:
        kv = values.view(4, 64, 4, 16).permute(0, 2, 1, 3).contiguous()
        ks = scales.view(4, 2, 32, 2, 2).permute(0, 4, 2, 3, 1).contiguous()
    else:
        kv, ks = pack_kv_cache(values, scales, 8)
    pages = torch.randperm(32, dtype=torch.int32, device="cuda").view(4, 8)
    out = torch.empty(4, 64, 4, 4, dtype=torch.int32, device="cuda")
    out_scale = torch.empty(4, 64, dtype=torch.int32, device="cuda")
    launch = _key_probe(mfma)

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
        # tile t of lane (l, g) holds key ``_col_key``: on the page-8 plane
        # 4 l + t (block l // 2, row (l % 2) * 4 + t); on the FP4_MFMA plane
        # 16 t + l (block 2 t + l // 8, row l % 8); its K chunk g = lane // 16
        lane = torch.arange(64, device="cuda")
        l, t = (lane % 16)[:, None], torch.arange(4, device="cuda")[None]
        if mfma:
            blocks, row = 2 * t + l // 8, (l % 8).expand(-1, 4)
        else:
            blocks, row = (l // 2).expand(-1, 4), (l % 2) * 4 + t
        rows = pages[:, blocks].long() * 8 + row[None]
        chunks = lane[None, :, None] // 16
        expected = (
            values.view(256, 4, 4, 4)[rows, chunks].contiguous().view(torch.int32)
        )
        torch.testing.assert_close(out, expected.squeeze(-1), rtol=0, atol=0)
        expected_scale = scales[rows, chunks].contiguous().view(torch.int32).squeeze(-1)
        torch.testing.assert_close(out_scale, expected_scale, rtol=0, atol=0)

    run()
    check()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    pages.copy_(pages.flip((0, 1)))
    graph.replay()
    check()
