# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""New OPUS API on a GPU: the gfx950 query layout, logits and graph replay.
The host-only band mapping, schedule ownership and packed-offset tests are in
tests/compile_only/model_ops/test_indexer_opus.py."""

import pytest
import torch

import atom.model_ops.indexer.rows as rows_module


@pytest.mark.parametrize(
    "qlen,heads,page_size",
    [(qlen, 64, 64) for qlen in (1, 4, 6, 8, 9)] + [(6, 32, 64), (6, 32, 128)],
)
@pytest.mark.arch("gfx950")  # gfx950 OPUS layout
def test_gfx950_query_layout_logits_and_graph_replay(qlen, heads, page_size):
    from atom.model_ops.indexer.query import quantize_query
    from atom.model_ops.indexer.score import _fp4_band_logits, score_topk

    torch.manual_seed(901)
    dev, count = "cuda", 2 * qlen + 1
    q = torch.randn(count, heads, 128, device=dev).bfloat16()
    angles = torch.randn(count, 32)
    cos, sin = angles.cos().bfloat16().to(dev), angles.sin().bfloat16().to(dev)
    positions = torch.arange(count, device=dev)
    natural = quantize_query(
        q, cos, sin, positions, 64, fp4=True, layout=rows_module.NATURAL
    )
    query = quantize_query(
        q, cos, sin, positions, 64, fp4=True, layout=rows_module.MFMA
    )
    torch.testing.assert_close(query[0], natural[0], rtol=0, atol=0)

    def permute_scales(scale):
        n, h = scale.shape[:2]
        return (
            scale.reshape(n, h // 32, 32, 2, 2)
            .permute(0, 4, 2, 3, 1)
            .reshape(n, 2, 32, h // 16)
            .contiguous()
        )

    torch.testing.assert_close(
        query[1].squeeze(1), permute_scales(natural[1].squeeze(1)), rtol=0, atol=0
    )
    kv = torch.randint(0, 256, (4, 64, 64), dtype=torch.uint8, device=dev)
    ks = torch.randint(122, 129, (4, 64, 4), dtype=torch.uint8, device=dev)
    cache = rows_module.IndexCache(
        kv.reshape(4, 64, 4, 16).permute(0, 2, 1, 3).contiguous(),
        permute_scales(ks),
        page_size,
        rows_module.MFMA,
    )
    table = torch.tensor(
        [[2, 0], [3, 1]] if page_size == 64 else [[1], [0]],
        dtype=torch.int32,
        device=dev,
    )
    starts = torch.tensor([0, qlen, 2 * qlen], dtype=torch.int32, device=dev)
    ends = torch.tensor(
        [*range(65 - qlen, 65), *range(129 - qlen, 129), 0],
        dtype=torch.int32,
        device=dev,
    )
    weights = torch.randn(count, heads, dtype=torch.bfloat16, device=dev)
    storage = rows_module.Fp4LaunchStorage(dev, count, 2)
    logits = torch.full((count, 128), float("nan"), device=dev)
    selected = torch.empty(count, 16, dtype=torch.int32, device=dev)

    def forward():
        sequences = rows_module.Fp4MqaRaggedMetadata(starts, qlen, table)
        rows = rows_module.fp4_rows(
            ends,
            128,
            None,
            sequences,
            heads=heads,
            page_size=page_size,
            layout=rows_module.MFMA,
            is_decode=True,
            storage=storage,
            bands=((0, qlen + 1), (qlen + 1, count)),
        )
        for i, (first, end) in enumerate(rows.bands):
            _fp4_band_logits(
                query[0][first:end],
                query[1][first:end],
                weights[first:end],
                cache,
                logits[first:end],
                None,
                0.125,
                i,
                rows,
            )
        score_topk(
            query, weights, cache, rows, topk=16, weight_scale=0.125, out=selected
        )

    def dequant(values, scales):
        lut = torch.tensor(
            [0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6], device=dev
        )
        codes = torch.stack((values & 15, values >> 4), dim=-1).flatten(-2).long()
        return lut[codes] * torch.exp2(scales.float() - 127).repeat_interleave(
            32, dim=-1
        )

    qd = dequant(natural[0].squeeze(1), natural[1].squeeze(1))
    kd = dequant(kv, ks).reshape(-1, page_size, 128)[table.long()].reshape(2, 128, 128)
    owners = torch.tensor([0] * qlen + [1] * (qlen + 1), device=dev)
    expected = (
        torch.einsum("rhd,rkd->rhk", qd, kd[owners]).relu()
        * weights.float().unsqueeze(-1)
    ).sum(1) * 0.125

    def check():
        live = torch.arange(128, device=dev)[None, :] < ends[:, None]
        torch.testing.assert_close(logits[live], expected[live], atol=2e-3, rtol=2e-4)
        assert torch.isnan(logits[~live]).all()
        assert (selected[-1] == -1).all()
        for r in range(count - 1):
            reference = expected[r, : int(ends[r])]
            threshold = reference.topk(16).values[-1]
            got = selected[r]
            assert (got >= 0).all() and (got < ends[r]).all()
            assert (reference[got.long()] >= threshold - 2e-3).all()

    for _ in range(3):
        forward()
    torch.cuda.synchronize()
    check()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        forward()
    ends[:-1].sub_(1)
    logits.fill_(float("nan"))
    graph.replay()
    torch.cuda.synchronize()
    check()
