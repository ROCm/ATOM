# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Native DSpark MLA work-plan contracts, exercised without loading a model."""

import importlib

import pytest
import torch
from test_dspark_pro_mla import BLOCK, HEADS, LATENT, ROPE, TABLES, WIDTH, _setup


@pytest.mark.arch("gfx950")
def test_causal_mla_gpu_capture_replay_matches_a_dense_reference(monkeypatch):
    _, _, _, impl, cache, _, build = _setup(
        importlib.import_module, monkeypatch, True, "cuda"
    )
    cache.normal_(std=0.25)
    q = torch.randn(
        2 * WIDTH, HEADS, LATENT + ROPE, dtype=torch.bfloat16, device="cuda"
    )
    capture_md = build([0, 0], 2)
    impl._forward_decode(q, cache, capture_md)  # initialize the actual kernel
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = impl._forward_decode(q, cache, capture_md)

    for anchor in (125, 410):
        build([anchor, 0], 1)
        graph.replay()
        # Hand-expand the scheduler table, independent of the GPU CSR.
        slots = [block * BLOCK + i for block in TABLES[0] for i in range(BLOCK)]
        keys = cache[slots[: anchor + 1 + WIDTH]].float()
        scores = torch.einsum("qhd,kd->qhk", q[:WIDTH].float(), keys) * impl.scale
        future = torch.arange(len(keys), device="cuda") > (
            anchor + torch.arange(1, WIDTH + 1, device="cuda")[:, None]
        )
        scores = scores.masked_fill(future[:, None], -torch.inf)
        expected = (scores.softmax(dim=-1) @ keys[:, :LATENT]).bfloat16()
        torch.testing.assert_close(out[:WIDTH], expected, atol=2e-3, rtol=2e-2)
