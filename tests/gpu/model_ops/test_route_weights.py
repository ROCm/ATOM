# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Precision applies only to the selected experts of the current microbatch."""

from functools import partial

import aiter
import pytest
import torch

from atom.model_ops import topK
from atom.model_ops.moe import FusedMoE
from atom.utils import forward_context as fc


@pytest.mark.parametrize("suffix", [0, 1, 2])
@pytest.mark.parametrize("rounded", [False, True])
def test_grouped_route_precision(monkeypatch, suffix, rounded):
    """Check the default and opt-in routers against the original FP32 scores.

    One trailing column is a shared expert. The second is the EP sentinel.
    The scheduled count and logits both change across graph replays.
    """
    rows, offset = 64, 3
    torch.manual_seed(4567)
    x = torch.empty((rows, 16), device="cuda", dtype=torch.bfloat16)
    logits = x.new_empty((rows, 256)).normal_()
    bias = x.new_empty(256).normal_(std=0.02)
    count = torch.tensor([rows], dtype=torch.int32, device="cuda")
    context = fc.Context(
        positions=torch.arange(rows, device="cuda"),
        running_tokens=rows,
        ubatch_token_offset=offset,
        scheduled_tokens_gpu=count,
    )
    monkeypatch.setattr(fc, "_forward_context", fc.ForwardContext(context=context))
    if suffix:
        monkeypatch.setattr(topK, "aiter_topK_meta_data", None)
        # Use the production layout without caching this test's allocation.
        topK.init_aiter_topK_meta_data.__wrapped__(
            256, 1, 8, 0, 4, 0.1234567, rows + offset + 2, is_EP=suffix == 2
        )
        slab, ids = topK.aiter_topK_meta_data
        slab[:, :8].fill_(-1.0)
        ids[:, :8].fill_(-77)
        expected, expected_ids = slab.clone(), ids.clone()

    router = {}
    if rounded:
        router["grouped_topk_fn"] = partial(
            topK.rocm_aiter_grouped_topk, round_bf16_weights=True
        )

    def route():
        return FusedMoE.select_experts(
            hidden_states=x,
            router_logits=logits,
            top_k=8,
            use_grouped_topk=True,
            renormalize=True,
            num_expert_group=8,
            topk_group=4,
            scoring_func="sigmoid",
            e_score_correction_bias=bias,
            num_fused_shared_experts=int(suffix > 0),
            routed_scaling_factor=2.5,
            **router,
        )

    ref = torch.empty((rows, 8), device="cuda", dtype=torch.float32)
    selected = torch.empty_like(ref, dtype=torch.int32)
    aiter.biased_grouped_topk(logits, bias, ref, selected, 8, 4, True, 2.5, count)
    route()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        weights, indices = route()
    assert weights.dtype == torch.float32 and indices.dtype == torch.int32
    assert weights.shape == indices.shape == (rows, 8 + suffix)
    if suffix:
        assert weights.data_ptr() == slab[offset].data_ptr()
        assert indices.data_ptr() == ids[offset].data_ptr()

    for valid in (rows, 13, 0, rows - 1):
        count.fill_(valid)
        logits.normal_()
        graph.replay()
        aiter.biased_grouped_topk(logits, bias, ref, selected, 8, 4, True, 2.5, count)
        assert (indices[valid:, :8] == -1).all()
        assert (weights[valid:, :8] == 0).all()
        if valid:
            assert (ref != ref.bfloat16().float()).any()
        want = ref.bfloat16().float() if rounded else ref
        assert torch.equal(weights[:, :8].view(torch.int32), want.view(torch.int32))
        assert torch.equal(indices[:, :8], selected)
        if suffix:
            expected[offset : offset + rows, :8] = want
            expected_ids[offset : offset + rows, :8] = selected
            assert torch.equal(slab.view(torch.int32), expected.view(torch.int32))
            assert torch.equal(ids, expected_ids)
