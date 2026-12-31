# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""ATOM_MLA_SPARSE_MTP_PLAN_REUSE: a reused sparse MTP verify template gives the
plan buffers, outputs and LSEs planning every step gives, eager and replayed."""

from types import SimpleNamespace
from unittest import mock

import pytest
import torch
from aiter import dtypes, get_mla_metadata_info_v1
from model_ops.test_sparse_mla_decode_plan import WORK, selection, setup

from atom.model_ops.attention_mla import MLAAttention
from atom.model_ops.attentions import aiter_mla
from atom.model_ops.attentions.aiter_mla import sparse_mtp_templates

pytestmark = pytest.mark.arch("gfx950")

STEPS = ((35, 0), (35, 1), (35, 2), (40, 3), (40, 4), (35, 5), (45, 6), (45, 7))
HEADS, MAX_Q = 96, 5


def same_bits(a, b):
    if not isinstance(a, torch.Tensor):
        return a == b
    a, b = a.contiguous(), b.contiguous()
    return a.dtype == b.dtype and torch.equal(a.view(torch.uint8), b.view(torch.uint8))


def step(builder, md, tokens):
    md.__dict__.update(builder._set_mla_persistent_worker_buffers_sparse_mtp(tokens))
    return md.sparse_dcp_decode_plan


@pytest.mark.parametrize("dtype", [torch.bfloat16, dtypes.fp8], ids=["bf16", "fp8"])
def test_reused_template_is_bit_identical(dtype, monkeypatch):
    sizes = aiter_mla._widest_work_buffers(
        *(
            get_mla_metadata_info_v1(
                64, q_len, HEADS, dtype, dtype, is_sparse=True, fast_mode=True
            )
            for q_len in range(1, MAX_Q + 1)
        )
    )
    ns = {"Builder": aiter_mla.AiterMLAMetadataBuilder, "Attention": MLAAttention}
    planner = mock.Mock(wraps=aiter_mla.get_mla_metadata_v1)
    monkeypatch.setattr(aiter_mla, "get_mla_metadata_v1", planner)
    torch.manual_seed(31)
    q = (torch.randn(48, HEADS, 576, device="cuda") / 4).to(dtype)
    kv = (torch.randn(97, 1, 576, device="cuda") / 4).to(dtype)

    def run(reuse):
        monkeypatch.setattr(aiter_mla, "SPARSE_MTP_PLAN_REUSE", reuse)
        planner.reset_mock()
        sparse_mtp_templates.forget()
        builder, md, layer = setup(
            ns, max(t for t, _ in STEPS), MAX_Q, dtype, "cuda", sizes, heads=HEADS
        )
        layer.scale = 576**-0.5
        for name in WORK:
            var = builder.model_runner.forward_vars[f"sparse_mtp_{name}"]
            var.view(torch.uint8).fill_(0xA5)
        sparse_mtp_templates.forget()
        step(builder, md, STEPS[0][0])
        seen = []

        def record(out, lse):
            torch.cuda.synchronize()
            live = md.dcp_sparse_kv_indptr.diff() > 0
            rows = live.numel()
            seen.append([live, out[:rows][live], lse[:rows][live]])
            seen[-1] += [md.sparse_dcp_decode_plan[:4]]
            seen[-1] += [getattr(md, f"sparse_mtp_{n}").clone() for n in WORK[1:]]

        for n, (tokens, seed) in enumerate(STEPS):
            if n:
                step(builder, md, tokens)
            for layer_seed in (seed, seed + 50):
                selection(md, tokens, layer_seed, "cuda")
                out, lse = layer._forward_decode(q[:tokens], kv, md, return_lse=True)
            record(out, lse)
        tokens = STEPS[0][0]
        step(builder, md, tokens)
        selection(md, tokens, 0, "cuda")
        layer._forward_decode(q[:tokens], kv, md, return_lse=True)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out, lse = layer._forward_decode(q[:tokens], kv, md, return_lse=True)
        for seed in range(3):
            step(builder, md, tokens)
            fresh = SimpleNamespace()
            selection(fresh, tokens, 100 + seed, "cuda")
            md.dcp_sparse_kv_indptr.copy_(fresh.dcp_sparse_kv_indptr)
            md.sparse_kv_indices.copy_(fresh.sparse_kv_indices)
            graph.replay()
            record(out, lse)
        return seen, [call.args[0].numel() - 1 for call in planner.call_args_list]

    fresh, fresh_plans = run(False)
    reused, reused_plans = run(True)
    sparse_mtp_templates.forget()
    assert all(row[0].any() and row[3] is not None for row in fresh)
    assert len(fresh_plans) == len(STEPS) + 5
    assert reused_plans == [45, 35, 40, 35, 45, 35]
    for want, got in zip(fresh, reused, strict=True):
        for a, b in zip(want, got, strict=True):
            assert same_bits(a, b)
