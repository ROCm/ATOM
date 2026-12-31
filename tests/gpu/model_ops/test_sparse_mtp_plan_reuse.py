# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""ATOM_MLA_SPARSE_MTP_PLAN_REUSE on the GPU: a reused sparse MTP verify
template gives the plan buffers, outputs and LSEs that planning every step
gives, eager and on graph replay. The host logic is checked on CPU in
tests/model_ops/test_sparse_mtp_plan_reuse.py, whose setup this reuses."""

from types import SimpleNamespace

import pytest
import torch
from aiter import dtypes, get_mla_metadata_info_v1
from model_ops.test_sparse_mla_decode_plan import WORK, selection, setup

from atom.model_ops import attention_mla
from atom.model_ops.attentions import aiter_mla
from atom.model_ops.attentions.aiter_mla import sparse_mtp_templates

# decode templates are measured on gfx950 only
pytestmark = pytest.mark.arch("gfx950")

# Kimi-K3.1 DCP8 verify at five tokens a request, B7 / B8 / B9 (35 / 40 / 45
# rows), the batch's composition changing every step.
STEPS = ((35, 0), (35, 1), (35, 2), (40, 3), (40, 4), (35, 5), (45, 6), (45, 7))
HEADS, MAX_Q = 96, 5


def same_bits(a, b):
    if isinstance(a, torch.Tensor):
        return a.dtype == b.dtype and torch.equal(
            a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8)
        )
    return a == b


def step(builder, md, tokens):
    md.__dict__.update(builder._set_mla_persistent_worker_buffers_sparse_mtp(tokens))
    return md.sparse_dcp_decode_plan


@pytest.mark.parametrize("dtype_name", ["bf16", "fp8"])
def test_reused_template_is_bit_identical(dtype_name, monkeypatch):
    dtype = dtypes.fp8 if dtype_name == "fp8" else torch.bfloat16
    sizes = None
    for query_length in range(1, MAX_Q + 1):
        more = get_mla_metadata_info_v1(
            64, query_length, HEADS, dtype, dtype, is_sparse=True, fast_mode=True
        )
        sizes = (
            more
            if sizes is None
            else [
                (
                    (
                        tuple(map(max, shape, other))
                        if isinstance(shape, tuple)
                        else max(shape, other)
                    ),
                    dt,
                )
                for (shape, dt), (other, _) in zip(sizes, more, strict=True)
            ]
        )
    ns = {
        "Builder": aiter_mla.AiterMLAMetadataBuilder,
        "Attention": attention_mla.MLAAttention,
    }
    plans = []
    planner = aiter_mla.get_mla_metadata_v1

    def counted(*a, **kw):
        plans.append(a[0].numel() - 1)
        return planner(*a, **kw)

    monkeypatch.setattr(aiter_mla, "get_mla_metadata_v1", counted)
    torch.manual_seed(31)
    q = (torch.randn(48, HEADS, 576, device="cuda") / 4).to(dtype)
    kv = (torch.randn(97, 1, 576, device="cuda") / 4).to(dtype)

    def run(reuse):
        monkeypatch.setattr(aiter_mla, "SPARSE_MTP_PLAN_REUSE", reuse)
        del plans[:]
        sparse_mtp_templates.forget()
        # The step buffers hold the widest step's rows.
        builder, md, layer = setup(
            ns, max(t for t, _ in STEPS), MAX_Q, dtype, "cuda", sizes, heads=HEADS
        )
        layer.scale = 576**-0.5
        # Both arms plan step 0 again on the same bytes, so whole buffers,
        # unplanned tails included, compare.
        for name in WORK:
            var = builder.model_runner.forward_vars[f"sparse_mtp_{name}"]
            var.view(torch.uint8).fill_(0xA5)
        sparse_mtp_templates.forget()
        step(builder, md, STEPS[0][0])
        seen = []

        def record(out, lse):
            torch.cuda.synchronize()
            # A row without keys leaves o and the LSE unwritten.
            live = md.dcp_sparse_kv_indptr.diff() > 0
            rows = live.numel()
            _, *buffers = (getattr(md, f"sparse_mtp_{name}") for name in WORK)
            seen.append([live, out[:rows][live], lse[:rows][live]])
            seen[-1] += [md.sparse_dcp_decode_plan[:4]]
            seen[-1] += [buffer.clone() for buffer in buffers]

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
        return seen, list(plans)

    fresh, fresh_plans = run(False)
    reused, reused_plans = run(True)
    sparse_mtp_templates.forget()
    assert all(row[0].any() and row[3] is not None for row in fresh)
    # Off: every builder call. On: setup, step 0 again, each row change, and
    # none of the graph's.
    assert len(fresh_plans) == len(STEPS) + 5
    assert reused_plans == [45, 35, 40, 35, 45, 35]
    for want, got in zip(fresh, reused, strict=True):
        for a, b in zip(want, got, strict=True):
            assert same_bits(a, b)


@pytest.mark.parametrize("head_groups", [1, 2])
def test_the_layer_patch_writes_only_the_kv_range_of_counted_items(head_groups):
    """TemplatePlans: `patch_work_kv_ranges` reads an item's batch_idx
    (MlaWorkInfo field 0) and the plan's item count, and writes kv_start and
    kv_end (fields 4, 5) alone, so patching a reused template equals patching
    a fresh one."""
    from atom.model_ops.sparse_mla_work_plan import patch_work_kv_ranges

    rows, items = 40, 29
    gen = torch.Generator(device="cuda").manual_seed(head_groups)
    info = torch.randint(-(2**30), 2**30, (rows + 8, 8), generator=gen, device="cuda")
    info = info.int()
    # Each counted item names a row (shuffled), as a planner's would.
    info[:items, 0] = torch.randperm(rows, generator=gen, device="cuda")[:items].int()
    counts = torch.randint(0, 50, (rows // head_groups,), generator=gen, device="cuda")
    kv_indptr = 7 + torch.cat([counts.new_zeros(1), counts.cumsum(0)]).int()
    work_indptr = torch.tensor([0, 3, items], dtype=torch.int32, device="cuda")
    want = info.clone()
    row = want[:items, 0].long() // head_groups
    want[:items, 4] = kv_indptr[row] - kv_indptr[0]
    want[:items, 5] = kv_indptr[row + 1] - kv_indptr[0]
    patch_work_kv_ranges(info, work_indptr, kv_indptr, rows, head_groups)
    torch.cuda.synchronize()
    assert torch.equal(info, want)
