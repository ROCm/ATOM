# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The FP8 -> FP4 index page conversion on the GPU (`index_landing`): the kernel
against its float64 definition, and what AITER's FP4 scorer then selects against
an index AITER's own writer quantized to FP4 from the bf16 keys."""

import pytest
import torch
from index_landing_helpers import fp4_index_pages, fp8_index_pages

from atom.kv_transfer.disaggregation.index_landing import IndexLanding
from atom.model_ops.indexer.rows import IndexCache, fp4_rows
from atom.model_ops.indexer.score import score_topk

INDEX_DIM, HEADS, TOPK = 144, 32, 512


def _planes(layers, blocks, block_size):
    groups = block_size // 64
    shape = lambda *plane: (layers, blocks, groups, *plane)
    return (
        torch.zeros(shape(4, 64, 16), dtype=torch.uint8, device="cuda"),
        torch.zeros(shape(2, 32, 4), dtype=torch.uint8, device="cuda"),
    )


@pytest.mark.parametrize("block_size", [64, 128])
def test_the_kernel_is_its_definition_on_every_layer(block_size):
    """Scattered pages into scattered blocks: each block's keys and scales are the
    float64 rounding of its page, every other block is left alone."""
    torch.manual_seed(block_size)
    layers, num_pages, blocks = 3, 9, 14
    keys, scales = _planes(layers, blocks, block_size)
    keys.fill_(0xA5), scales.fill_(0x5A)
    landing = IndexLanding(
        keys, scales, num_pages=num_pages, block_size=block_size, index_dim=INDEX_DIM
    )
    landing.start()
    assert (keys[:, 1:] == 0xA5).all()  # the warm-up touched block 0 alone
    keys.fill_(0xA5), scales.fill_(0x5A)
    spread = torch.exp(2 * torch.randn(layers, num_pages, block_size, 1))
    values = torch.randn(layers, num_pages, block_size, 128) * spread
    values[0, 0, 0] = 0  # a zero row keeps the smallest scale
    for layer in range(layers):
        landing.pool[layer] = fp8_index_pages(values[layer], INDEX_DIM).cuda()
    pages, into = [8, 0, 3, 5], [2, 13, 0, 7]
    landing.convert(pages, into)
    for layer in range(layers):
        want_keys, want_scales = fp4_index_pages(landing.pool[layer][pages], block_size)
        assert torch.equal(keys[layer][into].flatten(1), want_keys)
        assert torch.equal(scales[layer][into].flatten(1), want_scales)
    others = [b for b in range(blocks) if b not in into]
    assert (keys[:, others] == 0xA5).all() and (scales[:, others] == 0x5A).all()


@pytest.mark.parametrize("block_size", [64, 128])
def test_it_selects_as_a_natively_quantized_index(block_size):
    """The converted index misses no more of the exact top-k than the one the
    native writer quantized from bf16 does, to 2 % of it."""
    from aiter import indexer_qk_rope_quant_and_cache

    torch.manual_seed(1)
    blocks, rows = 48, 7
    n = blocks * block_size
    # Keys with directions in common, as an index's are; scores then spread.
    basis = torch.randn(12, 128, device="cuda")
    keys = (torch.randn(n, 12, device="cuda") @ basis).to(torch.bfloat16)
    query = torch.randn(rows, HEADS, 12, device="cuda") @ basis
    query = query.to(torch.bfloat16)
    weights = torch.rand(rows, HEADS, device="cuda").to(torch.bfloat16)
    unit, zero = torch.ones(128, device="cuda"), torch.zeros(128, device="cuda")
    normed = keys.float() - keys.float().mean(1, keepdim=True)
    normed = normed / normed.pow(2).mean(1, keepdim=True).add(1e-6).sqrt()
    normed = normed.to(torch.bfloat16)

    native, native_scales = _planes(1, blocks, block_size)
    q4 = torch.empty(rows, HEADS, 64, dtype=torch.uint8, device="cuda")
    q4_scale = torch.empty(rows, 2, 32, HEADS // 16, dtype=torch.uint8, device="cuda")
    w4 = torch.empty_like(weights)

    def write(q, w, k, slots, out):
        indexer_qk_rope_quant_and_cache(
            q,
            out[0],
            w,
            out[1],
            k,
            native.view(-1, 4, 64, 16),
            slots,
            unit,
            zero,
            None,
            None,
            None,
            1e-6,
            32,
            "ue8m0",
            1.0,
            compute_all_q_rope=True,
            q_scale_out=out[2],
            kv_cache_scale=native_scales.view(-1, 2, 32, 4),
            scale_layout="opus",
            rope_dim=0,
        )

    slots = torch.arange(n, device="cuda")
    for first in range(0, n, rows):
        k = keys[first : first + rows]
        part = slice(0, k.shape[0])
        write(
            query[part],
            weights[part],
            k,
            slots[first : first + rows],
            (q4[part], w4[part], q4_scale[part]),
        )
    skip = torch.full((rows,), -1, device="cuda")
    write(query, weights, keys[:rows], skip, (q4, w4, q4_scale))

    converted, converted_scales = _planes(1, blocks, block_size)
    landing = IndexLanding(
        converted,
        converted_scales,
        num_pages=blocks,
        block_size=block_size,
        index_dim=INDEX_DIM,
    )
    landing.start()
    landing.pool[0] = fp8_index_pages(
        normed.float().view(blocks, block_size, 128), INDEX_DIM
    )
    landing.convert(list(range(blocks)), list(range(blocks)))

    exact = torch.relu(torch.einsum("rhd,kd->rhk", query.double(), normed.double()))
    exact = (exact * weights.double()[..., None]).sum(1).topk(TOPK, dim=1).indices
    launch = fp4_rows(
        torch.full((rows,), n, dtype=torch.int32, device="cuda"),
        n,
        None,
        None,
        heads=HEADS,
        page_size=block_size,
        layout="mfma",
        row_tables=torch.arange(blocks, dtype=torch.int32, device="cuda")
        .expand(rows, -1)
        .contiguous(),
        row_starts=torch.arange(rows + 1, dtype=torch.int32, device="cuda"),
    )

    def recall(planes):
        cache = IndexCache(
            planes[0].view(-1, 4, 64, 16),
            planes[1].view(-1, 2, 32, 4),
            block_size,
            "mfma",
        )
        picked = score_topk(
            (q4.unsqueeze(1), q4_scale.unsqueeze(1)), w4, cache, launch, topk=TOPK
        )
        hits = [len(set(p.tolist()) & set(e.tolist())) for p, e in zip(picked, exact)]
        return sum(hits) / (rows * TOPK)

    got = recall((converted, converted_scales))
    want = recall((native, native_scales))
    assert want > 0.5 and got > want - 0.02, (got, want)
