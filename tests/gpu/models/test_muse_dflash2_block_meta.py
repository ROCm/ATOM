# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""MuseSparkDFlash2.build_block_metadata's fused block-staging kernel
(``_stage_block_fused_kernel``) against the proposer/torch chain it replaces
(``_stage_anchors_kernel`` + the ``anchor + 1..T`` ramp + ``_stage_block_kernel``
+ ``AllocationCap.apply``): bit-exact ids, anchor positions, block positions,
slots, context lengths and the ``ctx_n`` word, with the allocation given on the
host or published on the device and with or without in-launch ``ctx_n``."""

import numpy as np
import pytest
import torch

T, ENTRY = 8, 16


def _reference(
    block_tables,
    next_ids,
    positions,
    rows,
    alloc_pages,
    scheduled_bs,
    pad_ctx,
    vocab_max,
):
    from atom.models.dspark_draft import AllocationCap
    from atom.spec_decode.dspark_proposer import (
        _stage_anchors_kernel,
        _stage_block_kernel,
    )

    dev = block_tables.device
    running_bs = block_tables.shape[0]
    anchor_positions = torch.full((running_bs,), -1, dtype=torch.int64, device=dev)
    ids_out = torch.full((running_bs,), -1, dtype=torch.int32, device=dev)
    _stage_anchors_kernel[(running_bs,)](
        ids_out,
        anchor_positions,
        next_ids,
        positions,
        rows,
        scheduled_bs,
        vocab_max,
        num_warps=1,
    )
    block_positions = anchor_positions.view(running_bs, 1) + torch.arange(
        1, T + 1, dtype=torch.int64, device=dev
    ).view(1, T)
    slots = torch.empty(running_bs, T, dtype=torch.int64, device=dev)
    ctx_lens = torch.empty(running_bs, dtype=torch.int32, device=dev)
    _stage_block_kernel[(running_bs,)](
        slots,
        ctx_lens,
        block_positions,
        anchor_positions,
        block_tables,
        scheduled_bs,
        ENTRY,
        block_tables.shape[1],
        pad_ctx,
        T=T,
        num_warps=1,
    )
    cap = AllocationCap(running_bs, dev)
    alloc = cap.apply(alloc_pages, scheduled_bs, block_positions, slots, ENTRY)
    torch.minimum(ctx_lens, alloc, out=ctx_lens)
    return ids_out, anchor_positions, block_positions, slots, ctx_lens


@pytest.mark.parametrize("ctx_n_provided", [False, True])
@pytest.mark.parametrize("alloc_on_device", [False, True])
@pytest.mark.parametrize("running_bs,scheduled_bs", [(1, 1), (4, 3), (8, 8)])
def test_build_block_metadata_matches_staging_chain(
    running_bs, scheduled_bs, alloc_on_device, ctx_n_provided
):
    from types import SimpleNamespace

    from atom.models.dspark_draft import AllocationCap
    from atom.models.muse_spark.dflash2 import MuseSparkDFlash2

    torch.manual_seed(running_bs)
    dev = torch.device("cuda")
    vocab_size = 202048
    vocab_max = vocab_size - 1
    max_bs = 16
    W = 512  # 8K-token table
    block_tables = torch.randint(
        1, 50000, (running_bs, W), dtype=torch.int32, device=dev
    )
    choices = [0, 5, 127, 3000, 4100, 8100, W * ENTRY - 3, W * ENTRY - T - 1]
    anchors = torch.tensor(
        [choices[i % len(choices)] for i in range(running_bs)],
        dtype=torch.int64,
        device=dev,
    )
    positions = torch.zeros(10 * scheduled_bs * 8, dtype=torch.int64, device=dev)
    rows = torch.arange(scheduled_bs, dtype=torch.int64, device=dev) * 8 + 7
    positions[rows] = anchors[:scheduled_bs]
    next_ids = torch.randint(
        -3, vocab_size + 5, (scheduled_bs,), dtype=torch.int32, device=dev
    )
    alloc_host = np.array(
        [
            int(anchor) // ENTRY + 1 + (i % 2)
            for i, anchor in enumerate(anchors[:scheduled_bs].tolist())
        ],
        dtype=np.int32,
    )
    # The published form: stale garbage past the scheduled rows.
    alloc_dev = torch.full((running_bs,), 9, dtype=torch.int32, device=dev)
    alloc_dev[:scheduled_bs] = torch.from_numpy(alloc_host).to(dev)
    alloc_dev_before = alloc_dev.clone()
    pad_ctx = 1 + T
    want = _reference(
        block_tables,
        next_ids,
        positions,
        rows,
        alloc_host,
        scheduled_bs,
        pad_ctx,
        vocab_max,
    )

    model = SimpleNamespace(
        vocab_size=vocab_size,
        _alloc_cap=AllocationCap(max_bs, dev),
    )
    anchor_positions = torch.full((running_bs,), -1, dtype=torch.int64, device=dev)
    ids_out = torch.full((running_bs,), -1, dtype=torch.int32, device=dev)
    block_positions = torch.full((running_bs, T), -1, dtype=torch.int64, device=dev)
    slots = torch.full((running_bs, T), -1, dtype=torch.int64, device=dev)
    ctx_lens = torch.full((running_bs,), -1, dtype=torch.int32, device=dev)
    ctx_n = (
        torch.full((1,), -1, dtype=torch.int32, device=dev) if ctx_n_provided else None
    )
    MuseSparkDFlash2.build_block_metadata(
        model,
        None,
        block_tables,
        anchor_positions,
        block_positions,
        slots,
        ctx_lens,
        alloc_dev if alloc_on_device else alloc_host,
        scheduled_bs,
        ENTRY,
        pad_ctx,
        stage=(next_ids, positions, rows, ids_out),
        ctx_n_tensor=ctx_n,
    )

    ids_want, anchors_want, pos_want, slots_want, ctx_want = want
    assert torch.equal(ids_out, ids_want)
    assert torch.equal(anchor_positions, anchors_want)
    assert torch.equal(block_positions, pos_want)
    assert torch.equal(slots, slots_want)
    assert torch.equal(ctx_lens, ctx_want)
    if ctx_n_provided:
        assert torch.equal(ctx_n, torch.full((1,), T, dtype=torch.int32, device=dev))
    else:
        assert ctx_n is None
    if alloc_on_device:
        # Without ctx_n_tensor the kernel gets alloc[:1] as a dummy pointer:
        # write_ctx_n == 0 must leave the allocation untouched.
        assert torch.equal(alloc_dev, alloc_dev_before)
