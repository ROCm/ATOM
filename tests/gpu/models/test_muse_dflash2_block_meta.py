# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""MuseSparkDFlash2.build_block_metadata's fused block-staging kernel
(``stage_block_fused_kernel``) against the proposer/torch chain it replaces
(``_stage_anchors_kernel`` + the ``anchor + 1..T`` ramp + ``_stage_block_kernel``
+ ``AllocationCap.apply``): bit-exact ids, anchor positions, block positions,
slots, context lengths and the ``ctx_n`` word, with the allocation given on the
host or published on the device and with or without in-launch ``ctx_n``. Also
the fused LM head's metadata tail (``k_muse_lm_head_and_verify_pub``) against
``build_block_metadata`` on the same inputs, bit for bit."""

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
    from types import SimpleNamespace

    from atom.models.dspark_draft import AllocationCap
    from atom.models.muse_spark.dflash2 import MuseSparkDFlash2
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
    model = SimpleNamespace(_alloc_cap=AllocationCap(running_bs, dev))
    MuseSparkDFlash2.prepare_paged_block(
        model,
        None,
        block_tables,
        block_positions,
        slots,
        ctx_lens,
        alloc_pages,
        scheduled_bs,
        ENTRY,
    )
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
        # Without ctx_n_tensor the kernel gets alloc itself as the unused
        # ctx_n_ptr: write_ctx_n == 0 must leave the allocation untouched.
        assert torch.equal(alloc_dev, alloc_dev_before)


def _run_lm_head_meta_tail(
    dev,
    block_tables,
    positions,
    input_ids,
    alloc_dev,
    pad_ctx_len,
    vocab_max,
):
    """One launch of ``k_muse_lm_head_and_verify_pub`` on a single rank over
    1 all-zero tile, with its fused metadata tail enabled; returns the verify
    outputs and the block-metadata buffers it wrote."""
    import ctypes

    from atom.models.muse_spark.mono import hipmod
    from atom.models.muse_spark.mono.v2 import lm_head_abi

    kernel = hipmod.load_kernels(
        lm_head_abi.KERNEL_NAME,
        {
            lm_head_abi.KERNEL_ENTRY_LM_VERIFY_PUB: hipmod.EntryRequirement(
                lm_head_abi.NTHR, ctypes.sizeof(lm_head_abi.LmHeadVerifyPubArgs)
            )
        },
    )[lm_head_abi.KERNEL_ENTRY_LM_VERIFY_PUB]
    # 16 vocab rows = 1 tile of packed bf16 [16, 8192] (256 KiB); all-zero
    # weights make every row's logit equal, so every head argmax picks id 0.
    weight = torch.zeros((256 * 1024,), dtype=torch.uint8, device=dev)
    hidden = torch.zeros((T, 8192), dtype=torch.bfloat16, device=dev)
    scratch = torch.zeros(lm_head_abi.SCRATCH_BYTES, dtype=torch.uint8, device=dev)
    # 8 KiB of the IPC arena: epoch word 0 at EPOCH_OFF (the kernel runs epoch
    # 1, par 1). The seven peer ranks' par-1 slots are pre-seeded with the
    # non-sentinel (-inf, 0x7FFFFFFF) so CTA 0's reduce never spins on them;
    # this rank's par-1 slots start as LH_SENT (0xFFFFFFFF) for the push.
    arena = torch.zeros(8192, dtype=torch.uint8, device=dev)
    arena32 = arena[:1024].view(torch.int32).view(128, 2)
    arena32[(1 * 8 + 0) * 8 : (1 * 8 + 1) * 8] = -1
    neg_inf = torch.tensor([-8388608, 0x7FFFFFFF], dtype=torch.int32, device=dev)
    arena32[(1 * 8 + 1) * 8 : (1 * 8 + 8) * 8] = neg_inf
    verify_ring = torch.zeros(512, dtype=torch.uint8, device=dev)
    head_ids = torch.full((T,), -1, dtype=torch.int32, device=dev)
    out_ids = torch.full((T,), -1, dtype=torch.int32, device=dev)
    spec_status = torch.full((3,), -1, dtype=torch.int32, device=dev)
    next_ids = torch.full((1,), -1, dtype=torch.int32, device=dev)
    launches = torch.zeros(2, dtype=torch.int64, device=dev)
    meta_ids = torch.full((1,), -1, dtype=torch.int32, device=dev)
    anchor_positions = torch.full((1,), -1, dtype=torch.int64, device=dev)
    block_positions = torch.full((T,), -1, dtype=torch.int64, device=dev)
    slots = torch.full((T,), -1, dtype=torch.int64, device=dev)
    ctx_lens = torch.full((1,), -1, dtype=torch.int32, device=dev)
    ctx_n = torch.full((1,), -1, dtype=torch.int32, device=dev)

    args = lm_head_abi.LmHeadVerifyPubArgs()
    args.rank = 0
    args.nrank = 1
    args.vocab_shard = 16
    args.ntiles = 1
    args.weight = int(weight.data_ptr())
    args.hidden = int(hidden.data_ptr())
    args.out_ids = int(head_ids.data_ptr())
    args.scratch = int(scratch.data_ptr())
    args.arena_local = int(arena.data_ptr())
    args.arena_peer = (ctypes.c_uint64 * 8)(*([int(arena.data_ptr())] * 8))
    args.mult = 1.0
    args.verify_ring = int(verify_ring.data_ptr())
    args.v_scratch = int(scratch.data_ptr())
    args.head_ids = int(head_ids.data_ptr())
    args.input_ids = int(input_ids.data_ptr())
    args.v_out_ids = int(out_ids.data_ptr())
    args.spec_status = int(spec_status.data_ptr())
    args.next_ids = int(next_ids.data_ptr())
    args.launches = int(launches.data_ptr())
    from types import SimpleNamespace

    from atom.models.muse_spark.mono.v2.lm_head import MuseV2VerifyHead

    meta_plan = {
        "anchor_positions": anchor_positions,
        "block_tables": block_tables,
        "block_tables_stride0": int(block_tables.stride(0)),
        "block_tables_cols": int(block_tables.shape[1]),
        "alloc_dev": alloc_dev,
        "next_ids": next_ids,
        "positions": positions,
        "rows": spec_status[2:3],
        "ids_out": meta_ids,
        "block_positions": block_positions.view(1, T),
        "slots": slots.view(1, T),
        "ctx_lens": ctx_lens,
        "ctx_n_tensor": ctx_n,
        "entry_tokens": ENTRY,
        "vocab_max": vocab_max,
        "pad_ctx_len": pad_ctx_len,
    }
    verifier_stub = SimpleNamespace(spec_status=spec_status)
    MuseV2VerifyHead._fill_fused_meta_args(args.meta, meta_plan, verifier_stub)
    assert args.meta.flags == (
        lm_head_abi.META_FLAG_ENABLE | lm_head_abi.META_FLAG_WRITE_CTX_N
    )
    kernel.launch(args, (lm_head_abi.NCTA, 1, 1), (lm_head_abi.NTHR, 1, 1))
    torch.cuda.synchronize()
    verify = (head_ids, out_ids, spec_status, next_ids, launches)
    meta_out = (meta_ids, anchor_positions, block_positions, slots, ctx_lens, ctx_n)
    return verify, meta_out


@pytest.mark.arch("gfx950")
@pytest.mark.parametrize(
    "num_acc,anchor,alloc_pages",
    [
        (7, 5, 2),  # short context: every row in the table and inside the cap
        (0, 127, 1),  # cap-clamped: the first page ends before the anchor
        (4, 512 * ENTRY - 3, 600),  # past-table OOB tail, cap covers the anchor
        (3, 3000, 250),  # mid context, allocation just past anchor + T + 1
    ],
)
def test_lm_head_fused_meta_tail_matches_build_block_metadata(
    num_acc, anchor, alloc_pages
):
    from types import SimpleNamespace

    from atom.models.dspark_draft import AllocationCap
    from atom.models.muse_spark.dflash2 import MuseSparkDFlash2

    torch.manual_seed(41)
    dev = torch.device("cuda")
    vocab_size = 202048
    vocab_max = vocab_size - 1
    W = 512  # 8K-token table
    pad_ctx_len = 1 + T
    block_tables = torch.randint(1, 50000, (1, W), dtype=torch.int32, device=dev)
    # positions[row] is the anchor of the verified step with num_acc accepted
    # tokens: the lm-head tail reads positions[spec_status[2] == num_acc].
    positions = torch.full((T,), 7, dtype=torch.int64, device=dev)
    positions[num_acc] = anchor
    # Draft rows input_ids[1..7] against the all-zero picks: row p matches
    # while input_ids[p + 1] == 0, and the first non-zero row stops acceptance.
    input_ids = torch.zeros(T, dtype=torch.int32, device=dev)
    if num_acc < T - 1:
        input_ids[num_acc + 1] = 9
    alloc_dev = torch.tensor([alloc_pages], dtype=torch.int32, device=dev)
    verify, meta_out = _run_lm_head_meta_tail(
        dev, block_tables, positions, input_ids, alloc_dev, pad_ctx_len, vocab_max
    )
    head_ids, out_ids, spec_status, next_ids, launches = verify
    meta_ids, anchor_positions, block_positions, slots, ctx_lens, ctx_n = meta_out
    assert torch.equal(head_ids, torch.zeros(T, dtype=torch.int32, device=dev))
    assert spec_status.tolist() == [num_acc, T - 1 - num_acc, num_acc]
    assert next_ids.tolist() == [0]
    assert launches.tolist() == [1, 0]
    if num_acc == T - 1:
        assert out_ids.tolist() == [0] * T
    else:
        assert out_ids.tolist() == [0] * (num_acc + 1) + [-1] * (T - num_acc - 1)

    rows = spec_status[2:3]
    model = SimpleNamespace(vocab_size=vocab_size, _alloc_cap=AllocationCap(1, dev))
    ref_ids = torch.full((1,), -7, dtype=torch.int32, device=dev)
    ref_anchor = torch.full((1,), -7, dtype=torch.int64, device=dev)
    ref_pos = torch.full((1, T), -7, dtype=torch.int64, device=dev)
    ref_slots = torch.full((1, T), -7, dtype=torch.int64, device=dev)
    ref_ctx = torch.full((1,), -7, dtype=torch.int32, device=dev)
    ref_ctx_n = torch.full((1,), -7, dtype=torch.int32, device=dev)
    MuseSparkDFlash2.build_block_metadata(
        model,
        None,
        block_tables,
        ref_anchor,
        ref_pos,
        ref_slots,
        ref_ctx,
        alloc_dev,
        1,
        ENTRY,
        pad_ctx_len,
        stage=(next_ids, positions, rows, ref_ids),
        ctx_n_tensor=ref_ctx_n,
    )
    assert torch.equal(meta_ids, ref_ids)
    assert torch.equal(anchor_positions, ref_anchor)
    assert torch.equal(block_positions.view(1, T), ref_pos)
    assert torch.equal(slots.view(1, T), ref_slots)
    assert torch.equal(ctx_lens, ref_ctx)
    assert torch.equal(ctx_n, ref_ctx_n)
    assert anchor_positions.tolist() == [anchor]
