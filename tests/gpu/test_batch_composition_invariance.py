# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A sequence's per-seq work must not depend on who shares its batch: the SWA
ring a resumed chunk reads back, written by the `swa_write` Triton kernel.

The same property for the compress plans, and why it is tested at all, is in
tests/test_batch_composition_invariance.py. Here: the rows a sequence writes
into its own ring slot must not move because a different-length sequence
shares the forward. `write_per_batch` is the thing to watch -- the model passes
`min(window_size, max_seqlen_q)`, and `max_seqlen_q` is a BATCH maximum, so it
is the one per-seq input that a batch-mate can change.
"""

import pytest

_HEAD_DIM = 16
_RING_SLOTS = 11
_NUM_SLOTS = 5
_BLOCK_SIZE = 256


def _swa_env():
    import torch

    from atom.model_ops.attentions.pool_layout.v4_pool_geometry import (
        CSA_RATIO,
        DENSE_RATIO,
        HCA_RATIO,
        UnifiedPoolGeometry,
    )
    from atom.model_ops.v4_kernels.state_writes import swa_write

    geo = UnifiedPoolGeometry(
        [DENSE_RATIO, CSA_RATIO, HCA_RATIO],
        num_blocks=2,
        num_slots=_NUM_SLOTS,
        ring_slots=_RING_SLOTS,
        block_size=_BLOCK_SIZE,
    )
    return torch, geo, swa_write, (DENSE_RATIO, CSA_RATIO, HCA_RATIO)


def _run_swa(torch, geo, swa_write, ratio, seqs, window):
    """`seqs` = [(start_pos, n_tok, slot, kv)] -> the written plane."""
    dev = "cuda"
    cu = torch.zeros(len(seqs) + 1, dtype=torch.int32, device=dev)
    cu[1:] = torch.cumsum(
        torch.tensor([n for _, n, _, _ in seqs], dtype=torch.int32), 0
    ).to(dev)
    positions = torch.cat(
        [torch.arange(s, s + n, dtype=torch.int32) for s, n, _, _ in seqs]
    ).to(dev)
    kv = torch.cat([t for _, _, _, t in seqs]).to(dev)
    slots = torch.tensor([sl for _, _, sl, _ in seqs], dtype=torch.int32, device=dev)
    plane = torch.zeros(geo.plane_rows, _HEAD_DIM, dtype=torch.bfloat16, device=dev)
    # What deepseek_v4.py passes: the window, capped by the batch's longest seq.
    wpb = min(window, max(n for _, n, _, _ in seqs))
    swa_write(
        kv,
        positions,
        cu,
        slots,
        plane,
        geo.window_params(ratio),
        wpb,
        batch_id_per_q_token=torch.zeros_like(positions),
    )
    torch.cuda.synchronize()
    return plane


@pytest.mark.parametrize("mate_len", [4, 40, 512])
def test_swa_write_ring_is_independent_of_batch_mates(mate_len):
    """The cut sequence's ring rows, alone vs beside a shorter/longer mate."""
    torch, geo, swa_write, ratios = _swa_env()
    torch.manual_seed(0)
    n_cut = 64  # the sequence whose state a later chunk resumes from
    cut_kv = torch.randn(n_cut, _HEAD_DIM, dtype=torch.bfloat16)
    mate_kv = torch.randn(mate_len, _HEAD_DIM, dtype=torch.bfloat16)
    cut = (0, n_cut, 3, cut_kv)
    mate = (0, mate_len, 0, mate_kv)
    window = 8

    for ratio in ratios:
        alone = _run_swa(torch, geo, swa_write, ratio, [cut], window)
        with_mate = _run_swa(torch, geo, swa_write, ratio, [cut, mate], window)
        rows = [geo.window_params(ratio).index(3, p) for p in range(n_cut)]
        rows = sorted(set(rows))
        a = alone[rows]
        b = with_mate[rows]
        assert torch.equal(a, b), (
            f"ratio={ratio} mate_len={mate_len}: the cut sequence's ring rows "
            f"changed because a {mate_len}-token sequence shared the batch; "
            f"max|diff|={(a.float() - b.float()).abs().max()}"
        )


def test_swa_write_masks_programs_a_long_mate_adds():
    """A sequence shorter than `write_per_batch` must no-op the extra programs.

    The grid is `(bs, write_per_batch)` and `write_per_batch` rises with the
    batch's longest sequence, so a short sequence gets programs it does not own
    the moment a long one joins -- alone it gets none. Those programs index
    `cu + tok_n - write_per_batch + j`, which runs NEGATIVE for them; unmasked
    they would read another sequence's kv and scatter it into this one's ring.
    This is the one place `write_per_batch` is not algebraically inert, so it is
    the case worth pinning.
    """
    torch, geo, swa_write, ratios = _swa_env()
    torch.manual_seed(1)
    window = 8
    n_short = 4  # < window, so a long mate strictly raises write_per_batch
    n_long = 512
    short_kv = torch.randn(n_short, _HEAD_DIM, dtype=torch.bfloat16)
    long_kv = torch.randn(n_long, _HEAD_DIM, dtype=torch.bfloat16)
    # Put the short sequence second so its kv is preceded by the long one's:
    # a negative index would land in real data rather than off the tensor.
    short = (0, n_short, 3, short_kv)
    long_ = (0, n_long, 0, long_kv)

    for ratio in ratios:
        alone = _run_swa(torch, geo, swa_write, ratio, [short], window)
        mixed = _run_swa(torch, geo, swa_write, ratio, [long_, short], window)
        rows = sorted({geo.window_params(ratio).index(3, p) for p in range(n_short)})
        a, b = alone[rows], mixed[rows]
        assert torch.equal(a, b), (
            f"ratio={ratio}: a {n_short}-token sequence's ring changed when a "
            f"{n_long}-token sequence raised write_per_batch from {n_short} to "
            f"{window}; max|diff|={(a.float() - b.float()).abs().max()}"
        )
