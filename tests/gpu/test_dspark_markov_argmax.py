# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The Markov sampling op's contract: the destination, and the row it biased by.

The W1 gather lives inside stage 1 -- every tile program reads those rows to
form the bias, so a separate `index_select` would be a launch that reads what
the kernel is about to read anyway. That makes the gathered row the op's only
return value, and the confidence head downstream consumes it, so it has to be
the same row the bias was formed from rather than merely a plausible one.

The ids leave through `out` and nothing else. `out` is required for that
reason: `torch.compile` may functionalize the call, and the handle it would
hand back then is a copy, so a returned id tensor could not be trusted.

This half holds the fused kernel's tests. The contract on CPU tensors (the
torch body, the shape and id checks), which needs no GPU, is
tests/compile_only/test_dspark_markov_argmax.py; it imports `_tables` and
`_ids` from here.
"""

import pytest
import torch

from atom.model_ops.dspark_markov_argmax import (
    _torch_dspark_markov_argmax,
    dspark_markov_argmax,
)


def _tables(rows, vocab, rank, device, seed=1201):
    torch.manual_seed(seed)
    kwargs = {"dtype": torch.bfloat16, "device": device}
    return (
        torch.randn(rows, vocab, **kwargs),
        torch.randint(0, vocab, (rows,), dtype=torch.int64, device=device),
        torch.randn(vocab, rank, **kwargs),
        torch.randn(vocab, rank, **kwargs),
    )


def _ids(rows, device, dtype=torch.int64):
    return torch.empty(rows, dtype=dtype, device=device)


def test_fused_gathers_the_same_row_it_biases_with():
    """Fused against the torch body: the ids, and the row bit for bit.

    The row is the strict half -- a gather is exact, so anything but equality
    means stage 1 published a different row than it biased with, and the
    confidence head would drift with nothing pointing back here. The ids are
    equal up to accumulation order (see the op's module docstring); a tie
    closer than that would be the one thing this could not distinguish, which
    random logits make vanishingly unlikely.
    """
    base, prev, w1, w2 = _tables(7, 2048, 128, "cuda")
    ids, ref_ids = _ids(7, "cuda"), _ids(7, "cuda")
    embed = dspark_markov_argmax(base, prev, w1, w2, ids)
    ref_embed = _torch_dspark_markov_argmax(base, prev, w1, w2, ref_ids)
    # Armed: a batch whose rows all shared a previous token would pass with
    # the gather reading any single row.
    assert len(set(prev.tolist())) > 1
    assert torch.equal(embed, ref_embed)
    assert torch.equal(embed, w1[prev])
    assert torch.equal(ids, ref_ids)


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_fused_reads_and_writes_the_strided_columns_it_is_given(dtype):
    """The production spelling: both ids are columns of one `[B, T + 1]` block.

    `out_ids[:, k]` carries stride `T + 1`, so a kernel that assumed unit
    stride would bias each row with another position's token on the way in and
    land each id in another position's slot on the way out -- in bounds, never
    a fault, and visible only as a draft that gets rejected more often.

    int32 is the one that matters: a draft's id block comes from
    `anchor_ids.new_empty`, so the store is narrowing as well as moving, and a
    kernel that only stored int64 would corrupt the neighbouring column.
    """
    torch.manual_seed(5)
    rows, width, vocab, rank = 6, 5, 2048, 128
    out_ids = torch.randint(0, vocab, (rows, width + 1), dtype=dtype, device="cuda")
    base = torch.randn(rows, vocab, dtype=torch.bfloat16, device="cuda")
    w1 = torch.randn(vocab, rank, dtype=torch.bfloat16, device="cuda")
    w2 = torch.randn(vocab, rank, dtype=torch.bfloat16, device="cuda")
    for k in range(width):
        prev = out_ids[:, k]
        # Armed: a contiguous column would make this the test above again.
        assert not prev.is_contiguous() and prev.stride(0) == width + 1
        ref_ids = _ids(rows, "cuda", dtype)
        ref_embed = _torch_dspark_markov_argmax(base, prev, w1, w2, ref_ids)
        embed = dspark_markov_argmax(base, prev, w1, w2, out_ids[:, k + 1])
        assert torch.equal(embed, ref_embed), k
        assert torch.equal(out_ids[:, k + 1], ref_ids), k


class _TpGroup:
    """`dspark_markov_argmax_tp`'s group, over shards run one after another:
    `all_gather` returns every shard's `(max, id)` pack, rank order."""

    def __init__(self, packs):
        self.world_size = len(packs)
        self._packs = packs

    def all_gather(self, packed, dim, use_custom):
        assert dim == 0
        return torch.cat(self._packs)


@pytest.mark.parametrize("tp", [2, 4, 8])
@pytest.mark.parametrize("rows", [1, 32, 160])
def test_sharded_sampling_matches_the_whole_vocab(tp, rows):
    """Each rank's `(max, id)` over its vocab shard, reduced across ranks, is
    the whole-vocab op's id and gathered row, bit for bit -- including a
    maximum tied across two shards, where the lower id must win."""
    from atom.model_ops.dspark_markov_argmax import _launch, dspark_markov_argmax_tp

    vocab, rank = 129280, 256
    base, prev, w1, w2 = _tables(rows, vocab, rank, "cuda")
    w1, w2 = w1 * 0.05, w2 * 0.05
    # an exact tie between ids in the first and last shard: same base logit,
    # same Markov column, so the same biased logit -- the lower id must win
    base[0, 1000] = base[0, vocab - 7] = 80.0
    w2[vocab - 7] = w2[1000]
    ref = _ids(rows, "cuda", torch.int32)
    ref_embed = dspark_markov_argmax(base, prev, w1, w2, ref)
    assert ref[0].item() == 1000
    shard = vocab // tp
    packs = []
    for r in range(tp):
        packed = torch.empty(rows, 2, dtype=torch.float32, device="cuda")
        _launch(
            base[:, r * shard : (r + 1) * shard],
            prev,
            w1,
            w2,
            ref,
            r * shard,
            packed,
        )
        packs.append(packed)
    for r in range(tp):
        out = _ids(rows, "cuda", torch.int32)
        embed = dspark_markov_argmax_tp(
            base[:, r * shard : (r + 1) * shard],
            prev,
            w1,
            w2,
            out,
            r * shard,
            _TpGroup(packs),
        )
        torch.testing.assert_close(out, ref, rtol=0, atol=0)
        torch.testing.assert_close(embed, ref_embed, rtol=0, atol=0)


@pytest.mark.parametrize("tp", [1, 4])
def test_an_all_nan_row_drafts_id_0_at_a_vocab_off_the_tile_width(tp):
    """An all-NaN row drafts id 0, as `torch.argmax` does, also where the
    (shard) vocab is not a multiple of the V tile, so its tail tile has no
    hit: one GPU at V = 129 * 128 + 64, and four shards of that width (V4.1
    at TP4 has 32320, %128 = 64). Other rows are unaffected."""
    from atom.model_ops.dspark_markov_argmax import _launch, dspark_markov_argmax_tp

    shard, rows, rank = 129 * 128 + 64, 3, 32
    vocab = shard * tp
    base, prev, w1, w2 = _tables(rows, vocab, rank, "cuda")
    w1, w2 = w1 * 0.05, w2 * 0.05
    base[1] = float("nan")
    ref = _ids(rows, "cuda", torch.int32)
    dspark_markov_argmax(base[[0, 2]], prev[[0, 2]], w1, w2, ref[:2])
    if tp == 1:
        out = _ids(rows, "cuda", torch.int32)
        dspark_markov_argmax(base, prev, w1, w2, out)
    else:
        packs = []
        for r in range(tp):
            packed = torch.empty(rows, 2, dtype=torch.float32, device="cuda")
            _launch(
                base[:, r * shard : (r + 1) * shard],
                prev,
                w1,
                w2,
                ref,
                r * shard,
                packed,
            )
            packs.append(packed)
        out = _ids(rows, "cuda", torch.int32)
        dspark_markov_argmax_tp(base[:, :shard], prev, w1, w2, out, 0, _TpGroup(packs))
    assert out[1].item() == 0
    assert out[0].item() == ref[0].item() and out[2].item() == ref[1].item()


@pytest.mark.parametrize("num_j", [2, 4, 8])
@pytest.mark.parametrize("rows", [1, 32, 160, 2048])
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_argmax_gather_is_the_three_ops_it_replaces(num_j, rows, dtype):
    """`argmax_gather` against `argmax` over j, the id gather at the winner
    and the copy -- with ties across j and NaN values, written into a strided
    integer column."""
    from atom.model_ops.dspark_markov_argmax import argmax_gather

    g = torch.Generator(device="cuda").manual_seed(rows * num_j)
    vals = torch.randint(0, 4, (num_j, rows), device="cuda", generator=g).float()
    ids = torch.randint(0, 129280, (num_j, rows), device="cuda", generator=g).float()
    vals[torch.rand(num_j, rows, device="cuda", generator=g) < 0.1] = float("nan")
    pairs = torch.stack((vals, ids), dim=-1).contiguous()
    winner = pairs[:, :, 0].argmax(dim=0)
    ref = pairs[:, :, 1].gather(0, winner.unsqueeze(0)).squeeze(0).to(dtype)

    block = torch.full((rows, 3), -1, dtype=dtype, device="cuda")
    argmax_gather(pairs, block[:, 1])
    assert torch.equal(block[:, 1], ref)
    # the neighbouring columns are untouched
    assert torch.all(block[:, 0] == -1) and torch.all(block[:, 2] == -1)


@pytest.mark.parametrize("rows", [1, 5, 160])
def test_confidence_head_matches_the_fp32_reference(rows):
    """The head's GPU path (concat, BF16 GEMV with FP32 output, sigmoid)
    against the FP32 reference it replaces, on a [B, T, H] strided hidden."""
    from atom.models.deepseek_v4_dspark import DSparkConfidenceHead

    hidden_size, rank = 5120, 256
    head = DSparkConfidenceHead(hidden_size, rank).cuda().to(torch.bfloat16)
    with torch.no_grad():
        head.proj.weight.normal_(std=0.02)
    g = torch.Generator(device="cuda").manual_seed(rows)
    big = torch.randn(rows, 5, 2, hidden_size, device="cuda", generator=g)
    hidden = big.to(torch.bfloat16)[:, :, 1]
    embeds = torch.randn(rows, 5, rank, device="cuda", generator=g).bfloat16()
    ref = torch.sigmoid(
        torch.nn.functional.linear(
            torch.cat([hidden, embeds], dim=-1).float(), head.proj.weight.float()
        ).squeeze(-1)
    )
    out = head(hidden, embeds)
    assert out.dtype == torch.float32 and out.shape == (rows, 5)
    torch.testing.assert_close(out, ref, rtol=1e-5, atol=1e-6)


def test_sharded_step_writes_its_embed_column_in_place():
    """`embed_out` receives the step's W1[x] rows: a [B, T, r] block filled
    column by column equals the stack of fresh results."""
    from atom.model_ops.dspark_markov_argmax import dspark_markov_argmax_tp

    rows, steps, vocab, rank, tp = 32, 5, 129280, 256, 2
    base, prev, w1, w2 = _tables(rows, vocab, rank, "cuda")
    shard = vocab // tp
    block = w1.new_empty(rows, steps, rank)
    fresh = []
    for k in range(steps):
        packed = torch.empty(rows, 2, dtype=torch.float32, device="cuda")
        from atom.model_ops.dspark_markov_argmax import _launch

        _launch(
            base[:, :shard], prev, w1, w2, _ids(rows, "cuda", torch.int32), 0, packed
        )
        group = _TpGroup([packed, packed])
        fresh.append(
            dspark_markov_argmax_tp(
                base[:, :shard], prev, w1, w2, _ids(rows, "cuda", torch.int32), 0, group
            )
        )
        dspark_markov_argmax_tp(
            base[:, :shard],
            prev,
            w1,
            w2,
            _ids(rows, "cuda", torch.int32),
            0,
            group,
            embed_out=block[:, k],
        )
    assert torch.equal(block, torch.stack(fresh, dim=1))
