# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The ratio verify's top-k / top-p floor (`sampling_filter`'s rule, run by
the renorm over the tile statistics' key counts or, for a floor below them,
over the floor counts): the kept set is `Sampler`'s and the fp64 reference's
(`filtered_p`), and p_f the reference's, on every row of a ragged batch.

The verify's side is what its renorm leaves each row (`renormed_rows`): the
kept set its floor key, p_f from its max and 1 / Z_f. Ids whose logit is
-inf carry no mass either way and are left out of the set comparisons.
"""

import pytest
import torch
from aiter.ops.sampling import top_k_renorm_probs
from spec_lossless_reference import (
    _MASS_ATOL,
    DEV,
    filtered_p,
    per_row,
    renormed_rows,
    sampler_kept,
    tied_rows,
    top_p_clear_of_groups,
)

from atom.model_ops.spec_sampling.verify.layout import TILE
from atom.mono.device.target import wave_size

# The largest vocab the verify takes beside the real one's.
REAL_VOCAB = 129280
RAGGED_VOCAB = 3 * TILE + 123
#: Kimi-K3: past 32 tiles, a slot's tile sums over all 64 lanes.
WIDE_VOCAB = 163840
#: Past a wave of tiles: a lane holds a tile of each of two groups
#: (`layout.tile_groups`), the second ragged.
GROUPS_VOCAB = 300000
#: An odd vocab whose last tile, alone in its group, holds one id.
ODD_GROUPS_VOCAB = wave_size() * TILE + TILE + 1
#: The logits' dtypes whose filtered verify the floor counts serve, each its
#: own build (`logit_format`): the 16-bit keys.
LOGIT_DTYPES = [torch.bfloat16, torch.float16]
#: How far a hard tail's top-p may move off its target to clear every group.
TOP_P_REACH = 0.01


def _assert_is_the_reference(got, logits, temps, top_ks, top_ps):
    """``got`` (`renormed_rows`) against `filtered_p` of the same rows,
    filters and temperatures per row: the same argmax and soundness, the same
    kept set and p_f to rounding on every row whose cut is decided; ->
    the decided rows."""
    ref = filtered_p(logits, temps, top_ks, top_ps)
    # A row of NaN alone has no max to name.
    named = ~logits.float().isnan().all(-1)
    assert torch.equal(got.argmax.long()[named], ref.argmax[named])
    assert torch.equal(got.inv > 0, ref.sound)
    live = logits.float() > float("-inf")
    decided = ~ref.near
    assert torch.equal((got.kept & live)[decided], (ref.kept & live)[decided])
    torch.testing.assert_close(got.p_f[decided], ref.p_f[decided], rtol=1e-4, atol=1e-9)
    sound = ref.sound & decided
    torch.testing.assert_close(
        got.p_f[sound].sum(-1),
        torch.ones(int(sound.sum()), dtype=torch.float64, device=DEV),
        rtol=0,
        atol=1e-5,
    )
    return decided


def _assert_is_samplers(got, logits, temps, top_ks, top_ps, robust_share):
    """``got`` keeps `Sampler`'s set on every row whose cut moves with no
    nudge of its top-p, at least ``robust_share`` of them."""
    ref, _ = sampler_kept(logits, temps, top_ks, top_ps)
    robust = torch.ones(logits.shape[0], dtype=torch.bool, device=DEV)
    if top_ps is not None:
        nudge = torch.full_like(top_ps, 1e-5)
        low = sampler_kept(logits, temps, top_ks, top_ps - nudge)[0]
        high = sampler_kept(logits, temps, top_ks, top_ps + nudge)[0]
        robust = (low == high).all(1)
        assert robust.float().mean() > robust_share
    live = logits.float() > float("-inf")
    assert torch.equal((got.kept & live)[robust], (ref & live)[robust])


@pytest.mark.parametrize("dtype", LOGIT_DTYPES)
def test_the_kept_set_is_samplers_bit_for_bit(dtype):
    """Top-k alone is a count, so the set is exact on every row (`tied_rows`
    keeps clear of 0; see
    test_the_count_rule_splits_only_what_samplers_p_rounds_together): cuts
    inside a tie group keep the group whole, top_k = 1 keeps the max's group,
    top_k >= V and -1 keep everything. Top-p is compared on the rows whose
    cut is not within rounding of top_p; top-p 1.0 keeps everything. Per
    row, one value, and one of each, at a vocab whose last tile is ragged;
    bf16 and fp16 logits."""
    num_tokens, vocab_size = 96, RAGGED_VOCAB
    logits = tied_rows(num_tokens, vocab_size, 113, dtype)
    temps = torch.rand(num_tokens, device=DEV) + 0.3
    top_ks = torch.randint(1, 400, (num_tokens,), device=DEV, dtype=torch.int32)
    top_ks[::8], top_ks[1::8] = 1, vocab_size
    top_ks[2::8], top_ks[3::8] = vocab_size + 9, -1
    top_ps = torch.rand(num_tokens, device=DEV) * 0.98 + 0.01
    top_ps[4::8] = 1.0
    for ks, ps in (
        (top_ks, None),
        (None, top_ps),
        (top_ks, top_ps),
        (int(top_ks[5]), None),
        (None, float(top_ps[5])),
        # `prepare_sample` picks scalar or per-row for each independently.
        (top_ks, float(top_ps[5])),
        (int(top_ks[5]), top_ps),
    ):
        got = renormed_rows(logits, temps, ks, ps)
        per_token_top_ks = per_row(ks, num_tokens, top_ks.dtype)
        per_token_top_ps = per_row(ps, num_tokens, top_ps.dtype)
        args = (logits, temps, per_token_top_ks, per_token_top_ps)
        _assert_is_the_reference(got, *args)
        _assert_is_samplers(got, *args, 0.8)
    # `Sampler`'s own top-k kernel keeps that set too, tie for tie.
    kept = renormed_rows(logits, temps, top_ks, None).kept
    on = top_ks > 0
    probs = (logits / temps[:, None]).softmax(dim=-1, dtype=torch.float32)
    renorm = top_k_renorm_probs(probs[on].contiguous(), top_ks[on].contiguous(), 0)
    assert torch.equal(renorm > 0, kept[on])


def test_ragged_requests_each_keep_their_own_set_at_the_real_vocab():
    """Requests of 0 to 7 draft rows and their bonus rows, each request with
    its own temperature, top-k and top-p, at the real vocab: every row keeps
    its own request's set."""
    widths = torch.tensor([3, 0, 7, 1, 5, 0, 2, 7, 4, 6, 0, 7, 7, 6, 2, 7])
    batch_size = widths.numel()
    num_tokens = int(widths.sum()) + batch_size
    logits = tied_rows(num_tokens, REAL_VOCAB, 173)
    temps = torch.rand(batch_size, device=DEV) + 0.3
    top_ks = torch.randint(1, 400, (batch_size,), device=DEV, dtype=torch.int32)
    top_ks[::5], top_ks[1::7] = -1, REAL_VOCAB
    top_ps = torch.rand(batch_size, device=DEV) * 0.98 + 0.01
    top_ps[2::5] = 1.0

    def per_token(x):
        return None if x is None else x.repeat_interleave((widths + 1).to(DEV))

    for ks, ps in ((top_ks, None), (None, top_ps), (top_ks, top_ps)):
        got = renormed_rows(logits, temps, ks, ps, widths)
        args = (logits, per_token(temps), per_token(ks), per_token(ps))
        _assert_is_the_reference(got, *args)
        # A request's rows stand or fall together, and the real vocab's tie
        # groups are heavy: fewer cuts clear the nudge than above.
        _assert_is_samplers(got, *args, 0.5)


def test_a_cut_inside_a_tie_group_keeps_the_whole_group():
    """Five ids tie for second: top-k 2 keeps all six, and top-p just past
    the max's mass keeps them too (their mass above is the max's alone)."""
    logits = torch.full((1, 1024), -4.0, device=DEV)
    logits[0, 9] = 3.0
    logits[0, [2, 17, 33, 40, 63]] = 1.0
    logits = logits.to(torch.bfloat16)
    temps = torch.ones(1, device=DEV)
    top = torch.softmax(logits.float(), -1)[0, 9].item()
    for ks, ps in ((2, None), (None, top + 1e-3)):
        kept = renormed_rows(logits, temps, ks, ps).kept
        assert kept[0].nonzero().view(-1).tolist() == [2, 9, 17, 33, 40, 63]


def _hard_rows(num_tokens, vocab_size, seed, dtype):
    """Tied rows of ``dtype``, and among them: a masked row, a NaN lane, an
    all-NaN row, an all -inf row, a +inf lane, -0 beside +0, a plateau of
    half the row at its max, an allow-list of 10 ids in -inf, a lone peak
    over zeros, and 30 distinct ids over a flat -1."""
    logits = tied_rows(num_tokens, vocab_size, seed).float()
    logits[0, torch.rand(vocab_size, device=DEV) < 0.3] = float("-inf")
    logits[1, :7] = float("nan")
    logits[2] = float("nan")
    logits[3] = float("-inf")
    logits[4, 11] = float("inf")
    logits[5, 1::2] = 0.0
    logits[5, ::2] = -0.0
    logits[6, : vocab_size // 2] = logits[6].max()
    logits[7] = float("-inf")
    logits[7, torch.randperm(vocab_size, device=DEV)[:10]] = torch.randn(10, device=DEV)
    logits[8] = 0.0
    logits[8, 5] = 10.0
    logits[9] = -1.0
    logits[9, torch.randperm(vocab_size, device=DEV)[:30]] = torch.arange(
        30, device=DEV, dtype=torch.float32
    )
    return logits.to(dtype)


@pytest.mark.parametrize("dtype", LOGIT_DTYPES)
@pytest.mark.parametrize(
    "vocab_size",
    [REAL_VOCAB, RAGGED_VOCAB, WIDE_VOCAB, GROUPS_VOCAB, ODD_GROUPS_VOCAB],
)
def test_hard_tokens_keep_the_reference_set(vocab_size, dtype):
    """Masked, NaN, +-inf and all -inf rows, an allow-list of 10 ids in -inf,
    -0 beside +0 and plateaus that tie thousands of ids at the cut, under
    top-k 1 to 256 (scalar and per request): the reference's set and p_f, and
    no p on a row with a NaN or +inf or nothing finite. A top-p that is off
    (1.0, scalar or per request) changes nothing, bit for bit."""
    num_tokens = 40
    logits = _hard_rows(num_tokens, vocab_size, 191, dtype)
    temps = torch.rand(num_tokens, device=DEV) + 0.3
    top_ks = torch.randint(1, 257, (num_tokens,), device=DEV, dtype=torch.int32)
    top_ks[::7], top_ks[1::9], top_ks[2::11] = 1, 256, -1
    for ks in (top_ks, 1, 20, 50, 256):
        got = renormed_rows(logits, temps, ks)
        per_token_top_ks = per_row(ks, num_tokens, top_ks.dtype)
        _assert_is_the_reference(got, logits, temps, per_token_top_ks, None)
        assert not (got.inv[[1, 2, 3, 4]] > 0).any()
        for ps in (1.0, torch.ones(num_tokens, device=DEV)):
            p_off = renormed_rows(logits, temps, ks, ps)
            for a, b in zip(p_off, got):
                a, b = (t.contiguous().view(torch.uint8) for t in (a, b))
                assert torch.equal(a, b), (vocab_size, ks, ps)


def _peaked_logits(num_tokens, vocab_size, top, mids, bulk, seed):
    """Rows shaped like a served target's: a bulk far below a few hundred
    plausible ids and one clear max."""
    g = torch.Generator(device=DEV).manual_seed(seed)
    x = torch.randn(num_tokens, vocab_size, device=DEV, generator=g) * bulk
    idx = (
        torch.rand(num_tokens, vocab_size, device=DEV, generator=g)
        .topk(mids, dim=-1)
        .indices
    )
    mid = torch.rand(num_tokens, mids, device=DEV, generator=g) * (top - 8) + 6
    x.scatter_(1, idx, mid)
    x[torch.arange(num_tokens, device=DEV), idx[:, 0]] = top
    return x


@pytest.mark.parametrize("dtype", LOGIT_DTYPES)
@pytest.mark.parametrize("vocab_size", [REAL_VOCAB, GROUPS_VOCAB, ODD_GROUPS_VOCAB])
def test_floors_near_and_far_below_the_max_are_the_references(vocab_size, dtype):
    """Peaked rows whose floor lies in the statistics' window, flat rows
    whose floor lies far below it (counted again from the logits), a tie
    group at the top, a NaN row and -inf rows, unfiltered and filtered, four
    draft rows and a bonus row a request; at the real vocab and past a wave
    of tiles."""
    peaked = _peaked_logits(40, vocab_size, 22.0, 300, 2.5, 211)
    flat = torch.randn(10, vocab_size, device=DEV)
    odd = _peaked_logits(10, vocab_size, 12.0, 40, 2.5, 223)
    odd[0, :64] = 10.0  # a tie group at the top
    odd[1, 100:200] = 11.0
    odd[2, 5] = float("nan")
    odd[3, : vocab_size // 2] = float("-inf")
    odd[4] = float("-inf")
    logits = torch.cat((peaked, flat, odd)).to(dtype)
    batch_size = logits.shape[0] // 5
    widths = torch.full((batch_size,), 4)
    temps = torch.tensor([1.0, 0.7, 1.3, 1.0], device=DEV).repeat(batch_size // 4)
    top_ps = torch.tensor([0.95, 0.8, 0.5, 1.0], device=DEV).repeat(batch_size // 4)
    top_ks = torch.tensor([-1, -1, 1000, 50], device=DEV, dtype=torch.int32)
    top_ks = top_ks.repeat(batch_size // 4)

    def per_token(x):
        if x is None or not isinstance(x, torch.Tensor):
            return x
        return x.repeat_interleave(5)

    for ks, ps in ((None, None), (None, 0.95), (top_ks, top_ps)):
        got = renormed_rows(logits, temps, ks, ps, widths)
        decided = _assert_is_the_reference(
            got, logits, per_token(temps), per_token(ks), per_token(ps)
        )
        assert decided.float().mean() > 0.9


def test_a_coarse_bin_past_2_20_ids_takes_the_references_floor():
    """A flat row of more than 2**20 ids on one key just below a lone max
    (more keys between them than the statistics' window, so the floor is
    counted again), and a few ids below that key: the bulk's coarse bin
    holds more fixed-point mass than three 20-bit parts carry
    (`floor_bin_counts._mass_limb_bits`), and the bins past it
    are cut by the mass above them. Top-p keeps the max and the bulk, not the
    ids below."""
    vocab = (1 << 20) + wave_size() * TILE + 5
    logits = torch.zeros(2, vocab, device=DEV)
    logits[:, 7] = 0.01
    logits[:, 100:1100] = -0.01
    logits[1, vocab - 1] = 0.01
    logits = logits.to(torch.bfloat16)
    temps = torch.ones(2, device=DEV)
    got = renormed_rows(logits, temps, None, 0.9)
    decided = _assert_is_the_reference(got, logits, temps, None, 0.9)
    assert decided.all()
    below = torch.zeros(vocab, dtype=torch.bool, device=DEV)
    below[100:1100] = True
    assert torch.equal(got.kept, ~below.expand(2, -1))


@pytest.mark.parametrize("dtype", LOGIT_DTYPES)
def test_hard_tails_take_the_references_floor(dtype):
    """Tie groups at and just below the floor, thousands of mid ids, a tie
    group in every tile, Zipf tails, at several top-p and a top-k past the
    statistics' window."""
    g = torch.Generator().manual_seed(4099)
    rows = []
    for r in range(24):
        x = torch.randn(REAL_VOCAB, generator=g) * 2.5
        kind = r % 4
        if kind == 0:  # a tie group right under the max
            x[TILE * (r % 31) : TILE * (r % 31) + 300] = 14.0
            x[7] = 15.0
        elif kind == 1:  # thousands of mid ids, a clear head
            idx = torch.randperm(REAL_VOCAB, generator=g)[:6000]
            x[idx] = 6 + 6 * torch.rand(6000, generator=g)
            x[idx[0]] = 22.0
        elif kind == 2:  # a tie group in every tile, the floor among them
            for t in range(0, REAL_VOCAB - TILE, TILE):
                x[t : t + 200] = 9.0
            x[5] = 12.0
        else:  # a Zipf tail
            perm = torch.randperm(REAL_VOCAB, generator=g)
            ranks = torch.arange(1, REAL_VOCAB + 1).float()
            x[perm] = 10 - (1.2 + 0.1 * r) * torch.log(ranks)
        rows.append(x)
    logits = torch.stack(rows).to(DEV).to(dtype)
    n = logits.shape[0]
    temps = torch.tensor([1.0, 0.8, 1.2], device=DEV).repeat(n)[:n]
    for ks, target in ((None, 0.95), (None, 0.5), (None, 0.99), (5000, None)):
        # A long tail puts a group mass within rounding of any fixed top-p;
        # each row's top-p is moved off them, not the assertions loosened,
        # one _MASS_ATOL past the margin asserted for fp64's own rounding.
        ps = None
        if target is not None:
            ps = top_p_clear_of_groups(logits, temps, target, 3 * _MASS_ATOL)
            assert ((ps - target).abs() <= TOP_P_REACH).all(), (target, ps)
        margin = filtered_p(logits, temps, ks, ps).margin
        assert (margin >= 2 * _MASS_ATOL).all(), (ks, target, margin.min())
        got = renormed_rows(logits, temps, ks, ps)
        decided = _assert_is_the_reference(got, logits, temps, ks, ps)
        assert decided.all(), (ks, target)


def test_the_count_rule_splits_only_what_samplers_p_rounds_together():
    """The floor ranks ids by logit, aiter by `Sampler`'s fp32 p, whose
    ``logits / T - max`` rounds the distinct logits 2e-8 and 1e-8 onto one
    value: aiter's top-k 3 keeps both as a tie, the floor only the higher.
    Pinned so the gap stays the one the notes allow: every id the two
    disagree on has the p of the lowest id the floor keeps."""
    logits = torch.full((1, TILE), -20.0, device=DEV)
    logits[0, :4] = torch.tensor([1.0, 3e-8, 2e-8, 1e-8], device=DEV)
    logits = logits.to(torch.bfloat16)
    temps = torch.ones(1, device=DEV)
    ks = torch.tensor([3], dtype=torch.int32, device=DEV)
    kept = renormed_rows(logits, temps, ks).kept
    probs = (logits / temps[:, None]).softmax(dim=-1, dtype=torch.float32)
    aiter_kept = top_k_renorm_probs(probs, ks, 0) > 0
    assert kept[0].nonzero().view(-1).tolist() == [0, 1, 2]
    assert aiter_kept[0].nonzero().view(-1).tolist() == [0, 1, 2, 3]
    assert not (kept & ~aiter_kept).any()
    assert (probs[aiter_kept & ~kept] == probs[kept].min()).all()
