# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The probability-ratio verify (`ratio_verify`): the emitted tokens follow
the target's p whatever q the drafts came from, read from the sparse store
exactly as a dense q would be read; greedy rows are exact match; a request
without q falls back to p; a request with top-k / top-p is served `Sampler`'s
filtered p; and every decision is the fp64 reference's on the same uniforms.

Statistical checks use fixed seeds and tolerances several standard errors
wide, so they are deterministic on a given platform and fail only on a real
bias. The properties that hold for every coin are asserted exactly. Most
tests verify bf16 logits, so a test's p is the softmax of its logits rounded
to bf16 (`bf16_p`); the fp64 reference, the floor units' and the warmup
tests run fp16 logits too, the fp64 reference unfiltered fp32 ones, each format its
own build (`logit_format`).
"""

import functools
import inspect
import math

import flydsl.compiler as flyc
import flydsl.expr as fx
import pytest
import torch
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr.typing import Int32, Int64
from spec_lossless_reference import (
    ACCEPT_KEY,
    DEV,
    MARKOV_RANK,
    VOCAB_SIZE,
    P,
    Q,
    draft_args,
    draft_q,
    empty_store,
    first_token_law,
    forced_stop_reference,
    markov_logits_reference,
    ratio_verify_reference,
    renormed_rows,
    sample,
    sample_ids,
    sampler_kept,
    sparse,
    tables,
    tied_logits,
    top_of,
    uniform53,
    verify,
    verify_batch,
)

from atom.model_ops.rejection_sampler import (
    acceptance_length_to_rates,
    synthetic_cond_rates,
)
from atom.model_ops.spec_sampling.sparse_q_store import (
    SparseQStore,
    num_q_candidates_for,
)
from atom.model_ops.spec_sampling.verify import (
    chain_speculative_sampling_from_renorm,
    softmax_tile_stats_from_logits,
)
from atom.model_ops.spec_sampling.verify import ratio_verify as ratio_verify_module
from atom.model_ops.spec_sampling.verify.chain_speculative_sampling_from_renorm import (
    ACCEPT_TEST_PURPOSE,
    RESIDUAL_SAMPLE_PURPOSE,
    philox_uniform,
)
from atom.model_ops.spec_sampling.verify.layout import (
    TILE,
    logit_format,
    tile_groups,
)
from atom.model_ops.spec_sampling.verify.pending_floor_queue import (
    queue_part_capacity,
    queue_parts,
    queued_count_word,
)
from atom.model_ops.spec_sampling.verify.ratio_verify import (
    ratio_verify_scratch,
    supports_logits_dtype,
    warmup_ratio_verify,
)
from atom.model_ops.spec_sampling.verify.renorm import (
    top_k_top_p_renorm_from_tile_stats,
)
from atom.model_ops.spec_sampling.verify.renorm.pending_floor_helper_ctas import (
    HELPER_OCCUPANCY,
)
from atom.mono.device import target
from atom.mono.device.ops import i64_words, kernel_symbol, ld_i32, rsrc
from atom.mono.runtime.code_objects import compute_units
from atom.sampling_params import SAMPLER_EPS

REAL_VOCAB = 129280
_STREAM = fx.Stream(None)
#: The logits' dtypes an LM head emits, each its own verify build.
LOGIT_DTYPES = [torch.bfloat16, torch.float16, torch.float32]


def bf16_p(p):
    """The p the verify serves for logits ``log(p)``: their softmax once
    rounded to bf16."""
    return torch.softmax(p.log().to(torch.bfloat16).float(), -1)


def test_the_chain_specializes_on_nothing_a_batch_varies():
    """The verify launches eagerly at whatever batch arrives: the chain's
    grid is the batch, its build key holds no batch count, and the one value
    that changes every step, the Philox step, is a launch argument, so no
    batch compiles a variant the warmup did not."""
    key = inspect.signature(chain_speculative_sampling_from_renorm._build)
    assert not set(key.parameters) & {"batch_size", "num_tokens", "num_rows", "step"}


def test_each_logit_dtype_an_lm_head_emits_is_its_own_format():
    """A key a logit is what bins a row's floor and orders its sample: bf16
    and fp16 key in 16 bits, fp32 in 32, and any other dtype is refused."""
    formats = [logit_format(d) for d in LOGIT_DTYPES]
    assert len(set(formats)) == len(formats)
    assert [f.key_bits for f in formats] == [16, 16, 32]
    with pytest.raises(AssertionError):
        logit_format(torch.float64)


def test_the_verify_takes_bf16_logits_only():
    """fp16's keys are finer than a tile's window, fp32's have no floor
    counts (module doc): a drafter takes bf16 logits alone."""
    assert supports_logits_dtype(torch.bfloat16)
    assert not supports_logits_dtype(torch.float32)
    assert not supports_logits_dtype(torch.float16)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_low_temperature_renorm_is_invariant_to_a_common_shift(dtype):
    # One fp32 ULP at 13, a tie after rounding to bf16. The last row puts
    # the two logits in different tiles, leaving the first tile nearly empty.
    logits = torch.full((3, VOCAB_SIZE), -torch.inf, dtype=dtype, device=DEV)
    logits[0, :2] = torch.tensor([13.0, 13.0 - 2**-20], device=DEV, dtype=dtype)
    logits[1] = logits[0] - 1
    logits[2, 0] = logits[0, 0]
    logits[2, TILE] = logits[0, 1]
    temps = torch.full((3,), 1e-6, device=DEV)
    rows = renormed_rows(logits, temps)
    centered = logits.double() - logits.amax(dim=1, keepdim=True).double()
    expected = torch.softmax(centered / temps.double()[:, None], dim=1)
    torch.testing.assert_close(rows.p_f, expected, rtol=2e-6, atol=0)
    torch.testing.assert_close(
        rows.p_f.sum(1), temps.double().new_ones(3), rtol=2e-6, atol=0
    )
    assert torch.equal(rows.inv[0], rows.inv[1])


@pytest.mark.parametrize("block", [False, True])
def test_low_temperature_ties_follow_the_reference_on_the_same_coins(block):
    n = 64
    logits = torch.full((n, VOCAB_SIZE), -torch.inf, dtype=torch.bfloat16, device=DEV)
    logits[:, :2] = 13.0
    temps = torch.full((n,), 1e-6, device=DEV)
    drafts = torch.zeros(n, dtype=torch.int32, device=DEV)
    proposal = torch.zeros(VOCAB_SIZE, device=DEV)
    proposal[0], proposal[1] = 0.75, 0.25
    q = draft_q(proposal, drafts)
    args = verify_batch(drafts, 1, logits, temps)
    step = 7
    out, status = verify(q, step=step, block=block, **args)
    ref, ref_status, undecided = ratio_verify_reference(
        args, q, step, None, None, block, args["noise_stream_ids"]
    )
    decided = ~undecided
    accepted = decided & (ref_status[0] == 1)
    assert (decided & ~accepted).any()
    assert (ref[accepted, 1] == 0).any() and (ref[accepted, 1] == 1).any()
    assert torch.equal(status[:, decided], ref_status[:, decided])
    assert torch.equal(out[decided], ref[decided])


def test_the_emitted_token_follows_p_across_vocab_tiles():
    """q != p, the drafts sampled from q: the first token follows p, and so does
    the second among the requests that reached it, whether it is the accepted
    draft or the residual's -- a chain whose later positions leaned on the
    accept before them would not."""
    torch.manual_seed(91)
    n = 40000
    p, q = sparse(VOCAB_SIZE, P), sparse(VOCAB_SIZE, Q)
    drafts = sample_ids(q, 2 * n)
    out, (accepted, _, _) = verify(
        **verify_batch(drafts, 2, p.log().expand(2 * n, -1), torch.ones(n, device=DEV)),
        q=draft_q(q, drafts),
        step=5,
    )
    p = bf16_p(p)
    freq = torch.bincount(out[:, 0].long(), minlength=VOCAB_SIZE).float() / n
    torch.testing.assert_close(freq, p, rtol=0, atol=0.01)
    reached = out[accepted >= 1, 1].long()
    assert (reached >= 0).all()
    freq = torch.bincount(reached, minlength=VOCAB_SIZE).float() / reached.numel()
    torch.testing.assert_close(freq, p, rtol=0, atol=0.015)
    # Accepted at the rate sum min(p, q).
    rate = torch.minimum(p, q).sum().item()
    assert abs((accepted >= 1).float().mean().item() - rate) < 0.01


def test_a_residual_sample_never_lands_on_an_id_without_residual_mass():
    """Holds for every coin: a rejection's replacement has p > q."""
    torch.manual_seed(17)
    n = 20000
    p, q = sparse(VOCAB_SIZE, P), sparse(VOCAB_SIZE, Q)
    drafts = sample_ids(q, n)
    out, (accepted, _, _) = verify(
        **verify_batch(drafts, 1, p.log().expand(n, -1), torch.ones(n, device=DEV)),
        q=draft_q(q, drafts),
        step=6,
    )
    replaced = out[accepted == 0, 0].long()
    assert replaced.numel() > 1000
    assert ((bf16_p(p) - q)[replaced] > 0).all()


def test_a_residual_without_mass_falls_back_to_p():
    """q a hair above p wherever p has mass (so no rounding of the verify's p
    leaves a residual; q need not sum to 1 for that), and the draft an id
    with no mass in either: it is rejected (q(x) = 0 is not the row x came
    from), relu(p - q) is 0 everywhere, and the replacement must still follow
    p rather than land on a fixed id."""
    torch.manual_seed(29)
    n = 30000
    p = sparse(VOCAB_SIZE, P)
    drafts = torch.full((n,), 7, dtype=torch.int32, device=DEV)
    out, (accepted, _, _) = verify(
        **verify_batch(drafts, 1, p.log().expand(n, -1), torch.ones(n, device=DEV)),
        q=draft_q(bf16_p(p) * 1.001, drafts),
        step=8,
    )
    assert (accepted == 0).all()
    freq = torch.bincount(out[:, 0].long(), minlength=VOCAB_SIZE).float() / n
    torch.testing.assert_close(freq, bf16_p(p), rtol=0, atol=0.01)


def test_a_row_without_a_finite_z_emits_its_argmax_not_id_0():
    """One +inf logit, or one NaN logit, makes Z NaN and every p 0: the
    draft is rejected, nothing has mass to sample, and the emitted id must be
    the row's raw argmax (the +inf id, or the finite max beside the NaN),
    never id 0, which carries no mass."""
    n = 64
    hot = TILE + 7
    torch.manual_seed(37)
    logits = torch.randn(2, VOCAB_SIZE, device=DEV)
    logits[:, 0] = -30.0
    logits[0, hot] = float("inf")
    logits[1, hot] = 10.0
    logits[1, 20] = float("nan")
    q = sparse(VOCAB_SIZE, {3: 0.5, 11: 0.5})
    drafts = sample_ids(q, 2 * n)
    out, (accepted, _, _) = verify(
        **verify_batch(drafts, 1, logits.repeat(n, 1), torch.ones(2 * n, device=DEV)),
        q=draft_q(q, drafts),
        step=9,
    )
    assert (accepted == 0).all()
    assert (out[:, 0] == hot).all()


@pytest.mark.parametrize("block", [False, True], ids=["token", "block"])
def test_a_request_without_q_rejects_and_samples_from_p(block):
    torch.manual_seed(23)
    n = 30000
    p, q = sparse(VOCAB_SIZE, P), sparse(VOCAB_SIZE, Q)
    drafts = sample_ids(p, n * 2)  # even drafts p itself would accept, given q
    out, (accepted, _, _) = verify(
        **verify_batch(
            drafts,
            2,
            p.log().expand(n * 2, -1),
            torch.ones(n, device=DEV),
            row_base=torch.full((n,), -1, dtype=torch.int32, device=DEV),
        ),
        q=draft_q(q),
        step=7,
        block=block,
    )
    assert (accepted == 0).all()
    assert (out[:, 1:] == -1).all()
    freq = torch.bincount(out[:, 0].long(), minlength=VOCAB_SIZE).float() / n
    torch.testing.assert_close(freq, bf16_p(p), rtol=0, atol=0.01)


#: How far below a row's hot ids its cold ones lie (`_drafted`), in nats:
#: past every temperature the tests use, a cold id's mass is negligible.
_COLD_NATS = 40.0
#: The vocab of the reference test's row of one group of tiles, and the hot
#: ids of its wider rows.
_DENSE_VOCAB = 2 * TILE + 500
#: The device's wave, which the verify kernels are traced for: a tile group
#: its lanes' tiles (`layout.tile_groups`).
_WAVE_SIZE = target.wave_size()
#: The ids of a group of tiles.
_GROUP_IDS = _WAVE_SIZE * TILE


def _hot_ids(num_tokens, vocab_size, hot):
    """A list a tile group (`tile_groups`) of each row's random ids in it,
    as many in each ((num_tokens, k)): ``hot`` over the groups, at most the last
    (narrowest) group's ids; ``hot`` None, no list."""
    if hot is None:
        return []
    group_ids = _GROUP_IDS
    groups = tile_groups(-(-vocab_size // TILE), _WAVE_SIZE)
    k = min(hot // groups, vocab_size - (groups - 1) * group_ids)
    return [
        g * group_ids
        + torch.rand(num_tokens, min(group_ids, vocab_size - g * group_ids), device=DEV)
        .topk(k, -1)
        .indices
        for g in range(groups)
    ]


def _mirrored(x, hot_ids, cold):
    """``x`` ``cold`` below save at ``hot_ids`` (`_hot_ids`), each group's
    holding the first group's values there, in the same order."""
    if not hot_ids:
        return x
    hot = x.gather(1, hot_ids[0])
    x = x - cold
    for ids in hot_ids:
        x = x.scatter(1, ids, hot)
    return x


def _drafted(batch_size, num_spec_steps, vocab_size, support, seed, hot=None):
    """``(logits, q rows, drafts)``: q each row's top ``support`` of random
    logits, the drafts sampled from it, the target near it. ``hot``: a row's
    mass on about that many random ids (`_hot_ids`), each tile group the
    same values on as many
    of them (`_mirrored`), so no id holds more than a group's share of it and
    a top-p set takes every group's copies of its values alike; the rest
    `_COLD_NATS` below. None, on every id."""
    torch.manual_seed(seed)
    rows = batch_size * num_spec_steps
    hot_ids = _hot_ids(rows, vocab_size, hot)
    q_logits = _mirrored(
        torch.randn(rows, vocab_size, device=DEV) * 2, hot_ids, _COLD_NATS
    )
    q_rows = top_of(q_logits, support)
    drafts = torch.multinomial(q_rows, 1).view(-1).to(torch.int32)
    noise = _mirrored(torch.randn(rows, vocab_size, device=DEV), hot_ids, 0.0)
    logits = (q_logits + noise).to(torch.bfloat16)
    return logits, q_rows, drafts


def test_q_is_read_through_the_row_base_not_the_batch_position():
    """Scattered blocks give exactly the flat layout's answer: same uniforms
    (keyed by the request's position, not its batch slot), same q values."""
    batch_size, num_spec_steps, vocab_size = 64, 3, 1500
    logits, q_rows, drafts = _drafted(batch_size, num_spec_steps, vocab_size, 200, 31)
    temps = torch.full((batch_size,), 0.9, device=DEV)
    args = verify_batch(drafts, num_spec_steps, logits, temps)
    flat = draft_q(q_rows, drafts)
    flat_out, flat_verify_outcome = verify(**args, q=flat, step=9)
    slots = torch.randperm(2 * batch_size, device=DEV)[:batch_size]
    store = empty_store(2 * batch_size * num_spec_steps, flat.ids.shape[1])
    base = (slots * num_spec_steps).to(torch.int32)
    for k in range(num_spec_steps):
        for dst, src in zip(store, flat):
            dst[base.long() + k] = src.view(batch_size, num_spec_steps, -1)[:, k]
    args["q_row_base"] = base
    out, verify_outcome = verify(**args, q=store, step=9)
    assert torch.equal(out, flat_out) and torch.equal(
        verify_outcome, flat_verify_outcome
    )


@pytest.mark.parametrize("filters", ["none", "per-row", "scalar"])
def test_a_reused_scratch_verifies_exactly_what_a_fresh_one_does(filters):
    """Production reuses one scratch, holding whatever the last step left in
    it; no work region of it, the filter's included, may be read before
    written. The sync words are the launches' hand-off state, carried from
    one verify to the next by design (`VerifyScratch.filtered_launches`),
    so they are left as the last verify left them."""
    batch_size, num_spec_steps, vocab_size = 48, 5, 3000
    logits, q_rows, drafts = _drafted(batch_size, num_spec_steps, vocab_size, 200, 43)
    temps = torch.ones(batch_size, device=DEV)
    temps[::4] = SAMPLER_EPS
    top_ks = torch.randint(1, 300, (batch_size,), device=DEV, dtype=torch.int32)
    top_ks[1::5] = -1
    top_ps = torch.rand(batch_size, device=DEV) * 0.9 + 0.05
    top_ps[2::5] = 1.0
    ks, ps = {
        "none": (None, None),
        "per-row": (top_ks, top_ps),
        "scalar": (int(top_ks[0]), float(top_ps[0])),
    }[filters]
    args = verify_batch(drafts, num_spec_steps, logits, temps)
    q = draft_q(q_rows, drafts)
    plain = verify(**args, q=q, step=11, top_ks=ks, top_ps=ps)
    # Sized above the batch.
    scratch = ratio_verify_scratch(64, num_spec_steps, vocab_size, DEV)
    work = scratch.work
    for garbage in (float("nan"), -1.0):
        for region in (*work.stats, *work.renorm, *work.floor):
            words = region.view(-1).view(torch.float32)
            words.fill_(garbage)
            words.view(torch.uint8)[::7].random_(0, 256)
        args["ratio_scratch"] = scratch
        reused = verify(**args, q=q, step=11, top_ks=ks, top_ps=ps)
        assert torch.equal(plain[0], reused[0]) and torch.equal(plain[1], reused[1])


# The FlyDSL launches' builders, each one compile a key.
_BUILDERS = (
    (softmax_tile_stats_from_logits, "_build_stats"),
    (top_k_top_p_renorm_from_tile_stats, "_build"),
    (chain_speculative_sampling_from_renorm, "_build"),
)


def _record_builds(monkeypatch):
    """Every build key each FlyDSL builder is asked for from now on, by
    builder."""
    keys = {}
    for module, name in _BUILDERS:
        asked = keys.setdefault(f"{module.__name__}.{name}", set())
        build = getattr(module, name)

        def recorded(*args, _build=build, _asked=asked, **kwargs):
            _asked.add((args, tuple(sorted(kwargs.items()))))
            return _build(*args, **kwargs)

        monkeypatch.setattr(module, name, recorded)
    return keys


#: `_record_builds`' name of the statistics' builder.
_STATS_BUILDER = f"{softmax_tile_stats_from_logits.__name__}._build_stats"


def _shares_by_stats_build(signature, asked):
    """The shares (``slices_per_tile``) each statistics build was asked at,
    by the rest of its key: ``asked`` `_record_builds`' keys of
    `_build_stats`, ``signature`` `_build_stats`' signature."""
    shares = {}
    for args, kwargs in asked:
        key = signature.bind(*args, **dict(kwargs)).arguments
        share = key.pop("slices_per_tile")
        shares.setdefault(tuple(key.items()), set()).add(share)
    return shares


@pytest.mark.parametrize(
    "block, dtype, forced",
    [
        (False, torch.bfloat16, False),
        (True, torch.bfloat16, False),
        (False, torch.float16, False),
        (False, torch.bfloat16, True),
        (True, torch.bfloat16, True),
    ],
)
def test_the_startup_warmup_builds_every_variant_a_serving_verify_launches(
    monkeypatch, block, dtype, forced
):
    """No warmup or capture forward verifies, so `warmup_ratio_verify` is what
    keeps the first sampled steps from compiling mid-serve: after it, a
    serving-shaped verify in each filter form `prepare_sample` hands over, at
    other batches (a few requests and the scratch's most, its chain's
    helpers as many as they fit), store contents and row bases and noise
    streams, each vocab shard count the LM head lays, asks no FlyDSL builder,
    the chain's included, for a key the warmup did not. A real vocab's many
    tiles, so the statistics' share (`slices_per_tile`) is the batch's to
    pick: the warmup asks every statistics build at every share. Logits of
    each dtype the warmup is told, each its own builds: the 16-bit ones,
    whose filtered verify the floor counts serve. Under forced acceptance
    too, whose rates are a build constant of the chain."""
    max_bs, num_spec_steps, vocab_size = 64, 4, REAL_VOCAB
    synthetic = (
        synthetic_cond_rates(tuple(acceptance_length_to_rates(2.5, num_spec_steps)))
        if forced
        else None
    )
    vocab_shard_counts = (1, 8)
    num_q_candidates = num_q_candidates_for(vocab_size)
    scratch = ratio_verify_scratch(
        max_bs, num_spec_steps, vocab_size, DEV, vocab_shard_counts
    )
    stats_build = inspect.signature(softmax_tile_stats_from_logits._build_stats)
    keys = _record_builds(monkeypatch)
    warmup_ratio_verify(
        num_spec_steps,
        vocab_size,
        num_q_candidates,
        dtype,
        scratch,
        block,
        vocab_shard_counts,
        synthetic,
    )
    torch.cuda.synchronize()
    warmed = {name: set(asked) for name, asked in keys.items()}
    assert all(warmed.values()), [n for n, asked in warmed.items() if not asked]
    shares = _shares_by_stats_build(stats_build, warmed[_STATS_BUILDER])
    assert {dict(key)["geometry"].num_vocab_shards for key in shares} == set(
        vocab_shard_counts
    )
    every_share = set(softmax_tile_stats_from_logits.SLICES_PER_TILE_CHOICES)
    assert all(asked == every_share for asked in shares.values()), shares

    # Sliced out of the per-row buffers, as `prepare_sample` hands them.
    top_ks = torch.randint(1, 300, (max_bs,), device=DEV, dtype=torch.int32)
    top_ps = torch.rand(max_bs, device=DEV) * 0.9 + 0.05
    store = SparseQStore.allocate(max_bs * num_spec_steps, num_q_candidates, DEV)
    for t in store:
        t.zero_()
    batches = (5, max_bs)
    # Every kind of top-k beside every kind of top-p.
    cases = [
        (batch_size, k, p, num_vocab_shards)
        for batch_size in batches
        for k in (None, 20, 300, top_ks[:batch_size])
        for p in (None, 0.8, 1.0, top_ps[:batch_size])
        for num_vocab_shards in vocab_shard_counts
    ]
    drafts = {
        batch_size: _drafted(batch_size, num_spec_steps, vocab_size, 200, 53)[2]
        for batch_size in batches
    }
    for batch_size, top_ks_form, top_ps_form, num_vocab_shards in cases:
        logits = torch.randn(batch_size * num_spec_steps, vocab_size, device=DEV)
        args = verify_batch(
            drafts[batch_size],
            num_spec_steps,
            logits,
            torch.ones(max_bs, device=DEV)[:batch_size],
            row_base=torch.arange(batch_size, device=DEV, dtype=torch.int32)
            * num_spec_steps,
            scratch=scratch,
            dtype=dtype,
        )
        args["noise_stream_ids"] = torch.arange(
            batch_size, device=DEV, dtype=torch.int64
        )
        verify(
            **args,
            q=store,
            step=3,
            top_ks=top_ks_form,
            top_ps=top_ps_form,
            block=block,
            num_vocab_shards=num_vocab_shards,
            synthetic=synthetic,
        )
    torch.cuda.synchronize()
    new = {name: asked - warmed[name] for name, asked in keys.items()}
    assert not any(new.values()), f"built while serving: {new}"


def test_one_width_bound_once_and_twice_keeps_a_plan_for_each(monkeypatch):
    """How many filters bound picks the statistics' share as the width does
    (`slices_per_tile`), so it keys a plan (`_launch_plan_key`): at a width
    where one bound and two pick different shares on this GPU, steps of one
    filter variant bound once and twice on one scratch each record and check
    their own plans, none checked against the other's launches, and verify
    what a fresh scratch does."""
    num_spec_steps, vocab_size = 5, REAL_VOCAB
    slots_per_req = num_spec_steps + 1
    bounds = {1: (50, None), 2: (50, 0.9)}
    pick = softmax_tile_stats_from_logits.slices_per_tile
    asked = []

    def recorded_pick(num_slots, num_tiles, resident, bound_count):
        asked.append((num_tiles, resident))
        return pick(num_slots, num_tiles, resident, bound_count)

    monkeypatch.setattr(
        softmax_tile_stats_from_logits, "slices_per_tile", recorded_pick
    )
    # Each share's occupancy on this GPU, from a verify of one request.
    logits, q_rows, drafts = _drafted(1, num_spec_steps, vocab_size, 200, 71)
    verify(
        **verify_batch(drafts, num_spec_steps, logits, torch.ones(1, device=DEV)),
        q=draft_q(q_rows, drafts),
        top_ks=50,
    )
    num_tiles, resident = asked[0]
    batch_size = next(
        (
            n
            for n in range(1, 129)
            if pick(n * slots_per_req, num_tiles, resident, 1)
            != pick(n * slots_per_req, num_tiles, resident, 2)
        ),
        None,
    )
    assert batch_size is not None, "no width where one bound and two pick apart"

    logits, q_rows, drafts = _drafted(batch_size, num_spec_steps, vocab_size, 200, 73)
    temps = torch.ones(batch_size, device=DEV)
    q = draft_q(q_rows, drafts)
    scratch = ratio_verify_scratch(batch_size, num_spec_steps, vocab_size, DEV)
    shared = verify_batch(drafts, num_spec_steps, logits, temps, scratch=scratch)
    # A filtered form's two sync sets record, then check: each bound's checks
    # follow the other's recordings.
    for bound_count in (1, 1, 2, 2, 1, 1, 2, 2):
        top_ks, top_ps = bounds[bound_count]
        got = verify(**shared, q=q, step=9, top_ks=top_ks, top_ps=top_ps)
        fresh = verify(
            **verify_batch(drafts, num_spec_steps, logits, temps),
            q=q,
            step=9,
            top_ks=top_ks,
            top_ps=top_ps,
        )
        assert torch.equal(got[0], fresh[0]) and torch.equal(got[1], fresh[1])
    assert len(scratch.plans) == 4
    assert all(plan.checked for plan in scratch.plans.values())


def test_the_same_key_gives_the_same_verdict():
    """What keeps TP ranks in agreement without exchanging coins."""
    batch_size, num_spec_steps, vocab_size = 128, 4, 1500
    logits, q_rows, drafts = _drafted(batch_size, num_spec_steps, vocab_size, 200, 37)
    args = verify_batch(
        drafts, num_spec_steps, logits, torch.ones(batch_size, device=DEV)
    )
    q = draft_q(q_rows, drafts)
    a = verify(**args, q=q, step=40)
    b = verify(**args, q=q, step=40)
    c = verify(**args, q=q, step=41)
    assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])
    assert not torch.equal(a[0], c[0])


@pytest.mark.parametrize("draft_first", ["tie-low", "tie-high", "other"])
def test_a_greedy_row_is_exact_match_whatever_its_batch_mates(draft_first):
    """On a bf16 tie the greedy row's p is 0.5/0.5, not a delta, so the ratio
    rule would accept the high tie half the time. Exact match never does, and
    must not care who else is in the batch."""
    torch.manual_seed(41)
    num_spec_steps, vocab_size, low, high = 3, 1024, 3, 700
    first = {"tie-low": low, "tie-high": high, "other": 11}[draft_first]
    greedy_drafts = torch.tensor([first, low, low], dtype=torch.int32, device=DEV)
    greedy_logits = tied_logits(num_spec_steps, vocab_size, low, high)

    # Reference: the greedy request alone.
    ref_out, ref_verify_outcome = verify(
        **verify_batch(
            greedy_drafts,
            num_spec_steps,
            greedy_logits,
            torch.full((1,), SAMPLER_EPS, device=DEV),
        ),
        q=None,
    )
    expected_accept = {"tie-low": 3, "tie-high": 0, "other": 0}[draft_first]
    assert ref_verify_outcome[0, 0].item() == expected_accept
    if expected_accept == 0:
        assert ref_out[0, 0].item() == low

    # The same request among sampled ones, at several positions and keys.
    num_sampled_requests = 7
    for slot in (0, 3, num_sampled_requests):
        for step in range(5):
            others = torch.randint(
                0, vocab_size, (num_sampled_requests * num_spec_steps,), device=DEV
            )
            drafts = torch.cat(
                (
                    others[: slot * num_spec_steps],
                    greedy_drafts,
                    others[slot * num_spec_steps :],
                )
            ).to(torch.int32)
            logits = torch.cat(
                (
                    torch.randn(slot * num_spec_steps, vocab_size, device=DEV).to(
                        torch.bfloat16
                    ),
                    greedy_logits,
                    torch.randn(
                        (num_sampled_requests - slot) * num_spec_steps,
                        vocab_size,
                        device=DEV,
                    ).to(torch.bfloat16),
                )
            )
            temps = torch.ones(num_sampled_requests + 1, device=DEV)
            temps[slot] = SAMPLER_EPS
            # q = p for the greedy row too, the case the ratio rule gets wrong.
            q = torch.softmax(logits.float(), -1)
            out, verify_outcome = verify(
                **verify_batch(drafts, num_spec_steps, logits, temps),
                q=draft_q(q, drafts),
                step=100 + step,
            )
            assert torch.equal(
                out[slot, :num_spec_steps], ref_out[0, :num_spec_steps]
            ), (slot, step)
            assert torch.equal(verify_outcome[:2, slot], ref_verify_outcome[:2, 0]), (
                slot,
                step,
            )


def test_the_target_law_holds_at_the_real_vocab():
    torch.manual_seed(53)
    vocab_size, n = REAL_VOCAB, 6000
    support_p = {7: 0.4, 81920: 0.35, vocab_size - 1: 0.25}
    support_q = {7: 0.6, 81920: 0.1, vocab_size - 3: 0.3}
    p, q = sparse(vocab_size, support_p), sparse(vocab_size, support_q)
    drafts = sample_ids(q, n)
    out, _ = verify(
        **verify_batch(
            drafts,
            1,
            p.log().expand(n, -1),
            torch.ones(n, device=DEV),
            row_base=torch.zeros(n, dtype=torch.int32, device=DEV),
        ),
        q=draft_q(q),
        step=3,
    )
    freq = torch.bincount(out[:, 0].long(), minlength=vocab_size).float() / n
    torch.testing.assert_close(freq, bf16_p(p), rtol=0, atol=0.025)


_UNIFORM_THREADS = 256


@functools.cache
def _uniform_launch(purpose: int):
    """A launch writing `philox_uniform(step, purpose, position,
    noise_stream_id)` for each int32 ``position`` and int64
    ``noise_stream_id``, its fp64 bits as two words, a thread a pair."""

    @flyc.kernel(
        name=kernel_symbol(f"chain_uniform_p{purpose}_gpu"),
        known_block_size=[_UNIFORM_THREADS, 1, 1],
    )
    def uniforms(positions: Int64, noise_stream_ids: Int64, out: Int64, step: Int32):
        i = fx.block_idx.x * _UNIFORM_THREADS + fx.thread_idx.x
        noise_stream_id = (
            ld_i32(noise_stream_ids, 2 * i),
            ld_i32(noise_stream_ids, 2 * i + 1),
        )
        u = philox_uniform(step, purpose, ld_i32(positions, i), noise_stream_id)
        lo, hi = i64_words(u.bitcast(Int64))
        bo.buffer_store(lo, rsrc(out), 2 * i)
        bo.buffer_store(hi, rsrc(out), 2 * i + 1)

    @flyc.jit
    def launch(
        positions: Int64,
        noise_stream_ids: Int64,
        out: Int64,
        step: Int32,
        ctas: Int32,
        stream: fx.Stream = _STREAM,
    ):
        uniforms(positions, noise_stream_ids, out, step).launch(
            grid=(ctas, 1, 1), block=(_UNIFORM_THREADS,), stream=stream
        )

    return launch


@pytest.mark.parametrize(
    "step, purpose", [(7, 0), (5, ACCEPT_TEST_PURPOSE), (9, RESIDUAL_SAMPLE_PURPOSE)]
)
def test_the_reference_uniforms_are_the_verifys_bit_for_bit(step, purpose):
    """`uniform53` is the chain's compiled uniform
    (`chain_speculative_sampling_from_renorm.philox_uniform`), at the
    positions it samples at and far past them, on noise streams whose ids
    differ in either word (all 64 bits a request's own), under a key with
    and without a high word (the purpose)."""
    torch.manual_seed(97)
    n = 1 << 16
    positions = torch.randint(0, 1 << 31, (n,), dtype=torch.int32, device=DEV)
    noise_stream_ids = torch.randint(0, 1 << 62, (n,), dtype=torch.int64, device=DEV)
    # The first positions of streams apart only in their low word, then only
    # in their high word.
    first = torch.arange(16, dtype=torch.int32, device=DEV).repeat(128)
    positions[: first.numel()] = first
    stream_ids = torch.arange(64, device=DEV).repeat_interleave(16)
    noise_stream_ids[: stream_ids.numel()] = stream_ids
    noise_stream_ids[stream_ids.numel() : 2 * stream_ids.numel()] = stream_ids << 32
    out = torch.empty(n, dtype=torch.float64, device=DEV)
    _uniform_launch(purpose)(
        positions.data_ptr(),
        noise_stream_ids.data_ptr(),
        out.data_ptr(),
        step,
        n // _UNIFORM_THREADS,
    )
    key = purpose << 32 | step
    assert torch.equal(
        out.cpu(), uniform53(key, positions.cpu(), noise_stream_ids.cpu())
    )
    # Stream 1 << 32, apart from stream 0 only in its high word, is a stream
    # of its own.
    high = stream_ids.numel() + 16
    assert noise_stream_ids[0] == 0
    assert noise_stream_ids[high] == 1 << 32 and positions[high] == 0
    assert not torch.equal(out[:16], out[high : high + 16])


def _groups_held(logits, top_ps, num_spec_steps):
    """(num_tokens, num_groups) bool: whether each tile group (`tile_groups`) of a row
    of ``logits`` (`_drafted`'s, ``hot`` given) holds one of its hot ids
    and, with ``top_ps`` (a request's, over its ``num_spec_steps`` rows), an id of
    its top-p set at temperature 1 below 1: every id at or above the value
    the set's sorted prefix ends on, ties kept alike."""
    group_ids = _GROUP_IDS
    groups = tile_groups(-(-logits.shape[1] // TILE), _WAVE_SIZE)
    group = torch.arange(logits.shape[1], device=logits.device) // group_ids
    values = logits.float()
    held = values > -_COLD_NATS / 2
    if top_ps is not None:
        p, order = torch.softmax(values, -1).sort(-1, descending=True)
        top_p = top_ps.repeat_interleave(num_spec_steps)[:, None]
        last = (p.cumsum(-1) - p < top_p).sum(-1, keepdim=True) - 1
        floor = values.gather(1, order.gather(1, last))
        held = held & ((values >= floor) | (top_p >= 1.0))
    return torch.stack([(held & (group == g)).any(-1) for g in range(groups)], -1)


#: (drafts a request, q store entries; None the narrowest
#: `STORE_NUM_Q_CANDIDATES` one) of the fp64 reference check: 5 slots a
#: request, and MiniMax-M3.1's 8; 70 and 128, past a wave's lanes of slots;
#: and q store entry counts off the threads' multiples
#: (`q_entries_per_thread_for`): under one entry a thread, and a last share
#: running past the row.
_REFERENCE_SHAPES = {
    "s5": (4, None),
    "s8": (7, None),
    "s70": (69, None),
    "s128": (127, None),
    "q100": (4, 100),
    "q300": (4, 300),
    "q1000": (4, 1000),
}


def _reach(logits, drafts, num_spec_steps):
    """Every other request's drafts made the target's near-certain pick up
    to a position, the positions spread evenly over the block, so requests
    stop at every depth of it; -> whether each draft row is so reached (the
    rows a test's own rejections must leave alone)."""
    batch_size = drafts.numel() // num_spec_steps
    reached = torch.zeros(drafts.numel(), dtype=torch.bool, device=DEV)
    evens = range(0, batch_size, 2)
    for k, b in enumerate(evens):
        reach = k * (num_spec_steps + 1) // len(evens)
        rows = torch.arange(b * num_spec_steps, b * num_spec_steps + reach, device=DEV)
        logits[rows, drafts[rows].long()] = 40.0
        reached[rows] = True
    return reached


def _unreached(start, step, reached):
    """Rows ``start::step`` that `_reach` left alone."""
    rows = torch.arange(start, reached.numel(), step, device=DEV)
    return rows[~reached[rows]]


#: (vocab size, hot ids; None every id) of the fp64 reference check's rows: one
#: group of tiles, and past a wave of tiles (`layout.tile_groups`),
#: one of an odd vocab whose last tile holds one id, their mass on as many
#: ids as the one-group row has (`_DENSE_VOCAB`): a dense row that wide
#: holds thousands of ids within the reference's rounding of a running sum
#: (`_CUM_RTOL`), too many of its samples undecided to compare. And
#: MiniMax-M3.1's vocab, on as many ids for the same reason.
_REFERENCE_VOCABS = {
    "one-group": (_DENSE_VOCAB, None),
    "two-groups": (300000, _DENSE_VOCAB),
    "two-groups-odd": (_GROUP_IDS + 4097, _DENSE_VOCAB),
    "m31": (200064, _DENSE_VOCAB),
}
#: Each logit dtype and filter at 5 slots (fp32 unfiltered: its floor counts
#: are not built yet), the two-group `_REFERENCE_VOCABS` rows included.
_S5_CELLS = [
    (False, torch.bfloat16),
    (True, torch.bfloat16),
    (False, torch.float16),
    (True, torch.float16),
    (False, torch.float32),
]
#: (shape, filtered, logit dtype, `_REFERENCE_VOCABS` rows) of the fp64
#: reference check: every `_S5_CELLS` cell at one group and at two,
#: MiniMax-M3.1's 8 slots at its vocab, every other `_REFERENCE_SHAPES` shape
#: at bf16 one group, and the odd vocab's two groups past a wave's lanes of
#: slots and on a ragged store, filtered.
_REFERENCE_CELLS = (
    [
        ("s5", filtered, dtype, vocab_case)
        for vocab_case in ("one-group", "two-groups", "two-groups-odd")
        for filtered, dtype in _S5_CELLS
    ]
    + [("s8", filtered, torch.bfloat16, "m31") for filtered in (False, True)]
    + [
        (shape, filtered, torch.bfloat16, "one-group")
        for shape in _REFERENCE_SHAPES
        if shape not in ("s5", "s8")
        for filtered in (False, True)
    ]
    + [
        ("s70", True, torch.bfloat16, "two-groups-odd"),
        ("q300", True, torch.bfloat16, "two-groups-odd"),
    ]
)


def _reference_cell_id(cell):
    shape, filtered, dtype, vocab_case = cell
    kind = "p_f" if filtered else "p"
    return f"{shape}-{kind}-{str(dtype).split('.')[-1]}-{vocab_case}"


@pytest.mark.parametrize(
    "shape, filtered, dtype, vocab_case",
    _REFERENCE_CELLS,
    ids=[_reference_cell_id(c) for c in _REFERENCE_CELLS],
)
@pytest.mark.parametrize("block", [False, True], ids=["token", "block"])
def test_the_verify_decides_as_the_fp64_reference_on_the_same_coins(
    shape, filtered, dtype, vocab_case, block
):
    """The verify against `ratio_verify_reference`, which shares none of its
    code: on the same uniforms every request emits the reference's tokens and
    verdict, save the few whose decision lies within rounding of its
    threshold. Greedy rows, requests without q, an emitted slot that does not
    hold the draft, a draft the store does not hold, stored entries that are
    not probabilities, 64-bit noise stream ids and, filtered, per-request
    top-k and top-p cuts are all included. Under the block rule too, which
    the reference walks with the same uniforms. bf16, fp16 and fp32 logits
    alike, at every `_REFERENCE_SHAPES` slot count and q store entry count,
    requests stopping at every depth (`_reach`), and on rows of one tile
    group and past a wave of tiles (`_REFERENCE_VOCABS`):
    `_REFERENCE_CELLS`."""
    num_spec_steps, num_q_candidates = _REFERENCE_SHAPES[shape]
    vocab_size, hot = _REFERENCE_VOCABS[vocab_case]
    batch_size = 96
    logits, q_rows, drafts = _drafted(
        batch_size, num_spec_steps, vocab_size, 40, 61, hot
    )
    reached = _reach(logits, drafts, num_spec_steps)
    # Not stored: q(x) = 0 whatever xslot says.
    drafts[_unreached(5, 23, reached)] = vocab_size - 1
    temps = torch.tensor([1.0, 0.6, SAMPLER_EPS, 1.3], device=DEV).repeat(
        batch_size // 4
    )
    args = verify_batch(drafts, num_spec_steps, logits, temps, dtype=dtype)
    args["q_row_base"][7::11] = -1
    q = draft_q(q_rows, drafts, num_q_candidates)
    n, xslot = q.meta.unbind(1)
    # Slots that name another stored id: the walk must find x's true q.
    xslot[1::9] = (xslot[1::9] + 1) % n[1::9]
    # Entries that are not probabilities, at the emitted slot: q is 0 there.
    for start, value in ((3, 1.5), (6, float("nan"))):
        rows = _unreached(start, 13, reached)
        q.probs[rows] = q.probs[rows].scatter(1, xslot[rows, None].long(), value)
    top_ks = top_ps = None
    if filtered:
        top_ks = torch.tensor([-1, 30, 300, 5, -1], dtype=torch.int32, device=DEV)
        top_ps = torch.tensor([1.0, 0.9, 1.0, 0.6, 0.95, 0.8, 1.0], device=DEV)
        top_ks = top_ks.repeat(batch_size)[:batch_size]
        top_ps = top_ps.repeat(batch_size)[:batch_size]
    if hot is not None:
        # The rows `_reach` made one id's: every other row reaches each group.
        assert _groups_held(logits, top_ps, num_spec_steps)[~reached].all()
    seq_ids = torch.randint(0, 1 << 62, (batch_size,), dtype=torch.int64, device=DEV)
    for step, noise_stream_ids in ((0, None), (1, None), (2, seq_ids)):
        args["noise_stream_ids"] = noise_stream_ids
        out, verify_outcome = verify(
            **args, q=q, step=step, top_ks=top_ks, top_ps=top_ps, block=block
        )
        ref_out, ref_verify_outcome, undecided = ratio_verify_reference(
            args, q, step, top_ks, top_ps, block, noise_stream_ids
        )
        assert undecided.sum() <= batch_size // 16, step
        decided = ~undecided
        assert torch.equal(out[decided], ref_out[decided]), step
        assert torch.equal(
            verify_outcome[:, decided], ref_verify_outcome[:, decided]
        ), step
    sampled = temps > SAMPLER_EPS
    accepted = verify_outcome[0][sampled]
    assert (accepted > 0).any() and (accepted < num_spec_steps).any()
    # Sampled requests stop in every group of a wave's lanes of slots.
    for first in range(0, num_spec_steps + 1, 64):
        assert ((accepted >= first) & (accepted < first + 64)).any(), first


@pytest.mark.parametrize("filtered", [False, True], ids=["p", "p_f"])
@pytest.mark.parametrize("block", [False, True], ids=["token", "block"])
def test_the_verify_of_dep8s_vocab_shards_decides_as_the_fp64_reference(
    filtered, block
):
    """Under DEP8 the verify reads the all2all's receive buffer in place, a
    token's eight vocab shards a receive slice apart (`all2all_logits`), each
    shard's tiles its own: on the same uniforms every request emits what the
    fp64 reference does on the whole logits, save the few whose decision lies
    within rounding of its threshold."""
    num_spec_steps, batch_size = 5, 32
    logits, q_rows, drafts = _drafted(batch_size, num_spec_steps, REAL_VOCAB, 40, 67)
    temps = torch.tensor([1.0, 0.6, SAMPLER_EPS, 1.3], device=DEV).repeat(
        batch_size // 4
    )
    args = verify_batch(drafts, num_spec_steps, logits, temps)
    q = draft_q(q_rows, drafts)
    top_ks = top_ps = None
    if filtered:
        top_ks = torch.tensor([-1, 30, 300, 5], dtype=torch.int32, device=DEV)
        top_ps = torch.tensor([1.0, 0.9, 0.6, 0.95], device=DEV)
        top_ks = top_ks.repeat(batch_size // 4)
        top_ps = top_ps.repeat(batch_size // 4)
    for step in (0, 1):
        out, verify_outcome = verify(
            **args,
            q=q,
            step=step,
            top_ks=top_ks,
            top_ps=top_ps,
            block=block,
            num_vocab_shards=8,
        )
        ref_out, ref_verify_outcome, undecided = ratio_verify_reference(
            args, q, step, top_ks, top_ps, block, args["noise_stream_ids"]
        )
        assert undecided.sum() <= batch_size // 16, step
        decided = ~undecided
        assert torch.equal(out[decided], ref_out[decided]), step
        assert torch.equal(
            verify_outcome[:, decided], ref_verify_outcome[:, decided]
        ), step


def test_a_dep8_plan_fires_at_another_padding_as_a_fresh_verify():
    """The all2all's receive buffer is as long as the step's padded token
    count, so a token's vocab shards lie a stride apart that changes from
    step to step under one plan key (`VerifyArg.VOCAB_SHARD_STRIDE`, a step
    argument): a plan recorded and checked at one padding fires at another
    and verifies what a fresh scratch does there."""
    num_spec_steps, batch_size = 5, 16
    logits, q_rows, drafts = _drafted(batch_size, num_spec_steps, REAL_VOCAB, 40, 79)
    temps = torch.ones(batch_size, device=DEV)
    q = draft_q(q_rows, drafts)
    top_ks = torch.full((batch_size,), 50, dtype=torch.int32, device=DEV)
    top_ps = torch.full((batch_size,), 0.9, device=DEV)
    scratch = ratio_verify_scratch(batch_size, num_spec_steps, REAL_VOCAB, DEV, (8,))
    shared = verify_batch(drafts, num_spec_steps, logits, temps, scratch=scratch)

    def verified(args, num_padded_tokens):
        return verify(
            **args,
            q=q,
            step=13,
            top_ks=top_ks,
            top_ps=top_ps,
            num_vocab_shards=8,
            num_padded_tokens=num_padded_tokens,
        )

    # Each of the filtered form's two sync sets recorded, then checked.
    for _ in range(4):
        verified(shared, 3)
    assert len(scratch.plans) == 2
    assert all(plan.checked for plan in scratch.plans.values())
    fresh = verified(verify_batch(drafts, num_spec_steps, logits, temps), 40)
    for _ in range(2):
        fired = verified(shared, 40)
        assert torch.equal(fired[0], fresh[0]) and torch.equal(fired[1], fresh[1])
    assert len(scratch.plans) == 2


def test_the_block_rules_resample_past_a_wave_of_slots_weighs_p_by_w_tau():
    """127 drafts, the block rule: draft 0 at p / q = 1/2 sets the weight to
    1/2, drafts 1 .. 99 at p = q keep it; position 100's target is {A: 0.6,
    B: 0.4} against q = {A: 1}. A request that stops there (tau = 100, its
    weight read from slot 99, a wave's lanes past the first group) resamples
    from relu(w_tau p - q) = {B: 0.2}: B every time, where any other weight
    of 5/3 or more would put mass on A. tau is that, the whole block, or 0."""
    num_spec_steps, vocab_size, n = 127, 2 * TILE + 500, 1024
    a, b, c, d, stop = 11, TILE + 7, 3, 5, 100
    row_logits = torch.full((num_spec_steps, vocab_size), -30.0, device=DEV)
    q_row = torch.zeros(num_spec_steps, vocab_size, device=DEV)
    row_drafts = torch.full((num_spec_steps,), c, dtype=torch.int32, device=DEV)
    row_logits[0, [c, d]] = 0.0
    row_logits[1:, c] = 40.0
    q_row[:, c] = 1.0
    row_logits[stop, c] = -30.0
    row_logits[stop, a] = math.log(0.6)
    row_logits[stop, b] = math.log(0.4)
    q_row[stop] = 0.0
    q_row[stop, a] = 1.0
    row_drafts[stop] = a
    drafts = row_drafts.repeat(n)
    args = verify_batch(
        drafts, num_spec_steps, row_logits.repeat(n, 1), torch.ones(n, device=DEV)
    )
    out, (accepted, _, _) = verify(
        **args,
        q=draft_q(q_row.repeat(n, 1), drafts),
        step=11,
        block=True,
    )
    stopped = accepted == stop
    assert int(stopped.sum()) > n // 10
    assert (out[stopped, stop] == b).all()
    # The rest keep the whole block, or none of it (no u_i <= h_i): then
    # position 0 resamples from relu(p - q) = {D: 0.5}.
    assert ((accepted == 0) | (accepted == stop) | (accepted == num_spec_steps)).all()
    assert (out[accepted == 0, 0] == d).all()


@pytest.mark.parametrize("others", [1, 900], ids=["first-slot", "deep-slot"])
def test_a_slot_that_does_not_hold_the_draft_still_reads_its_true_q(others):
    """The walk reads q(x) at the emitted slot; where that slot holds another
    id it must look x up -- the rate is min(1, p(x) / q(x)) for x's own q, not
    the slot's, and a draft the store does not hold has q 0 and never passes.
    x sits at the first slot past the named one, and deep in the row."""
    torch.manual_seed(67)
    n, vocab_size = 20000, 3000
    x, outside = 2999, 5
    p = sparse(vocab_size, {x: 0.3, outside: 0.7})
    p_x = bf16_p(p)[x].item()
    store = empty_store(1, 1024)
    # `others` ids of 0.01 between them, then x at slot `others`.
    store.ids[0, : others + 1] = torch.tensor(
        [*range(1000, 1000 + others), x], device=DEV
    )
    store.probs[0, :others] = 0.01 / others
    store.probs[0, others] = 0.99
    store.meta[0] = torch.tensor([others + 1, 0], device=DEV)  # names id 1000
    for draft, rate in ((x, p_x / 0.99), (outside, 0.0)):
        drafts = torch.full((n,), draft, dtype=torch.int32, device=DEV)
        args = verify_batch(
            drafts,
            1,
            p.log().expand(n, -1),
            torch.ones(n, device=DEV),
            row_base=torch.zeros(n, dtype=torch.int32, device=DEV),
        )
        out, (accepted, _, _) = verify(**args, q=store, step=13)
        assert abs(accepted.float().mean().item() - rate) < 0.015, draft
        # relu(p - q) is all on `outside`: x's p is below its q of 0.99.
        assert (out[accepted == 0, 0] == outside).all(), draft


@pytest.mark.parametrize("temperature", [0.3, 1.0])
@pytest.mark.parametrize("num_q_candidates", [16, 256, 300, 512, 1024])
def test_the_first_token_follows_p_at_any_num_q_candidates(
    num_q_candidates, temperature
):
    """End to end -- the sampled draft writes the store, the verify reads it --
    the first emitted token follows the target's p, whatever K cut q to, and
    never lands on an id p gives no mass."""
    torch.manual_seed(71)
    n, vocab_size, rank = 40000, 6000, MARKOV_RANK
    target = torch.randn(vocab_size, device=DEV) * 3
    target[torch.rand(vocab_size, device=DEV) < 0.3] = float("-inf")
    target = target.to(torch.bfloat16)
    base = (
        target.float().nan_to_num(neginf=-20.0) + torch.randn(vocab_size, device=DEV)
    ).to(torch.bfloat16)
    _, prev, w1, w2 = tables(1, vocab_size, rank, seed=73)
    temps, greedy, seed = draft_args(n, temperature=temperature, step=17)
    store = empty_store(n, num_q_candidates)
    row_base = torch.arange(n, dtype=torch.int32, device=DEV)
    drafts, _ = sample(
        base.expand(n, -1).contiguous(),
        prev.expand(n).contiguous(),
        w1,
        w2,
        store,
        row_base,
        0,
        temps,
        greedy,
        seed,
    )
    out, (accepted, _, _) = verify(
        **verify_batch(drafts.to(torch.int32), 1, target.expand(n, -1), temps),
        q=store,
        step=19,
    )
    p = torch.softmax(target.float() / temperature, -1)
    first = out[:, 0].long()
    assert (p[first] > 0).all(), "emitted an id the target gives no mass"
    freq = torch.bincount(first, minlength=vocab_size).float() / n
    torch.testing.assert_close(freq, p, rtol=0, atol=0.01)
    assert 0 < accepted.float().mean().item() < 1


@pytest.mark.parametrize("block", [False, True], ids=["token", "block"])
@pytest.mark.parametrize("num_q_candidates", [256, 1024])
def test_a_chained_block_follows_the_autoregressive_target(num_q_candidates, block):
    """Three chained positions, each drafted from the last and scored by a
    target conditioned on it: every emitted token follows p(. | the token
    emitted before it) -- position 0 given the anchor, later positions among
    the requests that reached them -- and none lands where p is 0. The draft
    and the target live on a few hundred ids, more than the narrow store
    holds. Under the token rule and the block rule alike: the block rule
    keeps the joint law, so a request that reaches a position emits there
    from p given its prefix."""
    torch.manual_seed(79)
    n, vocab_size, rank, steps, anchor = 60000, 1024, MARKOV_RANK, 3, 3
    live = torch.zeros(vocab_size, dtype=torch.bool, device=DEV)
    live[torch.randperm(vocab_size, device=DEV)[:300]] = True
    live[[0, anchor]] = True
    base, _, w1, w2 = tables(1, vocab_size, rank, seed=83)
    base[:, ~live] = -30.0
    # The target near the draft (the draft's own logits given each previous
    # id, perturbed), so enough requests reach the last position.
    draft_logits = markov_logits_reference(
        base, torch.arange(vocab_size, device=DEV), w1, w2
    )
    table = draft_logits + torch.randn(vocab_size, vocab_size, device=DEV) * 0.5
    table[torch.rand(vocab_size, vocab_size, device=DEV) < 0.2] = float("-inf")
    table[:, ~live] = float("-inf")
    table[:, 0] = 1.0  # every row keeps some mass
    table = table.to(torch.bfloat16)
    temps, greedy, seed = draft_args(n, step=23)
    store = empty_store(n * steps, num_q_candidates)
    row_base = torch.arange(0, n * steps, steps, dtype=torch.int32, device=DEV)
    base = base.expand(n, -1).contiguous()
    prev = torch.full((n,), anchor, dtype=torch.int64, device=DEV)
    drafts, scored = [], []
    for k in range(steps):
        scored.append(table[prev])
        out, _ = sample(
            base,
            prev,
            w1,
            w2,
            store,
            row_base,
            k,
            temps,
            greedy,
            seed,
            noise_offset=k * n * vocab_size,
        )
        drafts.append(out)
        prev = out
    drafts = torch.stack(drafts, 1).view(-1).to(torch.int32)
    logits = torch.stack(scored, 1).view(n * steps, vocab_size)
    out, (accepted, _, _) = verify(
        **verify_batch(drafts, steps, logits, temps),
        q=store,
        step=29,
        block=block,
    )
    cond = torch.softmax(table.float(), -1)
    given = torch.full((n,), anchor, dtype=torch.int64, device=DEV)
    for k in range(steps):
        reached = accepted >= k
        y = out[reached, k].long()
        prior = given[reached] if k == 0 else out[reached, k - 1].long()
        assert (y >= 0).all()
        assert (cond[prior, y] > 0).all(), f"position {k} emitted a zero-mass id"
        assert y.numel() > 2000, f"too few requests reached position {k}"
        # Chi-square against the mixture of the rows' conditionals.
        expected = cond[prior].double().sum(0)
        counts = torch.bincount(y, minlength=vocab_size).double()
        seen = expected > 0
        chi2 = ((counts - expected)[seen] ** 2 / expected[seen]).sum().item()
        dof = int(seen.sum()) - 1
        assert chi2 < dof + 6 * (2 * dof) ** 0.5, (k, chi2, dof)


@pytest.mark.parametrize(
    "top_k, top_p", [(20, 1.0), (-1, 0.8), (50, 0.7)], ids=["top_k", "top_p", "both"]
)
def test_the_first_token_follows_samplers_filtered_p(top_k, top_p):
    """End to end, draft and verify each filtering per row: the first token
    follows p_f, never lands on a filtered-out id, and some drafts pass."""
    torch.manual_seed(139)
    n, vocab_size = 40000, 6000
    target = (torch.randn(vocab_size, device=DEV) * 3).to(torch.bfloat16)
    temps = torch.full((n,), 0.7, device=DEV)
    ks = torch.full((n,), top_k, dtype=torch.int32, device=DEV)
    ps = torch.full((n,), top_p, device=DEV)
    first, accepted = first_token_law(target, temps, ks, ps)
    kept, p_f = sampler_kept(target[None], temps[:1], ks[:1], ps[:1])
    assert kept[0, first].all(), "emitted an id the filter removes"
    freq = torch.bincount(first, minlength=vocab_size).float() / n
    torch.testing.assert_close(freq, p_f[0], rtol=0, atol=0.01)
    assert 0 < accepted.float().mean().item() < 1


def test_a_mixed_batch_serves_each_request_its_own_p():
    """Greedy, unfiltered, top-k, top-p and both, interleaved in one batch of
    per-request filters: greedy requests get the argmax, the rest each their
    own p_f."""
    torch.manual_seed(149)
    kinds = [(SAMPLER_EPS, -1, 1.0), (0.9, -1, 1.0), (0.9, 15, 1.0)]
    kinds += [(0.9, -1, 0.75), (0.9, 40, 0.6)]
    n, vocab_size = 60000, 3000
    target = (torch.randn(vocab_size, device=DEV) * 3).to(torch.bfloat16)
    temps, ks, ps = (
        torch.tensor(column, device=DEV).repeat(n // len(kinds))
        for column in zip(*kinds)
    )
    first, _ = first_token_law(target, temps, ks.to(torch.int32), ps)
    for i, (temp, k, p) in enumerate(kinds):
        got = first[i :: len(kinds)]
        if temp <= SAMPLER_EPS:
            assert (got == target.float().argmax()).all()
            continue
        kept, p_f = sampler_kept(
            target[None],
            temps[i : i + 1],
            ks[i : i + 1].to(torch.int32),
            ps[i : i + 1],
        )
        assert kept[0, got].all(), (temp, k, p)
        freq = torch.bincount(got, minlength=vocab_size).float() / got.numel()
        torch.testing.assert_close(freq, p_f[0], rtol=0, atol=0.015)


@pytest.mark.parametrize("block", [False, True], ids=["token", "block"])
def test_each_position_of_a_filtered_block_is_served_its_own_p_f(block):
    """Three draft positions per request, each scoring its own logits, under
    interleaved per-request filters (one kind unfiltered): every position a
    request reaches emits an id its own row keeps, at that row's p_f."""
    torch.manual_seed(179)
    kinds = [(-1, 1.0), (15, 1.0), (-1, 0.75), (40, 0.6)]
    n, num_spec_steps, vocab_size, support = 40000, 3, 3000, 256
    target = (torch.randn(num_spec_steps, vocab_size, device=DEV) * 3).to(
        torch.bfloat16
    )
    temps = torch.full((n,), 0.9, device=DEV)
    ks, ps = (
        torch.tensor(column, device=DEV).repeat(n // len(kinds))
        for column in zip(*kinds)
    )
    ks = ks.to(torch.int32)
    # Position k's q: the top of a noisy copy of its target, renormalized.
    noise = torch.randn(num_spec_steps, vocab_size, device=DEV) * 0.3
    noisy = torch.softmax((target.float() + noise) / 0.9, -1)
    q_probs, q_ids = noisy.topk(support, -1)
    # The store's ids ascend.
    q_ids, order = q_ids.sort(-1)
    q_probs = q_probs.gather(1, order)
    q_probs = (q_probs / q_probs.sum(-1, keepdim=True)).repeat(n, 1)
    q_ids = q_ids.repeat(n, 1).to(torch.int32)
    slots = torch.multinomial(q_probs, 1)
    drafts = q_ids.gather(1, slots).view(-1)
    meta = torch.cat((torch.full_like(slots, support), slots), 1)
    store = SparseQStore(q_ids, q_probs.contiguous(), meta.to(torch.int32))
    out, (accepted, _, _) = verify(
        **verify_batch(drafts, num_spec_steps, target.repeat(n, 1), temps),
        q=store,
        step=53,
        top_ks=ks,
        top_ps=ps,
        block=block,
    )
    for i, kind in enumerate(kinds):
        kept, p_f = sampler_kept(
            target, temps[:num_spec_steps], ks[i].expand(num_spec_steps), ps[i]
        )
        for k in range(num_spec_steps):
            reached = accepted[i :: len(kinds)] >= k
            got = out[i :: len(kinds), k][reached].long()
            assert got.numel() > 2000, (kind, k)
            assert kept[k, got].all(), (kind, k)
            freq = torch.bincount(got, minlength=vocab_size).float() / got.numel()
            torch.testing.assert_close(freq, p_f[k], rtol=0, atol=0.02)


def test_a_filtered_out_draft_is_always_rejected():
    """q all on an id top-k removes: p_f there is 0, so no coin accepts it,
    and the replacement follows p_f (relu(p_f - q) is p_f)."""
    torch.manual_seed(151)
    n, vocab_size = 30000, 3000
    target = (torch.randn(vocab_size, device=DEV) * 2).to(torch.bfloat16)
    temps = torch.ones(n, device=DEV)
    ks = torch.full((n,), 10, dtype=torch.int32, device=DEV)
    kept, p_f = sampler_kept(target[None], temps[:1], ks[:1])
    outside = int((~kept[0]).nonzero()[0])
    store = empty_store(1, 256)
    store.ids[0, 0], store.probs[0, 0] = outside, 1.0
    store.meta[0] = torch.tensor([1, 0], device=DEV)
    drafts = torch.full((n,), outside, dtype=torch.int32, device=DEV)
    out, (accepted, _, _) = verify(
        **verify_batch(
            drafts,
            1,
            target.expand(n, -1),
            temps,
            row_base=torch.zeros(n, dtype=torch.int32, device=DEV),
        ),
        q=store,
        step=43,
        top_ks=ks,
    )
    assert (accepted == 0).all()
    first = out[:, 0].long()
    assert kept[0, first].all()
    freq = torch.bincount(first, minlength=vocab_size).float() / n
    torch.testing.assert_close(freq, p_f[0], rtol=0, atol=0.01)


def test_a_filtered_residual_without_mass_falls_back_to_p_f():
    """q a hair above p_f on every id top-k keeps (so no rounding of the
    verify's p_f leaves a residual; q need not sum to 1 for that), and the
    draft on an id it removes: rejected, relu(p_f - q) is 0 everywhere, and
    the fallback must still follow p_f, never landing where the filter cuts."""
    torch.manual_seed(181)
    n, vocab_size = 30000, 3000
    target = (torch.randn(vocab_size, device=DEV) * 2).to(torch.bfloat16)
    temps = torch.ones(n, device=DEV)
    ks = torch.full((n,), 10, dtype=torch.int32, device=DEV)
    kept, p_f = sampler_kept(target[None], temps[:1], ks[:1])
    outside = int((~kept[0]).nonzero()[0])
    q = torch.where(kept[0], p_f[0] * 1.001, 0.0)
    q[outside] = 0.01
    drafts = torch.full((n,), outside, dtype=torch.int32, device=DEV)
    out, (accepted, _, _) = verify(
        **verify_batch(drafts, 1, target.expand(n, -1), temps),
        q=draft_q(q, drafts),
        step=59,
        top_ks=ks,
    )
    assert (accepted == 0).all()
    first = out[:, 0].long()
    assert kept[0, first].all(), "the fallback emitted an id the filter removes"
    freq = torch.bincount(first, minlength=vocab_size).float() / n
    torch.testing.assert_close(freq, p_f[0], rtol=0, atol=0.01)


def test_masked_and_nan_target_rows_filter_and_emit_inside_the_vocab():
    """Filtered target rows with masked (-inf) ids, and an all-NaN one: the
    masked row keeps `Sampler`'s set and its first token follows p_f, never
    landing on an id p_f gives no mass; the NaN row emits an id inside the
    vocab."""
    torch.manual_seed(167)
    n, vocab_size = 30000, 3000
    target = torch.randn(2, vocab_size, device=DEV) * 3
    target[0, torch.rand(vocab_size, device=DEV) < 0.3] = float("-inf")
    target[1] = float("nan")
    target = target.to(torch.bfloat16)
    temps = torch.full((2,), 0.8, device=DEV)
    ks = torch.tensor([20, 20], dtype=torch.int32, device=DEV)
    ps = torch.tensor([0.8, 0.8], device=DEV)
    kept, p_f = renormed_rows(target, temps, ks, ps)[:2]
    ref, ref_p = sampler_kept(target[:1], temps[:1], ks[:1], ps[:1])
    assert torch.equal(kept[0], ref[0])
    torch.testing.assert_close(p_f[0].float(), ref_p[0], rtol=1e-4, atol=1e-7)
    q = sparse(vocab_size, {i: 1 / 50 for i in range(50)})
    drafts = sample_ids(q, 2 * n)
    out, _ = verify(
        **verify_batch(drafts, 1, target.repeat(n, 1), temps.repeat(n)),
        q=draft_q(q, drafts),
        step=47,
        top_ks=ks.repeat(n),
        top_ps=ps.repeat(n),
    )
    first = out[:, 0].long()
    assert ((first >= 0) & (first < vocab_size)).all()
    masked = first[0::2]
    assert (p_f[0, masked] > 0).all(), "emitted an id p_f gives no mass"
    freq = torch.bincount(masked, minlength=vocab_size).float() / n
    torch.testing.assert_close(freq, p_f[0].float(), rtol=0, atol=0.01)


def test_filters_that_keep_everything_leave_the_verify_bit_for_bit():
    """top_k >= V or -1 and top_p 1.0, as one value or per request: the same
    tokens and verdicts as no filter at all, coin for coin."""
    batch_size, num_spec_steps, vocab_size = 64, 4, 2 * TILE + 77
    logits, q_rows, drafts = _drafted(batch_size, num_spec_steps, vocab_size, 30, 157)
    temps = torch.tensor([1.0, 0.6, SAMPLER_EPS, 1.3], device=DEV).repeat(
        batch_size // 4
    )
    args = verify_batch(drafts, num_spec_steps, logits, temps)
    q = draft_q(q_rows, drafts)
    ref = verify(**args, q=q, step=3)
    every_k = torch.tensor(
        [-1, vocab_size, vocab_size + 5, -1], device=DEV, dtype=torch.int32
    )
    for ks, ps in (
        (every_k.repeat(batch_size // 4), torch.ones(batch_size, device=DEV)),
        (vocab_size, None),
        (None, 1.0),
    ):
        got = verify(**args, q=q, step=3, top_ks=ks, top_ps=ps)
        assert torch.equal(got[0], ref[0]) and torch.equal(got[1], ref[1]), (ks, ps)


def test_the_block_rule_accepts_no_fewer_drafts_than_the_token_rule():
    """Sun et al.'s guarantee beside the law: on the same drafts, q, target
    and coins, the block rule accepts at least as many drafts on average as
    the token rule, and here, with q off p at every position, strictly more."""
    torch.manual_seed(191)
    n, num_spec_steps, vocab_size = 40000, 4, 256
    target = (torch.randn(num_spec_steps, vocab_size, device=DEV) * 2).to(
        torch.bfloat16
    )
    q_rows = torch.softmax(
        target.float() + torch.randn(num_spec_steps, vocab_size, device=DEV) * 1.5,
        -1,
    )
    drafts = torch.multinomial(q_rows, n, replacement=True).t().reshape(-1)
    drafts = drafts.to(torch.int32)
    store = draft_q(q_rows.repeat(n, 1), drafts)
    args = verify_batch(
        drafts, num_spec_steps, target.repeat(n, 1), torch.ones(n, device=DEV)
    )
    _, (token, _, _) = verify(**args, q=store, step=67)
    _, (block, _, _) = verify(**args, q=store, step=67, block=True)
    token, block = token.float(), block.float()
    se = ((token.var() + block.var()) / n).sqrt().item()
    assert block.mean().item() > token.mean().item() + 3 * se, (
        block.mean().item(),
        token.mean().item(),
    )


def test_a_greedy_row_keeps_exact_match_under_the_block_rule():
    """The block rule is for sampled requests with q only: a greedy row in
    the same batch is verified by exact match against the target argmax."""
    torch.manual_seed(193)
    batch_size, num_spec_steps, vocab_size = 64, 3, 1024
    logits = torch.randn(batch_size * num_spec_steps, vocab_size, device=DEV).to(
        torch.bfloat16
    )
    q_rows = torch.softmax(
        torch.randn(batch_size * num_spec_steps, vocab_size, device=DEV), -1
    )
    drafts = torch.multinomial(q_rows, 1).view(-1).to(torch.int32)
    argmax = logits.float().argmax(-1).to(torch.int32)
    drafts[::2] = argmax[::2]
    temps = torch.tensor([SAMPLER_EPS, 1.0], device=DEV).repeat(batch_size // 2)
    args = verify_batch(drafts, num_spec_steps, logits, temps)
    q = draft_q(q_rows, drafts)
    token = verify(**args, q=q, step=71)
    block = verify(**args, q=q, step=71, block=True)
    greedy = temps <= SAMPLER_EPS
    assert torch.equal(token[0][greedy], block[0][greedy])
    assert torch.equal(token[1][:, greedy], block[1][:, greedy])


@pytest.mark.parametrize("name", ["input_ids", "cu_num_draft_tokens"])
def test_a_strided_flat_input_is_refused(name):
    """The verify kernels read these at unit stride through raw pointers, so
    a strided view would verify, and emit, other rows' tokens."""
    batch_size, num_spec_steps, vocab_size = 4, 3, 1024
    logits, q_rows, drafts = _drafted(batch_size, num_spec_steps, vocab_size, 200, 197)
    args = verify_batch(
        drafts, num_spec_steps, logits, torch.ones(batch_size, device=DEV)
    )
    flat = args[name]
    strided = torch.empty(flat.shape[0] * 2, *flat.shape[1:], dtype=flat.dtype)
    strided = strided.to(DEV)[::2]
    strided.copy_(flat)
    args[name] = strided
    with pytest.raises(AssertionError):
        verify(**args, q=draft_q(q_rows, drafts), step=1)


def _queued_slots(set_words, queue, num_slots):
    """The slots a launch queued, part by part: sync set ``set_words``'s
    count of each part (`pending_floor_queue.queued_count_word`) and the
    queue, read on the host."""
    parts = queue_parts(_WAVE_SIZE)
    n = queue_part_capacity(num_slots, parts)
    counts = [int(set_words[queued_count_word(k)]) for k in range(parts)]
    return torch.cat([queue[k * n : k * n + c] for k, c in enumerate(counts)])


def _renorm_bits(monkeypatch, case, num_helper_ctas=None, fill=0):
    """The verify of ``case``, its chain launch's helper count forced to
    ``num_helper_ctas`` (None: the launch's own, `chain_grid`), every work
    region but the sync sets and the unfinished slots filled with the 32-bit
    word ``fill`` first, the coarse units' claims (which no launch zeroes)
    included: each slot's `RenormedProbs` and floor_bin / n_above /
    mass_above, a (batch_size, slots_per_req, ...) tensor each, whether each
    slot was queued, the chain's output token ids and each request's
    accepted count and its draft tokens past it (``verify_outcome``'s first
    two rows, by request), and the sync set the next launch counts in. Every
    request's count of unfinished slots is back at zero past the launch."""
    chain = ratio_verify_module.chain_speculative_sampling_from_renorm

    def forced(*a, **kw):
        return chain(*a, **kw, num_helper_ctas=num_helper_ctas)

    monkeypatch.setattr(
        ratio_verify_module, "chain_speculative_sampling_from_renorm", forced
    )
    args, q, batch_size = case
    scratch = args["ratio_scratch"]
    work = scratch.work
    for t in (*work.stats, *work.renorm, *work.floor, work.sync.coarse_claims):
        t.view(torch.int32).fill_(fill)
    out, verify_outcome = verify(**args, q=q, step=5, top_ps=0.95)
    monkeypatch.undo()
    torch.cuda.synchronize()
    assert not work.sync.num_unfinished_slots.any()
    # The set the next launch takes; the launch counted in the other. The
    # case's scratch is its own, so taking it here moves no other launch.
    next_set = scratch.filtered_launches.take().sync_set

    def by_request(t):
        return t.view(batch_size, -1, *t.shape[1:]).clone()

    fields = {f"renorm.{k}": by_request(t) for k, t in work.renorm._asdict().items()}
    for k in ("floor_bin", "n_above", "mass_above"):
        fields[f"floor.{k}"] = by_request(getattr(work.floor, k))
    counted = work.sync.words[1 - next_set]
    num_slots = batch_size * fields["renorm.row_max"].shape[1]
    queued = torch.zeros_like(work.floor.queue, dtype=torch.bool)
    queued[_queued_slots(counted, work.floor.queue, num_slots).long()] = True
    fields["queued"] = by_request(queued[:num_slots])
    fields["output_token_ids"] = by_request(out)
    # The third row is each request's place in the step's tokens: its batch
    # position's, not the request's own.
    fields["verify_outcome"] = by_request(verify_outcome[:2].t().contiguous())
    return fields, work.sync.words[next_set].clone()


def _floor_case(order, dtype, num_spec_steps=5, vocab_size=8 * 4096):
    """Requests of ``num_spec_steps`` drafts, top-p 0.95, every bonus row flat
    (its floor below the tile window: a pending slot), request 3's every id
    alike, in request ``order``; logits of ``dtype``."""
    batch_size = order.numel()
    torch.manual_seed(97)
    logits = torch.randn(batch_size, num_spec_steps + 1, vocab_size, device=DEV) * 2.5
    logits[:, num_spec_steps] = torch.randn(batch_size, vocab_size, device=DEV) * 0.05
    logits[1, 2] = torch.randn(vocab_size, device=DEV) * 0.05
    # Every id alike: every id in one bin of each count.
    logits[3, num_spec_steps] = 1.5
    # A drafter's q as stored: its `num_q_candidates_for` largest.
    q_logits = torch.randn(batch_size, num_spec_steps, vocab_size, device=DEV) * 3
    q_rows = top_of(q_logits, num_q_candidates_for(vocab_size))
    drafts = torch.multinomial(q_rows.view(-1, vocab_size), 1).view(
        batch_size, num_spec_steps
    )
    logits, q_rows, drafts = logits[order], q_rows[order], drafts[order]
    drafts = drafts.reshape(-1).to(torch.int32)
    args = verify_batch(
        drafts,
        num_spec_steps,
        logits[:, :num_spec_steps].reshape(-1, vocab_size),
        torch.ones(batch_size, device=DEV),
        bonus=logits[:, num_spec_steps],
        dtype=dtype,
    )
    # Each request on its own noise stream wherever ``order`` puts it.
    args["noise_stream_ids"] = order.to(torch.int64)
    return args, draft_q(q_rows.reshape(-1, vocab_size), drafts), batch_size


@pytest.mark.parametrize(
    "dtype, num_helper_ctas",
    [
        *((torch.bfloat16, h) for h in (1, 2, 3, 7, 16, 64, None)),
        (torch.float16, 7),
        (torch.float16, None),
    ],
)
def test_a_pending_slots_floor_does_not_depend_on_its_helper_or_queue_position(
    monkeypatch, dtype, num_helper_ctas
):
    """The pending slots' floors are counted by the chain launch's CTAs
    (`pending_floor_helper_ctas`), the one completing a slot's fine count
    finishing it, and whichever CTA closes a request's last pending slot
    running its chain: whichever CTA counts a unit, however many helpers
    there are and in whatever order the slots queue (here, the
    requests reversed), each slot's renormed p and floor are the same bits,
    the same slots are queued, the chain's outputs are the same, and the
    launch leaves the next launch's sync set zero; bf16 and fp16 logits. The
    work regions hold words no launch writes (`_POISONS`) before it: a word
    read before it is written shows as a difference."""
    order = torch.arange(6, device=DEV)
    want, _ = _renorm_bits(monkeypatch, _floor_case(order, dtype), num_helper_ctas=1)
    assert want["queued"].sum() > 1
    for reverse in (False, True):
        perm = order.flip(0) if reverse else order
        for fill in _POISONS:
            got, sync = _renorm_bits(
                monkeypatch, _floor_case(perm, dtype), num_helper_ctas, fill
            )
            assert not sync.any()
            _assert_same_renorm_bits(got, want, perm)


def test_helpers_past_the_ctas_the_device_holds_end_with_one_helpers_bits(
    monkeypatch,
):
    """A chain launch of more helper CTAs than the device holds at once, over
    more floor units than it holds: a helper's own units that it has not
    yet claimed are claimed and counted by the CTAs whose fine units wait
    on them, so no CTA waits on one that may not be running
    (`pending_floor_helper_ctas`), and the launch ends, with the bits of a
    launch of one helper."""
    places = compute_units(torch.cuda.current_device()) * HELPER_OCCUPANCY
    order = torch.arange(32, device=DEV)
    vocab_size = 32 * TILE
    want, _ = _renorm_bits(
        monkeypatch,
        _floor_case(order, torch.bfloat16, vocab_size=vocab_size),
        num_helper_ctas=1,
    )
    # A tile a unit: a phase of more units than the device holds CTAs.
    assert int(want["queued"].sum()) * (vocab_size // TILE) > places
    got, sync = _renorm_bits(
        monkeypatch,
        _floor_case(order, torch.bfloat16, vocab_size=vocab_size),
        num_helper_ctas=2 * places + 7,
    )
    assert not sync.any()
    _assert_same_renorm_bits(got, want, order)


def _assert_same_renorm_bits(got, want, perm):
    """``got`` (`_renorm_bits`) is ``want``'s requests in the order ``perm``,
    bit for bit: the floor fields at the slots ``want`` queued, the
    `_DRAFT_SLOTS_ONLY` fields at the draft slots, the rest whole."""
    queued = want["queued"][perm]
    for name, t in want.items():
        t = t[perm]
        g = got[name]
        if name.startswith("floor."):
            t, g = t[queued], g[queued]
        elif name in _DRAFT_SLOTS_ONLY:
            t, g = t[:, :-1], g[:, :-1]
        assert torch.equal(g.view(torch.uint8), t.view(torch.uint8)), name


def _strided_batch(batch_size, num_spec_steps, vocab_size):
    """``batch_size`` requests of ``num_spec_steps`` drafts whose neighbours a request
    CTA's stride apart differ in every way its LDS carries from one request
    to the next: a flat bonus row (a pending slot: the request verified by
    whichever CTA closes its last pending slot, the request CTA reading its
    slots again and restaging its masses where it is that CTA) on two
    requests in three, a flat draft row besides on one in seven, and
    greedy, cool and plain temperatures in turn.
    ``(logits, temperatures, q_rows, drafts)``."""
    torch.manual_seed(131)
    r = torch.arange(batch_size, device=DEV)
    logits = torch.randn(batch_size, num_spec_steps + 1, vocab_size, device=DEV) * 2.5
    flat_bonus = r % 3 != 2
    logits[flat_bonus, num_spec_steps] = (
        torch.randn(int(flat_bonus.sum()), vocab_size, device=DEV) * 0.05
    )
    flat_draft = r % 7 == 0
    logits[flat_draft, 1] = (
        torch.randn(int(flat_draft.sum()), vocab_size, device=DEV) * 0.05
    )
    temperatures = torch.tensor([0.0, 0.7, 1.0], device=DEV)[r % 3]
    q_logits = torch.randn(batch_size, num_spec_steps, vocab_size, device=DEV) * 3
    q_rows = top_of(q_logits, num_q_candidates_for(vocab_size))
    drafts = torch.multinomial(q_rows.view(-1, vocab_size), 1).view(
        batch_size, num_spec_steps
    )
    return logits, temperatures, q_rows, drafts


def _verify_requests(logits, temperatures, q_rows, drafts, at):
    """The verify of requests ``at`` (a range) of `_strided_batch` as one
    batch, each request on its own noise stream (its index):
    ``(output_token_ids, accepted drafts)``."""
    num_spec_steps = drafts.shape[1]
    vocab_size = logits.shape[2]
    d = drafts[at].reshape(-1).to(torch.int32)
    args = verify_batch(
        d,
        num_spec_steps,
        logits[at, :num_spec_steps].reshape(-1, vocab_size),
        temperatures[at],
        bonus=logits[at, num_spec_steps],
    )
    args["noise_stream_ids"] = torch.arange(
        at.start, at.stop, dtype=torch.int64, device=DEV
    )
    out, outcome = verify(
        q=draft_q(q_rows[at].reshape(-1, vocab_size), d),
        step=3,
        top_ps=0.95,
        **args,
    )
    return out, outcome[0]


def test_a_batch_past_the_resident_ctas_verifies_each_request_as_alone():
    """A batch of more requests than the device holds CTAs: the chain
    launch's request CTAs each take the requests a stride apart
    (`layout.chain_grid`), a request with a pending slot verified by
    whichever CTA closes its last pending slot. Each request's tokens and
    accepted count are the bits of its verify in a batch that fits (a
    request a CTA), the neighbours one CTA serves alike in nothing
    (`_strided_batch`)."""
    places = compute_units(torch.cuda.current_device()) * HELPER_OCCUPANCY
    batch_size = 2 * places + 37
    num_spec_steps = 3
    case = _strided_batch(batch_size, num_spec_steps, 2 * TILE)
    out, accepted = _verify_requests(*case, range(batch_size))
    fits = places // HELPER_OCCUPANCY
    for start in range(0, batch_size, fits):
        at = range(start, min(start + fits, batch_size))
        want_out, want_accepted = _verify_requests(*case, at)
        assert torch.equal(out[start : at.stop], want_out), start
        assert torch.equal(accepted[start : at.stop], want_accepted), start


#: 32-bit words filling the work regions before a verify: all ones, and
#: a NaN in each bf16 half. No launch writes either.
_POISONS = (-1, 0x7FC07FC0)
#: `RenormedProbs` fields the renorm writes at a draft slot only (every
#: request of `_floor_case` has a live q): its last slot, the bonus, unread.
_DRAFT_SLOTS_ONLY = ("renorm.draft_token", "renorm.p_at_q_candidates")


# ---- forced acceptance (--spec-decode-acceptance-length) ----------------------
#
# The verify runs whole and only its accept decision follows the configured
# rates (`RatioVerifyInputs.synthetic_rates`, `first_forced_rejection`), which
# InferenceX's throughput runs reach with ATOM_SPEC_LOSSLESS_SAMPLING and an
# injected AL.

#: Golden acceptance lengths by draft length (ROCm/ATOM#4512's Kimi-K3.1-Pro
#: DSpark curve), the schedules the forced-acceptance checks replay.
GOLDEN_AL = {1: 1.852, 2: 2.522, 3: 3.006, 4: 3.363, 5: 3.671, 6: 3.831, 7: 3.957}


def _schedule(name, num_spec_steps):
    """Per-position unconditional rates: the golden AL's minimum-variance
    schedule (forced at all positions but one), or a geometric one whose
    every position is a coin."""
    if name == "golden":
        return acceptance_length_to_rates(GOLDEN_AL[num_spec_steps], num_spec_steps)
    return [0.8 ** (i + 1) for i in range(num_spec_steps)]


def _forced_counts(args, step, synthetic, noise_stream_ids):
    """Each request's accepted drafts under forced acceptance, from its
    accept uniforms (`uniform53`, the verify's) and the conditional rates
    ``synthetic`` alone (`forced_stop_reference`)."""
    cu = [0] + args["cu_num_draft_tokens"].tolist()
    if noise_stream_ids is None:
        noise_stream_ids = torch.zeros(len(cu) - 1, dtype=torch.int64)
    counts = []
    for req_idx in range(len(cu) - 1):
        coins = uniform53(
            ACCEPT_KEY | step,
            torch.arange(cu[req_idx + 1] - cu[req_idx]),
            noise_stream_ids[req_idx].cpu(),
        ).tolist()
        counts.append(forced_stop_reference(coins, synthetic))
    return torch.tensor(counts, dtype=torch.int32, device=DEV)


#: (draft lengths, schedule, filtered) of the reference check: every golden
#: draft length with both schedules, and past a wave's lanes of slots.
_FORCED_CELLS = [
    (num_spec_steps, schedule, filtered)
    for num_spec_steps in sorted(GOLDEN_AL)
    for schedule in ("golden", "geometric")
    for filtered in (False, True)
] + [(69, "geometric", False), (69, "geometric", True)]


@pytest.mark.parametrize(
    "num_spec_steps, schedule, filtered",
    _FORCED_CELLS,
    ids=[f"k{k}-{s}-{'p_f' if f else 'p'}" for k, s, f in _FORCED_CELLS],
)
@pytest.mark.parametrize("block", [False, True], ids=["token", "block"])
def test_forced_acceptance_keeps_the_verify_and_decides_by_the_rates(
    num_spec_steps, schedule, filtered, block
):
    """Against `ratio_verify_reference` on the same uniforms: every request
    keeps exactly the drafts the rates keep on its accept uniforms -- sampled,
    greedy, without q, filtered or not, by the token or the block rule -- and
    emits the reference's tokens: the drafts, then a greedy request's argmax
    or a sampled one's residual sample (the block rule's ``relu(w_tau p_f -
    q)``), or the bonus sample."""
    batch_size, vocab_size = 96, _DENSE_VOCAB
    if num_spec_steps in GOLDEN_AL:
        rates = _schedule(schedule, num_spec_steps)
    else:
        # Past a wave's lanes of slots: slow enough a decay that requests
        # stop deep in the block too.
        rates = [0.99 ** (i + 1) for i in range(num_spec_steps)]
    synthetic = synthetic_cond_rates(tuple(rates))
    logits, q_rows, drafts = _drafted(batch_size, num_spec_steps, vocab_size, 40, 67)
    # Not stored: q(x) = 0 whatever xslot says.
    drafts[5::23] = vocab_size - 1
    temps = torch.tensor([1.0, 0.6, SAMPLER_EPS, 1.3], device=DEV).repeat(
        batch_size // 4
    )
    args = verify_batch(drafts, num_spec_steps, logits, temps)
    args["q_row_base"][7::11] = -1
    q = draft_q(q_rows, drafts)
    n, xslot = q.meta.unbind(1)
    xslot[1::9] = (xslot[1::9] + 1) % n[1::9]
    top_ks = top_ps = None
    if filtered:
        top_ks = torch.tensor([-1, 30, 300, 5, -1], dtype=torch.int32, device=DEV)
        top_ps = torch.tensor([1.0, 0.9, 1.0, 0.6, 0.95, 0.8, 1.0], device=DEV)
        top_ks = top_ks.repeat(batch_size)[:batch_size]
        top_ps = top_ps.repeat(batch_size)[:batch_size]
    seq_ids = torch.randint(0, 1 << 62, (batch_size,), dtype=torch.int64, device=DEV)
    for step, noise_stream_ids in ((0, None), (1, None), (2, seq_ids)):
        args["noise_stream_ids"] = noise_stream_ids
        out, verify_outcome = verify(
            **args,
            q=q,
            step=step,
            top_ks=top_ks,
            top_ps=top_ps,
            block=block,
            synthetic=synthetic,
        )
        ref_out, ref_verify_outcome, undecided = ratio_verify_reference(
            args, q, step, top_ks, top_ps, block, noise_stream_ids, synthetic
        )
        # The count is the rates' on every request, whatever p and q say.
        forced = _forced_counts(args, step, synthetic, noise_stream_ids)
        assert torch.equal(verify_outcome[0], forced), step
        assert torch.equal(ref_verify_outcome[0], forced), step
        assert torch.equal(verify_outcome[1], num_spec_steps - forced), step
        assert undecided.sum() <= batch_size // 16, step
        decided = ~undecided
        assert torch.equal(out[decided], ref_out[decided]), step
        assert torch.equal(
            verify_outcome[:, decided], ref_verify_outcome[:, decided]
        ), step


@pytest.mark.parametrize("block", [False, True], ids=["token", "block"])
def test_forced_rejection_resamples_and_forced_acceptance_keeps_any_draft(block):
    """The two ends of the rates. All 0 (AL 1): every request rejects its
    first draft, a greedy request emitting its argmax and a sampled one a
    residual sample -- an id with p > q, and the very token the real verify
    emits on the same uniforms wherever it rejected there too. All 1 (AL k +
    1): every draft is kept, ones the real rule always rejects (not in q,
    filtered out) included, then the bonus sample the real verify emits
    where it kept them all too."""
    batch_size, num_spec_steps, vocab_size = 64, 3, _DENSE_VOCAB
    logits, q_rows, drafts = _drafted(batch_size, num_spec_steps, vocab_size, 40, 97)
    drafts[2::7] = vocab_size - 1  # not in q
    temps = torch.tensor([1.0, SAMPLER_EPS, 0.7, 1.0], device=DEV).repeat(
        batch_size // 4
    )
    args = verify_batch(drafts, num_spec_steps, logits, temps)
    args["noise_stream_ids"] = torch.arange(batch_size, device=DEV)
    q = draft_q(q_rows, drafts)
    greedy = temps <= SAMPLER_EPS
    sampled = ~greedy

    out, verdict = verify(
        **args, q=q, step=9, block=block, synthetic=(0.0,) * num_spec_steps
    )
    real_out, real_verdict = verify(**args, q=q, step=9, block=block)
    assert (verdict[0] == 0).all() and (out[:, 1:] == -1).all()
    first_logits = logits.view(batch_size, num_spec_steps, vocab_size)[:, 0]
    argmax = first_logits.float().argmax(-1).to(torch.int32)
    assert torch.equal(out[greedy, 0], argmax[greedy])
    first = out[sampled, 0].long()
    p_first = torch.softmax(
        first_logits[sampled].double() / temps[sampled, None].double(), -1
    ).gather(1, first[:, None])
    q_first = q_rows.view(batch_size, num_spec_steps, vocab_size)[sampled, 0]
    q_first = q_first.double().gather(1, first[:, None])
    assert (p_first > q_first).all()
    both = sampled & (real_verdict[0] == 0)
    assert both.any()
    assert torch.equal(out[both, 0], real_out[both, 0])

    top_ks = torch.full((batch_size,), 20, dtype=torch.int32, device=DEV)
    for filters in (None, top_ks):
        out, verdict = verify(
            **args,
            q=q,
            step=9,
            top_ks=filters,
            block=block,
            synthetic=(1.0,) * num_spec_steps,
        )
        assert (verdict[0] == num_spec_steps).all()
        assert torch.equal(
            out[:, :num_spec_steps], drafts.view(batch_size, num_spec_steps)
        )
        assert (out[:, num_spec_steps] >= 0).all()  # the bonus sample
        real_out, real_verdict = verify(
            **args, q=q, step=9, top_ks=filters, block=block
        )
        whole = real_verdict[0] == num_spec_steps
        assert torch.equal(out[whole], real_out[whole])


@pytest.mark.parametrize("num_spec_steps", sorted(GOLDEN_AL))
def test_the_accepted_length_follows_the_injected_rates(num_spec_steps):
    """What InferenceX reads back (1 + accepted drafts per step): over many
    requests and steps the accepted-count distribution is the rates' -- for
    the golden AL, ``m`` or ``m + 1`` drafts at the leftover fraction, for a
    geometric schedule ``r_c - r_(c+1)`` -- and the mean AL the injected
    one, for sampled and greedy requests alike."""
    batch_size, vocab_size, steps = 256, 1000, 8
    logits, q_rows, drafts = _drafted(
        batch_size, num_spec_steps, vocab_size, 40, 80 + num_spec_steps
    )
    temps = torch.tensor([1.0, SAMPLER_EPS, 0.6, 1.3], device=DEV).repeat(
        batch_size // 4
    )
    args = verify_batch(drafts, num_spec_steps, logits, temps)
    args["noise_stream_ids"] = torch.arange(batch_size, device=DEV)
    q = draft_q(q_rows, drafts)
    sampled = (temps > SAMPLER_EPS).repeat(steps)
    for schedule in ("golden", "geometric"):
        rates = _schedule(schedule, num_spec_steps)
        synthetic = synthetic_cond_rates(tuple(rates))
        counts = torch.cat(
            [
                verify(**args, q=q, step=s, synthetic=synthetic)[1][0]
                for s in range(steps)
            ]
        ).long()
        law = torch.tensor([1.0, *rates, 0.0], dtype=torch.float64, device=DEV)
        law = law[:-1] - law[1:]  # P(count = c), c = 0..num_spec_steps
        positions = torch.arange(num_spec_steps + 1, device=DEV).double()
        mean = law @ positions
        var = law @ (positions - mean) ** 2
        for subset in (sampled, ~sampled):
            n = int(subset.sum())
            freq = (
                torch.bincount(counts[subset], minlength=num_spec_steps + 1).double()
                / n
            )
            # 4 standard errors, and exact where the law is 0 or 1.
            bound = 4 * (law * (1 - law) / n).sqrt() + 1e-12
            assert (freq - law).abs().le(bound).all(), (schedule, freq, law)
            al = 1 + counts[subset].double().mean()
            assert abs(al - (1 + mean)) <= 4 * (var / n).sqrt() + 1e-12, schedule
        if schedule == "golden":
            assert abs(1 + mean.item() - GOLDEN_AL[num_spec_steps]) < 1e-6
