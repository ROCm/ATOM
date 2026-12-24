# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The race draft (`race_sample`) and its verify (`ratio_verify`, then the
race verify, `race_verify`) against laws computed here in plain torch from
the inputs alone -- never from what the kernels stored:

- the draft: its ids follow ``softmax((base + W1[prev] W2^T) / T)``
  (chi-square), and what it stores (the logits, the row's max and ``log Z``,
  ``q(x)``) is that row;
- the draft and the verify at the lowest sampled temperatures, two ids tied
  or a float32 ulp apart: the draft draws q and stores the q it draws from,
  and the first emitted token follows ``p_f``;
- the verify, first token: the token emitted first follows the target's
  ``p_f`` (`filtered_p`), with and without top-k / top-p, token and block rule;
- the verify, three chained positions: each emitted token follows ``p_f``
  given the one before it, and the block rule's mean accepted length equals,
  within its standard error, that of a dense-q torch reference of the race
  draft and the block rule (`_reference_chain`, its own random numbers).

The draft ranks run in one process. The single-rank verify uses the
production FlyDSL stages with local peer storage. The multi-shard statistical
reference concatenates the Triton records in rank order. Real peer exchange
and graph replay are exercised by `test_race_verify_tp.py`.
Chi-square: bins expected below 5 pooled; a law holds where
``z = (chi2 - dof) / sqrt(2 dof) < 4``."""

import math

import pytest
import torch
from spec_lossless_reference import DEV, MARKOV_RANK, filtered_p, tables, verify_batch

from atom.model_ops.spec_sampling.draft.race_sample import (
    RaceBlock,
    RaceStore,
    race_work,
)
from atom.model_ops.spec_sampling.sparse_q_store import SparseQStore
from atom.model_ops.spec_sampling.targets import RACE_ARCHS
from atom.model_ops.spec_sampling.verify.race_verify import (
    RaceVerifyWork,
    race_verify_fixup,
)
from atom.model_ops.spec_sampling.verify.ratio_verify import (
    RatioVerifyInputs,
    ratio_verify,
    ratio_verify_scratch,
)
from gpu.race_oracle import (
    OracleRaceWork,
    oracle_race_decide,
    oracle_race_pass,
)

Z_MAX = 4.0
TP_SIZE = 2
VERIFY_TP = [pytest.param(1, marks=pytest.mark.arch(*RACE_ARCHS)), TP_SIZE]


def _z(counts, expected):
    """z of the chi-square of integer ``counts`` against ``expected`` counts;
    inf where a count falls where nothing is expected."""
    counts, expected = counts.double(), expected.double()
    # an id drawn where it has no mass fails outright, before any pooling
    if float(counts[expected <= 0].sum()) > 0:
        return float("inf")
    small = expected < 5
    obs = torch.cat((counts[~small], counts[small].sum().view(1)))
    exp = torch.cat((expected[~small], expected[small].sum().view(1)))
    keep = exp > 0
    if float(obs[~keep].sum()) > 0:
        return float("inf")
    chi2 = float(((obs - exp)[keep] ** 2 / exp[keep]).sum())
    dof = max(int(keep.sum()) - 1, 1)
    return (chi2 - dof) / math.sqrt(2 * dof)


def _markov_logits(base, prev, w1, w2):
    """``base + W1[prev] W2^T`` in fp32 (the draft's logits before T)."""
    return base.float() + w1[prev].float() @ w2.float().T


class _Drawn:
    """One raced position over ``TP_SIZE`` emulated ranks."""

    def __init__(self, base, prev, w1, w2, temps, seed):
        n, vocab = base.shape
        shard = vocab // TP_SIZE
        seed = torch.tensor([seed & 0x7FFFFFFF], dtype=torch.int32, device=DEV)
        row_base = torch.arange(n, dtype=torch.int32, device=DEV)
        ranks = []
        for r in range(TP_SIZE):
            out = torch.full((n, 1), -1, dtype=torch.int64, device=DEV)
            store = SparseQStore.allocate(n, 1, DEV)
            work = race_work(1, n, n, shard, row_base, DEV)
            own = base[:, r * shard : (r + 1) * shard].contiguous().view(n, 1, shard)
            block = RaceBlock(
                own,
                prev,
                w1,
                w2,
                out,
                store,
                row_base,
                temps,
                seed,
                0,
                work,
                r * shard,
                TP_SIZE,
            )
            ranks.append((block, out, store, work))
        gathered = torch.cat([block.step(0, None) for block, *_ in ranks], 0)
        for block, *_ in ranks:
            block.last(gathered)
        torch.cuda.synchronize()
        _, out, store, work = ranks[0]
        for _, other_out, other_store, other_work in ranks[1:]:
            assert torch.equal(other_out, out), "ranks drew different ids"
            assert torch.equal(other_store.probs, store.probs)
            assert torch.equal(other_work.store.row_stats, work.store.row_stats)
        self.ids = out[:, 0].clone()
        #: the one-entry store rows (x, q(x)) the ratio verify reads
        self.one = store
        #: the whole row's logits, the ranks' shards side by side
        self.logits = torch.cat([w.store.logits for *_, w in ranks], 1)
        #: the row's max logit and log Z
        self.row_stats = work.store.row_stats.clone()


def _stack(drawn, field):
    """Position j's rows of every request as one request-major tensor."""
    return torch.stack([getattr(d, field) for d in drawn], 1).flatten(0, 1)


def _verify(
    drawn, drafts, target, temps, step, block, top_k=None, top_p=None, tp_size=1
):
    """Verify the sparse anchors and return the dense verdict and accepted count.

    TP1 executes the FlyDSL product stages. With multiple emulated ranks the
    Triton oracle concatenates records in rank order before deciding.
    """
    steps = len(drawn)
    batch_size = temps.shape[0]
    vocab = target.shape[1]
    one = SparseQStore(
        *(
            torch.stack([getattr(d.one, f) for d in drawn], 1).flatten(0, 1)
            for f in ("ids", "probs", "meta")
        )
    )
    logits_l = _stack(drawn, "logits")
    row_stats = _stack(drawn, "row_stats").contiguous()
    shard = vocab // tp_size
    batch = verify_batch(drafts.to(torch.int32), steps, target, temps)
    logits = batch["step_logits"].view(-1, 1, vocab)
    # the race rows lie as the q rows do: request b's at b * steps
    race_row_base = batch["q_row_base"]
    ranks = []
    for r in range(tp_size):
        store = RaceStore(
            logits_l[:, r * shard : (r + 1) * shard].contiguous(), row_stats
        )
        scratch = ratio_verify_scratch(batch_size, steps, vocab, DEV)
        out = torch.empty((batch_size, steps + 1), dtype=torch.int32, device=DEV)
        outcome = torch.empty((3, batch_size), dtype=torch.int32, device=DEV)
        ratio_verify(
            out,
            outcome,
            batch["cu_num_draft_tokens"],
            batch["input_ids"],
            logits,
            RatioVerifyInputs(
                q_store=one,
                q_row_base=batch["q_row_base"],
                step=step,
                noise_stream_ids=batch["noise_stream_ids"],
                temperatures=temps,
                top_ks=top_k,
                top_ps=top_p,
                scratch=scratch,
                block=block,
                synthetic_rates=None,
            ),
            steps,
        )
        if tp_size == 1:
            work = RaceVerifyWork(out.numel(), steps, shard, DEV, 0, 1)
            work.open_peers(None)
            race_verify_fixup(
                out,
                outcome,
                logits,
                batch["target_logits_indices"],
                batch["bonus_logits_indices"],
                scratch.work.renorm,
                store,
                race_row_base,
                temps,
                batch["noise_stream_ids"],
                step,
                block,
                None,
                work,
            )
            return out, outcome[0]
        work = OracleRaceWork(batch_size * (steps + 1), steps, shard, DEV)
        ranks.append((out, outcome, scratch, store, work))
    # the race verify a rank at a time: every rank's pass, the records
    # gathered (rank-major, as the peer exchange lays them), then every
    # rank's decide
    records = []
    for r, (out, _, scratch, store, work) in enumerate(ranks):
        work.verifies += 1
        rec = oracle_race_pass(
            out,
            logits,
            batch["target_logits_indices"],
            batch["bonus_logits_indices"],
            scratch.work.renorm,
            store,
            race_row_base,
            temps,
            batch["noise_stream_ids"],
            step,
            block,
            work,
            r,
            tp_size,
        )
        records.append(rec.clone())
    gathered = torch.cat(records, 0)
    for out, outcome, scratch, store, work in ranks:
        oracle_race_decide(
            gathered,
            out,
            outcome,
            scratch.work.renorm,
            temps,
            race_row_base,
            batch["noise_stream_ids"],
            step,
            block,
            None,
            work,
            tp_size,
        )
    torch.cuda.synchronize()
    out, outcome = ranks[0][:2]
    for other_out, other_outcome, *_ in ranks[1:]:
        assert torch.equal(other_out, out), "ranks decided different tokens"
        assert torch.equal(other_outcome, outcome)
    return out, outcome[0]


def _one_row(n, vocab, temperature, seed):
    base, prev, w1, w2 = tables(1, vocab, MARKOV_RANK, seed=seed)
    base = (base.float() * 3).to(torch.bfloat16)
    temps = torch.full((n,), temperature, device=DEV)
    return base.expand(n, -1).contiguous(), prev.expand(n).contiguous(), w1, w2, temps


def _assert_stores_q(drawn, logits, temperature):
    """What the draft stored is the row: its logits, its max and ``log Z``
    over ``logits / T``, and each draw's ``q(x)``."""
    n = drawn.ids.shape[0]
    s = (logits.double() - logits.double().max()) / temperature
    q = torch.softmax(s, -1)
    # the GEMV sums in another order than torch's matmul
    torch.testing.assert_close(
        drawn.logits[0].double(), logits.double(), atol=1e-4, rtol=1e-5
    )
    torch.testing.assert_close(
        drawn.row_stats[:, 0].double(),
        logits.double().max().expand(n),
        atol=1e-4,
        rtol=1e-5,
    )
    torch.testing.assert_close(
        drawn.row_stats[:, 1].double(),
        torch.logsumexp(s, 0).expand(n),
        atol=1e-3,
        rtol=1e-5,
    )
    torch.testing.assert_close(
        drawn.one.probs[:, 0].double(), q[drawn.ids], atol=0, rtol=5e-3
    )
    return q


@pytest.mark.parametrize("temperature", [1.0, 0.6])
def test_race_draws_and_stores_softmax_of_the_markov_logits(temperature):
    n, vocab = 40000, 2048
    base, prev, w1, w2, temps = _one_row(n, vocab, temperature, 101)
    drawn = _Drawn(base, prev, w1, w2, temps, 7)
    logits = _markov_logits(base[:1], prev[:1], w1, w2)[0]
    q = _assert_stores_q(drawn, logits, temperature)
    counts = torch.bincount(drawn.ids, minlength=vocab)
    assert _z(counts, q * n) < Z_MAX


# Two ids at the max of 20 (bf16-exact), tied or the second one float32 ulp
# (2^-19 at 20) lower through the Markov term, every other id far below: at
# these temperatures fp32 ``l / T`` cannot hold the race's noise or log 2.
_HIGH, _LOW = 5, 1029  # one id on each of `TP_SIZE` ranks' shards
_ULP = 2.0**-19


def _near_tie(n, vocab, gap):
    """Draft tables whose every row's logits are ``20`` at `_HIGH`, ``20 -
    gap`` at `_LOW` (``gap`` 0 or `_ULP`), ``0`` elsewhere."""
    base = torch.zeros(1, vocab, device=DEV)
    base[0, _HIGH] = base[0, _LOW] = 20.0
    base = base.to(torch.bfloat16).expand(n, -1).contiguous()
    w1 = torch.zeros(vocab, MARKOV_RANK, dtype=torch.bfloat16, device=DEV)
    w2 = torch.zeros(vocab, MARKOV_RANK, dtype=torch.bfloat16, device=DEV)
    prev = torch.zeros(n, dtype=torch.int64, device=DEV)
    if gap:
        w1[0, 0] = 2.0**-10
        w2[_LOW, 0] = -(2.0**-9)
    return base, prev, w1, w2


@pytest.mark.parametrize(
    "temperature, gap",
    [(1e-9, 0.0), (1e-7, 0.0), (1e-5, 0.0), (1e-6, _ULP), (1e-5, _ULP)],
    ids=["tied-1e-9", "tied-1e-7", "tied-1e-5", "ulp-1e-6", "ulp-1e-5"],
)
def test_race_at_a_low_temperature_draws_and_stores_its_q(temperature, gap):
    """At the lowest sampled temperatures the race still draws from q and
    stores the q it draws from: tied ids 1/2 each (not the lowest id every
    time, not q = 1 each), ids a float32 ulp apart by ``exp(-ulp / T)``."""
    n, vocab = 40000, 2048
    base, prev, w1, w2 = _near_tie(n, vocab, gap)
    temps = torch.full((n,), temperature, device=DEV)
    drawn = _Drawn(base, prev, w1, w2, temps, 13)
    logits = _markov_logits(base[:1], prev[:1], w1, w2)[0]
    assert float(logits[_HIGH] - logits[_LOW]) == gap
    q = _assert_stores_q(drawn, logits, temperature)
    assert float(q[_HIGH] + q[_LOW]) == pytest.approx(1.0, abs=1e-12)
    if gap == 0.0:
        assert float(q[_HIGH]) == float(q[_LOW]) == pytest.approx(0.5)
    counts = torch.bincount(drawn.ids, minlength=vocab)
    assert _z(counts, q * n) < Z_MAX


@pytest.mark.parametrize("tp_size", VERIFY_TP)
@pytest.mark.parametrize("block", [False, True])
@pytest.mark.parametrize(
    "temperature, gap",
    [(1e-8, 0.0), (1e-7, 0.0), (1e-6, _ULP), (1e-5, _ULP)],
    ids=["tied-1e-8", "tied-1e-7", "ulp-1e-6", "ulp-1e-5"],
)
def test_race_verify_at_a_low_temperature_emits_the_targets_p(
    temperature, gap, block, tp_size
):
    """The verify of a low-temperature race draft emits the target's ``p_f``
    first: a target tied at its two maxima (1/2 each) against a draft tied
    or a float32 ulp apart, so the accept test and the residual both read the
    draft's dense q. Checked at the temperatures listed, for this target
    (two maxima of 20.0), where the target's own renorm (every verify's,
    `top_k_top_p_renorm_from_tile_stats`) holds the tied row sound. That is
    no temperature threshold: whether the renorm keeps a tied row sound
    depends on its max logit as well (a row at 40 is unsound at 1.2e-8, one
    at 10.5 sound at 5e-9), and at low temperatures main's ``p_f`` itself
    can miss summing to 1 (the rounding of ``m * scale`` in the tile sums);
    the tied 1e-7 case passes only because the draft is symmetric (the
    verify's target ``p_f`` there is 128 each, not 1/2; a pre-existing
    issue of main's tile sums, not of the race). The draft's draw is checked
    to 1e-9 on its own."""
    n, vocab = 40000, 2048
    base, prev, w1, w2 = _near_tie(n, vocab, gap)
    temps = torch.full((n,), temperature, device=DEV)
    drawn = _Drawn(base, prev, w1, w2, temps, 17)
    target = torch.zeros(vocab, device=DEV)
    target[_HIGH] = target[_LOW] = 20.0
    target = target.to(torch.bfloat16)
    out, accepted = _verify(
        [drawn], drawn.ids, target.expand(n, -1), temps, 23, block, tp_size=tp_size
    )
    p_f = filtered_p(target.view(1, -1), temperature).p_f[0]
    assert float(p_f[_HIGH]) == pytest.approx(0.5)
    counts = torch.bincount(out[:, 0].long(), minlength=vocab)
    assert _z(counts, p_f * n) < Z_MAX
    if gap:
        # a draft off the target is sometimes rejected
        assert 0 < float(accepted.float().mean()) < 1


@pytest.mark.parametrize("tp_size", VERIFY_TP)
@pytest.mark.parametrize("block", [False, True])
@pytest.mark.parametrize("top_k, top_p", [(-1, 1.0), (50, 0.8)])
def test_race_verify_emits_the_targets_filtered_p_first(block, top_k, top_p, tp_size):
    n, vocab = 40000, 2048
    base, prev, w1, w2, temps = _one_row(n, vocab, 1.0, 103)
    torch.manual_seed(104)
    target = base[0].float() + torch.randn(vocab, device=DEV)
    target[torch.rand(vocab, device=DEV) < 0.3] = float("-inf")
    target = target.to(torch.bfloat16)
    filters = (None, None)
    if top_k > 0 or top_p < 1:
        filters = (
            torch.full((n,), top_k, dtype=torch.int32, device=DEV),
            torch.full((n,), top_p, device=DEV),
        )
    drawn = _Drawn(base, prev, w1, w2, temps, 11)
    out, accepted = _verify(
        [drawn],
        drawn.ids,
        target.expand(n, -1),
        temps,
        19,
        block,
        *filters,
        tp_size=tp_size,
    )
    p_f = filtered_p(
        target.view(1, -1), 1.0, *[None if f is None else f[:1] for f in filters]
    ).p_f[0]
    counts = torch.bincount(out[:, 0].long(), minlength=vocab)
    assert _z(counts, p_f * n) < Z_MAX
    assert 0 < float(accepted.float().mean()) < 1


def _chain_tables(vocab, seed, noise):
    """The draft's tables and, for every previous id, the target's logits:
    the draft's own plus N(0, noise^2)."""
    base, _, w1, w2 = tables(1, vocab, MARKOV_RANK, seed=seed)
    base = (base.float() * 2).to(torch.bfloat16)
    draft = _markov_logits(
        base.expand(vocab, -1), torch.arange(vocab, device=DEV), w1, w2
    )
    torch.manual_seed(seed + 1)
    target = (draft + torch.randn(vocab, vocab, device=DEV) * noise).to(torch.bfloat16)
    return base, w1, w2, target


def _kernel_chain(n, vocab, steps, block, seed, anchor=3, noise=0.5, tp_size=1):
    base, w1, w2, table = _chain_tables(vocab, seed, noise)
    temps = torch.ones(n, device=DEV)
    prev = torch.full((n,), anchor, dtype=torch.int64, device=DEV)
    drawn, scored = [], []
    for k in range(steps):
        scored.append(table[prev])
        d = _Drawn(
            base.expand(n, -1).contiguous(), prev, w1, w2, temps, seed * 1000003 + k
        )
        drawn.append(d)
        prev = d.ids
    drafts = torch.stack([d.ids for d in drawn], 1).view(-1)
    target = torch.stack(scored, 1).view(n * steps, vocab)
    out, accepted = _verify(drawn, drafts, target, temps, 29, block, tp_size=tp_size)
    return table, out, accepted


def _reference_chain(n, vocab, steps, seed, rng_seed, anchor=3, noise=0.5):
    """The race draft and the block rule in dense-q torch, on torch's own
    random numbers: accepted drafts a request."""
    base, w1, w2, table = _chain_tables(vocab, seed, noise)
    gen = torch.Generator(device=DEV).manual_seed(rng_seed)

    def exp1(shape):
        u = 1.0 - torch.rand(shape, generator=gen, device=DEV, dtype=torch.float64)
        return -torch.log(u)

    prev = torch.full((n,), anchor, dtype=torch.int64, device=DEV)
    drafts, q, p_f = [], [], []
    for _ in range(steps):
        s = _markov_logits(base.expand(n, -1), prev, w1, w2).double()
        x = (s - torch.log(exp1(s.shape))).argmax(-1)
        q.append(torch.softmax(s, -1))
        p_f.append(torch.softmax(table[prev].double(), -1))
        drafts.append(x)
        prev = x
    rows = torch.arange(n, device=DEV)
    w = torch.ones(n, dtype=torch.float64, device=DEV)
    weights = []
    for j in range(steps):
        ratio = p_f[j][rows, drafts[j]] / q[j][rows, drafts[j]]
        w = torch.minimum(w * ratio, torch.ones_like(w))
        weights.append(w)
    coins = torch.rand(n, steps, generator=gen, device=DEV, dtype=torch.float64)
    tau = torch.zeros(n, dtype=torch.int64, device=DEV)
    for j in range(steps):
        wj = weights[j]
        if j + 1 < steps:
            # the residual mass at the next position (its p_f given x_j)
            mass = (wj[:, None] * p_f[j + 1] - q[j + 1]).clamp_min(0).sum(-1)
            denom = mass + 1.0 - wj
            h = torch.where(denom > 0, mass / denom.clamp_min(1e-300), 1.0)
        else:
            h = wj
        tau = torch.where(coins[:, j] <= h, torch.full_like(tau, j + 1), tau)
    return tau


@pytest.mark.parametrize("tp_size", VERIFY_TP)
def test_race_chain_follows_the_target_and_the_block_rules_acceptance(tp_size):
    n, vocab, steps, seed = 30000, 1024, 3, 79
    table, out, accepted = _kernel_chain(n, vocab, steps, True, seed, tp_size=tp_size)
    cond = torch.softmax(table.float(), -1)
    prior = torch.full((n,), 3, dtype=torch.int64, device=DEV)
    for k in range(steps):
        reached = accepted >= k
        given = prior[reached] if k == 0 else out[reached, k - 1].long()
        expected = cond[given].double().sum(0)
        counts = torch.bincount(out[reached, k].long(), minlength=vocab)
        assert _z(counts, expected) < Z_MAX, f"position {k}"
    tau = _reference_chain(n, vocab, steps, seed, rng_seed=seed + 1000)
    got, want = accepted.double(), tau.double()
    se = math.hypot(float(got.std()), float(want.std())) / math.sqrt(n)
    assert abs(float(got.mean()) - float(want.mean())) < Z_MAX * se


@pytest.mark.parametrize("tp_size", VERIFY_TP)
def test_race_chain_follows_the_target_under_the_token_rule(tp_size):
    n, vocab, steps = 30000, 1024, 3
    table, out, accepted = _kernel_chain(n, vocab, steps, False, 83, tp_size=tp_size)
    cond = torch.softmax(table.float(), -1)
    prior = torch.full((n,), 3, dtype=torch.int64, device=DEV)
    for k in range(steps):
        reached = accepted >= k
        given = prior[reached] if k == 0 else out[reached, k - 1].long()
        expected = cond[given].double().sum(0)
        counts = torch.bincount(out[reached, k].long(), minlength=vocab)
        assert _z(counts, expected) < Z_MAX, f"position {k}"
