# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2025-2026 ATOM Project Contributors

"""Oracles and reference helpers for the lossless speculative-sampling tests.

Kept out of `atom/model_ops/spec_sampling/draft/dspark_markov_sample.py` and
its kernels' modules (`markov_logits_and_tile_stats`, `q_sample_device`)
so the shipped modules hold only
what serving runs. The reach (`MAX_GAP`) is imported from them rather than
restated, so a change there reaches the oracle too.

Not a test file (no ``test_`` prefix): it is imported, not collected. It
imports the kernel modules, so import it only below a test file's AITER / GPU
guards.
"""

from typing import NamedTuple

import torch
from philox_reference import exp_var_of_word, philox
from philox_reference import uniform_of_word as _unit
from sharded_logits import all2all_logits

from atom.model_ops.spec_sampling.draft import markov_sample_launch, markov_sample_plan
from atom.model_ops.spec_sampling.draft.dspark_markov_sample import (
    dspark_markov_sample,
)
from atom.model_ops.spec_sampling.draft.markov_logits_and_tile_stats import (
    MASKED_KEY,
)
from atom.model_ops.spec_sampling.draft.markov_sample_launch import (
    dspark_markov_sample_work,
)
from atom.model_ops.spec_sampling.draft.markov_sample_plan import sample_layout
from atom.model_ops.spec_sampling.draft.q_sample_device import MAX_GAP
from atom.model_ops.spec_sampling.sparse_q_store import SparseQStore
from atom.model_ops.spec_sampling.verify.chain_speculative_sampling_from_renorm import (
    ACCEPT_TEST_PURPOSE,
    RESIDUAL_SAMPLE_PURPOSE,
)
from atom.model_ops.spec_sampling.verify.layout import THREADS, TILE
from atom.model_ops.spec_sampling.verify.ratio_verify import (
    RatioVerifyInputs,
    ratio_verify,
    ratio_verify_scratch,
)
from atom.sampling_params import SAMPLER_EPS

#: The chain's Philox keys
#: (`chain_speculative_sampling_from_renorm.philox_uniform`): the step the
#: low word, the purpose the high.
ACCEPT_KEY = ACCEPT_TEST_PURPOSE << 32
RESIDUAL_KEY = RESIDUAL_SAMPLE_PURPOSE << 32


#: `poisoned_work`'s fill of each 16-bit half: as a float word 0x3F803F80,
#: finite, near 1.0.
POISON_HALF = 0x3F80


def markov_logits_reference(base, prev, w1, w2):
    """``base + W1[prev] @ W2^T`` in fp32: the logits
    `markov_logits_and_tile_stats` writes,
    to the rounding of its own K order."""
    return base.float() + w1[prev].float() @ w2.float().t()


def order_key16(x):
    """The top 16 bits of the monotone u32 order key of the fp32 ``x``
    (int64): the key the sampled op ranks ids by."""
    b = x.contiguous().view(torch.int32).to(torch.int64) & _U32
    return torch.where(b >= 1 << 31, ~b & _U32, b | 1 << 31) >> 16


def plane_logits(planes, num_tokens, vocab_size):
    """The fp32 logits ``[num_tokens, vocab_size]`` a `MarkovWork`'s planes
    hold (key and low half), -inf where the key is dead (`MASKED_KEY`: NaN,
    -inf)."""
    keys = planes[0, :num_tokens, :vocab_size].to(torch.int64) & 0xFFFF
    lows = planes[1, :num_tokens, :vocab_size].to(torch.int64) & 0xFFFF
    high = torch.where(keys >= 0x8000, keys ^ 0x8000, ~keys & 0xFFFF)
    bits = (high << 16) | lows
    bits = torch.where(bits >= 1 << 31, bits - (1 << 32), bits)
    logits = bits.to(torch.int32).view(torch.float32)
    return torch.where(keys <= MASKED_KEY, float("-inf"), logits)


class RowQ(NamedTuple):
    """A row's q as the sampled op stores it: ``ids`` ascending, ``probs``
    fp64 over them, ``sampled_id`` the id its noise samples. ``exact``: every
    key group's mass above it clears ``top_p Z`` by `_P_RTOL` (else the op's
    fp32 weights may keep or drop the edge group otherwise); ``sample_exact``:
    the sample clears its nearest alternative by as much."""

    ids: torch.Tensor
    probs: torch.Tensor
    sampled_id: int
    exact: bool
    sample_exact: bool


def _top_p_kept(keys, weights, logits, max_logit, temperature, top_p):
    """Which selected entries (``keys``, weights ``weights``) top-p keeps: a
    key group while the mass of the keys above it is below ``top_p Z``, Z
    over the whole row; and whether every group clears that bound."""
    if top_p >= 1.0:
        return torch.ones_like(keys, dtype=torch.bool), True
    live = logits > float("-inf")
    z = torch.exp(
        (logits[live] / temperature).double() - (max_logit / temperature).double()
    ).sum()
    bound = top_p * z
    groups, inverse = torch.unique(keys, return_inverse=True)
    mass = torch.zeros(groups.numel(), dtype=torch.float64, device=weights.device)
    mass.index_add_(0, inverse, weights)
    above = mass.flip(0).cumsum(0).flip(0) - mass
    exact = bool(((above - bound).abs() > _P_RTOL * bound).all())
    return (above < bound)[inverse], exact


def _q_sample_reference(ids, probs, noise):
    """The id the op samples from ``(ids, probs)`` with ``noise`` (seed, the
    row's counter base), and whether it clears its nearest alternative by
    `_P_RTOL`: the race at each id's counter (lowest id on a tie)."""
    seed, base = noise
    u = philox_uniform(seed, base + ids)
    key = probs / -u.double().log()
    top = key.topk(min(2, key.numel())).values
    clear = top.numel() < 2 or bool(top[0] - top[1] > _P_RTOL * top[0])
    return int(ids[key.argmax()]), clear


def markov_q_reference(l_row, temp, top_k, top_p, num_q_candidates, noise):
    """The `RowQ` the sampled op stores for one token's fp32 logits
    (`plane_logits`) at temperature ``temp`` (clamped, `greedy_at_eps`).

    The n = min(``num_q_candidates``, top-k, ids within `MAX_GAP` T of the
    max by key) largest keys (`order_key16`), equal keys lowest id first; each
    weight ``exp(l / T - M / T)`` from the full fp32 logit; top-p by key group
    (`_top_p_kept`); q the kept weights over their sum. A greedy token, or
    one whose max is not finite, is the delta on its lowest-id max."""
    logits = torch.where(torch.isnan(l_row), float("-inf"), l_row.float())
    m = logits.max()
    argmax = int((logits == m).nonzero()[0])
    # greedy as the op reads it: the fp32 temperature against fp32 SAMPLER_EPS
    t = torch.tensor(temp, dtype=torch.float32, device=logits.device)
    if bool(t <= SAMPLER_EPS) or not torch.isfinite(m):
        one = torch.ones(1, dtype=torch.float64, device=logits.device)
        return RowQ(
            torch.tensor([argmax], device=logits.device), one, argmax, True, True
        )
    reach = max(int(order_key16(m - torch.full_like(t, MAX_GAP) * t)), 1)
    keys = torch.where(logits > float("-inf"), order_key16(logits), 0)
    cap = num_q_candidates if top_k <= 0 else min(top_k, num_q_candidates)
    n = min(cap, int((keys >= reach).sum()))
    order = torch.sort(keys, descending=True, stable=True).indices[:n]
    w = torch.exp((logits[order] / t).double() - (m / t).double())
    kept, exact = _top_p_kept(keys[order], w, logits, m, t, top_p)
    ids, at = order[kept].sort()
    w = w[kept][at]
    probs = w / w.sum()
    sampled_id, sample_exact = _q_sample_reference(ids, probs, noise)
    return RowQ(ids, probs, sampled_id, exact, sample_exact)


def markov_q_reference_rows(
    logits, temps, top_k, top_p, num_q_candidates, seed, noise_offset
):
    """`markov_q_reference` of every token of one op call: ``temps`` clamped,
    ``top_k`` / ``top_p`` per token, the call's int seed and noise offset."""
    vocab_size = logits.shape[1]
    return [
        markov_q_reference(
            logits[r],
            float(temps[r]),
            int(top_k[r]),
            float(top_p[r]),
            num_q_candidates,
            (seed, noise_offset + r * vocab_size),
        )
        for r in range(logits.shape[0])
    ]


DEV = "cuda"

ANCHOR = 0

#: The Markov rank of the draft tables the verify tests sample from.
MARKOV_RANK = 128

# The store's num_q_candidates a test takes by default: a thread's one, two
# or four entries.
STORE_NUM_Q_CANDIDATES = tuple(THREADS * k for k in (1, 2, 4))


def tables(
    num_tokens,
    vocab_size,
    rank,
    seed=1201,
    logits=torch.bfloat16,
    weights=torch.bfloat16,
):
    """(base logits, previous ids, W1, W2): the base of dtype ``logits``, the
    tables of ``weights``."""
    torch.manual_seed(seed)
    return (
        torch.randn(num_tokens, vocab_size, dtype=logits, device=DEV),
        torch.randint(0, vocab_size, (num_tokens,), dtype=torch.int64, device=DEV),
        torch.randn(vocab_size, rank, dtype=weights, device=DEV) * 0.1,
        torch.randn(vocab_size, rank, dtype=weights, device=DEV) * 0.1,
    )


def draft_args(num_tokens, temperature=1.0, greedy=False, step=0):
    return (
        torch.full((num_tokens,), temperature, device=DEV),
        torch.full((num_tokens,), int(greedy), dtype=torch.int32, device=DEV),
        torch.tensor([step], dtype=torch.int32, device=DEV),
    )


def filters(num_tokens, top_k=0, top_p=1.0):
    return (
        torch.full((num_tokens,), top_k, dtype=torch.int32, device=DEV),
        torch.full((num_tokens,), top_p, device=DEV),
    )


def empty_store(num_draft_tokens, num_q_candidates):
    """A store every slot of which reads as "never written"."""
    store = SparseQStore.allocate(num_draft_tokens, num_q_candidates, DEV)
    for t in store:
        t.fill_(-7)
    return store


class _WorkOwner:
    """What the tests' sample peer buffers close with: kept for the process,
    as their uncached memory is (`atom.mono.runtime.uncached`)."""


_WORK_OWNER = _WorkOwner()
#: A process's works, one for each (num_tokens, vocab_size, TP degree, the
#: ``survivors`` form's rows): a work's sample peer buffer is never freed,
#: so a test reuses its key's.
_WORKS: dict = {}


def poisoned_work(
    num_tokens,
    vocab_size,
    markov_w1,
    markov_w2,
    logits_dtype,
    tp_size=1,
    group=None,
    tp_rank=0,
):
    """`dspark_markov_sample_work` over the Markov tables ``markov_w1`` /
    ``markov_w2`` and base logits of ``logits_dtype`` (this ``tp_rank`` of
    ``group``, the TP CPU group, at ``tp_size`` > 1), the ``survivors``
    form's hand-offs as the form a test holds the op to sizes them
    (`device_survivors_max_num_tokens`), with every hand-off buffer (the
    statistics' whole allocation) but the row
    counters (which start at zero) and the sample peer buffer's flags (tagged
    by launch) filled with `POISON_HALF` in each 16-bit half (a live key in
    a plane, a finite head no real logit has as a float): a launch reading
    what no launch of its own call wrote drafts wrong. The split staging
    entries' tags too: a poisoned word is no launch's tag (a token's count
    up from 1), so the sampler's poll waits past it for its launch's
    entry. Over a group, past
    every rank's fill: no rank pushes into a peer's buffer it fills."""
    num_survivor_tokens = markov_sample_launch.device_survivors_max_num_tokens(
        num_tokens,
        vocab_size,
        markov_w1,
        markov_w2,
        logits_dtype,
        tp_size,
        torch.device(DEV).index,
    )
    key = (num_tokens, vocab_size, tp_size, num_survivor_tokens)
    if key not in _WORKS:
        _WORKS[key] = dspark_markov_sample_work(
            _WORK_OWNER,
            num_tokens,
            vocab_size,
            markov_w1,
            markov_w2,
            logits_dtype,
            DEV,
            group,
            tp_rank,
            tp_size,
        )
    work = _WORKS[key]
    layout = sample_layout(work.staging.shape[0], work.planes.shape[-1], tp_size)
    sample_data = work.sample_bytes[layout.data_byte_offset :]
    survivors_buffers = (
        work.heads_and_floors,
        work.candidate_tiles,
        work.survivor_records,
    )
    # the statistics' whole allocation, its tail past the last token's
    # (`stats_tail_words`) too: what `block_stats` reads there it masks
    stats_allocation = work.stats.as_strided(
        (work.stats.untyped_storage().nbytes() // work.stats.element_size(),), (1,), 0
    )
    for t in (
        work.planes,
        work.run_max_keys,
        stats_allocation,
        *survivors_buffers,
        work.staging,
        sample_data,
    ):
        t.view(torch.int16).fill_(POISON_HALF)
    if group is not None:
        torch.cuda.synchronize()
        torch.distributed.barrier(group)
    return work


def greedy_at_eps(temps, greedy):
    """The temperatures `ModelRunner.prepare_sample` publishes: a greedy
    row's clamped to ``SAMPLER_EPS``."""
    return torch.where(greedy != 0, torch.full_like(temps, SAMPLER_EPS), temps)


def sample(
    base,
    prev,
    w1,
    w2,
    store,
    row_base,
    position,
    temps,
    greedy,
    seed,
    top_k=None,
    top_p=None,
    noise_offset=0,
    work=None,
):
    """One `dspark_markov_sample` call; ``(out, logits)``, ``logits`` the
    fp32 Markov logits its planes hold (`plane_logits`), None at a batch the
    ``survivors`` form may take, which writes the planes only in part (its
    first launch none) (`is_survivors_batch`; `planes_forms` holds the op
    to the forms that write them whole). Its work buffers are sized to
    ``base``'s tokens unless given. A ``greedy`` token drafts at
    ``SAMPLER_EPS``, the clamped temperature the op reads as greedy."""
    num_tokens, vocab_size = base.shape
    temps = greedy_at_eps(temps, greedy)
    if work is None:
        work = poisoned_work(num_tokens, vocab_size, w1, w2, base.dtype)
    if top_k is None:
        top_k, _ = filters(num_tokens)
    if top_p is None:
        _, top_p = filters(num_tokens)
    out = torch.empty(num_tokens, dtype=torch.int64, device=DEV)
    dspark_markov_sample(
        base,
        prev,
        w1,
        w2,
        out,
        *store,
        row_base,
        position,
        temps,
        top_k,
        top_p,
        seed,
        noise_offset,
        *work,
    )
    if markov_sample_plan.is_survivors_batch(num_tokens, w2.shape[1]):
        return out, None
    return out, plane_logits(work.planes, num_tokens, vocab_size)


def planes_forms(monkeypatch):
    """Hold `dspark_markov_sample` to the forms that write its planes, at
    any batch: no ``survivors`` form at any Markov rank
    (`is_survivors_batch`)."""
    monkeypatch.setattr(markov_sample_plan, "is_survivors_batch", lambda *_: False)


def survivors_form(monkeypatch):
    """Relax only the is_survivors_batch width threshold.

    survivors_batch_unsupported and survivor_buffers_unsupported still
    validate the kernel geometry, storage and hand-offs.
    """
    monkeypatch.setattr(markov_sample_plan, "is_survivors_batch", lambda *_: True)


def forms_taken(monkeypatch):
    """The forms `dspark_markov_sample`'s one-GPU calls take from here on,
    a call's each (`markov_sample_launch.one_gpu_sample_args`): what a test
    holding the op to a form checks its calls took."""
    taken = []
    one_gpu_sample_args = markov_sample_launch.one_gpu_sample_args

    def recorded(*args):
        form, launches = one_gpu_sample_args(*args)
        taken.append(form)
        return form, launches

    monkeypatch.setattr(markov_sample_launch, "one_gpu_sample_args", recorded)
    return taken


def stored(store, row):
    """``(ids, probs, xslot)`` of one store row, as written."""
    n, xslot = store.meta[row].tolist()
    return store.ids[row, :n], store.probs[row, :n], xslot


def assert_store_row_is_q(store, row, ref: RowQ, out_id, num_q_candidates):
    """The store contract for one written row, against its `RowQ`: exactly
    its set and sample wherever their decisions clear the reference's
    tolerance, its probabilities to fp32 rounding."""
    ids, probs, xslot = stored(store, row)
    n = ids.numel()
    assert 1 <= n <= num_q_candidates
    # Strictly ascending, as the `SparseQStore` contract says (the residual
    # race binary-searches each row).
    assert (ids[1:] > ids[:-1]).all(), "stored ids are not strictly ascending"
    assert ids[xslot].item() == out_id, "xslot does not name the emitted id"
    assert (probs > 0).all()
    assert abs(probs.double().sum().item() - 1.0) < 1e-5
    if not ref.exact:
        return
    assert torch.equal(ids.long(), ref.ids), "not the reference's set"
    torch.testing.assert_close(probs.double(), ref.probs, rtol=1e-5, atol=1e-9)
    if ref.sample_exact:
        assert out_id == ref.sampled_id, "not the reference's sample"


def verify_batch(
    drafts,
    num_spec_steps,
    logits,
    temperatures,
    row_base=None,
    scratch=None,
    bonus=None,
    dtype=torch.bfloat16,
):
    """`verify` arguments for requests of ``num_spec_steps`` drafts each
    whose draft token r's logits are ``logits[r]`` and drafts ``drafts[r]``,
    laid out as a step's logits are: request ``req_idx``'s draft tokens, then
    its bonus token, ``bonus[req_idx]`` or else a copy of its last draft
    token's logits. Logits of ``dtype`` (bf16, fp16 or fp32, as the LM head
    emits them); a ratio scratch sized to the batch unless one is given.
    ``row_base``: each request's first q row (``q_row_base``).
    Each request samples on a noise stream of its own (``noise_stream_ids``,
    its index): a step's uniforms are shared by every request on a stream
    (`chain_speculative_sampling_from_renorm.philox_uniform`), so copies of
    one request sample apart only on streams apart."""
    num_tokens = drafts.numel()
    batch_size = num_tokens // num_spec_steps
    vocab_size = logits.shape[1]
    drafted = logits.to(dtype).view(batch_size, num_spec_steps, vocab_size)
    bonus = drafted[:, -1] if bonus is None else bonus.to(dtype)
    step_logits = torch.cat((drafted, bonus.view(batch_size, 1, vocab_size)), 1)
    ids = torch.full(
        (batch_size, num_spec_steps + 1), ANCHOR, dtype=torch.int32, device=DEV
    )
    ids[:, 1:] = drafts.view(batch_size, num_spec_steps)
    request_starts = torch.arange(batch_size, device=DEV)[:, None] * (
        num_spec_steps + 1
    )
    return {
        "input_ids": ids.view(-1),
        "target_logits_indices": (
            request_starts + torch.arange(num_spec_steps, device=DEV)
        ).view(-1),
        "bonus_logits_indices": request_starts.view(-1) + num_spec_steps,
        "num_spec_steps": num_spec_steps,
        "cu_num_draft_tokens": torch.arange(
            num_spec_steps,
            num_tokens + 1,
            num_spec_steps,
            device=DEV,
            dtype=torch.int32,
        ),
        "step_logits": step_logits.view(-1, vocab_size),
        "temperatures": temperatures,
        # Flat ragged q unless told otherwise: request req_idx's q rows start
        # at req_idx * num_spec_steps.
        "q_row_base": (
            torch.arange(batch_size, device=DEV, dtype=torch.int32) * num_spec_steps
            if row_base is None
            else row_base
        ),
        "noise_stream_ids": torch.arange(batch_size, device=DEV, dtype=torch.int64),
        "ratio_scratch": (
            ratio_verify_scratch(batch_size, num_spec_steps, vocab_size, DEV)
            if scratch is None
            else scratch
        ),
    }


def verify(
    q,
    *,
    step=0,
    top_ks=None,
    top_ps=None,
    block=False,
    noise_stream_ids=None,
    num_vocab_shards=1,
    num_padded_tokens=3,
    synthetic=None,
    **args,
):
    """`ratio_verify` on `verify_batch` arguments: the verify of the store
    ``q`` at Philox ``step`` under these filters, by the block rule where
    ``block``, under forced acceptance where ``synthetic`` (each draft
    position's conditional rate, `RatioVerifyInputs.synthetic_rates`) is
    given; ``q`` None is a store no request reads (every row base -1);
    ``noise_stream_ids`` None puts every request on stream 0. The logits as the
    LM head lays them, ``num_vocab_shards`` vocab shards, the all2all's
    receive buffer ``num_padded_tokens`` tokens past the step's
    (`all2all_logits`). ``(output_token_ids, verify_outcome)``."""
    batch_size = args["cu_num_draft_tokens"].shape[0]
    if noise_stream_ids is None:
        noise_stream_ids = torch.zeros(batch_size, dtype=torch.int64, device=DEV)
    steps = args["num_spec_steps"]
    q_row_base = args["q_row_base"]
    if q is None:
        q = SparseQStore.allocate(batch_size * steps, STORE_NUM_Q_CANDIDATES[0], DEV)
        q_row_base = torch.full_like(q_row_base, -1)
    out = torch.empty((batch_size, steps + 1), dtype=torch.int32, device=DEV)
    verify_outcome = torch.empty((3, batch_size), dtype=torch.int32, device=DEV)
    logits = all2all_logits(args["step_logits"], num_vocab_shards, num_padded_tokens)
    ratio_verify(
        out,
        verify_outcome,
        args["cu_num_draft_tokens"],
        args["input_ids"],
        logits,
        RatioVerifyInputs(
            q_store=q,
            q_row_base=q_row_base,
            step=step,
            noise_stream_ids=noise_stream_ids,
            temperatures=args["temperatures"],
            top_ks=top_ks,
            top_ps=top_ps,
            scratch=args["ratio_scratch"],
            block=block,
            synthetic_rates=None if synthetic is None else tuple(synthetic),
        ),
        steps,
    )
    return out, verify_outcome


def sparse(vocab_size, support):
    """A distribution over ``vocab_size`` ids with ``support = {id: mass}``."""
    p = torch.zeros(vocab_size, device=DEV)
    for i, m in support.items():
        p[i] = m
    return p


def sample_ids(dist, n):
    return torch.multinomial(dist, n, replacement=True).to(torch.int32)


def draft_q(q, drafts=None, num_q_candidates=None):
    """The `SparseQStore` of dense q rows: each row's support, ascending, at
    its q, with xslot naming ``drafts[r]`` (slot 0 where that is not stored,
    or with no drafts). A 1-D ``q`` is one row, or every draft's row when
    ``drafts`` is given. ``num_q_candidates`` entries a row, by default the
    narrowest of `STORE_NUM_Q_CANDIDATES` that holds every row, the slots
    past a row's count unwritten."""
    rows = q.view(-1, q.shape[-1])
    vocab_size = rows.shape[1]
    present = rows > 0
    order = torch.where(present, torch.arange(vocab_size, device=DEV), vocab_size).sort(
        1
    )[0]
    n = present.sum(1)
    if num_q_candidates is None:
        num_q_candidates = next(w for w in STORE_NUM_Q_CANDIDATES if w >= int(n.max()))
    assert int(n.max()) <= num_q_candidates, "a row the store cannot hold"
    assert (
        num_q_candidates <= vocab_size
    ), "the verify reads stores no wider than the vocab"
    order = torch.cat(
        (order, order.new_full((rows.shape[0], num_q_candidates), vocab_size)), 1
    )
    ids = order[:, :num_q_candidates]
    kept = ids < vocab_size
    probs = torch.where(kept, rows.gather(1, ids.clamp(max=vocab_size - 1)), 0.0)
    ids = torch.where(kept, ids, -1)
    if q.ndim == 1 and drafts is not None:
        count = drafts.numel()
        ids, probs, n = ids.expand(count, -1), probs.expand(count, -1), n.expand(count)
    xslot = torch.zeros_like(n)
    if drafts is not None:
        hit = ids[: drafts.numel()] == drafts.view(-1, 1)
        xslot[: drafts.numel()] = hit.int().argmax(1)
    return SparseQStore(
        ids.to(torch.int32).contiguous(),
        probs.float().contiguous(),
        torch.stack((n, xslot), 1).to(torch.int32).contiguous(),
    )


# Supports spread over three vocab tiles, the last one ragged.

VOCAB_SIZE = 2 * TILE + 1000

P = {5: 0.5, TILE + 7: 0.3, VOCAB_SIZE - 1: 0.2}

Q = {5: 0.2, TILE + 7: 0.1, VOCAB_SIZE - 2: 0.7}


def tied_logits(num_tokens, vocab_size, low, high):
    """bf16 logits whose max is an exact tie between ids ``low < high``."""
    logits = torch.randn(num_tokens, vocab_size, device=DEV).to(torch.bfloat16)
    logits[:, low] = 30.0
    logits[:, high] = 30.0
    return logits


_U32 = 0xFFFFFFFF

# A decision of the verify is compared only where it clears its threshold by
# this much: the verify's p is fp32 (GPU exp2, 1/Z summed in its own order),
# the reference's fp64, so a decision closer than that may go either way.
# ``u * q < p`` carries it relative to p; a top-p cut, a sum of at most 1
# against top_p, absolutely; an inverse-CDF sample relative to the running mass
# its target is compared against.
_P_RTOL = 1e-5
_MASS_ATOL = 2**-20
_CUM_RTOL = 2**-20


def philox_uniform(seed: int, offsets: torch.Tensor):
    """``tl.rand(seed, offsets)``: the uniform of the first Philox word at
    ``offsets`` under ``seed``.

    Written from Triton's definition, not from ATOM's kernels: the counter is
    the offset's low and high words, the key the seed's. ``offsets`` are
    non-negative, so an int32 offset is the same counter as its int64
    value."""
    offsets = offsets.to(torch.int64)
    zero = torch.zeros_like(offsets)
    first, _, _, _ = philox(
        (offsets & _U32, offsets >> 32, zero, zero),
        (zero + (seed & _U32), zero + (seed >> 32)),
    )
    return _unit(first)


def philox_exponential(seed: int, offsets: torch.Tensor):
    """``race_sample.exp_var(tl.randint(seed, offsets))``: the exponential
    variable, in log2 units, of the same first Philox word `philox_uniform`
    reads (`exp_var_of_word`)."""
    offsets = offsets.to(torch.int64)
    zero = torch.zeros_like(offsets)
    first, _, _, _ = philox(
        (offsets & _U32, offsets >> 32, zero, zero),
        (zero + (seed & _U32), zero + (seed >> 32)),
    )
    return exp_var_of_word(first)


def raw_argmax(logits):
    """Each row's lowest id at its max, a NaN read as below every logit."""
    x = logits.float()
    return torch.where(x.isnan(), float("-inf"), x).argmax(-1)


def uniform53(
    key: int, positions: torch.Tensor, noise_stream_ids: torch.Tensor
) -> torch.Tensor:
    """The verify's fp64 uniform in [0, 1) at each of ``positions`` on its
    request's noise stream (``noise_stream_ids``, int64, broadcast against
    ``positions``) under Philox ``key``, written from Philox4x32-10 and not
    from ATOM's kernels: the counter is the position, 0, then the id's low
    and high words, the key ``key``'s low and high words; of the first two
    output words, the first's top 27 bits above the second's top 26, over
    2**53. ``positions`` are non-negative and below 2**32."""
    positions, ids = torch.broadcast_tensors(
        positions.to(torch.int64), noise_stream_ids.to(torch.int64)
    )
    zero = torch.zeros_like(positions)
    a, b, _, _ = philox(
        (positions, zero, ids & _U32, (ids >> 32) & _U32),
        (zero + (key & _U32), zero + (key >> 32)),
    )
    return ((a >> 5).double() * 2.0**26 + (b >> 6).double()) / 2.0**53


def logit_key(logits: torch.Tensor) -> torch.Tensor:
    """Each logit's order key, int32, as the verify's floor holds it: a bf16
    or fp16 logit's 16-bit key, ``0x8000`` plus its magnitude bits or less
    them where negative; an fp32 logit's 32-bit key, its magnitude bits,
    negated where negative. Keys order as the logits do, -0 keys as +0 and
    consecutive keys are consecutive values of the format."""
    if logits.dtype == torch.float32:
        bits = logits.contiguous().view(torch.int32)
        mag = bits & 0x7FFFFFFF
        return torch.where(bits < 0, -mag, mag)
    assert logits.dtype in (torch.bfloat16, torch.float16), logits.dtype
    bits = logits.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    mag = bits & 0x7FFF
    return torch.where((bits & 0x8000) != 0, 0x8000 - mag, 0x8000 + mag)


def per_row(values, count, dtype):
    """A filter or temperature per row: a tensor as given, one value
    repeated ``count`` times, or None."""
    if values is None or isinstance(values, torch.Tensor):
        return values
    return torch.full((count,), values, dtype=dtype, device=DEV)


class FilteredP(NamedTuple):
    """`Sampler`'s filtered p of each token's logits, in fp64
    (`filtered_p`)."""

    #: [num_tokens, vocab_size] bool: the ids p_f keeps, none on an unsound
    #: token.
    kept: torch.Tensor
    #: [num_tokens, vocab_size] fp64: p_f, 0 off ``kept``.
    p_f: torch.Tensor
    #: [num_tokens] bool: a tie group's mass above lies within `_MASS_ATOL`
    #: of the token's top_p, so the cut may fall on either side of it.
    near: torch.Tensor
    #: [num_tokens] fp64: the least distance of a tie group's mass above from
    #: the token's top_p, over the groups top-k keeps (inf with top-p off):
    #: ``near`` is this within `_MASS_ATOL`.
    margin: torch.Tensor
    #: [num_tokens] bool: the token has a p (no NaN, no +inf, not all -inf).
    sound: torch.Tensor
    #: [num_tokens] int64: the lowest id at the token's max, NaN passed over.
    argmax: torch.Tensor


def filtered_p(logits, temps, top_ks=None, top_ps=None) -> FilteredP:
    """`Sampler`'s p_f of each row of ``logits``, from its definition in
    fp64 and none of the verify's code.

    p = softmax(logits / T); id t survives iff fewer than top_k ids have a
    logit strictly above its own and their p sums to less than top_p, so a tie
    group survives or falls whole; p_f is p over the survivors, renormalized.
    ``temps`` and the filters are per row or one value; a top-k of 0 or below
    and a top-p of 1 or above are off, as is None. A row holding a NaN or a
    +inf, or nothing but -inf, has no p: it keeps nothing."""
    num_tokens, vocab_size = logits.shape
    x = logits.double()
    nan = x.isnan()
    sound = ~(nan.any(-1) | (x == float("inf")).any(-1))
    sound &= (x > float("-inf")).any(-1)
    ordered = torch.where(nan, float("-inf"), x)
    top = ordered.max(-1, keepdim=True).values
    argmax = (ordered == top).int().argmax(-1)
    x = torch.where(sound[:, None], x, 0.0)
    p, order, higher, mass = _masses_above(x, temps)
    k = torch.full((num_tokens,), vocab_size + 1, device=x.device)
    top_ks = per_row(top_ks, num_tokens, torch.int64)
    if top_ks is not None:
        k = torch.where(top_ks > 0, top_ks.long(), vocab_size + 1)
    top_p = torch.full((num_tokens,), 2.0, dtype=torch.float64, device=x.device)
    top_ps = per_row(top_ps, num_tokens, torch.float64)
    if top_ps is not None:
        top_p = torch.where(top_ps < 1, top_ps.double(), 2.0)
    keep = (higher < k[:, None]) & (mass < top_p[:, None]) & sound[:, None]
    gap = torch.where(
        (higher < k[:, None]) & (top_p[:, None] < 1),
        (mass - top_p[:, None]).abs(),
        float("inf"),
    )
    margin = gap.min(-1).values
    near = (margin <= _MASS_ATOL) & sound
    kept = torch.zeros_like(keep).scatter_(1, order, keep)
    p_f = torch.where(kept, p, 0.0)
    total = p_f.sum(-1, keepdim=True)
    p_f = p_f / torch.where(total > 0, total, 1.0)
    return FilteredP(kept, p_f, near, margin, sound, argmax)


def _masses_above(x, temps):
    """``(p, order, higher, mass)`` of fp64 rows ``x`` with no NaN or +inf:
    p = softmax(x / T), the ids by descending logit (stable), and at each of
    those slots the ids strictly above it (the slot its tie group starts at)
    and their p's sum."""
    num_tokens, vocab_size = x.shape
    temps = per_row(temps, num_tokens, torch.float64).double()
    p = torch.softmax(x / temps[:, None], -1)
    sorted_x, order = x.sort(dim=-1, descending=True, stable=True)
    starts = torch.ones_like(sorted_x, dtype=torch.bool)
    starts[:, 1:] = sorted_x[:, 1:] != sorted_x[:, :-1]
    slot = torch.arange(vocab_size, device=x.device).expand(num_tokens, vocab_size)
    higher = torch.where(starts, slot, 0).cummax(-1).values
    sorted_p = p.gather(1, order)
    mass = (sorted_p.cumsum(-1) - sorted_p).gather(1, higher)
    return p, order, higher, mass


def top_p_clear_of_groups(logits, temps, target, clear):
    """[num_tokens] fp64: each token's top-p nearest ``target`` that lies at least
    ``clear`` from every tie group's mass above (`filtered_p`'s ``margin``),
    so a ``clear`` past `_MASS_ATOL` decides the row's cut by construction:
    inside a gap of at least 2 * ``clear`` between two consecutive group
    masses (sorted: no other mass falls inside it). Rows of ``logits`` are
    sound."""
    _, _, _, mass = _masses_above(logits.double(), temps)
    low, high = mass[:, :-1] + clear, mass[:, 1:] - clear
    nearest = torch.minimum(torch.maximum(torch.full_like(low, target), low), high)
    miss = torch.where(low <= high, (nearest - target).abs(), float("inf"))
    return nearest.gather(1, miss.argmin(-1, keepdim=True)).squeeze(1)


def _inverse_cdf(mass, order, u, atol=0.0):
    """``(id, near)``: the id of ``order`` at which the running sum of
    ``mass`` in that order first exceeds ``u`` times the whole (past the end,
    the last id with mass), and whether that target lies within `_CUM_RTOL`
    of a running sum it was compared against, or within ``atol`` of it, so
    the verify's fp32 masses may sample the next id."""
    m = mass[order]
    cum = m.cumsum(0)
    target = u * float(cum[-1])
    at = int(
        torch.searchsorted(cum, torch.tensor([target], dtype=cum.dtype), right=True)
    )
    if at >= order.numel():
        at = int(torch.nonzero(m > 0)[-1])
    above = float(cum[at])
    below = float(cum[at - 1]) if at > 0 else 0.0
    near = target - below <= max(_CUM_RTOL * below, atol) or above - target <= max(
        _CUM_RTOL * above, atol
    )
    return int(order[at]), near


def _sample_reference(p_row, q_row, stored_ids, weight, u):
    """``(id, near)`` of the verify's one sample at a position: from
    relu(w p_f - q), the stored ids first (ascending), then every other id by
    id, q 0 off the stored ids; from p_f by id should that hold no mass."""
    vocab_size = p_row.numel()
    residual = weight * p_row
    order = torch.arange(vocab_size, device=p_row.device)
    if stored_ids.numel():
        stored_ids = stored_ids.sort().values
        residual = residual.clone()
        residual[stored_ids] = (residual[stored_ids] - q_row[stored_ids]).clamp(min=0)
        rest = torch.ones(vocab_size, dtype=torch.bool, device=p_row.device)
        rest[stored_ids] = False
        order = torch.cat((stored_ids, order[rest]))
    if not residual.sum() > 0:
        residual, order = p_row, torch.arange(vocab_size, device=p_row.device)
        weight = 1.0
    # The verify takes the residual off the stored ids as w (1 - p_f on
    # them) and each tile's as its mass less its stored ids' (fp32), so its
    # running sums carry an absolute error of a sum of at most 1 at w: where
    # nearly all of p_f is on the stored ids and w is small (a forced stop
    # deep in a block), that is no longer small against the residual.
    return _inverse_cdf(residual.cpu(), order.cpu(), u, _MASS_ATOL * weight)


#: How near its stopping probability h a block-rule coin may fall and still
#: be taken either way: h is a ratio of fp32 sums over the stored entries.
_H_RTOL = 1e-4


def _block_reference(q_x, p_x, p_f, q_dense, coins, cut_near, forced_stop=None):
    """``(tau, w_tau, near)`` of one request under the block rule (see
    `ratio_verify_reference`): position j's q(x_j), p_f(x_j), p_f, dense q,
    accept coin, and whether its cut is undecided; ``tau`` ``forced_stop``
    where given (forced acceptance), only ``w_tau`` the rule's."""
    weight, tau, weight_at_tau, near = 1.0, 0, 1.0, False
    n = len(q_x)
    if forced_stop is not None:
        for j in range(forced_stop):
            q, p = q_x[j], p_x[j]
            weight = min(weight * p / q, 1.0) if q > 0 else 0.0
            near = near or cut_near[j]
        return forced_stop, weight, near
    for j in range(n):
        q, p = q_x[j], p_x[j]
        weight = min(weight * p / q, 1.0) if q > 0 else 0.0
        h = weight
        if j + 1 < n:
            mass = float((weight * p_f[j + 1] - q_dense[j + 1]).clamp(min=0).sum())
            denom = mass + 1.0 - weight
            h = mass / denom if denom > 0 else 1.0
        u = coins[j]
        near = near or cut_near[j] or abs(u - h) <= _H_RTOL * max(h, 1e-30)
        if u <= h:
            tau, weight_at_tau = j + 1, weight
    return tau, weight_at_tau, near


class _StoredQ(NamedTuple):
    """A store densified: each row's q over the vocab, an entry that is not a
    probability 0, and the ids it holds."""

    dense: torch.Tensor  # [store rows, vocab_size] fp64
    ids: list  # per store row: its held ids, int64


def _stored_q(q, vocab_size) -> _StoredQ:
    n = q.meta[:, 0].clamp(0, q.ids.shape[1])
    held = torch.arange(q.ids.shape[1], device=q.ids.device) < n[:, None]
    probs = q.probs.double()
    probs = torch.where(held & (probs >= 0) & (probs <= 1), probs, 0.0)
    dense = torch.zeros(q.ids.shape[0], vocab_size, dtype=torch.float64, device=DEV)
    dense.scatter_add_(1, torch.where(held, q.ids.long(), 0).to(DEV), probs.to(DEV))
    ids = [row[:k].long().to(DEV) for row, k in zip(q.ids, n.tolist())]
    return _StoredQ(dense, ids)


def _sampled_request(pf, drafts, stored, q_base, coins, block, forced_stop=None):
    """``(stop, weight, near)`` of a sampled request's walk: position j's
    ``pf.p_f[j]`` and ``drafts[j]``, its q from ``stored`` at row ``q_base +
    j`` (0 throughout where ``q_base`` < 0); under forced acceptance it stops
    at ``forced_stop``, the block rule's weight there."""
    n = len(drafts)
    has_q = q_base >= 0
    q_dense = [
        stored.dense[q_base + j] if has_q else torch.zeros_like(pf.p_f[j])
        for j in range(n)
    ]
    q_x = [float(q_dense[j][x]) for j, x in enumerate(drafts)]
    p_x = [float(pf.p_f[j, x]) for j, x in enumerate(drafts)]
    cut_near = pf.near.tolist()
    if block and has_q:
        return _block_reference(q_x, p_x, pf.p_f, q_dense, coins, cut_near, forced_stop)
    if forced_stop is not None:
        return forced_stop, 1.0, any(cut_near[: forced_stop + 1])
    near = False
    for j in range(n):
        u_q = coins[j] * q_x[j]
        # A q of 0 rejects whatever the coin: no rounding can take it the
        # other way, even where p_f(x) is 0 too.
        on_edge = q_x[j] > 0 and abs(u_q - p_x[j]) <= _P_RTOL * p_x[j]
        near = near or cut_near[j] or on_edge
        if not (q_x[j] > 0 and u_q < p_x[j]):
            return j, 1.0, near
    return n, 1.0, near


def forced_stop_reference(coins, synthetic) -> int:
    """Where forced acceptance stops a request of ``len(coins)`` drafts: its
    first draft whose accept coin is not below its position's conditional
    rate (``synthetic``; a position past them keeps nothing)."""
    for j, u in enumerate(coins):
        if not (j < len(synthetic) and u < synthetic[j]):
            return j
    return len(coins)


def ratio_verify_reference(
    args,
    q,
    step,
    top_ks=None,
    top_ps=None,
    block=False,
    noise_stream_ids=None,
    synthetic=None,
):
    """The ratio verify of `verify_batch` ``args`` over the store ``q`` at
    Philox ``step``, under per-request filters (or None), in fp64 torch from
    the definition and none of the verify's code: ``(out, verify_outcome,
    undecided)``, ``undecided`` [batch_size] marking a request one of whose
    decisions lies within rounding of its threshold (`_P_RTOL`, `_MASS_ATOL`,
    `_H_RTOL`, `_CUM_RTOL`), which the verify may take either way.

    A request's positions are its draft tokens, then its bonus token, each
    with its p_f (`filtered_p`). q is the store densified (`_stored_q`), 0
    throughout for a request whose q row base is negative. Uniforms are
    `uniform53`, keyed by the purpose and the step, on the request's noise
    stream (its ``noise_stream_ids`` entry, 0 where None) at the position:
    the accept's at each draft position, the sample's at the position the
    request stops at.

    A greedy request accepts draft x iff it is its token's `filtered_p`
    argmax, and emits the argmax of the token it stops at. A sampled one
    accepts x iff ``q(x) > 0`` and ``u * q(x) < p_f(x)``; with ``block`` and
    q, by the block rule instead (Sun et al. 2024): ``w_i = min(w_{i-1}
    p_f(x_i) / q(x_i), 1)`` from ``w_0 = 1`` (0 once q(x_i) is 0), ``h_i =
    R_i / (R_i + 1 - w_i)`` with ``R_i`` the dense ``sum relu(w_i p_f - q)``
    of the next position (1 where that is 0 / 0), ``h = w`` at the last
    draft; it keeps the first ``tau = max{i : u_i <= h_i}`` drafts. At the
    position it stops at it emits `_sample_reference`'s sample from
    ``relu(w p_f - q)`` (q 0 past the drafts, so the bonus token's p_f), or
    that token's argmax where it has no p. Then the -1 tail and the verdict
    (accepted, rejected, anchor token + accepted).

    With ``synthetic`` (forced acceptance: each draft position's conditional
    rate) every request -- greedy, sampled, without q, block -- stops at its
    first draft whose accept coin is not below its position's rate
    (`forced_stop_reference`), and emits there what it would emit stopping
    there: a greedy request the argmax, a sampled one the sample from
    ``relu(w p_f - q)``, ``w`` the block rule's weight at that ``tau`` (1 by
    the token rule)."""
    logits = args["step_logits"]
    vocab_size = logits.shape[1]
    steps = args["num_spec_steps"]
    cu = args["cu_num_draft_tokens"].tolist()
    batch_size = len(cu)
    starts = [0] + cu[:-1]
    target_logits_indices = args["target_logits_indices"].tolist()
    bonus_logits_indices = args["bonus_logits_indices"].tolist()
    drafts = args["input_ids"][args["target_logits_indices"] + 1].tolist()
    # Compared in fp32, as the verify compares its fp32 temperatures.
    temps = args["temperatures"].float()
    greedy = (temps <= SAMPLER_EPS).tolist()
    if noise_stream_ids is None:
        noise_stream_ids = torch.zeros(batch_size, dtype=torch.int64)
    noise_stream_ids = noise_stream_ids.cpu()
    q_row_base = args["q_row_base"].tolist()

    positions, owner = [], []
    for req_idx in range(batch_size):
        positions += target_logits_indices[starts[req_idx] : cu[req_idx]] + [
            bonus_logits_indices[req_idx]
        ]
        owner += [req_idx] * (cu[req_idx] - starts[req_idx] + 1)
    owner = torch.tensor(owner, device=DEV)

    def at_positions(values, dtype):
        values = per_row(values, batch_size, dtype)
        return None if values is None else values[owner]

    pf = filtered_p(
        logits[torch.tensor(positions, device=DEV)],
        torch.where(temps > SAMPLER_EPS, temps, 1.0).double()[owner],
        at_positions(top_ks, torch.int64),
        at_positions(top_ps, torch.float64),
    )
    stored = _stored_q(q, vocab_size)

    out = torch.full((batch_size, steps + 1), -1, dtype=torch.int32)
    verify_outcome = torch.zeros((3, batch_size), dtype=torch.int32)
    undecided = torch.zeros(batch_size, dtype=torch.bool)
    first = 0
    for req_idx in range(batch_size):
        n = cu[req_idx] - starts[req_idx]
        mine = FilteredP(*(t[first : first + n + 1] for t in pf))
        first += n + 1
        x = drafts[starts[req_idx] : cu[req_idx]]
        argmax = mine.argmax.tolist()
        noise_stream_id = noise_stream_ids[req_idx]
        weight, near = 1.0, False
        coins = uniform53(ACCEPT_KEY | step, torch.arange(n), noise_stream_id).tolist()
        forced_stop = None
        if synthetic is not None:
            forced_stop = forced_stop_reference(coins, synthetic)
        if greedy[req_idx]:
            stop = next((j for j in range(n) if x[j] != argmax[j]), n)
            if forced_stop is not None:
                stop = forced_stop
            token = argmax[stop]
        else:
            stop, weight, near = _sampled_request(
                mine, x, stored, q_row_base[req_idx], coins, block, forced_stop
            )
            token = argmax[stop]
            if mine.sound[stop]:
                q_at = q_row_base[req_idx] + stop
                has_q = stop < n and q_row_base[req_idx] >= 0
                u = float(
                    uniform53(RESIDUAL_KEY | step, torch.tensor(stop), noise_stream_id)
                )
                token, sample_near = _sample_reference(
                    mine.p_f[stop],
                    stored.dense[q_at] if has_q else torch.zeros_like(mine.p_f[stop]),
                    stored.ids[q_at] if has_q else torch.empty(0, dtype=torch.int64),
                    weight,
                    u,
                )
                near = near or sample_near or bool(mine.near[stop])
        out[req_idx, :stop] = torch.tensor(x[:stop], dtype=torch.int32)
        out[req_idx, stop] = token
        undecided[req_idx] = near
        anchor = bonus_logits_indices[req_idx] - n
        verify_outcome[:, req_idx] = torch.tensor([stop, steps - stop, anchor + stop])
    return out.to(DEV), verify_outcome.to(DEV), undecided.to(DEV)


def top_of(logits, k):
    """softmax over each row's k largest logits, 0 elsewhere."""
    kept = logits.topk(k, dim=-1)
    q = torch.zeros_like(logits)
    return q.scatter_(-1, kept.indices, torch.softmax(kept.values, -1))


class RenormedRows(NamedTuple):
    """The verify's renorm of each token's logits (`renormed_rows`)."""

    #: [num_tokens, vocab_size] bool: the ids at or above the token's floor
    #: key, none where 1 / Z_f is 0.
    kept: torch.Tensor
    #: [num_tokens, vocab_size] fp64: ``exp((logit - row_max) / T) / Z_f``
    #: over ``kept``.
    p_f: torch.Tensor
    row_max: torch.Tensor  # [num_tokens] fp32: raw max
    inv: torch.Tensor  # [num_tokens] fp32: 1 / Z_f, 0 on an unsound token
    floor: torch.Tensor  # [num_tokens] int32: the lowest key p_f keeps
    argmax: torch.Tensor  # [num_tokens] int32: the max's lowest id


def renormed_rows(logits, temps, top_ks=None, top_ps=None, num_draft_tokens=None):
    """What the ratio verify's renorm leaves each token of ``logits`` (bf16,
    fp16 or fp32)
    (`RenormedProbs`), read from its scratch after a whole `ratio_verify` of
    them: the tokens request by request, ``num_draft_tokens[req_idx]`` draft
    tokens and then the bonus token of request ``req_idx``, the temperatures
    and filters per request or one value. No request has q. Without
    ``num_draft_tokens`` each token is a request's one draft token, its bonus
    token a copy of it, and the draft tokens' renorm is returned."""
    if num_draft_tokens is None:
        both = renormed_rows(
            logits.repeat_interleave(2, 0),
            temps,
            top_ks,
            top_ps,
            torch.ones(logits.shape[0], dtype=torch.int64),
        )
        return RenormedRows(*(t[::2] for t in both))
    num_tokens, vocab_size = logits.shape
    num_draft_tokens = num_draft_tokens.to(torch.int64).cpu()
    batch_size = num_draft_tokens.numel()
    assert int(num_draft_tokens.sum()) + batch_size == num_tokens
    steps = int(num_draft_tokens.max())
    slots_per_req = steps + 1
    owner = torch.arange(batch_size).repeat_interleave(num_draft_tokens + 1)
    first = (num_draft_tokens + 1).cumsum(0) - (num_draft_tokens + 1)
    position = torch.arange(num_tokens) - first[owner]
    temps = per_row(temps, batch_size, torch.float32).float().contiguous()
    scratch = ratio_verify_scratch(batch_size, steps, vocab_size, DEV)
    store = SparseQStore.allocate(
        max(steps * batch_size, 1), STORE_NUM_Q_CANDIDATES[0], DEV
    )
    ratio_verify(
        torch.empty((batch_size, slots_per_req), dtype=torch.int32, device=DEV),
        torch.empty((3, batch_size), dtype=torch.int32, device=DEV),
        num_draft_tokens.cumsum(0).to(device=DEV, dtype=torch.int32),
        torch.zeros(num_tokens + 1, dtype=torch.int32, device=DEV),
        all2all_logits(logits, 1),
        RatioVerifyInputs(
            q_store=store,
            q_row_base=torch.full((batch_size,), -1, dtype=torch.int32, device=DEV),
            step=0,
            noise_stream_ids=torch.zeros(batch_size, dtype=torch.int64, device=DEV),
            temperatures=temps,
            top_ks=top_ks,
            top_ps=top_ps,
            scratch=scratch,
        ),
        steps,
    )
    renorm = scratch.work.renorm
    slot = (owner * slots_per_req + position).to(DEV)
    m, inv, floor, argmax = (t[slot] for t in renorm[:4])
    kept = (logit_key(logits) >= floor[:, None]) & (inv > 0)[:, None]
    x = logits.double()
    scale = temps[owner.to(DEV)].double()[:, None]
    p = torch.exp((x - m.double()[:, None]) / scale) * inv.double()[:, None]
    p_f = torch.where(kept, p, 0.0)
    return RenormedRows(kept, p_f, m, inv, floor, argmax)


def sampler_kept(logits, temps, top_ks=None, top_ps=None):
    """The ids `Sampler`'s aiter kernels may sample, and its filtered p: fewer
    than top_k ids strictly above, whose p sums to less than top_p, both over
    the unfiltered p `Sampler` computes (`_topk_topp_sample`). Per-row tensors
    or None; -1 and 1.0 are off. Sums in double, so a row whose cut is within
    rounding of its top_p is no check of the mass rule."""
    num_tokens, vocab_size = logits.shape
    probs = (logits / temps[:, None]).softmax(dim=-1, dtype=torch.float32)
    sorted_p, order = probs.sort(-1, descending=True)
    starts = torch.ones_like(sorted_p, dtype=torch.bool)
    starts[:, 1:] = sorted_p[:, 1:] != sorted_p[:, :-1]
    slot = torch.arange(vocab_size, device=DEV).expand(num_tokens, vocab_size)
    # Ids strictly above each id: the slot its tie group starts at.
    higher = torch.where(starts, slot, 0).cummax(-1).values
    mass = (sorted_p.double().cumsum(-1) - sorted_p.double()).gather(1, higher)
    k = (
        vocab_size + 1
        if top_ks is None
        else torch.where(top_ks > 0, top_ks, vocab_size + 1)
    )
    p = 2.0 if top_ps is None else torch.where(top_ps < 1, top_ps.double(), 2.0)
    k = torch.as_tensor(k, device=DEV).view(-1, 1)
    p = torch.as_tensor(p, device=DEV).view(-1, 1)
    keep = torch.zeros_like(starts).scatter_(1, order, (higher < k) & (mass < p))
    p_f = torch.where(keep, probs.double(), 0.0)
    return keep, (p_f / p_f.sum(-1, keepdim=True)).float()


def tied_rows(num_tokens, vocab_size, seed, dtype=torch.bfloat16):
    """Logits, every other token's on a half-integer grid (ties everywhere,
    so every cut lands in a tie group), none near 0 (where `Sampler`'s fp32 p
    could round two distinct logits onto one value)."""
    torch.manual_seed(seed)
    logits = torch.randn(num_tokens, vocab_size, device=DEV) * 2
    logits[::2] = (logits[::2] * 2).round() / 2
    logits = torch.where(logits.abs() < 0.05, 0.05, logits)
    return logits.to(dtype)


def assert_samples_are(samples, kept, p_f):
    """Samples from one row follow p_f, both ways: none lands outside the kept
    set, every kept id worth 20 samples turns up (a set missing a tie group
    would not), and each at its rate."""
    n = samples.numel()
    assert kept[samples].all(), "Sampler sampled an id the verify filters out"
    freq = torch.bincount(samples, minlength=kept.numel()).float() / n
    assert (freq[p_f * n > 20] > 0).all(), "a kept id Sampler never samples"
    torch.testing.assert_close(freq, p_f, rtol=0, atol=0.01)


def first_token_law(target, temps, top_ks, top_ps, num_q_candidates=1024, step=41):
    """Draft with each token's own filters (the draft spells "off" 0 and 1.0),
    verify against the target's filtered p; ``(first token, accepted)``."""
    n = temps.numel()
    vocab_size = target.shape[-1]
    _, prev, w1, w2 = tables(1, vocab_size, MARKOV_RANK, seed=137)
    base = (target.float() + torch.randn(vocab_size, device=DEV)).to(torch.bfloat16)
    greedy = (temps <= SAMPLER_EPS).to(torch.int32)
    store = empty_store(n, num_q_candidates)
    drafts, _ = sample(
        base.expand(n, -1).contiguous(),
        prev.expand(n).contiguous(),
        w1,
        w2,
        store,
        torch.arange(n, dtype=torch.int32, device=DEV),
        0,
        temps,
        greedy,
        torch.tensor([step], dtype=torch.int32, device=DEV),
        top_k=top_ks.clamp(min=0),
        top_p=top_ps,
    )
    out, (accepted, _, _) = verify(
        **verify_batch(drafts.to(torch.int32), 1, target.expand(n, -1), temps),
        q=store,
        step=step,
        top_ks=top_ks,
        top_ps=top_ps,
    )
    return out[:, 0].long(), accepted
