# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The ``survivors`` form of `dspark_markov_sample` (`markov_candidate_tiles`,
`markov_survivors`, `survivor_select_and_sample`) against the forms that
write the planes (`planes_forms`, `survivors_form` holding the op to each):
the same tokens store and draft the same bits -- the same keys selected, cut
and sampled at the same weights -- while the survivors form leaves the
planes unwritten but for the lane runs holding survivors a tile's record
does not hold. The oracle checks of the planes forms
(`test_dspark_markov_sample`) carry over through those bits; the rows cut
in each case (`tests.test_markov_cut_rule`) are checked against the oracle
here. A batch whose CTA does not walk its tokens on shared rows
(`markov_survivors.shares_rows`) is refused the form
(`survivors_batch_unsupported`).
"""

import pytest
import torch
from spec_lossless_reference import (
    DEV,
    MARKOV_RANK,
    POISON_HALF,
    draft_args,
    empty_store,
    forms_taken,
    order_key16,
    plane_logits,
    planes_forms,
    poisoned_work,
    survivors_form,
)

from atom.model_ops.spec_sampling.draft import markov_sample_launch as sample_launch
from atom.model_ops.spec_sampling.draft.dspark_markov_sample import (
    dspark_markov_sample,
)
from atom.model_ops.spec_sampling.draft.markov_logits_and_tile_stats import (
    PREVIOUS_ID_BUFFER_BYTES,
    plane_ids,
)
from atom.model_ops.spec_sampling.draft.markov_survivors import (
    SURVIVORS_ARCHS,
    survivors_batch_unsupported,
)
from atom.model_ops.spec_sampling.draft.markov_tile_gemv import tile_ids
from atom.model_ops.spec_sampling.draft.unit_plan import BLOCK_IDS
from atom.model_ops.spec_sampling.targets import IMPLEMENTED_ARCHS
from gpu.test_dspark_markov_sample import (
    FORMATS,
    VOCAB_SIZE,
    _assert_tokens,
    _flagged_batch,
    _strided,
)
from tests.test_markov_cut_rule import (
    FAR_FLOOR_TOP_P,
    OUT_OF_REACH_TOP_K,
    OVERFLOW_TOP_K,
    REACH_DIGIT_TOP_K,
    SURVIVOR_TOP_K,
    far_floor_rows,
    out_of_reach_rows,
    overflow_rows,
    reach_digit_rows,
    survivor_floor,
    survivor_rows,
    survivors_past_records,
)

pytestmark = pytest.mark.arch(*SURVIVORS_ARCHS)

#: The real vocab, a wider one (more tiles a thread of
#: `survivor_select_and_sample`), and one whose last tile is partial, its
#: rows still 16-byte aligned (`markov_survivors.base_rows_aligned`).
VOCAB_SIZES = {"real": VOCAB_SIZE, "wide": 163840, "partial": 3 * BLOCK_IDS - 24}
#: A flagged batch's tokens: past two of `markov_survivors`' blocks
#: (`BLOCK_TOKENS`), each buffer taking a block's rows, the last one partial.
NUM_TOKENS = 300
#: The deployed Markov ranks whose blocks a CTA's LDS holds
#: (`markov_survivors.shares_rows`).
SHARED_ROWS_MARKOV_RANKS = (MARKOV_RANK, 256)
#: Batches the form refuses, (vocab, Markov rank, format, tokens, the
#: tables' row pad): a rank whose blocks a CTA's LDS does not hold, at
#: every vocab; fp32 base logits at rank 256 (their base stages past it);
#: rows off the contiguous layout; one token of the partial vocab (a CTA
#: of fewer waves than a block's token copies, `cta_grid`).
REFUSED_BATCHES = [
    (vocab_name, 512, "bf16", NUM_TOKENS, 0) for vocab_name in VOCAB_SIZES
] + [
    ("real", 256, "f32_bf16", NUM_TOKENS, 0),
    ("real", MARKOV_RANK, "bf16", NUM_TOKENS, 2),
    ("partial", MARKOV_RANK, "bf16", 1, 0),
]


def _with_non_finite_ids(base):
    """``base`` with a token all NaN, one all -inf, one with two +inf ids
    (tied at the max), and tokens with NaN and -inf columns."""
    vocab_size = base.shape[1]
    base[7] = float("nan")
    base[8] = float("-inf")
    base[9, [5, vocab_size - 3]] = float("inf")
    base[10:40, ::97] = float("nan")
    base[40:70, 3::89] = float("-inf")
    return base


def _call(
    markov_inputs,
    token_filters,
    q_row_base,
    seed,
    num_q_candidates,
    position=0,
    noise_offset=0,
    work_num_tokens=None,
    output=None,
):
    """One `dspark_markov_sample` call from a poisoned work
    (`poisoned_work`, sized to ``work_num_tokens`` tokens if given): its
    (out, store) and the planes it left."""
    base, _, markov_w1, markov_w2 = markov_inputs
    num_tokens, vocab_size = base.shape
    temperatures, top_k, top_p = token_filters
    work = poisoned_work(
        work_num_tokens or num_tokens, vocab_size, markov_w1, markov_w2, base.dtype
    )
    store = empty_store(num_tokens + position, num_q_candidates)
    out = (
        output
        if output is not None
        else torch.empty(num_tokens, dtype=torch.int64, device=DEV)
    )
    dspark_markov_sample(
        *markov_inputs,
        out,
        *store,
        q_row_base,
        position,
        temperatures,
        top_k,
        top_p,
        seed,
        noise_offset,
        *work,
    )
    return out, store, work.planes.clone()


def _in_both_forms(monkeypatch, *call_args):
    """``call_args`` (`_call`'s arguments) in the forms that write the
    planes, then in the survivors form: each run's (out, store, planes)."""
    runs = []
    for hold_form in (planes_forms, survivors_form):
        hold_form(monkeypatch)
        runs.append(_call(*call_args))
    return runs


def _assert_forms_agree(runs):
    """The two forms' runs (`_in_both_forms`) draft and store the same bits,
    and the survivors form ran: it left other planes."""
    (out, store, planes), (survivors_out, survivors_store, survivors_planes) = runs
    assert torch.equal(out, survivors_out)
    for tensor, survivors_tensor in zip(store, survivors_store):
        assert torch.equal(tensor, survivors_tensor)
    assert not torch.equal(planes, survivors_planes), "the survivors form never ran"


def test_survivors_share_packed_previous_ids_with_statistics(monkeypatch):
    num_tokens = 2048
    (base, prev_ids, w1, w2), filters, rows, seed = _flagged_batch(
        num_tokens, VOCAB_SIZE, 43, markov_rank=256
    )
    prev_ids = prev_ids.to(torch.int32)
    wrap_token = num_tokens // 2
    prev_ids[0], prev_ids[wrap_token] = 0, 1
    rows[wrap_token] = wrap_token
    stride = PREVIOUS_ID_BUFFER_BYTES // (wrap_token * prev_ids.element_size())
    storage = torch.empty(
        (num_tokens - 1) * stride + 1, dtype=prev_ids.dtype, device=base.device
    )
    strided_ids = storage[::stride]
    strided_ids.copy_(prev_ids)
    taken = forms_taken(monkeypatch)

    ref_drafts, ref_store, _ = _call((base, prev_ids, w1, w2), filters, rows, seed, 48)
    drafts, store, _ = _call((base, strided_ids, w1, w2), filters, rows, seed, 48)

    assert taken == ["survivors", "survivors"]
    assert torch.equal(drafts, ref_drafts)
    for actual, expected in zip(store, ref_store):
        assert torch.equal(actual, expected)


@pytest.mark.parametrize(
    "vocab_name, markov_rank, format_name",
    [("real", MARKOV_RANK, format_name) for format_name in FORMATS]
    + [
        (vocab_name, markov_rank, "bf16")
        for vocab_name in VOCAB_SIZES
        for markov_rank in SHARED_ROWS_MARKOV_RANKS
        if (vocab_name, markov_rank) != ("real", MARKOV_RANK)
    ],
)
def test_the_survivors_form_stores_and_drafts_the_planes_forms_bits(
    monkeypatch, vocab_name, markov_rank, format_name
):
    """A flagged batch -- greedy, top-k and top-p tokens and tokens without a
    store row, tokens all NaN, all -inf, tied at +inf and with NaN and -inf
    columns -- at a narrow store and the widest, at a nonzero position and
    noise offset: the survivors form drafts and stores the planes forms'
    bits, in every format and at every deployed rank it takes."""
    vocab_size, position = VOCAB_SIZES[vocab_name], 1
    (base, *markov_tables), token_filters, q_row_base, seed = _flagged_batch(
        NUM_TOKENS, vocab_size, 43, markov_rank, format_name
    )
    markov_inputs = (_with_non_finite_ids(base), *markov_tables)
    for num_q_candidates in (48, 1024):
        runs = _in_both_forms(
            monkeypatch,
            markov_inputs,
            token_filters,
            q_row_base,
            seed,
            num_q_candidates,
            position,
            position * NUM_TOKENS * vocab_size,
        )
        _assert_forms_agree(runs)


@pytest.mark.parametrize(
    "vocab_name, markov_rank, format_name, num_tokens, row_pad", REFUSED_BATCHES
)
@pytest.mark.arch(*IMPLEMENTED_ARCHS)
def test_a_batch_whose_cta_shares_no_rows_is_refused_the_survivors_form(
    monkeypatch, vocab_name, markov_rank, format_name, num_tokens, row_pad
):
    """A batch whose CTA does not walk its tokens on shared rows
    (`REFUSED_BATCHES`) is refused the survivors form
    (`survivors_batch_unsupported`, `shares_rows`), its hand-offs sized as the form
    held here allocates them: the op takes a form that writes the planes."""
    survivors_form(monkeypatch)
    vocab_size = VOCAB_SIZES[vocab_name]
    (base, prev, w1, w2), filters, q_row_base, seed = _flagged_batch(
        num_tokens, vocab_size, 43, markov_rank, format_name
    )
    w1, w2 = _strided(w1, row_pad), _strided(w2, row_pad)
    reason = survivors_batch_unsupported(
        num_tokens,
        vocab_size,
        w1,
        w2,
        base.dtype,
        sample_launch.compute_units(base.device.index),
    )
    assert reason is not None and "does not share rows" in reason, reason
    taken = forms_taken(monkeypatch)
    _call((base, prev, w1, w2), filters, q_row_base, seed, 48)
    assert taken in (["split"], ["fused"])


def _zero_tables(base):
    """``base``'s Markov inputs with zero tables: the logits are ``base``."""
    num_tokens, vocab_size = base.shape
    prev_ids = torch.zeros(num_tokens, dtype=torch.int64, device=DEV)
    zero_table = torch.zeros(vocab_size, MARKOV_RANK, dtype=torch.bfloat16, device=DEV)
    return base, prev_ids, zero_table, zero_table


def _rows_in_both_forms(monkeypatch, rows, top_ks, top_ps, step):
    """The tokens of ``rows`` (their logits of `VOCAB_SIZE` ids,
    `_zero_tables`) at temperature 1, top-k ``top_ks`` (0: the store's
    width; None: 0 each) and top-p ``top_ps`` (None: 1 each), the draft step
    ``step``, at the widest store, in either form, which agree
    (`_assert_forms_agree`) -> (`_call`'s arguments, the runs)."""
    base = rows(VOCAB_SIZE).to(DEV).contiguous()
    num_tokens = base.shape[0]
    temperatures, _, seed = draft_args(num_tokens, step=step)
    top_k = torch.tensor(top_ks or (0,) * num_tokens, dtype=torch.int32, device=DEV)
    top_p = torch.tensor(top_ps or (1.0,) * num_tokens, device=DEV)
    q_row_base = torch.arange(num_tokens, dtype=torch.int32, device=DEV)
    call_args = (
        _zero_tables(base),
        (temperatures, top_k, top_p),
        q_row_base,
        seed,
        1024,
    )
    runs = _in_both_forms(monkeypatch, *call_args)
    _assert_forms_agree(runs)
    return call_args, runs


@pytest.mark.parametrize(
    "rows, top_ks, top_ps, step",
    [
        (survivor_rows, SURVIVOR_TOP_K, None, 29),
        (out_of_reach_rows, OUT_OF_REACH_TOP_K, None, 41),
        (reach_digit_rows, REACH_DIGIT_TOP_K, None, 31),
        (far_floor_rows, None, FAR_FLOOR_TOP_P, 31),
    ],
    ids=["survivor", "out_of_reach", "reach_digit", "far_floor"],
)
def test_rows_cut_in_every_case_store_the_oracles_q_in_either_form(
    monkeypatch, rows, top_ks, top_ps, step
):
    """The rows landing the floor in each case (`survivor_rows`: the top-k-th
    largest key, the reach digit's last key, the reach, and a row whose
    survivors run past what the selection holds, `MAX_NUM_SURVIVORS`), rows
    with tiles out of reach in the reach digit and below it, which
    `markov_candidate_tiles` counts (`out_of_reach_rows`), rows whose cut
    lies in their reach digit (`reach_digit_rows`) and whose top-p floor lies
    past the offset pass's last bin (`far_floor_rows`): the oracle's q and
    sample, the same bits in either form."""
    call_args, runs = _rows_in_both_forms(monkeypatch, rows, top_ks, top_ps, step)
    _, (temperatures, *token_filters), q_row_base, seed, num_q_candidates = call_args
    out, store, planes = runs[0]
    _assert_tokens(
        store,
        q_row_base,
        0,
        out,
        plane_logits(planes, out.shape[0], VOCAB_SIZE),
        temperatures,
        token_filters,
        num_q_candidates,
        seed,
    )


def _lane_runs(ids):
    """Every id of the lanes holding ``ids`` of a token's tiles (each lane
    group's 8 ids of each half of a tile, `tile_ids_of_lane`): the ids a
    lane holding a survivor past its tile's record stores."""
    ids = torch.as_tensor(ids, dtype=torch.int64)
    half = tile_ids() // 2
    first_ids = ids - ids % tile_ids() + ids % half // 8 * 8
    run_first_ids = torch.stack((first_ids, first_ids + half))
    return (run_first_ids[..., None] + torch.arange(8)).flatten().unique()


def _planes_past_records(base, top_k, num_q_candidates):
    """The planes' ids the survivors form writes for the tokens of ``base``
    (at temperature 1): the lane runs (`_lane_runs`) of each token's
    survivors past their tile's record (`survivors_past_records`). -> bool
    ``(num_tokens, plane ids)``."""
    logits = base.float()
    keys = order_key16(logits).cpu().numpy()
    want = torch.zeros(base.shape[0], plane_ids(base.shape[1]), dtype=torch.bool)
    for token_idx, (row, k) in enumerate(zip(logits.cpu().numpy(), top_k)):
        cap = k if k > 0 else num_q_candidates
        _, floor = survivor_floor(keys[token_idx], row, 1.0, cap, tile_ids())
        past = survivors_past_records(keys[token_idx], floor, tile_ids())
        want[token_idx, _lane_runs(past)] = True
    return want.to(DEV)


def test_the_survivors_form_writes_the_lane_runs_of_survivors_past_a_record(
    monkeypatch,
):
    """Rows whose candidate tiles hold survivors past their records
    (`overflow_rows`): the survivors form drafts and stores the planes forms'
    bits, and of the planes writes exactly the lane runs holding those
    survivors, each id the planes forms' key and low."""
    (markov_inputs, _, q_row_base, _, num_q_candidates), runs = _rows_in_both_forms(
        monkeypatch, overflow_rows, OVERFLOW_TOP_K, None, 37
    )
    planes, survivors_planes = (run[2][:, : q_row_base.shape[0]] for run in runs)
    written = (survivors_planes != POISON_HALF).any(dim=0)
    want = _planes_past_records(markov_inputs[0], OVERFLOW_TOP_K, num_q_candidates)
    assert want.any(), "no tile holds survivors past its record"
    assert torch.equal(written, want), (int(written.sum()), int(want.sum()))
    assert torch.equal(survivors_planes[:, written], planes[:, written])


def test_a_token_stores_and_drafts_alike_in_any_survivors_batch(monkeypatch):
    """A token's head, floor, survivors and sample are its own: the leading
    tokens of a 512-token batch in the survivors form store and draft the
    bits they do in narrower ones, every batch from one work sized to the
    widest, across the survivors' blocks and groups, every batch in the
    survivors form (`forms_taken`)."""
    survivors_form(monkeypatch)
    taken = forms_taken(monkeypatch)
    widths = (512, NUM_TOKENS, 17, 1)
    (base, prev_ids, w1, w2), token_filters, q_row_base, seed = _flagged_batch(
        widths[0], VOCAB_SIZE, 47
    )
    base = _with_non_finite_ids(base)
    results = []
    for num_tokens in widths:
        out, store, _ = _call(
            (base[:num_tokens], prev_ids[:num_tokens], w1, w2),
            tuple(column[:num_tokens] for column in token_filters),
            q_row_base[:num_tokens],
            seed,
            1024,
            work_num_tokens=widths[0],
        )
        results.append((out, store))
    assert taken == ["survivors"] * len(widths), taken
    (widest_out, widest_store), *narrower = results
    for out, store in narrower:
        num_tokens = out.shape[0]
        assert torch.equal(out, widest_out[:num_tokens]), num_tokens
        for tensor, widest_tensor in zip(store, widest_store):
            assert torch.equal(tensor, widest_tensor[:num_tokens]), num_tokens


def test_serving_column_views_match_contiguous_planes(monkeypatch):
    num_tokens, position, steps = NUM_TOKENS, 2, 5
    inputs, filters, q_row_base, seed = _flagged_batch(
        num_tokens, VOCAB_SIZE, 43, 256, "bf16"
    )
    base, prev, w1, w2 = inputs
    logits = base.new_full((num_tokens, steps, VOCAB_SIZE), float("nan"))
    logits[:, position].copy_(base)
    ids = torch.full((num_tokens, steps + 1), -9, device=DEV, dtype=torch.int32)
    ids[:, position].copy_(prev)
    before = ids.clone()
    args = (filters, q_row_base, seed, 48, position, position * num_tokens * VOCAB_SIZE)
    taken = forms_taken(monkeypatch)
    planes_forms(monkeypatch)
    expected = _call(inputs, *args)
    survivors_form(monkeypatch)
    actual = _call(
        (logits[:, position], ids[:, position], w1, w2),
        *args,
        output=ids[:, position + 1],
    )
    assert taken[0] in ("split", "fused") and taken[1:] == ["survivors"]
    _assert_forms_agree((expected, actual))
    before[:, position + 1].copy_(expected[0])
    assert torch.equal(ids, before)
