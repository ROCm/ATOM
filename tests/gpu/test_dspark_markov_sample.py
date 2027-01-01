# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The sampled DSpark Markov op (`dspark_markov_sample`): each token stores the
top of ``softmax((base + bias) / T)`` -- its n largest keys within reach, cut
by top-k and top-p, at their exact weights -- with the slot of the id it
sampled, at its own store row block, nowhere else, and samples ``x`` from
exactly that q; a deterministic token drafts its lowest-id max and stores the
delta on it; and its input contract.

The set, the weights and the sample are checked against the oracle
(`markov_q_reference`) over the logits the op's own planes hold, so the
selection, the top-p cut and the sample are compared exactly, the GEMV to its
rounding (`markov_logits_reference`); a batch the survivors form may take
writes the planes only in part (its first launch none), so a check reading
them holds the op to the forms that write them whole (`planes_forms`), and
`test_dspark_markov_survivors` holds the survivors form to their bits.
Statistical checks use fixed seeds and tolerances several standard errors
wide, so they are deterministic on a given platform and fail only on a real
bias.
"""

import pytest
import torch
from spec_lossless_reference import (
    DEV,
    MARKOV_RANK,
    assert_store_row_is_q,
    draft_args,
    empty_store,
    filters,
    forms_taken,
    greedy_at_eps,
    markov_logits_reference,
    markov_q_reference_rows,
    planes_forms,
    poisoned_work,
    raw_argmax,
    sample,
    stored,
    survivors_form,
    tables,
)

from atom.model_ops.dspark_markov_argmax import (
    PREVIOUS_ID_BUFFER_BYTES,
    dspark_markov_argmax,
)
from atom.model_ops.spec_sampling.draft import (
    kernel_symbols,
    markov_sample_launch,
    q_select_and_sample,
)
from atom.model_ops.spec_sampling.draft import markov_logits_and_tile_stats as planes
from atom.model_ops.spec_sampling.draft.dspark_markov_sample import (
    dspark_markov_sample,
    dspark_markov_sample_tp,
)
from atom.model_ops.spec_sampling.draft.markov_logits_and_tile_stats import (
    GROUP_TOKENS,
    MASKED_KEY,
    STAT_WORDS,
    markov_logits_and_tile_stats,
    max_cta_waves,
    plane_ids,
    tile_count,
)
from atom.model_ops.spec_sampling.draft.markov_sample_launch import MarkovWork
from atom.model_ops.spec_sampling.draft.markov_survivors import SURVIVORS_ARCHS
from atom.model_ops.spec_sampling.draft.markov_tile_gemv import (
    TABLE_OFFSET_BYTES,
    resident,
)
from atom.model_ops.spec_sampling.draft.q_select_and_sample import (
    STAGING_TAG_WORD,
    build_stage,
)
from atom.model_ops.spec_sampling.draft.unit_plan import BLOCK_IDS, MAX_UNITS
from atom.model_ops.spec_sampling.sparse_q_store import SparseQStore
from atom.mono.runtime.abi import python_signature
from atom.mono.runtime.code_objects import compute_units
from atom.sampling_params import SAMPLER_EPS
from gpu.test_dspark_markov_argmax import _ids, _tables
from tests.test_markov_cut_rule import (
    FAR_FLOOR_TOP_P,
    REACH_DIGIT_TOP_K,
    far_floor_rows,
    reach_digit_rows,
)

#: The real vocab size.
VOCAB_SIZE = 129280
#: Markov ranks past `MARKOV_RANK` (the op runs any): a rank short of a
#: 32-column K step, the deployments' 256 and 512, past
#: `markov_tile_gemv.RESIDENT_MARKOV_RANK` streamed, and odd ones
#: (rows off the word, streamed: in one go, and pass by pass).
OTHER_MARKOV_RANKS = (64, 77, 96, 200, 256, 512, 768, 1023, 1024)
#: The Markov ranks the deployments run, every store width each.
DEPLOYED_MARKOV_RANKS = (MARKOV_RANK, 256, 512)


def _split_at(monkeypatch, shard_bits):
    """Every unsharded sample over 2**``shard_bits`` shards a token: the
    launch's own choice (`shard_bits`) set, its forms unchanged."""
    monkeypatch.setattr(markov_sample_launch, "shard_bits", lambda *_: shard_bits)


def _assert_tokens(
    store,
    q_row_base,
    position,
    out,
    logits,
    temperatures,
    token_filters,
    num_q_candidates,
    seed,
):
    """Every token with a store row holds its `markov_q_reference` and drafts
    its sample; every token without one drafts its lowest-id max.
    ``temperatures`` clamped, ``token_filters`` the (top-k, top-p) columns,
    ``seed`` the call's key tensor, at noise offset 0."""
    top_k, top_p = token_filters
    key = int(seed.item())
    refs = markov_q_reference_rows(
        logits, temperatures, top_k, top_p, num_q_candidates, key, 0
    )
    argmax = raw_argmax(logits)
    for token_idx, store_row_base in enumerate(q_row_base.tolist()):
        if store_row_base >= 0:
            assert_store_row_is_q(
                store,
                store_row_base + position,
                refs[token_idx],
                out[token_idx].item(),
                num_q_candidates,
            )
        else:
            assert out[token_idx].item() == argmax[token_idx].item(), token_idx


def test_the_sampled_ops_check_tables_and_previous_id_span():
    """Reject an incompatible vocabulary or previous-ID address range before launch."""
    num_tokens, vocab_size = 5, 64
    base, prev_ids, w1, w2 = _tables(num_tokens, vocab_size, 16, "cpu")
    store = SparseQStore.allocate(num_tokens, 8, "cpu")
    # the tables' check comes first: no buffer of the work is read
    work = MarkovWork(*(torch.zeros(1) for _ in MarkovWork._fields))
    i32 = {"dtype": torch.int32}
    rest = (
        *store,
        torch.zeros(num_tokens, **i32),
        0,
        torch.ones(num_tokens),
        torch.zeros(num_tokens, **i32),
        torch.ones(num_tokens),
        torch.zeros(1, **i32),
        0,
        *work,
    )
    with pytest.raises(ValueError, match="markov_w2"):
        dspark_markov_sample(
            base, prev_ids, w1, w2[:-1], _ids(num_tokens, "cpu"), *rest
        )
    with pytest.raises(ValueError, match="markov_w1"):
        dspark_markov_sample(
            base, prev_ids, w1[:-1], w2, _ids(num_tokens, "cpu"), *rest
        )
    for dtype, size in ((torch.int32, 4), (torch.int64, 8)):
        stride = PREVIOUS_ID_BUFFER_BYTES // ((num_tokens - 1) * size)
        wide_ids = torch.empty_strided(
            (num_tokens,), (stride,), dtype=dtype, device="cpu"
        )
        with pytest.raises(ValueError, match="prev_ids must span less than 4 GiB"):
            dspark_markov_sample(base, wide_ids, w1, w2, _ids(num_tokens, "cpu"), *rest)
        tp_work = work._replace(sample_peer_bases=torch.zeros(2))
        with pytest.raises(ValueError, match="prev_ids must span less than 4 GiB"):
            dspark_markov_sample_tp(
                base[:, : vocab_size // 2],
                wide_ids,
                w1,
                w2,
                _ids(num_tokens, "cpu"),
                *rest[: -len(work)],
                *tp_work,
                0,
                0,
            )


#: (base logits, Markov tables) formats the op reads (`LOGIT_DTYPES`,
#: `TABLE_DTYPES`).
FORMATS = {
    "bf16": (torch.bfloat16, torch.bfloat16),
    "f16": (torch.float16, torch.float16),
    "f32_bf16": (torch.float32, torch.bfloat16),
    "f32_f16": (torch.float32, torch.float16),
}


@pytest.mark.parametrize(
    "markov_rank, format_name",
    [(MARKOV_RANK, format_name) for format_name in FORMATS]
    + [(markov_rank, "bf16") for markov_rank in OTHER_MARKOV_RANKS]
    + [(1023, "f16"), (1023, "f32_f16")],
)
@pytest.mark.parametrize(
    "vocab_size", [VOCAB_SIZE, VOCAB_SIZE - 37], ids=["real", "partial"]
)
def test_the_planes_hold_the_markov_logits(vocab_size, format_name, markov_rank):
    """The logits every decision reads are ``base + W1[prev] @ W2^T`` to the
    rounding of the GEMV's K order, in every format and at any rank (a
    streamed one in fp16 too); the ids past the vocab in the last tile hold
    the dead key, never in reach."""
    num_tokens = 37
    logits, weights = FORMATS[format_name]
    base, prev_ids, w1, w2 = tables(
        num_tokens, vocab_size, markov_rank, 3, logits, weights
    )
    temperatures, greedy, seed = draft_args(num_tokens)
    store = empty_store(num_tokens, 1024)
    q_row_base = torch.arange(num_tokens, dtype=torch.int32, device=DEV)
    work = poisoned_work(num_tokens, vocab_size, w1, w2, base.dtype)
    _, logits = sample(
        base,
        prev_ids,
        w1,
        w2,
        store,
        q_row_base,
        0,
        temperatures,
        greedy,
        seed,
        work=work,
    )
    ref = markov_logits_reference(base, prev_ids, w1, w2)
    torch.testing.assert_close(logits, ref, rtol=1e-6, atol=1e-5)
    pad = work.planes[0, :num_tokens, vocab_size:].to(torch.int32) & 0xFFFF
    assert pad.numel() == num_tokens * (plane_ids(vocab_size) - vocab_size)
    assert bool((pad == MASKED_KEY).all())


@pytest.mark.arch("gfx942", "gfx950", "gfx1250")
def test_previous_id_prefetch_offsets_past_two_gib(monkeypatch):
    markov_rank = 256
    num_tokens = GROUP_TOKENS + 1
    num_compute_units = compute_units(torch.cuda.current_device())
    # Make two token CTAs take two CU rounds even at the widest CTA width.
    vocab_size = max(
        VOCAB_SIZE, num_compute_units * max_cta_waves(markov_rank) * plane_ids(1)
    )
    base, prev_ids, w1, w2 = tables(num_tokens, vocab_size, markov_rank)
    prev_ids = prev_ids.to(torch.int32)
    stride = _unpacked_previous_id_stride(num_tokens, prev_ids.element_size())
    # One CTA for both groups, so the second group's IDs use the prefetch.
    _assert_strided_previous_ids(
        monkeypatch, base, prev_ids, w1, w2, stride, expected_groups_and_ctas=(2, 1)
    )


@pytest.mark.arch("gfx942", "gfx950", "gfx1250")
def test_previous_id_first_group_offsets_past_two_gib(monkeypatch):
    markov_rank = 256
    num_tokens, vocab_size = 2 * GROUP_TOKENS, 4096
    base, _, w1, w2 = tables(num_tokens, vocab_size, markov_rank)
    prev_ids = torch.arange(num_tokens, dtype=torch.int32, device=base.device)
    assert resident(markov_rank, "c")
    stride = _unpacked_previous_id_stride(num_tokens, prev_ids.element_size())
    # The second CTA starts with a scalar ID load at 2 GiB.
    _assert_strided_previous_ids(
        monkeypatch, base, prev_ids, w1, w2, stride, expected_groups_and_ctas=(1, 2)
    )


@pytest.mark.arch("gfx942", "gfx950")
@pytest.mark.parametrize("markov_rank", [77, 256], ids=["streamed", "resident"])
def test_previous_id_buffer_offsets_past_four_gib(markov_rank, monkeypatch):
    if markov_rank == 77:
        num_tokens, vocab_size = 3, 513
        assert not resident(markov_rank, "c")
    else:
        num_tokens = GROUP_TOKENS + 1
        num_compute_units = compute_units(torch.cuda.current_device())
        vocab_size = num_compute_units * max_cta_waves(markov_rank) * plane_ids(1)
        assert resident(markov_rank, "c")
    base, prev_ids, w1, w2 = tables(num_tokens, vocab_size, markov_rank)
    # An i32 buffer offset would wrap the last ID's address to the first.
    prev_ids[0], prev_ids[-1] = 0, 1
    stride = PREVIOUS_ID_BUFFER_BYTES // ((num_tokens - 1) * prev_ids.element_size())
    expected = (2, 1) if resident(markov_rank, "c") else None
    _assert_strided_previous_ids(
        monkeypatch,
        base,
        prev_ids,
        w1,
        w2,
        stride,
        expected_groups_and_ctas=expected,
        expect_packed=True,
    )


def _unpacked_previous_id_stride(num_tokens, element_bytes):
    stride = (1 << 31) // (GROUP_TOKENS * element_bytes)
    assert ((num_tokens - 1) * stride + 1) * element_bytes < PREVIOUS_ID_BUFFER_BYTES
    return stride


def _run_markov_planes(base, prev_ids, w1, w2, temperatures):
    num_tokens, vocab_size = base.shape
    keys = torch.empty(
        (num_tokens, plane_ids(vocab_size)), dtype=torch.int16, device=DEV
    )
    lows = torch.empty_like(keys)
    stats = torch.empty(
        (num_tokens, tile_count(vocab_size), STAT_WORDS),
        dtype=torch.float32,
        device=DEV,
    )
    markov_logits_and_tile_stats(
        base, prev_ids, w1, w2, temperatures, keys, lows, None, stats
    )
    return keys, lows, stats.view(torch.int32)


def _assert_strided_previous_ids(
    monkeypatch,
    base,
    prev_ids,
    w1,
    w2,
    stride,
    *,
    expected_groups_and_ctas=None,
    expect_packed=False,
):
    num_tokens = base.shape[0]
    storage = torch.empty(
        (num_tokens - 1) * stride + 1, dtype=prev_ids.dtype, device=DEV
    )
    strided_ids = storage[::stride]
    strided_ids.copy_(prev_ids)
    temperatures = torch.linspace(0.3, 1.5, num_tokens, device=DEV)
    reference = _run_markov_planes(base, prev_ids, w1, w2, temperatures)
    launch_args = planes.launch_args
    bindings = []

    def record_launch_args(*args, **kwargs):
        launch, *arguments = launch_args(*args, **kwargs)
        bindings.append(python_signature(launch).bind(*arguments).arguments)
        return launch, *arguments

    monkeypatch.setattr(planes, "launch_args", record_launch_args)
    launch_ids = strided_ids.contiguous() if expect_packed else strided_ids
    actual = _run_markov_planes(base, launch_ids, w1, w2, temperatures)
    (bound,) = bindings
    if expected_groups_and_ctas is not None:
        assert (
            bound["groups_per_cta"],
            bound["token_ctas"],
        ) == expected_groups_and_ctas
    if expect_packed:
        assert bound["prev_ids"] != strided_ids.data_ptr()
        assert bound["prev_ids_stride"] == 1
    else:
        assert bound["prev_ids"] == strided_ids.data_ptr()
        assert bound["prev_ids_stride"] == stride
    for contiguous, strided in zip(reference, actual):
        assert torch.equal(contiguous, strided)


@pytest.mark.arch("gfx1250")
def test_raw_copy_with_odd_bf16_base_row_stride():
    num_tokens = 112
    base, prev_ids, w1, w2 = tables(num_tokens, VOCAB_SIZE, 256)
    strided = torch.empty((num_tokens, VOCAB_SIZE + 1), dtype=base.dtype, device=DEV)
    strided = strided[:, :VOCAB_SIZE]
    strided.copy_(base)
    temperatures = torch.linspace(0.3, 1.5, num_tokens, device=DEV)
    reference = _run_markov_planes(base, prev_ids, w1, w2, temperatures)
    actual = _run_markov_planes(strided, prev_ids, w1, w2, temperatures)
    for contiguous, odd_stride in zip(reference, actual):
        assert torch.equal(contiguous, odd_stride)


def _strided(table, pad):
    """``table``'s values in a view whose rows are ``pad`` NaN columns apart
    (``table`` itself at 0): nothing past a row's rank may reach a logit."""
    if pad == 0:
        return table
    wide = torch.full(
        (table.shape[0], table.shape[1] + pad), float("nan"), dtype=table.dtype
    )
    wide = wide.to(DEV)
    wide[:, : table.shape[1]] = table
    return wide[:, : table.shape[1]]


@pytest.mark.parametrize(
    "markov_rank, w1_pad, w2_pad",
    [
        (256, 64, 64),  # even strides, resident
        (256, 1, 3),  # odd strides, streamed
        (256, 0, 1),  # one table contiguous, the other odd
        (1024, 2, 0),  # even, streamed past the resident rank
        (77, 1, 1),  # an odd rank at even strides: resident, the tail masked
        (200, 0, 7),
    ],
)
def test_strided_tables_store_and_draft_the_contiguous_bits(
    markov_rank, w1_pad, w2_pad
):
    """Markov tables whose rows sit at any stride (a slice of wider rows,
    NaN past each row's rank) store and draft the bits their contiguous
    copies do, the planes included."""
    num_tokens = 37
    base, prev_ids, w1, w2 = tables(num_tokens, VOCAB_SIZE, markov_rank, seed=41)
    temperatures, greedy, seed = draft_args(num_tokens, temperature=0.9, step=13)
    q_row_base = torch.arange(num_tokens, dtype=torch.int32, device=DEV)
    results = []
    for markov_w1, markov_w2 in (
        (w1, w2),
        (_strided(w1, w1_pad), _strided(w2, w2_pad)),
    ):
        store = empty_store(num_tokens, 1024)
        out, logits = sample(
            base,
            prev_ids,
            markov_w1,
            markov_w2,
            store,
            q_row_base,
            0,
            temperatures,
            greedy,
            seed,
        )
        results.append((out, logits, *store))
    for contiguous, strided in zip(*results):
        assert torch.equal(contiguous, strided)


def test_each_token_writes_its_q_at_its_own_block_and_nowhere_else():
    num_tokens, vocab_size, block_size, num_q_candidates = 6, 3000, 4, 64
    base, prev_ids, w1, w2 = tables(num_tokens, vocab_size, MARKOV_RANK)
    store = empty_store(10 * block_size, num_q_candidates)
    # Two tokens without a destination, the others scattered and out of order.
    q_row_base = (
        torch.tensor([8, -1, 0, 4, -1, 6], dtype=torch.int32, device=DEV) * block_size
    )
    q_row_base = torch.where(q_row_base < 0, -1, q_row_base).to(torch.int32)
    position = 2
    temperatures, greedy, seed = draft_args(num_tokens, temperature=0.8)
    out, logits = sample(
        base, prev_ids, w1, w2, store, q_row_base, position, temperatures, greedy, seed
    )
    token_filters = filters(num_tokens)
    _assert_tokens(
        store,
        q_row_base,
        position,
        out,
        logits,
        temperatures,
        token_filters,
        num_q_candidates,
        seed,
    )
    written = {
        store_row_base + position
        for store_row_base in q_row_base.tolist()
        if store_row_base >= 0
    }
    untouched = [i for i in range(store.ids.shape[0]) if i not in written]
    assert all(
        (tensor[untouched] == -7).all() for tensor in store
    ), "written outside a block"


@pytest.mark.parametrize("num_tokens", [1, 32])
def test_at_temperature_zero_it_drafts_the_planes_lowest_id_max(num_tokens):
    """The flag-on draft at T=0, chained position by position, is the lowest
    id at the max of the logits it computed, and the q it publishes is the
    delta on that id; where that max clears the runner-up past the two GEMVs'
    rounding, it is also what the argmax kernel drafts."""
    vocab_size, steps = 2048, 4
    base, prev_ids, w1, w2 = tables(num_tokens, vocab_size, MARKOV_RANK)
    temperatures, greedy, seed = draft_args(
        num_tokens, temperature=SAMPLER_EPS, greedy=True
    )
    store = empty_store(num_tokens * steps, 16)
    q_row_base = torch.arange(num_tokens, dtype=torch.int32, device=DEV) * steps
    sampled_ids = prev_ids
    for k in range(steps):
        ids, logits = sample(
            base, sampled_ids, w1, w2, store, q_row_base, k, temperatures, greedy, seed
        )
        assert torch.equal(ids, raw_argmax(logits)), k
        ref_ids = torch.empty(num_tokens, dtype=torch.int64, device=DEV)
        dspark_markov_argmax(base, sampled_ids, w1, w2, ref_ids)
        top2 = logits.topk(2, dim=-1).values
        clear = top2[:, 0] - top2[:, 1] > 1e-4
        assert torch.equal(ids[clear], ref_ids[clear]), k
        written_rows = q_row_base.long() + k
        assert store.meta[written_rows].tolist() == [[1, 0]] * num_tokens
        assert torch.equal(store.ids[written_rows, 0].long(), ids)
        assert (store.probs[written_rows, 0] == 1.0).all()
        sampled_ids = ids


def test_a_greedy_token_on_a_tie_publishes_the_delta_its_id_came_from():
    """softmax(s / EPS) on an exact tie is 1/2 per tied id, but the id is the
    lowest of them, not a sample; the accept rule must see the delta."""
    num_tokens, vocab_size, low, high = 2, 3000, 40, 2900
    base = torch.randn(num_tokens, vocab_size, device=DEV).to(torch.bfloat16)
    base[:, low] = 20.0
    base[:, high] = 20.0
    prev_ids = torch.zeros(num_tokens, dtype=torch.int64, device=DEV)
    zero_table = torch.zeros(vocab_size, MARKOV_RANK, dtype=torch.bfloat16, device=DEV)
    temperatures, greedy, seed = draft_args(
        num_tokens, temperature=SAMPLER_EPS, greedy=True
    )
    store = empty_store(num_tokens, 8)
    q_row_base = torch.arange(num_tokens, dtype=torch.int32, device=DEV)
    out, _ = sample(
        base,
        prev_ids,
        zero_table,
        zero_table,
        store,
        q_row_base,
        0,
        temperatures,
        greedy,
        seed,
    )
    assert out.tolist() == [low, low]
    for token_idx in range(num_tokens):
        ids, probs, xslot = stored(store, token_idx)
        assert ids.tolist() == [low] and probs.tolist() == [1.0] and xslot == 0


@pytest.mark.parametrize("temperature", [SAMPLER_EPS, 1.0], ids=["greedy", "sampled"])
def test_a_token_without_a_destination_drafts_the_argmax_and_writes_nothing(
    temperature,
):
    """Greedy requests claim no q slot, and pad, dummy and align-only tokens
    write no q; all draft the lowest-id max rather than id 0, so a
    misclassified step would still propose sensibly."""
    num_tokens, vocab_size = 16, 2048
    base, prev_ids, w1, w2 = tables(num_tokens, vocab_size, MARKOV_RANK)
    temperatures, greedy, seed = draft_args(
        num_tokens, temperature=temperature, greedy=temperature == SAMPLER_EPS, step=3
    )
    store = empty_store(4, 32)
    q_row_base = torch.full((num_tokens,), -1, dtype=torch.int32, device=DEV)
    out, logits = sample(
        base, prev_ids, w1, w2, store, q_row_base, 0, temperatures, greedy, seed
    )
    assert torch.equal(out, raw_argmax(logits))
    assert all((tensor == -7).all() for tensor in store)


def test_oversized_work_buffers_draft_exactly_what_exact_ones_do():
    num_tokens, vocab_size, num_q_candidates = 24, 3000, 100
    base, prev_ids, w1, w2 = tables(num_tokens, vocab_size, MARKOV_RANK)
    temperatures, greedy, seed = draft_args(num_tokens, temperature=0.9, step=5)
    greedy[::3] = 1
    work = poisoned_work(64, vocab_size, w1, w2, base.dtype)  # above num_tokens
    results = []
    for buffers in (None, work):
        store = empty_store(num_tokens, num_q_candidates)
        q_row_base = torch.arange(num_tokens, dtype=torch.int32, device=DEV)
        out, _ = sample(
            base,
            prev_ids,
            w1,
            w2,
            store,
            q_row_base,
            0,
            temperatures,
            greedy,
            seed,
            work=buffers,
        )
        results.append((out, *store))
    for exact, oversized in zip(*results):
        assert torch.equal(exact, oversized)


@pytest.mark.parametrize(
    "num_q_candidates, markov_rank",
    [
        (num_q_candidates, markov_rank)
        for num_q_candidates in (1, 7, 1024)
        for markov_rank in DEPLOYED_MARKOV_RANKS
    ]
    + [
        (1024, markov_rank)
        for markov_rank in OTHER_MARKOV_RANKS
        if markov_rank not in DEPLOYED_MARKOV_RANKS
    ],
)
def test_the_store_holds_exactly_the_oracles_q_at_any_num_q_candidates(
    num_q_candidates, markov_rank
):
    """At the real vocab, K from one entry to the widest store, with and
    without the request's filters, at the deployed ranks and at any other:
    every invariant of the store contract, and the oracle's set, weights and
    sample."""
    num_tokens = 6
    base, prev_ids, w1, w2 = tables(num_tokens, VOCAB_SIZE, markov_rank, seed=7)
    # Wide tokens (a flat T) and peaked ones, so the cut lands at every depth.
    temperatures = torch.tensor([1.0, 0.3, 0.7, 2.0, 1.0, 0.7], device=DEV)
    _, greedy, seed = draft_args(num_tokens, step=9)
    top_k = torch.tensor([0, 0, 50, 0, 3000, 0], dtype=torch.int32, device=DEV)
    top_p = torch.tensor([1.0, 1.0, 1.0, 0.9, 0.5, 0.95], device=DEV)
    store = empty_store(num_tokens, num_q_candidates)
    q_row_base = torch.arange(num_tokens, dtype=torch.int32, device=DEV)
    out, logits = sample(
        base,
        prev_ids,
        w1,
        w2,
        store,
        q_row_base,
        0,
        temperatures,
        greedy,
        seed,
        top_k,
        top_p,
    )
    token_filters = (top_k, top_p)
    _assert_tokens(
        store,
        q_row_base,
        0,
        out,
        logits,
        temperatures,
        token_filters,
        num_q_candidates,
        seed,
    )


@pytest.mark.parametrize("num_q_candidates", [7, 1024])
def test_every_stored_row_is_strictly_ascending(num_q_candidates):
    """The `SparseQStore` contract the residual race's binary search relies
    on, over every row the writer touches: tied keys, a cut inside a key
    group, and filters, at widths below and past the reach."""
    num_tokens, vocab_size = 32, 20000
    torch.manual_seed(5)
    base = (
        torch.randint(0, 9, (num_tokens, vocab_size), device=DEV)
        .float()
        .to(torch.bfloat16)
    )
    base[::2] = torch.randn(num_tokens // 2, vocab_size, device=DEV).to(torch.bfloat16)
    prev_ids = torch.zeros(num_tokens, dtype=torch.int64, device=DEV)
    zero_table = torch.zeros(vocab_size, MARKOV_RANK, dtype=torch.bfloat16, device=DEV)
    temperatures, greedy, seed = draft_args(num_tokens, temperature=0.8, step=4)
    top_k = torch.tensor(
        [0, 5, 300, 0] * (num_tokens // 4), dtype=torch.int32, device=DEV
    )
    top_p = torch.tensor([1.0, 1.0, 0.9, 0.6] * (num_tokens // 4), device=DEV)
    store = empty_store(num_tokens, num_q_candidates)
    q_row_base = torch.arange(num_tokens, dtype=torch.int32, device=DEV)
    out, logits = sample(
        base,
        prev_ids,
        zero_table,
        zero_table,
        store,
        q_row_base,
        0,
        temperatures,
        greedy,
        seed,
        top_k,
        top_p,
    )
    token_filters = (top_k, top_p)
    _assert_tokens(
        store,
        q_row_base,
        0,
        out,
        logits,
        temperatures,
        token_filters,
        num_q_candidates,
        seed,
    )


def test_a_draft_top_k_of_one_stores_and_drafts_the_lowest_id_max():
    num_tokens, vocab_size = 4, 3000
    base = torch.randn(num_tokens, vocab_size, device=DEV).to(torch.bfloat16)
    base[:, 77] = 9.0
    base[:, 2500] = 9.0
    prev_ids = torch.zeros(num_tokens, dtype=torch.int64, device=DEV)
    zero_table = torch.zeros(vocab_size, MARKOV_RANK, dtype=torch.bfloat16, device=DEV)
    temperatures, greedy, seed = draft_args(num_tokens, step=2)
    top_k, top_p = filters(num_tokens, top_k=1)
    store = empty_store(num_tokens, 64)
    q_row_base = torch.arange(num_tokens, dtype=torch.int32, device=DEV)
    out, _ = sample(
        base,
        prev_ids,
        zero_table,
        zero_table,
        store,
        q_row_base,
        0,
        temperatures,
        greedy,
        seed,
        top_k,
        top_p,
    )
    assert out.tolist() == [77] * num_tokens
    assert store.meta.tolist() == [[1, 0]] * num_tokens
    assert store.ids[:, 0].tolist() == [77] * num_tokens
    assert store.probs[:, 0].tolist() == [1.0] * num_tokens


def test_heavy_ties_and_non_finite_tokens_store_what_was_counted():
    """Whole key groups tie, across tiles, at the max and at the store's
    edge: the widest store takes the lowest ids of the edge group. A token
    with no finite max stores the delta on its lowest-id max (0 for an
    all-NaN or all -inf token); NaN is never stored."""
    num_tokens, vocab_size, num_q_candidates = 6, 20000, 1024
    torch.manual_seed(11)
    # Few distinct values, so whole key groups (and the max) tie across tiles.
    base = (
        torch.randint(0, 6, (num_tokens, vocab_size), device=DEV)
        .float()
        .to(torch.bfloat16)
    )
    base[2] = float("nan")
    base[3] = float("-inf")
    base[4, 123] = float("inf")
    base[4, 9000] = float("inf")
    base[5, ::7] = float("nan")
    prev_ids = torch.zeros(num_tokens, dtype=torch.int64, device=DEV)
    zero_table = torch.zeros(vocab_size, MARKOV_RANK, dtype=torch.bfloat16, device=DEV)
    temperatures, greedy, seed = draft_args(num_tokens, temperature=0.4, step=6)
    store = empty_store(num_tokens, num_q_candidates)
    q_row_base = torch.arange(num_tokens, dtype=torch.int32, device=DEV)
    out, logits = sample(
        base,
        prev_ids,
        zero_table,
        zero_table,
        store,
        q_row_base,
        0,
        temperatures,
        greedy,
        seed,
    )
    _assert_tokens(
        store,
        q_row_base,
        0,
        out,
        logits,
        temperatures,
        filters(num_tokens),
        num_q_candidates,
        seed,
    )
    # 5 / 0.4 nats: every finite id is in reach, so the store is full.
    for token_idx in (0, 1, 5):
        assert store.meta[token_idx, 0].item() == num_q_candidates, token_idx
    for token_idx, expected in ((2, 0), (3, 0), (4, 123)):
        assert out[token_idx].item() == expected, token_idx
        assert store.meta[token_idx].tolist() == [1, 0], token_idx
        assert (
            store.ids[token_idx, 0].item() == expected
            and store.probs[token_idx, 0] == 1.0
        )
    ids, _, _ = stored(store, 5)
    assert not torch.isnan(base[5, ids.long()].float()).any()


@pytest.mark.parametrize("top_k", [1, 7, 300, 0])
def test_a_token_of_one_cta_selects_its_runs_as_the_whole_plane_does(
    monkeypatch, top_k
):
    """A CTA a token (`_split_args` refused) picks its candidate runs by
    their largest keys, then its keys from those runs: with whole key groups
    tied across runs and tiles, at the max and at the cut, the cap's edge
    group keeps its lowest ids, the oracle's q and sample, and the split
    launch's bits."""
    num_tokens, vocab_size, num_q_candidates = 6, VOCAB_SIZE, 1024
    torch.manual_seed(23)
    base = (
        torch.randint(0, 4, (num_tokens, vocab_size), device=DEV)
        .float()
        .to(torch.bfloat16)
    )
    # one run of a token holds the max alone; another's max sits at its end
    base[1, 8 * 1000 + 3] = 9.0
    base[2, 8 * 2000 + 7] = 9.0
    base[2, 8 * 2001] = 9.0
    prev_ids = torch.zeros(num_tokens, dtype=torch.int64, device=DEV)
    zero_table = torch.zeros(vocab_size, MARKOV_RANK, dtype=torch.bfloat16, device=DEV)
    temperatures, greedy, seed = draft_args(num_tokens, temperature=0.4, step=6)
    top_k_column = torch.full((num_tokens,), top_k, dtype=torch.int32, device=DEV)
    top_p = torch.ones(num_tokens, device=DEV)
    q_row_base = torch.arange(num_tokens, dtype=torch.int32, device=DEV)
    one_launch = markov_sample_launch._split_args
    results = []
    for split_refused in (False, True):
        monkeypatch.setattr(
            markov_sample_launch,
            "_split_args",
            (lambda *_: None) if split_refused else one_launch,
        )
        store = empty_store(num_tokens, num_q_candidates)
        out, logits = sample(
            base,
            prev_ids,
            zero_table,
            zero_table,
            store,
            q_row_base,
            0,
            temperatures,
            greedy,
            seed,
            top_k_column,
            top_p,
        )
        _assert_tokens(
            store,
            q_row_base,
            0,
            out,
            logits,
            temperatures,
            (top_k_column, top_p),
            num_q_candidates,
            seed,
        )
        results.append((out, *store))
    for split, fused in zip(*results):
        assert torch.equal(split, fused)


def test_a_cut_in_the_reach_digit_stores_the_oracles_q_at_every_split(monkeypatch):
    """Tokens whose cut lies in the token's reach digit, whose first-pass bin
    holds keys out of reach (`test_markov_cut_rule` checks each token reaches
    its branch): the oracle's q and sample, the same bits at every split."""
    base = reach_digit_rows(VOCAB_SIZE).to(DEV).contiguous()
    num_tokens, num_q_candidates = base.shape[0], 1024
    prev_ids = torch.zeros(num_tokens, dtype=torch.int64, device=DEV)
    zero_table = torch.zeros(VOCAB_SIZE, MARKOV_RANK, dtype=torch.bfloat16, device=DEV)
    temperatures, greedy, seed = draft_args(num_tokens, step=13)
    top_k = torch.tensor(REACH_DIGIT_TOP_K, dtype=torch.int32, device=DEV)
    top_p = torch.ones(num_tokens, device=DEV)
    q_row_base = torch.arange(num_tokens, dtype=torch.int32, device=DEV)
    results = []
    for shard_bits in range(MAX_UNITS.bit_length()):
        _split_at(monkeypatch, shard_bits)
        store = empty_store(num_tokens, num_q_candidates)
        out, logits = sample(
            base,
            prev_ids,
            zero_table,
            zero_table,
            store,
            q_row_base,
            0,
            temperatures,
            greedy,
            seed,
            top_k,
            top_p,
        )
        token_filters = (top_k, top_p)
        _assert_tokens(
            store,
            q_row_base,
            0,
            out,
            logits,
            temperatures,
            token_filters,
            num_q_candidates,
            seed,
        )
        results.append((out, *store))
    for got in results[1:]:
        for unsplit, split in zip(results[0], got):
            assert torch.equal(unsplit, split)


def test_a_top_p_floor_past_the_offset_bins_stores_the_oracles_q_at_every_split(
    monkeypatch,
):
    """Tokens whose top-p floor lies in the offset pass and past its last bin
    (`test_markov_cut_rule` checks each token reaches its branch): the
    oracle's q and sample, the same bits at every split."""
    base = far_floor_rows(VOCAB_SIZE).to(DEV).contiguous()
    num_tokens, num_q_candidates = base.shape[0], 1024
    prev_ids = torch.zeros(num_tokens, dtype=torch.int64, device=DEV)
    zero_table = torch.zeros(VOCAB_SIZE, MARKOV_RANK, dtype=torch.bfloat16, device=DEV)
    temperatures, greedy, seed = draft_args(num_tokens, step=19)
    top_k = torch.zeros(num_tokens, dtype=torch.int32, device=DEV)
    top_p = torch.tensor(FAR_FLOOR_TOP_P, device=DEV)
    q_row_base = torch.arange(num_tokens, dtype=torch.int32, device=DEV)
    results = []
    for shard_bits in range(MAX_UNITS.bit_length()):
        _split_at(monkeypatch, shard_bits)
        store = empty_store(num_tokens, num_q_candidates)
        out, logits = sample(
            base,
            prev_ids,
            zero_table,
            zero_table,
            store,
            q_row_base,
            0,
            temperatures,
            greedy,
            seed,
            top_k,
            top_p,
        )
        token_filters = (top_k, top_p)
        _assert_tokens(
            store,
            q_row_base,
            0,
            out,
            logits,
            temperatures,
            token_filters,
            num_q_candidates,
            seed,
        )
        results.append((out, *store))
    for got in results[1:]:
        for unsplit, split in zip(results[0], got):
            assert torch.equal(unsplit, split)


def test_ids_sampled_from_a_cut_in_the_reach_digit_follow_their_q():
    """Chi-square of the drafted ids against the stored q of the reach
    digit token whose cut splits rd (`REACH_DIGIT_TOP_K[0]`)."""
    num_tokens, num_q_candidates = 16384, 48
    base = reach_digit_rows(VOCAB_SIZE)[:1].to(DEV).expand(num_tokens, -1).contiguous()
    prev_ids = torch.zeros(num_tokens, dtype=torch.int64, device=DEV)
    zero_table = torch.zeros(VOCAB_SIZE, MARKOV_RANK, dtype=torch.bfloat16, device=DEV)
    temperatures, greedy, seed = draft_args(num_tokens, step=17)
    top_k, top_p = filters(num_tokens, top_k=REACH_DIGIT_TOP_K[0])
    store = empty_store(num_tokens, num_q_candidates)
    q_row_base = torch.arange(num_tokens, dtype=torch.int32, device=DEV)
    out, _ = sample(
        base,
        prev_ids,
        zero_table,
        zero_table,
        store,
        q_row_base,
        0,
        temperatures,
        greedy,
        seed,
        top_k,
        top_p,
    )
    ids, probs, _ = stored(store, 0)
    assert ids.numel() == REACH_DIGIT_TOP_K[0]
    assert torch.equal(store.ids, store.ids[:1].expand_as(store.ids))
    counts = torch.bincount(out, minlength=VOCAB_SIZE).double()
    assert counts.sum() == counts[ids.long()].sum(), "a sample left the stored set"
    expected = probs.double() * num_tokens
    chi2 = ((counts[ids.long()] - expected) ** 2 / expected).sum().item()
    dof = ids.numel() - 1
    # ~6 standard deviations of the statistic above its mean.
    assert chi2 < dof + 6 * (2 * dof) ** 0.5, (chi2, dof)


def _flagged_batch(
    num_tokens, vocab_size, seed_value, markov_rank=MARKOV_RANK, format_name="bf16"
):
    """A batch with greedy tokens, top-k and top-p tokens and tokens without
    a store row, the clamped temperatures and the filters; its base logits
    and tables of ``format_name`` (`FORMATS`)."""
    base, prev_ids, w1, w2 = tables(
        num_tokens, vocab_size, markov_rank, seed_value, *FORMATS[format_name]
    )
    temperatures, greedy, seed = draft_args(num_tokens, temperature=0.8, step=21)
    greedy[::5] = 1
    top_k, top_p = filters(num_tokens)
    top_k[1::4] = 40
    top_p[2::4] = 0.8
    q_row_base = torch.arange(num_tokens, dtype=torch.int32, device=DEV)
    q_row_base[3::7] = -1
    token_filters = (greedy_at_eps(temperatures, greedy), top_k, top_p)
    return (base, prev_ids, w1, w2), token_filters, q_row_base, seed


@pytest.mark.parametrize(
    "hold_form",
    [
        pytest.param(planes_forms, id="planes"),
        pytest.param(
            survivors_form, id="survivors", marks=pytest.mark.arch(*SURVIVORS_ARCHS)
        ),
    ],
)
def test_two_runs_and_a_graph_replay_store_and_draft_bit_for_bit_alike(
    monkeypatch, hold_form
):
    """What keeps TP ranks in agreement: integer counts and fixed-order sums,
    no float atomics, so the same key stores and drafts the same bits, eager
    or replayed, in the forms that write the planes and in the survivors
    form, every call in the form held (`forms_taken`)."""
    hold_form(monkeypatch)
    taken = forms_taken(monkeypatch)
    num_tokens, num_q_candidates = 64, 1024
    markov_inputs, (temperatures, top_k, top_p), q_row_base, seed = _flagged_batch(
        num_tokens, VOCAB_SIZE, 13
    )
    base, _, w1, w2 = markov_inputs
    work = poisoned_work(num_tokens, VOCAB_SIZE, w1, w2, base.dtype)
    out = torch.empty(num_tokens, dtype=torch.int64, device=DEV)
    store = empty_store(num_tokens + 1, num_q_candidates)  # position 1

    def call():
        dspark_markov_sample(
            *markov_inputs,
            out,
            *store,
            q_row_base,
            1,
            temperatures,
            top_k,
            top_p,
            seed,
            num_tokens * VOCAB_SIZE,
            *work,
        )

    snapshots = []
    for _ in range(2):
        for tensor in store:
            tensor.fill_(-7)
        call()
        snapshots.append([tensor.clone() for tensor in (out, *store)])
    graph = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        call()  # warm on the capture stream
        with torch.cuda.graph(graph, stream=stream):
            call()
    torch.cuda.current_stream().wait_stream(stream)
    for tensor in (out, *store):
        tensor.fill_(-7)
    graph.replay()
    torch.cuda.synchronize()
    snapshots.append([tensor.clone() for tensor in (out, *store)])
    for first_run, second_run, replayed in zip(*snapshots):
        assert torch.equal(first_run, second_run) and torch.equal(first_run, replayed)
    takes_survivors = hold_form is survivors_form
    assert taken and all((form == "survivors") == takes_survivors for form in taken)


@pytest.mark.parametrize(
    "num_tokens, markov_rank",
    [(5, MARKOV_RANK), (17, MARKOV_RANK)]
    + [(17, markov_rank) for markov_rank in OTHER_MARKOV_RANKS],
)
def test_a_token_stores_and_drafts_alike_in_any_batch(num_tokens, markov_rank):
    """A token's planes, statistics, cut and sample are its own: the leading
    tokens of a 64-token batch store and draft the bits they do alone, across
    the GEMV's token groups, at any rank."""
    num_q_candidates = 1024
    (base, prev_ids, w1, w2), token_filters, q_row_base, seed = _flagged_batch(
        64, VOCAB_SIZE, 29, markov_rank
    )
    temperatures, top_k, top_p = token_filters
    results = []
    for batch_num_tokens in (64, num_tokens):
        store = empty_store(64, num_q_candidates)
        out = torch.empty(batch_num_tokens, dtype=torch.int64, device=DEV)
        dspark_markov_sample(
            base[:batch_num_tokens],
            prev_ids[:batch_num_tokens],
            w1,
            w2,
            out,
            *store,
            q_row_base[:batch_num_tokens],
            0,
            temperatures[:batch_num_tokens],
            top_k[:batch_num_tokens],
            top_p[:batch_num_tokens],
            seed,
            0,
            *poisoned_work(batch_num_tokens, VOCAB_SIZE, w1, w2, base.dtype),
        )
        # the store rows the leading tokens own: the full batch writes the rest
        results.append((out[:num_tokens], *(tensor[:num_tokens] for tensor in store)))
    for in_full_batch, alone in zip(*results):
        assert torch.equal(in_full_batch, alone)


def test_tokens_past_one_ctas_keys_and_one_launch_store_the_oracles_q(monkeypatch):
    """163840 ids past 512 tokens on one GPU, in the forms that write the
    planes (`planes_forms`): a token's keys past what one CTA holds (two
    shards at least, `least_shard_bits`), its units past those resident at
    once and its tokens past a split launch's arrival counts (a CTA a token,
    selecting from its run maxima): every stored token the oracle's q, every
    token its sample."""
    planes_forms(monkeypatch)
    num_tokens, vocab_size = 520, 163840
    base, prev_ids, w1, w2 = tables(num_tokens, vocab_size, MARKOV_RANK, seed=17)
    temperatures, greedy, seed = draft_args(num_tokens)
    store = empty_store(num_tokens, 1024)
    q_row_base = torch.arange(num_tokens, dtype=torch.int32, device=DEV)
    token_filters = filters(num_tokens)
    out, logits = sample(
        base,
        prev_ids,
        w1,
        w2,
        store,
        q_row_base,
        0,
        temperatures,
        greedy,
        seed,
        *token_filters,
    )
    _assert_tokens(
        store, q_row_base, 0, out, logits, temperatures, token_filters, 1024, seed
    )


@pytest.mark.parametrize(
    "vocab_size", [VOCAB_SIZE, 3 * BLOCK_IDS - 5], ids=["real", "3blk"]
)
def test_every_shard_count_stores_and_drafts_the_same_bits(monkeypatch, vocab_size):
    """A token's cut, q and sample do not depend on how many CTAs share it
    (`markov_sample_launch.shard_bits`, one fused launch to
    the most units a token has) nor on whether a split token's units meet in
    the split launch or the token falls to a CTA of its own, selecting from
    its run maxima (`_split_args` None): integer counts and sums and
    per-unit bases, the same bits at every split. At three head blocks a
    fused token's blocks are not a power of two."""
    num_tokens, num_q_candidates = 3, 1024
    markov_inputs, (temperatures, top_k, top_p), q_row_base, seed = _flagged_batch(
        num_tokens, vocab_size, 41
    )
    base, _, w1, w2 = markov_inputs
    num_head_blocks = -(-vocab_size // BLOCK_IDS)
    one_launch = markov_sample_launch._split_args
    results = []
    for shard_bits in range(MAX_UNITS.bit_length()):
        if 1 << shard_bits > num_head_blocks:
            break
        _split_at(monkeypatch, shard_bits)
        for split_refused in (False, True) if shard_bits else (False,):
            monkeypatch.setattr(
                markov_sample_launch,
                "_split_args",
                (lambda *_: None) if split_refused else one_launch,
            )
            store = empty_store(num_tokens, num_q_candidates)
            out = torch.empty(num_tokens, dtype=torch.int64, device=DEV)
            dspark_markov_sample(
                *markov_inputs,
                out,
                *store,
                q_row_base,
                0,
                temperatures,
                top_k,
                top_p,
                seed,
                0,
                *poisoned_work(num_tokens, vocab_size, w1, w2, base.dtype),
            )
            results.append(((shard_bits, split_refused), (out, *store)))
    assert len(results) == 2 * min(num_head_blocks, MAX_UNITS).bit_length() - 1
    (_, first), *rest = results
    for case, got in rest:
        for unsplit, split in zip(first, got):
            assert torch.equal(unsplit, split), case


def test_split_reuses_staging_across_candidate_widths(monkeypatch):
    """Changing K must not reinterpret the persistent tags of another row."""
    num_tokens = 6
    inputs, filters_for_step, _, seed = _flagged_batch(num_tokens, VOCAB_SIZE, 41)
    base, _, w1, w2 = inputs
    temperatures, top_k, top_p = filters_for_step
    # Use every row here. _flagged_batch marks every seventh base as inactive.
    q_row_base = torch.arange(num_tokens, dtype=torch.int32, device=DEV)
    # poisoned_work caches by capacity. Only the split calls share their tags.
    work = poisoned_work(num_tokens, VOCAB_SIZE, w1, w2, base.dtype)
    control = poisoned_work(num_tokens + 1, VOCAB_SIZE, w1, w2, base.dtype)
    assert work.staging.data_ptr() != control.staging.data_ptr()
    # Place the largest logits in the second unit of each sampled row.
    base[:, -7:] = 12
    taken = forms_taken(monkeypatch)
    for width in (7, 1024, 7):
        before = work.staging.clone()
        outputs = []
        for shard_bits in (0, 1):
            _split_at(monkeypatch, shard_bits)
            out = torch.empty(num_tokens, dtype=torch.int64, device=DEV)
            store = empty_store(num_tokens, width)
            dspark_markov_sample(
                *inputs,
                out,
                *store,
                q_row_base,
                0,
                temperatures,
                top_k,
                top_p,
                seed,
                0,
                *(work if shard_bits else control),
            )
            outputs.append((out, *store))
        assert taken[-2:] == ["fused", "split"]
        assert torch.equal(work.staging[:, width:], before[:, width:])
        assert not torch.equal(work.staging[1, :width], before[1, :width])
        for expected, actual in zip(*outputs, strict=True):
            assert torch.equal(actual, expected)
        _assert_tokens(
            store,
            q_row_base,
            0,
            out,
            markov_logits_reference(*inputs),
            temperatures,
            (top_k, top_p),
            width,
            seed,
        )


def _build_split(monkeypatch, force_rescue, built_stages):
    """Leave unit 0 to another CTA without caching the test build as production."""
    if force_rescue:
        claim = q_select_and_sample._claim_own_unit
        symbol = kernel_symbols.kernel_symbol

        def skip_zero(claims, unit, claimant):
            return claim(claims, unit, claimant & (unit != 0))

        monkeypatch.setattr(q_select_and_sample, "_claim_own_unit", skip_zero)

        def rescue_symbol(stem, **params):
            if stem == "q_select_and_sample":
                stem = "q_select_and_sample_unit_0_unclaimed"
            return symbol(stem, **params)

        monkeypatch.setattr(kernel_symbols, "kernel_symbol", rescue_symbol)

    def build(stage, *args):
        built_stages.append(stage)
        if force_rescue and stage == "split":
            return build_stage.__wrapped__(stage, *args)
        return build_stage(stage, *args)

    monkeypatch.setattr(markov_sample_launch, "build_stage", build)


@pytest.mark.parametrize("shard_bits", [2, 3])
def test_a_rescued_unit_0_samples_the_bits_its_own_cta_does(monkeypatch, shard_bits):
    """Unit 0's own CTA claiming nothing (`_build_split`): another CTA's
    first pass rescues unit 0 -- which of the token's CTAs, and whether it
    also finishes the token last, as they run -- and, unit 0's holder,
    samples the token from the staged entries: each sampled token's id
    written over ``out``'s -1 (no CTA but unit 0's holder writes it), the
    bits of the launch whose unit 0's own CTA runs it. The builds a
    deployment's split launch takes: int32 ids (the proposer's
    ``anchor_ids``), at shard counts of its steps. Two calls in a row, other
    inputs each, over one work: a sampled token moves its staging tag on
    once a call, so a call's poll never takes the previous call's entries,
    and leaves its counter, arrival-count words and claims zero; a token not
    sampled leaves its tag."""
    planes_forms(monkeypatch)
    _split_at(monkeypatch, shard_bits)
    num_tokens, num_q_candidates = 9, 1024
    batches = [_flagged_batch(num_tokens, VOCAB_SIZE, seed) for seed in (43, 47)]
    base, _, w1, w2 = batches[0][0]
    work = poisoned_work(num_tokens, VOCAB_SIZE, w1, w2, base.dtype)
    counts = work.counts[:num_tokens]
    results = []
    for force_rescue in (False, True):
        built_stages = []
        _build_split(monkeypatch, force_rescue, built_stages)
        for (base, prev_ids, w1, w2), token_filters, q_row_base, seed in batches:
            temperatures, top_k, top_p = token_filters
            tags_before = counts[:, STAGING_TAG_WORD].clone()
            store = empty_store(num_tokens, num_q_candidates)
            out = torch.full((num_tokens,), -1, dtype=torch.int32, device=DEV)
            dspark_markov_sample(
                base,
                prev_ids.int(),
                w1,
                w2,
                out,
                *store,
                q_row_base,
                0,
                temperatures,
                top_k,
                top_p,
                seed,
                0,
                *work,
            )
            results.append((out, *store))
            is_sampled = (q_row_base >= 0) & (temperatures > SAMPLER_EPS)
            assert is_sampled.any()
            # every sampled token's unit 0 held: rescued where its own CTA
            # claims nothing
            assert (out[is_sampled] >= 0).all(), out
            assert torch.equal(
                counts[:, STAGING_TAG_WORD], tags_before + is_sampled.int()
            )
            assert not counts[:, :STAGING_TAG_WORD].any()
            assert not counts[:, STAGING_TAG_WORD + 1 :].any()
        assert built_stages == ["split"] * len(batches), built_stages
    own, rescued = results[: len(batches)], results[len(batches) :]
    for own_call, rescued_call in zip(own, rescued):
        for own_bits, rescued_bits in zip(own_call, rescued_call):
            assert torch.equal(own_bits, rescued_bits)


@pytest.mark.parametrize(
    "num_q_candidates, markov_rank",
    [(7, MARKOV_RANK), (48, MARKOV_RANK), (48, 77), (48, 200), (48, 1024)],
)
def test_sampled_ids_follow_the_q_they_publish(num_q_candidates, markov_rank):
    """Chi-square of the drafted ids against the stored probabilities, which
    at 7 q candidates are a truncation of the softmax: each sample must
    follow what was stored, not the softmax it was cut from, and never leave
    the stored set."""
    num_tokens, vocab_size = 16384, 48
    base, prev_ids, w1, w2 = tables(1, vocab_size, markov_rank, seed=5)
    base = base.expand(num_tokens, -1).contiguous()
    prev_ids = prev_ids.expand(num_tokens).contiguous()
    temperatures, greedy, seed = draft_args(num_tokens, temperature=1.3, step=11)
    store = empty_store(num_tokens, num_q_candidates)
    q_row_base = torch.arange(num_tokens, dtype=torch.int32, device=DEV)
    out, _ = sample(
        base, prev_ids, w1, w2, store, q_row_base, 0, temperatures, greedy, seed
    )
    ids, probs, _ = stored(store, 0)
    assert torch.equal(store.meta[:, 0], store.meta[:1, 0].expand(num_tokens))
    assert torch.equal(store.ids, store.ids[:1].expand_as(store.ids))
    assert torch.equal(store.probs, store.probs[:1].expand_as(store.probs))
    counts = torch.bincount(out, minlength=vocab_size).double()
    assert counts.sum() == counts[ids.long()].sum(), "a sample left the stored set"
    expected = probs.double() * num_tokens
    chi2 = ((counts[ids.long()] - expected) ** 2 / expected).sum().item()
    dof = ids.numel() - 1
    # ~6 standard deviations of the statistic above its mean.
    assert chi2 < dof + 6 * (2 * dof) ** 0.5, (chi2, dof)


def test_the_samples_depend_on_the_key_alone():
    """TP ranks run this independently and must draft the same ids."""
    num_tokens, vocab_size = 64, 1000
    base, prev_ids, w1, w2 = tables(num_tokens, vocab_size, MARKOV_RANK)
    q_row_base = torch.arange(num_tokens, dtype=torch.int32, device=DEV)
    results = []
    for step in (3, 3, 4):
        temperatures, greedy, seed = draft_args(num_tokens, step=step)
        store = empty_store(num_tokens, 256)
        out, _ = sample(
            base, prev_ids, w1, w2, store, q_row_base, 0, temperatures, greedy, seed
        )
        results.append(out)
    assert torch.equal(results[0], results[1])
    assert not torch.equal(results[0], results[2])


@pytest.mark.parametrize(
    "stride, vocab_size",
    [(2**26 + 64, VOCAB_SIZE), (2**26 + 65, VOCAB_SIZE - 37)],
    ids=["even", "odd"],
)
def test_base_rows_at_any_stride_past_two_gib_of_elements_store_the_contiguous_bits(
    stride, vocab_size
):
    """The base logits' rows at a stride whose token groups pass 2**31
    elements, even or odd (a row then starts off a word), over a vocab that
    ends inside a word: the same stores and drafts, bit for bit, as the
    contiguous rows, and the oracle's q."""
    torch.manual_seed(3)
    num_tokens = 2 * GROUP_TOKENS + 1
    flat = torch.randn(
        (num_tokens - 1) * stride + vocab_size, dtype=torch.bfloat16, device=DEV
    )
    base = flat.as_strided((num_tokens, vocab_size), (stride, 1))
    _, prev_ids, w1, w2 = tables(num_tokens, vocab_size, MARKOV_RANK, seed=31)
    temperatures, greedy, seed = draft_args(num_tokens)
    q_row_base = torch.arange(num_tokens, dtype=torch.int32, device=DEV)
    runs = []
    for base_logits in (base, base.contiguous()):
        store = empty_store(num_tokens, 1024)
        out, logits = sample(
            base_logits,
            prev_ids,
            w1,
            w2,
            store,
            q_row_base,
            0,
            temperatures,
            greedy,
            seed,
        )
        runs.append((store, out, logits))
    (store, out, logits), (contiguous, *contiguous_results) = runs
    for strided_result, contiguous_result in zip(
        (*store, out, logits), (*contiguous, *contiguous_results)
    ):
        assert torch.equal(strided_result, contiguous_result)
    ref = markov_logits_reference(base.contiguous(), prev_ids, w1, w2)
    torch.testing.assert_close(logits, ref, rtol=1e-6, atol=1e-5)
    _assert_tokens(
        store,
        q_row_base,
        0,
        out,
        logits,
        temperatures,
        filters(num_tokens),
        1024,
        seed,
    )


@pytest.mark.parametrize(
    "vocab_size, markov_rank",
    [
        (3 * 2**19, MARKOV_RANK),
        (2**21 + 37, 512),
        (9 * 2**19, MARKOV_RANK),
        (2**20 + 37, 1031),
    ],
    ids=["1.5M", "2M_odd", "4.5M", "1M_streamed"],
)
def test_vocabs_past_one_launch_store_the_oracles_q(vocab_size, markov_rank):
    """Vocabularies whose tokens split past one launch's units and head blocks
    (a CTA a token, its heads merged a wave's blocks a trip past `MAX_BLOCKS`,
    `head_block_limit`), and tables past 2 GiB read from 64-bit
    bases (`TABLE_OFFSET_BYTES`): at 2M ids and rank 512 resident, at 1M ids
    and the odd rank 1031 streamed (each lane's ``W1[prev]`` loads its own).
    The planes hold the Markov logits and every stored token is the oracle's
    q; a greedy token and a token without a store row draft the token's
    lowest-id max, merged over every head block."""
    num_tokens = GROUP_TOKENS + 1
    base, prev_ids, w1, w2 = tables(num_tokens, vocab_size, markov_rank, seed=13)
    tables_int64_base = w2.numel() * w2.element_size() >= TABLE_OFFSET_BYTES
    assert tables_int64_base == (markov_rank in (512, 1031))
    temperatures, greedy, seed = draft_args(num_tokens)
    greedy[::5] = 1
    store = empty_store(num_tokens, 1024)
    q_row_base = torch.arange(num_tokens, dtype=torch.int32, device=DEV)
    q_row_base[3::7] = -1
    token_filters = filters(num_tokens)
    out, logits = sample(
        base,
        prev_ids,
        w1,
        w2,
        store,
        q_row_base,
        0,
        temperatures,
        greedy,
        seed,
        *token_filters,
    )
    ref = markov_logits_reference(base, prev_ids, w1, w2)
    torch.testing.assert_close(logits, ref, rtol=1e-6, atol=1e-5)
    _assert_tokens(
        store,
        q_row_base,
        0,
        out,
        logits,
        greedy_at_eps(temperatures, greedy),
        token_filters,
        1024,
        seed,
    )


def test_unsupported_weights_raise_rather_than_drafting_off_the_global_rng():
    num_tokens, vocab_size, dtype = 4, 64, torch.float32
    base, prev_ids, w1, w2 = tables(num_tokens, vocab_size, MARKOV_RANK)
    temperatures, greedy, seed = draft_args(num_tokens)
    with pytest.raises(ValueError, match="cannot run"):
        sample(
            base,
            prev_ids,
            w1.to(dtype),
            w2.to(dtype),
            empty_store(num_tokens, 8),
            torch.arange(num_tokens, dtype=torch.int32, device=DEV),
            0,
            temperatures,
            greedy,
            seed,
        )


def test_the_block_sampler_chains_the_op_through_its_bound_buffers():
    """K3's sampled block, Kimi-K3's `sample_block`: position k
    drafts from x_{k-1} into row base + k, with the per-token inputs sliced to
    the running batch and the noise counter strided by the buffers' max batch,
    exactly as calling the op directly."""
    from types import SimpleNamespace

    from atom.models.dspark_draft import DraftSampling, DSparkMarkovHead
    from atom.models.kimi_k3_dspark import KimiK3DSpark

    max_num_tokens, num_tokens, steps, vocab_size, num_q_candidates = 4, 3, 3, 3000, 64
    head = DSparkMarkovHead(vocab_size, MARKOV_RANK).to(DEV, torch.bfloat16)
    torch.manual_seed(19)
    base = torch.randn(num_tokens, steps, vocab_size, device=DEV).to(torch.bfloat16)
    anchors = torch.randint(0, vocab_size, (num_tokens,), dtype=torch.int32, device=DEV)
    temperatures, greedy, seed = draft_args(max_num_tokens, temperature=0.9, step=4)
    top_k, top_p = filters(max_num_tokens)
    top_k[1] = 20
    q_row_base = torch.tensor([6, -1, 0, -1], dtype=torch.int32, device=DEV)
    sampling = DraftSampling(
        q_store=empty_store(3 * steps, num_q_candidates),
        q_row_base=q_row_base,
        seed=seed,
        position_stride=max_num_tokens * vocab_size,
        work=poisoned_work(
            max_num_tokens,
            vocab_size,
            head.markov_w1.weight,
            head.markov_w2.weight,
            base.dtype,
        ),
        temperatures=greedy_at_eps(temperatures, greedy),
        top_k=top_k,
        top_p=top_p,
    )
    model = SimpleNamespace(markov_head=head, draft_sampling=sampling)
    drafts = KimiK3DSpark._sample_block(model, base, anchors, False)

    store = empty_store(3 * steps, num_q_candidates)
    prev_ids = anchors
    for k in range(steps):
        out, _ = sample(
            base[:, k],
            prev_ids,
            head.markov_w1.weight,
            head.markov_w2.weight,
            store,
            q_row_base[:num_tokens],
            k,
            temperatures[:num_tokens],
            greedy[:num_tokens],
            seed,
            top_k[:num_tokens],
            top_p[:num_tokens],
            noise_offset=k * max_num_tokens * vocab_size,
        )
        assert torch.equal(drafts[:, k].long(), out), k
        prev_ids = out
    for bound, direct in zip(sampling.q_store, store):
        assert torch.equal(bound, direct)


def test_the_greedy_block_ignores_the_bound_sampling():
    """K3's ``greedy`` block, the second pass an armed drafter declares:
    the argmax chain whatever ``draft_sampling`` holds, and no q written."""
    from types import SimpleNamespace

    from atom.models.dspark_draft import DraftSampling, DSparkMarkovHead
    from atom.models.kimi_k3_dspark import KimiK3DSpark

    max_num_tokens, num_tokens, steps, vocab_size, num_q_candidates = 4, 3, 3, 3000, 64
    head = DSparkMarkovHead(vocab_size, MARKOV_RANK).to(DEV, torch.bfloat16)
    torch.manual_seed(23)
    base = torch.randn(num_tokens, steps, vocab_size, device=DEV).to(torch.bfloat16)
    anchors = torch.randint(0, vocab_size, (num_tokens,), dtype=torch.int32, device=DEV)
    temperatures, _, seed = draft_args(max_num_tokens, temperature=0.9, step=4)
    top_k, top_p = filters(max_num_tokens)
    sampling = DraftSampling(
        q_store=empty_store(3 * steps, num_q_candidates),
        q_row_base=torch.tensor([6, 3, 0, -1], dtype=torch.int32, device=DEV),
        seed=seed,
        position_stride=max_num_tokens * vocab_size,
        work=poisoned_work(
            max_num_tokens,
            vocab_size,
            head.markov_w1.weight,
            head.markov_w2.weight,
            base.dtype,
        ),
        temperatures=temperatures,
        top_k=top_k,
        top_p=top_p,
    )
    before = [tensor.clone() for tensor in sampling.q_store]
    model = SimpleNamespace(markov_head=head, draft_sampling=sampling)
    drafts = KimiK3DSpark._sample_block(model, base, anchors, True)

    assert torch.equal(drafts, head.sample_block(base, anchors, None))
    for after_tensor, before_tensor in zip(sampling.q_store, before):
        assert torch.equal(after_tensor, before_tensor)
