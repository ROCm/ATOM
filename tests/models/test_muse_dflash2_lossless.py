# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""CPU coverage for Muse Spark DFlash2 lossless probabilistic draft sampling
(`ATOM_SPEC_LOSSLESS_SAMPLING`): arming and the q store width, the eager
`CandidateSelector.sample_path` reference (sorted q rows, softmax, zero-mass
guarded inverse-CDF, greedy/pad rows untouched), the `_walk_sampled_kernel` on
the CPU Triton emulator, `MuseSparkForConditionalGeneration.compute_logits`
(local softcap + bf16 all-gather), the `MonoDecodeModel` / `MonoDraftModel`
compatibility, and the verify scratch's `num_q_candidates` plumbing.
"""

from types import SimpleNamespace

import pytest
import torch
import triton_cpu_emulator as emu
from aiter_stub import atom_without_aiter
from torch import nn

VOCAB = 32
HIDDEN = 4
RANK = 2
TOP_K = 4
MAX_BS = 4
MTP_K = 3


@pytest.fixture(scope="module")
def m():
    with atom_without_aiter() as load:
        yield SimpleNamespace(
            dflash2=load("atom.models.muse_spark.dflash2"),
            draft_walk=load("atom.models.muse_spark.draft_walk"),
            draft=load("atom.models.dspark_draft"),
            lossless=load("atom.spec_decode.dspark_lossless"),
            model=load("atom.models.muse_spark.model"),
            sparse_q_store=load("atom.model_ops.spec_sampling.sparse_q_store"),
            rejection=load("atom.model_ops.rejection_sampler"),
            verify=load("atom.model_ops.spec_sampling.verify.ratio_verify"),
            verify_step=load("atom.model_ops.spec_sampling.verify.verify_step"),
            utils=load("atom.utils"),
            runner=load("atom.model_engine.model_runner"),
            mono_dispatch=load("atom.models.muse_spark.mono._dispatch"),
            draft_dispatch=load("atom.models.muse_spark.mono.draft.dispatch"),
            capture=load("atom.models.muse_spark.mono.host.capture"),
            v2_lm_head=load("atom.models.muse_spark.mono.v2.lm_head"),
            v2_runner=load("atom.models.muse_spark.mono.v2.runner"),
            sampling_params=load("atom.sampling_params"),
        )


def _selector(m, *, vocab=VOCAB, hidden=HIDDEN, rank=RANK, top_k=TOP_K, seed=0):
    sel = m.dflash2.CandidateSelector(
        hidden_size=hidden,
        vocab_size=vocab,
        state_rank=rank,
        top_k=top_k,
        dtype=torch.bfloat16,
    )
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        sel.predecessor_codebook.copy_(
            torch.randn(vocab, rank, generator=g).to(torch.bfloat16)
        )
        sel.successor_codebook.copy_(
            torch.randn(vocab, rank, generator=g).to(torch.bfloat16)
        )
        sel.hidden_projection.weight.copy_(
            torch.randn(rank, hidden, generator=g).to(torch.bfloat16)
        )
    return sel


def _candidates(b, t, k, vocab=VOCAB, seed=1):
    g = torch.Generator().manual_seed(seed)
    rows = []
    for _ in range(b * t):
        rows.append(torch.randperm(vocab, generator=g)[:k].to(torch.int64))
    return torch.stack(rows).view(b, t, k)


def _store(m, num_rows, qk, *, sentinel=True):
    store = m.sparse_q_store.SparseQStore.allocate(num_rows, qk, "cpu")
    if sentinel:
        store.ids.fill_(-7)
        store.probs.fill_(-1.0)
        store.meta.fill_(-1)
    return store


def _sampling(m, store, *, q_row_base, temperatures, seed=5, max_bs=MAX_BS):
    base = torch.full((max_bs,), -1, dtype=torch.int32)
    base[: len(q_row_base)] = torch.tensor(q_row_base, dtype=torch.int32)
    temps = torch.zeros(max_bs, dtype=torch.float32)
    temps[: len(temperatures)] = torch.tensor(temperatures, dtype=torch.float32)
    return SimpleNamespace(
        q_store=store,
        q_row_base=base,
        temperatures=temps,
        seed=torch.tensor([seed], dtype=torch.int32),
    )


def _scores(selector, cand, unary, hidden, anchor, path=None):
    """The selector's transition scores [B, T, K] along ``path`` (or the
    greedy path when None), independently of the walk under test."""
    b, t, k = cand.shape
    proj = selector.hidden_projection(hidden.reshape(b * t, hidden.shape[-1])).view(
        b, t, -1
    )
    out = torch.empty(b, t, k, dtype=torch.float32)
    for bi in range(b):
        p = int(anchor[bi])
        for ti in range(t):
            cid = cand[bi, ti].to(torch.int64)
            prow = selector.predecessor_codebook[p]
            ctx = (prow.float() * proj[bi, ti].float()).to(torch.bfloat16).float()
            succ = selector.successor_codebook[cid].float()
            score = unary[bi, ti].float() + torch.einsum("r,kr->k", ctx, succ)
            out[bi, ti] = score
            if path is not None:
                p = int(path[bi, ti])
                continue
            best = score.max()
            tied = score == best
            top_u = unary[bi, ti].masked_fill(~tied, float("-inf")).max()
            tied = tied & (unary[bi, ti] == top_u)
            p = int(cid.masked_fill(~tied, (1 << 63) - 1).min())
    return out


# ---- arming and the q store contract -------------------------------------------------


class _MuseDraft:
    """The `MuseSparkDFlash2` arming surface, built without loading weights."""

    def __init__(self, m, *, top_k=TOP_K, rank=RANK):
        model = object.__new__(m.dflash2.MuseSparkDFlash2)
        nn.Module.__init__(model)
        model.vocab_size = VOCAB
        model.draft_block_has_anchor = True
        model.candidate_selector = _selector(m, top_k=top_k, rank=rank)
        model.draft_sampling = None
        self.model = model


def _drafter(model, *, draft_tokens_per_seq=MTP_K + 1, mtp_k=MTP_K):
    return SimpleNamespace(
        config=SimpleNamespace(
            max_num_seqs=MAX_BS,
            torch_dtype=torch.bfloat16,
            tensor_parallel_size=8,
            pipeline_parallel_size=1,
            kv_transfer_config={},
            enable_rapidserve=False,
            disagg_is_decode=False,
            enable_mixed_prefill_decode=False,
        ),
        speculative_config=SimpleNamespace(synthetic_acceptance_rates=None),
        mtp_k=mtp_k,
        draft_tokens_per_seq=draft_tokens_per_seq,
        uses_confidence_schedule=False,
        device=torch.device("cpu"),
        model=model,
        metadata_buffers={},
        runner=SimpleNamespace(rank=0),
    )


@pytest.mark.parametrize("override", [None, "0", "1"])
def test_muse_dflash2_arms_lossless_with_a_16_wide_q_store(m, monkeypatch, override):
    """DFlash2's 7 drafts x 16 candidates: the store is sized by proposed
    count (mtp_k = 7) x top_k = 16 with either verification rule. No Markov
    work buffers or race are needed."""
    if override is None:
        monkeypatch.delenv("ATOM_SPEC_BLOCK_VERIFY", raising=False)
    else:
        monkeypatch.setenv("ATOM_SPEC_BLOCK_VERIFY", override)
    monkeypatch.setenv("ATOM_SPEC_LOSSLESS_SAMPLING", "1")
    monkeypatch.setattr(m.lossless, "AITER_TOPK_TOPP_AVAILABLE", True)
    monkeypatch.setattr(m.lossless, "get_gfx_runtime", lambda: "gfx950")
    monkeypatch.setattr(m.lossless, "get_pcp_world_size", lambda: 1)

    cls = m.dflash2.MuseSparkDFlash2
    assert cls.supports_lossless_draft is True
    assert cls.lossless_block_verify is False

    muse = _MuseDraft(m, top_k=16)
    model = muse.model
    assert model.lossless_num_q_candidates() == 16
    assert model.lossless_draft_unsupported(torch.device("cpu")) is None

    drafter = _drafter(model)
    assert m.lossless.lossless_unsupported_reason(drafter) is None
    armed = m.lossless.DSparkLossless.arm(drafter)
    assert isinstance(armed, m.lossless.DSparkLossless)
    assert armed.q_store.ids.shape == (2 * MAX_BS * MTP_K, 16)
    assert armed.q_store.probs.shape == (2 * MAX_BS * MTP_K, 16)
    assert armed.q_store.meta.shape == (2 * MAX_BS * MTP_K, 2)
    assert armed.staging.slots.rows_per_slot == MTP_K

    forward_vars = {
        name: SimpleNamespace(gpu=torch.full((MAX_BS,), v, dtype=dt))
        for name, v, dt in (
            ("temperatures", 1.0, torch.float32),
            ("top_ks", -1, torch.int32),
            ("top_ps", 1.0, torch.float32),
        )
    }
    armed.bind_target(forward_vars, drafter)
    assert armed.ratio_spec.block is (override == "1")
    assert armed.ratio_spec.ids_agree is False
    assert armed.ratio_spec.race_armed is False
    assert armed.ratio_spec.synthetic_rates is None
    assert armed.race_work is None and armed.race_verify is None
    assert model.draft_sampling.work == ()
    assert model.draft_sampling.race is None
    assert model.draft_sampling.q_store is armed.q_store
    assert model.draft_sampling.q_row_base is armed.q_row_base.gpu
    assert model.lossless_sample_shard() is None
    # The store width follows the selector's top_k.
    assert model.lossless_num_q_candidates() == int(model.candidate_selector.top_k)


def test_default_draft_model_hooks_keep_the_vocab_wide_q_store(m, monkeypatch):
    """A draft model that inherits no override keeps the 1024-wide (or vocab)
    default via `DSparkDraftModel.lossless_num_q_candidates`."""
    base = m.draft.DSparkDraftModel
    model = object.__new__(base)
    nn.Module.__init__(model)
    model.vocab_size = VOCAB
    assert model.lossless_num_q_candidates() == min(1024, VOCAB)


def test_dspark_lossless_arm_still_checks_proposed_width_for_anchor_blocks(
    m, monkeypatch
):
    """An anchor block whose proposed count is not mtp_k is refused; the 8-row
    block width with draft_block_has_anchor=True and mtp_k=7 is accepted."""
    monkeypatch.setenv("ATOM_SPEC_LOSSLESS_SAMPLING", "1")
    monkeypatch.setattr(m.lossless, "AITER_TOPK_TOPP_AVAILABLE", True)
    monkeypatch.setattr(m.lossless, "get_gfx_runtime", lambda: "gfx950")
    monkeypatch.setattr(m.lossless, "get_pcp_world_size", lambda: 1)
    muse = _MuseDraft(m, top_k=16)
    good = _drafter(muse.model)
    assert m.lossless.lossless_unsupported_reason(good) is None
    bad = _drafter(muse.model, draft_tokens_per_seq=MTP_K + 1, mtp_k=MTP_K + 1)
    assert "needs the draft block to be as wide as the verify" in (
        m.lossless.lossless_unsupported_reason(bad)
    )


def _arm_environment(m, monkeypatch):
    monkeypatch.setenv("ATOM_SPEC_LOSSLESS_SAMPLING", "1")
    monkeypatch.setattr(m.lossless, "AITER_TOPK_TOPP_AVAILABLE", True)
    monkeypatch.setattr(m.lossless, "get_gfx_runtime", lambda: "gfx950")
    monkeypatch.setattr(m.lossless, "get_pcp_world_size", lambda: 1)


@pytest.mark.parametrize("top_k, rank", [(12, RANK), (TOP_K, 3)])
def test_a_selector_the_fused_walk_cannot_score_is_refused_at_arming(m, top_k, rank):
    """The sampled walk is the fused kernel alone: the eager `sample_path`
    syncs the host per position and cannot be recorded in the block graph."""
    model = _MuseDraft(m, top_k=top_k, rank=rank).model
    reason = model.lossless_draft_unsupported(torch.device("cpu"))
    assert reason is not None and "powers of two" in reason


def test_loaded_codebooks_the_fused_walk_cannot_score_refuse_the_bind(m):
    model = _MuseDraft(m).model
    args = (None, MAX_BS, VOCAB, torch.bfloat16, "cpu", None)
    assert model.allocate_lossless_work(*args) == ()
    selector = model.candidate_selector
    selector.predecessor_codebook.data = selector.predecessor_codebook.data.float()
    assert "bfloat16" in selector.fused_walk_unsupported()
    with pytest.raises(ValueError, match="fused candidate walk"):
        model.allocate_lossless_work(*args)


def test_a_muse_draft_that_cannot_arm_refuses_to_start_instead_of_going_greedy(
    m, monkeypatch
):
    """The API server stops pinning Muse requests greedy once the flag is set
    (`api_server._serves_greedy_sampling`), so a fallback to the greedy pair
    would verify sampled requests by exact match: the engine refuses to start.
    A P/D producer verifies nothing and a draft that does not unpin keeps the
    fallback."""
    _arm_environment(m, monkeypatch)
    monkeypatch.setattr(m.lossless, "AITER_TOPK_TOPP_AVAILABLE", False)
    assert m.dflash2.MuseSparkDFlash2.lossless_unpins_greedy_admission is True
    assert m.draft.DSparkDraftModel.lossless_unpins_greedy_admission is False
    model = _MuseDraft(m, top_k=16).model
    with pytest.raises(ValueError, match="admits this model's requests"):
        m.lossless.DSparkLossless.arm(_drafter(model))
    producer = _drafter(model)
    producer.config.kv_transfer_config = {"kv_role": "kv_producer"}
    assert m.lossless.DSparkLossless.arm(producer) is None
    monkeypatch.setattr(model, "lossless_unpins_greedy_admission", False)
    assert m.lossless.DSparkLossless.arm(_drafter(model)) is None
    monkeypatch.delenv("ATOM_SPEC_LOSSLESS_SAMPLING")
    monkeypatch.setattr(model, "lossless_unpins_greedy_admission", True)
    assert m.lossless.DSparkLossless.arm(_drafter(model)) is None


# ---- CandidateSelector.sample_path ---------------------------------------------------


def test_sample_path_writes_sorted_q_rows_and_matches_the_softmax(m):
    sel = _selector(m, seed=3)
    bsz, steps, k = 2, 3, TOP_K
    cand = _candidates(bsz, steps, k, seed=11)
    unary = torch.randn(bsz, steps, k, generator=torch.Generator().manual_seed(12))
    hidden = torch.randn(
        bsz, steps, HIDDEN, generator=torch.Generator().manual_seed(13)
    ).to(torch.bfloat16)
    anchor = torch.tensor([1, 7], dtype=torch.int64)
    store = _store(m, 2 * MAX_BS * steps, k)
    sampling = _sampling(
        m, store, q_row_base=[0, bsz * steps], temperatures=[1.0, 0.7], seed=9
    )
    out = sel.sample_path(cand, unary, hidden, anchor, sampling)
    assert out.shape == (bsz, steps) and out.dtype == torch.int64
    scores = _scores(sel, cand, unary, hidden, anchor, path=out)
    for bi in range(bsz):
        q_base = int(sampling.q_row_base[bi])
        temp = float(sampling.temperatures[bi])
        for ti in range(steps):
            q_row = q_base + ti
            row_ids = store.ids[q_row, :k]
            assert row_ids.tolist() == sorted(cand[bi, ti].tolist())
            assert (row_ids[1:] > row_ids[:-1]).all()
            probs = store.probs[q_row, :k]
            assert (probs >= 0).all()
            assert torch.isclose(probs.sum(), torch.tensor(1.0), atol=1e-6)
            n, xslot = store.meta[q_row].tolist()
            assert n == k and 0 <= xslot < k
            assert int(row_ids[xslot]) == int(out[bi, ti])
            assert int(out[bi, ti]) in cand[bi, ti].tolist()
            assert probs[xslot] > 0
            # q is the fp32 softmax of the sorted scores at T.
            order = torch.argsort(cand[bi, ti])
            ref_q = torch.softmax(scores[bi, ti][order] / temp, dim=0)
            torch.testing.assert_close(probs, ref_q, atol=1e-6, rtol=1e-5)


def test_sample_path_mixed_batch_greedy_and_pad_rows_take_argmax_and_write_no_q(m):
    sel = _selector(m, seed=4)
    bsz, steps, k = 3, 2, TOP_K
    cand = _candidates(bsz, steps, k, seed=21)
    unary = torch.randn(bsz, steps, k, generator=torch.Generator().manual_seed(22))
    hidden = torch.randn(
        bsz, steps, HIDDEN, generator=torch.Generator().manual_seed(23)
    ).to(torch.bfloat16)
    anchor = torch.tensor([2, 5, 9], dtype=torch.int64)
    store = _store(m, 2 * MAX_BS * steps, k)
    sampling = _sampling(
        m,
        store,
        q_row_base=[0, -1, -1],
        temperatures=[1.0, m.sampling_params.SAMPLER_EPS, 1.0],
        seed=7,
    )
    out = sel.sample_path(cand, unary, hidden, anchor, sampling)
    greedy = sel.greedy_path(cand, unary, hidden, anchor)
    # Row 0 sampled; rows 1 (greedy temperature) and 2 (pad) follow greedy_path
    # exactly; only row 0's q rows are written.
    assert out[1].tolist() == greedy[1].tolist()
    assert out[2].tolist() == greedy[2].tolist()
    written = steps
    assert (store.ids[written:, :] == -7).all()
    assert (store.probs[written:, :] == -1.0).all()
    assert (store.meta[written:] == -1).all()
    assert (store.meta[:written, 0] == k).all()
    # Every written row's emitted id is the stored xslot's id.
    for ti in range(steps):
        xslot = int(store.meta[ti, 1])
        assert int(store.ids[ti, xslot]) == int(out[0, ti])


def test_sample_path_greedy_row_with_a_staged_q_row_writes_nothing(m):
    sel = _selector(m, seed=6)
    bsz, steps, k = 1, 2, TOP_K
    cand = _candidates(bsz, steps, k, seed=31)
    unary = torch.randn(bsz, steps, k, generator=torch.Generator().manual_seed(32))
    hidden = torch.randn(
        bsz, steps, HIDDEN, generator=torch.Generator().manual_seed(33)
    ).to(torch.bfloat16)
    anchor = torch.tensor([4], dtype=torch.int64)
    store = _store(m, 2 * MAX_BS * steps, k)
    sampling = _sampling(m, store, q_row_base=[3], temperatures=[0.0], seed=7)
    out = sel.sample_path(cand, unary, hidden, anchor, sampling)
    greedy = sel.greedy_path(cand, unary, hidden, anchor)
    assert out.tolist() == greedy.tolist()
    assert (store.ids == -7).all() and (store.probs == -1.0).all()
    assert (store.meta == -1).all()


def test_sample_path_low_temperature_never_emits_a_zero_mass_candidate(m):
    """Very low temperatures underflow most q entries to 0; the zero-mass
    guard keeps the inverse-CDF sample on a positive-mass slot."""
    sel = _selector(m, seed=8)
    bsz, steps, k = 1, 4, 8
    cand = _candidates(bsz, steps, k, vocab=VOCAB, seed=41)
    # Steep unary logits: tails underflow at T = 1e-3.
    unary = (
        torch.tensor(
            [[[0.0, -4.0, -8.0, -12.0, -16.0, -20.0, -24.0, -28.0]] * steps],
            dtype=torch.float32,
        )
        .expand(bsz, steps, k)
        .clone()
    )
    hidden = torch.zeros(bsz, steps, HIDDEN, dtype=torch.bfloat16)
    anchor = torch.tensor([0], dtype=torch.int64)
    store = _store(m, 2 * MAX_BS * steps, k)
    sampling = _sampling(m, store, q_row_base=[0], temperatures=[1e-3], seed=3)
    out = sel.sample_path(cand, unary, hidden, anchor, sampling)
    for ti in range(steps):
        probs = store.probs[ti, :k]
        xslot = int(store.meta[ti, 1])
        assert probs[xslot] > 0
        assert int(store.ids[ti, xslot]) == int(out[0, ti])
        assert torch.isclose(probs.sum(), torch.tensor(1.0), atol=1e-6)


def test_sample_path_is_deterministic_per_seed_and_varies_across_seeds(m):
    sel = _selector(m, seed=10)
    bsz, steps, k = 1, 2, 8
    cand = _candidates(bsz, steps, k, seed=51)
    unary = (
        torch.randn(bsz, steps, k, generator=torch.Generator().manual_seed(52)) * 0.5
    )
    hidden = torch.randn(
        bsz, steps, HIDDEN, generator=torch.Generator().manual_seed(53)
    ).to(torch.bfloat16)
    anchor = torch.tensor([3], dtype=torch.int64)

    def run(seed):
        store = _store(m, 2 * MAX_BS * steps, k)
        sampling = _sampling(m, store, q_row_base=[0], temperatures=[1.0], seed=seed)
        out = sel.sample_path(cand, unary, hidden, anchor, sampling)
        return out, store.ids.clone(), store.probs.clone(), store.meta.clone()

    a = run(17)
    b = run(17)
    for x, y in zip(a, b):
        assert torch.equal(x, y)
    firsts = {int(run(seed)[0][0, 0]) for seed in range(32)}
    assert len(firsts) > 1


# ---- Philox ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "counter, key, words",
    [
        ((0, 0, 0, 0), (0, 0), (0x6627E8D5, 0xE169C58D, 0xBC57AC4C, 0x9B00DBD8)),
        (
            (0xFFFFFFFF,) * 4,
            (0xFFFFFFFF,) * 2,
            (0x408F276D, 0x41C83B0E, 0xA20BC7C6, 0x6D5451FD),
        ),
        (
            (0x243F6A88, 0x85A308D3, 0x13198A2E, 0x03707344),
            (0xA4093822, 0x299F31D0),
            (0xD16CFE09, 0x94FDCCEB, 0x5001E420, 0x24126EA1),
        ),
    ],
    ids=["zeros", "ones", "pi"],
)
def test_the_eager_philox_matches_the_random123_known_answers(m, counter, key, words):
    """The CPU emulator test below draws its uniforms from `philox_uniform`,
    the eager reference's own function, so it cannot say they are Triton's
    `tl.rand`'s. These are Random123's published Philox4x32-10 vectors, the
    generator `tl.rand` runs."""
    out = m.draft_walk._philox4x32_10(
        tuple(torch.tensor([c], dtype=torch.int64) for c in counter),
        tuple(torch.tensor([k], dtype=torch.int64) for k in key),
    )
    assert tuple(int(w) for w in out) == words


# ---- _walk_sampled_kernel on the CPU Triton emulator ---------------------------------


def _emulate_sampled_kernel(monkeypatch, walk):
    def _emu_min(x, axis=None):
        x = emu._tensor(x)
        if axis is None:
            return emu._wrap(torch.amin(x))
        return emu._wrap(torch.amin(x, dim=axis))

    def _emu_cumsum(x, axis=0):
        return emu._wrap(torch.cumsum(emu._tensor(x), dim=axis))

    def _emu_rand(seed, offset):
        seed_i = int(emu._tensor(seed).item())
        off = emu._tensor(offset).to(torch.int64)
        return emu._wrap(walk.philox_uniform(seed_i, off))

    monkeypatch.setattr(emu.tl, "min", _emu_min, raising=False)
    monkeypatch.setattr(emu.tl, "cumsum", _emu_cumsum, raising=False)
    monkeypatch.setattr(emu.tl, "rand", _emu_rand, raising=False)
    emu.emulate(monkeypatch, walk, "_walk_sampled_kernel")


def test_walk_sampled_kernel_matches_the_eager_reference_on_cpu_emulator(
    m, monkeypatch
):
    """The production Triton kernel body, emulated on the CPU, writes the same
    drafted path and q rows as `CandidateSelector.sample_path` (greedy rows
    included: argmax, no q write)."""
    walk = m.draft_walk
    _emulate_sampled_kernel(monkeypatch, walk)
    sel = _selector(m, vocab=16, hidden=HIDDEN, rank=RANK, top_k=TOP_K, seed=14)
    bsz, steps, k = 2, 2, TOP_K
    g = torch.Generator().manual_seed(61)
    cand = _candidates(bsz, steps, k, vocab=16, seed=62)
    unary = torch.randn(bsz, steps, k, generator=g) * 0.5
    hidden = torch.randn(bsz, steps, HIDDEN, generator=g).to(torch.bfloat16)
    anchor = torch.tensor([1, 9], dtype=torch.int64)
    q_base = [0, -1]
    temps = [1.0, 0.0]
    seed = 11

    store_ref = _store(m, 2 * MAX_BS * steps, k)
    sampling = _sampling(m, store_ref, q_row_base=q_base, temperatures=temps, seed=seed)
    out_ref = sel.sample_path(cand, unary, hidden, anchor, sampling)

    store_k = _store(m, 2 * MAX_BS * steps, k)
    proj = sel.hidden_projection(hidden.reshape(bsz * steps, hidden.shape[-1])).view(
        bsz, steps, -1
    )
    out_k = walk.candidate_walk_sampled(
        cand,
        unary,
        proj,
        sel.predecessor_codebook.data,
        sel.successor_codebook.data,
        anchor,
        store_k,
        sampling.q_row_base,
        sampling.temperatures,
        sampling.seed,
    )
    assert torch.equal(out_k, out_ref)
    assert torch.equal(store_k.ids[:steps, :k], store_ref.ids[:steps, :k])
    torch.testing.assert_close(
        store_k.probs[:steps, :k], store_ref.probs[:steps, :k], atol=1e-5, rtol=1e-5
    )
    assert torch.equal(store_k.meta[:steps], store_ref.meta[:steps])
    # The greedy row (b=1): no q row written, sentinel preserved.
    assert (store_k.ids[steps:, :] == -7).all()
    assert (store_k.probs[steps:, :] == -1.0).all()
    assert (store_k.meta[steps:] == -1).all()


# ---- the runner hands the verify the q store's width ---------------------------------


def test_arm_lossless_hands_arm_ratio_the_q_store_width(m, monkeypatch):
    """`_arm_lossless` sizes the verify's scratch and warmup at the draft q
    store's own width, the selector's 16 for DFlash2."""
    armed = []
    lossless = SimpleNamespace(
        bind_target=lambda fv, drafter: None,
        ratio_spec=m.verify.RatioVerifySpec(False, False),
        q_store=m.sparse_q_store.SparseQStore.allocate(4 * MAX_BS, 16, "cpu"),
    )
    runner = SimpleNamespace(
        drafter=SimpleNamespace(
            lossless=lossless,
            model=SimpleNamespace(vocab_size=VOCAB),
            mtp_k=MTP_K,
        ),
        forward_vars={
            "top_ks": SimpleNamespace(gpu=torch.zeros(MAX_BS, dtype=torch.int32))
        },
        sampler=SimpleNamespace(keep_ties=lambda t: None),
        rejection_sampler=SimpleNamespace(
            arm_ratio=lambda *a, **k: armed.append((a, k))
        ),
        device="cpu",
        model=nn.Module(),
    )
    config = SimpleNamespace(max_num_seqs=MAX_BS, torch_dtype=torch.bfloat16)
    monkeypatch.setattr(m.runner, "lm_head_vocab_shard_counts", lambda model: (1,))
    m.runner.ModelRunner._arm_lossless(runner, config)
    ((_args, kwargs),) = armed
    assert kwargs["num_q_candidates"] == 16


# ---- verify scratch / arm_ratio num_q_candidates plumbing ----------------------------


def test_arm_ratio_warms_and_sizes_the_scratch_at_the_store_width(m, monkeypatch):
    rs = m.rejection
    sampler = rs.RejectionSampler()
    calls = {"scratch": [], "warmup": []}
    sentinel = SimpleNamespace(work=SimpleNamespace(renorm=None))

    def scratch(*args):
        calls["scratch"].append(args)
        return sentinel

    def warmup(*args):
        calls["warmup"].append(args)

    monkeypatch.setattr(rs, "ratio_verify_scratch", scratch)
    monkeypatch.setattr(rs, "warmup_ratio_verify", warmup)
    sampler.arm_ratio(
        MAX_BS,
        MTP_K,
        VOCAB,
        torch.bfloat16,
        "cpu",
        spec=rs.RatioVerifySpec(False, False),
        num_q_candidates=16,
    )
    assert calls["scratch"] == [(MAX_BS, MTP_K, VOCAB, "cpu", (1,), 16)]
    ((steps, vocab, qk, dtype, scratch_arg, block, shards, synthetic),) = calls[
        "warmup"
    ]
    assert (steps, vocab, qk, dtype, block, shards, synthetic) == (
        MTP_K,
        VOCAB,
        16,
        torch.bfloat16,
        False,
        (1,),
        None,
    )
    assert scratch_arg is sentinel


def test_verify_by_ratio_casts_fp32_logits_to_bf16_before_the_verify(m, monkeypatch):
    rs = m.rejection
    captured = []
    monkeypatch.setattr(rs, "ratio_verify", lambda *args: captured.append(args))
    sampler = rs.RejectionSampler()
    sampler._ratio_scratch = SimpleNamespace(work=SimpleNamespace(renorm=None))
    store = m.sparse_q_store.SparseQStore.allocate(2, 16, "cpu")
    ratio = m.verify.RatioVerifyInputs(
        q_store=store,
        q_row_base=torch.zeros(1, dtype=torch.int32),
        step=1,
        noise_stream_ids=torch.zeros(1, dtype=torch.int64),
        temperatures=torch.ones(1),
        top_ks=None,
        top_ps=None,
    )
    lossless = SimpleNamespace(
        verify_inputs=lambda bs, sampling: m.verify_step.VerifyStep(ratio)
    )
    metadata = SimpleNamespace(
        cu_num_draft_tokens=torch.zeros(1, dtype=torch.int32),
        num_spec_steps=MTP_K,
        input_ids=torch.zeros(MTP_K + 1, dtype=torch.int32),
        target_logits_indices=torch.arange(MTP_K),
        bonus_logits_indices=torch.tensor([MTP_K]),
    )
    sampling = SimpleNamespace(temperatures=torch.ones(1), top_ks=None, top_ps=None)
    logits = torch.zeros(MTP_K + 1, 1, VOCAB, dtype=torch.float32)
    rs.RejectionSampler._verify_by_ratio(sampler, metadata, logits, sampling, lossless)
    (args,) = captured
    verify_logits = args[4]
    assert verify_logits.dtype == torch.bfloat16


# ---- Muse mono compatibility ---------------------------------------------------------


def test_mono_decode_and_draft_routes_still_take_lossless_drafter(m, monkeypatch):
    """Arming lossless does not pull a one-request 8-row block off mono: the
    decode body route and the draft route both still return None; only the
    greedy-only unified step graph refuses (`capture_ready` returns False)."""

    # MonoDecodeModel.route is shape-only: lossless in the drafter does not
    # enter it.
    drafter = SimpleNamespace(lossless=object())
    wrapper = m.mono_dispatch.MonoDecodeModel(nn.Linear(4, 4), drafter=drafter)
    fc = SimpleNamespace(
        context=SimpleNamespace(
            is_draft=False, is_prefill=False, is_dummy_run=False, running_bs=1
        ),
        attn_metadata=SimpleNamespace(max_seqlen_q=8),
        ubatch_slices=None,
    )
    assert wrapper.route(fc, torch.zeros(8, dtype=torch.int32), None, None) is None

    # MonoDraftModel._route: draft_block_has_anchor / lossless do not gate it.
    draft = object.__new__(m.dflash2.MuseSparkDFlash2)
    nn.Module.__init__(draft)
    draft.layers = [
        SimpleNamespace(self_attn=SimpleNamespace(kv=SimpleNamespace(bound=True)))
    ]
    draft_wrapper = m.draft_dispatch.MonoDraftModel(draft, pack=None)
    fc_draft = SimpleNamespace(
        context=SimpleNamespace(is_dummy_run=False, is_prefill=False, running_bs=1),
        attn_metadata=SimpleNamespace(
            slot_mapping=torch.zeros(8, dtype=torch.int64),
            block_tables=torch.zeros((1, 4), dtype=torch.int32),
            context_lens=torch.zeros(1, dtype=torch.int32),
        ),
    )
    monkeypatch.setattr(m.draft_dispatch, "get_forward_context", lambda: fc_draft)
    assert (
        draft_wrapper._route(
            torch.zeros(1, dtype=torch.int32),
            torch.zeros(8, dtype=torch.int64),
            8,
        )
        is None
    )

    # The greedy-only unified step graph turns off: capture_ready refuses a
    # lossless drafter.
    class _V2(m.v2_runner.MuseV2Runner):
        def prepare(self, rows):
            return True

    class _Head(m.v2_lm_head.MuseV2VerifyHead):
        def __init__(self):
            self.verifiers = SimpleNamespace(of=lambda rows: SimpleNamespace())
            self.ids_agree = True
            self.kernel_verify_pub = object()
            self.kernel_lm_head_verify_pub = object()
            self._input_ids = torch.zeros(8, dtype=torch.int32)

        @property
        def mapped_rings_enabled(self):
            return True

        def fused_verify_pub_ready(self, rows, verifier, input_ids):
            return True

    head = _Head()
    v2 = object.__new__(_V2)
    input_ids = torch.zeros(8, dtype=torch.int32)
    runner = SimpleNamespace(
        device=torch.device("cpu"),
        config=SimpleNamespace(dspark=None),
        enforce_eager=False,
        graphs_off=False,
        use_mrope=False,
        sp_mega_moe=None,
        capture_sizes=[1],
        forward_vars={"input_ids": SimpleNamespace(gpu=input_ids)},
    )
    rec = m.capture.StepGraphRecorder(
        runner,
        SimpleNamespace(last_route_was_mono=True),
        SimpleNamespace(),
        SimpleNamespace(
            is_block_drafter=True,
            lossless=object(),
            verify_scheduler=None,
            context_kv_only=False,
            mtp_k=MTP_K,
            draft_tokens_per_seq=MTP_K + 1,
        ),
        shadows=None,
    )
    monkeypatch.setattr(m.capture, "head_input_ids", lambda h: h._input_ids)
    monkeypatch.setattr(m.capture.ring_rt, "mapped_host_rings", lambda h: object())
    assert (
        rec.capture_ready(
            head,
            8,
            v2_runner=v2,
            draft_parts=(object(), object(), object()),
        )
        is False
    )


def test_mono_draft_wrapper_passes_lossless_surface_through(m):
    """`install_mono_draft` wraps the draft after `bind_target`: the wrapper's
    `__getattr__` must expose `draft_sampling`, `head_and_sample` and the
    lossless hooks."""
    muse = _MuseDraft(m, top_k=16)
    inner = muse.model
    inner.draft_sampling = object()
    inner.head_and_sample = lambda *a, **k: "sampled"
    wrapper = m.draft_dispatch.MonoDraftModel(inner, pack=None)
    assert wrapper.supports_lossless_draft is True
    assert wrapper.lossless_block_verify is False
    assert wrapper.draft_sampling is inner.draft_sampling
    assert wrapper.head_and_sample is inner.head_and_sample
    assert wrapper.lossless_num_q_candidates() == 16
    assert wrapper.lossless_sample_shard() is None
    assert wrapper.lossless_draft_unsupported(torch.device("cpu")) is None
    assert (
        wrapper.allocate_lossless_work(None, 4, VOCAB, torch.bfloat16, "cpu", None)
        == ()
    )
    assert wrapper.draft_block_has_anchor is True


def test_sample_path_and_kernel_handle_nan_and_neg_inf_scores_without_zero_q(
    m, monkeypatch
):
    """Degenerate scores (NaN or all -inf) must fall back to a valid one-hot
    q (sum == 1, q[xslot] == 1), never an all-zero q row (top_slot == K)."""
    walk = m.draft_walk
    _emulate_sampled_kernel(monkeypatch, walk)
    sel = _selector(m, vocab=16, hidden=HIDDEN, rank=RANK, top_k=TOP_K, seed=19)
    bsz, steps, k = 2, 2, TOP_K
    cand = _candidates(bsz, steps, k, vocab=16, seed=91)
    unary = torch.zeros(bsz, steps, k, dtype=torch.float32)
    # Row 0: NaN scores; Row 1: all -inf scores.
    unary[0, :, :] = float("nan")
    unary[1, :, :] = float("-inf")
    hidden = torch.zeros(bsz, steps, HIDDEN, dtype=torch.bfloat16)
    anchor = torch.tensor([2, 5], dtype=torch.int64)
    q_base = [0, steps]
    temps = [1.0, 1.0]

    store_ref = _store(m, 2 * MAX_BS * steps, k)
    sampling = _sampling(m, store_ref, q_row_base=q_base, temperatures=temps, seed=23)
    out_ref = sel.sample_path(cand, unary, hidden, anchor, sampling)

    store_k = _store(m, 2 * MAX_BS * steps, k)
    proj = sel.hidden_projection(hidden.reshape(bsz * steps, hidden.shape[-1])).view(
        bsz, steps, -1
    )
    out_k = walk.candidate_walk_sampled(
        cand,
        unary,
        proj,
        sel.predecessor_codebook.data,
        sel.successor_codebook.data,
        anchor,
        store_k,
        sampling.q_row_base,
        sampling.temperatures,
        sampling.seed,
    )
    assert torch.equal(out_k, out_ref)
    for store, out in ((store_ref, out_ref), (store_k, out_k)):
        for b in range(bsz):
            for t in range(steps):
                row = q_base[b] + t
                q = store.probs[row, :k]
                xslot = int(store.meta[row, 1].item())
                assert 0 <= xslot < k
                assert torch.isclose(q.sum(), torch.tensor(1.0), atol=1e-6)
                assert float(q[xslot].item()) == 1.0
                assert int(store.ids[row, xslot].item()) == int(out[b, t].item())


def test_head_and_sample_dispatches_greedy_vs_sampled_and_slices_anchor_block(
    m, monkeypatch
):
    """`MuseSparkDFlash2.head_and_sample` splits `num_draft=8` (anchor + 7)
    to `n_pred=7` selector positions, takes the greedy walk when `greedy=True`
    or `draft_sampling is None`, and takes the sampled walk otherwise (both
    eager and fused dispatch branches)."""
    muse = _MuseDraft(m, top_k=TOP_K)
    model = muse.model
    model._output_multiplier = 1.0
    model._logit_softcap = None
    bsz, num_draft = 2, MTP_K + 1  # 8 (anchor + 7 drafts)
    n_pred = MTP_K  # 7
    fake_logits = torch.randn(
        bsz * n_pred, VOCAB, generator=torch.Generator().manual_seed(97)
    )
    model.lm_head = lambda flat: fake_logits

    seen = []

    class _Sel(nn.Module):
        top_k = TOP_K

        def __init__(self, fused: bool):
            super().__init__()
            self._fused = fused

        def fused_walk_supported(self, h):
            return self._fused

        def greedy_path(
            self, *, candidate_ids, unary_logits, hidden_states, anchor_token_ids
        ):
            seen.append(
                (
                    "greedy",
                    candidate_ids.shape,
                    hidden_states.shape,
                    anchor_token_ids.shape,
                )
            )
            return candidate_ids[:, :, 0]

        def sample_path(
            self, candidate_ids, unary_logits, hidden_states, anchor_token_ids, sampling
        ):
            seen.append(
                (
                    "sampled",
                    candidate_ids.shape,
                    hidden_states.shape,
                    anchor_token_ids.shape,
                    sampling,
                )
            )
            return candidate_ids[:, :, 1]

        def greedy_path_fused(
            self, candidate_ids, unary_logits, hidden_states, anchor_token_ids
        ):
            seen.append(
                (
                    "greedy_fused",
                    candidate_ids.shape,
                    hidden_states.shape,
                    anchor_token_ids.shape,
                )
            )
            return candidate_ids[:, :, 0]

        def sample_path_fused(
            self, candidate_ids, unary_logits, hidden_states, anchor_token_ids, sampling
        ):
            seen.append(
                (
                    "sampled_fused",
                    candidate_ids.shape,
                    hidden_states.shape,
                    anchor_token_ids.shape,
                    sampling,
                )
            )
            return candidate_ids[:, :, 1]

    out = torch.zeros(bsz * num_draft, HIDDEN, dtype=torch.bfloat16)
    anchor = torch.tensor([1, 2], dtype=torch.int64)
    sentinel = object()

    for fused, g_tag, s_tag in (
        (False, "greedy", "sampled"),
        (True, "greedy_fused", "sampled_fused"),
    ):
        model.candidate_selector = _Sel(fused)
        # 1. draft_sampling is None -> greedy path.
        model.draft_sampling = None
        r1, aux1 = model.head_and_sample(out, anchor, num_draft, greedy=False)
        assert aux1 is None and r1.shape == (bsz, n_pred)
        assert seen[-1] == (g_tag, (bsz, n_pred, TOP_K), (bsz, n_pred, HIDDEN), (bsz,))

        # 2. draft_sampling set, greedy=True -> still greedy path.
        model.draft_sampling = sentinel
        r2, aux2 = model.head_and_sample(out, anchor, num_draft, greedy=True)
        assert aux2 is None and torch.equal(r2, r1)
        assert seen[-1][0] == g_tag

        # 3. draft_sampling set, greedy=False -> sampled path with n_pred=7.
        r3, aux3 = model.head_and_sample(out, anchor, num_draft, greedy=False)
        assert aux3 is None and r3.shape == (bsz, n_pred)
        assert seen[-1] == (
            s_tag,
            (bsz, n_pred, TOP_K),
            (bsz, n_pred, HIDDEN),
            (bsz,),
            sentinel,
        )
