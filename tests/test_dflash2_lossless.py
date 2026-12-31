# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from aiter_stub import atom_under_stubs

from tests.dflash2_reference import install_cpu_references


def selector_model(top_k=16, **attrs):
    """A stand-in for a native DFlash2 draft model's lossless answers
    (`DFlash2Model.lossless_num_q_candidates`, `lossless_draft_unsupported`)."""
    return SimpleNamespace(
        candidate_selector=SimpleNamespace(top_k=top_k),
        lossless_num_q_candidates=lambda: top_k,
        lossless_draft_unsupported=lambda device: None,
        **attrs,
    )


def _state(*, max_num_seqs=3, top_k=16, metadata_buffers=None):
    with atom_under_stubs() as load:
        lossless = load("atom.spec_decode.dflash2_lossless")
    proposer = SimpleNamespace(
        config=SimpleNamespace(max_num_seqs=max_num_seqs),
        draft_tokens_per_seq=7,
        mtp_k=7,
        model=selector_model(top_k),
        device=torch.device("cpu"),
        metadata_buffers={} if metadata_buffers is None else metadata_buffers,
    )
    return lossless.DFlash2Lossless(proposer)


@pytest.mark.parametrize("top_k", [16, 32])
def test_lossless_state_owns_profile_q_rows_and_binds_target(top_k):
    state = _state(max_num_seqs=2, top_k=top_k)
    assert state.q_store.ids.shape == (42, top_k)
    assert state.q_store.probs.dtype == torch.float32
    assert state.ratio_spec is None

    bound = []
    state.bind_target(
        {"temperatures": SimpleNamespace(gpu=torch.ones(2))},
        SimpleNamespace(model=SimpleNamespace(bind_dflash2_sampling=bound.append)),
    )
    assert bound == [state.binding]
    assert state.binding.q_store is state.q_store
    # Token-by-token verify, ids broadcast, no forced acceptance, no race.
    assert state.ratio_spec.block is False
    assert state.ratio_spec.ids_agree is False
    assert state.ratio_spec.synthetic_rates is None
    assert state.ratio_spec.race_armed is False


def test_q_rows_follow_request_identity_across_batch_churn():
    state = _state()

    def stage(req_ids, *, verifies):
        batch = SimpleNamespace(
            req_ids=req_ids,
            temperatures=np.full(len(req_ids), 0.8, dtype=np.float32),
            is_final_chunk=None,
        )
        state.stage(
            batch,
            len(req_ids),
            SimpleNamespace(set_counts=lambda _counts: None),
            drafts_verifiable=True,
            verifies=verifies,
            running_bs=len(req_ids),
        )
        current = state.q_row_base.np[: len(req_ids)].copy()
        previous = (
            state.verify_q_row_base.np[: len(req_ids)].copy() if verifies else None
        )
        return current, previous

    first, _ = stage([11, 29], verifies=False)
    reordered, previous = stage([29, 11], verifies=True)
    assert previous.tolist() == [int(first[1]), int(first[0])]
    assert reordered.tolist() == previous.tolist()

    churned, previous = stage([29, 41], verifies=True)
    assert int(previous[0]) == int(first[1])
    assert int(previous[1]) == -1
    assert int(churned[0]) == int(first[1])
    assert int(churned[1]) >= 0
    assert int(churned[1]) not in {int(first[0]), int(first[1])}


def test_inherited_race_state_stays_unarmed():
    """DSpark's race draft never arms for DFlash2, but the inherited step
    publishes its row bases and reads its state: each name a member of the
    publication (`PublicationGroup.set_counts` raises on any other), nothing raced."""
    buffers = {}
    state = _state(max_num_seqs=2, metadata_buffers=buffers)
    staged = {}

    def set_counts(counts):
        assert counts.keys() <= buffers.keys(), counts.keys() - buffers.keys()
        staged.update(counts)

    state.stage(
        SimpleNamespace(
            req_ids=[3, 5],
            temperatures=np.full(2, 0.8, dtype=np.float32),
            is_final_chunk=None,
        ),
        2,
        SimpleNamespace(set_counts=set_counts),
        drafts_verifiable=True,
        verifies=True,
        running_bs=2,
    )
    assert staged["draft_race_row_base"] is None
    assert staged["draft_verify_race_row_base"] is None
    assert staged["draft_noise_stream_ids"] == 2
    assert state.race_work is None and not state.staging.verify_races
    # The step's verify carries no race fixup where the race is not armed.
    state.bind_target(
        {"temperatures": SimpleNamespace(gpu=torch.ones(2))},
        SimpleNamespace(model=SimpleNamespace(bind_dflash2_sampling=lambda _: None)),
    )
    step = state.verify_inputs(
        2, SimpleNamespace(temperatures=None, top_ks=None, top_ps=None)
    )
    assert step.race is None
    assert step.ratio.block is False and step.ratio.synthetic_rates is None
    state.clear_destinations()
    assert state.q_row_base.np.tolist() == [-1, -1]
    assert state.race_row_base.gpu.tolist() == [-1, -1]


def _arm(monkeypatch, *, torch_dtype=torch.bfloat16, arch="gfx950"):
    """`DFlash2Lossless.arm` with the flag set, on an engine whose LM head
    emits ``torch_dtype`` logits on GPU ``arch``: ``(module, state or None)``.
    The draft has no Markov head: only the engine's checks may refuse it."""
    with atom_under_stubs() as load:
        lossless = load("atom.spec_decode.dflash2_lossless")
        dspark_lossless = load("atom.spec_decode.dspark_lossless")
    monkeypatch.setenv("ATOM_SPEC_LOSSLESS_SAMPLING", "1")
    monkeypatch.delenv("ATOM_ENABLE_RELAXED_MTP", raising=False)
    monkeypatch.setattr(dspark_lossless, "AITER_TOPK_TOPP_AVAILABLE", True)
    monkeypatch.setattr(dspark_lossless, "get_pcp_world_size", lambda: 1)
    monkeypatch.setattr(dspark_lossless, "get_gfx_runtime", lambda: arch)
    proposer = SimpleNamespace(
        config=SimpleNamespace(
            max_num_seqs=2,
            torch_dtype=torch_dtype,
            kv_transfer_config=None,
            enable_rapidserve=False,
            disagg_is_decode=False,
            pipeline_parallel_size=1,
            enable_mixed_prefill_decode=False,
        ),
        speculative_config=SimpleNamespace(
            synthetic_acceptance_rates=None,
            block_drafter_profile=SimpleNamespace(draft_block_has_anchor=False),
        ),
        is_block_drafter=True,
        draft_tokens_per_seq=7,
        mtp_k=7,
        model=selector_model(
            16,
            supports_lossless_draft=True,
            lossless_unpins_greedy_admission=False,
        ),
        device=torch.device("cpu"),
        metadata_buffers={},
    )
    return lossless, lossless.DFlash2Lossless.arm(proposer)


def test_arming_takes_bf16_logits_on_an_implemented_gpu(monkeypatch):
    lossless, state = _arm(monkeypatch)
    assert isinstance(state, lossless.DFlash2Lossless)


@pytest.mark.parametrize(
    "case, match",
    [
        ({"torch_dtype": torch.float16}, "verifies bf16 logits only"),
        (
            {"arch": "gfx1201"},
            "has kernels for gfx942, gfx950, gfx1250 only; this GPU is gfx1201",
        ),
    ],
    ids=["fp16-logits", "arch"],
)
def test_what_the_verify_does_not_take_keeps_the_greedy_pair(
    monkeypatch, caplog, case, match
):
    """Logits the ratio verify cannot read, or a GPU its kernels do not run
    on, refuse DFlash2 as they do DSpark (`lossless_unsupported_reason`):
    a warning, and the greedy pair kept."""
    with caplog.at_level("WARNING"):
        _, state = _arm(monkeypatch, **case)
    assert state is None
    assert match in caplog.text


@pytest.mark.parametrize("top_k", [16, 32])
def test_arm_ratio_compiles_the_verify_at_the_stores_q_width(monkeypatch, top_k):
    """The chain's builds are keyed by the q rows' width: DFlash2's store
    keeps its selector's top-k, so `arm_ratio` compiles at the width the
    runner reads from that store, and no serving verify compiles."""
    with atom_under_stubs() as load:
        rs = load("atom.model_ops.rejection_sampler")
    warmed = []
    monkeypatch.setattr(rs, "warmup_ratio_verify", lambda *args: warmed.append(args))
    # The scratch's layout asks the GPU target: a stand-in on the CPU job.
    monkeypatch.setattr(rs, "ratio_verify_scratch", lambda *args: object())
    state = _state(top_k=top_k)
    rs.RejectionSampler().arm_ratio(
        2,
        7,
        151936,
        torch.bfloat16,
        "cpu",
        rs.RatioVerifySpec(block=False, ids_agree=False),
        num_q_candidates=int(state.q_store.ids.shape[1]),
    )
    ((_, _, warmed_candidates, *_),) = warmed
    assert warmed_candidates == top_k


def test_request_proposal_and_support_ignore_unrelated_staging_steps(monkeypatch):
    with atom_under_stubs() as load:
        selector = load("atom.models.dflash2.selector")
        DFlash2Lossless = load("atom.spec_decode.dflash2_lossless").DFlash2Lossless

    def full_stream_boundary(
        probabilities, _ids, noise_stream_ids, draw_counter_positions, out
    ):
        folded = noise_stream_ids ^ (noise_stream_ids >> 32) ^ draw_counter_positions
        uniforms = ((folded & 0xFFFF).float() + 0.5) / 65536.0
        chosen = torch.searchsorted(
            probabilities.cumsum(-1), uniforms[:, None], right=False
        ).squeeze(-1)
        out.copy_(chosen.to(torch.int32))

    install_cpu_references(monkeypatch, selector, draw=full_stream_boundary)
    proposer = SimpleNamespace(
        config=SimpleNamespace(max_num_seqs=4),
        draft_tokens_per_seq=7,
        mtp_k=7,
        model=selector_model(16),
        device=torch.device("cpu"),
        metadata_buffers={},
    )
    state = DFlash2Lossless(proposer)
    state.bind_target(
        {"temperatures": SimpleNamespace(gpu=torch.full((4,), 0.8))},
        SimpleNamespace(
            model=SimpleNamespace(bind_dflash2_sampling=lambda _binding: None)
        ),
    )

    class Group:
        def set_counts(self, _counts):
            pass

    epoch = 0

    def stage(req_ids, *, drafts=True):
        nonlocal epoch
        # The proposal stream must ignore this global staging epoch. Use int64
        # here so a stale shift/xor dependency cannot be hidden by int32 overflow.
        state.seed = SimpleNamespace(np=np.asarray([epoch], dtype=np.int64))
        epoch += 1
        state.stage(
            SimpleNamespace(
                req_ids=req_ids,
                temperatures=np.full(len(req_ids), 0.8, dtype=np.float32),
                is_final_chunk=None,
            ),
            len(req_ids),
            Group(),
            drafts_verifiable=drafts,
            verifies=False,
            running_bs=len(req_ids),
        )
        for buffer in (state.noise_stream_ids, state.q_row_base):
            buffer.gpu[: len(req_ids)].copy_(
                torch.from_numpy(buffer.np[: len(req_ids)])
            )

    def publish(req_ids):
        stage(req_ids)
        state.staging.consume()
        state.binding.draw_counter_positions[: len(req_ids)].copy_(
            torch.stack(
                [torch.arange(7, dtype=torch.int64) + req_id * 10 for req_id in req_ids]
            )
        )
        candidates = torch.stack(
            [
                torch.arange(7 * 16, dtype=torch.int64).view(7, 16) + req_id * 1000
                for req_id in req_ids
            ]
        )
        edges = torch.stack(
            [
                torch.arange(7 * 16 * 16, dtype=torch.float32).view(7, 16, 16)
                * (req_id + 1)
                / 1000
                for req_id in req_ids
            ]
        )
        path = state.binding.sample_and_publish(candidates, edges)
        result = {}
        for row, req_id in enumerate(req_ids):
            base = int(state.q_row_base.np[row])
            result[req_id] = (
                int(state.noise_stream_ids.np[row]),
                path.token_ids[row].clone(),
                tuple(tensor[base : base + 7].clone() for tensor in state.q_store),
            )
        return result

    first = publish([11, 29])
    stage([101])
    state.staging.consume()
    stage([202], drafts=False)  # dummy/align-only stage still advances its epoch
    state.staging.consume()
    reordered = publish([29, 11])

    for req_id in (11, 29):
        assert reordered[req_id][0] == first[req_id][0]
        torch.testing.assert_close(reordered[req_id][1], first[req_id][1])
        for actual, expected in zip(reordered[req_id][2], first[req_id][2]):
            torch.testing.assert_close(actual, expected)


def test_sampled_dflash_ratio_path_logs_first_runtime_hit(caplog):
    with atom_under_stubs() as load:
        StepSampling = load("atom.model_ops.rejection_sampler").StepSampling
    state = _state(max_num_seqs=2)
    state.bind_target(
        {"temperatures": SimpleNamespace(gpu=torch.ones(2))},
        SimpleNamespace(
            model=SimpleNamespace(bind_dflash2_sampling=lambda _binding: None)
        ),
    )

    class Group:
        def set_counts(self, _counts):
            pass

    state.stage(
        SimpleNamespace(
            req_ids=[1],
            temperatures=np.asarray([0.8], dtype=np.float32),
            is_final_chunk=None,
        ),
        1,
        Group(),
        drafts_verifiable=True,
        verifies=True,
        running_bs=1,
    )
    with caplog.at_level("INFO"):
        sampling = StepSampling(torch.ones(1), None, None, False, False, False)
        state.verify_inputs(1, sampling)
        state.verify_inputs(1, sampling)
    assert caplog.messages.count("DFlash2 sparse-q ratio verification active") == 1
