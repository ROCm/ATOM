# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Focused contracts for DFlash2's lossless sparse-q lifecycle."""

from __future__ import annotations

import types

import numpy as np
import pytest
import torch

from atom.spec_decode import dflash2_lossless


def _proposer(*, max_num_seqs=3, top_k=16):
    model = types.SimpleNamespace(
        supports_dflash2_lossless=True,
        candidate_selector=types.SimpleNamespace(top_k=top_k),
        bind_dflash2_sampling=lambda _binding: None,
    )
    return types.SimpleNamespace(
        config=types.SimpleNamespace(
            max_num_seqs=max_num_seqs,
            pipeline_parallel_size=1,
            enable_mixed_prefill_decode=False,
        ),
        speculative_config=types.SimpleNamespace(
            synthetic_acceptance_rates=None,
        ),
        draft_tokens_per_seq=7,
        mtp_k=7,
        model=model,
        device=torch.device("cpu"),
        metadata_buffers={},
    )


class _Group:
    def __init__(self):
        self.counts = {}

    def set_counts(self, counts):
        self.counts.update(counts)


def _batch(req_ids, temperature=0.8):
    return types.SimpleNamespace(
        req_ids=req_ids,
        temperatures=np.full(len(req_ids), temperature, dtype=np.float32),
        is_final_chunk=None,
    )


def test_lossless_state_owns_profile_topk_q_and_metadata_buffers():
    proposer = _proposer(max_num_seqs=2, top_k=32)
    state = dflash2_lossless.DFlash2Lossless(proposer)

    assert state.q_store.ids.shape == (42, 32)
    assert state.q_store.probs.dtype == torch.float32
    assert state.block_verify is False
    assert {
        "draft_seed",
        "draft_q_row_base",
        "draft_verify_q_row_base",
        "dflash_request_seeds",
    } <= proposer.metadata_buffers.keys()

    bound = []
    proposer.model.bind_dflash2_sampling = bound.append
    state.bind_target(
        {"temperatures": types.SimpleNamespace(gpu=torch.ones(2))},
        proposer.model,
    )
    assert bound == [state.binding]
    assert state.binding.q_store is state.q_store


def test_lossless_stage_uses_request_identity_for_proposal_streams():
    state = dflash2_lossless.DFlash2Lossless(_proposer(max_num_seqs=3))
    group = _Group()

    state.stage(
        _batch([11, 29]),
        2,
        group,
        drafts_verifiable=True,
        verifies=False,
    )

    assert group.counts["dflash_request_seeds"] == 2
    assert state.request_seeds.np[:2].tolist() == [11, 29]
    assert state.q_row_base.np[0] >= 0
    assert state.q_row_base.np[1] >= 0

    first = state.request_seeds.np[:2].copy()
    state.seed.np[0] += 1000
    state.stage(
        _batch([29, 11]),
        2,
        group,
        drafts_verifiable=True,
        verifies=False,
    )
    assert state.request_seeds.np[:2].tolist() == first[::-1].tolist()


def test_q_slots_follow_request_identity_across_batch_churn():
    state = dflash2_lossless.DFlash2Lossless(_proposer(max_num_seqs=3))

    def stage(req_ids, *, verifies):
        state.stage(
            _batch(req_ids),
            len(req_ids),
            _Group(),
            drafts_verifiable=True,
            verifies=verifies,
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


def test_capability_gate_accepts_structural_model(monkeypatch):
    monkeypatch.setenv("ATOM_SPEC_LOSSLESS_SAMPLING", "1")
    monkeypatch.setattr(dflash2_lossless, "AITER_TOPK_TOPP_AVAILABLE", True)
    monkeypatch.setattr(dflash2_lossless, "get_pcp_world_size", lambda: 1)
    proposer = _proposer()

    state = dflash2_lossless.DFlash2Lossless.arm(proposer)

    assert isinstance(state, dflash2_lossless.DFlash2Lossless)


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        (lambda proposer: setattr(proposer, "draft_tokens_per_seq", 3), "full draft"),
        (
            lambda proposer: setattr(
                proposer.config,
                "pipeline_parallel_size",
                2,
            ),
            "support PP",
        ),
        (
            lambda proposer: setattr(
                proposer.config,
                "enable_mixed_prefill_decode",
                True,
            ),
            "mixed prefill",
        ),
    ],
)
def test_capability_gate_rejects_unsupported_runtime(
    monkeypatch,
    mutation,
    message,
):
    monkeypatch.setenv("ATOM_SPEC_LOSSLESS_SAMPLING", "1")
    monkeypatch.setattr(dflash2_lossless, "AITER_TOPK_TOPP_AVAILABLE", True)
    monkeypatch.setattr(dflash2_lossless, "get_pcp_world_size", lambda: 1)
    proposer = _proposer()
    mutation(proposer)

    with pytest.raises(ValueError, match=message):
        dflash2_lossless.DFlash2Lossless.arm(proposer)


def test_missing_native_capability_fails_closed(monkeypatch):
    monkeypatch.setenv("ATOM_SPEC_LOSSLESS_SAMPLING", "1")
    proposer = _proposer()
    proposer.model.supports_dflash2_lossless = False

    with pytest.raises(AssertionError, match="native DFlash2"):
        dflash2_lossless.DFlash2Lossless.arm(proposer)
