# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from aiter_stub import atom_under_stubs


def _state(*, max_num_seqs=3, top_k=16, metadata_buffers=None):
    with atom_under_stubs() as load:
        lossless = load("atom.spec_decode.dflash2_lossless")
    proposer = SimpleNamespace(
        config=SimpleNamespace(max_num_seqs=max_num_seqs),
        draft_tokens_per_seq=7,
        model=SimpleNamespace(candidate_selector=SimpleNamespace(top_k=top_k)),
        device=torch.device("cpu"),
        metadata_buffers={} if metadata_buffers is None else metadata_buffers,
    )
    return lossless.DFlash2Lossless(proposer)


@pytest.mark.parametrize("top_k", [16, 32])
def test_lossless_state_owns_profile_q_rows_and_binds_target(top_k):
    state = _state(max_num_seqs=2, top_k=top_k)
    assert state.q_store.ids.shape == (42, top_k)
    assert state.q_store.probs.dtype == torch.float32
    assert state.block_verify is False

    bound = []
    state.bind_target(
        {"temperatures": SimpleNamespace(gpu=torch.ones(2))},
        SimpleNamespace(model=SimpleNamespace(bind_dflash2_sampling=bound.append)),
    )
    assert bound == [state.binding]
    assert state.binding.q_store is state.q_store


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
    assert staged["dflash_request_seeds"] == 2
    assert state.race_work is None and not state.staging.verify_races
    # A no-op where the race is not armed: it reads none of its arguments.
    state.after_ratio_verify(None, None, None, None, None, None, None)
    state.clear_destinations()
    assert state.q_row_base.np.tolist() == [-1, -1]
    assert state.race_row_base.gpu.tolist() == [-1, -1]
