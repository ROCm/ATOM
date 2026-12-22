# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2024-2026 ATOM Project Contributors

"""Which logits row gets which constraint, and the state a step leaves behind.

The properties are asserted against the pure-torch references on CPU: a
verification row is constrained as if the drafts before it were accepted, a
carried request starts from the previous forward's state, and the state after
a step counts only the ids it emitted. tests/gpu/test_required_channel_mask.py
then holds the Triton kernels to the references on the GPU.
"""

import torch

from atom.model_ops.required_channel import (
    advance_states_reference,
    constrain_logits_reference,
)
from atom.sampling_params import UNCONSTRAINED, RequiredChannel

V = 64
# after = 10 11 12, opening = 20 21, end ids 2 and 3. States: 0-2 matching
# `after`, 3 forces 20, 4 forces 21, 5 is a `20` the model wrote itself; once
# 20 21 is written either way the channel is open and UNCONSTRAINED.
CH = RequiredChannel(after=(10, 11, 12), opening=(20, 21), opens_at=2, end_ids=(2, 3))
# The same, opened by a lone `20`: no own-start state at all.
CH_OPENS_AT_ONE = RequiredChannel(
    after=(10, 11, 12), opening=(20, 21), opens_at=1, end_ids=(2, 3)
)
NEG_INF = float("-inf")


def _logits(rows):
    return torch.arange(rows * V, dtype=torch.float32).view(rows, V) / 7.0


def _kind(row, original):
    """What happened to one row: untouched, ends banned, or one id forced."""
    if torch.equal(row, original):
        return "free"
    finite = torch.isfinite(row).nonzero().view(-1).tolist()
    if len(finite) == 1:
        (forced,) = finite
        assert row[forced] == original[forced], "a forced logit keeps its value"
        return ("force", forced)
    banned = (~torch.isfinite(row)).nonzero().view(-1).tolist()
    assert banned == list(CH.end_ids)
    assert torch.equal(row[torch.isfinite(row)], original[torch.isfinite(row)])
    return "ban"


def test_decode_rows_follow_their_state():
    states = torch.tensor([0, 2, 3, 4, 5, UNCONSTRAINED], dtype=torch.int32)
    logits = _logits(len(states))
    original = logits.clone()
    base = constrain_logits_reference(CH, states, logits.unsqueeze(1))
    assert base.tolist() == states.tolist()
    kinds = [_kind(logits[i], original[i]) for i in range(len(states))]
    assert kinds == ["ban", "ban", ("force", 20), ("force", 21), "ban", "free"]


def test_a_forced_id_the_model_ruled_out_still_leaves_a_finite_row():
    """All -inf would be a NaN softmax: the forced logit is then 0."""
    logits = _logits(1)
    logits[0, 20] = NEG_INF
    constrain_logits_reference(
        CH, torch.tensor([3], dtype=torch.int32), logits.unsqueeze(1)
    )
    assert torch.isfinite(logits[0]).nonzero().view(-1).tolist() == [20]
    assert logits[0, 20] == 0


def test_verification_rows_walk_the_drafts_before_them():
    """Request 0 starts after `10 11` and drafts `12 20 21`: its rows are
    constrained at states 2, 3, 4, and its bonus row comes after the opening,
    unconstrained. Request 1 has no drafts; request 2 is unconstrained."""
    states = torch.tensor([2, 0, UNCONSTRAINED], dtype=torch.int32)
    # Row layout of the step: request 0 holds rows 0-3, request 1 row 4,
    # request 2 rows 5-6. A row's draft is the input id after it.
    input_ids = torch.tensor([11, 12, 20, 21, 7, 5, 6, 0], dtype=torch.int32)
    target_logits_indices = torch.tensor([0, 1, 2, 5], dtype=torch.int32)
    bonus_logits_indices = torch.tensor([3, 4, 6], dtype=torch.int32)
    cu_num_draft_tokens = torch.tensor([3, 3, 4], dtype=torch.int32)
    logits = _logits(7)
    original = logits.clone()
    constrain_logits_reference(
        CH,
        states,
        logits.unsqueeze(1),
        cu_num_draft_tokens=cu_num_draft_tokens,
        input_ids=input_ids,
        target_logits_indices=target_logits_indices,
        bonus_logits_indices=bonus_logits_indices,
    )
    assert [_kind(logits[r], original[r]) for r in range(7)] == [
        "ban",
        ("force", 20),
        ("force", 21),
        "free",  # request 0's bonus
        "ban",  # request 1's bonus
        "free",
        "free",  # request 2's bonus
    ]


def test_carried_requests_start_from_the_previous_forward():
    """The host's state is a forward stale for a carried request; the GPU's
    copy is not. A request the host caught up with keeps the host's."""
    host = torch.tensor([0, 0, UNCONSTRAINED], dtype=torch.int32)
    carried_from = torch.tensor([1, -1, -1], dtype=torch.int32)
    carried = torch.tensor([UNCONSTRAINED, 3], dtype=torch.int32)
    logits = _logits(3)
    original = logits.clone()
    base = constrain_logits_reference(
        CH,
        host,
        logits.unsqueeze(1),
        carried_from=carried_from,
        carried_states=carried,
    )
    assert base.tolist() == [3, 0, UNCONSTRAINED]
    assert _kind(logits[0], original[0]) == ("force", 20)
    assert _kind(logits[1], original[1]) == "ban"


def test_state_after_a_step_counts_only_emitted_ids():
    base = torch.tensor([1, 0, 4, UNCONSTRAINED], dtype=torch.int32)
    sampled = torch.tensor(
        [[11, 12, -1, -1], [10, -1, -1, -1], [21, 10, 11, 12], [10, 11, 12, -1]],
        dtype=torch.int32,
    )
    assert advance_states_reference(CH, base, sampled).tolist() == [
        3,
        1,
        UNCONSTRAINED,  # the last forced id opens the channel, for good
        UNCONSTRAINED,
    ]
    # A single id per row; `10` after `10` restarts the match rather than
    # dropping it, and a `20` the model writes itself starts the channel's
    # own opening.
    plain = torch.tensor([10, 20, 21, 7], dtype=torch.int32)
    assert advance_states_reference(CH, base, plain).tolist() == [
        1,
        5,
        UNCONSTRAINED,
        UNCONSTRAINED,
    ]
