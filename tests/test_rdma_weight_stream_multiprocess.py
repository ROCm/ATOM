# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2024-2026 ATOM Project Contributors

"""The RDMA weight stream between real processes, over a real gloo group.

The rest of the receiver's suite stubs the group and replaces dist.broadcast,
so it would not notice a rendezvous that never completes, or a rank layout
that leaves a broadcast one participant short -- each of which hangs every
rank rather than failing. Here the trainer and the receivers are separate
processes (`rdma_weight_stream_multiprocess_harness`), over gloo; the same
streams over RCCL are `gpu.test_rdma_weight_stream_multiprocess`.
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rdma_weight_stream_multiprocess_harness import (
    CLEAN,
    CLEAN_AGAIN,
    ONE_RANK_FAILS,
    ONE_RANK_REFUSES,
    ONE_RANK_STARVED,
    expected,
    streams,
)


@pytest.fixture(scope="module")
def gloo_reports():
    scenarios = (CLEAN, ONE_RANK_FAILS, ONE_RANK_REFUSES, CLEAN_AGAIN)
    return streams(world_size=3, backend="gloo", scenarios=scenarios)


def test_a_stream_lands_on_every_receiver_over_a_real_group(gloo_reports):
    reports = gloo_reports[CLEAN[0]]

    assert reports[0][0] == "sent", reports
    for rank in (1, 2):
        assert reports[rank] == ("written", expected()), reports


@pytest.mark.parametrize(
    ("scenario", "reason"),
    [(ONE_RANK_FAILS, "rejects its first bucket"), (ONE_RANK_REFUSES, "refuses")],
    ids=["fails", "refuses"],
)
def test_a_rank_that_fails_or_refuses_strands_nobody(gloo_reports, scenario, reason):
    """It drains the stream, so the trainer and its peer finish; each rank
    answers for itself, and the engine fences on the one that failed."""
    reports = gloo_reports[scenario[0]]

    assert reports[0][0] == "sent", reports
    assert reports[1] == ("written", expected()), reports
    state, detail = reports[2]
    assert state == "raised" and reason in detail, reports


def test_the_groups_stay_in_step_after_a_rank_drained(gloo_reports):
    reports = gloo_reports[CLEAN_AGAIN[0]]
    for rank in (1, 2):
        assert reports[rank] == ("written", expected()), reports


def test_a_frame_one_rank_cannot_take_is_broken_off_by_every_rank():
    """The rank that could not allocate broke off alone and waited for its
    peer in the vote, while the peer went on into the frame's broadcasts --
    over RCCL, held there until the group timed out."""
    scenarios = (ONE_RANK_STARVED,)
    reports = streams(world_size=3, backend="gloo", scenarios=scenarios)
    reports = reports[ONE_RANK_STARVED[0]]

    state, detail = reports[2]
    assert state == "raised" and "no memory for the second frame" in detail, reports
    state, detail = reports[1]
    assert state == "raised", reports
    assert "not by every rank taking the stream" in detail, reports
