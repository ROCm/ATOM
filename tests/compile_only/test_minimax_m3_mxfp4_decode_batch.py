# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The MXFP4 index scorer's buffers, against the real AITER build with no GPU. The
caller-owned output of the MXFP4 sparse decode is
tests/gpu/test_minimax_m3_mxfp4_decode_batch.py; which rows the sparse decode runs
is tests/test_minimax_m3_mxfp4_decode_batch.py."""

import types

import pytest
from test_minimax_m3_mxfp4_decode_batch import HEADS

from atom.model_ops.minimax_m3.index_buffers import allocate_index_scorers


@pytest.mark.parametrize("max_bs", [16, 15])
@pytest.mark.parametrize("tbo_decode", [False, True])
def test_the_scorer_buffers_are_one_workspace_and_a_map_per_decode_ubatch(
    monkeypatch, tbo_decode, max_bs
):
    capacity_args = []
    monkeypatch.setattr(
        "aiter.ops.flydsl.minimax_m3_index_score_work_map_capacity",
        lambda *args: capacity_args.append(args) or 100,
        raising=False,
    )
    bound, prefill_rows, max_qlen = 64, 40, 8  # max_qlen: speculative; TBO runs q=1
    config = types.SimpleNamespace(
        max_model_len=bound * 128,
        max_num_batched_tokens=prefill_rows,
        index_cache_dtype="fp4",
        enable_tbo=True,
        enable_tbo_decode=tbo_decode,
    )
    scorers = allocate_index_scorers(
        config, "cpu", max_bs=max_bs, max_qlen=max_qlen, num_idx_heads=HEADS
    )
    main = scorers[""]
    # one workspace for every layer, as tall as the larger of decode rows / a chunk
    cap = HEADS * max(max_bs * max_qlen, prefill_rows) * bound
    assert main.scores.capacity == cap and main.max_block == bound
    assert capacity_args[0] == (max_bs, bound, max_qlen, HEADS)
    if not tbo_decode:  # `enable_tbo` alone is the prefill split: no decode ubatch
        assert set(scorers) == {""} and len(capacity_args) == 1
        return
    first = max_bs // 2  # an odd batch: the second ubatch takes the extra request
    assert [a[0] for a in capacity_args[1:]] == [first, max_bs - first]
    ub = [scorers[n] for n in ("ub0_", "ub1_")]
    # the workspace is the step's (one compute stream); each ubatch has its own map
    assert all(u.scores is main.scores for u in ub)
    assert len({u.work_map.data_ptr() for u in (*ub, main)}) == 3
    # another index cache allocates none: `"" in scorers` is the MXFP4 switch
    config.index_cache_dtype = "fp8"
    assert (
        allocate_index_scorers(config, "cpu", max_bs=4, max_qlen=1, num_idx_heads=1)
        == {}
    )
