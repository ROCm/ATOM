# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The TP draft sampling's launch choice (`across_ranks_args`) on the host,
no GPU and no kernel run: ``ATOM_SPEC_LOSSLESS_REPLICATED_TOKENS`` and the
GPU pick the replicated or the owner build and their peer-buffer regions."""

from types import SimpleNamespace

import pytest
import torch

from atom.model_ops.spec_sampling.draft import markov_sample_launch as dms
from atom.model_ops.spec_sampling.draft import markov_sample_plan as plan
from atom.model_ops.spec_sampling.draft import sample_peer_buffer as spb
from atom.model_ops.spec_sampling.draft.markov_logits_and_tile_stats import plane_ids


@pytest.mark.parametrize(
    "env, num_tokens, replicated",
    [
        (None, 8, True),
        (None, 9, False),
        ("0", 1, False),
        ("4", 4, True),
        ("4", 5, False),
    ],
    ids=[
        "default-cap",
        "past-the-buffer",
        "switched-off",
        "lowered-cap",
        "past-lowered-cap",
    ],
)
def test_the_tp_launch_takes_the_build_and_regions_its_switch_says(
    monkeypatch, env, num_tokens, replicated
):
    """`across_ranks_args`, the TP sampling's launch, with no kernel run:
    ``ATOM_SPEC_LOSSLESS_REPLICATED_TOKENS`` picks the owner build and the
    owner regions of the sample peer buffer for a batch past its cap (0: every
    batch), the replicated build and regions up to it; past the buffer's
    `REPLICATED_MAX_TOKENS` the owner launch whatever it says."""
    if env is None:
        monkeypatch.delenv("ATOM_SPEC_LOSSLESS_REPLICATED_TOKENS", raising=False)
    else:
        monkeypatch.setenv("ATOM_SPEC_LOSSLESS_REPLICATED_TOKENS", env)
    monkeypatch.setattr(spb, "_runtime_arch", lambda: "gfx950")
    spb.replicated_launch_cap.cache_clear()
    built = []

    def build(is_int64, keys, tp_size, replicated_build):
        built.append(replicated_build)
        return "launcher"

    monkeypatch.setattr(dms, "build_across_ranks", build)
    monkeypatch.setattr(plan, "unit_keys", lambda inputs, plane_shard_bits: 8)
    monkeypatch.setattr(dms, "_plane_args", lambda inputs: ())
    monkeypatch.setattr(dms, "_token_args", lambda inputs: ())
    monkeypatch.setattr(dms, "resident_ctas", lambda args, device_index: 1 << 20)
    tp_size, max_num_tokens, num_plane_ids = 4, 64, plane_ids(129280 // 8)
    inputs = SimpleNamespace(
        keys=torch.empty(1, num_plane_ids),
        out=torch.empty(num_tokens, 1, dtype=torch.int32),
    )
    work = SimpleNamespace(
        sample_peer_bases=torch.zeros(tp_size, dtype=torch.int64),
        staging=torch.empty(max_num_tokens, 1),
        sample_bytes=torch.empty(1),
        sample_launch_counts=torch.empty(1),
    )
    try:
        args = dms.across_ranks_args(inputs, work, tp_rank=1)
    finally:
        spb.replicated_launch_cap.cache_clear()
    layout = plan.sample_layout(max_num_tokens, num_plane_ids, tp_size)
    owner = (layout.q_row_flags_offset, layout.q_rows_offset)
    replicated_regions = (layout.replicated_flags_offset, layout.replicated_rows_offset)
    assert owner != replicated_regions
    # (launcher, num_tokens, sample bytes, peer bases, tp_rank, launch counts,
    # flags, candidates, rows, claims, grid): the plane and token arguments
    # stubbed out above
    assert args[0] == "launcher" and args[1] == num_tokens and args[4] == 1
    assert built == [replicated]
    assert (args[6], args[8]) == (replicated_regions if replicated else owner)
    assert (args[7], args[9]) == (layout.candidates_offset, layout.claims_offset)
