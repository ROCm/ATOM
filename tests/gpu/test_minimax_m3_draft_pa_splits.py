# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""``sparse_pa_per_row(max_context_length=)`` on gfx1250: the window-sized split
gives the legacy split's attention up to the merge order. How the bound sizes the
split is tests/test_minimax_m3_draft_pa_splits.py."""

import pytest
import torch


@pytest.mark.arch("gfx1250")  # the draft's FlyDSL PA decode runs on gfx1250
@pytest.mark.parametrize("rows", [7, 14])
def test_window_split_is_the_legacy_attention_up_to_merge_order(monkeypatch, rows):
    # Imported here: base_attention's AITER Triton imports probe the GPU's arch.
    from aiter import dtypes

    from atom.model_ops import base_attention
    from atom.model_ops.minimax_m3 import sparse_attn

    monkeypatch.setattr(base_attention.envs, "ATOM_PA_FLYDSL", True)
    torch.manual_seed(rows)
    dev, pages, window = "cuda", 4096, 2048
    q = torch.randn(rows, 8, 128, device=dev, dtype=torch.bfloat16)
    k = (torch.randn(pages, 1, 8, 16, 16, device=dev) / 4).to(dtypes.fp8)
    v = (torch.randn(pages, 1, 1, 128, 16, device=dev) / 4).to(dtypes.fp8)
    scale = torch.rand(pages, 1, 16, device=dev) + 0.5
    width = (window + 16 + 7 + 15) // 16
    bt = torch.randint(0, pages, (rows, width), dtype=torch.int32, device=dev)
    lens = torch.randint(
        window - 15, window + 8, (rows,), dtype=torch.int32, device=dev
    )
    outs = []
    for bound in (None, window + 16 + 7):
        out = torch.empty_like(q)
        sparse_attn.sparse_pa_per_row(
            q, k, v, bt, lens, 1, 128**-0.5, out, scale, scale,
            max_context_length=bound,
        )  # fmt: skip
        outs.append(out.float())
    legacy, split = outs
    assert torch.isfinite(split).all()
    # bf16 outputs of the same attention summed in another order
    assert (split - legacy).abs().max() <= 2e-2 * legacy.abs().max()
