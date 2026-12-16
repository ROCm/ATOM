# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""atom/models/deepseek_v41/mono/hi_bands.py on a GPU: the live words staged
inside a CUDA graph. The width plan's CPU tests are in
tests/test_deepseek_v41_mono_hi_band_plan.py."""

import torch

from atom.models.deepseek_v41.mono import hi_bands as B


def test_live_words_staged_in_a_graph():
    widths = B.plan_widths([16, 20, 24], 4, 4, (6,))
    step = torch.zeros(4, dtype=torch.int32, device="cuda")
    lw = B.LiveWords(step, widths)
    lw.stage(24)  # warm
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        lw.stage(20)
    step.zero_()
    g.replay()
    torch.cuda.synchronize()
    assert step.tolist() == [0, 20, 4, 5]
