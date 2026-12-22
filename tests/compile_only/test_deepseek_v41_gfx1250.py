# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The gfx1250 DeepSeek-V4.1 single-launch decode step's per-step sampling
columns (`inputs.static_sampling_columns`), without a GPU: `inputs` writes the
step's metadata through a Triton kernel, so the module needs the stack. The
rest of the step on the CPU: tests/test_deepseek_v41_gfx1250.py."""

import numpy as np

from atom.models.deepseek_v41.mono.gfx1250 import config, inputs
from atom.sampling_params import SAMPLER_EPS, is_greedy


def test_sampling_columns_take_the_runners_greedy_test_and_clamp():
    """A request's greedy flag is `is_greedy`, and a sampled one's inverse
    temperature is the fp32 reciprocal of ModelRunner's clamp, on both sides
    of `SAMPLER_EPS`; greedy requests and rows past the batch read 1."""
    eps = np.float32(SAMPLER_EPS)
    temps = np.array(
        [0.0, 1e-12, eps, np.nextafter(eps, np.float32(1)), 1e-7, 0.7], np.float32
    )
    top_ps = np.full(len(temps), 0.9, np.float32)
    sp = inputs.static_sampling_columns(temps, top_ps)
    rows = len(temps) * config.ROWS_PER_REQ
    clamped = np.maximum(temps, eps).astype(np.float32)
    greedy = is_greedy(temps)
    assert greedy.tolist() == [True, True, True, False, False, False]
    inv_t = np.where(greedy, np.float32(1), np.float32(1) / clamped)
    per_row = np.repeat(np.arange(len(temps)), config.ROWS_PER_REQ)
    assert np.array_equal(sp[:rows, 0], inv_t[per_row])
    assert np.array_equal(sp[:rows, 4], inv_t[per_row])
    assert np.array_equal(sp[:rows, 1], np.where(greedy, 1.0, top_ps)[per_row])
    assert np.array_equal(sp.view(np.int32)[:rows, 3], greedy[per_row])
    assert (sp[rows:, [0, 1, 4]] == 1).all() and (
        sp.view(np.int32)[rows:, 3] == 1
    ).all()
