# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""causal_conv1d_update(gating=...) matches causal_conv1d_update + fused_gdn_gating."""

import pytest
import torch

if not torch.cuda.is_available():
    pytest.skip("needs a GPU", allow_module_level=True)

from atom.model_ops.attention_gdn import fused_gdn_gating
from atom.model_ops.mamba_ops.causal_conv1d import GDNGating, causal_conv1d_update

DEV = "cuda"
BF16, FP32 = torch.bfloat16, torch.float32
BATCH = 5
PADDED = 1  # an entry with pad_slot_id: no conv rows, but gates


@pytest.mark.parametrize(
    "heads,k_heads,draft,width,bias,varlen,state_dtype,gate_dtype",
    [
        (24, 8, 4, 4, False, True, BF16, BF16),
        (24, 8, 4, 4, False, True, FP32, FP32),
        (12, 4, 3, 4, True, True, BF16, BF16),
        (48, 16, 8, 4, False, True, BF16, FP32),
        (6, 2, 2, 3, True, True, BF16, BF16),
        (32, 16, 1, 4, False, True, BF16, BF16),
        (8, 4, 5, 2, True, True, FP32, BF16),
        # Decode without query_start_loc: one row per entry.
        (24, 8, 1, 4, False, False, BF16, BF16),
        (16, 4, 1, 3, True, False, BF16, FP32),
    ],
)
def test_gating_matches_separate_launch(
    heads, k_heads, draft, width, bias, varlen, state_dtype, gate_dtype
):
    torch.manual_seed(0)
    kd, vd = k_heads * 128, heads * 128
    dim = 2 * kd + vd
    tokens = BATCH * draft
    # Slices of wider rows, as the projections hand them over.
    x = torch.randn(tokens, dim + 64, device=DEV, dtype=BF16)[:, :dim]
    ab = torch.randn(tokens, 2 * heads + 8, device=DEV, dtype=gate_dtype)
    a, b = ab[:, :heads], ab[:, heads : 2 * heads]
    A_log = torch.randn(heads, device=DEV, dtype=FP32)
    dt_bias = torch.randn(heads, device=DEV, dtype=gate_dtype)
    weight = torch.randn(dim, width, device=DEV, dtype=BF16)
    conv_bias = torch.randn(dim, device=DEV, dtype=BF16) if bias else None
    states0 = torch.randn(
        BATCH + 3, dim, width + draft - 2, device=DEV, dtype=state_dtype
    )
    slots = torch.arange(2, BATCH + 2, device=DEV, dtype=torch.int32)
    slots[PADDED] = -1
    kwargs = {"conv_state_indices": slots}
    if varlen:
        kwargs["num_accepted_tokens"] = torch.randint(
            1, draft + 1, (BATCH,), device=DEV, dtype=torch.int32
        )
        kwargs["query_start_loc"] = torch.arange(
            0, (BATCH + 1) * draft, draft, device=DEV, dtype=torch.int32
        )
        kwargs["max_query_len"] = draft

    def run(gating):
        states = states0.clone()
        out = causal_conv1d_update(
            x,
            states,
            weight,
            kd,
            vd,
            conv_bias,
            "silu",
            validate_data=True,
            gating=gating,
            **kwargs,
        )
        return out, states

    (q, k, v), states = run(None)
    g, beta = fused_gdn_gating(A_log, a, b, dt_bias)
    (fq, fk, fv, fg, fbeta), fused_states = run(GDNGating(A_log, a, b, dt_bias))

    torch.testing.assert_close(fused_states, states, rtol=0, atol=0)
    rows = torch.ones(tokens, dtype=torch.bool, device=DEV)
    rows[PADDED * draft : (PADDED + 1) * draft] = False
    for got, want in ((fq, q), (fk, k), (fv, v)):
        tol = 1e-5 if want.dtype == FP32 else 1e-2
        torch.testing.assert_close(got[rows], want[rows], rtol=tol, atol=tol)
    assert fg.dtype == g.dtype == FP32 and fg.shape == g.shape == (1, tokens, heads)
    assert fbeta.dtype == beta.dtype == gate_dtype and fbeta.shape == beta.shape
    torch.testing.assert_close(fg, g, rtol=1e-5, atol=1e-5)
    tol = 1e-5 if gate_dtype == FP32 else 1e-2
    torch.testing.assert_close(fbeta, beta, rtol=tol, atol=tol)
