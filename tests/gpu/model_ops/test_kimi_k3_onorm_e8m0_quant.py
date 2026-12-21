# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""KDA o_norm with E8M0 scales in decode on gfx1250: the Gluon kernel,
byte-identical to rmsnorm_gated + o_proj's per_1x128_e8m0_quant. Prefill and
other archs run that pair itself (tests/test_kimi_k3_e8m0_producer_wiring.py)."""

import pytest
import torch
from aiter import QuantType, dtypes

from atom.model_ops.kimi_k3 import activations, rmsnorm_gated
from atom.model_ops.linear import per_1x128_e8m0_quant

pytestmark = pytest.mark.arch("gfx1250")

# Decode token counts through the largest; 12 heads = 96 / TP8.
TOKENS = [1, 8, 15, 33, 135, 1009, 8065, 16384]
HEADS, DIM = 12, 128
# the model keeps the o_norm weight in fp32 (KimiKDAAttention's control_dtype)
WEIGHT_DTYPES = [torch.float32, torch.bfloat16]


@pytest.mark.parametrize("weight_dtype", WEIGHT_DTYPES)
@pytest.mark.parametrize("preshuffle", ["1", "0"])
@pytest.mark.parametrize("tokens", TOKENS)
def test_o_norm_e8m0_matches_rmsnorm_gated_then_o_proj_quant(
    tokens, preshuffle, weight_dtype, monkeypatch
):
    monkeypatch.setenv("ATOM_FP8_BLOCKSCALE_WEIGHT_PRESHUFFLE", preshuffle)
    torch.manual_seed(20261105)
    x = torch.randn(tokens, HEADS, DIM, dtype=torch.bfloat16, device="cuda")
    if tokens >= 2:
        x[0, 3] = 0  # all-zero group
        x[1, 5] *= 2.0**30
    weight = torch.randn(DIM, dtype=weight_dtype, device="cuda")
    _assert_matches_o_proj_quant(x, weight, tokens, preshuffle == "1", monkeypatch)


# A huge weight overflows some rows to +/-Inf and leaves others near the bf16 max:
# the scale's 2^127 cap and an Inf's signed NaN, as aiter's quant.
@pytest.mark.parametrize("weight_dtype", WEIGHT_DTYPES)
def test_o_norm_e8m0_matches_inf_and_huge_groups(weight_dtype, monkeypatch):
    monkeypatch.setenv("ATOM_FP8_BLOCKSCALE_WEIGHT_PRESHUFFLE", "1")
    torch.manual_seed(20261209)
    x = torch.randn(33, HEADS, DIM, dtype=torch.bfloat16, device="cuda")
    weight = torch.randn(DIM, dtype=weight_dtype, device="cuda")
    weight[7], weight[90] = 3.0e38, -3.0e38
    _assert_matches_o_proj_quant(x, weight, 33, True, monkeypatch)


def _assert_matches_o_proj_quant(x, weight, tokens, col_major, monkeypatch):
    # the gate is a column slice of the fused in_proj output, as in the model
    gate = torch.randn(tokens, HEADS, 3 * DIM, dtype=torch.bfloat16, device="cuda")
    gate = gate[..., DIM : 2 * DIM]

    normed = rmsnorm_gated(x, weight, gate, 1e-6)
    q_ref, s_ref = per_1x128_e8m0_quant(
        normed.reshape(tokens, HEADS * DIM), dtypes.fp8, col_major
    )
    # the fused call must take the Gluon kernel, not norm-then-quant
    gluon = activations._onorm_gluon_module()
    assert gluon is not None
    launches = []
    kernel = gluon.rmsnorm_gated_e8m0

    def counted(*args):
        launches.append(args)
        return kernel(*args)

    monkeypatch.setattr(gluon, "rmsnorm_gated_e8m0", counted)
    q, s = rmsnorm_gated(
        x,
        weight,
        gate,
        1e-6,
        quant_type=QuantType.per_1x128,
        quant_dtype=dtypes.fp8,
        e8m0_scale=True,
    )
    assert len(launches) == 1
    assert s.dtype == dtypes.fp8_e8m0 and s.shape == s_ref.shape
    assert torch.equal(s.view(torch.uint8), s_ref.view(torch.uint8))
    assert torch.equal(q.view(torch.uint8), q_ref.view(torch.uint8))
