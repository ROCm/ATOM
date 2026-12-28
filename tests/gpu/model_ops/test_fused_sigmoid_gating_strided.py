# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Strided views of the gate and beta give the result of their packed copies."""

import pytest
import torch

from atom.model_ops.fla_ops.fused_sigmoid_gating import (
    fused_sigmoid_gating_delta_rule_update,
)

DEV = "cuda"
HV, D = 12, 128
FUSED_N = 4 * HV * D + 2 * HV
BETA_COL = 4 * HV * D


@pytest.mark.parametrize("lens", [[1] * 4, [4, 1, 3, 4]], ids=["decode", "varlen"])
@pytest.mark.parametrize("head_step", [1, 2])
@pytest.mark.parametrize("is_kda", [True, False], ids=["kda", "gdn"])
def test_strided_gate_and_beta_match_contiguous(lens, head_step, is_kda):
    torch.manual_seed(0)
    T, N = sum(lens), len(lens)
    bf16 = {"device": DEV, "dtype": torch.bfloat16}
    q, k, v = (torch.randn(1, T, HV, D, **bf16) for _ in range(3))
    fused = torch.randn(T, FUSED_N, **bf16)
    if is_kda:
        gate = fused[:, BETA_COL - head_step * HV * D : BETA_COL]
        gate = gate.view(1, T, HV, head_step * D)[..., :D]
    else:
        gate = fused[:, : head_step * HV : head_step].unsqueeze(0)
    beta = fused[:, BETA_COL : BETA_COL + head_step * HV : head_step].unsqueeze(0)
    assert not beta.is_contiguous() and not gate.is_contiguous()
    A_log = torch.randn(HV, device=DEV)
    dt_bias = torch.randn(HV * D if is_kda else HV, device=DEV)
    ckpt = torch.randn(N, HV, D, D, device=DEV) * 0.1
    cu = torch.tensor([0] + lens, device=DEV).cumsum(0).to(torch.int32)
    slots = torch.arange(N, device=DEV, dtype=torch.int32)
    slots = slots.view(-1, 1).expand(-1, max(lens)).contiguous()

    def run(a, b):
        return fused_sigmoid_gating_delta_rule_update(
            A_log,
            a,
            b,
            dt_bias,
            q,
            k,
            v,
            initial_state=ckpt.clone(),
            cu_seqlens=cu,
            ssm_state_indices=slots,
            use_qk_l2norm_in_kernel=True,
            is_kda=is_kda,
            lower_bound=-5.0 if is_kda else None,
        )

    out, state = run(gate, beta)
    want_out, want_state = run(gate.contiguous(), beta.contiguous())
    assert torch.equal(out, want_out)
    assert torch.equal(state, want_state)


@pytest.mark.parametrize("layout", ["rows_of_3", "rows_of_1", "tokens_first"])
@pytest.mark.parametrize("is_kda", [True, False], ids=["kda", "gdn"])
def test_batched_gate_and_beta_match_contiguous(layout, is_kda):
    """No cu_seqlens. The views are cut out of 20 tokens, so that a wrong token
    stride stays inside the tensor."""
    torch.manual_seed(0)
    bf16 = {"device": DEV, "dtype": torch.bfloat16}

    def cut(x):
        if layout == "tokens_first":
            return x.view(5, 4, *x.shape[1:])[:1].transpose(0, 1)
        return x.view(4, 5, *x.shape[1:])[:, : int(layout[-1])]

    gate = cut(torch.randn(20, *((HV, D) if is_kda else (HV,)), **bf16))
    beta = cut(torch.randn(20, HV, **bf16))
    N, T = beta.shape[:2]
    q, k, v = (torch.randn(N, T, HV, D, **bf16) for _ in range(3))
    A_log = torch.randn(HV, device=DEV)
    dt_bias = torch.randn(HV * D if is_kda else HV, device=DEV)
    ckpt = torch.randn(N, HV, D, D, device=DEV) * 0.1
    slots = torch.arange(N, device=DEV, dtype=torch.int32)
    slots = slots.view(-1, 1).expand(-1, T).contiguous()

    def run(a, b):
        return fused_sigmoid_gating_delta_rule_update(
            A_log,
            a,
            b,
            dt_bias,
            q,
            k,
            v,
            initial_state=ckpt.clone(),
            ssm_state_indices=slots,
            use_qk_l2norm_in_kernel=True,
            is_kda=is_kda,
            lower_bound=-5.0 if is_kda else None,
        )

    out, state = run(gate, beta)
    # .contiguous() keeps the strides of a one-token batch, so copy by hand.
    want_out, want_state = run(
        *(x.flatten(0, 1).clone().view(x.shape) for x in (gate, beta))
    )
    assert torch.equal(out, want_out)
    assert torch.equal(state, want_state)
