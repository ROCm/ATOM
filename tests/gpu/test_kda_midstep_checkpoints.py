# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Kimi-K3.1's midstep checkpoints on FlashKDA: a re-run head ends on the state a
forward ending there would. The index lists and the CPU writer are
tests/test_kda_midstep_checkpoints.py."""

from types import SimpleNamespace

import torch
from test_kda_ckpt_split import kimi_builder


def test_a_head_ends_on_the_state_a_forward_ending_there_would():
    """Row 1's checkpoint off FlashKDA's 32-token chunk grid, behind a row
    resuming from a state, the way a mixed step lays them out."""
    # Imported here: both reach AITER's Triton kernels, which probe the GPU's arch.
    from atom.model_ops.attentions.kimi_mla_gdn_attn import _KimiMLAGDNCommon
    from atom.models.kimi_k3.model import KimiKDAAttention as attn

    torch.manual_seed(0)
    heads, dim, lens, at = 4, 128, [300, 1100], 1001
    t = sum(lens)
    dev = "cuda"
    stub = SimpleNamespace(
        A_log=torch.randn(heads, device=dev),
        dt_bias=torch.randn(heads * dim, device=dev),
        _kda_gate_lower_bound=-5.0,
    )
    stub._run_kda = attn._run_kda.__get__(stub)
    stub._chunk_kda = attn._chunk_kda.__get__(stub)
    from aiter.ops.triton.kimi_delta_attn import chunk_kimi_delta_attn

    stub._chunk_kimi_delta_attn = chunk_kimi_delta_attn

    def bf16(*shape):
        return torch.randn(1, t, *shape, device=dev, dtype=torch.bfloat16)

    q, k, v, g = (bf16(heads, dim) for _ in range(4))
    beta = bf16(heads)
    initial = torch.randn(2, heads, dim, dim, device=dev) * 0.1
    initial[1] = 0
    cu = torch.tensor([0, 300, t], device=dev, dtype=torch.int32)
    builder = kimi_builder(
        _KimiMLAGDNCommon,
        device=dev,
        _midstep_targets=lambda batch, grid: [(1, 7, at, 0, 3), (1, 8, 1100, 1, 3)],
        _kda_off_main=False,  # the head re-run's layout
        ring_planner=None,
    )
    batch = SimpleNamespace(state_save_all=[[True]], num_scheduled_tokens=lens)
    ckpt = _KimiMLAGDNCommon._checkpoint_targets(builder, batch)

    out, last, head = attn._prefill_kda(stub, q, k, v, g, beta, initial, ckpt)

    want_out, want_last = stub._run_kda(q, k, v, g, beta, initial, cu, True)
    span = slice(300, 300 + at)
    _, want_head = stub._run_kda(
        *(x[:, span] for x in (q, k, v, g, beta)),
        initial[1:],
        torch.tensor([0, at], device=dev, dtype=torch.int32),
        True,
    )
    torch.testing.assert_close(out, want_out, rtol=0, atol=0)
    torch.testing.assert_close(last, want_last, rtol=0, atol=0)
    torch.testing.assert_close(head, want_head, rtol=1e-5, atol=1e-5)
