# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""MiniMax-M3 sparse PA writing o_proj's per-token FP8 input (aiter #7401's
``pa_decode(quantized_output=, output_scale=, ...)``) on gfx1250: the bytes
against BF16 PA + the standalone quant. The gate, the op and the routing are
in tests/test_minimax_m3_pa_output_quant.py."""

from types import SimpleNamespace

import pytest
import torch


@pytest.mark.arch("gfx1250")  # aiter's FlyDSL PA writes FP8 on gfx1250 only
@pytest.mark.parametrize(
    "decode, rows",
    [(True, 4), (True, 16), (True, 72), (True, 128), (True, 320)] + [(False, 300)],
)
def test_fp8_output_is_bf16_pa_then_the_per_token_quant(monkeypatch, decode, rows):
    """Bit for bit, on the plan the FP8 output runs; two pad rows past q's (filled
    with a sentinel) come back zero with a unit descale, for decode and prefill."""
    from aiter.ops.quant import dynamic_per_token_scaled_quant

    from atom.model_ops import base_attention
    from atom.model_ops.minimax_m3 import sparse_attn

    dtypes = base_attention.dtypes
    monkeypatch.setattr(base_attention.envs, "ATOM_PA_FLYDSL", True)
    torch.manual_seed(0)
    dev, pages, window, pad = "cuda", 4096, 2048, 2
    q = torch.randn(rows, 16, 128, device=dev, dtype=torch.bfloat16)
    # SHUFFLE pages of 16 tokens: K [page, 1, d // 16, token, 16], V [page, 1, 1, d, token]
    k_cache = (torch.randn(pages, 1, 8, 16, 16, device=dev) / 4).to(dtypes.fp8)
    v_cache = (torch.randn(pages, 1, 1, 128, 16, device=dev) / 4).to(dtypes.fp8)
    kv_scale = torch.rand(pages, 1, 16, device=dev) + 0.5
    # A decode row attends a whole top-k window, a prefill row a causal 1..2048.
    lens = torch.randint(1, window + 1, (rows,), dtype=torch.int32, device=dev)
    if decode:
        lens.fill_(window)
    bt = torch.randint(0, pages, (rows, window // 16), dtype=torch.int32, device=dev)
    fp8 = torch.full((rows + pad, 16, 128), 0x7F, device=dev, dtype=torch.uint8)
    fp8 = fp8.view(dtypes.fp8)
    scale = torch.full((rows + pad, 1), float("nan"), device=dev)
    # prefill keeps its plans on its step metadata, as the impl passes it
    owner = None if decode else SimpleNamespace()
    sparse_attn.sparse_pa_fp8_per_row(
        q, k_cache, v_cache, bt, lens, 128**-0.5, torch.empty_like(q),
        kv_scale, kv_scale, fp8, scale, plan_cache_owner=owner,
    )  # fmt: skip

    # the BF16 output of the same plan, then the quant o_proj would run
    prepare = base_attention._flydsl_prepare_explicit_plan
    budget = sparse_attn._fp8_output_plan_budget(q.device)
    monkeypatch.setattr(
        base_attention,
        "_flydsl_prepare_explicit_plan",
        lambda **kw: prepare(**kw, plan_workgroup_budget=budget),
    )
    bf16 = torch.empty_like(q)
    sparse_attn.sparse_pa_per_row(
        q, k_cache, v_cache, bt, lens, 1, 128**-0.5, bf16, kv_scale, kv_scale,
        plan_cache_owner=owner,
    )  # fmt: skip
    ref, ref_scale = torch.empty_like(fp8[:rows]), torch.empty_like(scale[:rows])
    dynamic_per_token_scaled_quant(ref.view(rows, -1), bf16.view(rows, -1), ref_scale)
    assert torch.equal(fp8[:rows].view(torch.uint8), ref.view(torch.uint8))
    assert torch.equal(scale[:rows], ref_scale)
    assert (fp8[rows:].float() == 0).all() and (scale[rows:] == 1).all()
