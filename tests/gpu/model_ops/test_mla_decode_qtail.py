# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The NoPE decode q tail (ATOM_MLA_DECODE_QTAIL) against the two-kernel path it
replaces, and the BF16 V up-projection's decode tile against AITER's own
choice. Selection and fallbacks are checked on CPU in
tests/test_mla_decode_qtail.py."""

import math

import pytest
import torch
from aiter import dtypes, fused_qk_rope_concat_and_cache_mla
from aiter.ops.triton.gemm.batched.batched_gemm_bf16 import batched_gemm_bf16

from atom.model_ops import attention_mla
from atom.model_ops.mla_fused.decode_qtail import mla_decode_qtail
from atom.model_ops.rotary_embedding import NoPositionalRotaryEmbedding

# The q tail runs where the BF16 absorb into an FP8 q_out does.
pytestmark = pytest.mark.arch("gfx950")

# Kimi-K3.1 DSA decode under QREP: 96 replicated heads, 128 nope, 64 rope,
# 512 latent; DCP8 rank 0 owns every eighth row's K.
HEADS, NOPE, PE, LORA = 96, 128, 64, 512


def _ordinal(codes: torch.Tensor) -> torch.Tensor:
    """e4m3 codes as signed step counts from zero, so +0 and -0 coincide."""
    c = codes.view(torch.uint8).to(torch.int32)
    return torch.where(c >= 128, 128 - c, c)


@pytest.mark.parametrize("q_scale", [1.0, 2.0**-2])
@pytest.mark.parametrize("tokens", [1, 20, 35, 96, 257])
def test_qtail_matches_bmm_rope_path(tokens, q_scale):
    torch.manual_seed(tokens)
    # q_proj's output and the fused_qkv_a slices, at the decode strides.
    q = torch.randn(tokens, HEADS, NOPE + PE, device="cuda", dtype=torch.bfloat16)
    q_nope, q_pe = q.split([NOPE, PE], dim=-1)
    w_k = 0.05 * torch.randn(HEADS, LORA, NOPE, device="cuda", dtype=torch.bfloat16)
    proj = torch.randn(tokens, LORA + PE + 160, device="cuda", dtype=torch.bfloat16)
    k_nope = torch.randn(tokens, LORA, device="cuda", dtype=torch.bfloat16)
    k_pe = proj[:, LORA : LORA + PE]
    slots = torch.randperm(4 * tokens, device="cuda")[:tokens]
    positions = 131072 + torch.arange(tokens, device="cuda")
    slots[positions % 8 != 0] = -1
    rope = NoPositionalRotaryEmbedding(PE, PE, 140000, 10000.0).cuda()
    qs = torch.tensor([q_scale], device="cuda")
    ks = torch.ones(1, device="cuda")

    def buffers():
        return (
            torch.full(
                (tokens, HEADS, LORA + PE), 0x7F, device="cuda", dtype=torch.uint8
            ).view(dtypes.fp8),
            torch.zeros(4 * tokens, 1, LORA + PE, device="cuda", dtype=dtypes.fp8),
        )

    # The default path: the W_K BMM into BF16, then RoPE / quant / cache write.
    ref_q, ref_kv = buffers()
    ql_nope = batched_gemm_bf16(q_nope.transpose(0, 1), w_k).transpose(0, 1)
    fused_qk_rope_concat_and_cache_mla(
        ql_nope,
        q_pe,
        k_nope,
        k_pe,
        ref_kv,
        ref_q,
        slots,
        ks,
        qs,
        positions,
        rope.cos_cache,
        rope.sin_cache,
        is_neox=rope.is_neox_style,
        is_nope_first=True,
        compute_all_q_rope=True,
    )
    new_q, new_kv = buffers()
    mla_decode_qtail(q_nope, q_pe, w_k, new_q, k_nope, k_pe, new_kv, slots, qs, ks)

    torch.testing.assert_close(
        new_kv.view(torch.uint8), ref_kv.view(torch.uint8), rtol=0, atol=0
    )
    torch.testing.assert_close(
        new_q[..., LORA:].view(torch.uint8),
        ref_q[..., LORA:].view(torch.uint8),
        rtol=0,
        atol=0,
    )
    assert not new_q.float().isnan().any(), "an unwritten or overflowed q_out code"
    # One rounding instead of two: at most one e4m3 step, on a few codes.
    steps = (_ordinal(new_q[..., :LORA]) - _ordinal(ref_q[..., :LORA])).abs()
    assert steps.max().item() <= 1, f"nope half off by {steps.max().item()} steps"
    assert (steps == 1).float().mean().item() < 0.06
    # And closer to the exact product than the two-rounding path.
    exact = torch.einsum("thp,hlp->thl", q_nope.float(), w_k.float()) / q_scale
    err = (new_q[..., :LORA].float() - exact).abs().mean()
    assert err <= (ref_q[..., :LORA].float() - exact).abs().mean()


@pytest.mark.parametrize("tokens", [7, 96])
def test_qtail_saturates_out_of_range_values(tokens):
    """Beyond the e4m3 range q_out and the cache take the finite maximum."""
    big = 4096.0
    q = torch.full((tokens, HEADS, NOPE + PE), big, device="cuda", dtype=torch.bfloat16)
    q[1::2] = -big
    w_k = torch.ones(HEADS, LORA, NOPE, device="cuda", dtype=torch.bfloat16)
    k_nope = torch.full((tokens, LORA), -big, device="cuda", dtype=torch.bfloat16)
    k_pe = torch.full((tokens, PE), big, device="cuda", dtype=torch.bfloat16)
    slots = torch.arange(tokens, device="cuda")
    q_out = torch.zeros(tokens, HEADS, LORA + PE, device="cuda", dtype=dtypes.fp8)
    cache = torch.zeros(tokens, 1, LORA + PE, device="cuda", dtype=dtypes.fp8)
    one = torch.ones(1, device="cuda")
    mla_decode_qtail(
        q[..., :NOPE], q[..., NOPE:], w_k, q_out, k_nope, k_pe, cache, slots, one, one
    )
    fp8_max = torch.finfo(dtypes.fp8).max
    sign = torch.ones(tokens, 1, 1, device="cuda")
    sign[1::2] = -1
    assert torch.equal(q_out.float(), (sign * fp8_max).expand(q_out.shape))
    assert torch.equal(
        cache[:, 0, :LORA].float(), torch.full((tokens, LORA), -fp8_max, device="cuda")
    )
    assert torch.equal(
        cache[:, 0, LORA:].float(), torch.full((tokens, PE), fp8_max, device="cuda")
    )


# The DCP group's heads under QREP + PBM (Kimi-K3.1 96, DeepSeek-V3.2 128) and
# one rank's (16): 512 latent, 128 V dims, one row per query token.
@pytest.mark.parametrize("heads", [16, 96, 128])
@pytest.mark.parametrize("rows", [1, 20, 35, 60, 96, 128, 129])
def test_v_up_decode_tile_matches_aiters_choice_bit_for_bit(heads, rows):
    g = torch.Generator(device="cuda").manual_seed(rows)
    o = torch.randn(rows, heads, LORA, device="cuda", generator=g)
    x = o.to(torch.bfloat16).transpose(0, 1)
    w_v = 0.05 * torch.randn(heads, 128, LORA, device="cuda", generator=g)
    w_v = w_v.to(torch.bfloat16)
    tile = attention_mla._v_up_bf16_bmm_config(x, w_v)
    if rows > 128:
        assert tile is None
    outs = []
    for config in (None, tile):
        out = torch.full(
            (rows, heads, 128), math.nan, device="cuda", dtype=torch.bfloat16
        )
        attention_mla._aiter_triton_bf16_bmm(
            x, w_v, YQ=out.transpose(0, 1), config=config
        )
        outs.append(out)
    assert torch.isfinite(outs[1]).all()
    assert torch.equal(outs[0].view(torch.int16), outs[1].view(torch.int16))
