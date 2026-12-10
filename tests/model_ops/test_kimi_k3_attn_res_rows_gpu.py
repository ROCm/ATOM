# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The resident row tail mixes each TP rank's rows of a step alone
(`KimiDecoderLayer.resident_attn_res`): those rows of the BF16 mix, and of a
closed bank slot, must equal the full step's mix with its zero addends folded,
bit for bit, at Kimi-K3.1's width and row-tail step sizes."""

import pytest
import torch

pytest.importorskip("aiter")
pytest.importorskip("triton")

from atom.model_ops.kimi_k3.attention_residual import _apply_attn_res_impl

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="ROCm GPU required"
)

HIDDEN = 7168
BANK = 8
WORLD = 8


@pytest.mark.parametrize("close", [False, True], ids=["mid-block", "close"])
@pytest.mark.parametrize("tokens", [4096, 4101, 16384])
def test_rows_mix_equals_the_full_mix(tokens, close):
    gen = torch.Generator().manual_seed(tokens)

    def randn(*shape, scale=1.0):
        return (torch.randn(*shape, generator=gen) * scale).bfloat16().cuda()

    bank, prefix = randn(tokens, BANK, HIDDEN), randn(tokens, HIDDEN)
    score, norm = randn(HIDDEN, scale=0.01).float(), randn(HIDDEN)
    zeros = torch.zeros_like(prefix)
    num_blocks = BANK - 1 if close else BANK
    full_bank = bank.clone()
    want = _apply_attn_res_impl(
        prefix,
        full_bank,
        score,
        1e-6,
        zeros,
        norm,
        1e-6,
        zeros,
        None,
        num_blocks,
        close_block=close,
    )[0]
    chunk = -(-tokens // WORLD)
    rows_bank = bank.clone()
    for rank in range(WORLD):
        own = slice(rank * chunk, min(tokens, (rank + 1) * chunk))
        got = _apply_attn_res_impl(
            prefix[own],
            rows_bank[own],
            score,
            1e-6,
            None,
            norm,
            1e-6,
            None,
            None,
            num_blocks,
            close_block=close,
        )[0]
        assert torch.equal(got.view(torch.int16), want[own].view(torch.int16)), rank
    assert torch.equal(rows_bank.view(torch.int16), full_bank.view(torch.int16))
