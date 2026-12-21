# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Row-parallel DSA prefill on the device: the KV write of a row-parallel
step (`MLAAttention._dsa_row_parallel_prefill`) runs the "q" transport's
writer with a one-head query stand-in, and must leave the KV cache byte for
byte as the "q" transport's call with every query head does. The wiring is
checked in tests/test_dsa_row_parallel_prefill.py."""

import pytest
import torch
from aiter import dtypes, fused_qk_rope_concat_and_cache_mla

L, R, HEADS = 512, 64, 96


@pytest.mark.parametrize("tokens", [1, 300, 4096])
def test_the_one_head_kv_write_writes_the_q_transports_codes(tokens):
    g = torch.Generator(device="cuda").manual_seed(tokens)
    dev, bf16 = "cuda", torch.bfloat16
    kv_c = torch.randn(tokens, L, device=dev, generator=g).to(bf16) * 30
    k_pe = torch.randn(tokens, R, device=dev, generator=g).to(bf16) * 30
    blocks = 2 * tokens + 8
    # This rank owns one token in four, the first among them; the others
    # carry -1.
    slots = torch.randperm(blocks, device=dev, generator=g)[:tokens]
    slots = torch.where(torch.arange(tokens, device=dev) % 4 == 0, slots, -1)
    positions = torch.arange(tokens, device=dev)
    cos = torch.randn(tokens + 8, R // 2, device=dev, generator=g).to(bf16)
    sin = torch.randn(tokens + 8, R // 2, device=dev, generator=g).to(bf16)
    k_scale = torch.tensor([0.7], device=dev)
    q_scale = torch.tensor([1.3], device=dev)

    def write(heads, compute_all):
        cache = torch.zeros(blocks, 1, L + R, dtype=dtypes.fp8, device=dev)
        fused_qk_rope_concat_and_cache_mla(
            kv_c.new_empty(L).expand(tokens, heads, -1),
            torch.randn(tokens, heads, R, device=dev, generator=g).to(bf16),
            kv_c.clone(),
            k_pe.clone(),
            cache,
            torch.empty(tokens, heads, L + R, dtype=dtypes.fp8, device=dev),
            slots,
            k_scale,
            q_scale,
            positions,
            cos,
            sin,
            is_neox=True,
            is_nope_first=True,
            compute_all_q_rope=compute_all,
        )
        return cache.view(torch.uint8)

    q_transport = write(HEADS, True)
    row_parallel = write(1, False)
    assert torch.equal(row_parallel, q_transport)
    assert q_transport.any()
