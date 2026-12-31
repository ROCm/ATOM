# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""MHA decode through `PagedAttentionImpl.paged_attention_asm` on a bf16 KV
cache just past 4 GiB: the same KV in the last block below 4 GiB and in a
block past it decodes to the same output.

`pa_fwd_asm`'s one-query kernel reads the block past 4 GiB as zeros, so the
impl hands that case to run_pa_decode; its multi-query kernels (``qlen`` 2)
read it correctly and keep the call.
The routing itself is tests/test_mha_pa_asm_4gib.py. About 8.6 GiB of GPU
memory."""

from types import SimpleNamespace

import aiter
import pytest
import torch

from atom.model_ops import attention_mha as mha

KVH, QH, D, BS, X = 8, 32, 128, 16, 8
BLOCK_BYTES = KVH * D * BS * 2  # bf16, per cache
LO = 2**32 // BLOCK_BYTES - 1  # last block below 4 GiB
HI = LO + 1  # first block at 4 GiB
N = HI + 64


@pytest.fixture(scope="module")
def caches():
    torch.manual_seed(0)
    kc = torch.zeros((N, KVH, D // X, BS, X), dtype=torch.bfloat16, device="cuda")
    vc = torch.zeros((N, KVH, BS // X, D, X), dtype=torch.bfloat16, device="cuda")
    assert kc.numel() * kc.element_size() >= 2**32
    k = torch.randn(BS, KVH, D, dtype=torch.bfloat16, device="cuda")
    v = torch.randn(BS, KVH, D, dtype=torch.bfloat16, device="cuda")
    slots = torch.arange(LO * BS, LO * BS + BS, device="cuda")
    aiter.reshape_and_cache(
        k, v, kc, vc, slots, "auto", k_scale=None, v_scale=None, asm_layout=True
    )
    kc[HI].copy_(kc[LO])
    vc[HI].copy_(vc[LO])
    yield kc, vc
    del kc, vc
    torch.cuda.empty_cache()


def _impl():
    impl = object.__new__(mha.PagedAttentionImpl)
    torch.nn.Module.__init__(impl)
    impl.sinks = impl.kv_scale = None
    impl.sliding_window = -1
    impl.layer_num = 0
    impl.kv_cache_dtype = "bf16"
    impl.use_flash_layout = False
    impl.scale = D**-0.5
    return impl


def _decode(kc, vc, q, block):
    qlen = q.shape[0]
    metadata = SimpleNamespace(
        block_tables=torch.tensor([[block]], dtype=torch.int32, device="cuda"),
        context_lens=torch.tensor([BS], dtype=torch.int32, device="cuda"),
        cu_seqlens_q=torch.tensor([0, qlen], dtype=torch.int32, device="cuda"),
        max_seqlen_q=qlen,
        max_seqlen_k=BS,
    )
    fwd_ctx = SimpleNamespace(attn_metadata=metadata)
    out = _impl().paged_attention_asm(q, None, None, kc, vc, None, None, fwd_ctx)
    torch.cuda.synchronize()
    return out.float()


@pytest.mark.arch("gfx942", "gfx950")  # aiter's paged-attention ASM kernel
@pytest.mark.parametrize("qlen", [1, 2])
def test_kv_past_4_gib_decodes_like_kv_below(caches, qlen):
    kc, vc = caches
    q = torch.randn(qlen, QH, D, dtype=torch.bfloat16, device="cuda")
    lo, hi = _decode(kc, vc, q, LO), _decode(kc, vc, q, HI)
    assert lo.norm() > 0
    torch.testing.assert_close(hi, lo, atol=0, rtol=0)
