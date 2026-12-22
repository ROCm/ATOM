# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""`NopeQTail` (AITER's fused_bf16_bmm_rope_cat_quant_pad_cache_mla) against the
default decode q path it replaces (the W_K BMM, then
fused_qk_rope_concat_and_cache_mla), byte for byte. Selection and fallbacks
are checked on CPU in tests/model_ops/test_mla_nope_q_tail.py."""

from types import SimpleNamespace

import pytest
import torch
from aiter import dtypes, fused_qk_rope_concat_and_cache_mla
from aiter.ops.triton.gemm.batched.batched_gemm_bf16 import batched_gemm_bf16

from atom.model_ops.mla_fused.q_out_writer import NopeQTail
from atom.model_ops.rotary_embedding import NoPositionalRotaryEmbedding

# The BF16 absorb into an FP8 q_out runs on gfx950.
pytestmark = pytest.mark.arch("gfx950")

# (heads, nope, rope, latent) of the NoPE QREP decode layers. Kimi-K3.1 DSA:
# 96 replicated heads, 128 nope, 64 rope. GLM-5.3-Flash: 64 heads, 256 nope,
# its NoPE padded to a 64-wide rope. DCP8 rank 0 owns every eighth row's K.
GEOMETRIES = {"kimi_k3": (96, 128, 64, 512), "glm5_3_flash": (64, 256, 64, 512)}


@pytest.mark.parametrize("q_scale", [1.0, 2.0**-2])
@pytest.mark.parametrize("tokens", [1, 20, 35, 96, 257])
@pytest.mark.parametrize("model", list(GEOMETRIES))
def test_nope_q_tail_matches_the_default_path_byte_for_byte(model, tokens, q_scale):
    HEADS, NOPE, PE, LORA = GEOMETRIES[model]
    torch.manual_seed(tokens)
    q = torch.randn(tokens, HEADS, NOPE + PE, device="cuda", dtype=torch.bfloat16)
    q_nope, q_pe = q.split([NOPE, PE], dim=-1)
    w_k = 0.05 * torch.randn(HEADS, LORA, NOPE, device="cuda", dtype=torch.bfloat16)
    proj = torch.randn(tokens, LORA + PE + 160, device="cuda", dtype=torch.bfloat16)
    k_nope = torch.randn(tokens, 1, LORA, device="cuda", dtype=torch.bfloat16)
    k_pe = proj[:, LORA : LORA + PE].unsqueeze(1)
    slots = torch.randperm(4 * tokens, device="cuda")[:tokens]
    positions = 131072 + torch.arange(tokens, device="cuda")
    slots[positions % 8 != 0] = -1
    rope = NoPositionalRotaryEmbedding(
        PE, PE, 140000, 10000.0, dtype=torch.bfloat16
    ).cuda()
    qs = torch.tensor([q_scale], device="cuda")
    ks = torch.ones(1, device="cuda")

    def cache():
        return torch.zeros(4 * tokens, LORA + PE, device="cuda", dtype=dtypes.fp8)

    ref_q = torch.empty(tokens, HEADS, LORA + PE, device="cuda", dtype=dtypes.fp8)
    ref_kv = cache()
    ql_nope = batched_gemm_bf16(q_nope.transpose(0, 1), w_k).transpose(0, 1)
    fused_qk_rope_concat_and_cache_mla(
        ql_nope,
        q_pe,
        k_nope,
        k_pe,
        ref_kv.view(ref_kv.shape[0], -1, LORA + PE),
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

    layer = SimpleNamespace(
        rotary_emb=rope,
        kv_lora_rank=LORA,
        qk_rope_head_dim=PE,
        W_K_qrep=w_k,
        _q_scale=qs,
        _k_scale=ks,
        _q_proj_and_k_up_proj=lambda x, **kw: (q_nope, q_pe),
    )
    kv = cache()
    out = NopeQTail().prepare(
        layer,
        q=q,
        q_scale=None,
        k_nope=k_nope,
        k_rope=k_pe,
        positions=positions,
        kv_cache=kv,
        attn_metadata=SimpleNamespace(dtype_q=dtypes.fp8, slot_mapping=slots),
        use_qrep=True,
    )
    assert out.rope_cache_done
    assert torch.equal(out.q_out.view(torch.uint8), ref_q.view(torch.uint8))
    assert torch.equal(kv.view(torch.uint8), ref_kv.view(torch.uint8))
