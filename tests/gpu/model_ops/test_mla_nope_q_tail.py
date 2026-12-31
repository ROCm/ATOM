# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""`NopeQTail` against the default decode q path it replaces (the W_K BMM, then
fused_qk_rope_concat_and_cache_mla), byte for byte; CPU: tests/model_ops."""

from types import SimpleNamespace

import pytest
import torch
from aiter import dtypes, fused_qk_rope_concat_and_cache_mla
from aiter.ops.triton.gemm.batched.batched_gemm_bf16 import batched_gemm_bf16

from atom.model_ops.mla_fused.q_out_writer import NopeQTail
from atom.model_ops.rotary_embedding import NoPositionalRotaryEmbedding

pytestmark = pytest.mark.arch("gfx950")

GEOMETRIES = {"kimi_k3": (96, 128, 64, 512), "glm5_3_flash": (64, 256, 64, 512)}


@pytest.mark.parametrize("q_scale", [1.0, 2.0**-2])
@pytest.mark.parametrize("tokens", [1, 257])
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
    rope = NoPositionalRotaryEmbedding(PE, PE, 140000, 10000.0, dtype=torch.bfloat16)
    rope = rope.cuda()
    qs, ks = torch.tensor([q_scale], device="cuda"), torch.ones(1, device="cuda")
    ref_kv, kv = torch.zeros(2, 4 * tokens, LORA + PE, device="cuda", dtype=dtypes.fp8)
    ref_q = torch.empty(tokens, HEADS, LORA + PE, device="cuda", dtype=dtypes.fp8)
    ql_nope = batched_gemm_bf16(q_nope.transpose(0, 1), w_k).transpose(0, 1)
    fused_qk_rope_concat_and_cache_mla(
        *(ql_nope, q_pe, k_nope, k_pe, ref_kv.unsqueeze(1), ref_q, slots, ks, qs),
        *(positions, rope.cos_cache, rope.sin_cache),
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
        _absorb_into_q_out=lambda kv_cache, dtype_q: True,
    )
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
