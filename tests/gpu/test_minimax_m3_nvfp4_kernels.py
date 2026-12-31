# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""MiniMax-M3 NVFP4 sparse KV kernels, against torch, on any ROCm GPU:

- the K/V store kernel against a torch quantizer (exact), padding skipped;
- the step staging the fused writer takes.
"""

import pytest
import torch

DEV, D, PAGE = "cuda", 128, 128
E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def dequant(payload: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """FP4 planes ``[..., D/2]`` / ``[..., D/16]`` -> fp32 ``[..., D]``."""
    lut = torch.tensor(E2M1 + tuple(-x for x in E2M1), device=payload.device)
    p = payload.to(torch.int64)
    vals = torch.stack([lut[p & 15], lut[p >> 4]], dim=-1).flatten(-2)
    s = scale.view(torch.float8_e4m3fn).to(torch.float32)
    return (vals.unflatten(-1, (-1, 16)) * s[..., None]).flatten(-2)


def quantize_ref(x: torch.Tensor) -> torch.Tensor:
    """What the store must produce, dequantized: per 16 elements
    scale = e4m3(amax / 6), codes rounded half-to-even, saturating at 6."""
    x = x.float().unflatten(-1, (-1, 16))
    s = (x.abs().amax(-1) / 6.0).to(torch.float8_e4m3fn).float()
    y = (x * torch.where(s > 0, 1.0 / s, 0.0)[..., None]).clamp(-6, 6)
    a = y.abs()
    mag = sum((a > t).long() for t in (0.25, 1.25, 2.5, 5.0)) + sum(
        (a >= t).long() for t in (0.75, 1.75, 3.5)
    )
    grid = torch.tensor(E2M1, device=x.device)
    return (grid[mag] * y.sign() * s[..., None]).flatten(-2)


@pytest.mark.parametrize("heads", [1, 2])
def test_kv_store_matches_torch_and_skips_padding(heads):
    from atom.model_ops.minimax_m3.nvfp4_kernels.store import kv_nvfp4_store

    torch.manual_seed(1)
    blocks, tokens = 16, 700
    stage = torch.randn(6, 2, PAGE, heads, D, device=DEV, dtype=torch.bfloat16) * 3
    slots = torch.randperm(blocks * PAGE, device=DEV)[:tokens].to(torch.int64)
    slots[3] = -1  # a graph pad row: must not be written
    kp = torch.zeros(blocks, heads, PAGE, D // 2, dtype=torch.uint8, device=DEV)
    ks = torch.zeros(blocks, heads, PAGE, D // 16, dtype=torch.uint8, device=DEV)
    vp, vs = torch.zeros_like(kp), torch.zeros_like(ks)
    kv_nvfp4_store(stage, slots, kp, ks, vp, vs)
    ok = slots >= 0
    written = torch.zeros(blocks * PAGE, dtype=torch.bool, device=DEV)
    written[slots[ok]] = True
    for which, (p, s) in enumerate(((kp, ks), (vp, vs))):
        src = stage[:, which].reshape(-1, heads, D)[:tokens]
        for h in range(heads):
            got = dequant(p[:, h], s[:, h]).view(blocks * PAGE, D)
            assert torch.equal(got[slots[ok]], quantize_ref(src[:, h])[ok])
            assert int(p[:, h].reshape(blocks * PAGE, -1)[~written].sum()) == 0


def test_step_staging_fits_a_small_fp8_index_pool():
    """NVFP4 KV with an FP8 index: the writer checks the index pool against the KV
    pages it is given, so it gets only the step's staging pages, not the whole
    buffer (sized for max_num_batched_tokens), which the pool may be smaller than."""
    import aiter

    from atom.model_ops.attention_mha import _step_stage

    torch.manual_seed(10)
    T, heads, rot = 1, 16, 64
    kv_stage = torch.zeros(4, 2, PAGE, 1, D, dtype=torch.bfloat16, device=DEV)
    index_pool = torch.zeros(2, PAGE, D, dtype=torch.float8_e4m3fn, device=DEV)
    qkv = torch.randn(T, (heads + 4) * D, dtype=torch.bfloat16, device=DEV)
    w = [torch.randn(D, dtype=torch.bfloat16, device=DEV) * 0.1 for _ in range(4)]
    cos_sin = torch.randn(4096, rot, dtype=torch.bfloat16, device=DEV)
    pos = torch.zeros(T, dtype=torch.int64, device=DEV)
    slots = torch.arange(T, dtype=torch.int64, device=DEV)

    def write(stage):
        q_out = torch.empty(T, heads * D, dtype=torch.bfloat16, device=DEV)
        index_q = torch.empty(T, D, dtype=torch.bfloat16, device=DEV)
        aiter.fused_qknorm_idxrqknorm(
            qkv, w[0], w[1], cos_sin, pos, heads, 1, rot, 1e-6, w[2], w[3], 1,
            slots, stage[:, 0], stage[:, 1], index_pool, PAGE, q_out, index_q,
            slots, kv_cache_dtype="auto", index_cache_dtype="fp8",
            k_scale=None, v_scale=None, asm_layout=False,
        )  # fmt: skip

    # AITER's host check (index_cache.numel() >= kv pages * 128 * 128) aborts the
    # process on failure, so the whole buffer is checked by its arithmetic only.
    assert index_pool.numel() < kv_stage.shape[0] * PAGE * D
    step = _step_stage(kv_stage, T, page_dim=2)
    assert step.shape[0] == 1
    write(step)
    torch.cuda.synchronize()
    assert kv_stage[0, 0, 0].abs().sum() > 0  # the token's K landed in page 0


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_quant_stage_follows_the_model_dtype(dtype):
    """The fused writer stores the staged rows in qkv's dtype under "auto", so
    the staging buffer must be the model's dtype (fp16 models too)."""
    from types import SimpleNamespace

    from atom.model_ops.attentions.aiter_attention import AiterAttentionMetadataBuilder

    builder = AiterAttentionMetadataBuilder.__new__(AiterAttentionMetadataBuilder)
    builder.block_size = PAGE
    builder.model_runner = SimpleNamespace(
        config=SimpleNamespace(
            max_num_batched_tokens=300,
            max_num_seqs=64,
            speculative_config=SimpleNamespace(num_speculative_tokens=7),
            torch_dtype=dtype,
        )
    )
    stage, slots = builder._quant_stage("kv", (2, PAGE, 1, D))
    # 300 tokens bound every step (capture drops decode buckets past
    # max_schedulable_decode_bs), so 64 seqs x 8 rows never reach the stage.
    assert stage.dtype == dtype and stage.shape == (3, 2, PAGE, 1, D)
    assert torch.equal(slots, torch.arange(384, device=slots.device))


def test_nvfp4_stage_is_the_step_bound_not_the_seq_count():
    """max_num_seqs 512 x 8 verify rows is 32 pages, but max_num_batched_tokens
    1024 caps every step (and capture) at 8: a 16-page FP8 index pool fits."""
    from types import SimpleNamespace

    from atom.config import m3_nvfp4_stage_unsupported_reason
    from atom.model_engine.mixed_budget import max_schedulable_decode_bs
    from atom.model_ops.attentions.aiter_attention import AiterAttentionMetadataBuilder

    builder = AiterAttentionMetadataBuilder.__new__(AiterAttentionMetadataBuilder)
    builder.block_size = PAGE
    builder.model_runner = SimpleNamespace(
        config=SimpleNamespace(
            max_num_batched_tokens=1024,
            max_num_seqs=512,
            speculative_config=SimpleNamespace(num_speculative_tokens=7),
            torch_dtype=torch.bfloat16,
        )
    )
    stage, _ = builder._quant_stage("kv", (2, PAGE, 1, D))
    assert stage.shape[0] == 8
    # The largest captured decode bucket fits the stage.
    assert max_schedulable_decode_bs(512, 1024, 8) * 8 <= stage.shape[0] * PAGE
    assert m3_nvfp4_stage_unsupported_reason(stage.shape[0], 16) is None
    assert m3_nvfp4_stage_unsupported_reason(stage.shape[0], 7) is not None
