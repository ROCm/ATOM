# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""MiniMax-M3 NVFP4 sparse KV kernels, against torch:

- the values the K/V store kernel wrote, dequantized, equal a torch quantizer's;
  padding is skipped;
- a layer's write of a step (gfx1250), at scattered slots, against the fused kernel's
  own BF16 write;
- the attention (gfx1250) against softmax attention over the dequantized cache.
"""

from types import SimpleNamespace

import pytest
import torch

from gpu.minimax_m3_reuse_prefill import route_prefill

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


def norm():
    weight = torch.rand(D, device=DEV, dtype=torch.bfloat16) + 0.5
    return SimpleNamespace(weight=weight, variance_epsilon=1e-6)


@pytest.mark.arch("gfx1250")
@pytest.mark.parametrize("kv_heads", [1, 4])
def test_a_layer_writes_a_step_at_its_slots(kv_heads, monkeypatch):
    """`rope_cache` over more than one stage page, on a pool smaller than the stage."""
    import aiter

    from atom.model_ops.attention_mha import SparseMHAPagedAttentionImpl
    from atom.models.minimax_m3.model import _minimax_m3_cos_sin_cache

    monkeypatch.setenv("ATOM_M3_SPARSE_KV_NVFP4", "1")
    # Reads the engine's config, which a layer on its own has not.
    monkeypatch.setattr("atom.distributed.indexer_cp.indexer_cp_enabled", lambda: False)
    torch.manual_seed(2)
    heads, pages, tokens, rotary_dim = 16 * kv_heads, 4, 300, 64
    rope = torch.nn.Module()
    angles = torch.rand(4096, 1, 1, rotary_dim // 2, device=DEV) * 6
    rope.register_buffer("cos_cache", angles.cos().bfloat16())
    rope.register_buffer("sin_cache", angles.sin().bfloat16())
    rope.rotary_dim = rotary_dim
    impl = SparseMHAPagedAttentionImpl(
        heads,
        D,
        D**-0.5,
        kv_heads,
        kv_cache_dtype="fp8",
        index_cache_dtype="fp8",
        rotary_emb=rope,
        q_norm=norm(),
        k_norm=norm(),
        index_q_norm=norm(),
        index_k_norm=norm(),
        index_head_dim=D,
        topk=16,
    )
    fp8 = aiter.dtypes.fp8
    impl.index_cache = torch.zeros(pages, PAGE, D, device=DEV, dtype=fp8)
    stage = torch.full((6, 2, PAGE, kv_heads, D), 99.0, device=DEV)
    impl.kv_stage = stage.bfloat16()
    impl.kv_stage_slots = torch.arange(6 * PAGE, device=DEV)
    planes = [
        torch.zeros(pages, kv_heads, PAGE, D // n, dtype=torch.uint8, device=DEV)
        for n in (2, 16, 2, 16)
    ]  # K payload, K scales, V payload, V scales
    slots = torch.randperm(pages * PAGE, device=DEV)[:tokens]
    slots[[7, 299]] = -1  # padding
    width = (heads + 3 * kv_heads + 1) * D
    qkv = torch.randn(tokens, width, device=DEV).bfloat16()
    position = torch.arange(tokens, device=DEV) + 5
    layer = SimpleNamespace(
        k_cache=planes[0], k_scale=planes[1], v_cache=planes[2], v_scale=planes[3]
    )
    ctx = SimpleNamespace(
        attn_metadata=SimpleNamespace(slot_mapping=slots),
        kv_cache_data={"layer_0": layer},
    )
    q = impl.rope_cache(None, None, None, qkv.clone(), position, ctx)[0]

    # The same kernel writing BF16 rows straight at the slots.
    want_k = torch.zeros(pages, PAGE, kv_heads, D, device=DEV, dtype=torch.bfloat16)
    want_v, want_index = torch.zeros_like(want_k), torch.zeros_like(impl.index_cache)
    want_q = torch.empty(tokens, heads * D, device=DEV, dtype=torch.bfloat16)
    want_index_q = torch.empty(tokens, kv_heads * D, device=DEV, dtype=torch.bfloat16)
    aiter.fused_qknorm_idxrqknorm(
        qkv,
        impl.q_norm.weight,
        impl.k_norm.weight,
        _minimax_m3_cos_sin_cache(rope, qkv),
        position,
        heads,
        kv_heads,
        rotary_dim,
        1e-6,
        impl.index_q_norm.weight,
        impl.index_k_norm.weight,
        kv_heads,
        slots,
        want_k,
        want_v,
        want_index,
        PAGE,
        want_q,
        want_index_q,
        slots,
        kv_cache_dtype="auto",
        index_cache_dtype="fp8",
        asm_layout=False,
    )
    torch.cuda.synchronize()
    kept = slots[slots >= 0]
    page, row = kept // PAGE, kept % PAGE
    written = torch.zeros(pages * PAGE, dtype=torch.bool, device=DEV)
    written[kept] = True
    for (payload, scale), want in ((planes[:2], want_k), (planes[2:], want_v)):
        got = dequant(payload, scale).transpose(1, 2)
        assert torch.equal(got[page, row], quantize_ref(want[page, row]))
        assert not payload.transpose(1, 2).flatten(0, 1)[~written].any()
    assert torch.equal(q.flatten(1), want_q)
    assert torch.equal(impl._index_q.flatten(1), want_index_q)
    assert torch.equal(impl.index_cache.view(torch.uint8), want_index.view(torch.uint8))


def attention_case(kv_heads, rows=96, full_pages=48, topk=16):
    """One step's rows over a random cache: ``nvfp4_sparse_attention``'s arguments up
    to the softmax scale, and the fp32 output over the dequantized cache.

    Every page has a K and a V direction of its own, so reading another page, head or
    length moves a row's output far beyond the tolerance. Each row has a tail page of
    its own, whose V past the row's last token is large. The lengths include an empty
    row, one token, page boundaries and a full top-k window."""
    from atom.model_ops.minimax_m3.nvfp4_kernels.store import kv_nvfp4_store

    g = torch.Generator().manual_seed(5)
    tokens = torch.randint(1, topk * PAGE + 1, (rows,), generator=g)
    tokens[:5] = torch.tensor([0, 1, PAGE, PAGE + 1, topk * PAGE])
    pages = full_pages + rows
    stage = torch.randn(pages, 2, 1, kv_heads, D, generator=g)
    stage = stage + 0.5 * torch.randn(pages, 2, PAGE, kv_heads, D, generator=g)
    table = torch.zeros(rows, kv_heads, topk, dtype=torch.int32)
    for row, n in enumerate(tokens.tolist()):
        held = -(-n // PAGE)
        if n % PAGE:
            stage[full_pages + row, 1, n % PAGE :] = 50.0
        for head in range(kv_heads if n else 0):
            picks = torch.randperm(full_pages, generator=g)[: held - 1].tolist()
            picks = torch.tensor(picks + [full_pages + row])
            table[row, head, :held] = picks * kv_heads + head
    stage = stage.to(DEV, torch.bfloat16)
    planes = [
        torch.zeros(pages, kv_heads, PAGE, D // n, dtype=torch.uint8, device=DEV)
        for n in (2, 16, 2, 16)
    ]  # K payload, K scales, V payload, V scales
    kv_nvfp4_store(stage, torch.arange(pages * PAGE, device=DEV), *planes)
    q = torch.randn(rows, 16 * kv_heads, D, generator=g).to(DEV, torch.bfloat16)
    k, v = dequant(*planes[:2]).flatten(0, 1), dequant(*planes[2:]).flatten(0, 1)
    want = torch.zeros(rows, kv_heads, 16, D, device=DEV)
    for row, n in enumerate(tokens.tolist()):
        for head in range(kv_heads if n else 0):
            held = table[row, head, : -(-n // PAGE)].long()
            keys, values = (x[held].flatten(0, 1)[:n] for x in (k, v))
            score = q[row].view(kv_heads, 16, D)[head].float() @ keys.T * D**-0.5
            want[row, head] = score.softmax(-1) @ values
    table = table.view(rows * kv_heads, topk).to(DEV)
    lengths = tokens.repeat_interleave(kv_heads).to(DEV, torch.int32)
    return (q, *planes, table, lengths), want.view_as(q)


@pytest.mark.arch("gfx1250")
@pytest.mark.parametrize(
    "kv_heads, plan_rows, kernel",
    [
        (1, None, "paged"),
        (4, None, "paged"),
        (4, 25, "paged"),
        (1, None, "reuse"),
        (4, None, "reuse"),
        (1, None, "reuse-v3"),
        (4, None, "reuse-v3"),
    ],
    ids=["tp4", "tp1", "chunks", "tp4-reuse", "tp1-reuse", "tp4-v3", "tp1-v3"],
)
def test_attention_matches_the_dequantized_reference(
    kv_heads, plan_rows, kernel, monkeypatch
):
    """One and four KV heads a rank (TP4, TP1), rows past one plan's in chunks, and
    aiter's reuse prefill kernel, as it routes so small a grid and on v3."""
    from atom.model_ops import base_attention
    from atom.model_ops.minimax_m3.sparse_attn_nvfp4 import (
        nvfp4_sparse_attention,
        row_chunks,
    )

    if plan_rows is not None:
        limit = plan_rows * kv_heads
        monkeypatch.setattr(base_attention, "_FLYDSL_PLAN_MAX_BATCH", 1)
        monkeypatch.setattr(base_attention, "_flydsl_plan_max_batch", lambda: limit)
        assert len(row_chunks(96, kv_heads)) > 1
    launches, prefill = route_prefill(monkeypatch, kernel), kernel != "paged"
    args, want = attention_case(kv_heads)
    out = nvfp4_sparse_attention(*args, D**-0.5, prefill=prefill)
    assert len(launches) == prefill
    # aiter multiplies V by FP8 weights; a wrong page, head, length or scale is
    # an error of 0.1 or more here.
    torch.testing.assert_close(out.float(), want, atol=5e-2, rtol=2e-2)
