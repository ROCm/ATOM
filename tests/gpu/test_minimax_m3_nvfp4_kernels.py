# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""MiniMax-M3 NVFP4 sparse KV kernels, against torch:

- the values the K/V store kernel wrote, dequantized, equal a torch quantizer's;
  padding is skipped;
- a layer's write of a step (gfx1250), at scattered slots, against the fused kernel's
  own BF16 write;
- the attention (gfx1250) against softmax attention over the dequantized cache, and its
  FP8 and MXFP8 outputs against its own BF16 output quantized, on the paged decode and
  on aiter's reuse prefill kernel.
"""

import importlib
from types import SimpleNamespace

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


def empty_planes(pages, kv_heads):
    """K payload, K scales, V payload, V scales."""
    return [
        torch.zeros(pages, kv_heads, PAGE, D // n, dtype=torch.uint8, device=DEV)
        for n in (2, 16, 2, 16)
    ]


@pytest.mark.parametrize("heads", [1, 2])
def test_kv_store_matches_torch_and_skips_padding(heads):
    from atom.model_ops.minimax_m3.nvfp4_kernels.store import kv_nvfp4_store

    torch.manual_seed(1)
    blocks, tokens = 16, 700
    stage = torch.randn(6, 2, PAGE, heads, D, device=DEV, dtype=torch.bfloat16) * 3
    slots = torch.randperm(blocks * PAGE, device=DEV)[:tokens].to(torch.int64)
    slots[3] = -1  # a graph pad row: must not be written
    planes = empty_planes(blocks, heads)
    kv_nvfp4_store(stage, slots, *planes)
    kept = slots[slots >= 0]
    for side, (payload, scale) in enumerate((planes[:2], planes[2:])):
        got = dequant(payload, scale).transpose(1, 2).flatten(0, 1)
        want = torch.zeros_like(got)
        want[kept] = quantize_ref(stage[:, side].flatten(0, 1)[:tokens][slots >= 0])
        assert torch.equal(got, want)


def norm():
    weight = torch.rand(D, device=DEV, dtype=torch.bfloat16) + 0.5
    return SimpleNamespace(weight=weight, variance_epsilon=1e-6)


@pytest.mark.arch("gfx1250")
@pytest.mark.parametrize("kv_heads", [1, 4])
def test_a_layer_writes_a_step_at_its_slots(kv_heads, monkeypatch):
    """`rope_cache` over more than one stage page, on a pool smaller than the stage."""
    import aiter

    from atom.model_ops.attention_mha import SparseMHAPagedAttentionImpl

    monkeypatch.setenv("ATOM_M3_SPARSE_KV_NVFP4", "1")
    write, calls = aiter.fused_qknorm_idxrqknorm, []
    monkeypatch.setattr(
        aiter,
        "fused_qknorm_idxrqknorm",
        lambda *args, **kw: calls.append((args, kw)) or write(*args, **kw),
    )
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
    impl.index_cache = torch.zeros(pages, PAGE, D, device=DEV).to(torch.float8_e4m3fn)
    stage = torch.full((6, 2, PAGE, kv_heads, D), 99.0, device=DEV)
    impl.kv_stage = stage.bfloat16()
    impl.kv_stage_slots = torch.arange(6 * PAGE, device=DEV)
    planes = empty_planes(pages, kv_heads)
    slots = torch.randperm(pages * PAGE, device=DEV)[:tokens]
    slots[[7, 299]] = -1  # padding
    width = (heads + 3 * kv_heads + 1) * D
    qkv = torch.randn(tokens, width, device=DEV).bfloat16()
    names = ("k_cache", "k_scale", "v_cache", "v_scale")
    layer = SimpleNamespace(**dict(zip(names, planes)))
    ctx = SimpleNamespace(
        attn_metadata=SimpleNamespace(slot_mapping=slots),
        kv_cache_data={"layer_0": layer},
    )
    position = torch.arange(tokens, device=DEV) + 5
    q = impl.rope_cache(None, None, None, qkv.clone(), position, ctx)[0]

    # The same kernel writing BF16 rows straight at the slots.
    want_k = torch.zeros(pages, PAGE, kv_heads, D, device=DEV, dtype=torch.bfloat16)
    want_v, want_index = torch.zeros_like(want_k), torch.zeros_like(impl.index_cache)
    want_q = torch.empty(tokens, heads * D, device=DEV, dtype=torch.bfloat16)
    want_index_q = torch.empty(tokens, kv_heads * D, device=DEV, dtype=torch.bfloat16)
    ((args, kw),) = calls
    args = (
        *(qkv, *args[1:12], slots, want_k, want_v, want_index, PAGE),
        *(want_q, want_index_q, slots),
    )
    write(*args, **kw)
    torch.cuda.synchronize()
    kept = slots[slots >= 0]
    for (payload, scale), want in ((planes[:2], want_k), (planes[2:], want_v)):
        got = dequant(payload, scale).transpose(1, 2).flatten(0, 1)
        expected = torch.zeros_like(got)
        expected[kept] = quantize_ref(want.flatten(0, 1)[kept])
        assert torch.equal(got, expected)
    assert torch.equal(q.flatten(1), want_q)
    assert torch.equal(impl._index_q.flatten(1), want_index_q)
    assert torch.equal(impl.index_cache.view(torch.uint8), want_index.view(torch.uint8))


def attention_case(kv_heads, rows=96, first=0, full_pages=128, topk=16):
    """One step's rows over a random cache: ``nvfp4_sparse_attention``'s arguments up
    to the softmax scale, and the fp32 output over the dequantized cache.

    Every page has a K and a V direction of its own, so reading another page, head or
    length moves a row's output far beyond the tolerance. Each row has a tail page of
    its own, whose V past the row's last token is large. The lengths include ``first`` (an
    empty row), one token and page boundaries, and full top-k windows from row 32 on. A
    row shares 14 of 16 pages with the one before, as in a prompt; every 32 rows a request
    starts on others, and rows 40 to 47 share none."""
    from atom.model_ops.minimax_m3.nvfp4_kernels.store import kv_nvfp4_store

    g = torch.Generator().manual_seed(5)
    tokens = torch.randint(1, topk * PAGE + 1, (rows,), generator=g)
    tokens[:5] = torch.tensor([first, 1, PAGE, PAGE + 1, topk * PAGE])
    tokens[32:] = (topk - 1) * PAGE + 1 + tokens[32:] % PAGE
    pages = full_pages + rows
    stage = torch.randn(pages, 2, 1, kv_heads, D, generator=g)
    stage = stage + 0.5 * torch.randn(pages, 2, PAGE, kv_heads, D, generator=g)
    table = torch.zeros(rows, kv_heads, topk, dtype=torch.int32)
    for row, n in enumerate(tokens.tolist()):
        held = -(-n // PAGE)
        if n % PAGE:
            stage[full_pages + row, 1, n % PAGE :] = 50.0
        if row % 32 == 0:
            orders = torch.rand(kv_heads, full_pages, generator=g).argsort()
        elif 40 <= row < 48:
            orders = orders.roll(topk - 1, 1)
        else:  # one of the pages in use for one that is not
            swap = [row % 15, 15 + row % 113]
            orders[:, swap] = orders[:, swap[::-1]]
        if n:
            picks = orders[:, :held].clone()
            picks[:, -1] = full_pages + row
            table[row, :, :held] = picks * kv_heads + torch.arange(kv_heads)[:, None]
    stage = stage.to(DEV, torch.bfloat16)
    planes = empty_planes(pages, kv_heads)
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


def route_prefill(monkeypatch, kernel):
    """Send every prefill to aiter's ``reuse`` kernel as ATOM calls it (v2 on grids as
    small as these) or to its v3; ``paged`` changes nothing. Returns the list its launches
    are counted in: an unserved shape falls back to the paged decode without a word."""
    from atom.model_ops.minimax_m3 import sparse_attn_nvfp4

    launches = []
    if kernel == "paged":
        return launches
    module = sparse_attn_nvfp4.reuse_prefill_module()
    if module is None:
        pytest.skip("this aiter has no pa_sparse_prefill (ROCm/aiter#8459)")
    launch = module.pa_sparse_prefill_nvfp4
    monkeypatch.setattr(
        module,
        "pa_sparse_prefill_nvfp4",
        lambda *args, **kw: launches.append(kw) or launch(*args, **kw),
    )
    monkeypatch.setattr(sparse_attn_nvfp4, "REUSE_PREFILL_MIN_ROWS", 1)
    if kernel == "v3":
        call = {"impl": "v3", "tile_rows": 8, "v3": {"min_ctas": 0, "mxfp8": True}}
        monkeypatch.setattr(module, "M31_PREFILL_CALL", call)
    return launches


@pytest.mark.arch("gfx1250")
@pytest.mark.parametrize("kernel", ["paged", "reuse", "v3"])
@pytest.mark.parametrize(
    "kv_heads, plan_rows", [(1, None), (4, None), (4, 25)], ids=["tp4", "tp1", "chunks"]
)
def test_attention_matches_the_dequantized_reference(
    kv_heads, plan_rows, kernel, monkeypatch
):
    """One and four KV heads a rank (TP4, TP1), and rows past one plan's: in chunks, or
    whole on the reuse kernel."""
    from atom.model_ops import base_attention
    from atom.model_ops.minimax_m3.sparse_attn_nvfp4 import nvfp4_sparse_attention

    if plan_rows is not None:
        limit = plan_rows * kv_heads
        monkeypatch.setattr(base_attention, "_FLYDSL_PLAN_MAX_BATCH", 1)
        monkeypatch.setattr(base_attention, "_flydsl_plan_max_batch", lambda: limit)
    launches, prefill = route_prefill(monkeypatch, kernel), kernel != "paged"
    args, want = attention_case(kv_heads)
    out = nvfp4_sparse_attention(*args, D**-0.5, prefill=prefill)
    assert len(launches) == prefill
    # aiter multiplies V by FP8 weights; a wrong page, head, length or scale is
    # an error of 0.1 or more here.
    torch.testing.assert_close(out.float(), want, atol=5e-2, rtol=2e-2)


@pytest.mark.arch("gfx1250")
@pytest.mark.parametrize("rows, pad", [(64, 0), (37, 11), (600, 0)])
def test_the_fp8_output_is_the_bf16_output_quantized(rows, pad, monkeypatch):
    """o_proj's per-token FP8 input, bit for bit, from the BF16 output the same call is
    made to store; a padded bucket's rows are zeros with a unit descale."""
    from aiter.ops.quant import dynamic_per_token_scaled_quant

    from atom.model_ops.minimax_m3.sparse_attn_nvfp4 import nvfp4_sparse_attention

    # The module: aiter.ops.flydsl exports the function under the module's name.
    flydsl_pa = importlib.import_module("aiter.ops.flydsl.pa_decode")
    pa_decode = flydsl_pa.pa_decode
    monkeypatch.setattr(
        flydsl_pa,
        "pa_decode",
        lambda *args, **kw: pa_decode(*args, **{**kw, "store_output": True}),
    )
    args, want = attention_case(1, rows, first=1)
    fp8 = torch.full((rows + pad, 16 * D), 0x7F, dtype=torch.uint8, device=DEV)
    scales = torch.full((rows + pad, 1), float("nan"), device=DEV)
    out = nvfp4_sparse_attention(
        *args,
        D**-0.5,
        quantized_output=fp8.view(torch.float8_e4m3fn),
        output_scale=scales,
    )
    want_fp8 = torch.zeros_like(fp8)
    want_scales = torch.ones_like(scales)
    dynamic_per_token_scaled_quant(
        want_fp8[:rows].view(torch.float8_e4m3fn),
        out.view(rows, -1),
        want_scales[:rows],
    )
    torch.cuda.synchronize()
    assert torch.equal(fp8, want_fp8) and torch.equal(scales, want_scales)
    torch.testing.assert_close(out.float(), want, atol=5e-2, rtol=2e-2)


@pytest.mark.arch("gfx1250")
@pytest.mark.parametrize("kernel", ["paged", "reuse", "v3"])
@pytest.mark.parametrize("kv_heads", [1, 4])
@pytest.mark.parametrize("rows, pad", [(8, 0), (64, 0), (37, 11), (512, 3)])
def test_the_mxfp8_output_is_the_bf16_output_quantized(
    rows, pad, kv_heads, kernel, monkeypatch
):
    """Bit for bit the same kernel's BF16 output's codes and scales from o_proj's ``quantize_fp8``; a
    padded bucket's rows are zeros with scales of 1.0 (byte 127)."""
    from atom.model_ops.blockscale import quantize_fp8
    from atom.model_ops.minimax_m3.sparse_attn_nvfp4 import nvfp4_sparse_attention

    launches, prefill = route_prefill(monkeypatch, kernel), kernel != "paged"
    args, _ = attention_case(kv_heads, rows, first=1)
    args[0][:, ::5] *= 16  # heads of very different output magnitude
    bf16 = nvfp4_sparse_attention(*args, D**-0.5, prefill=prefill)
    codes, scales = quantize_fp8(bf16.view(rows, -1))
    width = 16 * kv_heads * D
    fp8 = torch.full((rows + pad, width), 0x7F, dtype=torch.uint8, device=DEV)
    fp8_scales = torch.full_like(fp8[:, : width // 32], 0xFF)
    nvfp4_sparse_attention(
        *args,
        D**-0.5,
        quantized_output=fp8.view(torch.float8_e4m3fn),
        output_scale=fp8_scales.view(torch.float8_e8m0fnu),
        prefill=prefill,
    )
    assert len(launches) == 2 * prefill
    torch.cuda.synchronize()
    assert torch.equal(fp8[:rows], codes.view(torch.uint8))
    assert torch.equal(fp8_scales[:rows], scales.view(torch.uint8))
    assert not fp8[rows:].any() and (fp8_scales[rows:] == 127).all()
