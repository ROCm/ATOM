# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""DFlash2's fused q/k RMSNorm + neox RoPE + KV cache write
(`dflash2_kv_write`), against a torch reference that rounds where the unfused
ops round: bf16 after the norm, bf16 after the rotation, the fp8 clamp."""

from __future__ import annotations

import importlib

import pytest
import torch

kv_write = importlib.import_module("atom.model_ops.dflash2_kv_write")

DEV = "cuda"
D, PAGE, EPS = 128, 16, 1e-6


def _rope_cache(max_pos, theta=5e6):
    inv = 1.0 / theta ** (torch.arange(0, D, 2, device=DEV).float() / D)
    freqs = torch.arange(max_pos, device=DEV).float()[:, None] * inv[None]
    return freqs.cos().to(torch.bfloat16), freqs.sin().to(torch.bfloat16)


def _norm_rope(x, w, cos, sin, positions):
    x = x.float().view(x.shape[0], -1, D)
    n = (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS) * w.float()).to(
        torch.bfloat16
    )
    n = n.float()
    c = cos[positions].float()[:, None]
    s = sin[positions].float()[:, None]
    x1, x2 = n[..., : D // 2], n[..., D // 2 :]
    return torch.cat([x1 * c - x2 * s, x2 * c + x1 * s], -1).to(torch.bfloat16)


def _store(cache, rows, slots):
    flat = cache.view(-1, *cache.shape[2:])
    live = slots >= 0
    if cache.dtype.itemsize == 1:
        maximum = torch.finfo(cache.dtype).max
        rows = rows.float().clamp(-maximum, maximum)
    flat[slots[live]] = rows[live].to(cache.dtype)


def _close(actual, expected):
    """Equal but for an ulp of an fp32 rsqrt or fma on a few elements."""
    a, e = actual.float(), expected.float()
    differ = (a != e).float().mean().item()
    assert differ < 1e-3, f"{differ:.2e} of elements differ"
    torch.testing.assert_close(a, e, rtol=1.6e-2, atol=1.6e-2)


@pytest.mark.parametrize("kv_dtype", [torch.bfloat16, torch.float8_e4m3fn])
@pytest.mark.parametrize("rows", [8, 300])
def test_block_query_and_cache_match_the_unfused_ops(kv_dtype, rows):
    torch.manual_seed(rows)
    nq, nkv, entries = 16, 2, 64
    cos, sin = _rope_cache(4096)
    qkv = torch.randn(rows, (nq + 2 * nkv) * D, device=DEV).mul(3).to(torch.bfloat16)
    q, k, v = qkv.split([nq * D, nkv * D, nkv * D], dim=-1)
    qw = torch.rand(D, device=DEV).add(0.5).to(torch.bfloat16)
    kw = torch.rand(D, device=DEV).add(0.5).to(torch.bfloat16)
    positions = torch.randint(0, 4096, (rows,), device=DEV)
    slots = torch.randperm(entries * PAGE, device=DEV)[:rows]
    slots[::7] = -1
    k_cache = torch.randn(entries, PAGE, nkv, D, device=DEV).to(kv_dtype)
    v_cache = torch.randn_like(k_cache, dtype=torch.float32).to(kv_dtype)
    k_ref, v_ref = k_cache.clone(), v_cache.clone()
    scale = torch.ones(1, device=DEV)

    q_out = kv_write.dflash2_norm_rope_cache(
        q,
        k,
        v,
        0,
        1,
        positions,
        slots,
        qw,
        kw,
        0,
        EPS,
        cos,
        sin,
        k_cache,
        v_cache,
        0,
        scale,
        scale,
    )

    _close(q_out.view(rows, nq, D), _norm_rope(q, qw, cos, sin, positions))
    _store(k_ref, _norm_rope(k, kw, cos, sin, positions), slots)
    _store(v_ref, v.view(rows, nkv, D), slots)
    _close(k_cache, k_ref)
    assert torch.equal(v_cache.view(torch.uint8), v_ref.view(torch.uint8))


def test_fp8_cache_clamps_after_scale_division():
    rows, nkv = 1, 1
    cos = torch.ones(1, D // 2, dtype=torch.bfloat16, device=DEV)
    sin = torch.zeros_like(cos)
    k = torch.ones(rows, nkv * D, dtype=torch.bfloat16, device=DEV)
    v = torch.full_like(k, 600)
    kw = torch.full((D,), 600, dtype=torch.bfloat16, device=DEV)
    positions = torch.zeros(rows, dtype=torch.int64, device=DEV)
    slots = torch.zeros(rows, dtype=torch.int64, device=DEV)
    cache_dtype = torch.float8_e4m3fn
    k_cache = torch.zeros(1, PAGE, nkv, D, dtype=cache_dtype, device=DEV)
    v_cache = torch.zeros_like(k_cache)
    scale = torch.full((1,), 2.0, dtype=torch.float32, device=DEV)

    kv_write.dflash2_norm_rope_cache(
        None,
        k,
        v,
        0,
        1,
        positions,
        slots,
        None,
        kw,
        0,
        EPS,
        cos,
        sin,
        k_cache,
        v_cache,
        0,
        scale,
        scale,
    )

    expected = torch.tensor(300.0, device=DEV).to(cache_dtype).float()
    torch.testing.assert_close(k_cache[0, 0].float(), expected.expand(nkv, D))
    torch.testing.assert_close(v_cache[0, 0].float(), expected.expand(nkv, D))


def test_one_launch_writes_every_layer_at_its_stride():
    torch.manual_seed(3)
    layers, nkv, entries, rows = 5, 2, 8, 40
    cos, sin = _rope_cache(1024)
    pool = torch.randn(layers, 2, entries, PAGE, nkv, D, device=DEV).to(torch.bfloat16)
    expected = pool.clone()
    kv = torch.randn(rows, layers * 2 * nkv * D, device=DEV).to(torch.bfloat16)
    kw = torch.rand(layers, D, device=DEV).add(0.5).to(torch.bfloat16)
    positions = torch.randint(0, 1024, (rows,), device=DEV)
    slots = torch.randperm(entries * PAGE, device=DEV)[:rows]
    caches = [pool[i, 0] for i in range(layers)]
    stride = kv_write.layer_stride(caches)
    assert stride == pool.stride(0)

    kv_write.dflash2_norm_rope_cache(
        None,
        kv[:, : nkv * D],
        kv[:, nkv * D : 2 * nkv * D],
        2 * nkv * D,
        layers,
        positions,
        slots,
        None,
        kw,
        kw.stride(0),
        EPS,
        cos,
        sin,
        pool[0, 0],
        pool[0, 1],
        stride,
        None,
        None,
    )

    for i in range(layers):
        k, v = kv.split(nkv * D, dim=-1)[2 * i : 2 * i + 2]
        _store(expected[i, 0], _norm_rope(k, kw[i], cos, sin, positions), slots)
        _store(expected[i, 1], v.reshape(rows, nkv, D), slots)
    _close(pool, expected)


LORA, PE = 512, 64


def _rope_interleaved(x, cos, sin, positions):
    c = cos[positions].float()[:, None]
    s = sin[positions].float()[:, None]
    x = x.float()
    x1, x2 = x[..., 0::2], x[..., 1::2]
    out = torch.stack((x1 * c - x2 * s, x2 * c + x1 * s), -1).flatten(-2)
    return out.to(torch.bfloat16)


def _latent(kv, w, cos, sin, positions):
    x = kv[:, :LORA].float()
    n = (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS) * w.float()).to(
        torch.bfloat16
    )
    pe = _rope_interleaved(kv[:, None, LORA:], cos, sin, positions)[:, 0]
    return torch.cat((n, pe), -1)[:, None]


def _mla_rope_cache(max_pos):
    inv = 1.0 / 5e4 ** (torch.arange(0, PE, 2, device=DEV).float() / PE)
    freqs = torch.arange(max_pos, device=DEV).float()[:, None] * inv[None]
    return freqs.cos(), freqs.sin()


@pytest.mark.parametrize("kv_dtype", [torch.bfloat16, torch.float8_e4m3fn])
@pytest.mark.parametrize("rows", [9, 300])
def test_mla_query_and_latent_match_the_unfused_ops(kv_dtype, rows):
    torch.manual_seed(rows)
    nq, nope, entries = 12, 128, 64
    cos, sin = _mla_rope_cache(4096)
    q = torch.randn(rows, nq * (nope + PE), device=DEV).mul(3).to(torch.bfloat16)
    q_pe = q.view(rows, nq, nope + PE)[..., nope:]
    q_lat = torch.randn(nq, rows, LORA, device=DEV).to(torch.bfloat16)
    qkv_a = torch.randn(rows, 1536 + LORA + PE, device=DEV).mul(3).to(torch.bfloat16)
    kv = qkv_a[:, 1536:]
    w = torch.rand(LORA, device=DEV).add(0.5).to(torch.bfloat16)
    positions = torch.randint(0, 4096, (rows,), device=DEV)
    slots = torch.randperm(entries * PAGE, device=DEV)[:rows]
    slots[::7] = -1
    k_cache = torch.randn(entries, PAGE, 1, LORA + PE, device=DEV).to(kv_dtype)
    v_cache = torch.randn_like(k_cache, dtype=torch.float32).to(kv_dtype)
    k_ref, v_ref = k_cache.clone(), v_cache.clone()
    scale = torch.ones(1, device=DEV)

    query = kv_write.dflash2_mla_rows(
        q_lat,
        q_pe,
        kv,
        LORA + PE,
        1,
        positions,
        slots,
        w,
        0,
        EPS,
        cos,
        sin,
        k_cache,
        v_cache,
        0,
        scale,
        scale,
    )

    expected = torch.cat(
        (q_lat.transpose(0, 1), _rope_interleaved(q_pe, cos, sin, positions)), -1
    )
    _close(query, expected)
    latent = _latent(kv, w, cos, sin, positions)
    _store(k_ref, latent, slots)
    _store(v_ref, latent, slots)
    _close(k_cache, k_ref)
    _close(v_cache, v_ref)


def test_mla_fp8_cache_clamps_after_scale_division():
    cos = torch.ones(1, PE // 2, dtype=torch.float32, device=DEV)
    sin = torch.zeros_like(cos)
    kv = torch.cat(
        (
            torch.ones(1, LORA, dtype=torch.bfloat16, device=DEV),
            torch.full((1, PE), 600, dtype=torch.bfloat16, device=DEV),
        ),
        dim=-1,
    )
    weight = torch.full((LORA,), 600, dtype=torch.bfloat16, device=DEV)
    positions = torch.zeros(1, dtype=torch.int64, device=DEV)
    slots = torch.zeros(1, dtype=torch.int64, device=DEV)
    cache_dtype = torch.float8_e4m3fn
    k_cache = torch.zeros(1, PAGE, 1, LORA + PE, dtype=cache_dtype, device=DEV)
    v_cache = torch.zeros_like(k_cache)
    scale = torch.full((1,), 2.0, dtype=torch.float32, device=DEV)

    kv_write.dflash2_mla_rows(
        None,
        None,
        kv,
        0,
        1,
        positions,
        slots,
        weight,
        0,
        EPS,
        cos,
        sin,
        k_cache,
        v_cache,
        0,
        scale,
        scale,
    )

    expected = torch.tensor(300.0, device=DEV).to(cache_dtype).float()
    torch.testing.assert_close(k_cache[0, 0].float(), expected.expand(1, LORA + PE))
    torch.testing.assert_close(v_cache[0, 0].float(), expected.expand(1, LORA + PE))


def test_mla_one_launch_writes_every_layer_at_its_stride():
    torch.manual_seed(5)
    layers, entries, rows = 5, 8, 40
    cos, sin = _mla_rope_cache(1024)
    pool = torch.randn(layers, 2, entries, PAGE, 1, LORA + PE, device=DEV).to(
        torch.bfloat16
    )
    expected = pool.clone()
    kv = torch.randn(rows, layers * (LORA + PE), device=DEV).to(torch.bfloat16)
    w = torch.rand(layers, LORA, device=DEV).add(0.5).to(torch.bfloat16)
    positions = torch.randint(0, 1024, (rows,), device=DEV)
    slots = torch.randperm(entries * PAGE, device=DEV)[:rows]
    stride = kv_write.layer_stride([pool[i, 0] for i in range(layers)])

    assert (
        kv_write.dflash2_mla_rows(
            None,
            None,
            kv,
            LORA + PE,
            layers,
            positions,
            slots,
            w,
            w.stride(0),
            EPS,
            cos,
            sin,
            pool[0, 0],
            pool[0, 1],
            stride,
            None,
            None,
        )
        is None
    )

    for i in range(layers):
        part = kv[:, i * (LORA + PE) : (i + 1) * (LORA + PE)]
        latent = _latent(part, w[i], cos, sin, positions)
        _store(expected[i, 0], latent, slots)
        _store(expected[i, 1], latent, slots)
    _close(pool, expected)


def test_layer_stride_needs_one_fixed_step():
    pool = torch.zeros(4, 3, 5, device=DEV)
    assert kv_write.layer_stride([pool[i] for i in range(4)]) == 15
    assert kv_write.layer_stride([pool[0]]) == 0
    assert kv_write.layer_stride([pool[0], pool[1], pool[3]]) == -1
    assert kv_write.layer_stride([pool[0], pool[1, :2]]) == -1
    assert kv_write.layer_stride([pool[0], pool[1].view(torch.int32)]) == -1


def test_positions_in_range_is_one_flag():
    big = torch.arange(5000, device=DEV)
    assert bool(kv_write.positions_in_range(big, 4999))
    assert not bool(kv_write.positions_in_range(big, 4998))
    assert not bool(kv_write.positions_in_range(torch.tensor([3, -1], device=DEV), 9))
    assert bool(kv_write.positions_in_range(big[:0], 0))
