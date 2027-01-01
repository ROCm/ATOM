# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""ATOM_K31_SMALL q / v with BF16 absorb weights (ATOM_MLA_ABSORB_BF16) against the stock
path of ``MLAAttention``: batched_gemm_bf16 + fused_qk_rope_concat_and_cache_mla for q,
batched_gemm_bf16 (+ sigmoid_mul under vg) for v. The KV cache rows must be the same bits;
q_out / the V-up may differ where the GEMM's fp32 sum rounds to another bf16.

``python tests/gpu/model_ops/test_k31_small_bf16.py [rows,...]`` prints the differences and
the times (median of warm runs) of both paths."""

import sys
from types import SimpleNamespace

import pytest
import torch

from atom.model_ops import k31_kern, k31_small
from atom.model_ops.attention_mla import MLAAttention
from atom.model_ops.rotary_embedding import NoPositionalRotaryEmbedding, RotaryEmbedding
from atom.model_ops.triton_fused_sigmoid_mul_quant import sigmoid_mul

H, L, P, R, V = 96, 512, 128, 64, 128
FP8 = torch.float8_e4m3fn
pytestmark = pytest.mark.arch("gfx950")


def _layer(rope_cls, seed=0):
    dev = torch.device("cuda")
    g = torch.Generator(device=dev).manual_seed(seed)
    rope = rope_cls(R, R, 1 << 17, 10000.0, True, torch.bfloat16).to(dev)
    one = torch.ones(1, device=dev)
    return SimpleNamespace(
        num_heads=H, num_kv_heads=1, kv_lora_rank=L, qk_nope_head_dim=P,
        qk_rope_head_dim=R, qk_head_dim=P + R, v_head_dim=V, dcp_world_size=1,
        qrep_enabled=False, use_seg_mla=False, kv_shuffled=False,
        _fused_q_head_pad=False, rotary_emb=rope, q_proj=lambda x, s: x,
        _q_scale=one, _k_scale=one.clone(), one_scale=one,
        W_K=(torch.randn(H, L, P, device=dev, generator=g) * 0.05).bfloat16(),
        W_K_scale=None,
        W_V=(torch.randn(H, V, L, device=dev, generator=g) * 0.05).bfloat16(),
        W_V_scale=None,
    ), g


def _q_inputs(layer, g, t, slots_total=1 << 16):
    dev = layer.W_K.device
    q = torch.randn(t, H * (P + R), device=dev, generator=g).bfloat16()
    k_nope = torch.randn(t, 1, L, device=dev, generator=g).bfloat16()
    k_rope = torch.randn(t, 1, R, device=dev, generator=g).bfloat16()
    pos = torch.randint(0, 1 << 16, (t,), device=dev, generator=g)
    slots = torch.randperm(slots_total, device=dev, generator=g)[:t]
    slots[::97] = -1  # padded rows write no cache entry
    meta = SimpleNamespace(dtype_q=FP8, slot_mapping=slots)
    cache = torch.zeros(slots_total, 1, L + R, dtype=FP8, device=dev)
    return q, k_nope, k_rope, pos, meta, cache


def _stock_q(layer, q, k_nope, k_rope, pos, meta, cache):
    q_nope, q_rope = MLAAttention._q_proj_and_k_up_proj(layer, q, x_scale=None)
    return MLAAttention._write_q_out(
        layer, q_nope, q_rope, k_nope, k_rope, pos, cache, meta, False,
        meta.slot_mapping,
    )


def _fp8_diff(a, b):
    """(elements whose bits differ, max |a - b|, max |a - b| / |b|)."""
    n = int((a.view(torch.uint8) != b.view(torch.uint8)).sum())
    af, bf = a.float(), b.float()
    d = (af - bf).abs()
    return n, float(d.max()), float((d / bf.abs().clamp_min(1e-6)).max())


def run_q(t, rope_cls=NoPositionalRotaryEmbedding):
    layer, g = _layer(rope_cls)
    q, k_nope, k_rope, pos, meta, cache = _q_inputs(layer, g, t)
    k31_small.ON = frozenset()
    cache_ref = cache.clone()
    ref = _stock_q(layer, q, k_nope, k_rope.clone(), pos, meta, cache_ref)
    k31_small.install(q.device, "q")
    out = k31_small.mla_q(layer, q, None, k_nope, k_rope.clone(), pos, cache, meta)
    assert out is not None, "mla_q declined BF16 weights"
    torch.cuda.synchronize()
    real = meta.slot_mapping >= 0  # the stock kernel leaves q_out of a padded row unwritten
    return _fp8_diff(out[real], ref[real]), int((cache.view(torch.uint8) != cache_ref.view(torch.uint8)).sum())


def run_v(t, gated):
    layer, g = _layer(NoPositionalRotaryEmbedding)
    dev = layer.W_V.device
    x = torch.randn(t, H, L, device=dev, generator=g).bfloat16()
    gate = (torch.randn(t, H * V, device=dev, generator=g) * 4).bfloat16()
    k31_small.ON, k31_kern.vgate = frozenset(), gated
    layer.k31_gate = gate if gated else None
    ref = MLAAttention._v_up_proj(layer, x)
    if gated:
        assert layer.k31_gate is gate  # the stock V-up leaves it to sigmoid_mul
        ref = sigmoid_mul(ref.view(t, -1), gate).view(t, H, V)
    k31_small.install(dev, "v,vg")
    layer.k31_gate = gate if gated else None
    out = MLAAttention._v_up_proj(layer, x)
    assert layer.k31_gate is None, "the gate was not taken"
    torch.cuda.synchronize()
    k31_kern.vgate = False
    n = int((out.view(torch.int16) != ref.view(torch.int16)).sum())
    d = (out.float() - ref.float()).abs()
    return n, float(d.max()), float((d / ref.float().abs().clamp_min(1e-6)).max())


@pytest.mark.parametrize("t", [2048, 8192, 16384])
@pytest.mark.parametrize("rope_cls", [NoPositionalRotaryEmbedding, RotaryEmbedding])
def test_mla_q_bf16_matches_stock(t, rope_cls):
    (n, _, rel), cache_diff = run_q(t, rope_cls)
    assert cache_diff == 0
    # one fp8 step (2^-3 relative) where the bf16 K-up rounded the other way, rarely
    assert n <= t * H * (L + R) * 1e-3 and rel <= 0.125 + 1e-6


@pytest.mark.parametrize("t", [2048, 8192, 16384])
@pytest.mark.parametrize("gated", [False, True])
def test_mla_v_bf16_matches_stock(t, gated):
    n, _, rel = run_v(t, gated)
    # one bf16 step (2^-7 relative; 2^-6 after the gate) where the fp32 sums differ
    assert n <= t * H * V * 1e-2 and rel <= 2 ** -6 + 1e-6


def _time(fn, it=50, warm=5):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    s, e, r = torch.cuda.Event(True), torch.cuda.Event(True), []
    for _ in range(it):
        s.record()
        fn()
        e.record()
        torch.cuda.synchronize()
        r.append(s.elapsed_time(e))
    return sorted(r)[len(r) // 2] * 1e3


def bench(t):
    layer, g = _layer(NoPositionalRotaryEmbedding)
    q, k_nope, k_rope, pos, meta, cache = _q_inputs(layer, g, t)
    x = torch.randn(t, H, L, device=q.device, generator=g).bfloat16()
    gate = (torch.randn(t, H * V, device=q.device, generator=g) * 4).bfloat16()
    out = torch.empty(t, H, V, dtype=torch.bfloat16, device=q.device)
    xt = x.transpose(0, 1)
    k31_small.ON = frozenset()
    stock_q = _time(lambda: _stock_q(layer, q, k_nope, k_rope, pos, meta, cache))
    stock_v = _time(lambda: MLAAttention._v_up_proj(layer, x))
    stock_g = _time(lambda: sigmoid_mul(out.view(t, -1), gate))
    k31_small.install(q.device, "q,v,vg")
    new_q = _time(lambda: k31_small.mla_q(layer, q, None, k_nope, k_rope, pos, cache, meta))
    new_v = _time(lambda: k31_small.mla_v(xt, layer.W_V, None, out))
    new_vg = _time(lambda: k31_small.mla_v(xt, layer.W_V, None, out, gate.view(t, H, V)))
    # the FP8 kernels on the same rows, for reference
    w8 = layer.W_K.float().abs().amax() / 448
    layer.W_K, layer.W_K_scale = (layer.W_K.float() / w8).to(FP8), w8.view(1)
    wv8 = layer.W_V.float().abs().amax() / 448
    W_V8 = (layer.W_V.float() / wv8).to(FP8)
    fp8_q = _time(lambda: k31_small.mla_q(layer, q, None, k_nope, k_rope, pos, cache, meta))
    fp8_v = _time(lambda: k31_small.mla_v(xt, W_V8, wv8.view(1), out))
    print(
        f"T={t}: stock q {stock_q:.1f} us (bmm+rope/cache), v {stock_v:.1f} + gate {stock_g:.1f} us "
        f"= {stock_q + stock_v + stock_g:.1f} | bf16 small q {new_q:.1f}, v {new_v:.1f}, v+gate {new_vg:.1f} "
        f"= {new_q + new_vg:.1f} us | fp8 small q {fp8_q:.1f}, v {fp8_v:.1f}",
        flush=True,
    )


if __name__ == "__main__":
    torch.cuda.set_device(0)
    for t in [int(r) for r in (sys.argv[1] if len(sys.argv) > 1 else "2048,8192,16384").split(",")]:
        for rope_cls in (NoPositionalRotaryEmbedding, RotaryEmbedding):
            (n, a, rel), cd = run_q(t, rope_cls)
            print(f"T={t} q {rope_cls.__name__}: q_out fp8 elems differing (rows with a slot) {n}, max abs {a:.4g}, max rel {rel:.4g}; kv cache bytes differing {cd}")
        for gated in (False, True):
            n, a, rel = run_v(t, gated)
            print(f"T={t} v gate={gated}: bf16 elems differing {n} / {t * H * V} ({n / (t * H * V):.2e}),"
                  f" max abs {a:.4g}, max rel {rel:.4g}")
        bench(t)
