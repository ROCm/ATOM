# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""`triton_fused_norm_rope_cache` (the GemmaRMSNorm + neox RoPE + SHUFFLE
KV-cache write of the MHA layers that call it: Qwen3-Next, Qwen3.5 with
M-RoPE, MiniMax-M3's dense layers) against a plain torch reference written
from the formulas, not from the kernel:

- q, k: ``x * rsqrt(mean(x^2) + eps) * (1 + w)`` in fp32, then neox RoPE on
  the first ``rotary_dim`` dims (plain, sectioned M-RoPE or interleaved
  M-RoPE positions), the rest passed through;
- the cache: K roped and V as is, at ``slot`` (pad slots, ``-1``, write
  nothing) in the SHUFFLE layouts K ``[B, H, D/X, BS, X]`` and V
  ``[B, H, BS/X, D, X]``; FP8 per token and head with scale ``amax / max``.

fp32 sums can round in another order, so the bound is one bf16 ulp of the
row's absmax for q_out / k_out, and one fp8 code step for the FP8 cache."""

from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("triton")
pytestmark = pytest.mark.skipif(
    not torch.version.hip or not torch.cuda.is_available(), reason="requires a ROCm GPU"
)

MAXPOS = 4096


def _norm(x, w, eps):
    x = x.float()
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * (1.0 + w.float())


def _freq_positions(positions, R, section, interleaved):
    """[T, R/2] the position each frequency reads."""
    f = torch.arange(R // 2, device=positions.device)
    if positions.ndim == 1:
        return positions[:, None].expand(-1, R // 2)
    t, h, w = positions
    if interleaved:
        use_h = (f % 3 == 1) & (f < 3 * section[1])
        use_w = (f % 3 == 2) & (f < 3 * section[2])
    else:
        use_h = (f >= section[0]) & (f < section[0] + section[1])
        use_w = f >= section[0] + section[1]
    pos = torch.where(use_h, h[:, None], t[:, None])
    return torch.where(use_w, w[:, None], pos)


def _rope(x, positions, cos, sin, R, section, interleaved):
    """neox RoPE on x [T, heads, D] (fp32), cos/sin [MAXPOS, R/2]."""
    pos = _freq_positions(positions, R, section, interleaved)  # [T, R/2]
    f = torch.arange(R // 2, device=x.device)
    c = cos[pos, f].float()[:, None, :]
    s = sin[pos, f].float()[:, None, :]
    x1, x2 = x[..., : R // 2], x[..., R // 2 : R]
    return torch.cat([x1 * c - x2 * s, x2 * c + x1 * s, x[..., R:]], dim=-1)


def _ulp_bound(got, ref):
    amax = ref.float().abs().amax(-1, keepdim=True).clamp_min(1e-30)
    ulp = torch.exp2(torch.floor(torch.log2(amax)) - 7)
    assert ((got.float() - ref.float()).abs() <= ulp).all()


@pytest.mark.parametrize("fp8", [False, True])
@pytest.mark.parametrize("mode", ["rope", "mrope", "mrope_interleaved"])
@pytest.mark.parametrize("nq, nkv, D, R", [(8, 1, 128, 64), (4, 2, 256, 256)])
@pytest.mark.parametrize("T", [1, 37, 256])
def test_matches_a_torch_reference(fp8, mode, nq, nkv, D, R, T):
    from atom.model_ops.triton_fused_qkv_norm_rope_cache import (
        triton_fused_norm_rope_cache,
    )

    torch.manual_seed(T + nq + 10 * fp8 + len(mode))
    dev = "cuda"
    qkv = (torch.randn(T, (nq + 2 * nkv) * D, device=dev) * 2).to(torch.bfloat16)
    q, k, v = qkv.split([nq * D, nkv * D, nkv * D], dim=-1)  # strided views
    inv = 1.0 / (10000 ** (torch.arange(0, R, 2, device=dev).float() / R))
    ang = torch.arange(MAXPOS, device=dev).float()[:, None] * inv[None, :]
    cos, sin = ang.cos().to(torch.bfloat16), ang.sin().to(torch.bfloat16)
    rot = SimpleNamespace(
        rotary_dim=R, cos_cache=cos[:, None, None, :], sin_cache=sin[:, None, None, :]
    )
    section, interleaved = None, mode == "mrope_interleaved"
    if mode == "rope":
        positions = torch.randint(0, MAXPOS, (T,), device=dev)
    else:
        positions = torch.randint(0, MAXPOS, (3, T), device=dev)
        h = R // 2
        section = [h - 2 * (h // 4), h // 4, h // 4]
        rot.mrope_section, rot.mrope_interleaved = section, interleaved
    eps = 1e-6  # the kernel normalises q and k with q_norm's eps
    qn = SimpleNamespace(
        weight=(torch.randn(D, device=dev) * 0.3).to(torch.bfloat16),
        variance_epsilon=eps,
    )
    kn = SimpleNamespace(
        weight=(torch.randn(D, device=dev) * 0.3).to(torch.bfloat16),
        variance_epsilon=eps,
    )
    dt = torch.float8_e4m3fn if fp8 else torch.bfloat16
    if fp8:
        from aiter import dtypes

        dt = dtypes.fp8
    X = 16 // torch.empty(0, dtype=dt).element_size()
    P, BS = 64, 16
    kc = torch.zeros(P, nkv, D // X, BS, X, device=dev, dtype=dt)
    vc = torch.zeros(P, nkv, BS // X, D, X, device=dev, dtype=dt)
    ks = torch.zeros(P, nkv, BS, device=dev) if fp8 else None
    vs = torch.zeros(P, nkv, BS, device=dev) if fp8 else None
    slots = torch.randperm(P * BS, device=dev)[:T].to(torch.int64)
    slots[2::5] = -1  # T=1 keeps its one live row; longer batches get pads

    q_out, k_out = triton_fused_norm_rope_cache(
        q, k, v, positions, qn, kn, rot, nq, nkv, D, kc, vc, ks, vs, slots,
        "fp8" if fp8 else "auto",
    )  # fmt: skip

    q3, k3 = q.view(T, nq, D), k.reshape(T, nkv, D)
    q_ref = _rope(
        _norm(q3, qn.weight, eps), positions, cos, sin, R, section, interleaved
    )
    k_ref = _rope(
        _norm(k3, kn.weight, eps), positions, cos, sin, R, section, interleaved
    )
    _ulp_bound(q_out.view(T, nq, D), q_ref)
    _ulp_bound(k_out.view(T, nkv, D), k_ref)

    # the cache, read back out of the SHUFFLE layouts
    live = slots >= 0
    sl = slots[live]
    blk, off = sl // BS, sl % BS
    d = torch.arange(D, device=dev)
    k_rows = kc[blk[:, None, None], torch.arange(nkv, device=dev)[None, :, None],
                (d // X)[None, None, :], off[:, None, None], (d % X)[None, None, :]]  # fmt: skip
    v_rows = vc[blk[:, None, None], torch.arange(nkv, device=dev)[None, :, None],
                (off // X)[:, None, None], d[None, None, :], (off % X)[:, None, None]]  # fmt: skip
    k_live, v_live = k_ref[live], v.reshape(T, nkv, D)[live].float()
    if fp8:
        fmax = float(torch.finfo(dt).max)
        k_sc, v_sc = ks[blk, :, off], vs[blk, :, off]  # [n, nkv]
        for got_sc, ref in ((k_sc, k_live), (v_sc, v_live)):
            want = ref.abs().amax(-1) / fmax
            want = torch.where(want == 0, torch.ones_like(want), want)
            torch.testing.assert_close(got_sc, want, rtol=1e-5, atol=0)
        for rows, sc, ref in ((k_rows, k_sc, k_live), (v_rows, v_sc, v_live)):
            want = (ref / sc[..., None]).to(dt).float()
            got = rows.float()
            # one code step of the target's e4m3 grid
            step = torch.exp2(torch.floor(torch.log2(want.abs().clamp_min(2**-9))) - 3)
            assert ((got - want).abs() <= step).all()
    else:
        _ulp_bound(k_rows, k_live)
        assert torch.equal(v_rows, v.reshape(T, nkv, D)[live])
    # pad slots and untouched pages stay zero
    written = torch.zeros(P * BS, dtype=torch.bool, device=dev)
    written[sl] = True
    unwritten = (~written).nonzero().squeeze(1)
    ub, uo = unwritten // BS, unwritten % BS
    bits = torch.uint8 if fp8 else torch.int16
    assert not kc.view(bits)[ub, :, :, uo].any()
    assert not vc.view(bits)[ub, :, uo // X, :, uo % X].any()
