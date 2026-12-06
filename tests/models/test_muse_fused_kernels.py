# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The fused FlyDSL element-wise/norm kernels of Muse Spark against the chains they replace.

Each kernel is compared with the Inductor-compiled original chain (the arithmetic the
server runs without the kernels) and with a float64 oracle. Needs a gfx950 GPU.
"""

import pytest
import torch

pytest.importorskip("aiter")

from atom.models import muse_fused_ops
from atom.models import muse_spark_math as msm


def _gfx950() -> bool:
    if not torch.cuda.is_available():
        return False
    from aiter.jit.utils.chip_info import get_gfx

    return get_gfx() == "gfx950"


pytestmark = pytest.mark.skipif(not _gfx950(), reason="needs a gfx950 GPU")

HIDDEN, EXPERT_DIM, TOP_K, HEAD_DIM = 8192, 4096, 8, 64
Q_HEADS, KV_HEADS = 32, 4
POST_EPS, EPS = 1e-8, 1e-5
ROWS = [1, 8, 56, 104, 2048]


def _compile(fn):
    torch._dynamo.config.cache_size_limit = 128
    return torch.compile(fn, dynamic=False)


def _check_bf16(actual, expected, width=None, exact_fraction=0.99):
    """bf16 outputs: nearly all elements identical, and every element within 2**-7 of the
    largest magnitude of its row (``width`` columns; one bf16 ulp is 2**-8 of it). An ulp
    count would blow up on the elements near zero, where one rounding step is many ulps.
    """
    assert actual.shape == expected.shape and actual.dtype == torch.bfloat16
    assert bool(torch.isfinite(actual.float()).all())
    a = actual.float().reshape(-1, width or actual.shape[-1])
    e = expected.float().reshape(-1, width or actual.shape[-1])
    row_max = e.abs().amax(-1, keepdim=True).clamp_min(1e-30)
    assert float(((a - e).abs() / row_max).max()) <= 2**-7
    assert float((a == e).float().mean()) >= exact_fraction


# ── residual-gate boundary ────────────────────────────────────────────────


def _boundary_ref(stream, x, alpha, beta, w_pre, w_next, post_eps, eps):
    """Original chain: post norm (input-scaled when ``w_pre``), residual gate, next input norm."""
    if w_pre is None:
        t = msm.muse_rms(x, None, post_eps).to(x.dtype)
    else:
        t = msm.muse_rms(w_pre * x.to(w_pre.dtype), None, post_eps).to(x.dtype)
    s2 = alpha * stream + beta * t.float()
    return s2, msm.muse_rms(s2, w_next, eps).to(torch.bfloat16)


def _boundary_oracle(stream, x, alpha, beta, w_pre, w_next):
    """float64 oracle: (new stream, next normed input, size of the two summands of the stream)."""
    xd = x.double() if w_pre is None else x.double() * w_pre.double()
    t = xd * torch.rsqrt(xd.pow(2).mean(-1, keepdim=True) + POST_EPS)
    s2 = alpha.double() * stream.double() + beta.double() * t
    out = s2 * torch.rsqrt(s2.pow(2).mean(-1, keepdim=True) + EPS) * w_next.double()
    scale = (alpha.double() * stream.double()).abs() + (beta.double() * t).abs()
    return s2, out, scale


@pytest.mark.parametrize("rows", ROWS)
@pytest.mark.parametrize("kind", ["randn", "heavy", "zero_rows"])
@pytest.mark.parametrize("input_scaled", [False, True])
def test_gate_boundary(rows, kind, input_scaled):
    torch.manual_seed(rows)
    dev = "cuda"
    alpha, beta = msm.residual_gate_coeffs(
        torch.randn(HIDDEN, device=dev).bfloat16(), 0.3
    )
    w_pre = (
        (1 + 0.2 * torch.randn(HIDDEN, device=dev)).bfloat16() if input_scaled else None
    )
    w_next = (1 + 0.2 * torch.randn(HIDDEN, device=dev)).bfloat16()
    stream = torch.randn(rows, HIDDEN, device=dev) * 5
    x = torch.randn(rows, HIDDEN, device=dev).bfloat16()
    if kind == "heavy":
        stream = stream * torch.exp(torch.randn(rows, 1, device=dev) * 1.5)
        x = (x.float() * torch.exp(torch.randn(rows, 1, device=dev) * 2)).bfloat16()
    if kind == "zero_rows":
        x[::3] = 0
        stream[::2] = 0
    stream = stream.contiguous()

    new_s, new_o = torch.ops.muse_fused.gate_boundary(
        x, stream, alpha, beta, w_pre, w_next, POST_EPS, EPS
    )
    ref_s, ref_o = _compile(_boundary_ref)(
        stream, x, alpha, beta, w_pre, w_next, POST_EPS, EPS
    )
    orc_s, _, scale = _boundary_oracle(stream, x, alpha, beta, w_pre, w_next)

    assert new_s.dtype == torch.float32 and new_o.dtype == torch.bfloat16

    # The stream is fp32: as close to the exact value, relative to the size of the two summands,
    # as the compiled chain is (the last bits of the products, the sum and the approximate rsqrt).
    def stream_err(s):
        return float(((s.double() - orc_s).abs() / scale.clamp_min(1e-30)).max())

    assert stream_err(new_s) <= 2 * stream_err(ref_s) + 2**-22
    _check_bf16(new_o, ref_o)


def test_gate_boundary_nan_row_stays_local():
    dev = "cuda"
    alpha, beta = msm.residual_gate_coeffs(
        torch.randn(HIDDEN, device=dev).bfloat16(), 0.3
    )
    w = (1 + 0.2 * torch.randn(HIDDEN, device=dev)).bfloat16()
    stream = torch.randn(8, HIDDEN, device=dev)
    x = torch.randn(8, HIDDEN, device=dev).bfloat16()
    x[3] = float("nan")
    _, out = torch.ops.muse_fused.gate_boundary(
        x, stream, alpha, beta, None, w, POST_EPS, EPS
    )
    bad = torch.nonzero(~torch.isfinite(out.float()).all(-1)).flatten().tolist()
    assert bad == [3]


# ── post-expert combine ───────────────────────────────────────────────────


@pytest.mark.parametrize("rows", ROWS)
@pytest.mark.parametrize("kind", ["randn", "heavy", "ep_zero"])
def test_post_expert_combine(rows, kind):
    torch.manual_seed(rows)
    dev = "cuda"
    y = torch.randn(rows, TOP_K, EXPERT_DIM, device=dev).bfloat16()
    if kind == "heavy":
        y = (
            y.float() * torch.exp(torch.randn(rows, TOP_K, 1, device=dev) * 2)
        ).bfloat16()
    if kind == "ep_zero":  # slots of experts on other ranks come back as zero rows
        y = y * (torch.rand(rows, TOP_K, device=dev) < 0.3).unsqueeze(-1)
    scores = torch.rand(rows, TOP_K, device=dev)
    scores = scores / scores.sum(-1, keepdim=True) * 2.5
    w = (1 + 0.3 * torch.randn(EXPERT_DIM, device=dev)).bfloat16()

    new = torch.ops.muse_fused.post_expert_combine(
        y.reshape(rows * TOP_K, EXPERT_DIM), scores, w, POST_EPS
    )
    ref = _compile(msm.post_expert_combine)(y, scores, w, POST_EPS)
    scaled = w.double() * y.double()
    orc = (
        scores.double().unsqueeze(-1)
        * scaled
        * torch.rsqrt(scaled.pow(2).mean(-1, keepdim=True) + POST_EPS)
    ).sum(1)
    _check_bf16(new, ref)
    assert (
        float((new.double() - orc).abs().max())
        <= 1.5 * float((ref.double() - orc).abs().max()) + 1e-6
    )


# ── attention prologue ────────────────────────────────────────────────────


def _qk_ref(qkv, positions, rope, qk_scale):
    q, k, v = torch.split(
        qkv, [Q_HEADS * HEAD_DIM, KV_HEADS * HEAD_DIM, KV_HEADS * HEAD_DIM], dim=-1
    )

    def head_rms(t):
        return msm.muse_rms(t.reshape(-1, HEAD_DIM), None, EPS).reshape(t.shape)

    q = (head_rms(q).to(q.dtype) * qk_scale).contiguous()
    k = head_rms(k).to(k.dtype).contiguous()
    return q, k, v.contiguous()


@pytest.mark.parametrize("rows", ROWS)
@pytest.mark.parametrize("use_rope", [True, False])
@pytest.mark.parametrize("strided", [False, True])
def test_attn_prologue(rows, use_rope, strided):
    from aiter.rotary_embedding import get_rope

    torch.manual_seed(rows)
    dev = "cuda"
    width = (Q_HEADS + 2 * KV_HEADS) * HEAD_DIM
    qk_scale = 5.4730064863875
    torch.set_default_dtype(torch.bfloat16)
    try:
        rope = get_rope(
            HEAD_DIM,
            rotary_dim=HEAD_DIM,
            max_position=8192,
            base=10000.0,
            is_neox_style=True,
        ).to(dev)
    finally:
        torch.set_default_dtype(torch.float32)
    cos = rope.cos_cache.reshape(rope.cos_cache.shape[0], -1).contiguous()
    sin = rope.sin_cache.reshape(rope.sin_cache.shape[0], -1).contiguous()

    full = torch.randn(rows, width + Q_HEADS * HEAD_DIM, device=dev).bfloat16() * 3
    qkv = full[:, :width] if strided else full[:, :width].contiguous()
    positions = torch.randint(0, 8000, (rows,), device=dev, dtype=torch.int64)

    nq, nk, nv = torch.ops.muse_fused.attn_prologue(
        qkv,
        positions,
        cos if use_rope else None,
        sin if use_rope else None,
        qk_scale,
        EPS,
    )
    rq, rk, rv = _compile(_qk_ref)(qkv, positions, rope, qk_scale)
    if use_rope:
        rq, rk = rope(positions, rq, rk)
    assert torch.equal(nv, rv.reshape(rows, -1))
    _check_bf16(nq, rq.reshape(rows, -1), width=HEAD_DIM)
    _check_bf16(nk, rk.reshape(rows, -1), width=HEAD_DIM)


# ── attention output gate and pre-expert norm ─────────────────────────────


def _out_gate_ref(o, gate, eps):
    r = msm.muse_rms(o.reshape(-1, HEAD_DIM), None, eps).reshape(o.shape)
    return r.to(o.dtype) * torch.sigmoid(gate)


@pytest.mark.parametrize("rows", ROWS)
@pytest.mark.parametrize("strided", [False, True])
def test_attn_out_gate(rows, strided):
    torch.manual_seed(rows)
    dev = "cuda"
    o = torch.randn(rows, Q_HEADS * HEAD_DIM, device=dev).bfloat16() * 2
    full = torch.randn(rows, 4608, device=dev).bfloat16() * 3
    gate = full[:, 2560:] if strided else full[:, 2560:].contiguous()
    new = torch.ops.muse_fused.attn_out_gate(o, gate, EPS)
    ref = _compile(_out_gate_ref)(o, gate, EPS)
    _check_bf16(new, ref, width=HEAD_DIM)


def _norm_expand_ref(x, w, eps):
    h = msm.muse_rms(x, w, eps).to(torch.bfloat16)
    return h.repeat_interleave(TOP_K, dim=0)


@pytest.mark.parametrize("rows", ROWS)
def test_pre_expert_norm_expand(rows):
    torch.manual_seed(rows)
    dev = "cuda"
    x = torch.randn(rows, EXPERT_DIM, device=dev).bfloat16()
    w = (1 + 0.2 * torch.randn(EXPERT_DIM, device=dev)).bfloat16()
    new = torch.ops.muse_fused.pre_expert_norm_expand(x, w, EPS, TOP_K)
    ref = _compile(_norm_expand_ref)(x, w, EPS)
    _check_bf16(new, ref)
    # the slots of one token are the same row
    assert torch.equal(
        new.view(rows, TOP_K, EXPERT_DIM)[:, 0],
        new.view(rows, TOP_K, EXPERT_DIM)[:, -1],
    )


# ── CUDA graph safety ─────────────────────────────────────────────────────


@pytest.mark.parametrize("rows", [8, 56, 104])
def test_kernels_replay_in_a_graph(rows):
    """No host sync, capturable, and a replay after rewriting the inputs in place equals the eager call."""
    dev = "cuda"
    torch.manual_seed(0)
    ops = torch.ops.muse_fused
    alpha = torch.rand(HIDDEN, device=dev) * 0.5 + 0.5
    beta = torch.rand(HIDDEN, device=dev) * 0.5
    w8 = (1 + 0.1 * torch.randn(HIDDEN, device=dev)).bfloat16()
    w4 = (1 + 0.1 * torch.randn(EXPERT_DIM, device=dev)).bfloat16()
    cos = torch.randn(8192, HEAD_DIM // 2, device=dev).bfloat16()
    sin = torch.randn(8192, HEAD_DIM // 2, device=dev).bfloat16()
    x = torch.randn(rows, HIDDEN, device=dev).bfloat16()
    stream = (torch.randn(rows, HIDDEN, device=dev) * 3).float()
    qkv = (torch.randn(rows, 4608, device=dev) * 2).bfloat16()
    positions = torch.randint(0, 8000, (rows,), device=dev)
    y = torch.randn(rows * TOP_K, EXPERT_DIM, device=dev).bfloat16()
    scores = torch.rand(rows, TOP_K, device=dev)
    o = torch.randn(rows, 2048, device=dev).bfloat16()
    pe = torch.randn(rows, EXPERT_DIM, device=dev).bfloat16()
    cases = {
        "gate_boundary": lambda: ops.gate_boundary(
            x, stream, alpha, beta, None, w8, POST_EPS, EPS
        ),
        "gate_boundary_scaled": lambda: ops.gate_boundary(
            x, stream, alpha, beta, w8, w8, POST_EPS, EPS
        ),
        "attn_prologue": lambda: ops.attn_prologue(
            qkv[:, :2560], positions, cos, sin, 5.47, EPS
        ),
        "attn_prologue_nope": lambda: ops.attn_prologue(
            qkv[:, :2560], positions, None, None, 5.47, EPS
        ),
        "post_expert_combine": lambda: (
            ops.post_expert_combine(y, scores, w4, POST_EPS),
        ),
        "attn_out_gate": lambda: (ops.attn_out_gate(o, qkv[:, 2560:], EPS),),
        "pre_expert_norm_expand": lambda: (
            ops.pre_expert_norm_expand(pe, w4, EPS, TOP_K),
        ),
    }
    for name, fn in cases.items():
        fn()
        fn()
        torch.cuda.synchronize()
        torch.cuda.set_sync_debug_mode("error")
        try:
            fn()
        finally:
            torch.cuda.set_sync_debug_mode("default")
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            outs = fn()
        for _ in range(3):
            x.copy_(torch.randn(rows, HIDDEN, device=dev))
            stream.copy_(torch.randn(rows, HIDDEN, device=dev) * 3)
            qkv.normal_()
            y.normal_()
            o.normal_()
            pe.normal_()
            scores.uniform_()
            eager = [t.clone() for t in fn()]
            graph.replay()
            torch.cuda.synchronize()
            assert all(torch.equal(a, b) for a, b in zip(eager, outs)), name


def test_decision_reports_why_it_is_off(monkeypatch):
    from aiter.jit.utils import chip_info

    monkeypatch.setattr(chip_info, "get_gfx", lambda: "gfx942")
    ok, why = muse_fused_ops.fused_decision(
        HIDDEN, EXPERT_DIM, TOP_K, HEAD_DIM, Q_HEADS, KV_HEADS
    )
    assert not ok and "gfx942" in why
    monkeypatch.setattr(chip_info, "get_gfx", lambda: "gfx950")
    ok, why = muse_fused_ops.fused_decision(
        HIDDEN // 2, EXPERT_DIM, TOP_K, HEAD_DIM, Q_HEADS, KV_HEADS
    )
    assert not ok and "model shape" in why
    ok, _ = muse_fused_ops.fused_decision(
        HIDDEN, EXPERT_DIM, TOP_K, HEAD_DIM, Q_HEADS, KV_HEADS
    )
    assert ok
