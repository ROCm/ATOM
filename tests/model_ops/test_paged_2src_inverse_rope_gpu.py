# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""`sparse_attn_v4_paged_2src(rope_cos=...)` against the two launches it
replaces -- the attention, then `inverse_rope_inplace` over its output -- bit
for bit, on V4.1 BF16 shapes at TP4 (16 heads, head_dim 512, 64 RoPE lanes):
split-KV CSA steps (the inverse RoPE in the combine launch), unsplit CSA steps
and window-only steps (the standalone launch after), positions past the
window and near the table's end, the output aliasing Q as `_attend` passes it."""

import pytest
import torch

if not torch.cuda.is_available() or torch.version.hip is None:
    pytest.skip("requires a real ROCm GPU", allow_module_level=True)

pytest.importorskip("aiter")

from atom.model_ops.deepseek_v41.rotary import RotaryEmbedding
from atom.model_ops.v4_kernels import paged_2src
from atom.model_ops.v4_kernels.inverse_rope import inverse_rope_inplace

H, D, ROPE, POOL = 16, 512, 64, 1 << 16
MAX_POS = 1 << 17


@pytest.fixture(scope="module")
def ropes():
    # The two tables V4.1 rotates by: window (plain) and compressed (YaRN).
    return (
        RotaryEmbedding(ROPE, MAX_POS, base=10000).cuda(),
        RotaryEmbedding(
            ROPE,
            MAX_POS,
            base=160000,
            original_length=65536,
            factor=16,
            beta_fast=32,
            beta_slow=1,
        ).cuda(),
    )


def _inputs(tokens, prefix, extend, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    pool = torch.randn(POOL, D, device="cuda", dtype=torch.bfloat16, generator=g)
    kv = torch.randn(
        max(tokens, 1) * 4, D, device="cuda", dtype=torch.bfloat16, generator=g
    )
    pre = torch.randint(0, POOL, (tokens * prefix,), device="cuda", generator=g)
    ext = torch.randint(0, kv.shape[0], (tokens * extend,), device="cuda", generator=g)
    pptr = torch.arange(tokens + 1, device="cuda") * prefix
    eptr = torch.arange(tokens + 1, device="cuda") * extend
    q = torch.randn(tokens, H, D, device="cuda", dtype=torch.bfloat16, generator=g)
    sink = torch.randn(H, device="cuda", dtype=torch.float32, generator=g)
    return q, pool, pre.int(), pptr.int(), kv, ext.int(), eptr.int(), sink, D**-0.5


CASES = [
    # (tokens, prefix keys, extend keys): split CSA (verify widths c1..c16 and
    # a decode), unsplit CSA past the split table, window-only (no prefix).
    (1, 512, 128),
    (6, 640, 6),
    (48, 600, 6),
    (96, 640, 6),
    (1100, 520, 8),
    (6, 0, 128),
    (36, 0, 96),
]


@pytest.mark.parametrize("tokens, prefix, extend", CASES)
@pytest.mark.parametrize("which", [0, 1])
def test_folded_inverse_rope_is_bit_exact(
    tokens, prefix, extend, which, ropes, monkeypatch
):
    monkeypatch.setenv("ATOM_FORCE_ATTN_TRITON", "1")
    rope = ropes[which]
    args = _inputs(tokens, prefix, extend, seed=tokens * 3 + which)
    g = torch.Generator(device="cuda").manual_seed(7 + tokens)
    positions = torch.randint(0, MAX_POS, (tokens,), device="cuda", generator=g)
    positions[0] = MAX_POS - 1
    q = args[0]
    # The unfused pair, as `_project_out` ran it.
    ref_q = q.clone()
    ref = paged_2src.sparse_attn_v4_paged_2src(ref_q, *args[1:], out=ref_q)
    inverse_rope_inplace(
        ref,
        rope.cos_cache[:, None, None, :],
        rope.sin_cache[:, None, None, :],
        positions,
        ROPE,
    )
    fused_q = q.clone()
    out = paged_2src.sparse_attn_v4_paged_2src(
        fused_q,
        *args[1:],
        out=fused_q,
        rope_cos=rope.cos_cache,
        rope_sin=rope.sin_cache,
        rope_positions=positions,
    )
    torch.cuda.synchronize()
    assert out.data_ptr() == fused_q.data_ptr()
    assert torch.equal(out.view(torch.int16), ref.view(torch.int16))
    # The fold must really rotate: the plain attention differs in the tail.
    plain_q = q.clone()
    plain = paged_2src.sparse_attn_v4_paged_2src(plain_q, *args[1:], out=plain_q)
    assert torch.equal(plain[..., :-ROPE], out[..., :-ROPE])
    assert not torch.equal(plain[..., -ROPE:], out[..., -ROPE:])


@pytest.mark.parametrize("strided_sin", [False, True])
def test_inverse_rope_strided_tables(ropes, monkeypatch, strided_sin):
    monkeypatch.setenv("ATOM_FORCE_ATTN_TRITON", "1")
    args = _inputs(6, 640, 6, seed=1)
    positions = torch.arange(6, device="cuda") + 4090
    cos = ropes[0].cos_cache[:4096]
    sin = ropes[0].sin_cache[:4096]
    ref = paged_2src.sparse_attn_v4_paged_2src(*args)
    inverse_rope_inplace(
        ref, cos[:, None, None, :], sin[:, None, None, :], positions, ROPE
    )
    cos = cos.repeat_interleave(2, dim=-1)[:, ::2]
    if strided_sin:
        sin = sin.repeat_interleave(2, dim=-1)[:, ::2]
    out = paged_2src.sparse_attn_v4_paged_2src(
        *args, rope_cos=cos, rope_sin=sin, rope_positions=positions
    )
    assert torch.equal(out, ref)


@pytest.mark.parametrize("rotary_dim", [0, 48])
def test_inverse_rope_partial_tail(rotary_dim, monkeypatch):
    monkeypatch.setenv("ATOM_FORCE_ATTN_TRITON", "1")
    args = _inputs(6, 640, 6, seed=1)
    positions = torch.arange(6, device="cuda")
    cos = torch.zeros(6, rotary_dim // 2, device="cuda", dtype=torch.bfloat16)
    sin = torch.ones_like(cos)
    ref = paged_2src.sparse_attn_v4_paged_2src(*args)
    if rotary_dim:
        pairs = ref[..., -rotary_dim:].unflatten(-1, (-1, 2))
        ref[..., -rotary_dim:] = torch.stack(
            (pairs[..., 1], -pairs[..., 0]), dim=-1
        ).flatten(-2)
    out = paged_2src.sparse_attn_v4_paged_2src(
        *args, rope_cos=cos, rope_sin=sin, rope_positions=positions
    )
    assert torch.equal(out, ref)


def test_split_steps_take_one_launch_fewer(ropes, monkeypatch):
    """Where the step splits, the fused call launches no inverse-RoPE kernel."""
    from torch.profiler import ProfilerActivity, profile

    monkeypatch.setenv("ATOM_FORCE_ATTN_TRITON", "1")
    args = _inputs(6, 640, 6, seed=1)
    positions = torch.arange(6, device="cuda") + 4090
    rope = ropes[1]

    def names(**kw):
        q = args[0].clone()
        paged_2src.sparse_attn_v4_paged_2src(q, *args[1:], out=q, **kw)
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            q = args[0].clone()
            paged_2src.sparse_attn_v4_paged_2src(q, *args[1:], out=q, **kw)
            if not kw:
                inverse_rope_inplace(
                    q,
                    rope.cos_cache[:, None, None, :],
                    rope.sin_cache[:, None, None, :],
                    positions,
                    ROPE,
                )
            torch.cuda.synchronize()
        return [e.name for e in prof.events() if "_kernel" in e.name]

    plain = names()
    fused = names(
        rope_cos=rope.cos_cache, rope_sin=rope.sin_cache, rope_positions=positions
    )
    assert any("split_combine" in n for n in fused)
    assert any("inverse_rope" in n for n in plain)
    assert not any("inverse_rope" in n for n in fused)
