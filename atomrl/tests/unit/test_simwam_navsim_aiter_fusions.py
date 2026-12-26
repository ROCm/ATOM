# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Backward checks of the SimWAM NAVSIM AITER fusions on CPU.

The AITER kernels are replaced by torch stand-ins with the documented semantics, so these tests
check the autograd glue around them: the table / index broadcasting and the torch backwards.
"""

import enum
import sys
import types

import pytest
import torch
import torch.nn.functional as F
from examples.SimWAM_NAVSIM import aiter_fusions, plugin

B, S, D = 2, 5, 8
# gate / shift / scale shapes broadcast over x [B, S, D], by the kind _index_kind gives them
SHAPES = {
    "token": (B, S, D),
    "batch": (B, 1, D),
    "position": (1, S, D),
    "shared": (1, 1, D),
}


def _gated_residual(residual, x, gate, indices, out=None, round_intermediate=False):
    return residual + gate[indices.long()] * x


def _ln_mod(x, shift, scale, indices, eps=1e-6):
    i = indices.long()
    dt = torch.promote_types(x.dtype, torch.float32)
    y = F.layer_norm(x.to(dt), (x.shape[1],), eps=eps)
    return (y * (1 + scale[i].to(dt)) + shift[i].to(dt)).to(x.dtype)


def _ln_mod_backward(grad_out, x, scale, indices, eps=1e-6, need_scale_grad=False):
    dt = torch.promote_types(x.dtype, torch.float32)
    xf = x.detach().to(dt).requires_grad_()
    with torch.enable_grad():
        y = F.layer_norm(xf, (x.shape[1],), eps=eps) * (
            1 + scale[indices.long()].to(dt)
        )
        (dx,) = torch.autograd.grad(y, xf, grad_out.to(dt))
    return dx.to(x.dtype), None


class _RotateStyle(enum.IntEnum):
    NEOX = 0
    GPTJ = 1


def _rope_launch(sign):
    def launch(
        x,
        out,
        cos,
        sin,
        positions,
        offsets,
        rotate_style,
        reuse_freqs_front_part,
        nope_first,
        inplace,
        transpose_output=False,
    ):
        assert rotate_style is _RotateStyle.GPTJ and reuse_freqs_front_part
        dt = torch.promote_types(x.dtype, cos.dtype)
        x0, x1 = x[..., 0::2].to(dt), x[..., 1::2].to(dt)
        c, s = cos.to(dt), sign * sin.to(dt)
        out[..., 0::2] = x0 * c - x1 * s
        out[..., 1::2] = x1 * c + x0 * s
        return out

    return launch


@pytest.fixture
def aiter_stubs(monkeypatch):
    rope = types.ModuleType("aiter.ops.triton.rope.rope")
    rope.RotateStyle = _RotateStyle
    rope._rope_cached_fwd = _rope_launch(1)
    rope._rope_cached_bwd = _rope_launch(-1)
    mods = {
        "aiter.ops.triton.fusions.fused_indexed_gated_residual": {
            "fused_indexed_gated_residual": _gated_residual
        },
        "aiter.ops.triton.fusions.fused_rmsnorm_indexed_adaln": {
            "fused_layernorm_indexed_adaln": _ln_mod,
            "fused_layernorm_indexed_adaln_backward": _ln_mod_backward,
        },
        "aiter.ops.triton.rope": {"rope": rope},
    }
    for name in ("aiter", "aiter.ops", "aiter.ops.triton", "aiter.ops.triton.fusions"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    for name, attrs in mods.items():
        mod = types.ModuleType(name)
        for k, v in attrs.items():
            setattr(mod, k, v)
        monkeypatch.setitem(sys.modules, name, mod)
    monkeypatch.setattr(aiter_fusions, "_ROPE", {})
    return rope


def _leaves(*shapes, dtype=torch.bfloat16):
    return [torch.randn(*s, dtype=dtype, requires_grad=True) for s in shapes]


@pytest.mark.parametrize("kind", SHAPES)
def test_gate_residual_backward_matches_torch(aiter_stubs, kind):
    torch.manual_seed(0)
    x, gate, residual = _leaves((B, S, D), SHAPES[kind], (B, S, D))
    w = torch.randn(B, S, D, dtype=torch.bfloat16)
    out = aiter_fusions.gate_residual(x, gate, residual)
    ref = x + gate * residual
    assert torch.equal(out, ref)
    got = torch.autograd.grad(out, (x, gate, residual), w)
    want = torch.autograd.grad(ref, (x, gate, residual), w)
    for g, r in zip(got, want):
        assert g.shape == r.shape and torch.equal(g, r)
    args = _leaves((B, S, D), SHAPES[kind], (B, S, D), dtype=torch.float64)
    assert torch.autograd.gradcheck(
        lambda x, g, r: aiter_fusions._GateResidual.apply(x, g, r, kind, True), args
    )


@pytest.mark.parametrize("kind", SHAPES)
def test_layernorm_modulate_backward_matches_torch(aiter_stubs, kind):
    torch.manual_seed(0)
    x, shift, scale = _leaves((B, S, D), SHAPES[kind], SHAPES[kind])
    w = torch.randn(B, S, D, dtype=torch.bfloat16)
    out = aiter_fusions.layernorm_modulate(x, shift, scale, 1e-6)
    ref = (
        F.layer_norm(x.float(), (D,), eps=1e-6) * (1 + scale.float()) + shift.float()
    ).to(torch.bfloat16)
    assert torch.equal(out, ref)
    got = torch.autograd.grad(out, (x, shift, scale), w)
    want = torch.autograd.grad(ref, (x, shift, scale), w)
    for g, r in zip(got, want):
        assert g.shape == r.shape
        torch.testing.assert_close(g, r, rtol=0, atol=0)
    # the scale gradient is computed in fp32, as in the AITER kernel
    args = _leaves((B, S, D), SHAPES[kind], SHAPES[kind], dtype=torch.float64)
    assert torch.autograd.gradcheck(
        lambda x, a, b: aiter_fusions._LayerNormModulate.apply(x, a, b, 1e-6, kind),
        args,
        atol=1e-5,
        rtol=1e-4,
    )


def _simwam_rope(x, freqs, heads):
    # SimWAM's rope_apply
    b, s, _ = x.shape
    z = torch.view_as_complex(x.to(torch.float64).reshape(b, s, heads, -1, 2))
    return torch.view_as_real(z * freqs).flatten(2).to(x.dtype)


@pytest.mark.parametrize("positions", [S, 1], ids=["position", "shared"])
def test_rope_backward_matches_simwam(aiter_stubs, positions):
    torch.manual_seed(0)
    heads, d = 2, 8
    angles = torch.rand(positions, 1, d // 2, dtype=torch.float64) * 3
    freqs = torch.polar(torch.ones_like(angles), angles)
    cos, sin = plugin._rope_tables({}, freqs, S)
    (x,) = _leaves((B, S, heads * d))
    w = torch.randn(B, S, heads * d, dtype=torch.bfloat16)
    out = aiter_fusions.rope(x, cos, sin, heads)
    ref = _simwam_rope(x, freqs, heads)
    torch.testing.assert_close(out, ref)
    (got,) = torch.autograd.grad(out, x, w)
    (want,) = torch.autograd.grad(ref, x, w)
    torch.testing.assert_close(got, want)
    (x64,) = _leaves((B, S, heads * d), dtype=torch.float64)
    c64, s64 = (t.double() for t in (cos, sin))
    assert torch.autograd.gradcheck(
        lambda x: aiter_fusions.rope(x, c64, s64, heads), x64
    )


def test_rope_refuses_changed_private_launchers(aiter_stubs):
    assert aiter_fusions._check_rope(aiter_stubs)[2] is _RotateStyle.GPTJ
    del aiter_stubs._rope_cached_bwd
    with pytest.raises(RuntimeError, match="_rope_cached_bwd"):
        aiter_fusions._check_rope(aiter_stubs)
    aiter_stubs._rope_cached_bwd = lambda x, cos, sin, out: out
    with pytest.raises(RuntimeError, match="triton_rope off"):
        aiter_fusions._check_rope(aiter_stubs)


def test_indices_are_a_bounded_lru(monkeypatch):
    monkeypatch.setattr(aiter_fusions, "_INDICES", type(aiter_fusions._INDICES)())
    monkeypatch.setattr(aiter_fusions, "_INDICES_MAX", 4)
    t = torch.zeros(1, 1, 3)
    _, first = aiter_fusions._table_and_indices(t, "position", 1, 1)
    for s in range(2, 9):
        aiter_fusions._table_and_indices(t, "position", 1, s)
        # the first entry stays because it is used again each time
        assert aiter_fusions._table_and_indices(t, "position", 1, 1)[1] is first
    assert len(aiter_fusions._INDICES) == 4
    _, idx = aiter_fusions._table_and_indices(t, "batch", 2, 3)
    assert idx.tolist() == [0, 0, 0, 1, 1, 1]


@pytest.mark.parametrize(
    "dtypes",
    [(torch.float32,) * 3, (torch.bfloat16, torch.float32, torch.bfloat16)],
    ids=["fp32", "mixed"],
)
def test_gate_residual_declines_all_but_bf16(dtypes):
    # install_exact_gate only hands it all-bf16 calls; the others fell back here before
    x, gate, residual = (torch.zeros(B, S, D, dtype=dt) for dt in dtypes)
    assert aiter_fusions.gate_residual(x, gate, residual) is None


def test_layernorm_modulate_reads_one_index_for_shift_and_scale(
    aiter_stubs, monkeypatch
):
    calls = []
    inner = aiter_fusions._table_and_indices

    def counting(t, kind, b, s):
        calls.append(kind)
        return inner(t, kind, b, s)

    monkeypatch.setattr(aiter_fusions, "_table_and_indices", counting)
    x, shift, scale = _leaves((B, S, D), SHAPES["batch"], SHAPES["batch"])
    aiter_fusions.layernorm_modulate(x, shift, scale, 1e-6)
    assert calls == ["batch"]


def test_indices_read_by_a_capture_are_kept_past_the_bound(monkeypatch, caplog):
    monkeypatch.setattr(aiter_fusions, "_CAPTURED_INDICES", {})
    monkeypatch.setattr(aiter_fusions, "_CAPTURED_MAX", 2)
    monkeypatch.setattr(aiter_fusions, "_INDICES", type(aiter_fusions._INDICES)())
    t = torch.zeros(1, 1, 3)
    # entries built eagerly, then read during a capture
    eager = [
        aiter_fusions._table_and_indices(t, "position", 1, s)[1] for s in (1, 2, 3)
    ]
    monkeypatch.setattr(aiter_fusions, "_capturing", lambda t: True)
    with caplog.at_level("WARNING", logger=aiter_fusions.__name__):
        for _ in range(2):
            got = [
                aiter_fusions._table_and_indices(t, "position", 1, s)[1]
                for s in (1, 2, 3)
            ]
    assert all(a is b for a, b in zip(got, eager))
    # nothing a graph may replay is evicted; the bound only warns, once
    assert len(aiter_fusions._CAPTURED_INDICES) == 3
    assert len([r for r in caplog.records if "kept for the process" in r.message]) == 1
