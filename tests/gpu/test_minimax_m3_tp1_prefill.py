# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""MiniMax-M3.1 TP1 prefill path (atom/model_ops/minimax_m3/tp1_prefill.py):
the MoE layer's hand-off in the model; on a gfx950 GPU, each op (ATOM's
Triton / Gluon build) against the generic path it replaces, byte for byte.
Where it runs and the ops' fake shapes are in
tests/test_minimax_m3_tp1_prefill.py."""

from types import SimpleNamespace

import pytest
import torch
from aiter import dtypes
from aiter.ops.quant import per_1x32_f4_quant
from aiter.ops.shuffle import (
    shuffle_mxfp8_bpreshuffle_scale,
    shuffle_scale,
    shuffle_weight,
)
from torch import nn

import atom.model_ops.linear as linear_mod
from atom.model_ops.blockscale import native_quant_linear, quantize_fp8
from atom.model_ops.layernorm import GemmaRMSNorm
from atom.model_ops.minimax_m3 import tp1_prefill as T
from atom.model_ops.minimax_m3 import tp1_triton as K
from atom.model_ops.minimax_m3.tp1_swiglu import swiglu_oai_mxfp8_w4
from atom.model_ops.swiglu_oai import swiglu_oai_split
from atom.models.minimax_m3 import model

_FP8 = torch.float8_e4m3fn


def test_a_moe_layer_defers_its_fold_only_to_a_fused_next_layer():
    """dense, MoE, MoE (generic), MoE, MoE (the stage's last layer)."""
    fused = [True, True, False, True, True]
    layers = []
    for moe, ok in zip([False, True, True, True, True], fused):
        layer = SimpleNamespace(is_moe_layer=moe, tp1=False, tp1_defer=False)
        layer.enable_tp1 = lambda prefix, layer=layer, ok=ok: setattr(layer, "tp1", ok)
        layers.append(layer)
    stage = SimpleNamespace(start_layer=0, end_layer=5, layers=layers)
    model.MiniMaxM3Model._enable_tp1(stage, "model.layers")
    assert [layer.tp1 for layer in layers] == fused
    assert [layer.tp1_defer for layer in layers] == [False, False, False, True, False]


def _w4_index(rows: int, k: int) -> torch.Tensor:
    """Byte position of scale (row, group) in aiter's ``shuffle_scale`` (the
    w4 layout), from the 8-wave
    GEMM reader's formula (aiter ScalePreshuffledS2R)."""
    r = torch.arange(rows).view(-1, 1)
    g = torch.arange(k // 32).view(1, -1)
    rb, rr, kb, gg = r // 32, r % 32, g // 8, g % 8
    return (
        (rb * (k // 256) + kb) * 256
        + ((gg % 4) * 16 + rr % 16) * 4
        + (gg // 4) * 2
        + rr // 16
    )


@pytest.mark.parametrize("rows,k", [(1, 3072), (37, 6144), (256, 8192), (1000, 12288)])
def test_aiter_shuffle_scale_follows_the_reader_formula(rows, k):
    """The weight scales' w4 copy (linear.py: aiter's ``shuffle_scale``)."""
    scale = torch.randint(0, 255, (rows, k // 32), dtype=torch.uint8)
    w4 = shuffle_scale(scale.view(torch.float8_e8m0fnu)).view(-1).view(torch.uint8)
    assert w4.numel() == T.scale_rows(rows) * k // 32
    assert torch.equal(w4[_w4_index(rows, k).view(-1)], scale.view(-1))
    # rows past `rows` (up to the 256 padding) read the neutral exponent 127
    pad = torch.ones(w4.numel(), dtype=torch.bool)
    pad[_w4_index(rows, k).view(-1)] = False
    assert bool((w4[pad] == 127).all())


def _fake_ops(monkeypatch, seen):
    def rec(name, out):
        def op(*args):
            seen.append((name, args))
            return out(*args)

        monkeypatch.setattr(T, name, op)

    rec("linear_bf16", lambda x, w, *_: x.new_full((x.shape[0], w.shape[0]), 1.0))
    rec("linear_q", lambda xq, xs, w, *_: xq.new_full((xq.shape[0], w.shape[0]), 1.0))
    rec("norm_mxfp8", lambda x, s, res, w, eps, n: (res + 1, res, res))
    rec("norm_moe_input", lambda x, res, w, eps, n: (x, res + 2, x, x))
    rec("moe_ffn", lambda x, q8, s8, logits, name: (x + 3, x + 4))
    rec("mlp", lambda q8, s8, name: q8 + 5)
    rec("materialize", lambda r, s: r * 2 + s)


def _moe_layer(defer: bool):
    """A MoE layer of hidden 8 and 4 q columns, as `_forward_tp1` reads it."""

    def linear(n, k):
        weight = SimpleNamespace(shape=(n, k))
        return SimpleNamespace(weight=weight, weight_scale=None, weight_scale_w4=None)

    norm = SimpleNamespace(weight=None, variance_epsilon=1e-6)
    return SimpleNamespace(
        self_attn=SimpleNamespace(
            q_size=4,
            qkv_proj=linear(12, 8),
            o_proj=linear(8, 4),
            attend=lambda positions, qkv: qkv[:, :4],
        ),
        input_layernorm=norm,
        post_attention_layernorm=norm,
        is_moe_layer=True,
        block_sparse_moe=SimpleNamespace(
            gate=lambda x: x,
            shared_experts=SimpleNamespace(gate_up_proj=linear(16, 8)),
        ),
        tp1_defer=defer,
        tp1_ffn_name="model.layers.1.tp1_ffn",
    )


@pytest.mark.parametrize("defer", [True, False])
def test_a_moe_layer_hands_on_its_pair_or_folds_it(monkeypatch, defer):
    seen = []
    _fake_ops(monkeypatch, seen)
    layer = _moe_layer(defer)
    pair = (torch.zeros(3, 8), torch.ones(3, 8))
    out, residual = model.MiniMaxM3DecoderLayer._forward_tp1(
        layer, None, pair, torch.zeros(3, 8), False
    )
    # the previous MoE layer's pair reaches the input norm unfolded
    name, args = seen[0]
    assert name == "norm_mxfp8" and args[0] is pair[0] and args[1] is pair[1]
    assert [n for n, _ in seen] == [
        "norm_mxfp8",
        "linear_q",
        "linear_bf16",
        "norm_moe_input",
        "moe_ffn",
    ] + ([] if defer else ["materialize"])
    # o_proj gives 1s, the MoE (1 + 3, 1 + 4): the pair, or 4 * 2 + 5 folded
    if defer:
        assert [float(t[0, 0]) for t in out] == [4.0, 5.0]
    else:
        assert torch.equal(out, torch.full((3, 8), 13.0))
    assert torch.equal(residual, torch.full((3, 8), 3.0))
    # each norm writes its scales in the layout of the GEMM it feeds (its N)
    args_of = dict(seen)
    assert args_of["norm_mxfp8"][5] == 12  # qkv_proj
    assert args_of["norm_moe_input"][4] == 16  # the shared expert's gate_up


def test_a_dense_layer_quantizes_for_its_qkv_then_its_gate_up(monkeypatch):
    seen = []
    _fake_ops(monkeypatch, seen)
    layer = _moe_layer(False)
    layer.is_moe_layer = False
    layer.mlp = SimpleNamespace(
        gate_up_proj=SimpleNamespace(weight=SimpleNamespace(shape=(24, 8)))
    )
    out, residual = model.MiniMaxM3DecoderLayer._forward_tp1(
        layer, None, torch.zeros(3, 8), torch.zeros(3, 8), False
    )
    assert [n for n, _ in seen] == [
        "norm_mxfp8",
        "linear_q",
        "linear_bf16",
        "norm_mxfp8",
        "mlp",
    ]
    norms = [args for name, args in seen if name == "norm_mxfp8"]
    # the input norm feeds qkv_proj (N 12), the post norm the dense gate_up (N 24)
    assert [args[5] for args in norms] == [12, 24]
    assert norms[1][1] is None  # no shared expert's output to add
    # residual 0 -> 1 -> 2 through the two norms; the MLP gets q8 1, gives 1 + 5
    assert torch.equal(residual, torch.full((3, 8), 2.0))
    assert torch.equal(out, torch.full((3, 8), 6.0))


def test_dspark_taps_fold_a_deferred_pair(monkeypatch):
    monkeypatch.setattr(T, "materialize", lambda r, s: r * 2 + s)
    monkeypatch.setattr(model, "get_tensor_model_parallel_world_size", lambda: 1)
    r, s, res = torch.ones(2, 4), torch.full((2, 4), 3.0), torch.full((2, 4), 10.0)
    dense = SimpleNamespace(is_moe_layer=False)  # no TP MegaMoE block before it
    tap = model.MiniMaxM3DecoderLayer.aux_hidden_state(dense, ((r, s), res))
    assert torch.equal(tap, torch.full((2, 4), 15.0))


# ---------------------------------------------------------------------------
# Each op against the generic path it replaces
# ---------------------------------------------------------------------------


# the FP8 / FP4 conversions the ops emit are gfx950's
gfx950 = pytest.mark.arch("gfx950")
_MS = (1, 1000, 3001, 8192)


@pytest.fixture
def dev():
    return "cuda"


def _acts(m, h, seed, dev, scale=1.0):
    g = torch.Generator(device=dev).manual_seed(seed)
    x = torch.randn(m, h, device=dev, generator=g) * scale
    x[:, ::97] *= 400.0  # massive-activation columns
    return x.to(torch.bfloat16)


def _bytes_equal(a, b) -> bool:
    return torch.equal(
        a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8)
    )


def _generic_norm(h, residual):
    norm = GemmaRMSNorm(h.shape[1], eps=1e-6)
    norm = norm.to(device=h.device, dtype=torch.bfloat16)
    with torch.no_grad():
        norm.weight.copy_(torch.randn(h.shape[1], device=h.device) * 0.1)
    return norm, norm(h, residual)


def _row_scales(xs, m, k, n_out) -> torch.Tensor:
    """Rows < m of e8m0 bytes in the layout `psc_layout` names for an [m, k]
    input of an n_out-row weight, row-major (the 256-row padding is unset)."""
    if not T.psc_layout(m, n_out, k):
        return xs[:m]
    return xs.view(-1)[_w4_index(m, k).to(xs.device)]


def _scales_equal(xs, ref, m, n_out) -> bool:
    """``xs`` as `_row_scales` reads it == `quantize_fp8`'s row-major ``ref``."""
    return _bytes_equal(_row_scales(xs, m, ref.shape[1] * 32, n_out), ref)


@gfx950
@pytest.mark.parametrize("m", _MS + (8191, 16384))
def test_norms_equal_add_rmsnorm_then_quantize_fp8(dev, m):
    h = 6144
    x, s, res = (_acts(m, h, seed, dev) for seed in (0, 1, 2))
    for shared in (None, s):
        hin = x if shared is None else x * 2 + shared
        norm, (normed, res_out) = _generic_norm(hin, res)
        q, qs = quantize_fp8(normed)
        for n_out in (9856, 24576):  # qkv, a dense gate_up
            got = T.norm_mxfp8(x, shared, res, norm.weight, 1e-6, n_out)
            assert _bytes_equal(got[0], res_out) and _bytes_equal(got[1], q)
            assert _scales_equal(got[2], qs, m, n_out)
    normed, res_out, q8, s8 = T.norm_moe_input(x, res, norm.weight, 1e-6, 6144)
    norm_ref, res_ref = norm(x, res)
    q, qs = quantize_fp8(norm_ref)
    assert _bytes_equal(normed, norm_ref) and _bytes_equal(res_out, res_ref)
    assert _bytes_equal(q8, q) and _scales_equal(s8, qs, m, 6144)
    assert _bytes_equal(T.materialize(x, s), x * 2 + s)


_NORM_SETS = (
    "INPUT_MX8",
    "FOLD_MX8",
    "RED4_FOLD_MX8",
    "POST_BF16_MX8",
    "POST_BF16_MX8_MX4",
    "FOLD_H",
    "RED4_FOLD_H",
)


def _w4_scales(scales: torch.Tensor) -> torch.Tensor:
    """Row-major e8m0 bytes in aiter's ``shuffle_scale`` (w4) layout over rows
    padded to 256, the pad reading the neutral exponent 127."""
    w4 = shuffle_scale(scales.view(torch.uint8).view(torch.float8_e8m0fnu))
    return w4.view(torch.uint8).view(-1)


@gfx950
@pytest.mark.parametrize("m", (1, 1000, 8192))
@pytest.mark.parametrize(
    "name,w4",
    [(n, False) for n in _NORM_SETS] + [(n, True) for n in _NORM_SETS if "MX8" in n],
)
def test_triton_norm_flag_sets_equal_the_generic_chain(dev, name, m, w4):
    """Every NORM_* set of the Triton norm_mx (RED4, MX4 and the w4 scales are
    the MoE stack's) against torch's route sum and fold, the generic GemmaRMSNorm,
    quantize_fp8, aiter's per_1x32 MXFP4 quant and ``shuffle_scale``."""
    flags = getattr(K, "NORM_" + name)
    red4, hout = "RED4" in name, name.endswith("_H")
    h = 6144
    x = _acts(4 * m, h, 0, dev, 0.25).view(m, 4, h) if red4 else _acts(m, h, 0, dev)
    s, res = _acts(m, h, 1, dev), _acts(m, h, 2, dev)
    hin = sum(x[:, k].float() for k in range(4)).to(torch.bfloat16) if red4 else x
    if "FOLD" in name:
        hin = hin * 2 + s
    out = torch.empty_like(res)
    if hout:
        K.norm_mx(
            flags,
            x,
            s,
            None,
            None,
            None,
            out,
            None,
            None,
            None,
            None,
            1e-6,
            m,
            h,
            False,
        )
        assert _bytes_equal(out, hin)
        return
    norm, (normed, res_ref) = _generic_norm(hin, res)
    q_ref, qs_ref = quantize_fp8(normed)
    res_out, q8 = torch.empty_like(res), torch.empty(m, h, dtype=_FP8, device=dev)
    s8 = torch.full(
        ((m + 255) // 256 * 256 if w4 else m, h // 32),
        127,
        dtype=torch.uint8,
        device=dev,
    )
    q4 = torch.empty(m, h // 2, dtype=torch.uint8, device=dev)
    s4 = torch.empty(m, h // 32, dtype=torch.uint8, device=dev)
    mx4 = name.endswith("MX4")
    K.norm_mx(
        flags,
        x,
        s if "FOLD" in name else None,
        res,
        norm.weight,
        res_out,
        out if "BF16" in name else None,
        q8,
        s8,
        q4 if mx4 else None,
        s4 if mx4 else None,
        norm.variance_epsilon,
        m,
        h,
        w4,
    )
    assert _bytes_equal(res_out, res_ref) and _bytes_equal(q8, q_ref)
    assert _bytes_equal(s8.view(-1), _w4_scales(qs_ref) if w4 else qs_ref.view(-1))
    if "BF16" in name:
        assert _bytes_equal(out, normed)
    if mx4:
        q4_ref, s4_ref = per_1x32_f4_quant(
            normed, quant_dtype=dtypes.fp4x2, shuffle=False
        )
        assert _bytes_equal(q4, q4_ref) and _bytes_equal(s4, s4_ref)


@gfx950
@pytest.mark.parametrize("m", (1, 1000, 8192))
def test_triton_mx8_quant_w4_equals_quantize_fp8_shuffled(dev, m):
    k = 8192
    x = _acts(m, k, 3, dev)
    q_ref, qs_ref = quantize_fp8(x)
    q = torch.empty(m, k, dtype=_FP8, device=dev)
    s = torch.full(
        ((m + 255) // 256 * 256, k // 32), 127, dtype=torch.uint8, device=dev
    )
    K.mx8_quant(x, q, s, True)
    assert _bytes_equal(q, q_ref) and _bytes_equal(s.view(-1), _w4_scales(qs_ref))


def _mxfp8_weight(n, k, seed, dev):
    """A preshuffled MXFP8 1x32 weight as LinearBase holds it: (weight, the
    GEMM's weight scale, its shuffle_scale_w4 copy)."""
    g = torch.Generator(device=dev).manual_seed(seed)
    w = (torch.randn(n, k, device=dev, generator=g) * 0.5).to(_FP8)
    codes = torch.randint(118, 125, (n, k // 32), device=dev, generator=g)
    ws = codes.to(torch.uint8).view(torch.float8_e8m0fnu)
    return (
        shuffle_weight(w, layout=(16, 16)),
        shuffle_mxfp8_bpreshuffle_scale(ws),
        shuffle_scale(ws).view(-1),
    )


# qkv, o_proj, shared gate_up, shared down, dense gate_up, dense down
_LINEARS = [(9856, 6144), (6144, 8192), (6144, 6144), (6144, 3072), (24576, 6144)]


@gfx950
def test_the_qkv_gemm_takes_the_preshuffled_path():
    """On aiter's MiniMax-M3 table qkv's rows from 1024 are the unsplit 8-wave
    kernel and o_proj's never are, so the tests below run the preshuffled GEMM;
    a table that stops giving it fails here rather than passing row-major."""
    for m in (1024, 3001, 8192, 16384):
        assert T.psc_layout(m, 9856, 6144), m
        assert not T.psc_layout(m, 6144, 8192), m


@gfx950
@pytest.mark.parametrize("n,k", _LINEARS + [(6144, 12288)])
def test_linears_equal_native_quant_linear(dev, n, k):
    """Row-major scales and, where aiter's row is the 8-wave kernel, preshuffled
    ones (ragged M included): the generic linear's bytes."""
    w, ws, ws_w4 = _mxfp8_weight(n, k, n + k, dev)
    for m in (1000, 1024, 3001, 8191, 8192, 16384):
        x = _acts(m, k, m, dev)
        want = native_quant_linear(
            x, w, ws, weight_group_rows=1, weight_preshuffled=True
        )
        assert _bytes_equal(T.linear_bf16(x, w, ws, ws_w4), want), m
        xq, xs = T.quant_mxfp8(x, n)
        assert _bytes_equal(T.linear_q(xq, xs, w, ws, ws_w4), want), m


@gfx950
def test_a_tp1_layer_keeps_w4_weight_scales_of_its_linears_row_major_ones(
    dev, monkeypatch
):
    """In the loader's order, the decoder layer before its linears: the tp1
    layer gives each of its linears `weight_scale_w4`, `shuffle_scale` of the
    loaded row-major scales, which `LinearBase.process_weights_after_loading`
    then shuffles in place for the group32 GEMM. A layer off the path gives
    none."""
    n, k = 256, 512
    g = torch.Generator(device=dev).manual_seed(0)
    codes = torch.randint(100, 140, (n, k // 32), device=dev, generator=g)
    scale = codes.to(torch.uint8).view(torch.float8_e8m0fnu)
    buffers = {}
    layer = SimpleNamespace(
        weight=nn.Parameter(
            torch.zeros(n, k, dtype=_FP8, device=dev), requires_grad=False
        ),
        weight_scale=nn.Parameter(scale.clone(), requires_grad=False),
        native_a8_group_rows=1,
        runs_bf16=False,
        quant_type=None,
        params_dtype=dtypes.fp8,
        needs_preshuffled_weight=True,
        register_buffer=lambda name, t, persistent=True: buffers.update({name: t}),
    )
    off = SimpleNamespace(tp1=False, tp1_linears=(layer,))
    model.MiniMaxM3DecoderLayer.process_weights_after_loading(off)
    assert not buffers
    tp1 = SimpleNamespace(tp1=True, tp1_linears=(layer,))
    model.MiniMaxM3DecoderLayer.process_weights_after_loading(tp1)
    # The weight's own shuffle is not what is under test.
    monkeypatch.setattr(linear_mod, "shuffle_weights", lambda *a, **k: None)
    linear_mod.LinearBase.process_weights_after_loading(layer)
    assert torch.equal(
        buffers["weight_scale_w4"].view(torch.uint8),
        shuffle_scale(scale).view(-1).view(torch.uint8),
    )
    assert torch.equal(
        layer.weight_scale.data.view(torch.uint8),
        shuffle_mxfp8_bpreshuffle_scale(scale).view(torch.uint8),
    )


@gfx950
@pytest.mark.parametrize("inter", [3072, 12288])
@pytest.mark.parametrize("m", (37, 1000, 3001, 8192))
def test_mlp_equals_the_generic_mlp(dev, inter, m):
    h = 6144

    def lin(n, k, seed):
        weight, weight_scale, weight_scale_w4 = _mxfp8_weight(n, k, seed, dev)
        return SimpleNamespace(
            weight=weight, weight_scale=weight_scale, weight_scale_w4=weight_scale_w4
        )

    gu, dn = lin(2 * inter, h, inter), lin(h, inter, inter + 1)
    mlp = SimpleNamespace(
        gate_up_proj=gu,
        down_proj=dn,
        swiglu_alpha=1.702,
        swiglu_beta=1.0,
        swiglu_limit=7.0,
    )
    x = _acts(m, h, 3, dev)

    def linear(t, lin):
        return native_quant_linear(
            t,
            lin.weight,
            lin.weight_scale,
            weight_group_rows=1,
            weight_preshuffled=True,
        )

    act = swiglu_oai_split(linear(x, gu), alpha=1.702, beta=1.0, limit=7.0)
    want = linear(act, dn)
    q8, s8 = T.quant_mxfp8(x, 2 * inter)
    assert _bytes_equal(T.mlp_forward(mlp, q8, s8), want)
    if m >= 1024:  # the SwiGLU's w4 scales, as the down GEMM reads them
        y, s = swiglu_oai_mxfp8_w4(linear(x, gu), 1.702, 1.0, 7.0)
        q, qs = quantize_fp8(act)
        assert _bytes_equal(y, q)
        rows = _w4_index(m, inter).view(-1).to(dev)
        assert _bytes_equal(s.view(-1)[rows], qs.view(torch.uint8).view(-1))


@gfx950
def test_the_ops_compile_to_the_eager_bytes(dev):
    """The fake impls under torch.compile (dynamic rows): the traced chain gives
    the eager bytes."""
    h = 6144
    norm, _ = _generic_norm(_acts(8, h, 0, dev), _acts(8, h, 1, dev))
    w, ws, ws_w4 = _mxfp8_weight(9856, h, 7, dev)

    def chain(x, shared, res):
        res, xq, xs = T.norm_mxfp8(x, shared, res, norm.weight, 1e-6, 9856)
        y = T.linear_q(xq, xs, w, ws, ws_w4)[:, :h]
        normed, res, q8, s8 = T.norm_moe_input(y, res, norm.weight, 1e-6, 6144)
        return T.materialize(normed, res), q8, s8

    compiled = torch.compile(chain, dynamic=True, fullgraph=True)
    for m in (1000, 3001, 8192):
        args = [_acts(m, h, seed, dev) for seed in (4, 5, 6)]
        (out_c, q_c, s_c), (out_e, q_e, s_e) = compiled(*args), chain(*args)
        assert _bytes_equal(out_c, out_e) and _bytes_equal(q_c, q_e)
        assert _bytes_equal(*(_row_scales(s, m, h, 6144) for s in (s_c, s_e)))
