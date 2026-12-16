# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""MiniMax-M3.1 TP1 prefill path (atom/model_ops/minimax_m3/tp1_prefill.py):
the MoE layer's hand-off in the model; on a gfx950 GPU, each op (ATOM's
Triton / Gluon build) against the generic path it replaces, byte for byte.
Where it runs and the ops' fake shapes are in
tests/test_minimax_m3_tp1_prefill.py."""

import copy
import functools
from types import SimpleNamespace

import pytest
import torch
from aiter import ActivationType, QuantType, dtypes
from aiter.fused_moe import fused_moe, get_padded_M
from aiter.ops.flydsl.moe_common import GateMode
from aiter.ops.quant import per_1x32_f4_quant
from aiter.ops.shuffle import (
    moe_shuffle_scale,
    moe_shuffle_weight,
    shuffle_mxfp8_bpreshuffle_scale,
    shuffle_scale,
    shuffle_weight,
)

from atom.model_ops.blockscale import native_quant_linear, quantize_fp8
from atom.model_ops.layernorm import GemmaRMSNorm
from atom.model_ops.minimax_m3 import tp1_prefill as T
from atom.model_ops.minimax_m3 import tp1_triton as K
from atom.model_ops.moe import Mxfp4MoEMethod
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


def _fake_ops(monkeypatch, seen):
    def rec(name, out):
        def op(*args):
            seen.append((name, args))
            return out(*args)

        monkeypatch.setattr(T, name, op)

    rec("linear_bf16", lambda x, w, ws: x.new_full((x.shape[0], w.shape[0]), 1.0))
    rec("linear_q", lambda xq, xs, w, ws: xq.new_full((xq.shape[0], w.shape[0]), 1.0))
    rec("norm_mxfp8", lambda x, s, res, w, eps: (res + 1, res, res))
    rec("norm_moe_input", lambda x, res, w, eps: (x, res + 2, x, x, x, x))
    rec("moe_ffn", lambda x, q8, s8, q4, s4, logits, name: (x + 3, x + 4))
    rec("mlp", lambda q8, s8, name: q8 + 5)
    rec("materialize", lambda r, s: r * 2 + s)


def _moe_layer(defer: bool):
    """A MoE layer of hidden 8 and 4 q columns, as `_forward_tp1` reads it."""

    def linear(n, k):
        return SimpleNamespace(weight=SimpleNamespace(shape=(n, k)), weight_scale=None)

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
        block_sparse_moe=SimpleNamespace(gate=lambda x: x),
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


@gfx950
@pytest.mark.parametrize("m", _MS)
def test_norms_equal_add_rmsnorm_then_quantize_fp8(dev, m):
    h = 6144
    x, s, res = (_acts(m, h, seed, dev) for seed in (0, 1, 2))
    for shared in (None, s):
        hin = x if shared is None else x * 2 + shared
        norm, (normed, res_out) = _generic_norm(hin, res)
        q, qs = quantize_fp8(normed)
        got = T.norm_mxfp8(x, shared, res, norm.weight, norm.variance_epsilon)
        assert _bytes_equal(got[0], res_out)
        assert _bytes_equal(got[1], q) and _bytes_equal(got[2], qs)
    normed, res_out, q8, s8, q4, s4 = T.norm_moe_input(
        x, res, norm.weight, norm.variance_epsilon
    )
    norm_ref, res_ref = norm(x, res)
    q, qs = quantize_fp8(norm_ref)
    assert _bytes_equal(normed, norm_ref) and _bytes_equal(res_out, res_ref)
    assert _bytes_equal(q8, q) and _bytes_equal(s8, qs)
    if T.route_bucket(m):  # the routed experts' MXFP4 input, as aiter quantizes it
        q4_ref, s4_ref = per_1x32_f4_quant(
            norm_ref, quant_dtype=dtypes.fp4x2, shuffle=False
        )
        assert _bytes_equal(q4, q4_ref) and _bytes_equal(s4, s4_ref)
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
    g = torch.Generator(device=dev).manual_seed(seed)
    w = (torch.randn(n, k, device=dev, generator=g) * 0.5).to(_FP8)
    codes = torch.randint(118, 125, (n, k // 32), device=dev, generator=g)
    ws = codes.to(torch.uint8).view(torch.float8_e8m0fnu)
    return shuffle_weight(w, layout=(16, 16)), shuffle_mxfp8_bpreshuffle_scale(ws)


# qkv, o_proj, shared gate_up, shared down, dense gate_up, dense down
_LINEARS = [(9856, 6144), (6144, 8192), (6144, 6144), (6144, 3072), (24576, 6144)]


@gfx950
@pytest.mark.parametrize("n,k", _LINEARS + [(6144, 12288)])
def test_linears_equal_native_quant_linear(dev, n, k):
    w, ws = _mxfp8_weight(n, k, n + k, dev)
    for m in (1000, 3001, 8192):
        x = _acts(m, k, m, dev)
        want = native_quant_linear(
            x, w, ws, weight_group_rows=1, weight_preshuffled=True
        )
        assert _bytes_equal(T.linear_bf16(x, w, ws), want)
        xq, xs = quantize_fp8(x)
        assert _bytes_equal(T.linear_q(xq, xs.view(torch.uint8), w, ws), want)


@gfx950
@pytest.mark.parametrize("inter", [3072, 12288])
@pytest.mark.parametrize("m", (37, 1000, 8192))
def test_mlp_equals_the_generic_mlp(dev, inter, m):
    h = 6144

    def lin(n, k, seed):
        weight, weight_scale = _mxfp8_weight(n, k, seed, dev)
        return SimpleNamespace(weight=weight, weight_scale=weight_scale)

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
    q8, s8 = quantize_fp8(x)
    assert _bytes_equal(T.mlp_forward(mlp, q8, s8.view(torch.uint8)), want)


@pytest.fixture(scope="module")
def moe_layer():
    """A MiniMax-M3.1 MoE layer's MXFP4 experts (128 x 6144 x 3072) as
    Mxfp4MoEMethod holds them on gfx950, its raw w2, and the method's flags."""
    e, h, inter, dev = 128, 6144, 3072, "cuda"
    g = torch.Generator(device=dev).manual_seed(0)

    def quant(rows, cols):
        q = torch.empty(e, rows, cols // 2, dtype=torch.uint8, device=dev)
        s = torch.empty(e, rows, cols // 32, dtype=torch.uint8, device=dev)
        for i in range(e):
            w = torch.randn(rows, cols, generator=g, device=dev) * 0.02
            qi, si = per_1x32_f4_quant(
                w.to(torch.bfloat16), quant_dtype=dtypes.fp4x2, shuffle=False
            )
            q[i], s[i] = qi.view(torch.uint8), si.view(torch.uint8)
        return q, s

    (w13_q, w13_s), (w2_q, w2_s) = quant(2 * inter, h), quant(h, inter)

    def shuffle(q, s, gate_up):
        w = moe_shuffle_weight(
            q.view(dtypes.fp4x2), experts_cnt=e, is_guinterleave=False, gate_up=gate_up
        )
        scale = moe_shuffle_scale(
            s.view(-1, s.shape[-1]), e, is_guinterleave=False, gate_up=gate_up
        )
        return w, scale

    w13, s13 = shuffle(w13_q, w13_s, True)
    w2, s2 = shuffle(w2_q, w2_s, False)
    layer = SimpleNamespace(
        w13_weight=w13,
        w2_weight=w2,
        w13_weight_scale=s13,
        w2_weight_scale=s2,
        w13_input_scale=None,
        w2_input_scale=None,
        w13_bias=None,
        w2_bias=None,
        expert_mask=None,
        activation=ActivationType.Swiglu,
        swiglu_limit=7.0,
        apply_router_weight_on_input=False,
    )
    method = SimpleNamespace(
        quant_type=QuantType.per_1x32,
        is_guinterleave=False,
        fused_experts=None,
        use_triton=False,
        fp8_activations=False,
    )
    for name in ("fused_moe_extra_args", "activation_dtype"):
        fn = getattr(Mxfp4MoEMethod, name)
        setattr(method, name, functools.partial(fn, method))
    return SimpleNamespace(layer=layer, method=method, w2_raw=(w2_q, w2_s))


@gfx950
@pytest.mark.parametrize("m", [3001, 8192, 20000])
def test_aiter_takes_mxfp4_activations_in_route_buckets_but_not_interleaved(
    moe_layer, m
):
    """Where `apply_route_rows` hands aiter the post norm's MXFP4 codes: aiter's
    own activation dtype for the layer, MXFP4 for the separated gate / up M3.1
    ships, FP8 for an interleaved one (``ATOM_MOE_GU_ITLV``) on gfx950."""
    method = moe_layer.method
    interleaved = copy.copy(method)
    interleaved.is_guinterleave = True
    assert method.activation_dtype(moe_layer.layer, m) == dtypes.fp4x2
    assert (
        Mxfp4MoEMethod.activation_dtype(interleaved, moe_layer.layer, m) == dtypes.fp8
    )


def _routing(m, seed, two_hot):
    g = torch.Generator(device="cuda").manual_seed(seed)
    ids = torch.rand(m, 128, generator=g, device="cuda").topk(4).indices.int()
    weights = torch.rand(m, 4, generator=g, device="cuda").softmax(-1)
    if two_hot:  # any order of a bf16 atomic sum of two values agrees
        weights[:, 2:] = 0
    return weights, ids


def _routes(moe_layer, x, weights, ids, prequant):
    m, h = x.shape
    q4 = s4 = None
    if prequant:
        q4, s4 = per_1x32_f4_quant(x, quant_dtype=dtypes.fp4x2, shuffle=False)
        s4 = s4.view(torch.float8_e8m0fnu)
    routes = torch.full((m, 4, h), float("nan"), dtype=torch.bfloat16, device="cuda")
    ntok = torch.tensor([m], dtype=torch.int32, device="cuda")
    used = Mxfp4MoEMethod.apply_route_rows(
        moe_layer.method, moe_layer.layer, x, q4, s4, weights, ids, ntok, routes, True
    )
    return used, routes


@gfx950
@pytest.mark.parametrize("m", (1000, 3001, 5000, 8192, 16384, 20000))
def test_moe_route_rows_fold_to_the_generic_moe_output(dev, moe_layer, m, monkeypatch):
    """Route rows (the reduce GEMM2 in aiter's 4096+ buckets, its 128x128 tile in
    the 32768 one) or the summed
    output, with and without the post norm's MXFP4 input: folded with a shared
    output they give the generic MoE's ``routed * 2 + shared``."""
    monkeypatch.setattr(T, "_ROUTE_MODE", {})
    lay = moe_layer.layer
    for seed in (0, 1):
        x, shared = _acts(m, 6144, seed, dev, 0.25), _acts(m, 6144, seed + 9, dev)
        two_hot = get_padded_M(m) < 4096
        weights, ids = _routing(m, seed, two_hot=two_hot)
        want = fused_moe(
            x,
            lay.w13_weight,
            lay.w2_weight,
            weights,
            ids,
            expert_mask=None,
            activation=ActivationType.Swiglu,
            quant_type=QuantType.per_1x32,
            w1_scale=lay.w13_weight_scale,
            w2_scale=lay.w2_weight_scale,
            num_local_tokens=torch.tensor([m], dtype=torch.int32, device=dev),
            gate_mode=GateMode.SEPARATED.value,
            swiglu_limit=7.0,
        )
        for prequant in (False, True):
            used, routes = _routes(moe_layer, x, weights, ids, prequant)
            # Four-hot routing compares bytes only on the reduce GEMM2's route
            # rows; its atomic-sum fallback adds them in any order.
            assert used or two_hot, (
                f"no route rows at m={m}: aiter has no MiniMax-M3.1 reduce row for "
                "this bucket (ROCm/aiter#9060)"
            )
            T._ROUTE_MODE[get_padded_M(m)] = used
            assert _bytes_equal(T.materialize(routes, shared), want * 2 + shared)
            if used:
                assert not torch.isnan(routes.float()).any()


@gfx950
def test_the_ops_compile_to_the_eager_bytes(dev):
    """The fake impls under torch.compile (dynamic rows): the traced chain gives
    the eager bytes."""
    h = 6144
    norm, _ = _generic_norm(_acts(8, h, 0, dev), _acts(8, h, 1, dev))
    w, ws = _mxfp8_weight(9856, h, 7, dev)

    def chain(x, shared, res):
        res, xq, xs = T.norm_mxfp8(x, shared, res, norm.weight, 1e-6)
        y = T.linear_q(xq, xs, w, ws)[:, :h]
        normed, res, q8, s8, _, _ = T.norm_moe_input(y, res, norm.weight, 1e-6)
        return T.materialize(normed, res), q8, s8

    compiled = torch.compile(chain, dynamic=True, fullgraph=True)
    for m in (1000, 3001):
        args = [_acts(m, h, seed, dev) for seed in (4, 5, 6)]
        for a, b in zip(compiled(*args), chain(*args)):
            assert _bytes_equal(a, b)
