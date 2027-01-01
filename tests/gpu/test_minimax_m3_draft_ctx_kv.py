# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The MiniMax-M3.1 draft's MXFP8 paths on real native 1x32 FP8 `qkv_proj`
layers (loaded, then preshuffled by `process_weights_after_loading`, as
served):

- the one-GEMM context K/V (`MiniMaxM3DSpark.write_context_kv` through
  `_context_kv_weight` / `make_row_view` / `concat_linears`) writes, layer
  by layer, the K/V each layer's own projection gives on the same quantized
  input, and the K/V the unfused path (`super().write_context_kv`: bf16
  `hidden_norm`, then each `qkv_proj`) writes;
- a draft layer whose norms write the MXFP8 input (`mxfp8_input_config`) gives
  the output of the same layer with bf16 norms.

The GEMM kernel is chosen per output width, so the fp32 accumulation order of
the concatenated GEMM can differ from a layer's own: bf16 cancellation can drive
an element to ~1e-5 in a row whose absmax is ~300, so the bound on the same
input is one bf16 ulp of the ROW absmax, not of each element. Against the
unfused path the input itself can differ where the norm's fp32 reduction order
moves an E4M3 code one step (`test_gemma_rmsnorm_mxfp8.py`); measured on gfx950
it stays within the same bound (worst 0.25 of a row-absmax ulp)."""

from types import SimpleNamespace

import pytest
import torch
from aiter import QuantType, dtypes
from torch import nn

from atom.config import QuantizationConfig
from atom.model_ops import linear as linear_mod
from atom.model_ops.gemma_rmsnorm_mxfp8 import gemma_rmsnorm_mxfp8
from atom.model_ops.layernorm import GemmaRMSNorm
from atom.model_ops.linear import QKVParallelLinear
from atom.models import dspark_draft
from atom.models.minimax_m3 import dspark
from atom.quant_spec import LayerQuantConfig
from atom.utils import forward_context

# q_size == hidden, so a q-width output stands in for a layer's hidden
H, HEAD, NQ, LAYERS = 2048, 128, 16, 5
KV = HEAD


@pytest.fixture(scope="module", autouse=True)
def tp1():
    """One TP rank, and a real (not dummy) forward context, for the module:
    the module-scoped layers below are built under it."""
    group = SimpleNamespace(world_size=1, rank_in_group=0)
    ctx = SimpleNamespace(context=SimpleNamespace(is_dummy_run=False))
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(linear_mod, "get_tp_group", lambda: group)
        mp.setattr(dspark, "get_forward_context", lambda: ctx)
        mp.setattr(forward_context, "get_forward_context", lambda: ctx)
        yield


def _qkv(layer):
    qc = QuantizationConfig()
    qc.global_spec = LayerQuantConfig(
        quant_type=QuantType.per_1x32, quant_dtype=dtypes.fp8, weight_block_size=(1, 32)
    )
    lin = QKVParallelLinear(
        H, HEAD, NQ, KV // HEAD, bias=False, quant_config=qc,
        prefix=f"layers.{layer}.self_attn.qkv_proj",
    ).cuda()  # fmt: skip
    g = torch.Generator(device="cuda").manual_seed(layer)
    for shard, rows in (("q", NQ * HEAD), ("k", KV), ("v", KV)):
        codes = torch.randint(
            1, 112, (rows, H), dtype=torch.uint8, device="cuda", generator=g
        )
        sign = torch.randint(
            0, 2, (rows, H), dtype=torch.uint8, device="cuda", generator=g
        )
        w = (codes | (sign << 7)).view(torch.float8_e4m3fn)
        s = torch.randint(
            122, 130, (rows, H // 32), dtype=torch.uint8, device="cuda", generator=g
        ).view(torch.float8_e8m0fnu)
        lin.weight_loader(lin.weight, w, shard)
        lin.weight_loader(lin.weight_scale, s, shard)
    lin.process_weights_after_loading()
    return lin


@pytest.fixture(scope="module")
def projs(tp1):
    return [_qkv(i) for i in range(LAYERS)]


def _row_ulps(got, ref):
    """``|got - ref|`` in bf16 ulps of each row's absmax."""
    amax = ref.float().abs().amax(dim=1, keepdim=True).clamp_min(1e-30)
    ulp = torch.exp2(torch.floor(torch.log2(amax)) - 7)  # bf16: 7 mantissa bits
    return (got.float() - ref.float()).abs() / ulp


_CACHE0 = object()  # layer 0's k_cache, the key of `_fused_ctx_rope`'s plan


def _model(projs, writes):
    model = dspark.MiniMaxM3DSpark.__new__(dspark.MiniMaxM3DSpark)
    nn.Module.__init__(model)
    layers = []
    for i, proj in enumerate(projs):
        attn = dspark.M3DSparkAttention.__new__(dspark.M3DSparkAttention)
        nn.Module.__init__(attn)
        attn.qkv_proj, attn.q_size, attn.kv_size = proj, NQ * HEAD, KV
        attn.kv = SimpleNamespace(bound=True, k_cache=_CACHE0)
        attn._bound_cache = lambda: "cache"
        attn._norm_rope_write = (
            lambda q, k, v, nq, pos, slots, cache, i=i: writes.append(
                (i, k.clone(), v.clone())
            )
        )
        layer = dspark.M3DSparkDecoderLayer.__new__(dspark.M3DSparkDecoderLayer)
        nn.Module.__init__(layer)
        layer.self_attn = attn
        layers.append(layer)
    model.layers = nn.ModuleList(layers)
    model.fc = nn.Identity()
    model.hidden_norm = GemmaRMSNorm(H, eps=1e-6).cuda()
    model.hidden_norm.weight.data = (torch.randn(H, device="cuda") * 0.3).to(
        torch.bfloat16
    )
    model._ctx_kv = None
    # the per-layer writes (`_fused_ctx_rope` declines)
    model._ctx_rope = (_CACHE0, None)
    return model


@pytest.mark.parametrize("rows", [8, 56, 448])
def test_one_gemm_context_kv_writes_each_layers_kv(projs, rows):
    torch.manual_seed(rows)
    fused, unfused = [], []
    model = _model(projs, fused)
    taps = [(torch.randn(rows, H, device="cuda") * 3).to(torch.bfloat16)]
    positions = torch.arange(rows, device="cuda")
    slots = torch.arange(rows, device="cuda")
    model.write_context_kv(taps, positions, slots)
    assert model._ctx_kv, "the fused path did not serve these layers"
    assert [i for i, *_ in fused] == list(range(LAYERS))

    # same quantized input, each layer's own projection
    norm = model.hidden_norm
    xq, xs, _ = gemma_rmsnorm_mxfp8(taps[0], norm.weight, norm.variance_epsilon)
    for i, k, v in fused:
        own = dspark_draft.linear_out(projs[i](xq, x_scale=xs))
        ref = own[:, NQ * HEAD :]
        got = torch.cat([k, v], dim=1)
        assert float(_row_ulps(got, ref).max()) <= 1.0, i
        assert int((got != ref).sum()) <= 1e-3 * got.numel(), i

    # the unfused path: bf16 hidden_norm, then each qkv_proj
    model = _model(projs, unfused)
    model.hidden_norm.weight.data = norm.weight.data
    model._ctx_kv = ()  # `_context_kv_weight` declines: `super().write_context_kv`
    model.write_context_kv(taps, positions, slots)
    worst = 0.0
    for (i, k, v), (j, rk, rv) in zip(fused, unfused):
        assert i == j
        ulps = _row_ulps(torch.cat([k, v], 1), torch.cat([rk, rv], 1))
        worst = max(worst, float(ulps.max()))
    assert worst <= 1.0, worst  # measured worst on gfx950: 0.25


@pytest.mark.arch("gfx1250")
def test_a_steps_last_rows_get_the_same_bits_without_the_others(monkeypatch):
    """What ATOM_DSPARK_CTX_RING_ROWS rests on, at the draft's own TP1 shapes: aiter
    picks the kernels of the fc and of the K/V GEMM by the row count, and a row's K/V
    are the same bits among a ring's rows (4,224; 4,480 on a P/D pair) or more."""
    for name, size in {"H": 6144, "NQ": 64, "KV": 4 * HEAD}.items():
        monkeypatch.setitem(globals(), name, size)
    torch.manual_seed(0)
    writes = []
    model = _model([_qkv(i) for i in range(LAYERS)], writes)
    model.fc = model.build_context_fc(5 * H, H).cuda()
    model.fc.weight.data = (torch.randn(H, 5 * H, device="cuda") * 0.02).bfloat16()
    taps = [torch.randn(16384, H, device="cuda").bfloat16() for _ in range(5)]
    rows = torch.arange(16384, device="cuda")
    for last in (16384, 4224, 4480, 6500, 10501):  # each kind of K/V kernel it picks
        kept = rows[-last:]
        model.write_context_kv([tap[-last:] for tap in taps], kept, kept)
    assert model._ctx_kv, "the fused path did not serve these layers"
    for layer, *kv in writes[LAYERS:]:
        for got, whole in zip(kv, writes[layer][1:], strict=True):
            assert torch.equal(got, whole[-len(got) :]), (layer, len(got))


class _Proj(nn.Module):
    """A stand-in attention / MLP: the q rows of a real `qkv_proj`, taking its
    input bf16 or already MXFP8 (``x_scale``), as `M3DSparkAttention` and
    `MiniMaxM3MLP` do."""

    def __init__(self, proj, seen):
        super().__init__()
        self.proj, self.seen = proj, seen

    def forward(self, *args, x_scale=None):
        self.seen.append(x_scale is not None)
        out = dspark_draft.linear_out(self.proj(args[-1], x_scale=x_scale))
        return out[:, :H]


@pytest.mark.parametrize("rows", [8, 448])
@pytest.mark.parametrize("first", [True, False])
def test_mxfp8_norm_layer_matches_the_bf16_norm_layer(projs, rows, first):
    torch.manual_seed(rows + first)
    weights = [(torch.randn(H, device="cuda") * 0.3).to(torch.bfloat16) for _ in "ab"]

    def layer(mxfp8, seen):
        out = dspark.M3DSparkDecoderLayer.__new__(dspark.M3DSparkDecoderLayer)
        nn.Module.__init__(out)
        out.self_attn, out.mlp = _Proj(projs[0], seen), _Proj(projs[1], seen)
        norms = []
        for lin, w in zip(projs[:2], weights):
            qc = dspark_draft.mxfp8_input_config(lin) if mxfp8 else None
            norm = GemmaRMSNorm(
                H, eps=1e-6, quant_config=qc, mxfp8_out=qc is not None
            ).cuda()
            norm.weight.data = w
            norms.append(norm)
        out.input_layernorm, out.post_attention_layernorm = norms
        return out

    assert dspark_draft.mxfp8_input_config(projs[0]) is not None
    x = (torch.randn(rows, H, device="cuda") * 3).to(torch.bfloat16)
    residual = None if first else (torch.randn(rows, H, device="cuda")).to(x.dtype)
    seen_fused, seen_bf16 = [], []
    out, res = layer(True, seen_fused)(None, x, residual)
    ref, ref_res = layer(False, seen_bf16)(None, x, residual)
    assert seen_fused == [True, True] and seen_bf16 == [False, False]
    # the residual is the norm's bf16 sum, written by both alike
    assert float(_row_ulps(res, ref_res).max()) <= 1.0
    worst = float(_row_ulps(out, ref).max())
    assert worst <= 1.0, worst  # measured worst on gfx950: 0.25


@pytest.mark.parametrize("heads", [1, 2, 4])  # KV heads per rank: TP>=4, TP2, TP1
@pytest.mark.parametrize("fp8", [False, True])
@pytest.mark.parametrize("rows", [8, 64, 448])
def test_ctx_rope_cache_one_launch(rows, fp8, heads):
    """`triton_multi_layer_kv_norm_rope_cache` (every layer in one launch)
    writes the caches the per-layer `triton_fused_norm_rope_cache` calls
    write, bit for bit."""
    from atom.model_ops.triton_fused_qkv_norm_rope_cache import (
        multi_layer_kv_write,
        triton_fused_norm_rope_cache,
        triton_multi_layer_kv_norm_rope_cache,
    )

    torch.manual_seed(rows + fp8 + 10 * heads)
    L, H, D, R, P16, MAXPOS = 5, heads, 128, 64, 64, 8192
    dt = torch.float8_e4m3fn if fp8 else torch.bfloat16
    X = 16 // torch.empty(0, dtype=dt).element_size()
    kv = (torch.randn(rows, L * 2 * H * D, device="cuda") * 2).to(torch.bfloat16)
    positions = torch.randint(0, MAXPOS, (rows,), device="cuda", dtype=torch.int64)
    slots = torch.randperm(P16 * 16, device="cuda")[:rows].to(torch.int64)
    slots[::7] = -1
    inv = 1.0 / (10000 ** (torch.arange(0, R, 2, device="cuda").float() / R))
    ang = torch.arange(MAXPOS, device="cuda").float()[:, None] * inv[None, :]
    rot = SimpleNamespace(
        rotary_dim=R,
        cos_cache=ang.cos().to(torch.bfloat16)[:, None, None, :],
        sin_cache=ang.sin().to(torch.bfloat16)[:, None, None, :],
    )
    norms = [
        SimpleNamespace(
            weight=(torch.randn(D, device="cuda") * 0.3).to(torch.bfloat16),
            variance_epsilon=1e-6,
        )
        for _ in range(L)
    ]

    def pools():
        k = torch.zeros(L, P16, H, D // X, 16, X, device="cuda", dtype=dt)
        v = torch.zeros(L, P16, H, 16 // X, D, X, device="cuda", dtype=dt)
        ks = torch.zeros(L, P16, H, 16, device="cuda") if fp8 else None
        vs = torch.zeros(L, P16, H, 16, device="cuda") if fp8 else None
        return k, v, ks, vs

    def layer(p, i):
        k, v, ks, vs = p
        return k[i], v[i], None if ks is None else ks[i], None if vs is None else vs[i]

    ref, got = pools(), pools()
    for i in range(L):
        kk = kv[:, 2 * i * H * D : (2 * i + 1) * H * D]
        vv = kv[:, (2 * i + 1) * H * D : (2 * i + 2) * H * D]
        triton_fused_norm_rope_cache(
            kk, kk, vv, positions, q_norm=norms[i], k_norm=norms[i], rotary_emb=rot,
            num_heads=0, num_kv_heads=H, head_dim=D, k_cache=ref[0][i], v_cache=ref[1][i],
            k_scale=layer(ref, i)[2], v_scale=layer(ref, i)[3], slot_mapping=slots,
            kv_cache_dtype="fp8" if fp8 else "auto",
        )  # fmt: skip
    kw = torch.stack([n.weight for n in norms])
    cos2, sin2 = (c.squeeze(-2).squeeze(-2) for c in (rot.cos_cache, rot.sin_cache))
    kvdt = "fp8" if fp8 else "auto"
    plan = multi_layer_kv_write(
        [layer(got, i) for i in range(L)], kw, cos2, sin2, R, 1e-6, kvdt
    )
    assert plan is not None
    triton_multi_layer_kv_norm_rope_cache(kv, positions, slots, plan)

    def bits(t):
        return t.view(torch.uint8) if t.element_size() == 1 else t

    for a, b in zip(ref, got):
        if a is not None:
            assert torch.equal(bits(a), bits(b))
    # layers not evenly spaced (one pool, out of order): refused, nothing written
    other = pools()
    shuffled = [layer(other, i) for i in (0, 1, 3, 2, 4)]
    assert multi_layer_kv_write(shuffled, kw, cos2, sin2, R, 1e-6, kvdt) is None


@pytest.mark.parametrize("fp8", [False, True])
def test_fused_ctx_rope_writes_the_per_layer_caches(fp8):
    """`MiniMaxM3DSpark._fused_ctx_rope` (the layers-alike check, the stacked
    k_norm weights, the cos/sin views and each layer's bound cache) writes
    what each layer's own `_norm_rope_write` does, bit for bit; layers that
    differ (the q_norm eps both writers normalise K with) take the per-layer
    writes."""
    torch.manual_seed(fp8)
    L, Hk, D, R, P16, MAXPOS, rows = 5, 2, 128, 64, 64, 8192, 64
    dt = torch.float8_e4m3fn if fp8 else torch.bfloat16
    X = 16 // torch.empty(0, dtype=dt).element_size()
    kv = (torch.randn(rows, L * 2 * Hk * D, device="cuda") * 2).to(torch.bfloat16)
    positions = torch.randint(0, MAXPOS, (rows,), device="cuda", dtype=torch.int64)
    slots = torch.randperm(P16 * 16, device="cuda")[:rows].to(torch.int64)
    slots[::7] = -1
    inv = 1.0 / (10000 ** (torch.arange(0, R, 2, device="cuda").float() / R))
    ang = torch.arange(MAXPOS, device="cuda").float()[:, None] * inv[None, :]
    cos = ang.cos().to(torch.bfloat16)[:, None, None, :]
    sin = ang.sin().to(torch.bfloat16)[:, None, None, :]

    def pool():
        k = torch.zeros(L, P16, Hk, D // X, 16, X, device="cuda", dtype=dt)
        v = torch.zeros(L, P16, Hk, 16 // X, D, X, device="cuda", dtype=dt)
        ks = torch.zeros(L, P16, Hk, 16, device="cuda") if fp8 else None
        vs = torch.zeros(L, P16, Hk, 16, device="cuda") if fp8 else None
        return k, v, ks, vs

    def attns(p, q_eps=(1e-6,) * L):
        out = []
        for i in range(L):
            a = SimpleNamespace(
                num_kv_heads=Hk, head_dim=D, kv_size=Hk * D,
                kv_cache_dtype="fp8" if fp8 else "auto",
                q_norm=SimpleNamespace(
                    weight=torch.ones(D, device="cuda", dtype=torch.bfloat16),
                    variance_epsilon=q_eps[i],
                ),
                k_norm=SimpleNamespace(
                    weight=(torch.randn(D, device="cuda") * 0.3).to(torch.bfloat16),
                    variance_epsilon=1e-6,
                ),
                rotary_emb=SimpleNamespace(rotary_dim=R, cos_cache=cos, sin_cache=sin),
            )  # fmt: skip
            a.k_norm.weight = nn.Parameter(a.k_norm.weight, requires_grad=False)
            a._bound_cache = lambda i=i: tuple(None if t is None else t[i] for t in p)
            a.kv = SimpleNamespace(k_cache=p[0])
            out.append(a)
        return out

    def model():
        m = dspark.MiniMaxM3DSpark.__new__(dspark.MiniMaxM3DSpark)
        nn.Module.__init__(m)
        m._ctx_rope = None
        return m

    def per_layer(layers):
        for i, a in enumerate(layers):
            k = kv[:, 2 * i * a.kv_size : (2 * i + 1) * a.kv_size]
            v = kv[:, (2 * i + 1) * a.kv_size : (2 * i + 2) * a.kv_size]
            dspark.M3DSparkAttention._norm_rope_write(
                a, k, k, v, 0, positions, slots, a._bound_cache()
            )

    def bits(t):
        return t.view(torch.uint8) if t.element_size() == 1 else t

    ref, got = pool(), pool()
    ref_attns = attns(ref)
    per_layer(ref_attns)
    got_attns = attns(got)
    for a, b in zip(got_attns, ref_attns):
        a.k_norm.weight.data.copy_(b.k_norm.weight.data)
    m = model()
    assert m._fused_ctx_rope(kv, positions, slots, got_attns)
    for a, b in zip(ref, got):
        if a is not None:
            assert torch.equal(bits(a), bits(b))

    # the plan is kept for the pool and rebuilt when layer 0's cache changes
    plan = m._ctx_rope
    assert m._fused_ctx_rope(kv, positions, slots, got_attns)
    assert m._ctx_rope is plan
    again = pool()
    again_attns = attns(again)
    for a, b in zip(again_attns, ref_attns):
        a.k_norm.weight.data.copy_(b.k_norm.weight.data)
    assert m._fused_ctx_rope(kv, positions, slots, again_attns)
    assert m._ctx_rope is not plan
    for a, b in zip(ref, again):
        if a is not None:
            assert torch.equal(bits(a), bits(b))

    # a layer with another q_norm eps: declined, nothing written
    other = pool()
    m = model()
    assert not m._fused_ctx_rope(
        kv, positions, slots, attns(other, q_eps=(1e-6,) * (L - 1) + (1e-5,))
    )
    assert m._ctx_rope[1] is None
    assert not bits(other[0]).any()
