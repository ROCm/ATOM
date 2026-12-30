# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A DSpark draft norm that writes the MXFP8 input of the next linear: which
linears take one (`mxfp8_input_config`), which quant configs put
`GemmaRMSNorm` in its per_1x32 FP8 mode, how `DSparkGQADecoderLayer` hands
the quantized input on (`x_scale`), and when several linears' rows concatenate
into one GEMM (`concat_linears`, the draft's context K/V), and that the
MiniMax-M3.1 draft layer, built through its own `__init__`, wires its norms and
`qkv_proj` that way. CPU."""

import importlib
from types import SimpleNamespace

import pytest
import torch
from aiter_stub import atom_without_aiter

E4M3 = torch.float8_e4m3fn


@pytest.fixture(scope="module")
def m():
    with atom_without_aiter() as load:
        layernorm = load("atom.model_ops.layernorm")
        yield SimpleNamespace(
            layernorm=layernorm,
            QuantType=layernorm.aiter.QuantType,
            quant_spec=load("atom.quant_spec"),
            draft=load("atom.models.dspark_draft"),
            config=load("atom.config"),
            linear=load("atom.model_ops.linear"),
            blockscale=load("atom.model_ops.blockscale"),
            m3_mlp=load("atom.models.minimax_m3.model"),
            m3=load("atom.models.minimax_m3.dspark"),
        )


def _lin(**kw):
    """The fields `LinearBase.__init__` sets that the choice reads."""
    fields = {
        "native_a8_group_rows": 1,
        "runs_bf16": False,
        "params_dtype": E4M3,
        "layer_quant_config": object(),
    }
    fields.update(kw)
    return SimpleNamespace(**fields)


def test_a_native_mxfp8_linear_hands_its_config_to_the_norm(m):
    lin = _lin()
    assert m.draft.mxfp8_input_config(lin) is lin.layer_quant_config


@pytest.mark.parametrize(
    "kw",
    [
        {"native_a8_group_rows": None},  # not native A8
        {"native_a8_group_rows": 32},  # 32x32 source blocks
        {"runs_bf16": True},  # dequantized to bf16 at load
        {"params_dtype": torch.float4_e2m1fn_x2},  # native W4A8
    ],
)
def test_any_other_linear_keeps_a_bf16_norm(m, kw):
    assert m.draft.mxfp8_input_config(_lin(**kw)) is None


def _norm(m, quant_type=None, dtype=E4M3, **kw):
    qc = (
        None
        if quant_type is None
        else m.quant_spec.LayerQuantConfig(
            quant_type=getattr(m.QuantType, quant_type), quant_dtype=dtype
        )
    )
    return m.layernorm.GemmaRMSNorm(64, quant_config=qc, **kw)


def test_gemma_norm_writes_mxfp8_only_when_asked_for_per_1x32_fp8(m):
    norm = _norm(m, "per_1x32", mxfp8_out=True)
    assert norm.use_fused_quant and norm.mxfp8_quant
    for args in ((None,), ("per_1x32", torch.float4_e2m1fn_x2), ("per_1x128",)):
        assert not _norm(m, *args).mxfp8_quant
    assert not _norm(m).use_fused_quant


def test_a_per_1x32_fp8_config_alone_keeps_the_bf16_norm(m):
    """Qwen3-Next builds its norms with the MXFP8 checkpoint's config and
    `write_bf16` (and `fused_allreduce`): they stay the unfused bf16 norm, as
    before this mode existed, and do not raise."""
    for kw in ({}, {"write_bf16": True}):
        norm = _norm(m, "per_1x32", **kw)
        assert not norm.use_fused_quant and not norm.mxfp8_quant


@pytest.mark.parametrize(
    "args, kw",
    [
        (("per_1x32",), {"mxfp8_out": True, "write_bf16": True}),
        ((None,), {"mxfp8_out": True}),  # asked for without the config
        (("per_1x32", torch.float4_e2m1fn_x2), {"mxfp8_out": True}),
    ],
)
def test_gemma_norm_mxfp8_refuses_what_it_cannot_write(m, args, kw):
    with pytest.raises(ValueError, match="mxfp8_out"):
        _norm(m, *args, **kw)


class _Recorder(torch.nn.Module):
    def __init__(self, calls, name):
        super().__init__()
        self.calls, self.name = calls, name

    def forward(self, *args, x_scale=None):
        x = args[-1]
        self.calls.append((self.name, x, x_scale))
        return x + 1


class _Norm(torch.nn.Module):
    """A norm in either contract: bf16 ``x`` / ``(x, residual)``, or the
    fused-quant ``(q, scale, bf16 or None[, residual])``."""

    def __init__(self, fused):
        super().__init__()
        self.use_fused_quant = fused

    def forward(self, x, residual=None):
        out = x * 2
        res = x if residual is None else x + residual
        if not self.use_fused_quant:
            return out if residual is None else (out, res)
        scale = torch.full((x.shape[0], 1), 7.0)
        return (out, scale, None) if residual is None else (out, scale, None, res)


@pytest.mark.parametrize("fused", [False, True])
@pytest.mark.parametrize("first", [True, False])
def test_the_draft_layer_hands_the_quantized_input_on(m, fused, first):
    calls = []
    layer = m.draft.DSparkGQADecoderLayer()
    layer.input_layernorm = _Norm(fused)
    layer.post_attention_layernorm = _Norm(fused)
    layer.self_attn = _Recorder(calls, "attn")
    layer.mlp = _Recorder(calls, "mlp")
    x = torch.ones(3, 4)
    residual = None if first else torch.full((3, 4), 5.0)
    out, res = layer(torch.zeros(3), x, residual)
    (_, a_in, a_scale), (_, m_in, m_scale) = calls
    want_res = x if first else x + residual
    assert torch.equal(a_in, x * 2)
    attn_out = x * 2 + 1
    assert torch.equal(m_in, attn_out * 2)
    assert torch.equal(res, attn_out + want_res)
    assert torch.equal(out, m_in + 1)
    if fused:
        assert a_scale is not None and m_scale is not None
    else:
        assert a_scale is None and m_scale is None


_M3_CONFIG = SimpleNamespace(
    num_attention_heads=4,
    num_key_value_heads=1,
    head_dim=64,
    hidden_size=256,
    rms_norm_eps=1e-6,
    max_position_embeddings=4096,
    rope_theta=5e6,
    dspark_ffn_hidden_size=128,
    sliding_window=0,
)


def _m3_layer(m, monkeypatch, native_mxfp8, tp=1, first=True, arch="gfx950", pull=True):
    """`M3DSparkDecoderLayer` through its own `__init__` at TP ``tp`` (rank 0),
    on a native 1x32 FP8 checkpoint config or an unquantized one. Only the TP
    size, the arch, aiter's pull MXFP8 switch and the rope (which build no
    linear or norm) are stood in."""
    group = SimpleNamespace(world_size=tp, rank_in_group=0)
    monkeypatch.setattr(m.linear, "get_tp_group", lambda: group)
    for mod in (m.m3, m.m3_mlp, m.layernorm):
        monkeypatch.setattr(mod, "get_tensor_model_parallel_world_size", lambda: tp)
    monkeypatch.setattr(m.layernorm, "get_gfx_runtime", lambda: arch)
    monkeypatch.setattr(m.layernorm, "pull_mxfp8_enabled", lambda: pull)
    monkeypatch.setattr(m.m3, "get_rope", lambda *a, **k: torch.nn.Identity())
    qc = None
    if native_mxfp8:
        qc = m.config.QuantizationConfig()
        qc.global_spec = m.quant_spec.LayerQuantConfig(
            quant_type=m.QuantType.per_1x32,
            quant_dtype=E4M3,
            weight_block_size=(1, 32),
        )
    atom_config = SimpleNamespace(kv_cache_dtype="fp8", kv_transfer_config={})
    return m.m3.M3DSparkDecoderLayer(
        atom_config, _M3_CONFIG, qc, layer_num=0, prefix="layers.0", first=first
    )


@pytest.mark.parametrize("native_mxfp8", [True, False])
def test_the_m31_draft_layer_builds_its_norms_for_the_linear_they_feed(
    m, monkeypatch, native_mxfp8
):
    layer = _m3_layer(m, monkeypatch, native_mxfp8)
    attn_in = m.draft.mxfp8_input_config(layer.self_attn.qkv_proj)
    mlp_in = m.draft.mxfp8_input_config(layer.mlp.gate_up_proj)
    assert (attn_in is not None, mlp_in is not None) == (native_mxfp8,) * 2
    for norm in (layer.input_layernorm, layer.post_attention_layernorm):
        assert norm.mxfp8_quant == native_mxfp8
        assert norm.use_fused_quant == native_mxfp8


def test_the_m31_draft_attention_runs_its_qkv_proj_on_the_mxfp8_input(m, monkeypatch):
    """The block pass hands `x_scale` to the real `qkv_proj`, whose native
    1x32 GEMM then takes the norm's E4M3 rows and scales as they are."""
    layer = _m3_layer(m, monkeypatch, native_mxfp8=True)
    attn = layer.self_attn
    calls = []

    def gemm(x, weight, weight_scale, x_scale=None, **_):
        calls.append((weight, x, x_scale))
        return torch.zeros(x.shape[0], weight.shape[0], dtype=torch.bfloat16)

    monkeypatch.setattr(m.blockscale, "native_quant_linear", gemm)
    monkeypatch.setattr(attn, "_bound_cache", lambda: None)  # warmup: no pool
    rows, hidden = 3, _M3_CONFIG.hidden_size
    xq = torch.zeros(rows, hidden, dtype=E4M3)
    xs = torch.ones(rows, hidden // 32, dtype=torch.uint8)
    out = attn(torch.arange(rows), xq, x_scale=xs)
    assert out.shape == (rows, hidden)
    weight, x, x_scale = calls[0]
    assert weight is attn.qkv_proj.weight
    assert x is xq and x_scale is xs


def test_a_pcp_stripe_gathers_before_the_one_gemm_context_kv(m, monkeypatch):
    """With ``pcp_num_tokens`` the taps are this rank's stripe: they go to
    the gather (`write_split_context_kv`), not to the one-GEMM K/V, which
    would write the stripe's rows at the full prefill's positions."""
    ctx = SimpleNamespace(context=SimpleNamespace(is_dummy_run=False))
    monkeypatch.setattr(m.m3, "get_forward_context", lambda: ctx)
    forward_context = importlib.import_module("atom.utils.forward_context")
    monkeypatch.setattr(forward_context, "get_forward_context", lambda: ctx)
    model = m.m3.MiniMaxM3DSpark.__new__(m.m3.MiniMaxM3DSpark)
    torch.nn.Module.__init__(model)
    attn = SimpleNamespace(kv=SimpleNamespace(bound=True))
    model.layers = [SimpleNamespace(self_attn=attn)]
    gathered = []

    def one_gemm():
        raise AssertionError("the one-GEMM K/V ran on a PCP stripe")

    model._context_kv_weight = one_gemm
    model.write_split_context_kv = lambda *args: gathered.append(args)
    taps, positions, slots = [torch.zeros(2, 8)], torch.arange(4), torch.arange(4)
    model.write_context_kv(taps, positions, slots, pcp_num_tokens=4)
    assert gathered == [(taps, positions, 4, slots)]


def _shard(rows=4, **kw):
    w = torch.arange(rows * 8, dtype=torch.float32).view(rows, 8)
    fields = {
        "native_a8_group_rows": 1,
        "input_size": 8,
        "output_size": rows,
        "weight": w,
        "weight_scale": w[:, :1] + 100,
        "runs_bf16": False,
        "bias": None,
    }
    fields.update(kw)
    return SimpleNamespace(**fields)


def test_shards_of_one_layout_concatenate(m):
    a, b = _shard(), _shard(weight=torch.ones(4, 8))
    got = m.draft.concat_linears([a, b])
    assert torch.equal(got.weight, torch.cat([a.weight, b.weight]))
    assert torch.equal(got.weight_scale, torch.cat([a.weight_scale, b.weight_scale]))
    assert (
        got.native_a8_group_rows,
        got.output_size_per_linear,
        got.weight.is_shuffled,
    ) == (1, 4, False)


@pytest.mark.parametrize(
    "kw",
    [
        {"native_a8_group_rows": 32},  # another layout
        {"output_size": 8},
        {"input_size": 16},
        {"native_a8_group_rows": None},  # not native A8
        {"runs_bf16": True},
        {"bias": torch.zeros(4)},
    ],
)
def test_shards_that_one_gemm_cannot_serve_do_not_concatenate(m, kw):
    other = _shard(**kw)
    assert m.draft.concat_linears([_shard(), other]) is None
    # a shard that is not native A8, runs bf16 or has a bias: not even alone
    if {"runs_bf16", "bias"} & kw.keys() or kw.get("native_a8_group_rows", 1) is None:
        assert m.draft.concat_linears([other, other]) is None


@pytest.mark.parametrize(
    "tp, arch, pull, folds",
    [
        (4, "gfx950", True, True),  # pull MXFP8 at TP4
        (4, "gfx950", False, False),  # an aiter without it
        (2, "gfx950", True, False),  # the pull schedule is TP4 only
        (4, "gfx1250", True, False),  # not measured there
        (4, "gfx942", True, False),
        (1, "gfx950", True, False),  # nothing to reduce
    ],
)
@pytest.mark.parametrize("first", [True, False])
def test_the_m31_draft_layer_folds_its_all_reduces_where_aiter_serves_mxfp8(
    m, monkeypatch, tp, arch, pull, folds, first
):
    layer = _m3_layer(
        m, monkeypatch, native_mxfp8=True, tp=tp, first=first, arch=arch, pull=pull
    )
    assert layer.fused_ar == folds
    assert layer.self_attn.o_proj.reduce_results == (not folds)
    assert layer.mlp.down_proj.reduce_results == (not folds)
    # the first layer's input is the replicated block embedding: nothing to fold
    assert layer.input_layernorm.fused_allreduce == (folds and not first)
    assert layer.post_attention_layernorm.fused_allreduce == folds
    for norm in (layer.input_layernorm, layer.post_attention_layernorm):
        assert norm.mxfp8_quant


def test_an_unquantized_m31_draft_layer_never_folds(m, monkeypatch):
    layer = _m3_layer(m, monkeypatch, native_mxfp8=False, tp=4)
    assert not layer.fused_ar
    assert layer.mlp.down_proj.reduce_results


def test_the_mxfp8_fold_refuses_where_aiter_does_not_serve_it(m, monkeypatch):
    monkeypatch.setattr(m.layernorm, "get_tensor_model_parallel_world_size", lambda: 4)
    monkeypatch.setattr(m.layernorm, "get_gfx_runtime", lambda: "gfx942")
    with pytest.raises(ValueError, match="fused_ar_mxfp8_served"):
        _norm(m, "per_1x32", mxfp8_out=True, fused_allreduce=True)


def test_the_folded_mxfp8_norm_returns_the_fused_ops_outputs_in_order(m, monkeypatch):
    """`GemmaRMSNorm(fused_allreduce=True, mxfp8_out=True)` runs aiter's AR +
    Gemma RMSNorm + MXFP8 op on its input, residual and raw weight, and hands
    on `(values, scales, None, residual_out)`: the fused-quant contract
    `_pre_norm` unpacks."""
    monkeypatch.setattr(m.layernorm, "get_tensor_model_parallel_world_size", lambda: 4)
    monkeypatch.setattr(m.layernorm, "get_gfx_runtime", lambda: "gfx950")
    monkeypatch.setattr(m.layernorm, "pull_mxfp8_enabled", lambda: True)
    norm = _norm(m, "per_1x32", mxfp8_out=True, fused_allreduce=True)
    assert norm.fused_allreduce and norm.mxfp8_quant
    x, residual = torch.randn(3, 64), torch.randn(3, 64)
    q, s, res = torch.zeros(3, 64), torch.ones(3, 2), torch.full((3, 64), 2.0)
    seen = []

    def fused(hidden, resid, n, quant_type, quant_dtype):
        seen.append((hidden, resid, n, quant_type, quant_dtype))
        return q, s, res

    monkeypatch.setattr(m.layernorm, "fused_allreduce_gemma_rms_norm_quant", fused)
    out = norm(x, residual)
    assert len(out) == 4
    assert out[0] is q and out[1] is s and out[2] is None and out[3] is res
    ((hidden, resid, n, quant_type, quant_dtype),) = seen
    assert hidden is x and resid is residual and n is norm
    assert (quant_type, quant_dtype) == ("per_1x32", E4M3)
    # what the draft layer takes from it
    a, a_scale, r = m.draft._pre_norm(norm, x, residual)
    assert a is q and a_scale is s and r is res


@pytest.mark.parametrize(
    "folds, want",
    [
        ((True, True, True), True),
        ((False, False), False),
        ((True, False, True), False),  # disagreement: everyone unfolds
        ((), False),
    ],
)
def test_the_draft_folds_its_final_norm_only_where_every_layer_folds(
    m, monkeypatch, folds, want
):
    layers = [
        _m3_layer(m, monkeypatch, native_mxfp8=True, tp=4, first=i == 0, pull=f)
        for i, f in enumerate(folds)
    ]
    assert [layer.fused_ar for layer in layers] == list(folds)
    assert m.m3.agree_draft_fold(layers) == want
    for i, layer in enumerate(layers):
        assert layer.fused_ar == want
        assert layer.self_attn.o_proj.reduce_results == (not want)
        assert layer.mlp.down_proj.reduce_results == (not want)
        assert layer.input_layernorm.fused_allreduce == (want and i > 0)
        assert layer.post_attention_layernorm.fused_allreduce == want
