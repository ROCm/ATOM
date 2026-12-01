# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A DSpark draft norm that writes the MXFP8 input of the next linear: which
linears take one (`mxfp8_input_config`), which quant configs put
`GemmaRMSNorm` in its per_1x32 FP8 mode, how `DSparkGQADecoderLayer` hands
the quantized input on (`x_scale`), and when several linears' rows concatenate
into one GEMM (`concat_row_shards`, the draft's context K/V). CPU."""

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
    got = m.draft.concat_row_shards([a, b])
    assert torch.equal(got.weight, torch.cat([a.weight, b.weight]))
    assert torch.equal(got.weight_scale, torch.cat([a.weight_scale, b.weight_scale]))
    assert (got.group_rows, got.width, got.weight.is_shuffled) == (1, 4, False)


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
    assert m.draft.concat_row_shards([_shard(), other]) is None
    # a shard that is not native A8, runs bf16 or has a bias: not even alone
    if {"runs_bf16", "bias"} & kw.keys() or kw.get("native_a8_group_rows", 1) is None:
        assert m.draft.concat_row_shards([other, other]) is None
