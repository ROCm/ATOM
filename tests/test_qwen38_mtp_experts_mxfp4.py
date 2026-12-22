# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""ATOM_QWEN38_MTP_EXPERTS_MXFP4: only the drafter's routed experts quantize
online to MXFP4, only when asked, only on gfx950 and only with online
quantization on; the mono fallback draft runs MXFP4 experts through ATOM's MoE."""

import logging
from types import SimpleNamespace

import pytest
import torch
from aiter_stub import atom_without_aiter

_EXPERTS = "mtp.layers.0.mlp.experts"
# The Qwen3.8-Flash-Next MXFP4 recipe's online config: the target's dense
# layers to PTPC FP8, the drafter (``mtp.*``) excluded.
_ONLINE = {
    "global_quant_config": "ptpc_fp8",
    "exclude_layer": [
        "lm_head",
        "*mlp.gate",
        "*shared_expert_gate",
        "*mlp.experts*",
        "*mlp.shared_expert*",
        "*hyper_connection*",
        "*indexer*",
        "*.ple.*",
        "model.visual.*",
        "mtp.*",
    ],
}


@pytest.fixture(scope="module")
def impl():
    with atom_without_aiter() as load:
        yield load("atom.models.qwen4_exp_mtp"), load("atom.config")


def _quant_config(config, online):
    hf = SimpleNamespace(torch_dtype=torch.bfloat16, quantization_config=None)
    return config.QuantizationConfig(
        hf, online_quant_config=_ONLINE if online else None
    )


def _policy(impl, monkeypatch, flag, gfx, online=True):
    mtp, config = impl
    monkeypatch.setenv("ATOM_QWEN38_MTP_EXPERTS_MXFP4", flag)
    monkeypatch.setattr(mtp, "get_gfx_runtime", lambda: gfx)
    quant = _quant_config(config, online)
    assert quant.online_quant is online
    return mtp, mtp._UnquantizedMTPQuantizationConfig(
        quant, mtp._mtp_experts_mxfp4(quant.online_quant)
    )


@pytest.mark.parametrize(
    "flag, gfx, online, mxfp4, warning",
    [
        ("0", "gfx950", True, False, None),
        ("1", "gfx950", True, True, None),
        ("1", "gfx942", True, False, "ignored on gfx942"),
        ("1", "gfx950", False, False, "ignored without --online_quant_config"),
    ],
)
def test_routed_experts_quantize_online(
    impl, monkeypatch, caplog, flag, gfx, online, mxfp4, warning
):
    with caplog.at_level(logging.WARNING, logger="atom"):
        mtp, policy = _policy(impl, monkeypatch, flag, gfx, online)
    assert policy.experts_mxfp4 is mxfp4
    # The MoE layer asks with use_online_quant=True only when online quant is on.
    spec = policy.get_layer_quant_config(_EXPERTS, use_online_quant=online)
    assert (spec == mtp._mxfp4_online_spec()) is mxfp4
    assert (spec.quant_dtype == policy.torch_dtype) is not mxfp4
    warned = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    if warning is None:
        assert not any("MTP_EXPERTS_MXFP4" in m for m in warned)
    else:
        assert any(warning in m for m in warned), warned


@pytest.mark.parametrize(
    "name, online",
    [
        (_EXPERTS, False),
        ("mtp.layers.0.mlp.shared_expert.gate_up_proj", True),
        ("mtp.layers.0.self_attn.qkv_proj", True),
        ("mtp.fc_hidden", True),
    ],
)
def test_everything_else_in_the_drafter_stays_unquantized(
    impl, monkeypatch, name, online
):
    mtp, policy = _policy(impl, monkeypatch, "1", "gfx950")
    spec = policy.get_layer_quant_config(name, use_online_quant=online)
    assert spec == mtp.LayerQuantConfig(quant_dtype=policy.torch_dtype)


# --- the mono fallback draft (draft_fallback) ---------------------------------


@pytest.fixture(scope="module")
def fallback():
    with atom_without_aiter() as load:
        yield load("atom.models.qwen38.mono.draft_fallback"), load(
            "atom.mono.runtime.consensus"
        )


def _hc():
    return SimpleNamespace(
        hc_count=4,
        hidden_size=2560,
        fused_rank=320,
        hc_norm=SimpleNamespace(group_size=2560, variance_epsilon=1e-6),
        fused_w_cat=torch.empty(324, 10240, dtype=torch.bfloat16, device="meta"),
    )


def _layer(dtype):
    w = torch.empty(4, 4, dtype=dtype, device="meta")
    return SimpleNamespace(
        tp_size=1,
        ple=None,
        fused_hc=False,
        layer_type="qwen_sparse_attention",
        _attn_input_quant_dtype=lambda: None,
        mlp=SimpleNamespace(
            experts=SimpleNamespace(w13_weight=w, w2_weight=w),
            fuse_shared=False,
            shared_expert=object(),
            n_routed_experts=512,
        ),
        attn_hyper_connection=_hc(),
        mlp_hyper_connection=_hc(),
    )


# torch.uint8 stands for the MXFP4 packed experts: any dtype but BF16.
@pytest.mark.parametrize(
    "dtype, flag, accepted",
    [
        (torch.bfloat16, "0", True),
        (torch.bfloat16, "1", True),
        (torch.uint8, "1", True),
        (torch.uint8, "0", False),
    ],
)
def test_validate_layer_takes_quantized_experts_only_when_asked(
    fallback, monkeypatch, dtype, flag, accepted
):
    df, consensus = fallback
    monkeypatch.setenv("ATOM_QWEN38_MTP_EXPERTS_MXFP4", flag)
    layer = _layer(dtype)
    if accepted:
        df.validate_layer(layer)
    else:
        with pytest.raises(consensus.MonoUnsupported):
            df.validate_layer(layer)


def test_quantized_experts_build_no_one_row_experts(fallback, monkeypatch):
    df, _ = fallback
    monkeypatch.setenv("ATOM_QWEN38_MTP_EXPERTS_MXFP4", "1")
    monkeypatch.setattr(
        df, "NativeExperts", lambda *a: pytest.fail("built NativeExperts")
    )
    model = SimpleNamespace(layers=[_layer(torch.uint8)])
    assert df.prepare_experts(model) is None


class _Mix:
    def mix_fused(self, streams, pending=None):
        if pending is None:  # the attention mix: (mixed, (streams, raw))
            return streams, (streams, streams)
        return pending[0], (streams, pending[1])


@pytest.mark.parametrize("experts_built", [False, True])
def test_one_row_runs_atom_moe_without_built_experts(
    fallback, monkeypatch, experts_built
):
    df, _ = fallback
    monkeypatch.setattr(df, "_logged", True)
    monkeypatch.setattr(df, "attention", lambda module, positions, mixed: mixed)
    calls = []
    out = torch.full((1, 2), 3.0)

    def mlp(x):
        calls.append("atom_moe")
        return out

    layer = SimpleNamespace(
        attn_hyper_connection=_Mix(),
        mlp_hyper_connection=_Mix(),
        self_attn=None,
        mlp=mlp,
    )
    model = SimpleNamespace(
        layers=[layer], hyper_connection_mixer=_Mix(), hc_count=1, hidden_size=2
    )
    if experts_built:
        layer.mlp = SimpleNamespace(
            gate=lambda x: torch.zeros(1, 513),
            experts=None,
            shared_expert=lambda x: x,
        )
        monkeypatch.setattr(df, "_select", lambda *a: (None, None))
        monkeypatch.setattr(df, "sigmoid_mul", lambda s, g, r: r)

        def experts(x, ids, weights):
            calls.append("native_experts")
            return out

    else:
        experts = None
    state, head_input = df.native(model, experts, None, torch.ones(1, 2), None)
    assert calls == ["native_experts" if experts_built else "atom_moe"]
    assert torch.equal(head_input, out)
    assert state.shape == (1, 1, 2)
