# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""ATOM_QWEN38_MTP_EXPERTS_MXFP4: only the drafter's routed experts quantize
online to MXFP4, only when asked, only on gfx950 and only with online
quantization on; the mono fallback draft runs MXFP4 experts through ATOM's MoE."""

import logging
import sys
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


def test_the_online_spec_is_mxfp4(impl, monkeypatch):
    """1x32 blocks of FP4 (the stand-in AITER dtypes are all one mock, so the
    dtype table is a real one here: MXFP8 would read "fp8")."""
    mtp, _ = impl
    quant_spec = sys.modules["atom.quant_spec"]
    assert mtp.LayerQuantConfig is quant_spec.LayerQuantConfig
    monkeypatch.setattr(quant_spec, "d_dtypes", {"fp4x2": "fp4x2", "fp8": "fp8"})
    mtp._mxfp4_online_spec.cache_clear()
    try:
        spec = mtp._mxfp4_online_spec()
    finally:
        mtp._mxfp4_online_spec.cache_clear()
    assert spec.quant_type == quant_spec.QuantType.per_1x32
    assert spec.quant_dtype == "fp4x2"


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
    # What Qwen4ExpMultiTokenPredictor builds for a BF16 MTP head.
    policy = mtp._mtp_quant_config(quant, quantized_mtp=False)
    assert isinstance(policy, mtp._UnquantizedMTPQuantizationConfig)
    return mtp, policy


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


def test_a_quantized_mtp_head_ignores_the_switch_with_a_warning(
    impl, monkeypatch, caplog
):
    mtp, config = impl
    monkeypatch.setenv("ATOM_QWEN38_MTP_EXPERTS_MXFP4", "1")
    monkeypatch.setattr(mtp, "get_gfx_runtime", lambda: "gfx950")
    with caplog.at_level(logging.WARNING, logger="atom"):
        policy = mtp._mtp_quant_config(_quant_config(config, True), quantized_mtp=True)
    assert not isinstance(policy, mtp._UnquantizedMTPQuantizationConfig)
    assert not getattr(policy, "experts_mxfp4", False)
    assert policy.get_layer_quant_config(_EXPERTS, True) != mtp._mxfp4_online_spec()
    assert any("MTP_EXPERTS_MXFP4 ignored" in r.getMessage() for r in caplog.records)


class _Recorded(torch.nn.Module):
    def __init__(self, *args, **kwargs):
        super().__init__()
        self.quant_config = kwargs.get("quant_config")


@pytest.mark.parametrize(
    "flag, online, quantized_mtp, mxfp4",
    [
        ("1", True, False, True),
        ("0", True, False, False),
        ("1", False, False, False),
        ("1", True, True, False),
    ],
)
def test_the_predictor_hands_its_draft_layer_the_applied_policy(
    impl, monkeypatch, flag, online, quantized_mtp, mxfp4
):
    """``Qwen4ExpMultiTokenPredictor`` reads the online-quant state, builds the
    draft layer with that policy, and records what it applied."""
    mtp, config = impl
    monkeypatch.setenv("ATOM_QWEN38_MTP_EXPERTS_MXFP4", flag)
    monkeypatch.setattr(mtp, "get_gfx_runtime", lambda: "gfx950")
    monkeypatch.setattr(mtp, "_mtp_weights_quantized", lambda model: quantized_mtp)
    monkeypatch.setattr(mtp, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(mtp, "moe_pad_align", lambda *a, **k: 64)
    for name in (
        "VocabParallelEmbedding",
        "ReplicatedLinear",
        "Qwen4ExpGroupedRMSNorm",
        "Qwen4ExpDecoderLayer",
        "Qwen4ExpHyperConnection",
    ):
        monkeypatch.setattr(mtp, name, _Recorded)
    hf = SimpleNamespace(
        num_hidden_layers=48,
        hc_count=4,
        hc_lowrank=320,
        hidden_size=2560,
        vocab_size=16,
        rms_norm_eps=1e-6,
        moe_intermediate_size=640,
        rope_parameters={},
    )
    atom_config = SimpleNamespace(
        hf_config=hf, model="/unused", quant_config=_quant_config(config, online)
    )
    predictor = mtp.Qwen4ExpMultiTokenPredictor(atom_config)
    assert predictor.experts_mxfp4 is mxfp4
    policy = predictor.layers[0].quant_config
    assert policy is predictor.fc_hidden.quant_config
    spec = policy.get_layer_quant_config(_EXPERTS, use_online_quant=online)
    assert (spec == mtp._mxfp4_online_spec()) is mxfp4


@pytest.mark.parametrize(
    "use_ep, tp, shard, refused",
    [
        (False, 8, 80, True),
        (False, 16, 40, True),
        (False, 4, 160, False),
        (False, 2, 320, False),
        (False, 1, 640, False),
        (True, 1, 640, False),
    ],
)
def test_mxfp4_experts_refuse_a_shard_that_splits_a_block(
    impl, use_ep, tp, shard, refused
):
    """640 expert columns: TP8 / TP16 shards (80 / 40) cut a 32-column MXFP4
    block between ranks and are refused; TP2 / TP4 and expert parallelism are
    whole blocks."""
    mtp, _ = impl
    experts = SimpleNamespace(
        use_ep=use_ep, tp_size=tp, intermediate_size_per_partition=shard
    )
    if refused:
        with pytest.raises(ValueError, match="multiple of 32"):
            mtp._check_mxfp4_expert_shard(experts)
    else:
        mtp._check_mxfp4_expert_shard(experts)
    mtp._check_mxfp4_expert_shard(None)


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


# torch.uint8 stands for the MXFP4 packed experts: any dtype but BF16. The
# guard keys on what the predictor applied, not on the switch: with the switch
# set but ignored, quantized experts are still refused.
@pytest.mark.parametrize(
    "dtype, applied, accepted",
    [
        (torch.bfloat16, False, True),
        (torch.bfloat16, True, True),
        (torch.uint8, True, True),
        (torch.uint8, False, False),
    ],
)
def test_validate_layer_takes_quantized_experts_only_when_applied(
    fallback, monkeypatch, dtype, applied, accepted
):
    df, consensus = fallback
    monkeypatch.setenv("ATOM_QWEN38_MTP_EXPERTS_MXFP4", "1")
    layer = _layer(dtype)
    if accepted:
        df.validate_layer(layer, applied)
    else:
        with pytest.raises(consensus.MonoUnsupported):
            df.validate_layer(layer, applied)


@pytest.mark.parametrize("applied", [True, False])
def test_quantized_experts_build_no_one_row_experts(fallback, monkeypatch, applied):
    df, consensus = fallback
    monkeypatch.setenv("ATOM_QWEN38_MTP_EXPERTS_MXFP4", "1")
    monkeypatch.setattr(
        df, "NativeExperts", lambda *a: pytest.fail("built NativeExperts")
    )
    model = SimpleNamespace(layers=[_layer(torch.uint8)], experts_mxfp4=applied)
    if applied:
        assert df.prepare_experts(model) is None
    else:
        with pytest.raises(consensus.MonoUnsupported):
            df.prepare_experts(model)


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
