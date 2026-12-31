# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""MiniMax-M3.1 TP1 prefill path (atom/model_ops/minimax_m3/tp1_prefill.py):
where it runs and the ops' fake shapes. The MoE layer's hand-off in the model
and each op against the generic path it replaces, byte for byte on a gfx950
GPU, are in tests/gpu/test_minimax_m3_tp1_prefill.py."""

import logging
from types import SimpleNamespace

import pytest
import torch
from aiter_stub import atom_without_aiter
from transformers import PretrainedConfig

_FP8 = torch.float8_e4m3fn


@pytest.fixture(scope="module")
def tp1_prefill():
    """The module under test; on a host without a usable AITER (the CPU job)
    against its stand-ins."""
    with atom_without_aiter() as load:
        yield load("atom.model_ops.minimax_m3.tp1_prefill")


@pytest.fixture
def gfx950(tp1_prefill, monkeypatch):
    monkeypatch.setattr(tp1_prefill.tp1_triton, "is_supported", lambda: True)
    monkeypatch.setenv("ATOM_M3_TP1_PREFILL", "1")


_PRODUCER = {"kv_connector": "mooncake", "kv_role": "kv_producer"}


def _deployment(**over):
    cfg = {
        "tensor_parallel_size": 1,
        "kv_transfer_config": _PRODUCER,
        "dp": 1,
        "enable_dp_attention": False,
        "prefill_context_parallel_size": 1,
        "sequence_parallel_size": 1,
    }
    cfg.update(over)
    return SimpleNamespace(
        parallel_config=SimpleNamespace(data_parallel_size=cfg.pop("dp")), **cfg
    )


@pytest.fixture
def no_other_mode(monkeypatch):
    import atom.distributed.indexer_cp as icp
    from atom.plugin import prepare

    monkeypatch.setattr(icp, "indexer_cp_enabled", lambda: False)
    monkeypatch.setattr(prepare, "is_plugin_mode", lambda: False)


@pytest.mark.parametrize(
    "over, want",
    [
        ({}, True),
        ({"tensor_parallel_size": 2}, False),
        ({"kv_transfer_config": {}}, False),  # a server that decodes
        ({"kv_transfer_config": dict(_PRODUCER, kv_role="kv_consumer")}, False),
        ({"kv_transfer_config": {"kv_connector": "lmcache_offload"}}, False),  # offload
    ],
)
def test_path_needs_the_switch_a_tp1_producer_and_a_gfx950_gpu(
    tp1_prefill, gfx950, no_other_mode, monkeypatch, over, want
):
    assert tp1_prefill.model_enabled(_deployment(**over), 6144) is want
    monkeypatch.setenv("ATOM_M3_TP1_PREFILL", "0")
    assert not tp1_prefill.model_enabled(_deployment(**over), 6144)
    monkeypatch.setenv("ATOM_M3_TP1_PREFILL", "1")
    monkeypatch.setattr(tp1_prefill.tp1_triton, "is_supported", lambda: False)
    assert not tp1_prefill.model_enabled(_deployment(**over), 6144)


@pytest.mark.parametrize("min_load", [None, "256"])
def test_an_unknown_connector_stops_config_or_else_its_compile_key(
    monkeypatch, min_load
):
    """Any model, not only M3: the P/D producer role is a factor of every key. The
    offload load threshold, when not set, follows the connector, and refuses it
    first."""
    from atom import config as config_module

    hf = PretrainedConfig(
        architectures=["Qwen3ForCausalLM"],
        num_hidden_layers=2,
        num_attention_heads=8,
        num_key_value_heads=8,
        hidden_size=64,
        max_position_embeddings=4096,
    )
    hf.model_type = "qwen3"
    monkeypatch.setattr(config_module, "get_hf_config", lambda *a, **kw: hf)
    monkeypatch.setattr(config_module, "get_generation_config", lambda _: None)
    monkeypatch.setattr(config_module, "QuantizationConfig", lambda *a, **kw: None)
    monkeypatch.setenv("ATOM_M3_TP1_PREFILL", "1")

    def build():
        return config_module.Config(
            model="unused-local-config",
            enforce_eager=True,
            compilation_config=config_module.CompilationConfig(
                level=0, use_cudagraph=False
            ),
            kv_transfer_config={"kv_connector": "NoSuchConnector"},
        )

    unknown = pytest.raises(ValueError, match="unknown KV connector 'NoSuchConnector'")
    if min_load is None:
        monkeypatch.delenv("OFFLOAD_MIN_LOAD_TOKENS", raising=False)
        with unknown:
            build()
    else:
        monkeypatch.setenv("OFFLOAD_MIN_LOAD_TOKENS", min_load)
        config = build()
        with unknown:
            config.compute_hash()


@pytest.mark.parametrize(
    "over, hidden, indexer_cp, plugin, want",
    [
        ({}, 6144, False, False, True),
        ({}, 4096, False, False, False),  # the norms are built for hidden 6144
        ({"dp": 2}, 6144, False, False, False),
        ({"enable_dp_attention": True}, 6144, False, False, False),
        ({"prefill_context_parallel_size": 2}, 6144, False, False, False),
        ({"sequence_parallel_size": 2}, 6144, False, False, False),
        ({}, 6144, True, False, False),
        ({}, 6144, False, True, False),  # plugin mode patches the attention
    ],
)
def test_model_runs_it_only_on_the_measured_deployment(
    tp1_prefill, gfx950, monkeypatch, over, hidden, indexer_cp, plugin, want
):
    import atom.distributed.indexer_cp as icp
    from atom.plugin import prepare

    monkeypatch.setattr(icp, "indexer_cp_enabled", lambda: indexer_cp)
    monkeypatch.setattr(prepare, "is_plugin_mode", lambda: plugin)
    deployment = _deployment(**over)
    assert tp1_prefill.model_enabled(deployment, hidden) is want
    tp2 = _deployment(tensor_parallel_size=2, **over)
    assert not tp1_prefill.model_enabled(tp2, hidden)


def test_model_logs_that_the_path_needs_a_gfx950_gpu(tp1_prefill, monkeypatch, caplog):
    monkeypatch.setenv("ATOM_M3_TP1_PREFILL", "1")
    monkeypatch.setattr(tp1_prefill.tp1_triton, "is_supported", lambda: False)
    with caplog.at_level(logging.INFO, logger="atom"):
        assert not tp1_prefill.model_enabled(_deployment(), 6144)
    assert "MiniMax-M3 TP1 prefill path off: it needs a gfx950 GPU" in caplog.text


@pytest.mark.parametrize(
    "attrs,ok",
    [
        ({"native_a8_group_rows": 1, "params_dtype": _FP8}, True),
        ({"native_a8_group_rows": 1, "params_dtype": _FP8, "preshuffle": "0"}, False),
        ({"native_a8_group_rows": 32, "params_dtype": _FP8}, False),
        ({"native_a8_group_rows": None, "params_dtype": _FP8}, False),
        ({"native_a8_group_rows": 1, "params_dtype": torch.bfloat16}, False),
        ({"native_a8_group_rows": 1, "params_dtype": _FP8, "runs_bf16": True}, False),
        ({"native_a8_group_rows": 1, "params_dtype": _FP8, "bias": object()}, False),
    ],
)
def test_linear_supported_takes_native_mxfp8_1x32_only(
    tp1_prefill, monkeypatch, attrs, ok
):
    """A native MXFP8 1x32 linear stored preshuffled (the GEMM's B layout)."""
    monkeypatch.setenv("ATOM_GROUP32_WEIGHT_PRESHUFFLE", attrs.pop("preshuffle", "1"))
    attrs.setdefault("bias", None)
    attrs.setdefault("runs_bf16", False)
    assert tp1_prefill.linear_supported(SimpleNamespace(**attrs)) is ok


def test_fake_impls_give_the_real_shapes(tp1_prefill):
    m, h = 300, 6144
    x = torch.empty(m, h, dtype=torch.bfloat16, device="meta")
    res_out, xq, xs = tp1_prefill._norm_mxfp8_fake(x, x, x, None, 1e-6)
    assert res_out.shape == (m, h) and xq.dtype == _FP8
    assert xs.shape == (m, h // 32) and xs.dtype == torch.uint8
    outs = tp1_prefill._norm_moe_input_fake(x, x, None, 1e-6)
    assert [(tuple(t.shape), t.dtype) for t in outs] == [
        ((m, h), torch.bfloat16),
        ((m, h), torch.bfloat16),
        ((m, h), _FP8),
        ((m, h // 32), torch.uint8),
    ]
    assert tp1_prefill._materialize_fake(x, x).shape == (m, h)
    w = torch.empty(9856, h, dtype=_FP8, device="meta")
    assert tp1_prefill._linear_q_fake(xq, xs, w, None).shape == (m, 9856)
    assert tp1_prefill._linear_bf16_fake(x, w, None).shape == (m, 9856)
    assert tp1_prefill._mlp_fake(xq, xs, "x").shape == (m, h)
    moe_ffn = tp1_prefill._moe_ffn_fake(x, xq, xs, None, "x")
    assert [t.shape for t in moe_ffn] == [(m, h)] * 2


def test_a_tp1_layer_never_takes_the_qkv_chain(monkeypatch):
    """`_forward_tp1` runs qkv_proj's weights itself, not `project_qkv`: sound
    because the QKV chain's static gate (`layer_ok`) serves TP4's per-rank heads
    (16 q / 1 KV / 1 index) only, and M3.1 at TP1 has 64 / 4 / 4 per rank."""
    from aiter_stub import atom_without_aiter

    with atom_without_aiter() as load:
        qkv_chain = load("atom.model_ops.minimax_m3.qkv_chain")
    monkeypatch.setattr(qkv_chain, "ROT", 64)
    caches = ("nvfp4", "nvfp4", False, False)
    assert qkv_chain.layer_ok(16, 1, 1, 64, *caches)
    assert not qkv_chain.layer_ok(64, 4, 4, 64, *caches)
