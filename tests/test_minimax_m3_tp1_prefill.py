# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""MiniMax-M3.1 TP1 prefill path (atom/model_ops/minimax_m3/tp1_prefill.py):
where it runs and the ops' fake shapes. The MoE layer's hand-off in the model
and each op against the generic path it replaces, byte for byte on a gfx950
GPU, are in tests/gpu/test_minimax_m3_tp1_prefill.py."""

import logging
import sys
from types import SimpleNamespace

import pytest
import torch

from atom.model_ops.minimax_m3 import tp1_prefill as T

_FP8 = torch.float8_e4m3fn


@pytest.fixture
def ops(monkeypatch):
    monkeypatch.setattr(T, "kernels_available", lambda: True)
    monkeypatch.setenv("ATOM_M3_TP1_PREFILL", "1")


_PRODUCER = {"kv_connector": "mooncake", "kv_role": "kv_producer"}


def _deployment(**over):
    cfg = {
        "tensor_parallel_size": 1,
        "hf_config": SimpleNamespace(architectures=["MiniMaxM3SparseForCausalLM"]),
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


@pytest.mark.parametrize(
    "over, want",
    [
        ({}, True),
        ({"tensor_parallel_size": 2}, False),
        ({"kv_transfer_config": {}}, False),  # a server that decodes
        ({"kv_transfer_config": dict(_PRODUCER, kv_role="kv_consumer")}, False),
        ({"kv_transfer_config": {"kv_connector": "lmcache_offload"}}, False),  # offload
        ({"hf_config": SimpleNamespace(architectures=["LlamaForCausalLM"])}, False),
    ],
)
def test_path_needs_the_switch_a_tp1_producer_and_the_ops(ops, monkeypatch, over, want):
    assert T.path_enabled(_deployment(**over)) is want
    monkeypatch.setenv("ATOM_M3_TP1_PREFILL", "0")
    assert not T.path_enabled(_deployment(**over))
    monkeypatch.setenv("ATOM_M3_TP1_PREFILL", "1")
    monkeypatch.setattr(T, "kernels_available", lambda: False)
    assert not T.path_enabled(_deployment(**over))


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
    ops, monkeypatch, over, hidden, indexer_cp, plugin, want
):
    import atom.distributed.indexer_cp as icp
    from atom.plugin import prepare

    monkeypatch.setattr(icp, "indexer_cp_enabled", lambda: indexer_cp)
    monkeypatch.setattr(prepare, "is_plugin_mode", lambda: plugin)
    assert T.model_enabled(_deployment(**over), hidden) is want
    assert not T.model_enabled(_deployment(tensor_parallel_size=2, **over), hidden)


@pytest.mark.parametrize(
    "k, need",
    [
        (None, "a Triton with Gluon's AMD buffer ops"),  # no tp1_triton
        (SimpleNamespace(is_supported=lambda: False), "a gfx950 GPU"),
    ],
)
def test_model_logs_what_the_path_needs(monkeypatch, caplog, k, need):
    monkeypatch.setenv("ATOM_M3_TP1_PREFILL", "1")
    monkeypatch.setattr(T, "_K", k)
    with caplog.at_level(logging.INFO, logger="atom"):
        assert not T.model_enabled(_deployment(), 6144)
    assert f"MiniMax-M3 TP1 prefill path off: it needs {need}" in caplog.text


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
def test_linear_supported_takes_native_mxfp8_1x32_only(monkeypatch, attrs, ok):
    """A native MXFP8 1x32 linear stored preshuffled (the GEMM's B layout)."""
    monkeypatch.setenv("ATOM_GROUP32_WEIGHT_PRESHUFFLE", attrs.pop("preshuffle", "1"))
    attrs.setdefault("bias", None)
    attrs.setdefault("runs_bf16", False)
    assert T.linear_supported(SimpleNamespace(**attrs)) is ok


def test_fake_impls_give_the_real_shapes():
    m, h = 300, 6144
    x = torch.empty(m, h, dtype=torch.bfloat16, device="meta")
    res_out, xq, xs = T._norm_mxfp8_fake(x, x, x, None, 1e-6, 9856)
    assert res_out.shape == (m, h) and xq.dtype == _FP8
    assert xs.shape == (512, h // 32) and xs.dtype == torch.uint8
    outs = T._norm_moe_input_fake(x, x, None, 1e-6, 6144)
    assert [(tuple(t.shape), t.dtype) for t in outs] == [
        ((m, h), torch.bfloat16),
        ((m, h), torch.bfloat16),
        ((m, h), _FP8),
        ((512, h // 32), torch.uint8),
    ]
    assert T._materialize_fake(x, x).shape == (m, h)
    w = torch.empty(9856, h, dtype=_FP8, device="meta")
    assert T._linear_q_fake(xq, xs, w, None, None).shape == (m, 9856)
    assert T._linear_bf16_fake(x, w, None, None).shape == (m, 9856)
    assert T._mlp_fake(xq, xs, "x").shape == (m, h)
    assert [t.shape for t in T._moe_ffn_fake(x, xq, xs, None, "x")] == [(m, h)] * 2


@pytest.mark.parametrize("m,want", [(1, 256), (256, 256), (257, 512), (8192, 8192)])
def test_scale_rows_pad_to_256(m, want):
    assert T.scale_rows(m) == want


def test_psc_layout_needs_aiters_8wave_answer_1024_rows_and_k_256(monkeypatch):
    reads = {(8192, 9856, 6144), (1000, 9856, 6144)}
    monkeypatch.setattr(T, "_aiter_reads_preshuffled", lambda *shape: shape in reads)
    assert T.psc_layout(8192, 9856, 6144)
    assert not T.psc_layout(8192, 6144, 6144)  # aiter runs it row-major
    assert not T.psc_layout(1000, 9856, 6144)  # below 1024 rows
    reads |= {(8192, 9856, 6000), (8192, 9850, 6144)}
    assert not T.psc_layout(8192, 9856, 6000)  # K not a multiple of 256
    assert not T.psc_layout(8192, 9850, 6144)  # N not a multiple of 32


@pytest.mark.parametrize("kernel", ["flydsl_mxfp8_8w_256x256x128_F8_F8_B16_1x4", None])
def test_psc_layout_asks_aiters_query(monkeypatch, kernel):
    """Whether the GEMM reads pre-shuffled scales is aiter's answer
    (`mxscale_bpreshuffle_8wave_kernel`, ROCm/aiter#9353), not a reading of its
    tuned table here."""
    asked = []
    op = SimpleNamespace(
        mxscale_bpreshuffle_8wave_kernel=lambda *shape: asked.append(shape) or kernel
    )
    monkeypatch.setitem(sys.modules, "aiter.ops.gemm_op_a8w8", op)
    T._aiter_reads_preshuffled.cache_clear()
    try:
        assert T.psc_layout(8192, 9856, 6144) is (kernel is not None)
        assert asked == [(8192, 9856, 6144)]
    finally:
        T._aiter_reads_preshuffled.cache_clear()


@pytest.mark.parametrize("psc", [True, False])
@pytest.mark.parametrize("m", [1, 33, 3001, 8191])
def test_the_mxfp8_gemm_is_aiters_public_one(monkeypatch, m, psc):
    """Both layouts run aiter's public `gemm_a8w8_blockscale_bpreshuffle` on the
    producer's [m, k] activation: pre-shuffled (`scales_preshuffled`), the 1-D
    scales of `scale_rows(m)` rows and `weight_scale_w4`; row-major, the first m
    scale rows and `weight_scale`."""
    n, k = 9856, 256
    seen = {}

    def gemm(xq, w, xs, ws, dtype, scales_preshuffled):
        seen.update(xq=xq, xs=xs, ws=ws, dtype=dtype)
        seen["scales_pre"] = scales_preshuffled
        return torch.empty((xq.shape[0], w.shape[0]), dtype=dtype)

    monkeypatch.setitem(
        sys.modules, "aiter", SimpleNamespace(gemm_a8w8_blockscale_bpreshuffle=gemm)
    )
    monkeypatch.setattr(T, "_aiter_reads_preshuffled", lambda *shape: psc)
    monkeypatch.setattr(T, "_PSC_MIN_M", 1)
    xq, xs = T._empty_mxfp8(m, k, "cpu")
    ws, w4 = torch.empty(n, k // 32, dtype=torch.uint8), torch.empty(n * k // 32)
    y = T.gemm_mxfp8(xq, xs, torch.empty(n, k, dtype=_FP8), ws, w4)
    assert y.shape == (m, n) and seen["xq"] is xq
    assert seen["dtype"] == torch.bfloat16
    assert seen["scales_pre"] is psc
    if psc:
        assert seen["xs"].shape == (T.scale_rows(m) * k // 32,) and seen["ws"] is w4
    else:
        assert seen["xs"].shape == (m, k // 32) and seen["ws"] is ws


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
