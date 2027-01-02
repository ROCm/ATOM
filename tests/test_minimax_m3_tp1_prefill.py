# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""MiniMax-M3.1 TP1 prefill path (atom/model_ops/minimax_m3/tp1_prefill.py):
where it runs and the ops' fake shapes. The MoE layer's hand-off in the model
and each op against the generic path it replaces, byte for byte on a gfx950
GPU, are in tests/gpu/test_minimax_m3_tp1_prefill.py."""

import functools
import logging
import sys
from types import SimpleNamespace

import pytest
import torch
from aiter_stub import atom_without_aiter
from transformers import PretrainedConfig

_FP8 = torch.float8_e4m3fn
_FP4 = torch.float4_e2m1fn_x2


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
        ((m, h // 2), torch.uint8),
        ((m, h // 32), torch.uint8),
    ]
    routes = torch.empty(m, 4, h, dtype=torch.bfloat16, device="meta")
    assert tp1_prefill._materialize_fake(routes, x).shape == (m, h)
    w = torch.empty(9856, h, dtype=_FP8, device="meta")
    assert tp1_prefill._linear_q_fake(xq, xs, w, None).shape == (m, 9856)
    assert tp1_prefill._linear_bf16_fake(x, w, None).shape == (m, 9856)
    assert tp1_prefill._mlp_fake(xq, xs, "x").shape == (m, h)
    moe_ffn = tp1_prefill._moe_ffn_fake(x, xq, xs, None, None, None, "x")
    assert [t.shape for t in moe_ffn] == [(m, 4, h), (m, h)]


@pytest.fixture
def padded_m(tp1_prefill, monkeypatch):
    """aiter.fused_moe.get_padded_M (the next power of two below 32768)."""
    monkeypatch.setattr(
        tp1_prefill, "get_padded_M", lambda m: min(1 << (m - 1).bit_length(), 32768)
    )


@pytest.mark.parametrize("m,routes", [(2048, False), (2049, True)])
def test_route_rows_start_at_the_4096_bucket(tp1_prefill, padded_m, m, routes):
    assert tp1_prefill.route_bucket(m) is routes


def test_the_route_mode_is_read_per_bucket(tp1_prefill, padded_m, monkeypatch):
    """The norm after a MoE layer reads the mode the MoE recorded for its bucket:
    the four route rows, or their sum in the first M * H elements."""
    monkeypatch.setattr(tp1_prefill, "_ROUTE_MODE", {8192: True, 4096: False})
    routed = torch.arange(5000 * 4 * 2, dtype=torch.float32).view(5000, 4, 2)
    assert tp1_prefill._routed_input(routed, 5000, 2)[0]  # bucket 8192
    summed, x = tp1_prefill._routed_input(routed, 3000, 2)  # bucket 4096
    assert not summed and x.shape == (3000, 2)
    assert x.data_ptr() == routed.data_ptr()
    with pytest.raises(KeyError):  # a bucket nothing recorded
        tp1_prefill._routed_input(routed, 100, 2)


@pytest.mark.parametrize(
    "m, route_rows_layer, ran_routes",
    [(3001, True, True), (3001, True, False), (3001, False, True), (1000, True, True)],
)
def test_the_moe_route_mode_reaches_the_next_norm(
    tp1_prefill, padded_m, monkeypatch, m, route_rows_layer, ran_routes
):
    """moe_ffn hands its input, router logits and MXFP4 codes / scales on
    (forward_route_rows in a route bucket on a layer that takes it, else the
    generic MoE into the summed rows) and records what landed for its bucket;
    the next layer's input norm and `materialize` read it: the four route rows
    [M, 4, H] with the RED4 flags, else their sum [M, H] with the fold flags."""
    h, seen = 64, []
    flags = ("INPUT_MX8", "FOLD_MX8", "RED4_FOLD_MX8", "FOLD_H", "RED4_FOLD_H")
    kernels = SimpleNamespace(**{f"NORM_{f}": f for f in flags})
    kernels.norm_mx = lambda flags, x, *a: seen.append((flags, tuple(x.shape)))
    monkeypatch.setattr(tp1_prefill, "tp1_triton", kernels)
    monkeypatch.setattr(tp1_prefill, "_ROUTE_MODE", {})
    shared_out = torch.zeros(m, h, dtype=torch.bfloat16)
    monkeypatch.setattr(tp1_prefill, "mlp_forward", lambda mlp, q8, s8: shared_out)
    x, logits = torch.zeros(m, h, dtype=torch.bfloat16), torch.zeros(m, 8)
    q4 = torch.zeros(m, h // 2, dtype=torch.uint8)
    s4 = torch.zeros(m, h // 32, dtype=torch.uint8)
    calls = []

    class Experts:
        def forward_route_rows(self, hidden, router_logits, x_fp4, x_fp4_scale, out):
            calls.append(("routes", hidden, router_logits, out))
            assert (x_fp4.dtype, x_fp4_scale.dtype) == (_FP4, torch.float8_e8m0fnu)
            assert [t.data_ptr() for t in (x_fp4, x_fp4_scale, q4)] == [
                t.data_ptr() for t in (q4, s4, x_fp4)
            ]
            return ran_routes

        def __call__(self, hidden, router_logits, out):
            calls.append(("summed", hidden, router_logits, out))

    moe = SimpleNamespace(
        shared_experts=None, experts=Experts(), tp1_route_rows=route_rows_layer
    )
    monkeypatch.setattr(tp1_prefill, "_module", lambda name: moe)
    routed, shared = tp1_prefill._moe_ffn(x, None, None, q4, s4, logits, "moe")
    ((kind, hidden, router_logits, out),) = calls
    routes = route_rows_layer and tp1_prefill.route_bucket(m)
    assert kind == ("routes" if routes else "summed")
    assert hidden is x and router_logits is logits
    # the MoE writes into the returned routes, from its start
    assert out.shape == ((m, 4, h) if routes else (m, h))
    assert out.data_ptr() == routed.data_ptr()
    tp1_prefill._norm_mxfp8(routed, shared, x, x[0], 1e-6)
    tp1_prefill._materialize(routed, shared)
    red4 = routes and ran_routes
    shape = (m, 4, h) if red4 else (m, h)
    assert seen == [(f"{'RED4_' * red4}FOLD_{f}", shape) for f in ("MX8", "H")]


def moe_stand_in(method_cls, quant_type=None, **layer):
    """A MoE layer and its ``method_cls`` (Mxfp4MoEMethod) as the aiter expert
    path reads them: separated gate / up, SwiGLU clamped at 7, no input scales,
    biases or expert mask unless ``layer`` sets them."""
    names = ("w13_weight", "w2_weight", "w13_weight_scale", "w2_weight_scale")
    names += ("w13_input_scale", "w2_input_scale", "w13_bias", "w2_bias")
    defaults = {"swiglu_limit": 7.0, "apply_router_weight_on_input": False}
    layer = SimpleNamespace(
        **{**dict.fromkeys(names + ("expert_mask",)), **defaults, **layer}
    )
    method = SimpleNamespace(quant_type=quant_type, is_guinterleave=False)
    method.fp8_activations, method.moe = False, SimpleNamespace(in_dtype=torch.bfloat16)
    for name in ("fused_moe_extra_args", "activation_dtype", "_fused_moe_args"):
        setattr(method, name, functools.partial(getattr(method_cls, name), method))
    return layer, method


@pytest.fixture
def stage2_api(monkeypatch):
    """atom.model_ops.moe with aiter's public two-stage MoE API stubbed: the
    stage 2 records how it ran; ``api.per_slot`` is what aiter offers."""
    with atom_without_aiter() as load:
        moe = load("atom.model_ops.moe")
        api = SimpleNamespace(moe=moe, per_slot=True, prepared=[], runs=[])

        def prepare(x, w1, w2, topk_weights, topk_ids, **kw):
            api.prepared.append({"x": x, "topk": (topk_weights, topk_ids), **kw})
            return "inputs"

        for name, fn in {
            "fused_moe_prepare_stage2": prepare,
            "supports_stage2_overrides": lambda inputs: api.per_slot,
            "fused_moe_run_stage2": lambda inputs, **kw: api.runs.append((inputs, kw)),
        }.items():
            monkeypatch.setattr(moe, name, fn)
        yield api


@pytest.mark.parametrize("per_slot", [True, False])
@pytest.mark.parametrize("interleave", [False, True])
def test_route_rows_run_aiters_stage2_on_the_input_it_takes(
    stage2_api, monkeypatch, per_slot, interleave
):
    """aiter's per-slot stage 2 where it offers it, else the summed output, with
    `apply`'s arguments (a Situv2 layer's betas too); the post norm's MXFP4
    input only where aiter takes MXFP4 (an interleaved gate / up: FP8)."""
    from aiter import ActivationType, dtypes
    from aiter.ops.flydsl.moe_common import GateMode

    api, asked = stage2_api, []
    api.per_slot = per_slot
    gate = GateMode.INTERLEAVE if interleave else GateMode.SEPARATED

    def resolve(quant_type, w_dtype, gate_mode, M, **kw):
        asked.append((gate_mode, M))
        return dtypes.fp8 if gate_mode == GateMode.INTERLEAVE else dtypes.fp4x2

    monkeypatch.setattr(
        sys.modules["aiter.fused_moe"], "resolve_activation_dtype", resolve
    )
    m, h = 4096, 64
    layer, method = moe_stand_in(
        api.moe.Mxfp4MoEMethod,
        w13_weight=torch.empty(0, dtype=torch.uint8),
        w13_input_scale=object(),
        activation=ActivationType.Situv2,
        activation_situ_beta=0.5,
        activation_situ_linear_beta=0.25,
    )
    method.is_guinterleave = interleave
    x, routes = torch.zeros(m, h), torch.empty(m, 4, h)
    x_fp4, x_fp4_scale = torch.zeros(m, h // 2), torch.zeros(m, h // 32)
    weights, ids, count = torch.ones(m, 4), torch.zeros(m, 4), torch.tensor([m])
    used = api.moe.Mxfp4MoEMethod.apply_route_rows(
        method, layer, x, x_fp4, x_fp4_scale, weights, ids, count, routes
    )
    assert used is per_slot and asked == [(gate, m)]
    ((p,),) = [api.prepared]
    want = (x, layer.w13_input_scale) if interleave else (x_fp4, x_fp4_scale)
    got = (p["x"], p["a1_scale"], *p["topk"], p["num_local_tokens"])
    assert all(a is b for a, b in zip(got, (*want, weights, ids, count), strict=True))
    keys = ("gate_mode", "swiglu_limit", "beta", "linear_beta")
    assert [p[k] for k in keys] == [gate.value, 7.0, 0.5, 0.25]
    ((inputs, kw),) = api.runs
    out = kw.pop("out")
    assert inputs == "inputs" and kw == ({"per_slot": True} if per_slot else {})
    assert out.data_ptr() == routes.data_ptr()
    assert out.shape == (routes.shape if per_slot else (m, h))


def _whole_moe_layer(**over):
    """A FusedMoE's parallel attributes `forward_route_rows` checks."""
    return SimpleNamespace(**{"tp_size": 1, "dp_size": 1, "use_ep": False, **over})


@pytest.mark.parametrize("placed", [True, False])
def test_forward_route_rows_routes_as_forward_impl_does(
    stage2_api, monkeypatch, placed
):
    """`forward_route_rows` hands `apply_route_rows` the routes `_route` gives
    on the logits `_routing_logits` gives (placed by `place_experts` when
    `_route` did not place them) and the pass's scheduled-token count."""
    moe = stage2_api.moe
    m, h = 3, 5
    x, logits, routes = torch.zeros(m, h), torch.zeros(m, 8), torch.empty(m, 4, h)
    x_fp4, x_fp4_scale, routing_logits = object(), object(), object()
    weights, ids = torch.ones(m, 4), torch.zeros(m, 4, dtype=torch.int32)
    placed_routes = (torch.full((m, 4), 2.0), torch.ones(m, 4, dtype=torch.int32))
    seen = {}
    monkeypatch.setattr(moe, "pass_scheduled_tokens_gpu", lambda rows: ("count", rows))

    def route(hidden, router_logits, may_place):
        seen["route"] = (hidden, router_logits, may_place)
        return weights, ids, placed

    def routing(hidden, router_logits):
        assert hidden is x and router_logits is logits
        return routing_logits

    method = SimpleNamespace(
        place_experts=lambda layer, w, i: placed_routes,
        apply_route_rows=lambda layer, *args: seen.setdefault("apply", args) and True,
    )
    layer = _whole_moe_layer(_routing_logits=routing, _route=route, quant_method=method)
    used = moe.FusedMoE.forward_route_rows(layer, x, logits, x_fp4, x_fp4_scale, routes)
    assert used is True and seen["route"] == (x, routing_logits, True)
    *args, count, out = seen["apply"]
    want = (x, x_fp4, x_fp4_scale, *((weights, ids) if placed else placed_routes))
    assert all(a is b for a, b in zip((*args, out), (*want, routes), strict=True))
    assert count == ("count", m)


@pytest.mark.parametrize("over", [{"tp_size": 2}, {"dp_size": 2}, {"use_ep": True}])
def test_forward_route_rows_refuses_a_layer_not_one_ranks_whole_moe(stage2_api, over):
    """TP, DP or EP (a PCP merge or a DP-logical split implies TP > 1 or EP)."""
    with pytest.raises(NotImplementedError):
        stage2_api.moe.FusedMoE.forward_route_rows(
            _whole_moe_layer(**over), None, None, None, None, None
        )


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
