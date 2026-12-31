# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""MiniMax-M3.1 TP1 prefill path (atom/model_ops/minimax_m3/tp1_prefill.py):
where it runs, the ops' fake shapes and the MoE layer's hand-offs. Each op
against the generic path it replaces, byte for byte on a gfx950 GPU, is in
tests/gpu/test_minimax_m3_tp1_prefill.py."""

import functools
import inspect
import logging
import sys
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
        ((m, h // 2), torch.uint8),
        ((m, h // 32), torch.uint8),
    ]
    routes = torch.empty(m, 4, h, dtype=torch.bfloat16, device="meta")
    assert tp1_prefill._materialize_fake(routes, x).shape == (m, h)
    w = torch.empty(9856, h, dtype=_FP8, device="meta")
    assert tp1_prefill._linear_q_fake(xq, xs, w, None).shape == (m, 9856)
    assert tp1_prefill._linear_bf16_fake(x, w, None).shape == (m, 9856)
    assert tp1_prefill._mlp_fake(xq, xs, "x").shape == (m, h)
    pair = tp1_prefill._moe_ffn_fake(x, xq, xs, None, None, None, "x")
    assert [t.shape for t in pair] == [(m, 4, h), (m, h)]


@pytest.fixture
def padded_m(tp1_prefill, monkeypatch):
    """aiter.fused_moe.get_padded_M (the next power of two below 32768), as
    tp1_prefill binds it; ``padded_m.calls`` counts its lookups."""
    calls = []

    def get_padded_M(m):
        calls.append(m)
        return min(1 << (m - 1).bit_length(), 32768)

    monkeypatch.setattr(tp1_prefill, "get_padded_M", get_padded_M)
    return SimpleNamespace(calls=calls)


@pytest.mark.parametrize("m,routes", [(1, False), (2048, False), (2049, True)])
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


@pytest.mark.parametrize("m, ran_routes", [(3001, True), (3001, False), (1000, True)])
def test_the_moe_route_mode_reaches_the_next_norm(
    tp1_prefill, padded_m, monkeypatch, m, ran_routes
):
    """moe_ffn hands its input, router logits and MXFP4 codes / scales on
    (forward_route_rows in a route bucket, the generic MoE into the summed rows
    below it) and records what landed for its bucket; the next layer's input
    norm and `materialize` read it: the four route rows [M, 4, H] with the RED4
    flags, else their sum [M, H] with the fold flags."""
    h, seen = 64, []
    monkeypatch.setattr(
        tp1_prefill,
        "tp1_triton",
        SimpleNamespace(
            NORM_INPUT_MX8="input",
            NORM_FOLD_MX8="fold",
            NORM_RED4_FOLD_MX8="red4",
            NORM_FOLD_H="fold_h",
            NORM_RED4_FOLD_H="red4_h",
            norm_mx=lambda flags, x, *a: seen.append((flags, tuple(x.shape))),
        ),
    )
    monkeypatch.setattr(tp1_prefill, "_ROUTE_MODE", {})
    shared_out = torch.zeros(m, h, dtype=torch.bfloat16)
    monkeypatch.setattr(tp1_prefill, "mlp_forward", lambda mlp, q8, s8: shared_out)

    in_bucket = tp1_prefill.route_bucket(m)
    x = torch.zeros(m, h, dtype=torch.bfloat16)
    logits = torch.zeros(m, 8)
    q4 = torch.zeros(m, h // 2, dtype=torch.uint8)
    s4 = torch.zeros(m, h // 32, dtype=torch.uint8)
    calls, outs = [], []

    class Experts:
        def forward_route_rows(self, hidden, router_logits, x_fp4, x_fp4_scale, out):
            calls.append("routes")
            outs.append(out)
            assert hidden is x and router_logits is logits
            assert x_fp4.dtype == torch.float4_e2m1fn_x2
            assert x_fp4.data_ptr() == q4.data_ptr() and x_fp4.shape == q4.shape
            assert x_fp4_scale.dtype == torch.float8_e8m0fnu
            assert x_fp4_scale.data_ptr() == s4.data_ptr()
            assert x_fp4_scale.shape == s4.shape
            assert out.shape == (m, 4, h)
            return ran_routes

        def __call__(self, hidden, router_logits, out):
            calls.append("summed")
            outs.append(out)
            assert hidden is x and router_logits is logits
            assert out.shape == (m, h)

    moe = SimpleNamespace(shared_experts=None, experts=Experts())
    monkeypatch.setattr(tp1_prefill, "_module", lambda name: moe)
    padded_m.calls.clear()
    routed, shared = tp1_prefill._moe_ffn(x, None, None, q4, s4, logits, "moe")
    assert padded_m.calls == [m]  # one bucket lookup per MoE call
    assert calls == ["routes" if in_bucket else "summed"]
    # the MoE writes into the returned routes: same storage, from its start
    assert outs[0].data_ptr() == routed.data_ptr()
    assert outs[0].untyped_storage().data_ptr() == routed.untyped_storage().data_ptr()
    tp1_prefill._norm_mxfp8(routed, shared, x, x[0], 1e-6)
    tp1_prefill._materialize(routed, shared)
    if ran_routes and tp1_prefill.route_bucket(m):
        assert seen == [("red4", (m, 4, h)), ("red4_h", (m, 4, h))]
    else:
        assert seen == [("fold", (m, h)), ("fold_h", (m, h))]


@pytest.fixture
def stage2_api(monkeypatch):
    """atom.model_ops.moe with aiter's public two-stage MoE API stubbed: the
    stage 2 records how it ran; ``api.per_slot`` is what aiter offers."""
    with atom_without_aiter() as load:
        moe = load("atom.model_ops.moe")
        fused_moe = sys.modules["aiter.fused_moe"]
        api = SimpleNamespace(moe=moe, per_slot=True, prepared=[], runs=[])

        def prepare(x, w1, w2, topk_weights, topk_ids, **kw):
            api.prepared.append(
                {"hidden_states": x, "topk": (topk_weights, topk_ids), **kw}
            )
            return "inputs"

        for name, fn in {
            "fused_moe_prepare_stage2": prepare,
            "supports_stage2_overrides": lambda inputs: api.per_slot,
            "fused_moe_run_stage2": lambda inputs, **kw: api.runs.append((inputs, kw)),
        }.items():
            monkeypatch.setattr(fused_moe, name, fn)
        yield api


@pytest.mark.parametrize("per_slot", [True, False])
def test_route_rows_run_aiters_per_slot_stage2_where_it_offers_it(stage2_api, per_slot):
    """With `apply`'s method-specific arguments: a Situv2 layer's betas too."""
    from aiter import ActivationType
    from aiter.ops.flydsl.moe_common import GateMode

    api = stage2_api
    api.per_slot = per_slot
    m, h = 3, 5
    layer = SimpleNamespace(
        w13_weight=None,
        w2_weight=None,
        w13_weight_scale=None,
        w2_weight_scale=None,
        w13_input_scale=None,
        w2_input_scale=None,
        w13_bias=None,
        w2_bias=None,
        expert_mask=None,
        activation=ActivationType.Situv2,
        activation_situ_beta=0.5,
        activation_situ_linear_beta=0.25,
        swiglu_limit=7.0,
        apply_router_weight_on_input=False,
    )
    method = SimpleNamespace(
        quant_type=None,
        is_guinterleave=False,
        fused_experts=None,
        use_triton=False,
        fp8_activations=False,
    )
    method.fused_moe_extra_args = functools.partial(
        api.moe.Mxfp4MoEMethod.fused_moe_extra_args, method
    )
    x, routes = torch.zeros(m, h), torch.empty(m, 4, h)
    weights, ids, count = _routing(m)
    used = api.moe.Mxfp4MoEMethod.apply_route_rows(
        method, layer, x, None, None, weights, ids, count, routes
    )
    assert used is per_slot
    ((prepared,),) = [api.prepared]
    assert prepared["topk"][0] is weights and prepared["topk"][1] is ids
    assert prepared["num_local_tokens"] is count
    assert (prepared["gate_mode"], prepared["swiglu_limit"]) == (
        GateMode.SEPARATED.value,
        7.0,
    )
    assert (prepared["beta"], prepared["linear_beta"]) == (0.5, 0.25)
    ((inputs, kw),) = api.runs
    assert inputs == "inputs"
    if per_slot:
        assert kw == {"out": routes, "per_slot": True}
    else:
        assert kw.keys() == {"out"} and kw["out"].shape == (m, h)
        assert kw["out"].data_ptr() == routes.data_ptr()


def _routing(m):
    """Distinct top-k weights, ids and scheduled-token count."""
    return torch.ones(m, 4), torch.zeros(m, 4, dtype=torch.int32), torch.tensor([m])


def _fake_apply(moe, x, routing, routes, result):
    """`Mxfp4MoEMethod.apply` bound to its real signature: it checks
    `apply_route_rows` hands it ``x``, the top-k weights and ids and the
    scheduled-token count in their places, with the summed rows as ``out``."""
    weights, ids, count = routing
    m, h = x.shape
    sig = inspect.signature(moe.Mxfp4MoEMethod.apply)

    def apply(*args, **kwargs):
        got = sig.bind(None, *args, **kwargs).arguments
        assert got["x"] is x
        assert got["topk_weights"] is weights and got["topk_ids"] is ids
        assert got["scheduled_tokens_gpu"] is count
        out = got["out"]
        assert out.data_ptr() == routes.data_ptr() and out.shape == (m, h)
        return out.fill_(1.0) if result is None else result

    return apply


@pytest.mark.parametrize("own_tensor", [False, True])
def test_summed_routes_take_the_experts_output_without_a_copy(stage2_api, own_tensor):
    """An expert path aiter's per-slot stage 2 does not serve gets the summed
    rows as `apply`'s ``out``: aiter's fused_moe writes it in place, so nothing
    is copied; an expert path that returns its own tensor is copied into it."""
    m, h = 3, 5
    x, routes = torch.zeros(m, h), torch.zeros(m, 4, h)
    routing = _routing(m)
    result = torch.full((m, h), 2.0) if own_tensor else None
    method = SimpleNamespace(
        fused_experts=None,
        use_triton=False,
        fp8_activations=True,
        apply=_fake_apply(stage2_api.moe, x, routing, routes, result),
    )
    layer = SimpleNamespace(
        global_num_experts=4,
        expert_map=None,
        activation=None,
        apply_router_weight_on_input=False,
    )
    used = stage2_api.moe.Mxfp4MoEMethod.apply_route_rows(
        method, layer, x, None, None, *routing, routes
    )
    assert used is False and not stage2_api.prepared
    want = 2.0 if own_tensor else 1.0
    assert (routes.view(-1)[: m * h] == want).all()
    assert not routes.view(-1)[m * h :].any()


@pytest.mark.parametrize(
    "term", ["fused_experts", "use_triton", "fp8_activations", "on_input"]
)
def test_route_rows_take_the_summed_output_on_other_expert_paths(stage2_api, term):
    """An expert path aiter's per-slot stage 2 does not serve takes `apply`'s
    summed output."""
    m, h = 3, 5
    x, routes = torch.zeros(m, h), torch.zeros(m, 4, h)
    routing = _routing(m)
    method = SimpleNamespace(
        fused_experts=object() if term == "fused_experts" else None,
        use_triton=term == "use_triton",
        fp8_activations=term == "fp8_activations",
        apply=_fake_apply(stage2_api.moe, x, routing, routes, None),
    )
    layer = SimpleNamespace(
        global_num_experts=4,
        expert_map=None,
        activation=None,
        apply_router_weight_on_input=term == "on_input",
    )
    used = stage2_api.moe.Mxfp4MoEMethod.apply_route_rows(
        method, layer, x, None, None, *routing, routes
    )
    assert used is False and not stage2_api.prepared and not stage2_api.runs
    assert (routes.view(-1)[: m * h] == 1.0).all()


@pytest.mark.parametrize("interleave", [False, True])
def test_route_rows_hand_aiter_the_mxfp4_input_only_where_it_takes_mxfp4(
    stage2_api, monkeypatch, interleave
):
    """An interleaved gate / up takes FP8 activations on gfx950: aiter then gets
    the bf16 rows, not the post norm's MXFP4 codes it would read as bf16."""
    from aiter import ActivationType, dtypes
    from aiter.ops.flydsl.moe_common import GateMode

    api = stage2_api
    asked = []

    def resolve(quant_type, w_dtype, **kw):
        asked.append(kw)
        interleaved = kw["gate_mode"] == GateMode.INTERLEAVE
        return dtypes.fp8 if interleaved else dtypes.fp4x2

    monkeypatch.setattr(
        sys.modules["aiter.fused_moe"], "resolve_activation_dtype", resolve
    )
    m, h = 4096, 64
    layer = SimpleNamespace(
        w13_weight=torch.empty(0, dtype=torch.uint8),
        w2_weight=None,
        w13_weight_scale=None,
        w2_weight_scale=None,
        w13_input_scale="w13_input_scale",
        w2_input_scale=None,
        w13_bias=None,
        w2_bias=None,
        expert_mask=None,
        activation=ActivationType.Swiglu,
        swiglu_limit=7.0,
        apply_router_weight_on_input=False,
    )
    method = SimpleNamespace(
        quant_type=None,
        is_guinterleave=interleave,
        fused_experts=None,
        use_triton=False,
        fp8_activations=False,
    )
    for name in ("fused_moe_extra_args", "activation_dtype"):
        fn = getattr(api.moe.Mxfp4MoEMethod, name)
        setattr(method, name, functools.partial(fn, method))
    x, routes = torch.zeros(m, h, dtype=torch.bfloat16), torch.empty(m, 4, h)
    x_fp4, x_fp4_scale = torch.zeros(m, h // 2), torch.zeros(m, h // 32)
    api.moe.Mxfp4MoEMethod.apply_route_rows(
        method, layer, x, x_fp4, x_fp4_scale, None, None, None, routes
    )
    ((ask,),) = [asked]
    assert ask["M"] == m
    assert ask["gate_mode"] == (
        GateMode.INTERLEAVE if interleave else GateMode.SEPARATED
    )
    ((prepared,),) = [api.prepared]
    assert prepared["gate_mode"] == ask["gate_mode"].value
    if interleave:
        assert prepared["hidden_states"] is x
        assert prepared["a1_scale"] == "w13_input_scale"
    else:
        assert prepared["hidden_states"] is x_fp4
        assert prepared["a1_scale"] is x_fp4_scale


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
    x_fp4, x_fp4_scale = object(), object()
    weights, ids = torch.ones(m, 4), torch.zeros(m, 4, dtype=torch.int32)
    placed_routes = (torch.full((m, 4), 2.0), torch.ones(m, 4, dtype=torch.int32))
    seen = {}
    monkeypatch.setattr(moe, "pass_scheduled_tokens_gpu", lambda rows: ("count", rows))

    def route(hidden, router_logits, may_place):
        seen["route"] = (hidden, router_logits, may_place)
        return weights, ids, placed

    def apply_route_rows(layer, *args):
        seen["apply"] = args
        return True

    method = SimpleNamespace(
        place_experts=lambda layer, w, i: placed_routes,
        apply_route_rows=apply_route_rows,
    )
    layer = _whole_moe_layer(
        _routing_logits=lambda hidden, router_logits: ("logits", router_logits),
        _route=route,
        quant_method=method,
    )
    used = moe.FusedMoE.forward_route_rows(layer, x, logits, x_fp4, x_fp4_scale, routes)
    assert used is True
    assert seen["route"][0] is x and seen["route"][2] is True
    assert seen["route"][1][0] == "logits" and seen["route"][1][1] is logits
    want_w, want_ids = (weights, ids) if placed else placed_routes
    hidden, fp4, fp4_scale, w, i, count, out = seen["apply"]
    assert hidden is x and out is routes
    assert fp4 is x_fp4 and fp4_scale is x_fp4_scale
    assert w is want_w and i is want_ids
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


@pytest.fixture
def m3_model():
    """atom.models.minimax_m3.model under the AITER stand-ins."""
    with atom_without_aiter() as load:
        yield load("atom.models.minimax_m3.model")


def _fake_ops(T, monkeypatch, seen):
    """tp1_prefill's ops as fakes that record (name, args, result); every
    output is its own tensor, so a swapped or dropped hand-off shows."""

    def rec(name, out):
        def op(*args):
            result = out(*args)
            seen.append((name, args, result))
            return result

        monkeypatch.setattr(T, name, op)

    rec("linear_bf16", lambda x, w, ws: x.new_full((x.shape[0], w.shape[0]), 1.0))
    rec("linear_q", lambda xq, xs, w, ws: xq.new_full((xq.shape[0], w.shape[0]), 1.0))
    rec("norm_mxfp8", lambda x, s, res, w, eps: (res + 1, res + 6, res + 7))
    rec(
        "norm_moe_input",
        lambda x, res, w, eps: (x + 0, res + 2, x + 6, x + 7, x + 8, x + 9),
    )
    rec("moe_ffn", lambda x, q8, s8, q4, s4, logits, name: (x + 3, x + 4))
    rec("materialize", lambda r, s: r * 2 + s)


def _moe_layer(defer: bool, gate):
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
        block_sparse_moe=SimpleNamespace(gate=gate),
        tp1_defer=defer,
        tp1_ffn_name="model.layers.1.tp1_ffn",
    )


@pytest.mark.parametrize("defer", [True, False])
def test_a_moe_layer_hands_on_its_pair_or_folds_it(m3_model, monkeypatch, defer):
    """Each op gets the outputs it needs, in their places: the post norm's
    bf16 rows, MXFP8 and MXFP4 codes / scales and the router logits reach
    moe_ffn; the MoE's (routed, shared) pair is handed on or folded."""
    seen, logits = [], []
    _fake_ops(m3_model.tp1_prefill, monkeypatch, seen)
    layer = _moe_layer(defer, lambda x: logits.append(x * 10) or logits[-1])
    pair = (torch.zeros(3, 8), torch.ones(3, 8))
    out, residual = m3_model.MiniMaxM3DecoderLayer._forward_tp1(
        layer, None, pair, torch.zeros(3, 8), False
    )
    assert [n for n, _, _ in seen] == [
        "norm_mxfp8",
        "linear_q",
        "linear_bf16",
        "norm_moe_input",
        "moe_ffn",
    ] + ([] if defer else ["materialize"])
    calls = {name: (args, result) for name, args, result in seen}
    # the previous MoE layer's pair reaches the input norm unfolded
    args, _ = calls["norm_mxfp8"]
    assert args[0] is pair[0] and args[1] is pair[1]
    normed, _, q8, s8, q4, s4 = calls["norm_moe_input"][1]
    args, moe_out = calls["moe_ffn"]
    (router_logits,) = logits
    want = (normed, q8, s8, q4, s4, router_logits, layer.tp1_ffn_name)
    assert len(args) == len(want)
    assert all(a is b for a, b in zip(args, want))
    if defer:
        assert out is moe_out
    else:
        args, folded = calls["materialize"]
        assert args[0] is moe_out[0] and args[1] is moe_out[1] and out is folded
    # o_proj gives 1s, the MoE (1 + 3, 1 + 4): the pair, or 4 * 2 + 5 folded
    if defer:
        assert [float(t[0, 0]) for t in out] == [4.0, 5.0]
    else:
        assert torch.equal(out, torch.full((3, 8), 13.0))
    assert torch.equal(residual, torch.full((3, 8), 3.0))
