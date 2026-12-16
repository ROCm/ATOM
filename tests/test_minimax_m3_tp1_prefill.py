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
    res_out, xq, xs = T._norm_mxfp8_fake(x, x, x, None, 1e-6)
    assert res_out.shape == (m, h) and xq.dtype == _FP8
    assert xs.shape == (m, h // 32) and xs.dtype == torch.uint8
    outs = T._norm_moe_input_fake(x, x, None, 1e-6)
    assert [(tuple(t.shape), t.dtype) for t in outs] == [
        ((m, h), torch.bfloat16),
        ((m, h), torch.bfloat16),
        ((m, h), _FP8),
        ((m, h // 32), torch.uint8),
        ((m, h // 2), torch.uint8),
        ((m, h // 32), torch.uint8),
    ]
    routes = torch.empty(m, 4, h, dtype=torch.bfloat16, device="meta")
    assert T._materialize_fake(routes, x).shape == (m, h)
    w = torch.empty(9856, h, dtype=_FP8, device="meta")
    assert T._linear_q_fake(xq, xs, w, None).shape == (m, 9856)
    assert T._linear_bf16_fake(x, w, None).shape == (m, 9856)
    assert T._mlp_fake(xq, xs, "x").shape == (m, h)
    pair = T._moe_ffn_fake(x, xq, xs, None, None, None, "x")
    assert [t.shape for t in pair] == [(m, 4, h), (m, h)]


@pytest.fixture
def padded_m(monkeypatch):
    """aiter.fused_moe.get_padded_M (the next power of two below 32768)."""
    import sys
    from types import ModuleType

    aiter = sys.modules.get("aiter") or ModuleType("aiter")
    fused_moe = ModuleType("aiter.fused_moe")
    fused_moe.get_padded_M = lambda m: min(1 << (m - 1).bit_length(), 32768)
    monkeypatch.setitem(sys.modules, "aiter", aiter)
    monkeypatch.setitem(sys.modules, "aiter.fused_moe", fused_moe)
    monkeypatch.setattr(aiter, "fused_moe", fused_moe, raising=False)


@pytest.mark.parametrize("m,routes", [(1, False), (2048, False), (2049, True)])
def test_route_rows_start_at_the_4096_bucket(padded_m, m, routes):
    assert T.route_bucket(m) is routes


def test_the_route_mode_is_read_per_bucket(padded_m, monkeypatch):
    """The norm after a MoE layer reads the mode the MoE recorded for its bucket:
    the four route rows, or their sum in the first M * H elements."""
    monkeypatch.setattr(T, "_ROUTE_MODE", {8192: True, 4096: False})
    routed = torch.arange(5000 * 4 * 2, dtype=torch.float32).view(5000, 4, 2)
    assert T._routed_input(routed, 5000, 2)[0]  # bucket 8192
    summed, x = T._routed_input(routed, 3000, 2)  # bucket 4096
    assert not summed and x.shape == (3000, 2)
    assert x.data_ptr() == routed.data_ptr()
    assert not T._routed_input(routed, 100, 2)[0]  # a bucket nothing recorded


@pytest.mark.parametrize("m, ran_routes", [(3001, True), (3001, False), (1000, True)])
def test_the_moe_route_mode_reaches_the_next_norm(padded_m, monkeypatch, m, ran_routes):
    """moe_ffn records what forward_route_rows did for its bucket; the next
    layer's input norm and `materialize` read it: the four route rows [M, 4, H]
    with the RED4 flags, else their sum [M, H] with the fold flags."""
    h, seen = 64, []
    monkeypatch.setattr(
        T,
        "_K",
        SimpleNamespace(
            NORM_INPUT_MX8="input",
            NORM_FOLD_MX8="fold",
            NORM_RED4_FOLD_MX8="red4",
            NORM_FOLD_H="fold_h",
            NORM_RED4_FOLD_H="red4_h",
            norm_mx=lambda flags, x, *a: seen.append((flags, tuple(x.shape))),
        ),
    )
    monkeypatch.setattr(T, "_ROUTE_MODE", {})
    shared_out = torch.zeros(m, h, dtype=torch.bfloat16)
    monkeypatch.setattr(T, "mlp_forward", lambda mlp, q8, s8: shared_out)

    def forward_route_rows(x, logits, x_fp4, x_fp4_scale, routes, allow_routes):
        assert routes.shape == (m, 4, h)
        assert allow_routes is (x_fp4 is not None) is T.route_bucket(m)
        return ran_routes and allow_routes

    experts = SimpleNamespace(forward_route_rows=forward_route_rows)
    moe = SimpleNamespace(shared_experts=None, experts=experts)
    monkeypatch.setattr(T, "_module", lambda name: moe)
    x = torch.zeros(m, h, dtype=torch.bfloat16)
    q4 = torch.zeros(m, h // 2, dtype=torch.uint8)
    s4 = torch.zeros(m, h // 32, dtype=torch.uint8)
    routed, shared = T._moe_ffn(x, None, None, q4, s4, None, "moe")
    T._norm_mxfp8(routed, shared, x, x[0], 1e-6)
    T._materialize(routed, shared)
    if ran_routes and T.route_bucket(m):
        assert seen == [("red4", (m, 4, h)), ("red4_h", (m, 4, h))]
    else:
        assert seen == [("fold", (m, h)), ("fold_h", (m, h))]


@pytest.fixture
def stage2_api(monkeypatch):
    """atom.model_ops.moe with aiter's public two-stage MoE API stubbed: the
    stage 2 records how it ran; ``api.per_slot`` is what aiter offers, None an
    aiter before ROCm/aiter#9320 (its check reads a MOEMetadata's fields)."""
    with atom_without_aiter() as load:
        moe = load("atom.model_ops.moe")
        fused_moe = sys.modules["aiter.fused_moe"]
        api = SimpleNamespace(moe=moe, per_slot=True, prepared=[], runs=[])

        def supports(inputs):
            if api.per_slot is None:
                raise AttributeError(
                    "'MoeStage2Inputs' object has no attribute 'run_1stage'"
                )
            return api.per_slot

        monkeypatch.setattr(moe, "_AITER_STAGE2_INPUTS", [True])
        for name, fn in {
            "fused_moe_prepare_stage2": lambda x, *a, **kw: api.prepared.append(
                {"hidden_states": x, **kw}
            )
            or "inputs",
            "supports_stage2_overrides": supports,
            "fused_moe_run_stage2": lambda inputs, **kw: api.runs.append((inputs, kw)),
        }.items():
            monkeypatch.setattr(fused_moe, name, fn)
        yield api


@pytest.mark.parametrize("per_slot", [True, False, None])
def test_route_rows_run_aiters_per_slot_stage2_where_it_offers_it(stage2_api, per_slot):
    """With `apply`'s method-specific arguments: a Situv2 layer's betas too. An
    aiter without per-slot inputs (None) gets the summed stage 2, no error."""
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
    used = api.moe.Mxfp4MoEMethod.apply_route_rows(
        method, layer, x, None, None, None, None, None, routes, True
    )
    assert used is bool(per_slot)
    ((prepared,),) = [api.prepared]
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


def test_an_aiter_without_per_slot_inputs_is_asked_once(stage2_api, caplog):
    """Where aiter's supports_stage2_overrides cannot take prepared inputs (an
    aiter before ROCm/aiter#9320), the first call learns it and runs its
    prepared stage 2 summed and says so once; later calls skip the prepare and
    take `apply`."""
    api = stage2_api
    api.per_slot = None
    m, h = 3, 5
    seen = []

    def apply(layer, x, *args, out=None, **kwargs):
        seen.append(out)
        return out

    method = SimpleNamespace(
        quant_type=None,
        is_guinterleave=False,
        fused_experts=None,
        use_triton=False,
        fp8_activations=False,
        apply=apply,
        fused_moe_extra_args=lambda layer, activation: {},
    )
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
        activation=None,
        global_num_experts=4,
        expert_map=None,
        apply_router_weight_on_input=False,
    )
    with caplog.at_level(logging.WARNING, logger="atom"):
        for _ in range(2):
            routes = torch.zeros(m, 4, h)
            used = api.moe.Mxfp4MoEMethod.apply_route_rows(
                method,
                layer,
                torch.zeros(m, h),
                None,
                None,
                None,
                None,
                None,
                routes,
                True,
            )
            assert used is False
    assert len(api.prepared) == 1 and len(api.runs) == 1
    assert [r.message.startswith("MoE route rows off") for r in caplog.records] == [
        True
    ]
    ((out,),) = [seen]
    assert out.data_ptr() == routes.data_ptr() and out.shape == (m, h)


@pytest.mark.parametrize("own_tensor", [False, True])
def test_summed_routes_take_aiters_output_without_a_copy(stage2_api, own_tensor):
    """Outside a route bucket the summed output goes to `apply` as its
    ``out``: aiter's fused_moe writes it in place, so nothing is copied; an
    expert path that returns its own tensor is copied into it."""
    m, h = 3, 5
    x, routes = torch.zeros(m, h), torch.zeros(m, 4, h)
    seen = {}

    def apply(layer, x, *args, out=None, **kwargs):
        seen["out"] = out
        if own_tensor:
            return torch.full((m, h), 2.0)
        return out.fill_(1.0)

    method = SimpleNamespace(
        fused_experts=None, use_triton=False, fp8_activations=False, apply=apply
    )
    layer = SimpleNamespace(
        global_num_experts=4,
        expert_map=None,
        activation=None,
        apply_router_weight_on_input=False,
    )
    used = stage2_api.moe.Mxfp4MoEMethod.apply_route_rows(
        method, layer, x, None, None, None, None, None, routes, False
    )
    assert used is False and not stage2_api.prepared
    assert seen["out"].data_ptr() == routes.data_ptr()
    assert seen["out"].shape == (m, h)
    want = 2.0 if own_tensor else 1.0
    assert (routes.view(-1)[: m * h] == want).all()
    assert not routes.view(-1)[m * h :].any()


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
        method, layer, x, x_fp4, x_fp4_scale, None, None, None, routes, True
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
