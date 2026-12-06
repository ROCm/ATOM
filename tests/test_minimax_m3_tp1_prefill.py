# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""MiniMax-M3.1 TP1 prefill path (atom/model_ops/minimax_m3/tp1_prefill.py):
where it runs and the ops' fake shapes on any host; the MoE layer's hand-off
where the model imports; on a gfx950 GPU with the ops (ATOM's Triton / Gluon
build), each op against the generic path it replaces, byte for byte."""

import functools
import logging
import sys
from types import SimpleNamespace

import pytest
import torch
from conftest import gpu_stack_import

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
        ((m, h // 2), torch.uint8),
        ((m, h // 32), torch.uint8),
    ]
    routes = torch.empty(m, 4, h, dtype=torch.bfloat16, device="meta")
    assert T._materialize_fake(routes, x).shape == (m, h)
    w = torch.empty(9856, h, dtype=_FP8, device="meta")
    assert T._linear_q_fake(xq, xs, w, None, None).shape == (m, 9856)
    assert T._linear_bf16_fake(x, w, None, None).shape == (m, 9856)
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
    monkeypatch.setattr(T, "psc_layout", lambda m, n, k: False)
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
    T._norm_mxfp8(routed, shared, x, x[0], 1e-6, 9856)
    T._materialize(routed, shared)
    if ran_routes and T.route_bucket(m):
        assert seen == [("red4", (m, 4, h)), ("red4_h", (m, 4, h))]
    else:
        assert seen == [("fold", (m, h)), ("fold_h", (m, h))]


@pytest.fixture
def stage2_api(monkeypatch):
    """atom.model_ops.moe with aiter's public two-stage MoE API stubbed: the
    stage 2 records how it ran; ``api.per_slot`` is what aiter offers."""
    moe = gpu_stack_import("atom.model_ops.moe")
    fused_moe = sys.modules["aiter.fused_moe"]
    api = SimpleNamespace(moe=moe, per_slot=True, prepared=[], runs=[])
    for name, fn in {
        "fused_moe_prepare_stage2": lambda x, *a, **kw: api.prepared.append(
            {"hidden_states": x, **kw}
        )
        or "inputs",
        "supports_stage2_overrides": lambda inputs: api.per_slot,
        "fused_moe_run_stage2": lambda inputs, **kw: api.runs.append((inputs, kw)),
    }.items():
        monkeypatch.setattr(fused_moe, name, fn)
    return api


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
    used = api.moe.Mxfp4MoEMethod.apply_route_rows(
        method, layer, x, None, None, None, None, None, routes, True
    )
    assert used is per_slot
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


def _w4_index(rows: int, k: int) -> torch.Tensor:
    """Byte position of scale (row, group) in aiter's ``shuffle_scale`` (the
    w4 layout), from the 8-wave
    GEMM reader's formula (aiter ScalePreshuffledS2R)."""
    r = torch.arange(rows).view(-1, 1)
    g = torch.arange(k // 32).view(1, -1)
    rb, rr, kb, gg = r // 32, r % 32, g // 8, g % 8
    return (
        (rb * (k // 256) + kb) * 256
        + ((gg % 4) * 16 + rr % 16) * 4
        + (gg // 4) * 2
        + rr // 16
    )


@pytest.mark.parametrize("rows,k", [(1, 3072), (37, 6144), (256, 8192), (1000, 12288)])
def test_aiter_shuffle_scale_follows_the_reader_formula(rows, k):
    """The weight scales' w4 copy (linear.py: aiter's ``shuffle_scale``)."""
    shuffle_scale = pytest.importorskip("aiter.ops.shuffle").shuffle_scale
    scale = torch.randint(0, 255, (rows, k // 32), dtype=torch.uint8)
    w4 = shuffle_scale(scale.view(torch.float8_e8m0fnu)).view(-1).view(torch.uint8)
    assert w4.numel() == T.scale_rows(rows) * k // 32
    assert torch.equal(w4[_w4_index(rows, k).view(-1)], scale.view(-1))
    # rows past `rows` (up to the 256 padding) read the neutral exponent 127
    pad = torch.ones(w4.numel(), dtype=torch.bool)
    pad[_w4_index(rows, k).view(-1)] = False
    assert bool((w4[pad] == 127).all())


@pytest.mark.parametrize("m,want", [(1, 256), (256, 256), (257, 512), (8192, 8192)])
def test_scale_rows_pad_to_256(m, want):
    assert T.scale_rows(m) == want


def test_psc_layout_needs_an_unsplit_8wave_row_1024_rows_and_k_256(monkeypatch):
    rows = {(8192, 9856, 6144): (1, 4), (1000, 9856, 6144): (2, 8)}
    monkeypatch.setattr(T, "_psc_row", lambda m, n, k: rows.get((m, n, k)))
    assert T.psc_layout(8192, 9856, 6144)
    assert not T.psc_layout(8192, 6144, 6144)  # no unsplit 8-wave row
    assert not T.psc_layout(1000, 9856, 6144)  # below 1024 rows
    rows[(8192, 9856, 6000)] = rows[(8192, 9850, 6144)] = (1, 4)
    assert not T.psc_layout(8192, 9856, 6000)  # K not a multiple of 256
    assert not T.psc_layout(8192, 9850, 6144)  # N not a multiple of 32


def test_psc_layout_needs_psc_rows_to_fit_the_8wave_indexing(monkeypatch):
    """Past the 8-wave kernel's 32-bit indexing aiter runs bmm; the path keeps
    row-major scales there, counting the psc_rows(m) rows the GEMM runs."""
    row = {"kernelName": "flydsl_mxfp8_8w_256x256x128_F8_F8_B16_1x4"}
    cfg = {"n_split": 1, "waves_per_eu": 1, "xcd_swizzle": 4}
    op = SimpleNamespace(get_mxscale_bpreshuffle_config=lambda m, n, k, b: row)
    fly = SimpleNamespace(
        fits_shape=lambda m, n, k: m * n * 2 < 2**31 - 1,  # bf16 C
        parse_mxfp8_8wave_kernel_name=lambda name: cfg,
    )
    monkeypatch.setitem(sys.modules, "aiter.ops", SimpleNamespace(gemm_op_a8w8=op))
    monkeypatch.setitem(sys.modules, "aiter.ops.flydsl.gemm_a8w8_mxfp8_8wave", fly)
    T._psc_row.cache_clear()
    try:
        assert T.psc_layout(108928, 9856, 6144)
        assert not T.psc_layout(108929, 9856, 6144)  # runs 108960 rows
    finally:
        T._psc_row.cache_clear()


@pytest.mark.parametrize(
    "m,want", [(1, 32), (31, 32), (32, 32), (33, 64), (3001, 3008)]
)
def test_psc_rows_pad_m_to_32(m, want):
    assert T.psc_rows(m) == want


@pytest.mark.parametrize("m", [1, 17, 31, 32, 33, 3001, 8191, 8192, 8193])
def test_the_psc_gemm_runs_m_padded_to_32_and_returns_m_rows(monkeypatch, m):
    """The producers' activation holds psc_rows(m) rows in its storage; the 8-wave
    GEMM reads them in place and writes psc_rows(m) output rows, of which the
    first m come back."""
    n, k = 9856, 256
    seen = {}

    def gemm(xq, w, xs, ws_w4, out, **kw):
        seen.update(xq=xq, xs=xs, out=out)
        out.copy_(torch.arange(out.shape[0]).view(-1, 1).expand_as(out))
        return out

    fly = SimpleNamespace(flydsl_mxfp8_8wave_gemm=gemm)
    monkeypatch.setitem(sys.modules, "aiter.ops.flydsl.gemm_a8w8_mxfp8_8wave", fly)
    monkeypatch.setattr(T, "_psc_row", lambda m, n, k: (1, 4))
    monkeypatch.setattr(T, "_PSC_MIN_M", 1)
    xq, xs = T._empty_mxfp8(m, k, "cpu")
    assert xq.shape == (m, k) and xq.is_contiguous()
    assert xs.shape == (T.scale_rows(m), k // 32)
    y = T.gemm_mxfp8(xq, xs, torch.empty(n, k, dtype=_FP8), None, None)
    pad = T.psc_rows(m)
    assert seen["xq"].shape == (pad, k) and seen["xq"].data_ptr() == xq.data_ptr()
    assert seen["xs"].numel() >= pad * k // 32  # the w4 scales cover pad rows
    assert seen["out"].shape == (pad, n)
    assert y.shape == (m, n) and y.is_contiguous()
    assert torch.equal(y[:, 0], torch.arange(m).to(y.dtype))


def _holds_psc_rows(t: torch.Tensor) -> bool:
    m, k = t.shape
    return t.untyped_storage().nbytes() >= T.psc_rows(m) * k * t.element_size()


@pytest.mark.parametrize("m", [1, 33, 3001])
def test_the_mxfp8_producers_allocate_psc_rows(monkeypatch, m):
    """mx8_quant and the fused norms write their e4m3 rows into buffers the
    8-wave GEMM can read as psc_rows(m) rows without a copy."""
    h = 6144
    k = SimpleNamespace(
        NORM_INPUT_MX8=1,
        NORM_FOLD_MX8=2,
        NORM_POST_BF16_MX8=3,
        mx8_quant=lambda *a: None,
        norm_mx=lambda *a: None,
    )
    monkeypatch.setattr(T, "_K", k)
    monkeypatch.setattr(T, "_psc_row", lambda m, n, k: (1, 4))
    # the routed-row hand-off reads aiter's padded M; keep it out of these buckets
    monkeypatch.setattr(T, "route_bucket", lambda m: False)
    monkeypatch.setattr(T, "_routed_input", lambda x, m, h: (False, x))
    x = torch.zeros(m, h, dtype=torch.bfloat16)
    w = torch.zeros(h, dtype=torch.bfloat16)
    xq, _ = T.quant_mxfp8(x, 9856)
    assert xq.shape == (m, h) and _holds_psc_rows(xq)
    for shared in (None, x):
        _, xq, _ = T._norm_mxfp8(x, shared, x, w, 1e-6, 9856)
        assert xq.shape == (m, h) and _holds_psc_rows(xq)
    q8 = T._norm_moe_input(x, x, w, 1e-6, 6144)[2]
    assert q8.shape == (m, h) and _holds_psc_rows(q8)


def test_a_psc_activation_without_padded_storage_is_copied_padded():
    x = torch.arange(33 * 8, dtype=torch.float32).view(33, 8)
    padded = T._psc_rows_view(x)
    assert padded.shape == (64, 8) and padded.data_ptr() != x.data_ptr()
    assert torch.equal(padded[:33], x)
    kept = T._empty_rows(33, 8, torch.float32, "cpu")
    assert T._psc_rows_view(kept).data_ptr() == kept.data_ptr()
    assert T._psc_rows_view(x[:32]).data_ptr() == x.data_ptr()  # m % 32 == 0


@pytest.fixture(scope="module")
def model():
    return gpu_stack_import("atom.models.minimax_m3.model")


def test_a_moe_layer_defers_its_fold_only_to_a_fused_next_layer(model):
    """dense, MoE, MoE (generic), MoE, MoE (the stage's last layer)."""
    fused = [True, True, False, True, True]
    layers = []
    for moe, ok in zip([False, True, True, True, True], fused):
        layer = SimpleNamespace(is_moe_layer=moe, tp1=False, tp1_defer=False)
        layer.enable_tp1 = lambda prefix, layer=layer, ok=ok: setattr(layer, "tp1", ok)
        layers.append(layer)
    stage = SimpleNamespace(start_layer=0, end_layer=5, layers=layers)
    model.MiniMaxM3Model._enable_tp1(stage, "model.layers")
    assert [layer.tp1 for layer in layers] == fused
    assert [layer.tp1_defer for layer in layers] == [False, False, False, True, False]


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


def _fake_ops(monkeypatch, seen):
    def rec(name, out):
        def op(*args):
            seen.append((name, args))
            return out(*args)

        monkeypatch.setattr(T, name, op)

    rec("linear_bf16", lambda x, w, *_: x.new_full((x.shape[0], w.shape[0]), 1.0))
    rec("linear_q", lambda xq, xs, w, *_: xq.new_full((xq.shape[0], w.shape[0]), 1.0))
    rec("norm_mxfp8", lambda x, s, res, w, eps, n: (res + 1, res, res))
    rec("norm_moe_input", lambda x, res, w, eps, n: (x, res + 2, x, x, x, x))
    rec("moe_ffn", lambda x, q8, s8, q4, s4, logits, name: (x + 3, x + 4))
    rec("mlp", lambda q8, s8, name: q8 + 5)
    rec("materialize", lambda r, s: r * 2 + s)


def _moe_layer(defer: bool):
    """A MoE layer of hidden 8 and 4 q columns, as `_forward_tp1` reads it."""

    def linear(n, k):
        weight = SimpleNamespace(shape=(n, k))
        return SimpleNamespace(weight=weight, weight_scale=None, weight_scale_w4=None)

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
        block_sparse_moe=SimpleNamespace(
            gate=lambda x: x,
            shared_experts=SimpleNamespace(gate_up_proj=linear(16, 8)),
        ),
        tp1_defer=defer,
        tp1_ffn_name="model.layers.1.tp1_ffn",
    )


@pytest.mark.parametrize("defer", [True, False])
def test_a_moe_layer_hands_on_its_pair_or_folds_it(model, monkeypatch, defer):
    seen = []
    _fake_ops(monkeypatch, seen)
    layer = _moe_layer(defer)
    pair = (torch.zeros(3, 8), torch.ones(3, 8))
    out, residual = model.MiniMaxM3DecoderLayer._forward_tp1(
        layer, None, pair, torch.zeros(3, 8), False
    )
    # the previous MoE layer's pair reaches the input norm unfolded
    name, args = seen[0]
    assert name == "norm_mxfp8" and args[0] is pair[0] and args[1] is pair[1]
    assert [n for n, _ in seen] == [
        "norm_mxfp8",
        "linear_q",
        "linear_bf16",
        "norm_moe_input",
        "moe_ffn",
    ] + ([] if defer else ["materialize"])
    # o_proj gives 1s, the MoE (1 + 3, 1 + 4): the pair, or 4 * 2 + 5 folded
    if defer:
        assert [float(t[0, 0]) for t in out] == [4.0, 5.0]
    else:
        assert torch.equal(out, torch.full((3, 8), 13.0))
    assert torch.equal(residual, torch.full((3, 8), 3.0))
    # each norm writes its scales in the layout of the GEMM it feeds (its N)
    args_of = dict(seen)
    assert args_of["norm_mxfp8"][5] == 12  # qkv_proj
    assert args_of["norm_moe_input"][4] == 16  # the shared expert's gate_up


def test_a_dense_layer_quantizes_for_its_qkv_then_its_gate_up(model, monkeypatch):
    seen = []
    _fake_ops(monkeypatch, seen)
    layer = _moe_layer(False)
    layer.is_moe_layer = False
    layer.mlp = SimpleNamespace(
        gate_up_proj=SimpleNamespace(weight=SimpleNamespace(shape=(24, 8)))
    )
    out, residual = model.MiniMaxM3DecoderLayer._forward_tp1(
        layer, None, torch.zeros(3, 8), torch.zeros(3, 8), False
    )
    assert [n for n, _ in seen] == [
        "norm_mxfp8",
        "linear_q",
        "linear_bf16",
        "norm_mxfp8",
        "mlp",
    ]
    norms = [args for name, args in seen if name == "norm_mxfp8"]
    # the input norm feeds qkv_proj (N 12), the post norm the dense gate_up (N 24)
    assert [args[5] for args in norms] == [12, 24]
    assert norms[1][1] is None  # no shared expert's output to add
    # residual 0 -> 1 -> 2 through the two norms; the MLP gets q8 1, gives 1 + 5
    assert torch.equal(residual, torch.full((3, 8), 2.0))
    assert torch.equal(out, torch.full((3, 8), 6.0))


def test_dspark_taps_fold_a_deferred_pair(model, monkeypatch):
    monkeypatch.setattr(T, "materialize", lambda r, s: r * 2 + s)
    monkeypatch.setattr(model, "get_tensor_model_parallel_world_size", lambda: 1)
    r, s, res = torch.ones(2, 4), torch.full((2, 4), 3.0), torch.full((2, 4), 10.0)
    dense = SimpleNamespace(is_moe_layer=False)  # no TP MegaMoE block before it
    tap = model.MiniMaxM3DecoderLayer.aux_hidden_state(dense, ((r, s), res))
    assert torch.equal(tap, torch.full((2, 4), 15.0))


# ---------------------------------------------------------------------------
# GPU: each op against the generic path it replaces
# ---------------------------------------------------------------------------


def _gfx950_with_ops() -> bool:
    if not torch.cuda.is_available():
        return False
    from aiter.jit.utils.chip_info import get_gfx

    return get_gfx() == "gfx950" and T.kernels_available()


gpu = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="needs a gfx950 GPU and the ops"
)
_MS = (1, 1000, 3001, 8192)


@pytest.fixture
def dev():
    if not _gfx950_with_ops():
        pytest.skip("needs a gfx950 GPU and the m3 TP1 ops")
    return "cuda"


def _acts(m, h, seed, dev, scale=1.0):
    g = torch.Generator(device=dev).manual_seed(seed)
    x = torch.randn(m, h, device=dev, generator=g) * scale
    x[:, ::97] *= 400.0  # massive-activation columns
    return x.to(torch.bfloat16)


def _bytes_equal(a, b) -> bool:
    return torch.equal(
        a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8)
    )


def _generic_norm(h, residual):
    from atom.model_ops.layernorm import GemmaRMSNorm

    norm = GemmaRMSNorm(h.shape[1], eps=1e-6)
    norm = norm.to(device=h.device, dtype=torch.bfloat16)
    with torch.no_grad():
        norm.weight.copy_(torch.randn(h.shape[1], device=h.device) * 0.1)
    return norm, norm(h, residual)


def _row_scales(xs, m, k, n_out) -> torch.Tensor:
    """Rows < m of e8m0 bytes in the layout `psc_layout` names for an [m, k]
    input of an n_out-row weight, row-major (the 256-row padding is unset)."""
    if not T.psc_layout(m, n_out, k):
        return xs[:m]
    return xs.view(-1)[_w4_index(m, k).to(xs.device)]


def _scales_equal(xs, ref, m, n_out) -> bool:
    """``xs`` as `_row_scales` reads it == `quantize_fp8`'s row-major ``ref``."""
    return _bytes_equal(_row_scales(xs, m, ref.shape[1] * 32, n_out), ref)


@gpu
@pytest.mark.parametrize("m", _MS + (8191, 16384))
def test_norms_equal_add_rmsnorm_then_quantize_fp8(dev, m):
    from atom.model_ops.blockscale import quantize_fp8

    h = 6144
    x, s, res = (_acts(m, h, seed, dev) for seed in (0, 1, 2))
    for shared in (None, s):
        hin = x if shared is None else x * 2 + shared
        norm, (normed, res_out) = _generic_norm(hin, res)
        q, qs = quantize_fp8(normed)
        for n_out in (9856, 24576):  # qkv, a dense gate_up
            got = T.norm_mxfp8(x, shared, res, norm.weight, 1e-6, n_out)
            assert _bytes_equal(got[0], res_out) and _bytes_equal(got[1], q)
            assert _scales_equal(got[2], qs, m, n_out)
    normed, res_out, q8, s8, q4, s4 = T.norm_moe_input(x, res, norm.weight, 1e-6, 6144)
    norm_ref, res_ref = norm(x, res)
    q, qs = quantize_fp8(norm_ref)
    assert _bytes_equal(normed, norm_ref) and _bytes_equal(res_out, res_ref)
    assert _bytes_equal(q8, q) and _scales_equal(s8, qs, m, 6144)
    if T.route_bucket(m):  # the routed experts' MXFP4 input, as aiter quantizes it
        from aiter import dtypes
        from aiter.ops.quant import per_1x32_f4_quant

        q4_ref, s4_ref = per_1x32_f4_quant(
            norm_ref, quant_dtype=dtypes.fp4x2, shuffle=False
        )
        assert _bytes_equal(q4, q4_ref) and _bytes_equal(s4, s4_ref)
    assert _bytes_equal(T.materialize(x, s), x * 2 + s)


_NORM_SETS = (
    "INPUT_MX8",
    "FOLD_MX8",
    "RED4_FOLD_MX8",
    "POST_BF16_MX8",
    "POST_BF16_MX8_MX4",
    "FOLD_H",
    "RED4_FOLD_H",
)


def _w4_scales(scales: torch.Tensor) -> torch.Tensor:
    """Row-major e8m0 bytes in aiter's ``shuffle_scale`` (w4) layout over rows
    padded to 256, the pad reading the neutral exponent 127."""
    from aiter.ops.shuffle import shuffle_scale

    w4 = shuffle_scale(scales.view(torch.uint8).view(torch.float8_e8m0fnu))
    return w4.view(torch.uint8).view(-1)


@gpu
@pytest.mark.parametrize("m", (1, 1000, 8192))
@pytest.mark.parametrize(
    "name,w4",
    [(n, False) for n in _NORM_SETS] + [(n, True) for n in _NORM_SETS if "MX8" in n],
)
def test_triton_norm_flag_sets_equal_the_generic_chain(dev, name, m, w4):
    """Every NORM_* set of the Triton norm_mx (RED4, MX4 and the w4 scales are
    the MoE stack's) against torch's route sum and fold, the generic GemmaRMSNorm,
    quantize_fp8, aiter's per_1x32 MXFP4 quant and ``shuffle_scale``."""
    from aiter import dtypes
    from aiter.ops.quant import per_1x32_f4_quant

    from atom.model_ops.blockscale import quantize_fp8
    from atom.model_ops.minimax_m3 import tp1_triton as K

    flags = getattr(K, "NORM_" + name)
    red4, hout = "RED4" in name, name.endswith("_H")
    h = 6144
    x = _acts(4 * m, h, 0, dev, 0.25).view(m, 4, h) if red4 else _acts(m, h, 0, dev)
    s, res = _acts(m, h, 1, dev), _acts(m, h, 2, dev)
    hin = sum(x[:, k].float() for k in range(4)).to(torch.bfloat16) if red4 else x
    if "FOLD" in name:
        hin = hin * 2 + s
    out = torch.empty_like(res)
    if hout:
        K.norm_mx(
            flags,
            x,
            s,
            None,
            None,
            None,
            out,
            None,
            None,
            None,
            None,
            1e-6,
            m,
            h,
            False,
        )
        assert _bytes_equal(out, hin)
        return
    norm, (normed, res_ref) = _generic_norm(hin, res)
    q_ref, qs_ref = quantize_fp8(normed)
    res_out, q8 = torch.empty_like(res), torch.empty(m, h, dtype=_FP8, device=dev)
    s8 = torch.full(
        ((m + 255) // 256 * 256 if w4 else m, h // 32),
        127,
        dtype=torch.uint8,
        device=dev,
    )
    q4 = torch.empty(m, h // 2, dtype=torch.uint8, device=dev)
    s4 = torch.empty(m, h // 32, dtype=torch.uint8, device=dev)
    mx4 = name.endswith("MX4")
    K.norm_mx(
        flags,
        x,
        s if "FOLD" in name else None,
        res,
        norm.weight,
        res_out,
        out if "BF16" in name else None,
        q8,
        s8,
        q4 if mx4 else None,
        s4 if mx4 else None,
        norm.variance_epsilon,
        m,
        h,
        w4,
    )
    assert _bytes_equal(res_out, res_ref) and _bytes_equal(q8, q_ref)
    assert _bytes_equal(s8.view(-1), _w4_scales(qs_ref) if w4 else qs_ref.view(-1))
    if "BF16" in name:
        assert _bytes_equal(out, normed)
    if mx4:
        q4_ref, s4_ref = per_1x32_f4_quant(
            normed, quant_dtype=dtypes.fp4x2, shuffle=False
        )
        assert _bytes_equal(q4, q4_ref) and _bytes_equal(s4, s4_ref)


@gpu
@pytest.mark.parametrize("m", (1, 1000, 8192))
def test_triton_mx8_quant_w4_equals_quantize_fp8_shuffled(dev, m):
    from atom.model_ops.blockscale import quantize_fp8
    from atom.model_ops.minimax_m3 import tp1_triton as K

    k = 8192
    x = _acts(m, k, 3, dev)
    q_ref, qs_ref = quantize_fp8(x)
    q = torch.empty(m, k, dtype=_FP8, device=dev)
    s = torch.full(
        ((m + 255) // 256 * 256, k // 32), 127, dtype=torch.uint8, device=dev
    )
    K.mx8_quant(x, q, s, True)
    assert _bytes_equal(q, q_ref) and _bytes_equal(s.view(-1), _w4_scales(qs_ref))


def _mxfp8_weight(n, k, seed, dev):
    """A preshuffled MXFP8 1x32 weight as LinearBase holds it: (weight, the
    GEMM's weight scale, its shuffle_scale_w4 copy)."""
    from aiter.ops.shuffle import (
        shuffle_mxfp8_bpreshuffle_scale,
        shuffle_scale,
        shuffle_weight,
    )

    g = torch.Generator(device=dev).manual_seed(seed)
    w = (torch.randn(n, k, device=dev, generator=g) * 0.5).to(_FP8)
    codes = torch.randint(118, 125, (n, k // 32), device=dev, generator=g)
    ws = codes.to(torch.uint8).view(torch.float8_e8m0fnu)
    return (
        shuffle_weight(w, layout=(16, 16)),
        shuffle_mxfp8_bpreshuffle_scale(ws),
        shuffle_scale(ws).view(-1),
    )


# qkv, o_proj, shared gate_up, shared down, dense gate_up, dense down
_LINEARS = [(9856, 6144), (6144, 8192), (6144, 6144), (6144, 3072), (24576, 6144)]


@gpu
def test_the_qkv_gemm_takes_the_preshuffled_path():
    """On aiter's MiniMax-M3 table qkv's rows from 1024 are the unsplit 8-wave
    kernel and o_proj's never are, so the tests below run the preshuffled GEMM;
    a table that stops giving it fails here rather than passing row-major."""
    for m in (1024, 3001, 8192, 16384):
        assert T.psc_layout(m, 9856, 6144), m
        assert not T.psc_layout(m, 6144, 8192), m


@gpu
@pytest.mark.parametrize("n,k", _LINEARS + [(6144, 12288)])
def test_linears_equal_native_quant_linear(dev, n, k):
    """Row-major scales and, where aiter's row is the 8-wave kernel, preshuffled
    ones (ragged M included): the generic linear's bytes."""
    from atom.model_ops.blockscale import native_quant_linear

    w, ws, ws_w4 = _mxfp8_weight(n, k, n + k, dev)
    for m in (1000, 1024, 3001, 8191, 8192, 16384):
        x = _acts(m, k, m, dev)
        want = native_quant_linear(
            x, w, ws, weight_group_rows=1, weight_preshuffled=True
        )
        assert _bytes_equal(T.linear_bf16(x, w, ws, ws_w4), want), m
        xq, xs = T.quant_mxfp8(x, n)
        assert _bytes_equal(T.linear_q(xq, xs, w, ws, ws_w4), want), m


@gpu
def test_a_path_linear_keeps_w4_weight_scales_of_its_row_major_ones(dev, monkeypatch):
    """`LinearBase.process_weights_after_loading` on a native MXFP8 1x32 weight
    the path asked w4 scales of (`want_w4_scales`): `weight_scale_w4` is
    `shuffle_scale` of the loaded row-major scales, taken before they are
    shuffled in place for the group32 GEMM."""
    from aiter import dtypes
    from aiter.ops.shuffle import shuffle_mxfp8_bpreshuffle_scale, shuffle_scale
    from torch import nn

    import atom.model_ops.linear as linear_mod

    n, k = 256, 512
    g = torch.Generator(device=dev).manual_seed(0)
    codes = torch.randint(100, 140, (n, k // 32), device=dev, generator=g)
    scale = codes.to(torch.uint8).view(torch.float8_e8m0fnu)
    buffers = {}
    layer = SimpleNamespace(
        weight=nn.Parameter(
            torch.zeros(n, k, dtype=_FP8, device=dev), requires_grad=False
        ),
        weight_scale=nn.Parameter(scale.clone(), requires_grad=False),
        native_a8_group_rows=1,
        runs_bf16=False,
        quant_type=None,
        params_dtype=dtypes.fp8,
        needs_preshuffled_weight=True,
        register_buffer=lambda name, t, persistent=True: buffers.update({name: t}),
    )
    T.want_w4_scales(layer)
    # The weight's own shuffle is not what is under test.
    monkeypatch.setattr(linear_mod, "shuffle_weights", lambda *a, **k: None)
    linear_mod.LinearBase.process_weights_after_loading(layer)
    assert torch.equal(
        buffers["weight_scale_w4"].view(torch.uint8),
        shuffle_scale(scale).view(-1).view(torch.uint8),
    )
    assert torch.equal(
        layer.weight_scale.data.view(torch.uint8),
        shuffle_mxfp8_bpreshuffle_scale(scale).view(torch.uint8),
    )


@gpu
@pytest.mark.parametrize("inter", [3072, 12288])
@pytest.mark.parametrize("m", (37, 1000, 3001, 8192))
def test_mlp_equals_the_generic_mlp(dev, inter, m):
    from atom.model_ops.blockscale import native_quant_linear, quantize_fp8
    from atom.model_ops.swiglu_oai import swiglu_oai_split

    h = 6144

    def lin(n, k, seed):
        weight, weight_scale, weight_scale_w4 = _mxfp8_weight(n, k, seed, dev)
        return SimpleNamespace(
            weight=weight, weight_scale=weight_scale, weight_scale_w4=weight_scale_w4
        )

    gu, dn = lin(2 * inter, h, inter), lin(h, inter, inter + 1)
    mlp = SimpleNamespace(
        gate_up_proj=gu,
        down_proj=dn,
        swiglu_alpha=1.702,
        swiglu_beta=1.0,
        swiglu_limit=7.0,
    )
    x = _acts(m, h, 3, dev)

    def linear(t, lin):
        return native_quant_linear(
            t,
            lin.weight,
            lin.weight_scale,
            weight_group_rows=1,
            weight_preshuffled=True,
        )

    act = swiglu_oai_split(linear(x, gu), alpha=1.702, beta=1.0, limit=7.0)
    want = linear(act, dn)
    q8, s8 = T.quant_mxfp8(x, 2 * inter)
    assert _bytes_equal(T.mlp_forward(mlp, q8, s8), want)
    if m >= 1024:  # the SwiGLU's w4 scales, as the down GEMM reads them
        from atom.model_ops.minimax_m3.tp1_swiglu import swiglu_oai_mxfp8_w4

        y, s = swiglu_oai_mxfp8_w4(linear(x, gu), 1.702, 1.0, 7.0)
        q, qs = quantize_fp8(act)
        assert _bytes_equal(y, q)
        rows = _w4_index(m, inter).view(-1).to(dev)
        assert _bytes_equal(s.view(-1)[rows], qs.view(torch.uint8).view(-1))


@pytest.fixture(scope="module")
def moe_layer():
    """A MiniMax-M3.1 MoE layer's MXFP4 experts (128 x 6144 x 3072) as
    Mxfp4MoEMethod holds them on gfx950, its raw w2, and the method's flags."""
    if not _gfx950_with_ops():
        pytest.skip("needs a gfx950 GPU and the m3 TP1 ops")
    from aiter import ActivationType, QuantType, dtypes
    from aiter.ops.quant import per_1x32_f4_quant
    from aiter.ops.shuffle import moe_shuffle_scale, moe_shuffle_weight

    from atom.model_ops.moe import Mxfp4MoEMethod

    e, h, inter, dev = 128, 6144, 3072, "cuda"
    g = torch.Generator(device=dev).manual_seed(0)

    def quant(rows, cols):
        q = torch.empty(e, rows, cols // 2, dtype=torch.uint8, device=dev)
        s = torch.empty(e, rows, cols // 32, dtype=torch.uint8, device=dev)
        for i in range(e):
            w = torch.randn(rows, cols, generator=g, device=dev) * 0.02
            qi, si = per_1x32_f4_quant(
                w.to(torch.bfloat16), quant_dtype=dtypes.fp4x2, shuffle=False
            )
            q[i], s[i] = qi.view(torch.uint8), si.view(torch.uint8)
        return q, s

    (w13_q, w13_s), (w2_q, w2_s) = quant(2 * inter, h), quant(h, inter)

    def shuffle(q, s, gate_up):
        w = moe_shuffle_weight(
            q.view(dtypes.fp4x2), experts_cnt=e, is_guinterleave=False, gate_up=gate_up
        )
        scale = moe_shuffle_scale(
            s.view(-1, s.shape[-1]), e, is_guinterleave=False, gate_up=gate_up
        )
        return w, scale

    w13, s13 = shuffle(w13_q, w13_s, True)
    w2, s2 = shuffle(w2_q, w2_s, False)
    layer = SimpleNamespace(
        w13_weight=w13,
        w2_weight=w2,
        w13_weight_scale=s13,
        w2_weight_scale=s2,
        w13_input_scale=None,
        w2_input_scale=None,
        w13_bias=None,
        w2_bias=None,
        expert_mask=None,
        activation=ActivationType.Swiglu,
        swiglu_limit=7.0,
        apply_router_weight_on_input=False,
    )
    method = SimpleNamespace(
        quant_type=QuantType.per_1x32,
        is_guinterleave=False,
        fused_experts=None,
        use_triton=False,
        fp8_activations=False,
    )
    for name in ("fused_moe_extra_args", "activation_dtype"):
        fn = getattr(Mxfp4MoEMethod, name)
        setattr(method, name, functools.partial(fn, method))
    return SimpleNamespace(layer=layer, method=method, w2_raw=(w2_q, w2_s))


@pytest.mark.parametrize("m", [3001, 8192, 20000])
def test_aiter_takes_mxfp4_activations_in_route_buckets_but_not_interleaved(
    moe_layer, m
):
    """Where `apply_route_rows` hands aiter the post norm's MXFP4 codes: aiter's
    own activation dtype for the layer, MXFP4 for the separated gate / up M3.1
    ships, FP8 for an interleaved one (``ATOM_MOE_GU_ITLV``) on gfx950."""
    import copy

    from aiter import dtypes

    from atom.model_ops.moe import Mxfp4MoEMethod

    method = moe_layer.method
    interleaved = copy.copy(method)
    interleaved.is_guinterleave = True
    assert method.activation_dtype(moe_layer.layer, m) == dtypes.fp4x2
    assert (
        Mxfp4MoEMethod.activation_dtype(interleaved, moe_layer.layer, m) == dtypes.fp8
    )


def _routing(m, seed, two_hot):
    g = torch.Generator(device="cuda").manual_seed(seed)
    ids = torch.rand(m, 128, generator=g, device="cuda").topk(4).indices.int()
    weights = torch.rand(m, 4, generator=g, device="cuda").softmax(-1)
    if two_hot:  # any order of a bf16 atomic sum of two values agrees
        weights[:, 2:] = 0
    return weights, ids


def _routes(moe_layer, x, weights, ids, prequant):
    from aiter import dtypes
    from aiter.ops.quant import per_1x32_f4_quant

    from atom.model_ops.moe import Mxfp4MoEMethod

    m, h = x.shape
    q4 = s4 = None
    if prequant:
        q4, s4 = per_1x32_f4_quant(x, quant_dtype=dtypes.fp4x2, shuffle=False)
        s4 = s4.view(torch.float8_e8m0fnu)
    routes = torch.full((m, 4, h), float("nan"), dtype=torch.bfloat16, device="cuda")
    ntok = torch.tensor([m], dtype=torch.int32, device="cuda")
    used = Mxfp4MoEMethod.apply_route_rows(
        moe_layer.method, moe_layer.layer, x, q4, s4, weights, ids, ntok, routes, True
    )
    return used, routes


@gpu
@pytest.mark.parametrize("m", (1000, 3001, 5000, 8192, 16384, 20000))
def test_moe_route_rows_fold_to_the_generic_moe_output(dev, moe_layer, m, monkeypatch):
    """Route rows (the reduce GEMM2 in aiter's 4096+ buckets, its 128x128 tile in
    the 32768 one) or the summed
    output, with and without the post norm's MXFP4 input: folded with a shared
    output they give the generic MoE's ``routed * 2 + shared``."""
    from aiter import ActivationType, QuantType
    from aiter.fused_moe import fused_moe, get_padded_M
    from aiter.ops.flydsl.moe_common import GateMode

    monkeypatch.setattr(T, "_ROUTE_MODE", {})
    lay = moe_layer.layer
    for seed in (0, 1):
        x, shared = _acts(m, 6144, seed, dev, 0.25), _acts(m, 6144, seed + 9, dev)
        two_hot = get_padded_M(m) < 4096
        weights, ids = _routing(m, seed, two_hot=two_hot)
        want = fused_moe(
            x,
            lay.w13_weight,
            lay.w2_weight,
            weights,
            ids,
            expert_mask=None,
            activation=ActivationType.Swiglu,
            quant_type=QuantType.per_1x32,
            w1_scale=lay.w13_weight_scale,
            w2_scale=lay.w2_weight_scale,
            num_local_tokens=torch.tensor([m], dtype=torch.int32, device=dev),
            gate_mode=GateMode.SEPARATED.value,
            swiglu_limit=7.0,
        )
        for prequant in (False, True):
            used, routes = _routes(moe_layer, x, weights, ids, prequant)
            # Four-hot routing compares bytes only on the reduce GEMM2's route
            # rows; its atomic-sum fallback adds them in any order.
            assert used or two_hot, (
                f"no route rows at m={m}: aiter has no MiniMax-M3.1 reduce row for "
                "this bucket (ROCm/aiter#9060)"
            )
            T._ROUTE_MODE[get_padded_M(m)] = used
            assert _bytes_equal(T.materialize(routes, shared), want * 2 + shared)
            if used:
                assert not torch.isnan(routes.float()).any()


@gpu
def test_the_ops_compile_to_the_eager_bytes(dev):
    """The fake impls under torch.compile (dynamic rows): the traced chain gives
    the eager bytes."""
    h = 6144
    norm, _ = _generic_norm(_acts(8, h, 0, dev), _acts(8, h, 1, dev))
    w, ws, ws_w4 = _mxfp8_weight(9856, h, 7, dev)

    def chain(x, shared, res):
        res, xq, xs = T.norm_mxfp8(x, shared, res, norm.weight, 1e-6, 9856)
        y = T.linear_q(xq, xs, w, ws, ws_w4)[:, :h]
        normed, res, q8, s8, _, _ = T.norm_moe_input(y, res, norm.weight, 1e-6, 6144)
        return T.materialize(normed, res), q8, s8

    compiled = torch.compile(chain, dynamic=True, fullgraph=True)
    for m in (1000, 3001, 8192):
        args = [_acts(m, h, seed, dev) for seed in (4, 5, 6)]
        (out_c, q_c, s_c), (out_e, q_e, s_e) = compiled(*args), chain(*args)
        assert _bytes_equal(out_c, out_e) and _bytes_equal(q_c, q_e)
        assert _bytes_equal(*(_row_scales(s, m, h, 6144) for s in (s_c, s_e)))
