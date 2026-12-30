# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""CPU coverage for the Muse qkvg FlyDSL preshuffle path: weight preshuffle
layout call, the public gemm_a8w8_bpreshuffle call (no preset entry), the
project op's FlyDSL/Triton routing, and operand validation of the GEMM wrapper."""

import inspect
import sys
import types
from types import SimpleNamespace

import pytest
import torch
from aiter_stub import atom_without_aiter

N, K = 4608, 8192


@pytest.fixture(scope="module")
def stack():
    with atom_without_aiter() as load:
        yield {
            "muse_qkvg_flydsl": load("atom.models.muse_spark.qkvg_flydsl"),
            "muse_qkvg": load("atom.models.muse_spark.qkvg"),
            "muse_fixed_fp8": load("atom.models.muse_spark.fixed_fp8"),
            "muse_spark": load("atom.models.muse_spark.model"),
        }


def _install_fake_aiter(monkeypatch, ops):
    fake_pkg = types.ModuleType("aiter.ops")
    fake_pkg.__path__ = []
    fake_aiter = types.ModuleType("aiter")
    fake_aiter.__path__ = []
    fake_aiter.ops = fake_pkg
    monkeypatch.setitem(sys.modules, "aiter", fake_aiter)
    monkeypatch.setitem(sys.modules, "aiter.ops", fake_pkg)
    for name, module in ops.items():
        setattr(fake_pkg, name, module)
        if isinstance(module, types.ModuleType):
            module.__path__ = []
            monkeypatch.setitem(sys.modules, f"aiter.ops.{name}", module)
    return fake_pkg


def test_preshuffle_weight_validates_and_uses_layout(stack, monkeypatch):
    mod = stack["muse_qkvg_flydsl"]
    for bad in (
        torch.empty((16, 32), dtype=torch.bfloat16),
        torch.empty((17, 32), dtype=torch.float8_e4m3fn),
        torch.empty((16, 30), dtype=torch.float8_e4m3fn),
    ):
        with pytest.raises(ValueError):
            mod.preshuffle_qkvg_weight(bad)

    calls = []

    class _Shuffled:
        def contiguous(self):
            return "shuffled"

    def fake_shuffle(weight, layout=None):
        calls.append((tuple(weight.shape), layout))
        return _Shuffled()

    shuffle_mod = types.ModuleType("shuffle")
    shuffle_mod.shuffle_weight = fake_shuffle
    _install_fake_aiter(monkeypatch, {"shuffle": shuffle_mod})

    weight = torch.empty((16, 32), dtype=torch.float8_e4m3fn)
    assert mod.preshuffle_qkvg_weight(weight) == "shuffled"
    assert calls == [((16, 32), (16, 16))]


def test_flydsl_qkvg_gemm_validates_and_calls_public_gemm(stack, monkeypatch):
    mod = stack["muse_qkvg_flydsl"]
    monkeypatch.setattr(mod, "flydsl_scope_active", lambda: True)
    n, k, m = 64, 512, 40
    x = torch.empty((m, k), dtype=torch.float8_e4m3fn)
    w_shuffled = torch.empty((n, k), dtype=torch.float8_e4m3fn)
    x_scale = torch.empty((m, 1), dtype=torch.float32)
    w_scale = torch.empty((n, 1), dtype=torch.float32)

    seen = {}

    def fake_public(x_, wq_, x_scale_, w_scale_, bias=None, dtype=None):
        seen.update(
            x=x_,
            wq=wq_,
            x_scale=x_scale_,
            w_scale=w_scale_,
            bias=bias,
            dtype=dtype,
        )
        return torch.empty((x_.shape[0], wq_.shape[0]), dtype=dtype)

    def forbidden_preset(*args, **kwargs):
        raise AssertionError("qkvg must not call gemm_a8w8_bpreshuffle_flydsl_preset")

    gemm_mod = types.ModuleType("gemm_op_a8w8")
    gemm_mod.gemm_a8w8_bpreshuffle = fake_public
    gemm_mod.gemm_a8w8_bpreshuffle_flydsl_preset = forbidden_preset
    _install_fake_aiter(monkeypatch, {"gemm_op_a8w8": gemm_mod})

    out = mod.flydsl_qkvg_gemm(x, w_shuffled, x_scale, w_scale)
    assert out.shape == (m, n) and out.dtype == torch.bfloat16
    assert seen["bias"] is None and seen["dtype"] is torch.bfloat16
    assert seen["x"].is_contiguous() and seen["wq"].is_contiguous()
    assert seen["x_scale"].dim() == 1 and seen["x_scale"].numel() == m
    assert seen["w_scale"].dim() == 1 and seen["w_scale"].numel() == n

    # Ragged-M tail (m=96) takes the same public tuned path.
    out = mod.flydsl_qkvg_gemm(
        torch.empty((96, k), dtype=torch.float8_e4m3fn),
        w_shuffled,
        torch.empty((96, 1), dtype=torch.float32),
        w_scale,
    )
    assert out.shape == (96, n)

    with pytest.raises(ValueError):
        mod.flydsl_qkvg_gemm(x, w_shuffled, x_scale, w_scale, bias=torch.zeros(n))
    with pytest.raises(ValueError):
        mod.flydsl_qkvg_gemm(x, w_shuffled, x_scale, w_scale, dtype=torch.float32)
    with pytest.raises(ValueError):
        mod.flydsl_qkvg_gemm(x, w_shuffled.bfloat16(), x_scale, w_scale)
    with pytest.raises(ValueError):
        mod.flydsl_qkvg_gemm(x, w_shuffled, x_scale.half(), w_scale)
    with pytest.raises(ValueError):
        mod.flydsl_qkvg_gemm(x, w_shuffled, x_scale[:10], w_scale)
    with pytest.raises(ValueError):
        mod.flydsl_qkvg_gemm(x, w_shuffled[:, :256], x_scale, w_scale)
    with pytest.raises(RuntimeError, match="row window"):
        mod.flydsl_qkvg_gemm(
            torch.empty((32, k), dtype=torch.float8_e4m3fn),
            w_shuffled,
            torch.empty((32, 1), dtype=torch.float32),
            w_scale,
        )


def test_flydsl_qkvg_gemm_requires_active_strict_scope(stack, monkeypatch):
    mod = stack["muse_qkvg_flydsl"]
    called = []

    def forbidden_public(*args, **kwargs):
        called.append((args, kwargs))
        raise AssertionError("public gemm must not run without strict scope")

    gemm_mod = types.ModuleType("gemm_op_a8w8")
    gemm_mod.gemm_a8w8_bpreshuffle = forbidden_public
    _install_fake_aiter(monkeypatch, {"gemm_op_a8w8": gemm_mod})
    monkeypatch.setattr(mod, "flydsl_scope_active", lambda: False)

    n, k, m = 64, 512, 40
    with pytest.raises(RuntimeError, match="active strict FlyDSL model scope"):
        mod.flydsl_qkvg_gemm(
            torch.empty((m, k), dtype=torch.float8_e4m3fn),
            torch.empty((n, k), dtype=torch.float8_e4m3fn),
            torch.empty((m, 1), dtype=torch.float32),
            torch.empty((n, 1), dtype=torch.float32),
        )
    assert called == []


@pytest.mark.parametrize("projection", ["bf16", "mixed", "fp8_rows"])
def test_forward_heads_traces_functional_split(stack, monkeypatch, projection):
    """A method split has the same values but loses the cacheable graph target."""
    spark = stack["muse_spark"]
    fixed = stack["muse_fixed_fp8"]
    projected = torch.arange(36, dtype=torch.bfloat16).view(3, 12)

    def attention(q, k, v, positions, *, qkv, q_scale):
        return q, k, v, q_scale

    attention.impl = SimpleNamespace(fused_prologue=True)
    layer = SimpleNamespace(
        q_size=4,
        kv_size=2,
        k1=True,
        use_fused_rope_cache=False,
        attn=attention,
        qkvg_weight=torch.eye(12, dtype=torch.bfloat16),
        qkvg_fp8=None if projection == "bf16" else projected,
        qkvg_channels=None,
        qkvg_fp8_shuffled=None,
    )
    monkeypatch.setattr(spark, "tgemm", SimpleNamespace(mm=lambda x, w, otype: x))
    monkeypatch.setattr(stack["muse_qkvg"], "muse_qkvg_project", lambda x, *args: x)
    monkeypatch.setattr(fixed, "qkvg_rows_gemm", lambda x, w, scales: w)
    inputs = projected
    if projection == "fp8_rows":
        inputs = fixed.Fp8Rows(torch.zeros(3, 16, dtype=torch.uint8), 3, 12)

    def forward(x):
        return spark.MuseSparkAttention.forward_heads(layer, None, x)

    splits = []

    def capture(graph, example_inputs):
        for node in graph.graph.nodes:
            if node.op == "call_function" and node.target is torch.split:
                splits.append(
                    (list(node.args[1]), node.kwargs.get("dim", node.args[-1]))
                )
        return graph.forward

    with torch.device("cpu"):
        actual = torch.compile(forward, backend=capture, fullgraph=True)(inputs)
    assert splits == [([8, 4], -1), ([4, 2, 2], -1)]
    for view, start, end in zip(actual, (0, 4, 6, 8), (4, 6, 8, 12)):
        torch.testing.assert_close(view, projected[:, start:end])
        assert view.data_ptr() == projected[:, start:end].data_ptr()


def _muse_attention_for_load(spark):
    impl = object.__new__(spark.MuseSparkAttention)
    impl.qkv_proj = SimpleNamespace(weight=torch.zeros((8, 8), dtype=torch.bfloat16))
    impl.gate_proj = SimpleNamespace(weight=torch.zeros((8, 8), dtype=torch.bfloat16))
    impl.qkvg_fp8_shuffled = None
    return impl


def test_process_weights_after_loading_strict_scope_builds_shuffled_buffer(
    stack, monkeypatch
):
    spark = stack["muse_spark"]
    fixed = stack["muse_fixed_fp8"]
    fly = stack["muse_qkvg_flydsl"]
    impl = _muse_attention_for_load(spark)
    codes = torch.empty((16, 8), dtype=torch.float8_e4m3fn)
    scales = torch.empty((16, 1), dtype=torch.float32)
    monkeypatch.setattr(fixed, "encode_rows", lambda w: (codes, scales))
    monkeypatch.setattr(spark, "get_gfx_runtime", lambda: "gfx950")
    marker = torch.empty((8, 8))
    seen = []
    monkeypatch.setattr(fly, "_flydsl_available", lambda n, k: (True, "stub"))
    monkeypatch.setattr(fly, "flydsl_scope_active", lambda: True)
    monkeypatch.setattr(
        fly, "preshuffle_qkvg_weight", lambda w: (seen.append(w), marker)[1]
    )
    monkeypatch.setattr(fly, "_decision_logged_key", None)

    impl.process_weights_after_loading()

    assert impl.qkvg_fp8 is codes and impl.qkvg_channels is scales
    assert impl.qkvg_fp8_shuffled is marker
    assert seen == [codes]
    assert (
        'register_buffer("qkvg_fp8_shuffled", None, persistent=False)'
        in inspect.getsource(spark.MuseSparkAttention.__init__)
    )


def test_process_weights_after_loading_strict_scope_failure_is_fail_loud(
    stack, monkeypatch
):
    spark = stack["muse_spark"]
    fixed = stack["muse_fixed_fp8"]
    fly = stack["muse_qkvg_flydsl"]
    impl = _muse_attention_for_load(spark)
    codes = torch.empty((16, 8), dtype=torch.float8_e4m3fn)
    scales = torch.empty((16, 1), dtype=torch.float32)
    monkeypatch.setattr(fixed, "encode_rows", lambda w: (codes, scales))
    monkeypatch.setattr(spark, "get_gfx_runtime", lambda: "gfx950")
    monkeypatch.setattr(fly, "_flydsl_available", lambda n, k: (False, "no FlyDSL"))
    monkeypatch.setattr(fly, "flydsl_scope_active", lambda: True)
    monkeypatch.setattr(fly, "_decision_logged_key", None)

    with pytest.raises(RuntimeError, match="strict scope is active"):
        impl.process_weights_after_loading()
    assert impl.qkvg_fp8_shuffled is None


def test_process_weights_after_loading_non_strict_keeps_dev_arm(stack, monkeypatch):
    spark = stack["muse_spark"]
    fixed = stack["muse_fixed_fp8"]
    fly = stack["muse_qkvg_flydsl"]
    impl = _muse_attention_for_load(spark)
    codes = torch.empty((16, 8), dtype=torch.float8_e4m3fn)
    scales = torch.empty((16, 1), dtype=torch.float32)
    monkeypatch.setattr(fixed, "encode_rows", lambda w: (codes, scales))
    monkeypatch.setattr(spark, "get_gfx_runtime", lambda: "gfx950")
    monkeypatch.setattr(
        fly, "_flydsl_available", lambda n, k: (False, "strict scope inactive")
    )
    monkeypatch.setattr(fly, "flydsl_scope_active", lambda: False)
    monkeypatch.setattr(fly, "_decision_logged_key", None)

    impl.process_weights_after_loading()
    assert impl.qkvg_fp8 is codes
    assert impl.qkvg_fp8_shuffled is None


def test_qkvg_project_routes_flydsl_and_falls_back(stack, monkeypatch):
    qkvg = stack["muse_qkvg"]
    calls = []
    codes = object()
    scales = object()
    prefill = {"value": False}
    # The real torch_compile_guard custom op returns a Tensor: mocked inner
    # calls must return tensors, not None / object() (which torch cannot cast).
    flydsl_out = torch.full((40, 8), 1.0, dtype=torch.bfloat16)
    triton_out = torch.full((40, 8), 2.0, dtype=torch.bfloat16)
    mm_out = torch.full((40, 8), 3.0, dtype=torch.bfloat16)

    monkeypatch.setattr(qkvg, "encode_rows", lambda x: (codes, scales))
    monkeypatch.setattr(
        qkvg,
        "get_forward_context",
        lambda: SimpleNamespace(context=SimpleNamespace(is_prefill=prefill["value"])),
    )

    def fake_triton(*args, **kwargs):
        calls.append(("triton", args, kwargs))
        return triton_out

    def fake_flydsl(*args, **kwargs):
        calls.append(("flydsl", args, kwargs))
        return flydsl_out

    monkeypatch.setattr(qkvg, "muse_qkvg_gemm", fake_triton)
    monkeypatch.setattr(qkvg, "muse_qkvg_gemm_flydsl", fake_flydsl)
    monkeypatch.setattr(
        qkvg,
        "tgemm",
        SimpleNamespace(mm=lambda *a, **kw: mm_out),
    )

    x = torch.empty((40, 8), dtype=torch.bfloat16)
    weight = torch.empty((8, 8), dtype=torch.bfloat16)
    weight_fp8 = torch.empty((8, 8), dtype=torch.float8_e4m3fn)
    weight_scale = torch.empty((8, 1), dtype=torch.float32)
    weight_shuffled = torch.empty((8, 8), dtype=torch.float8_e4m3fn)

    got = qkvg.muse_qkvg_project(x, weight, weight_fp8, weight_scale, weight_shuffled)
    assert torch.equal(got, flydsl_out)
    assert calls[-1][0] == "flydsl"
    args = calls[-1][1]
    assert args[0] is codes and args[1] is weight_shuffled
    assert args[2] is scales and args[3] is weight_scale

    got = qkvg.muse_qkvg_project(x, weight, weight_fp8, weight_scale)
    assert torch.equal(got, triton_out)
    assert calls[-1][0] == "triton"
    args = calls[-1][1]
    assert args[0] is codes and args[1] is weight_fp8
    assert args[2] is scales and args[3] is weight_scale

    # Prefill bypasses both fp8 paths and keeps the BF16 GEMM.
    prefill["value"] = True
    before = len(calls)
    got = qkvg.muse_qkvg_project(x, weight, weight_fp8, weight_scale, weight_shuffled)
    assert torch.equal(got, mm_out)
    assert len(calls) == before


def test_project_fake_shape_accepts_shuffled_arg(stack):
    fake = stack["muse_qkvg"]._muse_qkvg_project_fake
    x = torch.empty((40, 256), dtype=torch.bfloat16)
    weight = torch.empty((4608, 256), dtype=torch.bfloat16)
    weight_fp8 = torch.empty((4608, 256), dtype=torch.float8_e4m3fn)
    weight_scale = torch.empty((4608, 1), dtype=torch.float32)
    weight_shuffled = torch.empty((4608, 256), dtype=torch.float8_e4m3fn)
    assert fake(x, weight, weight_fp8, weight_scale).shape == (40, 4608)
    assert fake(x, weight, weight_fp8, weight_scale, weight_shuffled).shape == (
        40,
        4608,
    )


def test_decision_defaults_to_flydsl_public_path(stack, monkeypatch):
    mod = stack["muse_qkvg_flydsl"]
    monkeypatch.setattr(mod, "_flydsl_available", lambda n, k: (True, "stub gfx950"))
    monkeypatch.setattr(mod, "_decision_logged_key", None)
    enabled, reason = mod.qkvg_flydsl_decision(N, K)
    assert enabled is True and reason == "stub gfx950"

    # Explicit False is only the development comparison arm.
    enabled, reason = mod.qkvg_flydsl_decision(N, K, enabled=False)
    assert enabled is False and "development comparison arm" in reason


def test_decision_reports_unavailable_reason(stack, monkeypatch):
    mod = stack["muse_qkvg_flydsl"]
    monkeypatch.setattr(
        mod, "_flydsl_available", lambda n, k: (False, "strict scope inactive")
    )
    monkeypatch.setattr(mod, "_decision_logged_key", None)
    enabled, reason = mod.qkvg_flydsl_decision(N, K)
    assert enabled is False and reason == "strict scope inactive"


def _install_fake_aiter_configs(monkeypatch, configs):
    aiter_pkg = types.ModuleType("aiter")
    aiter_pkg.__path__ = []
    jit_pkg = types.ModuleType("aiter.jit")
    jit_pkg.__path__ = []
    core_mod = types.ModuleType("aiter.jit.core")
    core_mod.AITER_CONFIGS = configs
    aiter_pkg.jit = jit_pkg
    jit_pkg.core = core_mod
    for name, module in (
        ("aiter", aiter_pkg),
        ("aiter.jit", jit_pkg),
        ("aiter.jit.core", core_mod),
    ):
        monkeypatch.setitem(sys.modules, name, module)


def test_flydsl_scope_active_reads_aiter_configs_model_key(stack, monkeypatch):
    mod = stack["muse_qkvg_flydsl"]
    _install_fake_aiter_configs(
        monkeypatch, SimpleNamespace(model_key="muse_spark_open")
    )
    assert mod.flydsl_scope_active() is True
    _install_fake_aiter_configs(monkeypatch, SimpleNamespace(model_key=None))
    assert mod.flydsl_scope_active() is False
    _install_fake_aiter_configs(monkeypatch, SimpleNamespace(model_key="  "))
    assert mod.flydsl_scope_active() is False
    _install_fake_aiter_configs(
        monkeypatch, SimpleNamespace(model_key=lambda: "muse_spark_open")
    )
    assert mod.flydsl_scope_active() is True
    monkeypatch.setitem(sys.modules, "aiter", None)
    monkeypatch.setitem(sys.modules, "aiter.jit.core", None)
    assert mod.flydsl_scope_active() is False


def test_default_decision_disabled_without_real_stack(stack, monkeypatch):
    mod = stack["muse_qkvg_flydsl"]
    monkeypatch.setattr(mod, "_decision_logged_key", None)
    enabled, reason = mod.qkvg_flydsl_decision(N, K)
    assert enabled is False
    assert isinstance(reason, str) and reason


def test_flydsl_gemm_fake_shape(stack):
    fake = stack["muse_fixed_fp8"]._muse_qkvg_gemm_flydsl_fake
    x = torch.empty((40, 256), dtype=torch.float8_e4m3fn)
    weight = torch.empty((4608, 256), dtype=torch.float8_e4m3fn)
    x_scale = torch.empty((40, 1), dtype=torch.float32)
    w_scale = torch.empty((4608, 1), dtype=torch.float32)
    out = fake(x, weight, x_scale, w_scale)
    assert out.shape == (40, 4608) and out.dtype == torch.bfloat16


def _parameters(fn):
    return [
        (p.name, p.default, p.annotation)
        for p in inspect.signature(fn).parameters.values()
    ]


def test_fake_signatures_match_guarded_ops(stack):
    """torch_compile_guard infers the op schema from the op and hands gen_fake
    the very same positional/keyword call: parameter names, defaults and
    annotations (incl. the optional shuffled-weight tensor) must agree."""
    qkvg = stack["muse_qkvg"]
    assert _parameters(qkvg.muse_qkvg_project) == _parameters(
        qkvg._muse_qkvg_project_fake
    )
    fixed = stack["muse_fixed_fp8"]
    assert _parameters(fixed.muse_qkvg_gemm_flydsl) == _parameters(
        fixed._muse_qkvg_gemm_flydsl_fake
    )


def test_qkvg_flydsl_module_avoids_preset_and_env(stack):
    source = inspect.getsource(stack["muse_qkvg_flydsl"])
    assert "gemm_a8w8_bpreshuffle_flydsl_preset" not in source
    assert "PRESET_ENABLED_BY_DEFAULT" not in source
    assert "os.getenv" not in source and "os.environ" not in source
    assert "gemm_a8w8_bpreshuffle(" in source
