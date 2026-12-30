# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""P = 2**score in MiniMax-M3's sparse prefill attention (``p_bf16``) and the softmax scale in its query
(ATOM_MINIMAX_M3_QKV_SCALED_QUERY): which layers and steps take each, that a query with a factor in it meets the rest of
the scale, and that no input takes a score out of the bound both rest on. CPU only, aiter is a stand-in; the kernels are
``test_minimax_m3_scaled_query_gpu.py``'s.
"""

import logging
import math
import sys
from types import SimpleNamespace

import pytest
import torch
from aiter_stub import atom_under_stubs

# AITER, Triton and FlyDSL are stand-ins: nothing is launched here
with atom_under_stubs() as _load:
    mha = _load("atom.model_ops.attention_mha")
    nvfp4 = _load("atom.model_ops.minimax_m3.sparse_attn_nvfp4")
    host = _load("atom.models.minimax_m3.mono.gfx1250.qkv_head_norm")

KERNEL = "aiter.ops.flydsl.kernels.pa_sparse_prefill_nvfp4_v3"
OP = "aiter.ops.flydsl.pa_sparse_prefill"
D, SCALE, LOG2E = 128, 128**-0.5, math.log2(math.e)
LIMIT, MIN_CTAS = 104.0, 1536  # aiter's
E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
BOTH = "mxfp8=1,pair_by=1,p_bf16=1"


@pytest.fixture
def options(monkeypatch):
    """Sets the reuse kernel's options and the switch; what was parsed of them is cached."""
    asked_once = nvfp4._prefill_reuse_impl, nvfp4.free_p_limit, mha._log_once
    monkeypatch.setitem(sys.modules, KERNEL, SimpleNamespace(SCORE_BOUND=LIMIT))
    monkeypatch.setitem(sys.modules, OP, SimpleNamespace(V3_MIN_CTAS=MIN_CTAS))
    for module in (mha, nvfp4, host):  # what the code imports as it runs
        monkeypatch.setitem(sys.modules, module.__name__, module)

    def set_options(opts, impl="v3", scaled="1"):
        monkeypatch.setenv("ATOM_M3_SPARSE_PREFILL_REUSE_IMPL", impl)
        monkeypatch.setenv("ATOM_M3_SPARSE_PREFILL_REUSE_OPTS", opts)
        monkeypatch.setenv("ATOM_M3_SPARSE_PREFILL_REUSE_TQ", "8")
        monkeypatch.setenv("ATOM_MINIMAX_M3_QKV_SCALED_QUERY", scaled)
        monkeypatch.delenv("M3F_QKV_SCALED_QUERY", raising=False)
        for choice in asked_once:
            choice.cache_clear()

    yield set_options
    for choice in asked_once:
        choice.cache_clear()


def attention(q_gain=1.5, k_gain=2.0):
    """A sparse layer whose q and k norms have these largest gains."""
    impl = object.__new__(mha.SparseMHAPagedAttentionImpl)
    torch.nn.Module.__init__(impl)
    impl.q_norm, impl.k_norm = (
        SimpleNamespace(weight=torch.linspace(-0.5, gain - 1, D).bfloat16())
        for gain in (q_gain, k_gain)
    )
    impl.kv_format, impl.layer_num = "nvfp4", 0
    impl.num_kv_heads, impl.scale = 4, SCALE
    return impl


def gain(impl, rows=32768, prefill=True):
    context = SimpleNamespace(is_prefill=prefill)
    return impl._query_gain(rows, SimpleNamespace(context=context))


def kernel_options(impl):
    return nvfp4._prefill_reuse_impl(impl._free_p)


def test_off_by_default(options):
    options("mxfp8=1")
    impl = attention()
    impl.note_score_bound()
    assert not impl._free_p and gain(impl) == 1.0
    assert kernel_options(impl) == {"impl": "v3", "v3": {"mxfp8": 1}}


def test_on(options):
    options(BOTH)
    impl = attention()
    assert gain(impl) == 1.0  # the weights are not final yet
    assert "p_bf16" not in kernel_options(impl)["v3"]
    impl.note_score_bound()
    assert gain(impl) == pytest.approx(SCALE * LOG2E)
    assert kernel_options(impl)["v3"] == {"mxfp8": 1, "pair_by": 1, "p_bf16": 1}
    # a decode step, a grid that aiter gives to v2
    assert gain(impl, prefill=False) == 1.0
    smallest = MIN_CTAS // impl.num_kv_heads * 8
    assert gain(impl, smallest) != 1.0 and gain(impl, smallest - 8) == 1.0


def test_a_last_layers_few_rows_take_no_factor(options):
    """`forward_rows`; and a step that fails there leaves nothing for the next."""
    options(BOTH)
    impl = attention()
    impl.note_score_bound()
    impl.num_heads, impl.head_dim, gains = 64, D, []

    def rope_cache(*args):
        gains.append(gain(impl))
        raise RuntimeError

    impl.rope_cache = rope_cache
    with pytest.raises(RuntimeError):
        impl.forward_rows(*torch.zeros(3, 2, 64 * D), None, None, None, None, True)
    assert gains == [1.0] and gain(impl) != 1.0


@pytest.mark.parametrize("former, on", [("1", True), ("0", False), (None, False)])
def test_the_switchs_former_name(options, monkeypatch, former, on):
    options(BOTH)
    monkeypatch.delenv("ATOM_MINIMAX_M3_QKV_SCALED_QUERY")
    if former is not None:
        monkeypatch.setenv("M3F_QKV_SCALED_QUERY", former)
    impl = attention()
    impl.note_score_bound()
    assert (gain(impl) != 1.0) is on


def test_each_without_the_other(options):
    options(BOTH, scaled="0")
    impl = attention()
    impl.note_score_bound()
    assert kernel_options(impl)["v3"]["p_bf16"] == 1 and gain(impl) == 1.0
    options("mxfp8=1")  # a scaled query without p_bf16 would save nothing
    impl.note_score_bound()
    assert not impl._free_p and gain(impl) == 1.0
    options("", impl="v2")
    impl.note_score_bound()
    assert gain(impl) == 1.0 and "p_bf16" not in str(kernel_options(impl))


@pytest.mark.parametrize("gains", [(3.0, 3.0), (float("nan"), 1.0), (1.0, 40.0)])
def test_an_unbounded_layer_keeps_the_reference(options, caplog, gains):
    options(BOTH)
    impl = attention(*gains)
    with caplog.at_level(logging.WARNING, logger="atom"):
        impl.note_score_bound()
    assert "p_bf16" in caplog.text and gain(impl) == 1.0
    assert kernel_options(impl)["v3"] == {"mxfp8": 1, "pair_by": 1}


def test_an_aiter_without_the_option(options, monkeypatch, caplog):
    options(BOTH)
    monkeypatch.setitem(sys.modules, KERNEL, SimpleNamespace())
    impl = attention()
    with caplog.at_level(logging.INFO, logger="atom"):
        for _ in range(2):  # layers
            impl.note_score_bound()
        assert "p_bf16" not in kernel_options(impl)["v3"] and gain(impl) == 1.0
    assert caplog.text.count("p_bf16 declined") == 1


def test_an_extensions_kernel_serves_an_aiter_without_the_option(options, monkeypatch):
    options(BOTH)
    for state in ("_MODULES", "_AITER", "_INSTALLED", "_AITER_SOURCE"):
        monkeypatch.setattr(nvfp4.ext_kernels, state, {})
    monkeypatch.setitem(sys.modules, "ext_v3", sys.modules[KERNEL])
    monkeypatch.setitem(sys.modules, KERNEL, SimpleNamespace())
    nvfp4.ext_kernels.register(KERNEL, "ext_v3")
    impl = attention()
    impl.note_score_bound()
    assert kernel_options(impl)["v3"]["p_bf16"] == 1 and gain(impl) != 1.0


@pytest.mark.parametrize(
    "in_query, gains, bounded",
    [(False, (1.5, 2.0), True), (True, (1.5, 2.0), True), (False, (3.0, 3.0), False)],
)
def test_the_attention_gets_the_rest_of_the_scale(
    options, monkeypatch, in_query, gains, bounded
):
    options(BOTH)
    impl = attention(*gains)
    impl.note_score_bound()
    if in_query:
        impl._q_gain = gain(impl)
    impl._nvfp4_attention_checked, seen = True, {}
    monkeypatch.setattr(
        nvfp4,
        "nvfp4_sparse_attention",
        lambda *a, **kw: seen.update(kw, scale=a[9]),
    )
    impl._nvfp4_attention(*range(9), None)
    assert seen["bounded"] is bounded
    assert seen["scale"] * impl._q_gain == pytest.approx(SCALE, rel=1e-15)
    if in_query:  # the scores are in log2 units: the kernel multiplies none
        assert seen["scale"] * LOG2E == pytest.approx(1.0, abs=1e-12)


@pytest.mark.parametrize("wanted", [1.0, 0.125])
def test_the_launch_is_asked_for_the_steps_factor(monkeypatch, wanted):
    model = SimpleNamespace(_minimax_m3_cos_sin_cache=lambda *a: None)
    monkeypatch.setitem(sys.modules, "atom.models.minimax_m3.model", model)
    asked = []
    monkeypatch.setattr(
        mha, "qkv_gemm_with_insert", lambda: lambda *a, **kw: asked.append(kw)
    )
    impl = attention()
    impl.kv_nvfp4, impl.index_scale, impl.num_heads = True, "index_scale", 64
    impl.fused_qkv_linear, impl.rotary_emb = ("linear",), None
    impl._qkv_head_norm("codes", "scales", "positions", "step", wanted)
    assert asked.pop().get("q_gain", 1.0) == wanted


@pytest.mark.parametrize("takes", [True, False])
def test_the_gemm_is_asked_for_the_factor_it_has(monkeypatch, takes):
    launched = []
    aiter = SimpleNamespace(
        launch=lambda *a, **kw: launched.append(kw),
        rope_rows=lambda *a: None,
        takes=lambda *a: True,
        scales_query=takes,
    )
    monkeypatch.setattr(host, "_aiter", lambda: aiter)
    weight = torch.zeros(8, 64, dtype=torch.float8_e4m3fn)
    weight.is_shuffled = True
    linear = SimpleNamespace(
        weight=weight,
        weight_scale=torch.zeros(8, 2, dtype=torch.uint8),
        native_a8_group_rows=1,
    )
    args = (
        torch.zeros(6, 64, dtype=torch.float8_e4m3fn),
        torch.zeros(6, 2, dtype=torch.uint8),
        linear,
        torch.zeros(9, 64, dtype=torch.bfloat16),
        torch.arange(6),
    )
    for wanted in (1.0, 0.125):
        step = SimpleNamespace()
        call = host.qkv_head_norm(*args, num_heads=1, step=step, layer=0, q_gain=wanted)
        got = wanted if takes else 1.0
        assert call.q_gain == got
        q = torch.zeros(6, 128)
        call(q, q, (), torch.arange(6), torch.arange(6), (), 1e-6)
        assert launched.pop() == ({} if got == 1.0 else {"q_gain": got})


def nvfp4_values(x):
    """``x`` [..., 128] as the cache holds it: E4M3 of a sixth of a group's largest value, the nearest codes."""
    g = x.unflatten(-1, (-1, 16))
    s = (g.abs().amax(-1, keepdim=True) / 6).to(torch.float8_e4m3fn).float()
    c = (g.abs() / s.clamp(min=2.0**-9)).unsqueeze(-1)
    code = (c - E2M1).abs().argmin(-1)
    return (E2M1[code] * g.sign() * s).flatten(-2)


def normed(x, gain, cos, sin):
    """RMS norm times ``gain``, RoPE on the first 64 elements, BF16."""
    y = x * (x.pow(2).mean(-1, keepdim=True) + 1e-6).rsqrt() * gain
    a, b, rest = y.split([32, 32, 64], -1)
    turned = torch.cat([a * cos - b * sin, b * cos + a * sin, rest], -1)
    return turned.bfloat16().float()


def test_no_input_leaves_the_bound():
    """Random and aligned heads through the formulas of the QKV epilogue and the cache: no score past
    ``score_bound``, and the aligned ones come close, so the bound says something."""
    g = torch.Generator().manual_seed(0)
    unit, nearest = SCALE * LOG2E, 0.0
    for _ in range(40):
        gains = [torch.rand(D, generator=g) * 3 for _ in range(2)]
        bound = nvfp4.score_bound(*gains, SCALE)
        angle = torch.rand(32, generator=g) * 6.28
        cos, sin = angle.cos().bfloat16().float(), angle.sin().bfloat16().float()
        x = torch.randn(512, D, generator=g)
        x[:128] = x[:128].sign() * 5.02  # equal values: what NVFP4 lengthens most
        x[128:256] *= torch.rand(128, D, generator=g) < 0.05  # a few elements only
        best = (gains[0] * gains[1])[64:].argmax() + 64
        x[256:300] = torch.nn.functional.one_hot(best, D).float() * 1e4
        x[300:310] = 0
        q, k = (normed(x, w, cos, sin) for w in gains)
        s = q @ nvfp4_values(k).T * unit
        assert s.isfinite().all() and s.abs().max() <= bound
        nearest = max(nearest, float(s.abs().max()) / bound)
    assert nearest > 0.5


def test_the_cache_lengthens_no_key_by_more_than_the_margin():
    g = torch.Generator().manual_seed(1)
    steps = [0.0, 0.2501, 0.7501, 1.2501, 1.7501, 2.5001, 3.5001, 5.0001, 5.64, 6.3]
    steps = torch.tensor(steps)
    x = steps[torch.randint(len(steps), (200000, D), generator=g)]
    x[: len(steps)] = steps[:, None]
    x[:, ::16] = torch.linspace(5.6, 6.4, 200000)[:, None]
    grown = nvfp4_values(x).norm(dim=-1) / x.norm(dim=-1)
    assert 1.1 < grown.max() < 1.195
    assert 1.195 * 1.012 < nvfp4._ROUNDING_GROWTH
