# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""MiniMax-M3 native MXFP8 fused all-reduce: the gate, the helper, the TP
wrapper's hand-off to aiter, and the decoder layer's wiring of its two fused
norms and of the TP 1 norms that run in their place (ATOM_MINIMAX_M3_FLY_NORM).

Loaded through ``atom_without_aiter``, so these run in the CPU job against the
AITER stand-ins, and on a GPU host against the real modules.
"""

import importlib
import sys
import types
from types import SimpleNamespace
from unittest.mock import Mock, create_autospec

import pytest
import torch
from aiter_stub import atom_without_aiter

ROWS, HIDDEN = 3, 256
MXFP8 = ("per_1x32", torch.float8_e4m3fn)


@pytest.fixture
def mods():
    with atom_without_aiter() as load:
        yield SimpleNamespace(
            layernorm=load("atom.model_ops.layernorm"),
            blockscale=load("atom.model_ops.blockscale"),
            communication_op=load("atom.model_ops.communication_op"),
        )


def _linear(**kw):
    base = {
        "params_dtype": torch.float8_e4m3fn,
        "native_a8_group_rows": 1,
        "runs_bf16": False,
    }
    return SimpleNamespace(**{**base, **kw})


@pytest.mark.parametrize(
    "kw, gfx, want",
    [
        ({}, "gfx1250", True),  # 1x32 weight scales
        ({"native_a8_group_rows": 32}, "gfx1250", True),  # 32x32 weight scales
        ({}, "gfx950", False),
        ({"params_dtype": torch.float8_e4m3fnuz}, "gfx1250", False),
        ({"params_dtype": torch.float4_e2m1fn_x2}, "gfx1250", False),
        ({"native_a8_group_rows": None}, "gfx1250", False),
        ({"runs_bf16": True}, "gfx1250", False),
    ],
)
def test_the_fused_op_feeds_only_native_e4m3fn_group32_linears_on_gfx1250(
    mods, monkeypatch, kw, gfx, want
):
    ln = mods.layernorm
    monkeypatch.setattr(ln, "get_gfx_runtime", lambda: gfx)
    assert ln.fused_allreduce_gemma_rms_norm_mxfp8_supported(_linear(**kw)) is want


def _fake_fused_quant(**kw):
    """aiter's op: (values, residual, scales), the scales shaped by the quant
    asked for: one a row for per-token, one a group of 32 for per_1x32."""
    m, n = ROWS, HIDDEN
    groups = n // 32 if kw["quant_type"] == "per_1x32" else 1
    return (
        torch.empty(m, n, dtype=torch.float8_e4m3fn),
        torch.empty(m, n, dtype=torch.bfloat16),
        torch.empty(m, groups),
    )


def _norm():
    norm = Mock()
    norm.weight, norm.variance_epsilon = object(), 1e-6
    return norm


@pytest.mark.parametrize(
    "quant, kernel_quant, scale_shape",
    [
        ((), ("per_token", None), (ROWS, 1)),  # the default
        (MXFP8, MXFP8, (ROWS, HIDDEN // 32)),
    ],
)
def test_the_helper_asks_the_fused_op_for_its_quant(
    mods, monkeypatch, quant, kernel_quant, scale_shape
):
    ln = mods.layernorm
    monkeypatch.setattr(ln, "get_tensor_model_parallel_world_size", lambda: 4)
    # autospec: a keyword the TP wrapper does not take fails here, as it would
    # on a GPU (a bare Mock takes any).
    fused = create_autospec(
        mods.communication_op.tensor_model_parallel_fused_allreduce_rmsnorm_quant,
        side_effect=lambda *a, **kw: _fake_fused_quant(**kw),
    )
    monkeypatch.setattr(
        ln, "tensor_model_parallel_fused_allreduce_rmsnorm_quant", fused
    )
    norm = _norm()
    x = torch.randn(ROWS, HIDDEN)
    residual = torch.randn_like(x)

    values, scales, residual_out = ln.fused_allreduce_gemma_rms_norm_quant(
        x, residual, norm, *quant
    )

    quant_type, quant_dtype = kernel_quant
    fused.assert_called_once_with(
        x,
        residual,
        norm.weight,
        norm.variance_epsilon,
        quant_type=quant_type,
        gemma_norm=True,
        quant_dtype=quant_dtype,
    )
    # (values, scales, residual): aiter returns (values, residual, scales)
    assert values.dtype == torch.float8_e4m3fn
    assert scales.shape == scale_shape
    assert residual_out.shape == (ROWS, HIDDEN)
    assert residual_out.dtype == torch.bfloat16


@pytest.mark.parametrize(
    "quant_type, quant_dtype, tbo",
    [
        ("per_token", None, False),
        ("per_1x32", torch.float8_e4m3fn, False),
        # MXFP8 under TBO keeps the fused kernel: the TBO op is FP8 per-token /
        # per-group only.
        ("per_1x32", torch.float8_e4m3fn, True),
    ],
)
def test_the_tp_wrapper_hands_quant_dtype_to_aiter(
    mods, monkeypatch, quant_type, quant_dtype, tbo
):
    """atom's ``tensor_model_parallel_fused_allreduce_rmsnorm_quant`` passes
    ``quant_dtype`` on to aiter's op (without it ``"per_1x32"`` is aiter's
    MXFP4), and leaves it out when unset, as before."""
    comm = mods.communication_op
    calls = []

    def aiter_fused(*args, **kwargs):
        calls.append((args, kwargs))
        return "out", "residual_out", "scale"

    aiter_comm = types.ModuleType("aiter.dist.communication_op")
    aiter_comm.tensor_model_parallel_fused_allreduce_rmsnorm_quant = aiter_fused
    aiter_ps = types.ModuleType("aiter.dist.parallel_state")
    aiter_ps.get_tp_group = lambda: SimpleNamespace(world_size=4)
    monkeypatch.setattr(comm, "_tbo_aware_tp_reduce", lambda world: tbo)
    monkeypatch.setattr(
        comm, "_register_tbo_ops", lambda: pytest.fail("took the TBO op")
    )
    x = torch.randn(ROWS, HIDDEN)
    residual = torch.randn_like(x)

    # aiter's modules swapped in and back by hand, inside the test: a
    # monkeypatch undo would run after `mods` has taken its stand-ins back.
    fakes = {m.__name__: m for m in (aiter_comm, aiter_ps)}
    saved = {name: sys.modules.get(name) for name in fakes}
    sys.modules.update(fakes)
    try:
        out = comm.tensor_model_parallel_fused_allreduce_rmsnorm_quant(
            x, residual, "w", 1e-6, quant_type=quant_type, gemma_norm=True,
            quant_dtype=quant_dtype,
        )  # fmt: skip
    finally:
        for name, module in saved.items():
            if module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module

    assert out == ("out", "residual_out", "scale")
    ((args, kwargs),) = calls
    assert args == (x, residual, "w", 1e-6)
    assert kwargs["quant_type"] == quant_type and kwargs["gemma_norm"] is True
    if quant_dtype is None:
        assert "quant_dtype" not in kwargs
    else:
        assert kwargs["quant_dtype"] is quant_dtype


def test_tp1_mxfp8_norms_then_quantizes_to_mxfp8(mods, monkeypatch):
    """At TP 1 (or on an all-reduced input) there is no all-reduce: add + norm +
    MXFP8 quant in one ``gemma_rmsnorm_mxfp8`` launch, not the per-token quant."""
    ln = mods.layernorm
    monkeypatch.setattr(ln, "get_tensor_model_parallel_world_size", lambda: 1)
    fused = Mock()
    monkeypatch.setattr(
        ln, "tensor_model_parallel_fused_allreduce_rmsnorm_quant", fused
    )
    values = torch.empty(ROWS, HIDDEN, dtype=torch.float8_e4m3fn)
    scales = torch.empty(ROWS, HIDDEN // 32)
    residual_out = torch.randn(ROWS, HIDDEN)
    one_launch = Mock(return_value=(values, scales, residual_out))
    gemma_mxfp8 = types.ModuleType("atom.model_ops.gemma_rmsnorm_mxfp8")
    gemma_mxfp8.gemma_rmsnorm_mxfp8 = one_launch
    monkeypatch.setitem(sys.modules, gemma_mxfp8.__name__, gemma_mxfp8)
    norm = Mock()
    norm.weight, norm.variance_epsilon = object(), 1e-6
    x = torch.randn(ROWS, HIDDEN)
    residual = torch.randn_like(x)

    out = ln.fused_allreduce_gemma_rms_norm_quant(x, residual, norm, *MXFP8)

    one_launch.assert_called_once_with(x, norm.weight, 1e-6, residual)
    norm.assert_not_called()
    fused.assert_not_called()
    assert out[0] is values and out[1] is scales and out[2] is residual_out


@pytest.mark.parametrize(
    "quant_type, quant_dtype",
    [
        ("per_1x32", None),  # MXFP4: not this op's
        ("per_1x32", torch.float8_e4m3fnuz),
        ("per_token", torch.float8_e4m3fn),
        ("per_1x128", torch.float8_e4m3fn),
    ],
)
def test_other_quants_raise(mods, quant_type, quant_dtype):
    x = torch.randn(ROWS, HIDDEN)
    with pytest.raises(ValueError, match="no fused AR"):
        mods.layernorm.fused_allreduce_gemma_rms_norm_quant(
            x, torch.randn_like(x), _norm(), quant_type, quant_dtype
        )


# ---------------------------------------------------------------------------
# The decoder layer: which quant each fused norm asks for, and who gets it
# ---------------------------------------------------------------------------


@pytest.fixture
def model(monkeypatch):
    """`atom.models.minimax_m3.model`. Under the AITER stand-ins its mono decode
    import (FlyDSL kernels) does not load, so a stand-in `MonoDecode` takes its
    place there; the fused-norm wiring tested here never reaches it."""
    if not torch.cuda.is_available():
        dispatch = types.ModuleType("atom.models.minimax_m3.mono.dispatch")
        dispatch.MonoDecode = type("MonoDecode", (), {})
        monkeypatch.setitem(sys.modules, dispatch.__name__, dispatch)
    with atom_without_aiter() as load:
        yield load("atom.models.minimax_m3.model")


@pytest.mark.parametrize(
    "per_token_fp8, mxfp8, want",
    [
        (True, False, ("per_token", None)),
        (True, True, ("per_token", None)),  # a per-token FP8 linear keeps its quant
        (False, True, MXFP8),
        (False, False, None),  # a bf16 input
    ],
)
def test_each_fused_norm_asks_for_its_linears_quant(model, per_token_fp8, mxfp8, want):
    if per_token_fp8:
        linear = SimpleNamespace(
            quant_type=model.QuantType.per_Token, params_dtype=model.dtypes.fp8
        )
    else:
        linear = SimpleNamespace(quant_type=None, params_dtype=torch.float8_e4m3fn)
    assert model._fused_ar_rms_quant(linear, mxfp8) == want


class _Call:
    """A layer part that records its calls and returns ``out``."""

    def __init__(self, name, calls, out, **attrs):
        self.name, self.calls, self.out = name, calls, out
        vars(self).update(attrs)

    def __call__(self, *args, **kwargs):
        self.calls.append((self.name, args, kwargs))
        return self.out


def _layer(
    model, calls, *, is_moe, input_mxfp8=False, post_mxfp8=False, fly_norm=False
):
    """A `MiniMaxM3DecoderLayer` without its constructor: norms are names,
    attention / MLP / MoE are recorders, linears plain (not per-token FP8)."""
    layer = model.MiniMaxM3DecoderLayer.__new__(model.MiniMaxM3DecoderLayer)
    torch.nn.Module.__init__(layer)
    layer.is_moe_layer = is_moe
    layer.input_layernorm, layer.post_attention_layernorm = "input", "post"
    layer.self_attn = _Call("attn", calls, "attn_out", qkv_proj=SimpleNamespace())
    if is_moe:
        layer.block_sparse_moe = _Call("moe", calls, "ffn_out")
    else:
        layer.mlp = _Call("mlp", calls, "ffn_out", gate_up_proj=SimpleNamespace())
    layer.input_ar_mxfp8, layer.post_attention_ar_mxfp8 = input_mxfp8, post_mxfp8
    layer.fly_norm = fly_norm
    layer.tp1 = False
    layer._ep_tail_norm = False  # no combine tail left to this layer's input norm
    layer.launch_a_seam = layer.dense_seam = None  # nor a seam op over the two norms
    layer.input_reduced = False  # no TP MegaMoE layer before it
    layer.prev_tp_small_block = None  # nor a TP MegaMoE small-M block
    return layer


@pytest.mark.parametrize(
    "is_moe, qkv_ok, gate_up_ok, want",
    [
        (False, True, True, (True, True)),
        (False, True, False, (True, False)),
        (False, False, True, (False, True)),
        (True, True, True, (True, False)),  # MoE: the post-attention norm stays bf16
    ],
)
def test_each_gate_reads_its_own_linear(
    model, monkeypatch, is_moe, qkv_ok, gate_up_ok, want
):
    layer = _layer(model, [], is_moe=is_moe)
    monkeypatch.setattr(model, "_enable_tbo", lambda: False)
    monkeypatch.setattr(
        model, "fused_allreduce_gemma_rms_norm_mxfp8_served", lambda linear: False
    )
    supported = {id(layer.self_attn.qkv_proj): qkv_ok}
    if not is_moe:
        supported[id(layer.mlp.gate_up_proj)] = gate_up_ok
    monkeypatch.setattr(
        model,
        "fused_allreduce_gemma_rms_norm_mxfp8_supported",
        lambda linear: supported[id(linear)],
    )
    assert layer._fused_ar_mxfp8() == want


def test_gfx950_pull_ar_folds_qkv_only(model, monkeypatch):
    """Where only the gfx950 pull AR serves the MXFP8 output (TP4,
    `fused_allreduce_gemma_rms_norm_mxfp8_served`), the QKV input norm folds and
    the dense layers' gate/up norm stays bf16: the QKV fold is the one measured."""
    layer = _layer(model, [], is_moe=False)
    monkeypatch.setattr(model, "_enable_tbo", lambda: False)
    monkeypatch.setattr(
        model, "fused_allreduce_gemma_rms_norm_mxfp8_supported", lambda linear: False
    )
    monkeypatch.setattr(
        model, "fused_allreduce_gemma_rms_norm_mxfp8_served", lambda linear: True
    )
    assert layer._fused_ar_mxfp8() == (True, False)


@pytest.mark.parametrize(
    "is_moe, input_mxfp8, post_mxfp8",
    [
        (False, True, True),
        (False, True, False),
        (False, False, True),
        (False, False, False),
        (True, True, False),
        (True, True, True),  # an MoE layer's post-attention norm stays bf16
        (True, False, False),
    ],
)
def test_each_fused_norm_hands_its_quant_to_its_consumer(
    model, monkeypatch, is_moe, input_mxfp8, post_mxfp8
):
    """Each site passes its own (quant_type, quant_dtype) to the fused op, and
    its values and scale to the linear it feeds: the attention takes the input
    norm's, the dense MLP the post-attention norm's (as ``x_scale``)."""
    calls = []

    def fused_quant(hidden, residual, norm, quant_type, quant_dtype, reduced=False):
        assert not reduced  # no TP MegaMoE layer before this one
        calls.append(("quant", (hidden, residual, norm, quant_type, quant_dtype), {}))
        return f"{norm}_values", f"{norm}_scale", f"{norm}_residual"

    def fused_bf16(hidden, residual, norm, reduced=False):
        assert not reduced
        calls.append(("bf16", (hidden, residual, norm), {}))
        return f"{norm}_bf16", f"{norm}_residual"

    monkeypatch.setattr(model, "fused_allreduce_gemma_rms_norm_quant", fused_quant)
    monkeypatch.setattr(model, "fused_allreduce_gemma_rms_norm", fused_bf16)
    layer = _layer(
        model, calls, is_moe=is_moe, input_mxfp8=input_mxfp8, post_mxfp8=post_mxfp8
    )

    out = layer.forward("positions", "hidden", "residual")

    if input_mxfp8:
        want = [("quant", ("hidden", "residual", "input", *MXFP8), {})]
        attn_in = {
            "hidden_states": "input_values",
            "hidden_states_scale": "input_scale",
        }
    else:
        want = [("bf16", ("hidden", "residual", "input"), {})]
        attn_in = {"hidden_states": "input_bf16", "hidden_states_scale": None}
    want.append(("attn", (), {"positions": "positions", **attn_in}))
    ffn = "moe" if is_moe else "mlp"
    if post_mxfp8 and not is_moe:
        want.append(("quant", ("attn_out", "input_residual", "post", *MXFP8), {}))
        want.append((ffn, ("post_values",), {"x_scale": "post_scale"}))
    else:
        want.append(("bf16", ("attn_out", "input_residual", "post"), {}))
        want.append((ffn, ("post_bf16",), {}))
    assert calls == want
    assert out == ("ffn_out", "post_residual")


@pytest.mark.parametrize("is_moe", [False, True])
def test_the_fly_norms_take_the_mxfp8_norms(model, monkeypatch, is_moe):
    """With `fly_norm` the ops of mono/gfx1250/gemma_norm.py run in place of the fused
    all-reduce + norm (no all-reduce at TP 1) and of the MoE layer's norm that also
    writes the bf16 row; their outputs go where those ops' went."""
    calls = []
    monkeypatch.setenv("ATOM_M3_TP1_NORM_MXFP8", "1")
    monkeypatch.setattr(model, "_enable_tbo", lambda: False)
    monkeypatch.setattr(model, "get_tensor_model_parallel_world_size", lambda: 1)
    for name in ("minimax_m3_norm_mxfp8", "minimax_m3_norm_bf16_mxfp8"):
        out = ("values", "scale", "residual_out")
        if name == "minimax_m3_norm_bf16_mxfp8":
            out = ("values", "scale", "row", "residual_out")
        monkeypatch.setattr(torch.ops.aiter, name, _Call(name, calls, out))
    layer = _layer(
        model,
        calls,
        is_moe=is_moe,
        input_mxfp8=True,
        post_mxfp8=not is_moe,
        fly_norm=True,
    )
    layer.input_layernorm = SimpleNamespace(weight="w_in", variance_epsilon=1e-6)
    layer.post_attention_layernorm = SimpleNamespace(
        weight="w_post", variance_epsilon=1e-5
    )
    if is_moe:
        layer.block_sparse_moe.takes_shared_mxfp8_input = lambda: True
        layer.block_sparse_moe.norm_router_fusion = False

    out = layer.forward("positions", "hidden", "residual")

    attn_in = {"hidden_states": "values", "hidden_states_scale": "scale"}
    want = [
        ("minimax_m3_norm_mxfp8", ("hidden", "residual", "w_in", 1e-6), {}),
        ("attn", (), {"positions": "positions", **attn_in}),
    ]
    post = ("attn_out", "residual_out", "w_post", 1e-5)
    if is_moe:
        shared = {"shared_x": "values", "shared_x_scale": "scale"}
        want += [("minimax_m3_norm_bf16_mxfp8", post, {}), ("moe", ("row",), shared)]
    else:
        want += [
            ("minimax_m3_norm_mxfp8", post, {}),
            ("mlp", ("values",), {"x_scale": "scale"}),
        ]
    assert calls == want
    assert out == ("ffn_out", "residual_out")


@pytest.mark.parametrize(
    "change, want",
    [
        ({}, True),
        ({"switch": "0"}, False),
        ({"tp": 2}, False),
        ({"gfx": "gfx950"}, False),
        ({"dtype": torch.float32}, False),
        ({"hidden": 4096}, False),
    ],
)
def test_the_fly_norms_serve_tp1_of_the_kernels_size(model, monkeypatch, change, want):
    case = {"switch": "1", "tp": 1, "gfx": "gfx1250", "dtype": torch.bfloat16}
    case = {**case, "hidden": model.gemma_norm.HIDDEN, **change}
    monkeypatch.setenv("ATOM_MINIMAX_M3_FLY_NORM", case["switch"])
    monkeypatch.setattr(
        importlib.import_module("aiter.dist.parallel_state"),
        "get_tensor_model_parallel_world_size",
        lambda: case["tp"],
        raising=False,
    )
    monkeypatch.setattr(
        importlib.import_module("aiter.jit.utils.chip_info"),
        "get_gfx_runtime",
        lambda: case["gfx"],
        raising=False,
    )
    weight = torch.zeros(case["hidden"], dtype=case["dtype"])
    assert model.gemma_norm.served(weight) is want


@pytest.mark.parametrize("is_moe", [False, True])
@pytest.mark.parametrize("qkv_ok, gate_up_ok", [(True, False), (False, True)])
def test_the_constructor_stores_each_gate_in_its_own_flag(
    model, monkeypatch, is_moe, qkv_ok, gate_up_ok
):
    """The real `__init__`, its parts stubbed: the input flag is the QKV
    projection's gate and the post-attention flag the gate/up's (bf16 on an
    MoE layer), so swapping the two names or dropping the call fails."""
    qkv, gate_up = SimpleNamespace(), SimpleNamespace()
    supported = {id(qkv): qkv_ok, id(gate_up): gate_up_ok}

    def attention(**kw):
        return SimpleNamespace(qkv_proj=qkv)

    monkeypatch.setattr(model, "MiniMaxM3Attention", attention)
    monkeypatch.setattr(model, "MiniMaxM3SparseAttention", attention)
    monkeypatch.setattr(
        model, "MiniMaxM3MLP", lambda **kw: SimpleNamespace(gate_up_proj=gate_up)
    )
    monkeypatch.setattr(model, "MiniMaxM3MoE", lambda **kw: SimpleNamespace())
    monkeypatch.setattr(
        model, "GemmaRMSNorm", lambda *a, **kw: SimpleNamespace(weight="weight")
    )
    monkeypatch.setattr(model.gemma_norm, "served", lambda weight: weight == "weight")
    monkeypatch.setattr(model, "_is_moe_layer", lambda config, layer_id: is_moe)
    monkeypatch.setattr(model, "_sparse_attention_layer_ids", lambda config: set())
    monkeypatch.setattr(model, "_tp_mega_layer", lambda config, layer_id: False)
    monkeypatch.setattr(
        model,
        "fused_allreduce_gemma_rms_norm_mxfp8_supported",
        lambda linear: supported[id(linear)],
    )
    monkeypatch.setattr(model, "_enable_tbo", lambda: False)
    monkeypatch.setattr(
        model, "fused_allreduce_gemma_rms_norm_mxfp8_served", lambda linear: False
    )
    config = SimpleNamespace(
        hidden_size=8, rms_norm_eps=1e-6, dense_intermediate_size=8
    )
    layer = model.MiniMaxM3DecoderLayer(config, prefix="model.layers.0")
    assert layer.is_moe_layer is is_moe
    assert (layer.input_ar_mxfp8, layer.post_attention_ar_mxfp8) == (
        qkv_ok,
        gate_up_ok and not is_moe,
    )
    assert layer.fly_norm is True  # its norm weights are what `served` is asked about


def test_tbo_keeps_both_norms_bf16(model, monkeypatch):
    """Under TBO a split step routes the TP all-reduce through its own op, which
    has no MXFP8 output: neither norm emits MXFP8 there, served or not."""
    linear = SimpleNamespace()

    def attention(**kw):
        return SimpleNamespace(qkv_proj=linear)

    monkeypatch.setattr(model, "MiniMaxM3Attention", attention)
    monkeypatch.setattr(model, "MiniMaxM3SparseAttention", attention)
    monkeypatch.setattr(
        model, "MiniMaxM3MLP", lambda **kw: SimpleNamespace(gate_up_proj=linear)
    )
    monkeypatch.setattr(
        model, "GemmaRMSNorm", lambda *a, **kw: SimpleNamespace(weight=None)
    )
    monkeypatch.setattr(model.gemma_norm, "served", lambda weight: False)
    monkeypatch.setattr(model, "_is_moe_layer", lambda config, layer_id: False)
    monkeypatch.setattr(model, "_sparse_attention_layer_ids", lambda config: set())
    monkeypatch.setattr(model, "_enable_tbo", lambda: True)
    monkeypatch.setattr(
        model, "fused_allreduce_gemma_rms_norm_mxfp8_supported", lambda linear: True
    )
    monkeypatch.setattr(
        model, "fused_allreduce_gemma_rms_norm_mxfp8_served", lambda linear: True
    )
    # a tree with the TP MegaMoE layer pick: no MegaMoE layer here
    monkeypatch.setattr(
        model, "_tp_mega_layer", lambda config, layer_id: False, raising=False
    )
    config = SimpleNamespace(
        hidden_size=8, rms_norm_eps=1e-6, dense_intermediate_size=8
    )
    layer = model.MiniMaxM3DecoderLayer(config, prefix="model.layers.0")
    assert (layer.input_ar_mxfp8, layer.post_attention_ar_mxfp8) == (False, False)


def test_tp1_norm_writes_bf16_and_mxfp8_in_one_launch(mods, monkeypatch):
    """ATOM_M3_TP1_NORM_MXFP8's norm: residual add + Gemma norm, the bf16 row
    and its group-32 MXFP8 quant (E8M0 scales), one aiter launch."""
    ln = mods.layernorm
    monkeypatch.setattr(ln, "get_tensor_model_parallel_world_size", lambda: 1)
    fused = Mock()
    monkeypatch.setattr(ln, "fused_qk_rmsnorm_group_quant", fused)
    x = torch.randn(2, 3, HIDDEN, dtype=torch.bfloat16)
    residual = torch.randn_like(x)
    norm = SimpleNamespace(weight=torch.zeros(HIDDEN), variance_epsilon=1e-6)

    values, scales, row, residual_out = ln.gemma_rms_norm_bf16_and_mxfp8(
        x, residual, norm
    )

    (_q8, s8, xin, weight, eps), kw = fused.call_args
    assert xin.shape == (6, HIDDEN) and eps == 1e-6
    assert weight.data_ptr() == norm.weight.data_ptr()
    assert s8.dtype == torch.float8_e8m0fnu and s8.shape == (6, HIDDEN // 32)
    assert kw["group_size"] == 32 and kw["gemma_norm"] is True
    assert kw["q_residual"].data_ptr() == residual.data_ptr()
    assert row.data_ptr() == kw["q_out_unquantized"].data_ptr()
    assert residual_out.data_ptr() == kw["q_res_out"].data_ptr()
    assert values.shape == (2, 3, HIDDEN) and scales.shape == (2, 3, HIDDEN // 32)
