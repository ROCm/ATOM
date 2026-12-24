# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The shared expert a Mega target layer hands to its routed call (AITER's
``shared_in``, ROCm/aiter#8878).

CPU only, through ``atom_under_stubs``: AITER's ``SharedExpertInput`` and
``shared_in_limit_violation`` are stood in by their signatures; the GPU kernels
are not exercised.
"""

import importlib
import logging
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from aiter_stub import atom_under_stubs


@pytest.fixture(scope="module")
def modules():
    with atom_under_stubs() as load:
        yield SimpleNamespace(
            linear=load("atom.model_ops.linear"),
            moe=load("atom.model_ops.moe"),
            mega=load("atom.model_ops.fused_moe.flydsl_mega_experts"),
            deepseek_v4=load("atom.models.deepseek_v4"),
        )


class _SharedExpertInput:
    """ROCm/aiter#8878's constructor."""

    def __init__(self, x_fp8, x_scale, gate_up, gate_up_scale, down, down_scale):
        self.x_fp8, self.x_scale = x_fp8, x_scale
        self.gate_up, self.gate_up_scale = gate_up, gate_up_scale
        self.down, self.down_scale = down, down_scale


@pytest.fixture
def env(modules, monkeypatch):
    """AITER's mega_moe weights module with shared_in, a gfx950 whose group32
    weights are preshuffled by default, and a recording stand-in of ATOM's
    MXFP8 quantization."""
    state = SimpleNamespace(quantized=[], sp=False, limits=[], weight_violation=None)
    weights = ModuleType("aiter.ops.flydsl.kernels.mega_moe.weights")
    weights.SharedExpertInput = _SharedExpertInput

    def shared_in_limit_violation(
        *,
        model_dim,
        inter_dim,
        act,
        swiglu_limit,
        large_input=False,
        fp4_rows=False,
        weights=None,
        device=None,
    ):
        state.limits.append(
            SimpleNamespace(
                dims=(model_dim, inter_dim),
                act=act,
                swiglu_limit=swiglu_limit,
                weights=weights,
                device=device,
                route=(large_input, fp4_rows),
            )
        )
        if swiglu_limit <= 0:
            return "shared_in requires a positive clamp"
        return state.weight_violation if weights is not None and large_input else None

    weights.shared_in_limit_violation = shared_in_limit_violation
    monkeypatch.setitem(sys.modules, weights.__name__, weights)

    def quantize_fp8(x):
        pair = (x.to(torch.float8_e4m3fn), torch.zeros(x.shape[0], x.shape[1] // 32))
        state.quantized.append(pair)
        return pair

    blockscale = ModuleType("atom.model_ops.blockscale")
    blockscale.quantize_fp8 = quantize_fp8
    monkeypatch.setitem(sys.modules, blockscale.__name__, blockscale)
    monkeypatch.setattr("atom.distributed.ulysses_sp.sp_is_enabled", lambda: state.sp)
    # Imported, not reached by attribute: a stub package answers any attribute.
    chip_info = importlib.import_module("aiter.jit.utils.chip_info")
    monkeypatch.setattr(chip_info, "get_gfx", lambda: "gfx950")
    monkeypatch.delenv("ATOM_GROUP32_WEIGHT_PRESHUFFLE", raising=False)
    modules.mega._warn_shared_expert_layout.cache_clear()
    yield state
    modules.mega._warn_shared_expert_layout.cache_clear()


def _proj(modules, **overrides):
    """A native 32x32-block FP8 linear as LinearBase sets it up, in the AITER
    types `atom.model_ops.linear` compares against (a real AITER's when
    another test imported it first)."""
    linear = modules.linear
    values = {
        "weight": torch.zeros(64, 64, dtype=torch.uint8),
        "weight_scale": torch.zeros(2, 2, dtype=torch.uint8),
        "bias": None,
        "native_a8_group_rows": 32,
        "runs_bf16": False,
        "quant_type": linear.QuantType.per_1x32,
        "params_dtype": linear.dtypes.fp8,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


class _Expert(torch.nn.Module):
    def __init__(self, modules, gate_up=None, w2=None):
        super().__init__()
        self.own = torch.nn.Parameter(torch.zeros(1))
        self.calls = []
        object.__setattr__(self, "gate_up_proj", gate_up or _proj(modules))
        object.__setattr__(self, "w2", w2 or _proj(modules))

    def forward(self, x):
        self.calls.append(x.shape[0])
        return x * 2


def _layer(modules, **overrides):
    """A FusedMoE holding what the attach decision reads."""
    fused_moe = modules.moe.FusedMoE.__mro__[1]
    layer = object.__new__(fused_moe)
    torch.nn.Module.__init__(layer)
    values = {
        "quant_method": object.__new__(modules.moe.MegaMxfp4MoEMethod),
        "moe_config": SimpleNamespace(a_quant_dtype=None),
        "_comm_fused_moe": None,
        "reduce_results": False,
        "moe_parallel_config": SimpleNamespace(pcp_merge=False, dp_logical_ratio=1),
        "hidden_size": 64,
        "intermediate_size_per_partition": 32,
        "swiglu_limit": 7.0,
    }
    values.update(overrides)
    for name, value in values.items():
        object.__setattr__(layer, name, value)
    return layer


_TARGET = {"is_draft_layer": False, "tp_size": 1, "use_dual_stream": False}


def _attach(modules, layer, expert, **overrides):
    return modules.mega.attach_mega_shared_expert(
        layer, expert, **{**_TARGET, **overrides}
    )


def test_shared_in_carries_x_pair_and_each_weight_in_its_own_argument(modules, env):
    gate_up = _proj(
        modules,
        weight=torch.ones(64, 64, dtype=torch.uint8),
        weight_scale=torch.ones(2, 2, dtype=torch.uint8),
    )
    down = _proj(
        modules,
        weight=torch.full((64, 64), 2, dtype=torch.uint8),
        weight_scale=torch.full((2, 2), 2, dtype=torch.uint8),
    )
    expert, x = _Expert(modules, gate_up=gate_up, w2=down), torch.randn(6, 64)

    shared_in = modules.mega._shared_expert_input(expert, x)
    assert len(env.quantized) == 1
    x_fp8, x_scale = env.quantized[0]
    assert shared_in.x_fp8 is x_fp8 and shared_in.x_scale is x_scale
    assert shared_in.gate_up is gate_up.weight
    assert shared_in.gate_up_scale is gate_up.weight_scale
    assert shared_in.down is down.weight
    assert shared_in.down_scale is down.weight_scale
    assert expert.calls == []


def test_a_target_layer_attaches_without_registering_a_submodule(modules, env):
    layer, expert = _layer(modules), _Expert(modules)
    assert layer._shared_in_expert is None
    assert _attach(modules, layer, expert)
    assert layer._shared_in_expert is expert
    # The shared expert's parameters keep their own names.
    assert "_shared_in_expert" not in layer._modules
    assert [name for name, _ in layer.named_parameters()] == []


@pytest.mark.parametrize("quant", ("a8w4", "a4w4"))
def test_both_quants_attach_and_ask_the_limits_of_their_routes(
    modules, env, monkeypatch, quant
):
    """ATOM_MEGA_MOE_QUANT=a4w4 keeps the shared expert in the routed call: AITER's
    limits are asked for FP4 rows on the small-input route alone (the large-input
    kernel reads the shared expert's own MXFP8 rows with either quant)."""
    monkeypatch.setenv("ATOM_MEGA_MOE_QUANT", quant)
    layer, expert = _layer(modules), _Expert(modules)
    assert _attach(modules, layer, expert)
    assert layer._shared_in_expert is expert
    assert [call.route for call in env.limits] == [
        (False, quant == "a4w4"),
        (True, False),
    ]


_REFUSED = {
    "draft": {"attach": {"is_draft_layer": True}},
    "tp2": {"attach": {"tp_size": 2}},
    "dual stream": {"attach": {"use_dual_stream": True}},
    "no shared expert": {"no_expert": True},
    "standard method": {"standard_method": True},
    "comm-fused": {"layer": {"_comm_fused_moe": object()}},
    "reduce_results": {"layer": {"reduce_results": True}},
    "pcp merge": {
        "layer": {
            "moe_parallel_config": SimpleNamespace(pcp_merge=True, dp_logical_ratio=1)
        }
    },
    "dp logical split": {
        "layer": {
            "moe_parallel_config": SimpleNamespace(pcp_merge=False, dp_logical_ratio=2)
        }
    },
    "sequence parallel": {"sp": True},
}


@pytest.mark.parametrize("case", list(_REFUSED.values()), ids=list(_REFUSED))
def test_other_layers_keep_their_shared_expert(modules, env, case):
    overrides = dict(case.get("layer", {}))
    if case.get("standard_method"):
        overrides["quant_method"] = object.__new__(modules.moe.Mxfp4MoEMethod)
    layer = _layer(modules, **overrides)
    env.sp = case.get("sp", False)
    expert = None if case.get("no_expert") else _Expert(modules)
    assert not _attach(modules, layer, expert, **case.get("attach", {}))
    assert layer._shared_in_expert is None


def test_row_major_weights_are_not_attached_and_warn_once(
    modules, env, monkeypatch, caplog
):
    """ATOM_GROUP32_WEIGHT_PRESHUFFLE=0 keeps the 32x32 weights row-major, which
    AITER would read as preshuffled: the shared expert stays dense."""
    monkeypatch.setenv("ATOM_GROUP32_WEIGHT_PRESHUFFLE", "0")
    with caplog.at_level(logging.WARNING, logger="atom"):
        for _ in range(3):
            layer = _layer(modules)
            assert not _attach(modules, layer, _Expert(modules))
            assert layer._shared_in_expert is None
    warnings = [r for r in caplog.records if "shared_in" in r.getMessage()]
    assert len(warnings) == 1
    assert "row-major" in warnings[0].getMessage()

    monkeypatch.setenv("ATOM_GROUP32_WEIGHT_PRESHUFFLE", "1")
    assert _attach(modules, _layer(modules), _Expert(modules))


@pytest.mark.parametrize(
    "gate_up, w2",
    [
        ({}, {"weight_scale": None}),
        ({"runs_bf16": True}, {}),
        ({"native_a8_group_rows": 1}, {}),
        ({}, {"native_a8_group_rows": None}),
        ({}, {"bias": torch.zeros(64)}),
    ],
    ids=["no scale", "BF16 fallback", "1x32 blocks", "not native group32", "bias"],
)
def test_weights_aiter_cannot_tell_apart_are_not_attached(modules, env, gate_up, w2):
    layer = _layer(modules)
    expert = _Expert(
        modules, gate_up=_proj(modules, **gate_up), w2=_proj(modules, **w2)
    )
    assert not _attach(modules, layer, expert)
    assert layer._shared_in_expert is None


def test_zero_clamp_prevents_attachment_at_construction(modules, env):
    layer = _layer(modules, swiglu_limit=0.0)
    assert not _attach(modules, layer, _Expert(modules))
    assert layer._shared_in_expert is None
    (call,) = env.limits
    assert (call.dims, call.act, call.swiglu_limit, call.weights) == (
        (64, 32),
        "silu",
        0.0,
        None,
    )


@pytest.mark.parametrize("violation", [None, "down holds 4096 x 1 B"])
def test_loaded_weights_past_aiters_limits_detach(modules, env, caplog, violation):
    """Once the weights are loaded, AITER's limits are asked of the shared
    expert's tensors: past them, the layer keeps its shared expert apart."""
    layer, expert = _layer(modules), _Expert(modules)
    assert _attach(modules, layer, expert)
    env.limits.clear()
    env.weight_violation = violation
    with caplog.at_level(logging.WARNING, logger="atom"):
        modules.mega.check_mega_shared_expert(layer, model_dim=64, inter_dim=32)
    gate_up, down = expert.gate_up_proj, expert.w2
    assert len(env.limits) == 2
    for call in env.limits:
        assert (call.dims, call.act, call.swiglu_limit) == ((64, 32), "silu", 7.0)
        assert call.weights == (
            gate_up.weight,
            gate_up.weight_scale,
            down.weight,
            down.weight_scale,
        )
        assert call.device == gate_up.weight.device
    assert (layer._shared_in_expert is None) == (violation is not None)
    warned = [r for r in caplog.records if "shared_in" in r.getMessage()]
    assert len(warned) == (violation is not None)
    # A layer without an attached shared expert has nothing to check.
    env.limits.clear()
    modules.mega.check_mega_shared_expert(_layer(modules), model_dim=64, inter_dim=32)
    assert env.limits == []


def _built_v4_moe(monkeypatch, modules, layer_id, *, alt_stream=None):
    """A V4 `MoE` through its real `__init__`, GEMM / expert modules stubbed,
    recording its `attach_mega_shared_expert` call."""
    v4 = modules.deepseek_v4
    config = SimpleNamespace(
        compilation_config=SimpleNamespace(static_forward_context={})
    )
    monkeypatch.setattr(v4, "get_current_atom_config", lambda: config)
    monkeypatch.setattr(v4, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(v4, "ReplicatedLinear", lambda *a, **k: torch.nn.Module())

    def fused_moe(**kwargs):
        experts = torch.nn.Module()
        experts.num_fused_shared_experts = 0
        experts._comm_fused_moe = None
        experts.allows_concurrent_shared_stream = True
        experts.moe_parallel_config = SimpleNamespace(exchanges_tokens=False)
        return experts

    monkeypatch.setattr(v4, "FusedMoE", fused_moe)
    monkeypatch.setattr(v4, "Expert", lambda *a, **k: torch.nn.Module())
    calls = []
    monkeypatch.setattr(
        v4, "attach_mega_shared_expert", lambda *a, **k: calls.append((a, k))
    )
    args = SimpleNamespace(
        dim=8,
        n_routed_experts=4,
        n_activated_experts=2,
        n_layers=4,
        n_hash_layers=0,
        route_scale=1.0,
        swiglu_limit=7.0,
        quant_config=None,
        n_shared_experts=1,
        moe_inter_dim=16,
        score_func="sqrtsoftplus",
        moe_fp8_activations=False,
        vocab_size=32,
    )
    moe = v4.MoE(
        layer_id, args, prefix=f"model.layers.{layer_id}.ffn", alt_stream=alt_stream
    )
    return moe, calls


class _PairExpert(_Expert):
    def __init__(self, modules):
        super().__init__(modules)
        self.pairs = []

    def forward(self, x, x_fp8=None, x_scale=None):
        self.pairs.append((x_fp8, x_scale))
        return super().forward(x)


def test_the_callers_pair_replaces_the_quantize(modules, env):
    """A pair of x the caller already has (V4.1's FFN seam,
    ``moe_forward_shared_mxfp8``) is what the kernel reads: x is not quantized
    at all."""
    expert, x = _PairExpert(modules), torch.randn(6, 64)
    pair = (x.to(torch.float8_e4m3fn), torch.zeros(6, 2))

    shared_in = modules.mega._shared_expert_input(expert, x, pair)
    assert shared_in.x_fp8 is pair[0] and shared_in.x_scale is pair[1]
    assert env.quantized == []

    # A pair of other rows is not x's: x is quantized as without one.
    other = modules.mega._shared_expert_input(expert, x, (pair[0][:5], pair[1][:5]))
    assert len(env.quantized) == 1 and other.x_fp8 is env.quantized[0][0]
    assert other.x_scale is env.quantized[0][1] and expert.pairs == []


@pytest.mark.parametrize(
    "layer_id, alt_stream, expected",
    [
        (3, None, {"is_draft_layer": False, "use_dual_stream": False}),
        (4, None, {"is_draft_layer": True, "use_dual_stream": False}),
        (3, object(), {"is_draft_layer": False, "use_dual_stream": True}),
    ],
    ids=["target", "draft (layer id past n_layers)", "dual stream"],
)
def test_moe_init_hands_every_condition_to_one_attach_call(
    monkeypatch, modules, layer_id, alt_stream, expected
):
    monkeypatch.setenv("ATOM_DUAL_STREAM_MOE_TOKEN_THRESHOLD", "1024")
    moe, calls = _built_v4_moe(monkeypatch, modules, layer_id, alt_stream=alt_stream)
    assert len(calls) == 1
    (experts, shared_expert), kwargs = calls[0]
    assert experts is moe.experts and shared_expert is moe.shared_experts
    assert kwargs == {"tp_size": 1, **expected}


@pytest.mark.parametrize("quant", ["a8w4", "a4w4"])
@pytest.mark.parametrize(
    "violation", [None, "invalid down weight"], ids=["accept", "reject"]
)
def test_post_load_check_controls_v4_shared_expert(
    modules, env, monkeypatch, violation, quant
):
    """A violation on just the large route keeps the shared MLP separate."""
    monkeypatch.setenv("ATOM_MEGA_MOE_QUANT", quant)
    layer = _layer(
        modules,
        w13_weight=torch.zeros(1, dtype=torch.uint8),
        w2_weight=torch.zeros(1, dtype=torch.uint8),
        w13_bias=None,
        w2_bias=None,
    )
    expert = _Expert(modules)
    assert _attach(modules, layer, expert)
    routes = [(False, quant == "a4w4"), (True, False)]
    assert [call.route for call in env.limits] == routes

    # Skip GPU packing, but go through the same post-load dispatch as the loader.
    monkeypatch.setattr(modules.mega, "build_mega_weights", lambda layer: None)
    method = layer.quant_method
    method.static_input_scales = False
    method.hidden_size = layer.hidden_size
    method.intermediate_size = layer.intermediate_size_per_partition
    env.limits.clear()
    env.weight_violation = violation
    method.process_weights_after_loading(layer)
    assert [call.dims for call in env.limits] == [(64, 32), (64, 32)]
    assert [call.route for call in env.limits] == routes
    assert layer._shared_in_expert is (expert if violation is None else None)

    moe = modules.deepseek_v4.MoE.__new__(modules.deepseek_v4.MoE)
    torch.nn.Module.__init__(moe)
    moe.prefix = "model.layers.3.ffn"
    moe.tp_size = 1
    moe.experts = layer
    moe.shared_experts = expert
    layer.combine_accepts_shared = MagicMock(return_value=False)
    x = torch.ones(4, layer.hidden_size)
    routed = torch.full_like(x, 3.0)
    moe.routed_expert_forward = MagicMock(return_value=(routed, False))
    moe.combine_outputs = MagicMock(wraps=moe.combine_outputs)

    output = moe.single_stream_moe_forward(x)
    if violation is None:
        assert expert.calls == []
        moe.routed_expert_forward.assert_called_once_with(x)
        layer.combine_accepts_shared.assert_not_called()
        moe.combine_outputs.assert_called_once_with(
            routed, None, prefix=f"{moe.prefix}.combine_outputs"
        )
        torch.testing.assert_close(output, routed)
    else:
        assert expert.calls == [x.shape[0]]
        moe.routed_expert_forward.assert_called_once()
        torch.testing.assert_close(output, routed + 2 * x)
