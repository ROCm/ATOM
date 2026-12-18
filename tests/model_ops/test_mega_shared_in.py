# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The shared expert a Mega target layer hands to its routed call (AITER's
``shared_in``, ROCm/aiter#8878).

CPU only, through ``atom_under_stubs``: AITER's ``SharedExpertInput`` is stood
in by its constructor and dense fallback; the GPU kernels are not exercised.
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
    """ROCm/aiter#8878's constructor (with ``w_scale_1x32``) and dense fallback."""

    def __init__(
        self,
        x_fp8,
        x_scale,
        gate_up,
        gate_up_scale,
        down,
        down_scale,
        dense,
        w_scale_1x32=False,
    ):
        self.x_fp8, self.x_scale = x_fp8, x_scale
        self.gate_up, self.gate_up_scale = gate_up, gate_up_scale
        self.down, self.down_scale = down, down_scale
        self.w_scale_1x32 = w_scale_1x32
        self._dense = dense
        self.used_dense = False

    def dense(self):
        self.used_dense = True
        return self._dense()


# AITER's swigluoai_shared_in_layout: MiniMax-M3.1 EP4 / EP8 (world size,
# experts a rank, model dim, intermediate dim).
_M31_LAYOUTS = {(4, 32, 6144, 3072), (8, 16, 6144, 3072)}


@pytest.fixture
def env(modules, monkeypatch):
    """AITER's mega_moe weights module with shared_in, the SwiGLU-OAI shared_in
    layouts, a gfx950 whose group32 weights are preshuffled by default, and a
    recording stand-in of ATOM's MXFP8 quantization."""
    state = SimpleNamespace(quantized=[], sp=False)
    weights = ModuleType("aiter.ops.flydsl.kernels.mega_moe.weights")
    weights.SharedExpertInput = _SharedExpertInput
    # A stand-in order, told apart from the row-major one.
    weights.block_major_shared_scales = lambda scale: scale.flip(0)
    monkeypatch.setitem(sys.modules, weights.__name__, weights)
    shared = ModuleType("aiter.ops.flydsl.kernels.mega_moe.v41_shared_expert")
    shared.swigluoai_shared_in_layout = lambda *layout: layout in _M31_LAYOUTS
    monkeypatch.setitem(sys.modules, shared.__name__, shared)
    monkeypatch.delenv("ATOM_MEGA_MOE_QUANT", raising=False)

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
    modules.mega._warn_no_shared_in.cache_clear()
    yield state
    modules.mega._warn_shared_expert_layout.cache_clear()
    modules.mega._warn_no_shared_in.cache_clear()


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
        "_comm_fused_moe": None,
        "reduce_results": False,
        "moe_parallel_config": SimpleNamespace(pcp_merge=False, dp_logical_ratio=1),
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

    assert torch.equal(shared_in.dense(), x * 2)
    assert shared_in.used_dense and expert.calls == [6]
    assert len(env.quantized) == 1


def test_a_target_layer_attaches_without_registering_a_submodule(modules, env):
    layer, expert = _layer(modules), _Expert(modules)
    assert layer._shared_in_expert is None
    assert _attach(modules, layer, expert)
    assert layer._shared_in_expert is expert
    # The shared expert's parameters keep their own names.
    assert "_shared_in_expert" not in layer._modules
    assert [name for name, _ in layer.named_parameters()] == []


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


def test_an_aiter_without_shared_in_keeps_the_shared_expert_and_warns_once(
    modules, env, monkeypatch, caplog
):
    # An AITER before ROCm/aiter#8878: the weights module has no SharedExpertInput.
    weights = ModuleType("aiter.ops.flydsl.kernels.mega_moe.weights")
    monkeypatch.setitem(sys.modules, weights.__name__, weights)
    with caplog.at_level(logging.WARNING, logger="atom"):
        for _ in range(2):
            layer = _layer(modules)
            assert not _attach(modules, layer, _Expert(modules))
            assert layer._shared_in_expert is None
    assert sum("has no shared_in" in r.getMessage() for r in caplog.records) == 1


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
    ids=["no scale", "BF16 fallback", "mixed blocks", "not native group32", "bias"],
)
def test_weights_aiter_cannot_tell_apart_are_not_attached(modules, env, gate_up, w2):
    layer = _layer(modules)
    expert = _Expert(
        modules, gate_up=_proj(modules, **gate_up), w2=_proj(modules, **w2)
    )
    assert not _attach(modules, layer, expert)
    assert layer._shared_in_expert is None


def _proj_1x32(modules, fill=0):
    """A native 1x32 FP8 linear: one E8M0 scale a weight row and 32-K group."""
    return _proj(
        modules,
        weight=torch.full((64, 64), fill, dtype=torch.uint8),
        weight_scale=torch.arange(128, dtype=torch.uint8).view(64, 2) + fill,
        native_a8_group_rows=1,
    )


def _m31_layer(modules, ep_size=8):
    """MiniMax-M3.1's experts at EP ``ep_size``: 128 of d6144 / i3072,
    SwiGLU-OAI clamped at 7, the checkpoint declaring no activation quant."""
    method = object.__new__(modules.moe.MegaMxfp4MoEMethod)
    method.moe = SimpleNamespace(checkpoint_a_quant_dtype=None)
    method.hidden_size, method.intermediate_size = 6144, 3072
    return _layer(
        modules,
        quant_method=method,
        activation=importlib.import_module("aiter").ActivationType.Swiglu,
        swiglu_limit=7.0,
        global_num_experts=128,
        moe_parallel_config=SimpleNamespace(
            pcp_merge=False, dp_logical_ratio=1, ep_size=ep_size
        ),
    )


class _M3Expert(torch.nn.Module):
    """MiniMax-M3's shared MLP: ``gate_up_proj`` / ``down_proj``, 1x32."""

    def __init__(self, modules):
        super().__init__()
        object.__setattr__(self, "gate_up_proj", _proj_1x32(modules, 1))
        object.__setattr__(self, "down_proj", _proj_1x32(modules, 2))

    def forward(self, x):
        return x * 2


@pytest.mark.parametrize(
    "gfx, block_major, quant, ep_size, attached",
    [
        ("gfx950", True, "auto", 8, True),
        ("gfx950", True, "auto", 4, True),
        ("gfx1250", True, "auto", 8, False),
        ("gfx950", False, "auto", 8, False),
        ("gfx950", True, "a4w4", 8, False),
        ("gfx950", True, "auto", 2, False),
    ],
    ids=["EP8", "EP4", "shuffled scales", "aiter without 1x32", "a4w4", "EP2"],
)
def test_a_1x32_shared_expert_attaches_where_the_small_input_kernel_computes_it(
    modules, env, monkeypatch, gfx, block_major, quant, ep_size, attached
):
    """AITER's SwiGLU-OAI shared tiles: gfx950's row-major 1x32 scales in
    AITER's block-major order, A8W4, and the M3.1 EP4 / EP8 layouts."""
    monkeypatch.setattr(
        importlib.import_module("aiter.jit.utils.chip_info"), "get_gfx", lambda: gfx
    )
    if not block_major:
        weights = sys.modules["aiter.ops.flydsl.kernels.mega_moe.weights"]
        monkeypatch.delattr(weights, "block_major_shared_scales")
    monkeypatch.setenv("ATOM_MEGA_MOE_QUANT", quant)
    layer, expert = _m31_layer(modules, ep_size), _M3Expert(modules)
    assert _attach(modules, layer, expert) is attached
    assert (layer._shared_in_expert is expert) is attached


def test_1x32_scales_go_block_major_once_and_in_place(modules, env):
    """post_load makes AITER's order of both scales; a later load rewrites the
    same tensors, which shared_in passes with ``w_scale_1x32``."""
    layer, expert = _m31_layer(modules), _M3Expert(modules)
    modules.mega.prepare_mega_shared_scales(layer)  # nothing attached
    assert layer._shared_in_scales_1x32 is None
    assert _attach(modules, layer, expert)
    modules.mega.prepare_mega_shared_scales(layer)
    held = layer._shared_in_scales_1x32
    for scale, proj in zip(held, (expert.gate_up_proj, expert.down_proj)):
        assert torch.equal(scale, proj.weight_scale.flip(0))

    expert.down_proj.weight_scale += 10
    modules.mega.prepare_mega_shared_scales(layer)
    assert all(a is b for a, b in zip(layer._shared_in_scales_1x32, held))
    assert torch.equal(held[1], expert.down_proj.weight_scale.flip(0))

    x = torch.randn(6, 64)
    shared_in = modules.mega._shared_expert_input(expert, x, None, held)
    assert shared_in.w_scale_1x32
    assert shared_in.gate_up is expert.gate_up_proj.weight
    assert shared_in.down is expert.down_proj.weight
    assert shared_in.gate_up_scale is held[0] and shared_in.down_scale is held[1]
    assert torch.equal(shared_in.dense(), x * 2)


def test_an_attached_layer_folds_the_routed_scale_into_its_routing(
    modules, monkeypatch
):
    """The routed call returns routed + shared, so a sigmoid router writes the
    routed scale into the top-k weights (as with a fused shared expert)."""
    moe = modules.moe
    scales = []

    def topk_gating(weights, ids, logits, bias, renormalize, scale, **_kw):
        scales.append(scale)

    monkeypatch.setattr(moe, "topk_gating", topk_gating)
    monkeypatch.setattr(moe, "pass_scheduled_tokens_gpu", lambda rows: None)
    layer = _layer(
        modules,
        use_grouped_topk=False,
        top_k=2,
        renormalize=True,
        topk_group=None,
        num_expert_group=None,
        custom_routing_function=None,
        scoring_func="sigmoid",
        e_score_correction_bias=None,
        shared_expert_scoring_func=None,
        routed_scaling_factor=2.0,
    )
    x, logits = torch.zeros(3, 8), torch.zeros(3, 4)
    moe._select_logical(layer, x, logits, 4, 0)
    object.__setattr__(layer, "_shared_in_expert", _Expert(modules))
    moe._select_logical(layer, x, logits, 4, 0)
    assert scales == [1.0, 2.0]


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
    ``moe_forward_shared_mxfp8``) is what the kernel and the dense run read:
    x is not quantized at all."""
    expert, x = _PairExpert(modules), torch.randn(6, 64)
    pair = (x.to(torch.float8_e4m3fn), torch.zeros(6, 2))

    shared_in = modules.mega._shared_expert_input(expert, x, pair)
    assert shared_in.x_fp8 is pair[0] and shared_in.x_scale is pair[1]
    assert torch.equal(shared_in.dense(), x * 2)
    assert expert.pairs == [pair] and env.quantized == []

    # A pair of other rows is not x's: x is quantized as without one.
    other = modules.mega._shared_expert_input(expert, x, (pair[0][:5], pair[1][:5]))
    assert len(env.quantized) == 1 and other.x_fp8 is env.quantized[0][0]
    other.dense()
    assert expert.pairs[-1] == (None, None)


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


def test_an_attached_layer_never_runs_its_shared_expert_itself(modules):
    """The routed call returns routed + shared: the forward neither calls the
    shared expert nor adds a shared output."""
    moe = modules.deepseek_v4.MoE.__new__(modules.deepseek_v4.MoE)
    torch.nn.Module.__init__(moe)
    x, routed, combined = torch.randn(4, 8), torch.randn(4, 8), torch.randn(4, 8)
    shared_expert = MagicMock(side_effect=AssertionError("ran"))
    experts = MagicMock()
    experts._shared_in_expert = shared_expert
    for name, value in {
        "prefix": "model.layers.3.ffn",
        "shared_experts": shared_expert,
        "experts": experts,
        "routed_expert_forward": MagicMock(return_value=(routed, False)),
        "combine_outputs": MagicMock(return_value=combined),
    }.items():
        object.__setattr__(moe, name, value)

    assert modules.deepseek_v4.MoE.single_stream_moe_forward(moe, x) is combined
    shared_expert.assert_not_called()
    moe.routed_expert_forward.assert_called_once_with(x)
    moe.combine_outputs.assert_called_once_with(
        routed, None, prefix="model.layers.3.ffn.combine_outputs"
    )
    experts.combine_accepts_shared.assert_not_called()
