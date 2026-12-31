# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A layer's shared expert run inside its gfx1250 MegaMoE call
(ATOM_MEGA_LOCAL_SHARED_EXPERT, ROCm/aiter#7345).

CPU only, through ``atom_under_stubs``: AITER's ``SharedExperts`` is stood in by
its constructor's checks and its two shuffles by their permutations; the GPU
kernels are not exercised.
"""

import importlib
import logging
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from aiter_stub import atom_under_stubs

HIDDEN, INTER = 256, 128
FP8 = torch.float8_e4m3fn


@pytest.fixture(scope="module")
def modules():
    with atom_under_stubs() as load:
        yield SimpleNamespace(
            linear=load("atom.model_ops.linear"),
            moe=load("atom.model_ops.moe"),
            shared=load("atom.model_ops.fused_moe.mori_v2_shared_expert"),
            mv2=load("atom.model_ops.fused_moe.mori_v2_prepare_finalize"),
            deepseek_v4=load("atom.models.deepseek_v4"),
        )


def _tile(w):
    """``shuffle_weight(w, layout=(16, 16))`` of one FP8 matrix."""
    n, k = w.shape
    tiles = w.view(torch.uint8).view(n // 16, 16, k // 16, 16)
    return tiles.permute(0, 2, 1, 3).reshape(n, k).view(w.dtype)


def _n32k4(scale):
    """``shuffle_mxfp8_bpreshuffle_scale`` on gfx1250."""
    n, k = scale.shape
    return scale.view(n // 32, 32, k // 4, 4).permute(0, 2, 1, 3).reshape(n, k)


class _SharedExperts:
    """ROCm/aiter#7345's constructor: the shapes and dtypes it checks."""

    def __init__(self, x, x_scale, w1, w1_scale, w2, w2_scale):
        rows = x.shape[0]
        assert rows > 0
        for tensor, shape, dtype in (
            (x, (rows, HIDDEN), FP8),
            (x_scale, (rows, HIDDEN // 32), torch.uint8),
            (w1, (1, 2 * INTER, HIDDEN), FP8),
            (w1_scale, (1, 2 * INTER, HIDDEN // 32), torch.uint8),
            (w2, (1, HIDDEN, INTER), FP8),
            (w2_scale, (1, HIDDEN, INTER // 32), torch.uint8),
        ):
            assert (tuple(tensor.shape), tensor.dtype) == (shape, dtype)
            assert tensor.is_contiguous()
        self.x, self.x_scale = x, x_scale
        self.w1, self.w1_scale, self.w2, self.w2_scale = w1, w1_scale, w2, w2_scale


class _Mega:
    def forward(self, hidden_states, shared_add=None, shared_experts=None):
        """ROCm/aiter#7345's argument."""


class _OlderMega:
    def forward(self, hidden_states, shared_add=None):
        """Before it."""


@pytest.fixture
def env(modules, monkeypatch):
    state = SimpleNamespace(quantized=[], sp=False, gfx="gfx1250", mega=_Mega)

    def module(name, **names):
        stand_in = ModuleType(name)
        vars(stand_in).update(names)
        monkeypatch.setitem(sys.modules, name, stand_in)
        return stand_in

    state.aiter_mega = module(
        "aiter.ops.flydsl.kernels.mega_moe_gfx1250", MegaMoEGfx1250=_Mega
    )
    module("aiter.ops.flydsl.shared_expert", SharedExperts=_SharedExperts)
    module(
        "aiter.ops.shuffle",
        shuffle_weight=lambda w, layout: _tile(w),
        shuffle_mxfp8_bpreshuffle_scale=_n32k4,
    )

    def quantize_fp8(x):
        pair = (x.to(FP8), torch.zeros(x.shape[0], HIDDEN // 32, dtype=torch.uint8))
        state.quantized.append(pair)
        return pair

    module("atom.model_ops.blockscale", quantize_fp8=quantize_fp8)
    monkeypatch.setattr("atom.distributed.ulysses_sp.sp_is_enabled", lambda: state.sp)
    chip_info = importlib.import_module("aiter.jit.utils.chip_info")
    monkeypatch.setattr(chip_info, "get_gfx_runtime", lambda: state.gfx)
    monkeypatch.delenv("ATOM_GROUP32_WEIGHT_PRESHUFFLE", raising=False)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setenv("ATOM_MEGA_LOCAL_SHARED_EXPERT", "1")
    monkeypatch.setenv("ATOM_MORI_V2", "1")
    monkeypatch.setenv("ATOM_MEGA_STAGE1_FUSED", "1")
    monkeypatch.setenv("ATOM_MEGA_STAGE2_FUSED", "1")
    monkeypatch.setattr(modules.mv2, "MEGA_DISPATCH_WIRE", "fp4")
    caches = (
        modules.shared._aiter_runs_shared_experts,
        modules.shared._log_once,
        modules.shared._log_active,
    )
    for cached in caches:
        cached.cache_clear()
    yield state
    for cached in caches:
        cached.cache_clear()


def _proj(modules, n, k, seed=0, **overrides):
    """A native 32x32-block FP8 linear after its load: random weight bytes in
    the 16x16 preshuffle, one random scale a block; ``rows`` is the weight
    before the shuffle."""
    generator = torch.Generator().manual_seed(seed)
    rows = torch.randint(0, 256, (n, k), dtype=torch.uint8, generator=generator)
    scale = torch.randint(
        1, 255, (n // 32, k // 32), dtype=torch.uint8, generator=generator
    )
    values = {
        "rows": rows,
        "weight": torch.nn.Parameter(_tile(rows).view(FP8), requires_grad=False),
        "weight_scale": torch.nn.Parameter(scale, requires_grad=False),
        "bias": None,
        "native_a8_group_rows": 32,
        "runs_bf16": False,
        "quant_type": modules.linear.QuantType.per_1x32,
        "params_dtype": modules.linear.dtypes.fp8,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def _expert(modules, gate_up=None, w2=None, swiglu_limit=10.0):
    return SimpleNamespace(
        gate_up_proj=_proj(modules, 2 * INTER, HIDDEN, 1, **(gate_up or {})),
        w2=_proj(modules, HIDDEN, INTER, 2, **(w2 or {})),
        swiglu_limit=swiglu_limit,
    )


def _layer(modules, method=None, **overrides):
    """A FusedMoE holding what the attach decision reads."""
    moe = modules.moe
    layer = object.__new__(moe.FusedMoE.__mro__[1])
    torch.nn.Module.__init__(layer)
    quant_method = object.__new__(moe.Mxfp4MoEMethod)
    vars(quant_method).update({"use_triton": False, "use_triton_ep": False})
    vars(quant_method).update(method or {})
    values = {
        "quant_method": quant_method,
        "moe_config": SimpleNamespace(use_mori_kernels=True),
        "_comm_fused_moe": None,
        "reduce_results": False,
        "moe_parallel_config": SimpleNamespace(pcp_merge=False, dp_logical_ratio=1),
        "activation": moe.ActivationType.Silu,
        "swiglu_limit": 10.0,
    }
    values.update(overrides)
    for name, value in values.items():
        object.__setattr__(layer, name, value)
    return layer


def _attach(modules, layer, expert, is_draft_layer=False, tp_size=1):
    return modules.shared.attach_mori_shared_expert(
        layer, expert, is_draft_layer=is_draft_layer, tp_size=tp_size
    )


def _attached(modules):
    layer, expert = _layer(modules), _expert(modules)
    assert _attach(modules, layer, expert)
    return layer, expert


def test_packing_keeps_every_value_and_scale(modules, env):
    """Element by element: row 2i of w1 is gate row i, row 2i + 1 up row i, each
    under the scale of the 32x32 block it came from."""
    expert = _expert(modules)
    packed = modules.shared.pack_shared_weights(expert)
    gate_up, down = expert.gate_up_proj, expert.w2

    source = torch.arange(2 * INTER).view(2, INTER).t().flatten()
    assert source[:4].tolist() == [0, INTER, 1, INTER + 1]
    assert torch.equal(packed.w1[0].view(torch.uint8), _tile(gate_up.rows[source]))
    assert torch.equal(
        packed.w1_scale[0], _n32k4(gate_up.weight_scale[source // 32].contiguous())
    )
    rows = torch.arange(HIDDEN)
    assert torch.equal(packed.w2_scale[0], _n32k4(down.weight_scale[rows // 32]))
    # w2 itself is not copied.
    assert packed.w2.data_ptr() == down.weight.data_ptr()


def test_a_target_layer_attaches_without_registering_a_submodule(modules, env):
    layer, expert = _attached(modules)
    assert layer._shared_in_expert is expert
    assert "_shared_in_expert" not in layer._modules
    assert [name for name, _ in layer.named_parameters()] == []


def test_off_by_default(modules, env, monkeypatch, caplog):
    monkeypatch.delenv("ATOM_MEGA_LOCAL_SHARED_EXPERT")
    with caplog.at_level(logging.WARNING, logger="atom"):
        assert not _attach(modules, _layer(modules), _expert(modules))
    assert not caplog.records


_REFUSED = {
    "tp2": ({"attach": {"tp_size": 2}}, "TP 1"),
    "gfx950": ({"gfx": "gfx950"}, "gfx1250"),
    "no mori v2": ({"environ": {"ATOM_MORI_V2": "0"}}, "ATOM_MORI_V2"),
    "no mori kernels": (
        {"layer": {"moe_config": SimpleNamespace(use_mori_kernels=False)}},
        "ATOM_MORI_V2",
    ),
    "staged dispatch": (
        {"environ": {"ATOM_MEGA_STAGE1_FUSED": "0"}},
        "ATOM_MEGA_STAGE1_FUSED",
    ),
    "staged combine": (
        {"environ": {"ATOM_MEGA_STAGE2_FUSED": "0"}},
        "ATOM_MEGA_STAGE2_FUSED",
    ),
    "fp8 wire": (
        {"wire": "fp8"},
        "MEGA_DISPATCH_WIRE",
    ),
    "bf16 wire": (
        {"wire": "bf16"},
        "MEGA_DISPATCH_WIRE",
    ),
    "triton": ({"method": {"use_triton": True}}, "Triton"),
    "triton ep": ({"method": {"use_triton_ep": True}}, "Triton"),
    "comm-fused": ({"layer": {"_comm_fused_moe": object()}}, "comm-fused"),
    "sequence parallel": ({"sp": True}, "sequence-parallel"),
    "reduce_results": ({"layer": {"reduce_results": True}}, "reduced"),
    "clamp": ({"layer": {"swiglu_limit": 7.0}}, "clamp"),
    "bf16 fallback": ({"expert": {"w2": {"runs_bf16": True}}}, "BF16"),
    "1x32 blocks": (
        {"expert": {"gate_up": {"native_a8_group_rows": 1}}},
        "32x32-block",
    ),
    "older aiter": ({"mega": _OlderMega}, "aiter#7345"),
}


@pytest.mark.parametrize("case, reason", list(_REFUSED.values()), ids=list(_REFUSED))
def test_refused_layers_keep_their_shared_expert_and_warn_once(
    modules, env, monkeypatch, caplog, case, reason
):
    for name, value in case.get("environ", {}).items():
        monkeypatch.setenv(name, value)
    if "wire" in case:
        monkeypatch.setattr(modules.mv2, "MEGA_DISPATCH_WIRE", case["wire"])
    env.gfx, env.sp = case.get("gfx", env.gfx), case.get("sp", False)
    env.aiter_mega.MegaMoEGfx1250 = case.get("mega", _Mega)
    with caplog.at_level(logging.WARNING, logger="atom"):
        for _ in range(2):
            layer = _layer(modules, case.get("method"), **case.get("layer", {}))
            expert = _expert(modules, **case.get("expert", {}))
            assert not _attach(modules, layer, expert, **case.get("attach", {}))
            assert layer._shared_in_expert is None
    (record,) = caplog.records
    assert reason in record.getMessage()


def test_other_methods_and_activations_are_refused(modules, env):
    mega = object.__new__(modules.moe.MegaMxfp4MoEMethod)
    assert not _attach(modules, _layer(modules, quant_method=mega), _expert(modules))
    situ = _layer(modules, activation=modules.moe.ActivationType.Situv2)
    assert not _attach(modules, situ, _expert(modules))


def test_draft_layers_and_layers_without_a_shared_expert_are_silent(
    modules, env, caplog
):
    with caplog.at_level(logging.WARNING, logger="atom"):
        assert not _attach(
            modules, _layer(modules), _expert(modules), is_draft_layer=True
        )
        assert not _attach(modules, _layer(modules), None)
    assert not caplog.records


def test_a_call_quantizes_x_or_reads_the_callers_pair(modules, env):
    layer, _ = _attached(modules)
    x = torch.randn(6, HIDDEN)
    first = modules.shared.local_shared_experts(layer, x)
    assert len(env.quantized) == 1 and torch.equal(
        first.x.view(torch.uint8), env.quantized[0][0].view(torch.uint8)
    )

    ubatching = importlib.import_module("atom.utils.tbo.ubatching")
    pair = (x.to(FP8), torch.ones(6, HIDDEN // 32, dtype=torch.uint8))
    pairs = {ubatching.tbo_current_ubatch_id(): pair}
    object.__setattr__(layer, "_mega_shared_x_mxfp8", pairs)
    second = modules.shared.local_shared_experts(layer, x)
    assert len(env.quantized) == 1
    assert second.x.data_ptr() == pair[0].data_ptr()
    assert second.x_scale.data_ptr() == pair[1].data_ptr()
    # The weights are packed once.
    assert second.w1.data_ptr() == first.w1.data_ptr()

    # A pair of other rows is not x's.
    modules.shared.local_shared_experts(layer, x[:5])
    assert len(env.quantized) == 2


def test_an_empty_rank_and_a_plain_layer_pass_nothing(modules, env):
    layer, _ = _attached(modules)
    assert modules.shared.local_shared_experts(layer, torch.empty(0, HIDDEN)) is None
    plain = _layer(modules)
    assert modules.shared.local_shared_experts(plain, torch.ones(2, HIDDEN)) is None


def test_packing_inside_a_graph_capture_is_refused(modules, env, monkeypatch):
    layer, _ = _attached(modules)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    with pytest.raises(RuntimeError, match="before graph capture"):
        modules.shared.local_shared_experts(layer, torch.randn(2, HIDDEN))


def test_a_weight_update_rewrites_the_packed_copies_in_place(modules, env):
    layer, expert = _attached(modules)
    modules.shared.refresh_shared_weights(layer)  # nothing packed yet
    x = torch.randn(2, HIDDEN)
    held = modules.shared.local_shared_experts(layer, x)
    names = ("w1", "w1_scale", "w2", "w2_scale")
    addresses = [getattr(held, name).data_ptr() for name in names]

    other = _expert(modules)
    other.gate_up_proj = _proj(modules, 2 * INTER, HIDDEN, 11)
    other.w2 = _proj(modules, HIDDEN, INTER, 12)
    for name in ("gate_up_proj", "w2"):
        for tensor in ("weight", "weight_scale"):
            new = getattr(getattr(other, name), tensor).data
            getattr(getattr(expert, name), tensor).data.copy_(new)

    moe = modules.deepseek_v4.MoE.__new__(modules.deepseek_v4.MoE)
    torch.nn.Module.__init__(moe)
    moe.experts = layer
    moe.after_weight_update()
    after = modules.shared.local_shared_experts(layer, x)
    fresh = modules.shared.pack_shared_weights(other)
    assert [getattr(after, name).data_ptr() for name in names] == addresses
    for name in names:
        assert torch.equal(
            getattr(after, name).view(torch.uint8),
            getattr(fresh, name).view(torch.uint8),
        ), name


def test_only_the_mori_method_passes_the_shared_expert(modules, env):
    layer, _ = _attached(modules)
    x = torch.randn(2, HIDDEN)
    kwargs = layer.quant_method._routed_call_shared_expert(layer, x)
    assert isinstance(kwargs["shared_experts"], _SharedExperts)
    empty = layer.quant_method._routed_call_shared_expert(layer, x[:0])
    assert empty == {}
    mega = object.__new__(modules.moe.MegaMxfp4MoEMethod)
    assert mega._routed_call_shared_expert(layer, x) == {}


def _kernel(modules, mega):
    kernel = object.__new__(modules.mv2.MoriV2ModularKernel)
    kernel.prepare_finalize = SimpleNamespace(
        mega=mega, combine_wire_for_step=lambda: "bf16"
    )
    return kernel


@pytest.mark.parametrize("other", ["shared_add", "triton_experts"])
def test_the_kernel_refuses_a_second_shared_source(modules, env, other):
    kwargs = (
        {"shared_add": torch.zeros(1)}
        if other == "shared_add"
        else {"moe_extra_args": {"triton_experts": object()}}
    )
    mega = MagicMock()
    with pytest.raises(RuntimeError, match="shared expert"):
        _kernel(modules, mega).forward(
            hidden_states=torch.zeros(1, 1),
            w1=None,
            w2=None,
            topk_weights=None,
            topk_ids=None,
            shared_experts=object(),
            **kwargs,
        )
    mega.assert_not_called()


@pytest.mark.parametrize("attached", [True, False])
def test_an_attached_layer_takes_no_side_stream(modules, env, monkeypatch, attached):
    """V4's real ``MoE.__init__``, its GEMM / expert modules stubbed."""
    v4 = modules.deepseek_v4
    config = SimpleNamespace(
        compilation_config=SimpleNamespace(static_forward_context={})
    )
    monkeypatch.setenv("ATOM_DUAL_STREAM_MOE_TOKEN_THRESHOLD", "1024")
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
    monkeypatch.setattr(v4, "attach_mega_shared_expert", lambda *a, **k: False)
    calls = []

    def attach(*args, **kwargs):
        calls.append((args, kwargs))
        return attached

    monkeypatch.setattr(v4, "attach_mori_shared_expert", attach)
    args = SimpleNamespace(
        dim=8,
        n_routed_experts=4,
        n_activated_experts=2,
        n_layers=4,
        n_hash_layers=0,
        route_scale=1.0,
        swiglu_limit=10.0,
        quant_config=None,
        n_shared_experts=1,
        moe_inter_dim=16,
        score_func="sqrtsoftplus",
        moe_fp8_activations=False,
        vocab_size=32,
    )
    moe = v4.MoE(3, args, prefix="model.layers.3.ffn", alt_stream=object())
    (((experts, shared), kwargs),) = calls
    assert experts is moe.experts and shared is moe.shared_experts
    assert kwargs == {"is_draft_layer": False, "tp_size": 1}
    assert bool(moe._use_dual_stream) is not attached
