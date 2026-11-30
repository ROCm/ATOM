# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The shared expert a Mega target layer hands to its routed call (AITER's
``shared_in``, ROCm/aiter#8491).

CPU only: AITER's ``SharedExpertInput`` and ``MegaMoEV2.forward(shared_in=)``
are stood in by the part of their contract ATOM relies on (it reads ``x_fp8`` /
``x_scale`` only for a call it fuses and calls ``dense()`` otherwise); the GPU
kernels are not exercised here.
"""

import logging
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from import_guard import skip_if_dependency_missing

try:
    # aiter/triton absent under bare non-GPU pytest
    from aiter import QuantType, dtypes

    import atom.model_ops.moe as moe_mod
    from atom.model_ops.fused_moe import flydsl_mega_experts as mega
    from atom.models import deepseek_v4
except ImportError as exc:
    skip_if_dependency_missing(exc, "requires full atom import env")


class _SharedExpertInput:
    """ROCm/aiter#8491's constructor and dense fallback."""

    def __init__(self, x_fp8, x_scale, gate_up, gate_up_scale, down, down_scale, dense):
        self.x_fp8, self.x_scale = x_fp8, x_scale
        self.gate_up, self.gate_up_scale = gate_up, gate_up_scale
        self.down, self.down_scale = down, down_scale
        self._dense = dense
        self.used_dense = False

    def dense(self):
        self.used_dense = True
        return self._dense()


class _MegaMoEV2:
    def forward(self, x, wts, ids, *, mask_invalid_slots, max_tokens, shared_in=None):
        raise AssertionError("not called")


class _MegaMoEV2WithoutSharedIn:
    def forward(self, x, wts, ids, *, mask_invalid_slots, max_tokens):
        raise AssertionError("not called")


@pytest.fixture
def aiter_weights(monkeypatch):
    """AITER's mega_moe package, with or without shared_in, a gfx950 whose
    group32 weights are preshuffled by default, and a counted stand-in of
    ATOM's MXFP8 quantization."""
    state = SimpleNamespace(quantized=0)

    def install(with_shared_in=True, forward_takes_shared_in=True):
        module = ModuleType("aiter.ops.flydsl.kernels.mega_moe.weights")
        if with_shared_in:
            module.SharedExpertInput = _SharedExpertInput
        package = ModuleType("aiter.ops.flydsl.kernels.mega_moe")
        package.weights = module
        package.MegaMoEV2 = (
            _MegaMoEV2 if forward_takes_shared_in else _MegaMoEV2WithoutSharedIn
        )
        monkeypatch.setitem(sys.modules, "aiter.ops.flydsl.kernels.mega_moe", package)
        monkeypatch.setitem(sys.modules, module.__name__, module)
        mega._shared_expert_input_cls.cache_clear()

    def quantize_fp8(x):
        state.quantized += 1
        return x.to(torch.float8_e4m3fn), torch.zeros(x.shape[0], x.shape[1] // 32)

    blockscale = ModuleType("atom.model_ops.blockscale")
    blockscale.quantize_fp8 = quantize_fp8
    monkeypatch.setitem(sys.modules, "atom.model_ops.blockscale", blockscale)
    state.sp = False
    monkeypatch.setattr("atom.distributed.ulysses_sp.sp_is_enabled", lambda: state.sp)
    monkeypatch.setattr("aiter.jit.utils.chip_info.get_gfx", lambda: "gfx950")
    monkeypatch.delenv("ATOM_GROUP32_WEIGHT_PRESHUFFLE", raising=False)
    state.install = install
    mega._warn_shared_expert_layout.cache_clear()
    yield state
    mega._shared_expert_input_cls.cache_clear()
    mega._warn_shared_expert_layout.cache_clear()


def _proj(**overrides):
    """A native 32x32-block FP8 linear as LinearBase leaves it after the load."""
    values = {
        "weight": torch.zeros(64, 64, dtype=torch.uint8),
        "weight_scale": torch.zeros(2, 2, dtype=torch.uint8),
        "bias": None,
        "native_a8_group_rows": 32,
        "runs_bf16": False,
        "quant_type": QuantType.per_1x32,
        "params_dtype": dtypes.fp8,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


class _Expert:
    def __init__(self, gate_up=None, w2=None):
        self.calls = []
        self.gate_up_proj = gate_up or _proj()
        self.w2 = w2 or _proj()

    def __call__(self, x):
        self.calls.append(x.shape[0])
        return x * 2


def _layer(**overrides):
    values = {
        "quant_method": object.__new__(moe_mod.MegaMxfp4MoEMethod),
        "_comm_fused_moe": None,
        "reduce_results": False,
        "moe_parallel_config": SimpleNamespace(pcp_merge=False, dp_logical_ratio=1),
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def test_x_is_quantized_only_when_the_kernel_reads_it(aiter_weights):
    aiter_weights.install()
    expert, x = _Expert(), torch.randn(6, 64)

    fused = mega._shared_expert_input(expert, x)
    assert aiter_weights.quantized == 0
    x_fp8, x_scale = fused.x_fp8, fused.x_scale
    assert fused.x_fp8 is x_fp8 and fused.x_scale is x_scale
    assert aiter_weights.quantized == 1 and expert.calls == []

    unfused = mega._shared_expert_input(expert, x)
    assert torch.equal(unfused.dense(), x * 2)
    assert unfused.used_dense and expert.calls == [6]
    assert aiter_weights.quantized == 1


def test_attached_only_on_a_mega_layer_every_routed_call_reaches(aiter_weights):
    aiter_weights.install()
    expert = _Expert()
    layer = _layer()
    assert mega.attach_mega_shared_expert(layer, expert)
    assert layer._mega_shared_expert is expert

    refused = {
        "standard method": _layer(quant_method=object.__new__(moe_mod.Mxfp4MoEMethod)),
        "comm-fused": _layer(_comm_fused_moe=object()),
        "reduce_results": _layer(reduce_results=True),
        "pcp merge": _layer(
            moe_parallel_config=SimpleNamespace(pcp_merge=True, dp_logical_ratio=1)
        ),
        "dp logical split": _layer(
            moe_parallel_config=SimpleNamespace(pcp_merge=False, dp_logical_ratio=2)
        ),
    }
    for name, layer in refused.items():
        assert not mega.attach_mega_shared_expert(layer, expert), name
        assert not hasattr(layer, "_mega_shared_expert"), name

    aiter_weights.sp = True
    layer = _layer()
    assert not mega.attach_mega_shared_expert(layer, expert)
    assert not hasattr(layer, "_mega_shared_expert")


@pytest.mark.parametrize(
    "aiter",
    [
        {"with_shared_in": False},
        {"forward_takes_shared_in": False},
    ],
    ids=["no SharedExpertInput", "forward without shared_in"],
)
def test_aiter_without_shared_in_keeps_the_shared_expert_apart(aiter_weights, aiter):
    aiter_weights.install(**aiter)
    layer = _layer()
    assert mega._shared_expert_input_cls() is None
    assert not mega.attach_mega_shared_expert(layer, _Expert())
    assert not hasattr(layer, "_mega_shared_expert")


def test_row_major_weights_are_not_attached_and_warn_once(
    aiter_weights, monkeypatch, caplog
):
    """ATOM_GROUP32_WEIGHT_PRESHUFFLE=0 keeps the 32x32 weights row-major, which
    AITER would read as preshuffled: the shared expert stays dense."""
    aiter_weights.install()
    monkeypatch.setenv("ATOM_GROUP32_WEIGHT_PRESHUFFLE", "0")
    with caplog.at_level(logging.WARNING, logger="atom"):
        for _ in range(3):
            layer = _layer()
            assert not mega.attach_mega_shared_expert(layer, _Expert())
            assert not hasattr(layer, "_mega_shared_expert")
    warnings = [r for r in caplog.records if "shared_in" in r.getMessage()]
    assert len(warnings) == 1
    assert "row-major" in warnings[0].getMessage()

    monkeypatch.setenv("ATOM_GROUP32_WEIGHT_PRESHUFFLE", "1")
    assert mega.attach_mega_shared_expert(_layer(), _Expert())


@pytest.mark.parametrize(
    "gate_up, w2",
    [
        ({}, {"weight_scale": None}),
        ({"runs_bf16": True}, {}),
        ({"native_a8_group_rows": 1}, {}),
        ({}, {"native_a8_group_rows": None}),
        ({}, {"bias": torch.zeros(64)}),
        ({}, {"weight": torch.zeros(64, 64)}),
    ],
    ids=[
        "no scale",
        "BF16 fallback",
        "1x32 blocks",
        "not native group32",
        "bias",
        "BF16 weight",
    ],
)
def test_weights_aiter_cannot_read_are_not_attached(aiter_weights, gate_up, w2):
    aiter_weights.install()
    layer = _layer()
    expert = _Expert(gate_up=_proj(**gate_up), w2=_proj(**w2))
    assert not mega.attach_mega_shared_expert(layer, expert)
    assert not hasattr(layer, "_mega_shared_expert")


def _v4_moe(**overrides):
    moe = deepseek_v4.MoE.__new__(deepseek_v4.MoE)
    torch.nn.Module.__init__(moe)
    values = {
        "prefix": "model.layers.3.ffn",
        "shared_experts": _Expert(),
        "experts": _layer(),
        "is_draft_layer": False,
        "tp_size": 1,
        "_use_dual_stream": False,
        "_use_comm_fused_dispatch": False,
    }
    values.update(overrides)
    for name, value in values.items():
        object.__setattr__(moe, name, value)
    return moe


def test_a_target_layer_hands_its_shared_expert_to_the_routed_call(aiter_weights):
    aiter_weights.install()
    moe = _v4_moe()
    assert moe._hand_shared_expert_to_routed()
    assert moe.experts._mega_shared_expert is moe.shared_experts


@pytest.mark.parametrize(
    "overrides",
    [
        {"is_draft_layer": True},
        {"tp_size": 2},
        {"_use_dual_stream": True},
        {"_use_comm_fused_dispatch": True},
        {"shared_experts": None},
    ],
    ids=["draft", "tp2", "dual stream", "comm-fused dispatch", "no shared expert"],
)
def test_other_layers_keep_their_shared_expert(aiter_weights, overrides):
    aiter_weights.install()
    moe = _v4_moe(**overrides)
    assert not moe._hand_shared_expert_to_routed()
    assert not hasattr(moe.experts, "_mega_shared_expert")


def test_an_attached_layer_never_runs_its_shared_expert_itself():
    """The routed call returns routed + shared: the forward neither calls the
    shared expert nor adds a shared output."""
    moe = _v4_moe()
    moe._shared_in_routed = True
    x, routed, combined = torch.randn(4, 8), torch.randn(4, 8), torch.randn(4, 8)
    object.__setattr__(
        moe, "shared_experts", MagicMock(side_effect=AssertionError("ran"))
    )
    object.__setattr__(moe, "experts", MagicMock())
    moe.routed_expert_forward = MagicMock(return_value=(routed, False))
    moe.combine_outputs = MagicMock(return_value=combined)

    assert deepseek_v4.MoE.single_stream_moe_forward(moe, x) is combined
    moe.shared_experts.assert_not_called()
    moe.routed_expert_forward.assert_called_once_with(x)
    moe.combine_outputs.assert_called_once_with(
        routed, None, prefix="model.layers.3.ffn.combine_outputs"
    )
    moe.experts.combine_accepts_shared.assert_not_called()
