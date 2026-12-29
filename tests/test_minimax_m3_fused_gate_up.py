# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Which MiniMax-M3 MLPs run their activation in the gate/up GEMM (ATOM_MINIMAX_M3_FUSED_GATE_UP), and what the MLP
does with it. aiter's kernels are stand-ins, so this runs in the CPU job; the bytes are
``test_minimax_m3_fused_gate_up_gpu.py``'s."""

import importlib
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch
from aiter_stub import atom_without_aiter

N, K = 128, 64


@pytest.fixture
def mods(monkeypatch):
    if not torch.cuda.is_available():
        # its FlyDSL kernels do not load under the AITER stand-ins
        dispatch = ModuleType("atom.models.minimax_m3.mono.dispatch")
        dispatch.MonoDecode = type("MonoDecode", (), {})
        monkeypatch.setitem(sys.modules, dispatch.__name__, dispatch)
    with atom_without_aiter() as load:
        yield SimpleNamespace(
            gate_up=load("atom.model_ops.minimax_m3.gate_up"),
            model=load("atom.models.minimax_m3.model"),
        )


def _mlp(**changes):
    weight = torch.zeros(N, K, dtype=torch.uint8).view(torch.float8_e4m3fn)
    weight.is_shuffled = changes.pop("shuffled", True)
    scale = torch.zeros(N, K // 32, dtype=torch.uint8).view(torch.float8_e8m0fnu)
    linear = {
        "weight": weight,
        "weight_scale": scale,
        "native_a8_group_rows": 1,
        "runs_bf16": False,
        "bias": None,
    }
    linear.update({k: changes.pop(k) for k in list(changes) if k in linear})
    fields = {
        "gate_up_proj": SimpleNamespace(**linear),
        "fuse_swiglu_mxfp8": True,
        "swiglu_alpha": 1.702,
        "swiglu_beta": 1.0,
        "swiglu_limit": 7.0,
    }
    return SimpleNamespace(**{**fields, **changes})


@pytest.mark.parametrize(
    "case, served",
    [
        ({}, True),
        ({"switch": "0"}, False),
        ({"gfx": "gfx950"}, False),
        ({"tp": 2}, False),
        ({"aiter_serves": False}, False),
        ({"weight_sync": True}, False),
        ({"shuffled": False}, False),
        ({"native_a8_group_rows": 32}, False),
        ({"runs_bf16": True}, False),
        ({"bias": torch.zeros(N)}, False),
        ({"swiglu_alpha": 1.0}, False),
        ({"swiglu_limit": None}, False),
        ({"fuse_swiglu_mxfp8": False}, False),
    ],
)
def test_only_a_served_mlp_gets_the_weight(mods, monkeypatch, case, served):
    case = dict(case)
    env = {"switch": "1", "gfx": "gfx1250", "tp": 1, "aiter_serves": True}
    env["weight_sync"] = False
    env.update({k: case.pop(k) for k in list(case) if k in env})
    config = SimpleNamespace(weight_sync_runner=env["weight_sync"])
    monkeypatch.setattr("atom.config.get_current_atom_config", lambda: config)
    monkeypatch.setenv("ATOM_MINIMAX_M3_FUSED_GATE_UP", env["switch"])
    for module, name, value in (
        ("aiter.dist.parallel_state", "get_tensor_model_parallel_world_size", "tp"),
        ("aiter.jit.utils.chip_info", "get_gfx_runtime", "gfx"),
    ):
        module = importlib.import_module(module)
        monkeypatch.setattr(module, name, lambda v=env[value]: v, raising=False)
    kernels = SimpleNamespace(
        mxfp8_32_swiglu_supported=lambda m, n, k: env["aiter_serves"],
        interleave_gate_up_blocks=lambda weight, scale: ("pairs", "pair_scales"),
    )
    monkeypatch.setattr(mods.gate_up, "_kernels", lambda: kernels)
    want = ("pairs", "pair_scales") if served else None
    assert mods.gate_up.fused_weights(_mlp(**case)) == want


def test_an_empty_step_runs_nothing(mods, monkeypatch):
    monkeypatch.setattr(mods.gate_up, "_kernels", lambda: None)
    x, weight = torch.zeros(0, K), torch.zeros(N, K)
    out, scale = mods.gate_up.minimax_m3_gate_up_swiglu(x, *[weight] * 5, 7.0)
    assert out.shape == (0, N // 2) and scale.shape == (0, N // 64)


@pytest.mark.parametrize("fused", [False, True])
def test_the_mlp_hands_an_mxfp8_input_to_the_fused_gemm(mods, monkeypatch, fused):
    """`post_load` keeps the second weight as buffers and `forward` passes both to the op, whose codes and scales go
    to the down projection; an MLP without it, and a bf16 input, keep the gate/up projection.
    """
    model, calls = mods.model, []
    pair = (torch.ones(2), torch.ones(3)) if fused else None
    monkeypatch.setattr(model.fused_gate_up_ops, "fused_weights", lambda mlp: pair)

    def op(*args):
        calls.append(args)
        return "codes", "scales"

    monkeypatch.setattr(torch.ops.aiter, "minimax_m3_gate_up_swiglu", op)

    class Plain(Exception):
        """The gate/up projection ran by itself."""

    class GateUp:
        weight, weight_scale = "weight", "weight_scale"

        def __call__(self, x, x_scale=None):
            raise Plain

    mlp = model.MiniMaxM3MLP.__new__(model.MiniMaxM3MLP)
    torch.nn.Module.__init__(mlp)
    mlp.gate_up_proj, mlp.swiglu_limit, mlp.fuse_gate_up = GateUp(), 7.0, True
    mlp.down_proj = lambda x, x_scale=None: (x, x_scale)
    mlp.post_load()
    assert mlp.fused_gate_up is fused
    if not fused:
        with pytest.raises(Plain):
            mlp.forward("x", "x_scale")
        return
    buffers = dict(mlp.named_buffers())
    assert set(buffers) == {"fused_gate_up_weight", "fused_gate_up_scale"}
    assert mlp.forward("x", "x_scale") == ("codes", "scales")
    ((x, x_scale, w, ws, fused_w, fused_ws, limit),) = calls
    assert (x, x_scale, w, ws, limit) == ("x", "x_scale", "weight", "weight_scale", 7.0)
    assert fused_w is buffers["fused_gate_up_weight"]
    assert fused_ws is buffers["fused_gate_up_scale"]
    with pytest.raises(Plain):
        mlp.forward("x")
    mlp.fuse_gate_up = False  # a draft's MLP makes no second weight
    mlp.post_load()
    assert mlp.fused_gate_up is False
