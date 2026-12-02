# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""K2-DP's host side without a GPU: which deployments and layers it binds, which
steps it serves, and what it hands the production MoE path."""

from types import SimpleNamespace

import pytest
import torch

from atom.models.kimi_k3.mono import k2_dp
from atom.utils import envs


def _config(tp=1, pp=1):
    return SimpleNamespace(tensor_parallel_size=tp, pipeline_parallel_size=pp)


def _linear(shape, dtype=torch.bfloat16, **flags):
    weight = torch.zeros(shape, dtype=dtype)
    for name, value in flags.items():
        setattr(weight, name, value)
    return SimpleNamespace(weight=weight)


def _moe(**overrides):
    moe = SimpleNamespace(
        use_latent_moe=True,
        tp_size=1,
        gate=_linear((k2_dp.EXPERTS, k2_dp.HIDDEN)),
        routed_expert_down_proj=_linear((k2_dp.LATENT, k2_dp.HIDDEN)),
        routed_expert_up_proj=_linear((k2_dp.HIDDEN, k2_dp.LATENT)),
        routed_expert_norm=lambda x: x,
        fuse_routed_norm_quant=False,
        fuse_routed_triton_mxfp4_quant=False,
        k2_dp=None,
    )
    for name, value in overrides.items():
        setattr(moe, name, value)
    return moe


_KERNELS = SimpleNamespace(max_rows=512)


@pytest.fixture
def switched_on(monkeypatch):
    monkeypatch.setenv("ATOM_KIMI_MONO_DP", "1")


def test_switch_is_off_by_default(monkeypatch):
    monkeypatch.delenv("ATOM_KIMI_MONO_DP", raising=False)
    assert envs.ATOM_KIMI_MONO_DP is False
    assert "switched off" in k2_dp.deployment_refusal(_config())


@pytest.mark.parametrize(
    "config, why",
    [(_config(tp=8), "TP 8"), (_config(pp=8), "PP > 1")],
)
def test_deployment_refusals(switched_on, config, why):
    assert why in k2_dp.deployment_refusal(config)


def test_other_arch_is_refused(switched_on, monkeypatch):
    chip_info = pytest.importorskip("aiter.jit.utils.chip_info")
    monkeypatch.setattr(chip_info, "get_gfx", lambda: "gfx950")
    assert "gfx950" in k2_dp.deployment_refusal(_config())


def test_layer_binds_plain_bf16_weights():
    moe = _moe()
    layer = k2_dp.K2DpLayer(moe, "layer 4", _KERNELS)
    assert layer.router is moe.gate.weight.data or torch.equal(
        layer.router, moe.gate.weight
    )
    assert tuple(layer.down.shape) == (k2_dp.LATENT, k2_dp.HIDDEN)
    assert tuple(layer.up.shape) == (k2_dp.HIDDEN, k2_dp.LATENT)


@pytest.mark.parametrize(
    "overrides, why",
    [
        ({"use_latent_moe": False}, "not a latent MoE"),
        ({"tp_size": 2}, "TP 2"),
        (
            {"gate": _linear((k2_dp.EXPERTS, k2_dp.HIDDEN), torch.float8_e4m3fn)},
            "kernels read bf16",
        ),
        (
            {
                "routed_expert_down_proj": _linear(
                    (k2_dp.LATENT, k2_dp.HIDDEN), is_shuffled=True
                )
            },
            "preshuffled",
        ),
        (
            {"routed_expert_up_proj": _linear((k2_dp.HIDDEN, k2_dp.LATENT + 128))},
            r"not \(7168, 3584\)",
        ),
        ({"routed_expert_norm": None}, "no routed expert norm"),
        ({"fuse_routed_norm_quant": True}, "folds a quant"),
    ],
)
def test_layer_refusals(overrides, why):
    with pytest.raises(k2_dp.K2DpUnsupported, match=why):
        k2_dp.K2DpLayer(_moe(**overrides), "layer 4", _KERNELS)


def test_steps_served():
    layer = k2_dp.K2DpLayer(_moe(), "layer 4", _KERNELS)
    rows = torch.zeros(160, k2_dp.HIDDEN, dtype=torch.bfloat16)
    assert layer.serves(rows)
    assert layer.serves(rows[:1])
    assert layer.serves(torch.zeros(512, k2_dp.HIDDEN, dtype=torch.bfloat16))
    assert not layer.serves(torch.zeros(513, k2_dp.HIDDEN, dtype=torch.bfloat16))
    assert not layer.serves(rows[:0])
    assert not layer.serves(rows.float())
    assert not layer.serves(rows[:, ::2])


def test_install_binds_every_moe_layer(switched_on, monkeypatch):
    monkeypatch.setattr(k2_dp, "deployment_refusal", lambda config: None)
    monkeypatch.setattr(k2_dp, "K2DpKernels", lambda: _KERNELS)
    dense = SimpleNamespace()
    refused = SimpleNamespace(block_sparse_moe=_moe(tp_size=2))
    layers = [dense, SimpleNamespace(block_sparse_moe=_moe()), refused]
    model = SimpleNamespace(
        language_model=SimpleNamespace(model=SimpleNamespace(layers=layers))
    )
    assert k2_dp.install_k2_dp(model, _config()) == 1
    assert isinstance(layers[1].block_sparse_moe.k2_dp, k2_dp.K2DpLayer)
    assert refused.block_sparse_moe.k2_dp is None


def test_install_is_a_no_op_when_switched_off(monkeypatch):
    monkeypatch.delenv("ATOM_KIMI_MONO_DP", raising=False)
    model = SimpleNamespace()
    assert k2_dp.install_k2_dp(model, _config()) == 0


def test_kernel_layout_covers_every_weight_row():
    stages = pytest.importorskip(
        "atom.models.kimi_k3.mono.kernels.stages.k2_dp_gfx1250",
        reason="needs FlyDSL",
    )
    pair_rows = stages.TASKS * stages.ROWS
    assert stages.ROUTER_PAIRS * pair_rows == k2_dp.EXPERTS
    assert stages.LATENT_PAIRS * pair_rows == k2_dp.LATENT
    assert stages.UP_CTAS * pair_rows == k2_dp.HIDDEN
    assert stages.FRONT_CTAS <= 256 and stages.UP_CTAS <= 256
    assert stages.MAX_ROWS == 512
