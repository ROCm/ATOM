# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""K2-DP's host side without a GPU: which deployments and layers it binds, which
steps it serves, and what it hands the production MoE path."""

from types import SimpleNamespace

import pytest
import torch
from conftest import gpu_stack_import

from atom.models.kimi_k3.mono import k2_dp
from atom.utils import envs


def _config(tp=1, pp=1):
    return SimpleNamespace(
        tensor_parallel_size=tp,
        pipeline_parallel_size=pp,
        compilation_config=SimpleNamespace(static_forward_context={}),
    )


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
        prefix="language_model.model.layers.4.block_sparse_moe",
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
    assert layer.w_router.data_ptr() == moe.gate.weight.data_ptr()
    assert layer.w_down.data_ptr() == moe.routed_expert_down_proj.weight.data_ptr()
    assert layer.w_up.data_ptr() == moe.routed_expert_up_proj.weight.data_ptr()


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
    assert not layer.serves(torch.zeros(160, k2_dp.LATENT, dtype=torch.bfloat16))
    normed = torch.zeros(160, k2_dp.LATENT, dtype=torch.bfloat16)
    assert layer.serves_up(normed)
    assert not layer.serves_up((normed, normed[:, :1]))  # a quant-folding norm's pair
    assert not layer.serves_up(rows)
    assert layer.serves_rows(512) and not layer.serves_rows(0)


def test_install_binds_every_moe_layer(switched_on, monkeypatch):
    monkeypatch.setattr(k2_dp, "deployment_refusal", lambda config: None)
    monkeypatch.setattr(k2_dp, "K2DpKernels", lambda: _KERNELS)
    dense = SimpleNamespace()
    served = _moe(prefix="layers.1.block_sparse_moe")
    refused = _moe(tp_size=2, prefix="layers.2.block_sparse_moe")
    layers = [
        dense,
        SimpleNamespace(block_sparse_moe=served),
        SimpleNamespace(block_sparse_moe=refused),
    ]
    model = SimpleNamespace(
        language_model=SimpleNamespace(model=SimpleNamespace(layers=layers))
    )
    config = _config()
    assert k2_dp.install_k2_dp(model, config) == 1
    assert isinstance(served.k2_dp, k2_dp.K2DpLayer)
    assert refused.k2_dp is None
    # the K2-DP ops find the bound block by its prefix
    blocks = config.compilation_config.static_forward_context
    assert blocks == {"layers.1.block_sparse_moe": served}


def test_install_keeps_a_block_another_module_holds_the_prefix_of(
    switched_on, monkeypatch
):
    monkeypatch.setattr(k2_dp, "deployment_refusal", lambda config: None)
    monkeypatch.setattr(k2_dp, "K2DpKernels", lambda: _KERNELS)
    moe = _moe(prefix="layers.1.block_sparse_moe")
    model = SimpleNamespace(
        language_model=SimpleNamespace(
            model=SimpleNamespace(layers=[SimpleNamespace(block_sparse_moe=moe)])
        )
    )
    config = _config()
    config.compilation_config.static_forward_context[moe.prefix] = object()
    assert k2_dp.install_k2_dp(model, config) == 0
    assert moe.k2_dp is None


def _block_methods():
    return gpu_stack_import("atom.models.kimi_k3.model").KimiSparseMoeBlock


class _Recorder:
    """A stand-in launch or module: records its inputs, returns a marker."""

    def __init__(self, result):
        self.result, self.calls = result, []

    def __call__(self, *args):
        self.calls.append(args)
        return self.result


def _block(k2_dp_layer, norm_out=None):
    rows = torch.zeros(160, k2_dp.LATENT, dtype=torch.bfloat16)
    return SimpleNamespace(
        k2_dp=k2_dp_layer,
        gate=_Recorder("gate"),
        routed_expert_down_proj=_Recorder("down"),
        routed_expert_norm=_Recorder(rows if norm_out is None else norm_out),
        routed_expert_up_proj=_Recorder("prod_up"),
        _apply_routed_norm_and_up_proj=_Recorder("prod_norm_up"),
    )


def test_block_front_takes_k2_dp_where_it_serves():
    block_cls = _block_methods()
    layer = SimpleNamespace(
        serves=lambda x: x.shape[0] <= 512, front=_Recorder(("logits", "latent"))
    )
    block = _block(layer)
    x = torch.zeros(160, k2_dp.HIDDEN, dtype=torch.bfloat16)
    assert block_cls.k2_dp_front(block, x) == ("logits", "latent")
    assert not block.gate.calls and not block.routed_expert_down_proj.calls
    wide = torch.zeros(600, k2_dp.HIDDEN, dtype=torch.bfloat16)
    assert block_cls.k2_dp_front(block, wide) == ("gate", "down")
    assert block_cls.k2_dp_front(_block(None), x) == ("gate", "down")


def test_block_norm_up_falls_back_per_call():
    block_cls = _block_methods()
    layer = SimpleNamespace(
        serves_rows=lambda rows: rows <= 512,
        serves_up=lambda normed: isinstance(normed, torch.Tensor),
        up=_Recorder("k2dp_up"),
    )
    routed = torch.zeros(160, k2_dp.LATENT, dtype=torch.bfloat16)
    block = _block(layer)
    assert block_cls.k2_dp_norm_up(block, routed) == "k2dp_up"
    assert block.routed_expert_norm.calls and not block.routed_expert_up_proj.calls
    # a step wider than the buffers: the production norm + up as one
    assert block_cls.k2_dp_norm_up(block, torch.zeros(600, 1)) == "prod_norm_up"
    # a norm the launch does not read: its output to the production up-projection
    pair = _block(layer, norm_out=("q", "scale"))
    assert block_cls.k2_dp_norm_up(pair, routed) == "prod_up"
    assert block_cls.k2_dp_norm_up(_block(None), routed) == "prod_norm_up"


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
