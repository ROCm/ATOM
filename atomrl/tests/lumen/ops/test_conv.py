# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

import copy
import importlib.util
import logging
import sys
import types
from pathlib import Path

import pytest
import torch
from atomrl.lumen.config import LumenConfig
from torch import nn


def _relative_error(actual, expected):
    actual = actual.detach().float()
    expected = expected.detach().float()
    return float((actual - expected).norm() / expected.norm())


def test_cpu_convolution_keeps_pytorch_path(monkeypatch):
    def _unexpected_aiter(*_args, **_kwargs):
        raise AssertionError("CPU convolution must not call AITER")

    for name in ("aiter", "aiter.ops", "aiter.ops.triton", "aiter.ops.triton.conv"):
        package = types.ModuleType(name)
        package.__path__ = []
        monkeypatch.setitem(sys.modules, name, package)
    for name, function_name in (("conv2d", "conv2d"), ("conv3d", "conv3d")):
        module_name = f"aiter.ops.triton.conv.{name}"
        module = types.ModuleType(module_name)
        setattr(module, function_name, _unexpected_aiter)
        monkeypatch.setitem(sys.modules, module_name, module)

    path = Path(__file__).parents[3] / "atomrl" / "lumen" / "ops" / "conv.py"
    spec = importlib.util.spec_from_file_location("_test_lumen_conv", path)
    assert spec is not None and spec.loader is not None
    conv_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(conv_module)

    model = nn.Conv2d(2, 3, 3, padding=1)
    inputs = torch.randn(1, 2, 8, 8)
    expected = model(inputs)
    assert conv_module.patch_conv(model) == (1, 0)

    torch.testing.assert_close(model(inputs), expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")
@pytest.mark.parametrize(
    "kernel,stride,padding",
    [(3, 1, 1), (1, 1, 0), (3, 2, 1), (4, 2, 1)],
)
def test_conv2d_forward_backward_matches_torch(kernel, stride, padding):
    torch.manual_seed(0)
    reference = (
        nn.Conv2d(64, 96, kernel, stride=stride, padding=padding).cuda().bfloat16()
    )
    patched = copy.deepcopy(reference)
    LumenConfig(scaling="none", aiter_conv=True).enable(patched)

    inputs = torch.randn(
        2,
        64,
        32,
        32,
        device="cuda",
        dtype=torch.bfloat16,
        requires_grad=True,
    )
    patched_inputs = inputs.detach().clone().requires_grad_()
    expected = reference(inputs)
    actual = patched(patched_inputs)
    grad = torch.randn_like(expected)
    expected.backward(grad)
    actual.backward(grad)

    assert _relative_error(actual, expected) < 1e-2
    assert _relative_error(patched_inputs.grad, inputs.grad) < 1e-2
    assert _relative_error(patched.weight.grad, reference.weight.grad) < 1e-2
    assert _relative_error(patched.bias.grad, reference.bias.grad) < 1e-2


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")
def test_unsupported_convolutions_keep_torch_forward():
    model = nn.Sequential(
        nn.Conv2d(8, 8, 3, padding=1, groups=8),
        nn.Conv2d(8, 8, 3, padding=1, padding_mode="reflect"),
        nn.Conv2d(8, 8, 3, padding="same"),
        nn.Conv2d(8, 8, 3, padding=1),
    ).cuda()

    LumenConfig(scaling="none", aiter_conv=True).enable(model)

    assert ["_conv_forward" in vars(module) for module in model] == [
        False,
        False,
        False,
        True,
    ]


def _load_conv_with_stub_aiter(monkeypatch, triton, flydsl):
    """``atomrl/lumen/ops/conv.py`` loaded on its own over stand-in aiter modules."""
    for name in (
        "aiter",
        "aiter.ops",
        "aiter.ops.triton",
        "aiter.ops.triton.conv",
        "aiter.ops.flydsl",
    ):
        package = types.ModuleType(name)
        package.__path__ = []
        monkeypatch.setitem(sys.modules, name, package)
    for name in ("conv2d", "conv3d"):
        module = types.ModuleType(f"aiter.ops.triton.conv.{name}")
        setattr(module, name, triton)
        monkeypatch.setitem(sys.modules, module.__name__, module)
    kernels = types.ModuleType("aiter.ops.flydsl.conv_kernels")
    kernels.flydsl_conv_implicit = flydsl
    monkeypatch.setitem(sys.modules, kernels.__name__, kernels)

    path = Path(__file__).parents[3] / "atomrl" / "lumen" / "ops" / "conv.py"
    spec = importlib.util.spec_from_file_location("_test_lumen_conv_flydsl", path)
    conv_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(conv_module)
    return conv_module


def test_flydsl_runs_bf16_calls_without_grad_and_counts_them_as_aiter(monkeypatch):
    routes = []

    def flydsl(x, w, b, stride, padding, dilation, groups=1):
        routes.append("flydsl")
        return torch.nn.functional.conv2d(x, w, b, stride, padding, dilation, groups)

    def triton(x, w, b=None, stride=1, padding=0, dilation=1):
        routes.append("triton")
        return torch.nn.functional.conv2d(x, w, b, stride, padding, dilation)

    conv_module = _load_conv_with_stub_aiter(monkeypatch, triton, flydsl)
    model = nn.Conv2d(2, 3, 3, padding=1).bfloat16()
    assert conv_module._patch_conv_flydsl(model) == (1, 0)
    assert model._conv_forward._lumen_conv
    assert conv_module._patch_conv_flydsl(model) == (1, 0)
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
    x = torch.randn(1, 2, 8, 8).bfloat16()

    def run(inputs, grad=False):
        routes.clear()
        before = conv_module.conv_calls()
        with torch.set_grad_enabled(grad):
            output = model(inputs)
        after = conv_module.conv_calls()
        return output, list(routes), {k: after[k] - before[k] for k in after}

    output, route, calls = run(x)
    assert (route, calls) == (["flydsl"], {"aiter": 1, "torch": 0})
    torch.testing.assert_close(
        output, nn.functional.conv2d(x, model.weight, model.bias, 1, 1)
    )

    # A call that needs a gradient, or whose bias is not BF16, takes Lumen's Triton
    # route (which casts the bias); non-BF16 input takes torch.
    assert run(x, grad=True)[1:] == (["triton"], {"aiter": 1, "torch": 0})
    model.bias.data = model.bias.data.float()
    assert run(x)[1:] == (["triton"], {"aiter": 1, "torch": 0})
    model.bias.data = model.bias.data.bfloat16()
    model.float()
    assert run(x.float())[1:] == ([], {"aiter": 0, "torch": 1})

    def rejecting(*args, **kwargs):
        routes.append("flydsl")
        raise RuntimeError("no tile")

    conv_module_rejecting = _load_conv_with_stub_aiter(monkeypatch, triton, rejecting)
    model = nn.Conv2d(2, 3, 3, padding=1).bfloat16()
    conv_module_rejecting._patch_conv_flydsl(model)
    x = x.bfloat16()
    routes.clear()
    with torch.no_grad():
        model(x)
    assert routes == ["flydsl", "triton"]
    assert conv_module_rejecting.conv_calls() == {"aiter": 1, "torch": 0}


def test_aiter_conv_values_pick_the_route(monkeypatch, caplog):
    """False leaves convolutions alone; True and "triton" take patch_conv as before;
    "flydsl" takes _patch_conv_flydsl; anything else is refused."""
    routes = []
    stub = types.ModuleType("atomrl.lumen.ops.conv")
    stub.patch_conv = lambda model: routes.append("triton") or (1, 0)
    stub._patch_conv_flydsl = lambda model: routes.append("flydsl") or (1, 0)
    monkeypatch.setitem(sys.modules, stub.__name__, stub)

    for value, route, summary in (
        (False, [], None),
        (True, ["triton"], "aiter_conv"),
        ("triton", ["triton"], "aiter_conv"),
        ("flydsl", ["flydsl"], "aiter_conv=flydsl"),
    ):
        routes.clear()
        config = LumenConfig(scaling="none", aiter_conv=value)
        if config.aiter_conv:
            config._patch_conv(nn.Conv2d(1, 1, 1))
        assert routes == route, value
        caplog.clear()
        with caplog.at_level(logging.INFO, logger="atomrl.lumen.config"):
            config._log_summary(None)
        enabled = caplog.messages[-1].split("(", 1)[1].rstrip(")").split(", ")
        assert [p for p in enabled if p.startswith("aiter_conv")] == (
            [summary] if summary else []
        ), value

    with pytest.raises(ValueError, match="aiter_conv"):
        LumenConfig(aiter_conv="yes")._patch_conv(nn.Conv2d(1, 1, 1))
