# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

from __future__ import annotations

import inspect
from types import SimpleNamespace

import pytest
import torch
from conftest import gpu_stack_import

BLOCK_SIZE = 8
GROUP_SIZE = 16
_REQUIRED_AITER = (
    "DFlash2 on gfx950 requires AIter main at 3f2a65e98178 or newer "
    "(merged PRs #9110 and #9114)"
)


def _require_gfx950(cuda_available, hip_version, get_gfx=None):
    if not cuda_available or hip_version is None:
        pytest.skip("requires a ROCm GPU")
    arch = get_gfx()
    if arch != "gfx950":
        pytest.skip(f"requires gfx950, found {arch}")
    return arch


@pytest.fixture(scope="session")
def gfx950_gpu():
    cuda_available = torch.cuda.is_available()
    hip_version = torch.version.hip
    if not cuda_available or hip_version is None:
        return _require_gfx950(cuda_available, hip_version)
    from aiter.jit.utils.chip_info import get_gfx

    return _require_gfx950(cuda_available, hip_version, get_gfx)


@pytest.fixture(scope="session")
def dflash2_conv(gfx950_gpu):
    assert gfx950_gpu == "gfx950"
    adapter = gpu_stack_import("atom.model_ops.dflash2_conv")
    if adapter._AITER_OP is None:
        pytest.fail(_REQUIRED_AITER)
    assert inspect.unwrap(adapter._AITER_OP).__module__ == (
        "aiter.ops.triton.conv.block_local_dynamic_conv1d"
    )
    return adapter


def _reference(
    x: torch.Tensor,
    delta: torch.Tensor,
    base: torch.Tensor,
    block_size: int = BLOCK_SIZE,
    group_size: int = GROUP_SIZE,
) -> torch.Tensor:
    rows, channels = x.shape
    groups = channels // group_size
    x_groups = x.float().reshape(rows, groups, group_size)
    coefficients = base.float().reshape(1, 2, groups, group_size)
    coefficients = coefficients + delta.float().unsqueeze(-1)
    output = coefficients[:, 0] * x_groups
    shifted = torch.zeros_like(x_groups)
    shifted[1:] = x_groups[:-1]
    position = torch.arange(rows, device=x.device) % block_size
    output += coefficients[:, 1] * shifted * (position > 0).view(-1, 1, 1)
    return output.flatten(1).to(x.dtype)


@pytest.mark.parametrize("channels", [32, 4096, 5120, 6144])
def test_aiter_adapter_matches_reference_and_preserves_inputs(
    dflash2_conv, gfx950_gpu, channels
):
    assert gfx950_gpu == "gfx950"
    torch.manual_seed(17)
    rows = 2 * BLOCK_SIZE
    x = torch.randn(rows, channels, device="cuda", dtype=torch.bfloat16)
    base = torch.randn(2, channels, device="cuda", dtype=x.dtype)
    delta = torch.randn(rows, 2, channels // GROUP_SIZE, device="cuda", dtype=x.dtype)
    originals = x.clone(), base.clone(), delta.clone()

    output = dflash2_conv.dflash2_grouped_conv(x, delta, base, BLOCK_SIZE, GROUP_SIZE)

    torch.testing.assert_close(output, _reference(x, delta, base), rtol=2e-2, atol=3e-2)
    assert output.dtype == x.dtype
    for actual, expected in zip((x, base, delta), originals, strict=True):
        assert torch.equal(actual, expected)


def test_aiter_adapter_supports_strided_model_views(dflash2_conv, gfx950_gpu):
    assert gfx950_gpu == "gfx950"
    x_backing = torch.randn(BLOCK_SIZE, 33, device="cuda", dtype=torch.bfloat16)
    x = x_backing[:, :32]
    projected = torch.randn(BLOCK_SIZE, 2, 2, 2, device="cuda", dtype=x.dtype)
    delta = projected[:, 0]
    base = torch.randn(2, 32, device="cuda", dtype=x.dtype)

    output = dflash2_conv.dflash2_grouped_conv(x, delta, base, BLOCK_SIZE, GROUP_SIZE)

    torch.testing.assert_close(output, _reference(x, delta, base), rtol=2e-2, atol=2e-2)


def test_aiter_adapter_cold_fullgraph_compile_without_eager_warmup(
    dflash2_conv, gfx950_gpu
):
    assert gfx950_gpu == "gfx950"
    torch.manual_seed(19)
    x = torch.randn(BLOCK_SIZE, 32, device="cuda", dtype=torch.bfloat16)
    base = torch.randn(2, 32, device="cuda", dtype=x.dtype)
    delta = torch.randn(BLOCK_SIZE, 2, 2, device="cuda", dtype=x.dtype)
    compiled = torch.compile(dflash2_conv.dflash2_grouped_conv, fullgraph=True)

    expected = _reference(x, delta, base)
    actual = compiled(x, delta, base, BLOCK_SIZE, GROUP_SIZE)

    torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-2)


def test_aiter_adapter_hip_graph_replay(dflash2_conv, gfx950_gpu):
    assert gfx950_gpu == "gfx950"
    torch.manual_seed(23)
    x = torch.randn(BLOCK_SIZE, 32, device="cuda", dtype=torch.bfloat16)
    base = torch.randn(2, 32, device="cuda", dtype=x.dtype)
    delta = torch.randn(BLOCK_SIZE, 2, 2, device="cuda", dtype=x.dtype)
    dflash2_conv.dflash2_grouped_conv(x, delta, base, BLOCK_SIZE, GROUP_SIZE)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = dflash2_conv.dflash2_grouped_conv(
            x, delta, base, BLOCK_SIZE, GROUP_SIZE
        )
    x.copy_(torch.flip(x, dims=(0,)))
    expected = _reference(x, delta, base)
    graph.replay()
    torch.cuda.synchronize()

    torch.testing.assert_close(output, expected, rtol=2e-2, atol=2e-2)


def test_conv_adapter_is_loaded_only_after_gfx950_gate():
    parameters = inspect.signature(dflash2_conv.__wrapped__).parameters
    assert tuple(parameters) == ("gfx950_gpu",)


def test_cpu_gate_does_not_probe_aiter_architecture():
    def forbidden():
        raise AssertionError("AIter architecture probe ran on CPU")

    with pytest.raises(pytest.skip.Exception, match="ROCm GPU"):
        _require_gfx950(False, None, forbidden)


def test_non_gfx950_is_unsupported():
    with pytest.raises(pytest.skip.Exception, match="requires gfx950, found gfx942"):
        _require_gfx950(True, "7.2", lambda: "gfx942")


def test_gfx950_missing_required_aiter_operation_fails(monkeypatch):
    monkeypatch.setitem(
        globals(),
        "gpu_stack_import",
        lambda _name: SimpleNamespace(_AITER_OP=None),
    )
    with pytest.raises(
        pytest.fail.Exception, match=r"AIter main.*3f2a65e98178.*#9110 and #9114"
    ):
        dflash2_conv.__wrapped__("gfx950")


def test_gfx950_present_required_aiter_operation_is_real(monkeypatch):
    def op():
        pass

    op.__module__ = "aiter.ops.triton.conv.block_local_dynamic_conv1d"
    adapter = SimpleNamespace(_AITER_OP=op)
    monkeypatch.setitem(
        globals(),
        "gpu_stack_import",
        lambda _name: adapter,
    )
    assert dflash2_conv.__wrapped__("gfx950") is adapter
