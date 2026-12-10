# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Both attention paths retain wo_a's fused quantization after composition."""

import ast
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch


@pytest.fixture(scope="module")
def projection_code():
    source = (
        Path(__file__).resolve().parents[1] / "atom/models/deepseek_v41/attention.py"
    )
    cls = next(
        node
        for node in ast.parse(source.read_text()).body
        if isinstance(node, ast.ClassDef) and node.name == "Attention"
    )
    methods = [
        node
        for node in cls.body
        if isinstance(node, ast.FunctionDef)
        and node.name in {"_project_out", "_project_quantized_out"}
    ]
    assert len(methods) == 2
    return compile(ast.Module(body=methods, type_ignores=[]), str(source), "exec")


@pytest.mark.parametrize("fused_attention", [False, True])
@pytest.mark.parametrize("fused_woa", [False, True])
@pytest.mark.parametrize("leading_shape", [(1, 3), (2, 2)])
def test_attention_output_projection(
    projection_code, fused_attention, fused_woa, leading_shape
):
    rows = torch.Size(leading_shape).numel()
    groups, rank, head_dim = 2, 64, 32
    x = torch.empty(rows, groups, 8 * head_dim, dtype=torch.float8_e4m3fn)
    scale = torch.empty(rows, groups, 8 * head_dim // 32, dtype=torch.float8_e8m0fnu)
    y = torch.arange(rows * groups * rank).reshape(rows, groups, rank).bfloat16()
    y8 = (y % 16).to(torch.float8_e4m3fn)
    y_scale = torch.full((rows, groups, rank // 32), 127, dtype=torch.uint8).view(
        torch.float8_e8m0fnu
    )
    inverse = Mock(return_value=(x, scale))
    plain = Mock(return_value=y)
    fused = Mock(return_value=(y8, y_scale))
    scope = {
        "inverse_rope_group_quant": inverse,
        "batched_gemm_a8w8_mxscale_bpreshuffle": plain,
        "batched_gemm_a8w8_mxscale_bpreshuffle_fused_quant": fused,
    }
    exec(  # noqa: S102 - execute production methods without GPU-only imports.
        projection_code,
        scope,
    )
    model = SimpleNamespace(
        heads=16,
        head_dim=head_dim,
        groups=groups,
        o_rank=rank,
        _fuse_woa_quant=fused_woa,
        wo_a=SimpleNamespace(
            runs_bf16=False,
            weight=torch.empty(groups * rank, 8 * head_dim),
            weight_scale=torch.empty(groups * rank // 32, 8 * head_dim // 32),
        ),
        wo_b=Mock(return_value=object()),
    )
    project = scope["_project_quantized_out"]
    model._project_quantized_out = project.__get__(model)
    if fused_attention:
        result = model._project_quantized_out(x, scale, leading_shape, torch.bfloat16)
        inverse.assert_not_called()
    else:
        output = torch.empty(
            *leading_shape, model.heads, head_dim, dtype=torch.bfloat16
        )
        rope = SimpleNamespace(cos_cache=object(), sin_cache=object())
        positions = torch.arange(rows).view(leading_shape)
        result = scope["_project_out"](model, output, rope, positions)
        inverse.assert_called_once()
        assert inverse.call_args.args[0].shape == (rows, model.heads, head_dim)
        assert torch.equal(inverse.call_args.args[1], positions.flatten())
    called, unused = (fused, plain) if fused_woa else (plain, fused)
    called.assert_called_once()
    unused.assert_not_called()
    args, kwargs = called.call_args
    assert args[0] is x and args[2] is scale
    assert args[1].shape == (groups, rank, 8 * head_dim)
    assert args[1].data_ptr() == model.wo_a.weight.data_ptr()
    assert args[3].shape == (groups, rank // 32, 8 * head_dim // 32)
    assert args[3].data_ptr() == model.wo_a.weight_scale.data_ptr()
    assert kwargs == ({} if fused_woa else {"dtype": torch.bfloat16})
    model.wo_b.assert_called_once()
    args, kwargs = model.wo_b.call_args
    expected = y8 if fused_woa else y
    assert args[0].shape == (*leading_shape, groups * rank)
    assert args[0].dtype == expected.dtype
    assert torch.equal(
        args[0].view(torch.uint8), expected.view(*leading_shape, -1).view(torch.uint8)
    )
    if fused_woa:
        assert kwargs["x_scale"].shape == (*leading_shape, groups * rank // 32)
        assert kwargs["x_scale"].data_ptr() == y_scale.data_ptr()
    else:
        assert not kwargs
    assert result is model.wo_b.return_value


@pytest.mark.parametrize(
    "case",
    [
        "decode",
        "flag-off",
        "prefill",
        "tentative",
        "bounded",
        "per-tensor",
        "static-scale",
    ],
)
def test_single_row_bf16_projection_handoff(projection_code, monkeypatch, case):
    """Check wo_b's dtype, views and scale using the actual _project_out dispatch."""
    # The isolated GPU graph test covers the Triton arithmetic. Here only
    # the CUDA device predicate is simulated, so CPU CI can cover dispatch.
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
    per_token = SimpleNamespace(value="per_token")
    wo_b = Mock(
        runs_bf16=False,
        quant_type=(
            SimpleNamespace(value="per_tensor") if case == "per-tensor" else per_token
        ),
        params_dtype=torch.float8_e4m3fnuz,
        input_scale=torch.tensor(0.25) if case == "static-scale" else None,
    )
    model = SimpleNamespace(
        heads=16,
        head_dim=512,
        groups=2,
        o_rank=1024,
        _decode_woa_fp8=case != "flag-off",
        wo_a=SimpleNamespace(
            runs_bf16=True, weight=torch.ones(2048, 4096, dtype=torch.bfloat16)
        ),
        wo_b=wo_b,
    )
    output = torch.zeros(1, 1, 16, 512, dtype=torch.bfloat16)
    positions = torch.tensor([127])
    rotated = torch.ones_like(output)
    rope = Mock(return_value=rotated)
    q = torch.empty(1, 2048, dtype=torch.float8_e4m3fnuz)
    scale = torch.tensor([[0.25]])
    fused = Mock(return_value=(q, scale))
    scope = {
        "torch": torch,
        "QuantType": SimpleNamespace(per_Token=per_token),
        "woa_m1_fp8": fused,
    }
    exec(projection_code, scope)  # noqa: S102 - run the same production code as above.
    step = (
        None
        if case == "bounded"
        else SimpleNamespace(decode=case != "prefill", tentative=case == "tentative")
    )
    result = scope["_project_out"](model, output, rope, positions, step)
    rope.assert_called_once()
    assert rope.call_args.args[0].data_ptr() == output.data_ptr()
    assert rope.call_args.args[1].data_ptr() == positions.data_ptr()
    assert rope.call_args.kwargs == {"inverse": True}
    wo_b.assert_called_once()
    (activation,), kwargs = wo_b.call_args
    assert result is wo_b.return_value
    assert activation.shape == (1, 1, 2048)
    if case == "decode":
        fused.assert_called_once()
        x, weight = fused.call_args.args
        assert x.shape == (1, 2, 4096) and x.data_ptr() == rotated.data_ptr()
        assert (
            weight.shape == (2, 1024, 4096)
            and weight.data_ptr() == model.wo_a.weight.data_ptr()
        )
        assert activation.dtype == q.dtype and activation.data_ptr() == q.data_ptr()
        assert kwargs["x_scale"].shape == (1, 1, 1)
        assert (
            kwargs["x_scale"].dtype == torch.float32
            and kwargs["x_scale"].data_ptr() == scale.data_ptr()
        )
    else:
        fused.assert_not_called()
        assert activation.dtype == torch.bfloat16 and not kwargs
        assert torch.all(activation == 4096)
