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

from atom.model_ops.lora import add_grouped_lora, attach_lora, has_adapter
from atom.models.deepseek_v41.lora import _whole


@pytest.mark.parametrize("fused_attention", [False, True])
@pytest.mark.parametrize("fused_woa", [False, True])
@pytest.mark.parametrize("leading_shape", [(1, 3), (2, 2)])
def test_attention_output_projection(fused_attention, fused_woa, leading_shape):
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
        "add_grouped_lora": add_grouped_lora,
    }
    exec(  # noqa: S102 - execute production methods without GPU-only imports.
        compile(ast.Module(body=methods, type_ignores=[]), str(source), "exec"),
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
            output_hook=None,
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


def _attention_methods(names, scope):
    """`Attention`'s methods, compiled without its GPU-only imports."""
    source = (
        Path(__file__).resolve().parents[1] / "atom/models/deepseek_v41/attention.py"
    )
    cls = next(
        node
        for node in ast.parse(source.read_text()).body
        if isinstance(node, ast.ClassDef) and node.name == "Attention"
    )
    body = [
        node
        for node in cls.body
        if isinstance(node, ast.FunctionDef) and node.name in names
    ]
    assert {node.name for node in body} == set(names)
    exec(  # noqa: S102 - execute production methods without GPU-only imports.
        compile(ast.Module(body=body, type_ignores=[]), str(source), "exec"), scope
    )
    return scope


GROUPS, O_RANK, WIDTH, LORA_RANK = 2, 64, 256, 4


def _adapted_woa(**fields):
    woa = SimpleNamespace(output_hook=None, **fields)
    attach_lora(woa, _whole(LORA_RANK, WIDTH), _whole(GROUPS * O_RANK, LORA_RANK), 0.5)
    g = torch.Generator().manual_seed(0)
    for factor in (woa.lora_A, woa.lora_B):
        factor.weight.data = torch.randint(
            -1, 2, factor.weight.shape, generator=g
        ).bfloat16()
    return woa


def _grouped_delta(woa, x):
    a, b = woa.lora_A.weight.double(), woa.lora_B.weight.double()
    b = b.view(GROUPS, O_RANK, LORA_RANK)
    return 0.5 * torch.einsum("mgk,rk,gnr->mgn", x.double(), a, b)


@pytest.mark.parametrize("runs_bf16", [False, True])
def test_an_adapted_wo_a_adds_its_delta_to_what_wo_b_reads(runs_bf16):
    """Both of `Attention`'s output paths, the FP8 GEMM's and the BF16 one's;
    small integers, so every product and sum is exact."""
    rows, heads = 3, 16
    g = torch.Generator().manual_seed(1)
    x = torch.randint(-1, 2, (rows, GROUPS, WIDTH), generator=g).bfloat16()
    base = torch.arange(rows * GROUPS * O_RANK).reshape(rows, GROUPS, O_RANK) % 7
    base = base.bfloat16()
    unit = torch.full((rows, GROUPS, WIDTH // 32), 127, dtype=torch.uint8)
    scope = _attention_methods(
        {"_project_out", "_project_quantized_out"},
        {
            "torch": torch,
            "inverse_rope_group_quant": lambda *a, **k: (
                x.to(torch.float8_e4m3fn),
                unit,
            ),
            "batched_gemm_a8w8_mxscale_bpreshuffle": lambda *a, **k: base.clone(),
            "add_grouped_lora": add_grouped_lora,
        },
    )
    woa = _adapted_woa(
        runs_bf16=runs_bf16,
        weight=torch.zeros(GROUPS * O_RANK, WIDTH, dtype=torch.bfloat16),
        weight_scale=torch.empty(GROUPS * O_RANK // 32, WIDTH // 32),
    )
    model = SimpleNamespace(
        heads=heads,
        head_dim=GROUPS * WIDTH // heads,
        groups=GROUPS,
        o_rank=O_RANK,
        _fuse_woa_quant=False,
        wo_a=woa,
        wo_b=Mock(),
    )
    model._project_quantized_out = scope["_project_quantized_out"].__get__(model)
    rope = Mock(return_value=x.view(1, rows, heads, -1))
    output = torch.empty(1, rows, heads, model.head_dim, dtype=torch.bfloat16)
    scope["_project_out"](model, output, rope, torch.arange(rows).view(1, rows))
    delta = _grouped_delta(woa, x)
    assert delta.any()
    want = delta if runs_bf16 else base.double() + delta
    got = model.wo_b.call_args.args[0]
    assert torch.equal(got.double(), want.reshape(1, rows, -1))


def test_an_adapted_wo_a_keeps_off_the_epilogue_that_quantizes_its_output():
    log, supported = Mock(), Mock(return_value=True)
    scope = _attention_methods(
        {"process_weights_after_loading"},
        {
            "has_adapter": has_adapter,
            "_log_woa_quant_path": log,
            "batched_gemm_a8w8_mxscale_bpreshuffle_fused_quant_supported": supported,
        },
    )
    fields = {
        "weight": torch.empty(GROUPS * O_RANK, WIDTH),
        "weight_scale": torch.empty(GROUPS * O_RANK // 32, WIDTH // 32),
    }
    for woa, fused in (
        (SimpleNamespace(output_hook=None, **fields), True),
        (_adapted_woa(**fields), False),
    ):
        model = SimpleNamespace(
            wo_a=woa,
            wo_b=SimpleNamespace(native_a8_group_rows=1, runs_bf16=False),
            groups=GROUPS,
            o_rank=O_RANK,
        )
        scope["process_weights_after_loading"](model)
        assert model._fuse_woa_quant is fused
