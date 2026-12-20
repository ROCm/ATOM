# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Attention output projection dispatch and quantized handoff to wo_b."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from aiter_stub import atom_under_stubs


@pytest.fixture(scope="module")
def modules():
    with atom_under_stubs() as load:
        yield SimpleNamespace(
            attention=load("atom.models.deepseek_v41.attention"),
            topology=load("atom.models.deepseek_v41.config"),
            metadata=load("atom.model_ops.attentions.deepseek_v41.metadata"),
            plugin=load("atom.plugin.prepare"),
            linear=load("atom.model_ops.linear"),
            layernorm=load("atom.model_ops.layernorm"),
        )


@pytest.mark.parametrize("fused_attention", [False, True])
@pytest.mark.parametrize("fused_woa", [False, True])
@pytest.mark.parametrize("leading_shape", [(1, 3), (2, 2)])
def test_attention_output_projection(
    modules, monkeypatch, fused_attention, fused_woa, leading_shape
):
    attention = modules.attention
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
    monkeypatch.setattr(attention, "inverse_rope_group_quant", inverse)
    monkeypatch.setattr(attention, "batched_gemm_a8w8_mxscale_bpreshuffle", plain)
    monkeypatch.setattr(
        attention, "batched_gemm_a8w8_mxscale_bpreshuffle_fused_quant", fused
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
    project = attention.Attention._project_quantized_out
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
        result = attention.Attention._project_out(model, output, rope, positions)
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


@pytest.mark.parametrize("bounded", [False, True])
def test_forward_passes_step_only_for_full_rows(modules, monkeypatch, bounded):
    attention = modules.attention
    monkeypatch.setattr(attention, "join_stream", Mock())
    model = Mock(heads=2, head_dim=16)
    model.project_qkv.return_value = (object(), object())
    model._use_fused_attention.return_value = False
    model._a8w4_fusions.return_value = (False, False)
    model.qk_norm.return_value = (object(), None, object())
    queries = Mock() if bounded else None
    if bounded:
        queries.take.return_value = (object(), None)
    cache, step, rope = Mock(), object(), object()
    attention.Attention.forward(model, object(), None, cache, step, rope, queries)
    model._project_out.assert_called_once_with(
        model._attend.return_value.view_as.return_value,
        rope,
        queries.positions if bounded else cache.rope_positions.return_value,
        None if bounded else step,
    )


@pytest.mark.parametrize(
    "case",
    [
        "decode",
        "flag-off",
        "tp2",
        "no-device",
        "gfx950",
        "other-cu-count",
        "prefill",
        "vllm-prompt",
        "vllm-decode",
        "tentative",
        "bounded",
        "multiple-rows",
        "other-k",
        "other-rank",
        "float32",
        "cpu-input",
        "strided-input",
        "strided-weight",
        "bf16-wo-b",
        "per-tensor",
        "wrong-fp8",
        "static-scale",
    ],
)
def test_bf16_projection_handoff(modules, monkeypatch, case):
    """Exercise the constructor and dispatch with CPU tensors and stubbed GPU ops."""
    framework = "vllm" if case.startswith("vllm-") else "atom"
    monkeypatch.setattr(modules.plugin, "_CURRENT_FRAMEWORK", framework)
    monkeypatch.setenv("ATOM_DSV41_DECODE_WOA_FP8", "0" if case == "flag-off" else "1")
    props = SimpleNamespace(
        gcnArchName="gfx950" if case == "gfx950" else "gfx942:sramecc+:xnack-",
        multi_processor_count=304 if case == "other-cu-count" else 80,
    )
    monkeypatch.setattr(torch.cuda, "is_available", lambda: case != "no-device")
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: props)
    monkeypatch.setattr(
        torch.Tensor, "is_cuda", property(lambda self: case != "cpu-input")
    )

    # Keep the local shape fixed when varying TP so the shape guard cannot
    # mask a missing topology check in the constructor.
    tp = 2 if case == "tp2" else 4
    rows = 2 if case == "multiple-rows" else 1
    rank = 512 if case == "other-rank" else 1024
    k = 2048 if case == "other-k" else 4096
    dtype = torch.float32 if case == "float32" else torch.bfloat16
    config = SimpleNamespace(
        num_attention_heads=16 * tp,
        head_dim=k // 8,
        o_groups=2 * tp,
        o_lora_rank=rank,
        q_lora_rank=32,
        hidden_size=32,
        fp4ptpc=True,
        rms_norm_eps=1e-6,
    )
    group = SimpleNamespace(rank_in_group=0, world_size=tp)
    for module in (modules.attention, modules.linear):
        monkeypatch.setattr(module, "get_tp_group", lambda: group)
    monkeypatch.setattr(
        modules.layernorm, "get_tensor_model_parallel_world_size", lambda: tp
    )
    monkeypatch.setattr(modules.linear, "native_group32_runs_bf16", lambda rows: True)
    spec = modules.topology.LayerAttentionSpec(
        0, 0, modules.topology.AttentionMode.WINDOW
    )
    attention = modules.attention
    model = attention.Attention(config, spec)

    weight = torch.ones(2 * rank, k, dtype=dtype)
    if case == "strided-weight":
        weight = weight.t().contiguous().t()
    model.wo_a.weight = torch.nn.Parameter(weight, requires_grad=False)
    if case == "bf16-wo-b":
        model.wo_b.runs_bf16 = True
    elif case == "per-tensor":
        model.wo_b.quant_type = attention.QuantType.per_Tensor
    elif case == "wrong-fp8":
        model.wo_b.params_dtype = torch.float8_e4m3fn
    elif case == "static-scale":
        model.wo_b.input_scale = torch.tensor(0.25)
    wo_b = Mock()
    monkeypatch.setattr(model.wo_b, "forward", wo_b)
    q = torch.empty(1, 2048, dtype=torch.float8_e4m3fnuz)
    scale = torch.tensor([[0.25]])
    fused = Mock(return_value=(q, scale))
    monkeypatch.setattr(attention, "woa_m1_fp8", fused)
    output = torch.zeros(1, rows, 16, config.head_dim, dtype=dtype)
    # Eager vLLM uses the core forward and can leave is_prefill unset even
    # for a fresh one-token prompt. Both plugin cases then look like decode.
    start = 0 if case in ("prefill", "vllm-prompt") else 1
    step = modules.metadata.prepare_batch_step(
        tuple(modules.metadata.RequestSpan(i, start, i, 1, i) for i in range(rows)),
        "cpu",
        block_tables=[[i] for i in range(rows)],
        is_prefill=case == "prefill",
        tentative=case == "tentative",
    )
    if framework == "vllm":
        assert step.decode
    positions = step.positions
    rotated = torch.ones_like(output)
    if case == "strided-input":
        rotated = torch.ones(*output.shape, 2, dtype=dtype)[..., 0]
    rope = Mock(return_value=rotated)
    result = model._project_out(
        output, rope, positions, None if case == "bounded" else step
    )
    rope.assert_called_once()
    assert rope.call_args.args[0].data_ptr() == output.data_ptr()
    assert rope.call_args.args[1].data_ptr() == positions.data_ptr()
    assert rope.call_args.kwargs == {"inverse": True}
    wo_b.assert_called_once()
    (activation,), kwargs = wo_b.call_args
    assert result is wo_b.return_value
    assert activation.shape == (1, rows, 2 * rank)
    if case == "decode":
        fused.assert_called_once()
        x, w = fused.call_args.args
        assert x.shape == (1, 2, 4096) and x.data_ptr() == rotated.data_ptr()
        assert w.shape == (2, 1024, 4096) and w.data_ptr() == weight.data_ptr()
        assert activation.dtype == q.dtype and activation.data_ptr() == q.data_ptr()
        assert kwargs["x_scale"].shape == (1, 1, 1)
        assert (
            kwargs["x_scale"].dtype == torch.float32
            and kwargs["x_scale"].data_ptr() == scale.data_ptr()
        )
    else:
        fused.assert_not_called()
        assert activation.dtype == dtype and not kwargs
        assert torch.all(activation == k)
