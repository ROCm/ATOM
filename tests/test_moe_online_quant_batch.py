# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2024-2026 ATOM Project Contributors

"""Numerical tests for batched MoE online re-quantization."""

from types import SimpleNamespace

import pytest
import torch
from conftest import require_gpu_stack
from torch import nn

aiter = require_gpu_stack("aiter", reason="needs the AITER GPU kernel library")

from aiter import QuantType, dtypes

import atom.model_ops.moe as moe_mod
from atom.model_ops.moe import FusedMoE
from atom.quant_spec import LayerQuantConfig
from atom.quantization.quark.utils import (
    dequant_moe_weight_online,
    dequant_weight_online,
    quant_weight_online,
)


def _quantize_expertwise(weight, scale):
    """Reference the old w1/w3-per-expert implementation."""
    experts, rows, _ = weight.shape
    half_rows = rows // 2
    scale_half_rows = scale.shape[1] // 2
    quantized = []
    quant_scales = []
    for expert in range(experts):
        expert_q = []
        expert_s = []
        for row_slice, scale_slice in (
            (slice(0, half_rows), slice(0, scale_half_rows)),
            (slice(half_rows, rows), slice(scale_half_rows, scale.shape[1])),
        ):
            bf16 = dequant_weight_online(
                weight[expert, row_slice].contiguous(),
                scale[expert, scale_slice].contiguous(),
                QuantType.per_1x128,
                torch.float8_e4m3fnuz,
            )
            q_weight, q_scale = quant_weight_online(
                bf16,
                online_quant_type=QuantType.per_1x32,
                online_quant_dtype=dtypes.fp4x2,
            )
            expert_q.append(q_weight)
            expert_s.append(q_scale)
        quantized.append(torch.cat(expert_q))
        quant_scales.append(torch.cat(expert_s))
    return torch.stack(quantized), torch.stack(quant_scales)


def test_batched_dequant_quant_matches_expertwise():
    torch.manual_seed(7)
    experts, rows, cols = 3, 512, 256
    weight = torch.randn(experts, rows, cols, device="cuda").to(torch.float8_e4m3fnuz)
    scale = torch.rand(experts, rows // 128, cols // 128, device="cuda") + 0.125

    bf16 = dequant_moe_weight_online(
        weight,
        scale,
        QuantType.per_1x128,
        torch.float8_e4m3fnuz,
    )
    batch_q, batch_s = quant_weight_online(
        bf16,
        online_quant_type=QuantType.per_1x32,
        online_quant_dtype=dtypes.fp4x2,
    )
    batch_q = batch_q.reshape(experts, rows, cols // 2)
    batch_s = batch_s.reshape(experts, rows, cols // 32)
    ref_q, ref_s = _quantize_expertwise(weight, scale)
    torch.cuda.synchronize()

    assert torch.equal(batch_q.view(torch.uint8), ref_q.view(torch.uint8))
    assert torch.equal(batch_s.view(torch.uint8), ref_s.view(torch.uint8))


@pytest.mark.parametrize(
    ("quant_type", "scale_shape"),
    [
        (QuantType.per_Token, lambda e, n, k: (e, n)),
        (QuantType.per_1x32, lambda e, n, k: (e, n, k // 32)),
    ],
)
def test_batched_dequant_matches_expertwise_for_row_local_sources(
    quant_type, scale_shape
):
    torch.manual_seed(9)
    experts, rows, cols = 3, 64, 256
    weight = torch.randn(experts, rows, cols, device="cuda").to(torch.float8_e4m3fnuz)
    if quant_type == QuantType.per_Token:
        scale = torch.rand(scale_shape(experts, rows, cols), device="cuda") + 0.125
    else:
        # Raw E8M0 code 127 represents a scale of one.
        scale = torch.full(
            scale_shape(experts, rows, cols),
            127,
            dtype=torch.uint8,
            device="cuda",
        )

    batched = dequant_moe_weight_online(
        weight,
        scale,
        quant_type,
        torch.float8_e4m3fnuz,
    )
    reference = torch.cat(
        [
            dequant_weight_online(
                weight[expert].contiguous(),
                scale[expert].contiguous(),
                quant_type,
                torch.float8_e4m3fnuz,
            )
            for expert in range(experts)
        ]
    )
    torch.cuda.synchronize()

    assert torch.equal(batched, reference)


def test_batched_dequant_unquantized_is_zero_copy_view():
    weight = torch.randn(3, 8, 32, device="cuda")
    flat = dequant_moe_weight_online(weight, None, QuantType.No)

    assert flat.shape == (24, 32)
    assert flat.untyped_storage().data_ptr() == weight.untyped_storage().data_ptr()


@pytest.mark.parametrize(
    "target_quant_type",
    [
        QuantType.per_Token,
        QuantType.per_1x32,
        QuantType.per_1x128,
    ],
)
def test_batched_path_matches_expertwise_fp8_targets(monkeypatch, target_quant_type):
    torch.manual_seed(10)
    monkeypatch.setenv("ATOM_ONLINE_QUANT_MOE_EXPERT_BATCH_SIZE", "2")
    experts, intermediate, hidden = 3, 256, 256
    old_w13 = torch.randn(
        experts,
        2 * intermediate,
        hidden,
        dtype=torch.bfloat16,
        device="cuda",
    )
    old_w2 = torch.randn(
        experts,
        hidden,
        intermediate,
        dtype=torch.bfloat16,
        device="cuda",
    )

    target_w13 = torch.empty(
        experts,
        2 * intermediate,
        hidden,
        dtype=dtypes.fp8,
        device="cuda",
    )
    target_w2 = torch.empty(
        experts,
        hidden,
        intermediate,
        dtype=dtypes.fp8,
        device="cuda",
    )
    if target_quant_type == QuantType.per_Token:
        target_w13_scale = torch.zeros(
            experts, 2 * intermediate, dtype=torch.float32, device="cuda"
        )
        target_w2_scale = torch.zeros(
            experts, hidden, dtype=torch.float32, device="cuda"
        )
    elif target_quant_type == QuantType.per_1x32:
        target_w13_scale = torch.empty(
            experts,
            2 * intermediate,
            hidden // 32,
            dtype=dtypes.fp8_e8m0,
            device="cuda",
        )
        target_w2_scale = torch.empty(
            experts,
            hidden,
            intermediate // 32,
            dtype=dtypes.fp8_e8m0,
            device="cuda",
        )
        target_w13_scale.view(torch.uint8).zero_()
        target_w2_scale.view(torch.uint8).zero_()
    else:
        target_w13_scale = torch.zeros(
            experts,
            2 * (intermediate // 128),
            hidden // 128,
            dtype=torch.float32,
            device="cuda",
        )
        target_w2_scale = torch.zeros(
            experts,
            hidden // 128,
            intermediate // 128,
            dtype=torch.float32,
            device="cuda",
        )

    layer = SimpleNamespace(
        local_num_experts=experts,
        intermediate_size_per_partition=intermediate,
        hidden_size=hidden,
        w13_weight=SimpleNamespace(data=target_w13),
        w2_weight=SimpleNamespace(data=target_w2),
        w13_weight_scale=SimpleNamespace(data=target_w13_scale),
        w2_weight_scale=SimpleNamespace(data=target_w2_scale),
    )
    FusedMoE._online_quant_row_local_batched(
        layer,
        old_w13_data=old_w13,
        old_w2_data=old_w2,
        old_w13_scale=None,
        old_w2_scale=None,
        source_quant_type=QuantType.No,
        source_quant_dtype=torch.bfloat16,
        online_quant_type=target_quant_type,
        online_quant_dtype=dtypes.fp8,
    )

    ref_w13 = []
    ref_w13_scale = []
    ref_w2 = []
    ref_w2_scale = []
    for expert in range(experts):
        w13_parts = []
        w13_scale_parts = []
        for rows in (
            slice(0, intermediate),
            slice(intermediate, 2 * intermediate),
        ):
            q_weight, q_scale = quant_weight_online(
                old_w13[expert, rows],
                online_quant_type=target_quant_type,
                online_quant_dtype=dtypes.fp8,
            )
            w13_parts.append(q_weight)
            w13_scale_parts.append(q_scale)
        ref_w13.append(torch.cat(w13_parts))
        ref_w13_scale.append(torch.cat(w13_scale_parts))

        q_weight, q_scale = quant_weight_online(
            old_w2[expert],
            online_quant_type=target_quant_type,
            online_quant_dtype=dtypes.fp8,
        )
        ref_w2.append(q_weight)
        ref_w2_scale.append(q_scale)

    ref_w13 = torch.stack(ref_w13)
    ref_w13_scale = torch.stack(ref_w13_scale)
    ref_w2 = torch.stack(ref_w2)
    ref_w2_scale = torch.stack(ref_w2_scale)
    torch.cuda.synchronize()

    assert torch.equal(
        target_w13.view(torch.uint8),
        ref_w13.view(torch.uint8),
    )
    assert torch.equal(
        target_w2.view(torch.uint8),
        ref_w2.view(torch.uint8),
    )
    if target_quant_type == QuantType.per_Token:
        ref_w13_scale = ref_w13_scale.squeeze(-1)
        ref_w2_scale = ref_w2_scale.squeeze(-1)
    if target_quant_type == QuantType.per_1x32:
        target_w13_scale = target_w13_scale.view(torch.uint8)
        target_w2_scale = target_w2_scale.view(torch.uint8)
        ref_w13_scale = ref_w13_scale.view(torch.uint8)
        ref_w2_scale = ref_w2_scale.view(torch.uint8)
    assert torch.equal(target_w13_scale, ref_w13_scale)
    assert torch.equal(target_w2_scale, ref_w2_scale)


def test_batched_path_preserves_target_padding(monkeypatch):
    torch.manual_seed(11)
    monkeypatch.setenv("ATOM_ONLINE_QUANT_MOE_EXPERT_BATCH_SIZE", "2")
    experts, intermediate, hidden = 3, 256, 256
    padded_intermediate, padded_hidden = 512, 512

    old_w13 = torch.randn(experts, 2 * intermediate, hidden, device="cuda").to(
        torch.float8_e4m3fnuz
    )
    old_w2 = torch.randn(experts, hidden, intermediate, device="cuda").to(
        torch.float8_e4m3fnuz
    )
    old_w13_scale = (
        torch.rand(
            experts,
            2 * (intermediate // 128),
            hidden // 128,
            device="cuda",
        )
        + 0.125
    )
    old_w2_scale = (
        torch.rand(
            experts,
            hidden // 128,
            intermediate // 128,
            device="cuda",
        )
        + 0.125
    )

    target_w13 = torch.empty(
        experts,
        2 * padded_intermediate,
        padded_hidden // 2,
        dtype=dtypes.fp4x2,
        device="cuda",
    )
    target_w2 = torch.empty(
        experts,
        padded_hidden,
        padded_intermediate // 2,
        dtype=dtypes.fp4x2,
        device="cuda",
    )
    target_w13.view(torch.uint8).zero_()
    target_w2.view(torch.uint8).zero_()
    target_w13_scale = torch.zeros(
        experts,
        2 * padded_intermediate,
        padded_hidden // 32,
        dtype=torch.uint8,
        device="cuda",
    )
    target_w2_scale = torch.zeros(
        experts,
        padded_hidden,
        padded_intermediate // 32,
        dtype=torch.uint8,
        device="cuda",
    )
    layer = SimpleNamespace(
        local_num_experts=experts,
        intermediate_size_per_partition=intermediate,
        hidden_size=hidden,
        w13_weight=SimpleNamespace(data=target_w13),
        w2_weight=SimpleNamespace(data=target_w2),
        w13_weight_scale=SimpleNamespace(data=target_w13_scale),
        w2_weight_scale=SimpleNamespace(data=target_w2_scale),
    )

    FusedMoE._online_quant_row_local_batched(
        layer,
        old_w13_data=old_w13,
        old_w2_data=old_w2,
        old_w13_scale=old_w13_scale,
        old_w2_scale=old_w2_scale,
        source_quant_type=QuantType.per_1x128,
        source_quant_dtype=torch.float8_e4m3fnuz,
        online_quant_type=QuantType.per_1x32,
        online_quant_dtype=dtypes.fp4x2,
    )
    torch.cuda.synchronize()

    ref_w13, ref_w13_scale = _quantize_expertwise(old_w13, old_w13_scale)
    ref_w2 = []
    ref_w2_scale = []
    for expert in range(experts):
        bf16 = dequant_weight_online(
            old_w2[expert].contiguous(),
            old_w2_scale[expert].contiguous(),
            QuantType.per_1x128,
            torch.float8_e4m3fnuz,
        )
        q_weight, q_scale = quant_weight_online(
            bf16,
            online_quant_type=QuantType.per_1x32,
            online_quant_dtype=dtypes.fp4x2,
        )
        ref_w2.append(q_weight)
        ref_w2_scale.append(q_scale)
    ref_w2 = torch.stack(ref_w2)
    ref_w2_scale = torch.stack(ref_w2_scale)
    torch.cuda.synchronize()

    assert torch.equal(
        target_w13[:, :intermediate, : hidden // 2].view(torch.uint8),
        ref_w13[:, :intermediate].view(torch.uint8),
    )
    assert torch.equal(
        target_w13[
            :,
            padded_intermediate : padded_intermediate + intermediate,
            : hidden // 2,
        ].view(torch.uint8),
        ref_w13[:, intermediate:].view(torch.uint8),
    )
    assert torch.equal(
        target_w2[:, :hidden, : intermediate // 2].view(torch.uint8),
        ref_w2.view(torch.uint8),
    )
    assert torch.equal(
        target_w13_scale[:, :intermediate, : hidden // 32],
        ref_w13_scale[:, :intermediate].view(torch.uint8),
    )
    assert torch.equal(
        target_w13_scale[
            :,
            padded_intermediate : padded_intermediate + intermediate,
            : hidden // 32,
        ],
        ref_w13_scale[:, intermediate:].view(torch.uint8),
    )
    assert torch.equal(
        target_w2_scale[:, :hidden, : intermediate // 32],
        ref_w2_scale.view(torch.uint8),
    )

    # All target-only padding remains at the zero initialization expected by
    # Mxfp4MoEMethod.create_weights.
    target_w13_bytes = target_w13.view(torch.uint8)
    target_w2_bytes = target_w2.view(torch.uint8)
    assert (
        target_w13_bytes[:, intermediate:padded_intermediate].count_nonzero().item()
        == 0
    )
    assert (
        target_w13_bytes[:, padded_intermediate + intermediate :].count_nonzero().item()
        == 0
    )
    assert target_w2_bytes[:, hidden:].count_nonzero().item() == 0
    assert target_w2_bytes[:, :hidden, intermediate // 2 :].count_nonzero().item() == 0


def test_batched_path_trims_the_source_intermediate_padding(monkeypatch):
    """An MXFP4 source pads the intermediate rows; each converted half (and
    w2's columns) is the unpadded rows' quantization."""
    torch.manual_seed(12)
    monkeypatch.setenv("ATOM_ONLINE_QUANT_MOE_EXPERT_BATCH_SIZE", "2")
    experts, inter, padded, hidden = 3, 192, 256, 256
    old_w13 = torch.randn(
        experts, 2 * padded, hidden, dtype=torch.bfloat16, device="cuda"
    )
    old_w2 = torch.randn(experts, hidden, padded, dtype=torch.bfloat16, device="cuda")
    w13 = torch.empty(experts, 2 * inter, hidden, dtype=dtypes.fp8, device="cuda")
    w2 = torch.empty(experts, hidden, inter, dtype=dtypes.fp8, device="cuda")
    w13_s = torch.zeros(experts, 2 * inter, dtype=torch.float32, device="cuda")
    w2_s = torch.zeros(experts, hidden, dtype=torch.float32, device="cuda")
    layer = SimpleNamespace(
        local_num_experts=experts,
        intermediate_size_per_partition=inter,
        hidden_size=hidden,
        w13_weight=SimpleNamespace(data=w13),
        w2_weight=SimpleNamespace(data=w2),
        w13_weight_scale=SimpleNamespace(data=w13_s),
        w2_weight_scale=SimpleNamespace(data=w2_s),
    )
    FusedMoE._online_quant_row_local_batched(
        layer,
        old_w13_data=old_w13,
        old_w2_data=old_w2,
        old_w13_scale=None,
        old_w2_scale=None,
        source_quant_type=QuantType.No,
        source_quant_dtype=torch.bfloat16,
        online_quant_type=QuantType.per_Token,
        online_quant_dtype=dtypes.fp8,
    )

    def quant(x):
        q, s = quant_weight_online(
            x.contiguous(),
            online_quant_type=QuantType.per_Token,
            online_quant_dtype=dtypes.fp8,
        )
        return q.view(torch.uint8), s.squeeze(-1)

    for e in range(experts):
        for rows, src in (
            (slice(0, inter), old_w13[e, :inter]),
            (slice(inter, 2 * inter), old_w13[e, padded : padded + inter]),
        ):
            q, s = quant(src)
            assert torch.equal(w13[e, rows].view(torch.uint8), q)
            assert torch.equal(w13_s[e, rows], s)
        q, s = quant(old_w2[e, :, :inter])
        assert torch.equal(w2[e].view(torch.uint8), q)
        assert torch.equal(w2_s[e], s)


def test_per_expert_path_trims_the_source_intermediate_padding(monkeypatch):
    """A per-token target at TP 2 gathers w2, so the conversion runs the
    per-expert loop: it quantizes an MXFP4 source's unpadded w1/w3 rows and w2
    columns."""
    torch.manual_seed(13)
    experts, inter, padded, hidden = 2, 64, 128, 64
    source = LayerQuantConfig(quant_type=QuantType.per_1x32, quant_dtype=dtypes.fp4x2)
    target = LayerQuantConfig(quant_type=QuantType.per_Token, quant_dtype=dtypes.fp8)

    def mxfp4(rows, cols):
        bytes_ = torch.randint(0, 256, (experts, rows, cols // 2), dtype=torch.uint8)
        scale = torch.randint(120, 131, (experts, rows, cols // 32), dtype=torch.uint8)
        return bytes_.view(dtypes.fp4x2), scale.view(dtypes.fp8_e8m0)

    w13, w13_s = mxfp4(2 * padded, hidden)
    w2, w2_s = mxfp4(hidden, padded)

    class Target:
        def create_weights(self, layer, **_kwargs):
            pass  # the stubbed loaders below take the quantized tensors

    monkeypatch.setattr(moe_mod, "Fp8MoEMethod", lambda *_a, **_k: Target())
    quantized = []
    monkeypatch.setattr(
        moe_mod,
        "quant_weight_online",
        lambda w, **_k: quantized.append(w.clone()) or (w, None),
    )
    monkeypatch.setattr(
        moe_mod, "get_tp_group", lambda: SimpleNamespace(all_gather=lambda x, dim: x)
    )
    layer = SimpleNamespace(
        online_quant=True,
        quant_config=SimpleNamespace(get_layer_quant_config=lambda *_a, **_k: target),
        layer_name="model.layers.0.ffn.experts",
        layer_quant_config=source,
        source_is_nvfp4=False,
        params_dtype=dtypes.fp4x2,
        quant_method=SimpleNamespace(
            hidden_pad=0,
            intermediate_pad=padded - inter,
            need_normalize_e4m3fn_to_e4m3fnuz=False,
        ),
        w13_bias=None,
        has_bias=False,
        moe_config=SimpleNamespace(),
        moe_quant_params={"params_dtype": dtypes.fp4x2},
        _stream_online_quant=False,
        local_num_experts=experts,
        intermediate_size_per_partition=inter,
        hidden_size=hidden,
        use_ep=False,
        tp_size=2,
        tp_rank=0,
        w13_weight=nn.Parameter(w13, requires_grad=False),
        w2_weight=nn.Parameter(w2, requires_grad=False),
        w13_weight_scale=nn.Parameter(w13_s, requires_grad=False),
        w2_weight_scale=nn.Parameter(w2_s, requires_grad=False),
        _copy_quant_storage=FusedMoE._copy_quant_storage,
        _load_model_weight_or_group_weight_scale=lambda **_k: None,
        _load_quant_weight_scale=lambda **_k: None,
    )
    FusedMoE._online_quant(layer)

    assert len(quantized) == 3 * experts
    for e in range(experts):
        full13 = dequant_weight_online(
            w13[e], w13_s[e], source.quant_type, source.quant_dtype
        )
        full2 = dequant_weight_online(
            w2[e], w2_s[e], source.quant_type, source.quant_dtype
        )
        w1, w3, w2_q = quantized[3 * e : 3 * e + 3]
        assert torch.equal(w1, full13[:inter])
        assert torch.equal(w3, full13[padded : padded + inter])
        assert torch.equal(w2_q, full2[:, :inter])


@pytest.mark.parametrize(("hidden_pad", "bias"), [(64, None), (0, torch.zeros(1))])
def test_mxfp4_source_with_hidden_padding_or_bias_is_refused(hidden_pad, bias):
    """The converted experts carry neither an MXFP4 source's hidden padding nor
    its expert bias, which their consumers keep."""
    target = LayerQuantConfig(quant_type=QuantType.per_Token, quant_dtype=dtypes.fp8)
    layer = SimpleNamespace(
        online_quant=True,
        quant_config=SimpleNamespace(get_layer_quant_config=lambda *_a, **_k: target),
        layer_name="model.layers.0.ffn.experts",
        layer_quant_config=LayerQuantConfig(
            quant_type=QuantType.per_1x32, quant_dtype=dtypes.fp4x2
        ),
        source_is_nvfp4=False,
        params_dtype=dtypes.fp4x2,
        quant_method=SimpleNamespace(hidden_pad=hidden_pad),
        w13_bias=bias,
    )
    with pytest.raises(NotImplementedError, match="hidden padding or expert bias"):
        FusedMoE._online_quant(layer)


def test_batched_w2_global_scale_keeps_finite_peak_next_to_nan(monkeypatch):
    if not torch.cuda.is_available() or dtypes.fp8 != torch.float8_e4m3fnuz:
        pytest.skip("requires a GPU with E4M3FNUZ weights")
    experts, hidden, inter = 9, 64, 64
    device = torch.device("cuda")
    # Each byte encodes +1 in both nibbles. The right half of a row
    # can still determine its full-row scale when the left block is NaN.
    packed = torch.full(
        (experts, hidden, inter // 2), 0x22, dtype=torch.uint8, device=device
    ).view(dtypes.fp4x2)
    scales = torch.full(
        (experts, hidden, inter // 32), 127, dtype=torch.uint8, device=device
    )
    scales[:, ::2, 0] = 255
    scales[:, ::2, 1] = 132
    monkeypatch.setattr(torch, "get_default_dtype", lambda: torch.bfloat16)
    gate = packed.view(torch.uint8).repeat(1, 2, 1).view(dtypes.fp4x2)
    gate_scales = torch.full_like(scales.repeat(1, 2, 1), 127)
    layer = SimpleNamespace(
        local_num_experts=experts,
        intermediate_size_per_partition=inter,
        w13_weight=torch.empty(
            experts, 2 * inter, hidden, device=device, dtype=dtypes.fp8
        ),
        w13_weight_scale=torch.empty(experts, 2 * inter, device=device),
        w2_weight=torch.empty(experts, hidden, inter, device=device, dtype=dtypes.fp8),
        w2_weight_scale=torch.empty(experts, hidden, device=device),
    )
    group = object()
    calls = []

    def reduce_peer(tensor, op, group):
        calls.append((tensor.numel(), op, group))
        # Peer ranks also rely on this shard to contribute its finite peak.
        assert (tensor.view(-1, hidden)[:, ::2] == 32).all()
        assert (tensor.view(-1, hidden)[:, 1::2] == 1).all()
        # The other shard contains only +4.
        tensor.copy_(torch.fmax(tensor, torch.full_like(tensor, 4)))

    monkeypatch.setattr(torch.distributed, "all_reduce", reduce_peer)
    FusedMoE._online_quant_row_local_batched(
        layer,
        gate,
        packed,
        gate_scales,
        scales,
        QuantType.per_1x32,
        dtypes.fp4x2,
        QuantType.per_Token,
        dtypes.fp8,
        w2_scale_group=group,
    )
    assert calls == [
        (bs * hidden, torch.distributed.ReduceOp.MAX, group) for bs in (8, 1)
    ]
    local = dequant_moe_weight_online(packed, scales, QuantType.per_1x32, dtypes.fp4x2)
    full = torch.cat((local, torch.full_like(local, 4)), dim=1)
    q, s = quant_weight_online(full, QuantType.per_Token, dtypes.fp8)
    assert torch.equal(
        layer.w2_weight.view(torch.uint8),
        q[:, :inter].reshape_as(layer.w2_weight).view(torch.uint8),
    )
    assert torch.equal(layer.w2_weight_scale, s.reshape_as(layer.w2_weight_scale))


@pytest.mark.parametrize("local_cus,peer_cus", [(80, 80), (80, 304), (304, 80)])
def test_w2_scale_collective_agrees_with_peer(monkeypatch, local_cus, peer_cus):
    class Group:
        cpu_group = object()
        device = torch.device("cuda:0")

    group = Group()
    props = SimpleNamespace(gcnArchName="gfx942", multi_processor_count=local_cus)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _: props)
    votes = []

    def agree(supported, group):
        assert group is Group.cpu_group
        votes.append(supported)
        return supported and peer_cus == 80

    monkeypatch.setattr(moe_mod, "group_agree", agree)
    for _ in range(2):
        assert moe_mod._all_tp_ranks_mi308x(group) == (local_cus == peer_cus == 80)
    assert votes == [int(local_cus == 80)]


def test_bounded_mxfp4_decode_matches_eager_across_experts(monkeypatch):
    generator = torch.Generator().manual_seed(4415)
    packed = torch.randint(256, (2, 7, 64), dtype=torch.uint8, generator=generator)
    scales = torch.randint(256, (2, 7, 4), dtype=torch.uint8, generator=generator)
    scales[1, 2, 0] = 255
    source = packed.view(dtypes.fp4x2)
    reference = dequant_moe_weight_online(
        source, scales, QuantType.per_1x32, dtypes.fp4x2
    )
    calls = []

    def decode(weight, *args):
        calls.append(weight.numel())
        return dequant_weight_online(weight, *args)

    monkeypatch.setattr(moe_mod, "_MXFP4_DECODE_CHUNK_BYTES", 3 * 64)
    monkeypatch.setattr(moe_mod, "dequant_weight_online", decode)
    actual = moe_mod._dequant_mxfp4_bounded(source, scales)
    assert calls == [192, 192, 192, 192, 128]
    assert torch.equal(actual.view(torch.uint8), reference.view(torch.uint8))


def test_row_max_batch_decodes_mxfp8_as_eight_bit_values(monkeypatch):
    # MXFP8 shares the 1x32 scale layout with MXFP4. Its bytes each hold one value.
    inter, hidden = 32, 64
    dtype = torch.float8_e4m3fnuz
    gate = torch.full((1, 2 * inter, hidden), 2.0).to(dtype)
    down = torch.full((1, hidden, inter), 3.0).to(dtype)
    gate_scale = torch.full((1, 2 * inter, hidden // 32), 128, dtype=torch.uint8)
    down_scale = torch.full((1, hidden, inter // 32), 129, dtype=torch.uint8)
    layer = SimpleNamespace(
        local_num_experts=1,
        intermediate_size_per_partition=inter,
        w13_weight=torch.empty(gate.shape),
        w2_weight=torch.empty(down.shape),
        w13_weight_scale=torch.empty(gate.shape[:2]),
        w2_weight_scale=torch.empty(down.shape[:2]),
    )
    monkeypatch.setattr(moe_mod, "_MXFP4_DECODE_CHUNK_BYTES", 16)
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        moe_mod,
        "quant_weight_online",
        lambda x, **kwargs: (x, x.new_ones((x.shape[0], 1))),
    )
    FusedMoE._online_quant_row_local_batched(
        layer,
        gate,
        down,
        gate_scale,
        down_scale,
        QuantType.per_1x32,
        dtype,
        QuantType.per_Token,
        dtype,
        w2_scale_group=object(),
    )
    assert (layer.w13_weight == 4).all()
    assert (layer.w2_weight == 12).all()
