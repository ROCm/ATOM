# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Exercise ATOM's actual parallel loaders with nonuniform compact source scales."""

from types import SimpleNamespace

import pytest
import torch

from atom.quant_spec import LayerQuantConfig


def _config(block_rows=32):
    from aiter import QuantType

    spec = LayerQuantConfig(
        quant_type=QuantType.per_1x32,
        quant_dtype=torch.float8_e4m3fn,
        weight_block_size=(block_rows, 32),
    )
    return SimpleNamespace(get_layer_quant_config=lambda _: spec, online_quant=False)


def _online_quant_config(block_rows=1):
    """A real ``QuantizationConfig``: MXFP8 on disk, ptpc_fp8 online.

    The stub above cannot stand in here -- the decision under test reads the
    *online* side of the config for the layer's own prefix, which only the real
    resolver knows how to answer.
    """
    from transformers import PretrainedConfig

    from atom.config import QuantizationConfig

    hf = PretrainedConfig()
    hf.torch_dtype = torch.bfloat16
    hf.quantization_config = {
        "quant_method": "mxfp8",
        "activation_scheme": "dynamic",
        "weight_block_size": [block_rows, 32],
    }
    return QuantizationConfig(
        hf,
        online_quant_config={
            "global_quant_config": "ptpc_fp8",
            "exclude_layer": ["*block_sparse_moe"],
        },
    )


def test_a_native_w4a8_linear_does_not_ask_for_the_group32_gemm(
    linear_modules, monkeypatch
):
    """Only an FP8 weight can fall back to BF16, so only it asks AITER."""
    from aiter import QuantType

    linear, group = linear_modules
    group.world_size = 1

    def asked(*_):
        raise AssertionError("an FP4 linear asked for the group32 FP8 GEMM")

    monkeypatch.setattr(linear, "native_group32_runs_bf16", asked)
    spec = LayerQuantConfig(
        quant_type=QuantType.per_1x32,
        quant_dtype=torch.float4_e2m1fn_x2,
        weight_block_size=(1, 32),
        activation_dtype=torch.float8_e4m3fn,
    )
    config = SimpleNamespace(get_layer_quant_config=lambda _: spec, online_quant=False)
    module = linear.ReplicatedLinear(64, 32, quant_config=config)
    assert module.native_a8_group_rows == 1 and not module.runs_bf16


def test_an_mxfp4_linear_is_not_an_online_quant_source(linear_modules):
    """Only MoE experts convert from MXFP4."""
    from aiter import QuantType, dtypes

    linear, _ = linear_modules
    target = LayerQuantConfig(quant_type=QuantType.per_Token, quant_dtype=dtypes.fp8)
    module = SimpleNamespace(
        prefix="layers.0.proj",
        quant_type=QuantType.per_1x32,
        params_dtype=torch.float4_e2m1fn_x2,
        quant_config=SimpleNamespace(get_layer_quant_config=lambda *_a, **_k: target),
    )
    with pytest.raises(ValueError, match="MXFP4 linear"):
        linear.LinearBase.online_quantize_weight(module)


def test_online_requantized_source_drops_the_native_layout(linear_modules):
    """MiniMax-M3-MXFP8's attention linears, which online quant overwrites.

    Reading the model-wide `online_quant` flag instead of this layer's own
    answer made every one of them raise at construction, which is a server that
    never starts rather than a layer that picks the other GEMM.
    """
    linear, group = linear_modules
    group.world_size = 1
    module = linear.ColumnParallelLinear(
        128,
        256,
        quant_config=_online_quant_config(),
        prefix="language_model.model.layers.3.self_attn.qkv_proj",
    )
    assert module.native_a8_group_rows is None
    assert module.weight.shape == (256, 128)
    assert module.weight_scale.shape == (256, 4)


def _skip_without_ocp_fp8():
    """No native MXFP8 layout where the platform FP8 is E4M3FNUZ."""
    from aiter import dtypes

    if dtypes.fp8 != torch.float8_e4m3fn:
        pytest.skip("the platform FP8 is E4M3FNUZ: no native MXFP8 layout")


def test_online_excluded_source_keeps_the_native_layout(linear_modules):
    linear, group = linear_modules
    _skip_without_ocp_fp8()
    group.world_size = 1
    module = linear.ColumnParallelLinear(
        128,
        256,
        quant_config=_online_quant_config(),
        prefix="language_model.model.layers.3.block_sparse_moe.shared_experts.gate_up_proj",
    )
    assert module.native_a8_group_rows == 1
    assert module.weight_scale.shape == (256, 4)


def test_online_requantized_32x32_source_still_rejected(linear_modules):
    linear, group = linear_modules
    _skip_without_ocp_fp8()
    group.world_size = 1
    with pytest.raises(ValueError, match="Native group32 A8"):
        linear.ColumnParallelLinear(
            128,
            256,
            quant_config=_online_quant_config(block_rows=32),
            prefix="language_model.model.layers.3.self_attn.qkv_proj",
        )


@pytest.mark.parametrize("kind", ["ColumnParallelLinear", "RowParallelLinear"])
def test_parallel_source_slices_and_scale_alignment(linear_modules, kind):
    linear, group = linear_modules
    torch.manual_seed(333)
    weight = torch.randn(256, 128).to(torch.float8_e4m3fn)
    scales = torch.exp2(torch.arange(32).remainder(8).reshape(8, 4).float() - 4).to(
        torch.float8_e8m0fnu
    )
    from aiter.ops.shuffle import shuffle_weight

    axis = 0 if kind == "ColumnParallelLinear" else 1
    for rank in range(4):
        group.rank_in_group = rank
        module = getattr(linear, kind)(128, 256, quant_config=_config())
        module.weight_loader(module.weight, weight)
        module.weight_loader(module.weight_scale, scales)
        module.process_weights_after_loading()
        shard = weight.chunk(4, axis)[rank].contiguous()
        scale_shard = scales.chunk(4, axis)[rank]
        if linear.native_group32_runs_bf16():
            # Dequantized to BF16 at load, scales folded in.
            block_scale = scale_shard.float().repeat_interleave(32, 0)
            expected = shard.float() * block_scale.repeat_interleave(32, 1)
            assert module.weight.dtype == torch.bfloat16
            assert torch.equal(module.weight.float(), expected.bfloat16().float())
            assert module.weight_scale is None
            continue
        # The shard's bytes, (16, 16)-shuffled where the preshuffled group32
        # GEMM reads it (gfx950); the compact scales stay as loaded.
        preshuffled = linear.weight_is_stored_preshuffled(
            module.quant_type, module.params_dtype, native_group_rows=32
        )
        if preshuffled:
            shard = shuffle_weight(shard, layout=(16, 16))
        assert torch.equal(module.weight.view(torch.uint8), shard.view(torch.uint8))
        assert torch.equal(
            module.weight_scale.view(torch.uint8), scale_shard.view(torch.uint8)
        )
        assert getattr(module.weight, "is_shuffled", False) == preshuffled


@pytest.mark.parametrize("kind", ["ColumnParallelLinear", "RowParallelLinear"])
def test_per_channel_source_slices_with_its_row_scales(
    linear_modules, per_channel_config, kind
):
    """OCP FP8 with one F32 scale an output row: a column-parallel rank keeps
    its rows' scales, a row-parallel one all of them, and whatever FP8 type
    and layout the GEMM stores the weight in, weight times scale is the
    source's."""
    from atom.mono.weights.layer import _unshuffle_linear_weight

    linear, group = linear_modules
    torch.manual_seed(7)
    weight = torch.randn(512, 128).to(torch.float8_e4m3fn)
    scales = torch.rand(512, 1) + 0.5
    axis = 0 if kind == "ColumnParallelLinear" else 1
    for rank in range(4):
        group.rank_in_group = rank
        module = getattr(linear, kind)(128, 512, quant_config=per_channel_config)
        module.weight_loader(module.weight, weight)
        module.weight_loader(module.weight_scale, scales)
        module.process_weights_after_loading()
        shard = weight.chunk(4, axis)[rank]
        scale_shard = scales.chunk(4, 0)[rank] if axis == 0 else scales
        stored = _unshuffle_linear_weight(module.weight)
        assert not module.is_output_padded
        assert torch.equal(
            stored.float() * module.weight_scale.float(), shard.float() * scale_shard
        )


def test_per_channel_linear_restores_leading_dims(
    linear_modules, per_channel_config, monkeypatch
):
    """The per-token quant and the a8w8 GEMM take rows: a (B, T, K) input and
    its (B, T, 1) scale reach them as B * T rows, and the result comes back in
    (B, T, N)."""
    linear, group = linear_modules
    group.world_size = 1
    module = linear.ReplicatedLinear(256, 512, quant_config=per_channel_config)
    seen = []

    def quant(x, quant_dtype, scale=None):
        seen.append(("quant", tuple(x.shape)))
        return x, torch.ones(x.shape[0], 1)

    def gemm(x, weight, x_scale, weight_scale, dtype=None):
        seen.append(("gemm", tuple(x.shape), tuple(x_scale.shape)))
        return torch.arange(x.shape[0] * 512.0).view(x.shape[0], 512)

    module.quant_func = quant
    monkeypatch.setattr(linear, "use_triton_gemm", lambda: False)
    monkeypatch.setattr(linear, "gemm_a8w8_bpreshuffle", gemm)
    rows = torch.arange(6 * 512.0).view(6, 512)
    assert torch.equal(module(torch.randn(2, 3, 256)), rows.view(2, 3, 512))
    assert seen == [("quant", (6, 256)), ("gemm", (6, 256), (6, 1))]
    seen.clear()
    module(torch.randn(2, 3, 256), torch.ones(2, 3, 1))
    assert seen == [("gemm", (6, 256), (6, 1))]


def test_one_token_takes_the_fused_quant_gemv(
    linear_modules, per_channel_config, monkeypatch
):
    """One unquantized token on the preshuffled weight runs AITER's quant +
    GEMV launch, with the layer's own weight and scale."""
    _, module, seen = _fused_dispatch_case(
        linear_modules, per_channel_config, monkeypatch
    )
    token = torch.randn(1, 1, 256, dtype=torch.bfloat16)
    assert torch.equal(module(token), torch.ones(1, 1, 512))
    assert seen == [("fused", (1, 256))]


@pytest.mark.parametrize(
    "case",
    [
        "two_tokens",
        "quantized_input",
        "bias",
        "fp16_output",
        "unshuffled_weight",
        "unsupported_shape",
        "aiter_without_the_op",
    ],
)
def test_the_fused_quant_gemv_leaves_every_other_call_alone(
    linear_modules, per_channel_config, monkeypatch, case
):
    """Each condition the fused launch does not cover keeps the per-token quant
    and the GEMM; a bias still reaches the output."""
    linear, module, seen = _fused_dispatch_case(
        linear_modules, per_channel_config, monkeypatch, bias=case == "bias"
    )
    x = torch.randn(1, 1, 256, dtype=torch.bfloat16)
    args, kwargs, calls = (x,), {}, ["quant", "gemm"]
    if case == "two_tokens":
        args = (torch.randn(2, 256, dtype=torch.bfloat16),)
    elif case == "quantized_input":
        args, calls = (x, torch.ones(1, 1, 1)), ["gemm"]
    elif case == "fp16_output":
        kwargs["otype"] = torch.float16
    elif case == "unshuffled_weight":
        module.weight.is_shuffled = False
    elif case == "unsupported_shape":
        monkeypatch.setattr(
            linear, "gemm_a8w8_bpreshuffle_fused_quant_supported", lambda x, w: False
        )
    elif case == "aiter_without_the_op":
        monkeypatch.setattr(linear, "gemm_a8w8_bpreshuffle_fused_quant", None)
    y = module(*args, **kwargs)
    assert [name for name, *_ in seen] == calls
    if case == "bias":
        assert torch.equal(y, torch.full((1, 1, 512), 3.0))


def _fused_dispatch_case(linear_modules, per_channel_config, monkeypatch, bias=False):
    """A per-channel FP8 linear whose quant, GEMM and fused launch record
    their calls; the fused one is available and accepts any shape."""
    linear, group = linear_modules
    group.world_size = 1
    module = linear.ReplicatedLinear(256, 512, quant_config=per_channel_config)
    module.weight.is_shuffled = True
    if bias:
        module.bias = torch.nn.Parameter(torch.full((512,), 3.0), requires_grad=False)
    seen = []

    def quant(x, quant_dtype, scale=None):
        seen.append(("quant", tuple(x.shape)))
        return x, torch.ones(x.shape[0], 1)

    def gemm(x, weight, x_scale, weight_scale, dtype=None):
        seen.append(("gemm", tuple(x.shape)))
        return torch.zeros(x.shape[0], 512)

    def fused(x, weight, w_scale):
        assert weight is module.weight and w_scale is module.weight_scale
        seen.append(("fused", tuple(x.shape)))
        return torch.ones(1, 512)

    module.quant_func = quant
    monkeypatch.setattr(linear, "use_triton_gemm", lambda: False)
    monkeypatch.setattr(linear, "gemm_a8w8_bpreshuffle", gemm)
    monkeypatch.setattr(linear, "gemm_a8w8_bpreshuffle_fused_quant", fused)
    monkeypatch.setattr(
        linear, "gemm_a8w8_bpreshuffle_fused_quant_supported", lambda x, w: True
    )
    return linear, module, seen


@pytest.mark.skipif(not torch.cuda.is_available(), reason="ROCm GPU required")
def test_fused_quant_gemv_matches_the_two_launches(
    linear_modules, per_channel_config, monkeypatch
):
    """On a loaded wo_b-shaped linear, the one-launch result is the per-token
    quant + GEMM result up to the GEMV's summation order."""
    linear, group = linear_modules
    if linear.gemm_a8w8_bpreshuffle_fused_quant is None:
        pytest.skip("this AITER has no gemm_a8w8_bpreshuffle_fused_quant")
    group.world_size = 1
    torch.manual_seed(5)
    module = linear.ReplicatedLinear(2048, 5120, quant_config=per_channel_config).cuda()
    module.weight_loader(
        module.weight, (torch.randn(5120, 2048) * 8).to(torch.float8_e4m3fn)
    )
    module.weight_loader(module.weight_scale, torch.rand(5120, 1) * 1e-3 + 1e-4)
    module.process_weights_after_loading()
    x = torch.randn(1, 2048, dtype=torch.bfloat16, device="cuda")
    if not linear.gemm_a8w8_bpreshuffle_fused_quant_supported(x, module.weight):
        pytest.skip("the fused quant + GEMV does not take this layer here")
    calls = []
    fused_op = linear.gemm_a8w8_bpreshuffle_fused_quant
    monkeypatch.setattr(
        linear,
        "gemm_a8w8_bpreshuffle_fused_quant",
        lambda *a: calls.append(1) or fused_op(*a),
    )
    fused = module(x)
    monkeypatch.setattr(linear, "gemm_a8w8_bpreshuffle_fused_quant", None)
    ref = module(x)
    assert calls == [1]
    assert (fused != ref).float().mean().item() <= 1e-3
    torch.testing.assert_close(fused, ref, rtol=2**-7, atol=0)


@pytest.mark.parametrize("shard_ids", [None, (0, 1)])
def test_merged_column_splits_compact_scale_rows(linear_modules, shard_ids):
    linear, group = linear_modules
    weight = (
        torch.arange(384 * 64, dtype=torch.float32)
        .remainder(64)
        .reshape(384, 64)
        .to(torch.float8_e4m3fn)
    )
    scales = torch.exp2(torch.arange(24).reshape(12, 2).remainder(5).float()).to(
        torch.float8_e8m0fnu
    )
    for rank in range(4):
        group.rank_in_group = rank
        module = linear.MergedColumnParallelLinear(
            64, [256, 128], quant_config=_config()
        )
        module.weight_loader(module.weight, weight, shard_ids)
        module.weight_loader(module.weight_scale, scales, shard_ids)
        expected_w = torch.cat(
            [
                weight.view(torch.uint8)[:256].chunk(4)[rank],
                weight.view(torch.uint8)[256:].chunk(4)[rank],
            ]
        )
        expected_s = torch.cat(
            [
                scales.view(torch.uint8)[:8].chunk(4)[rank],
                scales.view(torch.uint8)[8:].chunk(4)[rank],
            ]
        )
        assert torch.equal(module.weight.view(torch.uint8), expected_w)
        assert torch.equal(module.weight_scale.view(torch.uint8), expected_s)


def test_column_row_views_use_source_scale_groups(linear_modules):
    linear, group = linear_modules
    group.world_size = 1
    module = linear.ColumnParallelLinear(64, 128, quant_config=_config())
    module.weight_scale.view(torch.uint8).copy_(
        torch.arange(8, dtype=torch.uint8).reshape(4, 2) + 120
    )
    view = module.make_row_view(32, 64)
    assert view.weight.shape == (64, 64)
    assert torch.equal(
        view.weight_scale.view(torch.uint8), module.weight_scale.view(torch.uint8)[1:3]
    )
    assert view.weight_scale.data_ptr() == module.weight_scale[1:].data_ptr()
    with pytest.raises(AssertionError, match="32-aligned"):
        module.make_row_view(16, 64)


def _native_dispatch_case(linear, monkeypatch):
    """A 288 -> 96 native 32x32 FP8 linear, a BF16 input and its FP32 weight."""
    # FP32 output is the row-major group32 GEMM's; the preshuffled one emits BF16.
    monkeypatch.setenv("ATOM_GROUP32_WEIGHT_PRESHUFFLE", "0")
    torch.manual_seed(991)
    module = linear.ReplicatedLinear(288, 96, quant_config=_config()).cuda()
    weight = (torch.randn(96, 288) * 32).to(torch.float8_e4m3fn)
    scale = torch.exp2(torch.randint(-8, -1, (3, 9)).float()).to(torch.float8_e8m0fnu)
    module.weight_loader(module.weight, weight)
    module.weight_loader(module.weight_scale, scale)
    module.process_weights_after_loading()
    x = torch.randn(5, 288, dtype=torch.bfloat16)
    full_weight = weight.float() * scale.float().repeat_interleave(
        32, 0
    ).repeat_interleave(32, 1)
    return module, x, full_weight


@pytest.mark.skipif(not torch.cuda.is_available(), reason="ROCm GPU required")
def test_native_linear_dispatch_keeps_a8_qat(linear_modules, monkeypatch):
    from . import oracle_kernels as oracle

    linear, group = linear_modules
    if linear.native_group32_runs_bf16():
        pytest.skip("no group32 FP8 GEMM here; see test_native_linear_bf16_fallback")
    group.world_size = 1
    module, x, full_weight = _native_dispatch_case(linear, monkeypatch)
    q, s = oracle.act_quant(x, 32, "ue8m0", torch.float8_e8m0fnu)
    activation = (q.float().reshape(5, 9, 32) * s.float()[:, :, None]).reshape(5, 288)
    expected = torch.nn.functional.linear(activation, full_weight)
    # Bound tied to the output magnitude; see test_quant_gpu for why the
    # native microscaling MFMA cannot be held to a per-element rtol.
    torch.testing.assert_close(
        module(x.cuda(), otype=torch.float32).cpu(),
        expected,
        rtol=3e-5,
        atol=5e-5 * expected.abs().max().item(),
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="ROCm GPU required")
def test_native_linear_bf16_fallback(linear_modules, monkeypatch):
    """Exact BF16 weight, BF16 input without the A8 rounding."""
    linear, group = linear_modules
    if not linear.native_group32_runs_bf16():
        pytest.skip(
            "group32 FP8 GEMM here; see test_native_linear_dispatch_keeps_a8_qat"
        )
    group.world_size = 1
    module, x, full_weight = _native_dispatch_case(linear, monkeypatch)
    assert module.weight_scale is None
    assert torch.equal(module.weight.float().cpu(), full_weight)
    # A later weight update (a rollout sync) loads through the BF16 weight.
    module.weight_loader(module.weight, 2 * full_weight)
    assert torch.equal(module.weight.float().cpu(), 2 * full_weight)
    module.weight_loader(module.weight, full_weight)

    def reached(*_args, **_kwargs):
        raise AssertionError("a BF16 weight reached the shuffle decision")

    # A second call returns as the first did.
    monkeypatch.setattr(linear, "weight_is_stored_preshuffled", reached)
    module.process_weights_after_loading()
    assert torch.equal(module.weight.float().cpu(), full_weight)
    expected = torch.nn.functional.linear(x.float(), full_weight)
    # BF16 operands, so only the GEMM's own rounding is left: a few BF16 ulps.
    torch.testing.assert_close(
        module(x.cuda(), otype=torch.float32).cpu(),
        expected,
        rtol=2**-7,
        atol=1e-3 * expected.abs().max().item(),
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="ROCm GPU required")
@pytest.mark.parametrize("m", [1, 5, 300])
@pytest.mark.parametrize("block_rows", [32, 1])
def test_native_linear_preshuffled_matches_row_major(
    linear_modules, monkeypatch, m, block_rows
):
    """Preshuffled native 32x32 and 1x32 weights match row-major GEMM output."""
    linear, group = linear_modules
    group.world_size = 1
    torch.manual_seed(m)
    weight = (torch.randn(1024, 512) * 32).to(torch.float8_e4m3fn)
    scale = torch.exp2(torch.randint(-8, -1, (1024 // block_rows, 16)).float()).to(
        torch.float8_e8m0fnu
    )
    x = torch.randn(m, 512, dtype=torch.bfloat16, device="cuda")
    outputs = []
    for preshuffle in ("0", "1"):
        monkeypatch.setenv("ATOM_GROUP32_WEIGHT_PRESHUFFLE", preshuffle)
        module = linear.ReplicatedLinear(
            512, 1024, quant_config=_config(block_rows)
        ).cuda()
        module.weight_loader(module.weight, weight)
        module.weight_loader(module.weight_scale, scale)
        module.process_weights_after_loading()
        outputs.append(module(x).float())
    cos = torch.nn.functional.cosine_similarity(
        outputs[0].flatten(), outputs[1].flatten(), dim=0
    )
    assert cos > 0.9999


def test_merged_replicated_splits_v41_qkv_a_scale_rows(linear_modules):
    """The fused `attn.wqkv_a` must land each disk shard on its own rows.

    V4.1's widths are the point: 1280 query-LoRA rows then 512 KV rows, both
    scaled per 32x32, so the scale shard boundary is row 40 and nothing about
    it is checked by a uniform split. A shard offset computed on the weight
    grid instead of the scale grid puts the KV scales 1240 rows too far in and
    the GEMM reads whatever was there.
    """
    linear, group = linear_modules
    group.world_size = 1
    module = linear.MergedReplicatedLinear(5120, [1280, 512], quant_config=_config())
    assert module.weight.shape == (1792, 5120)
    assert module.weight_scale.shape == (56, 160)
    shards = {
        0: (
            torch.full((1280, 5120), 3.0).to(torch.float8_e4m3fn),
            torch.full((40, 160), 4.0).to(torch.float8_e8m0fnu),
        ),
        1: (
            torch.full((512, 5120), 7.0).to(torch.float8_e4m3fn),
            torch.full((16, 160), 64.0).to(torch.float8_e8m0fnu),
        ),
    }
    for shard_id, (weight, scale) in shards.items():
        module.weight_loader(module.weight, weight, shard_id)
        module.weight_loader(module.weight_scale, scale, shard_id)
    assert torch.equal(module.weight[:1280].float(), shards[0][0].float())
    assert torch.equal(module.weight[1280:].float(), shards[1][0].float())
    assert torch.equal(module.weight_scale[:40].float(), shards[0][1].float())
    assert torch.equal(module.weight_scale[40:].float(), shards[1][1].float())
