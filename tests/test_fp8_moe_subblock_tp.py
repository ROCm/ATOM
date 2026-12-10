# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Block FP8 expert shards smaller than their checkpoint's quantization block."""

from types import SimpleNamespace

import pytest
import torch
from aiter_stub import atom_without_aiter

from atom.model_ops.fused_moe.expert_layout import block_quantized_intermediate_size


@pytest.fixture
def moe_module():
    with atom_without_aiter() as load:
        yield load("atom.model_ops.moe")


def _layer(
    moe,
    monkeypatch,
    method,
    rank,
    logical=64,
    tp=8,
    experts=2,
    stream=False,
    quant_type=None,
    hidden=256,
):
    parallel = SimpleNamespace(
        tp_size=tp,
        tp_rank=rank,
        dp_size=1,
        dp_rank=0,
        ep_size=1,
        ep_rank=0,
        use_ep=False,
        use_mori_kernels=False,
    )
    monkeypatch.setattr(
        moe, "get_tp_group", lambda: SimpleNamespace(world_size=tp, rank_in_group=rank)
    )
    # The public class's plugin wrapper subclasses the actual module class.
    cls = moe.FusedMoE.__mro__[1]
    layer = object.__new__(cls)
    torch.nn.Module.__init__(layer)
    layer.moe_parallel_config = parallel
    layer._stream_online_quant = stream
    layer.intermediate_size_per_partition = logical
    layer.hidden_size = hidden
    layer.local_num_experts = experts
    layer.global_num_experts = experts
    layer.num_redundant_experts = 0
    layer.expert_map = None
    layer.shared_expert_staging = None
    layer.expert_layout = moe.MoEExpertLayout.make(
        num_routed=experts,
        num_fused_shared_experts=0,
        num_configured_redundant=0,
        ep_size=1,
        use_all2all=False,
        eplb_enabled=False,
    )
    if quant_type is None:
        quant_type = moe.QuantType.per_1x128
    layer.layer_quant_config = moe.LayerQuantConfig(
        quant_type=quant_type,
        quant_dtype=torch.float8_e4m3fn,
        weight_block_size=(128, 128) if quant_type == moe.QuantType.per_1x128 else None,
        is_dynamic=True,
    )
    config = moe.FusedMoEConfig(
        num_experts=experts,
        experts_per_token=1,
        hidden_dim=hidden,
        num_local_experts=experts,
        moe_parallel_config=parallel,
        expert_layout=layer.expert_layout,
    )
    layer.quant_method = getattr(moe, method)(layer.layer_quant_config, config)
    layer.quant_method.create_weights(
        layer,
        experts,
        hidden,
        logical,
        torch.float8_e4m3fn,
        weight_loader=layer.weight_loader,
    )
    return layer


def _checkpoint(logical=64, tp=8, experts=2):
    generator = torch.Generator().manual_seed(1944)
    full = logical * tp
    weights = {
        "w1": torch.randint(-3, 4, (experts, full, 256), generator=generator),
        "w3": torch.randint(-3, 4, (experts, full, 256), generator=generator),
        "w2": torch.randint(-3, 4, (experts, 256, full), generator=generator),
    }
    weights = {name: value.to(torch.float8_e4m3fn) for name, value in weights.items()}
    scales = {}
    for offset, (name, weight) in enumerate(weights.items(), start=1):
        shape = (
            experts,
            (weight.shape[1] + 127) // 128,
            (weight.shape[2] + 127) // 128,
        )
        scales[name] = (
            torch.arange(1, 1 + shape[0] * shape[1] * shape[2]).reshape(shape)
            + offset * 19
        ).float() / 256
    return weights, scales


def _load(layer, weights, scales, staged=False, stacked=False):
    for suffix, tensors in (("weight", weights), ("weight_scale", scales)):
        pending = {}
        for shard_id, tensor in tensors.items():
            name = ("w2_" if shard_id == "w2" else "w13_") + suffix
            param = getattr(layer, name)
            if stacked:
                layer.weight_loader(param, tensor, name, shard_id)
                continue
            if staged and name not in pending:
                pending[name] = (torch.zeros_like(param), set())
            for expert in range(tensor.shape[0]):
                if staged:
                    staging, filled = pending[name]
                    assert layer.stage_expert_weight(
                        param, staging, tensor[expert], expert, shard_id, name
                    )
                    filled.add((expert, shard_id))
                else:
                    layer.weight_loader(param, tensor[expert], name, shard_id, expert)
        for name, (staging, filled) in pending.items():
            layer.flush_staged(getattr(layer, name), staging, filled)


def _dequant(weight, scale):
    rows, cols = weight.shape[-2:]
    expanded = scale.repeat_interleave(128, -2).repeat_interleave(128, -1)
    return weight.float() * expanded[..., :rows, :cols]


@pytest.mark.parametrize("method", ["Fp8MoEMethod", "CompressedTensorsFp8MoEMethod"])
@pytest.mark.parametrize("rank", range(8))
@pytest.mark.parametrize("load_mode", ["direct", "staged", "stacked"])
def test_half_block_scales_and_weights_match_each_rank_reference(
    moe_module, monkeypatch, method, rank, load_mode
):
    layer = _layer(moe_module, monkeypatch, method, rank)
    weights, scales = _checkpoint()
    assert layer.intermediate_size_per_partition == 64
    assert layer.w13_weight.shape == (2, 256, 256)
    assert layer.w2_weight.shape == (2, 256, 128)
    # Exercise loading over existing storage, as a weight update does.
    layer.w13_weight.data.view(torch.uint8).fill_(64)
    layer.w2_weight.data.view(torch.uint8).fill_(64)
    _load(layer, weights, scales, load_mode == "staged", load_mode == "stacked")

    for expert in range(2):
        source = slice(rank * 64, (rank + 1) * 64)
        gate, up = layer.w13_weight[expert].chunk(2, dim=0)
        assert torch.equal(gate[:64].float(), weights["w1"][expert, source].float())
        assert torch.equal(up[:64].float(), weights["w3"][expert, source].float())
        assert torch.count_nonzero(gate[64:].float()) == 0
        assert torch.count_nonzero(up[64:].float()) == 0
        assert torch.count_nonzero(layer.w2_weight[expert, :, 64:].float()) == 0

        inputs = torch.linspace(-0.5, 0.5, 3 * 256).reshape(3, 256)
        full_gate = _dequant(weights["w1"][expert], scales["w1"][expert])
        full_up = _dequant(weights["w3"][expert], scales["w3"][expert])
        full_down = _dequant(weights["w2"][expert], scales["w2"][expert])
        # Dequantize the whole checkpoint before taking logical TP slices.
        # This oracle does not calculate or reuse the loader's scale-block index.
        gate_scale, up_scale = layer.w13_weight_scale[expert].chunk(2, dim=0)
        loaded_gate = _dequant(gate, gate_scale)
        loaded_up = _dequant(up, up_scale)
        loaded_down = _dequant(layer.w2_weight[expert], layer.w2_weight_scale[expert])
        torch.testing.assert_close(loaded_gate[:64], full_gate[source], rtol=0, atol=0)
        torch.testing.assert_close(loaded_up[:64], full_up[source], rtol=0, atol=0)
        torch.testing.assert_close(
            loaded_down[:, :64], full_down[:, source], rtol=0, atol=0
        )
        expected = (
            torch.nn.functional.silu(inputs @ full_gate[source].T)
            * (inputs @ full_up[source].T)
        ) @ full_down[:, source].T
        actual = (
            torch.nn.functional.silu(inputs @ loaded_gate.T) * (inputs @ loaded_up.T)
        ) @ loaded_down.T
        torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-5)
    assert layer.quant_method.get_fused_moe_quant_config(layer).block_shape == [
        128,
        128,
    ]


@pytest.mark.parametrize("method", ["Fp8MoEMethod", "CompressedTensorsFp8MoEMethod"])
@pytest.mark.parametrize(
    ("logical", "tp"), [(16, 8), (32, 8), (128, 8), (256, 8), (512, 1), (128, 4)]
)
def test_smaller_subblocks_and_aligned_shards(
    moe_module, monkeypatch, method, logical, tp
):
    layer = _layer(moe_module, monkeypatch, method, tp - 1, logical, tp)
    weights, scales = _checkpoint(logical, tp)
    _load(layer, weights, scales)
    physical = max(128, logical)
    assert layer.w13_weight.shape == (2, physical * 2, 256)
    assert layer.w2_weight.shape == (2, 256, physical)
    assert torch.equal(
        _dequant(layer.w2_weight, layer.w2_weight_scale)[..., :logical],
        _dequant(weights["w2"], scales["w2"])[..., (tp - 1) * logical : tp * logical],
    )


@pytest.mark.parametrize("method", ["Fp8MoEMethod", "CompressedTensorsFp8MoEMethod"])
@pytest.mark.parametrize("logical", [96, 192])
def test_cross_block_unaligned_shards_remain_rejected(
    moe_module, monkeypatch, method, logical
):
    with pytest.raises(ValueError, match="block_n"):
        _layer(moe_module, monkeypatch, method, 0, logical)


def test_group32_alignment_contract_is_unchanged():
    with pytest.raises(ValueError, match="block_k"):
        block_quantized_intermediate_size(16, 1, 32, 8)
    assert block_quantized_intermediate_size(32, 1, 32, 8) == 32


@pytest.mark.parametrize("method", ["Fp8MoEMethod", "CompressedTensorsFp8MoEMethod"])
@pytest.mark.parametrize("logical", [8, 16])
def test_group32_subgroup_tp_shards_remain_rejected(
    moe_module, monkeypatch, method, logical
):
    with pytest.raises(ValueError, match="block_k = 32"):
        _layer(
            moe_module,
            monkeypatch,
            method,
            0,
            logical,
            quant_type=moe_module.QuantType.per_1x32,
        )


@pytest.mark.parametrize(
    ("method", "physical"),
    [("Fp8MoEMethod", 256), ("CompressedTensorsFp8MoEMethod", 32)],
)
def test_group32_aligned_shards_keep_existing_storage_and_kernel_metadata(
    moe_module, monkeypatch, method, physical
):
    layer = _layer(
        moe_module,
        monkeypatch,
        method,
        7,
        logical=32,
        quant_type=moe_module.QuantType.per_1x32,
    )
    # Existing parsers can leave the optional checkpoint block metadata unset.
    assert layer.layer_quant_config.weight_block_size is None
    assert layer.intermediate_size_per_partition == 32
    assert layer.w13_weight.shape == (2, 2 * physical, 256)
    assert layer.w2_weight.shape == (2, 256, physical)
    assert layer.w13_weight_scale.shape == (2, 2 * physical, 8)
    assert layer.w2_weight_scale.shape == (2, 256, physical // 32)
    expected_scale_dtype = (
        moe_module.dtypes.fp8_e8m0 if method == "Fp8MoEMethod" else torch.float32
    )
    assert layer.w13_weight_scale.dtype == expected_scale_dtype
    assert layer.w2_weight_scale.dtype == expected_scale_dtype
    assert layer.quant_method.get_fused_moe_quant_config(layer).block_shape == [1, 32]


@pytest.mark.parametrize("logical", [64, 128])
def test_streaming_source_keeps_checkpoint_shape_until_target_creation(
    moe_module, monkeypatch, logical
):
    layer = _layer(moe_module, monkeypatch, "Fp8MoEMethod", 0, logical, stream=True)
    assert layer.w13_weight.is_meta and layer.w2_weight.is_meta
    assert layer.w13_weight.shape == (2, 2 * logical, 256)
    assert layer.w2_weight.shape == (2, 256, logical)
    layer._stream_online_quant = False
    layer.quant_method.create_weights(layer, 2, 256, logical, torch.float8_e4m3fn)
    assert not layer.w13_weight.is_meta and not layer.w2_weight.is_meta
    assert layer.w13_weight.shape == (2, 256, 256)
    assert layer.w2_weight.shape == (2, 256, 128)


@pytest.mark.parametrize("logical", [32, 64, 128])
@pytest.mark.parametrize("target_kind", ["ptpc", "mxfp8", "mxfp4"])
def test_streamed_block_fp8_online_quant_matches_per_expert(
    moe_module, monkeypatch, logical, target_kind
):
    """Exercise the real conversion with CPU kernel and store oracles.

    The block dequant oracle uses the device kernel's flat scale addressing.
    Row-local quantizers, target allocation and per-expert stores are stand-ins.
    This verifies values, scales and placement, not GPU rounding or a kernel.
    """
    moe = moe_module
    cls = moe.FusedMoE.__mro__[1]
    experts, hidden, physical = 4, 256, 128
    target_type = (
        moe.QuantType.per_Token if target_kind == "ptpc" else moe.QuantType.per_1x32
    )
    target_dtype = moe.dtypes.fp4x2 if target_kind == "mxfp4" else moe.dtypes.fp8
    target = moe.LayerQuantConfig(quant_type=target_type, quant_dtype=target_dtype)
    source = moe.LayerQuantConfig(
        quant_type=moe.QuantType.per_1x128, quant_dtype=torch.float8_e4m3fn
    )

    def weights(shape):
        return (
            ((torch.arange(torch.tensor(shape).prod().item()).reshape(shape) % 7) - 3)
            .float()
            .to(torch.float8_e4m3fn)
        )

    w13 = weights((experts, 2 * logical, hidden))
    w2 = weights((experts, hidden, logical))
    scale13 = 2.0 ** torch.arange(experts * 4).reshape(experts, 2, 2).float()
    scale2 = 2.0 ** torch.arange(experts * 2).reshape(experts, 2, 1).float()

    def dequant(weight, scale, quant_type, _dtype):
        assert quant_type == moe.QuantType.per_1x128
        rows, cols = weight.shape
        scale_index = (torch.arange(rows) // 128)[:, None] * ((cols + 127) // 128)
        scale_index = scale_index + (torch.arange(cols) // 128)[None, :]
        return weight.float() * scale.flatten()[scale_index]

    # Keep the actual batched helper's shape/reshape logic in this test.
    monkeypatch.setitem(
        moe.dequant_moe_weight_online.__globals__, "dequant_weight_online", dequant
    )
    monkeypatch.setattr(moe, "dequant_weight_online", dequant)

    def quant(weight, **_kwargs):
        rows, cols = weight.shape
        limit = 6.0 if target_kind == "mxfp4" else torch.finfo(moe.dtypes.fp8).max
        if target_kind == "ptpc":
            scale = weight.abs().amax(dim=1, keepdim=True).clamp_min(1e-8) / limit
            return (weight / scale).to(moe.dtypes.fp8), scale
        blocks = weight.reshape(rows, cols // 32, 32)
        scale = 2.0 ** torch.ceil(
            torch.log2(blocks.abs().amax(dim=2).clamp_min(1e-8) / limit)
        )
        normalized = (blocks / scale[..., None]).reshape(rows, cols)
        if target_kind == "mxfp8":
            return normalized.to(moe.dtypes.fp8), scale
        levels = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6])
        code = (
            (normalized.abs()[..., None] - levels).abs().argmin(dim=-1).to(torch.uint8)
        )
        code |= (normalized < 0).to(torch.uint8) << 3
        return code[:, ::2] | (code[:, 1::2] << 4), scale

    monkeypatch.setattr(moe, "quant_weight_online", quant)

    class Target:
        def create_weights(self, layer, **_kwargs):
            packed = 2 if target_kind == "mxfp4" else 1
            dtype = torch.uint8 if packed == 2 else moe.dtypes.fp8
            layer.w13_weight = torch.nn.Parameter(
                torch.zeros(experts, 2 * physical, hidden // packed).to(dtype),
                requires_grad=False,
            )
            layer.w2_weight = torch.nn.Parameter(
                torch.zeros(experts, hidden, physical // packed).to(dtype),
                requires_grad=False,
            )
            shapes = (
                ((experts, 2 * physical), (experts, hidden))
                if target_kind == "ptpc"
                else (
                    (experts, 2 * physical, hidden // 32),
                    (experts, hidden, physical // 32),
                )
            )
            layer.w13_weight_scale = torch.nn.Parameter(
                torch.zeros(shapes[0]), requires_grad=False
            )
            layer.w2_weight_scale = torch.nn.Parameter(
                torch.zeros(shapes[1]), requires_grad=False
            )

    monkeypatch.setattr(moe, "Fp8MoEMethod", lambda *_a, **_k: Target())
    monkeypatch.setattr(moe, "_make_mxfp4_moe_method", lambda *_a, **_k: Target())

    def unexpected_gather():
        raise AssertionError("Streaming conversion must remain collective-free")

    monkeypatch.setattr(moe, "get_tp_group", unexpected_gather)

    def copy_part(expert_data, loaded_weight, shard_id, **_kwargs):
        if expert_data.dim() == 1:
            loaded_weight = loaded_weight.reshape(-1)
        start = expert_data.shape[0] // 2 if shard_id == "w3" else 0
        destination = expert_data[start : start + loaded_weight.shape[0]]
        if expert_data.dim() == 2:
            destination = destination[:, : loaded_weight.shape[1]]
        destination.copy_(loaded_weight)

    layer = SimpleNamespace(
        online_quant=True,
        quant_config=SimpleNamespace(get_layer_quant_config=lambda *_a, **_k: target),
        layer_name="model.layers.0.ffn.experts",
        layer_quant_config=source,
        source_is_nvfp4=False,
        params_dtype=torch.float8_e4m3fn,
        quant_method=SimpleNamespace(need_normalize_e4m3fn_to_e4m3fnuz=False),
        moe_config=SimpleNamespace(),
        moe_quant_params={"params_dtype": torch.float8_e4m3fn},
        _stream_online_quant=True,
        local_num_experts=experts,
        intermediate_size_per_partition=logical,
        hidden_size=hidden,
        use_ep=False,
        tp_size=8,
        tp_rank=0,
        w13_weight=torch.nn.Parameter(w13, requires_grad=False),
        w2_weight=torch.nn.Parameter(w2, requires_grad=False),
        w13_weight_scale=torch.nn.Parameter(scale13, requires_grad=False),
        w2_weight_scale=torch.nn.Parameter(scale2, requires_grad=False),
        _copy_quant_storage=cls._copy_quant_storage,
        _load_model_weight_or_group_weight_scale=copy_part,
        _load_quant_weight_scale=copy_part,
    )
    batched = []

    def batch(**kwargs):
        batched.append(True)
        cls._online_quant_row_local_batched(layer, **kwargs)

    layer._online_quant_row_local_batched = batch
    cls._online_quant(layer)

    expected = [
        torch.zeros_like(getattr(layer, name))
        for name in ("w13_weight", "w2_weight", "w13_weight_scale", "w2_weight_scale")
    ]
    for expert in range(experts):
        # Independent checkpoint interpretation: gate and up each own a scale
        # row even when their 64 rows together fill one 128-row weight block.
        for half, shard in enumerate(("w1", "w3")):
            values = w13[expert, half * logical : (half + 1) * logical].float()
            values = values * scale13[expert, half].repeat_interleave(128)[None, :]
            q, s = quant(values)
            copy_part(expected[0][expert], q, shard)
            copy_part(expected[2][expert], s, shard)
        values = w2[expert].float() * scale2[expert].repeat_interleave(128, dim=0)
        q, s = quant(values)
        copy_part(expected[1][expert], q, "w2")
        copy_part(expected[3][expert], s, "w2")

    for name, reference in zip(
        ("w13_weight", "w2_weight", "w13_weight_scale", "w2_weight_scale"), expected
    ):
        assert torch.equal(
            getattr(layer, name).view(torch.uint8), reference.view(torch.uint8)
        ), name
    assert bool(batched) is (logical % 128 == 0)
    assert layer.layer_quant_config is target and not layer._stream_online_quant
