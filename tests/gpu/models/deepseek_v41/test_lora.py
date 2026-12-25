# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""LoRA adapters on ATOM's real linear modules and quantized inputs (GPU).

The CPU tests (`tests/test_dsv41_lora.py`) check the arithmetic and the
placement on stand-ins of the linears; here the placement reads ATOM's own
parallel linears, sized as V4.1-Flash's projections are on every rank of a
fake TP group, and the adapter reads the MXFP8 pair ATOM's quantizer writes,
which the fused producers write byte for byte (`test_ffn_seam_mxfp8`).
"""

import pytest
import torch

from atom.model_ops.blockscale import quantize_fp8
from atom.model_ops.lora import add_grouped_lora, add_lora, dequantize_mxfp8
from atom.models.deepseek_v41 import lora as v41_lora

RANK, SCALE, ROWS = 16, 2.0, 7
HIDDEN, Q_RANK, HEAD_DIM, HEADS, GROUPS, O_RANK, INTER = (
    5120,
    1280,
    512,
    64,
    8,
    1024,
    2304,
)


def _randn(*shape, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    return torch.randn(*shape, generator=g, device="cuda")


def _adapter(fan_in, fan_out, seed):
    return (
        (_randn(RANK, fan_in, seed=seed) / fan_in**0.5).bfloat16(),
        (_randn(fan_out, RANK, seed=seed + 1) * 0.01).bfloat16(),
    )


def _delta(x, a, b):
    return SCALE * (x.float() @ a.float().t() @ b.float().t())


def _write(linear, a, b, shard=None):
    assert linear.lora_A.sync_weight("weight", a, shard)
    assert linear.lora_B.sync_weight("weight", b, shard)


def _close(out, expected):
    torch.testing.assert_close(out.float(), expected, rtol=2e-2, atol=2e-3)


@pytest.fixture
def ranks(linear_modules):
    """Build a linear as rank ``rank`` of ``tp`` sees it, on the GPU, where
    its adapter is then allocated too, as `build_model` allocates a model."""
    linear, group = linear_modules

    def on(tp, rank, cls, *args, **kwargs):
        group.world_size, group.rank_in_group = tp, rank
        return getattr(linear, cls)(*args, **kwargs)

    torch.set_default_device("cuda")
    try:
        yield on
    finally:
        torch.set_default_device(None)


@pytest.mark.parametrize("rows", [1, 7, 64, 300])
@pytest.mark.parametrize("k", [320, 1280, 4096, 8192])
@pytest.mark.parametrize("rank", [16, 32, 64, 128])
@pytest.mark.parametrize("mxfp8", [False, True])
def test_the_kernels_add_what_torch_adds(rows, k, rank, mxfp8):
    """`lora_apply`, the two-launch adapter, against the torch path it replaces."""
    from atom.model_ops.lora_kernels import lora_apply

    x = _randn(rows, k, seed=21).bfloat16()
    x, scale = quantize_fp8(x) if mxfp8 else (x, None)
    a = (_randn(rank, k, seed=22) / k**0.5).bfloat16()
    b = (_randn(256, rank, seed=23) * 0.01).bfloat16()
    out = _randn(rows, 256, seed=24).bfloat16()
    expected = out.float() + _delta(
        x if scale is None else dequantize_mxfp8(x, scale), a, b
    )
    assert lora_apply(x, scale, a, b, out, SCALE)
    _close(out, expected)


@pytest.mark.parametrize("groups", [2, 8])
def test_the_kernels_give_each_group_its_rows_of_b(groups):
    from atom.model_ops.lora_kernels import lora_apply

    x, scale = quantize_fp8(_randn(ROWS, groups, 4096, seed=25).bfloat16())
    a = (_randn(RANK, 4096, seed=26) / 64).bfloat16()
    b = (_randn(groups * O_RANK, RANK, seed=27) * 0.01).bfloat16()
    out = _randn(ROWS, groups, O_RANK, seed=28).bfloat16()
    deq = dequantize_mxfp8(x, scale)
    expected = out.float() + torch.stack(
        [_delta(deq[:, g], a, b[g * O_RANK : (g + 1) * O_RANK]) for g in range(groups)],
        1,
    )
    assert lora_apply(x, scale, a, b, out.view(-1, O_RANK), SCALE, groups)
    _close(out, expected)


def test_a_zero_b_leaves_the_output_bit_for_bit_on_the_kernels():
    from atom.model_ops.lora_kernels import lora_apply

    x, scale = quantize_fp8(_randn(ROWS, HIDDEN, seed=29).bfloat16())
    a = (_randn(RANK, HIDDEN, seed=30) / 70).bfloat16()
    out = _randn(ROWS, 512, seed=31).bfloat16()
    before = out.clone()
    assert lora_apply(
        x,
        scale,
        a,
        torch.zeros(512, RANK, dtype=torch.bfloat16, device="cuda"),
        out,
        SCALE,
    )
    assert torch.equal(out.view(torch.int16), before.view(torch.int16))


def test_a_rank_the_kernels_do_not_tile_is_computed_all_the_same():
    from atom.model_ops.lora_kernels import lora_apply

    values, scales = quantize_fp8(_randn(ROWS, Q_RANK, seed=32).bfloat16())
    a = (_randn(8, Q_RANK, seed=33) / Q_RANK**0.5).bfloat16()
    b = (_randn(64, 8, seed=34) * 0.01).bfloat16()
    out = torch.zeros(ROWS, 64, dtype=torch.bfloat16, device="cuda")
    assert not lora_apply(values, scales, a, b, out, SCALE)
    linear = torch.nn.Module()
    with torch.device("cuda"):
        v41_lora.attach_lora(
            linear, v41_lora._whole(8, Q_RANK), v41_lora._whole(64, 8), SCALE
        )
    _write(linear, a, b)
    out = add_lora(linear, out, values, scales)
    _close(out, _delta(dequantize_mxfp8(values, scales), a, b))


def test_a_scale_that_is_not_e8m0_is_declined_by_the_kernels():
    """A per-token FP32 scale [rows, 1] is four bytes a row, as many as an
    E8M0 scale of 128 columns: the kernels must not read them as exponents.
    They write nothing, and the torch path refuses the scale."""
    from atom.model_ops.lora_kernels import lora_apply

    values = _randn(8, 128, seed=35).to(torch.float8_e4m3fn)
    scale = torch.ones(8, 1, device="cuda")
    a = (_randn(RANK, 128, seed=36) / 12).bfloat16()
    b = (_randn(64, RANK, seed=37) * 0.01).bfloat16()
    out = torch.zeros(8, 64, dtype=torch.bfloat16, device="cuda")
    assert not lora_apply(values, scale, a, b, out, SCALE)
    assert not out.any()
    linear = torch.nn.Module()
    with torch.device("cuda"):
        v41_lora.attach_lora(
            linear, v41_lora._whole(RANK, 128), v41_lora._whole(64, RANK), SCALE
        )
    _write(linear, a, b)
    with pytest.raises(ValueError, match="no MXFP8 scale"):
        add_lora(linear, out, values, scale)


@pytest.mark.parametrize("cls", ["ColumnParallelLinear", "RowParallelLinear"])
def test_a_linear_adds_its_adapter_in_its_forward(ranks, cls):
    """What `Attention` and the shared expert call: the linear itself."""
    linear = ranks(1, 0, cls, Q_RANK, 512)
    linear.weight.data.copy_(_randn(512, Q_RANK, seed=18).bfloat16() / Q_RANK**0.5)
    x = _randn(1, ROWS, Q_RANK, seed=19).bfloat16()
    base = linear(x)
    v41_lora.attach_lora(linear, *v41_lora._column_parallel(linear, RANK), SCALE)
    a, b = _adapter(Q_RANK, 512, seed=20)
    _write(linear, a, b)
    out = linear(x)
    assert out.shape == base.shape
    _close(out, base.float() + _delta(x, a, b))


@pytest.mark.parametrize("shape", [(ROWS, Q_RANK), (1, ROWS, HIDDEN), (ROWS, 320)])
def test_an_mxfp8_pair_dequantizes_to_what_the_quantizer_rounds_to(shape):
    x = _randn(*shape, seed=1).bfloat16()
    values, scales = quantize_fp8(x)
    assert torch.equal(
        dequantize_mxfp8(values, scales), quantize_fp8(x, dequantize=True)
    )


@pytest.mark.parametrize("tp", [1, 4, 8])
def test_wq_b_and_wo_a_ranks_hold_their_rows(ranks, tp):
    for cls_args, grouped in (
        ((Q_RANK, HEADS * HEAD_DIM), False),
        ((HEADS * HEAD_DIM // GROUPS, GROUPS * O_RANK), True),
    ):
        fan_in, fan_out = cls_args
        a, b = _adapter(fan_in, fan_out, seed=2)
        if grouped:
            x = _randn(ROWS, GROUPS, fan_in, seed=3).bfloat16()
            full = torch.stack(
                [
                    _delta(x[:, g], a, b[g * O_RANK : (g + 1) * O_RANK])
                    for g in range(GROUPS)
                ],
                1,
            )
        else:
            x = _randn(ROWS, fan_in, seed=3).bfloat16()
            full = _delta(x, a, b)
        parts = []
        for rank in range(tp):
            linear = ranks(tp, rank, "ColumnParallelLinear", fan_in, fan_out)
            v41_lora.attach_lora(
                linear, *v41_lora._column_parallel(linear, RANK), SCALE
            )
            _write(linear, a, b)
            if grouped:
                local = GROUPS // tp
                out = torch.zeros(
                    ROWS, local, O_RANK, dtype=torch.bfloat16, device="cuda"
                )
                parts.append(
                    add_grouped_lora(
                        linear, out, x[:, rank * local : (rank + 1) * local]
                    )
                )
            else:
                out = torch.zeros(
                    ROWS, fan_out // tp, dtype=torch.bfloat16, device="cuda"
                )
                parts.append(add_lora(linear, out, x))
        _close(torch.cat(parts, 1 if grouped else -1), full)


@pytest.mark.parametrize("tp", [1, 4, 8])
def test_wo_b_and_w2_partial_products_sum_to_the_whole(ranks, tp):
    """w2 is K-padded where the group32 K step asks (288 -> 320 at TP8)."""
    for fan_in, fan_out, pad in ((GROUPS * O_RANK, HIDDEN, None), (INTER, HIDDEN, 64)):
        a, b = _adapter(fan_in, fan_out, seed=4)
        x = _randn(ROWS, fan_in, seed=5).bfloat16()
        total = torch.zeros(ROWS, fan_out, device="cuda")
        real = fan_in // tp
        for rank in range(tp):
            linear = ranks(
                tp, rank, "RowParallelLinear", fan_in, fan_out, input_pad_align=pad
            )
            v41_lora.attach_lora(
                linear, *v41_lora._row_parallel(linear, RANK, fan_in), SCALE
            )
            _write(linear, a, b)
            shard = torch.zeros(
                ROWS, linear.input_size, dtype=torch.bfloat16, device="cuda"
            )
            shard[:, :real] = x[:, rank * real : (rank + 1) * real]
            out = torch.zeros(ROWS, fan_out, dtype=torch.bfloat16, device="cuda")
            total += add_lora(linear, out, shard).float()
        _close(total, _delta(x, a, b))


@pytest.mark.parametrize("tp", [1, 4, 8])
def test_gate_up_halves_land_at_the_front_of_their_padded_slots(ranks, tp):
    a1, b1 = _adapter(HIDDEN, INTER, seed=6)
    a3, b3 = _adapter(HIDDEN, INTER, seed=8)
    x = _randn(ROWS, HIDDEN, seed=10).bfloat16()
    gate, up = _delta(x, a1, b1), _delta(x, a3, b3)
    real = INTER // tp
    for rank in range(tp):
        linear = ranks(
            tp,
            rank,
            "MergedColumnParallelLinear",
            HIDDEN,
            [INTER, INTER],
            output_pad_align=64,
        )
        v41_lora.attach_shared_expert_lora(
            type("Expert", (), {"gate_up_proj": linear})(),
            ("ffn.shared_experts.w1", "ffn.shared_experts.w3"),
            RANK,
            SCALE,
        )
        _write(linear, a1, b1, 0)
        _write(linear, a3, b3, 1)
        slot = linear.output_size // 2
        out = add_lora(
            linear, torch.zeros(ROWS, 2 * slot, dtype=torch.bfloat16, device="cuda"), x
        ).float()
        rows = slice(rank * real, (rank + 1) * real)
        _close(out[:, :real], gate[:, rows])
        _close(out[:, slot : slot + real], up[:, rows])
        assert not out[:, real:slot].any() and not out[:, slot + real :].any()


def test_wqkv_a_reads_the_mxfp8_pair_of_its_input(ranks):
    linear = ranks(4, 1, "MergedReplicatedLinear", HIDDEN, [Q_RANK, HEAD_DIM])
    sizes = list(linear.output_sizes)
    v41_lora.attach_lora(
        linear, *v41_lora._fused(linear, RANK, sizes, sizes, False), SCALE
    )
    (aq, bq), (akv, bkv) = _adapter(HIDDEN, Q_RANK, seed=12), _adapter(
        HIDDEN, HEAD_DIM, seed=14
    )
    _write(linear, aq, bq, 0)
    _write(linear, akv, bkv, 1)
    x = _randn(ROWS, HIDDEN, seed=16).bfloat16()
    values, scales = quantize_fp8(x)
    rounded = quantize_fp8(x, dequantize=True)
    out = torch.zeros(ROWS, Q_RANK + HEAD_DIM, dtype=torch.bfloat16, device="cuda")
    out = add_lora(linear, out, values, scales)
    _close(out, torch.cat((_delta(rounded, aq, bq), _delta(rounded, akv, bkv)), -1))
