# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""LoRA adapters on ATOM's real linear modules and quantized inputs (GPU).

The CPU tests (`tests/test_dsv41_lora.py`) check the arithmetic and the
placement on stand-ins of the linears; here the placement reads ATOM's own
parallel linears, sized as V4.1-Flash's projections are on every rank of a
fake TP group, and the adapter reads the MXFP8 pair ATOM's quantizer writes,
which the fused producers write byte for byte (`test_ffn_seam_mxfp8`).
"""

from types import SimpleNamespace

import pytest
import torch
from aiter import QuantType
from aiter.jit.utils.chip_info import get_gfx_runtime

from atom.config import QuantizationConfig, use_custom_atom_config
from atom.model_ops.blockscale import quantize_fp8
from atom.model_ops.lora import _on_gpu, add_grouped_lora, add_lora, dequantize_mxfp8
from atom.models.deepseek_v4 import Expert
from atom.models.deepseek_v41 import lora as v41_lora
from atom.quant_spec import LayerQuantConfig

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


def _factors(a, b):
    """What `_on_gpu` reads of a linear that carries the adapter (``a``, ``b``)."""
    factors = {"lora_A": SimpleNamespace(weight=a), "lora_B": SimpleNamespace(weight=b)}
    return SimpleNamespace(**factors, lora_scale=SCALE)


@pytest.mark.arch("gfx950")
@pytest.mark.parametrize("rows", [1, 7, 64, 300])
@pytest.mark.parametrize("k", [320, 1280, 4096, 8192])
@pytest.mark.parametrize("rank", [16, 32, 64, 128])
@pytest.mark.parametrize("mxfp8", [False, True])
def test_the_kernels_add_what_torch_adds(rows, k, rank, mxfp8):
    """AITER's low-rank GEMM, as `add_lora` calls it, against the torch path."""
    x = _randn(rows, k, seed=21).bfloat16()
    x, scale = quantize_fp8(x) if mxfp8 else (x, None)
    a = (_randn(rank, k, seed=22) / k**0.5).bfloat16()
    b = (_randn(256, rank, seed=23) * 0.01).bfloat16()
    out = _randn(rows, 256, seed=24).bfloat16()
    expected = out.float() + _delta(
        x if scale is None else dequantize_mxfp8(x, scale), a, b
    )
    assert _on_gpu(_factors(a, b), out, x, scale)
    _close(out, expected)


@pytest.mark.arch("gfx950")
@pytest.mark.parametrize("groups", [2, 8])
def test_the_kernels_give_each_group_its_rows_of_b(groups):
    x, scale = quantize_fp8(_randn(ROWS, groups, 4096, seed=25).bfloat16())
    a = (_randn(RANK, 4096, seed=26) / 64).bfloat16()
    b = (_randn(groups * O_RANK, RANK, seed=27) * 0.01).bfloat16()
    out = _randn(ROWS, groups, O_RANK, seed=28).bfloat16()
    deq = dequantize_mxfp8(x, scale)
    expected = out.float() + torch.stack(
        [_delta(deq[:, g], a, b[g * O_RANK : (g + 1) * O_RANK]) for g in range(groups)],
        1,
    )
    assert _on_gpu(_factors(a, b), out.view(-1, O_RANK), x, scale, groups)
    _close(out, expected)


@pytest.mark.arch("gfx950")
def test_a_zero_b_leaves_the_output_bit_for_bit_on_the_kernels():
    x, scale = quantize_fp8(_randn(ROWS, HIDDEN, seed=29).bfloat16())
    a = (_randn(RANK, HIDDEN, seed=30) / 70).bfloat16()
    out = _randn(ROWS, 512, seed=31).bfloat16()
    before = out.clone()
    b = torch.zeros(512, RANK, dtype=torch.bfloat16, device="cuda")
    assert _on_gpu(_factors(a, b), out, x, scale)
    assert torch.equal(out.view(torch.int16), before.view(torch.int16))


@pytest.mark.parametrize(
    "rank, k, mxfp8, dtype",
    [
        (8, Q_RANK, True, torch.bfloat16),
        (RANK, 96, True, torch.bfloat16),
        (RANK, Q_RANK, False, torch.float32),
    ],
    ids=["rank", "columns", "dtype"],
)
def test_what_the_kernels_do_not_take_is_computed_all_the_same(rank, k, mxfp8, dtype):
    x = _randn(ROWS, k, seed=32).to(dtype)
    x, scale = quantize_fp8(x) if mxfp8 else (x, None)
    a = (_randn(rank, k, seed=33) / k**0.5).to(dtype)
    b = (_randn(64, rank, seed=34) * 0.01).to(dtype)
    out = torch.zeros(ROWS, 64, dtype=dtype, device="cuda")
    assert not _on_gpu(_factors(a, b), out, x, scale)
    assert not out.any()
    expected = _delta(x if scale is None else dequantize_mxfp8(x, scale), a, b)
    _close(add_lora(_factors(a, b), out, x, scale), expected)


def test_a_scale_that_is_not_e8m0_is_refused():
    """A per-token FP32 scale [rows, 1] is four bytes a row, as many as an
    E8M0 scale of 128 columns: it must not be read as exponents."""
    values = _randn(8, 128, seed=35).to(torch.float8_e4m3fn)
    scale = torch.ones(8, 1, device="cuda")
    a = (_randn(RANK, 128, seed=36) / 12).bfloat16()
    b = (_randn(64, RANK, seed=37) * 0.01).bfloat16()
    out = torch.zeros(8, 64, dtype=torch.bfloat16, device="cuda")
    with pytest.raises(ValueError, match="scale"):
        add_lora(_factors(a, b), out, values, scale)
    assert not out.any()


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


def _load_fp8(linear, seed):
    """Random MXFP8 weights in ``linear``, one scale throughout, processed as a
    load does; what they dequantize to."""
    codes = _randn(*linear.weight.shape, seed=seed) / linear.weight.shape[1] ** 0.5
    codes = (codes * 2**12).to(torch.float8_e4m3fn)
    linear.weight.data.copy_(codes)
    linear.weight_scale.data.view(torch.uint8).fill_(127 - 12)
    linear.process_weights_after_loading()
    return codes.float() / 2**12


@pytest.mark.arch("gfx950", "gfx1250")
@pytest.mark.parametrize("rows", [1, 7, 300])
@pytest.mark.parametrize("pair", [False, True], ids=["bf16", "mxfp8"])
def test_a_shared_expert_adds_its_adapters(linear_modules, monkeypatch, rows, pair):
    """The whole `Expert` of one rank, on native FP8 weights. On gfx1250 it takes
    a forward whose gate_up GEMM reads no adapter; gfx950 has no such GEMM, so
    there the test takes that forward for it, and the adapters must undo it."""
    if get_gfx_runtime() == "gfx950":
        monkeypatch.setattr(Expert, "_gate_up_silu_applies", lambda self: True)
    linear_modules[1].world_size = 1
    quant = QuantizationConfig()
    quant.global_spec = LayerQuantConfig(
        quant_type=QuantType.per_1x32,
        quant_dtype=torch.float8_e4m3fn,
        weight_block_size=(32, 32),
        activation_dtype=torch.float8_e4m3fn,
    )
    context = SimpleNamespace(static_forward_context={})
    with (
        torch.device("cuda"),
        use_custom_atom_config(SimpleNamespace(compilation_config=context)),
    ):
        expert = Expert(HIDDEN, INTER, 10.0, quant, reduce_results=False, prefix="e")
        assert "forward" in vars(expert)
        targets = v41_lora.SHARED_EXPERT_TARGETS
        v41_lora.attach_shared_expert_lora(expert, targets, RANK, SCALE)
        # Checked here because an AITER that has the GEMM but no gfx950 tile for
        # it runs the plain forward from that one, and the values agree.
        assert "forward" not in vars(expert)
        gate_up, w2 = _load_fp8(expert.gate_up_proj, 40), _load_fp8(expert.w2, 41)
        (a1, b1), (a3, b3), (a2, b2) = (
            (a, b * 10)
            for a, b in (
                _adapter(HIDDEN, INTER, seed=42),
                _adapter(HIDDEN, INTER, seed=44),
                _adapter(INTER, HIDDEN, seed=46),
            )
        )
        _write(expert.gate_up_proj, a1, b1, 0)
        _write(expert.gate_up_proj, a3, b3, 1)
        _write(expert.w2, a2, b2)
        x = _randn(rows, HIDDEN, seed=48).bfloat16()
        out = expert(x, None, *(quantize_fp8(x) if pair else ()))

    def rounded(y):
        return quantize_fp8(y.bfloat16(), dequantize=True).float()

    # An adapter reads what its GEMM is handed: x as it is, or its MXFP8 pair.
    read = rounded(x) if pair else x
    gate, up = (rounded(x) @ gate_up.t()).chunk(2, -1)
    gate, up = gate + _delta(read, a1, b1), up + _delta(read, a3, b3)
    y = rounded(torch.nn.functional.silu(gate.clamp(max=10)) * up.clamp(-10, 10))
    expected = y @ w2.t() + _delta(y, a2, b2)
    # Rounding on the way moves the output by about 2% of its norm; without any
    # one of the three adapters it moves by more than half.
    assert (out.float() - expected).norm() < 0.05 * expected.norm()
