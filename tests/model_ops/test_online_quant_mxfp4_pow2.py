# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""MXFP4 experts converted online to per-row E4M3FNUZ (gfx942 ptpc_fp8) with a
power-of-two row scale: q * scale is the MXFP4 value, bit for bit."""

import json
import os

import pytest
import torch

aiter = pytest.importorskip("aiter")
pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="needs a ROCm GPU"
)
QuantType, dtypes = aiter.QuantType, aiter.dtypes

from atom.quantization.quark.utils import (
    dequant_weight_online,
    quant_weight_online,
)

FNUZ = torch.float8_e4m3fnuz
LUT = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6])
CKPT = os.environ.get("ATOM_TEST_V41_FP4_CKPT", "")


def _reference(packed, exps):
    """fp32 decode of MXFP4 bytes / E8M0 exponents, independent of ATOM's."""
    codes = torch.stack([packed & 15, packed >> 4], -1).flatten(-2).long()
    return LUT[codes] * torch.exp2(exps.float() - 127).repeat_interleave(32, -1)


def _convert(packed, exps, source_quant_dtype=dtypes.fp4x2):
    bf16 = dequant_weight_online(
        packed.cuda().view(dtypes.fp4x2),
        exps.cuda().view(dtypes.fp8_e8m0),
        QuantType.per_1x32,
        dtypes.fp4x2,
    ).bfloat16()  # the model's dtype, as the loader decodes
    return quant_weight_online(
        bf16,
        online_quant_type=QuantType.per_Token,
        online_quant_dtype=FNUZ,
        source_quant_dtype=source_quant_dtype,
    )


def _assert_exact(packed, exps):
    q, scale = _convert(packed, exps)
    assert q.dtype == FNUZ and q.shape == (packed.shape[0], 2 * packed.shape[1])
    assert scale.dtype == torch.float32 and scale.shape == (packed.shape[0], 1)
    # 0x80 is NaN in E4M3FNUZ: a -0 nibble must land on +0.
    assert not (q.view(torch.uint8) == 0x80).any()
    assert (torch.frexp(scale)[0] == 0.5).all(), "row scales are powers of two"
    assert q.float().abs().max() <= 240
    assert torch.equal(q.float().cpu() * scale.cpu(), _reference(packed, exps))


def _random_blocks(rows, cols, spread, seed):
    g = torch.Generator().manual_seed(seed)
    packed = torch.randint(0, 256, (rows, cols // 2), generator=g, dtype=torch.uint8)
    top = torch.randint(100, 141, (rows, 1), generator=g)
    drop = torch.randint(0, spread + 1, (rows, cols // 32), generator=g)
    return packed, (top - drop).to(torch.uint8)


def test_random_blocks_round_trip_exactly():
    # Block exponents up to 11 binades below the row's largest block.
    packed, exps = _random_blocks(256, 1024, spread=11, seed=0)
    _assert_exact(packed, exps)


def test_edge_rows_round_trip_exactly():
    packed, exps = _random_blocks(6, 256, spread=5, seed=1)
    packed[0] = 0x88  # -0 everywhere: an all-zero row
    packed[1] = 0xF7  # +6 / -6 everywhere: max-magnitude row
    lo, hi = packed[2] & 15, packed[2] >> 4
    lo, hi = (torch.where((n & 7) == 7, n - 1, n) for n in (lo, hi))
    packed[2] = lo | (hi << 4)
    packed[2, 0] = 0x6E  # max 4 * 2**e: the row class amax / 240 rounds today
    packed[3] = 0x91  # +-0.5 only
    packed[4, ::2] = 0x08  # -0 next to the row max
    exps[5] = 127 - 30 + torch.arange(8, dtype=torch.uint8)  # small exponents
    _assert_exact(packed, exps)


def test_negative_underflow_rounds_to_unsigned_zero():
    # The second block is 20 binades below the row max. Its -0.5
    # rounds to zero even though the decoded source weight is nonzero.
    packed = torch.tensor([[0x77] * 16 + [0x99] * 16], dtype=torch.uint8)
    exps = torch.tensor([[127, 107]], dtype=torch.uint8)
    q, scale = _convert(packed, exps)
    assert (q[:, 32:].view(torch.uint8) == 0).all()
    assert (q[:, :32].float() * scale == 6).all()


def test_other_sources_and_targets_keep_the_aiter_quant(monkeypatch):
    """Only an MXFP4 source to E4M3FNUZ per-token takes the pow2 scale."""
    calls = []
    monkeypatch.setattr(
        aiter, "get_hip_quant", lambda qt: lambda w, **k: calls.append(k) or (w, qt)
    )
    w = torch.ones(2, 32)
    for src, qt, dt in (
        (None, QuantType.per_Token, FNUZ),
        (torch.bfloat16, QuantType.per_Token, FNUZ),
        (dtypes.fp4x2, QuantType.per_Token, torch.float8_e4m3fn),
        (dtypes.fp4x2, QuantType.per_1x32, FNUZ),
    ):
        quant_weight_online(
            w, online_quant_type=qt, online_quant_dtype=dt, source_quant_dtype=src
        )
    assert len(calls) == 4


def test_pow2_scale_never_overflows():
    """Not MXFP4-shaped rows (mantissa above 1.875) still stay finite."""
    from atom.quantization.quark.utils import quant_mxfp4_rows_to_fp8_pow2

    w = torch.tensor([[1.97, -0.25], [-1.99e-3, 1e-5], [1.875, 1.0]], device="cuda")
    q, scale = quant_mxfp4_rows_to_fp8_pow2(w, FNUZ)
    assert torch.isfinite(q.float()).all()
    assert torch.allclose(q.float() * scale, w, rtol=0.07)


@pytest.mark.parametrize("padding", [0, 32])
def test_packed_gate_up_matches_expertwise_conversion(padding):
    from atom.quantization.quark.utils import try_write_mxfp4_gate_up_pow2

    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    if (
        getattr(props, "gcnArchName", "").split(":")[0] != "gfx942"
        or props.multi_processor_count != 80
    ):
        pytest.skip("MI308X TP4 writer")
    half = 576
    packed, scales = _random_blocks(4 * (half + padding), 5120, spread=24, seed=41)
    packed[0] = 0x88
    scales[1] = torch.arange(160, dtype=torch.uint8)
    packed = packed.cuda().view(2, 2 * (half + padding), -1)
    scales = scales.cuda().view(2, 2 * (half + padding), -1)
    codes = torch.full((2, 2 * half, 5120), 0x55, device="cuda", dtype=torch.uint8)
    target = codes.view(FNUZ)
    target_scales = torch.full(
        target.shape[:2], -1.0, device="cuda", dtype=torch.float32
    )
    original = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.bfloat16)
        assert not try_write_mxfp4_gate_up_pow2(
            packed, scales, target, target_scales[:, :-1]
        )
        assert (codes == 0x55).all() and (target_scales == -1).all()
        assert try_write_mxfp4_gate_up_pow2(packed, scales, target, target_scales)
        for expert in range(2):
            for part in range(2):
                src = slice(part * (half + padding), part * (half + padding) + half)
                dst = slice(part * half, (part + 1) * half)
                q, row_scale = _convert(packed[expert, src], scales[expert, src])
                assert torch.equal(codes[expert, dst], q.view(torch.uint8))
                assert torch.equal(target_scales[expert, dst], row_scale.flatten())
    finally:
        torch.set_default_dtype(original)


@pytest.mark.skipif(not os.path.isdir(CKPT), reason="needs the V4.1 FP4 checkpoint")
def test_checkpoint_experts_round_trip_exactly():
    from safetensors import safe_open

    with open(f"{CKPT}/model.safetensors.index.json") as index_file:
        index = json.load(index_file)["weight_map"]
    for layer, expert in ((2, 0), (20, 383)):
        for w in ("w1", "w2", "w3"):
            name = f"layers.{layer}.ffn.experts.{expert}.{w}"
            with safe_open(f"{CKPT}/{index[name + '.weight']}", "pt") as f:
                packed = f.get_tensor(name + ".weight").view(torch.uint8)
                exps = f.get_tensor(name + ".scale").view(torch.uint8)
            assert ((packed & 0x0F) == 8).any(), "covers -0 nibbles"
            _assert_exact(packed, exps)


def test_amax_scale_rounds_what_pow2_keeps():
    """Control: today's aiter amax / 240 conversion is lossy on the same rows."""
    packed, exps = _random_blocks(256, 1024, spread=5, seed=2)
    q, scale = _convert(packed, exps, source_quant_dtype=None)
    got = q.float().cpu() * scale.cpu()
    assert not torch.equal(got, _reference(packed, exps))


def test_batched_moe_conversion_is_exact():
    """FusedMoE's batched conversion stores q, scale with q * scale exact."""
    from types import SimpleNamespace

    from atom.model_ops.moe import FusedMoE

    experts, inter, hidden = 3, 64, 256
    w13_p, w13_e = _random_blocks(experts * 2 * inter, hidden, spread=5, seed=3)
    w2_p, w2_e = _random_blocks(experts * hidden, inter, spread=5, seed=4)
    w13 = torch.empty(experts, 2 * inter, hidden, dtype=FNUZ, device="cuda")
    w2 = torch.empty(experts, hidden, inter, dtype=FNUZ, device="cuda")
    w13_s = torch.zeros(experts, 2 * inter, device="cuda")
    w2_s = torch.zeros(experts, hidden, device="cuda")
    layer = SimpleNamespace(
        local_num_experts=experts,
        intermediate_size_per_partition=inter,
        hidden_size=hidden,
        w13_weight=SimpleNamespace(data=w13),
        w2_weight=SimpleNamespace(data=w2),
        w13_weight_scale=SimpleNamespace(data=w13_s),
        w2_weight_scale=SimpleNamespace(data=w2_s),
    )

    def source(packed, exps, rows):
        return (
            packed.view(experts, rows, -1).cuda().view(dtypes.fp4x2),
            exps.view(experts, rows, -1).cuda().view(dtypes.fp8_e8m0),
        )

    o13, o13_s = source(w13_p, w13_e, 2 * inter)
    o2, o2_s = source(w2_p, w2_e, hidden)
    FusedMoE._online_quant_row_local_batched(
        layer,
        old_w13_data=o13,
        old_w2_data=o2,
        old_w13_scale=o13_s,
        old_w2_scale=o2_s,
        source_quant_type=QuantType.per_1x32,
        source_quant_dtype=dtypes.fp4x2,
        online_quant_type=QuantType.per_Token,
        online_quant_dtype=FNUZ,
    )
    for q, s, packed, exps in ((w13, w13_s, w13_p, w13_e), (w2, w2_s, w2_p, w2_e)):
        got = (q.float() * s.unsqueeze(-1)).reshape(-1, q.shape[-1]).cpu()
        assert torch.equal(got, _reference(packed, exps))
