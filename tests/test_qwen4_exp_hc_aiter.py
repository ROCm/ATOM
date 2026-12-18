# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Qwen4Exp's fused hyper-connection mix through aiter's FlyDSL gated-residual
op on MI308X: which batches take it, and that it matches norm + GEMMs."""

import types

import pytest
import torch
from conftest import gpu_stack_import

pytestmark = pytest.mark.skipif(
    not torch.version.hip or not torch.cuda.is_available(), reason="requires a ROCm GPU"
)

# Qwen4-35B-A3B.
HIDDEN, HC, LOWRANK = 2048, 4, 256
ROWS = 32
BF16 = torch.bfloat16


@pytest.fixture
def hyperconnection():
    module = gpu_stack_import("atom.model_ops.qwen4_exp.hyperconnection")
    module._aiter_gr_fits.cache_clear()
    if not module._aiter_gr_fits(HIDDEN, HC, LOWRANK):
        pytest.skip("needs MI308X and an aiter with pack_gr_decode_weights")
    return module


def _hc(monkeypatch, module, rows, has_block_inject):
    linear = gpu_stack_import("atom.model_ops.linear")
    group = types.SimpleNamespace(rank_in_group=0, world_size=1)
    monkeypatch.setattr(linear, "get_tp_group", lambda: group)
    monkeypatch.setenv("ATOM_QWEN4_EXP_AITER_HC_ROWS", str(rows))
    torch.manual_seed(0)
    hc = module.Qwen4ExpHyperConnection(
        HIDDEN, HC, LOWRANK, has_block_inject=has_block_inject
    ).to(device="cuda", dtype=BF16)
    k = HC * HIDDEN
    with torch.no_grad():
        hc.hc_norm.weight.normal_(0, 0.1)
        hc.input_mix_weight_down.weight.normal_(0, k**-0.5)
        hc.input_mix_weight_up.weight.normal_(0, LOWRANK**-0.5)
        if has_block_inject:
            hc.block_inject_weight.weight.normal_(0, k**-0.5)
    hc.process_weights_after_loading()
    return hc


def _rel(a, b):
    a, b = a.float(), b.float()
    return ((a - b).norm() / b.norm()).item()


@pytest.mark.parametrize(
    "gfx, cus, hc, hidden, lowrank, has_op, fits",
    [
        ("gfx942", 80, HC, HIDDEN, LOWRANK, True, True),
        ("gfx942", 304, HC, HIDDEN, LOWRANK, True, False),
        ("gfx950", 80, HC, HIDDEN, LOWRANK, True, False),
        ("gfx942", 80, 3, HIDDEN, LOWRANK, True, False),
        ("gfx942", 80, HC, HIDDEN + 256, LOWRANK, True, False),
        ("gfx942", 80, HC, HIDDEN, 16, True, False),
        ("gfx942", 80, HC, HIDDEN, 544, True, False),
        ("gfx942", 80, HC, HIDDEN, LOWRANK, False, False),
    ],
)
def test_aiter_op_only_on_the_mi308x_geometry(
    monkeypatch, gfx, cus, hc, hidden, lowrank, has_op, fits
):
    module = gpu_stack_import("atom.model_ops.qwen4_exp.hyperconnection")
    chip_info = gpu_stack_import("aiter.jit.utils.chip_info")
    monkeypatch.setattr(chip_info, "get_gfx", lambda: gfx)
    monkeypatch.setattr(chip_info, "get_cu_num", lambda: cus)
    monkeypatch.setattr(module, "_aiter_gr", lambda: object() if has_op else None)
    module._aiter_gr_fits.cache_clear()
    try:
        assert module._aiter_gr_fits(hidden, hc, lowrank) is fits
    finally:
        module._aiter_gr_fits.cache_clear()


@pytest.mark.parametrize("m", [1, 3, 8, ROWS, ROWS + 1])
@pytest.mark.parametrize("combine", [False, True])
@pytest.mark.parametrize("has_block_inject", [True, False])
def test_aiter_mix_matches_norm_and_gemms(
    monkeypatch, hyperconnection, m, combine, has_block_inject
):
    aiter_hc = _hc(monkeypatch, hyperconnection, ROWS, has_block_inject)
    gemm_hc = _hc(monkeypatch, hyperconnection, 0, has_block_inject)
    assert gemm_hc.aiter_weights is None
    calls = []
    mix_aiter = aiter_hc._mix_aiter

    def spy(*args):
        calls.append(args[0].shape[0])
        return mix_aiter(*args)

    monkeypatch.setattr(aiter_hc, "_mix_aiter", spy)
    torch.manual_seed(1)
    streams = torch.randn(m, HC * HIDDEN, dtype=BF16, device="cuda")
    pending = None
    if combine:
        pending = (
            torch.randn(m, HIDDEN, dtype=BF16, device="cuda"),
            torch.randn(m, HC, dtype=BF16, device="cuda"),
        )

    mixed, quantized, (h, raw) = aiter_hc.mix_fused_quant(
        streams, pending, torch.float8_e4m3fnuz
    )
    ref_mixed, (ref_h, ref_raw) = gemm_hc.mix_fused(streams, pending)

    routed = aiter_hc.rows_max < m <= ROWS
    assert calls == [m] * routed
    if routed:
        # The FP8 consumer quantizes the aiter output itself.
        assert quantized is None
    assert _rel(mixed, ref_mixed) < 1e-2
    assert _rel(h, ref_h) < 1e-2
    if has_block_inject:
        assert _rel(raw, ref_raw) < 1e-2
    else:
        assert raw is None and ref_raw is None
