# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The two-launch FlyDSL MFMA hyper-connection mix (`hc_mfma`, gfx950): its
results against the five-launch path, and which mixes take it."""

import types

import pytest
import torch

HIDDEN, HC, LOWRANK = 2560, 4, 320
BF16 = torch.bfloat16


def _gfx950():
    if not torch.cuda.is_available():
        return False
    from aiter.jit.utils.chip_info import get_gfx_runtime

    return get_gfx_runtime() == "gfx950"


pytestmark = pytest.mark.skipif(not _gfx950(), reason="hc_mfma is gfx950 only")


def _hc(monkeypatch, prefix="model.layers.0.attn_hyper_connection", inject=True):
    from atom.model_ops import linear
    from atom.model_ops.qwen4_exp import hyperconnection

    group = types.SimpleNamespace(rank_in_group=0, world_size=1)
    monkeypatch.setattr(linear, "get_tp_group", lambda: group)
    torch.manual_seed(0)
    hc = hyperconnection.Qwen4ExpHyperConnection(
        HIDDEN, HC, LOWRANK, has_block_inject=inject, prefix=prefix
    ).to(device="cuda", dtype=BF16)
    with torch.no_grad():
        hc.hc_norm.weight.normal_(0, 0.1)
        for p in hc.parameters():
            if p.dim() == 2:
                p.normal_(0, 0.02)
    hc.process_weights_after_loading()
    return hc


def _inputs(m, combine):
    streams = torch.randn(m, HC * HIDDEN, dtype=BF16, device="cuda")
    pending = None
    if combine:
        pending = (
            torch.randn(m, HIDDEN, dtype=BF16, device="cuda"),
            torch.randn(m, HC, dtype=BF16, device="cuda"),
        )
    return streams, pending


def _spy(monkeypatch):
    from atom.model_ops.qwen4_exp.ops import hc_mfma

    calls = []
    real = hc_mfma.mix_fused
    monkeypatch.setattr(
        hc_mfma, "mix_fused", lambda *a, **kw: calls.append(a) or real(*a, **kw)
    )
    return calls


@pytest.mark.parametrize("inject", [True, False])
@pytest.mark.parametrize("combine", [False, True])
@pytest.mark.parametrize("m", [3, 4, 16, 17, 33, 36])
def test_mfma_mix_matches_five_launch_path(monkeypatch, inject, combine, m):
    hc = _hc(monkeypatch, inject=inject)
    assert hc._mfma is not None
    calls = _spy(monkeypatch)
    streams, pending = _inputs(m, combine)
    mixed, (h, raw) = hc.mix_fused(streams, pending)
    mixed_q, quantized, (h_q, raw_q) = hc.mix_fused_quant(
        streams, pending, torch.float8_e4m3fn
    )
    assert len(calls) == 2
    mfma = hc._mfma
    hc._mfma = None
    ref_mixed, (ref_h, ref_raw) = hc.mix_fused(streams, pending)
    hc._mfma = mfma
    assert mixed.shape == ref_mixed.shape and h.shape == ref_h.shape
    # The combine is the same elementwise op; the down operand rounds
    # bf16(x * (1 + w)) instead of bf16(x * rstd * (1 + w)).
    torch.testing.assert_close(h, ref_h, atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(mixed, ref_mixed, atol=2e-2, rtol=2e-2)
    if inject:
        # K = 10240 dot products of the differently rounded operand: single
        # logits move by a few bf16 ulps of the logit scale.
        torch.testing.assert_close(raw, ref_raw, atol=6e-2, rtol=2e-2)
    else:
        assert raw is None and ref_raw is None
    # No fused FP8 quant on this path, and the same bits as `mix_fused`.
    assert quantized is None
    torch.testing.assert_close(mixed_q, mixed, atol=0, rtol=0)
    torch.testing.assert_close(h_q, h, atol=0, rtol=0)
    if inject:
        torch.testing.assert_close(raw_q, raw, atol=0, rtol=0)
    if not combine:
        assert h.data_ptr() == streams.data_ptr()


def test_mfma_mix_chains_its_own_pending(monkeypatch):
    """A layer's (block, raw) feeds the next mix, as in the decoder."""
    a, b = _hc(monkeypatch), _hc(monkeypatch, prefix="model.layers.0.mlp_h")
    streams, _ = _inputs(8, False)
    block = torch.randn(8, HIDDEN, dtype=BF16, device="cuda")
    _, (h, raw) = a.mix_fused(streams, None)
    assert raw.is_contiguous()
    calls = _spy(monkeypatch)
    mixed, (h2, _) = b.mix_fused(h, (block, raw))
    assert len(calls) == 1
    b._mfma = None
    ref_mixed, (ref_h2, _) = b.mix_fused(h, (block, raw))
    torch.testing.assert_close(h2, ref_h2, atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(mixed, ref_mixed, atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize("m", [1, 2, 37, 136])
def test_rows_outside_the_range_keep_the_five_launch_path(monkeypatch, m):
    hc = _hc(monkeypatch)
    calls = _spy(monkeypatch)
    hc.mix_fused(*_inputs(m, True))
    assert not calls


def test_mtp_drafter_and_switch_keep_the_five_launch_path(monkeypatch):
    assert _hc(monkeypatch, prefix="mtp.layers.0.attn_hyper_connection")._mfma is None
    assert _hc(monkeypatch, prefix="mtp.hyper_connection_mixer")._mfma is None
    monkeypatch.setenv("ATOM_QWEN4_EXP_HC_MFMA", "0")
    assert _hc(monkeypatch)._mfma is None


def test_strided_or_row_range_inputs_keep_the_five_launch_path(monkeypatch):
    hc = _hc(monkeypatch)
    calls = _spy(monkeypatch)
    m = 8
    streams, (block, raw) = _inputs(m, True)
    # The five-launch path's inject logits are a column slice of its GEMM.
    wide = torch.randn(m, LOWRANK + HC, dtype=BF16, device="cuda")
    hc.mix_fused(streams, (block, wide[:, LOWRANK:]))
    hc.mix_fused(torch.randn(m, 2 * HC * HIDDEN, dtype=BF16, device="cuda")[:, ::2])
    hc.mix_fused_rows(
        streams,
        (block, raw),
        slice(0, m),
        mixed_out=torch.empty(m, HIDDEN, dtype=BF16, device="cuda"),
        h_out=torch.empty(m, HC * HIDDEN, dtype=BF16, device="cuda"),
        raw_out=None,
    )
    assert not calls
