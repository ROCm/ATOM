# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The gfx950 Gluon hyper-connection up + gated mean (`hc_gluon_gfx950`)
against the two-launch path (`tgemm.mm` + `hc_gated_mean`), and its dispatch
from `Qwen4ExpHyperConnection._mix_fused`."""

import types

import pytest
import torch

pytestmark = pytest.mark.arch("gfx950")

# Qwen3.8-Flash-Next.
HIDDEN, HC, LOWRANK = 2560, 4, 320
BF16 = torch.bfloat16


def _operands(rows, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    act = torch.randn(rows, LOWRANK, generator=g, device="cuda").to(BF16)
    w_up = (torch.randn(HC * HIDDEN, LOWRANK, generator=g, device="cuda") * 0.1).to(
        BF16
    )
    normed = torch.randn(rows, HC * HIDDEN, generator=g, device="cuda").to(BF16)
    return act, w_up, normed


def _two_launch(act, w_up, normed):
    from aiter.tuned_gemm import tgemm

    from atom.model_ops.qwen4_exp.ops.hc_fused import hc_gated_mean

    up = tgemm.mm(act, w_up, otype=act.dtype)
    return hc_gated_mean(normed, up, HC)


@pytest.mark.parametrize("rows", [1, 7, 128, 160, 193, 1024, 4099])
def test_hc_mix_up_matches_two_launch(rows):
    from atom.model_ops.qwen4_exp.ops.hc_gluon_gfx950 import hc_mix_up, hc_mix_up_fits

    act, w_up, normed = _operands(rows, seed=rows)
    assert hc_mix_up_fits(act, w_up, normed, HC)
    got = hc_mix_up(act, w_up, normed, HC)
    want = _two_launch(act, w_up, normed)
    # Same BF16 rounding of the GEMM before the sigmoid; only the GEMM's
    # accumulation order differs.
    torch.testing.assert_close(got, want, rtol=1e-2, atol=1e-2)
    assert (got.float() - want.float()).abs().mean() < 1e-3


def test_hc_mix_up_writes_rows_of_a_larger_buffer():
    from atom.model_ops.qwen4_exp.ops.hc_gluon_gfx950 import hc_mix_up

    act, w_up, normed = _operands(300, seed=1)
    full = torch.full((500, HIDDEN), float("nan"), dtype=BF16, device="cuda")
    out = full[100:400]
    got = hc_mix_up(act, w_up, normed, HC, out=out)
    assert got.data_ptr() == out.data_ptr()
    assert full[:100].isnan().all() and full[400:].isnan().all()
    torch.testing.assert_close(got, hc_mix_up(act, w_up, normed, HC), rtol=0, atol=0)


def test_hc_mix_up_rejects_unsupported_operands():
    from atom.model_ops.qwen4_exp.ops.hc_gluon_gfx950 import hc_mix_up_fits

    act, w_up, normed = _operands(200)
    assert hc_mix_up_fits(act, w_up, normed, HC)
    assert not hc_mix_up_fits(act.half(), w_up.half(), normed.half(), HC)
    assert not hc_mix_up_fits(act.float(), w_up.float(), normed.float(), HC)
    assert not hc_mix_up_fits(act, w_up.t().contiguous().t(), normed, HC)
    assert not hc_mix_up_fits(act, w_up[: 2 * HIDDEN], normed[:, : 2 * HIDDEN], 2)
    # Only the tested geometry: no other hidden size or rank.
    wide = 2 * HIDDEN  # 4 x 1280
    assert not hc_mix_up_fits(act, w_up[:wide], normed[:, :wide].contiguous(), HC)
    assert not hc_mix_up_fits(act[:, :288], w_up[:, :288].contiguous(), normed, HC)


def _hc(monkeypatch, hidden=HIDDEN, lowrank=LOWRANK, dtype=BF16):
    from atom.model_ops import linear
    from atom.model_ops.qwen4_exp import hyperconnection

    group = types.SimpleNamespace(rank_in_group=0, world_size=1)
    monkeypatch.setattr(linear, "get_tp_group", lambda: group)
    torch.manual_seed(0)
    hc = hyperconnection.Qwen4ExpHyperConnection(hidden, HC, lowrank).to(
        device="cuda", dtype=dtype
    )
    with torch.no_grad():
        hc.hc_norm.weight.normal_(0, 0.1)
        for p in hc.parameters():
            if p.dim() == 2:
                p.normal_(0, 0.02)
    hc.process_weights_after_loading()
    return hc


def _switch(monkeypatch, on):
    from atom.model_ops.qwen4_exp import hyperconnection

    monkeypatch.setenv("ATOM_QWEN4_EXP_HC_UP_GLUON", "1" if on else "0")
    hyperconnection._up_gluon.cache_clear()


@pytest.fixture
def calls(monkeypatch):
    from atom.model_ops.qwen4_exp.ops import hc_gluon_gfx950

    seen = []
    real = hc_gluon_gfx950.hc_mix_up

    def spy(*args, **kwargs):
        seen.append(args[2].shape[0])
        return real(*args, **kwargs)

    monkeypatch.setattr(hc_gluon_gfx950, "hc_mix_up", spy)
    yield seen
    from atom.model_ops.qwen4_exp import hyperconnection

    hyperconnection._up_gluon.cache_clear()


def test_mix_fused_dispatch(monkeypatch, calls):
    from atom.model_ops.qwen4_exp.hyperconnection import HC_UP_GLUON_ROWS_MIN

    hc = _hc(monkeypatch)
    rows = HC_UP_GLUON_ROWS_MIN
    streams = torch.randn(rows + 40, HC * HIDDEN, dtype=BF16, device="cuda")
    block_out = torch.randn(rows + 40, HIDDEN, dtype=BF16, device="cuda")
    raw_prev = torch.randn(rows + 40, HC, dtype=BF16, device="cuda")

    _switch(monkeypatch, False)
    off = {
        n: hc.mix_fused(streams[:n], (block_out[:n], raw_prev[:n]))
        for n in (rows - 1, rows, rows + 40)
    }
    _, quantized, _ = hc.mix_fused_quant(
        streams[:rows], (block_out[:rows], raw_prev[:rows]), torch.float8_e4m3fn
    )
    assert quantized is not None and not calls

    _switch(monkeypatch, True)
    for n, (want, (want_h, want_raw)) in off.items():
        got, (h, raw) = hc.mix_fused(streams[:n], (block_out[:n], raw_prev[:n]))
        # The streams and inject logits come from the same launches either way.
        assert torch.equal(h, want_h) and torch.equal(raw, want_raw)
        if n < rows:
            assert torch.equal(got, want)
        else:
            torch.testing.assert_close(got, want, rtol=1e-2, atol=1e-2)
    assert calls == [rows, rows + 40]
    _, quantized, _ = hc.mix_fused_quant(
        streams[:rows], (block_out[:rows], raw_prev[:rows]), torch.float8_e4m3fn
    )
    assert quantized is None  # the consumer GEMM quantizes the BF16 mix


@pytest.mark.parametrize(
    "hidden,lowrank,dtype",
    [(HIDDEN, LOWRANK, torch.float16), (2048, 256, BF16)],
    ids=["fp16", "2048x256"],
)
def test_mix_fused_keeps_two_launches_off_the_tested_geometry(
    monkeypatch, calls, hidden, lowrank, dtype
):
    """With the switch on, mixes of `HC_UP_GLUON_ROWS_MIN`+ rows whose operands
    `hc_mix_up_fits` rejects (another dtype or geometry) keep `tgemm.mm` +
    `hc_gated_mean`, bit for bit as with the switch off."""
    from atom.model_ops.qwen4_exp.hyperconnection import HC_UP_GLUON_ROWS_MIN

    hc = _hc(monkeypatch, hidden=hidden, lowrank=lowrank, dtype=dtype)
    rows = HC_UP_GLUON_ROWS_MIN + 40
    streams = torch.randn(rows, HC * hidden, dtype=dtype, device="cuda")
    block_out = torch.randn(rows, hidden, dtype=dtype, device="cuda")
    raw_prev = torch.randn(rows, HC, dtype=dtype, device="cuda")
    _switch(monkeypatch, False)
    want, (want_h, want_raw) = hc.mix_fused(streams, (block_out, raw_prev))
    _switch(monkeypatch, True)
    got, (h, raw) = hc.mix_fused(streams, (block_out, raw_prev))
    assert not calls
    assert torch.equal(got, want)
    assert torch.equal(h, want_h) and torch.equal(raw, want_raw)
