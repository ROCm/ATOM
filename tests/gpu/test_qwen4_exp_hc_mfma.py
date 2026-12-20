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


pytestmark = pytest.mark.arch("gfx950")  # hc_mfma is gfx950 only


def _hc(
    monkeypatch,
    prefix="model.layers.0.attn_hyper_connection",
    inject=True,
    hidden=HIDDEN,
    lowrank=LOWRANK,
    dtype=BF16,
    hc=HC,
    load=True,
    eps=1e-6,
):
    from atom.model_ops import linear
    from atom.model_ops.qwen4_exp import hyperconnection

    group = types.SimpleNamespace(rank_in_group=0, world_size=1)
    monkeypatch.setattr(linear, "get_tp_group", lambda: group)
    torch.manual_seed(0)
    hc = hyperconnection.Qwen4ExpHyperConnection(
        hidden, hc, lowrank, has_block_inject=inject, eps=eps, prefix=prefix
    ).to(device="cuda", dtype=dtype)
    with torch.no_grad():
        hc.hc_norm.weight.normal_(0, 0.1)
        for p in hc.parameters():
            if p.dim() == 2:
                p.normal_(0, 0.02)
    if load:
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


def _in_hipgraph(monkeypatch, on=True):
    """The cudagraph capture loop's forward context, the one window where the
    MFMA mix runs."""
    from atom.utils.forward_context import get_forward_context

    monkeypatch.setattr(get_forward_context(), "in_hipgraph", on)


def _spy(monkeypatch, in_hipgraph=True):
    from atom.model_ops.qwen4_exp.ops import hc_mfma

    _in_hipgraph(monkeypatch, in_hipgraph)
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
    calls = _spy(monkeypatch)
    _, (h, raw) = a.mix_fused(streams, None)
    assert raw.is_contiguous()
    mixed, (h2, _) = b.mix_fused(h, (block, raw))
    assert len(calls) == 2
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


def test_other_geometry_dtype_or_arch_builds_no_mfma(monkeypatch):
    """The kernels are compiled for 4 x 2560 BF16 streams, rank 320, gfx950."""
    from atom.model_ops.qwen4_exp import hyperconnection

    assert _hc(monkeypatch, hidden=2048, lowrank=256)._mfma is None
    assert _hc(monkeypatch, hidden=2048)._mfma is None
    assert _hc(monkeypatch, hc=2)._mfma is None
    assert _hc(monkeypatch, lowrank=256)._mfma is None
    assert _hc(monkeypatch, dtype=torch.float16)._mfma is None
    monkeypatch.setattr(hyperconnection, "get_gfx_runtime", lambda: "gfx942")
    assert _hc(monkeypatch)._mfma is None


def test_weight_cache_ships_the_mfma_weights(monkeypatch):
    """With ATOM_PRELOAD a client takes `_mfma` from the daemon's export."""
    from atom.model_loader.weight_cache import export

    hc = _hc(monkeypatch, load=False)
    before = export.snapshot(hc)
    hc.process_weights_after_loading()
    assert hc._mfma is not None
    exp = export.build_export(hc, before, export.snapshot(hc))
    assert exp["unshippable"] == []


def test_a_token_count_compiles_once(monkeypatch):
    """Later calls go through the compiled handles: no new trace or compile
    (a traced FlyDSL launcher call costs ~25 ms of host time)."""
    from atom.model_ops.qwen4_exp.ops import hc_mfma

    hc = _hc(monkeypatch)
    _in_hipgraph(monkeypatch)
    streams, pending = _inputs(5, True)
    first, _ = hc.mix_fused(streams, pending)
    compiled = []
    real = hc_mfma.flyc.compile
    monkeypatch.setattr(
        hc_mfma.flyc, "compile", lambda *a, **kw: compiled.append(a) or real(*a, **kw)
    )
    again, _ = hc.mix_fused(streams, pending)
    assert compiled == []
    torch.testing.assert_close(again, first, atol=0, rtol=0)


def test_mfma_mix_reads_the_module_weights_at_each_call(monkeypatch):
    """A rollout sleep rebinds the parameters to new storage: the mix reads
    the module's weights then, as the five-launch path does."""
    hc = _hc(monkeypatch)
    calls = _spy(monkeypatch)
    streams, pending = _inputs(8, True)
    hc.mix_fused(streams, pending)  # the first mix, before the rebind
    with torch.no_grad():
        up = hc.input_mix_weight_up.weight
        up.data = torch.randn_like(up) * 0.05
    mixed, _ = hc.mix_fused(streams, pending)
    assert len(calls) == 2
    mfma = hc._mfma
    hc._mfma = None
    ref, _ = hc.mix_fused(streams, pending)
    hc._mfma = mfma
    torch.testing.assert_close(mixed, ref, atol=2e-2, rtol=2e-2)


def test_weight_update_refreshes_the_f32_norm_copy(monkeypatch):
    """A rollout sync (`after_weight_update`) or a weight cache daemon's load
    (`post_load`) writes the parameters in place; the captured MFMA mixes read
    the f32 norm copy by pointer, so the hook must refresh it in place, outside
    the inference mode the capture loop made it under."""
    from atom.model_loader.weight_cache.export import (
        post_load_refusal,
        run_post_load_hooks,
    )

    hc = _hc(monkeypatch)
    assert hc._mfma.hc_norm.weight is None  # made by the first MFMA mix
    hc.after_weight_update()  # nothing to refresh yet
    run_post_load_hooks(hc)
    _in_hipgraph(monkeypatch)
    with torch.inference_mode():  # as `ModelRunner.capture_cudagraph`
        hc.mix_fused(*_inputs(4, True))
    copy = hc._mfma.hc_norm.weight
    assert copy.is_inference()
    ptr = copy.data_ptr()
    for refresh in (hc.after_weight_update, lambda: run_post_load_hooks(hc)):
        with torch.no_grad():
            hc.hc_norm.weight.normal_(0, 0.1)
        refresh()
        assert hc._mfma.hc_norm.weight.data_ptr() == ptr
        torch.testing.assert_close(copy, hc.hc_norm.weight.float(), rtol=0, atol=0)
    assert post_load_refusal(hc) is None  # a daemon load may go on
    # A sync also reaches every hyper-connection that built no MFMA weights.
    drafter = _hc(monkeypatch, prefix="mtp.hyper_connection_mixer")
    assert drafter._mfma is None
    drafter.after_weight_update()


def test_an_epsilon_with_a_decimal_point_names_its_kernels(monkeypatch):
    """`kernel_signature` renders eps 1e-4 as `0.0001`: the symbol is still
    one `launcher` can name, and the mix runs."""
    hc = _hc(monkeypatch, eps=1e-4)
    calls = _spy(monkeypatch)
    streams, pending = _inputs(4, True)
    mixed, _ = hc.mix_fused(streams, pending)
    assert len(calls) == 1
    hc._mfma = None
    ref, _ = hc.mix_fused(streams, pending)
    torch.testing.assert_close(mixed, ref, atol=2e-2, rtol=2e-2)


def _every_other_column(t):
    wide = torch.zeros(t.shape[0], 2 * t.shape[1], dtype=t.dtype, device=t.device)
    wide[:, ::2] = t
    return wide[:, ::2]


def _column_slice(t, pad):
    wide = torch.zeros(t.shape[0], pad + t.shape[1], dtype=t.dtype, device=t.device)
    wide[:, pad:] = t
    return wide[:, pad:]


@pytest.mark.parametrize("m", [2, 8])  # `hc_rows`, then `hc_combine_norm`
def test_strided_or_row_range_inputs_keep_the_five_launch_path(monkeypatch, m):
    """Views the MFMA kernels do not read take the five-launch path, which
    copies a non-contiguous `h` (its outputs are dense, written at h's row
    stride), giving the contiguous input's results."""
    hc = _hc(monkeypatch)
    calls = _spy(monkeypatch)
    streams, (block, raw) = _inputs(m, True)
    cases = [
        # The five-launch path's inject logits are a column slice of its GEMM.
        (streams, (block, _column_slice(raw, LOWRANK))),
        (_every_other_column(streams), None),
        (_column_slice(streams, HIDDEN), (block, raw)),
        # A row-strided block output (the pending combine's other operand).
        (streams, (_column_slice(block, HIDDEN), raw)),
    ]
    got = [hc.mix_fused(h, pending) for h, pending in cases]
    hc.mix_fused_rows(
        streams,
        (block, raw),
        slice(0, m),
        mixed_out=torch.empty(m, HIDDEN, dtype=BF16, device="cuda"),
        h_out=torch.empty(m, HC * HIDDEN, dtype=BF16, device="cuda"),
        raw_out=None,
    )
    assert not calls
    hc._mfma = None
    for (h, pending), (mixed, (h_new, raw_new)) in zip(cases, got):
        if pending is not None:
            pending = tuple(t.contiguous() for t in pending)
        ref_mixed, (ref_h, ref_raw) = hc.mix_fused(h.contiguous(), pending)
        # The streams are elementwise; the mix and the logits go through the
        # GEMMs, which differ by an ulp between two calls on the same input.
        torch.testing.assert_close(h_new, ref_h, atol=0, rtol=0)
        torch.testing.assert_close(mixed, ref_mixed, atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(raw_new, ref_raw, atol=6e-2, rtol=2e-2)


def test_a_strided_up_weight_keeps_the_five_launch_path(monkeypatch):
    """`hc_mfma` reads the up weight as dense [HC * HIDDEN, RANK] rows."""
    hc = _hc(monkeypatch)
    calls = _spy(monkeypatch)
    up = hc.input_mix_weight_up.weight
    padded = torch.zeros(up.shape[0], up.shape[1] + 64, dtype=BF16, device="cuda")
    padded[:, : up.shape[1]] = up.data
    up.data = padded[:, : up.shape[1]]
    assert not up.is_contiguous()
    hc.mix_fused(*_inputs(8, True))
    assert not calls


def test_eager_forwards_keep_the_five_launch_path(monkeypatch):
    """Outside the capture loop (an eager prefill extend of a few tokens)."""
    hc = _hc(monkeypatch)
    calls = _spy(monkeypatch, in_hipgraph=False)
    hc.mix_fused(*_inputs(8, True))
    hc.mix_fused_quant(*_inputs(8, True), torch.float8_e4m3fn)
    assert not calls


@pytest.mark.parametrize("m", [4, 36])
def test_mfma_mix_replays_in_a_cuda_graph(monkeypatch, m):
    """Recorded inside a capture, then replayed on new inputs: the same bits
    as an eager mix of those inputs."""
    hc = _hc(monkeypatch)
    calls = _spy(monkeypatch)
    streams, pending = _inputs(m, True)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        mixed, (h, raw) = hc.mix_fused(streams, pending)
    assert len(calls) == 1
    for seed in (1, 2):
        torch.manual_seed(seed)
        new_streams, (new_block, new_raw) = _inputs(m, True)
        streams.copy_(new_streams)
        pending[0].copy_(new_block)
        pending[1].copy_(new_raw)
        graph.replay()
        ref_mixed, (ref_h, ref_raw) = hc.mix_fused(streams, pending)
        torch.testing.assert_close(mixed, ref_mixed, atol=0, rtol=0)
        torch.testing.assert_close(h, ref_h, atol=0, rtol=0)
        torch.testing.assert_close(raw, ref_raw, atol=0, rtol=0)
