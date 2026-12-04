# SPDX-License-Identifier: MIT
"""The real hyper-connection kernels. The row-range ones the SDMA
sequence-parallel path uses: `mix_fused_rows` and the `out=` / `h_out=` of
`hc_gated_mean` / `hc_combine_norm` write exactly their rows of a larger
buffer, bit-identical to the allocating calls. And `mix_fused` at one and two
tokens against the unfused `mix` / `combine`, with and without the row kernels."""

import itertools
import types

import pytest
import torch
from conftest import gpu_stack_import

pytestmark = pytest.mark.skipif(
    not torch.version.hip or not torch.cuda.is_available(), reason="requires a ROCm GPU"
)

# Qwen3.8-Flash-Next.
HIDDEN, HC, LOWRANK = 2560, 4, 320
BF16 = torch.bfloat16


def _hc(monkeypatch, has_block_inject=True, hidden=HIDDEN, lowrank=LOWRANK, streams=HC):
    linear = gpu_stack_import("atom.model_ops.linear")
    hyperconnection = gpu_stack_import("atom.model_ops.qwen4_exp.hyperconnection")
    group = types.SimpleNamespace(rank_in_group=0, world_size=1)
    monkeypatch.setattr(linear, "get_tp_group", lambda: group)
    torch.manual_seed(0)
    hc = hyperconnection.Qwen4ExpHyperConnection(
        hidden, streams, lowrank, has_block_inject=has_block_inject
    ).to(device="cuda", dtype=BF16)
    with torch.no_grad():
        hc.hc_norm.weight.normal_(0, 0.1)
        for p in hc.parameters():
            if p.dim() == 2:
                p.normal_(0, 0.02)
    hc.process_weights_after_loading()
    return hc


def _nan(*shape):
    return torch.full(shape, float("nan"), dtype=BF16, device="cuda")


def _same(a, b):
    assert a.shape == b.shape
    assert torch.equal(a.view(torch.int16), b.view(torch.int16))


# Chunks cover `hc_rows` (<= 2 rows and the gated gfx942 BF16 M3 shape),
# both `hc_combine_norm` kernels (below and above 256 rows), and the tiled
# `hc_gated_mean`.
BOUNDS = [0, 2, 3, 6, 200, 457, 1700, 3001]


@pytest.mark.parametrize("combine", [False, True])
def test_mix_fused_rows_writes_its_rows(monkeypatch, combine):
    hc = _hc(monkeypatch)
    t = BOUNDS[-1]
    streams = torch.randn(t, HC * HIDDEN, dtype=BF16, device="cuda")
    block_out = torch.randn(t, HIDDEN, dtype=BF16, device="cuda")
    raw_prev = torch.randn(t, HC, dtype=BF16, device="cuda")
    h_out, raw_out = _nan(t, HC * HIDDEN), _nan(t, HC)
    mixed_all = _nan(t, HIDDEN)
    for r0, r1 in itertools.pairwise(BOUNDS):
        rows = slice(r0, r1)
        pending = (block_out[rows], raw_prev) if combine else None
        mixed_out = mixed_all[rows]
        hc.mix_fused_rows(
            streams,
            pending,
            rows,
            mixed_out=mixed_out,
            h_out=h_out,
            raw_out=raw_out,
        )
        # Rows past this chunk are untouched.
        assert mixed_all[r1:].isnan().all() and raw_out[r1:].isnan().all()
        if combine:
            assert h_out[r1:].isnan().all()
        ref_pending = (block_out[rows], raw_prev[rows]) if combine else None
        ref_mixed, (ref_h, ref_raw) = hc.mix_fused(streams[rows], ref_pending)
        _same(mixed_out, ref_mixed)
        _same(raw_out[rows], ref_raw)
        if combine:
            _same(h_out[rows], ref_h)
    assert not h_out.isnan().any() if combine else h_out.isnan().all()
    # Chunked vs one call: the HC GEMMs pick per-M kernels, so close, not equal.
    pending = (block_out, raw_prev) if combine else None
    ref_mixed, _ = hc.mix_fused(streams, pending)
    torch.testing.assert_close(mixed_all, ref_mixed, atol=2e-2, rtol=2e-2)


def _unfused(hc, streams, pending):
    """What `mix_fused` returns, by the unfused operators: the pending
    `combine`, then `mix` and the inject logits `combine` takes."""
    if pending is not None:
        streams = hc.apply_pending(streams, pending)
    mixed, (h, normed) = hc.mix(streams)
    return mixed, h, hc.block_inject_weight(normed, otype=normed.dtype)


# (hidden, streams, lowrank, row kernels). Five 512-wide K chunks and four take
# the row kernels; a width that is neither, and two streams, take norm + GEMMs.
GEOMETRIES = [
    (HIDDEN, HC, LOWRANK, True),
    (2048, HC, 256, True),
    (2304, HC, 288, False),
    (2048, 2, 256, False),
]


@pytest.mark.parametrize("hidden,n_streams,lowrank,row_kernels", GEOMETRIES)
@pytest.mark.parametrize("combine", [False, True])
@pytest.mark.parametrize("m", [1, 2])
def test_small_batches_match_the_unfused_path(
    monkeypatch, hidden, n_streams, lowrank, row_kernels, combine, m
):
    hc = _hc(monkeypatch, hidden=hidden, lowrank=lowrank, streams=n_streams)
    module = gpu_stack_import("atom.model_ops.qwen4_exp.hyperconnection")
    calls = []
    hc_rows = module.hc_rows
    monkeypatch.setattr(
        module, "hc_rows", lambda *a, **kw: calls.append(a) or hc_rows(*a, **kw)
    )
    streams = torch.randn(m, n_streams * hidden, dtype=BF16, device="cuda")
    pending = None
    if combine:
        pending = (
            torch.randn(m, hidden, dtype=BF16, device="cuda"),
            torch.randn(m, n_streams, dtype=BF16, device="cuda"),
        )
    mixed, (h, raw) = hc.mix_fused(streams, pending)
    assert bool(calls) is row_kernels
    for got, ref in zip((mixed, h, raw), _unfused(hc, streams, pending), strict=True):
        torch.testing.assert_close(got, ref, atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize("m", [3, 200, 1700])
@pytest.mark.parametrize("hidden", [HIDDEN, 96])  # tiled kernel / torch fallback
def test_hc_gated_mean_out_rows(m, hidden):
    ops = gpu_stack_import("atom.model_ops.qwen4_exp.ops.hc_fused")
    normed = torch.randn(m, HC * hidden, dtype=BF16, device="cuda")
    gate = torch.randn(m, HC * hidden, dtype=BF16, device="cuda")
    ref = ops.hc_gated_mean(normed, gate, HC)
    # Rows of a wider buffer: the row stride is not `hidden`.
    big = _nan(m + 7, hidden + 64)
    out = ops.hc_gated_mean(normed, gate, HC, out=big[5 : 5 + m, :hidden])
    assert out.data_ptr() == big[5:].data_ptr()
    _same(big[5 : 5 + m, :hidden], ref)
    assert big[:5].isnan().all() and big[5 + m :].isnan().all()
    assert big[:, hidden:].isnan().all()


@pytest.mark.parametrize("m", [3, 200, 1700])  # both combine-norm kernels
def test_hc_combine_norm_h_out_rows(m):
    ops = gpu_stack_import("atom.model_ops.qwen4_exp.ops.hc_fused")
    full = torch.randn(m + 7, HC * HIDDEN, dtype=BF16, device="cuda")
    h = full[5 : 5 + m]
    weight = torch.randn(HC * HIDDEN, dtype=BF16, device="cuda") * 0.1
    block_out = torch.randn(m, HIDDEN, dtype=BF16, device="cuda")
    raw = torch.randn(m, HC, dtype=BF16, device="cuda")
    ref_h, ref_normed = ops.hc_combine_norm(h, weight, 1e-6, HC, block_out, raw)
    big = _nan(m + 7, HC * HIDDEN)
    h_new, normed = ops.hc_combine_norm(
        h, weight, 1e-6, HC, block_out, raw, h_out=big[5 : 5 + m]
    )
    assert h_new.data_ptr() == big[5:].data_ptr()
    _same(big[5 : 5 + m], ref_h)
    _same(normed, ref_normed)
    assert big[:5].isnan().all() and big[5 + m :].isnan().all()
    with pytest.raises(AssertionError, match="strides"):
        ops.hc_combine_norm(
            h, weight, 1e-6, HC, block_out, raw, h_out=_nan(m, 2 * HC * HIDDEN)[:, ::2]
        )


@pytest.mark.parametrize("combine", [False, True])
@pytest.mark.parametrize("inject", [False, True])
def test_m3_matches_gemm_path(monkeypatch, combine, inject):
    """The automatic M3 route and FP8 fallback preserve the GEMM outputs."""
    module = gpu_stack_import("atom.model_ops.qwen4_exp.hyperconnection")
    if (module.get_gfx_runtime(), module.get_cu_num()) != ("gfx942", 80):
        pytest.skip("M3 dispatch is restricted to the measured gfx942/80-CU cohort")
    hc = _hc(monkeypatch, has_block_inject=inject)
    streams = torch.randn(3, HC * HIDDEN, dtype=BF16, device="cuda")
    pending = (
        (
            torch.randn(3, HIDDEN, dtype=BF16, device="cuda"),
            torch.randn(3, HC, dtype=BF16, device="cuda"),
        )
        if combine
        else None
    )
    original = streams.clone()
    calls = []
    rows_op, combine_op = module.hc_rows, module.hc_combine_norm

    def observed_rows(*args, **kwargs):
        calls.append("hc_rows")
        return rows_op(*args, **kwargs)

    def observed_combine(*args, **kwargs):
        calls.append("hc_combine_norm")
        return combine_op(*args, **kwargs)

    monkeypatch.setattr(module, "hc_rows", observed_rows)
    monkeypatch.setattr(module, "hc_combine_norm", observed_combine)
    assert hc._hc_rows_max == 3
    candidate = hc._mix_fused(streams, pending, None)
    assert calls == ["hc_rows"]
    # FP8 consumers must retain their allocating GEMM/quantization path.
    quant_dtype = torch.float8_e4m3fnuz
    quant_candidate = hc._mix_fused(streams, pending, quant_dtype)
    assert calls == ["hc_rows", "hc_combine_norm"]
    with monkeypatch.context() as patch:
        patch.setattr(hc, "_hc_rows_max", module.HC_ROWS_MAX)
        reference = hc._mix_fused(streams, pending, None)
        quant_reference = hc._mix_fused(streams, pending, quant_dtype)
    assert calls == ["hc_rows", "hc_combine_norm", "hc_combine_norm", "hc_combine_norm"]
    torch.testing.assert_close(candidate[0], reference[0], atol=2e-2, rtol=2e-2)
    _same(candidate[2][0], reference[2][0])
    if inject:
        torch.testing.assert_close(
            candidate[2][1], reference[2][1], atol=2e-2, rtol=2e-2
        )
    else:
        assert candidate[2][1] is reference[2][1] is None
    assert candidate[1] is reference[1] is None
    for actual, expected in zip(quant_candidate[1], quant_reference[1]):
        assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))
    _same(streams, original)
