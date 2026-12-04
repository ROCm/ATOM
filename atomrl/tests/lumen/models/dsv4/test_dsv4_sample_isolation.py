# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""DSV4 sample isolation: samples packed into one sequence against separate runs (CPU).

The index helpers are checked token by token. The module tests run the real
``DeepSeekV4Attention`` (C4, C128 and window-only layers) on packed samples and on each
sample alone, with the CPU stand-ins of ``dsv4_attention_cpu``. A sample whose
length is not a multiple of the compress ratio runs alone padded at the end: the rows
holding padding are visible only to the padding tokens, whose outputs get no gradient.
"""

from __future__ import annotations

from itertools import accumulate, pairwise
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from .dsv4_attention_cpu import HIDDEN, attention_config, load_module

packed = load_module("_dsv4_packed", "atomrl/lumen/ops/dsv4/packed.py")

WINDOW = 16
RATIOS = [4, 128, 0]
# Lengths below, above and not a multiple of the compress ratios and the window.
LENGTHS = [5, 2, 40, 11, 133]


def _cu(lengths):
    return [0, *accumulate(lengths)]


# ---------------------------------------------------------------- index helpers


def test_layout_positions_and_rows():
    layout = packed.DSV4PackedLayout.from_cu_seqlens(_cu([5, 2, 9]), "cpu")
    assert layout.positions.tolist() == [*range(5), *range(2), *range(9)]
    rows = layout.rows(4)
    assert rows.row_cu == [0, 1, 1, 3]
    assert rows.keep.tolist() == [*range(4), *range(7, 15)]
    assert rows.first.tolist() == [True, True, False]
    assert rows.positions.tolist() == [0, 0, 4]
    assert rows.token_start.tolist() == [0] * 5 + [1] * 2 + [1] * 9
    assert rows.token_end.tolist() == [0, 0, 0, 1, 1] + [1, 1] + [
        1,
        1,
        1,
        2,
        2,
        2,
        2,
        3,
        3,
    ]
    assert layout.rows(4) is rows
    assert layout.rows(128).num_rows == 0


@pytest.mark.parametrize("window", [4, 128])
def test_window_and_compressed_indices_stay_in_the_sample(window):
    cu = _cu(LENGTHS)
    layout = packed.DSV4PackedLayout.from_cu_seqlens(cu, "cpu")
    win = packed.packed_window_topk_idxs(layout, window)[0]
    comp = packed.packed_compress_topk_idxs(layout, 4, offset=1000)[0]
    rows = layout.rows(4)
    assert win.shape == (cu[-1], min(cu[-1], window))
    assert comp.shape == (cu[-1], cu[-1] // 4)
    for j, (a, b) in enumerate(pairwise(cu)):
        for t in range(a, b):
            keys = sorted(k for k in win[t].tolist() if k >= 0)
            assert keys == list(range(max(a, t - window + 1), t + 1)), t
            first_row = rows.row_cu[j]
            visible = sorted(r for r in comp[t].tolist() if r >= 0)
            assert visible == [1000 + first_row + r for r in range((t - a + 1) // 4)], t


def test_cu_seqlens_from_reset_position_ids():
    cu, longest = packed.cu_seqlens_from_position_ids(
        torch.tensor([[0, 1, 2, 0, 0, 1, 2, 3]])
    )
    assert (cu.tolist(), cu.dtype, longest) == ([0, 3, 4, 8], torch.int32, 4)
    cu, longest = packed.cu_seqlens_from_position_ids(torch.arange(6).unsqueeze(0))
    assert (cu.tolist(), longest) == ([0, 6], 6)
    with pytest.raises(ValueError, match="micro batch 1"):
        packed.cu_seqlens_from_position_ids(torch.zeros(2, 4, dtype=torch.long))


def test_layout_from_packed_seq_params():
    assert packed.dsv4_packed_layout(None, 8, "cpu") is None
    single = SimpleNamespace(cu_seqlens_q=torch.tensor([0, 8], dtype=torch.int32))
    assert packed.dsv4_packed_layout(single, 8, "cpu") is None
    params = SimpleNamespace(cu_seqlens_q=torch.tensor([0, 3, 8], dtype=torch.int32))
    layout = packed.dsv4_packed_layout(params, 8, "cpu")
    assert layout.cu_seqlens == [0, 3, 8]
    assert packed.dsv4_packed_layout(params, 8, "cpu") is layout
    with pytest.raises(ValueError, match="cover 8 tokens"):
        packed.dsv4_packed_layout(SimpleNamespace(cu_seqlens_q=[0, 3, 8]), 9, "cpu")


# ------------------------------------------------------------ attention module


def _attention(dsv4, pg_collection, layer_number, mode, coeff, isolation=True):
    config = attention_config(mode, coeff)
    config.dsv4_compress_ratios = RATIOS
    config.num_layers = len(RATIOS)
    config.dsv4_sample_isolation = isolation
    # With few heads many rows score exactly 0 (every head's ReLU off), and the top-k
    # breaks those ties differently for different score widths.
    config.dsa_indexer_n_heads = 16
    torch.manual_seed(0)
    attn = dsv4.attention.DeepSeekV4Attention(
        config, layer_number=layer_number, pg_collection=pg_collection
    )
    # A short window keeps the samples small; the constructor accepts the checkpoint's only.
    attn.window_size = WINDOW
    with torch.no_grad():
        attn.attn_sink.normal_()
        for name, param in attn.named_parameters():
            if name.endswith("ape"):
                param.normal_(std=0.1)
    return attn


def _inputs(lengths):
    gen = torch.Generator().manual_seed(1)
    x = torch.randn(sum(lengths), 1, HIDDEN, generator=gen).bfloat16()
    proj = torch.randn(sum(lengths), 1, HIDDEN, generator=gen)
    return x, proj


def _packed_run(attn, x, proj, lengths):
    x = x.clone().requires_grad_()
    params = SimpleNamespace(cu_seqlens_q=torch.tensor(_cu(lengths), dtype=torch.int32))
    out, _ = attn(x, packed_seq_params=params)
    (out.float() * proj).sum().backward()
    return out.detach(), x.grad


def _separate_runs(attn, x, proj, lengths, before_sample=None):
    """Each sample alone; parameter gradients add up over the samples."""
    ratio = attn.compress_ratio
    gen = torch.Generator().manual_seed(2)
    outs, dxs = [], []
    cu = _cu(lengths)
    for j, (a, b) in enumerate(pairwise(cu)):
        pad = (-(b - a) % ratio) if ratio else 0
        xj = torch.cat(
            [x[a:b], torch.randn(pad, 1, HIDDEN, generator=gen).bfloat16()]
        ).requires_grad_()
        pj = torch.cat([proj[a:b], torch.zeros(pad, 1, HIDDEN)])
        if before_sample is not None:
            before_sample(j)
        out, _ = attn(xj)
        (out.float() * pj).sum().backward()
        outs.append(out.detach()[: b - a])
        dxs.append(xj.grad[: b - a])
    return torch.cat(outs), torch.cat(dxs)


def _all_grads(attn):
    return {
        name: param.grad.clone()
        for name, param in attn.named_parameters()
        if param.grad is not None
    }


def _indexer_grads(dsv4, attn):
    return {
        name: grad
        for name, grad in _all_grads(attn).items()
        if dsv4.training._is_indexer_param(name)
    }


def _assert_close(actual, expected, what, tol=2e-2):
    actual, expected = actual.float(), expected.float()
    err = (actual - expected).norm() / expected.norm().clamp(min=1e-12)
    assert err <= tol, f"{what}: relative error {err.item():.3g}"


@pytest.mark.parametrize(
    ("layer_number", "mode"),
    [(1, "dense"), (1, "sparse"), (2, "sparse"), (3, "sparse")],
    ids=["c4-dense", "c4-sparse", "c128", "window"],
)
def test_packed_samples_match_separate_runs(dsv4, pg_collection, layer_number, mode):
    attn = _attention(dsv4, pg_collection, layer_number, mode, 0.0)
    x, proj = _inputs(LENGTHS)
    out, dx = _packed_run(attn, x, proj, LENGTHS)
    grads = _all_grads(attn)
    attn.zero_grad(set_to_none=True)
    ref_out, ref_dx = _separate_runs(attn, x, proj, LENGTHS)
    ref_grads = _all_grads(attn)

    _assert_close(out, ref_out, "output")
    _assert_close(dx, ref_dx, "dx")
    assert grads.keys() == ref_grads.keys()
    for name in grads:
        _assert_close(grads[name], ref_grads[name], name)

    # Without the boundaries the later samples see the earlier ones.
    joined, _ = attn(x[:128])
    assert not torch.allclose(
        joined[LENGTHS[0] :].float(), ref_out[LENGTHS[0] : 128].float(), atol=1e-2
    )


@pytest.mark.parametrize(("mode", "coeff"), [("warmup", 0.1), ("sparse", 0.1)])
def test_indexer_kl_matches_separate_samples(dsv4, pg_collection, logger, mode, coeff):
    """The packed KL averages over the tokens of all samples that see a compressed row."""
    from megatron.core.transformer.experimental_attention_variant.dsa import (
        DSAIndexerLossAutoScaler,
    )

    lengths = [8, 4, 36]
    tokens = [n - 3 for n in lengths]
    attn = _attention(dsv4, pg_collection, 1, mode, coeff)
    x, proj = _inputs(lengths)
    out, _ = _packed_run(attn, x, proj, lengths)
    packed_kl = logger.values[0, 0].clone()
    grads = _indexer_grads(dsv4, attn)
    attn.zero_grad(set_to_none=True)
    logger.values = None

    sample_kl = []

    def before_sample(j):
        if logger.values is not None:
            sample_kl.append(logger.values[0, 0].clone())
        DSAIndexerLossAutoScaler.main_loss_backward_scale = torch.tensor(
            tokens[j] / sum(tokens)
        )

    try:
        ref_out, _ = _separate_runs(attn, x, proj, lengths, before_sample)
    finally:
        DSAIndexerLossAutoScaler.main_loss_backward_scale = None
    sample_kl.append(logger.values[0, 0].clone())
    sample_kl = torch.diff(torch.stack(sample_kl), prepend=torch.zeros(1))
    ref_grads = _indexer_grads(dsv4, attn)

    _assert_close(out, ref_out, "output")
    expected_kl = sum(n * kl for n, kl in zip(tokens, sample_kl)) / sum(tokens)
    torch.testing.assert_close(packed_kl, expected_kl, rtol=1e-3, atol=1e-6)
    assert grads and grads.keys() == ref_grads.keys()
    for name in grads:
        _assert_close(grads[name], ref_grads[name], name)


def test_packed_samples_need_isolation_batch_one(dsv4, pg_collection):
    params = SimpleNamespace(cu_seqlens_q=torch.tensor([0, 3, 8], dtype=torch.int32))
    attn = _attention(dsv4, pg_collection, 1, "dense", 0.0, isolation=False)
    with pytest.raises(ValueError, match="sample isolation is off"):
        attn(torch.randn(8, 1, HIDDEN).bfloat16(), packed_seq_params=params)
    attn = _attention(dsv4, pg_collection, 1, "dense", 0.0)
    with pytest.raises(ValueError, match="batch 2"):
        attn(torch.randn(8, 2, HIDDEN).bfloat16(), packed_seq_params=params)
