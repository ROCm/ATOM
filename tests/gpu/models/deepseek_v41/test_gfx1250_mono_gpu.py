# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The gfx1250 DeepSeek-V4.1 single-launch step's host side where its modules need a GPU: aiter's blockscale
GEMM, the mono dispatch and the step's sampling columns."""

import pytest
from gfx1250_mono_host import atom_config, make_host


@pytest.fixture
def host(monkeypatch):
    return make_host(monkeypatch)


def test_group32_unaligned_n_is_zero_padded_and_sliced(monkeypatch):
    """A preshuffled 32x32 group32 FP8 weight whose N the GEMM cannot tile (gfx1250: N % 128, V4.1-Flash's shared gate_up at
    TP8: 576) runs padded with zero rows and returns the real N columns; a weight the GEMM tiles is passed as it is.
    """
    import torch

    from atom.model_ops import blockscale

    k = 256

    def call(n, align, group_rows=32, preshuffled=True, batched=False):
        seen = {}

        def run(x, w, xs, ws, dtype, isBpreshuffled, split_k):
            seen.update(w=w, ws=ws)
            return (
                torch.arange(x.shape[0] * w.shape[0], dtype=torch.float32)
                .view(x.shape[0], w.shape[0])
                .to(dtype)
            )

        monkeypatch.setattr(blockscale, "_aiter_fp8_gemm", run)
        monkeypatch.setattr(blockscale, "_preshuffled_n_align", lambda: align)
        w8 = torch.randint(1, 120, (n, k), dtype=torch.uint8)
        ws = torch.randint(
            100, 130, (-(-n // group_rows), k // 32), dtype=torch.uint8
        ).view(torch.float8_e8m0fnu)
        x = torch.zeros((2, 3, k) if batched else (3, k), dtype=torch.float8_e4m3fn)
        xs = torch.zeros(x.shape[:-1] + (k // 32,), dtype=torch.float8_e8m0fnu)
        y = blockscale.native_quant_linear(
            x,
            w8.view(torch.float8_e4m3fn),
            ws,
            x_scale=xs,
            weight_group_rows=group_rows,
            weight_preshuffled=preshuffled,
        )
        return y, seen, w8, ws

    for batched in (False, True):
        y, seen, w8, ws = call(576, 128, batched=batched)
        assert seen["w"].shape == (640, k) and seen["ws"].shape == (20, k // 32)
        assert torch.equal(seen["w"].view(torch.uint8)[:576], w8)
        assert not seen["w"].view(torch.uint8)[576:].any()
        assert torch.equal(seen["ws"].view(torch.uint8)[:18], ws.view(torch.uint8))
        assert not seen["ws"].view(torch.uint8)[18:].any()
        assert y.shape[-1] == 576 and y.is_contiguous()
        rows = y.numel() // 576
        ref = torch.arange(rows * 640, dtype=torch.float32).view(rows, 640)[:, :576]
        assert torch.equal(y.reshape(rows, 576).float(), ref.to(torch.bfloat16).float())
    for n, align, group_rows, preshuffled in (
        (1152, 128, 32, True),
        (576, 1, 32, True),
        (576, 128, 1, True),
        (576, 128, 32, False),
    ):
        y, seen, _, _ = call(n, align, group_rows, preshuffled)
        assert seen["w"].shape == (n, k) and y.shape == (3, n)


def test_mono_dispatch_routes_to_the_single_launch_when_enabled(host, monkeypatch):
    from atom.models.deepseek_v41.mono import dispatch as mono_dispatch

    monkeypatch.setattr(host.gfx1250, "enabled", lambda: True)
    seen = {}

    def install(model, cfg, drafter):
        seen["args"] = (model, cfg, drafter)
        return "single"

    monkeypatch.setattr(host.dispatch, "install_single_step", install)
    cfg = atom_config()
    assert (
        mono_dispatch.install_mono_decode("m", cfg, "d", metadata_builder=None)
        == "single"
    )
    assert seen["args"] == ("m", cfg, "d")


def test_sampling_columns_take_the_runners_greedy_test_and_clamp(host):
    """A request's greedy flag is ``is_greedy``, a sampled one's inverse temperature the fp32 reciprocal of ModelRunner's clamp on
    both sides of ``SAMPLER_EPS``; greedy requests and rows past the batch read 1."""
    import numpy as np

    from atom.models.deepseek_v41.mono.gfx1250 import inputs
    from atom.sampling_params import SAMPLER_EPS, is_greedy

    eps = np.float32(SAMPLER_EPS)
    temps = np.array(
        [0.0, 1e-12, eps, np.nextafter(eps, np.float32(1)), 1e-7, 0.7], np.float32
    )
    top_ps = np.full(len(temps), 0.9, np.float32)
    sp = inputs.static_sampling_columns(temps, top_ps)
    rows = len(temps) * host.config.ROWS_PER_REQ
    clamped = np.maximum(temps, eps).astype(np.float32)
    greedy = is_greedy(temps)
    assert greedy.tolist() == [True, True, True, False, False, False]
    inv_t = np.where(greedy, np.float32(1), np.float32(1) / clamped)
    per_row = np.repeat(np.arange(len(temps)), host.config.ROWS_PER_REQ)
    assert np.array_equal(sp[:rows, 0], inv_t[per_row])
    assert np.array_equal(sp[:rows, 4], inv_t[per_row])
    assert np.array_equal(sp[:rows, 1], np.where(greedy, 1.0, top_ps)[per_row])
    assert np.array_equal(sp.view(np.int32)[:rows, 3], greedy[per_row])
    assert (sp[rows:, [0, 1, 4]] == 1).all() and (
        sp.view(np.int32)[rows:, 3] == 1
    ).all()
