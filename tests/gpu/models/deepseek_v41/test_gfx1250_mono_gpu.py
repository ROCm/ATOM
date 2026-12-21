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


def test_shared_gate_up_unaligned_n_runs_padded_and_trimmed(monkeypatch):
    """The shared expert's preshuffled group32 FP8 ``gate_up_proj`` whose N the GEMM cannot tile (gfx1250: N % 128; V4.1-Flash
    at TP8: 576) runs on a zero-padded copy and returns the real N columns, while the layer's own weight and scale keep the
    real rows (the mono weight capture reads them); a weight the GEMM tiles is left as it is.
    """
    import torch
    from torch import nn

    from atom.model_ops.linear import MergedColumnParallelLinear
    from atom.models.deepseek_v41 import narrow_n

    k = 256
    monkeypatch.setattr(
        MergedColumnParallelLinear, "process_weights_after_loading", lambda self: None
    )

    def build(n, align, group_rows=32, shuffled=True):
        monkeypatch.setattr(narrow_n, "n_align", lambda: align)
        lin = object.__new__(narrow_n.NarrowNMergedColumnParallelLinear)
        nn.Module.__init__(lin)
        lin.prefix, lin.bias, lin.runs_bf16 = "gate_up_proj", None, False
        lin.native_a8_group_rows = group_rows
        w8 = torch.randint(1, 120, (n, k), dtype=torch.uint8)
        ws = torch.randint(100, 130, (n // 32, k // 32), dtype=torch.uint8)
        lin.weight = nn.Parameter(w8.view(torch.float8_e4m3fn), requires_grad=False)
        lin.weight.is_shuffled = shuffled
        lin.weight_scale = nn.Parameter(
            ws.view(torch.float8_e8m0fnu), requires_grad=False
        )
        lin.process_weights_after_loading()
        return lin, w8, ws

    def run(lin, batched):
        seen = {}

        def gemm(x, w, ws, **kw):
            seen.update(w=w, ws=ws, kw=kw)
            rows = x.numel() // x.shape[-1]
            y = torch.arange(rows * w.shape[0], dtype=torch.float32).view(rows, -1)
            return y.to(kw["dtype"]).view(*x.shape[:-1], w.shape[0])

        monkeypatch.setattr(narrow_n, "native_quant_linear", gemm)
        x = torch.zeros((2, 3, k) if batched else (3, k), dtype=torch.float8_e4m3fn)
        xs = torch.zeros(x.shape[:-1] + (k // 32,), dtype=torch.float8_e8m0fnu)
        return lin(x, xs), seen

    for batched in (False, True):
        lin, w8, ws = build(576, 128)
        # the layer's own tensors are the real rows, views of the padded buffers
        assert lin.weight.shape == (576, k) and lin.weight_scale.shape == (18, k // 32)
        assert lin.weight.is_shuffled and lin.weight.is_contiguous()
        assert torch.equal(lin.weight.data.view(torch.uint8), w8)
        assert torch.equal(lin.weight_scale.data.view(torch.uint8), ws)
        y, seen = run(lin, batched)
        assert seen["w"].shape == (640, k) and seen["ws"].shape == (20, k // 32)
        assert seen["w"].data_ptr() == lin.weight.data_ptr()
        assert not seen["w"].view(torch.uint8)[576:].any()
        assert not seen["ws"].view(torch.uint8)[18:].any()
        assert (
            seen["kw"]["weight_preshuffled"] and seen["kw"]["weight_group_rows"] == 32
        )
        assert y.shape[-1] == 576 and y.is_contiguous()
        rows = y.numel() // 576
        ref = torch.arange(rows * 640, dtype=torch.float32).view(rows, 640)[:, :576]
        assert torch.equal(y.reshape(rows, 576).float(), ref.to(torch.bfloat16).float())
    for n, align, group_rows, shuffled in (
        (1152, 128, 32, True),
        (576, 1, 32, True),
        (576, 128, 1, True),
        (576, 128, 32, False),
    ):
        lin, w8, _ = build(n, align, group_rows, shuffled)
        assert lin._n_padded is None and lin.weight.shape == (n, k)


def test_mono_dispatch_routes_to_the_single_launch_when_enabled(host, monkeypatch):
    from atom.models.deepseek_v41.mono import dispatch as mono_dispatch

    monkeypatch.setattr(host.gfx1250, "enabled", lambda: True)
    seen = {}

    def install(model, cfg, drafter, metadata_builder=None):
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
