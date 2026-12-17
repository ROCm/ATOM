# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The gfx942 rows seam (mhc_rows_gfx942.py) against the Triton seam on a gfx942
GPU, at the model's hidden size: as packed at load, after an in-place weight
update through Block's hook (eager and on a replayed CUDA graph), and on two
devices in one process."""

import pytest
import torch

from atom.model_ops.deepseek_v41 import mhc_pre_delayed as mhc
from atom.models.deepseek_v41.model import Block

ROWS_MIN, HC, MIX, HIDDEN = 1024, 4, 24, 5120

pytestmark = pytest.mark.arch("gfx942")


def _common():
    return {
        "rms_eps": 1e-6,
        "hc_eps": 1e-6,
        "sinkhorn_iters": 20,
        "post_mult": 2.0,
        "norm_eps": 1e-6,
    }


@pytest.fixture(autouse=True)
def rows_seam_on(monkeypatch, request):
    """The rows seam on, and its kernels built: a gfx942 host where hipcc
    cannot build them fails here rather than passing on the backend."""
    monkeypatch.setenv("ATOM_DSV41_MHC_ROWS", "1")
    monkeypatch.setenv("ATOM_DSV41_MHC_BACKEND", "auto")
    mhc.use_asm_seam.cache_clear()
    request.addfinalizer(mhc.use_asm_seam.cache_clear)
    assert mhc.mhc_rows_gfx942._kernels(torch.cuda.current_device()) is not None


def _triton(monkeypatch, args, post_kw):
    """The Triton seam on the same inputs, without a rows pack."""
    monkeypatch.setenv("ATOM_DSV41_MHC_BACKEND", "triton")
    mhc.use_asm_seam.cache_clear()
    with torch.cuda.device(args[0].device):
        return mhc.v41_mhc_pre_delayed(*args, **_common(), **post_kw)


@pytest.mark.parametrize("with_post", [True, False])
@pytest.mark.parametrize("rows", [ROWS_MIN, 12288])  # both GEMM orientations
def test_rows_seam_matches_triton_seam(rows, with_post, monkeypatch):
    """The rows seam against the Triton seam at the model's hidden size. Same
    math in another order, so BF16 outputs may differ by an ULP, the gates
    barely."""
    args, post_kw = _gpu_case(rows, with_post, "cuda")
    residual, fn, norm_weight = args[0], args[2], args[5]
    rows_pack = mhc.mhc_rows_gfx942.pack(fn, norm_weight)
    assert mhc.mhc_rows_gfx942.applies(
        rows, rows_pack, residual, post_kw.get("sublayer_output")
    )
    got = mhc.v41_mhc_pre_delayed(*args, **_common(), **post_kw, rows_pack=rows_pack)
    _assert_seams_close(got, _triton(monkeypatch, args, post_kw), with_post)


class _Seams(torch.nn.Module):
    """The parts of a V4.1 Block its rows-pack hooks read, with Block's own
    hooks (a whole Block needs a model config)."""

    post_load_in_place = Block.post_load_in_place
    post_load = Block.post_load
    after_weight_update = Block.after_weight_update

    def __init__(self, fn, norm_weight):
        super().__init__()
        for sublayer in ("attn", "ffn"):
            self.register_parameter(
                f"hc_{sublayer}_fn",
                torch.nn.Parameter(fn.clone(), requires_grad=False),
            )
            self.register_buffer(f"hc_{sublayer}_fn_packed", None)
            self.register_buffer(f"hc_{sublayer}_rows_pack", None)
            norm = torch.nn.Module()
            norm.weight = norm_weight
            setattr(self, f"{sublayer}_norm", norm)


@pytest.mark.parametrize("graph", [False, True])
def test_rows_seam_follows_in_place_weight_update(graph, monkeypatch):
    """hc_fn rewritten through .data.copy_(), as the weight loader and
    WeightUpdater do, then Block.after_weight_update: the next call, or the
    next replay of a graph captured before the update, uses the new weights."""
    args, post_kw = _gpu_case(ROWS_MIN, True, "cuda")
    block = _Seams(args[2], args[5])
    block.post_load()
    fn = block.hc_attn_fn
    args = (*args[:2], fn, *args[3:])

    def seam():
        return mhc.v41_mhc_pre_delayed(
            *args, **_common(), **post_kw, rows_pack=block.hc_attn_rows_pack
        )

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        got = seam()  # warm-up, and the old weights' result
    torch.cuda.current_stream().wait_stream(stream)
    if graph:
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=stream):
            got = seam()
    fn.data.copy_(torch.randn_like(fn) * 0.01)
    block.after_weight_update()
    if graph:
        g.replay()
    else:
        got = seam()
    torch.cuda.synchronize()
    _assert_seams_close(got, _triton(monkeypatch, args, post_kw), True)


@pytest.mark.multi_gpu(2)
def test_rows_seam_on_two_devices_in_one_process(monkeypatch):
    """Each device packs and launches its own module handles, whichever device
    is current: the seam on cuda:1 runs while cuda:0 is current."""
    torch.cuda.set_device(0)
    for dev in ("cuda:0", "cuda:1"):
        args, post_kw = _gpu_case(ROWS_MIN, True, dev)
        monkeypatch.setenv("ATOM_DSV41_MHC_BACKEND", "auto")
        rows_pack = mhc.mhc_rows_gfx942.pack(args[2], args[5])
        assert mhc.mhc_rows_gfx942.applies(
            ROWS_MIN, rows_pack, args[0], post_kw["sublayer_output"]
        )
        got = mhc.v41_mhc_pre_delayed(
            *args, **_common(), **post_kw, rows_pack=rows_pack
        )
        _assert_seams_close(got, _triton(monkeypatch, args, post_kw), True)


def _gpu_case(rows, with_post, dev):
    """Seam inputs at the model's hidden size: (args, post keyword args)."""
    torch.manual_seed(7)
    hidden = HIDDEN
    residual = torch.randn(1, rows, HC, hidden, device=dev).bfloat16()
    pre = torch.softmax(torch.randn(1, rows, HC, device=dev), -1)
    fn = torch.randn(MIX, HC * hidden, device=dev) * 0.01
    scale = torch.rand(3, device=dev) + 0.5
    base = torch.randn(MIX, device=dev) * 0.2
    norm_weight = (1 + 0.1 * torch.randn(hidden, device=dev)).bfloat16()
    post_kw = (
        {
            "sublayer_output": torch.randn(1, rows, hidden, device=dev).bfloat16(),
            "post_mix": torch.rand(1, rows, HC, device=dev) * 2,
            "combination": torch.softmax(torch.randn(1, rows, HC, HC, device=dev), -1),
        }
        if with_post
        else {}
    )
    return (residual, pre, fn, scale, base, norm_weight), post_kw


def _assert_seams_close(got, want, with_post):
    """Same math in another order, so BF16 outputs may differ by an ULP, the
    gates barely."""
    n_bf16 = 2 if with_post else 1  # new residual (with a post) and normed
    for g, w in zip(got[:n_bf16], want[:n_bf16]):
        torch.testing.assert_close(g, w, rtol=2**-7, atol=2**-7)
    for g, w in zip(got[n_bf16:], want[n_bf16:]):
        torch.testing.assert_close(g, w, rtol=1e-3, atol=1e-4)
