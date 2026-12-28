# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Each form of the primitives that pick their instructions by target
(``atom.mono.device.target``) on one GPU: a kernel traced as for gfx950 (the
native instructions) and as for gfx942 (the forms that target has: lane
shuffles for the permlane swaps, two 16x16x16 MFMAs for a 16x16x32, a load
and an LDS store for an LDS DMA it lacks) runs here, where every instruction
of both exists, and is held to the same result:

- ``permlane_swap`` (both offsets, x == y and x != y) bit for bit to the
  swap's lane map, and ``wave_sum`` / ``lane_max`` over it;
- ``lds_dma`` of 4, 8 and 16 bytes a lane, the source's bytes landed in LDS,
  zeros past the resource's range;
- ``mfma_bf16`` on small integers (every product and sum exact in fp32) bit
  for bit to the integer product.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
import numpy as np
import pytest
import torch
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr import rocdl
from flydsl.expr.typing import Int32, Int64, T

from atom.mono.device import target
from atom.mono.device.lane_max import lane_max
from atom.mono.device.ops import (
    close_dma_group,
    kernel_symbol,
    ld_i32,
    lds_dma,
    mfma_bf16,
    ordered_barrier,
    permlane_swap,
    rsrc,
    wave_sum,
)

# The gfx950 forms' instructions (v_permlane32_swap, the 16x16x32 MFMA, a
# 16-byte LDS DMA) are gfx950's alone (`target.PERMLANE_SWAP_ARCHS`,
# `MFMA_16X16X32_BF16_ARCHS`, `LDS_DMA_BYTES`).
pytestmark = pytest.mark.arch("gfx950")

THREADS = 64
_STREAM = fx.Stream(None)
FORMS = ["gfx950", "gfx942"]
#: LDS words a DMA test lands: 64 lanes, at most 16 bytes each.
LDS_WORDS = 64 * 4


def _traced_as(monkeypatch, form: str):
    """Trace the next build as for ``form``'s instructions."""
    monkeypatch.setattr(target, "arch", lambda: form)


def _run(launch, *tensors):
    launch(*(t.data_ptr() for t in tensors), stream=torch.cuda.current_stream())
    torch.cuda.synchronize()


def _lanes(name, body):
    """A one-wave kernel: ``out[i] = body(lane i's inputs)``, four Int32 words
    a lane out."""

    @flyc.kernel(name=kernel_symbol(name), known_block_size=[THREADS, 1, 1])
    def kern(x: Int64, y: Int64, out: Int64):
        lane = fx.thread_idx.x
        words = body(ld_i32(x, lane), ld_i32(y, lane))
        for j, w in enumerate(words):
            bo.buffer_store(Int32(w), rsrc(out), j * THREADS + lane)

    @flyc.jit
    def launch(x: Int64, y: Int64, out: Int64, stream: fx.Stream = _STREAM):
        kern(x, y, out).launch(grid=(1, 1, 1), block=(THREADS,), stream=stream)

    return launch


def _swap_model(off: int, x: np.ndarray, y: np.ndarray):
    """v_permlane{16,32}_swap(x, y): a lane with the offset's bit clear keeps
    x and takes its partner's x as y; one with it set takes its partner's y
    as x and keeps y."""
    lane = np.arange(64)
    partner = lane ^ off
    upper = (lane & off) != 0
    return np.where(upper, y[partner], x), np.where(upper, y, x[partner])


@pytest.mark.parametrize("form", FORMS)
@pytest.mark.parametrize("off", [16, 32])
@pytest.mark.parametrize("same", [False, True], ids=["x_y", "x_x"])
def test_permlane_swap_moves_the_swaps_lanes(monkeypatch, form, off, same):
    _traced_as(monkeypatch, form)

    def body(x, y):
        a, b = permlane_swap(off, x, x if same else y)
        return [a, b]

    tag = f"permlane_swap_{form}_{off}_{int(same)}"
    rng = np.random.default_rng(off)
    x = rng.integers(-(2**31), 2**31, 64, dtype=np.int64).astype(np.int32)
    y = (
        x
        if same
        else rng.integers(-(2**31), 2**31, 64, dtype=np.int64).astype(np.int32)
    )
    xs, ys = torch.from_numpy(x).cuda(), torch.from_numpy(y).cuda()
    out = torch.zeros(2 * 64, dtype=torch.int32, device="cuda")
    _run(_lanes(tag, body), xs, ys, out)
    got = out.cpu().numpy().reshape(2, 64)
    want = _swap_model(off, x, y)
    assert (got[0] == want[0]).all() and (got[1] == want[1]).all()


@pytest.mark.parametrize("form", FORMS)
def test_wave_reductions_over_the_swaps(monkeypatch, form):
    _traced_as(monkeypatch, form)

    def body(x, y):
        return [
            wave_sum(x),
            lane_max(y),
            lane_max(y.bitcast(fx.Float32)).bitcast(Int32),
        ]

    rng = np.random.default_rng(3)
    x = rng.integers(-1000, 1000, 64).astype(np.int32)
    y = rng.standard_normal(64).astype(np.float32)
    xs = torch.from_numpy(x).cuda()
    ys = torch.from_numpy(y.view(np.int32)).cuda()
    out = torch.zeros(3 * 64, dtype=torch.int32, device="cuda")
    _run(_lanes(f"wave_reductions_{form}", body), xs, ys, out)
    got = out.cpu().numpy().reshape(3, 64)
    assert (got[0] == x.sum()).all()
    assert (got[1] == y.view(np.int32).max()).all()
    assert (got[2].view(np.float32) == y.max()).all()


def _dma(name, size: int, nbytes: int, base: int):
    """One wave's ``lds_dma`` of ``size`` bytes a lane from byte ``base`` of
    a resource of ``nbytes`` bytes, then the LDS words out."""

    @fx.struct
    class Smem:
        buf: fx.Array[Int32, LDS_WORDS, 16]

    @flyc.kernel(name=kernel_symbol(name), known_block_size=[THREADS, 1, 1])
    def kern(src: Int64, out: Int64):
        lane = fx.thread_idx.x
        lds = fx.SharedAllocator().allocate(Smem).peek().buf.ptr
        lds_dma(rsrc(src + base, nbytes), lane * size, lds, size)
        close_dma_group()
        rocdl.s_waitcnt(vmcnt=0)
        ordered_barrier()
        for j in range(LDS_WORDS // THREADS):
            w = fx.ptr_load(lds + (j * THREADS + lane))
            bo.buffer_store(Int32(w), rsrc(out), j * THREADS + lane)

    @flyc.jit
    def launch(src: Int64, out: Int64, stream: fx.Stream = _STREAM):
        kern(src, out).launch(grid=(1, 1, 1), block=(THREADS,), stream=stream)

    return launch


@pytest.mark.parametrize("form", FORMS)
@pytest.mark.parametrize("size", [4, 8, 16])
def test_lds_dma_lands_the_lanes_bytes(monkeypatch, form, size):
    """Lane l's ``size`` bytes at l ``size`` of the source land at l
    ``size`` of LDS; past the resource's last byte they read 0."""
    _traced_as(monkeypatch, form)
    base = 64
    nbytes = 64 * size - 3 * size  # the last three lanes past the range
    src = np.arange(LDS_WORDS * 4 + base, dtype=np.int64).astype(np.uint8)
    src_t = torch.from_numpy(src).cuda()
    out = torch.full((LDS_WORDS,), -1, dtype=torch.int32, device="cuda")
    # Words a lane does not land stay as LDS held them: compared only below
    # the copy's 64 lanes.
    _run(_dma(f"lds_dma_{form}_{size}", size, nbytes, base), src_t, out)
    got = out.cpu().numpy().view(np.uint8)[: 64 * size]
    want = src[base : base + 64 * size].copy()
    want[nbytes:] = 0
    assert (got == want).all()


def _bf16_words(v: np.ndarray) -> np.ndarray:
    """float32 values exact in bf16 -> their bf16 pairs as int32 words."""
    bits = (v.astype(np.float32).view(np.uint32) >> 16).astype(np.uint32)
    return (bits[..., 0::2] | (bits[..., 1::2] << 16)).view(np.int32)


@pytest.mark.parametrize("form", FORMS)
def test_mfma_bf16_on_exact_integers(monkeypatch, form):
    """Each lane's 8 bf16 of ``a`` and ``b`` (small integers) through
    ``mfma_bf16``: whatever the order its K sum takes, every partial sum is
    an exact integer, so both forms give the same bits."""
    _traced_as(monkeypatch, form)

    @flyc.kernel(
        name=kernel_symbol(f"mfma_bf16_{form}"), known_block_size=[THREADS, 1, 1]
    )
    def kern(a: Int64, b: Int64, out: Int64):
        lane = fx.thread_idx.x
        v4i = T.i32
        av = fx.Vector(bo.buffer_load(rsrc(a), lane * 4, vec_width=4, dtype=v4i))
        bv = fx.Vector(bo.buffer_load(rsrc(b), lane * 4, vec_width=4, dtype=v4i))
        c = fx.Vector.from_elements([fx.Float32(0.5)] * 4, fx.Float32)
        acc = mfma_bf16(av.bitcast(fx.BFloat16), bv.bitcast(fx.BFloat16), c)
        for j in range(4):
            bo.buffer_store(acc[j].bitcast(Int32), rsrc(out), lane * 4 + j)

    @flyc.jit
    def launch(a: Int64, b: Int64, out: Int64, stream: fx.Stream = _STREAM):
        kern(a, b, out).launch(grid=(1, 1, 1), block=(THREADS,), stream=stream)

    rng = np.random.default_rng(11)
    a = rng.integers(-8, 9, (64, 8)).astype(np.float32)
    b = rng.integers(-8, 9, (64, 8)).astype(np.float32)
    at = torch.from_numpy(_bf16_words(a)).cuda()
    bt = torch.from_numpy(_bf16_words(b)).cuda()
    out = torch.zeros(64 * 4, dtype=torch.int32, device="cuda")
    _run(launch, at, bt, out)
    got = out.cpu().numpy().view(np.float32).reshape(64, 4)
    # Lane l holds a's row l % 16 and b's column l % 16 over K group l // 16;
    # its C quad is rows 4 (l // 16) + i of column l % 16.
    A = np.zeros((16, 32), np.float64)
    B = np.zeros((32, 16), np.float64)
    for lane in range(64):
        g = lane // 16
        A[lane % 16, 8 * g : 8 * g + 8] = a[lane]
        B[8 * g : 8 * g + 8, lane % 16] = b[lane]
    C = A @ B + 0.5
    want = np.array(
        [[C[4 * (lane // 16) + i, lane % 16] for i in range(4)] for lane in range(64)]
    )
    assert (got == want.astype(np.float32)).all()
