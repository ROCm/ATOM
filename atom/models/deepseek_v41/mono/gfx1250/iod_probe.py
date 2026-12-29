# SPDX-License-Identifier: MIT
"""Read-only, one-time calibration of live gfx1250 SPX index allocations."""

import flydsl.compiler as flyc
import flydsl.expr as fx
import numpy as np
import torch
from flydsl._mlir.dialects import llvm
from flydsl.expr.typing import Int32, Int64

from atom.models.deepseek_v41.mono.gfx1250.kernels import device as hx

GRANULE = 1 << 14
ROUNDS = 8
GRID = 256


def _read_latency(address):
    start = hx.clock()
    llvm.inline_asm(
        hx.i32(),
        [hx._v(address)],
        "global_load_b32 $0, $1, off th:TH_LOAD_NT scope:SCOPE_SYS\n\ts_wait_loadcnt 0",
        "=v,v",
        has_side_effects=True,
    )
    return fx.Int32(hx.clock() - start)


@flyc.kernel(known_block_size=[256, 1, 1])
def _probe(ptr: Int64, out: Int64, n: Int32, rep: Int32):
    b = hx.opaque_s(fx.block_idx.x)
    x = hx.xcc_id()
    if fx.thread_idx.x == 0:
        # The grouping is for sampling only. Record the actual XCC on every
        # launch, so neither launch rotation nor perfectly striped IDs matter.
        hx.gstore(out + fx.Int64(b) * 4, x)
        for j in range((n + 31) // 32):
            g = j * 32 + b // 8
            if g < n:
                line = (b % 8) * ROUNDS + rep
                delta = _read_latency(
                    ptr + fx.Int64(g) * GRANULE + fx.Int64(line) * 128
                )
                hx.gstore(out + (fx.Int64(GRID) + fx.Int64(g) * 8 + b % 8) * 4, delta)


@flyc.jit
def _sample(
    ptr: Int64,
    out: Int64,
    n: Int32,
    rep: Int32,
    stream: fx.Stream = fx.Stream(None),  # noqa: B008
):
    _probe(ptr, out, n, rep).launch(
        grid=(GRID,), block=(256,), smem=164 * 1024, stream=stream
    )


def granule_homes(plane):
    """A warm probe can hide the two latency populations. Retry once cold."""
    offset, homes = _measure(plane)
    if len(homes) >= 16 and np.count_nonzero(homes) < len(homes) // 2:
        # A memset of zero can be compressed. Touch distinct lines with
        # nonuniform data and read them back before measuring the plane.
        try:
            buf = torch.arange(256 << 20, device=plane.device, dtype=torch.int32)
            buf.bitwise_xor_(0x5A357C11)
            del buf
        except torch.cuda.OutOfMemoryError:
            return offset, homes
        _, cold = _measure(plane)
        if np.count_nonzero(cold) > np.count_nonzero(homes):
            homes = cold
    return offset, homes


def _measure(plane):
    """A signed preference per complete 16KiB granule. Zero means unknown."""
    start = plane.data_ptr()
    lo = (-start) % GRANULE
    n = max(0, (plane.numel() - lo) // GRANULE)
    if not n:
        return lo, np.zeros(0, dtype=np.int32)
    traces = torch.empty((ROUNDS, GRID + n * 8), device=plane.device, dtype=torch.int32)
    stream = torch.cuda.current_stream()
    for i, buf in enumerate(traces):
        _sample(start + lo, buf.data_ptr(), n, i, stream)
    data = traces.cpu().numpy()
    xcc = data[:, :GRID].reshape(ROUNDS, 32, 8)
    if np.any((xcc < 0) | (xcc > 7)):
        return lo, np.zeros(n, dtype=np.int32)
    side = xcc[:, np.arange(n) % 32, :] // 4
    timings = data[:, GRID:].reshape(ROUNDS, n, 8)

    def median(aid):
        mask = side == aid
        count = mask.sum(axis=(0, 2))
        t = np.where(mask, timings, np.iinfo(np.int32).max)
        t = t.transpose(1, 0, 2).reshape(n, -1)
        t.sort(axis=1)
        return np.where(count >= 12, t[np.arange(n), count // 2], np.nan)

    delta = median(0) - median(1)
    observed = np.where(np.abs(delta) >= 4, np.sign(delta), 0).astype(np.int32)
    # A hot allocation can give L2 hits on both sides. Require the measured
    # pattern to agree within each 2 MiB window, with either phase allowed.
    # Never infer the high PA bits from a virtual address or fill in holes.
    x = np.arange(n) + (start + lo) // GRANULE
    window = (x >> 7) - (x[0] >> 7)
    polarity = 1 - 2 * ((x ^ (x >> 3) ^ (x >> 6)) & 1)
    phase = np.bincount(window, weights=observed * polarity)
    reliable = (np.abs(phase) >= 0.8 * np.bincount(window)) & (np.abs(phase) >= 16)
    consistent = (observed * polarity) == np.sign(phase[window])
    return lo, np.where(reliable[window] & consistent, observed, 0)


def page_homes(units, rpp):
    """Combine values and scales by bytes. An unknown or split value page
    is left neutral. Scales are measured independently on their own plane."""
    pages = units.values.numel() // (64 * rpp)

    def votes(plane, width):
        offset, homes = granule_homes(plane)
        starts = np.arange(pages) * (width * rpp) - offset
        head = starts // GRANULE
        tail = (starts + width * rpp - 1) // GRANULE
        padded = np.append(homes, np.int32(0))
        return np.where((head == tail) & (head >= 0), padded[head], 0)

    values = votes(units.values, 64)
    scales = votes(units.scales, 4)
    score = np.where(values != 0, 16 * values + scales, 0)
    return torch.as_tensor(score, device=units.values.device, dtype=torch.int32)
