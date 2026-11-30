# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""``device.lane_max``'s whole-wave Float32 form on one GPU, bit for bit, with
the whole wave active (the only way it runs: ``runtime.full_wave``): it equals
the xor butterfly it replaced (``ops.butterfly(.., fx.max)``) and the host's
maximumf (a NaN anywhere is the result, -0 below +0). Inputs: random values,
+-0, +-inf, NaNs, denormals; a NaN result is compared as NaN only (its payload
is free)."""

import pytest

pytest.importorskip("aiter")
pytest.importorskip("flydsl")
torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("needs a GPU", allow_module_level=True)

import flydsl.compiler as flyc
import flydsl.expr as fx
import numpy as np
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr.typing import Int64

from atom.mono.device.lane_max import lane_max
from atom.mono.device.ops import butterfly, kernel_symbol, ld_i32, rsrc

THREADS = 256
CTAS = 4
WAVES = CTAS * THREADS // 64
_STREAM = fx.Stream(None)
_NEG_ZERO = np.float32(-0.0)


@flyc.kernel(name=kernel_symbol("lane_max_f32_gpu"), known_block_size=[THREADS, 1, 1])
def _reduce(src: Int64, out: Int64, ref: Int64):
    """Each lane's word reduced over its wave: ``out`` by ``lane_max``,
    ``ref`` by the butterfly."""
    i = fx.block_idx.x * THREADS + fx.thread_idx.x
    f = ld_i32(src, i).bitcast(fx.Float32)
    bo.buffer_store(fx.Float32(lane_max(f)).bitcast(fx.Int32), rsrc(out), i)
    old = butterfly(f, (32, 16, 8, 4, 2, 1), fx.max)
    bo.buffer_store(fx.Float32(old).bitcast(fx.Int32), rsrc(ref), i)


@flyc.jit
def _launch(src: Int64, out: Int64, ref: Int64, stream: fx.Stream = _STREAM):
    _reduce(src, out, ref).launch(grid=(CTAS, 1, 1), block=(THREADS,), stream=stream)


def _inputs() -> np.ndarray:
    """[WAVES, 64] float32: random waves and waves of the special values."""
    rng = np.random.default_rng(7)
    x = rng.standard_normal((WAVES, 64)).astype(np.float32)
    x[1, 5] = np.inf
    x[2] = -np.abs(x[2])
    x[2, 9] = -np.inf
    x[3, 40] = np.nan
    x[4] = 0.0
    x[4, 1::2] = _NEG_ZERO
    x[5] = _NEG_ZERO
    x[6] = -np.inf
    x[7, 0] = np.frombuffer(np.uint32(0xFFC00001).tobytes(), np.float32)[0]
    x[8] = -np.abs(x[8])
    x[8, 33] = 0.0
    x[9, 63] = np.nan
    x[10] = rng.standard_normal(64).astype(np.float32) * np.float32(1e-40)
    return x


def _maximumf(v: np.ndarray) -> np.float32:
    if np.isnan(v).any():
        return np.float32(np.nan)
    m = v.max()
    if m == 0:
        return np.float32(0.0) if (~np.signbit(v[v == 0])).any() else _NEG_ZERO
    return np.float32(m)


def _equal(got: np.ndarray, want: np.ndarray) -> np.ndarray:
    both_nan = np.isnan(got) & np.isnan(want)
    return both_nan | (got.view(np.uint32) == want.view(np.uint32))


def test_lane_max_f32_whole_wave_bits():
    x = _inputs()
    src = torch.from_numpy(x.reshape(-1).view(np.int32)).cuda()
    out, ref = torch.zeros_like(src), torch.zeros_like(src)
    _launch(
        src.data_ptr(),
        out.data_ptr(),
        ref.data_ptr(),
        stream=torch.cuda.current_stream(),
    )
    torch.cuda.synchronize()
    got = out.cpu().numpy().view(np.float32).reshape(WAVES, 64)
    old = ref.cpu().numpy().view(np.float32).reshape(WAVES, 64)
    want = np.stack([np.full(64, _maximumf(w), np.float32) for w in x])
    ok = _equal(got, want)
    assert ok.all(), f"waves {sorted(set(np.nonzero(~ok)[0]))} differ from maximumf"
    assert _equal(got, old).all(), "lane_max differs from the butterfly it replaced"
