# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""``ops.head_sums4`` on one GPU, bit for bit: lane group g (lane // 16) of a
wave holds what ``head_sum`` gives part g (its lane-group reduction: xor 32,
then xor 16), and both equal the host's (p[j] + p[j ^ 32]) + (p[j ^ 16] +
p[j ^ 48]) in float32. Inputs: random parts of mixed magnitude and sign, so
the order of the additions shows in the bits."""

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
from flydsl.expr import range_constexpr
from flydsl.expr.typing import Int64

from atom.mono.device.ops import head_sum, head_sums4, kernel_symbol, ld_i32, rsrc

THREADS = 256
CTAS = 4
WAVES = CTAS * THREADS // 64
_STREAM = fx.Stream(None)


@flyc.kernel(name=kernel_symbol("head_sums4_gpu"), known_block_size=[THREADS, 1, 1])
def _sums(src: Int64, out: Int64, ref: Int64):
    """Lane i's four parts (src words 4 i ..): ``out[i]`` by ``head_sums4``,
    ``ref[4 i + g]`` part g by ``head_sum`` itself, its terms chosen so that
    ``head_part`` is the part exactly (one term (part, 1), the rest (0, 0))."""
    i = fx.block_idx.x * THREADS + fx.thread_idx.x
    parts = [ld_i32(src, 4 * i + g).bitcast(fx.Float32) for g in range(4)]
    bo.buffer_store(fx.Float32(head_sums4(parts)).bitcast(fx.Int32), rsrc(out), i)
    zero, one = fx.Float32(0.0), fx.Float32(1.0)
    for g in range_constexpr(4):
        terms = {(h, e): (zero, zero) for h in range(2) for e in range(4)}
        terms[0, 0] = (parts[g], one)
        r = head_sum(terms)
        bo.buffer_store(fx.Float32(r).bitcast(fx.Int32), rsrc(ref), 4 * i + g)


@flyc.jit
def _launch(src: Int64, out: Int64, ref: Int64, stream: fx.Stream = _STREAM):
    _sums(src, out, ref).launch(grid=(CTAS, 1, 1), block=(THREADS,), stream=stream)


def test_head_sums4_equals_head_sum_per_lane_group_bits():
    rng = np.random.default_rng(11)
    mag = np.float32(10.0) ** rng.integers(-6, 7, (WAVES, 64, 4))
    x = (rng.standard_normal((WAVES, 64, 4)) * mag).astype(np.float32)
    src = torch.from_numpy(x.reshape(-1).view(np.int32)).cuda()
    out = torch.zeros(WAVES * 64, dtype=torch.int32, device="cuda")
    ref = torch.zeros_like(src)
    _launch(
        src.data_ptr(), out.data_ptr(), ref.data_ptr(),
        stream=torch.cuda.current_stream(),
    )  # fmt: skip
    torch.cuda.synchronize()
    got = out.cpu().numpy().reshape(WAVES, 64)
    old = ref.cpu().numpy().reshape(WAVES, 64, 4)
    lanes = np.arange(64)
    want = np.empty((WAVES, 64), np.float32)
    for w in range(WAVES):
        for j in lanes:
            p = x[w, :, j // 16]
            want[w, j] = (p[j] + p[j ^ 32]) + (p[j ^ 16] + p[j ^ 48])
    mine = old[:, lanes, lanes // 16]
    assert (
        mine == want.view(np.int32)
    ).all(), "head_sum's reduction differs from the host"
    assert (got == mine).all(), "head_sums4 differs from head_sum's reduction"
