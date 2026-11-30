# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""``runtime.full_wave``'s positive control on real builds (compile-only,
gfx950, no GPU launch): each whole-wave form of ``device.lane_max`` in a
plain kernel passes, and under a ``lane < 32`` branch is caught."""

import pytest

pytest.importorskip("aiter")
pytest.importorskip("flydsl")

import flydsl.compiler as flyc
import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr.typing import Int64

from atom.mono.device.lane_max import lane_amax, lane_max
from atom.mono.device.ops import kernel_symbol, ld_i32, rsrc
from atom.mono.runtime.compile import compile_recorded
from atom.mono.runtime.full_wave import check_full_wave

THREADS = 256
FORMS = ("i32", "u32", "f32", "amax")
_STREAM = fx.Stream(None)


class _Abi:
    @staticmethod
    def zeros():
        return (0, 0)


def _reduced(form: str, bits):
    """The form's whole-wave max of a lane's word, as its Int32 bits."""
    if form == "i32":
        return fx.Int32(lane_max(bits))
    if form == "u32":
        return fx.Int32(lane_max(fx.Uint32(bits)))
    f = bits.bitcast(fx.Float32)
    r = lane_max(f) if form == "f32" else lane_amax(abs(f))
    return fx.Float32(r).bitcast(fx.Int32)


def _launcher(form: str, narrowed: bool):
    name = kernel_symbol("full_wave_control", form=form, narrowed=int(narrowed))

    @flyc.kernel(name=name, known_block_size=[THREADS, 1, 1])
    def plain(src: Int64, out: Int64):
        i = fx.block_idx.x * THREADS + fx.thread_idx.x
        bo.buffer_store(_reduced(form, ld_i32(src, i)), rsrc(out), i)

    @flyc.kernel(name=name, known_block_size=[THREADS, 1, 1])
    def under_half_wave(src: Int64, out: Int64):
        i = fx.block_idx.x * THREADS + fx.thread_idx.x
        if (fx.thread_idx.x & 63) < 32:
            bo.buffer_store(_reduced(form, ld_i32(src, i)), rsrc(out), i)

    kernel = under_half_wave if narrowed else plain

    @flyc.jit
    def launch(src: Int64, out: Int64, stream: fx.Stream = _STREAM):
        kernel(src, out).launch(grid=(1, 1, 1), block=(THREADS,), stream=stream)

    return launch


@pytest.fixture(scope="module")
def builds():
    """{(form, narrowed): (launcher, its compile-only record)}."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("ARCH", "gfx950")
        patch.setenv("FLYDSL_GPU_ARCH", "gfx950")
        out = {}
        for form in FORMS:
            for narrowed in (False, True):
                launcher = _launcher(form, narrowed)
                out[(form, narrowed)] = (launcher, compile_recorded(launcher, _Abi))
        return out


@pytest.mark.parametrize("form", FORMS)
def test_a_plain_whole_wave_reduction_passes(builds, form):
    launcher, record = builds[(form, False)]
    assert record.whole_wave_reductions == 1
    check_full_wave(launcher, record.whole_wave_reductions)


@pytest.mark.parametrize("form", FORMS)
def test_a_whole_wave_reduction_under_a_half_wave_branch_is_caught(builds, form):
    launcher, record = builds[(form, True)]
    assert record.whole_wave_reductions == 1
    with pytest.raises(RuntimeError, match="under a partial exec mask"):
        check_full_wave(launcher, record.whole_wave_reductions)
