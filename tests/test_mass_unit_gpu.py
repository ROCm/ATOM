# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""``floor_bin_counts.mass_unit`` on one GPU, every fp32 p in [0, 1] (each
bit pattern from +0 to 1.0, subnormals among them), against the integer
formula it replaced: p's significand placed at bit 24 of an int64 and
shifted right by ``174 - frac_bits - exponent`` clamped to [0, 63], which is
``trunc(p * 2**frac_bits)`` from p's bits alone. ``frac_bits`` past 32
(the two-word path, the production 40 and a row past 2**22 ids' fewer),
32 itself, and below it (one word)."""

import pytest

pytest.importorskip("aiter")
pytest.importorskip("flydsl")
torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("needs a GPU", allow_module_level=True)

import flydsl.compiler as flyc
import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr.typing import Int32, Int64

from atom.model_ops.spec_sampling.verify.floor_bin_counts import mass_unit
from atom.model_ops.spec_sampling.verify.layout import MASS_FRAC_BITS
from atom.mono.device.ops import i64_words, kernel_symbol, rsrc

THREADS = 256
#: p's launched a chunk.
CHUNK = 1 << 24
#: fp32 1.0's bits: p runs over the patterns 0 .. ONE_BITS.
ONE_BITS = 0x3F800000
_STREAM = fx.Stream(None)


def _launcher(frac_bits: int):
    """A launch storing ``mass_unit`` of the fp32 of bits ``base + i`` as
    words ``2 i``, ``2 i + 1`` of ``out``, ``CHUNK`` of them."""

    @flyc.kernel(
        name=kernel_symbol(f"mass_unit_f{frac_bits}_gpu"),
        known_block_size=[THREADS, 1, 1],
    )
    def _units(base: Int32, out: Int64):
        i = fx.block_idx.x * THREADS + fx.thread_idx.x
        p = (base + i).bitcast(fx.Float32)
        lo, hi = i64_words(mass_unit(p, frac_bits))
        bo.buffer_store(lo, rsrc(out), 2 * i)
        bo.buffer_store(hi, rsrc(out), 2 * i + 1)

    @flyc.jit
    def _launch(base: Int32, out: Int64, stream: fx.Stream = _STREAM):
        _units(base, out).launch(
            grid=(CHUNK // THREADS, 1, 1), block=(THREADS,), stream=stream
        )

    return _launch


def _replaced_formula(bits: torch.Tensor, frac_bits: int) -> torch.Tensor:
    """The integer ``mass_unit`` this one replaced, of fp32 bits (int64)."""
    significand = ((bits & 0x7FFFFF) | 0x800000) << 24
    shift = (174 - frac_bits - (bits >> 23)).clamp(0, 63)
    return significand >> shift


@pytest.mark.parametrize("frac_bits", [MASS_FRAC_BITS, 36, 32, 31])
def test_mass_unit_is_the_replaced_formula_for_every_p_in_0_1(frac_bits):
    launch = _launcher(frac_bits)
    out = torch.empty(CHUNK, dtype=torch.int64, device="cuda")
    for base in range(0, ONE_BITS + 1, CHUNK):
        launch(base, out.data_ptr(), stream=torch.cuda.current_stream())
        n = min(CHUNK, ONE_BITS + 1 - base)
        bits = torch.arange(base, base + n, dtype=torch.int64, device="cuda")
        want = _replaced_formula(bits, frac_bits)
        bad = (out[:n] != want).nonzero()
        assert bad.numel() == 0, (
            f"frac_bits {frac_bits}: p bits {hex(base + int(bad[0]))} gives "
            f"{int(out[int(bad[0])])}, the formula {int(want[int(bad[0])])}"
        )
