# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Bit-exact SiLU for the gfx1250 KDA Conv1D Gluon kernels.

``silu_exact(acc)`` returns the same FP32 bits as ``acc / (1 + gl.exp(-acc))``
compiled without FMA fusion, for every FP32 input including NaN payloads, in
about a third of the instructions:

- ``gl.exp`` widens exp2's range for arguments below -126 with a
  compare/select/add/ldexp sequence. That only changes results below 2**-126,
  where ``1 + exp(-acc)`` rounds to 1 either way, so a raw ``v_exp_f32`` gives
  the same denominator.
- The IEEE division is a div_scale/rcp/fma/div_fmas/div_fixup sequence. The
  denominator is at least 1, so ``acc * rcp(d)`` corrected once by its FMA
  residual rounds the same way. The residual is negated so that ``-0.0``
  keeps its sign.
- An infinite denominator or ``acc = +inf`` makes the residual NaN; the
  uncorrected ``acc * rcp(d)`` is then the IEEE quotient (``-0.0``, ``+inf``
  or the input NaN).

``tests/test_kda_conv1d_gluon_silu.py`` checks all 2**32 inputs.
"""

import triton.experimental.gluon.language as gl
from triton.experimental import gluon
from triton.language import core


@core.extern
def _native_exp2(arg0, _semantic=None):
    return core.extern_elementwise(
        "",
        "",
        [arg0],
        {(core.dtype("fp32"),): ("__ocml_native_exp2_f32", core.dtype("fp32"))},
        is_pure=True,
        _semantic=_semantic,
    )


@core.extern
def _native_recip(arg0, _semantic=None):
    return core.extern_elementwise(
        "",
        "",
        [arg0],
        {(core.dtype("fp32"),): ("__ocml_native_recip_f32", core.dtype("fp32"))},
        is_pure=True,
        _semantic=_semantic,
    )


@gluon.jit
def silu_exact(acc):
    # acc * -log2(e), the product gl.exp(-acc) folds to; a NaN keeps its sign.
    denominator = 1.0 + _native_exp2(acc * -1.4426950408889634)
    r = _native_recip(denominator)
    quotient = acc * r
    corrected = gl.fma(-gl.fma(denominator, quotient, -acc), r, quotient)
    is_nan = corrected != corrected  # noqa: PLR0124 - NaN test
    return gl.where(is_nan, quotient, corrected)
