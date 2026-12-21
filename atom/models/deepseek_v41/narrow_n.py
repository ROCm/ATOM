# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""N padding of the V4.1 linears whose preshuffled 32x32 group32 FP8 GEMM cannot tile their N.

gfx1250's preshuffled group32 FP8 GEMM covers 128 output columns a tile, so an N that 32 divides
but 128 does not reads past the weight. V4.1 has one such linear: the shared expert's ``gate_up_proj``
at TP8 (N = 2 * 288 = 576); TP4 (1152) and every other V4.1 FP8 linear are whole tiles.

The weight and scale are zero-padded once, when the layer is processed after loading, and the GEMM
runs on the padded pair with its output trimmed back to the logical N. The layer's own ``weight`` and
``weight_scale`` stay the logical (unpadded) shape -- they are views of the first rows of the padded
buffers, so the mono weight capture, which reads them and refuses an ``is_output_padded`` layer,
sees exactly what it saw before, and a weight sync that writes them in place leaves the zero pad.

TEMPORARY: this works around AITER's gfx1250 preshuffled GEMM not handling an N tail. Remove this module
(and its one call in ``moe.py``) once the AITER fix lands (pending).
"""

import functools

import torch
from aiter import dtypes

from atom.model_ops.blockscale import native_quant_linear
from atom.model_ops.linear import MergedColumnParallelLinear

# Architectures whose preshuffled 32x32 group32 FP8 GEMM needs N in multiples of this.
_N_ALIGN = {"gfx1250": 128}


@functools.lru_cache(maxsize=1)
def n_align() -> int:
    from aiter.jit.utils.chip_info import get_gfx

    return _N_ALIGN.get(get_gfx().removesuffix("-strict"), 1)


def _pad_rows(t: torch.Tensor, rows: int) -> torch.Tensor:
    """``t`` ([n, k] of a one-byte dtype) with zero rows appended up to ``rows``."""
    out = torch.zeros((rows, t.shape[1]), dtype=torch.uint8, device=t.device)
    out[: t.shape[0]] = t.view(torch.uint8)
    return out.view(t.dtype)


class NarrowNMergedColumnParallelLinear(MergedColumnParallelLinear):
    """A ``MergedColumnParallelLinear`` that runs its GEMM N-padded where the arch's preshuffled
    group32 FP8 GEMM needs it (see the module docstring). Installed on a built layer by
    ``pad_narrow_n``; the layer is otherwise unchanged."""

    _n_padded = (
        None  # (padded weight, padded scale) of the logical weight / scale, or None
    )

    def process_weights_after_loading(self):
        super().process_weights_after_loading()
        self._n_padded = None
        weight, scale = self.weight, self.weight_scale
        if (
            self.native_a8_group_rows != 32
            or self.runs_bf16
            or not getattr(weight, "is_shuffled", False)
            or self.bias is not None
            or weight.dim() != 2
            or weight.dtype != torch.float8_e4m3fn
            or scale is None
        ):
            return
        n = weight.shape[0]
        align = n_align()
        if n % 32 or n % align == 0:
            return
        # Zero-pad N (weight rows, and one scale row a 32 rows) up to a multiple of ``align``: AITER's gfx1250
        # preshuffled 32x32 group32 FP8 GEMM tiles 128 output columns and would read past a narrower weight.
        # Zero rows give zero outputs; ``forward`` trims them. Temporary, until the AITER fix lands.
        n_pad = -(-n // align) * align
        w = _pad_rows(weight.data, n_pad)
        s = _pad_rows(scale.data, n_pad // 32)
        # The layer keeps the logical rows, as views of the padded buffers' first rows.
        weight.data = w[:n]
        scale.data = s[: n // 32]
        self._n_padded = (w, s)

    def forward(self, x, x_scale=None, otype=dtypes.bf16, out=None):
        padded = self._n_padded
        if padded is None or out is not None:
            return super().forward(x, x_scale, otype, out)
        w, s = padded
        if self.weight.data.data_ptr() != w.data_ptr():
            raise RuntimeError(
                f"{self.prefix}: the weight was rebound after its N padding was built"
            )
        y = native_quant_linear(
            x,
            w,
            s,
            x_scale=x_scale,
            weight_group_rows=32,
            weight_preshuffled=True,
            dtype=otype,
        )
        # Trim the output back to the logical N: the columns past it come from the zero-padded rows above
        # (the GEMM ran on the 128-aligned N). Temporary, with the padding, until the AITER fix lands.
        return y[..., : self.weight.shape[0]].contiguous()


def pad_narrow_n(linear: MergedColumnParallelLinear) -> None:
    """Make ``linear`` run N-padded after its weights load where this arch's preshuffled group32 FP8
    GEMM needs it; a no-op on an arch that does not."""
    if n_align() > 1 and type(linear) is MergedColumnParallelLinear:
        linear.__class__ = NarrowNMergedColumnParallelLinear
