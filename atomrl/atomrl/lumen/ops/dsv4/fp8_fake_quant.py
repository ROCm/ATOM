# SPDX-License-Identifier: MIT AND BSD-3-Clause
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
#
# Modified by Advanced Micro Devices, Inc.
# Source: https://github.com/PeterYang12/Megatron-LM/blob/5968896c17df62e9ee4b0abd30f83a2a17ef162c/megatron/core/fp8_fake_quant.py
#
# The source is the Megatron-LM fork that verl's DeepSeek-V4 ROCm image uses and
# carries the following notice:
#
# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions
# are met:
#  * Redistributions of source code must retain the above copyright
#    notice, this list of conditions and the following disclaimer.
#  * Redistributions in binary form must reproduce the above copyright
#    notice, this list of conditions and the following disclaimer in the
#    documentation and/or other materials provided with the distribution.
#  * Neither the name of NVIDIA CORPORATION nor the names of its
#    contributors may be used to endorse or promote products derived
#    from this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS ``AS IS'' AND ANY
# EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR
# PURPOSE ARE DISCLAIMED.  IN NO EVENT SHALL THE COPYRIGHT OWNER OR
# CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
# EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
# PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR
# PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY
# OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
# (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

"""FP8 fake quantization of the DeepSeek-V4 attention tensors ATOM's FP8 rollout rounds.

The GEMMs keep running in BF16; the operands are rounded through E4M3 the way ATOM
stores or quantizes them, with a straight-through estimator (the forward uses the
rounded value, the backward passes the gradient to the unrounded tensor unchanged):

* KV latent and attention query: one power-of-two scale per 64 NoPE channels, amax
  floored at 1e-10, the trailing RoPE channels untouched (the FP8 KV cache; ATOM's FP8
  attention reads the query in the same format);
* compressed KV: the same with no amax floor, and the scaled values in (-2^-8, 0)
  written as +0;
* indexer keys: one power-of-two scale per vector, amax floored at 1e-4, the scaled
  values in (-2^-8, 0) written as +0; indexer queries: one float scale per vector
  (amax floored at 1e-10, times fl(1/448), values multiplied by its reciprocal). Both
  before the Hadamard rotation;
* ``wo_a``: the weight with one power-of-two scale per 128x128 tile, as exported to the
  rollout, and the input with one power-of-two scale per 128 values, amax floored at
  1e-10 (:func:`fake_quant_groups`), as ATOM's FP8 GEMM quantizes it.

Adapted from that fork's ``megatron/core/fp8_fake_quant.py`` (see the header): the
negative flush, the float-scale indexer query and :func:`fake_quant_groups` are added,
the amax floors are the ones of the aiter kernels ATOM quantizes with, and the ``wo_a``
weight is rounded by the quantizer of the rollout export itself.
Pure PyTorch, no custom kernels.
"""

from __future__ import annotations

import torch

__all__ = [
    "AMAX_FLOOR",
    "E4M3_MAX",
    "INDEXER_KEY_AMAX_FLOOR",
    "KV_BLOCK_SIZE",
    "WEIGHT_BLOCK_SIZE",
    "fake_quant_groups",
    "fake_quant_kv_latent",
    "fake_quant_per_vector",
    "fake_quant_weight_blockwise",
]

E4M3_MAX = 448.0
# NoPE channels per scale in ATOM's FP8 KV cache.
KV_BLOCK_SIZE = 64
# Tile side of the FP8 checkpoint's weight scales (also the activation group size).
WEIGHT_BLOCK_SIZE = 128
# aiter's kAmaxFloor, which ATOM's dynamic FP8 quantizers seed each group's amax with.
AMAX_FLOOR = 1e-10
# The indexer-key cache write in aiter's fused_compress_attn floors the amax higher.
INDEXER_KEY_AMAX_FLOOR = 1e-4
# ATOM's compressor guards e4m3fnuz, which has no -0, by writing every scaled value in
# (-2^-8, 0) as +0; it does so on e4m3fn GPUs too.
_NEGATIVE_FLUSH_BOUND = -(2.0**-8)


def _scale_from_amax(
    amax: torch.Tensor, amax_floor: float | None = None
) -> torch.Tensor:
    """Per-block power-of-two scale from the block's absolute maximum.

    The ``tiny`` clamp only keeps an all-zero block (which rounds to zero regardless)
    away from a division by zero.
    """
    if amax_floor is not None:
        amax = amax.clamp(min=amax_floor)
    scale = (amax / E4M3_MAX).clamp(min=torch.finfo(torch.float32).tiny)
    return torch.exp2(torch.ceil(torch.log2(scale)))


def _round_to_e4m3(
    values: torch.Tensor,
    scale: torch.Tensor,
    *,
    inv_scale: torch.Tensor | None = None,
    flush_negative: bool = False,
) -> torch.Tensor:
    """Quantize ``values`` (float32) to E4M3 with ``scale`` and dequantize again.

    Divides by ``scale`` unless ``inv_scale`` is given, which multiplies instead (the
    same for a power-of-two scale). ``flush_negative`` writes the scaled values in
    (-2^-8, 0) as +0.
    """
    scaled = values / scale if inv_scale is None else values * inv_scale
    if flush_negative:
        scaled = torch.where(
            (scaled < 0) & (scaled > _NEGATIVE_FLUSH_BOUND), 0.0, scaled
        )
    return scaled.clamp(-E4M3_MAX, E4M3_MAX).to(torch.float8_e4m3fn).float() * scale


def _straight_through(x: torch.Tensor, rounded: torch.Tensor) -> torch.Tensor:
    """Forward ``rounded``, backward the identity on ``x``."""
    return x + (rounded.to(x.dtype) - x).detach()


def fake_quant_weight_blockwise(weight: torch.Tensor) -> torch.Tensor:
    """Round a 2-D weight to the value its FP8 checkpoint tensor holds: quantized by
    ``quant_fp8_blockwise2d_weight_pow2`` (one power-of-two scale per 128x128 tile), which
    also exports the weight to the rollout, and dequantized."""
    # Imported here: the quantize package imports aiter, this module does not.
    from atomrl.lumen.ops.quantize.blockwise2d_cache import cached_weight

    # Recompute can follow a no-grad forward. Only cache the rounded values,
    # never the straight-through connection to this forward's weight.
    rounded = cached_weight(weight, "wo_a", _round_weight_blockwise)
    return _straight_through(weight, rounded)


def _round_weight_blockwise(weight: torch.Tensor) -> torch.Tensor:
    from atomrl.lumen.ops.quantize.blockwise2d_pow2 import (
        quant_fp8_blockwise2d_weight_pow2,
    )

    q, scale = quant_fp8_blockwise2d_weight_pow2(weight, block_size=WEIGHT_BLOCK_SIZE)
    rows, cols = weight.shape
    scale = scale.repeat_interleave(WEIGHT_BLOCK_SIZE, 0)[:rows]
    scale = scale.repeat_interleave(WEIGHT_BLOCK_SIZE, 1)[:, :cols]
    return (q.float() * scale).to(weight.dtype)


def fake_quant_groups(
    x: torch.Tensor,
    block_size: int = WEIGHT_BLOCK_SIZE,
    *,
    amax_floor: float | None = AMAX_FLOOR,
    flush_negative: bool = False,
) -> torch.Tensor:
    """Round ``x`` through E4M3 with one power-of-two scale per ``block_size`` values of its
    last dim. The amax is floored at ``amax_floor`` before the exponent is taken (``None``
    for no floor); ``flush_negative`` writes the scaled values in (-2^-8, 0) as +0."""
    if x.shape[-1] % block_size:
        raise ValueError(
            f"fake_quant_groups: last dim {x.shape[-1]} is not a multiple of {block_size}"
        )
    grouped = x.detach().float().reshape(*x.shape[:-1], -1, block_size)
    scale = _scale_from_amax(grouped.abs().amax(dim=-1, keepdim=True), amax_floor)
    rounded = _round_to_e4m3(grouped, scale, flush_negative=flush_negative)
    return _straight_through(x, rounded.reshape(x.shape))


def fake_quant_kv_latent(
    kv: torch.Tensor,
    rope_dim: int,
    block_size: int = KV_BLOCK_SIZE,
    *,
    amax_floor: float | None = AMAX_FLOOR,
    flush_negative: bool = False,
) -> torch.Tensor:
    """Round a KV latent ``[..., head_dim]`` the way an FP8 KV cache stores it.

    The leading ``head_dim - rope_dim`` (NoPE) channels go through
    :func:`fake_quant_groups`; the trailing ``rope_dim`` channels are returned untouched.
    ``amax_floor`` is ``None`` for ATOM's compressed KV, which has no floor. ATOM's FP8
    attention reads the query in this format too.
    """
    nope = kv.shape[-1] - rope_dim
    if nope <= 0 or nope % block_size:
        raise ValueError(
            f"fake_quant_kv_latent: {kv.shape[-1]} channels minus {rope_dim} RoPE channels is not "
            f"a multiple of the KV block size {block_size}"
        )
    head = fake_quant_groups(
        kv[..., :nope],
        block_size,
        amax_floor=amax_floor,
        flush_negative=flush_negative,
    )
    return torch.cat((head, kv[..., nope:]), dim=-1)


def fake_quant_per_vector(
    x: torch.Tensor,
    out_dtype: torch.dtype | None = None,
    *,
    pow2_scale: bool = True,
    amax_floor: float = AMAX_FLOOR,
    flush_negative: bool = False,
) -> torch.Tensor:
    """Round ``x`` through E4M3 with one scale over its whole last dim, amax floored at
    ``amax_floor``. An optional ``out_dtype`` casts only after fake quantization.

    ``pow2_scale=False`` is ATOM's FP8 indexer query: the scale is amax * fl(1/448), and
    the values are multiplied by its fp32 reciprocal.
    """
    values = x.detach().float()
    amax = values.abs().amax(dim=-1, keepdim=True)
    if pow2_scale:
        scale = _scale_from_amax(amax, amax_floor)
        rounded = _round_to_e4m3(values, scale, flush_negative=flush_negative)
    else:
        scale = amax.clamp(min=amax_floor) * torch.tensor(
            1.0 / E4M3_MAX, dtype=torch.float32
        )
        rounded = _round_to_e4m3(
            values, scale, inv_scale=1.0 / scale, flush_negative=flush_negative
        )
    out = _straight_through(x, rounded)
    return out if out_dtype is None else out.to(out_dtype)
