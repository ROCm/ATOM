# SPDX-License-Identifier: Apache-2.0
"""Byte-level oracle for ATOM's FP8 indexer key plane, shared by
tests/models/glm52/kernels/test_glm5_tp4_index_fp8.py (the CPU layers) and
tests/gpu/models/glm52/kernels/test_glm5_tp4_index_fp8.py (the GPU writers).

``oracle_plane`` is a transcription of aiter's pure-torch reference
(``aiter/op_tests/test_indexer_k_quant_and_cache.py``: ``_split_k_scale``,
``_write_block_preshuffle``, ``_compute_ref_scale``, ``run_torch``);
``kernel_plane`` writes the same input through the GLM-5.2 TP4 kernel's own
address arithmetic and its integer-exponent scale (``ue8m0_scale``). Neither
needs a GPU or aiter.
"""

import torch

from atom.models.glm52.mono.kernels.tp4_layout import (
    INDEX_ALIGNED_DIM,
    INDEX_DIM,
    INDEX_TILE,
    index_fp8_data_dword,
    index_fp8_scale_dword,
)

# gfx950 / MI355X: OCP e4m3 (torch.float8_e4m3fn), max 448.  gfx942 would be
# e4m3fnuz with max 240 -- see aiter/aiter/utility/dtypes.py:12-13.
FP8_MAX = 448.0
PAGE = 16


def ue8m0_scale(amax: torch.Tensor) -> torch.Tensor:
    """The fp32 power-of-two scale ATOM's FP8 index writer stores for one row.

    aiter computes ``exp2(ceil(log2(max(amax, 1e-4) / 448)))`` in floating point
    (``cache_kernels.cu:1921-1930``).  That is an exact statement about the
    exponent field: writing ``amax = m * 2**a`` with ``m`` in [1, 2),
    ``amax / 448 = (m / 1.75) * 2**(a - 8)`` and ``m / 1.75`` lies in
    [0.5714, 1.1429], so the smallest enclosing power of two is ``2**(a - 8)``
    when ``m <= 1.75`` and ``2**(a - 7)`` otherwise.  ``m > 1.75`` is exactly
    ``mantissa > 0x600000``.  The kernel computes it this way -- no division by
    448 and no log2, both of which can land on the wrong side of a power of two
    by one ulp and silently halve or double a whole row.
    """

    bits = torch.clamp(amax.to(torch.float32), min=1e-4).view(torch.int32)
    exponent = ((bits >> 23) & 0xFF) - 8
    exponent = exponent + ((bits & 0x7FFFFF) > 0x600000).to(torch.int32)
    return (exponent.clamp(1, 254) << 23).view(torch.float32)


def oracle_plane(
    k: torch.Tensor, slots: list[int], num_blocks: int, page: int = PAGE
) -> torch.Tensor:
    """aiter's pure-torch reference writer, transcribed."""

    head_dim = k.shape[-1]
    plane = torch.zeros((num_blocks, page, INDEX_ALIGNED_DIM), dtype=torch.uint8)
    flat = plane.view(num_blocks, page * INDEX_ALIGNED_DIM)
    values = k.to(torch.float32)
    amax = values.abs().max(dim=-1, keepdim=True).values
    scale = torch.pow(2.0, torch.ceil(torch.log2(amax / FP8_MAX)))
    quantized = (
        torch.clamp(values / scale, -FP8_MAX, FP8_MAX)
        .to(torch.float8_e4m3fn)
        .view(torch.uint8)
    )
    for i, slot in enumerate(slots):
        if slot < 0:
            continue
        block, offset = slot // page, slot % page
        token_tile, token_in_tile = offset // INDEX_TILE, offset % INDEX_TILE
        for col_tile in range(head_dim // INDEX_TILE):
            base = (
                token_tile * INDEX_TILE * head_dim
                + col_tile * INDEX_TILE * INDEX_TILE
                + token_in_tile * INDEX_TILE
            )
            flat[block, base : base + INDEX_TILE] = quantized[
                i, col_tile * INDEX_TILE : (col_tile + 1) * INDEX_TILE
            ]
        scale_offset = page * head_dim + offset * 4
        flat[block, scale_offset : scale_offset + 4] = scale[i].view(torch.uint8)
    return plane


def kernel_plane(
    k: torch.Tensor,
    slots: list[int],
    num_blocks: int,
    page: int = PAGE,
    *,
    preshuffle: bool = True,
    reciprocal: bool = True,
) -> torch.Tensor:
    """The same write through the kernel's own address arithmetic.

    ``preshuffle=False`` and ``reciprocal=False`` exist so the tests can show
    that this harness actually rejects the two layouts a reimplementation is
    most likely to produce by accident.
    """

    plane = torch.zeros((num_blocks, page, INDEX_ALIGNED_DIM), dtype=torch.uint8)
    flat = plane.view(-1)
    values = k.to(torch.float32)
    scale = ue8m0_scale(values.abs().max(dim=-1, keepdim=True).values)
    factor = (1.0 / scale) if reciprocal else scale
    quantized = (
        torch.clamp(values * factor, -FP8_MAX, FP8_MAX)
        .to(torch.float8_e4m3fn)
        .view(torch.uint8)
    )
    for i, slot in enumerate(slots):
        if slot < 0:
            continue
        pg, row = slot // page, slot % page
        # Four elements per store: one lane pair of the kernel's write wave.
        for column in range(0, INDEX_DIM, 4):
            if preshuffle:
                dword = index_fp8_data_dword(pg, row, column, page)
            else:
                dword = (pg * page * INDEX_ALIGNED_DIM + row * INDEX_DIM + column) // 4
            flat[dword * 4 : dword * 4 + 4] = quantized[i, column : column + 4]
        dword = index_fp8_scale_dword(pg, row, page)
        flat[dword * 4 : dword * 4 + 4] = scale[i].view(torch.uint8)
    return plane


def sample(tokens: int, seed: int = 0) -> tuple[torch.Tensor, list[int], int]:
    """`tokens` random BF16 index keys, written to consecutive slots, and the
    PAGEs they fill."""
    generator = torch.Generator().manual_seed(seed)
    k = torch.randn((tokens, INDEX_DIM), generator=generator).to(torch.bfloat16)
    slots = list(range(tokens))
    return k, slots, (tokens + PAGE - 1) // PAGE
