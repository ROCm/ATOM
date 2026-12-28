# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The FP8 -> FP4 index page conversion by its definition, in float64: what the
kernel of `index_landing` is held to on a GPU (`gpu.test_pd_index_landing`) and
what stands in for it on a CPU (`test_pd_index_landing`)."""

import torch

FP4_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def fp8_index_pages(keys, index_dim):
    """`(num_pages, block_size, 128)` float keys as a producer stores them: E4M3
    with a power-of-two fp32 scale a row, 16 x 16 tiles, scales after the keys."""
    num_pages, block_size, _ = keys.shape
    amax = keys.abs().amax(-1).clamp_min(1e-4)
    scale = torch.exp2(torch.ceil(torch.log2(amax / 448)))
    codes = (keys / scale[..., None]).to(torch.float8_e4m3fn).view(torch.uint8)
    pages = torch.randint(
        0, 255, (num_pages, block_size * index_dim), dtype=torch.uint8
    ).to(keys.device)
    tiles = codes.view(num_pages, block_size // 16, 16, 8, 16).transpose(2, 3)
    pages[:, : block_size * 128] = tiles.reshape(num_pages, -1)
    rows = slice(block_size * 128, block_size * 132)
    pages[:, rows] = scale.float().contiguous().view(torch.uint8)
    return pages


def fp4_index_pages(pages, block_size):
    """`(keys, scales)` an FP4 MFMA index holds for FP8 `pages`, as flat bytes a
    page: each 32-dim group's e8m0 scale is ceil(log2(amax / 6)), its values round
    to E2M1 with ties to even."""
    num_pages = pages.shape[0]
    tiles = pages[:, : block_size * 128].view(num_pages, block_size // 16, 8, 16, 16)
    codes = tiles.transpose(2, 3).reshape(num_pages, block_size, 4, 32)
    row_scale = pages[:, block_size * 128 : block_size * 132].contiguous()
    row_scale = row_scale.view(torch.float32).double()
    values = codes.contiguous().view(torch.float8_e4m3fn).double()
    values = values.abs() * row_scale[..., None, None]
    exponent = torch.ceil(torch.log2(values.amax(-1).clamp_min(6 * 2.0**-126) / 6))
    values = values / torch.exp2(exponent)[..., None]
    grid = torch.tensor(FP4_VALUES, dtype=torch.float64, device=pages.device)
    distance = (values[..., None] - grid).abs()
    nearest = distance.amin(-1, keepdim=True)
    even = torch.arange(8, device=pages.device) % 2 == 0
    tied = (distance == nearest).sum(-1, keepdim=True) > 1
    fp4 = ((distance == nearest) & (~tied | even)).int().argmax(-1)
    fp4 = fp4 | ((codes.int() >> 7) << 3)
    packed = (fp4[..., 0::2] | (fp4[..., 1::2] << 4)).to(torch.uint8)
    # MFMA: a 64-row group's keys by 32-dim chunk, its scales [chunk % 2, row % 32,
    # chunk // 2, row // 32] (`fp4_cache_byte`, `fp4_scale_byte`).
    groups = block_size // 64
    keys = packed.view(num_pages, groups, 64, 4, 16).transpose(2, 3)
    scales = (exponent + 127).to(torch.uint8).view(num_pages, groups, 2, 32, 2, 2)
    scales = scales.permute(0, 1, 5, 3, 4, 2)
    return keys.reshape(num_pages, -1), scales.reshape(num_pages, -1)
