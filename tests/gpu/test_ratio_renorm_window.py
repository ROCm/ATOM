# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The filtered renorm window on one rank, with and without live rows."""

import flydsl.compiler as flyc
import flydsl.expr as fx
import pytest
import torch
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr.typing import Int32, Int64

from atom.model_ops.spec_sampling.verify.renorm import (
    top_k_top_p_renorm_from_tile_stats as renorm,
)
from atom.mono.device.hand_off import ACROSS_LAUNCHES
from atom.mono.device.ops import kernel_symbol, ld_f32, rsrc
from atom.mono.lm_head import ratio_plan

_STREAM = fx.Stream(None)


def _windows():
    filtered = next(
        key for key in ratio_plan.filter_variant_builds(6, 1024, True) if key.filtered
    )
    build = filtered.renorm_params(ratio_plan.geometry(16160, 8))
    tiles = build.geometry.num_tiles
    threads = renorm.THREADS
    num_modes = len(renorm.WindowRead)

    @flyc.kernel(
        name=kernel_symbol("test_window_reads"), known_block_size=[threads, 1, 1]
    )
    def windows(counts: Int64, maxima: Int64, dst: Int64):
        tid = fx.thread_idx.x
        maximum = ld_f32(maxima, tid % tiles)
        top = renorm.max_key(ld_f32(maxima, Int32(0)), build.fmt)
        read = (fx.block_idx.x == 0, ACROSS_LAUNCHES)
        for i, mode in enumerate(renorm.WindowRead):
            pairs = renorm.load_window_key_counts(
                counts, [maximum], top, tid, build, read, mode
            )
            for tile, word in enumerate(pairs.group(0)):
                index = (
                    (fx.block_idx.x * num_modes + i) * tiles + tile
                ) * threads + tid
                bo.buffer_store(word, rsrc(dst), index)

    @flyc.jit
    def run(counts: Int64, maxima: Int64, dst: Int64, stream: fx.Stream = _STREAM):
        windows(counts, maxima, dst).launch(grid=(2,), block=(threads,), stream=stream)

    return run, tiles


@pytest.mark.arch("gfx950")
def test_window_reads_align_count_pairs_and_mask_disabled_rows():
    run, tiles = _windows()
    assert 4 <= tiles <= 64
    offsets = torch.arange(tiles, device="cuda")
    maxima = (0x4200 - offsets).short().view(torch.bfloat16).float()
    width = renorm.WINDOW
    counts = (
        (torch.arange(tiles * width, device="cuda") % 997 + 1)
        .short()
        .view(tiles, width)
    )
    pos = torch.arange(width, device="cuda") - offsets[:, None]
    expected = counts.gather(1, pos.clamp_min(0)).masked_fill(pos < 0, 0)
    dst = torch.full(
        (2, len(renorm.WindowRead), tiles, width), -1, dtype=torch.int16, device="cuda"
    )
    run(
        counts.data_ptr(),
        maxima.data_ptr(),
        dst.data_ptr(),
        stream=torch.cuda.current_stream(),
    )
    assert torch.equal(dst[0], expected.expand_as(dst[0]))
    assert not dst[1].count_nonzero()
