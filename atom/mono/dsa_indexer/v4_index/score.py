# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""The DeepSeek-V4 indexer's FP8-plane scoring both mono indexers share (the
fused one's ``kernels.index_score``, the standalone one's ``score``).
"""

import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr import range_constexpr
from flydsl.expr.typing import T

from atom.mono.device.ops import butterfly, head_sum, mfma_fp8, rsrc, st_dev, traced
from atom.mono.dsa_indexer.v4_index import plan as ip
from atom.mono.plan.execution import THREADS

TILE = ip.BLOCK_ROWS

# a score task's chunks at most: 1 << this, loads in flight together
TASK_CHUNKS_LOG2 = 3

TASK_CHUNKS = 1 << TASK_CHUNKS_LOG2

TILE_BYTES = TILE * ip.DIM + TILE * 4  # 8 preshuffled rows, then 8 fp32 scales

PER_THREAD = ip.SEG // THREADS

NEG = float("-inf")

FLT_MAX = 3.4028234663852886e38


def _plane_ptr(plane, tile, byte):
    return fx.inttoptr(
        fx.PointerType.get(T.i32, fx.AddressSpace.Global, 16),
        plane + fx.Int64(tile) * TILE_BYTES + fx.Int64(byte),
    )


def _chunk_keys(a, t, ch0, width, wave, lane):
    """This lane's keys of chunks [ch0, ch0 + width) through token t's tile
    table (wave: a tile pair a chunk): every table load, then every key load,
    none waited on. A slot past ``width`` re-reads the last chunk (cache hits);
    a chunk past the table reads its last tile."""
    j = lane // 16
    r8 = lane % 8
    blks = [
        (ch0 + fx.min(width - 1, m)) * (ip.CHUNK // TILE) + 2 * wave + lane % 16 // 8
        for m in range(TASK_CHUNKS)
    ]
    tiles = [
        fx.Int32(
            bo.buffer_load(
                rsrc(a["itab"]),
                t * a["itab_stride"] + fx.min(blk, a["itab_len"] - 1),
                vec_width=1,
                dtype=T.i32,
            )
        )
        for blk in blks
    ]
    keys = []
    for blk, tile in zip(blks, tiles):
        ks = fx.Int32(
            fx.ptr_load(_plane_ptr(a["plane"], tile, TILE * ip.DIM + r8 * 4))
        ).bitcast(fx.Float32)
        kv = [
            fx.Vector(
                fx.ptr_load(
                    _plane_ptr(a["plane"], tile, ((4 * p + j) * TILE + r8) * 16),
                    result_type=fx.Vector.make_type(4, fx.Int32),
                )
            )
            for p in range(2)
        ]
        b64 = fx.Vector.from_elements(
            [kv[p][d] for p in range(2) for d in range(4)], fx.Int32
        ).bitcast(fx.Int64)
        keys.append((blk, ks, b64))
    return keys


def _token_query(a, t, lane):
    """Token t's index q (this lane's MFMA A operand) and head weights, per
    16-head half."""
    j = lane // 16
    query = []
    for h in range(2):
        qw = [
            fx.Vector(
                bo.buffer_load(
                    rsrc(a["iq"]),
                    ((t * ip.HEADS + h * 16 + lane % 16) * ip.DIM + (4 * p + j) * 16)
                    // 4,
                    vec_width=4,
                    dtype=T.i32,
                )
            )
            for p in range(2)
        ]
        a64 = fx.Vector.from_elements(
            [qw[p][d] for p in range(2) for d in range(4)], fx.Int32
        ).bitcast(fx.Int64)
        wts = [
            fx.Float32(
                bo.buffer_load(
                    rsrc(a["iw"]),
                    t * ip.HEADS + h * 16 + 4 * j + e,
                    vec_width=1,
                    dtype=T.f32,
                )
            )
            for e in range(4)
        ]
        query.append((a64, wts))
    return query


@traced
def _score_chunk(c, t, bound, blocks, query, blk, ks, b64):
    """Token t's scores (``bound`` its columns, ``blocks`` its candidate
    blocks) of the tile holding ``blk``, and its block's best on a candidate
    producer; see the module."""
    lane = c["lane"]
    a = c["args"]
    r8 = lane % 8
    col = blk * TILE + r8
    terms = {}
    for h in range_constexpr(2):
        a64, wts = query[h]
        acc = fx.Vector.filled(4, 0.0, fx.Float32)
        for x in range_constexpr(4):
            acc = mfma_fp8(a64[x], b64[x], acc)
        for e in range_constexpr(4):
            terms[h, e] = (fx.max(acc[e] * ks, fx.Float32(0.0)), wts[e])
    live = col < bound
    score = fx.Float32(live.select(head_sum(terms), fx.Float32(NEG)))
    if lane < 16:
        st_dev(score, a["ilog"], t * a["lstride"] + col)
    if a["iprod"] != 0:
        # a block's best visible score: its 8 rows are 8 lanes
        best = fx.Float32(fx.isnan(score).select(fx.Float32(NEG), score))
        best = fx.Float32(live.select(best, fx.Float32(NEG)))
        best = butterfly(best, (1, 2, 4), fx.max)
        best = fx.min(best, fx.Float32(FLT_MAX))
        newest = blk == blocks - 1
        best = fx.Float32(newest.select(fx.Float32(float("inf")), best))
        if (lane < 16) & (r8 == 0) & (blk < blocks):
            st_dev(best, a["ibmax"], t * a["bstride"] + blk)
