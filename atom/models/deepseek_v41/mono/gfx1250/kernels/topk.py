# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# ruff: noqa
# fmt: off
"""Selection primitives and LDS layout for the standalone indexer."""
from __future__ import annotations


import flydsl.expr as fx
from flydsl.compiler.ast_rewriter import ASTRewriter
from flydsl.expr import gpu, range_constexpr

from atom.models.deepseek_v41.mono.gfx1250.kernels import device as hx
from atom.models.deepseek_v41.mono.gfx1250.kernels import dims as D
from atom.models.deepseek_v41.mono.gfx1250.kernels import index_plan as IP

I32, F32 = fx.Int32, fx.Float32
THREADS, WAVES = D.THREADS, D.WAVES
PER_THREAD = 32
LDS_KEYS = THREADS * PER_THREAD          # 8192
INT_MIN = -(2 ** 31)
HIST_WORDS = 256 + 32
TOPK = 512
# LDS (bytes, from the stage's base): keys, 3 histograms, the scan buffer
O_KEYS = 0
O_HIST = O_KEYS + LDS_KEYS * 4
O_BUF = O_HIST + 3 * HIST_WORDS * 4
LDS_BYTES = O_BUF + WAVES * 4


def i64(x):
    return fx.Int64(x)


def order_key(bits):
    return (bits < 0).select(~bits, bits | I32(INT_MIN))


def ult(a, b):
    return (a ^ I32(INT_MIN)) < (b ^ I32(INT_MIN))


def wave_incl_scan(v, lane):
    lane = hx.fresh(lane)
    for off in (1, 2, 4, 8, 16):
        moved = hx.lane_gather(v, fx.max(lane - off, I32(0)))
        v = v + (lane >= off).select(moved, I32(0))
    return v


def _ballot(p):
    return I32(hx.intrin(hx.i32(), "llvm.amdgcn.ballot.i32", [p]))


def _popc(m):
    return I32(hx.intrin(hx.i32(), "llvm.ctpop.i32", [m]))


def wave_max(v):
    for off in (1, 2, 4, 8, 16):
        v = fx.max(v, v.shuffle_xor(off, 32))
    return v


@ASTRewriter.transform
def block_excl_scan(v, lane, wave, buf):
    lane = hx.fresh(lane)
    wave = hx.fresh(wave)
    incl = wave_incl_scan(v, lane)
    gpu.barrier()
    if lane == 31:
        hx.lstore(buf + wave * 4, incl)
    gpu.barrier()
    before = I32(0)
    for w in range_constexpr(WAVES):
        cnt = hx.lload(buf + w * 4, I32)
        before = before + (w < wave).select(cnt, I32(0))
    return incl - v + before


O_OUT = LDS_BYTES                        # lds_topk's staged outputs (k <= 2048: (bits, i) pairs)
O_CNT = O_OUT + 2048 * 8                 # stage_select_any's per-row task counts [TR]
O_RBD = O_CNT + 64 * 4                   # stage_select_any's per-row bound, batch slot and input count [TR] each
LDS_BYTES2 = O_RBD + 3 * 64 * 4



SEG, KSEL, KBLK, NCAND, NLMAX = IP.SEG, IP.KSEL, IP.KBLK, IP.NCAND, IP.NLMAX
_cdiv, _lists, _lists_rt, _list_inputs_rt, _list_count_rt = IP.cdiv, IP.lists, IP.lists_rt, IP.list_inputs_rt, IP.list_count_rt
MODE_SEL, MODE_RX, MODE_BLK = 0, 1, 2


def rx_context(c, tok, bd):
    """A REINDEX token's compacted columns (index_plan.rx_context; its last kept block from icand)."""
    kept = IP.rx_kept(bd)
    last = hx.gload(c["icand"] + i64(tok * NCAND + fx.max(kept - 1, I32(0))) * 4, I32)
    return IP.rx_context(kept, last, bd)


@ASTRewriter.transform
def _n_of_rt(c, mode, tok, bd):
    nx = fx.max(bd, I32(0))
    if mode == MODE_RX:
        nx = rx_context(c, tok, bd)
    if mode == MODE_BLK:
        nx = _cdiv(fx.max(bd, I32(0)), I32(8))
    return nx
