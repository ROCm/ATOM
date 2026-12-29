# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""The EP MoE combine tail with the next layer's input norm in one launch, for a model whose input norm is
``gemma_norm``'s (ATOM_MINIMAX_M3_FLY_NORM; gfx1250, bf16 wire; host side: ``../ep_combine_tail.py``).

``ep_combine_tail_norm`` is the same launch for decode steps, with a square sum in an order of its own. Here the
norm is the one a prefill step runs without this launch, byte for byte (``norm_math.py``):

* the phase, the arrival and the cross-device barrier are ``ep_combine_tail``'s (``_arrive_and_wait``);
* a workgroup of eight waves takes whole token rows, grid-strided: the top-k sum from +0 in k order in fp32, bf16,
  ``* scale``, ``+ addend`` with that kernel's roundings, then the residual add, the norm and its group-32 MXFP8.

No ``out`` row is written: the launch serves a combine whose only reader is the next layer's input norm.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
import mori.cco.device.flydsl as cco
from aiter.ops.flydsl.kernels.buffer_ops import (
    buffer_load,
    buffer_store,
    create_buffer_resource_from_addr,
)
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from . import norm_math as M
from .ep_combine_tail import SCOPE_SYS, _arrive_and_wait, _check_geometry
from .lanes import BLOCK, _bf_hi, _bf_lo, _f2bf2, _mxfp8

HIDDEN = M.HIDDEN
#: Workgroups at most: as many as the compute units of an MI455X hold at once. At 16384 rows 768 of them take 129 us,
#: 1024 take 160, 2048 take 137.
MAX_BLOCKS = 768


def make_ep_tail_norm(
    *,
    rank: int,
    npes: int,
    topk: int,
    hidden: int,
    slot_stride: int,
    off_xdb: int,
    max_tokens: int,
    has_scale: bool,
    max_polls: int,
    barrier: bool = True,
    early_push: bool = False,
):
    """Build the launch for one MegaMoE geometry (``make_ep_combine_tail_norm``'s arguments); returns a
    ``flyc.jit`` ``run_norm``. ``barrier`` False: without the cross-device barrier, for one GPU.
    """
    if hidden != HIDDEN:
        raise ValueError(f"the norm takes {HIDDEN} columns, not {hidden}")
    comb_bytes, out_bytes = _check_geometry(hidden, slot_stride, npes, max_tokens, topk)
    tags = "_sc" if has_scale else ""
    tags += ("_ep" if early_push else "") if barrier else "_nobar"
    kname = f"ep_tail_norm_r{rank}n{npes}_k{topk}_s{slot_stride}{tags}"

    @flyc.kernel(name=kname, known_block_size=[BLOCK, 1, 1])
    def ep_tail_norm(
        arena: fx.Int64,
        addr_flag: fx.Int64,
        addr_count: fx.Int64,
        addr_comb: fx.Int64,
        addr_add: fx.Int64,
        addr_res: fx.Int64,
        addr_w: fx.Int64,
        addr_res_out: fx.Int64,
        addr_q: fx.Int64,
        addr_qs: fx.Int64,
        n_tok: fx.Int32,
        n_blocks: fx.Int32,
        my_lsa_rank: fx.Int32,
        f32_scale: fx.Float32,
        f64_eps: fx.Float64,
    ):
        tid = fx.Int32(fx.thread_idx.x)
        bid = fx.Int32(fx.block_idx.x)
        rs_comb = create_buffer_resource_from_addr(
            addr_comb, num_records_bytes=comb_bytes
        )
        rs_add = create_buffer_resource_from_addr(addr_add, num_records_bytes=out_bytes)
        rs_res = create_buffer_resource_from_addr(addr_res, num_records_bytes=out_bytes)
        rs_res_out = create_buffer_resource_from_addr(
            addr_res_out, num_records_bytes=out_bytes
        )
        rs_w = create_buffer_resource_from_addr(addr_w, num_records_bytes=HIDDEN * 2)
        rs_q = create_buffer_resource_from_addr(
            addr_q, num_records_bytes=max_tokens * HIDDEN
        )
        rs_qs = create_buffer_resource_from_addr(
            addr_qs, num_records_bytes=max_tokens * (HIDDEN // 32)
        )
        lds = M.words()

        if const_expr(barrier):
            rs_flag = create_buffer_resource_from_addr(addr_flag, num_records_bytes=8)
            _arrive_and_wait(
                window=cco.Window(arena),
                rs_flag=rs_flag,
                addr_count=addr_count,
                n_blocks=n_blocks,
                my_lsa_rank=my_lsa_rank,
                tid=tid,
                bid=bid,
                rank=rank,
                npes=npes,
                off_xdb=off_xdb,
                max_polls=max_polls,
                early_push=early_push,
            )

        lane, wave, packs = M.place(tid)
        gain = M.gains(rs_w, packs)
        eps = M.split(f64_eps)
        t = bid
        while t < n_tok:
            s = []
            for j in range_constexpr(M.PACKS):
                acc_lo = [fx.Float32(0.0) for _ in range_constexpr(4)]
                acc_hi = [fx.Float32(0.0) for _ in range_constexpr(4)]
                for k in range_constexpr(topk):
                    v = Vec(
                        buffer_load(
                            rs_comb,
                            (t * fx.Int32(topk) + fx.Int32(k))
                            * fx.Int32(slot_stride // 4)
                            + packs[j] * fx.Int32(4),
                            vec_width=4,
                            dtype=T.i32,
                            cache_modifier=SCOPE_SYS,
                        )
                    )
                    for c in range_constexpr(4):
                        w_ = fx.Int32(v[c])
                        acc_lo[c] = acc_lo[c] + _bf_lo(w_)
                        acc_hi[c] = acc_hi[c] + _bf_hi(w_)
                off = (t * fx.Int32(HIDDEN // 8) + packs[j]) * fx.Int32(4)
                av = Vec(buffer_load(rs_add, off, vec_width=4, dtype=T.i32))
                rv = Vec(buffer_load(rs_res, off, vec_width=4, dtype=T.i32))
                out = []
                for c in range_constexpr(4):
                    o = _f2bf2(acc_lo[c], acc_hi[c])
                    if const_expr(has_scale):
                        o = _f2bf2(_bf_lo(o) * f32_scale, _bf_hi(o) * f32_scale)
                    a = fx.Int32(av[c])
                    out.append(_f2bf2(_bf_lo(o) + _bf_lo(a), _bf_hi(o) + _bf_hi(a)))
                sj, ro = M.add_residual(out, rv)
                s.append(sj)
                buffer_store(ro.ir_value(), rs_res_out, off)
            y = M.normed(s, gain, lane, wave, lds, aiter=False, eps=eps)
            for j in range_constexpr(M.PACKS):
                q, code, _ = _mxfp8([fx.Int32(y[j][c]) for c in range_constexpr(4)])
                M.store_mx(rs_q, rs_qs, t, packs[j], lane, q, code, 8)
            t = t + n_blocks

    @flyc.jit
    def run_norm(
        arena: fx.Int64,
        addr_flag: fx.Int64,
        addr_count: fx.Int64,
        addr_comb: fx.Int64,
        addr_add: fx.Int64,
        addr_res: fx.Int64,
        addr_w: fx.Int64,
        addr_res_out: fx.Int64,
        addr_q: fx.Int64,
        addr_qs: fx.Int64,
        n_tok: fx.Int32,
        n_blocks: fx.Int32,
        my_lsa_rank: fx.Int32,
        f32_scale: fx.Float32,
        f64_eps: fx.Float64,
        stream: fx.Stream,
    ):
        ep_tail_norm(
            arena,
            addr_flag,
            addr_count,
            addr_comb,
            addr_add,
            addr_res,
            addr_w,
            addr_res_out,
            addr_q,
            addr_qs,
            n_tok,
            n_blocks,
            my_lsa_rank,
            f32_scale,
            f64_eps,
        ).launch(grid=(n_blocks, 1, 1), block=[BLOCK, 1, 1], stream=stream)

    return run_norm
