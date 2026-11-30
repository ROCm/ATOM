# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""The EP MoE combine tail in one launch (gfx1250, aiter MegaMoE fused-scatter combine, bf16 wire).

Today the tail of an EP decode MoE layer takes four launches:
- aiter's 1-block cross-device barrier (``ep_combine_fused_sync``);
- its 512-block top-k reduce (``ep_combine_fused``);
- then two torch ops, ``* routed_scale`` and ``+ shared_out``.

This launch does all four, with the same bytes:

* **Phase (every workgroup).**
  - Every workgroup reads this call's phase from the combine's phase word.
  - The last workgroup to arrive (one agent-scope fetch-add on a launch counter) advances the word by one and
    re-arms the counter.
  - Before that fetch-add, every workgroup's read of the phase has drained, so no workgroup can read the next
    call's phase.
* **Barrier.**
  - Workgroup 0, one lane per peer: pushes the phase into slot ``rank`` of each peer's barrier words. This is a
    system-scope release store, the same as the sync kernel.
  - Every workgroup, one lane per peer: polls its own slot of that peer until it holds at least the phase, with
    a bounded poll count that traps.
  - The reduce then reads comb_inp with system-scope loads (served coherently with the peers' fabric writes; no
    lane touched those lines before the polls), the same hand-off the S1F kernel uses for its rows. v1 put a
    system acquire fence in every wave and gave every 256 lanes a workgroup: it lost 6.9 µs to the four-launch
    path at 160 tokens (480 workgroups) while winning 3.9 at 8, so v2 drops the fence and caps the grid.
* **Reduce (16 bytes a lane: 8 bf16 of one token row; grid-strided over at most 128 workgroups).**
  - ``acc = +0``, then ``acc += float(slot[t * topk + k])`` for k in order, all in fp32.
  - Round to bf16 (round to nearest even). This is ``ep_combine_fused``'s arithmetic.
  - Then ``float(r) * scale`` rounded to bf16 (skipped at scale 1.0), and ``float(r) + float(addend)`` rounded,
    which is torch's bf16 mul / add (fp32 opmath).
  - Stored to a fresh output. The combine's own output buffer is shared by all layers, so writing there would
    alias a layer output that a reader may still hold.

The barrier's protocol (phase words, monotonic ``>=``, peer slot mapping) is the sync kernel's own, so calls of
this launch and of the four-launch path can interleave on the same words.

Every buffer resource carries the allocation's size, so an out-of-range lane reads 0 and its store is dropped.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
import mori.cco.device.flydsl as cco
from flydsl.expr import arith, const_expr, range_constexpr
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from aiter.ops.flydsl.kernels import communication_ops_utils as comm_ops
from aiter.ops.flydsl.kernels.buffer_ops import (
    buffer_load,
    buffer_store,
    create_buffer_resource_from_addr,
)
from aiter.ops.flydsl.kernels.gemm_common_gfx1250 import workgroup_barrier

BLOCK = 256  # lanes a workgroup
MAX_BLOCKS = 512  # grid cap: every workgroup polls the barrier and takes one arrival atomic
#: gfx12 CPol SCOPE field (bits [4:3]) = system: the load is served coherently with the peers' writes.
SCOPE_SYS = 3 << 3
PACK = 16  # bytes a lane: 8 bf16
WAVE = 32


def _bf_lo(w):
    return (w << fx.Int32(16)).bitcast(fx.Float32)


def _bf_hi(w):
    return (w & fx.Int32(-65536)).bitcast(fx.Float32)


def _f2bf2(lo, hi):
    """Two fp32 -> packed bf16 bits (round to nearest even, the same convert as ``ep_combine_fused``)."""
    v = Vec.from_elements([lo, hi], fx.Float32)
    return Vec(v.to(fx.BFloat16).bitcast(fx.Int32))[0]


def make_ep_combine_tail(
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
):
    """Build the launch for one MegaMoE geometry; returns a ``flyc.jit`` ``run``.

    ``slot_stride`` is the bf16 combine wire's slot pitch in bytes. ``off_xdb`` is the arena offset of the
    combine's cross-device barrier words. ``max_tokens`` bounds the comb_inp region (``max_tokens * topk``
    slots) and the output (``max_tokens`` rows) for the hardware range checks.
    """
    if hidden * 2 % PACK:
        raise ValueError(f"hidden {hidden} is not a multiple of {PACK // 2}")
    if slot_stride % PACK or slot_stride < hidden * 2:
        raise ValueError(f"slot stride {slot_stride} B does not hold a {hidden}-wide bf16 row at 16 B alignment")
    if npes > WAVE:
        raise ValueError(f"{npes} peers > one wave of barrier lanes")
    packs_per_tok = hidden * 2 // PACK
    comb_bytes = max_tokens * topk * slot_stride
    out_bytes = max_tokens * hidden * 2
    if comb_bytes >= 1 << 31 or out_bytes >= 1 << 31:
        raise ValueError("comb_inp / output past the 2 GiB buffer-offset range")
    kname = f"ep_combine_tail_r{rank}n{npes}_k{topk}_h{hidden}_s{slot_stride}{'_sc' if has_scale else ''}"

    @flyc.kernel(name=kname, known_block_size=[BLOCK, 1, 1])
    def ep_combine_tail(
        arena: fx.Int64,
        addr_flag: fx.Int64,
        addr_count: fx.Int64,
        addr_comb: fx.Int64,
        addr_out: fx.Int64,
        addr_add: fx.Int64,
        n_tok: fx.Int32,
        n_blocks: fx.Int32,
        my_lsa_rank: fx.Int32,
        f32_scale: fx.Float32,
    ):
        tid = fx.Int32(fx.thread_idx.x)
        bid = fx.Int32(fx.block_idx.x)
        window = cco.Window(arena)
        rs_flag = create_buffer_resource_from_addr(addr_flag, num_records_bytes=8)
        rs_comb = create_buffer_resource_from_addr(addr_comb, num_records_bytes=comb_bytes)
        rs_out = create_buffer_resource_from_addr(addr_out, num_records_bytes=out_bytes)
        rs_add = create_buffer_resource_from_addr(addr_add, num_records_bytes=out_bytes)

        # ---- this call's phase; the last workgroup advances it ----
        phase = fx.Int64(buffer_load(rs_flag, 0, vec_width=1, dtype=T.i64))
        comm_ops.waitcnt_all()  # every lane's read of the phase has landed before the arrival below
        workgroup_barrier()
        if tid == 0:
            old = fx.Int32(comm_ops.atomic_add_agent(addr_count, fx.Int32(1)))
            if old == n_blocks - fx.Int32(1):
                buffer_store(phase + arith.constant(1, type=T.i64), rs_flag, 0)
                comm_ops.store_i32_global_agent_release(addr_count, fx.Int32(0))

        # ---- the cross-device barrier (the sync kernel's protocol) ----
        if bid == 0:
            if tid < npes:
                xdb_remote = fx.Int64(window.lsa_ptr(tid, off_xdb)) + fx.Int64(rank) * fx.Int64(8)
                comm_ops.store_i64_global_system(xdb_remote, phase)
        if tid < npes:
            xdb_peer_slot = fx.Int64(window.lsa_ptr(my_lsa_rank, off_xdb)) + fx.Int64(tid) * fx.Int64(8)
            comm_ops.spin_until_ge_i64(xdb_peer_slot, phase, max_iters=max_polls)
        workgroup_barrier()

        # ---- reduce + routed scale + shared add, 16 bytes a lane, grid-strided ----
        # comb_inp is read at system scope (the peers' fabric writes, no stale line), the addend / output plainly.
        total = n_tok * fx.Int32(packs_per_tok)
        stride = n_blocks * fx.Int32(BLOCK)
        g = bid * fx.Int32(BLOCK) + tid
        while g < total:
            t = g // fx.Int32(packs_per_tok)
            p = g - t * fx.Int32(packs_per_tok)
            acc_lo = [fx.Float32(0.0) for _ in range_constexpr(4)]
            acc_hi = [fx.Float32(0.0) for _ in range_constexpr(4)]
            for k in range_constexpr(topk):
                off_w = (t * fx.Int32(topk) + fx.Int32(k)) * fx.Int32(slot_stride // 4) + p * fx.Int32(PACK // 4)
                v = Vec(buffer_load(rs_comb, off_w, vec_width=4, dtype=T.i32, cache_modifier=SCOPE_SYS))
                for c in range_constexpr(4):
                    w = fx.Int32(v[c])
                    acc_lo[c] = acc_lo[c] + _bf_lo(w)
                    acc_hi[c] = acc_hi[c] + _bf_hi(w)
            off_o = (t * fx.Int32(packs_per_tok) + p) * fx.Int32(PACK // 4)
            av = Vec(buffer_load(rs_add, off_o, vec_width=4, dtype=T.i32))
            words = []
            for c in range_constexpr(4):
                o = _f2bf2(acc_lo[c], acc_hi[c])
                if const_expr(has_scale):
                    o = _f2bf2(_bf_lo(o) * f32_scale, _bf_hi(o) * f32_scale)
                a = fx.Int32(av[c])
                o = _f2bf2(_bf_lo(o) + _bf_lo(a), _bf_hi(o) + _bf_hi(a))
                words.append(o)
            data = Vec.from_elements(words, fx.Int32)
            buffer_store(data.ir_value(), rs_out, off_o)
            g = g + stride

    @flyc.jit
    def run(
        arena: fx.Int64,
        addr_flag: fx.Int64,
        addr_count: fx.Int64,
        addr_comb: fx.Int64,
        addr_out: fx.Int64,
        addr_add: fx.Int64,
        n_tok: fx.Int32,
        n_blocks: fx.Int32,
        my_lsa_rank: fx.Int32,
        f32_scale: fx.Float32,
        stream=fx.Stream(None),  # noqa: B008
    ):
        ep_combine_tail(
            arena, addr_flag, addr_count, addr_comb, addr_out, addr_add, n_tok, n_blocks, my_lsa_rank, f32_scale
        ).launch(
            grid=(n_blocks, 1, 1),
            block=[BLOCK, 1, 1],
            stream=stream,
        )

    return run
