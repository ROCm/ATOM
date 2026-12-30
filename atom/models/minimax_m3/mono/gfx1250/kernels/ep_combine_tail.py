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

``early_push`` (ATOM_M3_EP_TAIL_EARLY_PUSH) reorders the barrier, not its protocol: workgroup 0 pushes the phase to
the peers as soon as its phase read has landed, and the arrival fetch-add moves to wave 1, whose return the poll in
wave 0 no longer waits for. The push signals what the kernel boundary already guarantees (this rank's GEMM2 scatter
is done), so it needs no more ordering than before. The last rank to finish its GEMM2 is the one every peer polls
for: its push no longer waits on a workgroup barrier and an agent atomic round trip.

Every buffer resource carries the allocation's size, so an out-of-range lane reads 0 and its store is dropped.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
import mori.cco.device.flydsl as cco
from aiter.ops.flydsl.kernels import communication_ops_utils as comm_ops
from aiter.ops.flydsl.kernels.buffer_ops import (
    buffer_load,
    buffer_store,
    create_buffer_resource_from_addr,
)
from aiter.ops.flydsl.kernels.gemm_common_gfx1250 import workgroup_barrier
from flydsl._mlir.dialects import llvm as _llvm
from flydsl.expr import arith, const_expr, range_constexpr, rocdl
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from atom.mono.device.ops import traced

BLOCK = 256  # lanes a workgroup
MAX_BLOCKS = (
    512  # grid cap: every workgroup polls the barrier and takes one arrival atomic
)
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


def _rsq(v):
    return fx.Float32(
        _llvm.call_intrinsic(
            T.f32, "llvm.amdgcn.rsq.f32", [fx.Float32(v).ir_value()], [], []
        )
    )


def _lds_barrier():
    rocdl.s_wait_dscnt(0)
    rocdl.s_barrier_signal(-1)
    rocdl.s_barrier_wait(-1)


def _mx_code(amax):
    """E8M0 code of a group whose |max| is ``amax`` (k5: floor 1e-10, ceil pow2 of amax / 448)."""
    a = fx.Float32(amax)
    a = (a < fx.Float32(1e-10)).select(fx.Float32(1e-10), a)
    scaled = a * fx.Int32(0x3B124925).bitcast(fx.Float32)  # fp32(1 / 448)
    bits = scaled.bitcast(fx.Int32)
    code = (bits >> fx.Int32(23)) + ((bits & fx.Int32(0x7FFFFF)) != fx.Int32(0)).select(
        fx.Int32(1), fx.Int32(0)
    )
    e = fx.Int32(254) - code
    e = (e > fx.Int32(0)).select(e, fx.Int32(0))
    return code, (e << fx.Int32(23)).bitcast(fx.Float32)


def _fp8x4(vals, recip):
    """Four fp32 values times ``recip``, clamped to +-448, as packed E4M3 (v_cvt_pk_fp8_f32, nearest even)."""
    c = []
    for v in vals:
        y = v * recip
        y = (y < fx.Float32(-448.0)).select(fx.Float32(-448.0), y)
        y = (y > fx.Float32(448.0)).select(fx.Float32(448.0), y)
        c.append(y)
    pk = fx.rocdl.cvt_pk_fp8_f32(
        T.i32, c[0].ir_value(), c[1].ir_value(), fx.Int32(0).ir_value(), 0
    )
    pk = fx.rocdl.cvt_pk_fp8_f32(T.i32, c[2].ir_value(), c[3].ir_value(), pk, 1)
    return fx.Int32(pk)


def _fabs(v):
    return (fx.Float32(v).bitcast(fx.Int32) & fx.Int32(0x7FFFFFFF)).bitcast(fx.Float32)


def _fmax(a, b):
    return (a < b).select(b, a)


@traced  # its ``if`` over lane / workgroup ids must lower to scf.if as in a kernel body
def _arrive_and_wait(
    *,
    window,
    rs_flag,
    addr_count,
    n_blocks,
    my_lsa_rank,
    tid,
    bid,
    rank,
    npes,
    off_xdb,
    max_polls,
    early_push=False,
):
    """This call's phase (the last workgroup to arrive advances the phase word and re-arms the launch counter),
    then the cross-device barrier: workgroup 0 pushes the phase to every peer, every workgroup waits until each
    peer's slot holds it. The sync kernel's protocol; both launches (plain and with the norm) run exactly this.
    ``early_push``: the same steps, the push first and the arrival in wave 1 (see the module docstring).
    """
    phase = fx.Int64(buffer_load(rs_flag, 0, vec_width=1, dtype=T.i64))
    comm_ops.waitcnt_all()  # every lane's read of the phase has landed before the arrival below
    if const_expr(early_push):
        # The push needs only the phase: no barrier, no arrival before it.
        if bid == 0:  # noqa: SIM102  # FlyDSL traces each `if` as its own scf.if
            if tid < npes:
                xdb_remote = fx.Int64(window.lsa_ptr(tid, off_xdb)) + fx.Int64(
                    rank
                ) * fx.Int64(8)
                comm_ops.store_i64_global_system(xdb_remote, phase)
    workgroup_barrier()
    # The arrival: tid 0 (wave 0) as before, or with early_push lane 0 of wave 1, so the poll in wave 0 below
    # never waits for its return (the wait counters are per wave).
    if tid == int(bool(early_push)) * WAVE:  # no IfExp: the AST rewriter would trace it
        old = fx.Int32(comm_ops.atomic_add_agent(addr_count, fx.Int32(1)))
        if old == n_blocks - fx.Int32(1):
            buffer_store(phase + arith.constant(1, type=T.i64), rs_flag, 0)
            comm_ops.store_i32_global_agent_release(addr_count, fx.Int32(0))

    # ---- the cross-device barrier (the sync kernel's protocol) ----
    if const_expr(not early_push):
        if bid == 0:  # noqa: SIM102  # FlyDSL traces each `if` as its own scf.if
            if tid < npes:
                xdb_remote = fx.Int64(window.lsa_ptr(tid, off_xdb)) + fx.Int64(
                    rank
                ) * fx.Int64(8)
                comm_ops.store_i64_global_system(xdb_remote, phase)
    if tid < npes:
        xdb_peer_slot = fx.Int64(window.lsa_ptr(my_lsa_rank, off_xdb)) + fx.Int64(
            tid
        ) * fx.Int64(8)
        comm_ops.spin_until_ge_i64(xdb_peer_slot, phase, max_iters=max_polls)
    workgroup_barrier()


def _pair_sum(vals):
    """Sum in a pair tree, in list order (traced: plain Python, outside the kernel body's control flow)."""
    while len(vals) > 1:
        vals = [
            vals[i] + vals[i + 1] if i + 1 < len(vals) else vals[i]
            for i in range(0, len(vals), 2)
        ]
    return vals[0]


def _check_geometry(hidden, slot_stride, npes, max_tokens, topk):
    if hidden * 2 % PACK:
        raise ValueError(f"hidden {hidden} is not a multiple of {PACK // 2}")
    if slot_stride % PACK or slot_stride < hidden * 2:
        raise ValueError(
            f"slot stride {slot_stride} B does not hold a {hidden}-wide bf16 row at 16 B alignment"
        )
    if npes > WAVE:
        raise ValueError(f"{npes} peers > one wave of barrier lanes")
    comb_bytes = max_tokens * topk * slot_stride
    out_bytes = max_tokens * hidden * 2
    if comb_bytes >= 1 << 31 or out_bytes >= 1 << 31:
        raise ValueError("comb_inp / output past the 2 GiB buffer-offset range")
    return comb_bytes, out_bytes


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
    early_push: bool = False,
):
    """Build the launch for one MegaMoE geometry; returns a ``flyc.jit`` ``run``.

    ``slot_stride`` is the bf16 combine wire's slot pitch in bytes. ``off_xdb`` is the arena offset of the
    combine's cross-device barrier words. ``max_tokens`` bounds the comb_inp region (``max_tokens * topk``
    slots) and the output (``max_tokens`` rows) for the hardware range checks.
    """
    comb_bytes, out_bytes = _check_geometry(hidden, slot_stride, npes, max_tokens, topk)
    packs_per_tok = hidden * 2 // PACK
    kname = f"ep_combine_tail_r{rank}n{npes}_k{topk}_h{hidden}_s{slot_stride}{'_sc' if has_scale else ''}"
    kname += "_ep" if early_push else ""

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
        rs_comb = create_buffer_resource_from_addr(
            addr_comb, num_records_bytes=comb_bytes
        )
        rs_out = create_buffer_resource_from_addr(addr_out, num_records_bytes=out_bytes)
        rs_add = create_buffer_resource_from_addr(addr_add, num_records_bytes=out_bytes)

        _arrive_and_wait(
            window=window, rs_flag=rs_flag, addr_count=addr_count, n_blocks=n_blocks, my_lsa_rank=my_lsa_rank,
            tid=tid, bid=bid, rank=rank, npes=npes, off_xdb=off_xdb, max_polls=max_polls, early_push=early_push,
        )  # fmt: skip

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
                off_w = (t * fx.Int32(topk) + fx.Int32(k)) * fx.Int32(
                    slot_stride // 4
                ) + p * fx.Int32(PACK // 4)
                v = Vec(
                    buffer_load(
                        rs_comb,
                        off_w,
                        vec_width=4,
                        dtype=T.i32,
                        cache_modifier=SCOPE_SYS,
                    )
                )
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
            arena,
            addr_flag,
            addr_count,
            addr_comb,
            addr_out,
            addr_add,
            n_tok,
            n_blocks,
            my_lsa_rank,
            f32_scale,
        ).launch(
            grid=(n_blocks, 1, 1),
            block=[BLOCK, 1, 1],
            stream=stream,
        )

    return run


def make_ep_combine_tail_norm(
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
    prefetch: bool = False,
):
    """The combine tail with the next decoder layer's input norm in the same launch: after the barrier, a
    workgroup takes whole token rows (grid-strided) and, a lane 16 bytes of the row at a time,

    * forms the combine output exactly as ``make_ep_combine_tail`` does (top-k sum, bf16, ``* scale``, ``+ addend``);
    * adds the residual in fp32 and stores ``residual_out = bf16(out + residual)`` (the residual stream the next
      layer and the DSpark taps read; bit-exact with the unfused norm);
    * sums the squares of the unrounded fp32 sums (lanes in index order, then the wave and workgroup trees),
      ``rstd = v_rsq(sum / hidden + eps)`` and writes the Gemma-normalised row ``(s * rstd) * (w + 1)`` as
      group-32 MXFP8: E4M3 and its E8M0 scale (ceil pow2 of amax / 448, amax floored at 1e-10) of the bf16 row,
      the TP1 norm's ``fused_qk_rmsnorm_group_quant`` arithmetic. Only the order of the square sum differs from
      that kernel's, so a bf16 value of the normalised row, and with it an E4M3 code or a group scale, can differ
      by one step where the reciprocal root rounds differently.

    No ``out`` row is written: the launch serves a combine whose only reader is the next layer's input norm.
    ``barrier`` False builds the same launch without the phase / arrival / cross-device barrier (no peers: the
    op test's single-GPU build); production always builds it with the barrier.

    ``prefetch`` (ATOM_M3_EP_TAIL_PREFETCH): all of a row's reads -- its comb slots, addend and residual -- are
    issued at the row's start, instead of one pack group at a time, where each group's reads wait behind the
    previous group's ``residual_out`` store (three dependent round trips a row). The same values, the same bytes.
    """
    comb_bytes, out_bytes = _check_geometry(hidden, slot_stride, npes, max_tokens, topk)
    if hidden % 32:
        raise ValueError(
            f"hidden {hidden} is not a multiple of the 32-wide MXFP8 group"
        )
    packs_per_tok = hidden * 2 // PACK
    ppl = (packs_per_tok + BLOCK - 1) // BLOCK  # packs a lane
    full = packs_per_tok % BLOCK == 0
    nwaves = BLOCK // WAVE
    q_bytes = max_tokens * hidden
    qs_bytes = max_tokens * (hidden // 32)
    sc_tag = "_sc" if has_scale else ""
    bar_tag = "" if barrier else "_nobar"
    bar_tag += "_ep" if (barrier and early_push) else ""
    bar_tag += "_pf" if prefetch else ""
    kname = f"ep_combine_tail_norm_r{rank}n{npes}_k{topk}_h{hidden}_s{slot_stride}{sc_tag}{bar_tag}"

    @flyc.kernel(name=kname, known_block_size=[BLOCK, 1, 1])
    def ep_combine_tail_norm(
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
        f32_eps: fx.Float32,
    ):
        tid = fx.Int32(fx.thread_idx.x)
        bid = fx.Int32(fx.block_idx.x)
        lane = tid % fx.Int32(WAVE)
        wave = tid // fx.Int32(WAVE)
        rs_comb = create_buffer_resource_from_addr(
            addr_comb, num_records_bytes=comb_bytes
        )
        rs_add = create_buffer_resource_from_addr(addr_add, num_records_bytes=out_bytes)
        rs_res = create_buffer_resource_from_addr(addr_res, num_records_bytes=out_bytes)
        rs_res_out = create_buffer_resource_from_addr(
            addr_res_out, num_records_bytes=out_bytes
        )
        rs_w = create_buffer_resource_from_addr(addr_w, num_records_bytes=hidden * 2)
        rs_q = create_buffer_resource_from_addr(addr_q, num_records_bytes=q_bytes)
        rs_qs = create_buffer_resource_from_addr(addr_qs, num_records_bytes=qs_bytes)
        base_ptr = fx.SharedAllocator(static=True).allocate(nwaves * 4)._ptr
        red = fx.recast_iter(
            fx.PointerType.get(
                elem_ty=fx.Float32.ir_type,
                address_space=fx.AddressSpace.Shared,
                alignment=4,
            ),
            base_ptr,
        )

        if const_expr(barrier):
            rs_flag = create_buffer_resource_from_addr(addr_flag, num_records_bytes=8)
            _arrive_and_wait(
                window=cco.Window(arena), rs_flag=rs_flag, addr_count=addr_count, n_blocks=n_blocks,
                my_lsa_rank=my_lsa_rank, tid=tid, bid=bid, rank=rank, npes=npes, off_xdb=off_xdb,
                max_polls=max_polls, early_push=early_push,
            )  # fmt: skip

        # the lane's packs of a row: p = tid + j * BLOCK; a 32-wide MXFP8 group is 4 consecutive lanes
        packs = [tid + fx.Int32(j * BLOCK) for j in range_constexpr(ppl)]
        live = [
            None if const_expr(full) else (p < fx.Int32(packs_per_tok)) for p in packs
        ]
        # the Gemma weight of the lane's columns, once
        wt = [
            Vec(buffer_load(rs_w, p * fx.Int32(PACK // 4), vec_width=4, dtype=T.i32))
            for p in packs
        ]

        t = bid
        while t < n_tok:
            s = []  # per pack: 8 fp32 values of out + residual
            sq = fx.Float32(0.0)
            if const_expr(prefetch):
                # every read of the row in flight before its first store
                offs_o = [
                    (t * fx.Int32(packs_per_tok) + p) * fx.Int32(PACK // 4)
                    for p in packs
                ]
                pre_add = [
                    Vec(buffer_load(rs_add, o, vec_width=4, dtype=T.i32))
                    for o in offs_o
                ]
                pre_res = [
                    Vec(buffer_load(rs_res, o, vec_width=4, dtype=T.i32))
                    for o in offs_o
                ]
                pre_comb = [
                    [
                        Vec(
                            buffer_load(
                                rs_comb,
                                (t * fx.Int32(topk) + fx.Int32(k))
                                * fx.Int32(slot_stride // 4)
                                + p * fx.Int32(PACK // 4),
                                vec_width=4,
                                dtype=T.i32,
                                cache_modifier=SCOPE_SYS,
                            )
                        )
                        for k in range_constexpr(topk)
                    ]
                    for p in packs
                ]
            for j in range_constexpr(ppl):
                p = packs[j]
                acc_lo = [fx.Float32(0.0) for _ in range_constexpr(4)]
                acc_hi = [fx.Float32(0.0) for _ in range_constexpr(4)]
                for k in range_constexpr(topk):
                    off_w = (t * fx.Int32(topk) + fx.Int32(k)) * fx.Int32(
                        slot_stride // 4
                    ) + p * fx.Int32(PACK // 4)
                    if const_expr(prefetch):
                        v = pre_comb[j][k]
                    else:
                        v = Vec(
                            buffer_load(
                                rs_comb,
                                off_w,
                                vec_width=4,
                                dtype=T.i32,
                                cache_modifier=SCOPE_SYS,
                            )
                        )
                    for c in range_constexpr(4):
                        w_ = fx.Int32(v[c])
                        acc_lo[c] = acc_lo[c] + _bf_lo(w_)
                        acc_hi[c] = acc_hi[c] + _bf_hi(w_)
                off_o = (t * fx.Int32(packs_per_tok) + p) * fx.Int32(PACK // 4)
                if const_expr(prefetch):
                    av, rv = pre_add[j], pre_res[j]
                else:
                    av = Vec(buffer_load(rs_add, off_o, vec_width=4, dtype=T.i32))
                    rv = Vec(buffer_load(rs_res, off_o, vec_width=4, dtype=T.i32))
                sj = []
                ro = []
                for c in range_constexpr(4):
                    o = _f2bf2(acc_lo[c], acc_hi[c])
                    if const_expr(has_scale):
                        o = _f2bf2(_bf_lo(o) * f32_scale, _bf_hi(o) * f32_scale)
                    a = fx.Int32(av[c])
                    o = _f2bf2(_bf_lo(o) + _bf_lo(a), _bf_hi(o) + _bf_hi(a))
                    r = fx.Int32(rv[c])
                    lo = _bf_lo(o) + _bf_lo(r)
                    hi = _bf_hi(o) + _bf_hi(r)
                    if const_expr(not full):
                        lo = live[j].select(lo, fx.Float32(0.0))
                        hi = live[j].select(hi, fx.Float32(0.0))
                    sj += [lo, hi]
                    ro.append(_f2bf2(lo, hi))
                for i in range_constexpr(8):
                    sq = sq + sj[i] * sj[i]
                s.append(sj)
                buffer_store(
                    Vec.from_elements(ro, fx.Int32).ir_value(), rs_res_out, off_o
                )
            for d_ in range_constexpr(5):
                sq = sq + sq.shuffle_xor(fx.Int32(1 << d_), fx.Int32(WAVE))
            if lane == 0:
                fx.ptr_store(sq, red + wave)
            _lds_barrier()
            total = _pair_sum([fx.Float32(red[i]) for i in range_constexpr(nwaves)])
            rstd = _rsq(total / fx.Float32(float(hidden)) + f32_eps)
            _lds_barrier()  # every wave has read the partials before the next row writes them
            for j in range_constexpr(ppl):
                p = packs[j]
                yb = []
                for c in range_constexpr(4):
                    wv = fx.Int32(wt[j][c])
                    y0 = (s[j][2 * c] * rstd) * (_bf_lo(wv) + fx.Float32(1.0))
                    y1 = (s[j][2 * c + 1] * rstd) * (_bf_hi(wv) + fx.Float32(1.0))
                    o = _f2bf2(y0, y1)
                    yb += [_bf_lo(o), _bf_hi(o)]
                amax = _fabs(yb[0])
                for k in range_constexpr(1, 8):
                    amax = _fmax(amax, _fabs(yb[k]))
                amax = _fmax(amax, amax.shuffle_xor(fx.Int32(1), fx.Int32(WAVE)))
                amax = _fmax(amax, amax.shuffle_xor(fx.Int32(2), fx.Int32(WAVE)))
                code, recip = _mx_code(amax)
                q = Vec.from_elements(
                    [_fp8x4(yb[0:4], recip), _fp8x4(yb[4:8], recip)], fx.Int32
                )
                q_off = t * fx.Int32(hidden) + p * fx.Int32(8)  # bytes
                qs_off = t * fx.Int32(hidden // 32) + p // fx.Int32(4)
                mask = (lane % fx.Int32(4)) == fx.Int32(0)
                if const_expr(not full):
                    mask = mask & live[j]
                    buffer_store(
                        q.ir_value(), rs_q, q_off, mask=live[j], offset_is_bytes=True
                    )
                else:
                    buffer_store(q.ir_value(), rs_q, q_off, offset_is_bytes=True)
                buffer_store(
                    code.to(fx.Int8).ir_value(),
                    rs_qs,
                    qs_off,
                    mask=mask,
                    offset_is_bytes=True,
                )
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
        f32_eps: fx.Float32,
        stream=fx.Stream(None),  # noqa: B008
    ):
        ep_combine_tail_norm(
            arena, addr_flag, addr_count, addr_comb, addr_add, addr_res, addr_w, addr_res_out, addr_q, addr_qs,
            n_tok, n_blocks, my_lsa_rank, f32_scale, f32_eps,
        ).launch(grid=(n_blocks, 1, 1), block=[BLOCK, 1, 1], stream=stream)  # fmt: skip

    return run_norm
