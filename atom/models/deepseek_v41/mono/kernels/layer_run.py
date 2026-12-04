# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A run of consecutive ordinary layers in one launch (the run kernel):
``layer.py``'s kernel body inside a runtime loop over the run (``nlay``
iterations, one copy of the code), iteration i with layer i's arguments, read
at use from the run's table (``ltab``: ``RUN_ARGS`` int64 a layer in
``layer.ABI`` order; an Int32 argument the low word) by scalar buffer loads --
invariant, so LLVM schedules and rematerializes them as kernel arguments. The
launch-invariant tail (scratch, numa_word, sym, peers, rank) is the kernel's
own. A CTA barrier hands the LDS union to the next iteration. What a launch
boundary handed layer i + 1 is handed over in the launch:

    PND    every iteration's reduce puts this rank's MoE output columns
           (``out``) as tagged bf16 pairs at its MoE tag too; the next
           iteration's seam A slices poll their (row, column pair) of it
           at the fold, past their other loads (rows, gates, norm and mix
           weights). The run's first iteration takes pend from memory
           (``k1_pend``, the previous launch's ``ffn_out``) by a select: no
           branch. One region for every iteration: iteration i + 1's reduce
           comes after all of its slices consumed iteration i's pairs
    res / gates   one uncached set for every hand-off inside the run
           (``runner``'s ``res_pair`` / ``gates_pair``); the run's first layer
           reads ``res_ffn`` / ``gates_ffn``, its last writes them (cached,
           for the next launch)

The code is warmed once, at the launch's entry. Every other stage waits on its
own hand-offs as in a launch (tags apart by layer); K1's and K2b's regions are
disjoint, so nothing an iteration writes early is still read by the one before
it. Hand-off rows an iteration rereads (the residual and gates, the window rows
in ``kvrow``) are loaded at device scope (``hand_cm``): a CU's resident line of
an earlier iteration is never returned.
"""

import contextlib
import inspect
from dataclasses import dataclass

import flydsl.compiler as flyc
import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm, scf
from flydsl.expr import const_expr, gpu, range_constexpr
from flydsl.expr.meta import capture_user_location
from flydsl.expr.typing import Int32, Int64, T

from atom.models.deepseek_v41.mono.kernels import attn_post as k2a
from atom.models.deepseek_v41.mono.kernels import attn_pre as k1
from atom.models.deepseek_v41.mono.kernels import layer as kl
from atom.models.deepseek_v41.mono.kernels import moe as k2b
from atom.models.deepseek_v41.mono.kernels.attn_post import (
    attn_post_args,
    attn_post_context,
    attn_post_smem,
    run_attn_post,
    run_gates,
)
from atom.models.deepseek_v41.mono.kernels.attn_pre import (
    attn_pre_args,
    attn_pre_context,
    attn_pre_smem,
    lds_union,
    run_attn_pre,
    shard_seam,
)
from atom.models.deepseek_v41.mono.kernels.debug import mailbox
from atom.models.deepseek_v41.mono.kernels.dims import HIDDEN, Dims
from atom.models.deepseek_v41.mono.kernels.layer_post import (
    attention_normed,
    bind_collapse_out,
    bind_pad_row,
    group_views,
    half_layouts,
    moe_handoff,
    seam_dot_norm,
)
from atom.models.deepseek_v41.mono.kernels.moe import (
    RED_COLS,
    RED_TASKS,
    moe_args,
    moe_context,
    moe_smem,
    run_moe,
)
from atom.models.deepseek_v41.mono.kernels.moe_shape import route_shape
from atom.models.deepseek_v41.mono.kernels.peer_layout import (
    MOE_TAG0,
    POST_TAG0,
    peer_layout,
    step_epoch,
)
from atom.models.deepseek_v41.mono.sources import SOURCES
from atom.mono.device.ops import (
    CM_DEV,
    bf_hi,
    bf_lo,
    kernel_symbol,
    launcher,
    own_kernarg_s32,
    own_kernarg_s64,
    pin_v,
    rsrc,
    traced,
    uniform,
)
from atom.mono.device.sync import sreg
from atom.mono.plan.build_key import key_tuple
from atom.mono.plan.execution import BLOCKS, THREADS, WAVES, first_task
from atom.mono.plan.layout import pair_layout
from atom.mono.runtime.abi import KernelAbi
from atom.mono.runtime.kernels import builds
from atom.mono.runtime.kernels import launcher as built_launcher

_CURRENT_STREAM = fx.Stream(None)
ABI = KernelAbi(("ltab", "nlay", "scratch", "numa_word", "sym", "peers", "rank"))
# a reduce task's columns are a slice task's: PND's pairs are the slices'
assert RED_COLS == k1.COLS and RED_TASKS * RED_COLS == HIDDEN
# a layer's table row: every ``layer.ABI`` argument, int64 each
RUN_ARG_NAMES = kl.ABI.names
RUN_ARGS = len(RUN_ARG_NAMES)
# the table slot of a layer's id (the previous iteration's: PND's MoE tag)
K_LAYER = RUN_ARG_NAMES.index("layer")
# the table slots of a layer's wqkv_a weights and scales (RQW: the next's)
K_WQKV = RUN_ARG_NAMES.index("k1_wqkv")
K_WQKV_S = RUN_ARG_NAMES.index("k1_wqkv_s")
# the launch's own arguments, not the table's
_TAIL = ("scratch", "numa_word", "sym", "peers", "rank", "tl")

# widths the run kernel is built for: up to two 6-row verify steps. Past 12
# rows runnable() has no seam to take: slice_x8 is capped at 12 rows
# (``attn_pre.SLICE_X8_MAX_TOKENS``; its wider builds spill)
RUN_MAX_TOKENS = 12


@dataclass(frozen=True)
class RunBuild:
    layer: kl.LayerBuild


def runnable(key: kl.LayerBuild) -> bool:
    """An ordinary layer build the run kernel takes: TP8, sharded, slice_x8,
    folding; no indexer, compressor, Engram projection, aux tap, embedding,
    token parallel, timeline, DP attention, MegaMoE, rowgroup units or
    collapse."""
    pre, post = key.pre, key.post
    return (
        pre.tp == 8 and pre.shard and pre.slice_x8 and pre.fold
        and not pre.feeds_index and not pre.aux and pre.tap_plane < 0
        and not pre.embed_in and not pre.tok_par and not pre.timeline
        and pre.tokens <= RUN_MAX_TOKENS
        and not key.compress_ratio and not key.engram_host
        and post.index_bound_max == 0
        and post.dp_ranks == 1 and not post.experts_mega
        and not post.attn_mla_rowgroup and not post.collapse_out
    )  # fmt: skip


def pnd_pairs(key: kl.LayerBuild) -> int:
    """PND's pairs: this rank's columns of every row, two a pair."""
    return key.pre.tokens * (HIDDEN // key.pre.tp) // 2


def run_scratch_layouts(rkey: RunBuild) -> tuple[dict, dict]:
    """``layer.scratch_layouts`` and PND past them."""
    pre, post = kl.scratch_layouts(rkey.layer)
    end = max(o + n for layout in (pre, post) for o, n in layout.values())
    pre = dict(pre)
    pre.update(pair_layout([("pnd", pnd_pairs(rkey.layer))], start=end))
    return pre, post


def run_scratch_bytes(rkey: RunBuild) -> int:
    return max(
        o + n for layout in run_scratch_layouts(rkey) for o, n in layout.values()
    )


def int32_args(key: kl.LayerBuild) -> frozenset:
    """The layer kernel's Int32 arguments (a table word read as one dword),
    from its launcher's signature."""
    fn = built_launcher(key)
    py = getattr(fn, "func", None) or fn._func
    params = inspect.signature(py).parameters
    return frozenset(n for n in RUN_ARG_NAMES if params[n].annotation is Int32)


def _rsrc_v4(addr, nbytes):
    """A raw buffer resource over ``nbytes`` at ``addr`` as the <4 x i32> the
    scalar buffer load takes."""
    r = bo.create_buffer_resource_from_addr(addr, num_records_bytes=nbytes)
    i128 = ir.IntegerType.get_signless(128)
    v4 = ir.VectorType.get([4], T.i32)
    return llvm.bitcast(v4, llvm.ptrtoint(i128, r))


def _s_load(rsrc, byte_off, words):
    """``words`` (1 or 2) dwords at ``byte_off`` of ``rsrc`` by
    ``s_buffer_load`` (readnone in IR; an invariant, dereferenceable load in
    MIR: sunk to its use and rematerialized as a kernel argument is)."""
    off = fx.Int32(byte_off).ir_value()
    pol = fx.Int32(0).ir_value()
    if words == 1:
        return fx.Int32(
            llvm.call_intrinsic(
                T.i32, "llvm.amdgcn.s.buffer.load.i32", [rsrc, off, pol], [], []
            )
        )
    v2 = ir.VectorType.get([2], T.i32)
    w = llvm.call_intrinsic(
        v2, "llvm.amdgcn.s.buffer.load.v2i32", [rsrc, off, pol], [], []
    )
    return fx.Int64(llvm.bitcast(T.i64, w))


class LayerTable:
    """Layer ``it``'s row of the run's argument table at ``ltab``."""

    def __init__(self, ltab, it):
        base = fx.Int64(ltab) + fx.Int64(it) * (8 * RUN_ARGS)
        self.r = _rsrc_v4(base, 8 * RUN_ARGS)

    def i64(self, k):
        return _s_load(self.r, 8 * k, 2)

    def i32(self, k):
        return _s_load(self.r, 8 * k, 1)

    def args(self, i32):
        """Every table argument by name (Int32 where the layer kernel's is)."""
        return {
            n: self.i32(k) if n in i32 else self.i64(k)
            for k, n in enumerate(RUN_ARG_NAMES)
            if n not in _TAIL
        }


def _rqw_loads(tid, w, ws, task):
    """(RQW) The 16 rows of q task ``task`` (``attn_pre._fp8_step_load``'s
    row group: 16 x HIDDEN fp8, contiguous) a dword an L2 line, and its scale
    row (``(task // 2)``'s HIDDEN // 32 bytes) whole, every load in flight at
    once, kept by one sink: one wait, after the last issue."""
    lane = tid % 64
    r = rsrc(w + fx.Int64(task) * (16 * HIDDEN), 16 * HIDDEN)
    vals = [
        fx.Int32(bo.buffer_load(r, (lane + 64 * k) * 32, vec_width=1, dtype=T.i32))
        for k in range_constexpr(16 * HIDDEN // (64 * 128))
    ]
    rs = rsrc(ws + fx.Int64(task // 2) * (HIDDEN // 32), HIDDEN // 32)
    vals.append(
        fx.Int32(bo.buffer_load(rs, lane % (HIDDEN // 128), vec_width=1, dtype=T.i32))
    )
    llvm.inline_asm(
        None, [v.ir_value() for v in vals],
        "; rqw l2 " + " ".join(f"${i}" for i in range(len(vals))),
        ",".join(["v"] * len(vals)), has_side_effects=True,
    )  # fmt: skip


@traced
def _rqw_site(tid, on, ltab, nxt, task):
    """(RQW) The reduce CTAs' idle wave 7 where ``on``: the next iteration's
    (table row ``nxt``) q task ``task``'s wqkv_a weights into L2, so its q
    front starts warm (they would issue only past the reduce)."""
    if on & (uniform(tid // 64) == WAVES - 1):
        row = LayerTable(ltab, nxt)
        _rqw_loads(tid, row.i64(K_WQKV), row.i64(K_WQKV_S), task)


def pend_of(mb, pnd, later, tp, rank):
    """(``attn_pre.slice_direct_pair``) A slice thread's two pend values at
    (row t, column col): where ``later`` (an iteration past the run's first),
    this rank's (row, column pair) of the previous iteration's reduce, polled
    from PND; else ``mem`` (from memory, the previous launch's). Both issued,
    one selected: no branch."""
    own = HIDDEN // tp

    def get(t, col, mem):
        pair = t * (own // 2) + (col - rank * own) // 2
        w = mb.poll([(pnd, pair, 1, later)])[0][0]
        return [later.select(bf_lo(w), mem[0]), later.select(bf_hi(w), mem[1])]

    return get


@dataclass(frozen=True)
class _Run:
    """What every iteration's body shares."""

    key: kl.LayerBuild
    layout_1: dict
    layout: dict
    layout_a: dict
    layout_b: dict
    i32: frozenset
    pnd_off: int


def _iter(R: _Run, ltab, it, nlay, tid, bid, lds, tls, tail):
    """Iteration ``it``: layer ``it`` of the run as ``layer.build_layer``'s
    body, its arguments from the table."""
    key = R.key
    pre, post = key.pre, key.post
    s = pre.tokens
    key_a, key_b = post.halves()
    rs = route_shape(key_b)
    peer = peer_layout(post.peer)
    scratch, numa_word, sym, peers, rank = tail
    v = LayerTable(ltab, it).args(R.i32)
    layer = v["layer"]
    # the previous iteration's layer: PND's tag is its MoE's
    prev = LayerTable(ltab, fx.max(it - 1, fx.Int32(0))).i32(K_LAYER)
    later = it > 0
    (bases_a, rank_a, _), (bases, rank_b, _) = group_views(post, peers, sym, rank)
    normed_a = attention_normed(post, rank, v["normed"])
    upto = lambda abi: abi.names[: abi.names.index("scratch")]
    args_1 = attn_pre_args(
        *(v[n] if n == "ibound" else v[f"k1_{n}"] for n in upto(k1.ABI))
    )
    args_1["kvrow"] = v["kvrow"]
    # hand-off rows this launch rereads (the run's residual and gates, the
    # window rows in ``kvrow``) at device scope: a CU's resident line of an
    # earlier iteration is never returned (the default policy can return it
    # stale)
    args_1["hand_cm"] = CM_DEV
    args_a = attn_post_args(
        *(normed_a if n == "normed" else v[n] for n in upto(k2a.ABI))
    )
    args_a["kvrow"] = v["kvrow"]
    args_a["hand_cm"] = CM_DEV
    args_b = moe_args(*(v["normed"] if n == "x" else v[n] for n in upto(k2b.ABI)))
    args_1["numa_word"] = args_a["numa_word"] = args_b["numa_word"] = numa_word
    epoch = step_epoch(sym)
    mb_1 = mailbox(layer, scratch, pre.diag_off, R.layout_1, epoch)
    c1, co1 = attn_pre_context(
        pre, lds, mb_1, R.layout_1, scratch, args_1, rank, sym, peers, fused=True
    )
    # the reduce -> next iteration's seam A hand-off (module docstring)
    pnd = sreg(scratch, R.pnd_off, "pnd")
    mb_p = mailbox(prev + MOE_TAG0, scratch, pre.diag_off, R.layout_1, epoch)
    c1["pend_of"] = co1["pend_of"] = pend_of(mb_p, pnd, later, pre.tp, rank)
    ca = attn_post_context(
        key_a, s, lds,
        mailbox(layer + POST_TAG0, scratch, post.diag_off, R.layout, epoch),
        bases_a, peer, R.layout_a, scratch, args_a, rank_a, sym,
    )  # fmt: skip
    ca["normed_cm"] = CM_DEV
    ca["fused"] = True
    # seam F sharded as seam A (``attn_pre_context`` from ``pre.shard``)
    shard_seam(ca, peer, bases_a, sym, "pmixgf")
    ca["k1_poll"] = mb_1.poll
    for flag in kl.FLAGS:
        ca[flag] = c1[flag]
    cb = moe_context(
        post.moe_tokens, rs, lds["moe"],
        mailbox(layer + MOE_TAG0, scratch, post.diag_off, R.layout, epoch),
        bases, peer, R.layout_b, scratch, args_b, rank_b, sym, key_b.numa,
    )  # fmt: skip
    cb["x_cm"], cb["x_ready"] = CM_DEV, True
    bind_pad_row(cb, args_a["kmeta"])
    # every iteration's reduce puts its columns to PND too
    cb["pnd"] = pnd
    # the MoE output reduce-scattered too: the next seam A folds this
    # rank's columns only
    cb["shard_f"] = pre.shard
    assert key_b.after_seam != pre.tok_par
    bind_collapse_out(post, ca, cb, peer, bases_a)
    after_norm = moe_handoff(post, ca, cb)
    if const_expr(rs.router_reads_seam):
        cb["dot_norm"] = seam_dot_norm(ca)
    # seam A's gates after the attention, off the wo_a CTAs
    # (``seam_a_gates0``): only seam F reads them, and in K1 they would
    # hold up the wq_b tasks on their CTAs
    to_owner = k2a.wob_to_owner(ca)
    rot = k2a.seam_rot(s, ca["d"], to_owner, key_a.score0)
    gates_first = k2a.gates_past_units(0, s)
    gates_at = k2a.seam_a_gates0(s, ca["d"], to_owner, key_a.score0, 0, s)
    run_attn_pre(
        c1, co1, pre, tls, 0, lds["k1_iw"].nbl.ptr, gates=False,
        q_apart=key.q_apart, wqb0=k1.WQB_LAYER0,
    )  # fmt: skip
    # the LDS union is handed over by K2a's first barrier (``run_attn_post``)
    tl1 = len(k1.TL_STAGES)
    seam_a_gates = lambda: k1.run_seam_a_gates(c1, co1, bid, s, gates_at)
    run_attn_post(
        ca, key_a, bid, tls, tl1, after_norm, gates=False,
        before_woa=None if gates_first else seam_a_gates,
        before_units=seam_a_gates if gates_first else None,
    )  # fmt: skip
    # K2b's placements turned with seam F's (``seam_rot``)
    mbid = (bid - rot + BLOCKS) % BLOCKS
    cb["bid"] = mbid
    # (RQW) the next iteration's q weights of this CTA's wqkv task (K1's:
    # one token tile, slice_x8) from the reduce CTAs' idle wave
    q_task = first_task(bid, k1.GATE0)
    cb["reduce_side"] = lambda: _rqw_site(
        tid,
        (it + 1 < nlay) & (q_task < k1.Q_TASKS) & (mbid < k2b.RED_TASKS // pre.tp),
        ltab, fx.min(it + 1, nlay - 1), q_task,
    )  # fmt: skip
    # the FFN gates on the CTAs past the route's (K2b's placement, turned):
    # the ug tasks' first round reaches them only with many experts
    gates0 = (rs.route0 + s + rot) % BLOCKS
    run_moe(
        cb, key_b, mbid, tls, tl1 + len(k2a.TL_STAGES) - 1,
        before_ug=lambda: run_gates(ca, key_a, bid, gates0),
    )  # fmt: skip


# the run's loop: no LICM (a value hoisted out of it is live through the
# whole body -- the lane math LICM moved there took 256 VGPRs and scratch),
# no unrolling
_LOOP_ANNOTATION = (
    "#llvm.loop_annotation<unroll = <disable = true>, licm = <disable = true>>"
)


# thread / CTA ids and the launch-invariant tail through a side-effecting move
# at each iteration's top: nothing derived from them leaves the loop
# (MachineLICM / codegen hoisting past the annotation: 256 VGPRs, scratch).
# Every helper reads the ids as ``fx.thread_idx.x`` / ``fx.block_idx.x``: those
# read the iteration's while its body is traced (``_iter_ids``)
def _volatile(v, wide):
    ty, cls, op = (
        (T.i64, fx.Int64, "s_mov_b64") if wide else (T.i32, fx.Int32, "s_mov_b32")
    )
    return cls(
        llvm.inline_asm(
            ty, [cls(v).ir_value()], f"{op} $0, $1 ; run iter", "=s,s",
            has_side_effects=True,
        )
    )  # fmt: skip


class _IdProxy:
    """``fx.thread_idx`` / ``fx.block_idx`` with the iteration's ``x``."""

    def __init__(self, orig, x):
        self._orig, self.x = orig, x

    def __getattr__(self, name):
        return getattr(self._orig, name)


@contextlib.contextmanager
def _iter_ids(tid, bid):
    saved = fx.thread_idx, fx.block_idx
    fx.thread_idx, fx.block_idx = _IdProxy(saved[0], tid), _IdProxy(saved[1], bid)
    try:
        yield
    finally:
        fx.thread_idx, fx.block_idx = saved


def _loop(R, ltab, nlay, tid, bid, lds, tls, tail):
    """``for it in range(nlay)``: an ``scf.for`` built here (as flydsl's
    ``scf_for_dispatch`` builds one, no carried values) to carry the loop
    annotation, which rides ``scf.for`` -> ``cf`` -> ``llvm.br`` to
    ``!llvm.loop``."""
    loc = capture_user_location()
    zero, one = fx.Int32(0).ir_value(), fx.Int32(1).ir_value()
    for_op = scf.ForOp(zero, fx.Int32(nlay).ir_value(), one, loc=loc)
    for_op.attributes["loop_annotation"] = ir.Attribute.parse(_LOOP_ANNOTATION)
    with ir.InsertionPoint(for_op.body):
        it = fx.Int32(for_op.induction_variable)
        # masked back into their ranges: LLVM's known bits (a non-negative id
        # below THREADS / BLOCKS) keep the lane / task math unsigned shifts and
        # masks, as on the hardware ids
        assert THREADS & (THREADS - 1) == 0 and BLOCKS & (BLOCKS - 1) == 0
        t = pin_v(tid) & (THREADS - 1)
        b = _volatile(bid, False) & (BLOCKS - 1)
        scratch, numa_word, sym, peers, rank = tail
        tail_i = (
            _volatile(scratch, True), _volatile(numa_word, True),
            _volatile(sym, True), _volatile(peers, True), _volatile(rank, False),
        )  # fmt: skip
        with _iter_ids(t, b):
            _iter(R, ltab, it, nlay, t, b, lds, tls, tail_i)
        # the iteration's LDS union handed over to the next
        gpu.barrier()
        scf.YieldOp([], loc=capture_user_location())


@builds(RunBuild, ABI)
def build_layer_run(rkey: RunBuild):
    key = rkey.layer
    assert runnable(key), rkey
    pre, post = key.pre, key.post
    s = pre.tokens
    _, key_b = post.halves()
    rs = route_shape(key_b)
    layout_1, layout = run_scratch_layouts(rkey)
    layout_a, layout_b = half_layouts(post, layout)
    R = _Run(
        key=key, layout_1=layout_1, layout=layout, layout_a=layout_a,
        layout_b=layout_b, i32=int32_args(key), pnd_off=layout_1["pnd"][0],
    )  # fmt: skip
    keyed = key_tuple(rkey, SOURCES)
    members_1 = attn_pre_smem(pre, fused=True)
    members_a = attn_post_smem(
        s, post.index_bound_max, Dims(post.tp), post.kv_fp8, post.attn_mla_rowgroup,
    )  # fmt: skip
    members = dict(members_1)
    members.update(members_a)
    members["moe"] = moe_smem(post.moe_tokens, rs)
    Parts = lds_union("LayerLds", members)

    @fx.struct
    class Stamps:
        # no timeline build: the stages' stamp pointer, never stored to
        tls: fx.Array[fx.Int64, 1, 16]

    name = kernel_symbol("v41_lrun", s=s, kv8=int(post.kv_fp8), sh=int(pre.shard))

    @flyc.kernel(name=name, known_block_size=[THREADS, 1, 1])
    def run_kernel(
        ltab: Int64,
        nlay: Int32,
        scratch: Int64,
        numa_word: Int64,
        sym: Int64,
        peers: Int64,
        rank: Int32,
    ):  # fmt: skip
        tid = fx.thread_idx.x
        bid = fx.block_idx.x
        # the code read into every XCD's L2 once, at the launch's entry
        kl.warm_layer_code(tid, bid)
        alloc = fx.SharedAllocator()
        tls = alloc.allocate(Stamps).peek().tls.ptr
        smem = alloc.allocate(Parts)
        lds = {n: getattr(smem, n).peek() for n in members}
        ltab = own_kernarg_s64(ltab)
        tail = (
            own_kernarg_s64(scratch), own_kernarg_s64(numa_word),
            own_kernarg_s64(sym), own_kernarg_s64(peers), own_kernarg_s32(rank),
        )  # fmt: skip
        _loop(R, ltab, nlay, tid, bid, lds, tls, tail)
        _ = keyed

    @launcher(name)
    def launch(
        ltab: Int64,
        nlay: Int32,
        scratch: Int64,
        numa_word: Int64,
        sym: Int64,
        peers: Int64,
        rank: Int32,
        stream: fx.Stream = _CURRENT_STREAM,
    ):  # fmt: skip
        _ = keyed
        run_kernel(ltab, nlay, scratch, numa_word, sym, peers, rank).launch(
            grid=(BLOCKS,), block=(THREADS,), stream=stream
        )

    ABI.check(run_kernel, launch)
    return launch
