# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# ruff: noqa
# fmt: off
"""The whole decode step as one persistent FlyDSL kernel (4-GPU TP, one build per rank and target width).

  target entry   the input ids' embedding -> block state (R = 4 copies, pre (1,0,0,0)) -> layer 0's attention front
  40 target layers  attention body (attention: A, kv, C, [indexer: iq / iw / compressor GEMM, iquant / compressor rows,
                 scorer + top-512 selection], D, E, F + wo_b cluster), TP1 all-reduce -> y1; then the two fronts with one
                 copy of the code (front.front_any: FFN front -> router ids -> routed + shared MoE (moe) -> combine
                 -> TP2 -> y2; attention front of the next layer); the draft context taps on the tap layers
  target tail    head -> 4-rank sampling -> verify (tail); the draft context KV (draft_ctx) inside the sampling
                 exchanges
  draft entry    the draft block's metadata from the verify, block state (anchor embedding / noise rows) -> draft stage
                 0's attention front
  3 draft layers the same layer code traced with the draft shape (TRD rows, 128-expert top-3 router, kmeta_d / kvw_d /
                 rpos_d metadata)
  draft tail     draft head -> Markov block drafts; the step epoch's end

Pointers: kernel args (attention), the device table `fp` (FPTRS, then ATAB, then the per-layer rows LKEYS) and the
step-tail table `tp`. Handoffs are fence-free with device-scope exchange stores. The receive buffers are double-buffered
by step parity (tp_epoch_begin / tp_epoch_end). Every handoff counter, the fixed LDS regions and the layer-table
rows are named in layout.py; the indexer's and the MoE's per-step arithmetic is in index_plan.py / moe_plan.py.
"""
from __future__ import annotations

from typing import NamedTuple


import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir.dialects import llvm
from flydsl.compiler.ast_rewriter import ASTRewriter
from flydsl.expr import gpu, range_constexpr
from flydsl.expr.typing import Int64

from atom.models.deepseek_v41.mono.gfx1250.kernels import device as hx
from atom.models.deepseek_v41.mono.gfx1250.kernels.rows import RECV_HALF_FOR, TPTG
import sys
from atom.models.deepseek_v41.mono.gfx1250.kernels import dims as D
from atom.models.deepseek_v41.mono.gfx1250.kernels import layout as LY
from atom.models.deepseek_v41.mono.gfx1250.kernels import front as FS
from atom.models.deepseek_v41.mono.gfx1250.kernels import moe as MS
from atom.models.deepseek_v41.mono.gfx1250.kernels import tail as ST
from atom.models.deepseek_v41.mono.gfx1250.kernels import attention as AS
from atom.models.deepseek_v41.mono.gfx1250.kernels import index_query as IS
from atom.models.deepseek_v41.mono.gfx1250.kernels import compressor as CS
from atom.models.deepseek_v41.mono.gfx1250.kernels import draft_ctx as CX
from atom.models.deepseek_v41.mono.gfx1250.kernels import index_score as SC
from atom.models.deepseek_v41.mono.gfx1250.kernels import topk as TK
from atom.models.deepseek_v41.mono.gfx1250.kernels import engram as ES
from atom.models.deepseek_v41.mono.gfx1250.kernels.rows import PAYB, MRW
from atom.models.deepseek_v41.mono.gfx1250.kernels.attention import (CL, CTAS, KWOA, NWOA, QL, THREADS, handoff, i64, pf_rows, smem_layout, stage_A,
                         stage_C, stage_D, stage_E, stage_F_cluster, stage_kv, tp_allreduce)

DRAFT_NE, DRAFT_TOPK = D.DRAFT_EXPERTS, D.DRAFT_TOPK
DSPARK_W = D.DSPARK_W          # the DSpark block width: a build's draft requests = its draft rows // 5
TENTRY_ROW = LY.TARGET_ENTRY_ROW       # the layer-table row of the target entry's attention front (tables.StepTables: after 40 + 3 layers and the draft entry)

FRONT_LDS_OFF = LY.FRONT_LDS                # keep the TP payload ([TR][20] f32 at LDS 0) intact
FPTRS = ['R', 'y', 'pre', 'post', 'comb', 'fnh', 'fnl', 'hsc', 'hbs', 'nw', 'gate', 'gbias', 'Rout', 'xn', 'fx8', 'fxs', 'part', 'plog', 'cand', 'cands', 'npre', 'npost', 'ncomb', 'ids', 'wts', 'mout', 'mid8', 'midc', 'afnh', 'afnl', 'ahsc', 'ahbs', 'anw', 'aRout', 'axn', 'anpre', 'anpost', 'ancomb', 'tp2out', 'cyc', 'y1', 'y2', 'shplane', 'kmeta', 'knsel', 'ksel', 'kvw', 'rpos', 'iq', 'iwp', 'iq_out', 'iqs_out', 'iw_out', 'xh', 'cpart', 'ilvl', 'aux8', 'auxs', 'tpep', 'kmeta_d', 'kvw_d', 'rpos_d', 'dR', 'dy', 'dpre', 'dpost', 'dcomb', 'emb', 'noise', 'x8', 'xs', 'ctxtab', 'dgeom', 'tids', 'eng8', 'engs', 'engkv', 'engpart', 'mroute', 'mchist', 'englook']   # the step's pointers, in a device table (kernel arg `fp`):
# as ~30 more kernel args they pushed SGPRs into spills and a 64-bit VGPR spill whose ~45 scratch reloads each waited,
# by the in-order loadcnt, for every outstanding load of the stage they sat in
ATAB = ("x8 xs wqkv wqkv_s qnw kvnw wqb wqb_s kv sel sink rcos rsin woa woa_s wob wob_s qkv_part qkv ss qr8 qrs kvn q "
        "apart aml o8 os_ y8 ys ypart out opart tpout recv0 recv1 recv2 recv3").split()   # attention pointers (after FPTRS in fp)
LKEYS = ("wqkv wqkv_s wqb wqb_s woa woa_s wob wob_s qnw kvnw sink fnh fnl hsc hbs nw gate gbias "
         "afnh afnl ahsc ahbs anw mw13 ms13 mw2 ms2 rcos rsin shplane ksel knsel kring lflags iqw iqws iww cwkv cnw cape cwk cknw cplan wplan ccap wcap cmain crpp cprow cplane ckv cscore cstate btab bstride slots ibat ibound iplane irpp ilog ilw isel irow imain ibmax icand engw engws enggw engemb iscale kwd kws kmd kms gatef").split()   # ksel/knsel: the layer's topk owner's selection; kring: ring start row   # rcos/rsin: this layer's RoPE row table (window or global, by the layer's ratio)   # a*: the attention front at the END of layer Ly = layer Ly+1's weights (host fills)
BLOCK = 2 * THREADS   # (16-wave CTA) the step body's launch: waves 0..7 the step, 8..15 the helpers (target_layer)
WAVES_PER_EU = 4      # the step body's occupancy hint (FlyDSL rocdl.waves_per_eu): caps its VGPRs at 256
RECV_HALF_C1 = 16 * 40960 * 16 + (2 << 20)   # bytes a parity half of a receive buffer at TR <= 16 (TP regions + tail; rows.RECV_HALF_FOR)
STOP_OFF = 2 * RECV_HALF_C1   # (TR <= 16) a receive buffer's STOP word, past the two halves (never zeroed a step; runner: stop_off(rows))
assert ES.LOOK_OFF_C1 >= ST.SOFF2_C1 + 4096 and ES.LOOK_END_C1 == RECV_HALF_C1   # (englook) its words past the tail's


def stop_off(rows=None):
    return 2 * RECV_HALF_FOR()
RKOFF = LY.RKEEP        # LDS: the residual streams kept between the fronts
LCB = LY.LAYER_BYTES             # (+ 128..255: the TP1 / TP2 column-group counters, gpub / gwait)  # bytes of handoff counters a layer (16: the indexer layers' extra phases use 4, 44.., 60)
IDX_LEVELS = 3        # selection-tree capacity (the index capacity buffers.ILW); actual passes depend on the current bound


def _mc_layout(rows):
    """mchist's layout for `rows` row slots: [layers + 4] x ([4 rounds][rows][256] + [rows][8]) i32, then select_ma's histograms
    (topk.MA_SLOTS x [rows][256]), select_mf's (topk.MF_SLOTS x [rows][256]) -- zeroed at the step's entry (up to MC_ZERO) -- then the
    kept slots (the anchors, the bin lists). Returns (ma_off, mf_off, mc_zero, ma_kb, mf_kb, total)."""
    hist = (D.LAYERS + 4) * (4 * rows * 256 * 4 + rows * 8 * 4)
    ma_off = hist
    mf_off = ma_off + TK.MA_SLOTS * (rows * 256 * 4)
    mc_zero = mf_off + TK.MF_SLOTS * (rows * 256 * 4)
    ma_kb = mc_zero
    mf_kb = ma_kb + TK.MA_SLOTS * TK.MA_KEEP
    return ma_off, mf_off, mc_zero, ma_kb, mf_kb, mf_kb + TK.MF_SLOTS * (TK.MF_KLIST + rows * TK.MF_CAP * 8)


MC_BYTES1 = _mc_layout(8)[5]      # the c1 layout (rows <= 8): at the start of mchist, so its addresses are those of c1
MC_BYTES = MC_BYTES1 + _mc_layout(16)[5]   # (buffers.py) mchist's size: c1's layout, then the 16-row layout past it
MCBASE = 0
MA_OFF, MF_OFF, MC_ZERO, MA_KB, MF_KB, _ = _mc_layout(8)


def configure_mc(TR):
    """(c2) The selection's scratch for a TR-row build: the row slots topk.mc_rows(TR); 8 rows use mchist from byte 0 (c1's
    layout, unchanged), wider builds their own layout past it (the kept anchors of the two layouts never alias)."""
    global MCBASE, MA_OFF, MF_OFF, MC_ZERO, MA_KB, MF_KB
    TK.configure(TR)
    rows = TK.mc_rows(TR)
    MCBASE = 0 if rows == 8 else MC_BYTES1
    MA_OFF, MF_OFF, MC_ZERO, MA_KB, MF_KB, _ = _mc_layout(rows)


def mchist(fp):
    """The build's selection scratch base (mchist + its layout's base)."""
    return fptr(fp, "mchist") + i64(MCBASE) if MCBASE else fptr(fp, "mchist")
IPF_KB = 32           # instruction prefetch (KB) before the fronts / the MoE
FPF_SPLIT = True      # (front prefetch layout; the step build does not prefetch the front weights)



def _m24c(v):   # (m24) an i32 constant operand for llvm.amdgcn.s.setreg
    from flydsl.expr import arith as _ar
    from flydsl.expr.typing import T as _T
    return _ar.unwrap(_ar.constant(v, type=_T.i32))

def fptr(fp, name):
    """Pointer `name` from the table (wave-uniform: a scalar load, scalar cache)."""
    return hx.sload64(fp + i64(FPTRS.index(name) * 8))


@ASTRewriter.transform
def tp_epoch_begin(recv, fp, rank, zero=None):
    """(this step's receive bases, its epoch). Step e uses half e & 1 of every rank's receive buffer; this rank zeroes its
    own other half (the next step's) now: a peer writes there only in step e + 1, which it reaches after this rank's step-e
    pushes (issued after these stores drained at the first handoff; in the draft launch, which has no entry handoff since
    dfront, at the last layer's LAYER_END handoff before the draft head / Markov pushes), and every step-e word for this
    rank lands before this rank leaves step e (it polls them all)."""
    ep = hx.gload(fptr(fp, "tpep"), fx.Int32)
    half = i64(ep & 1) * RECV_HALF_FOR()
    other = recv[rank] + i64((ep + 1) & 1) * RECV_HALF_FOR()
    t = hx.opaque_v(fx.thread_idx.x)
    b = hx.opaque_s(fx.block_idx.x)
    zv = fx.Vector.from_elements([fx.Int32(0)] * 4, fx.Int32)
    n16 = RECV_HALF_FOR() // 16
    if zero is None:   # (S3 epz, S1 939c) every handoff tag carries the epoch: each half cleared every 2^20 epochs only
        zero = (ep & fx.Int32((1 << 20) - 1)) <= fx.Int32(1)
    if zero & (t < THREADS):   # (the 16-wave CTA's helpers: none)
        for k in range_constexpr((n16 + CTAS * THREADS - 1) // (CTAS * THREADS)):   # (the last pass clamped: repeated zeros)
            hx.gstore(other + i64(fx.min(b * THREADS + t + k * (CTAS * THREADS), fx.Int32(n16 - 1))) * 16, zv, nt=True)
        hx.wait_storecnt0()
    return [r + half for r in recv], ep


@ASTRewriter.transform
def tp_epoch_end(fp, ep, fin=None):
    """The next step's epoch (CTA 0 thread 0, after the last handoff: every CTA read this step's at its start)."""
    t = hx.opaque_v(fx.thread_idx.x)
    b = hx.opaque_s(fx.block_idx.x)
    if fin is None:
        fin = fx.Int32(1) != fx.Int32(0)
    if (b == 0) & (t == 0) & fin:
        hx.gstore(fptr(fp, "tpep"), ep + 1)


class LazyC(dict):
    """Stage context whose pointer entries are emitted at each access: key -> thunk (a scalar table load, + offset)."""
    def __init__(self, thunks, **kw):
        super().__init__(**kw)
        self._th = dict(thunks)
        for k in thunks:
            dict.__setitem__(self, k, None)

    def __getitem__(self, k):
        if k in self._th:
            return self._th[k]()
        return dict.__getitem__(self, k)

    def get(self, k, d=None):
        return self[k] if k in self else d

    def with_(self, **kw):
        n = LazyC({k: v for k, v in self._th.items() if k not in kw},
                  **{k: dict.__getitem__(self, k) for k in self if k not in self._th and k not in kw})
        n.update(kw)
        return n


def cwith(c, **kw):
    return c.with_(**kw) if isinstance(c, LazyC) else dict(c, **kw)


def entry_front(fp, sm, b, row, ne, topk, last=False):
    """A segment entry's attention front (front CTAs): the block state (dR / dy / dpre / dpost / dcomb) through the
    attention front of layer-table row `row` (its a* weights) -> axn / x8 / xs / the gates; R kept in LDS (first)."""
    nof = fx.Int32(0) != fx.Int32(0)
    tq = hx.opaque_v(fx.thread_idx.x)
    cu = dict(t=tq, b=b, w=tq // 32, l=tq % 32, sm=sm + FRONT_LDS_OFF, rms_eps=D.RMS_EPS, hc_eps=1e-6, norm_eps=D.RMS_EPS,
              R=fptr(fp, "dR"), y=fptr(fp, "dy"), pre=fptr(fp, "dpre"), post=fptr(fp, "dpost"), comb=fptr(fp, "dcomb"),
              fnh=ltab(fp, row, "afnh")(), fnl=ltab(fp, row, "afnl")(), hsc=ltab(fp, row, "ahsc")(),
              hbs=ltab(fp, row, "ahbs")(), nw=ltab(fp, row, "anw")(), gate=ltab(fp, row, "gate")(),
              gbias=ltab(fp, row, "gbias")(), Rout=fptr(fp, "aRout"), xn=fptr(fp, "axn"), x8=fptr(fp, "x8"),
              xs=fptr(fp, "xs"), part=fptr(fp, "part"), plog=fptr(fp, "plog"), cand=fptr(fp, "cand"),
              cands=fptr(fp, "cands"), npre=fptr(fp, "anpre"), npost=fptr(fp, "anpost"), ncomb=fptr(fp, "ancomb"),
              ids=fptr(fp, "ids"), wts=fptr(fp, "wts"), isffn=nof, xs32=fx.Int32(1) != fx.Int32(0), merge=nof,
              rk=sm + RKOFF, first=fx.Int32(1) != fx.Int32(0), last=(fx.Int32(1) != fx.Int32(0)) if last else nof, hdev=True, ne=ne, topk=topk)
    FS.front_any(cu)


@ASTRewriter.transform
def gpub(base, b, t):
    """A TP CTA's y (device-scope stores) is out: count it in its column group b // 16 (16 CTAs a group)."""
    hx.wait_storecnt0()
    hx.bar()
    if t == 0:
        hx.atomic_add(base + i64(b // 16) * 4, 1)




def dent_ap(fp, tep, lend):
    """(pointer, tag) of the draft entry's owner flags (site F_AP): layer slot lend + 1 (NL + NDR + 1), which no layer
    uses (the layers' F_AP writers post slots Ly + 1 <= NL + NDR) -- not slot NL, the target's last layer posts F_AP
    NL for its head input (xh_out) -- so draft stage 0 waits for the entry's owners only."""
    assert lend + 1 < hx.LAYER_SLOTS
    return (fptr(fp, "plog") + i64(V3F0 + F_AP[0]) + i64(((lend + 1) % 2) * 4096),
            hx.epoch32(tep, fx.Int32(lend + 1), F_AP[1]))


def _ctxtab(fp, ndr):   # (plain python) the draft context table when the step has draft layers
    return fptr(fp, "ctxtab") if ndr else None


def ltab(fp, Ly, name):
    """Thunk: per-layer pointer `name` of layer Ly (row Ly of the layer table)."""
    def f():
        return hx.sload64(fp + (i64(len(FPTRS) + len(ATAB)) + i64(Ly) * len(LKEYS) + i64(LKEYS.index(name))) * 8)
    return f


def lsel(fp, Ly, isf, n0, n1):
    """Per-layer pointer n0 (isf) or n1, one scalar load."""
    ix = isf.select(fx.Int32(LKEYS.index(n0)), fx.Int32(LKEYS.index(n1)))
    return hx.sload64(fp + (i64(len(FPTRS) + len(ATAB)) + i64(Ly) * len(LKEYS) + i64(ix)) * 8)


def atab(fp, name, off=None):
    """Thunk: pointer `name` of the attention table (after FPTRS in fp) [+ off]."""
    def f():
        v = hx.sload64(fp + i64((len(FPTRS) + ATAB.index(name)) * 8))
        return v if off is None else v + off
    return f


def iprefetch(kb, kb0=0, nl=31):
    """Instruction prefetch of the next `kb` KB of code (from `kb0` KB on; s_prefetch_inst_pc_rel, 4 KB a request),
    issued before a handoff so the stage after it starts warm (the layer loop is larger than the instruction cache)."""
    for off in range(kb0 * 1024, kb * 1024, 4096):
        llvm.inline_asm(None, [], f"s_prefetch_inst_pc_rel {off}, null, {nl}", "", has_side_effects=True)


# (engentry) lflags of the rows before the Engram layers (kept with 128: the layer's kv / gate conditions unchanged):
# ENG_ENTRY the target entry ran their sharded kv (slot s of engkv: the s-th such row, ENG_ROWS), the row's own kv is off
ENG_ENTRY = 512
ENG_ROWS = (0, 13)
L20_BLK_SLOT, L20_OC_SLOT = D.LAYERS + 1, D.LAYERS + 2   # (l20) mchist slots: the block selection's radix bins, the ordered counts
CODE_END_OFF = 131024   # cyc scratch: the target / draft launches' end PCs (hx.code_end)
L0_MID_KB, L0_MID_ONE_IN = 96, 16   # layer 0's mid-layer L2 code prefetch (target_layer): E4 .. the layer's end (86.5 KB)
CODE_PF_KB = 160   # the target entry's L2 code prefetch: the layer loop's hot code (layout checked: inside .text)


def build(TR, rank, NL=D.LAYERS, ndr=D.DRAFT_LAYERS, trd=None, part="all", sources="", moe_ids="ids", split=False,
          index_fp4=False, kv_fp4=False):
    """The step kernel for TR target rows (TR // 6 requests) and trd draft rows (5 a request); NL target layers (NL < 40
    and ndr 0: a bring-up / shadow build of the first layers only). part: "all" (one launch), or the step as two launches
    on one stream: "target" (entry, target layers, head, sampling, verification) then "draft" (draft context, metadata,
    draft layers, draft head, Markov) -- the host reads the verdict after the first while the second runs.
    sources: the kernel sources' digest (the runner's atom.mono.plan.build_key.source_digest of this directory). Every
    parameter is in `keyed`, which the kernel and the launcher reference: all of them reach FlyDSL's JIT cache key (an edit to a helper
    the cache walk does not reach still rebuilds)."""
    assert part in ("all", "target", "draft")
    configure_mc(TR)   # (c2) the selection scratch's row slots for this build
    assert ES.look_ok(TR), TR   # (englook) the entry's Engram row pushes fit the receive half (every served width)
    keyed = (("TR", TR), ("rank", rank), ("NL", NL), ("ndr", ndr), ("trd", trd), ("part", part), ("sources", sources), ("moe_ids", moe_ids), ("split", split), ("index_fp4", index_fp4), ("kv_fp4", kv_fp4))
    L = smem_layout(TR)
    TPG = TR * 10 // 3
    stx = hx.stx_dev
    SEGS = ([(0, NL, 1)] if part != "draft" else []) + ([(NL, NL + ndr, 4)] if ndr and part != "target" else [])
    NDR = ndr
    TRD = TR if trd is None else trd
    LD = smem_layout(TRD)
    # (hbsw) the helpers' wake word: 16 B past the body's dynamic LDS (the launch's smem: HWOFF + 16)
    HWOFF = -(-max(L["LDS"], ST.head_lds(max(TR, TRD)) if ndr else 0, FRONT_LDS_OFF + max(FS.FRONT_LDS, MS.MOE_LDS), RKOFF + FS.RK_BYTES) // 16) * 16

    @flyc.kernel(known_block_size=[BLOCK, 1, 1])
    def body(recv0: Int64, recv1: Int64, recv2: Int64, recv3: Int64, cnt: Int64, scale: fx.Float32, fp: Int64,
             tp: Int64, lo: fx.Int32, hi: fx.Int32):
        # (16-wave CTA) waves 0..7 run the step as the 8-wave CTA did; the helpers 8..15 join only the layers' routed
        # down (target_layer). Every CTA barrier traced here is the main waves' named barrier (hx.bar, hx.NB16).
        hx.NB16 = True
        wv = hx.nb_enter(HWOFF)
        recv = [recv0, recv1, recv2, recv3]
        recv, tep = tp_epoch_begin(recv, fp, rank, (lo == fx.Int32(0)) if split else None)
        # (failure closure) a poll timing out in this launch stops every rank's later polls; the host fails the run
        stops = [(lambda o_=o_: atab(fp, f"recv{o_}")() + i64(stop_off())) for o_ in range(4)]   # (re-read in the slow path only)
        hx.fail_ctx(stops[rank], stops, tep | fx.Int32(-2147483648))
        for si in range_constexpr(len(SEGS)):   # layer segments, each its own loop and body (kind 1: target, 4: draft)
            seg_lo, seg_hi, seg_kind = SEGS[si]
            DRS = (seg_kind & 4) != 0
            if fx.const_expr(DRS):   # (mdr) MODE[24] = 1 at the draft segment's entry only; the target never sets it
                llvm.call_intrinsic(None, "llvm.amdgcn.s.setreg", [_m24c(1537), _m24c(1)], [], [])   # (m24)
            FIRST_LY = -1
            if fx.const_expr(si == 0 and part != "draft"):
                if (lo == 0) & (wv < 8):   # (split: only the launch that starts the step)
                    # the target entry: SinglePassHCState.from_embeddings (R = 4 copies of the token's embedding, pre = (1, 0, 0, 0),
                    # y = 0, post = 0, comb = I: stage_block_state with W = 1), then layer 0's attention front (its a*: layer-table
                    # row TENTRY_ROW): x8 / xs / the attention gates, R kept in LDS (layer 0's FFN front: first = 0)
                    t = hx.opaque_v(fx.thread_idx.x)
                    b = hx.opaque_s(fx.block_idx.x)
                    sm = hx.lds_base()
                    TCNT = cnt + i64((NL + NDR) * LCB)
                    # the hot code -> every XCD's L2 before layer 0 (its first pass otherwise fetched it from HBM: layer 0
                    # ran ~25 us longer, in its stages' cold code)
                    hx.code_prefetch_all(t, fptr(fp, "cyc") + i64(CODE_END_OFF), CODE_PF_KB)
                    mz = mchist(fp)   # the multi-CTA selection's histograms / position counters: zeroed a step
                    for zz in range_constexpr((MC_ZERO // 16 + 65535) // 65536):
                        u = b * 256 + t + zz * 65536
                        if u < MC_ZERO // 16:
                            hx.gstore(mz + i64(u) * 16, fx.Vector.filled(4, 0, fx.Int32))
                    CX.stage_block_state(dict(t=t, b=b, aid=fptr(fp, "tids"), emb=fptr(fp, "emb"), noise=fptr(fp, "noise"),
                                              R=fptr(fp, "dR"), y=fptr(fp, "dy"), pre=fptr(fp, "dpre"), post=fptr(fp, "dpost"),
                                              comb=fptr(fp, "dcomb")), TR, 1)
                    handoff(TCNT + i64(LY.TARGET_STATE), t, False, wait=lambda: b < FS.FRONT_CTAS)   # (eks) only the front CTAs wait
                    if b < FS.FRONT_CTAS:
                        entry_front(fp, sm, b, TENTRY_ROW, FS.NE, FS.TOPK, last=True)   # (v2) R -> aRout for layer 0's column owners
                    # (engentry) the Engram layers' sharded kv (rows ENG_ROWS with ENG_ENTRY) on the CTAs past the front
                    # ones (idle through it): inputs the rows the entry looks up itself, readers those rows' attention posts
                    if hx.unlikely(((ltab(fp, ENG_ROWS[0], "lflags")() & fx.Int64(ENG_ENTRY)) != fx.Int64(0)) & (b >= FS.FRONT_CTAS)):
                        te = hx.opaque_v(fx.thread_idx.x)
                        def SL(sl):   # slot sl's row (ENG_ROWS[sl]) pointers, receive words and tag
                            Lk = (sl == fx.Int32(1)).select(fx.Int32(ENG_ROWS[1]), fx.Int32(ENG_ROWS[0]))
                            eo = (i64(Lk % 2) * i64(2 * 4 * TPTG()) + i64(ES.eng_eoff(TR))) * i64(16)
                            rv_ = [atab(fp, f"recv{o}")() + i64(tep & 1) * RECV_HALF_FOR() + eo for o in range(4)]
                            # (englook) the rows' pushes: the 4 ranks' look bases in this step's receive half
                            lb = [atab(fp, f"recv{o}")() + i64(tep & 1) * RECV_HALF_FOR() + i64(ES.look_off()) for o in range(4)]
                            return dict(engw=ltab(fp, Lk, "engw")(), engws=ltab(fp, Lk, "engws")(), erecv=rv_,
                                        etag=hx.epoch32(tep, Lk, 3), lrecv=lb, lmine=lb[rank], ltag=hx.epoch32(tep, Lk, 4),
                                        englook=fptr(fp, "englook") + i64(sl * (ES.LW * 8)))
                        ckv = dict(t=te, b=b, w=te // 32, l=te % 32, sm=sm, MT=(TR + 15) // 16, TR=TR, rank=rank, stx=hx.stx_dev,
                                   engkv=fptr(fp, "engkv"), eng8=fptr(fp, "eng8"), engs=fptr(fp, "engs"),
                                   enga_cnt=TCNT + i64(LY.ENG_A))
                        # (englook) the rows' hash + host lookup on the wave tasks past the kv's CTA-tasks
                        ES.stage_englook(ckv, FS.FRONT_CTAS + ES.NSLOT * (ES.ENT // 8),
                                         CTAS - FS.FRONT_CTAS - ES.NSLOT * (ES.ENT // 8), SL)
                        if fx.const_expr(TR <= 16):   # (enga) the rows' A quantized once, on the englook CTAs past their lookups
                            ES.stage_enga(ckv, FS.FRONT_CTAS + ES.NSLOT * (ES.ENT // 8), SL)
                        ES.stage_engkv_ent(ckv, FS.FRONT_CTAS, CTAS - FS.FRONT_CTAS, ES.ED_ENT, SL)
                        hx.wait_storecnt0()
                    handoff(TCNT + i64(LY.TARGET_FRONT), t, False)
            TRx = TRD if DRS else TR
            Lx = LD if DRS else L
            DSUF = "_d" if DRS else ""
            RNE, RTOPK = (DRAFT_NE, DRAFT_TOPK) if DRS else (FS.NE, FS.TOPK)   # the segment's router shape
            if fx.const_expr(DRS):
                if wv < 8:   # (the helpers: the layers' routed downs only)
                    t = hx.opaque_v(fx.thread_idx.x)
                    b = hx.opaque_s(fx.block_idx.x)
                    sm = hx.lds_base()
                    TCNT = cnt + i64((NL + NDR) * LCB)
                    # the draft loop's code -> L2 (its first pass fetched it from HBM: draft layer 0 ran ~12 us slower)
                    hx.code_prefetch(t, b, fptr(fp, "cyc") + i64(CODE_END_OFF + 8), 1024)
                    if fx.const_expr(part == "all"):
                        ST.target(tp, t, b, sm, TCNT, recv, rank, head_d=4, ctx=fptr(fp, "ctxtab"), T=TR, kv_fp4=kv_fp4)
                    # the draft context KV (main_proj .. ring) from the target loop's taps
                    # (the draft context KV runs inside the target sampling's exchanges: ST.target(ctx=...))
                    # the draft entry: the draft block's metadata from this step's verify, then draft stage 0's attention post
                    # in the 160 column owners (as a layer's post for the next layer: FS.ffn_post_owner, the block state built
                    # from the anchors, the a* weights of layer-table row NL + NDR) -> aRout / x1 / x8 / xs / the row square
                    # sums and the owners' LL flags (site F_AP, layer slot NL + NDR + 1: dent_ap); draft stage 0 then runs as
                    # its later layers do (newA: its mix / Sinkhorn in its D window)
                    if b == 0:
                        CX.draft_meta(dict(t=t, verdict=ST.tptr(tp, "verdict"), rpos=fptr(fp, "rpos"), dgeom=fptr(fp, "dgeom"),
                                           kmeta_d=fptr(fp, "kmeta_d"), kvw_d=fptr(fp, "kvw_d"), rpos_d=fptr(fp, "rpos_d")),
                                      TRD // DSPARK_W, DSPARK_W)
                        # (dfront) the draft metadata released on the (step-zeroed) DRAFT_FRONT counter: the draft segment waits
                        # for it alone, not for a device-wide handoff -- L40's readers of the owners' post (aRout / x1 / x8 / xs /
                        # the row square sums) wait for their LL flags (dent_ap), as every later layer's readers do
                        if fx.const_expr(part != "all"):   # (one launch keeps the 256-way handoff below: no extra count)
                            hx.wait_storecnt0()
                            hx.bar()
                            if t == 0:
                                hx.atomic_add(TCNT + i64(LY.DRAFT_FRONT), 1)
                    if b < FS.NOWN:
                        to = hx.opaque_v(fx.thread_idx.x)
                        dfl, dtg = dent_ap(fp, tep, NL + NDR)
                        FS.ffn_post_owner(dict(t=to, b=b, w=to // 32, l=to % 32, sm=sm + FRONT_LDS_OFF, demb=DSPARK_W,
                                               aid=ST.tptr(tp, "anc"), emb=fptr(fp, "emb"), noise=fptr(fp, "noise"),
                                               Rout=fptr(fp, "aRout"), x1g=fptr(fp, "plog") + i64(plog_map(TR).x1a),
                                               part2=fptr(fp, "plog") + i64(plog_map(TR).p2a), pflag=dfl, ptag=dtg,
                                               anw=ltab(fp, NL + NDR, "anw")(), x8a=atab(fp, "x8")(), xsa=atab(fp, "xs")()), TRD)
                    if fx.const_expr(part == "all"):   # (dfront) one launch: the step's ST.target above wrote the ctx KV / verdict
                        handoff(TCNT + i64(LY.DRAFT_FRONT), t, False)   # that L40 reads -- keep the device-wide handoff
                    else:
                        # (mdripD) draft layer 0's code -> I$ while the metadata count waits (MODE[24] is set at the draft
                        # segment's entry)
                        iprefetch(32)
                        hx.wait_storecnt0()   # (dfront) this CTA's stores out (as handoff's release), then the metadata's count only
                        hx.bar()
                        if t == 0:
                            hx.wait_count(TCNT + i64(LY.DRAFT_FRONT), 1, 5)
                        hx.bar()
            for Ly in range((lo if split and not DRS else seg_lo), (hi if split and not DRS else seg_hi)):
                # (fx-v3) every layer, target and draft: the contract-v3 body (layer_v3); the draft segment with its
                # shape (TRD rows, 128 experts top-3, the draft metadata) and its head input dh
                target_layer(dict(S=sys.modules[__name__], fp=fp, cnt=cnt, scale=scale, tep=tep, rank=rank, ifp4=index_fp4, kvfp4=kv_fp4,
                                     TR=TRD if DRS else TR, TRB=TR, NL=NL, L0=seg_lo, LEND=seg_hi, DRS=DRS,
                                     moe_ids="ids" if DRS else moe_ids, dh=ST.tptr(tp, "dh") if DRS else None, HWOFF=HWOFF), Ly)
        if fx.const_expr(part == "target"):   # the step's first launch ends with the head, sampling and verification
            if wv < 8:
                t = hx.opaque_v(fx.thread_idx.x)
                b = hx.opaque_s(fx.block_idx.x)
                sm = hx.lds_base()
                ST.target(tp, t, b, sm, cnt + i64((NL + NDR) * LCB), recv, rank, head_d=4,
                         ctx=_ctxtab(fp, NDR), T=TR, kv_fp4=kv_fp4, codeend=fptr(fp, "cyc") + i64(CODE_END_OFF), done=False,
                         tep=tep)
                if t == 0:   # this CTA's exit stamp (sample.COM_EXIT: the host's poll-timeout check, ``runner.launch``)
                    hx.gstore(ST.tptr(tp, "tcom") + i64((ST.SPF.COM_EXIT + b) * 8), hx.clock())
        if fx.const_expr(NDR > 0 and part != "target"):
            if wv < 8:
                t = hx.opaque_v(fx.thread_idx.x)
                b = hx.opaque_s(fx.block_idx.x)
                sm = hx.lds_base()
                ST.draft(tp, t, b, sm, cnt + i64((NL + NDR) * LCB), recv, rank, head_d=4, tep=tep, TRD=TRD)   # (S3 epz)
        tp_epoch_end(fp, tep, (hi == fx.Int32(NL)) if split else None)
        hx.code_end(hx.opaque_v(fx.thread_idx.x), hx.opaque_s(fx.block_idx.x),
                    fptr(fp, "cyc") + i64(CODE_END_OFF + (8 if part == "draft" else 0)))
        hx.fail_ctx()
        hx.NB16 = False
        _ = keyed

    @flyc.jit
    def launch(recv0: Int64, recv1: Int64, recv2: Int64, recv3: Int64, cnt: Int64, scale: fx.Float32, fp: Int64,
               tp: Int64, lo: fx.Int32, hi: fx.Int32, stream: fx.Stream = fx.Stream(None)):
        """recv0..3: the 4 ranks' receive buffers; cnt: the step's zeroed handoff counters; scale: the
        attention softmax scale; fp: the pointer table (FPTRS, ATAB, layer rows); tp: the step tail's table."""
        _ = keyed
        body(recv0, recv1, recv2, recv3, cnt, scale, fp, tp, lo, hi).launch(
            grid=(CTAS,), block=(BLOCK,), smem=HWOFF + 16, cluster=(CL, 1, 1), stream=stream)

    # (13:00 four-arm A/B, e15) at most 4 waves a SIMD's worth of VGPRs (256) with the routed down's 2 tiles in flight
    # (moe.DNPD): the body's register peak is past the down too (index, UG); either alone was flat or slower
    # (upin, 11-28) LLVM's unroll-threshold pinned to 300 (the value the loopback / measurement trees are tuned with): it is a
    # process-global cl::opt, and in the serving process aiter's gemm_a16w16 FlyDSL kernel sets it to 0 and leaves it explicitly 0
    # after FlyDSL's scoped restore -- the step then came out as other code (e13-02 serving JIT r0 target = the threshold-0 build,
    # 17cde2c04aa6, ~2.7 KB smaller); an explicit 300 here is unaffected by that leftover (CPU check, block F 11-28)
    launch.compile_hints = {**launch.compile_hints, "waves_per_eu": WAVES_PER_EU,
                            "llvm_options": {**launch.compile_hints.get("llvm_options", {}), "unroll-threshold": 300}}
    # (dalu) no s_delay_alu: each costs ~1 ns (~2 cycles) on a one-wave serial chain (block F fixture, dn_row K loop:
    # -13.3 ns / iteration; outputs bit-identical), and the step's critical chain is mostly one-wave serial work
    launch.compile_hints["llvm_options"] = {**launch.compile_hints.get("llvm_options", {}), "amdgpu-enable-delay-alu": False}
    return launch, dict(L, TPG=TPG)


# ==============================================================================================================
# (merged from layer_v3.py)
# (fx-v3) The target layer body, contract v3 (design 6.3 / 6.7), one path, no switches.
# 
# The draft segment keeps the old body (step.py); every target layer (0 .. NL - 1) is this function. The special target
# layers (indexer, compressor, Engram, tap layers, the last layer) are runtime-gated sub-stages of the same chain.
# 
# Chain of one layer Ly (every data edge an LL tile flag unless named a handoff):
#   A      (newA: x8 from the TP2 owners, its K half's 80 apflags; no rstd) wqkv -> q latent / kv latent        [indexer / Engram-next: + ATTN_A]
#   kv, C  on A2 flags -> kv rows / q -> o-ready flags (kvflag, cflag)               [indexer / Engram-next: + KV_C]
#   (idx)  iq / iw / compressor / iquant / scorer / selection (handoffs: indexer layers only)
#   D      attention, on cflag / kvflag -> dflag;   D-idle CTAs: the attention mix partials + Sinkhorn of this layer
#   E4     wo_a on CTAs 192..255 (out tile, full K, head sum in the CTA), weights before the wait on dflag -> eflag
#   F3     wo_b (160 owners x 32 cols, full K), weights before the wait on eflag;  TP3 (TP1) -> y1
#   post   FFN mHC post in the 160 owners -> pflag (x1, R')       mix partials -> MIX_POST / L1 / Sinkhorn (idle CTAs)
#   router 128 CTAs (gate rows before the wait on pflag) -> LL scores;  shared UG (x8 self, on pflag)
#   top-k  every CTA (own copy, LDS);  MoE UG -> down (LL per expert) -> combine (DN_BLK) -> TP3 (TP2) -> y2
#   post   attention mHC post of layer Ly + 1 in the 160 owners -> x8 / xs (bf(x1 anw), no rstd) + apflag (next
#          layer's A; indexer layers: + stage_Apub's normed axn)   [last: xh]
#   end    LAYER_END handoff only after the last layer and the tap layers

# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# ruff: noqa
# fmt: off


# plog regions (bytes from plog)
V3F0 = 917504            # the v3 LL flags: + site offset + (Ly % 2) * 4096
P2A, X1A, P3A = 524288, 786432, 851968   # attention side: mix partials, x1, level-1 sums
P2F, X1F, P3F = 65536, 327680, 458752    # FFN side
# the gaps between the regions (bytes each region may take where c1 has it): attention side P2A..X1A, X1A..P3A, P3A..V3F0; FFN side
P2A_GAP, X1A_GAP, P3A_GAP = X1A - P2A, P3A - X1A, V3F0 - P3A
P2F_GAP, X1F_GAP, P3F_GAP = X1F - P2F, P3F - X1F, P2A - P3F
UGF = 40960              # MoE UG -> down flags
ENGP = 1081344           # Engram gate partials
DNF = 999424             # the MoE's LL flags (UG groups -> down) + the shared act words (moe.SHACT): [parity] x 40 KB
# the v3 flag sites: (plog offset from V3F0, epoch32 site)
F_D, F_E, F_A2, F_C, F_KV, F_P, F_X, F_AP, F_W, F_ENG = ((0, 4), (8192, 5), (16384, 6), (24576, 7), (32768, 8),
                                                         (40960, 9), (49152, 10), (57344, 11), (65536, 12), (73728, 13))
Y2L = 7168               # (seam) LDS past FLO: the owner's y2 [TR][32] bf16, recv_owner -> the owner's attention post
                         # (and y1 [TR][32] bf16, tp3 -> the owner's FFN post: read at the post's start, long before y2;
                         # F3's partials at LDS 8192.. are done, a barrier before tp3)
# (free then: the post's sums end at 6144 + 128; the MoE's LDS of the CTA is dead after its push_row)
# layer counters (bytes from the layer's counter base)
ATT_POST, AMIX_POST, AMIX_L1, ASINK = 440, 444, 448, 452
CRF_OFF = 1177600        # (B) plog: the compressor rows' new-key flags [parity][T] (past the router flags; site 2)


PLOG_C1 = 1179648   # bytes of the c1 plog (buffers.py: G * NE * 4)


class PMap(NamedTuple):
    dstr: int      # bytes a parity of the MoE block (DNF)
    pubf: int      # its stage_Apub flags' offset in the block
    engp: int      # Engram gate partials
    rfl: int       # router flags
    crf: int       # compressor rows' new-key flags
    tkg: int       # the top-k CTA's pick copies [parity][8 copies]
    tkcs: int      # bytes a copy (NP picks x 16 B)
    score_max: int  # end of the router score words [TR][RNE] x 8 B
    p2a: int       # attention side: mix partials, x1, level-1 sums (c1: P2A, X1A, P3A)
    x1a: int
    p3a: int
    p2f: int       # FFN side (c1: P2F, X1F, P3F)
    x1f: int
    p3f: int
    end: int       # plog bytes this TR needs


def plog_map(TR):
    """(c2) The plog regions that depend on the build's rows TR, one formula for every TR (it returns the c1 offsets at TR = 6):
    the per-parity MoE block (DNF: LL flags [0, 16384), the shared act words SHACT [TR][288] x 8 B, the stage_Apub flags at
    pubf = max(36864, past the act words)), the regions after it (ENGP, RFL_OFF, CRF_OFF), which move up by the two parities'
    growth, and the top-k CTA's pick copies (tkg: 8 copies x tkcs B a parity). The copies stay where c1 has them (plog 26624, in
    the free gap below UGF 40960, so a c1 build keeps its addresses) while two parities of them fit that gap; past that they go
    past the (shifted) CRF region, and the gap below UGF becomes the score words' room. TR <= 18 (the MoE flags nuni <= 6 TR
    [18] x 8 B stay in their 16384 B)."""
    assert TR <= D.T_MAX
    pubf = max(36864, -(-(MS.SHACT + TR * 288 * 8) // 4096) * 4096)
    dstr = pubf + 4096
    sh = 2 * (dstr - 40960)
    tkcs = max(640, (-(-(TR * D.TOPK) // 8) * 8) * 16)
    inplace = 16 * tkcs <= 40960 - 26624
    tkg = 26624 if inplace else PLOG_C1 + sh
    end = PLOG_C1 + sh + (0 if inplace else 16 * tkcs)
    mrw = MRW(TR)
    need = dict(p2=FS.NOWN * mrw * 128, x1=TR * D.HID * 2, p3=FS.NL1 * mrw * 128)   # the mix partials / x1 / level-1 sums of a side
    gap = dict(p2a=P2A_GAP, x1a=X1A_GAP, p3a=P3A_GAP, p2f=P2F_GAP, x1f=X1F_GAP, p3f=P3F_GAP)
    base = dict(p2a=P2A, x1a=X1A, p3a=P3A, p2f=P2F, x1f=X1F, p3f=P3F)
    at = {}
    for k in ("p2a", "x1a", "p3a", "p2f", "x1f", "p3f"):   # a region stays where c1 has it while it fits its gap, else it goes past the plog's end
        if need[k[:2]] <= gap[k]:
            at[k] = base[k]
        else:
            at[k] = end
            end += -(-need[k[:2]] // 4096) * 4096
    engp = ENGP + sh   # the Engram gate partials [NOWN][MRW][16] x 4 B: in place while they fit below the router flags, else past the end
    if FS.NOWN * mrw * 64 > FS.RFL_OFF - ENGP:
        engp = end
        end += -(-(FS.NOWN * mrw * 64) // 4096) * 4096
    return PMap(dstr, pubf, engp, FS.RFL_OFF + sh, CRF_OFF + sh, tkg, tkcs, FS.TKP_OFF if inplace else 40960,
                at["p2a"], at["x1a"], at["p3a"], at["p2f"], at["x1f"], at["p3f"], end)


def plog_extra(T):
    """(c2) Bytes the plog grows past its c1 size for a T-row step (buffers.py: allocated once at T_MAX; the widest build 18)."""
    return plog_map(min(T, D.T_MAX)).end - PLOG_C1




@ASTRewriter.transform
def target_layer(E, Ly):
    """One target layer in the 16-wave CTA (hx.NB16): waves 0..7 run it as the 8-wave CTA did (layer_part 0: A .. the UG,
    2: the push .. the layer's end; their CTA barriers named barrier MB); the helpers (waves 8..15) wait in HB through it
    and join its routed down (layer_part 1, dn_row: tiles 4..7 of every pick and of the shared expert), woken by wave 0
    past part 0 (a CTA without a down: they go back to HB at the next layer). (udir) A routed CTA wakes them at its
    UG's entry instead: they run the UG's second round (a CTA of > 2 groups: ug_union_help, part 1) alongside the main
    waves' first, which keeps its code where it was (right past the UG's entry, part 0)."""
    wv = hx.wave_s()
    TR, DRS = E["TR"], E.get("DRS", False)
    UD = E["moe_ids"] == "ids" and MS.udir_ok(TR, TR * (D.DRAFT_TOPK if DRS else FS.TOPK))
    if wv < 8:
        layer_part(E, Ly, 0)
        if fx.const_expr(UD):   # (udir: a routed CTA woke them at its UG's entry, in part 0)
            b = hx.opaque_s(fx.block_idx.x)
            if (wv == 0) & (b >= MS.SC0) & (b < MS.SC0 + MS.NSC):
                hx.nb_wake(E["HWOFF"], Ly - E["L0"] + 1)
        else:
            if wv == 0:
                hx.nb_wake(E["HWOFF"], Ly - E["L0"] + 1)
    else:
        if fx.const_expr(not DRS):   # (hpp2) helper wave 8 of a D CTA, a plain layer: C's flags for D's wave 0 (cold block)
            bh = hx.opaque_s(fx.block_idx.x)
            if hx.unlikely((wv == 8) & (bh < ((TR + AS.smem_layout(TR)["RPC"] - 1) // AS.smem_layout(TR)["RPC"]) * AS.CL)):
                fp, tep = E["fp"], E["tep"]
                if (hx.gload(fp + (i64(len(FPTRS) + len(ATAB)) + i64(Ly) * len(LKEYS) + i64(LKEYS.index("lflags"))) * 8,
                             fx.Int64) & fx.Int64(8)) == fx.Int64(0):
                    lh = hx.opaque_v(fx.thread_idx.x) % 32
                    ctg = hx.epoch32(tep, Ly, F_C[1])
                    # (no clock read on the helper path: block G's hbsw faults with LDS / s_sleep / clock polls on the
                    # helpers) the 256 flags, 8 a lane, peeked together and re-polled, bounded by rounds (~20 s)
                    cb = fptr(fp, "plog") + i64(V3F0 + F_C[0]) + i64(Ly % 2) * 4096
                    ad = [cb + i64(lh + 32 * kk) * 8 for kk in range(D.CTAS // 32)]
                    pg = [hx.peek(a_) for a_ in ad]
                    bad = fx.Int32(0)
                    for kk in range_constexpr(D.CTAS // 32):
                        bad = bad | (pg[kk][1] != ctg).select(fx.Int32(1), fx.Int32(0))
                    hn = fx.Int32(0)
                    while (bad != 0) & (hn < fx.Int32(1 << 25)):
                        hx.s_sleep(1)
                        hn = hn + 1
                        pg = [hx.peek(a_) for a_ in ad]
                        bad = fx.Int32(0)
                        for kk in range_constexpr(D.CTAS // 32):
                            bad = bad | (pg[kk][1] != ctg).select(fx.Int32(1), fx.Int32(0))
                    hx.fence_release("workgroup")
                    if lh == 0:
                        hx.lstore(hx.lds_base() + AS.hpp_word(TR), ctg, scope="workgroup")
        if fx.const_expr(not DRS):   # (kvh) the kv CTAs' helpers: this layer's kv rows before they park
            kv0_ = AS.KV_CTA0
            bk_ = hx.opaque_s(fx.block_idx.x)
            if (bk_ >= kv0_) & ((bk_ - kv0_) * 4 < TR):
                layer_part(E, Ly, 3)
        hx.nb_park(E["HWOFF"], Ly - E["L0"] + 1)
    layer_part(E, Ly, 1)
    if wv < 8:
        layer_part(E, Ly, 2)


@ASTRewriter.transform
def layer_part(E, Ly, part):
    """Part `part` of one target layer (target_layer). E: S (the step module: fptr ltab atab LazyC cwith iprefetch
    FRONT_LDS_OFF LCB RECV_HALF), fp cnt scale tep rank TR NL moe_ids."""
    S = E["S"]
    fp, cnt, tep, rank, TR, NL = E["fp"], E["cnt"], E["tep"], E["rank"], E["TR"], E["NL"]
    PM = plog_map(E.get("TRB", TR))   # (c2) the plog regions of this build's rows (the c1 offsets at TR = 6); the draft segment uses the target's layout
    fptr, ltab, cwith = S.fptr, S.ltab, S.cwith
    moe_ids = E["moe_ids"]
    DRS = E.get("DRS", False)            # (the draft segment: TRD rows, 128 experts top-3, the draft metadata)
    RNE, RTOPK, DSUF = D.EXPERTS, FS.TOPK, ""
    if fx.const_expr(DRS):
        RNE, RTOPK, DSUF = D.DRAFT_EXPERTS, D.DRAFT_TOPK, "_d"
    L0, LEND = E.get("L0", 0), E.get("LEND", NL)   # the segment's layer range (target 0 .. NL, draft NL .. NL + NDR)
    FLO = S.FRONT_LDS_OFF
    IDXL = S.IDX_LEVELS
    t = hx.opaque_v(fx.thread_idx.x)
    b = hx.opaque_s(fx.block_idx.x)
    w = t // 32
    l = t % 32
    sm = hx.lds_base()
    lc = cnt + i64(Ly) * S.LCB
    par = Ly % 2
    Lp = fx.max(Ly - 1, fx.Int32(0))
    XHP = fptr(fp, "xh")           # the segment's head input (target: xh, draft: the draft head's dh)
    if fx.const_expr(DRS):
        XHP = E["dh"]
    newA = Ly >= L0 + 1            # a segment's first layer: x from its entry front
    if fx.const_expr(DRS):   # the draft entry posts as a layer would (dent_ap): every draft layer's x from owners
        newA = fx.Int32(1) != fx.Int32(0)
        Lp = (Ly == fx.Int32(L0)).select(fx.Int32(LEND), Ly - 1)   # (stage 0: the a* weights of the entry row NL + NDR)
    lastL = Ly >= LEND - 1

    def plog(off):
        return fptr(fp, "plog") + i64(off)

    def flag(site, Lf):            # (pointer, tag) of a v3 flag site for layer Lf
        return plog(V3F0 + site[0]) + i64(Lf % 2) * 4096, hx.epoch32(tep, Lf, site[1])

    def lfl(bit):                  # lflags bit test (re-read at each use: not live across the layer)
        return (ltab(fp, Ly, "lflags")() & fx.Int64(bit)) != fx.Int64(0)

    dfl, dtg = flag(F_D, Ly)
    efl, etg = flag(F_E, Ly)
    a2fl, a2tg = flag(F_A2, Ly)
    cfl, ctg = flag(F_C, Ly)
    kvfl, kvtg = flag(F_KV, Ly)
    pfl, ptg = flag(F_P, Ly)
    apfl, aptg = flag(F_AP, Ly)
    if fx.const_expr(DRS):   # (stage 0: the entry owners' flags, dent_ap)
        apfl, aptg = flag(F_AP, (Ly == fx.Int32(L0)).select(fx.Int32(LEND + 1), Ly))
    apnfl, apntg = flag(F_AP, Ly + 1)
    wfl, wtg = flag(F_W, Ly)
    engfl, engtg = flag(F_ENG, Ly)

    def engtp(rv, own=None):       # (engtp) the Engram kv shards' receive words: region par * 2 past tp3's
        eo = i64((par * 2 * 4 * TPTG() + ES.eng_eoff(TR)) * 16)
        d = dict(etag=hx.epoch32(tep, Ly, 3), rank=rank)
        if own is None:
            d["erecv"] = [r_ + eo for r_ in rv]
        else:
            d["erecv"] = rv[own] + eo
        return d
    fpf = dict(pflag=pfl, ptag=ptg)                     # FFN post (owners) -> x8_self / router / shared UG
    v3a = dict(a2flag=a2fl, a2tag=a2tg, cflag=cfl, ctag=ctg, kvflag=kvfl, kvtag=kvtg)
    v3f = dict(dflag=dfl, dtag=dtg, eflag=efl, etag=etg)

    # the attention context: pointers re-read from the tables at each use
    lz = {k: S.atab(fp, k) for k in ("tpout x8 xs kv sel qkv_part qkv qr8 qrs kvn q apart aml o8 y8 ys ypart out "
                                     "opart").split()}
    lz.update(os=S.atab(fp, "os_"), ss=S.atab(fp, "ss", i64(Ly) * (AS.SS_LAYER_F32 * 4)),
              recv=(lambda: [S.atab(fp, f"recv{o}")() + i64(tep & 1) * RECV_HALF_FOR() for o in range(4)]))
    lz.update({k: ltab(fp, Ly, k) for k in "wqkv wqkv_s wqb wqb_s woa woa_s wob wob_s qnw kvnw sink rcos rsin".split()})
    Lx = smem_layout(TR)
    c = S.LazyC(lz, **dict(Lx, t=t, b=b, w=w, l=l, sm=sm, scale=E["scale"], stx=hx.stx_dev, rank=rank, xcpol=0, ifp4=E["ifp4"],
                                kvfp4=E.get("kvfp4", False)))
    c["rpos"] = fptr(fp, "rpos" + DSUF)
    c._th.update(kmeta=lambda: fptr(fp, "kmeta" + DSUF), kvw=lambda: fptr(fp, "kvw" + DSUF),
                 ksel=ltab(fp, Ly, "ksel"), knsel=ltab(fp, Ly, "knsel"))
    for k_ in ("kmeta", "knsel", "ksel", "kvw"):
        dict.__setitem__(c, k_, None)
    c["kring_off"] = fx.Int32(ltab(fp, Ly, "kring")())
    if fx.const_expr(c["kvfp4"]):   # FP4 KV: the layer's window ring planes and its kv owner's main pool planes
        c._th.update(kwd=ltab(fp, Ly, "kwd"), kws=ltab(fp, Ly, "kws"), kmd=ltab(fp, Ly, "kmd"), kms=ltab(fp, Ly, "kms"))
        for k_ in ("kwd", "kws", "kmd", "kms"):
            dict.__setitem__(c, k_, None)
    if fx.const_expr(part == 3):   # (kvh) the kv CTAs' helper waves 8..15: this layer's kv rows (stage_kv's work)
        th_ = hx.opaque_v(fx.thread_idx.x)
        AS.stage_kv_h(cwith(c, t=th_ - 256, **v3a), hx.wave_s() - 8, th_ % 32, E["HWOFF"], Ly - L0 + 1)
        return
    RPC = Lx["RPC"]
    DCT = ((TR + RPC - 1) // RPC) * CL       # the D CTAs (row x key segment)
    if fx.const_expr(part != 0):   # (16-wave CTA) part 1: the routed down, every wave; part 2: its push .. the layer's end
        mfl = plog(DNF) + i64(par) * PM.dstr
        shc, rr_, ss_ = MS.rslot(b)
        cdn = dict(t=t, b=b, w=w, l=l, sm=sm + FLO, rank=rank, recv=c["recv"], row=fx.min(rr_, fx.Int32(TR - 1)), mflag=mfl,
                   mtag=hx.epoch32(tep, Ly, 14), shact=mfl + i64(MS.SHACT), ids_lds=moe_ids == "ids",
                   ids=fptr(fp, moe_ids), ktop=RTOPK, w2=ltab(fp, Ly, "mw2")(), s2=ltab(fp, Ly, "ms2")(),
                   mid8=fptr(fp, "mid8"), midc=fptr(fp, "midc"), NP=TR * RTOPK, topk=RTOPK, h16=1)
        if fx.const_expr(moe_ids == "ids" and MS.udir_ok(TR, TR * RTOPK)):
            cdn = dict(cdn, udir=1, rne=RNE)
        if fx.const_expr(part == 1):
            if fx.const_expr("udir" in cdn):
                if ((b < MS.SC0) | (b >= MS.SC0 + MS.NSC)) & (hx.wave_s() >= 8):   # (udir) the helpers: the UG's second round
                    MS.ug_union_help(dict(cdn, w13=ltab(fp, Ly, "mw13")(), s13=ltab(fp, Ly, "ms13")(), x8=fptr(fp, "fx8"),
                                          xs=fptr(fp, "fxs")), rr_ * MS.NRC + ss_, TR)
            for p_ in range_constexpr(MS.dn_passes(TR)):   # (c2) a CTA's down covers rows rr_, rr_ + 6, ..: pass p_
                rowp = rr_ if p_ == 0 else rr_ + MS.RPG * p_
                if ((b < MS.SC0) | (b >= MS.SC0 + MS.NSC)) & (rowp < TR):
                    MS.dn_row(MS.dn_pass_c(cdn, p_) if p_ == 0 else dict(MS.dn_pass_c(cdn, p_), row=fx.min(rowp, fx.Int32(TR - 1))), ss_)
            return
        for p_ in range_constexpr(MS.dn_passes(TR)):   # (c2) the passes' 128-col partials to the ranks' regions [r][s]
            rowp = rr_ if p_ == 0 else rr_ + MS.RPG * p_
            if ((b < MS.SC0) | (b >= MS.SC0 + MS.NSC)) & (rowp < TR):
                MS.push_row(MS.dn_pass_c(cdn, p_) if p_ == 0 else dict(MS.dn_pass_c(cdn, p_), row=fx.min(rowp, fx.Int32(TR - 1))), ss_, par * 2 + 1, hx.epoch32(tep, Ly, 0))   # (S3 epz)
        # (tpov2) while the peers' rows are in flight: the FFN mix's Sinkhorn count, then the attention post's TP-independent
        # loads (R, pre, post, comb) issued; the post past the poll starts from them (was: all after the sum)
        tq5 = hx.opaque_v(fx.thread_idx.x)
        if b < FS.NOWN:
            if tq5 == 0:
                hx.wait_count(lc + i64(LY.SINK_DONE), 1, 15)
            hx.bar_lds()   # (nsw5) t0's count ends with acquire_se; no storecnt drain here (push_row's puts' acknowledgements)
        pld5 = FS.post_loads(dict(t=tq5, b=b, R=fptr(fp, "Rout"), pre=fptr(fp, "npre"), post=fptr(fp, "npost"),
                                  comb=fptr(fp, "ncomb")), TR)
        if b < FS.NOWN:   # (J) the owner's 32 cols of y2 from the 4 ranks' row partials
            if Ly + 1 < LEND:   # (afpf) TP2 in flight: the next layer's FFN mix weights of this owner's cols -> L2
                pf_rows(ltab(fp, Ly + 1, "fnh")() + i64((b // 2) * 128), D.HID * 2, FS.NMIX * 4, 128, t)
                pf_rows(ltab(fp, Ly + 1, "fnl")() + i64((b // 2) * 128), D.HID * 2, FS.NMIX * 4, 128, t)
            MS.recv_owner(dict(t=t, b=b, rank=rank, recv=c["recv"], ytgt=fptr(fp, "y2"), ylds=sm + FLO + Y2L), par * 2 + 1, hx.epoch32(tep, Ly, 0), TR)   # (S3 epz)
        hx.bar_lds()   # (nsw) LDS only: push_row's puts need no local drain (the next publish drains them)

        # ---- the attention mHC post of layer Ly + 1 in the 160 owners (-> apflag of Ly + 1); the last layer: xh
        if b < FS.NOWN:
            FS.ffn_post_owner(dict(t=tq5, b=b, w=tq5 // 32, l=tq5 % 32, sm=sm + FLO, y=fptr(fp, "y2"), ylds=sm + FLO + Y2L,
                                   R=fptr(fp, "Rout"), Rout=fptr(fp, "aRout"), x1g=plog(PM.x1a),
                                   pre=fptr(fp, "npre"), post=fptr(fp, "npost"), comb=fptr(fp, "ncomb"), pld=pld5,
                                   part2=plog(PM.p2a), cnt=lc + i64(S.LCB + ATT_POST), pflag=apnfl, ptag=apntg,
                                   anw=ltab(fp, Ly, "anw")(), x8a=c["x8"], xsa=c["xs"],
                                   engkv=fptr(fp, "engkv") + (lfl(S.ENG_ENTRY) & (Ly != fx.Int32(S.ENG_ROWS[0]))).select(
                                       fx.Int64(ES.T * ES.EN * 2), fx.Int64(0)), enggw=ltab(fp, Ly, "enggw")(), eng=lfl(128),
                                   engp=plog(PM.engp), engflag=engfl, engtag=engtg, **engtp(c["recv"], rank)), TR)
            if hx.unlikely(lastL & (b < 16)):   # (c1 code size: the last layer only, off the hot path)
                FS.xh_out(dict(t=tq5, b=b, w=tq5 // 32, l=tq5 % 32, sm=sm + FLO, x1g=plog(PM.x1a), part2=plog(PM.p2a),
                               nw=ltab(fp, Ly, "anw")(), norm_eps=D.RMS_EPS, xh=XHP, pflag=apnfl, ptag=apntg), TR)
        # the next layer's stage-A weights (wqkv tile) and norm weight -> L2
        if (b < 224) & (Ly + 1 < LEND):
            pf_rows(ltab(fp, Ly + 1, "wqkv")() + i64((b // 2) * 16) * D.HID + i64((b % 2) * 2560), D.HID, 16, 2560, t)
        if b < D.HID * 2 // 128:
            pf_rows(ltab(fp, Ly, "anw")() + i64(b) * 128, 128, 1, 128, t)

        # ---- end: a device handoff only before the head and around the tap layers
        # (tapd) a device handoff only after the last layer: the draft context taps run in the next layer (part 0)
        if lastL:
            handoff(lc + i64(LY.LAYER_END), t, True)
        return


    # ---- A: x from the TP2 owners (apflag), wqkv -> latents (A2 flags)
    keepA = lfl(8 | 128)   # indexer / Engram-next layers: the KV_C handoff (iq / iw partials -> iquant: index-internal, contract 6.4)
    # (fx-v3) the attention input x8 made once: CTAs 224..255 publish it (global + 32 LL flags), A reads it from global
    pub = dict(pubflag=plog(DNF) + i64(par) * PM.dstr + i64(PM.pubf), pubtag=hx.epoch32(tep, Ly, 15))
    # (seam) stage A's x8 comes from the TP2 owners (un-normalized, ffn_post_owner): the publishers run only on the
    # indexer layers, for the normed axn of iw / the compressor GEMM (their pubflag)
    if fx.const_expr(not DRS):   # (c1 code size) no index publishers in the draft launch (lflags 0)
        if hx.unlikely(newA & lfl(8)):
            AS.stage_Apub(cwith(c, x1a=plog(PM.x1a), part2=plog(PM.p2a), anw=ltab(fp, Lp, "anw")(), apflag=apfl, aptag=aptg,
                                axn=fptr(fp, "axn"), norm_eps=D.RMS_EPS, axn_only=True, **pub))
    stage_A(cwith(c, newA=newA, **pub, **v3a, apflag=apfl, aptag=aptg, attpost=lc + i64(ATT_POST), part2=plog(PM.p2a),
                  x1a=plog(PM.x1a), anw=ltab(fp, Lp, "anw")(), norm_eps=D.RMS_EPS, axn=fptr(fp, "axn")))
    pf_rows(c["wqb"] + i64(b) * (16 * QL), QL, 16, QL, t)
    pf_rows(c["wqb"] + i64(b + CTAS) * (16 * QL), QL, 16, QL, t)
    if fx.const_expr(not DRS):   # (c1 code size) no index chain in the draft launch (lflags 0)
        if hx.unlikely(lfl(8)):   # (index layers) stage_iq's weight tile + its scale row, and the iw CTAs' weights_proj
            # slice -> L2 now, ~8 us before the idx chain reads them (hi's idx.wq_b: its weights in flight before its input)
            pf_rows(ltab(fp, Ly, "iqw")() + i64(b) * (16 * QL), QL, 16, QL, t)
            pf_rows(ltab(fp, Ly, "iqws")() + i64(b // 2) * (QL // 32 * 4), QL // 32 * 4, 1, 256, t)
            if b < IS.IW_SLICES:
                pf_rows(ltab(fp, Ly, "iww")() + i64(b) * (IS.IW_K * 2), D.HID * 2, IS.HEADS, 384, t)
    if fx.const_expr(not DRS):   # (c1 code size) no Engram kv in the draft launch (lflags 0)
        if hx.unlikely(lfl(128)):   # the next layer's Engram kv
            if (ltab(fp, Ly, "lflags")() & fx.Int64(S.ENG_ENTRY)) == fx.Int64(0):
                # (engq-in-CTA) the kv quantizes its A rows from the bf16 embeddings itself: no stage_engq, no ATTN_A handoff
                ES.stage_engkv(cwith(c, engemb=ltab(fp, Ly, "engemb")(), engw=ltab(fp, Ly, "engw")(),
                                     engws=ltab(fp, Ly, "engws")(), engkv=fptr(fp, "engkv"), **engtp(c["recv"])))
            # (engentry) the entry ran this row's kv: slot s of engkv (s: the row's place in ENG_ROWS), read in place by the
            # row's gate (ffn_post_owner's engkv) -- no copy of slot 1 to slot 0 and no KV_C handoff for it

    # ---- kv, C (on A2 flags) -> kvflag / cflag
    preC = AS.stage_C_pre(cwith(c, **v3a))   # (C's weights / RoPE in flight during the kv CTAs' kv rows too)
    if fx.const_expr(DRS):   # (kvh) target: the kv rows run on the kv CTAs' helper waves (layer_part part 3)
        stage_kv(cwith(c, **v3a))
    stage_C(cwith(c, **v3a, preC=preC))

    # ---- indexer layers: iq / iw / compressor GEMM, iquant / compressor rows, scorer + selection
    if fx.const_expr(not DRS):   # (c1 code size) the draft rows' lflags are 0: no index chain / KV_C handoff in the draft launch
        isidx = lfl(8)
        # (c2) the TP payload [TR][20] f32 at LDS 0 is 80 TR B: past 512 B for TR > 6, so the index chain's stages (their LDS from
        # the stage base on: iq / iw / the compressor GEMM / iquant / the compressor rows / the scorer / the selection) start
        # at sm + PAYX; PAYX = 0 (the same IR, cxi is c, smx is sm) for TR <= 6
        PAYX = PAYB(TR) - 512
        cxi = cwith(c, sm=sm + PAYX) if PAYX else c
        smx = (sm + PAYX) if PAYX else sm
        # (cold) the index chain and the Engram stages: unlikely, so block placement moves them past the layer loop's
        # hot path (the plain layers' C runs straight into D instead of jumping over ~8.7K instructions)
        if hx.unlikely(isidx):
            pci = hx.getpc()   # the index chain's entry PC (its code -> L2 from every layer's MoE: see below)
            if (b == 0) & (t == 0):
                hx.gstore(fptr(fp, "cyc") + i64(CODE_END_OFF + 24), pci)
            # (contract 6.4) iq reads A2's q blocks + ss (the 40 q-block flags), iw / the compressor GEMM read axn (the 32
            # publishers' flags; layer 0: the entry front's, before the loop): LL waits, not the ATTN_A handoff
            lfl0 = ltab(fp, Ly, "lflags")()
            if (lfl0 & fx.Int64(2)) != fx.Int64(0):   # (the compressor GEMM's weight tile -> L2 over the flag waits)
                CS.cgemm_prefetch(dict(t=t, b=b, cwkv=ltab(fp, Ly, "cwkv")()), (lfl0 & fx.Int64(4)) != fx.Int64(0))
            ll_w = hx.opaque_v(fx.thread_idx.x) // 32
            ll_l = hx.opaque_v(fx.thread_idx.x) % 32
            hx.wait_flags(a2fl, AS.QL // 32, a2tg, ll_w, ll_l, 8)
            if newA:
                hx.wait_flags(pub["pubflag"], 32, pub["pubtag"], ll_w, ll_l, 9)
            hx.bar()
            ci = cwith(cxi, iqw=ltab(fp, Ly, "iqw")(), iqws=ltab(fp, Ly, "iqws")(), iww=ltab(fp, Ly, "iww")(),
                       iq=fptr(fp, "iq"), iwp=fptr(fp, "iwp"), axn=fptr(fp, "axn"))
            # (P2) a REINDEX layer: waves 6 / 7 (idle through iq / iw) put the scorer's first page batch in LDS now
            if ((ltab(fp, Ly, "lflags")() & fx.Int64(64)) != fx.Int64(0)) & (w >= 6):
                SC.rx_prefill(cwith(cxi, ibound=ltab(fp, Ly, "ibound")(), ibat=ltab(fp, Ly, "ibat")(), icand=ltab(fp, Ly, "icand")(),
                                    btab=ltab(fp, Ly, "btab")(), bstride=fx.Int32(ltab(fp, Ly, "bstride")()),
                                    irpp=fx.Int32(ltab(fp, Ly, "irpp")())))
            IS.stage_iq(ci)
            IS.stage_iw(ci)
            lfl1 = ltab(fp, Ly, "lflags")()
            hascomp = (lfl1 & fx.Int64(2)) != fx.Int64(0)
            r1 = (lfl1 & fx.Int64(4)) != fx.Int64(0)
            if hascomp:
                if fx.const_expr(Lx["MT"] == 1):   # (cgk) c1: the K slice over waves 4..7, the 4 partials summed in K order in LDS
                    CS.stage_cgemm_split(cwith(cxi, cwkv=ltab(fp, Ly, "cwkv")(), axn=fptr(fp, "axn"), cpart=fptr(fp, "cpart")), r1,
                                         hx.epoch32(tep, Ly, 6))
                else:
                    CS.stage_cgemm(cwith(cxi, cwkv=ltab(fp, Ly, "cwkv")(), axn=fptr(fp, "axn"), cpart=fptr(fp, "cpart")), r1)
                if fx.const_expr(Lx["MT"] == 1):   # (c1) the GEMM's wave counts itself (KV_CG): only the compressor rows wait
                    if w == CS.CG_WAVE:
                        hx.wait_storecnt0()
                        if l == 0:
                            hx.atomic_add(lc + i64(LY.KV_CG), 1)
        # (R4) indexer layers: iq / iw / the compressor GEMM's partials are counted (KV_C), waited for only by their readers
        # (the iquant CTAs, the compressor rows' CTAs); the Engram-next layers keep the KV_C handoff for the engkv their A
        # stage writes (stage_engkv) -- except the engentry rows: their kv is the entry's slot s, written before the
        # TARGET_FRONT handoff, read in place, and their A stage writes no engkv
        IQW = IS.iq_waves(Lx["MT"])       # iquant's waves a CTA (6 at c1: waves 6 / 7 prefill the REINDEX scorer's pages)
        NIQC = (TR * IS.HEADS + IQW - 1) // IQW   # the iquant CTAs (a (token, head) row a wave)
        IQ_LCNT = 504                     # (c1 REINDEX) LDS: the CTA's iquant waves done (see below)
        engent = (ltab(fp, Ly, "lflags")() & fx.Int64(S.ENG_ENTRY)) != fx.Int64(0)   # (every engentry row: its kv the entry's)
        if hx.unlikely(keepA & (isidx == (fx.Int32(0) != fx.Int32(0))) & (engent == (fx.Int32(0) != fx.Int32(0)))):
            handoff(lc + i64(LY.KV_C), t, True)
        if hx.unlikely(isidx):
            if fx.const_expr(Lx["MT"] == 1 and not DRS):   # (the draft launch: no index layers -- the CTA count, as before)
                # c1 REINDEX (and, C3, FULL): KV_C counts the waves that wrote iq / iw (wave 0 of every CTA, waves 1 / 2
                # of the iw CTAs: CTAS + 2 x IW_SLICES), each past its own s_wait_storecnt 0 -- no CTA barrier, which waited
                # for waves 6 / 7's rx_prefill (2.0-2.6 us past the stores' drain, ktrace L24); other layers as before
                # (compile-time: c1's one M tile -> stage_iq on wave 0 of all CTAS CTAs, stage_iw on waves 1 / 2 of the IW_SLICES
                # iw CTAs, whatever the context length)
                # (C3) the FULL layers (compressor GEMM) count the same waves: the GEMM (wave CS.CG_WAVE, not an iquant wave)
                # counts KV_CG for the compressor rows alone -- before, every CTA counted KV_C past a CTA barrier behind its
                # GEMM (wave 3, ~10 us at ratio 2, ktrace L2 / L8 / L14), and the iquant CTAs waited for all 256
                KVC_WAVES = CTAS + 2 * IS.IW_SLICES
                if (w == 0) | ((b < IS.IW_SLICES) & ((w == 1) | (w == 2))):
                    hx.wait_storecnt0()   # (this wave's iq / iw stores: device-scope exchange stores, complete before its count)
                    if l == 0:
                        hx.atomic_add(lc + i64(LY.KV_C), 1)
                # c1 REINDEX: no CTA barrier around iquant (it waited for waves 6 / 7's page prefill, ktrace L24). Wave 3 (idle
                # through iq / iw) polls KV_C for the CTA, acquires (the CTA's one acquire, as before its barrier), zeroes the
                # CTA's iquant count (LDS IQ_LCNT) and posts the layer's tag (LDS IQ_LFLAG; both in the scorer's unused first
                # 512 B, past the TP payload); each iquant wave waits for the tag, and past its stores counts itself in LDS:
                # the CTA's last one counts the CTA (IQ_DONE). One device poller and one IQ_DONE atomic a CTA: a KV_C poller a
                # wave (192) starved the iq / iw waves' memory requests (~0.8 s, ktrace L24); 192 IQ_DONE atomics and an
                # acquire a wave were +0.8 / +0.7 us at the scorer (ktrace L24-36). (C3) FULL the same
                if b < NIQC:
                    IQ_LFLAG = 508
                    assert TR * 20 * 4 <= IQ_LCNT + PAYX   # (c2) the counters sit just below sm + PAYB; payload 80 TR B
                    iqtag = hx.epoch32(tep, Ly, 2)
                    if (w == 3) & (l == 0):
                        hx.wait_count(lc + i64(LY.KV_C), fx.Int32(KVC_WAVES), 4)
                        hx.lstore(smx + IQ_LCNT, fx.Int32(0), scope="workgroup")
                        hx.lstore(smx + IQ_LFLAG, iqtag, scope="workgroup")
                    if (w < IQW) & (b * IQW + w < TR * IS.HEADS):
                        if l == 0:
                            hx.wait_lds_tag(smx + IQ_LFLAG, iqtag)
            else:
                hx.wait_storecnt0()
                hx.bar()
                if t == 0:
                    hx.atomic_add(lc + i64(LY.KV_C), 1)
                if b < NIQC:
                    if t == 0:
                        hx.wait_count(lc + i64(LY.KV_C), CTAS, 4)
                    hx.bar()
            IS.stage_iquant(cwith(cxi, iq=fptr(fp, "iq"), iwp=fptr(fp, "iwp"), iq_out=fptr(fp, "iq_out"),
                                  iqs_out=fptr(fp, "iqs_out"), iw_out=fptr(fp, "iw_out")))
            if fx.const_expr(Lx["MT"] == 1 and not DRS):   # (c1) the CTA's last iquant wave counts the CTA
                if (w < IQW) & (b * IQW + w < TR * IS.HEADS):
                    hx.wait_storecnt0()
                    if l == 0:
                        if hx.latomic_add_i32_rtn(smx + IQ_LCNT, 1) == fx.min(fx.Int32(IQW), fx.Int32(TR * IS.HEADS) - b * IQW) - 1:
                            hx.atomic_add(lc + i64(LY.IQ_DONE), 1)
            else:
                if b < NIQC:   # (R4) this CTA's query rows out: counted (IQ_DONE)
                    hx.wait_storecnt0()
                    hx.bar()
                    if t == 0:
                        hx.atomic_add(lc + i64(LY.IQ_DONE), 1)
            lfl2 = ltab(fp, Ly, "lflags")()
            # (B) a c1 compressor layer whose scorer takes the grouped path: the INDEX_QUANT handoff right after iquant (the
            # query), not after the compressor rows; the rows' CTAs (stage_crow) skip the scorer and flag their new keys
            # (CRF_OFF), which only the score tasks covering the context's last columns wait for (SC.stage_score_grouped)
            early = fx.Int32(0) != fx.Int32(0)
            if fx.const_expr(TR <= D.ROWS_PER_REQ):   # (grouped scoring: one request's rows share the key tiles; per-request tasks for more requests: not yet)
                lge = hx.opaque_v(fx.thread_idx.x) % 32
                bme = TK.wave_max((lge < TR).select(hx.gload(ltab(fp, Ly, "ibound")() + i64(fx.min(lge, fx.Int32(TR - 1))) * 4, fx.Int32), fx.Int32(0)))
                early = (((lfl2 & fx.Int64(2)) != fx.Int64(0)) & ((lfl2 & fx.Int64(64)) == fx.Int64(0))
                         & (ltab(fp, Ly, "ibat")() != fx.Int64(0)) & (bme > fx.Int32(SC.GROUPED_MIN_BOUND)))
            crf = plog(PM.crf) + i64(par) * 512
            crtag = hx.epoch32(tep, Ly, 2)
            # (R4) the scorer waits for the iquant CTAs alone (IQ_DONE) when no compressor row of this step is on its way to
            # it: the grouped path (`early`, its last-column tasks wait for the rows' flags) or no compressor; else the
            # INDEX_QUANT handoff after the compressor rows, as before
            iqonly = early | ((lfl2 & fx.Int64(2)) == fx.Int64(0))
            if (lfl2 & fx.Int64(2)) != fx.Int64(0):
                r1b = (lfl2 & fx.Int64(4)) != fx.Int64(0)
                cc = cwith(cxi, cpart=fptr(fp, "cpart"), cnw=ltab(fp, Ly, "cnw")(), cape=ltab(fp, Ly, "cape")(),
                           cwk=ltab(fp, Ly, "cwk")(), cknw=ltab(fp, Ly, "cknw")(), cplan=ltab(fp, Ly, "cplan")(),
                           wplan=ltab(fp, Ly, "wplan")(), ccap=fx.Int32(ltab(fp, Ly, "ccap")()), wcap=fx.Int32(ltab(fp, Ly, "wcap")()),
                           cmain=fx.Int32(ltab(fp, Ly, "cmain")()), crpp=fx.Int32(ltab(fp, Ly, "crpp")()),
                           cprow=fx.Int32(ltab(fp, Ly, "cprow")()), cplane=ltab(fp, Ly, "cplane")(), cscale=ltab(fp, Ly, "iscale")(), ckv=ltab(fp, Ly, "ckv")(),
                           cscore=ltab(fp, Ly, "cscore")(), cstate=ltab(fp, Ly, "cstate")(), btab=ltab(fp, Ly, "btab")(),
                           bstride=fx.Int32(ltab(fp, Ly, "bstride")()), slots=ltab(fp, Ly, "slots")(), crflag=crf, crtag=crtag)
                if b >= CS.CROW0:   # (the compressor rows read the GEMM's partials; the CTAs before CROW0 have no row)
                    CS.crow_wk_prefetch(dict(t=t, b=b, cwk=ltab(fp, Ly, "cwk")(), cplan=ltab(fp, Ly, "cplan")(),
                                             ccap=fx.Int32(ltab(fp, Ly, "ccap")())))   # (wk -> L2 over the wait)
                    # (crpre) the rows' loads that need nothing of the GEMM: in flight over the wait (a 3-deep chain after it)
                    ccp = cwith(cc, crpre=CS.crow_pre(cc, r1b))
                    if t == 0:   # (c1, C3) the GEMM's own count, not the iq / iw waves'
                        hx.wait_count(lc + i64(LY.KV_CG if (Lx["MT"] == 1 and not DRS) else LY.KV_C), CTAS, 4)
                    hx.bar()
                    CS.stage_crow(ccp, r1b)
                    CS.crow_flag(cc)
                    CS.stage_cring(cc, r1b)
            if ltab(fp, Ly, "ibat")() == fx.Int64(0):   # (no scorer: the INDEX_QUANT handoff here; else inside the scorer)
                handoff(lc + i64(LY.INDEX_QUANT), t, True)
            if ltab(fp, Ly, "ibat")() != fx.Int64(0):
                cs_ = cwith(cxi, ibat=ltab(fp, Ly, "ibat")(), ibound=ltab(fp, Ly, "ibound")(), iplane=ltab(fp, Ly, "iplane")(),
                            irpp=fx.Int32(ltab(fp, Ly, "irpp")()), btab=ltab(fp, Ly, "btab")(), bstride=fx.Int32(ltab(fp, Ly, "bstride")()),
                            ilog=ltab(fp, Ly, "ilog")(), ilw=fx.Int32(ltab(fp, Ly, "ilw")()), isel=ltab(fp, Ly, "isel")(),
                            irow=ltab(fp, Ly, "irow")(), cprow=fx.Int32(ltab(fp, Ly, "cprow")()), imain=fx.Int32(ltab(fp, Ly, "imain")()),
                            iq_out=fptr(fp, "iq_out"), iqs_out=fptr(fp, "iqs_out"), iw_out=fptr(fp, "iw_out"),
                            iscale=ltab(fp, Ly, "iscale")(),
                            prewait=lambda: SC.iq_wait(lc + i64(LY.IQ_DONE), lc + i64(LY.INDEX_QUANT), hx.opaque_v(fx.thread_idx.x), iqonly, NIQC),
                            early=early, crflag=crf, crtag=crtag, codeend=fptr(fp, "cyc") + i64(CODE_END_OFF), niq=NIQC)
                lfl3 = ltab(fp, Ly, "lflags")()
                isrx = (lfl3 & fx.Int64(64)) != fx.Int64(0)
                cs_ = cwith(cs_, ibmax=ltab(fp, Ly, "ibmax")(), icand=ltab(fp, Ly, "icand")(), lvl=fptr(fp, "ilvl"),
                            iprod=(lfl3 & fx.Int64(32)) != fx.Int64(0), ts=None, rxpre=isrx)   # (P2: rx_prefill ran on REINDEX)
                if fx.const_expr(TR <= TK.MC_ROWS):   # c1 REINDEX: select_ma's score-independent part before the scorer (the iquant
                    if isrx:                    # CTAs' wait) -> LDS
                        lnp = hx.opaque_v(fx.thread_idx.x) % 32
                        rnp = fx.min(lnp, fx.Int32(TR - 1))
                        nmp = TK.wave_max((lnp < TR).select(TK.rx_context(cs_, rnp, hx.gload(cs_["ibound"] + i64(rnp) * 4, fx.Int32)), fx.Int32(0)))
                        TK.select_ma_prep(cs_, (nmp > fx.Int32(TK.MC_G_MIN_N)).select(fx.Int32(TK.mc_g(TR)), fx.Int32(TK.MC_G_SHORT)),
                                          mchist(fp) + i64(MA_KB) + i64((Ly >> 2) & 3) * TK.MA_KEEP)
                # (segsel) the candidate layer on the grouped scorer: every score task counts its 8192-column segment (the
                # layer's select_mc histogram slot, zeroed a step: layer 20 runs no select_mc), the tree's level-0 tasks wait
                # for their own segments' counts -- no SCORE handoff: a segment's selection starts as its scores land
                grp = fx.Int32(0) != fx.Int32(0)
                nchk = fx.Int32(0)
                # (no reader: the scorer gets no segcnt -- no store wait + barrier + atomic a task on layer 20)
                if fx.const_expr(TR > TK.MC_ROWS):
                    cs_ = cwith(cs_, segcnt=fptr(fp, "mchist") + i64(Ly) * TK.MC_LAYER)
                if fx.const_expr(TR <= D.ROWS_PER_REQ):   # (c1: one request) long FULL contexts score each key tile once for every row
                    lg = hx.opaque_v(fx.thread_idx.x) % 32   # (short contexts keep the per-row tasks: more CTAs in parallel)
                    bmx = TK.wave_max((lg < TR).select(hx.gload(cs_["ibound"] + i64(fx.min(lg, fx.Int32(TR - 1))) * 4, fx.Int32), fx.Int32(0)))
                    grp = (isrx == (fx.Int32(0) != fx.Int32(0))) & (bmx > fx.Int32(SC.GROUPED_MIN_BOUND))
                    nchk = SC.IP.score_tasks(fx.max(bmx, fx.Int32(0)), fx.Int32(SC.CHUNK))
                    if isrx | (bmx <= fx.Int32(SC.GROUPED_MIN_BOUND)):
                        SC.stage_score_any(cs_, isrx)
                    else:
                        SC.stage_score_grouped(cs_)
                else:
                    SC.stage_score_any(cs_, isrx)
                segw = cs_["iprod"] & grp
                if fx.const_expr(TR <= TK.MC_ROWS):   # (the selection tree below: traced, never run)
                    cs_ = cwith(cs_, segcnt=fptr(fp, "mchist") + i64(Ly) * TK.MC_LAYER)
                if fx.const_expr(TR <= TK.MC_ROWS):   # (l20) the ordered multi-CTA selection reads whole rows: SCORE
                    segw = fx.Int32(0) != fx.Int32(0)
                # the selecting CTAs (select_mc: b < TR x MC_G, long FULL rows TR x mc_g_long; layer 20's select_ord: up to
                # TR x (GS + GB); c1 REINDEX select_ma: from CTA MA_X0): the selection's code -> the I-cache over the SCORE wait (it runs cold: once in
                # 4+ layers); select_ma / select_mc / select_ord follow in the cold index section, inside the 24 KB from here
                bpf = b
                if fx.const_expr(TR <= TK.MC_ROWS):
                    bpf = isrx.select((b - fx.Int32(TK.MA_X0) + fx.Int32(TK.MA_CTAS)) % fx.Int32(TK.MA_CTAS), b)
                if (bpf < isrx.select(fx.Int32(TR * TK.mc_g(TR)), fx.Int32(TR * TK.mc_g_long(TR)))) | cs_["iprod"]:
                    iprefetch(24)
                    if fx.const_expr(TR <= TK.MC_ROWS):   # (c1 FULL / layer 20: select_mf ahead, the selection past 24 KB)
                        if isrx == (fx.Int32(0) != fx.Int32(0)):
                            iprefetch(32, 24)
                if segw == (fx.Int32(0) != fx.Int32(0)):
                    handoff(lc + i64(LY.SCORE), t, True)
                # (the selection tree's levels past the first only when a row has more than one level-0 list: every row's
                # input count n <= SEG -> level 0 already writes the final picks; its empty level-1 pass + handoff skipped)
                lnr = hx.opaque_v(fx.thread_idx.x) % 32
                bdr = hx.gload(cs_["ibound"] + i64(fx.min(lnr, fx.Int32(TR - 1))) * 4, fx.Int32)
                nrow = fx.max(bdr, fx.Int32(0))
                if isrx:
                    nrow = TK.rx_context(cs_, fx.min(lnr, fx.Int32(TR - 1)), bdr)
                nmax = TK.wave_max((lnr < TR).select(nrow, fx.Int32(0)))
                sel_levels, blk_levels = TK.selection_levels(cs_, isrx)   # (2, or 3 past 8192 x 16 index rows)
                lsel = (nmax > fx.Int32(TK.SEG)).select(sel_levels, fx.Int32(1))
                npass = isrx.select(lsel, cs_["iprod"].select(sel_levels + blk_levels, lsel))
                # (c1) select_mf, one instance for the FULL rows (gsel CTAs a row) and layer 20's top-512 (GS a row, its
                # select_ord groups): the anchored first round; 0 -> select_mc / select_ord below
                nfl = fx.Int32(0) != fx.Int32(0)
                mfdone = fx.Int32(0)
                # (MC_G CTAs a row once some row's n > MC_G_MIN_N: a radix round's keys over 4x the CTAs -- 83K -68,
                # 30K -45 us a step; short rows keep MC_G_SHORT, where the round's group count over 32 CTAs costs
                # more than their keys -- 2K +56 us with 32 CTAs always)
                gsel = (nmax > fx.Int32(TK.MC_G_MIN_N)).select(fx.Int32(TK.mc_g(TR)), fx.Int32(TK.MC_G_SHORT))
                # (FULL rows past MC_G_LONG_N keys: every CTA in a row group, topk.mc_g_long -- REINDEX keeps MC_G)
                gsel = ((isrx == nfl) & (nmax > fx.Int32(TK.MC_G_LONG_N))).select(fx.Int32(TK.mc_g_long(TR)), gsel)
                if fx.const_expr(TR <= TK.MC_ROWS):
                    GS0 = max(1, min(TK.mc_g(TR), (CTAS * 3 // 4) // TR))
                    if (isrx == nfl) & ((cs_["iprod"] == nfl) | (b < TR * GS0)):
                        mhm = mchist(fp)   # (a slot Ly // 6: FULL 0..2, layer 20 3, see tables)
                        mfdone = TK.select_mf(cwith(cs_, ts=None), mhm + i64(Ly) * TK.MC_LAYER + i64(TK.MC_HIST),
                                              cs_["iprod"].select(fx.Int32(GS0), gsel),
                                              mhm + i64(MF_OFF) + i64(Ly // 6) * TK.MF_LAYER,
                                              mhm + i64(MF_KB) + i64(Ly // 6) * TK.MF_KEEP)
                if fx.const_expr(TR <= TK.MC_ROWS):
                    if cs_["iprod"]:   # (l20) the candidate layer: both selections in one pass, one handoff
                        # (topk.select_ord, by row groups of CTAs: the top-512 of the scores on TR x GS CTAs, the top-2048
                        # blocks of the block maxima (ascending: rx_context's last kept block) on the next TR x GB)
                        GS = max(1, min(TK.mc_g(TR), (CTAS * 3 // 4) // TR))
                        GB = max(1, (CTAS - TR * GS) // TR)
                        mh = mchist(fp)
                        sl = b < TR * GS
                        bl = (b >= TR * GS) & (b < TR * (GS + GB))
                        if sl | bl:
                            bb2 = sl.select(b, b - TR * GS)
                            gg = sl.select(fx.Int32(GS), fx.Int32(GB))
                            r2 = fx.min(bb2 // gg, fx.Int32(TR - 1))
                            g2 = bb2 % gg
                            bd2 = fx.max(hx.gload(cs_["ibound"] + i64(r2) * 4, fx.Int32), fx.Int32(0))
                            q2 = fx.max(hx.gload(cs_["ibat"] + i64(r2) * 4, fx.Int32), fx.Int32(0))
                            if sl:
                                if mfdone == fx.Int32(0):   # (c1: select_mf's fallback, the anchor written)
                                    anc20 = (mh + i64(MF_KB + TK.MF_KANC) + i64(Ly // 6) * TK.MF_KEEP)
                                    TK.select_ord(cwith(cs_, ts=None), mh + i64(Ly) * TK.MC_LAYER,
                                                  mh + i64(Ly) * TK.MC_LAYER + i64(TK.MC_HIST),
                                                  mh + i64(L20_OC_SLOT) * TK.MC_LAYER, r2, g2, GS, bd2, TK.KSEL, cs_["ilog"],
                                                  cs_["ilw"], TK.MODE_SEL, q2, ordered=False, anc=anc20)
                            else:
                                TK.select_ord(cwith(cs_, ts=None), mh + i64(L20_BLK_SLOT) * TK.MC_LAYER,
                                              mh + i64(L20_BLK_SLOT) * TK.MC_LAYER + i64(TK.MC_HIST),
                                              mh + i64(L20_OC_SLOT) * TK.MC_LAYER + i64(TK.OC_BYTES), r2, g2, GB,
                                              (bd2 + 7) // 8, TK.KBLK, cs_["ibmax"], cs_["ilw"] // 8, TK.MODE_BLK, q2)
                        handoff(lc + i64(LY.SELECT0), t, True)
                if fx.const_expr(TR <= TK.MC_ROWS):
                    iprod_tree = fx.Int32(0) != fx.Int32(0)
                else:
                    iprod_tree = cs_["iprod"]
                if iprod_tree:   # the candidate-block layer (its top-512 and top-2048 blocks): the selection tree
                    # The top-512 tree (ilog) and the top-2048 block tree (ibmax) are independent: pass pi runs level pi of
                    # both, the block tasks from the last CTA down and their lists in the second half of lvl (topk.BLK_LVL):
                    # max(sel, blk) passes and handoffs, not sel + blk (133K: 5 -> 3, <= 131072 keys: 4 -> 2)
                    # (one instance of the selection code, a runtime loop over the two trees: code size is the step's cost)
                    boff = TK.blk_lvl_off(cs_)
                    for pi in range(fx.max(sel_levels, blk_levels)):
                        for q in range(hx.opaque_s(fx.Int32(2))):
                            isb = q == fx.Int32(1)
                            nl = isb.select(blk_levels, sel_levels)
                            if pi < nl:
                                TK.stage_select_any(cwith(cs_, ts=None, lvl=cs_["lvl"] + isb.select(boff, i64(0)), rev=isb, segw=segw,
                                                          segn=nchk), pi, nl,
                                                    isb.select(fx.Int32(TK.MODE_BLK), fx.Int32(TK.MODE_SEL)))
                            hx.bar()   # (both share the CTA's LDS task counts)
                        handoff(lc + i64(LY.SELECT0) + i64(pi) * 4, t, True)
                if cs_["iprod"] == (fx.Int32(0) != fx.Int32(0)):   # FULL / REINDEX: every row's top-512 by 8 or 32 CTAs a row (4 radix rounds, a group count each), one handoff
                    mh = mchist(fp)
                    if fx.const_expr(TR <= TK.MC_ROWS):   # c1: REINDEX select_ma, FULL select_mf (anchored); 0 -> select_mc
                        mdone = fx.Int32(0)
                        mfk = mh + i64(MF_KB) + i64(Ly // 6) * TK.MF_KEEP   # (a FULL layer's slot: Ly // 6, see tables)
                        if isrx:
                            mdone = TK.select_ma(cwith(cs_, ts=None), mh + i64(Ly) * TK.MC_LAYER,
                                                 mh + i64(Ly) * TK.MC_LAYER + i64(TK.MC_HIST), gsel,
                                                 mh + i64(MA_OFF) + i64((Ly >> 2) & 3) * TK.MA_LAYER,
                                                 mh + i64(MA_KB) + i64((Ly >> 2) & 3) * TK.MA_KEEP)
                        else:
                            mdone = mfdone
                        if mdone == fx.Int32(0):
                            TK.select_mc(cwith(cs_, ts=None), mh + i64(Ly) * TK.MC_LAYER,
                                         mh + i64(Ly) * TK.MC_LAYER + i64(TK.MC_HIST), isrx, gsel,
                                         anc=isrx.select(mh + i64(MA_KB + TK.MA_KANC) + i64((Ly >> 2) & 3) * TK.MA_KEEP,
                                                         mfk + i64(TK.MF_KANC)),
                                         x0=isrx.select(fx.Int32(TK.MA_X0), fx.Int32(0)))
                    else:
                        TK.select_mc(cwith(cs_, ts=None), mh + i64(Ly) * TK.MC_LAYER,
                                     mh + i64(Ly) * TK.MC_LAYER + i64(TK.MC_HIST), isrx, gsel)
                    handoff(lc + i64(LY.SELECT0), t, False)

    # ---- D (on cflag / kvflag) -> dflag;  D-idle CTAs: this layer's attention mix partials + Sinkhorn
    # (design 8 A/B, 11-12: TileRT's separate A2 merge CTAs +2.1 us; the merge stays in the hardware cluster)
    if fx.const_expr(not DRS):   # (anchor D) the code past here on a 256-byte boundary
        llvm.inline_asm(None, [], ".p2align 8", "", has_side_effects=True)
    if fx.const_expr(DRS):   # (the draft rows run no index chain: D always polls its kv / C flags)
        stage_D(cwith(c, **v3f, **v3a))
    else:   # the indexer layers (lflags bit 8): the all-CTA handoff before D -- INDEX_QUANT (no scorer) or SELECT0 (every
        # selection path above) -- follows every C CTA's stored-out q tiles, so D's q copies skip the cflag poll (dwait)
        cD = cwith(c, **v3f, **v3a)
        # (a vector load of the layer's lflags word: a scalar one kept live across the layer added an SGPR spill)
        cD._th["dwait"] = lambda: (hx.gload(fp + (i64(len(FPTRS) + len(ATAB)) + i64(Ly) * len(LKEYS) + i64(LKEYS.index("lflags"))) * 8,
                                            fx.Int64) & fx.Int64(8)) == fx.Int64(0)
        dict.__setitem__(cD, "dwait", None)
        stage_D(cD)
    MX0 = DCT
    NID = CTAS - MX0
    if newA & (b >= MX0):
        tqa = hx.opaque_v(fx.thread_idx.x)
        for kk in range_constexpr((FS.NOWN + NID - 1) // NID):
            ob = (b - MX0) + kk * NID
            if ob < FS.NOWN:
                FS.mix_owner_g(dict(t=tqa, b=ob, fnh=ltab(fp, Lp, "afnh")(), fnl=ltab(fp, Lp, "afnl")(), Rq=fptr(fp, "aRout"),
                                    part2=plog(PM.p2a), cnt2=lc + i64(AMIX_POST)), TR)
        if (b >= FS.ASK0) & (b < FS.ASK0 + FS.NL1):
            FS.mix_l1(dict(t=tqa, part2=plog(PM.p2a), part3=plog(PM.p3a), cnt2=lc + i64(AMIX_POST), cnt3=lc + i64(AMIX_L1), TR=TR), b - FS.ASK0)
            if b == FS.ASK0 + FS.NL1 - 1:
                FS.sinkhorn2(dict(t=tqa, w=tqa // 32, l=tqa % 32, sm=sm + FLO + 160000, part3=plog(PM.p3a),
                                  hsc=ltab(fp, Lp, "ahsc")(), hbs=ltab(fp, Lp, "ahbs")(), npre=fptr(fp, "anpre"),
                                  npost=fptr(fp, "anpost"), ncomb=fptr(fp, "ancomb"), rms_eps=D.RMS_EPS, hc_eps=1e-6,
                                  cnt3=lc + i64(AMIX_L1), done=lc + i64(ASINK), TR=TR))

    # (tapd) the previous layer's draft context tap (its output aRout, read before this layer's attention post rewrites it)
    # on CTAs RCTA0 .. RCTA0 + 3 (router CTAs: idle from here to their router's gate rows), past its 160 owners' apflags
    if fx.const_expr(not DRS):
        if hx.unlikely(newA & ((ltab(fp, Lp, "lflags")() & fx.Int64(16)) != fx.Int64(0)) & (b >= FS.RCTA0) & (b < FS.RCTA0 + 4)):
            tqp = hx.opaque_v(fx.thread_idx.x)
            tfl, ttg = flag(F_AP, Ly)   # (re-made here: apfl / aptg kept live past A cost SGPR spills)
            hx.wait_flags(tfl, FS.NOWN, ttg, tqp // 32, tqp % 32, 9)
            if tqp // 32 == 0:   # (tapd2) the acquire the original tap had from its LAYER_END handoff: aRout loads see this round
                hx.acquire_se()
            hx.bar()
            CX.stage_tap1(dict(t=tqp, b=b - FS.RCTA0, aux8=fptr(fp, "aux8"), auxs=fptr(fp, "auxs")), TR, Lp - (NL - 4),
                          fptr(fp, "aRout"))

    # ---- wo_a by head (dflag -> wflag), head fold (-> eflag), wo_b 160 x 32 (eflag), TP1 -> y1
    v3e = dict(wpart=c["ypart"], wflag=wfl, wtag=wtg, NDF=DCT)
    if fx.const_expr(not DRS):
        # layer 0 and the indexer layers: the layer's code from here (wo_a) to its end -> L2 again, one CTA a cluster
        # (device.code_prefetch_near). Without it, in most runs some CTA clusters of 1-2 ranks ran layer 0's router / MoE
        # UG +6..+10 us slower (the ranks' max at TP2); an L2 code prefetch here removed that, an I-cache one did not; on
        # the indexer layers (after the index chain's cold code) the router ran 5.4-8.0 us against 4.8 on plain layers
        # (step probe, 11-18)
        pc0 = hx.getpc()   # (here, on the hot path: the prefetch itself sits in a cold block)
        if hx.unlikely(((Ly == fx.Int32(0)) | lfl(8)) & (b % L0_MID_ONE_IN == 0)):
            hx.code_prefetch_near(hx.opaque_v(fx.thread_idx.x), b, fptr(fp, "cyc") + i64(S.CODE_END_OFF), L0_MID_KB, pc=pc0)
    else:
        # the draft launch's first layer: the same, bounded by the draft launch's own recorded end (CODE_END_OFF + 8).
        # Its first layer ran 78-89 us against 59-60 for the next two (the entry's CTA-split code_prefetch warms each
        # XCD's L2 with a part only); this prefetch: 71-74 us, the draft launch -8 us, the target unchanged (CT1 probe, 11-18)
        pc0 = hx.getpc()
        if hx.unlikely((Ly == fx.Int32(L0)) & (b % L0_MID_ONE_IN == 0)):
            hx.code_prefetch_near(hx.opaque_v(fx.thread_idx.x), b, fptr(fp, "cyc") + i64(S.CODE_END_OFF + 8), L0_MID_KB, pc=pc0)
    AS.stage_E4(cwith(c, **v3f, **v3e))   # (wo_a with the head sum in the CTA: no fold hop)
    AS.stage_F3(cwith(c, **v3f, NEF=64))
    own3 = AS.tp3_push(cwith(c, ylds=sm + FLO + Y2L), par * 2, hx.epoch32(tep, Ly, 0))   # (S3 epz)
    # (tpov1) while the peers' partials are in flight: this layer's attention-side Sinkhorn count, then the FFN post's
    # TP-independent loads (R, pre, post, comb) issued; the post past the poll starts from them (was: all after the sum)
    tq6 = hx.opaque_v(fx.thread_idx.x)
    if newA:   # pre / post / comb from this layer's attention-side Sinkhorn
        if tq6 == 64:   # (S1 xa8c0) the ASINK count polled by wave 2's lane 0, not t0 (wave 0)
            hx.wait_count(lc + i64(ASINK), 1, 15)
        hx.bar_lds()   # (nsw4) t0's count ends with acquire_se; no storecnt drain here (the tp3 puts' acknowledgements)
    pld = FS.post_loads(dict(t=tq6, b=b, R=fptr(fp, "aRout"), pre=fptr(fp, "pre"), post=fptr(fp, "post"),
                             comb=fptr(fp, "comb")), TR)
    AS.tp3_sum(cwith(c, ylds=sm + FLO + Y2L), par * 2, hx.epoch32(tep, Ly, 0), own3)   # (S3 epz)   # (the sum -> the owner's FFN post through LDS)
    hx.bar_lds()   # (nsw) LDS only: the puts to the peers need no local drain (the next publish drains them)
    if fx.const_expr(not DRS):   # (anchor F) the code past here on a 256-byte boundary
        llvm.inline_asm(None, [], ".p2align 8", "", has_side_effects=True)

    # ---- FFN mHC post in the 160 owners (-> pflag); the router's gate rows issued first; mix partials
    if b >= FS.RCTA0:   # (router_v2) the CTA's 4 experts' gate rows -> LDS while the owner post runs
        FS.router_gate_pre(dict(t=tq6, b=b, sm=sm + FLO, gate=ltab(fp, Ly, "gatef")(), ne=RNE))
    if b < FS.NOWN:
        FS.ffn_post_owner(dict(t=tq6, b=b, w=tq6 // 32, l=tq6 % 32, sm=sm + FLO, ylds=sm + FLO + Y2L,
                               R=fptr(fp, "aRout"), Rout=fptr(fp, "Rout"), x1g=plog(PM.x1f),
                               pre=fptr(fp, "pre"), post=fptr(fp, "post"), comb=fptr(fp, "comb"),
                               fnh=ltab(fp, Ly, "fnh")(), fnl=ltab(fp, Ly, "fnl")(),
                               part2=plog(PM.p2f), cnt=lc + i64(LY.FFN_POST), cnt2=lc + i64(LY.MIX_POST), pld=pld, **fpf), TR)
    # (router_v2: 96 CTAs x 4 experts x every row, the gate read once; A/B 11-12 vs TileRT's per-row router: scores 47.5 vs 51.2 us)
    # (rtk, c1 udir) one top-k CTA (FS.TKCTA) polls the score words themselves and publishes the picks: no router flags
    RTK = moe_ids == "ids" and MS.udir_ok(TR, TR * RTOPK) and FS.RFLAG
    if b >= FS.RCTA0:
        FS.router_v2(dict(t=tq6, b=b, w=tq6 // 32, l=tq6 % 32, sm=sm + FLO, gate=ltab(fp, Ly, "gatef")(), xn=fptr(fp, "xn"),
                          x8pub=lc + i64(LY.X8_PUB), x8n=FS.CL, x1g=plog(PM.x1f), nw=ltab(fp, Ly, "nw")(),
                          postcnt=lc + i64(LY.FFN_POST), norm_eps=D.RMS_EPS, scores=fptr(fp, "plog"),
                          tag=hx.epoch32(tep, Ly, 1), gate_pre=True, ne=RNE, **fpf,
                          **(dict(rflag=plog(PM.rfl) + i64(par) * 1024) if FS.RFLAG and not RTK else {})), TR)
    S.iprefetch(28, nl=31)
    # (mixr2) the FFN mix partials (one call site): the owners but the x8 publishers (b % NRC == 0 below SC0) and the shared
    # CTAs (SC0 ..), and for those, router CTAs RCTA0 .. RCTA0 + MXP + NSC - 1 after their router -- all from the owners'
    # global Rout (mix_owner_g: the values ffn_post_owner kept in LDS; bit-identical); off the publishers' / shared UG's path
    MXP = (MS.SC0 + MS.NRC - 1) // MS.NRC   # the x8 publishers below SC0
    jm = b - FS.RCTA0
    mown = (b < MS.SC0) & (b % MS.NRC != 0)
    if mown | ((b >= FS.RCTA0) & (jm < MXP + MS.NSC)):
        tq7 = hx.opaque_v(fx.thread_idx.x)
        if mown:   # (its own Rout stores, drained before its pflag: past a WGP$ acquire)
            if tq7 < 32:
                hx.acquire_se()
            hx.bar()
        FS.mix_owner_g(dict(t=tq7, b=mown.select(b, (jm < MXP).select(jm * MS.NRC, jm - MXP + MS.SC0)),
                            fnh=ltab(fp, Ly, "fnh")(), fnl=ltab(fp, Ly, "fnl")(), Rq=fptr(fp, "Rout"), part2=plog(PM.p2f),
                            cnt2=lc + i64(LY.MIX_POST), bs=b), TR)   # (S1 m2de: bs -> the helpers' count deferred)

    # ---- (design 7) the FFN / MoE block per row (TileRT F0 / top-k wave 0 / H / I / G / G' / J)
    if fx.const_expr(not DRS):   # (anchor M) the code past here on a 256-byte boundary
        llvm.inline_asm(None, [], ".p2align 8", "", has_side_effects=True)
    if fx.const_expr(not DRS):
        # the index chain's code (its compressor .. its scoring waits: ~94 KB, laid out past the layer loop's hot path) -> L2
        # again, 96 KB from its recorded entry PC, one CTA in 16 (a cluster's L2): the weight stream evicts it every layer
        # and the index layers fetched it cold from HBM (single-GPU step, 909, 64 KB: sources / L20 -4.3, readers -3.0 us a
        # layer, plain layers 0; 96 KB against 64: sources -2.5, L20 -2.3, readers -0.8 more; no per-layer condition:
        # reading the next row's lflags on every CTA cost the plain layers +0.4)
        if hx.unlikely(b % 16 == 0):
            hx.code_prefetch_from(hx.opaque_v(fx.thread_idx.x), fptr(fp, "cyc") + i64(CODE_END_OFF + 24),
                                  fptr(fp, "cyc") + i64(CODE_END_OFF), 96)
    mfl = plog(DNF) + i64(par) * PM.dstr
    cr = dict(t=t, b=b, w=w, l=l, sm=sm + FLO, rank=rank, recv=c["recv"], mflag=mfl, mtag=hx.epoch32(tep, Ly, 14),
              shact=mfl + i64(MS.SHACT), ids_lds=moe_ids == "ids", ids=fptr(fp, moe_ids), ktop=RTOPK,
              w13=ltab(fp, Ly, "mw13")(), s13=ltab(fp, Ly, "ms13")(), w2=ltab(fp, Ly, "mw2")(), s2=ltab(fp, Ly, "ms2")(),
              shplane=ltab(fp, Ly, "shplane")(), mid8=fptr(fp, "mid8"), midc=fptr(fp, "midc"), nw=ltab(fp, Ly, "nw")(),
              x1g=plog(PM.x1f), part2=plog(PM.p2f), norm_eps=D.RMS_EPS, TR=TR,
              NP=TR * RTOPK, topk=RTOPK, wts=fptr(fp, "wts"), wts_lds=True, x8=fptr(fp, "fx8"), xs=fptr(fp, "fxs"),
              xflag=plog(V3F0 + F_X[0]) + i64(par) * 4096, xtag=hx.epoch32(tep, Ly, F_X[1]), **fpf)
    S.iprefetch(16, nl=31)
    shc, rr_, ss_ = MS.rslot(b)
    if shc:   # the shared expert's UG (all rows), then (6 of them) the FFN mix sums + Sinkhorn
        FS.x8_self(dict(t=t, w=w, l=l, sm=sm + FLO, x1g=plog(PM.x1f), part2=plog(PM.p2f), nw=ltab(fp, Ly, "nw")(),
                        norm_eps=D.RMS_EPS, **({"x8": fptr(fp, "fx8"), "xs": fptr(fp, "fxs")} if TR > 14 else {}), **fpf), TR)
        jsh = b - MS.SC0
        ip = jsh * MS.NRC
        if (jsh < TR) & ((ip < MS.SC0).select(ip, ip + MS.NSC) >= FS.RCTA0):   # a row whose (r, 0) CTA routes: its x8 out
            if fx.const_expr(TR <= 14):
                MS.x8_pub(cr, jsh, jsh)   # from here (x8_self: every row already in LDS)
            else:   # (c4) the rows are global already (x8_self): the flag only; rows 16.. are this CTA's too
                MS.x8_flag(cr, jsh)
        if fx.const_expr(TR > 16):
            if jsh + 16 < TR:
                MS.x8_flag(cr, jsh + 16)
        MS.shared_ug(cr, b - MS.SC0, TR)
        if (b >= MS.SC0 + 6) & (b < MS.SC0 + 6 + FS.NL1):
            FS.mix_l1(dict(t=t, part2=plog(PM.p2f), part3=plog(PM.p3f), cnt2=lc + i64(LY.MIX_POST), cnt3=lc + i64(LY.MIX_L1), TR=TR),
                      b - (MS.SC0 + 6))
            if b == MS.SC0 + 6 + FS.NL1 - 1:
                FS.sinkhorn2(dict(t=t, w=w, l=l, sm=sm + FLO + 160000, part3=plog(PM.p3f), hsc=ltab(fp, Ly, "hsc")(),
                                  hbs=ltab(fp, Ly, "hbs")(), npre=fptr(fp, "npre"), npost=fptr(fp, "npost"),
                                  ncomb=fptr(fp, "ncomb"), rms_eps=D.RMS_EPS, hc_eps=1e-6,
                                  cnt3=lc + i64(LY.MIX_L1), done=lc + i64(LY.SINK_DONE), TR=TR))
    else:
        crr = dict(cr, row=fx.min(rr_, fx.Int32(TR - 1)))
        if rr_ < TR:
            if (ss_ == 0) & (b < FS.RCTA0):   # the row's x8 to global for the union UG (one CTA a row: the LDS row is
                MS.f0_row(crr, rr_)          # read by nothing else; a router CTA's row: the shared CTA's)
                MS.x8_pub(crr, rr_)
            MS.shdn_prefetch(crr, ss_)
        # every row's top-k (wave r = row r) and the expert union (each (expert, group) of the UG once, its rows as N):
        # the union's lists initialized while the scores are on their way (the barrier: a router CTA's last reads of its
        # partials share the LDS), each pick counted by its top-k lane (no reload, no barrier between)
        UD = moe_ids == "ids" and MS.udir_ok(TR, TR * RTOPK)
        # (rtk, udir) one CTA (FS.TKCTA) runs the top-k on the score words as they land (scores_batch polls their tags:
        # no router flags) and publishes the picks; every other routed CTA takes them (FS.topk_take: one pick hop, no
        # score reads / selection of its own) -- the same picks, weights and counts (bit for bit). Single-GPU fixture
        # (CT_RTOPK 11-23, NOPSEP cold I$): the UG entry, latest CTA, -2.4 us a layer.
        if fx.const_expr(RTK):
            assert TR * RNE * 8 <= PM.score_max
            hx.bar()
            MS.union_init(crr)
            hx.bar()
            tkg = plog(PM.tkg) + i64(par) * (8 * PM.tkcs)   # (tkgrp) 8 copies x tkcs B (c1: 640) a parity (plog_map)
            if b == FS.TKCTA:
                tkb = [hx.gload(ltab(fp, Ly, "gbias")() + i64(l + 32 * i) * 4, fx.Float32) for i in range(RNE // 32)]
                FS.topk_v3(dict(t=t, b=b, w=w, l=l, sm=sm + FLO, scores=fptr(fp, "plog"), gbias=ltab(fp, Ly, "gbias")(),
                                tag=hx.epoch32(tep, Ly, 1), ne=RNE, ktop=RTOPK, bias=tkb, ucnt=1),
                           TR, MS.O_PID, MS.O_WTS, True)
                hx.bar()   # (tkgrp) every row wave's picks in LDS
                tg_ = hx.epoch32(tep, Ly, 1)
                NPK = TR * RTOPK
                for i_ in range_constexpr((-(-NPK // 8) * 8 + 31) // 32):   # (tkgrp) wave w: copy w, lane i -> pick pair i, 8 lanes a line
                    pi_ = l + 32 * i_
                    if pi_ < -(-NPK // 8) * 8:
                        pc_ = fx.min(pi_, fx.Int32(NPK - 1))
                        pv_ = fx.Vector.from_elements([hx.lload(sm + FLO + MS.O_PID + pc_ * 4, fx.Int32), tg_,
                                                       hx.lload(sm + FLO + MS.O_WTS + pc_ * 4, fx.Int32), tg_], fx.Int32)
                        hx.gstore_b128_dev(tkg + i64(w * PM.tkcs) + i64(pi_) * 16, pv_)
            else:
                FS.topk_take(dict(w=w, l=l, sm=sm + FLO, tkpub=tkg + i64((b % 8) * PM.tkcs), tag=hx.epoch32(tep, Ly, 1)), TR * RTOPK, MS.O_PID, MS.O_WTS)   # (tkgrp) copy b % 8
        else:
            tkb = [hx.gload(ltab(fp, Ly, "gbias")() + i64(l + 32 * i) * 4, fx.Float32) for i in range(RNE // 32)]   # (before the scores)
            if fx.const_expr(moe_ids == "ids"):
                hx.bar()
                MS.union_init(crr)
            if fx.const_expr(FS.RFLAG):   # every router CTA's scores landed (wave 0: the NRC flags)
                hx.wait_flags(plog(PM.rfl) + i64(par) * 1024, FS.NRC, hx.epoch32(tep, Ly, 1), w, l, 12, backoff=True)
            if fx.const_expr((moe_ids == "ids") or FS.RFLAG):
                hx.bar()
            FS.topk_v3(dict(t=t, b=b, w=w, l=l, sm=sm + FLO, scores=fptr(fp, "plog"), gbias=ltab(fp, Ly, "gbias")(),
                            tag=hx.epoch32(tep, Ly, 1), ne=RNE, ktop=RTOPK, bias=tkb, **(dict(ucnt=1) if moe_ids == "ids" else {})),
                       TR, MS.O_PID, MS.O_WTS, moe_ids == "ids")
        if fx.const_expr(UD):   # (udir) the x8 row flags by wave 7 (idle in the top-k); the UG starts at this barrier
            hx.wait_flags(crr["xflag"], TR, crr["xtag"], w - 7, l, 10)
            crr = dict(crr, udir=1, rne=RNE)
        hmx = (b >= FS.RCTA0) & (b - FS.RCTA0 < (MS.SC0 + MS.NRC - 1) // MS.NRC + MS.NSC)   # (S1 m2de) a helper mix's CTA
        if hmx:
            hx.wait_storecnt0()
        hx.bar()
        if hmx & (t == 0):
            hx.atomic_add(lc + i64(LY.MIX_POST), 1)
        if fx.const_expr(not UD):
            MS.moe_union(crr, moe_ids == "ids")
            MS.ug_union(crr, rr_ * MS.NRC + ss_, TR)
        else:   # (udir) the helpers out for the UG's second round (ug_union_help, part 1); the first round here
            if hx.wave_s() == 0:
                hx.nb_wake(E["HWOFF"], Ly - E["L0"] + 1)
            MS.ug_union(dict(crr, u16=1), rr_ * MS.NRC + ss_, TR)
            if fx.const_expr(RTOPK != FS.TOPK):   # (S5 h24) draft: routed CTAs 184..239 each run one shared UG tile
                if rr_ * MS.NRC + ss_ >= 184:
                    MS.shared_ug(dict(crr, s5rw=1), 16 + (rr_ * MS.NRC + ss_ - 184), TR)
