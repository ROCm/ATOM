# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Every pointer the step kernel reads, by its table, and who provides it.

The kernel takes four pointer tables (``step``): ``fp`` (FPTRS, the FFN / step buffers, then ATAB, then one
row of LKEYS a layer -- the target's, the draft stages', and the draft entry's row), ``tp`` (``tail.TPTRS``:
head, sampling, verify, draft head, Markov) and the context-KV table (``draft_ctx.CTPTRS``, its address in ``fp``).
Each name is one of:

- ``SCRATCH``: owned by the runner, allocated once at the widest step (``T_MAX`` rows), never read across steps but
  through the kernel itself (their sizes are exported with the objects: ``size_table``);
- ``PEER``: the TP group's receive buffers (``recv0..``: one a TP rank), the step epoch word (``tpep``) flips them, no host clear;
- ``WEIGHT``: the model's tensors, or a layout the runner derives from them once (planes, head tiles, f32 norms);
- ``STEP``: per-step inputs the runner refreshes before the launch (graph-static addresses): the step metadata
  (``inputs.StepInputs``), the input ids / anchors, the cache pool;
- ``STATE``: owned by the runner, kept across steps, never cleared by the host after construction: the draft
  distribution the step's prob drafter kept for the next step's verification (``qlog`` / ``qids``);
- ``VALUE``: (a layer row) a number, not a pointer: flags, ring starts, capacities, strides (``StepTables``).

Every WEIGHT pointer the runner binds lies in a parameter / buffer of the model (read in place), or in a tensor derived
from them through ``StepTables.reg`` or registered there as a constant -- checked at bind
(``StepTables._check_weights``).
"""

from atom.models.deepseek_v41.mono.gfx1250.abi import TP
from atom.mono.runtime.consensus import MonoUnsupported

SCRATCH, PEER, WEIGHT, STEP, STATE, VALUE = (
    "scratch",
    "peer",
    "weight",
    "step",
    "state",
    "value",
)

from atom.models.deepseek_v41.mono.gfx1250.abi import dims as _D

T_MAX = (
    _D.T_MAX
)  # target rows: MAX_REQ requests x (5 drafts + 1) (48 up to a 48-row serve config; 96 for the widest config)
TD_MAX = _D.MAX_REQ * _D.DSPARK_W  # draft rows: MAX_REQ requests x 5

# fp table (FPTRS), in order
FPTRS_ROLE = {
    # the FFN front's state between layers
    "R": SCRATCH,
    "y": SCRATCH,
    "pre": SCRATCH,
    "post": SCRATCH,
    "comb": SCRATCH,
    "fnh": WEIGHT,
    "fnl": WEIGHT,
    "hsc": WEIGHT,
    "hbs": WEIGHT,
    "nw": WEIGHT,
    "gate": WEIGHT,
    "gbias": WEIGHT,
    "Rout": SCRATCH,
    "xn": SCRATCH,
    "fx8": SCRATCH,
    "fxs": SCRATCH,
    "part": SCRATCH,
    "plog": SCRATCH,
    "cand": SCRATCH,
    "cands": SCRATCH,
    "npre": SCRATCH,
    "npost": SCRATCH,
    "ncomb": SCRATCH,
    "ids": SCRATCH,
    "wts": SCRATCH,
    "mout": SCRATCH,
    "mid8": SCRATCH,
    "midc": SCRATCH,
    "afnh": WEIGHT,
    "afnl": WEIGHT,
    "ahsc": WEIGHT,
    "ahbs": WEIGHT,
    "anw": WEIGHT,
    "aRout": SCRATCH,
    "axn": SCRATCH,
    "anpre": SCRATCH,
    "anpost": SCRATCH,
    "ancomb": SCRATCH,
    "tp2out": SCRATCH,
    "cyc": SCRATCH,
    "y1": SCRATCH,
    "y2": SCRATCH,
    "shplane": WEIGHT,  # the shared expert, FP8 plane
    "kmeta": STEP,
    "knsel": STEP,
    "ksel": STEP,
    "kvw": STEP,
    "rpos": STEP,
    "iq": SCRATCH,
    "iwp": SCRATCH,
    "iq_out": SCRATCH,
    "iqs_out": SCRATCH,
    "iw_out": SCRATCH,
    "xh": SCRATCH,  # the head's input (FINAL_XH: the last target layer's front writes it)
    "cpart": SCRATCH,
    "ilvl": SCRATCH,
    "aux8": SCRATCH,
    "auxs": SCRATCH,  # the draft context taps (target layers NL-4 .. NL-2)
    "tpep": PEER,
    "kmeta_d": STEP,
    "kvw_d": STEP,
    "rpos_d": STEP,
    "dR": SCRATCH,
    "dy": SCRATCH,
    "dpre": SCRATCH,
    "dpost": SCRATCH,
    "dcomb": SCRATCH,
    "emb": WEIGHT,  # the full bf16 embedding table (the anchor rows of the block state)
    "noise": WEIGHT,  # the DSpark noise token's embedding row
    "x8": SCRATCH,
    "xs": SCRATCH,
    "ctxtab": SCRATCH,  # the context-KV pointer table (filled by the runner)
    "dgeom": STEP,  # the draft metadata's geometry and the requests' slots (DRAFT_META_DEV)
    "tids": STEP,  # this step's input ids (TARGET_ENTRY)
    # Engram (engram): the step's embedding rows as MXFP8, their kv projection, the gate's partial sums
    "eng8": SCRATCH,
    "engs": SCRATCH,
    "engkv": SCRATCH,
    "engpart": SCRATCH,
    "mroute": SCRATCH,  # a fixed route table (build moe_ids="mroute": the fixture's Zipf routing); unused by the server
    "mchist": SCRATCH,  # the multi-CTA selection's radix histograms / position counters (step.MC_BYTES, zeroed a step)
    "englook": SCRATCH,  # (englook) the entry's Engram lookup inputs: engram.LW int64 a slot (runner._englook, once)
}

# fp table, after FPTRS (ATAB): the attention's
ATAB_ROLE = {
    "x8": SCRATCH,
    "xs": SCRATCH,
    "wqkv": WEIGHT,
    "wqkv_s": WEIGHT,
    "qnw": WEIGHT,
    "kvnw": WEIGHT,
    "wqb": WEIGHT,
    "wqb_s": WEIGHT,
    "kv": STEP,  # cache.pool
    "sel": SCRATCH,
    "sink": WEIGHT,
    "rcos": STEP,
    "rsin": STEP,
    "woa": WEIGHT,
    "woa_s": WEIGHT,
    "wob": WEIGHT,
    "wob_s": WEIGHT,
    "qkv_part": SCRATCH,
    "qkv": SCRATCH,
    "ss": SCRATCH,
    "qr8": SCRATCH,
    "qrs": SCRATCH,
    "kvn": SCRATCH,
    "q": SCRATCH,
    "apart": SCRATCH,
    "aml": SCRATCH,
    "o8": SCRATCH,
    "os_": SCRATCH,
    "y8": SCRATCH,
    "ys": SCRATCH,
    "ypart": SCRATCH,
    "out": SCRATCH,
    "opart": SCRATCH,
    "tpout": SCRATCH,
    **{f"recv{o}": PEER for o in range(TP)},  # the TP ranks' receive buffers
    "rank": VALUE,  # this rank's index (a value, not a pointer; the step build is one for every rank)
}

# tp table (tail.TPTRS)
TPTRS_ROLE = {
    "xh": SCRATCH,
    "hw": WEIGHT,  # the LM head's rank shard, in the head kernel's tile order
    "hwd": WEIGHT,  # (dhbf) the draft head's rank shard, BF16
    "logits": SCRATCH,
    "s0": SCRATCH,
    "s1": SCRATCH,
    "s2": SCRATCH,
    "s3": SCRATCH,
    "sids": SCRATCH,  # sampled ids (verify input)
    "dids": STEP,  # this step's draft tokens (verify input: the previous step's Markov output)
    "outtok": SCRATCH,
    "verdict": SCRATCH,
    "anc": SCRATCH,  # verify outputs -> ``verify_outputs``
    "dh": SCRATCH,
    "dlog": SCRATCH,
    "mw1": WEIGHT,
    "mw2": WEIGHT,  # the Markov sampler's
    "mids": SCRATCH,  # draft tokens out (the next step's dids)
    "mids64": SCRATCH,  # the same as int64 -> ``draft_ids`` (no widening launch after the draft)
    # the verify's Engram commit and first positions (prep writes it, the target's verify reads it)
    "tcom": SCRATCH,
    # the verify's outputs for the host, a 2-slot pair (sample.OUT_SLOT_BYTES / VER_SLOT_BYTES): ``verify_outputs``
    "outsl": SCRATCH,
    # the same pair in pinned host memory (the runner allocates it): the host reads the verify's outputs there, no D2H
    "outh": SCRATCH,
    "memb": SCRATCH,
    "mbest": SCRATCH,
    # each target row's sampling [T][8] (invT, top_p, seed, greedy | invTd, hasq, qsrc, seed_acc) -> ``runner._sampling``
    "sparam": STEP,
    "qlog": STATE,  # [8][5][VR] f32: this rank's draft logits of the last kernel step (its prob drafts' q)
    "prow": SCRATCH,
    "qids": STATE,  # [8][5] i32: the drafts qlog was kept for (-1 at start)
}

from atom.models.deepseek_v41.mono.gfx1250 import abi as _abi

_RKS_ON = bool(
    _abi.plan_constants.rks_alloc
)  # (router-union e: tail.TPTRS gets 'rks' under the same condition)
if _RKS_ON:
    TPTRS_ROLE["rks"] = SCRATCH

# context-KV table (draft_ctx.CTPTRS)
CTPTRS_ROLE = {
    "aux8": SCRATCH,
    "auxs": SCRATCH,
    "mpw": WEIGHT,
    "mps": WEIGHT,
    "mnw": WEIGHT,  # main_proj (FP8 + scales), main_norm
    "hpre": SCRATCH,
    "hpref": SCRATCH,  # f32 [T][5120] main_proj sums (ctx v2: zero at allocation, the kernel re-zeroes it)
    "h8": SCRATCH,
    "hs": SCRATCH,
    "wkv0": WEIGHT,
    "wkv1": WEIGHT,
    "wkv2": WEIGHT,
    "wks0": WEIGHT,
    "wks1": WEIGHT,
    "wks2": WEIGHT,
    "knw0": WEIGHT,
    "knw1": WEIGHT,
    "knw2": WEIGHT,  # the draft stages' wkv / kv_norm
    "kvp": SCRATCH,
    "rcos": STEP,
    "rsin": STEP,
    "kvw": STEP,  # the context rows' ring rows (the accepted target positions)
    "ring": STEP,  # cache.pool
    "roff": STEP,  # the draft stages' ring starts (geometry.window(layer).ring_start)
    # (FP4 KV) the draft stages' window ring planes, E4M3 data and E8M0 scales (cache.ring_view): 0 on a BF16 pool
    "wd0": STEP,
    "wd1": STEP,
    "wd2": STEP,
    "ws0": STEP,
    "ws1": STEP,
    "ws2": STEP,
}


# a layer row (step.LKEYS)
LKEYS_ROLE = {
    **{
        k: WEIGHT
        for k in [
            "wqkv",
            "wqkv_s",
            "wqb",
            "wqb_s",
            "woa",
            "woa_s",
            "wob",
            "wob_s",
            "qnw",
            "kvnw",
            "sink",
            "fnh",
            "fnl",
            "hsc",
            "hbs",
            "nw",
            "gate",
            "gatef",
            "gbias",
            "afnh",
            "afnl",
            "ahsc",
            "ahbs",
            "anw",
            "mw13",
            "ms13",
            "mw2",
            "ms2",
            "shplane",
            "iqw",
            "iqws",
            "iww",
            "cwkv",
            "cnw",
            "cape",
            "cwk",
            "cknw",
            "engw",
            "engws",
            "enggw",
        ]
    },
    **{
        k: STEP
        for k in [
            "rcos",
            "rsin",
            "ksel",
            "knsel",
            "cplan",
            "wplan",
            "slots",
            "btab",
            "ibat",
            "ibound",
            "iplane",
            "iscale",
            "cplane",
            "ckv",
            "cscore",
            "kwd",
            "kws",
            "kmd",
            "kms",
        ]
    },
    **{k: SCRATCH for k in ["ilog", "isel", "irow", "ibmax", "icand", "engemb"]},
    **{
        k: VALUE
        for k in [
            "kring",
            "lflags",
            "ccap",
            "wcap",
            "cmain",
            "crpp",
            "cprow",
            "cstate",
            "bstride",
            "irpp",
            "ilw",
            "imain",
        ]
    },
}

# the scorer's row width (the manifest's): the widest index bound a step may have. TP8 (c1): 1M tokens at compression 1 (the AgentX trace's
# longest context is 996,579; 16.7% of its decode steps run past 512K). Only layer 20 (ratio 1) binds
# it; layers 2 / 8 / 14 (ratio 2) bound ctx / 2. A runtime stride only (the layer table's ilw / bstride): the kernel's code is
# the same for any capacity, a step's work follows its own bound. Past 8192 x 16 rows layer 20's top-512 takes a third tree
# level, past 8 x 8192 x 4 rows its top-2048 blocks too (topk.selection_levels); NLMAX = 3 levels hold exactly 1M
# (index_plan.NLMAX: the block tree's 131072 blocks = 8192 x 4 x 4 leave no margin, so every step's bound must stay <= ILW:
# ``step_shape.step_shape_refusal``).
# TP4: 512K tokens (AgentX trajectories run 314K-400K).
ILW = _abi.K["index_plan"].ILW
BCOLS = ILW // 16  # block-table columns a request (16-token pages)


# the SCRATCH buffers ``tables`` allocates itself: the context-KV pointer table and the indexer's, a selecting layer or shared
TABLES_OWN = ("ctxtab", "isel", "irow", "ilog", "ibmax", "icand")


def size_table(nlt: int) -> dict[str, int]:
    """Bytes of every SCRATCH buffer at the widest step, and of the handoff counters (``cnt``), for ``nlt`` target + draft
    layers: the table exported with the objects (``abi_constants.scratch_bytes``); refused when it cannot be used.
    """
    block = _abi.constants()
    table, plan = block.get("scratch_bytes"), block.get("plan") or {}
    if not table:
        raise MonoUnsupported(
            "prebuilt objects: the manifest has no scratch_bytes table"
        )
    if nlt != plan.get("NL", 0) + plan.get("NDR", 0):
        raise MonoUnsupported(
            f"prebuilt objects: the scratch_bytes table is not for {nlt} layers"
        )
    roles = (FPTRS_ROLE, ATAB_ROLE, TPTRS_ROLE, CTPTRS_ROLE, LKEYS_ROLE)
    need = {n for t in roles for n, r in t.items() if r == SCRATCH} | {"cnt"}
    # (engemb: unused by the step, ``tables`` binds its dummy buffer)
    missing = sorted(need - {"engemb"} - set(table))
    if missing:
        raise MonoUnsupported(
            f"prebuilt objects: scratch_bytes has no size for {missing[:6]}"
        )
    return table


def scratch_bytes(nlt: int) -> dict[str, int]:
    """``size_table`` without the buffers ``tables`` allocates itself: what the runner allocates."""
    return {n: b for n, b in size_table(nlt).items() if n not in TABLES_OWN}


def check_catalog(K) -> list[str]:
    """Names the kernel's tables hold that this catalog does not classify (empty when in sync)."""
    M, ST, CX = K["step"], K["tail"], K["draft_ctx"]
    miss = [f"FPTRS {n}" for n in M.FPTRS if n not in FPTRS_ROLE]
    miss += [f"ATAB {n}" for n in M.ATAB if n not in ATAB_ROLE]
    miss += [f"TPTRS {n}" for n in ST.TPTRS if n not in TPTRS_ROLE]
    miss += [f"CTPTRS {n}" for n in CX.CTPTRS if n not in CTPTRS_ROLE]
    miss += [f"LKEYS {n}" for n in M.LKEYS if n not in LKEYS_ROLE]
    return miss
