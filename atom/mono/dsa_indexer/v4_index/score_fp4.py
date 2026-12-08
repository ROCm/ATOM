# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""The DeepSeek-V4 indexer's FP4-plane scoring pieces both mono indexers
share (the fused one's ``kernels.index_score_fp4``, the standalone one's
``score_fp4``): the page geometry and the stage's LDS helpers.
"""

import flydsl.expr as fx
from flydsl._mlir.dialects import llvm
from flydsl.expr import rocdl
from flydsl.expr.typing import Int32, T, as_ir_value

from atom.mono.device.ops import permlane_swap
from atom.mono.dsa_indexer.v4_index import plan as ip
from atom.mono.plan.execution import WAVES

PAGE = ip.BLOCK_ROWS

PAGE_BYTES = PAGE * ip.DIM // 2

PAGE_SCALES = PAGE * ip.DIM // 32

M_TILES = ip.HEADS // 16

Q_WORDS, QS_WORDS = ip.HEADS * ip.DIM // 8, ip.HEADS * 2
ROW_WORDS = Q_WORDS + QS_WORDS + ip.HEADS

# waves whose threads hold the rows' words
ROW_WAVES = -(-ROW_WORDS // (4 * 64))

DEPTH = 2  # steps of keys a wave has in flight

# a REINDEX task's fewest chunks: a step a wave
REINDEX_TASK_CHUNKS = WAVES * ip.STEP // ip.CHUNK

NEG = float("-inf")

FLT_MAX = 3.4028234663852886e38


def _vop(asm, *args):
    """One unpacked f32 op in asm: the SLP vectorizer would pair it into a
    packed op, which does not co-issue in an MFMA's shadow. Its operands must
    be VALU results: LLVM inserts no MFMA -> VALU wait states before an asm."""
    return fx.Float32(
        llvm.inline_asm(
            T.f32,
            [fx.Float32(x).ir_value() for x in args],
            asm,
            "=v" + ",v" * len(args),
            has_side_effects=False,
        )
    )


# the kernel arguments this stage reads (of K2a's many: reading them all at
# once asks for more SGPRs than there are)
STAGE_ARGS = (
    "iq", "iqs", "iw", "plane", "pscale", "iplan", "itab", "itab_stride",
    "itab_len", "ibatch", "ishift", "ibound", "ilog", "lstride", "ilift", "iprod",
    "ibmax", "bstride",
)  # fmt: skip


def _stage_args(c):
    """The kernel arguments this stage may read: ``STAGE_ARGS`` alone, so a
    read of any other fails while tracing rather than going unread up front."""
    return {name: c["args"][name] for name in STAGE_ARGS}


def _read_all(args):
    """The stage's kernel arguments read here: LLVM loads one where it is first
    used, so the walk's first reads would wait on a scalar-load trip."""
    vals = [as_ir_value(v) for v in args if not isinstance(v, int)]
    llvm.inline_asm(
        T.i32, vals, "s_mov_b32 $0, 0", "=s" + ",s" * len(vals),
        has_side_effects=True,
    )  # fmt: skip


def _swap_add(off, x, y):
    a, b = permlane_swap(off, x.bitcast(Int32), y.bitcast(Int32))
    return _vop("v_add_f32 $0, $1, $2", a.bitcast(fx.Float32), b.bitcast(fx.Float32))


def _lds_barrier():
    """A barrier for an LDS hand-off only: ``gpu.barrier`` would also wait on
    the walk's first reads, issued ahead of it to overlap it."""
    llvm.fence(llvm.AtomicOrdering.release, syncscope="workgroup")
    rocdl.s_barrier()
    llvm.fence(llvm.AtomicOrdering.acquire, syncscope="workgroup")
