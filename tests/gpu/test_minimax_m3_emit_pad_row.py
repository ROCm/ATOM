# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""`_emit_sparse_block_table_row` (shared by every index cache) on a pad row with a
non-empty selection: the gfx950 variant runs the compiled kernel. The CPU variant
(Triton's interpreter, which needs no GPU) is
tests/compile_only/test_minimax_m3_emit_pad_row.py; its child process loads this
file and runs `run_emit` / `_check` on the CPU."""

from __future__ import annotations

import pytest
import torch
import triton
import triton.language as tl

from atom.model_ops.minimax_m3.index_topk import _emit_sparse_block_table_row

T = 4  # selection slots a row holds


@triton.jit
def _probe(idx_ptr, table_ptr, sbt_ptr, sctx_ptr, causal_ptr, T: tl.constexpr):
    r = tl.program_id(0)
    idx = tl.load(idx_ptr + r * T + tl.arange(0, T))
    _emit_sparse_block_table_row(
        idx, table_ptr + r * 64, sbt_ptr + r * T, sctx_ptr + r,
        tl.load(causal_ptr + r), T, 0, 128, 1, 1, 1, T,
    )  # fmt: skip


# (causal_len, selection). A pad row of a Q=4 decode step is -3 .. 0.
PAD = [(-3, [0, 1, -1, -1])]
# (causal_len, selection, block-table row, ctx): full blocks first, the tail last.
LIVE = [(300, [0, 2, 1, -1], [100, 101, 102, 0], 300)]


def run_emit(rows, device):
    n, i32 = len(rows), {"dtype": torch.int32, "device": device}
    idx = torch.tensor([sel for _, sel in rows], **i32)
    causal = torch.tensor([c for c, _ in rows], **i32)
    table = (torch.arange(64, **i32) + 100).repeat(n, 1).contiguous()
    sbt, sctx = torch.full((n, T), -7, **i32), torch.full((n,), -9, **i32)
    _probe[(n,)](idx, table, sbt, sctx, causal, T)
    return sbt.tolist(), sctx.tolist()


def _check(sbt, sctx):
    for i, row in enumerate(PAD):
        assert (sbt[i], sctx[i]) == ([0] * T, 0), f"pad row {row} emitted something"
    for j, (c, _, bt, ctx) in enumerate(LIVE, start=len(PAD)):
        assert (sbt[j], sctx[j]) == (bt, ctx), f"live row {c}"


@pytest.mark.arch("gfx950")
def test_a_pad_row_emits_nothing_whatever_the_selection_holds_on_gfx950():
    _check(*run_emit(PAD + [r[:2] for r in LIVE], "cuda"))
