# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A sequence's per-seq work must not depend on who shares its batch.

Motivated by a measured accuracy loss whose only known trigger is batch
COMPOSITION: on DeepSeek-V4-Flash-DSpark the checkpoint ladder loses ~3.9pp on
GSM8K when a prefill batch mixes a prompt long enough to be cut with one that
finishes in a single chunk, and recovers when the scheduler keeps those two
apart -- with the chunk boundaries themselves unchanged. Within the forward
those two sequences differ only in token count, so any component whose per-seq
output moves when a batch-mate changes is a candidate.

These are property tests, not golden values: each case builds the same sequence
alone and alongside a different-length one, and asserts the rows it owns are the
same. No GPU -- `make_compress_plans` is numpy plus a buffer stand-in. The
same property for the SWA ring (`swa_write`, a Triton kernel) is checked in
tests/gpu/test_batch_composition_invariance.py.
"""

import importlib.util
import pathlib

import numpy as np
import pytest
import torch

_CP_PATH = (
    pathlib.Path(__file__).resolve().parent.parent
    / "atom/model_ops/v4_kernels/compress_plan.py"
)
_spec = importlib.util.spec_from_file_location("_compress_plan_invariance", _CP_PATH)
_cp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_cp)
make_compress_plans = _cp.make_compress_plans

# CSA r=4 overlap (K_pool=8), HCA r=128 non-overlap (K_pool=128).
RATIOS_OVERLAP = [(4, True), (128, False)]


class _FakeBuf:
    def __init__(self, rows):
        self.np = np.full((rows, 4), 7, dtype=np.int32)
        self._t = torch.from_numpy(self.np)

    def copy_to_gpu(self, n=None):
        return self._t if n is None else self._t[:n]


def _buffers(rows=8192):
    return {
        ratio: {"compress": _FakeBuf(rows), "write": _FakeBuf(rows)}
        for ratio, _ in RATIOS_OVERLAP
    }


def _plans(extend, context):
    return make_compress_plans(
        np.asarray(extend, dtype=np.int32),
        np.asarray(context, dtype=np.int32),
        RATIOS_OVERLAP,
        plan_buffers=_buffers(),
        # No ring slack: these cases are about composition, not rollback.
        extra_write=0,
    )


def _rows_for_seq(plan_gpu, n_rows, extend, seq_idx):
    """The plan rows belonging to `seq_idx`, in a batch-independent form.

    Column 0 is the token's index into the batch's concatenated kv tensor, so it
    legitimately shifts with the sequences ahead of it; subtract that offset.
    Column 1 is the sequence's slot in the batch, equally legitimate. What is
    left -- which tokens were selected, their absolute positions, and how many
    state-cache rows each reads -- must not move.
    """
    rows = plan_gpu.numpy()[:n_rows]
    rows = rows[rows[:, 1] == seq_idx].copy()
    cu = int(np.sum(extend[:seq_idx]))
    rows[:, 0] -= cu
    rows[:, 1] = 0
    return rows


def _assert_seq_invariant(extend, context, seq_idx, *, label):
    """`seq_idx`'s rows, batched vs alone."""
    batched = _plans(extend, context)
    alone = _plans([extend[seq_idx]], [context[seq_idx]])
    for ratio, _ in RATIOS_OVERLAP:
        for kind in ("compress", "write"):
            b = getattr(batched[ratio], f"{kind}_plan_gpu")
            a = getattr(alone[ratio], f"{kind}_plan_gpu")
            nb = getattr(batched[ratio], f"num_{kind}")
            na = getattr(alone[ratio], f"num_{kind}")
            got = _rows_for_seq(b, nb, np.asarray(extend), seq_idx)
            want = _rows_for_seq(a, na, np.asarray([extend[seq_idx]]), 0)
            assert got.shape == want.shape, (
                f"{label} ratio={ratio} {kind}: seq {seq_idx} got "
                f"{got.shape[0]} rows batched vs {want.shape[0]} alone"
            )
            assert np.array_equal(got, want), (
                f"{label} ratio={ratio} {kind}: seq {seq_idx} rows differ by "
                f"batch composition\nbatched:\n{got}\nalone:\n{want}"
            )


class TestCompressPlanBatchComposition:
    # The measured-toxic shape: a prompt cut at the ladder rung (512, so its
    # context ends mid-prompt) beside one that finishes here.
    CUT = (512, 512)  # (extend, context) -- chunk 1 of a 543-token prompt
    WHOLE = (400, 400)  # a prompt short enough to need no cut
    RESUME = (88, 600)  # chunk 2 of that 543-token prompt, cut at 512

    @pytest.mark.parametrize("seq_idx", [0, 1])
    def test_cut_beside_whole(self, seq_idx):
        extend = [self.CUT[0], self.WHOLE[0]]
        context = [self.CUT[1], self.WHOLE[1]]
        _assert_seq_invariant(extend, context, seq_idx, label="cut+whole")

    @pytest.mark.parametrize("seq_idx", [0, 1])
    def test_cut_beside_resume(self, seq_idx):
        # The composition the isolation probe allows, and which scores clean.
        extend = [self.CUT[0], self.RESUME[0]]
        context = [self.CUT[1], self.RESUME[1]]
        _assert_seq_invariant(extend, context, seq_idx, label="cut+resume")

    def test_order_does_not_matter(self):
        """Same two sequences, swapped: each still owns the same rows."""
        a = _plans([self.CUT[0], self.WHOLE[0]], [self.CUT[1], self.WHOLE[1]])
        b = _plans([self.WHOLE[0], self.CUT[0]], [self.WHOLE[1], self.CUT[1]])
        for ratio, _ in RATIOS_OVERLAP:
            for kind in ("compress", "write"):
                cut_first = _rows_for_seq(
                    getattr(a[ratio], f"{kind}_plan_gpu"),
                    getattr(a[ratio], f"num_{kind}"),
                    np.asarray([self.CUT[0], self.WHOLE[0]]),
                    0,
                )
                cut_second = _rows_for_seq(
                    getattr(b[ratio], f"{kind}_plan_gpu"),
                    getattr(b[ratio], f"num_{kind}"),
                    np.asarray([self.WHOLE[0], self.CUT[0]]),
                    1,
                )
                assert np.array_equal(cut_first, cut_second), (
                    f"ratio={ratio} {kind}: the cut sequence's rows depend on "
                    f"its slot in the batch"
                )

    @pytest.mark.parametrize("n_short", [1, 4, 16])
    def test_one_cut_among_many_whole(self, n_short):
        """Scale the batch the way the scheduler does — the loss grew with the
        number of batch-mates, so a single short partner is not enough."""
        extend = [self.CUT[0]] + [self.WHOLE[0]] * n_short
        context = [self.CUT[1]] + [self.WHOLE[1]] * n_short
        _assert_seq_invariant(extend, context, 0, label=f"cut+{n_short}xwhole")

    def test_ragged_lengths_like_gsm8k(self):
        """The real distribution: prompts 289..922, the >=512 ones cut at 512."""
        lens = [289, 425, 511, 512, 512, 512, 543, 681, 922]
        extend = [min(n, 512) for n in lens]
        context = list(extend)  # every sequence's context ends at this chunk
        for i in range(len(lens)):
            _assert_seq_invariant(extend, context, i, label="gsm8k-shaped")
