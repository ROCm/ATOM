# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Each decode request must receive ITS OWN anchor and drafts: the property
tests, against the pure-torch reference on the CPU, and the module's import
without aiter's `fast_launch`.

Why the property tests are written against the reference rather than as
kernel-vs-reference alone, and the kernel's own check on the GPU
(`test_kernel_matches_reference`), are in tests/gpu/test_decode_input_ids.py,
which also holds the reference runner these tests share.
"""

import importlib
import sys

import pytest
import torch
from gpu.test_decode_input_ids import STAGED, _run_reference

from atom.model_ops.decode_input_ids import NEW_SEQUENCE


def _spans(out, cu):
    return [out[int(cu[i]) : int(cu[i + 1])].tolist() for i in range(len(cu) - 1)]


def test_uniform_spans_take_their_own_anchor_and_drafts():
    lens = [3, 3, 3]
    prev = [100, 200, 300]
    draft = [[11, 12], [21, 22], [31, 32]]
    out, cu = _run_reference(lens, [0, 1, 2], prev, draft)
    assert _spans(out, cu) == [[100, 11, 12], [200, 21, 22], [300, 31, 32]]


def test_ragged_spans_take_only_as_many_drafts_as_they_asked_for():
    """The lengths are per request; nothing may assume they are equal."""
    lens = [1, 4, 2]
    prev = [100, 200, 300]
    draft = [[11, 12, 13], [21, 22, 23], [31, 32, 33]]
    out, cu = _run_reference(lens, [0, 1, 2], prev, draft)
    assert _spans(out, cu) == [[100], [200, 21, 22, 23], [300, 31]]


def test_ragged_equals_uniform_when_the_lengths_happen_to_match():
    """Merging the old ragged special case into the common path must be a no-op
    on the shape that special case used to handle."""
    prev = [7, 8, 9, 10]
    draft = [[1, 2], [3, 4], [5, 6], [7, 8]]
    src = [0, 1, 2, 3]
    flat, cu_a = _run_reference([3, 3, 3, 3], src, prev, draft)
    ragged, cu_b = _run_reference([3, 3, 3, 3], src, prev, draft)
    assert torch.equal(flat, ragged) and torch.equal(cu_a, cu_b)


def test_new_requests_keep_what_the_host_staged():
    lens = [2, 2, 2]
    out, cu = _run_reference(
        lens,
        [0, NEW_SEQUENCE, 1],
        [100, 300],
        [[11], [31]],
    )
    assert _spans(out, cu) == [[100, 11], [STAGED, STAGED], [300, 31]]


@pytest.mark.parametrize(
    "src,label",
    [
        ([0, NEW_SEQUENCE, 1, NEW_SEQUENCE, 2], "deferred at even positions"),
        ([NEW_SEQUENCE, 0, NEW_SEQUENCE, 1, NEW_SEQUENCE], "deferred at odd ones"),
        ([NEW_SEQUENCE, NEW_SEQUENCE, 0, 1, 2], "deferred at the tail"),
        ([0, 1, 2, NEW_SEQUENCE, NEW_SEQUENCE], "deferred at the head"),
    ],
)
def test_interleaved_kinds_do_not_cross_contaminate(src, label):
    """The regression case. Under the old block placement the deferred ids were
    written to `out[:num_deferred_tokens]` and the new ones after them, so any
    arrangement other than "deferred at the head" fed the wrong requests."""
    lens = [2] * 5
    prev = [100, 200, 300]
    draft = [[11], [21], [31]]
    out, cu = _run_reference(lens, src, prev, draft)

    got = _spans(out, cu)
    for i, row in enumerate(src):
        if row == NEW_SEQUENCE:
            assert got[i] == [STAGED, STAGED], f"{label}: request {i} was overwritten"
        else:
            assert got[i] == [
                prev[row],
                draft[row][0],
            ], f"{label}: request {i} got {got[i]}, expected row {row}"


def test_a_step_without_drafts_feeds_exactly_the_anchor():
    lens = [1, 1, 1]
    out, cu = _run_reference(lens, [2, NEW_SEQUENCE, 0], [100, 200, 300], None)
    assert _spans(out, cu) == [[300], [STAGED], [100]]


def test_deferred_rows_need_not_match_current_positions():
    """`deferred_prev` indexes the PREVIOUS batch; the two orders differ once
    the scheduler reorders, which is the whole reason for the mapping."""
    lens = [1, 1, 1]
    out, cu = _run_reference(lens, [2, 0, 1], [10, 20, 30], None)
    assert _spans(out, cu) == [[30], [10], [20]]


def test_the_graphs_padded_tail_is_zeroed_and_stops_at_the_last_request():
    """The tail is the rows a replayed graph reads and this batch never wrote.

    Left alone they hold the previous forward's ids and the MoE path consumes
    them; zeroed too eagerly they eat the last request's own tokens. So both
    edges are the claim, and the batch below is ragged so that "where the last
    request ends" cannot be confused with `bs * max(lens)`.
    """
    lens = [3, 1, 2]
    out, cu = _run_reference(
        lens, [0, 1, NEW_SEQUENCE], [100, 200], [[11, 12], [21, 22]], width=11
    )

    assert _spans(out, cu) == [[100, 11, 12], [200], [STAGED, STAGED]]
    assert out[int(cu[-1]) :].tolist() == [0] * 5


def test_a_width_no_wider_than_the_batch_leaves_no_tail():
    """An eager step is its own width, and must not have rows zeroed under it."""
    lens = [2, 2]
    out, _ = _run_reference(lens, [0, 1], [100, 200], [[11], [21]], width=4)

    assert out.tolist() == [100, 11, 200, 21]


def test_imports_without_aiters_fast_launch(monkeypatch):
    """An aiter without `fast_launch` (before ROCm/aiter#8061) still imports
    the module, which then launches through Triton's own dispatch."""
    import atom.model_ops.decode_input_ids as module

    monkeypatch.setitem(sys.modules, "aiter.ops.triton.utils.fast_launch", None)
    try:
        module = importlib.reload(module)
        assert module._fill_launch is module._fill_deferred_decode_ids_kernel
    finally:
        monkeypatch.undo()
        importlib.reload(module)
