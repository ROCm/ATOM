# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The Markov sampling op's contract on CPU tensors, which needs the aiter stack
but no GPU: the torch body's destination and gathered row, and the checks on
shapes and ids every call passes. The fused kernel's tests are
tests/gpu/test_dspark_markov_argmax.py, whose table helpers these share.
"""

import pytest
import torch
from gpu.test_dspark_markov_argmax import _ids, _tables

from atom.model_ops.dspark_markov_argmax import (
    PREVIOUS_ID_BUFFER_BYTES,
    _torch_dspark_markov_argmax,
    check_markov_inputs,
    dspark_markov_argmax,
)


def test_torch_body_returns_the_row_it_gathered():
    """The fallback every non-CUDA caller takes, and CI's only path here."""
    base, prev, w1, w2 = _tables(5, 64, 16, "cpu")
    ids = _ids(5, "cpu")
    embed = _torch_dspark_markov_argmax(base, prev, w1, w2, ids)
    assert torch.equal(embed, w1[prev])
    assert torch.equal(ids, (base + w1[prev].float() @ w2.float().t()).argmax(-1))


def test_shapes_are_checked_against_each_other():
    base, prev, w1, w2 = _tables(5, 64, 16, "cpu")
    ids = _ids(5, "cpu")
    with pytest.raises(ValueError, match="prev_ids"):
        dspark_markov_argmax(base, prev[:-1], w1, w2, ids)
    with pytest.raises(ValueError, match="markov_w1"):
        dspark_markov_argmax(base, prev, w1[:, :-1], w2, ids)
    with pytest.raises(ValueError, match="markov_w2"):
        dspark_markov_argmax(base, prev, w1, w2[:-1], ids)
    embed = dspark_markov_argmax(base[:0], prev[:0], w1, w2, ids[:0])
    assert embed.shape == (0, 16)


def test_ids_are_rejected_at_both_ends_unless_an_id_block_could_hold_them():
    """`prev_ids` indexes a table and `out` is indexed by one, so both are ids.

    A float `prev_ids` would gather by a reinterpreted address in the kernel
    and by an index error in the fallback -- two failures for one mistake, and
    only one of them loud.
    """
    base, prev, w1, w2 = _tables(5, 64, 16, "cpu")
    with pytest.raises(ValueError, match="prev_ids"):
        dspark_markov_argmax(base, prev.float(), w1, w2, _ids(5, "cpu"))
    with pytest.raises(ValueError, match="out"):
        dspark_markov_argmax(base, prev, w1, w2, _ids(4, "cpu"))
    with pytest.raises(ValueError, match="out"):
        dspark_markov_argmax(base, prev, w1, w2, _ids(5, "cpu", torch.float32))


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_sampled_markov_previous_id_span_boundary(dtype):
    base = torch.empty((2, 1), dtype=torch.bfloat16, device="meta")
    weights = torch.empty((1, 1), dtype=torch.bfloat16, device="meta")
    out = torch.empty(2, dtype=dtype, device="meta")
    word_limit = PREVIOUS_ID_BUFFER_BYTES // out.element_size()
    fits = torch.empty_strided((2,), (word_limit - 2,), dtype=dtype, device="meta")
    too_wide = torch.empty_strided((2,), (word_limit - 1,), dtype=dtype, device="meta")

    check_markov_inputs(
        "sampled_markov", base, fits, weights, weights, out, sampled=True
    )
    with pytest.raises(ValueError, match="prev_ids must span less than 4 GiB"):
        check_markov_inputs(
            "sampled_markov", base, too_wide, weights, weights, out, sampled=True
        )
