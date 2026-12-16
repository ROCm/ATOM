# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2024-2026 ATOM Project Contributors

"""Each decode request must receive ITS OWN anchor and drafts.

The predecessor of `fill_deferred_decode_ids` placed the carried-over requests
and the newly admitted ones as two contiguous BLOCKS, which is only right when
the scheduler happens to order the batch that way. It does not — the two kinds
interleave — so every request could be fed a neighbour's token. End to end that
read as "chunked prefill loses accuracy", because a chunked prefill is what
lands a forward between two decode steps and makes the batch stop matching the
previous one (GSM8K 0.9098 -> 0.9484 on the fix).

This half holds `test_kernel_matches_reference`, the Triton kernel on the GPU
against the pure-torch reference, and the reference runner both halves use.
The property tests, against the reference on the CPU, and the import without
aiter's `fast_launch` are in tests/compile_only/test_decode_input_ids.py.

Deliberately NOT written as kernel-vs-reference alone: both would express the
same addressing, so a wrong contract moves them together and they still agree.
The tests that matter, the compile_only half's, state what the caller is owed —
whose token lands where — and are checked against the reference directly.
"""

import numpy as np
import pytest
import torch

from atom.model_ops.decode_input_ids import (
    NEW_SEQUENCE,
    fill_deferred_decode_ids_reference,
)

STAGED = -7  # stands in for "whatever the host staged here"; must survive


def _cu(lens):
    v = np.zeros(len(lens) + 1, dtype=np.int64)
    np.cumsum(lens, out=v[1:])
    return torch.tensor(v, dtype=torch.int32)


def _run_reference(lens, src, prev, draft, width=0):
    """Stage every slot with the sentinel, then fill the deferred spans.

    `width` is the forward's, so the buffer is allocated to it rather than to
    the batch: the sentinel has to be there for the tail to be able to keep it,
    which is what makes "the tail was zeroed" a claim and not a tautology.
    """
    cu = _cu(lens)
    out = torch.full((max(int(cu[-1]), width),), STAGED, dtype=torch.int32)
    fill_deferred_decode_ids_reference(
        out,
        cu,
        torch.tensor(src, dtype=torch.int32),
        torch.tensor(prev, dtype=torch.int32),
        None if draft is None else torch.tensor(draft, dtype=torch.int32),
        max_tokens_per_seq=int(max(lens)),
        width=width,
    )
    return out, cu


@pytest.mark.parametrize("width", [0, 37])
@pytest.mark.parametrize(
    "lens,src",
    [
        ([4, 4, 4, 4], [0, 1, 2, 3]),
        ([4, 4, 4, 4], [0, NEW_SEQUENCE, 1, NEW_SEQUENCE]),
        ([1, 3, 4, 2, 4], [0, NEW_SEQUENCE, 1, 2, NEW_SEQUENCE]),
        ([1] * 6, [5, 4, 3, 2, 1, 0]),
    ],
)
def test_kernel_matches_reference(lens, src, width):
    from atom.model_ops.decode_input_ids import fill_deferred_decode_ids

    torch.manual_seed(0)
    n_prev = max(r for r in src if r != NEW_SEQUENCE) + 1
    k = max(max(lens) - 1, 1)
    prev = torch.randint(1, 10000, (n_prev,), dtype=torch.int32)
    draft = torch.randint(1, 10000, (n_prev, k), dtype=torch.int32)
    has_draft = max(lens) > 1

    ref, cu = _run_reference(
        lens, src, prev.tolist(), draft.tolist() if has_draft else None, width=width
    )

    out = torch.full_like(ref, STAGED).cuda()
    fill_deferred_decode_ids(
        out,
        cu.cuda(),
        torch.tensor(src, dtype=torch.int32).cuda(),
        prev.cuda(),
        draft.cuda() if has_draft else None,
        max_tokens_per_seq=int(max(lens)),
        width=width,
    )
    torch.cuda.synchronize()
    assert (ref != STAGED).any(), "every span was left staged; the case proves nothing"
    assert torch.equal(
        out.cpu(), ref
    ), f"kernel != reference\nref={ref}\ngot={out.cpu()}"
