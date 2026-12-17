# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""`upload_numpy` picks a transfer route by size, and the size that matters.

The helper exists because a pageable host-to-device copy larger than the
driver's staging buffer stops being a hand-off: the host waits for it, on the
current stream, behind everything already queued. Under that size it costs the
same as anything else and allocates nothing.

Held here: the bytes arrive whichever branch runs, on either side of the
limit. Which branch a size takes is held by `tests/test_upload_numpy_route.py`
without a GPU -- a test that only checked correctness would pass just as well
against a helper that always took one branch. The driver behaviour the limit
rests on (a pageable copy past it waits for the queue, a pinned one does not)
is the hardware's, not this helper's, and varies with the host; it is stated
in `upload_numpy`'s comments rather than asserted on every CI runner.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from atom.utils import _PAGEABLE_H2D_LIMIT, upload_numpy

DEV = torch.device("cuda:0")


def _arr(nbytes, dtype=np.int32):
    n = nbytes // np.dtype(dtype).itemsize
    return np.arange(n, dtype=dtype) % 30011


@pytest.mark.parametrize(
    "nbytes",
    [4, 4096, _PAGEABLE_H2D_LIMIT - 4, _PAGEABLE_H2D_LIMIT, _PAGEABLE_H2D_LIMIT * 3],
    ids=["tiny", "4k", "just-under", "at-limit", "over"],
)
@pytest.mark.parametrize("dtype", [np.int32, np.int64, np.float32])
def test_the_bytes_arrive_on_either_side_of_the_cliff(nbytes, dtype):
    arr = _arr(nbytes, dtype)
    got = upload_numpy(arr, DEV)
    torch.cuda.synchronize()
    assert got.device.type == "cuda"
    assert np.array_equal(got.cpu().numpy(), arr)


def test_a_non_contiguous_source_still_arrives():
    """`from_numpy` rejects a negative stride and copies a gapped one; either
    way the caller gets the values it passed."""
    arr = np.arange(4096, dtype=np.int32).reshape(64, 64)[:, ::2].copy()
    got = upload_numpy(arr, DEV)
    torch.cuda.synchronize()
    assert np.array_equal(got.cpu().numpy(), arr)
