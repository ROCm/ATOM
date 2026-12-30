# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Which route `upload_numpy` takes at a size: pageable up to
`_PAGEABLE_H2D_LIMIT`, staged through `pin_memory()` past it, and at every size
under `ATOM_H2D_PINNED_UPLOADS`.

The GPU suite (`tests/gpu/test_upload_numpy.py`) checks the bytes arrive on
either side; a helper that always took one branch would pass that as well,
so the branch itself is held here. No GPU: `pin_memory` is replaced by a spy
that records the call and hands the tensor back, and the copy goes to the CPU.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from atom.utils import _PAGEABLE_H2D_LIMIT, upload_numpy


@pytest.fixture
def pinned_sizes(monkeypatch):
    """The byte sizes `pin_memory()` was asked to stage, in call order."""
    sizes = []
    monkeypatch.delenv("ATOM_H2D_PINNED_UPLOADS", raising=False)

    def spy(self, *args, **kwargs):
        sizes.append(self.numel() * self.element_size())
        return self

    monkeypatch.setattr(torch.Tensor, "pin_memory", spy)
    return sizes


@pytest.mark.parametrize(
    "nbytes, pinned",
    [
        (4, False),
        (_PAGEABLE_H2D_LIMIT - 4, False),
        (_PAGEABLE_H2D_LIMIT, False),
        (_PAGEABLE_H2D_LIMIT + 4, True),
        (_PAGEABLE_H2D_LIMIT * 3, True),
    ],
    ids=["tiny", "just-under", "at-limit", "just-over", "over"],
)
def test_only_an_upload_past_the_limit_is_staged_through_pinned_memory(
    pinned_sizes, nbytes, pinned
):
    arr = np.arange(nbytes // 4, dtype=np.int32)
    got = upload_numpy(arr, torch.device("cpu"))
    assert pinned_sizes == ([nbytes] if pinned else [])
    assert np.array_equal(got.numpy(), arr)


@pytest.mark.parametrize("nbytes", [4, _PAGEABLE_H2D_LIMIT, _PAGEABLE_H2D_LIMIT * 3])
def test_the_switch_stages_every_upload_through_pinned_memory(
    monkeypatch, pinned_sizes, nbytes
):
    monkeypatch.setenv("ATOM_H2D_PINNED_UPLOADS", "1")
    arr = np.arange(nbytes // 4, dtype=np.int32)
    assert np.array_equal(upload_numpy(arr, torch.device("cpu")).numpy(), arr)
    assert pinned_sizes == [nbytes]
