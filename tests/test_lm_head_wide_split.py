# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""ATOM_LM_HEAD_WIDE_SPLIT: the replicated head at 193..384 rows as two launches
of the wide kernel. CPU only: the launch, the device and the layout checks
(`_common`) are stubbed."""

import pytest
import torch

from atom.model_ops import lm_head_stream as lhs

HEAD = lhs.SPLIT_SHAPE


@pytest.fixture
def launches(monkeypatch):
    """The rows of each launch; a launch writes its rows' first column."""
    calls = []

    def launch(x, w, out):
        calls.append(x.shape[0])
        out.copy_(x[:, :1].expand_as(out))
        return True

    monkeypatch.setattr(lhs, "_common", lambda x, w, bias: True)
    monkeypatch.setattr(lhs, "_cus", lambda dev: 256)
    monkeypatch.setattr(lhs, "_load_wide", lambda: object())
    monkeypatch.setattr(lhs, "_launch_wide", launch)
    monkeypatch.setenv("ATOM_LM_HEAD_WIDE_SPLIT", "1")
    return calls


def _head(rows, shape=HEAD):
    x = torch.arange(rows, dtype=torch.bfloat16).view(rows, 1).expand(rows, 4)
    return x, torch.empty(shape, device="meta")


@pytest.mark.parametrize("rows", [193, 196, 224, 252, 256, 383, 384])
def test_two_launches_cover_every_row_once(launches, monkeypatch, rows):
    monkeypatch.setattr(lhs, "WIDE_ROWS", (1, 192))
    x = torch.arange(rows, dtype=torch.bfloat16).view(rows, 1).expand(rows, 4)
    w = torch.empty(16, 1).expand(16, 4)
    out = lhs._mm_wide_split(x, w)
    assert len(launches) == 2 and sum(launches) == rows
    assert launches[0] % 16 == 0 and max(launches) <= 192
    assert torch.equal(out, x[:, :1].expand(rows, 16))


def test_the_range_the_shape_and_the_switch(launches, monkeypatch):
    def served(rows, shape=HEAD):
        return lhs._wide_split(*_head(rows, shape), None)

    assert [served(r) for r in (192, 193, 384, 385)] == [False, True, True, False]
    assert not served(256, (25008, 6144)) and not served(256, (50016, 6144))
    monkeypatch.setenv("ATOM_LM_HEAD_WIDE_SPLIT", "0")
    assert not served(256)
    monkeypatch.delenv("ATOM_LM_HEAD_WIDE_SPLIT")
    assert not served(256)


def test_up_to_192_rows_stays_one_launch(launches):
    x, _ = _head(192)
    assert lhs._mm_wide(x, torch.empty(16, 4)) is not None
    assert launches == [192]


def test_a_refused_launch_leaves_the_head_to_tgemm(launches, monkeypatch):
    monkeypatch.setattr(lhs, "_launch_wide", lambda x, w, out: False)
    x, _ = _head(224)
    assert lhs._mm_wide_split(x, torch.empty(16, 4)) is None
