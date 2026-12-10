# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""ATOM_LM_HEAD_WIDE_SHARD_MAX_ROWS: the top row count the wide head serves the
DEP8 vocab shard (25008 x 6144) at; the full-vocabulary head keeps its range.
CPU only: the gate, with the device / layout checks (`_common`) stubbed."""

import pytest
import torch

from atom.model_ops import lm_head_stream as lhs


@pytest.fixture(autouse=True)
def _layout_ok(monkeypatch):
    monkeypatch.setattr(lhs, "_common", lambda x, w, bias: True)


def _served(rows, n):
    return lhs._wide(torch.empty(rows, 8), torch.empty(n, 6144), None)


@pytest.mark.parametrize(
    "top, served",
    [
        (None, {63: False, 64: True, 128: True, 192: True, 193: False}),
        ("192", {63: False, 64: True, 128: True, 192: True, 193: False}),
        ("128", {63: False, 64: True, 128: True, 129: False, 192: False}),
        ("0", {64: False, 128: False, 192: False}),
    ],
)
def test_the_dep8_shard_takes_the_switchs_top_row(monkeypatch, top, served):
    if top is None:
        monkeypatch.delenv("ATOM_LM_HEAD_WIDE_SHARD_MAX_ROWS", raising=False)
    else:
        monkeypatch.setenv("ATOM_LM_HEAD_WIDE_SHARD_MAX_ROWS", top)
    assert {r: _served(r, 25008) for r in served} == served


def test_the_full_vocabulary_head_keeps_its_range(monkeypatch):
    monkeypatch.setenv("ATOM_LM_HEAD_WIDE_SHARD_MAX_ROWS", "0")
    assert _served(1, 200064) and _served(192, 200064) and not _served(193, 200064)
    assert not _served(64, 50016)  # the DEP4 shard stays on tgemm.mm
