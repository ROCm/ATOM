# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""ATOM_DSPARK_TAP_JOIN_LAUNCH: the DSpark taps of separate buffers joined for
the context projection by one launch (`join_columns`) in place of ``torch.cat``.

- CPU: which taps it takes, that `concat_taps` asks it only with the switch on
  and only where ``torch.cat`` would copy, the start line;
- on a GPU, or on the CPU under ``TRITON_INTERPRET=1``: ``torch.cat``'s bytes.
"""

import logging
import os
import types

import pytest
import torch
from aiter_stub import atom_without_aiter
from conftest import gpu_stack_import

SWITCH = "ATOM_DSPARK_TAP_JOIN_LAUNCH"


@pytest.fixture
def mods():
    with atom_without_aiter() as load:
        yield types.SimpleNamespace(
            join=load("atom.model_ops.join_columns"),
            draft=load("atom.models.dspark_draft"),
            drafter=load("atom.spec_decode.drafter"),
        )


class _GpuBlock:
    """What `join_columns_refusal` asks a block, for one said to be on a GPU."""

    def __init__(self, like: torch.Tensor, device="cuda:0"):
        self.like, self.device = like, torch.device(device)

    def __getattr__(self, name):
        return getattr(self.like, name)


def _taps(n=5, rows=6, width=16, dtype=torch.bfloat16):
    return [torch.randn(rows, width).to(dtype) for _ in range(n)]


@pytest.mark.parametrize(
    "blocks, why",
    [
        (lambda: _taps(), None),
        (lambda: _taps(8), None),
        (lambda: [t[:3] for t in _taps()], None),  # the rows of a smaller step
        (lambda: _taps(1), "1 blocks"),
        (lambda: _taps(9), "9 blocks"),
        (lambda: [*_taps(2), _taps(1, width=8)[0]], "not matrices of one shape"),
        (lambda: [*_taps(2), _taps(1, dtype=torch.float16)[0]], "one shape and dtype"),
        (lambda: [t[None] for t in _taps(2)], "not matrices"),
        (lambda: _taps(width=18), "whole 8-byte words"),
        (lambda: [torch.randn(65).to(torch.bfloat16)[1:].view(4, 16)] * 2, "8-byte"),
        (lambda: [t[::2] for t in _taps()], "not contiguous"),
        (lambda: [t[:, :8] for t in _taps()], "not contiguous"),
    ],
)
def test_the_blocks_it_takes(mods, blocks, why):
    got = mods.join.join_columns_refusal([_GpuBlock(b) for b in blocks()])
    assert got is None if why is None else why in got


def test_blocks_of_two_devices_or_of_the_host_are_refused(mods):
    a, b = _taps(2)
    one, other = _GpuBlock(a), _GpuBlock(b, "cuda:1")
    assert "one GPU" in mods.join.join_columns_refusal([one, other])
    assert "one GPU" in mods.join.join_columns_refusal([a, b])


@pytest.mark.parametrize("switch, takes", [("1", True), ("1", False), ("0", True)])
def test_the_taps_are_joined_by_it_only_with_the_switch(
    mods, monkeypatch, switch, takes
):
    monkeypatch.setenv(SWITCH, switch)
    taps, asked = _taps(), []
    refusal = None if takes else "for the test"
    monkeypatch.setattr(mods.join, "join_columns_refusal", lambda blocks: refusal)
    monkeypatch.setattr(
        mods.join, "join_columns", lambda b: asked.append(b) or torch.cat(b, dim=-1)
    )
    got = mods.draft.DSparkDraftModel.concat_taps(taps)
    assert torch.equal(got, torch.cat(taps, dim=-1))
    assert len(asked) == (switch == "1" and takes)


def test_taps_already_joined_are_not_copied(mods, monkeypatch):
    monkeypatch.setenv(SWITCH, "1")
    monkeypatch.setattr(mods.join, "join_columns", None)
    block = torch.randn(4, 32)
    got = mods.draft.DSparkDraftModel.concat_taps([block[:, :16], block[:, 16:]])
    assert got.data_ptr() == block.data_ptr() and torch.equal(got, block)
    assert mods.draft.DSparkDraftModel.concat_taps([block]) is block


@pytest.mark.parametrize(
    "switch, buffers, line",
    [
        (
            "1",
            lambda: [_GpuBlock(b) for b in _taps()],
            "armed: 5 taps of 16 columns joined in one launch before the projection",
        ),
        ("1", _taps, "declined: torch.cat, blocks that are not on one GPU"),
        (
            "1",
            lambda: list(torch.randn(4, 32).split(16, dim=1)),
            "declined: torch.cat, the taps already share one buffer's rows",
        ),
        ("0", _taps, None),
    ],
)
def test_the_start_says_how_the_taps_are_joined(
    mods, monkeypatch, caplog, switch, buffers, line
):
    monkeypatch.setenv(SWITCH, switch)
    with caplog.at_level(logging.INFO, logger="atom"):
        mods.drafter._log_tap_join_launch(buffers())
    said = [r.getMessage() for r in caplog.records]
    assert said == ([] if line is None else [f"{SWITCH} {line}"])


DEV = "cuda" if torch.cuda.is_available() else "cpu"


@pytest.mark.skipif(
    DEV == "cpu" and os.environ.get("TRITON_INTERPRET") != "1",
    reason="needs a GPU, or TRITON_INTERPRET=1 to run on the CPU",
)
@pytest.mark.parametrize("blocks", range(2, 9))
@pytest.mark.parametrize("rows, width", [(1, 4), (3, 2048), (5, 6144), (0, 16)])
def test_the_launch_writes_torch_cats_bytes(blocks, rows, width):
    join = gpu_stack_import("atom.model_ops.join_columns")
    # any bytes, NaN patterns among them
    whole = torch.randint(-(1 << 15), 1 << 15, (blocks, rows + 1, width))
    taps = [t.to(torch.int16).view(torch.bfloat16).to(DEV)[:rows] for t in whole]
    got = join.join_columns(taps)
    want = torch.cat(taps, dim=-1)
    assert got.shape == want.shape and got.dtype == want.dtype
    assert torch.equal(got.view(torch.int16), want.view(torch.int16))
    # the rows an index names, in its order and as often
    if rows:
        index = torch.tensor([rows - 1, 0, 0, rows // 2], device=DEV)
        got = join.join_columns(taps, index).view(torch.int16)
        assert torch.equal(got, want.view(torch.int16)[index])


def test_rows_no_launch_takes_are_the_same_rows(mods):
    """`join_rows` of one block, and of blocks `join_columns` refuses: a PP relay's
    wider first block, host tensors."""
    block = torch.randn(7, 32)
    index = torch.tensor([6, 2, 2])
    parts = [block[:, :16], block[:, 16:24], block[:, 24:]]
    assert torch.equal(mods.join.join_rows(parts, index), block[index])
    assert torch.equal(mods.join.join_rows([block], index), block[index])
    concat = mods.draft.DSparkDraftModel.concat_taps
    for taps in (parts, [block], list(block.split(16, dim=1))):
        assert torch.equal(concat(taps, index), block[index])
