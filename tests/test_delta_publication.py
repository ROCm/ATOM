# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from aiter_stub import stubbed_aiter

with stubbed_aiter():
    from atom.rollout.initial_check import InitialCheck
    from atom.weight_sync.codec import decode, encode
    from atom.weight_sync.publication import Publication


@pytest.mark.parametrize("codec", ["index32", "bitmap", "auto", "gap_delta"])
@pytest.mark.parametrize("size", [1, 8, 65, 1025])
def test_three_updates(codec, size):
    entries = [{"name": "q", "dtype": "bfloat16", "shape": [size]}]
    a = torch.zeros(size, dtype=torch.int16)
    tx = rx = None
    for version, count in enumerate([0, 1, size // 8, 0, size], 1):
        a[:count] ^= -1  # includes BF16 NaNs
        sender, receiver = Publication(version, tx), Publication(version, rx)
        frame, wire = sender.pack(entries, a.view(torch.uint8).clone(), codec)
        _, got = receiver.unpack(frame, wire.clone())
        assert torch.equal(got.view(torch.int16), a)
        got.zero_()  # the loader must not alias the baseline
        tx, rx = sender.pending, receiver.pending


def test_gap_delta_escapes_and_wraparound():
    a = torch.zeros(2049, dtype=torch.int16)
    a[0] = 32767
    b = a.clone()
    b[[0, 1, 400, 1900, 2048]] = torch.tensor(
        [-32768, -128, 127, 128, -30000], dtype=torch.int16
    )
    old, new = a.view(torch.uint8), b.view(torch.uint8)
    mode, wire = encode(new, old, "gap_delta")
    assert mode == "gap_delta"
    assert torch.equal(decode(mode, wire, old), new)
    with pytest.raises(ValueError, match="escape"):
        decode(mode, wire[:-1], old)


@pytest.mark.parametrize("offset,marker", [(4, 255), (5, 128), (4, 64)])
def test_gap_delta_missing_escape_or_out_of_bounds(offset, marker):
    old = torch.zeros(128, dtype=torch.uint8)
    new = old.clone()
    new[0] = 1
    mode, data = encode(new, old, "gap_delta")
    assert mode == "gap_delta" and data.numel() == 6
    data[offset] = marker
    with pytest.raises(ValueError):
        decode(mode, data, old)


def test_corrupt_and_stale():
    old = torch.zeros(512, dtype=torch.uint8)
    new = old.clone()
    new[0] = 1
    new[10] = 2
    mode, wire = encode(new, old, "index32")
    assert mode == "index32"
    wire[:4].fill_(255)
    with pytest.raises(ValueError, match="indices"):
        decode(mode, wire, old)
    with pytest.raises(ValueError, match="count"):
        decode("bitmap", torch.ones(33, dtype=torch.uint8), old)
    tx = Publication(1)
    entries = [{"dtype": "bfloat16"}]
    tx.pack(entries, old, "auto")
    frame, wire = Publication(2, tx.pending).pack(entries, new, "auto")
    with pytest.raises(ValueError, match="version"):
        Publication(2).unpack(frame, wire)


@pytest.mark.parametrize("omit_zero", [False, True])
def test_initial_check(omit_zero):
    params = {"weight": torch.zeros(4, dtype=torch.bfloat16)}
    check = InitialCheck(params)
    check.reset(params, lambda _: None)
    params["weight"][:3 if omit_zero else 4].zero_()
    if omit_zero:
        with pytest.raises(RuntimeError, match="weight mismatch"):
            check.verify(params)
    else:
        check.verify(params)
        assert check.state == "passed"
