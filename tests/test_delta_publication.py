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


@pytest.mark.parametrize(
    "codec", ["index32", "bitmap", "auto", "gap_delta", "gap12d4", "compact"]
)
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
    params["weight"][: 3 if omit_zero else 4].zero_()
    if omit_zero:
        with pytest.raises(RuntimeError, match="weight mismatch"):
            check.verify(params)
    else:
        check.verify(params)
        assert check.state == "passed"


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="GPU required"
            ),
        ),
    ],
)
@pytest.mark.parametrize("codec", ["gap12d4", "compact"])
def test_independent_escapes_and_wrapping(codec, device):
    n = (1 << 20) + 1
    old = torch.zeros(n, dtype=torch.int16, device=device)
    old[0] = 32767
    new = old.clone()
    pos = [0, 4095, 8191, 8192, 8193, 8194, n - 1]
    new[pos] = new.new_tensor([-32768, -7, 7, -8, 8, -32768, 310])
    mode, wire = encode(new.view(torch.uint8), old.view(torch.uint8), codec)
    assert mode == "gap12d4"
    assert wire.numel() == 4 + 14 + 2 * 4 + 4 * 2
    assert torch.equal(decode(mode, wire, old.view(torch.uint8)).view(torch.int16), new)
    assert encode(new.view(torch.uint8), new.view(torch.uint8), codec)[0] == "skip"
    assert (
        encode((old + 1).view(torch.uint8), old.view(torch.uint8), codec)[0] == "full"
    )


@pytest.mark.parametrize(
    "words",
    [
        [0, 0, 17],
        [1, 0, 24],
        [1, 0, 1],
        [1, 0, 16],
        [1, 0, 17, 0],
        [1, 0, 1, -1, -1],
        [1, 0, 1, 20, 0],
        [1, 0, 16, 7],
        [1, 0, 1617],
    ],
)
def test_gap12d4_invalid_frame(words):
    wire = torch.tensor(words, dtype=torch.int16).view(torch.uint8)
    with pytest.raises(ValueError):
        decode("gap12d4", wire, torch.zeros(200, dtype=torch.uint8))


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="GPU required"
            ),
        ),
    ],
)
def test_compact_fallbacks(device):
    old = torch.zeros(1 << 20, dtype=torch.int16, device=device)
    for stride, change, expected in (
        (5000, 90, "index32"),
        (65, -3, "gap12d4"),
        (13, 2, "bitmap"),
        (1, 4, "full"),
    ):
        new = old.clone()
        new[::stride] = change
        mode, data = encode(new.view(torch.uint8), old.view(torch.uint8), "compact")
        assert mode == expected
        assert torch.equal(
            decode(mode, data, old.view(torch.uint8)).view(torch.int16), new
        )
