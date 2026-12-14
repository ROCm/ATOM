# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""`_tensor_digest`: the sync check's per-tensor digest, computed on the device."""

import torch

from atom.rollout.weight_updater import _tensor_digest


def test_every_single_bit_flip_shows():
    base = torch.arange(24, dtype=torch.uint8)
    reference = _tensor_digest(base)
    for byte in range(base.numel()):
        for bit in range(8):
            flipped = base.clone()
            flipped[byte] ^= 1 << bit
            assert _tensor_digest(flipped) != reference, (byte, bit)


def test_a_byte_count_not_a_multiple_of_eight_is_padded_not_dropped():
    base = torch.ones(13, dtype=torch.uint8)
    flipped = base.clone()
    flipped[-1] ^= 0x80
    assert _tensor_digest(flipped) != _tensor_digest(base)


def test_chunking_does_not_change_the_digest():
    value = torch.randn(1000, dtype=torch.float32)
    assert _tensor_digest(value, chunk_words=7) == _tensor_digest(value)


def test_swapping_two_words_shows():
    value = torch.arange(16, dtype=torch.int64)
    swapped = value.clone()
    swapped[[3, 11]] = swapped[[11, 3]]
    assert _tensor_digest(swapped) != _tensor_digest(value)


def test_dtype_and_shape_are_part_of_it():
    value = torch.zeros(8, dtype=torch.float32)
    assert _tensor_digest(value) != _tensor_digest(value.view(torch.int32))
    assert _tensor_digest(value) != _tensor_digest(value.view(2, 4))


def test_an_fp8_tensor_digests():
    value = torch.randn(64).to(torch.float8_e4m3fn)
    flipped = value.clone()
    flipped.view(torch.uint8)[5] ^= 1
    assert _tensor_digest(flipped) != _tensor_digest(value)


def test_an_empty_tensor_digests_by_dtype_and_shape():
    assert _tensor_digest(torch.empty(0, 4)) != _tensor_digest(torch.empty(4, 0))
