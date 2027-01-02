# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Count, packed gap/delta pairs, then independent int32/int16 escape streams."""

import torch


def select(profile, indices, values, old, current):
    indices = indices.int()
    gaps = torch.diff(indices, prepend=indices.new_full((1,), -1))
    delta = values - old[indices]  # int16 subtraction wraps, including NaN bits
    long = (gaps > 4095).nonzero(as_tuple=True)[0]
    wide = ((delta > 7) | (delta < -7)).nonzero(as_tuple=True)[0]
    codes = ((gaps << 4) | (delta.int() & 15)).short()
    codes[long] &= 15
    codes[wide] &= -16
    count = indices.new_full((1,), indices.numel())
    packed = torch.cat(
        [x.view(torch.uint8) for x in (count, codes, gaps[long], delta[wide])]
    )
    if profile == "compact" and packed.numel() >= 6 * indices.numel():
        return "index32", torch.cat(
            (indices.view(torch.uint8), values.view(torch.uint8))
        )
    if packed.numel() < current.numel():
        return "gap12d4", packed
    return "full", current


def unpack(data, n):
    if data.numel() < 6 or data.numel() % 2:
        raise ValueError("invalid gap12d4 length")
    k = int(data[:4].view(torch.int32).item())
    end = 4 + 2 * k
    if k <= 0 or k > n or end > data.numel():
        raise ValueError("invalid gap12d4 count")
    codes = data[4:end].view(torch.int16).int()
    gaps = (codes & 65535) >> 4
    delta = (((codes + 8) & 15) - 8).short()
    long = (gaps == 0).nonzero(as_tuple=True)[0]
    wide = (delta == 0).nonzero(as_tuple=True)[0]
    split = end + 4 * long.numel()
    if split + 2 * wide.numel() != data.numel():
        raise ValueError("invalid gap12d4 escape lengths")
    # An odd number of pairs leaves the int32 stream only two-byte aligned.
    extra = data[end:split].clone().view(torch.int32)
    changes = data[split:].view(torch.int16)
    invalid = (
        (delta == -8).any()
        | (extra <= 4095).any()
        | ((changes >= -7) & (changes <= 7)).any()
    )
    gaps[long] = extra
    delta[wide] = changes
    indices = gaps.cumsum(0, dtype=torch.int64) - 1
    if invalid | (indices[-1] >= n):
        raise ValueError("invalid gap12d4 position or delta")
    return indices, delta
