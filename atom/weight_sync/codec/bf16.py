# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Lossless codecs for a flat, packed BF16 checkpoint bucket.

The caller owns publication/ACK and the transport. No model or rank knowledge
here. Decode into independent storage: loaders may transform the result in place.
"""

import torch

from . import gap12d4

ADDITIVE = ("gap_delta", "gap12d4")
PROFILES = ("index32", "bitmap", "auto", "compact", *ADDITIVE)


def _words(data):
    if data.dtype != torch.uint8 or data.ndim != 1 or not data.is_contiguous():
        raise ValueError("expected flat contiguous byte buffer")
    return data.view(torch.int16)


def _pack_gaps(indices, words, old):
    # Store gap minus one. The first position is relative to a virtual -1.
    gaps = torch.diff(indices, prepend=indices.new_full((1,), -1)) - 1
    delta = words[indices] - old[indices]  # modulo 2**16, even across sign
    large_gap = gaps >= 255
    large_delta = (delta < -127) | (delta > 127)
    count = indices.new_full((1,), indices.numel(), dtype=torch.int32)
    return torch.cat(
        (
            count.view(torch.uint8),
            gaps.clamp_max(255).byte(),
            delta.masked_fill(large_delta, -128).byte(),
            gaps[large_gap].int().view(torch.uint8),
            delta[large_delta].view(torch.uint8),
        )
    )


def _unpack_gaps(data, n):
    if data.numel() < 6:
        raise ValueError("truncated gap header")
    k = int(data[:4].view(torch.int32).item())
    if k <= 0 or 4 + 2 * k > data.numel():
        raise ValueError("invalid gap count")
    gaps = data[4 : 4 + k].long()
    delta = data[4 + k : 4 + 2 * k].view(torch.int8).short()
    if data.numel() == 4 + 2 * k:
        # No escape payload. Avoid two synchronizing nonzero calls, but
        # still reject missing escape values and out-of-range positions.
        indices = (gaps + 1).cumsum(0) - 1
        if ((gaps == 255) | (delta == -128)).any() | (indices[-1] >= n):
            raise ValueError("missing gap escape or invalid position")
        return indices, delta
    long_pos = (gaps == 255).nonzero(as_tuple=True)[0]
    wide_pos = (delta == -128).nonzero(as_tuple=True)[0]
    start = 4 + 2 * k
    stop = start + 4 * long_pos.numel()
    if stop + 2 * wide_pos.numel() != data.numel():
        raise ValueError("truncated or trailing escape values")
    gaps[long_pos] = data[start:stop].clone().view(torch.int32).long()
    delta[wide_pos] = data[stop:].clone().view(torch.int16)
    indices = (gaps + 1).cumsum(0) - 1
    if (gaps < 0).any() or indices[-1] >= n:
        raise ValueError("invalid gap positions")
    return indices, delta


def encode(current, previous, profile):
    """Return (mode, bytes). Empty updates have a one-byte wire token."""
    if profile not in PROFILES:
        raise ValueError(f"unknown weight codec {profile!r}")
    words = _words(current)
    n = words.numel()
    if previous is None or n > 2**31 - 1:
        return "full", current
    old = _words(previous)
    if words.shape != old.shape or words.device != old.device:
        raise ValueError("incompatible BF16 baseline")
    if words.is_cuda and n >= 1 << 20 and profile != "gap_delta":
        from .compaction import compact

        return compact(current, previous, profile)
    mask = words != old
    indices = torch.nonzero(mask, as_tuple=True)[0]
    k = indices.numel()
    if not k:
        return "skip", current.new_zeros(1)
    if profile == "gap_delta" and 4 + 2 * k < 2 * n:
        packed = _pack_gaps(indices, words, _words(previous))
        if packed.numel() < current.numel():
            return "gap_delta", packed
        return "full", current
    bitmap_bytes = (n + 7) // 8
    bitmap = profile == "bitmap" or (
        profile in ("auto", "compact") and bitmap_bytes < 4 * k
    )
    if profile == "gap12d4" or (profile == "compact" and not bitmap):
        if 4 + 2 * k >= 2 * n:
            return "full", current
        return gap12d4.select(profile, indices, words[indices], old, current)
    if 2 * k + (bitmap_bytes if bitmap else 4 * k) >= 2 * n:
        return "full", current
    values = words[indices].view(torch.uint8)
    if bitmap:
        bits = torch.nn.functional.pad(mask, (0, -n % 8)).view(-1, 8)
        shifts = torch.arange(8, device=current.device, dtype=torch.uint8)
        packed = (bits.to(torch.uint8) << shifts).sum(1, dtype=torch.uint8)
        return "bitmap", torch.cat((packed, values))
    return "index32", torch.cat((indices.int().view(torch.uint8), values))


def decode(mode, data, previous):
    if mode == "full":
        _words(data)
        return data
    if previous is None:
        raise ValueError("missing delta baseline")
    output = previous.clone()
    words = _words(output)
    indices, values = decode_sparse(mode, data, words.numel())
    if indices.numel():
        words[indices] = words[indices] + values if mode in ADDITIVE else values
    return output


def decode_sparse(mode, data, n):
    """Sorted checkpoint positions and int16 absolute words or modular deltas."""
    if mode == "skip":
        if data.numel() != 1 or data.item():
            raise ValueError("bad skip token")
        return data.new_empty(0, dtype=torch.long), data.new_empty(0, dtype=torch.int16)
    size = data.numel()
    if size >= n * 2:
        raise ValueError("oversize delta")
    if mode == "gap12d4":
        return gap12d4.unpack(data, n)
    if mode == "gap_delta":
        return _unpack_gaps(data, n)
    if mode == "index32":
        if not size or size % 6:
            raise ValueError("invalid index32 payload")
        split = size // 6 * 4
        indices = data[:split].view(torch.int32).long()
        if not (
            (indices[0] >= 0) & (indices[-1] < n) & (indices[1:] > indices[:-1]).all()
        ):
            raise ValueError("invalid delta indices")
    elif mode == "bitmap":
        split = (n + 7) // 8
        shifts = torch.arange(8, device=data.device, dtype=torch.uint8)
        bits = ((data[:split, None] >> shifts) & 1).flatten()
        indices = bits.nonzero(as_tuple=True)[0]
        if not indices.numel() or indices[-1] >= n:
            raise ValueError("invalid bitmap padding or empty bitmap")
    else:
        raise ValueError(f"unknown delta mode {mode!r}")
    if size - split != 2 * indices.numel():
        raise ValueError("delta count mismatch")
    # Bitmap length can be odd, so realign the BF16 payload.
    return indices, data[split:].clone().view(torch.int16)
