# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""A BF16 weight in 12 bits a value, lossless, laid out for ``nf12.hip``.

Eight neighbours along K make a group of 12 bytes instead of 16: their low bytes L0 and
L1 as they are, and a word M with the sign and half the exponent offset of each. A row of
the weight has one exponent base B: a value fits when its exponent is in [2 B, 2 B + 15],
and its high byte is then its sign and B plus half the offset. A group with a value that
does not fit, or whose M would be 0, is kept as its 16 bytes of BF16: its M is 0 and its
L0 is their place in the list of the workgroup that multiplies them.

`encode` depends on the weight alone. `bind` makes the lists for the way a kernel splits
columns and K, and may be called again for another split. `decode` gives the weight back,
bit for bit.
"""

from typing import NamedTuple

import torch

GROUP = 8
BLOCK = 64  # values along K of a block of a strip of four rows, 384 bytes
UNIT = 4  # columns of the product: the grain of the bands
ROOM = 512  # of the kernel for a workgroup's list (its LST), in entries of 16 bytes
CHUNK_BYTES = 128 << 20  # of BF16 worked on at a time, for the size of the temporaries


class Encoded(NamedTuple):
    """A strip's block is 24 chunks of 16 bytes, six a row (`_places`)."""

    packed: torch.Tensor  # int32 [N / 4, K / 64, 24, 4]
    base: torch.Tensor  # uint8 [N]
    row: torch.Tensor  # int64 [kept groups]: where they lie, by row, then K
    group: torch.Tensor  # int64 [kept groups]
    kept: torch.Tensor  # int32 [kept groups, 4]: their BF16 values

    @property
    def shape(self) -> tuple[int, int]:
        return self.packed.size(0) * 4, self.packed.size(1) * BLOCK


class Bound(NamedTuple):
    """The lists of the workgroups: the bases of a band's rows, a byte each, then the
    kept groups of its chunk of K."""

    list: torch.Tensor  # int32 [bands * chunks, cap, 4]
    cap: int


def _chunks(rows: int, k: int) -> list[tuple[int, int]]:
    """Rows to work on at a time, whole rounds of `_places`."""
    step = max(16, CHUNK_BYTES // (2 * k) // 16 * 16)
    return [(a, min(a + step, rows)) for a in range(0, rows, step)]


def _bytes(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The low and the high bytes of the values, uint8 [rows, groups, 8] each."""
    pairs = weight.view(torch.uint8).view(weight.size(0), -1, GROUP, 2)
    return pairs.unbind(-1)


def _places(strips: int, device) -> torch.Tensor:
    """Where in a strip's block the six chunks of its four rows lie, int64 [strips, 24].

    Of a row, chunk c < 4 has L0 and L1 of group c, then of group c + 4: what a lane
    multiplies in the two steps of a block. Chunk 4 + h has M of 2 h, 2 h + 4, 2 h + 1
    and 2 h + 5. A loader copies a strip in order, and 16 lanes that read the same chunk
    of 16 rows then hit all banks of LDS."""
    strip = torch.arange(4, device=device)[:, None, None]
    row = torch.arange(4, device=device)[:, None]
    chunk = torch.arange(6, device=device)
    low, meta = 4 * (chunk ^ strip), 16 + 4 * ((chunk - 4) ^ (strip >> 1))
    place = (torch.where(chunk < 4, low, meta) + row).flatten(1)
    return place[torch.arange(strips, device=device) % 4]


def bases(weight: torch.Tensor) -> torch.Tensor:
    """For each row the smallest B that keeps the fewest groups in BF16, uint8 [N]."""
    n, k = weight.shape
    low = torch.empty((n, k // GROUP), dtype=torch.uint8, device=weight.device)
    high = torch.empty_like(low)
    for a, b in _chunks(n, k):
        half = _bytes(weight[a:b])[1] & 0x7F  # an exponent without its last bit
        low[a:b], high[a:b] = half.amin(-1), half.amax(-1)  # to lie in B .. B + 7
    first, last = max(0, int(low.amin()) - 7), min(120, int(high.amax()))
    base = torch.zeros(n, dtype=torch.uint8, device=weight.device)
    fewest = torch.full((n,), k, dtype=torch.int64, device=weight.device)
    for b in range(first, last + 1):
        outside = ((low < b) | (high > b + 7)).sum(1)
        base = torch.where(outside < fewest, b, base)
        fewest = torch.minimum(outside, fewest)
    return base


def encode(weight: torch.Tensor) -> Encoded:
    """``weight`` [N, K] BF16, contiguous, N a multiple of 4 and K of 64."""
    n, k = weight.shape
    if weight.dtype != torch.bfloat16 or n % 4 or k % BLOCK:
        raise ValueError(f"no 12-bit form of {weight.dtype} {tuple(weight.shape)}")
    device = weight.device
    packed = torch.empty((n // 4, k // BLOCK, 24, 4), dtype=torch.int32, device=device)
    outside = torch.empty((n, k // GROUP), dtype=torch.bool, device=device)
    base = bases(weight)
    for a, b in _chunks(n, k):
        low, high = _bytes(weight[a:b])
        sign, half = high & 0x80, (high & 0x7F) - base[a:b, None, None]  # wraps below B
        # Byte j of M: bit 7 and bits 0-2 are value j's, bits 4-6 value j + 4's, whose
        # sign is bit 3 of the next byte. The word rotated by 4 then has them in place.
        m = sign[..., :4] | half[..., :4] | half[..., 4:] << 4
        m |= sign[..., 4:].roll(1, -1) >> 4
        outside[a:b] = (half > 7).any(-1) | (m == 0).all(-1)
        fits = ~outside[a:b, :, None]
        lines = [
            t.view(b - a, -1, 2, 4, t.size(-1)).transpose(2, 3).flatten(2)
            for t in (low * fits, m * fits)
        ]
        lines = torch.cat(lines, -1).view(torch.int32).view(-1, 4, k // BLOCK, 6, 4)
        order = _places((b - a) // 4, device).argsort(1)[:, None, :, None]
        chunks = lines.transpose(1, 2).flatten(2, 3).take_along_dim(order, 2)
        packed[a // 4 : b // 4] = chunks
    row, group = outside.nonzero(as_tuple=True)
    kept = weight.view(torch.int32).view(n, -1, 4)[row, group]
    return Encoded(packed, base, row, group, kept)


def edges(n: int, bands: int) -> torch.Tensor:
    """First column of each band, and the end: the split of ``nf12.hip``."""
    return torch.tensor([b * (n // UNIT) // bands * UNIT for b in range(bands + 1)])


def bind(encoded: Encoded, bands: int, chunks: int) -> Bound | None:
    """The lists for ``bands`` bands of columns and ``chunks`` chunks of K, or None where
    one is longer than the kernel has room for: such a weight stays BF16. Writes the
    places of the kept groups, bytes into a list, in ``encoded.packed``."""
    (n, k), device = encoded.shape, encoded.packed.device
    row, group = encoded.row, encoded.group
    edge = edges(n, bands).to(device)
    widest = int((edge[1:] - edge[:-1]).max())
    head = -(-widest // 16)
    band = torch.searchsorted(edge, row, right=True) - 1
    owner = band * chunks + group // (k // GROUP // chunks)
    count = torch.bincount(owner, minlength=bands * chunks)
    cap = head + int(count.max())
    if cap > ROOM:
        return None
    order = owner.argsort(stable=True)
    first = count.cumsum(0) - count
    place = torch.empty_like(owner)
    place[order] = torch.arange(len(owner), device=device) - first[owner[order]] + head
    lists = torch.zeros((bands, chunks, cap, 4), dtype=torch.int32, device=device)
    column = edge[:-1, None] + torch.arange(head * 16, device=device)
    base = encoded.base[column.clamp(max=n - 1)] * (column < edge[1:, None])
    lists[:, :, :head] = base.view(torch.int32).view(bands, 1, head, 4)
    lists = lists.flatten(0, 1)
    lists[owner, place] = encoded.kept
    strip, c = row // 4, group % GROUP
    chunk = _places(4, device)[strip % 4, row % 4 * 6 + c % 4]
    encoded.packed[strip, group // GROUP, chunk, c // 4 * 2] = (place * 16).int()
    return Bound(lists, cap)


def decode(encoded: Encoded) -> torch.Tensor:
    """The weight again. No shape depends on a value, so a capture can record it."""
    n, k = encoded.shape
    size = {"dtype": torch.bfloat16, "device": encoded.packed.device}
    weight = torch.empty((n, k), **size)
    for a, b in _chunks(n, k):
        place = _places((b - a) // 4, weight.device)[:, None, :, None]
        chunks = encoded.packed[a // 4 : b // 4].take_along_dim(place, 2)
        lines = chunks.unflatten(2, (4, 6)).transpose(1, 2).contiguous()
        low, m = lines.view(torch.uint8).view(b - a, -1, 96).split([64, 32], -1)
        low, m = (
            t.reshape(b - a, -1, 4, 2, t.size(-1) // GROUP).transpose(2, 3)
            for t in (low, m)
        )
        base = encoded.base[a:b, None, None, None, None]
        rotated = m >> 4 | m.roll(-1, -1) << 4
        high = torch.cat([(m & 0x87) + base, (rotated & 0x87) + base], -1)
        values = torch.stack([low, high], -1).view(b - a, -1)
        weight.view(torch.uint8)[a:b] = values
    weight.view(torch.int32).view(n, -1, 4)[encoded.row, encoded.group] = encoded.kept
    return weight
