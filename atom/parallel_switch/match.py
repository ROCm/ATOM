# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Find where a TP shard's bytes sit inside the same weight as another parallel
configuration holds it, by content.

Both sides are the weights after loading and post-load processing (quant,
shuffle, swizzle, padding), so whatever processing does, the answer is what a
byte move has to do. A shard maps to runs: (offset in the shard, offset in
the full tensor, bytes). One run is a contiguous slice (a split of the
outermost dim); many equal runs at a regular stride are an inner-dim split (a
strided gather); bytes found nowhere mean processing depends on the
parallel configuration, and a byte move alone cannot produce them.

Matching hashes fixed-size blocks on the device (sort + searchsorted), then
checks every run byte for byte.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

_MIX = 0x9E3779B97F4A7C15 - (1 << 64)  # golden-ratio odd constant, as int64


@dataclass
class ShardMatch:
    shard_bytes: int
    block: int
    runs: list[tuple[int, int, int]] = field(default_factory=list)
    unmatched_bytes: int = 0

    @property
    def kind(self) -> str:
        if self.unmatched_bytes:
            return "unmatched"
        if len(self.runs) == 1:
            return "contiguous"
        lens = {n for _, _, n in self.runs}
        strides = {b[1] - a[1] for a, b in zip(self.runs, self.runs[1:])}
        if len(lens) == 1 and len(strides) == 1:
            return "strided"
        return "runs"


def _block_hash(data: torch.Tensor, block: int) -> torch.Tensor:
    """One int64 hash per ``block`` bytes of a flat uint8 tensor."""
    words = data.view(-1, block).view(torch.int64)
    w = torch.arange(1, block // 8 + 1, dtype=torch.int64, device=data.device)
    w = w * _MIX + 0x632BE59BD9B4E019
    return (words * w).sum(-1)


def _bytes(t: torch.Tensor) -> torch.Tensor:
    return t.contiguous().view(-1).view(torch.uint8)


def match_shard(full: torch.Tensor, shard: torch.Tensor, block: int = 64) -> ShardMatch:
    """Runs placing ``shard``'s bytes inside ``full``'s (both made contiguous)."""
    fb, sb = _bytes(full), _bytes(shard)
    n, m = fb.numel(), sb.numel()
    while block > 8 and (m % block or n % block):
        block //= 2
    res = ShardMatch(m, block)
    if m % block or n % block or m == 0:
        res.unmatched_bytes = m
        return res
    fh = _block_hash(fb, block)
    sh = _block_hash(sb, block)
    order = torch.argsort(fh, stable=True)
    sorted_h = fh[order]
    lo = torch.searchsorted(sorted_h, sh, side="left")
    hi = torch.searchsorted(sorted_h, sh, side="right")
    lo_l, hi_l = lo.tolist(), hi.tolist()
    order_l = order.tolist() if len(lo_l) else []
    # walk the shard's blocks, preferring to extend the current run
    runs: list[list[int]] = []
    prev = None
    unmatched = 0
    for i, (a, b) in enumerate(zip(lo_l, hi_l)):
        if a == b:
            unmatched += block
            prev = None
            continue
        want = None if prev is None else prev + 1
        pick = None
        if want is not None:
            # candidates are few unless blocks repeat (padding); scan them
            for k in range(a, b):
                if order_l[k] == want:
                    pick = want
                    break
        if pick is None:
            pick = min(order_l[a:b])
        if pick == want and runs:
            runs[-1][2] += block
        else:
            runs.append([i * block, pick * block, block])
        prev = pick
    # verify byte for byte; a hash collision becomes unmatched bytes
    for so, fo, ln in runs:
        if not torch.equal(sb[so : so + ln], fb[fo : fo + ln]):
            unmatched += ln
    res.runs = [tuple(r) for r in runs]
    res.unmatched_bytes = unmatched
    return res


def describe(name: str, matches: list[ShardMatch]) -> str:
    kinds = sorted({m.kind for m in matches})
    runs = sum(len(m.runs) for m in matches)
    bad = sum(m.unmatched_bytes for m in matches)
    return f"{name}: {'/'.join(kinds)} runs={runs} unmatched={bad}B"
