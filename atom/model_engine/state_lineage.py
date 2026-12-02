# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Which KDA checkpoint images a newer anchor on the same chain has made
redundant.

A linear agentic session files an anchor at every prompt end. The next turn's
prompt extends the previous one, so its anchor sits on the same chain of block
hashes, deeper: from then on the session resumes from the new anchor and the
old image is dead weight. Storing it in an external tier (UMBP cannot delete by
key) spends DRAM and bandwidth on bytes no request will read -- on Kimi-K3 at
PP8 a boundary's images are ~240 MB across the stages.

A boundary is *superseded* when every anchor filed below it went down one
branch (one child block hash) and the latest of them still has an image
somewhere (HBM checkpoint store or the tier's index). Two or more branches
mean a shared prefix -- a system prompt, a forked conversation -- whose image
every branch can start from, so it is kept. A descendant whose image is gone
supersedes nothing: the older image is then the deepest one the session can
resume from.

The record is fed by the BlockManager at each filed anchor
(`note_anchor(chain)`, the anchor's chain of block hashes from the root) and
read by an offload tier before it stores or refreshes an image
(`superseded(h)`). Bounded: the least recently noted boundaries are dropped
first, which can only make a boundary look *not* superseded (stored as before).
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable, Sequence

#: Branches remembered per boundary: two are enough to know it is shared.
_BRANCHES_KEPT = 2


class StateImageLineage:
    """Per checkpointed boundary, the latest anchor filed below it on each
    child branch (at most `_BRANCHES_KEPT`)."""

    def __init__(self, holds: Callable[[int], bool], cap: int = 1 << 18) -> None:
        # `holds(h)`: an image of boundary `h` exists in HBM or in the tier.
        self._holds = holds
        self._cap = int(cap)
        self._below: OrderedDict[int, dict[int, int]] = OrderedDict()
        self.anchors_noted = 0

    def __len__(self) -> int:
        return len(self._below)

    def note_anchor(self, chain: Sequence[int]) -> None:
        """An anchor was filed at `chain[-1]`; `chain` is its block hashes
        from the root. Every earlier boundary of the chain that holds an image
        (or is already recorded) learns it as its latest descendant on the
        branch through the next block."""
        if not chain:
            return
        anchor = int(chain[-1])
        below = self._below
        for j in range(len(chain) - 1):
            h = int(chain[j])
            branches = below.get(h)
            if branches is None:
                if not self._holds(h):
                    continue
                branches = below[h] = {}
            else:
                below.move_to_end(h)
            child = int(chain[j + 1])
            if child in branches or len(branches) < _BRANCHES_KEPT:
                branches[child] = anchor
        # The anchor itself, so that the next turn's anchor finds it even
        # before its image is READY.
        if anchor in below:
            below.move_to_end(anchor)
        else:
            below[anchor] = {}
        self.anchors_noted += 1
        while len(below) > self._cap:
            below.popitem(last=False)

    def superseded(self, h: int) -> bool:
        """Whether `h`'s image is redundant: one branch below it, and that
        branch's latest anchor still has an image."""
        branches = self._below.get(int(h))
        if not branches or len(branches) != 1:
            return False
        (latest,) = branches.values()
        return latest != int(h) and self._holds(latest)

    def shared(self, h: int) -> bool:
        """Whether anchors went down two branches below `h`."""
        return len(self._below.get(int(h)) or ()) >= _BRANCHES_KEPT


__all__ = ["StateImageLineage"]
