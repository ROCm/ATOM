# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Sample isolation for DSV4 attention: several samples packed into one sequence.

Each sample attends only to itself: the window stops at its first token, it is
compressed on its own (the tail short of a full block is dropped, the first C4 block
takes no tokens of the previous sample), its compressed rows are the only ones it sees,
and RoPE positions (tokens and compressed rows) count from its first token. One packed
sequence per micro batch (``bsz == 1``) and no context parallelism.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field

import torch
from torch import Tensor

__all__ = [
    "DSV4CompressedRows",
    "DSV4PackedLayout",
    "cu_seqlens_from_position_ids",
    "dsv4_packed_layout",
    "packed_compress_topk_idxs",
    "packed_window_topk_idxs",
]


@dataclass
class DSV4CompressedRows:
    """Compressed rows of the packed samples at one compress ratio, sample after sample."""

    keep: (
        Tensor  # [rows * ratio] token indices compressed into the rows, block by block
    )
    row_cu: list[int]  # first row of each sample, and the row count at the end
    first: Tensor  # [rows] the row is the first of its sample
    positions: Tensor  # [rows] position of the row's first token in its sample
    token_start: Tensor  # [s] int32 first row of the token's sample
    token_end: Tensor  # [s] int32 end of the rows the token sees

    @property
    def num_rows(self) -> int:
        return self.row_cu[-1]


@dataclass
class DSV4PackedLayout:
    seqlen: int
    cu_seqlens: list[int]
    positions: Tensor  # [s] position of each token in its sample
    starts: Tensor  # [s] index of the first token of each token's sample
    sample_ids: Tensor  # [s]
    _rows: dict = field(default_factory=dict, repr=False)

    @classmethod
    def from_cu_seqlens(cls, cu_seqlens: list[int], device) -> DSV4PackedLayout:
        cu = [int(c) for c in cu_seqlens]
        if cu[0] != 0 or any(b <= a for a, b in itertools.pairwise(cu)):
            raise ValueError(
                f"DSV4 packed samples need increasing cu_seqlens from 0; got {cu[:8]}..."
            )
        lengths = torch.tensor(
            [b - a for a, b in itertools.pairwise(cu)], device=device
        )
        sample_ids = torch.repeat_interleave(
            torch.arange(len(lengths), device=device), lengths
        )
        starts = torch.tensor(cu[:-1], device=device)[sample_ids]
        positions = torch.arange(cu[-1], device=device) - starts
        return cls(cu[-1], cu, positions, starts, sample_ids)

    def rows(self, ratio: int) -> DSV4CompressedRows:
        if ratio not in self._rows:
            self._rows[ratio] = self._build_rows(ratio)
        return self._rows[ratio]

    def _build_rows(self, ratio: int) -> DSV4CompressedRows:
        device = self.positions.device
        counts = [
            (b - a) // ratio for a, b in zip(self.cu_seqlens, self.cu_seqlens[1:])
        ]
        row_cu = [0]
        for n in counts:
            row_cu.append(row_cu[-1] + n)
        keep = [
            torch.arange(a, a + n * ratio, device=device)
            for a, n in zip(self.cu_seqlens, counts)
            if n
        ]
        positions = [torch.arange(n, device=device) * ratio for n in counts if n]
        first = torch.zeros(row_cu[-1], dtype=torch.bool, device=device)
        first[
            torch.tensor(
                [r for r, n in zip(row_cu, counts) if n],
                dtype=torch.long,
                device=device,
            )
        ] = True
        token_start = torch.tensor(row_cu[:-1], device=device)[self.sample_ids]
        empty = torch.zeros(0, dtype=torch.long, device=device)
        return DSV4CompressedRows(
            keep=torch.cat(keep) if keep else empty,
            row_cu=row_cu,
            first=first,
            positions=torch.cat(positions) if positions else empty,
            token_start=token_start.int(),
            token_end=(token_start + (self.positions + 1) // ratio).int(),
        )


def cu_seqlens_from_position_ids(position_ids: Tensor) -> tuple[Tensor, int]:
    """Sample boundaries ``cu_seqlens`` (int32) and the longest sample of ``position_ids [1, s]``,
    whose positions restart at 0 at each sample (Megatron's ``--reset-position-ids``).
    """
    if position_ids.dim() != 2 or position_ids.size(0) != 1:
        raise ValueError(
            f"DSV4 sample isolation needs micro batch 1; got position_ids {tuple(position_ids.shape)}"
        )
    starts = torch.nonzero(position_ids[0] == 0).flatten()
    cu = torch.cat([starts, starts.new_tensor([position_ids.size(1)])]).int()
    return cu, int((cu[1:] - cu[:-1]).max())


def dsv4_packed_layout(
    packed_seq_params, seqlen: int, device
) -> DSV4PackedLayout | None:
    """The sample layout of ``packed_seq_params``, or None for a single sequence.

    The layout is cached on ``packed_seq_params`` (every layer, and the recomputation,
    reads the same one).
    """
    if packed_seq_params is None:
        return None
    cached = getattr(packed_seq_params, "dsv4_layout", False)
    if cached is not False:
        return cached
    cu = packed_seq_params.cu_seqlens_q
    cu = cu.tolist() if isinstance(cu, Tensor) else list(cu)
    layout = None
    if len(cu) > 2:
        if cu[-1] != seqlen:
            raise ValueError(
                f"DSV4 packed samples cover {cu[-1]} tokens, the sequence has {seqlen}"
            )
        layout = DSV4PackedLayout.from_cu_seqlens(cu, device)
    packed_seq_params.dsv4_layout = layout
    return layout


def packed_window_topk_idxs(layout: DSV4PackedLayout, window: int) -> Tensor:
    """``[1, s, min(s, window)]`` window keys of each token within its sample, ``-1`` for none."""
    t = torch.arange(layout.seqlen, device=layout.positions.device)
    first = torch.maximum(t - window + 1, layout.starts)
    k = first.unsqueeze(1) + torch.arange(min(layout.seqlen, window), device=t.device)
    return torch.where(k > t.unsqueeze(1), -1, k).unsqueeze(0)


def packed_compress_topk_idxs(
    layout: DSV4PackedLayout, ratio: int, offset: int
) -> Tensor:
    """``[1, s, s // ratio]`` every compressed row of the token's sample it sees, plus ``offset``."""
    rows = layout.rows(ratio)
    j = torch.arange(layout.seqlen // ratio, device=layout.positions.device)
    visible = j.unsqueeze(0) < (rows.token_end - rows.token_start).unsqueeze(1)
    return torch.where(
        visible, rows.token_start.unsqueeze(1) + j + offset, -1
    ).unsqueeze(0)
