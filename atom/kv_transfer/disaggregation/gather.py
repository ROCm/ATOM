# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Byte gather primitives, independent of attention family and rank ownership."""

from __future__ import annotations

import functools
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import torch

from atom.kv_transfer.disaggregation.sharded_transfer import coalesce_contiguous

if TYPE_CHECKING:
    from atom.kv_transfer.disaggregation.landing_scatter import DevicePointer

# A gather program copies this many destination words of a unit, its BLOCK.
_BLOCK_WORDS = 256
# int64 words of a `gather_items` item row: first index, units, source view
# word, source unit words, output word, unit words, offset table word, whole
# unit. Eight, so every row of a device table starts 16-byte aligned.
ITEM_WORDS = 8


@dataclass(frozen=True)
class GatherLayout:
    """The ``(src offset, bytes)`` segments of a source unit that, laid end to
    end, make one destination unit.

    Units may be contiguous token rows or physical PAGEs. Ownership is supplied
    separately as the source index tensor; this describes only physical bytes,
    such as one rank's heads of a PAGE.
    """

    source_bytes: int
    unit_bytes: int
    segments: tuple[tuple[int, int], ...]

    def __post_init__(self):
        if (
            not self.segments
            or self.source_bytes % 4
            or sum(size for _, size in self.segments) != self.unit_bytes
            or any(
                size <= 0
                or offset < 0
                or offset % 4
                or size % 4
                or offset + size > self.source_bytes
                for offset, size in self.segments
            )
        ):
            raise ValueError(
                f"Gather segments {self.segments} must tile a {self.unit_bytes} B "
                f"unit in 4-byte words of a {self.source_bytes} B source unit"
            )

    @classmethod
    def from_slices(cls, source_bytes: int, unit_bytes: int, slices) -> GatherLayout:
        """The segments of ``[src offset, dst offset, bytes]`` rows that fill a unit
        in order, such as ``consumer_head_slices`` cuts; source-adjacent rows merge."""
        src, dst, size = np.asarray(slices, dtype=np.int64).reshape(-1, 3).T
        if (
            not size.size
            or size.sum() != unit_bytes
            or (dst != size.cumsum() - size).any()
        ):
            raise ValueError(
                f"{size.size} gather slices must fill a {unit_bytes} B unit in order"
            )
        src, _, size = coalesce_contiguous(src, dst, size)
        return cls(source_bytes, unit_bytes, tuple(zip(src.tolist(), size.tolist())))

    @property
    def whole_unit(self) -> bool:
        return self.segments == ((0, self.source_bytes),)


def gather_units(
    source: torch.Tensor, indices: torch.Tensor, out: torch.Tensor, plan: GatherLayout
):
    """Copy this rank's byte slices of the units ``indices`` names into ``out``.

    ``source`` and ``out`` are contiguous byte views, ``out`` exactly one unit
    per index; a plan that is not the whole unit needs them on GPU. No
    dequantization or KV format change.
    """
    if not indices.numel():
        return
    if plan.whole_unit:
        torch.index_select(
            source.view(-1, plan.source_bytes),
            0,
            indices,
            out=out.view(-1, plan.unit_bytes),
        )
        return
    # Imported here, so the whole-unit path runs without Triton.
    from atom.kv_transfer.disaggregation.gather_kernels import gather_unit_words

    words = plan.unit_bytes // 4
    gather_unit_words[(indices.numel(), -(-words // _BLOCK_WORDS))](
        source.view(torch.int32),
        indices,
        out.view(torch.int32),
        _device_src_offsets(plan, source.device),
        plan.source_bytes // 4,
        words,
        BLOCK=_BLOCK_WORDS,
        num_warps=1,
    )


@dataclass(frozen=True)
class ItemBatch:
    """Rows ``[first, stop)`` of an item table that one `gather_items` launch
    serves: its widest item in units and in unit words, and the output bytes
    its items fill."""

    first: int
    stop: int
    max_units: int
    max_words: int
    used: int


def item_constants(
    source: torch.Tensor, plan: GatherLayout, base: int
) -> tuple[int, int, int, int, int]:
    """An item row's columns that depend on its source and layout alone: the
    source view's word, its unit words, the unit words, the offset table's word
    (word addresses relative to ``base``) and whether the unit is whole."""
    if source.data_ptr() % 4 or base % 4:
        raise ValueError("gather_items addresses 4-byte aligned sources only")
    table = 0
    if not plan.whole_unit:
        table = (_device_src_offsets(plan, source.device).data_ptr() - base) // 4
    return (
        (source.data_ptr() - base) // 4,
        plan.source_bytes // 4,
        plan.unit_bytes // 4,
        table,
        int(plan.whole_unit),
    )


def item_rows(firsts, units, out_offsets, constants) -> np.ndarray:
    """The ``[items, ITEM_WORDS]`` int64 table of `gather_items`: item ``i``
    gathers the source units ``index[firsts[i]:firsts[i] + units[i]]`` into the
    output from byte ``out_offsets[i]``, with ``constants[i]`` from
    `item_constants`."""
    constants = np.asarray(constants, dtype=np.int64).reshape(-1, 5)
    rows = np.empty((len(constants), ITEM_WORDS), dtype=np.int64)
    rows[:, 0] = firsts
    rows[:, 1] = units
    rows[:, 2:4] = constants[:, 0:2]
    rows[:, 4] = np.asarray(out_offsets, dtype=np.int64) // 4
    rows[:, 5:8] = constants[:, 2:5]
    return rows


def gather_items(
    base: DevicePointer,
    index: torch.Tensor,
    out: torch.Tensor,
    rows: torch.Tensor,
    batch: ItemBatch,
) -> None:
    """Every item of ``rows[batch.first:batch.stop]`` in one launch: what
    `gather_units` does for each item, without a launch an item.

    ``base`` is the device address the rows' words count from, ``index`` the
    int64 source units, ``out`` the byte output and ``rows`` the device table
    of `item_rows`. A partial unit's offset table is read through ``base`` too.
    """
    if batch.stop <= batch.first or not batch.max_units:
        return
    from atom.kv_transfer.disaggregation.gather_kernels import gather_item_words

    grid = (
        batch.max_units,
        -(-batch.max_words // _BLOCK_WORDS),
        batch.stop - batch.first,
    )
    gather_item_words[grid](
        base,
        index,
        out.view(torch.int32),
        rows[batch.first : batch.stop],
        BLOCK=_BLOCK_WORDS,
        num_warps=1,
    )


def _src_offsets(plan: GatherLayout) -> np.ndarray:
    """The int32 source word of each destination word, ``plan.segments`` laid end
    to end, so one program's block of words may span many segments."""
    return np.concatenate(
        [
            np.arange(offset // 4, (offset + size) // 4, dtype=np.int32)
            for offset, size in plan.segments
        ]
    )


@functools.cache
def _device_src_offsets(plan: GatherLayout, device: torch.device) -> torch.Tensor:
    # A blocking copy, so the table is whole before any worker's stream reads it.
    return torch.from_numpy(_src_offsets(plan)).to(device)
