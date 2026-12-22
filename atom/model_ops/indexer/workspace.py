# SPDX-License-Identifier: MIT
"""The packed row layout DSA prefill scorers share with V4.1, and the FP8
prefill indexer's gathered keys with the passes they are gathered in.

Builders size the storage from the configuration before memory profiling, so
the KV budget counts it and nothing is allocated per step (the logits plane
is `LogitsWorkspace`). PAGE-pool sizing stays with V4.1's builder.
"""

from typing import NamedTuple

import numpy as np
import torch

from atom.distributed.dcp_layout import dcp_local_index, dcp_owner_rank
from atom.model_ops.sparse_indexer_chunk import qsplit_rows
from atom.mono.plan.shard import cdiv

# Packed rows (V4.1's FP4, FP8 prefill) start 256-byte aligned: 64 fp32 logits.
ROW_ALIGN = 64


def aligned_spans(visible):
    """Each packed row's visibility rounded up to its store alignment."""
    return (visible + ROW_ALIGN - 1) // ROW_ALIGN * ROW_ALIGN


def band_offsets(visible, capacity, out):
    """Pack visible rows into bands of `capacity`, each row's offset from its
    band's start into `out`. A row too long for any band is refused."""
    spans = aligned_spans(visible.astype(np.int64))
    if spans.size and int(spans.max()) > capacity:
        raise ValueError(
            f"a {int(spans.max())}-element row exceeds the {capacity}-element "
            "packed logits buffer"
        )
    ends = np.cumsum(spans)
    bands, first, base = [], 0, 0
    while first < len(spans):
        end = int(np.searchsorted(ends, base + capacity, side="right"))
        out[first:end] = ends[first:end] - spans[first:end] - base
        bands.append((first, end))
        base, first = int(ends[end - 1]), end
    return tuple(bands)


def dense_band_rows(rows, keys, capacity, scratch=None):
    """Rows of a `keys`-wide dense band within a `capacity`-element plane:
    in whole 32-row tiles of the HIP kernel where more than one fits. With
    `scratch` (the bytes a band of `m` rows also needs, from a 256-byte
    boundary past its logits) the band leaves that room in the plane; 0 when
    not even one row fits with it."""
    band = capacity // keys
    if band <= 0:
        raise ValueError(
            f"a {keys}-key request does not fit the {capacity}-element logits plane"
        )
    band = top = min(rows, _whole_tiles(band))
    if scratch is None:
        return band

    def fits(m):
        return m * keys * 4 + 255 + scratch(m) <= capacity * 4

    while band and not fits(band):
        room = max(capacity * 4 - 255 - scratch(band), 0) // (keys * 4)
        band = _whole_tiles(min(band - 1, room))
    while band:  # that room counted a larger band's scratch: grow back
        grown = band + 32 if band >= 32 else band + 1
        if grown >= top or not fits(grown):
            break
        band = grown
    return band


def _whole_tiles(rows):
    return rows // 32 * 32 if rows >= 32 else rows


class ConcatKeyWorkspace:
    """FP8 prefill keys gathered end to end (`ConcatKeys`) and, under DCP, the
    rank shards they come from. Never grows: a larger step goes in passes."""

    def __init__(
        self, capacity: int, dim: int, dtype, device, gathered_capacity: int = 0
    ):
        self.capacity, self.gathered_capacity = capacity, gathered_capacity
        self._keys = _key_buffers(capacity, dim, dtype, device)
        self._gathered = _key_buffers(gathered_capacity, dim, dtype, device)

    @classmethod
    def for_config(
        cls,
        max_model_len: int,
        max_batched_tokens: int,
        max_requests: int,
        dim: int,
        dtype,
        device,
        dcp_world: int = 1,
        interleave: int = 1,
    ) -> "ConcatKeyWorkspace":
        """One request of the model length plus a step's tokens; under DCP also
        every rank's shard of a pass, each request padded to its super-block."""
        keys = max_model_len + max_batched_tokens
        gathered = 0
        if dcp_world > 1:
            shard = cdiv(keys, dcp_world) + max_requests * interleave
            gathered = dcp_world * shard
        return cls(keys, dim, dtype, device, gathered)

    @property
    def nbytes(self) -> int:
        tensors = (*self._keys, *self._gathered)
        return sum(t.numel() * t.element_size() for t in tensors)

    def keys(self, rows: int) -> tuple[torch.Tensor, torch.Tensor]:
        """`[rows, dim]` FP8 keys and `[rows, 1]` fp32 scales."""
        return _rows(self._keys, rows, "key")

    def gathered(self, rows: int) -> tuple[torch.Tensor, torch.Tensor]:
        """DCP's all-gathered shards, rank-major, as `keys`."""
        return _rows(self._gathered, rows, "gathered-shard")


class DcpGather(NamedTuple):
    """A pass's DCP key gather: each rank's padded shard length, the shards'
    local cu-seqlens and every key's place in their all-gather."""

    local_total: int
    local_cu: torch.Tensor | np.ndarray
    gather_index: torch.Tensor | np.ndarray


def dcp_gather_index(ranges, g_cu, cu_pad, world, interleave):
    """`DcpGather` on the host per request range `(first, end)`: global position
    p of a request lives on rank owner(p) at local_index(p) of its padded shard."""
    gathers = []
    for first, end in ranges:
        lens, base = np.diff(g_cu[first : end + 1]), cu_pad[first]
        total = int(cu_pad[end] - base)
        pos = np.arange(g_cu[end] - g_cu[first]) - np.repeat(
            g_cu[first:end] - g_cu[first], lens
        )
        src = (
            dcp_owner_rank(pos, world, interleave) * total
            + np.repeat(cu_pad[first:end] - base, lens)
            + dcp_local_index(pos, world, interleave)
        )
        gathers.append(DcpGather(total, cu_pad[first : end + 1] - base, src))
    return gathers


class ConcatPass(NamedTuple):
    """Requests `[first, end)` gathered together: keys `[key_base, +keys)` of the
    step's run; rows from `row_base`, `stride` a slot of `world`, this rank's
    `[lo, hi)` in `bands`. `dcp`: the pass's key gather under DCP.
    `requests`: planned for dense scoring (ATOM_DSA_PREFILL_DENSE_HIP), each
    request's `(row_lo, row_hi, key_lo, key_hi)` -- its rows in the step, its
    keys within the pass's gathered keys; empty, the packed bands only."""

    first: int
    end: int
    key_base: int
    keys: int
    row_base: int
    stride: int
    rank: int
    world: int
    lo: int
    hi: int
    bands: tuple[tuple[int, int], ...]
    dcp: DcpGather | None = None
    requests: tuple[tuple[int, int, int, int], ...] = ()


def concat_passes(
    row_cu,
    key_cu,
    row_ends,
    offsets,
    key_capacity,
    plane_capacity,
    rank=0,
    world=1,
    dense=False,
):
    """Consecutive requests whose keys (`key_cu`) fit `key_capacity`, their rows
    (`row_cu`) split over the `world` ranks; this rank's packed into bands of
    `plane_capacity`, offsets into `offsets`. Every DCP rank plans alike.
    `dense` (one rank only) also lists each pass's requests
    (`ConcatPass.requests`) for dense scoring; the packed plan is made either
    way, the fallback."""
    if dense and world != 1:
        raise ValueError("dense indexer passes need every row on one rank")
    passes, first, requests = [], 0, len(key_cu) - 1
    while first < requests:
        end = first + 1
        while end < requests and key_cu[end + 1] - key_cu[first] <= key_capacity:
            end += 1
        keys = int(key_cu[end] - key_cu[first])
        if keys > key_capacity:
            raise ValueError(
                f"request {first}'s {keys} keys exceed the {key_capacity}-key "
                "FP8 prefill indexer key workspace"
            )
        key_base, row_base = int(key_cu[first]), int(row_cu[first])
        stride, _, lo, hi = qsplit_rows(int(row_cu[end]) - row_base, rank, world)
        lo, hi = lo + row_base, hi + row_base
        cuts = band_offsets(row_ends[lo:hi], plane_capacity, offsets[lo:hi])
        bands = tuple((a + lo, b + lo) for a, b in cuts)
        members = ()
        if dense:
            members = tuple(
                (
                    int(row_cu[r]),
                    int(row_cu[r + 1]),
                    int(key_cu[r]) - key_base,
                    int(key_cu[r + 1]) - key_base,
                )
                for r in range(first, end)
                if row_cu[r + 1] > row_cu[r]
            )
        passes.append(
            ConcatPass(
                first,
                end,
                key_base,
                keys,
                row_base,
                stride,
                rank,
                world,
                lo,
                hi,
                bands,
                requests=members,
            )
        )
        first = end
    return tuple(passes)


def _key_buffers(rows, dim, dtype, device):
    return (
        torch.empty((rows, dim), dtype=dtype, device=device),
        torch.empty((rows, 1), dtype=torch.float32, device=device),
    )


def _rows(buffers, rows, what):
    values, scales = buffers
    if rows > values.shape[0]:
        raise ValueError(
            f"{rows} keys exceed the {values.shape[0]}-key {what} workspace"
        )
    return values[:rows], scales[:rows]
