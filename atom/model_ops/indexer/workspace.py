# SPDX-License-Identifier: MIT
"""The packed row layout DSA prefill scorers share with V4.1, the FP8 prefill
indexer's gathered keys with the passes they are gathered in, and the launches of
FP4 prefill rows whose top-k needs no plane of logits.

Builders size the storage from the configuration before memory profiling, so
the KV budget counts it and nothing is allocated per step (the logits plane
is `LogitsWorkspace`). PAGE-pool sizing stays with V4.1's builder.
"""

from bisect import bisect_left, bisect_right
from functools import partial
from itertools import pairwise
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


# A cut band keeps whole workgroups of the scorer's 16 rows.
_BAND_ROWS = 16
# Unused share of a band's elements up to which it takes in the next request.
_BAND_SLACK = 1 / 8


def uniform_band_offsets(visible, row_cu, capacity, out):
    """`band_offsets` for a top-k that reads a band as a plane: every row of a
    band starts a whole stride after the last, the band's longest row aligned.
    Returns the bands and their strides.

    `row_cu`: the requests' first rows (and the end). A request's rows are
    nearly as long as each other, so its band wastes little; a band runs on
    into the next request while at most `_BAND_SLACK` of it stays unused, and a
    request past `capacity` is cut into as many bands as it needs."""
    spans = aligned_spans(visible.astype(np.int64))
    if spans.size and int(spans.max()) > capacity:
        raise ValueError(
            f"a {int(spans.max())}-element row exceeds the {capacity}-element "
            "packed logits buffer"
        )
    bands, strides = [], []

    def close(first, end):
        stride = int(spans[first:end].max())
        out[first:end] = np.arange(end - first, dtype=np.int64) * stride
        bands.append((first, end))
        strides.append(stride)

    first = end = used = stride = 0  # the open band, empty at first
    for start, stop in pairwise(row_cu):
        start, stop = int(start), int(stop)
        if start == stop:
            continue
        need, longest = int(spans[start:stop].sum()), int(spans[start:stop].max())
        area = (stop - first) * max(stride, longest)
        if first < end and area <= min(capacity, (used + need) / (1 - _BAND_SLACK)):
            end, used, stride = stop, used + need, max(stride, longest)
            continue
        if first < end:
            close(first, end)
        rows = capacity // longest
        rows = max(rows // _BAND_ROWS * _BAND_ROWS, min(rows, _BAND_ROWS))
        while stop - start > rows:
            close(start, start + rows)
            start += rows
        first, end, stride = start, stop, int(spans[start:stop].max())
        used = int(spans[start:stop].sum())
    if first < end:
        close(first, end)
    return tuple(bands), tuple(strides)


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
    `[lo, hi)` in `bands`. `dcp`: the pass's key gather under DCP. `strides`:
    each band's row stride, for bands packed as planes (`uniform_band_offsets`)."""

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
    strides: tuple[int, ...] | None = None


def concat_passes(
    row_cu,
    key_cu,
    row_ends,
    offsets,
    key_capacity,
    plane_capacity,
    rank=0,
    world=1,
    uniform=False,
):
    """Consecutive requests whose keys (`key_cu`) fit `key_capacity`, their rows
    (`row_cu`) split over the `world` ranks; this rank's packed into bands of
    `plane_capacity`, offsets into `offsets`. Every DCP rank plans alike.
    `uniform` (one rank): bands of one row stride each, stated in `strides`."""
    if uniform and world != 1:
        raise ValueError("uniform bands take every row of a request on one rank")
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
        strides = None
        if uniform:
            cuts, strides = uniform_band_offsets(
                row_ends[lo:hi],
                np.asarray(row_cu[first : end + 1], np.int64) - lo,
                plane_capacity,
                offsets[lo:hi],
            )
        else:
            cuts = band_offsets(row_ends[lo:hi], plane_capacity, offsets[lo:hi])
        bands = tuple((a + lo, b + lo) for a, b in cuts)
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
                strides=strides,
            )
        )
        first = end
    return tuple(passes)


class TopkLaunch(NamedTuple):
    """Rows `[first, end)` of a step whose top-k one call of
    `index_stream.prefill_topk_fp4` takes as it scores them, and what that call
    has to know on the host: they are those of requests `[lo, hi)`, request `lo + i`
    has `request_rows[i]` of them and the last of these sees `request_keys[i]` keys."""

    first: int
    end: int
    lo: int
    hi: int
    request_rows: tuple[int, ...]
    request_keys: tuple[int, ...]


def topk_launches(row_cu, row_ends, capacity, block_rows, most_requests, elements):
    """A step's rows, request b's from `row_cu[b]` on, each seeing `row_ends` keys,
    in as few launches as the workspace and the kernels allow, as a rule one: `rows`
    rows of `requests` requests, `most_requests` at most, work in
    `elements(rows, requests)` of the workspace's `capacity` fp32 elements. The
    kernels cut a request's rows into blocks of `block_rows`, so a launch ends where
    a block does. Empty where a request has no row, or where not even a block fits."""
    starts = [int(row) for row in row_cu]
    blocks = [0]  # the step's blocks before each request
    for start, stop in pairwise(starts):
        if start == stop:
            return ()
        blocks.append(blocks[-1] + cdiv(stop - start, block_rows))

    def row_of(block):
        request = bisect_right(blocks, block) - 1
        return starts[request] + (block - blocks[request]) * block_rows

    def requests_of(first, end):
        return bisect_right(starts, first) - 1, bisect_left(starts, end)

    def too_long(first, block):
        end = row_of(block)
        lo, hi = requests_of(first, end)
        return hi - lo > most_requests or elements(end - first, hi - lo) > capacity

    launches, done, total = [], 0, blocks[-1]
    while done < total:
        first, stop = row_of(done), total
        if too_long(first, stop):
            over = partial(too_long, first)
            stop = bisect_left(range(total), True, lo=done + 1, key=over) - 1
            if stop == done:
                return ()
        end = row_of(stop)
        lo, hi = requests_of(first, end)
        cuts = [first, *starts[lo + 1 : hi], end]
        rows = tuple(b - a for a, b in pairwise(cuts))
        keys = tuple(int(row_ends[cut - 1]) for cut in cuts[1:])
        launches.append(TopkLaunch(first, end, lo, hi, rows, keys))
        done = stop
    return tuple(launches)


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
