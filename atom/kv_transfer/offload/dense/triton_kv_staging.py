# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2025, Advanced Micro Devices, Inc. All rights reserved.

"""Triton fused chunk-major staging for ATOM LMCache offload."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import torch
import triton
import triton.language as tl

_BLOCK_BYTES = 1024
# 1024 bytes over two wavefronts is 8 bytes per lane. The tile used to be
# launched with eight warps, which the rectangular grid hid -- most programs
# had nothing to move, so what the ones that did cost per lane barely showed.
# Sized by the work, the shape is the whole cost: a sweep of tile x warps over
# the measured M3 geometry peaks flat along 8 bytes per lane (643/634/632 GB/s
# at 512x1, 1024x2, 2048x4) and falls off either side of it -- 448 GB/s at the
# eight warps this used to run, 45 GB/s at 8192x1. Two warps keeps the tile
# where every other part of this file already assumes it.
_NUM_WARPS = 2


def _jit_with_options(**options):
    """``triton.jit(**options)`` that also accepts a plain one-arg stub."""

    def decorate(function):
        try:
            jit = triton.jit(**options)
        except TypeError:
            return triton.jit(function)
        return jit(function)

    return decorate


@dataclass(frozen=True)
class _PreparedGroupMeta:
    chunk_counts: slice
    chunk_offsets: slice
    output_bases: slice
    block_ids: slice
    tile_job: slice
    tile_pos: slice
    chunk_count: int
    total_bytes: int
    num_tiles: int


@dataclass(frozen=True)
class PreparedChunkMajorGroups:
    """One device metadata upload shared by all staging groups in a transfer."""

    device: torch.device
    metadata: torch.Tensor
    tile_table: torch.Tensor
    segment_ptrs: slice
    segment_block_bytes: slice
    segment_prefix_bytes: slice
    groups: tuple[_PreparedGroupMeta, ...]
    num_segments: int
    upload_count: int

    @property
    def group_count(self) -> int:
        return len(self.groups)


@triton.jit
def _pack_chunk_major_kernel(
    device_buf,
    segment_ptrs,
    segment_block_bytes,
    segment_prefix_bytes,
    chunk_block_counts,
    chunk_block_offsets,
    chunk_output_bases,
    block_ids,
    tile_job,
    tile_pos,
    chunk_pad_bytes,
    NUM_SEGMENTS: tl.constexpr,
    BLOCK_BYTES: tl.constexpr,
):
    pid = tl.program_id(0)
    job = tl.load(tile_job + pid)
    tile = tl.load(tile_pos + pid)
    chunk_id = job // NUM_SEGMENTS
    seg_id = job - chunk_id * NUM_SEGMENTS

    nblocks = tl.load(chunk_block_counts + chunk_id).to(tl.int64)
    seg_bytes = tl.load(segment_block_bytes + seg_id).to(tl.int64)
    nbytes = nblocks * seg_bytes
    offsets = tile.to(tl.int64) * BLOCK_BYTES + tl.arange(0, BLOCK_BYTES).to(tl.int64)
    mask = offsets < nbytes

    local_block = offsets // seg_bytes
    byte_in_block = offsets - local_block * seg_bytes
    block_offset = tl.load(chunk_block_offsets + chunk_id).to(tl.int64)
    physical_block = tl.load(
        block_ids + block_offset + local_block,
        mask=mask,
        other=0,
    ).to(tl.int64)

    seg_addr = tl.load(segment_ptrs + seg_id)
    src = (seg_addr + physical_block * seg_bytes + byte_in_block).to(
        tl.pointer_type(tl.uint8)
    )
    dst = (
        device_buf
        + tl.load(chunk_output_bases + chunk_id).to(tl.int64)
        + chunk_id.to(tl.int64) * chunk_pad_bytes
        + tl.load(segment_prefix_bytes + seg_id).to(tl.int64) * nblocks
        + offsets
    )
    data = tl.load(src, mask=mask)
    tl.store(dst, data, mask=mask)


@triton.jit
def _unpack_chunk_major_kernel(
    device_buf,
    segment_ptrs,
    segment_block_bytes,
    segment_prefix_bytes,
    chunk_block_counts,
    chunk_block_offsets,
    chunk_output_bases,
    block_ids,
    tile_job,
    tile_pos,
    chunk_pad_bytes,
    NUM_SEGMENTS: tl.constexpr,
    BLOCK_BYTES: tl.constexpr,
):
    pid = tl.program_id(0)
    job = tl.load(tile_job + pid)
    tile = tl.load(tile_pos + pid)
    chunk_id = job // NUM_SEGMENTS
    seg_id = job - chunk_id * NUM_SEGMENTS

    nblocks = tl.load(chunk_block_counts + chunk_id).to(tl.int64)
    seg_bytes = tl.load(segment_block_bytes + seg_id).to(tl.int64)
    nbytes = nblocks * seg_bytes
    offsets = tile.to(tl.int64) * BLOCK_BYTES + tl.arange(0, BLOCK_BYTES).to(tl.int64)
    mask = offsets < nbytes

    local_block = offsets // seg_bytes
    byte_in_block = offsets - local_block * seg_bytes
    block_offset = tl.load(chunk_block_offsets + chunk_id).to(tl.int64)
    physical_block = tl.load(
        block_ids + block_offset + local_block,
        mask=mask,
        other=0,
    ).to(tl.int64)

    src = (
        device_buf
        + tl.load(chunk_output_bases + chunk_id).to(tl.int64)
        + chunk_id.to(tl.int64) * chunk_pad_bytes
        + tl.load(segment_prefix_bytes + seg_id).to(tl.int64) * nblocks
        + offsets
    )
    seg_addr = tl.load(segment_ptrs + seg_id)
    dst = (seg_addr + physical_block * seg_bytes + byte_in_block).to(
        tl.pointer_type(tl.uint8)
    )
    data = tl.load(src, mask=mask)
    tl.store(dst, data, mask=mask)


@_jit_with_options(
    do_not_specialize=[
        "host_addr",
        "tile_byte_off",
        "o_ptrs",
        "o_bytes",
        "o_prefix",
        "o_counts",
        "o_offsets",
        "o_bases",
        "o_ids",
        "o_job",
        "o_pos",
    ]
)
def _host_chunk_major_kernel(
    host_addr,
    blob,
    tile_byte_off,
    o_ptrs,
    o_bytes,
    o_prefix,
    o_counts,
    o_offsets,
    o_bases,
    o_ids,
    o_job,
    o_pos,
    NUM_SEGMENTS: tl.constexpr,
    BLOCK_BYTES: tl.constexpr,
    PACK: tl.constexpr,
):
    """The chunk-major pack (PACK) or unpack kernel against a pinned host buffer.

    Same arithmetic as ``_pack_chunk_major_kernel`` / ``_unpack_chunk_major_kernel``.
    ``host_addr`` is the integer address of a mapped (pinned) host buffer that the
    kernel reads or writes over PCIe. All metadata is one device blob: an int64
    region (segment pointers/sizes/prefixes, then per group counts, offsets, output
    bases, block ids) and, from byte ``tile_byte_off``, an int32 tile table; every
    array is addressed as ``base + element offset``, so a launch needs no views.
    """
    host = host_addr.to(tl.pointer_type(tl.uint8))
    meta = blob.to(tl.pointer_type(tl.int64))
    tiles = (blob + tile_byte_off).to(tl.pointer_type(tl.int32))
    pid = tl.program_id(0)
    job = tl.load(tiles + o_job + pid)
    tile = tl.load(tiles + o_pos + pid)
    chunk_id = job // NUM_SEGMENTS
    seg_id = job - chunk_id * NUM_SEGMENTS

    nblocks = tl.load(meta + o_counts + chunk_id).to(tl.int64)
    seg_bytes = tl.load(meta + o_bytes + seg_id).to(tl.int64)
    nbytes = nblocks * seg_bytes
    offsets = tile.to(tl.int64) * BLOCK_BYTES + tl.arange(0, BLOCK_BYTES).to(tl.int64)
    mask = offsets < nbytes

    local_block = offsets // seg_bytes
    byte_in_block = offsets - local_block * seg_bytes
    block_offset = tl.load(meta + o_offsets + chunk_id).to(tl.int64)
    physical_block = tl.load(
        meta + o_ids + block_offset + local_block,
        mask=mask,
        other=0,
    ).to(tl.int64)

    seg_addr = tl.load(meta + o_ptrs + seg_id)
    gpu = (seg_addr + physical_block * seg_bytes + byte_in_block).to(
        tl.pointer_type(tl.uint8)
    )
    pinned = (
        host
        + tl.load(meta + o_bases + chunk_id).to(tl.int64)
        + tl.load(meta + o_prefix + seg_id).to(tl.int64) * nblocks
        + offsets
    )
    if PACK:
        data = tl.load(gpu, mask=mask)
        tl.store(pinned, data, mask=mask)
    else:
        data = tl.load(pinned, mask=mask)
        tl.store(gpu, data, mask=mask)


@dataclass(frozen=True)
class _HostGroupMeta:
    o_counts: int
    o_offsets: int
    o_bases: int
    o_ids: int
    o_job: int
    o_pos: int
    chunk_count: int
    total_bytes: int
    num_tiles: int


@dataclass(frozen=True)
class PreparedHostGroups:
    """Metadata of several windows in one device blob (one upload), for the host kernels."""

    device: torch.device
    blob: torch.Tensor
    tile_byte_off: int
    num_segments: int
    o_ptrs: int
    o_bytes: int
    o_prefix: int
    groups: tuple[_HostGroupMeta, ...]

    @property
    def group_count(self) -> int:
        return len(self.groups)


def host_segment_meta(
    segment_tensors: Sequence[torch.Tensor],
    segment_block_bytes: Sequence[int],
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Segment pointers, per-block sizes and prefix offsets as int64 arrays, and bytes per block.

    Constant for a codec's lifetime: compute once and pass to ``prepare_host_groups``.
    """
    ptrs, sizes, prefixes, per_block = _segment_meta_values(
        segment_tensors, segment_block_bytes, device
    )
    return (
        np.asarray(ptrs, dtype=np.int64),
        np.asarray(sizes, dtype=np.int64),
        np.asarray(prefixes, dtype=np.int64),
        int(per_block),
    )


def prepare_host_groups(
    seg_meta: tuple[np.ndarray, np.ndarray, np.ndarray, int],
    groups: Sequence[tuple[Sequence[int], Sequence[int]]],
    device: torch.device,
) -> PreparedHostGroups:
    """Build the metadata of ``groups`` (one window each: chunk block counts, flat block ids).

    numpy only on the host side and ONE pinned ``non_blocking`` upload, so it neither
    drains the stream nor hands the GIL to another thread more than a couple of times.
    """
    device = torch.device(device)
    if device.type != "cuda":
        raise ValueError("host-mapped chunk-major metadata requires CUDA/HIP")
    ptrs, sizes, prefixes, per_block = seg_meta
    nseg = int(ptrs.size)
    parts64: list[np.ndarray] = [ptrs, sizes, prefixes]
    off64 = 3 * nseg
    parts32: list[np.ndarray] = []
    off32 = 0
    metas: list[_HostGroupMeta] = []
    for chunk_block_counts, block_ids in groups:
        counts = np.asarray(chunk_block_counts, dtype=np.int64)
        ids = np.asarray(block_ids, dtype=np.int64)
        if counts.size and int(counts.min()) < 0:
            raise ValueError("chunk block count must be non-negative")
        if int(ids.size) != int(counts.sum()):
            raise ValueError("block_ids length does not match chunk block counts")
        starts = np.cumsum(counts) - counts
        bases = starts * per_block
        total_bytes = int(counts.sum()) * per_block
        # One job per (chunk, segment), chunk-major, as the kernel derives from its job id.
        job_nbytes = np.repeat(counts, nseg) * np.tile(sizes, counts.size)
        tiles = (job_nbytes + _BLOCK_BYTES - 1) // _BLOCK_BYTES
        num_tiles = int(tiles.sum())
        jobs = np.repeat(np.arange(tiles.size, dtype=np.int32), tiles)
        tile_starts = np.cumsum(tiles) - tiles
        pos = (
            np.arange(num_tiles, dtype=np.int64) - np.repeat(tile_starts, tiles)
        ).astype(np.int32)
        o_counts = off64
        o_offsets = o_counts + counts.size
        o_bases = o_offsets + counts.size
        o_ids = o_bases + counts.size
        parts64 += [counts, starts, bases, ids]
        off64 = o_ids + ids.size
        o_job = off32
        o_pos = o_job + num_tiles
        parts32 += [jobs, pos]
        off32 = o_pos + num_tiles
        metas.append(
            _HostGroupMeta(
                o_counts,
                o_offsets,
                o_bases,
                o_ids,
                o_job,
                o_pos,
                int(counts.size),
                total_bytes,
                num_tiles,
            )
        )
    i64 = np.concatenate(parts64)
    i32 = np.concatenate(parts32) if parts32 else np.empty(0, dtype=np.int32)
    n64, n32 = int(i64.size) * 8, int(i32.size) * 4
    host = torch.empty(max(n64 + n32, 8), dtype=torch.uint8, pin_memory=True)
    view = host.numpy()
    view[:n64].view(np.int64)[:] = i64
    if n32:
        view[n64 : n64 + n32].view(np.int32)[:] = i32
    blob = host.to(device=device, non_blocking=True)
    return PreparedHostGroups(
        device=device,
        blob=blob,
        tile_byte_off=n64,
        num_segments=nseg,
        o_ptrs=0,
        o_bytes=nseg,
        o_prefix=2 * nseg,
        groups=tuple(metas),
    )


def _launch_prepared_host(
    pack: bool,
    prepared: PreparedHostGroups,
    group_index: int,
    host_buf: torch.Tensor,
) -> None:
    """Run the chunk-major kernel against a pinned host buffer, on the current stream.

    The kernel dereferences the buffer's address directly, so the bytes cross
    PCIe inside the kernel (comparable to ``hipMemcpyAsync``)
    and no GPU staging buffer, per-chunk copy or per-group stream handshake is
    needed: one launch moves a whole window. ``host_buf`` must be a uint8
    tensor in page-locked memory (``pin_memory=True`` / ``hipHostMalloc``);
    pageable memory faults on the GPU.
    """
    if not isinstance(prepared, PreparedHostGroups):
        raise TypeError("invalid prepared host chunk-major metadata")
    if host_buf.device.type != "cpu" or host_buf.dtype != torch.uint8:
        raise TypeError("host_buf must be a CPU uint8 tensor")
    if not host_buf.is_contiguous():
        raise ValueError("host_buf must be contiguous")
    if not host_buf.is_pinned():
        raise ValueError("host_buf must be page-locked (pinned) memory")
    index = int(group_index)
    if index < 0 or index >= prepared.group_count:
        raise ValueError("prepared group_index is out of range")
    group = prepared.groups[index]
    if int(host_buf.numel()) < group.total_bytes:
        raise ValueError("host_buf is smaller than chunk-major staging output")
    if group.total_bytes == 0 or group.num_tiles == 0:
        return
    _host_chunk_major_kernel[(group.num_tiles,)](
        int(host_buf.data_ptr()),
        prepared.blob,
        prepared.tile_byte_off,
        prepared.o_ptrs,
        prepared.o_bytes,
        prepared.o_prefix,
        group.o_counts,
        group.o_offsets,
        group.o_bases,
        group.o_ids,
        group.o_job,
        group.o_pos,
        NUM_SEGMENTS=prepared.num_segments,
        BLOCK_BYTES=_BLOCK_BYTES,
        PACK=pack,
        num_warps=_NUM_WARPS,
    )


def fused_unpack_chunk_major_prepared_host(
    prepared: PreparedHostGroups, group_index: int, host_buf: torch.Tensor
) -> None:
    """Pinned host chunk-major buffer -> KV blocks, one kernel."""
    _launch_prepared_host(False, prepared, group_index, host_buf)


def fused_pack_chunk_major_prepared_host(
    prepared: PreparedHostGroups, group_index: int, host_buf: torch.Tensor
) -> None:
    """KV blocks -> pinned host chunk-major buffer, one kernel."""
    _launch_prepared_host(True, prepared, group_index, host_buf)


def _pinned_empty(shape, dtype) -> torch.Tensor | None:
    try:
        return torch.empty(shape, dtype=dtype, pin_memory=True)
    except RuntimeError:
        # Pinned host memory is an optimization; platforms without a pinned
        # allocator (CPU-only builds) use the pageable synchronous path.
        return None


def _upload_async(
    values: list[int] | torch.Tensor, device: torch.device, dtype: torch.dtype
) -> torch.Tensor:
    """Host values to a device tensor without draining the current stream.

    ``torch.tensor(...).to(device)`` from pageable memory is a synchronous
    copy: the host returns only once the stream has run everything queued
    before it. Called from a copy thread on the forward's stream, that is a
    wait for the whole in-flight forward step (a long decode step or a large
    prefill), once per window. Here the values are staged in pinned
    memory and copied with ``non_blocking=True``, which only enqueues. The
    caching host allocator holds the pinned block until the copy's recorded
    event completes, so the buffer outlives the transfer without an event of
    our own. Behind a busy stream, a pageable copy waits for the queued work
    while a pinned copy only enqueues.
    """
    if isinstance(values, torch.Tensor):
        host = _pinned_empty(values.shape, dtype)
        if host is None:
            return values.to(device=device, non_blocking=False)
        host.copy_(values)
    else:
        host = _pinned_empty((len(values),), dtype)
        if host is None:
            return torch.tensor(values, dtype=dtype).to(
                device=device, non_blocking=False
            )
        if len(values):
            host.numpy()[:] = np.asarray(values, dtype=np.int64)
    return host.to(device=device, non_blocking=True)


def _device_i64(values: list[int], device: torch.device) -> torch.Tensor:
    return torch.tensor(values, dtype=torch.int64, device=device)


def _tile_table(
    counts,
    segment_block_bytes,
    device: torch.device | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """One grid entry per tile that has bytes to move, and nothing else.

    The grid used to be rectangular: ``(chunk * segment, tiles)``, where the
    tile count came from the largest segment. Segments are not the same size --
    M3 stages 16 KiB of K and of V per block next to 512-byte MXFP8 scales and
    one much larger cache -- so every small segment was launched with the tile
    count of the biggest one and masked off almost all of it. On the measured
    geometry that is 1,847,024 programs to move 23 MiB, about 12 payload bytes
    each, and it costs what it sounds like: 15.8 GB/s against 276.6 GB/s for
    the same bytes in segments of one size.

    So size the grid by the work instead. Each job's tile count is its own, the
    table maps a flat program id back to (job, tile within job), and the result
    depends on the total bytes rather than on the widest segment. It is built
    with tensor ops rather than Python loops: at production geometry a group is
    ~24k tiles, and unboxing that many Python ints per group is the same
    GIL-bound cost the rest of this path exists to avoid.

    ``device=None`` leaves the table on the host, for a caller that concatenates
    several groups' tables into one upload.
    """
    nseg = len(segment_block_bytes)
    blocks = torch.as_tensor([int(c) for c in counts], dtype=torch.int64)
    seg_bytes = torch.as_tensor(
        [int(nb) for nb in segment_block_bytes], dtype=torch.int64
    )
    # One job per (chunk, segment), chunk-major -- the order the kernel derives
    # from its job id.
    job_nbytes = blocks.repeat_interleave(nseg) * seg_bytes.repeat(len(counts))
    tiles = (job_nbytes + _BLOCK_BYTES - 1) // _BLOCK_BYTES
    jobs = torch.repeat_interleave(torch.arange(tiles.numel()), tiles)
    starts = torch.cumsum(tiles, 0) - tiles
    pos = torch.arange(int(tiles.sum())) - torch.repeat_interleave(starts, tiles)
    jobs = jobs.to(dtype=torch.int32)
    pos = pos.to(dtype=torch.int32)
    if device is not None:
        return jobs.to(device=device), pos.to(device=device)
    return jobs, pos


def _group_tile_tables(
    group_counts: Sequence[Sequence[int]],
    segment_block_bytes: Sequence[int],
) -> tuple[torch.Tensor, list[tuple[slice, slice, int]]]:
    """Every group's tile table in one host tensor, plus each group's slices.

    Laid out group by group as ``job`` then ``pos``, so one upload serves the
    whole transfer and a group's launch is two views into it.
    """
    tables: list[torch.Tensor] = []
    spans: list[tuple[slice, slice, int]] = []
    offset = 0
    for counts in group_counts:
        tile_job, tile_pos = _tile_table(counts, segment_block_bytes)
        num_tiles = int(tile_job.numel())
        tables.append(tile_job)
        tables.append(tile_pos)
        spans.append(
            (
                slice(offset, offset + num_tiles),
                slice(offset + num_tiles, offset + 2 * num_tiles),
                num_tiles,
            )
        )
        offset += 2 * num_tiles
    table = torch.cat(tables) if tables else torch.empty(0, dtype=torch.int32)
    return table, spans


def _segment_meta_values(
    segment_tensors: Sequence[torch.Tensor],
    segment_block_bytes: Sequence[int],
    device: torch.device,
) -> tuple[list[int], list[int], list[int], int]:
    if len(segment_tensors) != len(segment_block_bytes):
        raise ValueError("segment_tensors and segment_block_bytes size mismatch")
    if not segment_tensors:
        raise ValueError("at least one segment is required")

    segment_ptr_values: list[int] = []
    segment_prefix_values: list[int] = []
    normalized_block_bytes: list[int] = []
    bytes_per_block = 0
    for seg, nbytes in zip(segment_tensors, segment_block_bytes, strict=True):
        if not seg.is_cuda:
            raise ValueError("segment tensor must be CUDA/HIP")
        if seg.device != device:
            raise ValueError("segment/device mismatch")
        if not seg.is_contiguous():
            raise ValueError("segment tensor must be contiguous")
        nbytes = int(nbytes)
        if nbytes <= 0:
            raise ValueError("segment block bytes must be > 0")
        segment_ptr_values.append(int(seg.data_ptr()))
        segment_prefix_values.append(bytes_per_block)
        normalized_block_bytes.append(nbytes)
        bytes_per_block += nbytes
    return (
        segment_ptr_values,
        normalized_block_bytes,
        segment_prefix_values,
        bytes_per_block,
    )


def _group_meta_values(
    chunk_block_counts: Sequence[int],
    block_ids: Sequence[int],
    *,
    bytes_per_block: int,
) -> tuple[list[int], list[int], list[int], list[int], int]:
    normalized_counts: list[int] = []
    chunk_block_offsets: list[int] = []
    chunk_output_bases: list[int] = []
    block_offset = 0
    byte_offset = 0
    for count in chunk_block_counts:
        count = int(count)
        if count < 0:
            raise ValueError("chunk block count must be non-negative")
        normalized_counts.append(count)
        chunk_block_offsets.append(block_offset)
        chunk_output_bases.append(byte_offset)
        block_offset += count
        byte_offset += count * bytes_per_block
    normalized_ids = [int(block_id) for block_id in block_ids]
    if len(normalized_ids) != block_offset:
        raise ValueError("block_ids length does not match chunk block counts")
    return (
        normalized_counts,
        chunk_block_offsets,
        chunk_output_bases,
        normalized_ids,
        byte_offset,
    )


def prepare_chunk_major_groups(
    segment_tensors: Sequence[torch.Tensor],
    segment_block_bytes: Sequence[int],
    groups: Sequence[tuple[Sequence[int], Sequence[int]]],
    device: torch.device,
) -> PreparedChunkMajorGroups:
    """Build all static and dynamic Triton metadata for a whole transfer.

    Two H2D uploads, whatever the group count: one int64 tensor of pointers,
    sizes and block ids, and one int32 tile table. ``upload_count`` counts only
    the first, because it is what the connector reports as block-id uploads.
    """

    device = torch.device(device)
    if device.type != "cuda":
        raise ValueError("prepared chunk-major metadata requires CUDA/HIP")
    (
        segment_ptr_values,
        normalized_block_bytes,
        segment_prefix_values,
        bytes_per_block,
    ) = _segment_meta_values(segment_tensors, segment_block_bytes, device)

    values = segment_ptr_values + normalized_block_bytes + segment_prefix_values
    num_segments = len(segment_ptr_values)
    segment_ptrs = slice(0, num_segments)
    segment_block_bytes_slice = slice(num_segments, 2 * num_segments)
    segment_prefix_bytes = slice(2 * num_segments, 3 * num_segments)
    group_slices: list[tuple[slice, slice, slice, slice, int, int]] = []
    has_block_ids = False
    for chunk_block_counts, block_ids in groups:
        (
            counts,
            offsets,
            output_bases,
            normalized_ids,
            total_bytes,
        ) = _group_meta_values(
            chunk_block_counts,
            block_ids,
            bytes_per_block=bytes_per_block,
        )

        count_start = len(values)
        values.extend(counts)
        offset_start = len(values)
        values.extend(offsets)
        output_start = len(values)
        values.extend(output_bases)
        ids_start = len(values)
        values.extend(normalized_ids)
        has_block_ids = has_block_ids or bool(normalized_ids)

        group_slices.append(
            (
                slice(count_start, offset_start),
                slice(offset_start, output_start),
                slice(output_start, ids_start),
                slice(ids_start, len(values)),
                len(counts),
                total_bytes,
            )
        )

    # Built only once every group has been validated above, and kept out of
    # ``values``: the tables are int32, and at production geometry one group is
    # ~24k tiles, so folding them into a Python list would unbox ~48k ints per
    # group -- the same GIL-bound cost the rest of this path exists to avoid.
    # They are concatenated and uploaded as one tensor instead.
    tile_table, tile_spans = _group_tile_tables(
        [
            [int(count) for count in chunk_block_counts]
            for chunk_block_counts, _ in groups
        ],
        normalized_block_bytes,
    )
    prepared_groups = [
        _PreparedGroupMeta(
            chunk_counts=chunk_counts,
            chunk_offsets=chunk_offsets,
            output_bases=output_bases,
            block_ids=ids,
            tile_job=job_span,
            tile_pos=pos_span,
            chunk_count=chunk_count,
            total_bytes=total_bytes,
            num_tiles=num_tiles,
        )
        for (
            chunk_counts,
            chunk_offsets,
            output_bases,
            ids,
            chunk_count,
            total_bytes,
        ), (job_span, pos_span, num_tiles) in zip(group_slices, tile_spans)
    ]

    metadata = _upload_async(values, device, torch.int64)
    tile_table = _upload_async(tile_table, device, torch.int32)
    return PreparedChunkMajorGroups(
        device=device,
        metadata=metadata,
        tile_table=tile_table,
        segment_ptrs=segment_ptrs,
        segment_block_bytes=segment_block_bytes_slice,
        segment_prefix_bytes=segment_prefix_bytes,
        groups=tuple(prepared_groups),
        num_segments=num_segments,
        upload_count=int(has_block_ids),
    )


def _build_meta(
    segment_tensors,
    segment_block_bytes,
    chunk_block_counts,
    block_ids,
    device_buf: torch.Tensor,
) -> tuple[torch.Tensor, ...]:
    if not device_buf.is_cuda:
        raise ValueError("device_buf must be a CUDA/HIP tensor")
    if device_buf.dtype != torch.uint8:
        raise TypeError("device_buf must be uint8")
    if not device_buf.is_contiguous():
        raise ValueError("device_buf must be contiguous")
    if len(segment_tensors) != len(segment_block_bytes):
        raise ValueError("segment_tensors and segment_block_bytes size mismatch")
    if not segment_tensors:
        raise ValueError("at least one segment is required")

    device = device_buf.device
    segment_ptr_values: list[int] = []
    segment_prefix_values: list[int] = []
    bytes_per_block = 0
    for seg, nb in zip(segment_tensors, segment_block_bytes, strict=True):
        if not seg.is_cuda:
            raise ValueError("segment tensor must be CUDA/HIP")
        if seg.device != device:
            raise ValueError("segment/device mismatch")
        if not seg.is_contiguous():
            raise ValueError("segment tensor must be contiguous")
        nb = int(nb)
        if nb <= 0:
            raise ValueError("segment block bytes must be > 0")
        segment_ptr_values.append(int(seg.data_ptr()))
        segment_prefix_values.append(bytes_per_block)
        bytes_per_block += nb

    chunk_block_offsets: list[int] = []
    chunk_output_bases: list[int] = []
    block_offset = 0
    byte_offset = 0
    counts = [int(n) for n in chunk_block_counts]
    for nblocks in counts:
        if nblocks < 0:
            raise ValueError("chunk block count must be non-negative")
        chunk_block_offsets.append(block_offset)
        chunk_output_bases.append(byte_offset)
        block_offset += nblocks
        byte_offset += nblocks * bytes_per_block

    if len(block_ids) != block_offset:
        raise ValueError("block_ids length does not match chunk block counts")
    if int(device_buf.numel()) < byte_offset:
        raise ValueError("device_buf is smaller than chunk-major staging output")

    tile_job, tile_pos = _tile_table(counts, segment_block_bytes, device)

    return (
        _device_i64(segment_ptr_values, device),
        _device_i64([int(x) for x in segment_block_bytes], device),
        _device_i64(segment_prefix_values, device),
        _device_i64(counts, device),
        _device_i64(chunk_block_offsets, device),
        _device_i64(chunk_output_bases, device),
        _device_i64([int(x) for x in block_ids], device),
        tile_job,
        tile_pos,
        torch.tensor([int(byte_offset), int(tile_job.numel())], dtype=torch.int64),
    )


def _prepared_launch_meta(
    prepared: PreparedChunkMajorGroups,
    group_index: int,
    device_buf: torch.Tensor,
    chunk_pad_bytes: int,
) -> tuple[torch.Tensor, ...] | None:
    if not isinstance(prepared, PreparedChunkMajorGroups):
        raise TypeError("invalid prepared chunk-major metadata")
    if not device_buf.is_cuda:
        raise ValueError("device_buf must be a CUDA/HIP tensor")
    if device_buf.dtype != torch.uint8:
        raise TypeError("device_buf must be uint8")
    if not device_buf.is_contiguous():
        raise ValueError("device_buf must be contiguous")
    if device_buf.device != prepared.device:
        raise ValueError("prepared metadata/device mismatch")
    index = int(group_index)
    if index < 0 or index >= prepared.group_count:
        raise ValueError("prepared group_index is out of range")
    group = prepared.groups[index]
    if chunk_pad_bytes < 0:
        raise ValueError("a chunk's padding must be non-negative")
    padding = max(group.chunk_count - 1, 0) * chunk_pad_bytes
    if int(device_buf.numel()) < group.total_bytes + padding:
        raise ValueError("device_buf is smaller than chunk-major staging output")
    if group.total_bytes == 0:
        return None

    metadata = prepared.metadata
    return (
        metadata[prepared.segment_ptrs],
        metadata[prepared.segment_block_bytes],
        metadata[prepared.segment_prefix_bytes],
        metadata[group.chunk_counts],
        metadata[group.chunk_offsets],
        metadata[group.output_bases],
        metadata[group.block_ids],
        prepared.tile_table[group.tile_job],
        prepared.tile_table[group.tile_pos],
        group,
    )


def fused_pack_chunk_major_prepared(
    prepared: PreparedChunkMajorGroups,
    group_index: int,
    device_buf: torch.Tensor,
    *,
    chunk_pad_bytes: int = 0,
) -> None:
    launch = _prepared_launch_meta(prepared, group_index, device_buf, chunk_pad_bytes)
    if launch is None:
        return
    (
        segment_ptrs,
        segment_block_bytes,
        segment_prefix_bytes,
        chunk_block_counts,
        chunk_block_offsets,
        chunk_output_bases,
        block_ids,
        tile_job,
        tile_pos,
        group,
    ) = launch
    if group.num_tiles == 0:
        return
    grid = (group.num_tiles,)
    _pack_chunk_major_kernel[grid](
        device_buf,
        segment_ptrs,
        segment_block_bytes,
        segment_prefix_bytes,
        chunk_block_counts,
        chunk_block_offsets,
        chunk_output_bases,
        block_ids,
        tile_job,
        tile_pos,
        chunk_pad_bytes,
        NUM_SEGMENTS=prepared.num_segments,
        BLOCK_BYTES=_BLOCK_BYTES,
        num_warps=_NUM_WARPS,
    )


def fused_unpack_chunk_major_prepared(
    prepared: PreparedChunkMajorGroups,
    group_index: int,
    device_buf: torch.Tensor,
    *,
    chunk_pad_bytes: int = 0,
) -> None:
    launch = _prepared_launch_meta(prepared, group_index, device_buf, chunk_pad_bytes)
    if launch is None:
        return
    (
        segment_ptrs,
        segment_block_bytes,
        segment_prefix_bytes,
        chunk_block_counts,
        chunk_block_offsets,
        chunk_output_bases,
        block_ids,
        tile_job,
        tile_pos,
        group,
    ) = launch
    if group.num_tiles == 0:
        return
    grid = (group.num_tiles,)
    _unpack_chunk_major_kernel[grid](
        device_buf,
        segment_ptrs,
        segment_block_bytes,
        segment_prefix_bytes,
        chunk_block_counts,
        chunk_block_offsets,
        chunk_output_bases,
        block_ids,
        tile_job,
        tile_pos,
        chunk_pad_bytes,
        NUM_SEGMENTS=prepared.num_segments,
        BLOCK_BYTES=_BLOCK_BYTES,
        num_warps=_NUM_WARPS,
    )


def fused_pack_chunk_major(
    segment_tensors,
    segment_block_bytes,
    chunk_block_counts,
    block_ids,
    device_buf,
) -> None:
    (
        segment_ptrs,
        segment_block_bytes_t,
        segment_prefix_bytes,
        chunk_block_counts_t,
        chunk_block_offsets,
        chunk_output_bases,
        block_ids_t,
        tile_job,
        tile_pos,
        sizes,
    ) = _build_meta(
        segment_tensors,
        segment_block_bytes,
        chunk_block_counts,
        block_ids,
        device_buf,
    )
    num_tiles = int(sizes[1].item())
    if int(sizes[0].item()) == 0 or num_tiles == 0:
        return
    grid = (num_tiles,)
    _pack_chunk_major_kernel[grid](
        device_buf,
        segment_ptrs,
        segment_block_bytes_t,
        segment_prefix_bytes,
        chunk_block_counts_t,
        chunk_block_offsets,
        chunk_output_bases,
        block_ids_t,
        tile_job,
        tile_pos,
        0,
        NUM_SEGMENTS=len(segment_tensors),
        BLOCK_BYTES=_BLOCK_BYTES,
        num_warps=_NUM_WARPS,
    )


@dataclass(frozen=True, eq=False)
class PreparedSegmentGather:
    """Device metadata for gathering one fixed geometry of raw segments.

    Everything but the segment addresses follows from the sizes, so it is built
    once per geometry and the addresses alone are uploaded per call, through a
    pinned buffer the caller fences by synchronizing the stream it launched on.
    """

    device: torch.device
    nbytes: int
    num_segments: int
    num_tiles: int
    segment_block_bytes: torch.Tensor
    segment_prefix_bytes: torch.Tensor
    chunk_block_counts: torch.Tensor
    chunk_block_offsets: torch.Tensor
    chunk_output_bases: torch.Tensor
    block_ids: torch.Tensor
    tile_job: torch.Tensor
    tile_pos: torch.Tensor
    ptr_host: torch.Tensor
    ptr_device: torch.Tensor


def prepare_segment_gather(sizes, device: torch.device) -> PreparedSegmentGather:
    """Build the size-derived metadata `fused_pack_segments` launches with."""
    import numpy as np

    sizes = np.ascontiguousarray(sizes, dtype=np.int64)
    if sizes.ndim != 1 or not sizes.size or int(sizes.min()) <= 0:
        raise ValueError("a segment gather needs one or more positive sizes")
    device = torch.device(device)
    tile_job, tile_pos = _tile_table([1], sizes.tolist(), device)
    return PreparedSegmentGather(
        device=device,
        nbytes=int(sizes.sum()),
        num_segments=int(sizes.size),
        num_tiles=int(tile_job.numel()),
        segment_block_bytes=torch.from_numpy(sizes).to(device),
        segment_prefix_bytes=torch.from_numpy(np.cumsum(sizes) - sizes).to(device),
        chunk_block_counts=_device_i64([1], device),
        chunk_block_offsets=_device_i64([0], device),
        chunk_output_bases=_device_i64([0], device),
        block_ids=_device_i64([0], device),
        tile_job=tile_job,
        tile_pos=tile_pos,
        ptr_host=torch.empty(int(sizes.size), dtype=torch.int64, pin_memory=True),
        ptr_device=torch.empty(int(sizes.size), dtype=torch.int64, device=device),
    )


def fused_pack_segments(prepared: PreparedSegmentGather, ptrs, device_buf) -> None:
    """Gather raw segments at `ptrs` into `device_buf` on the current stream.

    The same kernel and output layout as `fused_pack_chunk_major` with one
    chunk of one block, minus its per-segment Python validation and the two
    `.item()` syncs: `ptrs` must name contiguous device memory of the sizes the
    gather was prepared with.
    """
    if not device_buf.is_cuda or device_buf.device != prepared.device:
        raise ValueError("device_buf must be on the gather's CUDA/HIP device")
    if device_buf.dtype != torch.uint8 or not device_buf.is_contiguous():
        raise TypeError("device_buf must be contiguous uint8")
    if int(device_buf.numel()) < prepared.nbytes:
        raise ValueError("device_buf is smaller than the gathered segments")
    host = prepared.ptr_host.numpy()
    if len(ptrs) != host.size:
        raise ValueError(
            f"gather prepared for {host.size} segments got {len(ptrs)} addresses"
        )
    host[:] = ptrs
    prepared.ptr_device.copy_(prepared.ptr_host, non_blocking=True)
    _pack_chunk_major_kernel[(prepared.num_tiles,)](
        device_buf,
        prepared.ptr_device,
        prepared.segment_block_bytes,
        prepared.segment_prefix_bytes,
        prepared.chunk_block_counts,
        prepared.chunk_block_offsets,
        prepared.chunk_output_bases,
        prepared.block_ids,
        prepared.tile_job,
        prepared.tile_pos,
        0,
        NUM_SEGMENTS=prepared.num_segments,
        BLOCK_BYTES=_BLOCK_BYTES,
        num_warps=_NUM_WARPS,
    )


def fused_unpack_chunk_major(
    device_buf,
    segment_tensors,
    segment_block_bytes,
    chunk_block_counts,
    block_ids,
) -> None:
    (
        segment_ptrs,
        segment_block_bytes_t,
        segment_prefix_bytes,
        chunk_block_counts_t,
        chunk_block_offsets,
        chunk_output_bases,
        block_ids_t,
        tile_job,
        tile_pos,
        sizes,
    ) = _build_meta(
        segment_tensors,
        segment_block_bytes,
        chunk_block_counts,
        block_ids,
        device_buf,
    )
    num_tiles = int(sizes[1].item())
    if int(sizes[0].item()) == 0 or num_tiles == 0:
        return
    grid = (num_tiles,)
    _unpack_chunk_major_kernel[grid](
        device_buf,
        segment_ptrs,
        segment_block_bytes_t,
        segment_prefix_bytes,
        chunk_block_counts_t,
        chunk_block_offsets,
        chunk_output_bases,
        block_ids_t,
        tile_job,
        tile_pos,
        0,
        NUM_SEGMENTS=len(segment_tensors),
        BLOCK_BYTES=_BLOCK_BYTES,
        num_warps=_NUM_WARPS,
    )
