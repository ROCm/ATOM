# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The PAGE gather and scatter kernels run by the Triton interpreter, on CPU.

Run with ``TRITON_INTERPRET=1`` in the environment (set before Triton is
imported), as `test_dsv4_page_slot_triton.py` does in a subprocess. It checks,
byte for byte, over random geometries:

* the gather with one item a chunk at the item stride writes what the gather
  before the strided pack wrote (the staged path's bytes are unchanged);
* a strided pack into a run of padded Store slots writes each chunk where the
  staged pack's bytes, copied slot by slot, would land, and leaves the padding
  and everything outside the run as it was;
* the strided restore (the scatter) reads a strided pack back into the KV.

Exit 0 when all hold, 77 when the interpreter is not usable here, else raise.
"""

from __future__ import annotations

import os
import sys

if os.environ.get("TRITON_INTERPRET") != "1":
    sys.exit("set TRITON_INTERPRET=1 before running this check")

try:
    import torch
    import triton
    import triton.language as tl
except Exception:  # noqa: BLE001  # no interpreter here
    sys.exit(77)

from atom.kv_transfer.disaggregation.types import KVTransferRegion
from atom.kv_transfer.offload.hybrid.dsv4 import triton_page_slot as tps


@triton.jit
def _gather_before_strided_pack(
    output,
    item_ids,
    region_base,
    region_total_bytes,
    region_unit_bytes,
    tile_region,
    tile_unit_offset,
    tile_output_offset,
    tile_valid_bytes,
    output_buffer_offset,
    bytes_per_item,
    REVERSE: tl.constexpr,
    TILE: tl.constexpr,
):
    # The gather as it was before it took a chunk stride, verbatim.
    item_pos = tl.program_id(0)
    tile_id = tl.program_id(1)
    item_id = tl.load(item_ids + item_pos).to(tl.int64)
    region = tl.load(tile_region + tile_id).to(tl.int64)
    unit_bytes = tl.load(region_unit_bytes + region).to(tl.int64)
    base = tl.load(region_base + region).to(tl.int64)
    if REVERSE:
        total = tl.load(region_total_bytes + region).to(tl.int64)
        unit_base = base + total - (item_id + 1) * unit_bytes
    else:
        unit_base = base + item_id * unit_bytes

    lanes = tl.arange(0, TILE).to(tl.int64)
    valid = tl.load(tile_valid_bytes + tile_id).to(tl.int64)
    mask = lanes < valid
    source = (unit_base + tl.load(tile_unit_offset + tile_id).to(tl.int64) + lanes).to(
        tl.pointer_type(tl.uint8)
    )
    target = (
        output
        + output_buffer_offset
        + item_pos.to(tl.int64) * bytes_per_item
        + tl.load(tile_output_offset + tile_id).to(tl.int64)
        + lanes
    )
    tl.store(target, tl.load(source, mask=mask), mask=mask)


def _plan(regions, item_count, *, reverse):
    """`build_region_plan`'s plan, its tensors kept on the CPU."""
    originals = tps._static_device_i64, tps._static_device_i32
    tps._static_device_i64 = lambda v, _d: torch.tensor(tuple(v), dtype=torch.int64)
    tps._static_device_i32 = lambda v, _d: torch.tensor(tuple(v), dtype=torch.int32)
    try:
        return tps.build_region_plan(
            regions,
            item_count=item_count,
            device=torch.device("cuda", 0),
            reverse=reverse,
        )
    finally:
        tps._static_device_i64, tps._static_device_i32 = originals


def _regions(units, item_count, generator, *, reverse):
    tensors = [
        torch.randint(
            0, 256, (item_count * unit + 5,), dtype=torch.uint8, generator=generator
        )
        for unit in units
    ]
    regions = [
        KVTransferRegion(
            base_addr=tensor.data_ptr(),
            total_bytes=tensor.numel(),
            unit_bytes=unit,
            reverse_indexed=reverse,
        )
        for tensor, unit in zip(tensors, units)
    ]
    return tensors, regions


def _ids(item_ids):
    return torch.tensor(item_ids, dtype=torch.int64)


def _old_gather(plan, item_ids, dst, offset):
    grid = (len(item_ids), plan.tiles_per_item)
    _gather_before_strided_pack[grid](
        dst,
        _ids(item_ids),
        plan.region_base,
        plan.region_total_bytes,
        plan.region_unit_bytes,
        plan.tile_region,
        plan.tile_unit_offset,
        plan.tile_output_offset,
        plan.tile_valid_bytes,
        offset,
        plan.bytes_per_item,
        REVERSE=plan.reverse,
        TILE=tps.TILE_BYTES,
    )


def _check_unstrided_gather_is_unchanged(generator):
    for units, reverse in (([1024, 1024, 64], False), ([1023, 515, 33], True)):
        item_count = 16
        _tensors, regions = _regions(units, item_count, generator, reverse=reverse)
        plan = _plan(regions, item_count, reverse=reverse)
        ids = torch.randperm(item_count, generator=generator)[:6].tolist()
        offset = 7
        size = offset + len(ids) * plan.bytes_per_item + 9
        noise = torch.randint(0, 256, (size,), dtype=torch.uint8, generator=generator)
        before, after = noise.clone(), noise.clone()
        _old_gather(plan, ids, before, offset)
        tps._gather_region_items_unchecked(
            plan,
            tuple(ids),
            after,
            buffer_offset=offset,
            stream=None,
            prepared_item_ids=_ids(ids),
        )
        assert torch.equal(before, after), (units, reverse)


def _check_strided_pack_and_restore(generator):
    cases = (
        ([1024, 1024, 64], 2, 1536, 0),  # K/V/scale-like regions, padded slots
        ([1023, 515, 33], 3, 7, 13),  # partial tiles, odd padding, odd start
        ([584, 64, 128, 1152], 4, 0, 1),  # unpadded stride, mixed widths
        ([2048, 1024], 1, 2048, 0),  # one block a chunk, as a 128-token block
    )
    for units, per_chunk, padding, start in cases:
        item_count, chunks = 32, 4
        tensors, regions = _regions(units, item_count, generator, reverse=False)
        originals = [tensor.clone() for tensor in tensors]
        plan = _plan(regions, item_count, reverse=False)
        ids = torch.randperm(item_count, generator=generator)[: chunks * per_chunk]
        ids = tuple(ids.tolist())
        chunk_bytes = per_chunk * plan.bytes_per_item
        stride = chunk_bytes + padding

        # The staged pack: chunk after chunk, then one copy a slot.
        staged = torch.zeros(chunks * chunk_bytes, dtype=torch.uint8)
        tps._gather_region_items_unchecked(
            plan, ids, staged, buffer_offset=0, stream=None, prepared_item_ids=_ids(ids)
        )
        slots = torch.randint(
            0,
            256,
            (start + (chunks - 1) * stride + chunk_bytes + 11,),
            dtype=torch.uint8,
            generator=generator,
        )
        expected = slots.clone()
        for c in range(chunks):
            at = start + c * stride
            expected[at : at + chunk_bytes] = staged[
                c * chunk_bytes : (c + 1) * chunk_bytes
            ]

        # The strided pack, in place, into the run that starts at `start`.
        run = slots[start:]
        tps._gather_region_items_unchecked(
            plan,
            ids,
            run,
            buffer_offset=0,
            stream=None,
            prepared_item_ids=_ids(ids),
            items_per_chunk=per_chunk,
            chunk_stride_bytes=stride,
        )
        assert torch.equal(slots, expected), (units, per_chunk, padding, start)

        # The strided restore reads it back into blocks the pack read.
        for tensor in tensors:
            tensor.zero_()
        tps._scatter_region_items_unchecked(
            plan,
            ids,
            run,
            buffer_offset=0,
            stream=None,
            prepared_item_ids=_ids(ids),
            items_per_chunk=per_chunk,
            chunk_stride_bytes=stride,
        )
        for tensor, original, unit in zip(tensors, originals, units):
            restored = torch.zeros_like(original)
            for item in ids:
                restored[item * unit : (item + 1) * unit] = original[
                    item * unit : (item + 1) * unit
                ]
            assert torch.equal(tensor, restored), (units, per_chunk, padding, start)


def main() -> int:
    generator = torch.Generator().manual_seed(1222)
    _check_unstrided_gather_is_unchanged(generator)
    _check_strided_pack_and_restore(generator)
    print("PAGE gather/scatter: byte-for-byte in the Triton interpreter")
    return 0


if __name__ == "__main__":
    sys.exit(main())
