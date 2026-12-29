# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2024-2026 ATOM Project Contributors
"""The DSV4 page / slot codec's Triton gather and scatter, run on a device:
round trips through page and slot regions, and the strided restore against
the staged one. The launch contract without a device is
tests/test_dsv4_page_slot_triton.py."""

from __future__ import annotations

import importlib

import pytest
import torch
from test_dsv4_page_slot_triton import _TRITON_MODULE_NAME

from atom.kv_transfer.disaggregation.types import KVTransferRegion
from atom.kv_transfer.offload.hybrid.dsv4.codec import DSV4PageSlotCodec


def _gpu_region(
    tensor: torch.Tensor,
    unit_bytes: int,
    *,
    reverse_indexed: bool,
) -> KVTransferRegion:
    return KVTransferRegion(
        base_addr=tensor.data_ptr(),
        total_bytes=tensor.numel(),
        unit_bytes=unit_bytes,
        reverse_indexed=reverse_indexed,
    )


def _forward_slice(tensor: torch.Tensor, unit_bytes: int, item_id: int):
    start = item_id * unit_bytes
    return tensor[start : start + unit_bytes]


def _reverse_slice(tensor: torch.Tensor, unit_bytes: int, item_id: int):
    start = tensor.numel() - (item_id + 1) * unit_bytes
    return tensor[start : start + unit_bytes]


@pytest.mark.parametrize("unit_bytes", [1023, 1024, 1025, 2049])
def test_page_region_tile_boundaries_round_trip_on_gpu(unit_bytes: int):
    device = torch.device("cuda", torch.cuda.current_device())
    source_cpu = torch.arange(2 * unit_bytes, dtype=torch.int64).to(torch.uint8)
    source = source_cpu.to(device)
    codec = DSV4PageSlotCodec(
        [_gpu_region(source, unit_bytes, reverse_indexed=False)],
        [],
        num_blocks=2,
        num_slots=0,
        device=device,
    )
    staging = torch.empty(unit_bytes, dtype=torch.uint8, device=device)
    plan = codec.page_plan([1])

    codec.gather(plan, staging)
    torch.cuda.synchronize(device)
    assert torch.equal(staging.cpu(), source_cpu[unit_bytes:])

    expected = staging.clone()
    source[unit_bytes:].zero_()
    codec.scatter(expected, plan)
    torch.cuda.synchronize(device)
    assert torch.equal(source.cpu(), source_cpu)


def test_page_slot_non_default_stream_gather_scatter_round_trip():
    importlib.import_module(_TRITON_MODULE_NAME)
    device = torch.device("cuda", torch.cuda.current_device())
    stream = torch.cuda.Stream(device=device)
    page_a_cpu = torch.arange(21, dtype=torch.uint8) + 1
    page_b_cpu = torch.arange(15, dtype=torch.uint8) + 41
    slot_a_cpu = torch.arange(20, dtype=torch.uint8) + 81
    slot_b_cpu = torch.arange(14, dtype=torch.uint8) + 121

    with torch.cuda.stream(stream):
        page_a = page_a_cpu.to(device)
        page_b = page_b_cpu.to(device)
        slot_a = slot_a_cpu.to(device)
        slot_b = slot_b_cpu.to(device)
        codec = DSV4PageSlotCodec(
            [
                _gpu_region(page_a, 7, reverse_indexed=False),
                _gpu_region(page_b, 5, reverse_indexed=False),
            ],
            [
                _gpu_region(slot_a, 6, reverse_indexed=True),
                _gpu_region(slot_b, 4, reverse_indexed=True),
            ],
            num_blocks=3,
            num_slots=3,
            device=device,
            slot_region_roles=("dsv4.main_kv.nope", "dsv4.main_kv.rope"),
        )
        page_plan = codec.page_plan([2, 0], buffer_offset=9)
        slot_plan = codec.slot_plan(
            1,
            buffer_offset=page_plan.required_buffer_bytes,
        )
        staging = torch.full(
            (slot_plan.required_buffer_bytes,),
            0xEE,
            dtype=torch.uint8,
            device=device,
        )
        codec.gather(page_plan, staging, stream=stream)
        codec.gather(slot_plan, staging, stream=stream)
    stream.synchronize()

    expected_payload = torch.cat(
        [
            _forward_slice(page_a_cpu, 7, 2),
            _forward_slice(page_b_cpu, 5, 2),
            _forward_slice(page_a_cpu, 7, 0),
            _forward_slice(page_b_cpu, 5, 0),
            _reverse_slice(slot_a_cpu, 6, 1),
            _reverse_slice(slot_b_cpu, 4, 1),
        ]
    )
    assert torch.equal(staging[9:].cpu(), expected_payload)

    with torch.cuda.stream(stream):
        page_a.zero_()
        page_b.zero_()
        slot_a.zero_()
        slot_b.zero_()
        codec.scatter(staging, page_plan, stream=stream)
        codec.scatter(staging, slot_plan, stream=stream)
    stream.synchronize()

    expected_page_a = torch.zeros_like(page_a_cpu)
    expected_page_b = torch.zeros_like(page_b_cpu)
    expected_slot_a = torch.zeros_like(slot_a_cpu)
    expected_slot_b = torch.zeros_like(slot_b_cpu)
    for block_id in (2, 0):
        _forward_slice(expected_page_a, 7, block_id).copy_(
            _forward_slice(page_a_cpu, 7, block_id)
        )
        _forward_slice(expected_page_b, 5, block_id).copy_(
            _forward_slice(page_b_cpu, 5, block_id)
        )
    _reverse_slice(expected_slot_a, 6, 1).copy_(_reverse_slice(slot_a_cpu, 6, 1))
    _reverse_slice(expected_slot_b, 4, 1).copy_(_reverse_slice(slot_b_cpu, 4, 1))
    assert torch.equal(page_a.cpu(), expected_page_a)
    assert torch.equal(page_b.cpu(), expected_page_b)
    assert torch.equal(slot_a.cpu(), expected_slot_a)
    assert torch.equal(slot_b.cpu(), expected_slot_b)


@pytest.mark.parametrize(
    ("units", "items_per_chunk", "padding", "start"),
    [
        ([1024, 1024, 64], 2, 1536, 0),  # K/V/scale-like regions, padded slots
        ([1023, 515, 33], 3, 7, 13),  # partial tiles, odd padding, odd start
        ([584, 64, 128, 1152], 4, 0, 1),  # unpadded stride, mixed widths
    ],
)
def test_strided_restore_matches_the_staged_path_byte_for_byte_on_gpu(
    units, items_per_chunk, padding, start
):
    device = torch.device("cuda", torch.cuda.current_device())
    num_blocks, chunks = 64, 5
    generator = torch.Generator().manual_seed(7)
    tensors = [
        torch.randint(
            0, 256, (num_blocks * unit,), dtype=torch.uint8, generator=generator
        )
        for unit in units
    ]
    gpu = [tensor.to(device) for tensor in tensors]
    codec = DSV4PageSlotCodec(
        [_gpu_region(t, u, reverse_indexed=False) for t, u in zip(gpu, units)],
        [],
        num_blocks=num_blocks,
        num_slots=0,
        device=device,
    )
    chunk_bytes = items_per_chunk * sum(units)
    stride = chunk_bytes + padding
    ids = torch.randperm(num_blocks, generator=generator)[: chunks * items_per_chunk]
    groups = [
        [
            ids[c * items_per_chunk : (c + 1) * items_per_chunk].tolist()
            for c in range(chunks)
        ]
    ]
    slots = torch.randint(  # the padding holds random bytes the restore must skip
        0,
        256,
        (start + (chunks - 1) * stride + chunk_bytes,),
        dtype=torch.uint8,
        generator=generator,
    ).to(device)
    run = slots[start:]
    packed = torch.cat(
        [run[c * stride : c * stride + chunk_bytes] for c in range(chunks)]
    )
    stream = torch.cuda.Stream(device=device)

    def restore(copy):
        for target, original in zip(gpu, tensors):
            target.copy_(original)
        owner = codec.prepare_block_id_groups(groups, device=device, stream=stream)
        copy(owner)
        stream.synchronize()
        return [target.cpu() for target in gpu]

    staged = restore(
        lambda owner: codec.chunk_major_device_buffer_to_gpu_prepared(
            packed, owner, 0, stream=stream
        )
    )
    strided = restore(
        lambda owner: codec.chunk_major_strided_buffer_to_gpu_prepared(
            run,
            owner,
            0,
            stream=stream,
            items_per_chunk=items_per_chunk,
            chunk_stride_bytes=stride,
        )
    )
    assert any(not torch.equal(a, b) for a, b in zip(staged, tensors))
    assert all(torch.equal(a, b) for a, b in zip(strided, staged))


@pytest.mark.parametrize(
    ("units", "items_per_chunk", "padding"),
    [
        ([1024, 1024, 64], 2, 1536),  # K/V/scale-like regions, padded slots
        ([1023, 515, 33], 3, 7),  # partial tiles, odd padding
        ([2048, 1024], 1, 1024),  # one block a chunk
    ],
)
def test_strided_pack_matches_the_staged_path_byte_for_byte_on_gpu(
    units, items_per_chunk, padding
):
    device = torch.device("cuda", torch.cuda.current_device())
    num_blocks, chunks = 64, 5
    generator = torch.Generator().manual_seed(11)

    def noise(size):
        return torch.randint(
            0, 256, (size,), dtype=torch.uint8, generator=generator
        ).to(device)

    regions = [noise(num_blocks * unit) for unit in units]
    codec = DSV4PageSlotCodec(
        [_gpu_region(t, u, reverse_indexed=False) for t, u in zip(regions, units)],
        [],
        num_blocks=num_blocks,
        num_slots=0,
        device=device,
    )
    chunk_bytes = items_per_chunk * sum(units)
    stride = chunk_bytes + padding
    ids = torch.randperm(num_blocks, generator=generator)[: chunks * items_per_chunk]
    group = [chunk.tolist() for chunk in ids.split(items_per_chunk)]
    stream = torch.cuda.Stream(device=device)
    owner = codec.prepare_block_id_groups([group], device=device, stream=stream)
    packed = torch.empty(chunks * chunk_bytes, dtype=torch.uint8, device=device)
    codec.gpu_to_chunk_major_device_buffer_prepared(packed, owner, 0, stream=stream)
    slots = noise(chunks * stride)
    expected = slots.clone().view(chunks, stride)
    codec.gpu_to_chunk_major_strided_buffer_prepared(
        slots,
        owner,
        0,
        stream=stream,
        items_per_chunk=items_per_chunk,
        chunk_stride_bytes=stride,
    )
    stream.synchronize()
    expected[:, :chunk_bytes] = packed.view(chunks, chunk_bytes)
    assert torch.equal(slots.view(chunks, stride), expected)
