# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The CPU interpreter the Muse kernel tests run their kernels on keeps the semantics
of Triton the kernels depend on."""

import pytest
import torch
import triton_cpu_emulator as emu

tl = emu.tl


def test_integer_division_and_remainder_truncate_like_c():
    a = emu._wrap(torch.tensor([-7, -6, -1, 0, 1, 6, 7], dtype=torch.int32))
    assert (a // 3).tolist() == [-2, -2, 0, 0, 0, 2, 2]
    assert (a % 3).tolist() == [-1, 0, -1, 0, 1, 0, 1]
    assert (100 // emu._wrap(torch.tensor([-8, 8]))).tolist() == [-12, 12]


def test_float_division_is_not_truncated():
    x = emu._wrap(torch.tensor([7.0, -7.0]))
    assert (x // 2).tolist() == [3.0, -4.0]


def test_conversions_and_bitcast():
    bits = emu._wrap(torch.tensor([1.5, -2.0], dtype=torch.bfloat16))
    assert bits.to(tl.uint16, bitcast=True).to(tl.int32).tolist() == [0x3FC0, 0xC000]
    values = emu._wrap(torch.tensor([300.0, -0.1]))
    codes = values.to(tl.float8e4nv)
    assert codes.dtype == torch.float8_e4m3fn
    assert codes.to(tl.uint8, bitcast=True).tolist() == [0x79, 0x9D]
    with pytest.raises(TypeError):
        values.to(torch.float32, bitcast=True)


def test_fp8_conversion_past_the_range_is_nan_not_torchs_saturation():
    values = emu._wrap(
        torch.tensor([448.0, 463.0, 464.0, 465.0, 1e4, float("inf"), -1e4, -465.0])
    )
    want = [0x7E, 0x7E, 0x7E, 0x7F, 0x7F, 0x7F, 0xFF, 0xFF]
    assert values.to(tl.float8e4nv).to(tl.uint8, bitcast=True).tolist() == want
    memory = torch.zeros(8, dtype=torch.float8_e4m3fn)
    emu.store(emu.Pointer.of(memory) + emu._wrap(torch.arange(8)), values)
    assert memory.view(torch.uint8).tolist() == want


def test_masked_load_and_store_touch_only_live_lanes():
    memory = torch.arange(8, dtype=torch.float32)
    ptr = emu.Pointer.of(memory)
    offsets = emu._wrap(torch.tensor([0, 3, 100, -1]))
    live = offsets < 8
    live = live & (offsets >= 0)
    got = tl.load(ptr + offsets, mask=live, other=-5.0)
    assert got.tolist() == [0.0, 3.0, -5.0, -5.0]
    tl.store(ptr + offsets, emu._wrap(torch.full((4,), 9.0)), mask=live)
    assert memory.tolist() == [9.0, 1.0, 2.0, 9.0, 4.0, 5.0, 6.0, 7.0]


def test_access_outside_the_storage_raises():
    ptr = emu.Pointer.of(torch.zeros(4))
    with pytest.raises(IndexError):
        tl.load(ptr + emu._wrap(torch.tensor([4])))
    with pytest.raises(IndexError):
        tl.store(ptr + (-1), emu._wrap(torch.ones(())))


def test_a_view_reaches_the_storage_around_it():
    base = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    view = base[1:, 1:3]
    ptr = emu.Pointer.of(view)
    assert tl.load(ptr + 0).item() == 5.0
    assert tl.load(ptr + 4).item() == 9.0  # the next row of the storage
    assert tl.load(ptr + (-5)).item() == 0.0  # and the one before it


def test_pointer_reinterpretation_reads_float32_out_of_bytes():
    packed = torch.zeros(2, 12, dtype=torch.uint8)
    packed[1, 8:12] = torch.tensor([0.75], dtype=torch.float32).view(torch.uint8)
    as_float = (emu.Pointer.of(packed) + 20).to(tl.pointer_type(tl.float32))
    assert tl.load(as_float).item() == 0.75
    with pytest.raises(ValueError):
        (emu.Pointer.of(packed) + 1).to(tl.pointer_type(tl.float32))


def test_launch_runs_every_program_with_its_ids_and_binds_like_a_launch():
    def kernel(out, n: tl.constexpr, bias=0):
        i, j = tl.program_id(0), tl.program_id(1)
        tl.store(out + i * 3 + j, (i * 10 + j + n + bias).to(tl.float32))

    out = torch.zeros(6)
    emu.Kernel(kernel)[(2, 3)](out, 100, num_warps=4)  # launch option, not an argument
    assert out.tolist() == [100.0, 101.0, 102.0, 110.0, 111.0, 112.0]
    with pytest.raises(TypeError):
        emu.Kernel(kernel)[(1,)](out, 1, 2, 3)  # too many arguments
    with pytest.raises(TypeError):
        emu.Kernel(kernel)[(1,)](out, 1, nonsense=2)
    assert emu._program_id == [0, 0, 0]


def test_next_power_of_2_and_cdiv():
    assert [emu.triton.next_power_of_2(n) for n in (1, 2, 3, 64, 65, 144)] == [
        1,
        2,
        4,
        64,
        128,
        256,
    ]
    assert emu.triton.cdiv(7, 4) == 2 and emu.triton.cdiv(8, 4) == 2
