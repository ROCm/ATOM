# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import torch
from aiter_stub import atom_without_aiter


def test_gugu_repack_keeps_each_source_exponent():
    with atom_without_aiter() as load:
        pack = load("atom.model_ops.fused_moe.mori_v2_shared_expert").repack_gate_up

    # Each source has two 32x32 row and column blocks. Gate and up alternate
    # which has the larger exponent; each half-block has distinct payloads.
    gate = torch.arange(1, 65).float().repeat(64, 1)
    up = (torch.arange(64).float() % 16 + 4)[:, None].repeat(1, 64)
    source = torch.cat((gate, -up)).to(torch.float8_e4m3fn)
    scale = torch.tensor([[120, 124], [124, 120], [122, 121], [120, 121]])
    scale = scale.to(torch.uint8)

    packed, packed_scale = pack(source, scale)
    assert packed_scale.tolist() == [[122, 124], [122, 124], [124, 121], [124, 121]]

    def decode(codes, scales):
        expanded = scales.to(torch.int32).repeat_interleave(32, 0)
        expanded = expanded.repeat_interleave(32, 1)
        return torch.ldexp(codes.float(), expanded - 127)

    original = decode(source, scale)
    actual = decode(packed, packed_scale)
    assert torch.equal(actual[0::2], original[:64])
    assert torch.equal(actual[1::2], original[64:])
