# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""What `UvaGather` refuses before any launch: a shard whose weight is not
at the alignment its kernels' row reads assume (`SHARD_ALIGN`), ids of other
layers, and an output whose rows are not where the kernels write them
(`check_out`, which `engram_snapshot`'s gather shares).

Against the stand-in AITER/Triton, so Pre Checkin (no AITER, no Triton) runs
this file."""

from types import SimpleNamespace

import pytest
import torch
from aiter_stub import atom_without_aiter

with atom_without_aiter() as load:
    uva_mod = load("atom.model_ops.engram.device.uva")

HEAD_DIM = 8


def _table():
    weight = torch.zeros(4, HEAD_DIM, dtype=torch.bfloat16)
    return SimpleNamespace(
        head_dim=HEAD_DIM,
        quantized=False,
        block_size=None,
        registered_shard=lambda: (weight, weight, 0, 4),
    )


def _bind(monkeypatch, address, layers=1):
    """A gather of ``layers`` tables whose shards the device sees at
    ``address``, of both of 2 heads."""
    monkeypatch.setattr(uva_mod, "shard_device_address", lambda shard: address)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda device: SimpleNamespace(multi_processor_count=256),
    )
    return uva_mod.UvaGather(
        {layer: _table() for layer in range(layers)},
        "cpu",
        head_start=0,
        local_heads=2,
        total_heads=2,
    )


@pytest.mark.parametrize("address", [0x1000, 0x1010, 0x7F00_0000_0000])
def test_a_shard_at_its_alignment_binds(monkeypatch, address):
    assert _bind(monkeypatch, address).rows[0, 0] == address


@pytest.mark.parametrize("address", [0x1002, 0x1008, 0x100C])
def test_a_misaligned_shard_is_refused(monkeypatch, address):
    with pytest.raises(ValueError, match=f"multiple of {uva_mod.SHARD_ALIGN} B"):
        _bind(monkeypatch, address)


def test_the_output_holds_a_layers_rows_contiguously(monkeypatch):
    gather = _bind(monkeypatch, 0x1000, layers=2)
    gather.check_out(torch.empty(2, 3, 2, HEAD_DIM), 3)
    # the layers apart: the kernels take the layer stride as an argument
    gather.check_out(torch.empty(2, 5, 2, HEAD_DIM)[:, :3], 3)
    for out in (
        torch.empty(2, 3, 1, HEAD_DIM),
        torch.empty(1, 3, 2, HEAD_DIM),
        torch.empty(2, 3, 2, 2 * HEAD_DIM)[..., :HEAD_DIM],
        torch.empty(2, 3, 4, HEAD_DIM)[:, :, :2],
        torch.empty(2, 2, 3, HEAD_DIM).transpose(1, 2),
    ):
        with pytest.raises(ValueError, match="engram UVA output is"):
            gather.check_out(out, 3)


def test_ids_of_other_layers_are_refused(monkeypatch):
    gather = _bind(monkeypatch, 0x1000)
    with pytest.raises(ValueError, match="not of 1 layers"):
        gather(torch.zeros(2, 3, 2, dtype=torch.int64), torch.empty(1, 3, 2, HEAD_DIM))
