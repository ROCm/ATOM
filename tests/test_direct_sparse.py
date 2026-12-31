# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Compare resident updates to the ordinary full loader on every TP rank."""

import sys
from pathlib import Path

import pytest
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from aiter_stub import atom_without_aiter, stubbed_aiter

with stubbed_aiter():
    from test_weight_sync_coverage import _dense_checkpoint, _dense_model, _Runner

    from atom.rollout.sparse_loader import DirectLoader
    from atom.weight_sync.publication import Publication


@pytest.fixture(autouse=True)
def linear_stack():
    with atom_without_aiter():
        yield


def _linear(cls, rank, rows, cols, dim=0):
    from atom.model_ops.linear import LinearBase

    # Exercise the actual layer loaders without constructing a distributed group.
    m = cls.__new__(cls)
    nn.Module.__init__(m)
    m.tp_size, m.tp_rank, m.tp_dim = 4, rank, dim
    m._k_padded = False
    m.weight = nn.Parameter(torch.zeros(rows, cols, dtype=torch.bfloat16), False)
    m.weight.weight_loader_process = LinearBase.weight_loader_process
    return m


def _model(rank):
    from atom.model_ops.linear import (
        ColumnParallelLinear,
        MergedColumnParallelLinear,
        QKVParallelLinear,
        RowParallelLinear,
    )

    model = nn.Module()
    model.col = _linear(ColumnParallelLinear, rank, 4, 16)
    model.row = _linear(RowParallelLinear, rank, 16, 4, 1)
    model.qkv = qkv = _linear(QKVParallelLinear, rank, 9, 16)
    qkv.num_heads, qkv.num_kv_heads, qkv.num_kv_head_replicas = 2, 1, 2
    qkv.head_size, qkv.v_head_size = 2, 3
    model.merged = m = _linear(MergedColumnParallelLinear, rank, 8, 16)
    m._ckpt_output_sizes = m.output_sizes = [12, 20]
    model.packed_modules_mapping = {
        "q_proj": ("qkv", "q"),
        "k_proj": ("qkv", "k"),
        "v_proj": ("qkv", "v"),
        "gate_proj": ("merged", 0),
        "up_proj": ("merged", 1),
    }
    return model


def _pack(weights):
    meta, offset, pieces = [], 0, []
    for name, w in weights.items():
        data = w.view(torch.uint8).flatten()
        meta.append(
            {
                "name": name,
                "shape": list(w.shape),
                "dtype": "bfloat16",
                "offset": offset,
                "nbytes": data.numel(),
            }
        )
        offset += data.numel()
        pieces.append(data)
    return meta, torch.cat(pieces)


def _step(runner, weights, version, bases, codec, require_full=False):
    tx, rx = (Publication(version, b, direct=True) for b in bases)
    frame, data = tx.pack(*_pack(weights), codec)
    runner._open_sync()
    loader = DirectLoader(runner, require_full)
    batch = loader.unpack(rx, frame, data)
    runner._write_batch("RDMA", batch, complete=False, require_full=False)
    runner._complete_sync(require_full)
    return (tx.pending, rx.pending), loader


@pytest.mark.parametrize("rank", range(4))
@pytest.mark.parametrize(
    "codec", ["index32", "bitmap", "gap_delta", "gap12d4", "compact"]
)
def test_direct_shards_match_dense_loader(rank, codec):
    runner, reference = _Runner(_model(rank)), _Runner(_model(rank))
    weights = {
        f"{name}.weight": torch.zeros(n, 16, dtype=torch.bfloat16)
        for name, n in zip(
            ("row", "col", "q_proj", "k_proj", "v_proj", "gate_proj", "up_proj"),
            (16, 16, 16, 4, 6, 12, 20),
        )
    }
    bases = (None, None)
    addresses = [p.data_ptr() for p in runner.model.parameters()]
    for version, stride in enumerate((1, 9, 0, 17), 1):
        if stride:
            for w in weights.values():
                w.view(-1)[::stride] += version
                w.view(-1)[-1] -= version
        bases, loader = _step(runner, weights, version, bases, codec)
        reference.update_weights(list(weights.items()))
        assert loader.shadow_bytes == 0
        assert loader.direct == (0 if version == 1 else len(weights))
        assert addresses == [p.data_ptr() for p in runner.model.parameters()]
        for p, target in zip(runner.model.parameters(), reference.model.parameters()):
            assert torch.equal(p.view(torch.int16), target.view(torch.int16))


def test_mixed_custom_loader_and_direct():
    runner = _Runner(_dense_model())
    weights = _dense_checkpoint()
    bases, _ = _step(runner, weights, 1, (None, None), "auto")
    for w in weights.values():
        w.flatten()[0] = 3
    _, loader = _step(runner, weights, 2, bases, "auto")
    assert loader.direct == 1
    assert loader.shadow_bytes == sum(
        w.numel() * 2 for name, w in weights.items() if "o_proj" not in name
    )
    ref = _Runner(_dense_model())
    ref.update_weights(list(weights.items()))
    for p, expected in zip(runner.model.parameters(), ref.model.parameters()):
        assert torch.equal(p, expected)


@pytest.mark.parametrize("reason", ["intervening_sync", "require_full", "rebind"])
def test_direct_rejects_invalid_resident_base(reason):
    runner = _Runner(_dense_model())
    weights = _dense_checkpoint()
    bases, _ = _step(runner, weights, 1, (None, None), "auto")
    if reason == "intervening_sync":
        runner.update_weights(list(weights.items()))
    if reason == "rebind":
        p = runner.model.attn.o_proj.weight
        p.data = p.data.clone()
    with pytest.raises(ValueError, match="full resync"):
        _step(runner, weights, 2, bases, "auto", reason == "require_full")


@pytest.mark.parametrize(
    "codec", ["index32", "bitmap", "gap_delta", "gap12d4", "compact"]
)
def test_adjacent_shadows_survive_loader_mutation_and_padding(codec):
    runner = _Runner(_dense_model())
    sender = receiver = None
    entries = [
        {
            "name": f"model.experts.{i}.weight",
            "shape": [4, 32],
            "dtype": "bfloat16",
            "offset": offset,
            "nbytes": 256,
        }
        for i, offset in enumerate([4, 260, 520, 776])
    ]
    data = torch.zeros(1032, dtype=torch.uint8)
    for version in range(1, 5):
        runner._resident_epoch = version
        loader = DirectLoader(runner, False)
        pub = Publication(version, sender, direct=True)
        recv = Publication(version, receiver, direct=True)
        if version in (2, 3):
            # Last and first words around both contiguous and padded boundaries.
            data.view(torch.int16)[[129, 130, 257, 258, 260, 387, 388]] = version
        frame, payload = pub.pack(entries, data.clone(), codec)
        if version > 1:
            assert frame["mode"] != "full"
        weights = loader.unpack(recv, frame, payload.clone())
        sender, receiver = pub.pending, recv.pending
        assert len(receiver.buckets[0][1].parts) == 2
        assert loader.shadow_bytes == 1024
        assert len(weights) == len(entries)
        for entry, (name, value) in zip(entries, weights):
            assert name == entry["name"]
            assert list(value.shape) == entry["shape"]
            start = entry["offset"]
            assert torch.equal(
                value.view(torch.uint8).flatten(), data[start : start + 256]
            )
            value.fill_(3)
