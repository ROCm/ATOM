# SPDX-License-Identifier: MIT
"""Check local GQA/SwiGLU and mixed TP patches against a dense export."""

from datetime import timedelta
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
from atomrl.engine.training.bridges.gpt import GPTDims, megatron_to_hf
from atomrl.engine.training.local_delta import (
    buckets,
    local_weights,
    merge_full,
    merge_patches,
    prepare,
)

from atom.weight_sync.codec import decode, encode
from atom.weight_sync.publication import Publication, Snapshot


@pytest.mark.parametrize("tp", [2, 4, 8])
def test_local_export(tp):
    dims = GPTDims(num_heads=16, num_kv_groups=8, head_dim=4, hidden=16, ffn=64)
    specs = [
        ("self_attention.linear_qkv.weight", (128, 16), 0),
        ("self_attention.linear_proj.weight", (16, 64), 1),
        ("mlp.linear_fc1.weight", (128, 16), 0),
        ("mlp.linear_fc2.weight", (16, 64), 1),
        ("input_layernorm.weight", (16,), None),
    ]
    full, recipes = {}, []
    for suffix, shape, axis in specs:
        name = "decoder.layers.0." + suffix
        full[name] = torch.randn(shape, dtype=torch.bfloat16)
        out = SimpleNamespace(name=name, shape=shape, tp_size=tp, tp_split_dim=axis)
        recipes.append(SimpleNamespace(local_name=name, outputs=(out,)))
    shards = []
    for rank in range(tp):
        params = {}
        for recipe in recipes:
            (out,) = recipe.outputs
            t = full[out.name]
            if "fc1" in out.name:
                t = torch.cat([half.chunk(tp)[rank] for half in t.chunk(2)])
            elif out.tp_split_dim is not None:
                t = t.chunk(tp, dim=out.tp_split_dim)[rank]
            params[out.name] = t
        engine = SimpleNamespace(
            _dims=dims,
            _stage_plan=lambda: recipes,
            module=SimpleNamespace(named_parameters=params.items),
        )
        (bucket,) = buckets(local_weights(engine, tp), tp, 1 << 20)
        entries, pieces, axes = bucket
        shards.append(torch.cat(pieces).view(torch.uint8))
    expected = list(megatron_to_hf(full.items(), dims))
    assert [e["name"] for e in entries] == [name for name, _ in expected]
    reference = torch.cat([t.flatten() for _, t in expected]).view(torch.uint8)
    assert torch.equal(merge_full(entries, axes, shards), reference)

    wires = []
    for rank, shard in enumerate(shards):
        before = shard.clone()
        words = shard.view(torch.int16)
        words[rank:-16:23] ^= 1
        if not rank:
            words[-1] ^= 1
        mode, wire = encode(shard, before, "index32")
        assert mode == "index32"
        wires.append(wire)
    patch = merge_patches(entries, axes, wires)
    assert torch.equal(
        decode("index32", patch, reference), merge_full(entries, axes, shards)
    )


def _publish(rank, rendezvous):
    dist.init_process_group(
        "gloo",
        init_method=rendezvous,
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=30),
    )
    local = torch.zeros(32, 16, dtype=torch.bfloat16)
    old = receiver = None
    try:
        for version, mode in enumerate(("full", "index32", "skip", "full", "full"), 1):
            if version == 2 and rank == 1:
                local[3, 0] = -0.0
            if version == 4 and rank == 1:
                old = None
            if version == 5:
                local.fill_(1)
            pending = Snapshot(version)
            result = list(
                prepare([("w", local, 1)], dist.group.WORLD, 4096, old, pending, True)
            )
            old = pending
            if rank:
                assert not result
                continue
            (bucket,) = result
            assert bucket.frame["mode"] == mode
            pub = Publication(version, receiver)
            _, actual = pub.unpack(bucket.frame, bucket.payload)
            receiver = pub.pending
            expected = torch.zeros(32, 32, dtype=torch.bfloat16)
            if version >= 2:
                expected[3, 16] = -0.0
            if version == 5:
                expected.fill_(1)
            assert torch.equal(expected.flatten().view(torch.uint8), actual)
    finally:
        dist.destroy_process_group()


def test_collective_fallback(tmp_path):
    torch.multiprocessing.spawn(
        _publish, args=((tmp_path / "store").as_uri(),), nprocs=2
    )
