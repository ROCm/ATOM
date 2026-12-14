# SPDX-License-Identifier: MIT
# Copyright (c) 2026 ATOM Project Contributors

import json

import pytest
import torch
from atomrl.dcp_weights import convert, load_weights
from safetensors.torch import save_file


def test_indexed_weights(tmp_path):
    model = torch.nn.Linear(5, 3, device="meta")
    model.register_buffer("rope", torch.arange(3), persistent=False)
    weights = {"weight": torch.randn(3, 5), "bias": torch.randn(3)}
    mapping = {key: key + ".safetensors" for key in weights}
    for key, tensor in weights.items():
        save_file({key: tensor}, tmp_path / mapping[key])
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": mapping})
    )
    output = tmp_path / "dcp"
    convert(tmp_path, output)
    load_weights(model, output, "cpu")
    for key, tensor in weights.items():
        torch.testing.assert_close(model.state_dict()[key], tensor)
    torch.testing.assert_close(model.rope, torch.arange(3))
    with pytest.raises(FileExistsError):
        convert(tmp_path, output)
    with pytest.raises(ValueError, match="shape mismatch"):
        load_weights(torch.nn.Linear(4, 3), output, "cpu")
    with pytest.raises(ValueError, match="key mismatch"):
        load_weights(torch.nn.Linear(5, 3, bias=False), output, "cpu")


def test_shared_weights(tmp_path):
    model = torch.nn.Sequential(
        torch.nn.Linear(2, 2, bias=False, device="meta"),
        torch.nn.Linear(2, 2, bias=False, device="meta"),
    )
    model[1].weight = model[0].weight
    weight = torch.randn(2, 2)
    save_file({"0.weight": weight}, tmp_path / "model.safetensors")
    convert(tmp_path, tmp_path / "dcp")
    load_weights(model, tmp_path / "dcp", "cpu", cpu_offload=True)
    assert model[0].weight is model[1].weight
    torch.testing.assert_close(model[1].weight, weight)


def _load_rank(rank, rendezvous, path, backend="gloo", size=2):
    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import fully_shard

    if backend == "fake":
        from torch.testing._internal.distributed.fake_pg import FakeStore

        dist.init_process_group(backend, store=FakeStore(), rank=rank, world_size=size)
    else:
        dist.init_process_group(
            backend, init_method=rendezvous, rank=rank, world_size=size
        )
    try:
        model = torch.nn.Linear(3, 5, bias=False, device="meta")
        fully_shard(model, mesh=init_device_mesh("cpu", (size,)))
        load_weights(model, path, "cpu")
        expected = torch.arange(15.0).reshape(5, 3).chunk(size)[rank]
        torch.testing.assert_close(model.weight.to_local(), expected)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not torch.distributed.is_gloo_available(), reason="requires Gloo")
def test_reshard(tmp_path):
    save_file(
        {"weight": torch.arange(15.0).reshape(5, 3)}, tmp_path / "model.safetensors"
    )
    output = tmp_path / "dcp"
    convert(tmp_path, output)
    torch.multiprocessing.spawn(
        _load_rank, args=((tmp_path / "store").as_uri(), output), nprocs=2
    )


def _fake_rank(rank, output):
    from functools import partial

    import torch.distributed.checkpoint as dcp

    # Fake process groups cannot exchange planner objects.
    dcp.load = partial(dcp.load, no_dist=True)
    _load_rank(rank, None, output, "fake", 2)


def test_fsdp_materialization(tmp_path):
    save_file(
        {"weight": torch.arange(15.0).reshape(5, 3)}, tmp_path / "model.safetensors"
    )
    output = tmp_path / "dcp"
    convert(tmp_path, output)
    torch.multiprocessing.spawn(_fake_rank, args=(output,), nprocs=2)
