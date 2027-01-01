# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

import json

import pytest
import torch
from atomrl.dcp_weights import convert, load_weights
from safetensors.torch import save_file


def test_invalid_conversion(tmp_path):
    save_file({"weight": torch.ones(2)}, tmp_path / "model.safetensors")
    output = tmp_path / "dcp"
    with pytest.raises(ValueError, match="positive"):
        convert(tmp_path, output, chunk_bytes=0)
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"bias": "model.safetensors"}})
    )
    with pytest.raises(ValueError, match="Inconsistent"):
        convert(tmp_path, output)
    assert not output.exists()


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


@pytest.mark.parametrize("duplicate", ["omitted", "identical", "conflicting"])
def test_shared_weights(tmp_path, duplicate):
    model = torch.nn.Sequential(
        torch.nn.Linear(2, 2, bias=False, device="meta"),
        torch.nn.Linear(2, 2, bias=False, device="meta"),
    )
    model[1].weight = model[0].weight
    weight = torch.randn(2, 2)
    state = {"0.weight": weight}
    if duplicate != "omitted":
        state["1.weight"] = weight.clone()
        if duplicate == "conflicting":
            state["1.weight"][0, 0] += 1
    save_file(state, tmp_path / "model.safetensors")
    convert(tmp_path, tmp_path / "dcp")
    if duplicate == "conflicting":
        with pytest.raises(ValueError, match="Conflicting tied weights"):
            load_weights(model, tmp_path / "dcp", "cpu")
        return
    load_weights(model, tmp_path / "dcp", "cpu", cpu_offload=True)
    assert model[0].weight is model[1].weight
    torch.testing.assert_close(model[1].weight, weight)


def _load_rank(rank, rendezvous, path):
    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import fully_shard

    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2)
    try:
        model = torch.nn.Linear(3, 5, bias=False, device="meta")
        model.register_buffer("rope", torch.tensor([rank + 1.0]), persistent=False)
        fully_shard(model, mesh=init_device_mesh("cpu", (2,)))
        with pytest.raises(RuntimeError, match="rank 1: FileNotFoundError"):
            load_weights(model, path if rank == 0 else path / "missing", "cpu")
        load_weights(model, path, "cpu")
        torch.testing.assert_close(model.rope, torch.ones(1))
        expected = torch.arange(15.0).reshape(5, 3).chunk(2)[rank]
        torch.testing.assert_close(model.weight.to_local(), expected)

        tied = torch.nn.Sequential(
            torch.nn.Linear(3, 5, bias=False, device="meta"),
            torch.nn.Linear(3, 5, bias=False, device="meta"),
        )
        tied[1].weight = tied[0].weight
        fully_shard(tied, mesh=init_device_mesh("cpu", (2,)))
        with pytest.raises(RuntimeError, match="rank 1: ValueError: Conflicting tied"):
            load_weights(tied, path.parent / "conflict", "cpu")
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not torch.distributed.is_gloo_available(), reason="requires Gloo")
def test_reshard(tmp_path):
    save_file(
        {"weight": torch.arange(15.0).reshape(5, 3)}, tmp_path / "model.safetensors"
    )
    output = tmp_path / "dcp"
    convert(tmp_path, output, chunk_bytes=24)
    import torch.distributed.checkpoint as dcp

    metadata = dcp.FileSystemReader(output).read_metadata()
    chunks = metadata.state_dict_metadata["weight"].chunks
    assert [chunk.sizes[0] for chunk in chunks] == [2, 2, 1]
    weight = torch.arange(15.0).reshape(5, 3)
    other = weight.clone()
    other[-1, 0] += 1  # Only rank 1 owns the conflicting row.
    save_file({"0.weight": weight, "1.weight": other}, tmp_path / "model.safetensors")
    convert(tmp_path, tmp_path / "conflict", chunk_bytes=24)
    torch.multiprocessing.spawn(
        _load_rank, args=((tmp_path / "store").as_uri(), output), nprocs=2
    )


def test_non_ray_trainer_dcp_setup(monkeypatch):
    from atomrl.core.config import AtomRLConfig, FSDPEngineConfig
    from atomrl.trainer.rl_trainer import EngineRegistry, RLTrainer

    assert FSDPEngineConfig("fsdp2", -1, False, True).optimizer_offload
    config = AtomRLConfig()
    config.controller.ray.enabled = False
    config.policy.model_name = "local-model"
    config.policy.generation_backend = "hf"
    config.policy.training.fsdp_cfg = {"dcp_path": "/model-dcp"}

    class StopSetup(Exception):
        pass

    def capture_engine(**kwargs):
        assert kwargs["engine_config"]["dcp_path"] == "/model-dcp"
        raise StopSetup

    monkeypatch.setattr(
        EngineRegistry, "get_engine_cls", lambda **kwargs: capture_engine
    )
    with pytest.raises(StopSetup):
        RLTrainer(config).setup()
