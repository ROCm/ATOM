# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

import pytest
import torch
import torch.distributed as dist
from atomrl.engine.training.hf_shard_loader import (
    _materialize_local_parameter,
    load_cpu_parameter_shards,
    move_cpu_parameters_to_meta,
    restore_offloaded_model_weights,
)
from torch.distributed.device_mesh import DeviceMesh, init_device_mesh
from torch.distributed.fsdp import CPUOffloadPolicy, fully_shard
from torch.distributed.tensor import DTensor, Shard


@pytest.fixture(scope="module")
def checkpoints(tmp_path_factory):
    from safetensors.torch import load_file, save_file
    from transformers import Qwen3Config, Qwen3ForCausalLM

    config = Qwen3Config(
        vocab_size=17,
        hidden_size=16,
        intermediate_size=21,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=4,
        tie_word_embeddings=True,
    )
    model = Qwen3ForCausalLM(config).bfloat16()
    tmp_path = tmp_path_factory.mktemp("qwen3-safetensors")
    single = tmp_path / "single"
    indexed = tmp_path / "indexed"
    model.save_pretrained(single)
    model.save_pretrained(indexed, max_shard_size=512)
    assert (single / "model.safetensors").is_file()
    assert (indexed / "model.safetensors.index.json").is_file()

    both = tmp_path / "both"
    different = tmp_path / "different"
    weights = load_file(single / "model.safetensors")
    embeddings = weights["model.embed_tokens.weight"]
    for checkpoint_dir, lm_head in (
        (both, embeddings.clone()),
        (different, embeddings + 1),
    ):
        config.save_pretrained(checkpoint_dir)
        save_file(
            {**weights, "lm_head.weight": lm_head}, checkpoint_dir / "model.safetensors"
        )
    return [(single, True), (indexed, True), (both, True), (different, False)]


@pytest.mark.parametrize("rank", [0, 1, 2])
@pytest.mark.parametrize("param_offload", [False, True])
def test_shards_from_pretrained_preserve_hf_parameters_and_buffers(
    checkpoints, rank, param_offload, tmp_path
):
    from transformers import AutoModelForCausalLM

    pytest.importorskip("torch.testing._internal.distributed.fake_pg")
    world_size = 3
    store = dist.FileStore(str(tmp_path / "rendezvous"), world_size=world_size)
    dist.init_process_group("fake", store=store, rank=rank, world_size=world_size)
    try:
        mesh = init_device_mesh("cpu", (world_size,))
        offload = (
            {"offload_policy": CPUOffloadPolicy(pin_memory=False)}
            if param_offload
            else {}
        )
        for checkpoint_dir, tied in checkpoints:
            model = AutoModelForCausalLM.from_pretrained(
                checkpoint_dir, dtype=torch.float32
            )
            model.register_buffer("persistent_test_buffer", torch.tensor([3.0]))
            model.model.norm.weight.requires_grad_(False)
            buffers = {name: buffer.clone() for name, buffer in model.named_buffers()}
            assert (model.lm_head.weight is model.model.embed_tokens.weight) == tied

            sources = move_cpu_parameters_to_meta(model)
            assert all(p.is_meta for p in model.parameters())
            assert (model.lm_head.weight is model.model.embed_tokens.weight) == tied
            for layer in model.model.layers:
                fully_shard(layer, mesh=mesh, **offload)
            fully_shard(model, mesh=mesh, **offload)
            load_cpu_parameter_shards(model, sources, torch.device("cpu"))

            assert (model.lm_head.weight is model.model.embed_tokens.weight) == tied
            for name, param in model.named_parameters(remove_duplicate=False):
                assert isinstance(param, DTensor)
                source = sources[name].detach()
                chunks = source.chunk(world_size)
                expected = chunks[rank] if rank < len(chunks) else source[:0]
                torch.testing.assert_close(param.to_local(), expected, rtol=0, atol=0)
                assert param.requires_grad == sources[name].requires_grad
            for name, buffer in model.named_buffers():
                torch.testing.assert_close(buffer, buffers[name], rtol=0, atol=0)

            if param_offload:
                params_before = dict(model.named_parameters())
                full_state = {
                    name: source.detach() + 1 for name, source in sources.items()
                }
                full_state["persistent_test_buffer"] = torch.tensor([7.0])
                restore_offloaded_model_weights(model, full_state)
                for name, param in model.named_parameters():
                    assert param is params_before[name]
                    chunks = full_state[name].chunk(world_size)
                    expected = (
                        chunks[rank] if rank < len(chunks) else full_state[name][:0]
                    )
                    torch.testing.assert_close(
                        param.to_local(), expected, rtol=0, atol=0
                    )
                torch.testing.assert_close(
                    model.persistent_test_buffer, torch.tensor([7.0])
                )
    finally:
        dist.destroy_process_group()


def test_offloaded_shard_keeps_gpu_mesh_without_allocating_gpu_memory(tmp_path):
    pytest.importorskip("torch.testing._internal.distributed.fake_pg")
    store = dist.FileStore(str(tmp_path / "rendezvous"), world_size=2)
    dist.init_process_group("fake", store=store, rank=1, world_size=2)
    try:
        # The target layout is a GPU mesh, but materializing the CPU shard
        # must also work on a build with no GPU runtime.
        mesh = DeviceMesh("cuda", [0, 1], _init_backend=False)
        target = DTensor.from_local(
            torch.empty((2, 4), device="meta"),
            mesh,
            (Shard(0),),
            shape=torch.Size((5, 4)),
            stride=(4, 1),
        )
        local = torch.arange(8, dtype=torch.float32).reshape(2, 4)
        param = _materialize_local_parameter(
            "weight", target, local, torch.device("cpu")
        )
        assert param.device == torch.device("cpu")
        assert param.device_mesh == mesh
        assert param.placements == target.placements
        assert param.shape == target.shape
        torch.testing.assert_close(param.to_local(), local, rtol=0, atol=0)
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("load_hf_shards_from_cpu", [False, True])
def test_fsdp2_cpu_offload_runtime_is_independent_of_weight_loading(
    load_hf_shards_from_cpu, monkeypatch
):
    from atomrl.engine.training import fsdp_engine

    engine = fsdp_engine.FSDP2Engine(
        model_config={},
        engine_config={
            "param_offload": True,
            "load_hf_shards_from_cpu": load_hf_shards_from_cpu,
        },
        optimizer_config={},
    )
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    assert engine.uses_fsdp2_cpu_offload_policy
    assert not engine.is_param_offload_enabled

    engine.module = torch.nn.Linear(1, 1)
    engine.optimizer = torch.optim.SGD(engine.module.parameters(), lr=0.1)
    move_calls = []
    monkeypatch.setattr(fsdp_engine, "load_fsdp_model_to_gpu", move_calls.append)
    monkeypatch.setattr(fsdp_engine, "offload_fsdp_model_to_cpu", move_calls.append)
    engine.to("cuda", optimizer=False)
    engine.to("cpu", optimizer=False)
    assert not move_calls

    def clip_cpu_shards(model, max_norm, device, group):
        assert model is engine.module
        assert max_norm == engine.optimizer_config.clip_grad
        assert device == torch.device("cuda", 0)
        assert group is engine.get_data_parallel_group()
        return torch.tensor(2.0)

    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(fsdp_engine, "_clip_cpu_sharded_grad_norm_", clip_cpu_shards)
    assert engine.optimizer_step() == 2.0


def test_offload_clips_local_gradients_with_global_norm(tmp_path, monkeypatch):
    from atomrl.engine.training.fsdp_engine import _clip_cpu_sharded_grad_norm_

    pytest.importorskip("torch.testing._internal.distributed.fake_pg")
    store = dist.FileStore(str(tmp_path / "rendezvous"), world_size=2)
    dist.init_process_group("fake", store=store, rank=0, world_size=2)
    try:
        mesh = init_device_mesh("cpu", (2,))
        model = torch.nn.Linear(1, 2, bias=False)
        fully_shard(model, mesh=mesh)
        model.weight.grad = torch.full_like(model.weight, 3.0)

        def sum_squared_norms(value, *, group):
            assert group is mesh.get_group()
            torch.testing.assert_close(value, torch.tensor(9.0))
            value.add_(16.0)

        monkeypatch.setattr(dist, "all_reduce", sum_squared_norms)
        norm = _clip_cpu_sharded_grad_norm_(
            model, 2.5, torch.device("cpu"), mesh.get_group()
        )
        torch.testing.assert_close(norm, torch.tensor(5.0))
        torch.testing.assert_close(model.weight.grad.to_local(), torch.tensor([[1.5]]))
    finally:
        dist.destroy_process_group()


def test_offload_rank_without_gradients_still_reduces(monkeypatch):
    from atomrl.engine.training.fsdp_engine import _clip_cpu_sharded_grad_norm_

    group = object()

    def sum_squared_norms(value, *, group):
        torch.testing.assert_close(value, torch.tensor(0.0))
        value.fill_(16.0)

    monkeypatch.setattr(dist, "all_reduce", sum_squared_norms)
    norm = _clip_cpu_sharded_grad_norm_(
        torch.nn.Identity(), 2.5, torch.device("cpu"), group
    )
    torch.testing.assert_close(norm, torch.tensor(4.0))
