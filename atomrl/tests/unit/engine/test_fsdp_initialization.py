# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

import sys

import pytest
import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import fully_shard


def test_repeated_model_loading_does_not_wrap_packing_itself(monkeypatch):
    from atomrl.engine.training import packing
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    def original(*args, **kwargs):
        return "original"

    monkeypatch.setitem(ALL_ATTENTION_FUNCTIONS, "sdpa", original)
    monkeypatch.setattr(packing, "_original_attn_fn", None)
    assert packing.patch_attention_for_packing()
    assert not packing.patch_attention_for_packing()
    assert packing._original_attn_fn is original
    assert ALL_ATTENTION_FUNCTIONS["sdpa"](None, None, None, None, None) == "original"


def test_offload_ipc_can_size_then_send_without_gpu_staging():
    from atomrl.engine.training.fsdp_engine import FSDP2Engine

    engine = FSDP2Engine({}, {"param_offload": True}, {})
    engine.module = torch.nn.Linear(2, 3)
    engine.module._atomrl_cpu_offload_policy = True
    params, _ = engine.get_per_tensor_param(stage_on_gpu=False)
    assert sum(t.numel() for _, t in params) == 9
    sent = dict(params)
    assert list(sent) == ["weight", "bias"]
    for name, param in engine.module.named_parameters():
        assert sent[name].device.type == "cpu"
        torch.testing.assert_close(sent[name], param)


def test_offload_policy_tracks_wrapping_not_process_group(monkeypatch):
    from atomrl.engine.training import fsdp_engine

    engine = fsdp_engine.FSDP2Engine({}, {"param_offload": True}, {})
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    assert not engine.uses_fsdp2_cpu_offload_policy
    engine.module = torch.nn.Linear(2, 2)
    engine.module._atomrl_cpu_offload_policy = True
    engine.optimizer = torch.optim.AdamW(engine.module.parameters())
    calls = []
    for name in (
        "load_fsdp_model_to_gpu",
        "offload_fsdp_model_to_cpu",
        "load_fsdp_optimizer",
        "offload_fsdp_optimizer",
    ):
        monkeypatch.setattr(fsdp_engine, name, lambda *args: calls.append(args))
    engine.to("cuda")
    engine.to("cpu")
    assert not calls


@pytest.mark.gpu
@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="Lumen queries GPU capability"
)
@pytest.mark.parametrize("norm", [torch.nn.RMSNorm, torch.nn.LayerNorm])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_lumen_norm_preserves_meta_layout(norm, dtype):
    from atomrl.lumen.config import LumenConfig

    for device in ("cpu", "meta"):
        model = torch.nn.Sequential(norm(8, device=device, dtype=dtype))
        LumenConfig()._patch_norms(model)
        assert type(model[0]) is not norm
        assert model[0].weight.dtype == dtype
        assert model[0].weight.device.type == device


@pytest.mark.parametrize("strategy", ["replicate", "full_shard"])
def test_non_distributed_factory_is_materialized(strategy, monkeypatch):
    from atomrl.engine.training.fsdp_backend import FSDP2Backend

    # A preceding GPU test may have installed Lumen's process-wide SDPA.
    hf_patch = sys.modules.get("atomrl.lumen.ops.attention.hf_patch")
    if hf_patch is not None and hf_patch._original_sdpa is not None:
        monkeypatch.setattr(
            torch.nn.functional, "scaled_dot_product_attention", hf_patch._original_sdpa
        )

    monkeypatch.setattr(dist, "is_initialized", lambda: False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    model = FSDP2Backend.build_sharded_model(
        "",
        {"tiny_lm": {"vocab_size": 17, "dim": 8, "n_layers": 1}},
        {"enabled": True, "strategy": strategy},
    )
    assert all(p.device.type == "cpu" for p in model.parameters())
    assert model(torch.ones((1, 3), dtype=torch.long)).shape == (1, 3, 17)


def test_layout_mismatch_fails_before_tensor_broadcast(monkeypatch):
    from atomrl.engine.training.fsdp_initialization import validate_model_layout

    monkeypatch.setattr(dist, "get_world_size", lambda: 2)

    monkeypatch.setattr(dist, "get_rank", lambda: 0)

    def gather(target, layout):
        target[:] = [layout, ([], [])]

    monkeypatch.setattr(dist, "all_gather_object", gather)
    with pytest.raises(ValueError, match="layouts or aliases differ"):
        validate_model_layout(torch.nn.Linear(2, 2))


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_offload_clips_local_gradients_with_global_norm(tmp_path, monkeypatch, dtype):
    from atomrl.engine.training.fsdp_engine import _clip_cpu_sharded_grad_norm_

    pytest.importorskip("torch.testing._internal.distributed.fake_pg")
    store = dist.FileStore(str(tmp_path / "rendezvous"), world_size=2)
    dist.init_process_group("fake", store=store, rank=0, world_size=2)
    try:
        mesh = init_device_mesh("cpu", (2,))
        model = torch.nn.Linear(1, 2, bias=False, dtype=dtype)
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
        torch.testing.assert_close(
            model.weight.grad.to_local(), torch.tensor([[1.5]], dtype=dtype)
        )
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


@pytest.mark.parametrize("rank", [0, 1, 2])
def test_cpu_checkpoint_restore_preserves_optimizer_parameters(tmp_path, rank):
    from atomrl.utils.fsdp_utils import restore_offloaded_model_weights

    pytest.importorskip("torch.testing._internal.distributed.fake_pg")
    store = dist.FileStore(str(tmp_path / "restore"), world_size=3)
    dist.init_process_group("fake", store=store, rank=rank, world_size=3)
    try:
        model = torch.nn.Linear(2, 5, bias=False)
        model.register_buffer("counter", torch.tensor([0.0]))
        fully_shard(model, mesh=init_device_mesh("cpu", (3,)))
        optimizer = torch.optim.AdamW(model.parameters())
        original = model.weight
        weights = torch.arange(10.0).reshape(5, 2)
        restore_offloaded_model_weights(
            model, {"weight": weights, "counter": torch.tensor([7.0])}
        )
        assert model.weight is original is optimizer.param_groups[0]["params"][0]
        torch.testing.assert_close(model.weight.to_local(), weights.chunk(3)[rank])
        torch.testing.assert_close(model.counter, torch.tensor([7.0]))
    finally:
        dist.destroy_process_group()


def test_async_optimizer_reload_keeps_cpu_parameter_state_on_cpu():
    from atomrl.trainer.async_trainer import AsyncRLTrainer

    param = torch.nn.Parameter(torch.ones(3))
    optimizer = torch.optim.AdamW([param], lr=0.1)
    param.grad = torch.ones_like(param)
    optimizer.step()
    trainer = AsyncRLTrainer.__new__(AsyncRLTrainer)
    trainer._optimizer = optimizer
    trainer._device = torch.device("cuda")
    trainer._reload_optimizer_to_gpu()
    assert all(value.device.type == "cpu" for value in optimizer.state[param].values())
    before = param.detach().clone()
    optimizer.step()
    assert not torch.equal(param, before)


def test_offload_clipping_uses_model_mesh_group(monkeypatch):
    from atomrl.utils import fsdp_utils

    model = torch.nn.Linear(2, 2)
    model._atomrl_cpu_offload_policy = True
    model._atomrl_fsdp_group = object()
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(
        fsdp_utils,
        "_clip_cpu_sharded_grad_norm_",
        lambda model, norm, device, group: group,
    )
    assert fsdp_utils.clip_fsdp_model_grad_norm_(model, 1.0) is model._atomrl_fsdp_group


def test_layout_reports_source_meta_in_one_gather(monkeypatch):
    from atomrl.engine.training.fsdp_initialization import validate_model_layout

    monkeypatch.setattr(dist, "get_world_size", lambda: 2)
    monkeypatch.setattr(dist, "get_rank", lambda: 1)
    calls = []

    def gather(target, report):
        calls.append(report)
        target[:] = [(report[0], ["weight"]), report]

    monkeypatch.setattr(dist, "all_gather_object", gather)
    with pytest.raises(ValueError, match="Source rank.*weight"):
        validate_model_layout(torch.nn.Linear(2, 2, device="meta"))
    assert len(calls) == 1
