# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

from __future__ import annotations

import io
import math
from types import SimpleNamespace

import pytest
import torch
from atomrl.trainer.dspark_optimizer import build_dspark_optimizer
from torch import distributed as dist
from torch import nn
from torch.distributed.checkpoint.state_dict import StateDictOptions

from tests.unit.optimizer_manager_loader import install_optimizer_manager


@pytest.fixture(autouse=True)
def optimizer_manager(monkeypatch):
    return install_optimizer_manager(monkeypatch)


@pytest.fixture
def distributed(request, tmp_path):
    use_dcp = request.param
    if not use_dcp or not dist.is_gloo_available() or dist.is_initialized():
        yield use_dcp
        return
    dist.init_process_group(
        "gloo", init_method=(tmp_path / "store").as_uri(), rank=0, world_size=1
    )
    try:
        yield use_dcp
    finally:
        dist.destroy_process_group()


def _policy(**kwargs):
    return SimpleNamespace(
        **{
            "optimizer": "adamw",
            "learning_rate": 0.015,
            "weight_decay": 0.01,
            "warmup_ratio": 0.2,
            "min_lr": 0.003,
            "lr_decay_style": "cosine",
            **kwargs,
        }
    )


def _draft():
    model = nn.Module()
    rng = torch.Generator().manual_seed(7)
    for name, shape in [
        ("fc", (4, 3)),
        ("markov_w1", (6, 3)),
        ("embed_tokens", (6, 3)),
        ("lm_head", (6, 3)),
        ("codebook", (6, 3)),
        ("markov_w2", (6, 3)),
        ("confidence_head", (1, 4)),
        ("column_vector", (3, 1)),
        ("bias", (3,)),
        ("norm", (3,)),
        ("mlp", (3, 4)),
        ("rank_three", (2, 2, 2)),
        ("frozen", (4, 3)),
    ]:
        model.register_parameter(
            name,
            nn.Parameter(
                torch.randn(shape, generator=rng).bfloat16(),
                requires_grad=name != "frozen",
            ),
        )
    return model


def _set_gradients(model, seed):
    rng = torch.Generator().manual_seed(seed)
    for param in model.parameters():
        if param.requires_grad:
            param.grad = torch.randn(param.shape, generator=rng).to(param.dtype)


def _lrs(optimizer):
    return [group["lr"] for group in optimizer.param_groups]


@pytest.mark.parametrize("missing", ["optimizer", None])
def test_default_is_fp32_master_adamw(optimizer_manager, missing):
    model = _draft()
    policy = _policy()
    if missing:
        delattr(policy, missing)  # A policy without an optimizer name is AdamW.
    actual, scheduler = build_dspark_optimizer(model, policy, total_steps=10)
    expected = optimizer_manager.FP32MasterWeightOptimizer(
        model.parameters(), torch.optim.AdamW, lr=0.015, weight_decay=0.01
    )
    assert actual.scheduler is scheduler
    assert scheduler.optimizer is actual
    assert len(actual.param_groups) == 1
    assert {
        k: v
        for k, v in actual.param_groups[0].items()
        if k not in {"params", "initial_lr", "lr"}
    } == {
        k: v for k, v in expected.param_groups[0].items() if k not in {"params", "lr"}
    }


@pytest.mark.parametrize(
    "fields", [{"optimizer": "muon"}, {"optimizer": None, "optimizer_type": "sgd"}]
)
def test_non_adamw_optimizer_is_refused(fields):
    with pytest.raises(ValueError, match="supports only 'adamw'"):
        build_dspark_optimizer(_draft(), _policy(**fields), total_steps=10)


def test_draft_optimizer_overrides_do_not_mutate_policy():
    model = _draft()
    policy = _policy(optimizer="adamw", warmup_ratio=0, lr_decay_style="constant")

    optimizer, _ = build_dspark_optimizer(
        model,
        policy,
        total_steps=10,
        learning_rate=0.123,
        weight_decay=0.456,
    )

    assert optimizer.get_learning_rate() == pytest.approx(0.123)
    assert optimizer.param_groups[0]["weight_decay"] == pytest.approx(0.456)
    assert policy.learning_rate == pytest.approx(0.015)
    assert policy.weight_decay == pytest.approx(0.01)


def test_zero_grad_norm_is_ineligible_and_does_not_update():
    model = _draft()
    optimizer, _ = build_dspark_optimizer(
        model, _policy(warmup_ratio=0), total_steps=10
    )
    before = [parameter.detach().clone() for parameter in optimizer.fp32_params]
    for parameter in model.parameters():
        if parameter.requires_grad:
            parameter.grad = torch.zeros_like(parameter)

    norm = optimizer.clip_grad_norm(0.25)

    assert norm == 0
    assert all(
        torch.equal(parameter, original)
        for parameter, original in zip(optimizer.fp32_params, before, strict=True)
    )


@pytest.mark.parametrize("min_lr", [0.0, 0.003])
def test_draft_follows_warmup_and_cosine(min_lr):
    policy = _policy(min_lr=min_lr)
    optimizer, scheduler = build_dspark_optimizer(_draft(), policy, total_steps=10)
    for step in range(11):
        floor = min_lr / policy.learning_rate
        factor = (
            step / 2
            if step <= 2
            else floor + (1 - floor) * (1 + math.cos(math.pi * (step - 2) / 8)) / 2
        )
        assert _lrs(optimizer) == pytest.approx([factor * policy.learning_rate])
        optimizer.step()
        scheduler.step()


@pytest.mark.parametrize(
    "distributed", [False, True], ids=["plain", "dcp"], indirect=True
)
def test_same_run_checkpoint_restores_exact_next_update(distributed):
    options = StateDictOptions(full_state_dict=True, cpu_offload=True)
    policy = _policy()
    model = _draft()
    optimizer, scheduler = build_dspark_optimizer(model, policy, total_steps=10)
    optimizer.step()  # Mark step called for PyTorch's scheduler ordering check.

    def update(model, optimizer, scheduler, seed):
        optimizer.zero_grad()
        _set_gradients(model, seed)
        optimizer.step_with_grad_norm(max_grad_norm=1.0)
        scheduler.step()

    for seed in range(4):
        update(model, optimizer, scheduler, seed)
    # Match the trainer's storage: the DCP optimizer dictionary uses names,
    # while the full-precision values themselves live in fp32_params.
    payload = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": (
            optimizer.distributed_state_dict(model, options)
            if distributed
            else optimizer.state_dict()
        ),
        "scheduler_state_dict": scheduler.state_dict(),
    }
    if distributed:
        payload["fp32_params"] = [p.detach().clone() for p in optimizer.fp32_params]
        named_state = payload["optimizer_state_dict"]["state"]
        assert "exp_avg" in named_state["fc"]
        assert "exp_avg" in named_state["markov_w1"]
    serialized = io.BytesIO()
    torch.save(payload, serialized)
    serialized.seek(0)
    saved = torch.load(serialized, weights_only=True)

    restored = _draft()
    restored_optimizer, restored_scheduler = build_dspark_optimizer(
        restored, policy, total_steps=10
    )
    restored.load_state_dict(saved["model_state_dict"])
    if distributed:
        restored_optimizer.load_distributed_state_dict(
            restored, saved["optimizer_state_dict"], options
        )
        with torch.no_grad():
            for dest, src in zip(
                restored_optimizer.fp32_params, saved["fp32_params"], strict=True
            ):
                dest.copy_(src)
    else:
        restored_optimizer.load_state_dict(saved["optimizer_state_dict"])
    restored_scheduler.load_state_dict(saved["scheduler_state_dict"])

    def normalized_groups(groups):
        # DCP can deserialize tuple-valued options as lists.
        return [
            {k: tuple(v) if isinstance(v, list) else v for k, v in group.items()}
            for group in groups
        ]

    def assert_equal():
        original = optimizer.state_dict()
        restored_state = restored_optimizer.state_dict()
        assert normalized_groups(original["param_groups"]) == normalized_groups(
            restored_state["param_groups"]
        )
        for key in ("state", "_fp32_masters"):
            torch.testing.assert_close(
                original[key], restored_state[key], rtol=0, atol=0
            )
        torch.testing.assert_close(
            model.state_dict(), restored.state_dict(), rtol=0, atol=0
        )
        assert restored_scheduler.last_epoch == scheduler.last_epoch
        assert restored_scheduler.get_last_lr() == scheduler.get_last_lr()
        assert _lrs(restored_optimizer) == _lrs(optimizer)

    assert_equal()
    for seed in (4, 5):
        update(model, optimizer, scheduler, seed)
        update(restored, restored_optimizer, restored_scheduler, seed)
        assert_equal()
