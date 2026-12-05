# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

from __future__ import annotations

import io
import math
from types import SimpleNamespace

import pytest
import torch
from atomrl.trainer.dspark_optimizer import build_dspark_optimizer, require_muon
from torch import distributed as dist
from torch import nn
from torch.distributed.checkpoint.state_dict import StateDictOptions

from tests.unit.optimizer_manager_loader import install_optimizer_manager

requires_muon = pytest.mark.skipif(
    not hasattr(torch.optim, "Muon"), reason="PyTorch does not provide torch.optim.Muon"
)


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
            "optimizer": "muon",
            "learning_rate": 0.015,
            "weight_decay": 0.01,
            "muon_lr": 0.04,
            "muon_weight_decay": 0.1,
            "muon_momentum": 0.85,
            "muon_nesterov": True,
            "muon_ns_steps": 3,
            "muon_adjust_lr_fn": "match_rms_adamw",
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


def test_missing_muon_preflight_leaves_default_adamw_unchanged(
    monkeypatch, optimizer_manager
):
    monkeypatch.delattr(torch.optim, "Muon", raising=False)
    with pytest.raises(RuntimeError, match=r"requires torch.optim.Muon"):
        require_muon()
    with pytest.raises(RuntimeError, match=r"requires torch.optim.Muon"):
        build_dspark_optimizer(_draft(), _policy(), total_steps=10)

    model = _draft()
    policy = _policy()
    del policy.optimizer  # A pre-existing policy without Muon fields is valid.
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


@requires_muon
def test_fp32_master_updates_match_native_optimizers():
    model = _draft()
    frozen_before = model.frozen.detach().clone()
    policy = _policy(warmup_ratio=0)
    optimizer, _ = build_dspark_optimizer(model, policy, total_steps=10)
    named = {name: p for name, p in model.named_parameters() if p.requires_grad}
    masters = dict(zip(named, optimizer.fp32_params, strict=True))
    names_by_master = {id(master): name for name, master in masters.items()}
    groups = {
        group["optimizer"]: {names_by_master[id(p)] for p in group["params"]}
        for group in optimizer.param_groups
    }
    assert groups == {"muon": {"fc", "mlp"}, "adamw": set(named) - {"fc", "mlp"}}
    assert _lrs(optimizer) == [policy.learning_rate, policy.muon_lr]
    assert optimizer.get_learning_rate() == policy.learning_rate
    assert all(p.dtype == torch.float32 for p in masters.values())

    ref = {name: nn.Parameter(p.detach().float()) for name, p in named.items()}
    adamw = torch.optim.AdamW(
        (ref[name] for name in ref if name in groups["adamw"]),
        lr=policy.learning_rate,
        weight_decay=policy.weight_decay,
    )
    muon = torch.optim.Muon(
        (ref[name] for name in ref if name in groups["muon"]),
        lr=policy.muon_lr,
        weight_decay=policy.muon_weight_decay,
        momentum=policy.muon_momentum,
        nesterov=policy.muon_nesterov,
        ns_steps=policy.muon_ns_steps,
        adjust_lr_fn=policy.muon_adjust_lr_fn,
    )
    ref_params = [
        p
        for opt in (adamw, muon)
        for group in opt.param_groups
        for p in group["params"]
    ]
    for step in range(3):
        optimizer.zero_grad()
        _set_gradients(model, seed=step)
        for name, p in named.items():
            ref[name].grad = p.grad.float()
        norm = torch.nn.utils.clip_grad_norm_(ref_params, 0.25)
        adamw.step()
        muon.step()
        torch.testing.assert_close(optimizer.step_with_grad_norm(0.25), norm)
    for name, master in masters.items():
        torch.testing.assert_close(master, ref[name], rtol=0, atol=0)
        torch.testing.assert_close(named[name], ref[name].bfloat16(), rtol=0, atol=0)
    torch.testing.assert_close(model.frozen, frozen_before, rtol=0, atol=0)


@requires_muon
def test_nan_in_one_gradient_matches_zeroing_that_tensor_only():
    corrupted, clean = _draft(), _draft()
    policy = _policy(warmup_ratio=0)
    actual, _ = build_dspark_optimizer(corrupted, policy, total_steps=10)
    expected, _ = build_dspark_optimizer(clean, policy, total_steps=10)
    before = [p.detach().clone() for p in actual.fp32_params]
    _set_gradients(corrupted, 10)
    _set_gradients(clean, 10)
    corrupted.fc.grad[0, 0] = float("nan")
    clean.fc.grad.zero_()
    actual_norm = actual.clip_grad_norm(0.25)
    expected_norm = expected.step_with_grad_norm(0.25)
    torch.testing.assert_close(actual_norm, expected_norm)
    assert torch.isfinite(actual_norm) and actual_norm > 0
    actual.step_after_grad_norm()
    for lhs, rhs in zip(actual.fp32_params, expected.fp32_params, strict=True):
        torch.testing.assert_close(lhs, rhs, rtol=0, atol=0)
    assert not torch.equal(actual.fp32_params[1], before[1])


@requires_muon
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


@requires_muon
@pytest.mark.parametrize("min_lr", [0.0, 0.003])
def test_both_groups_follow_warmup_and_cosine(min_lr):
    policy = _policy(min_lr=min_lr)
    optimizer, scheduler = build_dspark_optimizer(_draft(), policy, total_steps=10)
    for step in range(11):
        floor = min_lr / policy.learning_rate
        factor = (
            step / 2
            if step <= 2
            else floor + (1 - floor) * (1 + math.cos(math.pi * (step - 2) / 8)) / 2
        )
        assert _lrs(optimizer) == pytest.approx(
            [factor * policy.learning_rate, factor * policy.muon_lr]
        )
        optimizer.step()
        scheduler.step()


@requires_muon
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
        assert "momentum_buffer" in named_state["fc"]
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
