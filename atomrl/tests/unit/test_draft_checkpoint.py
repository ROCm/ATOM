# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""One-GPU online draft checkpoint coverage."""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

try:
    import resource  # noqa: F401
except ModuleNotFoundError:
    sys.modules["resource"] = SimpleNamespace(
        RUSAGE_SELF=0,
        getrusage=lambda _: SimpleNamespace(ru_maxrss=0),
    )

from atomrl.draft_trainer import (
    DraftTrainer,
    PolicyWeightProvider,
    _sha256_file,
    _stable_checkpoint_identity,
)
from atomrl.models.qwen3_dspark import Qwen3DSparkModel
from atomrl.workers.actor_worker import AtomActorWorker

from tests.unit.optimizer_manager_loader import load_optimizer_manager

FP32MasterWeightOptimizer = load_optimizer_manager().FP32MasterWeightOptimizer


class _Policy(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.lm_head = nn.Linear(4, 11, bias=False)


def _model(*, block_size: int = 2) -> Qwen3DSparkModel:
    return Qwen3DSparkModel(
        hidden_dim=4,
        vocab_size=11,
        num_heads=2,
        num_kv_heads=1,
        num_layers=1,
        target_layer_ids=(0, 2),
        block_size=block_size,
        ffn_dim=8,
        head_dim=2,
        max_position_embeddings=16,
        anchor_num=3,
        markov_rank=2,
        mask_token_id=10,
    ).to(dtype=torch.bfloat16)


def _trainer(
    *,
    model_name: str = "org/official-draft",
    block_size: int = 2,
    optimizer_cls: type[torch.optim.Optimizer] = torch.optim.AdamW,
    checkpoint_identity: str | None = None,
) -> DraftTrainer:
    model = _model(block_size=block_size)
    optimizer = FP32MasterWeightOptimizer(model.parameters(), optimizer_cls, lr=0.01)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: 1.0 / (step + 1)
    )
    config = SimpleNamespace(
        model_name=model_name,
        loss_weight=0.25,
        ce_loss_alpha=0.1,
        l1_loss_alpha=0.9,
        confidence_loss_alpha=1.0,
        loss_decay_gamma=4.0,
        seed=123,
    )
    return DraftTrainer(
        model,
        optimizer,
        scheduler,
        config,
        PolicyWeightProvider(_Policy(), target_dtype=torch.bfloat16),
        max_grad_norm=1.0,
        target_layer_ids=(0, 2),
        mask_token_id=10,
        checkpoint_identity=checkpoint_identity,
    )


def _apply_step(trainer: DraftTrainer) -> None:
    for parameter in trainer.model.parameters():
        parameter.grad = torch.ones_like(parameter)
    trainer.optimizer.step()
    trainer.scheduler.step()
    trainer.record_joint_step()


def _paths(trainer: DraftTrainer, root: Path) -> dict[str, Path]:
    fixed = trainer.checkpoint_paths(root, world_size=1, rank=0)
    manifest = torch.load(fixed["manifest"], weights_only=False)
    return {
        **fixed,
        **{
            name: fixed["manifest"].parent / metadata["filename"]
            for name, metadata in manifest["payloads"].items()
        },
    }


def test_roundtrip_and_lightweight_preflight_marker(tmp_path):
    source = _trainer()
    _apply_step(source)
    source.joint_local_version = 7
    rng = source.get_anchor_rng_state()
    expected_anchors = source.model._sample_anchors(8, torch.ones(1, 8), 3)
    source.set_anchor_rng_state(rng)
    source.save_checkpoint(tmp_path, world_size=1, rank=0)

    marker = source.validate_checkpoint(tmp_path, world_size=1, rank=0)
    assert set(marker) == {"manifest_sha256"}
    committed = _paths(source, tmp_path)
    assert "generation_" in committed["model"].name
    assert "generation_" in committed["optimizer"].name

    restored = _trainer()
    restored.load_checkpoint(
        tmp_path,
        world_size=1,
        rank=0,
        validated_checkpoint=marker,
    )
    assert restored.completed_steps == 1
    assert restored.joint_local_version == 7
    assert all(
        torch.equal(left, right)
        for left, right in zip(source.model.parameters(), restored.model.parameters())
    )
    assert all(
        torch.equal(left, right)
        for left, right in zip(
            source.optimizer.fp32_params,
            restored.optimizer.fp32_params,
        )
    )
    actual_anchors = restored.model._sample_anchors(8, torch.ones(1, 8), 3)
    assert all(
        torch.equal(left, right)
        for left, right in zip(expected_anchors, actual_anchors)
    )


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"model_name": "org/other"}, "model identity"),
        ({"block_size": 3}, "geometry"),
        ({"optimizer_cls": torch.optim.SGD}, "optimizer fingerprint"),
    ],
)
def test_manifest_mismatch_rejects_without_model_mutation(tmp_path, change, message):
    source = _trainer()
    source.save_checkpoint(tmp_path, world_size=1, rank=0)
    restored = _trainer(**change)
    before = [parameter.detach().clone() for parameter in restored.model.parameters()]

    with pytest.raises(ValueError, match=message):
        restored.load_checkpoint(tmp_path, world_size=1, rank=0)

    assert all(
        torch.equal(left, right)
        for left, right in zip(before, restored.model.parameters())
    )
    assert (restored.completed_steps, restored.joint_local_version) == (0, 0)


def test_optimizer_fingerprint_detects_same_shape_registration_reorder(tmp_path):
    source = _trainer()
    source.save_checkpoint(tmp_path, world_size=1, rank=0)
    restored = _trainer()
    group = restored.optimizer.param_groups[0]["params"]
    left, right = next(
        (left, right)
        for left in range(len(group))
        for right in range(left + 1, len(group))
        if group[left].shape == group[right].shape
    )
    group[left], group[right] = group[right], group[left]

    with pytest.raises(ValueError, match="optimizer fingerprint"):
        restored.validate_checkpoint(tmp_path, world_size=1, rank=0)


def test_payload_integrity_rejects_mixed_generation(tmp_path):
    trainer = _trainer()
    trainer.save_checkpoint(tmp_path, world_size=1, rank=0)
    committed = _paths(trainer, tmp_path)
    torch.save(_trainer().model.state_dict(), committed["model"])

    with pytest.raises(ValueError, match="size|digest"):
        trainer.validate_checkpoint(tmp_path, world_size=1, rank=0)


def test_structural_optimizer_error_is_preflighted_before_mutation(tmp_path):
    source = _trainer()
    _apply_step(source)
    source.save_checkpoint(tmp_path, world_size=1, rank=0)
    committed = _paths(source, tmp_path)
    state = torch.load(committed["optimizer"], weights_only=False)
    parameter_state = next(iter(state["state"].values()))
    parameter_state["exp_avg"] = parameter_state["exp_avg"].bfloat16()
    torch.save(state, committed["optimizer"])
    manifest = torch.load(committed["manifest"], weights_only=False)
    manifest["payloads"]["optimizer"]["size"] = committed["optimizer"].stat().st_size
    manifest["payloads"]["optimizer"]["sha256"] = _sha256_file(committed["optimizer"])
    torch.save(manifest, committed["manifest"])
    restored = _trainer()
    before = [parameter.detach().clone() for parameter in restored.model.parameters()]

    with pytest.raises(ValueError, match="optimizer tensor dtype"):
        restored.load_checkpoint(tmp_path, world_size=1, rank=0)

    assert all(
        torch.equal(left, right)
        for left, right in zip(before, restored.model.parameters())
    )


def test_failed_second_generation_keeps_old_checkpoint_loadable(tmp_path, monkeypatch):
    source = _trainer()
    source.save_checkpoint(tmp_path, world_size=1, rank=0)
    old_weights = [
        parameter.detach().clone() for parameter in source.model.parameters()
    ]
    manifest_path = source.checkpoint_paths(tmp_path, world_size=1, rank=0)["manifest"]
    old_manifest = manifest_path.read_bytes()
    for parameter in source.model.parameters():
        parameter.data.add_(1)
    replace = os.replace

    def fail_manifest(source_path, destination_path):
        if Path(destination_path) == manifest_path:
            raise OSError("second publish interrupted")
        replace(source_path, destination_path)

    monkeypatch.setattr("atomrl.draft_trainer.os.replace", fail_manifest)

    with pytest.raises(OSError, match="second publish interrupted"):
        source.save_checkpoint(tmp_path, world_size=1, rank=0)

    assert manifest_path.read_bytes() == old_manifest
    restored = _trainer()
    restored.load_checkpoint(tmp_path, world_size=1, rank=0)
    assert all(
        torch.equal(left, right)
        for left, right in zip(old_weights, restored.model.parameters())
    )


def test_loader_rejects_path_traversal_and_ignores_orphans(tmp_path):
    source = _trainer()
    source.save_checkpoint(tmp_path, world_size=1, rank=0)
    manifest_path = source.checkpoint_paths(tmp_path, world_size=1, rank=0)["manifest"]
    orphan = tmp_path / (
        "draft_model_generation_00000000000000000000000000000000_"
        "world_size_1_rank_0.pt"
    )
    orphan.write_bytes(b"orphan")
    source.validate_checkpoint(tmp_path, world_size=1, rank=0)
    assert orphan.exists()

    manifest = torch.load(manifest_path, weights_only=False)
    manifest["payloads"]["model"]["filename"] = "../outside.pt"
    torch.save(manifest, manifest_path)
    with pytest.raises(ValueError, match="unsafe"):
        source.validate_checkpoint(tmp_path, world_size=1, rank=0)


def test_successful_save_cleans_superseded_and_orphan_generations(tmp_path):
    source = _trainer()
    source.save_checkpoint(tmp_path, world_size=1, rank=0)
    first = _paths(source, tmp_path)
    orphan = tmp_path / (
        "draft_optim_generation_00000000000000000000000000000000_"
        "world_size_1_rank_0.pt"
    )
    orphan.write_bytes(b"orphan")

    source.save_checkpoint(tmp_path, world_size=1, rank=0)
    second = _paths(source, tmp_path)

    assert not first["model"].exists()
    assert not first["optimizer"].exists()
    assert not orphan.exists()
    assert second["model"].exists() and second["optimizer"].exists()


def test_hub_identity_is_cache_root_independent(tmp_path):
    left = tmp_path / "cache-a" / "models--org--draft" / "snapshots" / "abc123"
    right = tmp_path / "cache-b" / "models--org--draft" / "snapshots" / "abc123"

    left_identity = _stable_checkpoint_identity("org/draft", left)
    right_identity = _stable_checkpoint_identity("org/draft", right)

    assert left_identity == right_identity == "hf://org/draft@abc123"
    source = _trainer(checkpoint_identity=left_identity)
    source.save_checkpoint(tmp_path / "resume", world_size=1, rank=0)
    _trainer(checkpoint_identity=right_identity).load_checkpoint(
        tmp_path / "resume", world_size=1, rank=0
    )


def _write_local_checkpoint(root: Path, weights: bytes) -> None:
    root.mkdir(parents=True)
    (root / "config.json").write_text('{"architectures":["Qwen3DSparkModel"]}')
    (root / "model.safetensors.index.json").write_text('{"weight_map":{}}')
    (root / "weights" / "nested").mkdir(parents=True)
    (root / "weights" / "nested" / "model.safetensors").write_bytes(weights)


def test_local_identity_handles_snapshots_move_and_same_size_changes(tmp_path):
    left = tmp_path / "host-a" / "snapshots" / "draft"
    moved = tmp_path / "host-b" / "snapshots" / "draft"
    changed = tmp_path / "host-c" / "snapshots" / "draft"
    _write_local_checkpoint(left, b"aaaa")
    _write_local_checkpoint(moved, b"aaaa")
    _write_local_checkpoint(changed, b"bbbb")

    left_identity = _stable_checkpoint_identity(str(left), left)
    moved_identity = _stable_checkpoint_identity(str(moved), moved)
    changed_identity = _stable_checkpoint_identity(str(changed), changed)

    assert left_identity == moved_identity
    assert left_identity != changed_identity
    assert left_identity.startswith("local:")


def test_one_gpu_scope_and_filename_helper(tmp_path):
    trainer = _trainer()
    for method in (
        trainer.save_checkpoint,
        trainer.validate_checkpoint,
        trainer.load_checkpoint,
    ):
        with pytest.raises(NotImplementedError, match="one-GPU"):
            method(tmp_path, world_size=2, rank=0)

    paths = DraftTrainer.checkpoint_paths(tmp_path, world_size=4, rank=2)
    assert paths["manifest"].name == "draft_manifest_world_size_4_rank_2.pt"


def test_legacy_policy_only_checkpoint_warns_and_keeps_fresh_draft(
    tmp_path, monkeypatch, caplog
):
    worker = object.__new__(AtomActorWorker)
    worker.rank = 0
    worker.world_size = 1
    worker._draft_trainer = _trainer()
    module = nn.Linear(2, 2)
    worker._engine = SimpleNamespace(module=module, optimizer=None, lr_scheduler=None)
    torch.save(module.state_dict(), tmp_path / "model_world_size_1_rank_0.pt")
    torch.save(
        {"global_step": 9, "lr_scheduler": None, "rng": {}},
        tmp_path / "extra_state_world_size_1_rank_0.pt",
    )
    monkeypatch.setenv("ATOMRL_CHECKPOINT_FORMAT", "rank_local")
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: False)

    with caplog.at_level(logging.WARNING):
        assert worker.load_checkpoint(str(tmp_path)) == 9

    assert "legacy policy-only checkpoint" in caplog.text
    assert worker._draft_trainer.completed_steps == 0
