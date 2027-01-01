# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""One-GPU online draft checkpoint coverage."""

from __future__ import annotations

import contextlib
import logging
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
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
    _stable_checkpoint_identity,
)
from atomrl.lumen.models.utils import sha256_file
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
    actor_rank: int = 0,
    anchor_generator_device: torch.device | None = None,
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
        actor_rank=actor_rank,
        anchor_generator_device=anchor_generator_device,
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


def test_explicit_cpu_anchor_generator_remains_deterministic():
    first = _trainer(anchor_generator_device=torch.device("cpu"))
    second = _trainer(anchor_generator_device=torch.device("cpu"))
    loss_mask = torch.ones(1, 8)

    first_anchors = first.model._sample_anchors(8, loss_mask, 3)
    second_anchors = second.model._sample_anchors(8, loss_mask, 3)

    assert all(
        torch.equal(left, right)
        for left, right in zip(first_anchors, second_anchors, strict=True)
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_anchor_generator_matches_cuda_sampling_device_with_cpu_parameters():
    trainer = _trainer(anchor_generator_device=torch.device("cuda:0"))

    anchors, keep = trainer.model._sample_anchors(
        8, torch.ones(1, 8, device="cuda:0"), 3
    )

    assert trainer.anchor_generator.device.type == "cuda"
    assert anchors.device.type == "cuda"
    assert keep.device.type == "cuda"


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
    manifest["payloads"]["optimizer"]["sha256"] = sha256_file(committed["optimizer"])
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


def test_distributed_world_routes_to_collective_checkpoint_backend(
    tmp_path, monkeypatch
):
    trainer = _trainer()
    calls = []
    marker = {"manifest_sha256": "a" * 64}
    monkeypatch.setattr(
        trainer,
        "_save_distributed_checkpoint",
        lambda path, *, world_size, rank: calls.append(
            ("save", Path(path), world_size, rank)
        ),
        raising=False,
    )
    monkeypatch.setattr(
        trainer,
        "_validate_distributed_checkpoint",
        lambda path, *, world_size, rank: calls.append(
            ("validate", Path(path), world_size, rank)
        )
        or marker,
        raising=False,
    )
    monkeypatch.setattr(
        trainer,
        "_load_distributed_checkpoint",
        lambda path, *, world_size, rank, validated_checkpoint: calls.append(
            (
                "load",
                Path(path),
                world_size,
                rank,
                validated_checkpoint,
            )
        ),
        raising=False,
    )

    trainer.save_checkpoint(tmp_path, world_size=2, rank=1)
    assert trainer.validate_checkpoint(tmp_path, world_size=2, rank=1) == marker
    trainer.load_checkpoint(
        tmp_path,
        world_size=2,
        rank=1,
        validated_checkpoint=marker,
    )

    assert calls == [
        ("save", tmp_path, 2, 1),
        ("validate", tmp_path, 2, 1),
        ("load", tmp_path, 2, 1, marker),
    ]

    paths = DraftTrainer.checkpoint_paths(tmp_path, world_size=4, rank=2)
    assert paths["manifest"].name == "draft_manifest_world_size_4_rank_2.pt"


def test_distributed_save_publishes_generation_manifest_last(tmp_path, monkeypatch):
    trainer = _trainer()
    trainer.completed_steps = 3
    trainer.joint_local_version = 4
    events = []

    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(
        torch.distributed,
        "broadcast_object_list",
        lambda values, src=0: None,
    )
    monkeypatch.setattr(torch.distributed, "barrier", lambda: events.append("barrier"))

    def gather(output, value):
        for index in range(len(output)):
            output[index] = value

    monkeypatch.setattr(torch.distributed, "all_gather_object", gather)
    monkeypatch.setattr(
        "torch.distributed.checkpoint.state_dict.get_model_state_dict",
        lambda model, options: {"model.weight": torch.ones(1)},
    )
    monkeypatch.setattr(
        trainer.optimizer,
        "distributed_state_dict",
        lambda model, options: {"state": {}, "param_groups": []},
    )
    monkeypatch.setattr(
        trainer.optimizer,
        "distributed_master_state_dict",
        lambda model, options: {"model.weight": torch.ones(1, dtype=torch.float32)},
    )

    def save(state, *, checkpoint_id):
        events.append(("dcp", tuple(sorted(state))))
        checkpoint = Path(checkpoint_id)
        checkpoint.mkdir(parents=True, exist_ok=True)
        (checkpoint / ".metadata").write_bytes(b"metadata")
        (checkpoint / "__0_0.distcp").write_bytes(b"payload")

    monkeypatch.setattr("torch.distributed.checkpoint.save", save)

    trainer._save_distributed_checkpoint(tmp_path, world_size=2, rank=0)

    paths = DraftTrainer.distributed_checkpoint_paths(tmp_path, world_size=2)
    manifest = torch.load(paths["manifest"], weights_only=False)
    generation = tmp_path / manifest["generation_dir"]
    assert manifest["format"] == "fsdp2_sharded"
    assert manifest["world_size"] == 2
    assert manifest["completed_steps"] == 3
    assert manifest["joint_local_version"] == 4
    assert generation.is_dir()
    assert (generation / ".metadata").is_file()
    assert (
        "dcp",
        ("model", "optimizer", "optimizer_masters"),
    ) in events


def test_distributed_load_restores_all_state_components(tmp_path, monkeypatch):
    source = _trainer()
    source.completed_steps = 5
    source.joint_local_version = 6
    source.optimizer.step()
    source.scheduler.step()
    source_rng = source.get_anchor_rng_state().clone()

    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(
        torch.distributed,
        "broadcast_object_list",
        lambda values, src=0: None,
    )
    monkeypatch.setattr(torch.distributed, "barrier", lambda: None)
    monkeypatch.setattr(
        torch.distributed,
        "all_gather_object",
        lambda output, value: output.__setitem__(slice(None), [value, value]),
    )
    monkeypatch.setattr(
        "torch.distributed.checkpoint.state_dict.get_model_state_dict",
        lambda model, options: {"weight": torch.zeros(1)},
    )
    monkeypatch.setattr(
        source.optimizer,
        "distributed_state_dict",
        lambda model, options: {"state": {"saved": torch.ones(1)}},
    )
    monkeypatch.setattr(
        source.optimizer,
        "distributed_master_state_dict",
        lambda model, options: {"weight": torch.ones(1)},
    )

    def save(_state, *, checkpoint_id):
        checkpoint = Path(checkpoint_id)
        checkpoint.mkdir(parents=True, exist_ok=True)
        (checkpoint / ".metadata").write_bytes(b"metadata")
        (checkpoint / "__0_0.distcp").write_bytes(b"payload")

    monkeypatch.setattr("torch.distributed.checkpoint.save", save)
    source._save_distributed_checkpoint(tmp_path, world_size=2, rank=0)

    restored = _trainer()
    events = []
    monkeypatch.setattr(
        restored.optimizer,
        "prepare_distributed_state_dict_load",
        lambda: events.append("prepare"),
    )
    monkeypatch.setattr(
        restored.optimizer,
        "distributed_state_dict",
        lambda model, options: {"state": {}},
    )
    monkeypatch.setattr(
        restored.optimizer,
        "distributed_master_state_dict",
        lambda model, options: {"weight": torch.zeros(1)},
    )
    monkeypatch.setattr(
        restored.optimizer,
        "load_distributed_state_dict",
        lambda model, state, options: events.append(("optimizer", state)),
    )
    monkeypatch.setattr(
        restored.optimizer,
        "load_distributed_master_state_dict",
        lambda model, state, options: events.append(("masters", state)),
    )

    def load(state, *, checkpoint_id):
        assert Path(checkpoint_id).name.startswith("draft_dist_generation_")
        state["model"]["weight"].fill_(2)
        state["optimizer"]["state"] = {"loaded": torch.ones(1)}
        state["optimizer_masters"]["weight"].fill_(3)
        events.append("dcp")

    monkeypatch.setattr("torch.distributed.checkpoint.load", load)
    monkeypatch.setattr(
        "torch.distributed.checkpoint.state_dict.set_model_state_dict",
        lambda model, state, options: events.append(("model", state)),
    )

    restored._load_distributed_checkpoint(
        tmp_path,
        world_size=2,
        rank=0,
        validated_checkpoint=None,
    )

    assert events[0:2] == ["prepare", "dcp"]
    assert [event[0] for event in events[2:]] == ["model", "optimizer", "masters"]
    assert restored.completed_steps == 5
    assert restored.joint_local_version == 6
    assert torch.equal(restored.get_anchor_rng_state(), source_rng)
    assert restored.scheduler.state_dict() == source.scheduler.state_dict()


def test_actor_saves_distributed_draft_after_policy_shard(tmp_path, monkeypatch):
    events = []

    class Draft:
        def save_checkpoint(self, path, *, world_size, rank):
            assert (world_size, rank) == (2, 0)
            assert (Path(path) / "model_world_size_2_rank_0.pt").is_file()
            manifest = Path(path) / "draft_distributed_manifest_world_size_2.pt"
            torch.save({"generation_id": "0" * 32}, manifest)
            events.append("draft")

        @staticmethod
        def distributed_checkpoint_paths(path, *, world_size):
            return {
                "manifest": Path(path)
                / f"draft_distributed_manifest_world_size_{world_size}.pt"
            }

    worker = object.__new__(AtomActorWorker)
    worker.rank = 0
    worker.world_size = 2
    worker._draft_trainer = Draft()
    worker._engine = SimpleNamespace(
        params_on_gpu=contextlib.nullcontext,
        module=nn.Linear(2, 2),
        optimizer=None,
        lr_scheduler=None,
    )
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: False)

    worker.save_checkpoint(str(tmp_path), global_step=3)

    assert events == ["draft"]


def test_distributed_resume_rejects_policy_only_checkpoint(tmp_path, monkeypatch):
    class Draft:
        @staticmethod
        def distributed_checkpoint_paths(path, *, world_size):
            return {
                "manifest": Path(path)
                / f"draft_distributed_manifest_world_size_{world_size}.pt"
            }

    worker = object.__new__(AtomActorWorker)
    worker.rank = 0
    worker.world_size = 2
    worker._draft_trainer = Draft()
    module = nn.Linear(2, 2)
    worker._engine = SimpleNamespace(
        params_on_gpu=contextlib.nullcontext,
        module=module,
        optimizer=None,
        lr_scheduler=None,
    )
    torch.save(
        module.state_dict(),
        tmp_path / "model_world_size_2_rank_0.pt",
    )
    torch.save(
        {"global_step": 3, "lr_scheduler": None, "rng": {}},
        tmp_path / "extra_state_world_size_2_rank_0.pt",
    )
    monkeypatch.setenv("ATOMRL_CHECKPOINT_FORMAT", "rank_local")
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: False)

    with pytest.raises(FileNotFoundError, match="commit descriptor is missing"):
        worker.load_checkpoint(str(tmp_path))


def _distributed_roundtrip_rank(
    rank: int,
    store_path: str,
    checkpoint_path: str,
) -> None:
    dist.init_process_group(
        "gloo",
        init_method=f"file://{store_path}",
        rank=rank,
        world_size=2,
    )
    try:
        torch.manual_seed(17)
        source = _trainer(actor_rank=rank)
        _apply_step(source)
        source.joint_local_version = 9
        anchor_state = source.get_anchor_rng_state()
        expected_anchors = source.model._sample_anchors(8, torch.ones(1, 8), 3)
        source.set_anchor_rng_state(anchor_state)
        source.save_checkpoint(checkpoint_path, world_size=2, rank=rank)
        dist.barrier()

        torch.manual_seed(99)
        restored = _trainer(actor_rank=rank)
        restored.load_checkpoint(checkpoint_path, world_size=2, rank=rank)

        assert restored.completed_steps == 1
        assert restored.joint_local_version == 9
        for left, right in zip(
            source.model.parameters(), restored.model.parameters(), strict=True
        ):
            torch.testing.assert_close(left, right)
        for left, right in zip(
            source.optimizer.fp32_params,
            restored.optimizer.fp32_params,
            strict=True,
        ):
            torch.testing.assert_close(left, right)
        source_state = source.optimizer._inner.state_dict()
        restored_state = restored.optimizer._inner.state_dict()
        assert source_state["param_groups"] == restored_state["param_groups"]
        for key in source_state["state"]:
            for state_name, value in source_state["state"][key].items():
                restored_value = restored_state["state"][key][state_name]
                if isinstance(value, torch.Tensor):
                    torch.testing.assert_close(value, restored_value)
                else:
                    assert value == restored_value
        actual_anchors = restored.model._sample_anchors(8, torch.ones(1, 8), 3)
        assert all(
            torch.equal(left, right)
            for left, right in zip(expected_anchors, actual_anchors, strict=True)
        )
    finally:
        dist.destroy_process_group()


def test_two_rank_distributed_checkpoint_roundtrip(tmp_path):
    store = tmp_path / "store"
    checkpoint = tmp_path / "checkpoint"

    mp.spawn(
        _distributed_roundtrip_rank,
        args=(str(store), str(checkpoint)),
        nprocs=2,
        join=True,
    )


def test_legacy_policy_only_checkpoint_warns_and_keeps_fresh_draft(
    tmp_path, monkeypatch, caplog
):
    worker = object.__new__(AtomActorWorker)
    worker.rank = 0
    worker.world_size = 1
    worker._draft_trainer = _trainer()
    module = nn.Linear(2, 2)
    worker._engine = SimpleNamespace(
        module=module,
        optimizer=None,
        lr_scheduler=None,
        params_on_gpu=contextlib.nullcontext,
    )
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


def test_plain_run_checkpoint_resumes_into_cotraining_as_policy_only(
    tmp_path, monkeypatch, caplog
):
    # A save without a draft writes the commit descriptor with no digests and no
    # draft manifest; resuming it with a draft must not fail an integrity check.
    worker = object.__new__(AtomActorWorker)
    worker.rank = 0
    worker.world_size = 1
    worker._draft_trainer = _trainer()
    module = nn.Linear(2, 2)
    worker._engine = SimpleNamespace(
        module=module,
        optimizer=None,
        lr_scheduler=None,
        params_on_gpu=contextlib.nullcontext,
    )
    model_path = tmp_path / "model_world_size_1_rank_0.pt"
    extra_path = tmp_path / "extra_state_world_size_1_rank_0.pt"
    torch.save(module.state_dict(), model_path)
    torch.save({"global_step": 9, "lr_scheduler": None, "rng": {}}, extra_path)
    torch.save(
        {
            "version": 1,
            "global_step": 9,
            "world_size": 1,
            "rank": 0,
            "policy_files": [
                {"filename": item.name, "size": item.stat().st_size, "sha256": None}
                for item in (model_path, extra_path)
            ],
            "draft_manifest": None,
        },
        tmp_path / "actor_commit_world_size_1_rank_0.pt",
    )
    monkeypatch.setenv("ATOMRL_CHECKPOINT_FORMAT", "rank_local")
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: False)

    with caplog.at_level(logging.WARNING):
        assert worker.load_checkpoint(str(tmp_path)) == 9

    assert "legacy policy-only checkpoint" in caplog.text
    assert worker._draft_trainer.completed_steps == 0


def test_commit_listing_a_draft_manifest_without_draft_files_is_refused(
    tmp_path, monkeypatch
):
    # The mirror of the plain-run case: the commit says a draft was saved, so
    # missing draft files are damage, not a legacy policy-only checkpoint.
    worker = object.__new__(AtomActorWorker)
    worker.rank = 0
    worker.world_size = 1
    worker._draft_trainer = _trainer()
    module = nn.Linear(2, 2)
    worker._engine = SimpleNamespace(
        module=module,
        optimizer=None,
        lr_scheduler=None,
        params_on_gpu=contextlib.nullcontext,
    )
    model_path = tmp_path / "model_world_size_1_rank_0.pt"
    extra_path = tmp_path / "extra_state_world_size_1_rank_0.pt"
    torch.save(module.state_dict(), model_path)
    torch.save({"global_step": 9, "lr_scheduler": None, "rng": {}}, extra_path)
    torch.save(
        {
            "version": 1,
            "global_step": 9,
            "world_size": 1,
            "rank": 0,
            "policy_files": [
                {
                    "filename": item.name,
                    "size": item.stat().st_size,
                    "sha256": sha256_file(item),
                }
                for item in (model_path, extra_path)
            ],
            "draft_manifest": {"filename": "draft.json", "size": 1, "sha256": "0"},
        },
        tmp_path / "actor_commit_world_size_1_rank_0.pt",
    )
    monkeypatch.setenv("ATOMRL_CHECKPOINT_FORMAT", "rank_local")
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: False)

    with pytest.raises(FileNotFoundError, match="draft manifest but the draft"):
        worker.load_checkpoint(str(tmp_path))
