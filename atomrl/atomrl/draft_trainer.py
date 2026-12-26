# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Online Qwen3 DSpark draft ownership for an actor worker."""

from __future__ import annotations

import hashlib
import logging
import os
import re
import shutil
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch
from torch import nn

logger = logging.getLogger(__name__)

DRAFT_CHECKPOINT_VERSION = 4
DISTRIBUTED_DRAFT_CHECKPOINT_VERSION = 1


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _stable_checkpoint_identity(
    model_name: str,
    checkpoint_path: str | Path,
    *,
    is_local: bool | None = None,
) -> str:
    """Return a cache-root-independent identity for official or local weights."""
    path = Path(checkpoint_path)
    if is_local is None:
        original = Path(model_name)
        is_local = original.is_dir() or original.is_absolute()
    if not is_local:
        parts = path.parts
        for index, part in enumerate(parts[:-1]):
            if part == "snapshots":
                revision = parts[index + 1]
                if re.fullmatch(r"[A-Za-z0-9._-]+", revision):
                    return f"hf://{model_name}@{revision}"

    relevant: dict[str, Path] = {}
    config_path = path / "config.json"
    if config_path.is_file():
        relevant["config.json"] = config_path
    for pattern in ("*.safetensors", "*.safetensors.index.json"):
        for candidate in path.rglob(pattern):
            if candidate.is_file():
                relevant[candidate.relative_to(path).as_posix()] = candidate
    digest = hashlib.sha256()
    for relative_name, file_path in sorted(relevant.items()):
        digest.update(relative_name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(str(file_path.stat().st_size).encode("ascii"))
        digest.update(b"\0")
        with file_path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
    prefix = "local" if is_local else f"hf://{model_name}@content"
    return f"{prefix}:{digest.hexdigest()}"


def _resolve_policy_lm_head(module: nn.Module) -> torch.Tensor:
    named = dict(module.named_parameters())
    matches = [
        parameter
        for name, parameter in named.items()
        if name == "lm_head.weight" or name.endswith(".lm_head.weight")
    ]
    if len(matches) != 1:
        raise ValueError(
            f"expected exactly one policy lm_head.weight, found {len(matches)}"
        )
    return matches[0]


class PolicyWeightProvider:
    """Gather and cache only the detached, draft-dtype policy LM head."""

    def __init__(
        self,
        policy_module: nn.Module,
        *,
        target_dtype: torch.dtype,
        parameter_resolver: Callable[
            [nn.Module], torch.Tensor
        ] = _resolve_policy_lm_head,
        dtensor_type: type | tuple[type, ...] | None = None,
    ) -> None:
        self.policy_module = policy_module
        self.target_dtype = target_dtype
        self.parameter_resolver = parameter_resolver
        if dtensor_type is None:
            from torch.distributed.tensor import DTensor

            dtensor_type = DTensor
        self.dtensor_type = dtensor_type
        self._snapshot: torch.Tensor | None = None
        self.snapshot_count = 0

    def begin_train_batch(self) -> None:
        self.invalidate()

    def snapshot(self) -> torch.Tensor:
        if self._snapshot is None:
            head = self.parameter_resolver(self.policy_module)
            if isinstance(head, self.dtensor_type):
                head = head.to(dtype=self.target_dtype).full_tensor()
                self._snapshot = head.detach()
            else:
                # ``copy=True``: an unsharded FSDP2 parameter is the all-gather
                # buffer, which is freed and reallocated between micro-batches,
                # so the snapshot must own its storage.
                self._snapshot = head.detach().to(dtype=self.target_dtype, copy=True)
            self.snapshot_count += 1
        return self._snapshot

    def invalidate(self) -> None:
        self._snapshot = None


class DraftTrainer:
    """Own a draft model and its optimizer independently of the policy."""

    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: Any,
        config: Any,
        weight_provider: PolicyWeightProvider,
        *,
        max_grad_norm: float,
        target_layer_ids: tuple[int, ...] = (),
        mask_token_id: int = 0,
        actor_rank: int = 0,
        checkpoint_identity: str | None = None,
        checkpoint_model_name: str | None = None,
        anchor_seed: int | None = None,
        anchor_generator_device: torch.device | str | None = None,
    ) -> None:
        self.model = model
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.config = config
        self.weight_provider = weight_provider
        self.max_grad_norm = float(max_grad_norm)
        self.loss_weight = float(config.loss_weight)
        self.target_layer_ids = target_layer_ids
        self.mask_token_id = int(mask_token_id)
        self.completed_steps = 0
        self.joint_local_version = 0
        self.model_name = str(
            checkpoint_model_name or _config_value(config, "model_name", "")
        )
        self.checkpoint_identity = str(checkpoint_identity or self.model_name)
        self.actor_rank = int(actor_rank)
        self._anchor_model = self._find_anchor_model()
        parameter = next(self._anchor_model.parameters(), None)
        generator_device = (
            torch.device(anchor_generator_device)
            if anchor_generator_device is not None
            else parameter.device if parameter is not None else torch.device("cpu")
        )
        self.anchor_generator = torch.Generator(device=generator_device)
        self.anchor_generator.manual_seed(
            int(
                _config_value(config, "seed", 0) if anchor_seed is None else anchor_seed
            )
            + self.actor_rank
        )
        self._anchor_model.anchor_generator = self.anchor_generator
        self._prepared_microbatches: list[dict[str, Any]] = []
        self._prepared_microbatch_index = 0
        self._global_loss_denominator: torch.Tensor | None = None

    def _find_anchor_model(self) -> nn.Module:
        for module in self.model.modules():
            if hasattr(module, "_sample_anchors") and hasattr(
                module, "anchor_generator"
            ):
                return module
        return self.model

    @staticmethod
    def checkpoint_paths(
        path: str | Path, *, world_size: int, rank: int
    ) -> dict[str, Path]:
        root = Path(path)
        suffix = f"world_size_{int(world_size)}_rank_{int(rank)}.pt"
        return {
            "manifest": root / f"draft_manifest_{suffix}",
            "model": root / f"draft_model_{suffix}",
            "optimizer": root / f"draft_optim_{suffix}",
            "parameter_state": root / f"draft_optim_parameter_state_{suffix}",
        }

    @staticmethod
    def distributed_checkpoint_paths(
        path: str | Path, *, world_size: int
    ) -> dict[str, Path]:
        root = Path(path)
        return {
            "manifest": root
            / f"draft_distributed_manifest_world_size_{int(world_size)}.pt",
        }

    @staticmethod
    def _generation_payload_paths(
        path: str | Path,
        *,
        world_size: int,
        rank: int,
        generation_id: str,
    ) -> dict[str, Path]:
        root = Path(path)
        suffix = (
            f"generation_{generation_id}_world_size_{int(world_size)}_"
            f"rank_{int(rank)}.pt"
        )
        return {
            "model": root / f"draft_model_{suffix}",
            "optimizer": root / f"draft_optim_{suffix}",
            "parameter_state": root / f"draft_optim_parameter_state_{suffix}",
        }

    def _geometry(self) -> dict[str, Any]:
        model = self._anchor_model
        return {
            "hidden_size": int(model.hidden_dim),
            "vocab_size": int(model.vocab_size),
            "num_layers": len(model.layers),
            "block_size": int(model.block_size),
            "target_layer_ids": tuple(int(value) for value in self.target_layer_ids),
            "num_target_layers": int(model.num_target_layers),
            "num_anchors": int(model.anchor_num),
            "markov_rank": int(model.markov_rank),
            "num_attention_heads": int(getattr(model, "num_heads", 0)),
            "num_key_value_heads": int(getattr(model, "num_kv_heads", 0)),
            "head_dim": int(getattr(model, "head_dim", 0)),
        }

    @staticmethod
    def _qualified_type(value: Any) -> str:
        value_type = type(value)
        return f"{value_type.__module__}.{value_type.__qualname__}"

    def _optimizer_fingerprint(self) -> dict[str, Any]:
        inner = getattr(self.optimizer, "_inner", None)
        inner_optimizers = getattr(inner, "_optimizers", None)
        if isinstance(inner_optimizers, dict):
            algorithms = [
                {"tag": str(tag), "type": self._qualified_type(optimizer)}
                for tag, optimizer in sorted(inner_optimizers.items())
            ]
        elif inner is not None:
            algorithms = [{"tag": "default", "type": self._qualified_type(inner)}]
        else:
            algorithms = [
                {"tag": "default", "type": self._qualified_type(self.optimizer)}
            ]
        model_names = {
            id(parameter): name for name, parameter in self.model.named_parameters()
        }
        optimizer_names = dict(model_names)
        for optimizer_parameter, model_parameter in zip(
            getattr(self.optimizer, "_optimizer_params", ()),
            getattr(self.optimizer, "_model_params", ()),
        ):
            name = model_names.get(id(model_parameter))
            if name is not None:
                optimizer_names[id(optimizer_parameter)] = name
        groups = []
        for group in self.optimizer.param_groups:
            parameters = []
            for parameter in group["params"]:
                name = optimizer_names.get(id(parameter))
                if name is None:
                    raise ValueError(
                        "draft optimizer parameter is not mapped to a canonical "
                        "model parameter name"
                    )
                parameters.append(
                    {
                        "name": name,
                        "shape": tuple(int(value) for value in parameter.shape),
                    }
                )
            groups.append(
                {
                    "algorithm": str(group.get("optimizer", "default")),
                    "parameters": parameters,
                }
            )
        return {
            "outer_wrapper": self._qualified_type(self.optimizer),
            "inner_algorithms": algorithms,
            "groups": groups,
        }

    def checkpoint_manifest(
        self,
        *,
        has_parameter_state: bool,
        payloads: dict[str, dict[str, Any]],
        generation_id: str,
    ) -> dict[str, Any]:
        return {
            "version": DRAFT_CHECKPOINT_VERSION,
            "architecture": type(self._anchor_model).__name__,
            "model_name": self.model_name,
            "checkpoint_identity": self.checkpoint_identity,
            "geometry": self._geometry(),
            "completed_steps": int(self.completed_steps),
            "joint_local_version": int(self.joint_local_version),
            "optimizer_fingerprint": self._optimizer_fingerprint(),
            "has_optimizer_parameter_state": bool(has_parameter_state),
            "payloads": payloads,
            "generation_id": generation_id,
            "scheduler_state": (
                self.scheduler.state_dict() if self.scheduler is not None else None
            ),
            "anchor_rng_state": self.get_anchor_rng_state(),
        }

    def _validate_manifest(self, manifest: dict[str, Any]) -> None:
        required = {
            "version",
            "architecture",
            "model_name",
            "checkpoint_identity",
            "geometry",
            "completed_steps",
            "joint_local_version",
            "optimizer_fingerprint",
            "has_optimizer_parameter_state",
            "payloads",
            "generation_id",
            "scheduler_state",
            "anchor_rng_state",
        }
        missing = required - set(manifest)
        if missing:
            raise ValueError(
                f"draft checkpoint manifest is missing: {sorted(missing)!r}"
            )
        version = manifest.get("version")
        if version != DRAFT_CHECKPOINT_VERSION:
            raise ValueError(
                f"unsupported draft checkpoint version {version!r}; "
                f"expected {DRAFT_CHECKPOINT_VERSION}"
            )
        if not isinstance(manifest["generation_id"], str) or not re.fullmatch(
            r"[0-9a-f]{32}", manifest["generation_id"]
        ):
            raise ValueError("draft checkpoint generation ID is invalid")
        architecture = type(self._anchor_model).__name__
        if manifest.get("architecture") != architecture:
            raise ValueError(
                "draft architecture mismatch: "
                f"checkpoint={manifest.get('architecture')!r}, current={architecture!r}"
            )
        saved_identity = (
            manifest.get("model_name"),
            manifest.get("checkpoint_identity"),
        )
        current_identity = (self.model_name, self.checkpoint_identity)
        if saved_identity != current_identity:
            raise ValueError(
                "draft model identity mismatch: "
                f"checkpoint={saved_identity!r}, current={current_identity!r}"
            )
        if manifest.get("geometry") != self._geometry():
            raise ValueError(
                "draft geometry mismatch: "
                f"checkpoint={manifest.get('geometry')!r}, current={self._geometry()!r}"
            )
        if manifest.get("optimizer_fingerprint") != self._optimizer_fingerprint():
            raise ValueError(
                "draft optimizer fingerprint mismatch: "
                f"checkpoint={manifest.get('optimizer_fingerprint')!r}, "
                f"current={self._optimizer_fingerprint()!r}"
            )
        if (self.scheduler is None) != (manifest.get("scheduler_state") is None):
            raise ValueError("draft scheduler presence mismatch")
        if type(manifest["has_optimizer_parameter_state"]) is not bool:
            raise ValueError("draft has_optimizer_parameter_state must be a boolean")
        if (
            isinstance(manifest["completed_steps"], bool)
            or not isinstance(manifest["completed_steps"], int)
            or manifest["completed_steps"] < 0
        ):
            raise ValueError("draft completed steps cannot be negative")
        if (
            isinstance(manifest["joint_local_version"], bool)
            or not isinstance(manifest["joint_local_version"], int)
            or manifest["joint_local_version"] < 0
        ):
            raise ValueError("draft joint local version cannot be negative")

    @staticmethod
    def _state_key_structure(value: Any) -> Any:
        if isinstance(value, dict):
            return {
                key: DraftTrainer._state_key_structure(item)
                for key, item in value.items()
            }
        if isinstance(value, (list, tuple)):
            return (
                "sequence",
                len(value),
                tuple(DraftTrainer._state_key_structure(item) for item in value),
            )
        return "value"

    def _validate_model_state(self, state: Any) -> None:
        if not isinstance(state, dict):
            raise TypeError("draft model state must be a mapping")
        current = self.model.state_dict()
        if set(state) != set(current):
            missing = sorted(set(current) - set(state))
            unexpected = sorted(set(state) - set(current))
            raise ValueError(
                "draft model state keys mismatch: "
                f"missing={missing!r}, unexpected={unexpected!r}"
            )
        for name, expected in current.items():
            actual = state[name]
            if not isinstance(actual, torch.Tensor):
                raise TypeError(f"draft model state {name!r} is not a tensor")
            if tuple(actual.shape) != tuple(expected.shape):
                raise ValueError(
                    f"draft model state shape mismatch for {name!r}: "
                    f"checkpoint={tuple(actual.shape)!r}, "
                    f"current={tuple(expected.shape)!r}"
                )
            if actual.dtype != expected.dtype:
                raise ValueError(
                    f"draft model state dtype mismatch for {name!r}: "
                    f"checkpoint={actual.dtype}, current={expected.dtype}"
                )

    def _validate_optimizer_state(self, state: Any) -> None:
        if not isinstance(state, dict):
            raise TypeError("draft optimizer state must be a mapping")
        saved_state = state.get("state")
        if not isinstance(saved_state, dict):
            raise TypeError("draft optimizer parameter state must be a mapping")
        groups = state.get("param_groups")
        if not isinstance(groups, list):
            raise TypeError("draft optimizer state param_groups must be a list")
        current_groups = self.optimizer.param_groups
        if len(groups) != len(current_groups):
            raise ValueError(
                "draft optimizer param-group count mismatch: "
                f"checkpoint={len(groups)}, current={len(current_groups)}"
            )
        optimizer_to_model = {
            id(optimizer_parameter): model_parameter
            for optimizer_parameter, model_parameter in zip(
                getattr(self.optimizer, "_optimizer_params", ()),
                getattr(self.optimizer, "_model_params", ()),
            )
        }
        saved_to_current: dict[Any, torch.Tensor] = {}
        for index, (saved, current) in enumerate(zip(groups, current_groups)):
            saved_parameters = saved.get("params") if isinstance(saved, dict) else None
            if not isinstance(saved_parameters, list):
                raise TypeError(
                    f"draft optimizer parameter list missing for group {index}"
                )
            if len(saved_parameters) != len(current["params"]):
                raise ValueError(
                    "draft optimizer parameter count mismatch for group "
                    f"{index}: checkpoint={len(saved_parameters)}, "
                    f"current={len(current['params'])}"
                )
            for saved_id, current_parameter in zip(saved_parameters, current["params"]):
                if (
                    saved_id in saved_to_current
                    and saved_to_current[saved_id] is not current_parameter
                ):
                    raise ValueError(
                        f"draft optimizer parameter ID {saved_id!r} is duplicated"
                    )
                model_parameter = optimizer_to_model.get(id(current_parameter))
                if model_parameter is not None and tuple(
                    model_parameter.shape
                ) != tuple(current_parameter.shape):
                    raise ValueError(
                        "draft optimizer/model parameter shape mismatch for saved "
                        f"parameter ID {saved_id!r}"
                    )
                saved_to_current[saved_id] = current_parameter

        unknown_state_ids = set(saved_state) - set(saved_to_current)
        if unknown_state_ids:
            raise ValueError(
                "draft optimizer state has unknown parameter IDs: "
                f"{sorted(unknown_state_ids, key=str)!r}"
            )
        for saved_id, parameter_state in saved_state.items():
            if not isinstance(parameter_state, dict):
                raise TypeError(
                    f"draft optimizer state for parameter {saved_id!r} "
                    "must be a mapping"
                )
            current_parameter = saved_to_current[saved_id]
            expected_shape = tuple(current_parameter.shape)
            expected_dtype = current_parameter.dtype
            for state_name, value in parameter_state.items():
                if not isinstance(value, torch.Tensor):
                    continue
                if value.ndim == 0 and str(state_name).lower() in {"step", "steps"}:
                    continue
                if tuple(value.shape) != expected_shape:
                    raise ValueError(
                        "draft optimizer tensor shape mismatch for "
                        f"parameter {saved_id!r} state {state_name!r}: "
                        f"checkpoint={tuple(value.shape)!r}, "
                        f"current={expected_shape!r}"
                    )
                if value.dtype != expected_dtype:
                    raise ValueError(
                        "draft optimizer tensor dtype mismatch for "
                        f"parameter {saved_id!r} state {state_name!r}: "
                        f"checkpoint={value.dtype}, current={expected_dtype}"
                    )

        current_masters = getattr(self.optimizer, "_fp32_masters", None)
        saved_masters = state.get("_fp32_masters")
        if current_masters is None:
            if saved_masters is not None:
                raise ValueError(
                    "draft optimizer checkpoint has unexpected FP32 masters"
                )
            return
        if not isinstance(saved_masters, dict):
            raise TypeError("draft optimizer FP32 masters must be a mapping")
        expected_master_keys = {
            str(index)
            for index, parameter in enumerate(current_masters)
            if parameter is not None
        }
        if set(saved_masters) != expected_master_keys:
            raise ValueError(
                "draft optimizer FP32 master keys mismatch: "
                f"checkpoint={sorted(saved_masters)!r}, "
                f"current={sorted(expected_master_keys)!r}"
            )
        for key, value in saved_masters.items():
            if not isinstance(value, torch.Tensor):
                raise TypeError(f"draft optimizer FP32 master {key!r} is not a tensor")
            current_master = current_masters[int(key)]
            if tuple(value.shape) != tuple(current_master.shape):
                raise ValueError(
                    f"draft optimizer FP32 master shape mismatch for {key!r}: "
                    f"checkpoint={tuple(value.shape)!r}, "
                    f"current={tuple(current_master.shape)!r}"
                )
            if value.dtype != torch.float32:
                raise ValueError(
                    f"draft optimizer FP32 master dtype mismatch for {key!r}: "
                    f"checkpoint={value.dtype}, current={torch.float32}"
                )

    def _validate_scheduler_state(self, state: Any) -> None:
        if self.scheduler is None:
            if state is not None:
                raise ValueError("draft scheduler presence mismatch")
            return
        if not isinstance(state, dict):
            raise TypeError("draft scheduler state must be a mapping")
        current = self.scheduler.state_dict()
        if self._state_key_structure(state) != self._state_key_structure(current):
            raise ValueError(
                "draft scheduler state keys or structure mismatch: "
                f"checkpoint={self._state_key_structure(state)!r}, "
                f"current={self._state_key_structure(current)!r}"
            )

    def _validate_anchor_rng_state(self, state: Any) -> None:
        if not isinstance(state, torch.Tensor):
            raise TypeError("draft anchor RNG state must be a tensor")
        try:
            temporary = torch.Generator(device=self.anchor_generator.device)
            temporary.set_state(state.cpu())
        except (RuntimeError, TypeError) as exc:
            raise ValueError("draft anchor RNG state is invalid") from exc

    @staticmethod
    def _require_single_gpu(world_size: int) -> None:
        if int(world_size) != 1:
            raise NotImplementedError(
                "online draft checkpointing supports one-GPU mode only; "
                f"got world_size={world_size}"
            )

    @staticmethod
    def _state_values_equal(left: Any, right: Any) -> bool:
        if isinstance(left, torch.Tensor) and isinstance(right, torch.Tensor):
            return (
                left.shape == right.shape
                and left.dtype == right.dtype
                and torch.equal(left, right)
            )
        if isinstance(left, dict) and isinstance(right, dict):
            return set(left) == set(right) and all(
                DraftTrainer._state_values_equal(left[key], right[key]) for key in left
            )
        if isinstance(left, (list, tuple)) and isinstance(right, (list, tuple)):
            return len(left) == len(right) and all(
                DraftTrainer._state_values_equal(a, b)
                for a, b in zip(left, right, strict=True)
            )
        return left == right

    @staticmethod
    def _raise_distributed_checkpoint_failure(
        local_error: Exception | None,
        *,
        world_size: int,
        phase: str,
    ) -> None:
        failures: list[str | None] = [None] * int(world_size)
        torch.distributed.all_gather_object(
            failures,
            (
                None
                if local_error is None
                else f"{type(local_error).__name__}: {local_error}"
            ),
        )
        if any(failures):
            raise RuntimeError(
                f"distributed draft checkpoint {phase} failed: {failures}"
            ) from local_error

    def _save_distributed_checkpoint(
        self,
        path: str | Path,
        *,
        world_size: int,
        rank: int,
    ) -> None:
        if not torch.distributed.is_initialized():
            raise RuntimeError("distributed draft checkpoint requires a process group")
        import torch.distributed.checkpoint as dcp
        from torch.distributed.checkpoint.state_dict import (
            StateDictOptions,
            get_model_state_dict,
        )

        root = Path(path)
        setup_error: Exception | None = None
        if int(rank) == 0:
            try:
                root.mkdir(parents=True, exist_ok=True)
            except Exception as exc:  # noqa: BLE001 - propagate across ranks
                setup_error = exc
        setup_failures: list[str | None] = [None] * int(world_size)
        torch.distributed.all_gather_object(
            setup_failures,
            (
                None
                if setup_error is None
                else f"{type(setup_error).__name__}: {setup_error}"
            ),
        )
        if any(setup_failures):
            raise RuntimeError(
                f"distributed draft checkpoint setup failed: {setup_failures}"
            ) from setup_error
        generation = [uuid.uuid4().hex if int(rank) == 0 else None]
        torch.distributed.broadcast_object_list(generation, src=0)
        generation_id = str(generation[0])
        temporary_dir = root / f".draft_dist_generation_{generation_id}.incomplete"
        final_dir = root / f"draft_dist_generation_{generation_id}"
        temporary_setup_error: Exception | None = None
        if int(rank) == 0:
            try:
                shutil.rmtree(temporary_dir, ignore_errors=True)
                temporary_dir.mkdir(parents=True)
            except Exception as exc:  # noqa: BLE001 - propagate before collective
                temporary_setup_error = exc
        self._raise_distributed_checkpoint_failure(
            temporary_setup_error,
            world_size=world_size,
            phase="generation setup",
        )

        metadata_error: Exception | None = None
        local_metadata = None
        try:
            scheduler_state = (
                self.scheduler.state_dict() if self.scheduler is not None else None
            )
            local_metadata = {
                "completed_steps": int(self.completed_steps),
                "joint_local_version": int(self.joint_local_version),
                "scheduler_state": scheduler_state,
                "anchor_rng_state": self.get_anchor_rng_state(),
            }
        except Exception as exc:  # noqa: BLE001 - propagate before metadata gather
            metadata_error = exc
        self._raise_distributed_checkpoint_failure(
            metadata_error,
            world_size=world_size,
            phase="metadata preparation",
        )
        assert local_metadata is not None
        rank_metadata: list[dict[str, Any] | None] = [None] * int(world_size)
        torch.distributed.all_gather_object(rank_metadata, local_metadata)
        baseline = rank_metadata[0]
        if baseline is None or any(item is None for item in rank_metadata):
            raise RuntimeError("distributed draft checkpoint metadata gather failed")
        for other in rank_metadata[1:]:
            assert other is not None
            if (
                other["completed_steps"] != baseline["completed_steps"]
                or other["joint_local_version"] != baseline["joint_local_version"]
                or not self._state_values_equal(
                    other["scheduler_state"], baseline["scheduler_state"]
                )
            ):
                raise RuntimeError(
                    "distributed draft ranks disagree on step/version/scheduler"
                )

        preparation_error: Exception | None = None
        state = None
        try:
            options = StateDictOptions(full_state_dict=False, cpu_offload=True)
            state = {
                "model": get_model_state_dict(self.model, options=options),
                "optimizer": self.optimizer.distributed_state_dict(self.model, options),
                "optimizer_masters": self.optimizer.distributed_master_state_dict(
                    self.model, options
                ),
            }
        except Exception as exc:  # noqa: BLE001 - propagate before DCP collective
            preparation_error = exc
        self._raise_distributed_checkpoint_failure(
            preparation_error,
            world_size=world_size,
            phase="save preparation",
        )
        assert state is not None
        dcp.save(state, checkpoint_id=temporary_dir)

        publication_error: Exception | None = None
        if int(rank) == 0:
            try:
                if not (temporary_dir / ".metadata").is_file():
                    raise RuntimeError(
                        "distributed draft checkpoint has no DCP metadata"
                    )
                os.replace(temporary_dir, final_dir)
                payload_files = [
                    {
                        "filename": item.name,
                        "size": item.stat().st_size,
                        "sha256": _sha256_file(item),
                    }
                    for item in sorted(final_dir.iterdir())
                    if item.is_file()
                ]
                manifest = {
                    "version": DRAFT_CHECKPOINT_VERSION,
                    "distributed_version": DISTRIBUTED_DRAFT_CHECKPOINT_VERSION,
                    "format": "fsdp2_sharded",
                    "world_size": int(world_size),
                    "architecture": type(self._anchor_model).__name__,
                    "model_name": self.model_name,
                    "checkpoint_identity": self.checkpoint_identity,
                    "geometry": self._geometry(),
                    "completed_steps": int(baseline["completed_steps"]),
                    "joint_local_version": int(baseline["joint_local_version"]),
                    "optimizer_fingerprint": self._optimizer_fingerprint(),
                    "has_optimizer_parameter_state": False,
                    "payloads": {},
                    "generation_id": generation_id,
                    "generation_dir": final_dir.name,
                    "payload_files": payload_files,
                    "scheduler_state": baseline["scheduler_state"],
                    "anchor_rng_state": baseline["anchor_rng_state"],
                    "rank_anchor_rng_states": [
                        item["anchor_rng_state"]
                        for item in rank_metadata
                        if item is not None
                    ],
                }
                paths = self.distributed_checkpoint_paths(root, world_size=world_size)
                temporary_manifest = paths["manifest"].with_name(
                    f".{paths['manifest'].name}.{generation_id}.tmp"
                )
                torch.save(manifest, temporary_manifest)
                self._flush_file(temporary_manifest)
                os.replace(temporary_manifest, paths["manifest"])
                for orphan in root.glob("draft_dist_generation_*"):
                    if orphan != final_dir and orphan.is_dir():
                        shutil.rmtree(orphan, ignore_errors=True)
            except Exception as exc:  # noqa: BLE001 - propagate across ranks
                publication_error = exc
        publication_failures: list[str | None] = [None] * int(world_size)
        torch.distributed.all_gather_object(
            publication_failures,
            (
                None
                if publication_error is None
                else f"{type(publication_error).__name__}: {publication_error}"
            ),
        )
        if any(publication_failures):
            raise RuntimeError(
                "distributed draft checkpoint publication failed: "
                f"{publication_failures}"
            ) from publication_error

    def _read_distributed_manifest(
        self,
        path: str | Path,
        *,
        world_size: int,
        rank: int,
        expected_manifest_sha256: str | None = None,
    ) -> tuple[dict[str, Any], Path, str]:
        paths = self.distributed_checkpoint_paths(path, world_size=world_size)
        manifest_path = paths["manifest"]
        if not manifest_path.is_file():
            raise FileNotFoundError(
                f"missing distributed draft checkpoint manifest: {manifest_path}"
            )
        manifest_sha256 = _sha256_file(manifest_path)
        if (
            expected_manifest_sha256 is not None
            and manifest_sha256 != expected_manifest_sha256
        ):
            raise ValueError("distributed draft checkpoint manifest changed")
        manifest = torch.load(manifest_path, map_location="cpu", weights_only=False)
        if not isinstance(manifest, dict):
            raise TypeError("distributed draft checkpoint manifest must be a mapping")
        self._validate_manifest(manifest)
        if manifest.get("distributed_version") != DISTRIBUTED_DRAFT_CHECKPOINT_VERSION:
            raise ValueError("unsupported distributed draft checkpoint version")
        if manifest.get("format") != "fsdp2_sharded":
            raise ValueError("distributed draft checkpoint format mismatch")
        if int(manifest.get("world_size", -1)) != int(world_size):
            raise ValueError(
                "distributed draft checkpoint world size mismatch: "
                f"checkpoint={manifest.get('world_size')}, current={world_size}"
            )
        rank_states = manifest.get("rank_anchor_rng_states")
        if not isinstance(rank_states, list) or len(rank_states) != int(world_size):
            raise ValueError("distributed draft rank RNG state count mismatch")
        self._validate_anchor_rng_state(rank_states[int(rank)])
        generation_name = manifest.get("generation_dir")
        if (
            not isinstance(generation_name, str)
            or Path(generation_name).name != generation_name
        ):
            raise ValueError("distributed draft generation path is unsafe")
        generation_dir = Path(path) / generation_name
        if not generation_dir.is_dir():
            raise FileNotFoundError(
                f"missing distributed draft generation: {generation_dir}"
            )
        payload_files = manifest.get("payload_files")
        if not isinstance(payload_files, list) or not payload_files:
            raise ValueError("distributed draft payload file manifest is empty")
        for payload_index, metadata in enumerate(payload_files):
            if payload_index % int(world_size) != int(rank):
                continue
            filename = metadata.get("filename") if isinstance(metadata, dict) else None
            if not isinstance(filename, str) or Path(filename).name != filename:
                raise ValueError("distributed draft payload filename is unsafe")
            payload = generation_dir / filename
            if not payload.is_file() or payload.stat().st_size != metadata.get("size"):
                raise ValueError(f"distributed draft payload size mismatch: {filename}")
            expected_digest = metadata.get("sha256")
            if expected_digest is not None and _sha256_file(payload) != expected_digest:
                raise ValueError(
                    f"distributed draft payload digest mismatch: {filename}"
                )
        if int(rank) == 0 and not (generation_dir / ".metadata").is_file():
            raise FileNotFoundError("distributed draft DCP metadata is missing")
        return manifest, generation_dir, manifest_sha256

    def _validate_distributed_checkpoint(
        self, path: str | Path, *, world_size: int, rank: int
    ) -> dict[str, Any]:
        _manifest, _generation, manifest_sha256 = self._read_distributed_manifest(
            path,
            world_size=world_size,
            rank=rank,
        )
        return {"manifest_sha256": manifest_sha256}

    def _load_distributed_checkpoint(
        self,
        path: str | Path,
        *,
        world_size: int,
        rank: int,
        validated_checkpoint: dict[str, Any] | None,
    ) -> None:
        if not torch.distributed.is_initialized():
            raise RuntimeError("distributed draft checkpoint requires a process group")
        import torch.distributed.checkpoint as dcp
        from torch.distributed.checkpoint.state_dict import (
            StateDictOptions,
            get_model_state_dict,
            set_model_state_dict,
        )

        validation_error: Exception | None = None
        marker = validated_checkpoint
        manifest = None
        generation_dir = None
        try:
            marker = marker or self._validate_distributed_checkpoint(
                path,
                world_size=world_size,
                rank=rank,
            )
            manifest, generation_dir, _manifest_sha256 = (
                self._read_distributed_manifest(
                    path,
                    world_size=world_size,
                    rank=rank,
                    expected_manifest_sha256=marker["manifest_sha256"],
                )
            )
        except Exception as exc:  # noqa: BLE001 - synchronize before DCP
            validation_error = exc
        self._raise_distributed_checkpoint_failure(
            validation_error,
            world_size=world_size,
            phase="load validation",
        )
        assert marker is not None
        assert manifest is not None
        assert generation_dir is not None
        preparation_error: Exception | None = None
        state = None
        options = StateDictOptions(full_state_dict=False, cpu_offload=True)
        try:
            prepare = getattr(
                self.optimizer, "prepare_distributed_state_dict_load", None
            )
            if callable(prepare):
                prepare()
            state = {
                "model": get_model_state_dict(self.model, options=options),
                "optimizer": self.optimizer.distributed_state_dict(self.model, options),
                "optimizer_masters": self.optimizer.distributed_master_state_dict(
                    self.model, options
                ),
            }
        except Exception as exc:  # noqa: BLE001 - propagate before DCP collective
            preparation_error = exc
        self._raise_distributed_checkpoint_failure(
            preparation_error,
            world_size=world_size,
            phase="load preparation",
        )
        assert state is not None
        dcp.load(state, checkpoint_id=generation_dir)
        application_error: Exception | None = None
        try:
            set_model_state_dict(self.model, state["model"], options=options)
            self.optimizer.load_distributed_state_dict(
                self.model, state["optimizer"], options
            )
            self.optimizer.load_distributed_master_state_dict(
                self.model, state["optimizer_masters"], options
            )
            if self.scheduler is not None:
                self.scheduler.load_state_dict(manifest["scheduler_state"])
            self.set_anchor_rng_state(manifest["rank_anchor_rng_states"][int(rank)])
            self.completed_steps = int(manifest["completed_steps"])
            self.joint_local_version = int(manifest["joint_local_version"])
        except Exception as exc:  # noqa: BLE001 - fail-stop after DCP mutation
            application_error = exc
        self._raise_distributed_checkpoint_failure(
            application_error,
            world_size=world_size,
            phase="load application",
        )

    @staticmethod
    def _flush_file(path: Path) -> None:
        with path.open("r+b") as stream:
            stream.flush()
            os.fsync(stream.fileno())

    @staticmethod
    def _payload_metadata(path: Path, final_path: Path) -> dict[str, Any]:
        return {
            "filename": final_path.name,
            "size": path.stat().st_size,
            "sha256": _sha256_file(path),
        }

    def _verify_payload_integrity(
        self,
        root: Path,
        *,
        world_size: int,
        rank: int,
        manifest: dict[str, Any],
    ) -> dict[str, Path]:
        payloads = manifest.get("payloads")
        if not isinstance(payloads, dict):
            raise TypeError("draft checkpoint payload metadata must be a mapping")
        expected_names = {"model", "optimizer"}
        if manifest["has_optimizer_parameter_state"]:
            expected_names.add("parameter_state")
        if set(payloads) != expected_names:
            raise ValueError(
                "draft checkpoint payload set mismatch: "
                f"checkpoint={sorted(payloads)!r}, current={sorted(expected_names)!r}"
            )
        expected_paths = self._generation_payload_paths(
            root,
            world_size=world_size,
            rank=rank,
            generation_id=manifest["generation_id"],
        )
        resolved: dict[str, Path] = {}
        for name in sorted(expected_names):
            metadata = payloads[name]
            if not isinstance(metadata, dict):
                raise TypeError(
                    f"draft checkpoint payload metadata for {name!r} must be a mapping"
                )
            filename = metadata.get("filename")
            if (
                not isinstance(filename, str)
                or not filename
                or Path(filename).name != filename
                or "/" in filename
                or "\\" in filename
            ):
                raise ValueError(
                    f"draft checkpoint payload filename is unsafe for {name}"
                )
            payload_path = root / filename
            if filename != expected_paths[name].name:
                raise ValueError(
                    f"draft checkpoint payload filename mismatch for {name}"
                )
            resolved[name] = payload_path
            if not payload_path.is_file():
                raise FileNotFoundError(
                    f"missing draft checkpoint {name}: {payload_path}"
                )
            actual_size = payload_path.stat().st_size
            if metadata.get("size") != actual_size:
                raise ValueError(
                    f"draft checkpoint payload size mismatch for {name}: "
                    f"checkpoint={metadata.get('size')!r}, current={actual_size}"
                )
            expected_digest = metadata.get("sha256")
            actual_digest = _sha256_file(payload_path)
            if expected_digest != actual_digest:
                raise ValueError(f"draft checkpoint payload digest mismatch for {name}")
        return resolved

    def save_checkpoint(self, path: str | Path, *, world_size: int, rank: int) -> None:
        if int(world_size) > 1:
            self._save_distributed_checkpoint(
                path,
                world_size=world_size,
                rank=rank,
            )
            return
        paths = self.checkpoint_paths(path, world_size=world_size, rank=rank)
        paths["manifest"].parent.mkdir(parents=True, exist_ok=True)
        save_parameter_state = getattr(self.optimizer, "save_parameter_state", None)
        has_parameter_state = callable(save_parameter_state)
        generation_id = uuid.uuid4().hex
        generation_paths = self._generation_payload_paths(
            path,
            world_size=world_size,
            rank=rank,
            generation_id=generation_id,
        )
        temporary = {
            name: final_path.with_name(f".{final_path.name}.tmp")
            for name, final_path in generation_paths.items()
        }
        temporary["manifest"] = paths["manifest"].with_name(
            f".{paths['manifest'].name}.{generation_id}.tmp"
        )
        payload_names = ["model", "optimizer"]
        if has_parameter_state:
            payload_names.append("parameter_state")
        try:
            torch.save(self.model.state_dict(), temporary["model"])
            self._flush_file(temporary["model"])
            torch.save(self.optimizer.state_dict(), temporary["optimizer"])
            self._flush_file(temporary["optimizer"])
            if has_parameter_state:
                save_parameter_state(str(temporary["parameter_state"]))
                self._flush_file(temporary["parameter_state"])
            payloads = {
                name: self._payload_metadata(
                    temporary[name],
                    generation_paths[name],
                )
                for name in payload_names
            }
            torch.save(
                self.checkpoint_manifest(
                    has_parameter_state=has_parameter_state,
                    payloads=payloads,
                    generation_id=generation_id,
                ),
                temporary["manifest"],
            )
            self._flush_file(temporary["manifest"])
            for name in payload_names:
                os.replace(temporary[name], generation_paths[name])
            # The manifest is the commit marker and is always published last.
            os.replace(temporary["manifest"], paths["manifest"])
            retained = {generation_paths[name] for name in payload_names}
            for prefix in (
                "draft_model_generation_",
                "draft_optim_generation_",
                "draft_optim_parameter_state_generation_",
            ):
                pattern = f"{prefix}*_world_size_{int(world_size)}_rank_{int(rank)}.pt"
                for orphan in paths["manifest"].parent.glob(pattern):
                    if orphan not in retained:
                        try:
                            orphan.unlink()
                        except OSError:
                            pass
        finally:
            for temporary_path in temporary.values():
                temporary_path.unlink(missing_ok=True)

    def _read_validated_checkpoint(
        self,
        path: str | Path,
        *,
        world_size: int,
        rank: int,
        expected_manifest_sha256: str | None = None,
    ) -> dict[str, Any]:
        self._require_single_gpu(world_size)
        paths = self.checkpoint_paths(path, world_size=world_size, rank=rank)
        if not paths["manifest"].is_file():
            raise FileNotFoundError(
                f"missing draft checkpoint manifest: {paths['manifest']}"
            )
        manifest_sha256 = _sha256_file(paths["manifest"])
        if (
            expected_manifest_sha256 is not None
            and manifest_sha256 != expected_manifest_sha256
        ):
            raise ValueError("draft checkpoint manifest changed after preflight")
        manifest = torch.load(paths["manifest"], map_location="cpu", weights_only=False)
        if not isinstance(manifest, dict):
            raise TypeError("draft checkpoint manifest must be a mapping")
        self._validate_manifest(manifest)
        payload_paths = self._verify_payload_integrity(
            paths["manifest"].parent,
            world_size=world_size,
            rank=rank,
            manifest=manifest,
        )
        model_state = torch.load(
            payload_paths["model"], map_location="cpu", weights_only=False
        )
        optimizer_state = torch.load(
            payload_paths["optimizer"], map_location="cpu", weights_only=False
        )
        has_parameter_state = bool(manifest["has_optimizer_parameter_state"])
        load_parameter_state = getattr(self.optimizer, "load_parameter_state", None)
        if has_parameter_state and not callable(load_parameter_state):
            raise ValueError(
                "draft checkpoint requires optimizer parameter-state loading"
            )
        self._validate_model_state(model_state)
        self._validate_optimizer_state(optimizer_state)
        self._validate_scheduler_state(manifest["scheduler_state"])
        self._validate_anchor_rng_state(manifest["anchor_rng_state"])
        return {
            "manifest_sha256": manifest_sha256,
            "manifest": manifest,
            "model": model_state,
            "optimizer": optimizer_state,
            "load_parameter_state": load_parameter_state,
            "payload_paths": payload_paths,
        }

    def validate_checkpoint(
        self, path: str | Path, *, world_size: int, rank: int
    ) -> dict[str, Any]:
        """Validate payloads and return only a lightweight immutable marker."""
        if int(world_size) > 1:
            return self._validate_distributed_checkpoint(
                path,
                world_size=world_size,
                rank=rank,
            )
        payload = self._read_validated_checkpoint(
            path,
            world_size=world_size,
            rank=rank,
        )
        manifest_sha256 = payload["manifest_sha256"]
        del payload
        return {"manifest_sha256": manifest_sha256}

    def load_checkpoint(
        self,
        path: str | Path,
        *,
        world_size: int,
        rank: int,
        validated_checkpoint: dict[str, Any] | None = None,
    ) -> None:
        """Restore a validated checkpoint.

        A custom optimizer ``load_parameter_state`` call cannot be dry-run. If
        it fails, the worker is fail-stop and must resume from the last valid
        checkpoint. All ordinary structural mismatches are rejected first.
        """
        if int(world_size) > 1:
            self._load_distributed_checkpoint(
                path,
                world_size=world_size,
                rank=rank,
                validated_checkpoint=validated_checkpoint,
            )
            return
        marker = validated_checkpoint or self.validate_checkpoint(
            path,
            world_size=world_size,
            rank=rank,
        )
        payload = self._read_validated_checkpoint(
            path,
            world_size=world_size,
            rank=rank,
            expected_manifest_sha256=marker["manifest_sha256"],
        )
        manifest = payload["manifest"]
        model_state = payload["model"]
        optimizer_state = payload["optimizer"]
        self.model.load_state_dict(model_state, strict=True)
        self.optimizer.load_state_dict(optimizer_state)
        if bool(manifest["has_optimizer_parameter_state"]):
            payload["load_parameter_state"](
                str(payload["payload_paths"]["parameter_state"])
            )
        scheduler_state = manifest.get("scheduler_state")
        if self.scheduler is not None:
            self.scheduler.load_state_dict(scheduler_state)
        self.set_anchor_rng_state(manifest["anchor_rng_state"])
        self.completed_steps = int(manifest["completed_steps"])
        self.joint_local_version = int(manifest["joint_local_version"])

    def get_anchor_rng_state(self) -> torch.Tensor:
        return self.anchor_generator.get_state().cpu()

    def set_anchor_rng_state(self, state: torch.Tensor) -> None:
        self.anchor_generator.set_state(state.cpu())

    def iter_export_parameters(
        self,
        *,
        world_size: int,
        dtensor_type: type | tuple[type, ...] | None = None,
    ):
        """Yield draft-private checkpoint tensors in ATOM's accepted source format."""
        if dtensor_type is None:
            from torch.distributed.tensor import DTensor

            dtensor_type = DTensor
        for name, parameter in self.model.named_parameters():
            if isinstance(parameter, dtensor_type):
                local_bf16 = parameter.to(dtype=torch.bfloat16)
                full = local_bf16.full_tensor()
                del local_bf16
            else:
                if int(world_size) > 1 and not bool(
                    getattr(parameter, "_draft_replicated", False)
                ):
                    raise TypeError(
                        "draft export found non-DTensor parameter "
                        f"{name!r} under world_size={world_size}; FSDP parameters "
                        "must be DTensors unless explicitly marked replicated"
                    )
                full = parameter.to(dtype=torch.bfloat16)
            exported = full.detach().contiguous()
            yield name, exported
            del exported, full, parameter, name

    def export_parameter_names(self, *, world_size: int) -> tuple[str, ...]:
        """Return the source manifest without gathering or converting tensors."""
        if int(world_size) < 1:
            raise ValueError(
                f"draft export world_size must be positive, got {world_size}"
            )
        return tuple(name for name, _ in self.model.named_parameters())

    def record_joint_step(self, *, draft_applied: bool = True) -> None:
        """One joint version per applied policy step; the draft's own optimizer
        step count moves only when the draft stepped too."""
        if draft_applied:
            self.completed_steps += 1
        self.joint_local_version += 1

    def begin_train_batch(self) -> None:
        self.weight_provider.begin_train_batch()
        self.optimizer.zero_grad(set_to_none=True)
        self.model.train()

    def prepare_microbatch_loss_metadata(
        self, microbatches: list[dict[str, Any]]
    ) -> None:
        """Sample every microbatch's anchors and pool one train-batch denominator."""
        self._prepared_microbatches = microbatches
        self._prepared_microbatch_index = 0
        local_denominators = []
        decay_gamma = float(self.config.loss_decay_gamma)
        for microbatch in microbatches:
            packed = microbatch["_packed"]
            full_loss_mask = microbatch["draft_loss_mask"].to(
                device=packed.input_ids.device
            )
            seq_lens = packed.seq_lens.to(device=packed.input_ids.device)
            width = int(full_loss_mask.shape[1])
            positions = torch.arange(width, device=packed.input_ids.device).unsqueeze(0)
            real_tokens = positions >= (width - seq_lens).unsqueeze(1)
            packed_loss_mask = full_loss_mask[real_tokens].unsqueeze(0)
            document_ids = torch.arange(
                int(seq_lens.shape[0]),
                dtype=torch.long,
                device=packed.input_ids.device,
            ).repeat_interleave(seq_lens)
            metadata = self._anchor_model.prepare_loss_metadata(
                packed.input_ids,
                packed_loss_mask,
                decay_gamma,
                document_ids=document_ids.unsqueeze(0),
                position_ids=packed.position_ids,
            )
            microbatch["_draft_loss_metadata"] = metadata
            local_denominators.append(metadata["local_den"])

        if not local_denominators:
            raise ValueError("draft co-training requires at least one microbatch")
        denominator = torch.stack(local_denominators).sum().detach()
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            torch.distributed.all_reduce(denominator, op=torch.distributed.ReduceOp.SUM)
        self._global_loss_denominator = denominator

    def finish_train_batch(self, *, step_applied: bool) -> None:
        del step_applied
        self.weight_provider.invalidate()
        for microbatch in self._prepared_microbatches:
            microbatch.pop("_draft_loss_metadata", None)
        self._prepared_microbatches = []
        self._prepared_microbatch_index = 0
        self._global_loss_denominator = None

    def zero_grad(self) -> None:
        self.optimizer.zero_grad(set_to_none=True)

    def compute_loss(self, teacher_batch: Any) -> tuple[torch.Tensor, dict[str, float]]:
        lm_head_weight = self.weight_provider.snapshot()
        prepared_kwargs: dict[str, Any] = {}
        if self._prepared_microbatches:
            if self._prepared_microbatch_index >= len(self._prepared_microbatches):
                raise RuntimeError("draft loss metadata was exhausted")
            microbatch = self._prepared_microbatches[self._prepared_microbatch_index]
            self._prepared_microbatch_index += 1
            prepared_kwargs = {
                "loss_metadata": microbatch["_draft_loss_metadata"],
                "global_denominator": self._global_loss_denominator,
            }
        result = self.model(
            teacher_batch,
            lm_head_weight=lm_head_weight,
            ce_alpha=float(self.config.ce_loss_alpha),
            l1_alpha=float(self.config.l1_loss_alpha),
            conf_alpha=float(self.config.confidence_loss_alpha),
            decay_gamma=float(self.config.loss_decay_gamma),
            **prepared_kwargs,
        )
        loss = result["total_loss"]
        metrics: dict[str, float] = {}
        for source, target in (
            ("total_loss", "loss"),
            ("ce_loss", "ce_loss"),
            ("tv_loss", "tv_loss"),
            ("conf_loss", "conf_loss"),
        ):
            value = result.get(source)
            if value is not None:
                metrics[target] = float(torch.as_tensor(value).detach())
        return loss, metrics

    def compute_grad_norm(self) -> torch.Tensor:
        clip = getattr(self.optimizer, "clip_grad_norm", None)
        if callable(clip):
            norm = clip(self.max_grad_norm)
        else:
            try:
                from atomrl.utils.fsdp_utils import fsdp2_clip_grad_norm_

                norm = fsdp2_clip_grad_norm_(
                    self.model.parameters(), max_norm=self.max_grad_norm
                )
            except RuntimeError:
                norm = torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), self.max_grad_norm
                )
        if hasattr(norm, "full_tensor"):
            norm = norm.full_tensor()
        return torch.as_tensor(norm)

    def apply_optimizer_step(self) -> None:
        prepared_step = getattr(self.optimizer, "step_after_grad_norm", None)
        if callable(prepared_step):
            prepared_step()
        else:
            self.optimizer.step()

    def step_scheduler(self) -> None:
        if self.scheduler is not None:
            self.scheduler.step()


def _config_value(config: Any, name: str, default: Any = None) -> Any:
    return getattr(config, name, default)


def _draft_field(config: Any, canonical: str) -> Any:
    """A DSpark field under any name the serving side (atom.config) accepts.

    Checkpoints spell the tap ids / mask token / Markov rank as top-level
    names, ``dspark_*`` names or under ``dflash_config``. Reading only the
    top level would train a draft with a different tap set or mask token than
    ATOM later serves it with.
    """
    from atom.config import _standalone_dspark_field

    return _standalone_dspark_field(config, canonical)


def _validate_geometry(
    draft_config: Any, policy_config: Any, target_layer_ids: tuple[int, ...]
) -> None:
    policy_geometry = _config_value(policy_config, "text_config", policy_config)
    for name in ("hidden_size", "vocab_size"):
        draft_value = _config_value(draft_config, name)
        policy_value = _config_value(policy_geometry, name)
        if draft_value != policy_value:
            raise ValueError(
                f"draft {name}={draft_value} does not match policy {name}={policy_value}"
            )
    architecture = tuple(_config_value(draft_config, "architectures", ()) or ())
    if architecture not in {
        ("Qwen3DSparkModel",),
        ("DSparkDraftModel",),
    }:
        raise ValueError(
            "draft checkpoint architectures must be exactly one of "
            "['Qwen3DSparkModel'] or ['DSparkDraftModel']"
        )
    configured_taps = tuple(
        int(value)
        for value in (_draft_field(draft_config, "dspark_target_layer_ids") or ())
    )
    if configured_taps and configured_taps != target_layer_ids:
        raise ValueError(
            f"draft target_layer_ids={configured_taps} do not match "
            f"policy.draft.target_layer_ids={target_layer_ids}"
        )
    policy_layers = int(policy_geometry.num_hidden_layers)
    if any(layer < 0 or layer >= policy_layers for layer in target_layer_ids):
        raise ValueError(
            f"draft target_layer_ids must be within policy's {policy_layers} layers"
        )


def _resolve_target_layer_ids(draft_config: Any, hf_config: Any) -> tuple[int, ...]:
    """The configured taps, else the ones the draft checkpoint declares.

    The taps belong to the draft: it was trained on those layers' hidden
    states, and ATOM serves it with the checkpoint's list. Guessing them from
    the policy's depth could silently feed the draft the wrong layers.
    """
    configured = _config_value(draft_config, "target_layer_ids", None)
    if configured is None:
        configured = _draft_field(hf_config, "dspark_target_layer_ids")
    if not configured:
        raise ValueError(
            "draft checkpoint declares no target_layer_ids (top-level, "
            "dspark_target_layer_ids or dflash_config.target_layer_ids); set "
            "policy.draft.target_layer_ids to the policy layers it was trained on"
        )
    return tuple(int(value) for value in configured)


def build_qwen3_dspark_trainer(
    policy_module: nn.Module,
    policy_config: Any,
    draft_config: Any,
    *,
    total_steps: int,
    device: torch.device,
    dtype: torch.dtype,
    max_grad_norm: float = 1.0,
    config_loader: Callable[[str], Any] | None = None,
    model_factory: Callable[..., nn.Module] | None = None,
    checkpoint_loader: Callable[[nn.Module, str], Any] | None = None,
    optimizer_builder: Callable[..., tuple[torch.optim.Optimizer, Any]] | None = None,
    optimizer_policy: Any | None = None,
    checkpoint_path_resolver: Callable[[str], str] | None = None,
    fsdp_config: dict[str, Any] | None = None,
    distributed_wrapper: Callable[[nn.Module, dict[str, Any]], nn.Module] | None = None,
    world_size: int | None = None,
    actor_rank: int = 0,
    anchor_seed: int = 0,
) -> DraftTrainer:
    """Strictly construct the official online Qwen3 DSpark trainer."""
    if config_loader is None:
        from transformers import AutoConfig

        def config_loader(path: str) -> Any:
            return AutoConfig.from_pretrained(path, trust_remote_code=True)

    if model_factory is None:
        from atomrl.models import Qwen3DSparkModel

        model_factory = Qwen3DSparkModel
    if checkpoint_loader is None:
        from atomrl.models.dspark_hf_import import load_dspark_from_hf

        checkpoint_loader = load_dspark_from_hf
    if optimizer_builder is None:
        from atomrl.trainer.dspark_optimizer import build_dspark_optimizer

        optimizer_builder = build_dspark_optimizer
    if checkpoint_path_resolver is None:
        from huggingface_hub import snapshot_download

        def checkpoint_path_resolver(model_id: str) -> str:
            return snapshot_download(
                repo_id=model_id,
                allow_patterns=[
                    "config.json",
                    "*.safetensors",
                    "*.safetensors.index.json",
                ],
            )

    model_name = str(draft_config.model_name)
    is_local_checkpoint = Path(model_name).is_dir()
    checkpoint_path = (
        model_name if is_local_checkpoint else checkpoint_path_resolver(model_name)
    )
    hf_config = config_loader(checkpoint_path)
    target_layer_ids = _resolve_target_layer_ids(draft_config, hf_config)
    _validate_geometry(hf_config, policy_config, target_layer_ids)

    head_dim = _config_value(
        hf_config,
        "head_dim",
        hf_config.hidden_size // hf_config.num_attention_heads,
    )
    raw_mask_token_id = _draft_field(hf_config, "dspark_noise_token_id")
    if raw_mask_token_id is None:
        # ATOM refuses to serve such a draft; training one would only produce
        # weights that cannot be served with the mask embedding they learned.
        raise ValueError(
            "draft config declares no mask_token_id (top-level, "
            "dspark_noise_token_id or dflash_config.mask_token_id)"
        )
    mask_token_id = int(raw_mask_token_id)
    if mask_token_id < 0 or mask_token_id >= int(hf_config.vocab_size):
        raise ValueError(
            f"draft mask_token_id={mask_token_id} is outside vocab_size="
            f"{hf_config.vocab_size}"
        )
    checkpoint_block_size = _config_value(hf_config, "block_size", None)
    if (
        not isinstance(checkpoint_block_size, int)
        or isinstance(checkpoint_block_size, bool)
        or checkpoint_block_size <= 0
    ):
        raise ValueError(
            "draft config block_size must be a positive integer, "
            f"got {checkpoint_block_size!r}"
        )
    model_kwargs = {
        "hidden_dim": int(hf_config.hidden_size),
        "vocab_size": int(hf_config.vocab_size),
        "num_heads": int(hf_config.num_attention_heads),
        "num_kv_heads": int(hf_config.num_key_value_heads),
        "num_layers": int(hf_config.num_hidden_layers),
        "target_layer_ids": target_layer_ids,
        "block_size": int(
            _config_value(hf_config, "training_block_size", checkpoint_block_size)
        ),
        "ffn_dim": int(hf_config.intermediate_size),
        "head_dim": int(head_dim),
        "rms_norm_eps": float(_config_value(hf_config, "rms_norm_eps", 1e-6)),
        "rope_theta": float(
            _config_value(
                hf_config,
                "rope_theta",
                (_config_value(hf_config, "rope_parameters", None) or {}).get(
                    "rope_theta", 1_000_000.0
                ),
            )
        ),
        "max_position_embeddings": int(
            _config_value(hf_config, "max_position_embeddings", 40960)
        ),
        "anchor_num": int(draft_config.num_anchors),
        "markov_rank": int(_draft_field(hf_config, "dspark_markov_rank") or 0),
        "enable_confidence_head": True,
        "mask_token_id": mask_token_id,
        "require_compiled_flex": bool(
            _config_value(draft_config, "require_compiled_flex", False)
        ),
    }
    rope_parameters = _config_value(hf_config, "rope_parameters", None)
    if rope_parameters:
        rope_scaling = dict(rope_parameters)
        if rope_scaling.get("rope_type", "default") != "default":
            model_kwargs["rope_scaling"] = rope_scaling
    model = model_factory(**model_kwargs)
    checkpoint_loader(model, checkpoint_path)
    model = model.to(device=device, dtype=dtype)

    if world_size is None:
        world_size = (
            torch.distributed.get_world_size()
            if torch.distributed.is_initialized()
            else 1
        )
    if world_size > 1:
        wrapping_config = dict(fsdp_config or {})
        wrapping_config["enabled"] = True
        wrapping_config["strategy"] = "full_shard"
        if distributed_wrapper is None:
            from atomrl.engine.training.fsdp_backend import FSDP2Backend

            def distributed_wrapper(
                value: nn.Module, config: dict[str, Any]
            ) -> nn.Module:
                return FSDP2Backend.apply_fsdp2(value, config)

        model = distributed_wrapper(model, wrapping_config)

    try:
        optimizer, scheduler = optimizer_builder(
            model,
            optimizer_policy or draft_config,
            total_steps=total_steps,
            learning_rate=float(draft_config.learning_rate),
            weight_decay=float(_config_value(draft_config, "weight_decay", 0.01)),
        )
    except TypeError as exc:
        if "weight_decay" in str(exc):
            optimizer, scheduler = optimizer_builder(
                model,
                optimizer_policy or draft_config,
                total_steps=total_steps,
                learning_rate=float(draft_config.learning_rate),
            )
        elif "learning_rate" not in str(exc):
            raise
        else:
            optimizer, scheduler = optimizer_builder(
                model, optimizer_policy or draft_config, total_steps=total_steps
            )
    return DraftTrainer(
        model,
        optimizer,
        scheduler,
        draft_config,
        PolicyWeightProvider(policy_module, target_dtype=dtype),
        max_grad_norm=max_grad_norm,
        target_layer_ids=target_layer_ids,
        mask_token_id=mask_token_id,
        actor_rank=actor_rank,
        checkpoint_identity=_stable_checkpoint_identity(
            model_name,
            checkpoint_path,
            is_local=is_local_checkpoint,
        ),
        checkpoint_model_name="local" if is_local_checkpoint else model_name,
        anchor_seed=anchor_seed,
        anchor_generator_device=device,
    )


__all__ = [
    "DRAFT_CHECKPOINT_VERSION",
    "DraftTrainer",
    "PolicyWeightProvider",
    "build_qwen3_dspark_trainer",
]
