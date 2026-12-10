# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Start Insight for a run, or return its inert stand-ins when it's off.

``main.py`` calls :func:`bootstrap` before ``trainer.setup()``, which is where
the worker groups are created, and closes the session in its ``finally``
block. A failure while opening disables Insight; it never stops training.
Under torchrun, rank 0 opens the job's one attempt and the other ranks get
the inert stand-ins.
"""

from __future__ import annotations

import dataclasses
import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from atomrl.insight.api.launch import NULL_LAUNCH_HOOK, LaunchHook
from atomrl.insight.api.observer import NULL_OBSERVER, Observer
from atomrl.insight.core.config import InsightSettings
from atomrl.insight.core.manager import InsightManager
from atomrl.insight.core.manifest import (
    config_hash,
    config_snapshot,
    dataset_fingerprint,
    package_versions,
    rocm_version,
)
from atomrl.insight.integration.callback import InsightCallback

logger = logging.getLogger(__name__)

# The configuration fields analyzers read, kept in the manifest. The full
# configuration is represented by its hash.
CONFIG_ALLOWLIST = (
    "algorithm.name",
    "algorithm.dapo.filter_groups",
    "policy.model_name",
    "policy.training_backend",
    "policy.generation_backend",
    "policy.train_global_batch_size",
    "policy.gen_batch_size",
    "policy.max_response_length",
    "policy.max_total_sequence_length",
    "policy.generation.vllm_cfg.max_num_seqs",
    "policy.generation.vllm_cfg.calculate_log_probs",
    "controller.ray.enabled",
    "controller.ray.one_step_off_policy",
    "controller.ray.fully_async",
    "controller.ray.actor.num_workers",
    "controller.ray.rollout.num_workers",
    "cluster.num_nodes",
    "cluster.gpus_per_node",
    "weight_sync.enabled",
    "weight_sync.backend",
    "quantization.rollout_correction",
    "num_training_steps",
    "seed",
    "val_steps",
    "insight",
)
PROVENANCE_PACKAGES = (
    "atomrl",
    "atom",
    "torch",
    "ray",
    "amd-aiter",
    "mori",
    "rocm-trace-lite",
    "transformers",
    "vllm",
)
AMDGPU_DRIVER_VERSION = "/sys/module/amdgpu/version"


@dataclass
class InsightSession:
    """What ``main.py`` wires into the trainer; inert when Insight is off."""

    observer: Observer = NULL_OBSERVER
    launch_hook: LaunchHook = NULL_LAUNCH_HOOK
    callback: InsightCallback | None = None
    manager: InsightManager | None = None

    @property
    def enabled(self) -> bool:
        """Whether an attempt is open."""
        return self.manager is not None

    def stop_collectors(self) -> None:
        """Stop the collectors before the trainer tears its workers down."""
        if self.manager is not None:
            try:
                self.manager.stop_collectors()
            except Exception as exc:  # noqa: BLE001 -- never fail the run
                logger.warning("Insight couldn't stop its collectors: %s", exc)

    def close(self, state: str) -> None:
        """Close the attempt as ``complete``, ``failed`` or ``interrupted``."""
        if self.manager is not None:
            try:
                self.manager.close(state)
            except Exception as exc:  # noqa: BLE001 -- never fail the run
                logger.warning("Insight couldn't close cleanly: %s", exc)


def _driver_version() -> str | None:
    try:
        return Path(AMDGPU_DRIVER_VERSION).read_text().strip() or None
    except OSError:
        return None


def provenance(config: Any) -> dict[str, Any]:
    """What a result depends on: versions, hardware, data and seeds."""
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    reward = config.reward
    return {
        "versions": package_versions(PROVENANCE_PACKAGES),
        "rocm": rocm_version(),
        "hip": getattr(torch.version, "hip", None),
        "gpu": gpu,
        "amdgpu_driver": _driver_version(),
        "seeds": {"seed": config.seed, "shuffle_seed": reward.shuffle_seed},
        "datasets": {
            "train": dataset_fingerprint(reward.dataset, reward.dataset_split),
            "validation": (
                dataset_fingerprint(config.val_dataset) if config.val_dataset else None
            ),
        },
    }


def distributed_rank() -> int:
    """This process's rank in a torch.distributed job, 0 outside one.

    ``main.py`` sets up torchrun's process group before Insight starts, so the
    group answers when there is one; ``RANK`` covers a group not yet joined.
    """
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        return int(torch.distributed.get_rank())
    try:
        return int(os.environ.get("RANK") or 0)
    except ValueError:
        return 0


def bootstrap(config: Any) -> InsightSession:
    """Open an Insight attempt for ``config``, or return inert stand-ins.

    Args:
        config: The run's ``AtomRLConfig``.
    """
    if not config.insight.enabled or distributed_rank() != 0:
        return InsightSession()
    try:
        plain = dataclasses.asdict(config)
        settings = InsightSettings.from_mapping(plain["insight"])
        prefix = config.logger.wandb.name or config.algorithm.name
        manager = InsightManager(
            settings,
            run_id_prefix=prefix,
            manifest_base={
                "config": {
                    "snapshot": config_snapshot(plain, CONFIG_ALLOWLIST),
                    "hash": config_hash(plain),
                },
                "provenance": provenance(config),
            },
            context_options={"num_training_steps": int(config.num_training_steps)},
        )
        manager.open()
    except Exception as exc:  # noqa: BLE001 -- Insight must never stop training
        logger.warning("Insight disabled: it couldn't start: %s", exc)
        return InsightSession()
    datasets = {
        name: location
        for name, location in (
            ("train", config.reward.dataset),
            ("validation", config.val_dataset),
        )
        if location
    }
    if datasets:
        manager.hash_datasets_in_background(datasets)
    logger.info("Insight: writing %s", manager.attempt_dir)
    return InsightSession(
        observer=manager.observer,
        launch_hook=manager.launch_hook,
        callback=InsightCallback(manager),
        manager=manager,
    )
