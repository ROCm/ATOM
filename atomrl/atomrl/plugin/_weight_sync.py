# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Route Megatron-host weight updates to the ATOM rollout service.

With ATOM owning rollout, the hosts run no inference engines of their own, and
each host's ``update_weights`` returns early when it finds none. The patch
installed here keeps the host's Megatron-to-HF export and replaces only the
engine hand-off: rank zero asks the ATOM service to reload the exported HF
checkpoint, and every rank waits for it before training continues.
"""

from __future__ import annotations

import importlib
import logging
import os
import shutil
import tempfile
from contextlib import nullcontext
from datetime import timedelta
from pathlib import Path
from typing import Any

from atomrl.plugin import _atom_service

logger = logging.getLogger(__name__)

WEIGHT_DIR_ENV = "ATOMRL_PLUGIN_WEIGHT_DIR"
_DEFAULT_WEIGHT_DIR = "/dev/shm/atomrl-plugin-weights"
RELOAD_TIMEOUT_ENV = "ATOMRL_PLUGIN_RELOAD_TIMEOUT_S"


def install(framework: str) -> None:
    """Patch the host's Megatron train actor in this process."""
    if framework in {"slime", "vime"}:
        _install_disk_update(framework)
    elif framework == "miles":
        _install_miles_export()
    else:
        raise ValueError(f"no ATOM weight sync for framework {framework!r}")


def _memory_saver_scope(actor_module: Any, args: Any) -> Any:
    saver = getattr(actor_module, "torch_memory_saver", None)
    if saver is not None and getattr(args, "offload_train", False):
        return saver.disable()
    return nullcontext()


def _wait_for_reload() -> None:
    """Hold every rank until rank zero's ATOM reload returns.

    A host barrier on the default group times out at the host's distributed
    timeout (ten minutes by default), which a large reload can outlast.
    """
    import torch.distributed as dist

    timeout = timedelta(seconds=float(os.environ.get(RELOAD_TIMEOUT_ENV, "7200")))
    group = dist.new_group(backend="gloo", timeout=timeout)
    try:
        dist.barrier(group=group)
    finally:
        dist.destroy_process_group(group)


def _reload_and_remove(version_dir: str | Path) -> None:
    """Reload ATOM from a complete export, hold every rank, then drop the export.

    Rank zero deletes the directory only after the barrier, so no rank removes
    files ATOM may still be reading; ATOM holds the weights on the GPU by then.
    """
    import torch.distributed as dist

    _atom_service.reload_on_rank_zero(str(version_dir))
    _wait_for_reload()
    if dist.get_rank() == 0:
        shutil.rmtree(version_dir, ignore_errors=True)


def _install_disk_update(framework: str) -> None:
    actor_module = importlib.import_module(f"{framework}.backends.megatron_utils.actor")
    actor_cls = actor_module.MegatronTrainRayActor
    if actor_cls.__dict__.get("_atomrl_weight_sync", False):
        return

    def update_weights(self) -> None:
        args = self.args
        if args.debug_train_only or args.debug_rollout_only:
            return
        if getattr(args, "update_weight_transport", None) != "disk":
            raise RuntimeError(
                "ATOM rollout reloads HF checkpoints; launch with "
                "--update-weight-transport disk --update-weight-disk-dir <dir>"
            )
        if (
            getattr(args, "update_weight_transfer_mode", None) == "disk-delta"
            or getattr(args, "update_weight_mode", None) == "delta"
        ):
            raise RuntimeError(
                "ATOM rollout reloads complete Hugging Face checkpoints and does not "
                "support disk-delta weight updates; use full disk weight updates"
            )
        if args.offload_train:
            actor_module.reload_process_groups()
        with _memory_saver_scope(actor_module, args):
            self.weight_updater.update_weights()
        # The host never deletes a version.
        _reload_and_remove(
            Path(args.update_weight_disk_dir)
            / f"weight_v{self.weight_updater.weight_version:06d}"
        )
        if args.offload_train:
            actor_module.destroy_process_groups()

    actor_cls.update_weights = update_weights
    actor_cls._atomrl_weight_sync = True
    logger.info("atomrl: %s weight updates now reload ATOM", framework)


def _install_miles_export() -> None:
    actor_module = importlib.import_module("miles.backends.megatron_utils.actor")
    from miles.ray.train_actor import WeightUpdateOutput

    actor_cls = actor_module.MegatronTrainRayActor
    if actor_cls.__dict__.get("_atomrl_weight_sync", False):
        return

    def update_weights(
        self,
        info: Any,
        debug_weight_update_id: str,
        rollout_id: int | None,
        export_dir: str | None = None,
    ) -> Any:
        import torch.distributed as dist

        self._heartbeat.bump()
        args = self.args
        if export_dir is not None:
            raise NotImplementedError(
                "miles engine-weights export is not supported with ATOM rollout; "
                "drop the engine-weights save interval"
            )
        root = os.environ.get(WEIGHT_DIR_ENV)
        if root is None and _atom_service.trainer_spans_nodes():
            raise RuntimeError(
                "ATOM replicas span several nodes; set "
                f"{WEIGHT_DIR_ENV} to storage mounted at the same path on every node"
            )
        version = getattr(self, "_atomrl_weight_version", 0) + 1
        self._atomrl_weight_version = version

        temporary_groups = args.offload_train and self._asleep
        if temporary_groups:
            actor_module.reload_process_groups()
        paths: list[str | None] = [None]
        if dist.get_rank() == 0:
            root = root or _DEFAULT_WEIGHT_DIR
            os.makedirs(root, exist_ok=True)
            paths[0] = tempfile.mkdtemp(prefix=f"weight_v{version:06d}-", dir=root)
        dist.broadcast_object_list(paths, src=0)
        path = paths[0]
        with _memory_saver_scope(actor_module, args):
            self.export_hf(rollout_id if rollout_id is not None else version, path)
        dist.barrier()
        _reload_and_remove(path)
        if temporary_groups:
            actor_module.destroy_process_groups()
        return WeightUpdateOutput(
            weight_version=None,
            failed_cell_ids=(),
            debug_weight_update_id=debug_weight_update_id,
        )

    actor_cls.update_weights = update_weights
    actor_cls._atomrl_weight_sync = True
    logger.info("atomrl: miles weight updates now reload ATOM")
