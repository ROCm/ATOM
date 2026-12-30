# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Process-independent ATOM rollout service for Megatron-based host frameworks.

slime, vime, and miles run the rollout function in a CPU-only rollout actor and
the weight export in the Megatron trainer actors, and they hand each hook its
own copy of ``args``. A detached manager object therefore cannot be shared
between hooks. Both sides instead find one named Ray actor that owns the
``ATOMReplicaManager``: trainer rank zero starts it with the trainer GPU layout,
and the rollout side looks it up by name.
"""

from __future__ import annotations

import logging
import os
from typing import Any

logger = logging.getLogger(__name__)

SERVICE_NAME = "atomrl-atom-rollout"
SERVICE_NAMESPACE = "atomrl"
ROLLOUT_ENV = "ATOMRL_PLUGIN_ROLLOUT"


def atom_rollout_enabled() -> bool:
    """True when the launcher asked the plugin to own rollout with ATOM."""
    return os.environ.get(ROLLOUT_ENV, "").lower() == "atom"


class ColocationWorkerGroup:
    """The part of a worker group ``ATOMReplicaManager.create`` reads."""

    def __init__(self, infos: list[dict[str, Any]]) -> None:
        if not infos:
            raise ValueError("ATOM colocation needs at least one trainer GPU")
        self._infos = [dict(info) for info in infos]
        self.num_workers = len(self._infos)

    def execute_all_sync(self, method: str) -> list[dict[str, Any]]:
        if method != "get_colocation_info":
            raise NotImplementedError(f"colocation group does not run {method!r}")
        return [dict(info) for info in self._infos]


class ATOMRolloutService:
    """Ray actor body that owns one ``ATOMReplicaManager``."""

    def __init__(self) -> None:
        self._manager: Any = None
        self._weight_version = 0
        self._launch: tuple[str, list[tuple[str, tuple[str, ...]]]] | None = None

    def start(
        self,
        model_path: str,
        engine_kwargs: dict[str, Any],
        colocation: list[dict[str, Any]],
        *,
        max_concurrency: int = 64,
        base_seed: int | None = None,
    ) -> int:
        launch = (
            str(model_path),
            [(str(i["node_id"]), tuple(map(str, i["gpu_ids"]))) for i in colocation],
        )
        if self._manager is not None:
            if launch != self._launch:
                raise RuntimeError(
                    f"ATOM rollout service already runs {self._launch[0]} on "
                    f"{self._launch[1]}; refusing {launch[0]} on {launch[1]}"
                )
            return self._manager.num_replicas
        from atomrl.plugin._lifecycle import create_atom_manager

        self._launch = launch
        self._manager = create_atom_manager(
            ColocationWorkerGroup(colocation),
            model_path,
            engine_kwargs,
            max_concurrency=max_concurrency,
            base_seed=base_seed,
        )
        logger.info(
            "atomrl: ATOM rollout service launched %d replicas for %s",
            self._manager.num_replicas,
            model_path,
        )
        return self._manager.num_replicas

    def started(self) -> bool:
        return self._manager is not None

    def _require(self) -> Any:
        if self._manager is None:
            raise RuntimeError("ATOM rollout service has not been started")
        return self._manager

    def servers(self) -> list[Any]:
        return list(self._require().servers)

    def max_concurrency(self) -> int:
        return int(self._require().max_concurrency)

    def weight_version(self) -> int:
        return self._weight_version

    def wake(self, tags: list[str] | None = None) -> None:
        self._require().wake_all(tags=tags)

    def sleep(self, level: int = 2) -> None:
        self._require().sleep_all(level=level)

    def reload(self, weight_dir: str) -> int:
        manager = self._require()
        manager.wake_all(tags=["weights"])
        manager.reload_weights_from_path(weight_dir)
        manager.wake_all(tags=["kv_cache"])
        self._weight_version += 1
        logger.info(
            "atomrl: ATOM weights v%d reloaded from %s",
            self._weight_version,
            weight_dir,
        )
        return self._weight_version

    def shutdown(self) -> None:
        manager, self._manager = self._manager, None
        if manager is not None:
            manager.shutdown()


def service_name() -> str:
    """Service name scoped to the Ray job that runs this training.

    The host driver creates both the trainer and the rollout actors, so they
    share its job id; another training job on the same cluster does not.
    """
    import ray

    return f"{SERVICE_NAME}-{ray.get_runtime_context().get_job_id()}"


def get_service(*, required: bool = True) -> Any:
    """Return the named service actor handle, or ``None`` when absent."""
    import ray

    name = service_name()
    try:
        return ray.get_actor(name, namespace=SERVICE_NAMESPACE)
    except ValueError:
        if required:
            raise RuntimeError(
                f"ATOM rollout service {SERVICE_NAMESPACE}/{name} is not "
                f"running; set {ROLLOUT_ENV}=atom and pass the AtomRL "
                "custom Megatron init hook"
            ) from None
        return None


class ServiceManager:
    """Manager-shaped view of the service for the rollout process.

    The rollout keeps ATOM resident between steps, as the AtomRL DAPO recipes
    do with sleep mode off, unless ``ATOMRL_PLUGIN_ATOM_SLEEP=1`` hands its
    memory back to the trainer after every rollout.
    """

    def __init__(self, service: Any) -> None:
        import ray

        self._service = service
        self.servers = ray.get(service.servers.remote())
        self.max_concurrency = ray.get(service.max_concurrency.remote())
        self._sleep_between_rollouts = os.environ.get("ATOMRL_PLUGIN_ATOM_SLEEP") == "1"

    def wake_all(self, tags: list[str] | None = None) -> None:
        if self._sleep_between_rollouts:
            import ray

            ray.get(self._service.wake.remote(tags))

    def sleep_all(self, level: int = 2) -> None:
        if self._sleep_between_rollouts:
            import ray

            ray.get(self._service.sleep.remote(level))


_service_manager: ServiceManager | None = None
_owned_service: Any = None
_trainer_node_ids: frozenset[str] = frozenset()


def trainer_spans_nodes() -> bool:
    """Whether the ATOM replicas, colocated with the trainer, span several nodes."""
    return len(_trainer_node_ids) > 1


def service_manager() -> ServiceManager:
    """Return this process's cached view of the running service."""
    global _service_manager

    if _service_manager is None:
        _service_manager = ServiceManager(get_service())
    return _service_manager


def _get_or_create_service() -> Any:
    import ray

    return (
        ray.remote(ATOMRolloutService)
        .options(
            name=service_name(),
            namespace=SERVICE_NAMESPACE,
            get_if_exists=True,
            num_cpus=0,
            max_concurrency=8,
        )
        .remote()
    )


def local_colocation_info(rank: int) -> dict[str, Any]:
    """This trainer process's node and physical GPU ids."""
    import ray

    context = ray.get_runtime_context()
    gpu_ids = [str(i) for i in context.get_accelerator_ids().get("GPU", [])]
    if not gpu_ids:
        visible = os.environ.get("HIP_VISIBLE_DEVICES") or os.environ.get(
            "CUDA_VISIBLE_DEVICES", ""
        )
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        devices = [d for d in visible.split(",") if d]
        gpu_ids = [
            devices[local_rank] if local_rank < len(devices) else str(local_rank)
        ]
    return {
        "rank": int(rank),
        "node_id": str(context.get_node_id()),
        "gpu_ids": gpu_ids,
    }


def start_from_trainer(
    model_path: str,
    engine_kwargs: dict[str, Any],
    *,
    max_concurrency: int = 64,
    base_seed: int | None = None,
) -> None:
    """Collectively start the service on every trainer rank's GPUs.

    Every rank contributes its GPU, rank zero launches ATOM, and the barrier
    keeps other ranks from allocating Megatron state while ATOM sizes its
    KV pool.
    """
    import ray
    import torch.distributed as dist

    global _owned_service, _trainer_node_ids

    rank = dist.get_rank()
    infos: list[Any] = [None] * dist.get_world_size()
    dist.all_gather_object(infos, local_colocation_info(rank))
    _trainer_node_ids = frozenset(info["node_id"] for info in infos)
    if rank == 0:
        service = _get_or_create_service()
        # Ray reclaims a non-detached actor, named or not, once its creator
        # drops the last handle; the rollout side only looks it up by name.
        _owned_service = service
        ray.get(
            service.start.remote(
                model_path,
                engine_kwargs,
                infos,
                max_concurrency=max_concurrency,
                base_seed=base_seed,
            )
        )
        if os.environ.get("ATOMRL_PLUGIN_ATOM_SLEEP") == "1":
            ray.get(service.sleep.remote())
    dist.barrier()


def reload_on_rank_zero(weight_dir: str) -> None:
    """Load a complete HF checkpoint into ATOM from distributed rank zero."""
    import ray
    import torch.distributed as dist

    if dist.is_initialized() and dist.get_rank() != 0:
        return
    ray.get(get_service().reload.remote(weight_dir))
