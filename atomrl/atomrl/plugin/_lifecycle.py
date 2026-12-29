# SPDX-License-Identifier: MIT
# Copyright (c) 2026 ZhangDanyang-AMD
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Shared ATOM rollout-manager lifecycle helpers for framework plugins."""

from __future__ import annotations

import logging
import os
from typing import Any

logger = logging.getLogger(__name__)

# Each host names its rollout memory fraction differently; the generic name is
# kept last for callers that build their own args.
_MEMORY_ARGS = {
    "slime": ("sglang_mem_fraction_static", "gpu_memory_utilization"),
    "miles": ("sglang_mem_fraction_static", "gpu_memory_utilization"),
    "vime": ("vllm_gpu_memory_utilization", "gpu_memory_utilization"),
}


def _shutdown_best_effort(manager: Any) -> None:
    try:
        manager.shutdown()
    except Exception as error:  # noqa: BLE001 - preserve the initiating failure
        logger.warning("atomrl: partial ATOM manager cleanup failed: %s", error)


def default_engine_kwargs(args: Any, framework: str) -> dict[str, Any]:
    """Build public ATOM engine kwargs from a host framework's arguments."""
    kwargs: dict[str, Any] = {}
    if framework == "slime":
        tp = getattr(args, "sglang_tp_size", None)
        if tp in (None, 0):
            tp = getattr(args, "tensor_model_parallel_size", 1)
        max_seqs = getattr(args, "sglang_server_concurrency", None)
        if max_seqs in (None, 0):
            if max_seqs == 0:
                logger.warning(
                    "slime sglang_server_concurrency=0 means unlimited, but ATOM "
                    "requires a finite capacity; using max_num_seqs or 256"
                )
            # SGLang uses zero for unlimited concurrency. ATOM requires a
            # finite positive capacity, so preserve its configured capacity.
            max_seqs = getattr(args, "max_num_seqs", 256)
    else:
        tp = getattr(args, "rollout_num_gpus_per_engine", None) or getattr(
            args, "tensor_model_parallel_size", 1
        )
        max_seqs = getattr(args, "max_num_seqs", 256)

    kwargs["tensor_parallel_size"] = int(os.environ.get("ATOMRL_PLUGIN_ATOM_TP", tp))
    kwargs["max_num_seqs"] = int(
        os.environ.get("ATOMRL_PLUGIN_ATOM_MAX_NUM_SEQS", max_seqs)
    )
    kwargs["enforce_eager"] = bool(getattr(args, "enforce_eager", True))
    kwargs["enable_chunked_prefill"] = bool(
        getattr(args, "enable_chunked_prefill", True)
    )

    memory = os.environ.get("ATOMRL_PLUGIN_ATOM_GPU_MEMORY_UTILIZATION")
    for name in _MEMORY_ARGS.get(framework, ()):
        if memory is None:
            memory = getattr(args, name, None)
    if memory is not None:
        kwargs["gpu_memory_utilization"] = float(memory)

    max_prompt_len = getattr(args, "rollout_max_prompt_len", None)
    max_response_len = getattr(args, "rollout_max_response_len", None)
    if max_prompt_len is not None and max_response_len is not None:
        kwargs["max_model_len"] = int(max_prompt_len) + int(max_response_len)
    return kwargs


def create_atom_manager(
    actor_wg: Any,
    model_path: str,
    engine_kwargs: dict[str, Any],
    *,
    max_concurrency: int = 64,
    base_seed: int | None = None,
) -> Any:
    """Create and launch an ``ATOMReplicaManager`` through its public API."""
    from atomrl.engine.inference.atom_ray_server import ATOMReplicaManager

    manager = ATOMReplicaManager(
        actor_wg=actor_wg,
        model_name=model_path,
        engine_kwargs=engine_kwargs,
        max_concurrency=max_concurrency,
        base_seed=base_seed,
    )
    try:
        manager.create()
    except Exception:
        _shutdown_best_effort(manager)
        raise
    return manager


def setup_args_manager(
    args: Any,
    actor_wg: Any,
    *,
    framework: str,
    engine_kwargs: dict[str, Any] | None = None,
    max_concurrency: int = 64,
) -> Any:
    """Launch ATOM and store the manager on a host framework's args object."""
    model_path = getattr(args, "hf_checkpoint", None) or getattr(args, "model_name", "")
    if not model_path:
        raise ValueError(
            "args must define 'hf_checkpoint' or 'model_name' for the ATOM model"
        )
    manager = create_atom_manager(
        actor_wg,
        model_path,
        engine_kwargs or default_engine_kwargs(args, framework),
        max_concurrency=max_concurrency,
        base_seed=getattr(args, "seed", None),
    )
    args._atomrl_atom_manager = manager
    logger.info(
        "atomrl: launched %d ATOM replicas for %s",
        manager.num_replicas,
        framework,
    )
    return manager


def teardown_args_manager(args: Any) -> None:
    """Shut down and detach a manager stored on a host args object."""
    manager = getattr(args, "_atomrl_atom_manager", None)
    if manager is None:
        return
    args._atomrl_atom_manager = None
    _shutdown_best_effort(manager)


def setup_adapter_manager(
    adapter: Any,
    actor_wg: Any,
    model_path: str,
    engine_kwargs: dict[str, Any],
    *,
    max_concurrency: int = 64,
    base_seed: int | None = None,
) -> Any:
    """Launch ATOM and inject it into a verl rollout adapter."""
    manager = create_atom_manager(
        actor_wg,
        model_path,
        engine_kwargs,
        max_concurrency=max_concurrency,
        base_seed=base_seed,
    )
    try:
        adapter.set_manager(manager)
    except Exception:
        _shutdown_best_effort(manager)
        raise
    return manager


def teardown_adapter_manager(adapter: Any) -> None:
    """Shut down and detach a verl rollout adapter's manager."""
    manager = getattr(adapter, "_manager", None)
    if manager is None:
        return
    adapter._manager = None
    _shutdown_best_effort(manager)
