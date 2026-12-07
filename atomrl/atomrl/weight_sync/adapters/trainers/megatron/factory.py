# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The default ``TrainerModelFactory`` for Megatron, over ``MegatronModelBuilder``.

Used when the framework passes no factory. ``MegatronModelBuilder`` is a copy of
Lumen-RL's model construction, so a framework that builds its model differently
(verl's Megatron-Bridge) should pass a factory over its own code instead.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

import torch

from atomrl.weight_sync.adapters.protocols import Replicas
from atomrl.weight_sync.derive.source_map import mori_source_tensors


def check_loaded(missing_keys, rank: int) -> None:
    """Raise if ``load_state_dict(strict=False)`` left a parameter unloaded."""
    real_missing = [k for k in missing_keys if "_extra_state" not in k]
    if real_missing:
        raise RuntimeError(f"rank {rank}: missing keys {real_missing[:6]}")


def megatron_replicas() -> Replicas:
    """Replica leaders of this rank under Megatron's parallel state: dense tensors are
    copied across the data-parallel group (context parallel included), routed experts
    across the expert data-parallel group. Model construction can communicate within
    the pipeline group, so its ranks build together."""
    import torch.distributed as dist
    from megatron.core import parallel_state as mpu

    def first(group) -> int:
        return min(dist.get_process_group_ranks(group))

    return Replicas(
        leaders={
            "dense": first(mpu.get_data_parallel_group(with_context_parallel=True)),
            "expert": first(mpu.get_expert_data_parallel_group()),
        },
        build_group=mpu.get_pipeline_model_parallel_group(),
        coords={
            "tp_rank": mpu.get_tensor_model_parallel_rank(),
            "pp_rank": mpu.get_pipeline_model_parallel_rank(),
            "ep_rank": mpu.get_expert_model_parallel_rank(),
            "dp_rank": mpu.get_data_parallel_rank(),
        },
    )


def megatron_replica_kind(name: str) -> str:
    from atomrl.weight_sync.adapters.trainers.megatron.bridges.core import (
        expert_local_index,
    )

    return "expert" if expert_local_index(name) else "dense"


class MegatronFactory:
    def setup(self, model_dir: str, engine_config: dict) -> None:
        from atomrl.weight_sync.adapters.trainers.megatron.build import (
            MegatronModelBuilder,
        )

        self._builder = MegatronModelBuilder(model_dir, engine_config)
        # The default backend is already gloo. This flag only controls Megatron's extra
        # Gloo-only groups (data-parallel, expert data-parallel...), which the
        # distributed optimizer uses; the probe has no optimizer, so don't create them.
        self._builder.init_parallel(create_gloo_process_groups=False)

    def replicas(self) -> Replicas:
        return megatron_replicas()

    def build(self) -> Any:
        return self._builder.build_model()

    def load_hf(self, model: Any, hf: Mapping[str, torch.Tensor]) -> None:
        import torch.distributed as dist

        missing = model.load_state_dict(
            self._builder.hf_state_for_rank(model, hf), strict=False
        )
        check_loaded(missing.missing_keys, dist.get_rank())

    def tensors(self, model: Any) -> Iterable[tuple[str, torch.Tensor]]:
        return mori_source_tensors(model)

    def replica_kind(self, name: str) -> str:
        return megatron_replica_kind(name)
