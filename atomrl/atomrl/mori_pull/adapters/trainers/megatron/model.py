# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The default ``TrainerModelFactory`` for Megatron: atomrl's own ``MegatronNativeEngine``.

The probe runs the engine's parallel setup, model construction and HF sharding, on
CPU and without the optimizer, so the maps describe exactly the trainer the job
runs. A framework that builds its model differently (verl's Megatron-Bridge)
passes a factory over its own code instead.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

import torch

from atomrl.mori_pull.adapters.protocols import Replicas, TrainerModelFactory
from atomrl.mori_pull.derive.source_map import mori_source_tensors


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
    from atomrl.engine.training.bridges.core import (
        expert_local_index,
    )

    return "expert" if expert_local_index(name) else "dense"


class MegatronFactory(TrainerModelFactory):
    def setup(self, model_dir: str, engine_config: dict) -> None:
        from atomrl.engine.training.megatron_native_engine import (
            MegatronNativeEngine,
        )

        # Only the engine's parallel setup, build_model and hf_state_for_rank run;
        # initialize() (GPU load, optimizer) never does.
        self._engine = MegatronNativeEngine({}, engine_config, {}, model_name=model_dir)
        # The default backend is already gloo. This flag only controls Megatron's extra
        # Gloo-only groups (data-parallel, expert data-parallel...), which the
        # distributed optimizer uses; the probe has no optimizer, so don't create them.
        self._engine._init_parallel(create_gloo_process_groups=False)

    def replicas(self) -> Replicas:
        return megatron_replicas()

    def build(self) -> Any:
        eng = self._engine
        model = eng.build_model()
        # ``initialize()`` does this after ``build_model``; without it the probe maps
        # contiguous expert slots while the live trainer holds the permuted ones.
        eng._expert_placement, _ = eng._moe_expert_placement(
            eng.engine_config, eng._tfcfg, eng._ep
        )
        return model

    def load_hf(self, model: Any, hf: Mapping[str, torch.Tensor]) -> None:
        import torch.distributed as dist

        missing = model.load_state_dict(
            self._engine.hf_state_for_rank(model, hf), strict=False
        )
        check_loaded(missing.missing_keys, dist.get_rank())

    def tensors(self, model: Any) -> Iterable[tuple[str, torch.Tensor]]:
        return mori_source_tensors(model)

    def replica_kind(self, name: str) -> str:
        return megatron_replica_kind(name)
