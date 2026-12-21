# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Megatron-native trainer adapter: layout key and offline map capture."""

from __future__ import annotations

import importlib
import os

from atomrl.mori_pull.adapters.protocols import TrainerPlanner
from atomrl.mori_pull.derive.source_map import SourceMap


def layout_key(
    engine_config: dict, n_trainer: int, model_dir: str | None = None
) -> dict:
    """Cache key fragment for a Megatron trainer layout."""
    keys = (
        "tensor_model_parallel_size",
        "pipeline_model_parallel_size",
        "context_parallel_size",
        "expert_model_parallel_size",
        "expert_tensor_parallel_size",
        "sequence_parallel",
        "data_parallel",
        "num_experts",
        "moe_grouped_gemm",
        "seed",
    )
    out = {k: engine_config.get(k) for k in keys if k in engine_config}
    out["n_trainer"] = int(n_trainer)
    out["engine_config"] = {
        k: engine_config[k]
        for k in sorted(engine_config)
        if k in keys or k.startswith("moe_")
    }
    if model_dir:
        out["model"] = os.path.abspath(model_dir)
    return out


class MegatronAdapter(TrainerPlanner):
    """Offline map capture for Megatron-native trainers."""

    name = "megatron"
    # Files, relative to the atomrl.mori_pull package, whose contents change the plan.
    code_paths = (
        "adapters/trainers/megatron",
        # The default factory builds and loads through the engine itself.
        "../engine/training/megatron_native_engine.py",
        "../engine/training/megatron_base_engine.py",
        "../engine/training/model_registry.py",
        "../engine/training/model_specs.py",
        "../engine/training/bridges",
    )
    # Used when the framework passes no ``TrainerModelFactory`` of its own.
    default_factory = (
        "atomrl.mori_pull.adapters.trainers.megatron.model:MegatronFactory"
    )

    def capture_maps(
        self,
        model_dir: str,
        engine_config: dict,
        n_trainer: int,
        out: str,
        all_ranks: bool = False,
        factory: str | None = None,
    ) -> tuple[SourceMap, dict]:
        """Run the torchrun probe; return the catalog map and holder metadata."""
        from atomrl.mori_pull.derive.trainer_probe import SimulatedTrainer

        trainer = SimulatedTrainer(
            model_dir,
            out,
            engine_config,
            n_trainer,
            factory or self.default_factory,
            all_ranks,
        )
        smap = trainer.capture()
        meta = {
            "holders": trainer.holders(smap.params),
            "local_names": {n: trainer.local_name(n) for n in smap.params},
            "coords": trainer.coords,
            "layout": trainer.key(),
        }
        return smap, meta

    # -- offline plan building (``atomrl.mori_pull.adapters.protocols.TrainerPlanner``) ----------------------

    def layout_key(
        self, engine_config: dict, n_trainer: int, model_dir: str | None = None
    ) -> dict:
        return layout_key(engine_config, n_trainer, model_dir)

    def versions(self) -> dict:
        out = {}
        for mod, key in (
            ("megatron.core", "megatron_core"),
            ("transformer_engine", "transformer_engine"),
        ):
            try:
                out[key] = getattr(
                    importlib.import_module(mod), "__version__", "unknown"
                )
            except ImportError:
                pass
        return out

    def real_states(
        self,
        model_dir: str,
        out: str,
        engine_config: dict,
        n_trainer: int,
        all_ranks: bool = False,
        factory: str | None = None,
    ) -> dict:
        """Every trainer rank's real weights, to run a plan against."""
        from atomrl.mori_pull.derive.trainer_probe import SimulatedTrainer

        trainer = SimulatedTrainer(
            model_dir,
            out,
            engine_config,
            n_trainer,
            factory or self.default_factory,
            all_ranks,
        )
        trainer.capture()  # builds the rank layout that real_states reads
        return trainer.real_states()
