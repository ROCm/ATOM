# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Trainer adapter for any framework that brings a ``TrainerModelFactory``.

``build_plan(trainer=("factory", engine_config), trainer_factory="module:Class")``:
the probe builds every rank with the framework's factory, whatever its engine
(Megatron, FSDP2, ...). The cache key holds the whole engine config, since this
adapter can't tell which keys change the layout, and the factory's identity.
"""

from __future__ import annotations

import os

from atomrl.mori_pull.adapters.protocols import TrainerPlanner
from atomrl.mori_pull.derive.source_map import SourceMap


def _require(factory: str | None) -> str:
    if not factory:
        raise ValueError(
            "trainer 'factory' needs trainer_factory='module:Class', a "
            "atomrl.mori_pull.adapters.protocols.TrainerModelFactory"
        )
    return factory


class FactoryTrainerAdapter(TrainerPlanner):
    name = "factory"
    # The worker and SimulatedTrainer are in the builder's own sources.
    code_paths = ()

    def versions(self) -> dict:
        return {}

    def layout_key(
        self, engine_config: dict, n_trainer: int, model_dir: str | None = None
    ) -> dict:
        out = {"n_trainer": int(n_trainer), "engine_config": engine_config}
        if model_dir:
            out["model"] = os.path.abspath(model_dir)
        return out

    def _trainer(self, model_dir, out, engine_config, n_trainer, all_ranks, factory):
        from atomrl.mori_pull.derive.trainer_probe import SimulatedTrainer

        return SimulatedTrainer(
            model_dir, out, engine_config, n_trainer, _require(factory), all_ranks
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
        trainer = self._trainer(
            model_dir, out, engine_config, n_trainer, all_ranks, factory
        )
        smap = trainer.capture()
        meta = {
            "holders": trainer.holders(smap.params),
            "local_names": {n: trainer.local_name(n) for n in smap.params},
            "coords": trainer.coords,
            "layout": trainer.key(),
        }
        return smap, meta

    def real_states(
        self,
        model_dir: str,
        out: str,
        engine_config: dict,
        n_trainer: int,
        all_ranks: bool = False,
        factory: str | None = None,
    ) -> dict:
        trainer = self._trainer(
            model_dir, out, engine_config, n_trainer, all_ranks, factory
        )
        trainer.capture()
        return trainer.real_states()
