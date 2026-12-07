# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Megatron-native trainer adapter: offline probe sides and runtime tensors."""

from __future__ import annotations

import importlib
import os
import socket
from collections.abc import Iterable, Mapping

import torch
from mori.pull.plan.types import Placement

from atomrl.weight_sync.adapters.protocols import Side
from atomrl.weight_sync.derive.source_map import (
    SourceMap,
    mori_source_tensors,
)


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


class MegatronProbeSide:
    """One trainer rank built offline for probing (CPU or CUDA)."""

    def __init__(
        self, model_dir: str, engine_config: dict, rank: int, device: str, world: int
    ) -> None:
        self.model_dir = model_dir
        self.engine_config = engine_config
        self.rank = rank
        self.device = device
        self.world = world
        self._params: dict[str, torch.Tensor] = {}
        self._model = None
        self._builder = None

    def layout_key(self) -> dict:
        return layout_key(self.engine_config, self.world, self.model_dir)

    def placement(self) -> Placement:
        return Placement(
            self.rank,
            self.rank % max(1, torch.cuda.device_count()),
            socket.gethostname(),
        )

    def load_hf(self, model_dir: str) -> None:
        from atomrl.weight_sync.adapters.trainers.megatron.bridges.core import (
            load_hf_safetensors,
        )
        from atomrl.weight_sync.adapters.trainers.megatron.build import (
            MegatronModelBuilder,
        )

        self._builder = MegatronModelBuilder(model_dir, self.engine_config)
        # Parallel groups are expected to already be initialized by the torchrun
        # worker that owns this side; build_model alone is enough here.
        self._model = self._builder.build_model()
        if not self._builder._caps.supports_hf_bridge:
            raise NotImplementedError(f"{self._builder._spec.name}: no HF bridge")
        hf = load_hf_safetensors(model_dir)
        missing = self._model.load_state_dict(
            self._builder.hf_state_for_rank(self._model, hf), strict=False
        )
        real_missing = [k for k in missing.missing_keys if "_extra_state" not in k]
        if real_missing:
            raise RuntimeError(f"rank {self.rank}: missing keys {real_missing[:6]}")
        self._params = {
            n: p.detach().cpu() for n, p in mori_source_tensors(self._model)
        }

    def load_hf_tensors(self, weights) -> None:
        """Load an id-pass iterator / mapping into this rank's shard."""
        from atomrl.weight_sync.adapters.trainers.megatron.build import (
            MegatronModelBuilder,
        )

        if self._builder is None:
            self._builder = MegatronModelBuilder(self.model_dir, self.engine_config)
            self._model = self._builder.build_model()
        missing = self._model.load_state_dict(
            self._builder.hf_state_for_rank(self._model, weights), strict=False
        )
        real_missing = [k for k in missing.missing_keys if "_extra_state" not in k]
        if real_missing:
            raise RuntimeError(f"rank {self.rank}: missing keys {real_missing[:6]}")
        self._params = {
            n: p.detach().cpu() for n, p in mori_source_tensors(self._model)
        }

    def tensors(self) -> Iterable[tuple[str, torch.Tensor]]:
        return self._params.items()


class MegatronRuntimeSide:
    """Live trainer rank: tensors come from the running Megatron module."""

    def __init__(
        self,
        model,
        engine_config: dict,
        rank: int,
        local_gpu: int,
        host: str | None = None,
        n_trainer: int = 1,
        shards: Mapping[str, tuple] | None = None,
    ) -> None:
        self._model = model
        self.engine_config = engine_config
        self._rank = rank
        self._local_gpu = local_gpu
        self._host = host or socket.gethostname()
        self._n_trainer = n_trainer
        self.shards = dict(shards or {})

    def load_hf(self, model_dir: str) -> None:
        raise RuntimeError("runtime side is already loaded")

    def tensors(self) -> Iterable[tuple[str, torch.Tensor]]:
        return mori_source_tensors(self._model)

    def layout_key(self) -> dict:
        return layout_key(self.engine_config, self._n_trainer)

    def placement(self) -> Placement:
        return Placement(self._rank, self._local_gpu, self._host)


class MegatronChunksSide(MegatronRuntimeSide):
    """Live trainer rank over its (virtual) pipeline chunks, each the bare model
    (no DDP or Float16Module wrapper): plan source names are the bare model's."""

    def __init__(self, chunks, rank: int, local_gpu: int, n_trainer: int = 1) -> None:
        chunks = list(chunks) if isinstance(chunks, (list, tuple)) else [chunks]
        super().__init__(chunks[0], {}, rank, local_gpu, n_trainer=n_trainer)
        self._tensors: dict[str, torch.Tensor] = {}
        for chunk in chunks:
            for name, tensor in mori_source_tensors(chunk):
                if name in self._tensors:
                    raise RuntimeError(
                        f"duplicate Megatron tensor name across chunks: {name}"
                    )
                self._tensors[name] = tensor

    def tensors(self) -> Iterable[tuple[str, torch.Tensor]]:
        return self._tensors.items()


class MegatronAdapter:
    """Offline builder + distinct-rank grouping for Megatron-native trainers."""

    name = "megatron"
    # Files, relative to the atomrl.weight_sync package, whose contents change the plan.
    code_paths = ("adapters/trainers/megatron",)
    # Used when the framework passes no ``TrainerModelFactory`` of its own.
    default_factory = (
        "atomrl.weight_sync.adapters.trainers.megatron.factory:MegatronFactory"
    )

    def build_side(self, layout_key: dict, rank: int, device: str) -> Side:
        model_dir = layout_key["model"]
        engine_config = layout_key.get("engine_config") or {
            k: layout_key[k]
            for k in layout_key
            if k not in ("model", "n_trainer", "engine_config")
        }
        return MegatronProbeSide(
            model_dir, engine_config, rank, device, int(layout_key.get("n_trainer", 1))
        )

    def distinct_ranks(self, layout_key: dict) -> list[list[int]]:
        """Probe via torchrun; return groups of ranks that share identical maps.

        Uses the legacy trainer_shard_maps worker, which already builds only DP
        leaders and records coords for every rank.
        """
        # The offline builder calls capture_maps() which runs torchrun itself.
        # distinct_ranks here returns one group per rank; the builder collapses
        # identical maps after capture, matching SimulatedTrainer.
        n = int(layout_key.get("n_trainer", 1))
        return [[r] for r in range(n)]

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
        from atomrl.weight_sync.derive.trainer_ranks import SimulatedTrainer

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

    # -- offline plan building (``atomrl.weight_sync.adapters.protocols.TrainerPlanner``) ----------------------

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
        from atomrl.weight_sync.derive.trainer_ranks import SimulatedTrainer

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
