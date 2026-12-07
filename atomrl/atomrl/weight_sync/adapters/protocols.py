# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The Side, Adapter and planner protocols each framework adapter implements."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import (
    Any,
    Protocol,
    runtime_checkable,
)

import torch
from mori.pull.plan.types import Placement


@runtime_checkable
class Side(Protocol):
    def load_hf(self, model_dir: str) -> None: ...
    def tensors(self) -> Iterable[tuple[str, torch.Tensor]]: ...
    def layout_key(self) -> dict: ...
    def placement(self) -> Placement: ...


@runtime_checkable
class RolloutSide(Side, Protocol):
    def post_load(self) -> None: ...
    def write_targets(self) -> Iterable[tuple[str, Any]]: ...
    def finalize(self, written: list[str]) -> None: ...

    # Only for plans that read checkpoint tensors (online quantization): the engine
    # loads each staged batch itself, between ``begin`` and ``end``.
    def begin_checkpoint_load(self) -> None: ...
    def load_checkpoint(self, weights: list) -> None: ...
    def end_checkpoint_load(self) -> None: ...


@runtime_checkable
class Adapter(Protocol):
    def build_side(self, layout_key: dict, rank: int, device: str) -> Side: ...
    def distinct_ranks(self, layout_key: dict) -> list[list[int]]: ...


class _Planner(Protocol):
    """What ``build_plan`` needs from any engine, found by name in ``atomrl.weight_sync.registry``."""

    name: str
    # Files (or directories) relative to the ``atomrl.weight_sync`` package whose contents change
    # the plan; they go into the cache key.
    code_paths: tuple

    def versions(self) -> dict:
        """Versions of the engine's own packages (in the cache key); {} if absent."""
        ...


@dataclass(frozen=True)
class Replicas:
    """Where one trainer rank's weights are also held.

    ``leaders`` maps each kind of copy (``"dense"``, ``"expert"``, ...) to the first rank
    holding this rank's copy of it. A rank that leads no kind is not built: it takes
    its leaders' maps. ``build_group`` is a process group whose ranks all build if any
    of them does (model construction communicates within it), or None. ``coords`` is
    the rank's place in the layout, kept for the report.
    """

    leaders: Mapping[str, int]
    build_group: Any = None
    coords: Mapping[str, Any] = field(default_factory=dict)


class TrainerModelFactory(Protocol):
    """How an RL framework builds one trainer rank, for the offline probe.

    the torchrun probe worker (``atomrl.weight_sync.derive.trainer_worker``) instantiates the factory
    with no arguments on every rank, after joining a gloo process group, with one GPU
    visible and the weights on CPU. The framework implements it with its own model
    construction and HF loading, so the probe maps the layout the job trains.
    """

    def setup(self, model_dir: str, engine_config: dict) -> None:
        """The engine's parallel groups and RNG, from ``engine_config``."""
        ...

    def replicas(self) -> Replicas: ...

    def build(self) -> Any:
        """This rank's model on CPU, before weights."""
        ...

    def load_hf(self, model: Any, hf: Mapping[str, torch.Tensor]) -> None:
        """Load a full HF state into ``model`` as the engine does. ``hf`` is lazy: read
        only the tensors this rank needs. Raise if a parameter was not loaded."""
        ...

    def tensors(self, model: Any) -> Iterable[tuple[str, torch.Tensor]]:
        """The tensors the runtime reads, by the names its ``Side`` uses."""
        ...

    def replica_kind(self, name: str) -> str:
        """The ``Replicas.leaders`` key whose copies hold parameter ``name``."""
        ...


class TrainerPlanner(_Planner, Protocol):
    def layout_key(
        self, engine_config: dict, n_trainer: int, model_dir: str | None = None
    ) -> dict: ...

    # ``factory``: a framework's ``"module:Class"`` ``TrainerModelFactory``, or None for
    # the adapter's own.
    def capture_maps(
        self,
        model_dir: str,
        engine_config: dict,
        n_trainer: int,
        out: str,
        all_ranks: bool = False,
        factory: str | None = None,
    ) -> tuple: ...  # (SourceMap, {"holders", "local_names", "layout", ...})

    def real_states(
        self,
        model_dir: str,
        out: str,
        engine_config: dict,
        n_trainer: int,
        all_ranks: bool = False,
        factory: str | None = None,
    ) -> dict: ...  # {trainer rank: {parameter name: real tensor}}


class RolloutPlanner(_Planner, Protocol):
    def validate(self, engine_kwargs: dict, model_dir: str) -> None:
        """Raise NotImplementedError for settings the plan cannot serve."""
        ...

    def layout_key(self, engine_kwargs: dict, model_dir: str | None = None) -> dict: ...

    def world_size(self, layout: dict) -> int:
        """Ranks of one rollout instance."""
        ...

    def online_quantization(self, engine_kwargs: dict) -> str | None:
        """Quantization applied as checkpoint tensors load, or None."""
        ...

    # ``prepare``: the framework's engine hooks (``atomrl.weight_sync.hooks``). Run them with
    # ``hooks.apply`` in every process that builds the engine, before building it.
    def capture_maps(
        self,
        model_dir: str,
        engine_kwargs: dict,
        out: str,
        threads: int = 32,
        prepare: Sequence[str] = (),
    ) -> list: ...  # [{"ranks", "map", "classes"}], one per distinct-weight group

    def verify_reference(
        self,
        layout: dict,
        model_dir: str,
        out: str,
        threads: int = 32,
        prepare: Sequence[str] = (),
    ) -> tuple: ...  # (ranks_or_None, single_rank_params_or_None)
