# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""WeightSource and WeightSink: the trainer and rollout handles over ``mori.pull``."""

from __future__ import annotations

import time
from collections.abc import Mapping

from mori.pull.plan.types import SyncStats

from atomrl.mori_pull.adapters.protocols import RolloutSide, Side


class WeightSource:
    """Trainer-side publish handle. Wraps ``MoriWeightSource`` without changing it."""

    def __init__(
        self,
        side: Side,
        plan,
        src_rank: int,
        transport: str = "mori",
        shards: Mapping[str, tuple] | None = None,
        **kwargs,
    ) -> None:
        if transport != "mori":
            raise NotImplementedError(f"transport {transport!r} not implemented")
        from mori.pull.exec.weight_transfer import MoriWeightSource

        params = dict(side.tensors())
        self._side = side
        self._src = MoriWeightSource(plan, src_rank, params, shards=shards, **kwargs)
        self._version = -1

    def export(self):
        """Picklable descriptors for every sink."""
        return self._src.export()

    def publish(self, version: int) -> None:
        """Mark ``version`` live. The trainer must not step again until every sink
        has returned from ``sync(version)``."""
        self._version = int(version)
        # MoriWeightSource has no explicit publish: readers gate on the framework.
        # Kept for the package contract.

    @property
    def version(self) -> int:
        return self._version

    @property
    def raw(self):
        return self._src


class WeightSink:
    """Rollout-side pull handle. Resolves the plan, registers, syncs."""

    def __init__(
        self,
        side: RolloutSide,
        sources: list,
        plan=None,
        plan_path: str | None = None,
        transport: str = "mori",
        node: bool = False,
        verify: bool = False,
        **kwargs,
    ) -> None:
        if transport != "mori":
            raise NotImplementedError(f"transport {transport!r} not implemented")
        self._side = side
        self._sources = sources
        self._plan = plan
        self._plan_path = plan_path
        self._node = node
        self._verify = verify
        self._kwargs = kwargs
        self._reader = None
        self._version = -1

    def prepare(
        self,
        *,
        cache_dir: str | None = None,
        trainer_key: dict | None = None,
        rollout_key: dict | None = None,
        model_dir: str | None = None,
        n_trainer: int | None = None,
        n_vllm: int = 1,
        build_on_miss: bool = False,
    ) -> None:
        """Load or build the plan and construct the reader. Checking the plan against
        the live weights is ``Session.init(check=True)``; this does not transfer."""
        if self._plan is None:
            if self._plan_path:
                from mori.pull.plan.plan import Plan

                self._plan = Plan.load(self._plan_path)
            elif (
                build_on_miss
                and cache_dir
                and trainer_key
                and rollout_key
                and model_dir
            ):
                from atomrl.mori_pull.planning.builder import build_plan

                result = build_plan(
                    model_dir=model_dir,
                    trainer=("megatron", trainer_key.get("engine_config", trainer_key)),
                    rollout=("vllm", rollout_key),
                    n_trainer=int(n_trainer or trainer_key.get("n_trainer", 1)),
                    n_vllm=n_vllm,
                    cache_dir=cache_dir,
                )
                from mori.pull.plan.plan import Plan

                self._plan = Plan.load(result["plan"])
                self._plan_path = result["plan"]
            else:
                raise ValueError(
                    "prepare() needs plan, plan_path, or build_on_miss knobs"
                )

        if self._plan.meta.get("staged_checkpoint") and not self._node:
            raise NotImplementedError(
                "a plan into checkpoint tensors (online fp8_per_block) needs the "
                "cross-node reader; the same-node (xgmi) reader writes into live "
                "parameters and has no checkpoint loader. Put the rollout on a node "
                "other than the trainer's, or serve BF16 weights"
            )
        params = dict(self._side.write_targets())
        place = self._side.placement()
        if self._node:
            from mori.pull.exec.node_reader import MoriNodeReader

            self._reader = MoriNodeReader(
                self._plan, place.global_rank, params, self._sources, **self._kwargs
            )
        else:
            from mori.pull.exec.weight_transfer import MoriWeightReader

            self._reader = MoriWeightReader(
                self._plan, place.global_rank, params, self._sources, **self._kwargs
            )

    def sync(self, version: int, verify: bool | None = None) -> SyncStats:
        """Pull one version. ``verify`` defaults to the constructor's setting."""
        if self._reader is None:
            raise RuntimeError("call prepare() before sync()")
        verify = self._verify if verify is None else bool(verify)
        t0 = time.perf_counter()
        if self._plan.meta.get("staged_checkpoint"):
            out = self._sync_checkpoint(verify)
        else:
            out = self._reader.sync()
        written = [n for n, _ in self._side.write_targets()]
        self._side.finalize(written)
        self._version = int(version)
        extra = dict(out or {})
        return SyncStats(
            version=self._version,
            transfer_s=time.perf_counter() - t0,
            bytes=int(extra.get("bytes", 0) or 0),
            extra=extra,
        )

    def _sync_checkpoint(self, verify: bool):
        """A plan that reads checkpoint tensors: the engine loads each staged batch itself.

        The side brackets the batches (``begin_checkpoint_load`` before the first,
        ``end_checkpoint_load`` after the last, also when a batch fails) and
        ``load_checkpoint`` takes one batch of ``(name, tensor)``."""
        side = self._side
        side.begin_checkpoint_load()
        failed = None
        try:
            return self._reader.sync(side.load_checkpoint, verify=verify)
        except BaseException as e:
            failed = e
            raise
        finally:
            try:
                side.end_checkpoint_load()
            except BaseException:
                if failed is None:
                    raise

    def invalidate(self) -> None:
        """Re-register after the engine moved its weights."""
        self._reader = None
        self.prepare()

    @property
    def plan(self):
        return self._plan

    @property
    def raw(self):
        return self._reader
