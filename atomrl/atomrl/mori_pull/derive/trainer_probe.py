# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Offline trainer probe: every trainer rank's source map, built on CPU under torchrun."""

from __future__ import annotations

import json
import os

import torch

from atomrl.mori_pull.derive.source_map import ParamMap, SourceMap
from atomrl.mori_pull.planning.launch import torchrun


class SimulatedTrainer:
    """Trainer ranks simulated by ``trainer_probe_worker`` (torchrun, gloo, CPU).

    Each rank's map comes from ``factory``, a ``TrainerModelFactory`` (``module:Class``)
    that builds and loads the rank as the framework does, under the run's engine
    config. Data-parallel copies are not built: they take their leaders' maps, each
    parameter from the leader of its replica kind (for Megatron, dense tensors from the
    data-parallel leader and routed experts from the expert data-parallel leader). The
    catalog keeps one entry per distinct (name, map) pair across ranks, held by every
    rank whose map is identical (data-parallel replicas, TP-replicated norms).
    """

    def __init__(
        self,
        model_dir: str,
        out: str,
        engine_config: dict,
        world: int,
        factory: str,
        all_ranks: bool = False,
    ) -> None:
        self.model, self.out, self.n, self.all_ranks = model_dir, out, world, all_ranks
        self.engine_config, self.factory = engine_config, factory
        self.ranks_dir = os.path.join(out, "trainer_ranks")
        os.makedirs(self.ranks_dir, exist_ok=True)
        self.config_path = os.path.join(out, "trainer_engine_config.json")
        with open(self.config_path, "w") as f:
            json.dump(engine_config, f, indent=1, sort_keys=True)
        self.local: dict[str, str] = {}
        self._holders: dict[str, list[int]] = {}
        self.coords: list[dict] = []
        self._kind: dict[str, str] = {}

    def _run(self, real: bool) -> None:
        cmd = [
            "-m",
            "atomrl.mori_pull.derive.trainer_probe_worker",
            "--factory",
            self.factory,
            "--model",
            self.model,
            "--out",
            self.ranks_dir,
            "--engine-config",
            self.config_path,
            "--threads",
            str(max(1, torch.get_num_threads() // self.n)),
        ]
        cmd += ["--real"] if real else []
        cmd += ["--all-ranks"] if self.all_ranks else []
        torchrun(self.n, cmd)

    def _source_rank(self, r: int, local_name: str) -> int:
        """The rank whose map (and real tensor) rank ``r`` shares for this parameter."""
        c = self.coords[r]
        if c["built"]:
            return r
        return c["leaders"][self._kind[local_name]]

    def load_captured(self) -> SourceMap:
        """Rehydrate holders/local/coords from existing ``trainer_rank*`` dumps."""
        self.local = {}
        self._holders = {}
        self._kind = {}
        self.coords = []
        for r in range(self.n):
            with open(os.path.join(self.ranks_dir, f"trainer_rank{r}.json")) as f:
                self.coords.append(json.load(f))
        params: dict[str, ParamMap] = {}
        seen: dict[tuple[str, str], str] = {}
        held: dict[int, list[str]] = {}
        meta: dict = {}
        for r in range(self.n):
            if not self.coords[r]["built"]:
                continue
            m = SourceMap.load(os.path.join(self.ranks_dir, f"trainer_rank{r}.pt"))
            meta = {
                k: v for k, v in m.meta.items() if k not in ("coords", "replica_kind")
            }
            self._kind.update(m.meta["replica_kind"])
            held[r] = []
            for name, p in m.params.items():
                key = (name, p.fingerprint())
                cname = seen.get(key)
                if cname is None:
                    cname = seen[key] = f"{name}@{r}"
                    params[cname] = ParamMap(
                        cname, p.shape, p.dtype, p.runs, p.raw, p.valid
                    )
                    self._holders[cname] = []
                    self.local[cname] = name
                self._holders[cname].append(r)
                held[r].append(cname)
        for r in range(self.n):
            if self.coords[r]["built"]:
                continue
            leaders = set(self.coords[r]["leaders"].values())
            for cname in {c for s in leaders for c in held[s]}:
                if self._source_rank(r, self.local[cname]) in self._holders[cname]:
                    self._holders[cname].append(r)
        for hs in self._holders.values():
            hs.sort()
        return SourceMap(params, meta)

    def capture(self) -> SourceMap:
        self._run(real=False)
        return self.load_captured()

    def holders(self, names) -> dict[str, list[int]]:
        return {n: self._holders[n] for n in names}

    def local_name(self, name: str) -> str:
        return self.local[name]

    def real_states(self) -> dict[int, dict[str, torch.Tensor]]:
        need = {
            self._source_rank(r, self.local[cname])
            for cname, hs in self._holders.items()
            for r in hs
        }
        if not all(
            os.path.isfile(os.path.join(self.ranks_dir, f"real_rank{s}.pt"))
            for s in need
        ):
            self._run(real=True)
        files: dict[int, dict[str, torch.Tensor]] = {}
        out: dict[int, dict[str, torch.Tensor]] = {r: {} for r in range(self.n)}
        for cname, hs in self._holders.items():
            for r in hs:
                s = self._source_rank(r, self.local[cname])
                if s not in files:
                    files[s] = torch.load(
                        os.path.join(self.ranks_dir, f"real_rank{s}.pt"),
                        weights_only=False,
                    )["params"]
                out[r][cname] = files[s][self.local[cname]]
        return out

    def key(self) -> dict:
        return {
            "factory": self.factory,
            "ranks": self.n,
            "engine_config": self.engine_config,
        }
