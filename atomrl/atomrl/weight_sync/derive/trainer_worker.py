# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""torchrun worker: one trainer rank's source map, on CPU, built by the framework's factory.

One process per trainer rank, gloo only. Each rank builds its shard with a
``TrainerModelFactory`` (``--factory module:Class``): the RL framework's own parallel
setup, model construction and HF loading, so every layout option the framework
reads is the one the plan sees. It then loads every id pass and decodes its own
tensors. ``--real`` instead loads the real checkpoint the same way and saves the
rank's tensors, for verification.

Data-parallel copies are built once. A rank builds only if it leads one of its
replica kinds (``Replicas.leaders``), or shares the factory's ``build_group`` with a
rank that does. The others write their leaders and stop; ``--all-ranks`` builds
every rank instead, to check that the copies really match.

    torchrun --nproc-per-node 4 -m atomrl.weight_sync.derive.trainer_worker \\
        --factory atomrl.weight_sync.adapters.trainers.megatron.factory:MegatronFactory \\
        --model /data/rl_data/models/Qwen3-8B-Base --out /tmp/maps \\
        --engine-config /tmp/maps/trainer_engine_config.json
"""

from __future__ import annotations

import argparse
import json
import os
import time
from collections.abc import Mapping

import torch
import torch.distributed as dist
from safetensors import safe_open

from atomrl.weight_sync import hooks
from atomrl.weight_sync.derive.source_map import CheckpointIndex, capture


class LazyIdState(Mapping):
    """Pass ``k`` of the id checkpoint, generated per tensor on first access.

    A rank's conversion only materializes what it reads (its experts, the tensors
    it slices), not the whole model.
    """

    def __init__(self, index: CheckpointIndex, k) -> None:
        self._index, self._k = index, k
        self._names = [t.name for t in index.tensors]
        self._known = set(self._names)
        self._cache: dict[str, torch.Tensor] = {}

    def __getitem__(self, name: str) -> torch.Tensor:
        if name not in self._known:
            raise KeyError(name)
        t = self._cache.get(name)
        if t is None:
            t = self._cache[name] = self._index.id_tensor(name, self._k)
        return t

    def __contains__(self, name) -> bool:
        return name in self._known

    def __iter__(self):
        return iter(self._names)

    def __len__(self) -> int:
        return len(self._names)


class LazyHfState(Mapping):
    """The real checkpoint, each tensor read from its safetensors file on first access."""

    def __init__(self, model_dir: str) -> None:
        self._file: dict[str, str] = {}
        for f in sorted(os.listdir(model_dir)):
            if f.endswith(".safetensors"):
                path = os.path.join(model_dir, f)
                with safe_open(path, "pt") as st:
                    self._file.update(dict.fromkeys(st.keys(), path))
        self._cache: dict[str, torch.Tensor] = {}

    def __getitem__(self, name: str) -> torch.Tensor:
        t = self._cache.get(name)
        if t is None:
            with safe_open(self._file[name], "pt") as st:
                t = self._cache[name] = st.get_tensor(name)
        return t

    def __contains__(self, name) -> bool:
        return name in self._file

    def __iter__(self):
        return iter(self._file)

    def __len__(self) -> int:
        return len(self._file)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument(
        "--factory", required=True, help="TrainerModelFactory, module:Class"
    )
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument(
        "--engine-config",
        required=True,
        help="JSON engine config, as the actor worker passes it to the engine",
    )
    ap.add_argument(
        "--real", action="store_true", help="save real-checkpoint params instead"
    )
    ap.add_argument(
        "--all-ranks", action="store_true", help="build data-parallel copies too"
    )
    ap.add_argument("--threads", type=int, default=16)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)

    with open(args.engine_config) as f:
        engine_config = json.load(f)
    dist.init_process_group(backend="gloo")
    rank, world = dist.get_rank(), dist.get_world_size()
    factory = hooks.resolve(args.factory)()
    factory.setup(args.model, engine_config)

    rep = factory.replicas()
    builds = torch.tensor([int(args.all_ranks or rank in rep.leaders.values())])
    if rep.build_group is not None:
        dist.all_reduce(builds, op=dist.ReduceOp.MAX, group=rep.build_group)
    coords = {
        "rank": rank,
        "world": world,
        "built": bool(builds.item()),
        "leaders": dict(rep.leaders),
        **rep.coords,
    }
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, f"trainer_rank{rank}.json"), "w") as f:
        json.dump(coords, f)

    if coords["built"]:
        model = factory.build()

        def load(hf) -> dict[str, torch.Tensor]:
            factory.load_hf(model, hf)
            # Some tensors land on the GPU even here (Megatron's router bias buffer).
            return {n: p.detach().cpu() for n, p in factory.tensors(model)}

        t0 = time.time()
        if args.real:
            params = load(LazyHfState(args.model))
            torch.save(
                {"coords": coords, "params": {n: p.clone() for n, p in params.items()}},
                os.path.join(args.out, f"real_rank{rank}.pt"),
            )
        else:
            index = CheckpointIndex.from_dir(args.model)
            log = (
                (lambda s: print(f"[rank {rank}] {s}", flush=True))
                if rank == 0
                else (lambda s: None)
            )
            maps, _ = capture(
                index, lambda k: {"loader": load(LazyIdState(index, k))}, log=log
            )
            m = maps["loader"]
            m.meta["coords"] = coords
            m.meta["replica_kind"] = {n: factory.replica_kind(n) for n in m.params}
            m.save(os.path.join(args.out, f"trainer_rank{rank}.pt"))
            print(
                f"[rank {rank}] {coords} {m.stats()} {time.time() - t0:.1f}s",
                flush=True,
            )
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
