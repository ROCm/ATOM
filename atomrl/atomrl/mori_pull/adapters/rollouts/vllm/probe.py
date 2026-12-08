# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Offline vLLM probe: every rank's source map, one ``probe_worker`` process per rank.

``VllmRanks`` runs the ranks under torchrun and groups those whose loaded weights are
equal. Each rank is a ``model.CpuVllm``.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Sequence

import torch

from atomrl.mori_pull.derive.source_map import SourceMap
from atomrl.mori_pull.planning.launch import torchrun


class VllmRanks:
    """One vLLM process per rank (``probe_worker``), grouped by identical weights.

    Tensor, pipeline and expert parallel put different weights on different ranks, so
    each distinct rank gets its own map and plan. Data-parallel and context-parallel
    ranks that loaded the same bytes share one.
    """

    def __init__(
        self,
        model_dir: str,
        out: str,
        tp: int,
        pp: int,
        dp: int,
        pcp: int,
        dcp: int,
        expert_parallel: bool,
        threads: int,
        engine_args: dict | None = None,
        prepare: Sequence[str] = (),
    ) -> None:
        self.model, self.out = model_dir, out
        self.engine_args = {"dtype": "bfloat16", **(engine_args or {})}
        self.prepare = list(prepare)
        self.tp, self.pp, self.dp, self.pcp, self.dcp = tp, pp, dp, pcp, dcp
        self.expert_parallel, self.threads = expert_parallel, threads
        self.world = tp * pp * dp * pcp
        self.groups: list[dict] = []

    def _run(self, real: bool) -> None:
        cmd = [
            "-m",
            "atomrl.mori_pull.adapters.rollouts.vllm.probe_worker",
            "--model",
            self.model,
            "--out",
            os.path.join(self.out, "vllm_ranks"),
            "--tp",
            str(self.tp),
            "--pp",
            str(self.pp),
            "--dp",
            str(self.dp),
            "--pcp",
            str(self.pcp),
            "--dcp",
            str(self.dcp),
            "--engine-args",
            json.dumps(self.engine_args),
            "--prepare",
            json.dumps(self.prepare),
            "--threads",
            str(max(1, self.threads // self.world)),
        ]
        if self.expert_parallel:
            cmd.append("--ep")
        if real:
            cmd.append("--real")
        torchrun(self.world, cmd)

    def capture(self) -> list[dict]:
        self._run(real=False)
        seen: dict[str, int] = {}
        for r in range(self.world):
            m = SourceMap.load(os.path.join(self.out, "vllm_ranks", f"vllm_rank{r}.pt"))
            fp = _rank_fingerprint(m)
            gi = seen.get(fp)
            if gi is None:
                seen[fp] = gi = len(self.groups)
                self.groups.append(
                    {"ranks": [], "map": m, "classes": m.meta.get("classes", {})}
                )
            self.groups[gi]["ranks"].append(r)
        return self.groups

    def real_params(self, rank: int) -> dict:
        return torch.load(
            os.path.join(self.out, "vllm_ranks", f"real_rank{rank}.pt"),
            weights_only=False,
        )["params"]


def _rank_fingerprint(m: SourceMap) -> str:
    h = hashlib.sha1()
    for name in sorted(m.params):
        h.update(name.encode())
        h.update(m.params[name].fingerprint().encode())
    h.update(json.dumps(m.meta.get("classes", {}), sort_keys=True).encode())
    h.update(json.dumps(m.meta.get("permutations", {}), sort_keys=True).encode())
    return h.hexdigest()
