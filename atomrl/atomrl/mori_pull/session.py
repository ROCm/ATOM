# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Controller-side weight sync orchestration, the same for every framework.

The framework implements a :class:`Dispatcher` over its own RPC and keeps only the
lifecycle around a sync (pause generation, resume, clear caches, version):

    session = Session(dispatcher, plan_path=resolve_plan(...))
    await session.init(check=True)       # register every rank, startup check
    metrics = await session.sync(version)

The ordering rule still holds: the trainer must not step its optimizer again until
``sync`` has returned.
"""

from __future__ import annotations

import os
import time
from typing import Any, Protocol
from uuid import uuid4


class Dispatcher(Protocol):
    """Calls the per-rank entry points through the framework's RPC.

    ``trainers(fn, **kw)``: ``atomrl.mori_pull.runtime.trainer_call(fn, kw, ...)`` on every
    trainer rank, results in rank order. ``rollouts(fn, per_replica)``: the rollout
    forwarding call on every rank of every replica, replica ``i`` getting
    ``per_replica[i]``; one result per replica, a list in rank order when the replica
    has several ranks. For ``init_sink`` the forwarding call merges
    ``per_replica[i]["ranks"][j]`` into rank ``j``'s kwargs (``rollout_call``).
    """

    async def trainers(self, fn: str, **kw) -> list: ...
    async def rollouts(self, fn: str, per_replica: list[dict]) -> list: ...


class WeightSyncCheckError(RuntimeError):
    pass


def resolve_plan(
    *,
    plan: str = "auto",
    plan_cache_dir: str = "~/.cache/atomrl/mori_pull/plans",
    model_dir: str | None = None,
    trainer: tuple[str, dict] | None = None,
    rollout: tuple[str, dict] | None = None,
    n_trainer: int = 1,
    n_vllm: int = 1,
    device: str = "auto",
    rollout_prepare: tuple[str, ...] = (),
    trainer_factory: str | None = None,
) -> str:
    """A plan path: ``plan`` itself, or built (or loaded from the cache) for the layouts.
    ``rollout_prepare``: the framework's rollout-engine hooks (``atomrl.mori_pull.hooks``).
    ``trainer_factory``: the framework's ``TrainerModelFactory`` as ``"module:Class"``.
    """
    if plan and plan != "auto":
        if not os.path.isfile(plan):
            raise FileNotFoundError(f"weight sync plan not found: {plan}")
        return plan
    if not (model_dir and trainer and rollout):
        raise ValueError(
            "weight sync plan=auto needs model_dir, trainer and rollout layouts"
        )
    from atomrl.mori_pull.planning.builder import build_plan

    result = build_plan(
        model_dir=model_dir,
        trainer=trainer,
        rollout=rollout,
        n_trainer=int(n_trainer),
        n_vllm=int(n_vllm),
        cache_dir=os.path.expanduser(plan_cache_dir),
        device=device,
        rollout_prepare=rollout_prepare,
        trainer_factory=trainer_factory,
    )
    return str(result["plan"])


def assign(
    trainer_hosts: list[str],
    replica_hosts: list[list[str]],
    job: str,
    replica_ips: list[list[str]] | None = None,
) -> list[dict]:
    """Per replica: transport, the cross-node node groups, and per rank of the
    replica (``ranks[i]``) its address and node group.

    ``replica_hosts[r][i]`` is the machine of rank ``i`` of replica ``r``;
    ``replica_ips`` (default: the hosts) the addresses RDMA ranks publish. A replica
    pulls over XGMI only when all its ranks and every trainer rank are on one
    machine; otherwise over RDMA, each rank sharing staging with the other RDMA
    ranks of its machine, whichever replica they belong to, and reading the trainer
    ranks on that machine (``local_trainers``; ``groups_local`` per group) over XGMI.
    The XGMI replicas' ranks form one relay group (``XgmiRelay``).
    """
    trainers = set(trainer_hosts)
    ips = replica_ips or replica_hosts
    if len({len(h) for h in replica_hosts}) > 1:
        raise ValueError("weight sync needs equal-size rollout replicas")
    size = len(replica_hosts[0]) if replica_hosts else 0
    cross = [len(trainers) != 1 or set(h) != trainers for h in replica_hosts]
    local = [r * size + i for r, c in enumerate(cross) if not c for i in range(size)]
    by_node: dict[str, list[int]] = {}
    for r, (c, hs) in enumerate(zip(cross, replica_hosts)):
        if c:
            for i, h in enumerate(hs):
                by_node.setdefault(h, []).append(r * size + i)
    groups = list(by_node.values())
    node_of = {h: i for i, h in enumerate(by_node)}
    groups_local = [
        [t for t, th in enumerate(trainer_hosts) if th == h] for h in by_node
    ]
    out = []
    for c, hs, ip in zip(cross, replica_hosts, ips):
        ranks = []
        for h, a in zip(hs, ip):
            n = node_of[h] if c else None
            ranks.append(
                {
                    "host": a,
                    "node_group": groups[n] if n is not None else None,
                    "node_key": f"{job}-{n}" if n is not None else None,
                    "local_trainers": groups_local[n] if n is not None else None,
                }
            )
        out.append(
            {
                "transport": "rdma" if c else "xgmi",
                "groups": groups,
                "groups_local": groups_local,
                "ranks": ranks,
                "relay_group": None if c else local,
                "relay_key": None if c else f"{job}-relay",
            }
        )
    return out


def _flat(per_replica: list) -> list:
    return [x for r in per_replica for x in (r if isinstance(r, list) else [r])]


def _by_dst_rank(per_replica: list) -> list[dict]:
    rows = sorted(_flat(per_replica), key=lambda x: int(x["dst_rank"]))
    ranks = [int(x["dst_rank"]) for x in rows]
    if ranks != list(range(len(rows))):
        raise RuntimeError(f"weight sync sinks reported rollout ranks {ranks}")
    return rows


class Session:
    """Registers every trainer and rollout rank and runs syncs."""

    def __init__(
        self,
        dispatcher: Dispatcher,
        n_replicas: int,
        *,
        plan_path: str,
        window: int | None = None,
        num_streams: int = 64,
        strided: bool = True,
    ) -> None:
        self.dispatcher = dispatcher
        self.n_replicas = int(n_replicas)
        self.plan_path = plan_path
        self.window, self.num_streams, self.strided = (
            None if window is None else int(window),
            int(num_streams),
            bool(strided),
        )
        self.plan = None
        self.ready = False
        self.info: dict[str, Any] = {}

    async def init(self, check: bool = True) -> dict:
        """Register every rank; with ``check``, verify the plan against both sides'
        current weights and run one verified sync."""
        from mori.pull.plan.exports import with_shards
        from mori.pull.plan.plan import Plan

        t0 = time.perf_counter()
        trainer_nodes = await self.dispatcher.trainers("node")
        nodes = [
            n if isinstance(n, list) else [n]
            for n in await self.dispatcher.rollouts("node", [{}] * self.n_replicas)
        ]
        sizes = {len(n) for n in nodes}
        if len(sizes) != 1:
            raise RuntimeError(
                f"weight sync needs equal-size rollout replicas, got sizes {sizes}"
            )
        size = sizes.pop()
        n_src, n_dst = len(trainer_nodes), size * self.n_replicas
        topo = assign(
            [n["name"] for n in trainer_nodes],
            [[x["name"] for x in n] for n in nodes],
            uuid4().hex[:12],
            replica_ips=[[x["ip"] for x in n] for n in nodes],
        )
        plan = Plan.load(self.plan_path)
        same_node = [i for i, t in enumerate(topo) if t["transport"] == "xgmi"]
        if plan.meta.get("staged_checkpoint") and same_node:
            raise NotImplementedError(
                f"rollout replicas {same_node} share a node with the trainer, and a plan "
                "into checkpoint tensors (online fp8_per_block) has no same-node (xgmi) "
                "reader. Put the rollout on other nodes, or serve BF16 weights"
            )

        exports = await self.dispatcher.trainers(
            "init_source",
            plan_path=self.plan_path,
            n_dst=n_dst,
            num_streams=self.num_streams,
            rdma=any(t["transport"] == "rdma" for t in topo),
        )
        common = {
            "plan_path": self.plan_path,
            "sources": exports,
            "n_src": n_src,
            "n_dst": n_dst,
            "window": self.window,
            "num_streams": self.num_streams,
            "strided": self.strided,
            "hash_before": check,
        }
        sinks = _by_dst_rank(
            await self.dispatcher.rollouts(
                "init_sink", [dict(common, replica=i, **t) for i, t in enumerate(topo)]
            )
        )
        self.plan = with_shards(plan, exports)
        self.ready = True
        self.info = {
            "ready_s": time.perf_counter() - t0,
            "n_src": n_src,
            "n_dst": n_dst,
            "transports": sorted({t["transport"] for t in topo}),
            "strided": (
                all(
                    s.get("strided", False)
                    for s in sinks
                    if s.get("transport") == "xgmi"
                )
                if sinks
                else False
            ),
        }
        if not check:
            return self.info
        # Both sides still hold the initial checkpoint: the rollout's own load must
        # already match the trainer bytes the plan points at.
        src = await self.dispatcher.trainers("prepare_source", verify=True)
        # Online-quantization sinks have no pre-sync hashes; the verified sync below
        # compares the checkpoint tensors they stage.
        bad = self._compare(sinks, src) if all("hashes" in s for s in sinks) else []
        if bad:
            raise WeightSyncCheckError(
                f"weight sync startup check: plan does not map trainer weights onto the "
                f"rollout's load ({len(bad)} reads differ): {bad[:6]}"
            )
        stats = await self.sync(0, verify=True, src=src)
        self.info["check_s"] = stats["transfer_s"]
        return self.info

    async def sync(self, version: int, verify: bool = False, src=None) -> dict:
        """Pull ``version`` into every rollout rank. Returns ``sync_s`` (wall),
        ``transfer_s`` (slowest rank's pull) and the per-rank ``rows``."""
        if not self.ready:
            raise RuntimeError("call Session.init() before sync()")
        t0 = time.perf_counter()
        prepared = await self.dispatcher.trainers("prepare_source", verify=verify)
        src = src if src is not None else prepared
        rows = _by_dst_rank(
            await self.dispatcher.rollouts(
                "receive",
                [{"version": int(version), "verify": bool(verify)}] * self.n_replicas,
            )
        )
        if verify:
            bad = self._compare(rows, src)
            if bad:
                raise WeightSyncCheckError(f"weight sync sync verify failed: {bad[:5]}")
        return {
            "sync_s": time.perf_counter() - t0,
            "transfer_s": (
                max(float(r.get("seconds", 0.0)) for r in rows) if rows else 0.0
            ),
            "rows": rows,
        }

    def _compare(self, rows: list[dict], src: list) -> list[str]:
        import torch
        from mori.pull.exec.weight_transfer import compare_hashes

        return [
            f"rollout rank {d}: {b}"
            for d, r in enumerate(rows)
            for b in compare_hashes(self.plan, d, torch.tensor(r["hashes"]), src)
        ]
