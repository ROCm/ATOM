# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Per-rank weight sync entry points, the same for every framework.

A framework exposes one forwarding call per rank (a trainer actor method, a vLLM
``collective_rpc`` target) that builds the rank's ``Side`` and calls these;
:class:`atomrl.mori_pull.session.Session` drives them from the controller. Each process
holds at most one source and one sink.
"""

from __future__ import annotations

import logging
import time
import uuid
from collections.abc import Callable
from typing import Any

import torch

logger = logging.getLogger(__name__)

_source = None
_sink = None


def node_ip() -> str:
    """This process's node address, as the framework's Ray cluster sees it."""
    try:
        import ray

        if ray.is_initialized():
            return ray.util.get_node_ip_address()
        # Not a Ray worker (e.g. a vLLM worker process): Ray's own detection, the
        # address of the default route, which the hostname need not resolve to.
        from ray._private.services import get_node_ip_address

        return get_node_ip_address()
    except ImportError:
        pass
    import socket

    return socket.gethostbyname(socket.gethostname())


def node() -> dict:
    """Which machine this process is on (``name``) and its address (``ip``)."""
    import socket

    return {"name": socket.gethostname(), "ip": node_ip()}


def gather_shards(shards: dict, rank: int, world: int) -> dict[int, dict]:
    """Every trainer rank's ``shards``: a collective over the default process group
    when it spans the trainers, so every trainer rank must call it."""
    import torch.distributed as dist

    mine = {str(n): (list(g), int(lo), int(hi)) for n, (g, lo, hi) in shards.items()}
    if dist.is_available() and dist.is_initialized() and dist.get_world_size() == world:
        every: list = [None] * world
        dist.all_gather_object(every, mine)
        return {r: dict(s or {}) for r, s in enumerate(every)}
    if mine:
        raise RuntimeError(
            f"trainer rank {rank} shards its parameters but no process group spans the "
            f"{world} trainer ranks to share the byte ranges"
        )
    return {r: {} for r in range(world)}


def init_source(
    side,
    *,
    rank: int,
    world: int,
    plan_path: str,
    n_dst: int,
    num_streams: int = 64,
    rdma: bool = False,
) -> Any:
    """Register this trainer rank's tensors; returns its picklable export.

    A ``side`` with ``shards`` (FSDP: byte ranges kept per data-parallel rank) gets
    the plan rewritten with every rank's ranges; all trainer ranks call this together.
    """
    global _source
    from mori.pull.plan.plan import load_plan, shard_sources

    from atomrl.mori_pull.api import WeightSource

    plan = load_plan(plan_path, n_src=int(world), n_dst=int(n_dst))
    reads = plan.rows.shape[0]
    shards = dict(getattr(side, "shards", None) or {})
    plan = shard_sources(plan, gather_shards(shards, int(rank), int(world)))
    torch.cuda.synchronize()
    host = node_ip() if rdma else None
    _source = WeightSource(
        side,
        plan,
        int(rank),
        num_streams=int(num_streams),
        rdma_host=host,
        shards=shards,
    )
    raw = _source.raw
    logger.info(
        "weight sync source on trainer rank %d: %d plan sources in %d registrations%s; "
        "%d parameters sharded over data-parallel ranks (%d plan reads -> %d)",
        rank,
        len(raw.params),
        len(raw.memories),
        ", RDMA too" if rdma else "",
        len(shards),
        reads,
        plan.rows.shape[0],
    )
    return _source.export().to_wire()


def prepare_source(verify: bool = False):
    """Before every sync; with ``verify`` returns this rank's read hashes."""
    if _source is None:
        raise RuntimeError("weight sync source is not initialized")
    raw = _source.raw
    raw.prepare()
    return raw.hashes() if verify else None


def init_sink(
    side,
    *,
    dst_rank: int,
    engine_ranks: list[int],
    exchange: Callable[[Any], list],
    plan_path: str,
    sources: list,
    n_src: int,
    n_dst: int,
    window: int | None = None,
    num_streams: int = 64,
    strided: bool = True,
    hash_before: bool = False,
    transport: str = "xgmi",
    host: str | None = None,
    groups: list | None = None,
    node_group: list | None = None,
    node_key: str | None = None,
    local_trainers: list | None = None,
    groups_local: list | None = None,
    relay_group: list | None = None,
    relay_key: str | None = None,
) -> dict:
    """Register this rollout rank's targets as a sink.

    ``engine_ranks``: plan rollout ranks of this rank's engine; ``exchange``: an
    all-gather over them. Cross-node (``transport="rdma"``) ranks of one machine
    share staging through ``node_group``, keyed by ``node_key``: the RDMA ranks on
    that machine, which may span several engines or be part of one, reading the
    trainer ranks there (``local_trainers``) over XGMI; XGMI ranks relay for each
    other through ``relay_group``, keyed by ``relay_key``.
    """
    global _sink
    from mori.pull.plan.exports import with_shards
    from mori.pull.plan.plan import load_plan

    from atomrl.mori_pull.api import WeightSink

    plan = with_shards(
        load_plan(plan_path, n_src=int(n_src), n_dst=int(n_dst)), sources
    )
    rdma = str(transport) == "rdma"
    kwargs: dict[str, Any] = {"num_streams": int(num_streams)}
    if rdma:
        from mori.pull.exec.node_reader import NodeExchange

        if not host:
            raise ValueError("cross-node weight sync needs this node's address")
        node = [int(d) for d in (node_group or engine_ranks)]
        if node != list(engine_ranks):
            node_ex = NodeExchange(str(node_key), len(node), node.index(int(dst_rank)))
            key = str(node_key)
        else:
            node_ex = exchange
            key = exchange(uuid.uuid4().hex)[0]
        kwargs.update(
            group=node,
            host=str(host),
            exchange=node_ex,
            signal_key=key,
            groups=groups,
            rails={},
            local_trainers=list(local_trainers or ()),
            groups_local=groups_local,
            xgmi_window=window,
        )
    else:
        kwargs.update(window=window, strided=bool(strided))
        group = [int(d) for d in (relay_group or ())]
        if len(group) > 1 and relay_key:
            if group == list(engine_ranks):
                relay_ex = exchange
            else:
                from mori.pull.exec.node_reader import NodeExchange

                relay_ex = NodeExchange(
                    f"{relay_key}", len(group), group.index(int(dst_rank))
                )
            kwargs["relay"] = {
                "group": group,
                "exchange": relay_ex,
                "key": str(relay_key),
            }

    sink = WeightSink(
        side,
        list(sources),
        plan=plan,
        node=rdma,
        startup_check=False,
        verify=False,
        **kwargs,
    )
    sink.prepare()
    _sink = sink
    r = sink.raw
    out: dict[str, Any] = {
        "dst_rank": int(dst_rank),
        "bytes": float(getattr(r, "bytes", 0) or 0),
        "transport": str(transport),
        "strided": bool(getattr(r, "strided", False)),
        "relay": getattr(r, "relay", None) is not None,
    }
    # A checkpoint-reading rank (online quantization) holds no hashes until its first
    # verified sync: it stages the BF16 checkpoint tensors afresh on every sync.
    if hash_before and not plan.meta.get("staged_checkpoint"):
        out["hashes"] = r.hashes().tolist()
    logger.warning(
        "weight sync sink on rollout rank %d (%s): %.2f GB, strided %s, setup %.2fs",
        dst_rank,
        transport,
        out["bytes"] / 1e9,
        out["strided"],
        float(getattr(r, "setup_s", 0) or 0),
    )
    return out


def receive(version: int, verify: bool = False) -> dict:
    """Pull one weight version into this rollout rank."""
    if _sink is None:
        raise RuntimeError("weight sync sink is not initialized")
    t0 = time.perf_counter()
    stats = _sink.sync(int(version), verify=bool(verify))
    out = {
        "dst_rank": int(_sink.raw.dst_rank),
        "version": int(version),
        "seconds": time.perf_counter() - t0,
        **dict(stats.extra or {}),
    }
    if verify:
        out["hashes"] = _sink.raw.hashes().tolist()
    _log_sync_stats(out)
    return out


def _log_sync_stats(out: dict) -> None:
    """One greppable ``ATOMRL_MORI_PULL_STATS`` line per sync per rank (scalars only)."""
    keys = {
        k: v for k, v in out.items() if isinstance(v, (int, float)) and k != "version"
    }
    reads, nbytes = keys.get("reads", 0) or 0, keys.get("bytes", 0) or 0
    if reads:
        keys["avg_read_kb"] = nbytes / reads / 1024
    print(
        "ATOMRL_MORI_PULL_STATS "
        + " ".join(f"{k}={v:.4g}" for k, v in sorted(keys.items())),
        flush=True,
    )


def trainer_call(
    fn: str, kw: dict | None, *, side: Callable[[], Any], rank: int, world: int
):
    """Trainer-rank forwarding target: ``side`` builds this rank's ``Side`` on demand."""
    kw = dict(kw or {})
    if fn == "node":
        return node()
    if fn == "init_source":
        return init_source(side(), rank=rank, world=world, **kw)
    if fn == "prepare_source":
        return prepare_source(**kw)
    raise ValueError(f"unknown weight sync trainer call {fn!r}")
