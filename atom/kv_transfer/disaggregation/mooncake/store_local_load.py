# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Decode-side Mooncake Store loads of the chunks held on this node.

Opt-in with ``ATOM_PD_STORE_LOCAL_LOAD`` (a JSON object of ``mooncake_store.*``
settings) on a Mooncake P/D consumer. The router adds ``store_owners`` to D's
``kv_transfer_params`` (``ATOM_MESH_PD_STORE_OWNERS=1``): P's Store key layout
and, per chunk and P rank, the host whose Store owner holds that object.

* The scheduler (``store_plan``) keeps, per rank, the chunks past D's own
  prefix-cache hit whose owner is one of this node's addresses.
* The worker (``StoreLocalLoader``) loads them from the Store into the request's
  blocks on a thread, read only, then hands the request back; its write request
  to P then lists only the blocks still missing (``src_keep_index``), so a chunk
  the Store no longer holds is sent by P as before.

Two layouts of P's objects:

* P's Store namespace is this rank's own (same model, layout and TP world):
  P's objects are this rank's objects, loaded by the store worker as they are.
* ``pd_store.producer_pp_partition`` (in ``ATOM_PD_STORE_LOCAL_LOAD``) names a
  PP x TP1 producer's layer split: each P stage's object holds that stage's
  layers, all KV heads. This rank reads every stage's object and keeps its
  share of it (`stage_cuts`, the cut a TP1 producer makes for a TP consumer in
  `MooncakeConnector._unit_plan`); its write request to each P stage then lists
  only the blocks that stage's object did not fill (``stage_keep_index``).

Store resume: a request D preempts after its receive recomputes its context
when it is admitted again. With ``ATOM_PD_STORE_LOCAL_LOAD`` set, D keeps P's
key layout from the request's ``store_owners`` (`store_resume_record`); on
re-admission the scheduler finds the leading run of prompt chunks every P
object of which the Store still holds, on any node (`StoreResumeLookup`), the
worker loads that run whole (`StoreLocalLoader.submit_resume`) and the request
prefills only the rest. D never writes to the Store.
"""

from __future__ import annotations

import copy
import json
import logging
import socket
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import numpy as np

from atom.utils import envs

logger = logging.getLogger("atom")

# The ATOM_PD_STORE_LOCAL_LOAD key naming a PP x TP1 producer's layer split,
# e.g. [16, 16, 16, 12]: its stage s holds layers [sum(split[:s]), ...); the
# last stage also every layer past them (a draft's).
PRODUCER_PP_PARTITION_KEY = "pd_store.producer_pp_partition"


def store_local_load_extra() -> dict | None:
    """The ``mooncake_store.*`` settings ``ATOM_PD_STORE_LOCAL_LOAD`` gives, or None."""
    raw = envs.ATOM_PD_STORE_LOCAL_LOAD.strip()
    if not raw:
        return None
    extra = json.loads(raw)
    if not isinstance(extra, dict):
        raise TypeError("ATOM_PD_STORE_LOCAL_LOAD must be a JSON object")
    return extra


def producer_pp_partition(extra: dict) -> list[int] | None:
    """The producer's PP layer split ``extra`` names, or None."""
    split = extra.get(PRODUCER_PP_PARTITION_KEY)
    if split is None:
        return None
    if (
        not isinstance(split, list)
        or len(split) < 2
        or not all(isinstance(n, int) and n > 0 for n in split)
    ):
        raise ValueError(f"{PRODUCER_PP_PARTITION_KEY} must list positive layer counts")
    return list(split)


@dataclass(frozen=True)
class StageCut:
    """This rank's share of one PP x TP1 producer stage's Store object.

    The object is that stage's PAGE codec over its PAGE regions: per block,
    each region's unit in publication order (`DSV4PageSlotCodec`). ``layout``
    cuts one such block into this rank's units of ``pages`` (indices into its
    own `KVTransferTensors.pages`), laid end to end in that order: the block
    a codec over those pages unpacks.
    """

    stage: int
    pages: tuple[int, ...]
    layout: Any  # GatherLayout: source_bytes is the stage's bytes per block


def stage_cuts(
    units: list[tuple[Any, Any, int]], partition: list[int], rank: int, tp: int
) -> dict[int, StageCut]:
    """Per producer stage whose object fills every unit that stage writes here,
    how rank ``rank`` of ``tp`` cuts it.

    ``units`` are this rank's PAGE units ``(unit_spec, head_major_runs, unit
    bytes)``. The producer's units are derived from them as
    `MooncakeConnector._unit_plan` pairs them: the same specs, the stage's those
    of its layers, all ``heads * tp`` heads of a per-head unit (``heads`` this
    rank's count; a head replicated over ranks is not supported and shows as
    an object of another size) and replicated units whole. The stage's object
    lists them in this rank's order, which assumes the producer publishes its
    regions in the order this rank does, restricted to its layers.

    Draft units (namespace ``draft``, a DSpark draft model's KV): the last
    stage runs the draft, and its object holds the draft's PAGE regions after
    its own layers' (the runner merges the draft's regions after the target's,
    `merge_pages_and_slot_regions`, and the M3 codec packs every PAGE region),
    so they are that stage's, whatever their layer number. Only a tree whose
    store keeps a draft window out of the main objects
    (``ATOM_MOONCAKE_STORE_DRAFT_WINDOW`` with `layouts.DRAFT_PAGE_NAMESPACE`)
    leaves that stage out: this rank then pulls all its blocks from P.
    """
    from atom.kv_transfer.disaggregation.gather import GatherLayout
    from atom.kv_transfer.disaggregation.sharded_transfer import consumer_head_slices

    draft_namespace, draft_kept_out = _draft_page_split()

    starts = np.cumsum([0, *partition])[:-1]
    pages: dict[int, list[int]] = {}
    rows: dict[int, list[np.ndarray]] = {}
    src_bytes: dict[int, int] = {}
    dst_bytes: dict[int, int] = {}
    unfilled: set[int] = set()
    for index, (spec, runs, width) in enumerate(units):
        if spec.layer < 0:
            raise ValueError(f"{spec}: no producer stage holds layer {spec.layer}")
        # The last stage holds every layer past the others (_unit_plan's end),
        # and the draft's units.
        stage = int(np.searchsorted(starts, spec.layer, side="right")) - 1
        if spec.namespace == draft_namespace:
            stage = len(partition) - 1
            if draft_kept_out:
                unfilled.add(stage)
                continue
        if runs is None:
            src_runs, src_width = None, width
        else:
            heads, widths = runs[0], tuple(runs[1])
            src_runs = (heads * tp, widths)
            src_width = heads * tp * sum(widths)
            runs = (heads, widths)
        cut = consumer_head_slices(
            src_width, width, src_runs, runs, rank, tp, str(spec)
        ).copy()
        cut[:, 0] += src_bytes.get(stage, 0)
        cut[:, 1] += dst_bytes.get(stage, 0)
        pages.setdefault(stage, []).append(index)
        rows.setdefault(stage, []).append(cut)
        src_bytes[stage] = src_bytes.get(stage, 0) + src_width
        dst_bytes[stage] = dst_bytes.get(stage, 0) + width
    return {
        stage: StageCut(
            stage,
            tuple(pages[stage]),
            GatherLayout.from_slices(
                src_bytes[stage], dst_bytes[stage], np.concatenate(rows[stage])
            ),
        )
        for stage in sorted(pages)
        if stage not in unfilled
    }


def _draft_page_split() -> tuple[str, bool]:
    """The draft's PAGE unit namespace, and whether the producer's Store keeps
    those units out of its main objects (a draft window kept as state)."""
    import os

    try:
        from atom.kv_transfer.offload.kv_store.layouts import DRAFT_PAGE_NAMESPACE
    except ImportError:  # no draft-window split here: the draft is in the PAGEs
        return "draft", False
    kept_out = os.environ.get("ATOM_MOONCAKE_STORE_DRAFT_WINDOW", "0") not in ("", "0")
    return DRAFT_PAGE_NAMESPACE, kept_out


@lru_cache(maxsize=1)
def node_hosts() -> frozenset[str]:
    """This node's names and addresses, as a Store owner's endpoint may name it."""
    hosts = {socket.gethostname(), socket.getfqdn()}
    try:
        import psutil

        for addrs in psutil.net_if_addrs().values():
            hosts.update(a.address for a in addrs if a.family == socket.AF_INET)
    except (ImportError, OSError):  # psutil missing: fall back to the resolver
        logger.debug("no interface addresses from psutil", exc_info=True)
    try:
        hosts.update(
            info[4][0] for info in socket.getaddrinfo(socket.gethostname(), None)
        )
    except OSError:
        pass
    return frozenset(h for h in hosts if h)


def store_plan(
    owners: Any,
    token_ids: Any,
    num_computed_tokens: int,
    block_size: int,
    cache_seed: int | None = None,
    hosts: frozenset[str] | None = None,
) -> dict | None:
    """What each rank loads from this node's Store owners, or None.

    ``owners`` is the router's ``store_owners``. A chunk is a rank's when it
    starts at or past ``num_computed_tokens`` (D's prefix-cache hit) and the
    owner of that rank's object is on this node.
    """
    from atom.kv_transfer.offload.kv_store.keys import chain_seed, chunk_hash_chain

    if not isinstance(owners, dict):
        return None
    try:
        chunk = int(owners["chunk_tokens"])
        world = int(owners["world"])
        table = owners["owners"]
        namespace = str(owners["namespace"])
    except (KeyError, TypeError, ValueError):
        return None
    if chunk <= 0 or world <= 0 or chunk % block_size or not isinstance(table, list):
        return None
    hosts = node_hosts() if hosts is None else hosts
    chunks = min(len(table), len(token_ids) // chunk)
    first = -(-int(num_computed_tokens) // chunk)
    local: list[list[int]] = [[] for _ in range(world)]
    for index in range(first, chunks):
        row = table[index]
        if not isinstance(row, list) or len(row) != world:
            return None
        for rank, host in enumerate(row):
            if host is not None and host in hosts:
                local[rank].append(index)
    if not any(local):
        return None
    end = max(max(r) for r in local if r) + 1
    return {
        "namespace": namespace,
        "world": world,
        "chunk_tokens": chunk,
        # Hex: kv_transfer_params may be serialized as JSON.
        "hashes": chunk_hash_chain(
            token_ids, chunk, num_tokens=end * chunk, seed=chain_seed(cache_seed)
        ).hex(),
        "local": local,
    }


def store_resume_record(owners: Any, partition: list[int] | None) -> dict | None:
    """P's key layout from the router's ``store_owners``, kept on the request
    for a later store resume; None when they name none this D can read."""
    if not isinstance(owners, dict):
        return None
    try:
        record = {
            "namespace": str(owners["namespace"]),
            "world": int(owners["world"]),
            "chunk_tokens": int(owners["chunk_tokens"]),
        }
    except (KeyError, TypeError, ValueError):
        return None
    if record["world"] <= 0 or record["chunk_tokens"] <= 0:
        return None
    if partition is not None and record["world"] != len(partition):
        return None
    return record


def store_resume_plan(record: dict, hashes: bytes, first: int, end: int) -> dict:
    """The worker's plan loading chunks ``[first, end)`` of every P rank's
    objects (`StoreLocalLoader.submit_resume`), in `store_plan`'s format."""
    from atom.kv_transfer.offload.kv_store.keys import DIGEST_BYTES

    chunks = list(range(first, end))
    return {
        "namespace": record["namespace"],
        "world": record["world"],
        "chunk_tokens": record["chunk_tokens"],
        "hashes": hashes[: end * DIGEST_BYTES].hex(),
        "local": [chunks] * record["world"],
    }


def store_resume_loaded_whole(plan: dict, loaded: Any, block_size: int) -> bool:
    """Whether a resume load filled every block of ``plan``: per P stage
    (`_load_stages`'s dict) or this rank's own objects (`_load`'s set)."""
    per_chunk = int(plan["chunk_tokens"]) // block_size
    local = plan["local"]
    if isinstance(loaded, dict):
        return all(
            len(loaded.get(stage, ())) == len(chunks) * per_chunk
            for stage, chunks in enumerate(local)
        )
    return loaded is not None and len(loaded) == len(local[0]) * per_chunk


def _tcp_lookup_client(cfg: Any, pool: Any) -> Any:
    """A lookup-only Store client of ``pool``: master RPCs, no NIC of its own
    (as the offload scheduler's lookups)."""
    from atom.kv_transfer.offload.mooncake_store import client as store_client

    return store_client.MooncakeStoreClient(
        local_hostname=cfg.local_hostname,
        metadata_server=pool.metadata,
        master_server_addr=pool.master,
        protocol="tcp",
        rdma_devices="",
    )


class StoreResumeLookup:
    """The scheduler's existence check of a P layout's chunk objects.

    P rank ``r``'s objects live in the pool of the NIC rank ``r``'s GPU ordinal
    uses (`StoreLocalLoader._open_stage_clients`); each pool is asked through
    one tcp client, opened on first use. A failed call pauses the lookups
    (every answer is then 0: the request recomputes) for ``PAUSE_S``.
    """

    PAUSE_S = 30.0

    def __init__(self, extra: dict, client_factory: Any = None) -> None:
        self._extra = extra
        self._factory = client_factory or _tcp_lookup_client
        self._cfg: Any = None
        self._pools: dict[int, Any] = {}  # P rank -> its StorePool
        self._clients: dict[Any, Any] = {}  # StorePool -> client
        self._paused_until = 0.0

    def _config(self) -> Any:
        if self._cfg is None:
            from atom.kv_transfer.offload.mooncake_store.config import (
                parse_mooncake_store_config,
            )

            self._cfg = parse_mooncake_store_config(
                {"kv_connector_extra_config": self._extra}
            )
        return self._cfg

    def _pool(self, rank: int) -> Any:
        pool = self._pools.get(rank)
        if pool is None:
            cfg = self._config()
            nic = None
            if cfg.pools:
                from atom.kv_transfer.offload.mooncake_store.nic import (
                    requester_rdma_device,
                )

                nic = requester_rdma_device(rank, cfg)
            pool = self._pools[rank] = cfg.pool_of(nic)
        return pool

    def _client(self, pool: Any) -> Any:
        client = self._clients.get(pool)
        if client is None:
            client = self._clients[pool] = self._factory(self._config(), pool)
        return client

    def leading_chunks(
        self, namespace: str, world: int, hashes: bytes, chunks: int
    ) -> int:
        """How many leading chunks of ``hashes``, at most ``chunks``, have every
        P rank's object in the Store."""
        from atom.kv_transfer.offload.kv_store.keys import chunk_keys

        if chunks <= 0 or time.monotonic() < self._paused_until:
            return 0
        present = np.ones(chunks, dtype=bool)
        try:
            by_pool: dict[Any, list[int]] = {}
            for rank in range(world):
                by_pool.setdefault(self._pool(rank), []).append(rank)
            for pool, ranks in by_pool.items():
                keys = [
                    key
                    for rank in ranks
                    for key in chunk_keys(namespace, rank, world, hashes, 0, chunks)
                ]
                codes = np.asarray(self._client(pool).exists(keys)).reshape(
                    len(ranks), chunks
                )
                present &= (codes == 1).all(axis=0)
        except Exception:
            self._paused_until = time.monotonic() + self.PAUSE_S
            logger.warning(
                "PD store resume: Store lookup failed; resumes recompute for "
                "the next %.0fs",
                self.PAUSE_S,
                exc_info=True,
            )
            return 0
        missing = np.flatnonzero(~present)
        return int(missing[0]) if missing.size else chunks


def _runs(indices: list[int]) -> list[tuple[int, int]]:
    """Sorted ``indices`` as ``[start, stop)`` runs."""
    runs: list[tuple[int, int]] = []
    for index in sorted(indices):
        if runs and runs[-1][1] == index:
            runs[-1] = (runs[-1][0], index + 1)
        else:
            runs.append((index, index + 1))
    return runs


def _store_worker_class(config: Any) -> type:
    """The Store's worker connector class for ``config``."""
    try:
        from atom.kv_transfer.offload.mooncake_store.config import store_worker_class
    except ImportError:  # a tree without the state tier: one worker class
        from atom.kv_transfer.offload.mooncake_store.worker import (
            MooncakeStoreOffloadConnector,
        )

        return MooncakeStoreOffloadConnector
    return store_worker_class(config)


class StoreLocalLoader:
    """A read-only Mooncake Store worker that loads a request's local chunks."""

    def __init__(self, config: Any, extra: dict) -> None:

        cfg = copy.copy(config)
        cfg.kv_transfer_config = {
            "kv_connector": "mooncake_store",
            "kv_role": "offload",
            "kv_connector_extra_config": extra,
        }
        base = _store_worker_class(cfg)
        results: dict[Any, bool] = {}
        self._results = results
        self._partition = producer_pp_partition(extra)
        # The cut of each producer stage this rank loads (`register_kv_caches`).
        self._cuts: dict[int, StageCut] = {}
        self._stage_clients: dict[int, Any] = {}
        self._codecs: dict[int, Any] = {}
        # A producer stage's object goes through one transfer slot: slots at
        # least as large as the largest (`register_kv_caches`).
        min_slot_bytes = self._min_slot_bytes = [0]

        class _Pool(base.POOL_CLASS):  # type: ignore[misc, valid-type, name-defined]
            def __init__(self, *, chunk_bytes: int, **kwargs) -> None:
                super().__init__(
                    chunk_bytes=max(int(chunk_bytes), min_slot_bytes[0]), **kwargs
                )

        class _Loader(base):  # type: ignore[misc, valid-type]
            POOL_CLASS = _Pool

            def _open_load_terminal_pusher(self):
                return None

            def _report_load_terminal(self, req, ok: bool) -> None:
                results[req.req_id] = ok

        self._store = _Loader(cfg)
        self._executor = ThreadPoolExecutor(1, thread_name_prefix="pd-store-load")
        self._lock = threading.Lock()
        self._done: list[tuple[Any, Any, Any]] = []
        self.block_size = int(config.kv_cache_block_size)
        self._config = config

    @classmethod
    def kv_budget_reserve_bytes(cls, config: Any, extra: dict) -> int:

        cfg = copy.copy(config)
        cfg.kv_transfer_config = {
            "kv_connector": "mooncake_store",
            "kv_role": "offload",
            "kv_connector_extra_config": extra,
        }
        return int(_store_worker_class(cfg).kv_budget_reserve_bytes(cfg))

    def register_kv_caches(self, kv_caches, transfer_tensors, num_blocks) -> None:
        if self._partition is not None:
            try:
                self._cuts = self._plan_stages(transfer_tensors, num_blocks)
            except Exception:  # P sends every block
                logger.exception(
                    "PD store-local load: cannot cut producer stages %s here; "
                    "loading none",
                    self._partition,
                )
                self._cuts = {}
        self._store.register_kv_caches(kv_caches, transfer_tensors, num_blocks)
        self._stage_clients = self._open_stage_clients() if self._cuts else {}
        logger.info(
            "PD store-local load: rank=%d world=%d namespace=%s%s",
            self._store._rank,
            self._store._world,
            self._store._namespace,
            (
                ""
                if self._partition is None
                else f" producer_pp_partition={self._partition} stages_loaded="
                f"{sorted(self._cuts)} stage_block_bytes="
                f"{[c.layout.source_bytes for c in self._cuts.values()]}"
            ),
        )

    def _open_stage_clients(self) -> dict:
        """A Store client per producer stage whose objects live in another pool.

        With per-NIC pools P stage s saves into the pool of its own NIC (its GPU
        ordinal's `mooncake_store.rdma_devices` entry), and on a rail-isolated
        fabric only that NIC reaches the pool's owners. So this rank reads stage
        s through a client on that NIC, its transfer pool registered there too.
        """
        from atom.kv_transfer.offload.mooncake_store import client as store_client
        from atom.kv_transfer.offload.mooncake_store.nic import requester_rdma_device

        store = self._store
        cfg = store._store_cfg
        pool, own, _ = store._registered()
        if not cfg.pools or cfg.protocol != "rdma":
            return {}
        own_nic = requester_rdma_device(store._codec.device.index or 0, cfg)
        opened: dict[str, Any] = {own_nic: own}
        clients = {}
        for stage in self._cuts:
            nic = requester_rdma_device(stage, cfg)
            if nic not in opened:
                store_pool = cfg.pool_of(nic)
                client = store_client.MooncakeStoreClient(
                    local_hostname=cfg.local_hostname,
                    metadata_server=store_pool.metadata,
                    master_server_addr=store_pool.master,
                    protocol=cfg.protocol,
                    rdma_devices=nic,
                )
                client.register(pool.base_ptr, pool.nbytes)
                opened[nic] = client
            clients[stage] = opened[nic]
        logger.info(
            "PD store-local load: stage Store NICs %s",
            {
                stage: nic
                for nic, c in opened.items()
                for stage, cc in clients.items()
                if cc is c
            },
        )
        return clients

    def _plan_stages(self, transfer_tensors: Any, num_blocks: int) -> dict:
        """`stage_cuts` for this rank, each with a codec over the pages it
        fills; sizes the transfer slots for the largest stage object."""
        from atom.kv_transfer.offload._offload_common import pp_aware_rank_and_world
        from atom.kv_transfer.offload.kv_store.worker import _tp_group
        from atom.kv_transfer.offload.page_codec import pure_page_codec

        tp = _tp_group()
        rank, world = pp_aware_rank_and_world(self._config, tp)
        if world != tp.world_size or self._config.decode_context_parallel_size > 1:
            raise ValueError("a PP or DCP consumer is not supported")
        pages = list(transfer_tensors.pages)
        units = [(p.unit_spec, p.head_major_runs, p.region.unit_bytes) for p in pages]
        if not units or any(u[0] is None for u in units):
            raise ValueError("every PAGE region must name its unit")
        cuts = stage_cuts(units, self._partition, rank, world)
        per_chunk = self._store.chunk_size // self.block_size
        for cut in cuts.values():
            sub = copy.copy(transfer_tensors)
            sub.pages = [pages[i] for i in cut.pages]
            # Per-request state (a DSpark draft ring) moves from P as a slot;
            # the Store's PAGE objects carry pages only.
            sub.slot_regions = []
            self._codecs[cut.stage] = pure_page_codec(sub, num_blocks)
        # The scratch slot holds a chunk of the cut too.
        self._min_slot_bytes[0] = per_chunk * max(
            [max(c.layout.source_bytes, c.layout.unit_bytes) for c in cuts.values()],
            default=0,
        )
        return cuts

    def submit(self, req_id: Any, meta: Any) -> bool:
        """Load ``meta.store_plan``'s chunks of this rank on the loader thread;
        False, loading nothing, when the plan is not for this rank's objects."""
        plan = meta.store_plan or {}
        store = self._store
        local = plan.get("local") or []
        if int(plan.get("chunk_tokens", 0)) != store.chunk_size:
            return False
        if self._partition is not None:
            # P's namespace names P's layout, not this rank's: not compared.
            # Each object's size is checked against its stage's instead.
            if int(plan.get("world", 0)) != len(self._partition):
                return False
            stages = {
                stage: list(local[stage])
                for stage in self._cuts
                if stage < len(local) and local[stage]
            }
            if not stages:
                return False
            self._executor.submit(self._load_stages, req_id, meta, stages)
            return True
        if (
            plan.get("namespace") != store._namespace
            or int(plan.get("world", 0)) != store._world
        ):
            return False
        mine = local[store._rank] if store._rank < len(local) else []
        if not mine:
            return False
        self._executor.submit(self._load, req_id, meta, list(mine))
        return True

    def submit_resume(self, req_id: Any, meta: Any) -> bool:
        """Load a store resume's chunks (``meta.store_plan``, `store_resume_plan`)
        whole on the loader thread: every P rank's objects. False, loading
        nothing, when some P stage's objects cannot fill this rank's blocks
        here (no cut for it: a draft's PAGEs kept out of the main objects)."""
        plan = meta.store_plan or {}
        store = self._store
        local = plan.get("local") or []
        world = int(plan.get("world", 0))
        if int(plan.get("chunk_tokens", 0)) != store.chunk_size or len(local) != world:
            return False
        if not all(local):
            return False
        if self._partition is not None:
            if world != len(self._partition) or set(self._cuts) != set(range(world)):
                return False
            stages = {stage: list(local[stage]) for stage in range(world)}
            self._executor.submit(self._load_stages, req_id, meta, stages)
            return True
        if plan.get("namespace") != store._namespace or world != store._world:
            return False
        self._executor.submit(self._load, req_id, meta, list(local[store._rank]))
        return True

    def _load(self, req_id: Any, meta: Any, chunks: list[int]) -> None:
        from atom.kv_transfer.offload.metadata import LMCacheReqMeta, LoadSpec

        store = self._store
        chunk = store.chunk_size
        per_chunk = chunk // self.block_size
        loaded: set[int] = set()
        try:
            hashes = bytes.fromhex(meta.store_plan["hashes"])
            for start, stop in _runs(chunks):
                if stop * per_chunk > len(meta.local_block_ids):
                    break
                key = (req_id, start)
                req = LMCacheReqMeta(
                    req_id=key,
                    token_ids=[],
                    block_ids=list(meta.local_block_ids),
                    load_spec=LoadSpec(
                        hbm_cached_tokens=start * chunk,
                        lmcache_cached_tokens=stop * chunk,
                        can_load=True,
                    ),
                    chunk_hashes=hashes,
                )
                store._do_load_req(req)
                if self._load_ok(req):
                    loaded.update(range(start * per_chunk, stop * per_chunk))
        except Exception:  # P sends what did not load
            logger.exception("PD store-local load failed for req %s", req_id)
        logger.info(
            "[PD-STORE-LOCAL] req=%s planned_blocks=%d loaded_blocks=%d",
            req_id,
            len(chunks) * per_chunk,
            len(loaded),
        )
        with self._lock:
            self._done.append((req_id, meta, loaded))

    def _load_stages(self, req_id: Any, meta: Any, stages: dict) -> None:
        """Load each producer stage's objects of ``stages`` (stage -> chunks),
        keeping this rank's cut; reports, per stage, the destination block
        indices its objects filled."""
        store = self._store
        per_chunk = store.chunk_size // self.block_size
        usable = len(meta.local_block_ids) // per_chunk
        loaded: dict[int, set[int]] = {}
        try:
            pool, client, _ = store._registered()
            plan = meta.store_plan
            hashes = bytes.fromhex(plan["hashes"])
            refusal = store._load_refusal(client)
            if refusal is not None:
                raise RuntimeError(refusal)
            store._pin_in_place_stream()
            # One slot is the scratch the cut is gathered into.
            window = max(1, pool.window("load", 1) - 1)
            for stage, chunks in stages.items():
                filled = loaded.setdefault(stage, set())
                for start, stop in _runs(chunks):
                    for first in range(start, min(stop, usable), window):
                        last = min(first + window, stop, usable)
                        if self._load_stage_window(
                            meta, plan, hashes, stage, first, last, per_chunk
                        ):
                            filled.update(range(first * per_chunk, last * per_chunk))
            # A mark placed while the gets ran: what they read is not used.
            refusal = store._load_refusal(client)
            if refusal is not None:
                raise RuntimeError(refusal)
        except Exception:  # P sends what did not load
            logger.exception("PD store-local load failed for req %s", req_id)
            loaded = {}
        logger.info(
            "[PD-STORE-LOCAL] req=%s producer stages: planned_blocks=%s "
            "loaded_blocks=%s",
            req_id,
            {s: len(c) * per_chunk for s, c in stages.items()},
            {s: len(b) for s, b in loaded.items()},
        )
        with self._lock:
            self._done.append((req_id, meta, loaded))

    def _load_stage_window(
        self,
        meta: Any,
        plan: dict,
        hashes: bytes,
        stage: int,
        first: int,
        last: int,
        per_chunk: int,
    ) -> bool:
        """Get stage ``stage``'s objects of chunks ``[first, last)`` and unpack
        this rank's cut of them into the request's blocks; False, writing
        nothing, unless every object is there with its stage's size."""
        import torch

        from atom.kv_transfer.disaggregation.gather import gather_units
        from atom.kv_transfer.offload.atom_lmcache_staging import fence_submitted_work
        from atom.kv_transfer.offload.kv_store.client import CallRefused
        from atom.kv_transfer.offload.kv_store.keys import chunk_keys
        from atom.kv_transfer.offload.mooncake_store.client import CallClock

        store = self._store
        cut, codec = self._cuts[stage], self._codecs[stage]
        pool, client, _ = store._registered()
        # Stage s's objects are in the pool of P stage s's NIC (`_open_stage_clients`).
        client = getattr(self, "_stage_clients", {}).get(stage, client)
        # P rank = pp_rank * tp + tp_rank, with P's TP 1.
        keys = chunk_keys(
            plan["namespace"], stage, int(plan["world"]), hashes, first, last
        )
        nbytes = per_chunk * cut.layout.source_bytes
        slots = pool.acquire("load", len(keys) + 1)
        objects, scratch = slots[:-1], slots[-1]
        clock = CallClock()
        try:
            codes = client.get(keys, [s.ptr for s in objects], [nbytes] * len(keys))
        except CallRefused:
            pool.release(slots)
            return False
        except Exception:  # a get that raised may still write its slots
            pool.quarantine(objects, reason="a PD store-local get raised")
            pool.release([scratch])
            logger.exception("PD store-local get of stage %d raised", stage)
            return False
        # An object of another size is another layout: nothing is unpacked.
        bad = [code for code in codes if code != nbytes]
        problem = None
        if bad:
            store._settle(pool, objects, codes, clock.seconds())
            problem = (
                f"{len(bad)} of {len(codes)} objects, first {bad[0]} "
                f"where {nbytes} bytes were expected"
            )
        if problem is not None:
            pool.release([scratch])
            store._warn_rate_limited(
                f"pd-store-stage{stage}",
                "PD store-local load of producer stage %d: %s; P sends them",
                stage,
                problem,
            )
            return False
        try:
            stream = store._in_place_stream()
            out = scratch.tensor[: per_chunk * cut.layout.unit_bytes]
            with torch.cuda.stream(stream):
                index = torch.arange(per_chunk, dtype=torch.int64, device=out.device)
                for chunk, slot in enumerate(objects, first):
                    gather_units(slot.tensor[:nbytes], index, out, cut.layout)
                    codec.chunk_major_device_buffer_to_gpu(
                        out,
                        meta.local_block_ids[
                            chunk * per_chunk : (chunk + 1) * per_chunk
                        ],
                        stream=stream,
                    )
            fence_submitted_work(stream)
        except BaseException:
            store._release_once_device_idle(pool, slots)
            raise
        pool.release(slots)
        return True

    def _load_ok(self, req: Any) -> bool:
        """Whether ``req``'s load succeeded, its terminal taken from the store
        worker: through `_report_load_terminal` where it has one, else from
        its completion sets."""
        ok = self._results.pop(req.req_id, None)
        if ok is not None:
            return ok
        store = self._store
        completion = store._load_completion_id(req)
        with store._lock:
            ok = completion in store._done_load
            store._done_load.discard(completion)
            store._failed_load.discard(completion)
        return ok

    def take_done(self) -> list[tuple[Any, Any, Any]]:
        """Requests whose loads ended, with the destination block indices loaded:
        a set, or per producer stage a dict of sets (``pd_store.producer_pp_partition``).
        """
        with self._lock:
            done, self._done = self._done, []
        return done

    def close(self) -> None:
        self._executor.shutdown(wait=False, cancel_futures=True)
        self._store.close()
