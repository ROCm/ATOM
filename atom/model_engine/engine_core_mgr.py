# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2025, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2024-2025 ATOM Project Contributors

import asyncio
import copy
import hashlib
import logging
import multiprocessing
import os
import pickle
import queue
import time
import uuid
import weakref
from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass
from threading import TIMEOUT_MAX, Event, Lock, RLock, Thread, local
from typing import Any

import zmq
import zmq.asyncio

from atom.config import Config
from atom.distributed.kv_events import offset_endpoint
from atom.kv_transfer.disaggregation.factory import KVConnectorFactory
from atom.kv_transfer.disaggregation.pd_producer import disaggregated_kv_role
from atom.model_engine.capabilities import WEIGHT_RELOAD_FEATURE, pcp_group_size_of
from atom.model_engine.collective_rpc import (
    COLLECTIVE_RPC_CMD,
    DISCARD_WEIGHT_SYNC_CMD,
    FINISH_WEIGHT_SYNC_CMD,
    RpcResponseRouter,
    RpcResult,
    checked_timeout,
    engine_budget,
)
from atom.model_engine.dp_routing.backlog import BacklogLedger
from atom.model_engine.dp_routing.policies import (
    LoadPolicy,
    PrefixPolicy,
    SessionPolicy,
    ShareCachePolicy,
)
from atom.model_engine.dp_routing.prefix_spread import PrefixSpreadRouter
from atom.model_engine.dp_routing.route import (
    PREFIX_LABELS,
    PREFIX_MOVED_TOKENS,
    PREFIX_OWNER,
    Route,
)
from atom.model_engine.dp_routing.share_cache import (
    LOCKSTEP_TIERS,
    ShareCacheRouter,
)
from atom.model_engine.dp_routing.topology import (
    prefix_spread_enabled,
    shared_prefix_routing_enabled,
)
from atom.model_engine.engine_core_protocol import EngineCoreRequestType
from atom.model_engine.engine_utility import (
    DRAIN_EXCLUSIVE_UTILITY_CMDS,
    FIRE_AND_FORGET_UTILITY_CMDS,
    PAUSE_GENERATION_CMD,
    RECEIVE_WEIGHTS_RDMA_CMD,
    RESUME_GENERATION_CMD,
    WEIGHT_UPDATE_UTILITY_CMDS,
    completes_weight_sync,
    kv_change,
)
from atom.model_engine.prefix_hash import hash_block_size_for, take_shipped_chains
from atom.model_engine.request import RequestOutput, server_abort
from atom.model_engine.sequence import Sequence
from atom.observability import tracing
from atom.structured_output import is_structured
from atom.utils import (
    envs,
    get_open_zmq_inproc_path,
    get_open_zmq_ipc_path,
    make_zmq_socket,
)

logger = logging.getLogger("atom")
_WEIGHT_SYNC_FINISH_TIMEOUT_S = 30.0
# Only the sync that owns them sends these. A FINISH unfences every engine,
# and a DISCARD aborts whichever sync is between its buckets.
_WEIGHT_SYNC_OWNED_CMDS = WEIGHT_UPDATE_UTILITY_CMDS | {
    FINISH_WEIGHT_SYNC_CMD,
    DISCARD_WEIGHT_SYNC_CMD,
}


def _pp_head_first(cmd: str, args: dict) -> bool:
    """Whether the PP head empties its pipeline before *cmd*: a weight update,
    whose sync fences the later stages, a change to the KV pool, or a pause,
    which holds them."""
    return (
        cmd in WEIGHT_UPDATE_UTILITY_CMDS
        or cmd == PAUSE_GENERATION_CMD
        or kv_change(cmd, args) is not None
    )


# Valid values for Config.dp_load_balance / --dp-load-balance, and the default.
# Single source of truth for argparse (choices + default) so the CLI flag and
# the Config field can never diverge.
DP_LB_STRATEGIES = (
    "round_robin",
    "least_requests",
    "least_tokens",
    "share_cache",
    "prefix_spread",
)
DP_LB_DEFAULT = "least_requests"

# Engine sockets for a multi-node run cannot use IPC paths, and the two ends
# must derive identical TCP ports without negotiating. Both compute this plan
# from the shared master port.
INTERNODE_DP_SOCKET_PORT_OFFSET = 100
INTERNODE_DP_PORTS_PER_ENGINE = 3


@dataclass(frozen=True)
class InternodeDPSocketPlan:
    """The three TCP ports one engine's sockets use, in a multi-node run.

    Single-node runs never build one of these: their engines are local, so
    CoreManager hands them IPC paths from ``get_open_zmq_ipc_path()`` instead.
    """

    rank: int
    input_port: int
    output_port: int
    control_port: int


def build_internode_dp_socket_plan(
    *, engine_count: int, master_port: int
) -> list[InternodeDPSocketPlan]:
    """Derive deterministic per-engine TCP ports from the DP master port.

    Multi-node only -- ``CoreManager.__init__`` calls this when
    ``is_multinode_dp`` and passes ``None`` otherwise, and that ``None`` is what
    selects the IPC path (and, with it, the connect/bind polarity) further down.

    Three ports per engine: requests, outputs, and control. Control is separate
    so utility, abort, and shutdown never share ``input_sockets`` with add and
    backpressure refill (see _send_request).
    """
    base = master_port + INTERNODE_DP_SOCKET_PORT_OFFSET
    return [
        InternodeDPSocketPlan(
            rank=rank,
            input_port=base + rank * INTERNODE_DP_PORTS_PER_ENGINE,
            output_port=base + rank * INTERNODE_DP_PORTS_PER_ENGINE + 1,
            control_port=base + rank * INTERNODE_DP_PORTS_PER_ENGINE + 2,
        )
        for rank in range(engine_count)
    ]


def iter_dp_rank_assignments(config) -> list[tuple[int, int]]:
    """The (global_dp_rank, local_dp_rank) pairs this node owns.

    The global rank identifies the rank within the whole DP group; the local
    rank indexes this node's GPUs. They coincide on a single node and diverge
    on every node after the first.

    Under DP-attention each TP rank becomes its own engine, so both the count
    and the global offset scale by tp_size.
    """
    pc = config.parallel_config
    tp_size = config.tensor_parallel_size
    local_dp_size = pc.data_parallel_size_local
    rank_offset = pc.data_parallel_rank if pc.is_multinode_dp else 0

    if config.enable_dp_attention:
        return [
            (
                (rank_offset + local_base) * tp_size + tp_rank,
                local_base * tp_size + tp_rank,
            )
            for local_base in range(local_dp_size)
            for tp_rank in range(tp_size)
        ]
    return [
        (rank_offset + local_rank, local_rank) for local_rank in range(local_dp_size)
    ]


def kv_event_sources(config) -> dict[str, dict[str, Any]]:
    """Where each engine on this node publishes KV events (`/kv_event_sources`),
    keyed by the global DP rank its publisher binds for: the endpoint after the
    per-rank offset (a wildcard host stays a wildcard), the topic, the tokens
    per hashed block, the replay endpoint, offset alike, when replay is on, the
    Mooncake Store the ranks offload to, if any, and the shared UMBP pool their
    blocks live in, if any. Empty with events off or the null publisher."""
    events = config.kv_events_config
    if not events.enable or events.publisher == "null":
        return {}
    from atom.kv_transfer.offload.report import offload_report
    from atom.kv_transfer.pool.umbp.report import kv_pool_report

    block_size = hash_block_size_for(
        config.kv_cache_block_size, config.decode_context_parallel_size
    )
    offload = offload_report(config)
    kv_pool = kv_pool_report(config)
    sources = {}
    for rank, _ in iter_dp_rank_assignments(config):
        source = {
            "endpoint": offset_endpoint(events.endpoint, rank),
            "topic": events.topic,
            "block_size": block_size,
        }
        if events.replay_endpoint:
            source["replay_endpoint"] = offset_endpoint(events.replay_endpoint, rank)
        if offload is not None:
            source["offload"] = offload
        if kv_pool is not None:
            source["kv_pool"] = kv_pool
        sources[str(rank)] = source
    return sources


def _resolve_dp_engine_count(config: Config, logical: int) -> int:
    """How many DP-attention EngineCores to launch for a `logical`-wide run.

    Normally `logical`, one per device. Under `--fake-eplb` on a box with fewer
    visible devices, launch only that many and record the width to keep sharding
    experts for, so each device owns the slice it would own in the full
    deployment; `FusedMoE` repeats the gathered tokens by the same ratio to
    match its token volume too.

    Gated on fake_eplb like `Config.tp_world_size`, and for the same reason.
    """
    import torch

    if not config.fake_eplb:
        return logical
    visible = torch.cuda.device_count()
    if not 0 < visible < logical:
        return logical
    if logical % visible:
        raise ValueError(
            f"Simulated DP-attention: {logical} ranks do not divide evenly over "
            f"{visible} visible device(s). Make the visible device count a "
            f"divisor of tp x dp, e.g. via HIP_VISIBLE_DEVICES."
        )
    config.dp_logical_size = logical
    logger.warning(
        "Simulated DP-attention: running %d of a %d-rank deployment. Experts "
        "shard %d ways and each rank repeats the gathered tokens %dx, so "
        "per-device MoE shapes match -- but collectives only cover the ranks "
        "that exist, so THE MODEL OUTPUT IS MEANINGLESS. Benchmarking only.",
        visible,
        logical,
        logical,
        logical // visible,
    )
    return visible


def layout_engines(config: Config) -> list[tuple[int, int]]:
    """The (global_dp_rank, local_dp_rank) of every DP rank whose engines this
    node runs. Under DP attention every TP rank becomes a DP rank of its own,
    and ``config`` is rewritten to say so."""
    pc = config.parallel_config
    multinode = pc.is_multinode_dp
    rank_assignments = iter_dp_rank_assignments(config)
    if not config.enable_dp_attention:
        assert not (
            config.pipeline_parallel_size > 1 and pc.data_parallel_size > 1
        ), "Pipeline parallel combined with data parallel is not supported yet."
        return rank_assignments
    assert (
        config.pipeline_parallel_size == 1
    ), "Pipeline parallel + DP-attention is not supported yet"
    # One engine per assignment this node owns; on a single node that is
    # the whole tp x dp grid. --fake-eplb may shrink it to the visible
    # device count, taking the first N assignments.
    count = _resolve_dp_engine_count(config, len(rank_assignments))
    logger.info(f"Enable dp attention, using {count} data parallel ranks")
    pc.data_parallel_size *= config.tensor_parallel_size
    pc.data_parallel_size_local = count
    if multinode:
        pc.data_parallel_rank *= config.tensor_parallel_size
    config.tensor_parallel_size = 1
    return rank_assignments[:count]


def engine_config(
    config: Config, dp_rank: int, local_dp_rank: int, pp_rank: int = 0
) -> Config:
    """The Config of one EngineCore: one DP rank's (PP stage's) copy."""
    rank_config = copy.deepcopy(config)
    rank_config.parallel_config.data_parallel_rank = dp_rank
    rank_config.parallel_config.data_parallel_rank_local = local_dp_rank
    rank_config.parallel_config.pipeline_parallel_rank = pp_rank
    return rank_config


def launch_ranks(config: Config) -> list[tuple[int, Config]]:
    """(rank, its engine's Config) of every rank process a launch runs on
    this node, in the order CoreManager lays them out. Rewrites ``config``
    as that does (DP attention): give it a copy to keep."""
    engines = layout_engines(config)
    span = config.tp_world_size * config.pcp_group_size
    return [
        (rank, engine_config(config, dp, local))
        for dp, local in engines
        for rank in range(span)
    ]


def _add_frame(seqs: list[Sequence]) -> bytes:
    """An ADD request for an engine that admits `seqs` with a BlockManager:
    their shipped prompt chains, if any, ride third (`take_shipped_chains`)."""
    chains = take_shipped_chains(seqs)
    frame = (EngineCoreRequestType.ADD, seqs) + ((chains,) if chains else ())
    return pickle.dumps(frame)


class CoreManager:
    # Class-level defaults so bare instances built via ``__new__`` (the DP
    # load-balance unit tests) and any subclass that skips ``_init_shared_state``
    # still have working backpressure state. Real instances override
    # _input_send_lock with their own in _init_shared_state; _bp_depth defaults
    # to 0 (backpressure disabled).
    _bp_depth = 0
    # No prefix router, and so no backlog ledger, unless __init__ builds one.
    _prefix_router = None
    _backlog = None
    # No session moves unless a pool-sharing connector sets a margin.
    _session_migrate_margin = None
    _bp_offline_batch = False
    _bp_dispatch_paused = False
    _input_send_lock = Lock()
    _dispatch_send_lock = Lock()
    # `add_request` records the dispatched DP rank on each request
    # (`Sequence.pd_routed_dp_rank`), which ATOM_PD_EARLY_HANDOFF relies on.
    reports_dp_rank = True
    # `drained()` is defined for single-stage serving, not the P/D pair.
    supports_drain = True

    def _init_shared_state(
        self,
        config: Config,
        *,
        label: str,
        local_engine_count: int,
        global_engine_count: int | None = None,
    ) -> None:
        """Every field the inherited methods touch, before any engine is spawned.

        Subclasses spawn their engines differently and so cannot run this
        class's ``__init__`` -- but they inherit its output threads, ``close()``
        and DP-load bookkeeping, all of which read the fields set here. This is
        the one place to add another such field.

        It exists because the alternative was tried: ``DisaggCoreManager`` used
        to hand-copy this block, and the copy drifted. ``_flush_stream_batch_fn``
        was added to the copy and to the API server that assigns it, but not to
        this class -- so the offline entrypoint, which is the one path that
        neither initialises nor assigns it, had its output thread die on the
        first streamed token and hung until CI timed out an hour later.

        ``local_engine_count`` is the engines spawned on THIS node;
        ``global_engine_count`` is the engines this manager routes to, which on
        a coordinator spans other nodes too. They are equal on a single node.
        Routing state sizes to the global count -- a short array would
        IndexError the moment the balancer picked a remote rank.
        """
        self.label = label
        self._closed = False  # Track whether already closed
        self._engine_failed = Event()
        self.local_engine_count = local_engine_count
        self.global_engine_count = (
            local_engine_count if global_engine_count is None else global_engine_count
        )
        # Set HERE, not only in __init__: `add_request` reads it to decide
        # whether requests enter at a PP head, and the subclasses that skip
        # __init__ reach that same `add_request`. Leaving it to __init__ makes
        # the inherited path an AttributeError on exactly the subclass that
        # needs it -- the recurring failure this function exists to prevent.
        # Defaulted, like the runner counts below: managers are also built from
        # bare stand-in configs that carry only the fields a test needs.
        self.pp_size = getattr(config, "pipeline_parallel_size", 1)
        # Here for the same reason: `pause_generation(mode="drain")` reads it,
        # and DisaggCoreManager reaches that without running __init__.
        self._pd = disaggregated_kv_role(config) is not None  # a P/D connector node
        # Fixed for the engines' lifetime, so `/kv_event_sources` serves it as is.
        self.kv_event_sources = kv_event_sources(config)
        self.ctx = zmq.Context(io_threads=2)
        self.outputs_queue = queue.Queue[list[Sequence]]()
        self.keep_finished_outputs = config.keep_finished_outputs or config.asyncio_mode
        # Utility replies are matched to their caller by request id, not by
        # position on a shared queue, where a late or unasked-for reply became
        # the next caller's answer.
        self._rpc_router = RpcResponseRouter()
        # One drain at a time (`drained()`): held across close, poll, body, and resume.
        self._drain_lock = Lock()
        # One `dp_sync` command at a time (`broadcast_utility_command_sync`): each DP
        # engine holds one, and every engine must hold the same.
        self._dp_sync_lock = Lock()
        self.structured_request_prepare = None
        # Held across every bucket plus FINISH/abort. RLock lets the sender's
        # outer session call the same synchronous command method per bucket.
        self._weight_sync_lock = RLock()
        self._weight_sync_context = local()
        # Identity-only marker: unlike request_id, a caller cannot forge it by
        # choosing a string. Never put it on the wire.
        self._weight_sync_dispatch_token = object()
        # Runner processes behind each engine -- EngineCore's own sizing -- so
        # an engine that never answers still fails one result per rank. Read
        # with defaults: managers are also built from bare stand-in configs.
        tp_world_size = getattr(config, "tp_world_size", 1)
        self._rpc_ranks_per_engine = tp_world_size * pcp_group_size_of(config)
        self._seq_id_to_callback = {}
        # Batched stream-flush hook, resolved lazily by the API server (avoids
        # an api_server <-> engine_core_mgr import cycle). Stays None on every
        # path that never streams, which the output thread checks for.
        self._flush_stream_batch_fn = None
        # Longest prompt the KV pool can hold, reported by each rank's READY.
        # None until the first one arrives, and thereafter the smallest across
        # ranks: a DP rank sizes its pool from its own free memory, so a prompt
        # is only safe to admit if it fits wherever the router sends it.
        self.max_pool_tokens: int | None = None
        # What some engine's runners cannot take, by feature, as each said at
        # startup.
        self._weight_syncs_unavailable: dict[str, str] = {}
        self.engine_core_processes = []
        self._distributed_stores = []
        self.input_sockets = []
        self.output_sockets = []
        self.engine_core_identities = []
        self.shutdown_paths = []
        self.output_threads = []
        # Fair-rotation cursor, advanced once per selection. round_robin picks the
        # rank directly (cursor % n); the load-aware strategies use it only to seed
        # the argmin start offset so fully-tied ranks rotate instead of always
        # resolving to rank 0.
        self._rank_rotation_cursor = 0

        # --- DP request load balancing (see _select_dp_rank_locked) ---
        # A subclass may fan out through its own add_request() and never charge
        # load at all, but the inherited output thread still calls
        # _release_seq() on every finished sequence, so these MUST exist.
        # Strategy: "round_robin" | "least_requests" | "least_tokens" |
        # "prefix_spread" (validated at the CLI by argparse
        # choices=DP_LB_STRATEGIES).
        self._dp_lb_strategy = config.dp_load_balance
        # Token-equivalent weight of one in-flight request for "least_tokens".
        # Read once here: this is a construction-time config value (CoreManager
        # is built after env/args are finalized), not a runtime-tunable knob.
        self._dp_lb_req_equiv = envs.ATOM_DP_LB_REQ_EQUIV
        self._dp_session_affinity_enabled = envs.ATOM_DP_SESSION_AFFINITY
        # Session id -> rank whose local prefix cache owns the session. Owners
        # are immutable for the lifetime of the process: moving one turn to a
        # light rank discards the dominant optimization in agentic workloads,
        # namely reuse of the accumulated conversation prefix.
        self._dp_session_owners: dict[str, int] = {}
        # Last prompt length observed for each sticky session.  A later turn on
        # the same owner normally reuses the old prompt, so only its positive
        # growth is new prefill debt.  Keeping this small scalar per session
        # avoids charging the complete cached conversation on every turn.
        self._dp_session_prompt_tokens: dict[str, int] = {}
        self._dp_route_counters = {
            "affinity_new_total": 0,
            "affinity_owner_hit_total": 0,
            # Kept as an explicit invariant/metric: strict affinity must leave
            # this at zero. It makes an accidental reintroduction of spill
            # visible in benchmark artifacts.
            "affinity_spill_total": 0,
            "affinity_parent_ignored_total": 0,
            "explicit_total": 0,
            "load_balanced_total": 0,
        }
        # Prefix routing, `prefix_spread` (`dp_routing/prefix_spread.py`: keeps
        # a request on the rank holding its prompt's prefix unless that rank
        # has a prefill backlog and another is about to idle) or `share_cache`
        # (`dp_routing/share_cache.py`: the same index, placing by each rank's
        # reported prefill backlog, tracked by the ledger, plus the request's
        # work and in-flight requests, or with --dp-share-cache-lockstep by the
        # lockstep step time the request adds). Created only when
        # this manager actually routes between eligible DP ranks.
        self._prefix_router = self._build_prefix_router(config)
        sharing = KVConnectorFactory.pool_sharing(config)
        self._session_migrate_margin = (
            sharing.get("session_migrate_margin") if sharing else None
        )
        # The ledger holds each rank's reported prefill backlog and the charges
        # it does not cover yet (`EngineCoreRequestType.PREFILL_BACKLOG`).
        self._backlog = (
            BacklogLedger(self.global_engine_count)
            if isinstance(self._prefix_router, ShareCacheRouter)
            else None
        )
        if self._dp_lb_strategy == "share_cache":
            self._dp_route_counters.update(dict.fromkeys(ShareCacheRouter.DECISIONS, 0))
        elif self._prefix_router is not None:
            self._dp_route_counters.update(
                dict.fromkeys(
                    PrefixSpreadRouter.DECISIONS + (PrefixSpreadRouter.MOVED_TOKENS,), 0
                )
            )
        self._rank_routed_total = [0] * self.global_engine_count
        # Authoritative local load per rank. Request count is in-flight until
        # finish/abort; token count is queued/in-flight PREFILL work and is
        # released as soon as the first model output proves prefill completed
        # (under prefix_spread, by the finished sequence if no token came).
        # Guarded by _lb_lock because dispatch runs on the request thread while
        # completion/release runs on the per-rank output threads.
        self._rank_reqs = [0] * self.global_engine_count
        self._rank_tokens = [0] * self.global_engine_count
        # seq_id -> (dp_rank, req_cost, tok_cost) so release subtracts exactly
        # what dispatch added, and only for ranks that were actually charged.
        self._seq_load = {}
        self._lb_lock = Lock()
        # --- Backpressure (lazy) DP dispatch --------------------------------
        # ATOM_DP_DISPATCH_DEPTH > 0 holds load-balanced seqs in _bp_pending and
        # releases them to the lightest rank only up to that in-flight cap. A
        # rank that finishes its share early is re-fed instead of sitting on a
        # dummy decode while peers still open prefills. A prefill on any rank
        # takes the whole lockstep group off CUDA-graph replay; an idle rank's
        # dummy batch does not. Finishing prefills together lets the tail stay
        # all-decode and on the graph. 0 keeps the legacy up-front spray. Depth
        # should stay >= max_num_seqs so each rank can fill a full running batch.
        # The pending drain always picks the rank with the fewest in-flight
        # requests. That is what lockstep needs. _select_dp_rank_locked cannot
        # skip ranks already at the cap, so round_robin and least_tokens do
        # not apply on this path. Admission is offline-only: online requests
        # have no rank hint either, and a seq waiting here is invisible to the
        # scheduler until ``offline_backpressure_batch`` lets it in.
        self._bp_depth = envs.ATOM_DP_DISPATCH_DEPTH
        self._bp_offline_batch = False
        # Set when an add-path send fails, or a refill fails with nothing left
        # in flight. Refills then stop, so a failed add cannot keep dispatching
        # after the caller has already seen the error. ``reset_dp_router``
        # clears it.
        self._bp_dispatch_paused = False
        if self._bp_depth > 0 and self._get_dp_policy().stateful:
            logger.warning(
                "%s: ATOM_DP_DISPATCH_DEPTH=%d is ignored under "
                "the configured stateful DP policy, which places every request "
                "itself (offline batches are sent at once)",
                label,
                self._bp_depth,
            )
        elif self._bp_depth > 0 and self._dp_lb_strategy != "least_requests":
            logger.warning(
                "%s: ATOM_DP_DISPATCH_DEPTH=%d balances on in-flight request "
                "count and ignores dp_load_balance=%s",
                label,
                self._bp_depth,
                self._dp_lb_strategy,
            )
        if 0 < self._bp_depth < config.max_num_seqs:
            logger.warning(
                "%s: ATOM_DP_DISPATCH_DEPTH=%d is below max_num_seqs=%d; "
                "each rank's running batch is capped below a full step",
                label,
                self._bp_depth,
                config.max_num_seqs,
            )
        self._bp_pending: deque = deque()
        # Backpressure refill runs on the per-rank output threads, which then
        # also write input_sockets. A ZMQ socket is not thread-safe, so every
        # input_sockets send is serialized through this lock (see _send_request).
        # Uncontended in the legacy path, so it costs nothing when disabled.
        self._input_send_lock = Lock()
        self._dispatch_send_lock = Lock()
        # Control traffic (utility commands, abort, shutdown) travels on its own
        # sockets so that input_sockets keeps a single writer -- see
        # _send_request. These have several writer threads and so do need
        # serializing, but none of them runs per request.
        self.control_sockets = []
        self.control_identities = []
        self._control_send_lock = Lock()
        # dp_rank -> newest metrics snapshot, refreshed by the output threads
        # from EngineCore's own periodic push. Read directly by the exporter, so
        # scraping costs no round trip and cannot time out.
        self.latest_metrics: dict[int, dict] = {}

    def _start_distributed_store(
        self, config: Config, *, multinode: bool = False
    ) -> None:
        """Bind the actual rendezvous server before publishing its port to workers.

        Also names the server (`server_instance_id`), which every engine of it
        copies from `config`.
        """
        from torch.distributed import TCPStore

        pc = config.parallel_config
        pc.server_instance_id = uuid.uuid4().hex[:12]
        if multinode and pc.data_parallel_base_port == 0:
            raise ValueError(
                "Multi-node DP or TP requires the same nonzero "
                "--data-parallel-base-port (or ATOM_DP_BASE_PORT) on every node."
            )
        if not multinode or pc.data_parallel_rank == 0:
            store = TCPStore(
                pc.data_parallel_master_ip,
                pc.data_parallel_base_port,
                is_master=True,
                wait_for_workers=False,
            )
            self._distributed_stores.append(store)
            pc.data_parallel_base_port = store.port
            logger.info(
                "%s: model-runner TCPStore listening on %s:%d",
                self.label,
                pc.data_parallel_master_ip,
                store.port,
            )
        pc._managed_distributed_store = True

    def __init__(self, config: Config):
        # `self.pp_size` is set by _init_shared_state below (every subclass
        # needs it); this local is just for the sizing checks before that call.
        pp_size = config.pipeline_parallel_size
        pc = config.parallel_config
        multinode = pc.is_multinode_dp
        if multinode and pp_size > 1:
            raise ValueError(
                "Multi-node data parallelism combined with pipeline "
                "parallelism (pipeline_parallel_size > 1) is not supported: "
                "the engine index space folds PP stages into DP ranks, and the "
                "two mappings have not been reconciled across nodes."
            )

        rank_assignments = layout_engines(config)
        local_engine_count = len(rank_assignments) * pp_size

        global_engine_count = (
            config.parallel_config.data_parallel_size * pp_size
            if not config.enable_dp_attention
            else config.parallel_config.data_parallel_size
        )
        # Global DP rank 0's node owns the router; the others only host engines.
        self.is_coordinator = not multinode or pc.data_parallel_rank == 0
        socket_plan = (
            build_internode_dp_socket_plan(
                engine_count=global_engine_count,
                master_port=pc.data_parallel_master_port,
            )
            if multinode
            else None
        )

        # Inter-stage ZMQ channels (head<->downstream metadata, last->head
        # tokens), shared across the single dp group. PP+DP would need per-group
        # sets — deferred with the assertion above. Not shared state: only this
        # class's spawn loop reads them.
        self.pp_meta_addrs = []
        self.pp_token_addr = ""
        self.pp_kv_status_addr = ""
        if pp_size > 1:
            self.pp_meta_addrs = [get_open_zmq_ipc_path() for _ in range(pp_size)]
            self.pp_token_addr = get_open_zmq_ipc_path()
            self.pp_kv_status_addr = get_open_zmq_ipc_path()

        self._init_shared_state(
            config,
            label="Engine Core Mgr",
            local_engine_count=local_engine_count,
            global_engine_count=global_engine_count,
        )

        import torch

        if torch.multiprocessing.get_start_method(allow_none=True) is None:
            torch.multiprocessing.set_start_method("spawn", force=False)

        processes_info = []
        local_dp_ranks = []

        try:
            self._start_distributed_store(
                config, multinode=multinode or config.is_multinode_tp
            )
            for engine_index in range(self.local_engine_count):
                assignment_index = engine_index // self.pp_size
                dp_rank, local_dp_rank = rank_assignments[assignment_index]
                pp_rank = engine_index % self.pp_size
                logger.info(
                    f"{self.label}: Creating EngineCore engine {engine_index}"
                    f" (global dp={dp_rank}, local dp={local_dp_rank}, "
                    f"pp={pp_rank}) of {self.local_engine_count}"
                )

                rank_config = engine_config(config, dp_rank, local_dp_rank, pp_rank)
                if self.pp_size > 1:
                    rank_config.parallel_config.pp_meta_addrs = self.pp_meta_addrs
                    rank_config.parallel_config.pp_token_addr = self.pp_token_addr
                    rank_config.parallel_config.pp_kv_status_addr = (
                        self.pp_kv_status_addr
                    )

                if socket_plan is not None:
                    plan = socket_plan[dp_rank]
                    ip = config.parallel_config.data_parallel_master_ip
                    engine_addresses = {
                        "input_address": f"tcp://{ip}:{plan.input_port}",
                        "output_address": f"tcp://{ip}:{plan.output_port}",
                        "control_address": f"tcp://{ip}:{plan.control_port}",
                    }
                else:
                    engine_addresses = None

                engine_core_process, addresses, local_dp_rank = launch_engine_core(
                    rank_config, dp_rank, local_dp_rank, addresses=engine_addresses
                )

                processes_info.append(
                    {
                        "process": engine_core_process,
                        "addresses": addresses,
                        "dp_rank": dp_rank,
                        "config": rank_config,
                    }
                )
                local_dp_ranks.append(local_dp_rank)

            try:
                # No visible-device mask is published here. Device placement is
                # owned by ModelRunner._setup_device_and_distributed (by default
                # init_model_env in model_setup.py; the rollout runner overrides
                # it), which selects an ABSOLUTE cuda:{local_dp_rank*tp_size+rank}.
                # Masking the child as well would renumber its devices and compound
                # the two offsets -- see set_device_control_env_var's docstring.
                for info, local_dp_rank in zip(processes_info, local_dp_ranks):
                    dp_rank = info["dp_rank"]
                    logger.info(
                        f"{self.label}: Starting EngineCore for DP rank "
                        f"{dp_rank}/{self.global_engine_count}"
                    )
                    info["process"].start()
                    self.engine_core_processes.append(info["process"])

                if not self.is_coordinator:
                    # A worker node hosts engines but owns no router: the
                    # coordinator binds every socket. Wait for the children and
                    # return -- raising here would be caught by the enclosing
                    # handler and reported as a startup failure.
                    logger.info(
                        f"{self.label}: worker node for global DP ranks "
                        f"{[i['dp_rank'] for i in processes_info]}; "
                        f"coordinator at "
                        f"{config.parallel_config.data_parallel_master_ip}"
                    )
                    self._finalizer = weakref.finalize(self, self.close)
                    self.async_output_queue = None
                    self._output_handler_task = None
                    self._asyncio_mode = False
                    for proc in self.engine_core_processes:
                        proc.join()
                    return

                if socket_plan is not None:
                    bind_addresses = [
                        {
                            "input_address": f"tcp://0.0.0.0:{p.input_port}",
                            "output_address": f"tcp://0.0.0.0:{p.output_port}",
                            "control_address": f"tcp://0.0.0.0:{p.control_port}",
                        }
                        for p in socket_plan
                    ]
                else:
                    bind_addresses = [info["addresses"] for info in processes_info]

                for addresses in bind_addresses:
                    input_socket = make_zmq_socket(
                        self.ctx, addresses["input_address"], zmq.ROUTER, bind=True
                    )
                    identity, _ = input_socket.recv_multipart()
                    self.input_sockets.append(input_socket)
                    self.engine_core_identities.append(identity)

                    control_socket = make_zmq_socket(
                        self.ctx, addresses["control_address"], zmq.ROUTER, bind=True
                    )
                    control_identity, _ = control_socket.recv_multipart()
                    self.control_sockets.append(control_socket)
                    self.control_identities.append(control_identity)

                    # PULL always binds; the engine's PUSH always connects.
                    # True for ipc:// and tcp:// alike -- the transport
                    # difference is carried by the address (the engine gets
                    # tcp://<master_ip>:port, we bind tcp://0.0.0.0:port).
                    output_socket = make_zmq_socket(
                        self.ctx,
                        addresses["output_address"],
                        zmq.PULL,
                        bind=True,
                    )
                    self.output_sockets.append(output_socket)
                    self.shutdown_paths.append(get_open_zmq_inproc_path())

                self._wait_for_all_ready_signals()
                logger.info(
                    f"{self.label}: All EngineCores are fully initialized and ready"
                )

                for dp_rank in range(len(self.output_sockets)):
                    output_thread = self._create_output_thread(
                        dp_rank,
                        self.output_sockets[dp_rank],
                        self.shutdown_paths[dp_rank],
                    )
                    output_thread.start()
                    self.output_threads.append(output_thread)

            finally:
                # A worker node reaches this `finally` via its normal early
                # return above, with its children already joined and dead.
                # The liveness check does not apply to it -- dead children are
                # expected, not a startup failure.
                if self.is_coordinator and self.finished_procs():
                    logger.error(
                        f"{self.label}: Some processes failed to start, shutting down all"
                    )
                    self.close()
                    raise RuntimeError("Failed to start all EngineCore processes")

        except Exception as e:
            logger.error(
                f"{self.label}: Failed to initialize all EngineCores, cleaning up: {e}"
            )
            self.close()
            raise

        logger.info(
            f"{self.label}: All {len(self.output_sockets)} EngineCores initialized and ready"
        )
        self._finalizer = weakref.finalize(self, self.close)
        self.async_output_queue = asyncio.Queue() if config.asyncio_mode else None
        self._output_handler_task = None
        self._asyncio_mode = config.asyncio_mode

    def _record_ready_payload(self, data) -> None:
        """Fold one rank's READY facts into the manager's view of capacity,
        and of the weight syncs some engine cannot take."""
        if not data:
            return
        for feature, reason in data.get("weight_syncs_unavailable", {}).items():
            self._weight_syncs_unavailable.setdefault(feature, reason)
        reported = data.get("max_pool_tokens")
        if reported is None:
            return
        if self.max_pool_tokens is None:
            self.max_pool_tokens = reported
        else:
            self.max_pool_tokens = min(self.max_pool_tokens, reported)

    def _wait_for_all_ready_signals(self):
        """Wait for READY signals from all DP ranks in parallel (no timeout)."""
        poller = zmq.Poller()
        for dp_rank, output_socket in enumerate(self.output_sockets):
            poller.register(output_socket, zmq.POLLIN)

        engine_count = len(self.output_sockets)
        ready_received = [False] * engine_count
        remaining = engine_count

        while remaining > 0:
            socks = poller.poll()  # Wait indefinitely
            if not socks:
                continue

            for socket, _ in socks:
                # Find which DP rank this socket belongs to
                dp_rank = self.output_sockets.index(socket)
                if ready_received[dp_rank]:
                    continue

                obj = socket.recv(copy=False)
                request_type, data = pickle.loads(obj)

                if request_type == EngineCoreRequestType.READY:
                    logger.info(
                        f"{self.label}: DP rank {dp_rank} is fully initialized and ready"
                    )
                    self._record_ready_payload(data)
                    ready_received[dp_rank] = True
                    remaining -= 1
                elif request_type == EngineCoreRequestType.SHUTDOWN:
                    raise RuntimeError(
                        f"{self.label}: Received unexpected SHUTDOWN signal from DP rank {dp_rank} during initialization"
                    )
                else:
                    raise RuntimeError(
                        f"{self.label}: Expected READY signal from DP rank {dp_rank}, but got {request_type}"
                    )

    def _create_output_thread(
        self, dp_rank: int, output_socket: zmq.Socket, shutdown_path: str
    ) -> Thread:
        def process_outputs_socket():
            assert isinstance(output_socket, zmq.Socket)
            shutdown_socket = self.ctx.socket(zmq.PAIR)
            try:
                shutdown_socket.bind(shutdown_path)
                poller = zmq.Poller()
                poller.register(shutdown_socket, zmq.POLLIN)
                poller.register(output_socket, zmq.POLLIN)
                logger.debug(f"{self.label} (DP {dp_rank}): output thread started")
                while True:
                    socks = poller.poll()
                    if not socks:
                        continue
                    if len(socks) == 2 or socks[0][0] == shutdown_socket:
                        # shutdown signal, exit thread.
                        logger.debug(
                            f"{self.label} (DP {dp_rank}): output thread receive shutdown signal"
                        )
                        break

                    obj = output_socket.recv(copy=False)
                    try:
                        request_type, data = pickle.loads(obj)
                    except Exception:
                        # Every request on this DP rank waits on this thread,
                        # so one message it cannot decode must not end it.
                        logger.exception(
                            f"{self.label} (DP {dp_rank}): dropping an engine "
                            f"message that cannot be decoded"
                        )
                        continue
                    if request_type == EngineCoreRequestType.SHUTDOWN:
                        self._engine_failed.set()
                        logger.debug(
                            f"{self.label} (DP {dp_rank}): output thread receive SHUTDOWN request"
                        )
                        self._shutdown_engine_core_rank(dp_rank)
                        break
                    elif request_type == EngineCoreRequestType.STREAM:
                        stream_outputs = data  # List of (seq_id, RequestOutput) tuples
                        logger.debug(
                            f"{self.label}: Received STREAM message with {len(stream_outputs)} outputs"
                        )
                        # Delivered only through the per-seq callbacks below.
                        # These also used to go onto stream_outputs_queue,
                        # which nothing ever read, so every RequestOutput
                        # stayed reachable for the life of the process and
                        # made each gen-2 GC pass progressively slower.
                        #
                        # The f-strings below are built by the caller before
                        # logger.debug() can drop them, so check the level
                        # once per step rather than twice per chunk.
                        dbg = logger.isEnabledFor(logging.DEBUG)
                        for seq_id, request_output in stream_outputs:
                            # A sampled token means this sequence's prompt
                            # prefill has completed. Keep the request count
                            # charged for decode pressure, but stop advertising
                            # its prompt as queued prefill.
                            if request_output.output_tokens:
                                self._mark_seq_prefill_complete(seq_id)
                            callback = self._seq_id_to_callback.get(seq_id)
                            if dbg:
                                logger.debug(
                                    f"{self.label}: seq_id={seq_id}, callback={'found' if callback is not None else 'NOT FOUND'}, tokens={request_output.output_tokens}"
                                )
                            if callback is not None:
                                try:
                                    callback(request_output)
                                    if dbg:
                                        logger.debug(
                                            f"{self.label}: Successfully called callback for seq_id={seq_id}"
                                        )
                                except Exception as e:
                                    logger.warning(
                                        f"Error calling stream_callback for sequence {seq_id}: {e}",
                                        exc_info=True,
                                    )
                            if request_output.finished:
                                self._seq_id_to_callback.pop(seq_id, None)
                                # The router is released by the finished
                                # sequence (`_release_terminal_seq`), which
                                # knows whether its prefill completed.
                                self._release_load(seq_id)
                                if dbg:
                                    logger.debug(
                                        f"{self.label}: Cleaned up callback for finished sequence {seq_id}"
                                    )
                        # Batched stream dispatch: the per-seq callbacks only buffer
                        # their chunks into a thread-local; flush the whole step's
                        # buffer into the per-request stream collectors now (one
                        # call_soon_threadsafe per loop). Resolved lazily by the API
                        # server to avoid the api_server <-> engine_core_mgr import
                        # cycle. No-op when no streaming request is in flight.
                        if self._flush_stream_batch_fn is not None:
                            try:
                                self._flush_stream_batch_fn()
                            except Exception as e:
                                logger.warning(
                                    f"{self.label}: flush_stream_batch failed: {e}",
                                    exc_info=True,
                                )
                    elif request_type == EngineCoreRequestType.METRICS:
                        self.latest_metrics[dp_rank] = data
                    elif (
                        request_type == EngineCoreRequestType.PREFILL_BACKLOG
                        and self._backlog is not None
                    ):
                        with self._lb_lock:
                            self._backlog.on_report(dp_rank, *data)
                        self._flush_credit_updates()
                    elif request_type == EngineCoreRequestType.DP_REUSE:
                        with self._lb_lock:
                            self._note_dp_reuse_locked(data)
                    elif request_type == EngineCoreRequestType.UTILITY_RESPONSE:
                        self._route_utility_response(dp_rank, data)
                    elif request_type == EngineCoreRequestType.ADD:
                        # logger.info(f"Engine core output sequence id: {seq.id}")
                        seqs = data
                        # Offline (non-streaming) completions arrive here as
                        # finished sequences; release their in-flight DP load.
                        #
                        # So do sequences the scheduler rejected before they
                        # ever ran (`_unschedulable_reason`, abort-while-waiting)
                        # — those never reach `postprocess`, so no STREAM chunk
                        # is ever built for them. An online client is still
                        # holding a callback and would wait forever, so the
                        # terminal output it is owed has to be raised here.
                        # A request the server ended itself (`server_abort`)
                        # may have streamed, and gets its terminal output here
                        # too. Anything else delivered through STREAM has had its
                        # callback popped by then (STREAM is enqueued ahead of
                        # the finished-seq list and this socket is FIFO), so a
                        # normal completion finds nothing to do below.
                        delivered = False
                        for seq in seqs:
                            delivered |= self._deliver_terminal_output(seq)
                            self._release_terminal_seq(seq)
                        if delivered and self._flush_stream_batch_fn is not None:
                            # The callbacks above only buffer into a thread-local;
                            # without this flush the chunk never reaches the
                            # request's collector and the client still hangs.
                            try:
                                self._flush_stream_batch_fn()
                            except Exception as e:
                                logger.warning(
                                    f"{self.label}: flush_stream_batch failed: {e}",
                                    exc_info=True,
                                )
                        if self.keep_finished_outputs:
                            self.outputs_queue.put_nowait(seqs)
                        # These completions freed slots on their ranks — re-feed
                        # from the pending pool so a fast rank never drains to
                        # empty while peers still have work. No-op when
                        # ATOM_DP_DISPATCH_DEPTH is unset (legacy spray path).
                        if getattr(self, "_bp_depth", 0) > 0 and self._bp_pending:
                            self._bp_dispatch_or_refill(raise_on_error=False)
            finally:
                # Close sockets.
                shutdown_socket.close(linger=0)
                output_socket.close(linger=0)

        return Thread(
            target=process_outputs_socket,
            name=f"EngineCoreOutputThread-DP{dp_rank}",
            daemon=True,
        )

    def _ensure_output_handler_task(self):
        if self._asyncio_mode and self._output_handler_task is None:
            try:
                loop = asyncio.get_running_loop()
                self._output_handler_task = loop.create_task(
                    self._async_output_handler()
                )
            except RuntimeError:
                # If no running event loop, try to get/create one
                loop = asyncio.get_event_loop()
                if loop.is_running():
                    self._output_handler_task = loop.create_task(
                        self._async_output_handler()
                    )
                else:
                    raise RuntimeError(
                        "CoreManager with asyncio_mode requires a running event loop"
                    )

    async def _async_output_handler(self):
        loop = asyncio.get_event_loop()
        while True:
            # Use run_in_executor to avoid blocking event loop
            seqs = await loop.run_in_executor(None, self.outputs_queue.get)
            if isinstance(seqs, BaseException):
                await self.async_output_queue.put(seqs)
                break
            await self.async_output_queue.put(seqs)

    async def get_output_async(self) -> list[Sequence]:
        if not self.async_output_queue:
            raise RuntimeError("Engine async mode not enabled")

        # Ensure output handler task is started
        self._ensure_output_handler_task()

        seqs = await self.async_output_queue.get()
        if isinstance(seqs, BaseException):
            raise seqs
        return seqs

    def close(self):
        if self._closed:
            return
        self._closed = True

        logger.info(
            f"{self.label}: Shutting down {len(self.input_sockets)} EngineCores"
        )

        for dp_rank in range(len(self.input_sockets)):
            self._shutdown_engine_core_rank(dp_rank)

        for input_socket in self.input_sockets:
            if not input_socket.closed:
                input_socket.close()

        for control_socket in self.control_sockets:
            if not control_socket.closed:
                control_socket.close()

        for shutdown_path in self.shutdown_paths:
            if shutdown_path:
                try:
                    with self.ctx.socket(zmq.PAIR) as shutdown_sender:
                        shutdown_sender.connect(shutdown_path)
                        shutdown_sender.send(b"")
                except (OSError, zmq.ZMQError) as e:
                    logger.debug(f"{self.label}: Error sending shutdown signal: {e}")

        for thread in self.output_threads:
            if thread and thread.is_alive():
                thread.join(timeout=0.5)

        # Wait for EngineCore processes to exit gracefully.
        # Use a single deadline so all processes share the grace period
        # instead of sequential per-process timeouts.  This prevents early
        # process exits from destroying the NCCL TCPStore while later
        # processes' HeartbeatMonitor threads still depend on it.
        import time

        deadline = time.monotonic() + envs.ATOM_SHUTDOWN_TIMEOUT_S
        for proc in self.engine_core_processes:
            if proc is not None and proc.is_alive():
                remaining = max(deadline - time.monotonic(), 0)
                proc.join(timeout=remaining)

        # Terminate any that are still alive.
        for proc in self.engine_core_processes:
            if proc is not None and proc.is_alive():
                proc.terminate()
        for proc in self.engine_core_processes:
            if proc is not None and proc.is_alive():
                proc.join(timeout=1)

        # Final join + close to release sentinel semaphores
        for proc in self.engine_core_processes:
            if proc is not None:
                if proc.is_alive():
                    proc.kill()
                proc.join(timeout=1)
                try:
                    proc.close()
                except (ValueError, OSError):
                    pass

        # Release the rendezvous server after stopping the local engine processes.
        self._distributed_stores.clear()
        logger.info(f"{self.label}: All EngineCores shut down")

    def _send_request(self, dp_rank: int, payload: bytes) -> None:
        """Send one already-pickled request to an engine core. Hot path.

        Every ``input_sockets`` write goes through here and holds
        ``_input_send_lock``. Two caller classes share the socket: the request
        thread (``add_request``: the API server's event loop online, the
        caller's thread offline) and the per-rank output threads (backpressure
        refill when ``ATOM_DP_DISPATCH_DEPTH`` > 0). A ZMQ socket is not
        thread-safe: unserialized ``send_multipart`` calls interleave frames,
        the DEALER reads a routing identity where a payload should be, and its
        input thread dies on ``UnpicklingError``. Nothing recovers from that.

        Refill sends the same ADD payload as the request thread, so it reuses
        this socket under the lock. A second ROUTER would need another
        engine-side reader for the same queue. Utility commands, abort, and
        shutdown stay on :meth:`_send_control`, which is why control has its
        own socket. Never send to ``input_sockets`` from anywhere but here.
        The lock is uncontended when backpressure is off.
        """
        with self._input_send_lock:
            self.input_sockets[dp_rank].send_multipart(
                [self.engine_core_identities[dp_rank], payload], copy=False
            )

    def _send_control(self, dp_rank: int, payload: bytes, copy: bool = False) -> None:
        """Send one already-pickled control message. Serialized, never hot.

        Writers here are the event loop (abort, the /debug/* endpoints) and the
        per-rank output threads (shutdown), so this does need a lock -- but none
        of them runs per request, so its cost never lands on admission.
        """
        with self._control_send_lock:
            self.control_sockets[dp_rank].send_multipart(
                [self.control_identities[dp_rank], payload], copy=copy
            )

    def add_request(self, seqs: list[Sequence]):
        structured = [seq for seq in seqs if is_structured(seq)]
        if structured:
            try:
                if self.structured_request_prepare is None:
                    raise ValueError("Structured output requires engine admission")
                self.structured_request_prepare(structured)
                self._add_prepared_requests(seqs)
            except BaseException:
                self._release_constraints(structured)
                raise
        else:
            self._add_prepared_requests(seqs)

    def _release_constraints(self, seqs):
        # The submitted/finished sequences own the cleanup information. There
        # is no cross-thread registry: workers tolerate repeated releases.
        ids = [seq.id for seq in seqs if is_structured(seq)]
        if not ids:
            return
        try:
            # Never wait for an RPC reply on the output receiver thread.
            self.broadcast_utility_command("release_constraints", request_ids=ids)
        except Exception:
            # Cleanup must neither interrupt terminal delivery nor hide the
            # original admission failure. Worker teardown also frees state.
            logger.exception("%s: structured cleanup failed for %s", self.label, ids)

    def _add_prepared_requests(self, seqs: list[Sequence]):
        """The one routing path: register callbacks, then route.

        Subclasses do NOT override this. A subclass whose engines are laid out
        differently says so by narrowing ``_route_window`` (which indices may
        receive a request) and overriding ``_send_add_to_rank`` (how a chosen
        index is actually handed the batch). Everything between those two --
        hint validation, session affinity, load-aware placement, in-flight
        charging, rollback on a failed send, the per-add distribution log --
        is shared, because a second copy of it drifts from this one and the
        drift is invisible until a workload is slow for a reason nothing logs.
        """
        tracing.bind_sequences(seqs)
        logger.debug(
            f"{self.label}: Add request, sequence ids: {[seq.id for seq in seqs]}"
        )
        hints = None
        if self.pp_size == 1 and self._routable_engine_count > 1:
            # A bad rank hint refuses the batch before a callback is registered.
            hints = self._resolve_and_validate_hints(seqs)
        # Register callbacks before sending to engine core
        for seq in seqs:
            if seq.stream_callback is not None:
                self._seq_id_to_callback[seq.id] = seq.stream_callback
                seq.stream_callback = None
        lo, hi = self._route_window
        if self.pp_size > 1:
            # Pipeline parallel (dp=1): requests enter only at stage 0, which
            # drives the pipeline downstream.
            logger.debug(f"{self.label}: Add {len(seqs)} requests to PP head 0")
            try:
                self._send_request(0, _add_frame(seqs))
            except Exception:
                self._forget_callbacks(seqs)
                raise
            # The pipeline is one DP rank; D reaches every stage through
            # `remote_pp_size` (ATOM_PD_EARLY_HANDOFF).
            for seq in seqs:
                seq.pd_routed_dp_rank = 0
        elif hi - lo == 1:
            # One routable destination: nothing to balance, and charging load
            # against a rank that can never lose a comparison is pure overhead.
            # The window, not `_routable_engine_count`: under rapidserve that
            # counts every engine while only the decode slice may receive, and
            # the one destination is `lo`, which is not engine 0.
            logger.debug(f"{self.label}: Add {len(seqs)} requests to DP rank {lo}")
            try:
                self._send_add_to_rank(lo, seqs)
            except Exception:
                self._forget_callbacks(seqs)
                raise
            for seq in seqs:
                seq.pd_routed_dp_rank = lo
        else:
            self._dispatch_to_dp_ranks(seqs, hints)

    def _forget_callbacks(self, seqs) -> None:
        """Drop the stream callbacks of seqs no engine received: no terminal output
        would ever retire them."""
        for seq in seqs:
            self._seq_id_to_callback.pop(seq.id, None)

    def _build_prefix_router(self, config) -> PrefixSpreadRouter | None:
        """The `prefix_spread` or `share_cache` router, or None.

        None for another strategy, and when there is nothing to route: one
        DP rank, pipeline parallelism (requests enter at stage 0), and
        RapidServe. The strategy has no effect there, so its
        requirements are not enforced.
        """
        strategy = self._dp_lb_strategy
        if strategy == "prefix_spread":
            enabled = prefix_spread_enabled
        elif strategy == "share_cache":
            enabled = shared_prefix_routing_enabled
        else:
            return None
        if not enabled(config, routable_engines=self._routable_engine_count):
            return None
        if self._dp_session_affinity_enabled:
            # Both place every request by their own rule; a session pin
            # would undo every move.
            raise ValueError(
                f"--dp-load-balance {strategy} and ATOM_DP_SESSION_AFFINITY=1 "
                "are two routing policies; set only one"
            )
        if not (config.enable_prefix_caching and envs.ATOM_FRONTEND_PREFIX_HASH):
            # No prompt hash chain reaches the router: every request is
            # cold and goes to the lightest rank.
            raise ValueError(
                f"--dp-load-balance {strategy} needs --enable_prefix_caching "
                "and ATOM_FRONTEND_PREFIX_HASH=1 (the frontend prompt hash chain)"
            )
        tier = KVConnectorFactory.offload_tier(config)
        if not tier.loads:
            # No offload tier, but a pool the ranks share: a request placed
            # away from its prefix copies it from another rank's pool instead
            # of recomputing it.
            sharing = KVConnectorFactory.pool_sharing(config)
            if sharing and sharing.get("loads"):
                from atom.kv_transfer.offload.tier import OffloadTierProfile

                tier = OffloadTierProfile(
                    loads=True, min_load_tokens=0, load_chunk_tokens=1
                )
        if strategy == "prefix_spread":
            return PrefixSpreadRouter(
                envs.ATOM_DP_PREFIX_IDLE_TOKENS, tier, config.max_num_seqs
            )
        if not tier.loads:
            names = [name for name, _ in KVConnectorFactory.leaf_connectors(config)]
            shared = sorted(KVConnectorFactory.shared_offload_connectors())
            raise ValueError(
                "--dp-load-balance share_cache needs an offload tier every DP "
                f"rank shares and loads from ({', '.join(shared)}, kv_role "
                f"offload or kv_both); the KV connectors are {names!r}"
            )
        if (
            getattr(config, "dp_share_cache_lockstep", False)
            and disaggregated_kv_role(config) is None
            and tier.loading_tiers & LOCKSTEP_TIERS
        ):
            # Opt-in: the lockstep costs were fitted on an aggregated engine
            # (it runs both halves of a request) loading a Mooncake Store. An
            # offload tier alone is not P/D.
            return ShareCacheRouter(tier)
        return ShareCacheRouter(tier, backlog_req_equiv=self._dp_lb_req_equiv)

    @property
    def _route_window(self) -> tuple[int, int]:
        """Half-open ``[lo, hi)`` range of engine indices a request may route to.

        Every routing decision -- explicit hints, session affinity, load-aware
        placement -- is confined to this window, and the index it yields is an
        ABSOLUTE engine index, the same space ``_rank_reqs`` / ``_rank_tokens``
        and ``_send_request`` are indexed by. A plain manager routes to all of
        its engines; ``DisaggCoreManager`` narrows it to the decode slice,
        because its prefill indices are the other half of a pair rather than
        independent destinations.
        """
        return 0, self._routable_engine_count

    def _send_add_to_rank(self, dp_rank: int, rank_seqs: list[Sequence]) -> None:
        """Hand one chosen engine index its sub-batch.

        The seam a subclass overrides when "route to index i" means something
        other than one ADD to socket i.

        `_add_frame`, not a bare pickle: a request's shipped prompt hash chain
        (`ATOM_FRONTEND_PREFIX_HASH`) rides the ADD, and it is taken from the
        sequences here, so this must be the only place the frame is built for
        a given batch.
        """
        self._send_request(dp_rank, _add_frame(rank_seqs))

    @property
    def _routable_engine_count(self) -> int:
        """How many engine ranks this manager may route to.

        Equals ``global_engine_count``, which on a coordinator spans other
        nodes. Falls back to ``local_engine_count`` for callers that build the
        routing state by hand instead of through ``_init_shared_state`` --
        ``tests/test_dp_load_balance.py`` does exactly that, and single-node
        callers predate the global/local split, where the two are equal anyway.
        """
        return getattr(self, "global_engine_count", self.local_engine_count)

    def _resolve_and_validate_hints(self, seqs: list[Sequence]) -> list[int | None]:
        """Resolve every seq's explicit ``data_parallel_rank`` hint and validate
        the whole batch, once.

        Returns the per-seq resolved hint (an absolute engine index, or None
        for a load-balanced seq) so the dispatch loop can reuse it instead of
        calling getattr/int a second time per seq.

        ``data_parallel_rank`` is a caller-facing DP rank -- 0-based within the
        routable window -- so it is translated to an absolute engine index
        here, once, rather than by each consumer. On a plain manager the window
        starts at 0 and the translation is the identity.

        Validation runs BEFORE any load is charged so a bad hint in the middle
        of a batch cannot leave earlier siblings charged-but-undispatched (a
        permanent in-flight-load leak).
        """
        hints: list[int | None] = []
        lo, hi = self._route_window
        width = hi - lo
        for seq in seqs:
            raw = getattr(seq, "data_parallel_rank", None)
            hint = None if raw is None else int(raw)
            if hint is not None:
                if not 0 <= hint < width:
                    raise ValueError(
                        f"Invalid data_parallel_rank={hint}; routable_dp_ranks={width}"
                    )
                hint += lo
            hints.append(hint)
        return hints

    def _dispatch_to_dp_ranks(
        self, seqs: list[Sequence], hints: list[int | None] | None = None
    ) -> None:
        """Route a batch across DP ranks and send each rank its sub-batch.

        Honors an explicit ``data_parallel_rank`` hint; otherwise picks a rank
        via ``_select_dp_rank_locked`` (load-aware by default). Selection and the
        in-flight-load charge happen atomically under ``_lb_lock`` so a burst of
        requests spreads across ranks instead of all landing on the current
        minimum.

        Candidates come from ``_route_window`` and delivery goes through
        ``_send_add_to_rank``; ``dp_seqs`` stays indexed by absolute engine
        index so the charge, the rollback and the snapshot log all share one
        index space with ``_rank_reqs`` / ``_rank_tokens``.
        """
        # Resolve + validate all hints in one pass first — no charging until the
        # whole batch is known good, so a rejected batch never leaks partial
        # load. The resolved hints are reused in the loop below to avoid a second
        # getattr/int pass per seq.
        if hints is None:
            hints = self._resolve_and_validate_hints(seqs)

        # Backpressure (lazy) dispatch. Only an offline batch (see
        # ``offline_backpressure_batch``) of plain load-balanced seqs: no
        # explicit rank hints, no sticky sessions. Online API requests carry
        # no rank hint either, and must not wait in ``_bp_pending`` — abort
        # and the scheduler cannot see them there. Holding the offline batch
        # back makes every rank finish prefilling together, so the tail can
        # stay all-decode and on CUDA-graph replay. A prefill on any rank is
        # what takes the group off the graph; an idle dummy batch is not.
        if (
            getattr(self, "_bp_depth", 0) > 0
            and getattr(self, "_bp_offline_batch", False)
            and not self._get_dp_policy().stateful
            and all(h is None for h in hints)
        ):
            self._bp_dispatch_or_refill(new_seqs=seqs, raise_on_error=True)
            return

        # round_robin normally skips load bookkeeping. Session affinity still
        # needs queued-prefill counters even if the fallback strategy is RR.
        track_load = (
            self._dp_lb_strategy != "round_robin" or self._get_dp_policy().stateful
        )
        lo, hi = self._route_window
        engine_count = self._routable_engine_count
        dp_seqs = [[] for _ in range(engine_count)]
        reqs_snapshot = tokens_snapshot = None
        with self._lb_lock:
            for seq, hint in zip(seqs, hints):
                route = self._select_dp_rank_for_seq_locked(seq, hint, lo, hi)
                dp_rank = route.rank
                if track_load:
                    self._charge_seq_load_locked(seq, dp_rank, credit=route.credit)
                    if self._backlog is not None:
                        self._backlog.note_charged(
                            seq, dp_rank, self._seq_load[seq.id][2]
                        )
                dp_seqs[dp_rank].append(seq)
            # Copy the counters under the lock so the snapshot log below is a
            # consistent instant, not a torn read racing a release.
            if track_load:
                reqs_snapshot = list(self._rank_reqs)
                tokens_snapshot = list(self._rank_tokens)

        # Track which ranks were actually handed off, plus a compact per-rank
        # delta ("rankR:Nreq/Ttok") for the single summary log after the loop. If
        # a send fails partway, the seqs on the not-yet-dispatched ranks were
        # charged above but will never produce a finished output to release them,
        # so we roll back their in-flight load before propagating — otherwise
        # routing skews forever.
        dispatched = [False] * engine_count
        added = []
        try:
            for dp_rank, rank_seqs in enumerate(dp_seqs):
                if not rank_seqs:
                    continue
                # Through the seam, not `_send_request` directly: "route to
                # index i" means one ADD to socket i for a plain manager and a
                # fan-out to both members of pair i under rapidserve, and the
                # frame is built inside it so the shipped chains are taken once.
                if self._backlog is None:
                    self._send_add_to_rank(dp_rank, rank_seqs)
                    dispatched[dp_rank] = True
                else:
                    # The ledger counts seqs in the order the rank ingests
                    # them, so the send and its accounting are one step.
                    # _send_request takes its own socket lock; neither lock is
                    # acquired while holding _lb_lock in the selection phase.
                    with self._dispatch_send_lock:
                        self._send_add_to_rank(dp_rank, rank_seqs)
                        dispatched[dp_rank] = True
                        with self._lb_lock:
                            self._backlog.note_sent(dp_rank, rank_seqs, self._seq_load)
                        self._flush_credit_updates()
                # After the frame is pickled: the rank's own copy never sees it.
                # ATOM_PD_EARLY_HANDOFF answers the router with this rank.
                for seq in rank_seqs:
                    seq.pd_routed_dp_rank = dp_rank
                batch_prefill_tokens = sum(
                    int(getattr(seq, "num_prompt_tokens", 0) or 0) for seq in rank_seqs
                )
                added.append(
                    f"rank{dp_rank}: {len(rank_seqs)} req / {batch_prefill_tokens} tok"
                )
        except Exception:
            # Roll back only ranks we never handed off. _release_seq is
            # idempotent (pops from _seq_load), so even if a failing send had
            # already delivered its frames and the engine finished + released
            # those seqs on an output thread, this rollback cannot double-count:
            # whichever release runs first wins, the other is a no-op.
            for dp_rank, rank_seqs in enumerate(dp_seqs):
                if rank_seqs and not dispatched[dp_rank]:
                    self._forget_callbacks(rank_seqs)
                    if track_load:
                        for seq in rank_seqs:
                            self._release_seq(seq.id)
            raise

        # One line per add: the per-rank delta this add placed, plus (for the
        # load-aware strategies) the resulting in-flight distribution across all
        # ranks, so a single grep shows both what changed and how balanced it is.
        if reqs_snapshot is not None:
            backlog = ""
            if self._backlog is not None:
                with self._lb_lock:
                    backlog = f" rank_backlog={self._backlog_effective_tokens_locked()}"
            logger.info(
                "%s: add %s | in-flight reqs=%s queued_prefill_tokens=%s%s",
                self.label,
                ", ".join(added),
                reqs_snapshot,
                tokens_snapshot,
                backlog,
            )
        else:
            logger.info("%s: add %s", self.label, ", ".join(added))

    def _drain_pending_locked(self) -> list[tuple[int, list]]:
        """Release pending seqs up to the per-rank depth cap. Hold _lb_lock.

        Fills the lightest rank first (fewest in-flight requests), charging each
        seq as it goes, until every rank is at the cap or the pending pool is
        empty. Balancing on request count keeps the lockstep DP ranks in phase.
        ``round_robin`` and ``least_tokens`` are not consulted here; init warns
        when one of those is configured alongside a positive depth. The cap
        leaves work queued so a fast rank can be re-fed on its next completion
        instead of draining to empty. Returns per-rank sub-batches to send
        after the lock is dropped (ZMQ sends must not hold ``_lb_lock``).
        """
        n = self._routable_engine_count
        batches: list[list] = [[] for _ in range(n)]
        while self._bp_pending:
            # Lightest rank by (in-flight reqs, rank) for a stable tie-break.
            best = min(range(n), key=lambda r: (self._rank_reqs[r], r))
            if self._rank_reqs[best] >= self._bp_depth:
                break  # every rank is at/above the cap; hold the rest.
            seq = self._bp_pending.popleft()
            self._charge_seq_load_locked(seq, best)
            batches[best].append(seq)
        return [(r, s) for r, s in enumerate(batches) if s]

    def _bp_dispatch_or_refill(self, new_seqs=None, raise_on_error: bool = False):
        """Backpressure dispatch: enqueue, then top ranks up to the cap.

        Called both on add (``new_seqs`` set, request thread) and after each
        completion (``new_seqs`` None, per-rank output thread) to re-feed the
        rank that just freed a slot. Charging happens under ``_lb_lock``; the
        actual ZMQ sends happen after the lock is dropped.

        Every rank in this batch is attempted. A rank whose send fails has its
        charge released and its seqs put back at the head of ``_bp_pending``,
        so a later rank is not left charged-but-unsent and a seq is never
        dropped. On the add path the error is re-raised and refills are paused,
        so those seqs are not dispatched after the caller has already failed
        the run. On the completion path the error is logged and the next
        completion retries; if nothing is left in flight to retry, the run
        fails through ``outputs_queue`` instead of spinning in ``generate``.
        """
        with self._lb_lock:
            # A failed add paused refills. A new add (new_seqs) is a later
            # admission and may proceed; reset_dp_router clears the pause.
            if new_seqs is None and getattr(self, "_bp_dispatch_paused", False):
                return
            if new_seqs:
                self._bp_pending.extend(new_seqs)
            sends = self._drain_pending_locked()
        if not sends:
            return
        added = []
        failed: list[tuple[int, list]] = []
        send_error: Exception | None = None
        for dp_rank, rank_seqs in sends:
            try:
                self._send_request(
                    dp_rank, pickle.dumps((EngineCoreRequestType.ADD, rank_seqs))
                )
                added.append(f"rank{dp_rank}: {len(rank_seqs)} req")
            except Exception as exc:
                logger.exception(
                    "%s: backpressure send to rank%d failed; re-queued %d seq(s)",
                    self.label,
                    dp_rank,
                    len(rank_seqs),
                )
                failed.append((dp_rank, rank_seqs))
                send_error = exc
        stalled = self._bp_requeue_unsent(failed, pause_always=raise_on_error)
        if send_error is not None and raise_on_error:
            raise send_error
        if stalled:
            self._bp_fail_stalled_run()
        if added:
            with self._lb_lock:
                reqs_snapshot = list(self._rank_reqs)
                pending = len(self._bp_pending)
            logger.debug(
                "%s: bp-dispatch %s | in-flight reqs=%s pending=%d",
                self.label,
                ", ".join(added),
                reqs_snapshot,
                pending,
            )

    def _bp_requeue_unsent(
        self, failed: list[tuple[int, list]], *, pause_always: bool
    ) -> bool:
        """Release unsent charges and put those seqs back at the head.

        ``extendleft(reversed(...))`` restores each rank's seq order. Failed
        ranks are put back from last to first so the earliest rank ends up at
        the head, ahead of anything the drain had not popped yet. Returns
        whether the pool is non-empty and no rank is in flight. An add-path
        failure pauses refills even when some ranks were sent, so their later
        completions cannot drain a batch the caller already saw fail. A refill
        failure pauses only when nothing is left in flight to retry. Caller
        must not hold ``_lb_lock``.
        """
        if not failed:
            return False
        with self._lb_lock:
            for _rank, rank_seqs in reversed(failed):
                for seq in rank_seqs:
                    self._release_seq_locked(seq.id)
                self._bp_pending.extendleft(reversed(rank_seqs))
            stalled = sum(self._rank_reqs) == 0 and bool(self._bp_pending)
            if pause_always or stalled:
                self._bp_dispatch_paused = True
        self._flush_credit_updates()
        return stalled

    def _bp_fail_stalled_run(self) -> None:
        """Fail ``generate`` when a refill cannot send and nothing will retry.

        ``LLMEngine.generate`` waits while the engine is alive and any request
        is unfinished. A dropped seq never finishes, so that wait never ends.
        The seqs are still in ``_bp_pending``; this only surfaces the error.
        A pending seq with a stream callback is not reading that queue, so it
        is taken out and ended through its callback, as abort does.
        """
        with self._lb_lock:
            waiting = [s for s in self._bp_pending if s.id in self._seq_id_to_callback]
            for seq in waiting:
                self._bp_pending.remove(seq)
        delivered = False
        for seq in waiting:
            if not getattr(seq, "leave_reason", None):
                seq.leave_reason = "aborted"
            delivered |= self._deliver_terminal_output(seq)
        if delivered and self._flush_stream_batch_fn is not None:
            try:
                self._flush_stream_batch_fn()
            except Exception as e:  # noqa: BLE001 - the error below must still go out
                logger.warning("%s: flush_stream_batch failed: %s", self.label, e)
        pending = len(getattr(self, "_bp_pending", ()))
        logger.error(
            "%s: backpressure send failed with nothing in flight; "
            "%d request(s) still pending",
            self.label,
            pending,
        )
        outputs = getattr(self, "outputs_queue", None)
        if outputs is None:
            return
        outputs.put(
            RuntimeError(
                f"{self.label}: backpressure send failed and no rank is in "
                f"flight; {pending} request(s) were not dispatched"
            )
        )

    def _select_dp_rank_locked(
        self, lo: int = 0, hi: int | None = None, *, strategy: str | None = None
    ) -> int:
        """Pick a DP engine rank for a new request. Caller must hold _lb_lock.

        `lo`/`hi` bound the candidate range (default: all engines). Disagg uses
        them to select among the decode ranks only — its engine list starts with
        the prefill process at index 0, which must never be chosen as a target.

        - "round_robin": load-agnostic rotation.
        - "least_requests" (default): fewest in-flight requests, ties broken by
          the lighter in-flight prompt-token load. Request count keeps the
          lockstep DP ranks in phase; the token tie-break packs pending prefill
          work evenly across the equal-request ranks.
        - "least_tokens" and cold "prefix_spread" / "share_cache": lowest combined load
          ``tokens + req_equiv * reqs``
          (prefill pressure + decode-slot pressure).

        Fully-tied ranks are resolved by a rotating cursor so selection does not
        always fall on rank 0. See docs/distributed_guide.md for the rationale.
        """
        hi = self._routable_engine_count if hi is None else hi
        n = hi - lo
        strategy = self._dp_lb_strategy if strategy is None else strategy
        if strategy == "round_robin":
            dp_rank = lo + (self._rank_rotation_cursor % n)
            self._rank_rotation_cursor += 1
            return dp_rank

        # argmin over per-rank load, scanned from a rotating start offset so a run
        # of fully-equal ranks spreads evenly. Scores are computed inline (no
        # intermediate list) — the loop reads the counters directly.
        least_requests = strategy == "least_requests"
        if strategy not in (
            "least_requests",
            "least_tokens",
            "prefix_spread",
            "share_cache",
        ):
            raise ValueError(f"Unknown DP load-balancing strategy {strategy!r}")
        best_rank = lo
        best_score = None
        offset = self._rank_rotation_cursor % n
        for i in range(n):
            r = lo + ((offset + i) % n)
            if least_requests:
                # Lexicographic (request count, prompt-token load): tuples compare
                # element-wise, so tokens only decide among request-count ties.
                score = (self._rank_reqs[r], self._rank_tokens[r])
            else:  # least_tokens, or a prefix policy's cold placement
                score = self._rank_load(r)
            if best_score is None or score < best_score:
                best_score = score
                best_rank = r
        self._rank_rotation_cursor += 1
        return best_rank

    def _rank_load(self, rank: int) -> int:
        """The `least_tokens` score: queued prefill plus decode slots."""
        return self._rank_tokens[rank] + self._dp_lb_req_equiv * self._rank_reqs[rank]

    def _stable_session_rank(
        self, session_id: str, lo: int = 0, hi: int | None = None
    ) -> int:
        """Map a session to a stable rank with rendezvous hashing.

        Python's built-in ``hash`` is process-randomized, so it cannot define
        cache ownership. Rendezvous hashing is deterministic and, unlike a
        simple modulo, remaps only sessions owned by a rank that is added or
        removed. The DP width is tiny, and this runs only once per new session.

        ``lo``/``hi`` bound the candidate range, as in ``_select_dp_rank_locked``.
        """
        hi = self._routable_engine_count if hi is None else hi
        session_key = str(session_id).encode("utf-8")
        best_rank = lo
        best_score = -1
        for rank in range(lo, hi):
            digest = hashlib.blake2b(
                session_key + rank.to_bytes(4, "little"), digest_size=8
            ).digest()
            score = int.from_bytes(digest, "little")
            if score > best_score:
                best_rank = rank
                best_score = score
        return best_rank

    def _select_new_session_rank_locked(
        self, session_id: str, lo: int = 0, hi: int | None = None
    ) -> int:
        """Place a new sticky session on the lightest DP rank.

        Existing sessions never call this function: locality wins once an
        owner has cache state.  Before that first placement there is no cache
        to preserve, so use estimated outstanding prefill debt plus the
        configured token-equivalent decode pressure.  Rendezvous hashing is
        only the deterministic tie-breaker; it must not override real load.

        ``lo``/``hi`` bound the candidate range, as in ``_select_dp_rank_locked``.
        """
        hi = self._routable_engine_count if hi is None else hi
        session_key = str(session_id).encode("utf-8")
        best_rank = lo
        best_load = None
        best_hash = -1
        for rank in range(lo, hi):
            load = self._rank_load(rank)
            tie_hash = int.from_bytes(
                hashlib.blake2b(
                    session_key + rank.to_bytes(4, "little"), digest_size=8
                ).digest(),
                "little",
            )
            if (
                best_load is None
                or load < best_load
                or (load == best_load and tie_hash > best_hash)
            ):
                best_rank = rank
                best_load = load
                best_hash = tie_hash
        return best_rank

    def _flush_credit_updates(self) -> None:
        """Send the successor credit corrections that are due, once, with no
        lock held. A failed send is offered again at the next flush."""
        if self._backlog is None or not self._backlog.credit_updates:
            return
        with self._lb_lock:
            batches = self._backlog.take_credit_updates()
        for rank, updates in batches:
            try:
                self._send_request(
                    rank,
                    pickle.dumps((EngineCoreRequestType.DP_PREFIX_CREDIT, updates)),
                )
            except Exception:
                logger.exception(
                    "%s: successor credit update retained for retry on rank %d",
                    self.label,
                    rank,
                )
                with self._lb_lock:
                    self._backlog.unsend(updates)

    def _note_dp_reuse_locked(self, reports) -> None:
        """A rank's (seq id, prompt tokens reused) reports for requests placed
        on an estimated prefix; the router drops what the rank did not find."""
        router = self._prefix_router
        if router is None:
            return
        for seq_id, reused in reports:
            if router.note_reuse(seq_id, reused):
                self._dp_route_counters["share_cache_stale_total"] += 1

    def _backlog_effective_tokens_locked(self) -> list[int]:
        """Per rank, the prefill left that routing balances on."""
        return [
            self._backlog.tokens(r, self._rank_tokens[r])
            for r in range(self._routable_engine_count)
        ]

    def _record_dp_route_locked(self, decision: str, rank: int) -> int:
        """Account for one routing decision and return its target rank."""
        self._dp_route_counters[decision] += 1
        self._rank_routed_total[rank] += 1
        return rank

    def _get_dp_policy(self) -> LoadPolicy:
        """The configured placement policy; lifecycle calls share this object.

        Built against this manager's route window, not against engine 0..N:
        the policies pick a rank by calling back into `_select_dp_rank_locked`
        / `_select_new_session_rank_locked`, and under rapidserve only the
        decode slice may receive a request. The window is fixed for a
        manager's lifetime, so binding it once here is enough;
        `_select_dp_rank_for_seq_locked` still re-places an answer that falls
        outside it, which is what covers a policy's own remembered ranks.
        """
        policy = getattr(self, "_dp_policy", None)
        lo, hi = self._route_window
        router = self._prefix_router
        if router is not None:
            shared = isinstance(router, ShareCacheRouter)
            wanted = ShareCachePolicy if shared else PrefixPolicy
            if type(policy) is not wanted or policy.router is not router:
                policy = wanted(
                    router,
                    (
                        self._backlog_effective_tokens_locked
                        if shared
                        else lambda: self._rank_tokens
                    ),
                    lambda: self._rank_reqs,
                    self._rank_load,
                    lambda: self._select_dp_rank_locked(
                        lo, hi, strategy="least_tokens"
                    ),
                )
        elif self._dp_session_affinity_enabled:
            if not isinstance(policy, SessionPolicy):
                # Moving a session is worth it only where its history moves
                # along: the ranks share their pools, and a margin was set.
                margin = self._session_migrate_margin
                migrate = margin is not None
                policy = SessionPolicy(
                    lambda: self._select_dp_rank_locked(lo, hi),
                    lambda session_id: self._select_new_session_rank_locked(
                        session_id, lo, hi
                    ),
                    self._dp_session_owners,
                    self._dp_session_prompt_tokens,
                    hi,
                    self._record_ignored_parent,
                    rank_reqs=(lambda: self._rank_reqs) if migrate else None,
                    margin=margin if migrate else 0.1,
                )
        elif policy is None or type(policy) is not LoadPolicy:
            policy = LoadPolicy(lambda: self._select_dp_rank_locked(lo, hi))
        self._dp_policy = policy
        return policy

    def _record_ignored_parent(self) -> None:
        self._dp_route_counters["affinity_parent_ignored_total"] += 1

    def _select_dp_rank_for_seq_locked(
        self,
        seq: Sequence,
        explicit_rank: int | None,
        lo: int = 0,
        hi: int | None = None,
    ) -> Route:
        """Place a request and return its accounting from the selected policy.

        ``lo``/``hi`` bound the candidate range, as in ``_select_dp_rank_locked``.
        A policy carries its own state -- session owners, prefix ownership --
        and indexes every engine, so it can answer with a rank outside the
        window: an owner recorded before the window narrowed, or a router that
        never knew about one. Such an answer is re-placed rather than honoured,
        because it addresses an engine this manager may not route to (under
        rapidserve, a prefill half). An explicit hint is left alone; it is
        validated on the way in by `_resolve_and_validate_hints`.
        """
        hi = self._routable_engine_count if hi is None else hi
        route = self._get_dp_policy().select(seq, explicit_rank)
        if route.decision != "explicit_total" and not lo <= route.rank < hi:
            route = route._replace(rank=self._select_dp_rank_locked(lo, hi))
        if PREFIX_MOVED_TOKENS in self._dp_route_counters:
            self._dp_route_counters[PREFIX_MOVED_TOKENS] += route.moved_tokens
        self._record_dp_route_locked(route.decision, route.rank)
        return route

    def get_dp_router_statistics(self) -> dict:
        """Return a consistent, non-mutating snapshot of DP routing state."""
        lo, hi = self._route_window
        with self._lb_lock:
            sessions_per_rank = [0] * self._routable_engine_count
            for rank in self._dp_session_owners.values():
                if 0 <= rank < self._routable_engine_count:
                    sessions_per_rank[rank] += 1
            snapshot = {
                # Routable destinations, not engines: a paired disagg manager
                # owns 2N engines but balances across N.
                "enabled": hi - lo > 1,
                **self._dp_route_counters,
                "requests_per_rank": list(self._rank_routed_total),
                "inflight_requests_per_rank": list(self._rank_reqs),
                "queued_prefill_tokens_per_rank": list(self._rank_tokens),
                "session_count_per_rank": sessions_per_rank,
            }
            if self._prefix_router is not None:
                snapshot["prefix_index"] = self._prefix_router.index_counters()
            if PREFIX_OWNER in self._dp_route_counters:
                snapshot["prefix_route"] = {
                    label: self._dp_route_counters[name]
                    for name, label in PREFIX_LABELS
                }
            return snapshot

    def _charge_seq_load_locked(
        self, seq: Sequence, dp_rank: int, credit: int = 0
    ) -> None:
        """Record a seq's in-flight load on dp_rank. Caller must hold _lb_lock."""
        req_cost = 1
        prompt_tokens = int(getattr(seq, "num_prompt_tokens", 0) or 0)
        tok_cost = max(0, prompt_tokens - self._get_dp_policy().charge(seq, credit))
        self._rank_reqs[dp_rank] += req_cost
        self._rank_tokens[dp_rank] += tok_cost
        self._seq_load[seq.id] = (dp_rank, req_cost, tok_cost)

    def _deliver_terminal_output(self, seq) -> bool:
        """Give an online client the terminal output no STREAM chunk carried.

        A sequence the scheduler rejected before it ran produced no tokens and
        no STREAM chunk, so nothing has answered the client yet; one the server
        ended itself (`server_abort`) may have streamed, and ends here too.
        Synthesises the finished `RequestOutput` the normal path would have built in
        `postprocess`, carrying `leave_reason` as the finish reason so the
        response says why it ended rather than closing empty.

        Returns whether a callback was invoked, so the caller knows to flush the
        batch the callback buffered into. Offline sequences register no callback
        and normal completions have had theirs popped by the STREAM that
        delivered them, so both answer False and keep their existing path.
        """
        self._release_constraints([seq])
        callback = self._seq_id_to_callback.pop(seq.id, None)
        if callback is None:
            return False
        # Never empty: an empty reason reaches the client as `finish_reason:
        # null`, which the OpenAI schema reserves for a choice still being
        # generated -- so a client would keep waiting on a finished stream.
        reason = seq.leave_reason or "rejected"
        try:
            callback(
                RequestOutput(
                    request_id=seq.id,
                    output_tokens=[],
                    finished=True,
                    finish_reason=reason,
                )
            )
        except Exception as e:
            logger.warning(
                f"Error delivering terminal output for sequence {seq.id}: {e}",
                exc_info=True,
            )
            return False
        # A stop counts the ones it ends; those a closed stop ends later, as
        # they come, are not logged.
        if server_abort(reason) is None:
            logger.info(
                "%s: seq %s returned without running: %s", self.label, seq.id, reason
            )
        return True

    # Two releases. `_release_load` undoes a seq's per-rank charge only;
    # `_release_seq` also releases its prefix-router state, then the charge.
    # Both are idempotent: a seq is charged once and released once, so a
    # repeated call (e.g. finish followed by abort) is a no-op.
    #
    # Only a caller that knows whether the prefill completed may release the
    # router state: the finished sequence (`_release_terminal_seq`) and a
    # dispatch rolled back before any engine saw the seq. An abort on the API
    # thread and the finished STREAM on the output thread release the load
    # alone. Releasing the router there, racing the STREAM that completes the
    # prefill, would see the request still prefilling and drop prefix entries
    # its prefill did produce.

    def _release_load(self, seq_id) -> None:
        """Undo a seq's per-rank charge; leaves the prefix router alone."""
        with self._lb_lock:
            self._release_load_locked(seq_id)

    def _release_load_locked(self, seq_id) -> None:
        """``_release_load`` for a caller that already holds ``_lb_lock``."""
        if self._backlog is not None:
            self._backlog.release(seq_id)
        entry = self._seq_load.pop(seq_id, None)
        if entry is None:
            return
        dp_rank, req_cost, tok_cost = entry
        self._rank_reqs[dp_rank] -= req_cost
        self._rank_tokens[dp_rank] -= tok_cost

    def _release_seq(self, seq_id) -> None:
        """Release a seq's prefix-router state, then its per-rank charge."""
        with self._lb_lock:
            self._release_seq_locked(seq_id)
        self._flush_credit_updates()

    def _release_seq_locked(self, seq_id) -> None:
        """``_release_seq`` for a caller that already holds ``_lb_lock``."""
        self._release_route_locked(seq_id)
        self._release_load_locked(seq_id)

    def _release_route_locked(self, seq_id) -> None:
        """Release the selected policy's state and apply any successor debt.

        A prefix producer leaving before prefill hands its provisional entries
        to a waiter, which is charged the credit it loses.
        """
        for successor, (extra, retained) in (
            self._get_dp_policy().release(seq_id).items()
        ):
            successor_load = self._seq_load.get(successor)
            if successor_load is not None:
                rank, req_cost, tok_cost = successor_load
                self._rank_tokens[rank] += extra
                self._seq_load[successor] = (rank, req_cost, tok_cost + extra)
                if self._backlog is not None:
                    self._backlog.add_successor_debt(successor, rank, extra, retained)

    def _release_terminal_seq(self, seq) -> None:
        """Release a returned sequence using its completed-forward fact,
        including an abort before its first sampled token."""
        if getattr(seq, "prefill_completed", False):
            self._mark_seq_prefill_complete(seq.id)
        self._release_seq(seq.id)

    def _mark_seq_prefill_complete(self, seq_id) -> None:
        """Release only a sequence's prefill-token charge, once."""
        # Every decode token reaches this path. The prefill charge may be zero
        # at admission, or already released by the first output (or by an
        # abort, which leaves the router's state to this thread). Avoid taking
        # the router lock for a no-op; re-read under the lock before changing
        # counters because abort/finish may release the charge concurrently.
        policy = self._get_dp_policy()
        if not policy.prefilling(seq_id):
            entry = self._seq_load.get(seq_id)
            if entry is None or entry[2] == 0:
                return
        with self._lb_lock:
            policy.prefill_complete(seq_id)
            if self._backlog is not None:
                self._backlog.release(seq_id)
            entry = self._seq_load.get(seq_id)
            if entry is None:
                return
            dp_rank, req_cost, tok_cost = entry
            if tok_cost == 0:
                return
            self._rank_tokens[dp_rank] -= tok_cost
            self._seq_load[seq_id] = (dp_rank, req_cost, 0)

    def reset_dp_router(self) -> None:
        """Reset all DP routing state (rotation cursor + in-flight load).

        Called at the start of a fresh offline ``generate()`` batch so counts do
        not leak across independent batches and DP assignment is deterministic.

        Precondition: the previous batch has fully drained. If any request is
        still charged when this runs (e.g. this CoreManager is being shared with
        a concurrent streaming path), that request's later release becomes a
        no-op and the per-rank counters would drift — so we warn loudly instead
        of corrupting accounting silently.
        """
        with self._lb_lock:
            if self._seq_load:
                logger.warning(
                    "%s: reset_dp_router() called with %d request(s) still "
                    "charged in-flight; dropping their load. Expected only "
                    "between fully-drained offline batches — a shared/concurrent "
                    "CoreManager will see counters drift.",
                    self.label,
                    len(self._seq_load),
                )
            self._rank_rotation_cursor = 0
            self._rank_reqs[:] = [0] * self._routable_engine_count
            self._rank_tokens[:] = [0] * self._routable_engine_count
            self._seq_load.clear()
            self._get_dp_policy().reset()
            # Clear dormant session bookkeeping too, including after a policy
            # replacement; the public reset applies to all routing state.
            self._dp_session_owners.clear()
            self._dp_session_prompt_tokens.clear()
            pending = getattr(self, "_bp_pending", None)
            if pending:
                logger.warning(
                    "%s: reset_dp_router() dropping %d undispatched "
                    "request(s) still in the backpressure pool",
                    self.label,
                    len(pending),
                )
                pending.clear()
            self._bp_dispatch_paused = False
            if self._backlog is not None:
                self._backlog.reset()

    def send_utility_command(self, cmd: str, dp_rank: int | None = None):
        self._refuse_unowned_weight_sync_cmd(cmd, None)
        if dp_rank is None:
            # Send to all DP ranks
            for rank in range(len(self.control_sockets)):
                logger.debug(
                    f"{self.label}: Send utility command '{cmd}' to DP rank {rank}"
                )
                self._send_control(
                    rank, pickle.dumps((EngineCoreRequestType.UTILITY, {"cmd": cmd}))
                )
        else:
            logger.debug(
                f"{self.label}: Send utility command '{cmd}' to DP rank {dp_rank}"
            )
            self._send_control(
                dp_rank, pickle.dumps((EngineCoreRequestType.UTILITY, {"cmd": cmd}))
            )

    @contextmanager
    def offline_backpressure_batch(self):
        """Admit the enclosed ``add_request`` through lazy DP dispatch.

        Online serving calls ``add_request`` with no rank hint, same as an
        offline batch. Only this context enables the pending pool, and only
        for that admission. Refills of seqs already in the pool do not consult
        the flag. ``LLMEngine.generate`` is the entry point that sets it.
        """
        previous = getattr(self, "_bp_offline_batch", False)
        self._bp_offline_batch = True
        try:
            yield
        finally:
            self._bp_offline_batch = previous

    def _bp_take_pending(self, req_id):
        """Remove one still-pending seq, or None. Holds ``_lb_lock``."""
        pending = getattr(self, "_bp_pending", None)
        if not pending:
            return None
        with self._lb_lock:
            found = None
            kept = []
            while pending:
                seq = pending.popleft()
                if found is None and seq.id == req_id:
                    found = seq
                else:
                    kept.append(seq)
            pending.extend(kept)
            return found

    def abort_request(self, req_id):
        """Tell the engine core(s) to drop a request (client disconnected).

        Broadcast to every DP rank (only the one holding ``req_id`` acts). The
        scheduler finishes the seq at its next step via the normal stop path,
        freeing its KV blocks. Fire-and-forget; safe if the seq already finished.

        A seq still in the backpressure pool has not reached any engine, so the
        broadcast would not find it and a later refill would run it anyway.
        Pull it out of the pool and, when the client is waiting on a callback,
        deliver the terminal output here.
        """
        pending_seq = self._bp_take_pending(req_id)
        # Release DP load bookkeeping now: an aborted seq may never emit a
        # finished STREAM output, so relying on the finish path alone would leak
        # its in-flight count. _release_load is idempotent. A pending seq
        # was never charged, so this is a no-op for it. The prefix router is
        # released by the terminal output the abort leads to.
        self._release_load(req_id)
        if pending_seq is not None:
            if not getattr(pending_seq, "leave_reason", None):
                pending_seq.leave_reason = "aborted"
            if self._deliver_terminal_output(pending_seq):
                flush = getattr(self, "_flush_stream_batch_fn", None)
                if flush is not None:
                    try:
                        flush()
                    except Exception as e:  # noqa: BLE001 - abort must not raise
                        logger.warning(
                            "%s: flush_stream_batch failed during abort: %s",
                            self.label,
                            e,
                        )
            return
        try:
            self.broadcast_utility_command("abort_request", req_id=req_id)
            # Waiting/running cancellations return a finished Sequence through
            # the ordinary output path, which releases grammar on every rank.
        except Exception as e:  # noqa: BLE001 - disconnect cleanup must not raise
            logger.warning(f"{self.label}: abort_request({req_id}) failed: {e}")

    def _route_utility_response(self, dp_rank: int, data):
        """Hand a utility reply to the caller waiting on its request id.

        A reply nobody waits for is dropped: one with no usable id was asked
        for by a sender that never waits, and one with an id nobody holds is
        late, its caller having given up.
        """
        request_id = data.get("request_id") if isinstance(data, dict) else None
        if not isinstance(request_id, str) or not request_id:
            # Routing an unhashable id would raise on this thread and end it.
            logger.debug(
                f"{self.label}: dropping a utility reply no caller can be "
                f"waiting for, from DP rank {dp_rank}"
            )
            return
        if not self._rpc_router.route(request_id, (dp_rank, data)):
            logger.warning(
                f"{self.label}: dropping late utility reply {request_id} "
                f"from DP rank {dp_rank}"
            )

    def collective_rpc(
        self,
        method: str,
        args: tuple = (),
        kwargs: dict | None = None,
        barrier: bool = False,
        timeout: float = 300.0,
    ) -> list[RpcResult]:
        """Run *method* on every DP engine's every TP runner.

        Returns replies in DP-major then TP-rank order. Every rank is
        represented: a DP engine that did not answer in time contributes one
        failed :class:`RpcResult` per TP rank rather than silently shortening
        the list, because a caller checking coverage needs to know which ranks
        are missing.

        Never raises for a worker-side failure -- the failure travels in
        ``RpcResult.error`` so the ranks that did succeed are still reported.
        Raises up front for a timeout that is not a finite number of seconds,
        and for a manager whose engines are not one DP rank each, which the
        replies would otherwise be reported as.
        """
        timeout = checked_timeout(timeout)
        unsupported = self._collective_rpc_unsupported()
        if unsupported is not None:
            raise NotImplementedError(
                f"{self.label}: collective_rpc needs one engine per DP rank, "
                f"but {unsupported}"
            )
        request_id = uuid.uuid4().hex
        engine_count = len(self.control_sockets)
        deadline = time.monotonic() + timeout
        worker_deadline = time.time() + engine_budget(timeout)

        with self._rpc_router.register(request_id) as replies:
            self.broadcast_utility_command(
                COLLECTIVE_RPC_CMD,
                request_id=request_id,
                method=method,
                args=tuple(args),
                kwargs=dict(kwargs or {}),
                barrier=bool(barrier),
                timeout=engine_budget(timeout),
                deadline=worker_deadline,
            )
            by_dp_rank: dict[int, dict] = {}
            while len(by_dp_rank) < engine_count:
                remaining = deadline - time.monotonic()
                # Past the deadline the get no longer waits, but a reply that
                # has already arrived is still taken: only an empty queue
                # after the deadline is a DP rank that did not answer (as
                # AsyncIOProcManager._await_rank_reply does for TP ranks).
                try:
                    dp_rank, body = replies.get(timeout=max(0.0, min(1.0, remaining)))
                except queue.Empty:
                    if remaining <= 0:
                        break
                    continue
                if dp_rank in by_dp_rank:
                    logger.warning(
                        f"{self.label}: duplicate collective_rpc reply from "
                        f"DP rank {dp_rank}, ignoring"
                    )
                    continue
                by_dp_rank[dp_rank] = body

        return self._flatten_dp_replies(request_id, method, engine_count, by_dp_rank)

    def _collective_rpc_unsupported(self) -> str | None:
        """Why this manager's engines are not one DP rank each, if they are not."""
        pp_size = getattr(self, "pp_size", 1)
        if pp_size > 1:
            # One engine per stage, each holding a slice of the layers.
            return f"its {pp_size} engines are pipeline stages"
        return None

    def _flatten_dp_replies(
        self,
        request_id: str,
        method: str,
        engine_count: int,
        by_dp_rank: dict[int, dict],
    ) -> list[RpcResult]:
        """DP-major, TP-minor, with a placeholder for every absent rank."""
        ranks = self._rpc_ranks_per_engine
        flat: list[RpcResult] = []
        for dp_rank in range(engine_count):
            body = by_dp_rank.get(dp_rank)
            if body is None:
                error = (
                    f"DP rank {dp_rank} did not answer {method!r} before the deadline"
                )
                flat.extend(
                    RpcResult(request_id, tp, error=error) for tp in range(ranks)
                )
                continue
            if body.get("error"):
                # The engine failed before reaching its runners, so every one of
                # them shares the reason.
                flat.extend(
                    RpcResult(request_id, tp, error=body["error"])
                    for tp in range(ranks)
                )
                continue
            for entry in body.get("results", []):
                flat.append(
                    RpcResult(
                        request_id,
                        entry.get("tp_rank", -1),
                        value=entry.get("value"),
                        error=entry.get("error"),
                    )
                )
        return flat

    def _refuse_unowned_weight_sync_cmd(self, cmd: str, dispatch_token) -> None:
        if (
            cmd in _WEIGHT_SYNC_OWNED_CMDS
            and dispatch_token is not self._weight_sync_dispatch_token
        ):
            raise ValueError(
                f"{self.label}: {cmd!r} cannot be sent directly; weight syncs "
                f"go through broadcast_utility_command_sync, which alone "
                f"finishes or aborts them"
            )

    def _refuse_unowned_drain_cmd(self, cmd: str, args: dict, dispatch_token) -> None:
        """``mode="drain"`` closes and reopens admission: only `drained()`, whose round
        trips carry the dispatch token, pairs the two."""
        if (
            cmd in (PAUSE_GENERATION_CMD, RESUME_GENERATION_CMD)
            and args.get("mode") == "drain"
            and dispatch_token is not self._weight_sync_dispatch_token
        ):
            raise ValueError(
                f"{self.label}: {cmd}(mode='drain') is only used "
                f"through CoreManager.drained()"
            )

    def broadcast_utility_command(
        self, cmd: str, *, _dispatch_token=None, _ranks=None, **kwargs
    ):
        self._refuse_unowned_weight_sync_cmd(cmd, _dispatch_token)
        self._refuse_unowned_drain_cmd(cmd, kwargs, _dispatch_token)
        if (
            kwargs.get("dp_sync")
            and _dispatch_token is not self._weight_sync_dispatch_token
        ):
            raise ValueError(
                f"{cmd!r} with dp_sync goes through broadcast_utility_command_sync "
                "(it names the command and bounds it, one at a time)"
            )
        payload = {"cmd": cmd, **kwargs}
        # Serialize once and reuse for all ranks (optimization: avoid repeated pickle.dumps)
        serialized_payload = pickle.dumps((EngineCoreRequestType.UTILITY, payload))
        for rank in range(len(self.control_sockets)) if _ranks is None else _ranks:
            logger.debug(
                f"{self.label}: Broadcast utility command '{cmd}' to DP rank {rank}"
            )
            # copy=True: the same buffer is reused for every rank.
            self._send_control(rank, serialized_payload, copy=True)

    @contextmanager
    def weight_sync_session(self):
        """Serialize one direct/SHM/IPC synchronization session.

        Its updates share one sync id until that sync finishes, and none can
        be sent once it has failed: the engines would otherwise take the rest
        of a failed sync's buckets for a new sync and commit them. A nested
        session joins the outer one's sync.
        """
        with self._weight_sync_lock:
            ctx = self._weight_sync_context
            outer = getattr(ctx, "active", False)
            if not outer:
                ctx.sync_id = uuid.uuid4().hex
                ctx.failure = None
                ctx.abort_sent = False
            ctx.active = True
            try:
                yield
            finally:
                ctx.active = outer

    def claim_weight_sync_abort(self) -> bool:
        """Return true once for the outer weight-sync session's abort."""
        with self._weight_sync_lock:
            ctx = self._weight_sync_context
            if not getattr(ctx, "active", False) or getattr(ctx, "abort_sent", False):
                return False
            ctx.abort_sent = True
            return True

    def _discard_failed_weight_sync(self, failed_cmd: str) -> None:
        """Fence every engine this reaches and drop the failed sync's scratch.

        Tried on every rank and never raises: the caller is already raising
        the failure that matters, and a rank whose socket fails here must not
        keep its peers, which may hold the failed update, from hearing it.
        """
        payload = pickle.dumps(
            (
                EngineCoreRequestType.UTILITY,
                {"cmd": DISCARD_WEIGHT_SYNC_CMD, "failed_cmd": failed_cmd},
            )
        )
        for rank in range(len(self.control_sockets)):
            try:
                self._send_control(rank, payload, copy=True)
            except Exception:
                logger.exception(
                    f"{self.label}: could not tell DP rank {rank} to discard "
                    f"the failed {failed_cmd!r}"
                )

    def broadcast_utility_command_sync(
        self,
        cmd: str,
        timeout: float = 300.0,
        **kwargs,
    ):
        """Run *cmd* on every engine and return their replies in DP order.

        Raises if an engine reports an error or does not answer in time.

        ``dp_sync=True``: every DP engine holds the command until all do and then runs
        it in the same round of its loop, for a command that runs collectives across
        the DP engines. Not for weight updates or KV changes.
        """
        owns_sync = getattr(self._weight_sync_context, "active", False)
        if cmd == FINISH_WEIGHT_SYNC_CMD:
            raise ValueError(
                f"{self.label}: {cmd!r} commits a weight sync; only the sync "
                f"whose complete update succeeded on every DP engine sends it"
            )
        if cmd == DISCARD_WEIGHT_SYNC_CMD:
            if not owns_sync:
                raise ValueError(
                    f"{self.label}: {cmd!r} aborts the weight sync in flight; "
                    f"send it from inside the `with weight_sync_session()` that "
                    f"owns it"
                )
            ctx = self._weight_sync_context
            ctx.failure = ctx.failure or "aborted by its sender"
        is_nonfinal_bucket = cmd in WEIGHT_UPDATE_UTILITY_CMDS and not (
            completes_weight_sync(cmd, kwargs)
        )
        if is_nonfinal_bucket and not owns_sync:
            raise ValueError(
                f"{self.label}: non-final {cmd!r} needs "
                f"`with weight_sync_session()` so another sync cannot interleave"
            )
        if cmd in FIRE_AND_FORGET_UTILITY_CMDS:
            raise ValueError(
                f"{self.label}: {cmd!r} is fire-and-forget; its handler never "
                f"answers, so waiting on it could only time out. Send it with "
                f"broadcast_utility_command instead."
            )
        # No token: a caller of this method is not `drained()`.
        self._refuse_unowned_drain_cmd(cmd, kwargs, None)
        if "_ranks" in kwargs:
            raise ValueError(f"{self.label}: {cmd!r} goes to every engine")
        if self._drain_lock.locked() and cmd in DRAIN_EXCLUSIVE_UTILITY_CMDS:
            raise RuntimeError(f"{self.label}: cannot run {cmd!r}: a drain is active")
        if kwargs.get("dp_sync"):
            if cmd in WEIGHT_UPDATE_UTILITY_CMDS:
                raise ValueError(
                    f"{self.label}: dp_sync=True is not supported for weight update {cmd!r}"
                )
            if kv_change(cmd, kwargs) is not None:
                raise ValueError(
                    f"{self.label}: dp_sync=True is not supported for KV-changing {cmd!r}"
                )
            timeout = checked_timeout(timeout)
            if timeout <= 0:
                raise ValueError(f"{self.label}: dp_sync needs a timeout above 0")
            # The next dp_sync command waits for this one to end or time out, within
            # its own timeout. A wait that uses it up raises RuntimeError, before
            # anything is sent: only an engine that was sent the command and did not
            # answer is a TimeoutError.
            wait_start = time.monotonic()
            acquire_timeout = min(max(timeout, 0.0), TIMEOUT_MAX)
            if not self._dp_sync_lock.acquire(timeout=acquire_timeout):
                raise RuntimeError(
                    f"{self.label}: timed out waiting for previous dp_sync command"
                )
            try:
                remaining = timeout - (time.monotonic() - wait_start)
                if remaining <= 0:
                    raise RuntimeError(
                        f"{self.label}: no timeout budget left after waiting for "
                        f"previous dp_sync command"
                    )
                return self._broadcast_and_wait(cmd, remaining, **kwargs)
            finally:
                self._dp_sync_lock.release()
        if cmd in WEIGHT_UPDATE_UTILITY_CMDS:
            self._refuse_what_an_engine_cannot_take(cmd, owns_sync)
            # Re-entrant, so the weight_sync_session() a bucket belongs to
            # takes it again rather than waiting on itself.
            with self._weight_sync_lock:
                return self._sync_weight_update(cmd, timeout, owns_sync, kwargs)
        return self._broadcast_and_wait(cmd, timeout, **kwargs)

    @contextmanager
    def drained(self, timeout: float = 300.0):
        """Run the body with every engine drained: the running requests have finished and the
        ones that arrive meanwhile wait (held, not rejected) until the scope ends, on exit or
        exception. Raises ``RuntimeError`` when a drain is active, the deployment is P/D or
        pipeline parallel (not supported), or an engine is held (paused, weights offloaded,
        a weight sync), and ``TimeoutError`` at *timeout*: admission is open again on every
        engine that had closed it. If the resume itself fails (an engine does not answer),
        that is what is raised, and the engines it did not reach keep admission closed
        until the next ``drained()`` scope ends.
        """
        if not self.supports_drain or self.pp_size > 1 or self._pd:
            raise RuntimeError(f"{self.label}: a drain needs neither P/D nor PP")
        if not self._drain_lock.acquire(blocking=False):
            raise RuntimeError(f"{self.label}: a drain is already active")
        deadline = time.monotonic() + timeout
        # Every engine that ever accepted `mode="drain"` on any poll: reopened on exit
        # even if a later poll is refused (e.g. a keep pause or weight sync arrived mid-drain).
        closed: set[int] = set()
        total_engines: int | None = None
        unknown = False
        try:
            while True:
                remaining = deadline - time.monotonic()
                # ``mode="drain"`` is idempotent: sending it again asks whether they have
                # drained. Floor the per-poll RPC timeout so a near-deadline poll does not
                # masquerade as a transport hang ("no reply from DP rank"). Mark `unknown`
                # before sending so even KeyboardInterrupt mid-poll reopens every rank.
                unknown = True
                replies = self._broadcast_and_wait(
                    PAUSE_GENERATION_CMD,
                    max(remaining, 1.0),
                    mode="drain",
                )
                unknown = False
                total_engines = len(replies)
                closed.update(i for i, r in enumerate(replies) if "refused" not in r)
                refused = [r["refused"] for r in replies if "refused" in r]
                if refused:
                    raise RuntimeError(f"{self.label}: {refused[0]}")
                if all(r["drained"] for r in replies):
                    break
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(
                        f"{self.label}: the running requests did not finish"
                    )
                time.sleep(min(0.05, remaining))
            yield
        finally:
            try:
                if unknown or closed:
                    ranks = (
                        None
                        if unknown
                        or (total_engines is not None and len(closed) == total_engines)
                        else sorted(closed)
                    )
                    try:
                        self._broadcast_and_wait(
                            RESUME_GENERATION_CMD,
                            300.0,
                            mode="drain",
                            _ranks=ranks,
                        )
                    except BaseException:
                        logger.error(
                            f"{self.label}: the drain's resume failed on engines "
                            f"{'(all)' if ranks is None else ranks}: admission may "
                            f"still be closed there (a later drained() scope reopens it)"
                        )
                        raise
            finally:
                self._drain_lock.release()

    def _refuse_what_an_engine_cannot_take(self, cmd: str, in_session: bool) -> None:
        """Refuse a reload some engine's runners cannot take, before any
        engine runs it: each engine refuses only what its own cannot, so under
        PP the head would have written by the time a later stage refused.

        Not a weight stream: its trainer is already broadcasting, so each
        engine takes it in and refuses it there.
        """
        reason = self._weight_syncs_unavailable.get(WEIGHT_RELOAD_FEATURE)
        if cmd == RECEIVE_WEIGHTS_RDMA_CMD or reason is None:
            return
        if in_session:
            ctx = self._weight_sync_context
            ctx.failure = ctx.failure or f"{cmd}: refused: {reason}"
        raise RuntimeError(
            f"{self.label}: utility command {cmd!r} refused before any engine "
            f"ran it: {reason}"
        )

    def _sync_weight_update(
        self, cmd: str, timeout: float, in_session: bool, kwargs: dict
    ):
        """Send one weight update tagged with the sync it belongs to.

        Outside a session the update is a whole sync on its own. Inside one, a
        failure closes the session's sync and a finish starts its next one.
        """
        if not in_session:
            return self._broadcast_and_wait(
                cmd, timeout, sync_id=uuid.uuid4().hex, **kwargs
            )
        ctx = self._weight_sync_context
        if ctx.failure is not None:
            raise RuntimeError(
                f"{self.label}: this session's weight sync already failed "
                f"({ctx.failure}), and a failed sync cannot be completed; "
                f"retry it from a new weight_sync_session()"
            )
        try:
            responses = self._broadcast_and_wait(
                cmd, timeout, sync_id=ctx.sync_id, **kwargs
            )
        except BaseException as exc:
            ctx.failure = f"{cmd}: {type(exc).__name__}: {exc}"
            raise
        if completes_weight_sync(cmd, kwargs):
            ctx.sync_id = uuid.uuid4().hex
        return responses

    def _utility_phases(self, cmd: str, args: dict) -> list[range]:
        """The engines *cmd* goes to, in the order it must reach them.

        A command the PP head empties its pipeline for goes to the head first,
        alone: the later stages forward what it sent until they run the command
        themselves, and one the head refuses reaches none of them. Any other
        command goes to every engine at once, as without PP.
        """
        engine_count = len(self.control_sockets)
        if getattr(self, "pp_size", 1) > 1 and _pp_head_first(cmd, args):
            # PP runs without DP, so engine 0 is the only head.
            return [range(1), range(1, engine_count)]
        return [range(engine_count)]

    def _broadcast_and_wait(
        self, cmd: str, timeout: float, _ranks: list[int] | None = None, **kwargs
    ):
        """The round trip behind broadcast_utility_command_sync, unchecked.

        That method has already refused what its caller may not send, and for
        an update has taken the session lock and named the update's sync. The
        other callers are the FINISH below, which runs under that lock, and
        `drained()`, whose pause and resume name the engines (*_ranks*).
        """
        timeout = checked_timeout(timeout)
        request_id = uuid.uuid4().hex
        deadline = time.monotonic() + timeout
        worker_deadline = time.time() + engine_budget(timeout)
        by_dp_rank: dict[int, object] = {}
        sent: list[int] = []
        unsent: list[int] = []
        with self._rpc_router.register(request_id) as replies:
            phases = self._utility_phases(cmd, kwargs) if _ranks is None else [_ranks]
            for index, ranks in enumerate(phases):
                if sent and time.monotonic() >= deadline:
                    # The phase before answered, but past the deadline: the
                    # rest is not sent with no time left to answer, and its
                    # engines count as not having answered in time.
                    unsent = [rank for later in phases[index:] for rank in later]
                    break
                try:
                    self.broadcast_utility_command(
                        cmd,
                        _dispatch_token=self._weight_sync_dispatch_token,
                        _ranks=ranks,
                        request_id=request_id,
                        timeout=engine_budget(timeout),
                        deadline=worker_deadline,
                        **kwargs,
                    )
                except Exception:
                    # The engines before the failed send already hold this update.
                    if cmd in WEIGHT_UPDATE_UTILITY_CMDS:
                        self._discard_failed_weight_sync(cmd)
                    raise
                sent.extend(ranks)
                while not by_dp_rank.keys() >= set(sent):
                    remaining = deadline - time.monotonic()
                    # Past the deadline a reply already queued is still taken;
                    # only an empty queue is a timeout (as in collective_rpc).
                    try:
                        dp_rank, body = replies.get(
                            timeout=max(0.0, min(1.0, remaining))
                        )
                    except queue.Empty:
                        if remaining <= 0:
                            break
                        continue
                    by_dp_rank.setdefault(dp_rank, body)
                if not by_dp_rank.keys() >= set(sent) or any(
                    isinstance(by_dp_rank[r], dict) and by_dp_rank[r].get("error")
                    for r in ranks
                ):
                    break

        responses = [by_dp_rank[dp_rank] for dp_rank in sorted(by_dp_rank)]
        missing = sorted(set(sent) - set(by_dp_rank)) + unsent
        if missing and cmd == RECEIVE_WEIGHTS_RDMA_CMD:
            # Still being received: an engine waits for its runners to decide
            # the stream, and a discard would fence it over what they wrote.
            raise TimeoutError(
                f"{self.label}: DP rank(s) {missing} did not answer {cmd!r} "
                f"within {timeout}s, so whether they wrote the stream is "
                f"unknown; they stay fenced until a later sync rewrites every "
                f"parameter"
            )
        if missing:
            if cmd in WEIGHT_UPDATE_UTILITY_CMDS:
                self._discard_failed_weight_sync(cmd)
            raise TimeoutError(
                f"{self.label}: no reply to utility command {cmd!r} from DP "
                f"rank(s) {missing} within {timeout}s"
            )
        failed = [r for r in responses if isinstance(r, dict) and r.get("error")]
        if failed:
            if cmd in WEIGHT_UPDATE_UTILITY_CMDS:
                # An engine whose local TP ranks all succeeded has no local
                # reason to discard its packed/expert/IPC scratch. Once any DP
                # engine failed, every engine belongs to the abandoned sync.
                self._discard_failed_weight_sync(cmd)
            # Callers read r["result"]; an error reply has none, and handing it
            # back would turn a named failure into a KeyError somewhere else.
            raise RuntimeError(
                f"{self.label}: utility command {cmd!r} failed on {len(failed)} "
                f"of {len(responses)} engine(s): "
                # What several engines say alike is said once.
                + "; ".join(dict.fromkeys(str(r["error"]) for r in failed))
            )
        if completes_weight_sync(cmd, kwargs):
            try:
                self._broadcast_and_wait(
                    FINISH_WEIGHT_SYNC_CMD,
                    _WEIGHT_SYNC_FINISH_TIMEOUT_S,
                    sync_id=kwargs.get("sync_id"),
                    completed_cmd=cmd,
                    completed_request_id=request_id,
                )
            except Exception:
                self._discard_failed_weight_sync(cmd)
                raise
        return responses

    def _shutdown_engine_core_rank(self, dp_rank: int):
        # Determine whether this rank has a local process and/or a control socket.
        # On a coordinator with remote engines, dp_rank may exceed the local
        # process list -- but we still hold a live control socket for it, and
        # the remote engine must receive SHUTDOWN so its worker node unblocks.
        has_local_process = dp_rank < len(self.engine_core_processes)
        process = self.engine_core_processes[dp_rank] if has_local_process else None
        has_local_alive = process is not None and process.is_alive()

        has_control_socket = (
            dp_rank < len(self.control_sockets)
            and not self.control_sockets[dp_rank].closed
        )

        # Send SHUTDOWN if:
        #   - local rank with a live process (original behavior), OR
        #   - remote rank that has an open control socket (new: coordinator → worker).
        should_send = has_local_alive or (not has_local_process and has_control_socket)
        if should_send:
            try:
                if has_control_socket:
                    self._send_control(
                        dp_rank, pickle.dumps((EngineCoreRequestType.SHUTDOWN, None))
                    )
                    logger.debug(f"{self.label}: Sent shutdown to DP rank {dp_rank}")
                else:
                    logger.warning(
                        f"{self.label}: no usable control socket for DP rank "
                        f"{dp_rank}; shutdown not delivered"
                    )
            except Exception as e:  # noqa: BLE001 - teardown must not raise
                logger.debug(
                    f"{self.label}: Error sending shutdown to DP rank {dp_rank}: {e}"
                )

    def get_output(self) -> list[Sequence]:
        seqs = self.outputs_queue.get()
        if isinstance(seqs, BaseException):
            raise seqs
        return seqs

    def is_rest(self):
        return not self.outputs_queue.empty()

    def is_alive(self):
        return any(
            proc is not None and proc.is_alive() for proc in self.engine_core_processes
        )

    def is_healthy(self) -> bool:
        """Include reported nested-worker failures, even during slow teardown."""
        if self._closed or self._engine_failed.is_set():
            return False
        local_procs = [p for p in self.engine_core_processes if p is not None]
        try:
            return bool(local_procs) and all(p.is_alive() for p in local_procs)
        except ValueError:  # A concurrent shutdown closed a process handle.
            return False

    def finished_procs(self):
        return any(
            proc is not None and not proc.is_alive()
            for proc in self.engine_core_processes
        )


def launch_engine_core(
    config: Config,
    dp_rank: int = 0,
    local_dp_rank: int | None = None,
    addresses: dict | None = None,
):
    if addresses is None:
        input_address = get_open_zmq_ipc_path()
        output_address = get_open_zmq_ipc_path()
        control_address = get_open_zmq_ipc_path()
    else:
        # Multi-node: TCP endpoints derived from the shared port plan. The
        # engine connects; the coordinator binds.
        input_address = addresses["input_address"]
        output_address = addresses["output_address"]
        control_address = addresses["control_address"]
    import torch

    # Imported here, not at module scope: EngineCore pulls the heavy
    # engine_core -> async_proc -> aiter chain. Spawning a worker is inherently a
    # GPU-side operation, so the cost belongs here and keeps CoreManager (routing
    # only) importable on a CPU-only runner.
    from atom.model_engine.engine_core import EngineCore

    if torch.multiprocessing.get_start_method(allow_none=True) is None:
        torch.multiprocessing.set_start_method("spawn", force=False)

    if local_dp_rank is None:
        local_dp_rank = dp_rank
    config.parallel_config.data_parallel_rank = dp_rank
    config.parallel_config.data_parallel_rank_local = local_dp_rank
    # Rides on the config rather than run_engine's signature, which every
    # EngineCore subclass would otherwise have to thread through.
    config.parallel_config.control_address = control_address

    # tp_world_size: the GPUs this DP rank really occupies.
    logger.info(
        f"Creating EngineCore process: global DP rank {dp_rank} "
        f"(local {local_dp_rank}), GPUs "
        f"{local_dp_rank * config.tp_world_size} to "
        f"{(local_dp_rank + 1) * config.tp_world_size - 1}"
    )

    process = multiprocessing.Process(
        target=EngineCore.run_engine,
        name=f"EngineCore-DP{dp_rank}",
        kwargs={
            "config": config,
            "input_address": input_address,
            "output_address": output_address,
        },
    )

    return (
        process,
        {
            "input_address": input_address,
            "output_address": output_address,
            "control_address": control_address,
        },
        local_dp_rank,
    )


class DisaggCoreManager(CoreManager):
    """CoreManager for intra-GPU prefill/decode disaggregation.

    Spawns two separate EngineCore processes on the same GPU(s):
      - PrefillEngineCore: runs prefill forward passes, writes KV cache.
      - DecodeEngineCore: owns BlockManager and KV cache, runs decode.

    Routing is the base class's: this subclass only says which indices are
    destinations (``_route_window`` -- the decode slice) and what delivery to
    one means (``_send_add_to_rank`` -- fan out to BOTH members of that pair).
    Only DecodeEngineCore produces finished sequences back to LLMEngine.

    The two processes coordinate via direct ZMQ PUSH/PULL sockets whose
    addresses are established here before spawning and passed through config.
    """

    # Its `add_request` fans out to both halves and records no DP rank.
    reports_dp_rank = False
    supports_drain = False

    def _build_prefix_router(self, config) -> None:
        """The prefill/decode pair fans out requests; neither engine is a DP target."""

    def __init__(self, config: Config):
        import torch

        if torch.multiprocessing.get_start_method(allow_none=True) is None:
            torch.multiprocessing.set_start_method("spawn", force=False)

        # Paired topology: --enable-dp-attention under rapidserve gives N
        # prefill processes AND N decode processes, all TP=1, paired one-to-one
        # per GPU. A sequence is assigned to pair k, prefills on GPU k and
        # decodes on GPU k, so its KV never leaves that GPU — which is why none
        # of the cross-rank machinery (weight twins, KV write masking, dump
        # blocks) that an asymmetric prefill needed exists any more.
        #
        # Each DP rank owns its own scheduler, BlockManager and KV pool, so it
        # needs its own EngineCore process — exactly as CoreManager.__init__
        # does for non-disagg DPA. That flattening never runs here because this
        # class does not call super().__init__().
        dp_size = config.parallel_config.data_parallel_size
        paired = config.enable_dp_attention
        n_pairs = config.tensor_parallel_size * dp_size if paired else 1
        if paired:
            logger.info(
                "Paired rapidserve: %d prefill + %d decode processes, TP=1 "
                "each, one pair per GPU. Prefill and decode for a sequence "
                "share a GPU, so weights and KV alias directly.",
                n_pairs,
                n_pairs,
            )

        # decode → prefill, one channel PER PAIR. It used to be a single shared
        # address, which was fine while prefill was one process: many PUSHers to
        # one PULLer is native ZMQ. With N prefill processes it becomes a
        # load-balancer — every one of them binds the same path, one wins, and
        # it receives assignments for sequences the other N-1 are holding. Those
        # sequences never prefill (lost) and their ranks idle (slow).
        d2p_addrs = [get_open_zmq_ipc_path() for _ in range(n_pairs)]
        # Everything prefill sends is per-rank: a batch result must reach the
        # one owner, and each bootstrap pairs decode rank k with prefill rank k.
        p2d_addrs = [get_open_zmq_ipc_path() for _ in range(n_pairs)]
        # Bootstrap round 1: weight IPC handles (prefill → decode) + ACK (decode → prefill)
        weight_ipc_addrs = [get_open_zmq_ipc_path() for _ in range(n_pairs)]
        weight_ack_addrs = [get_open_zmq_ipc_path() for _ in range(n_pairs)]
        # Bootstrap round 2: kvcache handle + num_blocks (prefill → decode)
        kvcache_ipc_addrs = [get_open_zmq_ipc_path() for _ in range(n_pairs)]

        # No shared-memory channel between the halves. It used to carry
        # decode's in-flight token count across to prefill, because prefill
        # sized its own batches and had to guess how much GPU decode wanted.
        # Decode now plans both batches, so it holds both operands and computes
        # `cu_stream_fraction` directly, shipping it in the batch message.

        # Build per-process configs.
        from atom.utils import get_open_port as _get_open_port

        # TWO rendezvous ports per side, because each side forms TWO groups and
        # they bind different config fields:
        #
        #   data_parallel_base_port   -> the ModelRunner WORKER group
        #                                (model_runner.py:1044-1047)
        #   data_parallel_master_port -> the EngineCore DP group, via
        #                                get_next_dp_init_port (config.py:1068-1080)
        #
        # Prefill and decode must differ on both. Only the worker port used to
        # be set, which was enough while prefill had no DP group; now that both
        # sides form one, leaving master_port at its 29500 default made the
        # second group to start die with EADDRINUSE.
        #
        # Pre-allocated here rather than bound by `_start_distributed_store`:
        # this manager does not call `CoreManager.__init__`, so
        # `_managed_distributed_store` stays False and the workers rendezvous
        # through `init_dist_env`'s `tcp://` method, as they did before that
        # helper existed. Adopting the parent-bound TCPStore here would need one
        # store per SIDE (all n_pairs ranks of a side share a port), not one per
        # pair.
        prefill_worker_port = _get_open_port()
        decode_worker_port = _get_open_port()
        prefill_dp_port = _get_open_port()
        decode_dp_port = _get_open_port()

        def _pair_config(k: int, *, is_decode: bool):
            """Config for one member of pair k. Both sides get the same shape."""
            c = copy.deepcopy(config)
            c.disagg_d2p_addrs = d2p_addrs
            c.disagg_p2d_addrs = p2d_addrs
            c.disagg_weight_ipc_addrs = weight_ipc_addrs
            c.disagg_weight_ack_addrs = weight_ack_addrs
            c.disagg_kvcache_ipc_addrs = kvcache_ipc_addrs
            c.disagg_is_decode = is_decode
            c.disagg_decode_rank = k
            c.disagg_num_decode_ranks = n_pairs
            if paired:
                # The DP-attention shape, applied to BOTH sides so their weight
                # and KV tensors match and can simply alias. tp_size=1 with
                # dp_size=N keeps `dp*tp > 1`, so the MoE still flattens DP into
                # TP (flatten_tp_across_dp, moe.py:133-139) and both sides
                # derive the same N-way expert/tensor split.
                c.tensor_parallel_size = 1
                c.parallel_config.data_parallel_size = n_pairs
                # Every pair lives on this node (CUDA IPC for the weight/KV
                # aliasing, ipc:// for the channels, one shm for the CU split),
                # so the local slice IS the whole group. Setting it is not
                # optional: `config` here is a deepcopy of an already
                # __post_init__'d ParallelConfig, so size_local is frozen at
                # whatever the pre-flatten dp_size was (1 for the usual
                # `-tp 8` launch) and does not follow data_parallel_size above.
                # DPEngineCoreProc._init_data_parallel then bounds-checks
                # local rank k against it, and moe.py reads it as MoRI's
                # gpu_per_node. This mirrors CoreManager.__init__'s
                # `data_parallel_size_local = local_engine_count`.
                c.parallel_config.data_parallel_size_local = n_pairs
                c.parallel_config.data_parallel_rank = k
                # ModelRunner derives its GPU as
                #   (data_parallel_rank_local * pp + pp_rank) * (tp * pcp) + rank
                # (model_runner.py:970-983). At tp=1 the ONLY term that varies is
                # data_parallel_rank_local, so without this every process
                # computes device 0 and they all pile onto GPU 0.
                c.parallel_config.data_parallel_rank_local = k
                c.enable_dp_attention = True
            c.parallel_config.data_parallel_base_port = (
                decode_worker_port if is_decode else prefill_worker_port
            )
            c.parallel_config.data_parallel_master_port = (
                decode_dp_port if is_decode else prefill_dp_port
            )
            return c

        prefill_configs = []
        for k in range(n_pairs):
            pc = _pair_config(k, is_decode=False)
            # Recorded before the override, so it keeps the number decode will
            # actually run at. Prefill sizes the pools for the whole pair —
            # decode owns no KV memory and skips sizing — and the STATE floor
            # has to cover the requests decode admits, not the narrower prefill
            # batch `disagg_prefill_max_num_seqs` asks for.
            pc.disagg_decode_max_num_seqs = config.max_num_seqs
            if config.disagg_prefill_max_num_seqs is not None:
                pc.max_num_seqs = config.disagg_prefill_max_num_seqs
            pc.enforce_eager = True
            prefill_configs.append(pc)

        decode_configs = [_pair_config(k, is_decode=True) for k in range(n_pairs)]

        if config.torch_profiler_dir:
            for k, (pc, dc) in enumerate(zip(prefill_configs, decode_configs)):
                for cfg_, kind in ((pc, "prefill"), (dc, "decode")):
                    cfg_.torch_profiler_dir = os.path.join(
                        config.torch_profiler_dir,
                        f"{kind}{k}" if n_pairs > 1 else kind,
                    )
                    os.makedirs(cfg_.torch_profiler_dir, exist_ok=True)

        # Addresses for the standard CoreManager input/output/control sockets.
        # One set per process, not per role: under the paired topology there are
        # n_pairs prefill and n_pairs decode processes, and a shared address
        # would have them fight over the same bind.
        prefill_input_addrs = [get_open_zmq_ipc_path() for _ in range(n_pairs)]
        prefill_output_addrs = [get_open_zmq_ipc_path() for _ in range(n_pairs)]
        decode_input_addrs = [get_open_zmq_ipc_path() for _ in range(n_pairs)]
        decode_output_addrs = [get_open_zmq_ipc_path() for _ in range(n_pairs)]
        prefill_ctrl_addrs = [get_open_zmq_ipc_path() for _ in range(n_pairs)]
        decode_ctrl_addrs = [get_open_zmq_ipc_path() for _ in range(n_pairs)]
        for k in range(n_pairs):
            prefill_configs[k].parallel_config.control_address = prefill_ctrl_addrs[k]
            decode_configs[k].parallel_config.control_address = decode_ctrl_addrs[k]

        from atom.model_engine.engine_core import DecodeEngineCore, PrefillEngineCore

        def _proc(cls, name, cfg_, in_addr, out_addr):
            return multiprocessing.Process(
                target=cls.run_engine,
                name=name,
                kwargs={
                    "config": cfg_,
                    "input_address": in_addr,
                    "output_address": out_addr,
                },
            )

        prefill_procs = [
            _proc(
                PrefillEngineCore,
                f"PrefillEngineCore{k}" if n_pairs > 1 else "PrefillEngineCore",
                prefill_configs[k],
                prefill_input_addrs[k],
                prefill_output_addrs[k],
            )
            for k in range(n_pairs)
        ]
        decode_procs = [
            _proc(
                DecodeEngineCore,
                f"DecodeEngineCore{k}" if n_pairs > 1 else "DecodeEngineCore",
                decode_configs[k],
                decode_input_addrs[k],
                decode_output_addrs[k],
            )
            for k in range(n_pairs)
        ]

        # Process-index layout, used by every socket list below: indices
        # 0..n_pairs-1 are prefill ranks, n_pairs..2*n_pairs-1 are decode ranks.
        # Pair k is therefore (k, _decode_idx0 + k).
        self._n_pairs = n_pairs
        self._decode_idx0 = n_pairs

        # Set up the inherited state without running CoreManager.__init__,
        # which would spawn its own engines the base way. Everything else is
        # the base class's: the inherited add_request routes each sequence to a
        # pair (through _route_window and _send_add_to_rank, overridden below)
        # and the inherited output thread releases its DP load when it
        # finishes. _n_pairs/_decode_idx0 are set above because _route_window
        # reads them.
        self._init_shared_state(
            config,
            label="DisaggCoreManager",
            local_engine_count=2 * n_pairs,
        )

        import weakref

        def _connect_proc(proc, in_addr, out_addr, ctrl_addr, name):
            proc.start()
            self.engine_core_processes.append(proc)
            in_sock = make_zmq_socket(self.ctx, in_addr, zmq.ROUTER, bind=True)
            identity, _ = in_sock.recv_multipart()
            self.input_sockets.append(in_sock)
            self.engine_core_identities.append(identity)
            ctrl_sock = make_zmq_socket(self.ctx, ctrl_addr, zmq.ROUTER, bind=True)
            ctrl_identity, _ = ctrl_sock.recv_multipart()
            self.control_sockets.append(ctrl_sock)
            self.control_identities.append(ctrl_identity)
            out_sock = make_zmq_socket(self.ctx, out_addr, zmq.PULL)
            self.output_sockets.append(out_sock)
            self.shutdown_paths.append(get_open_zmq_inproc_path())
            logger.info(f"{self.label}: {name} process started and connected")

        try:
            # Start every process before waiting on any READY. Prefill binds the
            # bootstrap PUSH sockets and blocks on send() until each decode rank
            # connects and calls recv() — they rendezvous naturally, but only if
            # all of them are alive, so no READY may be awaited until then.
            for k, proc in enumerate(prefill_procs):
                _connect_proc(
                    proc,
                    prefill_input_addrs[k],
                    prefill_output_addrs[k],
                    prefill_ctrl_addrs[k],
                    f"prefill{k}",
                )
            for k, proc in enumerate(decode_procs):
                _connect_proc(
                    proc,
                    decode_input_addrs[k],
                    decode_output_addrs[k],
                    decode_ctrl_addrs[k],
                    f"decode{k}",
                )
            n_procs = 2 * n_pairs
            for idx in range(n_procs):
                self._wait_for_single_ready(idx=idx)
            logger.info(f"{self.label}: all {n_procs} EngineCores ready")

            # Prefill's output threads only monitor READY/errors; the decode
            # ranks are the ones that produce finished sequences.
            for idx in range(n_procs):
                t = self._create_output_thread(
                    idx, self.output_sockets[idx], self.shutdown_paths[idx]
                )
                t.start()
                self.output_threads.append(t)

            if self.finished_procs():
                raise RuntimeError("DisaggCoreManager: a process failed to start")

        except Exception:
            self.close()
            raise

        self._finalizer = weakref.finalize(self, self.close)
        self.async_output_queue = None
        self._output_handler_task = None
        self._asyncio_mode = config.asyncio_mode

    def _wait_for_single_ready(self, idx: int):
        """Block until output_sockets[idx] sends a READY signal."""
        sock = self.output_sockets[idx]
        while True:
            obj = sock.recv(copy=False)
            request_type, data = pickle.loads(obj)
            if request_type == EngineCoreRequestType.READY:
                self._record_ready_payload(data)
                return
            if request_type == EngineCoreRequestType.SHUTDOWN:
                raise RuntimeError(
                    f"{self.label}: process {idx} sent SHUTDOWN during initialization"
                )

    @property
    def _route_window(self) -> tuple[int, int]:
        """Only the decode indices are routable; prefill ranks come with them.

        Process-index layout is ``0..n_pairs-1`` prefill, ``n_pairs..2*n_pairs-1``
        decode, so half of ``_routable_engine_count`` is not a destination: a
        prefill index is the other member of the chosen pair, not an
        independent place to put a request. Naming the decode slice here is
        what lets the inherited router -- explicit hints, session affinity,
        load-aware placement -- run unmodified over a paired topology.
        """
        return self._decode_idx0, self._decode_idx0 + self._n_pairs

    def _send_add_to_rank(self, dp_rank: int, rank_seqs: list[Sequence]) -> None:
        """Fan-out: every sequence goes to BOTH members of exactly one pair.

        Prefill rank k and decode rank k share a GPU. A sequence assigned to
        pair k prefills there and decodes there, so its KV never crosses a
        device and no other rank may touch it — sending it anywhere else would
        have a second rank allocate blocks for the same sequence.

        ``dp_rank`` is the DECODE engine index the router chose, so the pair is
        ``dp_rank - _decode_idx0``.
        """
        pair = dp_rank - self._decode_idx0
        # Through `_send_request`, never `input_sockets` directly: it is the
        # single serialization point for the ADD socket, and two interleaved
        # send_multipart calls silently wedge the engine (see its docstring).
        #
        # Decode admits and allocates the blocks
        # (`DecodeScheduler.build_prefill_batch`), so it alone gets the shipped
        # prompt chains -- and `_add_frame` TAKES them off the sequences, so it
        # must run before the prefill copies below are made.
        decode_payload = _add_frame(rank_seqs)
        self._send_request(dp_rank, decode_payload)
        # Prefill discards every sampled token except the first (which it
        # ships in the batch result), so cap max_tokens at 1: the forward then
        # terminates after one generate step and num_scheduled_tokens
        # reflects only the prompt.
        prefill_seqs = []
        for seq in rank_seqs:
            ps = copy.copy(seq)
            ps.max_tokens = 1
            prefill_seqs.append(ps)
        prefill_payload = pickle.dumps((EngineCoreRequestType.ADD, prefill_seqs))
        self._send_request(pair, prefill_payload)

    def _collective_rpc_unsupported(self) -> str | None:
        return "its two engines are the prefill and decode halves of one replica"

    def close(self):
        super().close()
