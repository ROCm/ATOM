# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2025, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2024-2025 ATOM Project Contributors

"""
Worker-side and scheduler-side KV cache connectors for disaggregated P/D.

Uses Mooncake TransferEngine for TCP- or RDMA-based push (WRITE) transfers of
KV cache data from producer (prefill) to consumer (decode) nodes.
"""

from __future__ import annotations

import hashlib
import heapq
import itertools
import logging
import math
import os
import re
import threading
import time
from collections import OrderedDict, deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, astuple, dataclass, field
from typing import Any

import msgpack
import msgspec
import numpy as np
import torch
import zmq
from aiter.dist.parallel_state import get_dp_group, get_tp_group

from atom.config import Config
from atom.distributed.dcp_utils import get_dcp_group
from atom.kv_transfer.disaggregation.base import (
    KVConnectorBase,
    KVConnectorSchedulerBase,
)
from atom.kv_transfer.disaggregation.chunked_prefill import (
    ChunkedPrefill,
    PrefillHandoff,
    chunked_topology_supported,
)
from atom.kv_transfer.disaggregation.gather import GatherLayout, gather_units
from atom.kv_transfer.disaggregation.mooncake.early_answer import (
    EarlyAnswerSender,
    early_answer_address,
)
from atom.kv_transfer.disaggregation.mooncake.endpoint import (
    DEFAULT_HANDSHAKE_PORT,
    producer_endpoint,
)
from atom.kv_transfer.disaggregation.mooncake.landing import (
    LANDING_CREDIT_WAIT_S,
    LANDING_MIN_SLOTS,
    LANDING_POOL_SLOTS,
    LANDING_SLOT_BYTES,
    MSG_LANDING_CREDIT,
    MSG_LANDING_READY,
    LandingCredits,
    LandingReceiver,
)
from atom.kv_transfer.disaggregation.mooncake.rail_engine_pool import RailEnginePool
from atom.kv_transfer.disaggregation.mooncake.store_local_load import (
    StoreLocalLoader,
    StoreResumeLookup,
    producer_pp_partition,
    store_local_load_extra,
    store_plan,
    store_resume_loaded_whole,
    store_resume_plan,
    store_resume_record,
)
from atom.kv_transfer.disaggregation.pd_producer import (
    STAGING_SLOT_BYTES,
    producer_chunked_transfer,
    send_worker_count,
    staging_slot_count,
)
from atom.kv_transfer.disaggregation.port_offset import (
    consumer_region_indices,
)
from atom.kv_transfer.disaggregation.port_offset import (
    side_channel_port_offset as _port_offset,
)
from atom.kv_transfer.disaggregation.sharded_transfer import (
    DCPShardPlan,
    build_dcp_shard_plan,
    coalesce_contiguous,
    consumer_head_slices,
)
from atom.kv_transfer.disaggregation.staging_config import (
    landing_reserve_bytes,
    landing_spec,
    minimax_page_staging,
    staging_reserve_bytes,
)
from atom.kv_transfer.disaggregation.transfer_plan import (
    PAGE_UNITS,
    TOKEN_UNITS,
    PlannedRegion,
    RegionLayout,
    TransferPlan,
    TransferTopology,
    build_transfer_plan,
    page_transfer_plan,
)
from atom.kv_transfer.disaggregation.types import (
    INDEX_CACHE_FP4_PREFIX,
    INDEX_CACHE_ROLE,
    MLA_KV_ROLE,
    ConnectorCompletion,
    ConnectorMetadata,
    KVConnectorOutput,
    KVTransferRegion,
    PageUnitSpec,
    ReqId,
    ReqMeta,
    TransferId,
    pair_units,
    produced_no_handoff,
)
from atom.model_engine.request import PARALLEL_SWITCH_EVACUATED
from atom.model_engine.sequence import (
    PD_RESUME,
    PD_STREAM,
    Sequence,
    SequenceStatus,
    leaves_media_on_prefill,
    resume_outputs,
)
from atom.model_engine.state_runtime import NONE as NO_STATE_TRANSFER
from atom.models.utils import get_pp_indices
from atom.utils import envs, get_open_port, make_zmq_path, mooncake_hca, zmq_socket_ctx
from atom.utils.network import get_ip
from atom.utils.pci_topology import gpu_pci_bdf

logger = logging.getLogger("atom")

# Remember terminal IDs without retaining source blocks. This bounds memory
# even when a consumer disappears, while rejecting delayed requests promptly.
CHUNKED_RETIRED_TRANSFER_LIMIT = 65536

# ---------------------------------------------------------------------------
# Mooncake availability check
# ---------------------------------------------------------------------------

_MOONCAKE_AVAILABLE = False
try:
    from mooncake.engine import TransferEngine

    _MOONCAKE_AVAILABLE = True
    logger.info("Mooncake TransferEngine loaded successfully")
except ImportError:
    logger.warning(
        "Mooncake is not available — KV cache disaggregation via mooncake "
        "will not work. Install the mooncake package to enable push-mode "
        "RDMA transfers."
    )


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

MOONCAKE_DEFAULT_PROTOCOL = "rdma"
PREFILL_LOOKUP_TIMEOUT = 60
PREFILL_LOOKUP_POLL_INTERVAL = 0.01
# A producer stage starts no RDMA write for a request this long after its write
# listener received a legacy request, or a chunked send worker started it.
# Chunked admission waits do not consume this window.
PD_TRANSFER_DEADLINE_S = 120.0
# Added to a producer's write window (see _write_window_s) for the 1 ns per
# byte Mooncake adds to a sync write's timeout, up to 60 GB per batch.
PD_WRITE_WINDOW_SLACK_S = 60.0
# A receive still waiting on its producer ranks this long is logged once.
PD_RECV_STALL_LOG_S = 30.0
# A final prefill's KV-ready event is replaced by a shared, long-complete one
# this long after it was recorded, if no finished transfer dropped it first
# (see _drop_stale_kv_ready_events).
KV_CACHE_READY_EVENT_TTL_S = 600.0
# Requests whose ready event aged out are remembered up to this many, oldest
# dropped first, so a late transfer still finds that its prefill is complete.
KV_CACHE_READY_EXPIRED_MAX = 1 << 16
# How often the consumer's write-request thread polls the compute-stream events
# its queued write requests wait for (`_wait_write_fences`).
WRITE_FENCE_POLL_S = 0.0002


class SlotPool:
    """Free slot indices of one staging pool, shared across threads.

    ``acquire`` waits on a condition until a slot is free. Every holder
    releases its slot once the copy or RDMA write using it returned, so the
    wait always ends -- unless the holder's transfer was never started, which
    ``fail`` reports: waiters then raise instead of waiting forever. A failure
    is permanent: every later ``acquire`` raises too, free rows or not, since
    the consumer that reports it cannot run on (see
    ``MooncakeConnector._post_queued_write_requests``). The consumer staging
    rows, the DSA index staging slots and the KV staging slots each keep one.
    """

    def __init__(self, size: int = 0, exhausted_warning: str | None = None) -> None:
        self.size = size
        self.free = list(range(size))
        # Logged with ``size`` whenever a caller has to wait.
        self._exhausted_warning = exhausted_warning
        self._cv = threading.Condition()
        self._failure: BaseException | None = None

    def acquire(self) -> int:
        with self._cv:
            if not self.free and self._exhausted_warning:
                logger.warning(self._exhausted_warning, self.size)
            self._cv.wait_for(lambda: self.free or self._failure is not None)
            if self._failure is not None:
                raise RuntimeError(
                    "staging row unavailable: a transfer holding one failed"
                ) from self._failure
            return self.free.pop()

    def fail(self, exc: BaseException) -> None:
        """Wake every waiter, and fail every later ``acquire``, with ``exc``.

        Never cleared. Rows stay held: a transfer that was partly posted may
        still write them."""
        with self._cv:
            self._failure = exc
            self._cv.notify_all()

    def release(self, idx: int) -> None:
        with self._cv:
            self.free.append(idx)
            self._cv.notify()


def _mc_transfer_timeout_s() -> float:
    """Mooncake's sync-write timeout, read as Mooncake reads it.

    ``MC_TRANSFER_TIMEOUT`` in seconds, parsed like ``atoi`` (an unparsable
    value is 0) and raised to Mooncake's 5 s floor; 30 s when unset.
    """
    raw = os.getenv("MC_TRANSFER_TIMEOUT")
    if raw is None:
        return 30.0
    match = re.match(r"\s*[+-]?\d+", raw)
    return float(max(5, int(match.group()) if match else 0))


def _write_window_s() -> float:
    """Seconds after receiving a write request by which this stage stops writing.

    It starts no RDMA write after ``PD_TRANSFER_DEADLINE_S``, and Mooncake ends
    a sync write within ``MC_TRANSFER_TIMEOUT`` plus about 1 s per GB.
    """
    return PD_TRANSFER_DEADLINE_S + _mc_transfer_timeout_s() + PD_WRITE_WINDOW_SLACK_S


def _int_or(value: Any, default: int) -> int:
    """``value`` as an int, else ``default`` (a missing or malformed field)."""
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _source_release_targets(
    tp_rank: int, tp_size: int, producer_tp_size: int
) -> list[tuple[int, int]]:
    """``(producer TP rank, releases it counts)`` this consumer rank sends a
    retired source's release to: each producer rank hears from the consumer
    ranks that pull from it (``tp_rank % producer_tp_size``, as a receive),
    and counts that many; a producer rank no consumer rank pulls from (a
    wider producer) hears from rank ``r % tp_size`` alone."""
    if tp_size >= producer_tp_size:
        return [(tp_rank % producer_tp_size, tp_size // producer_tp_size)]
    return [(r, 1) for r in range(tp_rank, producer_tp_size, tp_size)]


def _swa_ring_ids(seq) -> list[int]:
    """The ids the SWA region transfer is keyed by: this request's ring slot.

    A sliding window used to be its own content-addressed block pool, so the
    key was a list of block ids and window-freeing left only the live tail
    non-sentinel. It is a per-request ring now: one slot, whose whole
    `win_with_spec` rows are the transfer unit (see the backend's
    `swa_block_regions`, whose `unit_bytes` is a full ring).

    Returns `[]` when no slot is assigned, which is every request on a backend
    with no per-request state and is what makes the SWA transfer inert there.
    Whether an empty list is legitimate depends on whether the backend emitted
    any SWA regions at all, which only the connector knows -- see the guard at
    the transfer site.
    """
    slot = getattr(seq, "state_slot", -1)
    return [int(slot)] if slot is not None and slot >= 0 else []


def _discover_active_matched_rails(primary_device: str) -> list[str]:
    """Discover active HCAs in the primary's numbered device-name family."""
    family = re.fullmatch(r"(.*\D)(\d+)", primary_device)
    if family is None:
        raise ValueError(
            f"Cannot auto-discover matched rails for HCA {primary_device!r}; "
            "set ATOM_MOONCAKE_MATCHED_RAILS to an explicit HCA list"
        )
    pattern = re.compile(re.escape(family[1]) + r"(\d+)")
    try:
        devices = list(mooncake_hca.IB_SYSFS_ROOT.iterdir())
    except OSError as exc:
        raise ValueError(
            f"Cannot discover RDMA HCAs in {mooncake_hca.IB_SYSFS_ROOT}; "
            "set ATOM_MOONCAKE_MATCHED_RAILS to an explicit HCA list"
        ) from exc

    active = []
    for device in devices:
        match = pattern.fullmatch(device.name)
        if match is None:
            continue
        for state_file in device.glob("ports/*/state"):
            try:
                state = state_file.read_text().partition(":")[0].strip()
            except OSError:
                continue
            if state == "4":  # IB_PORT_ACTIVE, also used by RoCE HCAs.
                active.append((int(match[1]), device.name))
                break
    rails = [name for _, name in sorted(active)]
    if primary_device not in rails:
        raise ValueError(
            f"Primary HCA {primary_device!r} has no readable ACTIVE RDMA port; "
            "check the link and sysfs visibility before using matched rails"
        )
    logger.info(
        "Auto-discovered Mooncake matched rails: primary=%s rails=%s",
        primary_device,
        rails,
    )
    return rails


def _resolve_matched_rails(
    protocol: str, ib_devices: list[str], configured_rails: str
) -> list[str]:
    value = configured_rails.strip()
    if value.lower() == "auto":
        # Check transport and primary shape before reading RDMA sysfs.
        if protocol.strip().lower() != "rdma":
            raise ValueError("ATOM_MOONCAKE_MATCHED_RAILS requires protocol=rdma")
        if len(ib_devices) != 1:
            raise ValueError(
                "Matched rails require a single primary HCA per engine; "
                "disable ib_enable_alternate_hca and use at most one ib_device"
            )
        rails = _discover_active_matched_rails(ib_devices[0])
    else:
        rails = mooncake_hca.parse_ib_devices(value)
    _validate_matched_rails(protocol, ib_devices, rails)
    return rails


def _validate_matched_rails(
    protocol: str, ib_devices: list[str], matched_rails: list[str]
) -> None:
    if not matched_rails:
        return
    if protocol.strip().lower() != "rdma":
        raise ValueError("ATOM_MOONCAKE_MATCHED_RAILS requires protocol=rdma")
    if len(ib_devices) != 1:
        raise ValueError(
            "Matched rails require a single primary HCA per engine; "
            "disable ib_enable_alternate_hca and use at most one ib_device"
        )
    if ib_devices[0] not in matched_rails or any(
        not mooncake_hca.ib_device_exists(device) for device in matched_rails
    ):
        raise ValueError(
            "Matched rails must name existing local HCAs including the primary HCA"
        )


# ZMQ side-channel message types
MSG_WRITE_REQUEST = b"write_request"
MSG_WRITE_DONE = b"write_done"
# Producer -> consumer on receipt of a write request that asks for it: starts
# the consumer's receive deadline for that rank (see _record_write_ack).
MSG_WRITE_ACK = b"write_ack"
MSG_GET_META = b"get_meta"
# How long a consumer waits for a producer's metadata on first contact.
PD_META_TIMEOUT_MS = 10_000
# PP-prefill only: consumer tells stage-0 a request's KV is fully received from
# every stage, so stage-0 may reuse the shared page table (see _record_release).
MSG_RELEASE = b"release"


# ---------------------------------------------------------------------------
# Metadata struct for bootstrap handshake
# ---------------------------------------------------------------------------


class MooncakeAgentMetadata(
    msgspec.Struct,
    omit_defaults=True,
    dict=True,
    kw_only=True,
):
    """Serializable metadata exchanged during the mooncake bootstrap."""

    engine_id: str
    rpc_port: int
    kv_caches_base_addr: list[int] | None = None
    num_blocks: int = 0
    block_len: int = 0
    has_slot_regions: bool = False
    block_base_addrs: list[int] | None = None
    block_bpb: list[int] | None = None
    slot_base_addrs: list[int] | None = None
    slot_bps: list[int] | None = None
    num_slots: int = 0
    # None from a producer that predates the field: read as an equal TP.
    tp_size: int | None = None
    # Whether this side moves per-request state at all (`transfers_state`);
    # None from a producer that predates the field: not compared.
    transfers_state: bool | None = None


def _pool_spans(meta) -> list[tuple[int, int]]:
    """The byte spans of a peer's KV regions, from its bootstrap metadata:
    each region's base and bytes per block (slot layouts), or the bases
    alone (each region runs to the next base; the last, whose size is not
    told, is left out). Each span is one registered region: a read never
    crosses into the next."""
    n = int(meta.num_blocks or 0)
    if meta.block_base_addrs and meta.block_bpb:
        return [
            (int(b), int(b) + int(w) * n)
            for b, w in zip(meta.block_base_addrs, meta.block_bpb)
        ]
    bases = sorted({int(b) for b in (meta.kv_caches_base_addr or []) if b})
    return list(itertools.pairwise(bases))


def producer_slot_bps(
    consumer_bps: list[int],
    tp_segments: list | None,
    tp_replicated: list[bool] | None,
    consumer_tp: int,
    producer_tp: int | None,
) -> list[int]:
    """The state slot widths a producer at `producer_tp` publishes for these
    consumer slots: a region its TP segments cut by head is k times wider at
    k times fewer ranks, a replicated one the same. An unknown producer TP
    (None) is read as this consumer's."""
    if producer_tp is None or consumer_tp % producer_tp:
        ratio = 1
    else:
        ratio = consumer_tp // producer_tp
    segments = tp_segments or [None] * len(consumer_bps)
    replicated = tp_replicated or [False] * len(consumer_bps)
    return [
        bps * ratio if seg is not None and not rep else bps
        for bps, seg, rep in zip(consumer_bps, segments, replicated)
    ]


def transfers_state(transfer_tensors) -> bool:
    """Whether a side moves per-request state at all, what a P/D pair must agree
    on; its kind and layout id are local (checkpoint policy, TP shard)."""
    backend = transfer_tensors.state_backend
    return backend is not None and backend.state_transfer().kind != NO_STATE_TRANSFER


# ===================================================================
# MooncakeConnectorScheduler — scheduler-side connector
# ===================================================================


def _receive_block_offset(
    num_blocks: int,
    num_source_blocks: int,
    cached: int,
    source_skip_factor: int,
    chunked: bool,
) -> int:
    """The same prefix slice for scheduler admission and worker dispatch."""
    if (
        cached < 0
        or cached >= num_blocks
        or (not chunked and cached * source_skip_factor >= num_source_blocks)
    ):
        return 0
    return cached


class MooncakeConnectorScheduler(KVConnectorSchedulerBase):
    def __init__(self, config: Config) -> None:
        kv_transfer_config = config.kv_transfer_config
        self.is_producer = (
            kv_transfer_config.get("kv_role", "kv_producer") == "kv_producer"
        )
        self.handshake_port = get_open_port()
        self.base_handshake_port = kv_transfer_config.get(
            "handshake_port", DEFAULT_HANDSHAKE_PORT
        )
        self.engine_id = "None"
        self.tp_size = config.tensor_parallel_size
        self.dp_size = config.parallel_config.data_parallel_size
        self.dp_rank = config.parallel_config.data_parallel_rank
        self.pp_size = config.pipeline_parallel_size
        self.block_size = config.kv_cache_block_size
        self.dcp_size = config.decode_context_parallel_size
        self.hash_block_size = self.block_size * self.dcp_size
        store_extra = None if self.is_producer else store_local_load_extra()
        self._store_local_load = store_extra is not None
        # Store resume (ATOM_PD_STORE_LOCAL_LOAD): a request preempted after its
        # receive loads the leading prompt chunks the Store still holds when
        # admitted again, and prefills the rest. Read per request by the
        # scheduler (`resumes_prefill_after_load`).
        self.store_resumes = self._store_local_load
        self._store_resume_lookup = (
            StoreResumeLookup(store_extra) if store_extra is not None else None
        )
        self._store_partition = (
            producer_pp_partition(store_extra) if store_extra is not None else None
        )
        # A per-request state a prefill rebuilds from its last `tokens`
        # positions (a DSpark draft ring); the Store holds no state.
        rebuild = getattr(config, "state_rebuild", None)
        self._store_rebuild_tokens = None if rebuild is None else int(rebuild.tokens)
        # req id -> (leading chunks found, when): the lookup of an admission
        # not yet allocated, reused for a while by the passes it waits.
        # (hit, when, chunks searched)
        self._store_resume_hits: dict[ReqId, tuple[int, float, int]] = {}
        # req id -> when its resume began waiting for P's saves to land
        # (`lookup_pending`, ATOM_PD_STORE_RESUME_WAIT_S).
        self._store_resume_waits: dict[ReqId, float] = {}
        # Requests whose current admission loads from the Store, and the
        # park decision of the last allocation (`should_park_for_load_after_alloc`).
        self._store_resuming: set[ReqId] = set()
        self._store_resume_park: dict[ReqId, bool] = {}
        self._store_resume_recvs: dict[ReqId, tuple[Any, list[int], dict]] = {}
        # A producer's Mooncake Store key layout ({namespace, world,
        # chunk_tokens}), set by the `multi` composite it runs in beside a
        # `mooncake_store` offload; sent to D in the handoff (`store_layout`)
        # so D can resume a request from P's objects (store resume).
        self.store_layout: dict | None = None
        # `source_retired`: the producer sources of retired requests, each
        # released to P by every worker rank at the next metadata build.
        self._pending_source_releases: list[dict] = []
        # Receives P refused before writing (``pd_recv_refused``), taken by
        # the scheduler's failure handling (`take_refused_receive`).
        self._refused_recvs: set[str] = set()
        # ATOM_PD_EVACUATE_PULL: a parallel switch's evacuation of this
        # decode keeps each streamed request's KV for the decode that carries
        # the stream on (`_claim_evacuated`); its sources, to send the workers,
        # and the requests whose blocks they still pin.
        self.serves_evacuated = (not self.is_producer) and envs.ATOM_PD_EVACUATE_PULL
        self._evacuated_to_serve: dict[ReqId, dict] = {}
        self._evacuated_pinned: set[str] = set()
        # A producer beside a Store: its sources whose save finished, as last
        # sent the workers, and the update not sent yet (`set_store_saved`).
        self._store_saved: frozenset | None = None
        self._store_saved_update: list | None = None
        # Early handoff (ATOM_PD_EARLY_HANDOFF) drives the same chunked
        # machinery from P's own early answer; the router asks for it per
        # request, only for a D that declared it can receive chunked transfer.
        early_handoff = bool(self.is_producer and envs.ATOM_PD_EARLY_HANDOFF)
        self.enable_chunked_transfer = (
            producer_chunked_transfer(kv_transfer_config)
            if self.is_producer
            else kv_transfer_config.get("enable_chunked_transfer", False)
        )
        # Early producers allocate before D's write request, subject to the
        # page/state reservation rule. There is no D-first early-answer mode.
        self._speculative = early_handoff
        self._pool_pages = 0
        if self._speculative:
            # The engine sizes the pool before it builds the scheduler.
            self._pool_pages = int(config.num_kvcache_blocks)
            if self._pool_pages <= 0:
                raise ValueError(
                    "ATOM_PD_EARLY_HANDOFF needs a sized KV pool "
                    f"(num_kvcache_blocks={self._pool_pages})"
                )
        # The pool is refined to the allocator's usable pages, and the live
        # state slots are learned, in `bind_block_manager`, which Scheduler
        # calls before any admission check.
        self._state_slots = 0
        self._state_slots_per_req = 1
        # Early sources allocated before D's report, str(request id) -> pages.
        # Keyed like `_awaiting_send`: `send_finished` may name either form.
        self._spec_pins: dict[str, int] = {}
        self._pinned_pages = 0
        # Those of them holding a per-request state slot (`has_per_req_cache`).
        self._spec_state_pins: set[str] = set()
        # Early sources allocated before D's report, str(request id) -> the
        # sequence, so a failed report (the worker retired the transfer: D was
        # told it failed) stops the prefill instead of computing for nobody.
        self._early_sources: dict[str, Sequence] = {}
        # Max-heap of the registered, not yet allocated chunked requests
        # (`_chunked_waiting`), as (-prompt pages, id); stale entries are
        # dropped lazily when they reach the top.
        self._waiting_pages: list[tuple[int, Any]] = []
        # Early requests whose front end was told to answer the router
        # (`_answer`); from then on D may reserve pages for them.
        self._answered: set[ReqId] = set()
        self._pending_early_answers: dict[ReqId, Sequence] = {}
        self._early_answer = (
            EarlyAnswerSender(early_answer_address(self.base_handshake_port))
            if early_handoff
            else None
        )
        self._chunked_receiving: dict[ReqId, Sequence] = {}
        self._chunked_admission_timeout_s = float(
            kv_transfer_config.get("chunked_admission_timeout_s", 300)
        )
        if not math.isfinite(self._chunked_admission_timeout_s) or (
            self._chunked_admission_timeout_s <= 0
        ):
            raise ValueError("chunked_admission_timeout_s must be finite and positive")
        self._chunked_waiting: dict[ReqId, tuple[Sequence, float]] = {}
        self._waiting_stateful = 0
        # Shared across unanswered queue entries until resources change.
        self._unanswered_page_room: int | None = None
        self._last_early_handoff_stats: dict[str, int] | None = None
        self._chunked_ready: set[ReqId] = set()
        self._pending_chunked_admissions: dict[ReqId, TransferId] = {}
        self.host_ip = get_ip()

        # Pending requests: req_id -> (Sequence, block ids, state slot).
        # Recv and chunked save entries hold the full block table; build_connector_meta
        # trims chunked saves to the prompt's pages (_prompt_block_ids). A non-chunked
        # save is queued already trimmed.
        self._reqs_need_recv: dict[ReqId, tuple[Any, list[int], int]] = {}
        self._reqs_need_save: dict[ReqId, tuple[Any, list[int], int]] = {}

        # Source-block ownership: the scheduler frees a finished request's HBM
        # only once every connector stops claiming it. Claimed in
        # `request_finished` -- the call that hands the peer these addresses --
        # for legacy relay. Chunked mode claims at allocation because the peer
        # can read after the first forward; it must not be preempted meanwhile.
        self._awaiting_send: set[str] = set()
        # Producer state each undispatched allocation replaced, by request id:
        # what `cancel_preadmission` restores.
        self._producer_admission_undo: dict[ReqId, tuple] = {}

        # Bidirectional transfer_id <-> request_id mapping
        self.request_id_to_transfer_id: dict[ReqId, TransferId] = {}
        self.transfer_id_to_request_id: dict[TransferId, ReqId] = {}

    @property
    def supports_pd_admission(self) -> bool:
        return not self.is_producer

    def _receive_prefix(
        self, seq, num_cached_blocks: int, geometry: tuple[int, int] | None
    ) -> tuple[int, int]:
        if geometry is None:
            return 0, 1
        # Per-request state moves whole as a slot, so it does not need a full
        # transfer: the blocks this decode already holds are skipped.
        return num_cached_blocks, self.dcp_size // geometry[1]

    def supplies_state(self, seq) -> bool:
        """A receive's producer writes the state slot whole: a state model
        with no slot regions is refused at registration."""
        params = seq.kv_transfer_params or {}
        return (
            not self.is_producer
            and seq.has_per_req_cache
            and bool(params.get("do_remote_prefill"))
        )

    def pd_receive_block_offset(self, seq, num_blocks, num_cached_blocks):
        params = seq.kv_transfer_params or {}
        if self.is_producer or not params.get("do_remote_prefill"):
            return None
        cached, factor = self._receive_prefix(
            seq, num_cached_blocks, self._remote_page_geometry(params)
        )
        # Chunked P has not allocated its source table when D reserves the
        # full prompt destination. Match worker dispatch: a missing source
        # table does not invalidate a compatible local prefix in this mode.
        return _receive_block_offset(
            num_blocks,
            len(params.get("remote_block_ids") or []),
            cached,
            factor,
            bool(params.get("chunked_transfer")),
        )

    def _remote_page_geometry(self, params: dict[str, Any]) -> tuple[int, int] | None:
        """Return ``(producer_block_size, producer_dcp_size)`` when incremental
        prefix reuse is safe.

        Prefers the explicit ``block_size`` / ``dcp_size`` wire fields. Legacy
        producers only send ``hash_block_size = block_size * dcp_size``; that
        product matches this consumer's page size (unsharded producer) or its
        virtual hash block (symmetric DCP), and nothing else.
        """

        remote_block_size = params.get("block_size")
        remote_dcp_size = params.get("dcp_size")
        if remote_block_size is not None and remote_dcp_size is not None:
            remote_block_size = int(remote_block_size)
            remote_dcp_size = int(remote_dcp_size)
            if remote_block_size != self.block_size:
                return None
            if remote_dcp_size not in (1, self.dcp_size):
                return None
            return remote_block_size, remote_dcp_size

        remote_hash_size = params.get("hash_block_size")
        if remote_hash_size == self.block_size:
            return self.block_size, 1
        if remote_hash_size == self.hash_block_size:
            return self.block_size, self.dcp_size
        return None

    def get_num_new_matched_tokens(self, seq: Sequence) -> tuple[int, bool]:
        params = seq.kv_transfer_params or {}

        if params.get("do_remote_prefill"):
            return len(seq.prompt_token_ids), True

        self._resume_record(params)
        if getattr(self, "store_resumes", False) and params.get("store_resume"):
            # No tokens counted: the load is decided against the HBM hit after
            # allocation (`_queue_store_resume`), outside any joint boundary.
            return 0, self._store_resume_hit(seq) > 0

        return 0, False

    def hbm_hit_chunk(self, seq: Sequence) -> int:
        """The Store chunk a store resume of ``seq`` loads in, when its lookup
        found chunks to load; else 0. The scheduler lowers an HBM hit off this
        grid to its floor, so the load starts there: `_queue_store_resume`
        otherwise recomputes the whole prompt (a 99k-token one took a decode
        5 s under load, holding up the receives queued behind it)."""
        params = seq.kv_transfer_params or {}
        record = params.get("store_resume")
        if params.get("do_remote_prefill") or not record:
            return 0
        if not self._store_resume_hits.get(seq.id, (0,))[0]:
            return 0
        return int(record["chunk_tokens"])

    def held_tier_hit(self, seq: Sequence) -> int:
        """Tokens a store resume of ``seq`` would load (its lookup's hit)."""
        chunk = self.hbm_hit_chunk(seq)
        return chunk * self._store_resume_hits[seq.id][0] if chunk else 0

    def _resume_record(self, params: dict) -> None:
        """An evacuated decode leg (`atom_resume`) never pulls from P: its
        store resume takes P's key layout from the router's owners or P's
        own handoff."""
        if (
            getattr(self, "store_resumes", False)
            and params.get(PD_RESUME)
            and not params.get("do_remote_prefill")
            and "store_resume" not in params
            and self.dcp_size == 1
        ):
            layout = params.get("store_owners") or params.get("store_layout")
            params["store_resume"] = (
                None
                if layout is None
                else store_resume_record(layout, self._store_partition)
            )

    def lookup_pending(self, seq: Sequence) -> bool:
        """Whether ``seq``'s store resume waits for P's saves: its source
        retired, refused it or was evacuated (``pd_source_retired``,
        ``pd_resume``), so P may still be putting the chunks its lookup did
        not find. Passed over by admission until the lookup finds every
        chunk it searched for or ``ATOM_PD_STORE_RESUME_WAIT_S`` passes since
        the first short one; then it loads what is there."""
        return self._resume_waits(seq, start=True)

    def lookup_would_defer(self, seq: Sequence) -> bool:
        return self._resume_waits(seq, start=False)

    def _resume_waits(self, seq: Sequence, *, start: bool) -> bool:
        if not getattr(self, "store_resumes", False):
            return False
        params = seq.kv_transfer_params or {}
        if params.get("do_remote_prefill") or not (
            params.get("pd_source_retired") or params.get(PD_RESUME)
        ):
            return False
        self._resume_record(params)
        if not params.get("store_resume"):
            return False
        hit = self._store_resume_hit(seq)
        searched = self._store_resume_hits[seq.id][2]
        if hit >= searched:
            self._store_resume_waits.pop(seq.id, None)
            return False
        now = time.monotonic()
        since = self._store_resume_waits.get(seq.id)
        if since is None:
            if not start:
                return envs.ATOM_PD_STORE_RESUME_WAIT_S > 0
            since = self._store_resume_waits[seq.id] = now
            logger.info(
                "[PD-STORE-RESUME] seq=%s: %d of %d chunks in the Store; waiting "
                "up to %.0fs for its source's saves",
                seq.id,
                hit,
                searched,
                envs.ATOM_PD_STORE_RESUME_WAIT_S,
            )
        if now - since < envs.ATOM_PD_STORE_RESUME_WAIT_S:
            return True
        if start:
            logger.warning(
                "[PD-STORE-RESUME] seq=%s: waited %.0fs, %d of %d chunks in the "
                "Store; loading those",
                seq.id,
                now - since,
                hit,
                searched,
            )
        return False

    # Seconds a re-admission's Store lookup is reused while it waits.
    _STORE_RESUME_LOOKUP_TTL_S = 2.0

    def _store_resume_hit(self, seq: Sequence) -> int:
        """Leading prompt chunks of a preempted ``seq`` every P object of which
        the Store holds, short enough that the prefill after them rebuilds the
        request's per-request state (`StateRebuild.tokens`); 0 for none."""
        now = time.monotonic()
        cached = self._store_resume_hits.get(seq.id)
        if cached is not None and now - cached[1] < self._STORE_RESUME_LOOKUP_TTL_S:
            return cached[0]
        record = seq.kv_transfer_params["store_resume"]
        chunk = int(record["chunk_tokens"])
        # One token at least is prefilled: its logits are the next decode's.
        limit = min(seq.num_prompt_tokens, seq.num_tokens - 1) // chunk
        if seq.has_per_req_cache:
            if self._store_rebuild_tokens is None or self.dcp_size != 1:
                limit = 0
            else:
                limit = min(
                    limit, (seq.num_tokens - self._store_rebuild_tokens) // chunk
                )
        hit = 0
        if limit > 0 and self.dcp_size == 1 and chunk % self.block_size == 0:
            if "hashes" not in record:
                # The prompt is immutable: hashed once, at the first resume.
                from atom.kv_transfer.offload.kv_store.keys import (
                    chain_seed,
                    chunk_hash_chain,
                )

                record["hashes"] = chunk_hash_chain(
                    seq.token_ids[: seq.num_prompt_tokens],
                    chunk,
                    seed=chain_seed(getattr(seq, "cache_seed", None)),
                ).hex()
            hit = self._store_resume_lookup.leading_chunks(
                record["namespace"],
                int(record["world"]),
                bytes.fromhex(record["hashes"]),
                limit,
            )
        logger.info(
            "[PD-STORE-RESUME] seq=%s lookup: %d of %d prompt chunks in the Store "
            "(searched %d, num_tokens=%d)",
            seq.id,
            hit,
            seq.num_prompt_tokens // chunk,
            max(limit, 0),
            seq.num_tokens,
        )
        self._store_resume_hits[seq.id] = (hit, now, max(limit, 0))
        return hit

    def _queue_store_resume(self, seq: Sequence) -> None:
        """After a re-admission's allocation: queue the Store load of the hit
        past the HBM hit, or decide not to park (a hit the HBM covers, or an
        HBM hit off the chunk grid, which a chunk load cannot continue)."""
        self._store_resuming.discard(seq.id)
        self._store_resume_waits.pop(seq.id, None)
        found = self._store_resume_hits.pop(seq.id, None)
        if found is None:
            return
        record = seq.kv_transfer_params["store_resume"]
        chunk = int(record["chunk_tokens"])
        end = found[0] * chunk
        cached = seq.num_cached_tokens
        park = end > cached and cached % chunk == 0
        self._store_resume_park[seq.id] = park
        if not park:
            logger.info(
                "[PD-STORE-RESUME] seq=%s: prefills from its HBM hit %d "
                "(Store hit %d)",
                seq.id,
                cached,
                end,
            )
            return
        plan = store_resume_plan(
            record, bytes.fromhex(record["hashes"]), cached // chunk, found[0]
        )
        self._store_resume_recvs[seq.id] = (seq, list(seq.block_table), plan)
        self._store_resuming.add(seq.id)
        # The scheduler's wake marks these cached (`_mark_offload_load_ready`).
        seq.offload_loaded_tokens = end
        logger.info(
            "[PD-STORE-RESUME] seq=%s: loads tokens [%d, %d) from the Store, "
            "prefills [%d, %d)",
            seq.id,
            cached,
            end,
            end,
            seq.num_tokens,
        )

    def source_retired(
        self, host: str, handshake_port: int, seqs=(), still_served=()
    ) -> dict:
        """Stop pulling from the producer at ``host``:``handshake_port`` (the
        ``remote_host`` / ``remote_handshake_port`` its handoff names,
        `producer_endpoint`) every request of ``seqs`` (the scheduler's
        waiting queue) whose write request has not gone out: one still
        waiting for its allocation, whose ``do_remote_prefill`` is still set
        (allocation clears it and queues the write request, which the
        workers send in that step).

        Such a request becomes a local one: with ``ATOM_PD_STORE_LOCAL_LOAD``
        and the router's ``store_owners`` a store resume (the leading run of
        P's prompt chunks the Store holds loads, the rest prefills), else a
        plain recompute. P's source is released at the next metadata build
        (``MSG_RELEASE`` from every worker rank to P's stage 0, as after a
        receive), so P frees its blocks and refuses a late write request.

        Kept pulling (``pulling``): requests already allocated (their write
        request is out), chunked transfers (P streams them as it prefills) and
        decode legs whose prefill kept the media (they cannot prefill here).
        A write request P refuses for a retired source turns into the same
        local prefill (`take_refused_receive`). Also kept pulling: the
        transfer ids of ``still_served``, which the retiring P still serves
        (their Store save is in flight; `EngineCore.pd_retire`)."""
        resumed: list[str] = []
        pulling: list[str] = []
        if self.is_producer:
            return {"resumed": resumed, "pulling": pulling}
        served = {str(tid) for tid in still_served or ()}
        for seq in seqs:
            params = seq.kv_transfer_params or {}
            if str(params.get("remote_host")) != str(host) or int(
                handshake_port
            ) != _int_or(params.get("remote_handshake_port"), -1):
                continue
            if not params.get("do_remote_prefill"):
                if (
                    seq.status == SequenceStatus.WAITING_FOR_REMOTE_KVS
                    and seq.id not in self._store_resuming
                ):
                    pulling.append(str(seq.id))
                continue
            if (
                params.get("chunked_transfer")
                or leaves_media_on_prefill(params)
                or str(params.get("transfer_id")) in served
            ):
                pulling.append(str(seq.id))
                continue
            self._retire_receive(seq, params)
            resumed.append(str(seq.id))
        logger.warning(
            "[PD-SOURCE-RETIRED] producer %s:%s retired: %d waiting request(s) "
            "no longer pull from it (%s), %d keep pulling",
            host,
            handshake_port,
            len(resumed),
            "store resume" if self.store_resumes else "recompute",
            len(pulling),
        )
        return {"resumed": resumed, "pulling": pulling}

    def take_refused_receive(self, seq: Sequence) -> bool:
        """Whether ``seq``'s failed receive is one P refused before writing
        (a source it retired or gave up, ``pd_recv_refused``); then ``seq``
        becomes a local prefill, a store resume where P's key layout is
        known, which the scheduler re-admits instead of aborting it."""
        key = str(seq.id)
        params = seq.kv_transfer_params
        resumed = bool((params or {}).get(PD_RESUME))
        if key not in self._refused_recvs and not resumed:
            return False
        self._refused_recvs.discard(key)
        if params is None:
            return True
        if resumed and params.get("first_token_id") is not None:
            # A pull from an evacuated decode: the client has its first
            # token already, so it is an output of the recompute, not one to
            # sample again.
            resume_outputs(seq, [params.pop("first_token_id")])
        params["do_remote_prefill"] = False
        params["pd_source_retired"] = True
        params.pop("store_plan", None)
        if not getattr(self, "store_resumes", False):
            params.pop("store_resume", None)
        return True

    def _retire_receive(self, seq: Sequence, params: dict) -> None:
        """Turn ``seq``'s unsent P/D receive into a local prefill (a store
        resume where P's key layout is known) and queue P's release."""
        self._queue_source_release(seq, params)
        params["do_remote_prefill"] = False
        params["pd_source_retired"] = True
        owners = params.pop("store_owners", None)
        layout = owners if owners is not None else params.get("store_layout")
        params.pop("store_plan", None)
        if (
            getattr(self, "store_resumes", False)
            and layout is not None
            and self.dcp_size == 1
        ):
            record = store_resume_record(layout, self._store_partition)
            if record is not None:
                params["store_resume"] = record

    def _queue_source_release(self, seq: Sequence, params: dict) -> None:
        """Queue the release of ``seq``'s unpulled source, which every worker
        rank sends at the next metadata build (`_release_retired_sources`)."""
        self._pending_source_releases.append(
            {
                "transfer_id": params.get("transfer_id", seq.id),
                "host": str(params.get("remote_host")),
                "handshake_port": _int_or(params.get("remote_handshake_port"), 0),
                "dp_rank": _int_or(params.get("remote_dp_rank"), 0),
                "dp_size": max(1, _int_or(params.get("remote_dp_size"), 1)),
                "tp_size": max(
                    1,
                    _int_or(params.get("tp_size", params.get("remote_tp_size")), 1),
                ),
                "pp_size": max(1, _int_or(params.get("remote_pp_size"), 1)),
            }
        )

    def has_pending_source_releases(self) -> bool:
        """Whether a retired source still waits for its release to go out."""
        return bool(getattr(self, "_pending_source_releases", None))

    def resumes_prefill_after_load(self, seq: Sequence) -> bool:
        """Whether ``seq``'s pending load is a store resume: its completion
        resumes a suffix prefill, not a P/D receive's first decode."""
        return seq.id in self._store_resuming

    def should_park_for_load_after_alloc(self, seq: Sequence) -> bool:
        return self._store_resume_park.pop(seq.id, True)

    def _prompt_block_ids(self, seq: Sequence, block_ids: list[int]) -> list[int]:
        """The pages of `block_ids` that hold `seq`'s prompt, all D allocates.

        P can hold more: MTP lookahead pages, and with deferred output the page
        a finished prefill's one extra step takes when the prompt fills its
        last page. D computes the first token's KV itself, and the producer
        aborts the send unless D's destination page count equals
        ceil(source pages / src_block_skip_factor).
        """
        page_tokens = self.block_size * self.dcp_size
        return block_ids[: -(-seq.num_prompt_tokens // page_tokens)]

    def build_connector_meta(self) -> ConnectorMetadata:
        # Sweep even behind a capacity-blocked head, and on idle PP ticks.
        # Expiry queues the existing cancellation protocol; it never frees D's
        # advertised pages or an admitted producer's source allocation here.
        now = time.monotonic()
        for seq, deadline in list(self._chunked_waiting.values()):
            self._expire_chunked_admission(seq, deadline, now)
        meta = ConnectorMetadata()
        meta.request_id_to_transfer_id = self.request_id_to_transfer_id
        meta.chunked_admissions = self._pending_chunked_admissions
        self._pending_chunked_admissions = {}

        for req_id, (req, block_ids, slot_idx) in self._reqs_need_recv.items():
            assert req.kv_transfer_params is not None
            req.kv_transfer_params["local_slot_index"] = slot_idx
            meta.add_new_req_to_recv(
                request_id=req_id,
                local_block_ids=block_ids,
                kv_transfer_params=req.kv_transfer_params,
                local_swa_block_ids=_swa_ring_ids(req),
            )
        resumes = getattr(self, "_store_resume_recvs", None)
        if resumes:
            for req_id, (_, block_ids, plan) in resumes.items():
                meta.reqs_to_recv[req_id] = ReqMeta(
                    local_block_ids=block_ids,
                    remote_block_ids=[],
                    remote_host="",
                    remote_port=0,
                    remote_handshake_port=0,
                    remote_engine_id="",
                    tp_size=1,
                    remote_dp_size=1,
                    store_plan=plan,
                    store_resume=True,
                )
            resumes.clear()
        releases = getattr(self, "_pending_source_releases", None)
        if releases:
            meta.sources_to_release = list(releases)
            releases.clear()
        evacuated = getattr(self, "_evacuated_to_serve", None)
        if evacuated:
            meta.evacuated_sources = dict(evacuated)
            evacuated.clear()
        if getattr(self, "_store_saved_update", None) is not None:
            meta.store_saved_sources = {"ids": self._store_saved_update}
            self._store_saved_update = None

        # Producer side: pass completed prefill block_ids to worker
        for req_id, (req, block_ids, slot_idx) in self._reqs_need_save.items():
            assert req.kv_transfer_params is not None
            req.kv_transfer_params["local_slot_index"] = slot_idx
            if req.kv_transfer_params.get("chunked_transfer"):
                # Pages past the prompt stay pinned on the sequence, but out
                # of both initial and final transfer metadata.
                block_ids = self._prompt_block_ids(req, block_ids)
            meta.add_new_req_to_save(
                request_id=req_id,
                local_block_ids=block_ids,
                kv_transfer_params=req.kv_transfer_params,
                local_swa_block_ids=_swa_ring_ids(req),
            )

        if self._reqs_need_recv or self._reqs_need_save:
            logger.debug(
                "[SCHEDULER] build_connector_meta: %d recv, %d save, " "id_map=%s",
                len(self._reqs_need_recv),
                len(self._reqs_need_save),
                meta.request_id_to_transfer_id,
            )
        self._reqs_need_recv.clear()
        self._reqs_need_save.clear()
        # Those allocations are now dispatched. Cancellation must drain the
        # worker's source claim, never apply preadmission rollback to them.
        self._producer_admission_undo.clear()
        if self._speculative and logger.isEnabledFor(logging.DEBUG):
            stats = self.get_early_handoff_stats()
            if stats != self._last_early_handoff_stats:
                logger.debug("[P/D early handoff] lifecycle %s", stats)
                self._last_early_handoff_stats = stats
        return meta

    def cancel_preadmission(self, seq: Sequence) -> None:
        """Undo only producer state installed by an undispatched allocation."""
        undo = self._producer_admission_undo.pop(seq.id, None)
        if undo is None or undo[0] is not seq:
            return
        if (seq.kv_transfer_params or {}).get("pd_early_handoff"):
            assert (
                seq.id not in self._answered
            ), "A committed early answer must be dispatched, not rolled back"
        _, previous_save, already_claimed, previous_waiting, was_ready = undo
        if previous_save is None:
            self._reqs_need_save.pop(seq.id, None)
        else:
            self._reqs_need_save[seq.id] = previous_save
        if not already_claimed:
            self._awaiting_send.discard(str(seq.id))
            self._unpin(seq.id)
            self._forget_early_source(seq.id)
            if (seq.kv_transfer_params or {}).get("pd_early_handoff"):
                self._pending_chunked_admissions.pop(seq.id, None)
        if previous_waiting is not None:
            self._set_waiting(*previous_waiting)
        if was_ready:
            self._chunked_ready.add(seq.id)

    def update_state_after_alloc(self, seq: Sequence) -> None:
        if self.is_producer:
            self._producer_admission_undo.setdefault(
                seq.id,
                (
                    seq,
                    self._reqs_need_save.get(seq.id),
                    str(seq.id) in self._awaiting_send,
                    self._chunked_waiting.get(seq.id),
                    seq.id in self._chunked_ready,
                ),
            )
        d_reported = seq.id in self._chunked_ready
        self._pop_waiting(seq.id)
        self._chunked_ready.discard(seq.id)
        params = seq.kv_transfer_params or {}
        if (
            self._speculative
            and params.get("pd_early_handoff")
            and not d_reported
            and str(seq.id) not in self._awaiting_send
        ):
            # Allocated before D's report: its pages wait on D until D reaches
            # P or the source is released.
            self._spec_pins[str(seq.id)] = len(seq.block_table)
            self._pinned_pages += len(seq.block_table)
            self._unanswered_page_room = None
            # Internal source registration may precede prefill (a Store-only
            # load). D learns nothing until the positive-work answer below.
            self._pending_chunked_admissions[seq.id] = params["transfer_id"]
            if seq.has_per_req_cache:
                self._spec_state_pins.add(str(seq.id))
            self._early_sources[str(seq.id)] = seq
            self._pending_early_answers[seq.id] = seq
        if params.get("chunked_transfer") and (
            self.is_producer or params.get("do_remote_prefill")
        ):
            # A D sequence may be reallocated after preemption. Its completed
            # transfer must not acquire another pending handoff on local replay.
            params["prompt_digest"] = hashlib.sha256(
                np.asarray(seq.prompt_token_ids, dtype="<i4").tobytes()
            ).hexdigest()
            if self.is_producer:
                if not self.enable_chunked_transfer:
                    raise ValueError(
                        "enable_chunked_transfer must be enabled on the producer"
                    )
                if not params.get("transfer_id"):
                    raise ValueError("chunked transfer requires a shared transfer_id")
                # Readers can start after the FIRST forward. Keep the full
                # prompt allocation pinned against preemption from here.
                self._awaiting_send.add(str(seq.id))
                params["num_prompt_tokens"] = seq.num_prompt_tokens
            else:
                self._chunked_receiving[seq.id] = seq

        if not self.is_producer:
            transfer_id = params.get("transfer_id")
            if transfer_id is not None:
                self.transfer_id_to_request_id[transfer_id] = seq.id
                self.request_id_to_transfer_id[seq.id] = transfer_id

        slot_index = seq.state_slot

        # Consumer side: queue for remote KV loading
        if params.get("do_remote_prefill"):
            assert (
                not self.is_producer
            ), "Only the decode (consumer) side handles do_remote_prefill"
            # Preserve the producer's final, possibly checkpoint-moved source
            # slot before replacing local_slot_index with the consumer's slot.
            params["remote_slot_index"] = params.get(
                "remote_slot_index", params.get("local_slot_index", -1)
            )
            self._reqs_need_recv[seq.id] = (seq, list(seq.block_table), slot_index)
            params["do_remote_prefill"] = False
            params["local_slot_index"] = slot_index
            # PD incremental: skip leading blocks already in the decode node's
            # prefix cache. Per-request state moves whole, as a slot.
            remote_geometry = self._remote_page_geometry(params)
            num_computed_blocks, src_block_skip_factor = self._receive_prefix(
                seq, seq.num_cached_tokens // self.hash_block_size, remote_geometry
            )
            if remote_geometry is None:
                logger.warning(
                    "PD incremental transfer disabled for req %s: producer "
                    "block_size=%r dcp_size=%r hash_block_size=%r, consumer "
                    "block_size=%d dcp=%d; falling back to full transfer",
                    seq.id,
                    params.get("block_size"),
                    params.get("dcp_size"),
                    params.get("hash_block_size"),
                    self.block_size,
                    self.dcp_size,
                )
            params["num_computed_blocks"] = num_computed_blocks
            params["src_block_skip_factor"] = src_block_skip_factor
            # The router's chunk owners (ATOM_PD_STORE_LOCAL_LOAD): what this
            # node's Store holds past the prefix cache, loaded before P sends.
            owners = params.pop("store_owners", None)
            # P's key layout: the router's owners, else P's own handoff.
            layout = owners if owners is not None else params.get("store_layout")
            if (
                layout is not None
                and getattr(self, "_store_local_load", False)
                and not params.get("chunked_transfer")
                and src_block_skip_factor == 1
            ):
                # P's key layout, for a store resume after a preemption.
                record = store_resume_record(layout, self._store_partition)
                if record is not None and self.dcp_size == 1:
                    params["store_resume"] = record
            if (
                owners is not None
                and getattr(self, "_store_local_load", False)
                and not params.get("chunked_transfer")
                and src_block_skip_factor == 1
            ):
                plan = store_plan(
                    owners,
                    seq.token_ids[: seq.num_prompt_tokens],
                    num_computed_blocks * self.block_size,
                    self.block_size,
                    getattr(seq, "cache_seed", None),
                )
                if plan is not None:
                    params["store_plan"] = plan
            logger.debug(
                "[SCHEDULER-CONSUMER] Queued req %s for remote KV recv "
                "(%d blocks, %d locally cached, dst_slot=%d, src_slot=%d), "
                "transfer_id=%s, remote_host=%s, remote_handshake_port=%s",
                seq.id,
                len(seq.block_table),
                num_computed_blocks,
                slot_index,
                params["remote_slot_index"],
                params.get("transfer_id"),
                params.get("remote_host"),
                params.get("remote_handshake_port"),
            )
        elif not self.is_producer and getattr(self, "store_resumes", False):
            # A re-admission (a request preempted after its receive).
            self._queue_store_resume(seq)

        # Producer side: queue block_ids for the write listener to look up
        if params.get("do_remote_decode") and params.get("chunked_transfer"):
            assert self.is_producer, "Only the producer side handles do_remote_decode"
            self._reqs_need_save[seq.id] = (seq, list(seq.block_table), slot_index)
            logger.debug(
                "Queued req %s for KV save (%d blocks, slot=%d)",
                seq.id,
                len(seq.block_table),
                slot_index,
            )

    def request_finished(self, seq: Sequence) -> None:
        params = getattr(seq, "kv_transfer_params", None) or {}
        if self.is_producer and params.get("chunked_transfer"):
            aborted = produced_no_handoff(seq)
            self._pop_waiting(seq.id)
            self._chunked_ready.discard(seq.id)
            self._forget_early_source(seq.id)
            if params.get("pd_early_handoff"):
                self._answered.discard(seq.id)
            if aborted:
                # Its cancellation is queued below. A finished source keeps
                # its pin until D reaches P or the worker reports it safe.
                self._unpin(seq.id)
            params["prefill_aborted"] = aborted
            if not aborted:
                drafts = getattr(seq, "spec_token_ids", None)
                params["prefill_handoff"] = {
                    "first_token_id": int(seq.output_tokens[0]),
                    "draft_token_ids": (
                        [int(x) for x in drafts] if drafts is not None else []
                    ),
                    "prefix_cache_hit_tokens": getattr(
                        seq, "prefix_cache_hit_tokens", 0
                    ),
                }
            # Cancellation must drain active reads before dropping the claim.
            if aborted or str(seq.id) in self._awaiting_send:
                self._reqs_need_save[seq.id] = (
                    seq,
                    list(seq.block_table),
                    seq.state_slot,
                )
            seq.kv_transfer_params_output = None
            return
        if self.is_producer and produced_no_handoff(seq):
            # No send claim protects an abort's blocks from reuse. Never
            # advertise their addresses or dispatch a queued producer save.
            self._reqs_need_save.pop(seq.id, None)
            seq.kv_transfer_params_output = None
            return

        # On D the live table, only copied into the output below; P queues a
        # list of its own.
        prefill_block_ids = seq.block_table
        if self.is_producer:
            prefill_block_ids = self._prompt_block_ids(seq, list(prefill_block_ids))

        # Claim iff we will send: the same `do_remote_decode` gate that fills
        # `_reqs_need_save`.
        if self.is_producer and (getattr(seq, "kv_transfer_params", None) or {}).get(
            "do_remote_decode"
        ):
            self._awaiting_send.add(str(seq.id))
            # A non-chunked source is published only after prefill finishes.
            # Allocation may dispatch Store loads before the P forward; caching
            # those addresses then would leave them in the worker after an
            # aborted load releases the allocation.
            self._reqs_need_save[seq.id] = (
                seq,
                prefill_block_ids,
                seq.state_slot,
            )

        first_token_id = seq.output_tokens[0] if seq.output_tokens else None
        drafts = getattr(seq, "spec_token_ids", None)
        draft_token_ids = (
            [int(x) for x in drafts] if drafts is not None and len(drafts) else []
        )
        final_state_slot = seq.state_slot
        seq.kv_transfer_params_output = {
            "do_remote_prefill": True,
            "do_remote_decode": False,
            "remote_block_ids": list(prefill_block_ids),
            # The consumer's SWA ring slot; the producer keys the SWA region
            # transfer by it. Empty for backends with no SWA state.
            "remote_swa_block_ids": _swa_ring_ids(seq),
            "remote_engine_id": self.engine_id,
            **producer_endpoint(
                host=self.host_ip,
                handshake_port=self.base_handshake_port,
                pp_size=self.pp_size,
                block_size=self.block_size,
                dcp_size=self.dcp_size,
            ),
            "remote_port": self.handshake_port,
            "tp_size": self.tp_size,
            "dp_rank": self.dp_rank,
            "hash_block_size": self.hash_block_size,
            "transfer_id": seq.id,
            "first_token_id": first_token_id,
            "draft_token_ids": draft_token_ids,
            "local_slot_index": final_state_slot,
            # Keep source and destination namespaces separate on the consumer:
            # its allocation overwrites local_slot_index with the destination.
            "remote_slot_index": final_state_slot,
            "prefix_cache_hit_tokens": getattr(seq, "prefix_cache_hit_tokens", 0),
        }
        if self.is_producer and getattr(self, "store_layout", None):
            seq.kv_transfer_params_output["store_layout"] = dict(self.store_layout)
        logger.debug(
            "[PD-STATE-SLOT] producer-finished transfer_id=%s final_src_slot=%d",
            seq.id,
            final_state_slot,
        )

        if not self.is_producer:
            transfer_id = self.request_id_to_transfer_id.pop(seq.id, None)
            if transfer_id is not None:
                self.transfer_id_to_request_id.pop(transfer_id, None)
            if params.get("do_remote_prefill") and params.get("pd_evacuated"):
                # Ended before its pull went out (aborted while waiting):
                # the evacuated decode that keeps its KV need not wait for it.
                self._queue_source_release(seq, params)
            if getattr(self, "serves_evacuated", False):
                self._claim_evacuated(seq)
            if getattr(self, "store_resumes", False):
                self._store_resume_hits.pop(seq.id, None)
                self._store_resume_waits.pop(seq.id, None)
                self._store_resuming.discard(seq.id)
                self._store_resume_park.pop(seq.id, None)

    def _claim_evacuated(self, seq: Sequence) -> None:
        """A streamed request a parallel switch evacuates (its finish reason)
        keeps its KV for the decode that carries its stream on: its blocks
        stay pinned (`should_defer_free`) and the workers serve them as a
        prefill serves its KV (`MooncakeConnector._serve_evacuated`) until
        that decode's pull ends, is refused or times out
        (``ATOM_PD_EVACUATED_SOURCE_S``). Its handoff, in
        ``kv_transfer_params_output``, is what a prefill's is, with the KV
        of the prompt and every made token but the last, which is its first
        token (`evacuation_handoff`)."""
        params = seq.kv_transfer_params or {}
        reason = seq.leave_reason or ""
        if not (
            reason.endswith(PARALLEL_SWITCH_EVACUATED)
            and params.get(PD_STREAM)
            and seq.block_table
            and self.dcp_size == 1
            and self.pp_size == 1
        ):
            return
        handoff = self.evacuation_handoff(seq)
        if handoff is None:
            return
        key = str(seq.id)
        self._awaiting_send.add(key)
        self._evacuated_pinned.add(key)
        self._evacuated_to_serve[seq.id] = {
            "block_ids": list(handoff["remote_block_ids"]),
            "swa_block_ids": list(handoff["remote_swa_block_ids"]),
            "slot_index": handoff["remote_slot_index"],
        }
        seq.kv_transfer_params_output = handoff

    def evacuation_handoff(self, seq: Sequence) -> dict | None:
        """What a decode needs to pull ``seq``'s KV from this one and decode
        on, as a prefill's handoff: the KV of the prompt and of every made
        token but the last (the blocks covering them), that last token as the
        first token, the state slot and SWA ring; None with no made token.
        Taken while ``seq`` still holds its placeholders (`_mark_finished`)."""
        real = seq.num_tokens - seq.num_placeholder_tokens
        made = list(seq.output_tokens[: max(0, real - seq.num_prompt_tokens)])
        if not made:
            return None
        context = real - 1  # the last made token has no KV yet
        blocks = list(seq.block_table[: -(-context // self.block_size)])
        return {
            "do_remote_prefill": True,
            "do_remote_decode": False,
            "remote_block_ids": blocks,
            "remote_swa_block_ids": _swa_ring_ids(seq),
            "remote_engine_id": self.engine_id,
            **producer_endpoint(
                host=self.host_ip,
                handshake_port=self.base_handshake_port,
                pp_size=self.pp_size,
                block_size=self.block_size,
                dcp_size=self.dcp_size,
            ),
            "remote_port": self.handshake_port,
            "tp_size": self.tp_size,
            "remote_tp_size": self.tp_size,
            "dp_rank": self.dp_rank,
            "remote_dp_rank": self.dp_rank,
            "remote_dp_size": self.dp_size,
            "hash_block_size": self.hash_block_size,
            "transfer_id": seq.id,
            "first_token_id": int(made[-1]),
            # The next decode verifies padding first, as after a prefill.
            "draft_token_ids": [],
            "local_slot_index": seq.state_slot,
            "remote_slot_index": seq.state_slot,
            "prefix_cache_hit_tokens": 0,
            "pd_evacuated": True,
            # The tokens the stream carried: the next decode checks them.
            "num_output_tokens": len(made),
        }

    def evacuated_pinned(self) -> int:
        """Evacuated requests whose KV still waits for (or is in) its pull."""
        return len(getattr(self, "_evacuated_pinned", ()))

    def has_idle_work(self) -> bool:
        """Work the workers need even when no step runs: retired sources to
        release, evacuated KV to serve."""
        return self.has_pending_source_releases() or bool(
            getattr(self, "_evacuated_to_serve", None)
        )

    def kv_endpoint(self) -> dict:
        """Where another server's connector reaches this one's ranks (its
        side channels): what `MooncakeConnector.connect_peers` takes."""
        return {
            "host": self.host_ip,
            "handshake_port": self.base_handshake_port,
            "tp_size": self.tp_size,
            "pp_size": self.pp_size,
            "dp_rank": self.dp_rank,
            "dp_size": self.dp_size,
        }

    def set_store_saved(self, transfer_ids) -> None:
        """The sources whose Store save finished: a retiring producer gives
        up only those (the decode loads them from the Store) and serves the
        others' pulls. Sent the workers when it changes."""
        if not self.is_producer:
            return
        saved = frozenset(transfer_ids)
        if saved != getattr(self, "_store_saved", None):
            self._store_saved = saved
            self._store_saved_update = sorted(saved, key=str)

    def should_defer_free(self, seq: Sequence) -> bool:
        return str(seq.id) in self._awaiting_send

    def pending_work_summary(self) -> dict:
        """Sends a decode has not finished pulling yet."""
        if not self.is_producer:
            return {}
        return {"pull_reqs": frozenset(self._awaiting_send)}

    def send_finished(self, req_id) -> None:
        self._awaiting_send.discard(str(req_id))
        getattr(self, "_evacuated_pinned", set()).discard(str(req_id))
        self._unpin(req_id)
        self._forget_early_source(req_id)

    def abort_send(self, seq: Sequence) -> None:
        # request_finished queued cancellation; only the aggregated
        # pd_source_safe report can retire a chunked source's existing claim.
        if not (
            self.is_producer and (seq.kv_transfer_params or {}).get("chunked_transfer")
        ):
            self.send_finished(seq.id)

    def admission_ready(self, seq: Sequence) -> bool:
        params = seq.kv_transfer_params or {}
        if not (self.is_producer and params.get("chunked_transfer")):
            return True
        if not self.enable_chunked_transfer or not params.get("transfer_id"):
            raise ValueError(
                "chunked admission requires enable_chunked_transfer and transfer_id"
            )
        if str(seq.id) in self._awaiting_send:
            return True  # Already admitted; e.g. resuming a MultiConnector load.
        if seq.status == SequenceStatus.ABORTED:
            return False
        if params.get("pd_early_handoff"):
            assert (
                seq.id not in self._answered
            ), "An answered early request must retain its dispatched send claim"
            # Not answered yet, so D knows nothing of it: nothing is
            # registered and no admission clock runs.
            return self._may_allocate_before_d(seq)
        now = time.monotonic()
        if seq.id not in self._chunked_waiting:
            self._register_waiting(seq, now)
        _, deadline = self._chunked_waiting[seq.id]
        if self._expire_chunked_admission(seq, deadline, now):
            return False
        return seq.id in self._chunked_ready

    def _register_waiting(self, seq: Sequence, now: float) -> None:
        """Wait for D's write request: start the admission clock and register
        the transfer with the worker, which reports D's arrival."""
        self._set_waiting(seq, now + self._chunked_admission_timeout_s)
        self._pending_chunked_admissions[seq.id] = seq.kv_transfer_params["transfer_id"]

    def _set_waiting(self, seq: Sequence, deadline: float) -> None:
        previous = self._chunked_waiting.get(seq.id)
        if previous is not None:
            self._waiting_stateful -= int(previous[0].has_per_req_cache)
        self._chunked_waiting[seq.id] = (seq, deadline)
        self._waiting_stateful += int(seq.has_per_req_cache)
        self._unanswered_page_room = None
        self._note_waiting(seq)

    def _pop_waiting(self, req_id: ReqId) -> None:
        previous = self._chunked_waiting.pop(req_id, None)
        if previous is not None:
            self._waiting_stateful -= int(previous[0].has_per_req_cache)
            self._unanswered_page_room = None

    # ------------------------------------------------- answering at schedule
    #
    # P answers the router (NDJSON line 1) for an early request when its
    # scheduler first schedules the request's prefill, not at DP dispatch: when
    # it commits positive prefill work (`note_scheduled_tokens`), after source
    # allocation. A Store-only early load can allocate and register its owned
    # source internally on a HOLD tick without scheduling prefill, so
    # allocation alone must not notify D. Until
    # then D knows nothing of the request, so a request queued behind P's own
    # work makes D reserve no pages and starts neither P's admission clock
    # (`chunked_admission_timeout_s`) nor the worker's lookup clock
    # (PREFILL_LOOKUP_TIMEOUT, which starts at D's write request). The answer
    # itself travels to the front end over `early_answer` (P/D-owned; the
    # engine loops and the request outputs carry nothing for it).

    def _answer(self, seq: Sequence) -> None:
        """Let `seq`'s front end answer the router now. The worker already
        tracks its allocated source."""
        transfer_id = seq.kv_transfer_params["transfer_id"]
        self._answered.add(seq.id)
        self._pending_early_answers.pop(seq.id, None)
        if self._early_answer is not None:
            self._early_answer.send(transfer_id)

    def note_scheduled_tokens(
        self, scheduled_seqs: dict[ReqId, Sequence], num_scheduled_tokens: list[int]
    ) -> None:
        """Answer only when the batch commits prefill work, before dispatch.

        Allocation has already charged pins and protected the source, even
        for an early Store load on a HOLD tick. Empty/zero-work ticks expose
        no request to D and start no admission or lookup timeout.
        """
        pending = self._pending_early_answers
        if not pending:
            return
        for seq, count in zip(scheduled_seqs.values(), num_scheduled_tokens):
            if (
                pending.get(seq.id) is seq
                and count > 0
                and seq.status != SequenceStatus.ABORTED
            ):
                self._answer(seq)
                if not pending:
                    break

    # ---------------------------------------------- allocation before D's report
    #
    # An early request may allocate its source before D reserved its pages,
    # so P's prefill overlaps the router->D->P hop. Such a source waits on D.
    # The danger is a cycle: P's pool full of sources waiting on D while D's
    # pool holds reservations for requests P has no room for.
    #
    # Rule: allocate before D only if, afterwards, the pages pinned that way
    # still leave room in P's pool for the largest other registered chunked
    # request:  pinned + pages(seq) + max_{r registered, r != seq} pages(r)
    # <= pool. Why that suffices: D learns of a request only from P's early
    # answer, after source allocation. Legacy router-chunked requests register
    # before D arrives; the rule keeps room for those D-first reservations.
    # Sources D has reserved (and every non-P/D
    # allocation) finish and free on their own, so P's pool eventually holds
    # only pins, and the room above admits whatever D reserved. A request the
    # rule refuses is not answered: it waits for the pins to drain (D reaching
    # them, or the worker's lookup timeout releasing a finished one), and D
    # holds nothing for it, so nothing waits on it. Since P answers at
    # prefill commit, every early request D knows has a dispatched source.
    # Only the legacy chunked protocol has registered, unallocated requests.

    def _prompt_pages(self, seq: Sequence) -> int:
        return -(-seq.num_prompt_tokens // (self.block_size * self.dcp_size))

    def _note_waiting(self, seq: Sequence) -> None:
        if not self._speculative:
            return
        heapq.heappush(self._waiting_pages, (-self._prompt_pages(seq), id(seq), seq.id))
        # Keep the lazy heap bounded by the live set.
        if len(self._waiting_pages) > 2 * len(self._chunked_waiting) + 64:
            self._waiting_pages = [
                (-self._prompt_pages(s), id(s), s.id)
                for s, _ in self._chunked_waiting.values()
            ]
            heapq.heapify(self._waiting_pages)

    def _largest_waiting_pages(self, exclude: Sequence | None = None) -> int:
        """Prompt pages of the largest registered, unallocated chunked request
        other than `exclude`."""
        heap = self._waiting_pages
        held = []
        try:
            while heap:
                _, identity, req_id = heap[0]
                waiting = self._chunked_waiting.get(req_id)
                if waiting is None or id(waiting[0]) != identity:
                    heapq.heappop(heap)
                elif exclude is not None and req_id == exclude.id:
                    held.append(heapq.heappop(heap))
                else:
                    return -heap[0][0]
            return 0
        finally:
            for entry in held:
                heapq.heappush(heap, entry)

    def _unpin(self, req_id) -> None:
        if self._speculative:
            pages = self._spec_pins.pop(str(req_id), None)
            if pages is not None:
                self._pinned_pages -= pages
                self._unanswered_page_room = None
            self._spec_state_pins.discard(str(req_id))

    def _forget_early_source(self, req_id) -> Sequence | None:
        """Drop and return `req_id`'s early source. Only a speculative
        connector records them (`update_state_after_alloc`), so one without
        early handoff carries no early-handoff state."""
        if not self._speculative:
            return None
        source = self._early_sources.pop(str(req_id), None)
        if source is not None:
            self._pending_early_answers.pop(source.id, None)
        return source

    def bind_block_manager(self, block_manager: Any) -> None:
        """Bound the rule by what the allocator can actually hand out: its
        usable pages (a checkpoint-enabled pool reserves a null block that
        `num_kvcache_blocks` still counts) and its live state slots."""
        if not self._speculative:
            return
        self._pool_pages = int(block_manager.kv.num_usable_blocks)
        self._state_slots = int(block_manager.num_state_slots)
        self._state_slots_per_req = int(block_manager.state_slots_per_req)
        self._unanswered_page_room = None

    def _state_room_before_d(self, seq: Sequence) -> bool:
        """The page rule, for per-request state slots: the slots pinned before
        D, plus `seq`'s, plus room for another registered stateful request."""
        other_waits = self._waiting_stateful
        if seq.id in self._chunked_waiting:
            other_waits -= int(self._chunked_waiting[seq.id][0].has_per_req_cache)
        requests = len(self._spec_state_pins) + 1 + int(other_waits > 0)
        return requests * self._state_slots_per_req <= self._state_slots

    def _may_allocate_before_d(self, seq: Sequence) -> bool:
        if not self._speculative:
            return False
        if seq.has_per_req_cache and not self._state_room_before_d(seq):
            return False
        if seq.id not in self._chunked_waiting:
            # Refused queue entries do not mutate resources. Clean the heap
            # once per resource change, not once for every waiting request.
            if self._unanswered_page_room is None:
                self._unanswered_page_room = (
                    self._pool_pages
                    - self._pinned_pages
                    - self._largest_waiting_pages()
                )
            room = self._unanswered_page_room
        else:
            room = (
                self._pool_pages - self._pinned_pages - self._largest_waiting_pages(seq)
            )
        return self._prompt_pages(seq) <= room

    def get_early_handoff_stats(self) -> dict[str, int]:
        """Read-only, O(1) lifecycle counters; also logged on change at DEBUG."""
        return {
            "pinned_pages": self._pinned_pages,
            "pinned_requests": len(self._spec_pins),
            "state_pins": len(self._spec_state_pins),
            "early_sources": len(self._early_sources),
            "registered_waiting": len(self._chunked_waiting),
            "stateful_waiting": self._waiting_stateful,
            "answered": len(self._answered),
            "send_claims": len(self._awaiting_send),
        }

    def _expire_chunked_admission(
        self, seq: Sequence, deadline: float, now: float
    ) -> bool:
        if now < deadline:
            return False
        logger.warning(
            "Chunked P/D admission timed out for request %s before source allocation",
            seq.id,
        )
        seq.status = SequenceStatus.ABORTED
        seq.leave_reason = "aborted"
        self.request_finished(seq)
        self._pending_chunked_admissions.pop(seq.id, None)
        return True

    def source_blocks_released(self, seq: Sequence) -> None:
        """No block-lifetime state remains after the send claim is retired."""

    def process_pd_completions(self, output: KVConnectorOutput) -> KVConnectorOutput:
        for completion in list(output.connector_completions):
            if completion.channel == "pd_source_safe":
                output.finished_sending.add(completion.operation_id)
                output.connector_completions.discard(completion)
            elif completion.channel == "pd_recv_refused":
                # Before the failure it comes with: `take_refused_receive`.
                self._refused_recvs.add(str(completion.operation_id))
                output.connector_completions.discard(completion)
            elif completion.channel == "pd_admission_ready":
                # A source allocated before this report no longer waits on D
                # (or, on failure, was already retired by the worker).
                self._unpin(completion.operation_id)
                source = self._forget_early_source(completion.operation_id)
                pending = self._chunked_waiting.get(completion.operation_id)
                if pending is not None:
                    seq, _ = pending
                    if completion.succeeded:
                        self._chunked_ready.add(seq.id)
                    else:
                        # Retired IDs cannot authorize a new source allocation.
                        seq.status = SequenceStatus.ABORTED
                elif source is not None and not completion.succeeded:
                    # Allocated before D, and the worker has since retired the
                    # transfer (e.g. it expired D's write request as an orphan
                    # while this rank was stuck in a long step): D was told it
                    # failed and no reader will come. Stop the prefill the way
                    # a waiting request is refused above: mark it aborted. An
                    # allocated source is never preempted, so it is running,
                    # and `Scheduler.abort_request` marks a running request
                    # just so; the step's postprocess finishes it as aborted
                    # (one still waiting on a load is reclaimed by the next
                    # pass), and its cancellation retires the send claim
                    # (`pd_source_safe`).
                    logger.warning(
                        "P/D early source %s: transfer retired before D "
                        "reached P; aborting its prefill",
                        source.id,
                    )
                    source.status = SequenceStatus.ABORTED
                output.connector_completions.discard(completion)
        for req_id, handoff in output.received_handoffs.items():
            seq = self._chunked_receiving.pop(req_id, None)
            if seq is not None:
                seq.prefix_cache_hit_tokens = handoff.prefix_cache_hit_tokens
                seq.kv_transfer_params.update(
                    {
                        "first_token_id": handoff.first_token_id,
                        "draft_token_ids": list(handoff.draft_token_ids),
                        "prefix_cache_hit_tokens": handoff.prefix_cache_hit_tokens,
                    }
                )
        output.received_handoffs.clear()
        for req_id in output.failed_recving:
            self._chunked_receiving.pop(req_id, None)
        return output


# ===================================================================
# MooncakeConnector — worker-side connector (runs inside each TP rank)
# ===================================================================


def _pack_unit_layout(pages) -> bytes | None:
    """Each PAGE region's spec, head runs and width, packed once for producers;
    None unless every region names its unit (an MLA target names none)."""
    specs = [page.unit_spec for page in pages]
    if not specs or None in specs:
        return None
    return msgpack.dumps(
        [
            [*astuple(page.unit_spec), page.head_major_runs, page.region.unit_bytes]
            for page in pages
        ]
    )


@dataclass(frozen=True)
class _UnitPlan:
    """Where a producer's PAGE regions land on one consumer rank."""

    cmap: list[int]
    # Per region, when cutting heads: (consumer block bytes, slice rows, their
    # staged gather).
    cuts: list[tuple[int, np.ndarray, GatherLayout]] | None
    num_consumer_regions: int = 0


@dataclass
class _PendingHandoff:
    """A chunked receive's prefill handoff, which every PP stage must agree on."""

    metadata: dict | None = None
    failed: bool = False
    # A landing receive settles in LandingReceiver, outside the write-done
    # tables, so its stages are counted here before their handoffs fold in.
    landing_nonce: int | None = None
    expected: int = 0
    stages: set[int] = field(default_factory=set)

    def fold(self, req_id: ReqId, success: bool, handoff: dict | None) -> bool:
        """Fold one stage's result in; returns whether the receive still holds."""
        if success:
            try:
                PrefillHandoff.from_wire(req_id, handoff)
            except (TypeError, ValueError):
                success = False
        if not success or (self.metadata is not None and self.metadata != handoff):
            self.failed = True
        else:
            self.metadata = handoff
        return not self.failed


class _RdmaBatch:
    """Descriptors queued for one RDMA write, flushed every `limit` entries."""

    def __init__(self, write, limit: int):
        self._write, self._limit = write, limit
        self.src: list[int] = []
        self.dst: list[int] = []
        self.size: list[int] = []
        self.count = self.nbytes = 0

    def add(self, srcs: np.ndarray, dsts: np.ndarray, lens: np.ndarray) -> bool:
        if not len(srcs) == len(dsts) == len(lens):
            raise ValueError("RDMA source, destination and size counts disagree")
        start = 0
        while start < len(srcs):
            stop = min(len(srcs), start + self._limit - len(self.src))
            self.src.extend(srcs[start:stop].tolist())
            self.dst.extend(dsts[start:stop].tolist())
            self.size.extend(lens[start:stop].tolist())
            self.count += stop - start
            self.nbytes += int(lens[start:stop].sum())
            start = stop
            if len(self.src) == self._limit and not self.flush():
                return False
        return True

    def flush(self) -> bool:
        if not self.src:
            return True
        if not self._write(self.src, self.dst, self.size):
            return False
        self.src, self.dst, self.size = [], [], []
        return True


class _SendTransfer(threading.local):
    """Per send-worker thread: whether its current transfer posted an RDMA
    write. The class default (True: it may have) is what a read outside a
    transfer sees, on every thread."""

    posted = True


class MooncakeConnector(KVConnectorBase):
    """Worker-side KV cache connector using Mooncake push-mode RDMA.

    Mooncake uses a push/WRITE model: the prefill (producer) node writes
    KV cache data directly into the decode (consumer) node's registered
    GPU memory via ``batch_transfer_sync_write``.
    """

    # Class-level default so every construction path has a rail pool to read.
    # ``__init__`` overwrites it, but the transfer path also runs on instances
    # built without it (tests use ``object.__new__``) and on instances whose
    # ``__init__`` aborted before the matched-rail block; both must fall back to
    # the single shared ``transfer_engine`` instead of raising AttributeError.
    _rail_pool: RailEnginePool | None = None

    def __init__(self, config: Config) -> None:
        self.tp_rank = get_tp_group().rank_in_group
        self.dp_rank = get_dp_group().rank_in_group
        self.tp_size = get_tp_group().world_size
        self.dp_size = get_dp_group().world_size
        self.pp_rank = config.parallel_config.pipeline_parallel_rank
        self.pp_size = config.pipeline_parallel_size
        self.num_hidden_layers = config.hf_config.num_hidden_layers
        self.block_size = config.kv_cache_block_size
        # The consumer ships its DCP topology in the write_request; the
        # producer relayouts on the way out and keeps dcp_size == 1 of its own.
        self.dcp_size = config.decode_context_parallel_size
        self.dcp_rank = get_dcp_group().rank_in_group if self.dcp_size > 1 else 0
        self.dcp_interleave_size = config.dcp_config.interleave_size
        # Global index of this stage's first layer; consumer regions are ordered
        # over all layers, so a producer stage writes at this layer offset.
        self._start_layer = 0
        self._num_local_layers = 0

        kv_transfer_config = config.kv_transfer_config
        # Mooncake's P2P handshake and ZMQ notifications need a routable TCP
        # address. Honor ATOM_HOST_IP via get_ip(); an HCA's RoCE address may
        # only support RDMA traffic and must not replace the control address.
        self.local_ip = get_ip()
        self._local_ping_port = get_open_port()

        self.is_producer = (
            kv_transfer_config.get("kv_role", "kv_producer") == "kv_producer"
        )
        self.is_consumer = not self.is_producer
        # ATOM_PD_STORE_LOCAL_LOAD: this node's Store chunks, loaded before the
        # write request (store_local_load); built in register_kv_caches.
        self._store_local_extra = store_local_load_extra() if self.is_consumer else None
        self._store_loader: StoreLocalLoader | None = None
        self._store_config = config

        # Networking config
        self.http_port = kv_transfer_config.get("http_port", 8000)
        self.request_address = f"{self.local_ip}:{self.http_port}"
        self.protocol = kv_transfer_config.get("protocol", MOONCAKE_DEFAULT_PROTOCOL)

        # Side channel port (ZMQ) — deterministic from config for proxy relay
        self.base_handshake_port = kv_transfer_config.get(
            "handshake_port", DEFAULT_HANDSHAKE_PORT
        )
        self._side_channel_port = self.base_handshake_port + _port_offset(
            self.dp_rank,
            self.tp_rank,
            self.tp_size,
            self.pp_rank,
            self.pp_size,
            self.dp_size,
        )

        # --- Mooncake TransferEngine initialization ---
        if not _MOONCAKE_AVAILABLE:
            raise RuntimeError(
                "Mooncake is not installed but kv_connector='mooncake' was requested. "
                "Install the mooncake package to use push-mode transfers."
            )

        # Determine which RDMA device this TP rank should use. TCP is
        # intentionally initialized with an empty device filter so Mooncake
        # cannot activate an available HCA as an alternate path.
        # By default, register only with the GPU's PCIe-local NIC. Alternate-HCA
        # mode registers a single engine on multiple NICs. On rail-isolated fabrics,
        # matched-rail mode instead selects a single-HCA engine per request.
        configured_ib_device = (
            kv_transfer_config.get("ib_device", "") or envs.ATOM_MOONCAKE_IB_DEVICE
        )
        enable_alternate_hca = bool(
            kv_transfer_config.get("ib_enable_alternate_hca", False)
        )
        hca_count = int(kv_transfer_config.get("ib_hca_count", 8))
        gpu_bdf: str | None = None
        if self.protocol.strip().lower() != "tcp" and not configured_ib_device:
            # The GPU this rank drives, whatever *_VISIBLE_DEVICES masks it.
            gpu_bdf = gpu_pci_bdf(torch.cuda.current_device())
        ib_devices = mooncake_hca.select_ib_devices(
            self.protocol,
            configured_ib_device,
            gpu_bdf,
            enable_alternate_hca=enable_alternate_hca,
            hca_count=hca_count,
        )
        ib_device = ",".join(ib_devices)
        self.ib_devices = ib_devices
        matched_rails = _resolve_matched_rails(
            self.protocol, ib_devices, envs.ATOM_MOONCAKE_MATCHED_RAILS
        )
        # Advertise only an unambiguous, single-HCA destination. An engine
        # registered on multiple NICs can still choose an unreachable rail.
        self.ib_device = ib_devices[0] if len(ib_devices) == 1 else None
        self._rail_pool = None
        if self.protocol.strip().lower() == "tcp":
            logger.info("Mooncake TCP selected; RDMA device selection is disabled")
        elif not configured_ib_device:
            logger.info(
                "Auto-selecting RDMA devices %s for GPU %s (tp_rank=%d)",
                ib_device,
                gpu_bdf,
                self.tp_rank,
            )

        self._init_transfer_engine(ib_device)

        if matched_rails and self.is_producer:
            # _resolve_matched_rails requires exactly one primary HCA.
            primary_ib_device = ib_devices[0]
            self._rail_pool = RailEnginePool(
                TransferEngine,
                self.transfer_engine,
                primary_ib_device,
                matched_rails,
                # Every engine uses the reachable control address. Each
                # engine's device filter independently selects its RDMA rail.
                local_ip_for_device=lambda _device: self.local_ip,
                # Same thread setup as the send workers that used to run
                # this registration (_make_send_executor).
                thread_initializer=lambda: torch.cuda.set_device(self._cuda_device),
            )
            logger.info(
                "Mooncake matched rails enabled: primary=%s rails=%s",
                primary_ib_device,
                matched_rails,
            )

        self.block_len: int = config.kv_cache_block_size
        self._kv_staging_reserve = staging_reserve_bytes(config)
        self._page_staging_enabled = minimax_page_staging(config)
        self._landing_spec = landing_spec(config)

        # --- Producer: thread pool for RDMA writes ---
        self._cuda_device = torch.cuda.current_device()
        self._num_send_workers = (
            send_worker_count(kv_transfer_config) if self.is_producer else 0
        )
        if self.is_producer:
            self._send_executor = self._make_send_executor()
        else:
            # Consumer: write requests queue here and one daemon worker posts
            # them, in issue order, once the GPU work queued ahead of each
            # one's fence finished (`_post_queued_write_requests`). A post it fails is
            # raised on the engine thread at the next `get_finished`, as it was
            # when sent inline, and is fatal to this consumer.
            self._write_queue: list[tuple[str, list[bytes]]] = []
            # (number of write requests of one receive, the compute-stream
            # event recorded once its destination memory was assigned, or
            # None), in queue order; see
            # `_post_queued_write_requests`.
            self._write_fences: list[tuple[int, torch.cuda.Event | None]] = []
            self._write_cv = threading.Condition()
            self._write_closed = False
            self._write_thread: threading.Thread | None = None
            self._write_request_error: BaseException | None = None
            # Producer side channels whose slot layout was checked
            # (`_verify_producer`).
            self._verified_producers: set[str] = set()
            # ATOM_PD_EVACUATE_PULL: this decode serves an evacuated request's
            # KV to the decode that carries it on, as a prefill serves its
            # KV: a write listener and send workers of its own.
            self._serves_evacuated = envs.ATOM_PD_EVACUATE_PULL
            if self._serves_evacuated:
                self._num_send_workers = send_worker_count(kv_transfer_config)
                self._send_executor = self._make_send_executor()

        self._init_transfer_state()

    def _init_transfer_state(self) -> None:
        """What registration and the transfers fill in, from defaults that read no
        config: the P->D send process builds it too."""
        # --- Producer: finished prefills no decode has asked for yet ---
        # transfer_id -> when its KV was reported complete; and those given up
        # (`_expire_unpulled_sources`), whose late write requests are refused.
        self._unpulled_lock = threading.Lock()
        self._unpulled: OrderedDict[TransferId, float] = OrderedDict()
        self._given_up_sources: OrderedDict[TransferId, None] = OrderedDict()
        # Asked for, maybe before its completion was reported (the send
        # process hears of both on different channels): never clocked.
        self._asked_sources: OrderedDict[TransferId, None] = OrderedDict()
        # An evacuating decode's sources (`_serve_evacuated`): transfer id ->
        # when it is given up, and those whose transfer runs now.
        self._evacuated_lock = threading.Lock()
        # A producer beside a Store (`set_store_saved`): the sources whose save
        # finished; None until the scheduler first says, and then a retiring
        # producer gives up every unpulled source, as before.
        self._store_saved_sources: frozenset | None = None
        self._evacuated_deadlines: dict[TransferId, float] = {}
        self._evacuated_inflight: set[TransferId] = set()
        # (when last looked, whether ATOM_PD_RETIRE_FILE existed then)
        self._retire_seen: tuple[float, bool] = (0.0, False)
        # --- KV cache state (populated in register_kv_caches) ---
        self.kv_caches: dict[str, Any] | None = None
        self.kv_caches_base_addr: list[int] = []
        self._per_block_bytes_list: list[int] = []
        self._block_region_roles: list[str | None] = []
        # Per PAGE region: its head runs, and its spec where the backend names
        # its units (MHA); `_unit_layout` is the three packed for a producer.
        self._block_head_major_runs: tuple[tuple[int, tuple[int, ...]] | None, ...] = ()
        self._block_unit_specs: tuple[PageUnitSpec, ...] | None = None
        self._unit_layout: bytes | None = None
        self._unit_plans: dict[tuple, _UnitPlan] = {}
        self._fp4_index_layout: bool = False
        self.kv_cache_shape: tuple[int, ...] | None = None
        self.num_blocks: int = 0
        self._per_block_bytes: int = 0

        # --- region-based transfer state (populated in register_kv_caches) ---
        self._has_slot_regions: bool = False
        self._transfers_state: bool = False
        # (base_addr, bytes_per_block) per region
        self._block_regions: list[tuple[int, int]] = []
        self._block_region_consumer_indices: list[int] | None = None
        # Sliding-window regions, keyed by the request's state slot (not by the
        # compressed block_table above). Kept whole rather than as
        # `(base, unit)` because a window region may be reverse-indexed, and
        # `KVTransferRegion.unit_addr` is the only place that knows.
        self._swa_block_regions: list[KVTransferRegion] = []
        # (base_addr, bytes_per_slot) per region
        self._slot_regions: list[tuple[int, int]] = []
        self._slot_region_consumer_indices: list[int] | None = None
        self._slot_region_tp_segments: list[tuple[int, ...] | None] | None = None
        self._slot_region_tp_replicated: list[bool] | None = None
        self._gather_slot = None
        self._scatter_slot = None
        self._staging_base_addr: int = 0
        self._staging_slot_bytes: int = 0
        self._staging_pool_size: int = 0
        self._staging_slots = SlotPool()
        self._index_staging_pool_size: int = 0
        self._index_staging_chunk_pages: int = 0
        self._index_staging_slots = SlotPool()
        self._prepare_sharded_index = None
        self._gather_sharded_index = None
        # Shared transport buffers; the plan owns topology and byte addressing.
        self._kv_staging: torch.Tensor | None = None
        self._kv_staging_slots = SlotPool()
        self._kv_source_views = {}
        self._send_worker_streams = threading.local()
        self._landing: LandingReceiver | None = None
        self._landing_credits = LandingCredits() if self.is_producer else None

        # --- Producer: completed prefill block_ids cache (TP-TP only) ---
        # Populated from ConnectorMetadata.reqs_to_save each step; a PP stage
        # takes blocks and slot from the consumer's write request instead.
        self._completed_prefills: dict[ReqId, dict] = {}
        self._kv_cache_ready_events: dict[ReqId, torch.cuda.Event] = {}
        # (recorded at, event, req_ids) per prefill batch, oldest first.
        self._kv_cache_ready_batches: deque[
            tuple[float, torch.cuda.Event, list[ReqId]]
        ] = deque()
        # Stands in for every ready event past its TTL: long complete, so a
        # late transfer that waits on it waits on nothing.
        self._kv_ready_done_event: torch.cuda.Event | None = None
        # Requests that hold the stand-in, oldest first (a dict as an ordered set).
        self._kv_ready_expired: dict[ReqId, None] = {}
        self._completed_prefills_lock = threading.Lock()
        self._completed_prefills_cv = threading.Condition(self._completed_prefills_lock)
        self._chunked_prefills: dict[ReqId, ChunkedPrefill] = {}
        self._chunked_local_ids: dict[ReqId, ReqId] = {}
        # Retired transfer id -> whether `pd_source_safe` was reported for it
        # (`_retire_chunked_transfer`).
        self._retired_chunked_transfers: OrderedDict[ReqId, bool] = OrderedDict()
        self._pending_chunked_requests: list[tuple[dict, float]] = []
        self._received_handoffs: dict[ReqId, PrefillHandoff] = {}
        self._pending_handoffs: dict[ReqId, _PendingHandoff] = {}
        self._chunked_admissions: dict[ReqId, TransferId] = {}
        self._admission_results: set[ConnectorCompletion] = set()
        self._transfer_refcount: dict[ReqId, int] = {}
        self._transfer_refcount_lock = threading.Lock()

        # --- Consumer: pending receive tracking ---
        self._pending_recv: set[ReqId] = set()
        self._pending_recv_blocks: dict[ReqId, list[int]] = {}
        self._pending_recv_slots: dict[ReqId, tuple[int, int]] = {}
        # Write-done notifications still expected per request. Under PP-prefill a
        # request is served by one producer stage per port, so the consumer must
        # collect ``remote_pp_size`` notifications before the receive is complete.
        self._pending_recv_expected: dict[ReqId, int] = {}
        # Distinct producer ranks whose write-done has arrived, per request.
        # Write-done is deduped by (pp_rank, tp_rank) — the producer may send a
        # notification more than once for reliability, so counting messages would
        # finalize early; we count distinct producer ranks instead.
        self._pending_recv_stages: dict[ReqId, set[tuple[int, int]]] = {}
        # Requests one of whose producer ranks reported a failure. The failure
        # is published only with the last rank's write-done, as success is:
        # producers are never cancelled, so a rank still running (or not yet
        # dispatched) may write the request's pages after the scheduler reuses
        # them. A rank that acknowledged but never answers is bounded by its
        # write window (see _expire_pending_recvs).
        self._pending_recv_failed: set[ReqId] = set()
        # Requests a failed producer rank may have written (any failure
        # write-done but one saying it never started): only they hold the pages.
        self._pending_recv_started_writes: set[ReqId] = set()
        # Receives a producer rank refused before writing (``refused`` in its
        # write-done: a retired or given-up source), and those failed so,
        # reported as ``pd_recv_refused`` beside their failure.
        self._refused_recv_marks: set[ReqId] = set()
        self._refused_recving: set[ReqId] = set()
        # Per-request nonce for write-done corruption detection.
        self._pending_recv_nonce: dict[ReqId, int] = {}
        # Producer ranks that acknowledged a request, and when each one's write
        # window ends (time.monotonic()).
        self._pending_recv_acks: dict[ReqId, dict[tuple[int, int], float]] = {}
        # When each request not yet logged as stalled went out
        # (time.monotonic()), in dispatch order (see _expire_pending_recvs).
        self._pending_recv_stall_watch: dict[ReqId, float] = {}
        # Failed receives not reported yet, and when they may be
        # (time.monotonic()): a write Mooncake gave up on may still land in
        # their pages until then (see _complete_recv).
        self._held_failures: dict[ReqId, float] = {}
        # PP-prefill: consumer stashes stage-0's release address per request, and
        # the producer (stage-0) counts releases to defer freeing the shared page
        # table until every stage has written the KV out.
        self._release_targets: dict[ReqId, tuple[str, int, int]] = {}
        self._release_count: dict[TransferId, int] = {}
        self._released_transfers: set[TransferId] = set()
        # Filled in by the listener thread once it has actually bound. Picking a
        # free port here and binding it later leaves a window in which any of
        # the other ranks starting up on this node can take it, and the loser
        # used to die silently -- leaving producers with nowhere to report
        # write-done, so every request on this rank hung until it was aborted.
        self._notification_port: int | None = None
        self._listener_bound = threading.Event()
        self._listener_error: BaseException | None = None

        # --- Completion tracking ---
        self.done_sending: set[str] = set()
        self.done_recving: set[str] = set()
        self.failed_recving: set[str] = set()
        self._completion_lock = threading.Lock()

        # --- GPU memory fence: blocks pending coherence enforcement ---
        self._blocks_pending_fence: list[int] = []
        self._fence_lock = threading.Lock()

        # --- Transfer ID mapping (worker side) ---
        self.request_id_to_transfer_id: dict[ReqId, TransferId] = {}

        # --- ZMQ for metadata exchange ---
        self.zmq_context = zmq.Context()

        # --- Producer: persistent socket cache for write-done notifications ---
        self._notify_sockets: dict[str, zmq.Socket] = {}
        self._notify_sockets_lock = threading.Lock()

        # --- Msgspec encoder/decoder for bootstrap metadata ---
        self._encoder = msgspec.msgpack.Encoder()
        self._decoder = msgspec.msgpack.Decoder(MooncakeAgentMetadata)

    def _init_transfer_engine(self, ib_device: str) -> None:
        # The device filter independently selects the RDMA data path; the
        # server name below is also advertised in consumer/notification metadata.
        with mooncake_hca.transfer_engine_env(self.protocol):
            self.transfer_engine = TransferEngine()
            ret = self.transfer_engine.initialize(
                self.local_ip,
                "P2PHANDSHAKE",
                self.protocol,
                ib_device,
            )
        if ret != 0:
            raise RuntimeError(
                f"Mooncake TransferEngine.initialize() failed (ret={ret}) "
                f"on ip={self.local_ip}, protocol={self.protocol}, "
                f"ib_device={ib_device}"
            )
        self.rpc_port = self.transfer_engine.get_rpc_port()
        self.engine_id = f"{self.local_ip}:{self.rpc_port}"
        logger.info(
            "Mooncake TransferEngine initialized: ip=%s, protocol=%s, "
            "ib_device=%s, rpc_port=%d",
            self.local_ip,
            self.protocol,
            ib_device,
            self.rpc_port,
        )

    def _make_send_executor(self) -> ThreadPoolExecutor:
        return ThreadPoolExecutor(
            max_workers=self._num_send_workers,
            thread_name_prefix="mooncake-send-worker",
            initializer=torch.cuda.set_device,
            initargs=(self._cuda_device,),
        )

    # -----------------------------------------------------------------
    # KVConnectorBase: register_kv_caches
    # -----------------------------------------------------------------
    _MAX_RDMA_CHUNK_BYTES = 2 * 1024 * 1024 * 1024 - 64 * 1024
    _MAX_RDMA_ENTRIES_PER_BATCH = 4096
    # Whether the send worker's current transfer posted an RDMA write: False
    # from a transfer's start until its first post. A send worker runs one
    # transfer at a time, so per thread is per transfer; outside a transfer it
    # reads the class default, that a write may have been posted.
    _send_transfer = _SendTransfer()
    # Class-level so a connector built without __init__ keeps the per-token
    # paths; register_kv_caches sets the instance values.
    _kv_staging: torch.Tensor | None = None
    _landing: LandingReceiver | None = None

    def _rdma_chunk_units(self, unit_bytes: int) -> int:
        """Units per MR chunk of a region registered by ``_rdma_chunk_sizes``.

        Every internal chunk boundary of such a region, on either side of the
        transfer, falls at a multiple of this many units from its base.
        """
        return max(1, self._MAX_RDMA_CHUNK_BYTES // unit_bytes)

    def _block_runs(
        self,
        src_ids: np.ndarray,
        dst_ids: np.ndarray,
        unit_bytes: int,
        runs: dict,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Runs of blocks consecutive on both P and D: first source id, first
        destination id and block count of each, in transfer order.

        A region of ``unit_bytes`` blocks then moves as one RDMA descriptor per
        run, ``(base + id * unit_bytes, count * unit_bytes)``, instead of one per
        block: Mooncake's cost is per descriptor, and a block is only ~12 KB per
        region on DeepSeek-V4.1. Both sides register such a region in MR chunks
        of ``_rdma_chunk_units(unit_bytes)`` blocks from its base, so a block
        whose id is a multiple of that starts a run and no run crosses a chunk.
        The runs depend only on the ids and that chunk size, so ``runs`` keeps
        them per chunk size for the regions of one transfer.
        """
        chunk_units = self._rdma_chunk_units(unit_bytes)
        found = runs.get(chunk_units)
        if found is None:
            found = runs[chunk_units] = coalesce_contiguous(
                src_ids,
                dst_ids,
                np.ones_like(src_ids),
                (src_ids % chunk_units == 0) | (dst_ids % chunk_units == 0),
            )
        return found

    def _rdma_chunk_sizes(self, total_bytes: int, unit_bytes: int) -> list[int]:
        """Split a region into MR chunks, each <= _MAX_RDMA_CHUNK_BYTES and, apart
        from the final remainder, aligned down to a whole multiple of unit_bytes.

        Aligning every internal boundary to a unit (block/slot) means no unit ever
        crosses an MR boundary, so its single RDMA op never spans two registered
        MRs. Only a unit larger than the max chunk can still straddle, which no KV
        block/slot reaches; that degenerate case is logged and left unaligned.
        """
        mc = self._MAX_RDMA_CHUNK_BYTES
        if total_bytes > mc and unit_bytes > mc:
            logger.warning(
                "RDMA unit_bytes=%d exceeds max chunk %d; a block will "
                "straddle an MR boundary and its transfer may fail",
                unit_bytes,
                mc,
            )
        return KVTransferRegion.chunk_sizes(total_bytes, unit_bytes, mc)

    @classmethod
    def kv_budget_reserve_bytes(cls, config) -> int:
        """The KV staging pool (producer) and landing pool (consumer).

        ``register_kv_caches`` allocates both after the KV cache is sized.
        """
        reserve = staging_reserve_bytes(config) + landing_reserve_bytes(config)
        extra = store_local_load_extra()
        kvc = getattr(config, "kv_transfer_config", None) or {}
        if extra is not None and kvc.get("kv_role", "kv_producer") != "kv_producer":
            reserve += StoreLocalLoader.kv_budget_reserve_bytes(config, extra)
        return reserve

    def register_kv_caches(
        self,
        kv_caches: dict[str, Any],
        transfer_tensors: Any = None,
        num_blocks: int | None = None,
    ) -> None:
        """Register KV cache tensors with the Mooncake TransferEngine."""
        self.kv_caches = kv_caches
        store_extra = getattr(self, "_store_local_extra", None)
        if store_extra is not None and transfer_tensors is not None:
            loader = StoreLocalLoader(self._store_config, store_extra)
            loader.register_kv_caches(kv_caches, transfer_tensors, num_blocks)
            self._store_loader = loader

        if transfer_tensors is None:
            logger.warning(
                "register_kv_caches called without transfer_tensors; "
                "RDMA transfers will not be available."
            )
            return

        from atom.kv_transfer.disaggregation.types import KVTransferTensors

        tt: KVTransferTensors = transfer_tensors

        self._has_slot_regions = bool(tt.slot_regions or tt.staging_region is not None)
        self._transfers_state = transfers_state(tt)
        if not self._has_slot_regions and any(
            c.per_request_state for c in kv_caches.values()
        ):
            # GDN/KDA state moves only through slot regions: without them a
            # receive would resume over a state no transfer wrote.
            raise NotImplementedError(
                "Mooncake P/D moves per-request state only through the slot "
                "regions an attention backend publishes, and this model's "
                "publishes none; use the moriio connector"
            )
        self.num_blocks = tt.num_blocks
        self._gather_slot = tt.gather_slot
        self._scatter_slot = tt.scatter_slot

        if tt.staging_region is not None:
            self._staging_base_addr = tt.staging_region.base_addr
            self._staging_slot_bytes = tt.staging_region.unit_bytes
            self._staging_pool_size = tt.staging_pool_size
            self._staging_slots = SlotPool(
                tt.staging_pool_size,
                "Staging pool exhausted (size=%d), blocking until a slot is "
                "freed. Increase ATOM_PD_STAGING_POOL if this happens frequently.",
            )
        if tt.index_staging_region is not None:
            self._index_staging_pool_size = tt.index_staging_pool_size
            self._index_staging_chunk_pages = tt.index_staging_chunk_pages
            self._index_staging_slots = SlotPool(
                tt.index_staging_pool_size,
                "Index staging pool exhausted (size=%d), waiting for a slot",
            )
            self._prepare_sharded_index = tt.prepare_sharded_index
            self._gather_sharded_index = tt.gather_sharded_index

        # Populate block/slot region lists for transfer offset computation
        self._block_regions = [(r.base_addr, r.unit_bytes) for r in tt.block_regions]
        self._block_region_consumer_indices = getattr(
            tt, "block_region_consumer_indices", None
        )
        if self._block_region_consumer_indices is not None and len(
            self._block_region_consumer_indices
        ) != len(self._block_regions):
            raise ValueError(
                "block_region_consumer_indices must match block_regions: "
                f"{len(self._block_region_consumer_indices)} != "
                f"{len(self._block_regions)}"
            )
        # Window regions, transferred one whole entry per state slot.
        self._swa_block_regions = list(tt.swa_block_regions)
        self._slot_regions = [(r.base_addr, r.unit_bytes) for r in tt.slot_regions]
        self._slot_region_consumer_indices = tt.slot_region_consumer_indices
        self._slot_region_tp_segments = tt.slot_region_tp_segments
        self._slot_region_tp_replicated = tt.slot_region_tp_replicated
        for name, values in (
            ("slot_region_consumer_indices", self._slot_region_consumer_indices),
            ("slot_region_tp_segments", self._slot_region_tp_segments),
            ("slot_region_tp_replicated", self._slot_region_tp_replicated),
        ):
            if values is not None and len(values) != len(self._slot_regions):
                raise ValueError(
                    f"{name} must match slot_regions: "
                    f"{len(values)} != {len(self._slot_regions)}"
                )
        for (_, unit_bytes), segments in zip(
            self._slot_regions, self._slot_region_tp_segments or ()
        ):
            if segments is not None and sum(segments) != unit_bytes:
                raise ValueError(
                    f"slot region TP segments {segments} do not cover its "
                    f"{unit_bytes}-byte unit"
                )

        self.kv_caches_base_addr = [r.base_addr for r in tt.block_regions]
        self._per_block_bytes_list = [r.unit_bytes for r in tt.block_regions]
        self._block_region_roles = [r.semantic_role for r in tt.block_regions]
        self._block_head_major_runs = tuple(page.head_major_runs for page in tt.pages)
        self._unit_layout = _pack_unit_layout(tt.pages)
        self._block_unit_specs = self._unit_layout and tuple(
            page.unit_spec for page in tt.pages
        )
        self._unit_plans = {}
        self._fp4_index_layout = any(
            role is not None and role.startswith(INDEX_CACHE_FP4_PREFIX)
            for role in self._block_region_roles
        )
        if (
            not self.is_producer
            and self.dcp_size > 1
            and self.dcp_interleave_size != 1
            and INDEX_CACHE_ROLE in self._block_region_roles
        ):
            raise RuntimeError(
                "Sharded preshuffled DSA index P/D requires "
                "dcp interleave_size=1, got "
                f"{self.dcp_interleave_size}"
            )

        # Under pipeline parallelism this stage holds only layers
        # [start_layer, end_layer); its local regions map onto the consumer's
        # full-layer region list starting at start_layer (see
        # _consumer_region_map).
        self._num_local_layers = len(kv_caches)
        if self.pp_size > 1:
            self._start_layer = get_pp_indices(
                self.num_hidden_layers, self.pp_rank, self.pp_size
            )[0]
            if (
                self.is_producer
                and self._has_slot_regions
                and self._slot_region_consumer_indices is None
            ):
                # Every stage writes its slot regions from the head's final
                # slot. Without explicit indices, `consumer_region_indices`
                # puts layer l of group g at g * (peer regions / groups) +
                # `start_layer` + l, which is right only for a backend with one
                # slot region per layer per group.
                logger.warning(
                    "PP-prefill with per-request slot regions and no explicit "
                    "consumer indices (pp_rank=%d, %d slot regions): they are "
                    "placed group-major by layer from start_layer=%d. Verify "
                    "the backend keeps one slot region per layer.",
                    self.pp_rank,
                    len(self._slot_regions),
                    self._start_layer,
                )
        else:
            self._start_layer = 0

        self._register_and_serve(tt)

    def _register_and_serve(self, tt) -> None:
        """Build this rank's KV staging and landing, register them and its KV with
        the NIC, then start its side channel."""
        # Chunk all regions for RDMA memory registration
        reg_ptrs: list[int] = []
        reg_sizes: list[int] = []

        all_regions = (
            list(tt.block_regions) + list(tt.swa_block_regions) + list(tt.slot_regions)
        )
        if tt.staging_region is not None:
            all_regions.append(tt.staging_region)
        if tt.index_staging_region is not None:
            all_regions.append(tt.index_staging_region)
        staging_region = self._build_kv_staging(tt)
        if staging_region is not None:
            all_regions.append(staging_region)
        self._landing = self._build_landing()
        if self._landing is not None:
            all_regions.append(self._landing.region())
        for r in all_regions:
            offset = 0
            for chunk in self._rdma_chunk_sizes(r.total_bytes, r.unit_bytes):
                reg_ptrs.append(r.base_addr + offset)
                reg_sizes.append(chunk)
                offset += chunk

        logger.info(
            "Registering %d RDMA chunks (%d block regions, %d slot regions, "
            "max_chunk=%.2f GiB, ib_devices=%s)",
            len(reg_ptrs),
            len(tt.block_regions),
            len(tt.slot_regions),
            self._MAX_RDMA_CHUNK_BYTES / (1024**3),
            ",".join(self.ib_devices) or "<none>",
        )

        ret = self.transfer_engine.batch_register_memory(reg_ptrs, reg_sizes)
        if ret != 0:
            logger.error(
                "batch_register_memory FAILED (ret=%d), "
                "trying individual registration as fallback...",
                ret,
            )
            # A later chunk can fail after earlier ones registered. Leaving those
            # behind strands Mooncake MRs for memory the caller is about to tear
            # down, so a retry or a second connector in this process would leak
            # registration resources. Roll back before propagating.
            registered: list[int] = []
            for ptr, sz_bytes in zip(reg_ptrs, reg_sizes):
                r = self.transfer_engine.register_memory(ptr, sz_bytes)
                if r != 0:
                    for done_ptr in reversed(registered):
                        try:
                            self.transfer_engine.unregister_memory(done_ptr)
                        except Exception:
                            logger.exception(
                                "Rollback of Mooncake registration failed for "
                                "ptr=%#x; continuing to unwind",
                                done_ptr,
                            )
                    raise RuntimeError(
                        f"Mooncake register_memory failed: "
                        f"ptr={ptr:#x} size={sz_bytes} ret={r}"
                    )
                registered.append(ptr)
        else:
            logger.info("batch_register_memory OK (%d chunks)", len(reg_ptrs))

        if self._rail_pool is not None:
            self._rail_pool.set_regions(reg_ptrs, reg_sizes)
            # Register every matched rail now, in parallel, before the producer
            # serves, so no transfer waits on a rail's memory registration. A
            # rail that fails stays failed; the primary and other rails serve.
            self._rail_pool.initialize_rails()
        if self._landing is not None:
            # Registered and warmed up before any producer can learn its
            # address, and before CUDA graph capture.
            self._landing.start()

        self._local_metadata = self._make_local_metadata(tt.num_slots)

        logger.info(
            "Mooncake KV registration complete: role=%s, engine_id=%s, "
            "has_slot_regions=%s, num_blocks=%d, block_regions=%d, slot_regions=%d",
            "PRODUCER" if self.is_producer else "CONSUMER",
            self.engine_id,
            self._has_slot_regions,
            tt.num_blocks,
            len(self._block_regions),
            len(self._slot_regions),
        )

        # Start side channel threads
        if self.is_producer:
            self._write_listener_thread = threading.Thread(
                target=self._write_listener,
                daemon=True,
                name="mooncake-write-listener",
            )
            self._write_listener_thread.start()
        else:
            self._notification_listener_thread = threading.Thread(
                target=self._notification_listener,
                daemon=True,
                name="mooncake-notify-listener",
            )
            self._notification_listener_thread.start()
        # Fail registration instead of coming up healthy behind a dead listener.
        # An unreachable side channel does not surface as an error anywhere: the
        # peer simply never hears back, and every request hangs until the client
        # gives up.
        self._await_listener()
        if not self.is_producer and getattr(self, "_serves_evacuated", False):
            # Where the decode that carries an evacuated stream on asks for
            # its KV, at the side-channel port a prefill's would be on.
            self._listener_bound.clear()
            self._write_listener_thread = threading.Thread(
                target=self._write_listener,
                daemon=True,
                name="mooncake-evacuated-write-listener",
            )
            self._write_listener_thread.start()
            self._await_listener()

    def _build_kv_staging(self, tt) -> KVTransferRegion | None:
        """One bounded pool for every eligible byte-layout adapter on this P rank."""
        # Slot regions (a draft ring) go direct beside it: the reserve is what
        # admits a model's PAGEs to staging.
        if not self._kv_staging_reserve:
            return None
        views = tt.block_tensor_views
        if len(views) != len(tt.block_regions):
            return None
        eligible = {
            i: view
            for i, (region, view) in enumerate(zip(tt.block_regions, views))
            if (self._page_staging_enabled or region.semantic_role == MLA_KV_ROLE)
            and view.is_cuda
            and view.dtype == torch.uint8
            and view.is_contiguous()
        }
        if not eligible or (self._page_staging_enabled and len(eligible) != len(views)):
            return None
        widest = max(tt.block_regions[i].unit_bytes for i in eligible)
        slot_bytes = (
            STAGING_SLOT_BYTES
            if self._page_staging_enabled
            else max(widest, STAGING_SLOT_BYTES // widest * widest)
        )
        region = self._alloc_kv_staging(
            slot_bytes, next(iter(eligible.values())).device
        )
        self._kv_source_views = eligible
        hint = (
            "Only transfers to TP-sharded decode ranks use it; set "
            "ATOM_PD_MINIMAX_LANDING=0 if no decode is TP-sharded"
            if self._page_staging_enabled
            else "Only transfers to DCP decode ranks use it; set "
            "ATOM_PD_MLA_STAGING=0 if no decode runs DCP"
        )
        logger.info(
            "PD KV staging: %d slots x %.1f MiB for %d regions, %d send workers, "
            "held back from the KV cache. %s",
            len(self._kv_staging),
            slot_bytes / (1 << 20),
            len(eligible),
            self._num_send_workers,
            hint,
        )
        return region

    def _alloc_kv_staging(self, slot_bytes: int, device) -> KVTransferRegion:
        """The staging pool: the reserve's ``slot_bytes`` slots for the send workers."""
        slots = staging_slot_count(
            self._num_send_workers, slot_bytes, reserve_bytes=self._kv_staging_reserve
        )
        self._kv_staging = torch.empty(
            (slots, slot_bytes), dtype=torch.uint8, device=device
        )
        self._kv_staging_slots = SlotPool(slots)
        return KVTransferRegion(
            base_addr=self._kv_staging.data_ptr(),
            total_bytes=slots * slot_bytes,
            unit_bytes=slot_bytes,
            semantic_role="kv.staging",
        )

    def _make_local_metadata(self, num_slots: int) -> MooncakeAgentMetadata:
        """What the bootstrap exchange tells this rank's peers about its regions."""
        if self._has_slot_regions:
            return MooncakeAgentMetadata(
                engine_id=self.engine_id,
                rpc_port=self.rpc_port,
                num_blocks=self.num_blocks,
                block_len=self.block_len,
                has_slot_regions=True,
                block_base_addrs=[b for b, _ in self._block_regions],
                block_bpb=[bpb for _, bpb in self._block_regions],
                slot_base_addrs=[b for b, _ in self._slot_regions],
                slot_bps=[bps for _, bps in self._slot_regions],
                num_slots=num_slots,
                tp_size=self.tp_size,
                transfers_state=self._transfers_state,
            )
        return MooncakeAgentMetadata(
            engine_id=self.engine_id,
            rpc_port=self.rpc_port,
            kv_caches_base_addr=self.kv_caches_base_addr,
            num_blocks=self.num_blocks,
            block_len=self.block_len,
            transfers_state=self._transfers_state,
        )

    def _build_landing(self) -> LandingReceiver | None:
        spec = self._landing_spec
        # Slot regions are written in place beside it (`_execute_block_slot_transfer`).
        if spec is None:
            return None
        regions = [
            i
            for i, role in enumerate(self._block_region_roles)
            if spec.wire_layout == PAGE_UNITS or role == MLA_KV_ROLE
        ]
        if not regions:
            return None
        receiver = LandingReceiver(
            device=self._cuda_device,
            pool_slots=LANDING_POOL_SLOTS,
            slot_bytes=LANDING_SLOT_BYTES,
            units_per_page=spec.units_per_page,
            consumer_key=f"{self.local_ip}:{self.rpc_port}",
            region_bases=self.kv_caches_base_addr,
            region_block_bytes=self._per_block_bytes_list,
            region_indices=regions,
            send=self._send_on_socket,
            finish=self._complete_recv,
            table_segments=spec.table_segments,
        )
        hint = (
            "Only TP1 MiniMax-M3 prefills land; set ATOM_PD_MINIMAX_LANDING=0 if "
            "none does"
            if spec.wire_layout == PAGE_UNITS
            else "Only non-DCP MLA prefills with MLA staging on land; set "
            "ATOM_PD_MLA_LANDING=0 if none does"
        )
        logger.info(
            "PD KV landing: %d slots x %.1f MiB for %d regions, %s, %d units/PAGE, "
            "chunk=%s, held back from the KV cache. %s",
            LANDING_POOL_SLOTS,
            LANDING_SLOT_BYTES / (1 << 20),
            len(regions),
            spec.wire_layout,
            spec.units_per_page,
            spec.supports_chunks,
            hint,
        )
        return receiver

    # -----------------------------------------------------------------
    # KVConnectorBase: start_load_kv
    # -----------------------------------------------------------------

    def publish_prefill_chunks(self, batch) -> None:
        """Publish this stage's completed forward, using the immutable batch."""
        if not self.is_producer or not self._chunked_local_ids:
            return
        event = torch.cuda.Event()
        event.record(torch.cuda.current_stream(self._cuda_device))
        with self._completed_prefills_lock:
            for i, req_id in enumerate(batch.req_ids[: batch.total_seqs_num_prefill]):
                transfer_id = self._chunked_local_ids.get(req_id)
                state = self._chunked_prefills.get(transfer_id)
                if state is not None:
                    state.publish(int(batch.context_lens[i]), event)
        self._dispatch_ready_chunked_requests()

    def _track_unpulled(self, transfer_ids) -> None:
        """Start the clock of finished prefills no decode has asked for yet."""
        if not hasattr(self, "_unpulled") or (
            envs.ATOM_PD_UNPULLED_SOURCE_S <= 0 and not envs.ATOM_PD_RETIRE_FILE
        ):
            return
        now = time.monotonic()
        with self._unpulled_lock:
            for tid in transfer_ids:
                if tid not in self._given_up_sources and tid not in self._asked_sources:
                    self._unpulled.setdefault(tid, now)

    def _retiring(self, fresh: bool = False) -> bool:
        """Whether a parallel switch retires this producer
        (``ATOM_PD_RETIRE_FILE`` exists); looked up at most every 0.2s unless
        ``fresh``."""
        path = envs.ATOM_PD_RETIRE_FILE
        if not path:
            return False
        now = time.monotonic()
        seen_at, retiring = getattr(self, "_retire_seen", (0.0, False))
        if fresh or now - seen_at >= 0.2:
            retiring = os.path.exists(path)
            self._retire_seen = (now, retiring)
        return retiring

    def _claim_unpulled(self, transfer_id) -> bool:
        """A decode asks for ``transfer_id``: stop its clock. False if given up,
        or if it waits unasked while this producer retires: every stage refuses
        it alike, as each looks at the same file."""
        if not hasattr(self, "_unpulled"):  # a producer built without transfer state
            return True
        retiring = self._retiring(fresh=True)
        refused_now = False
        with self._unpulled_lock:
            if (
                retiring
                and transfer_id in self._unpulled
                and not self._serves_while_retiring(transfer_id)
            ):
                del self._unpulled[transfer_id]
                self._given_up_sources[transfer_id] = None
                refused_now = True
            else:
                self._unpulled.pop(transfer_id, None)
            if transfer_id not in self._given_up_sources:
                self._asked_sources[transfer_id] = None
                while len(self._asked_sources) > KV_CACHE_READY_EXPIRED_MAX:
                    self._asked_sources.popitem(last=False)
                return True
        if refused_now:
            logger.info(
                "[PRODUCER] retiring: refused a decode's pull of %s (its Store "
                "save counted finished) and released it",
                transfer_id,
            )
            # Given up by this ask rather than by its clock: released as an
            # expired source is (`_expire_unpulled_sources`), or its blocks
            # stay held -- and the retiring P still names it served -- with
            # no pull left to end it.
            self._release_given_up([transfer_id])
        return False

    def _serves_while_retiring(self, transfer_id) -> bool:
        """Whether a retiring producer keeps serving the unpulled
        ``transfer_id``: its Store save has not finished (`set_store_saved`),
        so a decode pulling it beats one waiting for the Store. Once the save
        finishes it is given up as every other. Caller holds _unpulled_lock."""
        saved = getattr(self, "_store_saved_sources", None)
        return saved is not None and transfer_id not in saved

    def _expire_unpulled_sources(self) -> None:
        """Give up the finished prefills no decode asked for in
        ``ATOM_PD_UNPULLED_SOURCE_S``: a decode leg the router never sent (a
        decode a parallel switch drained) would hold their blocks forever.

        Each stage refuses a later write request for them; the stage that frees
        the source (stage 0, which counts the decode's releases, or the only
        one) reports it sent, so the scheduler releases its blocks. Requests no
        decode was ever meant to pull (no P/D) are reported too, which the
        scheduler ignores.
        """
        limit = envs.ATOM_PD_UNPULLED_SOURCE_S
        if not hasattr(self, "_unpulled"):
            return
        if self._retiring():
            limit = 0.0
        elif limit <= 0:
            return
        now = time.monotonic()
        expired = []
        with self._unpulled_lock:
            if limit <= 0:  # retiring: all but those it still serves
                # Served while retiring, though no longer than any unpulled
                # source waits (ATOM_PD_UNPULLED_SOURCE_S).
                bound = envs.ATOM_PD_UNPULLED_SOURCE_S
                expired = [
                    tid
                    for tid, since in self._unpulled.items()
                    if not self._serves_while_retiring(tid)
                    or (bound > 0 and now - since >= bound)
                ]
                for tid in expired:
                    del self._unpulled[tid]
                    self._given_up_sources[tid] = None
            while limit > 0 and self._unpulled:
                tid, since = next(iter(self._unpulled.items()))
                if now - since < limit:
                    break
                del self._unpulled[tid]
                self._given_up_sources[tid] = None
                expired.append(tid)
            while len(self._given_up_sources) > KV_CACHE_READY_EXPIRED_MAX:
                self._given_up_sources.popitem(last=False)
        if not expired:
            return
        logger.warning(
            "[PRODUCER] no decode asked for %d finished prefill(s) %s; "
            "giving them up: %s",
            len(expired),
            f"in {limit:.0f}s" if limit > 0 else "before this producer retired",
            expired[:8],
        )
        self._release_given_up(expired)

    def _release_given_up(self, transfer_ids) -> None:
        """Report given-up sources sent, so the scheduler frees their blocks:
        the stage that frees a source (stage 0, or the only one) does."""
        if getattr(self, "pp_rank", 0) == 0:
            for tid in transfer_ids:
                with self._completion_lock:
                    self._mark_done_sending(tid)
                self._drop_completed_prefill(tid)

    def record_kv_cache_ready(self, req_ids: list[ReqId]) -> None:
        """Record when this prefill batch's KV writes become visible to staging."""
        if self.is_producer and req_ids:
            self._track_unpulled(req_ids)
        if (
            not self.is_producer
            or (self._index_staging_pool_size == 0 and self._kv_staging is None)
            or not req_ids
        ):
            return
        ready_event = torch.cuda.Event()
        ready_event.record(torch.cuda.current_stream(self._cuda_device))
        now = time.monotonic()
        with self._completed_prefills_lock:
            for req_id in req_ids:
                self._kv_cache_ready_events[req_id] = ready_event
            self._kv_cache_ready_batches.append((now, ready_event, list(req_ids)))
            self._drop_stale_kv_ready_events(now)

    def _drop_stale_kv_ready_events(self, now: float) -> None:
        """Free ready events older than ``KV_CACHE_READY_EVENT_TTL_S``.

        A finished transfer drops its event, but the runner reports every
        final prefill chunk, and some never get one: requests without P/D,
        aborted requests, requests no decode pulls and failed transfers.
        Their events are freed here. Each such request keeps one shared,
        long-complete event instead, so a transfer that still comes waits on
        nothing and keeps its staged paths rather than failing. The newest
        ``KV_CACHE_READY_EXPIRED_MAX`` such requests are remembered. Caller
        holds ``_completed_prefills_lock``.
        """
        batches = self._kv_cache_ready_batches
        events, expired = self._kv_cache_ready_events, self._kv_ready_expired
        while batches and now - batches[0][0] > KV_CACHE_READY_EVENT_TTL_S:
            _, event, req_ids = batches.popleft()
            if self._kv_ready_done_event is None:
                # Recorded over a TTL ago, so it has completed.
                self._kv_ready_done_event = event
            for req_id in req_ids:
                if events.get(req_id) is event:
                    events[req_id] = self._kv_ready_done_event
                    expired[req_id] = None
        while len(expired) > KV_CACHE_READY_EXPIRED_MAX:
            req_id = next(iter(expired))
            del expired[req_id]
            if events.get(req_id) is self._kv_ready_done_event:
                del events[req_id]

    def _get_kv_cache_ready_event(self, req_id: ReqId) -> torch.cuda.Event | None:
        with self._completed_prefills_lock:
            return self._kv_cache_ready_events.get(req_id)

    def _mark_done_sending(self, transfer_id: TransferId) -> None:
        """Every write of ``transfer_id`` is done; caller holds ``_completion_lock``."""
        self.done_sending.add(transfer_id)

    def _drop_completed_prefill(self, transfer_id: TransferId) -> None:
        """Forget a done transfer's ready event and, at TP-TP, its saved prefill."""
        with self._completed_prefills_lock:
            self._completed_prefills.pop(transfer_id, None)
            self._kv_cache_ready_events.pop(transfer_id, None)

    def cache_saved_prefills(self, entries: dict) -> None:
        """Keep saved prefills' blocks for the write listener to look up."""
        with self._completed_prefills_cv:
            self._completed_prefills.update(entries)
            self._completed_prefills_cv.notify_all()

    def start_load_kv(self, metadata: ConnectorMetadata) -> None:
        """Initiate KV transfers for pending requests.

        **Producer side**: At TP-TP, cache completed prefill block_ids from
        ``metadata.reqs_to_save`` so the write listener can look them up; a PP
        stage takes them from the consumer's write request.

        **Consumer side**: For each pending recv request, connect to the
        producer's ZMQ side channel and send a write request with our
        memory addresses and block allocation.
        """
        if metadata is None:
            return

        self.request_id_to_transfer_id = metadata.request_id_to_transfer_id

        # Producer: admit chunked transfers; at TP-TP cache each save's
        # block_ids + slot_index.
        if self.is_producer:
            saved = getattr(metadata, "store_saved_sources", None)
            if saved is not None and hasattr(self, "_unpulled_lock"):
                with self._unpulled_lock:
                    self._store_saved_sources = frozenset(saved["ids"])
            with self._completed_prefills_lock:
                for req_id, transfer_id in metadata.chunked_admissions.items():
                    if req_id not in self._chunked_local_ids:
                        if transfer_id in self._chunked_local_ids.values():
                            self._admission_results.add(
                                ConnectorCompletion("pd_admission_ready", req_id, False)
                            )
                        else:
                            self._chunked_local_ids[req_id] = transfer_id
                            self._chunked_admissions[req_id] = transfer_id
            for req_id, meta in metadata.reqs_to_save.items():
                if meta.chunked_transfer:
                    with self._completed_prefills_cv:
                        if meta.transfer_id in self._retired_chunked_transfers:
                            # Never resurrect an already released source. No
                            # reader can acquire a retired transfer, so the
                            # scheduler's send claim on this allocation is
                            # moot. Report it safe when nothing has (retired
                            # as an orphaned write request or a refused
                            # admission), and for every new allocation (a
                            # save without a handoff or cancellation: the
                            # scheduler took a fresh claim), or the finished
                            # request keeps its blocks and state slot forever.
                            # A repeat is dropped by the quorum's tombstones.
                            allocation = (
                                meta.prefill_handoff is None
                                and not meta.prefill_aborted
                            )
                            if allocation or not (
                                self._retired_chunked_transfers[meta.transfer_id]
                            ):
                                self._retired_chunked_transfers[meta.transfer_id] = True
                                self._admission_results.add(
                                    ConnectorCompletion("pd_source_safe", req_id, True)
                                )
                            continue
                        state = self._chunked_prefills.get(meta.transfer_id)
                        if meta.prefill_aborted and (
                            (state is not None and state.req_id != req_id)
                            or any(
                                rid != req_id and tid == meta.transfer_id
                                for rid, tid in self._chunked_local_ids.items()
                            )
                        ):
                            continue  # A rejected ID reuse cannot cancel its owner.
                        if state is None and meta.prefill_aborted:
                            # Cancellation before admission owns no source blocks.
                            self._retire_chunked_transfer(meta.transfer_id)
                            self._chunked_local_ids.pop(req_id, None)
                            continue
                        if state is None:
                            state = ChunkedPrefill(
                                req_id,
                                meta.local_block_ids,
                                meta.num_prompt_tokens,
                                self.block_size * self.dcp_size,
                                meta.local_slot_index,
                                meta.local_swa_block_ids,
                                PREFILL_LOOKUP_TIMEOUT,
                                meta.prompt_digest,
                            )
                            self._chunked_prefills[meta.transfer_id] = state
                            self._chunked_local_ids[req_id] = meta.transfer_id
                        if meta.prefill_aborted:
                            state.cancel()
                        elif meta.prefill_handoff is not None:
                            state.finish(
                                meta.prefill_handoff,
                                slot_index=meta.local_slot_index,
                                swa_block_ids=meta.local_swa_block_ids,
                            )
                        self._completed_prefills_cv.notify_all()
                    continue
                if self.pp_size > 1:
                    # PP writes take blocks and slot from the consumer; a cached
                    # save would outlive a transfer that finished before it came.
                    continue
                self.cache_saved_prefills(
                    {
                        req_id: {
                            "block_ids": meta.local_block_ids,
                            "swa_block_ids": meta.local_swa_block_ids,
                            "slot_index": meta.local_slot_index,
                        }
                    }
                )
                logger.debug(
                    "[PRODUCER] Cached %d prefill blocks (slot=%d) for req %s",
                    len(meta.local_block_ids),
                    meta.local_slot_index,
                    req_id,
                )
            self._dispatch_ready_chunked_requests()
            return

        # Consumer: release retired sources, serve evacuated ones, send
        # write requests to producer
        releases = getattr(metadata, "sources_to_release", None)
        if releases:
            self._release_retired_sources(releases)
        evacuated = getattr(metadata, "evacuated_sources", None)
        if evacuated:
            self._serve_evacuated(evacuated)
        recvs = self._store_local_split(metadata.reqs_to_recv)
        if not recvs:
            return

        logger.debug(
            "[CONSUMER] start_load_kv: %d reqs_to_recv, id_map=%s",
            len(recvs),
            metadata.request_id_to_transfer_id,
        )
        self._send_recv_requests(recvs)

    def _serve_evacuated(self, sources: dict) -> None:
        """Serve each evacuated request's KV (request id -> its blocks, SWA
        ring and state slot) to the decode that carries it on, keyed by the
        transfer id its handoff names (the request id), until that pull ends
        or ``ATOM_PD_EVACUATED_SOURCE_S`` passes (`_expire_evacuated_sources`).
        """
        if not getattr(self, "_serves_evacuated", False):
            return
        deadline = time.monotonic() + envs.ATOM_PD_EVACUATED_SOURCE_S
        with self._evacuated_lock:
            for req_id in sources:
                self._evacuated_deadlines[req_id] = deadline
        self.cache_saved_prefills(dict(sources))
        logger.info(
            "[EVACUATED] serving the KV of %d evacuated request(s) for %.0fs",
            len(sources),
            envs.ATOM_PD_EVACUATED_SOURCE_S,
        )

    def _execute_evacuated_transfer(self, request_data: dict) -> None:
        """`_execute_transfer` for an evacuated source: done, the source is
        released (`_mark_done_sending` there); failed, it is released once a
        failed write can no longer land (``ATOM_PD_FAILED_WRITE_HOLD_S``),
        the decode that asked recomputing it."""
        transfer_id = request_data.get("transfer_id")
        try:
            self._execute_transfer(request_data)
        finally:
            with self._completed_prefills_lock:
                served = transfer_id not in self._completed_prefills
            with self._evacuated_lock:
                self._evacuated_inflight.discard(transfer_id)
                if served:
                    self._evacuated_deadlines.pop(transfer_id, None)
                elif transfer_id in self._evacuated_deadlines:
                    hold = time.monotonic() + envs.ATOM_PD_FAILED_WRITE_HOLD_S
                    self._evacuated_deadlines[transfer_id] = min(
                        self._evacuated_deadlines[transfer_id], hold
                    )

    def _claim_evacuated_pull(self, transfer_id) -> bool | None:
        """A decode asks for ``transfer_id``: None if it is no evacuated
        source here; else whether it is still served (False: given up)."""
        with self._evacuated_lock:
            if transfer_id not in self._evacuated_deadlines:
                return None
            self._evacuated_inflight.add(transfer_id)
            return True

    # ----------------------------------------------------------------------
    # Warm-up of the transfer paths to other servers (D-to-D pulls)
    # ----------------------------------------------------------------------
    def connect_peers(self, peers) -> int:
        """Open, in the background, the transfer paths to ``peers`` (other
        servers' `kv_endpoint`s): their metadata, their segment and an RDMA
        endpoint, so the first transfer to one (an evacuated decode's KV
        pulled by another decode) does not pay the first contact. Idempotent
        (a peer already warmed or warming is skipped); a failure is logged and
        the peer tried again by the next call. How many it started."""
        if not hasattr(self, "_warm_lock"):
            self._warm_lock = threading.Lock()
            self._warmed: set = set()
        started = 0
        for peer in peers or ():
            try:
                key = (
                    str(peer["host"]),
                    int(peer["handshake_port"]),
                    int(peer.get("dp_rank", 0)),
                )
            except (KeyError, TypeError, ValueError):
                logger.warning("[WARM] not a peer endpoint: %r", peer)
                continue
            if key == (
                self.local_ip,
                getattr(self, "base_handshake_port", None),
                self.dp_rank,
            ):
                continue  # this server
            for rank in self._warm_ranks(peer):
                rank_key = key + rank
                with self._warm_lock:
                    if rank_key in self._warmed:
                        continue
                    self._warmed.add(rank_key)
                started += 1
                threading.Thread(
                    target=self._warm_peer,
                    args=(dict(peer), rank_key, rank),
                    daemon=True,
                    name="mooncake-warm-peer",
                ).start()
        return started

    def _warm_ranks(self, peer: dict) -> list[tuple[int, int]]:
        """The ``(tp, pp)`` ranks of ``peer`` this rank warms: the ones whose
        transfers with it ride this rank's device's NIC (each goes on the NIC
        of the decode side's device). A pipeline (a PP prefill): every stage,
        each writing this rank's share of its layers. Otherwise the peer rank
        on the same device index: a decode's rank its own index, a PP stage
        the decode rank it shares a NIC with."""
        tp = max(1, int(peer.get("tp_size", 1) or 1))
        pp = max(1, int(peer.get("pp_size", 1) or 1))
        if pp > 1:
            return [(self.tp_rank % tp, stage) for stage in range(pp)]
        index = self.tp_rank if getattr(self, "pp_size", 1) <= 1 else self.pp_rank
        return [(index % tp, 0)]

    def _warm_buffer(self):
        """A small registered buffer on this rank's device the warm-up reads
        into (never the KV pool), or None if it cannot be registered."""
        with self._warm_lock:
            got = getattr(self, "_warm_buf", None)
            if got is None:
                if getattr(self, "transfer_engine", None) is None:
                    return None  # its transfers run in a send process
                buf = torch.empty(4096, dtype=torch.uint8, device=self._cuda_device)
                if self.transfer_engine.register_memory(buf.data_ptr(), buf.numel()):
                    logger.warning("[WARM] registering the warm-up buffer failed")
                    return None
                self._warm_buf = got = buf
            return got

    def _sweep_peer_pool(self, engine, target, meta, buf) -> None:
        """Read 64 B of every ``ATOM_PD_WARM_SWEEP_MIB`` (or, when set,
        ``ATOM_PD_WARM_SWEEP_KIB``) of the peer's KV
        regions (never writing them): the first transfer touching a page of a
        registered pool pays its translation on the NIC once per process, ~3x
        a pull's time (an evacuated decode's first pulls) to ~20x (a decode's
        first receives). Paid here, in the background, instead."""
        kib = int(envs.ATOM_PD_WARM_SWEEP_KIB)
        stride = kib << 10 if kib > 0 else int(envs.ATOM_PD_WARM_SWEEP_MIB) << 20
        batch = getattr(engine, "batch_transfer_sync_read", None)
        if stride <= 0 or not callable(batch) or not meta.num_blocks:
            return
        spans = _pool_spans(meta)
        if not spans:
            return
        t0 = time.monotonic()
        addrs = [a for lo, hi in spans for a in range(lo, hi - 64 + 1, stride)]
        failed, first_error = 0, None
        step = 256
        for i in range(0, len(addrs), step):
            part = addrs[i : i + step]
            ret = batch(target, [buf.data_ptr()] * len(part), part, [64] * len(part))
            if ret != 0:
                failed += 1
                if first_error is None:
                    first_error = (ret, hex(part[0]), hex(part[-1]))
                if failed >= 8 and failed * step > len(addrs) // 2:
                    break  # every batch fails: the reads are refused, stop
        logger.info(
            "[WARM] rank %d: swept %d pages of %s's pool (%d regions) in %.3fs%s",
            self.tp_rank,
            len(addrs),
            target,
            len(spans),
            time.monotonic() - t0,
            (
                f", {failed} batch(es) of {step} failed, first {first_error}"
                if failed
                else ""
            ),
        )

    def _warm_peer(self, peer: dict, key, rank=None) -> None:
        t0 = time.monotonic()
        try:
            if torch.cuda.is_available():
                torch.cuda.set_device(self._cuda_device)
            tp = max(1, int(peer.get("tp_size", self.tp_size)))
            tp_index, pp_index = rank if rank is not None else (self.tp_rank % tp, 0)
            port = int(peer["handshake_port"]) + _port_offset(
                int(peer.get("dp_rank", 0)),
                tp_index,
                tp,
                pp_index,
                max(1, int(peer.get("pp_size", 1))),
                max(1, int(peer.get("dp_size", 1))),
            )
            addr = make_zmq_path("tcp", str(peer["host"]), port)
            sock = self.zmq_context.socket(zmq.DEALER)
            try:
                sock.setsockopt(zmq.LINGER, 0)
                sock.connect(addr)
                sock.send_multipart([MSG_GET_META])
                if not sock.poll(PD_META_TIMEOUT_MS):
                    raise TimeoutError(f"no metadata from {addr}")
                meta = self._decoder.decode(sock.recv_multipart()[-1])
            finally:
                sock.close()
            target = (
                meta.engine_id
                if meta.engine_id and meta.engine_id != "None"
                else f"{peer['host']}:{meta.rpc_port}"
            )
            engine = self.transfer_engine
            remote = 0
            if hasattr(engine, "get_first_buffer_address"):
                remote = int(engine.get_first_buffer_address(target) or 0)
            if not remote:
                remote = int((meta.kv_caches_base_addr or [0])[0] or 0)
            read = None
            buf = self._warm_buffer() if remote else None
            if buf is not None and hasattr(engine, "transfer_sync_read"):
                # a read (it writes nothing of the peer's) opens the endpoint
                read = engine.transfer_sync_read(target, buf.data_ptr(), remote, 64)
            logger.info(
                "[WARM] rank %d: transfer path to %s (%s) open in %.3fs%s",
                self.tp_rank,
                target,
                addr,
                time.monotonic() - t0,
                "" if read is None else f", endpoint read ret={read}",
            )
            if buf is not None and int(peer.get("pp_size", 1) or 1) <= 1:
                # A pipeline prefill's transfers run in its send process,
                # which registers the pool at addresses its metadata does not
                # name: reading them is refused, so only decodes are swept.
                self._sweep_peer_pool(engine, target, meta, buf)
        except Exception as exc:  # noqa: BLE001 - a warm-up is best effort
            logger.warning(
                "[WARM] rank %d: warming the path to %s failed: %r",
                self.tp_rank,
                peer.get("host"),
                exc,
            )
            with self._warm_lock:
                self._warmed.discard(key)

    def _expire_evacuated_sources(self) -> None:
        """Give up the evacuated sources no pull ended in time: each rank
        reports its source sent, so the scheduler frees its blocks once every
        rank did; a later write request for it is refused (the asking decode
        recomputes). One whose transfer runs now waits for it."""
        if not getattr(self, "_evacuated_deadlines", None):
            return
        now = time.monotonic()
        with self._evacuated_lock:
            expired = [
                tid
                for tid, deadline in self._evacuated_deadlines.items()
                if deadline <= now and tid not in self._evacuated_inflight
            ]
            for tid in expired:
                del self._evacuated_deadlines[tid]
        if not expired:
            return
        with self._unpulled_lock:
            for tid in expired:
                self._given_up_sources[tid] = None
        logger.warning(
            "[EVACUATED] %d evacuated source(s) not pulled in time; released: %s",
            len(expired),
            expired[:8],
        )
        for tid in expired:
            with self._completion_lock:
                self._mark_done_sending(tid)
            self._drop_completed_prefill(tid)

    def _release_retired_sources(self, releases: list[dict]) -> None:
        """Release the sources of receives the scheduler retired before their
        write request went out (`MooncakeConnectorScheduler.source_retired`):
        an ``MSG_RELEASE`` to the stage-0 listener of each producer rank this
        rank would have pulled from, counted as a finished receive's release
        (`_record_release`), so P frees the source and refuses a late write
        request for it. Best effort: an unreachable P gives the source up on
        its own (``ATOM_PD_UNPULLED_SOURCE_S``)."""
        if getattr(self, "pp_rank", 0) != 0:
            return  # one release per consumer TP rank
        for release in releases:
            producer_tp = max(1, int(release["tp_size"]))
            for producer_rank, count in _source_release_targets(
                self.tp_rank, self.tp_size, producer_tp
            ):
                port = int(release["handshake_port"]) + _port_offset(
                    int(release["dp_rank"]),
                    producer_rank,
                    producer_tp,
                    0,
                    int(release["pp_size"]),
                    int(release["dp_size"]),
                )
                addr = make_zmq_path("tcp", release["host"], port)
                payload = msgpack.dumps(
                    {
                        "transfer_id": release["transfer_id"],
                        "consumer_tp_size": count,
                    }
                )
                try:
                    self._send_on_socket(addr, [MSG_RELEASE, payload])
                except Exception:
                    logger.exception(
                        "[CONSUMER] releasing retired source %s at %s failed",
                        release["transfer_id"],
                        addr,
                    )
            logger.info(
                "[CONSUMER] released retired source transfer_id=%s of %s:%s",
                release["transfer_id"],
                release["host"],
                release["handshake_port"],
            )

    def _store_local_split(self, reqs_to_recv: dict) -> list:
        """``(req_id, meta, loaded)`` of every receive to request from P now:
        those whose Store loads ended (``loaded`` the destination block indices
        they filled), then the new ones without a plan. The new ones with a
        plan load on the Store loader first (ATOM_PD_STORE_LOCAL_LOAD)."""
        loader = getattr(self, "_store_loader", None)
        recvs = self._take_store_loads(loader)
        for req_id, meta in reqs_to_recv.items():
            if getattr(meta, "store_resume", False):
                # No producer: the load is the whole receive.
                if loader is None or not loader.submit_resume(req_id, meta):
                    self._finish_store_resume(req_id, meta, None)
                continue
            if (
                loader is not None
                and meta.store_plan
                and not meta.chunked_transfer
                and loader.submit(req_id, meta)
            ):
                continue
            recvs.append((req_id, meta, None))
        return recvs

    def _take_store_loads(self, loader) -> list:
        """The receives whose Store loads ended, to request the rest of from P;
        a store resume's end is reported here instead."""
        if loader is None:
            return []
        recvs = []
        for req_id, meta, loaded in loader.take_done():
            if getattr(meta, "store_resume", False):
                self._finish_store_resume(req_id, meta, loaded)
            else:
                recvs.append((req_id, meta, loaded))
        return recvs

    def _finish_store_resume(self, req_id, meta, loaded) -> None:
        """Report a store resume: received when every planned block loaded,
        else failed (the scheduler then prefills from the HBM hit; a failure on
        any rank fails the request's quorum)."""
        loader = getattr(self, "_store_loader", None)
        ok = (
            loader is not None
            and loaded is not None
            and store_resume_loaded_whole(meta.store_plan, loaded, loader.block_size)
        )
        logger.info(
            "[PD-STORE-RESUME] req=%s Store load %s", req_id, "done" if ok else "failed"
        )
        with self._completion_lock:
            (self.done_recving if ok else self.failed_recving).add(req_id)

    def _send_recv_requests(self, recvs: list) -> None:
        for req_id, meta, store_loaded in recvs:
            write_requests: list[tuple[str, list[bytes]]] = []
            remote_tp_size = meta.tp_size
            if meta.chunked_transfer and not chunked_topology_supported(
                remote_tp_size, self.tp_size, self.pp_size
            ):
                # HTTP admission rejects this before enqueue, so the router
                # cancels P. Keep a defensive check before any RDMA metadata.
                logger.error("Chunked P/D requires D PP=1 and D TP a multiple of P TP")
                with self._completion_lock:
                    self.failed_recving.add(req_id)
                continue
            if remote_tp_size != self.tp_size:
                remote_tp_rank = self.tp_rank % remote_tp_size
            else:
                remote_tp_rank = self.tp_rank

            # Under PP-prefill the producer is one stage process per pipeline
            # rank, each owning a contiguous slice of layers on its own port.
            # The consumer sends the same write_request to every stage; each
            # stage writes only its layer window (see _consumer_region_map).
            remote_pp_size = max(1, meta.remote_pp_size)
            write_nonce = int.from_bytes(os.urandom(8), "big")

            # PD incremental: slice off locally cached prefix blocks; invalid
            # offset falls back to full transfer. Under DCP the same prefix
            # costs dcp_size times as many source blocks.
            remote_block_ids = meta.remote_block_ids or []
            off = meta.num_computed_blocks
            src_block_skip_factor = max(1, meta.src_block_skip_factor)
            off = _receive_block_offset(
                len(meta.local_block_ids),
                len(remote_block_ids),
                off,
                src_block_skip_factor,
                meta.chunked_transfer,
            )
            dst_block_ids = meta.local_block_ids[off:]
            src_block_ids = remote_block_ids[off * src_block_skip_factor :]
            # Blocks the Store load filled are not requested from P: P sends
            # src_keep_index of its blocks past the offset (src_block_skip_factor
            # 1; the plan is only made for P's own layout).
            src_keep_index = stage_keep_index = None
            if isinstance(store_loaded, dict):
                # Per producer stage (a PP x TP1 P, `stage_cuts`): the blocks
                # that stage's objects filled here are not asked of it. Every
                # stage gets the whole src/dst lists and keeps its own indices.
                # Under KV landing each stage's units count from its own
                # pages (`LandingReceiver.begin`'s stage_dst_block_ids).
                if store_loaded and src_block_skip_factor == 1 and remote_pp_size > 1:
                    stage_keep_index = [
                        [
                            i
                            for i in range(len(dst_block_ids))
                            if off + i not in store_loaded.get(stage, ())
                        ]
                        for stage in range(remote_pp_size)
                    ]
                    logger.info(
                        "[CONSUMER] req %s: blocks requested per P stage %s of %d",
                        req_id,
                        [len(keep) for keep in stage_keep_index],
                        len(dst_block_ids),
                    )
            elif store_loaded and src_block_skip_factor == 1:
                src_keep_index = [
                    i for i in range(len(dst_block_ids)) if off + i not in store_loaded
                ]
                dst_block_ids = [dst_block_ids[i] for i in src_keep_index]
                src_block_ids = [
                    src_block_ids[i] for i in src_keep_index if i < len(src_block_ids)
                ]
                logger.info(
                    "[CONSUMER] req %s: %d blocks loaded from this node's Store, "
                    "%d requested from P",
                    req_id,
                    len(store_loaded),
                    len(dst_block_ids),
                )

            # Build the (stage-independent) write_request payload once.
            request_body = {
                "chunked_transfer": meta.chunked_transfer,
                "prompt_digest": meta.prompt_digest,
                "request_id": req_id,
                "transfer_id": meta.transfer_id,
                "consumer_host": self.local_ip,
                "consumer_rpc_port": self.rpc_port,
                "consumer_ib_device": self.ib_device,
                "consumer_dp_rank": self.dp_rank,
                # Consumer's layer count per group for producer stride validation.
                "consumer_num_layers": self._num_local_layers,
                # Role of each of this side's block regions, so the producer can
                # check its per-region plan lands on the same kind of region.
                "consumer_region_roles": self._block_region_roles,
                "consumer_block_bpb": [bpb for _, bpb in self._block_regions],
                # Spec, head runs and width of each region, packed once.
                "consumer_unit_layout": self._unit_layout,
                "dst_block_ids": dst_block_ids,
                # Source block_ids, so every PP stage transfers without a
                # local lookup.
                "src_block_ids": src_block_ids,
                # Producer slices its local prefill block_ids by this offset in
                # the TP-TP path (where it uses its own cache, not src above).
                "num_computed_blocks": off,
                "src_block_skip_factor": src_block_skip_factor,
                "src_keep_index": src_keep_index,
                # Per PP stage: the indices of dst/src_block_ids it writes.
                "stage_keep_index": stage_keep_index,
                "notify_host": self.local_ip,
                "notify_port": self.notification_port,
                "consumer_tp_size": self.tp_size,
                # Which head shard of TP-sharded slot state this rank holds.
                "consumer_tp_rank": self.tp_rank,
                "write_nonce": write_nonce,
                # Ask each producer rank to acknowledge receipt: that starts
                # this rank's receive deadline for it (_record_write_ack).
                "write_ack": True,
                # DCP relayout: which shard of each block this rank owns.
                "consumer_dcp_size": self.dcp_size,
                "consumer_dcp_rank": self.dcp_rank,
                "consumer_dcp_interleave": self.dcp_interleave_size,
            }

            consumer_staging_pool_idx = -1
            if self._has_slot_regions or (
                meta.chunked_transfer and self._swa_block_regions
            ):
                # Chunked SWA-only requests also transfer final window state.
                # Keep the legacy registration/dispatch contract unchanged.
                # Acquire one staging pool slot for this request's state RDMA.
                consumer_staging_addr = 0
                if self._staging_pool_size > 0:
                    consumer_staging_pool_idx = self._staging_slots.acquire()
                    consumer_staging_addr = (
                        self._staging_base_addr
                        + consumer_staging_pool_idx * self._staging_slot_bytes
                    )
                request_body.update(
                    {
                        "has_slot_regions": True,
                        # Recurrent state is slot-indexed, and prefix
                        # checkpointing may move the producer request after its
                        # initial allocation.
                        "src_slot_index": meta.remote_slot_index,
                        "src_swa_block_ids": meta.remote_swa_block_ids,
                        "dst_slot_index": meta.local_slot_index,
                        "consumer_block_base_addrs": [
                            b for b, _ in self._block_regions
                        ],
                        "consumer_block_bpb": [bpb for _, bpb in self._block_regions],
                        "consumer_region_roles": self._block_region_roles,
                        # SWA ring, keyed by state slot. The whole region
                        # travels, not just its base: a reverse-indexed one
                        # needs its extent to place slot 0.
                        "dst_swa_block_ids": meta.local_swa_block_ids,
                        "consumer_swa_block_regions": [
                            asdict(r) for r in self._swa_block_regions
                        ],
                        "consumer_slot_base_addrs": [b for b, _ in self._slot_regions],
                        "consumer_slot_bps": [bps for _, bps in self._slot_regions],
                        "consumer_staging_addr": consumer_staging_addr,
                        "consumer_staging_bytes": self._staging_slot_bytes,
                    }
                )
                if self._fp4_index_layout:
                    # Version fence. A producer predating the two-region FP4
                    # layout looks up "consumer_block_base_addrs"
                    # unconditionally, so publishing under an FP4-only key
                    # makes it raise KeyError, which _execute_transfer turns
                    # into a transfer failure. The mixed-version pair fails
                    # closed instead of writing FP8-shaped bytes into FP4
                    # regions. Current producers accept either key.
                    request_body["consumer_block_base_addrs_fp4"] = request_body.pop(
                        "consumer_block_base_addrs"
                    )
            else:
                request_body["consumer_base_addrs"] = self.kv_caches_base_addr

            write_request = msgpack.dumps(request_body)

            stage_addrs: dict[int, str] = {}
            for stage in range(remote_pp_size):
                remote_port = meta.remote_handshake_port + _port_offset(
                    meta.remote_dp_rank,
                    remote_tp_rank,
                    remote_tp_size,
                    stage,
                    remote_pp_size,
                    meta.remote_dp_size,
                )
                stage_addrs[stage] = make_zmq_path("tcp", meta.remote_host, remote_port)
            # KV landing: each stage gets its own write request carrying the
            # landing partition it may write (see landing.py).
            stage_requests: dict[int, bytes] = {}
            landing = self._landing
            # An evacuated decode has no staging to land through: it writes
            # the pages directly, as it holds them (same layout and TP).
            if getattr(meta, "evacuated_source", False):
                landing = None
            if landing is not None and (
                not meta.chunked_transfer
                or (
                    self._landing_spec is not None
                    and self._landing_spec.supports_chunks
                )
            ):
                for stage, addr in stage_addrs.items():
                    advertised = landing.advertise(addr, remote_pp_size)
                    if advertised is not None:
                        if (
                            self._landing_spec is not None
                            and self._landing_spec.wire_layout != TOKEN_UNITS
                        ):
                            advertised = {
                                **advertised,
                                "layout": self._landing_spec.wire_layout,
                            }
                        stage_requests[stage] = msgpack.dumps(
                            {**request_body, "mla_landing": advertised}
                        )

            # Registered before the first send: a producer failure can be
            # notified while this loop is still running, and the handler needs
            # the slot and block records to already be there or it cannot
            # reclaim them. A landing request settles in the receiver instead
            # of the write-done tables.
            if stage_requests:
                if meta.chunked_transfer:
                    with self._completion_lock:
                        self._pending_handoffs[req_id] = _PendingHandoff(
                            landing_nonce=write_nonce, expected=remote_pp_size
                        )
                landing.begin(
                    req_id,
                    write_nonce,
                    dst_block_ids,
                    stage_addrs,
                    stage_dst_block_ids=(
                        None
                        if stage_keep_index is None
                        else {
                            stage: [dst_block_ids[i] for i in keep]
                            for stage, keep in enumerate(stage_keep_index)
                        }
                    ),
                )
            else:
                with self._completion_lock:
                    self._pending_recv_expected[req_id] = remote_pp_size
                    self._pending_recv_nonce[req_id] = write_nonce
                    self._pending_recv_stall_watch[req_id] = time.monotonic()
                    if meta.chunked_transfer:
                        self._pending_handoffs[req_id] = _PendingHandoff()
            self._pending_recv.add(req_id)
            # Only delta blocks need fencing; reused prefix blocks are coherent.
            self._pending_recv_blocks[req_id] = list(dst_block_ids)
            if meta.local_slot_index >= 0:
                self._pending_recv_slots[req_id] = (
                    meta.local_slot_index,
                    consumer_staging_pool_idx,
                )

            for stage, remote_addr in stage_addrs.items():
                if stage == 0 and remote_pp_size > 1 and not meta.chunked_transfer:
                    # stage-0 owns the block manager; it must not reuse the shared
                    # page table until all stages finished writing (see
                    # _record_release / _record_write_done).
                    with self._completion_lock:
                        self._release_targets[req_id] = (
                            remote_addr,
                            meta.transfer_id,
                            self.tp_size,
                        )
                write_requests.append(
                    (
                        remote_addr,
                        [MSG_WRITE_REQUEST, stage_requests.get(stage, write_request)],
                    )
                )
                logger.debug(
                    "[CONSUMER] write_request queued for req %s (transfer_id=%s) "
                    "to stage %d/%d at %s, off=%d, dst_block_ids=%s",
                    req_id,
                    meta.transfer_id,
                    stage,
                    remote_pp_size,
                    remote_addr,
                    off,
                    dst_block_ids[:10],
                )
            # Per request, not after the loop: the next request may block in
            # `_staging_slots.acquire()` until a transfer already prepared here
            # completes and frees its row, which needs its write request out.
            # This request's destination memory -- its pages and its staging
            # row -- is all assigned by now, so its fence is recorded here.
            self._enqueue_write_requests(write_requests, self._record_write_fence())

    def _record_write_fence(self) -> torch.cuda.Event | None:
        """One request's fence: an event on the runner thread's current
        stream, recorded once all of its destination memory (pages and staging
        row) is assigned; None (``ATOM_PD_WRITE_EVENT_FENCE=0``) falls back to
        a whole-device synchronize before posting.

        It orders the request's write request after every pending GPU reader
        and writer of that memory: the forwards launched before this call (a
        freed owner's last, deferred-output forward may still write its
        pages), and the ``_scatter_slot`` copy out of a reused staging row,
        which ``_complete_recv`` enqueued on the device's default stream --
        the stream the runner launches on -- before it released the row this
        request's ``acquire()`` returned. Per request, as
        ``LandingReceiver.begin`` records its landing fence.
        """
        if not envs.ATOM_PD_WRITE_EVENT_FENCE:
            return None
        event = torch.cuda.Event()
        event.record(torch.cuda.current_stream(self._cuda_device))
        return event

    def _enqueue_write_requests(
        self, write_requests: list, fence: torch.cuda.Event | None = None
    ) -> None:
        with self._write_cv:
            if self._write_closed:
                return
            self._write_queue.extend(write_requests)
            if write_requests:
                self._write_fences.append((len(write_requests), fence))
            if self._write_thread is None:
                # Daemon: a hung device must not keep the process from exiting.
                self._write_thread = threading.Thread(
                    target=self._write_request_loop,
                    name="mooncake-write-request",
                    daemon=True,
                )
                self._write_thread.start()
            self._write_cv.notify()

    def _write_request_loop(self) -> None:
        torch.cuda.set_device(self._cuda_device)
        while self._post_queued_write_requests():
            pass

    def _post_queued_write_requests(self) -> bool:
        """Post every write request queued so far, once each one's fence
        completed. False once closed or failed.

        A slot or block handed to a new request may have just been freed by
        one whose last forward is still running -- with deferred output the
        engine learns a request finished one forward late -- and that forward
        writes it. The producer's RDMA is ordered against no stream here, so
        it could land first and be overwritten.

        One wait covers every request queued before it started, so a burst of
        receives pays at most about one step of TTFT rather than one step per
        request ahead of it in the burst.

        A staging row handed to a new request may likewise still be read by
        the ``_scatter_slot`` copy of the request that released it.

        The wait is on the per-request events ``start_load_kv`` recorded once
        each request's pages and staging row were assigned
        (``_record_write_fence``), polled, so it ends when the GPU work queued
        ahead of them ends. A whole-device synchronize here -- the fallback,
        used when any request in the batch came without an event -- returns
        only once the device is idle, which a busy decode reaches only when it
        stalls, and while it waits it holds up the runner thread's next kernel
        launch until the running step drains: that rank's forward returns
        late, and under DP attention every rank waits for it.
        """
        with self._write_cv:
            self._write_cv.wait_for(lambda: self._write_queue or self._write_closed)
            if self._write_closed:
                return False
            batch, self._write_queue = self._write_queue, []
            fences, self._write_fences = self._write_fences, []
        try:
            events = [event for _, event in fences if event is not None]
            if sum(n for n, event in fences if event is not None) < len(batch):
                torch.cuda.synchronize(self._cuda_device)
            elif not self._wait_write_fences(events):
                return False
            for addr, parts in batch:
                if addr not in self._verified_producers:
                    self._verify_producer(addr)
                    self._verified_producers.add(addr)
                # Under the lock `close()` takes: once it returns nothing more
                # is posted, since teardown then releases the memory a late
                # request would have the producer write into.
                with self._write_cv:
                    if self._write_closed:
                        return False
                    self._send_on_socket(addr, parts)
        except Exception as e:
            logger.exception("[CONSUMER] failed to post write requests")
            self._write_request_error = e
            # The engine thread may be blocked taking a staging row only this
            # request's transfer would have returned.
            self._staging_slots.fail(e)
            return False
        return True

    def _wait_write_fences(self, events: list) -> bool:
        """Wait until every event in ``events`` completed; False if closed,
        including by a ``close()`` that lands during the last ``query``, so
        nothing (not even producer verification) follows teardown.

        Polled with ``query`` rather than a host-blocking synchronize, so this
        thread never sits inside the HIP runtime while the runner thread
        launches. All events of one batch were recorded on one stream in queue
        order, so they complete in order and the poll walks them once.
        """
        for event in events:
            while not event.query():
                if self._write_closed:
                    return False
                time.sleep(WRITE_FENCE_POLL_S)
        return not self._write_closed

    def _verify_producer(self, addr: str) -> None:
        """Refuse a producer whose state slot is not the size of ours, or whose
        `transfers_state` differs from ours, once, on first contact. Only a
        consumer with slot regions asks: a producer moving state to one without
        them fails each transfer in `pair_units` instead.

        Both sizes are fixed at startup (DeepSeek-V4.1's follows the DSpark
        config), so a mismatch is a deployment error; caught here it fails
        this consumer before anything is written, rather than every transfer
        after its pages already moved. The producer re-checks per transfer
        for layouts this cannot map (pipeline-parallel producer stages).
        """
        if not self._has_slot_regions:
            return
        sock = self.zmq_context.socket(zmq.DEALER)
        try:
            sock.setsockopt(zmq.LINGER, 0)
            sock.connect(addr)
            sock.send_multipart([MSG_GET_META])
            if not sock.poll(PD_META_TIMEOUT_MS):
                logger.warning(
                    "[CONSUMER] producer at %s did not send its metadata in "
                    "%d ms; leaving the slot-size check to the producer",
                    addr,
                    PD_META_TIMEOUT_MS,
                )
                return
            meta = self._decoder.decode(sock.recv_multipart()[-1])
        finally:
            sock.close()
        if (
            meta.transfers_state is not None
            and meta.transfers_state != self._transfers_state
        ):
            raise RuntimeError(
                f"Mooncake producer at {addr} moves "
                f"{'' if meta.transfers_state else 'no '}per-request state, this "
                f"consumer {'does' if self._transfers_state else 'does not'}; "
                "prefill and decode must run the same model and spec config"
            )
        mine = [bps for _, bps in self._slot_regions]
        theirs = list(meta.slot_bps or [])
        segments = self._slot_region_tp_segments or [None] * len(mine)
        replicated = self._slot_region_tp_replicated or [False] * len(mine)
        split = any(
            seg is not None and not rep for seg, rep in zip(segments, replicated)
        )
        if split and meta.tp_size not in (None, 1, self.tp_size):
            # Receives pair ranks round robin (DCP shards, chunked admission),
            # which matches a split slot's owner only from a TP1 producer.
            raise RuntimeError(
                f"Mooncake producer at {addr} (TP {meta.tp_size}) would split "
                f"its state slots for this consumer (TP {self.tp_size}); a "
                "split slot comes only from a TP1 producer"
            )
        if not meta.has_slot_regions or len(theirs) != len(mine):
            # A different region count is a pipeline-parallel producer stage;
            # its mapping is the producer's to check.
            return
        expected = producer_slot_bps(
            mine,
            self._slot_region_tp_segments,
            self._slot_region_tp_replicated,
            self.tp_size,
            meta.tp_size,
        )
        if theirs != expected:
            raise RuntimeError(
                f"Mooncake producer at {addr} (TP {meta.tp_size}) has state "
                f"slots of {theirs} B, this consumer (TP {self.tp_size}) "
                f"expects {expected} B; prefill and decode must run the same "
                "model and spec config"
            )

    def close(self) -> None:
        """Stop posting at worker teardown. Queued write requests, including a
        batch the worker already took, are dropped rather than sent while this
        process goes away; none is posted after this returns."""
        if self.is_producer:
            return
        with self._write_cv:
            self._write_closed = True
            self._write_queue = []
            self._write_fences = []
            self._write_cv.notify_all()

    # -----------------------------------------------------------------
    # Send worker streams
    # -----------------------------------------------------------------

    def _send_worker_stream(self) -> torch.cuda.Stream:
        """The calling send worker's staging stream, created on first use.

        A private stream per worker lets ``synchronize`` wait for this
        worker's gathers and ready event only, not every other worker's.
        """
        streams = self._send_worker_streams
        stream = getattr(streams, "stream", None)
        if stream is None:
            stream = streams.stream = torch.cuda.Stream(device=self._cuda_device)
        return stream

    # -----------------------------------------------------------------
    # KVConnectorBase: get_finished
    # -----------------------------------------------------------------

    def get_finished(self) -> KVConnectorOutput:
        """Return send/recv completion status and clear internal sets."""
        if not self.is_producer and self._write_request_error is not None:
            raise RuntimeError(
                "Mooncake consumer could not post a write request"
            ) from self._write_request_error
        if self._landing is not None:
            self._landing.sweep()
        self._expire_pending_recvs()
        self._report_held_failures()
        ready = self._take_store_loads(getattr(self, "_store_loader", None))
        if ready:
            self._send_recv_requests(ready)
        if self.is_producer:
            # Also when prefill goes idle and records no new batch.
            with self._completed_prefills_lock:
                self._drop_stale_kv_ready_events(time.monotonic())
        self._dispatch_ready_chunked_requests()
        with self._completed_prefills_lock:
            source_completions = self._admission_results
            self._admission_results = set()
            for transfer_id, state in list(self._chunked_prefills.items()):
                if state.source_safe():
                    # Connector channels receive both TP and PP quorum before
                    # the head scheduler can retire this source claim.
                    source_completions.add(
                        ConnectorCompletion("pd_source_safe", state.req_id, True)
                    )
                    state.cancel()  # Late holders of the object cannot acquire it.
                    self._retire_chunked_transfer(transfer_id, source_reported=True)
                    del self._chunked_prefills[transfer_id]
                    self._chunked_local_ids.pop(state.req_id, None)
                    self._kv_cache_ready_events.pop(state.req_id, None)
        with self._completion_lock:
            received_handoffs = self._received_handoffs
            self._received_handoffs = {}
            ds = self.done_sending.copy()
            dr = self.done_recving.copy()
            failed = self.failed_recving.copy()
            self.done_sending.clear()
            self.done_recving.clear()
            self.failed_recving.clear()
            refused = getattr(self, "_refused_recving", None)
            if refused:
                # With their failure, so the scheduler reads both in one step.
                source_completions |= {
                    ConnectorCompletion("pd_recv_refused", req_id, True)
                    for req_id in refused
                }
                refused.clear()
        if ds or dr or failed:
            logger.debug(
                "[%s] get_finished: sending=%s, recving=%s, failed_recving=%s",
                "PRODUCER" if self.is_producer else "CONSUMER",
                ds,
                dr,
                failed,
            )
        return KVConnectorOutput(
            finished_sending=ds,
            finished_recving=dr,
            failed_recving=failed,
            connector_completions=source_completions,
            received_handoffs=received_handoffs,
        )

    def get_finished_recv_blocks(self) -> list[int]:
        """Return block IDs from recently completed RDMA receives."""
        with self._fence_lock:
            blocks = self._blocks_pending_fence
            self._blocks_pending_fence = []
        return blocks

    # -----------------------------------------------------------------
    # Producer: write listener (ZMQ ROUTER)
    # -----------------------------------------------------------------

    @property
    def notification_port(self) -> int:
        """Port the consumer's notification listener owns.

        Only meaningful after ``_await_listener`` has returned; reading it
        earlier is a bug, not a value to guess at.
        """
        port = self._notification_port
        if port is None:
            raise RuntimeError("Mooncake notification listener is not bound yet")
        return port

    def _publish_listener_state(self, exc: BaseException | None = None) -> None:
        """Hand this listener's bind outcome to whoever is waiting on it."""
        if exc is not None:
            self._listener_error = exc
            logger.exception("Mooncake side-channel listener died")
        self._listener_bound.set()

    def _await_listener(self, timeout: float = 60.0) -> None:
        """Block until the side-channel listener owns its socket, else raise."""
        role = "write" if self.is_producer else "notification"
        if not self._listener_bound.wait(timeout):
            raise RuntimeError(
                f"Mooncake {role} listener did not bind within {timeout}s"
            )
        if self._listener_error is not None:
            raise RuntimeError(
                f"Mooncake {role} listener failed to bind"
            ) from self._listener_error

    def _write_listener(self) -> None:
        """Accept write requests from consumers and dispatch RDMA writes."""
        # Unlike the consumer's notification port this one is derived from
        # handshake_port, so consumers can address it without a handshake; it
        # cannot be delegated to the kernel.
        path = make_zmq_path("tcp", "*", self._side_channel_port)
        try:
            with zmq_socket_ctx(path, zmq.ROUTER, bind=True) as sock:
                logger.info("Mooncake write listener bound to %s", path)
                self._publish_listener_state()
                while True:
                    # P can be completely idle if this request was never admitted.
                    # Expire queued lookups without depending on scheduler polling
                    # or another incoming message to wake this listener.
                    self._dispatch_ready_chunked_requests()
                    self._expire_unpulled_sources()
                    self._expire_evacuated_sources()
                    if not sock.poll(timeout=1000):
                        continue
                    parts = sock.recv_multipart()
                    identity, msg_type = parts[0], parts[1]

                    if msg_type == MSG_GET_META:
                        encoded = self._encoder.encode(self._local_metadata)
                        sock.send_multipart([identity, b"", encoded])
                        logger.debug("Sent metadata to peer")

                    elif msg_type == MSG_WRITE_REQUEST:
                        request_data = msgpack.loads(parts[2])
                        if not request_data.get("chunked_transfer"):
                            request_data["_deadline"] = (
                                time.monotonic() + PD_TRANSFER_DEADLINE_S
                            )
                            if request_data.get("write_ack"):
                                self._ack_write_request(request_data)
                        logger.debug(
                            "[PRODUCER] Received write_request for req %s "
                            "(transfer_id=%s, consumer=%s:%s)",
                            request_data["request_id"],
                            request_data.get("transfer_id"),
                            request_data.get("consumer_host"),
                            request_data.get("consumer_rpc_port"),
                        )
                        landing = request_data.get("mla_landing")
                        if landing is not None:
                            # Adopt the partition before any worker needs it,
                            # chunked PAGE transfers included.
                            try:
                                self._landing_credits.sync(
                                    f"{request_data['consumer_host']}:"
                                    f"{request_data['consumer_rpc_port']}",
                                    landing,
                                )
                            except Exception:
                                # Not adopted: the transfer finds no credit and
                                # stages its units, or fails on the same field.
                                logger.exception(
                                    "[PRODUCER] adopting a landing partition failed"
                                )
                        if request_data.get("chunked_transfer"):
                            with self._completed_prefills_lock:
                                self._pending_chunked_requests.append(
                                    (request_data, time.monotonic())
                                )
                            self._dispatch_ready_chunked_requests()
                        elif not self._claim_unpulled(request_data.get("transfer_id")):
                            # Given up: its blocks may be reused already.
                            self._send_executor.submit(
                                self._notify_transfer_result,
                                request_data,
                                success=False,
                                started_writes=False,
                                refused=True,
                            )
                        elif self._claim_evacuated_pull(
                            request_data.get("transfer_id")
                        ):
                            self._send_executor.submit(
                                self._execute_evacuated_transfer, request_data
                            )
                        else:
                            self._send_executor.submit(
                                self._execute_transfer, request_data
                            )

                    elif msg_type == MSG_LANDING_CREDIT:
                        try:
                            data = msgpack.loads(parts[2])
                            self._landing_credits.release(
                                data["consumer"], data["epoch"], data["slots"]
                            )
                        except Exception:
                            # Write requests arrive on this thread too.
                            logger.exception(
                                "[PRODUCER] handling a landing credit failed"
                            )

                    elif msg_type == MSG_RELEASE:
                        data = msgpack.loads(parts[2])
                        self._record_release(
                            data["transfer_id"], data.get("consumer_tp_size", 1)
                        )

                    else:
                        logger.error("Unknown message type: %s", msg_type)
        except BaseException as exc:
            self._publish_listener_state(exc)
            raise

    def _ack_write_request(self, request_data: dict) -> None:
        """Tell the consumer this rank has the request, and for how long it writes.

        Sent right after the transfer deadline is stamped, so the consumer's
        receive deadline for this rank starts after it and never ends while
        this rank can still start a write, however long the request took to
        arrive. Without the ack the consumer waits for the write-done with no
        deadline, which is safe.
        """
        ack = {
            "request_id": request_data["request_id"],
            "write_nonce": request_data.get("write_nonce", 0),
            "pp_rank": self.pp_rank,
            "tp_rank": self.tp_rank,
            "write_window_s": _write_window_s(),
        }
        path = make_zmq_path(
            "tcp", request_data["notify_host"], request_data["notify_port"]
        )
        try:
            self._send_on_socket(path, [MSG_WRITE_ACK, msgpack.dumps(ack)])
        except Exception:
            logger.exception(
                "[PRODUCER] acknowledging write request %s failed",
                request_data["request_id"],
            )

    def _record_release(self, transfer_id: TransferId, consumer_tp_size: int) -> None:
        """Count a consumer-rank release; free the shared page after all ranks.

        PP-prefill only. Each decode rank sends one release once it has received
        the KV from every stage, so ``consumer_tp_size`` releases mean all
        stage×rank writes for this request are done and stage-0 may reuse the
        page table. Marks the request in ``done_sending`` for the scheduler.
        """
        with self._completion_lock:
            if transfer_id in self._released_transfers:
                # Already released once; a duplicate/late release must not
                # re-add to done_sending (the block was already freed → the
                # scheduler would assert on a missing deferred block).
                return
            count = self._release_count.get(transfer_id, 0) + 1
            if count < consumer_tp_size:
                self._release_count[transfer_id] = count
                return
            self._release_count.pop(transfer_id, None)
            self._released_transfers.add(transfer_id)
            self._mark_done_sending(transfer_id)
        if hasattr(self, "_unpulled"):
            # A source released with no write request (a decode retired it,
            # `_release_retired_sources`, or declined an evacuated one's
            # pull): its clocks stop, so it is not reported sent twice, and a
            # late write request is refused.
            with self._unpulled_lock:
                self._unpulled.pop(transfer_id, None)
                if transfer_id not in self._asked_sources:
                    self._given_up_sources[transfer_id] = None
            with self._evacuated_lock:
                self._evacuated_deadlines.pop(transfer_id, None)
        self._drop_completed_prefill(transfer_id)
        logger.debug(
            "[PRODUCER] All %d decode ranks released transfer_id=%s; page freed",
            consumer_tp_size,
            transfer_id,
        )

    # -----------------------------------------------------------------
    # Producer: execute RDMA write
    # -----------------------------------------------------------------

    def _execute_transfer(self, request_data: dict) -> None:
        """Compute offsets and perform RDMA write for a single request."""
        self._send_transfer.posted = False
        try:
            req_id = request_data["request_id"]
            transfer_id = request_data.get("transfer_id", req_id)
            consumer_host = request_data["consumer_host"]
            consumer_rpc_port = request_data["consumer_rpc_port"]
            dst_block_ids = request_data["dst_block_ids"]
            consumer_tp_size = request_data.get("consumer_tp_size", self.tp_size)
            consumers_per_rank = max(1, consumer_tp_size // self.tp_size)
            consumer_dcp_size = max(1, request_data.get("consumer_dcp_size", 1))
            has_slot_data = request_data.get("has_slot_regions", False)

            logger.debug(
                "[PRODUCER] _execute_transfer: req_id=%s, transfer_id=%s, "
                "consumer=%s:%s, dst_blocks=%d, has_slot_data=%s",
                req_id,
                transfer_id,
                consumer_host,
                consumer_rpc_port,
                len(dst_block_ids),
                has_slot_data,
            )

            request_src_block_ids = request_data.get("src_block_ids")
            final_src_slot = -1
            if has_slot_data:
                try:
                    final_src_slot = int(request_data["src_slot_index"])
                except (KeyError, TypeError, ValueError):
                    pass
                if final_src_slot < 0:
                    raise RuntimeError(
                        "stateful Mooncake transfer is missing the producer's "
                        f"final source slot (req_id={req_id}, "
                        f"transfer_id={transfer_id})"
                    )
            if self.pp_size == 1:
                # TP-TP: authoritative block_ids come from the local prefill
                # cache (populated by the scheduler). Wait for it.
                prefill_data = self._wait_for_prefill_data(transfer_id)
                if prefill_data is None:
                    logger.error(
                        "[PRODUCER] Timed out waiting for prefill data for "
                        "transfer_id=%s (req_id=%s). Available keys: %s",
                        transfer_id,
                        req_id,
                        list(self._completed_prefills.keys()),
                    )
                    self._notify_transfer_result(request_data, success=False)
                    return
            else:
                # PP: the consumer sends every stage the head's src_block_ids and
                # the final source slot, so a stage keeps no saved prefill.
                if request_src_block_ids is None:
                    logger.error(
                        "[PRODUCER] PP stage %d got no src_block_ids for "
                        "transfer_id=%s (req_id=%s); cannot transfer.",
                        self.pp_rank,
                        transfer_id,
                        req_id,
                    )
                    self._notify_transfer_result(request_data, success=False)
                    return
                prefill_data = {
                    "block_ids": request_src_block_ids,
                    "slot_index": final_src_slot,
                }

            src_block_ids = prefill_data["block_ids"]
            # The consumer loaded the others of this stage's layers from its
            # node's Store (ATOM_PD_STORE_LOCAL_LOAD); a stage that keeps no
            # block writes nothing but its write-done.
            stage_keep = request_data.get("stage_keep_index")
            nothing_to_write = False
            if self.pp_size > 1 and stage_keep is not None:
                keep = stage_keep[self.pp_rank]
                src_block_ids = [src_block_ids[i] for i in keep]
                dst_block_ids = [dst_block_ids[i] for i in keep]
                nothing_to_write = not dst_block_ids and not has_slot_data
            kv_cache_ready_event = self._get_kv_cache_ready_event(transfer_id)
            src_block_skip_factor = max(
                1, request_data.get("src_block_skip_factor", consumer_dcp_size)
            )
            # PD incremental (TP-TP only): consumer already sliced dst; slice
            # producer's src by the same offset. PP src arrives pre-sliced.
            if self.pp_size == 1:
                # Destination offset counts consumer blocks; unsharded producers
                # store dcp_size source blocks per destination block.
                off = request_data.get("num_computed_blocks", 0) * src_block_skip_factor
                if 0 < off < len(src_block_ids):
                    src_block_ids = src_block_ids[off:]
                # The consumer loaded the other blocks from its node's Store.
                keep = request_data.get("src_keep_index")
                if keep is not None:
                    src_block_ids = [src_block_ids[i] for i in keep]
            expected_dst_blocks = -(-len(src_block_ids) // src_block_skip_factor)
            if len(dst_block_ids) != expected_dst_blocks:
                logger.error(
                    "[PRODUCER] src/dst block count mismatch for req %s "
                    "(src=%d, dst=%d, expected dst=%d at skip=%d dcp_size=%d); "
                    "aborting transfer to avoid misaligned KV.",
                    req_id,
                    len(src_block_ids),
                    len(dst_block_ids),
                    expected_dst_blocks,
                    src_block_skip_factor,
                    consumer_dcp_size,
                )
                self._notify_transfer_result(request_data, success=False)
                return
            if (
                has_slot_data
                and consumer_dcp_size > 1
                and self.dcp_size not in (1, consumer_dcp_size)
            ):
                # An unsharded producer relayouts its MLA pages per token
                # (`_execute_block_slot_transfer`); a sharded one would have
                # to reshard, which nothing here does.
                raise RuntimeError(
                    "P/D slot-region transfer does not support asymmetric DCP "
                    f"(producer_dcp={self.dcp_size}, consumer_dcp={consumer_dcp_size})"
                )
            if has_slot_data:
                initial_src_slot = int(prefill_data.get("slot_index", -1))
                prefill_data = dict(prefill_data)
                prefill_data["slot_index"] = final_src_slot
                prefill_data["swa_block_ids"] = request_data.get(
                    "src_swa_block_ids", prefill_data.get("swa_block_ids", [])
                )
                logger.debug(
                    "[PD-STATE-SLOT] transfer req_id=%s transfer_id=%s "
                    "initial_src_slot=%d final_src_slot=%d dst_slot=%d",
                    req_id,
                    transfer_id,
                    initial_src_slot,
                    final_src_slot,
                    int(request_data.get("dst_slot_index", -1)),
                )
            target = f"{consumer_host}:{consumer_rpc_port}"

            # Keep this engine local to the request: concurrent requests can
            # target different decode rails, including during retries/staging.
            engine = self.transfer_engine
            if self._rail_pool is not None:
                engine = self._rail_pool.get(request_data.get("consumer_ib_device"))
                logger.debug(
                    "Mooncake matched rail: req=%s p_dp=%d d_dp=%s device=%s",
                    req_id,
                    self.dp_rank,
                    request_data.get("consumer_dp_rank"),
                    request_data.get("consumer_ib_device"),
                )

            if hasattr(engine, "get_first_buffer_address"):
                remote_buf = engine.get_first_buffer_address(target)
                if remote_buf == 0:
                    logger.error(
                        "[PRODUCER] Consumer %s has NO registered buffers.",
                        target,
                    )

            if nothing_to_write:
                transfer_ok = True
            elif has_slot_data:
                transfer_ok = self._execute_block_slot_transfer(
                    request_data,
                    target,
                    src_block_ids,
                    dst_block_ids,
                    prefill_data,
                    req_id,
                    kv_cache_ready_event=kv_cache_ready_event,
                    engine=engine,
                )
            else:
                transfer_ok = self._execute_block_transfer(
                    request_data,
                    target,
                    src_block_ids,
                    dst_block_ids,
                    req_id,
                    kv_cache_ready_event,
                    engine=engine,
                )

            if not transfer_ok:
                logger.error(
                    "[PRODUCER] transfer failed for req %s (transfer_id=%s); "
                    "not sending write-done",
                    req_id,
                    transfer_id,
                )
                self._notify_transfer_result(request_data, success=False)
                return

            # Notify consumer — all data (blocks + slot state) is written.
            self._notify_transfer_result(request_data, success=True)

            # Track refcount for multi-consumer TP fan-out.
            all_done = False
            with self._transfer_refcount_lock:
                if transfer_id not in self._transfer_refcount:
                    self._transfer_refcount[transfer_id] = consumers_per_rank
                self._transfer_refcount[transfer_id] -= 1
                if self._transfer_refcount[transfer_id] <= 0:
                    self._transfer_refcount.pop(transfer_id)
                    all_done = True

            if all_done:
                if self.pp_size > 1:
                    if self.pp_rank != 0:
                        # Stage 0 frees its ready event on release, which only
                        # it receives.
                        self._drop_completed_prefill(transfer_id)
                    # PP-prefill: this stage's write is done, but stage-0 must not
                    # reuse the shared page until ALL stages finish. Freeing is
                    # deferred to _record_release (driven by consumer releases).
                    logger.debug(
                        "[PRODUCER] stage pp_rank=%d served %d consumers for "
                        "transfer_id=%s; awaiting release",
                        self.pp_rank,
                        consumers_per_rank,
                        transfer_id,
                    )
                else:
                    with self._completion_lock:
                        self._mark_done_sending(transfer_id)
                    self._drop_completed_prefill(transfer_id)
                    logger.debug(
                        "[PRODUCER] All %d consumers served for transfer_id=%s",
                        consumers_per_rank,
                        transfer_id,
                    )
        except Exception:
            logger.exception(
                "[PRODUCER] transfer FAILED for req %s (transfer_id=%s); "
                "notifying consumer so the request does not hang.",
                request_data.get("request_id"),
                request_data.get("transfer_id"),
            )
            try:
                self._notify_transfer_result(request_data, success=False)
            except Exception:
                logger.exception(
                    "[PRODUCER] failed to notify consumer of transfer failure"
                )
        finally:
            self._send_transfer.posted = True

    def _acquire_chunked_reader(
        self, state: ChunkedPrefill, request_data: dict
    ) -> bool:
        # The notification endpoint identifies the consumer worker; request ID
        # and nonce distinguish its receive attempt from duplicate messages.
        consumer_identity = (
            request_data["notify_host"],
            request_data["notify_port"],
            request_data["request_id"],
            request_data.get("write_nonce", 0),
        )
        # With TP fan-out, each producer rank serves this many consumer ranks,
        # each with an independent cursor over the same source block table.
        num_consumers_per_producer_rank = max(
            1, request_data.get("consumer_tp_size", self.tp_size) // self.tp_size
        )
        return state.acquire(
            consumer_identity=consumer_identity,
            expected_readers=num_consumers_per_producer_rank,
        )

    def _retire_chunked_transfer(
        self, transfer_id: TransferId, source_reported: bool = False
    ) -> None:
        """Remember a terminal ID without retaining blocks; caller holds the lock.

        The value records whether `pd_source_safe` was reported for it, so a
        later save of a retired transfer can still release its claim."""
        self._retired_chunked_transfers[transfer_id] = bool(
            source_reported or self._retired_chunked_transfers.get(transfer_id)
        )
        if len(self._retired_chunked_transfers) > CHUNKED_RETIRED_TRANSFER_LIMIT:
            self._retired_chunked_transfers.popitem(last=False)

    def _report_chunked_admissions(self) -> None:
        """Require every D TP/DCP recipient of this P rank; caller holds the lock.

        Worker completions then take the existing P TP and PP quorum. Readiness
        holds no send thread, and pending requests keep D's full prompt addresses.
        """
        destinations = {}
        for data, _ in self._pending_chunked_requests:
            size = data["consumer_tp_size"]
            rank = data.get("consumer_tp_rank", 0)
            if size < self.tp_size or size % self.tp_size:
                continue
            if not 0 <= rank < size or rank % self.tp_size != self.tp_rank:
                continue
            destinations.setdefault(data["transfer_id"], set()).add((size, rank))
        for req_id, transfer_id in list(self._chunked_admissions.items()):
            retired = transfer_id in self._retired_chunked_transfers
            ranks = destinations.get(transfer_id, set())
            ready = any(
                ranks
                == {(size, rank) for rank in range(self.tp_rank, size, self.tp_size)}
                for size, _ in ranks
            )
            if ready or retired:
                self._admission_results.add(
                    ConnectorCompletion("pd_admission_ready", req_id, not retired)
                )
                del self._chunked_admissions[req_id]
                if retired:
                    self._chunked_local_ids.pop(req_id, None)

    def _dispatch_ready_chunked_requests(self) -> None:
        """Do not occupy send threads with requests P has not admitted.

        D may schedule in a different order from P. Letting such requests wait
        in the bounded send pool can strand computed requests behind them while
        their pinned pages prevent P from admitting the pool's waiters.
        """
        submissions = []
        failures = []
        with self._completed_prefills_lock:
            self._report_chunked_admissions()
            registered = set(self._chunked_local_ids.values())
            pending = []
            for data, queued_at in self._pending_chunked_requests:
                if data["transfer_id"] in self._retired_chunked_transfers:
                    failures.append(data)
                    continue
                state = self._chunked_prefills.get(data["transfer_id"])
                if state is None or not (state.num_ready_blocks or state.cancelled):
                    if (
                        data["transfer_id"] in registered
                        or time.monotonic() - queued_at < PREFILL_LOOKUP_TIMEOUT
                    ):
                        pending.append((data, queued_at))
                    else:
                        # Only an orphan with no logical P request expires.
                        # Retire it before D can free the advertised allocation.
                        self._retire_chunked_transfer(data["transfer_id"])
                        failures.append(data)
                    continue
                try:
                    acquired = self._acquire_chunked_reader(state, data)
                except (RuntimeError, ValueError):
                    failures.append(data)
                else:
                    if acquired:
                        submissions.append((data, state))
            self._pending_chunked_requests = pending
        for data in failures:
            # None of these started a write, so D need not hold its pages.
            self._send_executor.submit(
                self._notify_transfer_result, data, success=False, started_writes=False
            )
        for data, state in submissions:
            self._send_executor.submit(self._execute_chunked_transfer, data, state)

    def _execute_chunked_transfer(
        self, request_data: dict, state: ChunkedPrefill
    ) -> None:
        """Send an already-claimed source; only the dispatcher admits readers."""
        self._send_transfer.posted = False
        try:
            # The admission deadline covers waiting for P capacity. Start the
            # write window only once a send worker actually starts this reader.
            request_data["_deadline"] = time.monotonic() + PD_TRANSFER_DEADLINE_S
            if request_data.get("write_ack"):
                self._ack_write_request(request_data)
            req_id = request_data["request_id"]
            if request_data.get("prompt_digest") != state.prompt_digest:
                raise ValueError("P/D prompt token IDs differ")
            src_blocks_per_dst_block = max(
                1, request_data.get("src_block_skip_factor", 1)
            )
            # Absolute offset in P's full block table; D's cached prefix needs
            # no transfer. D has already removed that prefix from dst_block_ids.
            src_block_offset = (
                request_data.get("num_computed_blocks", 0) * src_blocks_per_dst_block
            )
            dst_block_ids = request_data["dst_block_ids"]
            num_remaining_src_blocks = len(state.block_ids) - src_block_offset
            num_expected_dst_blocks = (
                num_remaining_src_blocks + src_blocks_per_dst_block - 1
            ) // src_blocks_per_dst_block
            if (
                src_block_offset < 0
                or src_block_offset > len(state.block_ids)
                or len(dst_block_ids) != num_expected_dst_blocks
            ):
                raise ValueError("chunked source/destination block count mismatch")
            has_slots = request_data.get("has_slot_regions", False)
            if has_slots and request_data.get("consumer_dcp_size", 1) > 1:
                raise ValueError("slot transfer does not support a DCP consumer")
            target = (
                f"{request_data['consumer_host']}:{request_data['consumer_rpc_port']}"
            )
            engine = self.transfer_engine
            if self._rail_pool is not None:
                engine = self._rail_pool.get(request_data.get("consumer_ib_device"))
            prefill_data = {
                "slot_index": state.slot_index,
                "swa_block_ids": state.swa_block_ids,
            }
            # Relative offset in D's remaining (prefix-trimmed) block table.
            dst_block_offset = 0
            while src_block_offset < len(state.block_ids):
                chunk_src_block_ids, event, src_block_end = state.wait_chunk(
                    src_block_offset=src_block_offset,
                    src_blocks_per_dst_block=src_blocks_per_dst_block,
                )
                # Synchronize in this send thread, never the scheduling thread.
                # This also protects plain RDMA reads, not only index staging.
                event.synchronize()
                num_chunk_dst_blocks = (
                    src_block_end - src_block_offset + src_blocks_per_dst_block - 1
                ) // src_blocks_per_dst_block
                chunk_dst_block_ids = dst_block_ids[
                    dst_block_offset : dst_block_offset + num_chunk_dst_blocks
                ]
                request_data["_transfer_dst_offset"] = dst_block_offset
                if has_slots:
                    ok = self._execute_block_slot_transfer(
                        request_data,
                        target,
                        chunk_src_block_ids,
                        chunk_dst_block_ids,
                        prefill_data,
                        req_id,
                        kv_cache_ready_event=event,
                        engine=engine,
                        blocks_only=True,
                    )
                else:
                    ok = self._execute_block_transfer(
                        request_data,
                        target,
                        chunk_src_block_ids,
                        chunk_dst_block_ids,
                        req_id,
                        event,
                        engine=engine,
                    )
                if not ok:
                    raise RuntimeError("chunk RDMA write failed")
                src_block_offset = src_block_end
                dst_block_offset += num_chunk_dst_blocks
            handoff = state.wait_handoff()
            if has_slots:
                prefill_data = {
                    "slot_index": state.slot_index,
                    "swa_block_ids": state.swa_block_ids,
                }
                # Mutable recurrent/SWA state is sent exactly once, after the
                # final forward and sampling, including all local PP layers.
                if not self._execute_block_slot_transfer(
                    request_data,
                    target,
                    [],
                    [],
                    prefill_data,
                    req_id,
                    engine=engine,
                ):
                    raise RuntimeError("final state RDMA write failed")
            request_data["prefill_handoff"] = handoff
            self._notify_transfer_result(request_data, success=True)
        except Exception:
            logger.exception(
                "Chunked KV transfer failed for %s", request_data.get("transfer_id")
            )
            self._notify_transfer_result(request_data, success=False)
        finally:
            self._send_transfer.posted = True
            state.release()

    def _consumer_region_map(
        self,
        num_local_regions: int,
        num_consumer_regions: int,
        consumer_num_layers: int | None = None,
        explicit_indices: list[int] | None = None,
    ) -> list[int]:
        """Map this stage's local RDMA regions onto the consumer's region list.

        Group-major layout: region ``i`` maps to
        ``(i // L) * stride + start_layer + (i % L)``.
        Identity for pp_size == 1. Raises on layout mismatch.
        """
        if explicit_indices is not None:
            if len(explicit_indices) != num_local_regions:
                raise ValueError(
                    "Explicit consumer region map length does not match local "
                    f"regions: {len(explicit_indices)} != {num_local_regions}"
                )
            return explicit_indices
        if (
            consumer_num_layers is not None
            and self.pp_size > 1
            and num_local_regions
            and self._num_local_layers
            and num_local_regions % self._num_local_layers == 0
        ):
            groups = num_local_regions // self._num_local_layers
            if consumer_num_layers * groups != num_consumer_regions:
                raise RuntimeError(
                    f"Region group mismatch: this stage has {groups} group(s) of "
                    f"{self._num_local_layers} layers, but the consumer reports "
                    f"{num_consumer_regions} regions over {consumer_num_layers} "
                    "layers per group. Producer and consumer must register the "
                    "same region groups."
                )
        cmap = consumer_region_indices(
            num_local_regions,
            self._num_local_layers,
            self._start_layer,
            num_consumer_regions,
            self.pp_size,
        )
        if cmap is None:
            raise RuntimeError(
                f"Cannot layer-map transfer: {num_local_regions} local regions / "
                f"{self._num_local_layers} local layers (start_layer="
                f"{self._start_layer}) do not map onto {num_consumer_regions} "
                "consumer regions as uniform group-major. Producer and consumer "
                "must register the same region groups — check that both sides "
                "agree on speculative decode (a draft KV layer widens every group)."
            )
        return cmap

    def _block_plan(
        self, request_data: dict, num_consumer_regions: int, req_id: str
    ) -> _UnitPlan:
        """Where each PAGE region lands and how, checked before any write."""
        if self._block_unit_specs is None:
            cmap = self._consumer_region_map(
                len(self._per_block_bytes_list),
                num_consumer_regions,
                request_data.get("consumer_num_layers"),
                self._block_region_consumer_indices,
            )
            roles = request_data.get("consumer_region_roles")
            bpb = request_data.get("consumer_block_bpb")
            per_head = [
                role
                for role, runs in zip(
                    self._block_region_roles, self._block_head_major_runs
                )
                if runs is not None
            ]
            consumer_tp = per_head and int(
                request_data.get("consumer_tp_size", self.tp_size)
            )
            if per_head and consumer_tp != self.tp_size:
                # By position, consumer rank c would get producer rank c % P's
                # heads (an MHA draft beside an MLA target).
                raise RuntimeError(
                    f"req {req_id}: {per_head[0]} and {len(per_head) - 1} more "
                    "regions are split by KV head, which only a layout naming "
                    f"every unit can cut from TP {self.tp_size} to {consumer_tp}"
                )
            if any(not 0 <= c < num_consumer_regions for c in cmap) or any(
                v is not None and len(v) != num_consumer_regions for v in (roles, bpb)
            ):
                raise RuntimeError(
                    f"Region map out of range for req {req_id}: {len(cmap)} "
                    f"local regions onto {num_consumer_regions} consumer regions "
                    f"({'no' if roles is None else len(roles)} roles, "
                    f"{'no' if bpb is None else len(bpb)} byte widths)"
                )
            for i, c in enumerate(cmap):
                role = self._block_region_roles[i]
                if roles is not None and roles[c] != role:
                    raise RuntimeError(
                        f"Region role mismatch for req {req_id}: local region "
                        f"{i} is {role!r}, but consumer region {c} is {roles[c]!r}"
                    )
                if bpb is not None and bpb[c] != self._per_block_bytes_list[i]:
                    raise RuntimeError(
                        f"Region byte-size mismatch for req {req_id}: producer "
                        f"region {i} has {self._per_block_bytes_list[i]}, "
                        f"consumer region {c} has {bpb[c]}"
                    )
            return _UnitPlan(cmap, None)
        layout = request_data.get("consumer_unit_layout")
        if layout is None:
            raise RuntimeError(f"req {req_id}: the consumer names no PAGE units")
        key = (
            layout,
            int(request_data.get("consumer_tp_size", self.tp_size)),
            int(request_data.get("consumer_tp_rank", 0)),
            max(1, request_data.get("consumer_dcp_size", 1)),
        )
        plan = self._unit_plans.get(key)
        if plan is None:
            try:
                plan = self._unit_plan(msgpack.loads(layout), *key[1:])
            except ValueError as e:
                raise RuntimeError(f"req {req_id}: {e}") from e
            if len(self._unit_plans) >= 256:
                self._unit_plans.clear()
            self._unit_plans[key] = plan
        if plan.num_consumer_regions != num_consumer_regions:
            raise RuntimeError(
                f"req {req_id}: the consumer names {plan.num_consumer_regions} "
                f"units for {num_consumer_regions} regions"
            )
        return plan

    def _unit_plan(self, layout: list, tp: int, rank: int, dcp: int) -> _UnitPlan:
        """Pair our units with consumer rank `rank` of `tp` by spec, and cut
        heads where that rank holds fewer than we do."""
        specs = [PageUnitSpec(*unit[:5]) for unit in layout]
        # msgpack hands back lists; head runs compare as `(heads, widths)` tuples.
        runs = [None if u[5] is None else (u[5][0], tuple(u[5][1])) for u in layout]
        widths = [unit[6] for unit in layout]
        end = None
        if self.pp_rank < self.pp_size - 1:
            end = get_pp_indices(self.num_hidden_layers, self.pp_rank, self.pp_size)[1]
        cmap = pair_units(self._block_unit_specs, specs, self._start_layer, end)
        ours = list(zip(self._block_head_major_runs, self._per_block_bytes_list))
        if tp == self.tp_size:
            for i, c in enumerate(cmap):
                if ours[i] != (runs[c], widths[c]):
                    raise ValueError(
                        f"{specs[c]}: {ours[i]} (runs, bytes) here, "
                        f"{(runs[c], widths[c])} on consumer rank {rank}"
                    )
            return _UnitPlan(cmap, None, len(specs))
        if self.tp_size != 1 or self.dcp_size != 1 or dcp != 1:
            raise ValueError(
                "Cutting KV heads between TP sizes needs a TP1 producer and no "
                f"DCP; got producer TP {self.tp_size} DCP {self.dcp_size}, "
                f"consumer TP {tp} DCP {dcp}"
            )
        cuts = []
        for i, c in enumerate(cmap):
            rows = consumer_head_slices(
                ours[i][1], widths[c], ours[i][0], runs[c], rank, tp, str(specs[c])
            )
            gather = GatherLayout.from_slices(ours[i][1], widths[c], rows)
            cuts.append((widths[c], rows, gather))
        return _UnitPlan(cmap, cuts, len(specs))

    def _consumer_dcp_plan(
        self, request_data: dict, src_block_ids: list[int], dst_block_ids: list[int]
    ) -> DCPShardPlan:
        """The token plan an unsharded producer pushes to a DCP consumer."""
        return build_dcp_shard_plan(
            src_block_ids,
            block_size=self.block_size,
            dcp_size=request_data["consumer_dcp_size"],
            dcp_rank=request_data["consumer_dcp_rank"],
            interleave_size=request_data.get("consumer_dcp_interleave", 1),
            dst_pages=len(dst_block_ids),
        )

    def _dcp_token_unit(self, region_idx: int, bpb: int) -> int:
        """Bytes per token of a PAGE region a DCP token relayout may address."""
        role = self._block_region_roles[region_idx]
        if role != MLA_KV_ROLE:
            raise RuntimeError(
                f"DCP token relayout refuses region {region_idx} with "
                f"semantic_role={role!r}; declare {MLA_KV_ROLE} for "
                "token-contiguous MLA pages or "
                f"{INDEX_CACHE_ROLE} for staged index pages"
            )
        # The destination page is wider only in whole tokens and the plan
        # already counts in its token space, so both ends scale by the
        # source's per-token width.
        if bpb % self.block_size:
            raise RuntimeError(
                f"Region {region_idx} stores {bpb} bytes per block, which "
                f"block_size {self.block_size} does not divide. Addressing "
                "a single token needs its bytes contiguous, which holds for "
                "the MLA layout the token-unit relayout is built on."
            )
        return bpb // self.block_size

    def _dcp_token_descriptors(
        self,
        region_idx: int,
        src_base: int,
        dst_base: int,
        bpb: int,
        token_runs: tuple[np.ndarray, np.ndarray, np.ndarray],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """One PAGE region's share of a DCP token relayout, as RDMA descriptors."""
        unit = self._dcp_token_unit(region_idx, bpb)
        run_src, run_dst, run_len = token_runs
        return src_base + run_src * unit, dst_base + run_dst * unit, run_len * unit

    def _execute_block_transfer(
        self,
        request_data: dict,
        target: str,
        src_block_ids: list[int],
        dst_block_ids: list[int],
        req_id: str,
        kv_cache_ready_event: torch.cuda.Event | None = None,
        *,
        engine=None,
    ) -> bool:
        """Block-only RDMA transfer (MHA, MLA, and other block-indexed backends)."""
        consumer_base_addrs = request_data["consumer_base_addrs"]
        deadline = request_data.get("_deadline")

        batch = _RdmaBatch(
            lambda srcs, dsts, lens: self._rdma_write(
                target,
                srcs,
                dsts,
                lens,
                req_id,
                "block",
                engine=engine,
                deadline=deadline,
            ),
            self._MAX_RDMA_ENTRIES_PER_BATCH,
        )
        num_regions = len(self.kv_caches_base_addr)
        plan = self._block_plan(request_data, len(consumer_base_addrs), req_id)
        cmap = plan.cmap
        # Under DCP the consumer rank owns only part of each block, so
        # whole-block descriptors no longer line up and the push becomes the
        # per-region relayout described at the top of this file. Token addressing
        # is used only for regions that explicitly declare contiguous rows.
        dcp_size = max(1, request_data.get("consumer_dcp_size", 1))
        interleave = request_data.get("consumer_dcp_interleave", 1)
        sharded_plan = None
        sharded_runs = None
        stages_sharded_index = False
        stages_token_units = False
        if self.dcp_size > 1:
            if dcp_size != self.dcp_size:
                raise RuntimeError(
                    "Asymmetric DCP P/D is unsupported: producer "
                    f"dcp={self.dcp_size}, consumer dcp={dcp_size}"
                )
        elif dcp_size > 1:
            sharded_plan = self._consumer_dcp_plan(
                request_data, src_block_ids, dst_block_ids
            )
            sharded_runs = sharded_plan.token_runs(dst_block_ids)
            # Without the ready event the gather could read KV still being
            # written, so such a request keeps the per-token path.
            stages_token_units = (
                self._kv_staging is not None and kv_cache_ready_event is not None
            )
            stages_sharded_index = (
                interleave < self.block_size
                and INDEX_CACHE_ROLE in self._block_region_roles
            )
            if stages_sharded_index and (
                interleave != 1
                or self.block_size % 16
                or self._prepare_sharded_index is None
                or self._gather_sharded_index is None
                or self._index_staging_chunk_pages <= 0
            ):
                raise RuntimeError(
                    "Sharded preshuffled DSA index transfer requires "
                    "interleave=1, a block size divisible by 16, and producer "
                    "index staging; got "
                    f"{interleave=}, block_size={self.block_size}, "
                    f"has_staging={self._gather_sharded_index is not None and self._prepare_sharded_index is not None}."
                )

        staged_regions: list[tuple[int, int, int]] = []
        staged_token_regions: list[int] = []
        # `plan` already holds the validated head cuts; stage them as whole
        # destination PAGEs, or write them with the descriptors below.
        if (
            plan.cuts is not None
            and self._kv_staging is not None
            and kv_cache_ready_event is not None
        ):
            return self._execute_staged_transfer(
                request_data,
                target,
                self._make_page_plan(request_data, plan, src_block_ids, dst_block_ids),
                req_id,
                kv_cache_ready_event,
                engine=engine,
            )
        source_blocks = np.asarray(src_block_ids, dtype=np.int64)
        destination_blocks = np.asarray(dst_block_ids, dtype=np.int64)
        block_runs: dict = {}
        for region_idx in range(num_regions):
            src_base = self.kv_caches_base_addr[region_idx]
            dst_base = consumer_base_addrs[cmap[region_idx]]
            bpb = self._per_block_bytes_list[region_idx]
            role = self._block_region_roles[region_idx]
            if plan.cuts is not None:
                # Write this consumer's heads of every head-major run.
                dst_bpb, cuts, _ = plan.cuts[region_idx]
                src = source_blocks[:, None] * bpb + cuts[:, 0]
                dst = destination_blocks[:, None] * dst_bpb + cuts[:, 1]
                if not batch.add(
                    (src_base + src).ravel(),
                    (dst_base + dst).ravel(),
                    np.broadcast_to(cuts[:, 2], src.shape).ravel(),
                ):
                    logger.error("[PRODUCER] block transfer failed for req %s", req_id)
                    return False
                continue
            if stages_sharded_index and role == INDEX_CACHE_ROLE:
                staged_regions.append((region_idx, dst_base, bpb))
                continue
            if sharded_runs is None:
                run_src, run_dst, run_blocks = self._block_runs(
                    source_blocks, destination_blocks, bpb, block_runs
                )
                if not batch.add(
                    src_base + run_src * bpb,
                    dst_base + run_dst * bpb,
                    run_blocks * bpb,
                ):
                    logger.error("[PRODUCER] block transfer failed for req %s", req_id)
                    return False
                continue
            if stages_token_units and region_idx in self._kv_source_views:
                # Validate only: _make_staging_plan addresses its tokens.
                self._dcp_token_unit(region_idx, bpb)
                staged_token_regions.append(region_idx)
                continue
            if not batch.add(
                *self._dcp_token_descriptors(
                    region_idx, src_base, dst_base, bpb, sharded_runs
                )
            ):
                logger.error("[PRODUCER] block transfer failed for req %s", req_id)
                return False

        if not batch.flush():
            logger.error("[PRODUCER] block transfer failed for req %s", req_id)
            return False
        if batch.count:
            logger.debug(
                "[PRODUCER] block RDMA write: req=%s, regions=%d, "
                "source_blocks=%d, descriptors=%d, total_bytes=%d",
                req_id,
                num_regions - len(staged_regions) - len(staged_token_regions),
                len(src_block_ids),
                batch.count,
                batch.nbytes,
            )
        if staged_token_regions:
            plan = self._make_staging_plan(
                request_data,
                src_block_ids,
                dst_block_ids,
                cmap,
                staged_token_regions,
                token_ownership=sharded_plan,
            )
            if not self._execute_staged_transfer(
                request_data,
                target,
                plan,
                req_id,
                kv_cache_ready_event,
                engine=engine,
            ):
                return False
        if staged_regions:
            if kv_cache_ready_event is None:
                raise RuntimeError(
                    "Missing prefill KV-cache ready event for staged DSA index transfer"
                )
            # Wait only for this request's prefill writes; unrelated GPU work
            # can continue on other streams while the staging stream is blocked.
            stream = self._send_worker_stream()
            stream.wait_event(kv_cache_ready_event)
            for dst_start in range(
                0, len(dst_block_ids), self._index_staging_chunk_pages
            ):
                dst_chunk = dst_block_ids[
                    dst_start : dst_start + self._index_staging_chunk_pages
                ]
                chunk_plan = sharded_plan.slice_pages(
                    dst_start, dst_start + len(dst_chunk)
                )
                # On the gathers' stream: the uploads wait for this request's ready
                # event, not the forward, and the gathers run after the index kernels.
                with torch.cuda.stream(stream):
                    gather_indices = self._prepare_sharded_index(chunk_plan)

                for region_idx, dst_base, bpb in staged_regions:
                    if not self._execute_staged_index_layer_chunk(
                        target,
                        region_idx,
                        dst_base,
                        bpb,
                        dst_chunk,
                        req_id,
                        gather_indices,
                        engine=engine,
                        deadline=deadline,
                    ):
                        return False
        return True

    def _make_page_plan(
        self,
        request: dict,
        plan: _UnitPlan,
        src_pages: list[int],
        dst_pages: list[int],
    ) -> TransferPlan:
        """`plan`'s head cuts as one staged write of whole destination PAGEs."""
        bases = request["consumer_base_addrs"]
        return self._check_staging_sources(
            page_transfer_plan(
                [
                    PlannedRegion(region, consumer, bases[consumer], gather)
                    for region, (consumer, (_, _, gather)) in enumerate(
                        zip(plan.cmap, plan.cuts)
                    )
                ],
                src_pages,
                dst_pages,
            )
        )

    def _make_staging_plan(
        self,
        request: dict,
        src_pages: list[int],
        dst_pages: list[int],
        cmap: list[int],
        regions: list[int],
        *,
        token_ownership: DCPShardPlan | None = None,
    ) -> TransferPlan:
        """Resolve rank ownership before byte addressing; no attention-family dispatch."""
        widths = request.get("consumer_block_bpb")
        layouts = []
        for region in regions:
            consumer = cmap[region]
            width = self._per_block_bytes_list[region]
            layouts.append(
                RegionLayout(
                    region,
                    consumer,
                    request["consumer_base_addrs"][consumer],
                    width,
                    widths[consumer] if widths is not None else width,
                )
            )
        plan = build_transfer_plan(
            TransferTopology(
                target_dcp=request.get("consumer_dcp_size", 1),
                target_dcp_rank=request.get("consumer_dcp_rank", 0),
                interleave=request.get("consumer_dcp_interleave", 1),
            ),
            layouts,
            src_pages,
            dst_pages,
            self.block_size,
            token_ownership=token_ownership,
        )
        return self._check_staging_sources(plan)

    def _check_staging_sources(self, plan: TransferPlan) -> TransferPlan:
        """`plan`, once every source unit it gathers is inside its staged view."""
        last_source_unit = int(plan.source_units.max(initial=-1))
        for region in plan.regions:
            view = self._kv_source_views[region.source_region]
            if last_source_unit >= view.numel() // region.gather.source_bytes:
                raise ValueError("KV staging source unit out of bounds")
        return plan

    def _execute_staged_transfer(
        self,
        request: dict,
        target: str,
        plan: TransferPlan,
        req_id: ReqId,
        ready_event: torch.cuda.Event,
        *,
        engine=None,
    ) -> bool:
        """One gather/slot/RDMA/READY lifecycle for any supported transfer plan."""
        landing = request.get("mla_landing")  # Legacy wire key, shared by layouts.
        slot_bytes = self._kv_staging.shape[1]
        if landing is not None:
            if landing.get("layout", TOKEN_UNITS) != plan.wire_layout:
                raise ValueError("KV landing wire layout mismatch")
            slot_bytes = min(slot_bytes, int(landing["slot_bytes"]))
        slots = plan.pack(slot_bytes)
        stream = self._send_worker_stream()
        stream.wait_event(ready_event)
        device = self._kv_staging.device
        host = torch.from_numpy(plan.source_units)
        if device.type == "cuda":
            host = host.pin_memory()
        try:
            # Keep both host and device indices alive until all queued gathers
            # finish, including upload and notification setup failures.
            with torch.cuda.stream(stream):
                index = host.to(device, non_blocking=True)
            land = landing is not None and len(slots) >= LANDING_MIN_SLOTS
            if land:
                epoch = int(landing["epoch"])
                notify = make_zmq_path(
                    "tcp", request["notify_host"], request["notify_port"]
                )
            for items in slots:
                credit = None
                if land:
                    credit = self._landing_credits.acquire(
                        target, epoch, LANDING_CREDIT_WAIT_S
                    )
                    if credit is None:
                        land = False
                label = "landed-kv" if credit is not None else "staged-kv"
                written = None
                try:
                    destination = (
                        (int(landing["base"]) + credit * int(landing["slot_bytes"]))
                        if credit is not None
                        else None
                    )
                    written = self._write_staging_slot(
                        stream,
                        plan,
                        index,
                        items,
                        destination,
                        target,
                        req_id,
                        label,
                        engine=engine,
                        deadline=request.get("_deadline"),
                    )
                    if written and credit is not None:
                        manifest = request.setdefault("_landed_slots", [])
                        seq = len(manifest)
                        manifest.append(credit)  # Must precede any failing READY send.
                        self._send_on_socket(
                            notify,
                            [
                                MSG_LANDING_READY,
                                msgpack.dumps(
                                    {
                                        "request_id": req_id,
                                        "write_nonce": request.get("write_nonce", 0),
                                        "pp_rank": self.pp_rank,
                                        "seq": seq,
                                        "slot": credit,
                                        "items": plan.ready_items(
                                            items,
                                            request.get("_transfer_dst_offset", 0),
                                        ),
                                    }
                                ),
                            ],
                        )
                finally:
                    # Never announced, so the consumer will not return it.
                    if credit is not None and written is None:
                        # Nothing was sent to it: it can be used again.
                        self._landing_credits.release(target, epoch, [credit])
                    elif credit is not None and not written:
                        # The failed write may still land in it.
                        self._landing_credits.quarantine(target, epoch, credit)
                if not written:
                    logger.error(
                        "[PRODUCER] %s transfer failed for req %s", label, req_id
                    )
                    return False
        finally:
            stream.synchronize()
        return True

    def _write_staging_slot(
        self,
        stream: torch.cuda.Stream,
        plan: TransferPlan,
        index: torch.Tensor,
        items: list[tuple[int, int, int, int]],
        destination: int | None,
        target: str,
        req_id: ReqId,
        label: str,
        *,
        engine=None,
        deadline: float | None = None,
    ) -> bool | None:
        """Gather ``items`` into a free staging slot, then RDMA the slot.

        ``destination`` is a landing slot address; None writes the units
        straight to their destination pages. The slot goes back to the pool
        once the write returned.

        Returns True once the write completed, False if it failed (it may
        still land: Mooncake does not cancel work it gave up on), and None if
        the transfer deadline had passed, so nothing was sent.
        """
        if self._passed_deadline(deadline, label, req_id):
            return None
        pool_idx = self._kv_staging_slots.acquire()
        try:
            if self._passed_deadline(deadline, label, req_id):
                return None
            staging = self._kv_staging[pool_idx]
            used = 0
            try:
                with torch.cuda.stream(stream):
                    for pos, start, stop, offset in items:
                        region = plan.regions[pos]
                        end = offset + (stop - start) * region.gather.unit_bytes
                        gather_units(
                            self._kv_source_views[region.source_region],
                            index[start:stop],
                            staging[offset:end],
                            region.gather,
                        )
                        used = max(used, end)
            finally:
                stream.synchronize()
            if destination is None:
                srcs, dsts, sizes = plan.direct_descriptors(
                    items, staging.data_ptr(), self._rdma_chunk_units
                )
            else:
                srcs, dsts, sizes = [staging.data_ptr()], [destination], [used]
            return self._rdma_write(
                target,
                srcs,
                dsts,
                sizes,
                req_id,
                label,
                engine=engine,
                deadline=deadline,
            )
        finally:
            self._kv_staging_slots.release(pool_idx)

    @staticmethod
    def _passed_deadline(deadline: float | None, label: str, req_id: ReqId) -> bool:
        if deadline is None or time.monotonic() <= deadline:
            return False
        logger.error(
            "[PRODUCER] %s write for req %s passed its %.0fs transfer "
            "deadline; failing it",
            label,
            req_id,
            PD_TRANSFER_DEADLINE_S,
        )
        return True

    def _execute_staged_index_layer_chunk(
        self,
        target: str,
        region_idx: int,
        dst_base: int,
        bytes_per_page: int,
        dst_block_ids: list[int],
        req_id: str,
        gather_indices,
        *,
        engine=None,
        deadline: float | None = None,
    ) -> bool:
        """GPU-repack one index layer/chunk, then RDMA its local pages."""

        pool_idx = self._index_staging_slots.acquire()
        try:
            stream = self._send_worker_stream()
            try:
                with torch.cuda.stream(stream):
                    staging_base, staged_pages = self._gather_sharded_index(
                        region_idx,
                        gather_indices,
                        pool_idx,
                    )
            finally:
                # As in _write_staging_slot: the slot goes back to the pool below,
                # so even a gather that raised must have finished writing it.
                stream.synchronize()
            if staged_pages != len(dst_block_ids):
                raise RuntimeError(
                    f"Index staging produced {staged_pages} pages for "
                    f"{len(dst_block_ids)} destinations"
                )

            src_page = np.arange(staged_pages, dtype=np.int64)
            dst_page = np.asarray(dst_block_ids, dtype=np.int64)
            length = np.full(staged_pages, bytes_per_page, dtype=np.int64)
            # Like the MLA path, never merge across a destination MR chunk.
            src_addrs, dst_addrs, sizes = coalesce_contiguous(
                staging_base + src_page * bytes_per_page,
                dst_base + dst_page * bytes_per_page,
                length,
                dst_page % self._rdma_chunk_units(bytes_per_page) == 0,
            )
            if logger.isEnabledFor(logging.DEBUG):
                logger.debug(
                    "[PRODUCER] staged index RDMA write: req=%s, region=%d, "
                    "pages=%d, descriptors=%d, total_bytes=%d",
                    req_id,
                    region_idx,
                    staged_pages,
                    len(src_addrs),
                    sum(sizes),
                )
            if not self._rdma_write(
                target,
                src_addrs.tolist(),
                dst_addrs.tolist(),
                sizes.tolist(),
                req_id,
                "staged-index",
                engine=engine,
                deadline=deadline,
            ):
                logger.error(
                    "[PRODUCER] staged index transfer failed for req %s region %d",
                    req_id,
                    region_idx,
                )
                return False
            return True
        finally:
            self._index_staging_slots.release(pool_idx)

    def _execute_block_slot_transfer(
        self,
        request_data: dict,
        target: str,
        src_block_ids: list[int],
        dst_block_ids: list[int],
        prefill_data: dict,
        req_id: str,
        *,
        kv_cache_ready_event: torch.cuda.Event | None = None,
        engine=None,
        blocks_only: bool = False,
    ) -> bool:
        """Two-phase RDMA for backends with per-request state: block regions first, then slot regions."""
        consumer_is_fp4 = "consumer_block_base_addrs_fp4" in request_data
        addr_key = (
            "consumer_block_base_addrs_fp4"
            if consumer_is_fp4
            else "consumer_block_base_addrs"
        )
        consumer_block_addrs = request_data[addr_key]
        consumer_block_bpb = request_data["consumer_block_bpb"]
        consumer_slot_addrs = request_data["consumer_slot_base_addrs"]
        consumer_slot_bps = request_data["consumer_slot_bps"]
        dst_slot = request_data["dst_slot_index"]
        src_slot = prefill_data["slot_index"]
        # SWA ring, keyed by state slot.
        consumer_swa_regions = [
            KVTransferRegion(**r)
            for r in request_data.get("consumer_swa_block_regions", [])
        ]
        dst_swa_block_ids = request_data.get("dst_swa_block_ids", [])
        src_swa_block_ids = prefill_data.get("swa_block_ids", [])

        # A slot is a raw state image whose width follows the model and spec
        # config (DeepSeek-V4.1's widens with DSpark): writing it into a
        # differently sized slot overruns or misplaces fields. Checked before
        # any page moves; the consumer also checks once on first contact
        # (`_verify_producer`).
        slot_cmap = self._consumer_region_map(
            len(self._slot_regions),
            len(consumer_slot_addrs),
            None,
            self._slot_region_consumer_indices,
        )
        if any(not 0 <= cidx < len(consumer_slot_addrs) for cidx in slot_cmap):
            raise RuntimeError(
                f"Slot region map out of range for req {req_id}: {slot_cmap} "
                f"onto {len(consumer_slot_addrs)} consumer regions"
            )
        # A consumer at k times this TP holds the q-th k-th of every head
        # shard this rank holds, which is only this rank's when q's group is.
        # A backend that publishes no segments keeps whole-unit writes.
        consumer_tp_size = request_data.get("consumer_tp_size")
        tp_segments = self._slot_region_tp_segments
        tp_replicated = self._slot_region_tp_replicated
        # Any other consumer TP would floor to whole-unit writes and fail
        # below as a model or spec mismatch.
        if (
            tp_segments is not None
            and consumer_tp_size is not None
            and consumer_tp_size % self.tp_size
        ):
            raise RuntimeError(
                f"Decode TP {consumer_tp_size} is not a multiple of prefill TP "
                f"{self.tp_size} for req {req_id}: only then does each decode "
                "rank hold part of exactly one prefill rank's TP-sharded slot "
                "state"
            )
        tp_ratio = (
            1 if consumer_tp_size is None else max(1, consumer_tp_size // self.tp_size)
        )
        split = tp_ratio > 1 and tp_segments is not None
        tp_part = 0
        if split:
            consumer_tp_rank = int(request_data["consumer_tp_rank"])
            if consumer_tp_rank // tp_ratio != self.tp_rank:
                raise RuntimeError(
                    f"Consumer TP rank {consumer_tp_rank} of {consumer_tp_size} "
                    f"holds no part of producer TP rank {self.tp_rank} of "
                    f"{self.tp_size}'s sharded slot state (req {req_id})"
                )
            tp_part = consumer_tp_rank % tp_ratio
        # A split slot is a k-th of this one, cut along its segments; a
        # replicated region moves whole.
        for region_idx, (_, bps) in enumerate(self._slot_regions):
            cidx = slot_cmap[region_idx]
            dst_bps = consumer_slot_bps[cidx]
            if not split and dst_bps != bps:
                raise RuntimeError(
                    f"State slot size mismatch for req {req_id}: producer "
                    f"region {region_idx} has {bps} B, consumer region {cidx} "
                    f"has {dst_bps} B; prefill and decode must run the same "
                    "model and spec config"
                )
            if not split:
                continue
            if tp_replicated and tp_replicated[region_idx]:
                if dst_bps != bps:
                    raise RuntimeError(
                        f"Slot region {region_idx} is TP-replicated, but its "
                        f"consumer unit differs for req {req_id}: {bps} B "
                        f"here, {dst_bps} B there"
                    )
                continue
            segments = tp_segments[region_idx]
            if (
                segments is None
                or any(seg % tp_ratio for seg in segments)
                or dst_bps * tp_ratio != bps
            ):
                raise RuntimeError(
                    f"Slot region {region_idx} cannot split {tp_ratio} ways "
                    f"for req {req_id}: segments={segments}, producer unit "
                    f"{bps} B, consumer unit {dst_bps} B"
                )

        # ---- Phase 1: Block transfer ----
        # The plan comes from this stage's region order but the bytes land at
        # block_cmap[region_idx], and equal region counts do not make the two
        # orders match. `_block_plan` validates role and width (or the unit
        # spec) so an incompatible layout fails before any RDMA write instead of
        # silently corrupting KV: FP4 splits the indexer into separate
        # packed-data and e8m0 scale regions, so a mismapped plan is otherwise
        # invisible.
        consumer_roles = request_data.get("consumer_region_roles")
        n_consumer = len(consumer_block_addrs)
        if consumer_is_fp4 != self._fp4_index_layout:
            raise RuntimeError(
                f"Index cache dtype mismatch for req {req_id}: producer "
                f"fp4={self._fp4_index_layout}, consumer fp4={consumer_is_fp4}"
            )
        plan = self._block_plan(request_data, n_consumer, req_id)
        block_cmap = plan.cmap
        if (
            self._fp4_index_layout
            and self.pp_size == 1
            and sorted(block_cmap) != list(range(n_consumer))
        ):
            # Bounds only prove each producer region lands somewhere valid,
            # not that the map is a permutation. A consumer with an extra
            # trailing data/scale pair keeps a stale PAGE, and a duplicated
            # destination silently overwrites one region with another -- which
            # the role check cannot catch, because semantic_role is optional
            # and two None-role regions of equal width compare equal. Under
            # pp_size > 1 the map is legitimately partial and
            # _consumer_region_map's group check enforces total coverage.
            raise RuntimeError(
                f"Region map is not one-to-one for req {req_id}: "
                f"{sorted(block_cmap)} over {n_consumer} consumer regions; "
                "an FP4 layout must map each region exactly once"
            )
        if self._fp4_index_layout and consumer_roles is None:
            # Both ends of a PD pair run the same source tree, so this is a
            # deployment error rather than a version to negotiate with: a peer
            # that predates the two-region indexer layout advertises no roles,
            # and there is nothing to map its single FP8 region onto. The
            # reverse pairing -- an older producer receiving FP4 requests -- is
            # fenced on the consumer side by the FP4-only base-address key,
            # which such a producer cannot look up.
            raise RuntimeError(
                f"FP4 index layout requires the consumer to advertise region "
                f"roles, but req {req_id} carries none; the peer predates the "
                "two-region indexer layout"
            )
        if plan.cuts is not None and src_block_ids:
            # PAGEs cut by head take the block-only path, staged where it can,
            # once the checks above passed; the slots below split by TP segment.
            # In place, not a copy: a landed transfer's `_landed_slots` must
            # reach this request's write-done.
            request_data["consumer_base_addrs"] = consumer_block_addrs
            if not self._execute_block_transfer(
                request_data,
                target,
                src_block_ids,
                dst_block_ids,
                req_id,
                kv_cache_ready_event,
                engine=engine,
            ):
                return False
            if blocks_only:
                return True
        # A DCP consumer owns only part of each block, so an unsharded
        # producer pushes its token runs instead of whole blocks, exactly as
        # the block-only path does.
        consumer_dcp_size = max(1, request_data.get("consumer_dcp_size", 1))
        sharded_runs = None
        if consumer_dcp_size > 1 and self.dcp_size == 1:
            sharded_runs = self._consumer_dcp_plan(
                request_data, src_block_ids, dst_block_ids
            ).token_runs(dst_block_ids)
        deadline = request_data.get("_deadline")
        batch = _RdmaBatch(
            lambda srcs, dsts, lens: self._rdma_write(
                target,
                srcs,
                dsts,
                lens,
                req_id,
                "block",
                engine=engine,
                deadline=deadline,
            ),
            self._MAX_RDMA_ENTRIES_PER_BATCH,
        )
        src_ids = np.asarray(src_block_ids, dtype=np.int64)
        dst_ids = np.asarray(dst_block_ids, dtype=np.int64)
        block_runs: dict = {}
        # Whole PAGEs, unless they were cut by head above.
        regions = self._block_regions if plan.cuts is None else ()
        for region_idx, (src_base, bpb) in enumerate(regions):
            cidx = block_cmap[region_idx]
            dst_base = consumer_block_addrs[cidx]
            if sharded_runs is None:
                dst_bpb = consumer_block_bpb[cidx]
                if dst_bpb == bpb:
                    run_src, run_dst, run_blocks = self._block_runs(
                        src_ids, dst_ids, bpb, block_runs
                    )
                    srcs = src_base + run_src * bpb
                    dsts = dst_base + run_dst * bpb
                    lens = run_blocks * bpb
                else:
                    # Blocks of another stride on D are not adjacent there.
                    # `_block_plan` refuses such a consumer today; one per block.
                    srcs = src_base + src_ids * bpb
                    dsts = dst_base + dst_ids * dst_bpb
                    lens = np.full(src_ids.size, bpb, dtype=np.int64)
            else:
                srcs, dsts, lens = self._dcp_token_descriptors(
                    region_idx, src_base, dst_base, bpb, sharded_runs
                )
            if not batch.add(srcs, dsts, lens):
                logger.error("[PRODUCER] block transfer failed for req %s", req_id)
                return False

        if blocks_only:
            return batch.flush()

        # SWA ring transfer: every row of a live slot crosses the wire.
        # Catch the case where regions exist but no slot was sent.
        if self._swa_block_regions and not (src_swa_block_ids and dst_swa_block_ids):
            raise RuntimeError(
                f"backend registered {len(self._swa_block_regions)} SWA ring "
                f"regions but the transfer carries no state slot "
                f"(src={src_swa_block_ids}, dst={dst_swa_block_ids}); the "
                "resuming request would read an empty sliding window"
            )
        swa_cmap = self._consumer_region_map(
            len(self._swa_block_regions), len(consumer_swa_regions)
        )
        live = [
            (sb, db)
            for sb, db in zip(src_swa_block_ids, dst_swa_block_ids)
            if sb >= 0 and db >= 0
        ]
        for region_idx, src_region in enumerate(self._swa_block_regions):
            dst_region = consumer_swa_regions[swa_cmap[region_idx]]
            if not batch.add(
                np.array([src_region.unit_addr(sb) for sb, _ in live], np.int64),
                np.array([dst_region.unit_addr(db) for _, db in live], np.int64),
                np.full(len(live), src_region.unit_bytes, dtype=np.int64),
            ):
                logger.error("[PRODUCER] block transfer failed for req %s", req_id)
                return False

        logger.debug(
            "[PRODUCER] block RDMA: req=%s, %d regions × %d blocks, " "total_bytes=%d",
            req_id,
            len(self._block_regions),
            len(src_block_ids),
            batch.nbytes,
        )

        if not batch.flush():
            logger.error("[PRODUCER] block transfer failed for req %s", req_id)
            return False

        # ---- Phase 2: Slot transfer ----
        # Registered slot regions but no slot means no per-request state moves
        # and the resuming side decodes from a zeroed recurrent state -- 69 of
        # 93 layers on Kimi-K3, still fluent, so the skip below would report
        # success. Same shape as the SWA guard above.
        if self._slot_regions and (src_slot < 0 or dst_slot < 0):
            raise RuntimeError(
                f"backend registered {len(self._slot_regions)} state slot "
                f"regions but the transfer carries no state slot "
                f"(src={src_slot}, dst={dst_slot}); the resuming request would "
                "decode from a zeroed recurrent state"
            )
        if src_slot < 0 or dst_slot < 0:
            logger.debug(
                "[PRODUCER] slot transfer skipped (src_slot=%d, dst_slot=%d)",
                src_slot,
                dst_slot,
            )
            return True

        slot_src: list[int] = []
        slot_dst: list[int] = []
        slot_sizes: list[int] = []

        # Phase 2a: slot-indexed state, written direct (no staging). Every
        # unit and split was checked before Phase 1.
        for region_idx, (src_base, bps) in enumerate(self._slot_regions):
            cidx = slot_cmap[region_idx]
            dst_base = consumer_slot_addrs[cidx]
            dst_bps = consumer_slot_bps[cidx]
            if not split or (tp_replicated and tp_replicated[region_idx]):
                slot_src.append(src_base + src_slot * bps)
                slot_dst.append(dst_base + dst_slot * dst_bps)
                slot_sizes.append(bps)
                continue
            src_offset = src_base + src_slot * bps
            dst_offset = dst_base + dst_slot * dst_bps
            for seg in tp_segments[region_idx]:
                piece = seg // tp_ratio
                slot_src.append(src_offset + tp_part * piece)
                slot_dst.append(dst_offset)
                slot_sizes.append(piece)
                src_offset += seg
                dst_offset += piece

        # Phase 2b: compressor states via staging buffer (182 → 1)
        producer_pool_idx = -1
        consumer_staging_addr = request_data.get("consumer_staging_addr", 0)
        if self._gather_slot is not None and consumer_staging_addr:
            producer_pool_idx = self._staging_slots.acquire()
            self._gather_slot(src_slot, producer_pool_idx)
            # Synchronize on the gather kernel before NIC starts reading the
            # staging buffer. Without this, the RDMA can race the still-in-flight
            # gather kernel on TBO prefill (page fault under high concurrency).
            torch.cuda.current_stream().synchronize()
            slot_src.append(
                self._staging_base_addr + producer_pool_idx * self._staging_slot_bytes
            )
            slot_dst.append(consumer_staging_addr)
            slot_sizes.append(self._staging_slot_bytes)

        logger.debug(
            "[PRODUCER] slot RDMA: req=%s, %d entries, "
            "src_slot=%d → dst_slot=%d, total_bytes=%d",
            req_id,
            len(slot_src),
            src_slot,
            dst_slot,
            sum(slot_sizes),
        )

        slot_ok = self._rdma_write(
            target,
            slot_src,
            slot_dst,
            slot_sizes,
            req_id,
            "slot",
            engine=engine,
            deadline=deadline,
        )
        if not slot_ok:
            logger.error("[PRODUCER] slot transfer failed for req %s", req_id)

        if producer_pool_idx >= 0:
            self._staging_slots.release(producer_pool_idx)
        return bool(slot_ok)

    def _wait_for_prefill_data(self, req_id: str) -> dict | None:
        """Wait until prefill data is available for this request.

        Returns dict with "block_ids" and "slot_index" keys, or None on timeout.
        """
        with self._completed_prefills_cv:
            ready = self._completed_prefills_cv.wait_for(
                lambda: req_id in self._completed_prefills,
                timeout=PREFILL_LOOKUP_TIMEOUT,
            )
            if ready:
                return self._completed_prefills[req_id]
            return None

    def _rdma_write(
        self,
        target: str,
        src_addrs: list[int],
        dst_addrs: list[int],
        sizes: list[int],
        req_id: str,
        label: str,
        *,
        engine=None,
        deadline: float | None = None,
    ) -> bool | None:
        """Chunked sync writes on the same request-local engine, each tried once.

        Returns True once every chunk was written. Returns False once a chunk
        failed: its writes may still land, since Mooncake gives up on a sync
        write at ``MC_TRANSFER_TIMEOUT`` without cancelling the work it
        posted, and a retry that succeeded would hide them. Returns None if
        ``deadline`` (``time.monotonic()``, the request's
        ``PD_TRANSFER_DEADLINE_S`` from receipt) passed before a chunk
        started, so no write of this call is still in flight.
        """
        if engine is None:
            engine = self.transfer_engine
        max_entries_per_batch = self._MAX_RDMA_ENTRIES_PER_BATCH
        total_entries = len(src_addrs)

        for chunk_start in range(0, total_entries, max_entries_per_batch):
            chunk_end = min(chunk_start + max_entries_per_batch, total_entries)
            if deadline is not None and time.monotonic() > deadline:
                logger.error(
                    "[PRODUCER] %s RDMA for req %s passed its %.0fs transfer "
                    "deadline; failing it",
                    label,
                    req_id,
                    PD_TRANSFER_DEADLINE_S,
                )
                return None
            self._send_transfer.posted = True
            started = time.monotonic()
            try:
                ret = engine.batch_transfer_sync_write(
                    target,
                    src_addrs[chunk_start:chunk_end],
                    dst_addrs[chunk_start:chunk_end],
                    sizes[chunk_start:chunk_end],
                )
            except Exception:
                logger.exception(
                    "[PRODUCER] %s RDMA chunk FAILED for req %s → %s "
                    "(entries %d-%d/%d)",
                    label,
                    req_id,
                    target,
                    chunk_start,
                    chunk_end,
                    total_entries,
                )
                return False
            if ret != 0:
                elapsed = time.monotonic() - started
                logger.error(
                    "[PRODUCER] %s RDMA chunk error %d for req %s → %s "
                    "(entries %d-%d/%d) after %.1fs%s",
                    label,
                    ret,
                    req_id,
                    target,
                    chunk_start,
                    chunk_end,
                    total_entries,
                    elapsed,
                    (
                        ": Mooncake's sync timeout, so the writes it posted "
                        "may still land"
                        if elapsed >= _mc_transfer_timeout_s()
                        else ""
                    ),
                )
                return False
        return True

    def _send_on_socket(self, addr: str, parts: list, repeat: int = 1) -> None:
        """Send ``parts`` on a cached DEALER socket to ``addr``.

        The socket is created and connected on first use. All sends share
        ``_notify_sockets`` across the listener and executor threads, so the
        whole get-or-create-and-send runs under ``_notify_sockets_lock``
        because ZMQ sockets are not thread-safe.
        """
        with self._notify_sockets_lock:
            sock = self._notify_sockets.get(addr)
            if sock is None:
                sock = self.zmq_context.socket(zmq.DEALER)
                sock.setsockopt(zmq.LINGER, 5000)
                sock.setsockopt(zmq.SNDHWM, 0)
                sock.connect(addr)
                self._notify_sockets[addr] = sock
            try:
                for _ in range(repeat):
                    sock.send_multipart(parts)
            except Exception:
                # Not reused: the next send to ``addr``, often the failure
                # write-done that follows a failed READY, connects a new one.
                del self._notify_sockets[addr]
                sock.close()
                raise

    def _notify_transfer_result(
        self,
        request_data: dict,
        *,
        success: bool,
        started_writes: bool | None = None,
        refused: bool = False,
    ) -> None:
        """Send this rank's write-done. A failure says whether it started
        writing: by default, whether this send worker's transfer posted any
        RDMA write; outside a transfer, that it may have. ``refused``: the
        source is given up (retired), so D prefills the request itself."""
        if started_writes is None:
            started_writes = success or self._send_transfer.posted
        host = request_data.get("notify_host")
        port = request_data.get("notify_port")
        req_id = request_data.get("request_id")
        if host is None or port is None or req_id is None:
            return
        self._send_write_done(
            host,
            port,
            req_id,
            self.pp_rank,
            request_data.get("write_nonce", 0),
            success=success,
            # None unless the consumer offered landing slots and this stage
            # can land (it has a KV staging pool), so the consumer can tell
            # "landed none" from "cannot land" and take a partition back.
            landed_slots=(
                request_data.get("_landed_slots", [])
                if request_data.get("mla_landing") is not None
                and self._kv_staging is not None
                else None
            ),
            handoff=request_data.get("prefill_handoff"),
            started_writes=started_writes,
            refused=refused,
        )

    def _send_write_done(
        self,
        host: str,
        port: int,
        req_id: str,
        pp_rank: int,
        write_nonce: int = 0,
        *,
        success: bool = True,
        landed_slots: list[int] | None = None,
        handoff: dict | None = None,
        started_writes: bool = True,
        refused: bool = False,
    ) -> None:
        """Send write-done notification to consumer via persistent socket.

        Sends the notification multiple times for reliability. The message
        carries this stage's ``(pp_rank, tp_rank)`` and a ``write_nonce``
        echoed from the write request. The consumer dedups by distinct
        producer rank and validates the nonce, so duplicates are harmless
        (see _record_write_done). ``success=False`` unblocks the consumer
        without treating the KV as ready; ``started_writes=False`` says this stage
        never started writing it. Only a failure carries ``started_writes``: a
        success's writes have all completed, so none can land later.
        """
        path = make_zmq_path("tcp", host, port)
        message = {
            "request_id": req_id,
            "pp_rank": pp_rank,
            "tp_rank": self.tp_rank,
            "write_nonce": write_nonce,
            "success": success,
            "landed_slots": landed_slots,
            "prefill_handoff": handoff,
        }
        if not success:
            message["started_writes"] = started_writes
            if refused:
                message["refused"] = True
        notification = msgpack.dumps(message)
        self._send_on_socket(path, [MSG_WRITE_DONE, notification], repeat=3)
        logger.debug(
            "[PRODUCER] write-done sent for req %s success=%s", req_id, success
        )

    # -----------------------------------------------------------------
    # Consumer: notification listener (ZMQ ROUTER)
    # -----------------------------------------------------------------

    def _notification_listener(self) -> None:
        """Receive write-done notifications from producers."""
        try:
            # Port 0: let the kernel hand out the port to the socket we keep,
            # so there is no interval between choosing it and owning it. The
            # port only has to be known before the first start_load_kv puts it
            # in the handshake, which _await_listener guarantees.
            path = make_zmq_path("tcp", "*", 0)
            with zmq_socket_ctx(path, zmq.ROUTER, bind=True) as sock:
                endpoint = sock.getsockopt(zmq.LAST_ENDPOINT).decode()
                self._notification_port = int(endpoint.rsplit(":", 1)[1])
                logger.info("Mooncake notification listener bound to %s", endpoint)
                self._publish_listener_state()

                while True:
                    parts = sock.recv_multipart()
                    msg_type = parts[1]

                    if msg_type == MSG_WRITE_DONE:
                        try:
                            data = msgpack.loads(parts[2])
                            success = data.get("success", True)
                            if not success and data.get("refused"):
                                self._note_refused_recv(data["request_id"])
                            self._record_write_done(
                                data["request_id"],
                                data.get("pp_rank", 0),
                                data.get("tp_rank", 0),
                                data.get("write_nonce", 0),
                                success=success,
                                landed_slots=data.get("landed_slots"),
                                handoff=data.get("prefill_handoff"),
                                # Only a failure carries it; a failure without
                                # it (an older producer) may have written.
                                started_writes=not success
                                and data.get("started_writes", True),
                            )
                        except Exception:
                            # Every later receive on this rank needs this thread.
                            logger.exception("[CONSUMER] handling a write-done failed")
                    elif msg_type == MSG_WRITE_ACK:
                        try:
                            self._record_write_ack(msgpack.loads(parts[2]))
                        except Exception:
                            # No deadline for that rank: its write-done is awaited.
                            logger.exception("[CONSUMER] unreadable write ack dropped")
                    elif msg_type == MSG_LANDING_READY and self._landing is not None:
                        try:
                            self._landing.on_ready(msgpack.loads(parts[2]))
                        except Exception:
                            # A lost READY: write-done fails the request, returns the slot.
                            logger.exception(
                                "[CONSUMER] unreadable landing READY dropped"
                            )
                    else:
                        logger.error("Unknown notification type: %s", msg_type)
        except BaseException as exc:
            self._publish_listener_state(exc)
            raise

    def _send_release(self, req_id: str) -> None:
        """Tell stage-0 this request's KV is fully received from every stage.

        PP-prefill only. stage-0 defers reusing the shared page table until it
        has one release per decode rank (all stage×rank writes complete).
        """
        with self._completion_lock:
            target = self._release_targets.pop(req_id, None)
        if target is None:
            return
        remote_addr, transfer_id, consumer_tp_size = target
        payload = msgpack.dumps(
            {"transfer_id": transfer_id, "consumer_tp_size": consumer_tp_size}
        )
        self._send_on_socket(remote_addr, [MSG_RELEASE, payload])

    def _record_write_done(
        self,
        req_id: str,
        pp_rank: int,
        tp_rank: int = 0,
        write_nonce: int = 0,
        *,
        success: bool = True,
        landed_slots: list[int] | None = None,
        handoff: dict | None = None,
        started_writes: bool = True,
    ) -> bool:
        """Register a producer rank's write-done for ``req_id``.

        Under PP-prefill (and future TP-asymmetric PD) the receive spans
        multiple producer ranks, one write-done each. The producer may resend
        a notification for reliability, so we dedup by distinct
        ``(pp_rank, tp_rank)`` rather than counting messages — otherwise
        duplicates would finalize the receive before lagging ranks have
        written their layers.  A ``write_nonce`` echoed from the write
        request is validated to catch corrupted or misrouted notifications.
        Only the message that completes the last distinct producer rank runs
        slot scatter / block fence and marks the request done, or failed if
        any rank reported a failure: an earlier failure would let the
        scheduler reuse pages a rank still running then writes. A failure
        skips the failed-write hold only when no failed rank reported
        ``started_writes`` (the listener passes it only for a failure).
        Returns True when this was that final message.

        A request with MLA landing slots settles in ``LandingReceiver``
        instead: it completes only once its landed slots are scattered too,
        and fails only once every stage ended (``_complete_recv``). Either
        way, ranks that acknowledged and then stay silent past their write
        window fail it (``_expire_pending_recvs``).
        """
        landing = self._landing
        if landing is not None:
            with self._completion_lock:
                pending = self._pending_handoffs.get(req_id)
                if pending is not None and pending.landing_nonce is not None:
                    # Fold the handoff in before the receiver hears of the
                    # stage: a misrouted or repeated one must not count.
                    if (
                        pending.landing_nonce != write_nonce
                        or not 0 <= pp_rank < pending.expected
                        or pp_rank in pending.stages
                    ):
                        return False
                    pending.stages.add(pp_rank)
                    success = pending.fold(req_id, success, handoff)
        if landing is not None and landing.stage_done(
            req_id, pp_rank, write_nonce, success, landed_slots, started_writes
        ):
            return False
        with self._completion_lock:
            expected = self._pending_recv_expected.get(req_id)
            if expected is None:
                return False
            expected_nonce = self._pending_recv_nonce.get(req_id, 0)
            if expected_nonce and write_nonce != expected_nonce:
                logger.error(
                    "[CONSUMER] Write-done nonce mismatch for req %s: "
                    "expected %d, got %d. Ignoring corrupted notification.",
                    req_id,
                    expected_nonce,
                    write_nonce,
                )
                return False
            if started_writes:
                self._pending_recv_started_writes.add(req_id)
            pending_handoff = self._pending_handoffs.get(req_id)
            if pending_handoff is not None:
                stages = self._pending_recv_stages.setdefault(req_id, set())
                if not 0 <= pp_rank < expected or any(
                    rank[0] == pp_rank for rank in stages
                ):
                    return False
                stages.add((pp_rank, tp_rank))
                pending_handoff.fold(req_id, success, handoff)
                # A failure cannot let D reuse memory while another PP stage
                # still writes it. Wait for every stage's terminal result.
                if len(stages) < expected:
                    return False
                success = not pending_handoff.failed
            if not success:
                self._pending_recv_failed.add(req_id)
            stages = self._pending_recv_stages.setdefault(req_id, set())
            stages.add((pp_rank, tp_rank))
            if len(stages) < expected:
                logger.debug(
                    "[CONSUMER] Write-done req %s rank (%d,%d) success=%s (%d/%d)",
                    req_id,
                    pp_rank,
                    tp_rank,
                    success,
                    len(stages),
                    expected,
                )
                return False
            del self._pending_recv_expected[req_id]
            self._pending_recv_stages.pop(req_id, None)
            self._pending_recv_nonce.pop(req_id, None)
            self._pending_recv_acks.pop(req_id, None)
            self._pending_recv_stall_watch.pop(req_id, None)
            failed = req_id in self._pending_recv_failed
            self._pending_recv_failed.discard(req_id)
            started_writes = False
            if self._pending_recv_started_writes:  # empty unless failures are open
                started_writes = req_id in self._pending_recv_started_writes
                self._pending_recv_started_writes.discard(req_id)

        self._complete_recv(req_id, failed, started_writes)
        return True

    def _record_write_ack(self, data: dict) -> None:
        """Start the receive deadline of the producer rank that sent ``data``.

        The rank's window (``write_window_s``) starts here, after the rank's
        own transfer deadline started, so once it ends that rank has stopped
        writing. A malformed window is ignored: that rank keeps no deadline.
        """
        req_id = data["request_id"]
        pp_rank = int(data.get("pp_rank", 0))
        tp_rank = int(data.get("tp_rank", 0))
        nonce = data.get("write_nonce", 0)
        window = data.get("write_window_s")
        if (
            isinstance(window, bool)
            or not isinstance(window, (int, float))
            or not 0 < window < float("inf")
        ):
            logger.error(
                "[CONSUMER] write ack for req %s carries no usable window: %r",
                req_id,
                window,
            )
            return
        deadline = time.monotonic() + window
        landing = self._landing
        if landing is not None and landing.stage_acked(
            req_id, pp_rank, nonce, deadline
        ):
            return
        with self._completion_lock:
            if req_id not in self._pending_recv_expected:
                return
            expected_nonce = self._pending_recv_nonce.get(req_id, 0)
            if expected_nonce and nonce != expected_nonce:
                return
            self._pending_recv_acks.setdefault(req_id, {})[
                (pp_rank, tp_rank)
            ] = deadline

    def _expire_pending_recvs(self) -> None:
        """Fail requests whose outstanding producer ranks all overran their windows.

        Such a rank acknowledged the request and has stopped writing since, so
        the request's pages can go back to the scheduler; it is presumed dead,
        or its write-done lost. A request with a rank that has neither sent its
        write-done nor acknowledged is never expired: that rank may still get
        the request and write. Checks the requests that have an ack. A request
        still waiting ``PD_RECV_STALL_LOG_S`` after it went out is logged once,
        as an error when a rank never acknowledged it.
        """
        now = time.monotonic()
        expired: list[tuple[ReqId, list[tuple[int, int]]]] = []
        stalled: list[tuple[ReqId, float, int, int, int]] = []
        with self._completion_lock:
            watch = self._pending_recv_stall_watch
            for req_id, since in watch.items():
                if now - since <= PD_RECV_STALL_LOG_S:
                    break  # dispatch order: the rest went out later
                expected = self._pending_recv_expected.get(req_id, 0)
                done = self._pending_recv_stages.get(req_id, set())
                heard = done | set(self._pending_recv_acks.get(req_id, ()))
                stalled.append(
                    (req_id, now - since, len(done), expected, expected - len(heard))
                )
            for req_id, *_ in stalled:
                del watch[req_id]
            for req_id, acks in self._pending_recv_acks.items():
                expected = self._pending_recv_expected.get(req_id)
                if expected is None:
                    continue
                done = self._pending_recv_stages.get(req_id, set())
                silent = [end for rank, end in acks.items() if rank not in done]
                if silent and len(done) + len(silent) >= expected and max(silent) < now:
                    expired.append((req_id, sorted(done)))
            for req_id, _ in expired:
                del self._pending_recv_acks[req_id]
                self._pending_recv_expected.pop(req_id, None)
                self._pending_recv_stages.pop(req_id, None)
                self._pending_recv_nonce.pop(req_id, None)
                self._pending_recv_failed.discard(req_id)
                self._pending_recv_started_writes.discard(req_id)
                self._pending_recv_stall_watch.pop(req_id, None)
        for req_id, waited, reported, expected, unacked in stalled:
            (logger.error if unacked > 0 else logger.warning)(
                "[CONSUMER] req %s has waited %.0fs for its producer ranks: %d of "
                "%d reported%s",
                req_id,
                waited,
                reported,
                expected,
                (
                    f"; {unacked} have not started sending it (the producer may "
                    "still be queueing it), so it waits for them without a deadline "
                    "and its pages stay held"
                    if unacked > 0
                    else ""
                ),
            )
        for req_id, reported in expired:
            logger.error(
                "[CONSUMER] req %s: producer ranks that acknowledged it sent no "
                "write-done within their write window (reported (pp, tp): %s); "
                "failing it",
                req_id,
                reported,
            )
            try:
                # Its silent ranks acknowledged it, so they may still be writing.
                self._complete_recv(req_id, failed=True, started_writes=True)
            except Exception:
                # The other expired requests still have to be reported.
                logger.exception("[CONSUMER] reporting expired req %s failed", req_id)

    def _complete_recv(
        self, req_id: str, failed: bool, started_writes: bool = True
    ) -> None:
        """Publish a finished receive and let stage-0 free its page table.

        A failure is reported only ``ATOM_PD_FAILED_WRITE_HOLD_S`` later
        (``_report_held_failures``): Mooncake gives up on a sync write without
        cancelling the work it posted, so a failed write may still land in
        the request's pages, which the scheduler frees once it hears of the
        failure (it aborts the request). The staging row and stage-0's page
        table stay held as long. A failure no producer stage wrote any of
        (``started_writes=False``) is reported at once.
        """
        with self._completion_lock:
            pending_handoff = self._pending_handoffs.pop(req_id, None)
        if failed:
            hold_s = envs.ATOM_PD_FAILED_WRITE_HOLD_S
            if hold_s > 0 and started_writes:
                with self._completion_lock:
                    self._held_failures[req_id] = time.monotonic() + hold_s
                logger.warning(
                    "[CONSUMER] req %s failed; its pages stay held %.0fs before "
                    "the failure is reported, as a failed write may still land",
                    req_id,
                    hold_s,
                )
            else:
                self._fail_recv(req_id)
            return

        slot_info = self._pending_recv_slots.pop(req_id, None)
        if slot_info is not None and self._scatter_slot is not None:
            compute_slot, pool_idx = slot_info
            if pool_idx >= 0:
                self._scatter_slot(compute_slot, pool_idx)
                self._staging_slots.release(pool_idx)
        dst_blocks = self._pending_recv_blocks.pop(req_id, None)
        if dst_blocks:
            with self._fence_lock:
                self._blocks_pending_fence.extend(dst_blocks)
        with self._completion_lock:
            if pending_handoff is not None:
                info = pending_handoff.metadata
                self._received_handoffs[req_id] = PrefillHandoff.from_wire(req_id, info)
            self.done_recving.add(req_id)
            self._pending_recv.discard(req_id)
            getattr(self, "_refused_recv_marks", set()).discard(req_id)
        logger.debug(
            "[CONSUMER] Write-done received for req %s (all stages), "
            "done_recving now: %s",
            req_id,
            self.done_recving,
        )
        # PP-prefill: signal stage-0 it may now reuse the shared page table.
        self._send_release(req_id)

    def _report_held_failures(self) -> None:
        """Report the failed receives whose hold ended (see _complete_recv)."""
        now = time.monotonic()
        with self._completion_lock:
            due = [r for r, until in self._held_failures.items() if until <= now]
            for req_id in due:
                del self._held_failures[req_id]
        for req_id in due:
            try:
                self._fail_recv(req_id)
            except Exception:
                # The other held requests still have to be reported.
                logger.exception("[CONSUMER] reporting failed req %s failed", req_id)

    def _note_refused_recv(self, req_id: str) -> None:
        """A producer rank refused ``req_id``'s write request before writing."""
        with self._completion_lock:
            if req_id in self._pending_recv and hasattr(self, "_refused_recv_marks"):
                self._refused_recv_marks.add(req_id)

    def _fail_recv(self, req_id: str) -> None:
        """Publish a failed receive and let stage-0 free its page table."""
        # Return the staging row to the pool. The scatter is deliberately
        # skipped -- the bytes never landed -- but the row itself must not
        # leak, or _staging_slots.acquire() blocks forever once the pool is
        # exhausted by repeated failures.
        slot_info = self._pending_recv_slots.pop(req_id, None)
        if slot_info is not None:
            _, pool_idx = slot_info
            if pool_idx >= 0:
                self._staging_slots.release(pool_idx)
        self._pending_recv_blocks.pop(req_id, None)
        with self._completion_lock:
            self.failed_recving.add(req_id)
            self._pending_recv.discard(req_id)
            marks = getattr(self, "_refused_recv_marks", None)
            if marks and req_id in marks:
                marks.discard(req_id)
                self._refused_recving.add(req_id)
        logger.error("[CONSUMER] Producer reported transfer failure for req %s", req_id)
        self._send_release(req_id)
