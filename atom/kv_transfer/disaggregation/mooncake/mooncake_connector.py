# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2025, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2024-2025 ATOM Project Contributors

"""
Worker-side and scheduler-side KV cache connectors for disaggregated P/D.

Uses Mooncake TransferEngine for TCP- or RDMA-based push (WRITE) transfers of
KV cache data from producer (prefill) to consumer (decode) nodes.
"""

from __future__ import annotations

import contextlib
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
from atom.kv_transfer.disaggregation.pd_admission import set_pd_admission_hooks
from atom.kv_transfer.disaggregation.pd_producer import (
    STAGING_SLOT_BYTES,
    hands_over_last_pass,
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
    TransferId,
    pair_units,
    produced_no_handoff,
)
from atom.kv_transfer.disaggregation.write_fence import record_stream_fence
from atom.model_engine.sequence import Sequence, SequenceStatus
from atom.model_engine.state_runtime import NONE as NO_STATE_TRANSFER
from atom.models.utils import get_pp_indices
from atom.utils import envs, get_open_port, make_zmq_path, mooncake_hca, zmq_socket_ctx
from atom.utils.network import get_ip
from atom.utils.omp_threads import one_omp_thread
from atom.utils.pci_topology import gpu_pci_bdf

logger = logging.getLogger("atom")

# Remember terminal IDs without retaining source blocks. This bounds memory
# even when a consumer disappears, while rejecting delayed requests promptly.
CHUNKED_RETIRED_TRANSFER_LIMIT = 65536
# How long a retired TP-TP send's id refuses write requests, and how many such
# ids are kept (oldest dropped first). The id is a sequence id, which is issued
# again after 2**24 requests: hours, not this long. Past either a late write
# request finds no saved prefill and fails after its wait.
RETIRED_SEND_REFUSE_S = 1800.0
RETIRED_SEND_LIMIT = 65536
# A PP stage's newest let-go sources (oldest dropped first). A PP source has a
# transfer id of its own (`MooncakeConnectorScheduler._source_transfer_id`), so
# an entry never names a later request. It refuses the source's late write
# requests at once. Past the limit a late write request waits
# `PREFILL_LOOKUP_TIMEOUT` for a save and is refused. A source let go before
# this stage's save of it arrived is kept apart until that save comes, or for
# at most `RETIRED_SEND_REFUSE_S` (`_UnpulledSends.let_go_before_save`), so
# the save never takes it.
PP_LET_GO_LIMIT = 65536
# PP stage 0 asks a later stage that has not said it stopped writing a source
# it retires again this often (`_expire_unpulled_sends`).
PP_RETIRE_ASK_INTERVAL_S = 5.0
# Transfers one producer rank may have under way (ATOM_PD_EARLY_HANDOFF_LAST_PASS): a
# thread each, started as needed, that mostly waits for its request's pass.
HANDOVER_THREADS = 256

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
# PP-prefill only: stage 0 tells a later stage it retires a source nobody
# released, and the stage answers once no write of it runs there; stage 0
# frees the source when every stage answered (`_expire_unpulled_sends`).
MSG_RETIRE_SOURCE = b"retire_source"
MSG_SOURCE_RETIRED = b"source_retired"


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
    # ATOM_PD_EARLY_HANDOFF_LAST_PASS on a producer: an early request is handed over from
    # the pass on that ends its prompt, and answered once at most this many passes are in
    # front of that one (`_note_last_passes`). None: from its first pass on.
    _last_pass_ahead: int | None = None

    def __init__(self, config: Config) -> None:
        kv_transfer_config = config.kv_transfer_config
        self.is_producer = (
            kv_transfer_config.get("kv_role", "kv_producer") == "kv_producer"
        )
        set_pd_admission_hooks(self)
        # Marked aborted in place (`take_aborted_waiting`).
        self._aborted_waiting: list[Sequence] = []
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
        # A chunked source's blocks as its workers know them, until its first forward:
        # a tier load that fails meanwhile may change them (`_send_changed_table`).
        self._source_tables: dict[ReqId, tuple[Sequence, list[int]]] = {}
        if early_handoff and hands_over_last_pass(kv_transfer_config):
            self._last_pass_ahead = envs.ATOM_PD_EARLY_HANDOFF_LAST_PASS
        # The passes a pipeline's head has launched and has got back, and the answers
        # not due yet: how many must be back first, and whose they are.
        self._passes_launched = self._passes_back = 0
        self._answers_due: deque[tuple[int, Sequence]] = deque()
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
        # Finished, advertised non-chunked sources (TP-TP or PP) whose request was
        # aborted before decode pulled them: shipped to the workers in the next
        # metadata (`reqs_not_processed`), which retire the send once no write
        # of it runs and report it in `finished_sending`.
        self._aborted_sends: set[ReqId] = set()
        # PP: numbers the non-chunked sources this engine advertises
        # (`_source_transfer_id`).
        self._source_numbers = itertools.count()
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

        return 0, False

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

        aborted = self._aborted_sends
        if aborted:
            # After this step's saves: a worker applies `reqs_to_save` first,
            # so an abort never precedes the source it retires.
            meta.reqs_not_processed = aborted
            self._aborted_sends = set()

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
        self._drop_source_table(seq)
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
        if self._not_handed_over_yet(seq):
            return
        self._note_allocation(seq)

    def _not_handed_over_yet(self, seq: Sequence) -> bool:
        """With ATOM_PD_EARLY_HANDOFF_LAST_PASS: whether `seq` is an early request whose
        last pass is not scheduled. P treats it as one without early handoff: it pins
        nothing, no worker knows of it, and it may be taken back, preempted or aborted,
        and lose or change its blocks, as such a one."""
        params = seq.kv_transfer_params or {}
        return (
            self._last_pass_ahead is not None
            and bool(params.get("pd_early_handoff"))
            # Set with that pass (`_note_last_passes`). Not the send claim: the stages may
            # have sent all of it before the head learns that the prompt has ended.
            and "num_prefilled_tokens" not in params
        )

    def _note_allocation(self, seq: Sequence) -> None:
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

        # Producer side: queue block_ids for the write listener to look up
        if params.get("do_remote_decode") and params.get("chunked_transfer"):
            assert self.is_producer, "Only the producer side handles do_remote_decode"
            table = list(seq.block_table)
            self._source_tables[seq.id] = (seq, table)
            self._reqs_need_save[seq.id] = (seq, table, slot_index)
            logger.debug(
                "Queued req %s for KV save (%d blocks, slot=%d)",
                seq.id,
                len(seq.block_table),
                slot_index,
            )

    def request_finished(self, seq: Sequence) -> None:
        params = getattr(seq, "kv_transfer_params", None) or {}
        if self.is_producer and params.get("chunked_transfer"):
            # One that failed on its first token (`structured_output_error`) has none to
            # hand off either; the front end reports it as failed.
            aborted = produced_no_handoff(seq) or not seq.output_tokens
            if aborted and self._not_handed_over_yet(seq):
                seq.kv_transfer_params_output = None
                return  # neither a worker nor D knows of it
            self._pop_waiting(seq.id)
            self._chunked_ready.discard(seq.id)
            self._drop_source_table(seq)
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
        source_transfer_id = seq.id
        if self.is_producer and (getattr(seq, "kv_transfer_params", None) or {}).get(
            "do_remote_decode"
        ):
            self._awaiting_send.add(str(seq.id))
            if self.pp_size > 1:
                # Its own transfer id: a PP stage keys the source by it, and
                # sequence ids are reissued.
                source_transfer_id = self._source_transfer_id(seq.id)
                seq.kv_transfer_params["transfer_id"] = source_transfer_id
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
            "transfer_id": source_transfer_id,
            "first_token_id": first_token_id,
            "draft_token_ids": draft_token_ids,
            "local_slot_index": final_state_slot,
            # Keep source and destination namespaces separate on the consumer:
            # its allocation overwrites local_slot_index with the destination.
            "remote_slot_index": final_state_slot,
            "prefix_cache_hit_tokens": getattr(seq, "prefix_cache_hit_tokens", 0),
        }
        logger.debug(
            "[PD-STATE-SLOT] producer-finished transfer_id=%s final_src_slot=%d",
            seq.id,
            final_state_slot,
        )

        if not self.is_producer:
            transfer_id = self.request_id_to_transfer_id.pop(seq.id, None)
            if transfer_id is not None:
                self.transfer_id_to_request_id.pop(transfer_id, None)

    def holds_inflight_source(self, seq: Sequence) -> bool:
        # Handed over from its last pass: the send claim goes once the stages
        # have sent it, maybe before that pass is back at the head.
        return "num_prefilled_tokens" in (seq.kv_transfer_params or {})

    def should_defer_free(self, seq: Sequence) -> bool:
        return str(seq.id) in self._awaiting_send

    def send_finished(self, req_id) -> None:
        self._awaiting_send.discard(str(req_id))
        self._unpin(req_id)
        self._forget_early_source(req_id)

    def abort_send(self, seq: Sequence) -> None:
        # request_finished queued cancellation; only the aggregated
        # pd_source_safe report can retire a chunked source's existing claim.
        if not (
            self.is_producer and (seq.kv_transfer_params or {}).get("chunked_transfer")
        ):
            self.send_finished(seq.id)

    def _source_transfer_id(self, req_id: ReqId) -> str:
        """A transfer id of a PP source's own, used by no other source of this
        engine: the request id, which comes round again, with the source's
        number. Decode carries it back unchanged in its write requests and
        releases."""
        return f"{req_id}.{next(self._source_numbers)}"

    def abort_advertised_send(self, seq: Sequence) -> bool:
        """An abort reached a finished request whose source D may still read.

        Its addresses are out (`request_finished`), so the claim cannot simply
        drop: a write already running reads these blocks. The workers retire
        the send once none of its writes runs, refuse later write requests
        (`_begin_send`), and report it in `finished_sending`, which releases
        the blocks through the normal path. At PP, stage 0 frees it only once
        every stage said no write of it runs there. A chunked source has its
        own terminal timeout, so it is left alone.
        """
        params = seq.kv_transfer_params or {}
        if (
            not self.is_producer
            or params.get("chunked_transfer")
            or str(seq.id) not in self._awaiting_send
        ):
            return False
        self._aborted_sends.add(seq.id)
        return True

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
            # registered and no admission clock runs. One that is handed over with
            # its last pass waits on D for nothing before it, as without early handoff,
            # and no request is registered beside it (`api_server._validate_chunked_send`).
            return self._last_pass_ahead is not None or self._may_allocate_before_d(seq)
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
    # allocation; with ATOM_PD_EARLY_HANDOFF_LAST_PASS, near the end of the
    # prompt instead (`_note_last_passes`). A Store-only early load can allocate
    # and register its owned source internally on a HOLD tick without scheduling
    # prefill, so allocation alone must not notify D. Until then D knows nothing
    # of the request, so a request queued behind P's own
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
        """Answer only when the batch commits prefill work, before dispatch. With
        ATOM_PD_EARLY_HANDOFF_LAST_PASS hand over the requests whose prompt the batch
        ends instead, each answered then or some passes later (`_note_last_passes`).

        Without that setting allocation has already charged pins and protected
        the source, even for an early Store load on a HOLD tick. Empty/zero-work
        ticks expose no request to D and start no admission or lookup timeout.
        """
        if self._last_pass_ahead is not None:
            self._note_last_passes(scheduled_seqs, num_scheduled_tokens)
            return
        pending = self._pending_early_answers
        if not pending and not self._source_tables:
            return
        for seq, count in zip(scheduled_seqs.values(), num_scheduled_tokens):
            if count <= 0 or seq.status == SequenceStatus.ABORTED:
                continue
            self._send_changed_table(seq)
            if pending.get(seq.id) is seq:
                self._answer(seq)
            if not pending and not self._source_tables:
                break

    def _drop_source_table(self, seq: Sequence) -> None:
        """Forget the blocks `seq` named, not another sequence's under its ID."""
        if self._source_tables.get(seq.id, (None, None))[0] is seq:
            del self._source_tables[seq.id]

    def _send_changed_table(self, seq: Sequence) -> None:
        """At a chunked source's first forward: name its blocks to the workers anew where
        they are no longer those of its allocation. A tier load that fails, or is refused
        once the blocks are there, moves it to other blocks:
        `BlockManager.disown_claimed_prefix` swaps the shared prefix for private blocks and
        recomputes it, `retreat_joint_to_hbm` swaps the load's private blocks for the
        shared HBM prefix and resumes after it. No reader has started: a worker lets none
        begin before the request's first forward."""
        owner, told = self._source_tables.get(seq.id, (None, None))
        if owner is not seq:  # the id came round: not this sequence's snapshot
            return
        del self._source_tables[seq.id]
        table = list(seq.block_table)
        if self._prompt_block_ids(seq, told) != self._prompt_block_ids(seq, table):
            self._reqs_need_save[seq.id] = (seq, table, seq.state_slot)

    # -------------------------------------------------- answering at the last pass
    #
    # With ATOM_PD_EARLY_HANDOFF_LAST_PASS a request is handed over from the pass on that
    # ends its prompt. Its blocks and state slot are final then, whatever loads failed or
    # were taken back before, and what is left of its prefill is one trip through the
    # pipeline: under a shortest-first order the passes of a long prompt may lie far
    # apart, and D would hold its pages and a seat for all that time. The workers get the
    # source with that very pass, each stage in its turn (`_open_last_pass`), and end
    # their part of the transfer by themselves behind it.

    def _note_last_passes(
        self, scheduled_seqs: dict[ReqId, Sequence], num_scheduled_tokens: list[int]
    ) -> None:
        """Hand over the requests whose prompt this batch ends, before its dispatch;
        answer those that have few enough passes in front of it."""
        in_front = self._passes_launched - self._passes_back
        for seq, count in zip(scheduled_seqs.values(), num_scheduled_tokens):
            if count <= 0 or seq.status == SequenceStatus.ABORTED:
                continue
            if not self._not_handed_over_yet(seq):
                self._send_changed_table(seq)  # a source D asked for first
                continue
            start = int(seq.num_cached_tokens)
            if start + int(count) < seq.num_tokens:
                continue
            params = seq.kv_transfer_params
            params["num_prefilled_tokens"] = start
            params["prefill_cache_hit_tokens"] = int(seq.prefix_cache_hit_tokens or 0)
            self._note_allocation(seq)
            if in_front <= self._last_pass_ahead:
                self._answer(seq)
            else:
                due = self._passes_launched - self._last_pass_ahead
                self._answers_due.append((due, seq))

    def note_pass_launched(self) -> None:
        """A pipeline's head has launched the batch it put together last."""
        self._passes_launched += 1

    def note_pass_ended(self) -> None:
        """A pipeline's head has got its oldest pass back: answer the requests that have
        few enough in front of their last one now."""
        self._passes_back += 1
        while self._answers_due and self._answers_due[0][0] <= self._passes_back:
            _, seq = self._answers_due.popleft()
            if (
                self._pending_early_answers.get(seq.id) is seq
                and seq.status != SequenceStatus.ABORTED
            ):
                self._answer(seq)

    # ---------------------------------------------- allocation before D's report
    #
    # An early request may allocate its source before D reserved its pages,
    # so P's prefill overlaps the router->D->P hop. Such a source waits on D.
    # The danger is a cycle: P's pool full of sources waiting on D while D's
    # pool holds reservations for requests P has no room for.
    #
    # With ATOM_PD_EARLY_HANDOFF_LAST_PASS this rule is not applied: the API refuses
    # the requests it keeps room for (`api_server._validate_chunked_send`).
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
        self._aborted_waiting.append(seq)
        self.request_finished(seq)
        self._pending_chunked_admissions.pop(seq.id, None)
        return True

    def take_aborted_waiting(self) -> list[Sequence]:
        aborted, self._aborted_waiting = self._aborted_waiting, []
        return aborted

    def source_blocks_released(self, seq: Sequence) -> None:
        """No block-lifetime state remains after the send claim is retired."""

    def process_pd_completions(self, output: KVConnectorOutput) -> KVConnectorOutput:
        for completion in list(output.connector_completions):
            if completion.channel == "pd_source_safe":
                output.finished_sending.add(completion.operation_id)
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
                        self._aborted_waiting.append(seq)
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
                    self._aborted_waiting.append(source)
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


def _add_capped(record: OrderedDict, key, value, limit: int) -> None:
    """Put ``key`` newest in ``record``, dropping the oldest past ``limit``."""
    record.pop(key, None)
    record[key] = value
    if len(record) > limit:
        record.popitem(last=False)


@dataclass
class _Retiring:
    """PP stage 0 retiring a source: the later stages that have not yet said
    no write of it runs there, and when they were last asked."""

    stages: set[int]
    asked_at: float


@dataclass
class _UnpulledSends:
    """A producer's bookkeeping for `_expire_unpulled_sends`, all under
    `_completed_prefills_lock`. At PP, stage 0 keeps the clocks and decides;
    a later stage keeps its running writes and the sources it holds.

    A PP stage writes from the block ids a write request names, so it serves
    only a source it holds: from its save until stage 0 frees it (the decode
    ranks' releases or the sweep; a later stage hears that from stage 0). A
    PP source is keyed by its own transfer id, never reused. Its holds,
    clocks and counts end with it; the let-go record keeps the newest
    `PP_LET_GO_LIMIT` ids."""

    # When each cached prefill last saw activity: cached, or a write exited.
    idle_since: dict[TransferId, float] = field(default_factory=dict)
    # Writes of each transfer running now.
    active: dict[TransferId, int] = field(default_factory=dict)
    # Cached prefills the scheduler's abort reached.
    abort_requested: set[TransferId] = field(default_factory=set)
    # TP-TP: retired transfers and when, oldest first, the newest
    # `RETIRED_SEND_LIMIT` of them; their late write requests are refused for
    # `RETIRED_SEND_REFUSE_S`.
    retired: OrderedDict[TransferId, float] = field(default_factory=OrderedDict)
    # PP: the sources this stage may write (`_await_release`), each with its
    # request (for the ready event and the report), and on stage 0 the reverse
    # map (for the scheduler's abort, which names requests).
    held: set[TransferId] = field(default_factory=set)
    owner: dict[TransferId, ReqId] = field(default_factory=dict)
    source_of: dict[ReqId, TransferId] = field(default_factory=dict)
    # PP: the sources this stage let go, newest last (`PP_LET_GO_LIMIT`).
    let_go_ids: OrderedDict[TransferId, None] = field(default_factory=OrderedDict)
    # A later PP stage: sources let go before their save reached it, and
    # when, until that save does (`_await_release`). Not capped by count, so
    # the save never takes it; an entry whose save never comes (a repeated
    # retire ask after the let-go record dropped a saved source) goes after
    # `RETIRED_SEND_REFUSE_S`.
    let_go_before_save: OrderedDict[TransferId, float] = field(
        default_factory=OrderedDict
    )
    # PP stage 0: sources it retires, until every later stage said no write of
    # it runs there.
    retiring: dict[TransferId, _Retiring] = field(default_factory=dict)
    # A later PP stage: retired sources a write still reads here; stage 0 is
    # told once it exits.
    answer_when_idle: set[TransferId] = field(default_factory=set)
    # PP stage 0: release notices whose send raised, sent again from the
    # write listener's loop (`_resend_stage_messages`). Retire requests and
    # their answers need none: stage 0 asks again.
    outbox: list[tuple[int, list]] = field(default_factory=list)

    def let_go(self, transfer_id: TransferId) -> None:
        """PP: this stage no longer holds ``transfer_id``; refuse it at once."""
        self.held.discard(transfer_id)
        _add_capped(self.let_go_ids, transfer_id, None, PP_LET_GO_LIMIT)

    def note_let_go_before_save(self, transfer_id: TransferId) -> None:
        """A later PP stage let ``transfer_id`` go before its save came."""
        now = time.monotonic()
        record = self.let_go_before_save
        while record and now - next(iter(record.values())) > RETIRED_SEND_REFUSE_S:
            record.popitem(last=False)
        record[transfer_id] = now

    def forget_owner(self, transfer_id: TransferId) -> ReqId | None:
        """PP: drop ``transfer_id``'s request maps; its request, if known."""
        req_id = self.owner.pop(transfer_id, None)
        if req_id is not None and self.source_of.get(req_id) == transfer_id:
            del self.source_of[req_id]
        return req_id

    # A lower bound on min(idle_since): until it is a timeout old, no source
    # can be due, so a sweep with no abort queued returns without a scan.
    oldest: float = float("inf")
    # ATOM_PD_SEND_TIMEOUT_S, read once when the worker starts; 0 = no idle
    # expiry (an explicit abort still retires).
    timeout: float = 0.0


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
    # Whether the last stage alone sends it (`ReqMeta.handoff_from_last_stage`).
    from_last_stage: bool = False
    # A landing receive settles in LandingReceiver, outside the write-done
    # tables, so its stages are counted here before their handoffs fold in.
    landing_nonce: int | None = None
    expected: int = 0
    stages: set[int] = field(default_factory=set)

    def fold(self, req_id: ReqId, success: bool, handoff: dict | None) -> bool:
        """Fold one stage's result in; returns whether the receive still holds."""
        if success and handoff is None and self.from_last_stage:
            return not self.failed  # a stage that has only its writes to report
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
                # The CUDA device the send workers that used to run this
                # registration select (_init_send_thread).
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
            if hands_over_last_pass(kv_transfer_config):
                self._handover_executor = ThreadPoolExecutor(
                    max_workers=HANDOVER_THREADS,
                    thread_name_prefix="mooncake-handover",
                    initializer=self._init_send_thread,
                )
                self._write_slots = threading.BoundedSemaphore(self._num_send_workers)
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

        self._init_transfer_state()

    def _init_transfer_state(self) -> None:
        """What registration and the transfers fill in, from defaults that read no
        config: the P->D send process builds it too."""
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
        self._unpulled = _UnpulledSends(timeout=envs.ATOM_PD_SEND_TIMEOUT_S)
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

    def _init_send_thread(self) -> None:
        """A send worker's thread setup: the connector's CUDA device and one
        OpenMP thread. A staged transfer pins its gather index in the worker
        (`_execute_staged_transfer`): a host copy of one int64 per token row
        or page. Over more than ATen's grain size (32768 elements) that copy
        would give the worker an OpenMP team of torch's intra-op size, as an
        offload save or load thread's mask ops would
        (`OffloadWorkerMixin._init_worker_common`)."""
        torch.cuda.set_device(self._cuda_device)
        one_omp_thread()

    def _make_send_executor(self) -> ThreadPoolExecutor:
        return ThreadPoolExecutor(
            max_workers=self._num_send_workers,
            thread_name_prefix="mooncake-send-worker",
            initializer=self._init_send_thread,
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
    # With ATOM_PD_EARLY_HANDOFF_LAST_PASS: the threads of the transfers under way, and
    # the permits to write, `num_worker_threads` of them. A thread waits for its
    # request's pass most of the time, and holds no permit meanwhile.
    _handover_executor: ThreadPoolExecutor | None = None
    _write_slots: Any = contextlib.nullcontext()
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

        The staging pool holds plain MLA rows, Kimi-K3's MLA rows and MiniMax
        pages; KDA state goes direct and reserves nothing.

        ``register_kv_caches`` allocates both after the KV cache is sized.
        """
        return staging_reserve_bytes(config) + landing_reserve_bytes(config)

    def register_kv_caches(
        self,
        kv_caches: dict[str, Any],
        transfer_tensors: Any = None,
        num_blocks: int | None = None,
    ) -> None:
        """Register KV cache tensors with the Mooncake TransferEngine."""
        self.kv_caches = kv_caches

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

    def _build_kv_staging(self, tt) -> KVTransferRegion | None:
        """One bounded pool for every eligible byte-layout adapter on this P rank.

        Kimi-K3 stages only its MLA rows here; its index pages have a pool of
        their own and its KDA slots go direct.
        """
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
        slots = None
        with self._completed_prefills_lock:
            for i, req_id in enumerate(batch.req_ids[: batch.total_seqs_num_prefill]):
                transfer_id = self._chunked_local_ids.get(req_id)
                state = self._chunked_prefills.get(transfer_id)
                if state is None:
                    continue
                slot = -1
                if state.last_pass:
                    if slots is None:
                        slots = dict(zip(batch.state_rows, batch.state_slots_committed))
                    slot = slots.get(i, -1)
                state.publish(int(batch.context_lens[i]), event, slot)
        self._dispatch_ready_chunked_requests()

    def _open_last_pass(self, state: ChunkedPrefill, meta: Any) -> None:
        """A source that comes with the pass that ends its prompt
        (ATOM_PD_EARLY_HANDOFF_LAST_PASS): the KV in front of that pass, from earlier
        passes, loads and hits, is there once what this stage has launched is done."""
        state.last_pass = True
        state.cache_hit_tokens = meta.prefill_cache_hit_tokens
        if meta.num_prefilled_tokens:
            event = torch.cuda.Event()
            event.record(torch.cuda.current_stream(self._cuda_device))
            state.publish(meta.num_prefilled_tokens, event)

    def note_first_tokens(self, tokens: dict[ReqId, int]) -> None:
        """The last pipeline stage has sampled the first tokens of prompts whose last
        pass it ran: its part of their transfer ends with them. The head's metadata for
        the same is handled behind the passes queued on this stage, one trip through the
        pipeline later."""
        with self._completed_prefills_lock:
            for req_id, token in tokens.items():
                transfer_id = self._chunked_local_ids.get(req_id)
                state = self._chunked_prefills.get(transfer_id)
                if state is not None and state.last_pass:
                    state.finish(
                        {
                            "first_token_id": int(token),
                            # A producer never drafts (`Scheduler.use_spec`).
                            "draft_token_ids": [],
                            "prefix_cache_hit_tokens": state.cache_hit_tokens,
                        }
                    )

    def record_kv_cache_ready(self, req_ids: list[ReqId]) -> None:
        """Record when this prefill batch's KV writes become visible to staging."""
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
        """Forget a done TP-TP transfer's saved prefill, clock and ready event."""
        with self._completed_prefills_lock:
            self._completed_prefills.pop(transfer_id, None)
            self._unpulled.idle_since.pop(transfer_id, None)
            self._unpulled.abort_requested.discard(transfer_id)
        self._drop_ready_event(transfer_id)

    def _drop_ready_event(self, req_id: ReqId) -> None:
        """Forget ``req_id``'s KV-ready event."""
        with self._completed_prefills_lock:
            self._kv_cache_ready_events.pop(req_id, None)

    def _ready_key(self, transfer_id: TransferId) -> ReqId:
        """The request whose KV-ready event guards ``transfer_id``'s source:
        at PP the source's own request, at TP-TP the transfer id itself."""
        with self._completed_prefills_lock:
            return self._unpulled.owner.get(transfer_id, transfer_id)

    def cache_saved_prefills(self, entries: dict) -> None:
        """Keep saved prefills' blocks for the write listener to look up."""
        now = time.monotonic()
        with self._completed_prefills_cv:
            self._completed_prefills.update(entries)
            state = self._unpulled
            for req_id in entries:
                state.idle_since[req_id] = now
                # Sequence ids come round again: a save under a retired id is
                # a later request's, whose write must be served.
                state.retired.pop(req_id, None)
            if entries:
                state.oldest = min(state.oldest, now)
            self._completed_prefills_cv.notify_all()

    def _await_release(self, sources) -> None:
        """PP, at the save of finished prefills (``sources`` maps each
        source's transfer id to its request): this stage holds them, so it may
        write them, until stage 0 frees them. Stage 0 also starts their idle
        clock: their decode ranks' releases free them (`_record_release`), or
        the sweep retires them across the stages. A later stage skips a source
        it already let go: its save came after stage 0 freed it."""
        now = time.monotonic()
        state = self._unpulled
        with self._completed_prefills_cv:
            for transfer_id, req_id in dict(sources).items():
                if state.let_go_before_save.pop(transfer_id, None) is not None:
                    continue
                if transfer_id in state.let_go_ids:
                    continue
                state.held.add(transfer_id)
                state.owner[transfer_id] = req_id
                if self.pp_rank == 0:
                    # Only stage 0's abort looks a source up by its request.
                    state.source_of[req_id] = transfer_id
                    state.idle_since[transfer_id] = now
                    state.oldest = min(state.oldest, now)
            # A write request that came ahead of its save waits for it.
            self._completed_prefills_cv.notify_all()

    def _stage_listener_path(self, pp_rank: int) -> str:
        """The write listener of the same DP/TP position at PP stage
        ``pp_rank``; a prefill's stages share a host, as decode assumes."""
        port = self.base_handshake_port + _port_offset(
            self.dp_rank,
            self.tp_rank,
            self.tp_size,
            pp_rank,
            self.pp_size,
            self.dp_size,
        )
        return make_zmq_path("tcp", self.local_ip, port)

    def _ask_stages_to_retire(
        self, transfer_id: TransferId, stages, answer: bool
    ) -> None:
        """Stage 0 tells the later stages to stop writing ``transfer_id``: a
        source it retires (each answers; asked again until then) or one
        decode released (no answer; sent again if the send raises)."""
        payload = msgpack.dumps({"transfer_id": transfer_id, "answer": answer})
        for stage in stages:
            self._send_to_stage(stage, [MSG_RETIRE_SOURCE, payload], keep=not answer)

    def _send_to_stage(self, pp_rank: int, parts: list, keep: bool = False) -> None:
        """Send ``parts`` to stage ``pp_rank``'s write listener. A ``keep``
        message whose send raises is sent again (`_resend_stage_messages`);
        the others are repeated by stage 0's next retire request."""
        try:
            self._send_on_socket(self._stage_listener_path(pp_rank), parts)
        except Exception:
            logger.exception(
                "[PRODUCER] sending %s to PP stage %d failed", parts[0], pp_rank
            )
            if keep:
                with self._completed_prefills_lock:
                    self._unpulled.outbox.append((pp_rank, parts))

    def _resend_stage_messages(self) -> None:
        """Send again the stage messages whose send raised."""
        state = self._unpulled
        if not state.outbox:  # read without the lock: a later loop sees it
            return
        with self._completed_prefills_lock:
            pending, state.outbox = state.outbox, []
        for pp_rank, parts in pending:
            self._send_to_stage(pp_rank, parts, keep=True)

    def _on_retire_source(self, transfer_id: TransferId, answer: bool) -> None:
        """A later PP stage: stage 0 frees ``transfer_id``. Let it go, so its
        write requests are refused from now on (a write waiting for its save
        is woken and refused), and answer once no write of it runs here. A
        source whose save has not reached this stage yet (it may run behind
        stage 0) is let go too, so that save does not take it."""
        state = self._unpulled
        with self._completed_prefills_cv:
            if not (transfer_id in state.held or transfer_id in state.let_go_ids):
                state.note_let_go_before_save(transfer_id)  # its save comes
            state.let_go(transfer_id)
            req_id = state.forget_owner(transfer_id)
            self._completed_prefills_cv.notify_all()
            # Asked again while a write it already refuses still runs: the
            # answer waits for that write here too.
            wait = answer and bool(state.active.get(transfer_id))
            if wait:
                state.answer_when_idle.add(transfer_id)
        if req_id is not None:
            self._drop_ready_event(req_id)
        if wait:
            return
        if answer:
            self._answer_source_retired(transfer_id)
        else:
            self._forget_fan_out(transfer_id)

    def _forget_fan_out(self, transfer_id: TransferId) -> None:
        # No write of it runs here or comes: drop a partly served fan-out count.
        with self._transfer_refcount_lock:
            self._transfer_refcount.pop(transfer_id, None)

    def _answer_source_retired(self, transfer_id: TransferId) -> None:
        self._forget_fan_out(transfer_id)
        payload = msgpack.dumps({"transfer_id": transfer_id, "pp_rank": self.pp_rank})
        self._send_to_stage(0, [MSG_SOURCE_RETIRED, payload])

    def _on_source_retired(self, transfer_id: TransferId, pp_rank: int) -> None:
        """PP stage 0: stage ``pp_rank`` writes ``transfer_id`` no more. Once
        every stage said so, free the source as a release would."""
        state = self._unpulled
        with self._completed_prefills_lock:
            entry = state.retiring.get(transfer_id)
            if entry is None:
                return  # released meanwhile, or a second answer
            entry.stages.discard(pp_rank)
            if entry.stages:
                return
            req_id = self._free_pp_source(transfer_id)
        self._report_pp_source_freed(transfer_id, req_id)
        logger.warning(
            "[PRODUCER] Every stage stopped writing transfer_id=%s; its source "
            "blocks and state slot return to the pool",
            transfer_id,
        )

    def _free_pp_source(self, transfer_id: TransferId) -> ReqId:
        """PP stage 0 forgets a source it frees and returns its request;
        caller holds ``_completed_prefills_lock``, under which it also checked
        the source was still held or retiring, so each source is freed once."""
        state = self._unpulled
        # Every source stage 0 holds or retires got its owner in
        # `_await_release`: a missing one is a bug, so it raises here.
        req_id = state.owner[transfer_id]
        state.let_go(transfer_id)
        state.retiring.pop(transfer_id, None)
        state.idle_since.pop(transfer_id, None)
        state.abort_requested.discard(transfer_id)
        self._release_count.pop(transfer_id, None)
        state.forget_owner(transfer_id)
        return req_id

    def _report_pp_source_freed(self, transfer_id: TransferId, req_id: ReqId) -> None:
        """Report a freed PP source's request as sent; drop its event and count."""
        self._forget_fan_out(transfer_id)
        with self._completion_lock:
            self._mark_done_sending(req_id)
        self._drop_ready_event(req_id)

    def _begin_send(self, transfer_id: TransferId) -> bool:
        """Count a write of ``transfer_id`` as running; False if its source is
        not this rank's to read. At TP-TP: it was retired less than
        ``RETIRED_SEND_REFUSE_S`` ago and not saved again since. At PP: this
        stage does not hold it: at once if it let the source go, otherwise
        after waiting for its save as long as a TP-TP write waits for its
        saved prefill (``PREFILL_LOOKUP_TIMEOUT``)."""
        state = self._unpulled
        if self.pp_size > 1:
            with self._completed_prefills_cv:
                self._completed_prefills_cv.wait_for(
                    lambda: transfer_id in state.held
                    or transfer_id in state.let_go_ids,
                    timeout=PREFILL_LOOKUP_TIMEOUT,
                )
                if transfer_id not in state.held:
                    return False
                state.active[transfer_id] = state.active.get(transfer_id, 0) + 1
                return True
        with self._completed_prefills_lock:
            retired_at = state.retired.get(transfer_id)
            if (
                retired_at is not None
                and time.monotonic() - retired_at < RETIRED_SEND_REFUSE_S
            ):
                return False
            state.active[transfer_id] = state.active.get(transfer_id, 0) + 1
            return True

    def _end_send(self, transfer_id: TransferId) -> None:
        """A write of ``transfer_id`` exited; its source's idle clock restarts."""
        state = self._unpulled
        answer = False
        with self._completed_prefills_lock:
            left = state.active.get(transfer_id, 0) - 1
            if left > 0:
                state.active[transfer_id] = left
            else:
                state.active.pop(transfer_id, None)
                answer = transfer_id in state.answer_when_idle
                state.answer_when_idle.discard(transfer_id)
            if transfer_id in state.idle_since:
                now = time.monotonic()
                state.idle_since[transfer_id] = now
                state.oldest = min(state.oldest, now)
        if answer:
            self._answer_source_retired(transfer_id)

    def _expire_unpulled_sends(self) -> None:
        """Retire finished sources no write runs for: aborted ones at once, the
        rest after ``ATOM_PD_SEND_TIMEOUT_S`` idle; report them as sent. At PP
        this runs on stage 0, which reports a source only once every later
        stage said no write of it runs there (`_on_source_retired`), and asks
        a stage that has not answered again every ``PP_RETIRE_ASK_INTERVAL_S``.

        A non-chunked TP-TP source is otherwise released only by a successful
        write. A decode that never sends its write request (its request ended
        before the pull, or the router never reached it) or whose write failed
        (decode went away mid-pull) would keep the scheduler's send claim, so
        the blocks and state slot, for ever. A later write request never reads
        the source: it is refused for ``RETIRED_SEND_REFUSE_S``, and after that
        finds no saved prefill and fails, unless a new save took the id. At PP
        no stage holds the source any more, so each refuses it.
        Idle counts from the last write's exit. A write that succeeded left no
        RDMA behind. One that failed may have: Mooncake gives up on a sync write
        without cancelling what it posted (`_rdma_write`), and an abort retires
        such a source at once. That late RDMA only reads the source, and lands
        in the destination of a receive decode has already failed and holds
        (``ATOM_PD_FAILED_WRITE_HOLD_S``), so no live request reads its bytes.

        It runs every producer step and listener poll, so a call with no abort
        queued, no source a timeout idle and (PP) no source being retired
        returns in O(1), before the lock
        (`oldest`, and the timeout read once at start); only a call that may
        retire something takes the lock and scans the sources. The unlocked
        check reads a set's size and a float, each written under the lock: a
        park or an abort it misses is seen by the next call (the next step or
        listener poll), and `_abort_unpulled_sends` sweeps after its update in
        the same thread.
        """
        if not self.is_producer or (self.pp_size > 1 and self.pp_rank != 0):
            return
        state = self._unpulled
        timeout = state.timeout
        if not state.abort_requested and not state.retiring:
            if timeout <= 0 or not state.idle_since:
                return
            if time.monotonic() - state.oldest < timeout:
                return
        now = time.monotonic()
        expired: list[TransferId] = []
        asks: list = []
        with self._completed_prefills_lock:
            if (
                not state.abort_requested
                and not state.retiring
                and (timeout <= 0 or now - state.oldest < timeout)
            ):
                return  # nothing aborted, and no source can be idle that long
            for transfer_id, entry in state.retiring.items():
                if now - entry.asked_at >= PP_RETIRE_ASK_INTERVAL_S:
                    entry.asked_at = now
                    asks.append((transfer_id, sorted(entry.stages)))
            oldest = float("inf")
            for transfer_id, idle_since in list(state.idle_since.items()):
                if state.active.get(transfer_id):
                    continue  # its write's exit restarts its clock (`_end_send`)
                aborted = transfer_id in state.abort_requested
                if not aborted and not (timeout > 0 and now - idle_since >= timeout):
                    oldest = min(oldest, idle_since)
                    continue
                del state.idle_since[transfer_id]
                state.abort_requested.discard(transfer_id)
                if self.pp_size > 1:
                    # Every stage writes from these pages: they are freed only
                    # once each later stage says no write of them runs there
                    # (`_on_source_retired`). Stage 0 refuses them from now on.
                    state.let_go(transfer_id)
                    stages = set(range(1, self.pp_size))
                    state.retiring[transfer_id] = _Retiring(stages, now)
                    asks.append((transfer_id, sorted(stages)))
                else:
                    _add_capped(state.retired, transfer_id, now, RETIRED_SEND_LIMIT)
                    expired.append(transfer_id)
                    self._completed_prefills.pop(transfer_id, None)
                    self._kv_cache_ready_events.pop(transfer_id, None)
                logger.warning(
                    "[PRODUCER] Retiring the send of transfer_id=%s: %s; its "
                    "source blocks and state slot return to the pool%s and a "
                    "later write request for it is refused",
                    transfer_id,
                    (
                        "its request was aborted before decode pulled it"
                        if aborted
                        else f"no write of it ran for {now - idle_since:.0f}s "
                        "(ATOM_PD_SEND_TIMEOUT_S)"
                    ),
                    (
                        " once every PP stage stopped writing it"
                        if self.pp_size > 1
                        else ""
                    ),
                )
            state.oldest = oldest
        for transfer_id, stages in asks:
            self._ask_stages_to_retire(transfer_id, stages, answer=True)
        if expired:
            with self._transfer_refcount_lock:
                for transfer_id in expired:
                    self._transfer_refcount.pop(transfer_id, None)
            with self._completion_lock:
                for transfer_id in expired:
                    self._mark_done_sending(transfer_id)

    def _abort_unpulled_sends(self, req_ids) -> None:
        """Sources the scheduler's abort reached after they were advertised
        (`abort_advertised_send`): retired once no write of them runs, by this
        sweep or a later one. The process that caches the saves owns them (a
        send-process stage forwards this to its send process)."""
        state = self._unpulled
        with self._completed_prefills_lock:
            for req_id in req_ids:
                # A PP source has a transfer id of its own.
                transfer_id = state.source_of.get(req_id, req_id)
                if transfer_id in state.idle_since:
                    state.abort_requested.add(transfer_id)
        self._expire_unpulled_sends()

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
                            # The save sent again at the first forward
                            # (`_send_changed_table`) counts as one here, though
                            # no new claim was taken for it. A repeat is dropped
                            # by the quorum's tombstones.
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
                            if meta.num_prefilled_tokens is not None:
                                self._open_last_pass(state, meta)
                        elif (
                            state.req_id == req_id
                            and meta.prefill_handoff is None
                            and not meta.prefill_aborted
                        ):
                            # The same source in other blocks (`_send_changed_table`),
                            # or allocated anew after a failed tier load. A rejected
                            # ID reuse is not the owner and replaces no blocks.
                            state.replace_blocks(
                                meta.local_block_ids,
                                slot_index=meta.local_slot_index,
                                swa_block_ids=meta.local_swa_block_ids,
                            )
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
                    # Every stage holds the source from here until stage 0
                    # frees it; stage 0 also clocks it for the sweep.
                    self._await_release({meta.transfer_id: req_id})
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
            aborted = metadata.reqs_not_processed
            if aborted and (self.pp_size == 1 or self.pp_rank == 0):
                # After this step's saves (above), so the source is known.
                self._abort_unpulled_sends(aborted)
            self._dispatch_ready_chunked_requests()
            return

        # Consumer: send write requests to producer
        if not metadata.reqs_to_recv:
            return

        logger.debug(
            "[CONSUMER] start_load_kv: %d reqs_to_recv, id_map=%s",
            len(metadata.reqs_to_recv),
            metadata.request_id_to_transfer_id,
        )

        for req_id, meta in metadata.reqs_to_recv.items():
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
            # KV landing (see landing.py): settles stage by stage in a receiver that
            # knows of no last stage's handoff.
            landing, spec = self._landing, self._landing_spec
            lands = landing is not None and (
                not meta.chunked_transfer or (spec is not None and spec.supports_chunks)
            )
            from_last_stage = meta.handoff_from_last_stage and not lands
            if from_last_stage:
                request_body["handoff_from_last_stage"] = True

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
            # landing partition it may write.
            stage_requests: dict[int, bytes] = {}
            if lands:
                for stage, addr in stage_addrs.items():
                    advertised = landing.advertise(addr, remote_pp_size)
                    if advertised is not None:
                        if spec is not None and spec.wire_layout != TOKEN_UNITS:
                            advertised = {**advertised, "layout": spec.wire_layout}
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
                landing.begin(req_id, write_nonce, dst_block_ids, stage_addrs)
            else:
                with self._completion_lock:
                    self._pending_recv_expected[req_id] = remote_pp_size
                    self._pending_recv_nonce[req_id] = write_nonce
                    self._pending_recv_stall_watch[req_id] = time.monotonic()
                    if meta.chunked_transfer:
                        self._pending_handoffs[req_id] = _PendingHandoff(
                            from_last_stage=from_last_stage
                        )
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
                if logger.isEnabledFor(logging.DEBUG):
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
        return record_stream_fence(self._cuda_device)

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
        if self.is_producer:
            # Also when prefill goes idle and records no new batch.
            with self._completed_prefills_lock:
                self._drop_stale_kv_ready_events(time.monotonic())
            # Before `done_sending` is read below, so a retirement reports now.
            self._expire_unpulled_sends()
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
                    # Likewise unpulled sources; a send process has no
                    # `get_finished` of its own to run this.
                    self._expire_unpulled_sends()
                    if self.pp_size > 1:
                        self._resend_stage_messages()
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

                    elif msg_type == MSG_RETIRE_SOURCE:
                        data = msgpack.loads(parts[2])
                        self._on_retire_source(data["transfer_id"], data["answer"])

                    elif msg_type == MSG_SOURCE_RETIRED:
                        data = msgpack.loads(parts[2])
                        self._on_source_retired(data["transfer_id"], data["pp_rank"])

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
        page table. Marks the request in ``done_sending`` for the scheduler and
        tells the later stages to stop holding it. A release counts only for a
        source stage 0 holds or is retiring: a duplicate, or one that comes
        after the sweep freed the source, finds nothing; the check and the free
        are one critical section with the sweep's.
        """
        state = self._unpulled
        with self._completed_prefills_lock:
            if transfer_id not in state.held and transfer_id not in state.retiring:
                return
            count = self._release_count.get(transfer_id, 0) + 1
            if count < consumer_tp_size:
                self._release_count[transfer_id] = count
                return
            req_id = self._free_pp_source(transfer_id)
        self._report_pp_source_freed(transfer_id, req_id)
        self._ask_stages_to_retire(transfer_id, range(1, self.pp_size), answer=False)
        logger.debug(
            "[PRODUCER] All %d decode ranks released transfer_id=%s; page freed",
            consumer_tp_size,
            transfer_id,
        )

    # -----------------------------------------------------------------
    # Producer: execute RDMA write
    # -----------------------------------------------------------------

    def _execute_transfer(self, request_data: dict) -> None:
        """Serve one write request, unless its source was retired.

        The write counts as running for `_expire_unpulled_sends` (and, at a
        later PP stage, for its answer to stage 0), from before it looks the
        source up until it exits, on any outcome.
        """
        transfer_id = request_data.get("transfer_id", request_data.get("request_id"))
        if not self._begin_send(transfer_id):
            logger.warning(
                "[PRODUCER] Refusing write request for req %s: transfer_id=%s "
                "is not this rank's to read (retired: aborted or unpulled past "
                "ATOM_PD_SEND_TIMEOUT_S, or at PP not held by this stage)",
                request_data.get("request_id"),
                transfer_id,
            )
            try:
                self._notify_transfer_result(
                    request_data, success=False, started_writes=False
                )
            except Exception:
                logger.exception(
                    "[PRODUCER] telling decode that write request %s was "
                    "refused failed",
                    request_data.get("request_id"),
                )
            return
        try:
            self._serve_transfer(request_data, transfer_id)
        finally:
            self._end_send(transfer_id)

    def _serve_transfer(self, request_data: dict, transfer_id: TransferId) -> None:
        """Compute offsets and perform RDMA write for a single request."""
        self._send_transfer.posted = False
        try:
            req_id = request_data["request_id"]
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
            kv_cache_ready_event = self._get_kv_cache_ready_event(
                self._ready_key(transfer_id)
            )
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

            # The same bound as a handover thread's writes, where there are such.
            with self._write_slots:
                if has_slot_data:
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

            # Track refcount for multi-consumer TP fan-out, before the
            # write-done: decode may release the source right after the last
            # one, and that release drops the count (`_forget_fan_out`).
            all_done = False
            with self._transfer_refcount_lock:
                if transfer_id not in self._transfer_refcount:
                    self._transfer_refcount[transfer_id] = consumers_per_rank
                self._transfer_refcount[transfer_id] -= 1
                if self._transfer_refcount[transfer_id] <= 0:
                    self._transfer_refcount.pop(transfer_id)
                    all_done = True

            # Notify consumer — all data (blocks + slot state) is written.
            self._notify_transfer_result(request_data, success=True)

            if all_done:
                if self.pp_size > 1:
                    if self.pp_rank != 0:
                        # Stage 0 frees its ready event on release, which only
                        # it receives.
                        self._drop_ready_event(self._ready_key(transfer_id))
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
            (self._handover_executor or self._send_executor).submit(
                self._execute_chunked_transfer, data, state
            )

    def _execute_chunked_transfer(
        self, request_data: dict, state: ChunkedPrefill
    ) -> None:
        """Send an already-claimed source; only the dispatcher admits readers."""
        self._send_transfer.posted = False
        sent = False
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
                with self._write_slots:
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
                if state.last_pass:
                    # Every write posted so far is done: a cancellation from here on
                    # leaves none that could still land, and D need not hold its pages.
                    self._send_transfer.posted = False
                src_block_offset = src_block_end
                dst_block_offset += num_chunk_dst_blocks
            # Mutable recurrent/SWA state is sent exactly once. The prompt's last pass is
            # behind this stage's GPU and left it in the slot it ran with, which nothing
            # writes any more; a source that was handed over before that pass waits for
            # the head to name its slot, after the final forward and sampling.
            slot = state.final_slot
            if has_slots and state.last_pass:
                self._send_final_state(
                    request_data, target, slot, [slot] if slot >= 0 else [], engine
                )
                self._send_transfer.posted = False
            handoff = None
            if (
                state.last_pass
                and self.pp_rank < self.pp_size - 1
                and request_data.get("handoff_from_last_stage")
            ):
                # No handoff to wait for, which is where a cancellation would show.
                if state.cancelled:
                    raise RuntimeError("prefill cancelled during its last writes")
            else:
                handoff = state.wait_handoff()
                if has_slots and not state.last_pass:
                    self._send_final_state(
                        request_data,
                        target,
                        state.slot_index,
                        state.swa_block_ids,
                        engine,
                    )
            request_data["prefill_handoff"] = handoff
            self._notify_transfer_result(request_data, success=True)
            sent = True
        except Exception:
            logger.exception(
                "Chunked KV transfer failed for %s", request_data.get("transfer_id")
            )
            self._notify_transfer_result(request_data, success=False)
        finally:
            self._send_transfer.posted = True
            state.release(sent)

    def _send_final_state(
        self, request_data: dict, target: str, slot: int, swa_block_ids: list, engine
    ) -> None:
        """This stage's share of a request's per-request state, whole, from ``slot``."""
        with self._write_slots:
            ok = self._execute_block_slot_transfer(
                request_data,
                target,
                [],
                [],
                {"slot_index": slot, "swa_block_ids": swa_block_ids},
                request_data["request_id"],
                engine=engine,
            )
        if not ok:
            raise RuntimeError("final state RDMA write failed")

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
            stages_token_units = self._stages_token_units(kv_cache_ready_event)
            stages_sharded_index = self._stages_sharded_index(interleave)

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
            if self._stages_token_region(stages_token_units, region_idx, bpb):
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
        if staged_token_regions and not self._send_staged_rows(
            request_data,
            target,
            src_block_ids,
            dst_block_ids,
            cmap,
            staged_token_regions,
            sharded_plan,
            req_id,
            kv_cache_ready_event,
            engine=engine,
        ):
            return False
        return self._execute_staged_index_regions(
            target,
            sharded_plan,
            dst_block_ids,
            staged_regions,
            req_id,
            kv_cache_ready_event,
            engine=engine,
            deadline=deadline,
        )

    def _stages_token_units(self, kv_cache_ready_event) -> bool:
        """Whether an unsharded producer stages token rows for a DCP consumer.

        Without the ready event the gather could read KV still being written,
        so such a request keeps the per-token path. Both the block-only and
        the slot path ask this, then ``_stages_token_region`` per region.
        """
        return self._kv_staging is not None and kv_cache_ready_event is not None

    def _stages_token_region(self, stages: bool, region_idx: int, bpb: int) -> bool:
        """Whether a staging request stages ``region_idx``'s token rows.

        Validates the row unit only: ``_make_staging_plan`` addresses them.
        """
        if not (stages and region_idx in self._kv_source_views):
            return False
        self._dcp_token_unit(region_idx, bpb)
        return True

    def _send_staged_rows(
        self,
        request_data: dict,
        target: str,
        src_block_ids: list[int],
        dst_block_ids: list[int],
        cmap: list[int],
        regions: list[int],
        ownership: DCPShardPlan | None,
        req_id: str,
        kv_cache_ready_event: torch.cuda.Event | None,
        *,
        consumer_addrs: list[int] | None = None,
        engine=None,
    ) -> bool:
        """Plan and push the token rows of ``regions`` through the staging pool."""
        return self._execute_staged_transfer(
            request_data,
            target,
            self._make_staging_plan(
                request_data,
                src_block_ids,
                dst_block_ids,
                cmap,
                regions,
                token_ownership=ownership,
                consumer_addrs=consumer_addrs,
            ),
            req_id,
            kv_cache_ready_event,
            engine=engine,
        )

    def _stages_sharded_index(self, interleave: int) -> bool:
        """Whether an unsharded producer gathers its index pages for a DCP
        consumer: a preshuffled page splits below one 16-row tile."""
        if not (
            interleave < self.block_size
            and INDEX_CACHE_ROLE in self._block_region_roles
        ):
            return False
        if self._prepare_sharded_index is None or self._gather_sharded_index is None:
            regions = [
                i
                for i, r in enumerate(self._block_region_roles)
                if r == INDEX_CACHE_ROLE
            ]
            raise RuntimeError(
                f"DSA index regions {regions} cannot reach a DCP consumer: this "
                "backend builds no index staging (`_supports_dcp_index_staging` "
                "is False, e.g. for a pooled index)."
            )
        if (
            interleave != 1
            or self.block_size % 16
            or self._index_staging_chunk_pages <= 0
        ):
            raise RuntimeError(
                "Sharded preshuffled DSA index transfer requires interleave=1, a "
                "block size divisible by 16 and staging chunk pages; got "
                f"{interleave=}, block_size={self.block_size}, "
                f"chunk_pages={self._index_staging_chunk_pages}."
            )
        return True

    def _execute_staged_index_regions(
        self,
        target: str,
        sharded_plan: DCPShardPlan | None,
        dst_block_ids: list[int],
        staged_regions: list[tuple[int, int, int]],
        req_id: str,
        kv_cache_ready_event: torch.cuda.Event | None,
        *,
        engine=None,
        deadline: float | None = None,
    ) -> bool:
        """Gather and write each staged index region onto the DCP shard plan."""
        if not staged_regions:
            return True
        if kv_cache_ready_event is None:
            raise RuntimeError(
                "Missing prefill KV-cache ready event for staged DSA index transfer"
            )
        # Wait only for this request's prefill writes; unrelated GPU work
        # can continue on other streams while the staging stream is blocked.
        stream = self._send_worker_stream()
        stream.wait_event(kv_cache_ready_event)
        for dst_start in range(0, len(dst_block_ids), self._index_staging_chunk_pages):
            dst_chunk = dst_block_ids[
                dst_start : dst_start + self._index_staging_chunk_pages
            ]
            chunk_plan = sharded_plan.slice_pages(dst_start, dst_start + len(dst_chunk))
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
        consumer_addrs: list[int] | None = None,
    ) -> TransferPlan:
        """Resolve rank ownership before byte addressing; no attention-family dispatch.

        ``consumer_addrs`` are the consumer's PAGE region bases, which a slot
        request sends under its own key; a block-only one's are the default.
        """
        widths = request.get("consumer_block_bpb")
        bases = (
            request["consumer_base_addrs"] if consumer_addrs is None else consumer_addrs
        )
        layouts = []
        for region in regions:
            consumer = cmap[region]
            width = self._per_block_bytes_list[region]
            layouts.append(
                RegionLayout(
                    region,
                    consumer,
                    bases[consumer],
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
        sharded_plan = None
        sharded_runs = None
        stages_sharded_index = False
        stages_token_units = False
        if consumer_dcp_size > 1 and self.dcp_size == 1:
            sharded_plan = self._consumer_dcp_plan(
                request_data, src_block_ids, dst_block_ids
            )
            sharded_runs = sharded_plan.token_runs(dst_block_ids)
            stages_sharded_index = self._stages_sharded_index(
                request_data.get("consumer_dcp_interleave", 1)
            )
            stages_token_units = self._stages_token_units(kv_cache_ready_event)
        staged_index_regions: list[tuple[int, int, int]] = []
        staged_token_regions: list[int] = []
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
            elif (
                stages_sharded_index
                and self._block_region_roles[region_idx] == INDEX_CACHE_ROLE
            ):
                staged_index_regions.append((region_idx, dst_base, bpb))
                continue
            elif self._stages_token_region(stages_token_units, region_idx, bpb):
                staged_token_regions.append(region_idx)
                continue
            else:
                srcs, dsts, lens = self._dcp_token_descriptors(
                    region_idx, src_base, dst_base, bpb, sharded_runs
                )
            if not batch.add(srcs, dsts, lens):
                logger.error("[PRODUCER] block transfer failed for req %s", req_id)
                return False

        if blocks_only:
            # Unreachable: the chunked path refuses a slot transfer to a DCP
            # consumer (`has_slot_regions` with `consumer_dcp_size > 1`).
            if staged_index_regions or staged_token_regions:
                raise RuntimeError(
                    "staged MLA or DSA index regions in a chunked slot transfer"
                )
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
        # MLA rows, then index pages, then KDA state (direct): all before
        # write-done.
        if staged_token_regions and not self._send_staged_rows(
            request_data,
            target,
            src_block_ids,
            dst_block_ids,
            block_cmap,
            staged_token_regions,
            sharded_plan,
            req_id,
            kv_cache_ready_event,
            consumer_addrs=consumer_block_addrs,
            engine=engine,
        ):
            return False
        if staged_index_regions and not self._execute_staged_index_regions(
            target,
            sharded_plan,
            dst_block_ids,
            staged_index_regions,
            req_id,
            kv_cache_ready_event,
            engine=engine,
            deadline=deadline,
        ):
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

        if logger.isEnabledFor(logging.DEBUG):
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
    ) -> None:
        """Send this rank's write-done. A failure says whether it started
        writing: by default, whether this send worker's transfer posted any
        RDMA write; outside a transfer, that it may have."""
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
                success = (
                    not pending_handoff.failed and pending_handoff.metadata is not None
                )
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
        logger.error("[CONSUMER] Producer reported transfer failure for req %s", req_id)
        self._send_release(req_id)
